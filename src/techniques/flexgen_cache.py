from __future__ import annotations

import weakref
from collections.abc import Iterator
from typing import Any

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from transformers.cache_utils import Cache, DynamicLayer


def quantize_4bit_group(
    x: torch.Tensor,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric 4-bit min-max group quantization along the last (hidden) dimension.

    Packs two 4-bit unsigned integers per uint8 byte, achieving a 3.5x - 4x memory reduction
    over FP16/BF16 while preserving numerical fidelity across attention channels.

    Args:
        x: Float or BFloat16 tensor of shape [..., D] where D is divisible by group_size.
        group_size: Number of elements per quantization group (default 64; 2 groups for D=128).

    Returns:
        packed: uint8 tensor of shape [..., num_groups, group_size // 2].
        scales: original dtype tensor of shape [..., num_groups, 1].
        mins: original dtype tensor of shape [..., num_groups, 1].
    """
    orig_shape = x.shape
    orig_dtype = x.dtype
    head_dim = orig_shape[-1]
    if head_dim % group_size != 0:
        raise ValueError(
            f"Hidden dimension {head_dim} must be divisible by group_size {group_size}"
        )
    num_groups = head_dim // group_size

    x_grouped = x.view(*orig_shape[:-1], num_groups, group_size).float()
    mins = x_grouped.amin(dim=-1, keepdim=True)
    maxs = x_grouped.amax(dim=-1, keepdim=True)

    scales = torch.clamp((maxs - mins) / 15.0, min=1e-7)
    q = torch.clamp(torch.round((x_grouped - mins) / scales), 0, 15).to(torch.uint8)

    q_low = q[..., 0::2]
    q_high = q[..., 1::2]
    packed = q_low | (q_high << 4)

    return packed, scales.to(orig_dtype), mins.to(orig_dtype)


def dequantize_4bit_group(
    packed: torch.Tensor,
    scales: torch.Tensor,
    mins: torch.Tensor,
    orig_dtype: torch.dtype,
    group_size: int = 64,
) -> torch.Tensor:
    """Dequantize packed 4-bit group-quantized tensors back to original floating-point representation.

    Args:
        packed: uint8 tensor of shape [..., num_groups, group_size // 2].
        scales: float tensor of shape [..., num_groups, 1].
        mins: float tensor of shape [..., num_groups, 1].
        orig_dtype: Target torch.dtype to cast reconstructed elements to.
        group_size: Number of elements per group.

    Returns:
        Reconstructed tensor of shape [..., num_groups * group_size] in orig_dtype.
    """
    num_groups = packed.shape[-2]
    half_g = packed.shape[-1]
    g = half_g * 2
    if g != group_size:
        raise ValueError(f"Packed last dimension {half_g} * 2 != group_size {group_size}")

    q_low = packed & 0x0F
    q_high = (packed >> 4) & 0x0F

    unpacked = torch.empty(
        *packed.shape[:-1], g, dtype=torch.float32, device=packed.device
    )
    unpacked[..., 0::2] = q_low.float()
    unpacked[..., 1::2] = q_high.float()

    recon = (unpacked * scales.float() + mins.float()).view(
        *packed.shape[:-2], num_groups * g
    ).to(orig_dtype)
    return recon


_ACTIVE_FLEXGEN_CACHE_REF: weakref.ReferenceType[FlexGenKVCache] | None = None


def get_active_flexgen_cache() -> FlexGenKVCache | None:
    """Return currently active FlexGenKVCache instance if alive, else None."""
    global _ACTIVE_FLEXGEN_CACHE_REF
    if _ACTIVE_FLEXGEN_CACHE_REF is not None:
        return _ACTIVE_FLEXGEN_CACHE_REF()
    return None


def set_active_flexgen_cache(cache: FlexGenKVCache | None) -> None:
    """Register weak reference to active FlexGenKVCache ensuring zero tensor retention leaks."""
    global _ACTIVE_FLEXGEN_CACHE_REF
    if cache is not None:
        _ACTIVE_FLEXGEN_CACHE_REF = weakref.ref(cache)
    else:
        _ACTIVE_FLEXGEN_CACHE_REF = None


class FlexGenKVLayer(DynamicLayer):
    """Cache layer implementing FlexGen multi-tier KV cache management.

    Maintains:
      1. GPU VRAM active tier: Up to `gpu_cache_tokens` in native floating point (BF16/FP16)
         for zero-latency attention during generation.
      2. Host CPU DRAM offloaded tier: Historical tokens offloaded over PCIe to CPU host RAM.
         Optionally compressed via asymmetric 4-bit group quantization with group size 64.
      3. Precise PCIe transfer telemetry tracking bytes swapped between GPU and CPU.
    """

    is_sliding = False

    def __init__(
        self,
        gpu_cache_tokens: int = 1024,
        cpu_cache_tokens: int = 32768,
        quantize_kv: bool = True,
        group_size: int = 64,
        cpu_delegation: bool = True,
    ):
        # GPU-resident tier (active working memory)
        self.gpu_keys: torch.Tensor | None = None
        self.gpu_values: torch.Tensor | None = None

        super().__init__()
        if int(gpu_cache_tokens) < 0:
            raise ValueError(f"gpu_cache_tokens must be >= 0, got {gpu_cache_tokens}")
        if int(cpu_cache_tokens) <= 0:
            raise ValueError(f"cpu_cache_tokens must be > 0, got {cpu_cache_tokens}")
        if int(group_size) <= 0 or (group_size & (group_size - 1)) != 0:
            raise ValueError(f"group_size must be a power of 2, got {group_size}")

        self.gpu_cache_tokens = int(gpu_cache_tokens)
        self.cpu_cache_tokens = int(cpu_cache_tokens)
        self.quantize_kv = bool(quantize_kv)
        self.group_size = int(group_size)
        self.cpu_delegation = bool(cpu_delegation)

        # CPU-resident pre-allocated pinned memory storage
        self.num_cpu_tokens: int = 0
        self.cpu_capacity: int = 0

        self.cpu_k_packed: torch.Tensor | None = None
        self.cpu_k_scales: torch.Tensor | None = None
        self.cpu_k_mins: torch.Tensor | None = None

        self.cpu_v_packed: torch.Tensor | None = None
        self.cpu_v_scales: torch.Tensor | None = None
        self.cpu_v_mins: torch.Tensor | None = None

        self.cpu_k_raw: torch.Tensor | None = None
        self.cpu_v_raw: torch.Tensor | None = None

        self.total_tokens_seen: int = 0
        self.total_bytes_transferred_pcie: int = 0
        self.num_offload_events: int = 0

    @property
    def cpu_keys(self) -> Any:
        if self.num_cpu_tokens == 0:
            return None
        if self.quantize_kv:
            assert self.cpu_k_packed is not None and self.cpu_k_scales is not None and self.cpu_k_mins is not None
            return (
                self.cpu_k_packed[:, :, : self.num_cpu_tokens],
                self.cpu_k_scales[:, :, : self.num_cpu_tokens],
                self.cpu_k_mins[:, :, : self.num_cpu_tokens],
            )
        assert self.cpu_k_raw is not None
        return self.cpu_k_raw[:, :, : self.num_cpu_tokens]

    @cpu_keys.setter
    def cpu_keys(self, value: Any) -> None:
        if value is None:
            self.num_cpu_tokens = 0
            self.cpu_k_packed = None
            self.cpu_k_scales = None
            self.cpu_k_mins = None
            self.cpu_k_raw = None
            self.cpu_capacity = 0

    @property
    def cpu_values(self) -> Any:
        if self.num_cpu_tokens == 0:
            return None
        if self.quantize_kv:
            assert self.cpu_v_packed is not None and self.cpu_v_scales is not None and self.cpu_v_mins is not None
            return (
                self.cpu_v_packed[:, :, : self.num_cpu_tokens],
                self.cpu_v_scales[:, :, : self.num_cpu_tokens],
                self.cpu_v_mins[:, :, : self.num_cpu_tokens],
            )
        assert self.cpu_v_raw is not None
        return self.cpu_v_raw[:, :, : self.num_cpu_tokens]

    @cpu_values.setter
    def cpu_values(self, value: Any) -> None:
        if value is None:
            self.num_cpu_tokens = 0
            self.cpu_v_packed = None
            self.cpu_v_scales = None
            self.cpu_v_mins = None
            self.cpu_v_raw = None
            self.cpu_capacity = 0

    @property
    def keys(self) -> torch.Tensor | None:
        """Return full reconstructed keys tensor across both CPU and GPU tiers."""
        if not self.is_initialized:
            return None
        return self._reconstruct_full_tensor(self.gpu_keys, is_key=True)

    @keys.setter
    def keys(self, value: torch.Tensor | None) -> None:
        self.gpu_keys = value

    @property
    def values(self) -> torch.Tensor | None:
        """Return full reconstructed values tensor across both CPU and GPU tiers."""
        if not self.is_initialized:
            return None
        return self._reconstruct_full_tensor(self.gpu_values, is_key=False)

    @values.setter
    def values(self, value: torch.Tensor | None) -> None:
        self.gpu_values = value

    def _ensure_cpu_capacity(
        self,
        batch_size: int,
        num_kv: int,
        head_dim: int,
        target_dtype: torch.dtype,
        required_capacity: int,
    ) -> None:
        if self.cpu_capacity >= required_capacity:
            return

        new_capacity = max(required_capacity, self.cpu_capacity * 2, 2048)
        num_groups = head_dim // self.group_size
        half_g = self.group_size // 2
        pin = torch.cuda.is_available()

        if self.quantize_kv:
            new_k_p = torch.empty(
                (batch_size, num_kv, new_capacity, num_groups, half_g),
                dtype=torch.uint8,
                device="cpu",
                pin_memory=pin,
            )
            new_k_s = torch.empty(
                (batch_size, num_kv, new_capacity, num_groups, 1),
                dtype=target_dtype,
                device="cpu",
                pin_memory=pin,
            )
            new_k_m = torch.empty(
                (batch_size, num_kv, new_capacity, num_groups, 1),
                dtype=target_dtype,
                device="cpu",
                pin_memory=pin,
            )

            new_v_p = torch.empty_like(new_k_p)
            new_v_s = torch.empty_like(new_k_s)
            new_v_m = torch.empty_like(new_k_m)

            if self.num_cpu_tokens > 0 and self.cpu_k_packed is not None:
                new_k_p[:, :, : self.num_cpu_tokens].copy_(self.cpu_k_packed[:, :, : self.num_cpu_tokens])
                new_k_s[:, :, : self.num_cpu_tokens].copy_(self.cpu_k_scales[:, :, : self.num_cpu_tokens])
                new_k_m[:, :, : self.num_cpu_tokens].copy_(self.cpu_k_mins[:, :, : self.num_cpu_tokens])

                new_v_p[:, :, : self.num_cpu_tokens].copy_(self.cpu_v_packed[:, :, : self.num_cpu_tokens])
                new_v_s[:, :, : self.num_cpu_tokens].copy_(self.cpu_v_scales[:, :, : self.num_cpu_tokens])
                new_v_m[:, :, : self.num_cpu_tokens].copy_(self.cpu_v_mins[:, :, : self.num_cpu_tokens])

            self.cpu_k_packed = new_k_p
            self.cpu_k_scales = new_k_s
            self.cpu_k_mins = new_k_m
            self.cpu_v_packed = new_v_p
            self.cpu_v_scales = new_v_s
            self.cpu_v_mins = new_v_m
        else:
            new_k = torch.empty(
                (batch_size, num_kv, new_capacity, head_dim),
                dtype=target_dtype,
                device="cpu",
                pin_memory=pin,
            )
            new_v = torch.empty_like(new_k)
            if self.num_cpu_tokens > 0 and self.cpu_k_raw is not None:
                new_k[:, :, : self.num_cpu_tokens].copy_(self.cpu_k_raw[:, :, : self.num_cpu_tokens])
                new_v[:, :, : self.num_cpu_tokens].copy_(self.cpu_v_raw[:, :, : self.num_cpu_tokens])
            self.cpu_k_raw = new_k
            self.cpu_v_raw = new_v

        self.cpu_capacity = new_capacity

    def _reconstruct_full_tensor(
        self, gpu_tensor: torch.Tensor | None, is_key: bool = True
    ) -> torch.Tensor:
        """Reconstruct contiguous tensor from offloaded CPU tier + active GPU tier."""
        if self.num_cpu_tokens == 0:
            return gpu_tensor if gpu_tensor is not None else torch.empty(0)

        target_device = gpu_tensor.device if gpu_tensor is not None else torch.device("cpu")
        target_dtype = gpu_tensor.dtype if gpu_tensor is not None else torch.float32

        if self.quantize_kv:
            packed_src = self.cpu_k_packed if is_key else self.cpu_v_packed
            scales_src = self.cpu_k_scales if is_key else self.cpu_v_scales
            mins_src = self.cpu_k_mins if is_key else self.cpu_v_mins

            assert packed_src is not None and scales_src is not None and mins_src is not None
            p_slice = packed_src[:, :, : self.num_cpu_tokens].to(target_device, non_blocking=True)
            s_slice = scales_src[:, :, : self.num_cpu_tokens].to(target_device, non_blocking=True)
            m_slice = mins_src[:, :, : self.num_cpu_tokens].to(target_device, non_blocking=True)

            streamed = dequantize_4bit_group(
                p_slice, s_slice, m_slice, orig_dtype=target_dtype, group_size=self.group_size
            )
        else:
            raw_src = self.cpu_k_raw if is_key else self.cpu_v_raw
            assert raw_src is not None
            streamed = raw_src[:, :, : self.num_cpu_tokens].to(target_device, non_blocking=True)

        if gpu_tensor is None or gpu_tensor.shape[-2] == 0:
            return streamed
        return torch.cat([streamed, gpu_tensor], dim=-2)

    def _offload_excess_to_cpu(self) -> None:
        """Offload oldest tokens from GPU tier to CPU tier if GPU tokens exceed gpu_cache_tokens."""
        if self.gpu_keys is None or self.gpu_values is None:
            return

        num_gpu_tokens = self.gpu_keys.shape[-2]
        if num_gpu_tokens <= self.gpu_cache_tokens:
            return

        num_to_offload = num_gpu_tokens - self.gpu_cache_tokens

        # Slices to offload
        k_offload = self.gpu_keys[..., :num_to_offload, :].contiguous()
        v_offload = self.gpu_values[..., :num_to_offload, :].contiguous()

        # Retain recent active window on GPU
        self.gpu_keys = self.gpu_keys[..., num_to_offload:, :].contiguous()
        self.gpu_values = self.gpu_values[..., num_to_offload:, :].contiguous()

        batch_size = k_offload.shape[0]
        num_kv = k_offload.shape[1]
        head_dim = k_offload.shape[-1]
        target_dtype = k_offload.dtype

        self._ensure_cpu_capacity(
            batch_size, num_kv, head_dim, target_dtype, self.num_cpu_tokens + num_to_offload
        )

        curr = self.num_cpu_tokens
        if self.quantize_kv:
            k_p, k_s, k_m = quantize_4bit_group(k_offload, group_size=self.group_size)
            v_p, v_s, v_m = quantize_4bit_group(v_offload, group_size=self.group_size)

            assert self.cpu_k_packed is not None and self.cpu_k_scales is not None and self.cpu_k_mins is not None
            assert self.cpu_v_packed is not None and self.cpu_v_scales is not None and self.cpu_v_mins is not None

            self.cpu_k_packed[:, :, curr : curr + num_to_offload].copy_(k_p, non_blocking=True)
            self.cpu_k_scales[:, :, curr : curr + num_to_offload].copy_(k_s, non_blocking=True)
            self.cpu_k_mins[:, :, curr : curr + num_to_offload].copy_(k_m, non_blocking=True)

            self.cpu_v_packed[:, :, curr : curr + num_to_offload].copy_(v_p, non_blocking=True)
            self.cpu_v_scales[:, :, curr : curr + num_to_offload].copy_(v_s, non_blocking=True)
            self.cpu_v_mins[:, :, curr : curr + num_to_offload].copy_(v_m, non_blocking=True)

            bytes_out = (
                k_p.nelement() * k_p.element_size()
                + k_s.nelement() * k_s.element_size()
                + k_m.nelement() * k_m.element_size()
                + v_p.nelement() * v_p.element_size()
                + v_s.nelement() * v_s.element_size()
                + v_m.nelement() * v_m.element_size()
            )
        else:
            assert self.cpu_k_raw is not None and self.cpu_v_raw is not None
            self.cpu_k_raw[:, :, curr : curr + num_to_offload].copy_(k_offload, non_blocking=True)
            self.cpu_v_raw[:, :, curr : curr + num_to_offload].copy_(v_offload, non_blocking=True)
            bytes_out = (k_offload.nelement() + v_offload.nelement()) * k_offload.element_size()

        self.num_cpu_tokens += num_to_offload
        self.total_bytes_transferred_pcie += bytes_out
        self.num_offload_events += 1

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update KV cache and tier excess tokens to host CPU DRAM."""
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        if self.gpu_keys is None:
            self.gpu_keys = key_states
            self.gpu_values = value_states
        else:
            self.gpu_keys = torch.cat([self.gpu_keys, key_states], dim=-2)
            self.gpu_values = torch.cat([self.gpu_values, value_states], dim=-2)

        new_tokens = key_states.shape[-2]
        self.total_tokens_seen += new_tokens

        # Check if offloading is triggered
        if self.gpu_keys.shape[-2] > self.gpu_cache_tokens:
            self._offload_excess_to_cpu()

        # If no tokens offloaded to CPU, return active GPU cache directly
        if self.cpu_keys is None:
            return self.gpu_keys, self.gpu_values

        if self.cpu_delegation and self.num_cpu_tokens > 0:
            # Under CPU delegation (both decode and multi-chunk prefill), keep offloaded KV
            # resident in CPU DRAM and return only active GPU tier.
            return self.gpu_keys, self.gpu_values

        # If tokens exist on CPU:
        # In PCIe transfer mode (default): stream CPU tokens back to GPU for SDPA execution
        # and record inbound PCIe transfer bytes.
        full_k = self.keys
        full_v = self.values

        assert full_k is not None and full_v is not None
        num_cpu_tokens = full_k.shape[-2] - self.gpu_keys.shape[-2]
        if num_cpu_tokens > 0:
            if self.quantize_kv:
                k_p, k_s, k_m = self.cpu_keys
                v_p, v_s, v_m = self.cpu_values
                bytes_in = (
                    k_p.nelement() * k_p.element_size()
                    + k_s.nelement() * k_s.element_size()
                    + k_m.nelement() * k_m.element_size()
                    + v_p.nelement() * v_p.element_size()
                    + v_s.nelement() * v_s.element_size()
                    + v_m.nelement() * v_m.element_size()
                )
            else:
                bytes_in = (self.cpu_keys.nelement() + self.cpu_values.nelement()) * self.cpu_keys.element_size()
            self.total_bytes_transferred_pcie += bytes_in

        return full_k, full_v

    def compute_delegated_decode_attention(
        self, query: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """Compute delegated attention across CPU offloaded tier and GPU active tier in FP32.

        Handles both decode (q_len == 1) and multi-chunk prefill (q_len > 1).
        Offloaded CPU tokens strictly precede all current chunk queries, so CPU attention
        is unmasked while GPU attention applies causal / provided attention_mask.
        Returns:
            (attn_out, transfer_bytes)
        """
        transfer_bytes = query.nelement() * query.element_size()
        batch, num_q, q_len, head_dim = query.shape
        q_f32 = query.float()

        # 1. GPU tier attention (active tokens)
        gpu_out: torch.Tensor | None = None
        gpu_max: torch.Tensor | None = None
        gpu_lse: torch.Tensor | None = None

        if self.gpu_keys is not None and self.gpu_keys.shape[-2] > 0:
            num_kv = self.gpu_keys.shape[1]
            num_gpu_tokens = self.gpu_keys.shape[-2]
            group_size = num_q // num_kv
            k_gpu = self.gpu_keys.float()
            v_gpu = self.gpu_values.float()
            if group_size > 1:
                k_gpu = k_gpu.repeat_interleave(group_size, dim=1)
                v_gpu = v_gpu.repeat_interleave(group_size, dim=1)

            scores_gpu = torch.matmul(q_f32, k_gpu.transpose(-2, -1)) * (head_dim ** -0.5)
            if attention_mask is not None:
                mask_gpu = attention_mask[..., -num_gpu_tokens:]
                if mask_gpu.dtype == torch.bool:
                    scores_gpu = scores_gpu.masked_fill(~mask_gpu, float("-inf"))
                else:
                    scores_gpu = scores_gpu + mask_gpu.float()
            elif q_len > 1:
                past_gpu = max(0, num_gpu_tokens - q_len)
                q_idx = torch.arange(q_len, device=query.device).unsqueeze(-1) + past_gpu
                kv_idx = torch.arange(num_gpu_tokens, device=query.device).unsqueeze(0)
                scores_gpu = scores_gpu.masked_fill(~(kv_idx <= q_idx).unsqueeze(0).unsqueeze(0), float("-inf"))

            gpu_max = scores_gpu.max(dim=-1, keepdim=True).values
            exp_gpu = torch.exp(scores_gpu - gpu_max)
            gpu_lse = exp_gpu.sum(dim=-1, keepdim=True)
            gpu_out = torch.matmul(exp_gpu, v_gpu)

        # 2. CPU tier attention (offloaded tokens)
        cpu_out: torch.Tensor | None = None
        cpu_max: torch.Tensor | None = None
        cpu_lse: torch.Tensor | None = None

        if self.num_cpu_tokens > 0:
            query_cpu = q_f32.to(device="cpu")
            if self.quantize_kv:
                k_p, k_s, k_m = self.cpu_keys
                v_p, v_s, v_m = self.cpu_values
                k_cpu = dequantize_4bit_group(k_p, k_s, k_m, torch.float32, self.group_size)
                v_cpu = dequantize_4bit_group(v_p, v_s, v_m, torch.float32, self.group_size)
            else:
                k_cpu = self.cpu_keys.float()
                v_cpu = self.cpu_values.float()

            num_kv = k_cpu.shape[1]
            group_size = num_q // num_kv
            if group_size > 1:
                k_cpu = k_cpu.repeat_interleave(group_size, dim=1)
                v_cpu = v_cpu.repeat_interleave(group_size, dim=1)

            scores_cpu = torch.matmul(query_cpu, k_cpu.transpose(-2, -1)) * (head_dim ** -0.5)
            cpu_max_val = scores_cpu.max(dim=-1, keepdim=True).values
            exp_cpu = torch.exp(scores_cpu - cpu_max_val)
            cpu_lse_val = exp_cpu.sum(dim=-1, keepdim=True)
            cpu_out_val = torch.matmul(exp_cpu, v_cpu)

            cpu_max = cpu_max_val.to(device=query.device)
            cpu_lse = cpu_lse_val.to(device=query.device)
            cpu_out = cpu_out_val.to(device=query.device)

        # 3. Merge tiers via FP32 online softmax LSE
        if gpu_out is not None and cpu_out is not None:
            combined_max = torch.maximum(gpu_max, cpu_max)
            alpha_gpu = torch.exp(gpu_max - combined_max)
            alpha_cpu = torch.exp(cpu_max - combined_max)

            lse_total = (gpu_lse * alpha_gpu) + (cpu_lse * alpha_cpu)
            lse_total_clamped = lse_total.clamp(min=1e-5)
            merged_out = (gpu_out * alpha_gpu + cpu_out * alpha_cpu) / lse_total_clamped
            merged_out = torch.nan_to_num(merged_out, nan=0.0).to(query.dtype)
            return merged_out, transfer_bytes
        elif gpu_out is not None:
            lse_clamped = gpu_lse.clamp(min=1e-5)
            return torch.nan_to_num(gpu_out / lse_clamped, nan=0.0).to(query.dtype), transfer_bytes
        elif cpu_out is not None:
            lse_clamped = cpu_lse.clamp(min=1e-5)
            return torch.nan_to_num(cpu_out / lse_clamped, nan=0.0).to(query.dtype), transfer_bytes
        else:
            return torch.zeros_like(query), transfer_bytes

    def prune(self) -> None:
        """Explicitly offload excess tokens to CPU after chunked prefill."""
        self._offload_excess_to_cpu()

    def get_seq_length(self) -> int:
        return self.total_tokens_seen

    def get_max_length(self) -> int:
        return self.gpu_cache_tokens + self.cpu_cache_tokens

    def reset(self) -> None:
        self.gpu_keys = None
        self.gpu_values = None
        self.num_cpu_tokens = 0
        self.cpu_capacity = 0
        self.cpu_k_packed = None
        self.cpu_k_scales = None
        self.cpu_k_mins = None
        self.cpu_v_packed = None
        self.cpu_v_scales = None
        self.cpu_v_mins = None
        self.cpu_k_raw = None
        self.cpu_v_raw = None
        self.total_tokens_seen = 0
        self.total_bytes_transferred_pcie = 0
        self.num_offload_events = 0
        super().reset()


class FlexGenKVCache(Cache):
    """Cache implementation for FlexGen multi-tier KV offloading with 4-bit group quantization."""

    is_flexgen = True

    def __init__(
        self,
        gpu_cache_tokens: int = 1024,
        cpu_cache_tokens: int = 32768,
        quantize_kv: bool = True,
        group_size: int = 64,
        cpu_delegation: bool = True,
    ):
        if int(gpu_cache_tokens) < 0:
            raise ValueError(f"gpu_cache_tokens must be >= 0, got {gpu_cache_tokens}")
        if int(cpu_cache_tokens) <= 0:
            raise ValueError(f"cpu_cache_tokens must be > 0, got {cpu_cache_tokens}")
        if int(group_size) <= 0:
            raise ValueError(f"group_size must be > 0, got {group_size}")

        self.gpu_cache_tokens = int(gpu_cache_tokens)
        self.cpu_cache_tokens = int(cpu_cache_tokens)
        self.quantize_kv = bool(quantize_kv)
        self.group_size = int(group_size)
        self.cpu_delegation = bool(cpu_delegation)

        super().__init__(
            layer_class_to_replicate=lambda: FlexGenKVLayer(
                gpu_cache_tokens=self.gpu_cache_tokens,
                cpu_cache_tokens=self.cpu_cache_tokens,
                quantize_kv=self.quantize_kv,
                group_size=self.group_size,
                cpu_delegation=self.cpu_delegation,
            )
        )
        set_active_flexgen_cache(self)

    @property
    def total_bytes_transferred_pcie(self) -> int:
        """Total bytes moved over PCIe bus across all initialized layers."""
        return sum(getattr(layer, "total_bytes_transferred_pcie", 0) for layer in self.layers)

    @property
    def active_gpu_tokens(self) -> int:
        if not self.layers or self.layers[0].gpu_keys is None:
            return 0
        return self.layers[0].gpu_keys.shape[-2]

    @property
    def offloaded_cpu_tokens(self) -> int:
        if not self.layers:
            return 0
        total = self.layers[0].get_seq_length()
        gpu = self.active_gpu_tokens
        return max(0, total - gpu)

    def prune_after_chunk(self) -> None:
        """Trigger explicit offload across all layers following prefill."""
        for layer in self.layers:
            if hasattr(layer, "prune"):
                layer.prune()

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.layers):
            return 0
        return self.layers[layer_idx].get_seq_length()

    def get_max_length(self) -> int:
        return self.gpu_cache_tokens + self.cpu_cache_tokens

    def __iter__(self) -> Iterator[tuple[Any, Any, Any]]:
        for layer in self.layers:
            yield getattr(layer, "keys", None), getattr(layer, "values", None), None
