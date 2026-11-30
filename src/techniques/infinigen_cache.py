from __future__ import annotations

import math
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


_ACTIVE_INFINIGEN_CACHE_REF: weakref.ReferenceType[InfiniGenCache] | None = None


def get_active_infinigen_cache() -> InfiniGenCache | None:
    """Return currently active InfiniGenCache instance if alive, else None."""
    global _ACTIVE_INFINIGEN_CACHE_REF
    if _ACTIVE_INFINIGEN_CACHE_REF is not None:
        return _ACTIVE_INFINIGEN_CACHE_REF()
    return None


def set_active_infinigen_cache(cache: InfiniGenCache | None) -> None:
    """Register weak reference to active InfiniGenCache ensuring zero tensor retention leaks."""
    global _ACTIVE_INFINIGEN_CACHE_REF
    if cache is not None:
        _ACTIVE_INFINIGEN_CACHE_REF = weakref.ref(cache)
    else:
        _ACTIVE_INFINIGEN_CACHE_REF = None


def generate_orthogonal_matrix(dim: int, seed: int = 42) -> torch.Tensor:
    """Generate deterministic orthogonal rotation matrix A (dim x dim) via QR decomposition.

    Satisfies A @ A.T = I, ensuring mathematical identity: (Q @ A) @ (K @ A).T == Q @ K.T.
    """
    g = torch.Generator().manual_seed(seed)
    random_matrix = torch.randn(dim, dim, generator=g)
    q, _ = torch.linalg.qr(random_matrix)
    return q


def compute_speculative_block_mask(
    query: torch.Tensor,
    proxy_keys: torch.Tensor,
    alpha: float = 4.0,
    block_size: int = 16,
    max_budget_ratio: float = 0.35,
    head_dim: int | None = None,
) -> tuple[torch.Tensor, list[int], float]:
    """Calculate speculative attention scores against proxy keys and determine prefetched block indices.

    Args:
        query: Query tensor [B, N_q, 1, D_proxy] on GPU.
        proxy_keys: Key proxy tensor [B, N_kv, S, D_proxy] on GPU.
        alpha: Softmax exponential drop threshold (default 4.0).
        block_size: Paged block token count (default 16).
        max_budget_ratio: Safety cap for maximum prefetched block ratio (default 35%).
        head_dim: Original head dimension for scaling (default None uses head_dim or d_proxy).

    Returns:
        token_mask: Boolean tensor [B, N_kv, S] of selected tokens.
        prefetched_blocks: List of block integer indices scheduled for PCIe DMA transfer.
        prefetch_ratio: Fraction of total sequence tokens scheduled for transfer.
    """
    batch = query.shape[0]
    num_q = query.shape[1]
    num_kv = proxy_keys.shape[1]
    seq_len = proxy_keys.shape[2]
    d_proxy = proxy_keys.shape[3]

    group_size = max(1, num_q // num_kv)

    # Compute speculative attention dot-products
    scale_dim = head_dim if head_dim is not None else d_proxy
    q_grouped = query.view(batch, num_kv, group_size, 1, d_proxy)
    k_exp = proxy_keys.unsqueeze(2)  # [batch, num_kv, 1, seq_len, d_proxy]
    raw_scores = (q_grouped.float() * k_exp.float()).sum(dim=-1) * (scale_dim ** -0.5)

    # GQA Pooling: Max-pool across grouped query heads to determine shared KV demand
    scores_kv = raw_scores.max(dim=2).values.squeeze(-2)  # [batch, num_kv, seq_len]

    # Dynamic Softmax Cutoff Threshold: tau = max(scores) - alpha
    max_scores = scores_kv.max(dim=-1, keepdim=True).values
    tau = max_scores - float(alpha)
    token_mask = scores_kv >= tau

    # Block-level aggregation
    num_blocks = math.ceil(seq_len / block_size)
    padded_len = num_blocks * block_size
    pad_tokens = padded_len - seq_len

    if pad_tokens > 0:
        mask_padded = F.pad(token_mask, (0, pad_tokens), value=False)
    else:
        mask_padded = token_mask

    # Block is prefetched if ANY token in the block exceeds threshold
    block_mask = mask_padded.view(batch, num_kv, num_blocks, block_size).any(dim=-1)
    shared_block_demand = block_mask.any(dim=0).any(dim=0)  # [num_blocks]

    prefetched_blocks = [idx for idx, val in enumerate(shared_block_demand.tolist()) if val]

    # Enforce safety budget ceiling
    max_allowed_blocks = max(1, int(math.ceil(num_blocks * max_budget_ratio)))
    if len(prefetched_blocks) > max_allowed_blocks:
        # Sort blocks by peak score
        scores_padded = F.pad(scores_kv, (0, pad_tokens), value=float("-inf"))
        block_scores = scores_padded.view(batch, num_kv, num_blocks, block_size).amax(dim=(0, 1, -1))
        top_k_indices = torch.topk(block_scores, k=max_allowed_blocks).indices.tolist()
        prefetched_blocks = sorted(top_k_indices)

    prefetched_token_count = len(prefetched_blocks) * block_size
    prefetch_ratio = min(1.0, prefetched_token_count / max(1, seq_len))

    return token_mask, prefetched_blocks, prefetch_ratio


class InfiniGenLayer(DynamicLayer):
    """Cache layer implementing InfiniGen speculative layer-ahead prefetching.

    Data Allocation:
      1. GPU VRAM:
         - Attention sink tokens (first `gpu_sink_tokens`, e.g. 4)
         - Proxy Key slice of dimension `int(head_dim * k_proxy_ratio)`
         - Recent window tokens (last `block_size` tokens)
      2. Host CPU DRAM:
         - Full uncompressed Key and Value cache tensors across all tokens
      3. Asynchronous PCIe Prefetching:
         - Speculates next-layer token demand using proxy dot products
         - Fetches only the vital 5-10% of historical blocks over PCIe
    """

    is_sliding = False

    def __init__(
        self,
        k_proxy_ratio: float = 0.30,
        alpha_threshold: float = 4.0,
        block_size: int = 16,
        max_budget_ratio: float = 0.35,
        gpu_sink_tokens: int = 4,
    ):
        # Initialize GPU working cache attributes before calling super()
        self.gpu_keys: torch.Tensor | None = None
        self.gpu_values: torch.Tensor | None = None

        super().__init__()

        if k_proxy_ratio <= 0.0 or k_proxy_ratio > 1.0:
            raise ValueError(f"k_proxy_ratio must be in (0, 1], got {k_proxy_ratio}")
        if alpha_threshold <= 0.0:
            raise ValueError(f"alpha_threshold must be positive, got {alpha_threshold}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        if gpu_sink_tokens < 0:
            raise ValueError(f"gpu_sink_tokens must be non-negative, got {gpu_sink_tokens}")

        self.k_proxy_ratio = float(k_proxy_ratio)
        self.alpha_threshold = float(alpha_threshold)
        self.block_size = int(block_size)
        self.max_budget_ratio = float(max_budget_ratio)
        self.gpu_sink_tokens = int(gpu_sink_tokens)

        # Full Host CPU DRAM cache pool (pre-allocated pinned buffer)
        self.cpu_k_buf: torch.Tensor | None = None
        self.cpu_v_buf: torch.Tensor | None = None

        # GPU Proxy Key slice (pre-allocated GPU buffer)
        self.proxy_k_buf: torch.Tensor | None = None
        self.capacity: int = 0

        self.rotation_matrix: torch.Tensor | None = None
        self.d_proxy: int = 0

        self.total_tokens_seen: int = 0
        self.total_bytes_transferred_pcie: int = 0
        self.total_prefetched_blocks: int = 0
        self.total_omitted_blocks: int = 0

        self._gpu_prefill_k: torch.Tensor | None = None
        self._gpu_prefill_v: torch.Tensor | None = None
        self._rot_from_q_proj: bool = False
        self._gpu_block_k: torch.Tensor | None = None
        self._gpu_block_v: torch.Tensor | None = None
        self._block_to_slot: dict[int, int] = {}
        self._lru_blocks: list[int] = []
        self._max_gpu_slots: int = 0
        self._copy_stream: Any = None
        self._copy_event: Any = None

    @property
    def cpu_keys(self) -> torch.Tensor | None:
        if self.total_tokens_seen == 0 or self.cpu_k_buf is None:
            return None
        return self.cpu_k_buf[:, :, : self.total_tokens_seen, :]

    @cpu_keys.setter
    def cpu_keys(self, value: torch.Tensor | None) -> None:
        if value is None:
            self.cpu_k_buf = None
            self.capacity = 0

    @property
    def cpu_values(self) -> torch.Tensor | None:
        if self.total_tokens_seen == 0 or self.cpu_v_buf is None:
            return None
        return self.cpu_v_buf[:, :, : self.total_tokens_seen, :]

    @cpu_values.setter
    def cpu_values(self, value: torch.Tensor | None) -> None:
        if value is None:
            self.cpu_v_buf = None
            self.capacity = 0

    @property
    def proxy_keys(self) -> torch.Tensor | None:
        if self.total_tokens_seen == 0 or self.proxy_k_buf is None:
            return None
        return self.proxy_k_buf[:, :, : self.total_tokens_seen, :]

    @proxy_keys.setter
    def proxy_keys(self, value: torch.Tensor | None) -> None:
        if value is None:
            self.proxy_k_buf = None

    @property
    def keys(self) -> torch.Tensor | None:
        return self.gpu_keys

    @keys.setter
    def keys(self, value: torch.Tensor | None) -> None:
        self.gpu_keys = value

    @property
    def values(self) -> torch.Tensor | None:
        return self.gpu_values

    @values.setter
    def values(self, value: torch.Tensor | None) -> None:
        self.gpu_values = value

    def _ensure_rotation_matrix(
        self, head_dim: int, device: torch.device, dtype: torch.dtype, key_states: torch.Tensor | None = None
    ) -> torch.Tensor:
        if (
            self.rotation_matrix is None
            or self.rotation_matrix.shape[0] != head_dim
            or self.rotation_matrix.dtype != dtype
            or self.rotation_matrix.device != device
        ):
            rot: torch.Tensor | None = None
            if key_states is not None and key_states.shape[-2] >= head_dim:
                try:
                    k_flat = key_states.reshape(-1, head_dim).float()
                    _, _, vh = torch.linalg.svd(k_flat, full_matrices=False)
                    rot = vh.transpose(0, 1).contiguous().to(device=device, dtype=dtype)
                except Exception:
                    rot = None
            if rot is None:
                rot = generate_orthogonal_matrix(head_dim).to(device=device, dtype=dtype)
            self.rotation_matrix = rot
            self.d_proxy = max(1, int(head_dim * self.k_proxy_ratio))
        return self.rotation_matrix

    def _ensure_capacity(
        self,
        batch_size: int,
        num_kv: int,
        head_dim: int,
        target_device: torch.device,
        target_dtype: torch.dtype,
        required_capacity: int,
    ) -> None:
        if self.capacity >= required_capacity:
            return

        if required_capacity <= 16384:
            new_capacity = max(required_capacity, self.capacity * 2, 2048)
        else:
            new_capacity = max(((required_capacity + 2047) // 2048) * 2048, self.capacity)

        pin = torch.cuda.is_available()
        pin_backing = pin and new_capacity <= 4096

        def _grow_cpu(old_buf: torch.Tensor | None, valid_len: int) -> torch.Tensor:
            buf = torch.empty((batch_size, num_kv, new_capacity, head_dim), dtype=target_dtype, device="cpu", pin_memory=pin_backing)
            if old_buf is not None and valid_len > 0:
                buf[:, :, :valid_len, :].copy_(old_buf[:, :, :valid_len, :])
            return buf

        t = self.total_tokens_seen
        old_k, old_v = self.cpu_k_buf, self.cpu_v_buf
        self.cpu_k_buf = None
        self.cpu_v_buf = None
        self.cpu_k_buf = _grow_cpu(old_k, t)
        del old_k
        self.cpu_v_buf = _grow_cpu(old_v, t)
        del old_v

        if getattr(self, "staging_cpu_k", None) is None:
            init_stage = min(new_capacity, 1024)
            self.staging_cpu_k = torch.empty((batch_size, num_kv, init_stage, head_dim), dtype=target_dtype, device="cpu", pin_memory=pin)
            self.staging_cpu_v = torch.empty((batch_size, num_kv, init_stage, head_dim), dtype=target_dtype, device="cpu", pin_memory=pin)

        new_proxy_k = torch.empty((batch_size, num_kv, new_capacity, self.d_proxy), dtype=target_dtype, device=target_device)
        if t > 0 and self.proxy_k_buf is not None:
            new_proxy_k[:, :, :t, :].copy_(self.proxy_k_buf[:, :, :t, :])
        self.proxy_k_buf = new_proxy_k
        self.capacity = new_capacity

    def calibrate_skew_from_q_proj(
        self,
        q_proj: Any,
        key_states: torch.Tensor,
        query_states: torch.Tensor,
    ) -> None:
        """Select dominant RoPE-aligned channels via post-RoPE query/key interaction energy."""
        if self._rot_from_q_proj:
            return
        head_dim = key_states.shape[-1]
        device = key_states.device
        dtype = key_states.dtype
        try:
            gqa = max(1, query_states.shape[1] // key_states.shape[1])
            q_abs = query_states.detach().float().abs().mean(dim=(0, 2))  # [N_q, D]
            q_grouped = q_abs.view(key_states.shape[1], gqa, head_dim).max(dim=1).values  # [N_kv, D]
            k_abs = key_states.detach().float().abs().mean(dim=(0, 2))  # [N_kv, D]
            channel_score = (q_grouped * k_abs).sum(dim=0)  # [D]
            col_order = torch.argsort(channel_score, descending=True)
            eye = torch.eye(head_dim, device=device, dtype=dtype)
            self.rotation_matrix = eye[:, col_order].contiguous()
            self.d_proxy = max(1, int(head_dim * self.k_proxy_ratio))
            if self.proxy_k_buf is not None and self.cpu_k_buf is not None and self.total_tokens_seen > 0:
                t = self.total_tokens_seen
                k_src = self._gpu_prefill_k if self._gpu_prefill_k is not None else self.cpu_k_buf[:, :, :t, :].to(device)
                k_rot = torch.matmul(k_src, self.rotation_matrix)
                self.proxy_k_buf[:, :, :t, :].copy_(k_rot[..., : self.d_proxy])
        except Exception:
            pass
        self._rot_from_q_proj = True

    def _ensure_gpu_block_cache(
        self, batch_size: int, num_kv: int, head_dim: int, device: torch.device, dtype: torch.dtype
    ) -> None:
        total_blocks = max(1, math.ceil(self.total_tokens_seen / self.block_size))
        needed_slots = max(4, min(total_blocks, int(math.ceil(total_blocks * self.max_budget_ratio)) + 4))
        if (
            self._gpu_block_k is not None
            and self._max_gpu_slots >= needed_slots
            and self._gpu_block_k.device == device
            and self._gpu_block_k.dtype == dtype
        ):
            return
        self._max_gpu_slots = max(needed_slots, self._max_gpu_slots)
        self._gpu_block_k = torch.empty(
            (batch_size, num_kv, self._max_gpu_slots, self.block_size, head_dim),
            dtype=dtype,
            device=device,
        )
        self._gpu_block_v = torch.empty_like(self._gpu_block_k)
        self._block_to_slot.clear()
        self._lru_blocks.clear()
        if torch.cuda.is_available() and device.type == "cuda" and self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(device=device)

    def _stage_blocks_to_gpu(
        self, block_ids: list[int], device: torch.device, dtype: torch.dtype, async_copy: bool = False
    ) -> int:
        """Copy only cache-miss blocks from pinned CPU RAM into reusable GPU block slots."""
        if self.cpu_k_buf is None or self.cpu_v_buf is None or not block_ids:
            return 0
        batch_size, num_kv, _, head_dim = self.cpu_k_buf.shape
        self._ensure_gpu_block_cache(batch_size, num_kv, head_dim, device, dtype)
        assert self._gpu_block_k is not None and self._gpu_block_v is not None

        misses = [b for b in block_ids if b not in self._block_to_slot]
        # Touch hits in LRU
        for b in block_ids:
            if b in self._block_to_slot:
                if b in self._lru_blocks:
                    self._lru_blocks.remove(b)
                self._lru_blocks.append(b)

        if not misses:
            return 0

        bytes_copied = 0
        use_stream = async_copy and self._copy_stream is not None and device.type == "cuda"
        if use_stream:
            self._copy_stream.wait_stream(torch.cuda.current_stream(device))
        ctx = torch.cuda.stream(self._copy_stream) if use_stream else None
        if ctx is not None:
            ctx.__enter__()
        try:
            for b in misses:
                if len(self._block_to_slot) < self._max_gpu_slots:
                    slot = len(self._block_to_slot)
                else:
                    evict_b = self._lru_blocks.pop(0)
                    slot = self._block_to_slot.pop(evict_b)
                b_start = b * self.block_size
                b_end = min(self.total_tokens_seen, (b + 1) * self.block_size)
                length = b_end - b_start
                if length <= 0:
                    continue
                self._gpu_block_k[:, :, slot, :length, :].copy_(
                    self.cpu_k_buf[:, :, b_start:b_end, :], non_blocking=True
                )
                self._gpu_block_v[:, :, slot, :length, :].copy_(
                    self.cpu_v_buf[:, :, b_start:b_end, :], non_blocking=True
                )
                self._block_to_slot[b] = slot
                self._lru_blocks.append(b)
                bytes_copied += 2 * batch_size * num_kv * length * head_dim * self.cpu_k_buf.element_size()
            if use_stream:
                self._copy_event = torch.cuda.Event()
                self._copy_event.record(self._copy_stream)
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)
        return bytes_copied

    def resolve_active_kv(self, query_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Score GPU proxy keys with true query_states and gather only cache-miss blocks from CPU."""
        assert self.cpu_k_buf is not None and self.cpu_v_buf is not None and self.proxy_k_buf is not None
        assert self.rotation_matrix is not None

        target_device = query_states.device
        target_dtype = query_states.dtype
        q_rot = torch.matmul(query_states, self.rotation_matrix)
        q_proxy = q_rot[..., : self.d_proxy]

        active_proxy = self.proxy_k_buf[:, :, : self.total_tokens_seen, :]
        _, prefetched_blocks, _ = compute_speculative_block_mask(
            query=q_proxy,
            proxy_keys=active_proxy,
            alpha=self.alpha_threshold,
            block_size=self.block_size,
            max_budget_ratio=self.max_budget_ratio,
            head_dim=query_states.shape[-1],
        )

        total_blocks = math.ceil(self.total_tokens_seen / self.block_size)
        sink_block = 0
        recent_block = total_blocks - 1
        all_blocks_to_fetch = sorted(set(prefetched_blocks) | {sink_block, recent_block})

        if self._copy_event is not None and target_device.type == "cuda":
            torch.cuda.current_stream(target_device).wait_event(self._copy_event)
            self._copy_event = None

        bytes_in = self._stage_blocks_to_gpu(all_blocks_to_fetch, target_device, target_dtype, async_copy=False)
        self.total_bytes_transferred_pcie += bytes_in
        self.total_prefetched_blocks += len(all_blocks_to_fetch)
        self.total_omitted_blocks += max(0, total_blocks - len(all_blocks_to_fetch))

        assert self._gpu_block_k is not None and self._gpu_block_v is not None
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        for b in all_blocks_to_fetch:
            slot = self._block_to_slot[b]
            b_start = b * self.block_size
            b_end = min(self.total_tokens_seen, (b + 1) * self.block_size)
            length = b_end - b_start
            k_parts.append(self._gpu_block_k[:, :, slot, :length, :])
            v_parts.append(self._gpu_block_v[:, :, slot, :length, :])

        k_fetched = torch.cat(k_parts, dim=2)
        v_fetched = torch.cat(v_parts, dim=2)

        self.gpu_keys = k_fetched
        self.gpu_values = v_fetched
        return k_fetched, v_fetched

    def speculative_prefetch(self, query: torch.Tensor) -> list[int]:
        """Speculatively score proxy keys and asynchronously prefetch delta blocks into GPU cache."""
        if self.proxy_k_buf is None or self.total_tokens_seen == 0:
            return []
        target_device = query.device
        head_dim = query.shape[-1]
        rot = self._ensure_rotation_matrix(head_dim, target_device, query.dtype)
        q_rot = torch.matmul(query, rot)
        q_proxy = q_rot[..., : self.d_proxy]
        active_proxy = self.proxy_k_buf[:, :, : self.total_tokens_seen, :]
        _, prefetched_blocks, _ = compute_speculative_block_mask(
            query=q_proxy,
            proxy_keys=active_proxy,
            alpha=self.alpha_threshold,
            block_size=self.block_size,
            max_budget_ratio=self.max_budget_ratio,
            head_dim=query.shape[-1],
        )
        if prefetched_blocks and self.cpu_k_buf is not None:
            bytes_in = self._stage_blocks_to_gpu(prefetched_blocks, target_device, query.dtype, async_copy=True)
            self.total_bytes_transferred_pcie += bytes_in
        return prefetched_blocks

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update InfiniGen cache: store full tensors in CPU host DRAM, proxy in VRAM, and prefetch."""
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        target_device = key_states.device
        target_dtype = key_states.dtype
        head_dim = key_states.shape[-1]
        rot_matrix = self._ensure_rotation_matrix(head_dim, target_device, target_dtype, key_states=key_states)

        new_tokens = key_states.shape[-2]
        batch_size = key_states.shape[0]
        num_kv = key_states.shape[1]

        curr = self.total_tokens_seen
        self._ensure_capacity(batch_size, num_kv, head_dim, target_device, target_dtype, curr + new_tokens)

        # Rotated keys for proxy generation
        k_rotated = torch.matmul(key_states, rot_matrix)
        k_proxy_slice = k_rotated[..., : self.d_proxy]

        assert self.proxy_k_buf is not None
        self.proxy_k_buf[:, :, curr : curr + new_tokens, :].copy_(k_proxy_slice)

        # Write to Host CPU DRAM
        assert self.cpu_k_buf is not None and self.cpu_v_buf is not None
        nb = self.cpu_k_buf.is_pinned()
        self.cpu_k_buf[:, :, curr : curr + new_tokens, :].copy_(key_states, non_blocking=nb)
        self.cpu_v_buf[:, :, curr : curr + new_tokens, :].copy_(value_states, non_blocking=nb)

        if new_tokens > 1:
            self._block_to_slot.clear()
            self._lru_blocks.clear()
        elif self._gpu_block_k is not None and self._gpu_block_v is not None:
            tail_block = curr // self.block_size
            if tail_block in self._block_to_slot:
                slot = self._block_to_slot[tail_block]
                offset = curr % self.block_size
                self._gpu_block_k[:, :, slot, offset : offset + 1, :].copy_(key_states)
                self._gpu_block_v[:, :, slot, offset : offset + 1, :].copy_(value_states)

        self.total_tokens_seen += new_tokens

        bytes_offload = (key_states.nelement() + value_states.nelement()) * key_states.element_size()
        self.total_bytes_transferred_pcie += bytes_offload

        if new_tokens == 1 and self.total_tokens_seen > self.block_size:
            self._gpu_prefill_k = None
            self._gpu_prefill_v = None
            from src.techniques.infinigen import _ACTIVE_INFINIGEN_CONFIG

            if _ACTIVE_INFINIGEN_CONFIG.get("enabled", False):
                # SDPA hook calls resolve_active_kv(real_query) immediately after update()
                self.gpu_keys = None
                self.gpu_values = None
                return key_states, value_states
            return self.resolve_active_kv(key_states)

        # Prefill or small sequences: keep transient GPU prefill buffer to avoid O(chunks^2) H2D bounce
        self.gpu_keys = None
        self.gpu_values = None
        if self._gpu_prefill_k is None:
            self._gpu_prefill_k = key_states
            self._gpu_prefill_v = value_states
        else:
            self._gpu_prefill_k = torch.cat([self._gpu_prefill_k, key_states], dim=-2)
            self._gpu_prefill_v = torch.cat([self._gpu_prefill_v, value_states], dim=-2)
        return self._gpu_prefill_k, self._gpu_prefill_v

    def get_seq_length(self) -> int:
        return self.total_tokens_seen

    def get_max_length(self) -> int:
        return self.total_tokens_seen + 8192

    def prune(self) -> None:
        pass

    def reset(self) -> None:
        self.total_tokens_seen = 0
        self.cpu_k_buf = None
        self.cpu_v_buf = None
        self.staging_cpu_k = None
        self.staging_cpu_v = None
        self.proxy_k_buf = None
        self.gpu_keys = None
        self.gpu_values = None
        self._gpu_prefill_k = None
        self._gpu_prefill_v = None
        self._rot_from_q_proj = False
        self._gpu_block_k = None
        self._gpu_block_v = None
        self._block_to_slot.clear()
        self._lru_blocks.clear()
        self._max_gpu_slots = 0
        self._copy_event = None
        self.rotation_matrix = None
        self.capacity = 0
        self.total_bytes_transferred_pcie = 0
        self.total_prefetched_blocks = 0
        self.total_omitted_blocks = 0
        super().reset()


class InfiniGenCache(Cache):
    """Cache manager for InfiniGen speculative layer-ahead KV prefetching."""

    is_infinigen = True

    def __init__(
        self,
        k_proxy_ratio: float = 0.30,
        alpha_threshold: float = 4.0,
        block_size: int = 16,
        max_budget_ratio: float = 0.35,
        gpu_sink_tokens: int = 4,
    ):
        self.k_proxy_ratio = float(k_proxy_ratio)
        self.alpha_threshold = float(alpha_threshold)
        self.block_size = int(block_size)
        self.max_budget_ratio = float(max_budget_ratio)
        self.gpu_sink_tokens = int(gpu_sink_tokens)
        self.hook_handles: list[Any] = []
        self._hooked_modules: set[int] = set()

        super().__init__(
            layer_class_to_replicate=lambda: InfiniGenLayer(
                k_proxy_ratio=self.k_proxy_ratio,
                alpha_threshold=self.alpha_threshold,
                block_size=self.block_size,
                max_budget_ratio=self.max_budget_ratio,
                gpu_sink_tokens=self.gpu_sink_tokens,
            )
        )
        set_active_infinigen_cache(self)

    @property
    def total_bytes_transferred_pcie(self) -> int:
        return sum(getattr(layer, "total_bytes_transferred_pcie", 0) for layer in self.layers)

    @property
    def total_prefetched_blocks(self) -> int:
        return sum(getattr(layer, "total_prefetched_blocks", 0) for layer in self.layers)

    @property
    def total_omitted_blocks(self) -> int:
        return sum(getattr(layer, "total_omitted_blocks", 0) for layer in self.layers)

    def install_speculative_hooks(self, model: Any) -> None:
        """Register speculative forward pre-hooks on model/attention layers for layer-ahead prefetching."""
        layers = getattr(model, "layers", [])
        if len(layers) > 1:
            for idx, layer_mod in enumerate(layers[1:], start=1):
                if id(layer_mod) in self._hooked_modules:
                    continue
                self._hooked_modules.add(id(layer_mod))

                def _make_pre_hook(target_layer_idx: int):
                    def _speculative_pre_hook(module: Any, args: Any, kwargs: Any = None) -> None:
                        if target_layer_idx >= len(self.layers):
                            return
                        cache_layer = self.layers[target_layer_idx]
                        if not (getattr(cache_layer, "is_initialized", False) and cache_layer.total_tokens_seen > cache_layer.block_size):
                            return
                        x = args[0] if (isinstance(args, tuple) and len(args) > 0) else (kwargs.get("hidden_states") if isinstance(kwargs, dict) else args)
                        if not isinstance(x, torch.Tensor) or x.ndim < 2:
                            return
                        q_proj = getattr(module, "q_proj", None)
                        if q_proj is not None and callable(q_proj):
                            h_last = x[..., -1:, :]
                            q_lin = q_proj(h_last)
                            hd = cache_layer.rotation_matrix.shape[0] if cache_layer.rotation_matrix is not None else q_lin.shape[-1]
                            num_q = max(1, q_lin.shape[-1] // hd)
                            q_spec = q_lin.view(q_lin.shape[0], 1, num_q, hd).transpose(1, 2)
                            cache_layer.speculative_prefetch(q_spec)
                    return _speculative_pre_hook

                handle = layer_mod.register_forward_pre_hook(_make_pre_hook(idx), with_kwargs=True)
                self.hook_handles.append(handle)

    def ensure_attention_pre_hook(self, attn_module: Any, layer_idx: int) -> None:
        """Lazy-register speculative pre-hook directly on an attention module during live execution."""
        if id(attn_module) in self._hooked_modules:
            return
        q_proj = getattr(attn_module, "q_proj", None)
        if q_proj is None:
            return
        self._hooked_modules.add(id(attn_module))

        def _attn_pre_hook(module: Any, args: Any, kwargs: Any = None) -> None:
            if layer_idx >= len(self.layers):
                return
            cache_layer = self.layers[layer_idx]
            if not (getattr(cache_layer, "is_initialized", False) and cache_layer.total_tokens_seen > cache_layer.block_size):
                return
            x = args[0] if (isinstance(args, tuple) and len(args) > 0) else (kwargs.get("hidden_states") if isinstance(kwargs, dict) else args)
            if not isinstance(x, torch.Tensor) or x.ndim < 2:
                return
            h_last = x[..., -1:, :]
            q_lin = module.q_proj(h_last)
            hd = cache_layer.rotation_matrix.shape[0] if cache_layer.rotation_matrix is not None else q_lin.shape[-1]
            num_q = max(1, q_lin.shape[-1] // hd)
            q_spec = q_lin.view(q_lin.shape[0], 1, num_q, hd).transpose(1, 2)
            cache_layer.speculative_prefetch(q_spec)

        handle = attn_module.register_forward_pre_hook(_attn_pre_hook, with_kwargs=True)
        self.hook_handles.append(handle)

    def reset(self) -> None:
        """Cleanly unregister forward pre-hooks and reset layers."""
        for handle in self.hook_handles:
            try:
                handle.remove()
            except Exception:
                pass
        self.hook_handles.clear()
        self._hooked_modules.clear()
        for layer in self.layers:
            if hasattr(layer, "reset"):
                layer.reset()
        super().reset()

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.layers):
            return 0
        return self.layers[layer_idx].get_seq_length()

    def get_max_length(self) -> int:
        if not self.layers:
            return 32768
        return self.layers[0].get_max_length()

    def __iter__(self) -> Iterator[tuple[Any, Any, Any]]:
        for layer in self.layers:
            yield getattr(layer, "keys", None), getattr(layer, "values", None), None
