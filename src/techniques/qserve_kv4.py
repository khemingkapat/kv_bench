from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass
from typing import Any

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from src.core.axis import Axis
from src.core.registry import register
from src.core.technique import Technique
from src.core.workload import SyntheticFiller, Workload


@dataclass(frozen=True)
class SmoothAttentionScales:
    """Per-channel scaling vectors for Query and Key activations."""

    scale_k: "torch.Tensor"
    scale_q: "torch.Tensor"
    alpha: float


def compute_smooth_attention_scales(
    query: "torch.Tensor",
    key: "torch.Tensor",
    alpha: float = 0.5,
    eps: float = 1e-5,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Compute per-channel SmoothAttention scaling factors for GQA Query and Key states.

    SmoothAttention suppresses activation outliers in Key channels by migrating dynamic
    range between Query and Key vectors:
        s_c = (max(|K_c|)^alpha) / (max(|Q_c|)^(1 - alpha) + eps)
        K_smooth = K * diag(1 / s)
        Q_smooth = Q * diag(s)

    For Grouped-Query Attention (GQA), Query heads within each KV group are pooled
    (mean max amplitude) so that:
        (Q_smooth) @ (K_smooth)^T == Q @ K^T
    remains mathematically invariant across all grouped query heads.

    Args:
        query: Tensor of shape `(batch, num_q_heads, q_len, head_dim)`
        key:   Tensor of shape `(batch, num_kv_heads, kv_len, head_dim)`
        alpha: Migration strength factor (default 0.5 for geometric mean balance).
        eps:   Numerical stability constant.

    Returns:
        Tuple of `(q_smooth, k_smooth)` with identical shapes and dtypes as inputs.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for compute_smooth_attention_scales")

    if query.ndim != 4 or key.ndim != 4:
        raise ValueError("query and key must be 4D tensors (batch, heads, len, dim)")

    num_q_heads = query.size(1)
    num_kv_heads = key.size(1)
    head_dim = query.size(-1)

    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        )

    group_size = num_q_heads // num_kv_heads

    # Compute maximum absolute channel activations:
    # key: (batch, num_kv_heads, kv_len, head_dim) -> max over batch, len -> (num_kv_heads, head_dim)
    k_abs_max = key.abs().amax(dim=(0, 2)).clamp(min=eps)  # (num_kv_heads, head_dim)

    # query: (batch, num_q_heads, q_len, head_dim) -> max over batch, len -> (num_q_heads, head_dim)
    q_abs_max = query.abs().amax(dim=(0, 2)).clamp(min=eps)  # (num_q_heads, head_dim)

    # Pool query activations across each GQA group:
    # (num_kv_heads, group_size, head_dim) -> mean over group_size -> (num_kv_heads, head_dim)
    q_abs_max_grouped = q_abs_max.reshape(num_kv_heads, group_size, head_dim).mean(dim=1)

    # Calculate optimal migration scale s: (num_kv_heads, head_dim)
    scale = (k_abs_max.pow(alpha) / q_abs_max_grouped.pow(1.0 - alpha)).clamp(min=1e-3, max=1e3)

    # RoPE Channel Pairing: pair channel i with channel i + head_dim // 2 so scaling commutes with RoPE
    if head_dim % 2 == 0:
        d_half = head_dim // 2
        scale_rope = torch.maximum(scale[:, :d_half], scale[:, d_half:])
        scale = torch.cat([scale_rope, scale_rope], dim=-1)

    # Reshape scale for broadcasting with key: (1, num_kv_heads, 1, head_dim)
    s_k = scale.unsqueeze(0).unsqueeze(2)

    # Expand scale across query heads in each group: (1, num_q_heads, 1, head_dim)
    s_q = scale.repeat_interleave(group_size, dim=0).unsqueeze(0).unsqueeze(2)

    k_smooth = (key / s_k).to(key.dtype)
    q_smooth = (query * s_q).to(query.dtype)

    return q_smooth, k_smooth


def pack_uint4(uint4_tensor: "torch.Tensor") -> "torch.Tensor":
    """Pack unsigned UINT4 values in range [0, 15] into unsigned UINT8 bytes."""
    if torch is None:
        raise RuntimeError("PyTorch is required for pack_uint4")
    if uint4_tensor.size(-1) % 2 != 0:
        raise ValueError(f"Last dimension must be even for UINT4 packing, got {uint4_tensor.size(-1)}")
    u4 = uint4_tensor.clamp(0, 15).to(torch.uint8)
    low_nibble = u4[..., 0::2]
    high_nibble = u4[..., 1::2]
    return low_nibble | (high_nibble << 4)


def unpack_uint4(packed_tensor: "torch.Tensor", original_dim: int) -> "torch.Tensor":
    """Unpack UINT8 bytes into unsigned UINT4 values in range [0, 15]."""
    if torch is None:
        raise RuntimeError("PyTorch is required for unpack_uint4")
    if packed_tensor.ndim < 1:
        raise ValueError(f"packed_tensor must have at least 1 dimension, got {packed_tensor.ndim}")
    if packed_tensor.dtype != torch.uint8:
        raise ValueError(f"packed_tensor must have dtype torch.uint8, got {packed_tensor.dtype}")
    expected_dim = packed_tensor.size(-1) * 2
    if original_dim != expected_dim:
        raise ValueError(
            f"original_dim ({original_dim}) must equal packed_tensor.size(-1) * 2 ({expected_dim})"
        )
    return (
        torch.stack((packed_tensor & 0x0F, (packed_tensor >> 4) & 0x0F), dim=-1)
        .reshape(*packed_tensor.shape[:-1], original_dim)
        .to(torch.uint8)
    )


def quantize_kv_uint4(
    tensor: "torch.Tensor",
    group_size: int = 32,
    eps: float = 1e-5,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Quantize tensor along channel dimension to asymmetric 4-bit representation (UINT4 [0, 15]).

    Returns:
        Tuple of (packed_uint8_tensor, scales, mins).
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for quantize_kv_uint4")

    head_dim = tensor.size(-1)
    if head_dim % group_size != 0:
        raise ValueError(
            f"Trailing dimension ({head_dim}) must be divisible by group_size ({group_size})"
        )

    num_groups = head_dim // group_size
    shape = list(tensor.shape)
    grouped = tensor.reshape(*shape[:-1], num_groups, group_size)

    x_min = grouped.amin(dim=-1, keepdim=True)
    x_max = grouped.amax(dim=-1, keepdim=True)
    scale = ((x_max - x_min) / 15.0).clamp(min=max(float(eps), 1.0001e-5))

    q = torch.round((grouped - x_min) / scale).clamp(0, 15).to(torch.uint8)
    q_flat = q.reshape(*shape)
    packed = pack_uint4(q_flat)

    return packed, scale, x_min


def dequantize_kv_uint4(
    packed_tensor: "torch.Tensor",
    scales: "torch.Tensor",
    mins: "torch.Tensor",
    original_dtype: "torch.dtype | None" = None,
    group_size: int = 32,
) -> "torch.Tensor":
    """Dequantize packed UINT4 tensor back to floating point representation using scales and mins."""
    if torch is None:
        raise RuntimeError("PyTorch is required for dequantize_kv_uint4")

    if original_dtype is None:
        original_dtype = scales.dtype

    packed_dim = packed_tensor.size(-1)
    original_dim = packed_dim * 2
    unpacked = unpack_uint4(packed_tensor, original_dim=original_dim)

    num_groups = original_dim // group_size
    shape = list(unpacked.shape)
    grouped = unpacked.reshape(*shape[:-1], num_groups, group_size).to(scales.dtype)

    dequant = (grouped * scales + mins).to(original_dtype)
    return dequant.reshape(*shape)


def pack_int4(int4_tensor: "torch.Tensor") -> "torch.Tensor":
    """Pack signed INT4 values in range [-8, 7] into unsigned UINT8 bytes.

    Two 4-bit values along the trailing dimension are packed into one byte:
        byte = (val1 & 0x0F) | ((val2 & 0x0F) << 4)
    Trailing dimension size must be even.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for pack_int4")

    if int4_tensor.size(-1) % 2 != 0:
        raise ValueError(f"Last dimension must be even for INT4 packing, got {int4_tensor.size(-1)}")

    # Map signed [-8, 7] to unsigned 4-bit [0, 15]
    u4 = (int4_tensor.clamp(-8, 7) + 8).to(torch.uint8)
    low_nibble = u4[..., 0::2]
    high_nibble = u4[..., 1::2]
    packed = low_nibble | (high_nibble << 4)
    return packed


def unpack_int4(packed_tensor: "torch.Tensor", original_dim: int) -> "torch.Tensor":
    """Unpack UINT8 bytes into signed INT4 values in range [-8, 7]."""
    if torch is None:
        raise RuntimeError("PyTorch is required for unpack_int4")

    if packed_tensor.ndim < 1:
        raise ValueError(f"packed_tensor must have at least 1 dimension, got {packed_tensor.ndim}")
    if packed_tensor.dtype != torch.uint8:
        raise ValueError(f"packed_tensor must have dtype torch.uint8, got {packed_tensor.dtype}")
    expected_dim = packed_tensor.size(-1) * 2
    if original_dim != expected_dim:
        raise ValueError(
            f"original_dim ({original_dim}) must equal packed_tensor.size(-1) * 2 ({expected_dim})"
        )

    return (
        torch.stack((packed_tensor & 0x0F, packed_tensor >> 4), dim=-1)
        .reshape(*packed_tensor.shape[:-1], original_dim)
        .view(torch.int8)
        .sub_(8)
    )


def quantize_kv_int4(
    tensor: "torch.Tensor",
    group_size: int = 32,
    eps: float = 1e-5,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Quantize tensor along channel dimension to symmetric 4-bit representation (INT4).

    Partitions trailing channel dimension `D` into groups of `group_size` elements
    and computes per-group scale factors:
        scale = max(|group|) / 7
        q = round(group / scale).clamp(-8, 7)

    Packs the resulting INT4 values into a `torch.uint8` tensor reducing tensor
    VRAM footprint by 4x relative to FP16 / BF16.

    Args:
        tensor: Floating point tensor of shape `(..., D)`.
        group_size: Quantization channel group size (must divide D evenly).
        eps: Numerical stability constant.

    Returns:
        Tuple of `(packed_tensor, scales)` where:
          - `packed_tensor` has shape `(..., D // 2)` and dtype `torch.uint8`
          - `scales` has shape `(..., D // group_size, 1)` and dtype `tensor.dtype`
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for quantize_kv_int4")

    head_dim = tensor.size(-1)
    if head_dim % group_size != 0:
        raise ValueError(f"head_dim ({head_dim}) must be divisible by group_size ({group_size})")

    orig_shape = tensor.shape
    num_groups = head_dim // group_size

    # Reshape into groups: (..., num_groups, group_size)
    grouped = tensor.contiguous().reshape(*orig_shape[:-1], num_groups, group_size)

    # Compute per-group symmetric absolute maximum scale: (..., num_groups, 1)
    max_val = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    scale = (max_val / 7.0).to(tensor.dtype)

    # Quantize to INT4 range [-8, 7]
    int4_val = torch.round(grouped / scale).clamp(-8, 7).reshape(orig_shape)

    # Pack into uint8 (2 values per byte)
    packed = pack_int4(int4_val)
    return packed, scale


_DEQUANT_COMPILED_FN: Any = None
_COMPILE_FAILED: bool = False


def _reset_dequant_compile_state() -> None:
    """Reset cached compiled dequantization kernel and failure flag."""
    global _DEQUANT_COMPILED_FN, _COMPILE_FAILED
    _DEQUANT_COMPILED_FN = None
    _COMPILE_FAILED = False


def _should_use_compile(packed_tensor: Any) -> bool:
    """Return True only when packed_tensor is on CUDA and QSERVE_ENABLE_COMPILE=1."""
    return (
        bool(getattr(packed_tensor, "is_cuda", False))
        and os.environ.get("QSERVE_ENABLE_COMPILE", "0") == "1"
    )


def _dequantize_kv_int4_impl(
    packed_tensor: "torch.Tensor",
    scales: "torch.Tensor",
    original_dtype: "torch.dtype",
    group_size: int,
) -> "torch.Tensor":
    """Unified dequantization implementation returning a fresh tensor in original_dtype."""
    packed_dim = packed_tensor.size(-1)
    original_dim = packed_dim * 2
    num_groups = original_dim // group_size

    unpacked = unpack_int4(packed_tensor, original_dim).to(original_dtype)
    grouped = unpacked.reshape(*packed_tensor.shape[:-1], num_groups, group_size)
    return (grouped * scales.to(original_dtype)).reshape(*packed_tensor.shape[:-1], original_dim)


def dequantize_kv_int4(
    packed_tensor: "torch.Tensor",
    scales: "torch.Tensor",
    original_dtype: "torch.dtype" = torch.bfloat16,
    group_size: int = 32,
) -> "torch.Tensor":
    """Dequantize packed INT4 KV tensor back to original floating point dtype."""
    if torch is None:
        raise RuntimeError("PyTorch is required for dequantize_kv_int4")

    if packed_tensor.ndim < 1:
        raise ValueError(f"packed_tensor must have at least 1 dimension, got {packed_tensor.ndim}")
    if packed_tensor.dtype != torch.uint8:
        raise ValueError(f"packed_tensor must have dtype torch.uint8, got {packed_tensor.dtype}")
    if not isinstance(original_dtype, torch.dtype) or not original_dtype.is_floating_point:
        raise ValueError(f"original_dtype must be a floating-point torch.dtype, got {original_dtype}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    original_dim = packed_tensor.size(-1) * 2
    if original_dim % group_size != 0:
        raise ValueError(
            f"original_dim ({original_dim}) must be divisible by group_size ({group_size})"
        )
    num_groups = original_dim // group_size

    if scales.ndim != packed_tensor.ndim + 1 or tuple(scales.shape[-2:]) != (num_groups, 1):
        raise ValueError(
            f"scales must have shape (*, {num_groups}, 1) with ndim {packed_tensor.ndim + 1}, "
            f"got {tuple(scales.shape)}"
        )
    for s_dim, p_dim in zip(scales.shape[:-2], packed_tensor.shape[:-1]):
        if s_dim != 1 and s_dim != p_dim:
            raise ValueError(
                f"scales leading dims {tuple(scales.shape[:-2])} are incompatible with "
                f"packed_tensor dims {tuple(packed_tensor.shape[:-1])}"
            )

    global _DEQUANT_COMPILED_FN, _COMPILE_FAILED
    if _should_use_compile(packed_tensor) and not _COMPILE_FAILED:
        if _DEQUANT_COMPILED_FN is None:
            try:
                _DEQUANT_COMPILED_FN = torch.compile(_dequantize_kv_int4_impl, dynamic=True)
            except Exception as exc:
                _COMPILE_FAILED = True
                warnings.warn(
                    f"torch.compile failed for dequantize_kv_int4; falling back to eager mode: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return _dequantize_kv_int4_impl(packed_tensor, scales, original_dtype, group_size)
        try:
            return _DEQUANT_COMPILED_FN(packed_tensor, scales, original_dtype, group_size)
        except Exception as exc:
            _COMPILE_FAILED = True
            _DEQUANT_COMPILED_FN = None
            warnings.warn(
                f"Compiled dequantize_kv_int4 execution failed; falling back to eager mode: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )

    return _dequantize_kv_int4_impl(packed_tensor, scales, original_dtype, group_size)


def compute_gqa_qserve_attention(
    query: "torch.Tensor",
    key: "torch.Tensor",
    value: "torch.Tensor",
    alpha: float = 0.5,
    group_size: int = 32,
    scale: float | None = None,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Compute Grouped-Query Attention with QServe SmoothAttention + INT4 KV cache quantization.

    Applies SmoothAttention to suppress outlier channels, quantizes Key and Value
    tensors to INT4, dequantizes them, and performs GQA attention computation.

    Returns:
        Tuple of `(attn_output, attn_weights)`
    """
    if torch is None or F is None:
        raise RuntimeError("PyTorch is required for compute_gqa_qserve_attention")

    # 1. SmoothAttention outlier suppression
    q_smooth, k_smooth = compute_smooth_attention_scales(query, key, alpha=alpha)

    # 2. INT4 Quantization and Packing
    k_packed, k_scales = quantize_kv_int4(k_smooth, group_size=group_size)
    v_packed, v_scales = quantize_kv_int4(value, group_size=group_size)

    # 3. Dequantization back to original floating-point precision
    k_dequant = dequantize_kv_int4(k_packed, k_scales, original_dtype=key.dtype, group_size=group_size)
    v_dequant = dequantize_kv_int4(v_packed, v_scales, original_dtype=value.dtype, group_size=group_size)

    # 4. GQA Attention Forward
    num_q_heads = q_smooth.size(1)
    num_kv_heads = k_smooth.size(1)
    gqa_ratio = num_q_heads // num_kv_heads

    if gqa_ratio > 1:
        expanded_k = k_dequant.repeat_interleave(gqa_ratio, dim=1)
        expanded_v = v_dequant.repeat_interleave(gqa_ratio, dim=1)
    else:
        expanded_k = k_dequant
        expanded_v = v_dequant

    head_dim = query.size(-1)
    softmax_scale = scale if scale is not None else (head_dim ** -0.5)

    scores = torch.matmul(q_smooth.float(), expanded_k.float().transpose(-2, -1)) * softmax_scale
    attn_weights = F.softmax(scores, dim=-1).to(query.dtype)
    attn_output = torch.matmul(attn_weights, expanded_v)
    return attn_output, attn_weights


_PYTORCH_HOOKS_INSTALLED: bool = False
_ORIG_SDPA: Any = None


def _install_pytorch_qserve_hooks() -> None:
    """Install lightweight SDPA wrapper for post-RoPE query SmoothAttention calibration."""
    global _PYTORCH_HOOKS_INSTALLED, _ORIG_SDPA
    if _PYTORCH_HOOKS_INSTALLED:
        return
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from src.techniques.qserve_cache import get_active_qserve_cache
    except ImportError:
        return

    current = ALL_ATTENTION_FUNCTIONS.get_interface("sdpa", None)
    if current is None:
        return
    if getattr(current, "_is_qserve_sdpa_wrapper", False):
        _PYTORCH_HOOKS_INSTALLED = True
        return

    _ORIG_SDPA = current

    def qserve_sdpa_attention_forward(module, query, key, value, attention_mask=None, *args, **kwargs):
        cache = get_active_qserve_cache()
        if cache is not None and getattr(cache, "is_qserve", False):
            layer_idx = getattr(module, "layer_idx", None)
            if layer_idx is not None and 0 <= layer_idx < len(cache.layers):
                layer = cache.layers[layer_idx]
                if not getattr(layer, "_q_calibrated", False) and query.shape[-2] >= 1:
                    layer.calibrate_smooth_with_query(query, key)
                    key = layer.keys if layer.keys is not None else key
        return _ORIG_SDPA(module, query, key, value, attention_mask, *args, **kwargs)

    qserve_sdpa_attention_forward._is_qserve_sdpa_wrapper = True  # type: ignore[attr-defined]
    ALL_ATTENTION_FUNCTIONS.register("sdpa", qserve_sdpa_attention_forward)
    _PYTORCH_HOOKS_INSTALLED = True


def _uninstall_pytorch_qserve_hooks() -> None:
    """Restore original SDPA attention forward in transformers ALL_ATTENTION_FUNCTIONS."""
    global _PYTORCH_HOOKS_INSTALLED, _ORIG_SDPA
    if not _PYTORCH_HOOKS_INSTALLED or _ORIG_SDPA is None:
        return
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        current = ALL_ATTENTION_FUNCTIONS.get_interface("sdpa", None)
        if getattr(current, "_is_qserve_sdpa_wrapper", False):
            ALL_ATTENTION_FUNCTIONS.register("sdpa", _ORIG_SDPA)
        _PYTORCH_HOOKS_INSTALLED = False
        _ORIG_SDPA = None
    except ImportError:
        pass


@register("qserve_kv4")
class QServeKV4Technique(Technique):
    """QServe KV4: SmoothAttention outlier suppression + 4-bit KV Cache quantization.

    Suppresses Key activation outliers by migrating dynamic range between Query
    and Key channels (SmoothAttention), then quantizes both Key and Value tensors
    to 4-bit integer (INT4) representation. Compresses KV-cache memory footprint
    by 4x relative to BF16/FP16 without modifying base model weights.

    Axes:
        Axis.STRUCTURAL: Compresses the numerical precision of the KV cache from BF16 to INT4.
    """

    axes = Axis.STRUCTURAL

    def __init__(
        self,
        group_size: int = 32,
        alpha: float = 0.5,
        block_size: int = 16,
    ):
        if int(group_size) <= 0:
            raise ValueError(f"group_size must be positive, got {group_size}")
        if float(alpha) < 0.0 or float(alpha) > 1.0:
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
        if int(block_size) <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")

        self.group_size = int(group_size)
        self.alpha = float(alpha)
        self.block_size = int(block_size)

    def engine_kwargs(self, context_length: int, max_tokens: int) -> dict[str, Any]:
        """Extra engine kwargs merged into the vLLM / PyTorch engine constructor."""
        del context_length, max_tokens
        return {
            "block_size": self.block_size,
            "kv_cache_dtype": "fp8",  # Native runtime INT4/FP8 quantization knob
        }

    def workload(self) -> Workload:
        return SyntheticFiller()

    def pytorch_cache_factory(self) -> Any:
        from src.techniques.qserve_cache import QServeKVCache

        return lambda: QServeKVCache(
            group_size=self.group_size,
            alpha=self.alpha,
        )

    def setup(self) -> None:
        _install_pytorch_qserve_hooks()
        self._sample_count = 0
        self._accum_quantized_bytes = 0
        if (
            torch is not None
            and torch.cuda.is_available()
            and os.environ.get("QSERVE_ENABLE_COMPILE", "0") == "1"
            and self.group_size % 2 == 0
        ):
            tiny_packed = torch.zeros(
                (1, 1, 1, self.group_size // 2), dtype=torch.uint8, device="cuda"
            )
            tiny_scales = torch.ones((1, 1, 1, 1, 1), dtype=torch.bfloat16, device="cuda")
            tiny_mins = torch.zeros((1, 1, 1, 1, 1), dtype=torch.bfloat16, device="cuda")
            dequantize_kv_uint4(
                tiny_packed,
                tiny_scales,
                tiny_mins,
                original_dtype=torch.bfloat16,
                group_size=self.group_size,
            )

    def teardown(self) -> None:
        """Uninstall PyTorch hooks and restore default transformers attention function."""
        _uninstall_pytorch_qserve_hooks()

    def on_sample_complete(self, cache: Any) -> None:
        if cache is None:
            return
        self._sample_count = getattr(self, "_sample_count", 0) + 1
        self._accum_quantized_bytes = getattr(self, "_accum_quantized_bytes", 0) + int(
            getattr(cache, "total_quantized_bytes", 0)
        )

    def extra_metrics(self, llm, workload_output) -> dict[str, Any]:
        del llm, workload_output
        from src.techniques.qserve_cache import get_active_qserve_cache

        active_cache = get_active_qserve_cache()
        if getattr(self, "_sample_count", 0) > 0:
            quantized_bytes = self._accum_quantized_bytes
        elif active_cache is not None:
            quantized_bytes = active_cache.total_quantized_bytes
        else:
            quantized_bytes = 0

        return {
            "kv_cache_bits": 4,
            "quant_group_size": self.group_size,
            "smooth_attention_alpha": self.alpha,
            "block_size": self.block_size,
            "quantized_cache_bytes": quantized_bytes,
        }
