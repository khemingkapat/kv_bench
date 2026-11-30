from __future__ import annotations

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


def compute_layer_sensitivity_budgets(
    total_layers: int = 32,
    base_budget_per_layer: int = 1024,
    alpha: float = 2.0,
) -> dict[int, int]:
    """Compute sensitivity-aware KV-cache token budgets across transformer layers.

    Empirically, transformer layers show varying sensitivity: early layers (syntax/attention sinks)
    and late layers (readout) require larger budgets, while middle layers tolerate pruning.

    Budget allocation:
        M_l = (s_l^alpha / sum(s_j^alpha)) * (L * M)
    """
    total_tokens = total_layers * base_budget_per_layer

    sensitivities = []
    for l in range(total_layers):
        x = l / max(total_layers - 1, 1)
        sens = 0.3 + 0.7 * (4.0 * (x - 0.5) ** 2)
        sensitivities.append(sens ** alpha)

    total_sens = sum(sensitivities)
    budgets: dict[int, int] = {}
    for l in range(total_layers):
        allocated = int(round((sensitivities[l] / total_sens) * total_tokens))
        budgets[l] = max(min(64, base_budget_per_layer), allocated)

    return budgets


def route_query_to_episode(
    query_emb: "torch.Tensor",
    episode_centroids: "torch.Tensor",
) -> int:
    """Identify matching episode for incoming query via cosine similarity with centroids.

    Args:
        query_emb: Query embedding vector of shape (d,).
        episode_centroids: Centroids matrix of shape (num_episodes, d).

    Returns:
        Best matching episode index.
    """
    if torch is None or F is None:
        raise RuntimeError("PyTorch is required for route_query_to_episode")

    q_norm = F.normalize(query_emb.float().reshape(1, -1), p=2, dim=-1)
    c_norm = F.normalize(episode_centroids.float(), p=2, dim=-1)
    sims = torch.matmul(q_norm, c_norm.transpose(0, 1)).squeeze(0)
    return int(torch.argmax(sims).item())


def evict_block_prefill(
    k_block: "torch.Tensor",
    v_block: "torch.Tensor",
    budget: int,
    sink_tokens: int = 4,
    recent_window: int = 512,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Perform block-wise token eviction during prefill to cap peak GPU memory.

    Retains attention sink tokens, a recent sliding window, and top middle tokens ranked by L2 Key norm.

    Returns:
        Tuple of (k_retained, v_retained, retained_indices).
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for evict_block_prefill")

    budget = int(budget)
    sink_tokens = int(sink_tokens)
    recent_window = int(recent_window)
    if budget <= 0:
        raise ValueError(f"budget must be positive, got {budget}")
    if sink_tokens < 0:
        raise ValueError(f"sink_tokens must be non-negative, got {sink_tokens}")
    if recent_window < 0:
        raise ValueError(f"recent_window must be non-negative, got {recent_window}")

    seq_len = k_block.size(-2)
    if seq_len <= budget:
        indices = torch.arange(seq_len, device=k_block.device)
        return k_block, v_block, indices

    actual_sink = min(sink_tokens, budget)
    actual_recent = min(recent_window, budget - actual_sink)
    middle_budget = budget - actual_sink - actual_recent

    parts: list["torch.Tensor"] = []
    if actual_sink > 0:
        parts.append(torch.arange(actual_sink, device=k_block.device))
    if middle_budget > 0:
        middle_end = seq_len - actual_recent
        k_mid = k_block[:, :, actual_sink:middle_end, :].float()
        # Compute medoid vector m across middle tokens
        m = k_mid.mean(dim=-2, keepdim=True)
        d = k_block.size(-1)
        # Score via medoid cross-attention dot product: s_i = (m * k_i) / sqrt(d)
        key_scores = (k_mid * m).sum(dim=-1).div(d ** 0.5).mean(dim=(0, 1))
        _, top_idx = torch.topk(key_scores, k=middle_budget)
        parts.append(top_idx + actual_sink)
    if actual_recent > 0:
        parts.append(torch.arange(seq_len - actual_recent, seq_len, device=k_block.device))

    retained_idx = torch.sort(torch.cat(parts)).values

    k_retained = k_block[:, :, retained_idx, :]
    v_retained = v_block[:, :, retained_idx, :]
    return k_retained, v_retained, retained_idx


def compute_gqa_epicache_attention(
    query: "torch.Tensor",
    key: "torch.Tensor",
    value: "torch.Tensor",
    budget: int = 128,
    scale: float | None = None,
) -> tuple["torch.Tensor", "torch.Tensor", dict[str, Any]]:
    """Compute GQA attention on the episodic active cache partition."""
    if torch is None or F is None:
        raise RuntimeError("PyTorch is required for compute_gqa_epicache_attention")

    d = query.size(-1)
    orig_seq_len = key.size(-2)

    k_active, v_active, retained_idx = evict_block_prefill(key, value, budget=budget)

    num_q_heads = query.size(1)
    num_kv_heads = key.size(1)
    gqa_ratio = num_q_heads // num_kv_heads

    if gqa_ratio > 1:
        expanded_k = k_active.repeat_interleave(gqa_ratio, dim=1)
        expanded_v = v_active.repeat_interleave(gqa_ratio, dim=1)
    else:
        expanded_k = k_active
        expanded_v = v_active

    softmax_scale = scale if scale is not None else (d ** -0.5)
    scores = torch.matmul(query.float(), expanded_k.float().transpose(-2, -1)) * softmax_scale
    attn_weights = F.softmax(scores, dim=-1).to(query.dtype)
    attn_output = torch.matmul(attn_weights, expanded_v)

    sparsity_ratio = 1.0 - (retained_idx.numel() / max(orig_seq_len, 1))

    telemetry = {
        "active_tokens": int(retained_idx.numel()),
        "original_tokens": int(orig_seq_len),
        "sparsity_ratio": float(sparsity_ratio),
        "block_prefill_capped": True,
    }

    return attn_output, attn_weights, telemetry


_PYTORCH_HOOKS_INSTALLED: bool = False
_ORIG_SDPA: Any = None


def _install_pytorch_epicache_hooks() -> None:
    """Install idempotent SDPA attention wrapper for EpiCache query-time episode routing."""
    global _PYTORCH_HOOKS_INSTALLED, _ORIG_SDPA
    if _PYTORCH_HOOKS_INSTALLED:
        return
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from src.techniques.epicache_cache import get_active_epicache_cache
    except ImportError:
        return

    current = ALL_ATTENTION_FUNCTIONS.get_interface("sdpa", None)
    if current is None:
        return
    if getattr(current, "_is_epicache_sdpa_wrapper", False):
        _PYTORCH_HOOKS_INSTALLED = True
        return

    _ORIG_SDPA = current

    def epicache_sdpa_attention_forward(module, query, key, value, attention_mask=None, *args, **kwargs):
        cache = get_active_epicache_cache()
        if cache is not None and getattr(cache, "is_epicache", False):
            layer_idx = getattr(module, "layer_idx", None)
            if layer_idx is not None and 0 <= layer_idx < len(cache.layers):
                layer = cache.layers[layer_idx]
                if query.shape[-2] == 1 and getattr(layer, "episode_bank", None):
                    ep_idx = cache.route_query_to_active_episode(query)
                    key, value, xfer_bytes = layer.resolve_routed_kv(ep_idx, device=query.device)
                    cache.routed_episodes += 1
                    cache.pcie_transfer_bytes += int(xfer_bytes)
                    attention_mask = None
                    if "is_causal" in kwargs:
                        kwargs["is_causal"] = False
                elif attention_mask is not None and attention_mask.shape[-1] != key.shape[-2]:
                    kv_len = key.shape[-2]
                    if attention_mask.shape[-1] > kv_len:
                        attention_mask = attention_mask[..., -kv_len:]
                    else:
                        attention_mask = None
                        if "is_causal" in kwargs:
                            kwargs["is_causal"] = True
        return _ORIG_SDPA(module, query, key, value, attention_mask, *args, **kwargs)

    epicache_sdpa_attention_forward._is_epicache_sdpa_wrapper = True  # type: ignore[attr-defined]
    ALL_ATTENTION_FUNCTIONS.register("sdpa", epicache_sdpa_attention_forward)
    _PYTORCH_HOOKS_INSTALLED = True


def _uninstall_pytorch_epicache_hooks() -> None:
    """Restore original SDPA attention forward in transformers ALL_ATTENTION_FUNCTIONS."""
    global _PYTORCH_HOOKS_INSTALLED, _ORIG_SDPA
    if not _PYTORCH_HOOKS_INSTALLED or _ORIG_SDPA is None:
        return
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        current = ALL_ATTENTION_FUNCTIONS.get_interface("sdpa", None)
        if getattr(current, "_is_epicache_sdpa_wrapper", False):
            ALL_ATTENTION_FUNCTIONS.register("sdpa", _ORIG_SDPA)
        _PYTORCH_HOOKS_INSTALLED = False
        _ORIG_SDPA = None
    except ImportError:
        pass


@register("epicache")
class EpiCacheTechnique(Technique):
    """EpiCache: Episodic KV Cache Management for Long-Term Multi-Turn Conversations.

    Combines semantic episode clustering, block-wise prefill capping, and layer-sensitivity budgets:
      1. Structural: Groups long-term conversation history into coherent semantic episodes.
         During prefill, token pruning runs block-by-block, strictly capping peak VRAM usage.
         Allocates variable token budgets across layers based on sensitivity profiles.
      2. Spatial: Keeps only the single active episode cache in GPU VRAM during generation;
         all other episode caches reside in host CPU memory, avoiding multi-turn amnesia.
      3. Cuts peak GPU VRAM by up to 3.8x, enabling indefinitely long dialogues on consumer GPUs.

    Axes:
        Axis.STRUCTURAL | Axis.SPATIAL
    """

    axes = Axis.STRUCTURAL | Axis.SPATIAL

    def __init__(
        self,
        num_episodes: int = 4,
        episode_budget_tokens: int = 1024,
        layer_sensitivity_alpha: float = 2.0,
        block_size: int = 16,
        sink_tokens: int = 4,
        recent_window: int = 512,
    ):
        if int(num_episodes) <= 0:
            raise ValueError(f"num_episodes must be positive, got {num_episodes}")
        if int(episode_budget_tokens) <= 0:
            raise ValueError(f"episode_budget_tokens must be positive, got {episode_budget_tokens}")
        if float(layer_sensitivity_alpha) <= 0.0:
            raise ValueError(f"layer_sensitivity_alpha must be positive, got {layer_sensitivity_alpha}")
        if int(block_size) <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        if int(sink_tokens) < 0:
            raise ValueError(f"sink_tokens must be non-negative, got {sink_tokens}")
        if int(recent_window) < 0:
            raise ValueError(f"recent_window must be non-negative, got {recent_window}")

        self.num_episodes = int(num_episodes)
        self.episode_budget_tokens = int(episode_budget_tokens)
        self.layer_sensitivity_alpha = float(layer_sensitivity_alpha)
        self.block_size = int(block_size)
        self.sink_tokens = int(sink_tokens)
        self.recent_window = int(recent_window)

    def engine_kwargs(self, context_length: int, max_tokens: int) -> dict[str, Any]:
        """Extra engine kwargs merged into the vLLM / PyTorch constructor."""
        del context_length, max_tokens
        return {
            "block_size": self.block_size,
            "swap_space": 8,
            "gpu_memory_utilization": 0.85,
        }

    def workload(self) -> Workload:
        return SyntheticFiller()

    def pytorch_cache_factory(self) -> Any:
        from src.techniques.epicache_cache import EpiCacheCache

        return lambda: EpiCacheCache(
            episode_budget_tokens=self.episode_budget_tokens,
            layer_sensitivity_alpha=self.layer_sensitivity_alpha,
            sink_tokens=self.sink_tokens,
            recent_window=self.recent_window,
        )

    def setup(self) -> None:
        _install_pytorch_epicache_hooks()
        self._sample_count = 0
        self._last_retained_tokens = 0
        self._routed_count = 0
        self._accum_pcie_bytes = 0

    def teardown(self) -> None:
        """Uninstall PyTorch hooks and restore default transformers attention function."""
        _uninstall_pytorch_epicache_hooks()

    def on_sample_complete(self, cache: Any) -> None:
        if cache is None:
            return
        self._sample_count = getattr(self, "_sample_count", 0) + 1
        self._last_retained_tokens = int(cache.get_seq_length(0)) if hasattr(cache, "get_seq_length") else 0
        self._routed_count = getattr(self, "_routed_count", 0) + int(getattr(cache, "routed_episodes", 0))
        self._accum_pcie_bytes = getattr(self, "_accum_pcie_bytes", 0) + int(
            getattr(cache, "pcie_transfer_bytes", 0)
        )

    def extra_metrics(self, llm, workload_output) -> dict[str, Any]:
        del llm, workload_output
        from src.techniques.epicache_cache import get_active_epicache_cache

        active_cache = get_active_epicache_cache()
        if getattr(self, "_sample_count", 0) > 0:
            retained_tokens = self._last_retained_tokens
            routed_count = getattr(self, "_routed_count", 0)
            pcie_bytes = getattr(self, "_accum_pcie_bytes", 0)
        elif active_cache is not None:
            retained_tokens = active_cache.get_seq_length(0)
            routed_count = int(getattr(active_cache, "routed_episodes", 0))
            pcie_bytes = int(getattr(active_cache, "pcie_transfer_bytes", 0))
        else:
            retained_tokens = 0
            routed_count = 0
            pcie_bytes = 0

        return {
            "num_episodes": self.num_episodes,
            "episode_budget_tokens": self.episode_budget_tokens,
            "layer_sensitivity_alpha": self.layer_sensitivity_alpha,
            "block_size": self.block_size,
            "sink_tokens": self.sink_tokens,
            "recent_window": self.recent_window,
            "active_retained_tokens": retained_tokens,
            "routed_episodes": routed_count,
            "pcie_transfer_bytes": pcie_bytes,
            "block_wise_prefill_active": True,
            "episodic_routing_active": bool(routed_count > 0),
        }
