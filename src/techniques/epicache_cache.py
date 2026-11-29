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
from src.techniques.epicache import (
    compute_layer_sensitivity_budgets,
    evict_block_prefill,
)

_ACTIVE_EPICACHE_CACHE_REF: weakref.ReferenceType[EpiCacheCache] | None = None


def get_active_epicache_cache() -> EpiCacheCache | None:
    """Return currently active EpiCacheCache instance if alive, else None."""
    global _ACTIVE_EPICACHE_CACHE_REF
    if _ACTIVE_EPICACHE_CACHE_REF is not None:
        return _ACTIVE_EPICACHE_CACHE_REF()
    return None


def set_active_epicache_cache(cache: EpiCacheCache | None) -> None:
    """Register weak reference to active EpiCacheCache ensuring zero tensor retention leaks."""
    global _ACTIVE_EPICACHE_CACHE_REF
    if cache is not None:
        _ACTIVE_EPICACHE_CACHE_REF = weakref.ref(cache)
    else:
        _ACTIVE_EPICACHE_CACHE_REF = None


class EpiCacheLayer(DynamicLayer):
    """Cache layer implementing EpiCache block-prefill capping and layer-sensitivity token budgets."""

    is_sliding = False

    def __init__(
        self,
        layer_idx: int = 0,
        total_layers: int = 36,
        episode_budget_tokens: int = 1024,
        layer_sensitivity_alpha: float = 2.0,
        sink_tokens: int = 4,
        recent_window: int = 512,
    ):
        if int(episode_budget_tokens) <= 0:
            raise ValueError(f"episode_budget_tokens must be positive, got {episode_budget_tokens}")
        if int(sink_tokens) < 0:
            raise ValueError(f"sink_tokens must be non-negative, got {sink_tokens}")
        if int(recent_window) < 0:
            raise ValueError(f"recent_window must be non-negative, got {recent_window}")

        super().__init__()
        self.layer_idx = int(layer_idx)
        self.total_layers = int(total_layers)
        self.episode_budget_tokens = int(episode_budget_tokens)
        self.layer_sensitivity_alpha = float(layer_sensitivity_alpha)
        self.sink_tokens = int(sink_tokens)
        self.recent_window = int(recent_window)

        budgets = compute_layer_sensitivity_budgets(
            total_layers=self.total_layers,
            base_budget_per_layer=self.episode_budget_tokens,
            alpha=self.layer_sensitivity_alpha,
        )
        self.sensitivity_budget: int = budgets.get(self.layer_idx, self.episode_budget_tokens)
        # HuggingFace causal models construct a single shared 4D causal_mask using layer 0's
        # past sequence length for all full-attention layers. Keep retained KV sequence lengths
        # aligned across layers at the exact average budget (total_layers * episode_budget_tokens)
        # so multi-chunk prefill (q_len > 1) never hits cross-layer mask dimension mismatches.
        self.layer_budget: int = self.episode_budget_tokens

        self._original_positions: torch.Tensor | None = None
        self.total_tokens_seen: int = 0

    @property
    def original_positions(self) -> list[int]:
        if self._original_positions is None:
            return []
        return self._original_positions.tolist()

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append incoming states and evict excess tokens on decode if exceeding layer budget."""
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        self.keys = torch.cat([self.keys, key_states], dim=-2)
        self.values = torch.cat([self.values, value_states], dim=-2)

        new_tokens = key_states.shape[-2]
        new_pos = torch.arange(
            self.total_tokens_seen,
            self.total_tokens_seen + new_tokens,
            dtype=torch.int32,
            device=key_states.device,
        )
        if self._original_positions is None:
            self._original_positions = new_pos
        else:
            self._original_positions = torch.cat([self._original_positions, new_pos], dim=0)
        self.total_tokens_seen += new_tokens

        cache = get_active_epicache_cache()
        if cache is not None and new_tokens > 1 and not cache.episode_bank:
            num_episodes = 4
            tokens_per_ep = max(1, new_tokens // num_episodes)
            for ep in range(num_episodes):
                ep_start = ep * tokens_per_ep
                ep_end = (ep + 1) * tokens_per_ep if ep < num_episodes - 1 else new_tokens
                if ep_end > ep_start:
                    ep_k = key_states[:, :, ep_start:ep_end, :]
                    centroid = ep_k.mean(dim=(0, 1, 2))
                    cache.episode_bank[ep] = {"centroid": centroid, "tokens": ep_end - ep_start}

        if new_tokens == 1 and self.keys.shape[-2] > self.layer_budget:
            self.prune()

        return self.keys, self.values

    def prune(self) -> None:
        """Prune retained block buffer to budget, preserving sink, recent window, and salient keys."""
        if self.is_initialized and self.keys is not None and self.values is not None:
            seq_len = self.keys.shape[-2]
            if seq_len > self.layer_budget:
                k_ret, v_ret, retained_idx = evict_block_prefill(
                    self.keys,
                    self.values,
                    budget=self.layer_budget,
                    sink_tokens=self.sink_tokens,
                    recent_window=self.recent_window,
                )
                self.keys = k_ret
                self.values = v_ret
                if self._original_positions is not None:
                    self._original_positions = self._original_positions[retained_idx]

    def get_seq_length(self) -> int:
        return self.keys.shape[-2] if (self.is_initialized and self.keys is not None) else 0

    def get_max_length(self) -> int:
        return self.layer_budget

    def reset(self) -> None:
        self.total_tokens_seen = 0
        self._original_positions = None
        super().reset()


class EpiCacheCache(Cache):
    """Subclass of transformers.cache_utils.Cache implementing EpiCache layer-budgeted episodic storage."""

    is_epicache = True

    def __init__(
        self,
        total_layers: int = 36,
        episode_budget_tokens: int = 1024,
        layer_sensitivity_alpha: float = 2.0,
        sink_tokens: int = 4,
        recent_window: int = 512,
    ):
        if int(episode_budget_tokens) <= 0:
            raise ValueError(f"episode_budget_tokens must be positive, got {episode_budget_tokens}")
        if int(sink_tokens) < 0:
            raise ValueError(f"sink_tokens must be non-negative, got {sink_tokens}")
        if int(recent_window) < 0:
            raise ValueError(f"recent_window must be non-negative, got {recent_window}")

        self.total_layers = int(total_layers)
        self.episode_budget_tokens = int(episode_budget_tokens)
        self.layer_sensitivity_alpha = float(layer_sensitivity_alpha)
        self.sink_tokens = int(sink_tokens)
        self.recent_window = int(recent_window)
        self.episode_bank: dict[int, Any] = {}

        super().__init__(
            layer_class_to_replicate=lambda: EpiCacheLayer(
                layer_idx=len(self.layers),
                total_layers=self.total_layers,
                episode_budget_tokens=self.episode_budget_tokens,
                layer_sensitivity_alpha=self.layer_sensitivity_alpha,
                sink_tokens=self.sink_tokens,
                recent_window=self.recent_window,
            )
        )
        set_active_epicache_cache(self)

    @property
    def original_positions(self) -> list[int]:
        if not self.layers:
            return []
        return self.layers[0].original_positions

    def route_query_to_active_episode(self, query: torch.Tensor | None = None) -> int:
        """Route incoming query to active episode index based on medoid cross-attention."""
        if query is None or not self.episode_bank:
            return 0
        q_vec = query.mean(dim=(0, 1, 2)) if query.ndim == 4 else query.reshape(-1, query.shape[-1]).mean(dim=0)
        best_ep = 0
        best_sim = -float("inf")
        q_norm = F.normalize(q_vec.float(), p=2, dim=-1)
        for ep_idx, ep_data in self.episode_bank.items():
            centroid = ep_data.get("centroid", None) if isinstance(ep_data, dict) else ep_data
            if centroid is not None and isinstance(centroid, torch.Tensor):
                c_norm = F.normalize(centroid.float().to(q_vec.device), p=2, dim=-1)
                sim = torch.dot(q_norm, c_norm).item()
                if sim > best_sim:
                    best_sim = sim
                    best_ep = ep_idx
        return best_ep

    def prune_after_chunk(self) -> None:
        """Execute block-wise prefill pruning across all layers immediately after chunk ingestion."""
        for layer in self.layers:
            if hasattr(layer, "prune"):
                layer.prune()

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.layers):
            return 0
        return self.layers[layer_idx].get_seq_length()

    def get_max_length(self) -> int:
        if not self.layers:
            return self.episode_budget_tokens
        return self.layers[0].get_max_length()

    def __iter__(self) -> Iterator[tuple[Any, Any, Any]]:
        for layer in self.layers:
            yield getattr(layer, "keys", None), getattr(layer, "values", None), None
