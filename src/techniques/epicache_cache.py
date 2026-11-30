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
        self.layer_budget: int = self.sensitivity_budget

        self._original_positions: torch.Tensor | None = None
        self.total_tokens_seen: int = 0
        self.episode_bank: dict[int, dict[str, Any]] = {}
        self._next_ep_idx: int = 0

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
        if new_tokens >= 16:
            num_episodes = 4
            tokens_per_ep = max(1, new_tokens // num_episodes)
            ep_budget = max(1, self.layer_budget // num_episodes)
            use_pin = bool(torch.cuda.is_available())
            for ep in range(num_episodes):
                ep_start = ep * tokens_per_ep
                ep_end = (ep + 1) * tokens_per_ep if ep < num_episodes - 1 else new_tokens
                if ep_end > ep_start:
                    ep_k = key_states[:, :, ep_start:ep_end, :]
                    ep_v = value_states[:, :, ep_start:ep_end, :]
                    ep_k_p, ep_v_p, ep_ret_idx = evict_block_prefill(
                        ep_k,
                        ep_v,
                        budget=ep_budget,
                        sink_tokens=min(self.sink_tokens, ep_budget),
                        recent_window=min(self.recent_window, ep_budget),
                    )
                    medoid = ep_k_p.mean(dim=(0, 1, 2)).detach().cpu()
                    k_cpu = ep_k_p.detach().cpu()
                    v_cpu = ep_v_p.detach().cpu()
                    if use_pin:
                        k_cpu = k_cpu.pin_memory()
                        v_cpu = v_cpu.pin_memory()
                    ep_pos = new_pos[ep_ret_idx].detach().cpu()
                    ep_id = self._next_ep_idx
                    self._next_ep_idx += 1
                    self.episode_bank[ep_id] = {
                        "k_cpu": k_cpu,
                        "v_cpu": v_cpu,
                        "positions": ep_pos,
                        "medoid": medoid,
                        "tokens": int(ep_k_p.shape[-2]),
                    }
                    if cache is not None and self.layer_idx == 0:
                        cache.episode_bank[ep_id] = {
                            "centroid": medoid,
                            "tokens": int(ep_k_p.shape[-2]),
                        }

        if new_tokens == 1 and self.keys.shape[-2] > self.layer_budget:
            self.prune()

        return self.keys, self.values

    def resolve_routed_kv(self, ep_idx: int, device: Any) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Transfer routed episode KV from pinned CPU RAM to GPU and merge with GPU sinks/recent."""
        ep_data = self.episode_bank.get(ep_idx)
        if ep_data is None:
            assert self.keys is not None and self.values is not None
            return self.keys, self.values, 0
        k_gpu = ep_data["k_cpu"].to(device=device, non_blocking=False)
        v_gpu = ep_data["v_cpu"].to(device=device, non_blocking=False)
        transferred_bytes = (
            k_gpu.nelement() * k_gpu.element_size() + v_gpu.nelement() * v_gpu.element_size()
        )
        if self.keys is not None and self.values is not None:
            k_active = torch.cat([k_gpu, self.keys], dim=-2)
            v_active = torch.cat([v_gpu, self.values], dim=-2)
            return k_active, v_active, transferred_bytes
        return k_gpu, v_gpu, transferred_bytes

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
        self.episode_bank.clear()
        self._next_ep_idx = 0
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
        self.routed_episodes: int = 0
        self.pcie_transfer_bytes: int = 0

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
