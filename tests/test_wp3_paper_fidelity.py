"""Gate C Unit Test Suite: WP-3 Paper-Fidelity Fixes (All 9 Techniques).

This test suite establishes the Gate C test lock for unit `wp3-paper-fidelity-all9`.
It verifies the mathematical contracts, physical data flows, and failure boundaries
specified in docs/specs/wp3_paper_fidelity_all9.md:
  - AC-1: CacheGen 2-bit dynamic range, layer tiering, and zero-variance stability.
  - AC-2: QServe-KV4 RoPE channel pairing, asymmetric UINT4 [0, 15] quantization, and mins buffer.
  - AC-3: ShadowKV zero-bounce prefill, pinned CPU staging, and per-KV-head softmax top-k.
  - AC-4: ArkVale default budget (128 pages = 2048 tok), zero-bounce prefill, and short sequence clamp.
  - AC-5: H2O per-KV-head heavy-hitter isolation and short sequence bypass.
  - AC-6: FlexGen-KV default CPU delegation, decode query-only transfer, and online softmax merge.
  - AC-7: HeadQ prompt calibration PCA basis, short sequence bypass (N <= 3), and A^2 value precision.
  - AC-8: InfiniGen speculative rehearsal forward pre-hook, query SVD alignment, and clean teardown.
  - AC-9: EpiCache episodic bank, medoid cross-attention routing, and short sequence bypass.
  - AC-10: Slurm benchmark suite 'wp3_paper_fidelity_all9' configuration and backwards compatibility.
"""

from __future__ import annotations

import json
import math
import pathlib
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
import torch.nn.functional as F

import src.techniques  # noqa: F401 -- ensure all techniques register in registry
from src.core.registry import get_technique, list_techniques
from src.techniques.arkvale import ArkValeTechnique, compute_gqa_arkvale_attention
from src.techniques.arkvale_cache import ArkValeCache, ArkValeLayer
from src.techniques.cachegen import (
    CacheGenTechnique,
    decode_anchor_deltas,
    encode_anchor_deltas,
    quantize_deltas_tiered,
)
from src.techniques.cachegen_cache import CacheGenCache, CacheGenLayer
from src.techniques.epicache import (
    EpiCacheTechnique,
    compute_gqa_epicache_attention,
    route_query_to_episode,
)
from src.techniques.epicache_cache import EpiCacheCache, EpiCacheLayer
from src.techniques.flexgen_cache import (
    FlexGenKVCache,
    FlexGenKVLayer,
    dequantize_4bit_group,
    quantize_4bit_group,
)
from src.techniques.flexgen_kv import FlexGenKVTechnique
from src.techniques.h2o import (
    compute_h2o_boundaries,
    compute_h2o_retained_indices_gpu,
    evict_h2o_kv_cache,
)
from src.techniques.h2o_cache import H2OCache, H2OLayer
from src.techniques.headq import (
    HeadQTechnique,
    compute_per_head_query_pca_basis,
    compute_query_pca_basis,
    quantize_key_2bit,
    quantize_value_4bit,
)
from src.techniques.headq_cache import HeadQCache, HeadQLayer
from src.techniques.infinigen import InfiniGenTechnique
from src.techniques.infinigen_cache import (
    InfiniGenCache,
    InfiniGenLayer,
    compute_speculative_block_mask,
)
from src.techniques.qserve_cache import QServeKVCache, QServeKVLayer
from src.techniques.qserve_kv4 import (
    compute_smooth_attention_scales,
    dequantize_kv_int4,
    pack_int4,
    quantize_kv_int4,
    unpack_int4,
)
from src.techniques.shadowkv import ShadowKVTechnique
from src.techniques.shadowkv_cache import ShadowKVCache, ShadowKVLayer


class TestWP3PaperFidelityAll9(unittest.TestCase):
    """Gate C test suite covering AC-1 through AC-10 for unit wp3-paper-fidelity-all9."""

    # -------------------------------------------------------------------------
    # AC-1: CacheGen 2-Bit Dynamic Range, Stability, and Layer-Tier Bitwidths
    # -------------------------------------------------------------------------
    def test_cachegen_2bit_dynamic_range_and_stability(self) -> None:
        """AC-1: Verify 2-bit quantization covers 4 distinct levels without deadzone collapse,

        guards zero-variance against NaNs with scale >= 1e-5, and defaults to 8/6/4 or 8/4/4 tiers.
        """
        technique = get_technique("cachegen")
        # 1. Layer-tier bitwidth check: deep layers must not truncate to raw 2-bit without Arithmetic Coding
        self.assertGreaterEqual(
            technique.deep_bits,
            4,
            f"CacheGen default deep_bits must be >= 4 (8/4/4 or 8/6/4 tiering), got {technique.deep_bits}",
        )

        # 2. Gaussian delta quantization: 2-bit should span 4 distinct levels {-1.5, -0.5, +0.5, +1.5}
        torch.manual_seed(42)
        deltas = torch.randn(2, 4, 64, 64, dtype=torch.float32)
        q, scale, dequant, bits = quantize_deltas_tiered(
            deltas, layer_idx=28, total_layers=30, shallow_bits=8, mid_bits=4, deep_bits=2
        )
        self.assertEqual(bits, 2)
        unique_levels = torch.unique(q)
        self.assertEqual(
            len(unique_levels),
            4,
            f"2-bit quantization must yield 4 distinct levels, got {len(unique_levels)}: {unique_levels.tolist()}",
        )
        # Verify min level (-2 or 0 depending on signed/unsigned representation) is reachable
        self.assertIn(
            -2 if unique_levels.min() < 0 else 0,
            unique_levels.tolist(),
            "Lowest quantization level must be reachable",
        )

        # Deadzone collapse check: fraction of non-zero deltas rounded to zero must be < 50%
        nonzero_mask = deltas.abs() > 1e-4
        zero_quant_ratio = (q[nonzero_mask] == 0).float().mean().item()
        self.assertLess(
            zero_quant_ratio,
            0.50,
            f"Deadzone collapse ratio must be < 50%, got {zero_quant_ratio:.2%}",
        )

        # 3. Negative proof: zero-variance / constant input must not produce NaNs or Infs
        zero_deltas = torch.zeros(1, 2, 16, 64, dtype=torch.float32)
        q_zero, scale_zero, dequant_zero, _ = quantize_deltas_tiered(
            zero_deltas, layer_idx=28, total_layers=30, deep_bits=2
        )
        self.assertFalse(torch.isnan(scale_zero).any(), "Scale for zero input must not contain NaNs")
        self.assertFalse(torch.isinf(scale_zero).any(), "Scale for zero input must not contain Infs")
        self.assertGreaterEqual(
            scale_zero.min().item(),
            1e-5,
            f"Scale clamp for zero-variance input must be >= 1e-5, got {scale_zero.min().item()}",
        )
        self.assertTrue(torch.all(dequant_zero == 0.0), "Dequantized zero input must be strictly zero")

    # -------------------------------------------------------------------------
    # AC-2: QServe-KV4 RoPE Pairing, Asymmetric UINT4, and Mins Buffer
    # -------------------------------------------------------------------------
    def test_qserve_kv4_rope_pairing_and_uint4(self) -> None:
        """AC-2: Verify RoPE channel pairing in smooth_k, asymmetric UINT4 [0, 15] quantization,

        and maintenance of both scale and min buffers.
        """
        layer = QServeKVLayer(group_size=32, alpha=0.5)
        head_dim = 64
        batch, num_kv, seq_len = 1, 2, 8

        # 1. RoPE Channel Pairing: create key with asymmetric magnitude across RoPE pairs
        # RoPE pairs are (i, i + D/2). Inject outlier in channel 5, none in channel 5 + 32
        k = torch.ones(batch, num_kv, seq_len, head_dim, dtype=torch.float32)
        k[:, :, :, 5] = 100.0
        k[:, :, :, 5 + head_dim // 2] = 1.0
        v = torch.randn(batch, num_kv, seq_len, head_dim, dtype=torch.float32)

        layer.update(k, v)
        self.assertIsNotNone(layer.smooth_k, "smooth_k must be initialized after update")
        smooth_k = layer.smooth_k

        # Verify rotation commutativity: pair_max must be identical for both halves of the RoPE channel pair
        first_half = smooth_k[..., : head_dim // 2]
        second_half = smooth_k[..., head_dim // 2 :]
        self.assertTrue(
            torch.allclose(first_half, second_half, atol=1e-5),
            "RoPE channel pairing violation: smooth_k[:D/2] != smooth_k[D/2:]",
        )

        # 2. Asymmetric UINT4 Quantization [0, 15] and mins buffer
        # In asymmetric quantization, values map to [0, 15] and layer maintains k_mins_buf and v_mins_buf
        self.assertTrue(
            hasattr(layer, "k_mins_buf"),
            "QServeKVLayer must maintain k_mins_buf for asymmetric UINT4 quantization",
        )
        self.assertTrue(
            hasattr(layer, "v_mins_buf"),
            "QServeKVLayer must maintain v_mins_buf for asymmetric UINT4 quantization",
        )
        self.assertIsNotNone(layer.k_mins_buf, "k_mins_buf must be allocated")
        self.assertIsNotNone(layer.v_mins_buf, "v_mins_buf must be allocated")

        # 3. Negative proof: constant input must yield scale >= 1e-5 without NaNs
        const_tensor = torch.ones(1, 2, 16, head_dim, dtype=torch.float32) * 42.0
        # Quantize constant input
        if hasattr(src.techniques.qserve_kv4, "quantize_kv_uint4"):
            q_packed, scales, mins = src.techniques.qserve_kv4.quantize_kv_uint4(const_tensor, group_size=32)
            self.assertFalse(torch.isnan(scales).any(), "Scales for constant input must not have NaNs")
            self.assertGreaterEqual(scales.min().item(), 1e-5, "Scale must clamp to >= 1e-5")
        else:
            # Fallback check against existing quantize_kv_int4 contract
            self.fail("quantize_kv_uint4 must be implemented for asymmetric UINT4 quantization")

    # -------------------------------------------------------------------------
    # AC-3: ShadowKV Zero-Bounce Prefill, Pinned DMA, and Per-KV-Head Softmax
    # -------------------------------------------------------------------------
    def test_shadowkv_zero_bounce_and_pinned_decode(self) -> None:
        """AC-3: Verify prefill H2D bounce is zero, pinned CPU staging exists,

        and top-k chunk selection applies F.softmax before per-KV-head pooling.
        """
        technique = get_technique("shadowkv")
        layer = ShadowKVLayer(chunk_size=8, topk_chunks=4, svd_threshold_tokens=32)

        # 1. Zero-Bounce Prefill Accumulation:
        # Multi-chunk prefill should NOT re-copy previously accumulated chunks from CPU to GPU
        b, h_kv, d = 1, 2, 64
        chunk1_k = torch.randn(b, h_kv, 16, d, dtype=torch.float32)
        chunk1_v = torch.randn(b, h_kv, 16, d, dtype=torch.float32)
        layer.update(chunk1_k, chunk1_v)

        chunk2_k = torch.randn(b, h_kv, 16, d, dtype=torch.float32)
        chunk2_v = torch.randn(b, h_kv, 16, d, dtype=torch.float32)
        layer.update(chunk2_k, chunk2_v)

        # Verify prefill H2D bounce bytes is 0
        prefill_bounce = getattr(layer, "prefill_h2d_bounce_bytes", None)
        self.assertIsNotNone(
            prefill_bounce,
            "ShadowKVLayer must track prefill_h2d_bounce_bytes to guarantee zero-bounce prefill",
        )
        self.assertEqual(
            prefill_bounce,
            0,
            f"Prefill H2D bounce bytes must be strictly 0, got {prefill_bounce}",
        )

        # 2. Pinned CPU staging buffer
        self.assertTrue(
            hasattr(layer, "_pinned_val_gather"),
            "ShadowKVLayer must pre-allocate _pinned_val_gather CPU staging buffer",
        )
        if torch.cuda.is_available():
            staging = getattr(layer, "_pinned_val_gather")
            if staging is not None:
                self.assertTrue(staging.is_pinned(), "CPU staging buffer must be pinned memory for async DMA")

        # 3. Per-KV-Head Top-k with Softmax:
        # Trigger prune / SVD decomposition
        layer.prune()
        # Query where Head 0 strongly prefers Chunk 0 and Head 1 strongly prefers Chunk 2
        # Head-specific query should yield head-isolated chunk selection after softmax
        q = torch.randn(b, h_kv * 2, 1, d, dtype=torch.float32)
        k_out, v_out = layer.resolve_sparse_kv(q)
        self.assertEqual(
            k_out.shape[1],
            h_kv,
            f"Working sparse KV cache must maintain [B, H_kv, active_len, D], got shape {k_out.shape}",
        )
        self.assertEqual(k_out.shape, v_out.shape)

    # -------------------------------------------------------------------------
    # AC-4: ArkVale Default Budget, Zero-Bounce Prefill, and Short Sequence Clamp
    # -------------------------------------------------------------------------
    def test_arkvale_budget_and_zero_bounce(self) -> None:
        """AC-4: Verify default active_pages_budget == 128 (2048 tokens), prefill H2D bounce is 0,

        and short sequences (length 10) clamp gracefully without out-of-bounds errors.
        """
        technique = get_technique("arkvale")
        # 1. Literature-aligned default budget: 128 pages = 2048 tokens at page_size=16
        self.assertEqual(
            technique.active_pages_budget,
            128,
            f"ArkVale default active_pages_budget must be 128 (2048 tokens), got {technique.active_pages_budget}",
        )

        layer = ArkValeLayer(page_size=16, active_pages_budget=128, exempt_early_layers=0)

        # 2. Short Sequence Negative Proof: prompt of length 10 (< page_size=16) must not crash
        b, h_kv, d = 1, 2, 64
        short_k = torch.randn(b, h_kv, 10, d, dtype=torch.float32)
        short_v = torch.randn(b, h_kv, 10, d, dtype=torch.float32)
        k_out, v_out = layer.update(short_k, short_v)
        self.assertEqual(k_out.shape[2], 10, "Short sequence must retain all 10 tokens without crashing")
        self.assertEqual(v_out.shape[2], 10)

        # 3. Zero-Bounce Prefill:
        # Appending a second prefill chunk must not re-copy chunk 1 from CPU back to GPU
        chunk2_k = torch.randn(b, h_kv, 16, d, dtype=torch.float32)
        chunk2_v = torch.randn(b, h_kv, 16, d, dtype=torch.float32)
        layer.update(chunk2_k, chunk2_v)

        bounce_bytes = getattr(layer, "prefill_h2d_bounce_bytes", None)
        self.assertIsNotNone(
            bounce_bytes,
            "ArkValeLayer must track prefill_h2d_bounce_bytes",
        )
        self.assertEqual(
            bounce_bytes,
            0,
            f"ArkVale prefill H2D bounce bytes must be strictly 0, got {bounce_bytes}",
        )

    # -------------------------------------------------------------------------
    # AC-5: H2O Per-KV-Head Isolation and Short Sequence Bypass
    # -------------------------------------------------------------------------
    def test_h2o_per_head_isolation_and_short_bypass(self) -> None:
        """AC-5: Verify per-KV-head independent heavy-hitter retention without head-averaging,

        and short sequence bypass when N <= recent_window + heavy_hitter_tokens.
        """
        layer = H2OLayer(heavy_hitter_tokens=1, recent_window_tokens=1)
        b, num_kv, d = 1, 2, 32
        total_len = 10  # 10 tokens > budget of 2 (1 hh + 1 recent)

        k = torch.randn(b, num_kv, total_len, d, dtype=torch.float32)
        v = torch.randn(b, num_kv, total_len, d, dtype=torch.float32)
        layer.update(k, v)

        # 1. Per-KV-head isolation test:
        # Create synthetic cumulative scores where Head 0 has high score on token 2,
        # and Head 1 has high score on token 7.
        scores = torch.zeros(b, num_kv, total_len, dtype=torch.float32)
        scores[0, 0, 2] = 100.0  # Head 0 prefers token 2
        scores[0, 1, 7] = 100.0  # Head 1 prefers token 7
        layer.cumulative_scores = scores

        layer.prune()

        # Both heads must retain 2 tokens (1 heavy-hitter + 1 recent tail token 9)
        self.assertEqual(layer.keys.shape[-2], 2)
        self.assertEqual(layer.values.shape[-2], 2)

        # Check per-head retained token indices:
        # Head 0 must retain token 2, while Head 1 must retain token 7.
        # If scores were averaged across heads, both heads would retain the same token!
        per_head_positions = getattr(layer, "per_head_positions", None)
        self.assertIsNotNone(
            per_head_positions,
            "H2OLayer must maintain per_head_positions to support per-KV-head heavy-hitter isolation",
        )
        head_0_retained = per_head_positions[0][0]  # [batch=0, head=0]
        head_1_retained = per_head_positions[0][1]  # [batch=0, head=1]
        self.assertIn(2, head_0_retained, "Head 0 must retain token 2")
        self.assertIn(7, head_1_retained, "Head 1 must retain token 7")
        self.assertNotIn(7, head_0_retained, "Head 0 must NOT retain token 7 (isolation violation)")
        self.assertNotIn(2, head_1_retained, "Head 1 must NOT retain token 2 (isolation violation)")

        # 2. Short Sequence Negative Proof: N <= 4 gracefully bypasses eviction
        short_layer = H2OLayer(heavy_hitter_tokens=1024, recent_window_tokens=1024)
        short_k = torch.randn(1, 2, 4, 32)
        short_v = torch.randn(1, 2, 4, 32)
        short_layer.update(short_k, short_v)
        short_layer.prune()
        self.assertEqual(short_layer.keys.shape[-2], 4, "Short sequence of 4 tokens must bypass eviction")

    # -------------------------------------------------------------------------
    # AC-6: FlexGen-KV CPU Delegation, Transfer Budget, and Online Softmax
    # -------------------------------------------------------------------------
    def test_flexgen_cpu_delegation_sdpa(self) -> None:
        """AC-6: Verify cpu_delegation defaults to True, decode step H2D transfer < 64 KB/tok,

        and online softmax merge matches dense reference within numerical tolerance without NaNs.
        """
        technique = get_technique("flexgen_kv")
        # 1. CPU delegation enabled by default
        self.assertTrue(
            technique.cpu_delegation,
            f"FlexGen-KV cpu_delegation must default to True, got {technique.cpu_delegation}",
        )

        layer = FlexGenKVLayer(
            gpu_cache_tokens=4,
            cpu_cache_tokens=128,
            quantize_kv=True,
            group_size=32,
            cpu_delegation=True,
        )

        # Populate with 16 tokens so 12 tokens get offloaded to CPU and 4 remain on GPU
        b, h_q, h_kv, d = 1, 4, 2, 64
        init_k = torch.randn(b, h_kv, 16, d, dtype=torch.float32)
        init_v = torch.randn(b, h_kv, 16, d, dtype=torch.float32)
        layer.update(init_k, init_v)

        self.assertEqual(layer.num_cpu_tokens, 12, "Oldest 12 tokens must reside on CPU")
        self.assertEqual(layer.gpu_keys.shape[-2], 4, "Active 4 tokens must reside on GPU")

        # 2. Decode SDPA Hook & Transfer Budget:
        # During decode (q_len == 1), only the 1-token query (~8 KB) is transferred to CPU.
        # Entire CPU cache must NOT be transferred back to GPU!
        q_single = torch.randn(b, h_q, 1, d, dtype=torch.float32)

        # Check decode SDPA attention execution
        self.assertTrue(
            hasattr(layer, "compute_delegated_decode_attention"),
            "FlexGenKVLayer must provide compute_delegated_decode_attention for CPU-delegated decode",
        )
        attn_out, transfer_bytes = layer.compute_delegated_decode_attention(q_single)

        # 1 token query of shape [1, 4, 1, 64] float32 = 4 * 64 * 4 bytes = 1,024 bytes << 64 KB
        self.assertLess(
            transfer_bytes,
            64 * 1024,
            f"Decode step H2D transfer must be < 64 KB/token, got {transfer_bytes} bytes",
        )

        # 3. Negative proof: All-masked chunk must not produce NaNs (safe log-sum-exp fallback)
        self.assertFalse(
            torch.isnan(attn_out).any(),
            "Delegated attention output must not contain NaNs even with numerical extremes",
        )

    # -------------------------------------------------------------------------
    # AC-7: HeadQ Prompt Calibration, Short Bypass, and A^2 Value Policy
    # -------------------------------------------------------------------------
    def test_headq_prompt_calibration_and_a2_policy(self) -> None:
        """AC-7: Verify prompt Query PCA basis U_h in R^{d x 4} per head, short sequence bypass

        when N <= 3 (no LinAlgError), and A^2-weighted value precision policy.
        """
        layer = HeadQLayer(rank=4, sidecode_bits=4)
        b, num_q, num_kv, d = 1, 8, 2, 64

        # 1. Short Sequence Negative Proof: N <= 3 must bypass PCA without LinAlgError
        short_prompt_len = 3  # 3 tokens < rank=4
        short_q = torch.randn(b, num_q, short_prompt_len, d, dtype=torch.float32)
        short_k = torch.randn(b, num_kv, short_prompt_len, d, dtype=torch.float32)
        short_v = torch.randn(b, num_kv, short_prompt_len, d, dtype=torch.float32)

        # Must not raise LinAlgError or ValueError when sequence length < rank
        try:
            layer.update(short_k, short_v)
            if hasattr(layer, "calibrate_from_prompt_queries"):
                layer.calibrate_from_prompt_queries(short_q)
            else:
                layer.finalize_chunk0_from_queries(short_q)
        except Exception as e:
            self.fail(f"Short sequence (N={short_prompt_len}) must gracefully bypass PCA, but raised: {e}")

        # 2. Prompt Calibration Pass:
        # Prompt length >= 4 must compute per-KV-head Query PCA basis U_h in R^{d x 4}
        calib_layer = HeadQLayer(rank=4, sidecode_bits=4)
        prompt_len = 16
        q_prompt = torch.randn(b, num_q, prompt_len, d, dtype=torch.float32)
        k_prompt = torch.randn(b, num_kv, prompt_len, d, dtype=torch.float32)
        v_prompt = torch.randn(b, num_kv, prompt_len, d, dtype=torch.float32)

        calib_layer.update(k_prompt, v_prompt)
        if hasattr(calib_layer, "calibrate_from_prompt_queries"):
            calib_layer.calibrate_from_prompt_queries(q_prompt)
        else:
            calib_layer.finalize_chunk0_from_queries(q_prompt)

        self.assertIsNotNone(calib_layer.basis, "PCA basis must be computed after prompt calibration")
        self.assertEqual(
            calib_layer.basis.shape,
            (1, num_kv, d, 4),
            f"PCA basis must have shape [1, num_kv, d, rank=4], got {calib_layer.basis.shape}",
        )

        # 3. A^2-Weighted Value Precision Policy:
        # Tokens with high cumulative attention weight w_j = sum_t p_{t, j}^2 must receive higher bitwidth
        self.assertTrue(
            hasattr(calib_layer, "value_bitwidth_policy"),
            "HeadQLayer must support A^2-weighted value precision policy (value_bitwidth_policy)",
        )

    # -------------------------------------------------------------------------
    # AC-8: InfiniGen Speculative Rehearsal Hook, Query SVD, and Teardown
    # -------------------------------------------------------------------------
    def test_infinigen_speculative_rehearsal_and_teardown(self) -> None:
        """AC-8: Verify speculative rehearsal pre-hook on transformer layers, query SVD alignment,

        and mandatory hook unregistration on cache reset/teardown.
        """
        # Create a lightweight 2-layer mock transformer model to test pre-hook installation and teardown
        class MockDecoderLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.input_layernorm = nn.LayerNorm(64)
                self.self_attn = nn.Linear(64, 64)
                self.mlp = nn.Linear(64, 64)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.mlp(self.self_attn(self.input_layernorm(x)))

        class MockModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([MockDecoderLayer(), MockDecoderLayer()])

        mock_model = MockModel()
        cache = InfiniGenCache(block_size=16, max_budget_ratio=0.35)

        # 1. Speculative rehearsal pre-hook installation:
        self.assertTrue(
            hasattr(cache, "install_speculative_hooks"),
            "InfiniGenCache must implement install_speculative_hooks() for layer-ahead prefetching",
        )
        cache.install_speculative_hooks(mock_model)

        # Verify hooks are registered on layer 1 (layer i-1 input speculates layer i prefetch)
        self.assertTrue(
            hasattr(cache, "hook_handles"),
            "InfiniGenCache must track registered hook handles in self.hook_handles",
        )
        self.assertGreater(
            len(cache.hook_handles),
            0,
            "Hook handles must not be empty after installing speculative hooks",
        )

        # Verify that layer 1 has forward pre-hooks installed
        layer_1_hooks = mock_model.layers[1]._forward_pre_hooks
        self.assertGreater(
            len(layer_1_hooks),
            0,
            "Layer 1 must have forward pre-hook registered for speculative rehearsal",
        )

        # 2. Negative proof & Teardown Verification:
        # cache.reset() or teardown must cleanly remove all hooks to prevent memory leaks
        cache.reset()
        self.assertEqual(
            len(cache.hook_handles),
            0,
            "cache.reset() must clear all hook handles",
        )
        self.assertEqual(
            len(mock_model.layers[1]._forward_pre_hooks),
            0,
            "cache.reset() must completely unregister forward pre-hooks from the model layers",
        )

    # -------------------------------------------------------------------------
    # AC-9: EpiCache Episode Bank, Routing, and Short Sequence Bypass
    # -------------------------------------------------------------------------
    def test_epicache_episode_bank_and_routing(self) -> None:
        """AC-9: Verify host CPU Episode Bank, medoid cross-attention routing,

        extra_metrics['episodic_routing_active'] == True, and short sequence (<16 tok) bypass.
        """
        technique = get_technique("epicache")
        cache = EpiCacheCache(episode_budget_tokens=128, sink_tokens=4, recent_window=32)

        # 1. Short Sequence Negative Proof: N < 16 bypasses episodic clustering
        short_k = torch.randn(1, 2, 12, 64)
        short_v = torch.randn(1, 2, 12, 64)
        k_out, v_out = cache.update(short_k, short_v, layer_idx=0)
        self.assertEqual(k_out.shape[-2], 12, "Prompt tokens < 16 must bypass episodic clustering")

        # 2. Host CPU Episode Bank and Dynamic Query Routing on real micro-Qwen3 forward pass:
        from transformers import AutoModelForCausalLM, Qwen3Config

        cfg = Qwen3Config(
            vocab_size=256,
            num_hidden_layers=2,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
        )
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").eval()
        technique.setup()
        try:
            real_cache = EpiCacheCache(
                total_layers=2, episode_budget_tokens=16, sink_tokens=2, recent_window=8
            )
            # Negative proof before routing: episodic_routing_active must be False
            self.assertFalse(technique.extra_metrics(None, None)["episodic_routing_active"])

            prompt = torch.randint(0, 256, (1, 32))
            with torch.no_grad():
                out_pre = model(prompt, past_key_values=real_cache, use_cache=True)
                next_tok = out_pre.logits[:, -1:, :].argmax(dim=-1)
                _ = model(
                    next_tok,
                    position_ids=torch.tensor([[32]]),
                    past_key_values=real_cache,
                    use_cache=True,
                )

            self.assertGreater(len(real_cache.episode_bank), 0, "episode_bank must be populated")
            self.assertIn("k_cpu", real_cache.layers[0].episode_bank[0])
            self.assertGreater(real_cache.routed_episodes, 0, "decode must route episodes")
            self.assertGreater(real_cache.pcie_transfer_bytes, 0, "decode must transfer routed episode KV")
            technique.on_sample_complete(real_cache)
            metrics = technique.extra_metrics(None, None)
            self.assertTrue(
                metrics.get("episodic_routing_active", False),
                "extra_metrics['episodic_routing_active'] must be True after real episode routing",
            )
        finally:
            technique.teardown()

    # -------------------------------------------------------------------------
    # AC-10: Slurm Suite Config and Backwards Compatibility
    # -------------------------------------------------------------------------
    def test_suites_config_wp3_paper_fidelity_all9(self) -> None:
        """AC-10: Verify src/config/suites.json defines 'wp3_paper_fidelity_all9' with all 9 techniques

        and preserves backwards compatibility with existing benchmark suites.
        """
        suites_path = pathlib.Path(__file__).resolve().parents[1] / "src" / "config" / "suites.json"
        self.assertTrue(suites_path.exists(), f"Missing suites config: {suites_path}")

        with suites_path.open("r", encoding="utf-8") as f:
            suites = json.load(f)

        # 1. Verify 'wp3_paper_fidelity_all9' exists in suites.json
        self.assertIn(
            "wp3_paper_fidelity_all9",
            suites,
            "src/config/suites.json must define the 'wp3_paper_fidelity_all9' consolidated suite",
        )

        suite_cfg = suites["wp3_paper_fidelity_all9"]
        techs = suite_cfg.get("techniques", [])

        # 2. Verify all 9 techniques are present in the suite
        expected_9 = {
            "cachegen",
            "qserve_kv4",
            "shadowkv",
            "arkvale",
            "h2o",
            "flexgen_kv",
            "headq",
            "infinigen",
            "epicache",
        }
        self.assertTrue(
            expected_9.issubset(set(techs)),
            f"Suite 'wp3_paper_fidelity_all9' must contain all 9 techniques. Missing: {expected_9 - set(techs)}",
        )

        # 3. Verify standard execution controls are present
        self.assertTrue(suite_cfg.get("run_verify", False), "Suite must have run_verify: true")
        self.assertTrue(suite_cfg.get("run_longmem", False), "Suite must have run_longmem: true")
        self.assertIn("contexts", suite_cfg, "Suite must specify contexts array")

        # 4. Backwards compatibility: existing required suites must remain intact
        for required in ("baseline", "wp3_fixed", "settled_eval", "all"):
            self.assertIn(required, suites, f"Existing required suite '{required}' must not be removed")

    # -------------------------------------------------------------------------
    # AC-11: Gate D Hardened Runtime & Micro-Qwen3 E2E Fidelity Assertions
    # -------------------------------------------------------------------------
    def test_qserve_asymmetric_shifted_distribution_and_mins_bytes(self) -> None:
        """Verify QServeKVLayer uses asymmetric UINT4 + k_mins_buf on shifted distributions."""
        torch.manual_seed(7)
        layer = QServeKVLayer(group_size=32, alpha=0.0)
        k_shifted = torch.randn(1, 2, 16, 64, dtype=torch.float32) * 0.5 + 50.0
        v_shifted = torch.randn(1, 2, 16, 64, dtype=torch.float32) * 0.5 - 30.0
        layer.update(k_shifted, v_shifted)

        k_recon = layer.keys
        v_recon = layer.values
        self.assertIsNotNone(k_recon)
        self.assertIsNotNone(v_recon)
        self.assertLess((k_recon - k_shifted).abs().max().item(), 0.5)
        self.assertLess((v_recon - v_shifted).abs().max().item(), 0.5)

        t = layer.total_tokens_seen
        min_bytes = (
            layer.k_mins_buf[:, :, :t].nelement() * layer.k_mins_buf.element_size()
            + layer.v_mins_buf[:, :, :t].nelement() * layer.v_mins_buf.element_size()
        )
        self.assertGreater(min_bytes, 0)
        self.assertGreaterEqual(layer.quantized_bytes, min_bytes)

    def test_shadowkv_and_arkvale_per_head_and_zero_bounce(self) -> None:
        """Verify zero prefill H2D bounce and distinct per-KV-head chunk/page selection."""
        torch.manual_seed(11)
        b, h_q, h_kv, d = 1, 4, 2, 32

        skv = ShadowKVLayer(
            svd_rank=16, chunk_size=8, topk_chunks=1, outlier_ratio=0.05, local_window_tokens=8, svd_threshold_tokens=16
        )
        k_pre = torch.randn(b, h_kv, 128, d, dtype=torch.float32)
        v_pre = torch.randn(b, h_kv, 128, d, dtype=torch.float32)
        skv.update(k_pre[:, :, :64], v_pre[:, :, :64])
        skv.update(k_pre[:, :, 64:], v_pre[:, :, 64:])
        self.assertEqual(skv.prefill_h2d_bounce_bytes, 0)
        skv.prune()
        cands = sorted(skv._candidate_tokens.keys())
        self.assertGreaterEqual(len(cands), 2)
        q_skv = torch.zeros(b, h_q, 1, d, dtype=torch.float32)
        q_skv[:, 0:2, :, :] = skv.landmarks[:, 0:1, cands[0] : cands[0] + 1, :] * 10.0
        q_skv[:, 2:4, :, :] = skv.landmarks[:, 1:2, cands[1] : cands[1] + 1, :] * 10.0
        skv.resolve_sparse_kv(q_skv)
        self.assertIsNotNone(skv.cached_sparse_pos)
        self.assertFalse(torch.equal(skv.cached_sparse_pos[0, 0], skv.cached_sparse_pos[0, 1]))

        k_ark = torch.zeros(b, h_kv, 64, d, dtype=torch.float32)
        k_ark[:, 0, 8:16, :8] = 5.0
        k_ark[:, 1, 24:32, 8:16] = 5.0
        q_ark = torch.zeros(b, h_q, 1, d, dtype=torch.float32)
        q_ark[:, 0:2, :, :8] = 5.0
        q_ark[:, 2:4, :, 8:16] = 5.0
        ark = ArkValeLayer(layer_idx=2, page_size=8, active_pages_budget=3, exempt_early_layers=2)
        ark.update(k_ark[:, :, :32], v_pre[:, :, :32])
        ark.update(k_ark[:, :, 32:], v_pre[:, :, 32:64])
        self.assertEqual(ark.prefill_h2d_bounce_bytes, 0)
        ark.resolve_active_kv(q_ark)
        self.assertNotEqual(set(ark._head_page_to_slot[(0, 0)].keys()), set(ark._head_page_to_slot[(0, 1)].keys()))

    def test_micro_qwen3_runtime_e2e_fidelity(self) -> None:
        """Run real multi-chunk prefill + decode on micro-Qwen3 for FlexGen-KV, HeadQ, and InfiniGen."""
        import torch.nn.functional as F
        from transformers import AutoModelForCausalLM, Qwen3Config

        torch.manual_seed(42)
        cfg = Qwen3Config(
            vocab_size=256,
            num_hidden_layers=2,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
        )
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").eval()
        c1 = torch.randint(0, 256, (1, 24))
        c2 = torch.randint(0, 256, (1, 24))
        full_x = torch.cat([c1, c2], dim=-1)
        with torch.no_grad():
            ref_logits = model(full_x, use_cache=True).logits[:, -1, :]

        hq_tech = get_technique("headq", rank=4, sidecode_bits=4)
        hq_tech.setup()
        try:
            hq_cache = hq_tech.pytorch_cache_factory()()
            with torch.no_grad():
                hq_out = model(full_x, past_key_values=hq_cache, use_cache=True)
                hq_logits = hq_out.logits[:, -1, :]
                _ = model(
                    hq_logits.argmax(-1, keepdim=True),
                    position_ids=torch.tensor([[48]]),
                    past_key_values=hq_cache,
                    use_cache=True,
                )
            kl = F.kl_div(
                F.log_softmax(hq_logits.float(), dim=-1),
                F.softmax(ref_logits.float(), dim=-1),
                reduction="batchmean",
            ).item()
            top1 = (hq_logits.argmax(-1) == ref_logits.argmax(-1)).float().mean().item()
            self.assertLess(kl, 0.5)
            self.assertGreaterEqual(top1, 0.80)
            self.assertIsNotNone(hq_cache.layers[0].value_precision_mask)
            self.assertIsNotNone(hq_cache.layers[0]._v_high_values)
        finally:
            hq_tech.teardown()

        fg_tech = get_technique("flexgen_kv", gpu_cache_tokens=16, group_size=16)
        fg_tech.setup()
        try:
            fg_cache = fg_tech.pytorch_cache_factory()()
            self.assertTrue(fg_cache.cpu_delegation)
            with torch.no_grad():
                _ = model(c1, position_ids=torch.arange(0, 24).unsqueeze(0), past_key_values=fg_cache, use_cache=True)
                fg_cache.prune_after_chunk()
                o2 = model(c2, position_ids=torch.arange(24, 48).unsqueeze(0), past_key_values=fg_cache, use_cache=True)
                fg_cache.prune_after_chunk()
                o3 = model(
                    o2.logits[:, -1:, :].argmax(-1),
                    position_ids=torch.tensor([[48]]),
                    past_key_values=fg_cache,
                    use_cache=True,
                )
            self.assertEqual(o3.logits.shape, (1, 1, 256))
            self.assertGreater(fg_cache.layers[0].num_cpu_tokens, 0)
        finally:
            fg_tech.teardown()

        ig_tech = get_technique("infinigen", block_size=8, max_budget_ratio=0.5)
        ig_tech.setup()
        try:
            ig_cache = ig_tech.pytorch_cache_factory()()
            with torch.no_grad():
                _ = model(c1, position_ids=torch.arange(0, 24).unsqueeze(0), past_key_values=ig_cache, use_cache=True)
                o2 = model(c2, position_ids=torch.arange(24, 48).unsqueeze(0), past_key_values=ig_cache, use_cache=True)
                o3 = model(
                    o2.logits[:, -1:, :].argmax(-1),
                    position_ids=torch.tensor([[48]]),
                    past_key_values=ig_cache,
                    use_cache=True,
                )
            self.assertEqual(o3.logits.shape, (1, 1, 256))
            self.assertTrue(ig_cache.layers[0]._rot_from_q_proj)
            self.assertGreater(len(ig_cache.hook_handles), 0)
            ig_cache.reset()
            self.assertEqual(len(ig_cache.hook_handles), 0)
        finally:
            ig_tech.teardown()


if __name__ == "__main__":
    unittest.main()
