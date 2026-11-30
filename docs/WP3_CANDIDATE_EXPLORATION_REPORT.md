# WP-3 Candidate Exploration & Synthesis Report

**Model:** `Qwen/Qwen3-4B-Instruct-2507` (FP16/BF16 unmodified weights) | **Engine:** `PyTorch Native SDPA` (distinct from WP-2's vLLM V1 baseline) | **Hardware Cap:** `16.0 GiB` VRAM (`gpu4090`)

This executive report synthesizes empirical results across all 11 reproduced KV-cache optimization candidates. Note on theoretical vs. empirical VRAM: because unmodified FP16 model weights and runtime buffers occupy ~7.5 GiB fixed VRAM, a 4× KV-cache reduction translates to ~18–35% total process VRAM savings at 32K context. Fine-grained tables, per-capability breakdowns, and `matplotlib` figures live in [`docs/wp3_profiles/`](wp3_profiles/).

> [!NOTE]
> **LongMemEval Evaluation Protocol:** All 11 reproduced techniques + Baseline were evaluated under the canonical LongMemEval harness (`ctx=32768` single-pass native length, **150** quantile-sampled official questions = 30/capability including all 30 official `_abs` unanswerables, Qwen chat template, `max_tokens=128` + multi-EOS stopping, per-sample KL alignment, and decoupled offline semantic grading).

---

## 1. Cross-Technique Summary Matrix

| WP | Technique | Primary Axis | 32K VRAM (MB) | 32K TPOT (ms) | 32K Host RSS Δ (MB) | 32K Memcpy (B/tok) | PG-19 KL | LongMem KL | NIAH (2K / 4K) | LongMem Semantic | Regressions | Profile |
|:---:|---|:---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|---|
| WP2 | **PyTorch SDPA Baseline** | — | **13225** | **29.2** | **1082** | **0** | — | — | — | **99/150 (66.0%)** | **0** | [`baseline_pytorch_16gb.json`](../results/baseline_pytorch_16gb.json) |
| WP3-1 | **StreamingLLM** | `STRUCTURAL` | 8712 | 20.9 | 1326 | 8266 | 6.88 | 12.98 | 100% / 40% | 66/150 (44.0%) | 37 | [Profile](wp3_profiles/streamingllm.md) |
| WP3-2 | **H2O (Heavy-Hitter Oracle)** | `STRUCTURAL` | 9441 | 24.3 | 1563 | 8258 | 5.33 | 8.40 | 100% / 20% | 82/150 (54.7%) | 19 | [Profile](wp3_profiles/h2o.md) |
| WP3-3 | **TurboQuant** | `STRUCTURAL` | 10247 | 228.6 | 2744 | 13257 | 11.85 | 11.29 | 100% / 100% | 81/150 (54.0%) | 20 | [Profile](wp3_profiles/turboquant.md) |
| WP3-4 | **HeadQ** | `STRUCTURAL` | 10152 | 172.8 | 3461 | 9410 | 12.31 | 12.77 | 100% / 100% | 64/150 (42.7%) | 39 | [Profile](wp3_profiles/headq.md) |
| WP3-5 | **QServe KV4** | `STRUCTURAL` | 10185 | 67.3 | 2029 | 8258 | 12.41 | 10.68 | 100% / 100% | 73/150 (48.7%) | 29 | [Profile](wp3_profiles/qserve_kv4.md) |
| WP3-6 | **FlexGen-KV** | `SPATIAL` | 8609 | 7111.3 | 3672 | 611466026 | 10.66 | 10.09 | 100% / 100% | 92/150 (61.3%) | 15 | [Profile](wp3_profiles/flexgen_kv.md) |
| WP3-7 | **ShadowKV** | `SPATIAL` | 13225 | 145.2 | 6645 | 197004474 | 8.15 | 5.87 | 100% / 100% | 95/150 (63.3%) | 7 | [Profile](wp3_profiles/shadowkv.md) |
| WP3-8 | **CacheGen** | `STRUCTURAL` | 10778 | 80.2 | 2341 | 8399 | 11.43 | 8.21 | 100% / 100% | 96/150 (64.0%) | 10 | [Profile](wp3_profiles/cachegen.md) |
| WP3-9 | **InfiniGen** | `SPATIAL` | — *(Failed/OOM)* | — *(Failed/OOM)* | — *(Failed/OOM)* | — *(Failed/OOM)* | 6.39 | 8.98 | 0% / 0% | 23/150 (15.3%) | 77 | [Profile](wp3_profiles/infinigen.md) |
| WP3-10 | **ArkVale** | `STRUCTURAL` | — *(Failed/OOM)* | — *(Failed/OOM)* | — *(Failed/OOM)* | — *(Failed/OOM)* | 0.95 | 6.63 | 100% / 100% | 68/150 (45.3%) | 34 | [Profile](wp3_profiles/arkvale.md) |
| WP3-11 | **EpiCache** | `STRUCTURAL` | 8567 | 269.3 | 10460 | 77912098 | 10.17 | 14.25 | 20% / 10% | 43/150 (28.7%) | 58 | [Profile](wp3_profiles/epicache.md) |

---

## 2. Technique Spotlights (Mechanism & Prominent Upside)

### WP3-1: StreamingLLM (`STRUCTURAL`) — [Full Profile](wp3_profiles/streamingllm.md)
- **Mechanism:** StreamingLLM retains a small set of initial 'attention sink' tokens alongside a fixed-size rolling sliding window of the most recent tokens. When the sequence exceeds the combined budget, intermediate tokens between the sinks and the local window are evicted in FIFO order, bounding KV-cache memory to O(1) regardless of prompt length.
- **Prominent Upside:** **34.1% lower 32K VRAM** (8712 MB); **20.9 ms/tok** decode TPOT (1.39× baseline speed)
- **Primary Trade-Off:** NIAH drops to **100% @2K / 40% @4K**; LongMemEval drops to **66/150 (44.0%)** (37 regressions)

### WP3-2: H2O (Heavy-Hitter Oracle) (`STRUCTURAL`) — [Full Profile](wp3_profiles/h2o.md)
- **Mechanism:** H2O partitions the fixed KV budget between a recent local window and a 'heavy-hitter' pool selected by cumulative attention scores. At each step, tokens with the lowest accumulated attention (pooled across GQA heads) are evicted to keep high-impact context tokens in GPU memory.
- **Prominent Upside:** **28.6% lower 32K VRAM** (9441 MB); **24.3 ms/tok** decode TPOT (1.20× baseline speed)
- **Primary Trade-Off:** NIAH drops to **100% @2K / 20% @4K**; LongMemEval drops to **82/150 (54.7%)** (19 regressions)

### WP3-3: TurboQuant (`STRUCTURAL`) — [Full Profile](wp3_profiles/turboquant.md)
- **Mechanism:** TurboQuant applies asymmetric low-bit quantization to Keys and Values, using a Walsh-Hadamard rotation to smooth outlier channels before quantization and a Quantized Johnson-Lindenstrauss (QJL) sketch on Values to preserve inner-product fidelity.
- **Prominent Upside:** **22.5% lower 32K VRAM** (10247 MB); **100% NIAH** exact-match retrieval (2K & 4K)
- **Primary Trade-Off:** 32K decode TPOT is **7.84× slower** (228.6 ms/tok); LongMemEval drops to **81/150 (54.0%)** (20 regressions)

### WP3-4: HeadQ (`STRUCTURAL`) — [Full Profile](wp3_profiles/headq.md)
- **Mechanism:** HeadQ compresses Keys aggressively down to 2 bits while storing Values at 4 bits, augmenting the quantized Keys with a low-rank PCA residual side-code to recover high-variance attention directions.
- **Prominent Upside:** **23.2% lower 32K VRAM** (10152 MB); **100% NIAH** exact-match retrieval (2K & 4K)
- **Primary Trade-Off:** 32K decode TPOT is **5.93× slower** (172.8 ms/tok); LongMemEval drops to **64/150 (42.7%)** (39 regressions); high PG-19 KL (**12.31**)

### WP3-5: QServe KV4 (`STRUCTURAL`) — [Full Profile](wp3_profiles/qserve_kv4.md)
- **Mechanism:** QServe KV4 performs group-wise 4-bit symmetric/asymmetric KV-cache quantization paired with SmoothAttention, which migrates channel-wise outlier magnitudes from Keys into the Query projection scaling before quantizing.
- **Prominent Upside:** **23.0% lower 32K VRAM** (10185 MB); **100% NIAH** exact-match retrieval (2K & 4K)
- **Primary Trade-Off:** 32K decode TPOT is **2.31× slower** (67.3 ms/tok); LongMemEval drops to **73/150 (48.7%)** (29 regressions); high PG-19 KL (**12.41**)

### WP3-6: FlexGen-KV (`SPATIAL`) — [Full Profile](wp3_profiles/flexgen_kv.md)
- **Mechanism:** FlexGen-KV tiers the KV cache across GPU VRAM and host CPU RAM, keeping a bounded active budget on the GPU while offloading older KV blocks to CPU memory with group-wise quantization to reduce host-device PCIe transfer volume.
- **Prominent Upside:** **34.9% lower 32K VRAM** (8609 MB); **100% NIAH** exact-match retrieval (2K & 4K); **92/150 (61.3%) LongMemEval** (15 regressions)
- **Primary Trade-Off:** 32K decode TPOT is **243.79× slower** (7111.3 ms/tok)

### WP3-7: ShadowKV (`SPATIAL`) — [Full Profile](wp3_profiles/shadowkv.md)
- **Mechanism:** ShadowKV keeps low-rank SVD-compressed Key representations and sparse outlier channels on the GPU for fast chunk-level relevance scoring, while offloading full-precision Values to CPU RAM and fetching only the top-k relevant chunks on demand during decode.
- **Prominent Upside:** **100% NIAH** exact-match retrieval (2K & 4K); **95/150 (63.3%) LongMemEval** (7 regressions); low LongMemEval KL (**5.87**)
- **Primary Trade-Off:** 32K decode TPOT is **4.98× slower** (145.2 ms/tok)

### WP3-8: CacheGen (`STRUCTURAL`) — [Full Profile](wp3_profiles/cachegen.md)
- **Mechanism:** CacheGen encodes KV tensors using anchor-delta compression (storing periodic anchor tokens at higher precision and encoding intermediate tokens as deltas) combined with layer-tiered bit allocation across shallow, middle, and deep transformer layers.
- **Prominent Upside:** **18.5% lower 32K VRAM** (10778 MB); **100% NIAH** exact-match retrieval (2K & 4K); **96/150 (64.0%) LongMemEval** (10 regressions)
- **Primary Trade-Off:** 32K decode TPOT is **2.75× slower** (80.2 ms/tok)

### WP3-9: InfiniGen (`SPATIAL`) — [Full Profile](wp3_profiles/infinigen.md)
- **Mechanism:** InfiniGen speculatively prefetches important KV blocks from CPU memory one layer ahead by using low-rank key proxies and threshold-based importance prediction to overlap host-to-device transfers with layer computation.
- **Prominent Upside:** Bounded execution within 16 GiB cap
- **Primary Trade-Off:** 32K hardware sweep failed (Subprocess terminated with exit code -9); NIAH drops to **0% @2K / 0% @4K**; LongMemEval drops to **23/150 (15.3%)** (77 regressions)

### WP3-10: ArkVale (`STRUCTURAL`) — [Full Profile](wp3_profiles/arkvale.md)
- **Mechanism:** ArkVale organizes the KV cache into fixed-size pages offloaded to CPU RAM and maintains Axis-Aligned Bounding Box (AABB) geometric digests on the GPU to recall and page-in only the relevant KV pages per query.
- **Prominent Upside:** **100% NIAH** exact-match retrieval (2K & 4K)
- **Primary Trade-Off:** 32K hardware sweep failed (Subprocess terminated with exit code -9); LongMemEval drops to **68/150 (45.3%)** (34 regressions)

### WP3-11: EpiCache (`STRUCTURAL`) — [Full Profile](wp3_profiles/epicache.md)
- **Mechanism:** EpiCache clusters conversational/context history into episodic segments and allocates per-layer KV budgets according to layer sensitivity, pruning low-sensitivity tokens within each episode to fit a compact GPU budget.
- **Prominent Upside:** **35.2% lower 32K VRAM** (8567 MB)
- **Primary Trade-Off:** 32K decode TPOT is **9.23× slower** (269.3 ms/tok); NIAH drops to **20% @2K / 10% @4K**; LongMemEval drops to **43/150 (28.7%)** (58 regressions)

---

## 3. Pareto, Latency & LongMemEval Overview

![WP-3 Pareto Trade-Off](figures/wp3/overview/pareto_vram_vs_quality.png)

> **Note on Missing 32K Results:** **InfiniGen** (failed at 16384, 32768: Subprocess terminated with exit code -9); **ArkVale** (failed at 32768: Subprocess terminated with exit code -9). Omitted from 32K charts rather than plotted as `0`.

![WP-3 Decode Latency Overview](figures/wp3/overview/tpot_overview_32k.png)

> **Note on Missing 32K Results:** **InfiniGen** (failed at 16384, 32768: Subprocess terminated with exit code -9); **ArkVale** (failed at 32768: Subprocess terminated with exit code -9). Omitted from 32K charts rather than plotted as `0`.

![WP-3 LongMemEval Ranking](figures/wp3/overview/longmem_overview.png)

![WP-3 Per-Question Outcome Matrix](figures/wp3/overview/longmem_question_heatmap.png)

---

## 4. Key Takeaways for WP-4 (3-Axis Co-Optimization)

1. **Lowest Memory & Fastest Decode Come from Structural Eviction, at the Cost of NIAH Recall:** `EpiCache` achieves the lowest 32K VRAM (**8567 MB**) and `StreamingLLM` achieves the fastest 32K decode (**20.9 ms/tok**), but both lose non-local needles at 4K.
2. **4-Bit KV Quantization Preserves Full-Context Recall Without Catastrophic Overhead:** `QServe KV4` preserves **100% NIAH** exact-match retrieval (2K & 4K) with **10185 MB** 32K VRAM and **67.3 ms/tok** TPOT (fastest among 100%-NIAH structural methods), establishing 4-bit group quantization as the safest *Structural* baseline for WP-4.
3. **Spatial Offloading Must Control PCIe & Speculative Proxy Overhead:** Offloading techniques (`FlexGen-KV`, `ArkVale`, `ShadowKV`) preserve 100% NIAH at 2K/4K, whereas `InfiniGen` collapses to 0%/0% NIAH (15.3% LongMemEval) due to pre-RoPE speculative proxy drift and hits host OOM at 16K–32K; high PCIe transfer volume or auxiliary host buffers can also erode VRAM or TPOT gains if left uncoordinated.
