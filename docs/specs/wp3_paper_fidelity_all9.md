# Reconciled Unit Specification: WP-3 Paper-Fidelity Fixes (All 9 Techniques)

**Unit Name:** `wp3-paper-fidelity-all9`  
**Target Branch:** `fix/wp3-paper-fidelity-all9` (base commit: `78ce018`)  
**Status:** `in-progress`  
**Ground-Truth Reference:** `/home/khemi/workspace/kv_co-op_hub/docs/literature_survey/techniques/*.md`

---

## 1. Goal & Architecture Rationale

Resolve all 9 unverified paper divergences, algorithmic deadzones, and degenerate host-device communication patterns across the WP-3 KV-cache co-optimization benchmark implementations in `kv_bench`.
Each technique must strictly adhere to the mathematics and physical data flows established in its seminal literature, while remaining fully compatible with Hugging Face `DynamicCache` contracts, consumer VRAM constraints (16 GB on RTX 4090), and the automated Slurm benchmarking harness.

### Key Architectural Decisions:
1. **Single Consolidated Bolt:** All 9 techniques are resolved in one cohesive branch with unified Gate C test locks and one consolidated Slurm suite (`wp3_paper_fidelity_all9`) in `src/config/suites.json`.
2. **In-Model Dynamic Embeddings for EpiCache:** Segment-level mean-pooled Key/hidden states ($E=4$ episodes) eliminate heavy external sentence embedder dependencies and save VRAM.
3. **Prompt Calibration Pass for HeadQ:** Calibration pass across prompt prefill queries computes the static rank-4 PCA basis $U_h \in \mathbb{R}^{d \times 4}$ per head and key normalization statistics, eliminating RoPE phase drift across 4K..32K context.
4. **Pytest Import Path Fix:** Add `pythonpath = ["."]` in `pyproject.toml` so `uv run pytest` seamlessly executes root-relative test suites.

---

## 2. Boundaries & Scope

### Files Allowed to Touch:
- `pyproject.toml` (add `[tool.pytest.ini_options]` with `pythonpath = ["."]`)
- `src/techniques/cachegen.py`
- `src/techniques/cachegen_cache.py`
- `src/techniques/qserve_kv4.py`
- `src/techniques/qserve_cache.py`
- `src/techniques/shadowkv.py`
- `src/techniques/shadowkv_cache.py`
- `src/techniques/arkvale.py`
- `src/techniques/arkvale_cache.py`
- `src/techniques/h2o.py`
- `src/techniques/h2o_cache.py`
- `src/techniques/flexgen_kv.py`
- `src/techniques/flexgen_cache.py`
- `src/techniques/headq.py`
- `src/techniques/headq_cache.py`
- `src/techniques/infinigen.py`
- `src/techniques/infinigen_cache.py`
- `src/techniques/epicache.py`
- `src/techniques/epicache_cache.py`
- `src/config/suites.json` (add `"wp3_paper_fidelity_all9"`)
- `src/core/harness.py` (invoke `technique.teardown()` cleanly between runs)
- `benchmark.sbatch` (open `gpu01` / `gpu4090` node target)
- `tests/test_arkvale.py`, `tests/test_cachegen.py`, `tests/test_flexgen_kv.py`, `tests/test_qserve_kv4.py`, `tests/test_shadowkv.py`, `tests/test_epicache.py`, `tests/test_wp3_consistency_fixes.py` (updated default parameter/runtime assertions)
- `tests/test_wp3_paper_fidelity.py` (new Gate C test suite)

### Files NOT to Touch:
- `src/techniques/baseline.py`, `src/techniques/streamingllm.py`, `src/techniques/turboquant.py` (already verified paper-faithful)
- `src/core/*` other than `src/core/harness.py` (engine, models, telemetry, runner)
- `.agents/scripts/slurm_ctl.sh`, `.agents/scripts/kv_bench_gatekeeper.sh`

---

## 3. Concrete Functional Requirements & Technical Design

### 3.1 `cachegen`
1. **2-Bit Delta Quantization:**
   - Quantize delta residual vectors to 4 distinct levels $\{-1.5, -0.5, +0.5, +1.5\}$ (or asymmetric `[0, 3]`), ensuring level `-2` (or bucket 0) is reachable and deadzone collapse ($|\Delta| < 0.5 \cdot \text{scale} \implies 0$) is eliminated.
   - Guard against zero-variance NaNs: `scale = (max_abs / max_val).clamp(min=1e-5)`.
   - Bit-pack 4 items per byte cleanly and unpack symmetrically.
2. **Layer-Tier Bitwidths:**
   - Default layer precision tiers: `8 / 6 / 4` or `8 / 4 / 4` bits across shallow, middle, and deep layers, rather than raw 2-bit truncation without Arithmetic Coding.
3. **Telemetry:**
   - Document in `extra_metrics` that lossless Arithmetic Coding is modeled analytically via Shannon entropy for bitstream size and does not alter numerical tensor values.

### 3.2 `qserve_kv4`
1. **RoPE Channel Pairing in `_ensure_smooth_k`:**
   - Enforce rotation commutativity:
     $$\text{pair\_max} = \max(|K_{*,*,*,:D/2}|, |K_{*,*,*,D/2:}|)$$
     Apply identical channel scaling factor $\lambda_i = \lambda_{i + D/2}$ to both halves of the RoPE channel pair.
2. **Asymmetric UINT4 `[0, 15]` Quantization:**
   - Replace symmetric INT4 `[-8, 7]` with asymmetric UINT4 `[0, 15]`:
     $$\text{scale} = \frac{(x_{\max} - x_{\min}).\text{clamp}(\min=1e-5)}{15.0}, \quad q = \text{round}\left(\frac{x - x_{\min}}{\text{scale}}\right).\text{clamp}(0, 15)$$
   - Allocate and maintain both `scale` and `min` buffers in `QServeKVCache`.

### 3.3 `shadowkv`
1. **Zero-Bounce Prefill Accumulation:**
   - Keep prefill KV resident in GPU VRAM or offload completed chunks D2H once. Eliminate cumulative `[0..needed]` H2D re-copying on every prefill chunk.
   - Run pruning once at the end of prefill (or at the first decode step).
2. **Pinned CPU Buffer & CUDA Synchronization:**
   - Pre-allocate a pinned CPU staging buffer `_pinned_val_gather` (guarded with `if torch.cuda.is_available(): is_pinned()`).
   - Populate via `torch.index_select(..., out=staging_view)`.
   - Use `torch.cuda.Event` and stream synchronization before compute kernels read transferred tensors.
3. **Per-KV-Head Top-$k$ with Softmax:**
   - Apply `F.softmax(attn_scores, dim=-1)` *before* GQA pooling.
   - Support independent top-$k$ chunk selection per KV head via `torch.gather`, maintaining rectangular `[B, H_kv, active_len, D]` for HF SDPA.

### 3.4 `arkvale`
1. **Default Budget:**
   - Set default `active_pages_budget = 128` (2,048 tokens at `page_size = 16`), matching literature and WP-3 peers.
   - Graceful clamp: `effective_budget = min(active_pages_budget, total_pages)` to prevent out-of-bounds on short sequences.
2. **Zero-Bounce Prefill:**
   - Eliminate $O(\text{chunks}^2)$ prefill H2D copying. Keep prefill KV in GPU VRAM during prefill while backing up pages D2H once; evict non-active pages upon entering decode.
3. **Per-KV-Head Page Selection:**
   - Compute AABB page importance independently per KV head and gather top pages per KV head.

### 3.5 `h2o`
1. **Per-KV-Head Heavy-Hitter Eviction:**
   - Graceful bypass: If sequence length $\le \text{recent\_window} + k_{\text{hh}}$, skip eviction and retain full cache.
   - Compute `torch.topk` on `cumulative_scores[:, :, :recent_start]` independently per KV head (shape `[B, H_kv, k_hh]`).
   - Concatenate with recent window indices, sort chronologically per head, and evict non-heavy-hitters via `torch.gather(key_cache, dim=2, index=idx_expanded)`.
   - Update `cumulative_scores` with the matching per-head gather index.

### 3.6 `flexgen_kv`
1. **Enable CPU Delegation:**
   - Default `cpu_delegation = True`.
2. **Decode SDPA Hook & Numerically Stable Online Softmax Merge:**
   - During decode (`q_len == 1`):
     - Transfer only the 1-token query `[B, H_q, 1, D]` (~8 KB) to CPU.
     - Execute CPU attention over CPU-resident quantized history.
     - Execute GPU attention over the 1,024-token active GPU window.
     - Merge partial outputs via online softmax log-sum-exp reduction with numerical safeguards:
       $$m = \max(m_g, m_c)$$
       If all tokens are masked ($m = -\infty$), return zeros or fallback gracefully.
       $$l = e^{m_g - m} l_g + e^{m_c - m} l_c, \quad o = \frac{e^{m_g - m} l_g o_g + e^{m_c - m} l_c o_c}{l + 1e-8}$$

### 3.7 `headq`
1. **Prompt Calibration Pass & Short-Sequence Bypass:**
   - If prompt tokens $\le 4$, bypass PCA side-code and return uncompressed/exact keys.
   - Otherwise, compute per-KV-head Query PCA basis $U_h \in \mathbb{R}^{d \times 4}$ and key normalization statistics across prompt prefill queries.
2. **$A^2$-Weighted Value Precision Policy:**
   - Track squared attention readout weights $w_j = \sum_t p_{t, j}^2$ during prefill.
   - Allocate higher precision (e.g., 8-bit/BF16) to high-$w_j$ tokens and lower precision (2-bit/4-bit) to the remainder under the same average memory budget.

### 3.8 `infinigen`
1. **Speculative Rehearsal Forward Pre-Hook with Mandatory Teardown:**
   - Install forward pre-hook on transformer layers so Layer $(i-1)$'s normalized input $X_a^{(i-1)}$ projects through Layer $i$'s partial query weights $W_{Q, i}^{\text{partial}}$ to speculate block masks and fire async PCIe DMA while Layer $(i-1)$ FFN runs. Layer 0 uses dense or its own query.
   - Store hook handles in `self.hook_handles` and ensure complete unregistration in `reset()` or teardown to prevent global state leaks across tests and benchmark runs.
2. **Query SVD & Metric Alignment:**
   - Compute skew matrix $A_\ell$ from Query SVD ($W_Q = U \Sigma V^\top \implies A = V$).
   - Column selection via $\sum (|\tilde{Q}| + |\tilde{K}|)$.
   - Scale scores by $D^{-0.5} = 1/\sqrt{d_{\text{head}}}$.
   - Eliminate quadratic prefill H2D bounce (offload D2H once during prefill).

### 3.9 `epicache`
1. **Episodic Segmentation & Short-Sequence Bypass:**
   - If prompt tokens $< 16$, bypass episodic clustering and keep all tokens in active cache.
   - Otherwise, segment prompt into $E=4$ episodes; compute medoids via mean-pooled Key/hidden states.
2. **Medoid Cross-Attention Eviction:**
   - Score tokens during prefill via medoid cross-attention (not Key L2 norm).
   - Store compressed episode caches in Host CPU Episode Bank.
3. **Dynamic Query Routing:**
   - Invoke `route_query_to_episode()` at the query boundary to select and transfer the best-matching episode cache from CPU to GPU VRAM, populating `extra_metrics["episodic_routing_active"] = True`.

---

## 4. Testable Acceptance Criteria (Gate C Falsifiable Matrix)

All unit tests in `tests/test_wp3_paper_fidelity.py` must run in seconds on CPU without network downloads using synthetic tensors or micro-model configs:

- **AC-1 (CacheGen 2-Bit):** Gaussian inputs produce 4 distinct levels; `clamp(min=1e-5)` prevents NaNs on `torch.zeros`; deadzone $< 50\%$.
- **AC-2 (QServe-KV4 RoPE & UINT4):** `smooth_k[..., :D//2] == smooth_k[..., D//2:]`; values $\in [0, 15]$ with valid `scales` and `mins`; constant input outputs zero-clamped scale without NaNs.
- **AC-3 (ShadowKV Zero-Bounce & Pinned DMA):** Prefill H2D bounce bytes is 0; `staging.is_pinned()` is verified when CUDA is available; top-$k$ chunks selected per KV head after `F.softmax`.
- **AC-4 (ArkVale Budget & Zero-Bounce):** Default `active_pages_budget == 128`; prompt of length 10 does not crash (clamped to available pages); prefill H2D bounce is 0.
- **AC-5 (H2O Per-Head Isolation & Short Bypass):** On synthetic 2-head input, Head 0 retains token 10 and Head 1 retains token 50 independently; sequence length $\le 4$ gracefully bypasses eviction.
- **AC-6 (FlexGen-KV CPU Delegation):** Decode step H2D transfer $< 64\text{ KB/tok}$; log-sum-exp merge matches dense reference attention within 4-bit tolerance; all-masked chunk does not produce NaNs.
- **AC-7 (HeadQ Prompt Calibration & $A^2$ Policy):** Prompt query PCA generates $U_h \in \mathbb{R}^{d \times 4}$; top-$w_j$ tokens receive higher value bitwidth; sequence length $\le 3$ bypasses PCA without LinAlgError.
- **AC-8 (InfiniGen Speculative Hook & Teardown):** Layer $(i-1)$ input alters Layer $i$ prefetch mask; `reset()` cleanly removes all `_forward_pre_hooks` (verified `len(hooks) == 0`).
- **AC-9 (EpiCache Routing & Short Bypass):** Query with Topic 0 loads Episode 0 from CPU bank; `extra_metrics["episodic_routing_active"] == True`; short sequence bypasses clustering.
- **AC-10 (Slurm Suite & Backwards Compatibility):** `src/config/suites.json` includes `"wp3_paper_fidelity_all9"`; all 253 existing unit tests pass cleanly.
