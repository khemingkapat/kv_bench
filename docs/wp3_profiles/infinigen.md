# WP3-9: InfiniGen

**Primary Axis:** `SPATIAL` | **All Axes:** `SPATIAL, TEMPORAL, STRUCTURAL` | **Model:** `Qwen3-4B-Instruct-2507` (16.0 GiB Cap, PyTorch Native SDPA)

**Artifact Provenance (SHA-256):** `infinigen_hardware_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`25ca45ad3d3f…`) | `infinigen_longmem_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`3ca66bc9cf74…`) | `infinigen_niah_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`2f845d257dbd…`)

---

## 1. What It Does & How (Brief)

InfiniGen speculatively prefetches important KV blocks from CPU memory one layer ahead by using low-rank key proxies and threshold-based importance prediction to overlap host-to-device transfers with layer computation.

- **Evaluated Configuration:** `k_proxy_ratio=0.3`, `alpha_threshold=4.0`, `block_size=16`, `max_budget_ratio=0.35`, `swap_space_gb=4`

---

## 2. Empirical Results

### 2.1 Hardware Metric Sweep (512 → 32,768)

| Context | Status | Peak Alloc (MB) | Peak Reserved (MB) | Warm TTFT (s) | Cold TTFT (s) | TPOT Mean (ms) | TPOT P95 (ms) | Throughput (tok/s) | Host RSS Δ (MB) | Memcpy (B/tok) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | SUCCESS | 7947.9 | 8024.0 | 0.160 | 0.000 | 57.31 | 57.31 | 17.45 | 2335.2 | 13767050.1 |
| 1024 | SUCCESS | 8171.3 | 8442.0 | 0.211 | 0.000 | 75.23 | 75.23 | 13.29 | 2473.4 | 39478618.9 |
| 2048 | SUCCESS | 8671.5 | 8850.0 | 0.364 | 0.000 | 99.60 | 99.60 | 10.04 | 3558.6 | 80483882.2 |
| 4096 | SUCCESS | 9103.6 | 9450.0 | 0.778 | 0.000 | 135.13 | 135.13 | 7.40 | 3562.7 | 139159852.1 |
| 8192 | SUCCESS | 9965.3 | 10330.0 | 1.977 | 0.000 | 204.77 | 204.77 | 4.88 | 5415.0 | 273201114.6 |
| 16384 | SUCCESS | 11724.9 | 12290.0 | 5.982 | 0.000 | 375.48 | 375.48 | 2.66 | 8420.0 | 585991290.1 |
| 32768 | FAILED | — | — | — | — | — | — | — | — | — |

![InfiniGen Hardware Sweep](../figures/wp3/infinigen/hardware_sweep.png)

> **Missing Data Note:** Context(s) `32768` (Subprocess terminated with exit code -9) did not complete (host OOM / process terminated) and are shown as missing (`—`) rather than plotted as `0`.

### 2.2 KL Divergence & Logit Fidelity

#### PG-19 Hardware Sweep

| Context | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 512 | 12.8489 | 15.4200 | 7.81 |
| 1024 | 9.9567 | 15.4247 | 28.12 |
| 2048 | 9.8702 | 15.4249 | 28.12 |
| 4096 | 7.3025 | 15.1387 | 46.88 |
| 8192 | 11.7583 | 15.4249 | 10.94 |
| 16384 | 12.5022 | 15.4249 | 9.38 |

#### LongMemEval Conversational Sweep

| Context Tier | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 32768 | 6.3559 | 15.4249 | 55.96 |

![InfiniGen KL Fidelity](../figures/wp3/infinigen/kl_fidelity.png)

### 2.3 Needle-In-A-Haystack (NIAH) 2D Sweep

| Depth \ Context | 2048 | 4096 |
|---:|:---:|:---:|
| 0.0 | PASS | PASS |
| 0.1 | PASS | PASS |
| 0.2 | PASS | PASS |
| 0.3 | PASS | PASS |
| 0.4 | PASS | PASS |
| 0.5 | PASS | PASS |
| 0.6 | PASS | PASS |
| 0.7 | PASS | PASS |
| 0.8 | PASS | PASS |
| 0.9 | PASS | PASS |
| **Overall Accuracy** | **100.0%** | **100.0%** |

### 2.4 LongMemEval & Post-Hoc Diagnostics

**LongMemEval (150 Quantile-Sampled Official Questions, Single-Pass Native Length @ 32K, Chat Template, `max_tokens=128`, Semantic Graded):**

| Context Ceiling | Semantic Acc | Pass / Total | Quality Regressions | Baseline Limitations | Unexpected Gains | EOS Clean Stops | Mean Retention | Eff. Bitwidth |
|---:|---:|:---:|---:|---:|---:|:---:|---:|---:|
| 32768 | **67.3%** | **101/150** | 4 | 45 | 6 | 142/150 | 1.00 | 16.00 |

#### 5-Capability Semantic Accuracy Breakdown (30 Official Questions / Capability)

| Capability | Samples | Technique Acc | Baseline Acc | Δ vs. Baseline |
|---|---:|---:|---:|---:|
| `fact_recall` | 30 | 90.0% | 90.0% | +0.0% |
| `cross_session_reasoning` | 30 | 46.7% | 43.3% | +3.3% |
| `information_update` | 30 | 70.0% | 66.7% | +3.3% |
| `relative_timeframe` | 30 | 33.3% | 30.0% | +3.3% |
| `unanswerable_refusal` | 30 | 96.7% | 100.0% | -3.3% |

![InfiniGen LongMemEval Diagnostics](../figures/wp3/infinigen/longmem_diagnostics.png)

---

## 3. Diagnostic Analysis & Metric-Backed Pros/Cons

### Why It Is Better or Worse Than Baseline

Tested with k_proxy_ratio=0.3, alpha_threshold=4.0, and max_budget_ratio=0.35. Maintaining proxy projections and speculative prefetch buffers alongside CPU swap introduces substantial auxiliary GPU memory and control-plane overhead.

On the 2D NIAH diagnostic sweep, exact-match retrieval across depths 0.0–0.9 is **2048: 100%, 4096: 100%**.

On LongMemEval (150 quantile-sampled official questions at native length up to 32K, chat-templated, `max_tokens=128`, semantically graded), InfiniGen achieves **101/150 (67.3%)** vs. baseline **99/150 (66.0%)**, with **4** quality regressions and mean KV retention ratio **1.00**.

### Pros

- Achieves **100% NIAH exact-match retrieval** across all depths (0.0–0.9) at both 2,048 and 4,096 context lengths.
- Preserves strong LongMemEval semantic accuracy (**101/150 = 67.3%** vs. 99/150 = 66.0% baseline; **4** quality regressions).

### Cons

- Hardware sweep failed at context(s) **32768** (**Subprocess terminated with exit code -9**).
- Elevated PG-19 logit divergence (mean KL = **10.71**, Top-1 = **21.9%**).
