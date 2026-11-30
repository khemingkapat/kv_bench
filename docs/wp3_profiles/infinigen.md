# WP3-9: InfiniGen

**Primary Axis:** `SPATIAL` | **All Axes:** `SPATIAL, TEMPORAL, STRUCTURAL` | **Model:** `Qwen3-4B-Instruct-2507` (16.0 GiB Cap, PyTorch Native SDPA)

**Artifact Provenance (SHA-256):** `infinigen_hardware_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`5a7c462b7b06…`) | `infinigen_longmem_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`7de335c39d7b…`) | `infinigen_niah_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`1e382e024b34…`)

---

## 1. What It Does & How (Brief)

InfiniGen speculatively prefetches important KV blocks from CPU memory one layer ahead by using low-rank key proxies and threshold-based importance prediction to overlap host-to-device transfers with layer computation.

- **Evaluated Configuration:** `k_proxy_ratio=0.3`, `alpha_threshold=4.0`, `block_size=16`, `max_budget_ratio=0.35`, `swap_space_gb=4`

---

## 2. Empirical Results

### 2.1 Hardware Metric Sweep (512 → 32,768)

| Context | Status | Peak Alloc (MB) | Peak Reserved (MB) | Warm TTFT (s) | Cold TTFT (s) | TPOT Mean (ms) | TPOT P95 (ms) | Throughput (tok/s) | Host RSS Δ (MB) | Memcpy (B/tok) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | SUCCESS | 8088.6 | 8182.0 | 0.479 | 0.000 | 46.79 | 46.79 | 21.37 | 2318.9 | 12799978.8 |
| 1024 | SUCCESS | 8172.4 | 8444.0 | 0.519 | 0.000 | 46.81 | 46.81 | 21.36 | 2324.1 | 17680249.1 |
| 2048 | SUCCESS | 8671.5 | 8850.0 | 0.667 | 0.000 | 62.49 | 62.49 | 16.00 | 3085.3 | 47041741.6 |
| 4096 | SUCCESS | 9103.6 | 9450.0 | 1.063 | 0.000 | 164.19 | 164.19 | 6.09 | 6197.2 | 231949922.9 |
| 8192 | SUCCESS | 9965.3 | 10330.0 | 2.203 | 0.000 | 183.19 | 183.19 | 5.46 | 9052.6 | 297985049.5 |
| 16384 | FAILED | — | — | — | — | — | — | — | — | — |
| 32768 | FAILED | — | — | — | — | — | — | — | — | — |

![InfiniGen Hardware Sweep](../figures/wp3/infinigen/hardware_sweep.png)

> **Missing Data Note:** Context(s) `16384` (Subprocess terminated with exit code -9), `32768` (Subprocess terminated with exit code -9) did not complete (host OOM / process terminated) and are shown as missing (`—`) rather than plotted as `0`.

### 2.2 KL Divergence & Logit Fidelity

#### PG-19 Hardware Sweep

| Context | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 512 | 6.8066 | 15.3972 | 4.69 |
| 1024 | 3.0905 | 15.3985 | 3.12 |
| 2048 | 4.3715 | 14.7357 | 1.56 |
| 4096 | 12.3961 | 15.1905 | 4.69 |
| 8192 | 5.2878 | 15.4180 | 12.50 |

#### LongMemEval Conversational Sweep

| Context Tier | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 32768 | 8.9842 | 15.4249 | 4.93 |

![InfiniGen KL Fidelity](../figures/wp3/infinigen/kl_fidelity.png)

### 2.3 Needle-In-A-Haystack (NIAH) 2D Sweep

| Depth \ Context | 2048 | 4096 |
|---:|:---:|:---:|
| 0.0 | FAIL | FAIL |
| 0.1 | FAIL | FAIL |
| 0.2 | FAIL | FAIL |
| 0.3 | FAIL | FAIL |
| 0.4 | FAIL | FAIL |
| 0.5 | FAIL | FAIL |
| 0.6 | FAIL | FAIL |
| 0.7 | FAIL | FAIL |
| 0.8 | FAIL | FAIL |
| 0.9 | FAIL | FAIL |
| **Overall Accuracy** | **0.0%** | **0.0%** |

### 2.4 LongMemEval & Post-Hoc Diagnostics

**LongMemEval (150 Quantile-Sampled Official Questions, Single-Pass Native Length @ 32K, Chat Template, `max_tokens=128`, Semantic Graded):**

| Context Ceiling | Semantic Acc | Pass / Total | Quality Regressions | Baseline Limitations | Unexpected Gains | EOS Clean Stops | Mean Retention | Eff. Bitwidth |
|---:|---:|:---:|---:|---:|---:|:---:|---:|---:|
| 32768 | **15.3%** | **23/150** | 77 | 50 | 1 | 54/150 | 1.00 | 16.00 |

#### 5-Capability Semantic Accuracy Breakdown (30 Official Questions / Capability)

| Capability | Samples | Technique Acc | Baseline Acc | Δ vs. Baseline |
|---|---:|---:|---:|---:|
| `fact_recall` | 30 | 30.0% | 90.0% | -60.0% |
| `cross_session_reasoning` | 30 | 0.0% | 43.3% | -43.3% |
| `information_update` | 30 | 3.3% | 66.7% | -63.3% |
| `relative_timeframe` | 30 | 10.0% | 30.0% | -20.0% |
| `unanswerable_refusal` | 30 | 33.3% | 100.0% | -66.7% |

![InfiniGen LongMemEval Diagnostics](../figures/wp3/infinigen/longmem_diagnostics.png)

---

## 3. Diagnostic Analysis & Metric-Backed Pros/Cons

### Why It Is Better or Worse Than Baseline

Tested with k_proxy_ratio=0.3, alpha_threshold=4.0, and max_budget_ratio=0.35. Maintaining proxy projections and speculative prefetch buffers alongside CPU swap introduces substantial auxiliary GPU memory and control-plane overhead.

On the 2D NIAH diagnostic sweep, exact-match retrieval across depths 0.0–0.9 is **2048: 0%, 4096: 0%**.

On LongMemEval (150 quantile-sampled official questions at native length up to 32K, chat-templated, `max_tokens=128`, semantically graded), InfiniGen achieves **23/150 (15.3%)** vs. baseline **99/150 (66.0%)**, with **77** quality regressions and mean KV retention ratio **1.00**.

### Pros

- No clear advantage observed over baseline in the current run.

### Cons

- Hardware sweep failed at context(s) **16384, 32768** (**Subprocess terminated with exit code -9**).
- Elevated PG-19 logit divergence (mean KL = **6.39**, Top-1 = **5.3%**).
- NIAH retrieval drops to **0%** at 4,096 tokens (failing at depths `[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`), confirming loss of early/non-local needle tokens.
- Degrades LongMemEval semantic accuracy to **23/150 (15.3%)** vs. 99/150 (66.0%) baseline (**77** quality regressions).
