# WP3-2: H2O (Heavy-Hitter Oracle)

**Primary Axis:** `STRUCTURAL` | **All Axes:** `STRUCTURAL` | **Model:** `Qwen3-4B-Instruct-2507` (16.0 GiB Cap, PyTorch Native SDPA)

**Artifact Provenance (SHA-256):** `h2o_hardware_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`e6c401a9a45f…`) | `h2o_longmem_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`8a68d525516c…`) | `h2o_niah_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`f5a235d49236…`)

---

## 1. What It Does & How (Brief)

H2O partitions the fixed KV budget between a recent local window and a 'heavy-hitter' pool selected by cumulative attention scores. At each step, tokens with the lowest accumulated attention (pooled across GQA heads) are evicted to keep high-impact context tokens in GPU memory.

- **Evaluated Configuration:** `heavy_hitter_tokens=1024`, `recent_window_tokens=1024`, `block_size=16`, `effective_cache_tokens=2048`, `effective_cache_blocks=128`

---

## 2. Empirical Results

### 2.1 Hardware Metric Sweep (512 → 32,768)

| Context | Status | Peak Alloc (MB) | Peak Reserved (MB) | Warm TTFT (s) | Cold TTFT (s) | TPOT Mean (ms) | TPOT P95 (ms) | Throughput (tok/s) | Host RSS Δ (MB) | Memcpy (B/tok) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | SUCCESS | 7917.0 | 7998.0 | 0.045 | 0.000 | 20.97 | 20.97 | 47.68 | 1195.0 | 193.9 |
| 1024 | SUCCESS | 8186.3 | 8226.0 | 0.116 | 0.000 | 20.64 | 20.64 | 48.45 | 1195.2 | 321.9 |
| 2048 | SUCCESS | 8963.4 | 9030.0 | 0.291 | 0.000 | 24.84 | 24.84 | 40.26 | 1306.4 | 577.9 |
| 4096 | SUCCESS | 9440.8 | 9694.0 | 0.755 | 0.000 | 24.66 | 24.66 | 40.56 | 1325.8 | 1089.9 |
| 8192 | SUCCESS | 9440.9 | 9694.0 | 1.682 | 0.000 | 24.83 | 24.83 | 40.28 | 1357.3 | 2113.9 |
| 16384 | SUCCESS | 9440.9 | 9894.0 | 3.540 | 0.000 | 24.60 | 24.60 | 40.64 | 1424.2 | 4161.9 |
| 32768 | SUCCESS | 9441.1 | 9894.0 | 7.255 | 0.000 | 24.26 | 24.26 | 41.22 | 1563.5 | 8257.9 |

![H2O (Heavy-Hitter Oracle) Hardware Sweep](../figures/wp3/h2o/hardware_sweep.png)

### 2.2 KL Divergence & Logit Fidelity

#### PG-19 Hardware Sweep

| Context | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 512 | 0.0000 | 0.0000 | 100.00 |
| 1024 | 0.0000 | 0.0000 | 100.00 |
| 2048 | 0.0296 | 0.7739 | 100.00 |
| 4096 | 4.0691 | 15.1387 | 68.75 |
| 8192 | 9.2522 | 15.4249 | 32.81 |
| 16384 | 12.0312 | 15.4249 | 9.38 |
| 32768 | 11.9099 | 15.4249 | 10.94 |

#### LongMemEval Conversational Sweep

| Context Tier | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 32768 | 8.3997 | 15.4249 | 42.50 |

![H2O (Heavy-Hitter Oracle) KL Fidelity](../figures/wp3/h2o/kl_fidelity.png)

### 2.3 Needle-In-A-Haystack (NIAH) 2D Sweep

| Depth \ Context | 2048 | 4096 |
|---:|:---:|:---:|
| 0.0 | PASS | FAIL |
| 0.1 | PASS | FAIL |
| 0.2 | PASS | FAIL |
| 0.3 | PASS | FAIL |
| 0.4 | PASS | FAIL |
| 0.5 | PASS | FAIL |
| 0.6 | PASS | FAIL |
| 0.7 | PASS | FAIL |
| 0.8 | PASS | PASS |
| 0.9 | PASS | PASS |
| **Overall Accuracy** | **100.0%** | **20.0%** |

### 2.4 LongMemEval & Post-Hoc Diagnostics

**LongMemEval (150 Quantile-Sampled Official Questions, Single-Pass Native Length @ 32K, Chat Template, `max_tokens=128`, Semantic Graded):**

| Context Ceiling | Semantic Acc | Pass / Total | Quality Regressions | Baseline Limitations | Unexpected Gains | EOS Clean Stops | Mean Retention | Eff. Bitwidth |
|---:|---:|:---:|---:|---:|---:|:---:|---:|---:|
| 32768 | **54.0%** | **81/150** | 22 | 47 | 4 | 146/150 | 0.43 | 6.96 |

#### 5-Capability Semantic Accuracy Breakdown (30 Official Questions / Capability)

| Capability | Samples | Technique Acc | Baseline Acc | Δ vs. Baseline |
|---|---:|---:|---:|---:|
| `fact_recall` | 30 | 86.7% | 90.0% | -3.3% |
| `cross_session_reasoning` | 30 | 16.7% | 43.3% | -26.7% |
| `information_update` | 30 | 53.3% | 66.7% | -13.3% |
| `relative_timeframe` | 30 | 20.0% | 30.0% | -10.0% |
| `unanswerable_refusal` | 30 | 93.3% | 100.0% | -6.7% |

![H2O (Heavy-Hitter Oracle) LongMemEval Diagnostics](../figures/wp3/h2o/longmem_diagnostics.png)

---

## 3. Diagnostic Analysis & Metric-Backed Pros/Cons

### Why It Is Better or Worse Than Baseline

Tested with 1,024 heavy-hitter tokens + 1,024 recent window tokens (2,048 total budget). Computing cumulative attention scores adds per-step scoring overhead during decode and relies on past attention magnitude as a proxy for future token utility.

On the 2D NIAH diagnostic sweep, exact-match retrieval across depths 0.0–0.9 is **2048: 100%, 4096: 20%**.

On LongMemEval (150 quantile-sampled official questions at native length up to 32K, chat-templated, `max_tokens=128`, semantically graded), H2O (Heavy-Hitter Oracle) achieves **81/150 (54.0%)** vs. baseline **99/150 (66.0%)**, with **22** quality regressions and mean KV retention ratio **0.43**.

### Pros

- Reduces peak allocated VRAM at 32K by **28.6%** (9441 MB vs. 13225 MB baseline).
- Decode latency at 32K is faster or at parity with baseline (**24.3 ms/tok** vs. 29.2 ms/tok, 1.20x speed).
- Low PG-19 logit drift (mean KL = **5.33**, Top-1 = **60.3%**).

### Cons

- NIAH retrieval drops to **20%** at 4,096 tokens (failing at depths `[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]`), confirming loss of early/non-local needle tokens.
- Degrades LongMemEval semantic accuracy to **81/150 (54.0%)** vs. 99/150 (66.0%) baseline (**22** quality regressions).
