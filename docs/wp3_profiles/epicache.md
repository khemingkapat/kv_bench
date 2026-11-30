# WP3-11: EpiCache

**Primary Axis:** `STRUCTURAL` | **All Axes:** `STRUCTURAL, SPATIAL` | **Model:** `Qwen3-4B-Instruct-2507` (16.0 GiB Cap, PyTorch Native SDPA)

**Artifact Provenance (SHA-256):** `epicache_hardware_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`44f1acc185f7…`) | `epicache_longmem_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`9f663dc8813d…`) | `epicache_niah_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`b405112388ec…`)

---

## 1. What It Does & How (Brief)

EpiCache clusters conversational/context history into episodic segments and allocates per-layer KV budgets according to layer sensitivity, pruning low-sensitivity tokens within each episode to fit a compact GPU budget.

- **Evaluated Configuration:** `num_episodes=4`, `episode_budget_tokens=1024`, `layer_sensitivity_alpha=2.0`, `block_size=16`

---

## 2. Empirical Results

### 2.1 Hardware Metric Sweep (512 → 32,768)

| Context | Status | Peak Alloc (MB) | Peak Reserved (MB) | Warm TTFT (s) | Cold TTFT (s) | TPOT Mean (ms) | TPOT P95 (ms) | Throughput (tok/s) | Host RSS Δ (MB) | Memcpy (B/tok) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | SUCCESS | 7903.4 | 7978.0 | 0.084 | 0.000 | 36.48 | 36.48 | 27.41 | 1596.1 | 17201183.4 |
| 1024 | SUCCESS | 8126.8 | 8190.0 | 0.113 | 0.000 | 37.57 | 37.57 | 26.62 | 1745.7 | 26558272.9 |
| 2048 | SUCCESS | 8519.8 | 8624.0 | 0.242 | 0.000 | 47.01 | 47.01 | 21.27 | 2068.4 | 28214847.9 |
| 4096 | SUCCESS | 8567.2 | 8924.0 | 0.490 | 0.000 | 61.49 | 61.49 | 16.26 | 2628.6 | 31527997.9 |
| 8192 | SUCCESS | 8567.2 | 8930.0 | 1.139 | 0.000 | 92.91 | 92.91 | 10.76 | 3752.8 | 38154297.9 |
| 16384 | SUCCESS | 8567.3 | 9008.0 | 2.009 | 0.000 | 149.51 | 149.51 | 6.69 | 5977.7 | 51406897.9 |
| 32768 | SUCCESS | 8567.4 | 9012.0 | 4.022 | 0.000 | 269.33 | 269.33 | 3.71 | 10460.1 | 77912097.9 |

![EpiCache Hardware Sweep](../figures/wp3/epicache/hardware_sweep.png)

### 2.2 KL Divergence & Logit Fidelity

#### PG-19 Hardware Sweep

| Context | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 512 | 11.7434 | 15.4196 | 7.81 |
| 1024 | 9.7476 | 15.4247 | 29.69 |
| 2048 | 10.3368 | 15.4249 | 20.31 |
| 4096 | 6.6473 | 15.2016 | 48.44 |
| 8192 | 10.6447 | 15.4249 | 25.00 |
| 16384 | 11.1699 | 15.4249 | 18.75 |
| 32768 | 10.9223 | 15.4249 | 21.88 |

#### LongMemEval Conversational Sweep

| Context Tier | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 32768 | 14.2542 | 15.4249 | 4.88 |

![EpiCache KL Fidelity](../figures/wp3/epicache/kl_fidelity.png)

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
| 0.8 | PASS | FAIL |
| 0.9 | PASS | PASS |
| **Overall Accuracy** | **20.0%** | **10.0%** |

### 2.4 LongMemEval & Post-Hoc Diagnostics

**LongMemEval (150 Quantile-Sampled Official Questions, Single-Pass Native Length @ 32K, Chat Template, `max_tokens=128`, Semantic Graded):**

| Context Ceiling | Semantic Acc | Pass / Total | Quality Regressions | Baseline Limitations | Unexpected Gains | EOS Clean Stops | Mean Retention | Eff. Bitwidth |
|---:|---:|:---:|---:|---:|---:|:---:|---:|---:|
| 32768 | **37.3%** | **56/150** | 43 | 51 | 0 | 65/150 | 0.21 | 3.40 |

#### 5-Capability Semantic Accuracy Breakdown (30 Official Questions / Capability)

| Capability | Samples | Technique Acc | Baseline Acc | Δ vs. Baseline |
|---|---:|---:|---:|---:|
| `fact_recall` | 30 | 66.7% | 90.0% | -23.3% |
| `cross_session_reasoning` | 30 | 3.3% | 43.3% | -40.0% |
| `information_update` | 30 | 30.0% | 66.7% | -36.7% |
| `relative_timeframe` | 30 | 0.0% | 30.0% | -30.0% |
| `unanswerable_refusal` | 30 | 86.7% | 100.0% | -13.3% |

![EpiCache LongMemEval Diagnostics](../figures/wp3/epicache/longmem_diagnostics.png)

---

## 3. Diagnostic Analysis & Metric-Backed Pros/Cons

### Why It Is Better or Worse Than Baseline

Tested with num_episodes=4, episode_budget_tokens=1,024, and layer_sensitivity_alpha=2.0. Because episodic clustering operates independently of exact-string needle tokens, isolated facts or passcodes can be pruned when budgets are tight.

On the 2D NIAH diagnostic sweep, exact-match retrieval across depths 0.0–0.9 is **2048: 20%, 4096: 10%**.

On LongMemEval (150 quantile-sampled official questions at native length up to 32K, chat-templated, `max_tokens=128`, semantically graded), EpiCache achieves **56/150 (37.3%)** vs. baseline **99/150 (66.0%)**, with **43** quality regressions and mean KV retention ratio **0.21**.

### Pros

- Reduces peak allocated VRAM at 32K by **35.2%** (8567 MB vs. 13225 MB baseline).

### Cons

- Decode latency at 32K is **9.23x slower** than baseline (**269.3 ms/tok** vs. 29.2 ms/tok).
- High host-device transfer volume at 32K (**77912098 B/tok**, Host RSS Δ = **10460 MB**).
- Elevated PG-19 logit divergence (mean KL = **10.17**, Top-1 = **24.6%**).
- NIAH retrieval drops to **10%** at 4,096 tokens (failing at depths `[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]`), confirming loss of early/non-local needle tokens.
- Degrades LongMemEval semantic accuracy to **56/150 (37.3%)** vs. 99/150 (66.0%) baseline (**43** quality regressions).
