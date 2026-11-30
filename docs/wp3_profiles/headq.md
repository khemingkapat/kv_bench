# WP3-4: HeadQ

**Primary Axis:** `STRUCTURAL` | **All Axes:** `STRUCTURAL` | **Model:** `Qwen3-4B-Instruct-2507` (16.0 GiB Cap, PyTorch Native SDPA)

**Artifact Provenance (SHA-256):** `headq_hardware_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`c3aa777140ac…`) | `headq_longmem_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`f18043d3c087…`) | `headq_niah_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`ecd17603f6c1…`)

---

## 1. What It Does & How (Brief)

HeadQ compresses Keys aggressively down to 2 bits while storing Values at 4 bits, augmenting the quantized Keys with a low-rank PCA residual side-code to recover high-variance attention directions.

- **Evaluated Configuration:** `key_bits=2`, `val_bits=4`, `pca_rank=4`, `sidecode_bits=4`, `block_size=16`

---

## 2. Empirical Results

### 2.1 Hardware Metric Sweep (512 → 32,768)

| Context | Status | Peak Alloc (MB) | Peak Reserved (MB) | Warm TTFT (s) | Cold TTFT (s) | TPOT Mean (ms) | TPOT P95 (ms) | Throughput (tok/s) | Host RSS Δ (MB) | Memcpy (B/tok) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | SUCCESS | 7885.4 | 7904.0 | 0.796 | 0.000 | 68.77 | 68.77 | 14.54 | 2768.8 | 1033.6 |
| 1024 | SUCCESS | 8257.6 | 8324.0 | 0.902 | 0.000 | 68.29 | 68.29 | 14.64 | 2766.8 | 1159.6 |
| 2048 | SUCCESS | 8376.3 | 8430.0 | 1.023 | 0.000 | 68.89 | 68.89 | 14.52 | 2797.6 | 1425.8 |
| 4096 | SUCCESS | 8455.0 | 8732.0 | 1.275 | 0.000 | 68.25 | 68.25 | 14.65 | 2845.8 | 1958.0 |
| 8192 | SUCCESS | 8723.5 | 8812.0 | 1.925 | 0.000 | 70.48 | 70.48 | 14.19 | 2940.2 | 3022.5 |
| 16384 | SUCCESS | 9089.4 | 9332.0 | 3.741 | 0.000 | 89.40 | 89.40 | 11.19 | 3104.2 | 5151.5 |
| 32768 | SUCCESS | 10151.5 | 10552.0 | 9.834 | 0.000 | 172.84 | 172.84 | 5.79 | 3460.8 | 9409.5 |

![HeadQ Hardware Sweep](../figures/wp3/headq/hardware_sweep.png)

### 2.2 KL Divergence & Logit Fidelity

#### PG-19 Hardware Sweep

| Context | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 512 | 12.5999 | 15.4201 | 9.38 |
| 1024 | 11.9903 | 15.4247 | 14.06 |
| 2048 | 12.7999 | 15.4249 | 10.94 |
| 4096 | 12.1339 | 15.2318 | 7.81 |
| 8192 | 10.5739 | 15.4249 | 25.00 |
| 16384 | 13.3144 | 15.4249 | 3.12 |
| 32768 | 12.7547 | 15.4249 | 7.81 |

#### LongMemEval Conversational Sweep

| Context Tier | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 32768 | 12.7675 | 15.4249 | 13.40 |

![HeadQ KL Fidelity](../figures/wp3/headq/kl_fidelity.png)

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
| 32768 | **42.7%** | **64/150** | 39 | 47 | 4 | 142/150 | 1.00 | 3.25 |

#### 5-Capability Semantic Accuracy Breakdown (30 Official Questions / Capability)

| Capability | Samples | Technique Acc | Baseline Acc | Δ vs. Baseline |
|---|---:|---:|---:|---:|
| `fact_recall` | 30 | 56.7% | 90.0% | -33.3% |
| `cross_session_reasoning` | 30 | 0.0% | 43.3% | -43.3% |
| `information_update` | 30 | 56.7% | 66.7% | -10.0% |
| `relative_timeframe` | 30 | 10.0% | 30.0% | -20.0% |
| `unanswerable_refusal` | 30 | 90.0% | 100.0% | -10.0% |

![HeadQ LongMemEval Diagnostics](../figures/wp3/headq/longmem_diagnostics.png)

---

## 3. Diagnostic Analysis & Metric-Backed Pros/Cons

### Why It Is Better or Worse Than Baseline

Tested with key_bits=2, val_bits=4, pca_rank=4, and sidecode_bits=4. At 2-bit key precision, even small quantization scale mismatches or uncalibrated residual projections can severely distort Q·K^T attention logits.

On the 2D NIAH diagnostic sweep, exact-match retrieval across depths 0.0–0.9 is **2048: 100%, 4096: 100%**.

On LongMemEval (150 quantile-sampled official questions at native length up to 32K, chat-templated, `max_tokens=128`, semantically graded), HeadQ achieves **64/150 (42.7%)** vs. baseline **99/150 (66.0%)**, with **39** quality regressions and mean KV retention ratio **1.00**.

### Pros

- Reduces peak allocated VRAM at 32K by **23.2%** (10152 MB vs. 13225 MB baseline).
- Achieves **100% NIAH exact-match retrieval** across all depths (0.0–0.9) at both 2,048 and 4,096 context lengths.

### Cons

- Decode latency at 32K is **5.93x slower** than baseline (**172.8 ms/tok** vs. 29.2 ms/tok).
- Elevated PG-19 logit divergence (mean KL = **12.31**, Top-1 = **11.2%**).
- Degrades LongMemEval semantic accuracy to **64/150 (42.7%)** vs. 99/150 (66.0%) baseline (**39** quality regressions).
