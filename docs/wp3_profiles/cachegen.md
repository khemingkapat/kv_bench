# WP3-8: CacheGen

**Primary Axis:** `STRUCTURAL` | **All Axes:** `STRUCTURAL, SPATIAL` | **Model:** `Qwen3-4B-Instruct-2507` (16.0 GiB Cap, PyTorch Native SDPA)

**Artifact Provenance (SHA-256):** `cachegen_hardware_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`bbc742575194…`) | `cachegen_longmem_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`3457a4deb105…`) | `cachegen_niah_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`2ddef0076ee5…`)

---

## 1. What It Does & How (Brief)

CacheGen encodes KV tensors using anchor-delta compression (storing periodic anchor tokens at higher precision and encoding intermediate tokens as deltas) combined with layer-tiered bit allocation across shallow, middle, and deep transformer layers.

- **Evaluated Configuration:** `anchor_group_size=10`, `shallow_bits=8`, `mid_bits=4`, `deep_bits=4`, `block_size=16`

---

## 2. Empirical Results

### 2.1 Hardware Metric Sweep (512 → 32,768)

| Context | Status | Peak Alloc (MB) | Peak Reserved (MB) | Warm TTFT (s) | Cold TTFT (s) | TPOT Mean (ms) | TPOT P95 (ms) | Throughput (tok/s) | Host RSS Δ (MB) | Memcpy (B/tok) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | SUCCESS | 7897.8 | 7912.0 | 0.061 | 0.000 | 33.08 | 33.08 | 30.23 | 1765.2 | 245.8 |
| 1024 | SUCCESS | 8113.6 | 8122.0 | 0.093 | 0.000 | 33.49 | 33.49 | 29.86 | 1768.0 | 373.8 |
| 2048 | SUCCESS | 8406.0 | 8452.0 | 0.197 | 0.000 | 33.36 | 33.36 | 29.98 | 1991.1 | 634.9 |
| 4096 | SUCCESS | 8533.1 | 8732.0 | 0.425 | 0.000 | 33.78 | 33.78 | 29.60 | 2007.6 | 1150.2 |
| 8192 | SUCCESS | 9059.1 | 9232.0 | 0.988 | 0.000 | 33.69 | 33.69 | 29.68 | 2059.6 | 2185.5 |
| 16384 | SUCCESS | 9393.3 | 9634.0 | 2.605 | 0.000 | 41.43 | 41.43 | 24.14 | 2149.8 | 4256.0 |
| 32768 | SUCCESS | 10777.7 | 11214.0 | 7.889 | 0.000 | 80.20 | 80.20 | 12.47 | 2341.3 | 8399.2 |

![CacheGen Hardware Sweep](../figures/wp3/cachegen/hardware_sweep.png)

### 2.2 KL Divergence & Logit Fidelity

#### PG-19 Hardware Sweep

| Context | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 512 | 10.6693 | 15.3703 | 20.31 |
| 1024 | 11.5821 | 15.4247 | 17.19 |
| 2048 | 12.8368 | 15.4249 | 3.12 |
| 4096 | 13.2767 | 15.2318 | 1.56 |
| 8192 | 9.6940 | 15.4249 | 25.00 |
| 16384 | 11.4984 | 15.4249 | 18.75 |
| 32768 | 10.4492 | 15.4249 | 25.00 |

#### LongMemEval Conversational Sweep

| Context Tier | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 32768 | 8.2132 | 15.4424 | 43.38 |

![CacheGen KL Fidelity](../figures/wp3/cachegen/kl_fidelity.png)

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
| 32768 | **64.0%** | **96/150** | 10 | 44 | 7 | 146/150 | 1.00 | 6.40 |

#### 5-Capability Semantic Accuracy Breakdown (30 Official Questions / Capability)

| Capability | Samples | Technique Acc | Baseline Acc | Δ vs. Baseline |
|---|---:|---:|---:|---:|
| `fact_recall` | 30 | 90.0% | 90.0% | +0.0% |
| `cross_session_reasoning` | 30 | 36.7% | 43.3% | -6.7% |
| `information_update` | 30 | 76.7% | 66.7% | +10.0% |
| `relative_timeframe` | 30 | 20.0% | 30.0% | -10.0% |
| `unanswerable_refusal` | 30 | 96.7% | 100.0% | -3.3% |

![CacheGen LongMemEval Diagnostics](../figures/wp3/cachegen/longmem_diagnostics.png)

---

## 3. Diagnostic Analysis & Metric-Backed Pros/Cons

### Why It Is Better or Worse Than Baseline

Tested with anchor_group_size=10, shallow_bits=8, mid_bits=4, and deep_bits=4. Layer-tiered 8/4/4-bit anchor-delta quantization preserves exact-match NIAH recall while keeping memory bounded, though delta packing adds moderate host/device overhead.

On the 2D NIAH diagnostic sweep, exact-match retrieval across depths 0.0–0.9 is **2048: 100%, 4096: 100%**.

On LongMemEval (150 quantile-sampled official questions at native length up to 32K, chat-templated, `max_tokens=128`, semantically graded), CacheGen achieves **96/150 (64.0%)** vs. baseline **99/150 (66.0%)**, with **10** quality regressions and mean KV retention ratio **1.00**.

### Pros

- Reduces peak allocated VRAM at 32K by **18.5%** (10778 MB vs. 13225 MB baseline).
- Achieves **100% NIAH exact-match retrieval** across all depths (0.0–0.9) at both 2,048 and 4,096 context lengths.
- Preserves strong LongMemEval semantic accuracy (**96/150 = 64.0%** vs. 99/150 = 66.0% baseline; **10** quality regressions).

### Cons

- Decode latency at 32K is **2.75x slower** than baseline (**80.2 ms/tok** vs. 29.2 ms/tok).
- Elevated PG-19 logit divergence (mean KL = **11.43**, Top-1 = **15.8%**).
