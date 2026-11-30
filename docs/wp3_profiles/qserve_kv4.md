# WP3-5: QServe KV4

**Primary Axis:** `STRUCTURAL` | **All Axes:** `STRUCTURAL` | **Model:** `Qwen3-4B-Instruct-2507` (16.0 GiB Cap, PyTorch Native SDPA)

**Artifact Provenance (SHA-256):** `qserve_kv4_hardware_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`8c2dc91264fe…`) | `qserve_kv4_longmem_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`5169d51e4eb7…`) | `qserve_kv4_niah_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`d0945b0ea5ab…`)

---

## 1. What It Does & How (Brief)

QServe KV4 performs group-wise 4-bit symmetric/asymmetric KV-cache quantization paired with SmoothAttention, which migrates channel-wise outlier magnitudes from Keys into the Query projection scaling before quantizing.

- **Evaluated Configuration:** `kv_cache_bits=4`, `group_size=32`, `smooth_attention_alpha=0.5`, `block_size=16`

---

## 2. Empirical Results

### 2.1 Hardware Metric Sweep (512 → 32,768)

| Context | Status | Peak Alloc (MB) | Peak Reserved (MB) | Warm TTFT (s) | Cold TTFT (s) | TPOT Mean (ms) | TPOT P95 (ms) | Throughput (tok/s) | Host RSS Δ (MB) | Memcpy (B/tok) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | SUCCESS | 7879.8 | 7896.0 | 0.057 | 0.000 | 30.92 | 30.92 | 32.34 | 1474.9 | 193.9 |
| 1024 | SUCCESS | 8077.7 | 8096.0 | 0.085 | 0.000 | 31.16 | 31.16 | 32.09 | 1475.7 | 321.9 |
| 2048 | SUCCESS | 8369.0 | 8398.0 | 0.176 | 0.000 | 31.14 | 31.14 | 32.11 | 1493.4 | 577.9 |
| 4096 | SUCCESS | 8459.0 | 8698.0 | 0.382 | 0.000 | 31.22 | 31.22 | 32.03 | 1510.0 | 1089.9 |
| 8192 | SUCCESS | 8770.7 | 9076.0 | 0.903 | 0.000 | 30.77 | 30.77 | 32.50 | 1756.0 | 2113.9 |
| 16384 | SUCCESS | 9096.9 | 9356.0 | 2.451 | 0.000 | 32.20 | 32.20 | 31.05 | 1836.9 | 4161.9 |
| 32768 | SUCCESS | 10185.0 | 10756.0 | 7.540 | 0.000 | 67.32 | 67.32 | 14.86 | 2028.7 | 8257.9 |

![QServe KV4 Hardware Sweep](../figures/wp3/qserve_kv4/hardware_sweep.png)

### 2.2 KL Divergence & Logit Fidelity

#### PG-19 Hardware Sweep

| Context | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 512 | 13.1576 | 15.4201 | 6.25 |
| 1024 | 11.6994 | 15.4249 | 6.25 |
| 2048 | 11.2695 | 15.4249 | 14.06 |
| 4096 | 13.6888 | 15.2393 | 1.56 |
| 8192 | 11.9544 | 15.4249 | 9.38 |
| 16384 | 12.7879 | 15.4249 | 7.81 |
| 32768 | 12.3450 | 15.4249 | 12.50 |

#### LongMemEval Conversational Sweep

| Context Tier | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 32768 | 10.6804 | 15.4249 | 27.05 |

![QServe KV4 KL Fidelity](../figures/wp3/qserve_kv4/kl_fidelity.png)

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
| 32768 | **60.0%** | **90/150** | 12 | 48 | 3 | 143/150 | 1.00 | 4.50 |

#### 5-Capability Semantic Accuracy Breakdown (30 Official Questions / Capability)

| Capability | Samples | Technique Acc | Baseline Acc | Δ vs. Baseline |
|---|---:|---:|---:|---:|
| `fact_recall` | 30 | 86.7% | 90.0% | -3.3% |
| `cross_session_reasoning` | 30 | 23.3% | 43.3% | -20.0% |
| `information_update` | 30 | 66.7% | 66.7% | +0.0% |
| `relative_timeframe` | 30 | 26.7% | 30.0% | -3.3% |
| `unanswerable_refusal` | 30 | 96.7% | 100.0% | -3.3% |

![QServe KV4 LongMemEval Diagnostics](../figures/wp3/qserve_kv4/longmem_diagnostics.png)

---

## 3. Diagnostic Analysis & Metric-Backed Pros/Cons

### Why It Is Better or Worse Than Baseline

Tested with 4-bit Keys and Values, group_size=32, and smooth_attention_alpha=0.5. By retaining all tokens in 4-bit precision without positional or attention-based eviction, it preserves exact token coverage while cutting KV-cache storage by ~4x.

On the 2D NIAH diagnostic sweep, exact-match retrieval across depths 0.0–0.9 is **2048: 100%, 4096: 100%**.

On LongMemEval (150 quantile-sampled official questions at native length up to 32K, chat-templated, `max_tokens=128`, semantically graded), QServe KV4 achieves **90/150 (60.0%)** vs. baseline **99/150 (66.0%)**, with **12** quality regressions and mean KV retention ratio **1.00**.

### Pros

- Reduces peak allocated VRAM at 32K by **23.0%** (10185 MB vs. 13225 MB baseline).
- Achieves **100% NIAH exact-match retrieval** across all depths (0.0–0.9) at both 2,048 and 4,096 context lengths.
- Preserves strong LongMemEval semantic accuracy (**90/150 = 60.0%** vs. 99/150 = 66.0% baseline; **12** quality regressions).

### Cons

- Decode latency at 32K is **2.31x slower** than baseline (**67.3 ms/tok** vs. 29.2 ms/tok).
- Elevated PG-19 logit divergence (mean KL = **12.41**, Top-1 = **8.3%**).
