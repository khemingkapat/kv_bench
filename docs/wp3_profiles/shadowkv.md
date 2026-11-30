# WP3-7: ShadowKV

**Primary Axis:** `SPATIAL` | **All Axes:** `SPATIAL, STRUCTURAL, TEMPORAL` | **Model:** `Qwen3-4B-Instruct-2507` (16.0 GiB Cap, PyTorch Native SDPA)

**Artifact Provenance (SHA-256):** `shadowkv_hardware_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`5e4d7b0b83aa…`) | `shadowkv_longmem_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`131da0dc5455…`) | `shadowkv_niah_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`dab2371cc8cd…`)

---

## 1. What It Does & How (Brief)

ShadowKV keeps low-rank SVD-compressed Key representations and sparse outlier channels on the GPU for fast chunk-level relevance scoring, while offloading full-precision Values to CPU RAM and fetching only the top-k relevant chunks on demand during decode.

- **Evaluated Configuration:** `svd_rank=160`, `chunk_size=8`, `topk_chunks=256`, `outlier_ratio=0.003`

---

## 2. Empirical Results

### 2.1 Hardware Metric Sweep (512 → 32,768)

| Context | Status | Peak Alloc (MB) | Peak Reserved (MB) | Warm TTFT (s) | Cold TTFT (s) | TPOT Mean (ms) | TPOT P95 (ms) | Throughput (tok/s) | Host RSS Δ (MB) | Memcpy (B/tok) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | SUCCESS | 7911.7 | 7998.0 | 0.042 | 0.000 | 18.67 | 18.67 | 53.55 | 1222.5 | 662593.9 |
| 1024 | SUCCESS | 8182.3 | 8328.0 | 0.075 | 0.000 | 88.71 | 88.71 | 11.27 | 2124.0 | 72934558.8 |
| 2048 | SUCCESS | 8566.9 | 8866.0 | 0.171 | 0.000 | 103.08 | 103.08 | 9.70 | 2254.6 | 154169563.9 |
| 4096 | SUCCESS | 8854.9 | 9462.0 | 0.379 | 0.000 | 111.77 | 111.77 | 8.95 | 2409.5 | 163918683.6 |
| 8192 | SUCCESS | 9431.0 | 10026.0 | 0.913 | 0.000 | 117.61 | 117.61 | 8.50 | 3015.5 | 168638587.6 |
| 16384 | SUCCESS | 10616.8 | 11346.0 | 2.452 | 0.000 | 130.69 | 130.69 | 7.65 | 4234.2 | 178078395.6 |
| 32768 | SUCCESS | 13224.9 | 14218.0 | 7.317 | 0.000 | 145.24 | 145.24 | 6.89 | 6645.5 | 197004474.0 |

![ShadowKV Hardware Sweep](../figures/wp3/shadowkv/hardware_sweep.png)

### 2.2 KL Divergence & Logit Fidelity

#### PG-19 Hardware Sweep

| Context | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 512 | 0.0000 | 0.0000 | 100.00 |
| 1024 | 5.6335 | 15.4243 | 56.25 |
| 2048 | 4.7523 | 15.4227 | 65.62 |
| 4096 | 12.3567 | 15.2318 | 9.38 |
| 8192 | 9.7970 | 15.4249 | 23.44 |
| 16384 | 11.6143 | 15.4249 | 18.75 |
| 32768 | 12.8995 | 15.4249 | 7.81 |

#### LongMemEval Conversational Sweep

| Context Tier | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 32768 | 5.8674 | 15.4249 | 59.24 |

![ShadowKV KL Fidelity](../figures/wp3/shadowkv/kl_fidelity.png)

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
| 32768 | **66.7%** | **100/150** | 3 | 47 | 4 | 143/150 | 1.00 | 16.00 |

#### 5-Capability Semantic Accuracy Breakdown (30 Official Questions / Capability)

| Capability | Samples | Technique Acc | Baseline Acc | Δ vs. Baseline |
|---|---:|---:|---:|---:|
| `fact_recall` | 30 | 93.3% | 90.0% | +3.3% |
| `cross_session_reasoning` | 30 | 43.3% | 43.3% | +0.0% |
| `information_update` | 30 | 63.3% | 66.7% | -3.3% |
| `relative_timeframe` | 30 | 33.3% | 30.0% | +3.3% |
| `unanswerable_refusal` | 30 | 100.0% | 100.0% | +0.0% |

![ShadowKV LongMemEval Diagnostics](../figures/wp3/shadowkv/longmem_diagnostics.png)

---

## 3. Diagnostic Analysis & Metric-Backed Pros/Cons

### Why It Is Better or Worse Than Baseline

Tested with svd_rank=160, chunk_size=8, topk_chunks=256, and outlier_ratio=0.003. This design aims to combine full-sequence recall (via CPU Value backing) with low GPU VRAM footprint and selective temporal chunk retrieval.

On the 2D NIAH diagnostic sweep, exact-match retrieval across depths 0.0–0.9 is **2048: 100%, 4096: 100%**.

On LongMemEval (150 quantile-sampled official questions at native length up to 32K, chat-templated, `max_tokens=128`, semantically graded), ShadowKV achieves **100/150 (66.7%)** vs. baseline **99/150 (66.0%)**, with **3** quality regressions and mean KV retention ratio **1.00**.

### Pros

- Achieves **100% NIAH exact-match retrieval** across all depths (0.0–0.9) at both 2,048 and 4,096 context lengths.
- Preserves strong LongMemEval semantic accuracy (**100/150 = 66.7%** vs. 99/150 = 66.0% baseline; **3** quality regressions).

### Cons

- Decode latency at 32K is **4.98x slower** than baseline (**145.2 ms/tok** vs. 29.2 ms/tok).
- High host-device transfer volume at 32K (**197004474 B/tok**, Host RSS Δ = **6645 MB**).
- Elevated PG-19 logit divergence (mean KL = **8.15**, Top-1 = **40.2%**).
