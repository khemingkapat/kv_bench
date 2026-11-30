# WP3-3: TurboQuant

**Primary Axis:** `STRUCTURAL` | **All Axes:** `STRUCTURAL` | **Model:** `Qwen3-4B-Instruct-2507` (16.0 GiB Cap, PyTorch Native SDPA)

**Artifact Provenance (SHA-256):** `turboquant_hardware_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`19bb72a4d580…`) | `turboquant_longmem_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`a430df93c6f6…`) | `turboquant_niah_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`f7a00eef53a3…`)

---

## 1. What It Does & How (Brief)

TurboQuant applies asymmetric low-bit quantization to Keys and Values, using a Walsh-Hadamard rotation to smooth outlier channels before quantization and a Quantized Johnson-Lindenstrauss (QJL) sketch on Values to preserve inner-product fidelity.

- **Evaluated Configuration:** `k_bits=4`, `v_bits=3`, `qjl_v=True`, `qjl_k=False`, `block_size=16`, `compression_ratio=3.657`, `theoretical_bytes_per_token_head=140`

---

## 2. Empirical Results

### 2.1 Hardware Metric Sweep (512 → 32,768)

| Context | Status | Peak Alloc (MB) | Peak Reserved (MB) | Warm TTFT (s) | Cold TTFT (s) | TPOT Mean (ms) | TPOT P95 (ms) | Throughput (tok/s) | Host RSS Δ (MB) | Memcpy (B/tok) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | SUCCESS | 7885.8 | 7910.0 | 0.105 | 0.000 | 61.35 | 61.35 | 16.30 | 2117.8 | 4914.4 |
| 1024 | SUCCESS | 8088.0 | 8104.0 | 0.136 | 0.000 | 61.12 | 61.12 | 16.36 | 2123.4 | 5042.4 |
| 2048 | SUCCESS | 8358.1 | 8388.0 | 0.269 | 0.000 | 60.96 | 60.96 | 16.40 | 2146.2 | 5307.4 |
| 4096 | SUCCESS | 8436.9 | 8690.0 | 0.554 | 0.000 | 61.27 | 61.27 | 16.32 | 2190.6 | 5837.4 |
| 8192 | SUCCESS | 8842.3 | 9010.0 | 1.258 | 0.000 | 61.41 | 61.41 | 16.28 | 2262.3 | 6897.4 |
| 16384 | SUCCESS | 9153.1 | 9290.0 | 3.382 | 0.000 | 118.18 | 118.18 | 8.46 | 2429.2 | 9017.4 |
| 32768 | SUCCESS | 10247.2 | 10628.0 | 10.664 | 0.000 | 228.57 | 228.57 | 4.37 | 2744.0 | 13257.4 |

![TurboQuant Hardware Sweep](../figures/wp3/turboquant/hardware_sweep.png)

### 2.2 KL Divergence & Logit Fidelity

#### PG-19 Hardware Sweep

| Context | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 512 | 12.3267 | 15.4200 | 9.38 |
| 1024 | 13.7744 | 15.4249 | 0.00 |
| 2048 | 11.5273 | 15.4249 | 18.75 |
| 4096 | 12.8339 | 15.1875 | 3.12 |
| 8192 | 9.2001 | 15.4249 | 31.25 |
| 16384 | 9.9759 | 15.4249 | 26.56 |
| 32768 | 13.2783 | 15.4249 | 4.69 |

#### LongMemEval Conversational Sweep

| Context Tier | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 32768 | 11.2887 | 15.4900 | 22.89 |

![TurboQuant KL Fidelity](../figures/wp3/turboquant/kl_fidelity.png)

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
| 32768 | **54.0%** | **81/150** | 20 | 49 | 2 | 141/150 | 1.00 | 4.38 |

#### 5-Capability Semantic Accuracy Breakdown (30 Official Questions / Capability)

| Capability | Samples | Technique Acc | Baseline Acc | Δ vs. Baseline |
|---|---:|---:|---:|---:|
| `fact_recall` | 30 | 73.3% | 90.0% | -16.7% |
| `cross_session_reasoning` | 30 | 20.0% | 43.3% | -23.3% |
| `information_update` | 30 | 63.3% | 66.7% | -3.3% |
| `relative_timeframe` | 30 | 20.0% | 30.0% | -10.0% |
| `unanswerable_refusal` | 30 | 93.3% | 100.0% | -6.7% |

![TurboQuant LongMemEval Diagnostics](../figures/wp3/turboquant/longmem_diagnostics.png)

---

## 3. Diagnostic Analysis & Metric-Backed Pros/Cons

### Why It Is Better or Worse Than Baseline

Tested at 4-bit Keys and 3-bit Values (qjl_v=True, qjl_k=False, ~3.66x theoretical compression, 140 B/token-head). All tokens remain resident in the cache rather than being evicted, trading Python-level dequantization/rotation latency for full-context retention.

On the 2D NIAH diagnostic sweep, exact-match retrieval across depths 0.0–0.9 is **2048: 100%, 4096: 100%**.

On LongMemEval (150 quantile-sampled official questions at native length up to 32K, chat-templated, `max_tokens=128`, semantically graded), TurboQuant achieves **81/150 (54.0%)** vs. baseline **99/150 (66.0%)**, with **20** quality regressions and mean KV retention ratio **1.00**.

### Pros

- Reduces peak allocated VRAM at 32K by **22.5%** (10247 MB vs. 13225 MB baseline).
- Achieves **100% NIAH exact-match retrieval** across all depths (0.0–0.9) at both 2,048 and 4,096 context lengths.

### Cons

- Decode latency at 32K is **7.84x slower** than baseline (**228.6 ms/tok** vs. 29.2 ms/tok).
- High host-device transfer volume at 32K (**13257 B/tok**, Host RSS Δ = **2744 MB**).
- Elevated PG-19 logit divergence (mean KL = **11.85**, Top-1 = **13.4%**).
- Degrades LongMemEval semantic accuracy to **81/150 (54.0%)** vs. 99/150 (66.0%) baseline (**20** quality regressions).
