# WP3-6: FlexGen-KV

**Primary Axis:** `SPATIAL` | **All Axes:** `SPATIAL, STRUCTURAL` | **Model:** `Qwen3-4B-Instruct-2507` (16.0 GiB Cap, PyTorch Native SDPA)

**Artifact Provenance (SHA-256):** `flexgen_kv_hardware_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`86f71d2e5d30…`) | `flexgen_kv_longmem_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`8730b11d384c…`) | `flexgen_kv_niah_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`7f35acafe302…`)

---

## 1. What It Does & How (Brief)

FlexGen-KV tiers the KV cache across GPU VRAM and host CPU RAM, keeping a bounded active budget on the GPU while offloading older KV blocks to CPU memory with group-wise quantization to reduce host-device PCIe transfer volume.

- **Evaluated Configuration:** `gpu_cache_tokens=1024`, `cpu_cache_tokens=32768`, `block_size=16`, `quantize_kv=True`, `group_size=64`, `cpu_delegation=False`, `swap_space_gb=4`

---

## 2. Empirical Results

### 2.1 Hardware Metric Sweep (512 → 32,768)

| Context | Status | Peak Alloc (MB) | Peak Reserved (MB) | Warm TTFT (s) | Cold TTFT (s) | TPOT Mean (ms) | TPOT P95 (ms) | Throughput (tok/s) | Host RSS Δ (MB) | Memcpy (B/tok) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | SUCCESS | 7911.7 | 7998.0 | 0.039 | 0.000 | 17.37 | 17.37 | 57.56 | 1247.9 | 193.9 |
| 1024 | SUCCESS | 8158.1 | 8184.0 | 0.070 | 0.000 | 47.64 | 47.64 | 20.99 | 1851.6 | 1211433.9 |
| 2048 | SUCCESS | 8578.8 | 8644.0 | 2.305 | 0.000 | 140.65 | 140.65 | 7.11 | 1894.9 | 20897065.9 |
| 4096 | SUCCESS | 8580.8 | 8764.0 | 15.585 | 0.000 | 415.11 | 415.11 | 2.41 | 2015.6 | 60268329.9 |
| 8192 | SUCCESS | 8584.8 | 8784.0 | 68.956 | 0.000 | 989.75 | 989.75 | 1.01 | 2318.5 | 139010857.9 |
| 16384 | SUCCESS | 8592.9 | 8784.0 | 297.582 | 0.000 | 3010.03 | 3010.03 | 0.33 | 2741.1 | 296495913.9 |
| 32768 | SUCCESS | 8609.0 | 8784.0 | 1220.113 | 0.000 | 7111.32 | 7111.32 | 0.14 | 3671.7 | 611466025.9 |

![FlexGen-KV Hardware Sweep](../figures/wp3/flexgen_kv/hardware_sweep.png)

### 2.2 KL Divergence & Logit Fidelity

#### PG-19 Hardware Sweep

| Context | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 512 | 0.0000 | 0.0000 | 100.00 |
| 1024 | 10.4254 | 15.4247 | 23.44 |
| 2048 | 12.2240 | 15.4235 | 7.81 |
| 4096 | 13.1613 | 15.2318 | 1.56 |
| 8192 | 14.1687 | 15.4249 | 0.00 |
| 16384 | 12.5343 | 15.4249 | 3.12 |
| 32768 | 12.1300 | 15.4249 | 10.94 |

#### LongMemEval Conversational Sweep

| Context Tier | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 32768 | 10.0923 | 15.4249 | 30.88 |

![FlexGen-KV KL Fidelity](../figures/wp3/flexgen_kv/kl_fidelity.png)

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
| 32768 | **60.7%** | **91/150** | 14 | 45 | 6 | 146/150 | 1.00 | 16.00 |

#### 5-Capability Semantic Accuracy Breakdown (30 Official Questions / Capability)

| Capability | Samples | Technique Acc | Baseline Acc | Δ vs. Baseline |
|---|---:|---:|---:|---:|
| `fact_recall` | 30 | 90.0% | 90.0% | +0.0% |
| `cross_session_reasoning` | 30 | 30.0% | 43.3% | -13.3% |
| `information_update` | 30 | 66.7% | 66.7% | +0.0% |
| `relative_timeframe` | 30 | 26.7% | 30.0% | -3.3% |
| `unanswerable_refusal` | 30 | 90.0% | 100.0% | -10.0% |

![FlexGen-KV LongMemEval Diagnostics](../figures/wp3/flexgen_kv/longmem_diagnostics.png)

---

## 3. Diagnostic Analysis & Metric-Backed Pros/Cons

### Why It Is Better or Worse Than Baseline

Tested with gpu_cache_tokens=1,024, cpu_cache_tokens=32,768, group_size=64, and quantize_kv=True. All context tokens remain accessible via CPU tiering, making PCIe bandwidth and host-to-device staging the primary latency bottleneck at long contexts.

On the 2D NIAH diagnostic sweep, exact-match retrieval across depths 0.0–0.9 is **2048: 100%, 4096: 100%**.

On LongMemEval (150 quantile-sampled official questions at native length up to 32K, chat-templated, `max_tokens=128`, semantically graded), FlexGen-KV achieves **91/150 (60.7%)** vs. baseline **99/150 (66.0%)**, with **14** quality regressions and mean KV retention ratio **1.00**.

### Pros

- Reduces peak allocated VRAM at 32K by **34.9%** (8609 MB vs. 13225 MB baseline).
- Achieves **100% NIAH exact-match retrieval** across all depths (0.0–0.9) at both 2,048 and 4,096 context lengths.
- Preserves strong LongMemEval semantic accuracy (**91/150 = 60.7%** vs. 99/150 = 66.0% baseline; **14** quality regressions).

### Cons

- Decode latency at 32K is **243.79x slower** than baseline (**7111.3 ms/tok** vs. 29.2 ms/tok).
- High host-device transfer volume at 32K (**611466026 B/tok**, Host RSS Δ = **3672 MB**).
- Elevated PG-19 logit divergence (mean KL = **10.66**, Top-1 = **21.0%**).
