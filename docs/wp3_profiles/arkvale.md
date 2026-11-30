# WP3-10: ArkVale

**Primary Axis:** `STRUCTURAL` | **All Axes:** `STRUCTURAL, SPATIAL` | **Model:** `Qwen3-4B-Instruct-2507` (16.0 GiB Cap, PyTorch Native SDPA)

**Artifact Provenance (SHA-256):** `arkvale_hardware_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`6256ae97df69…`) | `arkvale_longmem_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`b1b593ea7f30…`) | `arkvale_niah_pytorch_16gb.json`: `UPDATED (post-manifest re-run)` (`a34797857ac9…`)

---

## 1. What It Does & How (Brief)

ArkVale organizes the KV cache into fixed-size pages offloaded to CPU RAM and maintains Axis-Aligned Bounding Box (AABB) geometric digests on the GPU to recall and page-in only the relevant KV pages per query.

- **Evaluated Configuration:** `page_size=16`, `active_pages_budget=128`, `exempt_early_layers=2`, `block_size=16`

---

## 2. Empirical Results

### 2.1 Hardware Metric Sweep (512 → 32,768)

| Context | Status | Peak Alloc (MB) | Peak Reserved (MB) | Warm TTFT (s) | Cold TTFT (s) | TPOT Mean (ms) | TPOT P95 (ms) | Throughput (tok/s) | Host RSS Δ (MB) | Memcpy (B/tok) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | SUCCESS | 7923.7 | 8002.0 | 0.043 | 0.000 | 21.60 | 21.60 | 46.29 | 1489.7 | 1821505.9 |
| 1024 | SUCCESS | 8157.6 | 8200.0 | 0.077 | 0.000 | 22.01 | 22.01 | 45.43 | 1762.7 | 2935745.9 |
| 2048 | SUCCESS | 8583.9 | 8736.0 | 0.177 | 0.000 | 225.50 | 225.50 | 4.43 | 3040.2 | 12614405.9 |
| 4096 | SUCCESS | 8897.2 | 9054.0 | 0.422 | 0.000 | 384.11 | 384.11 | 2.60 | 6953.9 | 63806853.9 |
| 8192 | SUCCESS | 9507.2 | 9834.0 | 1.099 | 0.000 | 448.38 | 448.38 | 2.23 | 10294.9 | 90648325.9 |
| 16384 | SUCCESS | 10761.0 | 11654.0 | 3.269 | 0.000 | 524.22 | 524.22 | 1.91 | 15742.4 | 124588677.9 |
| 32768 | FAILED | — | — | — | — | — | — | — | — | — |

![ArkVale Hardware Sweep](../figures/wp3/arkvale/hardware_sweep.png)

> **Missing Data Note:** Context(s) `32768` (Subprocess terminated with exit code -9) did not complete (host OOM / process terminated) and are shown as missing (`—`) rather than plotted as `0`.

### 2.2 KL Divergence & Logit Fidelity

#### PG-19 Hardware Sweep

| Context | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 512 | 0.0000 | 0.0000 | 100.00 |
| 1024 | 0.0000 | 0.0000 | 100.00 |
| 2048 | 0.0454 | 0.8869 | 100.00 |
| 4096 | 1.0232 | 14.6623 | 92.19 |
| 8192 | 0.0792 | 1.1665 | 100.00 |
| 16384 | 4.5738 | 15.3181 | 65.62 |

#### LongMemEval Conversational Sweep

| Context Tier | KL Div Mean | KL Div P99 | Top-1 Agreement (%) |
|---:|---:|---:|---:|
| 32768 | 6.6275 | 15.4249 | 35.49 |

![ArkVale KL Fidelity](../figures/wp3/arkvale/kl_fidelity.png)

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
| 32768 | **45.3%** | **68/150** | 34 | 48 | 3 | 101/150 | 0.46 | 7.44 |

#### 5-Capability Semantic Accuracy Breakdown (30 Official Questions / Capability)

| Capability | Samples | Technique Acc | Baseline Acc | Δ vs. Baseline |
|---|---:|---:|---:|---:|
| `fact_recall` | 30 | 83.3% | 90.0% | -6.7% |
| `cross_session_reasoning` | 30 | 23.3% | 43.3% | -20.0% |
| `information_update` | 30 | 36.7% | 66.7% | -30.0% |
| `relative_timeframe` | 30 | 10.0% | 30.0% | -20.0% |
| `unanswerable_refusal` | 30 | 73.3% | 100.0% | -26.7% |

![ArkVale LongMemEval Diagnostics](../figures/wp3/arkvale/longmem_diagnostics.png)

---

## 3. Diagnostic Analysis & Metric-Backed Pros/Cons

### Why It Is Better or Worse Than Baseline

Tested with page_size=16, active_pages_budget=128, and exempt_early_layers=2. While GPU-resident pages stay bounded, full CPU pinned page buffers raise host RSS at 16K and exhaust host memory at 32K under 32 GiB cluster limits.

On the 2D NIAH diagnostic sweep, exact-match retrieval across depths 0.0–0.9 is **2048: 100%, 4096: 100%**.

On LongMemEval (150 quantile-sampled official questions at native length up to 32K, chat-templated, `max_tokens=128`, semantically graded), ArkVale achieves **68/150 (45.3%)** vs. baseline **99/150 (66.0%)**, with **34** quality regressions and mean KV retention ratio **0.46**.

### Pros

- Low PG-19 logit drift (mean KL = **0.95**, Top-1 = **93.0%**).
- Achieves **100% NIAH exact-match retrieval** across all depths (0.0–0.9) at both 2,048 and 4,096 context lengths.

### Cons

- Hardware sweep failed at context(s) **32768** (**Subprocess terminated with exit code -9**).
- Degrades LongMemEval semantic accuracy to **68/150 (45.3%)** vs. 99/150 (66.0%) baseline (**34** quality regressions).
