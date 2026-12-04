# kv_bench — Project Context & Architecture Map

> Concise code-level reference for agents and contributors. For behavioral rules and verification gates, see [`AGENTS.md`](../AGENTS.md). For formal metric formulas, see [`docs/METRICS_AND_AXES.md`](METRICS_AND_AXES.md).

---

## 1. End-to-End Execution Data Flow

```text
CLI / benchmark.sbatch (suite from src/config/suites.json)
  ──▶ main.py (isolated subprocess per context length to prevent CUDA memory carryover)
  ──▶ src/core/registry.py (auto-discovers @register("<name>") in src/techniques/)
  ──▶ src/core/harness.py (VRAM cap enforcement, timing, peak memory, error/OOM capture)
  ──▶ Engine:
        • pytorch (primary control): src/core/pytorch_runner.py (HF AutoModelForCausalLM + custom Cache + SDPA hooks)
        • vllm (serving engine):     vLLM LLM(**technique.engine_kwargs(...))
  ──▶ Workloads & Quality:
        • Hardware / Concurrency: src/core/workload.py (SyntheticFiller, ColdWarm, Concurrent)
        • Quality / Recall:       src/workloads/memory_adherence.py (LongMemEval), src/workloads/niah.py (NIAH), src/core/quality.py (PG-19 KL divergence)
        • Diagnostics:            src/core/diagnostic.py (effective bitwidth, compression telemetry)
  ──▶ Output: results/*.json (+ results/references/, results/manifests/)
        ──▶ scripts/generate_wp3_report.py ──▶ docs/wp3_profiles/*.md
```

---

## 2. Technique Plugin Contract (`src/core/technique.py`)

- Add a technique by dropping a module in `src/techniques/` decorated with `@register("<name>")` — auto-imported by `src/techniques/__init__.py`.
- **Zero-arg `__init__` convention:** Every `__init__` parameter MUST have a default so the registry can instantiate it with no args and CLI `--technique-args key=val` can override parameters cleanly.
- Key hooks on `Technique`:
  - `axes: Axis` — `STRUCTURAL` | `SPATIAL` | `TEMPORAL`
  - `setup()` — process-level setup per context length (never put side effects at module import time)
  - `pytorch_cache_factory()` — returns a `transformers.cache_utils.Cache` subclass (defaults to `DynamicCache`)
  - `on_sample_complete(cache)` — cleanup/telemetry hook called after each sample before cache teardown (prevents multi-sample OOM accumulation)
  - `engine_kwargs(context_length, max_tokens)` / `workload()` / `extra_metrics(...)`

---

## 3. Registered Techniques (`src/techniques/`)

- **Baselines / vLLM-oriented:** `baseline`, `lmcache`, `flexgen_style`
- **WP-3 PyTorch SDPA Implementations (`<name>.py` + `<name>_cache.py`):**
  - **Eviction / Structural:** `streamingllm`, `h2o`, `epicache`
  - **Quantization / Compression:** `qserve_kv4`, `headq`, `turboquant` (+ `turboquant_ops.py`), `cachegen`
  - **Offloading / Retrieval:** `flexgen_kv`, `infinigen`, `arkvale`, `shadowkv`

---

## 4. Pinned Models (`src/core/config.py`)

All checkpoints are pinned by Hugging Face commit SHA in `MODEL_REGISTRY`:
- **Primary dense model:** `qwen3-4b` (`Qwen/Qwen3-4B-Instruct-2507`, 36 layers, 8 KV heads, `head_dim=128`, 8.06 GB BF16)
- **Secondary / cross-family models:** `phi4-mini`, `ministral-3b`, `smollm3-3b`, `qwen3-1.7b`, `qwen3.5-4b`

---

## 5. Suites, Datasets & Key Scripts

- **Suite definitions:** [`src/config/suites.json`](../src/config/suites.json) + [`benchmark.sbatch`](../benchmark.sbatch) (accepts `<model> <suite_or_technique>`; orchestrates hardware sweeps, PG-19 KL verify, LongMemEval, and NIAH with configurable skip flags).
- **Datasets (`/data/`, gitignored):** Staged via `uv run scripts/download_datasets.py` (LongMemEval + PG-19). Tracked subset helper: [`src/data/longmemeval_subset.json`](../src/data/longmemeval_subset.json).
- **Post-run reporting & utilities (`scripts/`):**
  - `generate_wp3_report.py` — builds `docs/WP3_CANDIDATE_EXPLORATION_REPORT.md` and `docs/wp3_profiles/*.md`
  - `longmem_grades.py` — semantic grading helpers for LongMemEval outputs
  - `calculate_theoretical_limits.py` / `consolidate_concurrency_results.py` / `pin_revisions.py`

---

## 6. Test Suite (`tests/`)

Run via `uv run python -m unittest discover tests` (23 test modules covering registry, `PyTorchRunner`, suites config, datasets, diagnostics, LongMemEval, per-technique behavior, and `test_wp3_paper_fidelity.py`).
