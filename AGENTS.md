# Guidelines for Agents: kv_bench

> **Repository Role:** Execution Plane (Benchmark Engine & Slurm Tooling)
> **Agent Persona:** Systems Benchmarking & Runtime Engineer
> **Master Project Board:** [GitHub Project #9: KV-Cache Co-Optimization](https://github.com/users/khemingkapat/projects/9)
> **Parent Coordination Hub:** [`khemingkapat/kv_co-op_hub`](https://github.com/khemingkapat/kv_co-op_hub)
> **Codebase Architecture:** Before editing `src/`, `tests/`, or `benchmark.sbatch`, read [`docs/PROJECT_CONTEXT.md`](docs/PROJECT_CONTEXT.md).

---

## 1. Python Package Management (STRICT)

- **Run commands:** Always use `uv run <command>` (never `source .venv/bin/activate`).
- **Dependencies:** Use `uv add <package>` (never `pip install`) and keep `uv.lock` synchronized whenever `pyproject.toml` changes.

---

## 2. Git & PR Conventions (STRICT)

- **Never push directly to `main`.** Always create and work on a feature branch:
  ```bash
  git checkout -b feat/wp<X>-<Y>-<short-description>
  # Examples: feat/wp1-2-slurm-verification, fix/wp3-epicache, chore/update-docs
  ```
- **PR format:**
  ```bash
  gh pr create \
    --title "feat(<scope>): <summary of changes> [WP<X>-<Y>]" \
    --body "<Description of changes and verification results>

  Closes #<CHILD_ISSUE_NUMBER>" \
    --base main
  ```
- **Local-only `.agents/` tooling:** `.agents/rules/*` and `.agents/scripts/*` are gitignored (machine-local) and can be edited directly without creating a feature branch.

---

## 3. Mandatory 3-Stage Verification Pipeline

Before opening any Pull Request or submitting batch jobs to the cluster, run these stages in order:

### Stage 1: Dry-Run Verification (No GPU Needed)
Verify technique registration, argument parsing, context scaling arrays, and model resolution without allocating VRAM:
```bash
uv run main.py --technique baseline --model qwen3-4b --dry-run
```

### Stage 2: Automated Unit Testing
- `/data/` is gitignored. In any fresh worktree missing `/data/`, seed real datasets first via `uv run scripts/download_datasets.py` (never fabricate mock datasets to make tests pass).
- Guard against local RAM/VRAM OOM on 8 GB RTX 4060 machines during heavy test suites.
```bash
uv run python -m unittest discover tests
```

### Stage 3: Slurm Batch Verification (HPC Cluster)
When running on the Slurm cluster:
1. Stage tracked project files (`src/`, `tests/`, `main.py`, `benchmark.sbatch`, `pyproject.toml`, `uv.lock`) to your cluster workspace.
2. Submit `benchmark.sbatch` via `sbatch` on `partition=gpu4090` and verify exit code `0`.
3. Retrieve the resulting `results/*.json` metrics and `logs/slurm-*.log` output.

*(Overridden on personal workstations by local `.agents/rules/slurm-cluster.md`.)*

---

## 4. Research & Architectural Boundaries (STRICT)

- **Hardware VRAM Caps:** Always enforce consumer hardware ceilings:
  - `--max-vram-gb 16.0` on RTX 4090 cluster nodes (`partition=gpu4090`).
  - `--max-vram-gb 8.0` on local RTX 4060 machines.
- **Unmodified Base Weights:** Strictly evaluate FP16/BF16 base weights. Base weights must never be quantized with AWQ/GPTQ/GGUF—the research focus is exclusively on the KV cache.
- **Paper-Fidelity on PyTorch SDPA:** Reproduce papers faithfully (cross-check against `kv_co-op_hub/docs/literature_survey/techniques/*.md`) on the PyTorch SDPA harness rather than approximating or switching to vLLM; delete unused hardcoded fallback metrics rather than letting measurements diverge.
- **Model Registry:** Always resolve models through [`src/core/config.py`](src/core/config.py) using pinned Hugging Face commit SHAs and registered aliases (`qwen3-4b`, `phi4-mini`, `qwen3.5-4b`, `qwen3-1.7b`, etc.).
- **Artifact Tracking & Honest Reporting:** Track code and regenerated `docs/wp3_profiles/` reports (keep raw `results/*` and `/data/` untracked per [`.gitignore`](.gitignore)). In plots and reports, omit or explicitly annotate OOM/missing context points (e.g., 32K) rather than plotting `0`.
