#!/bin/bash
#SBATCH --job-name=kv_bench
#SBATCH --output=slurm-%j.log
#SBATCH --partition=gpu4090
#SBATCH --nodelist=gpu06.slurm.cpe.kmutt.ac.th
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00

source /etc/profile
set -euo pipefail

echo "========================================="
echo "=== Host & Execution Environment      ==="
echo "========================================="
hostname
date
uname -a

echo "========================================="
echo "=== Load Cluster CUDA Module          ==="
echo "========================================="
module purge
module load cuda/12.2
module list

echo "========================================="
echo "=== GPU Information                   ==="
echo "========================================="
nvidia-smi

echo "========================================="
echo "=== Toolchain & uv Setup             ==="
echo "========================================="
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv --version
uv sync --frozen

# Default to primary pure dense model (qwen3-4b); accepts aliases (phi4-mini, qwen3.5-4b, etc.)
MODEL="${1:-qwen3-4b}"
SUITE="${2:-}"
TECHNIQUE="${TECHNIQUE:-turboquant}"
ENGINE="${ENGINE:-pytorch}"
RUN_FULL_SWEEP="${RUN_FULL_SWEEP:-1}"
SKIP_HARDWARE_SWEEPS="${SKIP_HARDWARE_SWEEPS:-0}"
SKIP_VERIFY="${SKIP_VERIFY:-0}"
SKIP_LONGMEM="${SKIP_LONGMEM:-0}"
SKIP_NIAH="${SKIP_NIAH:-0}"
CONTEXTS="512 1024 2048 4096 8192 16384 32768"
CONCURRENT_CONTEXTS="1024 2048 4096 8192"
CONCURRENT_USERS="1 4 8 12 16"
EVAL_CONTEXTS="32768"
NIAH_CONTEXTS="2048 4096"
FORCE_LONGMEM_REF="${FORCE_LONGMEM_REF:-1}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"

SUITE_TECH_LIST=()
if [[ -n "$SUITE" ]]; then
    eval "$(
        uv run --no-sync python - "$SUITE" <<'PY'
import json, shlex, sys
suite_name = sys.argv[1]
with open("src/config/suites.json", "r", encoding="utf-8") as f:
    suites = json.load(f)
if suite_name in suites:
    cfg = suites[suite_name]
    techs = cfg.get("techniques", [])
    print("TECHNIQUE=" + shlex.quote(suite_name))
    print("SUITE_TECH_LIST=(" + " ".join(shlex.quote(t) for t in techs) + ")")
    if "skip_hardware_sweeps" in cfg:
        print("SKIP_HARDWARE_SWEEPS=" + ("1" if cfg["skip_hardware_sweeps"] else "0"))
    if "skip_verify" in cfg or "run_verify" in cfg:
        skip_v = cfg.get("skip_verify", not cfg.get("run_verify", True))
        print("SKIP_VERIFY=" + ("1" if skip_v else "0"))
    if "skip_longmem" in cfg or "run_longmem" in cfg:
        skip_lm = cfg.get("skip_longmem", not cfg.get("run_longmem", True))
        print("SKIP_LONGMEM=" + ("1" if skip_lm else "0"))
    if "skip_niah" in cfg or "run_niah" in cfg:
        skip_ni = cfg.get("skip_niah", not cfg.get("run_niah", True))
        print("SKIP_NIAH=" + ("1" if skip_ni else "0"))
    if "skip_existing" in cfg:
        print("SKIP_EXISTING=" + ("1" if cfg["skip_existing"] else "0"))
    if "force_longmem_ref" in cfg:
        print("FORCE_LONGMEM_REF=" + ("1" if cfg["force_longmem_ref"] else "0"))
    if "contexts" in cfg:
        print("CONTEXTS=" + shlex.quote(" ".join(str(x) for x in cfg["contexts"])))
    if "eval_contexts" in cfg:
        print("EVAL_CONTEXTS=" + shlex.quote(" ".join(str(x) for x in cfg["eval_contexts"])))
    if "niah_contexts" in cfg:
        print("NIAH_CONTEXTS=" + shlex.quote(" ".join(str(x) for x in cfg["niah_contexts"])))
else:
    print("TECHNIQUE=" + shlex.quote(suite_name))
    print("SUITE_TECH_LIST=(" + shlex.quote(suite_name) + ")")
PY
    )"
fi

echo "Model Selected:     $MODEL"
echo "Suite Selected:     ${SUITE:-<default>}"
echo "Technique Selected: $TECHNIQUE"
echo "Engine Selected:    $ENGINE"

echo "========================================="
echo "=== Pre-Flight Runtime Smoke Test     ==="
echo "========================================="
PREFLIGHT_TECH="$TECHNIQUE"
if [[ ${#SUITE_TECH_LIST[@]} -gt 0 ]]; then
    PREFLIGHT_TECH="${SUITE_TECH_LIST[0]}"
elif [[ "$TECHNIQUE" == "all" ]]; then
    PREFLIGHT_TECH="baseline"
fi
echo ">> Running Compute Node Pre-Flight Check (${PREFLIGHT_TECH}, ${MODEL}, ${ENGINE})..."
uv run --no-sync main.py --technique "$PREFLIGHT_TECH" --model "$MODEL" --engine "$ENGINE" --dry-run

echo "========================================="
echo "=== KV-Bench Suite (Capped at 16GB)   ==="
echo "========================================="
# The physical GPU is an RTX 4090 (24GB VRAM).
# --max-vram-gb 16.0 enforces the consumer hardware ceiling (both in PyTorch's
# allocator and vLLM's KV allocation pool) so results strictly mirror 16GB VRAM.
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

check_longmem_dataset() {
    if [[ ! -f "data/longmemeval/longmemeval_benchmark.json" ]]; then
        echo "ERROR: Required benchmark dataset 'data/longmemeval/longmemeval_benchmark.json' is missing on compute node." >&2
        echo "Run './.agents/scripts/slurm_ctl.sh sync' from the local worktree to stage datasets." >&2
        exit 1
    fi
    uv run --no-sync python - <<'PY'
import sys
from scripts.download_datasets import EXPECTED_LONGMEMEVAL_SHA256, compute_sha256
actual = compute_sha256("data/longmemeval/longmemeval_benchmark.json")
if actual != EXPECTED_LONGMEMEVAL_SHA256:
    print(
        f"ERROR: Stale or corrupted LongMemEval dataset (got {actual}, expected {EXPECTED_LONGMEMEVAL_SHA256}). "
        "Re-run './.agents/scripts/slurm_ctl.sh sync' from local workspace.",
        file=sys.stderr,
    )
    sys.exit(1)
PY
}
# ==============================================================================
# PyTorch Scientific Control Pipeline (WP1-4-1 Diagnostic Testbed)
# ==============================================================================
if [[ "$ENGINE" == "pytorch" ]]; then
    # --------------------------------------------------------------------------
    # 1. Baseline PyTorch Reference Generation (if missing or technique is baseline)
    # --------------------------------------------------------------------------
    BASELINE_MACRO_REF="results/references/baseline_macro_pytorch_ref.json"
    BASELINE_LONGMEM_REF="results/references/baseline_${MODEL}_pytorch_ref.json"
    VERIFY_REF="results/references/verify_ref_pytorch.json"

    if [[ "$TECHNIQUE" == "baseline" || ! -f "$VERIFY_REF" ]]; then
        echo ">> [PyTorch Baseline] Step 1: Verification & Verify Reference Capture..."
        uv run --no-sync main.py \
            --technique baseline \
            --engine pytorch \
            --model "$MODEL" \
            --verify \
            --max-vram-gb 16.0 \
            --save-reference "$VERIFY_REF" \
            --output results/verify_baseline_pytorch_16gb.json
    fi

    if [[ "$RUN_FULL_SWEEP" == "1" ]]; then
        if [[ ! -f "$BASELINE_MACRO_REF" ]]; then
            echo ">> [PyTorch Baseline] Step 2: Context Scaling Sweep (512 - 32768) & Macro Reference Capture..."
            uv run --no-sync main.py \
                --technique baseline \
                --engine pytorch \
                --model "$MODEL" \
                --contexts $CONTEXTS \
                --max-vram-gb 16.0 \
                --save-reference "$BASELINE_MACRO_REF" \
                --output results/baseline_pytorch_16gb.json
        fi

        NEED_LONGMEM_REF=0
        if [[ "$TECHNIQUE" == "baseline" || ! -f "$BASELINE_LONGMEM_REF" || "$FORCE_LONGMEM_REF" == "1" ]]; then
            NEED_LONGMEM_REF=1
        else
            if ! uv run --no-sync python - "$BASELINE_LONGMEM_REF" "$EVAL_CONTEXTS" <<'PY'
import json, sys
ref_path, ctx_str = sys.argv[1], sys.argv[2]
with open(ref_path, "r", encoding="utf-8") as f:
    data = json.load(f)
ctxs = data.get("contexts", {})
for c in ctx_str.split():
    entry = ctxs.get(c)
    if not isinstance(entry, dict) or not entry.get("samples"):
        print(f"[INFO] Reference '{ref_path}' missing per-sample data for ctx={c}; regenerating baseline reference.")
        sys.exit(1)
PY
            then
                NEED_LONGMEM_REF=1
            fi
        fi

        if [[ "$NEED_LONGMEM_REF" == "1" ]]; then
            check_longmem_dataset
            echo ">> [PyTorch Baseline] Step 3: LongMemEval Adherence & Reference Capture (Single-Pass Native Length @ 32K)..."
            uv run --no-sync main.py \
                --technique baseline \
                --engine pytorch \
                --model "$MODEL" \
                --workload longmem \
                --contexts $EVAL_CONTEXTS \
                --max-tokens 128 \
                --samples-per-task 30 \
                --seed 42 \
                --max-vram-gb 16.0 \
                --save-reference "$BASELINE_LONGMEM_REF" \
                --output results/longmem_baseline_pytorch_16gb.json
        fi
    fi

    if [[ "$TECHNIQUE" == "baseline" ]]; then
        echo "=== PyTorch Baseline Benchmark Run Completed Successfully ==="
        exit 0
    fi

    # --------------------------------------------------------------------------
    # 2. Technique Evaluation under PyTorch (e.g. H2O and StreamingLLM)
    # --------------------------------------------------------------------------
    if [[ ${#SUITE_TECH_LIST[@]} -gt 0 ]]; then
        TECH_LIST=("${SUITE_TECH_LIST[@]}")
    elif [[ "$TECHNIQUE" == "all" ]]; then
        TECH_LIST=("qserve_kv4" "headq" "cachegen" "arkvale" "epicache" "h2o" "streamingllm" "infinigen" "flexgen_kv" "turboquant" "shadowkv")
    else
        TECH_LIST=("$TECHNIQUE")
    fi

    FAILED_TECHS=()
    for CURRENT_TECH in "${TECH_LIST[@]}"; do
        echo ">> [PyTorch Technique: $CURRENT_TECH] Starting pipeline..."
        if (
            set -e
            VERIFY_OUT="results/verify_${CURRENT_TECH}_pytorch_16gb.json"
            if [[ "$SKIP_VERIFY" == "1" ]]; then
                echo ">> [PyTorch Technique: $CURRENT_TECH] Step 0 skipped (SKIP_VERIFY=1)"
            elif [[ "$SKIP_EXISTING" == "1" && -f "$VERIFY_OUT" ]]; then
                echo ">> [PyTorch Technique: $CURRENT_TECH] Step 0 skipped (exists: $VERIFY_OUT)"
            else
                echo ">> [PyTorch Technique: $CURRENT_TECH] Step 0: Verification (128 ctx, 16 tokens)..."
                uv run --no-sync main.py \
                    --technique "$CURRENT_TECH" \
                    --engine pytorch \
                    --model "$MODEL" \
                    --verify \
                    --max-vram-gb 16.0 \
                    --eval-reference "$VERIFY_REF" \
                    --output "$VERIFY_OUT"
            fi

            if [[ "$RUN_FULL_SWEEP" == "1" ]]; then
                HW_OUT="results/${CURRENT_TECH}_hardware_pytorch_16gb.json"
                if [[ "$SKIP_HARDWARE_SWEEPS" != "1" ]]; then
                    if [[ "$SKIP_EXISTING" == "1" && -f "$HW_OUT" ]]; then
                        echo ">> [PyTorch Technique: $CURRENT_TECH] Step 1 skipped (exists: $HW_OUT)"
                    else
                        echo ">> [PyTorch Technique: $CURRENT_TECH] Step 1: Scaling Sweep (512 - 32768) evaluated against Macro Reference..."
                        uv run --no-sync main.py \
                            --technique "$CURRENT_TECH" \
                            --engine pytorch \
                            --model "$MODEL" \
                            --contexts $CONTEXTS \
                            --max-vram-gb 16.0 \
                            --profile \
                            --eval-reference "$BASELINE_MACRO_REF" \
                            --output "$HW_OUT"
                    fi
                fi

                LM_OUT="results/${CURRENT_TECH}_longmem_pytorch_16gb.json"
                if [[ "$SKIP_LONGMEM" == "1" ]]; then
                    echo ">> [PyTorch Technique: $CURRENT_TECH] Step 2 skipped (SKIP_LONGMEM=1)"
                elif [[ "$SKIP_EXISTING" == "1" && -f "$LM_OUT" ]]; then
                    echo ">> [PyTorch Technique: $CURRENT_TECH] Step 2 skipped (exists: $LM_OUT)"
                else
                    check_longmem_dataset
                    echo ">> [PyTorch Technique: $CURRENT_TECH] Step 2: Diagnostic LongMemEval Adherence & Causal Layer Retention (Single-Pass Native Length @ 32K)..."
                    uv run --no-sync main.py \
                        --technique "$CURRENT_TECH" \
                        --engine pytorch \
                        --model "$MODEL" \
                        --workload longmem \
                        --contexts $EVAL_CONTEXTS \
                        --max-tokens 128 \
                        --samples-per-task 30 \
                        --seed 42 \
                        --max-vram-gb 16.0 \
                        --eval-reference "$BASELINE_LONGMEM_REF" \
                        --output "$LM_OUT"
                fi

                NIAH_OUT="results/${CURRENT_TECH}_niah_pytorch_16gb.json"
                if [[ "$SKIP_NIAH" == "1" ]]; then
                    echo ">> [PyTorch Technique: $CURRENT_TECH] Step 3 skipped (SKIP_NIAH=1)"
                elif [[ "$SKIP_EXISTING" == "1" && -f "$NIAH_OUT" ]]; then
                    echo ">> [PyTorch Technique: $CURRENT_TECH] Step 3 skipped (exists: $NIAH_OUT)"
                else
                    echo ">> [PyTorch Technique: $CURRENT_TECH] Step 3: Opt-In Mechanistic 2D NIAH Sweep..."
                    uv run --no-sync main.py \
                        --technique "$CURRENT_TECH" \
                        --engine pytorch \
                        --model "$MODEL" \
                        --workload niah \
                        --contexts $NIAH_CONTEXTS \
                        --max-tokens 16 \
                        --max-vram-gb 16.0 \
                        --output "$NIAH_OUT"
                fi
            fi
        ); then
            echo "=== PyTorch Benchmark Pipeline for $CURRENT_TECH Completed Successfully ==="
        else
            echo "ERROR: PyTorch Benchmark Pipeline for $CURRENT_TECH FAILED; continuing suite..." >&2
            FAILED_TECHS+=("$CURRENT_TECH")
        fi
        rm -rf results/traces/*
    done
    if [[ ${#FAILED_TECHS[@]} -gt 0 ]]; then
        echo "ERROR: Suite finished with failed techniques: ${FAILED_TECHS[*]}" >&2
        exit 1
    fi
    exit 0
fi

if [[ "$TECHNIQUE" == "baseline" ]]; then
    echo ">> 0. Running Fast Verification & Reference Capture (128 ctx, 16 tokens, 16.0 GB VRAM cap)..."
    uv run --no-sync main.py \
        --technique baseline \
        --model "$MODEL" \
        --verify \
        --max-vram-gb 16.0 \
        --save-reference results/references/verify_ref.json \
        --output results/verify_16gb.json

    echo ">> 0a. Running Identity Quality Check (evaluating against reference, 128 ctx)..."
    uv run --no-sync main.py \
        --technique baseline \
        --model "$MODEL" \
        --verify \
        --max-vram-gb 16.0 \
        --eval-reference results/references/verify_ref.json \
        --output results/verify_identity_16gb.json

    echo ">> 0b. Running Balanced LongMemEval Sanity Check (1 sample per task, seed 42, 512 ctx)..."
    uv run --no-sync main.py \
        --technique baseline \
        --model "$MODEL" \
        --workload longmem \
        --dataset-path src/data/longmemeval_subset.json \
        --contexts 512 \
        --max-tokens 128 \
        --samples-per-task 1 \
        --seed 42 \
        --max-vram-gb 16.0 \
        --output results/sanity_longmem_16gb.json

    echo ">> 0c. Running Cross-Model Divergence Calibration (evaluating qwen3-1.7b against qwen3-4b reference)..."
    uv run --no-sync main.py \
        --technique baseline \
        --model qwen3-1.7b \
        --verify \
        --max-vram-gb 16.0 \
        --eval-reference results/references/verify_ref.json \
        --output results/verify_cross_model_16gb.json

    if [[ "$RUN_FULL_SWEEP" == "1" ]]; then
        if [[ "$SKIP_HARDWARE_SWEEPS" != "1" ]]; then
            echo ">> 1. Running Baseline Single-Stream Scaling Sweep (512 - 65536)..."
            uv run --no-sync main.py \
                --technique baseline \
                --model "$MODEL" \
                --contexts 512 1024 2048 4096 8192 16384 32768 49152 65536 \
                --max-vram-gb 16.0 \
                --output results/baseline_hardware_16gb.json
            cp results/baseline_hardware_16gb.json results/baseline_16gb.json

            echo ">> 2. Running Baseline Multi-User Concurrency Grid (1, 4, 8, 12, 16 users across 1024-8192 ctx)..."
            for U in $CONCURRENT_USERS; do
                echo "   -> Running concurrency sweep for $U concurrent user(s)..."
                uv run --no-sync main.py \
                    --technique baseline \
                    --model "$MODEL" \
                    --workload concurrent \
                    --num-users "$U" \
                    --contexts $CONCURRENT_CONTEXTS \
                    --max-vram-gb 16.0 \
                    --output "results/concurrent_${U}users_16gb.json"
            done
            uv run --no-sync python scripts/consolidate_concurrency_results.py \
                --inputs results/concurrent_*users_16gb.json \
                --output results/concurrent_baseline_16gb.json
        else
            echo ">> Skipping Steps 1 & 2 (Hardware sweeps already verified and consolidated)."
        fi

        check_longmem_dataset
        echo ">> 3. Running Baseline Long-Term Memory Adherence & Reference Capture (Single-Pass Native Length @ 32K)..."
        uv run --no-sync main.py \
            --technique baseline \
            --model "$MODEL" \
            --workload longmem \
            --contexts $EVAL_CONTEXTS \
            --max-tokens 128 \
            --samples-per-task 30 \
            --seed 42 \
            --max-vram-gb 16.0 \
            --save-reference "results/references/baseline_${MODEL}_ref.json" \
            --output results/longmem_baseline_16gb.json
    fi
else
    VERIFY_REF="results/references/verify_ref.json"
    SUFFIX=""
    if [[ "$ENGINE" == "pytorch" ]]; then
        SUFFIX="_pytorch"
        if [[ -f "results/references/verify_ref_pytorch.json" ]]; then
            VERIFY_REF="results/references/verify_ref_pytorch.json"
        fi
    fi

    echo ">> 0. Running Technique Verification (${TECHNIQUE}, engine: ${ENGINE}, 128 ctx, 16 tokens)..."
    uv run --no-sync main.py \
        --technique "$TECHNIQUE" \
        --engine "$ENGINE" \
        --model "$MODEL" \
        --verify \
        --max-vram-gb 16.0 \
        --eval-reference "$VERIFY_REF" \
        --output "results/verify_${TECHNIQUE}${SUFFIX}_16gb.json"

    if [[ "$RUN_FULL_SWEEP" == "1" ]]; then
        if [[ "$SKIP_HARDWARE_SWEEPS" != "1" ]]; then
            MACRO_REF=""
            if [[ -f "results/references/baseline_macro_${ENGINE}_ref.json" ]]; then
                MACRO_REF="--eval-reference results/references/baseline_macro_${ENGINE}_ref.json"
            fi
            echo ">> 1. Running Technique Single-Stream Scaling Sweep (${TECHNIQUE}, engine: ${ENGINE}, 512 - 32768, with profiling)..."
            uv run --no-sync main.py \
                --technique "$TECHNIQUE" \
                --engine "$ENGINE" \
                --model "$MODEL" \
                --contexts $CONTEXTS \
                --max-vram-gb 16.0 \
                --profile \
                $MACRO_REF \
                --output "results/${TECHNIQUE}_hardware${SUFFIX}_16gb.json"
        fi

        LONGMEM_REF="results/references/baseline_${MODEL}_ref.json"
        if [[ "$ENGINE" == "pytorch" && -f "results/references/baseline_${MODEL}_pytorch_ref.json" ]]; then
            LONGMEM_REF="results/references/baseline_${MODEL}_pytorch_ref.json"
        fi

        check_longmem_dataset
        echo ">> 2. Running Macro LongMemEval Adherence & Quality Evaluation (${TECHNIQUE}, engine: ${ENGINE} vs baseline reference)..."
        uv run --no-sync main.py \
            --technique "$TECHNIQUE" \
            --engine "$ENGINE" \
            --model "$MODEL" \
            --workload longmem \
            --contexts $EVAL_CONTEXTS \
            --max-tokens 128 \
            --samples-per-task 30 \
            --seed 42 \
            --max-vram-gb 16.0 \
            --eval-reference "$LONGMEM_REF" \
            --output "results/${TECHNIQUE}_longmem${SUFFIX}_16gb.json"
    fi
fi

echo "========================================="
echo "=== Benchmarks Completed Successfully ==="
echo "========================================="
date
