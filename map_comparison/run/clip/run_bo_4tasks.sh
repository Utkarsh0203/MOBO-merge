#!/usr/bin/env bash
set -euo pipefail

# EDIT EXPERIMENT SETTINGS HERE. Environment variables / CLI flags may override.
MODEL="${MODEL:-ViT-B-32}"             # ViT-B-32 or ViT-B-16
SEEDS="${SEEDS:-42 43 44}"             # Space-separated search seeds
METHOD="bo"
TASK_COUNT=4
ITERATIONS="${ITERATIONS:-60}"          # BO updates; Bayesian MAP rounds its allocation up to full task rounds
N_INIT="${N_INIT:-}"                    # Empty = 2*(TASK_COUNT+1), shared by all methods
FINAL_POINTS="${FINAL_POINTS:-25}"       # MAP only; BO tests all validation-Pareto points
CUDA_DEVICE="${CUDA_DEVICE:-${CUDA_VISIBLE_DEVICES:-0}}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-4}"
THREADS="${THREADS:-1}"
EVALUATION_SEED="${EVALUATION_SEED:-0}"
POPULATION_SIZE="${POPULATION_SIZE:-100}"
GENERATIONS="${GENERATIONS:-150}"
ACQ_BATCH_LIMIT="${ACQ_BATCH_LIMIT:-1}"
ACQ_PARTITION_WORKERS="${ACQ_PARTITION_WORKERS:-1}"
CHECKPOINTS_ROOT="${CLIP_CHECKPOINTS_ROOT:-/mnt/data/users/utkarsh.agarwal/bayopt_models/clip/task_vectors_checkpoints}"
CHECKPOINTS_DIR="${CLIP_CHECKPOINTS_DIR:-}" # Empty = CHECKPOINTS_ROOT/MODEL
DATA_LOCATION="${CLIP_DATA_LOCATION:-/mnt/data/users/utkarsh.agarwal/clip_data}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/bayopt-qwen/bin/python}"

# Repository paths; results are separated by model, task count, seed and method.
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
BAYOPT_ROOT="$REPO_ROOT"
# The MAP surrogate code and the CLIP evaluator sit beside the runner.
export MAP_ROOT="${MAP_ROOT:-$REPO_ROOT}"
RESULTS_ROOT="${RESULTS_ROOT:-$BAYOPT_ROOT/results/clip-task-vector-v2}"

# --seed selects just one seed, including when SEEDS contains several.
forwarded=()
while (($#)); do
    argument="$1"; shift
    case "$argument" in
        --method|--method=*|--task-setup|--task-setup=*)
            printf 'Edit METHOD/TASK_COUNT above or use the direct Python runner.\n' >&2; exit 2 ;;
        --seed)
            if (($# == 0)); then printf '%s\n' '--seed needs a value' >&2; exit 2; fi
            SEEDS="$1"; shift ;;
        --seed=*) SEEDS="${argument#--seed=}" ;;
        *) forwarded+=("$argument") ;;
    esac
done
read -r -a run_seeds <<< "$SEEDS"
if ((${#run_seeds[@]} == 0)); then printf 'No seeds selected.\n' >&2; exit 2; fi
seen=" "
for seed in "${run_seeds[@]}"; do
    if [[ ! "$seed" =~ ^[0-9]+$ || "$seen" == *" $seed "* ]]; then
        printf 'SEEDS must contain distinct nonnegative integers.\n' >&2; exit 2
    fi
    seen+="$seed "
done

export BAYOPT_ROOT
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
optional=()
[[ -n "$N_INIT" ]] && optional+=(--n-init "$N_INIT")
[[ -n "$CHECKPOINTS_DIR" ]] && optional+=(--checkpoints-dir "$CHECKPOINTS_DIR")

# Each seed gets its own Python process, exactly as before.
for seed in "${run_seeds[@]}"; do
    printf '\n[CLIP task vectors] method=%s tasks=%s seed=%s GPU=%s\n' "$METHOD" "$TASK_COUNT" "$seed" "$CUDA_DEVICE"
    "$PYTHON_BIN" -B -u "$REPO_ROOT/run_clip_task_vector.py" \
        --method "$METHOD" --task-setup "$TASK_COUNT" --model "$MODEL" --seed "$seed" \
        --iterations "$ITERATIONS" --final-points "$FINAL_POINTS" --resume \
        --checkpoints-root "$CHECKPOINTS_ROOT" --data-location "$DATA_LOCATION" \
        --results-root "$RESULTS_ROOT" --batch-size "$BATCH_SIZE" --num-workers "$NUM_WORKERS" \
        --threads "$THREADS" --evaluation-seed "$EVALUATION_SEED" \
        --population-size "$POPULATION_SIZE" --generations "$GENERATIONS" \
        --acq-batch-limit "$ACQ_BATCH_LIMIT" --acq-partition-workers "$ACQ_PARTITION_WORKERS" \
        "${optional[@]}" "${forwarded[@]}"
done
