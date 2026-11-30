#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${PYTHON_BIN:-}" ]]; then
    PYTHON_BIN="${PYTHON_BIN}"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    PYTHON_BIN="${CONDA_PREFIX}/bin/python"
else
    PYTHON_BIN=$(command -v python)
fi

CONFIG_PATH="configs/qwen3_4B/block_linear_2x_AB.json"
RESULTS_DIR="results/qwen3_4B_all/block_linear_2x/AB/qnparego"
BO_INIT_DIR="results/qwen3_4B_all/block_linear_2x/AB/bo"
SEED=${SEED:-42}
SEED_COUNT=${SEED_COUNT:-10}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-128}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-2048}
ENFORCE_EAGER=${ENFORCE_EAGER:-false}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.95}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-${EVAL_BATCH_SIZE}}
TOTAL_LAYERS=${TOTAL_LAYERS:-36}

export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/workspace/.cache/huggingface/datasets}
export TQDM_DISABLE=${TQDM_DISABLE:-1}
export VLLM_USE_V1=${VLLM_USE_V1:-0}

if [[ -z "${PYTHON_BIN}" || ! -x "${PYTHON_BIN}" ]]; then
    echo "Python interpreter not found: ${PYTHON_BIN:-<empty>}" >&2
    exit 1
fi

if ! [[ "${SEED}" =~ ^-?[0-9]+$ ]]; then
    echo "SEED must be an integer, got: ${SEED}" >&2
    exit 1
fi

if ! [[ "${SEED_COUNT}" =~ ^[0-9]+$ ]] || (( SEED_COUNT <= 0 )); then
    echo "SEED_COUNT must be a positive integer, got: ${SEED_COUNT}" >&2
    exit 1
fi

mkdir -p "${RESULTS_DIR}" "${RESULTS_DIR}/configs" "${RESULTS_DIR}/logs"

echo "[qnparego] using python: ${PYTHON_BIN}"
echo "[qnparego] config: ${CONFIG_PATH}"
echo "[qnparego] seed start: ${SEED}"
echo "[qnparego] seed count: ${SEED_COUNT}"
echo "[qnparego] eval batch size: ${EVAL_BATCH_SIZE}"
echo "[qnparego] max model len: ${MAX_MODEL_LEN}"
echo "[qnparego] max num seqs: ${MAX_NUM_SEQS}"
echo "[qnparego] gpu memory utilization: ${GPU_MEMORY_UTILIZATION}"
echo "[qnparego] enforce eager: ${ENFORCE_EAGER}"
echo "[qnparego] total layers: ${TOTAL_LAYERS}"

for ((seed_offset = 0; seed_offset < SEED_COUNT; seed_offset += 1)); do
    current_seed=$((SEED + seed_offset))
    run_config_path="${RESULTS_DIR}/configs/block_linear_2x_AB_s${current_seed}_bs-${EVAL_BATCH_SIZE}_mml-${MAX_MODEL_LEN}_max-num-seqs-${MAX_NUM_SEQS}_gpu-util-${GPU_MEMORY_UTILIZATION}_enforce-eager-${ENFORCE_EAGER}.json"
    out_path="${RESULTS_DIR}/moo_pareto_block-linear-2x-AB-bo_s${current_seed}.json"
    log_path="${RESULTS_DIR}/logs/qnparego_block_linear_2x_s${current_seed}_extend100.log"

    shopt -s nullglob
    init_csv_matches=("${BO_INIT_DIR}/moo_pareto_block-linear-2x-AB-bo_s${current_seed}__progress_"*.csv)
    shopt -u nullglob

    if (( ${#init_csv_matches[@]} != 1 )); then
        echo "Expected exactly one old BO init CSV for seed ${current_seed}, found ${#init_csv_matches[@]}" >&2
        printf "  %s\n" "${init_csv_matches[@]}" >&2
        exit 1
    fi
    init_from_args=(--init-from-csv "${init_csv_matches[0]}")

    "${PYTHON_BIN}" - "${CONFIG_PATH}" "${run_config_path}" "${ENFORCE_EAGER}" "${MAX_NUM_SEQS}" "${EVAL_BATCH_SIZE}" "${MAX_MODEL_LEN}" "${GPU_MEMORY_UTILIZATION}" "${TOTAL_LAYERS}" "${current_seed}" <<'PYCFG'
import json
import sys
from pathlib import Path

src_path, dst_path, enforce_raw, max_num_seqs_raw, eval_batch_size_raw, max_model_len_raw, gpu_memory_utilization_raw, total_layers_raw, seed_raw = sys.argv[1:10]
enforce_normalized = enforce_raw.strip().lower()
if enforce_normalized not in {"true", "false"}:
    raise SystemExit(
        f"ENFORCE_EAGER must be true or false, got: {enforce_raw}"
    )

enforce_eager = enforce_normalized == "true"

try:
    max_num_seqs = int(max_num_seqs_raw)
except ValueError as exc:
    raise SystemExit(
        f"MAX_NUM_SEQS must be an integer, got: {max_num_seqs_raw}"
    ) from exc
if max_num_seqs <= 0:
    raise SystemExit(f"MAX_NUM_SEQS must be > 0, got: {max_num_seqs}")

try:
    eval_batch_size = int(eval_batch_size_raw)
except ValueError as exc:
    raise SystemExit(
        f"EVAL_BATCH_SIZE must be an integer, got: {eval_batch_size_raw}"
    ) from exc
if eval_batch_size <= 0:
    raise SystemExit(f"EVAL_BATCH_SIZE must be > 0, got: {eval_batch_size}")

try:
    max_model_len = int(max_model_len_raw)
except ValueError as exc:
    raise SystemExit(
        f"MAX_MODEL_LEN must be an integer, got: {max_model_len_raw}"
    ) from exc
if max_model_len <= 0:
    raise SystemExit(f"MAX_MODEL_LEN must be > 0, got: {max_model_len}")

try:
    gpu_memory_utilization = float(gpu_memory_utilization_raw)
except ValueError as exc:
    raise SystemExit(
        "GPU_MEMORY_UTILIZATION must be numeric, "
        f"got: {gpu_memory_utilization_raw}"
    ) from exc
if not (0.0 < gpu_memory_utilization <= 1.0):
    raise SystemExit(
        "GPU_MEMORY_UTILIZATION must be in the interval (0, 1], "
        f"got: {gpu_memory_utilization}"
    )

try:
    total_layers = int(total_layers_raw)
except ValueError as exc:
    raise SystemExit(
        f"TOTAL_LAYERS must be an integer, got: {total_layers_raw}"
    ) from exc
if total_layers <= 0:
    raise SystemExit(f"TOTAL_LAYERS must be > 0, got: {total_layers}")

try:
    seed = int(seed_raw)
except ValueError as exc:
    raise SystemExit(f"SEED must be an integer, got: {seed_raw}") from exc

config = json.loads(Path(src_path).read_text(encoding="utf-8"))
merge_extra = dict(config.get("merge", {}).get("extra") or {})
merge_extra["total_layers"] = total_layers
config["merge"]["extra"] = merge_extra

bo_cfg = dict(config.get("bo") or {})
bo_cfg["seed"] = seed
config["bo"] = bo_cfg

for objective in config.get("objectives", []):
    objective["batch_size"] = eval_batch_size
    objective["seed"] = seed
    model_kwargs = dict(objective.get("model_kwargs") or {})
    model_kwargs["enforce_eager"] = enforce_eager
    model_kwargs["max_num_seqs"] = max_num_seqs
    model_kwargs["max_model_len"] = max_model_len
    model_kwargs["gpu_memory_utilization"] = gpu_memory_utilization
    objective["model_kwargs"] = model_kwargs

Path(dst_path).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PYCFG

    echo "[qnparego] run config: ${run_config_path}"
    echo "[qnparego] seed: ${current_seed}"
    echo "[qnparego] init from csv: ${init_csv_matches[0]}"

    { time "${PYTHON_BIN}" -u bo_multi_objective_qnparego.py \
        --config "${run_config_path}" \
        "${init_from_args[@]}" \
        --resume-matching-progress \
        --n-iter 100 \
        --out "${out_path}" \
        --seed "${current_seed}"; } 2>&1 | tee "${log_path}"
done
