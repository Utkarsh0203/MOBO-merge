#!/usr/bin/env bash
set -euo pipefail

required_vars=(
    CONFIG_PATH
    RESULTS_DIR
    RUN_CONFIG_STEM
    OUTPUT_STEM
    LOG_STEM
    METHOD_LABEL
)

for required_var in "${required_vars[@]}"; do
    if [[ -z "${!required_var:-}" ]]; then
        echo "${required_var} must be set before invoking $(basename "$0")" >&2
        exit 1
    fi
done

if [[ -n "${PYTHON_BIN:-}" ]]; then
    PYTHON_BIN="${PYTHON_BIN}"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    PYTHON_BIN="${CONDA_PREFIX}/bin/python"
else
    PYTHON_BIN=$(command -v python)
fi

SEED=${SEED:-42}
SEED_COUNT=${SEED_COUNT:-10}
RANDOM_BATCH_SIZE=${RANDOM_BATCH_SIZE:-1}
RANDOM_DEVICE=${RANDOM_DEVICE:-cpu}
RANDOM_DTYPE=${RANDOM_DTYPE:-double}
BASELINE_RANDOM_SCRIPT=${BASELINE_RANDOM_SCRIPT:-baseline_random.py}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-128}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-2048}
ENFORCE_EAGER=${ENFORCE_EAGER:-false}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.95}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-${EVAL_BATCH_SIZE}}
MODEL_A_PATH=${MODEL_A_PATH:-}
MODEL_B_PATH=${MODEL_B_PATH:-}
BASE_MODEL_PATH=${BASE_MODEL_PATH:-}
TOKENIZER_SOURCE_PATH=${TOKENIZER_SOURCE_PATH:-}

export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/workspace/.cache/huggingface/datasets}
export TQDM_DISABLE=${TQDM_DISABLE:-1}
export VLLM_USE_V1=${VLLM_USE_V1:-0}

if [[ -z "${PYTHON_BIN}" || ! -x "${PYTHON_BIN}" ]]; then
    echo "Python interpreter not found: ${PYTHON_BIN:-<empty>}" >&2
    exit 1
fi

if [[ -z "${NUM_SAMPLES:-}" ]]; then
    NUM_SAMPLES=$("${PYTHON_BIN}" - "${CONFIG_PATH}" <<'PYCOUNT'
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
bo_cfg = config.get("bo") or {}
n_iter = bo_cfg.get("n_iter")
if n_iter is None:
    raise SystemExit(
        "NUM_SAMPLES is unset and the config is missing bo.n_iter"
    )

try:
    total = int(n_iter)
except ValueError as exc:
    raise SystemExit(
        f"Unable to derive NUM_SAMPLES from bo.n_iter={n_iter!r}"
    ) from exc

if total <= 0:
    raise SystemExit(
        f"Derived NUM_SAMPLES must be positive, got {total}"
    )

print(total)
PYCOUNT
)
fi

if ! [[ "${SEED}" =~ ^-?[0-9]+$ ]]; then
    echo "SEED must be an integer, got: ${SEED}" >&2
    exit 1
fi

if ! [[ "${SEED_COUNT}" =~ ^[0-9]+$ ]] || (( SEED_COUNT <= 0 )); then
    echo "SEED_COUNT must be a positive integer, got: ${SEED_COUNT}" >&2
    exit 1
fi

if ! [[ "${NUM_SAMPLES}" =~ ^[0-9]+$ ]] || (( NUM_SAMPLES <= 0 )); then
    echo "NUM_SAMPLES must be a positive integer, got: ${NUM_SAMPLES}" >&2
    exit 1
fi

if ! [[ "${RANDOM_BATCH_SIZE}" =~ ^[0-9]+$ ]] || (( RANDOM_BATCH_SIZE <= 0 )); then
    echo "RANDOM_BATCH_SIZE must be a positive integer, got: ${RANDOM_BATCH_SIZE}" >&2
    exit 1
fi

eval_mode_label="primary only"

mkdir -p "${RESULTS_DIR}" "${RESULTS_DIR}/configs" "${RESULTS_DIR}/logs"

echo "[random] using python: ${PYTHON_BIN}"
echo "[random] method: ${METHOD_LABEL}"
echo "[random] config: ${CONFIG_PATH}"
echo "[random] seed start: ${SEED}"
echo "[random] seed count: ${SEED_COUNT}"
echo "[random] num samples: ${NUM_SAMPLES}"
echo "[random] random batch size: ${RANDOM_BATCH_SIZE}"
echo "[random] bookkeeping device: ${RANDOM_DEVICE}"
echo "[random] bookkeeping dtype: ${RANDOM_DTYPE}"
echo "[random] eval mode: ${eval_mode_label}"
echo "[random] eval batch size: ${EVAL_BATCH_SIZE}"
echo "[random] max model len: ${MAX_MODEL_LEN}"
echo "[random] max num seqs: ${MAX_NUM_SEQS}"
echo "[random] gpu memory utilization: ${GPU_MEMORY_UTILIZATION}"
echo "[random] enforce eager: ${ENFORCE_EAGER}"
echo "[random] model_a path: ${MODEL_A_PATH:-<from config>}"
echo "[random] model_b path: ${MODEL_B_PATH:-<from config>}"
echo "[random] base model path: ${BASE_MODEL_PATH:-<from config>}"
echo "[random] tokenizer source path: ${TOKENIZER_SOURCE_PATH:-<from config>}"
if [[ -n "${TOTAL_LAYERS:-}" ]]; then
    echo "[random] total layers: ${TOTAL_LAYERS}"
fi

for ((seed_offset = 0; seed_offset < SEED_COUNT; seed_offset += 1)); do
    current_seed=$((SEED + seed_offset))
    run_config_path="${RESULTS_DIR}/configs/${RUN_CONFIG_STEM}_s${current_seed}_bs-${EVAL_BATCH_SIZE}_mml-${MAX_MODEL_LEN}_max-num-seqs-${MAX_NUM_SEQS}_gpu-util-${GPU_MEMORY_UTILIZATION}_enforce-eager-${ENFORCE_EAGER}.json"
    csv_path="${RESULTS_DIR}/${OUTPUT_STEM}_s${current_seed}_ns-${NUM_SAMPLES}_rbs-${RANDOM_BATCH_SIZE}_bs-${EVAL_BATCH_SIZE}_mml-${MAX_MODEL_LEN}_max-num-seqs-${MAX_NUM_SEQS}_gpu-util-${GPU_MEMORY_UTILIZATION}_enforce-eager-${ENFORCE_EAGER}.csv"
    json_path="${RESULTS_DIR}/${OUTPUT_STEM}_s${current_seed}_ns-${NUM_SAMPLES}_rbs-${RANDOM_BATCH_SIZE}_bs-${EVAL_BATCH_SIZE}_mml-${MAX_MODEL_LEN}_max-num-seqs-${MAX_NUM_SEQS}_gpu-util-${GPU_MEMORY_UTILIZATION}_enforce-eager-${ENFORCE_EAGER}.json"
    log_path="${RESULTS_DIR}/logs/${LOG_STEM}_s${current_seed}_ns-${NUM_SAMPLES}_rbs-${RANDOM_BATCH_SIZE}_bs-${EVAL_BATCH_SIZE}_mml-${MAX_MODEL_LEN}_max-num-seqs-${MAX_NUM_SEQS}_gpu-util-${GPU_MEMORY_UTILIZATION}_enforce-eager-${ENFORCE_EAGER}.log"

    "${PYTHON_BIN}" - "${CONFIG_PATH}" "${run_config_path}" "${ENFORCE_EAGER}" "${MAX_NUM_SEQS}" "${EVAL_BATCH_SIZE}" "${MAX_MODEL_LEN}" "${GPU_MEMORY_UTILIZATION}" "${current_seed}" "${TOTAL_LAYERS:-}" "${MODEL_A_PATH}" "${MODEL_B_PATH}" "${BASE_MODEL_PATH}" "${TOKENIZER_SOURCE_PATH}" <<'PYCFG'
import json
import sys
from pathlib import Path

(
    src_path,
    dst_path,
    enforce_raw,
    max_num_seqs_raw,
    eval_batch_size_raw,
    max_model_len_raw,
    gpu_memory_utilization_raw,
    seed_raw,
    total_layers_raw,
    model_a_path,
    model_b_path,
    base_model_path,
    tokenizer_source_path,
) = sys.argv[1:14]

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
    seed = int(seed_raw)
except ValueError as exc:
    raise SystemExit(f"SEED must be an integer, got: {seed_raw}") from exc

config = json.loads(Path(src_path).read_text(encoding="utf-8"))

base_models = dict(config.get("base_models") or {})
if model_a_path:
    base_models["model_a"] = model_a_path
if model_b_path:
    base_models["model_b"] = model_b_path
if base_model_path:
    base_models["base_model"] = base_model_path
if tokenizer_source_path:
    base_models["tokenizer_source"] = tokenizer_source_path
if base_models:
    config["base_models"] = base_models

if total_layers_raw:
    try:
        total_layers = int(total_layers_raw)
    except ValueError as exc:
        raise SystemExit(
            f"TOTAL_LAYERS must be an integer, got: {total_layers_raw}"
        ) from exc
    if total_layers <= 0:
        raise SystemExit(f"TOTAL_LAYERS must be > 0, got: {total_layers}")

    merge_cfg = dict(config.get("merge") or {})
    merge_extra = dict(merge_cfg.get("extra") or {})
    merge_extra["total_layers"] = total_layers
    merge_cfg["extra"] = merge_extra
    config["merge"] = merge_cfg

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

    echo "[random] run config: ${run_config_path}"
    echo "[random] seed: ${current_seed}"
    echo "[random] csv: ${csv_path}"
    echo "[random] json: ${json_path}"

    { time "${PYTHON_BIN}" -u "${BASELINE_RANDOM_SCRIPT}"         --config "${run_config_path}"         --num-samples "${NUM_SAMPLES}"         --seed "${current_seed}"         --batch-size "${RANDOM_BATCH_SIZE}"         --device "${RANDOM_DEVICE}"         --dtype "${RANDOM_DTYPE}"         --csv "${csv_path}"         --json "${json_path}"; } 2>&1 | tee "${log_path}"
done
