#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${CASES:-}" ]]; then
    echo "CASES must be set to newline-delimited config|results_dir|label entries" >&2
    exit 1
fi

if [[ -n "${PYTHON_BIN:-}" ]]; then
    PYTHON_BIN="${PYTHON_BIN}"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    PYTHON_BIN="${CONDA_PREFIX}/bin/python"
else
    PYTHON_BIN=$(command -v python)
fi

SEED=${SEED:-42}
SEED_COUNT=${SEED_COUNT:-10}
PARETO_TEST_DEVICE=${PARETO_TEST_DEVICE:-cpu}
PARETO_TEST_DTYPE=${PARETO_TEST_DTYPE:-double}
OVERWRITE=${OVERWRITE:-false}
KEEP_MERGE_ARTIFACTS=${KEEP_MERGE_ARTIFACTS:-false}
NO_DISCOVER_RUN_CONFIG=${NO_DISCOVER_RUN_CONFIG:-false}
PARETO_TEST_REQUIRE_FULL_SOURCE=${PARETO_TEST_REQUIRE_FULL_SOURCE:-false}
PARETO_TEST_SKIP_COMPLETED=${PARETO_TEST_SKIP_COMPLETED:-false}

if [[ -n "${EVAL_BATCH_SIZE:-}" && -z "${MAX_NUM_SEQS:-}" ]]; then
    MAX_NUM_SEQS="${EVAL_BATCH_SIZE}"
fi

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

if [[ -n "${PARETO_TEST_SEED_OVERRIDE:-}" ]] && ! [[ "${PARETO_TEST_SEED_OVERRIDE}" =~ ^-?[0-9]+$ ]]; then
    echo "PARETO_TEST_SEED_OVERRIDE must be an integer, got: ${PARETO_TEST_SEED_OVERRIDE}" >&2
    exit 1
fi

if [[ -n "${EVAL_BATCH_SIZE:-}" ]] && { ! [[ "${EVAL_BATCH_SIZE}" =~ ^[0-9]+$ ]] || (( EVAL_BATCH_SIZE <= 0 )); }; then
    echo "EVAL_BATCH_SIZE must be a positive integer, got: ${EVAL_BATCH_SIZE}" >&2
    exit 1
fi

if [[ -n "${MAX_MODEL_LEN:-}" ]] && { ! [[ "${MAX_MODEL_LEN}" =~ ^[0-9]+$ ]] || (( MAX_MODEL_LEN <= 0 )); }; then
    echo "MAX_MODEL_LEN must be a positive integer, got: ${MAX_MODEL_LEN}" >&2
    exit 1
fi

if [[ -n "${MAX_NUM_SEQS:-}" ]] && { ! [[ "${MAX_NUM_SEQS}" =~ ^[0-9]+$ ]] || (( MAX_NUM_SEQS <= 0 )); }; then
    echo "MAX_NUM_SEQS must be a positive integer, got: ${MAX_NUM_SEQS}" >&2
    exit 1
fi

if [[ -n "${ENFORCE_EAGER:-}" && "${ENFORCE_EAGER}" != "true" && "${ENFORCE_EAGER}" != "false" ]]; then
    echo "ENFORCE_EAGER must be true or false, got: ${ENFORCE_EAGER}" >&2
    exit 1
fi

if [[ "${OVERWRITE}" != "true" && "${OVERWRITE}" != "false" ]]; then
    echo "OVERWRITE must be true or false, got: ${OVERWRITE}" >&2
    exit 1
fi

if [[ "${KEEP_MERGE_ARTIFACTS}" != "true" && "${KEEP_MERGE_ARTIFACTS}" != "false" ]]; then
    echo "KEEP_MERGE_ARTIFACTS must be true or false, got: ${KEEP_MERGE_ARTIFACTS}" >&2
    exit 1
fi

if [[ "${NO_DISCOVER_RUN_CONFIG}" != "true" && "${NO_DISCOVER_RUN_CONFIG}" != "false" ]]; then
    echo "NO_DISCOVER_RUN_CONFIG must be true or false, got: ${NO_DISCOVER_RUN_CONFIG}" >&2
    exit 1
fi

if [[ "${PARETO_TEST_REQUIRE_FULL_SOURCE}" != "true" && "${PARETO_TEST_REQUIRE_FULL_SOURCE}" != "false" ]]; then
    echo "PARETO_TEST_REQUIRE_FULL_SOURCE must be true or false, got: ${PARETO_TEST_REQUIRE_FULL_SOURCE}" >&2
    exit 1
fi

if [[ "${PARETO_TEST_SKIP_COMPLETED}" != "true" && "${PARETO_TEST_SKIP_COMPLETED}" != "false" ]]; then
    echo "PARETO_TEST_SKIP_COMPLETED must be true or false, got: ${PARETO_TEST_SKIP_COMPLETED}" >&2
    exit 1
fi

echo "[pareto-test] using python: ${PYTHON_BIN}"
echo "[pareto-test] seed start: ${SEED}"
echo "[pareto-test] seed count: ${SEED_COUNT}"
echo "[pareto-test] eval seed override: ${PARETO_TEST_SEED_OVERRIDE:-<from saved run config or source filename>}"
echo "[pareto-test] eval batch size override: ${EVAL_BATCH_SIZE:-<from active config>}"
echo "[pareto-test] max model len override: ${MAX_MODEL_LEN:-<from active config>}"
echo "[pareto-test] max num seqs override: ${MAX_NUM_SEQS:-<from active config>}"
echo "[pareto-test] gpu memory utilization override: ${GPU_MEMORY_UTILIZATION:-<from active config>}"
echo "[pareto-test] enforce eager override: ${ENFORCE_EAGER:-<from active config>}"
echo "[pareto-test] overwrite: ${OVERWRITE}"
echo "[pareto-test] keep merge artifacts: ${KEEP_MERGE_ARTIFACTS}"
echo "[pareto-test] no discover run config: ${NO_DISCOVER_RUN_CONFIG}"
echo "[pareto-test] require full source csv: ${PARETO_TEST_REQUIRE_FULL_SOURCE}"
echo "[pareto-test] skip completed test csv: ${PARETO_TEST_SKIP_COMPLETED}"

preflight_source_csv() {
    local config_path=$1
    local source_csv=$2
    local output_csv=$3
    local skip_completed=${PARETO_TEST_SKIP_COMPLETED}
    if [[ "${OVERWRITE}" == "true" ]]; then
        skip_completed=false
    fi

    "${PYTHON_BIN}" - "${config_path}" "${source_csv}" "${output_csv}" "${PARETO_TEST_REQUIRE_FULL_SOURCE}" "${skip_completed}" <<'PYPREFLIGHT'
import csv
import json
import sys
from pathlib import Path

ROUND_DIGITS = 8

config_path, source_csv, output_csv, require_full_raw, skip_completed_raw = sys.argv[1:6]
config_path = Path(config_path)
source_csv = Path(source_csv)
output_csv = Path(output_csv)
require_full = require_full_raw == "true"
skip_completed = skip_completed_raw == "true"


def parse_key(value, params):
    if value:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list) and all(isinstance(item, (int, float)) for item in parsed):
            return tuple(float(item) for item in parsed)
    return tuple(round(float(item), ROUND_DIGITS) for item in params)


def dominates(candidate, other):
    return all(c >= o for c, o in zip(candidate, other)) and any(
        c > o for c, o in zip(candidate, other)
    )


def load_source(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        param_columns = [name for name in fieldnames if name.startswith("param_")]
        objective_columns = [
            name
            for name in fieldnames
            if name.startswith("obj_") and not name.endswith("_test")
        ]
        if not param_columns or not objective_columns:
            raise SystemExit(f"source CSV missing param_ or obj_ columns: {path}")

        rows = []
        for row in reader:
            params = [float(row[column]) for column in param_columns]
            objectives = [float(row[column]) for column in objective_columns]
            rows.append((parse_key(row.get("key"), params), objectives))
    if not rows:
        raise SystemExit(f"source CSV has no rows: {path}")
    return rows


def pareto_count(rows):
    front = []
    for index, row in enumerate(rows):
        if any(
            other_index != index and dominates(other[1], row[1])
            for other_index, other in enumerate(rows)
        ):
            continue
        front.append(row)

    seen = set()
    unique = []
    for key, objectives in front:
        if key in seen:
            continue
        seen.add(key)
        unique.append((key, objectives))
    return len(unique)


def config_expected_rows(payload, path, random_source):
    bo_cfg = (payload.get("config") or {}).get("bo") or payload.get("bo") or {}
    if random_source:
        try:
            return int(bo_cfg["n_iter"])
        except KeyError as exc:
            raise SystemExit(
                f"config missing bo.{exc.args[0]} needed for random full-source check: {path}"
            ) from exc
    if bo_cfg.get("target_progress_rows") is not None:
        return int(bo_cfg["target_progress_rows"])
    try:
        return int(bo_cfg["n_init"]) + int(bo_cfg["n_iter"])
    except KeyError as exc:
        raise SystemExit(
            f"config missing bo.{exc.args[0]} needed for full-source check: {path}"
        ) from exc


def is_random_source(source_path):
    return source_path.name.startswith("random_") or source_path.parent.name == "random"


def expected_source_rows(config_path, source_path):
    random_source = is_random_source(source_path)
    if not random_source and "__progress_" in source_path.name:
        result_json = source_path.with_name(source_path.name.split("__progress_", 1)[0] + ".json")
        if result_json.exists():
            payload = json.loads(result_json.read_text(encoding="utf-8"))
            return config_expected_rows(payload, result_json, random_source=False)

    payload = json.loads(config_path.read_text(encoding="utf-8"))
    return config_expected_rows(payload, config_path, random_source=random_source)


def data_row_count(path):
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


rows = load_source(source_csv)
source_rows = len(rows)
front_rows = pareto_count(rows)
expected_rows = expected_source_rows(config_path, source_csv) if require_full else None
test_rows = data_row_count(output_csv)

message = (
    f"source_rows={source_rows} "
    f"expected_rows={expected_rows if expected_rows is not None else '<unchecked>'} "
    f"pareto_rows={front_rows} "
    f"test_rows={test_rows}"
)

if require_full and source_rows < expected_rows:
    print(f"skip_source_incomplete {message}")
elif skip_completed and output_csv.exists() and test_rows >= front_rows:
    print(f"skip_test_complete {message}")
else:
    print(f"run {message}")
PYPREFLIGHT
}

while IFS='|' read -r config_path results_dir label; do
    if [[ -z "${config_path// }" ]]; then
        continue
    fi
    if [[ "${config_path}" =~ ^[[:space:]]*# ]]; then
        continue
    fi
    if [[ -z "${results_dir:-}" || -z "${label:-}" ]]; then
        echo "Invalid CASES entry: ${config_path}|${results_dir:-}|${label:-}" >&2
        exit 1
    fi
    if [[ ! -f "${config_path}" ]]; then
        echo "[pareto-test] missing config for ${label}, skipping: ${config_path}" >&2
        continue
    fi
    if [[ ! -d "${results_dir}" ]]; then
        echo "[pareto-test] missing results dir for ${label}, skipping: ${results_dir}" >&2
        continue
    fi

    echo "[pareto-test] case: ${label}"
    echo "[pareto-test] config: ${config_path}"
    echo "[pareto-test] results: ${results_dir}"

    for ((seed_offset = 0; seed_offset < SEED_COUNT; seed_offset += 1)); do
        current_seed=$((SEED + seed_offset))

        shopt -s nullglob
        source_matches=("${results_dir}"/*_s"${current_seed}"_*.csv)
        shopt -u nullglob

        if (( ${#source_matches[@]} == 0 )); then
            echo "[pareto-test] ${label} seed ${current_seed}: no source CSVs"
            continue
        fi

        for source_csv in "${source_matches[@]}"; do
            test_dir="${results_dir}/test"
            log_dir="${test_dir}/logs"
            source_stem=$(basename "${source_csv}" .csv)
            output_csv="${test_dir}/${source_stem}__pareto_test.csv"
            log_path="${log_dir}/${source_stem}__pareto_test.log"

            preflight_line=$(preflight_source_csv "${config_path}" "${source_csv}" "${output_csv}")
            preflight_status=${preflight_line%% *}
            preflight_message=${preflight_line#${preflight_status}}
            preflight_message=${preflight_message# }
            if [[ "${preflight_status}" == "skip_source_incomplete" ]]; then
                echo "[pareto-test] ${label} seed ${current_seed}: skip incomplete source (${preflight_message})"
                continue
            fi
            if [[ "${preflight_status}" == "skip_test_complete" ]]; then
                echo "[pareto-test] ${label} seed ${current_seed}: skip completed test (${preflight_message})"
                continue
            fi
            if [[ "${preflight_status}" != "run" ]]; then
                echo "[pareto-test] ${label} seed ${current_seed}: unexpected preflight status: ${preflight_line}" >&2
                exit 1
            fi

            mkdir -p "${test_dir}" "${log_dir}"

            args=(
                "${PYTHON_BIN}" -u evaluate_pareto_test.py
                --config "${config_path}"
                --csv "${source_csv}"
                --out "${output_csv}"
                --device "${PARETO_TEST_DEVICE}"
                --dtype "${PARETO_TEST_DTYPE}"
            )
            if [[ -n "${PARETO_TEST_SEED_OVERRIDE:-}" ]]; then
                args+=(--seed "${PARETO_TEST_SEED_OVERRIDE}")
            fi
            if [[ -n "${EVAL_BATCH_SIZE:-}" ]]; then
                args+=(--eval-batch-size "${EVAL_BATCH_SIZE}")
            fi
            if [[ -n "${MAX_MODEL_LEN:-}" ]]; then
                args+=(--max-model-len "${MAX_MODEL_LEN}")
            fi
            if [[ -n "${MAX_NUM_SEQS:-}" ]]; then
                args+=(--max-num-seqs "${MAX_NUM_SEQS}")
            fi
            if [[ -n "${GPU_MEMORY_UTILIZATION:-}" ]]; then
                args+=(--gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}")
            fi
            if [[ -n "${ENFORCE_EAGER:-}" ]]; then
                args+=(--enforce-eager "${ENFORCE_EAGER}")
            fi
            if [[ "${OVERWRITE}" == "true" ]]; then
                args+=(--overwrite)
            fi
            if [[ "${KEEP_MERGE_ARTIFACTS}" == "true" ]]; then
                args+=(--keep-merge-artifacts)
            fi
            if [[ "${NO_DISCOVER_RUN_CONFIG}" == "true" ]]; then
                args+=(--no-discover-run-config)
            fi

            echo "[pareto-test] ${label} seed ${current_seed}: ${source_csv}"
            { time "${args[@]}"; } 2>&1 | tee "${log_path}"
        done
    done
done <<< "${CASES}"
