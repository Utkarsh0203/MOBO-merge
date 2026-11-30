#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STATUS_FILE="${SCRIPT_DIR}/finished_scripts.txt"

scripts=(
    "run_AB_bo.sh"
    "run_AB_random.sh"
    "run_ABC_bo.sh"
    "run_ABC_random.sh"
)

: > "${STATUS_FILE}"

for script in "${scripts[@]}"; do
    echo "[llama-pareto-test] running ${script}"
    if bash "${SCRIPT_DIR}/${script}"; then
        echo "${script}" >> "${STATUS_FILE}"
        echo "[llama-pareto-test] finished ${script}"
    else
        echo "FAILED ${script}" >> "${STATUS_FILE}"
        echo "[llama-pareto-test] failed ${script}" >&2
    fi
done

echo "[llama-pareto-test] all scripts finished"
