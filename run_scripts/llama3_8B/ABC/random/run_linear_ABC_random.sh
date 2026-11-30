#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

CONFIG_PATH="configs/llama3_8B/ABC/linear_ABC.json"
RESULTS_DIR="results/llama3_8B_all/linear_3way/ABC/random"
RUN_CONFIG_STEM="linear_ABC_random"
OUTPUT_STEM="random_linear-ABC"
LOG_STEM="random_linear_ABC"
METHOD_LABEL="linear-ABC"
BASELINE_RANDOM_SCRIPT="baseline_random_3way.py"

exec env     CONFIG_PATH="${CONFIG_PATH}"     RESULTS_DIR="${RESULTS_DIR}"     RUN_CONFIG_STEM="${RUN_CONFIG_STEM}"     OUTPUT_STEM="${OUTPUT_STEM}"     LOG_STEM="${LOG_STEM}"     METHOD_LABEL="${METHOD_LABEL}"     BASELINE_RANDOM_SCRIPT="${BASELINE_RANDOM_SCRIPT}"     "${SCRIPT_DIR}/../../random_baselines/_run_random_baseline_common.sh"
