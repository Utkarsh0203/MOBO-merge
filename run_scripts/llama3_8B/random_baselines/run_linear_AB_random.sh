#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

CONFIG_PATH="configs/llama3_8B/linear_AB.json"
RESULTS_DIR="results/llama3_8B_all/linear/AB/random"
RUN_CONFIG_STEM="linear_AB_random"
OUTPUT_STEM="random_linear-AB"
LOG_STEM="random_linear_AB_extend100"
METHOD_LABEL="linear-AB"
NUM_SAMPLES=${NUM_SAMPLES:-50}

exec env     CONFIG_PATH="${CONFIG_PATH}"     RESULTS_DIR="${RESULTS_DIR}"     RUN_CONFIG_STEM="${RUN_CONFIG_STEM}"     OUTPUT_STEM="${OUTPUT_STEM}"     LOG_STEM="${LOG_STEM}"     METHOD_LABEL="${METHOD_LABEL}"     NUM_SAMPLES="${NUM_SAMPLES}"     "${SCRIPT_DIR}/_run_random_baseline_common.sh"
