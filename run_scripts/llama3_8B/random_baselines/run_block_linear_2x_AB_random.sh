#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

CONFIG_PATH="configs/llama3_8B/block_linear_2x_AB.json"
RESULTS_DIR="results/llama3_8B_all/block_linear_2x/AB/random"
RUN_CONFIG_STEM="block_linear_2x_AB_random"
OUTPUT_STEM="random_block-linear-2x-AB"
LOG_STEM="random_block_linear_2x_AB_extend100"
METHOD_LABEL="block-linear-2x-AB"
TOTAL_LAYERS=${TOTAL_LAYERS:-32}
NUM_SAMPLES=${NUM_SAMPLES:-50}

exec env     CONFIG_PATH="${CONFIG_PATH}"     RESULTS_DIR="${RESULTS_DIR}"     RUN_CONFIG_STEM="${RUN_CONFIG_STEM}"     OUTPUT_STEM="${OUTPUT_STEM}"     LOG_STEM="${LOG_STEM}"     METHOD_LABEL="${METHOD_LABEL}"     TOTAL_LAYERS="${TOTAL_LAYERS}"     NUM_SAMPLES="${NUM_SAMPLES}"     "${SCRIPT_DIR}/_run_random_baseline_common.sh"
