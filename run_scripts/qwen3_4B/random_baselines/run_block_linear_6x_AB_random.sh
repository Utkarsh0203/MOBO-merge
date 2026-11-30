#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

CONFIG_PATH="configs/qwen3_4B/block_linear_6x_AB.json"
RESULTS_DIR="results/qwen3_4B_all/block_linear_6x/AB/random"
RUN_CONFIG_STEM="block_linear_6x_AB_random"
OUTPUT_STEM="random_block-linear-6x-AB"
LOG_STEM="random_block_linear_6x_AB"
METHOD_LABEL="block-linear-6x-AB"
TOTAL_LAYERS=${TOTAL_LAYERS:-36}

exec env     CONFIG_PATH="${CONFIG_PATH}"     RESULTS_DIR="${RESULTS_DIR}"     RUN_CONFIG_STEM="${RUN_CONFIG_STEM}"     OUTPUT_STEM="${OUTPUT_STEM}"     LOG_STEM="${LOG_STEM}"     METHOD_LABEL="${METHOD_LABEL}"     TOTAL_LAYERS="${TOTAL_LAYERS}"     "${SCRIPT_DIR}/_run_random_baseline_common.sh"
