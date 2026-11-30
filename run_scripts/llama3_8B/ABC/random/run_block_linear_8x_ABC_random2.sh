#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

CONFIG_PATH="configs/llama3_8B/ABC/block_linear_8x_ABC.json"
RESULTS_DIR="results/llama3_8B_all/block_linear_8x_3way/ABC/random"
RUN_CONFIG_STEM="block_linear_8x_ABC_random"
OUTPUT_STEM="random_block-linear-8x-ABC"
LOG_STEM="random_block_linear_8x_ABC"
METHOD_LABEL="block-linear-8x-ABC"
BASELINE_RANDOM_SCRIPT="baseline_random_3way.py"
TOTAL_LAYERS=${TOTAL_LAYERS:-32}
SEED=47
SEED_COUNT=5

exec env     CONFIG_PATH="${CONFIG_PATH}"     RESULTS_DIR="${RESULTS_DIR}"     RUN_CONFIG_STEM="${RUN_CONFIG_STEM}"     OUTPUT_STEM="${OUTPUT_STEM}"     LOG_STEM="${LOG_STEM}"     METHOD_LABEL="${METHOD_LABEL}"     BASELINE_RANDOM_SCRIPT="${BASELINE_RANDOM_SCRIPT}"     TOTAL_LAYERS="${TOTAL_LAYERS}"     SEED="${SEED}"     SEED_COUNT="${SEED_COUNT}"     "${SCRIPT_DIR}/../../random_baselines/_run_random_baseline_common.sh"
