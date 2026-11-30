#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

CONFIG_PATH="configs/llama3_8B/ties_AB.json"
RESULTS_DIR="results/llama3_8B_all/ties/AB/random"
RUN_CONFIG_STEM="ties_AB_random"
OUTPUT_STEM="random_ties-AB"
LOG_STEM="random_ties_AB"
METHOD_LABEL="ties-AB"

exec env     SEED="43"     CONFIG_PATH="${CONFIG_PATH}"     RESULTS_DIR="${RESULTS_DIR}"     RUN_CONFIG_STEM="${RUN_CONFIG_STEM}"     OUTPUT_STEM="${OUTPUT_STEM}"     LOG_STEM="${LOG_STEM}"     METHOD_LABEL="${METHOD_LABEL}"     "${SCRIPT_DIR}/_run_random_baseline_common.sh"

