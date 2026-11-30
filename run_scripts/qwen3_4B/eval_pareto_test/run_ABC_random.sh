#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
COMMON="${SCRIPT_DIR}/../../eval_pareto_test_common.sh"

CASES=$'configs/qwen3_4B/ABC/linear_ABC.json|results/qwen3_4B_all/linear_3way/ABC/random|qwen3_4B linear ABC random\nconfigs/qwen3_4B/ABC/ties_ABC.json|results/qwen3_4B_all/ties_3way/ABC/random|qwen3_4B ties ABC random\nconfigs/qwen3_4B/ABC/block_linear_4x_ABC.json|results/qwen3_4B_all/block_linear_4x_3way/ABC/random|qwen3_4B block-linear-4x ABC random'

RUN_TAG=${RUN_TAG:-qwen3_4B_ABC_random_s${SEED:-42}_n${SEED_COUNT:-10}_pid$$}
DEFAULT_HF_METRICS_CACHE="/root/.cache/huggingface/metrics/${RUN_TAG}"
mkdir -p "${HF_METRICS_CACHE:-${DEFAULT_HF_METRICS_CACHE}}"

exec env \
    CASES="${CASES}" \
    HF_METRICS_CACHE="${HF_METRICS_CACHE:-${DEFAULT_HF_METRICS_CACHE}}" \
    PARETO_TEST_REQUIRE_FULL_SOURCE="${PARETO_TEST_REQUIRE_FULL_SOURCE:-true}" \
    PARETO_TEST_SKIP_COMPLETED="${PARETO_TEST_SKIP_COMPLETED:-true}" \
    "${COMMON}"
