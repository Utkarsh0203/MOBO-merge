#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
COMMON="${SCRIPT_DIR}/../../eval_pareto_test_common.sh"

CASES=$'configs/qwen3_4B/linear_AB.json|results/qwen3_4B_all/linear/AB/bo|qwen3_4B linear AB bo\nconfigs/qwen3_4B/ties_AB.json|results/qwen3_4B_all/ties/AB/bo|qwen3_4B ties AB bo\nconfigs/qwen3_4B/block_linear_4x_AB.json|results/qwen3_4B_all/block_linear_4x/AB/bo|qwen3_4B block-linear-4x AB bo'

exec env \
    CASES="${CASES}" \
    PARETO_TEST_REQUIRE_FULL_SOURCE="${PARETO_TEST_REQUIRE_FULL_SOURCE:-true}" \
    PARETO_TEST_SKIP_COMPLETED="${PARETO_TEST_SKIP_COMPLETED:-true}" \
    "${COMMON}"
