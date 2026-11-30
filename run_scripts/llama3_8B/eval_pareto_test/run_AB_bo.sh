#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
COMMON="${SCRIPT_DIR}/../../eval_pareto_test_common.sh"

CASES=$'configs/llama3_8B/linear_AB.json|results/llama3_8B_all/linear/AB/bo|llama3_8B linear AB bo\nconfigs/llama3_8B/ties_AB.json|results/llama3_8B_all/ties/AB/bo|llama3_8B ties AB bo\nconfigs/llama3_8B/block_linear_4x_AB.json|results/llama3_8B_all/block_linear_4x/AB/bo|llama3_8B block-linear-4x AB bo'

exec env \
    CASES="${CASES}" \
    PARETO_TEST_REQUIRE_FULL_SOURCE="${PARETO_TEST_REQUIRE_FULL_SOURCE:-true}" \
    PARETO_TEST_SKIP_COMPLETED="${PARETO_TEST_SKIP_COMPLETED:-true}" \
    "${COMMON}"
