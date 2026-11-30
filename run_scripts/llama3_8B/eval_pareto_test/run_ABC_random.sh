#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
COMMON="${SCRIPT_DIR}/../../eval_pareto_test_common.sh"

CASES=$'configs/llama3_8B/ABC/linear_ABC.json|results/llama3_8B_all/linear_3way/ABC/random|llama3_8B linear ABC random\nconfigs/llama3_8B/ABC/ties_ABC.json|results/llama3_8B_all/ties_3way/ABC/random|llama3_8B ties ABC random\nconfigs/llama3_8B/ABC/block_linear_4x_ABC.json|results/llama3_8B_all/block_linear_4x_3way/ABC/random|llama3_8B block-linear-4x ABC random'

exec env \
    CASES="${CASES}" \
    PARETO_TEST_REQUIRE_FULL_SOURCE="${PARETO_TEST_REQUIRE_FULL_SOURCE:-true}" \
    PARETO_TEST_SKIP_COMPLETED="${PARETO_TEST_SKIP_COMPLETED:-true}" \
    "${COMMON}"
