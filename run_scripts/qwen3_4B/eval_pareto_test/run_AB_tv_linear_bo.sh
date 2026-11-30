#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
COMMON="${SCRIPT_DIR}/../../eval_pareto_test_common.sh"

CASES='configs/qwen3_4B/tv_linear_AB.json|results/qwen3_4B_all/tv_linear/AB/bo|qwen3_4B tv-linear AB bo'

# Seeds 42-44 in one pass. The driver skips a seed whose source CSV is absent
# or short of n_init + n_iter rows, and one whose test CSV is already complete.
exec env \
    CASES="${CASES}" \
    SEED="${SEED:-42}" \
    SEED_COUNT="${SEED_COUNT:-3}" \
    PARETO_TEST_REQUIRE_FULL_SOURCE="${PARETO_TEST_REQUIRE_FULL_SOURCE:-true}" \
    PARETO_TEST_SKIP_COMPLETED="${PARETO_TEST_SKIP_COMPLETED:-true}" \
    "${COMMON}"
