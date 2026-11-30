#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
COMMON="${SCRIPT_DIR}/../../eval_pareto_test_common.sh"

CASES=$'configs/qwen3_4B/linear_AB.json|results/qwen3_4B_all/linear/AB/qnparego|qwen3_4B linear AB qnparego\nconfigs/qwen3_4B/slerp_AB.json|results/qwen3_4B_all/slerp/AB/qnparego|qwen3_4B slerp AB qnparego\nconfigs/qwen3_4B/ties_AB.json|results/qwen3_4B_all/ties/AB/qnparego|qwen3_4B ties AB qnparego\nconfigs/qwen3_4B/block_linear_2x_AB.json|results/qwen3_4B_all/block_linear_2x/AB/qnparego|qwen3_4B block-linear-2x AB qnparego\nconfigs/qwen3_4B/block_linear_4x_AB.json|results/qwen3_4B_all/block_linear_4x/AB/qnparego|qwen3_4B block-linear-4x AB qnparego\nconfigs/qwen3_4B/block_linear_6x_AB.json|results/qwen3_4B_all/block_linear_6x/AB/qnparego|qwen3_4B block-linear-6x AB qnparego'

exec env CASES="${CASES}" "${COMMON}"
