#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
source run/_map_seed_loop.sh

run_map_seeds llama3_8b_ab_linear bayesian configs/map_llm/llama3_8b_ab_linear.json \
    "Starting llama3_8b_ab_linear Bayesian" "$@"
