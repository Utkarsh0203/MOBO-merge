#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
source run/_map_seed_loop.sh

run_map_seeds qwen3_4b_ab bayesian configs/map_llm/qwen3_4b_ab.json \
    "Starting qwen3_4b_ab Bayesian" "$@"
