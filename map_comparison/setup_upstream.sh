#!/usr/bin/env bash
# Fetch the original MAP code (https://github.com/luli-git/MAP) at the commit
# the paper's runs used, and link the three files this baseline imports.
# The upstream files are not part of this repository due to no license being available.
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
MAP_UPSTREAM="${MAP_UPSTREAM:-$HERE/external/MAP}"
MAP_URL="${MAP_URL:-https://github.com/luli-git/MAP.git}"
MAP_COMMIT="7d871dc5c415fd5fc6cdf6a73cb22d8097a37ab5"

if [[ ! -d "$MAP_UPSTREAM/.git" ]]; then
    git clone "$MAP_URL" "$MAP_UPSTREAM"
fi
git -C "$MAP_UPSTREAM" checkout --quiet "$MAP_COMMIT"

for name in MAP.py utils.py Sampling.py; do
    ln -sfn "$MAP_UPSTREAM/$name" "$HERE/$name"
done
echo "Linked MAP.py, utils.py and Sampling.py from $MAP_UPSTREAM ($MAP_COMMIT)"
