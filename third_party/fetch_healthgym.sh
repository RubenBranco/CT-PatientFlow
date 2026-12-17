#!/usr/bin/env bash
# Fetches Health Gym (Kuo et al., Sci Data 2022) at the commit the Health Gym baseline
# was ported from, into third_party/Health_Gym_AI (git-ignored). Only the tests read
# it: tests/test_healthgym.py compares ct_patientflow/healthgym_v1.py with the cells
# of its notebook. Running it again checks the clone.
#
# Usage: bash third_party/fetch_healthgym.sh [destination]
set -euo pipefail

URL="https://github.com/NicKuo-ResearchStuff/Health_Gym_AI.git"
COMMIT="c538dc92909623b78c6c3a570baa71836148abf5"
DEST="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/Health_Gym_AI}"

if [ ! -d "$DEST/.git" ]; then
    git clone --quiet "$URL" "$DEST"
fi
git -C "$DEST" checkout --quiet --detach "$COMMIT"
if [ -n "$(git -C "$DEST" status --porcelain --untracked-files=no)" ]; then
    echo "Health Gym clone in $DEST has local changes; remove it and fetch again" >&2
    exit 1
fi
echo "Health Gym at $COMMIT in $DEST"
