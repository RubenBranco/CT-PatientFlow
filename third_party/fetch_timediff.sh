#!/usr/bin/env bash
# Fetches TimeDiff (Tian et al., JAMIA 2024) at the commit the TimeDiff baseline was
# built on, into third_party/TimeDiff (git-ignored). Its repository has no licence, so
# nothing of it is copied into ours: ct_patientflow/timediff.py imports from the clone
# and checks the SHA-256 of its core files. Running it again checks the clone.
#
# Usage: bash third_party/fetch_timediff.sh [destination]
set -euo pipefail

URL="https://github.com/MuhangTian/TimeDiff.git"
COMMIT="811e22d06ff521008b43fa80374506921d764c6c"
DEST="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/TimeDiff}"

if [ ! -d "$DEST/.git" ]; then
    git clone --quiet "$URL" "$DEST"
fi
git -C "$DEST" checkout --quiet --detach "$COMMIT"
if [ -n "$(git -C "$DEST" status --porcelain --untracked-files=no)" ]; then
    echo "TimeDiff clone in $DEST has local changes; remove it and fetch again" >&2
    exit 1
fi
echo "TimeDiff at $COMMIT in $DEST"
