#!/usr/bin/env bash
# Run the smoke checks, the category bench and the long-read probe against a running endpoint.
# Env: LANE_URL (default http://127.0.0.1:$PORT), PER_CAT (default 5), TAG (default run1),
#      LONG_TARGETS (default "8000 32000 64000 118000"), WORDS (word list for long_read.py).
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/common.sh"
cd "$REPO_ROOT"
BASE=${LANE_URL:-http://127.0.0.1:$PORT}
PER_CAT=${PER_CAT:-5}
TAG=${TAG:-run1}

echo "== smoke checks against $BASE =="
python3 scripts/check.py --base "$BASE" --model "$SERVED_NAME"

echo "== bench_categories (thinking off, per-cat $PER_CAT, tag $TAG) =="
python3 scripts/bench_categories.py "$BASE" "$SERVED_NAME" tp2 --thinking off --per-cat "$PER_CAT" --tag "$TAG"

echo "== long_read =="
WORDS=${WORDS:-/usr/share/dict/words}
if [ -r "$WORDS" ]; then
  WORDS="$WORDS" MODEL="$SERVED_NAME" \
    python3 scripts/long_read.py "$BASE" ${LONG_TARGETS:-8000 32000 64000 118000}
else
  echo "SKIP long_read: word list $WORDS not readable (install wamerican or set WORDS)"
fi

echo "verify done; JSON results are in $REPO_ROOT/results"
