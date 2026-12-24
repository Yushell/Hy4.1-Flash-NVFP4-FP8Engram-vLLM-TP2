#!/usr/bin/env bash
# Stop the two-Spark vLLM containers (head and worker).
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/common.sh"
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
if [ -n "$WORKER_HOST" ]; then
  on_worker "docker rm -f $(printf '%q' "$CONTAINER")" >/dev/null 2>&1 || true
fi
echo "removed $CONTAINER here${WORKER_HOST:+ and on $WORKER_HOST}"
