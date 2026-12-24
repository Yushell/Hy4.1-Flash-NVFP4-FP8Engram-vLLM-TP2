#!/usr/bin/env bash
# Copy the prepared model directory (165 GB) from this node to the worker over ssh.
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/common.sh"
[ -n "$WORKER_HOST" ] || die "set WORKER_HOST in local.env"
[ -d "$MODEL_DIR" ] || die "no $MODEL_DIR on this node; run prepare_model.sh first"
command -v rsync >/dev/null || die "rsync not installed here"
bytes=$(du -sb "$MODEL_DIR" | awk '{print $1}')
echo "source: $MODEL_DIR ($(( bytes / 1000000000 )) GB)"
on_worker "mkdir -p $(printf '%q' "$MODEL_DIR")"
wfree=$(on_worker "df --output=avail -B1 $(printf '%q' "$MODEL_DIR") | tail -1")
[ -n "$wfree" ] || die "cannot read free space on $WORKER_HOST"
if [ $(( wfree - bytes )) -lt $(( RESERVE_GB * 1000000000 )) ]; then
  die "worker has $(( wfree / 1000000000 )) GB free at $MODEL_DIR; need $(( bytes / 1000000000 )) GB + ${RESERVE_GB} GB reserve"
fi
rsync -a --info=progress2 "$MODEL_DIR/" "$WORKER_HOST:$MODEL_DIR/"
echo "synced to $WORKER_HOST:$MODEL_DIR"
