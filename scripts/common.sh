#!/usr/bin/env bash
# Shared settings and helpers for the two-Spark TP2 recipe. Sourced, not run.
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENV_FILE=${ENV_FILE:-$REPO_ROOT/local.env}
if [ -f "$ENV_FILE" ]; then
  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

WORKER_HOST=${WORKER_HOST:-}
MODEL_DIR=${MODEL_DIR:-$HOME/models/Hy4.1-flash-NVFP4-FP8Engram}
CACHE_DIR=${CACHE_DIR:-$HOME/.cache/hy41-flash-tp2}
CONTAINER=${CONTAINER:-hy41-flash-tp2}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
MASTER_PORT=${MASTER_PORT:-29501}
MEMORY_LIMIT=${MEMORY_LIMIT:-112g}
SERVED_NAME=${SERVED_NAME:-hy4.1-flash}

# Pinned engine image (arm64 GB10 build of vLLM's hy41-flash image; same digest as the tag's arm64 manifest).
IMAGE=${IMAGE:-vllm/vllm-openai:hy41-flash-arm64-cu130@sha256:bb5faa640fc35eaa108c1bf49c93d78a22e5274ff71e926c8e10bf93a9fac0a1}

# Pinned checkpoint: RadixArk NVFP4 experts, BF16 dense/attention/shared experts/Engram.
HF_REPO=${HF_REPO:-RadixArk/Hy4.1-flash-NVFP4}
HF_REV=${HF_REV:-1e84bce5843fd80cb48d9bc0c8cfe9bc1b543be9}
if [ -z "${TABLE_SHARDS+x}" ]; then
  TABLE_SHARDS=(
    model-00001-of-00028.safetensors
    model-00004-of-00028.safetensors
    model-00007-of-00028.safetensors
    model-00009-of-00028.safetensors
  )
fi

# Serving shape (first-boot profile; see README "Knobs" before changing).
MAX_MODEL_LEN=${MAX_MODEL_LEN:-262144}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-4}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-4096}
KV_CACHE_MEMORY=${KV_CACHE_MEMORY:-12G}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.85}
DRAFT_TOKENS=${DRAFT_TOKENS:-3}
EXTRA_ARGS=${EXTRA_ARGS:-}

# Preparation controls.
RESERVE_GB=${RESERVE_GB:-20}
LIMIT_RATE=${LIMIT_RATE:-}
ROWS_PER_CHUNK=${ROWS_PER_CHUNK:-4000000}

die() { echo "ERROR: $*" >&2; exit 1; }
size_of() { stat -c %s "$1" 2>/dev/null || echo 0; }
free_bytes() { df --output=avail -B1 "$1" | tail -1; }
on_worker() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$WORKER_HOST" "$@"; }
