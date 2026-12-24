#!/usr/bin/env bash
# Start Hy4.1-flash (RadixArk NVFP4 + FP8 Engram tables) on two GB10 Sparks with vLLM:
# one tensor-parallel rank per Spark, expert parallel on, ranks over the QSFP RoCE link.
# Launcher pattern adapted from atakann/dgx-spark-recipes run-recipe.sh (Apache-2.0).
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/common.sh"

DRY=${DRY_RUN:-0}

# Prints "<netdev> <hca,hca> <ipv4>" for the first Up RoCE link on this node.
link_local() {
  local dev hca ip
  dev=$(ibdev2netdev | awk '/\(Up\)/ { print $5; exit }')
  [ -n "$dev" ] || return 0
  hca=$(ibdev2netdev | awk '/\(Up\)/ { hca = hca (hca ? "," : "") $1 } END { printf "%s", hca }')
  ip=$(ip -4 -o addr show "$dev" | awk '{ split($4, a, "/"); print a[1]; exit }')
  printf '%s %s %s\n' "$dev" "$hca" "$ip"
}

if [ -z "${HEAD_LINK:-}" ]; then
  command -v ibdev2netdev >/dev/null || die "ibdev2netdev not found; set HEAD_LINK='<iface> <hca,hca> <ipv4>'"
  HEAD_LINK=$(link_local || true)
fi
read -r head_if head_hca head_ip <<<"$HEAD_LINK"
if [ -z "${WORKER_LINK:-}" ]; then
  if [ "$DRY" = 1 ]; then
    WORKER_LINK="<worker-if> <worker-hca> <worker-ip>"
  else
    [ -n "$WORKER_HOST" ] || die "set WORKER_HOST in local.env"
    WORKER_LINK=$(on_worker "$(declare -f link_local); link_local" || true)
  fi
fi
read -r worker_if worker_hca worker_ip <<<"$WORKER_LINK"
[ -n "${head_ip:-}" ] || die "no QSFP (RoCE) link IP on this node; check ibdev2netdev"
[ -n "${worker_ip:-}" ] || die "no QSFP (RoCE) link IP on the worker; check ibdev2netdev"

ARGS=(/model --served-model-name "$SERVED_NAME"
  --tensor-parallel-size 2 --enable-expert-parallel --dtype bfloat16
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --kv-cache-memory-bytes "$KV_CACHE_MEMORY" --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --chat-template /model/chat_template.jinja
  --reasoning-parser hy_v4 --tool-call-parser hy_v4 --enable-auto-tool-choice --enable-prompt-tokens-details
  --limit-mm-per-prompt '{"image":1,"video":0}')
if [ "$DRAFT_TOKENS" != 0 ]; then
  ARGS+=(--speculative-config "{\"method\":\"dfly\",\"num_speculative_tokens\":$DRAFT_TOKENS}")
fi
if [ -n "$EXTRA_ARGS" ]; then
  read -r -a _extra <<<"$EXTRA_ARGS"
  ARGS+=("${_extra[@]}")
fi

FLAGS=(--init --name "$CONTAINER" --gpus all --ipc host --network host --shm-size 16g --memory "$MEMORY_LIMIT"
  --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576
  -e NCCL_IB_DISABLE=0 -e NCCL_IGNORE_CPU_AFFINITY=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)

TAIL=(--nnodes 2 --master-addr "$head_ip" --master-port "$MASTER_PORT")

# Patches 0001 and 0002: bound files extracted from the pinned image and patched (see patches/README.md).
PATCH_ARGS=()
if [ -f "$REPO_ROOT/patches/dfly_config.py" ]; then
  PATCH_ARGS+=(-v "$REPO_ROOT/patches/dfly_config.py:/usr/local/lib/python3.12/dist-packages/vllm/models/hy_v4/dfly_config.py:ro")
fi
if [ -f "$REPO_ROOT/patches/hy_v4_reasoning_parser.py" ]; then
  PATCH_ARGS+=(-v "$REPO_ROOT/patches/hy_v4_reasoning_parser.py:/usr/local/lib/python3.12/dist-packages/vllm/reasoning/hy_v4_reasoning_parser.py:ro")
fi
if [ "${#PATCH_ARGS[@]}" -gt 0 ]; then
  PATCH_ARGS+=(-e PYTHONPYCACHEPREFIX=/tmp/pycache)
fi

WORKER_RUN=(docker run -d "${FLAGS[@]}"
  -e NCCL_SOCKET_IFNAME="$worker_if" -e GLOO_SOCKET_IFNAME="$worker_if" -e TP_SOCKET_IFNAME="$worker_if"
  -e NCCL_IB_HCA="$worker_hca"
  -v "$MODEL_DIR:/model:ro" -v "$CACHE_DIR:/cache" -v "$CACHE_DIR/vllm:/root/.cache/vllm" -v "$CACHE_DIR/flashinfer:/root/.cache/flashinfer"
  -e FLASHINFER_WORKSPACE_BASE=/cache -e MAX_JOBS=4
  "${PATCH_ARGS[@]}"
  "$IMAGE" "${ARGS[@]}" "${TAIL[@]}" --node-rank 1 --headless)

HEAD_RUN=(docker run -d "${FLAGS[@]}"
  -e NCCL_SOCKET_IFNAME="$head_if" -e GLOO_SOCKET_IFNAME="$head_if" -e TP_SOCKET_IFNAME="$head_if"
  -e NCCL_IB_HCA="$head_hca"
  -v "$MODEL_DIR:/model:ro" -v "$CACHE_DIR:/cache" -v "$CACHE_DIR/vllm:/root/.cache/vllm" -v "$CACHE_DIR/flashinfer:/root/.cache/flashinfer"
  -e FLASHINFER_WORKSPACE_BASE=/cache -e MAX_JOBS=4
  "${PATCH_ARGS[@]}"
  "$IMAGE" "${ARGS[@]}" "${TAIL[@]}" --node-rank 0 --host "$HOST" --port "$PORT")

if [ "$DRY" = 1 ]; then
  echo "HEAD ($head_if $head_hca $head_ip):"
  printf '  '; printf '%q ' "${HEAD_RUN[@]}"; echo
  echo "WORKER ($worker_if $worker_hca $worker_ip):"
  printf '  '; printf '%q ' "${WORKER_RUN[@]}"; echo
  exit 0
fi

# Preflight: image and model on both nodes, port free, no stale container.
[ -n "$WORKER_HOST" ] || die "set WORKER_HOST in local.env"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image missing on this node: $IMAGE (docker pull first)"
on_worker "docker image inspect $(printf '%q' "$IMAGE") >/dev/null 2>&1" || die "image missing on $WORKER_HOST: $IMAGE"
[ -f "$MODEL_DIR/config.json" ] && [ -f "$MODEL_DIR/chat_template.jinja" ] && [ -f "$MODEL_DIR/model.safetensors.index.json" ] \
  || die "model dir incomplete on this node: $MODEL_DIR (run prepare_model.sh)"
on_worker "test -f $(printf '%q' "$MODEL_DIR/config.json") && test -f $(printf '%q' "$MODEL_DIR/chat_template.jinja") && test -f $(printf '%q' "$MODEL_DIR/model.safetensors.index.json")" \
  || die "model dir incomplete on $WORKER_HOST: $MODEL_DIR (run sync_to_worker.sh)"
if ss -tln 2>/dev/null | grep -q ":$PORT "; then
  die "port $PORT is already in use on this node; stop the other service first"
fi
if docker ps -a --format '{{.Names}}' | grep -qxF "$CONTAINER"; then
  die "container $CONTAINER already exists here; run stop.sh first"
fi
if on_worker "docker ps -a --format '{{.Names}}'" | grep -qxF "$CONTAINER"; then
  die "container $CONTAINER already exists on $WORKER_HOST; run stop.sh first"
fi
avail_gb=$(awk '/MemAvailable/ { printf "%d", $2/1048576 }' /proc/meminfo)
echo "MemAvailable on this node: ${avail_gb} GB (want >= 100 GB before boot; see RUNBOOK.md)"
[ "$avail_gb" -ge 100 ] || die "not enough free memory (${avail_gb} GB): stop the other service and drop caches first"

mkdir -p "$CACHE_DIR" "$CACHE_DIR/vllm" "$CACHE_DIR/flashinfer"
on_worker "mkdir -p $(printf '%q' "$CACHE_DIR") $(printf '%q' "$CACHE_DIR/vllm") $(printf '%q' "$CACHE_DIR/flashinfer")"

echo "starting worker rank on $WORKER_HOST ($worker_ip)"
on_worker "$(printf '%q ' "${WORKER_RUN[@]}")" >/dev/null
echo "starting head rank on $head_ip"
"${HEAD_RUN[@]}" >/dev/null
echo "started $CONTAINER on two Sparks (master $head_ip:$MASTER_PORT) on http://$HOST:$PORT"
echo "logs: docker logs -f $CONTAINER    worker: ssh $WORKER_HOST docker logs -f $CONTAINER"
echo "stop: $REPO_ROOT/scripts/stop.sh"
