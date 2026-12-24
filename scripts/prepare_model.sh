#!/usr/bin/env bash
# Prepare the NVFP4 + FP8-Engram model directory on THIS node (run it on the head, then sync_to_worker.sh).
#   1. download every file of RadixArk/Hy4.1-flash-NVFP4 except the four BF16 Engram table shards (~100.3 GB)
#   2. stream each BF16 table shard from Hugging Face straight to FP8 rows + one BF16 row scale (no BF16 staging)
#   3. update model.safetensors.index.json (scale keys, total_size), config.json (engram_fp8_embedding), chat template
# Safe to run again: downloads and conversions resume.
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/common.sh"

mkdir -p "$MODEL_DIR"
cd "$MODEL_DIR"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image not pulled: $IMAGE (pull it first)"
command -v python3 >/dev/null || die "python3 missing"

echo "== 1/3 download non-table files from $HF_REPO @ $HF_REV =="
B="https://huggingface.co/$HF_REPO/resolve/$HF_REV"
TMP_TREE=$(mktemp)
curl -sfL --retry 6 --retry-all-errors "https://huggingface.co/api/models/$HF_REPO/tree/$HF_REV?recursive=true" -o "$TMP_TREE" \
  || die "cannot list $HF_REPO"
FILES_TXT=$(mktemp)
python3 - "$TMP_TREE" "${TABLE_SHARDS[@]}" > "$FILES_TXT" <<'PY'
import json, sys
skip = set(sys.argv[2:])
for x in json.load(open(sys.argv[1])):
    if x.get("type") == "file" and x["path"] not in skip:
        print(x["size"], x["path"])
PY
RATE=()
[ -n "$LIMIT_RATE" ] && RATE=(--limit-rate "$LIMIT_RATE")
while read -r s f; do
  [ -n "$s" ] || continue
  if [ "$(size_of "$f")" = "$s" ]; then continue; fi
  have=$(free_bytes .)
  if [ $(( have - s + $(size_of "$f.part") )) -lt $(( RESERVE_GB * 1000000000 )) ]; then
    die "low disk space before $f: $(( have / 1000000000 )) GB free, need $(( s / 1000000000 )) GB + ${RESERVE_GB} GB reserve"
  fi
  mkdir -p "$(dirname "$f")"
  for t in 1 2 3 4 5 6; do
    curl -sfL -C - "${RATE[@]}" --retry 5 --retry-all-errors -o "$f.part" "$B/$f" || true
    [ "$(size_of "$f.part")" = "$s" ] && break
    sleep 10
  done
  [ "$(size_of "$f.part")" = "$s" ] || die "download failed: $f"
  mv "$f.part" "$f"
  sync "$f"
  dd if="$f" iflag=nocache count=0 status=none 2>/dev/null || true
  echo "$(date +%T) ok $f"
done < "$FILES_TXT"
rm -f "$TMP_TREE" "$FILES_TXT"

echo "== 2/3 stream-convert the four BF16 Engram table shards to FP8 =="
for f in "${TABLE_SHARDS[@]}"; do
  if [ -e "$MODEL_DIR/$f" ]; then
    # A converted shard is about half the BF16 size; detect it by its header.
    if python3 - "$MODEL_DIR/$f" <<'PY'
import json, struct, sys
with open(sys.argv[1], "rb") as fh:
    n = struct.unpack("<Q", fh.read(8))[0]
    h = json.loads(fh.read(n))
keys = [v.get("dtype") for k, v in h.items() if k != "__metadata__"]
sys.exit(0 if "F8_E4M3" in keys else 1)
PY
    then
      echo "already converted: $f"
      continue
    fi
    die "$MODEL_DIR/$f exists but is not an FP8-converted table (original BF16 shard?). Move it away and rerun."
  fi
  docker run --rm --user "$(id -u):$(id -g)" --entrypoint python3 \
    -e LIMIT_RATE="$LIMIT_RATE" -e ROWS_PER_CHUNK="$ROWS_PER_CHUNK" \
    -v "$REPO_ROOT/scripts":/w:ro -v "$MODEL_DIR":/m "$IMAGE" \
    /w/convert_engram_shard.py "https://huggingface.co/$HF_REPO/resolve/$HF_REV" "$f" /m
done

echo "== 3/3 finalize index, config and chat template =="
python3 "$REPO_ROOT/scripts/finalize_model.py" "$MODEL_DIR" "${TABLE_SHARDS[@]}"

echo
echo "done. Next: copy this directory to the worker with scripts/sync_to_worker.sh (or run this script there)."
