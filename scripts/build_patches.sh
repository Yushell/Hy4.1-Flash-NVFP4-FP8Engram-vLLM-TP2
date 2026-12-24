#!/usr/bin/env bash
# Extract the pinned image's patched files and apply patches 0001 and 0002.
# Run on each node (idempotent). Produces patches/dfly_config.py and patches/hy_v4_reasoning_parser.py,
# which start.sh bind-mounts read-only into both containers.
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/common.sh"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image not pulled: $IMAGE"
mkdir -p "$REPO_ROOT/patches"

VLLM=/usr/local/lib/python3.12/dist-packages/vllm
extract() {  # extract <image path> <output>
  docker run --rm --entrypoint cat "$IMAGE" "$1" > "$2.tmp"
}

# --- 0001: vllm/models/hy_v4/dfly_config.py ---
extract "$VLLM/models/hy_v4/dfly_config.py" "$REPO_ROOT/patches/dfly_config.py"
python3 - "$REPO_ROOT/patches/dfly_config.py.tmp" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
old = '''        elif target.quantization == "modelopt_fp4":
            # ModelOpt NVFP4 target; its exclude list keeps the draft layers BF16
            pass
'''
new = '''        elif target.quantization == "modelopt_fp4":
            # ModelOpt NVFP4 target; its exclude list keeps the draft layers BF16
            draft.quantization = None
            for c in (draft.hf_config, draft.hf_text_config):
                if getattr(c, 'quantization_config', None) is not None:
                    c.quantization_config = None
'''
if new in s:
    pass
elif old in s:
    s = s.replace(old, new, 1)
else:
    sys.exit("0001: anchor not found in dfly_config.py (wrong image?)")
open(p, "w").write(s)
PY
python3 -m py_compile "$REPO_ROOT/patches/dfly_config.py.tmp"
mv "$REPO_ROOT/patches/dfly_config.py.tmp" "$REPO_ROOT/patches/dfly_config.py"

# --- 0002: vllm/reasoning/hy_v4_reasoning_parser.py ---
extract "$VLLM/reasoning/hy_v4_reasoning_parser.py" "$REPO_ROOT/patches/hy_v4_reasoning_parser.py"
python3 - "$REPO_ROOT/patches/hy_v4_reasoning_parser.py.tmp" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
old = '''        logger.debug("reasoning_effort for choosing parser: %s", reasoning_effort)
        thinking = reasoning_effort != "no_think"
'''
new = '''        logger.debug("reasoning_effort for choosing parser: %s", reasoning_effort)
        # Same rule as the chat template: none/minimal/low and enable_thinking=false select no_think.
        thinking = (
            reasoning_effort not in ("no_think", "none", "minimal", "low")
            and chat_kwargs.get("enable_thinking") is not False
        )
'''
if new in s:
    pass
elif old in s:
    s = s.replace(old, new, 1)
else:
    sys.exit("0002: anchor not found in hy_v4_reasoning_parser.py (wrong image?)")
open(p, "w").write(s)
PY
python3 -m py_compile "$REPO_ROOT/patches/hy_v4_reasoning_parser.py.tmp"
mv "$REPO_ROOT/patches/hy_v4_reasoning_parser.py.tmp" "$REPO_ROOT/patches/hy_v4_reasoning_parser.py"

echo "built patches in $REPO_ROOT/patches:"
grep -n "draft.quantization = None" "$REPO_ROOT/patches/dfly_config.py" | head -1
grep -n 'reasoning_effort not in ("no_think"' "$REPO_ROOT/patches/hy_v4_reasoning_parser.py" | head -1
