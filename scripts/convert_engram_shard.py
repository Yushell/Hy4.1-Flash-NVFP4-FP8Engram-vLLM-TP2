#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Adapted from to_fp8.py in tonyd2wild/Hy4.1-Flash-NVFP4-DGX-Spark (Apache-2.0):
# streams one BF16 Engram table shard from Hugging Face straight to FP8 rows + one BF16 row scale,
# with no BF16 staging file. value ~= weight * weight_scale_inv (vLLM lookup_norm: x = fp8 * scale).
"""Stream one BF16 Engram table shard from Hugging Face to an FP8 safetensors shard.

usage: convert_engram_shard.py BASE_URL SHARD OUT_DIR
  BASE_URL  e.g. https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4/resolve/<rev>
  SHARD     the shard file name, e.g. model-00009-of-00028.safetensors
  OUT_DIR   model directory to write OUT_DIR/SHARD into (resumes from SHARD.part + SHARD.part.pos)
Env: ROWS_PER_CHUNK (default 4000000), LIMIT_RATE (optional curl cap, e.g. 90M).
"""
import json
import os
import struct
import subprocess
import sys
import time

import torch

if len(sys.argv) != 4:
    sys.exit(__doc__)
base_url, shard, out = sys.argv[1:4]
U = f"{base_url}/{shard}"
RATE = ["--limit-rate", os.environ["LIMIT_RATE"]] if os.environ.get("LIMIT_RATE") else []


def rng(a, b):
    return subprocess.run(
        ["curl", "-sfL", "--retry", "9", "--retry-all-errors", *RATE, "-r", f"{a}-{b}", U],
        capture_output=True, check=True,
    ).stdout


n = struct.unpack("<Q", rng(0, 7))[0]
h = json.loads(rng(8, 7 + n))
h.pop("__metadata__", None)
assert len(h) == 1, f"expected one tensor in the shard, got {len(h)}"
(k, v), = h.items()
assert v["dtype"] == "BF16" and k.endswith("embedding.weight"), (k, v)
R, D = v["shape"]

hd = {
    k: {"dtype": "F8_E4M3", "shape": [R, D], "data_offsets": [0, R * D]},
    k + "_scale_inv": {"dtype": "BF16", "shape": [R], "data_offsets": [R * D, R * D + 2 * R]},
}
j = json.dumps(hd).encode()
j += b" " * (-(8 + len(j)) % 4096)
base = 8 + len(j)

dst = os.path.join(out, shard)
tmp = dst + ".part"
st = tmp + ".pos"
i = int(open(st).read() or 0) if os.path.exists(st) and os.path.exists(tmp) else 0
f = os.open(tmp, os.O_CREAT | os.O_RDWR, 0o644)
os.ftruncate(f, base + R * D + 2 * R)
os.pwrite(f, struct.pack("<Q", len(j)) + j, 0)

C = int(os.environ.get("ROWS_PER_CHUNK", "4000000"))
worst = 0.0
while i < R:
    m = min(C, R - i)
    o = 8 + n + i * D * 2
    b = rng(o, o + m * D * 2 - 1)
    assert len(b) == m * D * 2, (len(b), m * D * 2)
    x = torch.frombuffer(bytearray(b), dtype=torch.bfloat16).reshape(m, D).float()
    s = (x.abs().amax(1) / 448.0).clamp_min(1e-30).to(torch.bfloat16)  # 448 = E4M3 max
    q = (x / s.float()[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    r = q.float() * s.float()[:, None]
    e = ((r - x).norm() / x.norm()).item()
    worst = max(worst, e)
    assert torch.isfinite(r).all() and e < 0.05, e
    os.pwrite(f, q.view(torch.uint8).numpy().tobytes(), base + i * D)
    os.pwrite(f, s.view(torch.uint8).numpy().tobytes(), base + R * D + i * 2)
    i += m
    os.fsync(f)
    os.posix_fadvise(f, 0, 0, os.POSIX_FADV_DONTNEED)
    with open(st, "w") as p:
        p.write(str(i))
    print(time.strftime("%T"), shard, i, "/", R, f"rel err {e:.4f}", flush=True)

os.close(f)
if os.path.exists(st):
    os.remove(st)
os.rename(tmp, dst)
print("DONE", shard, "rows", R, "dim", D, "worst rel err", f"{worst:.4f}", flush=True)
