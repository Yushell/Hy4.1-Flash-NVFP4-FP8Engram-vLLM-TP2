#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Finalize the converted model directory for vLLM's HYV4Flash loader.

  - add <table>_scale_inv entries to model.safetensors.index.json (same shard), recompute metadata.total_size
  - set engram_fp8_embedding = true in config.json (top-level and/or text_config, where present)
  - patch chat_template.jinja so reasoning_effort none/minimal/low -> no_think and medium/xhigh/max -> high
    (mapping line from tonyd2wild/Hy4.1-Flash-NVFP4-DGX-Spark patches/apply.py, Apache-2.0)
usage: finalize_model.py MODEL_DIR SHARD [SHARD ...]
Safe to run repeatedly.
"""
import json
import os
import shutil
import struct
import sys

TEMPLATE_PREFIX = (
    "{%- if reasoning_effort is defined and reasoning_effort in ['none','minimal','low'] %}"
    "{%- set reasoning_effort = 'no_think' %}"
    "{%- elif reasoning_effort is defined and reasoning_effort in ['medium','xhigh','max'] %}"
    "{%- set reasoning_effort = 'high' %}{%- endif %}\n"
)


def die(msg):
    sys.exit(f"ERROR: {msg}")


def read_safetensors_header(path):
    with open(path, "rb") as fh:
        raw = fh.read(8)
        if len(raw) != 8:
            die(f"short file: {path}")
        n = struct.unpack("<Q", raw)[0]
        if n > 200 * 1024 * 1024:
            die(f"unreasonable header size {n} in {path}")
        return json.loads(fh.read(n))


def backup_once(path):
    b = path + ".orig"
    if os.path.exists(path) and not os.path.exists(b):
        shutil.copy2(path, b)


def main():
    if len(sys.argv) < 3:
        die(__doc__)
    model_dir, shards = sys.argv[1], sys.argv[2:]
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    cfg_path = os.path.join(model_dir, "config.json")
    tpl_path = os.path.join(model_dir, "chat_template.jinja")
    for p in (idx_path, cfg_path, tpl_path):
        if not os.path.exists(p):
            die(f"missing {p}; run prepare_model.sh on the complete model directory")

    # --- index: add scale keys, recompute total_size from headers ---
    index = json.load(open(idx_path))
    wm = index["weight_map"]
    table_keys = sorted(k for k in wm if k.endswith("multi_head_embedding.embedding.weight"))
    if len(table_keys) != 4:
        die(f"expected 4 Engram table keys in the index, found {len(table_keys)}: {table_keys}")
    changed = []
    for k in table_keys:
        shard = wm[k]
        if shard not in shards:
            die(f"{k} maps to unexpected shard {shard} (expected one of {shards})")
        sk = k + "_scale_inv"
        if wm.get(sk) != shard:
            wm[sk] = shard
            changed.append(sk)
    # header-level verification of the 4 converted shards
    total = 0
    shard_files = sorted(set(wm.values()))
    for s in shard_files:
        p = os.path.join(model_dir, s)
        if not os.path.exists(p):
            die(f"missing shard file {p}")
        hdr = read_safetensors_header(p)
        hdr.pop("__metadata__", None)
        end = 0
        for name, meta in hdr.items():
            end = max(end, meta["data_offsets"][1])
        total += end
    for k in table_keys:
        p = os.path.join(model_dir, wm[k])
        hdr = read_safetensors_header(p)
        hdr.pop("__metadata__", None)
        if hdr.get(k, {}).get("dtype") != "F8_E4M3":
            die(f"{p}: {k} is not F8_E4M3 (still BF16?)")
        if hdr.get(k + "_scale_inv", {}).get("dtype") != "BF16":
            die(f"{p}: {k}_scale_inv missing or not BF16")
    backup_once(idx_path)
    index.setdefault("metadata", {})["total_size"] = total
    with open(idx_path, "w") as f:
        json.dump(index, f, separators=(",", ":"))
    print(f"index: +{len(changed)} scale_inv keys, total_size {total} bytes ({total / 2**30:.1f} GiB)")

    # --- config: engram_fp8_embedding true ---
    cfg = json.load(open(cfg_path))
    hits = []
    if isinstance(cfg.get("text_config"), dict) and "engram_fp8_embedding" in cfg["text_config"]:
        cfg["text_config"]["engram_fp8_embedding"] = True
        hits.append("text_config")
    if "engram_fp8_embedding" in cfg:
        cfg["engram_fp8_embedding"] = True
        hits.append("top-level")
    if not hits:
        cfg["engram_fp8_embedding"] = True
        hits.append("top-level (added)")
    backup_once(cfg_path)
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    print("config: engram_fp8_embedding = true in", ", ".join(hits))

    # --- chat template: reasoning_effort alias line ---
    t = open(tpl_path, encoding="utf-8").read()
    if t.startswith(TEMPLATE_PREFIX):
        print("chat_template: already patched")
    elif "reasoning_effort not in ['no_think', 'high']" in t:
        backup_once(tpl_path)
        with open(tpl_path, "w", encoding="utf-8") as f:
            f.write(TEMPLATE_PREFIX + t)
        print("chat_template: patched (reasoning_effort aliases; original kept as chat_template.jinja.orig)")
    else:
        print("chat_template: WARNING: expected marker string not found; left unchanged (check template compatibility)")

    print("finalize: OK")


if __name__ == "__main__":
    main()
