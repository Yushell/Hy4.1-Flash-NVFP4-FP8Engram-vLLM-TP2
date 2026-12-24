#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Smoke checks for an OpenAI-compatible Hy4.1-flash endpoint (stdlib only).

usage: check.py [--base URL] [--model ID] [--timeout S]
Checks: model listing, thinking off, thinking on, streaming, tool call, image input, context window.
Exit code 0 when every check passes.
"""
import argparse
import base64
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

ap = argparse.ArgumentParser()
ap.add_argument("--base", default=os.environ.get("LANE_URL", "http://127.0.0.1:8000"))
ap.add_argument("--model", default=os.environ.get("MODEL_NAME", ""))
ap.add_argument("--timeout", type=float, default=600.0)
a = ap.parse_args()
BASE = a.base.rstrip("/")
RESULTS = []


def rec(name, ok, detail):
    RESULTS.append((name, ok))
    print(("PASS " if ok else "FAIL ") + name + " - " + detail, flush=True)


def post(payload, timeout=None, stream=False):
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout or a.timeout)


def chat(payload, timeout=None):
    with post(payload, timeout=timeout) as r:
        return json.loads(r.read().decode())


def content_of(resp):
    msg = resp["choices"][0]["message"]
    return (msg.get("content") or ""), (msg.get("reasoning_content") or msg.get("reasoning") or ""), msg


def red_png_b64(w=64, h=64):
    raw = b"".join(b"\x00" + bytes([220, 30, 30]) * w for _ in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode()


# 1. models
model = a.model
try:
    with urllib.request.urlopen(BASE + "/v1/models", timeout=30) as r:
        data = json.loads(r.read().decode())
    ids = [m.get("id") for m in data.get("data", [])]
    rec("models", bool(ids), f"ids={ids}")
    if not model:
        model = ids[0] if ids else ""
    info = next((m for m in data.get("data", []) if m.get("id") == model), {})
    ctx = info.get("context_length") or info.get("max_model_len") or 0
    rec("context", int(ctx or 0) >= 262144, f"served id={model} context_length={ctx}")
except Exception as e:  # noqa: BLE001
    rec("models", False, repr(e))
    print("cannot reach endpoint; stopping", file=sys.stderr)
    sys.exit(1)

base_req = {"model": model, "temperature": 0.0}

# 2. thinking off arithmetic
try:
    r = chat({**base_req, "messages": [{"role": "user", "content": "What is 19 + 23? Answer with only the number."}],
              "reasoning_effort": "none", "max_tokens": 64})
    c, rc, _ = content_of(r)
    rec("thinking_off", "42" in c and not rc, f"content={c.strip()[:40]!r} reasoning_chars={len(rc)}")
except Exception as e:  # noqa: BLE001
    rec("thinking_off", False, repr(e))

# 3. thinking on
try:
    r = chat({**base_req, "messages": [{"role": "user", "content": "What is 17 * 3? Answer briefly."}],
              "reasoning_effort": "high", "max_tokens": 1024})
    c, rc, _ = content_of(r)
    rec("thinking_on", bool(rc) and ("51" in c or "51" in rc),
        f"reasoning_chars={len(rc)} content={c.strip()[:40]!r}")
except Exception as e:  # noqa: BLE001
    rec("thinking_on", False, repr(e))

# 4. streaming
try:
    payload = {**base_req, "messages": [{"role": "user", "content": "Count from 1 to 10, separated by spaces."}],
               "reasoning_effort": "none", "max_tokens": 64, "stream": True,
               "stream_options": {"include_usage": True}}
    chunks = out = ""
    t0 = time.time()
    with post(payload, timeout=120) as r:
        for line in r:
            if not line.startswith(b"data: {"):
                continue
            d = json.loads(line[6:].decode())
            for ch in d.get("choices", []):
                s = ch.get("delta", {}).get("content") or ""
                if s:
                    chunks += s
    ttft = None
    rec("streaming", bool(chunks.strip()), f"chunks_text={chunks.strip()[:40]!r} wall={time.time() - t0:.2f}s")
except Exception as e:  # noqa: BLE001
    rec("streaming", False, repr(e))

# 5. tool call
try:
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    r = chat({**base_req, "messages": [{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
              "reasoning_effort": "none", "max_tokens": 256, "tools": tools})
    msg = r["choices"][0]["message"]
    tc = msg.get("tool_calls") or []
    ok = bool(tc) and tc[0].get("function", {}).get("name") == "get_weather" and "Paris" in tc[0]["function"].get("arguments", "")
    rec("tool_call", ok, f"tool_calls={json.dumps(tc)[:160]}")
except Exception as e:  # noqa: BLE001
    rec("tool_call", False, repr(e))

# 6. image input
try:
    url = "data:image/png;base64," + red_png_b64()
    r = chat({**base_req, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "What color is this square? Answer with one word."}]}],
        "reasoning_effort": "none", "max_tokens": 32})
    c, _, _ = content_of(r)
    rec("image", "red" in c.lower(), f"content={c.strip()[:40]!r}")
except Exception as e:  # noqa: BLE001
    rec("image", False, repr(e))

fails = [n for n, ok in RESULTS if not ok]
print(f"\n{len(RESULTS) - len(fails)}/{len(RESULTS)} checks passed" + (f"; failed: {fails}" if fails else ""))
sys.exit(1 if fails else 0)
