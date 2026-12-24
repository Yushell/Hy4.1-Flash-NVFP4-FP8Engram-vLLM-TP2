#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Vendored from tonyd2wild/Hy4.1-Flash-NVFP4-DGX-Spark eval/long_read.py (Apache-2.0); one edit:
# the served model id comes from the MODEL environment variable (default hy4.1-flash).
"""Long-document reading: random words with one code hidden a third of the way in, then ask for the code.

usage: long_read.py BASE_URL [TARGET_TOKENS ...]     default targets: 8000 32000 64000 118000
Reading speed = prompt tokens / time to first token. Needs a word list (WORDS=/path, default /usr/share/dict/words;
on Ubuntu: sudo apt install wamerican). The real prompt size depends on the word list and is printed.
"""
import json, os, random, sys, time, urllib.request

B = sys.argv[1].rstrip("/"); TARGETS = [int(x) for x in sys.argv[2:]] or [8000, 32000, 64000, 118000]
WORDS = open(os.environ.get("WORDS", "/usr/share/dict/words")).read().split()
CODE = "48-BLUE-917"
for T in TARGETS:
    random.seed(T); body = " ".join(random.choice(WORDS) for _ in range(int(T / 2.6))); i = len(body) // 3
    prompt = body[:i] + f" The secret vault code is {CODE}. " + body[i:] + "\n\nWhat is the secret vault code? Reply with only the code."
    req = {"model": os.environ.get("MODEL", "hy4.1-flash"), "messages": [{"role": "user", "content": prompt}], "max_tokens": 30, "temperature": 0.0,
           "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "none"}
    t = time.time(); first = None; out = ""; usage = {}
    for line in urllib.request.urlopen(urllib.request.Request(B + "/v1/chat/completions", json.dumps(req).encode(), {"Content-Type": "application/json"}), timeout=900):
        if not line.startswith(b"data: {"): continue
        d = json.loads(line[6:]); usage = d.get("usage") or usage
        for c in d.get("choices", []):
            s = c["delta"].get("content") or ""
            if s: first = first or time.time(); out += s
    ttft = (first or time.time()) - t
    print(f"target {T}: {usage['prompt_tokens']} prompt tokens, first token after {ttft:.2f} s, {usage['prompt_tokens'] / ttft:.0f} tok/s reading, code found: {CODE in out}", flush=True)
