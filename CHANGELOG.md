# Changelog

## v1.0.0 (2026-12-24)

First measured release: two GB10 nodes (ASUS GX10, 121.6 GiB usable each, 200 Gb/s RoCE), vLLM
`hy41-flash-arm64-cu130` at digest `sha256:bb5faa64...`, `RadixArk/Hy4.1-flash-NVFP4` @ `1e84bce5` with the four BF16
Engram tables stream-converted to FP8, TP=2 + expert parallel, `--max-model-len 262144`, `--kv-cache-memory-bytes 12G`.

- Bug fixes found on first boot and carried as credited, mounted patches: 0001 (`dfly_config.py`: DFly rejected its
  own BF16 draft under a `modelopt_fp4` target), 0002 (`hy_v4_reasoning_parser.py`: `reasoning_effort: "none"` was
  parsed as thinking mode, leaving `content: null` and dropping tool calls). With both patches: smoke 7/7.
- Measured category medians (thinking off, temp 0, `bench_categories.py`, 40 prompts):
  - `num_speculative_tokens=3`: coding 52.0 / 50.5, reasoning 48.0 / 47.2, JSON 52.9 / 54.5, HTML 50.7 / 54.4,
    prose 27.4 / 26.9, narrative 26.8 / 25.3, summary 38.6 / 40.0, format 42.2 / 50.0 tok/s (two passes).
  - `num_speculative_tokens=7`: coding 58.5, reasoning 60.2, JSON 84.2, HTML 64.5, prose 24.1, narrative 21.6,
    summary 36.8, format 23.3 tok/s (one pass).
  - One-Spark published baseline on the same harness: coding 46.7 / 48.0, reasoning 44.4 / 45.0, JSON 50.2 / 50.0,
    HTML 53.3 / 51.6, prose 24.8 / 24.4, narrative 24.4 / 23.7, summary 41.9 / 41.4, format 26.8 / 33.4 tok/s.
- Prompt reading: 7,163 / 28,497 / 56,970 / 105,321-token prompts at 1,933 / 2,327 / 2,634 / 2,603 tok/s, hidden code
  found at all four depths (one-Spark baseline 1,328 / 1,302 / 1,330 / 1,306).
- Boot 4 to 7 minutes; `MemAvailable` after load 11 GiB (rank 0) / 14 GiB (rank 1); 49 GB free disk per node with
  the 154 GiB model directory and the image.
- Tuned: DRAFT=7 wins structured and reasoning rows but loses prose/narrative/format, so 3 stays default.
  `--enable-expert-parallel` and an explicit `KV_CACHE_MEMORY` are required (without EP each Spark holds all 512
  experts; utilization auto-sizing ignores host-pinned Engram on unified memory).
- Not measured: 1M context, >=131K needle, multi-stream, video/multi-image, soak, DRAFT 0 and 5, 524K/1M profiles,
  quality panel against other packs.

## v0.1.0 (draft, 2026-12-24, not yet measured)

- First write-up: RadixArk NVFP4 checkpoint with the four BF16 Engram tables stream-converted to FP8 row-scale format,
  vLLM's hy41-flash arm64 image, TP=2 and expert parallel over the QSFP RoCE link.
- Prep tooling: `prepare_model.sh`, `convert_engram_shard.py` (streaming BF16 to FP8, adapted from tonyd2wild's
  `to_fp8.py`), `finalize_model.py`, `sync_to_worker.sh`; serve tooling: `start.sh` / `stop.sh` (launcher adapted
  from atakann's two-Spark vLLM recipe), `check.py`, `verify.sh`, and vendored `bench_categories.py` /
  `long_read.py` from tonyd2wild's one-Spark recipe.
