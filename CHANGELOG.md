# Changelog

## v0.1.0 (draft, 2026-12-24, not yet measured)

- First write-up of the two-Spark TP2 recipe for Hy4.1-flash: RadixArk NVFP4 checkpoint with the four BF16 Engram
  tables stream-converted to FP8 row-scale format, served by vLLM's hy41-flash arm64 image with TP=2 and expert
  parallel over the QSFP RoCE link.
- Prep tooling: `prepare_model.sh`, `convert_engram_shard.py` (streaming BF16 to FP8, adapted from tonyd2wild's
  `to_fp8.py`), `finalize_model.py` (index scale keys, config flag, chat template mapping), `sync_to_worker.sh`.
- Serve tooling: `start.sh` / `stop.sh` (two-node launcher adapted from atakann's two-Spark vLLM recipe),
  `check.py`, `verify.sh`, and vendored `bench_categories.py` / `long_read.py` from tonyd2wild's one-Spark recipe so
  the published one-Spark rows are directly comparable.
- No measurements yet. The results table and the tested/rejected knob list are filled after the first run.
