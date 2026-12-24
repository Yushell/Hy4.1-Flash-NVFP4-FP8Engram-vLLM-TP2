# Hy4.1-Flash · NVFP4 + FP8 Engram · vLLM TP2 (2x GB10)

A two-Spark serving recipe for **Tencent Hy4.1-flash** (220B total, 12B active, 1M native context, multimodal) that
splits the model across two GB10 nodes at tensor-parallel 2 with expert parallel, using the
[RadixArk NVFP4 checkpoint](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4) with its four BF16 Engram tables
converted to FP8 row-scale format.

**Measured 2026-12-24 on two GB10 nodes (ASUS GX10, 128 GB unified memory each, 200 Gb/s RoCE).** The build boots in
4 to 7 minutes, passes 7/7 smoke checks (content, thinking on/off, streaming, tool call, image, context), reads long
prompts **1.5 to 2.0x faster than the one-Spark recipe**, and at `num_speculative_tokens=7` reaches **JSON 84.2,
reasoning 60.2, coding 58.5, HTML 64.5 tok/s** against the one-Spark recipe's 50.2 / 44.4 / 46.7 / 53.3. Prose is
level (24.1 vs 24.8 tok/s). Single-stream decode stays close to one Spark because this recipe keeps the BF16
attention and dense layers for quality and pays MoE all-to-all over the link; prompt reading and JSON-style drafting
are where TP=2 wins. Full rows below.

**Weights are not hosted here.** The engine image is public and pinned by digest; the model directory is rebuilt by
`scripts/prepare_model.sh` from the pinned Hugging Face revision.

## Credits and attributions

- **The model, its Engram architecture and DFly2.1 drafter**: Tencent Hunyuan (Hy team),
  [tencent/Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) and
  [tencent/Hy4.1-flash-INT4](https://huggingface.co/tencent/Hy4.1-flash-INT4), under the
  [Tencent Hy License 1.0](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE).
- **The NVFP4 checkpoint**: [RadixArk](https://huggingface.co/RadixArk),
  [RadixArk/Hy4.1-flash-NVFP4](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4), quantized with
  [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) v0.49.0 (NVFP4 W4A4 routed experts with
  calibrated activation scales; attention, shared experts, dense layer, Engram tables, vision and drafter stay BF16).
- **The engine**: [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0), image
  `vllm/vllm-openai:hy41-flash-arm64-cu130` pinned at digest
  `sha256:bb5faa640fc35eaa108c1bf49c93d78a22e5274ff71e926c8e10bf93a9fac0a1` (vLLM `0.1.dev28226+gfb3ddf7fb`,
  torch 2.14.0+cu130, FlashInfer 0.7.7). Hy4.1 support landed in
  [PR #77374](https://github.com/vllm-project/vllm/pull/77374); vLLM's `FlashEngram` shards Engram hash heads across
  TP ranks (`head_range(sizes, tp, rank)` in
  [`engram.py`](https://github.com/vllm-project/vllm/blob/main/vllm/models/hy_v4_flash/common/engram.py)).
- **The one-Spark recipe this builds on**: [tonyd2wild/Hy4.1-Flash-NVFP4-DGX-Spark](https://github.com/tonyd2wild/Hy4.1-Flash-NVFP4-DGX-Spark)
  (Apache-2.0), by Tech2wild. This repo reuses its streaming FP8 Engram conversion (`scripts/to_fp8.py`), its
  chat-template `reasoning_effort` alias line (`patches/apply.py`), its patch 0001
  (`vllm/models/hy_v4/dfly_config.py`), and vendors its
  [`bench_categories.py`](https://github.com/tonyd2wild/Hy4.1-Flash-NVFP4-DGX-Spark/blob/main/eval/bench_categories.py)
  and [`long_read.py`](https://github.com/tonyd2wild/Hy4.1-Flash-NVFP4-DGX-Spark/blob/main/eval/long_read.py) probes
  so its published speeds and the rows here share one harness.
- **The Spark fork**: [sojufx/Hy4.1-flash-NVFP4-DGX-Spark](https://github.com/sojufx/Hy4.1-flash-NVFP4-DGX-Spark)
  (Apache-2.0): its Spark flags (`--moe-backend flashinfer_cutlass`, `--mm-encoder-attn-backend TORCH_SDPA`), its
  vision checks, and patch 0002 (`vllm/reasoning/hy_v4_reasoning_parser.py`, with `"low"` added to match this
  recipe's template aliases).
- **The two-Spark vLLM launcher pattern**: [atakann/dgx-spark-recipes](https://github.com/atakann/dgx-spark-recipes)
  (Apache-2.0), whose `run-recipe.sh` launches one TP rank per Spark over the QSFP link with
  `--tensor-parallel-size 2 --enable-expert-parallel`, `--nnodes 2 --master-addr ... --node-rank ... --headless`,
  `NCCL_IB_HCA`, `GLOO_SOCKET_IFNAME` and a container memory cap. Its Hy4-flash NVFP4 recipe and
  [tedngai/hy4-flash-2x-dgx-spark](https://github.com/tedngai/hy4-flash-2x-dgx-spark) are the measured precedent that
  this launcher shape works on two GB10 Sparks for the Hy4 family.
- **Roofline and topology context**: [cglab-public/warpgrid](https://github.com/cglab-public/warpgrid) PRs #335/#338
  (first working Hy4.1 INT4 TP=2 on two DGX Sparks, 127 GB Engram sharded across TP ranks) and the
  [SGLang Hy4.1-flash cookbook](https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4.1-flash) (checkpoint
  footprints and TP topologies).
- **The chat template**: from [RadixArk/Hy4.1-flash-NVFP4](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4)
  (inherited from Tencent), patched at prepare time with the alias line from tonyd2wild's recipe.

## Design

Why two nodes: the checkpoint does not fit one Spark in its clean form. RadixArk NVFP4 is 227 GB: 100.3 GB of NVFP4
experts plus BF16 dense, attention, shared experts, vision, drafter and four BF16 Engram tables (126.7 GB). The
one-Spark recipe fits by streaming the 127 GB tables from the SSD at every token and re-compressing BF16 dense layers
online (INT4/MXFP8), a second lossy step it measured at 94.0% top-1 agreement and KL 0.078 against its own
pre-compression build.

Two Sparks with TP=2 split both halves: the non-Engram weights 50/50, and vLLM's `FlashEngram` splits the 16 hash
heads per layer 8/8 between ranks, so each rank holds its own shard of the tables (no SSD reads per token) and the
dense layers stay BF16.

| Per-node memory (121.6 GiB usable) | One Spark (published recipe) | Two Sparks, this recipe |
|---|---:|---:|
| Non-Engram weights per rank | 87.6 GiB loaded, after online INT4/MXFP8 dense compression | 46.7 GiB (`RadixArk` as shipped, BF16 dense kept) |
| Engram tables per rank | 64.7 GB FP8 on SSD, rows read per token | 30.1 GiB (FP8 tables, TP-sharded, resident in pinned host memory) |
| KV cache | 14 GiB fixed (1.43M-token pool, 262K per chat) | 12 GiB explicit cap (measured `MemAvailable` 11 GiB rank 0, 14 GiB rank 1 after boot) |
| Weights + KV per rank | ~101.6 GiB | ~88.8 GiB |
| SSD Engram reads | every token | none |

**Measured behavior (2026-12-24):**
- **Prompt reading scales**: 7.2K / 28.5K / 57.0K / 105.3K-token prompts read at 1,933 / 2,327 / 2,634 / 2,603 tok/s
  against the one-Spark recipe's 1,328 / 1,302 / 1,330 / 1,306 tok/s, and the hidden code was found at all four
  depths. Prefill is compute-bound, so the second Spark pays off here.
- **Decode is close to one Spark, and shaped by the drafter**: with `num_speculative_tokens=3` the category medians
  land within -7% to +11% of the one-Spark numbers; with `7` drafting lifts JSON to 84.2 (+68%), reasoning to 60.2
  (+35%), coding to 58.5 (+24%) and HTML to 64.5 (+22%), while prose (24.1), narrative (21.6), summary (36.8) and
  format (23.3) fall to level or below. Long drafts help markup and structured output; short drafts hold prose. The
  decode ceiling stays near one Spark because the attention and dense weights remain BF16 (twice the active bytes
  of the one-Spark compressed build) and expert parallel runs an all-to-all across the link on every MoE layer.
- **Quality direction**: equal on Engram (same per-row FP8 conversion, worst relative error 0.0277 across the four
  tables) and better on the dense half, which stays BF16 as RadixArk ships it instead of going through the online
  INT4/MXFP8 compression.

## Results at a glance

Measured 2026-12-24; category rows are `bench_categories.py` medians at 1 stream, thinking off, temperature 0, 40
prompts (5 per category). One-Spark rows are the published numbers of tonyd2wild's recipe using the same script
(run 1 / run 2). Draft 3 = two full passes; draft 7 = one full pass (`results/categories_tp2_off_c1_d7.json`).

| Metric | One Spark (published) | This recipe, draft 3 | This recipe, draft 7 |
|---|---:|---:|---:|
| Coding, 1 stream | 46.7 / 48.0 tok/s | 52.0 / 50.5 | **58.5** |
| Reasoning, 1 stream | 44.4 / 45.0 | 48.0 / 47.2 | **60.2** |
| JSON, 1 stream | 50.2 / 50.0 | 52.9 / 54.5 | **84.2** |
| HTML, 1 stream | 53.3 / 51.6 | 50.7 / 54.4 | **64.5** |
| Prose, 1 stream | 24.8 / 24.4 | **27.4 / 26.9** | 24.1 |
| Narrative, 1 stream | 24.4 / 23.7 | **26.8 / 25.3** | 21.6 |
| Summary, 1 stream | 41.9 / 41.4 | 38.6 / **40.0** | 36.8 |
| Format, 1 stream | 26.8 / 33.4 | 42.2 / **50.0** | 23.3 |
| Auto-grade overall | n/a | 0.906 / 0.963 | 0.931 |
| Prompt reading 7.2K / 28.5K / 57K / 105.3K | 1,328 / 1,302 / 1,330 / 1,306 tok/s | **1,933 / 2,327 / 2,634 / 2,603** | not run |
| Long-document code found | yes to 214K | yes to 105.3K | not run |
| Served context | 262,144 | 262,144 | 262,144 |
| Memory left after load | 8.5 GiB | 11 GiB (rank 0), 14 GiB (rank 1) | not recorded |
| Boot time (warm autotune cache) | ~3.5 min | 4 to 7 min | ~5 min |
| Smoke checks (`check.py`) | n/a | **7/7** | not run |

**Reading the table**: the strongest gains are prompt reading (1.5 to 2.0x) and, with draft 7, JSON / reasoning /
coding / HTML (1.2 to 1.7x). Prose and narrative are a wash; summary and format vary by a few tok/s and are sensitive
to very short outputs. If prose matters more than structured output, keep draft 3.

## Requirements

- Two GB10 machines (DGX Spark / ASUS GX10 class), 128 GB unified memory each, with a QSFP/RoCE link up
  (`ibdev2netdev` shows the Up devices on both nodes).
- Docker with the NVIDIA container runtime, key-based ssh from the head to the worker (same user and paths).
- **Disk**: about 165 GB model directory plus a 26.3 GB image on each node; keep 20 GB reserve, so plan for
  >= 190 GB free per node (each rank reads all shards to slice its tensors, so both nodes hold the whole directory).
- **Memory**: the pair must be otherwise idle. `start.sh` refuses to boot below 100 GB `MemAvailable` on the head;
  stop the other model and drop caches on both nodes first.
- Python 3 on the head (stdlib only) for the probe scripts; a word list (`/usr/share/dict/words`, e.g. `wamerican`)
  for `long_read.py`.

## Prepare the model directory

On the head, from the repo root (copy `config/recipe.env.example` to `local.env` and edit first):

```bash
chmod +x scripts/*.sh scripts/*.py
docker pull "$( . scripts/common.sh; echo "$IMAGE" )"          # 26 GB, once per node
./scripts/build_patches.sh                                      # patches 0001 + 0002 from the image (patches/README.md)
./scripts/prepare_model.sh                                      # ~100 GB download + 127 GB streamed conversion
./scripts/sync_to_worker.sh                                     # rsync the 165 GB directory to the worker
```

`build_patches.sh` extracts two files from the pinned image and applies the vendored hunks; `start.sh` bind-mounts
them read-only into both containers with `PYTHONPYCACHEPREFIX=/tmp/pycache`. Run it on the head **and** on the
worker (the mount path is per node). The two patches fix failures observed on the first boot; see
[patches/README.md](patches/README.md) and "Known issues and fixes".

`prepare_model.sh` does three things:

1. Downloads every file of `RadixArk/Hy4.1-flash-NVFP4` at revision `1e84bce5843fd80cb48d9bc0c8cfe9bc1b543be9` except
   the four table shards: about 100.3 GB.
2. Streams each of the four BF16 Engram shards (`model-00001`, `00004`, `00007`, `00009`) from Hugging Face through
   `scripts/convert_engram_shard.py` (run inside the pinned vLLM image, which carries torch) and writes an FP8
   safetensors shard in its place. Per row: `scale = row_absmax / 448` (BF16), `q = row / scale` (float8_e4m3fn);
   vLLM reads it as `value = fp8 * weight_scale_inv`. The BF16 shard is never stored on disk (peak model directory is
   the 165 GB final size). Resume-safe: `SHARD.part` plus `SHARD.part.pos` continue where they stopped. Measured
   worst relative error across the four tables: 0.0266 to 0.0277.
3. `scripts/finalize_model.py` adds the four `<table>_scale_inv` keys to `model.safetensors.index.json` (same shard)
   and recomputes `metadata.total_size` from the safetensors headers, sets `engram_fp8_embedding: true` in
   `config.json`, and prepends the `reasoning_effort` alias line to `chat_template.jinja` (`none`/`minimal`/`low` ->
   `no_think`, `medium`/`xhigh`/`max` -> `high`; original kept as `.orig`).

Traffic: about 227 GB per node that downloads from the Hub (100 GB once plus 127 GB streamed), or one download plus
a 165 GB rsync to the worker (measured: 7 minutes at 325 MB/s on a 2.5G link).

## Serve it

```bash
./scripts/start.sh          # starts the worker rank first, then the head rank
# DRY_RUN=1 ./scripts/start.sh prints both docker commands without touching anything
```

The server listens on `HOST:PORT` (default `127.0.0.1:8000`) and names the model `hy4.1-flash`. The head command is
vLLM `serve /model` with:

```
--served-model-name hy4.1-flash
--tensor-parallel-size 2 --enable-expert-parallel --dtype bfloat16
--max-model-len 262144 --max-num-seqs 4 --max-num-batched-tokens 4096
--kv-cache-memory-bytes 12G --gpu-memory-utilization 0.85
--speculative-config '{"method":"dfly","num_speculative_tokens":3}'
--chat-template /model/chat_template.jinja
--reasoning-parser hy_v4 --tool-call-parser hy_v4 --enable-auto-tool-choice --enable-prompt-tokens-details
--limit-mm-per-prompt '{"image":1,"video":0}'
```

plus the two-node flags `--nnodes 2 --master-addr <head QSFP ip> --master-port 29501 --node-rank 0|1 --headless`
and NCCL/RoCE environment (`NCCL_SOCKET_IFNAME`, `GLOO_SOCKET_IFNAME`, `TP_SOCKET_IFNAME`, `NCCL_IB_HCA`,
`NCCL_IB_DISABLE=0`, `/dev/infiniband`, `IPC_LOCK`). `--enable-expert-parallel` is mandatory: without it each Spark
would hold all 512 experts. `--kv-cache-memory-bytes` is also mandatory: the Engram tables live in pinned host
memory, which on GB10 comes from the same unified pool as device memory, and vLLM's utilization auto-sizing does not
subtract it.

First boot compiles FlashInfer kernels (4 to 7 minutes measured; the autotune cache under `CACHE_DIR` makes a
second boot ~5 min). Gate readiness on `curl -sf http://<head>:<port>/health` = 200 and `/v1/models` naming
`hy4.1-flash`; a quiet log during compile is not a hang. Stop with `./scripts/stop.sh`.

## Verify it

```bash
LANE_URL=http://<head>:<port> ./scripts/verify.sh
```

Runs `scripts/check.py` (models, thinking off, thinking on, streaming, tool call, image input, served context) then
the vendored category bench (40 prompts, 8 categories, thinking off, temperature 0, auto-graded where checkable;
`PER_CAT=3` for a quick pass, full is 5 per category) and `scripts/long_read.py` (`LONG_TARGETS="8000 32000 64000 118000"`).
Bench artifacts land in `results/`. Discard the first pass after a boot: two warm passes are the quoted rows.

## Knobs and tuning

| Knob | Value | Measured effect / note |
|---|---|---|
| `DRAFT_TOKENS` | 3 (default) | balanced: JSON 52.9 / 54.5, code 52.0 / 50.5, prose 27.4 / 26.9, format 42.2 / 50.0 |
| | 7 | if you serve structured output or reasoning: JSON 84.2 (+68% vs one Spark), reasoning 60.2, coding 58.5, HTML 64.5; prose 24.1, narrative 21.6, format 23.3 |
| | 0 | not measured on this build |
| `KV_CACHE_MEMORY` | 12G (default) | left 11 GiB (rank 0) and 14 GiB (rank 1) `MemAvailable` after boot; 12G held all bench requests without OOM |
| `MAX_MODEL_LEN` | 262144 | 1M not measured on this build |
| `MAX_NUM_SEQS` | 4 | only single-stream was measured this run |
| `MAX_NUM_BATCHED_TOKENS` | 4096 | vLLM warns the DFly draft slots squeeze the effective cap; raising to 8192 is untested |
| `EXTRA_ARGS` | empty | `--moe-backend flashinfer_cutlass`, `--attention-backend FLASHMLA_SPARSE` only if the auto-selected backend fails or trails |

Do not unset `KV_CACHE_MEMORY` and let `--gpu-memory-utilization` auto-size the KV pool with CPU-offloaded Engram on
GB10: host-pinned tables and device weights share one pool, so auto-sizing can overcommit and hang the node.

## Known issues and fixes

Both were hit and fixed during the first run (2026-12-24); both are carried as vendored, credited patches.

- **`DFly does not support quantized draft weights`** (patch 0001): this image's `dfly_config.py` inherits the
  target's `modelopt_fp4` quantization onto the draft and then rejects it, although the checkpoint's exclude list
  keeps every draft tensor BF16. Fixed by clearing the draft quantization in the `modelopt_fp4` branch
  (tonyd2wild's hunk).
- **`reasoning_effort: "none"` put the answer in `reasoning` with `content: null`; tool calls returned
  `tool_calls: []`** (patch 0002): the chat template mapped `none -> no_think` but the reasoning parser compared the
  raw request value against `"no_think"`. Fixed by recognizing `none`/`minimal`/`low` and
  `enable_thinking=false` in `HYV4ReasoningParser` (sojufx's hunk, `low` added). As a no-patch workaround,
  `chat_template_kwargs: {"reasoning_effort": "no_think"}` works (the model card's own API shape); both were
  verified on this build.

Remaining limits observed:

- Single-stream decode is level with one Spark on prose/narrative/summary (BF16 dense + MoE all-to-all across the
  link), and format/narrative scores move with the drafter setting.
- `MemAvailable` after boot (11 GiB rank 0) is below the recipe's 15 GiB target; a 10G KV cap or `--max-num-seqs 2`
  would add headroom at the cost of pool size.
- One run, one boot, no soak; 4-stream and 8-stream aggregate are unmeasured.

## What is not measured here

Full 1M context and long-context decode at depth, >=131K needle (only the 105.3K long-read probe ran), multi-stream
aggregate (c >= 4), multi-image and video input, a soak beyond the smoke tests, `DRAFT_TOKENS=0` and `5`, a larger KV
cap and 524K/1M profiles, and any head-to-head quality panel against the model's other packs (official BF16/INT4,
the one-Spark hybrid-quant build, or an abliterated variant). Quality conclusions are inference from the checkpoint
layout (BF16 dense kept, FP8 Engram conversion identical to one Spark), not a benchmark of the model's own.

## Credits

- [Tencent Hunyuan (Hy team)](https://huggingface.co/tencent): Hy4.1-flash and Hy4.1-flash-INT4, the hybrid
  sparse/SWA attention, LatentMoE, Engram tables, SigLIP2 vision tower and DFly2.1 drafter. Licensed under the Tencent
  Hy License 1.0 (Apache-2.0 based with large-scale commercial terms in section 10).
- [RadixArk](https://huggingface.co/RadixArk): [Hy4.1-flash-NVFP4](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4),
  built with [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) v0.49.0.
- [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0): Hy4.1 support
  ([PR #77374](https://github.com/vllm-project/vllm/pull/77374)), `FlashEngram` TP head sharding, DFly speculative
  decoding, and the `vllm/vllm-openai:hy41-flash` image.
- [Tech2wild](https://github.com/tonyd2wild) ([tonyd2wild/Hy4.1-Flash-NVFP4-DGX-Spark](https://github.com/tonyd2wild/Hy4.1-Flash-NVFP4-DGX-Spark),
  Apache-2.0): streaming BF16-to-FP8 Engram conversion, the chat-template `reasoning_effort` alias line, patch 0001
  (`dfly_config.py`), and the vendored `bench_categories.py` and `long_read.py` probes.
- [sojufx](https://github.com/sojufx/Hy4.1-flash-NVFP4-DGX-Spark) (Apache-2.0): Spark-side vLLM flags
  (`--moe-backend flashinfer_cutlass`, `--mm-encoder-attn-backend TORCH_SDPA`), vision checks, and patch 0002
  (`hy_v4_reasoning_parser.py`).
- [atakann](https://github.com/atakann) ([atakann/dgx-spark-recipes](https://github.com/atakann/dgx-spark-recipes),
  Apache-2.0) and [tedngai](https://github.com/tedngai) ([tedngai/hy4-flash-2x-dgx-spark](https://github.com/tedngai/hy4-flash-2x-dgx-spark)):
  the two-Spark vLLM TP=2 + expert-parallel launcher pattern over the QSFP RoCE link.
- [cglab-public/warpgrid](https://github.com/cglab-public/warpgrid): TP=2 Hy4.1 INT4 bring-up and the per-rank
  roofline context.
- [SGLang](https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4.1-flash): cross-check of checkpoint
  footprints, Engram host placement and reference topologies.
- **License**: this repository's scripts and docs are Apache-2.0. The weights and any derivative (including the FP8
  Engram tables made here) remain under the Tencent Hy License 1.0. Not affiliated with or endorsed by Tencent,
  RadixArk, NVIDIA or vLLM.
