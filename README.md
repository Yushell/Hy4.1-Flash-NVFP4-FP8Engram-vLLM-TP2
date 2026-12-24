# Hy4.1-Flash · NVFP4 + FP8 Engram · vLLM TP2 (2x GB10)

A two-Spark serving recipe for **Tencent Hy4.1-flash** (220B total, 12B active, 1M native context, multimodal) that
splits the model across two GB10 nodes at tensor-parallel 2 with expert parallel, using the
[RadixArk NVFP4 checkpoint](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4) with its four BF16 Engram tables
converted to FP8 row-scale format. **Draft, not yet measured:** the files are prepared and syntax-checked; the first
run happens in a scheduled window, and the tables below carry targets plus the one-Spark published baseline they are
measured against.

**Weights are not hosted here.** The engine image is public and pinned by digest; the model directory is rebuilt by
`scripts/prepare_model.sh` from the pinned Hugging Face revision.

## Credits and attributions

- **The model, its Engram architecture and DFly2.1 drafter**: Tencent Hunyuan (Hy team),
  [tencent/Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) and
  [tencent/Hy4.1-flash-INT4](https://huggingface.co/tencent/Hy4.1-flash-INT4), under the
  [Tencent Hy License 1.0](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE).
- **The NVFP4 checkpoint**: [RadixArk](https://huggingface.co/RadixArk),
  [RadixArk/Hy4.1-flash-NVFP4](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4), quantized with
  [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) v0.49.0 (NVFP4 W4A4 routed experts with calibrated
  activation scales; attention, shared experts, dense layer, Engram tables, vision and drafter stay BF16).
- **The engine**: [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0), image
  `vllm/vllm-openai:hy41-flash-arm64-cu130` pinned at digest `sha256:bb5faa640fc35eaa108c1bf49c93d78a22e5274ff71e926c8e10bf93a9fac0a1`
  (vLLM `0.1.dev28226+gfb3ddf7fb`, torch 2.14.0+cu130, FlashInfer 0.7.7). Hy4.1 support landed in
  [PR #77374](https://github.com/vllm-project/vllm/pull/77374); vLLM's `FlashEngram` shards Engram hash heads across TP
  ranks (`head_range(sizes, tp, rank)` in
  [`engram.py`](https://github.com/vllm-project/vllm/blob/main/vllm/models/hy_v4_flash/common/engram.py)).
- **The one-Spark recipe this builds on**: [tonyd2wild/Hy4.1-Flash-NVFP4-DGX-Spark](https://github.com/tonyd2wild/Hy4.1-Flash-NVFP4-DGX-Spark)
  (Apache-2.0), by Tech2wild. This repo reuses its streaming FP8 Engram conversion idea (`scripts/to_fp8.py`), its
  chat-template `reasoning_effort` alias line (`patches/apply.py`), and vendors its
  [`bench_categories.py`](https://github.com/tonyd2wild/Hy4.1-Flash-NVFP4-DGX-Spark/blob/main/eval/bench_categories.py)
  and [`long_read.py`](https://github.com/tonyd2wild/Hy4.1-Flash-NVFP4-DGX-Spark/blob/main/eval/long_read.py) unchanged
  so its published speeds are directly comparable. Its fork by
  [sojufx](https://github.com/sojufx/Hy4.1-flash-NVFP4-DGX-Spark) added Spark flags (`--moe-backend flashinfer_cutlass`,
  4-bit dense trunk, vision checks) credited here as the source of those details.
- **The two-Spark vLLM launcher pattern**: [atakann/dgx-spark-recipes](https://github.com/atakann/dgx-spark-recipes)
  (Apache-2.0), whose `run-recipe.sh` launches one TP rank per Spark over the QSFP link with
  `--tensor-parallel-size 2 --enable-expert-parallel`, `--nnodes 2 --master-addr ... --node-rank ... --headless`,
  `NCCL_IB_HCA`, `GLOO_SOCKET_IFNAME` and a container memory cap. Its Hy4-flash NVFP4 recipe and
  [tedngai/hy4-flash-2x-dgx-spark](https://github.com/tedngai/hy4-flash-2x-dgx-spark) are the measured precedent that
  this launcher shape works on two GB10 Sparks for the Hy4 family.
- **Roofline and topology context**: [cglab-public/warpgrid](https://github.com/cglab-public/warpgrid) PRs #335/#338
  (first working Hy4.1 INT4 TP=2 on two DGX Sparks, 127 GB Engram sharded across TP ranks into mapped pinned memory)
  and the [SGLang Hy4.1-flash cookbook](https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4.1-flash)
  (checkpoint footprints and TP topologies).
- **The chat template**: from [RadixArk/Hy4.1-flash-NVFP4](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4)
  (inherited from Tencent), patched at prepare time with the alias line from tonyd2wild's recipe.

## Design

Why two nodes: the checkpoint does not fit one Spark in its clean form. RadixArk NVFP4 is 227 GB: 100.3 GB of NVFP4
experts plus BF16 dense, attention, shared experts, vision, drafter and four BF16 Engram tables (126.7 GB). The
one-Spark recipe fits by streaming the 127 GB tables from the SSD at every token and re-compressing BF16 dense layers
online (INT4/MXFP8), a second lossy step it measured at 94.0% top-1 agreement and KL 0.078 against its own
pre-compression build.

Two sparks with TP=2 split both halves: the non-Engram weights 50/50, and vLLM's `FlashEngram` splits the 16 hash heads
per layer 8/8 between ranks, so each rank holds a real shard of the tables (no SSD reads per token).

| Per-node memory (121.6 GiB usable) | One Spark (published recipe) | Two Sparks, this recipe |
|---|---:|---:|
| Non-Engram weights per rank | 87.6 GiB loaded, after online INT4/MXFP8 dense compression | 46.7 GiB (`RadixArk` as shipped, BF16 dense kept) |
| Engram tables per rank | 64.7 GB FP8 on SSD, rows read per token | 30.1 GiB (FP8 tables, TP-sharded, resident) |
| KV cache | 14 GiB fixed (1.43M-token pool, 262K per chat) | 12 GiB explicit cap (tunable up; 1M/2M pools possible) |
| Weights + KV per rank | ~101.6 GiB | ~76.8 GiB + 12 GiB = ~88.8 GiB |
| SSD Engram reads | every token | none |

**Quality relative to the one-Spark recipe:** equal on Engram (same per-row FP8 conversion the one-Spark recipe
performs, worst relative error asserted under 5% per chunk and printed) and better on the dense half, which stays
BF16 as RadixArk ships it instead of going through the online INT4/MXFP8 compression. A full BF16-Engram profile
(no table conversion) is possible on paper (105.7 GiB/rank) but leaves too little room for KV plus runtime on a
121.6 GiB node to ship as a default; treat it as an unmeasured option.

**Speed expectation (modelled, not measured):** TP=2 halves per-rank weight reads per token and removes the Engram
SSD reads. The same-family Hy4-flash scaled about 1.7-1.8x from one to two Sparks in a tuned engine (36.5 to 61-66
code tok/s in bertholomus' gr8), and warpgrid's TP=2 Hy4.1 INT4 roofline sits at 34.1 tok/s with zero drafting.
With DFly2.1 drafting kept on, this recipe targets the rows in the table below. No number in the "target" column
has been produced by this build yet.

## Results at a glance

One-Spark column: the published rows of tonyd2wild's recipe (thinking off, temperature 0, its own
`bench_categories.py` and `long_read.py`, read 2026-12-24; run 1 / run 2 where it reported two passes).
Target column: the gate for this recipe, same harness, thinking off, temperature 0.

| Metric | One Spark (published) | Two Sparks (target) | Two Sparks (measured) |
|---|---|---|---|
| Coding, 1 stream | 46.7 / 48.0 tok/s | >= 70 tok/s | to measure |
| JSON, 1 stream | 50.2 / 50.0 tok/s | >= 75 tok/s | to measure |
| HTML, 1 stream | 53.3 / 51.6 tok/s | >= 75 tok/s | to measure |
| Reasoning, 1 stream | 44.4 / 45.0 tok/s | >= 65 tok/s | to measure |
| Prose, 1 stream | 24.8 / 24.4 tok/s | >= 38 tok/s | to measure |
| Mixed 4 users, total | 50.5 / 52.1 tok/s | >= 75 tok/s | to measure |
| Prompt reading, 7K to 214K | 1,103 to 1,328 tok/s | >= 1,800 tok/s at 32K+ | to measure |
| Long-document code found | yes to 214K | yes to 118K minimum | to measure |
| Per-chat context | 262,144 | 262,144 | to measure |
| Memory left after load | 8.5 GiB | >= 15 GiB | to measure |
| Start time (first boot, autotune) | ~3.5 min | 10 to 25 min expected | to measure |
| Smoke checks (`check.py`) | n/a | 7/7 | to measure |

## Requirements

- Two GB10 machines (DGX Spark / ASUS GX10 class), 128 GB unified memory each, with a QSFP/RoCE link up
  (`ibdev2netdev` shows the Up devices on both nodes).
- Docker with the NVIDIA container runtime, key-based ssh from the head to the worker (same user and paths).
- **Disk**: about 165 GB model directory plus a 26.3 GB image on each node; keep 20 GB reserve, so plan for
  >= 190 GB free per node (the model directory is needed whole on both nodes because each rank slices its tensors).
- **Memory**: the pair must be otherwise idle. `start.sh` refuses to boot below 100 GB `MemAvailable` on the head;
  stop the other model and drop caches on both nodes first.
- Python 3 on the head (stdlib only) for the probe scripts; `wamerican` or another word list for `long_read.py`.

## Prepare the model directory

On the head, from the repo root (copy `config/recipe.env.example` to `local.env` and edit first):

```bash
chmod +x scripts/*.sh scripts/*.py
docker pull "$( . scripts/common.sh; echo "$IMAGE" )"          # 26 GB, once per node
./scripts/prepare_model.sh                                      # ~100 GB download + 127 GB streamed conversion
./scripts/sync_to_worker.sh                                     # rsync the 165 GB directory to the worker
```

`prepare_model.sh` does three things:

1. Downloads every file of `RadixArk/Hy4.1-flash-NVFP4` at revision `1e84bce5843fd80cb48d9bc0c8cfe9bc1b543be9` except
   the four table shards: about 100.3 GB.
2. Streams each of the four BF16 Engram shards (`model-00001`, `00004`, `00007`, `00009`) from Hugging Face through
   `scripts/convert_engram_shard.py` (run inside the pinned vLLM image, which carries torch) and writes an FP8
   safetensors shard in its place. Per row: `scale = row_absmax / 448` (BF16), `q = row / scale` (float8_e4m3fn);
   vLLM reads it as `value = fp8 * weight_scale_inv`. The BF16 shard is never stored on disk (peak model directory is
   the 165 GB final size). Resume-safe: `SHARD.part` plus `SHARD.part.pos` continue where they stopped.
3. `scripts/finalize_model.py` adds the four `<table>_scale_inv` keys to `model.safetensors.index.json` (same shard)
   and recomputes `metadata.total_size` from the safetensors headers, sets `engram_fp8_embedding: true` in
   `config.json`, and prepends the `reasoning_effort` alias line to `chat_template.jinja` (`none`/`minimal`/`low` ->
   `no_think`, `medium`/`xhigh`/`max` -> `high`; original kept as `.orig`).

Traffic: about 227 GB per node that downloads from the Hub (100 GB once plus 127 GB streamed), or one download plus
a 165 GB rsync to the worker.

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
would hold all 512 experts.

First boot compiles FlashInfer/CUDA kernels (10 to 25 minutes on a cold cache). Gate readiness on
`curl -sf http://<head>:<port>/health` = 200 and `/v1/models` naming `hy4.1-flash`; a quiet log during compile is not
a hang. Stop with `./scripts/stop.sh`.

## Verify it

```bash
LANE_URL=http://<head>:<port> ./scripts/verify.sh
```

Runs `scripts/check.py` (models, thinking off, thinking on, streaming, tool call, image input, served context) then
the vendored category bench (40 prompts, 8 categories, thinking off, temperature 0, auto-graded where checkable;
`PER_CAT=3` for a quick pass, full is 5 per category) and `scripts/long_read.py` (`LONG_TARGETS="8000 32000 64000 118000"`).
Bench artifacts land in `results/`. Discard the first pass after a boot: two warm passes are the quoted rows.

## Knobs and tuning ladder

| Knob | First-boot value | Ladder | Note |
|---|---|---|---|
| `DRAFT_TOKENS` | 3 | 5, 7, 0 | DFly2.1 guesses per step; one-Spark found 3 best for prose/multi-user, 7 helps solo HTML/JSON |
| `KV_CACHE_MEMORY` | 12G | 16G, 20G, 24G | explicit byte cap; size against measured `MemAvailable` after boot |
| `MAX_MODEL_LEN` | 262144 | 524288, 1048576 | 1M needs a KV pool of about 1M tokens for one stream |
| `MAX_NUM_SEQS` | 4 | 8 | admission cap; 12G holds about 4 x 262K |
| `MAX_NUM_BATCHED_TOKENS` | 4096 | 2048, 8192 | smaller frees peak activation memory for a larger KV pool |
| `EXTRA_ARGS` | empty | `--moe-backend flashinfer_cutlass`, `--attention-backend FLASHMLA_SPARSE` | only if the auto-selected backend fails or trails |

**Do not** unset `KV_CACHE_MEMORY` and let `--gpu-memory-utilization` size the pool on these nodes: the Engram tables
live in pinned host memory, which on GB10 comes from the same pool as device memory and is not subtracted from the
utilization budget, so auto-sizing can overcommit and hang the node. Raise the explicit cap only after reading
`MemAvailable` on both nodes at the current setting.

## Known risks and fallbacks

- Multi-node vLLM TP=2 with expert parallel on NVFP4 experts has not been published for Hy4.1 yet. The same launcher
  shape works for Hy4-flash NVFP4 on two Sparks (atakann, tedngai), and vLLM main now carries the model, but this
  exact combination is unverified.
- DFly2.1 under TP=2 is unverified for Hy4.1. Fallback: `DRAFT_TOKENS=0` (still gets the TP=2 bandwidth win, roughly
  one to two times the one-Spark no-draft rate).
- If the head image's kernels reject sm_121 on the NVFP4 MoE path, try `EXTRA_ARGS="--moe-backend flashinfer_cutlass"`
  or the official INT4 checkpoint (215 GB, `tencent/Hy4.1-flash-INT4`; note W4A8 falls back to a Triton W4A16 MoE
  kernel on Blackwell, so slower).
- If the two-node TP path is a dead end: TensorFold PR #11622 (loads this same RadixArk checkpoint through the
  existing `hy4_flash` CUDA family, TP=2/TP=4 on GB10; DFly2.1 not yet unloaded) and warpgrid PR #336 (DFly2.1 on its
  two-Spark TP=2 INT4 engine) are the fallback engines.

## What is not measured here

Everything in the Results table. This is a prepared recipe: the scripts pass syntax and unit checks, but no boot,
no speed row and no quality row has been produced yet. Also open: full 1M context, multi-image and video input,
4-stream and 8-stream aggregate, a soak beyond the verify pass, and any head-to-head quality panel against the
model's other packs (official BF16/INT4, the one-Spark hybrid-quant build, or an abliterated variant).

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
  Apache-2.0): streaming BF16-to-FP8 Engram conversion, the chat-template `reasoning_effort` alias line, and the
  vendored `bench_categories.py` and `long_read.py` probes.
- [sojufx](https://github.com/sojufx/Hy4.1-flash-NVFP4-DGX-Spark) (Apache-2.0): Spark-side vLLM flags
  (`--moe-backend flashinfer_cutlass`, `--mm-encoder-attn-backend TORCH_SDPA`, dense 4-bit trunk, vision checks).
- [atakann](https://github.com/atakann) ([atakann/dgx-spark-recipes](https://github.com/atakann/dgx-spark-recipes),
  Apache-2.0) and [tedngai](https://github.com/tedngai) ([tedngai/hy4-flash-2x-dgx-spark](https://github.com/tedngai/hy4-flash-2x-dgx-spark)):
  the two-Spark vLLM TP=2 + expert-parallel launcher pattern over the QSFP RoCE link.
- [cglab-public/warpgrid](https://github.com/cglab-public/warpgrid): TP=2 Hy4.1 INT4 bring-up and the 6.4 GB/rank
  roofline that motivates the TP=2 split.
- [SGLang](https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4.1-flash): cross-check of checkpoint
  footprints, Engram host placement and reference topologies.
- **License**: this repository's scripts and docs are Apache-2.0. The weights and any derivative (including the FP8
  Engram tables made here) remain under the Tencent Hy License 1.0. Not affiliated with or endorsed by Tencent,
  RadixArk, NVIDIA or vLLM.
