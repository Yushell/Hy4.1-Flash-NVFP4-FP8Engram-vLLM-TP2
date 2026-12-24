# Patches

## 0001: let DFly load its BF16 drafter under a ModelOpt NVFP4 target

- Source: [tonyd2wild/Hy4.1-Flash-NVFP4-DGX-Spark](https://github.com/tonyd2wild/Hy4.1-Flash-NVFP4-DGX-Spark)
  `patches/vllm_changes.diff`, file `vllm/models/hy_v4/dfly_config.py` (Apache-2.0, by Tech2wild). Only the
  `modelopt_fp4` hunk is carried; the upstream recipe's other hunks serve its online dense-layer quantization
  (`HY41_QUANT_DFLY`), which this recipe does not use.
- What it changes: in `DFlyConfig.adapt_draft_model_config` (inside
  `vllm/models/hy_v4/dfly_config.py`), when the target quantization is `modelopt_fp4`, clear
  `draft.quantization` and the draft copy's `quantization_config` before the later guard. The RadixArk NVFP4
  checkpoint's exclude list already keeps every `model.dfly_layers.*` tensor BF16, but the derived draft config
  inherits the target's quantization and this image's guard raises
  `ValueError: DFly does not support quantized draft weights`.
- How it is applied without rebuilding the image: `scripts/build_patches.sh` extracts `dfly_config.py` from the
  pinned image, applies the hunk, and writes `patches/dfly_config.py`. `start.sh` bind-mounts that file read-only
  over the image path in both containers and sets `PYTHONPYCACHEPREFIX=/tmp/pycache` so the image's stale
  `__pycache__` copy is not read. Verified on the first boot of the recipe: without the patch the server exits in
  argument validation; with it the server reaches model load.
- License: patch text Apache-2.0 (tonyd2wild's repo); vLLM is Apache-2.0.

## 0002: reasoning parser recognizes the standard `reasoning_effort` aliases

- Source: [sojufx/Hy4.1-flash-NVFP4-DGX-Spark](https://github.com/sojufx/Hy4.1-flash-NVFP4-DGX-Spark)
  `patches/hy41-spark.diff`, file `vllm/reasoning/hy_v4_reasoning_parser.py` (Apache-2.0, by sojufx). One change
  from that hunk: `"low"` is added to the no-think tuple to match this recipe's chat-template alias line
  (`none`/`minimal`/`low` -> `no_think`).
- What it changes: `HYV4ReasoningParser.__init__` decided `thinking = reasoning_effort != "no_think"`, so a request
  with the OpenAI-standard `reasoning_effort: "none"` was parsed as thinking mode. The chat template rendered the
  prompt as no-think (answer without `<think>` tags), the parser then put the whole answer in
  `message.reasoning` with `content: null`, and tool calls emitted in the no-think format were never parsed
  (`tool_calls: []`). Measured on the first boot: with `reasoning_effort: "none"`, content was empty and the answer
  appeared in `reasoning`; with `chat_template_kwargs: {"reasoning_effort": "no_think"}` (or after this patch with
  top-level `none`) content, tool calls and image answers all return normally.
- Also honors `chat_template_kwargs.enable_thinking` false.
- How it is applied: `scripts/build_patches.sh` extracts the file from the pinned image, applies the hunk, and
  `start.sh` bind-mounts it read-only with `PYTHONPYCACHEPREFIX=/tmp/pycache` (same mechanism as patch 0001).
- License: patch text Apache-2.0 (sojufx's repo); vLLM is Apache-2.0.
