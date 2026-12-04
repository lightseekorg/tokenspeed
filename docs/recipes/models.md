# Model recipes

These recipes start from a known model family, pick the hardware topology, then
set only the parameters that change runtime behavior.

The commands below are templates. Validate exact model IDs, checkpoint formats,
and backend choices against the build you deploy.

## Muse Spark Open

[Muse Spark Open](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)
runs on the shared model path: vendor-neutral Triton kernels
with capability-gated NVIDIA fast paths that keep the same numerics. The
checkpoint must expose the model type `muse_spark` and the architecture
`MuseSparkForConditionalGeneration`; the runtime reads the sliding-attention
and no-RoPE schedule from that configuration. The gateway loads the
checkpoint's `chat_template.jinja`; pass `--chat-template` only to override
it. The residual stream, the layer boundaries, and the final norm run in FP32;
the attention and MoE branch outputs and the final-norm output are BF16.

`ts serve` selects the `muse` reasoning and tool parsers: the `self` channel
becomes `reasoning_content`, `user` and `commentary` stay visible, `<|eom|>`
closes a channel, and `<|eot|>` closes the turn. The bundled gateway reads them
with its Symphony parser, which `ts serve` selects with `--parser symphony`;
forced tool calls and JSON answers run through the engine's xgrammar backend,
which `ts serve` turns on for this model (`--grammar-backend xgrammar`). These
parser and grammar-backend defaults need a `tokenspeed-smg` build with smg's
Muse Spark support (smg main from 2026-10-16 on). Explicit parser and
grammar-backend flags override these defaults. Sample with the checkpoint's
`generation_config.json` defaults
(`temperature=1.0`, `top_p=1.0`, `top_k=64`); greedy decoding is loop-prone
for this checkpoint. The checkpoint's
`chat_template.jinja` renders `reasoning_effort` (`minimal`, `low`, `medium`,
`high`, `xhigh`) as a reasoning-strength line and defaults to `medium`; the
OpenAI field and `chat_template_kwargs.reasoning_effort` both reach it.
`chat_template_kwargs.force_nonempty_content=true` promotes an unterminated
`self` channel to visible content.

Images and video use the chat template's `<image>` and `<video>` anchors and
the checkpoint's vision tower. Audio uses the `<audio>` anchor: one `<|audio|>`
token per 1,920 samples of mono 24 kHz, encoded by the checkpoint's audio
tower. SMG performs the preprocessing and anchor expansion.

### MI355X MXFP4

The
[AMD Quark MXFP4](https://huggingface.co/amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4)
checkpoint quantizes the routed-expert weights and activations of all but the
first and last layers to MXFP4 and keeps everything else in BF16. On eight
MI355X GPUs (gfx950), MoE TP8 with EP1 shards every expert over its
intermediate dimension, so each GPU holds all 256 experts and no tokens are
dispatched between GPUs. The launch below adds the
[DFlash2](https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2) draft and an
FP8 KV cache. The draft proposes seven tokens per step, and
`--enable-speculative-sampling` verifies them by rejection sampling, so sampled
requests keep the target model's output distribution:

```bash
DEBUG_HIP_FORCE_GRAPH_QUEUES=1 DEBUG_HIP_GRAPH_BATCH_SIZE=1 ts serve \
    --model amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 \
    --served-model-name muse-spark \
    --tp 8 \
    --moe-tp-size 8 \
    --ep-size 1 \
    --dtype bfloat16 \
    --quantization mxfp4 \
    --moe-backend gluon \
    --kv-cache-dtype fp8_e4m3 \
    --max-model-len 1048576 \
    --max-num-seqs 2 \
    --prefill-decode-interval 192 \
    --max-prefill-tokens 8192 \
    --chunked-prefill-size 8192 \
    --cudagraph-capture-sizes 1 2 3 4 5 6 8 12 16 32 64 \
    --max-cudagraph-capture-size 64 \
    --disable-prefill-graph \
    --gpu-memory-utilization 0.92 \
    --sampling-backend triton \
    --disable-kvstore \
    --kvstore-ratio 0.0 \
    --speculative-algorithm DFLASH \
    --speculative-draft-model-path RadixArk/Muse-Spark-Open-DFlash2 \
    --speculative-draft-model-quantization fp8_weight_only \
    --speculative-num-steps 7 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 8 \
    --enable-speculative-sampling \
    --host 127.0.0.1 \
    --port 8000
```

`--max-model-len 1048576` keeps the checkpoint's native context, which agentic
workloads with long cached prefixes need; prefix caching is on by default.

`--speculative-draft-model-quantization fp8_weight_only` streams the draft's
MLP, `o_proj` and LM-head weights in FP8 with one scale per output row, which
shortens each draft step at unchanged acceptance.

With MXFP4 experts at MoE TP8 and EP1, startup also builds a column-split copy
of the expert down-projection weights for prefill. The copy holds one more set
of those weights on each GPU, which leaves less memory for the KV cache. While
the copy exists, TokenSpeed refuses live weight updates.

The two HIP runtime settings are needed for speed; TokenSpeed does not set them
itself. `DEBUG_HIP_FORCE_GRAPH_QUEUES=1` matters most for the two-stream
speculative decode graph. The extra capture sizes (3, 5, 6, 12) cut padding at
the small batch sizes that speculative decoding runs at.

For multi-turn agentic traffic, set `--max-num-seqs` and
`--prefill-decode-interval` by concurrency. The earlier launch uses the row for
a concurrency of 2:

| Concurrency | `--max-num-seqs` | `--prefill-decode-interval` |
| ----------- | ---------------- | --------------------------- |
| 1           | 1                | 0                           |
| 2           | 2                | 192                         |
| 4           | 2                | 96                          |
| 8           | 2                | 256                         |
| 16          | 3                | 384                         |

A `--max-num-seqs` below the concurrency queues the extra requests. With an
interval of N, the scheduler runs N decode rounds after each prefill chunk
before the next one. Both keep decode batches small and uninterrupted, which
lowers TPOT, but queued and deferred prompts wait longer for their first token.
At a concurrency of 8, time-to-first-token is noticeably higher. If
time-to-first-token matters more, raise `--max-num-seqs` and lower the
interval.

`--prefill-decode-interval` needs a `tokenspeed-scheduler` release that
includes the prefill/decode interval. With an older scheduler, leave it at 0.

### Blackwell NVFP4

The NVFP4 checkpoint quantizes the experts of all but the first and last
layers and keeps everything else in BF16. On a four-GPU B300 node the decode
path pairs TRT-LLM attention with the TRT-LLM FP4 MoE kernels:

```bash
ts serve \
    --model meta-models/Muse-Spark-Open-816B-A42B-NVFP4 \
    --served-model-name muse-spark \
    --tp 4 \
    --ep-size 4 \
    --attention-backend trtllm \
    --moe-backend flashinfer_trtllm \
    --dtype bfloat16 \
    --max-model-len 65536 \
    --max-num-seqs 8 \
    --cudagraph-capture-sizes 1 2 4 8 \
    --max-cudagraph-capture-size 8 \
    --sampling-backend flashinfer
```

Overlap scheduling and the prefill graph stay on: the graph serves text and
multimodal prefills up to its largest bucket, where it cuts short-prompt
time-to-first-token by several times. Decode is weight-stream bound, so the layer
fuses its norms, residual gate, expert-input quantization, and the sharded
pre-expert and post-expert projection gathers into few launches, all under programmatic
dependent launch; at decode batch sizes the top-k kernel also writes the
expert GEMMs' routing metadata, so the experts launch without a routing
kernel of their own.

Expert inputs are scaled by the checkpoint's calibrated static input scales,
folded into the MoE kernel's dequantization scalars.

`--kv-cache-dtype fp8_e4m3` halves the KV cache on the same decode path; the
RoPE kernel writes K/V in FP8 directly.

## Inkling

Blog: https://lightseek.org/blog/tokenspeed-inkling.html

```bash
## Docker

### nvidia
docker pull lightseekorg/tokenspeed:latest
### amd
docker pull lightseekorg/tokenspeed-amd:latest

## Launch command

# nvidia
ts serve \
    --model thinkingmachines/Inkling-NVFP4 \
    --attn-tp-size 4 \
    --moe-tp-size 4 \
    --max-model-len 81920 \
    --max-num-seqs 16 \
    --max-prefill-tokens 8192 \
    --chunked-prefill-size 8192 \
    --disable-cuda-graph-padding \
    --trust-remote-code \
    --attention-backend fa4 \
    --moe-backend flashinfer_trtllm \
    --enable-prefix-caching \
    --disable-kvstore \
    --speculative-algorithm MTP \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4

# amd
ts serve \
    --model lightseekorg/Inkling-MXFP4 \
    --attn-tp-size 4 \
    --moe-tp-size 4 \
    --max-model-len 81920 \
    --max-num-seqs 16 \
    --max-prefill-tokens 8192 \
    --chunked-prefill-size 8192 \
    --disable-cuda-graph-padding \
    --trust-remote-code \
    --enable-prefix-caching \
    --disable-kvstore \
    --speculative-algorithm MTP \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4
```

## Inkling 2

Inkling 2 serves the original Thinking Machines checkpoint,
`thinkingmachines/Inkling-2-Small`, on both vendors: NVFP4 experts in layers
0-39, MXFP8 experts in layers 40-47, everything else BF16. The DSpark draft
(`mtp.safetensors`) ships in the same directory, so
`--speculative-algorithm DSPARK` needs no draft path, and its widths (seven
proposals per round) come from the checkpoint. `ts serve` selects the
`inkling2` reasoning and tool-call parsers.

The commands set only what Inkling 2 needs:

- `--tp 4 --ep-size 4`: attention and dense layers 4-way tensor parallel,
  experts 4-way expert parallel, the layout Inkling 2 is validated on.
- `--mm-encoder-tp-mode data`: the vision encoder runs only at TP1; data mode
  places a copy on every rank and spreads the images over them.
- `--max-model-len 1048552`: the draft covers the checkpoint's 1,048,576
  positions minus its 24-token speculative pad. Without the draft, drop this
  flag and `--speculative-algorithm` to serve all 1,048,576 tokens.
- `--sampling-backend triton`: on B300 it decodes about 3% faster than the
  default sampler at nonzero temperature.
- `--kv-cache-dtype mxfp8` (NVIDIA): the target's KV cache is stored as
  MXFP8, FP8 E4M3 values with one power-of-two scale per 32; the DSpark
  draft's stays BF16. A token takes 0.70 of its BF16 cache bytes, so four
  B300 GPUs hold 15.8M tokens instead of 10.9M. With 64 concurrent agentic
  sessions and `--kvstore-size 32`, that is 33% more throughput, as more
  prefixes stay cached. From one to 32 sessions, per-user decode matches the
  BF16 cache within about 2%, and the median first token comes 6-12 ms later.
  Prefills over a cached prefix dequantize the pages they read into a BF16
  scratch of `--max-model-len` tokens, 1 GiB per GPU. Accuracy matches the
  BF16 cache in our evaluations.

On NVIDIA, export `TRITON_USE_SLP_VECTORIZER=1`: with `tokenspeed-triton`
post20261028, the default NVPTX vectorizer makes decode 3-4% slower. On AMD,
the attention, draft attention, and vision backends stay on Triton.

Add `--grammar-backend xgrammar` for JSON (`response_format`) requests.
Requests without a schema decode as fast as without a grammar backend.

The first start on a machine autotunes kernel tactics, which takes about 10
minutes on four B300 GPUs. The results are saved under
`~/.cache/tokenspeed/flashinfer-autotune`, so later starts with the same layout
come up in about 80 seconds.

```bash
# nvidia (4x B300)
TRITON_USE_SLP_VECTORIZER=1 ts serve thinkingmachines/Inkling-2-Small \
    --tp 4 --ep-size 4 --mm-encoder-tp-mode data \
    --max-model-len 1048552 --sampling-backend triton \
    --kv-cache-dtype mxfp8 --speculative-algorithm DSPARK

# amd (4x MI350X)
ts serve thinkingmachines/Inkling-2-Small \
    --tp 4 --ep-size 4 --mm-encoder-tp-mode data \
    --max-model-len 1048552 --sampling-backend triton \
    --attention-backend triton --drafter-attention-backend triton \
    --mm-attention-backend triton_attn \
    --speculative-algorithm DSPARK
```

### Inkling 2 Mini

Inkling 2 Mini, `thinkingmachines/Inkling-2-Mini`, is a looped Inkling 2: 24
layers of width 2304, NVFP4 experts in layers 0-19, MXFP8 experts in layers
20-23, everything else BF16. Its core, layers 6-17, runs three times per token.
The checkpoint declares the architecture
`Inkling2LoopForConditionalGeneration`. As with Inkling 2 Small, the DSpark
draft ships in the same directory and `ts serve` selects the `inkling2`
reasoning parser. The checkpoint sets no draft width, so DSpark proposes three
tokens per round.

On AMD, the command is Inkling 2 Small's with three changes:

- `--decode-monokernel`: decode steps of 1, 2, 4 or 8 requests run each layer
  in persistent gfx950 kernels, with the same output as without the flag.
- `--max-model-len 262120`: the context Inkling 2 Mini is validated at. The
  checkpoint covers 1,048,576 positions, 24 fewer with the draft.
- `--cudagraph-capture-sizes 1 2 4 8 16 32 64`: decode graphs for up to 64
  requests. Graph capture at the default sizes, up to 80, does not finish on
  Inkling 2 Mini yet.

```bash
ts serve thinkingmachines/Inkling-2-Mini \
    --tp 4 --ep-size 4 --mm-encoder-tp-mode data \
    --max-model-len 262120 --sampling-backend triton \
    --attention-backend triton --drafter-attention-backend triton \
    --mm-attention-backend triton_attn \
    --speculative-algorithm DSPARK --decode-monokernel \
    --cudagraph-capture-sizes 1 2 4 8 16 32 64
```

Each pass of the core keeps its own KV and convolution caches. Two options
change the loop:

- `--inkling2-loop-num-passes N`: run the core N times instead of three. With a
  DSpark draft only the checkpoint's count is accepted, and with
  `--decode-monokernel` at most 4.
- `--inkling2-loop-share-cache`: the passes of a core layer share its KV cache,
  so the cache does not grow with the pass count. Each pass keeps its own
  convolution state.

Layerwise PD cache transfer and sequence-parallel prefill are not supported
for looped checkpoints: a PD prefill server must pass
`--disaggregation-layerwise-interval 0`.

## MiniMax M3

MiniMax M3 uses 128-token MSA blocks. TokenSpeed configures its dense and sparse
attention layers automatically. Select the dense backend with
`--attention-backend` and run with `--disable-kvstore`.

### EAGLE3 draft

```bash
tokenspeed serve nvidia/MiniMax-M3-NVFP4 \
    --tensor-parallel-size 4 \
    --max-model-len 81920 \
    --max-num-seqs 16 \
    --max-prefill-tokens 8192 \
    --chunked-prefill-size 8192 \
    --disable-cuda-graph-padding \
    --attention-backend trtllm \
    --kv-cache-dtype fp8 \
    --moe-backend flashinfer_trtllm \
    --speculative-algorithm EAGLE3 \
    --speculative-draft-model-path Inferact/MiniMax-M3-EAGLE3 \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --disable-kvstore \
    --trust-remote-code \
    --host 0.0.0.0 \
    --port 8000
```

### DSpark draft

`nvidia/MiniMax-M3-DSpark` is a six-layer Qwen3-shaped GQA block drafter with a
vanilla Markov head. Keep the target launch shape and swap the speculative
options:

```bash
tokenspeed serve nvidia/MiniMax-M3-NVFP4 \
    --tensor-parallel-size 4 \
    --max-model-len 262144 \
    --max-num-seqs 16 \
    --max-prefill-tokens 8192 \
    --chunked-prefill-size 8192 \
    --disable-cuda-graph-padding \
    --attention-backend trtllm \
    --kv-cache-dtype fp8 \
    --moe-backend flashinfer_trtllm \
    --speculative-algorithm DSPARK \
    --speculative-draft-model-path nvidia/MiniMax-M3-DSpark \
    --speculative-num-steps 8 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 9 \
    --disable-kvstore \
    --trust-remote-code \
    --host 0.0.0.0 \
    --port 8000
```

Notes:

- This checkpoint's `block_size` is 8, and a DSpark `block_size` is the drafted
  token count, so launch it with `--speculative-num-steps 8` and
  `--speculative-num-draft-tokens 9`: the verify window is one anchor row plus
  eight draft queries. Startup checks both widths against the checkpoint, so a
  mismatched launch fails fast instead of drafting a wrong-width block. See
  [Speculative decoding](../configuration/server.md#speculative-decoding)
  for the DSpark and DFlash conventions.
- The draft writes its KV at the target's cache locations and shares the
  target's page table, so it inherits the target's 128-token MSA prefix
  granularity.
- The draft's 1024-token sliding window is an attention mask its own layers
  apply. It is deliberately not a cache-retention policy, because the draft's
  pages are the target's pages.
- The target model captures features from the residual stream after each
  layer in `dflash_config.target_layer_ids` (`[1, 12, 23, 35, 46, 57]` of M3's
  60 layers); the draft concatenates them in ascending layer order to feed its
  `fc`.
- The draft checkpoint stores fp32 master weights. TokenSpeed loads it in the
  target's dtype rather than the standalone fp32-to-fp16 default, because the
  two exchange hidden states and share the target's embedding and LM head.
- Measured on 4x GB300 with the launch above: gsm8k `mean_acc` 0.9719 versus
  0.9704 without speculative decoding (paired disagreement 10 versus 8, McNemar
  p ~ 0.81 -- within run-to-run noise), so the draft does not move accuracy.

## MiniMax M3.1 {#minimax-m3-1}

For checkpoints that declare `quant_method: mxfp8` with
`moe_quant_algo: NVFP4`, TokenSpeed automatically selects `mxfp8_nvfp4`:
projections use MXFP8 and routed experts use NVFP4. This quantization requires
Blackwell.

Download the target and bundled DSpark draft together. The draft is in the
`dspark/` subdirectory and declares `DSparkMiniMaxDraftModel`. This example uses
seven draft queries and an eight-token verify window; match those widths to
the draft checkpoint's configuration.

```bash
model_dir=$(hf download MiniMaxAI/MiniMax-M3.1-Flash --quiet)

tokenspeed serve "$model_dir" \
    --tensor-parallel-size 4 \
    --max-model-len 1048576 \
    --gpu-memory-utilization 0.95 \
    --attention-backend trtllm \
    --kv-cache-dtype fp8 \
    --moe-backend flashinfer_trtllm \
    --speculative-algorithm DSPARK \
    --speculative-draft-model-path "$model_dir/dspark" \
    --speculative-num-steps 7 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 8 \
    --trust-remote-code \
    --host 0.0.0.0 \
    --port 8000
```

Set `--speculative-num-steps` to the DSpark checkpoint's `block_size` and
`--speculative-num-draft-tokens` to `block_size + 1`. See
[Speculative decoding](../configuration/server.md#speculative-decoding) for
the width conventions. To serve the target alone, drop the `--speculative-*`
options.

## Kimi K2.5 / K2.6

Kimi-style MoE launches usually need remote code, long context, reasoning and
tool parsers, and explicit MLA/MoE backends.

```bash
tokenspeed serve nvidia/Kimi-K2.5-NVFP4 \
  --served-model-name kimi-k2.5 \
  --trust-remote-code \
  --max-model-len 262144 \
  --kv-cache-dtype fp8 \
  --quantization nvfp4 \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --chunked-prefill-size 8192 \
  --max-num-seqs 256 \
  --attention-backend trtllm_mla \
  --moe-backend flashinfer_trtllm \
  --reasoning-parser kimi_k25 \
  --tool-call-parser kimik2 \
  --host 0.0.0.0 \
  --port 8000
```

For K2.6, keep the same parameter shape and change the checkpoint and parser
only if the model card requires a different value.

To enable a compatible DFlash draft model, keep the target launch shape and add
the draft model path plus DFlash speculative decoding options:

```bash
tokenspeed serve nvidia/Kimi-K2.6-NVFP4 \
  --served-model-name kimi-k2.6 \
  --trust-remote-code \
  --max-model-len 262144 \
  --kv-cache-dtype fp8 \
  --quantization nvfp4 \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --chunked-prefill-size 8192 \
  --max-num-seqs 256 \
  --attention-backend tokenspeed_mla \
  --moe-backend flashinfer_trtllm \
  --reasoning-parser kimi_k25 \
  --tool-call-parser kimik2 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path /path/to/kimi-k2.6-dflash \
  --speculative-num-draft-tokens 8 \
  --speculative-num-steps 7 \
  --drafter-attention-backend fa4 \
  --host 0.0.0.0 \
  --port 8000
```

Official DFlash2 checkpoints that declare `DFlash2DraftModel` use the same
`--speculative-algorithm DFLASH` launch. TokenSpeed enables their grouped
dynamic convolutions and candidate selector automatically from the draft
architecture. On GPU each convolution runs as a single fused Triton kernel.
The torch node graph stays as the CPU reference. An MLA DFlash2 draft also
writes its context KV through one stacked projection plus one fused
norm/RoPE/scatter launch, which
lets that write overlap the draft forward and accumulate as the target
produces each captured layer. The server logs at INFO which of those paths it
took, and why when it declined one.
Draft proposals greedily follow the selector's transition-conditioned path.
Candidate selection takes each vocabulary shard's local top-k and gathers only
those, instead of gathering whole logits rows, whenever the head's shards carry
no padding or added tokens.
The target's verification step applies a request's `temperature`, `top_k`, and
`top_p`, never the proposal, so the served distribution is the target's
whatever the drafter proposed.

## Kimi K3

For Hopper MXFP4 serving with pipeline prefill, attention-DP decode, DeepEP,
DSpark and decode CUDA graphs, see the
[K3 Hopper PD configuration and validation guide](../guides/kimi-k3-hopper-pd.md).

For attention-DP serving with independently sharded QKV, output projections,
and shared experts, see
[Kimi-K3 DP with TP subgroups](../serving/parallelism.md#tensor-parallel-subgroups-within-dp).

Kimi-K3 combines a MoonViT vision encoder with a hybrid KDA
(linear-attention) / NoPE-MLA (full-attention) decoder and a
DeepSeek-V3-style latent MoE. The KDA layers currently use
flash-linear-attention kernels on NVIDIA, so install it first:

```bash
pip install flash-linear-attention
```

Notes:

- K3 uses the cache-group scheduler and KDA state groups.
- On Blackwell, `--dense-gemm-backend trtllm_cutedsl` opts the
  block-FP8 attention projections into TRT-LLM CuTe-DSL: KDA fused QKV/gates and output,
  and MLA fused QKV-a/gate, Q-b, and output. With `auto`, compatible GEMMs prefer
  CuTe-DSL at M > 16 rows and FlashInfer at M <= 16. Unsupported CuTe-DSL inputs
  retain compatible fallback selection. M is the actual GEMM row count,
  not necessarily request concurrency. Explicit `trtllm_cutedsl` also selects
  CuTe-DSL for smaller M. This shared option applies across models
  to standard 128x128 block-FP8 dense linears. BF16/NVFP4 linears, MXFP8,
  per-tensor FP8, specialized grouped projections, and routed experts are
  unchanged. It does not change tensor-parallel mapping.
- This backend preserves checkpoint FP8 values and their FP32 128x128 block
  scales. It does not requantize weights or convert scales to E8M0.
  Activations use the existing 1x128 FP8 quantization path. The kernel uses
  FP32 accumulation and BF16 output. Validate model accuracy on your workload.
  Preserving the quantization contract does not guarantee bitwise equality
  across GEMM implementations.
- It requires Blackwell, CuTe-DSL with TVM-FFI support, BF16 outputs, and aligned
  local weight dimensions. Kernel variants compile during preparation before
  CUDA-graph capture. Unsupported selected linears fail instead of silently
  falling back. Faster GEMMs alone do not establish an end-to-end speedup.
- KDA dispatch is vendor-neutral at the runtime boundary. The kernel registry
  selects the existing FLA-derived NVIDIA implementation or the native AMD
  implementation, including each backend's preferred recurrent-state layout.
  The runtime does not transpose or reinterpret that state.
- The NVIDIA default selects `tokenspeed_mla` (FP8 KV), whose current kernels
  support Blackwell. On Hopper, explicitly select `--attention-backend flashmla`
  or `mla` with `--kv-cache-dtype bfloat16`. AMD uses the `mla` backend.
- `tokenspeed serve` auto-selects the `kimi_k3` reasoning and tool-call
  parsers. Explicit parser flags override these defaults.
- The SMG packages pinned by TokenSpeed resolve `moonshotai/Kimi-K3` directly.
  You no longer need a flattened local checkpoint and a separately staged
  remote-code cache.
- K3's target and DSpark draft MLA caches follow the shared `--kv-cache-dtype`
  setting, as with EAGLE3: `fp8` selects FP8; `auto` and `bfloat16` select BF16.
- DSpark proposal blocks use non-causal MLA draft attention. Both the `mla` and
  `trtllm_mla` draft backends preserve every block row during eager execution
  and CUDA graph capture. When K3's 128-token logical cache pages feed the
  64-token TRT-LLM MLA kernel, the backend expands each logical page into its
  two physical kernel pages before draft attention.
- K3 DSpark context injection supports KVP (`--kv-parallel-size > 1`) by
  translating virtual slots into shard-local addresses and masking nonowner
  writes. The selected draft backend must support DCP decode and non-causal
  block attention on the device and cache dtype in use.
- A K3 DFlash2 draft declares `sliding_attention` layers, so it needs a drafter
  backend that applies per-layer sliding windows: `--drafter-attention-backend
  mla`. Those layers dispatch to the CuteDSL windowed decode on Blackwell,
  which walks the KV from the window rather than from token zero, and fall back
  to the portable Triton kernel anywhere its shape gate does not hold. The
  draft's full-attention layer is unaffected either way.
- For Kimi K3, an eight-token verify window uses seven DSpark draft queries.
  The anchor query directly predicts the first draft through the Markov head.
  Do not pad it with an eighth, unused mask row.
- The target model captures features from K3's completed-layer prefix stream
  before the model-level AttnRes mix and final norm, matching the DSpark
  checkpoint's vLLM training and inference contract. A draft trained instead
  against the pre-norm AttnRes mixture declares
  `"aux_hidden_stream": "attn_res"` in its config, and TokenSpeed serves it
  that stream. Feeding a draft the other stream raises nothing and shows up
  only as a lower acceptance rate, so the server logs the choice next to the
  tap ids at startup.
- A draft whose config sets `"fc_norm": true` normalizes each target tap on its
  own before it concatenates and projects the taps, and ships one
  `fc_norm.N.weight` per tap. Declaring it without the weights (or shipping the
  weights without declaring it) fails the load rather than serving an
  identity-weight norm.
- Under tensor parallelism, the TP ranks reduce the draft's final row-parallel
  MLP output before `final_norm` and shared target-head sampling.
- The vision encoder has 12 attention heads. For an 8-way text TP deployment,
  use `--mm-encoder-tp-mode data` so each rank runs the vision encoder at TP1
  on a different whole image.
- The pinned SMG frontend registers Kimi-K3's chat renderer and multimodal
  processor. Preserve the checkpoint's
  `media_proc_cfg.in_patch_limit=65536`. Silently falling back to K2.5's
  16384-patch default reduces OCR resolution.
- KDA recurrent-state pages register for prefix-cache reuse only when a
  prefill chunk ends exactly on a logical cache-page boundary. The engine floors
  `--chunked-prefill-size` to the plan's page grain automatically (logged as
  a warning when it adjusts). The page grain is budget-dependent (such as 1472
  at 32k context, 1536 at 1M), so do not hand-tune the chunk size against a
  hard-coded page value. Prefix hits are page-granular.

### NVIDIA

Serve with expert parallelism (recommended) on 8x B300:

```bash
tokenspeed serve moonshotai/Kimi-K3 \
  --served-model-name kimi-k3 \
  --trust-remote-code \
  --max-model-len 32768 \
  --kv-cache-dtype fp8 \
  --tensor-parallel-size 8 \
  --mm-encoder-tp-mode data \
  --ep-size 8 \
  --moe-backend flashinfer_trtllm \
  --max-num-seqs 32 \
  --disable-kvstore \
  --host 0.0.0.0 \
  --port 8000
```

Plain TP8 (drop `--ep-size 8`) works too. The fused MoE path needs a
Blackwell GPU (B200/B300). On other NVIDIA platforms, use
`--moe-backend triton`.

### AMD

On 8x MI350X/MI355X (gfx950), serve with the Eagle3 draft at TP8 and expert
parallelism disabled. This is the configuration of the per-commit MI35x
50K-input/500-output perf job. Against the speculator-free TP8/EP8 launch
below, TP8/EP1 cuts prefill latency enough to improve end-to-end latency at
concurrency 16, despite a higher per-token decode latency.

```bash
tokenspeed serve moonshotai/Kimi-K3 \
  --served-model-name kimi-k3 \
  --trust-remote-code \
  --max-model-len 65536 \
  --kv-cache-dtype fp8 \
  --tensor-parallel-size 8 \
  --ep-size 1 \
  --mm-encoder-tp-mode data \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path lightseekorg/kimi-k3-eagle3-mla \
  --speculative-num-steps 3 \
  --speculative-num-draft-tokens 4 \
  --speculative-eagle-topk 1 \
  --speculative-draft-model-quantization unquant \
  --eagle3-layers-to-capture 2,46,90 \
  --attention-backend gluon \
  --drafter-attention-backend gluon \
  --moe-backend auto \
  --max-num-seqs 16 \
  --chunked-prefill-size 8192 \
  --max-prefill-tokens 8192 \
  --max-cudagraph-capture-size 16 \
  --cudagraph-capture-sizes 1 2 4 8 16 \
  --disable-prefill-graph \
  --gpu-memory-utilization 0.92 \
  --disable-kvstore \
  --host 0.0.0.0 \
  --port 8000
```

- `gluon` requires Gluon MLA kernels for both the target and its MLA drafter.
  The explicit policy fails fast when the current GPU, dtype, or attention shape
  has no registered Gluon kernel, instead of silently selecting another
  solution. `--attention-backend mla --drafter-attention-backend mla` lets
  TokenSpeed select the MLA kernels automatically.
- `--disable-prefill-graph` skips prefill CUDA graphs, which need 40 buckets on
  top of the decode ones and run out of memory at this memory fraction.
  Speculative decoding runs on the decode graphs.
- To raise `--max-num-seqs`, extend `--cudagraph-capture-sizes` and
  `--max-cudagraph-capture-size` with it.
- AMD defaults to greedy sampling, which ignores per-request `temperature`,
  `top_p`, and `top_k`.

Without speculative decoding, use TP8/EP8. Automatic MoE selection then uses
the specialized Gluon SiTU kernels:

```bash
tokenspeed serve moonshotai/Kimi-K3 \
  --served-model-name kimi-k3 \
  --trust-remote-code \
  --max-model-len 8192 \
  --kv-cache-dtype fp8 \
  --tensor-parallel-size 8 \
  --mm-encoder-tp-mode data \
  --enable-expert-parallel \
  --attention-backend mla \
  --moe-backend auto \
  --max-num-seqs 32 \
  --disable-kvstore \
  --host 0.0.0.0 \
  --port 8000
```

On gfx950, the replicated 7168↔3584 latent projections automatically select
among a one-token Triton GEMV, tuned Gluon GEMMs, and the vendor GEMM according
to the current token count. At TP8/EP8, eligible one-token decode also combines
the routed MXFP4 experts with the shared-expert down projection, then applies
their joint reduction before the fused latent up-projection epilogue. Other
shapes and unsupported layouts retain the ordinary composed path. The fused
sigmoid-bias top-k route supports the full scheduled token count.

For Gluon Petit MegaMoE on one node with 8x gfx950 and MXFP4 expert weights,
use attention DP8 and EP8, with at most 1024 tokens per rank:

```bash
TORCH_NCCL_BLOCKING_WAIT=1 tokenspeed serve moonshotai/Kimi-K3 \
  --trust-remote-code --dtype bfloat16 \
  --tensor-parallel-size 1 --data-parallel-size 8 --ep-size 8 \
  --attention-backend mla --kv-cache-dtype fp8 \
  --moe-backend gluon_petit --all2all-backend gluon_petit \
  --max-model-len 8192 --max-num-seqs 32 \
  --chunked-prefill-size 1024 --max-prefill-tokens 1024 \
  --disable-kvstore --disable-autotune
```

## Kimi K3.1 Pro {#kimi-k3-1-pro}

Kimi-K3.1 (`KimiK31ForConditionalGeneration`) is Kimi-K3 with a DSA lightning
indexer on each of its 24 MLA layers: every MLA layer attends only the 2048
history tokens (`index_topk`) its own indexer selects. The KDA layers, the
MoE, the vision encoder, the parsers, and the cache family are Kimi-K3's, so
the [Kimi K3](#kimi-k3) notes apply unless a note below says otherwise.

Notes:

- Leave `--attention-backend` unset (or pass `dsa`): the MLA layers then run
  the `dsa` sparse-MLA backend inside the KDA hybrid wrapper. The dense MLA
  backends do not run the indexer.
- Under attention DP with MoE EP, `--moe-backend mega_moe
  --all2all-backend none` runs the MXFP4 routed experts through FlashInfer's
  Kimi K3 MegaMoE instead of the all-to-all transport and the TRT-LLM kernel.
- The indexer keys live in an index-K plane beside each MLA layer's latent
  plane in the full-attention cache group, so prefix caching, PD transfer, and
  frees treat them with the latent rows. The plane stores the keys as FP8 with
  one FP32 scale per 128 channels, 132 bytes per token per layer, whatever
  `--kv-cache-dtype` sets for the latent.
- The checkpoint ships no modeling code. The indexer follows DeepSeek-V3.2:
  queries from the normalized MLA q latent, LayerNorm keys without RoPE, and
  per-head ReLU scores weighted by `weights_proj`. Loading validates
  `dsa_config` against that and fails on anything else, on an indexer tensor
  without a parameter, and on an indexer parameter the checkpoint does not
  fill.
- Speculative verify takes up to 8 query rows per request on Blackwell and
  up to 6 on gfx950.
- The DSA layers run attention TP only; TokenSpeed refuses the Kimi-K3 QKV
  and output projection TP subgroups at startup.
- On NVIDIA, prefill CUDA graphs replay with the DSA attention at eager
  breaks on the PD prefill role (with `--disaggregation-layerwise-interval 0`)
  and on the aggregated role, mixed rounds included; elsewhere prefill runs
  eager. `--disable-prefill-graph` turns them off. On the
  aggregated role the default bucket ladder takes about 7.5 GB more per GPU,
  out of the KV cache, and adds about 7 minutes to startup;
  `--prefill-graph-capture-token-sizes` captures fewer buckets for less.
- The NVIDIA command below captures each prefill bucket for 1 and for up to
  64 requests (`--prefill-graph-capture-batch-sizes 1 64`), so a prefill of
  several requests also runs its KDA layers inside the graph instead of at
  eager breaks. On 2 GB300 nodes with the MLA preview draft, this cut the
  time-to-first-token of 2 to 64 concurrent short prompts by 40% to 55%, for
  about 0.7 GB less KV cache per GPU and 2 to 3 more minutes of startup.
- The earlier MLA preview draft (`Inferact/Kimi-K3.1-Pro-DSpark-preview`)
  proposes up to 7 tokens per step: its checkpoint sets 7 drafts with
  `--speculative-num-draft-tokens 8` by default, and explicit widths draft
  fewer (`--speculative-num-steps 3 --speculative-num-draft-tokens 4`).
  Unlike Kimi-K3's draft, it attends causally within its block (its config
  sets `dflash_config.causal`). `--drafter-attention-backend tokenspeed_mla`,
  `mla` and `gluon` run causal blocks, the last two under KVP too; the other
  MLA drafter backends refuse the draft at startup.
- The released Kimi-K3.1 DSpark draft (`Inferact/Kimi-K3.1-Pro-DSpark`) is
  saved by the `speculators` library. TokenSpeed converts its config to the
  DFlash layout at load time: draft layers from `transformer_layer_config`,
  target taps one below each `aux_hidden_state_layer_ids` entry, and the mask
  token, whose trained embedding row replaces the target's. Its five GQA
  layers slide over a 2048-token window and attend causally within the block,
  so serve it with `--drafter-attention-backend mha`, which also runs it
  under KVP. Its `block_size` of 7 is
  the number of drafted tokens, so the verify window is one larger
  (`--speculative-num-draft-tokens 8`). Other `speculators` DSpark drafts
  load the same way.
- A checkpoint with a Python XTML encoder and no Jinja chat template needs
  its tokenizer's `apply_chat_template` to encode messages. Pass the token
  IDs as `input_ids` to the native `/generate` endpoint.

### NVIDIA

Install `flash-linear-attention` for the KDA layers, as for
[Kimi K3](#kimi-k3), then serve with the DSpark draft on 8 Blackwell GPUs.
On 2 nodes of 4 Vera Rubin (SM107) GPUs it serves with
`--kv-parallel-size 8 --decode-context-parallel-size 8` added.
There, adding `--ep-size 2 --moe-tp-size 4`
([mixed MoE TP and EP](../serving/parallelism.md#mixed-moe-tp-and-ep)) cut the
decode step by 3 to 5% at 16 to 64 concurrent requests and the time to first
token of 8k- and 16k-token prompts by about 3.5%, but it turns off the Kimi-K3
decode chain, which needs MoE EP 1, so 8 concurrent requests decode about 8%
slower.
For a deployment on 2 nodes with 4 GPUs each, start each node with the command
below plus
`--nnodes 2 --node-rank <rank> --dist-init-addr <first-node>:<port>`, where
`<rank>` is the node's rank (`0` on the first node, `1` on the second) and
`<first-node>:<port>` is the first node's address and a free port on it. Drop
the 4 speculative flags to serve without the draft. The context length is the
checkpoint's 1,048,576 tokens.

```bash
tokenspeed serve moonshotai/Kimi-K3.1-Pro \
  --served-model-name kimi-k3.1 \
  --trust-remote-code \
  --kv-cache-dtype fp8 \
  --tensor-parallel-size 8 \
  --mm-encoder-tp-mode data \
  --moe-backend flashinfer_trtllm \
  --max-num-seqs 64 \
  --prefill-graph-capture-batch-sizes 1 64 \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path Inferact/Kimi-K3.1-Pro-DSpark \
  --speculative-num-draft-tokens 8 \
  --drafter-attention-backend mha \
  --host 0.0.0.0 \
  --port 8000
```

### AMD

On 8x MI350X/MI355X (gfx950), serve at TP8 with KV parallelism 8 and the
released Kimi-K3.1 DSpark draft. CI's Kimi-K3.1 AMD accuracy and performance
jobs serve this same command, and `test/ci_system/test_eval_configs.py` fails
if the two drift apart.

```bash
GPU_MAX_HW_QUEUES=2 tokenspeed serve moonshotai/Kimi-K3.1-Pro \
  --served-model-name kimi-k3.1 \
  --trust-remote-code \
  --max-model-len 131072 \
  --kv-cache-dtype fp8 \
  --dsa-index-k-format mxfp4 \
  --tensor-parallel-size 8 \
  --mm-encoder-tp-mode data \
  --kv-parallel-size 8 \
  --decode-context-parallel-size 8 \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path Inferact/Kimi-K3.1-Pro-DSpark \
  --speculative-num-steps 5 \
  --drafter-attention-backend mha \
  --prefill-graph-max-tokens 3072 \
  --prefill-graph-capture-token-sizes 256 512 1024 1536 2048 3072 \
  --disable-kvstore \
  --enable-startup-requests \
  --host 0.0.0.0 \
  --port 8000
```

- The rest comes from the defaults: TP8 without expert parallelism, automatic
  MoE selection, the `dsa` attention backend, an 8192-token prefill budget,
  `--gpu-memory-utilization 0.95`, prefix caching, and CUDA graph capture sizes
  up to the speculative `--max-num-seqs` default.
- `--max-model-len 131072` caps requests at 128K tokens. Raise it for longer
  prompts; at the checkpoint's full 1M context the speculative verify padding
  runs past the RoPE tables, and the server warns at startup.
- `--mm-encoder-tp-mode data`: the vision encoder's 12 heads don't split 8
  ways, so each GPU keeps a copy of the encoder and encodes whole images.
- `--kv-parallel-size 8 --decode-context-parallel-size 8`: each GPU stores one
  eighth of every request's full-attention pages, and decode attends each GPU's
  share of the selected keys. See
  [KV parallelism](../serving/parallelism.md#kv-parallelism).
- `--dsa-index-k-format mxfp4` stores the indexer keys as MXFP4 (68 bytes per
  token per layer instead of FP8's 132) and scores them against MXFP4 queries.
- `--speculative-num-steps 5` drafts 5 tokens per step (a 6-token verify
  window) instead of the draft checkpoint's 7, which suits many concurrent
  requests better than a single one. A step count equal to the default of 3
  doesn't override the checkpoint; pass `--speculative-num-draft-tokens 4`
  with it.
- `--drafter-attention-backend mha` runs the released draft's sliding-window
  GQA layers, causally within the block and under KVP (see the draft notes
  above).
- Prefill CUDA graphs replay under KV parallelism too, with the DSA attention
  and the KV history gather at eager breaks. `--prefill-graph-max-tokens 3072`
  captures only chunks of up to 3072 new tokens; longer chunks run faster eager.
  `--prefill-graph-capture-token-sizes` captures 6 buckets instead of the
  default ladder's 44, which reserves about 10 GB per GPU at startup and
  leaves too few KV cache blocks with KV parallelism at a 1M-token context.
- `GPU_MAX_HW_QUEUES=2` gives each stream priority one hardware queue per
  compute pipe. With ROCm's default of 4, two queues share a pipe, so
  prefill's high-priority side kernels can wait behind the forward's GEMMs.
- `--enable-startup-requests` has the engine serve a few requests of its own
  before it reports ready, so eager prefill and the request bookkeeping are
  compiled before the first client request instead of during it.
- `--disable-kvstore` turns off the host-memory KV tier; prefix caching on the
  GPU stays on.
- The Kimi-K3 AMD note on greedy sampling applies.

## GLM5 / GLM5.2

GLM5 launches usually need remote code, long context, expert parallelism, FP8 KV
cache, and the TRTLLM MoE backend. GLM5.2 FP8 is available on Hugging Face as
`zai-org/GLM-5.2-FP8`. TokenSpeed defaults the reasoning parser to `glm45`.
Pass an explicit parser flag to override it. GLM5 DSA prefill planning reuses
the host-side request lengths and the packed page/row plan across full-indexer
layers. When integrating a custom attention backend, keep the
scheduler-provided CPU length mirrors populated to avoid device
synchronization in this path.

```bash
tokenspeed serve zai-org/GLM-5.2-FP8 \
  --served-model-name glm-5.2 \
  --trust-remote-code \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --moe-backend flashinfer_trtllm \
  --kv-cache-dtype fp8 \
  --max-model-len 262144 \
  --chunked-prefill-size 8192 \
  --max-num-seqs 128 \
  --host 0.0.0.0 \
  --port 8000
```

## GLM 5.3

GLM-5.3 follows the GLM-5.2 DSA serving path. Its base checkpoint includes the
NextN draft layer, so MTP does not require a separate draft checkpoint.

### NVIDIA

```bash
ts serve zai-org/GLM-5.3 \
  --served-model-name glm-5.3 \
  --trust-remote-code \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --moe-backend flashinfer_trtllm \
  --kv-cache-dtype fp8 \
  --max-model-len 262144 \
  --max-num-seqs 128 \
  --draft-model-path-use-base \
  --speculative-algorithm MTP \
  --speculative-num-steps 3
```

### AMD

On MI350X/MI355X (gfx950), serve the
[AMD Quark MXFP4](https://huggingface.co/amd/GLM-5.3-Quark-MXFP4-AttnFP8)
checkpoint. It stores the MLPs and experts in MXFP4 and the attention
projections in block FP8. Pass `--quantization mxfp4` and disable expert
parallelism with `--ep-size 1`. Pass `--sampling-backend triton`: without it
AMD defaults to greedy sampling, which ignores per-request `temperature`,
`top_p`, and `top_k`.

```bash
ts serve amd/GLM-5.3-Quark-MXFP4-AttnFP8 \
  --served-model-name glm-5.3 \
  --trust-remote-code \
  --quantization mxfp4 \
  --tensor-parallel-size 8 \
  --ep-size 1 \
  --kv-cache-dtype fp8 \
  --max-model-len 262144 \
  --max-num-seqs 128 \
  --sampling-backend triton \
  --draft-model-path-use-base \
  --speculative-algorithm MTP \
  --speculative-num-steps 3
```

## GLM 5.3 Flash

GLM-5.3-Flash automatically configures its KDA/DSA backends and supports MTP from
the base checkpoint.

Install `ffmpeg` before serving multimodal requests:

```bash
apt-get update && apt-get install -y ffmpeg
```

On platforms without DeepGEMM, four-stream mHC uses a portable Triton path and
switches to its tiled prefill projection above 256 tokens.

### NVIDIA

```bash
ts serve zai-org/GLM-5.3-Flash \
  --trust-remote-code \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --moe-backend flashinfer_trtllm \
  --kv-cache-dtype fp8 \
  --draft-model-path-use-base \
  --speculative-algorithm MTP \
  --speculative-num-steps 2 \
  --speculative-num-draft-tokens 3
```

### AMD

On MI350X/MI355X (gfx950), serve the
[AMD Quark MXFP4](https://huggingface.co/amd/GLM-5.3-Flash-Quark-MXFP4)
checkpoint with `--quantization mxfp4`, tensor parallel size 4, and expert
parallelism disabled. The checkpoint mixes MXFP4 and block-FP8 layers; its
MXFP4 routed experts run the clamped SwiGLU on the gfx950 Gluon kernel. Pass
`--sampling-backend triton`: without it AMD defaults to greedy sampling, which
ignores per-request `temperature`, `top_p`, and `top_k`.

```bash
ts serve \
  --model amd/GLM-5.3-Flash-Quark-MXFP4 \
  --trust-remote-code \
  --quantization mxfp4 \
  --attn-tp-size 4 \
  --ep-size 1 \
  --kv-cache-dtype fp8 \
  --max-model-len 65536 \
  --max-num-seqs 16 \
  --max-total-tokens 1048576 \
  --chunked-prefill-size 8192 \
  --max-prefill-tokens 8192 \
  --max-cudagraph-capture-size 16 \
  --cudagraph-capture-sizes 1 2 4 8 16 \
  --sampling-backend triton \
  --speculative-algorithm MTP \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4
```

`--max-total-tokens 1048576` holds sixteen concurrent 50K-token requests in the
KV cache on four GPUs; a 524288-token budget queues some of them.

## Qwen3 dense / Qwen3 30B-A3B

Qwen2, dense Qwen3, and Qwen3 MoE checkpoints use different architecture names.
For Qwen3 30B-A3B, the Hugging Face config advertises `qwen3_moe` and
`Qwen3MoeForCausalLM`, so launch it as a MoE model.

### Qwen3-0.6B on Ascend NPU

The [NPU model CI task](../../test/ci/eval/qwen3-0.6b-evalscope-gsm8k-npu.yaml)
runs unquantized Qwen3-0.6B on one NPU with BF16 weights, paged MHA, eager
prefill and decode, and greedy sampling. Use the prepared ARM64/Python 3.12
stack described in the [NPU kernel setup](https://github.com/lightseekorg/tokenspeed/blob/main/tokenspeed-kernel-npu/README.md#development-environment).
The source installer builds the native engine and installs the runtime's
pinned dependencies, including SMG, while preserving the image's accelerator
packages.

From the repository root, with the CANN environment already loaded and one NPU
allocated to the process:

```bash
bash test/ci_system/install_deps_npu.sh
export PYTHONPATH="$PWD/python:$PWD/tokenspeed-kernel/python:$PWD/tokenspeed-kernel-npu/python:$PWD/tokenspeed-scheduler/python${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
export TORCH_HCCL_ZERO_COPY=0
export TASK_QUEUE_ENABLE=1
export ASCEND_LAUNCH_BLOCKING=0

# CI mounts this checkpoint read-only; use your local checkpoint path otherwise.
MODEL_PATH=/data/weights/Qwen3-0.6B
test -r "$MODEL_PATH/config.json"
python3 -m tokenspeed.cli serve \
  --model "$MODEL_PATH" \
  --served-model-name Qwen3-0.6B \
  --device npu --tensor-parallel-size 1 --dtype bfloat16 \
  --attention-backend mha --sampling-backend greedy \
  --disable-prefill-graph --enforce-eager --disable-pdl \
  --max-model-len 4096 --max-num-seqs 4 --max-total-tokens 16384 \
  --host 127.0.0.1 --port 8000
```

The task requires pre-staged weights and does not download the model. The
standard `mha` backend selects registered Ascend kernels. `--enforce-eager`
disables decode ACL Graphs in this CI configuration; it is intentional.
ACL Graph capture is a separate mode with its own capture-size and capacity
validation, and is not exercised by this task.

Because `--sampling-backend greedy` performs argmax, use `temperature=0`;
request-level `top_p` and `top_k` do not turn it into stochastic sampling.
After `/readiness` succeeds, use the served model name in requests:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3-0.6B",
    "messages": [{"role": "user", "content": "What is 2 + 2?"}],
    "temperature": 0,
    "max_tokens": 64,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

The separate GSM8K task uses the same server configuration and evaluates the
first 100 examples with four concurrent requests, thinking disabled and a
1,024-token generation limit. Its 0.60 accuracy floor is a bounded regression
check, not a full benchmark claim. See [NPU CI](../npu-operator-ci.md#qwen3-model-evaluation)
for triggers, installation behavior and reports. Multi-NPU and ACL Graph
configurations need their own validation; the single-NPU eager task does not
establish their coverage.

```bash
tokenspeed serve Qwen/Qwen3-30B-A3B \
  --served-model-name qwen3-30b-a3b \
  --tensor-parallel-size 2 \
  --enable-expert-parallel \
  --moe-backend flashinfer_cutlass \
  --max-model-len 40960 \
  --reasoning-parser qwen3 \
  --host 0.0.0.0 \
  --port 8000
```

## Qwen3.8

Qwen3.8 shares the hybrid linear-attention (GDN) / full-attention layer
pattern with Qwen3.5.

### Qwen3.8-2.4T-A95B

Qwen3.8-max needs 16 GPUs, so it runs on two 8-GPU nodes. Launch
`tokenspeed serve` on every node with the same command, changing only
`--node-rank`. Every node points `--dist-init-addr` at node 0, which is the
only rank that serves the HTTP API. See [Parallelism](../serving/parallelism.md)
for the multi-node rules.

This family has no parser auto-selection, so set `--reasoning-parser` and
`--tool-call-parser` explicitly. `--speculative-algorithm MTP` without
`--speculative-draft-model-path` drafts from the base checkpoint. Set
`--dist-init-addr` to node 0's own address and port throughout
(`<node0-host>:25000` below).

#### TP16

One replica across both nodes. `--ep-size` defaults to 1, so the experts stay
tensor-parallel over the full world and all-to-all stays out of the path. Keep
`--moe-backend auto`: the block-scale FP8 `deep_gemm` experts implement only the
DeepEP legs and are unavailable without `--all2all-backend deepep`.

```bash
# node 0 (serves the HTTP API)
tokenspeed serve Qwen/Qwen3.8-2.4T-A95B \
  --served-model-name Qwen/Qwen3.8-2.4T-A95B \
  --nnodes 2 --node-rank 0 --nprocs-per-node 8 --world-size 16 \
  --dist-init-addr <node0-host>:25000 \
  --attn-tp-size 16 \
  --moe-backend auto \
  --quantization fp8 --kv-cache-dtype fp8 \
  --attention-backend trtllm \
  --chunked-prefill-size 8192 \
  --max-num-seqs 128 \
  --speculative-algorithm MTP --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --reasoning-parser qwen3_thinking --tool-call-parser qwen_coder \
  --host 0.0.0.0 --port 8000

# node 1 (same command, --node-rank 1)
tokenspeed serve Qwen/Qwen3.8-2.4T-A95B \
  --served-model-name Qwen/Qwen3.8-2.4T-A95B \
  --nnodes 2 --node-rank 1 --nprocs-per-node 8 --world-size 16 \
  --dist-init-addr <node0-host>:25000 \
  --attn-tp-size 16 \
  --moe-backend auto \
  --quantization fp8 --kv-cache-dtype fp8 \
  --attention-backend trtllm \
  --chunked-prefill-size 8192 \
  --max-num-seqs 128 \
  --speculative-algorithm MTP --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --reasoning-parser qwen3_thinking --tool-call-parser qwen_coder \
  --host 0.0.0.0 --port 8000
```

#### TP8 DP2 EP16 (DeepEP)

Two TP8 attention replicas, experts sharded across all 16 ranks, and expert
routing on DeepEP dispatch/combine instead of all-gather:

```bash
# node 0 (serves the HTTP API)
tokenspeed serve Qwen/Qwen3.8-2.4T-A95B \
  --served-model-name Qwen/Qwen3.8-2.4T-A95B \
  --nnodes 2 --node-rank 0 --nprocs-per-node 8 --world-size 16 \
  --dist-init-addr <node0-host>:25000 \
  --attn-tp-size 8 --data-parallel-size 2 --ep-size 16 \
  --moe-backend deep_gemm \
  --all2all-backend deepep --deepep-mode auto \
  --low-latency-max-num-tokens-per-gpu 64 \
  --quantization fp8 --kv-cache-dtype fp8 \
  --attention-backend trtllm \
  --chunked-prefill-size 8192 \
  --max-num-seqs 128 \
  --speculative-algorithm MTP --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --reasoning-parser qwen3_thinking --tool-call-parser qwen_coder \
  --host 0.0.0.0 --port 8000

# node 1 (same command, --node-rank 1)
tokenspeed serve Qwen/Qwen3.8-2.4T-A95B \
  --served-model-name Qwen/Qwen3.8-2.4T-A95B \
  --nnodes 2 --node-rank 1 --nprocs-per-node 8 --world-size 16 \
  --dist-init-addr <node0-host>:25000 \
  --attn-tp-size 8 --data-parallel-size 2 --ep-size 16 \
  --moe-backend deep_gemm \
  --all2all-backend deepep --deepep-mode auto \
  --low-latency-max-num-tokens-per-gpu 64 \
  --quantization fp8 --kv-cache-dtype fp8 \
  --attention-backend trtllm \
  --chunked-prefill-size 8192 \
  --max-num-seqs 128 \
  --speculative-algorithm MTP --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --reasoning-parser qwen3_thinking --tool-call-parser qwen_coder \
  --host 0.0.0.0 --port 8000
```

Notes:

- `--low-latency-max-num-tokens-per-gpu` sizes DeepEP's NVSHMEM heap (roughly
  2.0 GB at 64, 8.1 GB at 256), and startup claims that heap after profiling
  the KV pool. An oversized value therefore fails late, when the first
  dispatch runs out of fabric memory. Size it to the real per-rank decode
  token bound and no lower: the runtime rejects a batch above the capacity
  rather than truncating it.
- Internode DeepEP rides NVSHMEM IBGDA. On a RoCE fabric, mirror the NCCL
  values into `NVSHMEM_IB_GID_INDEX`, `NVSHMEM_IB_TRAFFIC_CLASS`, and
  `NVSHMEM_IB_SL`, and point `NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME` at the same
  interface as `NCCL_SOCKET_IFNAME`.

#### Choosing a layout

- TP16 has the lower TTFT and TPOT at batch 1-2: no dispatch/combine hop, and
  the single replica owns the whole batch.
- The DeepEP layout pulls ahead from mid batch up, where its expert kernels and
  the second attention replica both pay off.

### Qwen3.8-27B

A dense 27B-class Qwen3.8 FP8 checkpoint on a single GPU, with self-speculative
MTP (the draft model path points at the same checkpoint):

```bash
tokenspeed serve Qwen/Qwen3.8-27B-FP8 \
  --served-model-name Qwen/Qwen3.8-27B-FP8 \
  --world-size 1 \
  --attention-backend trtllm \
  --moe-backend flashinfer_trtllm \
  --chunked-prefill-size 8192 \
  --max-model-len 262144 \
  --max-num-seqs 128 \
  --kv-cache-dtype fp8_e4m3 \
  --speculative-algorithm MTP \
  --speculative-draft-model-path Qwen/Qwen3.8-27B-FP8 \
  --speculative-num-steps 3
```

## Qwen4

### Qwen4-35B-A3B

Serve Qwen4-35B-A3B on a single NVIDIA Blackwell or Hopper GPU with a
TokenSpeed build that supports Qwen4 MoE and NVFP4 KV cache. Use a checkpoint
with QSA in both the target model and its MTP head. Host KVStore is enabled
by default.

#### FP8 weights

The following command uses `flashinfer_trtllm` on Blackwell. On Hopper, set
`--moe-backend flashinfer_cutlass`.

```bash
ts serve \
    --model /path/to/Qwen4-35B-A3B-FP8 \
    --trust-remote-code \
    --tensor-parallel-size 1 \
    --quantization fp8 \
    --moe-backend flashinfer_trtllm \
    --kv-cache-dtype nvfp4 \
    --speculative-algorithm MTP \
    --speculative-num-steps 3
```

#### BF16 weights

```bash
ts serve \
    --model /path/to/Qwen4-35B-A3B \
    --trust-remote-code \
    --tensor-parallel-size 1 \
    --moe-backend flashinfer_cutlass \
    --kv-cache-dtype nvfp4 \
    --speculative-algorithm MTP \
    --speculative-num-steps 3
```

In both commands, replace `/path/to/Qwen4-35B-A3B...` with the local
directory containing the corresponding FP8 or BF16 checkpoint.

#### AMD

On AMD MI350X/MI355X (gfx950), serve an AMD Quark checkpoint made with the
Qwen3.8 Flash Next recipes, which apply unchanged to the Qwen4 MoE layout:

- MXFP4: routed and shared experts in MXFP4 with dynamic MXFP4 activations,
  everything else in BF16 (the `amd/Qwen3.8-Flash-Next-Quark-MXFP4` script).
- MXFP4-AttnFP8-PLEFP8: also FP8 attention and linear-attention projections,
  MXFP4 MTP experts and a per-tensor FP8 PLE table with one scale for all
  shards (the `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8` script).

One GPU at TP1:

```bash
ts serve \
    --model /path/to/Qwen4-35B-A3B-Quark-MXFP4 \
    --trust-remote-code \
    --tokenizer-path /path/to/Qwen4-35B-A3B-Quark-MXFP4/tokenizer-compat \
    --chat-template /path/to/Qwen4-35B-A3B-Quark-MXFP4/tokenizer-compat/chat_template.jinja \
    --tensor-parallel-size 1 \
    --quantization mxfp4 \
    --max-num-seqs <N> \
    --max-cudagraph-capture-size <N> \
    --mamba-ssm-dtype bfloat16 \
    --speculative-algorithm MTP \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --speculative-draft-lm-head-quantization fp8_weight_only \
    --speculative-draft-moe-quantization mxfp4
```

- The gateway reads the conventional tokenizer and Jinja chat template that
  the checkpoint ships under `tokenizer-compat/`. It can produce different
  token IDs than the reference encoder when user text contains
  control-token-like strings such as `<think>`.
- `--speculative-draft-moe-quantization mxfp4` applies to the MXFP4 checkpoint
  only: the MXFP4-AttnFP8-PLEFP8 checkpoint already holds MXFP4 MTP experts,
  and the flag is refused for it.
- Keep ReplaySSM, the default: `--disable-replay-ssm` decodes slower here.
- `--max-model-len 1048564` serves the checkpoint's full 1,048,576 positions
  with MTP: speculative verify may write 3 verify widths (12 positions) past a
  request's context, and the RoPE table holds 1,048,576 positions, so the
  limit is the table minus that pad. `--max-model-len 1048576` starts with a
  warning that the pad indexes past the table (reads of a finished request's
  dead KV only). The limit does not change decode speed.
- N independent replicas in one server: add `--data-parallel-size N
  --dist-init-addr 127.0.0.1:<port> --moe-tp-size 1 --ple-table-layout
  attn_tp_sharded` and set `--max-num-seqs` to N times the per-GPU batch. With
  the defaults the ranks share MoE tensor parallelism and a sharded PLE table,
  so every layer runs cross-rank collectives and each rank decodes about 45%
  slower per cycle at 64 requests per GPU (DP4). With these two flags no
  forward spans ranks: each rank advances on its own (no per-round agreement)
  and captures and replays its decode graphs, prefill graphs (inline GDN, PLE
  and QSA variants included) and MTP draft extend graphs like a TP1 server.
  Per GPU this matches a TP1 server in steady decode, GSM8K churn throughput,
  time to first token and accuracy (measured at DP2, 8 to 64 requests per
  GPU). Each rank holds the whole PLE table (about 2% less KV cache than TP1).
  The gateway places each request on a rank itself (`data_parallel_rank` is not
  honored), so a repeated prefix hits the prefix cache only when it lands on
  the rank that holds it.
- Three draft steps are the fastest MTP depth here at 1 to 64 concurrent
  requests; 2 steps are a few percent slower and 4 or 5 steps 10 to 20%
  slower. `--speculative-eagle-topk` above 1 is not supported: these
  backends have no tree verify.
- Add `--sampling-backend triton` to apply request temperature, top-p and
  top-k: without it AMD defaults to greedy sampling. It adds about 0.3 to
  0.5 ms to the decode cycle, and sampled drafts are accepted a little less
  often.
- Many short requests make prefill rounds, which pause every running decode,
  a large share of the time. `--prefill-decode-interval 4` admits new requests
  every fourth decode round instead: about 5% more throughput at 32 and 64
  concurrent requests for a two to three times longer p95 time to first
  token, and no gain at 8 or 16.
- When several short requests arrive together, add
  `--prefill-graph-capture-batch-sizes 4 8 16 32`: a prefill round of 8 or 16
  requests then replays one graph instead of taking eager breaks, about 15 ms
  less time to first token for 100-token prompts, at no throughput cost.
- Prefill CUDA graphs run the 30 GDN layers and the PLE layer inside the graph
  for a prefill round of up to 4 requests (the default
  `--prefill-graph-capture-batch-sizes`) that fits its token bucket with one
  padding token per unused request slot; on buckets up to 4096 tokens the QSA
  indexer and the full-attention layers run inside it too, so a short prefill
  replays one graph. Startup captures every prefill bucket a second time for
  this, about 20 s more and about 4 GB more graph memory, taken from the KV
  cache. A round of more requests, a mixed round, or one over the largest
  bucket runs these layers at eager breaks. The MTP draft's extend round runs
  its indexer and attention inside its decode-step graphs.
- `--decode-monokernel` runs each target layer of a decode step of one or
  two requests (the 3-step MTP verify of 4 or 8 rows) as one gfx950 launch,
  the Qwen4-Exp monokernels at this checkpoint's dimensions (both
  checkpoints), and the MTP draft layer of a draft step of up to 8 requests.
  One request decodes about 30% faster (a 3.8 instead of 5.1 ms cycle), two
  about 5% faster, four to eight 1-3% faster; larger batches keep the regular
  path. Keep `--speculative-draft-moe-quantization mxfp4` with it on the
  MXFP4 checkpoint: the draft's monokernel reads the MXFP4 routed and shared
  experts.
- `--kv-cache-dtype fp8_e4m3` halves the attention KV cache, which bounds
  how many long requests fit: at TP1 it serves 64 requests of 128K tokens,
  16 of 512K and 12 of 1M (BF16: 56, 14 and 6), with decode cycles equal or
  up to 5% shorter at 60K tokens and more (the sparse attention reads half
  the bytes). GSM8K accuracy and long-context retrieval are unchanged.
- The host KV cache, state checkpoint and PLE options of the Qwen3.8 Flash
  Next AMD recipe below apply unchanged.

## Qwen3.8 Flash Next

Qwen3.8-Flash-Next is a multimodal MoE model and an early preview of the
Qwen4 architecture, playing for Qwen4 the role Qwen3-Next played for Qwen3.5.
It pairs a 125B-parameter main model with 51B of N-gram embeddings (6B
activated per token), supports 262,144 tokens of context natively and 1M with
YaRN, and upgrades four axes of the hybrid design:

- GDN + QSA hybrid attention
- 4-branch Gated Residual
- N-gram (predictive latent) embeddings
- Muon optimization

In TokenSpeed it runs as a hybrid linear-attention (GDN) / full-attention model
with optional predictive latent embeddings (PLE), optional QSA sparse
attention, and a one-layer MTP draft. Dense and MoE checkpoints share the same
launch command.

### NVIDIA

```bash
ts serve \
    --model Qwen/Qwen3.8-Flash-Next-FP8 \
    --trust-remote-code \
    --tensor-parallel-size 4 \
    --quantization fp8 \
    --moe-backend flashinfer_trtllm \
    --speculative-algorithm MTP \
    --speculative-num-steps 3
```

On SM107, also set `FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN=0` (FlashInfer
0.7.4) in the server's environment. It changes which routing kernels FlashInfer
runs for this model's routes (512 experts, top-10, softmax). By default, from
32 to 256 tokens per MoE call, FlashInfer splits routing into a
block-per-token top-k kernel and a permutation kernel; with the variable set,
it runs one fused single-cluster kernel. With the variable set, from 257 to
1024 tokens it uses the warp-per-token top-k kernel instead of the
block-per-token one. Calls below 32
or above 1024 tokens are unchanged, and the routed experts and weights are
bit-identical either way. With MTP 3 steps, the target's MoE calls route 4
tokens per request, so a batch of 8 requests makes 32-token calls.

FlashInfer's default for this route comes from a routing-only sweep that
covered SM100 and SM103 as well, and FlashInfer labels the variable a
benchmarking override. The timings below were measured only on SM107, with the
NVFP4 checkpoint at TP1 (BF16 router logits), so they are not a measurement of
the FP8 command above; the token ranges, which depend only on the expert count,
top-k and token count, are the same for it. FlashInfer reads the variable once
per process for all of its custom (non-grouped) routing, whose default was
tuned across expert counts and top-k, so set it only for this model.

Routing per MoE layer below runs from the end of the hyper-connection mix to
the start of FC1:

| decode batch | routing per MoE layer | decode step |
|---|---|---|
| 1 | 4.4 -> 4.4 us | -0.6% (noise) |
| 8 | 13.3 -> 9.2 us | -3.5% (median of 3 runs) |
| 32 | 15.7 -> 12.0 us | -2.9% |
| 64 | 18.3 -> 15.3 us | -1.3% |
| 128 | 21.0 -> 20.7 us | -0.1% |

A 16k-token prefill chunk is unchanged.

The GSM8K CI task serves the NVFP4 checkpoint on two B200 GPUs with MTP3
and BF16 recurrent state. It enables `--enable-deferred-gdn-state` and
requires at least 96% accuracy on the GSM8K test split.
[Task configuration](../../test/ci/eval/qwen3.8-flash-next-nvfp4-deferred-gdn-evalscope-gsm8k.yaml)

### AMD

On AMD MI350X/MI355X (gfx950), serve the
[AMD Quark MXFP4](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4)
checkpoint, which quantizes the routed and shared experts to MXFP4 and keeps
the rest, including the MTP layer, in BF16.

#### One GPU

For multi-turn agentic traffic (long, mostly reused prompts) serve one
replica per GPU at TP1. The flags common to every concurrency:

```bash
ts serve \
    --model amd/Qwen3.8-Flash-Next-Quark-MXFP4 \
    --trust-remote-code \
    --tensor-parallel-size 1 \
    --quantization mxfp4 \
    --max-model-len 262144 \
    --max-num-seqs <N> \
    --max-cudagraph-capture-size <N> \
    --mamba-ssm-dtype bfloat16 \
    --kvstore-size <host GB per GPU> \
    --kvstore-write-policy write_back \
    --enable-state-checkpoint-in-forward \
    --checkpoint-retention-requests 0 \
    --retraction-snapshot-host-gb 4 \
    --speculative-algorithm MTP \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    <per-concurrency flags below>
```

- The Host KV cache, not device kernels, decides throughput here: the next
  turn of a conversation reuses its earlier prompt after the Device cache has
  evicted it. `write_back` copies only evicted pages to Host, and
  `--enable-state-checkpoint-in-forward` keeps a GDN state at each prompt's
  last page boundary so the next turn resumes there instead of recomputing
  the prompt. Size `--kvstore-size` so that it, the retraction snapshot pool
  (`--retraction-snapshot-host-gb`) and the offloaded PLE table fit in the
  host memory per GPU with headroom; TokenSpeed's B300 AgentX recipe uses
  236 GB with a 4 GB snapshot pool. See the compaction stalls under Two GPUs.
- Set `--max-num-seqs` above the target concurrency; the settings below were
  tuned with about twice the concurrency.

| Concurrency | Per-concurrency flags |
|---|---|
| 1-2 | `--decode-monokernel --speculative-draft-lm-head-quantization fp8_weight_only --hf-overrides '{"ple_embed_dtype":"float8_e4m3fn","ple_offload_embedding":false}'` |
| 4-16 | `--speculative-draft-lm-head-quantization fp8_weight_only --speculative-draft-moe-quantization mxfp4 --hf-overrides '{"ple_embed_dtype":"float8_e4m3fn","ple_offload_embedding":true}'` |
| 24-32 | as 4-16, plus `--kv-cache-dtype fp8_e4m3` |
| 48 and up | `--speculative-draft-moe-quantization mxfp4 --kv-cache-dtype fp8_e4m3 --hf-overrides '{"ple_embed_dtype":"float8_e4m3fn","ple_offload_embedding":true}'` |

- At one or two requests the decode monokernel runs each layer of the verify
  and draft steps in one launch. It reads the PLE table from device memory,
  so keep the FP8 table on the GPU.
- From four requests up, KV capacity bounds throughput, so keep other device
  memory small: the FP8 PLE table stays in pinned host memory, and from 24
  requests up the KV cache is FP8.
- The FP8 draft LM head speeds up draft steps of up to 32 rows and slows
  larger ones, so drop it from 48 requests up.
- Prefill graphs cost device memory per capture bucket rather than per token,
  mostly HIP driver memory held by each instantiated graph. Setting
  `DEBUG_HIP_FORCE_GRAPH_QUEUES=0` in the server environment drops the graph
  queues' per-graph kernel-argument pools and returns that memory to the KV
  cache without a measured speed cost; it is a HIP runtime debug setting, so
  recheck it after a ROCm upgrade. `--disable-prefill-graph` frees more but
  costs prefill throughput; a shorter `--prefill-graph-capture-token-sizes`
  ladder sits between the two.
- Prefill rounds of up to four requests run the GDN, PLE, QSA indexer and
  attention layers inside the prefill graph, so every bucket is captured
  twice: once with them at eager breaks (for larger and mixed rounds) and
  once inline.
  `--prefill-graph-capture-batch-sizes` sets the request counts captured
  inline; each count adds another capture per bucket.

#### Two GPUs

```bash
ts serve \
    --model amd/Qwen3.8-Flash-Next-Quark-MXFP4 \
    --trust-remote-code \
    --tensor-parallel-size 2 \
    --quantization mxfp4 \
    --max-num-seqs 16 \
    --max-cudagraph-capture-size 16 \
    --kvstore-size 32 \
    --speculative-algorithm MTP \
    --speculative-num-steps 3
```

The preceding configuration caps the batch at 16 sequences for latency; raise
`--max-num-seqs` and `--max-cudagraph-capture-size` together for throughput.
Keep ReplaySSM, the default.

`--kvstore-size 32` caps the Host KV cache at 32 GB per GPU. The default
(twice the Device KV, about 96 GB per GPU here) keeps much more Host memory
mapped for the GPU, and while the Linux kernel compacts memory and migrates
those pages, the GPU stalls; on hosts with fragmented memory this showed as
10-30 s pauses during decode. Raise the size if long prefixes are reused
after the Device cache evicts them, or drop the Host cache with
`--disable-kvstore` if they are not. On the host side, disabling proactive
compaction (`sysctl vm.compaction_proactiveness=0`) removes the background
trigger.

### Optional `--hf-overrides`

All keys are optional and can be combined in a single `--hf-overrides` JSON
object:

```bash
--hf-overrides \
  '{"ple_embed_dtype":"float8_e4m3fn","index_share_for_mtp_iteration":true}'
```

- `ple_embed_dtype: "float8_e4m3fn"`: store the PLE n-gram embedding table in
  FP8 to save memory. A BF16 checkpoint uses one BF16 scale for the whole
  table, including across ranks. For a split BF16 table, the prescan requires
  a standard safetensors checkpoint. Each rank scans its own rows for the
  absolute maximum. The ranks reduce these maxima and use the resulting
  scale to quantize each shard during normal weight loading. When omitted, the table keeps the checkpoint's
  format: checkpoints that ship it in FP8,
  such as `Qwen/Qwen3.8-Flash-Next-FP8` and `nvidia/Qwen3.8-Flash-Next-NVFP4`,
  keep it in FP8, and other checkpoints store it in the model's compute dtype.
- `ple_offload_embedding`: keep the PLE table in pinned host memory when `true`
  or GPU memory when `false`. When omitted, TokenSpeed enables offloading on
  NVIDIA CUDA and disables it on other platforms.
- `index_share_for_mtp_iteration: true`: reuse the QSA top-k selection across
  MTP steps. Checkpoints that already set
  `text_config.index_share_for_mtp_iteration=true` do not need this flag.

### Optional PLE hot cache

Pass `--enable-ple-hot-cache` to cache recently read PLE table rows in HBM.
The cache defaults to off and applies only to offloaded BF16 or scalar-scaled
FP8 tables with 16 n-gram heads and head dimension 160 or 512 on supported
NVIDIA GPUs. `TOKENSPEED_PLE_HOST_CACHE_SLOTS` sets the capacity per shard
when the flag is enabled (default 524288 slots; must be a power of two greater than one).
At head dimension 160 the cache uses 84 MiB for FP8 or 164 MiB for BF16 per
shard. At head dimension 512 it uses 260 MiB or 516 MiB, respectively. Miss
staging is temporary and adds to those amounts.

Enabling the flag requires a Qwen4-Exp target with PLE layers and offloading.
Unsupported model, cache geometry, dtype, or GPU configurations fail at startup.
CUDA library loading errors propagate directly. Online-quantized and checkpoint FP8 tables both use the table-wide scale for hot-cache lookups.
Small lookups (fewer than 256 tokens) and CUDA graph capture/replay also use
regular host gather.

### FlatKV cache

Qwen4-Exp uses FlatKV by default, putting target and draft KV, GDN, PLE and QSA
fields on one shared physical plane while preserving their logical groups.
Qwen3.8-Flash-Next has five groups, with all GDN layers in one group. Each group
packs pages according to its payload and alignment. Full-history K/V and
compressed QSA use translated atom-page IDs; state and recent windows retain
explicit strides. No KV gather is introduced.

This requires PP=1, uniform K/V heads within each compute view and non-MXFP8
KV. It reduces padding for partially filled groups; a full-attention parent
that was already full keeps the same useful KV bytes per token. Use
`--no-qwen4-exp-flat-kv` for the plane-based layout. L3 compatibility follows
the resulting cache layout.

## GPT-OSS 20B / 120B

Small GPT-OSS launches can start simple. Large GPT-OSS launches usually tune
tensor parallelism, scheduler token budget, and KV cache dtype.

```bash
tokenspeed serve openai/gpt-oss-20b \
  --served-model-name gpt-oss-20b \
  --tensor-parallel-size 1 \
  --max-model-len 131072 \
  --chunked-prefill-size 8192 \
  --reasoning-parser base \
  --host 0.0.0.0 \
  --port 8000
```

```bash
tokenspeed serve openai/gpt-oss-120b \
  --served-model-name gpt-oss-120b \
  --tensor-parallel-size 4 \
  --max-model-len 131072 \
  --kv-cache-dtype fp8 \
  --chunked-prefill-size 8192 \
  --max-num-seqs 256 \
  --reasoning-parser base \
  --host 0.0.0.0 \
  --port 8000
```

### Gluon Petit MegaMoE on AMD CDNA4

GPT-OSS 120B with MXFP4 weights supports Gluon Petit MegaMoE on one node
with eight gfx950 GPUs:

```bash
TORCH_NCCL_BLOCKING_WAIT=1 tokenspeed serve openai/gpt-oss-120b \
  --tensor-parallel-size 1 \
  --data-parallel-size 8 \
  --expert-parallel-size 8 \
  --dtype bfloat16 \
  --moe-backend gluon_petit \
  --all2all-backend gluon_petit \
  --chunked-prefill-size 1024 \
  --max-prefill-tokens 1024 \
  --disable-autotune \
  --disable-kvstore
```

This backend supports at most 1024 prefill or decode tokens per rank.

## DeepSeek V4.1-Flash

The B200 and AMD GSM8K CI jobs, the GB300 Slurm 1P1D GSM8K job, and the
manual 1P1D smoke test use `deepseek-ai/DeepSeek-V4.1-Flash-1017`.
The 1P1D CI tasks set `MODEL` explicitly so both serving roles and the
evaluation client select the same checkpoint.

The target LM head masks BOS, PAD, and the image control/placeholder token IDs
`0, 2, 129262..129264` to `-inf`. The mask applies before ordinary sampling,
fused argmax, and speculative verification, and to target-side logprob scoring;
draft-model proposals are unchanged. Pass
`--disable-deepseek-v41-token-blacklist` to allow these tokens.

DeepSeek V4.1 (`deepseek_v41`) runs on its own FlatKV attention backend
with a four-group KV cache: the global KV chains, the SWA rows, and the
compressor tails. The recipe declares the last two **replayable**: they
never enter the prefix cache, and a prefix
hit re-feeds the cached prefix's last 128 tokens so the model regenerates
them into the request's own pages (SWA bounded replay,
[`docs/design/scheduler.md` §1.3](../design/scheduler.md#13-bounded-replay)).
The backend masks the global KV and index rows those replayed tokens
recompute, so the shared rows stay exactly what the first computation
produced. The CED decoder (layers 20–39) keeps up to the last 128 positions
of a completing prompt and at most one row from an unfinished chunk.
The encoder and decoder use separate prefill graphs around the eager narrowing
step. `--prefill-graph-capture-token-sizes` sets encoder buckets in input
tokens. All encoder sizes share one set of decoder buckets. The default ladder
doubles up to the 128-row window and then grows in steps of 128 or more. Its
last bucket is the smaller of the encoder ceiling and the decoder's row capacity.
Use `--prefill-graph-decoder-capture-token-sizes` to set exact retained-row
capacities. `--disable-prefill-graph` disables both prefill graphs.
See [prefill graphs around a row narrowing](../design/unified_path.md#prefill-graphs-around-a-row-narrowing).

```bash
tokenspeed serve deepseek-ai/DeepSeek-V4.1-Flash \
  --served-model-name deepseek-v41-flash \
  --trust-remote-code \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --max-total-tokens 262144 \
  --max-num-seqs 32 \
  --chunked-prefill-size 8192 \
  --max-cudagraph-capture-size 32 \
  --disable-kvstore \
  --host 0.0.0.0 \
  --port 8000
```

On Hopper the routed MXFP4 experts run on FlashInfer's CUTLASS mixed-input
grouped GEMM (`flashinfer_cutlass_mxfp4_w4a16_moe_apply`), which `auto`
selects over Marlin. Marlin dequantizes in registers and scales linearly with
the token count. The CUTLASS kernel stays weight-bandwidth bound. Measured per
MoE layer on one EP8 rank of an H20 (µs, CUDA-graph replay): 502 vs 656 at 96
tokens, 621 vs 1552 at 192, 671 vs 2855 at 576, 4517 vs 7999 at an 8192-token
prefill chunk. Two consequences:

- Startup runs FlashInfer's tactic autotuner inside the kernel tuning window
  (about five minutes for this kernel on H20), including each distinct draft
  expert geometry. Decode-capable roles also traverse the shared speculative
  path once to discover the draft model's other operators. Prefill-only roles
  skip that traversal because they do not allocate decode/verify scratch.
  `--disable-autotune` loads a matching persistent cache and uses heuristic
  tactics for uncovered shapes, which is fine for bring-up. Pipeline-parallel
  launches skip tuning but can reuse a cache from a full-model run with the
  same engine role, tensor/expert parallel layout and environment. Independent
  prefill and decode roles keep separate caches. The tuner creates cache
  directories on the first successful save.
- `--moe-mxfp4-fp8-activation` switches to the W4A8 variant (FP8 activations,
  Humming residual scales): 282/338/380/2195 µs at the same token counts,
  another 1.8x, at a few percent of relative error on the expert outputs
  (FP8 activation rounding). Treat it as opt-in and confirm the served model
  on GSM8K or a similar check before relying on it.

`--moe-backend marlin` keeps the previous kernel and stays required for
DeepEP all-to-all layouts and for Kimi-K3's SiTU experts, which the CUTLASS
epilogue does not implement.

Add `--speculative-algorithm DSPARK` for same-checkpoint DSpark decoding.
The draft seeds its context windows from the decoder's kept rows, and each
draft stage attends its 128-row window plus the non-causal proposal block
through the same `selected_attention` workspace kernel as the target's
prefill (FlashMLA on sm90+, Triton elsewhere). The fp32 arithmetic remains
the CPU reference. A hit
re-feeds the groups' whole retention window, which is exactly the 128-token
attention window (the compressor-tail group retains its unfinished pair the
same way). The scheduler requires
`--chunked-prefill-size` of at least that window plus one prefix page and
never leaves a prompt's final chunk shorter than it. The replayed rows attend
SWA keys from the replay start only, the truncation the model is trained
for. The runtime never recomputes the cached global KV from them.
`usage.prompt_tokens_details.cached_tokens` reports the hit through the end
of the replayed window, so it stays a multiple of the prefix granularity.
Under prefill/decode disaggregation the prefill node replays on its own
prefix hits exactly as above and ships each group's retained tail. The
decode node lands the tail and never re-feeds. Even on one machine, let
Mooncake pick an RDMA transport rather than forcing the intra-node NVLink one.

Same-checkpoint DSpark computes its public FP32 base logits straight from the
target's BF16 LM-head shard: BF16 products are exact in FP32, so a BF16 GEMM
with an FP32 accumulator reproduces the reference's FP32 head math up to
summation order without an FP32 copy of the shard. The draft path reads the
head in place under CUDA Graph replay, so in-place target weight updates need
no refresh.

The greedy block sampler runs one Triton kernel per block step on each
tensor-parallel rank: it gathers the previous token's BF16 Markov bigram row
from a replicated table, adds the bigram bias (a BF16 tensor-core dot against
the rank's Markov projection shard, sharded like the LM head) to the
rank's base logits, and packs the best `(logit, token)` of every vocabulary
tile into one int64 candidate. One all-gather per step shares the candidates.
The next step's kernel (or the final resolve) reduces them to the
`torch.argmax` winner over the whole vocabulary, ties broken toward the lowest
token ID. A five-token block is therefore six kernels and five all-gathers
instead of a per-step chain of masked embedding lookups, GEMMs, reductions, and
two all-gathers.

V4.1 instances in one NVLink domain can share the two immutable Engram tables
through CUDA FABRIC handles. All workers need access to the same IMEX channel.
Start every instance with the same checkpoint, revision and Engram table layout,
`--engram-group-size` (the total number of participating GPUs), and
`--engram-group-store` (a fresh directory on a filesystem they all see).
For example, two separately launched two-GPU instances both take
`--engram-group-size 4 --engram-group-store /shared/run-42/engram`.
The workers split the table into whole rows at CUDA allocation boundaries.
Each GPU maps one contiguous view of all rows and loads only its own range
from the checkpoint. A small table can have owners with empty ranges.
By default the rows occupy HBM.
Add `--engram-host-table` on every instance to place each slice in its GPU's
host NUMA memory. Both placements use the same packed-row lookup as a shared
host table and read the rank's local query IDs directly.

The store exchanges raw CUDA FABRIC handles at startup. Exporters keep their
allocations alive through a single model-wide wait for all mappings and
checkpoint writes.
Each instance then reads the rows it needs independently. Restart
the whole group with a fresh store to replace a worker or reload weights. This
placement requires PP1 and resident weights throughout the group's lifetime.

Before each forward, one pinned upload carries every request's Engram history
snapshot. `prepare_ngram_inputs` resolves the previous-three tokens and validity
mask, clears padding, and computes table rows for all Engram layers in one
launch. The model consumes these prepared hashes through stable input buffers.
Preparation leaves accepted request state unchanged; after sampling,
`commit_ngram_inputs` advances accepted history and cache lengths together in
a second launch. Hashes are bit-identical to the eager reference, which remains
the CPU path. Per-batch token and request counts stay runtime kernel arguments;
only bounded tile sizes and fixed model/pool geometry specialize compilation.
Both kernels are checked against the default per-thread stack budget, so first
use does not reserve extra spill memory on every SM. Retraction snapshots carry
the accepted frontier; the first restored decode reseeds Engram history from
its token snapshot, and commits it only after verification.

The CUDA draft path also preserves the checkpoint's UE8M0-scaled FP8 activation
round-trip with a fused `tokenspeed-kernel` operation. It computes the same
per-group power-of-two scale and returns dequantized values in the input dtype.
The fusion removes intermediate reduction and elementwise launches but does not
change the model's quantization contract.

DSpark attention RMSNorm uses the platform kernel on CUDA while retaining its
explicit FP32-accumulating PyTorch expression as the CPU reference. The fused
path preserves the existing output dtype and is safe to capture and replay in
the target CUDA Graph.

### GB300 Slurm 1P1D CI

[`deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml`](../../test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml)
runs one TP4 prefill engine and one TP4 decode engine on two four-GPU nodes.
Node 0 also hosts the SMG gateway and the Slurm evaluation client, which
connects to `127.0.0.1:8000`. Both engines use same-checkpoint DSpark,
`mega_moe` with expert parallelism on Blackwell, host-resident Engram tables,
and Mooncake transfer after the completed prompt (`layerwise-interval=0`).
The YAML disables decode prefix caching. The gateway uses `deepseek_v31`
reasoning parsing. The 262144-token cache budget limits admission
independently of the 32768-token per-request context and 16-sequence cap.

The gate checks GSM8K accuracy of at least 0.90 on 100 samples with EvalScope
1.11.1, greedy decoding, concurrency 8, and up to 30000 generated tokens.
It participates in the GB300 Slurm per-commit workflow. To run only this case,
select its YAML in **Slurm Dispatch**, choose cluster `gb300`, and optionally
provide a pull request number.

The launcher uses `PD_SLURM=1` to assign one role per node and clears Slurm
topology discovery only inside each worker process. Node 0 starts the gateway
with the prefill worker on a same-host socket and the decode worker on
`tcp://<node 0>:DECODE_HANDSHAKE_PORT` (18348), then publishes its address in
the launcher's job-and-step-scoped artifact directory, which both nodes share;
node 1's decode engine dials it there. The gateway is ready once both engines
registered. Worker logs remain separate as `prefill.log`, `decode.log`, and
`lb.log`. When you need an explicit RDMA device selection, set
`DISAGGREGATION_IB_DEVICE`. The GB300 task selects
`mlx5_0,mlx5_1,mlx5_2,mlx5_3` to keep transfers on the InfiniBand fabric.
Automatic discovery also includes Ethernet RNICs, which can
cause incompatible RoCE/InfiniBand endpoint pairings during the RDMA handshake.
Without `PD_SLURM=1`, the same launcher retains the single-node smoke topology.

## Nemotron-3 Super

`nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` is a Nemotron-H hybrid. Its
88 blocks are 40 Mamba2 layers, 40 latent MoE layers, and 8 grouped-query
attention layers without positional encoding. Only the Mamba2 and attention
blocks own cache state, so the cache plans 48 layers. The routed experts use
squared ReLU with NVFP4 weights on the FlashInfer TRT-LLM MoE, routed inside
the kernel. Some dense projections are FP8 and the rest are BF16, as the
checkpoint's per-layer ModelOpt config says.

The checkpoint's KV cache scheme is FP8 with unit scales, which TokenSpeed does
not detect automatically, so pass `--kv-cache-dtype fp8`. The Mamba2 SSM state
is FP32.

```bash
tokenspeed serve nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 \
  --trust-remote-code \
  --kv-cache-dtype fp8 \
  --max-model-len 16384 \
  --world-size 1 \
  --host 0.0.0.0 \
  --port 8000
```

The checkpoint's multi-token prediction head serves as the draft model for
speculative decoding. ReplaySSM is on by default: verification leaves the
committed Mamba2 state untouched and one kernel then rebuilds every layer's
accepted state, instead of storing a state per draft token
(`--disable-replay-ssm` stores them).

```bash
tokenspeed serve nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 \
  --trust-remote-code \
  --kv-cache-dtype fp8 \
  --max-model-len 16384 \
  --world-size 1 \
  --speculative-algorithm MTP \
  --speculative-num-steps 3 \
  --speculative-num-draft-tokens 4
```

## Beam

Beam (`model_type=beam`, `BeamForCausalLM`) is a mixture-of-experts model
with 52 decoder layers: 9 full-attention layers and 43 sliding-window layers
with a 512-token window. Its BF16, FP8, and NVFP4 checkpoints run with the same
NVIDIA command below: the checkpoint's own quantization config selects the
path, with no flag. Use these supported Hub revisions:

| Checkpoint | Revision |
| --- | --- |
| BF16 | `f40a3a29` |
| FP8 | `21052137` |
| NVFP4 | `81a5ab6b` |

Each sandwich all-reduce boundary (the all-reduce, the sandwich norm, and the
next pre-norm) runs as one MNNVL launch per 2048-row slice where the workspace
serves it, so prefill chunks above 2048 tokens fuse too.

For FP8 decode, eligible MNNVL sandwich all-reduce boundaries also write
per-token E4M3 activations and FP32 scales for the following Q/K/V/gate or
dense gate/up projection. This reuses the BF16-rounded norm output and its
existing quantizer contract. The consumer accepts at most 64 rows; other
shapes and checkpoint formats retain their existing path. No extra flag is
required. If the fused collective declines, the second norm fills the same
buffers before the projection consumes them.

The command below runs one TP8 replica over two 4-GPU nodes, as in the
recipe's GB200 measurements. Run it on both nodes, changing only
`--node-rank`, and point `--dist-init-addr` at node 0, the only rank that
serves the HTTP API. Pass the local checkpoint directory as the model, the
same path on every node. Speculative decoding uses Beam's DFlash2 drafter
checkpoint, which serves all three checkpoints.

```bash
# node 0 (serves the HTTP API); node 1 runs it with --node-rank 1
ts serve --model <beam-checkpoint-dir> \
  --nnodes 2 --node-rank 0 --nprocs-per-node 4 --world-size 8 \
  --dist-init-addr <node0-host>:29000 \
  --tensor-parallel-size 8 \
  --dtype bfloat16 \
  --max-model-len 1048576 \
  --grammar-backend xgrammar \
  --enable-mixed-batch --prefill-graph-max-tokens 8192 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path <drafter-checkpoint-dir> \
  --drafter-attention-backend trtllm \
  --served-model-name reflection/Beam-1.0-501B-A23B-NVFP4 \
  --host 0.0.0.0 --port 8000
```

Without `--served-model-name`, the API model ID is the full checkpoint path.

Notes:

- Serving requires `--dtype bfloat16`. Beam's flag-free defaults, the `trtllm`
  attention backend and the `flashinfer_trtllm` MoE backend, apply on NVIDIA
  SM100 to SM103 and were validated on SM100 (GB200) only. Beam serves without
  TF32 on every platform. Beam's own Triton kernels (routing, SSMax, the
  residual norm and the soft cap) and the BF16x3 router GEMM run on NVIDIA SM90
  to SM103.
- On NVIDIA SM90 the BF16 checkpoint's experts run on the Triton BF16 MoE and
  the FP8 checkpoint's experts on the Triton FP8 per-channel MoE; the FP8
  checkpoint's dense linears are dequantized to BF16 at load. NVFP4 experts
  need SM100 to SM103.
- `--grammar-backend xgrammar` lets forced tool choice and JSON
  `response_format` work, and `--enable-mixed-batch
  --prefill-graph-max-tokens 8192` runs a prompt chunk in the same step as the
  running decodes. Pass the same values on every node.
- The `reflection/Beam-1.0-501B-A23B-DFlash2` drafter at revision `8d26c952`
  serves all three checkpoints. It declares 1,048,576 positions, so leave
  `TOKENSPEED_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN` unset. With the drafter the
  default batch limit is 80 requests, not 160.
- Name no `--reasoning-parser` or `--tool-call-parser`. The bundled
  `tokenspeed-smg` version pinned in
  [python/pyproject.toml](https://github.com/lightseekorg/tokenspeed/blob/main/python/pyproject.toml)
  reads the output through the checkpoint's `response_template`.

The first start on a fresh machine tunes kernels for 30 to 45 minutes; pass
`--engine-startup-timeout 5400`. Later starts reuse the caches.

API notes:

- Reasoning effort is `low`, `medium` (the default), `high`, `xhigh`, or `max`.
- Keep `--grammar-backend xgrammar`. With it, the bundled gateway constrains
  every Beam turn to Beam's output format, including tool calls under
  `tool_choice: auto`, forced tool choice (`required` or a named function) and
  JSON `response_format` with `json_schema`.

For batches above 160, or above 80 with the drafter, set all three scheduling
and graph flags. For 512 requests, use `--max-num-seqs 512`,
`--max-cudagraph-capture-size 512`, and
`--cudagraph-capture-sizes 1 8 32 64 128 160 256 384 512`. Setting only the
first one or two leaves larger decode batches outside the captured graph list.

### AMD gfx950

Beam supports BF16 and compressed-tensors dynamic W8A8 FP8 checkpoints on
gfx950. The following configuration runs an eight-GPU FP8 target with a BF16
DFlash2 drafter, mixed prefill/decode batching, and graph replay:

```bash
ts serve --model <beam-fp8-checkpoint-dir> \
  --tensor-parallel-size 8 --ep-size 1 \
  --dtype bfloat16 --kv-cache-dtype bfloat16 \
  --attention-backend mha --moe-backend gluon --all2all-backend none \
  --sampling-backend triton_full --grammar-backend xgrammar \
  --disable-tf32 --layer-boundary-norm unfused \
  --max-model-len 262144 --max-num-seqs 16 --chunked-prefill-size 8192 \
  --prefill-graph-max-tokens 8192 \
  --max-cudagraph-capture-size 16 --cudagraph-capture-sizes 1 2 4 8 16 \
  --gpu-memory-utilization 0.85 --disable-kvstore --disable-prefix-caching \
  --enable-mixed-batch --speculative-algorithm DFLASH \
  --speculative-draft-model-path <beam-dflash2-checkpoint-dir> \
  --speculative-draft-model-quantization unquant \
  --drafter-attention-backend mha \
  --speculative-num-steps 15 --speculative-num-draft-tokens 16 \
  --host 127.0.0.1 --port 8000
```

For a BF16 target, use its checkpoint and `--moe-backend triton` with the
same attention, dtype and unfused-boundary settings. Omit the speculative
arguments for target-only decoding. The context and memory fraction above
are starting budgets, not a capacity guarantee; check the startup allocation
for the chosen checkpoint and request lengths.

This recipe covers BF16 and FP8 checkpoints, not other quantization formats.

Use the gateway dependencies pinned by this checkout and the original
checkpoint chat template. Check raw generation, parsed chat/tool APIs,
numerical parity and performance independently before deployment.

## Tuning order

1. Set model ID, trust policy, tokenizer mode, and served model name.
2. Set context length and KV cache dtype.
3. Set tensor, data, and expert parallelism to match the node topology.
4. Set scheduler budgets: `--chunked-prefill-size`, `--max-num-seqs`, and only then `--max-total-tokens`.
5. Set attention, MoE, and sampling backends explicitly for benchmark runs.
6. Add reasoning, tool-call, grammar, or speculative decoding only when the model and workload need them.
