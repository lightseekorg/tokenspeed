# Inkling 2

This recipe serves Inkling 2 Small or Inkling 2 Mini with the bundled DSpark
draft on a validated four-GPU configuration.

## Before you begin

- Install a TokenSpeed version with Inkling 2 support. For instructions, see
  [Get started with TokenSpeed](../guides/getting-started.md).
- Get access to the Thinking Machines checkpoint for your model, and use one
  of its validated hardware configurations:

  | Model | Checkpoint | Hardware |
  | --- | --- | --- |
  | Inkling 2 Small | `thinkingmachines/Inkling-2-Small` | Four B300 GPUs or four MI350X GPUs |
  | Inkling 2 Mini | `thinkingmachines/Inkling-2-Mini` | Four MI350X GPUs |

## Launch the server

Select the model, your hardware, and the features you need.

<RecipeBuilder :models="['inkling-2-small', 'inkling-2-mini']" />

The first start on a machine autotunes kernel tactics, which takes about 10
minutes on four B300 GPUs. Later starts with the same layout reuse the results
in `~/.cache/tokenspeed/flashinfer-autotune` and take about 80 seconds.

The DSpark draft (`mtp.safetensors`) ships in the checkpoint directory, so
`--speculative-algorithm DSPARK` needs no draft path. `ts serve` selects the
`inkling2` reasoning and tool-call parsers.

## Serve Inkling 2 Small

Inkling 2 Small uses NVFP4 experts in layers 0 to 39, MXFP8 experts in layers
40 to 47, and BF16 for everything else. The checkpoint sets the draft width to
seven proposals per round. The commands set the following:

- `--tp 4 --ep-size 4`: attention and dense layers use four-way tensor
  parallelism, and experts use four-way expert parallelism, the layout that
  Inkling 2 is validated on.
- `--mm-encoder-tp-mode data`: the vision encoder runs only at TP1, so data
  mode places a copy on every rank and spreads the images over the ranks.
- `--max-model-len 1048552`: the draft covers the checkpoint's 1,048,576
  positions minus its 24-token speculative pad. To serve all 1,048,576 tokens
  without the draft, remove `--max-model-len` and `--speculative-algorithm`.
- `--sampling-backend triton`: explicitly keeps this recipe's Triton sampler.
  Performance relative to the default DeepInfer sampler must be remeasured.
- `--kv-cache-dtype mxfp8` on NVIDIA: the target's KV cache stores FP8 E4M3
  values with one power-of-two scale per 32 values, and the draft's KV cache
  stays BF16. Four B300 GPUs hold 15.8M tokens instead of 10.9M. With 64
  concurrent agentic sessions and `--kvstore-size 32`, throughput is 33%
  higher because more prefixes stay cached. From 1 to 32 sessions, per-user
  decode matches the BF16 cache within about 2%, and the median first token
  comes 6 to 12 ms later. Prefills over a cached prefix use a BF16 scratch of
  1 GiB per GPU. Accuracy matches the BF16 cache in TokenSpeed evaluations.
- `TRITON_USE_SLP_VECTORIZER=1` on NVIDIA: with `tokenspeed-triton`
  post20261028, the default NVPTX vectorizer makes decode 3% to 4% slower.

To serve JSON requests that use `response_format`, turn on
**JSON response_format**, which adds `--grammar-backend xgrammar`. Requests
without a schema decode as fast as without a grammar backend.

## Serve Inkling 2 Mini on AMD GPUs

Inkling 2 Mini is a looped Inkling 2 (`Inkling2LoopForConditionalGeneration`)
with 24 layers of width 2,304. It uses NVFP4 experts in layers 0 to 19, MXFP8
experts in layers 20 to 23, and BF16 for everything else. Its core, layers 6
to 17, runs three times per token. The checkpoint sets no draft width, so
DSpark proposes three tokens per round.

The command changes three settings from the Inkling 2 Small command:

- `--decode-monokernel`: decode steps of 1, 2, 4, or 8 requests run each layer
  in persistent gfx950 kernels, with the same output as without the flag.
- `--max-model-len 262120`: the context length that Inkling 2 Mini is
  validated at. The checkpoint covers 1,048,576 positions, or 24 fewer with
  the draft.
- `--cudagraph-capture-sizes 1 2 4 8 16 32 64`: decode graphs cover up to 64
  requests. Graph capture at the default sizes, up to 80, doesn't finish.

Each pass of the core keeps its own KV and convolution caches. Two options
change the loop:

- `--inkling2-loop-num-passes N` runs the core N times instead of three. With
  a DSpark draft, only the checkpoint's count is accepted. With
  `--decode-monokernel`, the count can be at most 4.
- `--inkling2-loop-share-cache` makes the passes of a core layer share its KV
  cache, so the cache doesn't grow with the pass count. Each pass keeps its
  own convolution state.

Looped checkpoints don't support layerwise PD cache transfer or
sequence-parallel prefill. A PD prefill server must pass
`--disaggregation-layerwise-interval 0`.
