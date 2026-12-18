# Kimi K2.5 / K2.6 / K2.7 Code

Use this recipe to serve Kimi K2.5, K2.6, or K2.7 Code with remote code, long
context, reasoning and tool parsers, and explicit MLA and MoE backends. The
three checkpoints share one launch configuration; only the checkpoint ID
differs. You can also add a compatible DFlash draft.

## Prerequisites

- A working TokenSpeed installation that supports your checkpoint, quantization,
  and backend choices. For installation and setup instructions, see
  [Getting started](../guides/getting-started.md).
- Four NVIDIA GPUs of one supported platform for `--tensor-parallel-size 4`.
- Access to `nvidia/Kimi-K2.5-NVFP4`, `nvidia/Kimi-K2.6-NVFP4`, or
  `nvidia/Kimi-K2.7-Code-NVFP4`, and permission to run the checkpoint's remote
  code. The command passes `--trust-remote-code`.

## Launch the server

Select your hardware and the checkpoint.

<RecipeBuilder :models="['kimi-k2']" />

The command sets no `--served-model-name`, so API requests use the checkpoint
ID as the model name.

## Optional: Add a DFlash draft

To enable a DFlash draft model, turn on **DFlash draft** in the builder. The
option keeps the target launch shape, selects `tokenspeed_mla` for target
attention and `fa4` for drafter attention, and adds the DFlash speculative
decoding options. Replace `<dflash-draft-dir>` with the path or ID of a DFlash
draft trained for the selected checkpoint.

## DFlash2 execution and sampling behavior

Official DFlash2 checkpoints that declare `DFlash2DraftModel` use the same
`--speculative-algorithm DFLASH` launch. TokenSpeed enables their grouped
dynamic convolutions and candidate selector automatically from the draft
architecture. On GPU each convolution runs as a single fused Triton kernel.
The torch node graph stays as the CPU reference. An MLA DFlash2 draft also
writes its context KV through one stacked projection plus one fused
norm/RoPE/scatter launch, which lets that write overlap the draft forward and
accumulate as the target produces each captured layer.

Inspect the server's `INFO` logs to confirm which of those paths it selected.
The logs also explain why the server declined a path.

Draft proposals greedily follow the selector's transition-conditioned path.
Candidate selection takes each vocabulary shard's local top-k and gathers only
those, instead of gathering whole logits rows, whenever the head's shards carry
no padding or added tokens.

The target's verification step applies a request's `temperature`, `top_k`, and
`top_p`, never the proposal, so the served distribution is the target's
whatever the drafter proposed.
