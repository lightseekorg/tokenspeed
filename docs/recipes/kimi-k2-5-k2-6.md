# Kimi K2.5, K2.6, and K2.7 Code

This recipe serves Kimi K2.5, K2.6, or K2.7 Code with long context, reasoning
and tool-call parsers, and explicit MLA and MoE backends. The three
checkpoints share one launch configuration; only the checkpoint ID differs.

## Before you begin

- Install TokenSpeed. For instructions, see
  [Get started with TokenSpeed](../guides/getting-started.md).
- Use four NVIDIA GPUs of one supported platform.
- Get access to `nvidia/Kimi-K2.5-NVFP4`, `nvidia/Kimi-K2.6-NVFP4`, or
  `nvidia/Kimi-K2.7-Code-NVFP4`, and review the checkpoint's remote code. The
  command passes `--trust-remote-code`.

## Launch the server

Select your hardware and the checkpoint.

<RecipeBuilder :models="['kimi-k2']" />

## Add a DFlash draft

To add a DFlash draft to Kimi K2.6 or Kimi K2.7 Code, turn on **DFlash
draft**. The option keeps the target launch shape, selects `tokenspeed_mla` for
target attention and `fa4` for drafter attention, and adds the DFlash
speculative decoding flags with the draft trained for the selected checkpoint:
`nvidia/Kimi-K2.6-DFlash` or `nvidia/Kimi-K2.7-Code-DFlash`.

DFlash2 checkpoints that declare `DFlash2DraftModel` use the same
`--speculative-algorithm DFLASH` launch. TokenSpeed selects their fused
kernels from the draft architecture. The server's `INFO` logs show which
paths it selected and why it declined any. Verification applies a request's
`temperature`, `top_k`, and `top_p` to the target, so the served distribution
is the target's whatever the draft proposes.
