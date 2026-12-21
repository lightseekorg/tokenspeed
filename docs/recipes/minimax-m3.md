# MiniMax-M3

This recipe serves `nvidia/MiniMax-M3-NVFP4` with an EAGLE3 or DSpark draft on
four NVIDIA GPUs. MiniMax-M3 uses 128-token MiniMax Sparse Attention (MSA)
blocks. TokenSpeed configures its dense and sparse attention layers
automatically.

## Before you begin

- Install TokenSpeed. For instructions, see
  [Get started with TokenSpeed](../guides/getting-started.md).
- Use four NVIDIA GPUs of one supported platform.
- Get access to the `nvidia/MiniMax-M3-NVFP4` target and your draft:
  `Inferact/MiniMax-M3-EAGLE3` or `nvidia/MiniMax-M3-DSpark`. Review the
  checkpoints' remote code. The commands pass `--trust-remote-code`.

## Launch the server

Select your hardware and a draft model.

<RecipeBuilder :models="['minimax-m3']" />

The commands select the dense attention backend with `--attention-backend` and
run with `--disable-kvstore`. The draft sets the context limit: 81,920 tokens
with EAGLE3 and 262,144 tokens with DSpark.

## Use the DSpark draft

`nvidia/MiniMax-M3-DSpark` is a six-layer Qwen3-shaped grouped-query attention
(GQA) block drafter with a Markov head.

- The checkpoint's `block_size` of 8 is the drafted token count, so the
  command passes `--speculative-num-steps 8` and
  `--speculative-num-draft-tokens 9`: one anchor row plus eight draft queries.
  Startup rejects widths that don't match the checkpoint. For the
  conventions, see
  [Block drafters](../configuration/speculative-decoding.md#block-drafters).
- The draft writes its KV entries at the target's cache locations and shares
  the target's page table, so it inherits the target's 128-token MSA prefix
  granularity. Its 1,024-token sliding window is an attention mask, not a
  cache-retention policy.
- TokenSpeed loads the draft's FP32 weights in the target's dtype, because the
  draft exchanges hidden states with the target and shares its embedding and
  LM head.

## Validation

On four GB300 GPUs with the DSpark command, GSM8K `mean_acc` was 0.9719,
compared with 0.9704 without speculative decoding (paired disagreement 10
versus 8, McNemar p ≈ 0.81). The draft doesn't change accuracy beyond
run-to-run noise.
