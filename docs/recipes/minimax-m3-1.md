# MiniMax-M3.1-Flash

This recipe serves `MiniMaxAI/MiniMax-M3.1-Flash` with its bundled DSpark
draft on four Blackwell GPUs.

## Before you begin

- Install TokenSpeed and the `hf` command. For instructions, see
  [Get started with TokenSpeed](../guides/getting-started.md).
- Use four GB200 or GB300 GPUs.
- Get access to `MiniMaxAI/MiniMax-M3.1-Flash`, and review its remote code.
  The command passes `--trust-remote-code`.

## Launch the server

Select your hardware. The builder also prints the command that downloads the
checkpoint.

<RecipeBuilder :models="['minimax-m3-1']" />

The download command stores the local snapshot path in `model_dir`, which the
launch command reads for both the target and its bundled DSpark draft. Run
both commands in the same shell.

The checkpoint declares `quant_method: mxfp8` with `moe_quant_algo: NVFP4`,
so TokenSpeed selects `mxfp8_nvfp4`: projections use MXFP8, and routed experts
use NVFP4. This quantization requires Blackwell.

The command sets `--speculative-num-steps` to the DSpark checkpoint's
`block_size` and `--speculative-num-draft-tokens` to `block_size + 1`. For the
conventions, see
[Speculative decoding](../configuration/speculative-decoding.md).
