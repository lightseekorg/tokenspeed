# MiniMax M3.1 {#minimax-m3-1}

Serve `MiniMaxAI/MiniMax-M3.1-Flash` with TokenSpeed and its bundled DSpark
draft for speculative decoding.

## Prerequisites

Before you start, complete the following preparations:

- Prepare four Blackwell GPUs (GB200 or GB300) for the
  `--tensor-parallel-size 4` configuration.
- Install TokenSpeed, the `hf` command, and `curl`. For TokenSpeed installation
  instructions, see [Getting started](../guides/getting-started.md).
- Obtain access to the `MiniMaxAI/MiniMax-M3.1-Flash` checkpoint on Hugging
  Face.
- Make TCP port `8000` available on the server host.
- Review and trust the checkpoint's remote code. The server command passes
  `--trust-remote-code`.

For checkpoints that declare `quant_method: mxfp8` with
`moe_quant_algo: NVFP4`, TokenSpeed automatically selects `mxfp8_nvfp4`.
Projections use MXFP8, and routed experts use NVFP4. This quantization requires
Blackwell.

<a id="start-the-server"></a>
## Launch the server

Select your hardware. The builder prints the commands to download the
checkpoint, launch the server, and verify it. Hardware without a command for
this model is unavailable.

<RecipeBuilder :models="['minimax-m3-1']" />

The download command stores the local snapshot path in `model_dir`, which the
launch command reads for both the target and its bundled DSpark draft. Run both
commands in the same shell.

Run the verification request from another terminal on the server host. It
prints `200` when TokenSpeed is ready to accept requests.

## Configure DSpark widths

Set `--speculative-num-steps` to the DSpark checkpoint's `block_size`, and set
`--speculative-num-draft-tokens` to `block_size + 1`. For more information
about the width conventions, see
[Speculative decoding](../configuration/server.md#speculative-decoding).

## Optional: Serve the target without DSpark

To serve the target alone, turn off **Speculative decoding** in the builder,
which removes the `--speculative-*` options from the launch command.
