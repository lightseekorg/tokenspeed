# Qwen4

This recipe serves Qwen4-35B-A3B with FP8 or BF16 weights on NVIDIA, or with
MXFP4 weights on AMD.

## Before you begin

- Install a TokenSpeed version that supports Qwen4 mixture-of-experts (MoE)
  models. The NVIDIA commands also need NVFP4 KV cache support. For
  instructions, see [Getting started](../guides/getting-started.md).
- Use a checkpoint with QSA in both the target model and its multi-token
  prediction (MTP) head.
- Use one of the following GPUs:
  - One NVIDIA Blackwell or Hopper GPU for FP8 or BF16 weights.
  - One AMD MI350X or MI355X (gfx950) GPU for MXFP4 weights.

## Launch the server

Select your hardware and a configuration.

<RecipeBuilder :models="['qwen4']" />

The host KV cache is on by default.

## Serve on NVIDIA GPUs

- **FP8 weights**: The command uses the `flashinfer_trtllm` MoE backend, which
  requires Blackwell. On Hopper, replace `--moe-backend flashinfer_trtllm`
  with `--moe-backend flashinfer_cutlass`.
- **BF16 weights**: The command uses the `flashinfer_cutlass` MoE backend.

## Serve on AMD GPUs

The command starts one replica with `--tensor-parallel-size 1`. Before you
launch it, prepare the checkpoint:

1. Quantize the routed and shared experts to MXFP4 with AMD Quark, using the
   same quantization layout as the
   [Qwen3.8-Flash-Next AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4).
   Keep the rest of the checkpoint, including the MTP layer, in BF16.
2. In the launch command, replace `/path/to/Qwen4-35B-A3B-Quark-MXFP4` with
   the directory that contains the checkpoint.

The draft quantization flags apply only to the draft steps, with an FP8 LM
head copy and MXFP4 draft experts. They don't change the target's
verification.
