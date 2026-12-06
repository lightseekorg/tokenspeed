<a id="qwen4"></a>
# Qwen4

Serve Qwen4-35B-A3B with FP8 or BF16 weights on NVIDIA, or with MXFP4 weights
on AMD.

## Prerequisites

- Complete the [TokenSpeed environment setup](../guides/getting-started.md) and
  make the `ts` command available.
- Make the `curl` command available for the readiness checks.
- Use a TokenSpeed build that supports Qwen4 mixture-of-experts (MoE) models.
  The NVIDIA commands also require NVFP4 key-value (KV) cache support.
- Use a checkpoint with QSA in both the target model and its multi-token
  prediction (MTP) head.
- Provide one of the following supported GPUs:
  - One NVIDIA Blackwell or Hopper GPU for FP8 or BF16 weights.
  - One AMD MI350X or MI355X (`gfx950`) GPU for MXFP4 weights.

TokenSpeed enables Host KVStore by default.

This family has no parser auto-selection, so the commands set
`--reasoning-parser qwen3_thinking` and `--tool-call-parser qwen_coder`
explicitly. Without them, replies carry no `reasoning_content` and tool calls
are not parsed.

## Launch the server

Select your hardware and a configuration. The builder prints the launch
command and the request that verifies the server. Hardware without a command
for this model is unavailable.

<RecipeBuilder :models="['qwen4']" />

The readiness request returns HTTP `200 OK` after the engine registers with
the gateway. If you changed the server's port, replace `8000` with that port.

## Serve FP8 weights

The FP8 command uses the `flashinfer_trtllm` MoE backend, which requires
Blackwell. On Hopper, replace `--moe-backend flashinfer_trtllm` with
`--moe-backend flashinfer_cutlass` in the command.

To use a local checkpoint, replace `Qwen/Qwen4-35B-A3B-FP8` with the directory
containing the FP8 checkpoint.

## Serve BF16 weights

The BF16 command uses the `flashinfer_cutlass` MoE backend. To use a local
checkpoint, replace `Qwen/Qwen4-35B-A3B` with the directory containing the BF16
checkpoint.

## Serve on AMD

Before you launch the server on an AMD MI350X or MI355X (`gfx950`) GPU, prepare
the checkpoint:

1. Quantize the routed and shared experts to MXFP4 with AMD Quark, using the
   same quantization layout as the
   [Qwen3.8 Flash Next AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4).
   Keep the rest of the checkpoint, including the MTP layer, in BF16.
2. In the launch command, replace `/path/to/Qwen4-35B-A3B-Quark-MXFP4` with the
   directory containing the AMD Quark MXFP4 checkpoint.

The command starts one replica on the GPU with `--tensor-parallel-size 1`. The
draft quantization flags change only the draft steps: the FP8 LM head copy and
MXFP4 draft experts. They don't change the target's verify.
