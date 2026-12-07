# MiniMax M3.1 {#minimax-m3-1}

Serve `MiniMaxAI/MiniMax-M3.1-Flash` on Blackwell with its bundled DSpark
draft, or serve the target alone on AMD MI350X/MI355X as described below.

## Prerequisites

Before you start, complete the following preparations:

- Prepare four Blackwell GPUs (GB200 or GB300) for the builder configuration,
  or four/eight AMD gfx950 GPUs for the target-only AMD configuration below.
- Install TokenSpeed, the `hf` command, and `curl`. For TokenSpeed installation
  instructions, see [Getting started](../guides/getting-started.md).
- Obtain access to the `MiniMaxAI/MiniMax-M3.1-Flash` checkpoint on Hugging
  Face.
- Make TCP port `8000` available on the server host.
- Review and trust the checkpoint's remote code. The server command passes
  `--trust-remote-code`.

For checkpoints that declare `quant_method: mxfp8` with
`moe_quant_algo: NVFP4`, TokenSpeed automatically selects `mxfp8_nvfp4`.
On Blackwell, projections use MXFP8 and routed experts use NVFP4. On AMD
gfx950, the optional `aiter_mxfp8` provider converts stored NVFP4 experts to
MXFP8 once at load time.

## Launch the server

The builder provides the Blackwell commands to download the checkpoint,
launch the server, and verify it. For AMD, use the explicit command below.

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

## AMD MI350X / MI355X

The target-only AMD path uses MXFP8 projections/experts and BF16 KV with
`--attention-backend triton --moe-backend aiter_mxfp8`. It supports TP4 and TP8
with EP1. Expert conversion preserves separate gate/up global scales and the
BF16 rounding before MXFP8 quantization. This is not native FP4 expert execution.

Use an AITER/FlyDSL build providing `ActivationType.Swiglu`, per-1x32 MXFP8
quantization, interleaved expert layouts and `swiglu_limit`. The validated GPU
dependency base is
`vllm/vllm-openai-rocm@sha256:dcc099d8f37cbc3bbf504b88122592e82f86999789e8fb06204601faea6de487`
with TokenSpeed and its kernel packages installed from matching source. Keep
the image's Torch/AITER/FlyDSL versions together. ROCm setup builds
`torch_memory_saver==0.0.10` from source with `TMS_PLATFORM=hip`; PyPI's CUDA
wheels are not a substitute.

```bash
export AITER_FLYDSL_FORCE_REDUCE=1
model_dir=/path/to/MiniMax-M3.1-Flash

ts serve "$model_dir" \
    --tensor-parallel-size 4 \
    --dtype bfloat16 --kv-cache-dtype bfloat16 \
    --attention-backend triton --moe-backend aiter_mxfp8 \
    --max-model-len 10240 --max-total-tokens 655360 \
    --max-num-seqs 64 --chunked-prefill-size 512 \
    --disable-prefill-graph --max-cudagraph-capture-size 64 \
    --cudagraph-capture-sizes 1 2 4 8 16 32 64 \
    --enable-prefix-caching --disable-kvstore --trust-remote-code
```

Set `--tensor-parallel-size 8` for TP8. The explicit FlyDSL reduction setting
is the tested configuration for repeatability and memory release/resume;
it avoids BF16 atomic route accumulation. Keep a writable AITER/FlyDSL cache
when serving from a read-only image. These bounds cover the fixed 8K/1K
validation workload, not a million-token context claim. AMD speculative,
multimodal and compressed-KV configurations are outside this recipe's
validation scope.
