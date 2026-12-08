# MiniMax M3.1 {#minimax-m3-1}

Serve `MiniMaxAI/MiniMax-M3.1-Flash` on Blackwell with its bundled DSpark
draft, or serve the target alone on AMD MI350X/MI355X as described below.

## Prerequisites

Before you start, complete the following preparations:

- Prepare four Blackwell GPUs (GB200 or GB300), or four/eight AMD gfx950 GPUs
  for the target-only configuration.
- Install TokenSpeed, the `hf` command, and `curl`. For TokenSpeed installation
  instructions, see [Getting started](../guides/getting-started.md).
- Obtain access to the `MiniMaxAI/MiniMax-M3.1-Flash` checkpoint on Hugging
  Face.
- Make TCP port `8000` available on the server host.
- Review and trust the checkpoint's remote code. The server command passes
  `--trust-remote-code`.

For checkpoints that declare `quant_method: mxfp8` with
`moe_quant_algo: NVFP4`, TokenSpeed automatically selects `mxfp8_nvfp4`.
The configuration uses the common MXFP8 loader baseline; the kernel registry
checks the selected expert provider's hardware and operation requirements
during model construction, before checkpoint weights are loaded.
On Blackwell, projections use MXFP8 and routed experts use NVFP4. On AMD
gfx950, the optional `aiter_mxfp8` provider converts stored NVFP4 experts to
MXFP8 once at load time.

## Launch the server

Select your hardware. The builder prints the commands to download the
checkpoint, launch the server, and verify it. On AMD, select four or eight
GPUs with **Tensor parallelism**. The **MI355X** selection also covers MI350X.

<RecipeBuilder :models="['minimax-m3-1']" />

The download command stores the local snapshot path in `model_dir`, which the
launch command reads for the target and, on Blackwell, its bundled DSpark
draft. Run both commands in the same shell.

On AMD, turn on **Docker image** to use `lightseekorg/tokenspeed-amd` instead
of an existing environment. Open a shell in a container with GPU and serving
port access before running the download and launch commands. If the published
image does not yet include these changes, build `docker/Dockerfile.amd` from
the matching checkout. Install the optional AITER/FlyDSL dependencies below
in that environment.

Run the verification request from another terminal on the server host. It
prints `200` when TokenSpeed is ready to accept requests.

## Configure DSpark widths

On Blackwell, set `--speculative-num-steps` to the DSpark checkpoint's
`block_size`, and set `--speculative-num-draft-tokens` to `block_size + 1`.
For more information
about the width conventions, see
[Speculative decoding](../configuration/server.md#speculative-decoding).

## Optional: Serve the target without DSpark

On Blackwell, turn off **Speculative decoding** in the builder to serve the
target alone, which removes the `--speculative-*` options from the launch
command. The AMD configuration already serves the target alone.

## AMD MI350X / MI355X

The target-only AMD path uses MXFP8 projections/experts and BF16 KV with
`--attention-backend triton --moe-backend aiter_mxfp8`. It supports TP4 and TP8
with EP1. Expert conversion preserves separate gate/up global scales and the
BF16 rounding before MXFP8 quantization. This is not native FP4 expert execution.

Use an AITER/FlyDSL build providing `ActivationType.Swiglu`, per-1x32 MXFP8
quantization, interleaved expert layouts and `swiglu_limit`. Validation used
`amd-aiter==0.1.29` and `flydsl==0.4.2`. The optional
`tokenspeed-kernel/python/requirements/rocm-aiter.txt` pins the AITER v0.1.29
source commit and FlyDSL version. After installing the ROCm environment,
set `AITER_USE_SYSTEM_TRITON=1` and install that file with
`python3 -m pip install --no-build-isolation -r` followed by its path. This
builds AITER against the installed PyTorch and retains the existing Triton.
ROCm setup builds
`torch_memory_saver==0.0.10` from source with `TMS_PLATFORM=hip`; PyPI's CUDA
wheels are not a substitute.

The builder sets `AITER_FLYDSL_FORCE_REDUCE=1`. This explicit reduction setting
is the tested configuration for repeatability and memory release/resume;
it avoids BF16 atomic route accumulation. Keep a writable AITER/FlyDSL cache
when serving from a read-only image. These bounds cover the fixed 8K/1K
validation workload, not a million-token context claim. AMD speculative,
multimodal and compressed-KV configurations are outside this recipe's
validation scope.
