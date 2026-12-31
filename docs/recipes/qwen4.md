# Qwen4

This recipe serves Qwen4-35B-A3B with FP8 or BF16 weights on NVIDIA, or with
MXFP4 weights on AMD and T-Head PPUs.

## Before you begin

- Install a TokenSpeed version that supports Qwen4 mixture-of-experts (MoE)
  models. The NVIDIA commands also need NVFP4 KV cache support. For
  instructions, see [Get started with TokenSpeed](../guides/getting-started.md).
- Use a checkpoint with QSA in both the target model and its multi-token
  prediction (MTP) head.
- Use one of the following accelerators:
  - One NVIDIA Blackwell or Hopper GPU for FP8 or BF16 weights.
  - One AMD MI350X or MI355X (gfx950) GPU for MXFP4 weights.
  - T-Head ZW-M890L or ZW-M890P with the [PPU SDK source installation](https://github.com/lightseekorg/tokenspeed/blob/main/tokenspeed-kernel/README.md#t-head-ppu-source-installation).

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

The command starts one replica with `--tensor-parallel-size 1` and serves the
[AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4),
which stores the routed and shared experts in MXFP4 and keeps the rest,
including the MTP layer, in BF16.

The draft quantization flags apply only to the draft steps, with an FP8 LM
head copy and MXFP4 draft experts. They don't change the target's
verification.

## Serve on T-Head PPU

Set `MODEL_PATH` to the local directory of the
[T-HEAD MXFP4 checkpoint](https://modelscope.cn/models/T-HEAD/Qwen4-35B-A3B-MoE-Quant-W-MXFP4-A-MXFP4).
Routed experts use dynamic MXFP4 activations with round-up scales.
Dense projections and shared experts retain their checkpoint precision by default.
To quantize BF16 dense projections to per-channel FP8 at load time, add
`--hf-overrides '{"quantize_dense_fp8":true}'`. This leaves MTP weights unchanged.

The target uses MegaMoE and the draft runs BF16 experts locally. The QSA
index defaults to BF16. To store compressed keys and score queries in FP8,
set `TOKENSPEED_QWEN4_EXP_QSA_FP8_INDEX=1` with FlatKV, ordinary decode
and non-bitwise numerics.

To serve on two PPUs in one node, run the following command.

```bash
ts serve --model-path "$MODEL_PATH" --trust-remote-code \
    --dist-init-addr 127.0.0.1:4000 \
    --attn-tp-size 1 --data-parallel-size 2 --ep-size 2 --lm-head-tp-size 2 \
    --moe-backend mega_moe --draft-moe-backend deep_gemm \
    --speculative-algorithm MTP --speculative-num-steps 3 \
    --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
    --enable-deferred-gdn-state \
    --kv-cache-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16 \
    --reasoning-parser qwen3_thinking --tool-call-parser qwen_coder
```
