# Beam

This recipe serves Beam (`model_type=beam`, `BeamForCausalLM`) on supported
NVIDIA hardware or AMD gfx950. Beam is a mixture-of-experts model with 52
decoder layers: 9 full-attention layers and 43 sliding-window layers with a
512-token window.

## Before you begin

- Install TokenSpeed. For instructions, see
  [Get started with TokenSpeed](../guides/getting-started.md).
- Use one of the following hardware configurations:
  - NVIDIA: two GB200 or GB300 trays, or one B200 or B300 node. The one-node
    command has not been validated.
  - AMD: one host with eight gfx950 GPUs.
- The commands load the target checkpoint and the
  `reflection/Beam-1.0-501B-A23B-DFlash2` drafter from the Hugging Face Hub;
  the drafter was validated at revision `8d26c952`. To serve local copies,
  replace the IDs with their paths, the same on every node.

## Launch the server

Select your hardware and the features you need.

<RecipeBuilder :models="['beam']" />

Every command requires `--dtype bfloat16`. Beam serves without TF32 on every
platform. Keep `--grammar-backend xgrammar`: with it, the bundled gateway
constrains every Beam turn to Beam's output format, including tool calls under
`tool_choice: auto`, forced tool choice (`required` or a named function), and
JSON `response_format` with `json_schema`.

Don't set `--reasoning-parser` or `--tool-call-parser`. The `tokenspeed-smg`
version pinned in
[`python/pyproject.toml`](https://github.com/lightseekorg/tokenspeed/blob/main/python/pyproject.toml)
reads the output through the checkpoint's `response_template`. Set reasoning
effort to `low`, `medium` (the default), `high`, `xhigh`, or `max`.

## Serve on NVIDIA GPUs

Beam's BF16, FP8, and NVFP4 checkpoints run with the same NVIDIA command. The
checkpoint's quantization configuration selects the path. Use these Hub
revisions for the target checkpoint:

| Checkpoint | Revision |
| --- | --- |
| BF16 | `f40a3a29` |
| FP8 | `21052137` |
| NVFP4 | `81a5ab6b` |

The command runs one TP8 replica. On two trays, it is a
[multi-node deployment](models.md#multi-node-deployments). The DFlash2
drafter declares 1,048,576 positions, so leave
`TOKENSPEED_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN` unset.

The first start on a fresh machine tunes kernels for 30 to 45 minutes. For
that start, turn on **First start on this machine**, which adds
`--engine-startup-timeout 5400`.

`--enable-mixed-batch --prefill-graph-max-tokens 8192` runs a prompt chunk in
the same step as the running decodes. Pass the same grammar and mixed-batch
values on every node.

### Kernels and platforms

The default `trtllm` attention backend and `flashinfer_trtllm` MoE backend
apply on NVIDIA SM100 to SM103 and were validated on SM100 (GB200) only.
Beam's own Triton kernels and the BF16x3 router GEMM run on SM90 to SM103.

On SM90, the BF16 checkpoint's experts run on the Triton BF16 MoE and the FP8
checkpoint's experts on the Triton FP8 per-channel MoE. The FP8 checkpoint's
dense linears are dequantized to BF16 at load. NVFP4 experts need SM100 to
SM103.

### Increase the batch limit

The default batch limit is 160 requests, or 80 with the drafter. For larger
batches, turn on **512-request batches**, which sets all three scheduling and
graph flags:

```bash
--max-num-seqs 512 \
--max-cudagraph-capture-size 512 \
--cudagraph-capture-sizes 1 8 32 64 128 160 256 384 512
```

Setting only the first one or two flags leaves larger decode batches outside
the captured graphs.

## Serve on AMD GPUs

On gfx950, Beam supports BF16 and compressed-tensors dynamic W8A8 FP8
checkpoints. This recipe doesn't cover other quantization formats. Use the
gateway dependencies pinned by this checkout and the checkpoint's original
chat template.

The command runs an FP8 target with a BF16 DFlash2 drafter, mixed
prefill/decode batching, and graph replay on one eight-GPU host:

- For a BF16 target, select **BF16** as the target checkpoint. The command
  then uses `--moe-backend triton` with the same attention, dtype, and
  boundary settings.
- For target-only decoding, turn off **Speculative decoding**.

The context and memory fraction are starting budgets, not a capacity
guarantee. Check the startup allocation for your checkpoint and request
lengths. Before deployment, check raw generation, parsed chat and tool APIs,
numerical parity, and performance against your expected results.
