<a id="gpt-oss-20b-120b"></a>
# GPT-OSS 20B / 120B

Serve GPT-OSS 20B with one GPU or GPT-OSS 120B with tensor parallelism. For
larger GPT-OSS deployments, tune tensor parallelism, the scheduler token
budget, and the KV cache dtype. On AMD CDNA4, GPT-OSS 120B with MXFP4 weights
also supports Gluon Petit MegaMoE.

## Prerequisites

- Complete the [Getting started](../guides/getting-started.md) setup so that the
  `tokenspeed` command is available. Install `curl` for the verification step.
- Make the `openai/gpt-oss-20b` or `openai/gpt-oss-120b` checkpoint accessible
  to the server.
- Match your hardware to the configuration: one GPU for the 20B example, four
  GPUs for the 120B tensor-parallel example, or one node with eight gfx950 GPUs
  for the Gluon Petit MegaMoE example.

<a id="start-gpt-oss-20b"></a>
<a id="start-gpt-oss-120b"></a>
## Launch the server

Select the model and your hardware. The builder prints the launch command and the request that verifies the
server. Hardware without a command for the selected model is unavailable.

<RecipeBuilder :models="['gpt-oss-120b', 'gpt-oss-20b']" />

The commands serve the checkpoints as `gpt-oss-20b` and `gpt-oss-120b` on
`0.0.0.0:8000`:

| Model | Configuration | Layout |
| --- | --- | --- |
| GPT-OSS 20B | 1 GPU | Tensor parallel size 1 |
| GPT-OSS 120B | 4 GPUs | Four-way tensor parallelism, an FP8 KV cache, and at most 256 sequences |
| GPT-OSS 120B | 8 GPUs, Gluon Petit MegaMoE | Data parallelism 8 and expert parallelism 8 on MI355X |

<a id="gluon-petit-megamoe-on-amd-cdna4"></a>
## Optional: Use Gluon Petit MegaMoE on AMD CDNA4

Use this configuration for GPT-OSS 120B with MXFP4 weights on one node with
eight gfx950 GPUs. It sets tensor parallelism to 1, data parallelism to 8, and
expert parallelism to 8, and selects Gluon Petit for both the
mixture-of-experts and all-to-all backends. This backend supports at most 1024
prefill or decode tokens per rank.

## Verify the server

After starting any configuration, run the builder's verification request from
a second terminal. It returns HTTP `200 OK` when the server is ready. If you
changed `--host` or `--port`, replace `127.0.0.1:8000` with the address and
port where you reach the server.
