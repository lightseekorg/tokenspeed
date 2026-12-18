<a id="gpt-oss-20b-120b"></a>
# gpt-oss-20b / gpt-oss-120b

Serve gpt-oss-20b with one GPU or gpt-oss-120b with tensor parallelism. For
larger gpt-oss deployments, tune tensor parallelism, the scheduler token
budget, and the KV cache dtype. On AMD CDNA4, gpt-oss-120b with MXFP4 weights
also supports Gluon Petit MegaMoE.

## Prerequisites

- Complete the [Getting started](../guides/getting-started.md) setup so that the
  `tokenspeed` command is available.
- Make the `openai/gpt-oss-20b` or `openai/gpt-oss-120b` checkpoint accessible
  to the server.
- Match your hardware to the configuration: one GPU for the 20B example, four
  GPUs for the 120B tensor-parallel example, or one node with eight gfx950 GPUs
  for the Gluon Petit MegaMoE example.

## Launch the server

Select the model and your hardware.

<RecipeBuilder :models="['gpt-oss-120b', 'gpt-oss-20b']" />

<a id="gluon-petit-megamoe-on-amd-cdna4"></a>
## Optional: Use Gluon Petit MegaMoE on AMD CDNA4

Use this configuration for gpt-oss-120b with MXFP4 weights on one node with
eight gfx950 GPUs. It sets tensor parallelism to 1, data parallelism to 8, and
expert parallelism to 8, and selects Gluon Petit for both the
mixture-of-experts and all-to-all backends.
