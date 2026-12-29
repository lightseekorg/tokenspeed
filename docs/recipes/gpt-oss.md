# gpt-oss-20b and gpt-oss-120b

This recipe serves gpt-oss-20b on one GPU or gpt-oss-120b with tensor
parallelism. On AMD CDNA4, gpt-oss-120b with MXFP4 weights also runs on Gluon
Petit MegaMoE.

## Before you begin

- Install TokenSpeed. For instructions, see
  [Get started with TokenSpeed](../guides/getting-started.md).
- Get access to `openai/gpt-oss-20b` or `openai/gpt-oss-120b`.
- Use the hardware for your configuration: one GPU for gpt-oss-20b, four GPUs
  for gpt-oss-120b with tensor parallelism, or one node with eight gfx950 GPUs
  for Gluon Petit MegaMoE.

## Launch the server

Select the model and your hardware.

<RecipeBuilder :models="['gpt-oss-120b', 'gpt-oss-20b']" />

For larger deployments, tune tensor parallelism, the scheduler token budget,
and the KV cache dtype. For the order, see
[Tune a configuration](models.md#tune-a-configuration).

## Use Gluon Petit MegaMoE on AMD CDNA4

The Gluon Petit MegaMoE configuration serves gpt-oss-120b with MXFP4 weights
on one node with eight gfx950 GPUs. It sets tensor parallelism to 1, data
parallelism to 8, and expert parallelism to 8, and selects Gluon Petit for
both the mixture-of-experts and all-to-all backends.
