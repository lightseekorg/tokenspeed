<a id="nemotron-3-super"></a>
# Nemotron 3 Super

Use this recipe to serve `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4`
with TokenSpeed and optionally enable multi-token prediction (MTP) speculative
decoding.

## Prerequisites

Before you start, complete the following setup:

- Install TokenSpeed in an environment that supports the checkpoint's
  FlashInfer TRT-LLM MoE implementation. For installation instructions, see
  [Getting started](../guides/getting-started.md).
- Make the `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` checkpoint
  available to the server.
- Provide one NVIDIA GPU of a supported platform.

## Launch the server

Select your hardware, and turn on **MTP speculative decoding** if you want it.

<RecipeBuilder :models="['nemotron-3-super']" />

<a id="enable-mtp-speculative-decoding"></a>
## Optional: Enable MTP speculative decoding

The checkpoint's multi-token prediction head serves as the draft model for
speculative decoding. The **MTP speculative decoding** option in the builder
adds three speculative steps and four draft tokens.

ReplaySSM is enabled by default: verification leaves the committed Mamba2 state
untouched, and one kernel then rebuilds every layer's accepted state instead of
storing a state per draft token. To store a state per draft token instead, pass
`--disable-replay-ssm`.

## Model architecture and cache settings

The checkpoint is a Nemotron-H hybrid with 88 blocks:

- 40 Mamba2 layers.
- 40 latent MoE layers.
- 8 grouped-query attention layers without positional encoding.

Only the Mamba2 and attention blocks own cache state, so the cache plans 48
layers. The routed experts use squared ReLU with NVFP4 weights on the
FlashInfer TRT-LLM MoE, routed inside the kernel. Some dense projections are
FP8 and the rest are BF16, as specified by the checkpoint's per-layer ModelOpt
configuration.

The checkpoint's KV cache scheme is FP8 with unit scales. TokenSpeed does not
detect this scheme automatically, so pass `--kv-cache-dtype fp8`. The Mamba2
SSM state is FP32.
