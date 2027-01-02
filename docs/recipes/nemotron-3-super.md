# Nemotron 3 Super

This recipe serves `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` on one
NVIDIA GPU with optional multi-token prediction (MTP) speculative decoding.

## Before you begin

- Install TokenSpeed with support for the checkpoint's FlashInfer TRT-LLM MoE
  implementation. For instructions, see
  [Get started with TokenSpeed](../guides/getting-started.md).
- Use one NVIDIA GPU of a supported platform.
- Get access to `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4`.

## Launch the server

Select your hardware, and turn on **MTP speculative decoding** if you want
it.

<RecipeBuilder :models="['nemotron-3-super']" />

The checkpoint is a Nemotron-H hybrid with 40 Mamba2 layers, 40 latent MoE
layers, and 8 grouped-query attention layers without positional encoding. Its
KV cache scheme is FP8 with unit scales, which TokenSpeed doesn't detect, so
the command passes `--kv-cache-dtype fp8`. The Mamba2 SSM state is FP32.

## Enable MTP speculative decoding

The checkpoint's MTP head serves as the draft model. The
**MTP speculative decoding** option adds `--speculative-algorithm MTP`, which
uses the default three speculative steps and four draft tokens.

ReplaySSM is on by default: verification leaves the committed Mamba2 state
untouched, and one kernel then rebuilds every layer's accepted state instead
of storing a state per draft token. To store a state per draft token instead,
pass `--disable-replay-ssm`.
