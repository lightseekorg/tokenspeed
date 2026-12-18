# GLM5 / GLM5.2

Use this recipe to serve GLM5 or GLM5.2. The example serves the GLM5.2 FP8
checkpoint on eight GPUs with tensor parallelism and expert parallelism.

GLM5 launches usually need remote code, long context, expert parallelism, FP8 KV
cache, and the TRTLLM MoE backend.

## Prerequisites

Before you start the server, prepare the following:

- A TokenSpeed installation in your serving environment. For installation
  instructions, see [Getting started](../guides/getting-started.md).
- Access to the [`zai-org/GLM-5.2-FP8` checkpoint on Hugging Face](https://huggingface.co/zai-org/GLM-5.2-FP8).
- Eight NVIDIA GPUs of one supported platform.

## Launch the server

Select your hardware.

<RecipeBuilder :models="['glm-5-2']" />

<a id="configure-the-reasoning-parser"></a>
## Optional: Configure the reasoning parser

TokenSpeed defaults the reasoning parser to `glm45`. To override this default,
pass an explicit `--reasoning-parser` value.

<a id="integrate-a-custom-attention-backend"></a>
## Optional: Integrate a custom attention backend

GLM5 DeepSeek Sparse Attention prefill planning reuses the host-side request
lengths and the packed page/row plan across full-indexer layers. When you
integrate a custom attention backend, keep the scheduler-provided CPU length
mirrors populated to avoid device synchronization in this path.
