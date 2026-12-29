# Inkling

This recipe serves Inkling with its NVFP4 checkpoint on NVIDIA GPUs or its
MXFP4 checkpoint on AMD GPUs. Both commands use four-way attention and
mixture-of-experts (MoE) tensor parallelism, prefix caching, and three-step
multi-token prediction (MTP). For architecture, kernel, and performance
details, see
[TML Inkling at Day 0: FP4 Inference on NVIDIA and AMD with TokenSpeed](https://lightseek.org/blog/tokenspeed-inkling.html).

## Before you begin

- Install TokenSpeed, or install Docker with GPU support to use the published
  container image. For installation instructions, see
  [Get started with TokenSpeed](../guides/getting-started.md).
- Use four GPUs and get access to the checkpoint for your vendor:

  | Vendor | Checkpoint | Hardware |
  | --- | --- | --- |
  | NVIDIA | `thinkingmachines/Inkling-NVFP4` | GB200, B200, GB300, or B300 |
  | AMD | `lightseekorg/Inkling-MXFP4` | MI355X or MI350X |

## Launch the server

Select your hardware. To run in the published container instead of an
existing TokenSpeed environment, turn on **Docker image**.

<RecipeBuilder :models="['inkling']" />

If you pull the Docker image, start a container from it with access to the
four GPUs and the serving port, and open a shell in that container. Run the
launch and readiness commands in that shell.
