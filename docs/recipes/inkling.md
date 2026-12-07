<a id="inkling"></a>
# Inkling

Serve Inkling with its native NVFP4 checkpoint on NVIDIA GPUs or its MXFP4
checkpoint on AMD GPUs. Both launch commands use four-way attention and
mixture-of-experts (MoE) tensor parallelism, prefix caching, and three-step
multi-token prediction (MTP).

For architecture, kernel, and performance details, see
[TML Inkling at Day 0: FP4 Inference on NVIDIA and AMD with TokenSpeed](https://lightseek.org/blog/tokenspeed-inkling.html).

## Prerequisites

Choose the checkpoint and hardware for your GPU vendor:

| GPU vendor | Checkpoint | Supported hardware |
| --- | --- | --- |
| NVIDIA | `thinkingmachines/Inkling-NVFP4` | GB200, B200, GB300, or B300 |
| AMD | `lightseekorg/Inkling-MXFP4` | MI355X or MI350X |

Before you begin, make sure you have:

- Four compatible GPUs for the selected configuration.
- Access to the selected checkpoint.
- Docker with GPU support to use the provided container image, or an existing
  TokenSpeed environment that provides the `ts serve` command.
- `curl` for the readiness checks.

<a id="pull-the-docker-image"></a>
<a id="nvidia"></a>
<a id="nvidia-1"></a>
<a id="amd"></a>
<a id="amd-1"></a>
## Launch the server

Select your hardware. To run in the published container instead of an
existing TokenSpeed environment, turn on **Docker image**. The builder prints
the commands to prepare, launch, and verify the server. Hardware without a
command for this model is unavailable.

<RecipeBuilder :models="['inkling']" />

If you pull the Docker image, start a container from it with access to the
four GPUs and the serving port, and open a shell in that container. Run the
launch and readiness commands in that shell.

The commands use the published checkpoint IDs directly, so you don't need to
replace any placeholders. On NVIDIA, the command selects FA4 attention and the
FlashInfer TRT-LLM MoE backend. A ready server returns an HTTP `200 OK` status
code to the readiness request.
