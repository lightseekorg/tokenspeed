# Get started with TokenSpeed

Install TokenSpeed with nightly wheels or from source, verify the runtime, and
then launch a server.

## Prerequisites

Prepare the resources required by your installation path:

- For CUDA nightly wheels, use an NVIDIA GPU host with CUDA 13. For ROCm
  nightly wheels, use a ROCm 7.2 GPU host on Linux x86_64.
- Use an activated Python 3.11–3.13 environment for nightly wheels, or an
  activated Python 3.11 or later environment for a source installation.
- If you use the runner container, install Docker with GPU support and provide
  enough shared memory for model serving.
- If you build the engine from source, install Rust, CMake, and the OpenSSL
  development headers. For more information, see the
  [engine build instructions](https://github.com/lightseekorg/tokenspeed/blob/main/tokenspeed-engine/README.md).
- Obtain access to the model checkpoints that you plan to serve.

## Choose an installation method

Choose one installation path. Each link goes to a section of this page:

- **[CUDA nightly wheels](#install-cuda-nightly-wheels)**: Install prebuilt
  packages for a CUDA 13 environment.
- **[ROCm nightly wheels](#install-rocm-nightly-wheels)**: Install ROCm PyTorch
  before installing TokenSpeed from the separate ROCm index.
- **[Source installation](#from-source)**: Install the runtime, kernel, and
  engine from a repository checkout. For H100/H200 with CUDA Toolkit 12.9, use
  the dedicated [Hopper / CUDA 12.9 source-install recipe](hopper-cu129.md).

<a id="start-a-runner-container"></a>
## Optional: Start a runner container

Use the runner container as your development environment. Replace
`/raid/cache` with the host directory that you want to mount as the container's
cache directory.

1. Pull the runner image:

   ```bash
   docker pull lightseekorg/tokenspeed-runner:latest
   ```

2. Start a detached container with GPU access and host networking:

   ```bash
   docker run -itd \
     --shm-size 32g \
     --gpus all \
     -v /raid/cache:/home/runner/.cache \
     --ipc=host \
     --network=host \
     --pid=host \
     --privileged \
     --name tokenspeed \
     lightseekorg/tokenspeed-runner:latest \
     /bin/bash
   ```

   The command prints the container ID when Docker starts the container.

3. Open a shell in the container:

   ```bash
   docker exec -it tokenspeed /bin/bash
   ```

Run the installation commands in this shell, or in an activated environment on
the host if you do not use the container.

## Install packages

Install TokenSpeed from nightly wheels or from source.

### Nightly wheels

Configure only one nightly backend index in each Python environment. Do not use
both the CUDA and ROCm nightly indexes at once: kernel wheels have the same
version but different backend dependencies.

#### Install CUDA nightly wheels

On a CUDA 13 GPU host, install or upgrade TokenSpeed in an activated Python
3.11–3.13 environment:

```bash
python -m pip install --upgrade tokenspeed \
  --extra-index-url https://lightseek.org/whl/nightly
```

If you use `uv`, run the equivalent command:

```bash
uv pip install --upgrade tokenspeed \
  --index https://lightseek.org/whl/nightly
```

Nightly packages use `.postYYYYMMDD` versions. To select a particular date,
explicitly pin `tokenspeed`, `tokenspeed-kernel`, and `tokenspeed-engine` in the
same installation command. This keeps all three packages on the selected date
when newer nightlies are available. This example selects December 5, 2026:

```bash
python -m pip install \
  "tokenspeed==0.1.1.post20261205" \
  "tokenspeed-kernel==0.1.5.post20261205" \
  "tokenspeed-engine==0.1.1.post20261205" \
  --extra-index-url https://lightseek.org/whl/nightly
```

To reinstall a replaced nightly with the same version, add `--no-cache-dir` and
`--force-reinstall` to the pinned installation command.

#### Install ROCm nightly wheels

For ROCm 7.2 on Linux x86_64, complete these steps in a fresh, activated Python
3.11–3.13 environment:

1. Install ROCm PyTorch:

   ```bash
   python -m pip install "torch==2.14.0" "torchvision==0.29.0" \
     --index-url https://download.pytorch.org/whl/rocm7.2
   ```

2. Install or upgrade TokenSpeed from the separate ROCm nightly index:

   ```bash
   python -m pip install --upgrade tokenspeed \
     --extra-index-url https://lightseek.org/whl/nightly/rocm7.2
   ```

3. Verify the ROCm PyTorch build and installed dependencies:

   ```bash
   python -c 'import torch; assert torch.version.hip, torch.__version__'
   python -m pip check
   ```

   Both commands exit with status `0` when the ROCm build and installed
   dependencies pass these checks.

Preinstalling ROCm PyTorch matters because pip's extra index does not take
priority over PyPI when selecting dependencies. The ROCm index supplies ROCm
`tokenspeed-kernel` wheels, while both indexes link the same pure-Python
TokenSpeed wheel. When upgrading, avoid accidentally choosing a newer CUDA-only
PyPI release.

To select a particular ROCm nightly, pin `tokenspeed`, `tokenspeed-kernel`, and
`tokenspeed-engine` as above, but use
`https://lightseek.org/whl/nightly/rocm7.2` as the extra index once all three
versions are available there.

For the nightly publication schedule, replacement behavior, and recovery
instructions, see [Nightly releases](../operations/component-release.md#nightly-releases).

### From source

For H100/H200 with CUDA Toolkit 12.9, follow the
[Hopper / CUDA 12.9 source-install recipe](hopper-cu129.md) instead of this
procedure.

For the default runner environment, install the packages from a checkout in an
activated Python 3.11 or later environment:

1. Clone the repository and change to its root directory:

   ```bash
   git clone https://github.com/lightseekorg/tokenspeed.git
   cd tokenspeed
   ```

2. Install the build tools required by the non-isolated editable installs:

   ```bash
   export PIP_BREAK_SYSTEM_PACKAGES=1
   pip install "setuptools==83.0.0" wheel
   ```

   For CUDA builds in any active environment that does not already have the
   CUDA build dependencies installed (including a fresh virtual environment
   inside the runner container), install them before the non-isolated editable
   install, or omit `--no-build-isolation` so `pip` provisions them in an
   isolated build environment:

   ```bash
   pip install -r tokenspeed-kernel/python/requirements/cuda.txt
   ```

3. Install the kernel package first. Its Python package metadata installs the
   selected backend dependencies automatically, including the backend's
   Mooncake build. Installing the local package before the runtime also
   satisfies the runtime's development-version dependency floor:

   ```bash
   pip install -e tokenspeed-kernel/python/ --no-build-isolation
   ```

4. Install the engine package, which builds the native extensions and C++
   scheduler together:

   ```bash
   pip install -e tokenspeed-engine/
   ```

5. Install the Python runtime as an editable package:

   ```bash
   pip install -e "./python" --no-build-isolation
   ```

<a id="verify"></a>
## Verify the installation

Verify the installation from the same activated environment:

```bash
python -m pip check
tokenspeed env
tokenspeed serve --help
```

All three commands should exit successfully. `tokenspeed env` prints the
runtime environment, and `tokenspeed serve --help` prints the server options.

<a id="launch"></a>
## Launch a server

Follow [Launching a server](launching.md) to start your first server, check its
readiness, and verify inference with an API request. For model-specific launch
configurations, see [Model recipes](../recipes/models.md).

<a id="amd-rdna4-gfx1201"></a>
<a id="amd-rdna3-gfx1100"></a>
### Optional: Launch on AMD RDNA3 (`gfx1100`) or RDNA4 (`gfx1201`)

`gfx1100` devices, including the Radeon PRO W7900, and `gfx1201` devices,
including the Radeon AI PRO R9700, use the existing portable Triton kernels and
ROCm library implementations. Install a ROCm PyTorch build that includes device
support for your architecture. Dense BF16 inference is the initial supported
path. TokenSpeed does not enable the `gfx950` and `gfx1250` specialized kernels
for these architectures. `gfx1100` has no FP8 matrix instructions, and FP8
checkpoints are untested there.

For a small single-GPU model, start with Triton attention and eager execution:

```bash
tokenspeed serve Qwen/Qwen3-0.6B \
  --host 127.0.0.1 \
  --dtype bfloat16 \
  --world-size 1 \
  --attention-backend triton \
  --enforce-eager \
  --disable-prefill-graph
```

Use `Qwen/Qwen3-0.6B` as the model name when verifying this server with the API
request in [Launching a server](launching.md#minimal-launch). Architecture
detection reports RDNA3 and RDNA4 separately from CDNA4/CDNA5. CDNA-specific
matrix and async-copy capabilities remain disabled for `gfx1100` and `gfx1201`.

On a 32 GB card, the CUDA graph reserve or the request limit can leave no
room for the KV cache at startup. Try a lower `--max-num-seqs` or, if the
reserve includes prefill graphs, `--disable-prefill-graph`. Shortening the
context can require more requests for the same prefill token budget.
Qwen4 models with a predictive latent embedding (PLE) table also need it in
host memory on one card: pass
`--hf-overrides '{"ple_offload_embedding": true}'` (see
[Override the model configuration](../recipes/qwen3-8-flash-next.md#override-the-model-configuration)).

<a id="ascend-npu"></a>
### Optional: Launch on Ascend NPU

Use one Ascend NPU and the prepared ARM64/Python 3.12 stack described in the
[NPU kernel setup](https://github.com/lightseekorg/tokenspeed/blob/main/tokenspeed-kernel-npu/README.md#development-environment).
Load the CANN environment, allocate one NPU to the process, and pre-stage the
checkpoint before starting. The procedure doesn't download the model.

The [NPU model CI task](https://github.com/lightseekorg/tokenspeed/blob/main/test/ci/eval/qwen3-0.6b-evalscope-gsm8k-npu.yaml)
runs unquantized Qwen3-0.6B on one NPU with BF16 weights, paged MHA, eager
prefill and decode, and greedy sampling. To reproduce this serving
configuration, follow these steps:

1. From the repository root, install the runtime and its pinned dependencies:

   ```bash
   bash test/ci_system/install_deps_npu.sh
   ```

   The source installer builds the native engine and installs the runtime's
   pinned dependencies, including SMG, while preserving the image's accelerator
   packages.

2. Set the runtime environment for the NPU process:

   ```bash
   export PYTHONPATH="$PWD/python:$PWD/tokenspeed-kernel/python:$PWD/tokenspeed-kernel-npu/python:$PWD/tokenspeed-scheduler/python${PYTHONPATH:+:$PYTHONPATH}"
   export TORCH_DEVICE_BACKEND_AUTOLOAD=1
   export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
   export TORCH_HCCL_ZERO_COPY=0
   export TASK_QUEUE_ENABLE=1
   export ASCEND_LAUNCH_BLOCKING=0
   ```

3. Set `MODEL_PATH` to the pre-staged Qwen3-0.6B checkpoint and verify that its
   configuration is readable. CI mounts `/data/weights/Qwen3-0.6B` read-only;
   replace this path with your local checkpoint path outside CI:

   ```bash
   # CI mounts this checkpoint read-only; use your local checkpoint path otherwise.
   MODEL_PATH=/data/weights/Qwen3-0.6B
   test -r "$MODEL_PATH/config.json"
   ```

4. Start the server with paged MHA, eager execution, and greedy sampling:

   ```bash
   python3 -m tokenspeed.cli serve \
     --model "$MODEL_PATH" \
     --served-model-name Qwen3-0.6B \
     --device npu --tensor-parallel-size 1 --dtype bfloat16 \
     --attention-backend mha --sampling-backend greedy \
     --disable-prefill-graph --enforce-eager --disable-pdl \
     --max-model-len 4096 --max-num-seqs 4 --max-total-tokens 16384 \
     --host 127.0.0.1
   ```

   The standard `mha` backend selects registered Ascend kernels.
   `--enforce-eager` disables decode ACL Graphs in this CI configuration; it is
   intentional. ACL Graph capture is a separate mode with its own capture-size
   and capacity validation, and this procedure does not exercise it.

5. After `/readiness` succeeds, verify the chat endpoint with the served model
   name. Because `--sampling-backend greedy` performs argmax, use
   `temperature=0`; request-level `top_p` and `top_k` do not turn it into
   stochastic sampling:

   ```bash
   curl http://127.0.0.1:8000/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{
       "model": "Qwen3-0.6B",
       "messages": [{"role": "user", "content": "What is 2 + 2?"}],
       "temperature": 0,
       "max_tokens": 64,
       "chat_template_kwargs": {"enable_thinking": false}
     }'
   ```

   A successful request returns a chat completion for `Qwen3-0.6B`, confirming
   that the server is ready and the served model name matches the request.

The separate GSM8K task uses the same server configuration and evaluates the
first 100 examples with four concurrent requests, thinking disabled, and a
1,024-token generation limit. Its 0.60 accuracy floor is a bounded regression
check, not a full benchmark claim. For triggers, installation behavior, and
reports, see [NPU CI](../operations/npu-operator-ci.md#qwen3-model-evaluation).

Multi-NPU and ACL Graph configurations need their own validation; the
single-NPU eager task does not establish their coverage.
