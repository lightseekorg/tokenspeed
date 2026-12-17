# Getting started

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
instructions, see [Nightly releases](weekly-release.md#nightly-releases).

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

2. Install the Python runtime as an editable package:

   ```bash
   export PIP_BREAK_SYSTEM_PACKAGES=1
   pip install -e "./python" --no-build-isolation
   ```

3. Install the kernel package. Its Python package metadata installs the
   selected backend dependencies automatically, including the backend's
   Mooncake build:

   ```bash
   pip install -e tokenspeed-kernel/python/ --no-build-isolation
   ```

4. Install the engine package, which builds the native extensions and C++
   scheduler together:

   ```bash
   pip install -e tokenspeed-engine/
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
### Optional: Launch on AMD RDNA4 (`gfx1201`)

`gfx1201` devices, including the Radeon AI PRO R9700, use the existing portable
Triton kernels and ROCm library implementations. Install a ROCm PyTorch build
that includes `gfx1201` device support. Dense BF16 inference is the initial
supported path. TokenSpeed does not enable the `gfx950` and `gfx1250`
specialized kernels for this architecture.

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
detection reports RDNA4 separately
from CDNA4/CDNA5. CDNA-specific matrix and async-copy capabilities remain
disabled for `gfx1201`.

On a 32 GB card, the CUDA graph reserve or the request limit can leave no
room for the KV cache at startup. Try a lower `--max-num-seqs` or, if the
reserve includes prefill graphs, `--disable-prefill-graph`. Shortening the
context can require more requests for the same prefill token budget.
Qwen4 models on one card also need their per-layer embedding
(PLE) table in host memory: pass
`--hf-overrides '{"ple_offload_embedding": true}'` (see
[Override model configuration](../recipes/qwen3-8-flash-next.md#optional-override-model-configuration)).
