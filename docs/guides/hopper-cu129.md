<a id="experimental-hopper--cuda-129-installation"></a>
<a id="experimental-hopper-cuda-12-9-installation"></a>
# Install TokenSpeed on Hopper with CUDA 12.9

This experimental source-install recipe targets H100 and H200 GPUs, CUDA
Toolkit 12.9, and Python 3.11 on Linux. It installs the kernel package,
`tokenspeed-engine` (which embeds the scheduler), and Python runtime from this
checkout. Perform GPU build and serving
validation on the target host.

## Prerequisites

Prepare the following resources before installing:

- A Linux host with an H100 or H200 GPU for build and serving validation.
- CUDA Toolkit 12.9, with `nvcc` available at `$CUDA_HOME/bin/nvcc`.
- Python 3.11 and `uv` to create the fresh environment in this procedure, or an
  existing activated Python 3.11 virtual environment.
- A host C++ compiler, OpenSSL development files, and required runtime
  libraries.
- A Rust toolchain for the `tokenspeed-engine` build. If `cargo` is missing,
  the installer downloads `rustup`.
- A TokenSpeed source checkout. If you maintain CUDA 12 and CUDA 13
  installations concurrently, use separate checkouts as well as separate
  virtual environments because editable installs share the checkout's native
  output directory.

The recipe does not run `apt` or `sudo`. Each pip call uses the active Python
interpreter and inherits proxy environment variables.

## Install from this checkout

For the first installation, use a fresh environment to avoid carrying over CUDA
13 packages from a previous installation.

1. From the repository root, create and activate a Python 3.11 environment:

   ```bash
   uv venv .venv-cu129 --python 3.11 --seed
   source .venv-cu129/bin/activate
   ```

   If you already have a clean Python 3.11 environment, activate it and continue
   with the next step.

2. Set `CUDA_HOME` to the CUDA 12.9 toolkit location. Replace
   `/usr/local/cuda` if the toolkit is installed elsewhere:

   ```bash
   export CUDA_HOME=/usr/local/cuda
   ```

3. Install the packages from the checkout:

   ```bash
   CUDA_VARIANT=cu129 bash test/ci_system/install_deps.sh
   ```

Before changing packages, the helper checks Linux, Python 3.11, an active
virtual environment, and the version reported by `$CUDA_HOME/bin/nvcc`. The
helper also selects that compiler explicitly for the in-tree kernel build.

The helper rejects installed CUDA 13 runtime packages and Torch wheels marked
`cu13`. It reports the conflicting distributions and leaves them installed. Use
a fresh cu129 environment instead of mixing the two stacks because constraints
cannot remove unrelated CUDA 13 packages left in an old environment.

## Package and build behavior

The explicit `CUDA_VARIANT=cu129` value dispatches to
`test/ci_system/install_deps_cu129.py`. The recipe uses Torch `2.14.0+cu126` and
torchvision `0.29.0+cu126` from the PyTorch cu126 index because this Torch release
has no cu129 wheels. Its Python CUDA runtime packages use CUDA 12.6.3, while
`CUDA_HOME` and the native kernel compiler remain on CUDA Toolkit 12.9.
Native TokenSpeed wheels still come from the LightSeek cu129 index.

The installer replaces the checkout's Torch `2.16.0` and torchvision `0.29.2`
pins with Torch `2.14.0+cu126` and torchvision `0.29.0+cu126`, and replaces
`tokenspeed-deepgemm`, `tokenspeed-flashmla`, and
`tokenspeed-fast-hadamard-transform` with builds for that Torch
(`2.9.4.post20261126`, `1.0.0.post20260924`, and `1.1.0.post20260920`). These
cu129 pins are maintained in `_selected_install_requires` in
`tokenspeed-kernel/python/setup.py`; the Torch and torchvision constraints are
also enforced by `test/ci_system/install_deps_cu129.py`. The installer switches
the CuTe runtime to cu12, and omits the CUDA-13-only CuteDSL KDA AOT package.
It adds its own version constraints, and each installation step selects its
package index explicitly. The installer excludes global pip configuration,
environment-supplied requirements files, and extra package indexes, so pip
cannot choose native wheels with identical public versions from a cu134 source.
The installer process clears environment flags that force reinstallation,
ignore installed packages, or redirect pip outside the active environment. The
other checkout pins remain authoritative, including the `tokenspeed-mla`
version.

The kernel build uses the adjusted dependency metadata, skips its default
build-time pip install, and rebuilds the in-tree CUDA kernels for `sm90a`.
Each kernel group records its successful build's CUDA toolkit, compiler paths,
architecture and compile flags, and library search paths. Returning to a CUDA 13
build invalidates CUDA 12 artifacts even when their timestamps are newer than
the sources. Missing or invalid identities also trigger a rebuild. The kernel
build removes the old identity before rebuilding and publishes a new one only
after a successful link. This prevents a failed partial rebuild from advertising
mixed binaries as reusable.

The scheduler builds in a temporary directory. Without the cu129 opt-in, the
existing NVIDIA and ROCm installers and package metadata are unchanged.

## Optional: Test a temporary DeepEP build

DeepEP follows the same pinned installation path as the other native packages.
The dependency remains `tokenspeed-deepep==2.1.0.post20260810`; pending upstream
DeepEP changes are maintained separately from TokenSpeed.

To test a temporary build, install the complete environment before replacing
DeepEP with a manual wheel:

1. In the activated environment, set `DEEPEP_WHEEL` to the path of the cu129
   wheel for Python 3.11:

   ```bash
   export DEEPEP_WHEEL=/path/to/deepep-cu129.whl
   ```

   Replace `/path/to/deepep-cu129.whl` with the path to your wheel.

2. From the repository root, install the complete environment:

   ```bash
   CUDA_VARIANT=cu129 bash test/ci_system/install_deps.sh
   ```

3. Reinstall the manual wheel without dependencies:

   ```bash
   python -m pip install --force-reinstall --no-deps "$DEEPEP_WHEEL"
   ```

   A successful reinstall exits with status `0`.

Rerunning the environment installer restores the declared native package pins,
so apply the manual wheel again afterward when testing pending upstream work.
The installer does not patch DeepEP or add development-version exceptions.
Update the official dependency pin after upstream releases the changes.

## Update the source installation

After updating the checkout, rerun the installation command in the activated
environment to rebuild the kernel and scheduler and refresh the editable
runtime installation:

```bash
CUDA_VARIANT=cu129 bash test/ci_system/install_deps.sh
```

## Verify the installation

The installer finishes with `python -m pip check`. On the target host, also
verify imports and the command-line interface before running model-specific
kernel and serving tests:

```bash
tokenspeed env
python -c 'import torch; import tokenspeed_kernel; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
tokenspeed serve --help
```

All commands should exit successfully. The Python command prints the Torch
version, Torch CUDA runtime version, and GPU name. Dependency checks alone do
not validate binary ABI compatibility or model serving correctness.

Next, follow [Launching a server](launching.md) to verify model serving with an
API request, or choose a configuration from [Model recipes](../recipes/models.md).
