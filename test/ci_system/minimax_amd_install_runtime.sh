#!/usr/bin/env bash
# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

set -euo pipefail
# Called inside the selected image, after its HIP kernel environment is prepared.
source /runner-env/kernel/bin/activate
cd /runtime-src
export PIP_CONSTRAINT=/results/runtime-constraints.txt
python - <<'PY'
from importlib.metadata import version
from pathlib import Path

# Keep native GPU libraries matched to the selected immutable container image.
packages = ("torch", "torchvision", "triton", "amd-aiter", "flydsl", "torch_memory_saver")
Path("/results/runtime-constraints.txt").write_text(
    "".join(f"{name}=={version(name)}\n" for name in packages)
)
PY
export CARGO_HOME=/runner-env/cargo
export RUSTUP_HOME=/runner-env/rustup
export CARGO_TARGET_DIR=/runner-env/cargo-target
export CI_WHEEL_CACHE_DIR=/runner-env/wheelhouse
export PATH="$CARGO_HOME/bin:$PATH"
export MAX_JOBS=16 CARGO_BUILD_JOBS=16
export TOKENSPEED_KERNEL_BACKEND=rocm
export TOKENSPEED_KERNEL_GIT_SHA="$GITHUB_SHA"
export PIP_CACHE_DIR=/runner-env/pip-cache

if [[ ! -x "$CARGO_HOME/bin/cargo" ]]; then
    curl --fail --location --retry 2 --max-time 120 \
        https://sh.rustup.rs -o /runner-env/rustup-init.sh
    sh /runner-env/rustup-init.sh -y --no-modify-path --profile minimal --default-toolchain stable
fi
rustc --version | tee /results/rust-version.txt
python -m pip install "setuptools<82" wheel cmake ninja
python -m pip install --no-deps --no-build-isolation ./tokenspeed-kernel-amd
python -m pip install --no-build-isolation ./tokenspeed-kernel/python
WORKSPACE=/runtime-src bash test/ci_system/install_tokenspeed_engine.sh
# Save the slow gateway download on the persistent volume before pip resolves
# runtime dependencies. Its digest is verified before installation.
python -m test.ci_system.minimax_amd_wheel
python -m pip install --no-deps /runner-env/wheelhouse/tokenspeed_smg-1.16.0.post20261204-cp311-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
python -m pip install --no-build-isolation ./python
python -m pip freeze > /results/runtime-packages.txt
ts serve --help > /results/serve-help.txt
printf '%s\n' "$GITHUB_SHA" > /runner-env/runtime-source-commit
echo 'Runtime installation and CLI passed; model construction requires the GPU validation step.'
