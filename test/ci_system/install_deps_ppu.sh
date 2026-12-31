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

# The SDK Triton discovers its PPU driver through ppu-smi on PATH.
command -v ppu-smi >/dev/null || {
    echo "Keep the SDK ppu-smi directory on PATH during installation and serving." >&2
    exit 1
}

constraints=$(mktemp)
requirements=$(mktemp)
trap 'rm -f "$constraints" "$requirements"' EXIT
python3 - "$constraints" "$requirements" <<'PYTHON'
import sys
import tomllib
from importlib.metadata import distributions, version
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

if sys.prefix == sys.base_prefix:
    raise RuntimeError("Activate a venv created with --system-site-packages in the PPU SDK image")

image_packages = (
    "torch", "torchvision", "triton", "apache-tvm-ffi", "flash-attn", "flash-attn-3",
    "flashinfer-python", "deep-gemm", "deep-ep", "pla", "tilelang",
    "torch-memory-saver", "xgrammar",
)
installed = {canonicalize_name(dist.metadata["Name"]) for dist in distributions()}
for name in ("torch", "triton"):
    if name not in installed:
        raise RuntimeError(f"Install the SDK's native {name} package before TokenSpeed")
Path(sys.argv[1]).write_text(
    "".join(f"{name}=={version(name)}\n" for name in image_packages if name in installed)
)
metadata = tomllib.loads(Path("python/pyproject.toml").read_text())
# Build against the SDK providers instead of installing accelerator wheels from PyPI.
excluded = {"tokenspeed-kernel", "tokenspeed-engine", "tokenspeed-xgrammar"}
# A base native SDK image need not include vision operators. Do not pull a
# CUDA torchvision wheel into a text-only PPU installation.
if "torchvision" not in installed:
    excluded.add("torchvision")
# Setuptools reads the engine SPDX license through packaging.licenses.
requirements = ["packaging>=24.2", *metadata["build-system"]["requires"]] + [
    requirement for requirement in metadata["project"]["dependencies"]
    if canonicalize_name(Requirement(requirement).name) not in excluded
]
# Use the SDK-compatible XGrammar distribution.
if "xgrammar" not in installed:
    requirements.append("xgrammar==0.2.9")
Path(sys.argv[2]).write_text("\n".join(requirements) + "\n")
PYTHON
export PIP_CONSTRAINT="$constraints"
python3 -m pip install -r "$requirements"

bash test/ci_system/install_tokenspeed_engine.sh
TOKENSPEED_KERNEL_BACKEND=ppu python3 -m pip install --no-deps --no-build-isolation \
    -e ./tokenspeed-kernel-ppu -e ./tokenspeed-kernel/python
python3 -m pip install --no-deps --no-build-isolation -e ./python

python3 - "$constraints" <<'PYTHON'
import sys
from importlib.metadata import version
from pathlib import Path

for line in Path(sys.argv[1]).read_text().splitlines():
    name, expected = line.split("==", 1)
    assert version(name) == expected, f"SDK image package changed: {name}"
PYTHON
echo "PPU source install complete."
