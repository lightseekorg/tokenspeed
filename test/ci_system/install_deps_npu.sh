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

# Keep the CANN-compatible packages supplied by the runner image. Native engine
# and Python runtime must come from this checkout, not a moving nightly wheel.
constraints=$(mktemp)
requirements=$(mktemp)
trap 'rm -f "$constraints" "$requirements"' EXIT
python3 - "$constraints" "$requirements" <<'PYTHON'
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path
from packaging.requirements import Requirement

image_packages = (
    "torch", "torch-npu", "triton", "triton-ascend", "transformers",
    "compressed-tensors", "apache-tvm-ffi", "protobuf", "pytest",
)
Path(sys.argv[1]).write_text(
    "".join(f"{name}=={version(name)}\n" for name in image_packages)
)
metadata = tomllib.loads(Path("python/pyproject.toml").read_text())
# The engine is built below; kernel Python modules are loaded from the checkout
# by the task, avoiding the standalone package's older Triton-Ascend pin.
# This model task runs application source via PYTHONPATH. Keep the image
# pytest required by Triton-Ascend; runtime development tests run separately.
source_packages = {"tokenspeed-kernel", "tokenspeed-engine", "pytest"}
Path(sys.argv[2]).write_text(
    "\n".join(
        requirement for requirement in metadata["project"]["dependencies"]
        if Requirement(requirement).name.lower().replace("_", "-") not in source_packages
    ) + "\n"
)
PYTHON
export PIP_CONSTRAINT="$constraints"
python3 -m pip install --only-binary=:all: -r "$requirements"
bash test/ci_system/install_tokenspeed_engine.sh
python3 -m pip check
python3 - "$constraints" <<'PYTHON'
import sys
from importlib.metadata import version
from pathlib import Path

for line in Path(sys.argv[1]).read_text().splitlines():
    name, expected = line.split("==", 1)
    assert version(name) == expected, f"Runner image package changed: {name}"
PYTHON
