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

import runpy
from pathlib import Path

from packaging.requirements import Requirement

INSTALLER = Path(__file__).with_name("install_deps_cu129.py")
WORKSPACE = Path(__file__).resolve().parents[2]


def test_every_native_package_comes_from_an_exact_kernel_pin(monkeypatch):
    # The installer evaluates the checkout's cu129 kernel metadata.
    monkeypatch.setenv("TOKENSPEED_KERNEL_BACKEND", "cuda")
    monkeypatch.setenv("TOKENSPEED_KERNEL_CUDA_VARIANT", "cu129")
    installer = runpy.run_path(str(INSTALLER))

    requirements = installer["kernel_requirements"](WORKSPACE)
    native = [
        Requirement(line) for line in installer["native_requirements"](requirements)
    ]

    # A native package missing here, such as Mooncake, would be resolved from
    # PyPI's CUDA 13 build instead of the cu129 index.
    assert {requirement.name for requirement in native} == installer["NATIVE_PACKAGES"]
    assert all(
        [specifier.operator for specifier in requirement.specifier] == ["=="]
        for requirement in native
    )
