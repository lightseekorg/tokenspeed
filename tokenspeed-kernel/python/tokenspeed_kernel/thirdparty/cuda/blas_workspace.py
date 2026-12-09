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

"""Prepare ATen-owned BLAS buffers without running or changing a GEMM."""

import functools
import hashlib
from pathlib import Path

import torch
from tokenspeed_kernel.platform import prepare_cuda_toolkit_env


@functools.cache
def _load():
    prepare_cuda_toolkit_env()
    from torch.utils.cpp_extension import load

    source = Path(__file__).parent / "csrc" / "blas_workspace.cpp"
    identity = hashlib.sha256(source.read_bytes())
    identity.update(
        f"{torch.__version__}:{torch.version.git_version}:{torch.version.cuda}".encode()
    )
    return load(
        name=f"tokenspeed_blas_workspace_{identity.hexdigest()[:16]}",
        sources=[str(source)],
        extra_cflags=["-O2", "-std=c++20"],
        with_cuda=True,
        verbose=False,
    )


def prepare() -> None:
    """Prepare both current-stream ATen workspace caches in the caller's region."""
    _load().prepare()
