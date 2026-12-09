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

"""ATen-compatible scoring, compiled into Torch's writable extension cache."""

import functools
import hashlib
from pathlib import Path

import torch
from tokenspeed_kernel.platform import prepare_cuda_toolkit_env


def available() -> bool:
    """The copied ATen selection and reduction require the Torch 2.9.0 CUDA ABI."""
    return torch.__version__.split("+")[0] == "2.9.0" and torch.version.cuda is not None


@functools.cache
def _load():
    if not available():
        raise RuntimeError(
            "This exact selection implementation requires CUDA Torch 2.9.0"
        )
    if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up full-vocabulary scoring before CUDA graph capture")
    prepare_cuda_toolkit_env()
    from torch.utils.cpp_extension import load

    directory = Path(__file__).parent / "csrc"
    # Separate source/ABI variants so concurrent processes never replace each other's library.
    identity = hashlib.sha256(f"{torch.__version__}:{torch.version.cuda}".encode())
    for name in ("full_vocab_scoring.cu", "full_vocab_scoring_topk.cuh"):
        identity.update((directory / name).read_bytes())
    load(
        name=f"full_vocab_scoring_{identity.hexdigest()[:16]}",
        sources=[str(directory / "full_vocab_scoring.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "--fmad=false",
            "-DCUB_WRAPPED_NAMESPACE=at_cuda_detail",
            "-gencode=arch=compute_90,code=sm_90",
        ],
        is_python_module=False,
    )
    return torch.ops.tokenspeed_full_vocab


def topk(logits, active, k):
    return _load().topk(logits, active, k)


def maximum(logits, values):
    return _load().maximum(logits, values)


def tail(logits, ids, log_z, row_maximum, active):
    return _load().tail(logits, ids, log_z, row_maximum, active)


def build() -> None:
    """Optionally populate the same cache used by startup's eager scoring warmup."""
    _load()


if __name__ == "__main__":
    build()
