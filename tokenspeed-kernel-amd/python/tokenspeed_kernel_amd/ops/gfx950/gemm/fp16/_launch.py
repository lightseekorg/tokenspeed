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

"""Launch-side helpers shared by the gfx950 BF16 GEMM kernels."""

from __future__ import annotations

import functools

import torch


@functools.lru_cache(maxsize=None)
def num_cus(device_index: int) -> int:
    """Compute units of the GPU with this index."""
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def check_bf16_operands(
    kernel: str, A: torch.Tensor, B: torch.Tensor, out: torch.Tensor
) -> None:
    """Raise unless ``A [M, K] x B [N, K] -> out [M, N]`` are contiguous BF16
    tensors on one GPU.

    Args:
        kernel: Kernel description for the error messages.
        A: Activation.
        B: Weight.
        out: Output.
    """
    if A.ndim != 2 or B.ndim != 2 or out.ndim != 2:
        raise ValueError(
            f"{kernel} expects 2-D operands, got {tuple(A.shape)} "
            f"{tuple(B.shape)} -> {tuple(out.shape)}"
        )
    M, K = A.shape
    N = B.shape[0]
    if B.shape[1] != K or out.shape != (M, N):
        raise ValueError(
            f"{kernel} expects [M, K] x [N, K] -> [M, N], got {tuple(A.shape)} "
            f"{tuple(B.shape)} -> {tuple(out.shape)}"
        )
    if not (A.dtype == B.dtype == out.dtype == torch.bfloat16):
        raise TypeError(
            f"{kernel} expects BF16 tensors, got {A.dtype} {B.dtype} {out.dtype}"
        )
    if not (A.is_cuda and B.device == A.device and out.device == A.device):
        raise ValueError(f"{kernel} expects all tensors on one GPU")
    if not (A.is_contiguous() and B.is_contiguous() and out.is_contiguous()):
        raise ValueError(f"{kernel} expects contiguous tensors")


def check_alignment(kernel: str, align: int, **tensors: torch.Tensor) -> None:
    """Raise unless every named tensor starts on an ``align``-byte boundary.

    Args:
        kernel: Kernel description for the error messages.
        align: Required alignment in bytes.
        **tensors: Tensors to check, keyed by the name to report.
    """
    for name, tensor in tensors.items():
        if tensor.data_ptr() % align:
            raise ValueError(f"{kernel} needs a {align}-byte aligned {name}")
