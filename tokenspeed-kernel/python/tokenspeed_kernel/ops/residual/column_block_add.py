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

"""In-place add into a column block of a wider tensor.

``target`` is typically a column block ``wide[:, start : start + width]``: its
rows are ``wide``'s row stride apart, so PyTorch's ``target += source`` takes
its generic strided elementwise path. The registered kernels compute the same
FP32 sum with one rounding to the target dtype, bit for bit.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel.profiling import ShapeCapture, kernel_scope
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_format_signature


def column_block_add_(
    target: torch.Tensor,
    source: torch.Tensor,
    *,
    override: str | None = None,
    solution: str | None = None,
) -> torch.Tensor:
    """Add ``source`` into ``target`` in place, as ``target += source`` rounds it.

    Args:
        target: ``[rows, width]`` tensor with unit column stride and any row
            stride, such as a column block of a wider tensor, whose elements do
            not overlap each other. Updated in place. Tensors off the GPU take
            ``target += source`` without kernel selection unless the call
            passes ``override`` or ``solution``.
        source: ``[rows, width]`` tensor of ``target``'s dtype and device with
            unit column stride and any row stride. It may be ``target`` itself
            but must not otherwise overlap it.
        override: Optional exact registered kernel name.
        solution: Optional registered solution name.

    Returns:
        ``target``.
    """
    if target.ndim != 2 or source.shape != target.shape:
        raise ValueError(
            f"target and source must share a [rows, width] shape, got "
            f"{tuple(target.shape)} and {tuple(source.shape)}"
        )
    if target.stride(1) != 1 or source.stride(1) != 1:
        raise ValueError(
            f"target and source need unit column stride, got {target.stride()} "
            f"and {source.stride()}"
        )
    if source.dtype != target.dtype or source.device != target.device:
        raise ValueError(
            f"source must match target's dtype and device, got {source.dtype} on "
            f"{source.device} and {target.dtype} on {target.device}"
        )
    rows, width = target.shape
    if rows == 0 or width == 0:
        return target
    requested = override is not None or solution is not None
    if target.device.type not in ("cuda", "npu") and not requested:
        target += source
        return target
    traits = {"num_tokens": rows, "hidden_size": width}
    signature = dense_format_signature(
        ("target", "source"), (target.dtype, source.dtype)
    )
    kernel = select_kernel(
        "residual",
        "column_block_add",
        signature,
        traits=traits,
        override=override,
        solution=solution,
    )
    ShapeCapture.get().record(
        "residual", "column_block_add", kernel.name, target.dtype, traits
    )
    with kernel_scope(
        "residual",
        "column_block_add",
        target.dtype,
        kernel_name=kernel.name,
        **traits,
    ):
        kernel(target, source)
    return target
