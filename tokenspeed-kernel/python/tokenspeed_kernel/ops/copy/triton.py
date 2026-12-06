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

"""Row copies into strided destinations."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import current_platform

_COPY_ROWS_BLOCK = 2048


@triton.jit
def _copy_rows_kernel(
    src,
    dst,
    src_stride,
    dst_stride,
    COLS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = columns < COLS
    values = tl.load(src + row.to(tl.int64) * src_stride + columns, mask=mask)
    tl.store(dst + row.to(tl.int64) * dst_stride + columns, values, mask=mask)


def copy_rows(dst: torch.Tensor, src: torch.Tensor) -> None:
    """``dst.copy_(src)`` for 2D views with contiguous rows.

    On AMD, a destination whose rows lie apart (columns of a wider block)
    makes ``copy_`` move one element per lane at a time, while this launch
    moves whole vectors of each row. Other views and platforms take
    ``copy_``.

    Args:
        dst: ``[rows, cols]`` destination with a unit column stride.
        src: ``[rows, cols]`` source of ``dst``'s dtype and device, likewise.
    """
    if (
        not current_platform().is_amd
        or dst.ndim != 2
        or dst.shape != src.shape
        or dst.dtype != src.dtype
        or dst.device != src.device
        or not dst.is_cuda
        or dst.stride(1) != 1
        or src.stride(1) != 1
    ):
        dst.copy_(src)
        return
    rows, cols = dst.shape
    if rows == 0 or cols == 0:
        return
    _copy_rows_kernel[(rows, triton.cdiv(cols, _COPY_ROWS_BLOCK))](
        src,
        dst,
        src.stride(0),
        dst.stride(0),
        COLS=cols,
        BLOCK=_COPY_ROWS_BLOCK,
        num_warps=4,
    )
