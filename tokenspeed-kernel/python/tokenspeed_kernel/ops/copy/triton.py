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

"""Row copies into strided destinations, scattered slots and gathered rows,
row fills behind per-slot flags, and clamped copies."""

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


_SCATTER_ROWS_BLOCK = 1024


@triton.jit
def _scatter_rows_kernel(
    src,
    dst,
    index,
    flags,
    src_stride,
    dst_stride,
    COLS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_FLAGS: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(index + row).to(tl.int64)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = columns < COLS
    values = tl.load(src + row.to(tl.int64) * src_stride + columns, mask=mask)
    tl.store(
        dst + slot * dst_stride + columns,
        values.to(dst.dtype.element_ty),
        mask=mask,
    )
    if HAS_FLAGS:
        if tl.program_id(1) == 0:
            tl.store(flags + slot, tl.full([], 1, tl.int1))


def scatter_rows(
    dst: torch.Tensor,
    index: torch.Tensor,
    src: torch.Tensor,
    flags: torch.Tensor | None = None,
) -> None:
    """``dst[index] = src.to(dst.dtype)``, then ``flags.index_fill_(0, index,
    True)``.

    On AMD both take one launch; other shapes and platforms take the two
    indexing ops. Rows of a repeated index land in one unspecified order, as
    with ``index_put_``.

    Args:
        dst: ``[slots, cols]`` destination with a unit column stride.
        index: ``[rows]`` int32/int64 slots of ``dst``, each in range.
        src: ``[rows, cols]`` rows with a unit column stride.
        flags: Optional ``[slots]`` bool flags set at ``index``.
    """
    rows = int(index.shape[0]) if index.ndim == 1 else -1
    if (
        not current_platform().is_amd
        or not dst.is_cuda
        or dst.ndim != 2
        or src.ndim != 2
        or tuple(src.shape) != (rows, dst.shape[1])
        or index.dtype not in (torch.int32, torch.int64)
        or not index.is_contiguous()
        or dst.stride(1) != 1
        or src.stride(1) != 1
        or src.device != dst.device
        or index.device != dst.device
        or (
            flags is not None
            and (
                flags.dtype != torch.bool
                or flags.shape != (dst.shape[0],)
                or not flags.is_contiguous()
                or flags.device != dst.device
            )
        )
    ):
        dst[index] = src.to(dst.dtype)
        if flags is not None:
            flags.index_fill_(0, index, True)
        return
    cols = int(dst.shape[1])
    if rows == 0:
        return
    block = min(_SCATTER_ROWS_BLOCK, triton.next_power_of_2(max(cols, 1)))
    _scatter_rows_kernel[(rows, max(1, triton.cdiv(cols, block)))](
        src,
        dst,
        index,
        dst if flags is None else flags,
        src.stride(0),
        dst.stride(0),
        COLS=cols,
        BLOCK=block,
        HAS_FLAGS=flags is not None,
        num_warps=1 if block <= 64 else 4,
    )


@triton.jit
def _gather_rows_kernel(
    src,
    dst,
    index,
    src_stride,
    dst_stride,
    low,
    high,
    COLS: tl.constexpr,
    BLOCK: tl.constexpr,
    CLAMP: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(index + row).to(tl.int64)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = columns < COLS
    values = tl.load(src + slot * src_stride + columns, mask=mask)
    if CLAMP:
        values = tl.minimum(tl.maximum(values, low), high)
    tl.store(dst + row.to(tl.int64) * dst_stride + columns, values, mask=mask)


def gather_rows(
    dst: torch.Tensor,
    src: torch.Tensor,
    index: torch.Tensor,
    *,
    clamp: tuple[int, int] | None = None,
) -> None:
    """``torch.index_select(src, 0, index, out=dst)``, then
    ``dst.clamp_(*clamp)``.

    On AMD both take one launch; other shapes and platforms take the two
    ops.

    Args:
        dst: ``[rows, cols]`` integer destination with a unit column stride.
        src: ``[slots, cols]`` rows of ``dst``'s dtype, unit column stride.
        index: ``[rows]`` int32/int64 slots of ``src``, each in range.
        clamp: Optional ``(low, high)`` bounds, ``low <= high``.
    """
    rows = int(index.shape[0]) if index.ndim == 1 else -1
    if (
        not current_platform().is_amd
        or not dst.is_cuda
        or dst.ndim != 2
        or src.ndim != 2
        or tuple(dst.shape) != (rows, src.shape[1])
        or dst.dtype != src.dtype
        or dst.dtype not in (torch.int32, torch.int64)
        or index.dtype not in (torch.int32, torch.int64)
        or not index.is_contiguous()
        or dst.stride(1) != 1
        or src.stride(1) != 1
        or src.device != dst.device
        or index.device != dst.device
        or (clamp is not None and clamp[0] > clamp[1])
    ):
        torch.index_select(src, 0, index, out=dst)
        if clamp is not None:
            dst.clamp_(*clamp)
        return
    cols = int(dst.shape[1])
    if rows == 0:
        return
    block = min(_SCATTER_ROWS_BLOCK, triton.next_power_of_2(max(cols, 1)))
    low, high = (0, 0) if clamp is None else clamp
    _gather_rows_kernel[(rows, max(1, triton.cdiv(cols, block)))](
        src,
        dst,
        index,
        src.stride(0),
        dst.stride(0),
        low,
        high,
        COLS=cols,
        BLOCK=block,
        CLAMP=clamp is not None,
        num_warps=1 if block <= 64 else 4,
    )


@triton.jit
def _fill_flagged_rows_kernel(
    table,
    flags,
    index,
    groups,
    group_stride,
    row_stride,
    value,
    COLS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if tl.load(flags + tl.load(index + row).to(tl.int64)):
        columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = columns < COLS
        base = table + row.to(tl.int64) * row_stride + columns
        for group in range(groups):
            tl.store(base + group * group_stride, value, mask=mask)


def fill_flagged_rows(
    table: torch.Tensor, flags: torch.Tensor, index: torch.Tensor, value: int
) -> None:
    """``table.masked_fill_(flags.index_select(0, index)[:, None], value)``.

    On AMD the flag gather and the fill take one launch; other shapes and
    platforms take the two ops.

    Args:
        table: Integer ``[rows, cols]`` table, or ``[groups, rows, cols]``
            tables filled alike, with a unit column stride.
        flags: ``[slots]`` bool flags; row ``r`` is filled when
            ``flags[index[r]]`` is set.
        index: ``[rows]`` int32/int64 slots of ``flags``, each in range.
        value: The fill value.
    """
    stacked = table if table.ndim == 3 else table.unsqueeze(0)
    if (
        not current_platform().is_amd
        or not table.is_cuda
        or table.ndim not in (2, 3)
        or table.dtype not in (torch.int32, torch.int64)
        or flags.dtype != torch.bool
        or flags.ndim != 1
        or not flags.is_contiguous()
        or index.dtype not in (torch.int32, torch.int64)
        or index.ndim != 1
        or not index.is_contiguous()
        or index.shape[0] != stacked.shape[1]
        or stacked.stride(2) != 1
        or flags.device != table.device
        or index.device != table.device
    ):
        table.masked_fill_(flags.index_select(0, index)[:, None], value)
        return
    groups, rows, cols = stacked.shape
    if rows == 0 or cols == 0 or groups == 0:
        return
    block = min(_SCATTER_ROWS_BLOCK, triton.next_power_of_2(cols))
    _fill_flagged_rows_kernel[(rows, triton.cdiv(cols, block))](
        stacked,
        flags,
        index,
        groups,
        stacked.stride(0),
        stacked.stride(1),
        value,
        COLS=cols,
        BLOCK=block,
        num_warps=1 if block <= 64 else 4,
    )


_CLAMPED_COPY_BLOCK = 1024


@triton.jit
def _clamped_copy_kernel(src, dst, n, start, stop, low, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    values = tl.load(src + offsets, mask=mask)
    inside = (offsets >= start) & (offsets < stop)
    values = tl.where(inside, tl.maximum(values, low), values)
    tl.store(dst + offsets, values, mask=mask)


def clamped_copy(src: torch.Tensor, rows: slice, low: int) -> torch.Tensor:
    """``src.clone()`` with ``out[rows].clamp_(min=low)``.

    On AMD the copy and the clamp take one launch; other tensors and
    platforms take the two ops.

    Args:
        src: Contiguous 1-D integer tensor.
        rows: The slice of ``src`` to clamp, with a unit step.
        low: The lower bound.
    """
    n = int(src.shape[0]) if src.ndim == 1 else 0
    start, stop, step = rows.indices(n)
    if (
        not current_platform().is_amd
        or not src.is_cuda
        or src.ndim != 1
        or not src.is_contiguous()
        or src.dtype not in (torch.int32, torch.int64)
        or step != 1
    ):
        out = src.clone()
        out[rows].clamp_(min=low)
        return out
    out = torch.empty_like(src)
    if n == 0:
        return out
    _clamped_copy_kernel[(triton.cdiv(n, _CLAMPED_COPY_BLOCK),)](
        src,
        out,
        n,
        start,
        stop,
        low,
        BLOCK=_CLAMPED_COPY_BLOCK,
        num_warps=4,
    )
    return out
