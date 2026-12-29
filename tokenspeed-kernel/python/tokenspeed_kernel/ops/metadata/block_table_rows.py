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

"""Rebuild block-table rows on the device from the span each row uploads.

A sliding-window group's row is mostly null holes (0) before the window and
-1 padding after the row's pages. The host uploads only the span between
them and this op writes the full rows back, so the device tables are the
same as uploading every entry.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import current_platform

__all__ = [
    "BLOCK_TABLE_ROW_FIELDS",
    "expand_block_table_rows",
    "uses_compact_block_table_upload",
]

#: Columns of one ``rows`` entry: where the row starts in ``out``, its width,
#: its span ``[start, end)`` and where the span's entries start in ``values``.
BLOCK_TABLE_ROW_FIELDS = 5
_BLOCK = 1024


def uses_compact_block_table_upload(
    device: torch.device,
    *,
    host_tables: bool,
    absolute_entries: int,
    window_shapes: Iterable[tuple[int, int]],
) -> bool:
    """Choose the upload representation from the device and the host table geometry.

    Each window shape is (requests, stored page columns). Both representations
    produce the same absolute device tables, including null holes and padding.
    """
    if device.type != "npu":
        # The bridge bounds each window by its absolute width. Equal totals
        # mean every row is already complete and needs no expansion.
        return sum(rows * width for rows, width in window_shapes) < absolute_entries
    if host_tables or not current_platform().is_ascend_950:
        return False
    compact_entries = sum(
        rows * (width + BLOCK_TABLE_ROW_FIELDS) for rows, width in window_shapes
    )
    # On 950, expansion amortizes its launch at roughly 2 MiB of avoided H2D.
    return absolute_entries - compact_entries >= (2 * 1024 * 1024 // 4)


@triton.jit(do_not_specialize_on_alignment=["Values"])
def _expand_block_table_rows_kernel(Rows, Values, Out, BLOCK: tl.constexpr):
    row = Rows + tl.program_id(0).to(tl.int64) * 5
    # The fields are int32 (the public op bounds them); offsets go int64.
    out = Out + tl.load(row).to(tl.int64)
    width = tl.load(row + 1)
    start = tl.load(row + 2)
    end = tl.load(row + 3)
    values = Values + tl.load(row + 4).to(tl.int64)
    # A row's programs stride over its tiles, so the grid follows the widest
    # rows' share of the table rather than the widest row.
    for tile in range(tl.program_id(1), tl.cdiv(width, BLOCK), tl.num_programs(1)):
        col = tile * BLOCK + tl.arange(0, BLOCK)
        # Keep fully masked prefix tiles at a valid base address.
        index = tl.maximum(col - start, 0)
        value = tl.load(values + index, (col >= start) & (col < end), other=0)
        tl.store(out + col, tl.where(col < end, value, -1), col < width)


@triton.jit(
    do_not_specialize=["value_stride"],
    do_not_specialize_on_alignment=["Values", "Rows", "Out"],
)
def _ascend_expand_block_table_rows(
    Rows, Values, Out, value_stride, BLOCK: tl.constexpr
):
    row = Rows + tl.program_id(0).to(tl.int64) * 5
    dest = Out + tl.load(row).to(tl.int64)
    width = tl.load(row + 1)
    start = tl.load(row + 2)
    end = tl.load(row + 3)
    src = Values + tl.load(row + 4).to(tl.int64) * value_stride
    for tile in range(
        tl.program_id(1), width // BLOCK + (width % BLOCK != 0), tl.num_programs(1)
    ):
        begin = tile * BLOCK
        col = begin + tl.arange(0, BLOCK)
        value = tl.where(col < start, 0, -1)
        # Empty spans and all-padding tiles never read Values. Clamp both ends
        # before loading, including lanes beyond the last allocation boundary.
        if (start < end) & (begin < end) & (begin > start - BLOCK):
            index = tl.minimum(tl.maximum(col - start, 0), end - start - 1)
            value = tl.where(
                (col >= start) & (col < end),
                tl.load(src + index.to(tl.int64) * value_stride),
                value,
            )
        tl.store(dest + col, value, col < width)


def _expand_block_table_rows_torch(
    rows: torch.Tensor, values: torch.Tensor, out: torch.Tensor
) -> None:
    """The kernel in tensor ops, for devices without it."""
    offset, width, start, end, source = rows.to(torch.int64).unbind(1)
    row = torch.repeat_interleave(
        torch.arange(rows.shape[0], device=out.device),
        width,
        output_size=out.numel(),
    )
    col = torch.arange(out.numel(), device=out.device) - offset[row]
    start, end = start[row], end[row]
    window = (col >= start) & (col < end)
    index = torch.where(window, source[row] + col - start, 0)
    value = values[index] if values.numel() else torch.zeros_like(out)
    out.copy_(torch.where(window, value, torch.where(col < start, 0, -1)))


def expand_block_table_rows(
    rows: torch.Tensor, values: torch.Tensor, out: torch.Tensor
) -> None:
    """Write block-table rows from their spans.

    Entry ``(offset, width, start, end, source)`` of ``rows`` fills
    ``out[offset : offset + width]``: null holes (0) before column ``start``,
    ``values[source : source + end - start]`` in ``[start, end)``, and
    padding (-1) from ``end`` on.

    Args:
        rows: ``[R, BLOCK_TABLE_ROW_FIELDS]`` contiguous int32 row entries,
            with ``0 <= start <= end <= width``. The rows tile ``out`` in
            order: each ``offset`` is the sum of the widths before it.
        values: 1-D int32 span entries on ``rows.device``.
        out: Contiguous 1-D int32 destination on ``rows.device``.

    Returns:
        None; ``out`` is written in place, every entry exactly once.
    """
    if (
        rows.dtype != torch.int32
        or rows.ndim != 2
        or rows.shape[1] != BLOCK_TABLE_ROW_FIELDS
        or not rows.is_contiguous()
    ):
        raise ValueError(f"rows must be contiguous int32 [R, {BLOCK_TABLE_ROW_FIELDS}]")
    if values.dtype != torch.int32 or values.ndim != 1:
        raise ValueError("values must be 1-D int32")
    if out.dtype != torch.int32 or out.ndim != 1 or not out.is_contiguous():
        raise ValueError("out must be contiguous 1-D int32")
    if rows.device != out.device or values.device != out.device:
        raise ValueError("rows, values and out must share a device")
    # The int32 row fields address out and values.
    if max(out.numel(), values.numel()) >= 1 << 31:
        raise ValueError("block tables beyond 2**31 entries need int64 row fields")
    if not rows.shape[0] or not out.numel():
        return
    if out.device.type == "npu" and current_platform().is_ascend_950:
        block = 4096
        tiles = triton.cdiv(out.numel(), block)
        groups = min(64, triton.cdiv(tiles, rows.shape[0]))
        _ascend_expand_block_table_rows[(rows.shape[0], groups)](
            rows, values if values.numel() else rows, out, values.stride(0), BLOCK=block
        )
        return
    if out.device.type != "cuda":
        _expand_block_table_rows_torch(rows, values, out)
        return
    tiles = triton.cdiv(out.numel(), _BLOCK)
    _expand_block_table_rows_kernel[
        (rows.shape[0], max(1, min(64, triton.cdiv(tiles, rows.shape[0]))))
    ](
        rows,
        # An empty span list still needs a valid pointer; no load reads it.
        values if values.numel() else rows,
        out,
        BLOCK=_BLOCK,
    )
