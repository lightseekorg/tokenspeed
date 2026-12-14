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

"""Resolve group page slots and copy live page-table rows."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import current_platform


@triton.jit
def resolve_group_slot(
    Table,
    position,
    request,
    table_rows,
    table_cols,
    row_stride,
    col_stride,
    ROWS: tl.constexpr,
    STRIDE: tl.constexpr,
    first_page,
    page_count,
):
    """The shared raw-position -> group-slot mapping, with explicit bounds."""
    logical = position // STRIDE
    column = logical // ROWS
    valid = (
        (position >= 0)
        & (request >= 0)
        & (request < table_rows)
        & (column >= 0)
        & (column < table_cols)
    )
    page = tl.load(
        Table + request * row_stride + column * col_stride, valid, other=-1
    ).to(tl.int64)
    valid &= (page >= first_page) & (page < page_count)
    return tl.where(valid, page * ROWS + logical % ROWS, -1)


# Table geometry follows the batch and pool bounds change on rebind; neither
# needs a new specialization when it hits 1 or a multiple of 16.
@triton.jit(
    do_not_specialize=[
        "N",
        "W",
        "PS0",
        "PS1",
        "RS0",
        "RS1",
        "TR",
        "TC",
        "TS0",
        "TS1",
        "page_count",
    ],
    do_not_specialize_on_alignment=["Table"],
)
def _group_slots_kernel(
    P,
    R,
    Table,
    Out,
    N,
    W,
    PS0,
    PS1,
    RS0,
    RS1,
    TR,
    TC,
    TS0,
    TS1,
    ROWS: tl.constexpr,
    STRIDE: tl.constexpr,
    first_page,
    page_count,
    VECTOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if VECTOR:
        po, ro = i * PS0, i * RS0
    else:
        row, col = i // W, i % W
        po, ro = row * PS0 + col * PS1, row * RS0 + col * RS1
    pos = tl.load(P + po, i < N, other=-1).to(tl.int64)
    req = tl.load(R + ro, i < N, other=-1).to(tl.int64)
    slot = resolve_group_slot(
        Table, pos, req, TR, TC, TS0, TS1, ROWS, STRIDE, first_page, page_count
    )
    tl.store(Out + i, slot, i < N)


def bounded_group_slots(
    positions: torch.Tensor,
    requests: torch.Tensor,
    table: torch.Tensor,
    rows_per_page: int,
    entry_stride: int,
    first_page: int,
    page_count: int,
) -> torch.Tensor:
    """Map equal-shaped 1-D/2-D positions and requests into int64 group slots.

    Supports strided inputs, including broadcast request rows. Table entries
    outside [first_page, page_count), invalid coordinates, and negative positions
    resolve to -1. The output has positions.shape; no cache bytes are accessed.
    """
    if positions.shape != requests.shape or positions.ndim not in (1, 2):
        raise ValueError("positions and requests require equal 1-D/2-D shapes")
    if rows_per_page <= 0 or entry_stride <= 0:
        raise ValueError("group row geometry must be positive")
    if not table.numel():
        return torch.full_like(positions, -1, dtype=torch.int64)
    if not positions.is_cuda and not (
        positions.device.type == "npu" and current_platform().is_ascend_950
    ):
        logical = positions.to(torch.int64) // entry_stride
        col = logical // rows_per_page
        page = table[
            requests.clamp(0, table.shape[0] - 1), col.clamp(0, table.shape[1] - 1)
        ].to(torch.int64)
        valid = (
            (positions >= 0)
            & (requests >= 0)
            & (requests < table.shape[0])
            & (col < table.shape[1])
            & (page >= first_page)
            & (page < page_count)
        )
        return (page * rows_per_page + logical % rows_per_page).masked_fill(~valid, -1)
    out = torch.empty(positions.shape, dtype=torch.int64, device=positions.device)
    if positions.numel():
        p = positions[:, None] if positions.ndim == 1 else positions
        r = requests[:, None] if requests.ndim == 1 else requests
        _group_slots_kernel[(triton.cdiv(positions.numel(), 256),)](
            p,
            r,
            table,
            out,
            positions.numel(),
            p.shape[1],
            *p.stride(),
            *r.stride(),
            *table.shape,
            *table.stride(),
            rows_per_page,
            entry_stride,
            first_page,
            page_count,
            VECTOR=positions.ndim == 1,
            BLOCK=256,
        )
    return out


# Columns per load, and about how many programs a copy launches in all.
_COPY_BLOCK = 1024
_COPY_PROGRAMS = 8192


@triton.jit(
    do_not_specialize=[
        "live_rows",
        "source_cols",
        "source_stride",
        "out_cols",
        "out_stride",
    ],
    do_not_specialize_on_alignment=["Source"],
)
def _copy_page_table_kernel(
    Source,
    Out,
    live_rows,
    source_cols,
    source_stride,
    out_cols,
    out_stride,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    source = Source + row.to(tl.int64) * source_stride
    out = Out + row.to(tl.int64) * out_stride
    live = row < live_rows
    # A row's programs stride over its blocks: a capacity-wide table (the
    # max model length) needs no program per block.
    for block in range(tl.program_id(1), tl.cdiv(out_cols, BLOCK), tl.num_programs(1)):
        col = block * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(source + col, live & (col < source_cols), other=0)
        tl.store(out + col, value, col < out_cols)


def copy_page_table(source: torch.Tensor, out: torch.Tensor, live_rows: int) -> None:
    """Copy live rows into a persistent table, clearing padding and unused columns.

    source/out are int32 matrices with unit column stride. out may have a larger
    capacity; its entire extent is overwritten so stale cache pages cannot leak
    into a subsequent batch. The source is never changed and may not alias out.
    """
    if source.dtype != torch.int32 or out.dtype != torch.int32:
        raise ValueError("page tables must be int32")
    if source.stride(1) != 1 or out.stride(1) != 1:
        raise ValueError("page table columns must be contiguous")
    if (
        not 0 <= live_rows <= min(source.shape[0], out.shape[0])
        or source.shape[1] > out.shape[1]
    ):
        raise ValueError("page table copy exceeds capacity")
    ascend = out.device.type == "npu" and current_platform().is_ascend_950
    if source.device != out.device or not (out.is_cuda or ascend):
        out.zero_()
        out[:live_rows, : source.shape[1]].copy_(source[:live_rows])
        return
    if out.numel():
        # Large Ascend tables need long vector transfers to saturate HBM.
        block = 8192 if ascend else _COPY_BLOCK
        blocks = triton.cdiv(out.shape[1], block)
        programs = min(blocks, max(1, triton.cdiv(_COPY_PROGRAMS, out.shape[0])))
        _copy_page_table_kernel[(out.shape[0], programs)](
            source if source.numel() else out,
            out,
            live_rows,
            source.shape[1],
            source.stride(0),
            out.shape[1],
            out.stride(0),
            BLOCK=block,
        )
