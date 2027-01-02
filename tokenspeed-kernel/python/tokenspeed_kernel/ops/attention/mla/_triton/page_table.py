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
_WINDOWED_BLOCK = 128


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


@triton.jit
def _copy_page_table_part(
    source,
    out,
    row,
    live,
    source_cols,
    source_stride,
    out_rows,
    out_cols,
    out_stride,
    BLOCK: tl.constexpr,
):
    """:func:`_copy_page_table_kernel`'s program on one table of a batch."""
    if row < out_rows:
        source = source + row.to(tl.int64) * source_stride
        out = out + row.to(tl.int64) * out_stride
        for block in range(
            tl.program_id(1), tl.cdiv(out_cols, BLOCK), tl.num_programs(1)
        ):
            col = block * BLOCK + tl.arange(0, BLOCK)
            value = tl.load(source + col, live & (col < source_cols), other=0)
            tl.store(out + col, value, col < out_cols)


@triton.jit(
    do_not_specialize=[
        "live_rows",
        "sc0", "ss0", "or0", "oc0", "os0",
        "sc1", "ss1", "or1", "oc1", "os1",
        "sc2", "ss2", "or2", "oc2", "os2",
        "sc3", "ss3", "or3", "oc3", "os3",
    ],  # fmt: skip
    do_not_specialize_on_alignment=["S0", "S1", "S2", "S3"],
)
def _copy_page_tables_kernel(S0, O0, sc0, ss0, or0, oc0, os0, S1, O1, sc1, ss1, or1, oc1, os1, S2, O2, sc2, ss2, or2, oc2, os2, S3, O3, sc3, ss3, or3, oc3, os3, live_rows, BLOCK: tl.constexpr,):  # fmt: skip
    row = tl.program_id(0)
    live = row < live_rows
    table = tl.program_id(2)
    if table == 0:
        _copy_page_table_part(S0, O0, row, live, sc0, ss0, or0, oc0, os0, BLOCK)
    elif table == 1:
        _copy_page_table_part(S1, O1, row, live, sc1, ss1, or1, oc1, os1, BLOCK)
    elif table == 2:
        _copy_page_table_part(S2, O2, row, live, sc2, ss2, or2, oc2, os2, BLOCK)
    else:
        _copy_page_table_part(S3, O3, row, live, sc3, ss3, or3, oc3, os3, BLOCK)


def copy_page_tables(
    pairs: list[tuple[torch.Tensor, torch.Tensor]], live_rows: int
) -> None:
    """:func:`copy_page_table` of up to four (source, out) pairs, the same
    live rows, in one launch on a GPU (one copy each elsewhere)."""
    if not 0 < len(pairs) <= 4:
        raise ValueError("copy_page_tables takes one to four tables")
    out0 = pairs[0][1]
    ascend = out0.device.type == "npu" and current_platform().is_ascend_950
    for source, out in pairs:
        if source.dtype != torch.int32 or out.dtype != torch.int32:
            raise ValueError("page tables must be int32")
        if source.stride(1) != 1 or out.stride(1) != 1:
            raise ValueError("page table columns must be contiguous")
        if (
            not 0 <= live_rows <= min(source.shape[0], out.shape[0])
            or source.shape[1] > out.shape[1]
        ):
            raise ValueError("page table copy exceeds capacity")
    if ascend or not all(
        out.is_cuda and source.device == out.device for source, out in pairs
    ):
        for source, out in pairs:
            copy_page_table(source, out, live_rows)
        return
    pairs = [(s, o) for s, o in pairs if o.numel()]
    if not pairs:
        return
    rows = max(out.shape[0] for _, out in pairs)
    blocks = max(triton.cdiv(out.shape[1], _COPY_BLOCK) for _, out in pairs)
    programs = min(blocks, max(1, triton.cdiv(_COPY_PROGRAMS, rows)))
    args = []
    for i in range(4):
        source, out = pairs[min(i, len(pairs) - 1)]
        args += [
            source if source.numel() else out,
            out,
            source.shape[1],
            source.stride(0),
            out.shape[0],
            out.shape[1],
            out.stride(0),
        ]
    _copy_page_tables_kernel[(rows, programs, len(pairs))](
        *args, live_rows, BLOCK=_COPY_BLOCK
    )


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


@triton.jit(
    do_not_specialize=[
        "num_runs",
        "slot_stride",
        "slot_cols",
    ],
    do_not_specialize_on_alignment=[
        "slot_table_ptr",
        "run_slots_ptr",
        "run_starts_ptr",
        "run_counts_ptr",
        "run_offsets_ptr",
        "values_ptr",
    ],
)
def _scatter_slot_block_table_runs_kernel(
    slot_table_ptr,
    run_slots_ptr,
    run_starts_ptr,
    run_counts_ptr,
    run_offsets_ptr,
    values_ptr,
    num_runs,
    slot_stride,
    slot_cols,
    block_size: tl.constexpr,
):
    run = tl.program_id(0)
    if run >= num_runs:
        return
    slot = tl.load(run_slots_ptr + run).to(tl.int64)
    start = tl.load(run_starts_ptr + run).to(tl.int64)
    count = tl.load(run_counts_ptr + run)
    off = tl.load(run_offsets_ptr + run).to(tl.int64)
    dst_base = slot_table_ptr + slot * slot_stride + start
    src_base = values_ptr + off
    for i in range(0, count, block_size):
        col = i + tl.arange(0, block_size)
        mask = (col < count) & ((start + col.to(tl.int64)) < slot_cols)
        val = tl.load(src_base + col.to(tl.int64), mask, other=-1)
        tl.store(dst_base + col.to(tl.int64), val, mask)


def scatter_slot_block_table_runs(
    slot_table: torch.Tensor,
    run_slots: torch.Tensor,
    run_starts: torch.Tensor,
    run_counts: torch.Tensor,
    run_offsets: torch.Tensor,
    values: torch.Tensor,
) -> None:
    """Apply contiguous per-slot page-table delta runs into ``slot_table``.

    Args:
        slot_table: ``[num_slots, slot_cols]`` int32 persistent slot table with
            unit column stride.
        run_slots: ``[num_runs]`` int32 destination slot index per run.
        run_starts: ``[num_runs]`` int32 starting column per run.
        run_counts: ``[num_runs]`` int32 number of entries per run.
        run_offsets: ``[num_runs]`` int32 starting offset into ``values``.
        values: Packed 1-D int32 page IDs referenced by each run.
    """
    if (
        slot_table.dtype != torch.int32
        or run_slots.dtype != torch.int32
        or run_starts.dtype != torch.int32
        or run_counts.dtype != torch.int32
        or run_offsets.dtype != torch.int32
        or values.dtype != torch.int32
    ):
        raise ValueError("slot block table scatter inputs must be int32")
    if slot_table.ndim != 2 or slot_table.stride(1) != 1:
        raise ValueError("slot_table must be 2-D with contiguous columns")
    num_runs = int(run_slots.shape[0])
    if (
        run_slots.ndim != 1
        or run_starts.shape != (num_runs,)
        or run_counts.shape != (num_runs,)
        or run_offsets.shape != (num_runs,)
        or values.ndim != 1
    ):
        raise ValueError("slot block table scatter metadata shapes disagree")
    if not (
        run_slots.is_contiguous()
        and run_starts.is_contiguous()
        and run_counts.is_contiguous()
        and run_offsets.is_contiguous()
        and values.is_contiguous()
    ):
        raise ValueError("slot block table scatter vectors must be contiguous")
    if num_runs == 0:
        return
    if not slot_table.is_cuda:
        slot_cols = slot_table.shape[1]
        for idx in range(num_runs):
            slot = int(run_slots[idx].item())
            start = int(run_starts[idx].item())
            count = int(run_counts[idx].item())
            off = int(run_offsets[idx].item())
            end = min(start + count, slot_cols)
            if end > start:
                slot_table[slot, start:end].copy_(values[off : off + (end - start)])
        return
    _scatter_slot_block_table_runs_kernel[(num_runs,)](
        slot_table,
        run_slots,
        run_starts,
        run_counts,
        run_offsets,
        values,
        num_runs,
        slot_table.stride(0),
        slot_table.shape[1],
        block_size=256,
        num_warps=4,
    )


@triton.jit(
    do_not_specialize=[
        "num_runs_0",
        "num_runs_1",
        "slot_stride_0",
        "slot_cols_0",
        "slot_stride_1",
        "slot_cols_1",
    ],
    do_not_specialize_on_alignment=[
        "slot_table_0_ptr",
        "run_slots_0_ptr",
        "run_starts_0_ptr",
        "run_counts_0_ptr",
        "run_offsets_0_ptr",
        "values_0_ptr",
        "slot_table_1_ptr",
        "run_slots_1_ptr",
        "run_starts_1_ptr",
        "run_counts_1_ptr",
        "run_offsets_1_ptr",
        "values_1_ptr",
    ],
)
def _scatter_slot_block_table_runs_pair_kernel(
    slot_table_0_ptr,
    run_slots_0_ptr,
    run_starts_0_ptr,
    run_counts_0_ptr,
    run_offsets_0_ptr,
    values_0_ptr,
    num_runs_0,
    slot_stride_0,
    slot_cols_0,
    slot_table_1_ptr,
    run_slots_1_ptr,
    run_starts_1_ptr,
    run_counts_1_ptr,
    run_offsets_1_ptr,
    values_1_ptr,
    num_runs_1,
    slot_stride_1,
    slot_cols_1,
    block_size: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < num_runs_0:
        run = pid.to(tl.int64)
        slot = tl.load(run_slots_0_ptr + run).to(tl.int64)
        start = tl.load(run_starts_0_ptr + run).to(tl.int64)
        count = tl.load(run_counts_0_ptr + run)
        off = tl.load(run_offsets_0_ptr + run).to(tl.int64)
        dst_base = slot_table_0_ptr + slot * slot_stride_0.to(tl.int64) + start
        src_base = values_0_ptr + off
        for i in range(0, count, block_size):
            col = i + tl.arange(0, block_size)
            mask = (col < count) & ((start + col.to(tl.int64)) < slot_cols_0)
            val = tl.load(src_base + col.to(tl.int64), mask, other=-1)
            tl.store(dst_base + col.to(tl.int64), val, mask)
    else:
        run = (pid - num_runs_0).to(tl.int64)
        if run >= num_runs_1:
            return
        slot = tl.load(run_slots_1_ptr + run).to(tl.int64)
        start = tl.load(run_starts_1_ptr + run).to(tl.int64)
        count = tl.load(run_counts_1_ptr + run)
        off = tl.load(run_offsets_1_ptr + run).to(tl.int64)
        dst_base = slot_table_1_ptr + slot * slot_stride_1.to(tl.int64) + start
        src_base = values_1_ptr + off
        for i in range(0, count, block_size):
            col = i + tl.arange(0, block_size)
            mask = (col < count) & ((start + col.to(tl.int64)) < slot_cols_1)
            val = tl.load(src_base + col.to(tl.int64), mask, other=-1)
            tl.store(dst_base + col.to(tl.int64), val, mask)


def _check_slot_scatter_inputs(
    slot_table: torch.Tensor,
    run_slots: torch.Tensor,
    run_starts: torch.Tensor,
    run_counts: torch.Tensor,
    run_offsets: torch.Tensor,
    values: torch.Tensor,
) -> int:
    """Validate slot-table scatter inputs and return the run count.

    Args:
        slot_table: ``[num_slots, slot_cols]`` int32 persistent slot table.
        run_slots: ``[num_runs]`` int32 destination slot index per run.
        run_starts: ``[num_runs]`` int32 starting column per run.
        run_counts: ``[num_runs]`` int32 number of entries per run.
        run_offsets: ``[num_runs]`` int32 starting offset into ``values``.
        values: Packed 1-D int32 page IDs referenced by the runs.

    Returns:
        Number of delta runs in ``run_slots``.
    """
    if (
        slot_table.dtype != torch.int32
        or run_slots.dtype != torch.int32
        or run_starts.dtype != torch.int32
        or run_counts.dtype != torch.int32
        or run_offsets.dtype != torch.int32
        or values.dtype != torch.int32
    ):
        raise ValueError("slot block table scatter inputs must be int32")
    if slot_table.ndim != 2 or slot_table.stride(1) != 1:
        raise ValueError("slot_table must be 2-D with contiguous columns")
    num_runs = int(run_slots.shape[0])
    if (
        run_slots.ndim != 1
        or run_starts.shape != (num_runs,)
        or run_counts.shape != (num_runs,)
        or run_offsets.shape != (num_runs,)
        or values.ndim != 1
    ):
        raise ValueError("slot block table scatter metadata shapes disagree")
    if not (
        run_slots.is_contiguous()
        and run_starts.is_contiguous()
        and run_counts.is_contiguous()
        and run_offsets.is_contiguous()
        and values.is_contiguous()
    ):
        raise ValueError("slot block table scatter vectors must be contiguous")
    return num_runs


def scatter_slot_block_table_runs_pair(
    slot_table_0: torch.Tensor,
    run_slots_0: torch.Tensor,
    run_starts_0: torch.Tensor,
    run_counts_0: torch.Tensor,
    run_offsets_0: torch.Tensor,
    values_0: torch.Tensor,
    slot_table_1: torch.Tensor,
    run_slots_1: torch.Tensor,
    run_starts_1: torch.Tensor,
    run_counts_1: torch.Tensor,
    run_offsets_1: torch.Tensor,
    values_1: torch.Tensor,
) -> None:
    """Apply per-slot page-table delta runs into two slot tables in one launch.

    Args:
        slot_table_0: First ``[num_slots, slot_cols]`` int32 slot table.
        run_slots_0: ``[num_runs_0]`` int32 destination slot index per run.
        run_starts_0: ``[num_runs_0]`` int32 starting column per run.
        run_counts_0: ``[num_runs_0]`` int32 number of entries per run.
        run_offsets_0: ``[num_runs_0]`` int32 starting offset into ``values_0``.
        values_0: Packed 1-D int32 page IDs referenced by table 0 runs.
        slot_table_1: Second ``[num_slots, slot_cols]`` int32 slot table.
        run_slots_1: ``[num_runs_1]`` int32 destination slot index per run.
        run_starts_1: ``[num_runs_1]`` int32 starting column per run.
        run_counts_1: ``[num_runs_1]`` int32 number of entries per run.
        run_offsets_1: ``[num_runs_1]`` int32 starting offset into ``values_1``.
        values_1: Packed 1-D int32 page IDs referenced by table 1 runs.
    """
    num_runs_0 = _check_slot_scatter_inputs(
        slot_table_0,
        run_slots_0,
        run_starts_0,
        run_counts_0,
        run_offsets_0,
        values_0,
    )
    num_runs_1 = _check_slot_scatter_inputs(
        slot_table_1,
        run_slots_1,
        run_starts_1,
        run_counts_1,
        run_offsets_1,
        values_1,
    )
    if num_runs_0 == 0 and num_runs_1 == 0:
        return
    if num_runs_1 == 0:
        scatter_slot_block_table_runs(
            slot_table_0,
            run_slots_0,
            run_starts_0,
            run_counts_0,
            run_offsets_0,
            values_0,
        )
        return
    if num_runs_0 == 0:
        scatter_slot_block_table_runs(
            slot_table_1,
            run_slots_1,
            run_starts_1,
            run_counts_1,
            run_offsets_1,
            values_1,
        )
        return
    same_cuda = slot_table_0.is_cuda and all(
        t.device == slot_table_0.device
        for t in (
            run_slots_0,
            run_starts_0,
            run_counts_0,
            run_offsets_0,
            values_0,
            slot_table_1,
            run_slots_1,
            run_starts_1,
            run_counts_1,
            run_offsets_1,
            values_1,
        )
    )
    if not same_cuda:
        scatter_slot_block_table_runs(
            slot_table_0,
            run_slots_0,
            run_starts_0,
            run_counts_0,
            run_offsets_0,
            values_0,
        )
        scatter_slot_block_table_runs(
            slot_table_1,
            run_slots_1,
            run_starts_1,
            run_counts_1,
            run_offsets_1,
            values_1,
        )
        return
    _scatter_slot_block_table_runs_pair_kernel[(num_runs_0 + num_runs_1,)](
        slot_table_0,
        run_slots_0,
        run_starts_0,
        run_counts_0,
        run_offsets_0,
        values_0,
        num_runs_0,
        slot_table_0.stride(0),
        slot_table_0.shape[1],
        slot_table_1,
        run_slots_1,
        run_starts_1,
        run_counts_1,
        run_offsets_1,
        values_1,
        num_runs_1,
        slot_table_1.stride(0),
        slot_table_1.shape[1],
        block_size=256,
        num_warps=4,
    )


@triton.jit(
    do_not_specialize=[
        "live_rows",
        "source_cols",
        "slot_stride",
        "out_cols",
        "out_stride",
    ],
    do_not_specialize_on_alignment=[
        "slot_table_ptr",
        "row_slots_ptr",
        "row_pages_ptr",
        "out_ptr",
    ],
)
def _gather_slot_page_table_kernel(
    slot_table_ptr,
    row_slots_ptr,
    row_pages_ptr,
    out_ptr,
    live_rows,
    source_cols,
    slot_stride,
    out_cols,
    out_stride,
    block_size: tl.constexpr,
):
    row = tl.program_id(0)
    live = row < live_rows
    slot = tl.load(row_slots_ptr + row, live, other=0).to(tl.int64)
    pages = tl.load(row_pages_ptr + row, live, other=0)
    src = slot_table_ptr + slot * slot_stride
    out = out_ptr + row.to(tl.int64) * out_stride
    for block in range(
        tl.program_id(1), tl.cdiv(out_cols, block_size), tl.num_programs(1)
    ):
        col = block * block_size + tl.arange(0, block_size)
        in_live_pages = live & (col < pages)
        in_src_pad = live & (col >= pages) & (col < source_cols)
        value = tl.load(src + col.to(tl.int64), in_live_pages, other=0)
        value = tl.where(in_src_pad, -1, value)
        tl.store(out + col.to(tl.int64), value, col < out_cols)


def gather_slot_page_table(
    slot_table: torch.Tensor,
    row_slots: torch.Tensor,
    row_pages: torch.Tensor,
    out: torch.Tensor,
    live_rows: int,
    source_cols: int,
) -> None:
    """Gather slot-indexed block-table rows into a batch-indexed table.

    Copies ``slot_table[row_slots[r], :row_pages[r]]`` into ``out[r]`` for
    rows ``0..live_rows-1``, pads ``[row_pages[r], source_cols)`` with ``-1``,
    and zeroes columns ``[source_cols, out_cols)`` and rows
    ``[live_rows, rows)``.

    Args:
        slot_table: ``[num_slots, max_cols]`` int32 slot-indexed table with
            unit column stride.
        row_slots: ``[>= live_rows]`` int32 request slot index per batch row.
        row_pages: ``[>= live_rows]`` int32 valid page count per batch row.
        out: ``[rows, out_cols]`` int32 batch-indexed destination table with
            unit column stride.
        live_rows: Number of active batch rows to populate.
        source_cols: Logical column width of the batch; columns between
            ``row_pages[r]`` and ``source_cols`` receive ``-1``.
    """
    if (
        out.dtype != torch.int32
        or slot_table.dtype != torch.int32
        or row_slots.dtype != torch.int32
        or row_pages.dtype != torch.int32
    ):
        raise ValueError("page tables must be int32")
    if (
        slot_table.ndim != 2
        or out.ndim != 2
        or slot_table.stride(1) != 1
        or out.stride(1) != 1
        or row_slots.ndim != 1
        or row_pages.ndim != 1
        or not row_slots.is_contiguous()
        or not row_pages.is_contiguous()
    ):
        raise ValueError("page table columns and slot vectors must be contiguous")
    if (
        not 0 <= live_rows <= min(row_slots.shape[0], row_pages.shape[0], out.shape[0])
        or source_cols < 0
        or source_cols > min(slot_table.shape[1], out.shape[1])
    ):
        raise ValueError("slot page table gather exceeds capacity")
    if not out.numel():
        return
    if not out.is_cuda:
        out.zero_()
        for row in range(live_rows):
            slot = int(row_slots[row].item())
            pages = min(max(int(row_pages[row].item()), 0), source_cols)
            if pages > 0:
                out[row, :pages].copy_(slot_table[slot, :pages])
            if pages < source_cols:
                out[row, pages:source_cols].fill_(-1)
        return
    block = _COPY_BLOCK
    blocks = triton.cdiv(out.shape[1], block)
    programs = min(blocks, max(1, triton.cdiv(_COPY_PROGRAMS, out.shape[0])))
    _gather_slot_page_table_kernel[(out.shape[0], programs)](
        slot_table,
        row_slots,
        row_pages,
        out,
        live_rows,
        source_cols,
        slot_table.stride(0),
        out.shape[1],
        out.stride(0),
        block_size=block,
    )


@triton.jit
def _update_windowed_part(
    Windows,
    FirstCols,
    Out,
    PrevSpans,
    row,
    live_rows,
    window_width,
    window_stride,
    first_cols_stride,
    out_cols,
    out_stride,
    prev_spans_stride,
    block_size: tl.constexpr,
):
    row_i64 = row.to(tl.int64)
    out = Out + row_i64 * out_stride
    span_ptr = PrevSpans + row_i64 * prev_spans_stride
    prev_start = tl.load(span_ptr)
    prev_end = tl.load(span_ptr + 1)

    live = row < live_rows
    has_new = live & (window_width > 0)
    raw_start = tl.load(FirstCols + row_i64 * first_cols_stride, has_new, other=0)
    clamped_start = tl.minimum(tl.maximum(raw_start, 0), out_cols)
    clamped_end = tl.minimum(
        clamped_start.to(tl.int64) + window_width, out_cols.to(tl.int64)
    ).to(tl.int32)
    has_new &= clamped_end > clamped_start
    new_start = tl.where(has_new, clamped_start, 0)
    new_end = tl.where(has_new, clamped_end, 0)

    prev_lo = tl.maximum(prev_start, 0)
    prev_hi = tl.minimum(prev_end, out_cols)
    prev_len = prev_hi - prev_lo
    if prev_len > 0:
        prev_lo_i64 = prev_lo.to(tl.int64)
        prev_hi_i64 = prev_hi.to(tl.int64)
        new_start_i64 = new_start.to(tl.int64)
        new_end_i64 = new_end.to(tl.int64)
        for off in range(0, prev_len, block_size):
            col = prev_lo_i64 + off + tl.arange(0, block_size)
            in_prev = col < prev_hi_i64
            in_new = has_new & (col >= new_start_i64) & (col < new_end_i64)
            tl.store(out + col, 0, in_prev & (~in_new))

    if has_new:
        win = Windows + row_i64 * window_stride
        new_start_i64 = new_start.to(tl.int64)
        new_len = new_end - new_start
        for off in range(0, new_len, block_size):
            idx = off + tl.arange(0, block_size)
            in_win = idx < new_len
            val = tl.load(win + idx.to(tl.int64), in_win, other=0)
            tl.store(out + new_start_i64 + idx.to(tl.int64), val, in_win)

    # Every warp in the CTA reads PrevSpans at the top of the kernel; ensure
    # those loads finish before any warp publishes the updated bounds.
    tl.debug_barrier()
    tl.store(span_ptr, new_start)
    tl.store(span_ptr + 1, new_end)


@triton.jit(
    do_not_specialize=[
        "live_rows",
        "window_width",
        "window_stride",
        "first_cols_stride",
        "out_cols",
        "out_stride",
        "prev_spans_stride",
    ],
    do_not_specialize_on_alignment=["Windows", "FirstCols", "Out", "PrevSpans"],
)
def _update_windowed_page_table_kernel(
    Windows,
    FirstCols,
    Out,
    PrevSpans,
    live_rows,
    window_width,
    window_stride,
    first_cols_stride,
    out_cols,
    out_stride,
    prev_spans_stride,
    block_size: tl.constexpr,
):
    _update_windowed_part(
        Windows,
        FirstCols,
        Out,
        PrevSpans,
        tl.program_id(0),
        live_rows,
        window_width,
        window_stride,
        first_cols_stride,
        out_cols,
        out_stride,
        prev_spans_stride,
        block_size,
    )


@triton.jit(
    do_not_specialize=[
        "live_rows",
        "ww0", "ws0", "fs0", "or0", "oc0", "os0", "ps0",
        "ww1", "ws1", "fs1", "or1", "oc1", "os1", "ps1",
    ],  # fmt: skip
    do_not_specialize_on_alignment=["W0", "F0", "O0", "P0", "W1", "F1", "O1", "P1"],
)
def _update_windowed_page_tables_kernel(W0, F0, O0, P0, ww0, ws0, fs0, or0, oc0, os0, ps0, W1, F1, O1, P1, ww1, ws1, fs1, or1, oc1, os1, ps1, live_rows, block_size: tl.constexpr,):  # fmt: skip
    row = tl.program_id(0)
    if tl.program_id(1) == 0:
        if row < or0:
            _update_windowed_part(W0, F0, O0, P0, row, live_rows, ww0, ws0, fs0, oc0, os0, ps0, block_size)  # fmt: skip
    elif row < or1:
        _update_windowed_part(W1, F1, O1, P1, row, live_rows, ww1, ws1, fs1, oc1, os1, ps1, block_size)  # fmt: skip


def _check_windowed_page_table(
    windows: torch.Tensor,
    first_cols: torch.Tensor,
    out: torch.Tensor,
    prev_spans: torch.Tensor,
    live_rows: int,
) -> None:
    if (
        windows.dtype != torch.int32
        or first_cols.dtype != torch.int32
        or out.dtype != torch.int32
        or prev_spans.dtype != torch.int32
    ):
        raise ValueError("windowed page table tensors must be int32")
    if (
        windows.ndim != 2
        or first_cols.ndim != 1
        or out.ndim != 2
        or prev_spans.ndim != 2
    ):
        raise ValueError("windowed page table requires 2-D tables and 1-D starts")
    if windows.stride(1) != 1 or out.stride(1) != 1 or prev_spans.stride(1) != 1:
        raise ValueError("windowed page table columns must be contiguous")
    if prev_spans.shape != (out.shape[0], 2):
        raise ValueError("prev_spans must have shape [out.shape[0], 2]")
    if (
        not 0 <= live_rows <= min(windows.shape[0], first_cols.shape[0], out.shape[0])
        or windows.shape[1] > out.shape[1]
    ):
        raise ValueError("windowed page table update exceeds capacity")


def update_windowed_page_table(
    windows: torch.Tensor,
    first_cols: torch.Tensor,
    out: torch.Tensor,
    prev_spans: torch.Tensor,
    live_rows: int,
) -> None:
    """Update a persistent page table in place from compact per-row windows.

    Clears each row's previously written span ``[prev_start, prev_end)`` outside
    its new span ``[first_cols[r], first_cols[r] + window_width)``, writes the
    new window entries for rows ``0..live_rows-1``, and records each row's new
    dirty span back into ``prev_spans``. Entries outside the tracked spans must
    already be zero.

    Args:
        windows: ``[src_rows, window_width]`` int32 compact page IDs with unit
            column stride.
        first_cols: ``[src_rows]`` int32 starting column index per live row.
        out: ``[rows, out_cols]`` int32 persistent page table with unit column
            stride.
        prev_spans: ``[rows, 2]`` int32 ``(start, end)`` dirty column spans
            maintained across calls, with unit column stride.
        live_rows: Number of active rows to populate; rows ``[live_rows, rows)``
            are cleared to zero.
    """
    _check_windowed_page_table(windows, first_cols, out, prev_spans, live_rows)
    if not out.shape[0]:
        return
    if not out.shape[1]:
        prev_spans.zero_()
        return
    ascend = out.device.type == "npu" and current_platform().is_ascend_950
    same_device = (
        windows.device == out.device
        and first_cols.device == out.device
        and prev_spans.device == out.device
    )
    if not same_device or not (out.is_cuda or ascend):
        window_width = windows.shape[1]
        out_cols = out.shape[1]
        starts_cpu = first_cols[:live_rows].cpu().tolist()
        spans_cpu = prev_spans.cpu().tolist()
        new_spans: list[list[int]] = []
        for row in range(out.shape[0]):
            prev_start, prev_end = spans_cpu[row]
            if row < live_rows and window_width > 0:
                new_start = max(int(starts_cpu[row]), 0)
                new_end = min(new_start + window_width, out_cols)
                if new_end <= new_start:
                    new_start = 0
                    new_end = 0
            else:
                new_start = 0
                new_end = 0
            lo = max(int(prev_start), 0)
            hi = min(int(prev_end), out_cols)
            if hi > lo:
                if new_end <= new_start:
                    out[row, lo:hi] = 0
                else:
                    if lo < new_start:
                        out[row, lo : min(hi, new_start)] = 0
                    if hi > new_end:
                        out[row, max(lo, new_end) : hi] = 0
            if new_end > new_start:
                out[row, new_start:new_end].copy_(windows[row, : new_end - new_start])
            new_spans.append([new_start, new_end])
        prev_spans.copy_(
            torch.tensor(new_spans, dtype=torch.int32, device=prev_spans.device)
        )
        return
    _update_windowed_page_table_kernel[(out.shape[0],)](
        windows if windows.numel() else out,
        first_cols if first_cols.numel() else prev_spans.reshape(-1),
        out,
        prev_spans,
        live_rows,
        windows.shape[1],
        windows.stride(0),
        first_cols.stride(0),
        out.shape[1],
        out.stride(0),
        prev_spans.stride(0),
        block_size=_WINDOWED_BLOCK,
    )


def update_windowed_page_tables(
    updates: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    live_rows: int,
) -> None:
    on_gpu = [
        out.is_cuda
        and out.shape[0] > 0
        and out.shape[1] > 0
        and all(t.device == out.device for t in (windows, first_cols, prev_spans))
        for windows, first_cols, out, prev_spans in updates
    ]
    if len(updates) != 2 or not all(on_gpu):
        for update in updates:
            update_windowed_page_table(*update, live_rows)
        return
    args = []
    for windows, first_cols, out, prev_spans in updates:
        _check_windowed_page_table(windows, first_cols, out, prev_spans, live_rows)
        args += [
            windows if windows.numel() else out,
            first_cols if first_cols.numel() else prev_spans.reshape(-1),
            out,
            prev_spans,
            windows.shape[1],
            windows.stride(0),
            first_cols.stride(0),
            out.shape[0],
            out.shape[1],
            out.stride(0),
            prev_spans.stride(0),
        ]
    rows = max(update[2].shape[0] for update in updates)
    _update_windowed_page_tables_kernel[(rows, 2)](
        *args, live_rows, block_size=_WINDOWED_BLOCK
    )


def _check_slot_page_table_gather(
    slot_table: torch.Tensor,
    row_slots: torch.Tensor,
    row_pages: torch.Tensor,
    out: torch.Tensor,
    live_rows: int,
    source_cols: int,
) -> None:
    """Validate shapes, dtypes, and strides for slot-table gather."""
    if (
        out.dtype != torch.int32
        or slot_table.dtype != torch.int32
        or row_slots.dtype != torch.int32
        or row_pages.dtype != torch.int32
    ):
        raise ValueError("page tables must be int32")
    if (
        slot_table.ndim != 2
        or out.ndim != 2
        or slot_table.stride(1) != 1
        or out.stride(1) != 1
        or row_slots.ndim != 1
        or row_pages.ndim != 1
        or not row_slots.is_contiguous()
        or not row_pages.is_contiguous()
    ):
        raise ValueError("page table columns and slot vectors must be contiguous")
    if (
        not 0 <= live_rows <= min(row_slots.shape[0], row_pages.shape[0], out.shape[0])
        or source_cols < 0
        or source_cols > min(slot_table.shape[1], out.shape[1])
    ):
        raise ValueError("slot page table gather exceeds capacity")


@triton.jit(
    do_not_specialize=[
        "live_rows",
        "w0_width",
        "w0_stride",
        "fc0_stride",
        "wo0_cols",
        "wo0_stride",
        "sp0_stride",
        "w1_width",
        "w1_stride",
        "fc1_stride",
        "wo1_cols",
        "wo1_stride",
        "sp1_stride",
        "s0_src_cols",
        "s0_slot_stride",
        "s0_out_cols",
        "s0_out_stride",
        "s1_src_cols",
        "s1_slot_stride",
        "s1_out_cols",
        "s1_out_stride",
    ],
    do_not_specialize_on_alignment=[
        "w0_ptr",
        "fc0_ptr",
        "wo0_ptr",
        "sp0_ptr",
        "w1_ptr",
        "fc1_ptr",
        "wo1_ptr",
        "sp1_ptr",
        "st0_ptr",
        "rs0_ptr",
        "rp0_ptr",
        "so0_ptr",
        "st1_ptr",
        "rs1_ptr",
        "rp1_ptr",
        "so1_ptr",
    ],
)
def _refresh_decode_page_tables_2w2s_kernel(
    w0_ptr,
    fc0_ptr,
    wo0_ptr,
    sp0_ptr,
    w0_width,
    w0_stride,
    fc0_stride,
    wo0_cols,
    wo0_stride,
    sp0_stride,
    w1_ptr,
    fc1_ptr,
    wo1_ptr,
    sp1_ptr,
    w1_width,
    w1_stride,
    fc1_stride,
    wo1_cols,
    wo1_stride,
    sp1_stride,
    st0_ptr,
    rs0_ptr,
    rp0_ptr,
    so0_ptr,
    s0_src_cols,
    s0_slot_stride,
    s0_out_cols,
    s0_out_stride,
    st1_ptr,
    rs1_ptr,
    rp1_ptr,
    so1_ptr,
    s1_src_cols,
    s1_slot_stride,
    s1_out_cols,
    s1_out_stride,
    live_rows,
    win_block: tl.constexpr,
    copy_block: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    grp = tl.program_id(2)

    if grp < 2:
        if tile != 0:
            return
        if grp == 0:
            _update_windowed_part(
                w0_ptr,
                fc0_ptr,
                wo0_ptr,
                sp0_ptr,
                row,
                live_rows,
                w0_width,
                w0_stride,
                fc0_stride,
                wo0_cols,
                wo0_stride,
                sp0_stride,
                win_block,
            )
        else:
            _update_windowed_part(
                w1_ptr,
                fc1_ptr,
                wo1_ptr,
                sp1_ptr,
                row,
                live_rows,
                w1_width,
                w1_stride,
                fc1_stride,
                wo1_cols,
                wo1_stride,
                sp1_stride,
                win_block,
            )
        return

    if grp == 2:
        slot_table_ptr = st0_ptr
        row_slots_ptr = rs0_ptr
        row_pages_ptr = rp0_ptr
        out_ptr = so0_ptr
        source_cols = s0_src_cols
        slot_stride = s0_slot_stride
        out_cols = s0_out_cols
        out_stride = s0_out_stride
    else:
        slot_table_ptr = st1_ptr
        row_slots_ptr = rs1_ptr
        row_pages_ptr = rp1_ptr
        out_ptr = so1_ptr
        source_cols = s1_src_cols
        slot_stride = s1_slot_stride
        out_cols = s1_out_cols
        out_stride = s1_out_stride

    if out_cols <= 0:
        return
    row_i64 = row.to(tl.int64)
    live = row < live_rows
    slot = tl.load(row_slots_ptr + row_i64, live, other=0).to(tl.int64)
    pages = tl.load(row_pages_ptr + row_i64, live, other=0)
    src = slot_table_ptr + slot * slot_stride.to(tl.int64)
    out = out_ptr + row_i64 * out_stride.to(tl.int64)
    for block in range(tile, tl.cdiv(out_cols, copy_block), tl.num_programs(1)):
        col = block.to(tl.int64) * copy_block + tl.arange(0, copy_block)
        in_live_pages = live & (col < pages)
        in_src_pad = live & (col >= pages) & (col < source_cols)
        value = tl.load(src + col, in_live_pages, other=0)
        value = tl.where(in_src_pad, -1, value)
        tl.store(out + col, value, col < out_cols)


def refresh_decode_page_tables_2w2s(
    w0: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    w1: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    s0: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int],
    s1: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int],
    live_rows: int,
) -> None:
    """Refresh two windowed and two slot-gathered page tables in one launch.

    Args:
        w0: ``(windows, first_cols, out, prev_spans)`` for windowed group 0.
        w1: ``(windows, first_cols, out, prev_spans)`` for windowed group 1.
        s0: ``(slot_table, row_slots, row_pages, out, source_cols)`` for slot
            group 0.
        s1: ``(slot_table, row_slots, row_pages, out, source_cols)`` for slot
            group 1.
        live_rows: Active live batch rows ``<= out.shape[0]``.
    """
    win0, fc0, wo0, sp0 = w0
    win1, fc1, wo1, sp1 = w1
    st0, rs0, rp0, so0, sc0 = s0
    st1, rs1, rp1, so1, sc1 = s1
    _check_windowed_page_table(win0, fc0, wo0, sp0, live_rows)
    _check_windowed_page_table(win1, fc1, wo1, sp1, live_rows)
    _check_slot_page_table_gather(st0, rs0, rp0, so0, live_rows, sc0)
    _check_slot_page_table_gather(st1, rs1, rp1, so1, live_rows, sc1)
    bs = wo0.shape[0]
    if wo1.shape[0] != bs or so0.shape[0] != bs or so1.shape[0] != bs:
        raise ValueError("2w2s page tables must share the same batch row count")
    if bs == 0:
        return
    same_cuda = wo0.is_cuda and all(
        t.device == wo0.device
        for t in (
            win0,
            fc0,
            sp0,
            win1,
            fc1,
            wo1,
            sp1,
            st0,
            rs0,
            rp0,
            so0,
            st1,
            rs1,
            rp1,
            so1,
        )
    )
    if not same_cuda:
        update_windowed_page_table(win0, fc0, wo0, sp0, live_rows)
        update_windowed_page_table(win1, fc1, wo1, sp1, live_rows)
        gather_slot_page_table(st0, rs0, rp0, so0, live_rows, sc0)
        gather_slot_page_table(st1, rs1, rp1, so1, live_rows, sc1)
        return
    max_cols = max(so0.shape[1], so1.shape[1], 1)
    blocks = triton.cdiv(max_cols, _COPY_BLOCK)
    programs = min(blocks, max(1, triton.cdiv(_COPY_PROGRAMS, bs)))
    _refresh_decode_page_tables_2w2s_kernel[(bs, programs, 4)](
        win0 if win0.numel() else sp0,
        fc0 if fc0.numel() else sp0.reshape(-1),
        wo0 if wo0.numel() else sp0,
        sp0,
        win0.shape[1],
        win0.stride(0),
        fc0.stride(0),
        wo0.shape[1],
        wo0.stride(0),
        sp0.stride(0),
        win1 if win1.numel() else sp1,
        fc1 if fc1.numel() else sp1.reshape(-1),
        wo1 if wo1.numel() else sp1,
        sp1,
        win1.shape[1],
        win1.stride(0),
        fc1.stride(0),
        wo1.shape[1],
        wo1.stride(0),
        sp1.stride(0),
        st0 if st0.numel() else sp0,
        rs0 if rs0.numel() else sp0.reshape(-1),
        rp0 if rp0.numel() else sp0.reshape(-1),
        so0 if so0.numel() else sp0,
        sc0,
        st0.stride(0),
        so0.shape[1],
        so0.stride(0),
        st1 if st1.numel() else sp1,
        rs1 if rs1.numel() else sp1.reshape(-1),
        rp1 if rp1.numel() else sp1.reshape(-1),
        so1 if so1.numel() else sp1,
        sc1,
        st1.stride(0),
        so1.shape[1],
        so1.stride(0),
        live_rows,
        win_block=_WINDOWED_BLOCK,
        copy_block=_COPY_BLOCK,
    )
