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

"""Expand decode page tables and produce their consumers in one launch."""

from typing import NamedTuple

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import (
    dense_tensor_format,
    format_signature,
    format_signatures,
)


class _GroupBuffers(NamedTuple):
    source: torch.Tensor
    source_stride: tuple[int, int]
    columns: int
    leaf_table: torch.Tensor
    leaf_lengths: torch.Tensor
    leaf_strides: tuple[int, int, int]

    # Triton's field-level contract also covers nested stride tuples and
    # changing source-view alignment; top-level JIT flags do not recurse.
    __triton_do_not_specialize__ = (
        "source",
        "source_stride",
        "columns",
        "leaf_table",
        "leaf_lengths",
        "leaf_strides",
    )


@triton.jit(
    do_not_specialize=[
        "actual_bs",
        "table_stride",
        "group_stride",
        "location_stride",
        "tokens_per_req",
    ],
    do_not_specialize_on_alignment=[
        "actual_bs",
        "table_stride",
        "group_stride",
        "location_stride",
        "tokens_per_req",
    ],
)
def _decode_tables_kernel(
    groups,
    tables,
    table_stride,
    group_stride,
    locations,
    location_stride,
    lengths,
    actual_bs,
    tokens_per_req,
    RATIOS: tl.constexpr,
    ATOM_PAGES: tl.constexpr,
    PAGES: tl.constexpr,
    PAGE_SIZES: tl.constexpr,
    FLOORS: tl.constexpr,
    COPIES: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    tile = tl.program_id(2)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    for g in tl.static_range(len(RATIOS)):
        if group == g:
            group_buffers = groups[g]
            source = group_buffers.source + row * group_buffers.source_stride[0]
            raw_col = col // RATIOS[g]
            raw = tl.load(
                source + raw_col.to(tl.int64) * group_buffers.source_stride[1],
                (row < actual_bs)
                & (raw_col < group_buffers.columns)
                & (col < PAGES[g]),
                other=0,
            ).to(tl.int64)
            page = tl.where(raw > 0, raw * ATOM_PAGES[g] + col % RATIOS[g], 0)
            tl.store(
                tables + g * group_stride.to(tl.int64) + row * table_stride + col,
                page,
                col < CAPACITY,
            )
            if COPIES[g]:
                tl.store(
                    group_buffers.leaf_table
                    + row * group_buffers.leaf_strides[0]
                    + col.to(tl.int64) * group_buffers.leaf_strides[1],
                    page,
                    col < PAGES[g],
                )
            if tile == 0:
                length = tl.load(lengths + row).to(tl.int64)
                if COPIES[g]:
                    # A floor <= 1 means an unmodified copy in the router contract.
                    value = tl.maximum(length, FLOORS[g]) if FLOORS[g] > 1 else length
                    tl.store(
                        group_buffers.leaf_lengths
                        + row * group_buffers.leaf_strides[2],
                        value,
                    )
                for start in range(0, tokens_per_req, BLOCK):
                    step = start + tl.arange(0, BLOCK)
                    pos = tl.maximum(length - tokens_per_req + step, 0)
                    index = pos // PAGE_SIZES[g]
                    block = index // RATIOS[g]
                    window_raw = tl.load(
                        source + block * group_buffers.source_stride[1],
                        (row < actual_bs)
                        & (step < tokens_per_req)
                        & (index < PAGES[g])
                        & (block < group_buffers.columns),
                        other=0,
                    ).to(tl.int64)
                    window_page = window_raw * ATOM_PAGES[g] + index % RATIOS[g]
                    loc = tl.where(
                        window_raw > 0,
                        window_page * PAGE_SIZES[g] + pos % PAGE_SIZES[g],
                        0,
                    )
                    tl.store(
                        locations
                        + g * location_stride.to(tl.int64)
                        + row * tokens_per_req
                        + step,
                        loc,
                        step < tokens_per_req,
                    )


def prepare_decode_tables(
    sources: tuple[torch.Tensor, ...],
    tables: torch.Tensor,
    locations: torch.Tensor,
    lengths: torch.Tensor,
    *,
    actual_bs: int,
    tokens_per_req: int,
    ratios: tuple[int, ...],
    atom_pages_per_block: tuple[int, ...],
    pages: tuple[int, ...],
    page_sizes: tuple[int, ...],
    targets: tuple[tuple[torch.Tensor, torch.Tensor, int] | None, ...],
) -> None:
    """Fill existing decode buffers; return None.

    ``sources`` contains 2-D int32 scheduler tables in group order. ``tables``
    is the group's stacked int32 destination; int64 ``locations`` stores the trailing
    ``tokens_per_req`` write slots per request. ``lengths`` defines the padded
    batch. Only ``actual_bs`` source rows are live. ``ratios`` counts logical
    subpages; ``atom_pages_per_block`` gives their physical spacing, including
    FlatKV padding. Both, ``pages`` and ``page_sizes`` are model-static geometry.
    Each target is None or a disjoint
    (length buffer, page table, length floor) tuple owned by its leaf. Destinations
    must not alias live sources or each other. Length floors <= 1 preserve the input.
    CUDA, ROCm and Ascend dispatch through the kernel registry. Other devices
    use the Torch reference.
    """
    if locations.dtype != torch.int64:
        raise ValueError("write locations require an int64 destination")
    if not (tables.is_cuda or tables.device.type == "npu"):
        from tokenspeed_kernel.numerics.torch.metadata import (
            torch_prepare_decode_tables,
        )

        torch_prepare_decode_tables(
            sources,
            tables,
            locations,
            lengths,
            actual_bs,
            tokens_per_req,
            ratios,
            atom_pages_per_block,
            pages,
            page_sizes,
            targets,
        )
        return
    kernel = select_kernel(
        "metadata",
        "prepare_decode_tables",
        format_signature(tables=dense_tensor_format(tables.dtype)),
    )
    kernel(
        sources,
        tables,
        locations,
        lengths,
        actual_bs,
        tokens_per_req,
        ratios,
        atom_pages_per_block,
        pages,
        page_sizes,
        targets,
    )


@register_kernel(
    "metadata",
    "prepare_decode_tables",
    name="triton_prepare_decode_tables",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures("tables", "dense", {torch.int32}),
    priority=Priority.PORTABLE,
)
def triton_prepare_decode_tables(
    sources,
    tables,
    locations,
    lengths,
    actual_bs,
    tokens_per_req,
    ratios,
    atom_pages_per_block,
    pages,
    page_sizes,
    targets,
):
    """Portable implementation of :func:`prepare_decode_tables`."""
    groups = tuple(
        _GroupBuffers(
            source=source,
            source_stride=(source.stride(0), source.stride(1)),
            columns=source.shape[1],
            leaf_table=target[1] if target is not None else tables,
            leaf_lengths=target[0] if target is not None else lengths,
            leaf_strides=(
                (target[1].stride(0), target[1].stride(1), target[0].stride(0))
                if target is not None
                else (0, 0, 0)
            ),
        )
        for source, target in zip(sources, targets, strict=True)
    )
    _decode_tables_kernel[
        (lengths.numel(), len(ratios), triton.cdiv(tables.shape[2], 256))
    ](
        groups,
        tables,
        tables.stride(1),
        tables.stride(0),
        locations,
        locations.stride(0),
        lengths,
        actual_bs,
        tokens_per_req,
        RATIOS=ratios,
        ATOM_PAGES=atom_pages_per_block,
        PAGES=pages,
        PAGE_SIZES=page_sizes,
        FLOORS=tuple(t[2] if t is not None else 1 for t in targets),
        COPIES=tuple(t is not None for t in targets),
        CAPACITY=tables.shape[2],
        BLOCK=256,
    )


_ASCEND_CHUNK_GROUPS = 4


@triton.jit
def _ascend_decode_tables_one_group(
    src,
    src_s0,
    src_s1,
    cols,
    lt,
    lt_s0,
    lt_s1,
    ll,
    ll_s0,
    tables,
    table_stride,
    group_stride,
    locations,
    location_stride,
    lengths,
    row,
    tile,
    actual_bs,
    tokens_per_req,
    g_idx,
    RATIO: tl.constexpr,
    ATOM_PAGE: tl.constexpr,
    PAGE_CNT: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    FLOOR: tl.constexpr,
    COPY: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
    LOC_BLOCK: tl.constexpr,
):
    source = src + row * src_s0.to(tl.int64)
    tile_lane = tl.arange(0, BLOCK)
    col_start = tile.to(tl.int64) * BLOCK
    col = col_start + tile_lane
    if RATIO == 1 and ATOM_PAGE == 1:
        raw = tl.load(
            source + col * src_s1.to(tl.int64),
            (row < actual_bs) & (col < cols) & (col < PAGE_CNT),
            other=0,
        )
        page = tl.where(raw > 0, raw, 0)
    else:
        if BLOCK % RATIO == 0:
            # Aligned tiles keep subpage arithmetic in 32-bit lanes even
            # though the table's base offset is 64-bit.
            raw_col = col_start // RATIO + tile_lane // RATIO
            subpage = tile_lane % RATIO
        else:
            raw_col = col // RATIO
            subpage = col % RATIO
        raw = tl.load(
            source + raw_col * src_s1.to(tl.int64),
            (row < actual_bs) & (raw_col < cols) & (col < PAGE_CNT),
            other=0,
        ).to(tl.int64)
        page = tl.where(raw > 0, raw * ATOM_PAGE + subpage, 0).to(tl.int32)
    tl.store(
        tables
        + g_idx.to(tl.int64) * group_stride.to(tl.int64)
        + row * table_stride.to(tl.int64)
        + col,
        page,
        col < CAPACITY,
    )
    if COPY:
        tl.store(
            lt + row * lt_s0.to(tl.int64) + col * lt_s1.to(tl.int64),
            page,
            col < PAGE_CNT,
        )
    loc_start = tile.to(tl.int64) * LOC_BLOCK
    if loc_start < tokens_per_req or (COPY and tile == 0):
        length = tl.load(lengths + row).to(tl.int64)
        if COPY:
            if tile == 0:
                value = tl.maximum(length, FLOOR) if FLOOR > 1 else length
                tl.store(ll + row * ll_s0.to(tl.int64), value.to(tl.int32))
        step = loc_start + tl.arange(0, LOC_BLOCK)
        pos = tl.maximum(length - tokens_per_req + step, 0)
        index = pos // PAGE_SIZE
        block = index if RATIO == 1 else index // RATIO
        window_raw = tl.load(
            source + block * src_s1.to(tl.int64),
            (row < actual_bs)
            & (step < tokens_per_req)
            & (index < PAGE_CNT)
            & (block < cols),
            other=0,
        ).to(tl.int64)
        window_page = (
            window_raw
            if (RATIO == 1 and ATOM_PAGE == 1)
            else (window_raw * ATOM_PAGE + index % RATIO)
        )
        loc = tl.where(
            window_raw > 0,
            window_page * PAGE_SIZE + pos % PAGE_SIZE,
            0,
        )
        tl.store(
            locations
            + g_idx.to(tl.int64) * location_stride.to(tl.int64)
            + row * tokens_per_req.to(tl.int64)
            + step,
            loc,
            step < tokens_per_req,
        )


@triton.jit(
    do_not_specialize=[
        "actual_bs",
        "table_stride",
        "group_stride",
        "location_stride",
        "tokens_per_req",
        "group_offset",
        *(f"src_s0_{i}" for i in range(_ASCEND_CHUNK_GROUPS)),
        *(f"src_s1_{i}" for i in range(_ASCEND_CHUNK_GROUPS)),
        *(f"cols_{i}" for i in range(_ASCEND_CHUNK_GROUPS)),
        *(f"lt_s0_{i}" for i in range(_ASCEND_CHUNK_GROUPS)),
        *(f"lt_s1_{i}" for i in range(_ASCEND_CHUNK_GROUPS)),
        *(f"ll_s0_{i}" for i in range(_ASCEND_CHUNK_GROUPS)),
    ],
    do_not_specialize_on_alignment=[
        *(f"src{i}" for i in range(_ASCEND_CHUNK_GROUPS)),
        *(f"lt{i}" for i in range(_ASCEND_CHUNK_GROUPS)),
        *(f"ll{i}" for i in range(_ASCEND_CHUNK_GROUPS)),
    ],
)
def _ascend_decode_tables_kernel(
    src0,
    src_s0_0,
    src_s1_0,
    cols_0,
    lt0,
    lt_s0_0,
    lt_s1_0,
    ll0,
    ll_s0_0,
    src1,
    src_s0_1,
    src_s1_1,
    cols_1,
    lt1,
    lt_s0_1,
    lt_s1_1,
    ll1,
    ll_s0_1,
    src2,
    src_s0_2,
    src_s1_2,
    cols_2,
    lt2,
    lt_s0_2,
    lt_s1_2,
    ll2,
    ll_s0_2,
    src3,
    src_s0_3,
    src_s1_3,
    cols_3,
    lt3,
    lt_s0_3,
    lt_s1_3,
    ll3,
    ll_s0_3,
    tables,
    table_stride,
    group_stride,
    locations,
    location_stride,
    lengths,
    actual_bs,
    tokens_per_req,
    group_offset,
    RATIO_0: tl.constexpr,
    ATOM_0: tl.constexpr,
    PAGE_0: tl.constexpr,
    PSIZE_0: tl.constexpr,
    FLOOR_0: tl.constexpr,
    COPY_0: tl.constexpr,
    RATIO_1: tl.constexpr,
    ATOM_1: tl.constexpr,
    PAGE_1: tl.constexpr,
    PSIZE_1: tl.constexpr,
    FLOOR_1: tl.constexpr,
    COPY_1: tl.constexpr,
    RATIO_2: tl.constexpr,
    ATOM_2: tl.constexpr,
    PAGE_2: tl.constexpr,
    PSIZE_2: tl.constexpr,
    FLOOR_2: tl.constexpr,
    COPY_2: tl.constexpr,
    RATIO_3: tl.constexpr,
    ATOM_3: tl.constexpr,
    PAGE_3: tl.constexpr,
    PSIZE_3: tl.constexpr,
    FLOOR_3: tl.constexpr,
    COPY_3: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
    LOC_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    tile = tl.program_id(2)

    if group == 0:
        _ascend_decode_tables_one_group(
            src0,
            src_s0_0,
            src_s1_0,
            cols_0,
            lt0,
            lt_s0_0,
            lt_s1_0,
            ll0,
            ll_s0_0,
            tables,
            table_stride,
            group_stride,
            locations,
            location_stride,
            lengths,
            row,
            tile,
            actual_bs,
            tokens_per_req,
            group_offset + 0,
            RATIO_0,
            ATOM_0,
            PAGE_0,
            PSIZE_0,
            FLOOR_0,
            COPY_0,
            CAPACITY,
            BLOCK,
            LOC_BLOCK,
        )
    if NUM_GROUPS > 1:
        if group == 1:
            _ascend_decode_tables_one_group(
                src1,
                src_s0_1,
                src_s1_1,
                cols_1,
                lt1,
                lt_s0_1,
                lt_s1_1,
                ll1,
                ll_s0_1,
                tables,
                table_stride,
                group_stride,
                locations,
                location_stride,
                lengths,
                row,
                tile,
                actual_bs,
                tokens_per_req,
                group_offset + 1,
                RATIO_1,
                ATOM_1,
                PAGE_1,
                PSIZE_1,
                FLOOR_1,
                COPY_1,
                CAPACITY,
                BLOCK,
                LOC_BLOCK,
            )
    if NUM_GROUPS > 2:
        if group == 2:
            _ascend_decode_tables_one_group(
                src2,
                src_s0_2,
                src_s1_2,
                cols_2,
                lt2,
                lt_s0_2,
                lt_s1_2,
                ll2,
                ll_s0_2,
                tables,
                table_stride,
                group_stride,
                locations,
                location_stride,
                lengths,
                row,
                tile,
                actual_bs,
                tokens_per_req,
                group_offset + 2,
                RATIO_2,
                ATOM_2,
                PAGE_2,
                PSIZE_2,
                FLOOR_2,
                COPY_2,
                CAPACITY,
                BLOCK,
                LOC_BLOCK,
            )
    if NUM_GROUPS > 3:
        if group == 3:
            _ascend_decode_tables_one_group(
                src3,
                src_s0_3,
                src_s1_3,
                cols_3,
                lt3,
                lt_s0_3,
                lt_s1_3,
                ll3,
                ll_s0_3,
                tables,
                table_stride,
                group_stride,
                locations,
                location_stride,
                lengths,
                row,
                tile,
                actual_bs,
                tokens_per_req,
                group_offset + 3,
                RATIO_3,
                ATOM_3,
                PAGE_3,
                PSIZE_3,
                FLOOR_3,
                COPY_3,
                CAPACITY,
                BLOCK,
                LOC_BLOCK,
            )


@register_kernel(
    "metadata",
    "prepare_decode_tables",
    name="ascend_triton_prepare_decode_tables",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    signatures=format_signatures("tables", "dense", {torch.int32}),
    priority=Priority.PORTABLE,
)
def ascend_triton_prepare_decode_tables(
    sources,
    tables,
    locations,
    lengths,
    actual_bs,
    tokens_per_req,
    ratios,
    atom_pages_per_block,
    pages,
    page_sizes,
    targets,
):
    """Ascend NPU implementation of :func:`prepare_decode_tables`."""
    bs = lengths.numel()
    if bs == 0 or not sources:
        return
    capacity = tables.shape[2]
    block = 128 if bs <= 1 else min(256, max(128, triton.next_power_of_2(capacity)))
    loc_block = max(8, min(64, triton.next_power_of_2(tokens_per_req)))
    # Page and write-location tiles are independent. The same grid covers
    # both so a wide verify window need not serialize on the first tile.
    tiles = max(triton.cdiv(capacity, block), triton.cdiv(tokens_per_req, loc_block))
    for start_g in range(0, len(sources), _ASCEND_CHUNK_GROUPS):
        end_g = min(start_g + _ASCEND_CHUNK_GROUPS, len(sources))
        cnt = end_g - start_g
        args = []
        const_kwargs = {}
        for i in range(_ASCEND_CHUNK_GROUPS):
            if i < cnt:
                g = start_g + i
                src = sources[g]
                tgt = targets[g]
                lt = tgt[1] if tgt is not None else tables
                ll = tgt[0] if tgt is not None else lengths
                args.extend(
                    [
                        src,
                        src.stride(0),
                        src.stride(1),
                        src.shape[1],
                        lt,
                        lt.stride(0) if tgt is not None else 0,
                        lt.stride(1) if tgt is not None else 0,
                        ll,
                        ll.stride(0) if tgt is not None else 0,
                    ]
                )
                const_kwargs[f"RATIO_{i}"] = ratios[g]
                const_kwargs[f"ATOM_{i}"] = atom_pages_per_block[g]
                const_kwargs[f"PAGE_{i}"] = pages[g]
                const_kwargs[f"PSIZE_{i}"] = page_sizes[g]
                const_kwargs[f"FLOOR_{i}"] = tgt[2] if tgt is not None else 1
                const_kwargs[f"COPY_{i}"] = tgt is not None
            else:
                src = sources[0]
                args.extend([src, 0, 0, 0, tables, 0, 0, lengths, 0])
                const_kwargs[f"RATIO_{i}"] = 1
                const_kwargs[f"ATOM_{i}"] = 1
                const_kwargs[f"PAGE_{i}"] = 1
                const_kwargs[f"PSIZE_{i}"] = 1
                const_kwargs[f"FLOOR_{i}"] = 1
                const_kwargs[f"COPY_{i}"] = False
        _ascend_decode_tables_kernel[(bs, cnt, tiles)](
            *args,
            tables,
            tables.stride(1),
            tables.stride(0),
            locations,
            locations.stride(0),
            lengths,
            actual_bs,
            tokens_per_req,
            start_g,
            **const_kwargs,
            NUM_GROUPS=cnt,
            CAPACITY=capacity,
            BLOCK=block,
            LOC_BLOCK=loc_block,
        )
