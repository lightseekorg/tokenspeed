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
from tokenspeed_kernel.platform import CapabilityRequirement, current_platform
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
    row_indices: torch.Tensor
    row_indices_stride: int
    row_pages: torch.Tensor
    row_pages_stride: int
    leaf_table: torch.Tensor
    leaf_lengths: torch.Tensor
    leaf_strides: tuple[int, int, int]

    # Triton's field-level contract also covers nested stride tuples and
    # changing source-view alignment; top-level JIT flags do not recurse.
    __triton_do_not_specialize__ = (
        "source",
        "source_stride",
        "columns",
        "row_indices",
        "row_indices_stride",
        "row_pages",
        "row_pages_stride",
        "leaf_table",
        "leaf_lengths",
        "leaf_strides",
    )


@triton.jit(
    do_not_specialize=[
        "actual_bs",
        "use_actual_bs_ptr",
        "table_stride",
        "group_stride",
        "location_stride",
        "tokens_per_req",
        "slot_mask",
        "pages_mask",
    ],
    do_not_specialize_on_alignment=[
        "actual_bs_ptr",
        "actual_bs",
        "table_stride",
        "group_stride",
        "location_stride",
        "tokens_per_req",
        "slot_mask",
        "pages_mask",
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
    actual_bs_ptr,
    actual_bs,
    use_actual_bs_ptr,
    tokens_per_req,
    slot_mask,
    pages_mask,
    RATIOS: tl.constexpr,
    ATOM_PAGES: tl.constexpr,
    PAGES: tl.constexpr,
    PAGE_SIZES: tl.constexpr,
    FLOORS: tl.constexpr,
    COPIES_TABLES: tl.constexpr,
    COPIES_LENGTHS: tl.constexpr,
    REPEATS: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    tile = tl.program_id(2)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    if use_actual_bs_ptr != 0:
        live_bs = tl.maximum(tl.load(actual_bs_ptr).to(tl.int64), 0)
    else:
        live_bs = tl.cast(actual_bs, tl.int64)
    row_live = row < live_bs
    for g in tl.static_range(len(RATIOS)):
        if group == g:
            group_buffers = groups[g]
            if (slot_mask & (1 << g)) != 0:
                src_row = tl.load(
                    group_buffers.row_indices + row * group_buffers.row_indices_stride,
                    row_live,
                    other=0,
                ).to(tl.int64)
            else:
                src_row = row
            row_limit = group_buffers.columns.to(tl.int32)
            if (pages_mask & (1 << g)) != 0:
                row_limit = tl.minimum(
                    row_limit,
                    tl.load(
                        group_buffers.row_pages + row * group_buffers.row_pages_stride,
                        row_live,
                        other=0,
                    ).to(tl.int32),
                )
            source = group_buffers.source + src_row * tl.cast(
                group_buffers.source_stride[0], tl.int64
            )
            raw_col = col // RATIOS[g]
            raw = tl.load(
                source + raw_col.to(tl.int64) * group_buffers.source_stride[1],
                row_live & (raw_col < row_limit) & (col < PAGES[g]),
                other=0,
            ).to(tl.int64)
            page = tl.where(raw > 0, raw * ATOM_PAGES[g] + col % RATIOS[g], 0)
            tl.store(
                tables
                + g * tl.cast(group_stride, tl.int64)
                + row * tl.cast(table_stride, tl.int64)
                + col.to(tl.int64),
                page,
                col < CAPACITY,
            )
            if COPIES_TABLES[g]:
                leaf_row_stride = tl.cast(group_buffers.leaf_strides[0], tl.int64)
                leaf_col_stride = tl.cast(group_buffers.leaf_strides[1], tl.int64)
                for e in tl.static_range(REPEATS[g]):
                    tl.store(
                        group_buffers.leaf_table
                        + (row * REPEATS[g] + e) * leaf_row_stride
                        + col.to(tl.int64) * leaf_col_stride,
                        page,
                        col < PAGES[g],
                    )
            if tile == 0:
                length = tl.load(lengths + row).to(tl.int64)
                if COPIES_LENGTHS[g]:
                    value = tl.maximum(length, FLOORS[g]) if FLOORS[g] >= 1 else length
                    leaf_len_stride = tl.cast(group_buffers.leaf_strides[2], tl.int64)
                    for e in tl.static_range(REPEATS[g]):
                        tl.store(
                            group_buffers.leaf_lengths
                            + (row * REPEATS[g] + e) * leaf_len_stride,
                            value,
                        )
                for start in range(0, tokens_per_req, BLOCK):
                    step = start + tl.arange(0, BLOCK)
                    pos = tl.maximum(length - tokens_per_req + step, 0)
                    index = pos // PAGE_SIZES[g]
                    block = index // RATIOS[g]
                    window_raw = tl.load(
                        source + block * group_buffers.source_stride[1],
                        row_live
                        & (step < tokens_per_req)
                        & (index < PAGES[g])
                        & (block < row_limit),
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


@triton.jit(
    do_not_specialize=[
        "num_runs",
        "group_stride",
        "slot_stride",
        "slot_cols",
        "runs_stride",
    ],
    do_not_specialize_on_alignment=[
        "slot_tables_ptr",
        "runs_ptr",
        "values_ptr",
    ],
)
def _update_slot_block_tables_kernel(
    slot_tables_ptr,
    runs_ptr,
    values_ptr,
    num_runs,
    group_stride,
    slot_stride,
    slot_cols,
    runs_stride,
    BLOCK: tl.constexpr,
):
    run = tl.program_id(0).to(tl.int64)
    if run >= num_runs:
        return
    meta = runs_ptr + run * runs_stride
    group = tl.load(meta).to(tl.int64)
    slot = tl.load(meta + 1).to(tl.int64)
    start = tl.load(meta + 2).to(tl.int64)
    count = tl.load(meta + 3)
    val_offset = tl.load(meta + 4).to(tl.int64)
    dst_base = (
        slot_tables_ptr
        + group * group_stride.to(tl.int64)
        + slot * slot_stride.to(tl.int64)
        + start
    )
    if val_offset >= 0:
        src_base = values_ptr + val_offset
        for off in range(0, count, BLOCK):
            col = off + tl.arange(0, BLOCK)
            mask = (col < count) & ((start + col.to(tl.int64)) < slot_cols)
            val = tl.load(src_base + col.to(tl.int64), mask, other=0)
            tl.store(dst_base + col.to(tl.int64), val, mask)
    else:
        zeros = tl.zeros((BLOCK,), dtype=tl.int32)
        for off in range(0, count, BLOCK):
            col = off + tl.arange(0, BLOCK)
            mask = (col < count) & ((start + col.to(tl.int64)) < slot_cols)
            tl.store(dst_base + col.to(tl.int64), zeros, mask)


def update_slot_block_tables(
    slot_tables: torch.Tensor,
    runs: torch.Tensor,
    values: torch.Tensor,
) -> None:
    """Apply per-group, per-slot page-table delta and zero runs in one launch.

    Args:
        slot_tables: ``[num_groups, num_slots, max_cols]`` int32 persistent
            slot-indexed block tables with unit column stride.
        runs: ``[num_runs, 5]`` int32 contiguous run descriptors
            ``(group_idx, slot_idx, start_col, count, val_offset)``;
            ``val_offset >= 0`` copies ``count`` entries from ``values`` and
            ``val_offset < 0`` zeroes ``count`` entries in place.
        values: Packed 1-D int32 page IDs referenced by write runs.
    """
    if (
        slot_tables.dtype != torch.int32
        or runs.dtype != torch.int32
        or values.dtype != torch.int32
    ):
        raise ValueError("slot block table update inputs must be int32")
    if slot_tables.ndim != 3 or slot_tables.stride(2) != 1:
        raise ValueError("slot_tables must be 3-D with contiguous columns")
    if runs.ndim != 2 or runs.shape[1] != 5 or runs.stride(1) != 1:
        raise ValueError("runs must have shape [num_runs, 5] with unit inner stride")
    if values.ndim != 1 or not values.is_contiguous():
        raise ValueError("values must be a contiguous 1-D tensor")
    if runs.shape[0] == 0:
        return
    if runs.device != slot_tables.device or values.device != slot_tables.device:
        raise ValueError("slot block table update tensors must share one device")
    if not slot_tables.is_cuda:
        from tokenspeed_kernel.numerics.torch.metadata import (
            torch_update_slot_block_tables,
        )

        torch_update_slot_block_tables(slot_tables, runs, values)
        return
    kernel = select_kernel(
        "metadata",
        "update_slot_block_tables",
        format_signature(slot_tables=dense_tensor_format(slot_tables.dtype)),
    )
    kernel(slot_tables, runs, values)


@register_kernel(
    "metadata",
    "update_slot_block_tables",
    name="triton_update_slot_block_tables",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures("slot_tables", "dense", {torch.int32}),
    priority=Priority.PORTABLE,
)
def triton_update_slot_block_tables(
    slot_tables: torch.Tensor,
    runs: torch.Tensor,
    values: torch.Tensor,
) -> None:
    """Portable Triton implementation of :func:`update_slot_block_tables`."""
    num_runs = int(runs.shape[0])
    if num_runs == 0:
        return
    values_arg = values if values.numel() else runs.reshape(-1)
    _update_slot_block_tables_kernel[(num_runs,)](
        slot_tables,
        runs,
        values_arg,
        num_runs,
        slot_tables.stride(0),
        slot_tables.stride(1),
        slot_tables.shape[2],
        runs.stride(0),
        BLOCK=256,
        num_warps=4,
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
    targets: tuple[tuple[torch.Tensor, torch.Tensor | None, int] | None, ...],
    source_row_indices: tuple[torch.Tensor | None, ...] | None = None,
    source_row_pages: tuple[torch.Tensor | None, ...] | None = None,
    source_columns: tuple[int | None, ...] | None = None,
    actual_bs_dev: torch.Tensor | None = None,
    target_repeats: tuple[int, ...] | None = None,
) -> None:
    """Fill existing decode buffers; return None.

    ``sources`` contains 2-D int32 scheduler tables in group order (either
    batch-indexed dense tables or persistent slot-indexed tables when the
    corresponding ``source_row_indices`` entry is supplied). ``tables``
    is the group's stacked int32 destination; int64 ``locations`` stores the trailing
    ``tokens_per_req`` write slots per request. ``lengths`` defines the padded
    batch. Only ``actual_bs`` source rows are live (or the 1-element int32
    device scalar ``actual_bs_dev`` when provided, enabling CUDA graphs to
    serve any ``actual_bs <= padded_bs`` without recapture). ``ratios`` counts
    logical subpages; ``atom_pages_per_block`` gives their physical spacing,
    including FlatKV padding. Both, ``pages`` and ``page_sizes`` are
    model-static geometry. Each target is None or a disjoint
    (length buffer, optional page table, length floor) tuple owned by its leaf;
    passing ``None`` for the page table copies only the clamped lengths.
    Destinations must not alias live sources or each other. Positive floors
    clamp lengths from below; floors <= 0 preserve the input. Optional
    ``target_repeats`` repeats each request's leaf length and table rows
    ``target_repeats[g]`` times (model-static, default 1). Optional
    ``source_row_indices`` gathers each live batch row ``r`` from
    ``sources[g][source_row_indices[g][r]]``; optional ``source_row_pages`` and
    ``source_columns`` clamp valid source columns per row and per group.
    CUDA/ROCm and Ascend int32 page tables use the kernel registry.
    """
    if locations.dtype != torch.int64:
        raise ValueError("write locations require an int64 destination")
    if actual_bs_dev is not None and (
        actual_bs_dev.dtype != torch.int32
        or actual_bs_dev.numel() != 1
        or actual_bs_dev.device != tables.device
    ):
        raise ValueError(
            "actual_bs_dev must be a 1-element int32 tensor on tables' device"
        )
    if source_row_indices is not None and len(source_row_indices) != len(sources):
        raise ValueError("source_row_indices must match sources length")
    if source_row_pages is not None and len(source_row_pages) != len(sources):
        raise ValueError("source_row_pages must match sources length")
    if source_columns is not None and len(source_columns) != len(sources):
        raise ValueError("source_columns must match sources length")
    if target_repeats is not None:
        if len(target_repeats) != len(sources):
            raise ValueError("target_repeats must match sources length")
        if any(int(r) < 1 for r in target_repeats):
            raise ValueError("target_repeats entries must be positive")
    batch = lengths.numel()
    for name, vectors in (
        ("source_row_indices", source_row_indices),
        ("source_row_pages", source_row_pages),
    ):
        if vectors is not None:
            for i, vector in enumerate(vectors):
                if vector is not None and (
                    vector.ndim != 1
                    or vector.numel() < batch
                    or vector.device != tables.device
                ):
                    raise ValueError(
                        f"{name}[{i}] must cover the batch on {tables.device}"
                    )
    for i, target in enumerate(targets):
        if target is None:
            continue
        target_lengths, target_table, _ = target
        rows = batch * (int(target_repeats[i]) if target_repeats is not None else 1)
        if (
            target_lengths.ndim != 1
            or target_lengths.numel() < rows
            or target_lengths.device != tables.device
        ):
            raise ValueError(
                f"target lengths for group {i} must cover {rows} rows on {tables.device}"
            )
        if target_table is not None and (
            target_table.ndim != 2
            or target_table.shape[0] < rows
            or target_table.shape[1] < pages[i]
            or target_table.device != tables.device
        ):
            raise ValueError(
                f"target table for group {i} must cover [{rows}, {pages[i]}] on {tables.device}"
            )
    has_repeats = target_repeats is not None and any(int(r) > 1 for r in target_repeats)
    has_length_only = any(t is not None and t[1] is None for t in targets)
    has_slot_args = (
        (
            source_row_indices is not None
            and any(x is not None for x in source_row_indices)
        )
        or (
            source_row_pages is not None
            and any(x is not None for x in source_row_pages)
        )
        or (source_columns is not None and any(x is not None for x in source_columns))
    )
    kernel = None
    if not tables.is_cuda:
        # Importing the reference also registers it for NPU kernel selection.
        from tokenspeed_kernel.numerics.torch.metadata import (
            torch_prepare_decode_tables,
        )

        if (
            has_slot_args
            or has_repeats
            or has_length_only
            or actual_bs_dev is not None
            or tables.device.type != "npu"
            or tables.dtype != torch.int32
        ):
            kernel = torch_prepare_decode_tables
    if kernel is None:
        kernel = select_kernel(
            "metadata",
            "prepare_decode_tables",
            format_signature(tables=dense_tensor_format(tables.dtype)),
        )
    if has_slot_args or has_repeats or actual_bs_dev is not None:
        extra: dict[str, object] = {}
        if has_slot_args:
            extra["source_row_indices"] = source_row_indices
            extra["source_row_pages"] = source_row_pages
            extra["source_columns"] = source_columns
        if has_repeats:
            extra["target_repeats"] = tuple(int(r) for r in target_repeats)
        if actual_bs_dev is not None and tables.is_cuda:
            extra["actual_bs_dev"] = actual_bs_dev
            eff_actual_bs = actual_bs
        elif actual_bs_dev is not None:
            eff_actual_bs = max(int(actual_bs_dev.item()), 0)
        else:
            eff_actual_bs = actual_bs
        kernel(
            sources,
            tables,
            locations,
            lengths,
            eff_actual_bs,
            tokens_per_req,
            ratios,
            atom_pages_per_block,
            pages,
            page_sizes,
            targets,
            **extra,
        )
    else:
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
    *,
    source_row_indices=None,
    source_row_pages=None,
    source_columns=None,
    actual_bs_dev=None,
    target_repeats=None,
):
    """Portable implementation of :func:`prepare_decode_tables`."""
    if lengths.numel() == 0:
        return
    row_indices_seq = (
        source_row_indices if source_row_indices is not None else (None,) * len(sources)
    )
    row_pages_seq = (
        source_row_pages if source_row_pages is not None else (None,) * len(sources)
    )
    columns_seq = (
        source_columns if source_columns is not None else (None,) * len(sources)
    )
    repeats_seq = (
        tuple(int(r) for r in target_repeats)
        if target_repeats is not None
        else (1,) * len(sources)
    )
    slot_mask = 0
    pages_mask = 0
    for g, (r_idx, r_pages) in enumerate(
        zip(row_indices_seq, row_pages_seq, strict=True)
    ):
        if r_idx is not None:
            slot_mask |= 1 << g
        if r_pages is not None:
            pages_mask |= 1 << g
    # Dense groups reuse ``locations[0]`` (int64, stride 1) and ``lengths``
    # (int32, stride 1) as unread typed pointers so dense and int64 slot-indexed
    # launches share one compiled Triton kernel without recompiling.
    dummy_row_indices = locations[0]
    groups = tuple(
        _GroupBuffers(
            source=source,
            source_stride=(source.stride(0), source.stride(1)),
            columns=(
                source.shape[1] if cols is None else min(int(cols), source.shape[1])
            ),
            row_indices=r_idx if r_idx is not None else dummy_row_indices,
            row_indices_stride=r_idx.stride(0) if r_idx is not None else 1,
            row_pages=r_pages if r_pages is not None else lengths,
            row_pages_stride=r_pages.stride(0) if r_pages is not None else 1,
            leaf_table=(
                target[1] if target is not None and target[1] is not None else tables
            ),
            leaf_lengths=target[0] if target is not None else lengths,
            leaf_strides=(
                (
                    target[1].stride(0) if target[1] is not None else 0,
                    target[1].stride(1) if target[1] is not None else 0,
                    target[0].stride(0),
                )
                if target is not None
                else (0, 0, 0)
            ),
        )
        for source, target, r_idx, r_pages, cols in zip(
            sources, targets, row_indices_seq, row_pages_seq, columns_seq, strict=True
        )
    )
    actual_bs_ptr = actual_bs_dev if actual_bs_dev is not None else lengths
    use_actual_bs_ptr = 1 if actual_bs_dev is not None else 0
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
        actual_bs_ptr,
        actual_bs,
        use_actual_bs_ptr,
        tokens_per_req,
        slot_mask,
        pages_mask,
        RATIOS=ratios,
        ATOM_PAGES=atom_pages_per_block,
        PAGES=pages,
        PAGE_SIZES=page_sizes,
        FLOORS=tuple(t[2] if t is not None else 0 for t in targets),
        COPIES_TABLES=tuple(t is not None and t[1] is not None for t in targets),
        COPIES_LENGTHS=tuple(t is not None for t in targets),
        REPEATS=repeats_seq,
        CAPACITY=tables.shape[2],
        BLOCK=256,
    )


if current_platform().is_npu:
    from tokenspeed_kernel_npu.ops.decode_tables import (
        prepare_decode_tables as _npu_prepare_decode_tables,
    )
    from tokenspeed_kernel_npu.ops.decode_tables import (
        prepare_decode_tables_available as _npu_prepare_decode_tables_available,
    )

    @register_kernel(
        "metadata",
        "prepare_decode_tables",
        name="npu_prepare_decode_tables",
        solution="flash_npu",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=format_signatures("tables", "dense", {torch.int32}),
        priority=Priority.SPECIALIZED,
        availability=_npu_prepare_decode_tables_available,
    )
    def npu_prepare_decode_tables(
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
        """Ascend C implementation of :func:`prepare_decode_tables`."""
        _npu_prepare_decode_tables(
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
