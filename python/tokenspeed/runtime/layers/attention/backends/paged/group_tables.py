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

"""The router's stacked per-group tables: the one block -> page mapping.

``GroupTableStacks`` turns the bridge's raw per-group block tables (scheduler
pages of each group's ``block_granularity``, batch-ordered, ``-1`` ragged
padding, ``0`` null holes) into one ``[G, max_bs, stack_max_num_pages]``
stack of kernel page tables — group ``g`` expanded to its leaf's
``kernel_page_size`` and padded to the leaf's ``max_num_pages``;
``stack_max_num_pages`` is the widest group's — plus the ``[G, max_bs * N]``
stack of decode write slots derived from those tables. Both fills are one
launch for every group (the bridge uploads all groups into one packed
buffer, so the unpack reads it directly); the padding contract is uniform:
request rows past the live batch and page columns past a group's
``max_num_pages`` are 0, the zero-initialized dummy page, safe to
dereference and never a live request's cache.

The stacks are allocated once (``init_cuda_graph_state``) and refilled in
place. Leaves copy their ``[bs, max_num_pages]`` view into their own
graph-recorded buffers, but three consumers read the stack storage directly
inside captured graphs and so pin its address: the decode write-slot views
the router publishes, the full-history table the block drafters get from
``draft_history_view``, and the per-group tables the QSA indexer takes from
``table()``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from tokenspeed_kernel.ops.metadata.decode_tables import prepare_decode_tables

from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
    BatchBlockTables,
)
from tokenspeed.runtime.layers.attention.backends.paged.write_locations import (
    decode_write_locations,
    extend_write_locations,
    window_write_locations,
)
from tokenspeed.runtime.utils.triton import tl, triton


@dataclass(frozen=True)
class GroupTableSpec:
    """Geometry of one routed group's kernel page table.

    Attributes:
        group_id: The cache group id (the key in every delivered dict).
        block_granularity: Tokens per scheduler block (raw table unit).
        kernel_page_size: Tokens per kernel page of the consuming leaf; must
            divide ``block_granularity``.
        max_num_pages: Kernel pages per request the leaf reads
            (``leaf.max_num_pages``).
        atom_pages_per_block: Physical atom pages per scheduler block. Equals
            ``block_granularity / kernel_page_size`` for tightly packed fields;
            a shared plane folds its field page stride into this multiplier.
    """

    group_id: str
    block_granularity: int
    kernel_page_size: int
    max_num_pages: int
    atom_pages_per_block: int

    def __post_init__(self) -> None:
        if self.atom_pages_per_block < self.ratio:
            raise ValueError(
                f"cache group {self.group_id!r}: atom pages per block "
                f"{self.atom_pages_per_block} is below kernel subpages {self.ratio}"
            )

    @property
    def ratio(self) -> int:
        if self.kernel_page_size <= 0 or self.block_granularity % self.kernel_page_size:
            raise ValueError(
                f"cache group {self.group_id!r}: block_granularity "
                f"{self.block_granularity} is not a positive multiple of the "
                f"kernel page size {self.kernel_page_size}"
            )
        return self.block_granularity // self.kernel_page_size


# Groups one packed fill serves; a router with more launches once per group.
_PACKED_MAX_GROUPS = 8
# The type of the decode and extend write slots GroupTableStacks computes (router K/V).
GROUP_WRITE_SLOT_DTYPE = torch.int64


@triton.jit
def _unpack_row(
    src_ptr,  # this group's raw table [>= actual_bs, num_blocks] int32
    dst_ptr,  # this group's stack [max_bs, stack_max_num_pages] int32
    b,  # the request row
    live,  # whether the row is a live request
    num_blocks,  # scheduler blocks per request (the raw table's column count)
    src_stride_b,
    ratio,  # logical kernel subpages per scheduler block
    atom_pages_per_block,  # physical atom pages per scheduler block
    max_num_pages,  # kernel pages per request the leaf reads
    dst_stride_b,
    stack_max_num_pages,  # the stack's column count (widest group)
    BLOCK_COLS: tl.constexpr,
):
    """Expand one request row of a group's raw block table into its stack."""
    col_off = tl.arange(0, BLOCK_COLS)
    for col0 in range(0, stack_max_num_pages, BLOCK_COLS):
        col = col0 + col_off
        block = col // ratio
        # Columns past this group's own max_num_pages are the padding
        # contract's tail: always the null page 0, never expansion residue
        # (the slot kernels clamp at the stack's column count, so they can
        # read them).
        in_table = live & (block < num_blocks) & (col < max_num_pages)
        raw = tl.load(
            src_ptr + b.to(tl.int64) * src_stride_b + block, mask=in_table, other=0
        )
        # Holes and ragged padding (id <= 0) collapse onto the dummy page 0;
        # A real block covers ratio logical columns; its physical atom pages
        # are spaced by the field's stride-derived atom multiplier.
        page = tl.maximum(raw, 0).to(tl.int64) * atom_pages_per_block + col % ratio
        page = tl.where(raw > 0, page, 0)
        vals = tl.where(in_table, page, 0)
        tl.store(
            dst_ptr + b * dst_stride_b + col,
            vals.to(tl.int32),
            mask=col < stack_max_num_pages,
        )


@triton.jit(
    do_not_specialize=["num_blocks", "src_stride_b", "actual_bs"],
    do_not_specialize_on_alignment=["src_ptr"],
)
def _unpack_group_kernel(
    src_ptr,
    dst_ptr,
    num_blocks,
    src_stride_b,
    ratio,
    atom_pages_per_block,
    max_num_pages,
    dst_stride_b,
    stack_max_num_pages,
    actual_bs,
    BLOCK_COLS: tl.constexpr,
):
    """Expand one group's raw block table into its kernel-page stack, one
    request per program (arguments as :func:`_unpack_row`): the fill of
    tables that do not share the bridge's packed upload."""
    b = tl.program_id(0)  # grid == padded bs
    _unpack_row(
        src_ptr,
        dst_ptr,
        b,
        b < actual_bs,
        num_blocks,
        src_stride_b,
        ratio,
        atom_pages_per_block,
        max_num_pages,
        dst_stride_b,
        stack_max_num_pages,
        BLOCK_COLS,
    )


@triton.jit(
    do_not_specialize=[
        "actual_bs",
        *(f"offset{i}" for i in range(_PACKED_MAX_GROUPS)),
        *(f"blocks{i}" for i in range(_PACKED_MAX_GROUPS)),
    ],
    do_not_specialize_on_alignment=["packed_ptr"],
)
def _unpack_packed_groups_kernel(
    packed_ptr,  # the bridge's one packed upload of every group's raw table
    dst_ptr,  # the stack [G, max_bs, stack_max_num_pages] int32
    offset0,
    offset1,
    offset2,
    offset3,
    offset4,
    offset5,
    offset6,
    offset7,
    blocks0,
    blocks1,
    blocks2,
    blocks3,
    blocks4,
    blocks5,
    blocks6,
    blocks7,
    dst_stride_g,
    dst_stride_b,
    stack_max_num_pages,
    actual_bs,
    RATIOS: tl.constexpr,
    ATOM_PAGES: tl.constexpr,
    MAX_NUM_PAGES: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    """Every group's fill in one launch, one (request, group) per program.

    Group ``i`` reads the row-major ``[>= actual_bs, blocks_i]`` table at
    element ``offset_i`` of the packed upload. Offsets and block counts change
    every step, so they are plain scalars kept out of the compile key (Triton
    would specialize them inside a tuple); groups past ``NUM_GROUPS`` are 0.
    """
    b = tl.program_id(0)  # grid == (padded bs, groups)
    g = tl.program_id(1)
    offsets = (offset0, offset1, offset2, offset3, offset4, offset5, offset6, offset7)
    blocks = (blocks0, blocks1, blocks2, blocks3, blocks4, blocks5, blocks6, blocks7)
    for i in tl.static_range(NUM_GROUPS):
        if g == i:
            _unpack_row(
                packed_ptr + offsets[i],
                dst_ptr + i * dst_stride_g,
                b,
                b < actual_bs,
                blocks[i],
                blocks[i],
                RATIOS[i],
                ATOM_PAGES[i],
                MAX_NUM_PAGES[i],
                dst_stride_b,
                stack_max_num_pages,
                BLOCK_COLS,
            )


def _packed_layout(
    srcs: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, list[int]] | None:
    """The shared storage and per-group element offsets of tables that are
    row-major views into one upload (the bridge packs every group into one),
    or None when any is not and each group needs its own launch."""
    if len(srcs) > _PACKED_MAX_GROUPS:
        return None
    storage = srcs[0].untyped_storage().data_ptr()
    for src in srcs:
        if (
            src.untyped_storage().data_ptr() != storage
            or src.shape[1] == 0
            or src.stride(1) != 1
            or src.stride(0) != src.shape[1]
        ):
            return None
    start = min(src.storage_offset() for src in srcs)
    end = max(src.storage_offset() + src.numel() for src in srcs)
    first = min(srcs, key=lambda src: src.storage_offset())
    base = first.as_strided((end - start,), (1,))
    return base, [src.storage_offset() - start for src in srcs]


class GroupTableStacks:
    """Stacked kernel page tables and decode write slots for a router's groups.

    Attributes:
        tables: ``[G, max_bs, stack_max_num_pages]`` int32 kernel page
            tables, group-major in ``group_ids`` order.
        decode_locs: ``[G, max_bs * max_tokens_per_req]`` int64 decode write
            slots (token-major per request) refreshed by
            :meth:`compute_decode_locations`; the router publishes per-bs
            views of it, so it is address-stable for the graph's lifetime.
        page_sizes: ``[G]`` int32 device tensor of kernel page sizes.
        page_sizes_cpu: Immutable host tuple from the same specs; avoids
            device scalar reads in the Torch write-location fallback.
    """

    def __init__(
        self,
        groups: Sequence[GroupTableSpec],
        *,
        max_bs: int,
        max_tokens_per_req: int,
        max_extend_tokens: int,
        device,
    ) -> None:
        if not groups:
            raise ValueError("GroupTableStacks needs at least one group")
        self.group_ids: tuple[str, ...] = tuple(spec.group_id for spec in groups)
        if len(set(self.group_ids)) != len(self.group_ids):
            raise ValueError(f"duplicate cache group ids: {self.group_ids}")
        self._specs = {spec.group_id: spec for spec in groups}
        self._index = {gid: i for i, gid in enumerate(self.group_ids)}
        self._ratios = tuple(spec.ratio for spec in groups)
        self._atom_pages = tuple(spec.atom_pages_per_block for spec in groups)
        self._max_num_pages = tuple(spec.max_num_pages for spec in groups)
        self.page_sizes_cpu = tuple(int(spec.kernel_page_size) for spec in groups)
        if any(size <= 0 for size in self.page_sizes_cpu):
            raise ValueError("kernel page sizes must be positive host integers")
        self.max_bs = int(max_bs)
        self.max_tokens_per_req = max(int(max_tokens_per_req), 1)
        g = len(groups)
        stack_max_num_pages = max(self._max_num_pages)
        self.tables = torch.zeros(
            (g, self.max_bs, stack_max_num_pages), dtype=torch.int32, device=device
        )
        self.decode_locs = torch.zeros(
            (g, self.max_bs * self.max_tokens_per_req),
            dtype=GROUP_WRITE_SLOT_DTYPE,
            device=device,
        )
        # Extend spans up to this many tokens live here, tail at the dummy slot 0,
        # so a prefill graph's padded prologue can record and replay the address.
        self.extend_locs = torch.zeros(
            (g, max(int(max_extend_tokens), 0)),
            dtype=GROUP_WRITE_SLOT_DTYPE,
            device=device,
        )
        self._extend_total = 0
        self._extend_span: torch.Tensor | None = None
        # A MIXED round's forward carries the decode rows after the extend span.
        self._forward_total = 0
        self._decode_tail: torch.Tensor | None = None
        self.page_sizes = torch.tensor(
            self.page_sizes_cpu, dtype=torch.int32, device=device
        )
        if self.tables.is_cuda and g <= _PACKED_MAX_GROUPS:
            # Compile this geometry's packed fill now, not while serving.
            zeros = torch.zeros((g, 1), dtype=torch.int32, device=device)
            self.fill(1, 1, dict(zip(self.group_ids, zeros.split(1))))

    # ------------------------------------------------------------------
    # Views
    # ------------------------------------------------------------------

    def index(self, group_id: str) -> int:
        return self._index[group_id]

    def group_capacity_tokens(self, group_id: str) -> int:
        """Per-request token capacity of one group's own columns."""
        i = self._index[group_id]
        return self._max_num_pages[i] * self._specs[group_id].kernel_page_size

    def group_kernel_page_size(self, group_id: str) -> int:
        """One group's kernel page size from the host-side spec (the device
        ``page_sizes`` mirror feeds the kernels; reading it back would sync)."""
        return int(self._specs[group_id].kernel_page_size)

    def table(self, group_id: str, bs: int) -> torch.Tensor:
        """``[bs, max_num_pages]`` kernel page table view of one group."""
        i = self._index[group_id]
        return self.tables[i, :bs, : self._max_num_pages[i]]

    def host_table(
        self, group_id: str, block_table_cpu: torch.Tensor, num_requests: int
    ) -> torch.Tensor:
        """Expand one group's host block table into kernel pages: the
        ``[num_requests, blocks * ratio]`` host mirror of :meth:`table`'s
        leading rows (unpadded), the same block-to-page math as the device
        fill, for leaves that count page ownership on the host."""
        i = self._index[group_id]
        ratio = self._ratios[i]
        atom_pages = self._atom_pages[i]
        src = block_table_cpu[:num_requests].to(torch.int64).clamp_min(0)
        if atom_pages != 1:
            offsets = torch.arange(ratio, dtype=torch.int64)
            src = (src.unsqueeze(-1) * atom_pages + offsets).reshape(num_requests, -1)
            # Page 0 stays 0 across its ratio slots.
            src = torch.where(src >= atom_pages, src, torch.zeros_like(src))
        return src.to(torch.int32)

    def decode_locations(
        self, group_id: str, bs: int, tokens_per_req: int
    ) -> torch.Tensor:
        """``[bs * tokens_per_req]`` decode write-slot view of one group."""
        n = max(int(tokens_per_req), 1)
        if n > self.max_tokens_per_req:
            raise RuntimeError(
                f"decode write slots sized for {self.max_tokens_per_req} tokens per "
                f"request, asked for {n}"
            )
        return self.decode_locs[self._index[group_id], : bs * n]

    # ------------------------------------------------------------------
    # Fills
    # ------------------------------------------------------------------

    def fill(
        self, bs: int, actual_bs: int, block_tables: Mapping[str, torch.Tensor]
    ) -> None:
        """Copy this step's raw group tables into the stack, expanded to
        kernel pages and padded.

        Args:
            bs: Requests to prepare (the padded graph batch, or ``actual_bs``).
            actual_bs: Live requests; ``block_tables`` requests past it are
                ignored and the stack's requests ``[actual_bs, bs)`` are
                zeroed.
            block_tables: ``group_id -> [>= actual_bs, num_blocks]`` int32
                raw scheduler tables covering every routed group (the
                router's ``_check_live_delivery`` guards a live batch's dict).
        """
        if bs < actual_bs or actual_bs < 0:
            raise RuntimeError(f"need 0 <= actual_bs <= bs, got {actual_bs=} {bs=}")
        if bs > self.max_bs:
            raise RuntimeError(f"bs={bs} exceeds the stack capacity {self.max_bs}")
        if bs == 0:
            return
        if actual_bs == 0:
            # Idle / warmup: no live requests to read — every request's row
            # is the null page, whatever placeholder (or nothing) was
            # delivered.
            self.tables[:, :bs].zero_()
            return
        srcs = [block_tables[gid] for gid in self.group_ids]
        for gid, src in zip(self.group_ids, srcs):
            if src.ndim != 2 or src.dtype != torch.int32:
                raise RuntimeError(
                    f"cache group {gid!r} table must be a 2-D int32 tensor, got "
                    f"{tuple(src.shape)} {src.dtype}"
                )
            if src.shape[0] < actual_bs:
                raise RuntimeError(
                    f"cache group {gid!r} table has {src.shape[0]} request rows for "
                    f"a live batch of {actual_bs}"
                )
        if self.tables.is_cuda:
            stack_max_num_pages = self.tables.shape[2]
            block_cols = 128 if stack_max_num_pages >= 128 else 64
            packed = _packed_layout(srcs)
            if packed is not None:
                base, offsets = packed
                pad = [0] * (_PACKED_MAX_GROUPS - len(srcs))
                _unpack_packed_groups_kernel[(bs, len(srcs))](
                    base,
                    self.tables,
                    *offsets,
                    *pad,
                    *(src.shape[1] for src in srcs),
                    *pad,
                    self.tables.stride(0),
                    self.tables.stride(1),
                    stack_max_num_pages,
                    actual_bs,
                    RATIOS=self._ratios,
                    ATOM_PAGES=self._atom_pages,
                    MAX_NUM_PAGES=self._max_num_pages,
                    NUM_GROUPS=len(srcs),
                    BLOCK_COLS=block_cols,
                )
                return
            for i, src in enumerate(srcs):
                if src.stride(1) != 1:
                    src = src.contiguous()
                _unpack_group_kernel[(bs,)](
                    src,
                    self.tables[i],
                    src.shape[1],
                    src.stride(0),
                    self._ratios[i],
                    self._atom_pages[i],
                    self._max_num_pages[i],
                    self.tables.stride(1),
                    stack_max_num_pages,
                    actual_bs,
                    BLOCK_COLS=block_cols,
                )
            return
        self._fill_torch(bs, actual_bs, srcs)

    def fill_decode(
        self,
        bs: int,
        actual_bs: int,
        block_tables: Mapping[str, torch.Tensor],
        seq_lens: torch.Tensor,
        tokens_per_req: int,
        *,
        targets: Mapping[str, tuple[torch.Tensor, torch.Tensor | None, int]],
        req_pool_indices: torch.Tensor | None = None,
        target_repeats: tuple[int, ...] | None = None,
    ) -> None:
        """Refresh tables, write slots and disjoint leaf buffers in place.

        Targets map group IDs to (lengths, table, floor), as advertised by
        ``decode_buffer_targets``. Leaves without copy-only refreshes are absent.
        The existing buffers remain graph-stable; no intermediate table read
        is needed to derive write slots from the scheduler blocks. Groups
        present in ``block_tables.slot_tables`` gather directly from their
        persistent slot-indexed table via ``row_slots`` (or ``req_pool_indices``).
        """
        if not 0 <= actual_bs <= bs <= self.max_bs:
            raise RuntimeError(f"invalid decode batch {actual_bs=} {bs=}")
        if not 1 <= tokens_per_req <= self.max_tokens_per_req:
            raise RuntimeError(f"invalid decode width {tokens_per_req}")
        if bs == 0:
            return
        slot_tables = (
            block_tables.slot_tables
            if isinstance(block_tables, BatchBlockTables)
            else {}
        )
        if not actual_bs:
            # An idle batch has no delivered source tables. The masked kernel
            # never reads these placeholders, including during graph warmup.
            sources = tuple(self.tables[i] for i in range(len(self.group_ids)))
            source_row_indices = None
            source_row_pages = None
            source_columns = None
        else:
            sources_list: list[torch.Tensor] = []
            row_indices_list: list[torch.Tensor | None] = []
            row_pages_list: list[torch.Tensor | None] = []
            columns_list: list[int | None] = []
            any_slot = False
            for gid in self.group_ids:
                st = slot_tables.get(gid)
                if st is not None:
                    if gid in block_tables:
                        raise RuntimeError(
                            f"cache group {gid!r} cannot be both dense and slot-indexed"
                        )
                    source = st.slot_table
                    row_idx = (
                        st.row_slots if st.row_slots is not None else req_pool_indices
                    )
                    if row_idx is None:
                        raise RuntimeError(
                            f"cache group {gid!r} slot table requires req_pool_indices"
                        )
                    if source.ndim != 2 or source.dtype != torch.int32:
                        raise RuntimeError(
                            f"cache group {gid!r} slot table must be a 2-D int32 tensor"
                        )
                    if (
                        row_idx.ndim != 1
                        or row_idx.dtype not in (torch.int32, torch.int64)
                        or row_idx.shape[0] < actual_bs
                    ):
                        raise RuntimeError(
                            f"cache group {gid!r} slot indices must cover {actual_bs} rows"
                        )
                    if st.columns <= 0 or st.columns > source.shape[1]:
                        raise RuntimeError(
                            f"cache group {gid!r} slot table width {st.columns} exceeds "
                            f"capacity {source.shape[1]}"
                        )
                    if st.row_pages is not None and (
                        st.row_pages.ndim != 1
                        or st.row_pages.dtype != torch.int32
                        or st.row_pages.shape[0] < actual_bs
                    ):
                        raise RuntimeError(
                            f"cache group {gid!r} row_pages must cover {actual_bs} rows"
                        )
                    sources_list.append(source)
                    row_indices_list.append(row_idx[:bs])
                    row_pages_list.append(
                        st.row_pages[:bs] if st.row_pages is not None else None
                    )
                    columns_list.append(st.columns)
                    any_slot = True
                else:
                    source = block_tables[gid]
                    if (
                        source.ndim != 2
                        or source.dtype != torch.int32
                        or source.shape[0] < actual_bs
                    ):
                        raise RuntimeError(
                            f"cache group {gid!r} needs a 2-D int32 table covering "
                            f"{actual_bs} rows"
                        )
                    sources_list.append(source)
                    row_indices_list.append(None)
                    row_pages_list.append(None)
                    columns_list.append(None)
            sources = tuple(sources_list)
            source_row_indices = tuple(row_indices_list) if any_slot else None
            source_row_pages = tuple(row_pages_list) if any_slot else None
            source_columns = tuple(columns_list) if any_slot else None
        if target_repeats is not None and len(target_repeats) != len(self.group_ids):
            raise RuntimeError(
                f"expected {len(self.group_ids)} target_repeats, got {len(target_repeats)}"
            )
        prepare_decode_tables(
            sources,
            self.tables,
            self.decode_locs,
            seq_lens[:bs],
            actual_bs=actual_bs,
            tokens_per_req=tokens_per_req,
            ratios=self._ratios,
            atom_pages_per_block=self._atom_pages,
            pages=self._max_num_pages,
            page_sizes=self.page_sizes_cpu,
            targets=tuple(targets.get(gid) for gid in self.group_ids),
            source_row_indices=source_row_indices,
            source_row_pages=source_row_pages,
            source_columns=source_columns,
            target_repeats=target_repeats,
        )

    def fill_decode_from_slot_tables(
        self,
        bs: int,
        actual_bs_dev: torch.Tensor,
        slot_tables: tuple[torch.Tensor, ...],
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        tokens_per_req: int,
        *,
        targets: Mapping[str, tuple[torch.Tensor, torch.Tensor | None, int]],
        max_columns: int,
        target_repeats: tuple[int, ...] | None = None,
    ) -> None:
        """Refresh tables, decode write slots, and copy-only leaf buffers in-graph.

        Reads persistent ``slot_tables`` indexed by ``req_pool_indices[:bs]`` and
        device-resident ``actual_bs_dev`` so one captured graph serves any
        ``0 <= actual_bs <= bs`` without host scalar specialization.
        """
        if not 0 <= bs <= self.max_bs:
            raise RuntimeError(f"invalid decode batch {bs=} (max {self.max_bs})")
        if not 1 <= tokens_per_req <= self.max_tokens_per_req:
            raise RuntimeError(f"invalid decode width {tokens_per_req}")
        if bs == 0:
            return
        num_groups = len(self.group_ids)
        if len(slot_tables) != num_groups:
            raise RuntimeError(
                f"expected {num_groups} slot tables, got {len(slot_tables)}"
            )
        if target_repeats is not None and len(target_repeats) != num_groups:
            raise RuntimeError(
                f"expected {num_groups} target_repeats, got {len(target_repeats)}"
            )
        row_indices = req_pool_indices[:bs]
        prepare_decode_tables(
            slot_tables,
            self.tables,
            self.decode_locs,
            seq_lens[:bs],
            actual_bs=0,
            actual_bs_dev=actual_bs_dev,
            tokens_per_req=tokens_per_req,
            ratios=self._ratios,
            atom_pages_per_block=self._atom_pages,
            pages=self._max_num_pages,
            page_sizes=self.page_sizes_cpu,
            targets=tuple(targets.get(gid) for gid in self.group_ids),
            source_row_indices=(row_indices,) * num_groups,
            source_columns=(max_columns,) * num_groups,
            target_repeats=target_repeats,
        )

    def _fill_torch(
        self, bs: int, actual_bs: int, srcs: Sequence[torch.Tensor]
    ) -> None:
        """CPU reference of the unpack kernel (unit tests); ``actual_bs > 0``
        (``fill`` handles the idle case before dispatching here)."""
        for i, src in enumerate(srcs):
            dst = self.tables[i, :bs]
            max_num_pages = self._max_num_pages[i]
            ratio = self._ratios[i]
            atom_pages = self._atom_pages[i]
            # Only the scheduler blocks whose expansion lands inside the
            # leaf's max_num_pages are read.
            num_blocks = min(src.shape[1], -(-max_num_pages // ratio))
            live = src[:actual_bs, :num_blocks].clamp_min(0)
            if atom_pages != 1:
                offsets = torch.arange(ratio, dtype=live.dtype, device=live.device)
                live = (live.unsqueeze(-1) * atom_pages + offsets).reshape(
                    actual_bs, -1
                )
                live = torch.where(
                    live >= atom_pages, live, torch.zeros_like(live)
                )  # page 0 stays 0 across its ratio slots
            num_pages = min(live.shape[1], max_num_pages)
            dst[:actual_bs, :num_pages].copy_(live[:, :num_pages])
            dst[:actual_bs, num_pages:].zero_()
            dst[actual_bs:bs].zero_()

    def compute_decode_locations(
        self, bs: int, seq_lens: torch.Tensor, tokens_per_req: int
    ) -> None:
        """Refresh ``decode_locs[:, : bs * tokens_per_req]`` from the current
        stack and the live ``seq_lens`` (one launch for every group)."""
        decode_write_locations(
            self.tables,
            self.page_sizes,
            seq_lens,
            self.decode_locs,
            bs,
            tokens_per_req,
            page_sizes_cpu=self.page_sizes_cpu,
        )

    def compute_window_locations(
        self, bs: int, window_starts: torch.Tensor, tokens_per_req: int
    ) -> None:
        """:meth:`compute_decode_locations` of the windows starting at ``window_starts``."""
        window_write_locations(
            self.tables,
            self.page_sizes,
            window_starts,
            self.decode_locs,
            bs,
            tokens_per_req,
            page_sizes_cpu=self.page_sizes_cpu,
        )

    def extend_locations(
        self,
        extend_prefix_lens: torch.Tensor,
        extend_seq_lens: torch.Tensor,
        total_tokens: int,
    ) -> dict[str, torch.Tensor]:
        """Every group's extend write slots over the current stack
        (``group_id -> [total_tokens]``): views of the persistent buffer when the
        span fits it, with the tail zeroed, else fresh tensors."""
        self._extend_total = self._forward_total = total_tokens
        self._decode_tail = None
        if total_tokens <= self.extend_locs.shape[1]:
            out = self.extend_locs[:, :total_tokens]
            self.extend_locs[:, total_tokens:].zero_()
        else:
            out = self.extend_locs.new_empty((len(self.group_ids), total_tokens))
        locs = extend_write_locations(
            self.tables,
            self.page_sizes,
            extend_prefix_lens,
            extend_seq_lens,
            total_tokens,
            out,
            page_sizes_cpu=self.page_sizes_cpu,
        )
        self._extend_span = locs
        return {gid: locs[i] for i, gid in enumerate(self.group_ids)}

    def append_decode_rows(self, first_token: int, count: int) -> None:
        """Place a MIXED round's decode rows, ``decode_locs[:, first:first + count]``
        after its extend span, retaining the tail for padding past the buffer."""
        total = self._extend_total
        self._forward_total = total + count
        tail = self.decode_locs[:, first_token : first_token + count]
        self._decode_tail = tail
        if self._forward_total <= self.extend_locs.shape[1]:
            self.extend_locs[:, total : self._forward_total].copy_(tail)
            self.extend_locs[:, self._forward_total :].zero_()

    def padded_extend_span(self, group_id: str, rows: int) -> torch.Tensor:
        """The forward's rows (the extend span, then a MIXED round's decode rows)
        widened to ``rows`` with the dummy slot 0: a view of the buffer's zero
        tail where the graph-padded forward records it, else a fresh tensor for
        the eager forward wider than the buffer."""
        total = self._forward_total
        if rows < total:
            raise ValueError(f"a span of {total} tokens cannot pad to {rows} rows")
        index = self._index[group_id]
        if rows <= self.extend_locs.shape[1]:
            return self.extend_locs[index, :rows]
        padded = self.extend_locs.new_zeros(rows)
        padded[: self._extend_total] = self._extend_span[index]
        if self._decode_tail is not None:
            padded[self._extend_total : total] = self._decode_tail[index]
        return padded
