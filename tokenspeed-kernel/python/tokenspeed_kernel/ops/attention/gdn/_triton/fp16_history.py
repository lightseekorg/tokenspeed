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


"""Prepare and publish FlashInfer FP16 history with BF16 checkpoints."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import current_platform


@triton.jit(
    do_not_specialize=["rows", "page_table_stride", "source_stride"],
    # A single-layer publish passes these tables from an odd 8-byte offset.
    do_not_specialize_on_alignment=["addresses", "page_strides", "group_indices"],
)
def _publish_fp16_history(
    state,
    keys,
    updates,
    gates,
    lengths,
    bases,
    slots,
    pages,
    addresses,
    page_strides,
    group_indices,
    selected,
    length_stride,
    gathered,
    rows,
    slot_capacity,
    layers,
    page_table_stride,
    source_pages,
    source_stride,
    H: tl.constexpr,
    HV: tl.constexpr,
    D: tl.constexpr,
    RING: tl.constexpr,
    WINDOW: tl.constexpr,
    BV: tl.constexpr,
):
    # One owner per (row, layer, value head), including the zero-history copy.
    owner = tl.program_id(0).to(tl.int64)
    selected_count = rows if selected is None else tl.load(selected + rows)
    while owner < selected_count.to(tl.int64) * layers * HV:
        head = owner % HV
        layer = owner // HV % layers
        row = owner // (HV * layers)
        if selected is not None:
            row = tl.load(selected + row).to(tl.int64)
        slot = tl.load(slots + row).to(tl.int64)
        group = tl.load(group_indices + layer).to(tl.int64)
        page = tl.load(pages + group * page_table_stride + row).to(tl.int64)
        src = page
        if source_pages is not None:
            src = tl.load(source_pages + group * source_stride + row).to(tl.int64)
        if (slot >= 0) & (page > 0) & (src > 0):
            plane = (layer * slot_capacity + slot) * HV + head
            if state is None:
                # On stop, the same CTA loads and publishes each strip in
                # place. Prefill and retraction can name a different source.
                private = tl.load(addresses + layer).to(tl.pointer_type(tl.float16))
                private += (
                    src * tl.load(page_strides + layer).to(tl.int64) + head * D * D
                )
            else:
                private = state + plane * D * D
            if gathered is None:
                dst = tl.load(addresses + layer).to(tl.pointer_type(tl.bfloat16))
                dst += page * tl.load(page_strides + layer).to(tl.int64) + head * D * D
            else:
                dst = gathered + (row * HV + head) * D * D
            k = tl.arange(0, D)
            count = tl.load(lengths + slot * length_stride)
            if count > 0:
                base = tl.load(bases + slot)
                t = tl.arange(0, WINDOW)
                ring = (base + t) & (RING - 1)
                g = gates + plane * RING
                last = tl.load(g + ((base + count - 1) & (RING - 1)))
                z = tl.load(g + ring, t < count, other=0.0)
                weight = tl.where(t < count, tl.exp(last - z), 0.0)
                key = (
                    keys
                    + ((layer * slot_capacity + slot) * H + head // (HV // H))
                    * RING
                    * D
                )
                key_tile = tl.load(
                    key + ring[:, None] * D + k[None, :], t[:, None] < count, other=0.0
                ).to(tl.float16)
                for strip in tl.static_range(D // BV):
                    v = strip * BV + tl.arange(0, BV)
                    offset = v[:, None] * D + k[None, :]
                    u = tl.load(
                        updates + plane * RING * D + ring[None, :] * D + v[:, None],
                        t[None, :] < count,
                        other=0.0,
                    )
                    delta = tl.dot(
                        (u.to(tl.float32) * weight[None, :]).to(tl.float16), key_tile
                    )
                    value = tl.fma(
                        tl.exp(last), tl.load(private + offset).to(tl.float32), delta
                    )
                    # Preserve the FP16 checkpoint rounding before exposing BF16 pages.
                    tl.store(dst + offset, value.to(tl.float16).to(tl.bfloat16))
            else:
                for strip in tl.static_range(D // BV):
                    v = strip * BV + tl.arange(0, BV)
                    offset = v[:, None] * D + k[None, :]
                    tl.store(dst + offset, tl.load(private + offset).to(tl.bfloat16))
        owner += tl.num_programs(0)


def publish_fp16_history(
    state: torch.Tensor | None,
    keys: torch.Tensor,
    updates: torch.Tensor,
    gates: torch.Tensor,
    *,
    lengths: torch.Tensor,
    bases: torch.Tensor,
    slots: torch.Tensor,
    pages: torch.Tensor,
    state_addresses: torch.Tensor,
    state_row_strides: torch.Tensor,
    group_indices: torch.Tensor,
    selected: torch.Tensor | None = None,
    gathered: torch.Tensor | None = None,
    source_pages: torch.Tensor | None = None,
) -> None:
    """Fold the specified execution slots into their public BF16 pages in place.

    Private tensors are dense, layer-major FI buffers (FP16 state and updates,
    BF16 keys, FP32 cumulative log decays). State is [L, S, HV, V, K]; history
    uses [L, S, H or HV, 32] with a trailing K or V for keys or updates.
    Per-slot lengths (0..16) and bases describe accepted history. For each
    layer, pages[group_indices[layer], row] names a distinct writable page at
    state_addresses[layer] with its element stride. Negative slots and page
    IDs <= 0 are skipped. The private tensors and the cursors are read only.

    Args:
        source_pages: With state=None, FP16 bases live in the exclusive
            pages. Supply the previous page table if the destination changed.
        selected: Optional INT32 row list with its count at index
            ``slots.numel()``. Only the listed rows are published; None
            publishes every row.
        gathered: Optional contiguous FP32 ``[rows, HV, V, K]`` destination
            for a single layer. When given, each published row's folded
            state overwrites its row here and the public pages are not
            written.
    """
    layers, capacity, hv, _, v = updates.shape
    h, _, k = keys.shape[2:]
    if source_pages is not None and (
        state is not None
        or source_pages.shape != pages.shape
        or source_pages.stride(1) != 1
        or source_pages.device != keys.device
        or source_pages.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("expected a matching source page table for paged state")
    if k != 128 or v != 128 or not h or hv % h:
        raise ValueError(
            "FlashInfer Rubin history requires K=V=128 and grouped value heads"
        )
    expected = (
        (keys, (layers, capacity, h, 32, k), torch.bfloat16),
        (updates, (layers, capacity, hv, 32, v), torch.float16),
        (gates, (layers, capacity, hv, 32), torch.float32),
        (lengths, (capacity,), torch.int32),
        (bases, (capacity,), torch.int32),
        (state_addresses, (layers,), torch.uint64),
        (state_row_strides, (layers,), torch.int64),
        (group_indices, (layers,), torch.int64),
    )
    if state is not None:
        expected += ((state, (layers, capacity, hv, v, k), torch.float16),)
    for tensor, shape, dtype in expected:
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or (tensor is not lengths and not tensor.is_contiguous())
            or tensor.device != keys.device
        ):
            raise ValueError(f"expected dense {shape} {dtype} on {keys.device}")
    if (
        slots.ndim != 1
        or slots.dtype not in (torch.int32, torch.int64)
        or not slots.is_contiguous()
        or pages.ndim != 2
        or pages.shape[1] != slots.numel()
        or pages.stride(1) != 1
        or pages.dtype != torch.int32
        or slots.device != keys.device
        or pages.device != keys.device
    ):
        raise ValueError(
            "expected device slots and a group-major int32 page table for those rows"
        )
    if gathered is not None and (
        layers != 1
        or gathered.shape != (slots.numel(), hv, v, k)
        or gathered.dtype != torch.float32
        or not gathered.is_contiguous()
        or gathered.device != keys.device
    ):
        raise ValueError("prefill requires a contiguous FP32 initial state per row")
    if slots.numel() and layers:
        _publish_fp16_history[
            (min(layers * slots.numel() * hv, 2 * current_platform().sm_count),)
        ](
            state,
            keys,
            updates,
            gates,
            lengths,
            bases,
            slots,
            pages,
            state_addresses,
            state_row_strides,
            group_indices,
            selected,
            lengths.stride(0),
            gathered,
            slots.numel(),
            capacity,
            layers,
            pages.stride(0),
            source_pages,
            source_pages.stride(0) if source_pages is not None else 0,
            h,
            hv,
            k,
            32,
            16,
            32,
            num_warps=4,
        )


@triton.jit(do_not_specialize=["batch", "live", "page_stride", "read_stride"])
def _prepare_rows(
    slots,
    slot_state,
    bases,
    fi_slots,
    lengths,
    starts,
    heads,
    selected,
    pages,
    reads,
    read_stride,
    batch,
    live,
    capacity,
    page_stride,
    packed,
    PAGE_BITS: tl.constexpr,
    GROUPS: tl.constexpr,
    TILE: tl.constexpr,
):
    count = tl.full((), 0, tl.int32)
    for first in range(tl.cdiv(batch, TILE)):
        row = first.to(tl.int64) * TILE + tl.arange(0, TILE)
        slot = tl.load(slots + row, row < live, 0).to(tl.int64)
        owned = (row < live) & (slot > 0) & (slot < capacity - 1)
        valid = tl.full((TILE,), False, tl.int1)
        moved = tl.full((TILE,), False, tl.int1)
        for group in tl.static_range(GROUPS):
            dest = tl.load(pages + group * page_stride + row, row < live, 0)
            valid |= dest > 0
            if reads is not None:
                moved |= dest != tl.load(
                    reads + group * read_stride + row, row < live, 0
                )
        owned &= valid
        head = tl.load(slot_state + slot * 2 + 1, owned, 0)
        active = owned & (head > 0)
        tl.store(fi_slots + row, tl.where(owned, slot, -1), row < batch)
        if packed is not None:
            tl.static_assert(GROUPS == 1)
            page = tl.load(pages + row, owned, 0)
            index = (slot.to(tl.int32) << PAGE_BITS) | page
            tl.store(packed + row, tl.where(owned, index, -1), row < batch)
        tl.store(heads + row, head, row < batch)
        tl.store(lengths + row, tl.load(slot_state + slot * 2, active, 0), row < batch)
        tl.store(starts + row, tl.load(bases + slot, active, 0), row < batch)
        seed = owned & (~active | moved)
        prefix = tl.cumsum(seed.to(tl.int32))
        tl.store(selected + (count + prefix - 1).to(tl.int64), row, seed)
        count += tl.sum(seed.to(tl.int32), 0)
    tl.store(selected + batch, count)


@triton.jit(do_not_specialize=["batch", "page_stride", "write_stride"])
def _seed_base(
    selected,
    slots,
    pages,
    addresses,
    strides,
    groups,
    private,
    heads,
    writes,
    write_stride,
    batch,
    capacity,
    page_stride,
    L: tl.constexpr,
    HV: tl.constexpr,
    D: tl.constexpr,
    TILE: tl.constexpr,
):
    count = tl.load(selected + batch).to(tl.int64)
    tl.static_assert(D * D % TILE == 0)
    tiles: tl.constexpr = HV * D * D // TILE
    for work in tl.range(
        tl.program_id(0).to(tl.int64), count * L * tiles, tl.num_programs(0)
    ):
        row = tl.load(selected + work // (L * tiles)).to(tl.int64)
        layer = work // tiles % L
        slot = tl.load(slots + row).to(tl.int64)
        group = tl.load(groups + layer).to(tl.int64)
        page = tl.load(pages + group * page_stride + row).to(tl.int64)
        addr = tl.load(addresses + layer).to(tl.pointer_type(tl.bfloat16))
        off = work % tiles * TILE + tl.arange(0, TILE)
        value = tl.load(addr + page * tl.load(strides + layer) + off, page > 0, 0.0)
        if private is None:
            dest = tl.load(writes + group * write_stride + row).to(tl.int64)
            base = addr.to(tl.pointer_type(tl.float16)) + dest * tl.load(
                strides + layer
            )
            # Fresh pages contain BF16 checkpoints. A moving active row
            # already holds FP16 bits and must not round a second time.
            active = tl.load(heads + row) > 0
            seed = tl.where(
                active, value.to(tl.float16, bitcast=True), value.to(tl.float16)
            )
            tl.store(base + off, seed, dest > 0)
        else:
            tl.store(private + (layer * capacity + slot) * HV * D * D + off, value)


@triton.jit(
    do_not_specialize=["batch"],
    # A mixed forward passes these as slices that start after its prefill rows.
    do_not_specialize_on_alignment=["requests", "accepted"],
)
def _accept_rows(
    fi_slots,
    requests,
    accepted,
    stopped,
    lengths,
    starts,
    heads,
    slot_state,
    bases,
    selected,
    batch,
    T: tl.constexpr,
    TAPS: tl.constexpr,
    FLUSH: tl.constexpr,
    TILE: tl.constexpr,
):
    count = tl.full((), 0, tl.int32)
    for first in range(tl.cdiv(batch, TILE)):
        row = first.to(tl.int64) * TILE + tl.arange(0, TILE)
        slot = tl.load(fi_slots + row, row < batch, -1).to(tl.int64)
        valid = slot > 0
        request = tl.load(requests + row, valid, 0).to(tl.int64)
        ended = valid & tl.load(stopped + request, valid, False)
        keep = tl.maximum(1, tl.minimum(T, tl.load(accepted + row, valid, 0)))
        prev = tl.load(lengths + row, valid, 0)
        base = tl.load(starts + row, valid, 0)
        head = tl.load(heads + row, valid, 0)
        head = (tl.where(head > 0, head - 1, TAPS) + keep) % (T + TAPS) + 1
        tl.store(heads + row, head, valid)
        tl.store(slot_state + slot * 2, tl.where(prev >= FLUSH, 0, prev) + keep, valid)
        tl.store(slot_state + slot * 2 + 1, tl.where(ended, 0, head), valid)
        tl.store(bases + slot, (base + tl.where(prev >= FLUSH, prev, 0)) % 32, valid)
        prefix = tl.cumsum(ended.to(tl.int32))
        tl.store(selected + (count + prefix - 1).to(tl.int64), row, ended)
        count += tl.sum(ended.to(tl.int32), 0)
    tl.store(selected + batch, count)


def prepare_fp16_history(
    slots: torch.Tensor,
    slot_state: torch.Tensor,
    bases: torch.Tensor,
    fi_slots: torch.Tensor,
    lengths: torch.Tensor,
    starts: torch.Tensor,
    heads: torch.Tensor,
    selected: torch.Tensor,
    reads: torch.Tensor,
    writes: torch.Tensor,
    addresses: torch.Tensor,
    strides: torch.Tensor,
    groups: torch.Tensor,
    private: torch.Tensor | None,
    live: int,
    *,
    paged_shape: tuple[int, int, int] | None = None,
    packed_rows: tuple[torch.Tensor, int] | None = None,
) -> None:
    """Prepare the rows of a verify round and seed fresh or moving bases.

    A row is live when it precedes ``live``, its execution slot is neither
    the null slot 0 nor the last, padding slot, and it has a positive write
    page in some group. Every other row is padding.

    Args:
        slots: INT64 or INT32 ``[B]`` execution slot of each batch row.
        slot_state: INT32 ``[S, 2]`` accepted history length and encoded
            convolution ring head per execution slot. Read only.
        bases: INT32 ``[S]`` ring index of each slot's first history entry.
            Read only.
        fi_slots: INT32 ``[>= B]`` output: the slot of each live row and -1
            for padding.
        lengths: INT32 ``[>= B]`` output: each row's history length, 0 for
            padding and for a slot without a ring head.
        starts: INT32 ``[>= B]`` output: each row's history base, likewise 0.
        heads: INT32 ``[>= B]`` output: each row's encoded ring head, 0 for
            padding.
        selected: INT32 ``[>= B + 1]`` output: the live rows whose slot has no
            ring head or whose FP16 page moved, with their count at index ``B``.
        reads: INT32 group-major ``[groups, >= B]`` page table that holds
            each row's public checkpoint.
        writes: INT32 page table of the same layout with each row's live
            page.
        addresses: UINT64 ``[L]`` address of each layer's public BF16 state
            pool.
        strides: INT64 ``[L]`` element stride of one page in that pool.
        groups: INT64 ``[L]`` page-table group of each layer.
        private: FP16 ``[L, S, HV, V, K]`` private state. The slots of the
            selected rows are overwritten with their read pages, or with
            zeros when a read page is not positive.
        paged_shape: (HV, K, V) for page-backed bases when private is
            absent. Active rows changing pages are also selected and copied.
        packed_rows: Optional int32 row buffer and number of low page bits.
            Single-group live rows receive (slot << page_bits) | page.
            Padding receives -1. The caller bounds the page pool at startup.
        live: Number of leading rows that belong to requests.
    """
    batch = slots.numel()
    if private is None:
        if paged_shape is None or paged_shape[1:] != (128, 128):
            raise ValueError("expected the paged FP16 state geometry")
        layers, capacity = addresses.numel(), slot_state.shape[0]
        hv, dim, _ = paged_shape
    else:
        layers, capacity, hv, _, dim = private.shape
    packed, bits = (None, 0) if packed_rows is None else packed_rows
    if packed_rows is not None and (
        private is not None
        or writes.size(0) != 1
        or not 1 <= bits <= 30
        or capacity - 2 >= 1 << (31 - bits)
        or packed.ndim != 1
        or packed.numel() < batch
        or packed.dtype != torch.int32
        or not packed.is_contiguous()
        or packed.device != slots.device
    ):
        raise ValueError("invalid single-group packed GDN row buffer or slot width")
    _prepare_rows[(1,)](
        slots,
        slot_state,
        bases,
        fi_slots,
        lengths,
        starts,
        heads,
        selected,
        writes,
        reads if private is None else None,
        reads.stride(0),
        batch,
        live,
        capacity,
        writes.stride(0),
        packed,
        bits,
        writes.size(0),
        128,
    )
    # Copy 32 contiguous rows per tile to amortize the slot and page lookups.
    _seed_base[(2 * current_platform().sm_count,)](
        selected,
        fi_slots,
        reads,
        addresses,
        strides,
        groups,
        private,
        heads,
        writes,
        writes.stride(0),
        batch,
        capacity,
        reads.stride(0),
        layers,
        hv,
        dim,
        32 * dim,
    )


def accept_fp16_history(
    slots: torch.Tensor,
    requests: torch.Tensor,
    accepted: torch.Tensor,
    stopped: torch.Tensor,
    lengths: torch.Tensor,
    starts: torch.Tensor,
    heads: torch.Tensor,
    slot_state: torch.Tensor,
    bases: torch.Tensor,
    selected: torch.Tensor,
    width: int,
    taps: int,
    flush_min: int,
) -> None:
    """Advance each prepared row's slot by its accepted prefix.

    A row keeps ``clamp(accepted, 1, width)`` candidates. When its prepared
    length had reached ``flush_min``, verify folded that history into the
    private state, so the slot's base advances past it and its length
    restarts at the kept count. Otherwise the kept count extends the length.
    The convolution ring head advances by the kept count around the
    ``width + taps`` ring.

    Args:
        slots: INT32 ``[>= B]`` prepared slot of each row. Rows with a slot
            <= 0 are left untouched.
        requests: Integer ``[B]`` request slot of each row, indexing
            ``stopped``.
        accepted: INT32 ``[B]`` accepted candidates per row. Its length sets
            the number of rows.
        stopped: Boolean stop flag per request slot.
        lengths: INT32 ``[>= B]`` prepared history lengths. Read only.
        starts: INT32 ``[>= B]`` prepared history bases. Read only.
        heads: INT32 ``[>= B]`` prepared encoded ring heads, advanced in
            place.
        slot_state: INT32 ``[S, 2]`` per-slot table. Receives the new length
            and the advanced head, or head 0 for a stopped request.
        bases: INT32 ``[S]`` per-slot history bases, advanced modulo the 32
            ring entries.
        selected: INT32 ``[>= B + 1]`` output: the rows of stopped requests,
            with their count at index ``B``.
        width: Candidates per verify round.
        taps: Convolution taps kept ahead of the candidates in the ring.
        flush_min: History length from which verify flushes a row.
    """
    _accept_rows[(1,)](
        slots,
        requests,
        accepted,
        stopped,
        lengths,
        starts,
        heads,
        slot_state,
        bases,
        selected,
        accepted.numel(),
        width,
        taps,
        flush_min,
        128,
    )
