# Adapted from SGLang (Apache-2.0).
"""TileLang prepare-indices kernels and launcher for multi-query QSA."""

import tilelang
import torch
from tilelang import language as T
from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.common import (
    _SMEM_ALIGN,
    can_group_blocks,
)
from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.heuristics import (
    get_prepare_configs,
)
from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.op import cached_build

_PREPARE_PASS_CONFIGS = {
    # Barriers are explicit; automatic ThreadSync aborts on counts[] in shared.dyn.
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    # Avoid divergent int64 address legalizer checks on the prefix this kernel builds.
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}


def _mask_fits_shared(topk, block_q, threads, buckets):
    # Use shared memory for masks if it preserves CTA occupancy on PPU1.5.
    capacity = tilelang.cdiv(block_q * topk * 4, _SMEM_ALIGN) * _SMEM_ALIGN // 4
    union_bytes = capacity * 4 + buckets * 8 + 128
    return min(2048 // threads, 256 * 1024 // union_bytes) == min(
        2048 // threads, 256 * 1024 // (union_bytes + capacity * 2)
    )


@tilelang.jit(pass_configs=_PREPARE_PASS_CONFIGS)
def _prepare_indices_kernel(
    topk: int,
    block_q: int = 4,
    threads: int = 256,
    num_union_buckets: int = 256,
    pack_mask: bool = False,
):
    num_queries = T.dynamic("num_queries")
    num_groups = T.dynamic("num_groups")

    assert 1 < block_q <= 16
    assert (
        32 <= threads <= 1024 and threads % 32 == 0
    ), "union threads must be a multiple of 32 in [32, 1024]"
    assert (
        num_union_buckets >= threads and num_union_buckets % threads == 0
    ), "num_union_buckets must be a multiple of threads"
    assert (
        num_union_buckets & (num_union_buckets - 1) == 0
    ), "num_union_buckets must be a power of two"

    entries = block_q * topk
    entry_rounds = tilelang.cdiv(entries, threads)
    buckets_per_thread = num_union_buckets // threads
    bucket_mask = num_union_buckets - 1
    bucket_bits = bucket_mask.bit_length()
    side_mask = not pack_mask
    # Pack query bits above the slot only when they fit in one int32.
    slot_bits = 32 - block_q
    union_warps = threads // 32
    capacity = tilelang.cdiv(block_q * topk * 4, _SMEM_ALIGN) * _SMEM_ALIGN // 4
    output_capacity = tilelang.cdiv(block_q * topk, 32) * 32
    max_queries = (2**31 - 1) // topk
    slot_mask = (1 << slot_bits) - 1

    @T.macro
    def slot_bucket(slot):
        # Mix the page number into low bits while keeping consecutive slots conflict-free.
        hi = T.cast(slot >> bucket_bits, T.uint32)
        mix = T.cast((hi * T.uint32(2654435761)) >> T.uint32(32 - bucket_bits), T.int32)
        return (slot ^ mix) & bucket_mask

    @T.macro
    def block_exclusive_scan(value: T.Ref, scratch, tx):
        warp = tx // 32
        lane = tx % 32
        inclusive = T.alloc_local((1,), T.int32)
        warp_total = T.alloc_local((1,), T.int32)
        inclusive[0] = value
        for step in T.unroll(5):
            delta = 1 << step
            other = T.shfl_up(inclusive[0], delta)
            inclusive[0] = T.if_then_else(
                lane >= delta, inclusive[0] + other, inclusive[0]
            )
        if lane == 31:
            scratch[warp] = inclusive[0]
        T.sync_threads()
        if warp == 0:
            warp_total[0] = T.if_then_else(
                lane < union_warps, scratch[T.min(lane, union_warps - 1)], 0
            )
            for step in T.unroll(5):
                delta = 1 << step
                other = T.shfl_up(warp_total[0], delta)
                warp_total[0] = T.if_then_else(
                    lane >= delta, warp_total[0] + other, warp_total[0]
                )
            if lane < union_warps:
                scratch[lane] = warp_total[0]
        T.sync_threads()
        value = (
            T.if_then_else(warp == 0, 0, scratch[T.max(warp - 1, 0)])
            + inclusive[0]
            - value
        )

    shared_mask = side_mask and _mask_fits_shared(
        topk, block_q, threads, num_union_buckets
    )

    @T.macro
    def compact_buckets(
        union_list, counts, cursors, mask_list, mask_scratch, group, tx
    ):
        value = T.alloc_var(T.int32)
        old = T.alloc_var(T.int32)
        leaders = T.alloc_var(T.int32)
        found = T.alloc_var(T.int32)
        hit_index = T.alloc_var(T.int32)
        merged = T.alloc_var(T.int32)
        bit = T.alloc_var(T.int32)
        for k in T.unroll(buckets_per_thread):
            bucket = tx + k * threads
            start = cursors[bucket] - counts[bucket]
            count = T.alloc_var(T.int32)
            count = counts[bucket]
            leaders = 0
            for x in T.serial(count):
                value = union_list[start + x]
                found = 0
                hit_index = 0
                merged = 0
                if side_mask:
                    # A bucket has one owner. Its compacted prefix never
                    # extends past x, so an unread membership stays intact.
                    bit = (
                        mask_list[start + x]
                        if shared_mask
                        else mask_scratch[group, start + x]
                    )
                    for y in T.serial(leaders):
                        old = union_list[start + y]
                        seen = (
                            mask_list[start + y]
                            if shared_mask
                            else mask_scratch[group, start + y]
                        )
                        hit = (old == value) and ((seen & bit) == 0)
                        found = T.if_then_else(hit, 1, found)
                        hit_index = T.if_then_else(hit, y, hit_index)
                        if hit:
                            if shared_mask:
                                mask_list[start + y] = T.cast(
                                    mask_list[start + y] | bit, T.int16
                                )
                            else:
                                mask_scratch[group, start + y] = T.cast(
                                    mask_scratch[group, start + y] | bit, T.int16
                                )
                            T.loop_break()
                    if found == 0:
                        union_list[start + leaders] = value
                        if shared_mask:
                            mask_list[start + leaders] = T.cast(bit, T.int16)
                        else:
                            mask_scratch[group, start + leaders] = T.cast(bit, T.int16)
                else:
                    for y in T.serial(leaders):
                        old = union_list[start + y]
                        hit = ((old & slot_mask) == (value & slot_mask)) and (
                            ((old & value) >> slot_bits) == 0
                        )
                        found = T.if_then_else(hit, 1, found)
                        hit_index = T.if_then_else(hit, y, hit_index)
                        merged = T.if_then_else(hit, old | value, merged)
                        if hit:
                            T.loop_break()
                    union_list[
                        start + T.if_then_else(found != 0, hit_index, leaders)
                    ] = T.if_then_else(found != 0, merged, value)
                leaders = leaders + 1 - found
            cursors[bucket] = start
            counts[bucket] = leaders

    @T.prim_func
    def _prepare_physical_slots(
        indices: T.Tensor((num_queries, topk), T.int32),
        unioned_slots: T.Tensor((num_groups, output_capacity), T.int32),
        valid_counts: T.Tensor((num_groups,), T.int32),
        num_slots: T.int32,
        unioned_masks: T.Tensor((num_groups, output_capacity), T.int16),
        mask_scratch: T.Tensor((num_groups, output_capacity), T.int16),
    ):
        with T.Kernel(num_groups, threads=threads) as group:
            if pack_mask:
                T.assume(num_slots <= (1 << slot_bits))
            T.assume(num_queries <= max_queries)

            union_list = T.alloc_shared((capacity,), T.int32)
            mask_list = T.alloc_shared((capacity,), T.int16) if shared_mask else None
            counts = T.alloc_shared((num_union_buckets,), T.int32)
            cursors = T.alloc_shared((num_union_buckets,), T.int32)
            scratch = T.alloc_shared((32,), T.int32)
            position = T.alloc_var(T.int32)
            running = T.alloc_var(T.int32)
            staging = T.alloc_local((entry_rounds,), T.int32)
            slot = T.alloc_var(T.int32)
            tx = T.get_thread_binding()
            q_base = group * block_q

            T.fill(counts, 0)
            T.sync_threads()

            for r in T.serial(entry_rounds):
                entry = tx + r * threads
                local_query = entry // topk
                query = q_base + local_query
                if entry < entries and query < num_queries:
                    slot = indices[query, entry % topk]
                else:
                    slot = -1
                if 0 < slot and slot < num_slots:
                    T.atomic_add(counts[slot_bucket(slot)], 1)
                    if side_mask:
                        staging[r] = slot
                    else:
                        staging[r] = slot | (1 << (slot_bits + local_query))
                else:
                    staging[r] = -1
            T.sync_threads()

            running = 0
            for k in T.unroll(buckets_per_thread):
                running = running + counts[tx * buckets_per_thread + k]
            block_exclusive_scan(running, scratch, tx)
            for k in T.unroll(buckets_per_thread):
                cursors[tx * buckets_per_thread + k] = running
                running = running + counts[tx * buckets_per_thread + k]
            T.sync_threads()

            for r in T.serial(entry_rounds):
                packed = staging[r]
                if packed != -1:
                    position = T.atomic_add(
                        cursors[
                            slot_bucket(packed if side_mask else packed & slot_mask)
                        ],
                        1,
                        return_prev=True,
                    )
                    union_list[position] = packed
                    if side_mask:
                        query_bit = T.cast(1 << ((tx + r * threads) // topk), T.int16)
                        if shared_mask:
                            mask_list[position] = query_bit
                        else:
                            mask_scratch[group, position] = query_bit
            T.sync_threads()

            compact_buckets(
                union_list, counts, cursors, mask_list, mask_scratch, group, tx
            )
            T.sync_threads()

            running = 0
            for k in T.unroll(buckets_per_thread):
                running = running + counts[tx * buckets_per_thread + k]
            block_exclusive_scan(running, scratch, tx)
            for k in T.serial(buckets_per_thread):
                bucket = tx * buckets_per_thread + k
                for y in T.serial(counts[bucket]):
                    entry = union_list[cursors[bucket] + y]
                    if side_mask:
                        membership = (
                            mask_list[cursors[bucket] + y]
                            if shared_mask
                            else mask_scratch[group, cursors[bucket] + y]
                        )
                    else:
                        membership = T.cast(
                            T.cast(entry, T.uint32) >> slot_bits, T.int16
                        )
                    unioned_slots[group, running + y] = (
                        entry if side_mask else entry & slot_mask
                    )
                    unioned_masks[group, running + y] = membership
                running = running + counts[bucket]
            total = scratch[union_warps - 1]
            if tx == 0:
                valid_counts[group] = total
            # Zero-pad to an 8-element boundary (16B for int16 masks) so attention
            # always issues 16-byte cp.async without a scalar tail fallback.
            pad_end = ((total + 7) // 8) * 8
            if tx < pad_end - total:
                unioned_slots[group, total + tx] = 1
                unioned_masks[group, total + tx] = T.cast(0, T.int16)

    return _prepare_physical_slots


@tilelang.jit(pass_configs=_PREPARE_PASS_CONFIGS)
def _prepare_block_union(
    topk: int, block_size: int, block_q: int, threads: int, table_size: int
):
    """Group complete physical blocks and retain the visibility of each query."""
    num_queries = T.dynamic("num_queries")
    num_groups = T.dynamic("num_groups")
    entries = topk * block_q
    entry_rounds = tilelang.cdiv(entries, threads)
    input_width = topk * block_size + block_size - 1
    output_capacity = tilelang.cdiv(block_q * input_width, 32) * 32
    rounds = tilelang.cdiv(table_size, threads)

    @T.prim_func
    def prepare(
        indices: T.Tensor((num_queries, input_width), T.int32),
        unioned_slots: T.Tensor((num_groups, output_capacity), T.int32),
        valid_counts: T.Tensor((num_groups,), T.int32),
        num_slots: T.int32,
        unioned_masks: T.Tensor((num_groups, output_capacity), T.int16),
    ):
        with T.Kernel(num_groups, threads=threads) as group:
            block_keys = T.alloc_shared((table_size,), T.int32)
            masks = T.alloc_shared((table_size,), T.int32)
            tx = T.get_thread_binding()
            q_base = group * block_q
            dst = T.alloc_var(T.int32)
            output_count = T.alloc_shared((1,), T.int32)
            if tx == 0:
                output_count[0] = 0
            T.fill(block_keys, 0)
            T.fill(masks, 0)
            T.sync_threads()
            # Tails and noncanonical blocks retain the exact supplied slots,
            # including within-row duplicates and holes at invalid pages.
            for tr in T.unroll(tilelang.cdiv(block_q * (block_size - 1), threads)):
                i = tr * threads + tx
                qi = i // (block_size - 1)
                row = q_base + qi
                if i < block_q * (block_size - 1) and row < num_queries:
                    slot = indices[row, topk * block_size + i % (block_size - 1)]
                    if slot > 0 and slot < num_slots:
                        dst = T.atomic_add(output_count[0], 1, return_prev=True)
                        unioned_slots[group, dst] = slot
                        unioned_masks[group, dst] = T.cast(1 << qi, T.int16)
            for r in T.serial(entry_rounds):
                entry = tx + r * threads
                qi = entry // topk
                row = q_base + qi
                if entry < entries and row < num_queries:
                    first = (entry % topk) * block_size
                    base = indices[row, first]
                    key = base // block_size
                    bit = 1 << qi
                    full = T.alloc_var(T.int32)
                    full = T.cast(
                        base >= block_size
                        and base <= num_slots - block_size
                        and base % block_size == 0,
                        T.int32,
                    )
                    for m in T.unroll(1, block_size):
                        full = full & T.cast(
                            T.cast(indices[row, first + m], T.uint32)
                            == T.cast(base, T.uint32) + m,
                            T.int32,
                        )
                    if full != 0:
                        # A duplicate from the same query needs another entry.
                        # Other queries can share an entry by setting their bit.
                        bucket = T.alloc_var(T.int32)
                        bucket = T.cast(
                            (T.cast(key, T.uint32) * T.uint32(2654435761))
                            >> (32 - (table_size - 1).bit_length()),
                            T.int32,
                        )
                        for probe in T.serial(table_size):
                            old = T.call_extern(
                                T.int32,
                                "atomicCAS",
                                T.address_of(block_keys[bucket]),
                                0,
                                key,
                            )
                            if old == 0 or old == key:
                                prev = T.call_extern(
                                    T.int32,
                                    "atomicOr",
                                    T.address_of(masks[bucket]),
                                    bit,
                                )
                                if (prev & bit) == 0:
                                    T.loop_break()
                            bucket = (bucket + 1) & (table_size - 1)
                    else:
                        for m in T.unroll(block_size):
                            slot = indices[row, first + m]
                            if slot > 0 and slot < num_slots:
                                dst = T.atomic_add(output_count[0], 1, return_prev=True)
                                unioned_slots[group, dst] = slot
                                unioned_masks[group, dst] = T.cast(bit, T.int16)
            T.sync_threads()
            # One warp reservation per dense range yields contiguous output.
            lane = tx % 32
            start = T.alloc_var(T.int32)
            for j in T.unroll(rounds):
                pos = j * threads + tx
                key = T.if_then_else(
                    pos < table_size, block_keys[T.min(pos, table_size - 1)], 0
                )
                live = T.ballot(key != 0)
                if live != 0:
                    start = 0
                    if lane == 0:
                        start = T.atomic_add(
                            output_count[0],
                            T.cast(T.popcount(live), T.int32) * block_size,
                            return_prev=True,
                        )
                    start = T.shfl_sync(start, 0)
                    if key != 0:
                        offset = T.popcount(
                            T.cast(live, T.uint32) & ((T.uint32(1) << lane) - 1)
                        )
                        for m in T.unroll(block_size):
                            dst = start + T.cast(offset, T.int32) * block_size + m
                            unioned_slots[group, dst] = key * block_size + m
                            unioned_masks[group, dst] = T.cast(masks[pos], T.int16)
            T.sync_threads()
            total = output_count[0]
            if tx == 0:
                valid_counts[group] = total
            # Zero-pad to an 8-element boundary (16B for int16 masks) so attention
            # always issues 16-byte cp.async without a scalar tail fallback.
            pad_end = ((total + 7) // 8) * 8
            if tx < pad_end - total:
                unioned_slots[group, total + tx] = 1
                unioned_masks[group, total + tx] = T.cast(0, T.int16)

    return prepare


@cached_build
def _build_block_union(topk, block_size, block_q, threads, table_size):
    return _prepare_block_union(topk, block_size, block_q, threads, table_size)


@cached_build
def _build_indices(width, block_q, threads, buckets, pack_mask):
    kernel = _prepare_indices_kernel(width, block_q, threads, buckets, pack_mask)
    separate_scratch = not pack_mask and not _mask_fits_shared(
        width, block_q, threads, buckets
    )

    def launch(indices, slots, counts, num_slots, masks):
        scratch = torch.empty_like(masks) if separate_scratch else masks
        kernel(indices, slots, counts, num_slots, masks, scratch)

    return launch


def build_prepare(
    indices, num_slots, block_q, batches, prefill_metadata, *, num_queries
):
    """Build the grouped prepare kernel without allocating or launching it."""
    threads, buckets = get_prepare_configs(batches, block_q, num_queries)
    device = indices.device
    if can_group_blocks(prefill_metadata, indices, num_slots):
        block_size = prefill_metadata.block_size
        topk = prefill_metadata.selected_blocks.shape[1]
        # The open-addressed table stores two 32-bit words per bucket.
        table_size = 1 << (2 * block_q * topk - 1).bit_length()
        smem_bytes = torch.cuda.get_device_properties(
            device
        ).shared_memory_per_block_optin
        if table_size * 8 + _SMEM_ALIGN <= smem_bytes:
            return _build_block_union(
                topk, block_size, block_q, threads, table_size, device=device
            )
    pack_mask = num_slots <= 1 << (32 - block_q)
    return _build_indices(
        indices.shape[1], block_q, threads, buckets, pack_mask, device=device
    )


def prepare_slots(indices, num_slots, block_q, batches, prefill_metadata=None):
    """Group physical candidates, retaining each query's visibility mask."""
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.single import (
        compact_single_row,
    )

    queries, width = indices.shape
    groups = tilelang.cdiv(queries, block_q)
    capacity = tilelang.cdiv(block_q * width, 32) * 32
    slots = indices.new_empty((groups, capacity), dtype=torch.int32)
    masks = indices.new_empty((groups, capacity), dtype=torch.int16)
    counts = indices.new_empty(groups, dtype=torch.int32)
    if block_q == 1:
        compact_single_row(indices, slots, counts, num_slots)
    else:
        kernel = build_prepare(
            indices, num_slots, block_q, batches, prefill_metadata, num_queries=queries
        )
        kernel(indices, slots, counts, num_slots, masks)
    return slots, masks, counts
