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

"""A KVP rank's share of a global top-k, selected in one Wave32 launch
straight from every rank's gathered candidate scores."""

from tokenspeed_kernel.ops.communication._iris.pull_exchange import (
    _await_producers,
    _await_pulls,
)
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.sparse_mla import (
    _fp32_to_topk_key,
    _vector_layout,
)


@gluon.jit(do_not_specialize=("rank", "position_stride", "table_stride"))
def direct_pick(
    packed_ptr,
    queries,
    positions,
    local_page_table,
    query_requests,
    slots,
    counts,
    rank,
    ready,
    done,
    state,
    heaps,
    position_stride,
    table_stride,
    WIDTH: gl.constexpr,
    DEGREE: gl.constexpr,
    PAGE: gl.constexpr,
    RADIX_BITS: gl.constexpr,
    REPLICAS: gl.constexpr,
    RANK: gl.constexpr,
    DEFER: gl.constexpr,
):
    # _select_owned_from_gathered_kernel's selection, bit for bit, with fewer
    # block syncs: after a pass's atomics and replica reduce, the bucket
    # counts go to LDS once and every warp scans them itself, so a pass
    # waits on two barriers. Two histograms alternate, each zeroed during
    # the pass before its next use, behind barriers the passes take anyway.
    row = gl.program_id(0)
    NUM_WARPS: gl.constexpr = gl.num_warps()
    LANES: gl.constexpr = 32 * NUM_WARPS
    COLUMNS: gl.constexpr = DEGREE * WIDTH
    ELEMS: gl.constexpr = COLUMNS // LANES
    all_layout: gl.constexpr = _vector_layout(NUM_WARPS, ELEMS)
    rank_layout: gl.constexpr = _vector_layout(NUM_WARPS, WIDTH // LANES)
    BUCKETS: gl.constexpr = 1 << RADIX_BITS
    SLOTS: gl.constexpr = BUCKETS * REPLICAS
    slot_layout: gl.constexpr = _vector_layout(NUM_WARPS, (SLOTS + LANES - 1) // LANES)
    count_layout: gl.constexpr = gl.BlockedLayout(
        [BUCKETS // 32], [32], [NUM_WARPS], [0]
    )
    histogram_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[SLOTS, 1]], [SLOTS], [0]
    )
    histogram_a = gl.allocate_shared_memory(gl.int32, [SLOTS], histogram_layout)
    histogram_b = gl.allocate_shared_memory(gl.int32, [SLOTS], histogram_layout)
    bucket_counts = gl.allocate_shared_memory(
        gl.int32,
        [BUCKETS],
        gl.PaddedSharedLayout.with_identity_for([[BUCKETS, 1]], [BUCKETS], [0]),
    )
    slot_zeros = gl.zeros([SLOTS], gl.int32, layout=slot_layout)
    histogram_a.store(slot_zeros)
    histogram_b.store(slot_zeros)
    column = gl.arange(0, COLUMNS, layout=all_layout)
    gl.static_assert(WIDTH == 2048 and DEGREE == 8 and PAGE == 64)
    WORLD: gl.constexpr = 8
    flags: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    lane = gl.arange(0, LANES, layout=flags)
    peers = lane % 32
    remote = (peers < WORLD) & (peers != RANK) & (lane < 32)
    epoch = gl.load(state) + 1
    _await_producers(ready, heaps, peers, remote, epoch, row, RANK, WORLD)
    off = packed_ptr.to(gl.uint64) - heaps[RANK]
    # Every lane receives the same local indices from all 8 sources.
    # Interleave *sources* inside a candidate, so joins need no inter-lane shuffle.
    # Original source order still applies to ties at the threshold.
    replica = (column // ELEMS) & (REPLICAS - 1)
    source = (column % 8 + RANK) % 8
    Q: gl.constexpr = 1728
    local = gl.arange(0, WIDTH, layout=rank_layout)
    valid = local < Q
    q_idx = row * Q + local
    score_idx = row * WIDTH + local
    rows = gl.num_programs(0)
    chunks = ()
    stored = ()
    for j in gl.static_range(8):
        peer = (RANK + j) % 8
        ptr = gl.multiple_of(
            (heaps[(RANK + j) % 8] + off).to(gl.pointer_type(gl.int32)), 16
        )
        bits = gl.amd.cdna4.buffer_load(ptr, score_idx, cache="")
        chunks += (bits.to(gl.float32, bitcast=True),)
        q_ptr = gl.multiple_of(ptr + rows * WIDTH, 16)
        q = gl.amd.cdna4.buffer_load(q_ptr, q_idx, mask=valid, other=0, cache="")
        if DEFER:
            stored += (q,)
        else:
            dst = gl.multiple_of(queries + peer * rows * Q, 16)
            gl.amd.cdna4.buffer_store(q, dst, q_idx, mask=valid)
    even = gl.join(gl.join(chunks[0], chunks[4]), gl.join(chunks[2], chunks[6]))
    odd = gl.join(gl.join(chunks[1], chunks[5]), gl.join(chunks[3], chunks[7]))
    values = gl.convert_layout(gl.reshape(gl.join(even, odd), [COLUMNS]), all_layout)
    values = gl.where(values == values, values, -float("inf"))
    keys = _fp32_to_topk_key(values)
    ones = gl.full([COLUMNS], 1, gl.int32, layout=all_layout)
    buckets = gl.arange(0, BUCKETS, layout=count_layout)
    prefix = gl.full([], 0, gl.uint32)
    remaining = gl.full([], WIDTH, gl.int32)
    live_count = gl.full([], 0, gl.int32)
    PASSES: gl.constexpr = 32 // RADIX_BITS
    gl.static_assert(RADIX_BITS == 8 and WIDTH == 2048)
    skip_last = gl.full([], False, gl.int1)
    whole = gl.full([], False, gl.int1)
    for pass_index in gl.static_range(PASSES):
        if skip_last:
            prefix = (prefix << RADIX_BITS) | (BUCKETS - 1)
        else:
            if pass_index % 2 == 0:
                histogram = histogram_a
                spare = histogram_b
            else:
                histogram = histogram_b
                spare = histogram_a
            shift = 32 - RADIX_BITS * (pass_index + 1)
            bucket = ((keys >> shift) & (BUCKETS - 1)).to(gl.int32)
            if pass_index == 0:
                counting = values != -float("inf")
            else:
                # Missing scores sort last. Once the first pass caps the
                # target at live_count, they can never displace a live key.
                counting = (keys >> (shift + RADIX_BITS)) == prefix
            histogram.atomic_scatter_add(
                ones, bucket * REPLICAS + replica, axis=0, mask=counting
            )
            counted = gl.sum(
                histogram.load(slot_layout).reshape([BUCKETS, REPLICAS]), axis=1
            )
            if pass_index >= 1 and pass_index + 1 < PASSES:
                spare.store(slot_zeros)
            bucket_counts.store(counted)
            counted = bucket_counts.load(count_layout)
            if pass_index == 0:
                live_count = gl.sum(counted, axis=0)
                remaining = gl.minimum(live_count, WIDTH)
            cumulative = gl.cumsum(counted, 0)
            before = cumulative - counted
            chosen = (before < remaining) & (cumulative >= remaining)
            # Only one bucket wins. Its 8-bit digit and 11-bit preceding
            # count leave a flag for whether the whole bucket fits.
            packed = buckets.to(gl.uint32) | (before.to(gl.uint32) << RADIX_BITS)
            complete = cumulative == remaining
            packed = packed | (complete.to(gl.uint32) << 24)
            picked = gl.sum(gl.where(chosen, packed, 0), axis=0)
            prefix = (prefix << RADIX_BITS) | (picked & (BUCKETS - 1))
            remaining -= ((picked >> RADIX_BITS) & 0xFFFF).to(gl.int32)
            whole = (picked >> 24) != 0
            if pass_index == PASSES - 2:
                # A complete prefix includes every suffix. Keep the last
                # pass near signed zero, where FP comparisons equate two keys.
                skip_last = whole & (prefix != 0x7FFFFF) & (prefix != 0x800000)
    threshold = gl.where(prefix < 0x80000000, prefix ^ 0x7FFFFFFF, prefix).to(
        gl.float32, bitcast=True
    )
    threshold = gl.where(live_count > 0, threshold, float("inf"))

    own = gl.where(chunks[0] == chunks[0], chunks[0], -float("inf"))
    own_live = own != -float("inf")
    if whole & (threshold != 0.0):
        keep = (own >= threshold) & own_live
    else:
        # Compute rank precedence in ordered-key space. Both signed
        # zeros precede or follow together when the numerical cutoff is zero.
        first = gl.where(threshold == 0.0, 0x7FFFFFFF, prefix).to(gl.uint32)
        last = gl.where(threshold == 0.0, 0x80000000, prefix).to(gl.uint32)
        # Earlier ranks win ties. The exclusive bound also works when
        # there are no live keys and the prefix is zero.
        limit = gl.where(source < rank, last + 1, first)
        used = gl.sum((keys < limit).to(gl.int32), axis=0)
        quota = WIDTH - used
        own_tie = (own == threshold) & own_live
        keep = (own > threshold) & own_live
        ordinal = gl.cumsum(own_tie.to(gl.int32), 0)
        keep = keep | (own_tie & (ordinal <= quota))
    position = gl.load(
        positions + row.to(gl.int64) * position_stride + local, mask=keep, other=0
    )
    request = gl.load(query_requests + row).to(gl.int64)
    page = gl.load(
        local_page_table + request * table_stride + position // PAGE,
        mask=keep,
        other=-1,
    )
    keep = keep & (page >= 0)
    slot = gl.cumsum(keep.to(gl.int32), 0) - 1
    gl.store(
        slots + row.to(gl.int64) * WIDTH + slot,
        page * PAGE + position % PAGE,
        mask=keep,
    )
    count = gl.sum(keep.to(gl.int32), axis=0)
    gl.store(
        slots + row.to(gl.int64) * WIDTH + local,
        gl.full([WIDTH], -1, gl.int32, layout=rank_layout),
        mask=local >= count,
    )
    gl.store(counts + row, count)
    if DEFER:
        for k in gl.static_range(8):
            target = gl.multiple_of(queries + ((RANK + k) % 8) * rows * Q, 16)
            gl.amd.cdna4.buffer_store(stored[k], target, q_idx, mask=valid)

    gl.barrier()
    _await_pulls(state, done, heaps, peers, remote, epoch, RANK, WORLD)


def pick_after_ready(a, rank, scores, rider, positions, table, requests, out, lens):
    import torch

    n = scores.shape[0]
    assert 24 <= n <= 288 and n % 6 == 0 and rank in range(8)
    assert (
        a.peers.rank == rank
        and a.peers.world_size == 8
        and len(set(a.peers.addresses)) == 8
    )
    assert a._arch.peer_payload_load == "" and a.max_bytes >= n * 15104
    assert a.buffer.dtype == torch.int32 and a.buffer.is_contiguous()
    assert a.buffer.data_ptr() % 64 == 0 and scores.data_ptr() == a.buffer.data_ptr()
    assert (
        scores.shape == (n, 2048)
        and scores.dtype == torch.float32
        and scores.is_contiguous()
    )
    assert (
        rider.shape == (n, 6912)
        and rider.dtype == torch.uint8
        and rider.is_contiguous()
    )
    assert table.ndim == 2 and table.stride(1) == 1 and table.shape[1] >= 1
    assert out.shape == positions.shape == (n, 2048) and positions.stride(1) == 1
    assert lens.shape == requests.shape == (n,)
    assert all(t.dtype == torch.int32 for t in (positions, table, requests, out, lens))
    assert all(
        t.is_contiguous() for t in (requests, out, lens, a.ready, a.state, a.done)
    )
    assert all(
        t.device == a.buffer.device
        for t in (
            scores,
            rider,
            positions,
            table,
            requests,
            out,
            lens,
            a.ready,
            a.state,
            a.done,
        )
    )
    # Same byte layout as the input to both original score gather variants.
    local_query = a.buffer[n * 2048 : n * 3776].view(torch.uint8).view(n, 6912)
    if rider.data_ptr() != local_query.data_ptr():
        local_query.copy_(rider)
    gathered = rider.new_empty((8, n, 6912))
    assert gathered.is_contiguous() and gathered.data_ptr() % 64 == 0
    direct_pick[(n,)](
        a.buffer,
        gathered.view(torch.int32).view(-1),
        positions,
        table,
        requests,
        out,
        lens,
        rank,
        a.ready,
        a.done,
        a.state,
        a.peers.addresses,
        positions.stride(0),
        table.stride(0),
        WIDTH=2048,
        DEGREE=8,
        PAGE=64,
        RADIX_BITS=8,
        REPLICAS=32,
        RANK=rank,
        DEFER=n <= 256,
        num_warps=32 if n <= 256 else 16,
        waves_per_eu=0 if n <= 256 else 8,
    )
    return out, lens, gathered
