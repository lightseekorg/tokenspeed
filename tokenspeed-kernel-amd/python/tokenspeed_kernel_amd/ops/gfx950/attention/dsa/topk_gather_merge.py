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


"""A KVP rank's share of a global top-k from every rank's local candidate
scores, in one launch that exchanges only the scores near the cut.

See the "gfx950 KVP decode top-k gather-merge" section of ``ops/README.md``.
"""

import torch
from tokenspeed_kernel_amd._triton import gl, gluon

_NUM_WARPS = 8
TOPK = 2048
_HEADER_WORDS = 4
# A source's words: its packet (header, then the keys it pushes ahead of the
# cut), its whole row, then its rider; each starts a 64-byte line.
_KEY_WORDS = 64 * _NUM_WARPS + TOPK
_HEADER = gl.constexpr(_HEADER_WORDS)
_TOPK = gl.constexpr(TOPK)
# A dead candidate's key: above every live key, never an empty word.
_DEAD = gl.constexpr(0xFFFFFFFF)
# Above every live key: the threshold that keeps every live candidate.
_KEEP_ALL = gl.constexpr(0xFFFFFFFE)
# A packet's 64-byte lines: its header, then the keys pushed ahead of the cut.
_PACKET_LINE_COUNT = 24
_PACKET_LINES = gl.constexpr(_PACKET_LINE_COUNT)
# Past 64 rows, row r pushes r times this many ticks of the 100 MHz realtime
# clock after it is ready, so that the rows' packets do not land at once.
_STAGGER_TICKS = gl.constexpr(2)
MAX_ROWS = 512


def rider_capacity(rider_bytes: int) -> int:
    """Int32 words a mailbox holds per row and rank for riders of up to
    ``rider_bytes``, in whole 64-byte lines."""
    return -(-rider_bytes // 64) * 16


def mailbox_words(max_rows: int, ranks: int, rider_bytes: int) -> int:
    """Int32 words of one rank's mailbox: two stages of every row's pushes
    from every rank, riders of up to ``rider_bytes`` included."""
    words = 2 * max_rows * ranks * (_KEY_WORDS + rider_capacity(rider_bytes))
    # The kernel's mailbox offsets are int32 words, and buffer offsets 32-bit
    # byte offsets.
    if 4 * words >= 2**31:
        raise ValueError("a top-k gather-merge mailbox must be smaller than 2 GiB")
    return words


def topk_gather_merge_supported(*, ranks: int, rows: int, topk: int) -> bool:
    """Whether :func:`launch_gluon_dsa_topk_gather_merge_gfx950` serves ``ranks``
    ranks' ``rows`` rows of ``topk`` local candidates. Host values only."""
    return (
        2 <= ranks <= 8
        and ranks & (ranks - 1) == 0
        and topk == TOPK
        and (0 < rows <= MAX_ROWS)
    )


@gluon.jit
def _any_lane(flags):
    # One v_cmp per subgroup; the memory clobber keeps polling loads in the loop.
    mask = gl.inline_asm(
        "v_cmp_ne_u32_e64 $0, 0, $1",
        "=s,v,~{memory}",
        [flags],
        gl.int64,
        is_pure=False,
    )
    return mask != 0


@gluon.jit
def _score_keys(values):
    """Keys ordering larger scores first, both zeros alike; dead candidates
    (NaN, ``-inf``) take ``_DEAD``."""
    bits = values.to(gl.uint32, bitcast=True)
    bits = gl.where(bits == 0x80000000, 0, bits)
    keys = bits ^ gl.where((bits & 0x80000000) != 0, 0, 0x7FFFFFFF)
    live = (values == values) & (values != -float("inf"))
    return gl.where(live, keys, _DEAD)


@gluon.jit
def _rung(keys, best):
    """Buckets of each key's distance past ``best``, in order: below 128 the
    distance itself, else 64 an octave by the six bits after its leading one.
    Bucket ``r`` of 128 or more holds the ``1 << (r // 64 - 1)`` distances
    from ``(64 + r % 64) << (r // 64 - 1)``."""
    gap = keys - best
    octave = 31 - gl.extra.libdevice.clz(gap.to(gl.int32, bitcast=True))
    lead = (gap >> gl.maximum(octave - 6, 0).to(gl.uint32)).to(gl.int32)
    return gl.where(gap < 128, gap.to(gl.int32), ((octave - 5) << 6) + (lead & 63))


@gluon.jit
def _sum_min(a_sum, a_min, b_sum, b_min):
    return a_sum + b_sum, gl.minimum(a_min, b_min)


@gluon.jit
def _min_sum(a_min, a_sum, b_min, b_sum):
    return gl.minimum(a_min, b_min), a_sum + b_sum


@gluon.jit
def _min_min(a_first, a_second, b_first, b_second):
    return gl.minimum(a_first, b_first), gl.minimum(a_second, b_second)


@gluon.jit
def _select_bucket(buckets, match, histogram, pick, remaining, ZEROED: gl.constexpr):
    """The bucket (of 2048) holding the ``remaining``-th smallest of
    ``buckets`` where ``match``, and how many matching precede it: counted in
    ``histogram`` and handed to every subgroup through the word ``pick``,
    both already zero when ``ZEROED``."""
    NUM_WARPS: gl.constexpr = gl.num_warps()
    histogram_layout: gl.constexpr = gl.BlockedLayout(
        [2048 // (64 * NUM_WARPS)], [64], [NUM_WARPS], [0]
    )
    word_layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    index = gl.arange(0, 2048, layout=histogram_layout)
    if not ZEROED:
        histogram.store(gl.zeros([2048], gl.int32, layout=histogram_layout))
        pick.store(gl.zeros([1], gl.int32, layout=word_layout))
    histogram.atomic_scatter_add(
        (buckets == buckets).to(gl.int32), buckets, axis=0, mask=match
    )
    counted = histogram.load(histogram_layout)
    cumulative = gl.cumsum(counted, 0)
    before = cumulative - counted
    chosen = (before < remaining) & (cumulative >= remaining)
    pick.atomic_scatter_or(index | (before << 12), index * 0, axis=0, mask=chosen)
    gl.barrier()
    picked = gl.max(pick.load(word_layout), axis=0)
    return picked & 0xFFF, picked >> 12


@gluon.jit
def _kth_key_exact(keys, histogram, pick, ORDER: gl.constexpr):
    """The ``ORDER``-th smallest of the live ``keys``, with at least that many
    live: radix passes of 11, 11 and 10 bits."""
    prefix = gl.full([], 0, gl.uint32)
    remaining = gl.full([], ORDER, gl.int32)
    for pass_index in gl.static_range(3):
        radix_bits = 11
        shift = 21
        if pass_index == 1:
            shift = 10
        elif pass_index == 2:
            radix_bits = 10
            shift = 0
        match = keys != _DEAD
        if pass_index != 0:
            match = match & ((keys >> (shift + radix_bits)) == prefix)
        bucket, below = _select_bucket(
            ((keys >> shift) & ((1 << radix_bits) - 1)).to(gl.int32),
            match,
            histogram,
            pick,
            remaining,
            ZEROED=False,
        )
        prefix = (prefix << radix_bits) | bucket.to(gl.uint32)
        remaining -= below
    return prefix


@gluon.jit
def _kth_key(keys, best, histograms, picks, ORDER: gl.constexpr):
    """The ``ORDER``-th smallest of the live ``keys`` (at least that many,
    none below ``best``): its bucket of distances past ``best``, then the
    distance past that bucket's first, exactly, in up to two passes when the
    bucket spans at most 22 bits. ``histograms`` and ``picks`` are zero."""
    live = keys != _DEAD
    rungs = _rung(keys, best)
    rung, below = _select_bucket(
        rungs, live, histograms[0], picks.slice(0, 1), ORDER, ZEROED=True
    )
    width = gl.maximum((rung >> 6) - 1, 0)
    lead = gl.where(rung < 128, rung, 64 + (rung & 63))
    low = best + (lead.to(gl.uint32) << width.to(gl.uint32))
    shift = gl.maximum(width - 11, 0)
    if shift > 11:
        threshold = _kth_key_exact(keys, histograms[1], picks.slice(1, 1), ORDER)
    else:
        inside = live & (rungs == rung)
        offsets = keys - low
        tops = (offsets >> shift.to(gl.uint32)).to(gl.int32)
        top, before = _select_bucket(
            tops, inside, histograms[1], picks.slice(1, 1), ORDER - below, ZEROED=True
        )
        threshold = low + (top.to(gl.uint32) << shift.to(gl.uint32))
        if shift > 0:
            low_bits = (gl.full([], 1, gl.uint32) << shift.to(gl.uint32)) - 1
            bottom, _ = _select_bucket(
                (offsets & low_bits).to(gl.int32),
                inside & (tops == top),
                histograms[2],
                picks.slice(2, 1),
                ORDER - below - before,
                ZEROED=True,
            )
            threshold += bottom.to(gl.uint32)
    return threshold


@gluon.jit
def _poll(mailbox, offsets, ROUNDS: gl.constexpr, mask):
    """The words at ``offsets`` (one a lane in each of ``ROUNDS`` rounds),
    once none is empty."""
    words = gl.zeros_like(offsets)
    waiting = True
    while waiting:
        # Arrived words stay until this rank restores them, so retries
        # reread all.
        words = gl.amd.cdna4.buffer_load(
            mailbox, offsets, mask=mask, other=-1, cache=".cv"
        )
        empty = gl.reshape(
            (words == 0).to(gl.int32), [ROUNDS, offsets.shape[0] // ROUNDS]
        )
        waiting = _any_lane(gl.max(empty, axis=0))
    return words


@gluon.jit
def _realtime(dep, SLEEP: gl.constexpr):
    """The 100 MHz realtime clock, read after ``dep``; after a short sleep
    with ``SLEEP``."""
    if SLEEP:
        now = gl.inline_asm(
            "s_sleep 1\ns_memrealtime $0\ns_waitcnt lgkmcnt(0)",
            "=s,v,~{memory}",
            [dep],
            gl.int64,
            is_pure=False,
        )
    else:
        now = gl.inline_asm(
            "s_memrealtime $0\ns_waitcnt lgkmcnt(0)",
            "=s,v,~{memory}",
            [dep],
            gl.int64,
            is_pure=False,
        )
    return now


@gluon.jit
def topk_gather_merge_row(
    row,
    scores,
    positions,
    local_page_table,
    query_requests,
    slots,
    counts,
    mailbox,
    calls_ptr,
    heaps,
    rider,
    gathered,
    score_stride,
    position_stride,
    table_stride,
    rider_stride,
    RANK: gl.constexpr,
    PAGE: gl.constexpr,
    MAX_ROWS: gl.constexpr,
    RIDER_WORDS: gl.constexpr,
    RIDER_BLOCK: gl.constexpr,
    RIDER_CAPACITY: gl.constexpr,
    SIGNAL_STORE: gl.constexpr,
    WAIT_STORES: gl.constexpr,
):
    """Row ``row`` of :func:`launch_gluon_dsa_topk_gather_merge_gfx950` on rank
    ``RANK`` of ``len(heaps)``, whose mailbox is ``mailbox`` in heap
    ``heaps[RANK]``."""
    DEGREE: gl.constexpr = len(heaps)
    NUM_WARPS: gl.constexpr = gl.num_warps()
    LANES: gl.constexpr = 64 * NUM_WARPS
    WIDTH: gl.constexpr = _TOPK
    CHUNKS: gl.constexpr = WIDTH // LANES
    BLOCK: gl.constexpr = _PACKET_LINES * 16 - _HEADER
    gl.static_assert(BLOCK + _HEADER <= LANES, "a packet fits its lanes")
    RIDER_OFFSET: gl.constexpr = LANES + WIDTH
    SOURCE: gl.constexpr = RIDER_OFFSET + RIDER_CAPACITY
    lane_layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    plane_layout: gl.constexpr = gl.BlockedLayout([CHUNKS], [64], [NUM_WARPS], [0])
    shared_block = gl.allocate_shared_memory(
        gl.int32,
        [LANES],
        gl.PaddedSharedLayout.with_identity_for([[LANES, 1]], [LANES], [0]),
    )
    # Every histogram pass has its own histogram and pick word, zero from the
    # start, so that it counts at once.
    histogram_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[2048, 1]], [2048], [0]
    )
    zeros = gl.zeros(
        [2048],
        gl.int32,
        layout=gl.BlockedLayout([2048 // LANES], [64], [NUM_WARPS], [0]),
    )
    cut_histogram = gl.allocate_shared_memory(gl.int32, [2048], histogram_layout, zeros)
    histograms = (
        gl.allocate_shared_memory(gl.int32, [2048], histogram_layout, zeros),
        gl.allocate_shared_memory(gl.int32, [2048], histogram_layout, zeros),
        gl.allocate_shared_memory(gl.int32, [2048], histogram_layout, zeros),
    )
    picks = gl.allocate_shared_memory(
        gl.int32,
        [4],
        gl.SwizzledSharedLayout(1, 1, 1, [0]),
        gl.zeros([4], gl.int32, layout=lane_layout),
    )

    calls = gl.load(calls_ptr)
    # The int32 count wraps negative; & keeps the parity where % would not.
    base = (calls & 1) * (MAX_ROWS * DEGREE * SOURCE) + row * (DEGREE * SOURCE)
    offset = mailbox.to(gl.uint64) - heaps[RANK]
    peers = ()
    for peer in gl.static_range(DEGREE):
        peers += (gl.multiple_of((heaps[peer] + offset).to(mailbox.dtype), 16),)

    local = gl.arange(0, WIDTH, layout=plane_layout)
    lane = gl.arange(0, LANES, layout=lane_layout)
    sent = base + RANK * SOURCE
    if RIDER_WORDS > 0:
        rider_layout: gl.constexpr = gl.BlockedLayout(
            [RIDER_BLOCK // LANES], [64], [NUM_WARPS], [0]
        )
        words = gl.arange(0, RIDER_BLOCK, layout=rider_layout)
        in_rider = words < RIDER_WORDS
        payload = gl.load(
            rider + row.to(gl.int64) * rider_stride + words, mask=in_rider, other=0
        )
        for peer in gl.static_range(DEGREE):
            gl.amd.cdna4.buffer_store(
                payload,
                peers[peer],
                sent + RIDER_OFFSET + words,
                mask=in_rider,
                cache=SIGNAL_STORE,
            )
    own = _score_keys(
        gl.amd.cdna4.buffer_load(
            ptr=scores + row.to(gl.int64) * score_stride, offsets=local
        )
    )
    own_live = own != _DEAD
    # Dead keys are the largest: the smallest key is the best live one.
    live_count, best = gl.reduce((own_live.to(gl.int32), own), 0, _sum_min)

    # Push the keys in the buckets of distance past the best key before the
    # block-plus-first smallest key's, at most a block, in candidate order;
    # the cut is the smallest key left.
    pushed = own_live
    if live_count > BLOCK:
        rungs = _rung(own, best)
        cut_rung, _ = _select_bucket(
            rungs, own_live, cut_histogram, picks.slice(3, 1), BLOCK + 1, ZEROED=True
        )
        pushed = own_live & (rungs < cut_rung)
    cut, pushed_count = gl.reduce(
        (gl.where(pushed, _DEAD, own), pushed.to(gl.int32)), 0, _min_sum
    )
    order = gl.cumsum(pushed.to(gl.int32), 0) - 1 + _HEADER
    shared_block.store(gl.zeros([LANES], gl.int32, layout=lane_layout))
    shared_block.atomic_scatter_add(
        own.to(gl.int32, bitcast=True), order, axis=0, mask=pushed
    )
    packet = shared_block.load(lane_layout)
    packet = gl.where(lane < pushed_count + _HEADER, packet, -1)
    packet = gl.where(lane == 0, cut.to(gl.int32, bitcast=True), packet)
    packet = gl.where(lane == 1, live_count + 1, packet)
    packet = gl.where(lane == 2, best.to(gl.int32, bitcast=True), packet)
    # The header's last word only signals that it arrived.
    packet = gl.where(lane == 3, -1, packet)
    if RIDER_WORDS > 0:
        # The packet publishes the rider: every subgroup's stores first.
        WAIT_STORES()
        gl.barrier()
    if gl.num_programs(0) > 64:
        now = _realtime(lane, SLEEP=False)
        go = now + row.to(gl.int64) * _STAGGER_TICKS
        while now < go:
            now = _realtime(lane, SLEEP=True)
    for peer in gl.static_range(DEGREE):
        gl.amd.cdna4.buffer_store(
            packet,
            peers[peer],
            sent + lane,
            mask=lane < BLOCK + _HEADER,
            cache=SIGNAL_STORE,
        )

    # This rank's pages, read while the peers' pushes arrive.
    position = gl.load(
        positions + row.to(gl.int64) * position_stride + local,
        mask=own_live,
        other=-1,
    )
    request = gl.load(query_requests + row).to(gl.int64)
    page = gl.load(
        local_page_table + request * table_stride + position // PAGE,
        mask=own_live & (position >= 0),
        other=-1,
    )

    packet_words = gl.arange(0, DEGREE * LANES, layout=lane_layout)
    word = packet_words % LANES
    source = packet_words // LANES
    offsets = base + source * SOURCE + word
    in_packet = word < BLOCK + _HEADER
    received = _poll(mailbox, offsets, DEGREE, in_packet)
    received_keys = received.to(gl.uint32, bitcast=True)

    # Below the lowest cut, every rank pushed all its keys; the ranks' best
    # keys give the overall best.
    complete, overall_best = gl.reduce(
        (
            gl.where(word == 0, received_keys, _DEAD),
            gl.where(word == 2, received_keys, _DEAD),
        ),
        0,
        _min_min,
    )
    keys = gl.where(
        (word >= _HEADER) & (received_keys < complete), received_keys, _DEAD
    )
    # The total live count and the covered keys, packed in one sum.
    tally = gl.sum(
        gl.where(word == 1, received - 1, 0) + ((keys != _DEAD).to(gl.int32) << 16),
        axis=0,
    )
    total = tally & 0xFFFF
    covered = tally >> 16

    threshold = gl.full([], _KEEP_ALL, gl.uint32)
    # Live keys below the threshold, and those at it from ranks before this.
    counted = gl.full([], 0, gl.int32)
    if total > WIDTH:
        if covered >= WIDTH:
            threshold = _kth_key(keys, overall_best, histograms, picks, WIDTH)
            counted = gl.sum(
                (keys < threshold).to(gl.int32)
                + (((keys == threshold) & (source < RANK)).to(gl.int32) << 16),
                axis=0,
            )
        else:
            for peer in gl.static_range(DEGREE):
                gl.amd.cdna4.buffer_store(
                    own.to(gl.int32, bitcast=True),
                    peers[peer],
                    sent + LANES + local,
                    cache=SIGNAL_STORE,
                )
            plane_words = gl.arange(0, DEGREE * WIDTH, layout=lane_layout)
            plane_source = plane_words // WIDTH
            plane_offsets = base + plane_source * SOURCE + LANES + plane_words % WIDTH
            plane_raw = _poll(mailbox, plane_offsets, DEGREE * CHUNKS, plane_words >= 0)
            plane_keys = plane_raw.to(gl.uint32, bitcast=True)
            # The covered branch above did not touch the histograms.
            threshold = _kth_key(plane_keys, overall_best, histograms, picks, WIDTH)
            counted = gl.sum(
                (plane_keys < threshold).to(gl.int32)
                + (
                    ((plane_keys == threshold) & (plane_source < RANK)).to(gl.int32)
                    << 16
                ),
                axis=0,
            )
            gl.amd.cdna4.buffer_store(
                gl.zeros_like(plane_offsets), mailbox, plane_offsets, cache=".wt"
            )
    above = counted & 0xFFFF
    tied_before = counted >> 16

    # Every live candidate above the threshold, then the ties at it through
    # the ranks in order and within this rank in candidate order.
    quota = WIDTH - above
    own_tie = own == threshold
    tie_rank = tied_before + gl.cumsum(own_tie.to(gl.int32), 0) - 1
    keep = ((own < threshold) | (own_tie & (tie_rank < quota))) & own_live
    # A kept candidate on a page this rank does not own is dropped, as
    # compacting the whole selection's owned slots would drop it.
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
        gl.full([WIDTH], -1, gl.int32, layout=plane_layout),
        mask=local >= count,
    )
    gl.store(counts + row, count)

    if RIDER_WORDS > 0:
        gl.atomic_add(mailbox + base, 0, sem="acquire", scope="sys")
        gl.barrier()
        for sender in gl.static_range(DEGREE):
            payload = gl.amd.cdna4.buffer_load(
                mailbox,
                base + sender * SOURCE + RIDER_OFFSET + words,
                mask=in_rider,
                other=0,
                cache=".cv",
            )
            gl.store(
                gathered
                + (sender * gl.num_programs(0) + row).to(gl.int64) * RIDER_WORDS
                + words,
                payload,
                mask=in_rider,
            )
    gl.amd.cdna4.buffer_store(
        gl.zeros_like(offsets), mailbox, offsets, mask=in_packet, cache=".wt"
    )
    finished = gl.atomic_add(calls_ptr + 1, 1, sem="relaxed", scope="gpu")
    if finished == gl.num_programs(0) - 1:
        gl.store(calls_ptr + 1, 0)
        gl.store(calls_ptr, calls + 1)


def _launch_metadata(grid, kernel, args):
    rows, ranks = grid[0], len(args["heaps"])
    return {
        "name": kernel.name,
        # Every row's scores, positions and slots, then its packet and rider
        # pushed to and read from every rank.
        "bytes": rows
        * (
            3 * TOPK * 4
            + ranks * 2 * (_PACKET_LINE_COUNT * 64 + args["RIDER_WORDS"] * 4)
        ),
    }


# A mixed batch's decode rows write their counts from its first decode row
# on, at any offset of the forward's workspace.
@gluon.jit(
    launch_metadata=_launch_metadata,
    do_not_specialize=(
        "score_stride",
        "position_stride",
        "table_stride",
        "rider_stride",
    ),
    do_not_specialize_on_alignment=("counts",),
)
def gluon_dsa_topk_gather_merge_gfx950(
    scores,
    positions,
    local_page_table,
    query_requests,
    slots,
    counts,
    mailbox,
    calls_ptr,
    heaps,
    rider,
    gathered,
    score_stride,
    position_stride,
    table_stride,
    rider_stride,
    RANK: gl.constexpr,
    PAGE: gl.constexpr,
    MAX_ROWS: gl.constexpr,
    RIDER_WORDS: gl.constexpr,
    RIDER_BLOCK: gl.constexpr,
    RIDER_CAPACITY: gl.constexpr,
    SIGNAL_STORE: gl.constexpr,
    WAIT_STORES: gl.constexpr,
):
    topk_gather_merge_row(
        gl.program_id(0),
        scores,
        positions,
        local_page_table,
        query_requests,
        slots,
        counts,
        mailbox,
        calls_ptr,
        heaps,
        rider,
        gathered,
        score_stride,
        position_stride,
        table_stride,
        rider_stride,
        RANK,
        PAGE,
        MAX_ROWS,
        RIDER_WORDS,
        RIDER_BLOCK,
        RIDER_CAPACITY,
        SIGNAL_STORE,
        WAIT_STORES,
    )


def launch_gluon_dsa_topk_gather_merge_gfx950(
    scores: torch.Tensor,
    positions: torch.Tensor,
    local_page_table: torch.Tensor,
    query_requests: torch.Tensor,
    *,
    mailbox: torch.Tensor,
    calls: torch.Tensor,
    heaps: tuple[int, ...],
    rank: int,
    page_size: int,
    max_rows: int,
    rider_bytes: int,
    signal_store: str,
    wait_stores,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    rider: torch.Tensor | None = None,
    gathered_rider: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank ``rank``'s share of the top-2048 over every rank's local candidate
    scores, as local cache slots: bit for bit what
    :func:`gluon_dsa_select_owned_from_gathered_gfx950` selects from the
    gathered scores. Every rank of ``heaps`` calls with the same rows and
    rider width, in one stream order.

    ``scores`` are this rank's FP32 ``[rows, 2048]`` candidate scores (rows
    contiguous; NaN and ``-inf`` dead), ``positions`` their int32 logical
    positions, ``local_page_table`` this rank's int32 ``[requests, pages]``
    local pages (``-1`` where not owned) and ``query_requests`` every row's
    request. ``mailbox`` is this rank's int32 :func:`mailbox_words` for
    ``max_rows`` and riders of up to ``rider_bytes`` in the symmetric heap at
    ``heaps[rank]``, zeroed before first use; ``calls`` is int32 ``[2]``,
    zeroed before first use; ``signal_store`` is the cache modifier of a store
    a peer polls and ``wait_stores`` a Gluon function completing a subgroup's
    stores. Writes int32 ``out`` ``[rows, 2048]``, the kept slots first in
    candidate order and ``-1`` after, and ``lens_out`` ``[rows]`` counts.
    ``rider``, contiguous uint8 ``[rows, width]`` (``width`` a multiple of 4,
    at most ``rider_bytes``), lands as every rank's in ``gathered_rider``,
    contiguous uint8 ``[ranks, rows, width]``, as an all-gather lands it.
    """
    rows, width = scores.shape
    if not topk_gather_merge_supported(ranks=len(heaps), rows=rows, topk=width):
        raise ValueError(
            f"the top-k gather-merge takes up to {MAX_ROWS} rows of top-{TOPK} "
            f"candidates over 2-8 power-of-two ranks, got {rows} rows of {width} "
            f"over {len(heaps)}"
        )
    if rows > max_rows:
        raise ValueError(f"{rows} rows exceed the mailbox's {max_rows}")
    words = mailbox_words(max_rows, len(heaps), rider_bytes)
    if mailbox.numel() < words:
        raise ValueError(
            f"the mailbox holds {mailbox.numel()} words, {max_rows} rows and "
            f"{rider_bytes}-byte riders need {words}"
        )
    if scores.dtype != torch.float32 or scores.stride(1) != 1:
        raise ValueError("candidate scores need FP32 rows, contiguous")
    if any(
        value.dtype != torch.int32
        for value in (positions, local_page_table, query_requests, mailbox, calls)
    ):
        raise TypeError("positions, pages, requests and mailboxes must be int32")
    if positions.shape != (rows, width) or positions.stride(1) != 1:
        raise ValueError("candidate positions need contiguous [rows, topk] rows")
    if local_page_table.stride(1) != 1:
        raise ValueError("local pages need contiguous rows")
    if query_requests.shape != (rows,) or not query_requests.is_contiguous():
        raise ValueError("every row needs its request")
    if out.shape != (rows, width) or not out.is_contiguous():
        raise ValueError("owned slots need a contiguous [rows, topk] output")
    if lens_out.shape != (rows,) or not lens_out.is_contiguous():
        raise ValueError("owned counts need a contiguous [rows] output")
    rider_words = 0
    if rider is not None:
        if (
            rider.dtype != torch.uint8
            or rider.dim() != 2
            or rider.shape[0] != rows
            or rider.shape[1] % 4
            or not 0 < rider.shape[1] <= rider_bytes
            or not rider.is_contiguous()
        ):
            raise ValueError(
                f"a rider is a contiguous uint8 [rows, width] matrix, width a "
                f"multiple of 4 up to {rider_bytes}"
            )
        if (
            gathered_rider is None
            or gathered_rider.dtype != torch.uint8
            or gathered_rider.shape != (len(heaps), *rider.shape)
            or not gathered_rider.is_contiguous()
        ):
            raise ValueError("a rider lands in contiguous uint8 [ranks, rows, width]")
        rider_words = rider.shape[1] // 4
    words = rider.view(torch.int32) if rider is not None else mailbox
    landed = gathered_rider.view(torch.int32) if rider is not None else mailbox
    gluon_dsa_topk_gather_merge_gfx950[(rows,)](
        scores,
        positions,
        local_page_table,
        query_requests,
        out,
        lens_out,
        mailbox,
        calls,
        heaps,
        words,
        landed,
        scores.stride(0),
        positions.stride(0),
        local_page_table.stride(0),
        rider_words,
        RANK=rank,
        PAGE=page_size,
        MAX_ROWS=max_rows,
        RIDER_WORDS=rider_words,
        RIDER_BLOCK=max(64 * _NUM_WARPS, 1 << max(0, rider_words - 1).bit_length()),
        RIDER_CAPACITY=rider_capacity(rider_bytes),
        SIGNAL_STORE=signal_store,
        WAIT_STORES=wait_stores,
        num_warps=_NUM_WARPS,
    )
    return out, lens_out
