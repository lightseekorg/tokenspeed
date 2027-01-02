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
# +inf's key: every finite score's is larger.
_INF_KEY = gl.constexpr(0x007FFFFF)
# Listed keys a lane of the k-th search ranks itself against at once.
_CHUNK = gl.constexpr(32)
# The keys a packet may leave out ahead of its cut before the cut takes a
# second pass to push them.
_CUT_SLACK = gl.constexpr(32)
# A packet's 64-byte lines: its header, then the keys pushed ahead of the cut.
_PACKET_LINE_COUNT = 24
# The keys a packet holds after its header.
PACKET_KEYS = _PACKET_LINE_COUNT * 16 - _HEADER_WORDS
_PACKET_KEYS = gl.constexpr(PACKET_KEYS)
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


def packets_cover_topk(*, ranks: int, topk: int) -> bool:
    """Whether ``ranks`` ranks' packets together hold ``topk`` keys. With
    fewer, every row with more than a packet of live candidates on each rank
    takes the whole-row round. Host values only."""
    return ranks * PACKET_KEYS >= topk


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
def _min_sum(a_min, a_sum, b_min, b_sum):
    return gl.minimum(a_min, b_min), a_sum + b_sum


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
def _key_values(keys):
    """The scores of live keys (``_score_keys``' inverse; both zeros +0)."""
    bits = gl.where(keys < 0x80000000, keys ^ 0x7FFFFFFF, keys)
    return bits.to(gl.float32, bitcast=True)


@gluon.jit
def _min_max(a_min, a_max, b_min, b_max):
    return gl.minimum(a_min, b_min), gl.maximum(a_max, b_max)


@gluon.jit
def _spread(keys, live, first, last):
    """Each live key's score placed linearly on [0, 2047], from the score of
    ``last`` (the largest live key) at 0 to that of ``first`` (the smallest
    finite key) at 2047, in order: larger scores lie higher, equal scores
    alike. +inf lies at 2047, as every score does when their range is zero
    or too wide for FP32. Spread linearly, the scores near any one key are
    split finely whatever their sign, where key digits would crowd every
    score near zero into a few buckets."""
    finite = live & (keys > _INF_KEY)
    high = _key_values(first)
    low = _key_values(last)
    span = high - low
    scale = gl.where((span > 0.0) & (span < float("inf")), 2047.0 / span, 0.0)
    return gl.where(
        finite & (scale > 0.0),
        gl.minimum((_key_values(keys) - low) * scale, 2047.0),
        2047.0,
    )


@gluon.jit
def _kth_key_in_bucket(keys, inside, remaining, histograms, picks):
    """The ``remaining``-th smallest of the keys ``inside`` one bucket: radix
    passes over their distances past the smallest, in up to three passes of
    at most 11 bits. ``histograms`` (three) and ``picks`` are zero."""
    first, last = gl.reduce(
        (gl.where(inside, keys, _DEAD), gl.where(inside, keys, 0)), 0, _min_max
    )
    offsets = keys - first
    bits = 32 - gl.extra.libdevice.clz((last - first).to(gl.int32, bitcast=True))
    prefix = gl.full([], 0, gl.uint32)
    for pass_index in gl.static_range(3):
        if bits > 0:
            shift = gl.maximum(bits - 11, 0)
            width = (bits - shift).to(gl.uint32)
            digits = (
                (offsets >> shift.to(gl.uint32))
                & ((gl.full([], 1, gl.uint32) << width) - 1)
            ).to(gl.int32)
            digit, below = _select_bucket(
                digits,
                inside,
                histograms[pass_index],
                picks.slice(pass_index, 1),
                remaining,
                ZEROED=True,
            )
            inside = inside & (digits == digit)
            remaining -= below
            prefix = (prefix << width) | digit.to(gl.uint32)
            bits = shift
    return first + prefix


@gluon.jit
def _rank_listed(listed_keys, listed_ties, count, remaining, picks):
    """The ``remaining``-th smallest of the first ``count`` keys of
    ``listed_keys`` (``_DEAD`` after them), how many of them lie below it,
    and the sum of ``listed_ties`` over the keys equal to it. Every key
    counts the listed keys below and equal to it, a chunk at a time; the one
    whose counts straddle ``remaining`` is the answer. ``picks`` (two words)
    are zero."""
    NUM_WARPS: gl.constexpr = gl.num_warps()
    LIST: gl.constexpr = 64 * NUM_WARPS
    pair_layout: gl.constexpr = gl.BlockedLayout(
        [1, _CHUNK], [64, 1], [NUM_WARPS, 1], [1, 0]
    )
    mine_layout: gl.constexpr = gl.SliceLayout(1, pair_layout)
    other_layout: gl.constexpr = gl.SliceLayout(0, pair_layout)
    word_layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    mine = listed_keys.load(mine_layout).to(gl.uint32, bitcast=True)
    index = gl.arange(0, LIST, layout=mine_layout)
    less = gl.zeros([LIST], gl.int32, layout=mine_layout)
    tied = gl.zeros([LIST], gl.int32, layout=mine_layout)
    for chunk in gl.static_range(LIST // _CHUNK):
        if chunk * _CHUNK < count:
            other = listed_keys.slice(chunk * _CHUNK, _CHUNK).load(other_layout)
            other = other.to(gl.uint32, bitcast=True)
            ties = listed_ties.slice(chunk * _CHUNK, _CHUNK).load(other_layout)
            less += gl.sum((other[None, :] < mine[:, None]).to(gl.int32), axis=1)
            tied += gl.sum(
                gl.where(other[None, :] == mine[:, None], ties[None, :], 0), axis=1
            )
    equal = tied >> 20
    found = (index < count) & (less < remaining) & (remaining <= less + equal)
    # Every key equal to the answer found it: they write the same words.
    picks.slice(0, 1).atomic_scatter_or(
        mine.to(gl.int32, bitcast=True), index * 0, axis=0, mask=found
    )
    picks.slice(1, 1).atomic_scatter_or(
        (tied & 0xFFFFF) | (less << 20), index * 0, axis=0, mask=found
    )
    gl.barrier()
    threshold = gl.max(picks.slice(0, 1).load(word_layout), axis=0)
    counts = gl.max(picks.slice(1, 1).load(word_layout), axis=0)
    return threshold.to(gl.uint32, bitcast=True), counts >> 20, counts & 0xFFFFF


@gluon.jit
def _kth_key(
    keys,
    sources,
    first,
    last,
    histograms,
    picks,
    listed_keys,
    listed_ties,
    ORDER: gl.constexpr,
    RANK: gl.constexpr,
):
    """The ``ORDER``-th smallest of the live ``keys`` (at least that many
    live), how many live keys lie below it, and how many equal it from
    ``sources`` before ``RANK`` and through ``RANK``. ``first`` is the
    smallest finite key, ``last`` the largest live key. ``histograms``
    (four), ``picks`` (eight words) and the lane-long lists are zero, the
    keys' ``_DEAD``.

    One pass buckets the scores linearly over their range (``_spread``).
    The k-th key's bucket then usually holds a few keys, which are listed
    and ranked against each other; a bucket longer than the list takes
    radix passes.
    """
    NUM_WARPS: gl.constexpr = gl.num_warps()
    LIST: gl.constexpr = 64 * NUM_WARPS
    word_layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    live = keys != _DEAD
    # Larger scores take smaller keys: count buckets from the top.
    buckets = 2047 - _spread(keys, live, first, last).to(gl.int32)
    bucket, below = _select_bucket(
        buckets, live, histograms[0], picks.slice(0, 1), ORDER, ZEROED=True
    )
    inside = live & (buckets == bucket)
    remaining = ORDER - below
    slot = picks.slice(1, 1).atomic_scatter_add(
        gl.full(keys.shape, 1, gl.int32, layout=keys.type.layout),
        gl.zeros(keys.shape, gl.int32, layout=keys.type.layout),
        axis=0,
        mask=inside,
    )
    listed = inside & (slot < LIST)
    listed_keys.atomic_scatter_xchg(
        keys.to(gl.int32, bitcast=True), slot, axis=0, mask=listed
    )
    # A listed key's tie counts, packed: one, from a source before RANK at
    # bit 0, through RANK at bit 10, and in all at bit 20.
    listed_ties.atomic_scatter_xchg(
        (1 << 20)
        + ((sources <= RANK).to(gl.int32) << 10)
        + (sources < RANK).to(gl.int32),
        slot,
        axis=0,
        mask=listed,
    )
    gl.barrier()
    count = gl.max(picks.slice(1, 1).load(word_layout), axis=0)
    if count <= LIST:
        threshold, less, tied = _rank_listed(
            listed_keys, listed_ties, count, remaining, picks.slice(2, 2)
        )
        above = below + less
        tied_before = tied & 1023
        tied_through = tied >> 10
    else:
        threshold = _kth_key_in_bucket(
            keys,
            inside,
            remaining,
            (histograms[1], histograms[2], histograms[3]),
            picks.slice(4, 4),
        )
        above = gl.sum((keys < threshold).to(gl.int32), axis=0)
        ties = keys == threshold
        tied = gl.sum(
            (ties & (sources < RANK)).to(gl.int32)
            + ((ties & (sources <= RANK)).to(gl.int32) << 16),
            axis=0,
        )
        tied_before = tied & 0xFFFF
        tied_through = tied >> 16
    return threshold, above, tied_before, tied_through


@gluon.jit
def _sum_min_max(a_sum, a_min, a_max, b_sum, b_min, b_max):
    return a_sum + b_sum, gl.minimum(a_min, b_min), gl.maximum(a_max, b_max)


@gluon.jit
def packet_cut(
    keys, live, live_count, first, last, histogram, pick, BLOCK: gl.constexpr
):
    """Which of a rank's ``keys`` (``live`` of them; ``first`` the smallest
    finite, ``last`` the largest live) it pushes: every key below the
    smallest it does not push, at most ``BLOCK``. ``histogram`` (2048 int32
    words) and the word ``pick`` are zero and end dirty.

    The keys in the buckets of linearly spread scores (``_spread``) before
    the block-plus-first smallest key's go. That bucket usually holds a few
    keys, but a few outlying scores stretch the range and crowd the rest
    into few buckets; a packet that left many behind would more often miss
    the k-th key and send every rank to the whole-row round. So when the
    bucket leaves the block more than ``_CUT_SLACK`` short, a second pass
    splits it into 2048 parts by the same spread, and the parts before the
    block-plus-first key's go too."""
    pushed = live
    if live_count > BLOCK:
        spread = _spread(keys, live, first, last)
        whole = spread.to(gl.int32)
        buckets = 2047 - whole
        cut_bucket, below = _select_bucket(
            buckets, live, histogram, pick, BLOCK + 1, ZEROED=True
        )
        pushed = live & (buckets < cut_bucket)
        if below + _CUT_SLACK < BLOCK:
            inside = live & (buckets == cut_bucket)
            # The spread's fraction, exact, orders the keys inside a bucket.
            parts = 2047 - ((spread - whole.to(gl.float32)) * 2048.0).to(gl.int32)
            cut_part, _ = _select_bucket(
                parts, inside, histogram, pick, BLOCK + 1 - below, ZEROED=False
            )
            pushed = pushed | (inside & (parts < cut_part))
    return pushed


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
def _exchange_rider(
    row,
    rider,
    gathered,
    mailbox,
    calls_ptr,
    heaps,
    rider_stride,
    programs,
    RANK: gl.constexpr,
    MAX_ROWS: gl.constexpr,
    RIDER_WORDS: gl.constexpr,
    RIDER_BLOCK: gl.constexpr,
    RIDER_CAPACITY: gl.constexpr,
    SIGNAL_STORE: gl.constexpr,
    WAIT_STORES: gl.constexpr,
):
    """The row's query exchange proceeds independently of its selection.
    All ranks publish the same row before polling for it. The last line
    between the packet and the whole-row buffer holds the ready flag.
    """
    DEGREE: gl.constexpr = len(heaps)
    NUM_WARPS: gl.constexpr = gl.num_warps()
    LANES: gl.constexpr = 64 * NUM_WARPS
    READY: gl.constexpr = LANES - 16
    gl.static_assert(_HEADER + _PACKET_KEYS <= READY)
    RIDER_OFFSET: gl.constexpr = LANES + _TOPK
    SOURCE: gl.constexpr = RIDER_OFFSET + RIDER_CAPACITY
    lane_layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    calls = gl.load(calls_ptr)
    lane = gl.arange(0, LANES, layout=lane_layout)
    base = (calls & 1) * (MAX_ROWS * DEGREE * SOURCE) + row * (DEGREE * SOURCE)
    sent = base + RANK * SOURCE
    offset = mailbox.to(gl.uint64) - heaps[RANK]
    peers = ()
    for peer in gl.static_range(DEGREE):
        peers += (gl.multiple_of((heaps[peer] + offset).to(mailbox.dtype), 16),)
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
    WAIT_STORES()
    gl.barrier()
    for peer in gl.static_range(DEGREE):
        gl.amd.cdna4.buffer_store(
            gl.full_like(lane, 1),
            peers[peer],
            sent + READY + lane,
            mask=lane == 0,
            cache=SIGNAL_STORE,
        )
    flags = base + lane * SOURCE + READY
    _poll(mailbox, flags, 1, lane < DEGREE)
    gl.atomic_add(mailbox + base + READY, 0, sem="acquire", scope="sys")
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
        gl.zeros_like(lane), mailbox, flags, mask=lane < DEGREE, cache=".wt"
    )
    _finish(calls_ptr, calls, programs)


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
    BLOCK: gl.constexpr = _PACKET_KEYS
    gl.static_assert(BLOCK + _HEADER <= LANES, "a packet fits its lanes")
    RIDER_OFFSET: gl.constexpr = LANES + WIDTH
    SOURCE: gl.constexpr = RIDER_OFFSET + RIDER_CAPACITY
    lane_layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    plane_layout: gl.constexpr = gl.BlockedLayout([CHUNKS], [64], [NUM_WARPS], [0])
    programs = gl.num_programs(0) * (2 if RIDER_WORDS > 0 else 1)
    if RIDER_WORDS > 0:
        # The grid's first plane merges scores, its second exchanges
        # queries. Each plane contains all rows in the same order.
        if gl.program_id(1) >= gl.num_programs(1) // 2:
            _exchange_rider(
                row,
                rider,
                gathered,
                mailbox,
                calls_ptr,
                heaps,
                rider_stride,
                programs,
                RANK,
                MAX_ROWS,
                RIDER_WORDS,
                RIDER_BLOCK,
                RIDER_CAPACITY,
                SIGNAL_STORE,
                WAIT_STORES,
            )
            return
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
        gl.allocate_shared_memory(gl.int32, [2048], histogram_layout, zeros),
    )
    # The k-th key's eight words (see _kth_key), then the cut's pick word.
    picks = gl.allocate_shared_memory(
        gl.int32,
        [16],
        gl.SwizzledSharedLayout(1, 1, 1, [0]),
        gl.zeros([16], gl.int32, layout=lane_layout),
    )
    # The keys of the k-th key's bucket and their packed tie counts, as
    # _kth_key lists them.
    listed_keys = gl.allocate_shared_memory(
        gl.int32,
        [LANES],
        gl.SwizzledSharedLayout(1, 1, 1, [0]),
        gl.full([LANES], -1, gl.int32, layout=lane_layout),
    )
    listed_ties = gl.allocate_shared_memory(
        gl.int32,
        [LANES],
        gl.SwizzledSharedLayout(1, 1, 1, [0]),
        gl.zeros([LANES], gl.int32, layout=lane_layout),
    )

    calls = gl.load(calls_ptr)
    lane = gl.arange(0, LANES, layout=lane_layout)
    # The int32 count wraps negative; & keeps the parity where % would not.
    base = (calls & 1) * (MAX_ROWS * DEGREE * SOURCE) + row * (DEGREE * SOURCE)
    offset = mailbox.to(gl.uint64) - heaps[RANK]
    peers = ()
    for peer in gl.static_range(DEGREE):
        peers += (gl.multiple_of((heaps[peer] + offset).to(mailbox.dtype), 16),)

    local = gl.arange(0, WIDTH, layout=plane_layout)
    sent = base + RANK * SOURCE
    own = _score_keys(
        gl.amd.cdna4.buffer_load(
            ptr=scores + row.to(gl.int64) * score_stride, offsets=local
        )
    )
    own_live = own != _DEAD
    live_count, own_first, own_last = gl.reduce(
        (
            own_live.to(gl.int32),
            gl.where(own > _INF_KEY, own, _DEAD),
            gl.where(own_live, own, 0),
        ),
        0,
        _sum_min_max,
    )

    # Push at most a block of keys, in candidate order; the cut is the
    # smallest key left.
    pushed = packet_cut(
        own,
        own_live,
        live_count,
        own_first,
        own_last,
        cut_histogram,
        picks.slice(8, 1),
        BLOCK,
    )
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
    # The header's last two words only signal that it arrived.
    packet = gl.where((lane == 2) | (lane == 3), -1, packet)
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

    # Below the lowest cut, every rank pushed all its keys.
    complete = gl.min(gl.where(word == 0, received_keys, _DEAD), axis=0)
    keys = gl.where(
        (word >= _HEADER) & (received_keys < complete), received_keys, _DEAD
    )
    # The total live count and the covered keys, packed in one sum, and the
    # covered keys' smallest finite and largest.
    tally, first, last = gl.reduce(
        (
            gl.where(word == 1, received - 1, 0) + ((keys != _DEAD).to(gl.int32) << 16),
            gl.where(keys > _INF_KEY, keys, _DEAD),
            gl.where(keys != _DEAD, keys, 0),
        ),
        0,
        _sum_min_max,
    )
    total = tally & 0xFFFF
    covered = tally >> 16

    threshold = gl.full([], _KEEP_ALL, gl.uint32)
    # Live keys below the threshold, and those at it from ranks before this
    # and through this.
    above = gl.full([], 0, gl.int32)
    tied_before = gl.full([], 0, gl.int32)
    tied_through = gl.full([], 0, gl.int32)
    if total > WIDTH:
        if covered >= WIDTH:
            threshold, above, tied_before, tied_through = _kth_key(
                keys,
                source,
                first,
                last,
                histograms,
                picks,
                listed_keys,
                listed_ties,
                WIDTH,
                RANK,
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
            plane_first, plane_last = gl.reduce(
                (
                    gl.where(plane_keys > _INF_KEY, plane_keys, _DEAD),
                    gl.where(plane_keys != _DEAD, plane_keys, 0),
                ),
                0,
                _min_max,
            )
            # The covered branch above did not touch the histograms.
            threshold, above, tied_before, tied_through = _kth_key(
                plane_keys,
                plane_source,
                plane_first,
                plane_last,
                histograms,
                picks,
                listed_keys,
                listed_ties,
                WIDTH,
                RANK,
            )
            gl.amd.cdna4.buffer_store(
                gl.zeros_like(plane_offsets), mailbox, plane_offsets, cache=".wt"
            )

    # Every live candidate above the threshold, then the ties at it through
    # the ranks in order and within this rank in candidate order.
    quota = WIDTH - above
    own_tie = own == threshold
    if (tied_before < quota) & (tied_through > quota):
        # Only this rank's first ties fit.
        tie_rank = tied_before + gl.cumsum(own_tie.to(gl.int32), 0) - 1
        kept_tie = own_tie & (tie_rank < quota)
    else:
        kept_tie = own_tie & (tied_before < quota)
    keep = ((own < threshold) | kept_tie) & own_live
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

    gl.amd.cdna4.buffer_store(
        gl.zeros_like(offsets), mailbox, offsets, mask=in_packet, cache=".wt"
    )
    _finish(calls_ptr, calls, programs)


@gluon.jit
def _finish(calls_ptr, calls, programs):
    finished = gl.atomic_add(calls_ptr + 1, 1, sem="relaxed", scope="gpu")
    if finished == programs - 1:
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


@gluon.jit(
    launch_metadata=_launch_metadata,
    do_not_specialize=(
        "score_stride",
        "position_stride",
        "table_stride",
        "rider_stride",
    ),
    # A mixed batch hands the decode rows' counts at any row offset.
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
    gluon_dsa_topk_gather_merge_gfx950[(rows, 2 if rider_words else 1)](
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
