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

"""Contiguous log-domain filtering, with the CUDA reduction and tie order."""

from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.thirdparty.deepinfer.triton._draw import _unsigned_i64
from tokenspeed_kernel.thirdparty.deepinfer.triton._math import _exp, _fma, _log
from tokenspeed_kernel.thirdparty.deepinfer.triton._metadata import launch_metadata


@triton.jit
def _xor_sum(value, lanes: tl.constexpr, LEVELS: tl.constexpr):
    lane = tl.arange(0, lanes)
    for level in tl.static_range(LEVELS - 1, -1, -1):
        value = value + tl.gather(value, lane ^ (1 << level), 0)
    return tl.sum(tl.where(lane == 0, value, 0.0), 0)


@triton.jit
def _logprob(value, stats, row):
    l0 = tl.load(stats + row * 4)
    l1 = tl.load(stats + row * 4 + 1)
    inv = tl.load(stats + row * 4 + 2)
    return _fma(value + l1, inv, l0)


@triton.jit
def _prob_weight(prob):
    # Histograms use the full uint32 floor, including probability one.
    # 910 vector cores need an intermediate signed conversion.
    scaled = prob * 2147483648.0
    high = scaled >= 2147483648.0
    low = tl.where(high, scaled - 2147483648.0, scaled).to(tl.int32).to(tl.uint32)
    return low | tl.where(high, 0x80000000, 0).to(tl.uint32)


@triton.jit(launch_metadata=launch_metadata)
def lse_kernel(
    table,
    x,
    temperatures,
    stats,
    VOCAB: tl.constexpr,
    BD: tl.constexpr,
    THREADS: tl.constexpr,
    LEVELS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BD)
    lane = tl.arange(0, THREADS)
    temp = tl.load(temperatures + row)
    inv = 1.0 / tl.where(temp > 0, temp, 1.0)
    maximum = tl.full((), -3.4028234663852886e38, tl.float32)
    total = tl.full((), 0.0, tl.float32)
    # Fold 8192-column tiles online. Each lane consumes eight consecutive
    # values at a time, then advances 2048 columns, just as on CUDA.
    for start in range(0, VOCAB, BD):
        value = tl.load(
            x + row * VOCAB + start + col, start + col < VOCAB, other=-float("inf")
        )
        new_max = tl.maximum(maximum, tl.max(value, 0))
        acc = tl.full((THREADS,), 0.0, tl.float32)
        for item in range(triton.cdiv(BD, THREADS)):
            index = item // 8 * THREADS * 8 + lane * 8 + item % 8
            item_value = tl.gather(value, tl.minimum(index, BD - 1), 0)
            term = _exp((item_value - new_max) * inv, table)
            acc = acc + tl.where(index < BD, term, 0.0)
        subtotal = _xor_sum(acc, THREADS, LEVELS)
        rescale = tl.where(lane == 0, (maximum - new_max) * inv, -float("inf"))
        total = _fma(tl.max(_exp(rescale, table), 0), total, subtotal)
        maximum = new_max
    tl.store(stats + row * 4, -_log(total))
    tl.store(stats + row * 4 + 1, -maximum)
    tl.store(stats + row * 4 + 2, inv)
    tl.store(stats + row * 4 + 3, (total == 0).to(tl.float32))


@triton.jit(do_not_specialize=["tasks", "programs"], launch_metadata=launch_metadata)
def quantile_parts_kernel(
    table,
    sorted_x,
    temperatures,
    top_ps,
    top_ks,
    stats,
    parts,
    tasks,
    programs,
    VOCAB: tl.constexpr,
    BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for task in range(tl.program_id(0).to(tl.int64), tasks, programs):
        row = task // BLOCKS
        tile = task % BLOCKS
        k = tl.load(top_ks + row)
        active = (
            (tl.load(top_ps + row) < 1.0)
            & (tl.load(temperatures + row) > 0.0)
            & (k != 1)
            & ((k <= 0) | (tile * BLOCK < k))
            & (tl.load(stats + row * 4 + 3) == 0.0)
        )
        mass = tl.full((), 0, tl.int64)
        if active:
            col = tile * BLOCK + tl.arange(0, BLOCK)
            value = tl.load(
                sorted_x + row * VOCAB + col, col < VOCAB, other=-float("inf")
            )
            weights = _prob_weight(_exp(_logprob(value, stats, row), table))
            mass = _unsigned_i64(tl.sum(weights, 0))
        tl.store(parts + row * BLOCKS + tile, mass)


@triton.jit(launch_metadata=launch_metadata)
def cutoff_kernel(
    table,
    sorted_x,
    order,
    temperatures,
    top_ps,
    top_ks,
    max_gaps,
    stats,
    cdf,
    threshold,
    cut_id,
    VOCAB: tl.constexpr,
    BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_LEVELS: tl.constexpr,
    ROW_LEVELS: tl.constexpr,
    CDF_BOUND: tl.constexpr,
):
    # Search the prefix of the sorted row, then find the exact bounds of
    # the tied logit group. Its final ID identifies the cut in the original row.
    row = tl.program_id(0).to(tl.int64)
    k = tl.load(top_ks + row)
    count = tl.where((k > 0) & (k < VOCAB), k, VOCAB)
    p = tl.load(top_ps + row)
    gap = tl.load(max_gaps + row)
    greedy = tl.load(temperatures + row) <= 0.0
    if greedy:
        count = 1
    if (p < 1.0) & (count > 1) & (tl.load(stats + row * 4 + 3) == 0.0):
        target = _unsigned_i64(_prob_weight(p)) + 1
        total = tl.load(cdf + row * BLOCKS + BLOCKS - 1)
        # The Top-K boundary can land in a tie whose integer mass falls
        # just short of P. Its quota still uses the unquantized probability.
        if (target <= total) | (count < VOCAB):
            tiles = tl.arange(0, CDF_BOUND)
            prefix = tl.load(cdf + row * BLOCKS + tiles, tiles < BLOCKS, other=0)
            tile = tl.min(
                tl.where((tiles < BLOCKS) & (prefix >= target), tiles, BLOCKS - 1), 0
            )
            tile = tl.minimum(tile, (count - 1) // BLOCK)
            if BLOCKS > 1:
                previous = tl.load(cdf + row * BLOCKS + tl.maximum(tile - 1, 0))
                before = tl.where(tile > 0, previous, 0)
            else:
                before = tl.full((), 0, tl.int64)
            lane = tl.arange(0, BLOCK)
            column = tile * BLOCK + lane
            value = tl.load(
                sorted_x + row * VOCAB + column, column < VOCAB, other=-float("inf")
            )
            probability = _exp(_logprob(value, stats, row), table)
            weight = _prob_weight(probability)
            lo = tl.full((), 0, tl.int32)
            hi = tl.full((), BLOCK - 1, tl.int32)
            for _ in tl.static_range(BLOCK_LEVELS):
                mid = (lo + hi) // 2
                partial = _unsigned_i64(tl.sum(tl.where(lane <= mid, weight, 0), 0))
                above = before + partial >= target
                hi = tl.where(above, mid, hi)
                lo = tl.where(above, lo, mid + 1)
            lo = tl.minimum(lo, count - 1 - tile * BLOCK)
            rank = tile * BLOCK + lo
            boundary = tl.load(sorted_x + row * VOCAB + rank)
            # Locate the exact original-logit tie group; rounded probability
            # equality is not a tie and must not change token-ID order.
            left = tl.full((), 0, tl.int32)
            right = rank
            for _ in tl.static_range(ROW_LEVELS):
                mid = (left + right) // 2
                value = tl.load(sorted_x + row * VOCAB + mid)
                move = left < right
                greater = value > boundary
                left = tl.where(move & greater, mid + 1, left)
                right = tl.where(move & ~greater, mid, right)
            first = left
            left = rank
            right = tl.full((), VOCAB, tl.int32)
            for _ in tl.static_range(ROW_LEVELS):
                mid = (left + right) // 2
                # Bound scalar probes even on the final inactive iteration.
                value = tl.load(sorted_x + row * VOCAB + tl.minimum(mid, VOCAB - 1))
                move = left < right
                equal = value >= boundary
                left = tl.where(move & equal, mid + 1, left)
                right = tl.where(move & ~equal, mid, right)
            end = left
            first_tile = first // BLOCK
            if BLOCKS > 1:
                previous = tl.load(cdf + row * BLOCKS + tl.maximum(first_tile - 1, 0))
                before_group = tl.where(first_tile > 0, previous, 0)
            else:
                before_group = tl.full((), 0, tl.int64)
            col = first_tile * BLOCK + lane
            values = tl.load(
                sorted_x + row * VOCAB + col,
                (col < first) & (col < VOCAB),
                other=-float("inf"),
            )
            w = _prob_weight(_exp(_logprob(values, stats, row), table))
            before_group += _unsigned_i64(tl.sum(w, 0))
            remainder = (target - before_group).to(tl.float32) * (1.0 / 2147483648.0)
            # The scalar unit rounds division to nearest. A vector division
            # can move a nearly integral quota across the ceil boundary.
            unit = tl.max(tl.where(lane == lo, probability, 0.0), 0)
            ratio = remainder / unit
            quota = tl.ceil(tl.minimum(ratio, VOCAB)).to(tl.int32)
            count = tl.minimum(count, tl.minimum(first + quota, end))
    if (gap < float("inf")) & (count > 1):
        # Apply Min-P only after resolving the original Top-P tie quota.
        # Searching a shorter K prefix first can create a spurious tie cut.
        maximum = -tl.load(stats + row * 4 + 1)
        left = tl.full((), 0, tl.int32)
        right = count
        for _ in tl.static_range(ROW_LEVELS):
            mid = (left + right) // 2
            move = left < right
            value = tl.load(sorted_x + row * VOCAB + tl.minimum(mid, VOCAB - 1))
            keep = maximum - value <= gap
            left = tl.where(move & keep, mid + 1, left)
            right = tl.where(move & ~keep, mid, right)
        # Masked entries already have zero mass. Dropping those alone
        # must not trigger a second normalization of an unfiltered row.
        rejected = tl.load(sorted_x + row * VOCAB + tl.minimum(left, VOCAB - 1))
        count = tl.where(rejected > -float("inf"), left, count)
    count = tl.maximum(count, 1)
    value = tl.load(sorted_x + row * VOCAB + count - 1)
    index = tl.load(order + row * VOCAB + count - 1).to(tl.int32)
    tl.store(threshold + row, value)
    # A cut at VOCAB includes all ties and skips the second normalization.
    # Greedy needs the winning ID even for a one-token vocabulary.
    unfiltered = (count == VOCAB) & (p >= 1.0) & ~greedy
    tl.store(cut_id + row, tl.where(unfiltered, VOCAB, index))


@triton.jit(launch_metadata=launch_metadata)
def filter_stats_kernel(
    table,
    x,
    temperatures,
    stats,
    threshold,
    cut_id,
    output,
    VOCAB: tl.constexpr,
    BD: tl.constexpr,
    THREADS: tl.constexpr,
    LEVELS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    l0 = tl.load(stats + row * 4)
    cut = tl.load(cut_id + row)
    active = (
        (cut < VOCAB)
        & (tl.load(temperatures + row) > 0.0)
        & (tl.load(stats + row * 4 + 3) == 0.0)
    )
    if active:
        col = tl.arange(0, BD)
        lane = tl.arange(0, THREADS)
        boundary = tl.load(threshold + row)
        acc = tl.full((THREADS,), 0.0, tl.float32)
        for start in range(0, VOCAB, BD):
            position = start + col
            value = tl.load(
                x + row * VOCAB + position, position < VOCAB, other=-float("inf")
            )
            keep = (position < VOCAB) & (
                (value > boundary) | ((value == boundary) & (position <= cut))
            )
            kept = tl.where(keep, value, -float("inf"))
            for item in range(triton.cdiv(BD, THREADS)):
                index = item // 8 * THREADS * 8 + lane * 8 + item % 8
                sample = tl.gather(kept, tl.minimum(index, BD - 1), 0)
                # An excluded stripe contributes only +0.0 in this fold.
                if tl.max(sample, 0) > -float("inf"):
                    term = _exp(_logprob(sample, stats, row), table)
                    acc = acc + tl.where(index < BD, term, 0.0)
        mass = _xor_sum(acc, THREADS, LEVELS)
        l0 = l0 - _log(mass)
    tl.store(output + row * 4, l0)
    for i in tl.static_range(1, 4):
        tl.store(output + row * 4 + i, tl.load(stats + row * 4 + i))


@triton.jit(do_not_specialize=["step", "EOS"], launch_metadata=launch_metadata)
def probabilities_kernel(
    table,
    x,
    temperatures,
    stats,
    threshold,
    cut_id,
    output,
    step,
    EOS,
    VOCAB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    boundary = tl.load(threshold + row)
    cut = tl.load(cut_id + row)
    greedy = tl.load(temperatures + row) <= 0.0
    empty = tl.load(stats + row * 4 + 3) != 0.0
    for tile in range(tl.program_id(1), triton.cdiv(VOCAB, BLOCK), step):
        col = tile * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(x + row * VOCAB + col, col < VOCAB, other=-float("inf"))
        keep = (value > boundary) | ((value == boundary) & (col <= cut))
        prob = tl.full((BLOCK,), 0.0, tl.float32)
        if tl.max(value, 0) >= boundary:
            prob = tl.where(keep, _exp(_logprob(value, stats, row), table), 0.0)
        prob = tl.where(greedy, (col == cut).to(tl.float32), prob)
        prob = tl.where(empty, (col == EOS).to(tl.float32), prob)
        tl.store(output + row * VOCAB + col, prob, col < VOCAB)
