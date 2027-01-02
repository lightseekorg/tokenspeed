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

"""Integer sampling and interval pairing on Ascend."""

from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.thirdparty.deepinfer.triton._metadata import launch_metadata


@triton.jit
def _philox(seed, seq, counter):
    c0 = counter.to(tl.uint32)
    c1 = (counter.to(tl.uint64) >> 32).to(tl.uint32)
    c2 = seq.to(tl.uint32)
    c3 = (seq.to(tl.uint64) >> 32).to(tl.uint32)
    k0 = seed.to(tl.uint32)
    k1 = (seed.to(tl.uint64) >> 32).to(tl.uint32)
    for _ in tl.static_range(10):
        a = c0.to(tl.uint64) * 0xD2511F53
        b = c2.to(tl.uint64) * 0xCD9E8D57
        c0, c1, c2, c3 = (
            (b >> 32).to(tl.uint32) ^ c1 ^ k0,
            b.to(tl.uint32),
            (a >> 32).to(tl.uint32) ^ c3 ^ k1,
            a.to(tl.uint32),
        )
        k0 = (k0 + 0x9E3779B9).to(tl.uint32)
        k1 = (k1 + 0xBB67AE85).to(tl.uint32)
    return c0, c1, c2, c3


@triton.jit
def _randint(seed, seq, mass, WIDE: tl.constexpr):
    # DeepInfer consumes high word first and rejects [cutoff, UINT_MAX].
    if WIDE:
        mass = mass.to(tl.uint64)
        maximum = tl.full((), 0xFFFFFFFFFFFFFFFF, tl.uint64)
    else:
        mass = mass.to(tl.uint32)
        maximum = tl.full((), 0xFFFFFFFF, tl.uint32)
    cutoff = maximum - maximum % mass
    draw = cutoff
    attempt = tl.full((), 0, tl.uint64)
    while draw >= cutoff:
        if WIDE:
            a, b, c, d = _philox(seed, seq, attempt // 2)
            hi = tl.where(attempt % 2 == 0, a, c)
            lo = tl.where(attempt % 2 == 0, b, d)
            draw = (hi.to(tl.uint64) << 32) | lo.to(tl.uint64)
        else:
            a, b, c, d = _philox(seed, seq, attempt // 4)
            draw = tl.where(
                attempt % 4 == 0,
                a,
                tl.where(attempt % 4 == 1, b, tl.where(attempt % 4 == 2, c, d)),
            )
        attempt += 1
    return draw % mass


@triton.jit(launch_metadata=launch_metadata)
def draw_kernel(masses, seeds, positions, output, WIDE: tl.constexpr):
    row = tl.program_id(0)
    seed = tl.load(seeds + row).to(tl.uint64)
    seq = tl.load(positions + row).to(tl.uint64) * 3
    if WIDE:
        seq += 2
    mass = tl.load(masses + row)
    result = _randint(seed, seq, tl.maximum(mass, 1), WIDE)
    tl.store(output + row, tl.where(mass > 0, result.to(tl.int64), -1))


# 910 cannot convert FP32 directly to uint32. The predecessor of 2**31
# is representable by int32; handle the saturated unit probability apart.
@triton.jit
def _fixed(prob):
    scaled = tl.minimum(prob * 2147483648.0, 2147483520.0)
    weight = scaled.to(tl.int32).to(tl.uint32)
    return tl.where(prob >= 1.0, 2147483647, weight)


@triton.jit
def _unsigned_i64(value):
    bits = value.to(tl.int32).to(tl.int64)
    return tl.where(bits < 0, bits + 4294967296, bits)


@triton.jit(launch_metadata=launch_metadata)
def group_mass_kernel(p, pg, VOCAB: tl.constexpr, GROUPS: tl.constexpr):
    # Group g sums column g from each contiguous group-width tile.
    group = tl.arange(0, GROUPS)
    row = tl.program_id(0).to(tl.int64)
    accumulator = tl.full((GROUPS,), 0, tl.uint32)
    base = p + row * VOCAB
    for start in range(0, VOCAB, GROUPS):
        prob = tl.load(base + start + group, start + group < VOCAB, other=0.0)
        accumulator += _fixed(prob)
    tl.store(pg + row * GROUPS + group, _unsigned_i64(accumulator))


@triton.jit(launch_metadata=launch_metadata)
def grouped_draw_kernel(
    p,
    cdf,
    seeds,
    positions,
    output,
    VOCAB: tl.constexpr,
    GROUPS: tl.constexpr,
    SLOTS: tl.constexpr,
    SLOT_LEVELS: tl.constexpr,
):
    row = tl.program_id(0)
    base = row.to(tl.int64) * GROUPS
    mass = tl.load(cdf + base + GROUPS - 1)
    seed = tl.load(seeds + row).to(tl.uint64)
    seq = tl.load(positions + row).to(tl.uint64) * 3
    draw = _unsigned_i64(_randint(seed, seq, tl.maximum(mass, 1), False))
    group_ids = tl.arange(0, GROUPS)
    group_cdf = tl.load(cdf + base + group_ids)
    group = tl.min(tl.where(group_cdf > draw, group_ids, GROUPS - 1), 0)
    # Ascend can lower a masked scalar or strided load to an unconditional
    # read followed by select. Bound the address itself, including group 0.
    previous = tl.load(cdf + base + tl.maximum(group - 1, 0))
    before = tl.where(group > 0, previous, 0)
    remainder = draw.to(tl.int64) - before
    slot = tl.arange(0, SLOTS)
    col = group + slot * GROUPS
    # A 163840-token vocabulary has 80 real slots in a 128-leaf tree. Padded leaves must never
    # read beyond the last vocabulary row, even when the load is unmasked.
    safe_col = tl.where(col < VOCAB, col, 0)
    prob = tl.load(p + row.to(tl.int64) * VOCAB + safe_col)
    weight = _fixed(tl.where(col < VOCAB, prob, 0.0))
    lo = tl.full((), 0, tl.int32)
    hi = tl.full((), SLOTS - 1, tl.int32)
    for _ in tl.static_range(SLOT_LEVELS):
        prefix = _unsigned_i64(tl.sum(tl.where(slot <= (lo + hi) // 2, weight, 0), 0))
        mid = (lo + hi) // 2
        above = prefix > remainder
        hi = tl.where(above, mid, hi)
        lo = tl.where(above, lo, mid + 1)
    chosen = lo
    tl.store(output + row, tl.where(mass > 0, group + chosen * GROUPS, -1))


@triton.jit(do_not_specialize=["rows"], launch_metadata=launch_metadata)
def tree_kernel(
    boundaries,
    heights,
    candidates,
    pstar,
    draws,
    verify,
    interval,
    accepted,
    rows,
    GROUPS: tl.constexpr,
    SLOTS: tl.constexpr,
    GROUP_LEVELS: tl.constexpr,
    SLOT_LEVELS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = row * (SLOTS + 1)
    group_base = row * (GROUPS + 1)
    x = tl.load(candidates + row)
    active = tl.load(verify + row).to(tl.int1)
    s = tl.load(draws + row)
    ps = tl.load(pstar + row)
    valid = s >= 0
    # The AMD gfx950 compiler miscompiles `valid & (s < ps)` in this kernel.
    # Compare as unsigned instead: an invalid draw (-1) becomes UINT64_MAX and
    # never accepts, while non-negative draws keep the same ordering.
    accept = s.to(tl.uint64) < tl.maximum(ps, 0).to(tl.uint64)
    first = (x % GROUPS) * SLOTS
    leaf = first + x // GROUPS
    h = tl.load(heights + base + x // GROUPS + 1) + (s - ps)
    lo = leaf
    hi = leaf + 1
    found = accept
    for level in tl.static_range(SLOT_LEVELS + GROUP_LEVELS):
        width = 1 << level
        left = leaf // (2 * width) * (2 * width)
        is_left = (leaf & width) == 0
        outer = tl.where(is_left, left + 2 * width, left)
        if level < SLOT_LEVELS:
            endpoint = tl.load(heights + base + (outer - first))
        else:
            endpoint = tl.load(boundaries + group_base + outer // SLOTS)
        match = ~found & tl.where(is_left, endpoint > h, endpoint <= h)
        lo = tl.where(match, tl.where(is_left, left + width, left), lo)
        hi = tl.where(match, tl.where(is_left, left + 2 * width, left + width), hi)
        found |= match
    # Keep the exact sibling interval if it is already inside one group.
    for _ in tl.static_range(GROUP_LEVELS):
        mid = (lo + hi) // 2
        above = tl.load(boundaries + group_base + mid // SLOTS) > h
        move = hi - lo > SLOTS
        hi = tl.where(move & above, mid, hi)
        lo = tl.where(move & ~above, mid, lo)
    tl.store(interval + row, tl.where(valid, lo, 0))
    tl.store(interval + row + rows, tl.where(valid, hi, 0))
    tl.store(interval + row + rows + rows, h)
    tl.store(accepted + row, ~active | accept)


@triton.jit(do_not_specialize=["rows"], launch_metadata=launch_metadata)
def slot_kernel(
    heights,
    interval,
    verify,
    output,
    rows,
    GROUPS: tl.constexpr,
    SLOTS: tl.constexpr,
    LEVELS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    lo = tl.load(interval + row)
    hi = tl.load(interval + row + rows)
    valid = hi > lo
    h = tl.load(interval + row + rows + rows)
    group = lo // SLOTS
    base = row * (SLOTS + 1)
    for _ in tl.static_range(LEVELS):
        mid = (lo + hi) // 2
        above = tl.load(heights + base + (mid - group * SLOTS)) > h
        move = hi - lo > 1
        hi = tl.where(move & above, mid, hi)
        lo = tl.where(move & ~above, mid, lo)
    active = tl.load(verify + row).to(tl.int1)
    tl.store(
        output + row, tl.where(valid, group + (lo % SLOTS) * GROUPS, -1), mask=active
    )
