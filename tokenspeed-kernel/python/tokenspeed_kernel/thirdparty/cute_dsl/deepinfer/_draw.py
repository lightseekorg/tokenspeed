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

"""Philox and the two-level DeepInfer integer coupling. See thirdparty/deepinfer/LICENSE and NOTICE."""

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Int32, Int64, Uint32, Uint64
from cutlass.utils import SmemAllocator
from tokenspeed_kernel.thirdparty.cute_dsl.deepinfer._common import load_u32x4
from tokenspeed_kernel.thirdparty.cute_dsl.deepinfer._filter import (
    FLAG_MASKED,
    THREADS,
    _weight,
    row_view,
    scan,
    split_view,
)


@cute.jit
def _philox(seed, sequence, counter):
    k0, k1 = Uint32(seed), Uint32(seed >> 32)
    a, b = Uint32(counter), Uint32(counter >> 32)
    c, d = Uint32(sequence), Uint32(sequence >> 32)
    for _ in cutlass.range_constexpr(10):
        u = Uint64(a) * Uint64(0xD2511F53)
        v = Uint64(c) * Uint64(0xCD9E8D57)
        a, b, c, d = (
            Uint32(v >> 32) ^ b ^ k0,
            Uint32(v),
            Uint32(u >> 32) ^ d ^ k1,
            Uint32(u),
        )
        k0 += Uint32(0x9E3779B9)
        k1 += Uint32(0xBB67AE85)
    return a, b, c, d


@cute.jit
def _draw(seed, position, mass, wide: cutlass.Constexpr):
    # Rejection modulo reads each Philox block in order, high word first.
    seq = Uint64(position) * Uint64(3)
    maximum = Uint64(0xFFFFFFFF)
    if cutlass.const_expr(wide):
        seq += Uint64(2)
        maximum = ~Uint64(0)
    limit = Uint64(mass)
    cutoff = maximum - maximum % limit
    word = cutoff
    counter = Uint64(0)
    while word >= cutoff:
        a, b, c, d = _philox(Uint64(seed), seq, counter)
        counter += Uint64(1)
        if cutlass.const_expr(wide):
            word = (Uint64(a) << 32) | Uint64(b)
            if word >= cutoff:
                word = (Uint64(c) << 32) | Uint64(d)
        else:
            word = Uint64(a)
            if word >= cutoff:
                word = Uint64(b)
            if word >= cutoff:
                word = Uint64(c)
            if word >= cutoff:
                word = Uint64(d)
    return Int64(word % limit)


@cute.jit
def _sum_group_totals(
    part: cute.Tensor,
    local_row,
    num_splits: cutlass.Constexpr,
    groups: cutlass.Constexpr,
    hist_width: cutlass.Constexpr,
):
    """Deterministically sum chunk-local uint32 group totals in split order 0..S-1."""
    tid = cute.arch.thread_idx()[0]
    items = cutlass.const_expr(groups // THREADS)
    totals = cute.make_rmem_tensor(items, Uint32)
    totals.fill(0)
    for s in cutlass.range_constexpr(num_splits):
        ps = split_view(part, local_row, s, hist_width)
        for v in cutlass.range_constexpr(items // 4):
            vec4 = load_u32x4(ps.iterator + tid * items + v * 4)
            for j in cutlass.range_constexpr(4):
                totals[v * 4 + j] += vec4[j]
    return totals


@cute.jit
def _cdf(totals, cdf, scratch):
    tid = cute.arch.thread_idx()[0]
    items = cutlass.const_expr(cute.size(totals))
    for i in cutlass.range_constexpr(1, items):
        totals[i] += totals[i - 1]
    before, total = scan(totals[items - 1], scratch)
    if tid == 0:
        cdf[0] = Uint32(0)
    for i in cutlass.range_constexpr(items):
        cdf[tid * items + i + 1] = before + totals[i]
    cute.arch.barrier()
    return Int64(total)


@cute.jit
def _slots(
    row,
    group,
    cdf,
    scratch,
    vocab: cutlass.Constexpr,
    groups: cutlass.Constexpr,
    slots: cutlass.Constexpr,
):
    tid = cute.arch.thread_idx()[0]
    carry = Uint32(0)
    for i in range(cute.ceil_div(slots, THREADS)):
        slot = i * THREADS + tid
        col = group + slot * groups
        weight = Uint32(0)
        if col < vocab:
            weight = _weight(row[col])
        before, total = scan(weight, scratch)
        if slot < slots:
            cdf[slot + 1] = carry + before + weight
        carry += total
    cute.arch.barrier()


@cute.jit
def _bisect(boundaries, height, lo, hi):
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if Int64(boundaries[mid]) > height:
            hi = mid
        else:
            lo = mid
    return lo


@cute.jit
def _paired(boundaries, height, index, size: cutlass.Constexpr):
    # Climb until a sibling straddles h. Its endpoints bracket h, even
    # though the signed prefix heights inside that subtree need not be sorted.
    width = Int32(1)
    lo, hi = Int32(-1), Int32(0)
    while width < size and lo < 0:
        start = index & -(2 * width)
        if (index & width) == 0:
            if boundaries[start + 2 * width] > height:
                lo, hi = start + width, start + 2 * width
        elif boundaries[start] <= height:
            lo, hi = start, start + width
        width *= 2
    return _bisect(boundaries, height, lo, hi)


@cute.jit
def _heights(cp, cq, zp, zq, start, out, size: cutlass.Constexpr):
    tid = cute.arch.thread_idx()[0]
    for i in range(tid, size + 1, THREADS):
        # Each global product fits int64 for normalized distributions.
        out[i] = start + (zq * Int64(cp[i]) - zp * Int64(cq[i]))
    cute.arch.barrier()


@cute.jit
def _verify(
    p,
    q,
    x,
    seed,
    pos,
    cp,
    zp,
    totals_q,
    scratch,
    cq,
    outer,
    inner,
):
    """Pair the rejected suffix of q[x] with a positive edge of the target."""
    vocab = cutlass.const_expr(cute.size(p))
    groups = cutlass.const_expr(cute.size(outer) - 1)
    slots = cutlass.const_expr(cute.size(inner) - 1)
    zq = _cdf(totals_q, cq, scratch)
    px = zq * Int64(_weight(p[x]))
    qx = zp * Int64(_weight(q[x]))
    # Invalid proposals must never enter rejection modulo zero.
    s = Int64(-1)
    if qx > 0:
        s = _draw(seed, pos, qx, True)
    token = x
    if s < 0:
        token = Int32(-1)
    elif s >= px:
        # H = Zq * prefix_p - Zp * prefix_q. Reuse the two CDF buffers
        # for slots after recording the heights at all group boundaries.
        _heights(cp, cq, zp, zq, Int64(0), outer, groups)
        group, slot = x % groups, x // groups
        _slots(p, group, cp, scratch, vocab, groups, slots)
        _slots(q, group, cq, scratch, vocab, groups, slots)
        _heights(cp, cq, zp, zq, outer[group], inner, slots)
        h = inner[slot + 1] + (s - px)
        target = _paired(inner, h, slot, slots)
        if target < 0:
            group = _paired(outer, h, group, groups)
            _slots(p, group, cp, scratch, vocab, groups, slots)
            _slots(q, group, cq, scratch, vocab, groups, slots)
            _heights(cp, cq, zp, zq, outer[group], inner, slots)
            target = _bisect(inner, h, Int32(0), Int32(slots))
        token = group + target * groups
    return token, (s >= 0) & (s < px)


@cute.kernel
def draw_or_verify(
    probs: cute.Tensor,
    seeds: cute.Tensor,
    positions: cute.Tensor,
    draft_probs,
    draft_ids,
    verify,
    row_u32: cute.Tensor,
    part_p: cute.Tensor,
    part_q,
    ids: cute.Tensor,
    accepted,
    row_offset: Int32,
    eos: Int32,
    num_splits: cutlass.Constexpr,
    groups: cutlass.Constexpr,
    slots: cutlass.Constexpr,
    hist_width: cutlass.Constexpr,
):
    """Stage 7: sum chunk group totals and run exact two-level integer draw/verify."""
    local_row = cute.arch.block_idx()[0]
    tid = cute.arch.thread_idx()[0]
    global_row = Int64(row_offset) + Int64(local_row)
    vocab = cutlass.const_expr(probs.shape[1])

    smem = SmemAllocator()
    scratch = smem.allocate_tensor(Uint32, cute.make_layout(8))
    cp = smem.allocate_tensor(Uint32, cute.make_layout(max(groups, slots) + 1))

    ru = row_view(row_u32, local_row)
    masked = Boolean((Uint32(ru[4]) & Uint32(FLAG_MASKED)) != Uint32(0))

    p = row_view(probs, global_row)
    seed = seeds[global_row]
    pos = positions[global_row]
    active = Boolean(False)
    if cutlass.const_expr(verify is not None):
        active = Boolean(verify[global_row])
        cq = smem.allocate_tensor(Uint32, cute.make_layout(max(groups, slots) + 1))
        outer = smem.allocate_tensor(Int64, cute.make_layout(groups + 1))
        inner = smem.allocate_tensor(Int64, cute.make_layout(slots + 1))

    token = Int32(eos)
    ok = Boolean(False)
    if not masked:
        totals_p = _sum_group_totals(part_p, local_row, num_splits, groups, hist_width)
        zp = _cdf(totals_p, cp, scratch)
        if zp == 0:
            token = Int32(-1)
        elif not active:
            draw = _draw(seed, pos, zp, False)
            group = _bisect(cp, draw, Int32(0), Int32(groups))
            remainder = draw - Int64(cp[group])
            _slots(p, group, cp, scratch, vocab, groups, slots)
            token = group + groups * _bisect(cp, remainder, Int32(0), Int32(slots))
            ok = Boolean(True)
        elif cutlass.const_expr(verify is not None):
            totals_q = _sum_group_totals(
                part_q, local_row, num_splits, groups, hist_width
            )
            token, ok = _verify(
                p,
                row_view(draft_probs, global_row),
                draft_ids[global_row],
                seed,
                pos,
                cp,
                zp,
                totals_q,
                scratch,
                cq,
                outer,
                inner,
            )
    if tid == 0:
        ids[global_row] = token
        if cutlass.const_expr(verify is not None):
            accepted[global_row] = ok
