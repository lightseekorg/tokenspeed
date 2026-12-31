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

"""DeepInfer logit filtering in CuTe DSL. See thirdparty/deepinfer/LICENSE and NOTICE."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from tokenspeed_kernel.thirdparty.cute_dsl.deepinfer._common import (
    load_f32x4,
    store_f32x4,
)

THREADS = 256
SCALE = 2147483648.0


@cute.jit
def _weight(prob):
    return cutlass.min(Uint32(prob * SCALE), Uint32(0x7FFFFFFF))


@cute.jit
def row_view(matrix, row):
    start = matrix.iterator + Int64(row) * Int64(matrix.stride[0])
    return cute.make_tensor(start, cute.make_layout(matrix.shape[1]))


@cute.jit
def _load4(x, start, vocab: cutlass.Constexpr):
    if cutlass.const_expr(vocab % 8192 == 0):
        values = load_f32x4(x.iterator + start)
    else:
        values = cute.make_rmem_tensor(4, Float32)
        for j in cutlass.range_constexpr(4):
            values[j] = -float("inf")
            if start + j < vocab:
                values[j] = x[start + j]
    return values


@cute.jit
def _column(tid, vector: cutlass.Constexpr, groups: cutlass.Constexpr):
    items = cutlass.const_expr(groups // THREADS)
    return (4 * vector // items) * groups + tid * items + (4 * vector % items)


@cute.jit
def _load_tile(x, base, tid, vocab: cutlass.Constexpr, groups: cutlass.Constexpr):
    values = cute.make_rmem_tensor(32, Float32)
    for i in cutlass.range_constexpr(8):
        start = base + _column(tid, i, groups)
        v = _load4(x, start, vocab)
        for j in cutlass.range_constexpr(4):
            values[4 * i + j] = v[j]
    return values


@cute.jit
def _reduce(value, scratch, maximum: cutlass.Constexpr):
    # Match DeepInfer's descending XOR butterfly, including inter-warp edges.
    tid = cute.arch.thread_idx()[0]
    for level in cutlass.range_constexpr(8):
        delta = 128 >> level
        if cutlass.const_expr(delta >= 32):
            cute.arch.barrier()
            scratch[tid] = value
            cute.arch.barrier()
            peer = scratch[tid ^ delta]
        else:
            peer = cute.arch.shuffle_sync_bfly(value, delta)
        if cutlass.const_expr(maximum):
            value = cutlass.max(value, peer)
        else:
            value += peer
    return value


@cute.jit
def _inclusive(value, lane):
    for level in cutlass.range_constexpr(5):
        peer = cute.arch.shuffle_sync_up(value, 1 << level)
        if lane >= 1 << level:
            value += peer
    return value


@cute.jit
def scan(value, scratch):
    """Exclusive integer prefix and total over the CTA in thread order."""
    tid = cute.arch.thread_idx()[0]
    lane, warp = tid % 32, tid // 32
    partial = _inclusive(value, lane)
    cute.arch.barrier()
    if lane == 31:
        scratch[warp] = partial
    cute.arch.barrier()
    sums = _inclusive(scratch[lane % 8], lane)
    before = cute.arch.shuffle_sync(sums, cutlass.max(0, warp - 1))
    if warp == 0:
        before = Uint32(0)
    return before + partial - value, cute.arch.shuffle_sync(sums, 7)


@cute.jit
def _normalizer(x, inv, scratch, vocab: cutlass.Constexpr):
    tid = cute.arch.thread_idx()[0]
    maximum = Float32(-3.4028234663852886e38)
    total = Float32(0)
    # Changing the 8192-wide tile or the per-thread order changes the bits
    # of log(sum(exp)), hence both integer masses and the Philox modulus.
    for tile in range(cute.ceil_div(vocab, 8192)):
        values = _load_tile(x, tile * 8192, tid, vocab, 2048)
        peak = maximum
        for i in cutlass.range_constexpr(32):
            peak = cutlass.max(peak, values[i])
        peak = _reduce(peak, scratch, True)
        subtotal = Float32(0)
        for i in cutlass.range_constexpr(32):
            subtotal += cute.math.exp((values[i] - peak) * inv)
        subtotal = _reduce(subtotal, scratch, False)
        total = cute.math.fma(cute.math.exp((maximum - peak) * inv), total, subtotal)
        maximum = peak
    return maximum, -cute.math.log(total)


@cute.jit
def _prob(value, maximum, inv, offset):
    return cute.math.exp(cute.math.fma(value - maximum, inv, offset))


@cute.jit
def _key(value):
    # Reverse sortable FP32 keys so bin zero is the highest logit. Tie +/-0.
    bits = Uint32(llvm.bitcast(Uint32.mlir_type, value.ir_value()))
    key = bits ^ Uint32(0x7FFFFFFF)
    if bits > Uint32(0x80000000):
        key = bits
    if value == 0:
        key = Uint32(0x7FFFFFFF)
    return key


@cute.jit
def _threshold(
    x,
    maximum,
    inv,
    offset,
    p,
    k,
    counts,
    masses,
    scratch,
    state,
    vocab: cutlass.Constexpr,
):
    """Find the first logit group exhausting either budget, then its tie quota."""
    tid = cute.arch.thread_idx()[0]
    # Top-P uses the full (unsaturated) prefix budget. Saturating the
    # individual 31-bit weights belongs only to the final random draw.
    limit = Uint32(0xFFFFFFFF)
    if p < 1:
        limit = Uint32(p * SCALE) + Uint32(1)
    rank = Uint32(k)
    prefix = Uint32(0)
    mask = Uint32(0)
    if tid == 0:
        state[0], state[1], state[2], state[3] = prefix, rank, limit, Uint32(0)
    # Counts alone can finish as soon as an entire radix bucket fits.
    digit = Int32(0)
    while digit < 3:
        shift = Uint32(22 - 11 * digit)
        for i in cutlass.range_constexpr(8):
            counts[tid + i * THREADS] = Uint32(0)
            masses[tid + i * THREADS] = Uint32(0)
        cute.arch.barrier()
        for tile in range(cute.ceil_div(vocab, 8192)):
            values = _load_tile(x, tile * 8192, tid, vocab, 2048)
            for j in cutlass.range_constexpr(32):
                value = values[j]
                key = _key(value)
                bucket = Int32((key >> shift) & Uint32(2047))
                if (key & mask) == prefix and value > -float("inf"):
                    cute.arch.atomic_add(counts.iterator + bucket, Uint32(1))
                    if p < 1:
                        weight = Uint32(_prob(value, maximum, inv, offset) * SCALE)
                        cute.arch.atomic_add(masses.iterator + bucket, weight)
        cute.arch.barrier()
        count, mass = Uint32(0), Uint32(0)
        for i in cutlass.range_constexpr(8):
            count += counts[tid * 8 + i]
            mass += masses[tid * 8 + i]
        before_k, _ = scan(count, scratch)
        before_p, _ = scan(mass, scratch)
        if (
            before_k < rank
            and before_p < limit
            and (before_k + count >= rank or before_p + mass >= limit)
        ):
            for i in cutlass.range_constexpr(8):
                bucket = tid * 8 + i
                size, weight = counts[bucket], masses[bucket]
                if (
                    before_k < rank
                    and before_p < limit
                    and (before_k + size >= rank or before_p + weight >= limit)
                ):
                    state[0] = prefix | (Uint32(bucket) << shift)
                    state[1], state[2], state[3] = (
                        rank - before_k,
                        limit - before_p,
                        size,
                    )
                before_k += size
                before_p += weight
        cute.arch.barrier()
        prefix, rank, limit = state[0], state[1], state[2]
        mask |= Uint32(2047) << shift
        digit += 1
        if p >= 1 and rank == state[3]:
            prefix |= ~mask
            digit = Int32(3)
    bits = prefix
    if prefix <= Uint32(0x7FFFFFFF):
        bits = prefix ^ Uint32(0x7FFFFFFF)
    threshold = Float32(llvm.bitcast(Float32.mlir_type, bits.ir_value()))
    take = Int32(rank)
    if state[3] == 0:
        # The quantized row mass can fall just short of a near-one budget.
        threshold = Float32(-float("inf"))
    elif p < 1:
        unit = _prob(threshold, maximum, inv, offset)
        take = cutlass.min(
            take,
            Int32(
                cute.math.ceil(
                    cutlass.min(Float32(vocab), (Float32(limit) / SCALE) / unit)
                )
            ),
        )
    return threshold, take, Int32(state[3])


@cute.jit
def _retained(
    x,
    maximum,
    inv,
    offset,
    threshold,
    take,
    ties,
    scratch,
    reduction,
    state,
    vocab: cutlass.Constexpr,
):
    tid = cute.arch.thread_idx()[0]
    mass = Float32(0)
    cute.arch.barrier()
    if tid == 0:
        state[0] = Uint32(vocab)
    if take >= ties:
        for tile in range(cute.ceil_div(vocab, 8192)):
            values = _load_tile(x, tile * 8192, tid, vocab, 2048)
            for i in cutlass.range_constexpr(32):
                if values[i] >= threshold:
                    mass += _prob(values[i], maximum, inv, offset)
    else:
        remaining = take
        for tile in range(cute.ceil_div(vocab, 8192)):
            values = _load_tile(x, tile * 8192, tid, vocab, 2048)
            for i in cutlass.range_constexpr(4):
                start = tile * 8192 + i * 2048 + tid * 8
                count = Uint32(0)
                for j in cutlass.range_constexpr(8):
                    count += Uint32(values[i * 8 + j] == threshold)
                before, total = scan(count, scratch)
                allowed = remaining - Int32(before)
                remaining -= Int32(total)
                for j in cutlass.range_constexpr(8):
                    value = values[i * 8 + j]
                    if value == threshold:
                        if allowed == 1:
                            state[0] = Uint32(start + j)
                        allowed -= 1
                    if value > threshold or (value == threshold and allowed >= 0):
                        mass += _prob(value, maximum, inv, offset)
    mass = _reduce(mass, reduction, False)
    return offset - cute.math.log(mass), Int32(state[0])


@cute.jit
def _min_p_floor(x, maximum, gap, reduction, vocab: cutlass.Constexpr):
    # Min-P removes whole logit groups. Do not introduce a K boundary:
    # the Top-P tie quota must be computed using the original K.
    tid = cute.arch.thread_idx()[0]
    neg_floor = Float32(-float("inf"))
    removed = Float32(0)
    for tile in range(cute.ceil_div(vocab, 8192)):
        values = _load_tile(x, tile * 8192, tid, vocab, 2048)
        for i in cutlass.range_constexpr(32):
            value = values[i]
            if maximum - value <= gap:
                neg_floor = cutlass.max(neg_floor, -value)
            elif value > -float("inf"):
                removed = Float32(1)
    floor = -_reduce(neg_floor, reduction, True)
    # If only masked entries fail, preserve the unfiltered normalizer.
    if _reduce(removed, reduction, True) == 0:
        floor = Float32(-float("inf"))
    return floor


@cute.jit
def filter_logits(
    logits: cute.Tensor,
    temperatures: cute.Tensor,
    top_ps: cute.Tensor,
    top_ks: cute.Tensor,
    max_gaps: cute.Tensor,
    probs: cute.Tensor,
    eos: Int32,
    smem,
    groups: cutlass.Constexpr,
):
    row = cute.arch.block_idx()[0]
    tid = cute.arch.thread_idx()[0]
    vocab = cutlass.const_expr(logits.shape[1])
    x, out = row_view(logits, row), row_view(probs, row)
    reduction = smem.allocate_tensor(Float32, cute.make_layout(THREADS))
    counts = smem.allocate_tensor(Uint32, cute.make_layout(2048))
    masses = smem.allocate_tensor(Uint32, cute.make_layout(2048))
    scratch = smem.allocate_tensor(Uint32, cute.make_layout(8))
    state = smem.allocate_tensor(Uint32, cute.make_layout(4))
    temp, p, k = temperatures[row], top_ps[row], top_ks[row]
    if k <= 0 or k >= vocab:
        k = Int32(vocab + 1)
    if temp <= 0:
        temp, k = Float32(1), Int32(1)
    inv = Float32(1) / temp
    maximum, offset = _normalizer(x, inv, reduction, vocab)
    masked = offset == Float32(float("inf"))
    gap = max_gaps[row]
    threshold = Float32(-float("inf"))
    cut = Int32(vocab)
    if not masked and (p < 1 or k < vocab or gap < float("inf")):
        take, ties = Int32(vocab), Int32(vocab)
        if k == 1:
            threshold, take = maximum, Int32(1)
        elif p < 1 or k < vocab:
            # Round up: truncating before multiplying by K can skip Top-P
            # when many tied tokens collectively lose a full token of mass.
            if p < 1 and k < vocab:
                upper = Uint64(cute.math.ceil(cute.math.exp(offset) * SCALE))
                if upper * Uint64(k) < Uint64(p * SCALE) + Uint64(1):
                    p = Float32(1)
            threshold, take, ties = _threshold(
                x, maximum, inv, offset, p, k, counts, masses, scratch, state, vocab
            )
        if maximum - threshold > gap:
            floor = _min_p_floor(x, maximum, gap, reduction, vocab)
            if floor > threshold:
                threshold, take, ties = floor, Int32(vocab), Int32(vocab)
        if p < 1 or k < vocab or threshold > -float("inf"):
            offset, cut = _retained(
                x,
                maximum,
                inv,
                offset,
                threshold,
                take,
                ties,
                scratch,
                reduction,
                state,
                vocab,
            )
    items = cutlass.const_expr(groups // THREADS)
    totals = cute.make_rmem_tensor(items, Uint32)
    totals.fill(0)
    for tile in range(cute.ceil_div(vocab, 8192)):
        values = _load_tile(x, tile * 8192, tid, vocab, groups)
        for i in cutlass.range_constexpr(8):
            start = tile * 8192 + _column(tid, i, groups)
            result = cute.make_rmem_tensor(4, Float32)
            for j in cutlass.range_constexpr(4):
                value = values[i * 4 + j]
                prob = Float32(0)
                if masked:
                    prob = Float32(start + j == eos)
                elif value > threshold or (value == threshold and start + j <= cut):
                    prob = _prob(value, maximum, inv, offset)
                totals[(i * 4 + j) % items] += _weight(prob)
                result[j] = prob
            if cutlass.const_expr(vocab % 8192 == 0):
                store_f32x4(out.iterator + start, result)
            else:
                for j in cutlass.range_constexpr(4):
                    if start + j < vocab:
                        out[start + j] = result[j]
    return totals, masked
