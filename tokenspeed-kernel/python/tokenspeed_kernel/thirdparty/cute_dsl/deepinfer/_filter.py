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

"""Deterministic multi-CTA Split-V DeepInfer logit filtering in CuTe DSL.

See thirdparty/deepinfer/LICENSE and NOTICE.
"""

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.utils import SmemAllocator
from tokenspeed_kernel.thirdparty.cute_dsl.deepinfer._common import (
    load_f32x4,
    load_u32x4,
    store_f32x4,
    store_u32x4,
)

THREADS = 256
SCALE = 2147483648.0
_NEG_FLT_MAX = -3.4028234663852886e38
# exp(-22.0) * 2**31 ~= 0.599 < 1.0, so its truncated uint32 weight is 0 even
# under ex2.approx rounding error. Counts stay outside this guard.
_ZERO_WEIGHT_LOG_PROB = -22.0

# Row-state flag bits stored in row_u32[local_row, 4].
FLAG_MASKED = 1
FLAG_RADIX_DONE = 2
FLAG_NEED_RETAINED = 4
FLAG_NEED_RADIX = 8
FLAG_NEED_MINP = 16


@cute.jit
def _weight(prob):
    return cutlass.min(Uint32(prob * SCALE), Uint32(0x7FFFFFFF))


@cute.jit
def row_view(matrix, row):
    start = matrix.iterator + Int64(row) * Int64(matrix.stride[0])
    return cute.make_tensor(start, cute.make_layout(matrix.shape[1]))


@cute.jit
def split_view(tensor, local_row, split, width: cutlass.Constexpr):
    """Return a 1D view of [chunk_rows, num_splits, width] with Int64 offset."""
    offset = Int64(local_row) * Int64(tensor.stride[0]) + Int64(split) * Int64(
        tensor.stride[1]
    )
    return cute.make_tensor(tensor.iterator + offset, cute.make_layout(width))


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


@cute.kernel
def norm_chunk(
    logits: cute.Tensor,
    temperatures: cute.Tensor,
    chunk_f32: cute.Tensor,
    row_offset: Int32,
    vocab: cutlass.Constexpr,
    num_splits: cutlass.Constexpr,
    chunk_tiles: cutlass.Constexpr,
):
    """Stage 1: per-(row, split) local maximum and shifted exponential sum."""
    local_row = cute.arch.block_idx()[0]
    split = cute.arch.block_idx()[1]
    tid = cute.arch.thread_idx()[0]
    global_row = Int64(row_offset) + Int64(local_row)
    total_tiles = cutlass.const_expr((vocab + 8191) // 8192)

    smem = SmemAllocator()
    scratch = smem.allocate_tensor(Float32, cute.make_layout(THREADS))

    temp = Float32(temperatures[global_row])
    if temp <= Float32(0):
        temp = Float32(1)
    inv = Float32(1) / temp

    x = row_view(logits, global_row)
    maximum = Float32(_NEG_FLT_MAX)
    total = Float32(0)
    for t_off in cutlass.range_constexpr(chunk_tiles):
        tile = split * chunk_tiles + t_off
        if tile < total_tiles:
            values = _load_tile(x, tile * 8192, tid, vocab, 2048)
            peak = maximum
            for i in cutlass.range_constexpr(32):
                peak = cutlass.max(peak, values[i])
            peak = _reduce(peak, scratch, True)
            subtotal = Float32(0)
            for i in cutlass.range_constexpr(32):
                subtotal += cute.math.exp((values[i] - peak) * inv)
            subtotal = _reduce(subtotal, scratch, False)
            total = cute.math.fma(
                cute.math.exp((maximum - peak) * inv), total, subtotal
            )
            maximum = peak

    if tid == 0:
        cf = row_view(chunk_f32, local_row)
        cf[split] = maximum
        cf[num_splits + split] = total


@cute.kernel
def radix_hist_chunk(
    logits: cute.Tensor,
    temperatures: cute.Tensor,
    top_ps: cute.Tensor,
    top_ks: cute.Tensor,
    max_gaps: cute.Tensor,
    chunk_f32: cute.Tensor,
    chunk_u32: cute.Tensor,
    row_f32: cute.Tensor,
    row_u32: cute.Tensor,
    hist_c: cute.Tensor,
    hist_m: cute.Tensor,
    row_offset: Int32,
    vocab: cutlass.Constexpr,
    num_splits: cutlass.Constexpr,
    chunk_tiles: cutlass.Constexpr,
    hist_width: cutlass.Constexpr,
    digit: cutlass.Constexpr,
    priv_copies: cutlass.Constexpr,
):
    """Stage 2/3/4 chunk scan: fused norm reduce (digit 0), Min-P floor, radix histogram."""
    local_row = cute.arch.block_idx()[0]
    split = cute.arch.block_idx()[1]
    tid = cute.arch.thread_idx()[0]
    global_row = Int64(row_offset) + Int64(local_row)
    total_tiles = cutlass.const_expr((vocab + 8191) // 8192)
    bins = cutlass.const_expr(1024 if digit == 0 else 2048)
    copies = cutlass.const_expr(priv_copies if digit == 0 else 1)

    smem = SmemAllocator()
    counts = smem.allocate_tensor(Uint32, cute.make_layout(copies * bins))
    masses = smem.allocate_tensor(Uint32, cute.make_layout(copies * bins))
    f32_scratch = smem.allocate_tensor(Float32, cute.make_layout(THREADS))
    bcast_f32 = smem.allocate_tensor(Float32, cute.make_layout(6))
    bcast_u32 = smem.allocate_tensor(Uint32, cute.make_layout(4))

    cf = row_view(chunk_f32, local_row)
    cu = row_view(chunk_u32, local_row)
    rf = row_view(row_f32, local_row)
    ru = row_view(row_u32, local_row)

    maximum = Float32(_NEG_FLT_MAX)
    offset = Float32(0)
    inv = Float32(1)
    eff_p = Float32(1)
    gap = Float32(float("inf"))
    prefix = Uint32(0)
    need_radix = Boolean(False)
    need_minp = Boolean(False)

    if cutlass.const_expr(digit == 0):
        # Deterministic fixed-order 0..S-1 reduction of Stage-1 chunk stats,
        # eliminating a separate norm-reduce kernel launch.
        if tid == 0:
            temp = Float32(temperatures[global_row])
            p = Float32(top_ps[global_row])
            k = Int32(top_ks[global_row])
            if k <= Int32(0) or k >= Int32(vocab):
                k = Int32(vocab + 1)
            if temp <= Float32(0):
                temp = Float32(1)
                k = Int32(1)
            inv_r = Float32(1) / temp
            gap_r = Float32(max_gaps[global_row])

            m_all = Float32(_NEG_FLT_MAX)
            for s in cutlass.range_constexpr(num_splits):
                m_all = cutlass.max(m_all, Float32(cf[s]))
            z_all = Float32(0)
            for s in cutlass.range_constexpr(num_splits):
                m_s = Float32(cf[s])
                s_s = Float32(cf[num_splits + s])
                z_all = cute.math.fma(cute.math.exp((m_s - m_all) * inv_r), s_s, z_all)
            off_r = -cute.math.log(z_all)
            masked_r = Boolean(off_r == Float32(float("inf")))

            ep_r = Float32(p)
            if (
                (not masked_r)
                and ep_r < Float32(1)
                and k < Int32(vocab)
                and k > Int32(1)
            ):
                upper = Uint64(cute.math.ceil(cute.math.exp(off_r) * SCALE))
                if upper * Uint64(k) < Uint64(ep_r * SCALE) + Uint64(1):
                    ep_r = Float32(1)

            nr = Boolean(
                (not masked_r)
                and (ep_r < Float32(1) or k < Int32(vocab))
                and (k > Int32(1))
            )
            nm = Boolean((not masked_r) and (gap_r < Float32(float("inf"))))

            flags = Uint32(0)
            if masked_r:
                flags = flags | Uint32(FLAG_MASKED)
            if not nr:
                flags = flags | Uint32(FLAG_RADIX_DONE)
            if nr:
                flags = flags | Uint32(FLAG_NEED_RADIX)
            if nm:
                flags = flags | Uint32(FLAG_NEED_MINP)

            thresh_init = Float32(-float("inf"))
            take_init = Uint32(vocab)
            if (not masked_r) and k == Int32(1):
                thresh_init = m_all
                take_init = Uint32(1)

            lim_init = Uint32(0xFFFFFFFF)
            if ep_r < Float32(1):
                lim_init = Uint32(ep_r * SCALE) + Uint32(1)

            if split == 0:
                rf[0] = m_all
                rf[1] = off_r
                rf[2] = inv_r
                rf[3] = ep_r
                rf[4] = thresh_init
                rf[5] = Float32(-float("inf"))
                ru[0] = Uint32(0)
                ru[1] = Uint32(k)
                ru[2] = lim_init
                ru[3] = Uint32(0)
                ru[4] = flags
                ru[5] = Uint32(k)
                ru[6] = take_init
                ru[7] = Uint32(vocab)

            bcast_f32[0] = m_all
            bcast_f32[1] = off_r
            bcast_f32[2] = inv_r
            bcast_f32[3] = ep_r
            bcast_f32[4] = gap_r
            bcast_u32[0] = Uint32(1) if nr else Uint32(0)
            bcast_u32[1] = Uint32(1) if nm else Uint32(0)
        cute.arch.barrier()
        maximum = Float32(bcast_f32[0])
        offset = Float32(bcast_f32[1])
        inv = Float32(bcast_f32[2])
        eff_p = Float32(bcast_f32[3])
        gap = Float32(bcast_f32[4])
        need_radix = Boolean(Uint32(bcast_u32[0]) != Uint32(0))
        need_minp = Boolean(Uint32(bcast_u32[1]) != Uint32(0))
    else:
        flags = Uint32(ru[4])
        active = Uint32(cu[num_splits + split])
        need_radix = Boolean(
            ((flags & Uint32(FLAG_RADIX_DONE)) == Uint32(0)) and (active != Uint32(0))
        )
        if need_radix:
            maximum = Float32(rf[0])
            offset = Float32(rf[1])
            inv = Float32(rf[2])
            eff_p = Float32(rf[3])
            prefix = Uint32(ru[0])

    if need_radix or need_minp:
        if need_radix:
            for i in cutlass.range_constexpr(copies * bins // THREADS):
                idx = tid + i * THREADS
                counts[idx] = Uint32(0)
                if eff_p < Float32(1):
                    masses[idx] = Uint32(0)
            cute.arch.barrier()

        x = row_view(logits, global_row)
        shift = cutlass.const_expr(22 - 11 * digit)
        mask = cutlass.const_expr(
            0 if digit == 0 else (0xFFC00000 if digit == 1 else 0xFFFFF800)
        )
        copy_id = (
            Int32((tid // 32) % copies) if cutlass.const_expr(copies > 1) else Int32(0)
        )
        priv_base = copy_id * bins

        neg_floor = Float32(-float("inf"))
        removed = Float32(0)

        for t_off in cutlass.range_constexpr(chunk_tiles):
            tile = split * chunk_tiles + t_off
            if tile < total_tiles:
                values = _load_tile(x, tile * 8192, tid, vocab, 2048)
                for j in cutlass.range_constexpr(32):
                    value = values[j]
                    if cutlass.const_expr(digit == 0):
                        if need_minp:
                            if maximum - value <= gap:
                                neg_floor = cutlass.max(neg_floor, -value)
                            elif value > Float32(-float("inf")):
                                removed = Float32(1)
                    if need_radix and value > Float32(-float("inf")):
                        key = _key(value)
                        matches = Boolean(True)
                        if cutlass.const_expr(digit > 0):
                            matches = Boolean((key & Uint32(mask)) == prefix)
                        if matches:
                            bucket = Int32((key >> Uint32(shift)) & Uint32(bins - 1))
                            slot_idx = priv_base + bucket
                            cute.arch.atomic_add(counts.iterator + slot_idx, Uint32(1))
                            if eff_p < Float32(1):
                                z = cute.math.fma(value - maximum, inv, offset)
                                if z > Float32(_ZERO_WEIGHT_LOG_PROB):
                                    weight = Uint32(cute.math.exp(z) * SCALE)
                                    cute.arch.atomic_add(
                                        masses.iterator + slot_idx, weight
                                    )

        if cutlass.const_expr(digit == 0):
            if need_minp:
                c_floor = -_reduce(neg_floor, f32_scratch, True)
                c_rem = _reduce(removed, f32_scratch, True)
                if tid == 0:
                    cf[2 * num_splits + split] = c_floor
                    cu[split] = Uint32(1) if c_rem != Float32(0) else Uint32(0)

        if need_radix:
            cute.arch.barrier()
            hc = split_view(hist_c, local_row, split, hist_width)
            hm = split_view(hist_m, local_row, split, hist_width)
            for i in cutlass.range_constexpr(bins // THREADS):
                b = tid + i * THREADS
                c_sum = Uint32(0)
                m_sum = Uint32(0)
                for c in cutlass.range_constexpr(copies):
                    c_sum += counts[c * bins + b]
                    if eff_p < Float32(1):
                        m_sum += masses[c * bins + b]
                hc[b] = c_sum
                if eff_p < Float32(1):
                    hm[b] = m_sum


@cute.kernel
def radix_reduce(
    max_gaps: cute.Tensor,
    chunk_f32: cute.Tensor,
    chunk_u32: cute.Tensor,
    row_f32: cute.Tensor,
    row_u32: cute.Tensor,
    hist_c: cute.Tensor,
    hist_m: cute.Tensor,
    row_offset: Int32,
    vocab: cutlass.Constexpr,
    num_splits: cutlass.Constexpr,
    hist_width: cutlass.Constexpr,
    digit: cutlass.Constexpr,
):
    """Stage 2/3/4 deterministic cross-split radix & Min-P reduction."""
    local_row = cute.arch.block_idx()[0]
    tid = cute.arch.thread_idx()[0]
    global_row = Int64(row_offset) + Int64(local_row)
    bins = cutlass.const_expr(1024 if digit == 0 else 2048)
    items = cutlass.const_expr(bins // THREADS)

    smem = SmemAllocator()
    scratch = smem.allocate_tensor(Uint32, cute.make_layout(8))
    state = smem.allocate_tensor(Uint32, cute.make_layout(5))

    cf = row_view(chunk_f32, local_row)
    cu = row_view(chunk_u32, local_row)
    rf = row_view(row_f32, local_row)
    ru = row_view(row_u32, local_row)

    flags = Uint32(ru[4])
    run_radix = Boolean((flags & Uint32(FLAG_RADIX_DONE)) == Uint32(0))

    if cutlass.const_expr(digit == 0):
        # Reduce Min-P floor across splits in fixed 0..S-1 order, including
        # Min-P-only rows where radix_done is already set.
        if (flags & Uint32(FLAG_NEED_MINP)) != Uint32(0) and tid == 0:
            floor = Float32(float("inf"))
            any_rem = Uint32(0)
            for s in cutlass.range_constexpr(num_splits):
                floor = cutlass.min(floor, Float32(cf[2 * num_splits + s]))
                any_rem = any_rem | Uint32(cu[s])
            if any_rem == Uint32(0):
                floor = Float32(-float("inf"))
            rf[5] = floor

        if (not run_radix) and tid == 0:
            masked = Boolean((flags & Uint32(FLAG_MASKED)) != Uint32(0))
            if not masked:
                thresh = Float32(rf[4])
                if (flags & Uint32(FLAG_NEED_MINP)) != Uint32(0):
                    m_all = Float32(rf[0])
                    gap = Float32(max_gaps[global_row])
                    floor = Float32(rf[5])
                    if m_all - thresh > gap and floor > thresh:
                        thresh = floor
                        rf[4] = thresh
                        ru[6] = Uint32(vocab)
                        ru[7] = Uint32(vocab)
                if thresh > Float32(-float("inf")):
                    ru[4] = flags | Uint32(FLAG_NEED_RETAINED)

    if run_radix:
        prefix = Uint32(ru[0])
        rank = Uint32(ru[1])
        limit = Uint32(ru[2])
        eff_p = Float32(rf[3])
        shift = cutlass.const_expr(22 - 11 * digit)

        c_reg = cute.make_rmem_tensor(items, Uint32)
        m_reg = cute.make_rmem_tensor(items, Uint32)
        c_reg.fill(0)
        m_reg.fill(0)

        for s in cutlass.range_constexpr(num_splits):
            use_split = Boolean(True)
            if cutlass.const_expr(digit > 0):
                use_split = Boolean(Uint32(cu[num_splits + s]) != Uint32(0))
            if use_split:
                hc = split_view(hist_c, local_row, s, hist_width)
                hm = split_view(hist_m, local_row, s, hist_width)
                for v in cutlass.range_constexpr(items // 4):
                    base_b = tid * items + v * 4
                    cv = load_u32x4(hc.iterator + base_b)
                    for j in cutlass.range_constexpr(4):
                        c_reg[v * 4 + j] += cv[j]
                    if eff_p < Float32(1):
                        mv = load_u32x4(hm.iterator + base_b)
                        for j in cutlass.range_constexpr(4):
                            m_reg[v * 4 + j] += mv[j]

        count = Uint32(0)
        mass = Uint32(0)
        for i in cutlass.range_constexpr(items):
            count += c_reg[i]
            mass += m_reg[i]

        before_k, _ = scan(count, scratch)
        before_p, _ = scan(mass, scratch)

        if tid == 0:
            state[0] = prefix
            state[1] = rank
            state[2] = limit
            state[3] = Uint32(0)
            state[4] = Uint32(0xFFFFFFFF)
        cute.arch.barrier()

        if (
            before_k < rank
            and before_p < limit
            and (before_k + count >= rank or before_p + mass >= limit)
        ):
            for i in cutlass.range_constexpr(items):
                bucket = tid * items + i
                size = c_reg[i]
                weight = m_reg[i]
                if (
                    before_k < rank
                    and before_p < limit
                    and (before_k + size >= rank or before_p + weight >= limit)
                ):
                    state[0] = prefix | (Uint32(bucket) << Uint32(shift))
                    state[1] = rank - before_k
                    state[2] = limit - before_p
                    state[3] = size
                    state[4] = Uint32(bucket)
                before_k += size
                before_p += weight
        cute.arch.barrier()

        if tid == 0:
            new_prefix = Uint32(state[0])
            new_rank = Uint32(state[1])
            new_limit = Uint32(state[2])
            new_size = Uint32(state[3])
            win_bin = Uint32(state[4])

            for s in cutlass.range_constexpr(num_splits):
                prev_active = Boolean(True)
                if cutlass.const_expr(digit > 0):
                    prev_active = Boolean(Uint32(cu[num_splits + s]) != Uint32(0))
                nxt = Uint32(0)
                if prev_active and win_bin != Uint32(0xFFFFFFFF):
                    hc = split_view(hist_c, local_row, s, hist_width)
                    if Uint32(hc[Int32(win_bin)]) > Uint32(0):
                        nxt = Uint32(1)
                cu[num_splits + s] = nxt

            early_k_done = Boolean(
                eff_p >= Float32(1) and new_rank == new_size and new_size > Uint32(0)
            )
            empty_done = Boolean(new_size == Uint32(0))
            is_final = Boolean(
                cutlass.const_expr(digit == 2) or early_k_done or empty_done
            )

            if not is_final:
                ru[0] = new_prefix
                ru[1] = new_rank
                ru[2] = new_limit
                ru[3] = new_size
            else:
                if early_k_done:
                    done_mask = cutlass.const_expr(
                        0xFFC00000
                        if digit == 0
                        else (0xFFFFF800 if digit == 1 else 0xFFFFFFFF)
                    )
                    new_prefix = new_prefix | (~Uint32(done_mask))

                bits = Uint32(new_prefix)
                if new_prefix <= Uint32(0x7FFFFFFF):
                    bits = new_prefix ^ Uint32(0x7FFFFFFF)
                threshold = Float32(llvm.bitcast(Float32.mlir_type, bits.ir_value()))
                take = Int32(new_rank)
                ties = Int32(new_size)

                if empty_done:
                    threshold = Float32(-float("inf"))
                    take = Int32(vocab)
                    ties = Int32(vocab)
                elif eff_p < Float32(1):
                    m_all = Float32(rf[0])
                    off_r = Float32(rf[1])
                    inv_r = Float32(rf[2])
                    unit = _prob(threshold, m_all, inv_r, off_r)
                    take = cutlass.min(
                        take,
                        Int32(
                            cute.math.ceil(
                                cutlass.min(
                                    Float32(vocab), (Float32(new_limit) / SCALE) / unit
                                )
                            )
                        ),
                    )

                if (flags & Uint32(FLAG_NEED_MINP)) != Uint32(0):
                    m_all = Float32(rf[0])
                    gap = Float32(max_gaps[global_row])
                    floor = Float32(rf[5])
                    if m_all - threshold > gap and floor > threshold:
                        threshold = floor
                        take = Int32(vocab)
                        ties = Int32(vocab)

                new_flags = flags | Uint32(FLAG_RADIX_DONE)
                if threshold > Float32(-float("inf")):
                    new_flags = new_flags | Uint32(FLAG_NEED_RETAINED)
                rf[4] = threshold
                ru[4] = new_flags
                ru[6] = Uint32(take)
                ru[7] = Uint32(ties)


@cute.kernel
def retained_chunk(
    logits: cute.Tensor,
    chunk_f32: cute.Tensor,
    chunk_u32: cute.Tensor,
    row_f32: cute.Tensor,
    row_u32: cute.Tensor,
    row_offset: Int32,
    vocab: cutlass.Constexpr,
    num_splits: cutlass.Constexpr,
    chunk_tiles: cutlass.Constexpr,
):
    """Stage 5: per-chunk retained mass (x > threshold) and tie count (x == threshold)."""
    local_row = cute.arch.block_idx()[0]
    split = cute.arch.block_idx()[1]
    tid = cute.arch.thread_idx()[0]
    global_row = Int64(row_offset) + Int64(local_row)
    total_tiles = cutlass.const_expr((vocab + 8191) // 8192)

    ru = row_view(row_u32, local_row)
    flags = ru[4]
    if (flags & Uint32(FLAG_NEED_RETAINED)) != Uint32(0):
        rf = row_view(row_f32, local_row)
        cf = row_view(chunk_f32, local_row)
        cu = row_view(chunk_u32, local_row)
        threshold = rf[4]
        if cf[split] < threshold:
            if tid == 0:
                cf[3 * num_splits + split] = Float32(0)
                cu[2 * num_splits + split] = Uint32(0)
        else:
            smem = SmemAllocator()
            f32_scratch = smem.allocate_tensor(Float32, cute.make_layout(THREADS))
            u32_scratch = smem.allocate_tensor(Uint32, cute.make_layout(8))

            maximum = rf[0]
            offset = rf[1]
            inv = rf[2]
            x = row_view(logits, global_row)

            gt_mass = Float32(0)
            eq_cnt = Uint32(0)
            for t_off in cutlass.range_constexpr(chunk_tiles):
                tile = split * chunk_tiles + t_off
                if tile < total_tiles:
                    values = _load_tile(x, tile * 8192, tid, vocab, 2048)
                    for j in cutlass.range_constexpr(32):
                        val = values[j]
                        if val > threshold:
                            gt_mass += _prob(val, maximum, inv, offset)
                        elif val == threshold:
                            eq_cnt += Uint32(1)

            gt_mass = _reduce(gt_mass, f32_scratch, False)
            _, eq_total = scan(eq_cnt, u32_scratch)
            if tid == 0:
                cf[3 * num_splits + split] = gt_mass
                cu[2 * num_splits + split] = eq_total


@cute.kernel
def write_totals_chunk(
    logits: cute.Tensor,
    probs: cute.Tensor,
    draft_probs,
    verify,
    chunk_f32: cute.Tensor,
    chunk_u32: cute.Tensor,
    row_f32: cute.Tensor,
    row_u32: cute.Tensor,
    part_p: cute.Tensor,
    part_q,
    row_offset: Int32,
    eos: Int32,
    vocab: cutlass.Constexpr,
    num_splits: cutlass.Constexpr,
    chunk_tiles: cutlass.Constexpr,
    groups: cutlass.Constexpr,
    hist_width: cutlass.Constexpr,
):
    """Stage 6: fused retained reduce, parallel probs writeout, and chunk group totals."""
    local_row = cute.arch.block_idx()[0]
    split = cute.arch.block_idx()[1]
    tid = cute.arch.thread_idx()[0]
    global_row = Int64(row_offset) + Int64(local_row)
    total_tiles = cutlass.const_expr((vocab + 8191) // 8192)

    smem = SmemAllocator()
    u32_scratch = smem.allocate_tensor(Uint32, cute.make_layout(8))
    bcast_f32 = smem.allocate_tensor(Float32, cute.make_layout(5))
    bcast_i32 = smem.allocate_tensor(Int32, cute.make_layout(5))

    cf = row_view(chunk_f32, local_row)
    cu = row_view(chunk_u32, local_row)
    rf = row_view(row_f32, local_row)
    ru = row_view(row_u32, local_row)

    # Deterministic fixed-order 0..S-1 retained reduction + chunk tie partition.
    if tid == 0:
        flags = Uint32(ru[4])
        masked_r = Boolean((flags & Uint32(FLAG_MASKED)) != Uint32(0))
        need_ret_r = Boolean((flags & Uint32(FLAG_NEED_RETAINED)) != Uint32(0))
        m_all = Float32(rf[0])
        off_r = Float32(rf[1])
        inv_r = Float32(rf[2])
        thresh_r = Float32(rf[4])
        take_r = Int32(ru[6])

        final_off = Float32(off_r)
        tie_mode = Int32(1)  # 0=none, 1=all, 2=partial
        local_take = Int32(0)
        if need_ret_r:
            gt_total = Float32(0)
            eq_before = Uint32(0)
            eq_total = Uint32(0)
            my_eq = Uint32(0)
            for s in cutlass.range_constexpr(num_splits):
                gt_total += Float32(cf[3 * num_splits + s])
                c_eq = Uint32(cu[2 * num_splits + s])
                if s < split:
                    eq_before += c_eq
                if s == split:
                    my_eq = c_eq
                eq_total += c_eq
            kept_eq = cutlass.min(Uint32(take_r), eq_total)
            total_mass = Float32(gt_total)
            if kept_eq > Uint32(0):
                total_mass += Float32(kept_eq) * _prob(thresh_r, m_all, inv_r, off_r)
            final_off = off_r - cute.math.log(total_mass)

            if Int32(eq_before) >= take_r:
                tie_mode = Int32(0)
            elif Int32(eq_before + my_eq) <= take_r:
                tie_mode = Int32(1)
            else:
                tie_mode = Int32(2)
                local_take = take_r - Int32(eq_before)

        bcast_f32[0] = m_all
        bcast_f32[1] = inv_r
        bcast_f32[2] = final_off
        bcast_f32[3] = thresh_r
        bcast_i32[0] = Int32(1) if masked_r else Int32(0)
        bcast_i32[1] = Int32(1) if need_ret_r else Int32(0)
        bcast_i32[2] = tie_mode
        bcast_i32[3] = local_take
    cute.arch.barrier()

    maximum = Float32(bcast_f32[0])
    inv = Float32(bcast_f32[1])
    final_offset = Float32(bcast_f32[2])
    threshold = Float32(bcast_f32[3])
    masked = Boolean(Int32(bcast_i32[0]) != Int32(0))
    need_ret = Boolean(Int32(bcast_i32[1]) != Int32(0))
    tie_mode = Int32(bcast_i32[2])
    local_take = Int32(bcast_i32[3])

    x = row_view(logits, global_row)
    out = row_view(probs, global_row)

    # Locate exact cut column ONLY in the unique partial tie chunk s*.
    # Use bcast_i32[4] (distinct from bcast_i32[3] == local_take) to avoid a WAR race.
    cut = Int32(vocab)
    if tie_mode == Int32(0):
        cut = Int32(-1)
    elif tie_mode == Int32(2):
        if tid == 0:
            bcast_i32[4] = Int32(vocab)
        cute.arch.barrier()
        remaining = Int32(local_take)
        for t_off in cutlass.range_constexpr(chunk_tiles):
            tile = split * chunk_tiles + t_off
            if tile < total_tiles:
                values = _load_tile(x, tile * 8192, tid, vocab, 2048)
                for i in cutlass.range_constexpr(4):
                    start = tile * 8192 + i * 2048 + tid * 8
                    cnt = Uint32(0)
                    for j in cutlass.range_constexpr(8):
                        cnt += Uint32(values[i * 8 + j] == threshold)
                    before, total = scan(cnt, u32_scratch)
                    allowed = remaining - Int32(before)
                    remaining -= Int32(total)
                    for j in cutlass.range_constexpr(8):
                        if values[i * 8 + j] == threshold:
                            if allowed == Int32(1):
                                bcast_i32[4] = Int32(start + j)
                            allowed -= Int32(1)
        cute.arch.barrier()
        cut = Int32(bcast_i32[4])

    items = cutlass.const_expr(groups // THREADS)
    totals_p = cute.make_rmem_tensor(items, Uint32)
    totals_p.fill(0)

    skip_target = (not masked) and need_ret and (cf[split] < threshold)
    if skip_target:
        zero4 = cute.make_rmem_tensor(4, Float32)
        zero4.fill(0.0)
        for t_off in cutlass.range_constexpr(chunk_tiles):
            tile = split * chunk_tiles + t_off
            if tile < total_tiles:
                for i in cutlass.range_constexpr(8):
                    start = tile * 8192 + _column(tid, i, groups)
                    if cutlass.const_expr(vocab % 8192 == 0):
                        store_f32x4(out.iterator + start, zero4)
                    else:
                        for j in cutlass.range_constexpr(4):
                            if start + j < vocab:
                                out[start + j] = Float32(0)
    else:
        for t_off in cutlass.range_constexpr(chunk_tiles):
            tile = split * chunk_tiles + t_off
            if tile < total_tiles:
                values = _load_tile(x, tile * 8192, tid, vocab, groups)
                for i in cutlass.range_constexpr(8):
                    start = tile * 8192 + _column(tid, i, groups)
                    result = cute.make_rmem_tensor(4, Float32)
                    for j in cutlass.range_constexpr(4):
                        value = values[i * 4 + j]
                        prob = Float32(0)
                        if masked:
                            prob = Float32(start + j == eos)
                        elif value > threshold or (
                            value == threshold and start + j <= cut
                        ):
                            prob = _prob(value, maximum, inv, final_offset)
                        totals_p[(i * 4 + j) % items] += _weight(prob)
                        result[j] = prob
                    if cutlass.const_expr(vocab % 8192 == 0):
                        store_f32x4(out.iterator + start, result)
                    else:
                        for j in cutlass.range_constexpr(4):
                            if start + j < vocab:
                                out[start + j] = result[j]

    pp = split_view(part_p, local_row, split, hist_width)
    for v in cutlass.range_constexpr(items // 4):
        vec4 = cute.make_rmem_tensor(4, Uint32)
        for j in cutlass.range_constexpr(4):
            vec4[j] = totals_p[v * 4 + j]
        store_u32x4(pp.iterator + tid * items + v * 4, vec4)

    # Draft totals for active verify rows run even when target chunk is all-zero.
    if cutlass.const_expr(verify is not None):
        if (not masked) and verify[global_row]:
            totals_q = cute.make_rmem_tensor(items, Uint32)
            totals_q.fill(0)
            q = row_view(draft_probs, global_row)
            for t_off in cutlass.range_constexpr(chunk_tiles):
                tile = split * chunk_tiles + t_off
                if tile < total_tiles:
                    values = _load_tile(q, tile * 8192, tid, vocab, groups)
                    for i in cutlass.range_constexpr(32):
                        totals_q[i % items] += _weight(cutlass.max(values[i], 0.0))
            pq = split_view(part_q, local_row, split, hist_width)
            for v in cutlass.range_constexpr(items // 4):
                vec4 = cute.make_rmem_tensor(4, Uint32)
                for j in cutlass.range_constexpr(4):
                    vec4[j] = totals_q[v * 4 + j]
                store_u32x4(pq.iterator + tid * items + v * 4, vec4)
