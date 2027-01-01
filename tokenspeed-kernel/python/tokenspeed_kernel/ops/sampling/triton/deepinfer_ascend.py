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

"""Ascend-native deterministic Split-V DeepInfer discrete sampling in Triton.

Key architectural invariants:
- Static vocabulary chunking (`CHUNK_V = min(16384, next_pow2(vocab))`,
  `S = cdiv(vocab, CHUNK_V)` depending strictly on `vocab`, never `rows`)
  with fixed `0..S-1` cross-split reductions guarantees exact Ascend
  `rl-bitwise` batch invariance across all batch sizes.
- Hardware `tl.exp` with direct denominator `z` (`exp((v - m) * inv) / z`,
  no `log` round-trip) runs natively on Ascend Da Vinci Vector Cores with
  exact power-of-two probabilities (1.0, 0.5, 0.25, ...) and ~0.5–1 ULP
  FP32 accuracy bounded by the Split-V error budget.
- Value-only `(threshold, take)` cutoff extraction from CANN hardware-sorted
  values (`torch.topk(1024)` eager fast path with exact `torch.sort` fallback;
  branchless `torch.sort` under `NPUGraph` capture) is invariant to any tie
  permutation inside `topk`/`sort`, while `write_totals_chunk` resolves ties
  strictly by lowest token index in `0..V-1` via exclusive split-order counts.
- All large integer prefix scans (`cumsum`) run via CANN native vector scan,
  and all large-block uint32 weight sums use exact 3-limb FP32 reductions
  (10+11+11 bits, exact in FP32 for up to 4,096 elements) to avoid scalar
  `int64` fallbacks on Da Vinci Vector Cores.
- Zero global atomics, zero persistent device memory, bounded ephemeral
  scratch via `row_offset` tiling, and 64-bit global address arithmetic.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.thirdparty.deepinfer.triton._draw import (
    _fixed,
    _randint,
    _unsigned_i64,
)

# CANN rejects a launch whose total coreDim exceeds this hardware limit.
_MAX_CORE_DIM = 65535
_NEG_FLT_MAX = tl.constexpr(-3.4028234663852886e38)
_SCALE = tl.constexpr(2147483648.0)
_K_FAST_MAX = 1024

# Keep explicit FP32 ordering and single-warp L1 coherency when compiling on
# GPU backends (e.g. CUDA verification / PTX export); Ascend ignores these.
_LAUNCH_OPTIONS = (
    {"enable_fp_fusion": False, "num_warps": 1}
    if torch.version.cuda or torch.version.hip
    else {}
)


def _split_geometry(vocab: int) -> tuple[int, int, int, int, int, int, int, int]:
    """Return static vocab-only Split-V geometry (independent of batch size)."""
    bound = max(64, 1 << (vocab - 1).bit_length())
    chunk_v = min(16384, bound)
    num_splits = (vocab + chunk_v - 1) // chunk_v
    norm_block = min(8192, chunk_v)
    block_v = min(4096, chunk_v)
    groups = 2048 if vocab >= 8192 else bound
    slots = 1 << (((vocab + groups - 1) // groups) - 1).bit_length()
    k_fast = min(_K_FAST_MAX, vocab)
    return chunk_v, num_splits, norm_block, block_v, groups, slots, k_fast, bound


def _row_tile_limit(num_splits: int, groups: int, has_draft: bool) -> int:
    """Cap ephemeral per-call workspace at ~320 MiB while keeping serving 1-shot."""
    per_row_bytes = num_splits * groups * (16 if has_draft else 8) + (
        (groups + 1) * 16 if has_draft else groups * 8
    )
    return max(1, min(2048, (320 * 1024 * 1024) // max(per_row_bytes, 1)))


@triton.jit
def _prob_weight_u32(prob):
    """Quantize probability in [0, 1] to exact floor(prob * 2**31) in uint32."""
    scale = tl.full((), _SCALE, dtype=tl.float32)
    scaled = prob * scale
    high = scaled >= scale
    low = tl.where(high, scaled - scale, scaled).to(tl.int32).to(tl.uint32)
    return low | tl.where(high, 0x80000000, 0).to(tl.uint32)


@triton.jit
def _prob_weight_i64(prob):
    """Quantize scalar or vector probability in [0, 1] to exact floor(prob * 2**31) in int64."""
    scale = tl.full((), _SCALE, dtype=tl.float32)
    scaled = prob * scale
    high = scaled >= scale
    low = tl.where(high, scaled - scale, scaled).to(tl.int32).to(tl.int64)
    return low + tl.where(high, 2147483648, 0).to(tl.int64)


@triton.jit
def _sum_u32_exact_i64(w_u32):
    """Exact int64 sum of up to 4096 uint32 weights via pure FP32 vector reductions.

    Each 32-bit unsigned integer splits into 10+11+11 bits:
    max(hi) * 4096 = 1023 * 4096 = 4,190,208 < 2**24,
    max(mid/lo) * 4096 = 2047 * 4096 = 8,384,512 < 2**24.
    Every partial sum fits exactly in FP32 significand with zero rounding error.
    """
    hi = ((w_u32 >> 22) & 0x3FF).to(tl.int32).to(tl.float32)
    mid = ((w_u32 >> 11) & 0x7FF).to(tl.int32).to(tl.float32)
    lo = (w_u32 & 0x7FF).to(tl.int32).to(tl.float32)
    s_hi = tl.sum(hi, axis=0).to(tl.int32).to(tl.int64)
    s_mid = tl.sum(mid, axis=0).to(tl.int32).to(tl.int64)
    s_lo = tl.sum(lo, axis=0).to(tl.int32).to(tl.int64)
    return (s_hi << 22) + (s_mid << 11) + s_lo


@triton.jit(do_not_specialize=["row_offset"])
def _ascend_norm_chunk_kernel(
    logits_ptr,
    temperatures_ptr,
    chunk_max_ptr,
    chunk_sum_ptr,
    row_offset,
    VOCAB: tl.constexpr,
    CHUNK_V: tl.constexpr,
    NORM_BLOCK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Stage 1: per-(row, split) local maximum and shifted exponential sum."""
    local_row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    global_row = row_offset.to(tl.int64) + local_row

    one_f = tl.full((), 1.0, dtype=tl.float32)
    neg_inf = tl.full((), -float("inf"), dtype=tl.float32)
    temp = tl.load(temperatures_ptr + global_row)
    inv = one_f / tl.where(temp > 0.0, temp, one_f)

    x_base = logits_ptr + global_row * VOCAB
    start0 = split * CHUNK_V
    offs = tl.arange(0, NORM_BLOCK)
    m = tl.full((), _NEG_FLT_MAX, dtype=tl.float32)
    s = tl.full((), 0.0, dtype=tl.float32)

    for off in range(0, CHUNK_V, NORM_BLOCK):
        cols = start0 + off + offs
        v = tl.load(x_base + cols, mask=cols < VOCAB, other=-float("inf"))
        nm = tl.maximum(m, tl.max(v, axis=0))
        sub = tl.sum(tl.exp((v - nm) * inv), axis=0)
        s = s * tl.exp((m - nm) * inv) + sub
        m = nm

    # Mark all-(-inf) chunks with -inf so chunk_max < threshold skips them cleanly.
    out_m = tl.where(s > 0.0, m, neg_inf)
    idx = local_row * NUM_SPLITS + split
    tl.store(chunk_max_ptr + idx, out_m)
    tl.store(chunk_sum_ptr + idx, s)


@triton.jit(do_not_specialize=["row_offset"])
def _ascend_norm_reduce_kernel(
    temperatures_ptr,
    top_ps_ptr,
    top_ks_ptr,
    chunk_max_ptr,
    chunk_sum_ptr,
    row_f32_ptr,
    row_i32_ptr,
    row_offset,
    VOCAB: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Stage 1b: deterministic 0..S-1 cross-split reduction of (max, z_all, eff_p)."""
    local_row = tl.program_id(0).to(tl.int64)
    global_row = row_offset.to(tl.int64) + local_row

    one_f = tl.full((), 1.0, dtype=tl.float32)
    zero_f = tl.full((), 0.0, dtype=tl.float32)
    eps_f = tl.full((), 1e-38, dtype=tl.float32)
    neg_inf = tl.full((), -float("inf"), dtype=tl.float32)
    scale_f = tl.full((), _SCALE, dtype=tl.float32)

    temp = tl.load(temperatures_ptr + global_row)
    p = tl.load(top_ps_ptr + global_row)
    k_in = tl.load(top_ks_ptr + global_row).to(tl.int32)
    greedy = temp <= 0.0
    inv = one_f / tl.where(greedy, one_f, temp)
    k_eff = tl.where((k_in > 0) & (k_in < VOCAB), k_in, VOCAB)
    k_eff = tl.where(greedy, 1, k_eff)

    c_base = local_row * NUM_SPLITS
    m_all = neg_inf
    for s in tl.static_range(NUM_SPLITS):
        m_all = tl.maximum(m_all, tl.load(chunk_max_ptr + c_base + s))

    z_all = zero_f
    if m_all > -float("inf"):
        for s in tl.static_range(NUM_SPLITS):
            ms = tl.load(chunk_max_ptr + c_base + s)
            ss = tl.load(chunk_sum_ptr + c_base + s)
            # Guard empty (-inf) chunks against (-inf) - (-inf) = NaN.
            contrib = tl.where(ss > 0.0, ss * tl.exp((ms - m_all) * inv), zero_f)
            z_all = z_all + contrib

    masked = (z_all == 0.0).to(tl.int32)
    safe_z = tl.maximum(z_all, eps_f)

    # Disable Top-P when even k maximum-probability tokens cannot reach target mass.
    eff_p = p
    if (masked == 0) & (eff_p < 1.0) & (k_eff < VOCAB) & (k_eff > 1):
        max_prob = one_f / safe_z
        upper = tl.ceil(max_prob * scale_f).to(tl.int64)
        target_p = _prob_weight_i64(eff_p) + 1
        if upper * k_eff.to(tl.int64) < target_p:
            eff_p = one_f

    rf = row_f32_ptr + local_row * 6
    ri = row_i32_ptr + local_row * 6
    tl.store(rf + 0, m_all)
    tl.store(rf + 1, safe_z)
    tl.store(rf + 2, inv)
    tl.store(rf + 3, eff_p)
    tl.store(rf + 4, neg_inf)  # threshold (filled by cutoff)
    tl.store(rf + 5, zero_f)  # unused pad
    tl.store(ri + 0, masked)
    tl.store(ri + 1, k_eff)
    tl.store(ri + 2, VOCAB)  # take (filled by cutoff)
    tl.store(ri + 3, 0)  # need_retained (filled by cutoff)
    tl.store(ri + 4, (greedy | (k_eff == 1)).to(tl.int32))  # is_greedy
    tl.store(ri + 5, 0)  # unused pad


@triton.jit
def _ascend_topk_weights_kernel(
    topk_vals_ptr,
    row_f32_ptr,
    row_i32_ptr,
    w_topk_ptr,
    K_FAST: tl.constexpr,
    K_PAD: tl.constexpr,
):
    """Compute exact int64 Top-P weights for top-K_FAST sorted values (for CANN cumsum)."""
    local_row = tl.program_id(0).to(tl.int64)
    rf = row_f32_ptr + local_row * 6
    ri = row_i32_ptr + local_row * 6
    masked = tl.load(ri + 0)
    is_greedy = tl.load(ri + 4)
    eff_p = tl.load(rf + 3)

    idx = tl.arange(0, K_PAD)
    in_k = idx < K_FAST
    out_base = w_topk_ptr + local_row * K_FAST
    if (masked == 0) & (is_greedy == 0) & (eff_p < 1.0):
        m_all = tl.load(rf + 0)
        z_all = tl.load(rf + 1)
        inv = tl.load(rf + 2)
        vals = tl.load(
            topk_vals_ptr + local_row * K_FAST + idx, mask=in_k, other=-float("inf")
        )
        probs = tl.exp((vals - m_all) * inv) / z_all
        w = _prob_weight_i64(probs)
        tl.store(out_base + idx, w, mask=in_k)
    else:
        tl.store(out_base + idx, tl.zeros((K_PAD,), dtype=tl.int64), mask=in_k)


@triton.jit(do_not_specialize=["row_offset"])
def _ascend_cutoff_topk_kernel(
    topk_vals_ptr,
    cum_w_ptr,
    top_ps_ptr,
    max_gaps_ptr,
    row_f32_ptr,
    row_i32_ptr,
    unresolved_ptr,
    row_offset,
    VOCAB: tl.constexpr,
    K_FAST: tl.constexpr,
    K_PAD: tl.constexpr,
):
    """Stage 2 (eager fast path): value-only (threshold, take) from top-K_FAST values & CANN cum_w."""
    local_row = tl.program_id(0).to(tl.int64)
    global_row = row_offset.to(tl.int64) + local_row

    rf = row_f32_ptr + local_row * 6
    ri = row_i32_ptr + local_row * 6
    m_all = tl.load(rf + 0)
    z_all = tl.load(rf + 1)
    inv = tl.load(rf + 2)
    eff_p = tl.load(rf + 3)
    masked = tl.load(ri + 0)
    k_eff = tl.load(ri + 1)
    is_greedy = tl.load(ri + 4)
    raw_p = tl.load(top_ps_ptr + global_row)
    gap = tl.load(max_gaps_ptr + global_row)

    if masked != 0:
        tl.store(rf + 4, -float("inf"))
        tl.store(ri + 2, VOCAB)
        tl.store(ri + 3, 0)
        tl.store(unresolved_ptr + local_row, 0)
    elif is_greedy != 0:
        tl.store(rf + 4, m_all)
        tl.store(ri + 2, 1)
        tl.store(ri + 3, 1)
        tl.store(unresolved_ptr + local_row, 0)
    elif (eff_p >= 1.0) & (k_eff >= VOCAB) & (gap == float("inf")):
        tl.store(rf + 4, -float("inf"))
        tl.store(ri + 2, VOCAB)
        tl.store(ri + 3, 0)
        tl.store(unresolved_ptr + local_row, 0)
    else:
        idx = tl.arange(0, K_PAD)
        in_k = idx < K_FAST
        tv_base = topk_vals_ptr + local_row * K_FAST
        cw_base = cum_w_ptr + local_row * K_FAST
        vals = tl.load(tv_base + idx, mask=in_k, other=-float("inf"))
        last_val = tl.load(tv_base + (K_FAST - 1))

        resolved = tl.full((), 1, dtype=tl.int32)
        count = k_eff

        if eff_p < 1.0:
            total_topk = tl.load(cw_base + (K_FAST - 1))
            target = _prob_weight_i64(eff_p) + 1
            if (total_topk < target) & (k_eff > K_FAST):
                resolved = 0
            else:
                if (target <= total_topk) | (k_eff < VOCAB):
                    cum_w = tl.load(cw_base + idx, mask=in_k, other=total_topk)
                    hit = tl.min(
                        tl.where(in_k & (cum_w >= target), idx, K_FAST - 1), axis=0
                    )
                    rank = tl.minimum(hit, k_eff - 1)
                    boundary = tl.load(tv_base + rank)
                    first = tl.min(
                        tl.where(in_k & (vals == boundary), idx, K_FAST - 1), axis=0
                    )
                    prev_cw = tl.load(cw_base + tl.maximum(first - 1, 0))
                    before_group = tl.where(first > 0, prev_cw, 0)
                    inv_scale_f = tl.full((), 1.0 / _SCALE, dtype=tl.float32)
                    vocab_f = tl.full((), VOCAB, dtype=tl.float32)
                    remainder = (target - before_group).to(tl.float32) * inv_scale_f
                    unit = tl.exp((boundary - m_all) * inv) / z_all
                    quota = tl.ceil(tl.minimum(remainder / unit, vocab_f)).to(tl.int32)
                    count = tl.minimum(k_eff, first + quota)
        else:
            if k_eff > K_FAST:
                if (
                    (gap < float("inf"))
                    & (m_all - last_val <= gap)
                    & (last_val > -float("inf"))
                ):
                    resolved = 0

        if resolved == 0:
            tl.store(unresolved_ptr + local_row, 1)
        else:
            minp_tightened = tl.full((), 0, dtype=tl.int32)
            if (gap < float("inf")) & (count > 1):
                limit_c = tl.minimum(count, K_FAST)
                keep_minp = (idx < limit_c) & ((m_all - vals) <= gap)
                minp_cnt = tl.sum(tl.where(keep_minp, 1.0, 0.0), axis=0).to(tl.int32)
                minp_cnt = tl.maximum(minp_cnt, 1)
                if minp_cnt < limit_c:
                    rejected = tl.load(tv_base + minp_cnt)
                    if rejected > -float("inf"):
                        count = minp_cnt
                        minp_tightened = 1

            count = tl.maximum(count, 1)
            unfiltered = (count >= VOCAB) & (raw_p >= 1.0)
            if unfiltered:
                tl.store(rf + 4, -float("inf"))
                tl.store(ri + 2, VOCAB)
                tl.store(ri + 3, 0)
            else:
                thresh_idx = tl.minimum(count - 1, K_FAST - 1)
                threshold = tl.load(tv_base + thresh_idx)
                if minp_tightened != 0:
                    take = VOCAB
                else:
                    first_t = tl.min(
                        tl.where(in_k & (vals == threshold), idx, K_FAST - 1), axis=0
                    )
                    take = count - first_t
                need_ret = (threshold > -float("inf")).to(tl.int32)
                tl.store(rf + 4, threshold)
                tl.store(ri + 2, take)
                tl.store(ri + 3, need_ret)
            tl.store(unresolved_ptr + local_row, 0)


@triton.jit(do_not_specialize=["row_offset"])
def _ascend_sorted_parts_kernel(
    sorted_vals_ptr,
    row_f32_ptr,
    row_i32_ptr,
    parts_ptr,
    row_offset,
    VOCAB: tl.constexpr,
    CHUNK_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Stage 2 (full-sort path): exact per-(row, split) Top-P weight sums via 3-limb FP32."""
    local_row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)

    rf = row_f32_ptr + local_row * 6
    ri = row_i32_ptr + local_row * 6
    masked = tl.load(ri + 0)
    k_eff = tl.load(ri + 1)
    is_greedy = tl.load(ri + 4)
    eff_p = tl.load(rf + 3)

    start0 = split * CHUNK_V
    active = (masked == 0) & (is_greedy == 0) & (eff_p < 1.0) & (start0 < k_eff)
    mass = tl.full((), 0, dtype=tl.int64)
    if active:
        m_all = tl.load(rf + 0)
        z_all = tl.load(rf + 1)
        inv = tl.load(rf + 2)
        sv_base = sorted_vals_ptr + local_row * VOCAB
        offs = tl.arange(0, BLOCK_V)
        for off in range(0, CHUNK_V, BLOCK_V):
            cols = start0 + off + offs
            v = tl.load(sv_base + cols, mask=cols < VOCAB, other=-float("inf"))
            p = tl.exp((v - m_all) * inv) / z_all
            mass = mass + _sum_u32_exact_i64(_prob_weight_u32(p))
    tl.store(parts_ptr + local_row * NUM_SPLITS + split, mass)


@triton.jit(do_not_specialize=["row_offset"])
def _ascend_cutoff_full_kernel(
    sorted_vals_ptr,
    top_ps_ptr,
    max_gaps_ptr,
    row_f32_ptr,
    row_i32_ptr,
    parts_ptr,
    row_offset,
    VOCAB: tl.constexpr,
    CHUNK_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_LEVELS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    ROW_LEVELS: tl.constexpr,
):
    """Stage 2 (full-sort path): exact value-only (threshold, take) over full sorted row."""
    local_row = tl.program_id(0).to(tl.int64)
    global_row = row_offset.to(tl.int64) + local_row

    rf = row_f32_ptr + local_row * 6
    ri = row_i32_ptr + local_row * 6
    m_all = tl.load(rf + 0)
    z_all = tl.load(rf + 1)
    inv = tl.load(rf + 2)
    eff_p = tl.load(rf + 3)
    masked = tl.load(ri + 0)
    k_eff = tl.load(ri + 1)
    is_greedy = tl.load(ri + 4)
    raw_p = tl.load(top_ps_ptr + global_row)
    gap = tl.load(max_gaps_ptr + global_row)

    if masked != 0:
        tl.store(rf + 4, -float("inf"))
        tl.store(ri + 2, VOCAB)
        tl.store(ri + 3, 0)
    elif is_greedy != 0:
        tl.store(rf + 4, m_all)
        tl.store(ri + 2, 1)
        tl.store(ri + 3, 1)
    else:
        sv_base = sorted_vals_ptr + local_row * VOCAB
        p_base = parts_ptr + local_row * NUM_SPLITS
        count = k_eff
        offs = tl.arange(0, BLOCK_V)

        if eff_p < 1.0:
            target = _prob_weight_i64(eff_p) + 1
            total = tl.full((), 0, dtype=tl.int64)
            win_split = tl.full((), NUM_SPLITS - 1, dtype=tl.int32)
            before_win = tl.full((), 0, dtype=tl.int64)
            found_split = tl.full((), 0, dtype=tl.int32)
            for s in tl.static_range(NUM_SPLITS):
                ps = tl.load(p_base + s)
                if (found_split == 0) & (total + ps >= target):
                    win_split = s
                    before_win = total
                    found_split = 1
                total = total + ps

            if (target <= total) | (count < VOCAB):
                max_split = (count - 1) // CHUNK_V
                if win_split > max_split:
                    win_split = max_split
                    before_win = tl.full((), 0, dtype=tl.int64)
                    for s in tl.static_range(NUM_SPLITS):
                        if s < win_split:
                            before_win = before_win + tl.load(p_base + s)

                # Locate exact rank inside win_split via BLOCK_V blocks + binary search (no int64 cumsum).
                cur_before = before_win
                rank = tl.minimum(win_split * CHUNK_V + CHUNK_V - 1, count - 1)
                found_rank = tl.full((), 0, dtype=tl.int32)
                for off in range(0, CHUNK_V, BLOCK_V):
                    if found_rank == 0:
                        cols = win_split.to(tl.int64) * CHUNK_V + off + offs
                        v = tl.load(
                            sv_base + cols, mask=cols < VOCAB, other=-float("inf")
                        )
                        w_u32 = _prob_weight_u32(tl.exp((v - m_all) * inv) / z_all)
                        blk_tot = _sum_u32_exact_i64(w_u32)
                        if cur_before + blk_tot >= target:
                            lo = tl.full((), 0, dtype=tl.int32)
                            hi = tl.full((), BLOCK_V - 1, dtype=tl.int32)
                            for _ in tl.static_range(BLOCK_LEVELS):
                                mid = (lo + hi) // 2
                                partial = _sum_u32_exact_i64(
                                    tl.where(offs <= mid, w_u32, 0)
                                )
                                above = cur_before + partial >= target
                                hi = tl.where(above, mid, hi)
                                lo = tl.where(above, lo, mid + 1)
                            rank = tl.minimum(
                                (win_split * CHUNK_V + off + lo).to(tl.int32),
                                count - 1,
                            )
                            found_rank = 1
                        cur_before = cur_before + blk_tot

                boundary = tl.load(sv_base + rank)
                left = tl.full((), 0, dtype=tl.int32)
                right = rank
                for _ in tl.static_range(ROW_LEVELS):
                    mid = (left + right) // 2
                    v_mid = tl.load(sv_base + mid)
                    move = left < right
                    greater = v_mid > boundary
                    left = tl.where(move & greater, mid + 1, left)
                    right = tl.where(move & ~greater, mid, right)
                first = left

                first_split = first // CHUNK_V
                before_group = tl.full((), 0, dtype=tl.int64)
                for s in tl.static_range(NUM_SPLITS):
                    if s < first_split:
                        before_group = before_group + tl.load(p_base + s)
                for off in range(0, CHUNK_V, BLOCK_V):
                    base_col = first_split.to(tl.int64) * CHUNK_V + off
                    if base_col < first:
                        cols = base_col + offs
                        v = tl.load(
                            sv_base + cols,
                            mask=cols < first,
                            other=-float("inf"),
                        )
                        w_u32 = _prob_weight_u32(tl.exp((v - m_all) * inv) / z_all)
                        before_group = before_group + _sum_u32_exact_i64(w_u32)

                inv_scale_f = tl.full((), 1.0 / _SCALE, dtype=tl.float32)
                vocab_f = tl.full((), VOCAB, dtype=tl.float32)
                remainder = (target - before_group).to(tl.float32) * inv_scale_f
                unit = tl.exp((boundary - m_all) * inv) / z_all
                quota = tl.ceil(tl.minimum(remainder / unit, vocab_f)).to(tl.int32)
                count = tl.minimum(count, first + quota)

        minp_tightened = tl.full((), 0, dtype=tl.int32)
        if (gap < float("inf")) & (count > 1):
            left = tl.full((), 0, dtype=tl.int32)
            right = count
            for _ in tl.static_range(ROW_LEVELS):
                mid = (left + right) // 2
                move = left < right
                v_mid = tl.load(sv_base + tl.minimum(mid, VOCAB - 1))
                keep = (m_all - v_mid) <= gap
                left = tl.where(move & keep, mid + 1, left)
                right = tl.where(move & ~keep, mid, right)
            rejected = tl.load(sv_base + tl.minimum(left, VOCAB - 1))
            if (left < count) & (rejected > -float("inf")):
                count = tl.maximum(left, 1)
                minp_tightened = 1

        count = tl.maximum(count, 1)
        unfiltered = (count == VOCAB) & (raw_p >= 1.0)
        if unfiltered:
            tl.store(rf + 4, -float("inf"))
            tl.store(ri + 2, VOCAB)
            tl.store(ri + 3, 0)
        else:
            threshold = tl.load(sv_base + (count - 1))
            if minp_tightened != 0:
                take = VOCAB
            else:
                left = tl.full((), 0, dtype=tl.int32)
                right = count - 1
                for _ in tl.static_range(ROW_LEVELS):
                    mid = (left + right) // 2
                    v_mid = tl.load(sv_base + mid)
                    move = left < right
                    greater = v_mid > threshold
                    left = tl.where(move & greater, mid + 1, left)
                    right = tl.where(move & ~greater, mid, right)
                take = count - left
            need_ret = (threshold > -float("inf")).to(tl.int32)
            tl.store(rf + 4, threshold)
            tl.store(ri + 2, take)
            tl.store(ri + 3, need_ret)


@triton.jit(do_not_specialize=["row_offset"])
def _ascend_retained_chunk_kernel(
    logits_ptr,
    chunk_max_ptr,
    row_f32_ptr,
    row_i32_ptr,
    chunk_gt_mass_ptr,
    chunk_eq_cnt_ptr,
    row_offset,
    VOCAB: tl.constexpr,
    CHUNK_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Stage 3: per-(row, split) unnormalized retained mass (x > threshold) and tie count."""
    local_row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    global_row = row_offset.to(tl.int64) + local_row

    ri = row_i32_ptr + local_row * 6
    need_ret = tl.load(ri + 3)
    idx = local_row * NUM_SPLITS + split
    rf = row_f32_ptr + local_row * 6
    threshold = tl.load(rf + 4)
    c_max = tl.load(chunk_max_ptr + idx)
    if (need_ret == 0) | (c_max < threshold):
        tl.store(chunk_gt_mass_ptr + idx, 0.0)
        tl.store(chunk_eq_cnt_ptr + idx, 0)
    else:
        m_all = tl.load(rf + 0)
        inv = tl.load(rf + 2)
        x_base = logits_ptr + global_row * VOCAB
        start0 = split * CHUNK_V
        offs = tl.arange(0, BLOCK_V)

        gt_mass = tl.full((), 0.0, dtype=tl.float32)
        eq_cnt_f = tl.full((), 0.0, dtype=tl.float32)
        for off in range(0, CHUNK_V, BLOCK_V):
            cols = start0 + off + offs
            v = tl.load(x_base + cols, mask=cols < VOCAB, other=-float("inf"))
            gt_mass = gt_mass + tl.sum(
                tl.where(v > threshold, tl.exp((v - m_all) * inv), 0.0),
                axis=0,
            )
            eq_cnt_f = eq_cnt_f + tl.sum(tl.where(v == threshold, 1.0, 0.0), axis=0)

        tl.store(chunk_gt_mass_ptr + idx, gt_mass)
        tl.store(chunk_eq_cnt_ptr + idx, eq_cnt_f.to(tl.int32))


@triton.jit(do_not_specialize=["row_offset", "eos"])
def _ascend_write_totals_chunk_kernel(
    logits_ptr,
    probs_ptr,
    draft_probs_ptr,
    verify_ptr,
    chunk_max_ptr,
    chunk_gt_mass_ptr,
    chunk_eq_cnt_ptr,
    row_f32_ptr,
    row_i32_ptr,
    part_p_hi_ptr,
    part_p_lo_ptr,
    part_q_hi_ptr,
    part_q_lo_ptr,
    row_offset,
    eos,
    VOCAB: tl.constexpr,
    CHUNK_V: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_TILE: tl.constexpr,
    HAS_DRAFT: tl.constexpr,
):
    """Stage 4: fused retained reduce, lowest-index tie-break, probs writeout & chunk group totals."""
    local_row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    global_row = row_offset.to(tl.int64) + local_row

    rf = row_f32_ptr + local_row * 6
    ri = row_i32_ptr + local_row * 6
    m_all = tl.load(rf + 0)
    z_all = tl.load(rf + 1)
    inv = tl.load(rf + 2)
    threshold = tl.load(rf + 4)
    masked = tl.load(ri + 0)
    take = tl.load(ri + 2)
    need_ret = tl.load(ri + 3)
    is_greedy = tl.load(ri + 4)

    c_base = local_row * NUM_SPLITS
    c_max = tl.load(chunk_max_ptr + c_base + split)

    final_z = z_all
    # tie_mode: 0 = keep no ties in this chunk, 1 = keep all ties, 2 = partial (unique chunk s*).
    tie_mode = tl.full((), 1, dtype=tl.int32)
    local_take = tl.full((), 0, dtype=tl.int32)

    if need_ret != 0:
        gt_total = tl.full((), 0.0, dtype=tl.float32)
        eq_before = tl.full((), 0, dtype=tl.int32)
        eq_total = tl.full((), 0, dtype=tl.int32)
        my_eq = tl.full((), 0, dtype=tl.int32)
        for s in tl.static_range(NUM_SPLITS):
            gt_total = gt_total + tl.load(chunk_gt_mass_ptr + c_base + s)
            c_eq = tl.load(chunk_eq_cnt_ptr + c_base + s)
            if s < split:
                eq_before = eq_before + c_eq
            if s == split:
                my_eq = c_eq
            eq_total = eq_total + c_eq

        kept_eq = tl.minimum(take, eq_total)
        total_mass = gt_total
        if kept_eq > 0:
            total_mass = total_mass + kept_eq.to(tl.float32) * tl.exp(
                (threshold - m_all) * inv
            )
        eps_f = tl.full((), 1e-38, dtype=tl.float32)
        final_z = tl.maximum(total_mass, eps_f)

        if eq_before >= take:
            tie_mode = 0
        elif eq_before + my_eq <= take:
            tie_mode = 1
        else:
            tie_mode = 2
            local_take = take - eq_before

    x_base = logits_ptr + global_row * VOCAB
    p_base = probs_ptr + global_row * VOCAB
    start0 = split * CHUNK_V
    gt = tl.arange(0, GROUP_TILE)
    part_row_split = (local_row * NUM_SPLITS + split) * GROUPS

    # Locate exact cut column ONLY in the unique partial tie chunk s*.
    cut = tl.full((), VOCAB, dtype=tl.int64)
    if tie_mode == 0:
        cut = tl.full((), -1, dtype=tl.int64)
    elif tie_mode == 2:
        rem = local_take
        for off in range(0, CHUNK_V, GROUP_TILE):
            if rem > 0:
                cols = start0 + off + gt
                v = tl.load(x_base + cols, mask=cols < VOCAB, other=-float("inf"))
                is_eq = tl.where(v == threshold, 1.0, 0.0)
                tile_eq = tl.sum(is_eq, axis=0).to(tl.int32)
                if rem <= tile_eq:
                    cs = tl.cumsum(is_eq, axis=0).to(tl.int32)
                    cols32 = (start0 + off + gt).to(tl.int32)
                    cut = tl.min(tl.where(cs == rem, cols32, VOCAB), axis=0).to(
                        tl.int64
                    )
                rem = rem - tile_eq

    skip_target = (masked == 0) & (need_ret != 0) & (c_max < threshold)
    for g_off in range(0, GROUPS, GROUP_TILE):
        g = g_off + gt
        part_idx = part_row_split + g
        if skip_target:
            zeros_f = tl.zeros((GROUP_TILE,), dtype=tl.float32)
            zeros_i = tl.zeros((GROUP_TILE,), dtype=tl.int32)
            for off in range(0, CHUNK_V, GROUPS):
                cols = start0 + off + g
                tl.store(p_base + cols, zeros_f, mask=cols < VOCAB)
            tl.store(part_p_hi_ptr + part_idx, zeros_i)
            tl.store(part_p_lo_ptr + part_idx, zeros_i)
        elif masked != 0:
            acc_p = tl.zeros((GROUP_TILE,), dtype=tl.uint32)
            eos64 = eos.to(tl.int64)
            for off in range(0, CHUNK_V, GROUPS):
                cols = start0 + off + g
                prob = tl.where(cols == eos64, 1.0, 0.0)
                tl.store(p_base + cols, prob, mask=cols < VOCAB)
                acc_p = acc_p + _fixed(prob)
            tl.store(part_p_hi_ptr + part_idx, ((acc_p >> 16) & 0xFFFF).to(tl.int32))
            tl.store(part_p_lo_ptr + part_idx, (acc_p & 0xFFFF).to(tl.int32))
        elif is_greedy != 0:
            acc_p = tl.zeros((GROUP_TILE,), dtype=tl.uint32)
            for off in range(0, CHUNK_V, GROUPS):
                cols = start0 + off + g
                if tie_mode == 2:
                    prob = tl.where(cols == cut, 1.0, 0.0)
                elif tie_mode == 1:
                    v = tl.load(x_base + cols, mask=cols < VOCAB, other=-float("inf"))
                    prob = tl.where(v == threshold, 1.0, 0.0)
                else:
                    prob = tl.zeros((GROUP_TILE,), dtype=tl.float32)
                tl.store(p_base + cols, prob, mask=cols < VOCAB)
                acc_p = acc_p + _fixed(prob)
            tl.store(part_p_hi_ptr + part_idx, ((acc_p >> 16) & 0xFFFF).to(tl.int32))
            tl.store(part_p_lo_ptr + part_idx, (acc_p & 0xFFFF).to(tl.int32))
        else:
            acc_p = tl.zeros((GROUP_TILE,), dtype=tl.uint32)
            if tie_mode == 1:
                for off in range(0, CHUNK_V, GROUPS):
                    cols = start0 + off + g
                    v = tl.load(x_base + cols, mask=cols < VOCAB, other=-float("inf"))
                    prob = tl.where(
                        v >= threshold,
                        tl.exp((v - m_all) * inv) / final_z,
                        0.0,
                    )
                    tl.store(p_base + cols, prob, mask=cols < VOCAB)
                    acc_p = acc_p + _fixed(prob)
            elif tie_mode == 0:
                for off in range(0, CHUNK_V, GROUPS):
                    cols = start0 + off + g
                    v = tl.load(x_base + cols, mask=cols < VOCAB, other=-float("inf"))
                    prob = tl.where(
                        v > threshold,
                        tl.exp((v - m_all) * inv) / final_z,
                        0.0,
                    )
                    tl.store(p_base + cols, prob, mask=cols < VOCAB)
                    acc_p = acc_p + _fixed(prob)
            else:
                for off in range(0, CHUNK_V, GROUPS):
                    cols = start0 + off + g
                    v = tl.load(x_base + cols, mask=cols < VOCAB, other=-float("inf"))
                    keep = (v > threshold) | ((v == threshold) & (cols <= cut))
                    prob = tl.where(
                        keep,
                        tl.exp((v - m_all) * inv) / final_z,
                        0.0,
                    )
                    tl.store(p_base + cols, prob, mask=cols < VOCAB)
                    acc_p = acc_p + _fixed(prob)
            tl.store(part_p_hi_ptr + part_idx, ((acc_p >> 16) & 0xFFFF).to(tl.int32))
            tl.store(part_p_lo_ptr + part_idx, (acc_p & 0xFFFF).to(tl.int32))

    # Draft totals for active verify rows run independently of skip_target!
    if HAS_DRAFT:
        if (masked == 0) & (tl.load(verify_ptr + global_row) != 0):
            q_base = draft_probs_ptr + global_row * VOCAB
            for g_off in range(0, GROUPS, GROUP_TILE):
                g = g_off + gt
                part_idx = part_row_split + g
                acc_q = tl.zeros((GROUP_TILE,), dtype=tl.uint32)
                for off in range(0, CHUNK_V, GROUPS):
                    cols = start0 + off + g
                    qv = tl.load(q_base + cols, mask=cols < VOCAB, other=0.0)
                    acc_q = acc_q + _fixed(tl.maximum(qv, 0.0))
                tl.store(
                    part_q_hi_ptr + part_idx, ((acc_q >> 16) & 0xFFFF).to(tl.int32)
                )
                tl.store(part_q_lo_ptr + part_idx, (acc_q & 0xFFFF).to(tl.int32))


@triton.jit(do_not_specialize=["row_offset"])
def _ascend_sum_groups_kernel(
    part_p_hi_ptr,
    part_p_lo_ptr,
    part_q_hi_ptr,
    part_q_lo_ptr,
    verify_ptr,
    row_i32_ptr,
    tot_p_ptr,
    tot_q_ptr,
    row_offset,
    NUM_SPLITS: tl.constexpr,
    GROUPS: tl.constexpr,
    SUM_TILE: tl.constexpr,
    HAS_DRAFT: tl.constexpr,
):
    """Stage 5a: deterministic 0..S-1 group total reduction in pure int32 (no i64 bitwise ops)."""
    local_row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    global_row = row_offset.to(tl.int64) + local_row
    g = tile * SUM_TILE + tl.arange(0, SUM_TILE)

    s_hi_p = tl.zeros((SUM_TILE,), dtype=tl.int32)
    s_lo_p = tl.zeros((SUM_TILE,), dtype=tl.int32)
    for s in tl.static_range(NUM_SPLITS):
        idx = (local_row * NUM_SPLITS + s) * GROUPS + g
        s_hi_p = s_hi_p + tl.load(part_p_hi_ptr + idx)
        s_lo_p = s_lo_p + tl.load(part_p_lo_ptr + idx)
    tot_p = s_hi_p.to(tl.int64) * 65536 + s_lo_p.to(tl.int64)
    tl.store(tot_p_ptr + local_row * GROUPS + g, tot_p)

    if HAS_DRAFT:
        masked = tl.load(row_i32_ptr + local_row * 6 + 0)
        if (masked == 0) & (tl.load(verify_ptr + global_row) != 0):
            s_hi_q = tl.zeros((SUM_TILE,), dtype=tl.int32)
            s_lo_q = tl.zeros((SUM_TILE,), dtype=tl.int32)
            for s in tl.static_range(NUM_SPLITS):
                idx = (local_row * NUM_SPLITS + s) * GROUPS + g
                s_hi_q = s_hi_q + tl.load(part_q_hi_ptr + idx)
                s_lo_q = s_lo_q + tl.load(part_q_lo_ptr + idx)
            tot_q = s_hi_q.to(tl.int64) * 65536 + s_lo_q.to(tl.int64)
            tl.store(tot_q_ptr + local_row * GROUPS + g, tot_q)
        else:
            tl.store(
                tot_q_ptr + local_row * GROUPS + g,
                tl.zeros((SUM_TILE,), dtype=tl.int64),
            )


@triton.jit
def _compute_slot_heights(
    p_base,
    q_base,
    group,
    zp,
    zq,
    start_h,
    inner_base,
    VOCAB: tl.constexpr,
    GROUPS: tl.constexpr,
    SLOTS: tl.constexpr,
):
    """Fill inner_base[0..SLOTS] with exact signed prefix heights for one group."""
    slot_ids = tl.arange(0, SLOTS)
    cols = group.to(tl.int64) + slot_ids.to(tl.int64) * GROUPS
    safe_cols = tl.where(cols < VOCAB, cols, 0)
    pv = tl.where(cols < VOCAB, tl.load(p_base + safe_cols), 0.0)
    qv = tl.where(cols < VOCAB, tl.load(q_base + safe_cols), 0.0)
    wp = _unsigned_i64(_fixed(pv))
    wq = _unsigned_i64(_fixed(tl.maximum(qv, 0.0)))
    delta = zq * wp - zp * wq
    heights = start_h + tl.cumsum(delta, axis=0)
    tl.store(inner_base, start_h)
    tl.store(inner_base + 1 + slot_ids, heights)


@triton.jit(do_not_specialize=["row_offset", "eos"])
def _ascend_draw_or_verify_kernel(
    probs_ptr,
    cdf_p_ptr,
    cdf_q_ptr,
    seeds_ptr,
    positions_ptr,
    draft_probs_ptr,
    draft_ids_ptr,
    verify_ptr,
    row_i32_ptr,
    outer_buf_ptr,
    inner_buf_ptr,
    ids_ptr,
    accepted_ptr,
    row_offset,
    eos,
    VOCAB: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_TILE: tl.constexpr,
    SLOTS: tl.constexpr,
    GROUP_LEVELS: tl.constexpr,
    SLOT_LEVELS: tl.constexpr,
    HAS_DRAFT: tl.constexpr,
):
    """Stage 5b: exact Philox draw and two-level integer height-tree verification."""
    local_row = tl.program_id(0).to(tl.int64)
    global_row = row_offset.to(tl.int64) + local_row

    masked = tl.load(row_i32_ptr + local_row * 6 + 0)
    if masked != 0:
        tl.store(ids_ptr + global_row, eos)
        if HAS_DRAFT:
            tl.store(accepted_ptr + global_row, False)
    else:
        cp_base = cdf_p_ptr + local_row * GROUPS
        zp = tl.load(cp_base + (GROUPS - 1))

        if zp == 0:
            tl.store(ids_ptr + global_row, -1)
            if HAS_DRAFT:
                tl.store(accepted_ptr + global_row, False)
        else:
            p_base = probs_ptr + global_row * VOCAB
            seed = tl.load(seeds_ptr + global_row).to(tl.uint64)
            pos = tl.load(positions_ptr + global_row).to(tl.uint64)

            active = tl.full((), 0, dtype=tl.int32)
            if HAS_DRAFT:
                active = (tl.load(verify_ptr + global_row) != 0).to(tl.int32)

            if active == 0:
                draw = _unsigned_i64(_randint(seed, pos * 3, zp, False))
                lo_g = tl.full((), 0, dtype=tl.int32)
                hi_g = tl.full((), GROUPS - 1, dtype=tl.int32)
                for _ in tl.static_range(GROUP_LEVELS):
                    mid = (lo_g + hi_g) // 2
                    above = tl.load(cp_base + mid) > draw
                    hi_g = tl.where(above, mid, hi_g)
                    lo_g = tl.where(above, lo_g, mid + 1)
                group = lo_g
                if SLOTS == 1:
                    tl.store(ids_ptr + global_row, group.to(tl.int32))
                else:
                    prev_cp = tl.load(cp_base + tl.maximum(group - 1, 0))
                    before = tl.where(group > 0, prev_cp, 0)
                    remainder = draw - before
                    slot_ids = tl.arange(0, SLOTS)
                    cols = group.to(tl.int64) + slot_ids.to(tl.int64) * GROUPS
                    safe_cols = tl.where(cols < VOCAB, cols, 0)
                    pv = tl.where(cols < VOCAB, tl.load(p_base + safe_cols), 0.0)
                    sw_u32 = _fixed(pv)
                    lo = tl.full((), 0, dtype=tl.int32)
                    hi = tl.full((), SLOTS - 1, dtype=tl.int32)
                    for _ in tl.static_range(SLOT_LEVELS):
                        mid = (lo + hi) // 2
                        prefix = _sum_u32_exact_i64(
                            tl.where(slot_ids <= mid, sw_u32, 0)
                        )
                        above = prefix > remainder
                        hi = tl.where(above, mid, hi)
                        lo = tl.where(above, lo, mid + 1)
                    tl.store(ids_ptr + global_row, (group + lo * GROUPS).to(tl.int32))
                if HAS_DRAFT:
                    tl.store(accepted_ptr + global_row, True)
            elif HAS_DRAFT:
                cq_base = cdf_q_ptr + local_row * GROUPS
                zq = tl.load(cq_base + (GROUPS - 1))

                q_base = draft_probs_ptr + global_row * VOCAB
                x = tl.load(draft_ids_ptr + global_row).to(tl.int64)
                zero_f = tl.full((), 0.0, dtype=tl.float32)
                px = zq * _unsigned_i64(_fixed(tl.load(p_base + x)))
                qx = zp * _unsigned_i64(_fixed(tl.maximum(tl.load(q_base + x), zero_f)))

                if qx <= 0:
                    tl.store(ids_ptr + global_row, -1)
                    tl.store(accepted_ptr + global_row, False)
                else:
                    s_draw = _randint(seed, pos * 3 + 2, qx, True).to(tl.int64)
                    accept = s_draw.to(tl.uint64) < tl.maximum(px, 0).to(tl.uint64)
                    if accept:
                        tl.store(ids_ptr + global_row, x.to(tl.int32))
                        tl.store(accepted_ptr + global_row, True)
                    else:
                        outer_base = outer_buf_ptr + local_row * (GROUPS + 1)
                        tl.store(outer_base, tl.full((), 0, dtype=tl.int64))
                        gt = tl.arange(0, GROUP_TILE)
                        for g_off in range(0, GROUPS, GROUP_TILE):
                            g = g_off + gt
                            cdf_p = tl.load(cp_base + g)
                            cdf_q = tl.load(cq_base + g)
                            tl.store(outer_base + 1 + g, zq * cdf_p - zp * cdf_q)

                        if SLOTS == 1:
                            grp = x.to(tl.int32)
                            h = tl.load(outer_base + grp + 1) + (s_draw - px)
                            lo_g = tl.full((), 0, dtype=tl.int32)
                            hi_g = tl.full((), GROUPS, dtype=tl.int32)
                            found_g = tl.full((), 0, dtype=tl.int32)
                            for level in tl.static_range(GROUP_LEVELS):
                                width_l = 1 << level
                                left_l = (grp // (2 * width_l)) * (2 * width_l)
                                is_left = (grp & width_l) == 0
                                outer_idx = tl.where(
                                    is_left, left_l + 2 * width_l, left_l
                                )
                                endpoint = tl.load(outer_base + outer_idx)
                                match = (found_g == 0) & tl.where(
                                    is_left, endpoint > h, endpoint <= h
                                )
                                lo_g = tl.where(
                                    match,
                                    tl.where(is_left, left_l + width_l, left_l),
                                    lo_g,
                                )
                                hi_g = tl.where(
                                    match,
                                    tl.where(
                                        is_left,
                                        left_l + 2 * width_l,
                                        left_l + width_l,
                                    ),
                                    hi_g,
                                )
                                found_g = tl.where(match, 1, found_g)
                            for _ in tl.static_range(GROUP_LEVELS):
                                mid = (lo_g + hi_g) // 2
                                move = (hi_g - lo_g) > 1
                                above = tl.load(outer_base + mid) > h
                                hi_g = tl.where(move & above, mid, hi_g)
                                lo_g = tl.where(move & ~above, mid, lo_g)
                            token = lo_g
                        else:
                            inner_base = inner_buf_ptr + local_row * (SLOTS + 1)
                            grp = (x % GROUPS).to(tl.int32)
                            sl = (x // GROUPS).to(tl.int32)
                            start_h = tl.load(outer_base + grp)
                            _compute_slot_heights(
                                p_base,
                                q_base,
                                grp,
                                zp,
                                zq,
                                start_h,
                                inner_base,
                                VOCAB,
                                GROUPS,
                                SLOTS,
                            )
                            h = tl.load(inner_base + sl + 1) + (s_draw - px)

                            lo_s = tl.full((), -1, dtype=tl.int32)
                            hi_s = tl.full((), 0, dtype=tl.int32)
                            found_s = tl.full((), 0, dtype=tl.int32)
                            for level in tl.static_range(SLOT_LEVELS):
                                width_l = 1 << level
                                left_l = (sl // (2 * width_l)) * (2 * width_l)
                                is_left = (sl & width_l) == 0
                                outer_idx = tl.where(
                                    is_left, left_l + 2 * width_l, left_l
                                )
                                endpoint = tl.load(inner_base + outer_idx)
                                match = (found_s == 0) & tl.where(
                                    is_left, endpoint > h, endpoint <= h
                                )
                                lo_s = tl.where(
                                    match,
                                    tl.where(is_left, left_l + width_l, left_l),
                                    lo_s,
                                )
                                hi_s = tl.where(
                                    match,
                                    tl.where(
                                        is_left,
                                        left_l + 2 * width_l,
                                        left_l + width_l,
                                    ),
                                    hi_s,
                                )
                                found_s = tl.where(match, 1, found_s)

                            if found_s != 0:
                                for _ in tl.static_range(SLOT_LEVELS):
                                    mid = (lo_s + hi_s) // 2
                                    move = (hi_s - lo_s) > 1
                                    above = tl.load(inner_base + mid) > h
                                    hi_s = tl.where(move & above, mid, hi_s)
                                    lo_s = tl.where(move & ~above, mid, lo_s)
                                token = grp + lo_s * GROUPS
                            else:
                                lo_g = tl.full((), 0, dtype=tl.int32)
                                hi_g = tl.full((), GROUPS, dtype=tl.int32)
                                found_g = tl.full((), 0, dtype=tl.int32)
                                for level in tl.static_range(GROUP_LEVELS):
                                    width_l = 1 << level
                                    left_l = (grp // (2 * width_l)) * (2 * width_l)
                                    is_left = (grp & width_l) == 0
                                    outer_idx = tl.where(
                                        is_left, left_l + 2 * width_l, left_l
                                    )
                                    endpoint = tl.load(outer_base + outer_idx)
                                    match = (found_g == 0) & tl.where(
                                        is_left, endpoint > h, endpoint <= h
                                    )
                                    lo_g = tl.where(
                                        match,
                                        tl.where(is_left, left_l + width_l, left_l),
                                        lo_g,
                                    )
                                    hi_g = tl.where(
                                        match,
                                        tl.where(
                                            is_left,
                                            left_l + 2 * width_l,
                                            left_l + width_l,
                                        ),
                                        hi_g,
                                    )
                                    found_g = tl.where(match, 1, found_g)
                                for _ in tl.static_range(GROUP_LEVELS):
                                    mid = (lo_g + hi_g) // 2
                                    move = (hi_g - lo_g) > 1
                                    above = tl.load(outer_base + mid) > h
                                    hi_g = tl.where(move & above, mid, hi_g)
                                    lo_g = tl.where(move & ~above, mid, lo_g)
                                grp2 = lo_g
                                start_h2 = tl.load(outer_base + grp2)
                                _compute_slot_heights(
                                    p_base,
                                    q_base,
                                    grp2,
                                    zp,
                                    zq,
                                    start_h2,
                                    inner_base,
                                    VOCAB,
                                    GROUPS,
                                    SLOTS,
                                )
                                lo_s2 = tl.full((), 0, dtype=tl.int32)
                                hi_s2 = tl.full((), SLOTS, dtype=tl.int32)
                                for _ in tl.static_range(SLOT_LEVELS):
                                    mid = (lo_s2 + hi_s2) // 2
                                    move = (hi_s2 - lo_s2) > 1
                                    above = tl.load(inner_base + mid) > h
                                    hi_s2 = tl.where(move & above, mid, hi_s2)
                                    lo_s2 = tl.where(move & ~above, mid, lo_s2)
                                token = grp2 + lo_s2 * GROUPS

                        tl.store(ids_ptr + global_row, token.to(tl.int32))
                        tl.store(accepted_ptr + global_row, False)


def _is_stream_capturing(device: torch.device) -> bool:
    if device.type == "npu":
        return bool(torch.npu.is_current_stream_capturing())
    if device.type == "cuda":
        return bool(torch.cuda.is_current_stream_capturing())
    return False


def triton_deepinfer_sample_ascend(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    *,
    draft_probs: torch.Tensor | None,
    draft_ids: torch.Tensor | None,
    verify: torch.Tensor | None,
    eos_token_id: int,
    max_gaps: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Ascend-native deterministic Split-V DeepInfer sampler.

    Matches the DeepInfer tensor and numerical contract with hardware FP32
    `tl.exp` (direct denominator, no `log` round-trip), static vocab-only
    Split-V chunking (`S = cdiv(V, 16384)`), value-only `(threshold, take)`
    cutoff extraction, and fused integer draw/interval-tree verification.
    Zero persistent device memory is retained.
    """
    if (draft_probs is None) != (draft_ids is None) or (draft_probs is None) != (
        verify is None
    ):
        raise ValueError("draft_probs, draft_ids and verify must be supplied together")
    rows, vocab = logits.shape
    if logits.dtype != torch.float32 or logits.device.type not in ("npu", "cuda"):
        raise ValueError("DeepInfer requires FP32 Ascend or CUDA logits")
    if logits.device.type == "npu" and rows > _MAX_CORE_DIM:
        raise ValueError(
            f"Ascend DeepInfer supports at most {_MAX_CORE_DIM} rows per launch"
        )
    if not 0 <= eos_token_id < vocab:
        raise ValueError("EOS must be in the output vocabulary")
    if not rows:
        return (
            torch.empty(0, device=logits.device, dtype=torch.int32),
            torch.empty_like(logits),
            None if verify is None else torch.empty_like(verify),
        )

    device = logits.device
    has_draft = draft_probs is not None
    if max_gaps is None:
        max_gaps = torch.full_like(temperatures, float("inf"))

    chunk_v, num_splits, norm_block, block_v, groups, slots, k_fast, _ = (
        _split_geometry(vocab)
    )
    group_tile = min(groups, 2048)
    sum_tile = min(groups, 512)
    num_sum_tiles = groups // sum_tile
    k_pad = max(64, 1 << (k_fast - 1).bit_length())
    block_levels = block_v.bit_length() - 1
    row_levels = vocab.bit_length()
    group_levels = groups.bit_length() - 1
    slot_levels = slots.bit_length() - 1

    ids = torch.empty(rows, device=device, dtype=torch.int32)
    probs = torch.empty_like(logits)
    accepted = torch.empty_like(verify) if has_draft else None

    row_tile = _row_tile_limit(num_splits, groups, has_draft)
    scratch_rows = min(rows, row_tile)

    chunk_max = torch.empty(
        (scratch_rows, num_splits), dtype=torch.float32, device=device
    )
    chunk_sum = torch.empty(
        (scratch_rows, num_splits), dtype=torch.float32, device=device
    )
    chunk_gt_mass = torch.empty(
        (scratch_rows, num_splits), dtype=torch.float32, device=device
    )
    chunk_eq_cnt = torch.empty(
        (scratch_rows, num_splits), dtype=torch.int32, device=device
    )
    row_f32 = torch.empty((scratch_rows, 6), dtype=torch.float32, device=device)
    row_i32 = torch.empty((scratch_rows, 6), dtype=torch.int32, device=device)
    part_p_hi = torch.empty(
        (scratch_rows, num_splits, groups), dtype=torch.int32, device=device
    )
    part_p_lo = torch.empty(
        (scratch_rows, num_splits, groups), dtype=torch.int32, device=device
    )
    tot_p = torch.empty((scratch_rows, groups), dtype=torch.int64, device=device)
    if has_draft:
        part_q_hi = torch.empty(
            (scratch_rows, num_splits, groups), dtype=torch.int32, device=device
        )
        part_q_lo = torch.empty(
            (scratch_rows, num_splits, groups), dtype=torch.int32, device=device
        )
        tot_q = torch.empty((scratch_rows, groups), dtype=torch.int64, device=device)
        outer_buf = torch.empty(
            (scratch_rows, groups + 1), dtype=torch.int64, device=device
        )
        inner_buf = torch.empty(
            (scratch_rows, slots + 1), dtype=torch.int64, device=device
        )
    else:
        part_q_hi = part_p_hi
        part_q_lo = part_p_lo
        tot_q = tot_p
        outer_buf = seeds
        inner_buf = seeds

    capturing = _is_stream_capturing(device)
    use_topk_fast = (not capturing) and (vocab > k_fast)
    unresolved = (
        torch.empty((scratch_rows,), dtype=torch.int32, device=device)
        if use_topk_fast
        else None
    )

    dummy_dp = probs
    dummy_ids = ids
    dummy_ver = ids

    for row_offset in range(0, rows, row_tile):
        chunk_rows = min(row_tile, rows - row_offset)

        # Stage 1: Split-V normalization + fixed 0..S-1 cross-split reduction.
        _ascend_norm_chunk_kernel[(chunk_rows, num_splits)](
            logits,
            temperatures,
            chunk_max,
            chunk_sum,
            row_offset,
            VOCAB=vocab,
            CHUNK_V=chunk_v,
            NORM_BLOCK=norm_block,
            NUM_SPLITS=num_splits,
            **_LAUNCH_OPTIONS,
        )
        _ascend_norm_reduce_kernel[(chunk_rows,)](
            temperatures,
            top_ps,
            top_ks,
            chunk_max,
            chunk_sum,
            row_f32,
            row_i32,
            row_offset,
            VOCAB=vocab,
            NUM_SPLITS=num_splits,
            **_LAUNCH_OPTIONS,
        )

        # Stage 2: Value-only (threshold, take) cutoff via CANN hardware topk/sort.
        run_full_sort = not use_topk_fast
        if use_topk_fast:
            assert unresolved is not None
            chunk_logits = logits[row_offset : row_offset + chunk_rows]
            topk_vals = torch.topk(
                chunk_logits, k_fast, dim=-1, largest=True, sorted=True
            ).values.contiguous()
            w_topk = torch.empty((chunk_rows, k_fast), dtype=torch.int64, device=device)
            _ascend_topk_weights_kernel[(chunk_rows,)](
                topk_vals,
                row_f32,
                row_i32,
                w_topk,
                K_FAST=k_fast,
                K_PAD=k_pad,
                **_LAUNCH_OPTIONS,
            )
            cum_w = w_topk.cumsum(-1)
            _ascend_cutoff_topk_kernel[(chunk_rows,)](
                topk_vals,
                cum_w,
                top_ps,
                max_gaps,
                row_f32,
                row_i32,
                unresolved,
                row_offset,
                VOCAB=vocab,
                K_FAST=k_fast,
                K_PAD=k_pad,
                **_LAUNCH_OPTIONS,
            )
            if bool(unresolved[:chunk_rows].any().item()):
                run_full_sort = True

        if run_full_sort:
            chunk_logits = logits[row_offset : row_offset + chunk_rows]
            sorted_vals = torch.sort(
                chunk_logits, dim=-1, descending=True, stable=False
            ).values.contiguous()
            parts = torch.empty(
                (chunk_rows, num_splits), dtype=torch.int64, device=device
            )
            _ascend_sorted_parts_kernel[(chunk_rows, num_splits)](
                sorted_vals,
                row_f32,
                row_i32,
                parts,
                row_offset,
                VOCAB=vocab,
                CHUNK_V=chunk_v,
                BLOCK_V=block_v,
                NUM_SPLITS=num_splits,
                **_LAUNCH_OPTIONS,
            )
            _ascend_cutoff_full_kernel[(chunk_rows,)](
                sorted_vals,
                top_ps,
                max_gaps,
                row_f32,
                row_i32,
                parts,
                row_offset,
                VOCAB=vocab,
                CHUNK_V=chunk_v,
                BLOCK_V=block_v,
                BLOCK_LEVELS=block_levels,
                NUM_SPLITS=num_splits,
                ROW_LEVELS=row_levels,
                **_LAUNCH_OPTIONS,
            )

        # Stage 3: Split-V retained mass & tie counts (skipping c_max < threshold chunks).
        _ascend_retained_chunk_kernel[(chunk_rows, num_splits)](
            logits,
            chunk_max,
            row_f32,
            row_i32,
            chunk_gt_mass,
            chunk_eq_cnt,
            row_offset,
            VOCAB=vocab,
            CHUNK_V=chunk_v,
            BLOCK_V=block_v,
            NUM_SPLITS=num_splits,
            **_LAUNCH_OPTIONS,
        )

        # Stage 4: Fused retained reduce, lowest-index tie-break, probs & chunk totals.
        _ascend_write_totals_chunk_kernel[(chunk_rows, num_splits)](
            logits,
            probs,
            draft_probs if has_draft else dummy_dp,
            verify if has_draft else dummy_ver,
            chunk_max,
            chunk_gt_mass,
            chunk_eq_cnt,
            row_f32,
            row_i32,
            part_p_hi,
            part_p_lo,
            part_q_hi,
            part_q_lo,
            row_offset,
            eos_token_id,
            VOCAB=vocab,
            CHUNK_V=chunk_v,
            NUM_SPLITS=num_splits,
            GROUPS=groups,
            GROUP_TILE=group_tile,
            HAS_DRAFT=has_draft,
            **_LAUNCH_OPTIONS,
        )

        # Stage 5a: deterministic 0..S-1 group totals + CANN hardware int64 cumsum.
        _ascend_sum_groups_kernel[(chunk_rows, num_sum_tiles)](
            part_p_hi,
            part_p_lo,
            part_q_hi,
            part_q_lo,
            verify if has_draft else dummy_ver,
            row_i32,
            tot_p,
            tot_q,
            row_offset,
            NUM_SPLITS=num_splits,
            GROUPS=groups,
            SUM_TILE=sum_tile,
            HAS_DRAFT=has_draft,
            **_LAUNCH_OPTIONS,
        )
        cdf_p = tot_p[:chunk_rows].cumsum(-1)
        cdf_q = tot_q[:chunk_rows].cumsum(-1) if has_draft else cdf_p

        # Stage 5b: exact Philox draw / two-level integer interval-tree verify.
        _ascend_draw_or_verify_kernel[(chunk_rows,)](
            probs,
            cdf_p,
            cdf_q,
            seeds,
            positions,
            draft_probs if has_draft else dummy_dp,
            draft_ids if has_draft else dummy_ids,
            verify if has_draft else dummy_ver,
            row_i32,
            outer_buf,
            inner_buf,
            ids,
            accepted if has_draft else dummy_ver,
            row_offset,
            eos_token_id,
            VOCAB=vocab,
            GROUPS=groups,
            GROUP_TILE=group_tile,
            SLOTS=slots,
            GROUP_LEVELS=group_levels,
            SLOT_LEVELS=slot_levels,
            HAS_DRAFT=has_draft,
            **_LAUNCH_OPTIONS,
        )

    return ids, probs, accepted
