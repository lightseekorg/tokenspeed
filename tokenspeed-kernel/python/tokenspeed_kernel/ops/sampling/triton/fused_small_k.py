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

"""Direct-from-logits fused small-K sampling and chain verification in Triton.

Eliminates full-vocabulary FP32 probability writes and re-reads for finite
small-K sampling (``top_k <= 128``) while preserving:

* Exact ``filter_apply_order="joint"`` semantics for single-token ``sample()``,
  computing exact full-vocabulary ``(row_max, Z_full)`` in the same single
  pass over logits (never substituting a candidate-only denominator).
* Exact ``top_k``-first (lowest-index tie-broken) then ``top_p``
  renormalization and sparse ``draft_probs`` chain rejection/residual/bonus
  sampling for multi-token ``verify()``.
* Zero-sync per-row device fallback for rows with ``top_k > max_k`` (e.g.
  pure Top-P or unfiltered), boundary tie overflow, or non-finite inputs,
  keeping eager and CUDA-graph execution on one single path without full-vocab
  temporary allocations.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling.triton.vocab_topk import (
    _ordered_key16,
    _ordered_key32,
)
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

_LOG2E = tl.constexpr(1.4426950408889634)
_FUSED_SMALL_K_MAX_K = 128
_FUSED_SMALL_K_PAD = 128
_FUSED_SMALL_K_CAP = 2048
_FUSED_SMALL_K_COUNT_STRIDE = tl.constexpr(32)
_FUSED_SMALL_K_SAMPLE_SCAN_BLOCK = 2048
_FUSED_SMALL_K_VERIFY_SCAN_BLOCK = 2048
_FUSED_SMALL_K_FALLBACK_BLOCK = 1024
_FUSED_SMALL_K_LANES = 1024
_FUSED_SMALL_K_STRIPES = 32
_FUSED_SMALL_K_MERGE_BLOCK = 256
_FUSED_SMALL_K_COL_MASK = tl.constexpr(0xFFFFFF)


@triton.jit
def _combine_max_i32(a, b):
    return tl.maximum(a, b)


@triton.jit
def _canonical_ordered_key16(x):
    # Canonicalize -0.0 to +0.0 so both zeros receive identical ordered keys.
    return _ordered_key16(tl.where(x == 0.0, tl.zeros_like(x), x))


@triton.jit
def _canonical_ordered_key32(x):
    # Canonicalize -0.0 to +0.0 so both zeros receive identical ordered keys.
    return _ordered_key32(tl.where(x == 0.0, tl.zeros_like(x), x))


@triton.jit
def _decode_key_value(vkey, IS_16BIT: tl.constexpr, IS_BF16: tl.constexpr):
    if IS_16BIT:
        bits = tl.where(vkey >= 0x8000, vkey ^ 0x8000, vkey ^ 0xFFFF).to(tl.uint16)
        if IS_BF16:
            return bits.to(tl.bfloat16, bitcast=True).to(tl.float32)
        return bits.to(tl.float16, bitcast=True).to(tl.float32)
    else:
        v64 = vkey.to(tl.int64)
        bits = tl.where(v64 >= 0x80000000, v64 ^ 0x80000000, v64 ^ 0xFFFFFFFF).to(
            tl.uint32
        )
        return bits.to(tl.float32, bitcast=True)


@triton.jit
def _small_k_bounds_kernel(
    logits_ptr,
    top_ks_ptr,
    safe_bounds_ptr,
    row_counts_ptr,
    fallback_flags_ptr,
    vocab_size: tl.constexpr,
    logits_row_stride: tl.constexpr,
    MAX_K: tl.constexpr,
    K_PAD: tl.constexpr,
    NUM_LANES: tl.constexpr,
    STRIPES: tl.constexpr,
    NUM_DRAFT: tl.constexpr,
    IS_16BIT: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Sample disjoint stripes to establish a safe inclusive top-K lower bound."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    k = tl.load(top_ks_ptr + row)
    tl.store(row_counts_ptr + row * _FUSED_SMALL_K_COUNT_STRIDE, 0)

    # Mark rows outside finite small-K for the zero-sync conditional fallback.
    if (k <= 0) | (k > MAX_K) | (k >= vocab_size):
        tl.store(safe_bounds_ptr + row, -1)
        if NUM_DRAFT == 1:
            tl.store(fallback_flags_ptr + row, 1)
        else:
            tl.atomic_max(fallback_flags_ptr + (row // NUM_DRAFT), 1)
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    if NUM_DRAFT == 1:
        tl.store(fallback_flags_ptr + row, 0)

    lane = tl.arange(0, NUM_LANES)
    stripe_stride: tl.constexpr = max(NUM_LANES, vocab_size // STRIPES)
    best_lane = tl.full((NUM_LANES,), -1, tl.int64)
    row_base = logits_ptr + row * logits_row_stride

    for j in tl.range(0, STRIPES):
        col = j * stripe_stride + lane
        valid = col < vocab_size
        x = tl.load(row_base + col.to(tl.int64), mask=valid, other=-float("inf"))
        if IS_16BIT:
            vk = _canonical_ordered_key16(x).to(tl.int64)
        else:
            vk = _canonical_ordered_key32(x.to(tl.float32))
        key = tl.where(
            valid, (vk << 24) | (_FUSED_SMALL_K_COL_MASK - col.to(tl.int64)), -1
        )
        best_lane = tl.maximum(best_lane, key)

    top = tl.topk(best_lane, K_PAD)
    ranks = tl.arange(0, K_PAD)
    safe_bound = tl.sum(tl.where(ranks == (k - 1), top, 0), axis=0)
    tl.store(safe_bounds_ptr + row, safe_bound)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _small_k_scan_kernel(
    logits_ptr,
    safe_bounds_ptr,
    cand_keys_ptr,
    row_counts_ptr,
    out_max_ptr,
    out_sum_ptr,
    temp_ptr,
    vocab_size: tl.constexpr,
    tiles: tl.constexpr,
    logits_row_stride: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK_V: tl.constexpr,
    COMPUTE_STATS: tl.constexpr,
    INCLUSIVE_TIES: tl.constexpr,
    IS_16BIT: tl.constexpr,
    IS_BF16: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Single-pass vectorized scan collecting candidates >= safe_bound (+ global softmax stats)."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    safe_bound = tl.load(safe_bounds_ptr + row)
    if safe_bound < 0:
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    tile = tl.program_id(1)
    safe_vk = (safe_bound >> 24).to(tl.int32) if IS_16BIT else (safe_bound >> 24)

    cols = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    valid = cols < vocab_size
    x = tl.load(
        logits_ptr + row * logits_row_stride + cols.to(tl.int64),
        mask=valid,
        other=-float("inf"),
        eviction_policy="evict_first",
    )

    temp = tl.load(temp_ptr + row).to(tl.float32)
    xf = x.to(tl.float32)
    if COMPUTE_STATS:
        inv_t = tl.where(temp == 0.0, 0.0, _LOG2E / temp)
        zero_inv_t = inv_t == 0.0
        bmax = tl.max(xf, axis=0)
        shift = tl.where(zero_inv_t, 0.0, bmax)
        bexp = tl.where(
            valid & ((xf != -float("inf")) | zero_inv_t),
            tl.exp2((xf - shift) * inv_t),
            0.0,
        )
        bsum = tl.sum(bexp, axis=0)
        off = row * tiles + tile
        tl.store(out_max_ptr + off, tl.where(bsum != bsum, float("nan"), bmax))
        tl.store(out_sum_ptr + off, bsum)

    if IS_16BIT:
        vk = _canonical_ordered_key16(x)
    else:
        vk = _canonical_ordered_key32(xf)

    finite_or_nan = xf != -float("inf")
    # Preserve distinct finite logits within FP32 exp2 rounding tolerance of
    # safe_val so both sample() and verify() retain candidates that quantize
    # to the same FP32 probability (e.g., 0.0 vs -1e-8 at temp=1.0). Exclude
    # -inf masked tokens (zero weight) so sparse grammar rows never overflow
    # the candidate buffer when the Kth sampled bound is -inf.
    safe_val = _decode_key_value(safe_vk, IS_16BIT, IS_BF16)
    margin = tl.maximum(temp, 0.0) * 1.0e-6
    near_tie = (safe_val != -float("inf")) & (xf >= safe_val - margin)
    hit = valid & finite_or_nan & ((vk >= safe_vk) | near_tie)

    n_hit = tl.sum(hit.to(tl.int32), axis=0)
    if n_hit == 1:
        gkey = tl.where(
            hit,
            (vk.to(tl.int64) << 24) | (_FUSED_SMALL_K_COL_MASK - cols.to(tl.int64)),
            -1,
        )
        one_key = tl.max(gkey, axis=0)
        if INCLUSIVE_TIES or (one_key >= safe_bound):
            base = tl.atomic_add(row_counts_ptr + row * _FUSED_SMALL_K_COUNT_STRIDE, 1)
            if base < CAP:
                tl.store(cand_keys_ptr + row * CAP + base.to(tl.int64), one_key)
    elif n_hit > 1:
        gkey = tl.where(
            hit,
            (vk.to(tl.int64) << 24) | (_FUSED_SMALL_K_COL_MASK - cols.to(tl.int64)),
            -1,
        )
        if INCLUSIVE_TIES:
            hit2 = hit
            n2 = n_hit
        else:
            hit2 = hit & (gkey >= safe_bound)
            n2 = tl.sum(hit2.to(tl.int32), axis=0)
        if n2 > 0:
            base = tl.atomic_add(row_counts_ptr + row * _FUSED_SMALL_K_COUNT_STRIDE, n2)
            if base < CAP:
                pos = tl.cumsum(hit2.to(tl.int32), axis=0) - 1
                dst = base + pos
                tl.store(
                    cand_keys_ptr + row * CAP + dst.to(tl.int64),
                    gkey,
                    mask=hit2 & (dst < CAP),
                )
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _small_k_merge_joint_sample_kernel(
    cand_keys_ptr,
    row_counts_ptr,
    safe_bounds_ptr,
    fallback_flags_ptr,
    pmax_ptr,
    psum_ptr,
    temp_ptr,
    top_ks_ptr,
    top_ps_ptr,
    seeds_ptr,
    offsets_ptr,
    out_ptr,
    vocab_size: tl.constexpr,
    tiles: tl.constexpr,
    PAD_TILES: tl.constexpr,
    CAP: tl.constexpr,
    K_PAD: tl.constexpr,
    MERGE_BLOCK: tl.constexpr,
    IS_16BIT: tl.constexpr,
    IS_BF16: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Merge candidates, apply exact full-vocab 'joint' Top-K+Top-P, and sample."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    if tl.load(safe_bounds_ptr + row) < 0:
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    cnt = tl.load(row_counts_ptr + row * _FUSED_SMALL_K_COUNT_STRIDE)
    if (cnt <= 0) | (cnt > CAP):
        tl.store(fallback_flags_ptr + row, 1)
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    temp = tl.load(temp_ptr + row).to(tl.float32)
    inv_t = tl.where(temp == 0.0, 0.0, _LOG2E / temp)
    zero_inv_t = inv_t == 0.0

    # Exact global full-vocab (gmax, Z_full) across all tiles.
    t_offs = tl.arange(0, PAD_TILES)
    t_mask = t_offs < tiles
    row_tile_base = row * tiles
    pm = tl.load(pmax_ptr + row_tile_base + t_offs, mask=t_mask, other=-float("inf"))
    ps = tl.load(psum_ptr + row_tile_base + t_offs, mask=t_mask, other=0.0)
    gmax = tl.max(pm, axis=0)
    gshift = tl.where(zero_inv_t, 0.0, gmax)
    gsum = tl.sum(
        tl.where(
            t_mask & (pm != -float("inf")),
            ps * tl.exp2((pm - gshift) * inv_t),
            0.0,
        ),
        axis=0,
    )
    if (
        (gmax != gmax)
        | (gmax == -float("inf"))
        | (gsum != gsum)
        | (gsum <= 0.0)
        | (temp < 0.0)
    ):
        tl.store(fallback_flags_ptr + row, 1)
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    offs = tl.arange(0, MERGE_BLOCK)
    row_base = cand_keys_ptr + row * CAP
    k0 = tl.load(row_base + offs.to(tl.int64), mask=offs < cnt, other=-1)
    best = tl.topk(k0, K_PAD)
    pos = MERGE_BLOCK
    while pos < cnt:
        idx = pos + offs
        k_next = tl.load(row_base + idx.to(tl.int64), mask=idx < cnt, other=-1)
        cand = tl.topk(k_next, K_PAD)
        merged = tl.reshape(tl.join(best, cand), (2 * K_PAD,))
        best = tl.topk(merged, K_PAD)
        pos += MERGE_BLOCK

    k = tl.load(top_ks_ptr + row)
    top_p = tl.load(top_ps_ptr + row).to(tl.float32)

    gcol = (_FUSED_SMALL_K_COL_MASK - (best & _FUSED_SMALL_K_COL_MASK)).to(tl.int32)
    vkey = best >> 24
    vals = _decode_key_value(vkey, IS_16BIT, IS_BF16)
    ranks = tl.arange(0, K_PAD)
    valid = (best >= 0) & (gcol < vocab_size)

    # Exact full-vocab probabilities for each candidate.
    inv_z = 1.0 / gsum
    p_full = tl.where(
        valid & ((vals != -float("inf")) | zero_inv_t),
        tl.exp2((vals - gshift) * inv_t) * inv_z,
        0.0,
    )

    # Check if positive-probability ties at the k-th normalized FP32 probability
    # extend past K_PAD when cnt > K_PAD (covers both exact logit ties and
    # distinct logits that quantize to the same FP32 probability). Zero-mass
    # candidates are already excluded by (p_full > 0.0), so underflowed tails
    # at kth_p == 0.0 cannot affect the draw.
    kth_p = tl.sum(tl.where(ranks == (k - 1), p_full, 0.0), axis=0)
    last_p = tl.sum(tl.where(ranks == (K_PAD - 1), p_full, 0.0), axis=0)
    if (cnt > K_PAD) & (kth_p > 0.0) & (last_p == kth_p):
        tl.store(fallback_flags_ptr + row, 1)
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    # Exact FlashInfer "joint" rule:
    # token j survives iff count(m: p[m] > p[j]) < k AND sum(p[m]: p[m] > p[j]) < top_p.
    # Because candidates are sorted descending by value (hence descending by p_full),
    # for each rank j, strict-greater elements are exactly ranks < first_eq[j].
    prev_rank = tl.maximum(ranks - 1, 0)
    prev_p = tl.gather(p_full, prev_rank, axis=0)
    is_new_group = (ranks == 0) | (p_full < prev_p)
    # Propagate group start index via associative max scan over ranks.
    group_start = tl.associative_scan(
        tl.where(is_new_group, ranks, 0), axis=0, combine_fn=_combine_max_i32
    )
    cum_p = tl.cumsum(p_full, axis=0)
    prev_group_end = tl.maximum(group_start - 1, 0)
    gt_mass = tl.where(group_start > 0, tl.gather(cum_p, prev_group_end, axis=0), 0.0)
    gt_cnt = group_start

    # Rank 0 (and any exact ties at rank 0) always has gt_cnt=0, gt_mass=0.
    keep = valid & (p_full > 0.0) & (gt_cnt < k) & ((gt_mass < top_p) | (gt_cnt == 0))
    p_kept = tl.where(keep, p_full, 0.0)

    # Sort surviving candidates by ascending token ID for canonical CDF scan.
    sort_id = tl.where(
        keep, gcol.to(tl.uint64), tl.full((K_PAD,), vocab_size, tl.uint64)
    )
    p_bits = p_kept.to(tl.uint32, bitcast=True).to(tl.uint64)
    packed = (sort_id << 32) | p_bits
    sorted_packed = tl.sort(packed, dim=0, descending=False)
    sorted_ids = (sorted_packed >> 32).to(tl.int32)
    sorted_p = (sorted_packed & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    sorted_valid = (sorted_ids < vocab_size) & (sorted_p > 0.0)

    total = tl.sum(sorted_p, axis=0)
    seed_i64 = tl.load(seeds_ptr + row)
    offset_i64 = tl.load(offsets_ptr + row)
    # Deterministic Philox4x32-10 draw keyed by (seed, offset, row).
    rng_seed = (seed_i64 ^ (seed_i64 >> 32)).to(tl.int32)
    rng_off = ((offset_i64 * 1000003 + row) & 0x7FFFFFFF).to(tl.int32)
    u = tl.rand(rng_seed, rng_off).to(tl.float32) * total

    cum = tl.cumsum(sorted_p, axis=0)
    hit = sorted_valid & (cum > u)
    first_tok = tl.min(tl.where(hit, sorted_ids, vocab_size), axis=0)
    last_tok = tl.max(tl.where(sorted_valid, sorted_ids, -1), axis=0)
    sampled = tl.where(
        first_tok < vocab_size,
        first_tok,
        tl.where(last_tok >= 0, last_tok, 0),
    )
    tl.store(out_ptr + row, sampled.to(tl.int32))
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _small_k_fallback_sample_kernel(
    logits_ptr,
    fallback_flags_ptr,
    temp_ptr,
    top_ks_ptr,
    top_ps_ptr,
    seeds_ptr,
    offsets_ptr,
    out_ptr,
    vocab_size: tl.constexpr,
    logits_row_stride: tl.constexpr,
    BLOCK_V: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Zero-sync fallback for rows outside finite small-K (pure Top-P, unfiltered, large-K, massive ties)."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    if tl.load(fallback_flags_ptr + row) == 0:
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    row_base = logits_ptr + row * logits_row_stride
    temp = tl.load(temp_ptr + row).to(tl.float32)
    k = tl.load(top_ks_ptr + row)
    top_p = tl.load(top_ps_ptr + row).to(tl.float32)
    inv_t = tl.where(temp == 0.0, 0.0, _LOG2E / temp)
    zero_inv_t = inv_t == 0.0

    # Pass 1: exact global max and Z_full.
    gmax = tl.full((), -float("inf"), tl.float32)
    gsum = tl.full((), 0.0, tl.float32)
    has_nan = tl.full((), 0, tl.int32)
    tiles: tl.constexpr = tl.cdiv(vocab_size, BLOCK_V)
    for t in tl.range(0, tiles):
        cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
        valid = cols < vocab_size
        x = tl.load(row_base + cols.to(tl.int64), mask=valid, other=-float("inf")).to(
            tl.float32
        )
        has_nan = tl.where(
            tl.sum((valid & (x != x)).to(tl.int32), axis=0) > 0, 1, has_nan
        )
        bmax = tl.max(x, axis=0)
        new_max = tl.maximum(gmax, bmax)
        if zero_inv_t:
            gsum += tl.sum(valid.to(tl.float32), axis=0)
        else:
            scale_old = tl.where(
                gmax == -float("inf"), 0.0, tl.exp2((gmax - new_max) * inv_t)
            )
            bexp = tl.where(
                valid & (x != -float("inf")),
                tl.exp2((x - new_max) * inv_t),
                0.0,
            )
            gsum = gsum * scale_old + tl.sum(bexp, axis=0)
        gmax = new_max

    if (has_nan > 0) | (gmax == -float("inf")) | (gsum <= 0.0) | (gsum != gsum):
        tl.store(out_ptr + row, 0)
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    inv_z = 1.0 / gsum
    gshift = tl.where(zero_inv_t, 0.0, gmax)
    p_max = tl.where(zero_inv_t, inv_z, inv_z)

    # Determine joint cutoff probability pivot in [0, p_max] via 31-step uint32
    # ordered-bit bisection (non-negative FP32 values are strictly monotonic as
    # uint32, giving exact 1-ULP convergence across all exponents).
    # For unfiltered rows (k >= vocab_size or k <= 0) and top_p >= 1.0, pivot = 0.0.
    eff_k = tl.where((k <= 0) | (k > vocab_size), vocab_size, k)
    need_filter = (eff_k < vocab_size) | (top_p < 1.0)
    if need_filter:
        u_lo = tl.full((), 0, tl.uint32)
        u_hi = tl.minimum(
            tl.maximum(p_max, 0.0).to(tl.uint32, bitcast=True),
            tl.full((), 0x40000000, tl.uint32),
        )
        for _ in tl.range(0, 31):
            u_mid = (u_lo + u_hi) >> 1
            mid = u_mid.to(tl.float32, bitcast=True)
            gt_cnt = tl.full((), 0, tl.int32)
            gt_mass = tl.full((), 0.0, tl.float32)
            for t in tl.range(0, tiles):
                cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
                valid = cols < vocab_size
                x = tl.load(
                    row_base + cols.to(tl.int64), mask=valid, other=-float("inf")
                ).to(tl.float32)
                p = tl.where(
                    valid & ((x != -float("inf")) | zero_inv_t),
                    tl.exp2((x - gshift) * inv_t) * inv_z,
                    0.0,
                )
                gt = valid & (p > mid)
                gt_cnt += tl.sum(gt.to(tl.int32), axis=0)
                gt_mass += tl.sum(tl.where(gt, p, 0.0), axis=0)
            # Keep tokens with gt_cnt < eff_k and (top_p >= 1.0 or gt_mass < top_p).
            ok = (gt_cnt < eff_k) & ((top_p >= 1.0) | (gt_mass < top_p))
            u_hi = tl.where(ok, u_mid, u_hi)
            u_lo = tl.where(ok, u_lo, u_mid)
        pivot = u_hi.to(tl.float32, bitcast=True)
    else:
        pivot = tl.full((), 0.0, tl.float32)

    # Pass 2: sum surviving mass (p >= pivot, or p > 0 if unfiltered).
    surv_total = tl.full((), 0.0, tl.float32)
    for t in tl.range(0, tiles):
        cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
        valid = cols < vocab_size
        x = tl.load(row_base + cols.to(tl.int64), mask=valid, other=-float("inf")).to(
            tl.float32
        )
        p = tl.where(
            valid & ((x != -float("inf")) | zero_inv_t),
            tl.exp2((x - gshift) * inv_t) * inv_z,
            0.0,
        )
        keep = valid & (p > 0.0) & (p >= pivot)
        surv_total += tl.sum(tl.where(keep, p, 0.0), axis=0)

    seed_i64 = tl.load(seeds_ptr + row)
    offset_i64 = tl.load(offsets_ptr + row)
    rng_seed = (seed_i64 ^ (seed_i64 >> 32)).to(tl.int32)
    rng_off = ((offset_i64 * 1000003 + row) & 0x7FFFFFFF).to(tl.int32)
    u = tl.rand(rng_seed, rng_off).to(tl.float32) * surv_total

    # Pass 3: ascending token-ID inverse CDF scan.
    running = tl.full((), 0.0, tl.float32)
    picked = tl.full((), -1, tl.int32)
    last_tok = tl.full((), 0, tl.int32)
    for t in tl.range(0, tiles):
        if picked < 0:
            cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
            valid = cols < vocab_size
            x = tl.load(
                row_base + cols.to(tl.int64), mask=valid, other=-float("inf")
            ).to(tl.float32)
            p = tl.where(
                valid & ((x != -float("inf")) | zero_inv_t),
                tl.exp2((x - gshift) * inv_t) * inv_z,
                0.0,
            )
            keep = valid & (p > 0.0) & (p >= pivot)
            pk = tl.where(keep, p, 0.0)
            tile_sum = tl.sum(pk, axis=0)
            tile_last = tl.max(tl.where(keep, cols, -1), axis=0)
            last_tok = tl.where(tile_last >= 0, tile_last, last_tok)
            if running + tile_sum > u:
                cum = running + tl.cumsum(pk, axis=0)
                hit = keep & (cum > u)
                cand = tl.min(tl.where(hit, cols, vocab_size), axis=0)
                picked = tl.where(cand < vocab_size, cand, picked)
            running += tile_sum

    sampled = tl.where(picked >= 0, picked, last_tok)
    tl.store(out_ptr + row, sampled.to(tl.int32))
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _small_k_verify_merge_renorm_kernel(
    cand_keys_ptr,
    row_counts_ptr,
    safe_bounds_ptr,
    req_fallback_ptr,
    temp_ptr,
    top_ks_ptr,
    top_ps_ptr,
    cand_ids_ptr,
    cand_probs_ptr,
    vocab_size: tl.constexpr,
    CAP: tl.constexpr,
    MERGE_K_PAD: tl.constexpr,
    OUT_K_PAD: tl.constexpr,
    MERGE_BLOCK: tl.constexpr,
    NUM_DRAFT: tl.constexpr,
    IS_16BIT: tl.constexpr,
    IS_BF16: tl.constexpr,
    GREEDY_RAW_LOGIT_ARGMAX: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Merge Top-K candidates and apply exact Top-K-first then Top-P renormalization."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    req = row // NUM_DRAFT
    if tl.load(safe_bounds_ptr + row) < 0:
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    cnt = tl.load(row_counts_ptr + row * _FUSED_SMALL_K_COUNT_STRIDE)
    if (cnt <= 0) | (cnt > CAP):
        tl.atomic_max(req_fallback_ptr + req, 1)
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    k = tl.load(top_ks_ptr + row)
    top_p = tl.load(top_ps_ptr + row).to(tl.float32)
    temp = tl.load(temp_ptr + row).to(tl.float32)
    if temp < 0.0:
        tl.atomic_max(req_fallback_ptr + req, 1)
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    offs = tl.arange(0, MERGE_BLOCK)
    row_base = cand_keys_ptr + row * CAP
    m0 = offs < cnt
    k0 = tl.load(row_base + offs.to(tl.int64), mask=m0, other=-1)
    v0 = _decode_key_value(k0 >> 24, IS_16BIT, IS_BF16)
    vmax = tl.max(tl.where(m0, v0, -float("inf")), axis=0)
    any_nan = tl.sum((m0 & (v0 != v0)).to(tl.int32), axis=0) > 0
    pos = MERGE_BLOCK
    while pos < cnt:
        idx = pos + offs
        m_next = idx < cnt
        k_next = tl.load(row_base + idx.to(tl.int64), mask=m_next, other=-1)
        v_next = _decode_key_value(k_next >> 24, IS_16BIT, IS_BF16)
        vmax = tl.maximum(vmax, tl.max(tl.where(m_next, v_next, -float("inf")), axis=0))
        any_nan = any_nan | (
            tl.sum((m_next & (v_next != v_next)).to(tl.int32), axis=0) > 0
        )
        pos += MERGE_BLOCK

    if any_nan | (vmax == -float("inf")):
        tl.atomic_max(req_fallback_ptr + req, 1)
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    inv_t = tl.where(temp == 0.0, 0.0, _LOG2E / temp)
    zero_inv_t = inv_t == 0.0
    if GREEDY_RAW_LOGIT_ARGMAX:
        use_raw_logit_rank = zero_inv_t | (k == 1)
    else:
        use_raw_logit_rank = zero_inv_t

    # Rank candidates by raw logit descending (for temp == 0 or deferred-compatible
    # K == 1) or by FP32 unnormalized probability weight descending, breaking ties
    # by ascending token ID.
    if use_raw_logit_rank:
        p0 = k0
        u0 = tl.zeros((MERGE_BLOCK,), dtype=tl.uint32)
    else:
        w0 = tl.where(m0 & (v0 != -float("inf")), tl.exp2((v0 - vmax) * inv_t), 0.0)
        u0 = tl.where(
            m0, w0.to(tl.uint32, bitcast=True), tl.full((MERGE_BLOCK,), 0, tl.uint32)
        )
        p0 = tl.where(
            m0,
            (u0.to(tl.int64) << 24) | (k0 & _FUSED_SMALL_K_COL_MASK),
            -1,
        )
    best = tl.topk(p0, MERGE_K_PAD)
    pos = MERGE_BLOCK
    while pos < cnt:
        idx = pos + offs
        m_next = idx < cnt
        k_next = tl.load(row_base + idx.to(tl.int64), mask=m_next, other=-1)
        if use_raw_logit_rank:
            p_next = k_next
        else:
            v_next = _decode_key_value(k_next >> 24, IS_16BIT, IS_BF16)
            w_next = tl.where(
                m_next & (v_next != -float("inf")),
                tl.exp2((v_next - vmax) * inv_t),
                0.0,
            )
            p_next = tl.where(
                m_next,
                (w_next.to(tl.uint32, bitcast=True).to(tl.int64) << 24)
                | (k_next & _FUSED_SMALL_K_COL_MASK),
                -1,
            )
        cand = tl.topk(p_next, MERGE_K_PAD)
        merged = tl.reshape(tl.join(best, cand), (2 * MERGE_K_PAD,))
        best = tl.topk(merged, MERGE_K_PAD)
        pos += MERGE_BLOCK

    gcol = (_FUSED_SMALL_K_COL_MASK - (best & _FUSED_SMALL_K_COL_MASK)).to(tl.int32)
    ranks = tl.arange(0, MERGE_K_PAD)
    present = (best >= 0) & (gcol < vocab_size)
    valid = present & (ranks < k)

    # Full-row normalization (w * inv_z) can merge distinct unnormalized weights
    # within <= 2 FP32 ULPs into an exact probability tie, changing ascending-ID
    # tie winners at the Top-K (or Top-P) boundary. Route rows with any near-ULP
    # neighbor (<= 16 ULPs) to _small_k_fallback_verify_kernel so they are ranked
    # using the exact full-row normalized FP32 probabilities.
    if not use_raw_logit_rank:
        u_top = tl.where(
            present,
            (best >> 24).to(tl.uint32),
            tl.full((MERGE_K_PAD,), 0, tl.uint32),
        )
        u_k = tl.sum(
            tl.where(ranks == (k - 1), u_top, tl.full((MERGE_K_PAD,), 0, tl.uint32)),
            axis=0,
        )
        ambiguous = tl.full((), False, tl.int1)
        if u_k > 0:
            near0 = (
                m0
                & (u0 > 0)
                & (((u_k > u0) & (u_k - u0 <= 16)) | ((u0 > u_k) & (u0 - u_k <= 16)))
            )
            ambiguous = tl.sum(near0.to(tl.int32), axis=0) > 0
            pos2 = MERGE_BLOCK
            while (pos2 < cnt) & (~ambiguous):
                idx = pos2 + offs
                m_next = idx < cnt
                k_next = tl.load(row_base + idx.to(tl.int64), mask=m_next, other=-1)
                v_next = _decode_key_value(k_next >> 24, IS_16BIT, IS_BF16)
                w_next = tl.where(
                    m_next & (v_next != -float("inf")),
                    tl.exp2((v_next - vmax) * inv_t),
                    0.0,
                )
                u_next = tl.where(
                    m_next,
                    w_next.to(tl.uint32, bitcast=True),
                    tl.full((MERGE_BLOCK,), 0, tl.uint32),
                )
                near_n = (
                    m_next
                    & (u_next > 0)
                    & (
                        ((u_k > u_next) & (u_k - u_next <= 16))
                        | ((u_next > u_k) & (u_next - u_k <= 16))
                    )
                )
                ambiguous = ambiguous | (tl.sum(near_n.to(tl.int32), axis=0) > 0)
                pos2 += MERGE_BLOCK
        if (top_p < 1.0) & (~ambiguous):
            u_succ = tl.gather(u_top, tl.minimum(ranks + 1, MERGE_K_PAD - 1), axis=0)
            near_adj = (
                valid
                & (ranks + 1 < k)
                & (u_succ > 0)
                & (u_top > u_succ)
                & (u_top - u_succ <= 16)
            )
            ambiguous = ambiguous | (tl.sum(near_adj.to(tl.int32), axis=0) > 0)
        if ambiguous:
            tl.atomic_max(req_fallback_ptr + req, 1)
            if ENABLE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return

    if k == 1:
        # Exact canonical one-hot at the rank-0 winner (raw logit or FP32 prob).
        probs = tl.where(ranks == 0, 1.0, 0.0)
        ids = tl.where(ranks == 0, gcol, vocab_size)
    else:
        if zero_inv_t:
            w = tl.where(valid, 1.0, 0.0)
        else:
            w = tl.where(
                valid,
                (best >> 24).to(tl.uint32).to(tl.float32, bitcast=True),
                0.0,
            )
        sum_k = tl.sum(w, axis=0)
        if (sum_k <= 0.0) | (sum_k != sum_k):
            tl.atomic_max(req_fallback_ptr + req, 1)
            if ENABLE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return
        # Top-P applied strictly AFTER Top-K (matching fused_topk_topp.cu):
        # keep prefix up to first rank where cumsum >= top_p * sum_k (inclusive).
        # Bypass Top-P when top_p >= 1.0 so tiny positive weights are not dropped
        # when cum_before rounds to sum_k in FP32.
        cum = tl.cumsum(w, axis=0)
        cum_before = cum - w
        budget = top_p * sum_k
        keep = (
            valid & (w > 0.0) & ((top_p >= 1.0) | (ranks == 0) | (cum_before < budget))
        )
        w_kept = tl.where(keep, w, 0.0)
        sum_kept = tl.sum(w_kept, axis=0)
        inv_kept = tl.where(sum_kept > 0.0, 1.0 / sum_kept, 0.0)
        probs = w_kept * inv_kept
        ids = tl.where(keep, gcol, vocab_size)

    out_mask = ranks < OUT_K_PAD
    out_base = row * OUT_K_PAD + ranks
    tl.store(cand_ids_ptr + out_base, ids.to(tl.int32), mask=out_mask)
    tl.store(cand_probs_ptr + out_base, probs.to(tl.float32), mask=out_mask)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _lookup_sparse_q_scalar(
    draft_q_ptr,
    draft_q_ids_ptr,
    draft_q_pos_ptr,
    slot,
    node_idx,
    q_slot,
    target_id,
    dq_top_k,
    dq_slot_stride,
    dq_step_stride,
    dq_node_stride,
    Q_BLOCK: tl.constexpr,
):
    """Look up draft q(target_id) from DraftTreeQ matching lookup_sparse_q."""
    q_base = slot * dq_slot_stride.to(tl.int64) + q_slot.to(
        tl.int64
    ) * dq_step_stride.to(tl.int64)
    hint = tl.load(draft_q_pos_ptr + slot * dq_node_stride.to(tl.int64) + node_idx).to(
        tl.int32
    )
    hint_ok = (hint >= 0) & (hint < dq_top_k)
    hint_id = tl.load(
        draft_q_ids_ptr + q_base + tl.where(hint_ok, hint, 0).to(tl.int64),
        mask=hint_ok,
        other=-1,
    )
    q_val = tl.full((), 0.0, tl.float32)
    if hint_ok & (hint_id == target_id):
        q_val = tl.load(draft_q_ptr + q_base + hint.to(tl.int64)).to(tl.float32)
    else:
        found = tl.full((), 0, tl.int32)
        c_base = tl.zeros((), dtype=tl.int32)
        q_offs = tl.arange(0, Q_BLOCK)
        while (c_base < dq_top_k) & (found == 0):
            c_idx = c_base + q_offs
            c_mask = c_idx < dq_top_k
            q_ids = tl.load(
                draft_q_ids_ptr + q_base + c_idx.to(tl.int64),
                mask=c_mask,
                other=-1,
            )
            eq = c_mask & (q_ids == target_id)
            first_c = tl.min(tl.where(eq, c_idx, dq_top_k), axis=0)
            if first_c < dq_top_k:
                q_val = tl.load(draft_q_ptr + q_base + first_c.to(tl.int64)).to(
                    tl.float32
                )
                found = 1
            c_base += Q_BLOCK
    return q_val


@triton.jit(
    do_not_specialize=[
        "dp_slot_stride",
        "dp_step_stride",
        "dq_num_slots",
        "dq_top_k",
        "dq_slot_stride",
        "dq_step_stride",
        "dq_node_stride",
        "reject_thresh",
    ],
    do_not_specialize_on_alignment=[
        "predicts_ptr",
        "accept_index_ptr",
        "accept_num_ptr",
        "candidates_ptr",
        "coins_ptr",
        "final_coins_ptr",
        "draft_probs_ptr",
        "draft_q_ptr",
        "draft_q_ids_ptr",
        "draft_q_slot_ptr",
        "draft_q_pos_ptr",
        "pool_idx_ptr",
    ],
)
def _small_k_sparse_chain_verify_kernel(
    cand_ids_ptr,
    cand_probs_ptr,
    req_fallback_ptr,
    predicts_ptr,
    accept_index_ptr,
    accept_num_ptr,
    candidates_ptr,
    coins_ptr,
    final_coins_ptr,
    draft_probs_ptr,
    draft_q_ptr,
    draft_q_ids_ptr,
    draft_q_slot_ptr,
    draft_q_pos_ptr,
    pool_idx_ptr,
    dp_slot_stride,
    dp_step_stride,
    dq_num_slots,
    dq_top_k,
    dq_slot_stride,
    dq_step_stride,
    dq_node_stride,
    reject_thresh,
    vocab_size: tl.constexpr,
    K_PAD: tl.constexpr,
    NUM_DRAFT: tl.constexpr,
    HAS_POOL_IDX: tl.constexpr,
    HAS_SPARSE_Q: tl.constexpr,
    SEED_UNSCORED_ARGMAX: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Sparse chain verification over <= K_PAD normalized target candidates."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    req = tl.program_id(0).to(tl.int64)
    if tl.load(req_fallback_ptr + req) != 0:
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    zero64 = tl.zeros((), dtype=tl.int64)
    base_idx = req * NUM_DRAFT
    tl.store(accept_index_ptr + base_idx, base_idx.to(tl.int32))

    if HAS_POOL_IDX:
        slot = tl.load(pool_idx_ptr + req).to(tl.int64)
    else:
        slot = req

    dp_slot_stride64 = dp_slot_stride.to(tl.int64)
    dp_step_stride64 = dp_step_stride.to(tl.int64)
    dq_slot_stride64 = dq_slot_stride.to(tl.int64)
    dq_step_stride64 = dq_step_stride.to(tl.int64)
    dq_node_stride64 = dq_node_stride.to(tl.int64)

    ranks = tl.arange(0, K_PAD)
    if SEED_UNSCORED_ARGMAX:
        for s in tl.static_range(0, NUM_DRAFT):
            top0 = tl.load(cand_ids_ptr + (base_idx + s) * K_PAD)
            tl.store(predicts_ptr + base_idx + s, tl.where(top0 < vocab_size, top0, 0))

    acc = tl.zeros((), dtype=tl.int32)
    rejected = tl.zeros((), dtype=tl.int32)
    for i in tl.static_range(1, NUM_DRAFT):
        if rejected == 0:
            step = i - 1
            draft_id = tl.load(candidates_ptr + base_idx + i).to(tl.int64)
            coin = tl.load(coins_ptr + base_idx + step).to(tl.float32)
            row_off = (base_idx + step) * K_PAD + ranks
            c_ids = tl.load(cand_ids_ptr + row_off)
            c_probs = tl.load(cand_probs_ptr + row_off)
            t_prob = tl.sum(
                tl.where(c_ids.to(tl.int64) == draft_id, c_probs, 0.0), axis=0
            )
            if HAS_SPARSE_Q:
                q_slot = tl.load(draft_q_slot_ptr + slot * dq_node_stride64 + i).to(
                    tl.int32
                )
                slot_ok = (
                    (q_slot >= 0)
                    & (q_slot < dq_num_slots)
                    & (draft_id >= 0)
                    & (draft_id < vocab_size)
                )
                if slot_ok:
                    d_prob = _lookup_sparse_q_scalar(
                        draft_q_ptr,
                        draft_q_ids_ptr,
                        draft_q_pos_ptr,
                        slot,
                        i,
                        q_slot,
                        draft_id.to(tl.int32),
                        dq_top_k,
                        dq_slot_stride64,
                        dq_step_stride64,
                        dq_node_stride64,
                        64,
                    )
                    accepted = coin * d_prob < t_prob
                else:
                    accepted = tl.full((), False, tl.int1)
            else:
                d_prob = tl.load(
                    draft_probs_ptr
                    + slot * dp_slot_stride64
                    + (zero64 + step) * dp_step_stride64
                    + draft_id
                ).to(tl.float32)
                accepted = (d_prob <= reject_thresh) & (coin * d_prob < t_prob)
            if accepted:
                tl.store(predicts_ptr + base_idx + step, draft_id.to(tl.int32))
                acc = acc + 1
                tl.store(accept_index_ptr + base_idx + i, (base_idx + i).to(tl.int32))
            else:
                rejected = rejected + 1

    tl.store(accept_num_ptr + req, acc)

    # Final residual (acc < NUM_DRAFT - 1) or bonus (acc == NUM_DRAFT - 1) draw.
    acc64 = acc.to(tl.int64)
    row_off = (base_idx + acc64) * K_PAD + ranks
    c_ids = tl.load(cand_ids_ptr + row_off)
    c_probs = tl.load(cand_probs_ptr + row_off)
    valid = (c_ids < vocab_size) & (c_probs > 0.0)

    if acc < NUM_DRAFT - 1:
        if HAS_SPARSE_Q:
            q_slot = tl.load(draft_q_slot_ptr + slot * dq_node_stride64 + acc64 + 1).to(
                tl.int32
            )
            if (q_slot >= 0) & (q_slot < dq_num_slots):
                q_base = (
                    slot * dq_slot_stride64 + q_slot.to(tl.int64) * dq_step_stride64
                )
                d_probs = tl.zeros((K_PAD,), dtype=tl.float32)
                c_base = tl.zeros((), dtype=tl.int32)
                q_offs = tl.arange(0, 16)
                while c_base < dq_top_k:
                    c_idx = c_base + q_offs
                    c_mask = c_idx < dq_top_k
                    q_v = tl.load(
                        draft_q_ptr + q_base + c_idx.to(tl.int64),
                        mask=c_mask,
                        other=0.0,
                    ).to(tl.float32)
                    q_id = tl.load(
                        draft_q_ids_ptr + q_base + c_idx.to(tl.int64),
                        mask=c_mask,
                        other=-1,
                    )
                    q_ok = c_mask & (q_v > 0.0) & (q_id >= 0) & (q_id < vocab_size)
                    match = (
                        valid[:, None]
                        & q_ok[None, :]
                        & (c_ids[:, None] == q_id[None, :])
                    )
                    has_match = tl.sum(match.to(tl.int32), axis=1) > 0
                    last_lane = tl.max(tl.where(match, q_offs[None, :], -1), axis=1)
                    matched_v = tl.sum(
                        tl.where(
                            q_offs[None, :] == last_lane[:, None],
                            q_v[None, :],
                            0.0,
                        ),
                        axis=1,
                    )
                    d_probs = tl.where(has_match, matched_v, d_probs)
                    c_base += 16
                diff = tl.where(valid, tl.maximum(c_probs - d_probs, 0.0), 0.0)
                # Degenerate zero-residual rejection caused by FP32 rounding:
                # match SparseChainVerifyDrawKernel target fallback.
                res_total = tl.sum(tl.where(valid & (diff > 0.0), diff, 0.0), axis=0)
                if not (res_total > 0.0):
                    diff = tl.where(valid, c_probs, 0.0)
            else:
                diff = tl.where(valid, c_probs, 0.0)
        else:
            draft_base = (
                draft_probs_ptr + slot * dp_slot_stride64 + acc64 * dp_step_stride64
            )
            safe_ids = tl.where(valid, c_ids.to(tl.int64), 0)
            d_probs = tl.load(draft_base + safe_ids, mask=valid, other=0.0).to(
                tl.float32
            )
            d_probs = tl.where(d_probs > reject_thresh, 0.0, d_probs)
            diff = tl.where(valid, tl.maximum(c_probs - d_probs, 0.0), 0.0)
    else:
        diff = tl.where(valid, c_probs, 0.0)

    # Sort surviving candidates by ascending token ID to match _triton_chain_verify_sample.
    pos_mask = valid & (diff > 0.0)
    sort_id = tl.where(
        pos_mask, c_ids.to(tl.uint64), tl.full((K_PAD,), vocab_size, tl.uint64)
    )
    diff_bits = diff.to(tl.uint32, bitcast=True).to(tl.uint64)
    packed = (sort_id << 32) | diff_bits
    sorted_packed = tl.sort(packed, dim=0, descending=False)
    sorted_ids = (sorted_packed >> 32).to(tl.int32)
    sorted_diff = (
        (sorted_packed & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    )
    sorted_pos = (sorted_ids < vocab_size) & (sorted_diff > 0.0)

    total = tl.sum(sorted_diff, axis=0)
    sampled = tl.full((), vocab_size - 1, tl.int32)
    if total > 0.0:
        u = tl.load(final_coins_ptr + req).to(tl.float32) * total
        cum = tl.cumsum(sorted_diff, axis=0)
        hit = sorted_pos & (cum > u)
        first_tok = tl.min(tl.where(hit, sorted_ids, vocab_size), axis=0)
        last_tok = tl.max(tl.where(sorted_pos, sorted_ids, -1), axis=0)
        sampled = tl.where(
            first_tok < vocab_size,
            first_tok,
            tl.where(last_tok >= 0, last_tok, vocab_size - 1),
        )
    tl.store(predicts_ptr + base_idx + acc64, sampled.to(tl.int32))
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _fallback_row_argmax(
    row_base,
    vocab_size: tl.constexpr,
    tiles: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Find lowest-index maximum non-NaN raw logit token ID (vocab_size if all-NaN)."""
    best_val = tl.full((), -float("inf"), tl.float32)
    best_col = tl.full((), vocab_size, tl.int32)
    for t in tl.range(0, tiles):
        cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
        valid = cols < vocab_size
        x = tl.load(row_base + cols.to(tl.int64), mask=valid, other=float("nan")).to(
            tl.float32
        )
        t_max = tl.max(tl.where(x == x, x, -float("inf")), axis=0)
        t_col = tl.min(tl.where(valid & (x == t_max), cols, vocab_size), axis=0)
        better = (t_col < vocab_size) & ((best_col == vocab_size) | (t_max > best_val))
        best_val = tl.where(better, t_max, best_val)
        best_col = tl.where(better, t_col, best_col)
    return best_col


@triton.jit
def _fallback_verify_row_filter(
    row_base,
    temp,
    k,
    top_p,
    vocab_size: tl.constexpr,
    tiles: tl.constexpr,
    BLOCK_V: tl.constexpr,
    GREEDY_RAW_LOGIT_ARGMAX: tl.constexpr,
):
    """Compute exact Top-K (ascending-ID tie-broken) then Top-P filter parameters."""
    inv_t = tl.where(temp == 0.0, 0.0, _LOG2E / temp)
    zero_inv_t = inv_t == 0.0
    eff_k = tl.where((k <= 0) | (k > vocab_size), vocab_size, k)

    # Exact canonical one-hot for K == 1 when raw-logit argmax is selected
    # (temp == 0 or deferred-compatible greedy verification).
    if GREEDY_RAW_LOGIT_ARGMAX:
        use_raw_greedy = eff_k == 1
    else:
        use_raw_greedy = (eff_k == 1) & zero_inv_t
    if use_raw_greedy:
        argmax_col = _fallback_row_argmax(row_base, vocab_size, tiles, BLOCK_V)
        return (
            tl.full((), 0.0, tl.float32),
            inv_t,
            zero_inv_t,
            tl.full((), 1.0, tl.float32),
            tl.full((), 0.0, tl.float32),
            tl.full((), vocab_size, tl.int32),
            tl.full((), 0.0, tl.float32),
            tl.full((), vocab_size, tl.int32),
            tl.full((), 1.0, tl.float32),
            argmax_col,
        )

    # Online softmax statistics for the row.
    gmax = tl.full((), -float("inf"), tl.float32)
    gsum = tl.full((), 0.0, tl.float32)
    for t in tl.range(0, tiles):
        cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
        valid = cols < vocab_size
        x = tl.load(row_base + cols.to(tl.int64), mask=valid, other=-float("inf")).to(
            tl.float32
        )
        bmax = tl.max(x, axis=0)
        new_max = tl.maximum(gmax, bmax)
        if zero_inv_t:
            gsum += tl.sum(valid.to(tl.float32), axis=0)
        else:
            sc = tl.where(
                gmax == -float("inf"),
                0.0,
                tl.exp2((gmax - new_max) * inv_t),
            )
            bexp = tl.where(
                valid & (x != -float("inf")),
                tl.exp2((x - new_max) * inv_t),
                0.0,
            )
            gsum = gsum * sc + tl.sum(bexp, axis=0)
        gmax = new_max

    inv_z = tl.where((gmax != -float("inf")) & (gsum > 0.0), 1.0 / gsum, 0.0)
    gshift = tl.where(zero_inv_t, 0.0, gmax)

    # For K == 1 with temp > 0 when raw-logit argmax is disabled, use the exact
    # same FP32 normalized probability ordering and lowest-ID tie-break as
    # native softmax -> fused_topk_topp_renorm and _small_k_verify_merge_renorm_kernel.
    if not GREEDY_RAW_LOGIT_ARGMAX:
        if eff_k == 1:
            best_p = tl.full((), -1.0, tl.float32)
            best_col = tl.full((), 0, tl.int32)
            for t in tl.range(0, tiles):
                cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
                valid = cols < vocab_size
                x = tl.load(
                    row_base + cols.to(tl.int64), mask=valid, other=-float("inf")
                ).to(tl.float32)
                p = tl.where(
                    valid & (x != -float("inf")),
                    tl.exp2((x - gshift) * inv_t) * inv_z,
                    0.0,
                )
                t_max = tl.max(tl.where(valid, p, -1.0), axis=0)
                t_col = tl.min(tl.where(valid & (p == t_max), cols, vocab_size), axis=0)
                better = (t_max > best_p) & (t_col < vocab_size)
                best_p = tl.where(better, t_max, best_p)
                best_col = tl.where(better, t_col, best_col)
            return (
                gshift,
                inv_t,
                zero_inv_t,
                inv_z,
                tl.full((), 0.0, tl.float32),
                tl.full((), vocab_size, tl.int32),
                tl.full((), 0.0, tl.float32),
                tl.full((), vocab_size, tl.int32),
                tl.full((), 1.0, tl.float32),
                best_col,
            )
    u_inv_z = tl.minimum(
        tl.maximum(inv_z, 0.0).to(tl.uint32, bitcast=True),
        tl.full((), 0x40000000, tl.uint32),
    )

    # Step A: Exact Top-K cutoff with ascending token-ID tie-breaking.
    k_pivot = tl.full((), 0.0, tl.float32)
    k_max_col = tl.full((), vocab_size, tl.int32)
    if eff_k < vocab_size:
        u_lo = tl.full((), 0, tl.uint32)
        u_hi = u_inv_z
        for _ in tl.range(0, 31):
            u_mid = (u_lo + u_hi) >> 1
            mid = u_mid.to(tl.float32, bitcast=True)
            gt_cnt = tl.full((), 0, tl.int32)
            for t in tl.range(0, tiles):
                cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
                valid = cols < vocab_size
                x = tl.load(
                    row_base + cols.to(tl.int64), mask=valid, other=-float("inf")
                ).to(tl.float32)
                p = tl.where(
                    valid & ((x != -float("inf")) | zero_inv_t),
                    tl.exp2((x - gshift) * inv_t) * inv_z,
                    0.0,
                )
                gt_cnt += tl.sum((valid & (p > mid)).to(tl.int32), axis=0)
            ok = gt_cnt < eff_k
            u_hi = tl.where(ok, u_mid, u_hi)
            u_lo = tl.where(ok, u_lo, u_mid)
        k_pivot = u_hi.to(tl.float32, bitcast=True)

        # Count tokens strictly above k_pivot, then pick the lowest-ID ties at k_pivot.
        gt_cnt_k = tl.full((), 0, tl.int32)
        for t in tl.range(0, tiles):
            cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
            valid = cols < vocab_size
            x = tl.load(
                row_base + cols.to(tl.int64), mask=valid, other=-float("inf")
            ).to(tl.float32)
            p = tl.where(
                valid & ((x != -float("inf")) | zero_inv_t),
                tl.exp2((x - gshift) * inv_t) * inv_z,
                0.0,
            )
            gt_cnt_k += tl.sum((valid & (p > k_pivot)).to(tl.int32), axis=0)
        rem_k = eff_k - gt_cnt_k
        if rem_k > 0:
            eq_seen = tl.full((), 0, tl.int32)
            for t in tl.range(0, tiles):
                if k_max_col == vocab_size:
                    cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
                    valid = cols < vocab_size
                    x = tl.load(
                        row_base + cols.to(tl.int64), mask=valid, other=-float("inf")
                    ).to(tl.float32)
                    p = tl.where(
                        valid & ((x != -float("inf")) | zero_inv_t),
                        tl.exp2((x - gshift) * inv_t) * inv_z,
                        0.0,
                    )
                    eq = valid & (p == k_pivot)
                    tile_eq = tl.sum(eq.to(tl.int32), axis=0)
                    if eq_seen + tile_eq >= rem_k:
                        cum_eq = eq_seen + tl.cumsum(eq.to(tl.int32), axis=0)
                        hit = eq & (cum_eq == rem_k)
                        k_max_col = tl.min(tl.where(hit, cols, vocab_size), axis=0)
                    eq_seen += tile_eq

    # Step B: Exact Top-P cutoff over the Top-K set (bypassed when top_p >= 1.0).
    p_pivot = k_pivot
    p_max_col = k_max_col
    surv_mass = tl.full((), 0.0, tl.float32)
    if top_p < 1.0:
        topk_mass = tl.full((), 1.0, tl.float32)
        if eff_k < vocab_size:
            topk_mass = tl.full((), 0.0, tl.float32)
            for t in tl.range(0, tiles):
                cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
                valid = cols < vocab_size
                x = tl.load(
                    row_base + cols.to(tl.int64), mask=valid, other=-float("inf")
                ).to(tl.float32)
                p = tl.where(
                    valid & ((x != -float("inf")) | zero_inv_t),
                    tl.exp2((x - gshift) * inv_t) * inv_z,
                    0.0,
                )
                in_topk = valid & (
                    (p > k_pivot) | ((p == k_pivot) & (cols <= k_max_col))
                )
                topk_mass += tl.sum(tl.where(in_topk & (p > 0.0), p, 0.0), axis=0)

        budget = top_p * topk_mass
        u_lo = tl.maximum(k_pivot, 0.0).to(tl.uint32, bitcast=True)
        u_hi = u_inv_z
        for _ in tl.range(0, 31):
            u_mid = (u_lo + u_hi) >> 1
            mid = u_mid.to(tl.float32, bitcast=True)
            gt_m = tl.full((), 0.0, tl.float32)
            for t in tl.range(0, tiles):
                cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
                valid = cols < vocab_size
                x = tl.load(
                    row_base + cols.to(tl.int64), mask=valid, other=-float("inf")
                ).to(tl.float32)
                p = tl.where(
                    valid & ((x != -float("inf")) | zero_inv_t),
                    tl.exp2((x - gshift) * inv_t) * inv_z,
                    0.0,
                )
                in_topk = valid & (
                    (p > k_pivot) | ((p == k_pivot) & (cols <= k_max_col))
                )
                gt_m += tl.sum(tl.where(in_topk & (p > mid), p, 0.0), axis=0)
            ok = gt_m < budget
            u_hi = tl.where(ok, u_mid, u_hi)
            u_lo = tl.where(ok, u_lo, u_mid)
        p_pivot = u_hi.to(tl.float32, bitcast=True)

        # For finite Top-K, break Top-P boundary ties by ascending token ID to
        # match fused_topk_topp_renorm; pure Top-P keeps all ties at p_pivot.
        p_max_col = tl.full((), vocab_size, tl.int32)
        if eff_k < vocab_size:
            gt_p_mass = tl.full((), 0.0, tl.float32)
            for t in tl.range(0, tiles):
                cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
                valid = cols < vocab_size
                x = tl.load(
                    row_base + cols.to(tl.int64), mask=valid, other=-float("inf")
                ).to(tl.float32)
                p = tl.where(
                    valid & ((x != -float("inf")) | zero_inv_t),
                    tl.exp2((x - gshift) * inv_t) * inv_z,
                    0.0,
                )
                in_topk = valid & (
                    (p > k_pivot) | ((p == k_pivot) & (cols <= k_max_col))
                )
                gt_p_mass += tl.sum(tl.where(in_topk & (p > p_pivot), p, 0.0), axis=0)
            running_p = gt_p_mass
            for t in tl.range(0, tiles):
                if p_max_col == vocab_size:
                    cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
                    valid = cols < vocab_size
                    x = tl.load(
                        row_base + cols.to(tl.int64), mask=valid, other=-float("inf")
                    ).to(tl.float32)
                    p = tl.where(
                        valid & ((x != -float("inf")) | zero_inv_t),
                        tl.exp2((x - gshift) * inv_t) * inv_z,
                        0.0,
                    )
                    in_topk = valid & (
                        (p > k_pivot) | ((p == k_pivot) & (cols <= k_max_col))
                    )
                    eq_p = in_topk & (p == p_pivot) & (p > 0.0)
                    eq_w = tl.where(eq_p, p, 0.0)
                    tile_eq_m = tl.sum(eq_w, axis=0)
                    if running_p + tile_eq_m >= budget:
                        cum_p = running_p + tl.cumsum(eq_w, axis=0)
                        hit = eq_p & (cum_p >= budget)
                        p_max_col = tl.min(tl.where(hit, cols, vocab_size), axis=0)
                    running_p += tile_eq_m

        for t in tl.range(0, tiles):
            cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
            valid = cols < vocab_size
            x = tl.load(
                row_base + cols.to(tl.int64), mask=valid, other=-float("inf")
            ).to(tl.float32)
            p = tl.where(
                valid & ((x != -float("inf")) | zero_inv_t),
                tl.exp2((x - gshift) * inv_t) * inv_z,
                0.0,
            )
            in_topk = valid & ((p > k_pivot) | ((p == k_pivot) & (cols <= k_max_col)))
            keep = (
                in_topk
                & (p > 0.0)
                & ((p > p_pivot) | ((p == p_pivot) & (cols <= p_max_col)))
            )
            surv_mass += tl.sum(tl.where(keep, p, 0.0), axis=0)
    elif eff_k < vocab_size:
        for t in tl.range(0, tiles):
            cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
            valid = cols < vocab_size
            x = tl.load(
                row_base + cols.to(tl.int64), mask=valid, other=-float("inf")
            ).to(tl.float32)
            p = tl.where(
                valid & ((x != -float("inf")) | zero_inv_t),
                tl.exp2((x - gshift) * inv_t) * inv_z,
                0.0,
            )
            in_topk = valid & ((p > k_pivot) | ((p == k_pivot) & (cols <= k_max_col)))
            surv_mass += tl.sum(tl.where(in_topk & (p > 0.0), p, 0.0), axis=0)
    else:
        surv_mass = tl.full((), 1.0, tl.float32)

    return (
        gshift,
        inv_t,
        zero_inv_t,
        inv_z,
        k_pivot,
        k_max_col,
        p_pivot,
        p_max_col,
        surv_mass,
        tl.full((), -1, tl.int32),
    )


@triton.jit(
    do_not_specialize=[
        "dp_slot_stride",
        "dp_step_stride",
        "dq_num_slots",
        "dq_top_k",
        "dq_slot_stride",
        "dq_step_stride",
        "dq_node_stride",
        "reject_thresh",
    ],
    do_not_specialize_on_alignment=[
        "predicts_ptr",
        "accept_index_ptr",
        "accept_num_ptr",
        "candidates_ptr",
        "coins_ptr",
        "final_coins_ptr",
        "draft_probs_ptr",
        "draft_q_ptr",
        "draft_q_ids_ptr",
        "draft_q_slot_ptr",
        "draft_q_pos_ptr",
        "pool_idx_ptr",
    ],
)
def _small_k_fallback_verify_kernel(
    logits_ptr,
    req_fallback_ptr,
    temp_ptr,
    top_ks_ptr,
    top_ps_ptr,
    predicts_ptr,
    accept_index_ptr,
    accept_num_ptr,
    candidates_ptr,
    coins_ptr,
    final_coins_ptr,
    draft_probs_ptr,
    draft_q_ptr,
    draft_q_ids_ptr,
    draft_q_slot_ptr,
    draft_q_pos_ptr,
    pool_idx_ptr,
    dp_slot_stride,
    dp_step_stride,
    dq_num_slots,
    dq_top_k,
    dq_slot_stride,
    dq_step_stride,
    dq_node_stride,
    reject_thresh,
    vocab_size: tl.constexpr,
    logits_row_stride: tl.constexpr,
    NUM_DRAFT: tl.constexpr,
    HAS_POOL_IDX: tl.constexpr,
    HAS_SPARSE_Q: tl.constexpr,
    SEED_UNSCORED_ARGMAX: tl.constexpr,
    BLOCK_V: tl.constexpr,
    GREEDY_RAW_LOGIT_ARGMAX: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Zero-sync fallback verify for requests outside finite small-K or on candidate overflow."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    req = tl.program_id(0).to(tl.int64)
    if tl.load(req_fallback_ptr + req) == 0:
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    zero64 = tl.zeros((), dtype=tl.int64)
    base_idx = req * NUM_DRAFT
    tl.store(accept_index_ptr + base_idx, base_idx.to(tl.int32))
    if HAS_POOL_IDX:
        slot = tl.load(pool_idx_ptr + req).to(tl.int64)
    else:
        slot = req

    dp_slot_stride64 = dp_slot_stride.to(tl.int64)
    dp_step_stride64 = dp_step_stride.to(tl.int64)
    dq_slot_stride64 = dq_slot_stride.to(tl.int64)
    dq_step_stride64 = dq_step_stride.to(tl.int64)
    dq_node_stride64 = dq_node_stride.to(tl.int64)

    tiles: tl.constexpr = tl.cdiv(vocab_size, BLOCK_V)
    acc = tl.zeros((), dtype=tl.int32)
    rejected = tl.zeros((), dtype=tl.int32)

    # Evaluate acceptance for draft steps 0 .. NUM_DRAFT - 2.
    for i in tl.static_range(1, NUM_DRAFT):
        if rejected == 0:
            step = i - 1
            row = base_idx + step
            row_base = logits_ptr + row * logits_row_stride
            temp = tl.load(temp_ptr + row).to(tl.float32)
            k = tl.load(top_ks_ptr + row)
            top_p = tl.load(top_ps_ptr + row).to(tl.float32)

            draft_id = tl.load(candidates_ptr + base_idx + i).to(tl.int64)
            coin = tl.load(coins_ptr + base_idx + step).to(tl.float32)
            if HAS_SPARSE_Q:
                q_slot = tl.load(draft_q_slot_ptr + slot * dq_node_stride64 + i).to(
                    tl.int32
                )
                can_check = (
                    (q_slot >= 0)
                    & (q_slot < dq_num_slots)
                    & (draft_id >= 0)
                    & (draft_id < vocab_size)
                )
                d_prob = tl.full((), 0.0, tl.float32)
                if can_check:
                    d_prob = _lookup_sparse_q_scalar(
                        draft_q_ptr,
                        draft_q_ids_ptr,
                        draft_q_pos_ptr,
                        slot,
                        i,
                        q_slot,
                        draft_id.to(tl.int32),
                        dq_top_k,
                        dq_slot_stride64,
                        dq_step_stride64,
                        dq_node_stride64,
                        64,
                    )
            else:
                d_prob = tl.load(
                    draft_probs_ptr
                    + slot * dp_slot_stride64
                    + (zero64 + step) * dp_step_stride64
                    + draft_id
                ).to(tl.float32)
                can_check = d_prob <= reject_thresh

            if not can_check:
                rejected = rejected + 1
            else:
                (
                    gshift,
                    inv_t,
                    zero_inv_t,
                    inv_z,
                    k_pivot,
                    k_max_col,
                    p_pivot,
                    p_max_col,
                    surv_mass,
                    only_col,
                ) = _fallback_verify_row_filter(
                    row_base,
                    temp,
                    k,
                    top_p,
                    vocab_size,
                    tiles,
                    BLOCK_V,
                    GREEDY_RAW_LOGIT_ARGMAX,
                )
                if only_col >= 0:
                    t_prob = tl.where(
                        (only_col < vocab_size) & (draft_id == only_col.to(tl.int64)),
                        1.0,
                        0.0,
                    )
                else:
                    xd = tl.load(row_base + draft_id).to(tl.float32)
                    pd = tl.where(
                        (xd != -float("inf")) | zero_inv_t,
                        tl.exp2((xd - gshift) * inv_t) * inv_z,
                        0.0,
                    )
                    draft_col = draft_id.to(tl.int32)
                    in_topk_d = (pd > k_pivot) | (
                        (pd == k_pivot) & (draft_col <= k_max_col)
                    )
                    keep_d = (
                        in_topk_d
                        & (pd > 0.0)
                        & (
                            (pd > p_pivot)
                            | ((pd == p_pivot) & (draft_col <= p_max_col))
                        )
                    )
                    t_prob = tl.where(keep_d & (surv_mass > 0.0), pd / surv_mass, 0.0)
                if coin * d_prob < t_prob:
                    tl.store(predicts_ptr + base_idx + step, draft_id.to(tl.int32))
                    acc = acc + 1
                    tl.store(
                        accept_index_ptr + base_idx + i, (base_idx + i).to(tl.int32)
                    )
                else:
                    rejected = rejected + 1

    tl.store(accept_num_ptr + req, acc)

    # Final step acc: residual (acc < NUM_DRAFT - 1) or bonus (acc == NUM_DRAFT - 1).
    acc64 = acc.to(tl.int64)
    row = base_idx + acc64
    row_base = logits_ptr + row * logits_row_stride
    temp = tl.load(temp_ptr + row).to(tl.float32)
    k = tl.load(top_ks_ptr + row)
    top_p = tl.load(top_ps_ptr + row).to(tl.float32)

    (
        gshift,
        inv_t,
        zero_inv_t,
        inv_z,
        k_pivot,
        k_max_col,
        p_pivot,
        p_max_col,
        surv_mass,
        only_col,
    ) = _fallback_verify_row_filter(
        row_base,
        temp,
        k,
        top_p,
        vocab_size,
        tiles,
        BLOCK_V,
        GREEDY_RAW_LOGIT_ARGMAX,
    )

    inv_surv = tl.where(surv_mass > 0.0, 1.0 / surv_mass, 0.0)
    is_residual = acc < NUM_DRAFT - 1
    draft_base = draft_probs_ptr + slot * dp_slot_stride64 + acc64 * dp_step_stride64
    if HAS_SPARSE_Q:
        res_q_slot = tl.where(
            is_residual,
            tl.load(draft_q_slot_ptr + slot * dq_node_stride64 + acc64 + 1).to(
                tl.int32
            ),
            tl.full((), -1, tl.int32),
        )
        subtract_q = is_residual & (res_q_slot >= 0) & (res_q_slot < dq_num_slots)
        res_q_base = (
            slot * dq_slot_stride64
            + tl.maximum(res_q_slot, 0).to(tl.int64) * dq_step_stride64
        )
    else:
        subtract_q = is_residual
        res_q_base = zero64

    if only_col >= 0:
        if only_col >= vocab_size:
            sampled = tl.full((), vocab_size - 1, tl.int32)
        elif HAS_SPARSE_Q:
            # One-hot target at only_col: either residual has positive mass at
            # only_col, or zero-residual fallback draws from target (only_col).
            sampled = only_col
        elif is_residual:
            dp_only = tl.load(draft_base + only_col.to(tl.int64)).to(tl.float32)
            dp_only = tl.where(dp_only > reject_thresh, 0.0, dp_only)
            sampled = tl.where(
                1.0 - dp_only > 0.0, only_col, tl.full((), vocab_size - 1, tl.int32)
            )
        else:
            sampled = only_col
    else:
        # Total residual/bonus mass.
        total = tl.full((), 0.0, tl.float32)
        for t in tl.range(0, tiles):
            cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
            valid = cols < vocab_size
            x = tl.load(
                row_base + cols.to(tl.int64), mask=valid, other=-float("inf")
            ).to(tl.float32)
            p = tl.where(
                valid & ((x != -float("inf")) | zero_inv_t),
                tl.exp2((x - gshift) * inv_t) * inv_z,
                0.0,
            )
            in_topk = valid & ((p > k_pivot) | ((p == k_pivot) & (cols <= k_max_col)))
            keep = (
                in_topk
                & (p > 0.0)
                & ((p > p_pivot) | ((p == p_pivot) & (cols <= p_max_col)))
            )
            q = tl.where(keep, p * inv_surv, 0.0)
            if subtract_q:
                if HAS_SPARSE_Q:
                    dp = tl.zeros((BLOCK_V,), dtype=tl.float32)
                    if tl.sum(keep.to(tl.int32), axis=0) > 0:
                        tile_start = t * BLOCK_V
                        tile_end = tile_start + BLOCK_V
                        c_base = tl.zeros((), dtype=tl.int32)
                        q_offs = tl.arange(0, 64)
                        while c_base < dq_top_k:
                            c_idx = c_base + q_offs
                            c_mask = c_idx < dq_top_k
                            q_v = tl.load(
                                draft_q_ptr + res_q_base + c_idx.to(tl.int64),
                                mask=c_mask,
                                other=0.0,
                            ).to(tl.float32)
                            q_id = tl.load(
                                draft_q_ids_ptr + res_q_base + c_idx.to(tl.int64),
                                mask=c_mask,
                                other=-1,
                            )
                            in_tile = (
                                c_mask
                                & (q_v > 0.0)
                                & (q_id >= tile_start)
                                & (q_id < tile_end)
                            )
                            next_c = tl.min(tl.where(in_tile, c_idx, dq_top_k), axis=0)
                            while next_c < dq_top_k:
                                id_h = tl.load(
                                    draft_q_ids_ptr + res_q_base + next_c.to(tl.int64)
                                )
                                v_h = tl.load(
                                    draft_q_ptr + res_q_base + next_c.to(tl.int64)
                                ).to(tl.float32)
                                dp = tl.where(cols == id_h, v_h, dp)
                                in_tile = in_tile & (c_idx > next_c)
                                next_c = tl.min(
                                    tl.where(in_tile, c_idx, dq_top_k), axis=0
                                )
                            c_base += 64
                    diff = tl.maximum(q - dp, 0.0)
                else:
                    dp = tl.load(
                        draft_base + cols.to(tl.int64), mask=valid, other=0.0
                    ).to(tl.float32)
                    dp = tl.where(dp > reject_thresh, 0.0, dp)
                    diff = tl.maximum(q - dp, 0.0)
            else:
                diff = q
            total += tl.sum(diff, axis=0)

        if HAS_SPARSE_Q:
            if subtract_q & (not (total > 0.0)):
                # Degenerate zero-residual rejection: fall back to target law.
                subtract_q = tl.full((), False, tl.int1)
                total = tl.full((), 0.0, tl.float32)
                for t in tl.range(0, tiles):
                    cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
                    valid = cols < vocab_size
                    x = tl.load(
                        row_base + cols.to(tl.int64),
                        mask=valid,
                        other=-float("inf"),
                    ).to(tl.float32)
                    p = tl.where(
                        valid & ((x != -float("inf")) | zero_inv_t),
                        tl.exp2((x - gshift) * inv_t) * inv_z,
                        0.0,
                    )
                    in_topk = valid & (
                        (p > k_pivot) | ((p == k_pivot) & (cols <= k_max_col))
                    )
                    keep = (
                        in_topk
                        & (p > 0.0)
                        & ((p > p_pivot) | ((p == p_pivot) & (cols <= p_max_col)))
                    )
                    total += tl.sum(tl.where(keep, p * inv_surv, 0.0), axis=0)

        sampled = tl.full((), vocab_size - 1, tl.int32)
        if total > 0.0:
            u = tl.load(final_coins_ptr + req).to(tl.float32) * total
            running = tl.full((), 0.0, tl.float32)
            picked = tl.full((), -1, tl.int32)
            last_tok = tl.full((), -1, tl.int32)
            for t in tl.range(0, tiles):
                if picked < 0:
                    cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
                    valid = cols < vocab_size
                    x = tl.load(
                        row_base + cols.to(tl.int64), mask=valid, other=-float("inf")
                    ).to(tl.float32)
                    p = tl.where(
                        valid & ((x != -float("inf")) | zero_inv_t),
                        tl.exp2((x - gshift) * inv_t) * inv_z,
                        0.0,
                    )
                    in_topk = valid & (
                        (p > k_pivot) | ((p == k_pivot) & (cols <= k_max_col))
                    )
                    keep = (
                        in_topk
                        & (p > 0.0)
                        & ((p > p_pivot) | ((p == p_pivot) & (cols <= p_max_col)))
                    )
                    q = tl.where(keep, p * inv_surv, 0.0)
                    if subtract_q:
                        if HAS_SPARSE_Q:
                            dp = tl.zeros((BLOCK_V,), dtype=tl.float32)
                            if tl.sum(keep.to(tl.int32), axis=0) > 0:
                                tile_start = t * BLOCK_V
                                tile_end = tile_start + BLOCK_V
                                c_base = tl.zeros((), dtype=tl.int32)
                                q_offs = tl.arange(0, 64)
                                while c_base < dq_top_k:
                                    c_idx = c_base + q_offs
                                    c_mask = c_idx < dq_top_k
                                    q_v = tl.load(
                                        draft_q_ptr + res_q_base + c_idx.to(tl.int64),
                                        mask=c_mask,
                                        other=0.0,
                                    ).to(tl.float32)
                                    q_id = tl.load(
                                        draft_q_ids_ptr
                                        + res_q_base
                                        + c_idx.to(tl.int64),
                                        mask=c_mask,
                                        other=-1,
                                    )
                                    in_tile = (
                                        c_mask
                                        & (q_v > 0.0)
                                        & (q_id >= tile_start)
                                        & (q_id < tile_end)
                                    )
                                    next_c = tl.min(
                                        tl.where(in_tile, c_idx, dq_top_k), axis=0
                                    )
                                    while next_c < dq_top_k:
                                        id_h = tl.load(
                                            draft_q_ids_ptr
                                            + res_q_base
                                            + next_c.to(tl.int64)
                                        )
                                        v_h = tl.load(
                                            draft_q_ptr
                                            + res_q_base
                                            + next_c.to(tl.int64)
                                        ).to(tl.float32)
                                        dp = tl.where(cols == id_h, v_h, dp)
                                        in_tile = in_tile & (c_idx > next_c)
                                        next_c = tl.min(
                                            tl.where(in_tile, c_idx, dq_top_k), axis=0
                                        )
                                    c_base += 64
                            diff = tl.maximum(q - dp, 0.0)
                        else:
                            dp = tl.load(
                                draft_base + cols.to(tl.int64),
                                mask=valid,
                                other=0.0,
                            ).to(tl.float32)
                            dp = tl.where(dp > reject_thresh, 0.0, dp)
                            diff = tl.maximum(q - dp, 0.0)
                    else:
                        diff = q
                    pos_m = valid & (diff > 0.0)
                    tile_sum = tl.sum(diff, axis=0)
                    t_last = tl.max(tl.where(pos_m, cols, -1), axis=0)
                    last_tok = tl.where(t_last >= 0, t_last, last_tok)
                    if running + tile_sum > u:
                        cum = running + tl.cumsum(diff, axis=0)
                        cand = tl.min(
                            tl.where(pos_m & (cum > u), cols, vocab_size), axis=0
                        )
                        picked = tl.where(cand < vocab_size, cand, picked)
                    running += tile_sum
            sampled = tl.where(
                picked >= 0, picked, tl.where(last_tok >= 0, last_tok, vocab_size - 1)
            )
    tl.store(predicts_ptr + base_idx + acc64, sampled.to(tl.int32))

    # Populate rejected suffix rows with current-step argmax when logprobs gather
    # reads unscored prediction slots (matching _small_k_sparse_chain_verify_kernel).
    if SEED_UNSCORED_ARGMAX:
        for j in tl.static_range(1, NUM_DRAFT):
            if j > acc:
                unscored_base = logits_ptr + (base_idx + j) * logits_row_stride
                best_col = _fallback_row_argmax(
                    unscored_base, vocab_size, tiles, BLOCK_V
                )
                tl.store(
                    predicts_ptr + base_idx + j,
                    tl.where(best_col < vocab_size, best_col, 0),
                )

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "sampling",
    "fused_small_k_sample",
    name="triton_fused_small_k_sample",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures(
        "logits", "dense", {torch.bfloat16, torch.float16, torch.float32}
    ),
    priority=Priority.PORTABLE,
)
def triton_fused_small_k_sample(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    *,
    max_k: int,
    enable_pdl: bool,
) -> torch.Tensor:
    """Direct-from-logits small-K joint Top-K/Top-P sampling with zero-sync fallback."""
    rows, vocab_size = logits.shape
    if rows == 0:
        return out[:0]
    k_pad = triton.next_power_of_2(max_k)
    # Use a strictly larger merge width than max_k so rank (max_k - 1) is
    # distinct from the final tie-sentinel slot (sample_k_pad - 1).
    sample_k_pad = triton.next_power_of_2(max_k + 1)
    sample_merge_block = max(_FUSED_SMALL_K_MERGE_BLOCK, sample_k_pad)
    tiles = triton.cdiv(vocab_size, _FUSED_SMALL_K_SAMPLE_SCAN_BLOCK)
    pad_tiles = triton.next_power_of_2(tiles)
    is_16 = logits.dtype in (torch.bfloat16, torch.float16)
    is_bf16 = logits.dtype == torch.bfloat16
    pdl_kw = {"launch_pdl": True} if enable_pdl else {}

    device = logits.device
    safe_bounds = torch.empty((rows,), dtype=torch.int64, device=device)
    row_counts = torch.empty(
        (rows * _FUSED_SMALL_K_COUNT_STRIDE.value,), dtype=torch.int32, device=device
    )
    fallback_flags = torch.empty((rows,), dtype=torch.int32, device=device)
    cand_keys = torch.empty(
        (rows, _FUSED_SMALL_K_CAP), dtype=torch.int64, device=device
    )
    pmax = torch.empty((rows, tiles), dtype=torch.float32, device=device)
    psum = torch.empty((rows, tiles), dtype=torch.float32, device=device)

    with torch.cuda.device(device):
        _small_k_bounds_kernel[(rows,)](
            logits,
            top_ks,
            safe_bounds,
            row_counts,
            fallback_flags,
            vocab_size=vocab_size,
            logits_row_stride=logits.stride(0),
            MAX_K=max_k,
            K_PAD=k_pad,
            NUM_LANES=_FUSED_SMALL_K_LANES,
            STRIPES=_FUSED_SMALL_K_STRIPES,
            NUM_DRAFT=1,
            IS_16BIT=is_16,
            ENABLE_PDL=enable_pdl,
            num_warps=4,
            **pdl_kw,
        )
        _small_k_scan_kernel[(rows, tiles)](
            logits,
            safe_bounds,
            cand_keys,
            row_counts,
            pmax,
            psum,
            temperatures,
            vocab_size=vocab_size,
            tiles=tiles,
            logits_row_stride=logits.stride(0),
            CAP=_FUSED_SMALL_K_CAP,
            BLOCK_V=_FUSED_SMALL_K_SAMPLE_SCAN_BLOCK,
            COMPUTE_STATS=True,
            INCLUSIVE_TIES=True,
            IS_16BIT=is_16,
            IS_BF16=is_bf16,
            ENABLE_PDL=enable_pdl,
            num_warps=4,
            **pdl_kw,
        )
        _small_k_merge_joint_sample_kernel[(rows,)](
            cand_keys,
            row_counts,
            safe_bounds,
            fallback_flags,
            pmax,
            psum,
            temperatures,
            top_ks,
            top_ps,
            seeds,
            offsets,
            out,
            vocab_size=vocab_size,
            tiles=tiles,
            PAD_TILES=pad_tiles,
            CAP=_FUSED_SMALL_K_CAP,
            K_PAD=sample_k_pad,
            MERGE_BLOCK=sample_merge_block,
            IS_16BIT=is_16,
            IS_BF16=is_bf16,
            ENABLE_PDL=enable_pdl,
            num_warps=4,
            **pdl_kw,
        )
        _small_k_fallback_sample_kernel[(rows,)](
            logits,
            fallback_flags,
            temperatures,
            top_ks,
            top_ps,
            seeds,
            offsets,
            out,
            vocab_size=vocab_size,
            logits_row_stride=logits.stride(0),
            BLOCK_V=_FUSED_SMALL_K_FALLBACK_BLOCK,
            ENABLE_PDL=enable_pdl,
            num_warps=4,
            **pdl_kw,
        )
    return out[:rows]


@register_kernel(
    "sampling",
    "fused_small_k_chain_verify",
    name="triton_fused_small_k_chain_verify",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures(
        "logits", "dense", {torch.bfloat16, torch.float16, torch.float32}
    ),
    priority=Priority.PORTABLE,
)
def triton_fused_small_k_chain_verify(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    candidates: torch.Tensor,
    coins: torch.Tensor,
    final_coins: torch.Tensor,
    draft_probs: torch.Tensor | None,
    draft_pool_indices: torch.Tensor | None,
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    *,
    max_k: int,
    reject_draft_prob_threshold: float,
    seed_unscored_argmax: bool,
    greedy_raw_logit_argmax: bool,
    enable_pdl: bool,
    draft_q: torch.Tensor | None = None,
    draft_q_ids: torch.Tensor | None = None,
    draft_q_slot: torch.Tensor | None = None,
    draft_q_pos: torch.Tensor | None = None,
) -> None:
    """Direct-from-logits small-K Top-K/Top-P renorm + sparse chain verification."""
    batch_size, num_draft = candidates.shape
    if batch_size == 0:
        return
    rows, vocab_size = logits.shape
    k_pad = triton.next_power_of_2(max_k)
    verify_merge_k_pad = triton.next_power_of_2(max_k + 1)
    verify_merge_block = max(_FUSED_SMALL_K_MERGE_BLOCK, verify_merge_k_pad)
    tiles = triton.cdiv(vocab_size, _FUSED_SMALL_K_VERIFY_SCAN_BLOCK)
    is_16 = logits.dtype in (torch.bfloat16, torch.float16)
    is_bf16 = logits.dtype == torch.bfloat16
    pdl_kw = {"launch_pdl": True} if enable_pdl else {}
    has_pool = draft_pool_indices is not None
    pool_ptr = draft_pool_indices if has_pool else accept_token_num
    thresh = float(reject_draft_prob_threshold)
    has_sparse_q = draft_q is not None
    if has_sparse_q:
        assert (
            draft_q is not None
            and draft_q_ids is not None
            and draft_q_slot is not None
            and draft_q_pos is not None
        )
        dp_ptr = draft_q
        dp_slot_stride = 0
        dp_step_stride = 0
        dq_ptr = draft_q
        dq_ids_ptr = draft_q_ids
        dq_slot_ptr = draft_q_slot
        dq_pos_ptr = draft_q_pos
        dq_num_slots = draft_q.shape[1]
        dq_top_k = draft_q.shape[2]
        dq_slot_stride = draft_q.stride(0)
        dq_step_stride = draft_q.stride(1)
        dq_node_stride = draft_q_slot.stride(0)
    else:
        assert draft_probs is not None
        dp_ptr = draft_probs
        dp_slot_stride = draft_probs.stride(0)
        dp_step_stride = draft_probs.stride(1)
        dq_ptr = draft_probs
        dq_ids_ptr = accept_token_num
        dq_slot_ptr = accept_token_num
        dq_pos_ptr = accept_token_num
        dq_num_slots = 0
        dq_top_k = 0
        dq_slot_stride = 0
        dq_step_stride = 0
        dq_node_stride = 0

    device = logits.device
    safe_bounds = torch.empty((rows,), dtype=torch.int64, device=device)
    row_counts = torch.empty(
        (rows * _FUSED_SMALL_K_COUNT_STRIDE.value,), dtype=torch.int32, device=device
    )
    req_fallback = torch.zeros((batch_size,), dtype=torch.int32, device=device)
    cand_keys = torch.empty(
        (rows, _FUSED_SMALL_K_CAP), dtype=torch.int64, device=device
    )
    cand_ids = torch.empty((rows, k_pad), dtype=torch.int32, device=device)
    cand_probs = torch.empty((rows, k_pad), dtype=torch.float32, device=device)

    with torch.cuda.device(device):
        _small_k_bounds_kernel[(rows,)](
            logits,
            top_ks,
            safe_bounds,
            row_counts,
            req_fallback,
            vocab_size=vocab_size,
            logits_row_stride=logits.stride(0),
            MAX_K=max_k,
            K_PAD=k_pad,
            NUM_LANES=_FUSED_SMALL_K_LANES,
            STRIPES=_FUSED_SMALL_K_STRIPES,
            NUM_DRAFT=num_draft,
            IS_16BIT=is_16,
            ENABLE_PDL=enable_pdl,
            num_warps=4,
            **pdl_kw,
        )
        _small_k_scan_kernel[(rows, tiles)](
            logits,
            safe_bounds,
            cand_keys,
            row_counts,
            cand_keys,
            cand_keys,
            temperatures,
            vocab_size=vocab_size,
            tiles=tiles,
            logits_row_stride=logits.stride(0),
            CAP=_FUSED_SMALL_K_CAP,
            BLOCK_V=_FUSED_SMALL_K_VERIFY_SCAN_BLOCK,
            COMPUTE_STATS=False,
            INCLUSIVE_TIES=True,
            IS_16BIT=is_16,
            IS_BF16=is_bf16,
            ENABLE_PDL=enable_pdl,
            num_warps=4,
            **pdl_kw,
        )
        _small_k_verify_merge_renorm_kernel[(rows,)](
            cand_keys,
            row_counts,
            safe_bounds,
            req_fallback,
            temperatures,
            top_ks,
            top_ps,
            cand_ids,
            cand_probs,
            vocab_size=vocab_size,
            CAP=_FUSED_SMALL_K_CAP,
            MERGE_K_PAD=verify_merge_k_pad,
            OUT_K_PAD=k_pad,
            MERGE_BLOCK=verify_merge_block,
            NUM_DRAFT=num_draft,
            IS_16BIT=is_16,
            IS_BF16=is_bf16,
            GREEDY_RAW_LOGIT_ARGMAX=greedy_raw_logit_argmax,
            ENABLE_PDL=enable_pdl,
            num_warps=4,
            **pdl_kw,
        )
        _small_k_sparse_chain_verify_kernel[(batch_size,)](
            cand_ids,
            cand_probs,
            req_fallback,
            predicts,
            accept_index,
            accept_token_num,
            candidates,
            coins,
            final_coins,
            dp_ptr,
            dq_ptr,
            dq_ids_ptr,
            dq_slot_ptr,
            dq_pos_ptr,
            pool_ptr,
            dp_slot_stride,
            dp_step_stride,
            dq_num_slots,
            dq_top_k,
            dq_slot_stride,
            dq_step_stride,
            dq_node_stride,
            thresh,
            vocab_size=vocab_size,
            K_PAD=k_pad,
            NUM_DRAFT=num_draft,
            HAS_POOL_IDX=has_pool,
            HAS_SPARSE_Q=has_sparse_q,
            SEED_UNSCORED_ARGMAX=seed_unscored_argmax,
            ENABLE_PDL=enable_pdl,
            num_warps=2,
            **pdl_kw,
        )
        _small_k_fallback_verify_kernel[(batch_size,)](
            logits,
            req_fallback,
            temperatures,
            top_ks,
            top_ps,
            predicts,
            accept_index,
            accept_token_num,
            candidates,
            coins,
            final_coins,
            dp_ptr,
            dq_ptr,
            dq_ids_ptr,
            dq_slot_ptr,
            dq_pos_ptr,
            pool_ptr,
            dp_slot_stride,
            dp_step_stride,
            dq_num_slots,
            dq_top_k,
            dq_slot_stride,
            dq_step_stride,
            dq_node_stride,
            thresh,
            vocab_size=vocab_size,
            logits_row_stride=logits.stride(0),
            NUM_DRAFT=num_draft,
            HAS_POOL_IDX=has_pool,
            HAS_SPARSE_Q=has_sparse_q,
            SEED_UNSCORED_ARGMAX=seed_unscored_argmax,
            BLOCK_V=_FUSED_SMALL_K_FALLBACK_BLOCK,
            GREEDY_RAW_LOGIT_ARGMAX=greedy_raw_logit_argmax,
            ENABLE_PDL=enable_pdl,
            num_warps=4,
            **pdl_kw,
        )
