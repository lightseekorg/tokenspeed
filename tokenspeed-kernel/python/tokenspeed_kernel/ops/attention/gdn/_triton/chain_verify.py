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

"""Read-only GDN chain verify in the chunked form on 16-bit tensor cores (see the GDN README)."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from tokenspeed_kernel._triton import TensorDescriptor, tl, triton
from tokenspeed_kernel.ops.attention.gdn import (
    GDN_CHAIN_VERIFY_MAX_TOKENS,
    GdnRetainedReplay,
    gdn_chain_verify_supported,
)
from tokenspeed_kernel.ops.attention.gdn._triton.retained import (
    GDN_HISTORY_TILE,
    apply_gdn_history_projection,
    gdn_history_qk_products,
    gdn_history_tile,
    project_gdn_history,
)
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import ArchVersion, current_platform, pdl_enabled


@triton.jit
def _window_matmul(x, y, BS: tl.constexpr):
    """``x @ y`` of fp32 tiles: a dot from 8 rows, in-order outer products below."""
    if BS >= 8:
        out = tl.dot(x, y, input_precision="ieee")
    else:
        cols = tl.arange(0, BS)
        out = tl.zeros([x.shape[0], y.shape[1]], dtype=tl.float32)
        for j in tl.static_range(BS):
            x_j = tl.sum(tl.where(cols[None, :] == j, x, 0.0), 1)
            y_j = tl.sum(tl.where(cols[:, None] == j, y, 0.0), 0)
            out += x_j[:, None] * y_j[None, :]
    return out


@triton.jit
def _split_mma_scale(scale):
    # For a normal FP32 scale, multiplication by its signed power of two
    # preserves the BF16 significand. Leave the remaining magnitude in FP32.
    bits = scale.to(tl.int32, bitcast=True)
    exponent = bits & 0x7F800000
    normal = (exponent != 0) & (exponent != 0x7F800000)
    power = (bits & -0x00800000).to(tl.float32, bitcast=True)
    gain = ((bits & 0x007FFFFF) | 0x3F800000).to(tl.float32, bitcast=True)
    return tl.where(normal, power, scale), tl.where(normal, gain, 1.0)


@triton.jit
def _apply_history_rank4(
    projections,
    prior_products,
    record_base,
    length,
    o_v,
    value_head,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
):
    WIDTH: tl.constexpr = H * K + HV * (V + 1)
    suffix = tl.full((), 0.0, tl.float32)
    corrections = tl.full(projections.shape, 0.0, tl.float32)
    for reverse in tl.static_range(4):
        rank = 3 - reverse
        row = record_base + rank * WIDTH
        gate = tl.load(row + H * K + HV * V + value_head, rank < length, 0.0)
        update = tl.load(
            row + H * K + value_head * V + o_v, (rank < length) & (o_v < V), 0.0
        )
        # Each correction is decayed only by the records after it.
        idx = tl.full((1, prior_products.shape[1]), rank, tl.int32)
        product = tl.sum(tl.gather(prior_products, idx, axis=0), 0)
        corrections = tl.fma(
            (update * tl.exp(suffix))[:, None], product[None, :], corrections
        )
        suffix += gate
    base_decay = tl.exp(suffix)
    return tl.where(base_decay > 0, projections * base_decay, 0.0) + corrections


@triton.jit
def _split_value_columns4(x):
    rows: tl.constexpr = x.shape[0]
    even, odd = tl.split(tl.reshape(x, (rows, 2, 2)))
    x0, x2 = tl.split(even)
    x1, x3 = tl.split(odd)
    return x0, x1, x2, x3


@triton.jit
def _matrix_entry(x, index: tl.constexpr):
    indices = tl.full((1,), index, tl.int32)
    return tl.sum(tl.gather(tl.reshape(x, (x.numel,)), indices, axis=0), 0)


@triton.jit
def _solve_window4(values, hk, hq, kk, qk, log_gate, beta):
    # Work in projection space using the four columns of a causal chain.
    # Products of nonnegative decays avoid cancellation between prefix sums.
    decay = tl.exp(log_gate)
    d0 = _matrix_entry(decay, 0)
    d1 = _matrix_entry(decay, 1)
    d2 = _matrix_entry(decay, 2)
    d3 = _matrix_entry(decay, 3)
    p1 = d0 * d1
    p2 = p1 * d2
    p3 = p2 * d3
    d12 = d1 * d2
    d23 = d2 * d3
    d123 = d12 * d3
    v0, v1, v2, v3 = _split_value_columns4(values)
    k0, k1, k2, k3 = _split_value_columns4(hk)
    q0, q1, q2, q3 = _split_value_columns4(hq)
    u0 = (v0 - tl.where(d0 > 0, d0 * k0, 0.0)) * _matrix_entry(beta, 0)
    u1 = (
        v1 - tl.where(p1 > 0, p1 * k1, 0.0) - u0 * (d1 * _matrix_entry(kk, 4))
    ) * _matrix_entry(beta, 1)
    u2 = (
        v2
        - tl.where(p2 > 0, p2 * k2, 0.0)
        - u0 * (d12 * _matrix_entry(kk, 8))
        - u1 * (d2 * _matrix_entry(kk, 9))
    ) * _matrix_entry(beta, 2)
    u3 = (
        v3
        - tl.where(p3 > 0, p3 * k3, 0.0)
        - u0 * (d123 * _matrix_entry(kk, 12))
        - u1 * (d23 * _matrix_entry(kk, 13))
        - u2 * (d3 * _matrix_entry(kk, 14))
    ) * _matrix_entry(beta, 3)
    o0 = tl.where(d0 > 0, d0 * q0, 0.0) + u0 * _matrix_entry(qk, 0)
    o1 = (
        tl.where(p1 > 0, p1 * q1, 0.0)
        + u0 * (d1 * _matrix_entry(qk, 4))
        + u1 * _matrix_entry(qk, 5)
    )
    o2 = (
        tl.where(p2 > 0, p2 * q2, 0.0)
        + u0 * (d12 * _matrix_entry(qk, 8))
        + u1 * (d2 * _matrix_entry(qk, 9))
        + u2 * _matrix_entry(qk, 10)
    )
    o3 = (
        tl.where(p3 > 0, p3 * q3, 0.0)
        + u0 * (d123 * _matrix_entry(qk, 12))
        + u1 * (d23 * _matrix_entry(qk, 13))
        + u2 * (d3 * _matrix_entry(qk, 14))
        + u3 * _matrix_entry(qk, 15)
    )
    return (
        tl.reshape(tl.join(tl.join(u0, u2), tl.join(u1, u3)), values.shape),
        tl.reshape(tl.join(tl.join(o0, o2), tl.join(o1, o3)), values.shape),
    )


# Gates are projection views: unspecialized, so dense warm gates compile what any layout runs.
@triton.jit(
    do_not_specialize=[
        "T",
        "stride_a_t",
        "stride_b_t",
        "record_slot_stride",
        "record_slot_count",
    ],
    do_not_specialize_on_alignment=["a", "b"],
)
def gdn_chain_verify_kernel(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    o,
    h0,
    h0_indices,
    records,
    record_slots,
    previous_rows,
    previous_lengths,
    record_slot_stride,
    record_slot_count,
    scale,
    T,
    stride_q_t,
    stride_k_t,
    stride_v_t,
    stride_a_t,
    stride_b_t,
    stride_h0,
    h0_desc,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BS: tl.constexpr,
    LOG2_BS: tl.constexpr,
    BK: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
    HAS_RETAINED: tl.constexpr,
    USE_TMA_STATE: tl.constexpr,
    MULTI_TILE_HISTORY: tl.constexpr,
):
    """Chain verify of ``T <= BS`` request-major rows per request from the K-last pool ``h0``."""
    i_v = tl.program_id(0)
    i_n = tl.program_id(1).to(tl.int64)
    i_hv = tl.program_id(2)
    i_h = i_hv // (HV // H)
    nodes = tl.arange(0, BS)
    valid = nodes < T
    # Rows past T alias row 0 of the request (in bounds); zero norms null them.
    rows = i_n * T + tl.where(valid, nodes, 0)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_v = o_v < V

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        # Release successor setup; its wait still guards all dependent reads.
        tl.extra.cuda.gdc_launch_dependents()

    # Transposed output tile [BV, BS]: the value tile is the MMA's wide side.
    p_o = o + (rows[None, :] * HV + i_hv) * V + o_v[:, None]
    out_mask = mask_v[:, None] & valid[None, :]
    idx = tl.load(h0_indices + i_n).to(tl.int64)
    if idx < 0:
        tl.store(p_o, tl.zeros([BV, BS], dtype=p_o.dtype.element_ty), mask=out_mask)
        return

    if HAS_RETAINED:
        slot = tl.load(record_slots + i_n).to(tl.int64)
        live_slot = (slot > 0) & (slot < record_slot_count - 1)
        previous = tl.load(previous_rows + i_n).to(tl.int64)
        length = tl.load(previous_lengths + previous, live_slot & (previous >= 0), 0)
        record_base = records + slot * record_slot_stride
        RECORD_WIDTH: tl.constexpr = H * K + HV * (V + 1)
        candidates = record_base + (length.to(tl.int64) + nodes) * RECORD_WIDTH

    b_A = tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    b_dt_bias = tl.load(dt_bias + i_hv).to(tl.float32)
    b_a = tl.load(a + rows * stride_a_t + i_hv, mask=valid, other=0).to(tl.float32)
    b_b = tl.load(b + rows * stride_b_t + i_hv, mask=valid, other=0).to(tl.float32)
    b_vT = tl.load(
        v + rows[None, :] * stride_v_t + i_hv * V + o_v[:, None],
        mask=out_mask,
        other=0,
    ).to(tl.float32)

    p_q = q + rows[:, None] * stride_q_t + i_h * K
    p_k = k + rows[:, None] * stride_k_t + i_h * K
    r_q = tl.where(valid, scale, 0.0)
    r_k = tl.where(valid, 1.0, 0.0)
    if USE_QK_L2NORM_IN_KERNEL:
        sq_q = tl.zeros([BS], dtype=tl.float32)
        sq_k = tl.zeros([BS], dtype=tl.float32)
        for kc in tl.static_range(0, K, BK):
            o_k = kc + tl.arange(0, BK)
            x_q = tl.load(p_q + o_k[None, :]).to(tl.float32)
            x_k = tl.load(p_k + o_k[None, :]).to(tl.float32)
            sq_q += tl.sum(x_q * x_q, 1)
            sq_k += tl.sum(x_k * x_k, 1)
        r_q = r_q / tl.sqrt(sq_q + 1e-6)
        r_k = r_k / tl.sqrt(sq_k + 1e-6)

    SCALE_MMA: tl.constexpr = (
        HAS_RETAINED
        and not MULTI_TILE_HISTORY
        and BS == 4
        and USE_QK_L2NORM_IN_KERNEL
        and h0.dtype.element_ty == tl.bfloat16
        and q.dtype.element_ty == tl.bfloat16
        and k.dtype.element_ty == tl.bfloat16
    )
    if SCALE_MMA:
        sq_scale, q_gain = _split_mma_scale(r_q)
        sk_scale, k_gain = _split_mma_scale(r_k)
        gram = tl.zeros((2 * BS, BS), tl.float32)
        dense_products = tl.zeros((BV, 2 * BS), tl.float32)
    else:
        kk = tl.zeros((BS, BS), tl.float32)
        qk = tl.zeros((BS, BS), tl.float32)
        hkT = tl.zeros((BV, BS), tl.float32)
        hqT = tl.zeros((BV, BS), tl.float32)
    if HAS_RETAINED:
        # The first history tile can use the Q/K blocks already loaded for WY.
        history_qk = tl.zeros((GDN_HISTORY_TILE, 2 * BS), tl.float32)
        history_ranks = tl.arange(0, GDN_HISTORY_TILE)
        history_row = record_base + history_ranks.to(tl.int64) * RECORD_WIDTH
        history_mask = history_ranks < length
        if SCALE_MMA:
            ranks4 = tl.arange(0, 4)
            history_row4 = record_base + ranks4.to(tl.int64) * RECORD_WIDTH
            history_mask4 = ranks4 < length
            history_qk4 = tl.zeros((4, 2 * BS), tl.float32)
    p_h0 = h0 + idx * stride_h0 + i_hv * V * K + o_v[:, None] * K
    for kc in tl.range(0, K, BK):
        o_k = kc + tl.arange(0, BK)
        # Rows load unmasked (rows past T alias row 0, nulled by their norms).
        raw_q = tl.load(p_q + o_k[None, :]).to(tl.float32)
        raw_k = tl.load(p_k + o_k[None, :]).to(tl.float32)
        c_kf = raw_k * r_k[:, None]
        if HAS_RETAINED:
            store_key = live_slot & (i_v == 0) & (i_hv % (HV // H) == 0)
            tl.store(
                candidates[:, None] + i_h * K + o_k[None, :],
                c_kf,
                mask=valid[:, None] & store_key,
            )
        # The K-last pool row loads as [BV, BK] with K contiguous, as stored.
        if USE_TMA_STATE:
            h_tile = h0_desc.load([idx.to(tl.int32), i_hv * V + i_v * BV, kc])
            c_h = tl.reshape(h_tile, (BV, BK))
        else:
            c_h = tl.load(p_h0 + o_k[None, :], mask=mask_v[:, None], other=0)
        if SCALE_MMA:
            q_rows = (raw_q * sq_scale[:, None]).to(tl.bfloat16)
            k_rows = (raw_k * sk_scale[:, None]).to(tl.bfloat16)
            qk_rows = tl.reshape(
                tl.permute(tl.join(q_rows, k_rows), (0, 2, 1)), (2 * BS, BK)
            )
            qk_columns = tl.trans(qk_rows)
            gram += tl.dot(qk_rows, tl.trans(k_rows))
            dense_products += tl.dot(c_h, qk_columns)
            if length > 0:
                if length <= 4:
                    past4 = tl.load(
                        history_row4[:, None] + i_h * K + o_k[None, :],
                        history_mask4[:, None],
                        0,
                    )
                    high4 = past4.to(tl.bfloat16)
                    low4 = (past4 - high4.to(tl.float32)).to(tl.bfloat16)
                    history_qk4 = tl.dot(high4, qk_columns, history_qk4)
                    history_qk4 = tl.dot(low4, qk_columns, history_qk4)
                else:
                    past = tl.load(
                        history_row[:, None] + i_h * K + o_k[None, :],
                        history_mask[:, None],
                        0,
                    )
                    high = past.to(tl.bfloat16)
                    low = (past - high.to(tl.float32)).to(tl.bfloat16)
                    history_qk = tl.dot(high, qk_columns, history_qk)
                    history_qk = tl.dot(low, qk_columns, history_qk)
        else:
            c_qf = raw_q * r_q[:, None]
            c_q = c_qf.to(h0.dtype.element_ty)
            c_k = c_kf.to(h0.dtype.element_ty)
            # What rounding the normalized key lost, as a second key operand.
            c_kr = (c_kf - c_k.to(tl.float32)).to(h0.dtype.element_ty)
            c_kT = tl.trans(c_k)
            c_krT = tl.trans(c_kr)
            kk += tl.dot(c_k, c_kT)
            kk += tl.dot(c_k, c_krT)
            kk += tl.dot(c_kr, c_kT)
            qk += tl.dot(c_q, c_kT)
            qk += tl.dot(c_q, c_krT)
            hkT += tl.dot(c_h, c_kT)
            hkT += tl.dot(c_h, c_krT)
            hqT += tl.dot(c_h, tl.trans(c_q))
            if HAS_RETAINED:
                if length > 0:
                    history_qk = gdn_history_qk_products(
                        history_qk,
                        tl.where(valid[:, None], c_qf, 0.0),
                        tl.where(valid[:, None], c_kf, 0.0),
                        history_row,
                        history_mask,
                        o_k,
                        i_h,
                        K,
                        "bf16",
                    )

    if SCALE_MMA:
        # A product involving a current row takes that row's remaining gain.
        # Gram products have a current row on both sides.
        qk, kk = tl.split(tl.permute(tl.reshape(gram, (BS, 2, BS)), (0, 2, 1)))
        qk *= q_gain[:, None] * k_gain[None, :]
        kk *= k_gain[:, None] * k_gain[None, :]
        hqT, hkT = tl.split(tl.reshape(dense_products, (BV, BS, 2)))
        hqT *= q_gain[None, :]
        hkT *= k_gain[None, :]
        projection_gains = tl.reshape(tl.join(q_gain, k_gain), (1, 2 * BS))
        history_qk *= projection_gains
        history_qk4 *= projection_gains

    if HAS_RETAINED:
        if length > 0:
            checkpoint_projection = tl.reshape(tl.join(hqT, hkT), (BV, 2 * BS))
            if SCALE_MMA and length <= 4:
                projections = _apply_history_rank4(
                    checkpoint_projection,
                    history_qk4,
                    record_base,
                    length,
                    o_v,
                    i_hv,
                    H,
                    HV,
                    K,
                    V,
                )
            else:
                _, _, history_weights, history_decay = gdn_history_tile(
                    record_base, length, tl.full((), 0, tl.int64), i_hv, H, HV, K, V
                )
                projections = apply_gdn_history_projection(
                    checkpoint_projection,
                    history_qk,
                    history_row,
                    history_mask,
                    history_weights,
                    history_decay,
                    o_v,
                    i_hv,
                    H,
                    K,
                    V,
                    "bf16",
                )
            hqT, hkT = tl.split(tl.reshape(projections, (BV, BS, 2)))
        if MULTI_TILE_HISTORY and length > GDN_HISTORY_TILE:
            hqT, hkT = project_gdn_history(
                hqT,
                hkT,
                record_base,
                length,
                p_q,
                p_k,
                r_q,
                r_k,
                valid,
                o_v,
                i_h,
                i_hv,
                H,
                HV,
                K,
                V,
                BK,
                1,
                1,
                "bf16",
                1,
            )

    x = b_a + b_dt_bias
    softplus_x = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    # A finite floor keeps an infinite gate's zero decay out of 0 * inf below.
    b_g = tl.where(valid, tl.maximum(-b_A * softplus_x, -1e30), 0.0)
    b_beta = tl.where(valid, 1.0 / (1.0 + tl.exp(-b_b)), 0.0)

    if SCALE_MMA:
        uT, b_oT = _solve_window4(b_vT, hkT, hqT, kk, qk, b_g, b_beta)
    else:
        anc = nodes[None, :] <= nodes[:, None]
        path_gates = tl.where(anc, b_g[None, :], 0.0)
        gate = tl.sum(path_gates, 1)
        # Each segment sums its own gates; a difference of prefix sums would cancel an extreme gate.
        segment = _window_matmul(path_gates, tl.trans(tl.where(anc, 0.0, 1.0)), BS)
        decay = tl.where(anc, tl.exp(segment), 0.0)
        m = tl.where(
            anc & (nodes[:, None] != nodes[None, :]), b_beta[:, None] * decay * kk, 0.0
        )
        # (I + m)^-1 by doubling blocks: [[A, 0], [C, B]]^-1 = [[A^-1, 0], [-B^-1 C A^-1, B^-1]].
        block = nodes[:, None] ^ nodes[None, :]
        inv = (block == 0).to(tl.float32) - tl.where(block == 1, m, 0.0)
        for level in tl.static_range(1, LOG2_BS):
            c = tl.where((block >> level) == 1, m, 0.0)
            inv -= _window_matmul(inv, _window_matmul(c, inv, BS), BS)

        decay_h0 = tl.exp(gate)[None, :]
        # A vanished decay drops the h0 terms even where an extreme state overflowed them.
        hkT = tl.where(decay_h0 > 0, decay_h0 * hkT, 0.0)
        hqT = tl.where(decay_h0 > 0, decay_h0 * hqT, 0.0)
        uT = _window_matmul(b_beta[None, :] * (b_vT - hkT), tl.trans(inv), BS)
        b_oT = hqT + _window_matmul(uT, tl.trans(decay * qk), BS)
    if HAS_RETAINED:
        tl.store(
            candidates[None, :] + H * K + i_hv * V + o_v[:, None],
            uT,
            mask=out_mask & live_slot,
        )
        tl.store(
            candidates + H * K + HV * V + i_hv,
            b_g,
            mask=valid & live_slot & (i_v == 0),
        )
    tl.store(p_o, b_oT.to(p_o.dtype.element_ty), mask=out_mask)


# Row bucket -> (min_request_heads, block_v, key_splits, warps, stages), measured on Blackwell.
_CHAIN_VERIFY_LAUNCH_TIERS = {
    4: ((0, 32, 1, 4, 2), (48, 64, 2, 2, 3), (384, 128, 2, 2, 2)),
    8: ((0, 32, 1, 2, 2), (144, 128, 2, 2, 3), (384, 128, 4, 1, 3)),
    16: ((0, 32, 2, 2, 3), (48, 64, 2, 2, 3), (192, 128, 4, 2, 3)),
}


def _row_bucket(width: int) -> int:
    """Rows per tile: a power of two of at least 4 (narrower tiles were not measured)."""
    return max(4, triton.next_power_of_2(width))


def gdn_chain_verify_launch(num_requests: int, num_v_heads: int, width: int) -> dict:
    """The launch tier that ``num_requests * num_v_heads`` reach for ``width`` rows."""
    request_heads = num_requests * num_v_heads
    tiers = _CHAIN_VERIFY_LAUNCH_TIERS[_row_bucket(width)]
    for min_heads, block_v, nk, num_warps, num_stages in reversed(tiers):
        if request_heads >= min_heads:
            return {
                "block_v": block_v,
                "nk": nk,
                "num_warps": num_warps,
                "num_stages": num_stages,
            }
    _, block_v, nk, num_warps, num_stages = tiers[0]
    return {
        "block_v": block_v,
        "nk": nk,
        "num_warps": num_warps,
        "num_stages": num_stages,
    }


def gdn_chain_verify_warm_batch_sizes(
    batch_sizes: Iterable[int], num_v_heads: int, width: int
) -> list[int]:
    """The first of ``batch_sizes`` at each launch tier of a ``width``-row chain verify."""
    first = {}
    for batch in batch_sizes:
        cfg = gdn_chain_verify_launch(batch, num_v_heads, width)
        first.setdefault(tuple(sorted(cfg.items())), batch)
    return list(first.values())


def launch_gdn_chain_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    scale: float | None,
    use_qk_l2norm: bool,
    retained: GdnRetainedReplay | None,
) -> torch.Tensor:
    """Launch the chain verify; see ``gdn_chain_verify`` for the contract."""
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    if not gdn_chain_verify_supported(K, V, initial_state.dtype):
        raise ValueError(
            "the chunked chain verify reads a 16-bit state of equal key and value "
            f"head dims, a power of two from 64; got {initial_state.dtype}, {K}, {V}"
        )
    if initial_state.shape[1:] != (HV, V, K) or initial_state.stride()[1:] != (
        V * K,
        K,
        1,
    ):
        raise ValueError(
            f"initial_state must be a K-last [pages, {HV}, {V}, {K}] pool with "
            f"dense pages, got {tuple(initial_state.shape)} strides "
            f"{initial_state.stride()}"
        )
    if (
        q.stride(-1) != 1
        or k.stride(-1) != 1
        or v.stride(-1) != 1
        or q.stride(2) != K
        or k.stride(2) != K
        or v.stride(2) != V
        or a.stride(-1) != 1
        or b.stride(-1) != 1
    ):
        raise ValueError("q, k, v need dense heads and a, b a unit head stride")
    if B > 1 and any(t.stride(0) != T * t.stride(1) for t in (q, k, v, a, b)):
        raise ValueError("q, k, v, a and b need request-major rows (T rows apart)")
    if not 1 <= T <= GDN_CHAIN_VERIFY_MAX_TOKENS:
        raise ValueError(
            "the chunked chain verify holds 1 to "
            f"{GDN_CHAIN_VERIFY_MAX_TOKENS} rows, got {T}"
        )
    if (
        HV % H
        or k.shape != q.shape
        or v.shape[:2] != (B, T)
        or a.shape != (B, T, HV)
        or b.shape != (B, T, HV)
        or A_log.shape != (HV,)
        or dt_bias.shape != (HV,)
        or not A_log.is_contiguous()
        or not dt_bias.is_contiguous()
        or initial_state_indices.shape != (B,)
        or not initial_state_indices.is_contiguous()
        or initial_state_indices.is_floating_point()
    ):
        raise ValueError(
            "need HV % H == 0, k shaped like q, [B, T] rows of v, [B, T, HV] "
            "gates, contiguous [HV] A_log and dt_bias and a contiguous integer "
            f"[B] page index; got q {tuple(q.shape)}, k {tuple(k.shape)}, "
            f"v {tuple(v.shape)}, a {tuple(a.shape)}, b {tuple(b.shape)}, "
            f"A_log {tuple(A_log.shape)}, dt_bias {tuple(dt_bias.shape)}, "
            f"indices {tuple(initial_state_indices.shape)} "
            f"{initial_state_indices.dtype}"
        )
    if scale is None:
        scale = K**-0.5
    cfg = gdn_chain_verify_launch(B, HV, T)
    nk = cfg["nk"]
    BV = min(cfg["block_v"], V)
    BS = _row_bucket(T)
    o = q.new_empty(B, T, HV, V)
    if B == 0:
        return o
    platform = current_platform()
    use_tma_state = (
        retained is not None
        and BS == 4
        and retained.records.shape[1] <= GDN_HISTORY_TILE.value
        and initial_state.dtype == q.dtype == k.dtype == torch.bfloat16
        and platform.is_nvidia
        and platform.arch_version >= ArchVersion(10, 0)
        and initial_state.data_ptr() % 16 == 0
        and initial_state.stride(0) >= HV * V * K
        and initial_state.stride(0) * initial_state.element_size() % 16 == 0
        and initial_state.shape[0] < 2**31
        and HV * V < 2**31
    )

    fuse_first_history_tile = cfg["block_v"] == 128
    # A full V128 panel lets one warp reuse Q/K and Gram for both halves.
    # V64 tiles cover widths with a remaining half panel.
    one_warp = fuse_first_history_tile and K == 128 and V % 64 == 0
    block_v = min(64 if one_warp and V % 128 != 0 else 128, V)
    if (
        use_tma_state
        and use_qk_l2norm
        and K in (64, 128, 256)
        and block_v in (32, 64, 128)
        and V % block_v == 0
    ):
        from tokenspeed_kernel._triton import gl, gluon
        from tokenspeed_kernel.ops.attention.gdn._triton.chain_verify_gluon import (
            gdn_chain_verify_kernel_warp_tma,
        )

        grid = (triton.cdiv(V, block_v), B, HV)
        # The SM103 V128 and rolling V64 kernels fit six and eleven CTAs
        # per SM. Use the rolling tile when it can remove the extra wave.
        rolling_supported = (
            one_warp
            and block_v == 128
            and K == 128
            and platform.arch_version == ArchVersion(10, 3)
        )
        tile_count = grid[0] * grid[1] * grid[2]
        full_capacity = 6 * platform.sm_count
        rolling_capacity = 11 * platform.sm_count
        use_rolling = (
            rolling_supported and full_capacity < tile_count <= rolling_capacity
        )
        enable_pdl = pdl_enabled()
        warps = 1 if one_warp else 2
        aligned_retained = (
            one_warp
            and (H * K + HV * (V + 1)) % 4 == 0
            and retained.records.stride(0) % 4 == 0
            and retained.records.data_ptr() % 16 == 0
        )
        launch = dict(
            H=H,
            HV=HV,
            K=K,
            V=V,
            BV=block_v,
            WARPS=warps,
            FUSE_FIRST_HISTORY_TILE=fuse_first_history_tile,
            ALIGNED_RETAINED=aligned_retained,
            ENABLE_PDL=enable_pdl,
            num_warps=warps,
            **({"launch_pdl": True} if enable_pdl else {}),
        )

        def launch_panel(
            panel_v: int, *, checkpoint_columns: int, warmup: bool
        ) -> None:
            rolling_panel = panel_v != block_v
            swizzle = 64 if checkpoint_columns == 32 or rolling_panel else 128
            state_desc = gluon.nvidia.hopper.TensorDescriptor.from_tensor(
                initial_state,
                [1, 1, panel_v, checkpoint_columns],
                gl.NVMMASharedLayout(swizzle, 16, rank=4),
            )
            upper_desc = None
            if checkpoint_columns != K:
                upper_desc = gluon.nvidia.hopper.TensorDescriptor.from_tensor(
                    initial_state,
                    [1, 1, panel_v, 64],
                    gl.NVMMASharedLayout(128, 16, rank=4),
                )
            elif rolling_panel:
                # Keep the measured rolling specialization's argument layout.
                upper_desc = state_desc
            args = (
                q,
                k,
                v,
                a,
                b,
                A_log,
                dt_bias,
                o,
                state_desc,
                initial_state_indices,
                retained.records,
                retained.slots,
                retained.previous_rows,
                retained.previous_lengths,
                retained.records.stride(0),
                retained.records.shape[0],
                scale,
                T,
                q.stride(1),
                k.stride(1),
                v.stride(1),
                a.stride(1),
                b.stride(1),
                upper_desc,
            )
            aligned_first_value = (
                rolling_panel
                and v.dtype == torch.bfloat16
                and v.stride(1) % 8 == 0
                and v.data_ptr() % 16 == 0
            )
            # With epsilon, the finite rsqrt lies between 2**-64 and
            # 2**10. The bounded scale then keeps its split power in BF16.
            options = {
                "ALIGNED_FIRST_VALUE": aligned_first_value,
                "PACKED_QK_SCALE": rolling_panel and 2.0**-32 <= abs(scale) <= 2.0**32,
            }
            if rolling_panel:
                options["maxnreg"] = 168
            if warmup:
                gdn_chain_verify_kernel_warp_tma.warmup(
                    *args, grid=grid, **launch, **options
                )
            else:
                gdn_chain_verify_kernel_warp_tma[grid](*args, **launch, **options)

        if is_warming_up():
            launch_panel(block_v, checkpoint_columns=K, warmup=True)
            if rolling_supported:
                launch_panel(64, checkpoint_columns=K, warmup=True)
                launch_panel(block_v, checkpoint_columns=32, warmup=True)
        one_wave = rolling_supported and tile_count <= full_capacity
        launch_panel(
            64 if use_rolling else block_v,
            checkpoint_columns=32 if one_wave else K,
            warmup=False,
        )
        return o

    def state_descriptor(block_v: int, block_k: int):
        if not use_tma_state:
            return None
        # The page stride can include arena padding. Keep page and value-head
        # coordinates independent so large byte offsets stay in the descriptor.
        return TensorDescriptor(
            initial_state,
            [initial_state.shape[0], HV * V, K],
            [initial_state.stride(0), K, 1],
            [1, block_v, block_k],
        )

    enable_pdl = pdl_enabled()
    args = (
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        o,
        initial_state,
        initial_state_indices,
        None if retained is None else retained.records,
        None if retained is None else retained.slots,
        None if retained is None else retained.previous_rows,
        None if retained is None else retained.previous_lengths,
        0 if retained is None else retained.records.stride(0),
        0 if retained is None else retained.records.shape[0],
        scale,
        T,
        q.stride(1),
        k.stride(1),
        v.stride(1),
        a.stride(1),
        b.stride(1),
        initial_state.stride(0),
    )
    common = dict(
        H=H,
        HV=HV,
        K=K,
        V=V,
        BS=BS,
        LOG2_BS=BS.bit_length() - 1,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm,
        ENABLE_PDL=enable_pdl,
        HAS_RETAINED=retained is not None,
        USE_TMA_STATE=use_tma_state,
        MULTI_TILE_HISTORY=retained is not None
        and retained.records.shape[1] > GDN_HISTORY_TILE.value,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    if is_warming_up():
        # Compile every reachable tier using the actual operand types, pointer
        # alignment and strides. Warmup does not launch or touch caller buffers.
        batches = {
            max(1, triton.cdiv(min_heads, HV))
            for min_heads, *_ in _CHAIN_VERIFY_LAUNCH_TIERS[BS]
        }
        for batch in gdn_chain_verify_warm_batch_sizes(sorted(batches), HV, T):
            warm_cfg = gdn_chain_verify_launch(batch, HV, T)
            warm_bv = min(warm_cfg["block_v"], V)
            gdn_chain_verify_kernel.warmup(
                *args,
                state_descriptor(warm_bv, K // warm_cfg["nk"]),
                **common,
                BV=warm_bv,
                BK=K // warm_cfg["nk"],
                num_warps=warm_cfg["num_warps"],
                num_stages=warm_cfg["num_stages"],
                grid=(triton.cdiv(V, warm_bv), B, HV),
            )
    gdn_chain_verify_kernel[(triton.cdiv(V, BV), B, HV)](
        *args,
        state_descriptor(BV, K // nk),
        **common,
        BV=BV,
        BK=K // nk,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return o
