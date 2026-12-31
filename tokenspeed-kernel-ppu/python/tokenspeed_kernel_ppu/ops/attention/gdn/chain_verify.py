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

"""Verify GDN windows on PPU from a read-only K-last checkpoint."""

import torch
from tokenspeed_kernel_ppu._triton import tl, triton


@triton.jit(do_not_specialize=["T"])
def gdn_chain_gram_kernel(
    q,
    k,
    meta,
    T,
    sq,
    sk,
    scale,
    H: tl.constexpr,
    K: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    nodes = tl.arange(0, BS)
    valid = nodes < T
    rows = row * T + tl.where(valid, nodes, 0)
    p_q = q + rows[:, None] * sq + h * K
    p_k = k + rows[:, None] * sk + h * K
    r_q = tl.where(valid, scale, 0.0)
    r_k = tl.where(valid, 1.0, 0.0)
    if NORMALIZE:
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

    kk = tl.zeros([BS, BS], dtype=tl.float32)
    qk = tl.zeros([BS, BS], dtype=tl.float32)
    for kc in tl.range(0, K, BK):
        o_k = kc + tl.arange(0, BK)
        c_q = (tl.load(p_q + o_k[None, :]).to(tl.float32) * r_q[:, None]).to(
            q.dtype.element_ty
        )
        raw_k = tl.load(p_k + o_k[None, :])
        c_kf = raw_k.to(tl.float32) * r_k[:, None]
        c_k = c_kf.to(q.dtype.element_ty)
        # What rounding the normalized key lost, as a second key operand.
        c_kr = (c_kf - c_k.to(tl.float32)).to(q.dtype.element_ty)
        c_kT = tl.trans(c_k)
        c_krT = tl.trans(c_kr)
        kk += tl.dot(c_k, c_kT)
        kk += tl.dot(c_k, c_krT)
        kk += tl.dot(c_kr, c_kT)
        qk += tl.dot(c_q, c_kT)
        qk += tl.dot(c_q, c_krT)
    base = meta + (row * H + h) * (BS * BS * 2 + BS * 2)
    matrix = nodes[:, None] * BS + nodes[None, :]
    tl.store(base + matrix, kk)
    tl.store(base + BS * BS + matrix, qk)
    tl.store(base + 2 * BS * BS + nodes, r_q)
    tl.store(base + 2 * BS * BS + BS + nodes, r_k)


@triton.jit
def _window_matmul(x, y, BS: tl.constexpr):
    """FP32 tile products: a dot where supported, in-order outer products below."""
    # PPU FP32 dot requires a reduction dimension of at least 16.
    if BS >= 16:
        out = tl.dot(x, y, input_precision="ieee")
    else:
        cols = tl.arange(0, BS)
        out = tl.zeros([x.shape[0], y.shape[1]], dtype=tl.float32)
        for j in tl.static_range(BS):
            x_j = tl.sum(tl.where(cols[None, :] == j, x, 0.0), 1)
            y_j = tl.sum(tl.where(cols[:, None] == j, y, 0.0), 0)
            out += x_j[:, None] * y_j[None, :]
    return out


# Gates are projection views: unspecialized, so dense warm gates compile what any layout runs.
@triton.jit(
    do_not_specialize=["T", "stride_a_t", "stride_b_t"],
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
    scale,
    T,
    stride_q_t,
    stride_k_t,
    stride_v_t,
    stride_a_t,
    stride_b_t,
    stride_h0,
    meta,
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
    if meta is not None:
        base = meta + (i_n * H + i_h) * (BS * BS * 2 + BS * 2)
        r_q = tl.load(base + 2 * BS * BS + nodes)
        r_k = tl.load(base + 2 * BS * BS + BS + nodes)
    elif USE_QK_L2NORM_IN_KERNEL:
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

    if meta is None:
        kk = tl.zeros((BS, BS), tl.float32)
        qk = tl.zeros((BS, BS), tl.float32)
    else:
        matrix = nodes[:, None] * BS + nodes[None, :]
        kk = tl.load(base + matrix)
        qk = tl.load(base + BS * BS + matrix)
    hkT = tl.zeros((BV, BS), tl.float32)
    hqT = tl.zeros((BV, BS), tl.float32)
    p_h0 = h0 + idx * stride_h0 + i_hv * V * K + o_v[:, None] * K
    for kc in tl.range(0, K, BK):
        o_k = kc + tl.arange(0, BK)
        # Rows load unmasked (rows past T alias row 0, nulled by their norms).
        raw_q = tl.load(p_q + o_k[None, :]).to(tl.float32)
        raw_k = tl.load(p_k + o_k[None, :]).to(tl.float32)
        c_kf = raw_k * r_k[:, None]
        c_h = tl.load(p_h0 + o_k[None, :], mask=mask_v[:, None], other=0)
        c_qf = raw_q * r_q[:, None]
        c_q = c_qf.to(h0.dtype.element_ty)
        c_k = c_kf.to(h0.dtype.element_ty)
        # What rounding the normalized key lost, as a second key operand.
        c_kr = (c_kf - c_k.to(tl.float32)).to(h0.dtype.element_ty)
        c_kT = tl.trans(c_k)
        c_krT = tl.trans(c_kr)
        if meta is None:
            kk += tl.dot(c_k, c_kT)
            kk += tl.dot(c_k, c_krT)
            kk += tl.dot(c_kr, c_kT)
            qk += tl.dot(c_q, c_kT)
            qk += tl.dot(c_q, c_krT)
        hkT += tl.dot(c_h, c_kT)
        hkT += tl.dot(c_h, c_krT)
        hqT += tl.dot(c_h, tl.trans(c_q))

    x = b_a + b_dt_bias
    softplus_x = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    # A finite floor keeps an infinite gate's zero decay out of 0 * inf below.
    b_g = tl.where(valid, tl.maximum(-b_A * softplus_x, -1e30), 0.0)
    b_beta = tl.where(valid, 1.0 / (1.0 + tl.exp(-b_b)), 0.0)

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
    tl.store(p_o, b_oT.to(p_o.dtype.element_ty), mask=out_mask)


def launch_gdn_chain_verify(
    inputs,
    initial_state,
    initial_state_indices,
    *,
    scale,
    use_qk_l2norm,
    tiers,
    block_rows,
    enable_pdl,
    warming,
):
    """Launch the selected tier and precompile other reachable tiles during warmup."""
    q, k, v, a, b, A_log, dt_bias = inputs
    B, T, H, K = q.shape
    HV, V = v.shape[2:]
    o = q.new_empty(B, T, HV, V)
    if not B:
        return o
    BS = block_rows
    # Short 128-wide chains benefit from splitting V for better occupancy.
    max_v = 64 if V == 128 and BS == 4 else V
    can_share = q.dtype == initial_state.dtype

    def tile(batch):
        for minimum, block_v, splits, warps, stages in reversed(tiers):
            if batch * HV >= minimum:
                break
        bv = min(block_v, max_v)
        return bv, K // splits, warps, stages

    current = tile(B)
    # A single consumer computes its own Gram products in the verify kernel.
    meta = None
    if can_share and (warming or H < HV or current[0] < V):
        meta = torch.empty(
            (B, H, 2 * BS * (BS + 1)), dtype=torch.float32, device=q.device
        )
        gram_args = q, k, meta, T, q.stride(1), k.stride(1), scale, H, K, BS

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
        scale,
        T,
        q.stride(1),
        k.stride(1),
        v.stride(1),
        a.stride(1),
        b.stride(1),
        initial_state.stride(0),
    )

    def run(config, *, compile_only):
        bv, bk, warps, stages = config
        shared = can_share and (H < HV or bv < V)
        if shared:
            if compile_only:
                gdn_chain_gram_kernel.warmup(
                    *gram_args, bk, use_qk_l2norm, grid=(B, H), num_warps=warps
                )
            else:
                gdn_chain_gram_kernel[(B, H)](
                    *gram_args, bk, use_qk_l2norm, num_warps=warps
                )
        grid = (triton.cdiv(V, bv), B, HV)
        launch = (
            gdn_chain_verify_kernel.warmup
            if compile_only
            else gdn_chain_verify_kernel[grid]
        )
        launch(
            *args,
            meta if shared else None,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BS=BS,
            LOG2_BS=BS.bit_length() - 1,
            USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm,
            ENABLE_PDL=enable_pdl,
            BV=bv,
            BK=bk,
            num_warps=warps,
            num_stages=stages,
            **({"launch_pdl": True} if enable_pdl else {}),
            **({"grid": grid} if compile_only else {}),
        )

    if warming:
        batches = {max(1, triton.cdiv(minimum, HV)) for minimum, *_ in tiers}
        for config in dict.fromkeys(tile(batch) for batch in sorted(batches)):
            run(config, compile_only=True)
    run(current, compile_only=False)
    return o
