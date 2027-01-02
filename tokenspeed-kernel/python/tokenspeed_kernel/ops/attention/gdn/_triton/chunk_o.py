# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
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

# -*- coding: utf-8 -*-


import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.gdn._triton.index import (
    prepare_chunk_indices,
    prepare_scaled_cu_seqlens,
)
from tokenspeed_kernel.ops.attention.gdn._triton.op import exp
from tokenspeed_kernel.platform import current_platform, pdl_enabled


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def chunk_fwd_kernel_o(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        # Release successor setup; its wait still guards all dependent reads.
        tl.extra.cuda.gdc_launch_dependents()
    i_v = tl.program_id(0)
    i_t = tl.program_id(1).to(tl.int64)
    i_bh = tl.program_id(2)
    i_b = (i_bh // H).to(tl.int64)
    i_h = i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T_seq = eos - bos
    else:
        T_seq = T.to(tl.int64)
        NT = tl.cdiv(T_seq, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T_seq

    chunk_start = bos + i_t * BT
    T_rem = (T_seq - i_t * BT).to(tl.int32)

    # offset calculation in int64 before multiplying by model strides
    q += (chunk_start * Hg + i_h // (H // Hg)) * K
    k += (chunk_start * Hg + i_h // (H // Hg)) * K
    v += (chunk_start * H + i_h) * V
    o += (chunk_start * H + i_h) * V
    h += (i_tg * H + i_h) * (K * V)

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        p_q = tl.make_block_ptr(
            q, (T_rem, K), (Hg * K, 1), (0, i_k * BK), (BT, BK), (1, 0)
        )
        p_k = tl.make_block_ptr(
            k, (K, T_rem), (1, Hg * K), (i_k * BK, 0), (BK, BT), (0, 1)
        )
        p_h = tl.make_block_ptr(
            h, (K, V), (V, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0)
        )
        # [BT, BK]
        b_q = tl.load(p_q, boundary_check=(0, 1), padding_option="zero")
        # [BK, BT]
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        # [BK, BV]
        b_h = tl.load(p_h, boundary_check=(0, 1), padding_option="zero")

        # [BT, BK] @ [BK, BV] -> [BT, BV]
        b_o += tl.dot(b_q, b_h)
        # [BT, BK] @ [BK, BT] -> [BT, BT]
        b_A += tl.dot(b_q, b_k)

    o_i = tl.arange(0, BT)
    m_A = o_i[:, None] >= o_i[None, :]
    if USE_G:
        g += chunk_start * H + i_h
        p_g = tl.make_block_ptr(g, (T_rem,), (H,), (0,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero")
        b_o = b_o * exp(b_g)[:, None]
        b_g_diff = tl.where(
            m_A, tl.minimum(b_g[:, None] - b_g[None, :], 0.0), float("-inf")
        )
        b_A = b_A * exp(b_g_diff)

    b_A = tl.where(m_A, b_A, 0)

    p_v = tl.make_block_ptr(v, (T_rem, V), (H * V, 1), (0, i_v * BV), (BT, BV), (1, 0))
    p_o = tl.make_block_ptr(o, (T_rem, V), (H * V, 1), (0, i_v * BV), (BT, BV), (1, 0))
    b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero")

    # to fix mma -> mma layout conversion
    # already solved by triton v3.2 or higher
    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T_tok", "T_sub"])
def chunk_fwd_kernel_o_gdp(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T_tok,
    T_sub,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BT_Q: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """GDP chunk output kernel reading only real-token ``q`` rows and writing
    only real-token ``o`` rows for each 64-sub-step chunk.

    Each real token ``t`` reads out after its last Householder update at
    sub-step ``t * NUM_HOUSEHOLDER + (NUM_HOUSEHOLDER - 1)``.
    """
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    # Chunks on grid axis X: n sub-steps per token multiply the chunk count past
    # axis Y's 65,535-block limit on long sequences.
    i_t = tl.program_id(0).to(tl.int64)
    i_v = tl.program_id(1)
    i_bh = tl.program_id(2)
    i_b = (i_bh // H).to(tl.int64)
    i_h = i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t_local = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos_tok = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos_tok = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        seq_tok = eos_tok - bos_tok
        bos_sub = bos_tok * NUM_HOUSEHOLDER
        seq_sub = seq_tok * NUM_HOUSEHOLDER
    else:
        seq_tok = T_tok.to(tl.int64)
        seq_sub = T_sub.to(tl.int64)
        NT = tl.cdiv(seq_sub, BT)
        i_t_local = i_t
        i_tg = i_b * NT + i_t_local
        bos_tok = i_b * seq_tok
        bos_sub = i_b * seq_sub

    s_start = i_t_local * BT
    s_end = tl.minimum(s_start + BT, seq_sub)
    # Real token t reads out at sub-step t * n + (n - 1).
    # Readouts in [s_start, s_end) are exactly t in [s_start // n, s_end // n).
    t_first = s_start // NUM_HOUSEHOLDER
    t_end = s_end // NUM_HOUSEHOLDER
    num_q = (t_end - t_first).to(tl.int32)
    if num_q <= 0:
        return
    T_rem_sub = (s_end - s_start).to(tl.int32)

    q_base = q + ((bos_tok + t_first) * Hg + i_h // (H // Hg)) * K
    k_base = k + ((bos_sub + s_start) * Hg + i_h // (H // Hg)) * K
    v_base = v + ((bos_sub + s_start) * H + i_h) * V
    o_base = o + ((bos_tok + t_first) * H + i_h) * V
    h_base = h + (i_tg * H + i_h) * (K * V)

    b_o = tl.zeros([BT_Q, BV], dtype=tl.float32)
    b_A = tl.zeros([BT_Q, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        p_q = tl.make_block_ptr(
            q_base, (num_q, K), (Hg * K, 1), (0, i_k * BK), (BT_Q, BK), (1, 0)
        )
        p_k = tl.make_block_ptr(
            k_base, (K, T_rem_sub), (1, Hg * K), (i_k * BK, 0), (BK, BT), (0, 1)
        )
        p_h = tl.make_block_ptr(
            h_base, (K, V), (V, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0)
        )
        b_q = tl.load(p_q, boundary_check=(0, 1), padding_option="zero")
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_h = tl.load(p_h, boundary_check=(0, 1), padding_option="zero")
        b_o += tl.dot(b_q, b_h)
        b_A += tl.dot(b_q, b_k)

    o_q = tl.arange(0, BT_Q)
    o_s = tl.arange(0, BT)
    m_q = o_q < num_q
    r_q_first = ((t_first + 1) * NUM_HOUSEHOLDER - 1 - s_start).to(tl.int32)
    r_q = r_q_first + o_q * NUM_HOUSEHOLDER

    m_A = m_q[:, None] & (r_q[:, None] >= o_s[None, :]) & (o_s[None, :] < T_rem_sub)
    if USE_G:
        g_base = g + (bos_sub + s_start) * H + i_h
        p_g = tl.make_block_ptr(g_base, (T_rem_sub,), (H,), (0,), (BT,), (0,))
        b_g_k = tl.load(p_g, boundary_check=(0,), padding_option="zero")
        b_g_q = tl.load(g_base + r_q.to(tl.int64) * H, mask=m_q, other=0.0)
        b_o = b_o * exp(b_g_q)[:, None]
        b_g_diff = tl.where(
            m_A, tl.minimum(b_g_q[:, None] - b_g_k[None, :], 0.0), float("-inf")
        )
        b_A = b_A * exp(b_g_diff)

    b_A = tl.where(m_A, b_A, 0.0)

    p_v = tl.make_block_ptr(
        v_base, (T_rem_sub, V), (H * V, 1), (0, i_v * BV), (BT, BV), (1, 0)
    )
    p_o = tl.make_block_ptr(
        o_base, (num_q, V), (H * V, 1), (0, i_v * BV), (BT_Q, BV), (1, 0)
    )
    b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero")
    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))


def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,  # cumsum of log decay
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    *,
    num_householder: int = 1,
    cu_seqlens_sub: torch.LongTensor | None = None,
) -> torch.Tensor:
    enable_pdl = pdl_enabled()
    B, T_tok, Hg, K = q.shape
    T_sub = k.shape[1]
    H, V = v.shape[-2], v.shape[-1]
    if scale is None:
        scale = k.shape[-1] ** -0.5

    if num_householder > 1:
        BT = chunk_size
        BT_Q = max(16, triton.next_power_of_2(triton.cdiv(BT, num_householder)))
        sub_bounds = (
            cu_seqlens_sub
            if cu_seqlens_sub is not None
            else (
                None
                if cu_seqlens is None
                else prepare_scaled_cu_seqlens(cu_seqlens, num_householder)
            )
        )
        chunk_indices = (
            prepare_chunk_indices(sub_bounds, BT) if sub_bounds is not None else None
        )
        NT = triton.cdiv(T_sub, BT) if sub_bounds is None else len(chunk_indices)
        o = q.new_empty(B, T_tok, H, V)

        def grid(meta):
            return (NT, triton.cdiv(V, meta["BV"]), B * H)

        chunk_fwd_kernel_o_gdp[grid](
            q,
            k,
            v,
            h,
            g,
            o,
            cu_seqlens,
            chunk_indices,
            scale,
            T_tok=T_tok,
            T_sub=T_sub,
            H=H,
            Hg=Hg,
            K=K,
            V=V,
            BT=BT,
            BT_Q=BT_Q,
            NUM_HOUSEHOLDER=num_householder,
            BK=128,
            BV=128 if current_platform().is_cdna4 else 64,
            num_warps=4,
            num_stages=2,
            ENABLE_PDL=enable_pdl,
            **({"launch_pdl": True} if enable_pdl else {}),
            **(
                {"llvm_cl_opts": "slp-schedule-budget=100"}
                if current_platform().is_amd
                else {}
            ),
        )
        return o

    BT = min(chunk_size, max(16, triton.next_power_of_2(T_tok)))
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    NT = triton.cdiv(T_tok, BT) if cu_seqlens is None else len(chunk_indices)

    o = torch.empty_like(v)

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), NT, B * H)

    chunk_fwd_kernel_o[grid](
        q,
        k,
        v,
        h,
        g,
        o,
        cu_seqlens,
        chunk_indices,
        scale,
        T=T_tok,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BK=128,
        # gfx950: one 128-wide V tile reads each chunk state once.
        BV=128 if current_platform().is_cdna4 else 64,
        num_warps=4,
        num_stages=2,
        ENABLE_PDL=enable_pdl,
        **({"launch_pdl": True} if enable_pdl else {}),
        # On AMD, unbounded SLP vectorizer scheduling hoists all gate loads
        # ahead of their exp math, exceeding 256 registers and cutting occupancy
        # from 3 to 1.
        **(
            {"llvm_cl_opts": "slp-schedule-budget=100"}
            if current_platform().is_amd
            else {}
        ),
    )
    return o
