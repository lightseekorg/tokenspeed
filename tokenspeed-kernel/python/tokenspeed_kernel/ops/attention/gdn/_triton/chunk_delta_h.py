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
from tokenspeed_kernel.ops.attention.gdn import GdnStateCheckpoints
from tokenspeed_kernel.ops.attention.gdn._triton.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from tokenspeed_kernel.ops.attention.gdn._triton.op import exp
from tokenspeed_kernel.platform import pdl_enabled

CHUNK_SIZE = 64


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "SAVE_NEW_VALUE": lambda args: args["v_new"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "STORE_CHECKPOINTS": lambda args: args["checkpoint_states"] is not None,
    }
)
@triton.jit(do_not_specialize=["T", "checkpoint_every_chunks"])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    checkpoint_states,
    checkpoint_cu_starts,
    checkpoint_every_chunks,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STORE_CHECKPOINTS: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        # Release successor setup; its wait still guards all dependent reads.
        tl.extra.cuda.gdc_launch_dependents()
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n = (i_nh // H).to(tl.int64)
    i_h = i_nh % H
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T_seq = eos - bos
        NT = tl.cdiv(T_seq, BT).to(tl.int32)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        T_seq = T.to(tl.int64)
        bos = i_n * T_seq
        NT = tl.cdiv(T_seq, BT).to(tl.int32)
        boh = i_n * NT

    # [BK, BV]
    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    # calculate offset in int64 before multiplying by model strides
    h += (boh * H + i_h) * (K * V)
    v += (bos * H + i_h) * V
    k += (bos * Hg + i_h // (H // Hg)) * K
    w += (bos * H + i_h) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * H + i_h) * V
    stride_v = H * V
    stride_h = H * K * V
    stride_k = Hg * K
    stride_w = H * K
    if USE_INITIAL_STATE:
        h0 = h0 + i_nh.to(tl.int64) * (K * V)
    if STORE_FINAL_STATE:
        ht = ht + i_nh.to(tl.int64) * (K * V)

    # load initial state
    if USE_INITIAL_STATE:
        p_h0_1 = tl.make_block_ptr(h0, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        b_h1 += tl.load(p_h0_1, boundary_check=(0, 1), padding_option="zero").to(
            tl.float32
        )
        if K > 64:
            p_h0_2 = tl.make_block_ptr(
                h0, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
            )
            b_h2 += tl.load(p_h0_2, boundary_check=(0, 1), padding_option="zero").to(
                tl.float32
            )
        if K > 128:
            p_h0_3 = tl.make_block_ptr(
                h0, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
            )
            b_h3 += tl.load(p_h0_3, boundary_check=(0, 1), padding_option="zero").to(
                tl.float32
            )
        if K > 192:
            p_h0_4 = tl.make_block_ptr(
                h0, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
            )
            b_h4 += tl.load(p_h0_4, boundary_check=(0, 1), padding_option="zero").to(
                tl.float32
            )

    # main recurrence
    for i_t in range(NT):
        i_t_64 = i_t.to(tl.int64)
        tok_off = i_t_64 * BT
        T_rem = (T_seq - tok_off).to(tl.int32)
        h_i = h + i_t_64 * stride_h
        w_i = w + tok_off * stride_w
        v_i = v + tok_off * stride_v
        k_i = k + tok_off * stride_k
        p_h1 = tl.make_block_ptr(h_i, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            p_h2 = tl.make_block_ptr(
                h_i, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            p_h3 = tl.make_block_ptr(
                h_i, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            p_h4 = tl.make_block_ptr(
                h_i, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), boundary_check=(0, 1))

        p_w = tl.make_block_ptr(
            w_i, (T_rem, K), (stride_w, 1), (0, 0), (BT, 64), (1, 0)
        )
        b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
        b_v = tl.dot(b_w, b_h1.to(b_w.dtype))
        if K > 64:
            p_w = tl.make_block_ptr(
                w_i, (T_rem, K), (stride_w, 1), (0, 64), (BT, 64), (1, 0)
            )
            b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
            b_v += tl.dot(b_w, b_h2.to(b_w.dtype))
        if K > 128:
            p_w = tl.make_block_ptr(
                w_i, (T_rem, K), (stride_w, 1), (0, 128), (BT, 64), (1, 0)
            )
            b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
            b_v += tl.dot(b_w, b_h3.to(b_w.dtype))
        if K > 192:
            p_w = tl.make_block_ptr(
                w_i, (T_rem, K), (stride_w, 1), (0, 192), (BT, 64), (1, 0)
            )
            b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
            b_v += tl.dot(b_w, b_h4.to(b_w.dtype))
        p_v = tl.make_block_ptr(
            v_i, (T_rem, V), (stride_v, 1), (0, i_v * BV), (BT, BV), (1, 0)
        )
        b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero") - b_v

        if SAVE_NEW_VALUE:
            p_v = tl.make_block_ptr(
                v_new + tok_off * stride_v,
                (T_rem, V),
                (stride_v, 1),
                (0, i_v * BV),
                (BT, BV),
                (1, 0),
            )
            tl.store(p_v, b_v.to(p_v.dtype.element_ty), boundary_check=(0, 1))

        last_idx = tl.minimum(tok_off + BT, T_seq) - 1
        if USE_G:
            g_base = g + bos * H + i_h
            b_g_last = tl.load(g_base + last_idx * H)
            p_g = tl.make_block_ptr(
                g_base + tok_off * H, (T_rem,), (H,), (0,), (BT,), (0,)
            )
            b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero")
            # Every position in the chunk precedes last_idx; clamp at 0 so 1-ULP
            # tl.cumsum non-monotonicity on zero-decay steps stays exp(0)=1.
            b_v = b_v * exp(tl.minimum(b_g_last - b_g, 0.0))[:, None]
            b_g_last = exp(b_g_last)
            b_h1 = b_h1 * b_g_last
            if K > 64:
                b_h2 = b_h2 * b_g_last
            if K > 128:
                b_h3 = b_h3 * b_g_last
            if K > 192:
                b_h4 = b_h4 * b_g_last

        if USE_GK:
            o_k1 = tl.arange(0, 64)
            gk_last_base = gk + (bos + last_idx) * (H * K) + i_h * K
            b_gk_last1 = tl.load(
                gk_last_base + o_k1,
                mask=(o_k1 < K),
                other=0.0,
            )
            b_h1 *= exp(b_gk_last1)[:, None]
            if K > 64:
                o_k2 = 64 + o_k1
                b_gk_last2 = tl.load(
                    gk_last_base + o_k2,
                    mask=(o_k2 < K),
                    other=0.0,
                )
                b_h2 *= exp(b_gk_last2)[:, None]
            if K > 128:
                o_k3 = 128 + o_k1
                b_gk_last3 = tl.load(
                    gk_last_base + o_k3,
                    mask=(o_k3 < K),
                    other=0.0,
                )
                b_h3 *= exp(b_gk_last3)[:, None]
            if K > 192:
                o_k4 = 192 + o_k1
                b_gk_last4 = tl.load(
                    gk_last_base + o_k4,
                    mask=(o_k4 < K),
                    other=0.0,
                )
                b_h4 *= exp(b_gk_last4)[:, None]
        b_v = b_v.to(k.dtype.element_ty)

        p_k = tl.make_block_ptr(
            k_i, (K, T_rem), (1, stride_k), (0, 0), (64, BT), (0, 1)
        )
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_h1 += tl.dot(b_k, b_v)
        if K > 64:
            p_k = tl.make_block_ptr(
                k_i, (K, T_rem), (1, stride_k), (64, 0), (64, BT), (0, 1)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
            b_h2 += tl.dot(b_k, b_v)
        if K > 128:
            p_k = tl.make_block_ptr(
                k_i, (K, T_rem), (1, stride_k), (128, 0), (64, BT), (0, 1)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
            b_h3 += tl.dot(b_k, b_v)
        if K > 192:
            p_k = tl.make_block_ptr(
                k_i, (K, T_rem), (1, stride_k), (192, 0), (64, BT), (0, 1)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
            b_h4 += tl.dot(b_k, b_v)

        if STORE_CHECKPOINTS:
            # The state after every checkpoint_every_chunks whole chunks of the
            # sequence, FP32 K-last [rows, H, V, K] (GdnStateCheckpoints).
            if ((i_t + 1) % checkpoint_every_chunks == 0) & (
                (i_t_64 + 1) * BT <= T_seq
            ):
                row = tl.load(checkpoint_cu_starts + i_n).to(tl.int64) + (
                    (i_t + 1) // checkpoint_every_chunks - 1
                )
                o_ck = tl.arange(0, 64)
                o_cv = i_v * BV + tl.arange(0, BV)
                p_c = (
                    checkpoint_states
                    + (row * H + i_h) * (V * K)
                    + o_cv[None, :] * K
                    + o_ck[:, None]
                )
                m_c = (o_cv < V)[None, :] & (o_ck < K)[:, None]
                tl.store(p_c, b_h1, mask=m_c)
                if K > 64:
                    tl.store(p_c + 64, b_h2, mask=m_c & (o_ck + 64 < K)[:, None])
                if K > 128:
                    tl.store(p_c + 128, b_h3, mask=m_c & (o_ck + 128 < K)[:, None])
                if K > 192:
                    tl.store(p_c + 192, b_h4, mask=m_c & (o_ck + 192 < K)[:, None])

    # epilogue
    if STORE_FINAL_STATE:
        p_ht = tl.make_block_ptr(ht, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            p_ht = tl.make_block_ptr(
                ht, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            p_ht = tl.make_block_ptr(
                ht, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            p_ht = tl.make_block_ptr(
                ht, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), boundary_check=(0, 1))


def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    save_new_value: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    state_checkpoints: GdnStateCheckpoints | None = None,
    *,
    num_householder: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunk recurrence; ``state_checkpoints`` also receives the FP32 state
    after every ``every_n_tokens`` whole tokens of each sequence."""
    enable_pdl = pdl_enabled()
    B, T, Hg, K, V = *k.shape, u.shape[-1]
    H = u.shape[-2]
    BT = CHUNK_SIZE

    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    # N: the actual number of sequences in the batch with either equal or variable lengths
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT, chunk_offsets = (
            len(cu_seqlens) - 1,
            len(chunk_indices),
            prepare_chunk_offsets(cu_seqlens, BT),
        )
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    h = k.new_empty(B, NT, H, K, V)
    final_state = (
        k.new_empty(N, H, K, V, dtype=torch.float32) if output_final_state else None
    )

    v_new = torch.empty_like(u) if save_new_value else None

    if state_checkpoints is not None and (
        state_checkpoints.every_n_tokens <= 0
        or (state_checkpoints.every_n_tokens * num_householder) % BT
        or state_checkpoints.states.dtype != torch.float32
        or not state_checkpoints.states.is_contiguous()
        or state_checkpoints.states.shape[1:] != (H, V, K)
    ):
        raise ValueError(
            "state checkpoints need every_n_tokens * num_householder to be a "
            f"positive multiple of {BT} and a contiguous FP32 K-last "
            "[rows, H, V, K] buffer"
        )

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), N * H)

    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        checkpoint_states=(
            None if state_checkpoints is None else state_checkpoints.states
        ),
        checkpoint_cu_starts=(
            None if state_checkpoints is None else state_checkpoints.cu_starts
        ),
        checkpoint_every_chunks=(
            1
            if state_checkpoints is None
            else (state_checkpoints.every_n_tokens * num_householder) // BT
        ),
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BV=32,
        num_warps=4,
        num_stages=2,
        ENABLE_PDL=enable_pdl,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return h, v_new, final_state
