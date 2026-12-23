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
from tokenspeed_kernel.ops.attention.gdn._triton.utils import (
    check_shared_mem,
    input_guard,
)
from tokenspeed_kernel.platform import pdl_enabled

BS_LIST = [32, 64] if check_shared_mem() else [16, 32]


@triton.heuristics(
    {
        "HAS_SCALE": lambda args: args["scale"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T", "decay_lower_bound"])
def chunk_local_cumsum_scalar_kernel(
    s,
    o,
    scale,
    decay_lower_bound,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
    HAS_DECAY_LOWER_BOUND: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEAD_FIRST: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        # Release successor setup; its wait still guards all dependent reads.
        tl.extra.cuda.gdc_launch_dependents()
    i_t = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1)
    i_b = (i_bh // H).to(tl.int64)
    i_h = i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos_tok = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos_tok = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T_tok = eos_tok - bos_tok
    else:
        T_tok = T.to(tl.int64)
        bos_tok = i_b * T_tok

    if NUM_HOUSEHOLDER == 1:
        chunk_start = bos_tok + i_t * BT
        T_rem = (T_tok - i_t * BT).to(tl.int32)
        if HEAD_FIRST:
            p_s = tl.make_block_ptr(
                s + bos_tok * H + i_h * T_tok + i_t * BT,
                (T_rem,),
                (1,),
                (0,),
                (BT,),
                (0,),
            )
            p_o = tl.make_block_ptr(
                o + bos_tok * H + i_h * T_tok + i_t * BT,
                (T_rem,),
                (1,),
                (0,),
                (BT,),
                (0,),
            )
        else:
            p_s = tl.make_block_ptr(
                s + chunk_start * H + i_h, (T_rem,), (H,), (0,), (BT,), (0,)
            )
            p_o = tl.make_block_ptr(
                o + chunk_start * H + i_h, (T_rem,), (H,), (0,), (BT,), (0,)
            )
        # [BT]
        b_s = tl.load(p_s, boundary_check=(0,)).to(tl.float32)
        if HAS_DECAY_LOWER_BOUND:
            b_s = tl.where(
                tl.arange(0, BT) < T_rem, tl.maximum(b_s, decay_lower_bound), 0.0
            )
        b_o = tl.cumsum(b_s, axis=0)
        if REVERSE:
            b_z = tl.sum(b_s, axis=0)
            b_o = -b_o + b_z[None] + b_s
        if HAS_SCALE:
            b_o *= scale
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0,))
    else:
        # Each real token applies its decay on sub-step 0 and 0 on sub-steps 1..n-1.
        bos_sub = bos_tok * NUM_HOUSEHOLDER
        T_sub = T_tok * NUM_HOUSEHOLDER
        s_local = i_t * BT + tl.arange(0, BT).to(tl.int64)
        in_bounds = s_local < T_sub
        is_first = (s_local % NUM_HOUSEHOLDER) == 0
        tok_idx = bos_tok + s_local // NUM_HOUSEHOLDER
        b_s = tl.load(s + tok_idx * H + i_h, mask=in_bounds & is_first, other=0.0).to(
            tl.float32
        )
        if HAS_DECAY_LOWER_BOUND:
            b_s = tl.where(
                in_bounds & is_first, tl.maximum(b_s, decay_lower_bound), 0.0
            )
        b_o = tl.cumsum(b_s, axis=0)
        if REVERSE:
            b_z = tl.sum(b_s, axis=0)
            b_o = -b_o + b_z[None] + b_s
        if HAS_SCALE:
            b_o *= scale
        tl.store(
            o + (bos_sub + s_local) * H + i_h,
            b_o.to(o.dtype.element_ty),
            mask=in_bounds,
        )


@triton.heuristics(
    {
        "HAS_SCALE": lambda args: args["scale"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[
        triton.Config({"BS": BS}, num_warps=num_warps)
        for BS in BS_LIST
        for num_warps in [2, 4, 8]
    ],
    key=["ENABLE_PDL", "B", "H", "S", "BT", "IS_VARLEN", "REVERSE"],
)
@triton.jit(do_not_specialize=["T"])
def chunk_local_cumsum_vector_kernel(
    s,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEAD_FIRST: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        # Release successor setup; its wait still guards all dependent reads.
        tl.extra.cuda.gdc_launch_dependents()
    i_s = tl.program_id(0)
    i_t = tl.program_id(1).to(tl.int64)
    i_bh = tl.program_id(2)
    i_b = (i_bh // H).to(tl.int64)
    i_h = i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T_seq = eos - bos
    else:
        T_seq = T.to(tl.int64)
        bos = i_b * T_seq

    o_i = tl.arange(0, BT)
    if REVERSE:
        m_s = tl.where(o_i[:, None] <= o_i[None, :], 1.0, 0.0)
    else:
        m_s = tl.where(o_i[:, None] >= o_i[None, :], 1.0, 0.0)

    chunk_start = bos + i_t * BT
    T_rem = (T_seq - i_t * BT).to(tl.int32)
    if HEAD_FIRST:
        p_s = tl.make_block_ptr(
            s + (bos * H + i_h * T_seq + i_t * BT) * S,
            (T_rem, S),
            (S, 1),
            (0, i_s * BS),
            (BT, BS),
            (1, 0),
        )
        p_o = tl.make_block_ptr(
            o + (bos * H + i_h * T_seq + i_t * BT) * S,
            (T_rem, S),
            (S, 1),
            (0, i_s * BS),
            (BT, BS),
            (1, 0),
        )
    else:
        p_s = tl.make_block_ptr(
            s + (chunk_start * H + i_h) * S,
            (T_rem, S),
            (H * S, 1),
            (0, i_s * BS),
            (BT, BS),
            (1, 0),
        )
        p_o = tl.make_block_ptr(
            o + (chunk_start * H + i_h) * S,
            (T_rem, S),
            (H * S, 1),
            (0, i_s * BS),
            (BT, BS),
            (1, 0),
        )
    # [BT, BS]
    b_s = tl.load(p_s, boundary_check=(0, 1)).to(tl.float32)
    b_o = tl.dot(m_s, b_s, allow_tf32=False)
    if HAS_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))


def chunk_local_cumsum_scalar(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    scale: float = None,
    cu_seqlens: torch.Tensor | None = None,
    head_first: bool = False,
    output_dtype: torch.dtype | None = torch.float,
    *,
    num_householder: int = 1,
    decay_lower_bound: float | None = None,
    cu_seqlens_sub: torch.Tensor | None = None,
) -> torch.Tensor:
    enable_pdl = pdl_enabled()
    if head_first:
        assert (
            num_householder == 1
        ), "head_first=True is unsupported for num_householder > 1"
        B, H, T = g.shape
    else:
        B, T, H = g.shape
    assert chunk_size == 2 ** (
        chunk_size.bit_length() - 1
    ), "chunk_size must be a power of 2"
    BT = chunk_size
    T_sub = T * num_householder
    sub_bounds = (
        cu_seqlens_sub
        if cu_seqlens_sub is not None
        else (
            cu_seqlens
            if cu_seqlens is None or num_householder == 1
            else prepare_scaled_cu_seqlens(cu_seqlens, num_householder)
        )
    )
    chunk_indices = (
        prepare_chunk_indices(sub_bounds, BT) if sub_bounds is not None else None
    )
    NT = triton.cdiv(T_sub, BT) if sub_bounds is None else len(chunk_indices)
    out_shape = (B, H, T_sub) if head_first else (B, T_sub, H)
    g_org, g = g, torch.empty(out_shape, device=g.device, dtype=output_dtype or g.dtype)
    grid = (NT, B * H)
    chunk_local_cumsum_scalar_kernel[grid](
        s=g_org,
        o=g,
        scale=scale,
        decay_lower_bound=(
            0.0 if decay_lower_bound is None else float(decay_lower_bound)
        ),
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        H=H,
        BT=BT,
        NUM_HOUSEHOLDER=num_householder,
        HAS_DECAY_LOWER_BOUND=decay_lower_bound is not None,
        HEAD_FIRST=head_first,
        REVERSE=reverse,
        num_warps=8,
        num_stages=3,
        ENABLE_PDL=enable_pdl,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return g


def chunk_local_cumsum_vector(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    scale: float = None,
    cu_seqlens: torch.Tensor | None = None,
    head_first: bool = False,
    output_dtype: torch.dtype | None = torch.float,
) -> torch.Tensor:
    enable_pdl = pdl_enabled()
    if head_first:
        B, H, T, S = g.shape
    else:
        B, T, H, S = g.shape
    BT = chunk_size
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, chunk_size)
        if cu_seqlens is not None
        else None
    )
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    assert chunk_size == 2 ** (
        chunk_size.bit_length() - 1
    ), "chunk_size must be a power of 2"

    g_org, g = g, torch.empty_like(g, dtype=output_dtype or g.dtype)

    def grid(meta):
        return (triton.cdiv(meta["S"], meta["BS"]), NT, B * H)

    # keep cumulative normalizer in fp32
    # this kernel is equivalent to
    # g = g.view(B, H, NT, BT, -1).cumsum(-2).view(B, H, T, -1)
    chunk_local_cumsum_vector_kernel[grid](
        s=g_org,
        o=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        H=H,
        S=S,
        BT=BT,
        HEAD_FIRST=head_first,
        REVERSE=reverse,
        ENABLE_PDL=enable_pdl,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return g


@input_guard
def chunk_local_cumsum(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    scale: float = None,
    cu_seqlens: torch.Tensor | None = None,
    head_first: bool = False,
    output_dtype: torch.dtype | None = torch.float,
    **kwargs,
) -> torch.Tensor:
    if cu_seqlens is not None:
        assert (
            g.shape[0] == 1
        ), "Only batch size 1 is supported when cu_seqlens are provided"
    if len(g.shape) == 3:
        return chunk_local_cumsum_scalar(
            g=g,
            chunk_size=chunk_size,
            reverse=reverse,
            scale=scale,
            cu_seqlens=cu_seqlens,
            head_first=head_first,
            output_dtype=output_dtype,
            num_householder=kwargs.get("num_householder", 1),
            decay_lower_bound=kwargs.get("decay_lower_bound", None),
            cu_seqlens_sub=kwargs.get("cu_seqlens_sub", None),
        )
    elif len(g.shape) == 4:
        return chunk_local_cumsum_vector(
            g=g,
            chunk_size=chunk_size,
            reverse=reverse,
            scale=scale,
            cu_seqlens=cu_seqlens,
            head_first=head_first,
            output_dtype=output_dtype,
        )
    else:
        raise ValueError(
            f"Unsupported input shape {g.shape}, "
            f"which should be (B, T, H, D) if `head_first=False` "
            f"or (B, H, T, D) otherwise"
        )
