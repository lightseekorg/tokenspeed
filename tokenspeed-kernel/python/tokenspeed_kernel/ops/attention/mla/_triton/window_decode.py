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

"""Sliding-window MLA decode over a paged latent cache.

A window bounds every row's keys, so a row's work is small and fixed no matter
how long the context grows. Each program scores one row's group of heads
against one stretch of that row's window on the matrix cores, and a second
pass merges the stretches by their log-sum-exp.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.mla._triton.decode import (
    _FP8_DTYPES,
    _check_decode_args,
)
from tokenspeed_kernel.platform import current_platform

_BLOCK_H = 16
_BLOCK_N = 32
# Shorter stretches cost more in partial-result traffic than they win back in
# parallelism.
_MIN_SPLIT_LEN = 128


@triton.jit
def _mla_window_decode_split_kernel(
    Q,
    KV_Cache,
    page_table,
    cache_seqlens,
    PartO,
    PartLse,
    sm_scale,
    stride_qb,
    stride_qh,
    stride_kv_page,
    stride_kv_token,
    page_table_stride_b,
    stride_po_b,
    stride_po_s,
    stride_po_h,
    stride_pl_b,
    stride_pl_s,
    stride_pl_h,
    num_heads,
    split_len,
    PAGE_SIZE: tl.constexpr,
    KV_LORA_RANK: tl.constexpr,
    QK_ROPE_HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    NONCAUSAL_BLOCK_SIZE: tl.constexpr,
    STORE_LSE: tl.constexpr,
):
    row = tl.program_id(0)
    head_block = tl.program_id(1)
    split = tl.program_id(2)
    wide_row = row.to(tl.int64)

    offs_h = head_block * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < num_heads
    offs_r = tl.arange(0, KV_LORA_RANK)
    offs_rope = tl.arange(0, QK_ROPE_HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)

    q_ptr = Q + wide_row * stride_qb + offs_h[:, None] * stride_qh
    q_latent = tl.load(q_ptr + offs_r[None, :], mask=mask_h[:, None], other=0.0)
    q_rope = tl.load(
        q_ptr + KV_LORA_RANK + offs_rope[None, :], mask=mask_h[:, None], other=0.0
    )
    q_latent = q_latent.to(tl.bfloat16)
    q_rope = q_rope.to(tl.bfloat16)

    # The same window as the portable kernel: the block's rows share one
    # boundary at the end of the context, and the window's left edge slides
    # with the row's position in the block.
    cache_len = tl.load(cache_seqlens + row)
    block_position = row % NONCAUSAL_BLOCK_SIZE
    context_len = cache_len - NONCAUSAL_BLOCK_SIZE
    window_start = tl.maximum(0, context_len - WINDOW_LEFT + block_position)
    split_start = (window_start // BLOCK_N) * BLOCK_N + split * split_len
    split_end = tl.minimum(split_start + split_len, cache_len)
    row_pages = page_table + wide_row * page_table_stride_b

    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, KV_LORA_RANK], dtype=tl.float32)
    for start_n in tl.range(split_start, split_end, BLOCK_N):
        tokens = start_n + offs_n
        mask_n = (tokens >= window_start) & (tokens < cache_len)
        pages = tl.load(
            row_pages + tokens // PAGE_SIZE,
            mask=mask_n,
            other=0,
        ).to(tl.int64)
        kv_off = pages * stride_kv_page + (tokens % PAGE_SIZE) * stride_kv_token
        k_latent = tl.load(
            KV_Cache + kv_off[:, None] + offs_r[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        k_rope = tl.load(
            KV_Cache + kv_off[:, None] + KV_LORA_RANK + offs_rope[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        scores = tl.dot(q_latent, tl.trans(k_latent))
        scores = tl.dot(q_rope, tl.trans(k_rope), acc=scores)
        scores = tl.where(mask_n[None, :], scores * sm_scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        m_base = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_base)
        p = tl.exp(scores - m_base[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), k_latent)
        m_i = m_new

    has_keys = l_i > 0.0
    l_safe = tl.where(has_keys, l_i, 1.0)
    out = acc / l_safe[:, None]
    tl.store(
        PartO
        + wide_row * stride_po_b
        + split * stride_po_s
        + offs_h[:, None] * stride_po_h
        + offs_r[None, :],
        out.to(PartO.dtype.element_ty),
        mask=mask_h[:, None],
    )
    if STORE_LSE:
        lse = tl.where(has_keys, m_i + tl.log(l_safe), float("-inf"))
        tl.store(
            PartLse
            + wide_row * stride_pl_b
            + split * stride_pl_s
            + offs_h * stride_pl_h,
            lse,
            mask=mask_h,
        )


@triton.jit
def _mla_window_decode_combine_kernel(
    PartO,
    PartLse,
    O,
    LSE,
    stride_po_b,
    stride_po_s,
    stride_po_h,
    stride_pl_b,
    stride_pl_s,
    stride_pl_h,
    stride_ob,
    stride_oh,
    stride_lse_b,
    stride_lse_h,
    num_splits,
    KV_LORA_RANK: tl.constexpr,
    BLOCK_S: tl.constexpr,
    HAS_LSE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < num_splits
    offs_r = tl.arange(0, KV_LORA_RANK)

    lse = tl.load(
        PartLse + row * stride_pl_b + offs_s * stride_pl_s + head * stride_pl_h,
        mask=mask_s,
        other=float("-inf"),
    )
    lse_max = tl.max(lse, axis=0)
    lse_base = tl.where(lse_max == float("-inf"), 0.0, lse_max)
    weights = tl.exp(lse - lse_base)
    weight_sum = tl.sum(weights, axis=0)
    weight_safe = tl.where(weight_sum > 0.0, weight_sum, 1.0)
    parts = tl.load(
        PartO
        + row * stride_po_b
        + offs_s[:, None] * stride_po_s
        + head * stride_po_h
        + offs_r[None, :],
        mask=mask_s[:, None],
        other=0.0,
    )
    out = tl.sum(weights[:, None] * parts, axis=0) / weight_safe
    tl.store(
        O + row * stride_ob + head * stride_oh + offs_r, out.to(O.dtype.element_ty)
    )
    if HAS_LSE:
        tl.store(
            LSE + row * stride_lse_b + head * stride_lse_h,
            tl.where(weight_sum > 0.0, lse_base + tl.log(weight_safe), float("-inf")),
        )


def _split_len(rows: int, heads: int, span: int) -> int:
    """Stretch length that gives the device about two programs per CU."""
    programs = max(rows * triton.cdiv(heads, _BLOCK_H), 1)
    splits = max(triton.cdiv(2 * current_platform().sm_count, programs), 1)
    return max(
        _MIN_SPLIT_LEN, triton.cdiv(triton.cdiv(span, splits), _BLOCK_N) * _BLOCK_N
    )


def mla_window_decode_fwd(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    out: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    *,
    window_left: int,
    noncausal_block_size: int = 1,
    lse: torch.Tensor | None = None,
) -> None:
    if window_left < 0:
        raise ValueError(f"window decode needs window_left >= 0, got {window_left}")
    kv_cache = _check_decode_args(
        q,
        kv_cache,
        out,
        lse,
        kv_lora_rank,
        qk_rope_head_dim,
        window_left,
        noncausal_block_size,
    )
    rows, heads = q.shape[0], q.shape[2]
    if rows == 0:
        return

    # A row reads at most window_left + block keys, from a BLOCK_N-aligned
    # start, so the stretch count depends on shapes alone and a captured
    # graph replays it unchanged.
    span = window_left + noncausal_block_size + _BLOCK_N - 1
    split_len = _split_len(rows, heads, span)
    num_splits = triton.cdiv(span, split_len)
    if num_splits == 1:
        part_o, part_lse = out, lse if lse is not None else out
        po_strides = (out.stride(0), 0, out.stride(2))
        pl_strides = (lse.stride(0), 0, lse.stride(2)) if lse is not None else (0, 0, 0)
    else:
        part_o = torch.empty(
            (rows, num_splits, heads, kv_lora_rank),
            dtype=torch.float32,
            device=q.device,
        )
        part_lse = torch.empty(
            (rows, num_splits, heads), dtype=torch.float32, device=q.device
        )
        po_strides = part_o.stride()[:3]
        pl_strides = part_lse.stride()

    _mla_window_decode_split_kernel[(rows, triton.cdiv(heads, _BLOCK_H), num_splits)](
        q,
        kv_cache,
        page_table,
        cache_seqlens,
        part_o,
        part_lse,
        softmax_scale,
        q.stride(0),
        q.stride(2),
        kv_cache.stride(0),
        kv_cache.stride(1),
        page_table.stride(0),
        *po_strides,
        *pl_strides,
        heads,
        split_len,
        PAGE_SIZE=kv_cache.shape[1],
        KV_LORA_RANK=kv_lora_rank,
        QK_ROPE_HEAD_DIM=qk_rope_head_dim,
        BLOCK_H=_BLOCK_H,
        BLOCK_N=_BLOCK_N,
        WINDOW_LEFT=window_left,
        NONCAUSAL_BLOCK_SIZE=noncausal_block_size,
        STORE_LSE=num_splits > 1 or lse is not None,
        num_warps=4,
        num_stages=1,
    )
    if num_splits == 1:
        return

    lse_arg = lse if lse is not None else part_lse
    _mla_window_decode_combine_kernel[(rows, heads)](
        part_o,
        part_lse,
        out,
        lse_arg,
        *po_strides,
        *pl_strides,
        out.stride(0),
        out.stride(2),
        lse_arg.stride(0),
        lse_arg.stride(-1),
        num_splits,
        KV_LORA_RANK=kv_lora_rank,
        BLOCK_S=triton.next_power_of_2(num_splits),
        HAS_LSE=lse is not None,
        num_warps=4,
    )


def _triton_mla_window_decode_with_kvcache_impl(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_k: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    *,
    logit_cap: float = 0.0,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    window_left: int = -1,
    noncausal_block_size: int = 1,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if logit_cap != 0.0:
        raise NotImplementedError("window MLA decode does not apply a logit cap")
    if out is None:
        out_dtype = torch.bfloat16 if q.dtype in _FP8_DTYPES else q.dtype
        out = torch.empty(
            q.shape[:-1] + (kv_lora_rank,), dtype=out_dtype, device=q.device
        )
    lse = (
        torch.empty(q.shape[:-1], dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )
    mla_window_decode_fwd(
        q,
        kv_cache,
        out,
        page_table,
        cache_seqlens,
        kv_lora_rank,
        qk_rope_head_dim,
        softmax_scale,
        window_left=window_left,
        noncausal_block_size=noncausal_block_size,
        lse=lse,
    )
    if return_lse:
        return out, lse
    return out
