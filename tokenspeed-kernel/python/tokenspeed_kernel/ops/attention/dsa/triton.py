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

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.dsa._triton.candidate_exchange import (
    merge_packed_index_candidates,
)
from tokenspeed_kernel.ops.kvcache.index_k_scale import index_k_scale_ue8m0
from tokenspeed_kernel.platform import (
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import traits_problem_filter
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

# Selected-slot DSA attention in absorbed-MLA form: the values are the latent
# part of the selected KV rows, so each gathered tile feeds both S = Q K^T and
# O += P V on tensor cores. Decode splits the keys across programs and merges
# the splits with a log-sum-exp combine.
_BLOCK_H = 16
_BLOCK_N = 32


@triton.jit
def _dsa_key_range(
    topk_lens,
    token,
    split,
    topk: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # The first min(topk_lens[token], topk) selected slots are live. Each split
    # takes an equal share of them, rounded up to whole key tiles.
    valid_len = tl.load(topk_lens + token).to(tl.int32)
    valid_len = tl.minimum(tl.maximum(valid_len, 0), topk)
    split_len = tl.cdiv(tl.cdiv(valid_len, NUM_SPLITS), BLOCK_N) * BLOCK_N
    start = split * split_len
    return start, tl.minimum(start + split_len, valid_len)


@triton.jit
def _dsa_softmax_update(
    scores,
    valid,
    latent,
    m_i,
    l_i,
    acc,
    softmax_scale,
):
    # One online-softmax step in base 2; the latent tile that produced the
    # scores also holds the values.
    scores = tl.where(
        valid[None, :],
        scores * (softmax_scale * 1.4426950408889634),
        -float("inf"),
    )
    m_new = tl.maximum(m_i, tl.max(scores, axis=1))
    # Rows without a valid key so far use a zero offset to avoid -inf - -inf.
    m_offset = tl.where(m_new == -float("inf"), 0.0, m_new)
    alpha = tl.exp2(m_i - m_offset)
    p = tl.exp2(scores - m_offset[:, None])
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = tl.dot(p.to(latent.dtype), latent, acc * alpha[:, None])
    return m_new, l_i, acc


@triton.jit
def _dsa_store_output(
    out,
    partial_out,
    partial_lse,
    lse,
    RETURN_LSE: tl.constexpr,
    acc,
    m_i,
    l_i,
    rows,
    head_mask,
    split,
    kv_lora_rank: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    dims = tl.arange(0, kv_lora_rank)
    # Rows without any valid key are zero.
    result = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
    if NUM_SPLITS == 1:
        tl.store(
            out + rows[:, None] * kv_lora_rank + dims[None, :],
            result.to(out.dtype.element_ty),
            mask=head_mask[:, None],
        )
        if RETURN_LSE:
            tl.store(
                lse + rows,
                tl.where(
                    l_i > 0.0, (m_i + tl.log2(l_i)) * 0.6931471805599453, -float("inf")
                ),
                mask=head_mask,
            )
    else:
        split_rows = rows * NUM_SPLITS + split
        tl.store(
            partial_out + split_rows[:, None] * kv_lora_rank + dims[None, :],
            result,
            mask=head_mask[:, None],
        )
        tl.store(
            partial_lse + split_rows,
            tl.where(l_i > 0.0, m_i + tl.log2(l_i), -float("inf")),
            mask=head_mask,
        )


@triton.jit
def _dsa_packed_kv_kernel(
    q,
    kv_fp8,
    kv_scale,
    kv_rope,
    topk_indices,
    topk_lens,
    out,
    partial_out,
    partial_lse,
    lse,
    RETURN_LSE: tl.constexpr,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    kv_lora_rank: tl.constexpr,
    qk_rope_head_dim: tl.constexpr,
    page_stride,
    row_stride,
    PAGE_SIZE: tl.constexpr,
    topk: tl.constexpr,
    softmax_scale,
    NUM_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    token = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    split = tl.program_id(2)
    head_mask = heads < num_heads
    rows = token * num_heads + heads
    dims = tl.arange(0, kv_lora_rank)
    # A row holds kv_lora_rank FP8 latents, one FP32 scale per 128 of them,
    # then the BF16 RoPE key.
    num_groups: tl.constexpr = kv_lora_rank // 128
    groups = tl.arange(0, num_groups)

    q_nope = tl.load(
        q + rows[:, None] * head_dim + dims[None, :],
        mask=head_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    if qk_rope_head_dim > 0:
        rope_start: tl.constexpr = kv_lora_rank + num_groups * 4
        rope_dims = tl.arange(0, BLOCK_ROPE)
        rope_mask = rope_dims < qk_rope_head_dim
        q_rope = tl.load(
            q + rows[:, None] * head_dim + kv_lora_rank + rope_dims[None, :],
            mask=head_mask[:, None] & rope_mask[None, :],
            other=0.0,
        ).to(tl.bfloat16)

    start, end = _dsa_key_range(topk_lens, token, split, topk, NUM_SPLITS, BLOCK_N)
    m_i = tl.full([BLOCK_H], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_H], tl.float32)
    acc = tl.zeros([BLOCK_H, kv_lora_rank], tl.float32)
    for block_start in range(start, end, BLOCK_N):
        cols = block_start + tl.arange(0, BLOCK_N)
        slots = tl.load(topk_indices + token * topk + cols, mask=cols < end, other=-1)
        valid = slots >= 0
        slots_i64 = slots.to(tl.int64)
        kv_rows = (slots_i64 // PAGE_SIZE) * page_stride + (
            slots_i64 % PAGE_SIZE
        ) * row_stride
        # Dequantize the gathered rows once; the BF16 latent tile serves as
        # both keys and values.
        latent = tl.load(
            kv_fp8 + kv_rows[:, None] + dims[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        scale = tl.load(
            kv_scale + (kv_rows[:, None] + kv_lora_rank + groups[None, :] * 4) // 4,
            mask=valid[:, None],
            other=0.0,
        )
        latent = tl.reshape(latent.to(tl.float32), [BLOCK_N, num_groups, 128])
        latent = tl.reshape(latent * scale[:, :, None], [BLOCK_N, kv_lora_rank])
        # Keep the dequantization residual in the scores: rounding the keys
        # to BF16 alone loses precision in the FP32 log-sum-exp output.
        latent_hi = latent.to(tl.bfloat16)
        latent_lo = (latent - latent_hi.to(tl.float32)).to(tl.bfloat16)
        scores = tl.dot(q_nope, tl.trans(latent_lo))
        scores = tl.dot(q_nope, tl.trans(latent_hi), scores)
        latent = latent_hi
        if qk_rope_head_dim > 0:
            k_rope = tl.load(
                kv_rope + (kv_rows[:, None] + rope_start) // 2 + rope_dims[None, :],
                mask=valid[:, None] & rope_mask[None, :],
                other=0.0,
            )
            scores = tl.dot(q_rope, tl.trans(k_rope), scores)
        m_i, l_i, acc = _dsa_softmax_update(
            scores, valid, latent, m_i, l_i, acc, softmax_scale
        )

    _dsa_store_output(
        out,
        partial_out,
        partial_lse,
        lse,
        RETURN_LSE,
        acc,
        m_i,
        l_i,
        rows,
        head_mask,
        split,
        kv_lora_rank,
        NUM_SPLITS,
    )


@triton.jit
def _dsa_dense_kv_attend(
    q,
    rows,
    head_mask,
    kv,
    topk_indices,
    topk_lens,
    token,
    split,
    head_dim: tl.constexpr,
    kv_lora_rank: tl.constexpr,
    qk_rope_head_dim: tl.constexpr,
    page_stride,
    token_stride,
    channel_stride,
    PAGE_SIZE: tl.constexpr,
    topk: tl.constexpr,
    softmax_scale,
    NUM_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
):
    # One online-softmax core, so every caller computes identical (acc, m_i, l_i).
    dims = tl.arange(0, kv_lora_rank)

    q_nope = tl.load(
        q + rows[:, None] * head_dim + dims[None, :],
        mask=head_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    if qk_rope_head_dim > 0:
        rope_dims = tl.arange(0, BLOCK_ROPE)
        rope_mask = rope_dims < qk_rope_head_dim
        q_rope = tl.load(
            q + rows[:, None] * head_dim + kv_lora_rank + rope_dims[None, :],
            mask=head_mask[:, None] & rope_mask[None, :],
            other=0.0,
        ).to(tl.bfloat16)

    start, end = _dsa_key_range(topk_lens, token, split, topk, NUM_SPLITS, BLOCK_N)
    m_i = tl.full([BLOCK_H], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_H], tl.float32)
    acc = tl.zeros([BLOCK_H, kv_lora_rank], tl.float32)
    for block_start in range(start, end, BLOCK_N):
        cols = block_start + tl.arange(0, BLOCK_N)
        slots = tl.load(topk_indices + token * topk + cols, mask=cols < end, other=-1)
        valid = slots >= 0
        slots = slots.to(tl.int64)
        kv_rows = (slots // PAGE_SIZE) * page_stride + (
            slots % PAGE_SIZE
        ) * token_stride
        # Gather the rows once; the latent tile serves as both keys and values.
        latent = tl.load(
            kv + kv_rows[:, None] + dims[None, :] * channel_stride,
            mask=valid[:, None],
            other=0.0,
        )
        latent_hi = latent.to(tl.bfloat16)
        scores = tl.dot(q_nope, tl.trans(latent_hi))
        if kv.dtype.element_ty == tl.float16 or kv.dtype.element_ty == tl.float32:
            latent_lo = (latent.to(tl.float32) - latent_hi.to(tl.float32)).to(
                tl.bfloat16
            )
            scores = tl.dot(q_nope, tl.trans(latent_lo), scores)
        latent = latent_hi
        if qk_rope_head_dim > 0:
            k_rope = tl.load(
                kv
                + kv_rows[:, None]
                + (kv_lora_rank + rope_dims[None, :]) * channel_stride,
                mask=valid[:, None] & rope_mask[None, :],
                other=0.0,
            )
            k_rope_hi = k_rope.to(tl.bfloat16)
            scores = tl.dot(q_rope, tl.trans(k_rope_hi), scores)
            if kv.dtype.element_ty == tl.float16 or kv.dtype.element_ty == tl.float32:
                k_rope_lo = (k_rope.to(tl.float32) - k_rope_hi.to(tl.float32)).to(
                    tl.bfloat16
                )
                scores = tl.dot(q_rope, tl.trans(k_rope_lo), scores)
        m_i, l_i, acc = _dsa_softmax_update(
            scores, valid, latent, m_i, l_i, acc, softmax_scale
        )
    return acc, m_i, l_i


@triton.jit
def _dsa_dense_kv_kernel(
    q,
    kv,
    topk_indices,
    topk_lens,
    out,
    partial_out,
    partial_lse,
    lse,
    RETURN_LSE: tl.constexpr,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    kv_lora_rank: tl.constexpr,
    qk_rope_head_dim: tl.constexpr,
    page_stride,
    token_stride,
    channel_stride,
    PAGE_SIZE: tl.constexpr,
    topk: tl.constexpr,
    softmax_scale,
    NUM_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    token = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    split = tl.program_id(2)
    head_mask = heads < num_heads
    rows = token * num_heads + heads
    acc, m_i, l_i = _dsa_dense_kv_attend(
        q,
        rows,
        head_mask,
        kv,
        topk_indices,
        topk_lens,
        token,
        split,
        head_dim,
        kv_lora_rank,
        qk_rope_head_dim,
        page_stride,
        token_stride,
        channel_stride,
        PAGE_SIZE,
        topk,
        softmax_scale,
        NUM_SPLITS,
        BLOCK_H,
        BLOCK_N,
        BLOCK_ROPE,
    )
    _dsa_store_output(
        out,
        partial_out,
        partial_lse,
        lse,
        RETURN_LSE,
        acc,
        m_i,
        l_i,
        rows,
        head_mask,
        split,
        kv_lora_rank,
        NUM_SPLITS,
    )


@triton.jit(do_not_specialize=["num_tokens"])
def _dsa_dense_kv_dcp_records_kernel(
    q,
    kv,
    topk_indices,
    topk_lens,
    record_values,
    record_lse,
    num_tokens,
    num_heads: tl.constexpr,
    GROUP_HEADS: tl.constexpr,
    head_dim: tl.constexpr,
    kv_lora_rank: tl.constexpr,
    qk_rope_head_dim: tl.constexpr,
    page_stride,
    token_stride,
    channel_stride,
    PAGE_SIZE: tl.constexpr,
    topk: tl.constexpr,
    softmax_scale,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    # Head h of token t: [h // GROUP_HEADS, t, h % GROUP_HEADS] in query and records.
    token = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    split = tl.program_id(2)
    head_mask = heads < num_heads
    rows = (
        (heads // GROUP_HEADS).to(tl.int64) * (num_tokens * GROUP_HEADS)
        + token * GROUP_HEADS
        + heads % GROUP_HEADS
    )
    acc, m_i, l_i = _dsa_dense_kv_attend(
        q,
        rows,
        head_mask,
        kv,
        topk_indices,
        topk_lens,
        token,
        split,
        head_dim,
        kv_lora_rank,
        qk_rope_head_dim,
        page_stride,
        token_stride,
        channel_stride,
        PAGE_SIZE,
        topk,
        softmax_scale,
        1,
        BLOCK_H,
        BLOCK_N,
        BLOCK_ROPE,
    )
    # Record: kv_lora_rank / 2 BF16-pair words (low half first), then the FP32 LSE bits.
    record_words: tl.constexpr = kv_lora_rank // 2 + 1
    dims = tl.arange(0, kv_lora_rank)
    result = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
    tl.store(
        record_values + rows[:, None] * (2 * record_words) + dims[None, :],
        result.to(record_values.dtype.element_ty),
        mask=head_mask[:, None],
    )
    tl.store(
        record_lse + rows * record_words + (record_words - 1),
        tl.where(l_i > 0.0, (m_i + tl.log2(l_i)) * 0.6931471805599453, -float("inf")),
        mask=head_mask,
    )


@triton.jit
def _dsa_merge_splits_kernel(
    partial_out,
    partial_lse,
    out,
    output_lse,
    RETURN_LSE: tl.constexpr,
    kv_lora_rank: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    # Log-sum-exp combine of the split partial outputs of one (token, head).
    row = tl.program_id(0).to(tl.int64)
    dims = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    split_rows = row * NUM_SPLITS + tl.arange(0, NUM_SPLITS)
    lse = tl.load(partial_lse + split_rows)
    max_lse = tl.max(lse, axis=0)
    # Splits without valid keys carry -inf and get zero weight.
    weights = tl.exp2(lse - tl.where(max_lse == -float("inf"), 0.0, max_lse))
    total = tl.sum(weights, axis=0)
    partial = tl.load(partial_out + split_rows[:, None] * kv_lora_rank + dims[None, :])
    merged = tl.sum(partial * weights[:, None], axis=0)
    tl.store(
        out + row * kv_lora_rank + dims,
        tl.where(total > 0.0, merged / total, 0.0).to(out.dtype.element_ty),
    )

    if RETURN_LSE:
        if tl.program_id(1) == 0:
            tl.store(
                output_lse + row,
                tl.where(
                    total > 0.0,
                    (max_lse + tl.log2(total)) * 0.6931471805599453,
                    -float("inf"),
                ),
            )


def _num_kv_splits(num_programs: int, topk: int) -> int:
    # Split keys until the grid reaches about two programs per SM, at most one
    # split per two key tiles; prefill grids keep one split and skip the merge.
    # Powers of two bound the compiled variants.
    splits = min(
        2 * current_platform().sm_count // max(num_programs, 1),
        triton.cdiv(topk, 2 * _BLOCK_N),
    )
    return 1 << (max(splits, 1).bit_length() - 1)


def _launch_dsa_kernel(
    kernel: triton.JITFunction,
    q: torch.Tensor,
    kv_args: tuple[torch.Tensor, ...],
    kv_layout_args: tuple[int, ...],
    topk_indices: torch.Tensor,
    topk_lens: torch.Tensor,
    *,
    softmax_scale: float,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    return_lse: bool,
    enable_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    tokens, num_heads, head_dim = q.shape
    topk = topk_indices.shape[1]
    out = torch.empty(
        (tokens, num_heads, kv_lora_rank),
        dtype=torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype,
        device=q.device,
    )
    lse = (
        torch.empty((tokens, num_heads), dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )
    head_blocks = triton.cdiv(num_heads, _BLOCK_H)
    num_splits = _num_kv_splits(tokens * head_blocks, topk)
    # Split programs write FP32 partial outputs and their base-2 log-sum-exp
    # for the merge kernel; a single split writes the output directly.
    partial_out = partial_lse = out
    if num_splits > 1:
        partial_out = torch.empty(
            (tokens, num_heads, num_splits, kv_lora_rank),
            dtype=torch.float32,
            device=q.device,
        )
        partial_lse = torch.empty(
            (tokens, num_heads, num_splits), dtype=torch.float32, device=q.device
        )
    use_pdl = bool(enable_pdl and current_platform().is_hopper_plus)
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    kernel[(tokens, head_blocks, num_splits)](
        q,
        *kv_args,
        topk_indices,
        topk_lens,
        out,
        partial_out,
        partial_lse,
        lse,
        return_lse,
        num_heads,
        head_dim,
        kv_lora_rank,
        qk_rope_head_dim,
        *kv_layout_args,
        topk,
        float(softmax_scale),
        NUM_SPLITS=num_splits,
        BLOCK_H=_BLOCK_H,
        BLOCK_N=_BLOCK_N,
        BLOCK_ROPE=max(16, triton.next_power_of_2(qk_rope_head_dim)),
        ENABLE_PDL=use_pdl,
        num_warps=4,
        # AMD uses single-stage loops, like the grouped Triton decode kernel.
        num_stages=1 if current_platform().is_amd else 2,
        **pdl_kwargs,
    )
    if num_splits > 1:
        block_d = min(kv_lora_rank, 128)
        _dsa_merge_splits_kernel[(tokens * num_heads, kv_lora_rank // block_d)](
            partial_out,
            partial_lse,
            out,
            lse,
            return_lse,
            kv_lora_rank,
            num_splits,
            BLOCK_D=block_d,
            ENABLE_PDL=use_pdl,
            num_warps=4,
            **pdl_kwargs,
        )
    return out, lse


def _packed_kv_layout(
    packed_kv: torch.Tensor,
) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """View packed FP8 KV rows as ``[slots, row_bytes]`` or ``[pages, page_size,
    row_bytes]`` without copying, returning ``(view, (page_stride, row_stride, page_size))``.
    """
    if packed_kv.dim() == 4:
        packed_kv = (
            packed_kv.squeeze(1) if packed_kv.shape[1] == 1 else packed_kv.squeeze(2)
        )
    elif packed_kv.dim() == 3 and packed_kv.shape[1] == 1:
        packed_kv = packed_kv.squeeze(1)
    # The kernel views the rows as FP8, FP32 and BF16 in place, which needs unit
    # inner stride and 4-byte aligned offsets; copy any other layout.
    if packed_kv.stride(-1) != 1 or any(
        offset % 4 for offset in (packed_kv.storage_offset(), *packed_kv.stride()[:-1])
    ):
        # contiguous() keeps a contiguous view at a misaligned offset as is.
        packed_kv = packed_kv.clone(memory_format=torch.contiguous_format)
    if packed_kv.dim() == 3:
        # [pages, page_size, row_bytes]
        return packed_kv, (
            int(packed_kv.stride(0)),
            int(packed_kv.stride(1)),
            int(packed_kv.shape[1]),
        )
    return packed_kv, (int(packed_kv.stride(0)), int(packed_kv.stride(0)), 1)


def _run_packed_kv(
    q: torch.Tensor,
    packed_kv: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_lens: torch.Tensor,
    *,
    softmax_scale: float,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    return_lse: bool,
    enable_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    packed_kv, kv_layout_args = _packed_kv_layout(packed_kv)
    return _launch_dsa_kernel(
        _dsa_packed_kv_kernel,
        q,
        (
            packed_kv.view(torch.float8_e4m3fn),
            packed_kv.view(torch.float32),
            packed_kv.view(torch.bfloat16),
        ),
        kv_layout_args,
        topk_indices,
        topk_lens,
        softmax_scale=softmax_scale,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        return_lse=return_lse,
        enable_pdl=enable_pdl,
    )


def _dense_kv_layout(
    kv_cache: torch.Tensor,
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """The dense cache as ``[slots, dim]`` or ``[pages, page_size, dim]``, read
    in place, and the dense kernels' (page, token, channel) strides and page
    size."""
    if kv_cache.dim() == 4:
        kv_cache = (
            kv_cache.squeeze(1) if kv_cache.shape[1] == 1 else kv_cache.squeeze(2)
        )
    elif kv_cache.dim() == 3 and kv_cache.shape[1] == 1:
        kv_cache = kv_cache.squeeze(1)
    return kv_cache, (
        kv_cache.stride(0),
        kv_cache.stride(-2),
        kv_cache.stride(-1),
        kv_cache.shape[1] if kv_cache.dim() == 3 else 1,
    )


def _run_dense_kv(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_lens: torch.Tensor,
    *,
    softmax_scale: float,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    return_lse: bool,
    enable_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    kv_cache, kv_layout_args = _dense_kv_layout(kv_cache)
    return _launch_dsa_kernel(
        _dsa_dense_kv_kernel,
        q,
        (kv_cache,),
        kv_layout_args,
        topk_indices,
        topk_lens,
        softmax_scale=softmax_scale,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        return_lse=return_lse,
        enable_pdl=enable_pdl,
    )


# _launch_dsa_kernel's config, so records match an unsplit dsa_prefill bit for bit.
_PREFILL_RECORDS_CONFIG = {"BLOCK_H": _BLOCK_H, "BLOCK_N": _BLOCK_N, "num_warps": 4}


def triton_dsa_prefill_dcp_records_supported(
    *, tokens: int, heads: int, topk: int
) -> bool:
    """Whether ``triton_dsa_prefill_dcp_records`` serves a launch of this size.

    The records core runs one split per (token, head block), the launch
    ``triton_dsa_prefill`` makes for a grid of at least about one program per
    SM (``_num_kv_splits``); a smaller grid splits the keys there, so its
    records would not hold that launch's bits.

    Args:
        tokens: Query rows.
        heads: Gathered query heads, every rank's.
        topk: Selected-slot width.

    Returns:
        True when the ``dsa_prefill`` launch of these sizes runs one split.
    """
    if tokens <= 0 or heads <= 0:
        return False
    head_blocks = triton.cdiv(heads, _BLOCK_H)
    return _num_kv_splits(tokens * head_blocks, topk) == 1


def _launch_dsa_dcp_records(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_lens: torch.Tensor,
    *,
    softmax_scale: float,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    config: dict,
) -> torch.Tensor:
    degree, tokens, group_heads, head_dim = q.shape
    heads = degree * group_heads
    topk = topk_indices.shape[1]
    if not triton_dsa_prefill_dcp_records_supported(
        tokens=tokens, heads=heads, topk=topk
    ):
        # NUM_SPLITS == 1: a split launch would merge differently.
        raise ValueError(
            f"the DSA records core runs one split; {tokens} rows of {heads} "
            f"heads over {topk} slots split their keys (check "
            "dsa_prefill_dcp_records_supported before the launch)"
        )
    if q.dtype not in (torch.bfloat16, torch.float8_e4m3fn) or kv_lora_rank % 2:
        raise ValueError(
            "DSA records hold BF16 pairs: the query must be BF16 or FP8 E4M3 "
            f"and the latent rank even, got {q.dtype} and {kv_lora_rank}"
        )
    records = torch.empty(
        (degree, tokens, group_heads, kv_lora_rank // 2 + 1),
        dtype=torch.int32,
        device=q.device,
    )
    kv_cache, kv_layout_args = _dense_kv_layout(kv_cache)
    grid = (tokens, triton.cdiv(heads, config["BLOCK_H"]), 1)
    enable_pdl = pdl_enabled()
    _dsa_dense_kv_dcp_records_kernel[grid](
        q,
        kv_cache,
        topk_indices,
        topk_lens,
        records.view(torch.bfloat16),
        records.view(torch.float32),
        tokens,
        heads,
        group_heads,
        head_dim,
        kv_lora_rank,
        qk_rope_head_dim,
        *kv_layout_args,
        topk,
        float(softmax_scale),
        BLOCK_H=config["BLOCK_H"],
        BLOCK_N=config["BLOCK_N"],
        BLOCK_ROPE=max(16, triton.next_power_of_2(qk_rope_head_dim)),
        ENABLE_PDL=enable_pdl,
        num_warps=config["num_warps"],
        # AMD uses single-stage loops, like the grouped Triton decode kernel.
        num_stages=1 if current_platform().is_amd else 2,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return records


def _flatten_packed_kv_cache(packed_kv_cache: torch.Tensor) -> torch.Tensor:
    if packed_kv_cache.dim() == 2:
        return packed_kv_cache
    return packed_kv_cache.reshape(-1, packed_kv_cache.shape[-1])


def _flatten_query(q: torch.Tensor) -> torch.Tensor:
    if q.dim() == 3:
        return q
    return q.reshape(-1, q.shape[-2], q.shape[-1])


def _run_dsa(
    *,
    q: torch.Tensor,
    kv_cache: torch.Tensor | None,
    packed_kv_cache: torch.Tensor | None,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    k_scale: float,
    out: torch.Tensor | None,
    return_lse: bool,
    enable_pdl: bool,
    sparse_mqa: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    q = _flatten_query(q).contiguous()
    mqa_head_dim = q.shape[-1]
    if sparse_mqa:
        if qk_rope_head_dim != 0 or mqa_head_dim * 2 != kv_lora_rank:
            raise ValueError(
                f"sparse_mqa expects qk_rope_head_dim=0 and kv_lora_rank=2*head_dim, "
                f"got qk_rope_head_dim={qk_rope_head_dim}, head_dim={mqa_head_dim}, "
                f"kv_lora_rank={kv_lora_rank}"
            )
        # Pad [q | 0] so the zero-RoPE latent kernel scores q . K and returns [O_K | O_V].
        q = torch.nn.functional.pad(q, (0, mqa_head_dim))
    topk_slots = topk_slots.contiguous()
    topk_lens = (
        torch.full(
            (q.shape[0],), topk_slots.shape[-1], dtype=torch.int32, device=q.device
        )
        if topk_lens is None
        else topk_lens.contiguous()
    )
    softmax_scale = float(softmax_scale) * float(k_scale)

    if packed_kv_cache is not None:
        result, lse = _run_packed_kv(
            q,
            packed_kv_cache,
            topk_slots,
            topk_lens,
            softmax_scale=softmax_scale,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            return_lse=return_lse,
            enable_pdl=enable_pdl,
        )
    else:
        result, lse = _run_dense_kv(
            q,
            kv_cache,
            topk_slots,
            topk_lens,
            softmax_scale=softmax_scale,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            return_lse=return_lse,
            enable_pdl=enable_pdl,
        )

    if sparse_mqa:
        result = result[..., mqa_head_dim:].contiguous()

    if out is not None:
        out.copy_(result.reshape_as(out))
        result = out
    return (result, lse) if return_lse else result


@register_kernel(
    "attention",
    "dsa_decode",
    name="triton_dsa_decode",
    solution="triton",
    features={"sparse_mqa"},
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset(
        {
            format_signature(q=dense_tensor_format(torch.bfloat16)),
            format_signature(q=dense_tensor_format(torch.float8_e4m3fn)),
        }
    ),
    traits={
        # Up to 8 so a DFlash block_size 8 verify can select a core. The leaf
        # never reads q_len_per_req (_run_dsa derives every shape from the
        # tensors) and honors per-row causality through topk_lens. It declares
        # no batch_invariant feature, so a bitwise envelope still cannot select
        # it for width > 4.
        "q_len": frozenset({1, 2, 3, 4, 5, 6, 7, 8}),
        "qk_nope_head_dim": frozenset({128, 192, 256, 512}),
        "kv_lora_rank": frozenset({128, 512}),
        "qk_rope_head_dim": frozenset({0, 64}),
        "page_size": frozenset({64}),
        "topk": frozenset({512, 1024, 2048, 2049, 2050, 2051}),
        "has_kv_cache": frozenset({False, True}),
        "has_sparse_kv_cache": frozenset({False, True}),
        "topk_layout": frozenset({"global_slots"}),
        "logit_cap": frozenset({False}),
        "return_lse": frozenset({False, True}),
        "sparse_mqa": frozenset({False, True}),
    },
    priority=Priority.PORTABLE,
)
def triton_dsa_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor | None,
    sparse_kv_cache: torch.Tensor | None,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor | None,
    max_seqlen_k: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    page_size: int,
    q_len_per_req: int = 1,
    kv_seq_lens: torch.Tensor | None = None,
    logit_cap: float = 0.0,
    k_scale: float = 1.0,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    enable_pdl: bool = False,
    *,
    sparse_mqa: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    del kv_seq_lens
    return _run_dsa(
        q=q,
        kv_cache=kv_cache,
        packed_kv_cache=sparse_kv_cache,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        k_scale=k_scale,
        out=out,
        return_lse=return_lse,
        enable_pdl=enable_pdl,
        sparse_mqa=sparse_mqa,
    )


@register_kernel(
    "attention",
    "dsa_prefill",
    name="triton_dsa_prefill",
    solution="triton",
    features={"sparse_mqa"},
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset(
        {
            format_signature(q=dense_tensor_format(torch.bfloat16)),
            format_signature(q=dense_tensor_format(torch.float8_e4m3fn)),
        }
    ),
    traits={
        "q_len": frozenset({1}),
        "qk_nope_head_dim": frozenset({128, 192, 256, 512}),
        "kv_lora_rank": frozenset({128, 512}),
        "qk_rope_head_dim": frozenset({0, 64}),
        "page_size": frozenset({64}),
        "topk": frozenset({512, 1024, 2048, 2049, 2050, 2051}),
        "has_kv_cache": frozenset({False, True}),
        "has_sparse_kv_cache": frozenset({False, True}),
        "topk_layout": frozenset({"global_slots"}),
        "logit_cap": frozenset({False}),
        "return_lse": frozenset({False, True}),
        "sparse_mqa": frozenset({False, True}),
    },
    priority=Priority.PORTABLE,
)
def triton_dsa_prefill(
    q: torch.Tensor,
    kv_cache: torch.Tensor | None,
    sparse_kv_cache: torch.Tensor | None,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor | None,
    max_seqlen_k: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    page_size: int,
    q_len_per_req: int = 1,
    kv_seq_lens: torch.Tensor | None = None,
    logit_cap: float = 0.0,
    k_scale: float = 1.0,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    enable_pdl: bool = False,
    *,
    sparse_mqa: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    del kv_seq_lens
    return _run_dsa(
        q=q,
        kv_cache=kv_cache,
        packed_kv_cache=sparse_kv_cache,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        k_scale=k_scale,
        out=out,
        return_lse=return_lse,
        enable_pdl=enable_pdl,
        sparse_mqa=sparse_mqa,
    )


@register_kernel(
    "attention",
    "dsa_prefill_dcp_records",
    name="triton_dsa_prefill_dcp_records",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset(
        {
            format_signature(q=dense_tensor_format(torch.bfloat16)),
            format_signature(q=dense_tensor_format(torch.float8_e4m3fn)),
        }
    ),
    traits={
        "qk_nope_head_dim": frozenset({128, 192, 256}),
        "kv_lora_rank": frozenset({128, 512}),
        "qk_rope_head_dim": frozenset({0, 64}),
        "page_size": frozenset({64}),
        "topk": frozenset({512, 1024, 2048, 2049, 2050, 2051}),
        "topk_layout": frozenset({"global_slots"}),
        "logit_cap": frozenset({False}),
        "problem_filter": frozenset(
            {
                traits_problem_filter(
                    triton_dsa_prefill_dcp_records_supported, "tokens", "heads", "topk"
                )
            }
        ),
    },
    priority=Priority.PORTABLE,
)
def triton_dsa_prefill_dcp_records(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    page_size: int,
    logit_cap: float = 0.0,
    k_scale: float = 1.0,
) -> torch.Tensor:
    # Same scale product as _run_dsa, so the kernels see the same FP32 scale.
    return _launch_dsa_dcp_records(
        q.contiguous(),
        kv_cache,
        topk_slots.contiguous(),
        topk_lens.contiguous(),
        softmax_scale=float(softmax_scale) * float(k_scale),
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        config=_PREFILL_RECORDS_CONFIG,
    )


from tokenspeed_kernel.ops.attention.dsa._triton.topk import *  # noqa: E402,F403
from tokenspeed_kernel.ops.attention.dsa._triton.topk import (  # noqa: E402
    _topk_with_padding,
    _triton_dsa_decode_topk_fp8_impl,
    _triton_dsa_prefill_topk_fp8_impl,
)

_BF16_QUERY_TOPK_SIGNATURES = frozenset(
    {
        format_signature(
            q=dense_tensor_format(torch.bfloat16),
            weights=dense_tensor_format(torch.float32),
        ),
        format_signature(
            q=dense_tensor_format(torch.bfloat16),
            weights=dense_tensor_format(torch.bfloat16),
        ),
    }
)
# E4M3 queries only with FP32 weights folding their scales
# (quantize_index_query_weights_pow2), so callers probing for scaled E4M3
# queries with BF16 weights resolve as before.
_TOPK_SIGNATURES = _BF16_QUERY_TOPK_SIGNATURES | {
    format_signature(
        q=dense_tensor_format(torch.float8_e4m3fn),
        weights=dense_tensor_format(torch.float32),
    )
}


@register_kernel(
    "attention",
    "dsa_decode_topk",
    name="triton_dsa_decode_topk_fp8",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=_BF16_QUERY_TOPK_SIGNATURES,
    traits={
        "logits_dtype": frozenset({torch.float32}),
        "head_dim": frozenset({128}),
        "page_size": frozenset({64}),
        "topk": frozenset({512, 1024, 2048}),
        "index_k_format": frozenset({"fp8_scaled"}),
        "index_k_layout": frozenset({"packed", "page_planar"}),
    },
    features={"logical_offsets"},
    priority=Priority.PORTABLE,
)
def triton_dsa_decode_topk_fp8(
    q: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    logits_dtype: torch.dtype,
    page_size: int,
    topk: int,
    softmax_scale: float,
    q_len_per_req: int = 1,
    topk_layout: str = "global_slots",
    block_table_base_offsets: torch.Tensor | None = None,
    index_k_cache: torch.Tensor | None = None,
    q_scales: torch.Tensor | None = None,
    seq_lens_2d: torch.Tensor | None = None,
    plan: object | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _triton_dsa_decode_topk_fp8_impl(
        q=q,
        weights=weights,
        seq_lens=seq_lens,
        block_table=block_table,
        page_size=page_size,
        topk=topk,
        softmax_scale=softmax_scale,
        q_len_per_req=q_len_per_req,
        topk_layout=topk_layout,
        block_table_base_offsets=block_table_base_offsets,
        index_k_cache=index_k_cache,
        q_scales=q_scales,
        seq_lens_2d=seq_lens_2d,
        plan=plan,
        out=out,
        lens_out=lens_out,
    )


# 4- and 8-head indexers (sparse MQA) quantize their queries to E4M3 and fold
# the scales into FP32 weights (quantize_index_query_weights_pow2). Only they
# accept folded queries here: wider indexers keep the BF16 registration above,
# so their models' query precision does not change. One step up the band, it
# serves 4 and 8 heads ahead of that registration, which matches any count.
register_kernel(
    "attention",
    "dsa_decode_topk",
    name="triton_dsa_decode_topk_fp8_narrow",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=_TOPK_SIGNATURES,
    traits={
        "logits_dtype": frozenset({torch.float32}),
        "index_heads": frozenset({4, 8}),
        "head_dim": frozenset({128}),
        "page_size": frozenset({64}),
        "topk": frozenset({512, 1024, 2048}),
        "index_k_format": frozenset({"fp8_scaled"}),
        "index_k_layout": frozenset({"packed", "page_planar"}),
    },
    features={"logical_offsets", "folded_query_weights"},
    priority=Priority.PORTABLE + 1,
)(triton_dsa_decode_topk_fp8)


@register_kernel(
    "attention",
    "dsa_prefill_topk",
    name="triton_dsa_prefill_topk_fp8",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=_TOPK_SIGNATURES,
    traits={
        "logits_dtype": frozenset({torch.float32}),
        "head_dim": frozenset({128}),
        "topk": frozenset({512, 1024, 2048}),
        "index_k_format": frozenset({"fp8_scaled"}),
        "index_k_layout": frozenset({"packed", "page_planar"}),
    },
    priority=Priority.PORTABLE,
)
def triton_dsa_prefill_topk_fp8(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_workspace_slots: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    logits_dtype: torch.dtype,
    topk: int,
    softmax_scale: float,
    index_k_cache: torch.Tensor | None = None,
    page_size: int | None = None,
    q_scales: torch.Tensor | None = None,
    max_logits_bytes: int | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Reads the plane only: the leaf declares no INDEX_K_WORKSPACE_ROWS_FEATURE,
    # so the facade never hands it rows in workspace-row order.
    return _triton_dsa_prefill_topk_fp8_impl(
        q=q,
        weights=weights,
        kv_workspace_slots=kv_workspace_slots,
        row_starts=row_starts,
        row_ends=row_ends,
        topk=topk,
        softmax_scale=softmax_scale,
        index_k_cache=index_k_cache,
        page_size=page_size,
        q_scales=q_scales,
        max_logits_bytes=max_logits_bytes,
        out=out,
        lens_out=lens_out,
    )


def triton_dsa_index_candidates(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    local_page_table: torch.Tensor,
    query_requests: torch.Tensor,
    causal_lens: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    softmax_scale: float,
    initial_tokens: int,
    local_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score owned Index-K pages and return (logical offsets, FP32 scores).

    Page-table positions retain request order; foreign/null pages are -1.
    Query requests and causal lengths have one entry per query, so the same
    contract covers prefill and decode. Invalid candidates have offset -1 and
    score -inf. Forced initial/tail windows use global request positions.
    The caller bounds the query tile to cap logits scratch space.
    """
    from tokenspeed_kernel.ops.attention.dsa._triton.index_candidates import (
        candidate_topk_offsets,
    )
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
        _MAX_GRID_Y_BLOCKS,
        _check_packed_fp8_inputs,
        _dsa_decode_logits_fp8_kernel,
    )

    if initial_tokens < 0 or local_tokens < 0 or initial_tokens + local_tokens > topk:
        raise ValueError("Forced windows must fit in topk")
    if query_requests.shape != (q.shape[0],) or causal_lens.shape != (q.shape[0],):
        raise ValueError("Index candidate rows must match queries")
    if local_page_table.shape[0] == 0 or local_page_table.shape[1] == 0:
        raise ValueError("Index candidates require a nonempty page table")
    valid_requests = (query_requests >= 0) & (
        query_requests < local_page_table.shape[0]
    )
    query_requests = query_requests.clamp(0, local_page_table.shape[0] - 1)
    causal_lens = torch.where(valid_requests, causal_lens, 0)
    q, weights = q.contiguous(), weights.float().contiguous()
    row_bytes, page_stride = _check_packed_fp8_inputs(
        q, index_k_cache, weights, page_size
    )
    width = local_page_table.shape[1] * page_size
    logits = torch.empty((q.shape[0], width), device=q.device, dtype=torch.float32)
    enable_pdl = pdl_enabled()
    key_blocks = triton.cdiv(width, 64)
    for block_base in range(0, key_blocks, _MAX_GRID_Y_BLOCKS):
        grid = (q.shape[0], min(_MAX_GRID_Y_BLOCKS, key_blocks - block_base))
        _dsa_decode_logits_fp8_kernel[grid](
            q,
            index_k_cache.view(torch.float8_e4m3fn),
            index_k_cache.view(torch.int32),
            weights,
            causal_lens,
            local_page_table,
            logits,
            local_page_table.stride(0),
            logits.stride(0),
            query_requests,
            EXPLICIT_ROWS=True,
            INITIAL_TOKENS=initial_tokens,
            LOCAL_TOKENS=local_tokens,
            page_size=page_size,
            row_bytes=row_bytes,
            page_stride_bytes=page_stride,
            max_seq_len=width,
            block_base=block_base,
            num_heads=q.shape[1],
            head_dim=q.shape[2],
            UE8M0=index_k_scale_ue8m0(),
            num_groups=q.shape[2] // 128,
            softmax_scale=softmax_scale,
            q_len_per_req=1,
            BLOCK_N=64,
            BLOCK_D=64,
            ENABLE_PDL=enable_pdl,
            num_warps=4,
            num_stages=1,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    offsets = candidate_topk_offsets(logits, topk).to(torch.int32)
    scores = logits.gather(1, offsets.clamp_min(0).long())
    valid = (offsets >= 0) & (scores > -float("inf"))
    return torch.where(valid, offsets, -1), torch.where(valid, scores, -float("inf"))


@register_kernel(
    "attention",
    "dsa_merge_candidates",
    name="triton_dsa_merge_candidates",
    solution="triton",
    signatures=frozenset(
        format_signature(records=dense_tensor_format(dtype))
        for dtype in (torch.int32, torch.uint8)
    ),
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    priority=Priority.PORTABLE,
)
def triton_dsa_merge_candidates(
    records: torch.Tensor, *, topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return merge_packed_index_candidates(records, topk=topk)


@register_kernel(
    "attention",
    "dsa_index_candidates",
    name="triton_dsa_sharded_index_candidates",
    solution="triton",
    # It widens E4M3 queries without q_scales to BF16, which is exact.
    features={"folded_query_weights"},
    signatures=frozenset(
        format_signature(
            q=dense_tensor_format(q_dtype), weights=dense_tensor_format(w_dtype)
        )
        for q_dtype in (torch.bfloat16, torch.float8_e4m3fn)
        for w_dtype in (torch.bfloat16, torch.float32)
    ),
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    priority=Priority.PORTABLE,
    traits={
        "logits_dtype": frozenset({torch.float32}),
        "index_k_format": frozenset({"fp8_scaled"}),
    },
)
def triton_dsa_sharded_index_candidates(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    local_page_table: torch.Tensor,
    query_requests: torch.Tensor,
    causal_lens: torch.Tensor,
    *,
    logits_dtype: torch.dtype,
    page_size: int,
    topk: int,
    softmax_scale: float,
    initial_tokens: int,
    local_tokens: int,
    q_scales: torch.Tensor | None = None,
    query_group_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    if q_scales is not None:
        # Preserve the former model-side fallback's arithmetic exactly. The
        # native leaf consumes the original FP8 values/scales directly.
        weights = weights.float() * q_scales * float(softmax_scale)
        q = q.to(torch.bfloat16)
        softmax_scale = 1.0
    elif q.dtype == torch.float8_e4m3fn:
        q = q.to(torch.bfloat16)
    elif current_platform().is_nvidia:
        quantized, weights = quantize_index_query_weights(q, weights, softmax_scale)
        q = quantized.to(torch.bfloat16)
        softmax_scale = 1.0
    return triton_dsa_index_candidates(
        q,
        weights,
        index_k_cache,
        local_page_table,
        query_requests,
        causal_lens,
        page_size=page_size,
        topk=topk,
        softmax_scale=softmax_scale,
        initial_tokens=initial_tokens,
        local_tokens=local_tokens,
    )
