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

_FP8_DTYPES = frozenset({torch.float8_e4m3fn, torch.float8_e5m2, torch.float8_e4m3fnuz})
_MLA_DECODE_DTYPES = frozenset({torch.float16, torch.bfloat16}) | _FP8_DTYPES


@triton.jit
def tanh(x):
    return 2 * tl.sigmoid(2 * x) - 1


@triton.jit
def _mla_decode_kernel(
    Q,
    KV_Cache,
    Out,
    LSE,
    page_table,
    cache_seqlens,
    sm_scale,
    stride_qb,
    stride_qq,
    stride_qh,
    stride_kv_page,
    stride_kv_token,
    stride_kv_head,
    stride_ob,
    stride_oq,
    stride_oh,
    stride_lse_b,
    stride_lse_q,
    stride_lse_h,
    # Page-table width follows the batch; runtime so every batch shape
    # shares one binary.
    page_table_stride_b,
    PAGE_SIZE: tl.constexpr,
    # Unused by this kernel; the per-batch longest context must not key its
    # compilation.
    MAX_SEQLEN_K,
    logit_cap: tl.constexpr,
    KV_LORA_RANK: tl.constexpr,
    QK_ROPE_HEAD_DIM: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_LSE: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    NONCAUSAL_BLOCK_SIZE: tl.constexpr,
    Q_LEN: tl.constexpr,
):
    cur_batch = tl.program_id(0).to(tl.int64)
    cur_q = tl.program_id(1).to(tl.int64)
    cur_head = tl.program_id(2).to(tl.int64)

    offs_r = tl.arange(0, BLOCK_R)
    offs_rope = tl.arange(0, BLOCK_ROPE)
    mask_r = offs_r < KV_LORA_RANK
    mask_rope = offs_rope < QK_ROPE_HEAD_DIM

    q_base = cur_batch * stride_qb + cur_q * stride_qq + cur_head * stride_qh
    q_latent = tl.load(Q + q_base + offs_r, mask=mask_r, other=0.0)
    q_rope = tl.load(
        Q + q_base + KV_LORA_RANK + offs_rope,
        mask=mask_rope,
        other=0.0,
    )

    cache_len = tl.load(cache_seqlens + cur_batch).to(tl.int32)
    if NONCAUSAL_BLOCK_SIZE > 1:
        q_cache_len = cache_len
        if WINDOW_LEFT >= 0:
            # Non-causal draft block: every row sees the whole proposal block,
            # while historical context obeys query_position - key_position <= window_left.
            block_position = (
                cur_q.to(tl.int32)
                if Q_LEN > 1
                else (cur_batch.to(tl.int32) % NONCAUSAL_BLOCK_SIZE)
            )
            context_len = cache_len - NONCAUSAL_BLOCK_SIZE
            window_start = tl.maximum(
                0,
                context_len - WINDOW_LEFT + block_position,
            )
            loop_start = (window_start // BLOCK_N) * BLOCK_N
        else:
            window_start = 0
            loop_start = 0
    else:
        # Causal decode or multi-token verify (Q_LEN >= 1): query index cur_q
        # sees prefixes up to cache_len - (Q_LEN - 1 - cur_q).
        q_cache_len = tl.maximum(0, cache_len - (Q_LEN - 1 - cur_q.to(tl.int32)))
        if WINDOW_LEFT >= 0:
            window_start = tl.maximum(0, q_cache_len - 1 - WINDOW_LEFT)
            loop_start = (window_start // BLOCK_N) * BLOCK_N
        else:
            window_start = 0
            loop_start = 0
    offs_n = tl.arange(0, BLOCK_N)
    acc = tl.zeros([BLOCK_R], dtype=tl.float32)
    e_sum = 0.0
    e_max = -float("inf")

    for start_n in tl.range(loop_start, q_cache_len, BLOCK_N, num_stages=2):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        token_offsets = start_n + offs_n
        mask_n = (token_offsets >= window_start) & (token_offsets < q_cache_len)
        page_indices = token_offsets // PAGE_SIZE
        page_offsets = (token_offsets - page_indices * PAGE_SIZE).to(tl.int64)
        physical_pages = tl.load(
            page_table + cur_batch * page_table_stride_b + page_indices.to(tl.int64),
            mask=mask_n,
            other=0,
        ).to(tl.int64)
        cache_base = (
            physical_pages * stride_kv_page
            + page_offsets * stride_kv_token
            + 0 * stride_kv_head
        )

        k_latent = tl.load(
            KV_Cache + cache_base[:, None] + offs_r[None, :],
            mask=mask_n[:, None] & mask_r[None, :],
            other=0.0,
        )
        k_rope = tl.load(
            KV_Cache + cache_base[:, None] + KV_LORA_RANK + offs_rope[None, :],
            mask=mask_n[:, None] & mask_rope[None, :],
            other=0.0,
        )

        qk = tl.sum(k_latent.to(tl.float32) * q_latent[None, :].to(tl.float32), axis=1)
        qk += tl.sum(k_rope.to(tl.float32) * q_rope[None, :].to(tl.float32), axis=1)
        qk *= sm_scale

        if logit_cap > 0:
            qk = logit_cap * tanh(qk / logit_cap)

        qk = tl.where(mask_n, qk, float("-inf"))
        block_max = tl.max(qk, axis=0)
        block_max_fixed = tl.where(block_max == float("-inf"), -1e20, block_max)
        n_e_max = tl.maximum(block_max_fixed, e_max)
        old_scale = tl.exp(e_max - n_e_max)
        p = tl.exp(qk - n_e_max)
        acc = acc * old_scale + tl.sum(p[:, None] * k_latent.to(tl.float32), axis=0)
        e_sum = e_sum * old_scale + tl.sum(p, axis=0)
        e_max = n_e_max

    safe_sum = tl.where(e_sum > 0.0, e_sum, 1.0)
    out_base = cur_batch * stride_ob + cur_q * stride_oq + cur_head * stride_oh
    tl.store(Out + out_base + offs_r, acc / safe_sum, mask=mask_r)

    if HAS_LSE:
        lse = tl.where(e_sum > 0.0, tl.log(e_sum) + e_max, float("-inf"))
        tl.store(
            LSE
            + cur_batch * stride_lse_b
            + cur_q * stride_lse_q
            + cur_head * stride_lse_h,
            lse,
        )


def _normalize_kv_cache(kv_cache: torch.Tensor) -> torch.Tensor:
    if kv_cache.dim() == 3:
        return kv_cache.unsqueeze(2)
    if kv_cache.dim() != 4:
        raise ValueError(f"kv_cache must be 3D or 4D, got {kv_cache.dim()}D")
    if kv_cache.shape[2] == 1:
        return kv_cache
    if kv_cache.shape[1] == 1:
        return kv_cache[:, 0].unsqueeze(2)
    raise ValueError(f"unsupported kv_cache shape {tuple(kv_cache.shape)}")


def _check_decode_args(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    window_left: int,
    noncausal_block_size: int,
) -> torch.Tensor:
    """Validate a decode launch; return the cache as [pages, page, 1, dim]."""
    if q.dim() != 4:
        raise ValueError(
            f"q must have shape [B, q_len, H, R + rope], got {tuple(q.shape)}"
        )
    q_len = int(q.shape[1])
    if q_len < 1:
        raise ValueError(f"q_len must be positive, got {q_len}")
    if q.shape[-1] != kv_lora_rank + qk_rope_head_dim:
        raise ValueError(
            f"q head dim must be {kv_lora_rank + qk_rope_head_dim}, got {q.shape[-1]}"
        )
    if out.shape != q.shape[:-1] + (kv_lora_rank,):
        raise ValueError(
            f"out shape must be {q.shape[:-1] + (kv_lora_rank,)}, "
            f"got {tuple(out.shape)}"
        )
    if q.stride(-1) != 1 or out.stride(-1) != 1:
        raise ValueError("q and out must have contiguous last dimension")
    if lse is not None and lse.shape != q.shape[:-1]:
        raise ValueError(f"lse shape must be {q.shape[:-1]}, got {tuple(lse.shape)}")
    if window_left < -1:
        raise ValueError(f"window_left must be -1 or non-negative, got {window_left}")
    if noncausal_block_size <= 0:
        raise ValueError(
            f"noncausal_block_size must be positive, got {noncausal_block_size}"
        )
    if 0 <= window_left < noncausal_block_size - 1:
        raise ValueError(
            "window_left must cover the complete non-causal block; got "
            f"window_left={window_left}, block_size={noncausal_block_size}"
        )
    if (
        window_left >= 0
        and noncausal_block_size > 1
        and q_len == 1
        and q.shape[0] % noncausal_block_size
    ):
        raise ValueError(
            "sliding MLA decode rows must contain complete non-causal blocks: "
            f"batch={q.shape[0]}, block_size={noncausal_block_size}"
        )
    if noncausal_block_size > 1 and q_len > 1 and q_len != noncausal_block_size:
        raise ValueError(
            f"noncausal_block_size={noncausal_block_size} must match q_len={q_len} "
            "when q_len > 1"
        )

    kv_cache = _normalize_kv_cache(kv_cache)
    if kv_cache.shape[2] != 1:
        raise ValueError(f"MLA kv_cache must have one KV head, got {kv_cache.shape[2]}")
    if kv_cache.shape[-1] != kv_lora_rank + qk_rope_head_dim:
        raise ValueError(
            f"kv_cache head dim must be {kv_lora_rank + qk_rope_head_dim}, "
            f"got {kv_cache.shape[-1]}"
        )
    if kv_cache.stride(-1) != 1:
        raise ValueError("kv_cache must have contiguous last dimension")
    return kv_cache


def mla_decode_fwd(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    out: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_k: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    *,
    logit_cap: float = 0.0,
    lse: torch.Tensor | None = None,
    window_left: int = -1,
    noncausal_block_size: int = 1,
) -> None:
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

    block_n = 16
    block_r = triton.next_power_of_2(kv_lora_rank)
    block_rope = triton.next_power_of_2(qk_rope_head_dim)
    grid = (q.shape[0], q.shape[1], q.shape[2])
    lse_arg = lse if lse is not None else out

    _mla_decode_kernel[grid](
        q,
        kv_cache,
        out,
        lse_arg,
        page_table,
        cache_seqlens,
        softmax_scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse_arg.stride(0),
        lse_arg.stride(1),
        lse_arg.stride(2),
        page_table.stride(0),
        kv_cache.shape[1],
        max_seqlen_k,
        logit_cap=logit_cap,
        KV_LORA_RANK=kv_lora_rank,
        QK_ROPE_HEAD_DIM=qk_rope_head_dim,
        BLOCK_R=block_r,
        BLOCK_ROPE=block_rope,
        BLOCK_N=block_n,
        HAS_LSE=lse is not None,
        WINDOW_LEFT=window_left,
        NONCAUSAL_BLOCK_SIZE=noncausal_block_size,
        Q_LEN=q.shape[1],
        num_warps=8,
        num_stages=2,
    )


def _triton_mla_decode_with_kvcache_impl(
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
    mla_decode_fwd(
        q,
        kv_cache,
        out,
        page_table,
        cache_seqlens,
        max_seqlen_k,
        qk_nope_head_dim,
        kv_lora_rank,
        qk_rope_head_dim,
        softmax_scale,
        logit_cap=logit_cap,
        lse=lse,
        window_left=window_left,
        noncausal_block_size=noncausal_block_size,
    )
    if return_lse:
        return out, lse
    return out
