# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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

# TokenSpeed-owned penalty, logit-bias, and count kernels.

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton


# Mixed batches place the candidate window immediately after the prefill tokens.
@triton.jit(do_not_specialize_on_alignment=["candidates_ptr"])
def _apply_penalties_logit_bias_inplace_kernel(
    logits_ptr,
    req_pool_indices_ptr,
    counts_ptr,
    logit_bias_ptr,
    freq_pen_pool_ptr,
    pres_pen_pool_ptr,
    rep_pen_pool_ptr,
    prompt_mask_ptr,
    candidates_ptr,
    candidate_row_stride,
    candidate_col_stride,
    vocab_size: tl.constexpr,
    logits_row_stride: tl.constexpr,
    counts_row_stride: tl.constexpr,
    bias_row_stride: tl.constexpr,
    prompt_mask_row_stride: tl.constexpr,
    prompt_mask_col_stride: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_TOKENS_PER_REQ: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    req_row = row // NUM_TOKENS_PER_REQ
    pool_idx = tl.load(req_pool_indices_ptr + req_row).to(tl.int64)
    cols = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < vocab_size

    logits_offsets = row.to(tl.int64) * logits_row_stride + cols
    state_offsets = pool_idx * counts_row_stride + cols
    bias_offsets = pool_idx * bias_row_stride + cols

    vals = tl.load(logits_ptr + logits_offsets, mask=mask, other=0.0).to(tl.float32)
    counts = tl.load(counts_ptr + state_offsets, mask=mask, other=0)

    rep = tl.load(rep_pen_pool_ptr + pool_idx).to(tl.float32)
    freq = tl.load(freq_pen_pool_ptr + pool_idx).to(tl.float32)
    presence = tl.load(pres_pen_pool_ptr + pool_idx).to(tl.float32)

    # Elide the candidate pointer at compile time for ordinary sampling.
    if candidates_ptr is not None and NUM_TOKENS_PER_REQ > 1:  # noqa: SIM102
        if freq != 0.0 or presence != 0.0 or rep != 1.0:
            # Column zero anchors the window. Row j predicts after drafts 1..j.
            chain = candidates_ptr + req_row.to(tl.int64) * candidate_row_stride
            for j in range(1, row % NUM_TOKENS_PER_REQ + 1):
                token = tl.load(chain + j.to(tl.int64) * candidate_col_stride)
                counts += (cols == token).to(tl.int32)

    counts = counts.to(tl.float32)
    active = counts > 0.0
    repeated = active
    # repetition_penalty also covers the prompt; frequency and presence do not.
    if prompt_mask_ptr is not None:  # noqa: SIM102
        if rep != 1.0:
            words = tl.load(
                prompt_mask_ptr
                + pool_idx * prompt_mask_row_stride
                + (cols // 32) * prompt_mask_col_stride,
                mask=mask,
                other=0,
            )
            repeated = repeated | (((words >> (cols % 32)) & 1) != 0)
    rep_vals = tl.where(vals > 0.0, vals / rep, vals * rep)
    vals = tl.where(repeated, rep_vals, vals)
    vals = vals - freq * counts - presence * active.to(tl.float32)
    vals += tl.load(logit_bias_ptr + bias_offsets, mask=mask, other=0.0).to(tl.float32)

    tl.store(logits_ptr + logits_offsets, vals, mask=mask)


def apply_penalties_logit_bias_inplace(
    logits: torch.Tensor,
    req_pool_indices: torch.Tensor,
    counts: torch.Tensor,
    logit_bias: torch.Tensor,
    freq_pen_pool: torch.Tensor,
    pres_pen_pool: torch.Tensor,
    rep_pen_pool: torch.Tensor,
    *,
    num_tokens_per_req: int = 1,
    candidates: torch.Tensor | None = None,
    prompt_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply penalties and bias in-place, optionally including each row's draft prefix.

    ``prompt_mask`` (int32 ``[pool, ceil(vocab / 32)]``, see
    ``set_prompt_mask_bits``) marks each request's prompt tokens: the
    repetition penalty covers them as well as the counted tokens.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D, got {logits.ndim}D")
    if counts.ndim != 2 or logit_bias.ndim != 2:
        raise ValueError("counts and logit_bias must be 2D")
    if logits.device.type != "cuda":
        raise ValueError("apply_penalties_logit_bias_inplace requires CUDA logits")
    if logits.stride(-1) != 1:
        raise ValueError(
            "apply_penalties_logit_bias_inplace requires stride-1 vocab dimension, "
            f"got stride={logits.stride()}"
        )
    if req_pool_indices.dtype != torch.int32:
        raise ValueError(
            f"req_pool_indices must be int32, got {req_pool_indices.dtype}"
        )
    if counts.dtype != torch.int32:
        raise ValueError(f"counts must be int32, got {counts.dtype}")
    if num_tokens_per_req <= 0:
        raise ValueError("num_tokens_per_req must be positive")

    rows, vocab_size = logits.shape
    if rows % num_tokens_per_req != 0:
        raise ValueError(
            "logits rows must be divisible by num_tokens_per_req, "
            f"got rows={rows}, num_tokens_per_req={num_tokens_per_req}"
        )
    request_rows = rows // num_tokens_per_req
    if candidates is not None and (
        candidates.shape != (request_rows, num_tokens_per_req)
        or candidates.device != logits.device
        or candidates.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            "candidates must be integer token IDs shaped [requests, width] on the logits device"
        )
    if req_pool_indices.shape[0] != request_rows:
        raise ValueError(
            "req_pool_indices length must match request rows, "
            f"got {req_pool_indices.shape[0]} and {request_rows}"
        )
    if counts.shape[1] < vocab_size or logit_bias.shape[1] < vocab_size:
        raise ValueError(
            "counts/logit_bias vocab dimension must cover logits vocab, "
            f"got counts={counts.shape}, logit_bias={logit_bias.shape}, logits={logits.shape}"
        )
    if prompt_mask is not None and (
        prompt_mask.dtype != torch.int32
        or prompt_mask.ndim != 2
        or prompt_mask.shape[1] < triton.cdiv(vocab_size, 32)
    ):
        raise ValueError(
            "prompt_mask must be int32 [pool, ceil(vocab / 32)], "
            f"got {prompt_mask.dtype} {tuple(prompt_mask.shape)}"
        )
    if rows == 0:
        return logits

    num_blocks = triton.cdiv(vocab_size, 1024)
    _apply_penalties_logit_bias_inplace_kernel[(rows, num_blocks)](
        logits,
        req_pool_indices,
        counts,
        logit_bias,
        freq_pen_pool,
        pres_pen_pool,
        rep_pen_pool,
        prompt_mask,
        candidates,
        candidate_row_stride=candidates.stride(0) if candidates is not None else 0,
        candidate_col_stride=candidates.stride(1) if candidates is not None else 0,
        vocab_size=vocab_size,
        logits_row_stride=logits.stride(0),
        counts_row_stride=counts.stride(0),
        bias_row_stride=logit_bias.stride(0),
        prompt_mask_row_stride=prompt_mask.stride(0) if prompt_mask is not None else 0,
        prompt_mask_col_stride=prompt_mask.stride(1) if prompt_mask is not None else 0,
        BLOCK_SIZE=1024,
        NUM_TOKENS_PER_REQ=num_tokens_per_req,
        num_warps=4,
        num_stages=3,
    )
    return logits


@triton.jit
def _accumulate_counts_inplace_kernel(
    counts_ptr,
    pool_idx_ptr,
    tokens_ptr,
    weights_ptr,
    # Per-step token count; runtime so every batch shape shares one binary.
    total,
    counts_row_stride: tl.constexpr,
    counts_col_stride: tl.constexpr,
    pool_idx_stride: tl.constexpr,
    tokens_stride: tl.constexpr,
    weights_stride: tl.constexpr,
    vocab_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    weights = tl.load(weights_ptr + offs * weights_stride, mask=mask, other=0).to(
        tl.int32
    )
    pool_idx = tl.load(pool_idx_ptr + offs * pool_idx_stride, mask=mask, other=0).to(
        tl.int64
    )
    tokens = tl.load(tokens_ptr + offs * tokens_stride, mask=mask, other=0).to(tl.int64)
    valid = mask & (weights != 0) & (tokens >= 0) & (tokens < vocab_size)
    tl.atomic_add(
        counts_ptr + pool_idx * counts_row_stride + tokens * counts_col_stride,
        weights,
        sem="relaxed",
        mask=valid,
    )


def accumulate_counts_inplace(
    counts: torch.Tensor,
    pool_idx: torch.Tensor,
    tokens: torch.Tensor,
    weights: torch.Tensor,
) -> None:
    """Graph-safe ``counts[pool_idx, tokens] += weights``."""
    if counts.ndim != 2:
        raise ValueError(f"counts must be 2D, got {counts.ndim}D")
    if counts.device.type != "cuda":
        raise ValueError("accumulate_counts_inplace requires CUDA counts")
    if counts.dtype != torch.int32:
        raise ValueError(f"counts must be int32, got {counts.dtype}")
    if pool_idx.dtype != torch.int32:
        raise ValueError(f"pool_idx must be int32, got {pool_idx.dtype}")
    if weights.dtype != torch.int32:
        raise ValueError(f"weights must be int32, got {weights.dtype}")
    if tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"tokens must be int32 or int64, got {tokens.dtype}")
    total = int(tokens.numel())
    if pool_idx.numel() != total or weights.numel() != total:
        raise ValueError(
            "pool_idx, tokens, and weights must have the same number of elements"
        )
    if total == 0:
        return

    pool_idx = pool_idx.reshape(-1)
    tokens = tokens.reshape(-1)
    weights = weights.reshape(-1)
    _accumulate_counts_inplace_kernel[(triton.cdiv(total, 256),)](
        counts,
        pool_idx,
        tokens,
        weights,
        total=total,
        counts_row_stride=counts.stride(0),
        counts_col_stride=counts.stride(1),
        pool_idx_stride=pool_idx.stride(0),
        tokens_stride=tokens.stride(0),
        weights_stride=weights.stride(0),
        vocab_size=counts.shape[1],
        BLOCK_SIZE=256,
        num_warps=4,
    )


# Token counts vary per step: keep them out of the compile key.
@triton.jit(do_not_specialize=["total"])
def _set_prompt_mask_bits_kernel(
    mask_ptr,
    slots_ptr,
    tokens_ptr,
    total,
    slots_stride,
    tokens_stride,
    mask_row_stride: tl.constexpr,
    mask_col_stride: tl.constexpr,
    vocab_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < total
    offs = offs.to(tl.int64)
    slots = tl.load(slots_ptr + offs * slots_stride, mask=valid, other=0).to(tl.int64)
    tokens = tl.load(tokens_ptr + offs * tokens_stride, mask=valid, other=-1).to(
        tl.int64
    )
    valid = valid & (tokens >= 0) & (tokens < vocab_size)
    bits = (tl.full(tokens.shape, 1, tl.int32) << (tokens % 32).to(tl.int32)).to(
        tl.int32
    )
    tl.atomic_or(
        mask_ptr + slots * mask_row_stride + (tokens // 32) * mask_col_stride,
        bits,
        sem="relaxed",
        mask=valid,
    )


def set_prompt_mask_bits(
    prompt_mask: torch.Tensor,
    slots: torch.Tensor,
    tokens: torch.Tensor,
    vocab_size: int,
) -> None:
    """Mark ``tokens[i]`` as a prompt token of pool row ``slots[i]``.

    ``prompt_mask`` is int32 ``[pool, ceil(vocab_size / 32)]``, one bit per
    token id. Ids outside ``[0, vocab_size)`` are skipped.
    """
    if (
        prompt_mask.dtype != torch.int32
        or prompt_mask.ndim != 2
        or prompt_mask.shape[1] < triton.cdiv(vocab_size, 32)
    ):
        raise ValueError(
            "prompt_mask must be int32 [pool, ceil(vocab_size / 32)], "
            f"got {prompt_mask.dtype} {tuple(prompt_mask.shape)}"
        )
    if slots.shape != tokens.shape or slots.ndim != 1:
        raise ValueError("slots and tokens must be 1D and the same length")
    total = int(tokens.numel())
    if total == 0:
        return
    _set_prompt_mask_bits_kernel[(triton.cdiv(total, 1024),)](
        prompt_mask,
        slots,
        tokens,
        total,
        slots.stride(0),
        tokens.stride(0),
        mask_row_stride=prompt_mask.stride(0),
        mask_col_stride=prompt_mask.stride(1),
        vocab_size=vocab_size,
        BLOCK_SIZE=1024,
        num_warps=4,
    )
