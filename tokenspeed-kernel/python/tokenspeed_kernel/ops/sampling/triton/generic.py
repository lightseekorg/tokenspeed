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

# TokenSpeed-specific mixed-parameter route.

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling.triton.common import TOP_K_DISABLED

_GENERIC_GUMBEL_BLOCK_SIZE = 2048
_GENERIC_GUMBEL_TOP_K_PAD = 128
_GENERIC_GUMBEL_NUM_ATTEMPTS = 8


@triton.jit
def _gumbel_sample_generic_pool_kernel(
    logits_ptr,
    req_pool_indices_ptr,
    temperature_pool_ptr,
    top_k_pool_ptr,
    top_p_pool_ptr,
    min_p_pool_ptr,
    truncation_pool_ptr,
    seed_pool_ptr,
    offsets_pool_ptr,
    out_ptr,
    logits_row_stride: tl.constexpr,
    vocab_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    NUM_ATTEMPTS: tl.constexpr,
    TOP_K_DISABLED: tl.constexpr,
    NUM_TOKENS_PER_REQ: tl.constexpr,
):
    row = tl.program_id(0)
    req_row = row // NUM_TOKENS_PER_REQ
    spec_pos = row - req_row * NUM_TOKENS_PER_REQ
    pool_idx = tl.load(req_pool_indices_ptr + req_row)
    token_offsets = tl.arange(0, BLOCK_SIZE)
    rank_offsets = tl.arange(0, TOPK_PAD)

    temperature = tl.maximum(
        tl.load(temperature_pool_ptr + pool_idx).to(tl.float32), 1.0e-20
    )
    top_k_raw = tl.load(top_k_pool_ptr + pool_idx)
    top_p = tl.load(top_p_pool_ptr + pool_idx).to(tl.float32)
    seed = tl.load(seed_pool_ptr + pool_idx).to(tl.int64)
    offset = tl.load(offsets_pool_ptr + pool_idx).to(tl.int64) + spec_pos

    # A positive per-slot k means the row already contains normalized logq.
    # Even p=1 can reject a valid tail token if the prefix rounds to total.
    prefiltered = tl.full((), False, tl.int1)
    if truncation_pool_ptr is not None:
        prefiltered = tl.load(truncation_pool_ptr + pool_idx.to(tl.int64) * 2) > 0

    top_k_disabled = top_k_raw == TOP_K_DISABLED
    top_k = tl.minimum(tl.maximum(top_k_raw, 1), TOPK_PAD)
    top_k = tl.minimum(top_k, vocab_size)
    # A block's candidates past the row's top-k never reach the final
    # top-k (each would need top_k better values already kept), so a
    # finite top-k inserts only that many; a disabled one inserts none.
    block_ranks = tl.where(top_k_disabled, 0, top_k)
    min_p = tl.full((), 0.0, tl.float32)
    if min_p_pool_ptr is not None:
        min_p = tl.load(min_p_pool_ptr + pool_idx).to(tl.float32)
    min_p_log_threshold = tl.log(tl.maximum(min_p, 1.0e-20))

    row_max = tl.full((), float("-inf"), tl.float32)
    row_argmax = tl.full((), 2147483647, tl.int32)

    top_vals = tl.full((TOPK_PAD,), float("-inf"), tl.float32)
    top_ids = tl.full((TOPK_PAD,), 2147483647, tl.int32)

    for start in tl.range(0, vocab_size, BLOCK_SIZE, num_stages=3):
        cols = start + token_offsets
        mask = cols < vocab_size
        vals = tl.load(
            logits_ptr + row.to(tl.int64) * logits_row_stride + cols,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        vals = vals / temperature

        block_max = tl.max(vals, axis=0)
        block_argmax = tl.min(tl.where(vals == block_max, cols, 2147483647), axis=0)
        better_max = (block_max > row_max) | (
            (block_max == row_max) & (block_argmax < row_argmax)
        )
        row_max = tl.where(better_max, block_max, row_max)
        row_argmax = tl.where(better_max, block_argmax, row_argmax)

        block_top_vals = tl.topk(vals, TOPK_PAD)
        remaining = vals
        for block_rank in tl.range(0, block_ranks):
            cand_val = tl.max(
                tl.where(rank_offsets == block_rank, block_top_vals, float("-inf")),
                axis=0,
            )
            cand_id = tl.min(
                tl.where(mask & (remaining == cand_val), cols, 2147483647),
                axis=0,
            )

            worst_val = tl.min(top_vals, axis=0)
            worst_id = tl.max(
                tl.where(top_vals == worst_val, top_ids, -1),
                axis=0,
            )
            worst_pos = tl.min(
                tl.where(
                    (top_vals == worst_val) & (top_ids == worst_id),
                    rank_offsets,
                    TOPK_PAD,
                ),
                axis=0,
            )
            better = (cand_val > worst_val) | (
                (cand_val == worst_val) & (cand_id < worst_id)
            )
            replace = (rank_offsets == worst_pos) & better
            top_vals = tl.where(replace, cand_val, top_vals)
            top_ids = tl.where(replace, cand_id, top_ids)
            remaining = tl.where(cols == cand_id, float("-inf"), remaining)

    sorted_vals = tl.full((TOPK_PAD,), float("-inf"), tl.float32)
    sorted_ids = tl.full((TOPK_PAD,), 2147483647, tl.int32)
    work_vals = top_vals
    work_ids = top_ids
    for rank in tl.static_range(0, TOPK_PAD):
        best_val = tl.max(work_vals, axis=0)
        best_id = tl.min(tl.where(work_vals == best_val, work_ids, 2147483647), axis=0)
        active_rank = rank < top_k
        sorted_vals = tl.where(
            (rank_offsets == rank) & active_rank,
            best_val,
            sorted_vals,
        )
        sorted_ids = tl.where(
            (rank_offsets == rank) & active_rank,
            best_id,
            sorted_ids,
        )
        work_vals = tl.where(work_ids == best_id, float("-inf"), work_vals)

    top_max = tl.max(sorted_vals, axis=0)
    top_weights = tl.exp(sorted_vals - top_max)
    top_weights = tl.where(rank_offsets < top_k, top_weights, 0.0)
    top_denom = tl.maximum(tl.sum(top_weights, axis=0), 1.0e-20)
    top_probs = top_weights / top_denom
    top_cumulative_before = tl.cumsum(top_probs) - top_probs
    top_keep = (
        (rank_offsets < top_k)
        & (top_cumulative_before < top_p)
        & (sorted_vals >= top_max + min_p_log_threshold)
    )

    finite_seed = tl.randint(seed, offset)
    finite_rand_offsets = tl.where(top_keep, sorted_ids, 0)
    finite_uniform = tl.maximum(tl.rand(finite_seed, finite_rand_offsets), 1.0e-7)
    finite_gumbel = -tl.log(-tl.log(finite_uniform))
    finite_scores = tl.where(top_keep, sorted_vals + finite_gumbel, float("-inf"))
    finite_score = tl.max(finite_scores, axis=0)
    finite_token = tl.min(
        tl.where(finite_scores == finite_score, sorted_ids, 2147483647),
        axis=0,
    )

    disabled_token = tl.full((), 2147483647, tl.int32)
    disabled_found = tl.full((), 0, tl.int32)
    # The attempts serve only a disabled top-k, and only until one accepts
    # (later ones never take).
    attempts = tl.where(top_k_disabled, NUM_ATTEMPTS, 0)
    attempt = tl.full((), 0, tl.int32)
    while (attempt < attempts) & (disabled_found == 0):
        attempt_seed = tl.randint(seed, offset + attempt)
        best_score = tl.full((), float("-inf"), tl.float32)
        best_id = tl.full((), 2147483647, tl.int32)
        best_logit = tl.full((), float("-inf"), tl.float32)

        for start in tl.range(0, vocab_size, BLOCK_SIZE, num_stages=3):
            cols = start + token_offsets
            mask = cols < vocab_size
            vals = tl.load(
                logits_ptr + row.to(tl.int64) * logits_row_stride + cols,
                mask=mask,
                other=float("-inf"),
            ).to(tl.float32)
            vals = vals / temperature
            uniform = tl.maximum(tl.rand(attempt_seed, cols), 1.0e-7)
            gumbel = -tl.log(-tl.log(uniform))
            scores = tl.where(mask, vals + gumbel, float("-inf"))
            block_score = tl.max(scores, axis=0)
            block_id = tl.min(tl.where(scores == block_score, cols, 2147483647), axis=0)
            block_logit = tl.max(
                tl.where(cols == block_id, vals, float("-inf")), axis=0
            )
            better = (block_score > best_score) | (
                (block_score == best_score) & (block_id < best_id)
            )
            best_score = tl.where(better, block_score, best_score)
            best_id = tl.where(better, block_id, best_id)
            best_logit = tl.where(better, block_logit, best_logit)

        total = tl.full((), 0.0, tl.float32)
        before = tl.full((), 0.0, tl.float32)
        for start in tl.range(0, vocab_size, BLOCK_SIZE, num_stages=3):
            cols = start + token_offsets
            mask = cols < vocab_size
            vals = tl.load(
                logits_ptr + row.to(tl.int64) * logits_row_stride + cols,
                mask=mask,
                other=float("-inf"),
            ).to(tl.float32)
            vals = vals / temperature
            weights = tl.exp(vals - row_max)
            weights = tl.where(mask, weights, 0.0)
            total += tl.sum(weights, axis=0)
            before_mask = (vals > best_logit) | (
                (vals == best_logit) & (cols < best_id)
            )
            before += tl.sum(tl.where(mask & before_mask, weights, 0.0), axis=0)

        min_p_accept = best_logit >= row_max + min_p_log_threshold
        accepted = (prefiltered | (before < (top_p * total))) & min_p_accept
        take = accepted
        disabled_token = tl.where(take, best_id, disabled_token)
        disabled_found = tl.where(accepted, 1, disabled_found)
        attempt += 1

    disabled_token = tl.where(disabled_found != 0, disabled_token, row_argmax)
    token = tl.where(top_k_disabled, disabled_token, finite_token)
    tl.store(out_ptr + row, token)


def gumbel_sample_from_pools_generic(
    logits: torch.Tensor,
    req_pool_indices: torch.Tensor,
    temperature_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    top_p_pool: torch.Tensor,
    seed_pool: torch.Tensor,
    offsets_pool: torch.Tensor,
    out: torch.Tensor,
    *,
    min_p_pool: torch.Tensor | None = None,
    truncation_pool: torch.Tensor | None = None,
    num_tokens_per_req: int = 1,
) -> torch.Tensor:
    """Graph-safe Gumbel sampler for mixed top-k/top-p rows.

    Optional truncation_pool contains contiguous FP32 [k, p] pairs indexed
    by request slot on the logits device. A positive k marks a prefiltered
    row: logits must already hold normalized log probabilities with -inf
    outside the retained support. Ordinary and padding slots use k = 0.
    """
    if logits.ndim != 2:
        raise ValueError(f"gumbel_sample_from_pools_generic expects 2D logits")
    if logits.device.type != "cuda":
        raise ValueError("gumbel_sample_from_pools_generic requires CUDA logits")
    if logits.stride(-1) != 1:
        raise ValueError(
            "gumbel_sample_from_pools_generic requires stride-1 vocab dimension, "
            f"got stride={logits.stride()}"
        )
    rows, vocab_size = logits.shape
    if vocab_size <= 0:
        raise ValueError("gumbel_sample_from_pools_generic requires non-empty vocab")
    if num_tokens_per_req <= 0:
        raise ValueError("num_tokens_per_req must be positive")
    if rows % num_tokens_per_req != 0:
        raise ValueError(
            "logits rows must be divisible by num_tokens_per_req, "
            f"got rows={rows}, num_tokens_per_req={num_tokens_per_req}"
        )
    request_rows = rows // num_tokens_per_req
    if req_pool_indices.shape[0] != request_rows:
        raise ValueError(
            "req_pool_indices length must match request rows, "
            f"got {req_pool_indices.shape[0]} and {request_rows}"
        )
    if req_pool_indices.dtype != torch.int32:
        raise ValueError(
            f"req_pool_indices must be int32, got {req_pool_indices.dtype}"
        )
    if top_k_pool.dtype != torch.int32:
        raise ValueError(f"top_k_pool must be int32, got {top_k_pool.dtype}")
    if seed_pool.dtype != torch.int64:
        raise ValueError(f"seed_pool must be int64, got {seed_pool.dtype}")
    if out.dtype != torch.int32:
        raise ValueError(f"out must be int32, got {out.dtype}")
    if out.shape[0] < rows:
        raise ValueError(f"out is too small: {out.shape[0]} < {rows}")
    if truncation_pool is not None:
        if truncation_pool.device != logits.device:
            raise ValueError("truncation_pool must be on the logits device")
        if truncation_pool.dtype != torch.float32:
            raise ValueError("truncation_pool must be float32")
        if truncation_pool.shape != (top_k_pool.shape[0], 2):
            raise ValueError("truncation_pool must have shape [pool_size, 2]")
        if not truncation_pool.is_contiguous():
            raise ValueError("truncation_pool must be contiguous")
    if min_p_pool is not None:
        if min_p_pool.device.type != "cuda":
            raise ValueError("min_p_pool must be CUDA")
        if min_p_pool.ndim != 1:
            raise ValueError(f"min_p_pool must be 1D, got {min_p_pool.ndim}D")
    if rows == 0:
        return out[:0]

    _gumbel_sample_generic_pool_kernel[(rows,)](
        logits,
        req_pool_indices,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        min_p_pool,
        truncation_pool,
        seed_pool,
        offsets_pool,
        out,
        logits_row_stride=logits.stride(0),
        vocab_size=vocab_size,
        BLOCK_SIZE=_GENERIC_GUMBEL_BLOCK_SIZE,
        TOPK_PAD=_GENERIC_GUMBEL_TOP_K_PAD,
        NUM_ATTEMPTS=_GENERIC_GUMBEL_NUM_ATTEMPTS,
        TOP_K_DISABLED=TOP_K_DISABLED,
        NUM_TOKENS_PER_REQ=num_tokens_per_req,
        num_warps=8,
        num_stages=3,
    )
    return out[:rows]
