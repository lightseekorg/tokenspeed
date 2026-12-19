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

"""Packed CSR top-k/top-p rejection-sampling verify kernels.

This module intentionally stays separate from ``topk_topp.py`` rather than
adding CSR branches to the native kernels. Keeping packed kernels isolated
preserves native Triton compilation specialization, register pressure, and
dispatch latency when ``--enable-adaptive-verify`` is disabled. Shared Philox
constants (``COIN_OFFSET_SALT``) are imported directly from ``rejection.py``
to avoid stream drift, and uniform-layout parity is covered by
``tokenspeed-kernel/test/ops/test_packed_triton_parity.py``.
"""

# TokenSpeed uses Qrita-style candidate/pivot ideas for candidate-space Gumbel-Max
# without mutating logits in place.

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling.triton.packed_common import (
    check_draft_q_inputs,
    verify_row_coordinates,
)
from tokenspeed_kernel.ops.sampling.triton.rejection import COIN_OFFSET_SALT


@triton.jit
def _unpack_top_k_candidates(top_packed, vocab_size: tl.constexpr):
    # uint64 key: ordered float bits in the high part, inverted ID in low 31 bits.
    # Larger keys rank higher logits first, then lower token IDs for ties.
    # Recover the ID as (2**31 - 1) minus the low 31 bits.
    top_ids = (2147483647 - (top_packed & 2147483647).to(tl.uint32)).to(tl.int32)
    # IDs beyond the vocabulary come from padding, not valid candidates.
    top_valid = top_ids < vocab_size
    # Remove the ID field to recover the ordered float bits.
    top_ordered_bits = (top_packed >> 31).to(tl.uint32)
    top_sign = top_ordered_bits & 0x80000000
    # A set high bit means the original sign bit was clear: undo its flip.
    # Otherwise, undo the bitwise NOT used when the original sign bit was set.
    top_bits = tl.where(
        top_sign != 0,
        top_ordered_bits ^ 0x80000000,
        ~top_ordered_bits,
    )
    # Reinterpret the restored bits as FP32, then mask invalid candidates.
    top_vals = top_bits.to(tl.float32, bitcast=True)
    top_vals = tl.where(top_valid, top_vals, float("-inf"))
    top_ids = tl.where(top_valid, top_ids, 2147483647)
    return top_vals, top_ids


@triton.jit
def _top_k_top_p_candidates_stage1_kernel(
    logits_ptr,
    req_pool_indices_ptr,
    top_k_pool_ptr,
    candidate_ids_ptr,
    candidate_logits_ptr,
    logits_row_stride: tl.constexpr,
    candidate_row_stride: tl.constexpr,
    vocab_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    NUM_TOKENS_PER_REQ: tl.constexpr,
    row_owners=None,
    query_start_loc=None,
):
    row = tl.program_id(0)
    block_idx = tl.program_id(1)
    token_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = token_offsets < vocab_size

    vals = tl.load(
        logits_ptr + row.to(tl.int64) * logits_row_stride + token_offsets,
        mask=mask,
        other=float("-inf"),
    ).to(tl.float32)
    req_row, _, _, live = verify_row_coordinates(
        row, row_owners, query_start_loc, NUM_TOKENS_PER_REQ
    )
    if not live:
        return
    pool_idx = tl.load(req_pool_indices_ptr + req_row)
    top_k = tl.load(top_k_pool_ptr + pool_idx)

    # Reinterpret logits as bits. Invert bits when the sign bit is set,
    # otherwise flip the sign bit, so unsigned keys follow logit order.
    bits = vals.to(tl.uint32, bitcast=True)
    sign = bits & 0x80000000
    ordered_bits = tl.where(sign != 0, ~bits, bits ^ 0x80000000)
    # Zero the ordered bits for vocabulary padding so it sorts last.
    ordered_bits = tl.where(mask, ordered_bits, 0)
    # Invert the token ID in the low 31 bits so lower IDs win tied logits.
    stable_id_key = (2147483647 - token_offsets).to(tl.uint32)
    # Pack both fields into uint64: ordered float bits above the ID field.
    packed = (ordered_bits.to(tl.uint64) << 31) | stable_id_key.to(tl.uint64)

    out_base = row.to(tl.int64) * candidate_row_stride + block_idx * TOPK_PAD
    # The sort stays in the first branch: on gfx950, placing it second made
    # the sort about 2 us slower at small batches.
    if top_k > 1:
        top_vals, top_ids = _unpack_top_k_candidates(
            tl.topk(packed, TOPK_PAD), vocab_size
        )
        rank_offsets = tl.arange(0, TOPK_PAD)
        tl.store(candidate_logits_ptr + out_base + rank_offsets, top_vals)
        tl.store(candidate_ids_ptr + out_base + rank_offsets, top_ids)
    else:
        # Stage 2 reads only the first rank of each block for greedy rows, so
        # the block maximum replaces the sort. It is the sort's first element:
        # the packed key orders by logit, then by lowest token id.
        best_val, best_id = _unpack_top_k_candidates(tl.max(packed, axis=0), vocab_size)
        tl.store(candidate_logits_ptr + out_base, best_val)
        tl.store(candidate_ids_ptr + out_base, best_id)


@triton.jit
def _merge_top_k_candidates(
    candidate_ids_ptr,
    candidate_logits_ptr,
    row,
    top_k,
    candidate_row_stride: tl.constexpr,
    num_blocks: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    NUM_BLOCKS_PAD: tl.constexpr,
):
    """A row's best ``min(top_k, TOPK_PAD)`` (logits, ids) from the stage-1
    per-block lists, sorted by logit then lowest id; ``-inf`` and int32 max
    past them."""
    rank_offsets = tl.arange(0, TOPK_PAD)
    block_offsets = tl.arange(0, NUM_BLOCKS_PAD)
    block_mask = block_offsets < num_blocks
    block_cursors = tl.full((NUM_BLOCKS_PAD,), 0, tl.int32)
    top_logits = tl.full((TOPK_PAD,), float("-inf"), tl.float32)
    top_ids = tl.full((TOPK_PAD,), 2147483647, tl.int32)

    if num_blocks == 1:
        # One sorted list (a vocabulary of one block, or candidates merged
        # across vocab shards): the merge that follows would copy its first
        # min(top_k, TOPK_PAD) entries, so load them in one step.
        in_list = rank_offsets < tl.minimum(top_k, TOPK_PAD)
        top_logits = tl.load(
            candidate_logits_ptr
            + row.to(tl.int64) * candidate_row_stride
            + rank_offsets,
            mask=in_list,
            other=float("-inf"),
        ).to(tl.float32)
        top_ids = tl.load(
            candidate_ids_ptr + row.to(tl.int64) * candidate_row_stride + rank_offsets,
            mask=in_list,
            other=2147483647,
        )
    else:
        # Stage 1 writes a sorted top-K list per vocab block. Merge those
        # per-block lists directly instead of repeatedly scanning the full
        # candidate scratch. Ranks at or past the row's top_k are never kept,
        # so the merge stops there.
        for rank in tl.range(0, tl.minimum(top_k, TOPK_PAD)):
            pos = block_offsets * TOPK_PAD + block_cursors
            active_blocks = block_mask & (block_cursors < TOPK_PAD)
            head_logits = tl.load(
                candidate_logits_ptr + row.to(tl.int64) * candidate_row_stride + pos,
                mask=active_blocks,
                other=float("-inf"),
            ).to(tl.float32)
            head_ids = tl.load(
                candidate_ids_ptr + row.to(tl.int64) * candidate_row_stride + pos,
                mask=active_blocks,
                other=2147483647,
            )

            best_logit = tl.max(head_logits, axis=0)
            best_id = tl.min(
                tl.where(head_logits == best_logit, head_ids, 2147483647), axis=0
            )
            best_block = tl.min(
                tl.where(
                    (head_logits == best_logit) & (head_ids == best_id),
                    block_offsets,
                    2147483647,
                ),
                axis=0,
            )

            top_logits = tl.where(rank_offsets == rank, best_logit, top_logits)
            top_ids = tl.where(rank_offsets == rank, best_id, top_ids)
            block_cursors += tl.where(block_offsets == best_block, 1, 0)

    return top_logits, top_ids


@triton.jit
def _top_k_top_p_gumbel_stage2_kernel(
    candidate_ids_ptr,
    candidate_logits_ptr,
    req_pool_indices_ptr,
    temperature_pool_ptr,
    top_k_pool_ptr,
    top_p_pool_ptr,
    min_p_pool_ptr,
    seed_pool_ptr,
    offsets_pool_ptr,
    out_ptr,
    row_accept_ptr,
    verify_candidates_ptr,
    slot_ptr,
    pos_ptr,
    q_ptr,
    q_ids_ptr,
    candidate_row_stride: tl.constexpr,
    num_blocks: tl.constexpr,
    vocab_size: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    NUM_BLOCKS_PAD: tl.constexpr,
    NUM_TOKENS_PER_REQ: tl.constexpr,
    HAS_DRAFT_Q: tl.constexpr,
    verify_candidates_row_stride: tl.constexpr,
    verify_candidates_col_stride: tl.constexpr,
    slot_pool_stride: tl.constexpr,
    q_pool_stride: tl.constexpr,
    q_slot_stride: tl.constexpr,
    NUM_CANDIDATES: tl.constexpr,
    K_PAD: tl.constexpr,
    COIN_SALT: tl.constexpr,
    row_owners=None,
    query_start_loc=None,
):
    row = tl.program_id(0)
    req_row, spec_pos, draft_row, live = verify_row_coordinates(
        row, row_owners, query_start_loc, NUM_TOKENS_PER_REQ
    )
    if not live:
        return
    pool_idx = tl.load(req_pool_indices_ptr + req_row)

    temperature = tl.maximum(
        tl.load(temperature_pool_ptr + pool_idx).to(tl.float32), 1.0e-20
    )
    top_k = tl.load(top_k_pool_ptr + pool_idx)
    top_k = tl.minimum(tl.maximum(top_k, 1), vocab_size)
    top_p = tl.load(top_p_pool_ptr + pool_idx).to(tl.float32)
    min_p_log_threshold = tl.full((), float("-inf"), tl.float32)
    if min_p_pool_ptr is not None:
        min_p = tl.load(min_p_pool_ptr + pool_idx).to(tl.float32)
        min_p_log_threshold = tl.log(tl.maximum(min_p, 1.0e-20))

    seed = tl.load(seed_pool_ptr + pool_idx).to(tl.int64)
    offset = tl.load(offsets_pool_ptr + pool_idx).to(tl.int64) + spec_pos
    gumbel_seed = tl.randint(seed, offset)

    rank_offsets = tl.arange(0, TOPK_PAD)
    top_logits, top_ids = _merge_top_k_candidates(
        candidate_ids_ptr,
        candidate_logits_ptr,
        row,
        top_k,
        candidate_row_stride,
        num_blocks,
        TOPK_PAD,
        NUM_BLOCKS_PAD,
    )

    scaled_logits = top_logits / temperature
    max_logit = tl.max(scaled_logits, axis=0)
    weights = tl.exp(scaled_logits - max_logit)
    denom = tl.maximum(tl.sum(weights, axis=0), 1.0e-20)
    probs = weights / denom

    cumulative_before = tl.cumsum(probs) - probs
    keep = (
        (rank_offsets < top_k)
        & (cumulative_before < top_p)
        & (scaled_logits >= max_logit + min_p_log_threshold)
    )

    rand_offsets = tl.where(keep, top_ids, 0)
    uniform = tl.maximum(tl.rand(gumbel_seed, rand_offsets), 1.0e-7)
    gumbel = -tl.log(-tl.log(uniform))
    scores = tl.where(keep, scaled_logits + gumbel, float("-inf"))

    max_score = tl.max(scores, axis=0)
    token_id = tl.min(tl.where(scores == max_score, top_ids, 2147483647), axis=0)
    if HAS_DRAFT_Q:
        token_id, accept = _top_k_top_p_rejection_verify(
            token_id,
            gumbel,
            keep,
            scaled_logits,
            max_logit,
            top_ids,
            top_k,
            req_row,
            spec_pos,
            pool_idx,
            seed,
            offset,
            verify_candidates_ptr,
            slot_ptr,
            pos_ptr,
            q_ptr,
            q_ids_ptr,
            verify_candidates_row_stride,
            verify_candidates_col_stride,
            slot_pool_stride,
            q_pool_stride,
            q_slot_stride,
            draft_row,
            NUM_CANDIDATES,
            K_PAD,
            COIN_SALT,
            vocab_size,
        )
        tl.store(row_accept_ptr + row, accept.to(tl.int32))
    tl.store(out_ptr + row, token_id)


@triton.jit
def _top_k_top_p_rejection_verify(
    plain_token,
    gumbel,
    keep,
    scaled_logits,
    max_logit,
    top_ids,
    top_k,
    req_row,
    spec_pos,
    pool_idx,
    seed,
    offset,
    verify_candidates_ptr,
    slot_ptr,
    pos_ptr,
    q_ptr,
    q_ids_ptr,
    verify_candidates_row_stride: tl.constexpr,
    verify_candidates_col_stride: tl.constexpr,
    slot_pool_stride: tl.constexpr,
    q_pool_stride: tl.constexpr,
    q_slot_stride: tl.constexpr,
    draft_row,
    NUM_CANDIDATES: tl.constexpr,
    K_PAD: tl.constexpr,
    COIN_SALT: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
):
    """Rejection-sampling verify of one row over its sorted top-k support.

    The target distribution is the softmax over the kept tokens (after the
    top-p and min-p cuts), normalized by the kept set's own sum. Returns
    ``(token, accept)``: the token the row emits when the chain stops there,
    and whether it accepts its draft. Greedy rows and rows without a recorded
    q keep the plain draw and accept the draft when it equals that draw.
    """
    draft = tl.load(
        verify_candidates_ptr
        + req_row * verify_candidates_row_stride
        + (spec_pos + 1) * verify_candidates_col_stride,
        mask=draft_row,
        other=-1,
    )
    node = pool_idx.to(tl.int64) * slot_pool_stride + spec_pos + 1
    slot = tl.load(slot_ptr + node, mask=draft_row, other=-1)
    draft_lane = tl.load(pos_ptr + node, mask=draft_row, other=-1)
    has_q = (slot >= 0) & (top_k != 1)

    kept_weights = tl.where(keep, tl.exp(scaled_logits - max_logit), 0.0)
    lse = max_logit + tl.log(tl.sum(kept_weights, axis=0))
    kept_p = tl.where(keep, tl.exp(scaled_logits - lse), 0.0)

    lanes = tl.arange(0, K_PAD)
    lane_ok = (lanes < NUM_CANDIDATES) & has_q
    q_base = (
        pool_idx.to(tl.int64) * q_pool_stride
        + tl.maximum(slot, 0).to(tl.int64) * q_slot_stride
    )
    q = tl.load(q_ptr + q_base + lanes, mask=lane_ok, other=0.0)
    q_ids = tl.load(q_ids_ptr + q_base + lanes, mask=lane_ok, other=-1)
    # q of each support entry; 0 off the candidate list.
    match = (top_ids[:, None] == q_ids[None, :]) & lane_ok[None, :]
    support_q = tl.max(tl.where(match, q[None, :], 0.0), axis=1)
    support_is_candidate = tl.max(match.to(tl.int32), axis=1) > 0

    # The draft must be a vocabulary token sitting at its recorded lane;
    # otherwise it did not come from this q and the row falls back to the
    # target-only rule below.
    is_draft = lane_ok & (lanes == draft_lane) & (q_ids == draft)
    in_vocab = (draft >= 0) & (draft < VOCAB_SIZE)
    has_q = has_q & in_vocab & (tl.max(is_draft.to(tl.int32), axis=0) > 0)
    q_draft = tl.max(tl.where(is_draft, q, 0.0), axis=0)
    p_draft = tl.max(tl.where(keep & (top_ids == draft), kept_p, 0.0), axis=0)
    coin = tl.rand(tl.randint(seed, COIN_SALT + offset), tl.full((), 0, tl.int32))
    accept_q = (q_draft > 0.0) & (coin * q_draft < p_draft)

    # Residual draw from max(p - q, 0): kept non-candidates keep their plain
    # score, kept candidates score log(p - q) + LSE.
    residual = kept_p - support_q
    residual_scores = tl.where(
        support_is_candidate,
        tl.where(residual > 0.0, tl.log(residual) + lse, float("-inf")),
        scaled_logits,
    )
    residual_scores = tl.where(keep, residual_scores + gumbel, float("-inf"))
    best = tl.max(residual_scores, axis=0)
    resampled = tl.min(tl.where(residual_scores == best, top_ids, 2147483647), axis=0)
    # p <= q everywhere only through rounding; fall back to the target's mode,
    # the first support entry.
    mode = tl.min(
        tl.where(keep & (scaled_logits == max_logit), top_ids, 2147483647), axis=0
    )
    resampled = tl.where(best == float("-inf"), mode, resampled)

    token = tl.where(has_q, resampled, plain_token)
    accept = draft_row & tl.where(has_q, accept_q, plain_token == draft)
    return token, accept


def _check_top_k_top_p_gumbel_inputs(
    logits: torch.Tensor,
    req_pool_indices: torch.Tensor,
    temperature_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    top_p_pool: torch.Tensor,
    min_p_pool: torch.Tensor | None,
    seed_pool: torch.Tensor,
    offsets_pool: torch.Tensor,
    candidate_ids: torch.Tensor,
    candidate_logits: torch.Tensor,
    out: torch.Tensor,
    *,
    block_size: int,
    top_k_pad: int,
    num_tokens_per_req: int,
    query_start_loc: torch.Tensor | None = None,
) -> tuple[int, int, int]:
    if logits.ndim != 2:
        raise ValueError(
            f"gumbel_sample_top_k_top_p_from_pools expects 2D logits, got {logits.ndim}D"
        )
    if logits.device.type != "cuda":
        raise ValueError("gumbel_sample_top_k_top_p_from_pools requires CUDA logits")
    if logits.stride(-1) != 1:
        raise ValueError(
            "gumbel_sample_top_k_top_p_from_pools requires stride-1 vocab dimension, "
            f"got stride={logits.stride()}"
        )
    rows, vocab_size = logits.shape
    if vocab_size <= 0:
        raise ValueError(
            "gumbel_sample_top_k_top_p_from_pools requires non-empty vocab"
        )

    for name, tensor, ndim in (
        ("req_pool_indices", req_pool_indices, 1),
        ("temperature_pool", temperature_pool, 1),
        ("top_k_pool", top_k_pool, 1),
        ("top_p_pool", top_p_pool, 1),
        ("seed_pool", seed_pool, 1),
        ("offsets_pool", offsets_pool, 1),
        ("candidate_ids", candidate_ids, 2),
        ("candidate_logits", candidate_logits, 2),
        ("out", out, 1),
    ):
        if tensor.device.type != "cuda":
            raise ValueError(f"{name} must be CUDA")
        if tensor.ndim != ndim:
            raise ValueError(f"{name} must be {ndim}D, got {tensor.ndim}D")
    if num_tokens_per_req <= 0:
        raise ValueError("num_tokens_per_req must be positive")
    if query_start_loc is None and rows % num_tokens_per_req != 0:
        raise ValueError(
            "logits rows must be divisible by num_tokens_per_req, "
            f"got rows={rows}, num_tokens_per_req={num_tokens_per_req}"
        )
    request_rows = (
        rows // num_tokens_per_req
        if query_start_loc is None
        else query_start_loc.numel() - 1
    )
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
    if min_p_pool is not None:
        if min_p_pool.device.type != "cuda":
            raise ValueError("min_p_pool must be CUDA")
        if min_p_pool.ndim != 1:
            raise ValueError(f"min_p_pool must be 1D, got {min_p_pool.ndim}D")
    if seed_pool.dtype != torch.int64:
        raise ValueError(f"seed_pool must be int64, got {seed_pool.dtype}")
    if candidate_ids.dtype != torch.int32:
        raise ValueError(f"candidate_ids must be int32, got {candidate_ids.dtype}")
    if candidate_logits.dtype != torch.float32:
        raise ValueError(
            f"candidate_logits must be float32, got {candidate_logits.dtype}"
        )
    if out.dtype != torch.int32:
        raise ValueError(f"out must be int32, got {out.dtype}")
    if out.shape[0] < rows:
        raise ValueError(f"out is too small: {out.shape[0]} < {rows}")
    if candidate_ids.shape[0] < rows or candidate_logits.shape[0] < rows:
        raise ValueError("candidate scratch tensors have too few rows")
    if candidate_ids.stride(-1) != 1 or candidate_logits.stride(-1) != 1:
        raise ValueError("candidate scratch tensors require stride-1 dimension")

    num_blocks = triton.cdiv(vocab_size, block_size)
    num_candidates = num_blocks * top_k_pad
    if candidate_ids.shape[1] < num_candidates:
        raise ValueError(
            f"candidate_ids is too small: need {num_candidates}, got {candidate_ids.shape[1]}"
        )
    if candidate_logits.shape[1] < num_candidates:
        raise ValueError(
            "candidate_logits is too small: "
            f"need {num_candidates}, got {candidate_logits.shape[1]}"
        )
    return rows, vocab_size, num_blocks


def verify_rows_top_k_top_p_from_pools(
    logits: torch.Tensor,
    req_pool_indices: torch.Tensor,
    temperature_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    top_p_pool: torch.Tensor,
    seed_pool: torch.Tensor,
    offsets_pool: torch.Tensor,
    candidate_ids: torch.Tensor,
    candidate_logits: torch.Tensor,
    candidates: torch.Tensor,
    q: torch.Tensor,
    q_ids: torch.Tensor,
    slot: torch.Tensor,
    pos: torch.Tensor,
    row_accept: torch.Tensor,
    row_token: torch.Tensor,
    *,
    block_size: int,
    top_k_pad: int,
    num_tokens_per_req: int,
    row_owners: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
) -> None:
    """Per-row rejection-sampling verify for top-k (and top-p) rows.

    Same two kernels as ``gumbel_sample_top_k_top_p_from_pools``; stage 2
    also evaluates the rejection rule. The target distribution of a row is
    the softmax over its kept tokens: the ``min(top_k, top_k_pad)`` best
    logits after the top-p cut, normalized over the kept set. Row ``r`` of
    request ``b`` checks draft ``candidates[b, r + 1]`` against ``q[pool,
    slot[pool, r + 1]]``, recorded at lane ``pos[pool, r + 1]``: it accepts
    with probability ``min(1, p / q)`` and otherwise emits a draw from
    ``max(p - q, 0)``. Greedy rows (``top_k == 1``), rows with slot ``-1``
    and each request's last row emit the plain draw (the token
    ``gumbel_sample_top_k_top_p_from_pools`` samples) and accept the draft
    when it equals the draw.

    Args:
        logits: ``[bs * N, V]`` target logits, stride-1 vocabulary.
        req_pool_indices: ``[bs]`` int32 pool slot of each request.
        temperature_pool: ``[pool]`` fp32 temperature.
        top_k_pool: ``[pool]`` int32 top-k.
        top_p_pool: ``[pool]`` fp32 top-p.
        seed_pool: ``[pool]`` int64 seed.
        offsets_pool: ``[pool]`` int64 verify offset of each slot's row 0.
        candidate_ids: int32 ``[bs * N, cdiv(V, block_size) * top_k_pad]``
            stage-1 scratch.
        candidate_logits: fp32 scratch shaped like ``candidate_ids``.
        candidates: ``[bs, N]`` int32 verify window; column 0 is the anchor.
        q: ``[pool, S, K]`` fp32 recorded draft probabilities.
        q_ids: ``[pool, S, K]`` int32 their token ids.
        slot: ``[pool, >= N]`` int32 per window node, the ``q`` row its token
            was drawn from; ``-1`` for none.
        pos: ``[pool, >= N]`` int32 per window node, its lane in that row.
        row_accept: ``[bs * N]`` int32 output; 1 when row ``r < N - 1``
            accepts draft ``x_{r+1}``, 0 otherwise and for the last row.
        row_token: ``[bs * N]`` int32 output; the token row ``r`` emits when
            the chain stops there.
        block_size: Stage-1 vocabulary block.
        top_k_pad: Most support entries per row (power of two).
        num_tokens_per_req: Verify window width ``N``.

        row_owners: Optional packed [capacity] request-row mapping.
        query_start_loc: Paired CSR [B+1] live query boundaries. When present,
            only live rows are written; the final row of each prefix is a
            bonus draw regardless of the original candidate width.

    Returns:
        None; ``row_accept`` and ``row_token`` are written in place.
    """
    if top_k_pad & (top_k_pad - 1):
        raise ValueError("top_k_pad must be a power of two for tl.topk")
    rows, vocab_size, num_blocks = _check_top_k_top_p_gumbel_inputs(
        logits,
        req_pool_indices,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        None,
        seed_pool,
        offsets_pool,
        candidate_ids,
        candidate_logits,
        row_token,
        block_size=block_size,
        top_k_pad=top_k_pad,
        num_tokens_per_req=num_tokens_per_req,
        query_start_loc=query_start_loc,
    )
    num_candidates = check_draft_q_inputs(
        fn_name="verify_rows_top_k_top_p_from_pools",
        rows=rows,
        num_tokens_per_req=num_tokens_per_req,
        query_start_loc=query_start_loc,
        row_owners=row_owners,
        req_pool_indices=req_pool_indices,
        candidates=candidates,
        q=q,
        q_ids=q_ids,
        slot=slot,
        pos=pos,
        row_accept=row_accept,
        row_token=row_token,
    )
    if rows == 0:
        return

    stage1_num_warps = 1 if block_size <= 1024 else 8
    stage2_num_warps = 1 if block_size <= 1024 else 4

    _top_k_top_p_candidates_stage1_kernel[(rows, num_blocks)](
        logits,
        req_pool_indices,
        top_k_pool,
        candidate_ids,
        candidate_logits,
        logits_row_stride=logits.stride(0),
        candidate_row_stride=candidate_ids.stride(0),
        vocab_size=vocab_size,
        BLOCK_SIZE=block_size,
        TOPK_PAD=top_k_pad,
        NUM_TOKENS_PER_REQ=num_tokens_per_req,
        row_owners=row_owners,
        query_start_loc=query_start_loc,
        num_warps=stage1_num_warps,
    )
    _top_k_top_p_gumbel_stage2_kernel[(rows,)](
        candidate_ids,
        candidate_logits,
        req_pool_indices,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        None,
        seed_pool,
        offsets_pool,
        row_token,
        row_accept,
        candidates,
        slot,
        pos,
        q,
        q_ids,
        candidate_row_stride=candidate_ids.stride(0),
        num_blocks=num_blocks,
        vocab_size=vocab_size,
        TOPK_PAD=top_k_pad,
        NUM_BLOCKS_PAD=triton.next_power_of_2(num_blocks),
        NUM_TOKENS_PER_REQ=num_tokens_per_req,
        row_owners=row_owners,
        query_start_loc=query_start_loc,
        HAS_DRAFT_Q=True,
        verify_candidates_row_stride=candidates.stride(0),
        verify_candidates_col_stride=candidates.stride(1),
        slot_pool_stride=slot.stride(0),
        q_pool_stride=q.stride(0),
        q_slot_stride=q.stride(1),
        NUM_CANDIDATES=num_candidates,
        K_PAD=triton.next_power_of_2(num_candidates),
        COIN_SALT=COIN_OFFSET_SALT,
        num_warps=stage2_num_warps,
        num_stages=3,
    )
