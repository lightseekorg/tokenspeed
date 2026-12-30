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

"""Path selection over a block drafter's candidate lattice.

``scores[b, l, p, c]`` is the edge weight of taking candidate ``c`` at step
``l`` after candidate ``p`` at step ``l - 1``; step 0's predecessor is the
anchor, so all of its ``p`` rows are equal. One Triton program walks one
request.

A greedy request takes the best edge at every step (ties toward the lowest
lane). A sampled request draws each step's lane from ``q = softmax(scores /
temperature)`` by Gumbel-max, so the verifier can accept the draft by
rejection sampling against the recorded ``q``. The noise is keyed by the
candidate's token id, never its lane, so tensor-parallel ranks holding the
same scores draw the same token whatever order their top-k returned.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling.triton.common import TOP_K_DISABLED
from tokenspeed_kernel.ops.sampling.triton.rejection import (
    DRAFT_SAMPLE_OFFSET_SALT,
    TOP_P_ONE_EPS,
)
from tokenspeed_kernel.platform import current_platform

__all__ = [
    "CanonicalSparseWalkWorkspace",
    "canonical_sparse_walk_workspace",
    "dflash2_sample_path",
    "dflash2_sample_path_canonical",
    "dflash2_sample_step",
]


@dataclass(frozen=True)
class CanonicalSparseWalkWorkspace:
    """Reusable staging buffers bridging the Triton walk, sparse softmax, and Q write-back."""

    scores: torch.Tensor
    probs: torch.Tensor
    ids: torch.Tensor
    temps: torch.Tensor
    valid: torch.Tensor
    greedy: torch.Tensor
    lane: torch.Tensor


def canonical_sparse_walk_workspace(
    max_rows: int, top_k: int, device: torch.device | str
) -> CanonicalSparseWalkWorkspace:
    """Allocate reusable scratch for up to ``max_rows`` canonical sparse walk rows.

    Args:
        max_rows: Maximum flattened ``batch_size * num_steps`` staging rows.
        top_k: Candidate count per step (second dimension of ``scores`` / ``probs`` / ``ids``).
        device: Target CUDA device for the workspace tensors.

    Returns:
        A :class:`CanonicalSparseWalkWorkspace` holding contiguous preallocated
        staging tensors for :func:`dflash2_sample_path_canonical`.
    """
    return CanonicalSparseWalkWorkspace(
        scores=torch.empty((max_rows, top_k), dtype=torch.float32, device=device),
        probs=torch.empty((max_rows, top_k), dtype=torch.float32, device=device),
        ids=torch.empty((max_rows, top_k), dtype=torch.int32, device=device),
        temps=torch.empty((max_rows,), dtype=torch.float32, device=device),
        valid=torch.empty((max_rows,), dtype=torch.int32, device=device),
        greedy=torch.empty((max_rows,), dtype=torch.int32, device=device),
        lane=torch.empty((max_rows,), dtype=torch.int32, device=device),
    )


@triton.jit(do_not_specialize=["start_step", "anchor_stride"])
def _dflash2_sample_path_kernel(
    candidate_ids_ptr,
    scores_ptr,
    anchor_ptr,
    req_pool_indices_ptr,
    temperature_pool_ptr,
    top_k_pool_ptr,
    top_p_pool_ptr,
    seed_pool_ptr,
    valid_cache_lengths_ptr,
    table_rows_ptr,
    tokens_ptr,
    q_ptr,
    q_ids_ptr,
    pos_ptr,
    slot_ptr,
    anchor_stride,
    tokens_row_stride,
    offset_scale,
    max_token_id,
    start_step,
    SINGLE_STEP: tl.constexpr,
    NUM_STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    TOP_K_OFF: tl.constexpr,
    TOP_P_ONE: tl.constexpr,
    DRAFT_SALT: tl.constexpr,
    POINT_IDS: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    pool_idx = tl.load(req_pool_indices_ptr + req).to(tl.int64)
    raw_temperature = tl.load(temperature_pool_ptr + pool_idx).to(tl.float32)
    temperature = tl.maximum(raw_temperature, 1.0e-20)
    top_k = tl.load(top_k_pool_ptr + pool_idx)
    top_p = tl.load(top_p_pool_ptr + pool_idx).to(tl.float32)
    seed = tl.load(seed_pool_ptr + pool_idx).to(tl.int64)
    draft_offset = (
        tl.load(valid_cache_lengths_ptr + pool_idx).to(tl.int64) * offset_scale
        + DRAFT_SALT
    )
    # The chain tables are written at the request's table row, which need not
    # be its batch row.
    table_row = tl.load(table_rows_ptr + req).to(tl.int64)

    # The DFlash2 runtime supplies top-p of one for the draft distribution.
    sampled = (top_k != 1) & (raw_temperature > 0.0)
    sampled = sampled & ~((top_k == TOP_K_OFF) & (top_p < TOP_P_ONE))
    proposal = sampled

    tokens_base = req * tokens_row_stride
    node_base = table_row * (NUM_STEPS + 1)
    if SINGLE_STEP and not POINT_IDS:
        # Carry a non-finite prefix across launches. Later draws still use
        # their own scores, but the whole chain must be invalidated together.
        # A point step needs no carry: it marks itself with token -1.
        if start_step > 0:
            proposal = proposal & (tl.load(slot_ptr + node_base + start_step) >= 0)
    if (not SINGLE_STEP) or start_step == 0:
        anchor = tl.load(anchor_ptr + req * anchor_stride).to(tl.int32)
        tl.store(
            tokens_ptr + tokens_base, tl.minimum(tl.maximum(anchor, 0), max_token_id)
        )
        if not POINT_IDS:
            tl.store(pos_ptr + node_base, 0)
            tl.store(slot_ptr + node_base, -1)

    lanes = tl.arange(0, K_PAD)
    lane_ok = lanes < TOP_K
    previous = 0
    for index in tl.static_range(1 if SINGLE_STEP else NUM_STEPS):
        step = start_step if SINGLE_STEP else index
        step_base = (req * NUM_STEPS + step) * TOP_K
        table_base = (table_row * NUM_STEPS + step) * TOP_K
        score_base = req * TOP_K if SINGLE_STEP else (step_base + previous) * TOP_K
        row = tl.load(
            scores_ptr + score_base + lanes,
            mask=lane_ok,
            other=float("-inf"),
        ).to(tl.float32)
        ids = tl.load(candidate_ids_ptr + step_base + lanes, mask=lane_ok, other=0).to(
            tl.int32
        )

        row_max = tl.max(row, axis=0)
        has_nan = tl.sum(tl.where(lane_ok & (row != row), 1, 0), axis=0) > 0
        finite = (row_max > float("-inf")) & (row_max < float("inf")) & ~has_nan
        best = row == row_max
        if POINT_IDS:
            # Candidate ids are distinct within a step: one lane keeps the tie.
            best = best & (ids == tl.min(tl.where(best, ids, 2147483647), axis=0))
        best_lane = tl.min(tl.where(best, lanes, TOP_K), axis=0)
        best_lane = tl.where(best_lane < TOP_K, best_lane, 0)

        # A row with no finite distribution proposes nothing for the request.
        take_sample = sampled & finite
        proposal = proposal & finite
        if take_sample:
            scaled = row / temperature
            scaled_max = tl.max(scaled, axis=0)
            weights = tl.where(lane_ok, tl.exp(scaled - scaled_max), 0.0)
            q_out = weights / tl.sum(weights, axis=0)
            uniform = tl.maximum(
                tl.rand(tl.randint(seed, draft_offset + step), ids), 1.0e-7
            )
            gumbel = -tl.log(-tl.log(uniform))
            noisy = tl.where(lane_ok, scaled + gumbel, float("-inf"))
            noisy_max = tl.max(noisy, axis=0)
            # Break exact ties by token id so the pick does not depend on lane
            # order.
            sample_id = tl.min(tl.where(noisy == noisy_max, ids, 2147483647), axis=0)
            lane = tl.min(
                tl.where((noisy == noisy_max) & (ids == sample_id), lanes, TOP_K),
                axis=0,
            )
        else:
            # Greedy and fallback rows skip the draw: the best lane, one-hot q.
            lane = best_lane
            q_out = tl.where(lanes == best_lane, 1.0, 0.0)

        if not POINT_IDS:
            tl.store(q_ptr + table_base + lanes, q_out, mask=lane_ok)
            tl.store(q_ids_ptr + table_base + lanes, ids, mask=lane_ok)
            tl.store(
                pos_ptr + table_row * (NUM_STEPS + 1) + step + 1, lane.to(tl.int32)
            )
        token = tl.load(candidate_ids_ptr + step_base + lane).to(tl.int32)
        if POINT_IDS:
            in_vocab = (token >= 0) & (token <= max_token_id)
            token = tl.where(finite & in_vocab, token, -1)
        else:
            token = tl.minimum(tl.maximum(token, 0), max_token_id)
        tl.store(tokens_ptr + tokens_base + step + 1, token)
        previous = lane

    if not POINT_IDS:
        if SINGLE_STEP:
            tl.store(
                slot_ptr + node_base + start_step + 1,
                tl.where(proposal, start_step, -1),
            )
            if (start_step == NUM_STEPS - 1) & ~proposal:
                for prior in tl.static_range(NUM_STEPS - 1):
                    tl.store(slot_ptr + node_base + prior + 1, -1)
        else:
            for node in tl.static_range(NUM_STEPS):
                tl.store(slot_ptr + node_base + node + 1, tl.where(proposal, node, -1))


def _validate_dflash2_walk_inputs(
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    req_pool_indices: torch.Tensor,
    temperature_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    seed_pool: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    vocab_size: int,
    tokens: torch.Tensor,
    table_rows: torch.Tensor,
    q: torch.Tensor,
    q_ids: torch.Tensor,
    pos: torch.Tensor,
    slot: torch.Tensor,
    *,
    step: int | None,
    api_name: str,
    extra_cuda_tensors: tuple[torch.Tensor, ...] = (),
) -> tuple[int, int, int]:
    if candidate_ids.ndim != 3:
        raise ValueError(f"candidate_ids must be 3D, got {candidate_ids.ndim}D")
    batch_size, num_steps, top_k = candidate_ids.shape
    if top_k < 1:
        raise ValueError("DFlash2 needs at least one candidate per step")
    if step is not None and (type(step) is not int or not 0 <= step < num_steps):
        raise ValueError(f"step must be in [0, {num_steps}), got {step!r}")
    expected = (
        (batch_size, num_steps, top_k, top_k) if step is None else (batch_size, top_k)
    )
    if scores.shape != expected:
        raise ValueError(f"scores shape {tuple(scores.shape)} must be {expected}")
    for name, tensor, shape in (
        ("anchor_token_ids", anchor_token_ids, (batch_size,)),
        ("req_pool_indices", req_pool_indices, (batch_size,)),
        ("table_rows", table_rows, (batch_size,)),
        ("tokens", tokens, (batch_size, num_steps + 1)),
    ):
        if tensor.shape != shape:
            raise ValueError(f"{name} shape {tuple(tensor.shape)} must be {shape}")
    for name, tensor, shape in (
        ("q", q, (num_steps, top_k)),
        ("q_ids", q_ids, (num_steps, top_k)),
        ("pos", pos, (num_steps + 1,)),
        ("slot", slot, (num_steps + 1,)),
    ):
        if tensor.shape[1:] != shape:
            raise ValueError(f"{name} rows {tuple(tensor.shape[1:])} must be {shape}")
    for name, tensor, dtype in (
        ("tokens", tokens, torch.int32),
        ("q", q, torch.float32),
        ("q_ids", q_ids, torch.int32),
        ("pos", pos, torch.int32),
        ("slot", slot, torch.int32),
        ("req_pool_indices", req_pool_indices, torch.int64),
        ("table_rows", table_rows, torch.int64),
        ("top_k_pool", top_k_pool, torch.int32),
        ("seed_pool", seed_pool, torch.int64),
        ("valid_cache_lengths", valid_cache_lengths, torch.int32),
    ):
        if tensor.dtype != dtype:
            raise ValueError(f"{name} must be {dtype}, got {tensor.dtype}")
    if not all(
        tensor.is_contiguous()
        for tensor in (
            candidate_ids,
            scores,
            q,
            q_ids,
            pos,
            slot,
            req_pool_indices,
            table_rows,
        )
    ):
        raise ValueError(
            "candidate_ids, scores, q, q_ids, pos, slot, req_pool_indices and "
            "table_rows must be contiguous"
        )
    if tokens.stride(1) != 1:
        raise ValueError("tokens rows must be contiguous")
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    tensors = (
        candidate_ids,
        scores,
        anchor_token_ids,
        req_pool_indices,
        temperature_pool,
        top_k_pool,
        seed_pool,
        valid_cache_lengths,
        tokens,
        table_rows,
        q,
        q_ids,
        pos,
        slot,
        *extra_cuda_tensors,
    )
    if not all(tensor.device.type == "cuda" for tensor in tensors):
        raise ValueError(f"{api_name} requires CUDA tensors")
    return batch_size, num_steps, top_k


def _launch_dflash2_sample_path(
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    req_pool_indices: torch.Tensor,
    temperature_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    top_p_pool: torch.Tensor,
    seed_pool: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    offset_scale: int,
    vocab_size: int,
    tokens: torch.Tensor,
    table_rows: torch.Tensor,
    q: torch.Tensor,
    q_ids: torch.Tensor,
    pos: torch.Tensor,
    slot: torch.Tensor,
    *,
    step: int | None,
    point_ids: bool,
    api_name: str,
) -> torch.Tensor:
    batch_size, num_steps, top_k = _validate_dflash2_walk_inputs(
        candidate_ids,
        scores,
        anchor_token_ids,
        req_pool_indices,
        temperature_pool,
        top_k_pool,
        seed_pool,
        valid_cache_lengths,
        vocab_size,
        tokens,
        table_rows,
        q,
        q_ids,
        pos,
        slot,
        step=step,
        api_name=api_name,
        extra_cuda_tensors=(top_p_pool,),
    )
    if batch_size == 0 or num_steps == 0:
        return tokens

    _dflash2_sample_path_kernel[(batch_size,)](
        candidate_ids,
        scores,
        anchor_token_ids,
        req_pool_indices,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        valid_cache_lengths,
        table_rows,
        tokens,
        q,
        q_ids,
        pos,
        slot,
        anchor_token_ids.stride(0),
        tokens.stride(0),
        offset_scale,
        vocab_size - 1,
        0 if step is None else step,
        SINGLE_STEP=step is not None,
        NUM_STEPS=num_steps,
        TOP_K=top_k,
        K_PAD=triton.next_power_of_2(top_k),
        TOP_K_OFF=TOP_K_DISABLED,
        TOP_P_ONE=1.0 - TOP_P_ONE_EPS,
        DRAFT_SALT=DRAFT_SAMPLE_OFFSET_SALT,
        POINT_IDS=point_ids,
    )
    return tokens


def dflash2_sample_path(
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    req_pool_indices: torch.Tensor,
    temperature_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    top_p_pool: torch.Tensor,
    seed_pool: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    offset_scale: int,
    vocab_size: int,
    tokens: torch.Tensor,
    table_rows: torch.Tensor,
    q: torch.Tensor,
    q_ids: torch.Tensor,
    pos: torch.Tensor,
    slot: torch.Tensor,
    *,
    point_ids: bool,
) -> torch.Tensor:
    """Walk the lattice, sampling each step's lane or taking the best one.

    Step ``l`` reads the scores out of the previous step's lane (lane 0 for
    step 0). A sampled request draws the lane from ``softmax(scores /
    temperature)`` with Gumbel noise from seed ``seed`` at offset
    ``DRAFT_SAMPLE_OFFSET_SALT + valid_cache_lengths[pool] * offset_scale +
    l``, keyed by the candidate's token id. Greedy requests (``top_k == 1``
    or temperature 0), requests with top-p but no top-k, and requests that
    meet a non-finite score row take the lowest-index best lane, record a
    one-hot ``q`` for such steps, and propose nothing.

    ``q``, ``q_ids``, ``pos`` and ``slot`` are tables in the verifier's
    draft-q layout, and request ``b`` writes its chain to row
    ``table_rows[b]`` of each: node 0 is the anchor (slot -1, pos 0) and node
    ``l + 1`` (draft token ``l + 1``) reads q row ``l`` at lane ``pos``. A
    request that proposes nothing has slot -1 on every node. Other table rows
    are left untouched.

    Args:
        candidate_ids: ``[bs, L, K]`` int32/int64 candidate token ids.
        scores: ``[bs, L, K, K]`` predecessor-conditioned edge weights.
        anchor_token_ids: ``[bs]`` token each request's walk starts from.
        req_pool_indices: ``[bs]`` int64 pool slot each request reads its
            sampling parameters and cache length at.
        temperature_pool: ``[pool]`` fp32 temperature.
        top_k_pool: ``[pool]`` int32 top-k (``TOP_K_DISABLED`` when off).
        top_p_pool: ``[pool]`` fp32 top-p.
        seed_pool: ``[pool]`` int64 seed.
        valid_cache_lengths: ``[pool]`` int32 each slot's valid cache length
            (the verify window's start position).
        offset_scale: The verify window's width; the noise offset base is the
            window's start position times it.
        vocab_size: Tokens are clamped into ``[0, vocab_size)``.
        tokens: ``[bs, L + 1]`` int32 output; column 0 receives the anchor
            and column ``l + 1`` the step-``l`` token.
        table_rows: ``[bs]`` int64 row of the tables each request's chain is
            written to.
        q: ``[rows, L, K]`` fp32 table; each step's lane probabilities.
        q_ids: ``[rows, L, K]`` int32 table; each step's candidate ids.
        pos: ``[rows, L + 1]`` int32 table; each node's lane (0 for node 0).
        slot: ``[rows, L + 1]`` int32 table; each node's q row, or -1.
        point_ids: For greedy callers that keep only ``tokens``: the tables
            are not written. The picks follow ``draft_sample_and_record``: an
            exact tie goes to the lowest token id instead of the lowest lane,
            and a step whose scores are not finite or whose pick is outside
            the vocabulary stores -1 instead of a clamped token.

    Returns:
        ``tokens``, filled in place.

    Raises:
        ValueError: An input is not the shape, dtype or layout the kernel
            indexes with.
    """
    return _launch_dflash2_sample_path(
        candidate_ids,
        scores,
        anchor_token_ids,
        req_pool_indices,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        valid_cache_lengths,
        offset_scale,
        vocab_size,
        tokens,
        table_rows,
        q,
        q_ids,
        pos,
        slot,
        step=None,
        point_ids=point_ids,
        api_name="dflash2_sample_path",
    )


def dflash2_sample_step(
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    req_pool_indices: torch.Tensor,
    temperature_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    top_p_pool: torch.Tensor,
    seed_pool: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    offset_scale: int,
    vocab_size: int,
    tokens: torch.Tensor,
    table_rows: torch.Tensor,
    q: torch.Tensor,
    q_ids: torch.Tensor,
    pos: torch.Tensor,
    slot: torch.Tensor,
    *,
    step: int,
    point_ids: bool,
) -> torch.Tensor:
    """Sample one prefix-conditioned step into the sparse draft-q tables.

    Uses the same sampling rules, Gumbel noise stream, and table layout as
    :func:`dflash2_sample_path`, but consumes one ``[bs, K]`` score row
    conditioned on the realized prefix at ``step``. Call in order from ``0``
    through ``L - 1`` with the same ``tokens`` and tables; chain validity
    (including non-finite score invalidation) carries across launches via
    ``slot``, and only the completed chain can be verified. With
    ``point_ids`` nothing is carried: each step stores its own -1 token.

    Args:
        candidate_ids: ``[bs, L, K]`` int32/int64 candidate token ids.
        scores: ``[bs, K]`` scores conditioned on the realized prefix at ``step``.
        anchor_token_ids: ``[bs]`` token each request's walk starts from
            (written to ``tokens[:, 0]`` on ``step == 0``).
        req_pool_indices: ``[bs]`` int64 pool slot each request reads its
            sampling parameters and cache length at.
        temperature_pool: ``[pool]`` fp32 temperature.
        top_k_pool: ``[pool]`` int32 top-k (``TOP_K_DISABLED`` when off).
        top_p_pool: ``[pool]`` fp32 top-p.
        seed_pool: ``[pool]`` int64 seed.
        valid_cache_lengths: ``[pool]`` int32 each slot's valid cache length
            (the verify window's start position).
        offset_scale: The verify window's width; the noise offset base is the
            window's start position times it.
        vocab_size: Tokens are clamped into ``[0, vocab_size)``.
        tokens: ``[bs, L + 1]`` int32 output; column 0 receives the anchor
            at ``step == 0`` and column ``step + 1`` receives this step's token.
        table_rows: ``[bs]`` int64 row of the tables each request's chain is
            written to.
        q: ``[rows, L, K]`` fp32 table; this step's lane probabilities.
        q_ids: ``[rows, L, K]`` int32 table; this step's candidate ids.
        pos: ``[rows, L + 1]`` int32 table; this step's lane (0 for node 0).
        slot: ``[rows, L + 1]`` int32 table; this step's q row, or -1.
        step: Zero-based step index in ``[0, L)``.
        point_ids: As for :func:`dflash2_sample_path`: the tables are not
            read or written, ties go to the lowest token id, and a step
            without finite scores or with an out-of-vocabulary pick stores -1.

    Returns:
        ``tokens``, updated in place for ``step``.

    Raises:
        ValueError: ``step`` is out of range or an input is not the shape,
            dtype or layout the kernel indexes with.
    """
    if type(step) is not int:
        raise ValueError(f"step must be an int, got {step!r}")
    return _launch_dflash2_sample_path(
        candidate_ids,
        scores,
        anchor_token_ids,
        req_pool_indices,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        valid_cache_lengths,
        offset_scale,
        vocab_size,
        tokens,
        table_rows,
        q,
        q_ids,
        pos,
        slot,
        step=step,
        point_ids=point_ids,
        api_name="dflash2_sample_step",
    )


# Kept separate from _dflash2_sample_path_kernel because the canonical path
# stages scores/ids/flags for an external FlashInfer-order softmax pass, breaks
# greedy ties by lowest global token ID, never folds top-p-only into greedy,
# records one-hot q with a valid slot on greedy rows, and supports per-request
# offset streams—diverging in both pointer layout and per-step slot semantics.
@triton.jit(
    do_not_specialize=[
        "start_step",
        "anchor_stride",
        "tokens_row_stride",
        "offset_scale",
        "max_token_id",
    ]
)
def _dflash2_canonical_walk_kernel(
    candidate_ids_ptr,
    scores_ptr,
    anchor_ptr,
    req_pool_indices_ptr,
    temperature_pool_ptr,
    top_k_pool_ptr,
    seed_pool_ptr,
    valid_cache_lengths_ptr,
    round_offsets_ptr,
    table_rows_ptr,
    tokens_ptr,
    q_ids_ptr,
    pos_ptr,
    slot_ptr,
    stage_scores_ptr,
    stage_ids_ptr,
    stage_temps_ptr,
    stage_valid_ptr,
    stage_greedy_ptr,
    stage_lane_ptr,
    anchor_stride,
    tokens_row_stride,
    offset_scale,
    max_token_id,
    start_step,
    PER_REQUEST: tl.constexpr,
    SINGLE_STEP: tl.constexpr,
    NUM_STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    DRAFT_SALT: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    pool_idx = tl.load(req_pool_indices_ptr + req).to(tl.int64)
    raw_temperature = tl.load(temperature_pool_ptr + pool_idx).to(tl.float32)
    temperature = tl.maximum(raw_temperature, 1.0e-20)
    top_k = tl.load(top_k_pool_ptr + pool_idx)
    greedy = (top_k == 1) | (raw_temperature <= 0.0)
    seed = tl.load(seed_pool_ptr + pool_idx).to(tl.int64)
    if PER_REQUEST:
        draft_offset = tl.where(
            pool_idx == 0,
            0,
            tl.load(round_offsets_ptr + req).to(tl.int64),
        )
    else:
        draft_offset = (
            tl.load(valid_cache_lengths_ptr + pool_idx).to(tl.int64) * offset_scale
            + DRAFT_SALT
        )
    table_row = tl.load(table_rows_ptr + req).to(tl.int64)

    tokens_base = req * tokens_row_stride
    node_base = table_row * (NUM_STEPS + 1)
    if (not SINGLE_STEP) or start_step == 0:
        anchor = tl.load(anchor_ptr + req * anchor_stride).to(tl.int32)
        tl.store(
            tokens_ptr + tokens_base, tl.minimum(tl.maximum(anchor, 0), max_token_id)
        )
        tl.store(pos_ptr + node_base, 0)
        tl.store(slot_ptr + node_base, -1)

    lanes = tl.arange(0, K_PAD)
    lane_ok = lanes < TOP_K
    previous = 0
    for index in tl.static_range(1 if SINGLE_STEP else NUM_STEPS):
        step = start_step if SINGLE_STEP else index
        step_base = (req * NUM_STEPS + step) * TOP_K
        table_base = (table_row * NUM_STEPS + step) * TOP_K
        score_base = req * TOP_K if SINGLE_STEP else (step_base + previous) * TOP_K
        row = tl.load(
            scores_ptr + score_base + lanes,
            mask=lane_ok,
            other=float("-inf"),
        ).to(tl.float32)
        ids = tl.load(candidate_ids_ptr + step_base + lanes, mask=lane_ok, other=0).to(
            tl.int32
        )

        row_max = tl.max(row, axis=0)
        has_nan = tl.sum(tl.where(lane_ok & (row != row), 1, 0), axis=0) > 0
        finite = (row_max > float("-inf")) & (row_max < float("inf")) & ~has_nan

        # Canonical greedy tie-break: lowest global token ID (matches dense argmax).
        best_id = tl.min(tl.where(lane_ok & (row == row_max), ids, 2147483647), axis=0)
        best_lane = tl.min(
            tl.where(lane_ok & (row == row_max) & (ids == best_id), lanes, TOP_K),
            axis=0,
        )
        best_lane = tl.where(best_lane < TOP_K, best_lane, 0)

        # Canonical Philox Gumbel-max (matches gumbel_sample_from_pools with
        # row_max centering so low-temperature draws keep full FP32 precision).
        centered = row - tl.where(finite, row_max, 0.0)
        scaled = centered / temperature
        uniform = tl.maximum(
            tl.rand(tl.randint(seed, draft_offset + step), ids), 1.0e-7
        )
        gumbel = -tl.log(-tl.log(uniform))
        noisy = tl.where(lane_ok, scaled + gumbel, float("-inf"))
        noisy_max = tl.max(noisy, axis=0)
        sample_id = tl.min(
            tl.where(lane_ok & (noisy == noisy_max), ids, 2147483647), axis=0
        )
        sample_lane = tl.min(
            tl.where(lane_ok & (noisy == noisy_max) & (ids == sample_id), lanes, TOP_K),
            axis=0,
        )
        sample_lane = tl.where(sample_lane < TOP_K, sample_lane, 0)

        fallback_id = tl.min(tl.where(lane_ok, ids, 2147483647), axis=0)
        fallback_lane = tl.min(
            tl.where(lane_ok & (ids == fallback_id), lanes, TOP_K), axis=0
        )
        fallback_lane = tl.where(fallback_lane < TOP_K, fallback_lane, 0)

        lane = tl.where(greedy, best_lane, tl.where(finite, sample_lane, fallback_lane))

        tl.store(q_ids_ptr + table_base + lanes, ids, mask=lane_ok)
        tl.store(pos_ptr + node_base + step + 1, lane.to(tl.int32))
        token = tl.load(candidate_ids_ptr + step_base + lane).to(tl.int32)
        tl.store(
            tokens_ptr + tokens_base + step + 1,
            tl.minimum(tl.maximum(token, 0), max_token_id),
        )

        stage_row = req * NUM_STEPS + step
        stage_val = tl.where(finite & ~greedy & lane_ok, row, 0.0)
        tl.store(stage_scores_ptr + stage_row * TOP_K + lanes, stage_val, mask=lane_ok)
        tl.store(stage_ids_ptr + stage_row * TOP_K + lanes, ids, mask=lane_ok)
        tl.store(
            stage_temps_ptr + stage_row,
            tl.where(greedy | ~finite, 1.0, temperature),
        )
        tl.store(stage_valid_ptr + stage_row, finite.to(tl.int32))
        tl.store(stage_greedy_ptr + stage_row, greedy.to(tl.int32))
        tl.store(stage_lane_ptr + stage_row, lane.to(tl.int32))
        previous = lane


@triton.jit
def _dflash2_canonical_write_q_kernel(
    probs_ptr,
    table_rows_ptr,
    stage_lane_ptr,
    stage_valid_ptr,
    stage_greedy_ptr,
    q_ptr,
    slot_ptr,
    NUM_STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    req = row // NUM_STEPS
    step = row % NUM_STEPS
    table_row = tl.load(table_rows_ptr + req).to(tl.int64)
    node_base = table_row * (NUM_STEPS + 1)
    table_base = (table_row * NUM_STEPS + step) * TOP_K

    lanes = tl.arange(0, K_PAD)
    lane_ok = lanes < TOP_K
    greedy = tl.load(stage_greedy_ptr + row) != 0
    valid = tl.load(stage_valid_ptr + row) != 0
    lane = tl.load(stage_lane_ptr + row)

    p = tl.load(probs_ptr + row * TOP_K + lanes, mask=lane_ok, other=0.0).to(tl.float32)
    p_bad = (
        tl.sum(
            tl.where(lane_ok & ((p != p) | (tl.abs(p) == float("inf"))), 1, 0),
            axis=0,
        )
        > 0
    )
    ok = valid & (greedy | ~p_bad)
    q_out = tl.where(greedy, (lanes == lane).to(tl.float32), p)
    q_out = tl.where(ok, q_out, 0.0)
    tl.store(q_ptr + table_base + lanes, q_out, mask=lane_ok)
    tl.store(slot_ptr + node_base + step + 1, tl.where(ok, step.to(tl.int32), -1))


def dflash2_sample_path_canonical(
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    req_pool_indices: torch.Tensor,
    temperature_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    seed_pool: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    round_offsets: torch.Tensor | None,
    offset_scale: int,
    vocab_size: int,
    tokens: torch.Tensor,
    table_rows: torch.Tensor,
    q: torch.Tensor,
    q_ids: torch.Tensor,
    pos: torch.Tensor,
    slot: torch.Tensor,
    workspace: CanonicalSparseWalkWorkspace,
    *,
    draft_vocab_size: int | None = None,
    step: int | None = None,
) -> torch.Tensor:
    """Walk the DFlash2 lattice and record canonical FlashInfer-order sparse ``q``.

    Matches the dense canonical ``DraftProposalSampler`` + ``softmax_batch_invariant``
    proposal path bit-for-bit without materializing ``[bs, vocab_size]`` rows:
    sampled rows draw via the same Philox Gumbel-max stream (ignoring ``top_p``
    so the target verifier owns filtering), greedy rows take the lowest global
    token ID on ties and record a valid one-hot ``q`` (``slot = step``), and
    non-finite rows invalidate their step (``slot = -1``).

    When ``step`` is provided (incremental prefix-conditioned walk), each step
    draws its token and stages its scores; on ``step == num_steps - 1`` (or when
    ``step is None``) one batched sparse softmax normalizes all
    ``bs * num_steps`` rows (using ``sparse_softmax_batch_invariant`` on NVIDIA
    and a portable centered ``torch.softmax`` fallback elsewhere) and writes
    ``q`` and ``slot``.
    """
    stage_scores = workspace.scores
    stage_probs = workspace.probs
    stage_ids = workspace.ids
    stage_temps = workspace.temps
    stage_valid = workspace.valid
    stage_greedy = workspace.greedy
    stage_lane = workspace.lane
    extra_cuda = (
        stage_scores,
        stage_probs,
        stage_ids,
        stage_temps,
        stage_valid,
        stage_greedy,
        stage_lane,
        *((round_offsets,) if round_offsets is not None else ()),
    )
    batch_size, num_steps, top_k = _validate_dflash2_walk_inputs(
        candidate_ids,
        scores,
        anchor_token_ids,
        req_pool_indices,
        temperature_pool,
        top_k_pool,
        seed_pool,
        valid_cache_lengths,
        vocab_size,
        tokens,
        table_rows,
        q,
        q_ids,
        pos,
        slot,
        step=step,
        api_name="dflash2_sample_path_canonical",
        extra_cuda_tensors=extra_cuda,
    )
    if round_offsets is not None:
        if round_offsets.ndim != 1 or round_offsets.shape[0] < batch_size:
            raise ValueError(
                f"round_offsets shape {tuple(round_offsets.shape)} too small for "
                f"{(batch_size,)}"
            )
        if round_offsets.dtype != torch.int64:
            raise ValueError(
                f"round_offsets must be torch.int64, got {round_offsets.dtype}"
            )
        if not round_offsets.is_contiguous():
            raise ValueError("round_offsets must be contiguous")
    if draft_vocab_size is not None and draft_vocab_size <= 0:
        raise ValueError(f"draft_vocab_size must be positive, got {draft_vocab_size}")
    if batch_size == 0 or num_steps == 0:
        return tokens
    total_rows = batch_size * num_steps
    for name, tensor, dtype in (
        ("workspace.scores", stage_scores, torch.float32),
        ("workspace.probs", stage_probs, torch.float32),
        ("workspace.ids", stage_ids, torch.int32),
    ):
        if tensor.ndim != 2 or tensor.shape[0] < total_rows or tensor.shape[1] != top_k:
            raise ValueError(
                f"{name} shape {tuple(tensor.shape)} too small for {(total_rows, top_k)}"
            )
        if tensor.dtype != dtype:
            raise ValueError(f"{name} must be {dtype}, got {tensor.dtype}")
    for name, tensor, dtype in (
        ("workspace.temps", stage_temps, torch.float32),
        ("workspace.valid", stage_valid, torch.int32),
        ("workspace.greedy", stage_greedy, torch.int32),
        ("workspace.lane", stage_lane, torch.int32),
    ):
        if tensor.ndim != 1 or tensor.shape[0] < total_rows:
            raise ValueError(
                f"{name} shape {tuple(tensor.shape)} too small for {(total_rows,)}"
            )
        if tensor.dtype != dtype:
            raise ValueError(f"{name} must be {dtype}, got {tensor.dtype}")
    if not all(
        tensor.is_contiguous()
        for tensor in (
            stage_scores,
            stage_probs,
            stage_ids,
            stage_temps,
            stage_valid,
            stage_greedy,
            stage_lane,
        )
    ):
        raise ValueError("canonical sparse walk workspace tensors must be contiguous")

    max_token_id = (vocab_size if draft_vocab_size is None else draft_vocab_size) - 1
    k_pad = triton.next_power_of_2(top_k)
    with torch.cuda.device(candidate_ids.device):
        _dflash2_canonical_walk_kernel[(batch_size,)](
            candidate_ids,
            scores,
            anchor_token_ids,
            req_pool_indices,
            temperature_pool,
            top_k_pool,
            seed_pool,
            valid_cache_lengths,
            round_offsets if round_offsets is not None else valid_cache_lengths,
            table_rows,
            tokens,
            q_ids,
            pos,
            slot,
            stage_scores,
            stage_ids,
            stage_temps,
            stage_valid,
            stage_greedy,
            stage_lane,
            anchor_token_ids.stride(0),
            tokens.stride(0),
            offset_scale,
            max_token_id,
            0 if step is None else step,
            PER_REQUEST=round_offsets is not None,
            SINGLE_STEP=step is not None,
            NUM_STEPS=num_steps,
            TOP_K=top_k,
            K_PAD=k_pad,
            DRAFT_SALT=DRAFT_SAMPLE_OFFSET_SALT,
            num_warps=1 if k_pad <= 32 else 4,
        )
        if step is None or step == num_steps - 1:
            if current_platform().is_nvidia:
                from tokenspeed_kernel.ops.sampling.flashinfer import (
                    sparse_softmax_batch_invariant,
                )

                probs = sparse_softmax_batch_invariant(
                    stage_ids[:total_rows],
                    stage_scores[:total_rows],
                    vocab_size=vocab_size,
                    temperature=stage_temps[:total_rows],
                    out=stage_probs[:total_rows],
                )
            else:
                row_scores = stage_scores[:total_rows]
                row_max = row_scores.amax(dim=-1, keepdim=True)
                centered = torch.where(
                    torch.isfinite(row_max), row_scores - row_max, row_scores
                )
                probs = torch.softmax(
                    centered / stage_temps[:total_rows, None],
                    dim=-1,
                    out=stage_probs[:total_rows],
                )
            _dflash2_canonical_write_q_kernel[(total_rows,)](
                probs,
                table_rows,
                stage_lane,
                stage_valid,
                stage_greedy,
                q,
                slot,
                NUM_STEPS=num_steps,
                TOP_K=top_k,
                K_PAD=k_pad,
                num_warps=1 if k_pad <= 32 else 4,
            )
    return tokens
