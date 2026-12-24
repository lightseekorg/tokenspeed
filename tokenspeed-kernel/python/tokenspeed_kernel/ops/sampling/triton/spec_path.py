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

The sparse walk breaks greedy ties by lowest lane. The dense walk chooses
the lowest token ID. A sampled request draws each step's lane from
``q = softmax(scores / temperature)`` by Gumbel-max, so the verifier can use
rejection sampling against the recorded ``q``. The noise is keyed by the
candidate's token id, never its lane, so tensor-parallel ranks holding the
same scores draw the same token whatever order their top-k returned.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling.triton.common import TOP_K_DISABLED
from tokenspeed_kernel.ops.sampling.triton.rejection import (
    DRAFT_SAMPLE_OFFSET_SALT,
    TOP_P_ONE_EPS,
)

__all__ = ["dflash2_greedy_path", "dflash2_sample_path", "dflash2_sample_step"]


@triton.jit
def _dflash2_greedy_walk(
    candidate_ids,
    scores,
    anchors,
    tokens,
    valid,
    STEPS: tl.constexpr,
    K: tl.constexpr,
    PAD: tl.constexpr,
    VOCAB: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    dest = tokens + req * (STEPS + 1)
    tl.store(dest, tl.load(anchors + req))
    lanes = tl.arange(0, PAD)
    previous = 0
    for step in range(STEPS):
        row = req * STEPS + step
        edges = tl.load(
            scores + (row * K + previous) * K + lanes, lanes < K, float("-inf")
        ).to(tl.float32)
        ids = tl.load(candidate_ids + row * K + lanes, lanes < K, VOCAB).to(tl.int32)
        # The dense greedy reduction ignores NaNs and breaks ties by token ID.
        nan = edges != edges
        best = tl.max(tl.where(nan, float("-inf"), edges), 0)
        token = tl.min(tl.where(edges == best, ids, VOCAB), 0)
        if best == float("-inf"):
            # Every noncandidate scores -inf too. Find the first column not
            # occupied by a NaN, falling back to zero if all columns are NaN.
            excluded = tl.sort(tl.where(nan, ids, VOCAB))
            first = tl.min(tl.where(excluded != lanes, lanes, K), 0)
            token = tl.where(first == VOCAB, 0, first)
        lane = tl.min(tl.where(ids == token, lanes, K), 0)
        previous = tl.where(lane == K, 0, lane)
        finite = (best > float("-inf")) & (best < float("inf"))
        tl.store(valid + row, finite & (tl.sum(nan.to(tl.int32), 0) == 0))
        tl.store(dest + step + 1, token)


@triton.jit
def _dflash2_greedy_record(
    tokens,
    valid,
    write_slots,
    q,
    sample_ids,
    sentinel,
    STEPS: tl.constexpr,
    VOCAB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    req = row // STEPS
    step = row % STEPS
    slot = tl.load(write_slots + req).to(tl.int64)
    # Only the first trailing padding row publishes to the shared sink.
    if slot == tl.load(write_slots + req - 1, req > 0, -1):
        return
    token = tl.load(tokens + req * (STEPS + 1) + step + 1)
    if tl.program_id(1) == 0:
        tl.store(sample_ids + slot * STEPS + step, token)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mass = tl.where(tl.load(valid + row) != 0, (cols == token).to(tl.float32), sentinel)
    offset = (slot * (STEPS + 1) + step) * VOCAB
    tl.store(q + offset + cols, mass, cols < VOCAB)


def dflash2_greedy_path(
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    anchors: torch.Tensor,
    tokens: torch.Tensor,
    valid: torch.Tensor,
    write_slots: torch.Tensor,
    q: torch.Tensor,
    sample_ids: torch.Tensor,
    sentinel: float,
) -> None:
    """Walk the dense verifier's greedy edges and publish its one-hot rows.

    The selector gives 2 to 32 distinct candidate IDs [B,S,K] and conditional scores
    [B,S,K,K]. Each request starts from lane zero. Write its anchor and S
    tokens to tokens [B,S+1], recording q [pool,S+1,V] and sample_ids [pool,S]
    at write_slots [B]. Active slots are unique. Trailing padding rows share a
    sink, where only the first publishes. Invalid distributions write sentinel
    across the affected q row. All tensors are contiguous. Reuse B*S elements
    of the logits scratch for validity flags, leaving the bonus q row untouched.
    """
    bs, steps, k = candidate_ids.shape
    vocab = q.shape[-1]
    pool = q.shape[0]
    if (
        not 2 <= k <= min(vocab, 32)
        or scores.shape != (bs, steps, k, k)
        or anchors.shape != (bs,)
        or tokens.shape != (bs, steps + 1)
        or valid.numel() < bs * steps
        or write_slots.shape != (bs,)
        or q.shape != (pool, steps + 1, vocab)
        or sample_ids.shape != (pool, steps)
    ):
        raise ValueError("DFlash2 greedy edges, tokens and proposal rows must agree")
    for tensor in (
        candidate_ids,
        scores,
        anchors,
        tokens,
        valid,
        write_slots,
        q,
        sample_ids,
    ):
        if not tensor.is_contiguous() or tensor.device != q.device:
            raise ValueError("DFlash2 greedy tensors must be contiguous on one device")
    if not bs or not steps:
        return
    _dflash2_greedy_walk[(bs,)](
        candidate_ids,
        scores,
        anchors,
        tokens,
        valid,
        STEPS=steps,
        K=k,
        PAD=triton.next_power_of_2(k),
        VOCAB=vocab,
        num_warps=1,
    )
    block = 1024
    _dflash2_greedy_record[(bs * steps, triton.cdiv(vocab, block))](
        tokens,
        valid,
        write_slots,
        q,
        sample_ids,
        sentinel,
        STEPS=steps,
        VOCAB=vocab,
        BLOCK=block,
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
    if SINGLE_STEP:
        # Carry a non-finite prefix across launches. Later draws still use
        # their own scores, but the whole chain must be invalidated together.
        if start_step > 0:
            proposal = proposal & (tl.load(slot_ptr + node_base + start_step) >= 0)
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
        best_lane = tl.min(tl.where(row == row_max, lanes, TOP_K), axis=0)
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

        tl.store(q_ptr + table_base + lanes, q_out, mask=lane_ok)
        tl.store(q_ids_ptr + table_base + lanes, ids, mask=lane_ok)
        tl.store(pos_ptr + table_row * (NUM_STEPS + 1) + step + 1, lane.to(tl.int32))
        token = tl.load(candidate_ids_ptr + step_base + lane).to(tl.int32)
        tl.store(
            tokens_ptr + tokens_base + step + 1,
            tl.minimum(tl.maximum(token, 0), max_token_id),
        )
        previous = lane

    if SINGLE_STEP:
        tl.store(
            slot_ptr + node_base + start_step + 1, tl.where(proposal, start_step, -1)
        )
        if (start_step == NUM_STEPS - 1) & ~proposal:
            for prior in tl.static_range(NUM_STEPS - 1):
                tl.store(slot_ptr + node_base + prior + 1, -1)
    else:
        for node in tl.static_range(NUM_STEPS):
            tl.store(slot_ptr + node_base + node + 1, tl.where(proposal, node, -1))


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
    api_name: str,
) -> torch.Tensor:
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
        top_p_pool,
        seed_pool,
        valid_cache_lengths,
        tokens,
        table_rows,
        q,
        q_ids,
        pos,
        slot,
    )
    if not all(tensor.device.type == "cuda" for tensor in tensors):
        raise ValueError(f"{api_name} requires CUDA tensors")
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
) -> torch.Tensor:
    """Sample one prefix-conditioned step into the sparse draft-q tables.

    Uses the same sampling rules, Gumbel noise stream, and table layout as
    :func:`dflash2_sample_path`, but consumes one ``[bs, K]`` score row
    conditioned on the realized prefix at ``step``. Call in order from ``0``
    through ``L - 1`` with the same ``tokens`` and tables; chain validity
    (including non-finite score invalidation) carries across launches via
    ``slot``, and only the completed chain can be verified.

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
        api_name="dflash2_sample_step",
    )
