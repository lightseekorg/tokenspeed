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

"""Greedy DSpark block sampling over a vocabulary-sharded head.

Each block step adds the Markov bigram bias of the previous token to that
step's base logits and takes the argmax over the whole vocabulary. The head is
sharded over tensor-parallel ranks, so a step is one kernel per rank plus one
all-gather: the kernel scores this rank's vocabulary tiles and emits one packed
``(logit, token)`` candidate per tile; every rank gathers every rank's
candidates, and the next step's kernel (or the final resolve) reduces them to
the winning token. Packing the ordered logit bits above the negated token id
makes a plain integer max pick the largest logit and, on ties, the lowest
token id -- ``torch.argmax`` semantics over the concatenated shards.

The bias is a tensor-core dot of the previous token's BF16 bigram row against
the BF16 projection shard: BF16 products are exact in FP32, so this matches
the reference's FP32 GEMM over BF16-valued weights up to accumulation order.

``dspark_markov_shard_logits`` writes one step's biased shard logits for a
sampled walk, rounded as the unfused path rounds them: the bias to the
logits' dtype, then its sum with the base logits.
"""

from __future__ import annotations

import os

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import current_platform

__all__ = [
    "dspark_block_candidate_tiles",
    "dspark_block_greedy_ascend_supported",
    "dspark_block_greedy_ascend",
    "dspark_block_greedy_resolve",
    "dspark_block_greedy_step",
    "dspark_markov_shard_logits",
    "verify_chain_greedy_triton",
]

_INT64_MIN = tl.constexpr(-(1 << 63))
_LOW32 = tl.constexpr(0xFFFFFFFF)
# Rows per program, also the M of the bias dot; the vocabulary entries one
# program scores into one candidate; the N of one dot inside that tile.
_ROWS = 16
_BLOCK_V = 256
_SUB_V = 128
# Shard columns per program of the sampled walk's logits.
_LOGITS_V = 64


def dspark_block_candidate_tiles(local_vocab: int) -> int:
    """Return how many candidates one rank emits per row for ``local_vocab``."""
    if local_vocab <= 0:
        raise ValueError(f"local_vocab must be positive, got {local_vocab}")
    return triton.cdiv(local_vocab, _BLOCK_V)


@triton.jit
def _orderable_key(values):
    """Map FP32 to int32 so integer order equals floating-point order."""
    bits = values.to(tl.int32, bitcast=True)
    return tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)


@triton.jit
def _resolve_rows(
    candidates_ptr,
    rank_stride,
    row_offsets,
    row_mask,
    TP: tl.constexpr,
    TP_PAD: tl.constexpr,
    N_TILES: tl.constexpr,
    N_TILES_PAD: tl.constexpr,
):
    """Reduce ``[TP, rows, N_TILES]`` packed candidates, ranks ``rank_stride``
    words apart, to token ids."""
    tp_offsets = tl.arange(0, TP_PAD)
    tile_offsets = tl.arange(0, N_TILES_PAD)
    offsets = (
        tp_offsets[:, None, None].to(tl.int64) * rank_stride
        + row_offsets[None, :, None] * N_TILES
        + tile_offsets[None, None, :]
    )
    mask = (
        (tp_offsets < TP)[:, None, None]
        & row_mask[None, :, None]
        & (tile_offsets < N_TILES)[None, None, :]
    )
    packed = tl.load(candidates_ptr + offsets, mask=mask, other=_INT64_MIN)
    best = tl.max(tl.max(packed, axis=2), axis=0)
    return (_LOW32 - (best & _LOW32)).to(tl.int32)


@triton.jit
def _block_step_kernel(
    base_ptr,
    base_row_stride,
    anchor_ptr,
    anchor_stride,
    candidates_ptr,
    candidates_rank_stride,
    previous_out_ptr,
    out_row_stride,
    embedding_ptr,
    projection_ptr,
    partials_ptr,
    rows,
    num_valid,
    vocab_start,
    vocab_size,
    RANK: tl.constexpr,
    RANK_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    SUB_V: tl.constexpr,
    TP: tl.constexpr,
    TP_PAD: tl.constexpr,
    N_TILES: tl.constexpr,
    N_TILES_PAD: tl.constexpr,
    RESOLVE_PREVIOUS: tl.constexpr,
):
    tile = tl.program_id(0)
    row_offsets = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    row_mask = row_offsets < rows
    if RESOLVE_PREVIOUS:
        previous = _resolve_rows(
            candidates_ptr,
            candidates_rank_stride,
            row_offsets,
            row_mask,
            TP,
            TP_PAD,
            N_TILES,
            N_TILES_PAD,
        )
        if tile == 0:
            tl.store(
                previous_out_ptr + row_offsets * out_row_stride, previous, mask=row_mask
            )
    else:
        previous = tl.load(
            anchor_ptr + row_offsets * anchor_stride, mask=row_mask, other=0
        ).to(tl.int32)
    # Graph padding rows carry arbitrary anchors; keep their gathers in bounds.
    previous = tl.minimum(tl.maximum(previous, 0), vocab_size - 1)

    rank_offsets = tl.arange(0, RANK_PAD)
    rank_mask = rank_offsets < RANK
    bigram = tl.load(
        embedding_ptr + previous.to(tl.int64)[:, None] * RANK + rank_offsets[None, :],
        mask=row_mask[:, None] & rank_mask[None, :],
        other=0.0,
    )
    best = tl.full((ROWS,), _INT64_MIN, tl.int64)
    for sub in tl.static_range(0, BLOCK_V, SUB_V):
        vocab_offsets = tile * BLOCK_V + sub + tl.arange(0, SUB_V)
        vocab_mask = vocab_offsets < num_valid
        weight = tl.load(
            projection_ptr
            + vocab_offsets.to(tl.int64)[:, None] * RANK
            + rank_offsets[None, :],
            mask=vocab_mask[:, None] & rank_mask[None, :],
            other=0.0,
        )
        bias = tl.dot(bigram, tl.trans(weight))
        base = tl.load(
            base_ptr + row_offsets[:, None] * base_row_stride + vocab_offsets[None, :],
            mask=row_mask[:, None] & vocab_mask[None, :],
            other=float("-inf"),
        )
        token_rank = _LOW32 - (vocab_start + vocab_offsets).to(tl.int64)
        key = (_orderable_key(base + bias).to(tl.int64) << 32) | token_rank[None, :]
        key = tl.where(vocab_mask[None, :], key, _INT64_MIN)
        best = tl.maximum(best, tl.max(key, axis=1))
    tl.store(partials_ptr + row_offsets * N_TILES + tile, best, mask=row_mask)


@triton.jit
def _block_resolve_kernel(
    candidates_ptr,
    candidates_rank_stride,
    out_ptr,
    out_row_stride,
    rows,
    ROWS: tl.constexpr,
    TP: tl.constexpr,
    TP_PAD: tl.constexpr,
    N_TILES: tl.constexpr,
    N_TILES_PAD: tl.constexpr,
):
    row_offsets = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = row_offsets < rows
    tokens = _resolve_rows(
        candidates_ptr,
        candidates_rank_stride,
        row_offsets,
        row_mask,
        TP,
        TP_PAD,
        N_TILES,
        N_TILES_PAD,
    )
    tl.store(out_ptr + row_offsets * out_row_stride, tokens, mask=row_mask)


def _check_candidates(candidates: torch.Tensor, rows: int, n_tiles: int) -> int:
    if candidates.ndim != 3 or candidates.shape[1:] != (rows, n_tiles):
        raise ValueError(
            f"candidates shape {tuple(candidates.shape)} must be "
            f"[tp, {rows}, {n_tiles}]"
        )
    # Ranks may lie further apart than ``rows`` rows: a gather padded to an
    # aligned row count leaves each rank's padding row between them.
    if (
        candidates.dtype != torch.int64
        or candidates.stride(2) != 1
        or candidates.stride(1) != n_tiles
        or candidates.stride(0) < rows * n_tiles
    ):
        raise ValueError("candidates must be an int64 tensor with contiguous ranks")
    return candidates.shape[0]


def _span_bytes(candidates: torch.Tensor) -> int:
    """Bytes from the first to past the last element of ``candidates``."""
    tp, rows, n_tiles = candidates.shape
    return ((tp - 1) * candidates.stride(0) + rows * n_tiles) * 8


def _check_output_column(output: torch.Tensor, rows: int, block: int) -> None:
    if output.shape != (rows, block):
        raise ValueError(f"output shape {tuple(output.shape)} must be {(rows, block)}")
    if output.dtype != torch.int32 or output.stride(1) != 1:
        raise ValueError("output must be int32 with contiguous rows")


def dspark_block_greedy_step(
    base_logits: torch.Tensor,
    step: int,
    anchor_ids: torch.Tensor,
    candidates: torch.Tensor,
    embedding: torch.Tensor,
    projection: torch.Tensor,
    vocab_start: int,
    num_valid: int,
    partials: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Score this rank's vocabulary shard for one block step.

    Args:
        base_logits: ``[rows, block, local_vocab]`` FP32 base logits of this
            rank's shard; column ``v`` is token ``vocab_start + v``.
        step: Block step in ``[0, block)`` being scored.
        anchor_ids: ``[rows]`` int32/int64 tokens preceding step 0, in any
            stride (the drafters pass a column of their token table); read
            only when ``step == 0``.
        candidates: ``[tp, rows, n_tiles]`` int64 candidates gathered after
            the previous step, each rank's rows contiguous; read only when
            ``step > 0``, and then disjoint from ``partials``.
        embedding: ``[vocab, rank]`` BF16 replicated bigram table.
        projection: ``[padded_local_vocab, rank]`` BF16 projection shard whose
            row ``v`` belongs to token ``vocab_start + v``.
        vocab_start: First token id of this rank's shard.
        num_valid: Shard columns that are real tokens; the rest are padding.
        partials: ``[rows, n_tiles]`` int64 destination for this rank's packed
            candidates.
        output: ``[rows, block]`` int32 block tokens; column ``step - 1``
            receives the previous step's winner when ``step > 0``.

    Returns:
        None. ``partials`` and, for ``step > 0``, one ``output`` column are
        written in place.

    Raises:
        ValueError: A tensor is not the shape, dtype or layout the kernel
            indexes with, or ``step`` is outside the block.
    """
    if base_logits.ndim != 3 or base_logits.dtype != torch.float32:
        raise ValueError("base_logits must be a 3D FP32 tensor")
    if base_logits.stride(2) != 1:
        raise ValueError("base_logits vocabulary axis must be contiguous")
    rows, block, local_vocab = base_logits.shape
    if not 0 <= step < block:
        raise ValueError(f"step {step} is outside the block of {block}")
    if base_logits.stride(1) != local_vocab:
        raise ValueError("base_logits steps must be contiguous")
    if embedding.ndim != 2 or projection.ndim != 2:
        raise ValueError("embedding and projection must be 2D")
    rank = embedding.shape[1]
    if projection.shape[1] != rank:
        raise ValueError(
            f"projection rank {projection.shape[1]} must match embedding rank {rank}"
        )
    if embedding.dtype != torch.bfloat16 or projection.dtype != torch.bfloat16:
        raise ValueError("embedding and projection must be BF16")
    if not (embedding.is_contiguous() and projection.is_contiguous()):
        raise ValueError("embedding and projection must be contiguous")
    if not 0 < num_valid <= local_vocab or num_valid > projection.shape[0]:
        raise ValueError(
            f"num_valid {num_valid} must lie in (0, {local_vocab}] and fit the "
            f"projection shard of {projection.shape[0]} rows"
        )
    if anchor_ids.shape != (rows,) or anchor_ids.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError(f"anchor_ids must be [{rows}] int32/int64")
    n_tiles = dspark_block_candidate_tiles(local_vocab)
    tp = _check_candidates(candidates, rows, n_tiles)
    if partials.shape != (rows, n_tiles) or partials.dtype != torch.int64:
        raise ValueError(f"partials must be [{rows}, {n_tiles}] int64")
    if not partials.is_contiguous():
        raise ValueError("partials must be contiguous")
    # Programs read every previous candidate while others already write their
    # tile; the two buffers must not share memory.
    if step > 0 and (
        candidates.data_ptr() < partials.data_ptr() + partials.numel() * 8
        and partials.data_ptr() < candidates.data_ptr() + _span_bytes(candidates)
    ):
        raise ValueError("candidates and partials must not overlap")
    _check_output_column(output, rows, block)
    if rows == 0:
        return

    previous_out = output[:, step - 1] if step > 0 else output[:, 0]
    grid = (n_tiles, triton.cdiv(rows, _ROWS))
    _block_step_kernel[grid](
        base_logits[:, step],
        base_logits.stride(0),
        anchor_ids,
        anchor_ids.stride(0),
        candidates,
        candidates.stride(0),
        previous_out,
        output.stride(0),
        embedding,
        projection,
        partials,
        rows,
        num_valid,
        vocab_start,
        embedding.shape[0],
        RANK=rank,
        RANK_PAD=max(16, triton.next_power_of_2(rank)),
        ROWS=_ROWS,
        BLOCK_V=_BLOCK_V,
        SUB_V=64 if base_logits.device.type == "npu" else _SUB_V,
        TP=tp,
        TP_PAD=triton.next_power_of_2(tp),
        N_TILES=n_tiles,
        N_TILES_PAD=triton.next_power_of_2(n_tiles),
        RESOLVE_PREVIOUS=step > 0,
        num_warps=4,
    )


def dspark_block_greedy_resolve(
    candidates: torch.Tensor,
    output: torch.Tensor,
    step: int,
) -> None:
    """Write the winners of the gathered ``candidates`` into ``output[:, step]``.

    Args:
        candidates: ``[tp, rows, n_tiles]`` int64 candidates gathered after
            step ``step``, each rank's rows contiguous.
        output: ``[rows, block]`` int32 block tokens.
        step: Column of ``output`` to fill, normally the last block step.

    Returns:
        None. One ``output`` column is written in place.

    Raises:
        ValueError: A tensor is not the shape, dtype or layout the kernel
            indexes with, or ``step`` is outside the block.
    """
    if candidates.ndim != 3:
        raise ValueError("candidates must be [tp, rows, n_tiles]")
    _, rows, n_tiles = candidates.shape
    tp = _check_candidates(candidates, rows, n_tiles)
    if output.ndim != 2 or not 0 <= step < output.shape[1]:
        raise ValueError(f"step {step} is outside the output block")
    _check_output_column(output, rows, output.shape[1])
    if rows == 0:
        return
    _block_resolve_kernel[(triton.cdiv(rows, _ROWS),)](
        candidates,
        candidates.stride(0),
        output[:, step],
        output.stride(0),
        rows,
        ROWS=_ROWS,
        TP=tp,
        TP_PAD=triton.next_power_of_2(tp),
        N_TILES=n_tiles,
        N_TILES_PAD=triton.next_power_of_2(n_tiles),
        num_warps=4,
    )


def _dspark_block_greedy_ascend_weights_supported(
    device: torch.device,
    embedding: torch.Tensor,
    projection: torch.Tensor,
    local_vocab: int,
    num_valid: int,
    tp_size: int,
) -> bool:
    """Shared eligibility checks for Ascend 950 DeepGEMM greedy DSpark walks."""
    return (
        tp_size == 1
        and device.type == "npu"
        and current_platform().is_ascend_950
        and has_optional_package("deep_gemm")
        and local_vocab > 0
        and local_vocab % 32 == 0
        and embedding.ndim == 2
        and projection.ndim == 2
        and embedding.dtype == torch.bfloat16
        and projection.dtype == torch.bfloat16
        and embedding.is_contiguous()
        and projection.is_contiguous()
        and num_valid > 0
        and num_valid <= local_vocab
        and num_valid <= projection.shape[0]
        and num_valid % 32 == 0
        and embedding.shape[1] == projection.shape[1]
        and embedding.shape[1] % 64 == 0
    )


def dspark_block_greedy_ascend_prefers_step_major(
    device: torch.device,
    embedding: torch.Tensor,
    projection: torch.Tensor,
    local_vocab: int,
    num_valid: int,
    tp_size: int,
) -> bool:
    """Whether callers should produce step-major logits for Ascend greedy walks.

    Uses the exact same capability/weight checks as
    :func:`dspark_block_greedy_ascend_supported` so step-major logits are only
    materialized when the Ascend DeepGEMM path is guaranteed to accept them.
    """
    return _dspark_block_greedy_ascend_weights_supported(
        device, embedding, projection, local_vocab, num_valid, tp_size
    )


def dspark_block_greedy_ascend_supported(
    base_logits: torch.Tensor,
    embedding: torch.Tensor,
    projection: torch.Tensor,
    num_valid: int,
    tp_size: int,
) -> bool:
    """Whether Ascend 950 DeepGEMM BF16 accumulation can run the greedy walk."""
    return (
        base_logits.ndim == 3
        and base_logits.dtype == torch.float32
        and base_logits.stride(2) == 1
        and base_logits.stride(0) % 32 == 0
        and _dspark_block_greedy_ascend_weights_supported(
            base_logits.device,
            embedding,
            projection,
            base_logits.shape[2],
            num_valid,
            tp_size,
        )
    )


@triton.jit
def _ascend_markov_gather(
    ids,
    embedding,
    bigram,
    out,
    stride,
    out_stride,
    vocab: tl.constexpr,
    write_winner: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    previous = tl.load(ids + row * stride).to(tl.int32)
    if write_winner:
        tl.store(out + row * out_stride, previous)
    pos = tl.minimum(tl.maximum(previous, 0), vocab - 1)
    cols = tl.arange(0, 256)
    x = tl.load(embedding + pos * 256 + cols)
    tl.store(bigram + row * 256 + cols, x)


@triton.jit(do_not_specialize=["rows", "stride"])
def _ascend_markov_last(ids, out, stride, rows, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(ids + i, i < rows, 0)
    tl.store(out + i * stride, v.to(tl.int32), i < rows)


def dspark_block_greedy_ascend(
    base_logits: torch.Tensor,
    anchor_ids: torch.Tensor,
    embedding: torch.Tensor,
    projection: torch.Tensor,
    vocab_start: int,
    num_valid: int,
    output: torch.Tensor,
    *,
    mutate_logits: bool = False,
) -> None:
    """Run TP1 greedy DSpark block sampling via Ascend DeepGEMM BF16 accumulation."""
    from tokenspeed_kernel_npu.ops.fp8_projection import ascend_deepgemm_bf16_add_fp32

    rows, block, _ = base_logits.shape
    _check_output_column(output, rows, block)
    if rows == 0:
        return
    vocab_size = embedding.shape[0]
    proj_slice = projection[:num_valid]
    fused = (
        os.getenv("TOKENSPEED_DSV41_ASCEND_DECODE_FUSION") == "1"
        and vocab_start == 0
        and num_valid <= vocab_size <= 129280
        and embedding.shape[1] == 256
        and anchor_ids.shape == (rows,)
        and anchor_ids.dtype == torch.int32
        and block == 3
        and 0 < rows <= 256
        and embedding.is_contiguous()
    )
    if fused:
        bigram = embedding.new_empty((rows, 256))
        previous_idx = anchor_ids
    else:
        previous_idx = anchor_ids.clamp(0, vocab_size - 1).to(torch.int64)
    for step in range(block):
        if fused:
            _ascend_markov_gather[(rows,)](
                previous_idx,
                embedding,
                bigram,
                output[:, max(0, step - 1)],
                previous_idx.stride(0),
                output.stride(0),
                vocab_size,
                step > 0,
            )
        else:
            bigram = embedding.index_select(0, previous_idx)
        step_logits = base_logits[:, step, :num_valid]
        if not mutate_logits:
            step_logits = step_logits.clone()
        ascend_deepgemm_bf16_add_fp32(bigram, proj_slice, step_logits)
        winner = torch.argmax(step_logits, dim=-1)
        if vocab_start:
            winner = winner + vocab_start
        if fused:
            if step + 1 == block:
                _ascend_markov_last[(triton.cdiv(rows, 64),)](
                    winner,
                    output[:, step],
                    output.stride(0),
                    rows,
                    64,
                )
        else:
            output[:, step].copy_(winner)
        if step + 1 < block:
            previous_idx = (
                winner
                if vocab_start == 0 and num_valid <= vocab_size
                else winner.clamp(0, vocab_size - 1)
            )


@triton.jit(
    do_not_specialize=[
        "BS",
        "N",
        "C0",
        "C1",
        "T0",
        "T1",
        "P0",
        "AI0",
        "AI1",
        "AN0",
        "AM0",
    ]
)
def _verify_chain_greedy_triton_kernel(
    Predicts,
    AcceptIndex,
    AcceptNum,
    Candidates,
    TargetPredict,
    ActiveMask,
    BS,
    N,
    C0,
    C1,
    T0,
    T1,
    P0,
    AI0,
    AI1,
    AN0,
    AM0,
    HAS_MASK: tl.constexpr,
    TILE_N: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    in_bs = b < BS
    if HAS_MASK:
        active = in_bs & (tl.load(ActiveMask + b * AM0, mask=in_bs, other=0) != 0)
    else:
        active = in_bs
    j = tl.arange(0, TILE_N)
    in_n = (j < N) & active
    t = tl.load(TargetPredict + b * T0 + j * T1, mask=in_n, other=0).to(tl.int32)
    c_next = tl.load(
        Candidates + b * C0 + (j + 1) * C1, mask=(j < (N - 1)) & active, other=-1
    ).to(tl.int32)
    is_mismatch = (j < (N - 1)) & (c_next != t)
    prefix_mismatch = tl.cumsum(is_mismatch.to(tl.int32), 0)
    leading = (j < (N - 1)) & (prefix_mismatch == 0)
    num_accepted = tl.sum(leading.to(tl.int32), 0)
    flat = b * N + j.to(tl.int64)
    tl.store(Predicts + flat * P0, t, mask=in_n)
    idx_val = tl.where(j <= num_accepted, flat.to(tl.int32), -1)
    tl.store(AcceptIndex + b * AI0 + j * AI1, idx_val, mask=in_n)
    tl.store(AcceptNum + b * AN0, num_accepted, mask=active)


def verify_chain_greedy_triton(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
    batch_size: int,
    num_draft_tokens: int,
    active_mask: torch.Tensor | None = None,
) -> None:
    """Verify greedy draft chains in one Triton pass (avoids AICPU ops on NPU)."""
    if batch_size <= 0 or num_draft_tokens <= 0:
        return
    tile_n = max(4, triton.next_power_of_2(num_draft_tokens))
    _verify_chain_greedy_triton_kernel[(batch_size,)](
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        target_predict,
        active_mask if active_mask is not None else candidates,
        batch_size,
        num_draft_tokens,
        candidates.stride(0),
        candidates.stride(1),
        target_predict.stride(0),
        target_predict.stride(1),
        predicts.stride(0),
        accept_index.stride(0),
        accept_index.stride(1),
        accept_token_num.stride(0),
        active_mask.stride(0) if active_mask is not None else 0,
        HAS_MASK=active_mask is not None,
        TILE_N=tile_n,
    )


@triton.jit
def _markov_shard_logits_kernel(
    base_ptr,
    base_row_stride,
    previous_ptr,
    previous_stride,
    embedding_ptr,
    embedding_row_stride,
    projection_ptr,
    projection_row_stride,
    out_ptr,
    out_row_stride,
    rows,
    num_cols,
    vocab_size,
    RANK: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tile = tl.program_id(0)
    row_offsets = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    row_mask = row_offsets < rows
    # Row strides scale by the request index: widen before the multiply.
    rows64 = row_offsets.to(tl.int64)
    previous = tl.load(
        previous_ptr + rows64 * previous_stride, mask=row_mask, other=0
    ).to(tl.int64)
    # Graph padding rows carry arbitrary tokens; keep their gathers in bounds.
    previous = tl.minimum(tl.maximum(previous, 0), vocab_size - 1)
    vocab_offsets = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    vocab_mask = vocab_offsets < num_cols
    bias = tl.zeros((ROWS, BLOCK_V), tl.float32)
    for k in tl.static_range(0, RANK, BLOCK_K):
        rank_offsets = k + tl.arange(0, BLOCK_K)
        rank_mask = rank_offsets < RANK
        bigram = tl.load(
            embedding_ptr
            + previous[:, None] * embedding_row_stride
            + rank_offsets[None, :],
            mask=row_mask[:, None] & rank_mask[None, :],
            other=0.0,
        )
        weight = tl.load(
            projection_ptr
            + vocab_offsets.to(tl.int64)[:, None] * projection_row_stride
            + rank_offsets[None, :],
            mask=vocab_mask[:, None] & rank_mask[None, :],
            other=0.0,
        )
        bias = tl.dot(bigram, tl.trans(weight), bias)
    mask = row_mask[:, None] & vocab_mask[None, :]
    base = tl.load(
        base_ptr + rows64[:, None] * base_row_stride + vocab_offsets[None, :],
        mask=mask,
        other=0.0,
    )
    dtype = out_ptr.dtype.element_ty
    logits = (base.to(tl.float32) + bias.to(dtype).to(tl.float32)).to(dtype)
    tl.store(
        out_ptr + rows64[:, None] * out_row_stride + vocab_offsets[None, :],
        logits,
        mask=mask,
    )


def dspark_markov_shard_logits(
    base_logits: torch.Tensor,
    previous: torch.Tensor,
    embedding: torch.Tensor,
    projection: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Write one sampled walk step's shard logits: base logits plus the Markov bias.

    ``out = round(base_logits + round(embedding[previous] @ projection.T))``,
    each round to the logits' dtype and the dot accumulated in FP32, as the
    unfused path's GEMM and add compute it up to accumulation order.

    Args:
        base_logits: ``[rows, columns]`` BF16 base logits of this rank's shard,
            unit column stride.
        previous: ``[rows]`` int32/int64 tokens the step conditions on, in any
            stride (the drafters pass a column of their token table); clamped
            into the embedding.
        embedding: ``[vocab, rank]`` BF16 bigram table, unit column stride.
        projection: ``[columns, rank]`` BF16 projection rows of the shard's
            columns, unit column stride.
        out: ``[rows, columns]`` BF16 destination, unit column stride.

    Returns:
        None. ``out`` is written in place.

    Raises:
        ValueError: A tensor is not the shape, dtype or layout the kernel
            indexes with.
    """
    if base_logits.ndim != 2 or out.shape != base_logits.shape:
        raise ValueError(
            f"base_logits and out must be the same 2D shape, got "
            f"{tuple(base_logits.shape)} and {tuple(out.shape)}"
        )
    rows, columns = base_logits.shape
    tensors = (base_logits, embedding, projection, out)
    if any(t.dtype != torch.bfloat16 for t in tensors):
        raise ValueError("base_logits, embedding, projection and out must be BF16")
    if embedding.ndim != 2 or projection.ndim != 2:
        raise ValueError("embedding and projection must be 2D")
    rank = embedding.shape[1]
    if projection.shape != (columns, rank):
        raise ValueError(
            f"projection must be [{columns}, {rank}], got {tuple(projection.shape)}"
        )
    if any(t.stride(1) != 1 for t in tensors):
        raise ValueError("every tensor's last axis must be contiguous")
    if previous.shape != (rows,) or previous.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"previous must be [{rows}] int32/int64")
    if rows == 0:
        return
    # One row tile reads the projection once; 64 rows take a narrower rank slice.
    tile_rows = min(64, max(_ROWS, triton.next_power_of_2(rows)))
    grid = (triton.cdiv(columns, _LOGITS_V), triton.cdiv(rows, tile_rows))
    _markov_shard_logits_kernel[grid](
        base_logits,
        base_logits.stride(0),
        previous,
        previous.stride(0),
        embedding,
        embedding.stride(0),
        projection,
        projection.stride(0),
        out,
        out.stride(0),
        rows,
        columns,
        embedding.shape[0],
        RANK=rank,
        ROWS=tile_rows,
        BLOCK_V=_LOGITS_V,
        BLOCK_K=128 if tile_rows <= 32 else 64,
        num_warps=4,
    )
