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

"""Draft sampling with pool-indexed FP32 proposal recording."""

from dataclasses import dataclass

import torch
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

DRAFT_SAMPLE_BLOCK = 1024
CANONICAL_DRAFT_BLOCK = 2048


@dataclass(frozen=True)
class CanonicalDraftSampleWorkspace:
    temperatures: torch.Tensor
    finite_partials: torch.Tensor
    slots_i32: torch.Tensor
    offsets: torch.Tensor
    tokens: torch.Tensor
    local_ids: torch.Tensor
    local_scores: torch.Tensor
    seeds: torch.Tensor


@dataclass(frozen=True)
class DraftSampleWorkspace:
    partial_stats: torch.Tensor
    partial_ids: torch.Tensor
    normalizers: torch.Tensor
    probability_order: str
    canonical: CanonicalDraftSampleWorkspace | None


def draft_sample_workspace(
    max_rows: int,
    vocab_size: int,
    device: torch.device | str,
    *,
    probability_order: str,
    pool_rows: int,
) -> DraftSampleWorkspace:
    """Allocate reusable sampling scratch for up to ``max_rows`` logits rows.

    Args:
        max_rows: Maximum batch rows served by the sampler.
        vocab_size: Number of draft vocabulary columns.
        device: Device holding the logits and recorded probabilities.
        probability_order: ``canonical`` preserves the existing softmax,
            Gumbel and argmax leaves; ``tiled`` uses the tiled fused recipe.
        pool_rows: Number of slots in the parameter pools.

    Returns:
        Tile reductions and row normalizers; no vocabulary-sized temporary.
    """
    if probability_order not in ("canonical", "tiled"):
        raise ValueError(f"Unknown draft probability order: {probability_order}")
    canonical = None
    if probability_order == "canonical":
        from tokenspeed_kernel.ops.sampling.triton.gumbel import gumbel_scratch_shape

        shape = gumbel_scratch_shape(max_rows, vocab_size)
        canonical = CanonicalDraftSampleWorkspace(
            torch.empty(max_rows, dtype=torch.float32, device=device),
            torch.empty(
                (
                    max_rows,
                    (vocab_size + CANONICAL_DRAFT_BLOCK - 1) // CANONICAL_DRAFT_BLOCK,
                ),
                dtype=torch.int32,
                device=device,
            ),
            torch.empty(max_rows, dtype=torch.int32, device=device),
            torch.zeros(max(pool_rows, max_rows), dtype=torch.int64, device=device),
            torch.empty(max_rows, dtype=torch.int32, device=device),
            torch.empty(shape, dtype=torch.int32, device=device),
            torch.empty(shape, dtype=torch.float32, device=device),
            torch.empty(max_rows, dtype=torch.int64, device=device),
        )
    # Canonical sampling uses its own reductions; retain only the row capacity.
    tiles = (
        (vocab_size + DRAFT_SAMPLE_BLOCK - 1) // DRAFT_SAMPLE_BLOCK
        if probability_order == "tiled"
        else 0
    )
    return DraftSampleWorkspace(
        torch.empty((max_rows, tiles, 3), dtype=torch.float32, device=device),
        torch.empty((max_rows, tiles), dtype=torch.int32, device=device),
        torch.empty((max_rows, 2 if tiles else 0), dtype=torch.float32, device=device),
        probability_order,
        canonical,
    )


@dataclass(frozen=True)
class DraftGreedyWorkspace:
    keys: torch.Tensor
    arrivals: torch.Tensor


def draft_greedy_workspace(
    max_rows: int, device: torch.device | str
) -> DraftGreedyWorkspace:
    """Allocate the per-row key and arrival counter of :func:`draft_greedy_step`.

    Both start at zero, and every step leaves its rows at zero again.
    """
    return DraftGreedyWorkspace(
        torch.zeros(max_rows, dtype=torch.uint64, device=device),
        torch.zeros(max_rows, dtype=torch.int32, device=device),
    )


def draft_greedy_step(
    logits: torch.Tensor,
    workspace: DraftGreedyWorkspace,
    *,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    next_embedding: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """The greedy proposal of :func:`draft_sample_and_record`, without recording q.

    For point proposals, where a token ID is the whole distribution. The token
    is the tiled sampler's greedy draw: the lowest column holding the row's
    largest non-NaN biased logit, or 0 for a row without one.

    Args:
        logits: Floating-point ``[B, V]`` logits.
        workspace: From :func:`draft_greedy_workspace`, with at least ``B`` rows.
        bias: Optional ``[B, V]`` additive bias, rounded to the logits dtype.
        out: Int32 or int64 ``[B]`` destination; may be strided.
        next_embedding: Optional ``([vocab, rank] table, [B, rank] destination)``.
            Only the embedding lookup clamps the token.

    Returns:
        ``out``.
    """
    if logits.ndim != 2:
        raise ValueError("greedy draft logits must have shape [B, V]")
    if bias is not None and bias.shape != logits.shape:
        raise ValueError("draft bias must have the same shape as logits")
    bs = logits.shape[0]
    if tuple(out.shape) != (bs,) or bs > workspace.arrivals.shape[0]:
        raise ValueError("greedy draft output must be [B] within the workspace rows")
    if next_embedding is not None:
        table, dest = next_embedding
        if dest.shape != (bs, table.shape[1]):
            raise ValueError("next embedding requires one [rank] row per proposal")
    if bs == 0:
        return out
    return select_kernel(
        "sampling",
        "draft_greedy_step",
        format_signature(logits=dense_tensor_format(logits.dtype)),
    )(logits, workspace, bias=bias, out=out, next_embedding=next_embedding)


def draft_greedy_shard_keys(
    logits: torch.Tensor,
    workspace: DraftGreedyWorkspace,
    *,
    bias: torch.Tensor | None,
    vocab_start: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Each row's :func:`draft_greedy_step` key over one vocabulary shard.

    A key orders the row's largest non-NaN biased logit, then its lowest
    global id; a row without one keeps a key that every other outranks. The
    largest key over all shards is the greedy draw over their columns, which
    :func:`draft_greedy_pick` decodes.

    Args:
        logits: Floating-point ``[B, V]`` logits of the shard.
        workspace: From :func:`draft_greedy_workspace`, with at least ``B`` rows.
        bias: Optional ``[B, V]`` additive bias, rounded to the logits dtype.
        vocab_start: Global id of the shard's column 0.
        out: Contiguous int64 ``[B]`` destination of the keys' bits.

    Returns:
        ``out``.
    """
    if logits.ndim != 2:
        raise ValueError("greedy draft logits must have shape [B, V]")
    if bias is not None and bias.shape != logits.shape:
        raise ValueError("draft bias must have the same shape as logits")
    bs = logits.shape[0]
    if (
        tuple(out.shape) != (bs,)
        or out.dtype != torch.int64
        or not out.is_contiguous()
        or bs > workspace.arrivals.shape[0]
    ):
        raise ValueError(
            "greedy draft keys must be contiguous int64 [B] within the workspace rows"
        )
    if not 0 <= vocab_start <= 2**31 - 1 - logits.shape[1]:
        raise ValueError("greedy draft ids must fit in int32")
    if bs == 0:
        return out
    return select_kernel(
        "sampling",
        "draft_greedy_shard_keys",
        format_signature(logits=dense_tensor_format(logits.dtype)),
    )(logits, workspace, bias=bias, vocab_start=vocab_start, out=out)


def draft_greedy_pick(
    keys: torch.Tensor,
    *,
    out: torch.Tensor,
    next_embedding: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """The greedy draw over every shard: the token of each row's largest key.

    Args:
        keys: Int64 ``[R, B]`` keys of :func:`draft_greedy_shard_keys`, one row
            per shard, each contiguous.
        out: Int32 or int64 ``[B]`` destination; may be strided. A row no shard
            has a non-NaN logit for gets 0.
        next_embedding: Optional ``([vocab, rank] table, [B, rank] destination)``.
            Only the embedding lookup clamps the token.

    Returns:
        ``out``.
    """
    if keys.ndim != 2 or keys.dtype != torch.int64 or keys.stride(1) != 1:
        raise ValueError("greedy draft keys must be int64 [R, B] rows")
    bs = keys.shape[1]
    if tuple(out.shape) != (bs,):
        raise ValueError("greedy draft output must be [B]")
    if next_embedding is not None:
        table, dest = next_embedding
        if dest.shape != (bs, table.shape[1]):
            raise ValueError("next embedding requires one [rank] row per proposal")
    if bs == 0:
        return out
    return select_kernel(
        "sampling",
        "draft_greedy_pick",
        format_signature(keys=dense_tensor_format(keys.dtype)),
    )(keys, out=out, next_embedding=next_embedding)


def draft_markov_shard_keys(
    logits: torch.Tensor,
    previous: torch.Tensor,
    embedding: torch.Tensor,
    projection: torch.Tensor,
    workspace: DraftGreedyWorkspace,
    *,
    vocab_start: int,
    tokens_out: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """One greedy step of a Markov walk over one vocabulary shard.

    The step continues from ``previous``: the anchor ids (a negative padding
    id records as 0), or the keys every shard emitted for the step before,
    whose greedy draw :func:`draft_greedy_pick` would take. It records those
    tokens in ``tokens_out``, adds the Markov bias ``embedding[token] @
    projection.T`` (the token clamped to the table, the bias rounded to the
    projection's dtype; columns past ``projection`` take none) to ``logits``,
    and writes each row's :func:`draft_greedy_shard_keys` key of the biased
    logits to ``out`` with its top bit flipped: the int64 MAX of the keys
    over every shard (an all-reduce MAX) is their greedy draw, which
    :func:`draft_markov_pick` and the next step decode. This is
    ``prepare_draft_anchor`` (or the pick with its next embedding), the bias
    GEMM and the shard keys of one step; fused implementations differ only in
    the bias's FP32 summation order.

    Args:
        logits: ``[B, V]`` base logits of the shard, unit column stride.
        previous: Int32/int64 ``[B]`` anchor ids in any stride, or int64
            ``[R, B]`` keys of this op from every shard (or their MAX, R = 1)
            with contiguous rows.
        embedding: ``[vocab, rank]`` contiguous Markov table.
        projection: ``[P, rank]`` contiguous projection rows of the shard's
            first ``P <= V`` columns, in ``embedding``'s dtype.
        workspace: From :func:`draft_greedy_workspace`, with at least ``B`` rows.
        vocab_start: Global id of the shard's column 0.
        tokens_out: ``[B]`` int32/int64 destination of the previous tokens;
            may be strided.
        out: Contiguous int64 ``[B]`` destination of the keys. It may be
            ``previous`` itself (``[1, B]`` keys).

    Returns:
        ``out``.
    """
    if logits.ndim != 2 or logits.stride(1) != 1:
        raise ValueError("Markov walk logits must be [B, V] with unit column stride")
    bs, columns = logits.shape
    if embedding.ndim != 2 or projection.ndim != 2:
        raise ValueError("Markov embedding and projection must be 2D")
    rank = embedding.shape[1]
    if (
        projection.shape[1] != rank
        or not 0 < projection.shape[0] <= columns
        or projection.dtype != embedding.dtype
        or not (embedding.is_contiguous() and projection.is_contiguous())
    ):
        raise ValueError(
            f"Markov projection must be contiguous [P <= {columns}, {rank}] rows "
            "in the embedding's dtype"
        )
    if previous.ndim == 1:
        if previous.shape != (bs,) or previous.dtype not in (torch.int32, torch.int64):
            raise ValueError("Markov walk anchors must be int32/int64 [B]")
    elif (
        previous.ndim != 2
        or previous.shape[1] != bs
        or previous.dtype != torch.int64
        or previous.stride(1) != 1
    ):
        raise ValueError("Markov walk keys must be int64 [R, B] rows")
    if tokens_out.shape != (bs,) or tokens_out.dtype not in (torch.int32, torch.int64):
        raise ValueError("Markov walk tokens must be int32/int64 [B]")
    if (
        tuple(out.shape) != (bs,)
        or out.dtype != torch.int64
        or not out.is_contiguous()
        or bs > workspace.arrivals.shape[0]
    ):
        raise ValueError(
            "Markov walk keys must be contiguous int64 [B] within the workspace rows"
        )
    if not 0 <= vocab_start <= 2**31 - 1 - columns:
        raise ValueError("Markov walk ids must fit in int32")
    if bs == 0:
        return out
    return select_kernel(
        "sampling",
        "draft_markov_shard_keys",
        format_signature(logits=dense_tensor_format(logits.dtype)),
        traits={"rank_multiple_of_32": rank % 32 == 0},
    )(
        logits,
        previous,
        embedding,
        projection,
        workspace,
        vocab_start=vocab_start,
        tokens_out=tokens_out,
        out=out,
    )


def draft_markov_pick(keys: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    """The greedy draw of :func:`draft_markov_shard_keys` keys over every shard.

    Args:
        keys: Int64 ``[R, B]`` keys, one row per shard (or their MAX, R = 1),
            each contiguous.
        out: Int32 or int64 ``[B]`` destination; may be strided. A row no shard
            has a non-NaN logit for gets 0.

    Returns:
        ``out``.
    """
    if keys.ndim != 2 or keys.dtype != torch.int64 or keys.stride(1) != 1:
        raise ValueError("Markov walk keys must be int64 [R, B] rows")
    if tuple(out.shape) != (keys.shape[1],):
        raise ValueError("Markov walk output must be [B]")
    if keys.shape[1] == 0:
        return out
    return select_kernel(
        "sampling",
        "draft_markov_pick",
        format_signature(keys=dense_tensor_format(keys.dtype)),
    )(keys, out=out)


def prepare_draft_anchor(
    table: torch.Tensor, anchors: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Copy the anchor tokens and gather their Markov embeddings.

    Args:
        table: Markov weights shaped ``[vocab, rank]``.
        anchors: Strided anchor IDs shaped ``[batch]``.
        out: First column of the proposal block. Negative padding IDs become
            zero, but IDs beyond the Markov vocabulary are clamped only for lookup.

    Returns:
        A ``[batch, rank]`` tensor reused by subsequent sampled steps.
    """
    if table.device.type in ("cpu", "npu"):
        out.copy_(anchors.clamp_min(0))
        return table[out.long().clamp_max(table.shape[0] - 1)]
    from tokenspeed_kernel.ops.sampling.triton.draft import gather_draft_embedding

    latent = table.new_empty((anchors.numel(), table.shape[1]))
    gather_draft_embedding(table, anchors, latent, anchor_out=out)
    return latent


def draft_sample_and_record(
    logits: torch.Tensor,
    slots: torch.Tensor,
    write_slots: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    seed: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    round_offsets: torch.Tensor | None,
    q: torch.Tensor,
    workspace: DraftSampleWorkspace,
    *,
    step: int,
    offset_scale: int,
    sentinel: float,
    inverse_vocab_map: torch.Tensor | None,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    next_embedding: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Sample one proposal per row and record its FP32 distribution in place.

    Args:
        logits: Floating-point ``[B, V_draft]`` logits, or step-major
            ``[S, B, V_draft]`` independent proposals starting at ``step``.
        slots: ``[B]`` read slots for the parameter pools.
        write_slots: ``[B]`` destination request slots; padding uses its sink.
        temperature: Per-slot temperatures.
        top_k: Per-slot sampling flags; 1 denotes a greedy proposal.
        seed: Per-slot int64 random seeds.
        valid_cache_lengths: Per-slot positions for direct callers without precomputed offsets.
        round_offsets: Per-row salted round offsets for the per-request stream,
            or None to derive offsets from ``valid_cache_lengths``.
        q: FP32 ``[pool, N, V_record]`` recorded distributions.
        workspace: Startup-allocated tile and row scratch.
        step: Proposal column in ``q`` and offset within the draft round.
        offset_scale: Verify width used by the draft RNG stream.
        sentinel: Value marking an invalid proposal distribution.
        inverse_vocab_map: ``[V_record]`` draft column for each recorded column,
            -1 for absent columns, or None for identical vocabularies.
        bias: Optional additive logits bias, rounded to the logits dtype.
        out: Int32 or int64 ``[B]`` destination, or ``[B, S]`` for a block;
            both dimensions may be strided.
        next_embedding: Optional ``([vocab, rank] table, [B, rank] destination)``
            for a single step. Only the embedding lookup clamps the sampled ID.

    Returns:
        ``out``, with IDs in the draft vocabulary. Greedy rows record a point
        mass; invalid distributions record the existing sentinel.
    """
    if logits.ndim not in (2, 3):
        raise ValueError("draft logits must have shape [B, V] or [S, B, V]")
    if bias is not None and bias.shape != logits.shape:
        raise ValueError("draft bias must have the same shape as logits")
    bs = logits.shape[-2]
    if next_embedding is not None:
        table, dest = next_embedding
        if logits.ndim != 2 or dest.shape != (bs, table.shape[1]):
            raise ValueError("next embedding requires one [rank] row per proposal")
    steps = 1 if logits.ndim == 2 else logits.shape[0]
    expected = (bs,) if logits.ndim == 2 else (bs, steps)
    if tuple(out.shape) != expected or slots.numel() != bs or write_slots.numel() != bs:
        raise ValueError("draft output and slot shapes must match the proposal rows")
    if step < 0 or steps < 1 or step + steps > q.shape[1]:
        raise ValueError("draft steps exceed the recorded probability table")
    if bs * steps > workspace.partial_ids.shape[0]:
        raise ValueError("draft workspace is smaller than the proposal block")
    if bs == 0:
        return out
    return select_kernel(
        "sampling",
        "draft_sample_and_record",
        format_signature(
            logits=dense_tensor_format(logits.dtype), q=dense_tensor_format(q.dtype)
        ),
        traits={"probability_order": workspace.probability_order},
        features=(
            {"canonical_probability"}
            if workspace.probability_order == "canonical"
            else set()
        ),
    )(
        logits,
        slots,
        write_slots,
        temperature,
        top_k,
        seed,
        valid_cache_lengths,
        round_offsets,
        q,
        workspace,
        step=step,
        offset_scale=offset_scale,
        sentinel=sentinel,
        inverse_vocab_map=inverse_vocab_map,
        bias=bias,
        out=out,
        next_embedding=next_embedding,
    )
