# SPDX-FileCopyrightText: Copyright (c) 2023 DeepSeek
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-License-Identifier: MIT AND Apache-2.0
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

"""DSpark Markov proposals with a sharded greedy or replicated sampled projection."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch
from tokenspeed_kernel.ops.sampling import (
    DsparkMarkovSampleWorkspace,
    dspark_markov_sample_workspace,
    dspark_markov_softmax,
    dspark_probs_sample,
    dspark_probs_scatter,
    topk_topp_filters_any,
)
from tokenspeed_kernel.ops.sampling.packed_verify import (
    DRAFT_POS_HASH_MUL,
    RNG_TAG_DRAFT,
)
from tokenspeed_kernel.ops.sampling.triton import (
    dspark_block_candidate_tiles,
    dspark_block_greedy_ascend,
    dspark_block_greedy_ascend_supported,
    dspark_block_greedy_resolve,
    dspark_block_greedy_step,
)
from tokenspeed_kernel.platform import current_platform
from torch import nn

from tokenspeed.runtime.distributed.comm_ops import (
    acquire_exchange_input,
    all_gather_single,
)
from tokenspeed.runtime.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from tokenspeed.runtime.sampling.backends.base import (
    SamplingBackend,
    SpeculativeSamplingPools,
)
from tokenspeed.runtime.utils.graph_conditional import replay_if_else


def uses_sampled_dspark_proposals(backend: type[SamplingBackend]) -> bool:
    """Whether this backend samples V4.1 proposals over the full vocabulary."""
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.sonic import SonicSamplingBackend

    return issubclass(backend, (FlashInferSamplingBackend, SonicSamplingBackend))


class DSparkVanillaMarkov(nn.Module):
    """Low-rank token-bigram correction for the draft logits."""

    def __init__(
        self, embedding: VocabParallelEmbedding, projection: ParallelLMHead
    ) -> None:
        super().__init__()
        if embedding.tp_size != 1:
            raise ValueError("DSpark Markov bigram table must be replicated")
        if embedding.embedding_dim != projection.embedding_dim:
            raise ValueError("DSpark Markov table and projection ranks differ")
        self.embedding = embedding
        self.projection = projection


def dspark_greedy_workspace(
    tp_size: int, max_rows: int, local_vocab: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Allocate the candidate buffers ``sample_dspark_block_greedy`` gathers into.

    Args:
        tp_size: Ranks the LM head is sharded over.
        max_rows: Most rows one call will sample.
        local_vocab: Columns of this rank's head shard.
        device: Device of the draft.

    Returns:
        ``(candidates, partials)``: a ``[2, tp_size, max_rows, tiles]`` int64
        double buffer holding every rank's packed candidates -- consecutive
        steps alternate slots, so a step's programs never overwrite the
        candidates they are still resolving -- and, when the head spans
        several ranks, the ``[max_rows, tiles]`` buffer this rank scores into
        before the gather. A single rank scores straight into its slot, so
        ``partials`` is None. ``max_rows`` is rounded up to an even count, so
        an odd batch's gather can carry a padding row (see
        ``sample_dspark_block_greedy``).
    """
    tiles = dspark_block_candidate_tiles(local_vocab)
    if tp_size > 1:
        max_rows += max_rows % 2
    candidates = torch.empty(
        (2, tp_size, max_rows, tiles), dtype=torch.int64, device=device
    )
    partials = (
        None
        if tp_size == 1
        else torch.empty((max_rows, tiles), dtype=torch.int64, device=device)
    )
    return candidates, partials


def sample_dspark_block_greedy(
    local_base_logits: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    markov_head: DSparkVanillaMarkov,
    lm_head: ParallelLMHead,
    tp_group,
    candidates: torch.Tensor,
    partials: torch.Tensor | None,
    output: torch.Tensor,
    *,
    mutate_logits: bool = False,
) -> torch.Tensor:
    """Apply the trained Markov correction and greedily sample a fixed block.

    Args:
        local_base_logits: ``[rows, block, local_vocab]`` FP32 logits of this
            rank's head shard for every block position.
        bonus_token_ids: ``[rows]`` token each block continues from.
        markov_head: Bigram table and projection shard.
        lm_head: Head whose shard geometry the logits follow.
        tp_group: Tensor-parallel group of the head.
        candidates: Gathered-candidate double buffer from
            ``dspark_greedy_workspace``.
        partials: This rank's candidate buffer from
            ``dspark_greedy_workspace``; None on a single rank.
        output: ``[rows, block]`` int32 destination with contiguous columns;
            row strides may include a preceding anchor column. The sampler
            writes only this view, so the drafter can produce proposals directly
            into its final token table without touching the anchor.

    Returns:
        ``output``, filled in place.
    """
    rows, block, local_vocab = local_base_logits.shape
    shard = lm_head.shard_indices
    if shard.num_added_elements != 0:
        raise ValueError("DSpark greedy sampling needs a head without added vocabulary")
    projection = markov_head.projection
    if (
        projection.shard_indices.org_vocab_start_index != shard.org_vocab_start_index
        or projection.shard_indices.num_org_elements != shard.num_org_elements
    ):
        raise ValueError("DSpark Markov projection is not sharded like the LM head")
    if candidates.ndim != 4 or candidates.shape[0] != 2:
        raise ValueError(
            "DSpark greedy candidates must be a [2, tp, rows, tiles] buffer"
        )
    _, tp_size, capacity, tiles = candidates.shape
    if capacity < rows or (partials is None) != (tp_size == 1):
        raise ValueError("DSpark greedy workspace does not cover the batch")
    if partials is not None and partials.shape != (capacity, tiles):
        raise ValueError("DSpark greedy workspace does not cover the batch")
    if dspark_block_greedy_ascend_supported(
        local_base_logits,
        markov_head.embedding.weight,
        projection.weight,
        shard.num_org_elements,
        tp_size,
    ):
        dspark_block_greedy_ascend(
            local_base_logits,
            bonus_token_ids,
            markov_head.embedding.weight,
            projection.weight,
            shard.org_vocab_start_index,
            shard.num_org_elements,
            output,
            mutate_logits=mutate_logits,
        )
        return output
    gathered_rows = rows
    sent = None
    if partials is not None and current_platform().is_cdna4:
        # Score into the group's Iris pull exchange input, which the gather
        # then pulls in place instead of through RCCL. It takes 16-byte rank
        # shares: an odd ``rows * tiles`` sends one padding row, which the
        # kernels step over.
        gathered_rows = min(capacity, rows + rows * tiles % 2)
        sent = acquire_exchange_input(
            gathered_rows * tiles * partials.element_size(), partials, tp_group
        ).view(torch.int64)
    elif partials is not None:
        sent = partials.view(-1)[: rows * tiles]
    gathered = [
        candidates[slot]
        .view(-1)[: tp_size * gathered_rows * tiles]
        .view(tp_size, gathered_rows, tiles)
        for slot in range(2)
    ]
    slots = [buffer[:, :rows] for buffer in gathered]
    for step in range(block):
        previous, current = slots[(step - 1) % 2], slots[step % 2]
        scored = current[0] if sent is None else sent[: rows * tiles].view(rows, tiles)
        dspark_block_greedy_step(
            local_base_logits,
            step,
            bonus_token_ids,
            previous,
            markov_head.embedding.weight,
            projection.weight,
            shard.org_vocab_start_index,
            shard.num_org_elements,
            scored,
            output,
        )
        if sent is not None:
            all_gather_single(gathered[step % 2].view(-1), sent, tp_group)
    dspark_block_greedy_resolve(slots[(block - 1) % 2], output, block - 1)
    return output


@dataclass(frozen=True)
class DsparkSampledWorkspace:
    """Static CUDA-graph-safe workspace for fused sampled DSpark Markov walks."""

    kernel_ws: DsparkMarkovSampleWorkspace
    topk_topp_ws: torch.Tensor | None
    pools: SpeculativeSamplingPools
    renorm_probs: Callable[..., torch.Tensor]


def dspark_sampled_workspace(
    *,
    max_rows: int,
    vocab_size: int,
    rank: int,
    embed_dtype: torch.dtype,
    pools: SpeculativeSamplingPools,
    topk_topp_workspace_bytes: int,
    renorm_probs: Callable[..., torch.Tensor],
    device: torch.device | str,
) -> DsparkSampledWorkspace:
    """Allocate static scratch buffers for :func:`sample_dspark_block_sampled`.

    A positive ``topk_topp_workspace_bytes`` means the backend renormalizes
    with the fused in-place renorm, which neither reads nor writes greedy rows
    and rows that cut nothing. The Markov softmax then records those rows
    straight into the proposal table (``record_uncut_rows``).
    """
    kernel_ws = dspark_markov_sample_workspace(
        max_rows=max_rows,
        vocab_size=vocab_size,
        rank=rank,
        embed_dtype=embed_dtype,
        device=device,
        record_uncut_rows=topk_topp_workspace_bytes > 0,
    )
    topk_topp_ws = (
        torch.empty((topk_topp_workspace_bytes,), dtype=torch.uint8, device=device)
        if topk_topp_workspace_bytes > 0
        else None
    )
    return DsparkSampledWorkspace(
        kernel_ws=kernel_ws,
        topk_topp_ws=topk_topp_ws,
        pools=pools,
        renorm_probs=renorm_probs,
    )


def _record_renormalized(
    renorm: Callable[[], torch.Tensor], record: Callable[[torch.Tensor], None]
) -> None:
    """Record one step's proposal laws after their Top-K/Top-P cut.

    Args:
        renorm: Renormalizes the step's probabilities and returns them.
        record: Records probabilities in the proposal table for the draw.
    """
    record(renorm())


def sample_dspark_block_sampled(
    base_logits: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    markov_head: DSparkVanillaMarkov,
    slots: torch.Tensor,
    write_slots: torch.Tensor,
    start_pos: torch.Tensor,
    draft_probs: torch.Tensor,
    workspace: DsparkSampledWorkspace,
    vocab_size: int,
    output: torch.Tensor,
) -> torch.Tensor:
    """Sample a block of DSpark proposals and record normalized draft laws in ``draft_probs``.

    Args:
        base_logits: ``[rows, block, padded_vocab]`` FP32 logits for the full vocabulary.
        bonus_token_ids: ``[rows]`` anchor tokens preceding step 0.
        markov_head: Replicated bigram table and projection.
        slots: ``[rows]`` request pool indices reading scalars and Philox seeds.
        write_slots: ``[rows]`` destination pool rows in ``draft_probs``.
        start_pos: ``[rows]`` base token positions for Philox proposal keying.
        draft_probs: ``[pool_rows, width, vocab_size]`` verifier proposal table.
        workspace: Static sampled workspace from :func:`dspark_sampled_workspace`.
        vocab_size: Real vocabulary width clipped from ``base_logits``.
        output: ``[rows, block]`` int32 destination filled in place.

    Returns:
        ``output``, filled in place.
    """
    rows, block, _ = base_logits.shape
    if rows == 0:
        return output
    embedding_weight = markov_head.embedding.weight
    projection_weight = markov_head.projection.weight
    pools = workspace.pools
    kernel_ws = workspace.kernel_ws
    base_positions = start_pos.to(torch.int64)
    def _run_step(step: int, probs: torch.Tensor | None, *, apply_filter: bool) -> None:
        if probs is None:
            probs = dspark_markov_softmax(
                base_logits,
                step,
                bonus_token_ids,
                embedding_weight,
                projection_weight,
                slots,
                pools.temperature,
                pools.top_k,
                pools.top_p,
                pools.seed,
                kernel_ws,
                vocab_size,
                prepare_step_inputs=(step == 0),
                write_slots=write_slots,
                draft_probs=draft_probs,
            )
        if apply_filter:
            renorm = partial(
                workspace.renorm_probs,
                probs,
                kernel_ws.top_ks[:rows],
                kernel_ws.top_ps[:rows],
                workspace=workspace.topk_topp_ws,
            )
            record = partial(
                dspark_probs_scatter,
                write_slots=write_slots,
                draft_probs=draft_probs,
                step=step,
                workspace=kernel_ws,
                vocab_size=vocab_size,
            )
            _record_renormalized(renorm, record)
        dspark_probs_sample(
            write_slots,
            draft_probs,
            step,
            kernel_ws.seeds[:rows],
            base_positions,
            1 + (step + 1) * DRAFT_POS_HASH_MUL,
            RNG_TAG_DRAFT,
            embedding_weight,
            output,
            kernel_ws,
            vocab_size,
            gather_next_embed=(step + 1 < block),
        )

    if not kernel_ws.record_uncut_rows:
        for step in range(block):
            _run_step(step, None, apply_filter=True)
        return output

    # Step 0 gathers the rows' filters and writes uncut/greedy rows directly;
    # the filter predicate then holds for every remaining step of the block, so
    # hoisting replay_if_else avoids a per-step conditional node bubble.
    step0_probs = dspark_markov_softmax(
        base_logits,
        0,
        bonus_token_ids,
        embedding_weight,
        projection_weight,
        slots,
        pools.temperature,
        pools.top_k,
        pools.top_p,
        pools.seed,
        kernel_ws,
        vocab_size,
        prepare_step_inputs=True,
        write_slots=write_slots,
        draft_probs=draft_probs,
    )
    renorm_active = torch.empty((), dtype=torch.bool, device=step0_probs.device)
    topk_topp_filters_any(
        kernel_ws.top_ks[:rows],
        kernel_ws.top_ps[:rows],
        renorm_active,
        include_greedy=False,
    )

    def _run_rest(*, apply_filter: bool) -> None:
        _run_step(0, step0_probs, apply_filter=apply_filter)
        for step in range(1, block):
            _run_step(step, None, apply_filter=apply_filter)

    replay_if_else(
        renorm_active,
        partial(_run_rest, apply_filter=True),
        partial(_run_rest, apply_filter=False),
    )
    return output
