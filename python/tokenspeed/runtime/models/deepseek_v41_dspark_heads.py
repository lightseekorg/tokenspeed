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

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from tokenspeed_kernel.ops.sampling import (
    DsparkMarkovSampleWorkspace,
    capturing_cuda_graph_for_if_node,
    dspark_markov_sample_workspace,
    dspark_markov_softmax,
    dspark_markov_softmax_inplace,
    dspark_markov_softmax_inplace_untracked,
    dspark_markov_softmax_untracked,
    dspark_probs_sample_direct,
    dspark_probs_scatter_and_sample,
    dspark_probs_scatter_filtered,
    single_stream_fused_topk_topp,
)
from tokenspeed_kernel.ops.sampling.deepinfer import (
    deepinfer_prepare_draft_logits,
    deepinfer_publish_draft_probs,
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

from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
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
from tokenspeed.runtime.sampling.backends.deepinfer import DeepInferSamplingBackend
from tokenspeed.runtime.utils.env import global_server_args_dict


def uses_sampled_dspark_proposals(backend: type[SamplingBackend]) -> bool:
    """Whether this backend samples V4.1 proposals over the full vocabulary."""
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.sonic import SonicSamplingBackend

    return issubclass(
        backend,
        (FlashInferSamplingBackend, SonicSamplingBackend, DeepInferSamplingBackend),
    )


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


def sample_dspark_block_deepinfer(
    base_logits: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    markov_head: DSparkVanillaMarkov,
    slots: torch.Tensor,
    write_slots: torch.Tensor,
    start_pos: torch.Tensor,
    draft_probs: torch.Tensor,
    backend: DeepInferSamplingBackend,
    project_logits: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    output: torch.Tensor,
) -> torch.Tensor:
    """Draw a Markov block and record its dense conditional proposal laws.

    ``slots`` reads request sampling parameters; ``write_slots`` selects the
    proposal destination. ``start_pos`` is the last target input position,
    preceding the bonus anchor. ``project_logits`` is the model's FP32 head
    projection, shared by base logits and Markov bias to avoid BF16 rounding.
    Only ``output`` (``[rows, block]``) and live destination rows are modified.
    """
    rows, block, _ = base_logits.shape
    if rows == 0:
        return output
    vocab_size = draft_probs.shape[-1]
    embed_limit = markov_head.embedding.weight.shape[0] - 1
    previous = bonus_token_ids
    positions = start_pos.to(torch.int64) + 1
    write_rows = write_slots.long()
    temps, top_ks, top_ps, seeds, max_gaps = backend.gather_draft_params(slots)
    step_logits = torch.empty(
        (rows, vocab_size), dtype=torch.float32, device=base_logits.device
    )
    row_flags = torch.empty((rows,), dtype=torch.int32, device=base_logits.device)
    step_positions = torch.empty((rows,), dtype=torch.int64, device=base_logits.device)
    for step in range(block):
        embedding = markov_head.embedding(previous.long().clamp(0, embed_limit))
        bias = project_logits(embedding, markov_head.projection.weight[:vocab_size])
        deepinfer_prepare_draft_logits(
            base_logits[:, step, :vocab_size],
            bias=bias,
            out_logits=step_logits,
            row_flags=row_flags,
            base_positions=positions,
            step_positions=step_positions,
            pos_delta=(step + 1) * DRAFT_POS_HASH_MUL,
        )
        ids, probs, _ = backend.plan.kernel(
            step_logits,
            temps,
            top_ps,
            top_ks,
            seeds,
            step_positions,
            max_gaps=max_gaps,
            draft_probs=None,
            draft_ids=None,
            verify=None,
            eos_token_id=backend.eos_token_id,
        )
        deepinfer_publish_draft_probs(
            probs,
            row_flags,
            write_rows,
            draft_probs,
            step_offset=step,
            ids=ids,
            out_ids=output[:, step],
        )
        previous = ids
    return output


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
        local_base_logits: ``[rows, block, local_vocab]`` FP32 or BF16 logits of this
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
    """Static CUDA-graph-safe workspace for fused sampled DSpark Markov walks.

    Attributes:
        kernel_ws: Kernel scratch buffers from
            :func:`dspark_markov_sample_workspace`.
        topk_topp_ws: Optional workspace for fused in-place Top-K/Top-P renorm.
        pools: Pool-indexed per-request sampling scalars.
        renorm_probs: Callable applying Top-K/Top-P probability filtering.
        is_batch_uncut: Optional predicate returning True when every request in
            the active step skips Top-K/Top-P filtering.
    """

    kernel_ws: DsparkMarkovSampleWorkspace
    topk_topp_ws: torch.Tensor | None
    pools: SpeculativeSamplingPools
    renorm_probs: Callable[..., torch.Tensor]
    is_batch_uncut: Callable[[], bool] | None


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
    is_batch_uncut: Callable[[], bool] | None,
) -> DsparkSampledWorkspace:
    """Allocate static scratch buffers for :func:`sample_dspark_block_sampled`.

    Args:
        max_rows: Maximum batch size ``M`` supported by the workspace.
        vocab_size: Vocabulary width ``V``.
        rank: Markov bigram embedding rank.
        embed_dtype: Dtype of the Markov embedding weights.
        pools: Pool-indexed per-request sampling scalars.
        topk_topp_workspace_bytes: Workspace size in bytes for fused in-place
            Top-K/Top-P renormalization (0 disables direct recording).
        renorm_probs: Callable applying Top-K/Top-P probability filtering.
        device: Target accelerator device.
        is_batch_uncut: Optional predicate returning True when every request in
            the active step skips Top-K/Top-P filtering.

    Returns:
        Allocated :class:`DsparkSampledWorkspace`.
    """
    # Only the fused in-place filter guarantees that it never reads an
    # already recorded row. Keep the original reduction for bitwise draws.
    record_uncut = (
        topk_topp_workspace_bytes > 0
        and global_server_args_dict["numerics"] not in BITWISE_ENVELOPES
    )
    kernel_ws = dspark_markov_sample_workspace(
        max_rows=max_rows,
        vocab_size=vocab_size,
        rank=rank,
        embed_dtype=embed_dtype,
        device=device,
        record_uncut_rows=record_uncut,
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
        is_batch_uncut=is_batch_uncut,
    )


@contextmanager
def _capture_if_node(
    graph: torch.cuda.CUDAGraph | None, predicate: torch.Tensor | None
) -> Iterator[None]:
    """Wrap a CUDA-graph capture region in a conditional IF node when active.

    Enters ``single_stream_fused_topk_topp`` for the child graph body so
    ``fused_topk_topp_renorm`` stays on the active stream instead of forking
    onto a side stream already captured by the enclosing CUDA graph.

    Args:
        graph: Currently capturing CUDA graph, or ``None`` outside conditional
            capture.
        predicate: 0-d ``torch.bool`` CUDA tensor gating the IF node body when
            ``graph`` is active.

    Yields:
        Control to the conditional body, always closing the conditional node on
        exit when ``graph`` is active.
    """
    if graph is None:
        yield
        return
    if predicate is None:
        raise ValueError("CUDA graph IF node requires a boolean predicate tensor")
    graph.begin_capture_to_if_node(predicate)
    try:
        with single_stream_fused_topk_topp():
            yield
    finally:
        graph.end_capture_to_conditional_node()


def _sample_dspark_block_sampled_impl(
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
    *,
    mutate_logits: bool,
) -> torch.Tensor:
    """Run sampled DSpark Markov proposal generation across a block.

    Args:
        base_logits: ``[rows, block, padded_vocab]`` FP32 or BF16 logits.
        bonus_token_ids: ``[rows]`` anchor tokens preceding step 0.
        markov_head: Replicated bigram table and projection.
        slots: ``[rows]`` request pool indices reading scalars and seeds.
        write_slots: ``[rows]`` destination pool rows in ``draft_probs``.
        start_pos: ``[rows]`` base token positions for Philox proposal keying.
        draft_probs: ``[pool_rows, width, vocab_size]`` verifier proposal table.
        workspace: Static sampled workspace from ``dspark_sampled_workspace``.
        vocab_size: Real vocabulary width clipped from ``base_logits``.
        output: ``[rows, block]`` int32 destination filled in place.
        mutate_logits: Dispatch to ``dspark_markov_softmax_inplace`` when True.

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
    direct = kernel_ws.draw_stats is not None
    skip_filter = (
        direct and workspace.is_batch_uncut is not None and workspace.is_batch_uncut()
    )
    capturing_graph = (
        capturing_cuda_graph_for_if_node(base_logits.device)
        if direct
        and not skip_filter
        and kernel_ws.any_filtered is not None
        and workspace.topk_topp_ws is not None
        else None
    )
    if skip_filter:
        softmax_op = (
            dspark_markov_softmax_inplace_untracked
            if mutate_logits
            else dspark_markov_softmax_untracked
        )
    else:
        softmax_op = (
            dspark_markov_softmax_inplace if mutate_logits else dspark_markov_softmax
        )
    for step in range(block):
        probs = softmax_op(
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
            write_slots=write_slots if direct else None,
            draft_probs=draft_probs if direct else None,
        )
        if direct:
            if not skip_filter:
                # Wrap in-place renorm + filtered scatter in a native CUDA graph
                # IF node keyed by step-0 any_filtered so uncut batches skip all
                # nine launches on GPU with zero host sync.
                with _capture_if_node(capturing_graph, kernel_ws.any_filtered):
                    filtered = workspace.renorm_probs(
                        probs,
                        kernel_ws.top_ks[:rows],
                        kernel_ws.top_ps[:rows],
                        workspace=workspace.topk_topp_ws,
                    )
                    dspark_probs_scatter_filtered(
                        filtered,
                        write_slots,
                        draft_probs,
                        step,
                        kernel_ws,
                        vocab_size,
                    )
            dspark_probs_sample_direct(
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
        else:
            filtered = workspace.renorm_probs(
                probs,
                kernel_ws.top_ks[:rows],
                kernel_ws.top_ps[:rows],
                workspace=workspace.topk_topp_ws,
            )
            dspark_probs_scatter_and_sample(
                filtered,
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
    return output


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
    """Sample a block of DSpark proposals into ``draft_probs`` and ``output``.

    Leaves ``base_logits`` unmodified.

    Args:
        base_logits: ``[rows, block, padded_vocab]`` read-only FP32 or BF16
            logits for the full vocabulary.
        bonus_token_ids: ``[rows]`` anchor tokens preceding step 0.
        markov_head: Replicated bigram table and projection.
        slots: ``[rows]`` request pool indices reading scalars and seeds.
        write_slots: ``[rows]`` destination pool rows in ``draft_probs``.
        start_pos: ``[rows]`` base token positions for Philox proposal keying.
        draft_probs: ``[pool_rows, width, vocab_size]`` verifier proposal table.
        workspace: Static sampled workspace from ``dspark_sampled_workspace``.
        vocab_size: Real vocabulary width clipped from ``base_logits``.
        output: ``[rows, block]`` int32 destination filled in place.

    Returns:
        ``output``, filled in place.
    """
    return _sample_dspark_block_sampled_impl(
        base_logits,
        bonus_token_ids,
        markov_head,
        slots,
        write_slots,
        start_pos,
        draft_probs,
        workspace,
        vocab_size,
        output,
        mutate_logits=False,
    )


def sample_dspark_block_sampled_inplace(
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
    """Sample DSpark proposals, accumulating Markov bias in ``base_logits``.

    When direct recording is enabled and step slices in ``base_logits`` are
    disjoint and aligned, accumulates the bigram bias into ``base_logits`` in
    place to skip writing intermediate logits through ``workspace.probs``.

    Args:
        base_logits: ``[rows, block, padded_vocab]`` FP32 or BF16 logits whose
            step slices may be overwritten in place.
        bonus_token_ids: ``[rows]`` anchor tokens preceding step 0.
        markov_head: Replicated bigram table and projection.
        slots: ``[rows]`` request pool indices reading scalars and seeds.
        write_slots: ``[rows]`` destination pool rows in ``draft_probs``.
        start_pos: ``[rows]`` base token positions for Philox proposal keying.
        draft_probs: ``[pool_rows, width, vocab_size]`` verifier proposal table.
        workspace: Static sampled workspace from ``dspark_sampled_workspace``.
        vocab_size: Real vocabulary width clipped from ``base_logits``.
        output: ``[rows, block]`` int32 destination filled in place.

    Returns:
        ``output``, filled in place.
    """
    return _sample_dspark_block_sampled_impl(
        base_logits,
        bonus_token_ids,
        markov_head,
        slots,
        write_slots,
        start_pos,
        draft_probs,
        workspace,
        vocab_size,
        output,
        mutate_logits=True,
    )
