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

"""QSA indexing layout over its own raw tables and full-KV address views."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.attention.qsa.triton import (
    qwen4_exp_qsa_prepare_metadata,
)
from tokenspeed_kernel.platform import pdl_enabled

from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (
    qwen4_exp_backend,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import FULL_ATTENTION
from tokenspeed.runtime.layers.attention.qsa.slot_expansion import DeferredQSASlots

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.context import ForwardContext


def decode_query_lengths(
    ctx: ForwardContext, total_tokens: int, *, force_uniform: bool
) -> int | None:
    """Return the uniform decode query width, or None for a ragged extend.

    Args:
        ctx: The live model forward context.
        total_tokens: Query rows, after any draft step-0 narrowing.
        force_uniform: Whether a narrowed draft requires uniform rows even
            when its original context still names an extend forward.

    Returns:
        Query rows per request for uniform forwards, otherwise None.
    """
    if not ctx.bs or (
        not force_uniform
        and (ctx.forward_mode is None or not ctx.forward_mode.is_decode())
    ):
        return None
    if total_tokens % ctx.bs:
        raise RuntimeError("Qwen4-Exp QSA decode rows must be divisible by batch size")
    return total_tokens // ctx.bs


@dataclass(frozen=True)
class QSASelection:
    """One indexer layer's equivalent logical-block and physical-slot selections."""

    selected_slots: torch.Tensor | DeferredQSASlots
    selected_blocks: torch.Tensor
    block_size: int


@dataclass(frozen=True)
class QSADraftRows:
    """Logical candidates and row geometry gathered for draft step zero."""

    selection: QSASelection
    selected_blocks: torch.Tensor
    request_indices: torch.Tensor
    query_positions: torch.Tensor


@dataclass(frozen=True)
class QSALayout:
    """Layer-invariant cache geometry for one QSA model forward.

    ``request_indices`` stores the int32 batch-local request ID of each query row.
    Compressed and recent write locations are int64 token slots; their page
    tables retain int32 physical IDs. ``accepted_write_mask`` marks the rows
    a draft's first step writes (extend rows and the accepted prefix of the
    verify rows); None on every other forward.
    """

    seq_lens: torch.Tensor
    logical_positions: torch.Tensor
    request_indices: torch.Tensor
    qsa_locs: torch.Tensor
    recent_locs: torch.Tensor
    complete_blocks: torch.Tensor
    queries_per_request: int | None
    qsa_page_table: torch.Tensor
    full_page_table: torch.Tensor
    full_kernel_page_size: int
    reset_draft_tags: torch.Tensor | None
    accepted_write_mask: torch.Tensor | None


def qsa_forward_layout(
    ctx: ForwardContext,
    total_tokens: int,
    *,
    compressed_token_page_size: int,
    recent_page_size: int,
    compress_ratio: int,
    reset_draft_tags: torch.Tensor | None,
    accepted_seq_lens: torch.Tensor | None,
) -> QSALayout:
    """Build or reuse the QSA row layout shared by every local QSA layer.

    ``accepted_seq_lens`` is a draft first step's accepted length per request
    (``DraftNarrowing.frontier``): its layout also carries the accepted rows'
    write mask. None on every other forward.
    """

    cached = ctx.attn_backend.sparse_topk.qsa_metadata
    if cached is not None:
        if not isinstance(cached, QSALayout):
            raise RuntimeError("invalid QSA per-forward metadata memo")
        if (
            cached.logical_positions.shape[0] != total_tokens
            or cached.seq_lens.shape[0] < ctx.bs
        ):
            raise RuntimeError("stale QSA per-forward metadata memo")
        if (
            reset_draft_tags is not None
            and cached.reset_draft_tags is not reset_draft_tags
        ):
            reset_draft_tags.fill_(torch.iinfo(torch.int64).min)
        if (accepted_seq_lens is None) != (cached.accepted_write_mask is None):
            raise RuntimeError("stale QSA per-forward write mask memo")
        return cached

    backend = qwen4_exp_backend(ctx.attn_backend).indexer_backend
    if backend is None:
        raise RuntimeError("QSA requires an indexer backend")
    metadata = backend.metadata_for(ctx.forward_mode)
    prefill_rows = backend.prefill_rows()
    if prefill_rows is not None:
        # A prefill graph's shape: the rows were laid out over the token
        # bucket before the forward (QSAIndexerBackend.prepare_prefill_metadata),
        # padding rows included, at the addresses its capture reads.
        if (
            prefill_rows.logical_positions.shape[0] != total_tokens
            or reset_draft_tags is not None
            or accepted_seq_lens is not None
        ):
            raise RuntimeError("QSA prefill rows do not match this forward")
        full = backend.full_attn_backend.group_view(FULL_ATTENTION, ctx.bs)
        layout = QSALayout(
            seq_lens=metadata.seq_lens[: ctx.bs],
            logical_positions=prefill_rows.logical_positions,
            request_indices=prefill_rows.request_indices,
            qsa_locs=prefill_rows.qsa_locs,
            recent_locs=prefill_rows.recent_locs,
            complete_blocks=prefill_rows.complete_blocks,
            queries_per_request=None,
            qsa_page_table=backend.capacity_block_table(ctx.bs),
            full_page_table=full.page_table,
            full_kernel_page_size=full.kernel_page_size,
            reset_draft_tags=None,
            accepted_write_mask=None,
        )
        ctx.attn_backend.sparse_topk.qsa_metadata = layout
        return layout
    query_lengths = decode_query_lengths(
        ctx,
        total_tokens,
        force_uniform=False,
    )
    queries_per_request = query_lengths
    if query_lengths is None:
        if metadata.extend_seq_lens is None:
            raise RuntimeError("QSA extend metadata requires query lengths")
        query_lengths = metadata.extend_seq_lens[: ctx.bs]
        queries_per_request = metadata.queries_per_request
    if queries_per_request is not None and queries_per_request * ctx.bs != total_tokens:
        raise RuntimeError("QSA uniform query width does not match the current rows")
    full = backend.full_attn_backend.group_view(FULL_ATTENTION, ctx.bs)
    qsa_page_table = metadata.qsa_block_table
    recent_page_table = metadata.recent_block_table
    seq_lens = metadata.seq_lens[: ctx.bs]
    accepted_write_mask = None
    if accepted_seq_lens is not None:
        accepted_write_mask = torch.empty(
            (total_tokens,), dtype=torch.bool, device=seq_lens.device
        )
    logical, requests, qsa_locs, recent_locs, complete_blocks = (
        qwen4_exp_qsa_prepare_metadata(
            seq_lens,
            query_lengths,
            total_tokens,
            qsa_page_table,
            compressed_token_page_size,
            recent_page_table,
            recent_page_size,
            compress_ratio,
            enable_pdl=pdl_enabled(),
            draft_logical_positions=reset_draft_tags,
            accepted_seq_lens=accepted_seq_lens,
            num_extends=None if accepted_seq_lens is None else ctx.num_extends,
            accepted_write_mask=accepted_write_mask,
        )
    )
    layout = QSALayout(
        seq_lens=seq_lens,
        logical_positions=logical,
        request_indices=requests,
        qsa_locs=qsa_locs,
        recent_locs=recent_locs,
        complete_blocks=complete_blocks,
        queries_per_request=queries_per_request,
        qsa_page_table=qsa_page_table,
        full_page_table=full.page_table,
        full_kernel_page_size=full.kernel_page_size,
        reset_draft_tags=reset_draft_tags,
        accepted_write_mask=accepted_write_mask,
    )
    ctx.attn_backend.sparse_topk.qsa_metadata = layout
    return layout
