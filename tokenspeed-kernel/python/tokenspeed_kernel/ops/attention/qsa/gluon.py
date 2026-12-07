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

"""Registrations of the AMD GFX950 Gluon QSA kernels."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

if current_platform().is_amd:
    from tokenspeed_kernel_amd.ops.gfx950.attention.qsa import (
        launch_gluon_qsa_block_scores_gfx950,
        launch_gluon_qsa_block_topk_select_gfx950,
        launch_gluon_qsa_block_topk_stream_gfx950,
        launch_gluon_qsa_sparse_attention_decode_gfx950,
        launch_gluon_qsa_sparse_attention_gfx950,
        launch_gluon_qsa_sparse_attention_prefill_gfx950,
        qsa_score_group_max_shape,
    )

    @register_kernel(
        "attention",
        "qsa_sparse_attention",
        name="gluon_qsa_sparse_attention_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    k_cache=dense_tensor_format(cache_dtype),
                    v_cache=dense_tensor_format(cache_dtype),
                )
                for cache_dtype in (torch.bfloat16, torch.float8_e4m3fn)
            }
        ),
        traits={
            "head_dim": frozenset({128, 256}),
            "value_head_dim": frozenset({128, 256}),
        },
        # Declared for the query width it brings: ``max_seqlen_q`` then arrives
        # as given, None for prefill, which tells a prefill's rows from as many
        # one-row decode requests (the gathers' cache hint differs).
        # ``sigmoid_output_gate``: the kernel that stores the output (the
        # split merge, or the attention kernel of an unsplit launch) applies
        # ``qsa_sparse_attention``'s output gate.
        features=frozenset({"qsa_sparse_metadata", "sigmoid_output_gate"}),
        priority=Priority.SPECIALIZED,
    )
    def gluon_qsa_sparse_attention_gfx950(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        selected_slots: torch.Tensor,
        *,
        scale: float,
        max_seqlen_q: int | None,
        metadata_capacity_rows: int | None,
        k_scale: float | torch.Tensor | None,
        v_scale: float | torch.Tensor | None,
        sparse_metadata,
        output_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # The per-row kernel reads the slots only.
        del sparse_metadata
        return launch_gluon_qsa_sparse_attention_gfx950(
            q,
            k_cache,
            v_cache,
            selected_slots,
            scale=scale,
            max_seqlen_q=max_seqlen_q,
            metadata_capacity_rows=metadata_capacity_rows,
            k_scale=k_scale,
            v_scale=v_scale,
            output_gate=output_gate,
        )

    # Prefill rows: a workgroup gathers the union of eight consecutive rows'
    # selected blocks once (ops/README.md, "gfx950 QSA sparse attention for
    # prefill rows"). Decode keeps the per-row kernel above, as do small
    # prefills, where it splits each row's slots over workgroups.
    @register_kernel(
        "attention",
        "qsa_sparse_attention",
        name="gluon_qsa_sparse_attention_prefill_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    k_cache=dense_tensor_format(cache_dtype),
                    v_cache=dense_tensor_format(cache_dtype),
                )
                for cache_dtype in (torch.bfloat16, torch.float8_e4m3fn)
            }
        ),
        traits={
            "batch_size_min": frozenset({512}),
            "block_size": frozenset({4}),
            "has_sparse_metadata": frozenset({True}),
            "head_dim": frozenset({256}),
            "is_decode": frozenset({False}),
            "q_heads_per_kv": frozenset({8}),
            "value_head_dim": frozenset({256}),
        },
        features=frozenset({"qsa_sparse_metadata"}),
        priority=Priority.SPECIALIZED + 1,
    )
    def gluon_qsa_sparse_attention_prefill_gfx950(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        selected_slots: torch.Tensor,
        *,
        scale: float,
        max_seqlen_q: int | None,
        metadata_capacity_rows: int | None,
        k_scale: float | torch.Tensor | None,
        v_scale: float | torch.Tensor | None,
        sparse_metadata,
    ) -> torch.Tensor:
        # The logical metadata only supplies the slot layout: blocks of
        # ``block_size`` consecutive slots within a page. The slots are the
        # source of truth, and no workspace is kept.
        del max_seqlen_q, metadata_capacity_rows
        return launch_gluon_qsa_sparse_attention_prefill_gfx950(
            q,
            k_cache,
            v_cache,
            selected_slots,
            scale=scale,
            block_size=sparse_metadata.block_size,
            page_size=sparse_metadata.page_size,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    # Speculative decode rows: a workgroup gathers the union of one request's
    # verify rows' selected blocks once (ops/README.md, "gfx950 QSA sparse
    # attention for decode rows"). From 16 requests on: smaller batches are
    # bound by latency, where building the union first costs more than the
    # gathers it saves, and keep the per-row kernel, as do one-row drafts.
    @register_kernel(
        "attention",
        "qsa_sparse_attention",
        name="gluon_qsa_sparse_attention_decode_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    k_cache=dense_tensor_format(cache_dtype),
                    v_cache=dense_tensor_format(cache_dtype),
                )
                for cache_dtype in (torch.bfloat16, torch.float8_e4m3fn)
            }
        ),
        traits={
            "batch_size_min": frozenset({16}),
            "block_size": frozenset({4}),
            "block_topk": frozenset({512}),
            "has_sparse_metadata": frozenset({True}),
            "head_dim": frozenset({256}),
            "is_decode": frozenset({True}),
            "q_heads_per_kv": frozenset({8}),
            "q_len": frozenset({2, 4, 8}),
            "value_head_dim": frozenset({256}),
        },
        features=frozenset({"qsa_sparse_metadata", "sigmoid_output_gate"}),
        priority=Priority.SPECIALIZED + 1,
    )
    def gluon_qsa_sparse_attention_decode_gfx950(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        selected_slots: torch.Tensor,
        *,
        scale: float,
        max_seqlen_q: int | None,
        metadata_capacity_rows: int | None,
        k_scale: float | torch.Tensor | None,
        v_scale: float | torch.Tensor | None,
        sparse_metadata,
        output_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Rows come in runs of max_seqlen_q per request (uniform decode). The
        # logical blocks only find the blocks a request's rows share; the
        # slots are the source of truth, and no workspace is kept.
        del metadata_capacity_rows
        return launch_gluon_qsa_sparse_attention_decode_gfx950(
            q,
            k_cache,
            v_cache,
            selected_slots,
            sparse_metadata.selected_blocks,
            scale=scale,
            query_rows=max_seqlen_q,
            block_size=sparse_metadata.block_size,
            k_scale=k_scale,
            v_scale=v_scale,
            output_gate=output_gate,
        )

    @register_kernel(
        "attention",
        "qsa_block_scores",
        name="gluon_qsa_block_scores_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    query=dense_tensor_format(torch.bfloat16),
                    key_cache=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        features=frozenset({"logits"}),
    )
    def gluon_qsa_block_scores_gfx950(
        query: torch.Tensor,
        key_cache: torch.Tensor,
        page_table: torch.Tensor,
        request_indices: torch.Tensor,
        complete_blocks: torch.Tensor,
        *,
        page_size: int,
        queries_per_request: int | None,
        block_topk: int | None,
        enable_pdl: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # GFX950 has no programmatic dependent launch.
        del enable_pdl
        # Long score rows that a selection follows also get their group
        # maxima, which that selection reads instead of most scores.
        shape = (
            None
            if block_topk is None
            else qsa_score_group_max_shape(
                query.shape[0], page_table.shape[1] * page_size, block_topk
            )
        )
        group_max = (
            None
            if shape is None or query.shape[0] == 0
            else torch.empty(shape, dtype=torch.float32, device=query.device)
        )
        scores = launch_gluon_qsa_block_scores_gfx950(
            query,
            key_cache,
            page_table,
            request_indices,
            complete_blocks,
            page_size=page_size,
            queries_per_request=queries_per_request,
            group_max=group_max,
            # A prefill's score width follows its context, and with it
            # whether maxima are stored: startup compiles both kinds.
            warm_variants=is_warming_up(),
        )
        return scores, group_max

    @register_kernel(
        "attention",
        "qsa_block_topk_select",
        name="gluon_qsa_block_topk_select_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {format_signature(logits=dense_tensor_format(torch.float32))}
        ),
        priority=Priority.SPECIALIZED,
        features=frozenset({"logits"}),
    )
    def gluon_qsa_block_topk_select_gfx950(
        logits: torch.Tensor,
        topk: int,
        *,
        lengths: torch.Tensor,
        group_max: torch.Tensor | None,
        enable_pdl: bool,
    ) -> torch.Tensor:
        # GFX950 selection uses per-CTA scratch and has no PDL dependency wait.
        del enable_pdl
        return launch_gluon_qsa_block_topk_select_gfx950(
            logits,
            topk,
            lengths=lengths,
            group_max=group_max,
            warm_variants=is_warming_up(),
        )

    @register_kernel(
        "attention",
        "qsa_block_topk_stream",
        name="gluon_qsa_block_topk_stream_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    query=dense_tensor_format(torch.bfloat16),
                    key_cache=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        features=frozenset({"stream"}),
    )
    def gluon_qsa_block_topk_stream_gfx950(
        query: torch.Tensor,
        key_cache: torch.Tensor,
        page_table: torch.Tensor,
        request_indices: torch.Tensor,
        complete_blocks: torch.Tensor,
        *,
        page_size: int,
        block_topk: int,
        queries_per_request: int | None,
        max_partial_bytes: int,
        enable_pdl: bool,
    ) -> torch.Tensor:
        # Score tiles find their request runs themselves, and GFX950 has no
        # programmatic dependent launch.
        del queries_per_request, enable_pdl
        return launch_gluon_qsa_block_topk_stream_gfx950(
            query,
            key_cache,
            page_table,
            request_indices,
            complete_blocks,
            page_size=page_size,
            block_topk=block_topk,
            max_partial_bytes=max_partial_bytes,
            warm_variants=is_warming_up(),
        )

    __all__ = [
        "gluon_qsa_block_scores_gfx950",
        "gluon_qsa_block_topk_select_gfx950",
        "gluon_qsa_block_topk_stream_gfx950",
        "gluon_qsa_sparse_attention_decode_gfx950",
        "gluon_qsa_sparse_attention_gfx950",
        "gluon_qsa_sparse_attention_prefill_gfx950",
    ]
else:
    __all__ = []
