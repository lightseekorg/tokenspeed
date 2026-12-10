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
        launch_gluon_qsa_sparse_attention_gfx950,
    )

    # Smallest FP32 score bytes of one streamed chunk. The selection runs one
    # program per row, each limited by the loads one CU keeps in flight, so a
    # chunk of a few hundred rows (a 32 MiB budget over a long context) leaves
    # most CUs idle and its time grows with the context. Chunks of a few
    # thousand rows keep every CU busy: at 512k tokens, 4096-row chunks select
    # 5x faster than 85-row ones (ops/README.md, "gfx950 QSA indexer"). Kept
    # below 2 GiB: Triton compiles a second variant of the kernels for scores
    # in a buffer of 2 GiB or more (the allocator rounds one just under up to
    # it), which would JIT-compile while serving.
    _STREAM_CHUNK_BYTES = 3 << 29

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
        features=frozenset({"qsa_sparse_metadata"}),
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
    ) -> torch.Tensor:
        """Sparse attention of each query row over its selected cache slots.

        Args:
            q: BF16 queries shaped ``[rows, q_heads, head_dim]``.
            k_cache: BF16 or FP8 E4M3 keys shaped ``[slots, kv_heads, head_dim]``.
            v_cache: Values shaped ``[slots, kv_heads, value_head_dim]``, in
                the key dtype.
            selected_slots: Int32 slots shaped ``[rows, width]``. Slots of 0
                or below are ignored.
            scale: Softmax scale applied to the scores.
            max_seqlen_q: Rows of each decode request, or None for prefill.
                It picks row pairs and the gather cache hint only.
            metadata_capacity_rows: Unused. The kernels keep no metadata
                workspace.
            k_scale: Scalar key descale for FP8 caches. None means 1.
            v_scale: Scalar value descale for FP8 caches. None means 1.
            sparse_metadata: Unused. The kernel reads the slots only.

        Returns:
            Output in the query dtype, shaped
            ``[rows, q_heads, value_head_dim]``. Rows without a valid slot
            are zero.
        """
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
        enable_pdl: bool,
    ) -> torch.Tensor:
        # GFX950 has no programmatic dependent launch.
        del enable_pdl
        return launch_gluon_qsa_block_scores_gfx950(
            query,
            key_cache,
            page_table,
            request_indices,
            complete_blocks,
            page_size=page_size,
            queries_per_request=queries_per_request,
        )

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
        enable_pdl: bool,
    ) -> torch.Tensor:
        # GFX950 selection uses per-CTA scratch and has no PDL dependency wait.
        del enable_pdl
        return launch_gluon_qsa_block_topk_select_gfx950(logits, topk, lengths=lengths)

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
            max_partial_bytes=max(max_partial_bytes, _STREAM_CHUNK_BYTES),
        )

    __all__ = [
        "gluon_qsa_block_scores_gfx950",
        "gluon_qsa_block_topk_select_gfx950",
        "gluon_qsa_block_topk_stream_gfx950",
        "gluon_qsa_sparse_attention_gfx950",
    ]
else:
    __all__ = []
