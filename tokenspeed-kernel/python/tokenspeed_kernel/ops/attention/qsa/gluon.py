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

"""Registrations of AMD Gluon QSA kernels."""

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
            max_partial_bytes=max_partial_bytes,
        )

    _GFX1151 = CapabilityRequirement(
        min_arch_version=ArchVersion(11, 5),
        max_arch_version=ArchVersion(11, 5),
        vendors=frozenset({"amd"}),
    )

    @register_kernel(
        "attention",
        "qsa_sparse_attention",
        name="gluon_qsa_sparse_attention_gfx1151",
        solution="gluon",
        capability=_GFX1151,
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    k_cache=dense_tensor_format(torch.bfloat16),
                    v_cache=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        traits={
            "head_dim": frozenset({256}),
            "value_head_dim": frozenset({256}),
            "equal_head_dims": frozenset({True}),
            "q_heads_per_kv": frozenset(range(1, 17)),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_qsa_sparse_attention_gfx1151(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        selected_slots: torch.Tensor,
        *,
        scale: float,
        max_seqlen_q: int,
        metadata_capacity_rows: int | None,
        k_scale: float | torch.Tensor | None,
        v_scale: float | torch.Tensor | None,
    ) -> torch.Tensor:
        """Attend to physical BF16 slots with RDNA 3 WMMA, skipping empty tiles."""
        from tokenspeed_kernel._triton import triton
        from tokenspeed_kernel.ops.attention.qsa.triton import (
            _SPARSE_BLOCK_N,
            _SPARSE_MAX_SPLITS,
            _SPARSE_TARGET_PROGRAMS,
            LOG2E,
            _scalar_descale,
        )

        del max_seqlen_q, metadata_capacity_rows
        rows, heads, dim = q.shape
        kv_heads = k_cache.shape[1]
        if not _GFX1151.satisfied_by(current_platform()) or kv_heads < 1:
            raise ValueError(
                "gfx1151 QSA requires AMD gfx1151 and at least one KV head"
            )
        from tokenspeed_kernel_amd.ops.gfx1151.qsa import (
            launch_gluon_qsa_sparse_attention_gfx1151,
            validate_qsa_inputs,
        )

        # Preserve the portable split boundaries and merge order.
        width = selected_slots.shape[1]
        k_descale = _scalar_descale(k_scale, "k_scale")
        v_descale = _scalar_descale(v_scale, "v_scale")
        if width == 0:
            validate_qsa_inputs(q, k_cache, v_cache, selected_slots)
            return q.new_zeros((rows, heads, dim))
        max_splits = min(_SPARSE_MAX_SPLITS, triton.cdiv(width, _SPARSE_BLOCK_N))
        num_splits = max(
            1, min(max_splits, triton.cdiv(_SPARSE_TARGET_PROGRAMS, rows * kv_heads))
        )
        split_len = (
            triton.cdiv(triton.cdiv(width, num_splits), _SPARSE_BLOCK_N)
            * _SPARSE_BLOCK_N
        )
        num_splits = triton.cdiv(width, split_len)
        output = q.new_empty((rows, heads, dim))
        if num_splits > 1:
            partial_out = q.new_empty(
                (rows, heads, num_splits, dim), dtype=torch.float32
            )
            partial_lse = q.new_empty((rows, heads, num_splits), dtype=torch.float32)
        else:
            partial_out = partial_lse = output
        launch_gluon_qsa_sparse_attention_gfx1151(
            q,
            k_cache,
            v_cache,
            selected_slots,
            output,
            partial_out,
            partial_lse,
            scale_log2=scale * LOG2E,
            k_scale=k_descale,
            v_scale=v_descale,
            num_splits=num_splits,
            max_splits=triton.next_power_of_2(_SPARSE_MAX_SPLITS),
            split_len=split_len,
        )
        return output

    __all__ = [
        "gluon_qsa_block_scores_gfx950",
        "gluon_qsa_block_topk_select_gfx950",
        "gluon_qsa_block_topk_stream_gfx950",
        "gluon_qsa_sparse_attention_gfx950",
        "gluon_qsa_sparse_attention_gfx1151",
    ]
else:
    __all__ = []
