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

"""Registration shims for AMD Gluon DeepSeek V4.1 attention kernels."""

from __future__ import annotations

import torch
from tokenspeed_kernel import workspace
from tokenspeed_kernel.ops.attention.dsv41 import triton as dsv41_triton
from tokenspeed_kernel.ops.attention.dsv41._gluon.indexer import (
    block_maxima_gfx950,
    launch_gfx950_logits,
    launch_gfx1250_logits,
    run_dsv41_csa2_index_topk,
    select_blocks_gfx950,
    select_rows_gfx950,
    select_rows_gfx1250,
    split_rows_gfx950,
)
from tokenspeed_kernel.ops.attention.dsv41.triton import index_block_select
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

if current_platform().is_amd:
    from tokenspeed_kernel_amd import _scratch
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        dense_prefill as gfx950_dense_prefill,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        launch_gluon_dsv41_dense_prefill_fp8_gfx950 as _dsv41_dense_prefill_fp8_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        launch_gluon_dsv41_dense_prefill_gfx950 as _dsv41_dense_prefill_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        launch_gluon_dsv41_selected_attention_gfx950 as _dsv41_selected_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsv41 import (
        launch_gluon_dsv41_dense_prefill_gfx1250 as _dsv41_dense_prefill_gfx1250,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsv41 import (
        launch_gluon_dsv41_selected_attention_gfx1250 as _dsv41_selected_gfx1250,
    )

    # The gfx950 selected attention caches its zero row in the scratch region,
    # which follows the zeroed-state region (as registered by the GEMMs too,
    # for processes that import only this family).
    workspace.add_state_region_setter(_scratch.set_scratch_region)

    _SIGNATURES = frozenset({format_signature(x=dense_tensor_format(torch.bfloat16))})
    _GFX950_PREFILL_WIDTHS = frozenset({128, 384, 512, 640, 768, 1024, 1152})
    _INDEX_TRAITS = {
        "index_heads": frozenset(range(1, 33)),
        "index_k_format": frozenset({"mxfp4"}),
        "index_shards": frozenset({1}),
        "native_indexer": frozenset({False}),
    }
    # The gfx950 wrapper resolves the selected rows' slots into slots.out.
    # Its query pack applies an IndexQueryInput's RoPE and weight scale after
    # the head gather, so it takes such queries at every head count. Queries
    # packed ahead (the decode monokernel's front) skip the gather and must
    # fill its [tokens, 32, 64] planes: 32 local heads only.
    _GFX950_INDEX_TRAITS = {
        **_INDEX_TRAITS,
        "supports_selection_slots": frozenset({True}),
        "index_query_input_heads": frozenset(range(1, 33)),
        "prepared_index_query_heads": frozenset({32}),
    }

    @register_kernel(
        "attention",
        "dsv41_dense_prefill",
        name="gluon_dsv41_dense_prefill_gfx950",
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
                    kv=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({512}),
            # 133: DSpark draft attention, a 128-row window plus the 5-row block.
            "selected_width": _GFX950_PREFILL_WIDTHS | {133},
            "cache_layout": frozenset({"dense_workspace"}),
            "metadata_dtypes": frozenset({torch.int32}),
            "sinks": frozenset({True}),
        },
    )
    def gluon_dsv41_dense_prefill_gfx950(*args, **kwargs):
        return _dsv41_dense_prefill_gfx950(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsv41_dense_prefill",
        name="gluon_dsv41_dense_prefill_fp8_gfx950",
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
                    kv=dense_tensor_format(torch.float8_e4m3fn),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({512}),
            "num_q_heads": frozenset({64, 128}),
            "cache_layout": frozenset({"dense_workspace"}),
            "metadata_dtypes": frozenset({torch.int32}),
            "sinks": frozenset({True}),
            "return_lse": frozenset({False}),
        },
    )
    def gluon_dsv41_dense_prefill_fp8_gfx950(*args, **kwargs):
        return _dsv41_dense_prefill_fp8_gfx950(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsv41_dense_prefill",
        name="gluon_dsv41_dense_prefill_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    kv=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({512}),
            # 133: DSpark draft attention, a 128-row window plus the 5-row block.
            "selected_width": frozenset({128, 133, 384, 512, 640, 768, 1024, 1152}),
            "cache_layout": frozenset({"dense_workspace"}),
            "metadata_dtypes": frozenset({torch.int32}),
            "sinks": frozenset({True}),
        },
    )
    def gluon_dsv41_dense_prefill_gfx1250(*args, **kwargs):
        return _dsv41_dense_prefill_gfx1250(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsv41_selected_attention",
        name="gluon_dsv41_selected_attention_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=_SIGNATURES,
        # Its prefill selects dsv41_dense_prefill from any solution
        # (supports_e4m3_prefill_workspace).
        traits={"dense_prefill_solution": frozenset({None})},
        priority=Priority.SPECIALIZED,
    )
    def gluon_dsv41_selected_attention_gfx950(*args, **kwargs):
        return _dsv41_selected_gfx950(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsv41_selected_attention_rope",
        name="gluon_dsv41_selected_attention_rope_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_dsv41_selected_attention_rope_gfx950(
        q,
        swa_cache,
        swa_slots,
        swa_lens,
        global_cache,
        global_slots,
        global_lens,
        attn_sink,
        softmax_scale,
        schedule,
        positions,
        cos_sin_cache,
        query_cos_sin,
    ):
        # The kernel rotates the query's tail in its prologue and the output's
        # tail in its epilogue.
        return _dsv41_selected_gfx950(
            q,
            swa_cache,
            swa_slots,
            swa_lens,
            global_cache,
            global_slots,
            global_lens,
            attn_sink,
            softmax_scale,
            None,
            256,
            schedule,
            None,
            None,
            positions,
            cos_sin_cache,
            query_cos_sin,
        )

    @register_kernel(
        "attention",
        "dsv41_selected_attention_rope_mxfp8",
        name="gluon_dsv41_selected_attention_rope_mxfp8_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_dsv41_selected_attention_rope_mxfp8_gfx950(
        q,
        swa_cache,
        swa_slots,
        swa_lens,
        global_cache,
        global_slots,
        global_lens,
        attn_sink,
        softmax_scale,
        schedule,
        positions,
        cos_sin_cache,
        query_cos_sin,
    ):
        # The kernel quantizes the rotated output in its epilogue.
        codes = torch.empty(q.shape, dtype=torch.float8_e4m3fn, device=q.device)
        scales = torch.empty(
            (q.shape[0], q.shape[1] * q.shape[2] // 32),
            dtype=torch.uint8,
            device=q.device,
        )
        _dsv41_selected_gfx950(
            q,
            swa_cache,
            swa_slots,
            swa_lens,
            global_cache,
            global_slots,
            global_lens,
            attn_sink,
            softmax_scale,
            codes,
            256,
            schedule,
            None,
            None,
            positions,
            cos_sin_cache,
            query_cos_sin,
            out_scales=scales,
        )
        return codes, scales

    @register_kernel(
        "attention",
        "dsv41_selected_prefill_attention_rope",
        name="gluon_dsv41_selected_prefill_attention_rope_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_dsv41_selected_prefill_attention_rope_gfx950(
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        global_cache: torch.Tensor | None,
        attn_sink: torch.Tensor,
        softmax_scale: float,
        out: torch.Tensor | None,
        query_chunk_size: int,
        prefill_kv: torch.Tensor,
        prefill_indices: torch.Tensor,
        positions: torch.Tensor,
        query_cos_sin: torch.Tensor | None,
        out_cos_sin: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Workspace prefill attention with both RoPEs in the gfx950 kernel.

        Returns None, writing nothing, for shapes the kernel does not fuse.

        Args:
            q: BF16 [T, H, 512] query. With query_cos_sin its RoPE tail is not
                yet rotated; the kernel leaves q unchanged.
            swa_cache: Unused; the selected rows are in prefill_kv.
            global_cache: Unused; the selected rows are in prefill_kv.
            attn_sink: Attention sink logits, at least H values.
            softmax_scale: Attention softmax scale factor.
            out: Optional contiguous BF16 [T, H, 512] output buffer, or None.
            query_chunk_size: Unused; the kernel handles every row at once.
            prefill_kv: Contiguous BF16 [rows, 1, 512] workspace.
            prefill_indices: Int32 [T, selected_width] rows into prefill_kv.
            positions: Integer [T] token positions into the tables; -1 pads.
            query_cos_sin: Optional FP32 [positions, 64] table that rotates
                q's tail before the attention, or None.
            out_cos_sin: Optional FP32 [positions, 64] table with inverse
                sine signs that rotates the output's tail, or None.

        Returns:
            The BF16 [T, H, 512] output (out when given), or None when the
            kernel does not serve the inputs.
        """
        if (
            q.shape[0] == 0
            or q.dtype != torch.bfloat16
            or q.shape[-1] != 512
            or prefill_kv.dtype != torch.bfloat16
            or not prefill_kv.is_contiguous()
            or prefill_indices.dtype != torch.int32
            or prefill_indices.shape[-1] not in _GFX950_PREFILL_WIDTHS
            or not gfx950_dense_prefill.fuses_rope(q, prefill_indices)
            or (out is not None and not out.is_contiguous())
            or positions.dtype not in (torch.int32, torch.int64)
            or any(
                table is not None
                and (
                    table.ndim != 2
                    or table.shape[1] != 64
                    or table.dtype != torch.float32
                    or table.stride(1) != 1
                )
                for table in (query_cos_sin, out_cos_sin)
            )
        ):
            return None
        return _dsv41_dense_prefill_gfx950(
            q.contiguous(),
            prefill_kv,
            prefill_indices.contiguous(),
            torch.full(
                (q.shape[0],),
                prefill_indices.shape[-1],
                dtype=torch.int32,
                device=q.device,
            ),
            attn_sink[: q.shape[1]].contiguous(),
            softmax_scale,
            out,
            positions.contiguous(),
            query_cos_sin,
            out_cos_sin,
        )

    @register_kernel(
        "attention",
        "dsv41_index_topk",
        name="gluon_dsv41_index_topk_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=_SIGNATURES,
        traits=_GFX950_INDEX_TRAITS,
        priority=Priority.SPECIALIZED,
    )
    def gluon_dsv41_index_topk_gfx950(*args, **kwargs):
        return run_dsv41_csa2_index_topk(
            *args,
            **kwargs,
            launch_logits=launch_gfx950_logits,
            select_rows=select_rows_gfx950,
            select_blocks=select_blocks_gfx950,
            legacy_tiles=False,
            rows_within_blocks=True,
            group_requests=True,
            packed_logits=True,
            split_rows=split_rows_gfx950,
            block_maxima=block_maxima_gfx950,
            gather_blocks=True,
        )

    @register_kernel(
        "attention",
        "dsv41_selected_attention",
        name="gluon_dsv41_selected_attention_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=_SIGNATURES,
        # Its prefill selects dsv41_dense_prefill from any solution
        # (supports_e4m3_prefill_workspace).
        traits={"dense_prefill_solution": frozenset({None})},
        priority=Priority.SPECIALIZED,
    )
    def gluon_dsv41_selected_attention_gfx1250(*args, **kwargs):
        return _dsv41_selected_gfx1250(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsv41_selected_attention_rope",
        name="gluon_dsv41_selected_attention_rope_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_dsv41_selected_attention_rope_gfx1250(
        q,
        swa_cache,
        swa_slots,
        swa_lens,
        global_cache,
        global_slots,
        global_lens,
        attn_sink,
        softmax_scale,
        schedule,
        positions,
        cos_sin_cache,
        query_cos_sin,
    ):
        # This kernel rotates only the output, so an unrotated q is rotated
        # in place first.
        if query_cos_sin is not None:
            dsv41_triton.rope_inplace(q, positions, query_cos_sin)
        return _dsv41_selected_gfx1250(
            q,
            swa_cache,
            swa_slots,
            swa_lens,
            global_cache,
            global_slots,
            global_lens,
            attn_sink,
            softmax_scale,
            None,
            256,
            schedule,
            None,
            None,
            positions,
            cos_sin_cache,
        )

    @register_kernel(
        "attention",
        "dsv41_index_topk",
        name="gluon_dsv41_index_topk_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=_SIGNATURES,
        traits=_INDEX_TRAITS,
        priority=Priority.SPECIALIZED,
    )
    def gluon_dsv41_index_topk_gfx1250(*args, **kwargs):
        return run_dsv41_csa2_index_topk(
            *args,
            **kwargs,
            launch_logits=launch_gfx1250_logits,
            select_rows=select_rows_gfx1250,
            select_blocks=index_block_select,
            legacy_tiles=True,
            rows_within_blocks=False,
            group_requests=False,
            packed_logits=False,
        )
