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

"""Registration shims for AMD Gluon DSA attention kernels."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.tuning import get_decode_warmup_bounds, is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import traits_problem_filter
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from tokenspeed_kernel.traits import (
    CANDIDATE_LENS_CPU_FEATURE,
    FLASHINFER_TIE_ORDER_FEATURE,
)
from tokenspeed_kernel.workspace import add_state_region_setter

if current_platform().is_amd:
    _DSA_FULL_TOPK_WIDTHS = frozenset({512, 1024, 2048, 2049, 2050, 2051})
    _DSA_PREFILL_TOPK_WIDTHS = _DSA_FULL_TOPK_WIDTHS

    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.attention import (
        _tuned_bf16_schedule,
        gluon_dsa_decode_dcp_records_supported_gfx950,
        gluon_dsa_decode_projected_value_supported_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.attention import (
        launch_gluon_dsa_decode_dcp_records_gfx950 as _dsa_decode_records_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.attention import (
        launch_gluon_dsa_decode_gfx950 as _dsa_decode_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.attention import (
        launch_gluon_dsa_decode_projected_value_gfx950 as _dsa_decode_projected_value_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.attention import (
        launch_gluon_dsa_prefill_gfx950 as _dsa_prefill_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.candidate_merge import (
        launch_gluon_dsa_merge_candidates_gfx950,
        merge_candidates_supported,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.flashinfer_topk import (
        launch_gluon_dsa_decode_topk_flashinfer_gfx950 as _dsa_decode_topk_flashinfer_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.flashinfer_topk import (
        launch_gluon_dsa_prefill_topk_flashinfer_gfx950 as _dsa_prefill_topk_flashinfer_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.owned_selection import (
        gathered_owned_selection_supported,
        gluon_dsa_select_owned_from_gathered_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (
        launch_gluon_dsa_decode_topk_bf16_gfx950 as _dsa_decode_topk_bf16_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (
        launch_gluon_dsa_decode_topk_fp8_gfx950 as _dsa_decode_topk_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (
        launch_gluon_dsa_decode_topk_fp8_rows_gfx950 as _dsa_decode_topk_fp8_rows_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (
        launch_gluon_dsa_decode_topk_standard_gfx950 as _dsa_decode_topk_standard_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (
        launch_gluon_dsa_prefill_topk_bf16_gfx950 as _dsa_prefill_topk_bf16_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (
        launch_gluon_dsa_prefill_topk_fp8_gfx950 as _dsa_prefill_topk_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (
        launch_gluon_dsa_prefill_topk_fp8_rows_gfx950 as _dsa_prefill_topk_fp8_rows_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (
        launch_gluon_dsa_prefill_topk_standard_gfx950 as _dsa_prefill_topk_standard_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (
        set_topk_workspace_region,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.union_prefill import (
        launch_gluon_dsa_prefill_union_gfx950 as _dsa_prefill_union_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.attention import (
        launch_gluon_dsa_decode_gfx1250 as _dsa_decode_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.attention import (
        launch_gluon_dsa_prefill_gfx1250 as _dsa_prefill_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.sparse_mla import (
        launch_gluon_dsa_decode_topk_fp8_gfx1250 as _dsa_decode_topk_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.sparse_mla import (
        launch_gluon_dsa_decode_topk_standard_gfx1250 as _dsa_decode_topk_standard_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.sparse_mla import (
        launch_gluon_dsa_prefill_topk_fp8_gfx1250 as _dsa_prefill_topk_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.sparse_mla import (
        launch_gluon_dsa_prefill_topk_standard_gfx1250 as _dsa_prefill_topk_standard_gfx1250_impl,
    )

    # The gfx950 top-k's cached per-stream workspaces follow the zeroed-state
    # region, as the split-K partials do.
    add_state_region_setter(set_topk_workspace_region)

    @register_kernel(
        "attention",
        "dsa_decode_topk",
        name="gluon_dsa_decode_topk_standard_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(q_dtype),
                    weights=dense_tensor_format(weight_dtype),
                )
                for q_dtype in (torch.bfloat16, torch.float8_e4m3fn)
                for weight_dtype in (torch.bfloat16, torch.float32)
            }
        ),
        # Above the fp8_rows decode leaf (+2): faster for E4M3 queries at every
        # measured shape but 64 heads x 8 rows a request at batch 1-2.
        priority=Priority.SPECIALIZED + 3,
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "q_len": frozenset(range(1, 9)),
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed", "page_planar"}),
            "slot_order": frozenset({"selection", "sorted"}),
        },
    )
    def gluon_dsa_decode_topk_standard_gfx950(
        *args, logits_dtype: torch.dtype, **kwargs
    ):
        return _dsa_decode_topk_standard_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsa_prefill_topk",
        name="gluon_dsa_prefill_topk_standard_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(q_dtype),
                    weights=dense_tensor_format(weight_dtype),
                )
                for q_dtype in (torch.bfloat16, torch.float8_e4m3fn)
                for weight_dtype in (torch.bfloat16, torch.float32)
            }
        ),
        priority=Priority.SPECIALIZED + 1,
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed", "page_planar"}),
            "slot_order": frozenset({"selection", "sorted"}),
        },
    )
    def gluon_dsa_prefill_topk_standard_gfx950(
        *args, logits_dtype: torch.dtype, **kwargs
    ):
        return _dsa_prefill_topk_standard_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsa_decode_topk",
        name="gluon_dsa_decode_topk_flashinfer_gfx950",
        solution="gluon",
        features={FLASHINFER_TIE_ORDER_FEATURE},
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(q_dtype),
                    weights=dense_tensor_format(weight_dtype),
                )
                for q_dtype in (torch.bfloat16, torch.float8_e4m3fn)
                for weight_dtype in (torch.bfloat16, torch.float32)
            }
        ),
        # Below every other leaf: only the required feature selects it.
        priority=Priority.PORTABLE,
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "q_len": frozenset(range(1, 9)),
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed", "page_planar"}),
            "slot_order": frozenset({"selection", "sorted"}),
        },
    )
    def gluon_dsa_decode_topk_flashinfer_gfx950(
        *args, logits_dtype: torch.dtype, **kwargs
    ):
        return _dsa_decode_topk_flashinfer_impl(
            *args, warm_bounds=get_decode_warmup_bounds(), **kwargs
        )

    @register_kernel(
        "attention",
        "dsa_prefill_topk",
        name="gluon_dsa_prefill_topk_flashinfer_gfx950",
        solution="gluon",
        features={FLASHINFER_TIE_ORDER_FEATURE},
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(q_dtype),
                    weights=dense_tensor_format(weight_dtype),
                )
                for q_dtype in (torch.bfloat16, torch.float8_e4m3fn)
                for weight_dtype in (torch.bfloat16, torch.float32)
            }
        ),
        # Below every other leaf: only the required feature selects it.
        priority=Priority.PORTABLE,
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed", "page_planar"}),
            "slot_order": frozenset({"selection", "sorted"}),
        },
    )
    def gluon_dsa_prefill_topk_flashinfer_gfx950(
        *args, logits_dtype: torch.dtype, **kwargs
    ):
        return _dsa_prefill_topk_flashinfer_impl(
            *args, warm_variants=is_warming_up(), **kwargs
        )

    # E4M3 queries share each gathered key tile across rows; BF16 stays standard.
    @register_kernel(
        "attention",
        "dsa_decode_topk",
        name="gluon_dsa_decode_topk_fp8_rows_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.float8_e4m3fn),
                    weights=dense_tensor_format(weight_dtype),
                )
                for weight_dtype in (torch.bfloat16, torch.float32)
            }
        ),
        priority=Priority.SPECIALIZED + 2,
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "q_len": frozenset(range(1, 9)),
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed", "page_planar"}),
        },
    )
    def gluon_dsa_decode_topk_fp8_rows_gfx950(
        *args, logits_dtype: torch.dtype, **kwargs
    ):
        return _dsa_decode_topk_fp8_rows_impl(*args, **kwargs)

    from tokenspeed_kernel.ops.attention.dsa import MXFP4_INDEX_QUERY_FORMAT

    # mxfp4 queries over mxfp4 pages: the multi-row scorers' E2M1 scaled MFMA.
    @register_kernel(
        "attention",
        "dsa_decode_topk",
        name="gluon_dsa_decode_topk_mxfp4_rows_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=MXFP4_INDEX_QUERY_FORMAT,
                    weights=dense_tensor_format(weight_dtype),
                )
                for weight_dtype in (torch.bfloat16, torch.float32)
            }
        ),
        priority=Priority.SPECIALIZED + 2,
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "q_len": frozenset(range(1, 9)),
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "index_k_format": frozenset({"mxfp4"}),
            "index_k_layout": frozenset({"packed", "page_planar"}),
        },
    )
    def gluon_dsa_decode_topk_mxfp4_rows_gfx950(
        *args, logits_dtype: torch.dtype, **kwargs
    ):
        return _dsa_decode_topk_fp8_rows_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsa_prefill_topk",
        name="gluon_dsa_prefill_topk_fp8_rows_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.float8_e4m3fn),
                    weights=dense_tensor_format(weight_dtype),
                )
                for weight_dtype in (torch.bfloat16, torch.float32)
            }
        ),
        priority=Priority.SPECIALIZED + 2,
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed", "page_planar"}),
            "slot_order": frozenset({"selection", "sorted"}),
        },
    )
    def gluon_dsa_prefill_topk_fp8_rows_gfx950(
        *args, logits_dtype: torch.dtype, **kwargs
    ):
        return _dsa_prefill_topk_fp8_rows_impl(
            *args, warm_variants=is_warming_up(), **kwargs
        )

    # Host row lengths size the logits of rows over several histories.
    @register_kernel(
        "attention",
        "dsa_prefill_topk",
        name="gluon_dsa_prefill_topk_mxfp4_rows_gfx950",
        solution="gluon",
        features={CANDIDATE_LENS_CPU_FEATURE},
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=MXFP4_INDEX_QUERY_FORMAT,
                    weights=dense_tensor_format(weight_dtype),
                )
                for weight_dtype in (torch.bfloat16, torch.float32)
            }
        ),
        priority=Priority.SPECIALIZED + 2,
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "index_k_format": frozenset({"mxfp4"}),
            "index_k_layout": frozenset({"packed", "page_planar"}),
            "slot_order": frozenset({"selection", "sorted"}),
        },
    )
    def gluon_dsa_prefill_topk_mxfp4_rows_gfx950(
        *args, logits_dtype: torch.dtype, **kwargs
    ):
        return _dsa_prefill_topk_fp8_rows_impl(
            *args, warm_variants=is_warming_up(), **kwargs
        )

    # BF16 plane scorers; radix ties are not lowest-index, so not batch_invariant.
    @register_kernel(
        "attention",
        "dsa_decode_topk",
        name="gluon_dsa_decode_topk_bf16_gfx950",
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
                    weights=dense_tensor_format(weight_dtype),
                )
                for weight_dtype in (torch.bfloat16, torch.float32)
            }
        ),
        priority=Priority.SPECIALIZED + 1,
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "q_len": frozenset(range(1, 9)),
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "index_k_format": frozenset({"bf16"}),
            "index_k_layout": frozenset({"packed"}),
        },
    )
    def gluon_dsa_decode_topk_bf16_gfx950(*args, logits_dtype: torch.dtype, **kwargs):
        return _dsa_decode_topk_bf16_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsa_prefill_topk",
        name="gluon_dsa_prefill_topk_bf16_gfx950",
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
                    weights=dense_tensor_format(weight_dtype),
                )
                for weight_dtype in (torch.bfloat16, torch.float32)
            }
        ),
        priority=Priority.SPECIALIZED + 1,
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "index_k_format": frozenset({"bf16"}),
            "index_k_layout": frozenset({"packed"}),
        },
    )
    def gluon_dsa_prefill_topk_bf16_gfx950(*args, logits_dtype: torch.dtype, **kwargs):
        return _dsa_prefill_topk_bf16_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsa_decode_topk",
        name="gluon_dsa_decode_topk_fp8_gfx950",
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
                    weights=dense_tensor_format(torch.float32),
                ),
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    weights=dense_tensor_format(torch.bfloat16),
                ),
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "q_len": frozenset(range(1, 9)),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed", "page_planar"}),
        },
    )
    def gluon_dsa_decode_topk_fp8_gfx950(*args, logits_dtype: torch.dtype, **kwargs):
        return _dsa_decode_topk_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsa_prefill_topk",
        name="gluon_dsa_prefill_topk_fp8_gfx950",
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
                    weights=dense_tensor_format(torch.float32),
                ),
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    weights=dense_tensor_format(torch.bfloat16),
                ),
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed", "page_planar"}),
        },
    )
    def gluon_dsa_prefill_topk_fp8_gfx950(*args, logits_dtype: torch.dtype, **kwargs):
        return _dsa_prefill_topk_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsa_decode",
        name="gluon_dsa_decode_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(q=dense_tensor_format(torch.bfloat16)),
                format_signature(q=dense_tensor_format(torch.float8_e4m3fn)),
                format_signature(q=dense_tensor_format(torch.float8_e5m2)),
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset(range(1, 9)),
            "qk_nope_head_dim": frozenset({128, 192, 256}),
            "kv_lora_rank": frozenset({128, 512}),
            "qk_rope_head_dim": frozenset({0, 64}),
            "page_size": frozenset({64}),
            "topk": _DSA_FULL_TOPK_WIDTHS,
            "has_kv_cache": frozenset({False, True}),
            "has_sparse_kv_cache": frozenset({False, True}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "topk_layout": frozenset({"global_slots"}),
            # The cores reduce the selected slots in the order they arrive.
            "slot_order": frozenset({"selection", "sorted"}),
        },
    )
    def gluon_dsa_decode_gfx950(
        *args, enable_pdl: bool = False, slot_order: str, **kwargs
    ):
        # Either slot order: the core reduces the slots as they arrive.
        del slot_order
        kwargs.pop("kv_seq_lens", None)
        return _dsa_decode_impl(*args, warm_split_variants=is_warming_up(), **kwargs)

    @register_kernel(
        "attention",
        "dsa_decode_dcp_records",
        name="gluon_dsa_decode_dcp_records_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(q=dense_tensor_format(torch.bfloat16)),
                format_signature(q=dense_tensor_format(torch.float8_e4m3fn)),
                format_signature(q=dense_tensor_format(torch.float8_e5m2)),
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset(range(1, 9)),
            "qk_nope_head_dim": frozenset({128, 192, 256}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({0, 64}),
            "page_size": frozenset({64}),
            "topk": _DSA_FULL_TOPK_WIDTHS,
            "logit_cap": frozenset({False}),
            "topk_layout": frozenset({"global_slots"}),
            # The cores reduce the selected slots in the order they arrive.
            "slot_order": frozenset({"selection", "sorted"}),
            "problem_filter": frozenset(
                {
                    traits_problem_filter(
                        gluon_dsa_decode_dcp_records_supported_gfx950,
                        "tokens",
                        "heads",
                        "topk",
                        "q_dtype",
                        "kv_dtype",
                        "kv_lora_rank",
                        "qk_rope_head_dim",
                    )
                }
            ),
        },
    )
    def gluon_dsa_decode_dcp_records_gfx950(*, slot_order: str, **kwargs):
        """``gluon_dsa_decode_gfx950``'s dense core on a rank-major query,
        its split reduction writing the DCP records."""
        # Either slot order: the core reduces the slots as they arrive.
        del slot_order
        return _dsa_decode_records_impl(warm_split_variants=is_warming_up(), **kwargs)

    def _projected_value_supported(
        *, q_dtype, kv_dtype, heads, qk_rope_head_dim, **sizes
    ):
        # Only the new BF16 split schedule adds a fused projection in serving.
        if q_dtype == torch.bfloat16 and (
            kv_dtype != torch.bfloat16 or _tuned_bf16_schedule(heads, qk_rope_head_dim)
        ):
            return False
        return gluon_dsa_decode_projected_value_supported_gfx950(
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
            heads=heads,
            qk_rope_head_dim=qk_rope_head_dim,
            **sizes,
        )

    @register_kernel(
        "attention",
        "dsa_decode_projected_value",
        name="gluon_dsa_decode_projected_value_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(q=dense_tensor_format(torch.bfloat16)),
                format_signature(q=dense_tensor_format(torch.float8_e4m3fn)),
                format_signature(q=dense_tensor_format(torch.float8_e5m2)),
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset(range(1, 9)),
            "qk_nope_head_dim": frozenset({128, 192, 256}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({0, 64}),
            "page_size": frozenset({64}),
            "topk": _DSA_FULL_TOPK_WIDTHS,
            "logit_cap": frozenset({False}),
            "topk_layout": frozenset({"global_slots"}),
            # The cores reduce the selected slots in the order they arrive.
            "slot_order": frozenset({"selection", "sorted"}),
            "gate_kind": frozenset({"none", "sigmoid"}),
            "problem_filter": frozenset(
                {
                    traits_problem_filter(
                        _projected_value_supported,
                        "tokens",
                        "heads",
                        "topk",
                        "q_dtype",
                        "kv_dtype",
                        "kv_lora_rank",
                        "qk_rope_head_dim",
                        "value_head_dim",
                    )
                }
            ),
        },
    )
    def gluon_dsa_decode_projected_value_gfx950(*, slot_order: str, **kwargs):
        """``gluon_dsa_decode_gfx950``'s dense core, its split reduction
        merging into the grouped decode GEMM's gated value projection, which
        it also quantizes per 128-column group given FP8 outputs."""
        # Either slot order: the core reduces the slots as they arrive.
        del slot_order
        return _dsa_decode_projected_value_impl(
            warm_split_variants=is_warming_up(), **kwargs
        )

    @register_kernel(
        "attention",
        "dsa_prefill",
        name="gluon_dsa_prefill_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(q=dense_tensor_format(torch.bfloat16)),
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset({1}),
            "qk_nope_head_dim": frozenset({128, 192, 256}),
            "kv_lora_rank": frozenset({128, 512}),
            "qk_rope_head_dim": frozenset({0, 64}),
            "page_size": frozenset({64}),
            "topk": _DSA_PREFILL_TOPK_WIDTHS,
            "has_kv_cache": frozenset({False, True}),
            "has_sparse_kv_cache": frozenset({False, True}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "topk_layout": frozenset({"global_slots"}),
            # The cores reduce the selected slots in the order they arrive.
            "slot_order": frozenset({"selection", "sorted"}),
        },
    )
    def gluon_dsa_prefill_gfx950(
        *args, enable_pdl: bool = False, slot_order: str, **kwargs
    ):
        # Either slot order: the core reduces the slots as they arrive.
        del slot_order
        kwargs.pop("kv_seq_lens", None)
        return _dsa_prefill_impl(*args, warm_split_variants=is_warming_up(), **kwargs)

    @register_kernel(
        "attention",
        "dsa_prefill",
        name="gluon_dsa_prefill_fp8_dense_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(q=dense_tensor_format(torch.float8_e4m3fn)),
                format_signature(q=dense_tensor_format(torch.float8_e5m2)),
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset({1}),
            "qk_nope_head_dim": frozenset({128, 192, 256}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({0, 64}),
            "page_size": frozenset({64}),
            "topk": _DSA_PREFILL_TOPK_WIDTHS,
            "has_kv_cache": frozenset({True}),
            "has_sparse_kv_cache": frozenset({False}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "topk_layout": frozenset({"global_slots"}),
            # The cores reduce the selected slots in the order they arrive.
            "slot_order": frozenset({"selection", "sorted"}),
        },
    )
    def gluon_dsa_prefill_fp8_dense_gfx950(
        *args, enable_pdl: bool = False, slot_order: str, **kwargs
    ):
        # Either slot order: the core reduces the slots as they arrive.
        del slot_order
        kwargs.pop("kv_seq_lens", None)
        return _dsa_prefill_impl(*args, warm_split_variants=is_warming_up(), **kwargs)

    @register_kernel(
        "attention",
        "dsa_prefill",
        name="gluon_dsa_prefill_union_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(q=dense_tensor_format(torch.float8_e4m3fn)),
                format_signature(q=dense_tensor_format(torch.float8_e5m2)),
            }
        ),
        # Above gluon_dsa_prefill_fp8_dense_gfx950: faster at GLM-5.3's prefill
        # shapes (8192 rows over 2048 slots) at 16 and 8 heads, where adjacent
        # rows share most of their keys. Rows that share almost none run 2-4%
        # slower, and launches of a few hundred rows slower still, even with
        # shared keys (see the ops README).
        priority=Priority.SPECIALIZED + 1,
        traits={
            "q_len": frozenset({1}),
            "qk_nope_head_dim": frozenset({128, 192, 256}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "topk": _DSA_PREFILL_TOPK_WIDTHS,
            "has_kv_cache": frozenset({True}),
            "has_sparse_kv_cache": frozenset({False}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "topk_layout": frozenset({"global_slots"}),
            # A program walks the union of adjacent rows' selections, so a
            # row's slots meet in an order (and tiles) its neighbours shape.
            "slot_order": frozenset({"selection"}),
        },
    )
    def gluon_dsa_prefill_union_gfx950(
        *args,
        enable_pdl: bool = False,
        slot_order: str,
        kv_seq_lens: torch.Tensor | None = None,
        **kwargs,
    ):
        # The core gathers the selected slots' rows directly: physical KV
        # lengths and PDL do not apply.
        del enable_pdl, slot_order, kv_seq_lens
        return _dsa_prefill_union_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsa_decode_topk",
        name="gluon_dsa_decode_topk_standard_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(q_dtype),
                    weights=dense_tensor_format(weight_dtype),
                )
                for q_dtype in (torch.bfloat16, torch.float8_e4m3fn)
                for weight_dtype in (torch.bfloat16, torch.float32)
            }
        ),
        priority=Priority.SPECIALIZED + 1,
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "q_len": frozenset({1, 2, 3, 4, 5, 6}),
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": _DSA_FULL_TOPK_WIDTHS,
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed", "page_planar"}),
        },
    )
    def gluon_dsa_decode_topk_standard_gfx1250(
        *args, logits_dtype: torch.dtype, **kwargs
    ):
        return _dsa_decode_topk_standard_gfx1250_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsa_prefill_topk",
        name="gluon_dsa_prefill_topk_standard_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(q_dtype),
                    weights=dense_tensor_format(weight_dtype),
                )
                for q_dtype in (torch.bfloat16, torch.float8_e4m3fn)
                for weight_dtype in (torch.bfloat16, torch.float32)
            }
        ),
        priority=Priority.SPECIALIZED + 1,
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": _DSA_PREFILL_TOPK_WIDTHS,
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed", "page_planar"}),
        },
    )
    def gluon_dsa_prefill_topk_standard_gfx1250(
        *args, logits_dtype: torch.dtype, **kwargs
    ):
        return _dsa_prefill_topk_standard_gfx1250_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsa_decode_topk",
        name="gluon_dsa_decode_topk_fp8_gfx1250",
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
                    weights=dense_tensor_format(torch.float32),
                ),
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    weights=dense_tensor_format(torch.bfloat16),
                ),
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "q_len": frozenset({1, 2, 3, 4, 5, 6}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": _DSA_FULL_TOPK_WIDTHS,
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed", "page_planar"}),
        },
    )
    def gluon_dsa_decode_topk_fp8_gfx1250(*args, logits_dtype: torch.dtype, **kwargs):
        return _dsa_decode_topk_gfx1250_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsa_prefill_topk",
        name="gluon_dsa_prefill_topk_fp8_gfx1250",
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
                    weights=dense_tensor_format(torch.float32),
                ),
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    weights=dense_tensor_format(torch.bfloat16),
                ),
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": _DSA_PREFILL_TOPK_WIDTHS,
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed", "page_planar"}),
        },
    )
    def gluon_dsa_prefill_topk_fp8_gfx1250(*args, logits_dtype: torch.dtype, **kwargs):
        return _dsa_prefill_topk_gfx1250_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsa_decode",
        name="gluon_dsa_decode_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(q=dense_tensor_format(torch.bfloat16)),
                format_signature(q=dense_tensor_format(torch.float8_e4m3fn)),
                format_signature(q=dense_tensor_format(torch.float8_e5m2)),
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset({1, 2, 3, 4, 5, 6}),
            "qk_nope_head_dim": frozenset({128, 192, 256}),
            "kv_lora_rank": frozenset({128, 512}),
            "qk_rope_head_dim": frozenset({0, 64}),
            "page_size": frozenset({64}),
            "topk": _DSA_FULL_TOPK_WIDTHS,
            "has_kv_cache": frozenset({False, True}),
            "has_sparse_kv_cache": frozenset({False, True}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False}),
            "topk_layout": frozenset({"global_slots"}),
        },
    )
    def gluon_dsa_decode_gfx1250(*args, enable_pdl: bool = False, **kwargs):
        kwargs.pop("kv_seq_lens", None)
        return _dsa_decode_gfx1250_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsa_prefill",
        name="gluon_dsa_prefill_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(q=dense_tensor_format(torch.bfloat16)),
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset({1}),
            "qk_nope_head_dim": frozenset({128, 192, 256}),
            "kv_lora_rank": frozenset({128, 512}),
            "qk_rope_head_dim": frozenset({0, 64}),
            "page_size": frozenset({64}),
            "topk": _DSA_PREFILL_TOPK_WIDTHS,
            "has_kv_cache": frozenset({False, True}),
            "has_sparse_kv_cache": frozenset({False, True}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False}),
            "topk_layout": frozenset({"global_slots"}),
        },
    )
    def gluon_dsa_prefill_gfx1250(*args, enable_pdl: bool = False, **kwargs):
        kwargs.pop("kv_seq_lens", None)
        return _dsa_prefill_gfx1250_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "dsa_prefill",
        name="gluon_dsa_prefill_fp8_dense_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(q=dense_tensor_format(torch.float8_e4m3fn)),
                format_signature(q=dense_tensor_format(torch.float8_e5m2)),
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset({1}),
            "qk_nope_head_dim": frozenset({128, 192, 256}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({0, 64}),
            "page_size": frozenset({64}),
            "topk": _DSA_PREFILL_TOPK_WIDTHS,
            "has_kv_cache": frozenset({True}),
            "has_sparse_kv_cache": frozenset({False}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False}),
            "topk_layout": frozenset({"global_slots"}),
        },
    )
    def gluon_dsa_prefill_fp8_dense_gfx1250(*args, enable_pdl: bool = False, **kwargs):
        kwargs.pop("kv_seq_lens", None)
        return _dsa_prefill_gfx1250_impl(*args, **kwargs)

    from tokenspeed_kernel.ops.attention.dsa import (
        INDEX_CANDIDATE_PAGES_FEATURE,
        INDEX_CANDIDATE_SCORES_OUT_FEATURE,
        DSAIndexCandidatePages,
    )

    def _compact_candidate_pages(
        pages: DSAIndexCandidatePages | None,
        local_page_table: torch.Tensor,
        query_requests: torch.Tensor,
        causal_lens: torch.Tensor,
        page_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The planned compact pages, positions and ``[rows]`` lengths, or
        this call's own."""
        from tokenspeed_kernel.ops.attention.dsa._triton.index_candidates import (
            compact_index_pages,
        )

        if pages is not None:
            return pages.pages, pages.positions, pages.lengths.reshape(-1)
        physical, positions, lengths = compact_index_pages(
            local_page_table,
            query_requests,
            causal_lens,
            page_size,
            query_group_size=1,
        )
        return physical, positions, lengths.reshape(-1)

    def _select_compact_candidates(
        scores: torch.Tensor,
        positions: torch.Tensor,
        lengths: torch.Tensor,
        page_size: int,
        topk: int,
        scores_out: torch.Tensor | None,
        ascending: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Each row's exact top-k over its first ``lengths`` compact scores,
        as logical offsets and scores, by ascending offset if ``ascending``."""
        from tokenspeed_kernel.ops.attention.dsa._triton.index_candidates import (
            gather_index_candidates,
        )
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (
            gluon_dsa_row_bounded_logical_topk_gfx950,
        )

        if not 0 < topk <= 2048:
            raise ValueError("gfx950 owned-page top-k supports at most 2048 candidates")
        select_width = next(width for width in (512, 1024, 2048) if width >= topk)
        # Owned rows are a fraction of the table-wide scores buffer.
        offsets, _ = gluon_dsa_row_bounded_logical_topk_gfx950(
            scores,
            None,
            lengths,
            topk=select_width,
            ascending=ascending,
            warm_variants=is_warming_up(),
        )
        if select_width != topk:
            # Small generic/test top-k counts refine only this bounded
            # candidate pool, never the unwritten capacity tail.
            selected = scores.gather(1, offsets.clamp_min(0).long())
            selected = torch.where(offsets >= 0, selected, -float("inf"))
            order = torch.topk(selected, topk, dim=1).indices
            if ascending:
                order = order.sort(dim=1).values
            offsets = offsets.gather(1, order)
        return gather_index_candidates(
            offsets,
            scores,
            positions,
            page_size,
            lengths=lengths,
            scores_out=scores_out,
        )

    @register_kernel(
        "attention",
        "dsa_index_candidates",
        name="gluon_dsa_index_candidates_gfx950",
        solution="gluon",
        features={INDEX_CANDIDATE_PAGES_FEATURE, INDEX_CANDIDATE_SCORES_OUT_FEATURE},
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            format_signature(
                q=dense_tensor_format(torch.float8_e4m3fn),
                weights=dense_tensor_format(dtype),
            )
            for dtype in (torch.bfloat16, torch.float32)
        ),
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed", "page_planar"}),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_dsa_index_candidates_gfx950(
        q,
        weights,
        index_k_cache,
        local_page_table,
        query_requests,
        causal_lens,
        *,
        logits_dtype: torch.dtype,
        page_size,
        topk,
        softmax_scale,
        initial_tokens,
        local_tokens,
        pages: DSAIndexCandidatePages | None = None,
        q_scales: torch.Tensor | None = None,
        query_group_size: int = 1,
        scores_out: torch.Tensor | None = None,
        index_k_format: str = "fp8_scaled",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from tokenspeed_kernel.ops.attention.dsa._triton.index_candidates import (
            mask_index_scores,
        )
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.index_candidates import (
            launch_gluon_dsa_index_candidates_gfx950,
        )

        if q_scales is None:
            raise ValueError("gfx950 owned-page scorer requires query scales")
        physical, positions, lengths = _compact_candidate_pages(
            pages, local_page_table, query_requests, causal_lens, page_size
        )
        scores = launch_gluon_dsa_index_candidates_gfx950(
            q.contiguous(),
            q_scales.contiguous(),
            # The scorer takes strided rows, such as a slice of a fused
            # key and head-weight projection.
            weights if weights.stride(-1) == 1 else weights.contiguous(),
            index_k_cache,
            physical,
            lengths,
            page_size=page_size,
            softmax_scale=softmax_scale,
            query_group_size=query_group_size,
            query_requests=query_requests.to(torch.int32).contiguous(),
            request_count=local_page_table.shape[0],
            index_k_format=index_k_format,
        )
        if initial_tokens or local_tokens:
            # Without mandatory windows the mask has nothing to add: the
            # scorer stores non-finite scores as -inf, and every row's
            # length ends at its causal length.
            mask_index_scores(
                scores,
                positions,
                lengths,
                causal_lens,
                page_size,
                initial_tokens,
                local_tokens,
                mask_tail=False,
            )
        return _select_compact_candidates(
            scores, positions, lengths, page_size, topk, scores_out
        )

    @register_kernel(
        "attention",
        "dsa_index_candidates",
        name="gluon_dsa_index_candidates_bf16_gfx950",
        solution="gluon",
        features={INDEX_CANDIDATE_PAGES_FEATURE, INDEX_CANDIDATE_SCORES_OUT_FEATURE},
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            format_signature(
                q=dense_tensor_format(torch.bfloat16),
                weights=dense_tensor_format(dtype),
            )
            for dtype in (torch.bfloat16, torch.float32)
        ),
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed", "page_planar"}),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_dsa_index_candidates_bf16_gfx950(
        q: torch.Tensor,
        weights: torch.Tensor,
        index_k_cache: torch.Tensor,
        local_page_table: torch.Tensor,
        query_requests: torch.Tensor,
        causal_lens: torch.Tensor,
        *,
        logits_dtype: torch.dtype,
        page_size: int,
        topk: int,
        softmax_scale: float,
        initial_tokens: int,
        local_tokens: int,
        pages: DSAIndexCandidatePages | None = None,
        q_scales: torch.Tensor | None = None,
        query_group_size: int = 1,
        scores_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """BF16 queries with the portable leaf's score bits: its arithmetic
        over the compact owned pages, then the row-bounded top-k, so the cost
        follows the owned keys instead of the page table's width."""
        from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
            compact_page_logits,
        )

        if q_scales is not None:
            raise ValueError("BF16 index queries take no query scales")
        physical, positions, lengths = _compact_candidate_pages(
            pages, local_page_table, query_requests, causal_lens, page_size
        )
        scores = compact_page_logits(
            q,
            weights,
            index_k_cache,
            physical,
            positions,
            lengths,
            causal_lens,
            page_size=page_size,
            softmax_scale=softmax_scale,
            initial_tokens=initial_tokens,
            local_tokens=local_tokens,
        )
        # Attention sums a row's keys in this order. It must not depend on the
        # time at which the top-k's waves arrive.
        return _select_compact_candidates(
            scores, positions, lengths, page_size, topk, scores_out, ascending=True
        )

    # mxfp4 queries over mxfp4 pages take the same owned-page scorer.
    register_kernel(
        "attention",
        "dsa_index_candidates",
        name="gluon_dsa_index_candidates_mxfp4_gfx950",
        solution="gluon",
        features={INDEX_CANDIDATE_PAGES_FEATURE, INDEX_CANDIDATE_SCORES_OUT_FEATURE},
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            format_signature(
                q=MXFP4_INDEX_QUERY_FORMAT,
                weights=dense_tensor_format(dtype),
            )
            for dtype in (torch.bfloat16, torch.float32)
        ),
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "index_k_format": frozenset({"mxfp4"}),
            "index_k_layout": frozenset({"packed", "page_planar"}),
        },
        priority=Priority.SPECIALIZED,
    )(gluon_dsa_index_candidates_gfx950)

    @register_kernel(
        "attention",
        "dsa_select_owned_candidates",
        name="gluon_dsa_select_owned_candidates_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {format_signature(scores=dense_tensor_format(torch.float32))}
        ),
        traits={
            "topk": frozenset({512, 1024, 2048}),
            "problem_filter": frozenset(
                {
                    traits_problem_filter(
                        gathered_owned_selection_supported,
                        "ranks",
                        "rows",
                        "topk",
                        "rank_stride",
                    )
                }
            ),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_dsa_select_owned_candidates_gfx950(
        scores: torch.Tensor,
        positions: torch.Tensor,
        local_page_table: torch.Tensor,
        query_requests: torch.Tensor,
        *,
        rank: int,
        topk: int,
        page_size: int,
        out: torch.Tensor | None = None,
        lens_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``dsa_select_owned_candidates`` in one launch over the gathered
        scores, for sizes ``dsa_select_owned_candidates_supported`` admits."""
        return gluon_dsa_select_owned_from_gathered_gfx950(
            scores,
            positions,
            local_page_table,
            query_requests,
            rank=rank,
            topk=topk,
            page_size=page_size,
            out=out,
            lens_out=lens_out,
        )

    @register_kernel(
        "attention",
        "dsa_merge_candidates",
        name="gluon_dsa_merge_candidates_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {format_signature(records=dense_tensor_format(torch.int32))}
        ),
        traits={
            "problem_filter": frozenset(
                {
                    traits_problem_filter(
                        merge_candidates_supported, "ranks", "candidates"
                    )
                }
            ),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_dsa_merge_candidates_gfx950(
        records: torch.Tensor, *, topk: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``dsa_merge_candidates`` in one launch: the radix-selected k-th
        score and the candidate-order tie quota of
        ``triton_dsa_merge_candidates``, bit for bit, without a ``torch.topk``,
        for the sizes ``merge_candidates_supported`` admits."""
        return launch_gluon_dsa_merge_candidates_gfx950(records, topk=topk)
