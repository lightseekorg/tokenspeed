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
from tokenspeed_kernel.ops.attention.dsv41._gluon.indexer import (
    launch_gfx950_logits,
    launch_gfx1250_logits,
    run_dsv41_csa2_index_topk,
    select_blocks_gfx950,
    select_rows_gfx950,
    select_rows_gfx1250,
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
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        launch_gluon_dsv41_dense_prefill_gfx950 as _dsv41_dense_prefill_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        launch_gluon_dsv41_rope_inplace_gfx950,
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

    _SIGNATURES = frozenset({format_signature(x=dense_tensor_format(torch.bfloat16))})
    _INDEX_TRAITS = {
        "index_heads": frozenset(range(1, 33)),
        "index_k_format": frozenset({"mxfp4"}),
        "index_shards": frozenset({1}),
        "native_indexer": frozenset({False}),
    }
    # The gfx950 wrapper resolves the selected rows' slots into slots.out.
    _GFX950_INDEX_TRAITS = {
        **_INDEX_TRAITS,
        "supports_selection_slots": frozenset({True}),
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
            "selected_width": frozenset({128, 384, 512, 640, 768, 1024, 1152}),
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
    ):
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
    ):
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
        )

    _GFX950 = CapabilityRequirement(
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
        vendors=frozenset({"amd"}),
    )
    _ROPE_SIGNATURES = frozenset(
        format_signature(values=dense_tensor_format(t))
        for t in (torch.bfloat16, torch.float16)
    )

    @register_kernel(
        "attention",
        "dsv41_rope_inplace",
        name="gluon_dsv41_rope_inplace_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_ROPE_SIGNATURES,
        traits={},
        priority=Priority.SPECIALIZED,
    )
    def gluon_dsv41_rope_inplace_gfx950(values, positions, cache):
        """Rotate the RoPE tail of each row in place (interleaved pairs).

        Args:
            values: BF16/FP16 ``[T, D]`` or ``[T, H, D]`` rows; the last ``R``
                columns, pairs interleaved, are rotated in place, where ``R``
                is the cache width.
            positions: ``[T]`` token positions; negative (padding) positions
                use position 0.
            cache: FP32 ``[P, R]`` table for positions below ``P``: cosine
                then sine halves.

        Returns:
            ``values`` itself, with its RoPE tail rotated in place.
        """
        return launch_gluon_dsv41_rope_inplace_gfx950(
            values, positions, cache, None, 1.0
        )

    @register_kernel(
        "attention",
        "dsv41_rope_weights_inplace",
        name="gluon_dsv41_rope_weights_inplace_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_ROPE_SIGNATURES,
        traits={},
        priority=Priority.SPECIALIZED,
    )
    def gluon_dsv41_rope_weights_inplace_gfx950(
        values, positions, cache, weights, weight_scale
    ):
        """Rotate the RoPE tail of each row and scale its head weights, in place.

        Args:
            values: BF16/FP16 ``[T, D]`` or ``[T, H, D]`` rows; the last ``R``
                columns, pairs interleaved, are rotated in place, where ``R``
                is the cache width.
            positions: ``[T]`` token positions; negative (padding) positions
                use position 0.
            cache: FP32 ``[P, R]`` table for positions below ``P``: cosine
                then sine halves.
            weights: ``[T, H]`` per-head weights (``H`` is 1 for 2-D
                ``values``), multiplied in place by ``weight_scale``.
            weight_scale: Scalar factor applied to every weight.

        Returns:
            ``values`` itself, with its RoPE tail rotated in place.
        """
        return launch_gluon_dsv41_rope_inplace_gfx950(
            values, positions, cache, weights, weight_scale
        )
