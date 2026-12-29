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

"""Ascend solutions for the common DSA kernel interfaces.

Communication and context-parallel scheduling deliberately do not live here.
This module has the same role as :mod:`dsa.cuda`: it adapts device operators to
the vendor-neutral tokenspeed-kernel boundary.
"""

from __future__ import annotations

import torch

from tokenspeed_kernel.op_profile import OpProfile
from tokenspeed_kernel.platform import CapabilityRequirement, current_platform
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = ["ascend_dsa_kernels", "ascend_dsa_cp_metadata"]

platform = current_platform()
_kernels = None


def ascend_dsa_cp_metadata(table, lengths, **kwargs):
    """Write DSA query/group metadata and slots into caller-provided buffers.

    INT32 ``table[B,P]`` and ``lengths[B]`` expand to R=B*query_width causal
    query rows. ``out[R,P]`` and the per-query vectors receive local metadata;
    ``index_*`` buffers have R/query_group_size grouped rows. Optional global
    ``slots`` map to matching INT64 ``local_slots``, with -1 for skipped writes.
    Returns None; buffers are updated in place and retained through graph use.
    See :func:`tokenspeed_kernel_npu.ops.dsa.dsa_cp_metadata` for all keyword
    arguments, output shapes and ownership semantics.
    """
    from tokenspeed_kernel_npu.ops.dsa import dsa_cp_metadata

    dsa_cp_metadata(table, lengths, **kwargs)


def ascend_dsa_kernels():
    """Return the process-local Ascend DSA operator adapter."""
    global _kernels
    if not platform.is_npu:
        raise RuntimeError("Ascend DSA kernels require an NPU platform")
    if _kernels is None:
        from tokenspeed_kernel_npu.ops.dsa import AscendDSAKernels

        _kernels = AscendDSAKernels()
    return _kernels


def ascend_qcp_prefill_cache_metadata(*args, **kwargs):
    """Build QCP workspace addresses and query bounds for DSA/MLA readers."""
    from tokenspeed_kernel_npu.ops.dsa import AscendDSAKernels

    return AscendDSAKernels.qcp_prefill_metadata(*args, **kwargs)


def ascend_prepare_dsa_qcp_prefill(*args, **kwargs):
    """Create QCP KV/Index-K transport without binding numerical operators."""
    from tokenspeed_kernel_npu.ops.dsa import AscendDSAKernels

    return AscendDSAKernels.prepare_qcp_prefill(*args, **kwargs)


def ascend_prepare_dsa_resources(*, group, rank, heads):
    """Bind operator-owned views of the existing HCCL windows before capture."""
    from tokenspeed_kernel.ops.attention.dsa import DSAResources

    ascend_dsa_kernels()
    # The shared MLA/DSA entry accepts the model's actual H32/H64 geometry.
    window = torch.ops.custom.mla_prepare_prolog_window(group, rank, heads, 8)
    try:
        prepared = {
            rows: torch.ops.custom.mla_prepare_lse_buffers(group, rows, rank, heads, 8)
            for rows in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
        }
    except BaseException:
        torch.ops.custom.dsa_release_prolog_window(window)
        raise
    return DSAResources(
        window,
        prepared,
        release=torch.ops.custom.dsa_release_prolog_window,
    )


def validate_dsa_context_parallel(*, rank_size, num_heads):
    """Validate the installed communication ABI before allocating resources.

    This is a resource capability check, not forward computation dispatch.
    """
    ascend_dsa_kernels().require_fused_context_parallel(
        rank_size=rank_size, num_heads=num_heads
    )


def validate_dsa_prolog(*, index_heads):
    """Validate the native producer ABI before preparing weights and buffers."""
    ascend_dsa_kernels().require_fused_prolog(index_heads=index_heads)


def ascend_dsa_store_index_keys(*args, **kwargs):
    # Cache writes do not depend on either numerical Indexer/SFA provider.
    from tokenspeed_kernel_npu.ops.dsa import AscendDSAKernels

    return AscendDSAKernels.scatter(*args, **kwargs)


def ascend_dsa_paged_select_indices(*args, **kwargs):
    return ascend_dsa_kernels().index(*args, **kwargs)


def ascend_dsa_paged_select_candidates(*args, **kwargs):
    return ascend_dsa_kernels().index_partial(*args, **kwargs)


def ascend_dsa_select_local_indices(*args, **kwargs):
    return ascend_dsa_kernels().select_local(*args, **kwargs)


def ascend_dsa_merge_topk(*args, **kwargs):
    return ascend_dsa_kernels().merge_topk_fused(*args, **kwargs)


def ascend_dsa_paged_attention(*args, **kwargs):
    return ascend_dsa_kernels().attention(*args, **kwargs)


def ascend_dsa_paged_attention_partial(*args, **kwargs):
    return ascend_dsa_kernels().attention_partial(*args, **kwargs)


def ascend_dsa_merge_partials(*args, **kwargs):
    return ascend_dsa_kernels().merge_partials(*args, **kwargs)


def ascend_dsa_merge_lse_direct(*args, **kwargs):
    return ascend_dsa_kernels().merge_lse_direct(*args, **kwargs)


def ascend_dsa_prepare_projection_weight(*args, **kwargs):
    return ascend_dsa_kernels().prepare_projection_weight(*args, **kwargs)


def ascend_dsa_fused_prolog(*args, **kwargs):
    return ascend_dsa_kernels().fused_prolog(*args, **kwargs)


def ascend_dsa_output_projection_partial(*args, **kwargs):
    return ascend_dsa_kernels().output_projection_partial(*args, **kwargs)


if platform.is_npu:
    register_kernel(
        "attention",
        "dsa_store_index_keys",
        name="ascend_dsa_store_index_keys",
        solution="ascend",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=[format_signature(input=dense_tensor_format(torch.bfloat16))],
        priority=Priority.PERFORMANT,
    )(ascend_dsa_store_index_keys)

    register_kernel(
        "attention",
        "dsa_paged_select_indices",
        name="ascend_dsa_paged_select_indices",
        solution="ascend",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=[format_signature(input=dense_tensor_format(torch.bfloat16))],
        priority=Priority.PERFORMANT,
    )(ascend_dsa_paged_select_indices)

    register_kernel(
        "attention",
        "dsa_paged_select_candidates",
        name="ascend_dsa_paged_select_candidates",
        solution="ascend",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=[format_signature(input=dense_tensor_format(torch.bfloat16))],
        priority=Priority.PERFORMANT,
    )(ascend_dsa_paged_select_candidates)

    register_kernel(
        "attention",
        "dsa_select_local_indices",
        name="ascend_dsa_select_local_indices",
        solution="ascend",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=[format_signature(input=dense_tensor_format(torch.int32))],
        priority=Priority.PERFORMANT,
    )(ascend_dsa_select_local_indices)

    register_kernel(
        "attention",
        "dsa_merge_topk",
        name="ascend_dsa_merge_topk",
        solution="ascend",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=[format_signature(input=dense_tensor_format(torch.int32))],
        priority=Priority.PERFORMANT,
    )(ascend_dsa_merge_topk)

    register_kernel(
        "attention",
        "dsa_paged_attention",
        name="ascend_dsa_paged_attention",
        solution="ascend",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=[format_signature(input=dense_tensor_format(torch.bfloat16))],
        priority=Priority.PERFORMANT,
        profile=OpProfile("ascend_dsa_attention.v1"),
    )(ascend_dsa_paged_attention)

    register_kernel(
        "attention",
        "dsa_paged_attention_partial",
        name="ascend_dsa_paged_attention_partial",
        solution="ascend",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=[format_signature(input=dense_tensor_format(torch.bfloat16))],
        priority=Priority.PERFORMANT,
        profile=OpProfile("ascend_dsa_attention.v1"),
    )(ascend_dsa_paged_attention_partial)

    register_kernel(
        "attention",
        "dsa_merge_partials",
        name="ascend_dsa_merge_partials",
        solution="ascend",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=[format_signature(input=dense_tensor_format(torch.float32))],
        priority=Priority.PERFORMANT,
        profile=OpProfile("ascend_dsa_merge.v1"),
    )(ascend_dsa_merge_partials)

    register_kernel(
        "attention",
        "dsa_merge_lse_direct",
        name="ascend_dsa_merge_lse_direct",
        solution="ascend",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=[format_signature(input=dense_tensor_format(torch.float32))],
        priority=Priority.PERFORMANT,
        profile=OpProfile("ascend_dsa_merge.v1"),
    )(ascend_dsa_merge_lse_direct)

    register_kernel(
        "attention",
        "dsa_prepare_projection_weight",
        name="ascend_dsa_prepare_projection_weight",
        solution="ascend",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=[format_signature(input=dense_tensor_format(torch.bfloat16))],
        priority=Priority.PERFORMANT,
    )(ascend_dsa_prepare_projection_weight)

    register_kernel(
        "attention",
        "dsa_fused_prolog",
        name="ascend_dsa_fused_prolog",
        solution="ascend",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=[format_signature(input=dense_tensor_format(torch.bfloat16))],
        priority=Priority.PERFORMANT,
    )(ascend_dsa_fused_prolog)

    register_kernel(
        "attention",
        "dsa_output_projection_partial",
        name="ascend_dsa_output_projection_partial",
        solution="ascend",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=[format_signature(input=dense_tensor_format(torch.bfloat16))],
        priority=Priority.PERFORMANT,
    )(ascend_dsa_output_projection_partial)

    register_kernel(
        "attention",
        "dsa_prepare_resources",
        name="ascend_prepare_dsa_resources",
        solution="ascend",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=[format_signature()],
        priority=Priority.PERFORMANT,
    )(ascend_prepare_dsa_resources)

    @register_kernel(
        "attention",
        "dsa_interleave_rope",
        name="ascend_dsa_interleave_rope",
        solution="ascend",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=frozenset(
            {
                format_signature(tensor=dense_tensor_format(torch.bfloat16)),
                format_signature(tensor=dense_tensor_format(torch.float32)),
            }
        ),
        traits={"rope_dim": frozenset({64})},
        priority=Priority.PERFORMANT,
        profile=OpProfile("ascend_rope.v1", scalar_args=("rope_dim",)),
    )
    def ascend_dsa_interleave_rope(
        tensor: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        rope_dim: int,
    ) -> torch.Tensor:
        return ascend_dsa_kernels().interleave_rope(
            tensor,
            positions,
            cos_sin_cache,
            rope_dim=rope_dim,
        )

    @register_kernel(
        "attention",
        "dsa_decode_topk",
        name="ascend_lightning_indexer_dsa_decode_topk",
        solution="ascend",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    weights=dense_tensor_format(torch.bfloat16),
                ),
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    weights=dense_tensor_format(torch.float32),
                ),
            }
        ),
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "index_heads": frozenset({16}),
            "head_dim": frozenset({128}),
            "topk": frozenset({2048}),
            "page_size": frozenset({128}),
            "q_len_per_req": frozenset({1}),
            "index_k_layout": frozenset({"page_planar"}),
        },
        features={"logical_offsets", "forced_initial_local"},
        priority=Priority.PERFORMANT,
    )
    def ascend_lightning_indexer_dsa_decode_topk(
        q: torch.Tensor,
        weights: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        page_size: int,
        topk: int,
        softmax_scale: float,
        q_len_per_req: int,
        index_k_cache: torch.Tensor | None,
        seq_lens_2d: torch.Tensor | None,
        plan: object | None,
        out: torch.Tensor | None,
        lens_out: torch.Tensor | None,
        topk_layout: str,
        block_table_base_offsets: torch.Tensor | None,
        initial_tokens: int,
        local_tokens: int,
        *,
        logits_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del softmax_scale, seq_lens_2d, plan, block_table_base_offsets
        if index_k_cache is None:
            raise ValueError("Ascend LightningIndexer requires index_k_cache")
        if q_len_per_req != 1:
            raise ValueError(
                "Ascend LightningIndexer decode currently requires q_len=1"
            )
        if topk_layout != "logical_offsets":
            raise ValueError("Ascend LightningIndexer returns logical offsets")
        q_ends = torch.arange(1, q.shape[0] + 1, dtype=torch.int32, device=q.device)
        indices, _ = ascend_dsa_kernels().index(
            q,
            index_k_cache,
            weights,
            q_ends,
            seq_lens,
            block_table,
            topk,
            initial_tokens,
            local_tokens,
        )
        if out is not None:
            out.copy_(indices)
            indices = out
        lengths = seq_lens.to(torch.int32).clamp(max=topk)
        if lens_out is not None:
            lens_out.copy_(lengths)
            lengths = lens_out
        return indices, lengths
