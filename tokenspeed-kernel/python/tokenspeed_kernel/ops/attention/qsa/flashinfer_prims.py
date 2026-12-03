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

"""Blackwell FlashInfer PrimTS registration for grouped QSA attention."""

import torch
from tokenspeed_kernel.ops.attention.qsa.metadata import QSASparseMetadata
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature


def flashinfer_prims_qsa_sparse_attention(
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
    sparse_metadata: QSASparseMetadata,
    q_scale: float | None = None,
) -> torch.Tensor:
    """Use logical candidates to reuse KV within request-local query groups.

    Args:
        q: BF16 or E4M3 FP8 queries [tokens, query_heads, head_dim].
        k_cache: Flattened BF16 or E4M3 FP8 keys [slots, kv_heads, head_dim].
        v_cache: Values with the same dtype and geometry as the keys.
        selected_slots: Equivalent physical candidates used by fallback kernels.
        scale: QK softmax scale.
        max_seqlen_q: Uniform decode query width, or ``None`` for ragged queries.
            Logical metadata describes each request's actual query rows.
        metadata_capacity_rows: Fallback reservation; PrimTS sizes its shared
            workspace from the logical metadata's actual geometry.
        k_scale: Optional Python scalar key descale.
        v_scale: Optional Python scalar value descale.
        sparse_metadata: Logical candidates, positions and request boundaries.
        q_scale: Scalar descale for FP8 queries.

    Returns:
        BF16 output with the query shape.
    """
    from tokenspeed_kernel.thirdparty.flashinfer.qsa_prims import qsa_attention

    if sparse_metadata is None:
        raise ValueError("PrimTS QSA requires logical selection metadata")
    if (
        isinstance(q_scale, torch.Tensor)
        or isinstance(k_scale, torch.Tensor)
        or isinstance(v_scale, torch.Tensor)
    ):
        raise TypeError("PrimTS QSA requires Python scalar Q/K/V scales")
    softmax_scale = scale * (1.0 if k_scale is None else k_scale)
    if q_scale is not None:
        softmax_scale *= q_scale
    # Logical metadata supplies the candidates and actual ragged row geometry.
    del selected_slots, max_seqlen_q, metadata_capacity_rows
    return qsa_attention(
        q,
        k_cache,
        v_cache,
        sparse_metadata,
        scale=softmax_scale,
        v_scale=1.0 if v_scale is None else v_scale,
    )


if current_platform().is_nvidia:
    register_kernel(
        "attention",
        "qsa_sparse_attention",
        name="flashinfer_prims_qsa_sparse_attention",
        solution="flashinfer_prims",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 0),
            max_arch_version=ArchVersion(10, 3),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(dtype),
                    k_cache=dense_tensor_format(dtype),
                    v_cache=dense_tensor_format(dtype),
                )
                for dtype in (torch.bfloat16, torch.float8_e4m3fn)
            }
        ),
        features=frozenset({"qsa_sparse_metadata", "q_scale"}),
        traits={
            "has_sparse_metadata": frozenset({True}),
            "scalar_scales": frozenset({True}),
            "head_dim": frozenset({64, 128, 256}),
            "value_head_dim": frozenset({64, 128, 256}),
            "equal_head_dims": frozenset({True}),
            "block_size": frozenset({4, 8, 16, 32, 64, 128}),
            "block_topk": frozenset(range(1, 513)),
            "page_size": frozenset({4, 8, 16, 32, 64, 128, 256, 512, 1024}),
            "q_heads_per_kv": frozenset(range(1, 129)),
        },
        priority=Priority.SPECIALIZED,
    )(flashinfer_prims_qsa_sparse_attention)
