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
from tokenspeed_kernel.ops.kvcache import valid_fp4_kv_layout
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import (
    NVFP4_BLOCK_SCALE,
    dense_tensor_format,
    format_signature,
    tensor_format,
)


def can_use_primts_fp4_layout(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: float | torch.Tensor | None,
    v_scale: float | torch.Tensor | None,
    page_size: int,
) -> bool:
    """Check the TMA layout of D256 cache rows and any separate scales."""
    if (
        page_size < 4
        or k_cache.shape[0] % page_size
        or not valid_fp4_kv_layout(k_cache, v_cache, k_scale, v_scale, head_dim=256)
    ):
        return False
    planes = (k_cache, v_cache)
    if k_scale is not None:
        planes += (k_scale, v_scale)
    for cache in planes:
        if cache.data_ptr() % 16:
            return False
        span = cache.shape[-1]
        for stride, extent in sorted(
            zip(cache.stride()[:2], cache.shape[:2], strict=True)
        ):
            if stride <= 0 or stride % 16 or (extent > 1 and stride < span):
                return False
            span += stride * (extent - 1)
    return True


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
        k_cache: Flattened BF16, E4M3 FP8, or D256 FP4 keys, including inline
            scales if used.
        v_cache: Flattened values with the same dtype and layout as the keys.
        selected_slots: Equivalent physical candidates used by fallback kernels.
        scale: QK softmax scale.
        max_seqlen_q: Uniform decode query width, or ``None`` for ragged queries.
            Logical metadata describes each request's actual query rows.
        metadata_capacity_rows: Fallback reservation; PrimTS sizes its shared
            workspace from the logical metadata's actual geometry.
        k_scale: Optional scalar key descale or token-major FP4 scale plane.
        v_scale: Optional scalar value descale or four-token-interleaved FP4
            scale plane.
        sparse_metadata: Logical candidates, positions and request boundaries.
        q_scale: Scalar descale for FP8 queries.

    Returns:
        BF16 output with the query shape.
    """
    from tokenspeed_kernel.thirdparty.flashinfer.qsa_prims import qsa_attention

    if sparse_metadata is None:
        raise ValueError("PrimTS QSA requires logical selection metadata")
    fp4_kv = k_cache.dtype == torch.uint8
    kv_scale_factors = None
    if fp4_kv:
        if q_scale is not None:
            raise TypeError("PrimTS FP4 QSA does not support q_scale")
        if k_scale is not None or v_scale is not None:
            if not isinstance(k_scale, torch.Tensor) or not isinstance(
                v_scale, torch.Tensor
            ):
                raise TypeError(
                    "PrimTS FP4 requires both scale planes or inline scales"
                )
            kv_scale_factors = (k_scale, v_scale)
        value_descale = 1.0
    else:
        if (
            isinstance(q_scale, torch.Tensor)
            or isinstance(k_scale, torch.Tensor)
            or isinstance(v_scale, torch.Tensor)
        ):
            raise TypeError("PrimTS QSA requires Python scalar Q/K/V scales")
        scale *= 1.0 if k_scale is None else k_scale
        if q_scale is not None:
            scale *= q_scale
        value_descale = 1.0 if v_scale is None else v_scale
    split_kv = fp4_kv and max_seqlen_q is not None
    # Logical metadata supplies the candidates and actual ragged row geometry.
    del selected_slots, metadata_capacity_rows
    return qsa_attention(
        q,
        k_cache,
        v_cache,
        sparse_metadata,
        scale=scale,
        v_scale=value_descale,
        kv_scale_factors=kv_scale_factors,
        split_kv=split_kv,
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
                *(
                    format_signature(
                        q=dense_tensor_format(dtype),
                        k_cache=dense_tensor_format(dtype),
                        v_cache=dense_tensor_format(dtype),
                    )
                    for dtype in (torch.bfloat16, torch.float8_e4m3fn)
                ),
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    k_cache=tensor_format(
                        "nvfp4", torch.uint8, scale=NVFP4_BLOCK_SCALE
                    ),
                    v_cache=tensor_format(
                        "nvfp4", torch.uint8, scale=NVFP4_BLOCK_SCALE
                    ),
                ),
            }
        ),
        features=frozenset({"qsa_sparse_metadata", "q_scale"}),
        traits={
            "has_sparse_metadata": frozenset({True}),
            "supported_primts_layout": frozenset({True}),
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
