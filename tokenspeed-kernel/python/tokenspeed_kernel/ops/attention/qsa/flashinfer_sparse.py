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

"""SM90 FlashInfer default registration for QSA sparse attention."""

from __future__ import annotations

import math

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
from tokenspeed_kernel.thirdparty.flashinfer.qsa_sparse_paged import (
    is_available as _flashinfer_sparse_available,
)

_SM90 = ArchVersion(9, 0)
_HEAD_DIM = 256
_MAX_Q_HEADS_PER_KV = 16
_SUPPORTED_KV_DTYPES = (torch.uint8, torch.float8_e4m3fn, torch.bfloat16)


def supports_flashinfer_sparse_cache(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: float | torch.Tensor | None,
    v_scale: float | torch.Tensor | None,
    page_size: int,
) -> bool:
    """Pool layout accepted by FlashInfer default, shared by planning and dispatch."""
    if not _flashinfer_sparse_available():
        return False
    if (
        page_size <= 0
        or k_cache.dtype not in _SUPPORTED_KV_DTYPES
        or k_cache.dtype != v_cache.dtype
        or k_cache.shape != v_cache.shape
        or k_cache.shape[0] < page_size
        or k_cache.shape[0] % page_size != 0
        or k_cache.stride() != v_cache.stride()
        or k_cache.stride(-1) != 1
    ):
        return False
    if k_cache.dtype == torch.uint8:
        if k_scale is not None or v_scale is not None:
            return False
        if not valid_fp4_kv_layout(
            k_cache, v_cache, k_scale, v_scale, head_dim=_HEAD_DIM
        ):
            return False
    elif k_cache.dtype == torch.float8_e4m3fn:
        if (
            k_cache.shape[-1] != _HEAD_DIM
            or isinstance(k_scale, torch.Tensor)
            or isinstance(v_scale, torch.Tensor)
        ):
            return False
    else:
        # BF16 KV cache must be unscaled and match the fixed D256 head width.
        if k_cache.shape[-1] != _HEAD_DIM or k_scale is not None or v_scale is not None:
            return False
    # FlashInfer requires 16-byte aligned base and outer strides for K/V rows
    # (and for inline NVFP4, 128 payload + 16 scale bytes share that alignment).
    s0, s1 = k_cache.stride(0), k_cache.stride(1)
    if s0 <= 0 or s1 <= 0:
        return False
    elem_bytes = k_cache.element_size()
    stride_bytes = elem_bytes * math.gcd(s0, s1)
    for cache in (k_cache, v_cache):
        if math.gcd(cache.data_ptr(), stride_bytes) % 16 != 0:
            return False
    return True


def can_use_flashinfer_sparse_layout(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: float | torch.Tensor | None,
    v_scale: float | torch.Tensor | None,
    sparse_metadata: QSASparseMetadata | None,
    *,
    scale: float | None = None,
) -> bool:
    """Check whether inputs match FlashInfer's SM90 default QSA ABI.

    Supports inline-scale NVFP4 (``uint8`` with ``k_scale is None and v_scale is
    None``), scalar-scaled FP8 (``float8_e4m3fn``), and unscaled BF16 at D256.
    FlashInfer hardcodes ``1 / sqrt(head_dim)`` for BF16 caches, so non-default
    softmax scales on BF16 fall back to FA2. Separate NVFP4 scale planes stay on
    Triton because V scales are four-token-interleaved.
    The adapter expands selected block IDs into packed int32 logical indices.
    """
    if sparse_metadata is None:
        return False
    if (
        not q.is_cuda
        or q.dtype != torch.bfloat16
        or q.shape[-1] != _HEAD_DIM
        or q.stride(-1) != 1
        or math.gcd(q.data_ptr(), q.element_size() * math.gcd(q.stride(0), q.stride(1)))
        % 8
        != 0
    ):
        return False
    if (
        k_cache.dtype == torch.bfloat16
        and scale is not None
        and not math.isclose(float(scale), _HEAD_DIM**-0.5, rel_tol=1e-6, abs_tol=1e-8)
    ):
        return False
    if (
        sparse_metadata.block_size <= 0
        or k_cache.device != q.device
        or not supports_flashinfer_sparse_cache(
            k_cache, v_cache, k_scale, v_scale, sparse_metadata.page_size
        )
    ):
        return False
    table = sparse_metadata.block_table
    requests = sparse_metadata.token_to_request
    blocks = sparse_metadata.selected_blocks
    positions = sparse_metadata.query_positions
    return (
        table.device == q.device
        and table.dtype == torch.int32
        and table.numel() > 0
        and table.stride(1) == 1
        and requests.device == q.device
        and requests.dtype == torch.int32
        and requests.is_contiguous()
        and blocks.device == q.device
        and blocks.stride(1) == 1
        and blocks.shape[1] >= 1
        and positions.device == q.device
        and positions.is_contiguous()
    )


def flashinfer_sparse_qsa_sparse_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor | None,
    *,
    scale: float,
    max_seqlen_q: int | None,
    metadata_capacity_rows: int | None,
    k_scale: float | torch.Tensor | None,
    v_scale: float | torch.Tensor | None,
    sparse_metadata: QSASparseMetadata,
) -> torch.Tensor:
    """Run SM90 NVFP4/FP8/BF16 QSA attention with FlashInfer's default backend.

    Args:
        q: BF16 queries ``[tokens, query_heads, 256]``.
        k_cache: Flattened paged keys ``[slots, kv_heads, width]`` in inline
            NVFP4 (``uint8``, width 144), FP8 (``float8_e4m3fn``, width 256),
            or BF16 (``bfloat16``, width 256).
        v_cache: Flattened paged values matching ``k_cache``.
        selected_slots: Unused physical slots; logical candidates come from
            ``sparse_metadata``.
        scale: QK softmax scale.
        max_seqlen_q: Uniform decode query width, or ``None`` for prefill.
        metadata_capacity_rows: Fallback reservation, unused here.
        k_scale: ``None`` for inline NVFP4/BF16, or scalar float for FP8.
        v_scale: ``None`` for inline NVFP4/BF16, or scalar float for FP8.
        sparse_metadata: Logical candidates, positions, and request boundaries.

    Returns:
        BF16 attention output with the query shape.
    """
    # Forced kernel overrides bypass registry capability checks.
    platform = current_platform()
    if not platform.is_nvidia or platform.arch_version != _SM90:
        raise ValueError("FlashInfer default QSA requires NVIDIA SM90")

    from tokenspeed_kernel.thirdparty.flashinfer.qsa_sparse_paged import (
        qsa_sparse_paged_qsa_attention,
    )

    if sparse_metadata is None:
        raise ValueError("FlashInfer sparse QSA requires logical selection metadata")
    if k_cache.dtype not in _SUPPORTED_KV_DTYPES:
        raise ValueError(
            f"FlashInfer sparse QSA does not support KV dtype {k_cache.dtype}"
        )
    if k_cache.dtype in (torch.uint8, torch.bfloat16) and (
        k_scale is not None or v_scale is not None
    ):
        raise ValueError(
            "FlashInfer sparse QSA requires k_scale=None and v_scale=None for "
            f"{k_cache.dtype} KV caches"
        )
    if isinstance(k_scale, torch.Tensor) or isinstance(v_scale, torch.Tensor):
        raise ValueError("FlashInfer sparse QSA requires scalar scales for FP8")
    del selected_slots, metadata_capacity_rows
    return qsa_sparse_paged_qsa_attention(
        q,
        k_cache,
        v_cache,
        sparse_metadata,
        scale=scale,
        is_prefill=max_seqlen_q is None,
        k_scale=k_scale,
        v_scale=v_scale,
    )


if current_platform().is_nvidia:
    register_kernel(
        "attention",
        "qsa_sparse_attention",
        name="flashinfer_sparse_qsa_sparse_attention",
        solution="flashinfer_sparse",
        capability=CapabilityRequirement(
            min_arch_version=_SM90,
            max_arch_version=_SM90,
            vendors=frozenset({"nvidia"}),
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
            | {
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    k_cache=tensor_format(
                        "nvfp4", torch.uint8, scale=NVFP4_BLOCK_SCALE
                    ),
                    v_cache=tensor_format(
                        "nvfp4", torch.uint8, scale=NVFP4_BLOCK_SCALE
                    ),
                )
            }
        ),
        features=frozenset({"qsa_sparse_metadata"}),
        traits={
            "has_sparse_metadata": frozenset({True}),
            "supported_flashinfer_sparse_layout": frozenset({True}),
            "head_dim": frozenset({_HEAD_DIM}),
            "value_head_dim": frozenset({_HEAD_DIM}),
            "equal_head_dims": frozenset({True}),
            "q_heads_per_kv": frozenset(range(1, _MAX_Q_HEADS_PER_KV + 1)),
        },
        priority=Priority.SPECIALIZED,
    )(flashinfer_sparse_qsa_sparse_attention)


__all__ = [
    "can_use_flashinfer_sparse_layout",
    "flashinfer_sparse_qsa_sparse_attention",
    "supports_flashinfer_sparse_cache",
]
