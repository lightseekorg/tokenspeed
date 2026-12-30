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

"""CuTe DSL registration for QSA selection and sparse attention."""

from __future__ import annotations

from functools import lru_cache
from itertools import pairwise

import torch
from tokenspeed_kernel.ops.attention.qsa.metadata import QSASparseMetadata
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import (
    NVFP4_BLOCK_SCALE,
    dense_tensor_format,
    format_signature,
    tensor_format,
)

_PLATFORM = current_platform()
_IS_NVIDIA_BLACKWELL = _PLATFORM.is_nvidia and _PLATFORM.is_blackwell

if _IS_NVIDIA_BLACKWELL:
    from tokenspeed_kernel.thirdparty.cute_dsl.qsa_sparse import (
        kernel as _cute_dsl_qsa_sparse_attention,
    )
    from tokenspeed_kernel.thirdparty.cute_dsl.qsa_sparse import (
        warmup as _warmup_sparse,
    )
    from tokenspeed_kernel.thirdparty.cute_dsl.qsa_stream_topk import (
        kernel as _cute_dsl_qsa_stream_block_topk,
    )
    from tokenspeed_kernel.thirdparty.cute_dsl.qsa_stream_topk import (
        warmup as _warmup_stream,
    )

_HEAD_DIM = 256
_SELECTED_WIDTH = 2051
_DECODE_Q_HEADS = frozenset({6, 12, 24})
_DECODE_KV_HEADS = frozenset({1, 2, 4})
_DECODE_HEADS_PER_KV = frozenset({3, 6, 12, 24})
if _PLATFORM.arch_version == ArchVersion(10, 7):
    # The extra head counts are for one full eight-column tile per KV head.
    _DECODE_Q_HEADS |= {8, 16}
    _DECODE_HEADS_PER_KV |= {8}


def can_use_cute_dsl_tma_gather_qsa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    metadata: QSASparseMetadata,
) -> bool:
    """Check the TMA operand layout without reading device metadata values.

    Args:
        q: Rank-three queries accepted by the QSA facade.
        k: Rank-three key cache.
        v: Rank-three value cache.
        metadata: Logical metadata whose row geometry has been validated.

    Returns:
        Whether these tensors satisfy the SM107 TMA layout contract. Dtypes,
        head/block geometry, prefill versus decode and descales are separate
        registry constraints.
    """
    if not _PLATFORM.is_nvidia or _PLATFORM.arch_version != ArchVersion(10, 7):
        return False
    from tokenspeed_kernel.thirdparty.cute_dsl.qsa_tma_gather import (
        tma_gather_layout_error,
    )

    return (
        tma_gather_layout_error(
            q,
            k,
            v,
            metadata.selected_blocks,
            metadata.seq_lens,
            metadata.block_table,
            metadata.page_size,
        )
        is None
    )


@lru_cache(maxsize=None)
def _tma_gather_plan(device: torch.device, page_size: int, enable_pdl: bool):
    from tokenspeed_kernel.thirdparty.cute_dsl.qsa_tma_gather import (
        TmaGatherSparseAttention,
    )

    # These plans hold only compiled code and static geometry, no request buffers.
    return TmaGatherSparseAttention(
        page_size=page_size,
        split_kv=1,
        query_group_size=1,
        enable_pdl=enable_pdl,
        device=device,
    )


def cute_dsl_tma_gather_qsa_prefill(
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
    sparse_metadata: QSASparseMetadata | None,
) -> torch.Tensor:
    """Run SM107 TMA gather attention over request-local prefill spans.

    Args:
        q: BF16 queries [tokens, query_heads, 256], twelve heads per KV head.
        k_cache: Contiguous BF16 keys [slots, kv_heads, 256].
        v_cache: Contiguous BF16 values with the same shape as the keys.
        selected_slots: Equivalent physical candidates for fallback kernels.
        scale: QK softmax scale.
        max_seqlen_q: Must be None; uniform decode retains its existing kernel.
        metadata_capacity_rows: Fallback reservation, unused without scratch.
        k_scale: Must be None for this unscaled BF16 implementation.
        v_scale: Must be None for this unscaled BF16 implementation.
        sparse_metadata: Logical four-token blocks, page table and consecutive
            positions and live KV lengths for each request's prefill span.
            Empty spans are legal.

    Returns:
        BF16 output with q's shape. A warm call prepares static code before
        CUDA graph capture; captured calls read live metadata on every replay.
    """
    if max_seqlen_q is not None or sparse_metadata is None:
        raise ValueError("TMA gather QSA requires prefill with logical metadata")
    if k_scale is not None or v_scale is not None:
        raise ValueError("TMA gather QSA does not support K/V descales")
    del selected_slots, metadata_capacity_rows
    metadata = sparse_metadata
    plan = _tma_gather_plan(q.device, metadata.page_size, pdl_enabled())
    output = torch.empty_like(q)
    # Each launch has uniform S. Ragged batches retain their CPU request spans;
    # lengths and selected lists stay on device, including in graphs.
    for request, (start, end) in enumerate(
        zip(metadata.query_start_loc, metadata.query_start_loc[1:])
    ):
        if start == end:
            continue
        plan.execute(
            q[start:end].unsqueeze(0),
            k_cache,
            v_cache,
            metadata.selected_blocks[start:end].unsqueeze(0),
            metadata.seq_lens[request : request + 1],
            metadata.block_table[request : request + 1],
            scale=scale,
            output=output[start:end].unsqueeze(0),
            workspace=None,
        )
    return output


if _PLATFORM.is_nvidia and _PLATFORM.arch_version == ArchVersion(10, 7):
    register_kernel(
        "attention",
        "qsa_sparse_attention",
        name="cute_dsl_tma_gather_qsa_prefill",
        solution="cute_dsl",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 7),
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    k_cache=dense_tensor_format(torch.bfloat16),
                    v_cache=dense_tensor_format(torch.bfloat16),
                ),
            }
        ),
        traits={
            "is_decode": frozenset({False}),
            "head_dim": frozenset({_HEAD_DIM}),
            "value_head_dim": frozenset({_HEAD_DIM}),
            "equal_head_dims": frozenset({True}),
            "q_heads_per_kv": frozenset({12}),
            "block_size": frozenset({4}),
            "block_topk": frozenset({512}),
            "supported_tma_gather_layout": frozenset({True}),
            "unscaled_kv": frozenset({True}),
        },
        # Solution overrides skip traits: keep the existing decode kernel first.
        priority=Priority.SPECIALIZED + 1,
        features=frozenset({"qsa_sparse_metadata"}),
    )(cute_dsl_tma_gather_qsa_prefill)


def can_use_cute_dsl_fp8_prefill_layout(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    metadata: QSASparseMetadata | None,
) -> bool:
    """Check the layout of rank-three Q/K/V and rank-two selected slots.

    Args:
        q: Queries whose rank and row geometry the facade validated.
        k_cache: Physical key pool.
        v_cache: Physical value pool.
        selected_slots: Physical slot rows, with contiguous int32 columns.
        metadata: Existing logical metadata, or None when unavailable.

    Returns:
        Whether dense alignment, metadata dtypes and TMA row bounds are valid,
        without reading GPU values. Dtype/head geometry are separate traits.
    """
    if metadata is None or metadata.query_positions.dtype != torch.int64:
        return False
    operands = (q, k_cache, v_cache)
    return (
        all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in operands)
        and all(
            t.device == q.device
            for t in (*operands, selected_slots, metadata.query_positions)
        )
        and selected_slots.dtype == torch.int32
        and selected_slots.stride(1) == 1
        and k_cache.shape[0] < (1 << 31)
        and q.shape[0] < (1 << 31)
    )


def cute_dsl_fp8_qsa_sparse_prefill(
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
    sparse_metadata: QSASparseMetadata | None,
) -> torch.Tensor:
    """Attend to FP8 physical slots using temporary FP8 Q/P operands on SM107.

    Args:
        q: Dense, 16-byte-aligned BF16 [rows, 12 * kv_heads, 256] queries.
        k_cache: Dense aligned E4M3FN [slots, kv_heads, 256] keys; 1 or 2 heads.
        v_cache: Values with the same shape and dtype as keys.
        selected_slots: Int32 [rows, 2051] slots, with contiguous columns.
            Nonpositive slots contribute no mass; row strides may vary.
        scale: Attention scale applied to FP32 query-key scores.
        max_seqlen_q: None for prefill, including one-row or ragged prefill.
        metadata_capacity_rows: Fallback plan capacity, unused without scratch.
        k_scale: Scalar key descale, or None for one; tensors are unsupported.
        v_scale: Scalar value descale, or None for one; tensors are unsupported.
        sparse_metadata: Existing four-token/512-block metadata with live int64
            query positions. Its complete prefix and fixed tail bound each row.

    Returns:
        Dense BF16 output shaped like q; empty rows are zero. Q and cache are
        unmodified. Q quantizes per head with maxabs/448; online probabilities
        quantize per 128-token tile with scale 1/448. These extra roundings can
        change model outputs. Accumulators and normalization remain FP32.
    """
    if max_seqlen_q is not None or sparse_metadata is None:
        raise ValueError("CuTe FP8 QSA prefill requires prefill with logical metadata")
    sparse_metadata.validate(q.shape[0], selected_slots.shape[1], query_width=None)
    if (
        q.dtype != torch.bfloat16
        or k_cache.dtype != torch.float8_e4m3fn
        or v_cache.dtype != k_cache.dtype
        or k_cache.shape != v_cache.shape
        or q.shape[1:] != (12 * k_cache.shape[1], 256)
        or k_cache.shape[1] not in (1, 2)
        or k_cache.shape[2] != 256
        or selected_slots.shape != (q.shape[0], 2051)
        or sparse_metadata.block_size != 4
    ):
        raise ValueError("Unsupported CuTe FP8 QSA prefill geometry or dtype")
    if not can_use_cute_dsl_fp8_prefill_layout(
        q, k_cache, v_cache, selected_slots, sparse_metadata
    ):
        raise ValueError(
            "CuTe FP8 QSA prefill requires aligned dense Q/K/V, int32 slots and int64 positions"
        )
    if isinstance(k_scale, torch.Tensor) or isinstance(v_scale, torch.Tensor):
        raise TypeError("CuTe FP8 QSA prefill requires scalar K/V descales")
    from tokenspeed_kernel.ops.attention.qsa._cute_dsl.fp8_prefill import (
        launch_fp8_sparse_prefill,
    )

    del metadata_capacity_rows  # No fallback plan or global scratch allocation.
    output = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    return launch_fp8_sparse_prefill(
        q,
        k_cache,
        v_cache,
        selected_slots,
        sparse_metadata.query_positions,
        output,
        scale=scale,
        k_scale=1.0 if k_scale is None else float(k_scale),
        v_scale=1.0 if v_scale is None else float(v_scale),
        enable_pdl=pdl_enabled(),
    )


if _PLATFORM.is_nvidia and _PLATFORM.arch_version == ArchVersion(10, 7):
    register_kernel(
        "attention",
        "qsa_sparse_attention",
        name="cute_dsl_fp8_qsa_sparse_prefill",
        solution="cute_dsl",
        capability=CapabilityRequirement(
            vendors=frozenset({"nvidia"}),
            min_arch_version=ArchVersion(10, 7),
            max_arch_version=ArchVersion(10, 7),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    k_cache=dense_tensor_format(torch.float8_e4m3fn),
                    v_cache=dense_tensor_format(torch.float8_e4m3fn),
                )
            }
        ),
        traits={
            "is_decode": frozenset({False}),
            "has_sparse_metadata": frozenset({True}),
            "head_dim": frozenset({256}),
            "value_head_dim": frozenset({256}),
            "equal_head_dims": frozenset({True}),
            "q_heads_per_kv": frozenset({12}),
            "num_kv_heads": frozenset({1, 2}),
            "selected_width": frozenset({2051}),
            "block_size": frozenset({4}),
            "block_topk": frozenset({512}),
            "scalar_scales": frozenset({True}),
            "supported_fp8_prefill_layout": frozenset({True}),
        },
        # Keep the established decode entry first for a forced solution override.
        priority=Priority.SPECIALIZED + 1,
        features=frozenset({"qsa_sparse_metadata"}),
    )(cute_dsl_fp8_qsa_sparse_prefill)


def can_use_cute_dsl_qwen4_exp_qsa_block_topk_geometry(
    *,
    num_q_heads: int,
    head_dim: int,
    key_slots: int,
    num_blocks: int,
    page_size: int,
    block_topk: int,
    rows: int,
    queries_per_request: int | None,
    max_partial_bytes: int,
) -> bool:
    """Check geometry before graph planning, independently of the scratch budget.

    Both key formats support grouped streaming with zero scratch. The caller's
    budget affects algorithm selection once the actual keys are known.
    """
    if not _IS_NVIDIA_BLACKWELL:
        return False
    if (
        rows < 1
        or (num_q_heads, head_dim) != (4, 128)
        or key_slots < 64
        or key_slots % 64
        or key_slots >= 2**31
        or page_size != 64
        or block_topk != 512
        or num_blocks % page_size
        or not 0 < num_blocks // page_size <= 2048
    ):
        return False
    return queries_per_request is None or (
        queries_per_request > 0 and rows % queries_per_request == 0
    )


def _supported_stream_topk_tensors(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    *,
    page_size: int,
    block_topk: int,
) -> bool:
    """Validate tensor geometry independently of the scratch-dependent tactic."""
    if query.ndim != 3 or key_cache.ndim != 3 or page_table.ndim != 2:
        return False
    if not _IS_NVIDIA_BLACKWELL:
        return False
    rows = query.shape[0]
    if rows == 0:
        return False
    # Slot ids must fit int32 for the kernels and the int32 page table.
    if (
        query.shape[1:] != (4, 128)
        or key_cache.shape[0] < 64
        or key_cache.shape[0] % 64
        or key_cache.shape[0] >= 2**31
        or key_cache.shape[1:] != (1, 128)
    ):
        return False
    if page_size != 64 or block_topk != 512 or not 0 < page_table.shape[1] <= 2048:
        return False
    if query.dtype is not torch.bfloat16 or key_cache.dtype not in (
        torch.bfloat16,
        torch.float8_e4m3fn,
    ):
        return False
    if page_table.dtype is not torch.int32:
        return False
    if request_indices.dtype not in (torch.int32, torch.int64):
        return False
    if complete_blocks.dtype is not torch.int32:
        return False
    if request_indices.shape != (rows,) or complete_blocks.shape != (rows,):
        return False
    tensors = (query, key_cache, page_table, request_indices, complete_blocks)
    if not query.is_cuda or any(tensor.device != query.device for tensor in tensors):
        return False
    if query.stride(2) != 1 or query.stride(0) % 8 or query.stride(1) % 8:
        return False
    if query.data_ptr() % 16 or not key_cache.is_contiguous():
        return False
    if key_cache.data_ptr() % 16:
        return False
    if page_table.stride(1) != 1 or page_table.stride(0) < page_table.shape[1]:
        return False
    if page_table.data_ptr() % 16:
        return False
    return all(
        tensor.is_contiguous() and tensor.data_ptr() % 16 == 0
        for tensor in (request_indices, complete_blocks)
    )


def _warmup_qsa_stream_topk(
    query,
    keys,
    page_table,
    requests,
    complete,
    *,
    page_size,
    block_topk,
    max_partial_bytes,
    enable_pdl,
):
    """Compile every stream top-k tactic these tensors and the scratch budget allow."""
    # A single-row tactic needs scratch even when grouped prefill needs none.
    # Warmup checks the shared tensor contract, then enumerates valid tactics
    # with the caller's actual budget.
    if not _supported_stream_topk_tensors(
        query,
        keys,
        page_table,
        requests,
        complete,
        page_size=page_size,
        block_topk=block_topk,
    ):
        return
    # A shortened prefill view retains the allocation's full row stride.
    _warmup_stream(
        query,
        keys,
        requests,
        max_capacity=max(page_table.shape[1], page_table.stride(0)) * page_size,
        max_partial_bytes=max_partial_bytes,
        enable_pdl=enable_pdl,
    )


def _warmup_qsa_sparse_attention(q, k, v, selected, *, max_rows):
    """Warm the CuTe sparse-attention configurations these tensors legally select."""
    if (
        not _IS_NVIDIA_BLACKWELL
        or q.ndim != 3
        or k.ndim != 3
        or v.ndim != 3
        or selected.ndim != 2
        or not q.is_cuda
        or any(tensor.device != q.device for tensor in (k, v, selected))
        or q.shape[1] not in _DECODE_Q_HEADS
        or k.shape[1] not in _DECODE_KV_HEADS
        or k.shape[0] < 2
        or q.shape[1] % k.shape[1]
        or q.shape[1] // k.shape[1] not in _DECODE_HEADS_PER_KV
        or q.shape[2] != _HEAD_DIM
        or k.shape[2] != _HEAD_DIM
        or v.shape != k.shape
        or selected.shape != (q.shape[0], _SELECTED_WIDTH)
        or q.dtype is not torch.bfloat16
        or k.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        or v.dtype is not k.dtype
        or selected.dtype is not torch.int32
    ):
        return
    _warmup_sparse(q, k, v, max_rows=max_rows, enable_pdl=pdl_enabled())


def can_use_cute_dsl_qwen4_exp_qsa_block_topk(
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
) -> bool:
    """Return whether a tuned Blackwell MMA specialization should be used.

    The selector excludes other layouts before ranking registered kernels.

    Args:
        query: Candidate BF16 query tensor shaped ``[rows, 4, 128]``.
        key_cache: Candidate contiguous BF16 or E4M3 key cache shaped
            ``[slots, 1, 128]``.
        page_table: Candidate int32 page table with contiguous columns.
        request_indices: Candidate contiguous request id per query row.
        complete_blocks: Candidate contiguous valid-block count per query row.
        page_size: Number of compressed blocks per cache page.
        block_topk: Number of logical blocks to select per row.
        queries_per_request: Uniform consecutive query-run width, or ``None``
            for a ragged layout.
        max_partial_bytes: Caller budget for global selection scratch,
            excluding the output. Grouped streaming needs no global scratch.

    Returns:
        Whether the tensors satisfy a tuned MMA specialization's contract.
    """

    if not _supported_stream_topk_tensors(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        page_size=page_size,
        block_topk=block_topk,
    ):
        return False
    return can_use_cute_dsl_qwen4_exp_qsa_block_topk_geometry(
        num_q_heads=query.shape[1],
        head_dim=query.shape[2],
        key_slots=key_cache.shape[0],
        num_blocks=page_table.shape[1] * page_size,
        page_size=page_size,
        block_topk=block_topk,
        rows=query.shape[0],
        queries_per_request=queries_per_request,
        max_partial_bytes=max_partial_bytes,
    )


def cute_dsl_qwen4_exp_qsa_block_topk(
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
    """Run the registered Blackwell QSA streaming specialization.

    Args:
        query: Aligned BF16 queries shaped ``[rows, 4, 128]``.
        key_cache: Contiguous BF16 or E4M3 keys shaped ``[slots, 1, 128]``.
        page_table: Aligned int32 physical pages shaped ``[requests, max_pages]``
            with contiguous columns and a runtime row stride.
        request_indices: Int32 or int64 request id per query row.
        complete_blocks: Contiguous int32 valid-block count per query row.
        page_size: Number of compressed blocks per page; must be 64.
        block_topk: Number of selected blocks; must be 512.
        queries_per_request: Uniform consecutive query-run width, or ``None``
            for ragged rows. Groups mask tails and never cross requests.
        max_partial_bytes: Budget for global scratch, excluding the output.
        enable_pdl: Whether to use programmatic dependent launch ordering.

    Returns:
        Int32 logical block ids shaped ``[rows, block_topk]``, padded with ``-1``.
    """

    if not _IS_NVIDIA_BLACKWELL:
        raise RuntimeError("CuTe DSL QSA stream top-k requires NVIDIA Blackwell")
    return _cute_dsl_qsa_stream_block_topk(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        page_size=page_size,
        block_topk=block_topk,
        queries_per_request=queries_per_request,
        max_partial_bytes=max_partial_bytes,
        enable_pdl=enable_pdl,
    )


if _IS_NVIDIA_BLACKWELL:
    register_kernel(
        "attention",
        "qsa_block_topk_stream",
        name="cute_dsl_qwen4_exp_qsa_block_topk",
        solution="cute_dsl",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 0),
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    query=dense_tensor_format(torch.bfloat16),
                    key_cache=dense_tensor_format(dtype),
                )
                for dtype in (torch.bfloat16, torch.float8_e4m3fn)
            }
        ),
        traits={
            "num_q_heads": frozenset({4}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "block_topk": frozenset({512}),
            "supported_layout": frozenset({True}),
        },
        priority=Priority.SPECIALIZED,
        features=frozenset({"stream"}),
    )(cute_dsl_qwen4_exp_qsa_block_topk)


def cute_dsl_blackwell_qsa_sparse_attention(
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
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run Blackwell QSA with exact query-prefix and KV operand reuse.

    Args:
        q: BF16 query tensor shaped [tokens, query_heads, 256], with 6,
            12 or 24 query heads, divisible by the KV-head count. SM107
            also supports 8 Q / 1 KV and 16 Q / 2 KV heads.
        k_cache: BF16 or FP8 E4M3 key cache shaped [slots, kv_heads, 256],
            with 1, 2 or 4 KV heads.
        v_cache: Value cache with the same shape and dtype as k_cache.
        selected_slots: Int32 physical slots shaped [tokens, 2051];
            non-positive entries are masked.
        scale: Softmax scale applied to query-key scores.
        max_seqlen_q: Uniform query-token count per request, including
            speculative decode. Query groups never cross request boundaries.
        metadata_capacity_rows: Capacity for stateful fallback plans, unused
            by this implementation's call-owned prefix flags.
        k_scale: Scalar key-cache descale, folded into scale.
        v_scale: Scalar value-cache descale, applied to the output.
        out: Optional contiguous output shaped and typed like q; None
            allocates one.

    Returns:
        BF16 attention output with q's shape (``out`` when given).

    Twelve query heads share one sixteen-head tile for BF16 and FP8 caches.
    Larger BF16 batches group consecutive queries only when their complete
    ordered 2048-entry prefixes match; each query keeps separate softmax state
    and three private tail slots. A distinct prefix retains one query per CTA.
    The measured head geometry selects query-group size, operand stages and
    warp/register allocation.

    Two-query groups and six-head geometries detect equality inside attention.
    Larger twelve-head groups refresh prefix flags in one preparation kernel
    before attention. Both launches are included in full-call benchmarks. KV
    data is gathered directly from the cache with 64-bit offsets; preparation
    neither copies KV nor caches decisions across calls or graph replays.
    FP8 retains its synchronous gather/conversion; on large grids its rows per
    CTA and KV splits follow the wave count of the launch grid. BF16 gathers
    zero-fill padded entries instead of reading slot 1.
    """

    del metadata_capacity_rows  # This backend does not use fallback plan storage.
    return _cute_dsl_qsa_sparse_attention(
        q,
        k_cache,
        v_cache,
        selected_slots,
        scale=scale,
        max_seqlen_q=max_seqlen_q,
        k_scale=k_scale,
        v_scale=v_scale,
        enable_pdl=pdl_enabled(),
        out=out,
        prefill=False,
    )


def can_use_cute_dsl_qsa_byte_union_geometry(
    *, head_dim: int, page_size: int, block_size: int, block_topk: int
) -> bool:
    """Return whether the union builder supports this static query layout.

    head_dim counts elements, page_size and block_size count tokens and
    block_topk counts selected blocks per query.
    """
    return (
        head_dim == _HEAD_DIM
        and block_size == 4
        and page_size > 0
        and page_size % block_size == 0
        and 0 <= block_topk <= 512
    )


def can_use_cute_dsl_qsa_byte_union(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    metadata: QSASparseMetadata,
    pages: int,
) -> bool:
    """Check SM107 byte-union prefill eligibility without reading device values.

    Args:
        q: BF16 queries shaped [rows, Hq, 256] with 16 or 24 query heads.
        k: Physical E4M3FN keys shaped [slots, 2, 256] with unit descale.
        v: Values with the same shape and dtype as k.
        metadata: Logical block selections, page table and device query offsets.
        pages: Length of the longest visible KV sequence in the batch,
            including its cached prefix, rounded up to whole logical pages.

    Returns:
        True for contiguous, 16-byte-aligned Q/K/V on SM107 when device query
        offsets are present, the page size is divisible by four, and the
        selection has at most 512 four-token block columns. The page-rounded
        token count must fit in int32 and the builder must fit in the device's
        per-block opt-in shared memory.

    Raises:
        ValueError: The layout is eligible but the page table has fewer than
            ``pages`` columns.
    """
    return (
        q.shape[1:] in ((16, _HEAD_DIM), (24, _HEAD_DIM))
        and k.dtype == torch.float8_e4m3fn
        and k.shape[1:] == (2, _HEAD_DIM)
        and metadata.cu_query_lens is not None
        and _can_use_byte_union(q, k, v, metadata, pages)
    )


def _can_use_byte_union(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    metadata: QSASparseMetadata,
    pages: int,
) -> bool:
    """Check the shared Q packer, page geometry and per-CTA bitmap budget."""
    if (
        not _PLATFORM.is_nvidia
        or not q.is_cuda
        or torch.cuda.get_device_capability(q.device) != (10, 7)
        or q.dtype != torch.bfloat16
        or v.shape != k.shape
        or v.dtype != k.dtype
        or not can_use_cute_dsl_qsa_byte_union_geometry(
            head_dim=q.shape[2],
            page_size=metadata.page_size,
            block_size=metadata.block_size,
            block_topk=metadata.selected_blocks.shape[1],
        )
    ):
        return False
    if any(
        t.device != q.device or not t.is_contiguous() or t.data_ptr() % 16
        for t in (q, k, v)
    ):
        return False

    from tokenspeed_kernel.thirdparty.cute_dsl._qsa_sparse.union_builder import (
        byte_union_shared_bytes,
    )

    if pages > metadata.block_table.shape[1]:
        raise ValueError("QSA page table does not cover the visible context")
    context_tokens = pages * metadata.page_size
    return (
        context_tokens < 2**31
        and byte_union_shared_bytes(context_tokens, metadata.selected_blocks.shape[1])
        <= torch.cuda.get_device_properties(q.device).shared_memory_per_block_optin
    )


def can_use_cute_dsl_nvfp4_prefill_layout(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    selected_slots: torch.Tensor,
    metadata: QSASparseMetadata | None,
) -> bool:
    """Check inline NVFP4 prefill eligibility without reading device values.

    Args:
        q: BF16 queries with 16 heads of dimension 256.
        k: Two physical KV heads with 128 packed bytes and 16 scale bytes each.
        v: Value cache with the same layout as k.
        selected_slots: Physical slot IDs equivalent to the logical selection.
        metadata: Logical blocks, positions, page table and request offsets.

    Returns:
        Whether the inputs support the target-only reader, regardless of row count.
    """
    if (
        metadata is None
        or metadata.num_target_extends != len(metadata.query_start_loc) - 1
    ):
        return False
    if metadata.cu_query_lens is None:
        return False

    # The builder reads logical indices, not the equivalent physical slot list.
    indices = (metadata.selected_blocks, metadata.block_table, metadata.cu_query_lens)
    positions = metadata.query_positions
    return (
        q.shape[1:] == (16, _HEAD_DIM)
        and k.dtype == torch.uint8
        and k.shape[1:] == (2, _HEAD_DIM // 2 + _HEAD_DIM // 16)
        and selected_slots.dtype in (torch.int32, torch.int64)
        and positions.dtype in (torch.int32, torch.int64)
        and positions.device == q.device
        and all(t.dtype == torch.int32 and t.device == q.device for t in indices)
        and _can_use_byte_union(q, k, v, metadata, metadata.block_table.shape[1])
    )


def cute_dsl_nvfp4_qsa_sparse_prefill(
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
    sparse_metadata: QSASparseMetadata | None,
) -> torch.Tensor:
    """Attend to inline NVFP4 rows using the logical equivalent of selected_slots.

    Args:
        q: BF16 queries shaped [rows, 16, 256].
        k_cache: Inline NVFP4 keys shaped [slots, 2, 144].
        v_cache: Values with the same layout as keys.
        selected_slots: Int32 or int64 physical slots matching sparse_metadata.
        scale: Attention score multiplier.
        max_seqlen_q: None for ragged prefill.
        metadata_capacity_rows: Reserved for stateful plans. This kernel sizes
            its temporary storage by live rows.
        k_scale: None because the scales follow the packed keys.
        v_scale: None because the scales follow the packed values.
        sparse_metadata: Target prefill selections and request boundaries.

    Returns:
        BF16 attention output with the same shape as q.
    """
    if (
        max_seqlen_q is not None
        or k_scale is not None
        or v_scale is not None
        or sparse_metadata is None
        or sparse_metadata.cu_query_lens is None
        or not can_use_cute_dsl_nvfp4_prefill_layout(
            q, k_cache, v_cache, selected_slots, sparse_metadata
        )
    ):
        raise ValueError(
            "CuTe NVFP4 QSA needs inline scales and target prefill metadata"
        )
    from tokenspeed_kernel.thirdparty.cute_dsl._qsa_sparse.union_builder import (
        build_qsa_byte_union_and_pack_q,
    )
    from tokenspeed_kernel.thirdparty.cute_dsl.qsa_sparse import (
        _byte_union_direct_output_kernel,
    )

    offsets = sparse_metadata.query_start_loc
    with torch.cuda.device(q.device):
        slots, words, meta, packed_q = build_qsa_byte_union_and_pack_q(
            sparse_metadata.selected_blocks,
            sparse_metadata.query_positions,
            sparse_metadata.block_table,
            sparse_metadata.cu_query_lens,
            q,
            extend_lens=tuple(end - start for start, end in pairwise(offsets)),
            page_size=sparse_metadata.page_size,
        )
    return _byte_union_direct_output_kernel(
        packed_q,
        k_cache,
        v_cache,
        slots,
        words,
        meta,
        scale,
        torch.empty_like(q),
        enable_pdl=pdl_enabled(),
        inline_nvfp4=True,
    )


if _PLATFORM.is_nvidia and _PLATFORM.arch_version == ArchVersion(10, 7):
    register_kernel(
        "attention",
        "qsa_sparse_attention",
        name="cute_dsl_nvfp4_qsa_sparse_prefill",
        solution="cute_dsl",
        capability=CapabilityRequirement(
            vendors=frozenset({"nvidia"}),
            min_arch_version=ArchVersion(10, 7),
            max_arch_version=ArchVersion(10, 7),
        ),
        signatures=frozenset(
            {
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
        traits={
            # Ragged batch_size counts query rows. At a 32K prefix split KV
            # still wins at 96 rows, while the six-query union wins at 128.
            "batch_size_min": frozenset({128}),
            "is_decode": frozenset({False}),
            "supported_nvfp4_prefill_layout": frozenset({True}),
        },
        priority=Priority.SPECIALIZED + 1,
        features=frozenset({"qsa_sparse_metadata"}),
    )(cute_dsl_nvfp4_qsa_sparse_prefill)


def cute_dsl_qsa_byte_union_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    selected_blocks: torch.Tensor,
    positions: torch.Tensor,
    page_table: torch.Tensor,
    cu_q: torch.Tensor,
    *,
    extend_lens: tuple[int, ...],
    page_size: int,
    scale: float,
    enable_pdl: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute FP8 sparse prefill over request-local six-query unions on SM107.

    Args:
        q: Contiguous BF16 queries [rows,Hq,256] with 16 or 24 query heads.
        k: Contiguous physical E4M3FN keys [slots,2,256] with unit descale.
        v: Values with the same geometry, device and dtype as k.
        selected_blocks: Int32 [rows,topk] logical four-token blocks per query.
            Negative IDs are padding. Up to 512 blocks are supported.
        positions: Int32 or int64 absolute inclusive query positions [rows].
        page_table: Int32 [requests,pages] mapping to physical pages in k/v.
            Nonpositive IDs denote holes. Positive pages are distinct per request.
        cu_q: Int32 cumulative query row offsets, beginning with zero.
        extend_lens: Host query counts matching the differences of cu_q.
        page_size: Number of physical tokens per page, a multiple of four.
        scale: Finite positive softmax scale.
        enable_pdl: Enable programmatic dependent launch for attention.
        out: Optional 16-byte-aligned contiguous BF16 destination matching q.
            May reuse q after packing. It must be disjoint from k and v.

    Returns:
        BF16 [rows,Hq,256] attention in original query order. The builder
        includes each query's private causal tail in its selection.
    """
    if (
        not _PLATFORM.is_nvidia
        or not q.is_cuda
        or torch.cuda.get_device_capability(q.device) != (10, 7)
    ):
        raise ValueError("byte-union QSA requires q on NVIDIA SM107")
    if k.device != q.device or v.device != q.device:
        raise ValueError("K and V must be on the same CUDA device as q")
    from tokenspeed_kernel.thirdparty.cute_dsl._qsa_sparse.union_builder import (
        build_qsa_byte_union_and_pack_q,
    )
    from tokenspeed_kernel.thirdparty.cute_dsl.qsa_sparse import (
        _tensor_byte_ranges_overlap,
        byte_union_fp8_direct_output_kernel,
    )

    if out is not None:
        if (
            out.shape != q.shape
            or out.dtype != q.dtype
            or out.device != q.device
            or not out.is_contiguous()
            or out.data_ptr() % 16 != 0
        ):
            raise ValueError("out must be 16-byte aligned, contiguous and match q")
        if _tensor_byte_ranges_overlap(out, k) or _tensor_byte_ranges_overlap(out, v):
            raise ValueError("out must be disjoint from K and V")
    with torch.cuda.device(q.device):
        slots, byte_words, meta, packed_q = build_qsa_byte_union_and_pack_q(
            selected_blocks,
            positions,
            page_table,
            cu_q,
            q,
            extend_lens=extend_lens,
            page_size=page_size,
        )
    if out is None:
        out = torch.empty_like(q)
    return byte_union_fp8_direct_output_kernel(
        packed_q,
        k,
        v,
        slots,
        byte_words,
        meta,
        scale,
        out,
        enable_pdl=enable_pdl,
    )


if _PLATFORM.is_nvidia:
    from tokenspeed_kernel.ops.attention.qsa._cute_dsl.rowtile_prefill import (
        cute_dsl_qsa_rowtile_prefill,
    )

    # Keep the direct-cache kernel first for default and solution-level selection.
    for implementation, priority, features in (
        (cute_dsl_qsa_byte_union_prefill, Priority.SPECIALIZED, frozenset()),
        (
            cute_dsl_qsa_rowtile_prefill,
            Priority.PERFORMANT,
            frozenset({"qsa_host_kv_lengths"}),
        ),
    ):
        register_kernel(
            "attention",
            "qsa_block_prefill",
            name=implementation.__name__,
            solution="cute_dsl",
            capability=CapabilityRequirement(
                min_arch_version=ArchVersion(10, 7),
                max_arch_version=ArchVersion(10, 7),
                vendors=frozenset({"nvidia"}),
            ),
            signatures=frozenset(
                {
                    format_signature(
                        q=dense_tensor_format(torch.bfloat16),
                        k_cache=dense_tensor_format(torch.float8_e4m3fn),
                        v_cache=dense_tensor_format(torch.float8_e4m3fn),
                    ),
                }
            ),
            priority=priority,
            features=features,
        )(implementation)


def cute_dsl_blackwell_qsa_sparse_attention_prefill(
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
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``cute_dsl_blackwell_qsa_sparse_attention`` with the FP8 prefill tactic.

    Unregistered: the runtime's QSA prefill route over an FP8 cache calls it
    directly for one large call of single-row requests. The QSA README
    describes the tactic.

    Args:
        q: BF16 queries [rows, 24, 256].
        k_cache: FP8 E4M3 key cache [slots, 2, 256].
        v_cache: Value cache with the same shape and dtype as k_cache.
        selected_slots: Int32 physical slots shaped [rows, 2051];
            non-positive entries are masked.
        scale: Softmax scale applied to query-key scores.
        max_seqlen_q: Uniform query-token count per request.
        metadata_capacity_rows: Capacity for stateful fallback plans, unused
            by this implementation.
        k_scale: Scalar key-cache descale, folded into scale.
        v_scale: Scalar value-cache descale, applied to the output.
        out: Optional contiguous output shaped and typed like q; None
            allocates one.

    Returns:
        BF16 attention output with q's shape (``out`` when given).

    Raises:
        ValueError: The launch has no prefill tactic, which needs these head
            counts and one query row and one KV split per CTA (large calls).
    """

    del metadata_capacity_rows  # This backend does not use fallback plan storage.
    return _cute_dsl_qsa_sparse_attention(
        q,
        k_cache,
        v_cache,
        selected_slots,
        scale=scale,
        max_seqlen_q=max_seqlen_q,
        k_scale=k_scale,
        v_scale=v_scale,
        enable_pdl=pdl_enabled(),
        out=out,
        prefill=True,
    )


if _IS_NVIDIA_BLACKWELL:
    register_kernel(
        "attention",
        "qsa_sparse_attention",
        name="cute_dsl_blackwell_qsa_sparse_attention",
        solution="cute_dsl",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 0),
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    k_cache=dense_tensor_format(torch.float8_e4m3fn),
                    v_cache=dense_tensor_format(torch.float8_e4m3fn),
                ),
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    k_cache=dense_tensor_format(torch.bfloat16),
                    v_cache=dense_tensor_format(torch.bfloat16),
                ),
            }
        ),
        traits={
            "num_q_heads": _DECODE_Q_HEADS,
            "num_kv_heads": _DECODE_KV_HEADS,
            "q_heads_per_kv": _DECODE_HEADS_PER_KV,
            "head_dim": frozenset({_HEAD_DIM}),
            "value_head_dim": frozenset({_HEAD_DIM}),
            "selected_width": frozenset({_SELECTED_WIDTH}),
            "is_decode": frozenset({True}),
        },
        priority=Priority.SPECIALIZED + 2,
    )(cute_dsl_blackwell_qsa_sparse_attention)
    __all__ = [
        "can_use_cute_dsl_fp8_prefill_layout",
        "cute_dsl_fp8_qsa_sparse_prefill",
        "cute_dsl_qsa_byte_union_prefill",
        "cute_dsl_qsa_rowtile_prefill",
        "can_use_cute_dsl_tma_gather_qsa",
        "cute_dsl_tma_gather_qsa_prefill",
        "can_use_cute_dsl_qwen4_exp_qsa_block_topk",
        "cute_dsl_qwen4_exp_qsa_block_topk",
        "cute_dsl_blackwell_qsa_sparse_attention",
        "cute_dsl_blackwell_qsa_sparse_attention_prefill",
    ]
else:
    __all__ = []
