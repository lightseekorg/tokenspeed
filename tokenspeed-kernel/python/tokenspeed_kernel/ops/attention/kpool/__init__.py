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

from __future__ import annotations

import math

import torch
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.profiling import ShapeCapture, kernel_scope
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import (
    MXFP8_BLOCK_SCALE,
    dense_tensor_format,
    format_signature,
    tensor_format,
)

AttentionResult = torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]


# One UE8M0 scale per 32 consecutive head_dim elements (MXFP8).
MXFP8_ATTENTION_BLOCK_SCALE = MXFP8_BLOCK_SCALE


def _attention_format_signature(**roles: torch.Tensor):
    return format_signature(
        **{role: dense_tensor_format(tensor.dtype) for role, tensor in roles.items()}
    )


def _mxfp8_attention_format_signature(**roles: torch.Tensor):
    return format_signature(
        **{
            role: tensor_format(
                "mxfp8", tensor.dtype, scale=MXFP8_ATTENTION_BLOCK_SCALE
            )
            for role, tensor in roles.items()
        }
    )


def _blockscaled_signature_and_scales(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    q_scale: torch.Tensor | None,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
):
    """Pick dense vs MXFP8 signature and build the scale kwargs splat.

    q_scale selects the block-scaled path; k_scale/v_scale must accompany it.
    Returns (signature, scale_kwargs) for the paged-KV-cache entry points.
    """
    if q_scale is not None:
        assert (
            k_scale is not None and v_scale is not None
        ), "MXFP8 attention requires q_scale, k_scale, and v_scale together"
        signature = _mxfp8_attention_format_signature(
            q=q, k_cache=k_cache, v_cache=v_cache
        )
    else:
        signature = _attention_format_signature(q=q, k_cache=k_cache, v_cache=v_cache)
    return signature, dict(q_scale=q_scale, k_scale=k_scale, v_scale=v_scale)


LSE_LN = math.log2(math.e)


# ===-----------------------------------------------------------------------===#
# KPool Kernels
# ===-----------------------------------------------------------------------===#


def _validate_kpool_topk_inputs(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    pool_size: int,
    topk_pools: int,
    page_size: int,
) -> None:
    if q.dim() != 3 or q.dtype != torch.bfloat16:
        raise ValueError("KPool queries must be [tokens, heads, dim] in bfloat16")
    if weights.dim() != 2 or weights.shape != q.shape[:2]:
        raise ValueError("KPool weights must match the query token and head axes")
    head_dim = q.shape[2]
    if head_dim % 128 or pool_size <= 1 or topk_pools <= 0 or page_size <= 0:
        raise ValueError("invalid KPool head, pool, top-k, or page geometry")
    row_bytes = head_dim + head_dim // 128 * 4
    expected = (int(page_size), row_bytes)
    flat = pooled_k_cache.dim() == 2 and pooled_k_cache.shape[1] == math.prod(expected)
    rows = pooled_k_cache.dim() == 3 and pooled_k_cache.shape[1:] == expected
    if (
        not (flat or rows)
        or pooled_k_cache.stride(-1) != 1
        or pooled_k_cache.stride(0) % 4
    ):
        raise ValueError("invalid packed KPool cache geometry")


def kpool_prefill_write(
    slot_k: torch.Tensor,
    slot_score: torch.Tensor,
    write_slots: torch.Tensor,
    index_values: torch.Tensor,
    index_scales: torch.Tensor,
    ape: torch.Tensor,
) -> None:
    """Compress completed prefill pools directly into the index cache.

    Args:
        slot_k: Raw index keys shaped ``[rows, pool_size, head_dim]``.
        slot_score: Per-channel pool scores with the same shape as ``slot_k``.
        write_slots: Flattened physical index-cache slots.
        index_values: Paged FP8 pool values, updated in place.
        index_scales: Paged FP32 pool scales, updated in place.
        ape: Learned intra-pool bias shaped ``[pool_size, head_dim]``.
    Returns:
        None. Cache tensors are updated in place.
    """
    rows, pool_size, head_dim = slot_k.shape
    traits = {
        "head_dim": int(head_dim),
        "pool_size": int(pool_size),
        "index_k_format": "fp8_scaled",
        "rotate": True,
    }
    signature = _attention_format_signature(slot_k=slot_k)
    kernel = select_kernel(
        "attention",
        "kpool_prefill_write",
        signature,
        traits=traits,
    )
    shape_params = {
        "rows": int(rows),
        "pool_size": int(pool_size),
        "head_dim": int(head_dim),
        "index_rows_per_page": int(index_values.shape[1]),
    }
    ShapeCapture.get().record(
        "attention",
        "kpool_prefill_write",
        kernel.name,
        slot_k.dtype,
        shape_params,
    )
    with kernel_scope(
        "attention",
        "kpool_prefill_write",
        slot_k.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        kernel(
            slot_k=slot_k,
            slot_score=slot_score,
            write_slots=write_slots,
            index_values=index_values,
            index_scales=index_scales,
            ape=ape,
        )


def kpool_prefill_tail_write(
    k: torch.Tensor,
    gate: torch.Tensor,
    tail_k: torch.Tensor,
    tail_gate: torch.Tensor,
    source_starts: torch.Tensor,
    destination_slots: torch.Tensor,
    destination_positions: torch.Tensor,
    valid_counts: torch.Tensor,
    *,
    pool_size: int,
) -> None:
    """Copy incomplete prefill pools into fixed request-local tail buffers.

    Args:
        k: Full index-key tensor shaped ``[tokens, head_dim]``.
        gate: Per-channel scores with the same shape as ``k``.
        tail_k: Request-local key ring, updated in place.
        tail_gate: Request-local score ring, updated in place.
        source_starts: First source token for each fixed metadata row.
        destination_slots: Stable request-tail slot for each metadata row.
        destination_positions: First logical destination position per row.
        valid_counts: Live token count per row. Zero marks graph padding.
        pool_size: Maximum number of tokens copied by one metadata row.

    Returns:
        None. Cache tensors are updated in place.
    """
    head_dim = k.shape[1]
    traits = {
        "head_dim": int(head_dim),
        "pool_size": int(pool_size),
    }
    signature = _attention_format_signature(k=k)
    kernel = select_kernel(
        "attention",
        "kpool_prefill_tail_write",
        signature,
        traits=traits,
    )
    shape_params = {
        "tokens": int(k.shape[0]),
        "rows": int(source_starts.numel()),
        "pool_size": int(pool_size),
        "tail_size": int(tail_k.shape[1]),
        "head_dim": int(head_dim),
    }
    ShapeCapture.get().record(
        "attention",
        "kpool_prefill_tail_write",
        kernel.name,
        k.dtype,
        shape_params,
    )
    with kernel_scope(
        "attention",
        "kpool_prefill_tail_write",
        k.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        kernel(
            k=k,
            gate=gate,
            tail_k=tail_k,
            tail_gate=tail_gate,
            source_starts=source_starts,
            destination_slots=destination_slots,
            destination_positions=destination_positions,
            valid_counts=valid_counts,
            pool_size=pool_size,
        )


def kpool_decode_append(
    k: torch.Tensor,
    gate: torch.Tensor,
    tail_k: torch.Tensor,
    tail_gate: torch.Tensor,
    seq_lens: torch.Tensor,
    request_slots: torch.Tensor,
    index_block_table: torch.Tensor,
    index_values: torch.Tensor,
    index_scales: torch.Tensor,
    ape: torch.Tensor,
) -> None:
    """Append a decode/verify window to request-local tails and paged indices.

    Args:
        k: Index keys shaped ``[requests, steps, head_dim]``.
        gate: Per-channel pool scores with the same shape as ``k``.
        tail_k: Request-local raw KPool key tails, updated in place.
        tail_gate: Request-local raw KPool score tails, updated in place.
        seq_lens: Final sequence lengths after the decode window.
        request_slots: Stable request-pool row for each batch request.
        index_block_table: Logical-pool-page to physical-index-page table.
        index_values: Paged FP8 pooled values, updated in place.
        index_scales: Paged FP32 pooled-row scales, updated in place.
        ape: Learned intra-pool position bias.

    Returns:
        None. All cache outputs are written in place.
    """
    requests, steps, head_dim = k.shape
    pool_size = ape.shape[0]
    tail_size = tail_k.shape[1]
    traits = {
        "head_dim": int(head_dim),
        "pool_size": int(pool_size),
        "index_k_format": "fp8_scaled",
        "rotate": True,
    }
    signature = _attention_format_signature(k=k)
    kernel = select_kernel(
        "attention",
        "kpool_decode_append",
        signature,
        traits=traits,
    )
    shape_params = {
        "requests": int(requests),
        "steps": int(steps),
        "pool_size": int(pool_size),
        "tail_size": int(tail_size),
        "head_dim": int(head_dim),
        "index_rows_per_page": int(index_values.shape[1]),
    }
    ShapeCapture.get().record(
        "attention",
        "kpool_decode_append",
        kernel.name,
        k.dtype,
        shape_params,
    )
    with kernel_scope(
        "attention",
        "kpool_decode_append",
        k.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        return kernel(
            k=k,
            gate=gate,
            tail_k=tail_k,
            tail_gate=tail_gate,
            seq_lens=seq_lens,
            request_slots=request_slots,
            index_block_table=index_block_table,
            index_values=index_values,
            index_scales=index_scales,
            ape=ape,
        )


def kpool_decode_topk(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    index_block_table: torch.Tensor,
    kv_block_table: torch.Tensor,
    *,
    pool_size: int,
    page_size: int,
    kv_page_size: int,
    topk_pools: int,
    softmax_scale: float,
    q_len_per_req: int = 1,
    apply_relu: bool = True,
    append_tail: bool = True,
    chunk_pools: int = 8192,
    max_seq_len: int | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select pooled decode candidates and map them to a FlatKV layout.

    Args:
        q: Indexer queries shaped ``[tokens, heads, head_dim]``.
        pooled_k_cache: Paged compressed index-key cache.
        weights: Per-token indexer head weights.
        seq_lens: Raw-token history length for each request.
        index_block_table: Page table for ``pooled_k_cache``.
        kv_block_table: Page table for the raw FlatKV cache.
        pool_size: Number of raw tokens represented by a pooled row.
        page_size: Number of pooled rows per index-cache page.
        kv_page_size: Number of raw tokens per FlatKV page.
        topk_pools: Number of completed pools to select.
        softmax_scale: Scale applied to indexer scores.
        q_len_per_req: Query rows per request.
        apply_relu: Whether to apply ReLU before top-k selection.
        append_tail: Whether to append visible partial-pool tokens.
        chunk_pools: Pools scored per bounded portable reduction window.
        max_seq_len: Optional static context bound for CUDA Graph replay.
        out: Optional global-slot output buffer.
        lens_out: Optional selected-length output buffer.

    Returns:
        Expanded FlatKV indices and raw-token counts.
    """
    _validate_kpool_topk_inputs(
        q, pooled_k_cache, weights, pool_size, topk_pools, page_size
    )
    tokens, num_heads, head_dim = q.shape
    traits = {
        "q_len": int(q_len_per_req),
        "index_heads": int(num_heads),
        "head_dim": int(head_dim),
        "page_size": int(page_size),
        "pool_size": int(pool_size),
        "topk_pools": int(topk_pools),
        "index_k_format": "fp8_scaled",
        "score_activation": "relu" if apply_relu else "none",
        "topk_layout": "global_slots",
    }
    signature = _attention_format_signature(q=q)
    kernel = select_kernel(
        "attention",
        "kpool_decode_topk",
        signature,
        traits=traits,
    )
    shape_params = {
        "tokens": int(tokens),
        "num_heads": int(num_heads),
        "head_dim": int(head_dim),
        "pool_size": int(pool_size),
        "topk_pools": int(topk_pools),
        "page_size": int(page_size),
        "kv_page_size": int(kv_page_size),
        "q_len_per_req": int(q_len_per_req),
    }
    ShapeCapture.get().record(
        "attention", "kpool_decode_topk", kernel.name, q.dtype, shape_params
    )
    with kernel_scope(
        "attention",
        "kpool_decode_topk",
        q.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        return kernel(
            q=q,
            pooled_k_cache=pooled_k_cache,
            weights=weights,
            seq_lens=seq_lens,
            index_block_table=index_block_table,
            kv_block_table=kv_block_table,
            pool_size=pool_size,
            page_size=page_size,
            kv_page_size=kv_page_size,
            topk_pools=topk_pools,
            softmax_scale=softmax_scale,
            q_len_per_req=q_len_per_req,
            apply_relu=apply_relu,
            append_tail=append_tail,
            chunk_pools=chunk_pools,
            max_seq_len=max_seq_len,
            out=out,
            lens_out=lens_out,
        )


def kpool_prefill_topk(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    index_block_table: torch.Tensor,
    kv_block_table: torch.Tensor,
    *,
    pool_size: int,
    page_size: int,
    kv_page_size: int,
    topk_pools: int,
    softmax_scale: float,
    apply_relu: bool = True,
    append_tail: bool = True,
    chunk_pools: int = 8192,
    req_ids: torch.Tensor | None = None,
    causal_lens: torch.Tensor | None = None,
    pool_workspace_slots: torch.Tensor | None = None,
    row_starts: torch.Tensor | None = None,
    row_ends: torch.Tensor | None = None,
    max_num_pools: int | None = None,
    max_logits_bytes: int | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select ragged-prefill pools and expand them to FlatKV slots.

    Args:
        q: Packed indexer queries shaped ``[tokens, heads, head_dim]``.
        pooled_k_cache: Paged compressed index-key cache.
        weights: Per-token indexer head weights.
        positions: Absolute position for every packed query token.
        query_start_loc: Packed query boundaries for each request.
        index_block_table: Page table for ``pooled_k_cache``.
        kv_block_table: Page table for the raw FlatKV cache.
        pool_size: Number of raw tokens represented by a pooled row.
        page_size: Number of pooled rows per index-cache page.
        kv_page_size: Number of raw tokens per FlatKV page.
        topk_pools: Number of completed pools to select.
        softmax_scale: Scale applied to indexer scores.
        apply_relu: Whether to apply ReLU before top-k selection.
        append_tail: Whether to append visible partial-pool tokens.
        chunk_pools: Pools scored per reduction window by the portable
            path; the AMD Gluon path scores each row's prefix in one window.
        req_ids: Optional precomputed request id for every query token.
        causal_lens: Optional precomputed visible raw-token length per query.
        pool_workspace_slots: Optional physical pooled-cache slots concatenated
            in request-major logical-pool order.
        row_starts: Optional inclusive workspace start per query token.
        row_ends: Optional exclusive workspace end per query token.
        max_num_pools: Host-known maximum completed-pool count, required with
            the optional prefill plan.
        max_logits_bytes: Optional temporary-logits memory cap for performant
            implementations.
        out: Optional expanded global-slot output buffer.
        lens_out: Optional selected-length output buffer.

    Returns:
        Expanded FlatKV indices and raw-token counts.
    """
    _validate_kpool_topk_inputs(
        q, pooled_k_cache, weights, pool_size, topk_pools, page_size
    )
    tokens, num_heads, head_dim = q.shape
    plan_parts = (
        req_ids,
        causal_lens,
        pool_workspace_slots,
        row_starts,
        row_ends,
        max_num_pools,
    )
    has_prefill_plan = all(part is not None for part in plan_parts)
    if any(part is not None for part in plan_parts) and not has_prefill_plan:
        raise ValueError(
            "KPool prefill plan requires req_ids, causal_lens, "
            "pool_workspace_slots, row_starts, row_ends, and max_num_pools together"
        )
    traits = {
        "index_heads": int(num_heads),
        "head_dim": int(head_dim),
        "page_size": int(page_size),
        "pool_size": int(pool_size),
        "topk_pools": int(topk_pools),
        "has_prefill_plan": has_prefill_plan,
        "index_k_format": "fp8_scaled",
        "score_activation": "relu" if apply_relu else "none",
        "topk_layout": "global_slots",
    }
    signature = _attention_format_signature(q=q)
    kernel = select_kernel(
        "attention",
        "kpool_prefill_topk",
        signature,
        traits=traits,
    )
    if is_warming_up():
        from tokenspeed_kernel.ops.attention.kpool.triton import (
            warmup_dense_kpool_decode_fallback,
        )

        warmup_dense_kpool_decode_fallback(topk_pools, q.device)
    shape_params = {
        "tokens": int(tokens),
        "requests": int(query_start_loc.numel() - 1),
        "num_heads": int(num_heads),
        "head_dim": int(head_dim),
        "pool_size": int(pool_size),
        "topk_pools": int(topk_pools),
        "page_size": int(page_size),
        "kv_page_size": int(kv_page_size),
        "workspace_rows": (
            0 if pool_workspace_slots is None else int(pool_workspace_slots.numel())
        ),
    }
    ShapeCapture.get().record(
        "attention", "kpool_prefill_topk", kernel.name, q.dtype, shape_params
    )
    with kernel_scope(
        "attention",
        "kpool_prefill_topk",
        q.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        return kernel(
            q=q,
            pooled_k_cache=pooled_k_cache,
            weights=weights,
            positions=positions,
            query_start_loc=query_start_loc,
            index_block_table=index_block_table,
            kv_block_table=kv_block_table,
            pool_size=pool_size,
            page_size=page_size,
            kv_page_size=kv_page_size,
            topk_pools=topk_pools,
            softmax_scale=softmax_scale,
            apply_relu=apply_relu,
            append_tail=append_tail,
            chunk_pools=chunk_pools,
            req_ids=req_ids,
            causal_lens=causal_lens,
            pool_workspace_slots=pool_workspace_slots,
            row_starts=row_starts,
            row_ends=row_ends,
            max_num_pools=max_num_pools,
            max_logits_bytes=max_logits_bytes,
            out=out,
            lens_out=lens_out,
        )


def kpool_prefill_select_pools(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    index_block_table: torch.Tensor,
    *,
    req_ids: torch.Tensor,
    causal_lens: torch.Tensor,
    pool_workspace_slots: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    max_num_pools: int,
    pool_size: int,
    page_size: int,
    topk_pools: int,
    softmax_scale: float,
    apply_relu: bool,
    max_logits_bytes: int | None,
) -> torch.Tensor:
    """Select ragged-prefill pools as request-local pool ids, unexpanded.

    The planned selection of :func:`kpool_prefill_topk` before its FlatKV
    expansion: :func:`kpool_expand_pools` over the result gives the slots
    :func:`kpool_prefill_topk` returns. A leaf selects each row from that
    row's inputs and the batch-wide ``max_num_pools`` alone, so a subset of
    the rows (with the same ``max_num_pools``) selects what the whole batch
    selects for them; tensor-parallel callers split the rows on that. A
    leaf may round a row's FP32 scores with its place in a tile, so pools
    whose scores tie a row's ``topk_pools``-th within rounding may swap, as
    they may between devices or runs of the whole batch.

    Args:
        q: Packed indexer queries shaped ``[tokens, heads, head_dim]``.
        pooled_k_cache: Paged compressed index-key cache.
        weights: Per-token indexer head weights.
        index_block_table: Page table for ``pooled_k_cache``.
        req_ids: Request id of every query token.
        causal_lens: Visible raw-token length of every query token.
        pool_workspace_slots: Physical pooled-cache slots concatenated in
            request-major logical-pool order.
        row_starts: Inclusive workspace start of every query token.
        row_ends: Exclusive workspace end of every query token.
        max_num_pools: Host-known maximum completed-pool count of the batch.
        pool_size: Number of raw tokens represented by a pooled row.
        page_size: Number of pooled rows per index-cache page.
        topk_pools: Number of completed pools to select.
        softmax_scale: Scale applied to indexer scores.
        apply_relu: Whether to apply ReLU before top-k selection.
        max_logits_bytes: Optional temporary-logits memory cap.

    Returns:
        Int32 ``[tokens, topk_pools]`` request-local pool ids, ``-1`` past a
        row's selection. Rows with at most ``topk_pools`` completed pools hold
        unspecified values: their expansion takes every pool.
    """
    _validate_kpool_topk_inputs(
        q, pooled_k_cache, weights, pool_size, topk_pools, page_size
    )
    tokens, num_heads, head_dim = q.shape
    traits = {
        "index_heads": int(num_heads),
        "head_dim": int(head_dim),
        "page_size": int(page_size),
        "pool_size": int(pool_size),
        "topk_pools": int(topk_pools),
        "has_prefill_plan": True,
        "index_k_format": "fp8_scaled",
        "score_activation": "relu" if apply_relu else "none",
        "topk_layout": "pool_ids",
    }
    signature = _attention_format_signature(q=q)
    kernel = select_kernel(
        "attention",
        "kpool_prefill_select_pools",
        signature,
        traits=traits,
    )
    shape_params = {
        "tokens": int(tokens),
        "num_heads": int(num_heads),
        "head_dim": int(head_dim),
        "pool_size": int(pool_size),
        "topk_pools": int(topk_pools),
        "page_size": int(page_size),
        "workspace_rows": int(pool_workspace_slots.numel()),
    }
    ShapeCapture.get().record(
        "attention", "kpool_prefill_select_pools", kernel.name, q.dtype, shape_params
    )
    with kernel_scope(
        "attention",
        "kpool_prefill_select_pools",
        q.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        return kernel(
            q=q,
            pooled_k_cache=pooled_k_cache,
            weights=weights,
            index_block_table=index_block_table,
            req_ids=req_ids,
            causal_lens=causal_lens,
            pool_workspace_slots=pool_workspace_slots,
            row_starts=row_starts,
            row_ends=row_ends,
            max_num_pools=max_num_pools,
            pool_size=pool_size,
            page_size=page_size,
            topk_pools=topk_pools,
            softmax_scale=softmax_scale,
            apply_relu=apply_relu,
            max_logits_bytes=max_logits_bytes,
        )


def kpool_expand_pools(
    pool_indices: torch.Tensor,
    causal_lens: torch.Tensor,
    req_ids: torch.Tensor,
    kv_block_table: torch.Tensor,
    *,
    pool_size: int,
    kv_page_size: int,
    append_tail: bool,
    out: torch.Tensor | None,
    lens_out: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand selected request-local pools into global FlatKV slots.

    A row with at most ``pool_indices.shape[1]`` completed pools takes every
    pool in order and ignores its ids; otherwise each id expands to its
    ``pool_size`` raw slots in column order. With ``append_tail`` the
    visible incomplete pool's slots follow.

    Args:
        pool_indices: Int32 ``[tokens, topk_pools]`` selected pool ids, as
            :func:`kpool_prefill_select_pools` returns them.
        causal_lens: Visible raw-token length of every query token.
        req_ids: Request id of every query token.
        kv_block_table: Page table for the raw FlatKV cache.
        pool_size: Number of raw tokens represented by a pooled row.
        kv_page_size: Number of raw tokens per FlatKV page.
        append_tail: Whether to append visible partial-pool tokens.
        out: Optional int32 ``[tokens, topk_pools * pool_size + tail]``
            global-slot output buffer.
        lens_out: Optional int32 ``[tokens]`` selected-length output buffer.

    Returns:
        Global FlatKV slots (``-1`` past each row's count) and raw-token
        counts.
    """
    tokens, topk_pools = pool_indices.shape
    kernel = select_kernel(
        "attention",
        "kpool_expand_pools",
        _attention_format_signature(pool_indices=pool_indices),
        traits={"pool_size": int(pool_size), "topk_layout": "global_slots"},
    )
    shape_params = {
        "tokens": int(tokens),
        "topk_pools": int(topk_pools),
        "pool_size": int(pool_size),
        "kv_page_size": int(kv_page_size),
    }
    ShapeCapture.get().record(
        "attention",
        "kpool_expand_pools",
        kernel.name,
        pool_indices.dtype,
        shape_params,
    )
    with kernel_scope(
        "attention",
        "kpool_expand_pools",
        pool_indices.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        return kernel(
            pool_indices=pool_indices,
            causal_lens=causal_lens,
            req_ids=req_ids,
            kv_block_table=kv_block_table,
            pool_size=pool_size,
            kv_page_size=kv_page_size,
            append_tail=append_tail,
            out=out,
            lens_out=lens_out,
        )


def kpool_decode_select_candidates(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    index_block_table: torch.Tensor,
    *,
    part: int,
    num_parts: int,
    pool_size: int,
    page_size: int,
    topk_pools: int,
    softmax_scale: float,
    q_len_per_req: int,
    apply_relu: bool,
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select one part of every decode row's pools: candidates with scores.

    Part ``part`` of ``num_parts`` holds a row's visible completed pools on
    its request's index pages ``part, part + num_parts, ...``; the parts of
    a row partition its pools. Each part keeps its ``topk_pools`` best
    pools with their scores, scored as the whole-row selection scores them,
    so the ``topk_pools`` best of every part's candidates (a
    ``dsa_merge_candidates`` over them) are a row's whole-row selection, up
    to pools whose FP32 scores tie its ``topk_pools``-th within rounding.
    ``num_parts=1`` gives the whole-row selection's pools.

    Args:
        q: Indexer queries shaped ``[tokens, heads, head_dim]``.
        pooled_k_cache: Paged compressed index-key cache.
        weights: Per-token indexer head weights.
        seq_lens: Raw-token history length for each request.
        index_block_table: Page table for ``pooled_k_cache``.
        part: This selection's part, ``0 <= part < num_parts``.
        num_parts: Parts the rows' pages are dealt to.
        pool_size: Number of raw tokens represented by a pooled row.
        page_size: Number of pooled rows per index-cache page.
        topk_pools: Candidates kept per row.
        softmax_scale: Scale applied to indexer scores.
        q_len_per_req: Query rows per request.
        apply_relu: Whether to apply ReLU before top-k selection.
        max_seq_len: Static context bound, so CUDA graph replays reuse one
            launch shape.

    Returns:
        Int32 ``[tokens, topk_pools]`` request-local pool ids (``-1`` past a
        row's candidates) and FP32 ``[tokens, topk_pools]`` scores (``-inf``
        there), in no fixed order.
    """
    _validate_kpool_topk_inputs(
        q, pooled_k_cache, weights, pool_size, topk_pools, page_size
    )
    tokens, num_heads, head_dim = q.shape
    traits = {
        "q_len": int(q_len_per_req),
        "index_heads": int(num_heads),
        "head_dim": int(head_dim),
        "page_size": int(page_size),
        "pool_size": int(pool_size),
        "topk_pools": int(topk_pools),
        "index_k_format": "fp8_scaled",
        "score_activation": "relu" if apply_relu else "none",
        "topk_layout": "pool_candidates",
    }
    kernel = select_kernel(
        "attention",
        "kpool_decode_select_candidates",
        _attention_format_signature(q=q),
        traits=traits,
    )
    shape_params = {
        "tokens": int(tokens),
        "num_heads": int(num_heads),
        "head_dim": int(head_dim),
        "pool_size": int(pool_size),
        "topk_pools": int(topk_pools),
        "page_size": int(page_size),
        "q_len_per_req": int(q_len_per_req),
        "num_parts": int(num_parts),
    }
    ShapeCapture.get().record(
        "attention",
        "kpool_decode_select_candidates",
        kernel.name,
        q.dtype,
        shape_params,
    )
    with kernel_scope(
        "attention",
        "kpool_decode_select_candidates",
        q.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        return kernel(
            q,
            pooled_k_cache,
            weights,
            seq_lens,
            index_block_table,
            part=part,
            num_parts=num_parts,
            pool_size=pool_size,
            page_size=page_size,
            topk_pools=topk_pools,
            softmax_scale=softmax_scale,
            q_len_per_req=q_len_per_req,
            apply_relu=apply_relu,
            max_seq_len=max_seq_len,
        )


def kpool_decode_expand_pools(
    pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    kv_block_table: torch.Tensor,
    *,
    q_len_per_req: int,
    pool_size: int,
    kv_page_size: int,
    append_tail: bool,
    out: torch.Tensor | None,
    lens_out: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand decode rows' selected pools into global FlatKV slots.

    :func:`kpool_expand_pools` for decode rows: row ``t`` is query
    ``t % q_len_per_req`` of request ``t // q_len_per_req`` and sees the
    request's history up to its own position.

    Args:
        pool_indices: Int32 ``[tokens, topk_pools]`` selected pool ids.
        seq_lens: Raw-token history length for each request.
        kv_block_table: Page table for the raw FlatKV cache.
        q_len_per_req: Query rows per request.
        pool_size: Number of raw tokens represented by a pooled row.
        kv_page_size: Number of raw tokens per FlatKV page.
        append_tail: Whether to append visible partial-pool tokens.
        out: Optional int32 global-slot output buffer.
        lens_out: Optional int32 selected-length output buffer.

    Returns:
        Global FlatKV slots and raw-token counts.
    """
    tokens, topk_pools = pool_indices.shape
    kernel = select_kernel(
        "attention",
        "kpool_decode_expand_pools",
        _attention_format_signature(pool_indices=pool_indices),
        traits={"pool_size": int(pool_size), "topk_layout": "global_slots"},
    )
    shape_params = {
        "tokens": int(tokens),
        "topk_pools": int(topk_pools),
        "pool_size": int(pool_size),
        "kv_page_size": int(kv_page_size),
        "q_len_per_req": int(q_len_per_req),
    }
    ShapeCapture.get().record(
        "attention",
        "kpool_decode_expand_pools",
        kernel.name,
        pool_indices.dtype,
        shape_params,
    )
    with kernel_scope(
        "attention",
        "kpool_decode_expand_pools",
        pool_indices.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        return kernel(
            pool_indices,
            seq_lens,
            kv_block_table,
            q_len_per_req=q_len_per_req,
            pool_size=pool_size,
            kv_page_size=kv_page_size,
            append_tail=append_tail,
            out=out,
            lens_out=lens_out,
        )


# Backend registration (side-effect imports)
# isort: off
import tokenspeed_kernel.ops.attention.kpool.triton  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.kpool.gluon  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.kpool.deep_gemm  # noqa: E402,F401

# isort: on


def kpool_decode_uses_gvr_topk(topk_pools: int) -> bool:
    """Return whether decode KPool selection uses the static-bound GVR top-k path."""
    return bool(
        tokenspeed_kernel.ops.attention.kpool.triton._use_gvr_topk(int(topk_pools))
    )


__all__ = [
    "kpool_prefill_write",
    "kpool_prefill_tail_write",
    "kpool_decode_append",
    "kpool_decode_topk",
    "kpool_decode_uses_gvr_topk",
    "kpool_prefill_topk",
    "kpool_prefill_select_pools",
    "kpool_expand_pools",
    "kpool_decode_select_candidates",
    "kpool_decode_expand_pools",
]
