# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""MiniMax index-key cache, block scoring, and block Top-K kernels.

The implementation follows MiniMax Sparse Attention's inference algorithm:
one index-query head per GQA group scores a shared index-key head, token scores
are max-reduced inside 128-token blocks, and the current block is forced into
the selected set.  The code is adapted to TokenSpeed's paged-cache layout.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.dsa.triton import _topk_with_padding
from tokenspeed_kernel.ops.kvcache.triton import _quantize_fp4_kv_rows
from tokenspeed_kernel.ops.quantization._triton_mxfp4 import _e2m1_decode
from tokenspeed_kernel.platform import current_platform

SPARSE_BLOCK_SIZE = 128
_is_nvidia = current_platform().is_nvidia

if current_platform().is_blackwell:
    try:
        from tokenspeed_kernel.ops.attention.msa._cute_dsl.decode_score import (
            decode_score_supported as _cutedsl_decode_score_supported,
        )
        from tokenspeed_kernel.ops.attention.msa._cute_dsl.decode_score import (
            minimax_index_decode_score as _cutedsl_decode_score,
        )
    except ImportError:
        _cutedsl_decode_score = None
        _cutedsl_decode_score_supported = None
    try:
        from tokenspeed_kernel.ops.attention.msa.cuda import (
            minimax_prefill_score_topk as _fmha_prefill_score_topk,
        )
        from tokenspeed_kernel.ops.attention.msa.cuda import (
            prefill_score_supported as _fmha_prefill_score_supported,
        )
    except ImportError:
        _fmha_prefill_score_topk = None
        _fmha_prefill_score_supported = None
else:
    _cutedsl_decode_score = None
    _cutedsl_decode_score_supported = None
    _fmha_prefill_score_topk = None
    _fmha_prefill_score_supported = None


@triton.jit
def _load_index_key(
    base,
    channels,
    stride_d,
    HEAD_DIM: tl.constexpr,
    FP4: tl.constexpr,
    MXFP4: tl.constexpr,
):
    if FP4:
        packed = tl.load(base + channels // 2)
        code = (packed >> ((channels % 2) * 4)) & 15
        if MXFP4:
            exponent = tl.load(base + HEAD_DIM // 2 + channels // 32).to(tl.int32)
            sf = tl.exp2((exponent - 127).to(tl.float32))
        else:
            sf = tl.load(base + HEAD_DIM // 2 + channels // 16).to(
                tl.float8e4nv, bitcast=True
            )
        return _e2m1_decode(code) * sf.to(tl.float32)
    else:
        return tl.load(base + channels * stride_d)


@triton.jit
def _store_index_k_kernel(
    index_k,
    index_k_cache,
    slot_mapping,
    stride_k_n,
    stride_k_d,
    stride_cache_n,
    stride_cache_d,
    head_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
    FP4: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    dims = tl.arange(0, BLOCK_D)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    slot = tl.load(slot_mapping + token).to(tl.int64)
    values = tl.load(
        index_k + token * stride_k_n + dims * stride_k_d,
        mask=dims < head_dim,
        other=0.0,
    )
    if FP4:
        packed, scales = _quantize_fp4_kv_rows(values, 1, BLOCK_D)
        row = index_k_cache + slot * stride_cache_n
        tl.store(row + tl.arange(0, BLOCK_D // 2), packed.reshape(BLOCK_D // 2))
        tl.store(
            row + head_dim // 2 + tl.arange(0, BLOCK_D // 16),
            scales.reshape(BLOCK_D // 16),
        )
    else:
        tl.store(
            index_k_cache + slot * stride_cache_n + dims * stride_cache_d,
            values,
            mask=dims < head_dim,
        )
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=["max_blocks"],
    do_not_specialize_on_alignment=["seq_lens", "prefix_lens"],
)
def _prefill_block_score_kernel(
    index_q,
    index_k_cache,
    scores,
    block_table,
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    num_index_heads,
    scale,
    max_blocks,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_k_page,
    stride_k_pos,
    stride_k_d,
    stride_s_n,
    stride_s_h,
    stride_s_b,
    stride_bt_b,
    head_dim: tl.constexpr,
    FP4: tl.constexpr,
    MXFP4: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    query_tile = tl.program_id(0).to(tl.int64)
    batch_head = tl.program_id(1).to(tl.int64)
    request = batch_head // num_index_heads
    head = batch_head % num_index_heads

    query_start = tl.load(cu_seqlens_q + request).to(tl.int64)
    query_len = tl.load(cu_seqlens_q + request + 1).to(tl.int64) - query_start
    if query_tile * BLOCK_Q >= query_len:
        return

    seq_len = tl.load(seq_lens + request).to(tl.int64)
    prefix_len = tl.load(prefix_lens + request).to(tl.int64)
    query_offsets = query_tile * BLOCK_Q + tl.arange(0, BLOCK_Q)
    query_positions = prefix_len + query_offsets
    query_mask = query_offsets < query_len
    dims = tl.arange(0, head_dim)
    key_offsets = tl.arange(0, BLOCK_K)

    block_table_row = block_table + request * stride_bt_b
    visible_end = tl.minimum(
        tl.minimum(seq_len, max_blocks.to(tl.int64) * BLOCK_K),
        prefix_len + (query_tile + 1) * BLOCK_Q,
    )

    # Blocks produce independent scores, so split long cached prefixes across
    # CTAs without a reduction or additional scratch storage.
    first_key = tl.program_id(2).to(tl.int64) * BLOCK_K
    if first_key >= visible_end:
        return
    key_step = tl.num_programs(2) * BLOCK_K
    query = tl.load(
        index_q
        + (query_start + query_offsets[:, None]) * stride_q_n
        + head * stride_q_h
        + dims[None, :] * stride_q_d,
        mask=query_mask[:, None],
        other=0.0,
    )
    for key_start in tl.range(first_key, visible_end, key_step):
        block = key_start // BLOCK_K
        page = tl.load(block_table_row + block).to(tl.int64)
        key_positions = key_start + key_offsets
        key = _load_index_key(
            index_k_cache + page * stride_k_page + key_offsets[None, :] * stride_k_pos,
            dims[:, None],
            stride_k_d,
            head_dim,
            FP4,
            MXFP4,
        ).to(query.dtype)
        logits = tl.dot(query, key, out_dtype=tl.float32) * scale
        logits = tl.where(
            query_positions[:, None] >= key_positions[None, :],
            logits,
            -float("inf"),
        )
        block_scores = tl.max(logits, axis=1)
        query_blocks = query_positions // BLOCK_K
        forced_init = (block < init_blocks) & (block <= query_blocks)
        forced_local = (block <= query_blocks) & (block > query_blocks - local_blocks)
        block_scores = tl.where(
            forced_init | forced_local,
            float("inf"),
            block_scores,
        )
        tl.store(
            scores
            + (query_start + query_offsets) * stride_s_n
            + head * stride_s_h
            + block * stride_s_b,
            block_scores,
            mask=query_mask,
        )


@triton.jit(do_not_specialize=["decode_query_len"])
def _decode_block_score_kernel(
    index_q,
    index_k_cache,
    scores,
    block_table,
    seq_lens,
    num_index_heads: tl.constexpr,
    scale,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    decode_query_len,
    max_blocks,
    num_chunks: tl.constexpr,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_k_page,
    stride_k_pos,
    stride_k_d,
    stride_s_n,
    stride_s_h,
    stride_s_b,
    stride_bt_b,
    head_dim: tl.constexpr,
    FP4: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    request = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1).to(tl.int64)
    head_query_width: tl.constexpr = triton.next_power_of_2(num_index_heads * BLOCK_Q)
    packed_offsets = tl.arange(0, head_query_width)
    head_offsets = packed_offsets // BLOCK_Q
    query_offsets = packed_offsets % BLOCK_Q
    query_mask = (query_offsets < decode_query_len) & (head_offsets < num_index_heads)
    query_ids = request * decode_query_len + query_offsets

    seq_len = tl.load(seq_lens + request).to(tl.int64)
    query_positions = seq_len - decode_query_len + query_offsets
    visible_lens = tl.maximum(query_positions + 1, 0)
    visible_blocks_per_query = (visible_lens + BLOCK_K - 1) // BLOCK_K
    visible_blocks = tl.max(tl.where(query_mask, visible_blocks_per_query, 0), axis=0)

    blocks_per_chunk = (max_blocks + num_chunks - 1) // num_chunks
    chunk_start = chunk * blocks_per_chunk
    chunk_end = tl.minimum(
        chunk_start + blocks_per_chunk, tl.minimum(visible_blocks, max_blocks)
    )
    if chunk_start >= chunk_end:
        return

    dims = tl.arange(0, head_dim)
    key_offsets = tl.arange(0, BLOCK_K)
    query = tl.load(
        index_q
        + query_ids[None, :] * stride_q_n
        + head_offsets[None, :] * stride_q_h
        + dims[:, None] * stride_q_d,
        mask=query_mask[None, :],
        other=0.0,
    )
    block_table_row = block_table + request * stride_bt_b

    for block in tl.range(chunk_start, chunk_end):
        page = tl.load(block_table_row + block).to(tl.int64)
        key_positions = block * BLOCK_K + key_offsets
        key = _load_index_key(
            index_k_cache + page * stride_k_page + key_offsets[:, None] * stride_k_pos,
            dims[None, :],
            stride_k_d,
            head_dim,
            FP4,
            False,
        ).to(query.dtype)
        logits = tl.dot(key, query, out_dtype=tl.float32) * scale
        logits = tl.where(
            (key_positions[:, None] < visible_lens[None, :]) & query_mask[None, :],
            logits,
            -float("inf"),
        )
        block_scores = tl.max(logits, axis=0)
        forced_init = (block < init_blocks) & (block < visible_blocks_per_query)
        local_start = tl.maximum(0, visible_blocks_per_query - local_blocks)
        forced_local = (block >= local_start) & (block < visible_blocks_per_query)
        block_scores = tl.where(
            forced_init | forced_local,
            float("inf"),
            block_scores,
        )
        tl.store(
            scores
            + query_ids * stride_s_n
            + head_offsets * stride_s_h
            + block * stride_s_b,
            block_scores,
            mask=query_mask,
        )


def _validate_inputs(
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    index_k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    topk: int,
) -> tuple[int, int, int]:
    if index_q.dim() != 3:
        raise ValueError(f"index_q must be [tokens, heads, dim], got {index_q.shape}")
    if index_k.shape != (index_q.shape[0], index_q.shape[2]):
        raise ValueError(
            "index_k must be [tokens, dim] matching index_q, got "
            f"index_q={tuple(index_q.shape)}, index_k={tuple(index_k.shape)}"
        )
    row_widths = (
        (index_q.shape[2] * 9 // 16, index_q.shape[2] * 17 // 32)
        if index_k_cache.dtype == torch.uint8
        else (index_q.shape[2],)
    )
    if index_k_cache.dim() != 2 or index_k_cache.shape[1] not in row_widths:
        raise ValueError(
            "index_k_cache must contain dense keys or packed NVFP4/MXFP4 keys and scales, got "
            f"{tuple(index_k_cache.shape)}"
        )
    if slot_mapping.numel() != index_q.shape[0]:
        raise ValueError("slot_mapping must contain one slot per query token")
    if block_table.dim() != 2 or seq_lens.dim() != 1:
        raise ValueError("block_table must be 2-D and seq_lens must be 1-D")
    if block_table.shape[0] < seq_lens.numel():
        raise ValueError("block_table must contain one row per request")
    if topk <= 0 or topk & (topk - 1):
        raise ValueError(f"topk must be a power of two, got {topk}")
    tokens, num_heads, head_dim = index_q.shape
    if head_dim != 128:
        raise ValueError(f"MiniMax index head dim must be 128, got {head_dim}")
    return tokens, num_heads, head_dim


@torch.no_grad()
def minimax_indexer(
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    index_k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    topk: int,
    scale: float,
    init_blocks: int,
    local_blocks: int,
    decode_query_len: int = 0,
    cu_seqlens_q: torch.Tensor | None = None,
    prefix_lens: torch.Tensor | None = None,
    max_query_len: int = 0,
    max_blocks: int | None = None,
    query_lens_cpu: Sequence[int] | None = None,
    seq_lens_cpu: Sequence[int] | None = None,
    score_out: torch.Tensor | None = None,
    enable_pdl: bool = False,
) -> torch.Tensor:
    """Write index keys, score visible 128-token blocks, and select Top-K.

    Args:
        index_q: Normalized and rotary-embedded index queries shaped
            ``[tokens, local_index_heads, 128]``.
        index_k: Normalized and rotary-embedded shared index keys shaped
            ``[tokens, 128]``.
        index_k_cache: Dense side cache ``[slots, 128]`` or uint8 NVFP4 rows
            ``[slots, 72]`` (64 E2M1 payload bytes followed by 8 E4M3 scales),
            or MXFP4 ``[slots, 68]`` with four per-32 E8M0 scales.
        slot_mapping: Cache slot for every input token.
        block_table: Logical-to-physical page table shaped ``[requests, pages]``.
        seq_lens: Total sequence length for each request after this step.
        topk: Number of selected blocks. MiniMax sparse attention uses 16.
        scale: Index score scale, normally ``128**-0.5``.
        init_blocks: Number of leading blocks that are always selected.
        local_blocks: Number of most-recent blocks that are always selected.
        decode_query_len: Uniform queries per request for decode; zero selects
            the prefill path.
        cu_seqlens_q: Prefill cumulative query lengths.
        prefix_lens: Prefill cached-prefix lengths.
        max_query_len: Maximum prefill query length.
        max_blocks: Number of logical block columns to score. Defaults to the
            page-table width; prefill callers should pass the current batch's
            upper bound to avoid allocating scores for the full 1M context.
        query_lens_cpu: Optional host-side per-request new-token counts. When
            provided together with ``seq_lens_cpu``, the prefill path may score
            with the fmha_sm100 OnlyScore kernel instead of Triton.
        seq_lens_cpu: Optional host-side per-request total sequence lengths;
            see ``query_lens_cpu``.
        score_out: Optional caller-owned ``[tokens, num_heads, max_blocks]``
            fp32 buffer, pre-filled with ``-inf`` and reused across layers in
            place of a fresh per-call allocation. Honored only on the decode
            path when its shape/dtype match; otherwise a buffer is allocated.

    Returns:
        Selected logical block ids shaped ``[tokens, local_index_heads, topk]``.
    """
    tokens, num_heads, head_dim = _validate_inputs(
        index_q,
        index_k,
        index_k_cache,
        slot_mapping,
        block_table,
        seq_lens,
        int(topk),
    )
    if tokens == 0:
        return torch.empty(
            (0, num_heads, int(topk)),
            dtype=torch.int32,
            device=index_q.device,
        )
    if index_q.dtype != torch.bfloat16:
        raise TypeError("MiniMax Triton indexer requires BF16 index queries")
    if index_k.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise TypeError("MiniMax Triton indexer requires BF16 or FP8 E4M3 index keys")
    if index_k_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn, torch.uint8):
        raise TypeError(
            "MiniMax Triton indexer requires a BF16, FP8 E4M3 or packed FP4 index cache"
        )
    if index_k_cache.shape[0] % SPARSE_BLOCK_SIZE:
        raise ValueError("index_k_cache slot count must be divisible by 128")

    assert index_q.is_contiguous()
    assert slot_mapping.dtype in (torch.int32, torch.int64)
    assert slot_mapping.is_contiguous()
    assert block_table.dtype == torch.int32
    assert block_table.is_contiguous()
    assert seq_lens.dtype == torch.int32
    assert seq_lens.is_contiguous()

    fp4 = index_k_cache.dtype == torch.uint8
    if fp4 and index_k_cache.stride(1) != 1:
        raise ValueError("Packed FP4 index rows require contiguous payload and scales")
    mxfp4 = fp4 and index_k_cache.shape[1] == head_dim * 17 // 32
    block_d = triton.next_power_of_2(head_dim)
    use_pdl = bool(enable_pdl and _is_nvidia)
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    if mxfp4:
        from tokenspeed_kernel.ops.attention.msa import msa_store_mxfp4_index

        msa_store_mxfp4_index(index_k, index_k_cache, slot_mapping)
    else:
        _store_index_k_kernel[(tokens,)](
            index_k,
            index_k_cache,
            slot_mapping,
            index_k.stride(0),
            index_k.stride(1),
            index_k_cache.stride(0),
            index_k_cache.stride(1),
            head_dim=head_dim,
            BLOCK_D=block_d,
            ENABLE_PDL=use_pdl,
            FP4=fp4,
            num_warps=4,
            **pdl_kwargs,
        )

    max_blocks = block_table.shape[1] if max_blocks is None else int(max_blocks)
    if not 0 < max_blocks <= block_table.shape[1]:
        raise ValueError(
            f"max_blocks must be in [1, {block_table.shape[1]}], got {max_blocks}"
        )
    cache_pages = index_k_cache.view(-1, SPARSE_BLOCK_SIZE, index_k_cache.shape[1])
    if decode_query_len:
        decode_query_len = int(decode_query_len)
        if tokens != seq_lens.numel() * decode_query_len:
            raise ValueError(
                "decode tokens must equal requests * decode_query_len, got "
                f"tokens={tokens}, requests={seq_lens.numel()}, "
                f"decode_query_len={decode_query_len}"
            )
        if score_out is None:
            scores = torch.full(
                (tokens, num_heads, max_blocks),
                -float("inf"),
                dtype=torch.float32,
                device=index_q.device,
            )
        else:
            # Caller owns a persistent -inf-filled buffer shared across layers:
            # the score kernel writes only visible blocks, so the -inf tail
            # survives for top-k. Skips the per-layer alloc + fill.
            assert score_out.dtype == torch.float32
            assert score_out.is_contiguous()
            assert score_out.size() == (tokens, num_heads, max_blocks)
            scores = score_out

        if fp4:
            from tokenspeed_kernel.ops.attention.msa import msa_decode_scores

            msa_decode_scores(
                index_q,
                cache_pages,
                scores,
                block_table[: seq_lens.numel(), :max_blocks],
                seq_lens,
                decode_query_len=decode_query_len,
                scale=float(scale),
                init_blocks=int(init_blocks),
                local_blocks=int(local_blocks),
            )
        elif _cutedsl_decode_score is not None and _cutedsl_decode_score_supported(
            index_q, cache_pages, decode_query_len, max_blocks
        ):
            _cutedsl_decode_score(
                index_q,
                cache_pages,
                scores,
                block_table,
                seq_lens,
                scale=float(scale),
                init_blocks=int(init_blocks),
                local_blocks=int(local_blocks),
                decode_query_len=decode_query_len,
                enable_pdl=enable_pdl,
            )
        else:
            num_chunks = 64
            block_q = triton.next_power_of_2(decode_query_len)
            _decode_block_score_kernel[(seq_lens.numel(), num_chunks)](
                index_q,
                cache_pages,
                scores,
                block_table,
                seq_lens,
                num_index_heads=num_heads,
                scale=float(scale),
                init_blocks=int(init_blocks),
                local_blocks=int(local_blocks),
                decode_query_len=decode_query_len,
                max_blocks=max_blocks,
                num_chunks=num_chunks,
                stride_q_n=index_q.stride(0),
                stride_q_h=index_q.stride(1),
                stride_q_d=index_q.stride(2),
                stride_k_page=cache_pages.stride(0),
                stride_k_pos=cache_pages.stride(1),
                stride_k_d=cache_pages.stride(2),
                stride_s_n=scores.stride(0),
                stride_s_h=scores.stride(1),
                stride_s_b=scores.stride(2),
                stride_bt_b=block_table.stride(0),
                head_dim=head_dim,
                FP4=fp4,
                BLOCK_Q=block_q,
                BLOCK_K=SPARSE_BLOCK_SIZE,
                num_warps=4,
                num_stages=2,
            )
    else:
        if cu_seqlens_q is None or prefix_lens is None or max_query_len <= 0:
            raise ValueError(
                "prefill indexer requires cu_seqlens_q, prefix_lens, and "
                "positive max_query_len"
            )
        if _fmha_prefill_score_topk is not None and _fmha_prefill_score_supported(
            index_q,
            cache_pages,
            int(topk),
            max_blocks,
            query_lens_cpu,
            seq_lens_cpu,
        ):
            return _fmha_prefill_score_topk(
                index_q,
                cache_pages,
                block_table,
                scale=float(scale),
                init_blocks=int(init_blocks),
                local_blocks=int(local_blocks),
                topk=int(topk),
                query_lens_cpu=query_lens_cpu,
                seq_lens_cpu=seq_lens_cpu,
            )

        assert cu_seqlens_q.dtype == torch.int32
        assert cu_seqlens_q.is_contiguous()
        assert prefix_lens.dtype == torch.int32
        assert prefix_lens.is_contiguous()
        batch = cu_seqlens_q.numel() - 1
        scores = torch.full(
            (tokens, num_heads, max_blocks),
            -float("inf"),
            dtype=torch.float32,
            device=index_q.device,
        )
        block_q = 64
        _prefill_block_score_kernel[
            (
                triton.cdiv(int(max_query_len), block_q),
                batch * num_heads,
                min(64, max_blocks) if fp4 else 1,
            )
        ](
            index_q,
            cache_pages,
            scores,
            block_table,
            cu_seqlens_q,
            seq_lens,
            prefix_lens,
            num_heads,
            float(scale),
            max_blocks,
            init_blocks=int(init_blocks),
            local_blocks=int(local_blocks),
            stride_q_n=index_q.stride(0),
            stride_q_h=index_q.stride(1),
            stride_q_d=index_q.stride(2),
            stride_k_page=cache_pages.stride(0),
            stride_k_pos=cache_pages.stride(1),
            stride_k_d=cache_pages.stride(2),
            stride_s_n=scores.stride(0),
            stride_s_h=scores.stride(1),
            stride_s_b=scores.stride(2),
            stride_bt_b=block_table.stride(0),
            head_dim=head_dim,
            FP4=fp4,
            MXFP4=mxfp4,
            BLOCK_Q=block_q,
            BLOCK_K=SPARSE_BLOCK_SIZE,
            num_warps=8,
            num_stages=2,
        )

    selected = _topk_with_padding(
        scores.view(tokens * num_heads, max_blocks),
        topk,
        seq_lens=None,
        enable_pdl=enable_pdl,
    )
    return selected.view(tokens, num_heads, int(topk))


__all__ = ["SPARSE_BLOCK_SIZE", "minimax_indexer"]
