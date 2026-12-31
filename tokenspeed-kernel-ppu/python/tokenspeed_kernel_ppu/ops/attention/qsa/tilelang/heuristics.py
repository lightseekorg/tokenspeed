# Adapted from SGLang (Apache-2.0).
"""Launch configuration for TileLang QSA on PPU 1.5."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.common import (
    MAX_SLOTS,
    can_group_blocks,
    cdiv,
)


def get_prepare_configs(
    batches: int, block_q: int, num_queries: int
) -> tuple[int, int]:
    """Choose the thread count and hash table size for each query group."""
    if block_q == 1:
        return (1024, 1024) if num_queries <= 128 else (256, 256)
    if block_q >= 7 or (batches == 1 and block_q >= 4 and num_queries >= 8192):
        return 1024, 1024
    if num_queries >= 8192:
        return 512, 1024
    if batches == 1 and num_queries >= 512:
        return 512, 512
    return 1024, 1024


@dataclass(frozen=True)
class SparseQSAAttentionConfigs:
    block_q: int
    block_n: int
    threads: int
    stages: int
    num_splits: int = 1


def _decode_num_splits(
    base_grid: int,
    *,
    target_grid: int = 32,
    max_splits: int = 8,
) -> int:
    """Largest power-of-two split count in ``[1, max_splits]`` keeping ``base_grid * s <= target_grid``."""
    splits = 1
    while splits < max_splits and base_grid * (splits * 2) <= target_grid:
        splits *= 2
    return splits


def get_optimal_configs(
    num_q_heads: int,
    num_kv_heads: int,
    num_queries: int,
    kv_dtype: torch.dtype,
    *,
    queries_per_req: int | None = None,
    slot_width: int | None = None,
) -> SparseQSAAttentionConfigs:
    """Choose a launch configuration from the query layout and KV dtype."""
    if kv_dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError(f"kv dtype must be bfloat16 or float8_e4m3fn, got {kv_dtype}")
    if queries_per_req is not None and queries_per_req < 1:
        raise ValueError(f"queries_per_req must be >= 1, got {queries_per_req}")
    if num_q_heads <= 0 or num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be a positive multiple of "
            f"num_kv_heads ({num_kv_heads})"
        )

    q_per_kv = num_q_heads // num_kv_heads
    fp8 = kv_dtype == torch.float8_e4m3fn
    kv_queries = num_queries * num_kv_heads

    # A decode row belongs to one request. Even a large batch has no shared
    # query history to amortize the union of unrelated rows.
    if fp8 and queries_per_req == 1 and slot_width is not None and slot_width <= 32:
        # A single FP8 MMA tile covers all keys: no pipeline, cross-warp
        # reduction or split workspace is needed.
        return SparseQSAAttentionConfigs(1, 32, cdiv(q_per_kv, 16) * 32, 1, 1)
    small_ragged = queries_per_req is None and num_queries <= 512
    if fp8 and (queries_per_req == 1 or (small_ragged and q_per_kv in (6, 8, 12))):
        m_tiles = cdiv(q_per_kv, 16)
        if kv_queries <= 32:
            splits = _decode_num_splits(
                kv_queries, max_splits=8 if kv_queries <= 4 else 4
            )
            return SparseQSAAttentionConfigs(1, 128, m_tiles * 256, 3, splits)
        if kv_queries <= 64:
            return SparseQSAAttentionConfigs(1, 64, m_tiles * 128, 3, 1)
        if 96 < kv_queries <= 256:
            stages = 1 if kv_queries > 192 else 2
            return SparseQSAAttentionConfigs(1, 64, m_tiles * 64, stages, 1)
        return SparseQSAAttentionConfigs(1, 64, m_tiles * 128, 2, 1)

    if q_per_kv not in (6, 8, 12):
        # Fallback for untuned GQA ratios using the shortcut path (n_warps == 1),
        # which accepts any m_tiles for both BF16 and FP8.
        if num_queries <= 512:
            block_q = 1 if q_per_kv > 32 else max(1, min(2, num_queries))
            m_tiles = (block_q * q_per_kv + 15) // 16
            base_grid = num_kv_heads * cdiv(num_queries, block_q)
            splits = (
                _decode_num_splits(base_grid, max_splits=8) if kv_queries <= 64 else 1
            )
        else:
            block_q = max(1, min(8, 64 // q_per_kv))
            m_tiles = (block_q * q_per_kv + 15) // 16
            splits = 1
        threads = m_tiles * 32
        if threads > 1024:
            raise ValueError(f"q_per_kv={q_per_kv} requires threads={threads} > 1024")
        return SparseQSAAttentionConfigs(
            block_q=block_q,
            block_n=64,
            threads=threads,
            stages=1 if m_tiles > 8 else 2,
            num_splits=splits,
        )

    is_single_query_decode = num_queries <= 512 and (
        queries_per_req is None or queries_per_req == 1
    )
    is_verify = queries_per_req is not None and 2 <= queries_per_req <= 4

    # At 512 KV-head queries, GQA8 has enough parallelism to reuse KV across all four rows.
    full_window = q_per_kv == 8 and queries_per_req == 4 and kv_queries == 512
    if fp8 and is_verify and q_per_kv in (6, 8) and (kv_queries > 512 or full_window):
        # Once the grid is large enough, keep each union within one request
        # even when the row count crosses the prefill threshold.
        return SparseQSAAttentionConfigs(queries_per_req, 64, 128, 2, 1)

    # BF16 single-query and short ragged batches.
    if is_single_query_decode:
        block_q = 1
        m_tiles = (q_per_kv + 15) // 16  # 1 for q_per_kv in (6, 8, 12)
        base_grid = kv_queries

        # BF16 single-query decode.
        if kv_queries <= 32:
            max_splits = 4 if q_per_kv == 12 else 8
            splits = _decode_num_splits(base_grid, max_splits=max_splits)
            return SparseQSAAttentionConfigs(block_q, 64, m_tiles * 128, 3, splits)
        if kv_queries <= 64:
            return SparseQSAAttentionConfigs(block_q, 64, m_tiles * 64, 3, 1)
        if kv_queries <= 256:
            stages = 2 if kv_queries <= 128 else 1
            return SparseQSAAttentionConfigs(block_q, 32, m_tiles * 32, stages, 1)
        return SparseQSAAttentionConfigs(block_q, 32, m_tiles * 64, 2, 1)

    # Multi-query MTP TARGET_VERIFY / DRAFT_EXTEND (num_queries <= 512, qpr >= 2).
    if num_queries <= 512:
        if is_verify and not fp8 and kv_queries >= (512 if q_per_kv == 12 else 256):
            block_q = min(queries_per_req, num_queries)
            m_tiles = (block_q * q_per_kv + 15) // 16
            if q_per_kv == 12:
                return SparseQSAAttentionConfigs(block_q, 32, m_tiles * 32, 2, 1)
            pow2_m = (m_tiles & (m_tiles - 1)) == 0
            n_warps = 4 if (kv_queries >= 512 and pow2_m) else (2 if pow2_m else 1)
            return SparseQSAAttentionConfigs(block_q, 64, m_tiles * 32 * n_warps, 2, 1)

        if fp8:
            # At low concurrency independent rows avoid union preparation and mask inflation.
            if kv_queries <= 32:
                m_tiles = (q_per_kv + 15) // 16
                splits = _decode_num_splits(
                    kv_queries, max_splits=8 if kv_queries <= 4 else 4
                )
                return SparseQSAAttentionConfigs(1, 128, m_tiles * 256, 3, splits)
            if kv_queries <= 64:
                m_tiles = (q_per_kv + 15) // 16
                return SparseQSAAttentionConfigs(1, 64, m_tiles * 128, 3, 1)

            block_q = min(2, num_queries)
            m_tiles = (block_q * q_per_kv + 15) // 16
            base_grid = num_kv_heads * cdiv(num_queries, block_q)

            if kv_queries <= 128:
                if q_per_kv in (6, 8) and 24 <= base_grid <= 32:
                    return SparseQSAAttentionConfigs(block_q, 128, m_tiles * 128, 2, 2)
                if q_per_kv == 12 and base_grid <= 32:
                    return SparseQSAAttentionConfigs(block_q, 192, m_tiles * 128, 2, 1)
                return SparseQSAAttentionConfigs(block_q, 128, m_tiles * 128, 2, 1)
            if kv_queries <= 256:
                threads = m_tiles * (64 if q_per_kv == 12 else 128)
                return SparseQSAAttentionConfigs(block_q, 64, threads, 2, 1)
            if kv_queries <= 384:
                return SparseQSAAttentionConfigs(block_q, 64, m_tiles * 128, 2, 1)
            if kv_queries <= 512:
                threads = m_tiles * (64 if q_per_kv == 12 else 128)
                return SparseQSAAttentionConfigs(block_q, 64, threads, 2, 1)
            threads = m_tiles * (128 if q_per_kv == 12 else 64)
            return SparseQSAAttentionConfigs(block_q, 128, threads, 2, 1)

        block_q = min(2, num_queries)
        m_tiles = (block_q * q_per_kv + 15) // 16
        base_grid = num_kv_heads * cdiv(num_queries, block_q)

        # BF16 low/medium-batch MTP verify.
        if kv_queries <= 32:
            max_splits = 4 if q_per_kv == 6 else 8
            splits = _decode_num_splits(base_grid, max_splits=max_splits)
            block_n = 64 if q_per_kv == 12 else 128
            return SparseQSAAttentionConfigs(block_q, block_n, m_tiles * 128, 2, splits)
        if kv_queries <= 128:
            if base_grid <= 24:
                if q_per_kv == 6:
                    return SparseQSAAttentionConfigs(block_q, 64, m_tiles * 128, 2, 2)
                return SparseQSAAttentionConfigs(block_q, 64, m_tiles * 64, 1, 4)
            if base_grid <= 32:
                return SparseQSAAttentionConfigs(block_q, 64, m_tiles * 64, 2, 2)
            if base_grid <= 52:
                return SparseQSAAttentionConfigs(block_q, 32, m_tiles * 64, 2, 2)
            return SparseQSAAttentionConfigs(block_q, 64, m_tiles * 64, 2, 1)
        return SparseQSAAttentionConfigs(block_q, 96, m_tiles * 64, 2, 1)

    # Prefill (num_queries > 512).
    if not fp8:
        return SparseQSAAttentionConfigs(64 // q_per_kv, 96, 256, 2, 1)

    if q_per_kv == 12:
        return SparseQSAAttentionConfigs(5, 192, 256, 2, 1)
    if q_per_kv == 8:
        if num_kv_heads >= 2:
            # Four adjacent queries share sparse blocks without growing the
            # union consumed by each CTA to eight independent selections.
            if queries_per_req is None:
                return SparseQSAAttentionConfigs(4, 64, 128, 2, 1)
            return SparseQSAAttentionConfigs(8, 192, 256, 2, 1)
        return SparseQSAAttentionConfigs(2, 32, 32, 1, 1)
    if num_queries >= 16384:
        return SparseQSAAttentionConfigs(5, 64, 64, 1, 1)
    return SparseQSAAttentionConfigs(2, 32, 32, 1, 1)


@lru_cache(maxsize=256)
def fits_prepare_workspace(rows, heads, kv_heads, width, dtype, query_width, device):
    """A query group and its hash buckets must fit in one CTA's shared memory."""
    if not width or dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        return False
    if kv_heads < 1 or heads % kv_heads or not 1 <= heads // kv_heads <= 32:
        return False
    config = get_optimal_configs(
        heads, kv_heads, rows, dtype, queries_per_req=query_width, slot_width=width
    )
    # Allocate room for the largest prepare heuristic (1024 int32 count/cursor pairs).
    words = cdiv(config.block_q * width, 32) * 32
    return (
        cdiv(rows, config.block_q) * words < 1 << 31
        and words * 4 + 1024 * 8 + 128
        <= torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    )


def layout_support(
    q, k_cache, v_cache, selected_slots, *, max_seqlen_q, sparse_metadata, scale
):
    """Return automatic preference and physical layout support for the slot kernel."""
    # Long, ragged GQA8 prefills use the four-query physical-block
    # union. Single-row decode compacts slots without group metadata.
    grouped_prefill = (
        max_seqlen_q is None
        and q.shape[0] > 512
        and k_cache.shape[1] >= 2
        and q.shape[1] == 8 * k_cache.shape[1]
    )
    prefer_tilelang = k_cache.dtype == torch.float8_e4m3fn and (
        max_seqlen_q == 1
        or (
            (max_seqlen_q is not None or grouped_prefill)
            and can_group_blocks(sparse_metadata, selected_slots, k_cache.shape[0])
        )
    )
    # The PPU tile kernel gathers contiguous pools and uses unit-scale MMA.
    # The 32-bit Q/output and index offsets must cover the full batch.
    supported = (
        q.is_cuda
        and (scale is None or scale > 0)
        and k_cache.is_contiguous()
        and v_cache.is_contiguous()
        and selected_slots.dtype in (torch.int32, torch.int64)
        and 1 < k_cache.shape[0] <= MAX_SLOTS
        and fits_prepare_workspace(
            q.shape[0],
            q.shape[1],
            k_cache.shape[1],
            selected_slots.shape[1],
            k_cache.dtype,
            max_seqlen_q,
            q.device,
        )
        and max(q.numel(), selected_slots.numel()) < 1 << 31
    )
    return prefer_tilelang, supported


@lru_cache(maxsize=128)
def _representatives(max_batch, query_width, heads, kv_heads, width, dtype):
    # Query rows are dynamic. Pick the smallest legal batch for each pair
    # of attention and preparation configurations; larger rows with the
    # same configuration can only tighten the workspace/index bounds.
    variants = {}
    for batch in range(1, max_batch + 1):
        rows = batch * query_width
        cfg = get_optimal_configs(
            heads,
            kv_heads,
            rows,
            dtype,
            queries_per_req=query_width,
            slot_width=width,
        )
        prepare = (
            get_prepare_configs(batch, cfg.block_q, rows) if cfg.block_q > 1 else None
        )
        variants.setdefault((cfg, prepare), (batch, cfg))
    return tuple(variants.values())


def decode_variants(q, k, slots, *, max_batch, query_width):
    """Yield the smallest usable batch and config for each decode specialization."""
    kv_heads = k.shape[1]
    heads = q.shape[1]
    width = slots.shape[1]
    if not width or k.dtype not in (torch.float8_e4m3fn, torch.bfloat16):
        return
    if not kv_heads or heads % kv_heads or not 1 <= heads // kv_heads <= 32:
        return

    for batch, cfg in _representatives(
        max_batch,
        query_width,
        heads,
        kv_heads,
        width,
        k.dtype,
    ):
        rows = batch * query_width
        if rows > q.shape[0] and cfg.block_q > 1:
            # Only independent rows can reuse a single dummy query.
            continue
        if not fits_prepare_workspace(
            rows,
            heads,
            kv_heads,
            width,
            k.dtype,
            query_width,
            q.device,
        ):
            # A forced backend reports this layout error if a real request
            # needs it. Warming a different, supported batch must still work.
            continue
        yield batch, cfg
