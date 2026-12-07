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

"""Row-parallel completion of a prepared FP8 NoPE query and latent KV store."""

from dataclasses import dataclass

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.prologue.types import LatentKVCache
from tokenspeed_kernel.ops.embedding.triton import _sanitize_for_store
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.warmup import kernel_launcher, register_triton_warmup


@dataclass(frozen=True)
class _RowConfig:
    rows: int
    heads: int
    warps: int


def _select_config(rows: int, heads: int, tail: int) -> _RowConfig:
    sm_count = current_platform().sm_count
    head_tiles = max(1, triton.cdiv(2 * sm_count, max(1, rows)))
    block_heads = min(
        triton.next_power_of_2(max(1, triton.cdiv(heads, head_tiles))),
        max(1, 8192 // triton.next_power_of_2(max(1, tail))),
    )
    block_rows = 4 if rows >= 8 * sm_count else 1
    warps = 8 if block_heads * triton.next_power_of_2(max(1, tail)) >= 4096 else 4
    return _RowConfig(block_rows, block_heads, warps)


@triton.jit(do_not_specialize=["num_query_rows", "num_write_rows"])
def _complete_query_and_store(
    query,
    query_tail,
    latent,
    kv_cache,
    slots,
    write_mask,
    num_query_rows,
    num_write_rows,
    query_row_stride,
    query_head_stride,
    tail_row_stride,
    tail_head_stride,
    latent_row_stride,
    cache_row_stride,
    cache_page_stride,
    slot_stride,
    mask_stride,
    HEADS: tl.constexpr,
    RANK: tl.constexpr,
    TAIL: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_TAIL: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    SANITIZE: tl.constexpr,
    MAX_FINITE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    head_tile = tl.program_id(1)
    head = (head_tile * BLOCK_HEADS + tl.arange(0, BLOCK_HEADS)).to(tl.int64)
    query_rows = row < num_query_rows
    tail_channel = tl.arange(0, BLOCK_TAIL)
    kv_channel = tl.arange(0, BLOCK_KV)
    if TAIL > 0:
        tail_source = (
            query_tail
            + row[:, None] * tail_row_stride
            + head[None, :] * tail_head_stride
        )
        tail_destination = (
            query
            + row[:, None] * query_row_stride
            + head[None, :] * query_head_stride
            + RANK
        )
        tail_mask = (
            query_rows[:, None, None]
            & (head[None, :, None] < HEADS)
            & (tail_channel[None, None, :] < TAIL)
        )
    latent_source = latent + row * latent_row_stride
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    if TAIL > 0:
        tail_values = tl.load(
            tail_source[:, :, None] + tail_channel[None, None, :],
            mask=tail_mask,
            other=0,
        ).to(tl.float32)
        tl.store(
            tail_destination[:, :, None] + tail_channel[None, None, :],
            tail_values.to(query.dtype.element_ty),
            mask=tail_mask,
        )
    if head_tile == 0:
        write_rows = query_rows & (row < num_write_rows)
        if write_mask is not None:
            write_rows &= tl.load(
                write_mask + row * mask_stride, mask=write_rows, other=False
            ).to(tl.int1)
        slot = tl.load(slots + row * slot_stride, mask=write_rows, other=0).to(tl.int64)
        cache_destination = (
            kv_cache
            + (slot // PAGE_SIZE) * cache_page_stride
            + (slot % PAGE_SIZE) * cache_row_stride
        )
        cache_mask = write_rows[:, None] & (kv_channel[None, :] < RANK + TAIL)
        kv_values = tl.load(
            latent_source[:, None] + kv_channel[None, :], mask=cache_mask, other=0
        ).to(tl.float32)
        if SANITIZE:
            kv_values = _sanitize_for_store(kv_values, MAX_FINITE)
        tl.store(
            cache_destination[:, None] + kv_channel[None, :],
            kv_values.to(kv_cache.dtype.element_ty),
            mask=cache_mask,
        )
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _warmup_variants(args):
    sm_count = current_platform().sm_count
    # Head tiling stabilizes at two SM waves; row grouping changes at eight.
    row_counts = (*range(1, 2 * sm_count + 1), 8 * sm_count)
    configs = dict.fromkeys(
        _select_config(rows, args["HEADS"], args["TAIL"]) for rows in row_counts
    )
    return tuple(
        {
            "BLOCK_ROWS": (config.rows,),
            "BLOCK_HEADS": (config.heads,),
            "num_warps": (config.warps,),
        }
        for config in configs
    )


register_triton_warmup(_complete_query_and_store, variants=_warmup_variants)


def _launch(
    query: torch.Tensor,
    query_tail: torch.Tensor,
    latent: torch.Tensor,
    cache: LatentKVCache,
    *,
    config: _RowConfig,
    enable_pdl: bool,
) -> torch.Tensor:
    rows, heads, width = query.shape
    if rows == 0:
        return query
    tail = query_tail.shape[-1]
    rank = width - tail
    kv_cache = cache.kv_cache
    paged = kv_cache.ndim == 4
    page_size = kv_cache.shape[1] if paged else 1
    cache_row_stride = kv_cache.stride(1) if paged else kv_cache.stride(0)
    max_finite = min(torch.finfo(latent.dtype).max, torch.finfo(kv_cache.dtype).max)
    grid = (triton.cdiv(rows, config.rows), max(1, triton.cdiv(heads, config.heads)))
    kernel_launcher(_complete_query_and_store, grid)(
        query,
        query_tail,
        latent,
        kv_cache,
        cache.slots,
        cache.write_mask,
        rows,
        cache.slots.numel(),
        query.stride(0),
        query.stride(1),
        query_tail.stride(0),
        query_tail.stride(1),
        latent.stride(0),
        cache_row_stride,
        kv_cache.stride(0),
        cache.slots.stride(0),
        0 if cache.write_mask is None else cache.write_mask.stride(0),
        HEADS=heads,
        RANK=rank,
        TAIL=tail,
        PAGE_SIZE=page_size,
        BLOCK_ROWS=config.rows,
        BLOCK_HEADS=config.heads,
        BLOCK_TAIL=triton.next_power_of_2(max(1, tail)),
        BLOCK_KV=triton.next_power_of_2(rank + tail),
        SANITIZE=cache.sanitize,
        MAX_FINITE=max_finite,
        ENABLE_PDL=enable_pdl,
        num_warps=config.warps,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return query


def complete_query_and_store(
    query: torch.Tensor,
    query_tail: torch.Tensor,
    latent: torch.Tensor,
    cache: LatentKVCache,
    *,
    enable_pdl: bool,
) -> torch.Tensor:
    """Fill a prepared query's FP8 tail and store latent rows directly in KV.

    ``query`` is [query_rows, heads, rank + tail] with an already valid FP8
    prefix. ``query_tail`` contains the remaining activation-dtype channels;
    ``latent`` contains [query_rows, rank + tail] NoPE latent KV rows.
    ``cache`` supplies dense write slots, an optional ownership mask and a
    flat or paged FP8 destination. Its slot count may be below query_rows.
    ``enable_pdl`` selects programmatic dependent launch synchronization.
    Returns ``query`` in place, leaving its prefix untouched. No workspace
    or converted latent intermediate is allocated.
    """
    config = _select_config(query.shape[0], query.shape[1], query_tail.shape[-1])
    return _launch(
        query, query_tail, latent, cache, config=config, enable_pdl=enable_pdl
    )
