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

"""Prepare packed physical slots and descales for PPU FlashAttention."""

from __future__ import annotations

import torch
from tokenspeed_kernel_ppu._triton import tl, triton
from tokenspeed_kernel_ppu.thirdparty.sail_attention import qsa_attention


@triton.jit(
    do_not_specialize=["width", "stride_row", "stride_column", "cache_slots"],
    do_not_specialize_on_alignment=[
        "width",
        "stride_row",
        "stride_column",
        "cache_slots",
    ],
)
def _prepare_qsa_metadata_kernel(
    selected,
    slots,
    counts,
    cu_seqlens_q,
    q_descale,
    k_descale,
    v_descale,
    width,
    stride_row,
    stride_column,
    cache_slots,
    k_scale,
    v_scale,
    KV_HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    indices = tl.load(
        selected + row * stride_row + columns.to(tl.int64) * stride_column,
        columns < width,
        other=-1,
    )
    valid = (columns < width) & (indices > 0) & (indices < cache_slots)
    destination = tl.cumsum(valid.to(tl.int32)) - 1
    tl.store(slots + row * width + destination, indices.to(tl.int32), valid)
    tl.store(counts + row, tl.sum(valid.to(tl.int32)))
    tl.store(cu_seqlens_q + row, row)
    if row == 0:
        rows = tl.num_programs(0).to(tl.int64)
        tl.store(cu_seqlens_q + rows, rows)
    if q_descale is not None:
        heads = tl.arange(0, triton.next_power_of_2(KV_HEADS))
        offsets = row * KV_HEADS + heads
        tl.store(q_descale + offsets, 1.0, heads < KV_HEADS)
        tl.store(k_descale + offsets, k_scale, heads < KV_HEADS)
        tl.store(v_descale + offsets, v_scale, heads < KV_HEADS)


def sparse_decode_splits(q: torch.Tensor, k_cache: torch.Tensor, width: int) -> int:
    """Give small BF16 sparse gathers more independent key partitions.

    The SDK's contiguous-cache occupancy heuristic leaves long sparse rows
    serial at small head counts. Cap each partition near 128 slots while
    retaining SDK selection for larger batches and other data types.
    """
    kv_heads = k_cache.shape[1]
    multiprocessors = torch.cuda.get_device_properties(q.device).multi_processor_count
    if (
        k_cache.dtype == torch.bfloat16
        and q.dtype == torch.bfloat16
        and q.shape[1] // kv_heads <= 4
        and 4 <= q.shape[0]
        and q.shape[0] * kv_heads <= multiprocessors
        and width >= 1024
    ):
        # More than roughly sixteen partition CTAs per SM increases the
        # merge/workspace cost. Keep one-row drafting on the SDK heuristic.
        partition_budget = 16 * multiprocessors // (q.shape[0] * kv_heads)
        partition_cap = 1 << (partition_budget.bit_length() - 1)
        return min(64, partition_cap, triton.next_power_of_2((width + 127) // 128))
    return 0


def prepare_metadata(q, k_cache, selected_slots, *, k_scale, v_scale, warming_up):
    """Compact valid physical slots and prepare SAIL's per-row scales and lengths."""
    rows, width = selected_slots.shape
    slots = torch.empty((rows, width), device=q.device, dtype=torch.int32)
    counts = torch.empty(rows, device=q.device, dtype=torch.int32)
    cu_seqlens_q = torch.empty(rows + 1, device=q.device, dtype=torch.int32)
    kv_heads = k_cache.shape[1]
    if k_cache.dtype == torch.float8_e4m3fn:
        q_descale = torch.empty((rows, kv_heads), device=q.device, dtype=torch.float32)
        k_descale = torch.empty_like(q_descale)
        v_descale = torch.empty_like(q_descale)
    else:
        q_descale = k_descale = v_descale = None
    block = triton.next_power_of_2(width)
    if 4096 <= block <= 16384:
        # A long prefix scan needs more cooperating threads. With multiple
        # row waves, eight warps preserve occupancy better than sixteen.
        multiprocessors = torch.cuda.get_device_properties(
            q.device
        ).multi_processor_count
        warps = 16 if rows <= multiprocessors else 8
        variants = (8, 16) if warming_up else (warps,)
    else:
        variants = (4,)
    for warps in variants:
        _prepare_qsa_metadata_kernel[(rows,)](
            selected_slots,
            slots,
            counts,
            cu_seqlens_q,
            q_descale,
            k_descale,
            v_descale,
            width,
            selected_slots.stride(0),
            selected_slots.stride(1),
            k_cache.shape[0],
            1.0 if k_scale is None else k_scale,
            1.0 if v_scale is None else v_scale,
            KV_HEADS=kv_heads,
            BLOCK=block,
            num_warps=warps,
        )
    return slots, counts, cu_seqlens_q, q_descale, k_descale, v_descale


def flash_attention(
    q,
    k_cache,
    v_cache,
    selected_slots,
    *,
    scale,
    k_scale,
    v_scale,
    warming_up,
    max_seqlen_q,
    metadata_capacity_rows,
    q_scale=None,
):
    """Translate physical slots to the SAIL ragged attention ABI."""
    del max_seqlen_q, metadata_capacity_rows
    if q_scale is not None:
        scale *= q_scale
    if selected_slots.dtype not in (torch.int32, torch.int64):
        raise TypeError("PPU QSA slots must be int32 or int64")
    rows, width = selected_slots.shape
    if rows == 0 or width == 0:
        dtype = torch.bfloat16 if q.dtype is torch.float8_e4m3fn else q.dtype
        return torch.zeros_like(q, dtype=dtype)

    slots, counts, cu_seqlens_q, q_descale, k_descale, v_descale = prepare_metadata(
        q,
        k_cache,
        selected_slots,
        k_scale=k_scale,
        v_scale=v_scale,
        warming_up=warming_up,
    )
    return qsa_attention(
        q,
        k_cache,
        v_cache,
        slots,
        counts,
        scale=scale,
        cu_seqlens_q=cu_seqlens_q,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        num_splits=sparse_decode_splits(q, k_cache, width),
    )
