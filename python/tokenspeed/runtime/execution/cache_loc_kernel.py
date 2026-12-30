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

"""
Triton kernels for computing cache locations and updating page tables.
"""

from __future__ import annotations

import torch

from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.triton import tl, triton

logger = get_colorful_logger(__name__)


@triton.jit(do_not_specialize=["max_pages", "uniform_input_length"])
def compute_out_cache_loc_kernel(
    # Input pointers
    input_lengths_ptr,  # [batch_size] or None for uniform mode
    cache_start_ptr,  # [batch_size]
    page_table_ptr,  # [batch_size, max_pages], batch-ordered
    cumsum_lengths_ptr,  # [batch_size] or None for uniform mode
    # Output pointer
    out_cache_loc_ptr,  # [total_tokens]
    # Scalars
    uniform_input_length,  # used when input_lengths_ptr is None
    page_size: tl.constexpr,
    max_pages,  # runtime: constexpr here recompiles per page-table width
    BLOCK_SIZE: tl.constexpr,
):
    """
    Unified kernel to compute out_cache_loc for both prefill and decode.

    For each token in each request, compute:
        position = cache_start[req_idx] + token_offset_in_seq
        page_idx = position // page_size
        offset_in_page = position % page_size
        page_id = page_table[req_idx, page_idx]
        out_cache_loc = page_id * page_size + offset_in_page

    The page table is batch-ordered: row i holds the pages of the request at
    batch position i.

    For decode, input_lengths are all 1.
    For prefill, input_lengths vary.

    When all requests share the same input_length (the multi-step drafter
    case), callers pass ``input_lengths_ptr=None`` (and ``cumsum_lengths_ptr=None``)
    together with ``uniform_input_length`` set to the shared length. Triton
    specializes the kernel on the None-ness of the pointers at JIT time and
    dead-code-eliminates the corresponding GMEM reads.

    ``max_pages`` is a runtime scalar: the page table's width grows with
    context, so specializing on it recompiles the kernel once per distinct
    width. It only feeds the bounds check and the row stride,
    none of which need a compile-time constant.
    """
    tl.static_assert(out_cache_loc_ptr.dtype.element_ty == tl.int64)
    # Program ID represents which request we're processing
    req_idx = tl.program_id(0).to(tl.int64)

    valid_cache_len = tl.load(cache_start_ptr + req_idx).to(tl.int64)

    if input_lengths_ptr is not None:
        input_length = tl.load(input_lengths_ptr + req_idx)
        # Always load from cumsum, use 0 index for first request to ensure type consistency
        offset_idx = tl.where(req_idx > 0, req_idx - 1, 0)
        output_offset = tl.load(cumsum_lengths_ptr + offset_idx)
        # Zero out offset for first request
        output_offset = tl.where(req_idx > 0, output_offset, 0)
    else:
        input_length = uniform_input_length
        output_offset = req_idx * uniform_input_length

    # Process tokens in blocks
    num_blocks = tl.cdiv(input_length, BLOCK_SIZE)
    for block_idx in range(num_blocks):
        block_start = block_idx * BLOCK_SIZE

        # Compute token offsets within this block
        token_offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = token_offsets < input_length

        # Compute logical positions
        positions = valid_cache_len + token_offsets

        # Compute page indices and offsets
        page_indices = positions // page_size
        offsets_in_page = positions % page_size

        # Load page IDs from the batch-ordered page table. Clamp before forming
        # the address because Ascend can access masked-off lanes.
        safe_page_indices = tl.minimum(page_indices, tl.maximum(max_pages - 1, 0))
        page_ptrs = page_table_ptr + req_idx * max_pages + safe_page_indices
        page_ids = tl.load(
            page_ptrs, mask=mask & (page_indices < max_pages), other=0
        ).to(tl.int64)

        # Masked overflow reads and null/hole pages both use the fixed dummy slot.
        cache_locs = page_ids * page_size + offsets_in_page
        cache_locs = tl.where(page_ids > 0, cache_locs, 0)

        # Store to output
        output_ptrs = out_cache_loc_ptr + output_offset + token_offsets
        tl.store(output_ptrs, cache_locs, mask=mask)


@triton.jit(do_not_specialize=["uniform_input_length"])
def fused_decode_input_prep_kernel(
    # Inputs
    req_pool_indices_ptr,  # [batch_size]
    valid_cache_lengths_ptr,  # [req_pool_size+1]
    # Outputs
    positions_ptr,  # [batch_size * uniform_input_length]
    seq_lens_out_ptr,  # [batch_size]
    # Scalars
    uniform_input_length,
    BLOCK_SIZE: tl.constexpr,
):
    """One launch fuses the decode-uniform path's small prep kernels.

    Replaces:
      valid_cache_lengths.index_select(0, req_pool_indices)
      compute_position_triton (decode branch)
      torch.add(input_lengths, valid_cache_lengths, out=seq_lens)

    Each program handles one request. We do one GMEM read of
    `valid_cache_lengths[pool_idx]` (runtime state is pool-indexed) and reuse
    it for the seq_lens write and the position writes. KV write locations are
    NOT produced here — the attention backends own all slot math
    (CacheGroupRouter / write_locations).
    """
    req_idx = tl.program_id(0).to(tl.int64)
    pool_idx = tl.load(req_pool_indices_ptr + req_idx)
    cache_start = tl.load(valid_cache_lengths_ptr + pool_idx)

    # seq_lens[req_idx] = cache_start + uniform_input_length
    tl.store(seq_lens_out_ptr + req_idx, cache_start + uniform_input_length)

    output_offset = req_idx * uniform_input_length

    num_blocks = tl.cdiv(uniform_input_length, BLOCK_SIZE)
    for block_idx in range(num_blocks):
        block_start = block_idx * BLOCK_SIZE
        token_offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = token_offsets < uniform_input_length
        tl.store(
            positions_ptr + output_offset + token_offsets,
            cache_start + token_offsets,
            mask=mask,
        )


def fused_decode_input_prep(
    positions_ptr,
    seq_lens_out_ptr,
    req_pool_indices: torch.Tensor,  # [batch_size]
    valid_cache_lengths: torch.Tensor,  # [req_pool_size+1]
    uniform_input_length: int,
) -> None:
    """Decode-only fast path: one Triton launch writes positions and
    seq_lens, reading `valid_cache_lengths[pool_idx]` directly so the
    per-iter indexSelect + add are gone too.
    """
    batch_size = req_pool_indices.shape[0]
    if batch_size == 0:
        return
    BLOCK_SIZE = 128
    grid = (batch_size,)
    fused_decode_input_prep_kernel[grid](
        req_pool_indices,
        valid_cache_lengths,
        positions_ptr,
        seq_lens_out_ptr,
        uniform_input_length,
        BLOCK_SIZE=BLOCK_SIZE,
    )


@triton.jit(
    do_not_specialize=[
        "max_draft_prefix",
        "min_seq_len",
        "max_context_len",
        "page_table_stride",
        "max_num_pages",
    ]
)
def dflash_prepare_decode_kernel(
    output_tokens_ptr,
    accept_lengths_ptr,
    req_pool_indices_ptr,
    valid_cache_lengths_ptr,
    draft_seq_lens_ptr,
    block_end_lens_ptr,
    block_ids_ptr,
    block_positions_ptr,
    decode_seq_lens_ptr,
    request_lens_ptr,
    decode_locs_ptr,
    page_table_ptr,
    verify_width: tl.constexpr,
    draft_query_width: tl.constexpr,
    max_draft_prefix,
    min_seq_len,
    max_context_len,
    page_table_stride,
    max_num_pages,
    page_size: tl.constexpr,
    block_ids_stride: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0).to(tl.int64)
    pool_idx = tl.load(req_pool_indices_ptr + req_idx)
    accept_len = tl.load(accept_lengths_ptr + req_idx)
    old_len = tl.load(valid_cache_lengths_ptr + pool_idx)
    prefix_len = old_len + accept_len
    prefix_len = tl.minimum(prefix_len, max_draft_prefix)
    block_end_len = prefix_len + draft_query_width
    tl.store(draft_seq_lens_ptr + req_idx, prefix_len)
    tl.store(block_end_lens_ptr + req_idx, block_end_len)

    safe_accept = tl.minimum(tl.maximum(accept_len, 1), verify_width)
    current_token = tl.load(
        output_tokens_ptr + req_idx * verify_width + safe_accept - 1
    )
    tl.store(block_ids_ptr + req_idx * block_ids_stride, current_token)

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < draft_query_width
    positions = prefix_len + offsets
    tl.store(
        block_positions_ptr + req_idx * draft_query_width + offsets,
        positions,
        mask=mask,
    )
    if decode_seq_lens_ptr is not None:
        clamped_end = tl.minimum(
            tl.maximum(block_end_len, min_seq_len), max_context_len
        )
        if request_lens_ptr is not None:
            tl.store(request_lens_ptr + req_idx, clamped_end)
        tl.store(
            decode_seq_lens_ptr + req_idx * draft_query_width + offsets,
            clamped_end,
            mask=mask,
        )
    if decode_locs_ptr is not None:
        pos = tl.maximum(positions.to(tl.int64), 0)
        page_idx = pos // page_size
        overflow = page_idx >= max_num_pages
        safe_page_idx = tl.where(overflow, 0, page_idx)
        page = tl.load(
            page_table_ptr + req_idx * page_table_stride + safe_page_idx,
            mask=mask,
            other=0,
        ).to(tl.int64)
        loc = page * page_size + pos % page_size
        loc = tl.where(overflow | (page <= 0), 0, loc)
        tl.store(
            decode_locs_ptr + req_idx * draft_query_width + offsets,
            loc,
            mask=mask,
        )


def dflash_prepare_decode(
    output_tokens: torch.Tensor,
    accept_lengths: torch.Tensor,
    req_pool_indices: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    draft_seq_lens: torch.Tensor,
    block_end_lens: torch.Tensor,
    block_ids: torch.Tensor,
    block_positions: torch.Tensor,
    verify_width: int,
    draft_query_width: int,
    max_draft_prefix: int,
    *,
    decode_seq_lens: torch.Tensor | None = None,
    request_lens: torch.Tensor | None = None,
    min_seq_len: int = 0,
    max_context_len: int = 0,
    decode_locs: torch.Tensor | None = None,
    page_table: torch.Tensor | None = None,
    page_size: int = 1,
) -> None:
    """Advance the DFLASH block anchor in one launch: the committed prefix
    length (clamped to the draft table's capacity), the block-end length
    (prefix plus ``draft_query_width``), the anchor token, and the
    block's positions. When the optional captured single-group draft targets
    are supplied, also writes the expanded ``decode_seq_lens``, the optional
    contiguous per-request ``request_lens`` and the draft step's ``decode_locs``
    in the same launch. Both attention views use the clamped end."""
    if request_lens is not None and decode_seq_lens is None:
        raise ValueError("request_lens requires decode_seq_lens")
    batch_size = req_pool_indices.shape[0]
    if batch_size == 0:
        return
    if decode_locs is not None:
        if page_table is None:
            raise ValueError("decode_locs requires page_table")
        page_table_stride = page_table.stride(0)
        max_num_pages = page_table.shape[1]
    else:
        page_table_stride = 0
        max_num_pages = 0
    BLOCK_SIZE = triton.next_power_of_2(draft_query_width)
    grid = (batch_size,)
    dflash_prepare_decode_kernel[grid](
        output_tokens,
        accept_lengths,
        req_pool_indices,
        valid_cache_lengths,
        draft_seq_lens,
        block_end_lens,
        block_ids,
        block_positions,
        decode_seq_lens,
        request_lens,
        decode_locs,
        page_table,
        verify_width=verify_width,
        draft_query_width=draft_query_width,
        max_draft_prefix=max_draft_prefix,
        min_seq_len=min_seq_len,
        max_context_len=max_context_len,
        page_table_stride=page_table_stride,
        max_num_pages=max_num_pages,
        page_size=page_size,
        block_ids_stride=block_ids.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
    )


def compute_out_cache_loc_uniform(
    out_cache_loc_ptr,
    uniform_input_length: int,
    cache_start: torch.Tensor,  # [batch_size]
    page_table: torch.Tensor,  # [batch_size, max_pages], batch-ordered
    page_size: int,
) -> None:
    """Specialized entry point when every request has the same ``input_length``.

    Skips the per-call ``torch.full`` + ``cumsum`` host-side work and the
    corresponding GMEM reads inside the kernel. Used by the multi-step drafter
    where each request decodes exactly ``spec_num_steps - 1`` tokens.
    """
    batch_size = cache_start.shape[0]
    if batch_size == 0 or uniform_input_length == 0:
        return
    max_pages = page_table.shape[1]
    if max_pages == 0:
        # An empty page table has no valid address to clamp masked loads to on
        # Ascend; every output location maps to the fixed dummy slot 0.
        out_cache_loc_ptr[: batch_size * uniform_input_length].zero_()
        return

    BLOCK_SIZE = 128
    grid = (batch_size,)

    compute_out_cache_loc_kernel[grid](
        None,  # input_lengths_ptr is None → kernel uses uniform_input_length
        cache_start,
        page_table,
        None,  # cumsum_lengths_ptr is None → kernel computes offset analytically
        out_cache_loc_ptr,
        uniform_input_length,
        page_size=page_size,
        max_pages=max_pages,
        BLOCK_SIZE=BLOCK_SIZE,
    )
