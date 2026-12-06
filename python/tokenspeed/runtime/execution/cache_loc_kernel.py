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


@triton.jit(do_not_specialize=["max_pages"])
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
    width. It only feeds the overflow test, the clamp and the row stride,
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
        overflow = page_indices >= max_pages
        # Clamp to last valid page to avoid OOB GMEM read.
        page_indices = tl.minimum(page_indices, max_pages - 1)
        offsets_in_page = positions % page_size

        # Load page IDs from the batch-ordered page table.
        page_ptrs = page_table_ptr + req_idx * max_pages + page_indices
        page_ids = tl.load(page_ptrs, mask=mask, other=0).to(tl.int64)

        # Compute physical cache locations
        cache_locs = page_ids * page_size + offsets_in_page
        # For overflow tokens, route to slot 0 (a fixed safe dummy target that
        # never aliases a real request's KV data). This avoids using a dynamic
        # page_table[0][0] load whose value can change at runtime and corrupt
        # other requests' KV cache or trigger IndexKernel out-of-bounds.
        # Null/hole pages (id <= 0) route to slot 0 as well.
        cache_locs = tl.where(overflow | (page_ids <= 0), 0, cache_locs)

        # Store to output
        output_ptrs = out_cache_loc_ptr + output_offset + token_offsets
        tl.store(output_ptrs, cache_locs, mask=mask)


@triton.jit(do_not_specialize=["max_pages", "slot"])
def fused_decode_input_prep_kernel(
    # Inputs
    req_pool_indices_ptr,  # [batch_size]; written instead when WRITE_SLOT
    valid_cache_lengths_ptr,  # [req_pool_size+1]
    # Outputs
    positions_ptr,  # [batch_size * uniform_input_length]
    seq_lens_out_ptr,  # [batch_size]
    state_write_out_ptr,  # [batch_size] when WRITE_ROWS
    input_lengths_out_ptr,  # [batch_size] when WRITE_ROWS
    # Scalars
    uniform_input_length,
    slot,  # the one request's slot when WRITE_SLOT
    BLOCK_SIZE: tl.constexpr,
    WRITE_ROWS: tl.constexpr,
    WRITE_SLOT: tl.constexpr,
):
    """One launch fuses the decode-uniform path's small prep kernels.

    Replaces:
      valid_cache_lengths.index_select(0, req_pool_indices)
      compute_position_triton (decode branch)
      torch.add(input_lengths, valid_cache_lengths, out=seq_lens)
    and, with WRITE_ROWS, the uploads of the state-write slots (the request
    slots) and of the uniform input lengths; with WRITE_SLOT, a one-request
    batch's upload of its slot.

    Each program handles one request. We do one GMEM read of
    `valid_cache_lengths[pool_idx]` (runtime state is pool-indexed) and reuse
    it for the seq_lens write and the position writes. KV write locations are
    NOT produced here — the attention backends own all slot math
    (CacheGroupRouter / write_locations).
    """
    req_idx = tl.program_id(0)
    if WRITE_SLOT:
        pool_idx = slot
        tl.store(req_pool_indices_ptr + req_idx, pool_idx)
    else:
        pool_idx = tl.load(req_pool_indices_ptr + req_idx)
    if WRITE_ROWS:
        tl.store(state_write_out_ptr + req_idx, pool_idx)
        tl.store(input_lengths_out_ptr + req_idx, uniform_input_length)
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
    *,
    state_write_out: torch.Tensor | None = None,
    input_lengths_out: torch.Tensor | None = None,
    slot: int | None = None,
) -> None:
    """Decode-only fast path: one Triton launch writes positions and
    seq_lens, reading `valid_cache_lengths[pool_idx]` directly so the
    per-iter indexSelect + add are gone too.

    With ``state_write_out`` and ``input_lengths_out`` (both or neither) the
    launch also copies the request slots into the first and writes
    ``uniform_input_length`` into the second, ``[batch_size]`` each. With
    ``slot`` (a one-request batch) it writes the slot into
    ``req_pool_indices`` rather than reading it from there.
    """
    if (state_write_out is None) != (input_lengths_out is None):
        raise ValueError("state_write_out and input_lengths_out go together")
    batch_size = req_pool_indices.shape[0]
    if slot is not None and batch_size != 1:
        raise ValueError("slot is a one-request batch's slot")
    BLOCK_SIZE = 128
    grid = (batch_size,)
    write_rows = state_write_out is not None
    fused_decode_input_prep_kernel[grid](
        req_pool_indices,
        valid_cache_lengths,
        positions_ptr,
        seq_lens_out_ptr,
        state_write_out if write_rows else req_pool_indices,
        input_lengths_out if write_rows else seq_lens_out_ptr,
        uniform_input_length,
        0 if slot is None else slot,
        BLOCK_SIZE=BLOCK_SIZE,
        WRITE_ROWS=write_rows,
        WRITE_SLOT=slot is not None,
    )


@triton.jit(do_not_specialize=["max_pages"])
def dflash_prepare_decode_kernel(
    output_tokens_ptr,
    accept_lengths_ptr,
    req_pool_indices_ptr,
    valid_cache_lengths_ptr,
    draft_seq_lens_ptr,
    block_end_lens_ptr,
    block_ids_ptr,
    block_positions_ptr,
    leaf_lens_ptr,
    leaf_low,
    leaf_high,
    verify_width: tl.constexpr,
    draft_query_width: tl.constexpr,
    max_draft_prefix,
    block_ids_stride: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WRITE_LEAF_LENS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    pool_idx = tl.load(req_pool_indices_ptr + req_idx)
    accept_len = tl.load(accept_lengths_ptr + req_idx)
    old_len = tl.load(valid_cache_lengths_ptr + pool_idx)
    prefix_len = old_len + accept_len
    prefix_len = tl.minimum(prefix_len, max_draft_prefix)
    tl.store(draft_seq_lens_ptr + req_idx, prefix_len)
    block_end = prefix_len + draft_query_width
    tl.store(block_end_lens_ptr + req_idx, block_end)
    if WRITE_LEAF_LENS:
        leaf_len = tl.minimum(tl.maximum(block_end, leaf_low), leaf_high)
        tl.store(leaf_lens_ptr + req_idx, leaf_len.to(leaf_lens_ptr.dtype.element_ty))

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
    block_seq_lens_out: tuple[torch.Tensor, int, int] | None = None,
) -> None:
    """Advance the DFLASH block anchor in one launch: the committed prefix
    length (clamped to the draft table's capacity), the block-end length
    (prefix plus ``draft_query_width``), the anchor token, and the
    block's positions. Write locations are NOT computed here — the drafter
    publishes the block window through the draft router
    (``publish_draft_step_locations``), the single slot-math owner.

    ``block_seq_lens_out``, the draft backend's ``(entries, low, high)``
    from ``block_decode_seq_lens_target``, also gets each block-end length
    clamped to ``[low, high]``: that backend's ``fill_block_decode_seq_lens``
    of the block-end lengths."""
    batch_size = req_pool_indices.shape[0]
    leaf_lens, leaf_low, leaf_high = (
        (block_end_lens, 0, 0) if block_seq_lens_out is None else block_seq_lens_out
    )
    if block_seq_lens_out is not None and (
        leaf_lens.dtype != torch.int32
        or leaf_lens.ndim != 1
        or leaf_lens.stride(0) != 1
        or leaf_lens.numel() < batch_size
        or leaf_lens.device != req_pool_indices.device
    ):
        raise ValueError(
            "block_seq_lens_out needs a dense INT32 vector of the batch on its device"
        )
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
        leaf_lens,
        leaf_low,
        leaf_high,
        verify_width=verify_width,
        draft_query_width=draft_query_width,
        max_draft_prefix=max_draft_prefix,
        block_ids_stride=block_ids.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
        WRITE_LEAF_LENS=block_seq_lens_out is not None,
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
    max_pages = page_table.shape[1]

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
