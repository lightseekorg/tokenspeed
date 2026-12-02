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
        output_offset = tl.load(cumsum_lengths_ptr + offset_idx).to(tl.int64)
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
        positions = valid_cache_len + token_offsets.to(tl.int64)

        # Compute page indices and offsets
        page_indices = positions // page_size
        overflow = page_indices >= max_pages
        # Clamp to last valid page to avoid OOB GMEM read.
        page_indices = tl.minimum(page_indices, max_pages - 1)
        offsets_in_page = positions % page_size

        # Load page IDs from the batch-ordered page table.
        page_ptrs = page_table_ptr + req_idx * max_pages.to(tl.int64) + page_indices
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
        tl.store(output_ptrs, cache_locs.to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["max_pages"])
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
    req_idx = tl.program_id(0)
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
        "batch_size",
        "total_tokens",
        "max_bs",
        "max_num_tokens",
        "mrope_stride",
        "uniform_input_length",
        "decode_width",
        "pad_pool_idx",
        "write_history",
    ]
)
def _fused_decode_prep_and_tail_scrub_kernel(
    req_pool_indices_ptr,
    valid_cache_lengths_ptr,
    input_ids_ptr,
    positions_ptr,
    mrope_positions_ptr,
    input_lengths_ptr,
    state_write_req_pool_ptr,
    seq_lens_ptr,
    hist_lengths_ptr,
    hist_offsets_ptr,
    active_mask_ptr,
    batch_size,
    total_tokens,
    max_bs,
    max_num_tokens,
    mrope_stride,
    uniform_input_length,
    decode_width,
    pad_pool_idx,
    write_history,
    DO_DECODE_PREP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)

    tok_mask = offs < max_num_tokens
    if DO_DECODE_PREP:
        is_active_tok = offs < total_tokens
        req_idx = offs // uniform_input_length
        tok_in_req = offs - req_idx * uniform_input_length
        pool_idx_tok = tl.load(
            req_pool_indices_ptr + req_idx, mask=is_active_tok, other=0
        )
        cache_start = tl.load(
            valid_cache_lengths_ptr + pool_idx_tok, mask=is_active_tok, other=0
        ).to(tl.int64)
        tl.store(
            positions_ptr + offs,
            cache_start + tok_in_req.to(tl.int64),
            mask=is_active_tok,
        )

    tail_tok = (offs >= total_tokens) & tok_mask
    tl.store(input_ids_ptr + offs, 1, mask=tail_tok)
    tl.store(positions_ptr + offs, 0, mask=tail_tok)
    mrope_base = mrope_positions_ptr + offs
    mrope_s = mrope_stride.to(tl.int64)
    tl.store(mrope_base, 0, mask=tail_tok)
    tl.store(mrope_base + mrope_s, 0, mask=tail_tok)
    tl.store(mrope_base + 2 * mrope_s, 0, mask=tail_tok)

    tail_len = (offs >= batch_size) & tok_mask
    tl.store(input_lengths_ptr + offs, 0, mask=tail_len)
    if DO_DECODE_PREP:
        act_len = offs < batch_size
        tl.store(input_lengths_ptr + offs, uniform_input_length, mask=act_len)

    if pid * BLOCK < max_bs:
        bs_mask = offs < max_bs
        bs_act = offs < batch_size
        bs_tail = (offs >= batch_size) & bs_mask
        if DO_DECODE_PREP:
            p_idx = tl.load(req_pool_indices_ptr + offs, mask=bs_act, other=0)
            c_len = tl.load(valid_cache_lengths_ptr + p_idx, mask=bs_act, other=0)
            tl.store(state_write_req_pool_ptr + offs, p_idx, mask=bs_act)
            tl.store(seq_lens_ptr + offs, c_len + uniform_input_length, mask=bs_act)
            if write_history != 0:
                tl.store(hist_lengths_ptr + offs, decode_width, mask=bs_act)
                tl.store(active_mask_ptr + offs, True, mask=bs_act)
                tl.store(hist_offsets_ptr + offs, offs * decode_width, mask=bs_act)
                if pid == 0:
                    tl.store(hist_offsets_ptr + batch_size, batch_size * decode_width)
        tl.store(req_pool_indices_ptr + offs, 0, mask=bs_tail)
        tl.store(state_write_req_pool_ptr + offs, pad_pool_idx, mask=bs_tail)
        tl.store(seq_lens_ptr + offs, 1, mask=bs_tail)


def fused_decode_prep_and_scrub(
    *,
    req_pool_indices_buf: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    input_ids_buf: torch.Tensor,
    positions_buf: torch.Tensor,
    mrope_positions_buf: torch.Tensor,
    input_lengths_buf: torch.Tensor,
    state_write_req_pool_indices_buf: torch.Tensor,
    seq_lens_buf: torch.Tensor,
    hist_lengths_buf: torch.Tensor,
    hist_offsets_buf: torch.Tensor,
    active_request_mask_buf: torch.Tensor,
    batch_size: int,
    total_tokens: int,
    max_bs: int,
    max_num_tokens: int,
    uniform_input_length: int,
    decode_width: int,
    pad_pool_idx: int,
    write_history: bool,
    do_decode_prep: bool,
) -> None:
    """Single-launch decode input prep + request-token history + 7-op tail scrub."""
    block = 256
    span = max(max_num_tokens, max_bs)
    if span <= 0:
        return
    _fused_decode_prep_and_tail_scrub_kernel[(triton.cdiv(span, block),)](
        req_pool_indices_buf,
        valid_cache_lengths,
        input_ids_buf,
        positions_buf,
        mrope_positions_buf,
        input_lengths_buf,
        state_write_req_pool_indices_buf,
        seq_lens_buf,
        hist_lengths_buf,
        hist_offsets_buf,
        active_request_mask_buf,
        batch_size,
        total_tokens,
        max_bs,
        max_num_tokens,
        mrope_positions_buf.stride(0),
        max(uniform_input_length, 1),
        max(decode_width, 1),
        pad_pool_idx,
        1 if write_history else 0,
        DO_DECODE_PREP=do_decode_prep,
        BLOCK=block,
    )


@triton.jit(
    do_not_specialize=["active_bs", "padded_bs", "decode_width", "write_lengths"]
)
def _fused_request_token_history_kernel(
    hist_lengths_ptr,
    hist_offsets_ptr,
    active_mask_ptr,
    active_bs,
    padded_bs,
    decode_width,
    write_lengths,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask_bs = offs < padded_bs
    if write_lengths != 0:
        tl.store(hist_lengths_ptr + offs, decode_width, mask=mask_bs)
    mask_off = offs <= padded_bs
    tl.store(hist_offsets_ptr + offs, offs * decode_width, mask=mask_off)
    tl.store(active_mask_ptr + offs, offs < active_bs, mask=mask_bs)


def fused_request_token_history_inputs(
    *,
    hist_lengths_buf: torch.Tensor,
    hist_offsets_buf: torch.Tensor,
    active_request_mask_buf: torch.Tensor,
    active_bs: int,
    padded_bs: int,
    decode_width: int,
    write_lengths: bool,
) -> None:
    """Single-launch uniform request-token history layout & active mask."""
    block = 256
    _fused_request_token_history_kernel[(triton.cdiv(padded_bs + 1, block),)](
        hist_lengths_buf,
        hist_offsets_buf,
        active_request_mask_buf,
        active_bs,
        padded_bs,
        decode_width,
        1 if write_lengths else 0,
        BLOCK=block,
    )


@triton.jit(
    do_not_specialize=[
        "total_tokens",
        "map_stride",
        "width",
        "input_min_id",
        "input_max_id",
        "cand_min_id",
        "cand_max_id",
    ]
)
def _fused_load_decode_input_ids_kernel(
    future_input_map_ptr,
    req_pool_indices_ptr,
    out_ptr,
    total_tokens,
    map_stride,
    width,
    input_min_id,
    input_max_id,
    cand_min_id,
    cand_max_id,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_tokens
    row = offs // width
    col = offs - row * width
    pool_idx = tl.load(req_pool_indices_ptr + row, mask=mask, other=0)
    val = tl.load(
        future_input_map_ptr + pool_idx.to(tl.int64) * map_stride.to(tl.int64) + col,
        mask=mask,
        other=0,
    )
    min_id = tl.where(col == 0, input_min_id, cand_min_id)
    max_id = tl.where(col == 0, input_max_id, cand_max_id)
    clamped = tl.minimum(tl.maximum(val, min_id), max_id)
    tl.store(out_ptr + offs, clamped, mask=mask)


def fused_load_decode_input_ids(
    *,
    future_input_map: torch.Tensor,
    req_pool_indices: torch.Tensor,
    out_input_ids: torch.Tensor,
    total_tokens: int,
    width: int,
    input_vocab_size: int,
    vocab_size: int,
    clamp_all: bool,
) -> None:
    """Fuse index_select(future_input_map) + defensive candidate/input vocab clamp."""
    if total_tokens <= 0:
        return
    if clamp_all:
        input_min, input_max = 0, input_vocab_size - 1
        cand_min = 0
        cand_max = min(vocab_size, input_vocab_size) - 1 if width > 1 else input_max
    else:
        # Leave column 0 (and pre-clamp range) unbounded when ngram runs first.
        input_min, input_max = -0x80000000, 0x7FFFFFFF
        if width > 1 and vocab_size < input_vocab_size:
            cand_min, cand_max = 0, vocab_size - 1
        else:
            cand_min, cand_max = -0x80000000, 0x7FFFFFFF
    block = 256
    _fused_load_decode_input_ids_kernel[(triton.cdiv(total_tokens, block),)](
        future_input_map,
        req_pool_indices,
        out_input_ids,
        total_tokens,
        future_input_map.stride(0),
        width,
        input_min,
        input_max,
        cand_min,
        cand_max,
        BLOCK=block,
    )


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "total_tokens",
        "mrope_stride",
        "pad_pool_idx",
        "seq_len_val",
    ]
)
def _fused_dummy_decode_buffers_kernel(
    input_ids_ptr,
    positions_ptr,
    mrope_positions_ptr,
    input_lengths_ptr,
    req_pool_indices_ptr,
    state_write_req_pool_ptr,
    seq_lens_ptr,
    batch_size,
    total_tokens,
    mrope_stride,
    pad_pool_idx,
    seq_len_val,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tok_mask = offs < total_tokens
    tl.store(input_ids_ptr + offs, 1, mask=tok_mask)
    tl.store(positions_ptr + offs, 0, mask=tok_mask)
    mrope_base = mrope_positions_ptr + offs
    mrope_s = mrope_stride.to(tl.int64)
    tl.store(mrope_base, 0, mask=tok_mask)
    tl.store(mrope_base + mrope_s, 0, mask=tok_mask)
    tl.store(mrope_base + 2 * mrope_s, 0, mask=tok_mask)
    if pid * BLOCK < batch_size:
        bs_mask = offs < batch_size
        tl.store(input_lengths_ptr + offs, 0, mask=bs_mask)
        tl.store(req_pool_indices_ptr + offs, 0, mask=bs_mask)
        tl.store(state_write_req_pool_ptr + offs, pad_pool_idx, mask=bs_mask)
        tl.store(seq_lens_ptr + offs, seq_len_val, mask=bs_mask)


def fused_dummy_decode_buffers(
    *,
    input_ids_buf: torch.Tensor,
    positions_buf: torch.Tensor,
    mrope_positions_buf: torch.Tensor,
    input_lengths_buf: torch.Tensor,
    req_pool_indices_buf: torch.Tensor,
    state_write_req_pool_indices_buf: torch.Tensor,
    seq_lens_buf: torch.Tensor,
    batch_size: int,
    total_tokens: int,
    pad_pool_idx: int,
) -> None:
    """Single-launch dummy decode padding buffer initialization."""
    span = max(total_tokens, batch_size)
    if span <= 0:
        return
    num_tokens_per_req = total_tokens // batch_size if batch_size > 0 else 1
    seq_len_val = max(num_tokens_per_req, 1)
    block = 256
    _fused_dummy_decode_buffers_kernel[(triton.cdiv(span, block),)](
        input_ids_buf,
        positions_buf,
        mrope_positions_buf,
        input_lengths_buf,
        req_pool_indices_buf,
        state_write_req_pool_indices_buf,
        seq_lens_buf,
        batch_size,
        total_tokens,
        mrope_positions_buf.stride(0),
        pad_pool_idx,
        seq_len_val,
        BLOCK=block,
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
    verify_width: tl.constexpr,
    draft_query_width: tl.constexpr,
    max_draft_prefix,
    block_ids_stride: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    pool_idx = tl.load(req_pool_indices_ptr + req_idx)
    accept_len = tl.load(accept_lengths_ptr + req_idx)
    old_len = tl.load(valid_cache_lengths_ptr + pool_idx)
    prefix_len = old_len + accept_len
    prefix_len = tl.minimum(prefix_len, max_draft_prefix)
    tl.store(draft_seq_lens_ptr + req_idx, prefix_len)
    tl.store(block_end_lens_ptr + req_idx, prefix_len + draft_query_width)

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
) -> None:
    """Advance the DFLASH block anchor in one launch: the committed prefix
    length (clamped to the draft table's capacity), the block-end length
    (prefix plus ``draft_query_width``), the anchor token, and the
    block's positions. Write locations are NOT computed here — the drafter
    publishes the block window through the draft router
    (``publish_draft_step_locations``), the single slot-math owner."""
    batch_size = req_pool_indices.shape[0]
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
        verify_width=verify_width,
        draft_query_width=draft_query_width,
        max_draft_prefix=max_draft_prefix,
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
    max_pages = page_table.shape[1]

    BLOCK_SIZE = max(8, min(128, triton.next_power_of_2(max(uniform_input_length, 1))))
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
