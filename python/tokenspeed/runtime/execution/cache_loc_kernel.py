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

from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.platform import pdl_enabled

from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.triton import tl, triton

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.attention.backends.base import DraftStepTargets

logger = get_colorful_logger(__name__)


@triton.jit
def page_table_slots(
    page_row_ptr,  # the request's row of the page table
    positions,
    mask,
    max_pages,
    page_size: tl.constexpr,
):
    """Resolve one request's positions to KV cache slots.

    ``slot = page_row[pos // page_size] * page_size + pos % page_size``. A
    position past the table and a null or hole page both give the fixed dummy
    slot 0.
    """
    page_indices = positions // page_size
    # Clamp before forming the address because Ascend can access masked-off
    # lanes.
    safe_page_indices = tl.minimum(page_indices, tl.maximum(max_pages - 1, 0))
    page_ids = tl.load(
        page_row_ptr + safe_page_indices,
        mask=mask & (page_indices < max_pages),
        other=0,
    ).to(tl.int64)
    slots = page_ids * page_size + positions % page_size
    return tl.where(page_ids > 0, slots, 0)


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

        # Look the pages up in the request's row of the batch-ordered table.
        cache_locs = page_table_slots(
            page_table_ptr + req_idx * max_pages, positions, mask, max_pages, page_size
        )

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
    ENABLE_PDL: tl.constexpr,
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
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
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
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def fused_decode_input_prep(
    positions_ptr,
    seq_lens_out_ptr,
    req_pool_indices: torch.Tensor,  # [batch_size]
    valid_cache_lengths: torch.Tensor,  # [req_pool_size+1]
    uniform_input_length: int,
) -> None:
    """Decode-only fast path: one Triton launch writes positions and
    seq_lens, reading `valid_cache_lengths[pool_idx]` directly so the per-iter
    indexSelect + add are gone too.
    """
    batch_size = req_pool_indices.shape[0]
    if batch_size == 0:
        return
    BLOCK_SIZE = 128
    grid = (batch_size,)
    use_pdl = pdl_enabled() and req_pool_indices.is_cuda
    launch_kwargs = {"launch_pdl": True} if use_pdl else {}
    fused_decode_input_prep_kernel[grid](
        req_pool_indices,
        valid_cache_lengths,
        positions_ptr,
        seq_lens_out_ptr,
        uniform_input_length,
        BLOCK_SIZE=BLOCK_SIZE,
        ENABLE_PDL=use_pdl,
        **launch_kwargs,
    )


@triton.jit(
    do_not_specialize=[
        "actual_bs",
        "use_actual_bs_ptr",
        "padded_bs",
        "clear_bs",
        "clear_tokens",
        "clear_input_lengths",
        "clear_mrope_tokens",
        "input_ids_clear_start",
        "uniform_input_length",
        "req_pool_padding_slot",
        "state_write_padding_slot",
        "mrope_row_stride",
    ],
    do_not_specialize_on_alignment=[
        "req_pool_indices_ptr",
        "valid_cache_lengths_ptr",
        "positions_ptr",
        "seq_lens_out_ptr",
        "state_write_req_pool_indices_out_ptr",
        "input_lengths_out_ptr",
        "input_ids_ptr",
        "mrope_positions_ptr",
        "mrope_position_deltas_ptr",
        "actual_bs_ptr",
    ],
)
def fused_decode_input_prep_padded_kernel(
    req_pool_indices_ptr,  # [max_bs] int64 (live [:actual_bs], padded in place)
    valid_cache_lengths_ptr,  # [req_pool_size+1] int32
    positions_ptr,  # [max_num_tokens] int64
    seq_lens_out_ptr,  # [max_bs] int32
    state_write_req_pool_indices_out_ptr,  # [max_bs] int64
    input_lengths_out_ptr,  # [max_num_tokens] int32
    input_ids_ptr,  # [max_num_tokens] int32
    mrope_positions_ptr,  # [3, max_num_tokens] int64
    mrope_position_deltas_ptr,  # [max_bs] int64 or None
    actual_bs_ptr,  # [1] int32 device scalar (unread when use_actual_bs_ptr == 0)
    actual_bs,
    use_actual_bs_ptr,
    padded_bs,
    clear_bs,
    clear_tokens,
    clear_input_lengths,
    clear_mrope_tokens,
    input_ids_clear_start,
    uniform_input_length,
    req_pool_padding_slot,
    state_write_padding_slot,
    mrope_row_stride,
    BLOCK_SIZE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Fuse uniform decode input prep, padding-tail scrub, and graph padding.

    Replaces ``fused_decode_input_prep`` + ``_pad_tape`` (H2D + kernel) +
    ``_pad_graph_inputs`` (2 fills) with one launch. When ``use_actual_bs_ptr``
    is non-zero, reads the live batch size from ``actual_bs_ptr`` so one
    captured graph serves any ``actual_bs <= padded_bs`` (including idle 0).
    When ``mrope_positions_ptr`` and ``mrope_position_deltas_ptr`` are both
    provided, writes ``mrope_positions[0..2, t] = pos[t] + delta[row]`` for
    live tokens and zeros padded/tail rows in the same launch.
    """
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    padded_bs_i64 = tl.cast(padded_bs, tl.int64)
    if use_actual_bs_ptr != 0:
        actual_bs_i64 = tl.minimum(
            padded_bs_i64, tl.maximum(tl.load(actual_bs_ptr).to(tl.int64), 0)
        )
    else:
        actual_bs_i64 = tl.cast(actual_bs, tl.int64)
    clear_bs_i64 = tl.cast(clear_bs, tl.int64)
    clear_tokens_i64 = tl.cast(clear_tokens, tl.int64)
    clear_il_i64 = tl.cast(clear_input_lengths, tl.int64)
    clear_mrope_i64 = tl.cast(clear_mrope_tokens, tl.int64)
    ids_clear_start_i64 = tl.cast(input_ids_clear_start, tl.int64)
    width_i64 = tl.cast(uniform_input_length, tl.int64)
    live_tokens = actual_bs_i64 * width_i64

    # Request-level buffers: [0, actual_bs) live, [actual_bs, clear_bs) padded/cleared.
    in_req = offs < clear_bs_i64
    in_live_req = offs < actual_bs_i64
    pool_idx = tl.load(req_pool_indices_ptr + offs, mask=in_live_req, other=0).to(
        tl.int64
    )
    cache_start = tl.load(valid_cache_lengths_ptr + pool_idx, mask=in_live_req, other=0)
    pad_seq_val = tl.where(
        offs < padded_bs_i64,
        tl.cast(uniform_input_length, cache_start.dtype),
        1,
    )
    seq_val = tl.where(
        in_live_req,
        cache_start + tl.cast(uniform_input_length, cache_start.dtype),
        pad_seq_val,
    )
    tl.store(seq_lens_out_ptr + offs, seq_val, mask=in_req)
    sw_val = tl.where(
        in_live_req, pool_idx, tl.cast(state_write_padding_slot, tl.int64)
    )
    tl.store(state_write_req_pool_indices_out_ptr + offs, sw_val, mask=in_req)

    # Graph padding slots in [actual_bs, padded_bs) and 0-tail in [padded_bs, clear_bs).
    # Disjoint from live indices [0, actual_bs) read below.
    in_pad_req = in_req & ~in_live_req
    rp_pad = tl.where(offs < padded_bs_i64, tl.cast(req_pool_padding_slot, tl.int64), 0)
    tl.store(req_pool_indices_ptr + offs, rp_pad, mask=in_pad_req)

    # input_lengths_buf: [0, actual_bs) = width, [actual_bs, clear_input_lengths) = 0.
    in_il = offs < clear_il_i64
    il_val = tl.where(in_live_req, uniform_input_length, 0)
    tl.store(input_lengths_out_ptr + offs, il_val, mask=in_il)

    # Token-level buffers: positions [0, live_tokens) live, [live_tokens, clear_tokens) = 0;
    # input_ids [input_ids_clear_start, clear_tokens) = 1.
    in_tok = offs < clear_tokens_i64
    tok_live = offs < live_tokens
    tok_row = offs // width_i64
    tok_col = offs - tok_row * width_i64
    safe_tok_row = tl.where(tok_live, tok_row, 0)
    t_pool = tl.load(req_pool_indices_ptr + safe_tok_row, mask=tok_live, other=0).to(
        tl.int64
    )
    t_start = tl.load(valid_cache_lengths_ptr + t_pool, mask=tok_live, other=0).to(
        tl.int64
    )
    pos_val = tl.where(tok_live, t_start + tok_col, 0)
    tl.store(positions_ptr + offs, pos_val, mask=in_tok)

    clear_id_mask = (offs >= ids_clear_start_i64) & in_tok
    tl.store(input_ids_ptr + offs, 1, mask=clear_id_mask)

    if mrope_positions_ptr is not None and mrope_position_deltas_ptr is not None:
        mrope_delta = tl.load(
            mrope_position_deltas_ptr + safe_tok_row, mask=tok_live, other=0
        ).to(tl.int64)
        mrope_val = tl.where(tok_live, pos_val + mrope_delta, 0)
        mrope_end = tl.maximum(clear_tokens_i64, clear_mrope_i64)
        mrope_mask = offs < mrope_end
        stride_i64 = tl.cast(mrope_row_stride, tl.int64)
        tl.store(mrope_positions_ptr + offs, mrope_val, mask=mrope_mask)
        tl.store(mrope_positions_ptr + stride_i64 + offs, mrope_val, mask=mrope_mask)
        tl.store(
            mrope_positions_ptr + 2 * stride_i64 + offs, mrope_val, mask=mrope_mask
        )
    elif mrope_positions_ptr is not None:
        if clear_mrope_i64 > live_tokens:
            mrope_mask = (offs >= live_tokens) & (offs < clear_mrope_i64)
            stride_i64 = tl.cast(mrope_row_stride, tl.int64)
            tl.store(mrope_positions_ptr + offs, 0, mask=mrope_mask)
            tl.store(mrope_positions_ptr + stride_i64 + offs, 0, mask=mrope_mask)
            tl.store(mrope_positions_ptr + 2 * stride_i64 + offs, 0, mask=mrope_mask)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def fused_decode_input_prep_padded(
    *,
    req_pool_indices: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    state_write_req_pool_indices: torch.Tensor,
    input_lengths: torch.Tensor,
    input_ids: torch.Tensor,
    mrope_positions: torch.Tensor,
    actual_bs: int,
    padded_bs: int,
    clear_bs: int,
    clear_tokens: int,
    clear_input_lengths: int,
    clear_mrope_tokens: int,
    input_ids_clear_start: int,
    uniform_input_length: int,
    req_pool_padding_slot: int,
    state_write_padding_slot: int,
    actual_bs_dev: torch.Tensor | None = None,
    mrope_position_deltas: torch.Tensor | None = None,
) -> None:
    """One launch for uniform decode input prep, padding scrub, and graph padding.

    When ``actual_bs_dev`` is supplied (a 1-element int32 device tensor), the
    kernel reads the live batch size from device memory instead of scalar
    ``actual_bs``. When ``mrope_position_deltas`` is supplied (a 1D int64
    device tensor of per-request deltas), the kernel populates all three rows
    of ``mrope_positions`` with ``pos + delta`` for live rows and zeros padded
    and tail rows in the same launch.
    """
    if not 0 <= actual_bs <= padded_bs:
        raise ValueError(
            f"Expected 0 <= actual_bs <= padded_bs, got {actual_bs}, {padded_bs}"
        )
    max_elems = max(clear_bs, clear_tokens, clear_input_lengths, clear_mrope_tokens)
    if max_elems == 0 or uniform_input_length <= 0:
        return
    if actual_bs_dev is not None:
        if (
            actual_bs_dev.dtype != torch.int32
            or actual_bs_dev.numel() != 1
            or actual_bs_dev.device != req_pool_indices.device
        ):
            raise ValueError(
                "actual_bs_dev must be a 1-element int32 tensor on req_pool_indices' device"
            )
        actual_bs_ptr = actual_bs_dev
        use_actual_bs_ptr = 1
    else:
        actual_bs_ptr = seq_lens
        use_actual_bs_ptr = 0
    if mrope_position_deltas is not None:
        if (
            mrope_position_deltas.ndim != 1
            or mrope_position_deltas.dtype != torch.int64
            or not mrope_position_deltas.is_contiguous()
            or mrope_position_deltas.device != req_pool_indices.device
        ):
            raise ValueError(
                "mrope_position_deltas must be a contiguous 1D int64 tensor "
                "on req_pool_indices' device"
            )
        if (
            mrope_positions.ndim != 2
            or mrope_positions.shape[0] != 3
            or mrope_positions.stride(1) != 1
        ):
            raise ValueError(
                "mrope_positions must have shape (3, N) with contiguous rows"
            )
    BLOCK_SIZE = 128
    grid = (triton.cdiv(max_elems, BLOCK_SIZE),)
    use_pdl = pdl_enabled() and req_pool_indices.is_cuda
    launch_kwargs = {"launch_pdl": True} if use_pdl else {}
    fused_decode_input_prep_padded_kernel[grid](
        req_pool_indices,
        valid_cache_lengths,
        positions,
        seq_lens,
        state_write_req_pool_indices,
        input_lengths,
        input_ids,
        mrope_positions,
        mrope_position_deltas,
        actual_bs_ptr,
        actual_bs,
        use_actual_bs_ptr,
        padded_bs,
        clear_bs,
        clear_tokens,
        clear_input_lengths,
        clear_mrope_tokens,
        input_ids_clear_start,
        uniform_input_length,
        req_pool_padding_slot,
        state_write_padding_slot,
        mrope_positions.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
        ENABLE_PDL=use_pdl,
        **launch_kwargs,
    )


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "width",
        "src_row_stride",
        "input_vocab_limit",
        "draft_vocab_limit",
        "padding_index",
        "pad_token_id",
    ],
    do_not_specialize_on_alignment=["out_ptr"],
)
def gather_decode_input_ids_kernel(
    future_input_map_ptr,  # [req_pool_size, width]
    req_pool_indices_ptr,  # [batch_size]
    out_ptr,  # [batch_size * width]
    batch_size,
    width,
    src_row_stride,
    input_vocab_limit,
    draft_vocab_limit,
    padding_index,
    pad_token_id,
    BLOCK_TOKENS: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Gather decode input IDs from ``future_input_map`` and clamp in one launch.

    Column 0 is clamped to ``[0, input_vocab_limit]``; draft columns (``col >= 1``)
    are clamped to ``[0, draft_vocab_limit]``. Rows whose slot equals
    ``padding_index`` (when non-negative) write ``pad_token_id`` without
    dereferencing ``future_input_map``.
    """
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0).to(tl.int64)
    width_i64 = tl.cast(width, tl.int64)
    total = tl.cast(batch_size, tl.int64) * width_i64
    offs = pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    mask = offs < total
    row = offs // width_i64
    col = offs - row * width_i64
    pool_idx = tl.load(req_pool_indices_ptr + row, mask=mask, other=0).to(tl.int64)
    pad_idx_i64 = tl.cast(padding_index, tl.int64)
    is_pad = (pad_idx_i64 >= 0) & (pool_idx == pad_idx_i64)
    safe_pool = tl.where(is_pad, 0, pool_idx)
    src_idx = safe_pool * tl.cast(src_row_stride, tl.int64) + col
    tok = tl.load(future_input_map_ptr + src_idx, mask=mask & ~is_pad, other=0)
    upper = tl.where(col == 0, input_vocab_limit, draft_vocab_limit).to(tok.dtype)
    tok = tl.minimum(tl.maximum(tok, 0), upper)
    tok = tl.where(is_pad, tl.cast(pad_token_id, tok.dtype), tok)
    tl.store(out_ptr + offs, tok, mask=mask)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def gather_decode_input_ids(
    future_input_map: torch.Tensor,  # [req_pool_size, width]
    req_pool_indices: torch.Tensor,  # [batch_size]
    out: torch.Tensor,  # [batch_size * width]
    *,
    input_vocab_size: int,
    vocab_size: int,
    padding_index: int | None = None,
    pad_token_id: int = 1,
) -> None:
    """Gather and clamp pure-decode input IDs in a single kernel launch."""
    batch_size = req_pool_indices.shape[0]
    width = future_input_map.shape[1]
    total_tokens = batch_size * width
    if total_tokens == 0:
        return
    if future_input_map.stride(1) != 1 or not out.is_contiguous():
        raise ValueError(
            "gather_decode_input_ids requires row-major future_input_map and contiguous out"
        )
    if out.numel() != total_tokens:
        raise ValueError(
            f"gather_decode_input_ids out numel mismatch: got {out.numel()}, "
            f"expected {total_tokens}"
        )
    input_vocab_limit = max(input_vocab_size - 1, 0)
    draft_vocab_limit = max(min(vocab_size, input_vocab_size) - 1, 0)
    pad_idx = -1 if padding_index is None else int(padding_index)
    BLOCK_TOKENS = 128
    grid = (triton.cdiv(total_tokens, BLOCK_TOKENS),)
    use_pdl = pdl_enabled() and out.is_cuda
    launch_kwargs = {"launch_pdl": True} if use_pdl else {}
    gather_decode_input_ids_kernel[grid](
        future_input_map,
        req_pool_indices,
        out,
        batch_size,
        width,
        future_input_map.stride(0),
        input_vocab_limit,
        draft_vocab_limit,
        pad_idx,
        int(pad_token_id),
        BLOCK_TOKENS=BLOCK_TOKENS,
        ENABLE_PDL=use_pdl,
        **launch_kwargs,
    )


@triton.jit(
    do_not_specialize=["num_groups", "batch_size", "cols"],
    do_not_specialize_on_alignment=["tables_ptr"],
)
def mask_stopped_state_tables_kernel(
    stopped_ptr,  # [req_pool_size] bool
    req_pool_indices_ptr,  # [batch_size] int64
    tables_ptr,  # [num_groups, batch_size, cols] contiguous int32
    num_groups,
    batch_size,
    cols,
    BLOCK_ELEMS: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Pad stopped requests' rows with ``-1`` across stacked state tables in one launch."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0).to(tl.int64)
    cols_i64 = tl.cast(cols, tl.int64)
    elems_per_group = tl.cast(batch_size, tl.int64) * cols_i64
    total = tl.cast(num_groups, tl.int64) * elems_per_group
    offs = pid * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)
    mask = offs < total
    in_group = offs % elems_per_group
    row = in_group // cols_i64
    pool_idx = tl.load(req_pool_indices_ptr + row, mask=mask, other=0).to(tl.int64)
    is_stopped = tl.load(stopped_ptr + pool_idx, mask=mask, other=0) != 0
    tl.store(
        tables_ptr + offs,
        tl.full([BLOCK_ELEMS], -1, dtype=tables_ptr.dtype.element_ty),
        mask=mask & is_stopped,
    )
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def mask_stopped_state_tables(
    stopped: torch.Tensor,  # [req_pool_size] bool
    req_pool_indices: torch.Tensor,  # [batch_size] int64
    stacked_tables: torch.Tensor,  # [num_groups, batch_size, cols] contiguous
) -> None:
    """In-place ``-1`` fill for stopped rows across stacked state block tables."""
    if stacked_tables.ndim != 3 or not stacked_tables.is_contiguous():
        raise ValueError(
            "mask_stopped_state_tables requires a contiguous 3D stacked view"
        )
    num_groups, batch_size, cols = stacked_tables.shape
    total = num_groups * batch_size * cols
    if total == 0:
        return
    if req_pool_indices.shape[0] != batch_size:
        raise ValueError(
            f"mask_stopped_state_tables batch mismatch: {req_pool_indices.shape[0]} vs {batch_size}"
        )
    BLOCK_ELEMS = 128
    grid = (triton.cdiv(total, BLOCK_ELEMS),)
    use_pdl = pdl_enabled() and stacked_tables.is_cuda
    launch_kwargs = {"launch_pdl": True} if use_pdl else {}
    mask_stopped_state_tables_kernel[grid](
        stopped,
        req_pool_indices,
        stacked_tables,
        num_groups,
        batch_size,
        cols,
        BLOCK_ELEMS=BLOCK_ELEMS,
        ENABLE_PDL=use_pdl,
        **launch_kwargs,
    )


@triton.jit(
    do_not_specialize=[
        "max_draft_prefix",
        "min_seq_len",
        "max_context_len",
        "page_table_stride",
        "max_pages",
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
    max_pages,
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
    # The draft step's own metadata (DraftStepTargets), when the caller fuses it.
    if decode_seq_lens_ptr is not None:
        clamped_end = tl.minimum(
            tl.maximum(block_end_len, min_seq_len), max_context_len
        )
        if request_lens_ptr is not None:
            tl.store(request_lens_ptr + req_idx, clamped_end)
        row = req_idx * draft_query_width
        tl.store(decode_seq_lens_ptr + row + offsets, clamped_end, mask=mask)
        slots = page_table_slots(
            page_table_ptr + req_idx * page_table_stride,
            positions,
            mask,
            max_pages,
            page_size,
        )
        tl.store(decode_locs_ptr + row + offsets, slots, mask=mask)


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
    step_targets: DraftStepTargets | None,
) -> None:
    """Advance the DFLASH block anchor in one launch: the committed prefix
    length (clamped to the draft table's capacity), the block-end length
    (prefix plus ``draft_query_width``), the anchor token, and the block's
    positions.

    With ``step_targets`` the same launch also writes the draft step's lengths
    and cache slots. Without it the draft router publishes them
    (``publish_draft_step_locations``).
    """
    batch_size = req_pool_indices.shape[0]
    if batch_size == 0:
        return
    if step_targets is None:
        target_args = dict(
            decode_seq_lens_ptr=None,
            request_lens_ptr=None,
            decode_locs_ptr=None,
            page_table_ptr=None,
            min_seq_len=0,
            max_context_len=0,
            page_table_stride=0,
            max_pages=0,
            page_size=1,
        )
    else:
        page_table = step_targets.page_table
        target_args = dict(
            decode_seq_lens_ptr=step_targets.decode_seq_lens,
            request_lens_ptr=step_targets.request_lens,
            decode_locs_ptr=step_targets.decode_locs,
            page_table_ptr=page_table,
            min_seq_len=step_targets.min_seq_len,
            max_context_len=step_targets.max_context_len,
            page_table_stride=page_table.stride(0),
            max_pages=page_table.shape[1],
            page_size=step_targets.page_size,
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
        verify_width=verify_width,
        draft_query_width=draft_query_width,
        max_draft_prefix=max_draft_prefix,
        block_ids_stride=block_ids.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
        **target_args,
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
