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

"""Start a hidden-state drafter's round from the target's verify in one launch.

After a target forward every request continues from its last verified token:
an extend request from its one sampled row, a decode request from row
``accepted - 1`` of its ``rows_per_request`` verify rows. The drafter needs
three things per request before its first step: that token (repeated across
the next verify window), the accepted cache length the draft attends over,
and, for a decode request, the input row its first step keeps. On CUDA (and
ROCm) devices one Triton launch writes all three; other devices run the same
integer arithmetic as tensor ops.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton

__all__ = ["prepare_draft_round"]

_BLOCK = 128


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "num_extends",
        "rows_per_request",
        "num_prefill_rows",
        "window",
        "stride_window",
    ]
)
def _prepare_draft_round_kernel(
    verified_ids_ptr,
    accept_lengths_ptr,
    req_pool_indices_ptr,
    valid_cache_lengths_ptr,
    seq_lens_ptr,
    next_tokens_ptr,
    frontier_ptr,
    gather_ids_ptr,
    batch_size,
    num_extends,
    rows_per_request,
    num_prefill_rows,
    window,
    stride_window,
    BLOCK: tl.constexpr,
):
    requests = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = requests < batch_size
    decode = live & (requests >= num_extends)
    accepted = tl.load(accept_lengths_ptr + requests, mask=decode, other=1).to(tl.int64)
    # A request that accepted nothing had stopped: it continues from one row.
    accepted = tl.maximum(accepted, 1)
    # A decode request's last accepted row among the decode requests' rows.
    decode_index = (requests - num_extends).to(tl.int64)
    last_row = decode_index * rows_per_request - 1 + accepted
    source = tl.where(decode, num_extends + last_row, requests.to(tl.int64))
    token = tl.load(verified_ids_ptr + source, mask=live, other=0).to(tl.int32)
    slots = tl.load(req_pool_indices_ptr + requests, mask=decode, other=0)
    cached = tl.load(valid_cache_lengths_ptr + slots, mask=decode, other=0).to(tl.int64)
    lengths = tl.load(seq_lens_ptr + requests, mask=live, other=0).to(tl.int64)
    tl.store(
        frontier_ptr + requests,
        tl.where(decode, cached + accepted, lengths).to(frontier_ptr.dtype.element_ty),
        mask=live,
    )
    tl.store(gather_ids_ptr + decode_index, num_prefill_rows + last_row, mask=decode)
    window_rows = next_tokens_ptr + requests.to(tl.int64) * stride_window
    for column in range(0, window):
        tl.store(window_rows + column, token, mask=live)


def _prepare_draft_round_torch(
    verified_ids: torch.Tensor,
    accept_lengths: torch.Tensor,
    req_pool_indices: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    seq_lens: torch.Tensor,
    num_extends: int,
    rows_per_request: int,
    num_prefill_rows: int,
    next_tokens: torch.Tensor,
    frontier: torch.Tensor,
    decode_gather_ids: torch.Tensor,
) -> None:
    batch_size = seq_lens.shape[0]
    frontier.copy_(seq_lens)
    next_tokens[:num_extends] = verified_ids[:num_extends, None]
    if batch_size == num_extends:
        return
    accepted = accept_lengths[num_extends:].to(torch.int64).clamp(min=1)
    last_rows = (
        torch.arange(batch_size - num_extends, device=seq_lens.device)
        * rows_per_request
        - 1
        + accepted
    )
    next_tokens[num_extends:] = verified_ids.index_select(0, last_rows + num_extends)[
        :, None
    ]
    frontier[num_extends:] = (
        valid_cache_lengths.index_select(0, req_pool_indices[num_extends:]) + accepted
    )
    decode_gather_ids.copy_(last_rows + num_prefill_rows)


def prepare_draft_round(
    verified_ids: torch.Tensor,
    accept_lengths: torch.Tensor,
    req_pool_indices: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    num_extends: int,
    rows_per_request: int,
    num_prefill_rows: int,
    window: int,
    next_tokens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each request's last verified token, accepted length and kept input row.

    The first ``num_extends`` requests are extends with one verified row
    each; decode request ``d`` (request ``num_extends + d``) owns the
    ``rows_per_request`` verified rows after them and accepts
    ``accept_lengths`` of these, so it continues from its row
    ``d * rows_per_request - 1 + accepted``.

    Args:
        verified_ids: ``[num_extends + decodes * rows_per_request]`` integer
            verified tokens.
        accept_lengths: ``[batch]`` integer accepted rows of every decode
            request, at most ``rows_per_request``; a request that accepted
            none (it had stopped) continues as if it had accepted one, so
            its indices stay in its rows. Extend entries are unused.
        req_pool_indices: ``[batch]`` int64 state slot of every request.
        valid_cache_lengths: ``[pool]`` int32 cache lengths before this
            forward's accepted tokens joined them.
        seq_lens: ``[batch]`` integer lengths the target attended over; an
            extend request's accepted length.
        num_extends: Leading requests that are extends.
        rows_per_request: Verified rows of a decode request.
        num_prefill_rows: Input rows ahead of the decode requests' rows in
            the draft's first step.
        window: Columns of the next verify window.
        next_tokens_out: Optional ``[batch, window]`` int32 destination with
            dense columns; a new tensor when omitted.

    Returns:
        ``[batch, window]`` int32 next verify window with every column the
        request's last verified token (``next_tokens_out`` when given);
        ``[batch]`` accepted lengths in ``seq_lens``' dtype (the extend
        requests' ``seq_lens``, ``valid_cache_lengths`` plus the accepted
        rows, at least one, of the decode requests); and
        ``[batch - num_extends]`` int64 input rows the decode requests keep
        in the draft's first step (``num_prefill_rows`` plus the request's
        last accepted row).

    Raises:
        ValueError: A tensor is not the shape, dtype or layout the launch
            indexes with.
    """
    batch_size = seq_lens.shape[0]
    if not 0 <= num_extends <= batch_size:
        raise ValueError(f"num_extends {num_extends} exceeds the batch of {batch_size}")
    num_decodes = batch_size - num_extends
    if rows_per_request < 1 or window < 1:
        raise ValueError("rows_per_request and window must be positive")
    if verified_ids.ndim != 1 or verified_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("verified_ids must be a 1D int32/int64 tensor")
    if verified_ids.shape[0] < num_extends + num_decodes * rows_per_request:
        raise ValueError("verified_ids are shorter than the requests' rows")
    for name, lengths in (("accept_lengths", accept_lengths), ("seq_lens", seq_lens)):
        if lengths.shape != (batch_size,) or lengths.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(f"{name} must be [{batch_size}] int32/int64")
    if req_pool_indices.shape != (batch_size,) or req_pool_indices.dtype != torch.int64:
        raise ValueError(f"req_pool_indices must be [{batch_size}] int64")
    if valid_cache_lengths.ndim != 1 or valid_cache_lengths.dtype != torch.int32:
        raise ValueError("valid_cache_lengths must be a 1D int32 tensor")
    device = seq_lens.device
    if next_tokens_out is None:
        next_tokens = torch.empty(
            (batch_size, window), dtype=torch.int32, device=device
        )
    elif (
        next_tokens_out.shape != (batch_size, window)
        or next_tokens_out.dtype != torch.int32
        or next_tokens_out.stride(1) != 1
    ):
        raise ValueError(
            f"next_tokens_out must be int32 [{batch_size}, {window}] with dense columns"
        )
    else:
        next_tokens = next_tokens_out
    tensors = [
        verified_ids,
        accept_lengths,
        req_pool_indices,
        valid_cache_lengths,
        seq_lens,
    ]
    if not all(t.is_contiguous() for t in tensors):
        raise ValueError("prepare_draft_round needs contiguous inputs")
    if any(t.device != device for t in (*tensors, next_tokens)):
        raise ValueError("prepare_draft_round needs colocated tensors")
    frontier = torch.empty((batch_size,), dtype=seq_lens.dtype, device=device)
    decode_gather_ids = torch.empty((num_decodes,), dtype=torch.int64, device=device)
    if batch_size == 0:
        return next_tokens, frontier, decode_gather_ids
    if device.type != "cuda":
        _prepare_draft_round_torch(
            verified_ids,
            accept_lengths,
            req_pool_indices,
            valid_cache_lengths,
            seq_lens,
            num_extends,
            rows_per_request,
            num_prefill_rows,
            next_tokens,
            frontier,
            decode_gather_ids,
        )
        return next_tokens, frontier, decode_gather_ids
    _prepare_draft_round_kernel[(triton.cdiv(batch_size, _BLOCK),)](
        verified_ids,
        accept_lengths,
        req_pool_indices,
        valid_cache_lengths,
        seq_lens,
        next_tokens,
        frontier,
        decode_gather_ids,
        batch_size,
        num_extends,
        rows_per_request,
        num_prefill_rows,
        window,
        next_tokens.stride(0),
        BLOCK=_BLOCK,
        num_warps=1,
    )
    return next_tokens, frontier, decode_gather_ids
