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

"""Advance every request's accepted frontier after a forward in one launch.

A step accepts ``input_lengths[i]`` tokens of an extend request and
``accept_lengths[i]`` of a decode request. That many tokens join the
request's valid cache. CUDA, ROCm and Ascend run one Triton kernel.
Other devices run the same arithmetic as tensor ops. Models that keep an
n-gram history commit it with the cache length in ``ngram.commit_ngram_inputs``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tokenspeed_kernel._triton import tl, triton

__all__ = ["FrontierNextInputs", "advance_accepted_frontier"]

_BLOCK = 128
_ASCEND_MAX_PROGRAMS = 65535


@dataclass(frozen=True)
class FrontierNextInputs:
    """Packed sampled outputs and the pool table that owns the next-round input."""

    emitted: torch.Tensor
    future_inputs: torch.Tensor
    prefill_outputs: int
    decode_requests: int
    decode_width: int


# The accepted lengths are a slice of the sampler's packed outputs, at an
# offset that follows its buffer sizes; one binary serves every layout.
@triton.jit(
    do_not_specialize=[
        "batch_size",
        "num_extends",
        "padding_index",
        "prefill_outputs",
        "decode_requests",
        "decode_width",
        "emitted_stride",
        "future_stride0",
        "future_stride1",
    ],
    do_not_specialize_on_alignment=[
        "input_lengths_ptr",
        "accept_lengths_ptr",
        "emitted_ptr",
        "future_inputs_ptr",
    ],
)
def _advance_accepted_frontier_kernel(
    req_pool_indices_ptr,
    input_lengths_ptr,
    accept_lengths_ptr,
    valid_cache_lengths_ptr,
    emitted_ptr,
    future_inputs_ptr,
    prefill_outputs,
    decode_requests,
    decode_width,
    emitted_stride,
    future_stride0,
    future_stride1,
    batch_size,
    num_extends,
    padding_index,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row_mask = rows < batch_size
    slots = tl.load(req_pool_indices_ptr + rows, mask=row_mask, other=padding_index).to(
        tl.int64
    )
    input_lengths = tl.load(input_lengths_ptr + rows, mask=row_mask, other=0).to(
        tl.int32
    )
    accept_lengths = tl.load(accept_lengths_ptr + rows, mask=row_mask, other=0).to(
        tl.int32
    )
    live = row_mask & (slots != padding_index)
    deltas = tl.where(rows < num_extends, input_lengths, accept_lengths)
    deltas = tl.where(live, deltas, 0)
    valid = tl.load(valid_cache_lengths_ptr + slots, mask=live, other=0)
    tl.store(valid_cache_lengths_ptr + slots, valid + deltas, mask=live)

    if emitted_ptr is not None:
        prefill = live & (rows < prefill_outputs)
        decode = live & (rows >= num_extends) & (rows < num_extends + decode_requests)
        decode_width_i64 = tl.cast(decode_width, tl.int64)
        source = tl.where(
            prefill,
            rows,
            tl.cast(prefill_outputs, tl.int64)
            + (rows - tl.cast(num_extends, tl.int64)) * decode_width_i64,
        )
        emitted_stride_i64 = tl.cast(emitted_stride, tl.int64)
        future_stride0_i64 = tl.cast(future_stride0, tl.int64)
        future_stride1_i64 = tl.cast(future_stride1, tl.int64)
        for col in range(decode_width):
            col_i64 = tl.cast(col, tl.int64)
            publish = decode | (prefill & (col == 0))
            next_token = tl.load(
                emitted_ptr + (source + col_i64) * emitted_stride_i64,
                mask=publish,
                other=0,
            ).to(future_inputs_ptr.dtype.element_ty)
            tl.store(
                future_inputs_ptr
                + slots * future_stride0_i64
                + col_i64 * future_stride1_i64,
                next_token,
                mask=publish,
            )


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "num_extends",
        "padding_index",
        "prefill_outputs",
        "decode_requests",
        "decode_width",
        "emitted_stride",
        "future_stride0",
        "future_stride1",
    ]
)
def _advance_accepted_frontier_ascend_kernel(
    req_pool_indices_ptr,
    input_lengths_ptr,
    accept_lengths_ptr,
    valid_cache_lengths_ptr,
    emitted_ptr,
    future_inputs_ptr,
    prefill_outputs,
    decode_requests,
    decode_width,
    emitted_stride,
    future_stride0,
    future_stride1,
    batch_size,
    num_extends,
    padding_index,
):
    for row in range(tl.program_id(0), batch_size, tl.num_programs(0)):
        row_i64 = tl.cast(row, tl.int64)
        slot = tl.load(req_pool_indices_ptr + row_i64).to(tl.int64)
        # A padding row, including an out-of-pool sentinel, has no cache
        # length to advance. Form the update address only for live rows.
        if slot != padding_index:
            if row < num_extends:
                delta = tl.load(input_lengths_ptr + row_i64).to(tl.int32)
            else:
                delta = tl.load(accept_lengths_ptr + row_i64).to(tl.int32)
            cache_ptr = valid_cache_lengths_ptr + slot
            tl.store(cache_ptr, tl.load(cache_ptr) + delta)
            if emitted_ptr is not None:
                emitted_stride_i64 = tl.cast(emitted_stride, tl.int64)
                future_stride0_i64 = tl.cast(future_stride0, tl.int64)
                future_stride1_i64 = tl.cast(future_stride1, tl.int64)
                if row < prefill_outputs:
                    tok = tl.load(emitted_ptr + row_i64 * emitted_stride_i64).to(
                        future_inputs_ptr.dtype.element_ty
                    )
                    tl.store(future_inputs_ptr + slot * future_stride0_i64, tok)
                elif row >= num_extends and row < num_extends + decode_requests:
                    base = tl.cast(prefill_outputs, tl.int64) + (
                        row_i64 - tl.cast(num_extends, tl.int64)
                    ) * tl.cast(decode_width, tl.int64)
                    for col in range(decode_width):
                        col_i64 = tl.cast(col, tl.int64)
                        tok = tl.load(
                            emitted_ptr + (base + col_i64) * emitted_stride_i64
                        ).to(future_inputs_ptr.dtype.element_ty)
                        tl.store(
                            future_inputs_ptr
                            + slot * future_stride0_i64
                            + col_i64 * future_stride1_i64,
                            tok,
                        )


def _advance_accepted_frontier_torch(
    req_pool_indices: torch.Tensor,
    input_lengths: torch.Tensor,
    accept_lengths: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    num_extends: int,
    padding_index: int,
    *,
    next_inputs: FrontierNextInputs | None = None,
) -> None:
    live = req_pool_indices != padding_index
    deltas = torch.cat([input_lengths[:num_extends], accept_lengths[num_extends:]])
    deltas = torch.where(live, deltas, 0).to(torch.int32)
    valid_cache_lengths.index_add_(0, req_pool_indices, deltas)
    if next_inputs is not None:
        complete = slice(0, next_inputs.prefill_outputs)
        if next_inputs.prefill_outputs:
            live_prefill = live[complete]
            next_inputs.future_inputs[req_pool_indices[complete][live_prefill], 0] = (
                next_inputs.emitted[complete][live_prefill].to(
                    next_inputs.future_inputs.dtype
                )
            )
        if next_inputs.decode_requests:
            decoded = slice(num_extends, num_extends + next_inputs.decode_requests)
            live_decode = live[decoded]
            values = next_inputs.emitted[next_inputs.prefill_outputs :].reshape(
                next_inputs.decode_requests, next_inputs.decode_width
            )
            next_inputs.future_inputs[
                req_pool_indices[decoded][live_decode], : next_inputs.decode_width
            ] = values[live_decode].to(next_inputs.future_inputs.dtype)


def advance_accepted_frontier(
    req_pool_indices: torch.Tensor,
    input_lengths: torch.Tensor,
    accept_lengths: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    num_extends: int,
    padding_index: int,
    *,
    next_inputs: FrontierNextInputs | None = None,
) -> None:
    """Add each request's accepted tokens to its cache length.

    Models with n-gram history commit it together with the cache length
    through ``ngram.commit_ngram_inputs`` instead. When ``next_inputs`` is
    provided (no speculative drafter), the kernel also scatters the emitted
    next-round token IDs into ``future_inputs`` in the same launch.

    Args:
        req_pool_indices: ``[batch]`` int64 state slot of every request;
            ``padding_index`` marks graph padding rows, which change nothing.
            Live slots must be distinct.
        input_lengths: ``[batch]`` integer input rows of every request.
        accept_lengths: ``[batch]`` integer accepted tokens of every decode
            request; extend requests accept all of their input rows.
        valid_cache_lengths: ``[pool]`` int32 cache lengths, advanced in place.
        num_extends: Leading requests that are extends.
        padding_index: Slot value of a padding row.
        next_inputs: Optional emitted outputs and destination ``future_input_map``
            to scatter into in the same launch; padding rows write nothing.

    Returns:
        None. ``valid_cache_lengths`` (and optionally ``next_inputs.future_inputs``)
        are updated in place.

    Raises:
        ValueError: A tensor is not the shape, dtype or layout the update
            indexes with.
    """
    batch_size = req_pool_indices.shape[0]
    if req_pool_indices.ndim != 1 or req_pool_indices.dtype != torch.int64:
        raise ValueError("req_pool_indices must be a 1D int64 tensor")
    for name, lengths in (
        ("input_lengths", input_lengths),
        ("accept_lengths", accept_lengths),
    ):
        if lengths.shape != (batch_size,) or lengths.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(f"{name} must be [{batch_size}] int32/int64")
    if valid_cache_lengths.ndim != 1 or valid_cache_lengths.dtype != torch.int32:
        raise ValueError("valid_cache_lengths must be a 1D int32 tensor")
    if not 0 <= num_extends <= batch_size:
        raise ValueError(f"num_extends {num_extends} exceeds the batch of {batch_size}")
    tensors = [req_pool_indices, input_lengths, accept_lengths, valid_cache_lengths]
    if not all(t.is_contiguous() for t in tensors):
        raise ValueError("advance_accepted_frontier needs contiguous tensors")
    if any(t.device != req_pool_indices.device for t in tensors):
        raise ValueError("advance_accepted_frontier needs colocated tensors")
    if next_inputs is not None:
        if not (
            0 <= next_inputs.prefill_outputs <= num_extends <= batch_size
            and 0 <= next_inputs.decode_requests <= batch_size - num_extends
            and next_inputs.future_inputs.ndim == 2
            and 1 <= next_inputs.decode_width <= next_inputs.future_inputs.shape[1]
            and next_inputs.emitted.ndim == 1
            and next_inputs.emitted.shape
            == (
                next_inputs.prefill_outputs
                + next_inputs.decode_requests * next_inputs.decode_width,
            )
            and next_inputs.emitted.device
            == next_inputs.future_inputs.device
            == req_pool_indices.device
        ):
            raise ValueError("invalid next-round output layout")
    if batch_size == 0:
        return
    if req_pool_indices.device.type == "npu":
        _advance_accepted_frontier_ascend_kernel[
            (min(batch_size, _ASCEND_MAX_PROGRAMS),)
        ](
            req_pool_indices,
            input_lengths,
            accept_lengths,
            valid_cache_lengths,
            None if next_inputs is None else next_inputs.emitted,
            None if next_inputs is None else next_inputs.future_inputs,
            0 if next_inputs is None else next_inputs.prefill_outputs,
            0 if next_inputs is None else next_inputs.decode_requests,
            0 if next_inputs is None else next_inputs.decode_width,
            0 if next_inputs is None else next_inputs.emitted.stride(0),
            0 if next_inputs is None else next_inputs.future_inputs.stride(0),
            0 if next_inputs is None else next_inputs.future_inputs.stride(1),
            batch_size,
            num_extends,
            padding_index,
        )
        return
    if req_pool_indices.device.type != "cuda":
        _advance_accepted_frontier_torch(
            req_pool_indices,
            input_lengths,
            accept_lengths,
            valid_cache_lengths,
            num_extends,
            padding_index,
            next_inputs=next_inputs,
        )
        return

    _advance_accepted_frontier_kernel[(triton.cdiv(batch_size, _BLOCK),)](
        req_pool_indices,
        input_lengths,
        accept_lengths,
        valid_cache_lengths,
        None if next_inputs is None else next_inputs.emitted,
        None if next_inputs is None else next_inputs.future_inputs,
        0 if next_inputs is None else next_inputs.prefill_outputs,
        0 if next_inputs is None else next_inputs.decode_requests,
        0 if next_inputs is None else next_inputs.decode_width,
        0 if next_inputs is None else next_inputs.emitted.stride(0),
        0 if next_inputs is None else next_inputs.future_inputs.stride(0),
        0 if next_inputs is None else next_inputs.future_inputs.stride(1),
        batch_size,
        num_extends,
        padding_index,
        BLOCK=_BLOCK,
        num_warps=4,
    )
