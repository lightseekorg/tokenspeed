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

"""Commit a drafter's next-step rows into the request pool in one launch.

A drafter proposes every request's next-step input row. The commit bounds
the row to the output vocabulary (a point proposal's draws stay unbounded,
so validation sees invalid IDs), writes it to the request's slot of the
pool's input map and, for a proposed row, records the draws and marks the
slot's candidates real. On CUDA (and ROCm) devices one Triton launch does
all of it; other devices run tensor ops.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton

__all__ = ["commit_drafted_rows"]


@triton.jit(
    do_not_specialize=["vocab_size"],
    do_not_specialize_on_alignment=["ids_ptr", "slots_ptr"],
)
def _commit_drafted_rows_kernel(
    ids_ptr,
    slots_ptr,
    rows_ptr,
    ready_ptr,
    samples_ptr,
    width,
    stride_ids,
    stride_rows,
    stride_samples,
    vocab_size,
    BLOCK: tl.constexpr,
    BOUND_DRAWS: tl.constexpr,
    MARK: tl.constexpr,
    RECORD: tl.constexpr,
):
    request = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    slot = tl.load(slots_ptr + request).to(tl.int64)
    ids = tl.load(ids_ptr + request * stride_ids + cols, mask=mask)
    bounded = tl.minimum(tl.maximum(ids, 0), vocab_size - 1)
    if not BOUND_DRAWS:
        bounded = tl.where(cols == 0, bounded, ids)
    tl.store(rows_ptr + slot * stride_rows + cols, bounded.to(tl.int32), mask=mask)
    if RECORD:
        tl.store(
            samples_ptr + slot * stride_samples + cols - 1,
            ids.to(tl.int32),
            mask=mask & (cols > 0),
        )
    if MARK:
        tl.store(ready_ptr + slot, True)


def commit_drafted_rows(
    ids: torch.Tensor,
    slots: torch.Tensor,
    rows: torch.Tensor,
    ready: torch.Tensor | None,
    samples: torch.Tensor | None,
    vocab_size: int,
    bound_draws: bool = True,
) -> None:
    """Write ``ids`` (``[n, width]`` integers) into ``rows`` (int32
    ``[slots, width]``) at ``slots`` (``[n]``), each bounded to
    ``[0, vocab_size)`` (only the first column unless ``bound_draws``). Where
    given, record the unbounded draws ``ids[:, 1:]`` into ``samples`` (int32
    ``[slots, width - 1]``) and set ``ready`` (bool ``[slots]``) there.
    Graph-safe."""
    if ids.ndim != 2 or rows.ndim != 2 or ids.shape[1] != rows.shape[1]:
        raise ValueError("drafted rows must be [n, width] for a [slots, width] map")
    if slots.shape != ids.shape[:1] or rows.dtype != torch.int32:
        raise ValueError("drafted rows need one slot a row and an int32 map")
    if ready is not None and ready.dtype != torch.bool:
        raise ValueError("drafted rows need a bool ready")
    if samples is not None and (
        samples.dtype != torch.int32
        or samples.ndim != 2
        or samples.shape[1] < ids.shape[1] - 1
        or samples.stride(1) != 1
    ):
        raise ValueError("drafted rows need int32 [slots, width - 1] samples")
    if not ids.is_cuda:
        bounded = ids.clamp(0, vocab_size - 1)
        if not bound_draws:
            bounded[:, 1:] = ids[:, 1:]
        rows[slots] = bounded.to(torch.int32)
        if samples is not None:
            samples[slots, : ids.shape[1] - 1] = ids[:, 1:].to(torch.int32)
        if ready is not None:
            ready.index_fill_(0, slots, True)
        return
    if ids.stride(1) != 1 or rows.stride(1) != 1:
        raise ValueError("drafted rows need unit column strides")
    if ids.shape[0]:
        _commit_drafted_rows_kernel[(ids.shape[0],)](
            ids,
            slots,
            rows,
            rows if ready is None else ready,
            rows if samples is None else samples,
            ids.shape[1],
            ids.stride(0),
            rows.stride(0),
            0 if samples is None else samples.stride(0),
            vocab_size,
            BLOCK=triton.next_power_of_2(ids.shape[1]),
            BOUND_DRAWS=bound_draws,
            MARK=ready is not None,
            RECORD=samples is not None,
            num_warps=1,
        )
