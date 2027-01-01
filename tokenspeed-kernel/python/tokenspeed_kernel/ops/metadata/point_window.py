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

"""Publish a deterministic draft and its recorded draws together."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import (
    dense_tensor_format,
    format_signature,
    format_signatures,
)


@triton.jit(
    do_not_specialize=[
        "batch",
        "src_stride",
        "dst_stride",
        "sample_stride",
        "vocab_size",
    ],
    do_not_specialize_on_alignment=["slots", "window"],
)
def _publish_point_window_kernel(
    slots,
    window,
    future,
    samples,
    ready,
    batch,
    src_stride,
    dst_stride,
    sample_stride,
    vocab_size,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    BOUND_ANCHOR: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row).to(tl.int64)
    # Graph padding is a run of identical sink slots. Give its last row
    # sole ownership of both copies, even if padded drafts differ.
    following = tl.load(slots + row + 1, mask=row + 1 < batch, other=-1)
    write = slot != following
    col = tl.arange(0, BLOCK)
    ids = tl.load(window + row * src_stride + col, mask=col < WIDTH, other=0)
    live = write & (col < WIDTH)
    anchor = ids
    if BOUND_ANCHOR:
        anchor = tl.where(col == 0, tl.minimum(tl.maximum(ids, 0), vocab_size - 1), ids)
    tl.store(future + slot * dst_stride + col, anchor, mask=live)
    tl.store(
        samples + slot * sample_stride + tl.maximum(col - 1, 0),
        ids,
        mask=live & (col > 0),
    )
    tl.store(ready + slot, 1, mask=write)


@register_kernel(
    "metadata",
    "publish_point_window",
    name="triton_publish_point_window",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures("slots", "dense", {torch.int32, torch.int64}),
    priority=Priority.PORTABLE,
)
def triton_publish_point_window(slots, window, future, samples, ready, vocab_size):
    batch, width = window.shape
    _publish_point_window_kernel[(batch,)](
        slots,
        window,
        future,
        samples,
        ready,
        batch,
        window.stride(0),
        future.stride(0),
        samples.stride(0),
        0 if vocab_size is None else vocab_size,
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
        BOUND_ANCHOR=vocab_size is not None,
        num_warps=1,
    )


def publish_point_window(
    slots: torch.Tensor,
    window: torch.Tensor,
    future: torch.Tensor,
    samples: torch.Tensor,
    ready: torch.Tensor,
    vocab_size: int | None = None,
) -> None:
    """Publish deterministic proposals on the caller's stream in place.

    Args:
        slots: Saved request indices. Live slots are unique and in range.
            Trailing graph padding may repeat the pool's sink slot.
        window: Int32 rows of one anchor followed by the fixed draft width.
        future: Pool of int32 windows for the next forward.
        samples: Independent int32 record of each slot's proposals, excluding
            its anchor. Invalid proposal ids must remain visible at handoff.
        ready: Boolean readiness flags for the same pool.
        vocab_size: When given, the published anchor is bounded to
            ``[0, vocab_size)``. The proposals stay unbounded.

    Returns:
        None. Consumers wait for the stream that wrote all three tables.
    """
    if slots.ndim != 1 or slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("slots must be a vector of int32 or int64 indices")
    if window.ndim != 2 or future.ndim != 2:
        raise ValueError("window and future must be matrices")
    pool, width = future.shape
    if (
        width < 2
        or window.shape != (slots.numel(), width)
        or samples.shape != (pool, width - 1)
        or ready.shape != (pool,)
    ):
        raise ValueError("inconsistent point proposal shapes")
    if ready.dtype != torch.bool or not ready.is_contiguous():
        raise ValueError("ready must be a contiguous bool vector")
    if any(t.device != slots.device for t in (window, future, samples, ready)):
        raise ValueError("point proposal tensors must share a device")
    if window.stride(1) != 1:
        window = window.contiguous()
    if any(
        t.dtype != torch.int32 or t.stride(1) != 1 for t in (window, future, samples)
    ):
        raise ValueError("point proposal rows must have contiguous int32 columns")
    if not slots.numel():
        return
    if not slots.is_cuda:
        samples[slots] = window[:, 1:]
        future[slots] = window
        if vocab_size is not None:
            future[slots, 0] = window[:, 0].clamp(0, vocab_size - 1)
        ready.index_fill_(0, slots.long(), True)
        return
    kernel = select_kernel(
        "metadata",
        "publish_point_window",
        format_signature(slots=dense_tensor_format(slots.dtype)),
    )
    kernel(slots.contiguous(), window, future, samples, ready, vocab_size)
