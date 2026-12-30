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


"""Read request windows and bound every token before the embedding gather."""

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
    do_not_specialize=["stride", "width", "anchor_max", "draft_max"],
    do_not_specialize_on_alignment=[
        "slots",
        "future",
        "output",
        "stride",
        "width",
        "anchor_max",
        "draft_max",
    ],
)
def _load_decode_window_kernel(
    slots, future, output, stride, width, anchor_max, draft_max, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row).to(tl.int64)
    for start in range(0, width, BLOCK):
        col = start + tl.arange(0, BLOCK)
        ids = tl.load(future + slot * stride + col, mask=col < width, other=0)
        limit = tl.where(col == 0, anchor_max, draft_max)
        tl.store(
            output + row * width + col,
            tl.minimum(tl.maximum(ids, 0), limit),
            mask=col < width,
        )


@register_kernel(
    "metadata",
    "load_decode_window",
    name="triton_load_decode_window",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures("slots", "dense", {torch.int32, torch.int64}),
    priority=Priority.PORTABLE,
)
def triton_load_decode_window(slots, future, output, anchor_max, draft_max):
    _load_decode_window_kernel[(slots.numel(),)](
        slots,
        future,
        output,
        future.stride(0),
        future.shape[1],
        anchor_max,
        draft_max,
        BLOCK=64,
        num_warps=1,
    )


def load_decode_window(
    slots: torch.Tensor,
    future: torch.Tensor,
    output: torch.Tensor,
    *,
    input_vocab_size: int,
    vocab_size: int,
) -> None:
    """Read published IDs in the new request order without changing the pool.

    Args:
        slots: Contiguous vector of valid pool indices in execution order.
        future: Pool of int32 anchor and candidate IDs with unit column stride.
        output: Contiguous int32 destination with one row per request.
        input_vocab_size: Number of valid embedding IDs, including input-only IDs.
        vocab_size: Number of valid output IDs. Candidates must index both tables.

    Returns:
        None. Each output row contains the bounded IDs for the selected slot.
    """
    if (
        slots.ndim != 1
        or slots.dtype not in (torch.int32, torch.int64)
        or not slots.is_contiguous()
    ):
        raise ValueError("slots must be a contiguous vector of integer indices")
    if (
        future.ndim != 2
        or future.shape[1] < 1
        or future.stride(1) != 1
        or output.shape != (slots.numel(), future.shape[1])
        or not output.is_contiguous()
        or future.dtype != torch.int32
        or output.dtype != torch.int32
    ):
        raise ValueError("expected matching int32 windows and dense output rows")
    if future.device != slots.device or output.device != slots.device:
        raise ValueError("decode window tensors must share a device")
    if min(input_vocab_size, vocab_size) < 1:
        raise ValueError("vocabularies must be nonempty")
    if not slots.numel():
        return
    anchor_max = input_vocab_size - 1
    draft_max = min(input_vocab_size, vocab_size) - 1
    if not slots.is_cuda:
        torch.index_select(future, 0, slots, out=output)
        output.clamp_(0, anchor_max)
        if draft_max < anchor_max:
            output[:, 1:].clamp_max_(draft_max)
        return
    kernel = select_kernel(
        "metadata",
        "load_decode_window",
        format_signature(slots=dense_tensor_format(slots.dtype)),
    )
    kernel(slots, future, output, anchor_max, draft_max)
