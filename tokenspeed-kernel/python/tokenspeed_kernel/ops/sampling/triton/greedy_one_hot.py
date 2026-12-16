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

"""One-hot target rows for greedy requests in one launch."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling.triton._pdl import (
    pdl_launch_options,
    wait_for_predecessor,
)
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

_MAX_BLOCK_SIZE = 4096


# Row strides and view offsets follow the caller's tensors; one binary per
# vocabulary serves every batch.
@triton.jit(
    do_not_specialize=["logits_stride", "out_stride"],
    do_not_specialize_on_alignment=[
        "logits",
        "top_ks",
        "out",
        "logits_stride",
        "out_stride",
    ],
)
def _greedy_one_hot(
    logits,
    top_ks,
    out,
    logits_stride,
    out_stride,
    vocab_size: tl.constexpr,
    block_size: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    wait_for_predecessor(enable_pdl)
    row = tl.program_id(0)
    if tl.load(top_ks + row) != 1:
        return
    logits_row = logits + row.to(tl.int64) * logits_stride
    out_row = out + row.to(tl.int64) * out_stride
    columns = tl.arange(0, block_size)
    # ``vocab_size`` marks a row without a non-NaN logit so far.
    best_index = tl.full((), vocab_size, tl.int32)
    best_value = tl.full((), float("-inf"), tl.float32)
    for start in range(0, vocab_size, block_size):
        offsets = start + columns
        values = tl.load(
            logits_row + offsets, mask=offsets < vocab_size, other=float("nan")
        ).to(tl.float32)
        valid = values == values
        block_max = tl.max(tl.where(valid, values, float("-inf")), axis=0)
        block_index = tl.min(
            tl.where(valid & (values == block_max), offsets, vocab_size), axis=0
        )
        # Blocks ascend, so a later block wins only with a strictly larger
        # value: ties keep the lowest index.
        better = (block_index < vocab_size) & (
            (best_index == vocab_size) | (block_max > best_value)
        )
        best_index = tl.where(better, block_index, best_index)
        best_value = tl.where(better, block_max, best_value)
    for start in range(0, vocab_size, block_size):
        offsets = start + columns
        tl.store(
            out_row + offsets,
            tl.where(offsets == best_index, 1.0, 0.0),
            mask=offsets < vocab_size,
        )


@register_kernel(
    "sampling",
    "greedy_one_hot",
    name="triton_greedy_one_hot",
    solution="triton",
    signatures=format_signatures(
        "logits", "dense", {torch.float16, torch.bfloat16, torch.float32}
    ),
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    priority=Priority.PERFORMANT,
)
def triton_greedy_one_hot(
    logits: torch.Tensor, top_ks: torch.Tensor, out: torch.Tensor
) -> None:
    """Write greedy rows of ``out`` one-hot; see ``sampling.greedy_one_hot``.

    One program per row: a row whose top-k is not 1 loads its top-k and
    exits, so a batch without greedy requests pays one launch.
    """
    rows, vocab = logits.shape
    if rows == 0:
        return
    enable_pdl, launch_options = pdl_launch_options()
    _greedy_one_hot[(rows,)](
        logits,
        top_ks,
        out,
        logits.stride(0),
        out.stride(0),
        vocab_size=vocab,
        block_size=min(_MAX_BLOCK_SIZE, triton.next_power_of_2(vocab)),
        enable_pdl=enable_pdl,
        **launch_options,
    )
