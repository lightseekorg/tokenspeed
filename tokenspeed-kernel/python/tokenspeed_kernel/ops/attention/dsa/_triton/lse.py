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

"""Mask the log-sum-exp rows of empty sparse-attention rows."""

import torch
from tokenspeed_kernel._triton import tl, triton


# A mixed round passes its decode rows' lengths as a slice at any offset.
@triton.jit(
    do_not_specialize=["rows", "row_stride"], do_not_specialize_on_alignment=["lengths"]
)
def _mask_empty_lse_rows(
    lse,
    row_stride,
    lengths,
    out,
    rows,
    HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    heads = tl.arange(0, BLOCK)
    live = tl.load(lengths + row) > 0
    values = tl.load(lse + row * row_stride + heads, heads < HEADS)
    tl.store(
        out + row * HEADS + heads,
        tl.where(live, values, -float("inf")),
        heads < HEADS,
    )


def mask_empty_lse_rows(
    lse: torch.Tensor, lengths: torch.Tensor, heads: int
) -> torch.Tensor:
    """The leading ``heads`` columns of ``lse``, -inf on every row whose length is 0.

    One launch for the slice, the mask and the contiguous copy.

    Args:
        lse: FP32 ``[rows, width]`` log-sum-exps, unit inner stride, ``width >= heads``.
        lengths: Int32 ``[rows]`` selected keys per row.
        heads: Leading columns to keep.

    Returns:
        A new contiguous FP32 ``[rows, heads]`` tensor.
    """
    rows = lse.shape[0]
    out = torch.empty((rows, heads), dtype=torch.float32, device=lse.device)
    if rows:
        _mask_empty_lse_rows[(rows,)](
            lse,
            lse.stride(0),
            lengths,
            out,
            rows,
            HEADS=heads,
            BLOCK=triton.next_power_of_2(heads),
        )
    return out
