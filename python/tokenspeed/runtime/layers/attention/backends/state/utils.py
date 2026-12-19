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

"""Shared row geometry for recurrent and auxiliary state copies, and the
padding-row scrub of token-shaped prefill inputs."""

import torch

from tokenspeed.runtime.utils.triton import tl, triton


def row_stride_i32(tensor: torch.Tensor) -> int:
    """Return the physical state-row stride in int32 words for batched copies.

    Args:
        tensor: State rows with a nonempty leading dimension. Individual row
            payloads must be contiguous; padding between rows is allowed.

    Returns:
        The stride between rows in four-byte units, including padding.

    Raises:
        RuntimeError: A row payload is noncontiguous or the row stride is not
            aligned to four bytes.
    """
    if tensor[0].numel() and not tensor[0].is_contiguous():
        raise RuntimeError("batched verify state copy requires contiguous row payloads")
    stride_bytes = tensor.stride(0) * tensor.element_size()
    if stride_bytes % 4:
        raise RuntimeError("state row stride must be 4-byte aligned")
    return stride_bytes // 4


_ZERO_ROWS_BLOCK = 1024
# Tensors one launch scrubs: a layer scrubs its inputs (projection, a, b) and
# its q/k/v together.
_ZERO_ROWS_PER_LAUNCH = 3


@triton.jit
def _zero_row(ptr, row, row_stride, num_cols, BLOCK: tl.constexpr):
    # The row offset grows with the token count, so it is int64; offsets
    # inside a row stay int32.
    base = ptr + row.to(tl.int64) * row_stride
    for start in range(0, num_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        tl.store(
            base + cols,
            tl.zeros([BLOCK], dtype=ptr.dtype.element_ty),
            mask=cols < num_cols,
        )


# The grid is the row count and the live total is read on device, so neither
# compiles a variant. The bound is the last of a shape's boundaries: its
# address alignment follows the request count, so it stays out of the compile
# key. Row strides and widths are model widths, fixed per scrubbed input.
@triton.jit(do_not_specialize_on_alignment=["live_ptr"])
def _zero_rows_from_kernel(
    live_ptr,
    ptr0,
    row_stride0,
    num_cols0,
    ptr1,
    row_stride1,
    num_cols1,
    ptr2,
    row_stride2,
    num_cols2,
    NUM_TENSORS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per row: live rows only read the bound, so an unpadded
    # forward writes nothing.
    row = tl.program_id(0)
    if row >= tl.load(live_ptr):
        _zero_row(ptr0, row, row_stride0, num_cols0, BLOCK)
        if NUM_TENSORS > 1:
            _zero_row(ptr1, row, row_stride1, num_cols1, BLOCK)
        if NUM_TENSORS > 2:
            _zero_row(ptr2, row, row_stride2, num_cols2, BLOCK)


def zero_rows_from(live_total: torch.Tensor, *tensors: torch.Tensor | None) -> None:
    """Zero each tensor's rows from the device bound ``live_total[0]`` onward.

    A masked fill over the whole tensor would rewrite every live row too, for
    each scrubbed input of every layer; this touches the padding rows only,
    and scrubs up to ``_ZERO_ROWS_PER_LAUNCH`` tensors of one row count per
    launch. Host tensors and rows whose trailing dims are not contiguous keep
    the masked fill; ``None`` and empty tensors are skipped.
    """
    by_rows: dict[int, list[torch.Tensor]] = {}
    for tensor in tensors:
        if tensor is None or tensor.shape[0] == 0:
            continue
        rows = tensor.shape[0]
        if not tensor.is_cuda or (tensor.dim() > 1 and not tensor[0].is_contiguous()):
            index = torch.arange(rows, device=tensor.device)
            padding = (index >= live_total).view(-1, *([1] * (tensor.dim() - 1)))
            tensor.masked_fill_(padding, 0)
            continue
        by_rows.setdefault(rows, []).append(tensor)
    for rows, group in by_rows.items():
        for first in range(0, len(group), _ZERO_ROWS_PER_LAUNCH):
            launch = group[first : first + _ZERO_ROWS_PER_LAUNCH]
            # Unused slots repeat the first tensor; NUM_TENSORS skips them.
            args = []
            for tensor in launch + [launch[0]] * (_ZERO_ROWS_PER_LAUNCH - len(launch)):
                args += [tensor, tensor.stride(0), tensor.numel() // rows]
            _zero_rows_from_kernel[(rows,)](
                live_total,
                *args,
                NUM_TENSORS=len(launch),
                BLOCK=_ZERO_ROWS_BLOCK,
            )
