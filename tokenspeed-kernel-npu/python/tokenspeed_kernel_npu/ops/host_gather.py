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

"""Gather mapped host rows into their original query positions on Ascend."""

import torch
from tokenspeed_kernel_npu._triton import tl, triton
from tokenspeed_kernel_npu.host_memory import device_pointer


@triton.jit(do_not_specialize=["address", "count", "rows", "stride", "byte_stride"])
def _read_rows(
    address,
    ids,
    order,
    heads,
    out,
    count,
    rows,
    stride,
    byte_stride,
    WIDTH: tl.constexpr,
    DEDUP: tl.constexpr,
    R: tl.constexpr,
    B: tl.constexpr,
):
    pos = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    byte = tl.arange(0, B)
    live = pos < count
    row = tl.load(ids + pos, live, other=-1).to(tl.int64)
    if DEDUP:
        first = tl.load(heads + pos, live, other=-1)
        live = live & (first == pos)
        dest = tl.load(order + pos, live, other=0).to(tl.int64)
    else:
        dest = pos
    valid = live & (row >= 0) & (row < rows)
    table = tl.cast(address, tl.pointer_type(tl.uint8))
    value = tl.load(
        table + row[:, None] * stride + byte[None, :] * byte_stride,
        valid[:, None] & (byte[None, :] < WIDTH),
        other=0,
    )
    tl.store(
        out + dest[:, None] * WIDTH + byte[None, :],
        value,
        live[:, None] & (byte[None, :] < WIDTH),
    )


@triton.jit(do_not_specialize=["count"])
def _copy_duplicates(
    out, order, heads, count, WIDTH: tl.constexpr, R: tl.constexpr, B: tl.constexpr
):
    pos = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    byte = tl.arange(0, B)
    head = tl.load(heads + pos, pos < count, other=0).to(tl.int64)
    duplicate = (pos < count) & (head != pos)
    src = tl.load(order + head, duplicate, other=0).to(tl.int64)
    dst = tl.load(order + pos, duplicate, other=0).to(tl.int64)
    mask = duplicate[:, None] & (byte[None, :] < WIDTH)
    values = tl.load(out + src[:, None] * WIDTH + byte[None, :], mask, other=0)
    tl.store(out + dst[:, None] * WIDTH + byte[None, :], values, mask)


def triton_ascend_host_uint8_row_gather(table, indices, out):
    """Gather strided byte rows from a mapped host or NPU table.

    Each integer index addresses one row. Write into the caller's contiguous
    NPU output in index order, zero invalid rows, and return that output.
    """
    flat = indices.contiguous().view(-1)
    count, width = flat.numel(), table.size(1)
    if not out.is_contiguous() or out.device != indices.device:
        raise ValueError("host gather requires contiguous output on the query device")
    if not count or not width:
        return out
    if not table.size(0):
        return out.zero_()
    address = device_pointer(table) if table.device.type == "cpu" else table.data_ptr()
    # Fixed-size launches: duplicates read their representative from HBM in
    # a second pass. The host never needs the data-dependent unique count.
    dedup = count >= 32768
    order = heads = None
    if dedup:
        flat, order = flat.sort()
        heads = torch.searchsorted(flat, flat)
    grid = (triton.cdiv(count, 16),)
    block = triton.next_power_of_2(width)
    _read_rows[grid](
        address,
        flat,
        order,
        heads,
        out,
        count,
        table.size(0),
        *table.stride(),
        width,
        dedup,
        16,
        block,
    )
    if dedup:
        _copy_duplicates[grid](out, order, heads, count, width, 16, block)
    return out
