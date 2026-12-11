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

"""Pad the stopped requests' rows of a batch's block tables in one launch.

A decode forward dispatched behind the round that ended its request must
leave the request's state as that round found it. Its rows of the state
groups' block tables are therefore set to -1, the padding row every state
kernel skips. On CUDA (and ROCm) devices one Triton launch reads each
request's stopped flag and pads its row in every table of the stack; other
devices run the same fill as tensor ops.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton

__all__ = ["pad_stopped_table_rows"]

_BLOCK = 128


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "tables",
        "columns",
        "stride_table",
        "stride_row",
    ]
)
def _pad_stopped_table_rows_kernel(
    stopped_ptr,
    req_pool_indices_ptr,
    tables_ptr,
    batch_size,
    tables,
    columns,
    stride_table,
    stride_row,
    BLOCK: tl.constexpr,
):
    requests = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = requests < batch_size
    slots = tl.load(req_pool_indices_ptr + requests, mask=live, other=0)
    stopped = live & (tl.load(stopped_ptr + slots, mask=live, other=0) != 0)
    rows = tables_ptr + requests.to(tl.int64) * stride_row
    padding = tl.full((BLOCK,), -1, tables_ptr.dtype.element_ty)
    for table in range(0, tables):
        for column in range(0, columns):
            tl.store(rows + column, padding, mask=stopped)
        rows += stride_table


def pad_stopped_table_rows(
    stopped: torch.Tensor,
    req_pool_indices: torch.Tensor,
    tables: torch.Tensor,
) -> None:
    """Set the rows of stopped requests to -1 in every table, in place.

    Args:
        stopped: ``[pool]`` bool, whether each slot's request has stopped.
        req_pool_indices: ``[batch]`` contiguous int64 slot of every request.
        tables: ``[tables, batch, columns]`` integer block tables with dense
            columns; row ``r`` of every table belongs to request ``r``.

    Raises:
        ValueError: A tensor is not the shape, dtype or layout the launch
            indexes with.
    """
    if stopped.ndim != 1 or stopped.dtype != torch.bool:
        raise ValueError("stopped must be a 1D bool tensor")
    if (
        req_pool_indices.ndim != 1
        or req_pool_indices.dtype != torch.int64
        or not req_pool_indices.is_contiguous()
    ):
        raise ValueError("req_pool_indices must be a contiguous 1D int64 tensor")
    batch_size = req_pool_indices.shape[0]
    if (
        tables.ndim != 3
        or tables.shape[1] != batch_size
        or tables.dtype not in (torch.int32, torch.int64)
        or (tables.shape[2] > 1 and tables.stride(2) != 1)
    ):
        raise ValueError(
            f"tables must be int32/int64 [tables, {batch_size}, columns] with dense columns"
        )
    if any(t.device != tables.device for t in (stopped, req_pool_indices)):
        raise ValueError("pad_stopped_table_rows needs colocated tensors")
    if tables.numel() == 0:
        return
    if tables.device.type != "cuda":
        rows = stopped.index_select(0, req_pool_indices)[None, :, None]
        tables.masked_fill_(rows, -1)
        return
    _pad_stopped_table_rows_kernel[(triton.cdiv(batch_size, _BLOCK),)](
        stopped,
        req_pool_indices,
        tables,
        batch_size,
        tables.shape[0],
        tables.shape[2],
        tables.stride(0),
        tables.stride(1),
        BLOCK=_BLOCK,
        num_warps=1,
    )
