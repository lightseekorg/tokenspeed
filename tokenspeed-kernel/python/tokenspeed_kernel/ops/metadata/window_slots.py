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

"""Map each query row's causal window to cache slots in one launch.

A sliding-window read through a sparse decode core takes explicit slots: row
``r`` ending at logical length ``n`` reads tokens ``[n - window, n)`` through
its request's page table. On NVIDIA and AMD GPUs one Triton launch writes
the slots and their counts. Other devices use equivalent tensor operations.
"""

from __future__ import annotations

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

__all__ = ["causal_window_slots"]

_SIGNATURES = format_signatures("lengths", "dense", {torch.int32, torch.int64})


# Row counts, the verify width and the table's stride are runtime values: every
# batch shares one binary, and one more serves explicit row requests.
@triton.jit(
    do_not_specialize=["k", "table_stride"],
    do_not_specialize_on_alignment=[
        "table_ptr",
        "lengths_ptr",
        "row_requests_ptr",
        "slots_ptr",
        "counts_ptr",
    ],
)
def _causal_window_slots_kernel(
    table_ptr,
    lengths_ptr,
    row_requests_ptr,
    slots_ptr,
    counts_ptr,
    k,
    table_stride,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    source = row // k
    if row_requests_ptr is not None:
        request = tl.load(row_requests_ptr + row)
    else:
        request = source
    length = tl.load(lengths_ptr + source).to(tl.int32)
    end = tl.maximum(length + (row - source * k) - (k - 1), 1)
    count = tl.minimum(end, WINDOW)
    offset = tl.arange(0, WIDTH)
    live = offset < count
    # Dead lanes keep column 0, a valid address.
    column = tl.where(live, end - count + offset, 0)
    table = table_ptr + request.to(tl.int64) * table_stride
    page = tl.load(table + column // PAGE, mask=live, other=0)
    slot = tl.where(live, page * PAGE + column % PAGE, -1)
    tl.store(slots_ptr + row.to(tl.int64) * WIDTH + offset, slot)
    tl.store(counts_ptr + row, count)


def causal_window_slots(
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    *,
    k: int,
    row_requests: torch.Tensor | None,
    page_size: int,
    window: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return every query row's window as cache slots, valid entries first.

    Row ``r * k + t`` ends at ``max(lengths[r] - (k - 1 - t), 1)`` tokens and
    reads the last ``window`` of them.

    The caller supplies in-range request IDs and sufficient pages for each
    length. Token counts and physical slot IDs must fit in signed int32.

    Args:
        page_table: int32 ``[requests, pages]`` page ids, rows of any stride.
        lengths: Dense int32 or int64 ``[entries]`` token counts, each
            including the entry's last query row.
        k: Query rows per entry of ``lengths``.
        row_requests: Dense int32 ``[entries * k]`` page-table row of each
            query row, or None when entry ``r`` reads row ``r``.
        page_size: Tokens per page.
        window: Tokens a row reads at most.
        width: Slot columns per row, a power of two of at least ``window``.

    Returns:
        int32 ``[entries * k, width]`` slots, -1 past each row's window, and
        int32 ``[entries * k]`` valid counts.

    Raises:
        ValueError: A tensor or size is not what the launch indexes with.
    """
    entries = lengths.numel()
    rows = entries * k
    if k < 1 or page_size < 1:
        raise ValueError(f"k and page_size must be positive, got {k}, {page_size}")
    if not 1 <= window <= width or width & (width - 1):
        raise ValueError(f"width {width} must be a power of two >= window {window}")
    if (
        page_table.dim() != 2
        or page_table.dtype != torch.int32
        or page_table.stride(1) != 1
    ):
        raise ValueError("page_table must be int32 [requests, pages], dense pages")
    if (
        lengths.dim() != 1
        or lengths.dtype not in (torch.int32, torch.int64)
        or not lengths.is_contiguous()
    ):
        raise ValueError("lengths must be dense int32/int64 [entries]")
    if row_requests is None:
        if entries > page_table.shape[0]:
            raise ValueError(f"{entries} entries exceed {page_table.shape[0]} requests")
    elif (
        row_requests.shape != (rows,)
        or row_requests.dtype != torch.int32
        or not row_requests.is_contiguous()
    ):
        raise ValueError(f"row_requests must be dense int32 [{rows}]")
    tensors = [page_table] + ([] if row_requests is None else [row_requests])
    if any(t.device != lengths.device for t in tensors):
        raise ValueError("causal_window_slots needs colocated tensors")
    kernel = select_kernel(
        "metadata",
        "causal_window_slots",
        format_signature(lengths=dense_tensor_format(lengths.dtype)),
        solution=None if lengths.is_cuda else "torch",
    )
    return kernel(page_table, lengths, k, row_requests, page_size, window, width)


@register_kernel(
    "metadata",
    "causal_window_slots",
    name="triton_causal_window_slots",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=_SIGNATURES,
    priority=Priority.PERFORMANT,
)
def triton_causal_window_slots(
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    k: int,
    row_requests: torch.Tensor | None,
    page_size: int,
    window: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = lengths.numel() * k
    slots = torch.empty((rows, width), dtype=torch.int32, device=lengths.device)
    counts = torch.empty(rows, dtype=torch.int32, device=lengths.device)
    if rows:
        _causal_window_slots_kernel[(rows,)](
            page_table,
            lengths,
            row_requests,
            slots,
            counts,
            k,
            page_table.stride(0),
            PAGE=page_size,
            WINDOW=window,
            WIDTH=width,
            num_warps=4,
        )
    return slots, counts


@register_kernel(
    "metadata",
    "causal_window_slots",
    name="torch_causal_window_slots",
    solution="torch",
    signatures=_SIGNATURES,
    priority=Priority.PORTABLE,
)
def torch_causal_window_slots(
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    k: int,
    row_requests: torch.Tensor | None,
    page_size: int,
    window: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The Triton kernel in tensor ops."""
    row = torch.arange(lengths.numel() * k, device=lengths.device)
    requests = row // k if row_requests is None else row_requests.long()
    ends = (lengths.long()[row // k] + row % k - (k - 1)).clamp_min(1)
    counts = ends.clamp_max(window)
    offsets = torch.arange(width, device=lengths.device)
    live = offsets < counts[:, None]
    columns = torch.where(live, (ends - counts)[:, None] + offsets, 0)
    pages = page_table[requests[:, None], columns // page_size]
    slots = (pages * page_size + columns % page_size).masked_fill(~live, -1)
    return slots.to(torch.int32), counts.to(torch.int32)
