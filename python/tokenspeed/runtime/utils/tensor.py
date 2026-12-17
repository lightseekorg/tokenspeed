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

"""Tensor padding, row selection and packed host-to-device transfers."""

from __future__ import annotations

import torch


def prepare_padded_rows(
    inputs: torch.Tensor,
    rows: int,
    scratch: torch.Tensor,
    *,
    alignment_bytes: int,
) -> torch.Tensor:
    """Return contiguous rows, copying into caller-owned scratch when needed.

    Args:
        inputs: Two-dimensional tensor with at most ``rows`` rows.
        rows: Output row count; any extra rows are zero-filled.
        scratch: Contiguous storage with matching dtype/device, at least
            ``rows * inputs.shape[1]`` elements, and an aligned base address.
            Its shape is arbitrary. On the copy path it must not overlap inputs.
        alignment_bytes: Required positive byte alignment; 1 adds no restriction.

    Returns:
        Inputs themselves when already contiguous, aligned and the right size;
        otherwise a view into scratch, valid until that storage is reused.
        No new tensor storage is allocated. Callers allocate scratch before
        graph capture and finish consuming the result before reusing it.
    """
    if (
        inputs.shape[0] == rows
        and inputs.is_contiguous()
        and inputs.data_ptr() % alignment_bytes == 0
    ):
        return inputs
    width = inputs.shape[1]
    padded = scratch.view(-1)[: rows * width].view(rows, width)
    padded.zero_()
    padded[: inputs.shape[0]].copy_(inputs)
    return padded


def select_rows(values: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Return ``values[rows]``, the rows of a tensor of two or more dimensions.

    Args:
        values: Tensor whose leading dimension is indexed.
        rows: One-dimensional integer row ids on the same device.

    Returns:
        A new contiguous tensor equal to ``values.index_select(0, rows)``.

    This is advanced indexing on purpose. Below 17 indices the GPU
    ``index_select`` copies the rows one after the other inside every thread,
    so a decode step that keeps one row per request pays for each request in
    turn (MI350X, CUDA graph replay: 4.6 us for 8 rows and 6.9 us for 16,
    against 1.9 us for either here). From 17 indices on both cost the same.
    """
    return values[rows]


def upload_packed(
    parts: tuple[torch.Tensor, ...], device: torch.device | str
) -> tuple[torch.Tensor, ...]:
    """Upload CPU metadata once and return views in the input order.

    Args:
        parts: Dense CPU tensors, including scalars, empty tensors and
            noncontiguous views. Their values, shapes and dtypes are preserved;
            their strides are not. An empty tuple produces an empty tuple.
        device: Destination for the shared storage. CUDA transfers use pinned
            host memory and are asynchronous on the current stream.

    Returns:
        Contiguous typed views over one shared allocation, independent of the
        inputs. Byte offsets are aligned to each view's element size.

    A fresh host buffer per call keeps overlapping forwards independent. As in
    InputBuffers._bulk_pinned, PyTorch's pinned allocator fences reuse until
    the asynchronous copy finishes; staging must never be a persistent buffer.
    """
    if not parts:
        return ()
    if any(part.device.type != "cpu" for part in parts):
        raise ValueError("upload_packed requires CPU tensors")
    device = torch.device(device)
    offsets = []
    total_bytes = 0
    for part in parts:
        alignment = part.element_size()
        total_bytes = (total_bytes + alignment - 1) // alignment * alignment
        offsets.append(total_bytes)
        total_bytes += part.numel() * alignment
    host = torch.empty(
        total_bytes, dtype=torch.uint8, pin_memory=device.type in ("cuda", "npu")
    )
    for part, offset in zip(parts, offsets):
        data = part.reshape(-1).view(torch.uint8)
        host[offset : offset + data.numel()].copy_(data)
    uploaded = host.to(device=device, non_blocking=True)
    return tuple(
        uploaded[offset : offset + part.numel() * part.element_size()]
        .view(part.dtype)
        .view(part.shape)
        for part, offset in zip(parts, offsets)
    )
