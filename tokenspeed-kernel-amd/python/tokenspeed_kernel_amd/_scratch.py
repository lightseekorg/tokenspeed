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

"""Cache per-stream scratch and per-device constants.

Per-stream scratch holds data such as split-K partials; a per-device constant
is data such as a zero row.

An eager launch on a stream takes that stream's scratch buffer for its key:
launches on one stream are ordered, so they can share it, while different
streams must not (their producer and reducer kernels run concurrently). A
launch under HIP/CUDA graph capture allocates its scratch from the graph's own
memory pool instead and is never cached.

Scratch that must start filled, such as zeroed arrival counters, is the
exception (:func:`warmed_stream_scratch`): a capture reuses the buffer an
earlier eager launch on its stream made, so the graph carries no fill.

A device constant is never written after its first fill, so all streams and
graphs share one buffer per device and key (:func:`device_constant`). A
capture reuses the constant an earlier eager launch made; only a capture that
comes first gets an uncached one from the graph's pool.

The cached buffers outlive the launches that ask for them, so they are
allocated inside the scope a runtime registers with
:func:`set_scratch_region` (``tokenspeed_kernel.workspace`` forwards the region
it is given), one that keeps their storage mapped and addressed across a
memory release.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Hashable
from contextlib import AbstractContextManager

import torch

_buffers: dict[tuple[Hashable, ...], torch.Tensor] = {}
# Allocation scope of the cached buffers (set_scratch_region).
_REGION: Callable[[], AbstractContextManager[object]] = contextlib.nullcontext


def set_scratch_region(region: Callable[[], AbstractContextManager[object]]) -> None:
    """Allocate later cached scratch buffers inside ``region()``.

    Args:
        region: Factory of the allocation scope entered around each new
            buffer. Buffers allocated earlier keep their placement.
    """
    global _REGION
    _REGION = region


def scratch_region() -> AbstractContextManager[object]:
    """Return the scope to allocate a persistent buffer in, for a kernel that
    caches the buffer itself."""
    return _REGION()


def stream_scratch(
    key: tuple[Hashable, ...],
    device: torch.device,
    allocate: Callable[[], torch.Tensor],
) -> torch.Tensor:
    """Return the current stream's scratch buffer for ``key``.

    Args:
        key: What distinguishes the buffer besides the device and stream,
            such as its shape.
        device: Device of the launch.
        allocate: Allocates a new buffer on ``device`` (contents unspecified).

    Returns:
        Under graph capture, a fresh ``allocate()`` from the graph's pool.
        Otherwise the buffer cached for (device, current stream, ``key``),
        allocated inside the registered region on first use. Its contents
        are whatever the previous launch on this stream left.
    """
    if torch.cuda.is_current_stream_capturing():
        return allocate()
    device_index = torch.cuda.current_device() if device.index is None else device.index
    stream_id = torch.cuda.current_stream(device_index).cuda_stream
    full_key = (device_index, stream_id, *key)
    buffer = _buffers.get(full_key)
    if buffer is None:
        with _REGION():
            buffer = allocate()
        _buffers[full_key] = buffer
    return buffer


def warmed_stream_scratch(
    key: tuple[Hashable, ...],
    device: torch.device,
    allocate: Callable[[], torch.Tensor],
) -> torch.Tensor:
    """Return the current stream's scratch buffer for ``key``, which a launch
    under graph capture shares with the stream's earlier eager launches.

    For scratch that must start filled and that every launch leaves filled the
    same way, such as arrival counters, and for partials used along with it: a
    fresh buffer would add its fill to every graph replay. Graphs that share a
    buffer must replay on one stream in order, like eager launches.

    Args:
        key: What distinguishes the buffer besides the device and stream,
            such as its shape.
        device: Device of the launch.
        allocate: Allocates and fills a new buffer on ``device``.

    Returns:
        The buffer cached for (device, current stream, ``key``), allocated
        inside the registered region on the first eager use. A capture that
        comes first gets a fresh ``allocate()`` from the graph's pool, which is
        not cached: its fill runs only when that graph replays.
    """
    device_index = torch.cuda.current_device() if device.index is None else device.index
    stream_id = torch.cuda.current_stream(device_index).cuda_stream
    full_key = (device_index, stream_id, "warmed", *key)
    buffer = _buffers.get(full_key)
    if buffer is None:
        if torch.cuda.is_current_stream_capturing():
            return allocate()
        with _REGION():
            buffer = allocate()
        _buffers[full_key] = buffer
    return buffer


def growing_stream_scratch(
    key: tuple[Hashable, ...],
    numel: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return ``numel`` elements of the current stream's growing buffer for
    ``key``, for scratch whose size follows the batch (split-K partials of
    ``[splits, M, N]``).

    One buffer per (device, stream, ``key``, ``dtype``) serves every size: it
    is reallocated, inside the registered region and rounded up to a power
    of two, only when a launch needs more than it holds, so its capacity
    settles at the largest bucket the stream runs and the cache stays one
    buffer instead of one per row count. A launch under graph capture gets a
    fresh exact-size buffer from the graph's pool instead.

    Args:
        key: What distinguishes the buffer besides device, stream and dtype.
        numel: Elements the launch needs.
        dtype: Element type.
        device: Device of the launch.

    Returns:
        A 1-D view of the first ``numel`` elements; contents unspecified.
    """
    if torch.cuda.is_current_stream_capturing():
        return torch.empty((numel,), dtype=dtype, device=device)
    device_index = torch.cuda.current_device() if device.index is None else device.index
    stream_id = torch.cuda.current_stream(device_index).cuda_stream
    full_key = (device_index, stream_id, "growing", dtype, *key)
    buffer = _buffers.get(full_key)
    if buffer is None or buffer.numel() < numel:
        capacity = 1 << max(numel - 1, 0).bit_length()
        # The previous buffer returns to the region's pool; earlier launches
        # on this stream are ordered before any reuse of its memory.
        with _REGION():
            buffer = torch.empty((capacity,), dtype=dtype, device=device)
        _buffers[full_key] = buffer
    return buffer[:numel]


def device_constant(
    key: tuple[Hashable, ...],
    device: torch.device,
    allocate: Callable[[], torch.Tensor],
) -> torch.Tensor:
    """Return the device's constant buffer for ``key``, such as a zero row.

    A constant is never written after ``allocate()`` fills it, so every stream
    and graph shares one buffer per device. A launch under graph capture
    reuses it when an earlier eager launch made it: a fresh buffer would add
    its fill to every graph replay. Only a capture that comes first gets an
    uncached buffer from the graph's pool.

    Args:
        key: What distinguishes the buffer besides the device.
        device: Device of the launch.
        allocate: Allocates and fills a new buffer on ``device``.

    Returns:
        The cached buffer, allocated inside the registered region on the first
        eager use. The fill completes before the first use returns, so
        launches on any stream read the filled contents.
    """
    device_index = torch.cuda.current_device() if device.index is None else device.index
    full_key = (device_index, "constant", *key)
    buffer = _buffers.get(full_key)
    if buffer is None:
        if torch.cuda.is_current_stream_capturing():
            return allocate()
        with _REGION():
            buffer = allocate()
        # Other streams reuse the buffer without waiting on this stream.
        torch.cuda.current_stream(device_index).synchronize()
        _buffers[full_key] = buffer
    return buffer


__all__ = [
    "device_constant",
    "growing_stream_scratch",
    "scratch_region",
    "set_scratch_region",
    "stream_scratch",
    "warmed_stream_scratch",
]
