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

"""Allocator ownership for device buffers retained by kernel implementations.

A runtime installs its persistent region before using kernels. Standalone
kernel calls use the ordinary Torch allocator. Weak observations never keep
an evicted provider buffer alive.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from weakref import WeakValueDictionary

import torch

_regions: dict[torch.device, Callable[[], contextlib.AbstractContextManager]] = {}
_buffers: WeakValueDictionary[int, torch.Tensor] = WeakValueDictionary()


def _device(device: torch.device | str) -> torch.device:
    value = torch.device(device)
    if value.type == "cuda" and value.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return value


def register_persistent_buffer_region(
    device: torch.device | str,
    region: Callable[[], contextlib.AbstractContextManager] | None,
) -> None:
    """Bind a device's retained kernel allocations to a runtime region.

    Register before the first kernel buffer is allocated. ``region`` creates
    a fresh allocation context on each cache miss; it must preserve retained
    addresses and contents through the runtime's release/resume lifecycle.
    Pass None to select the standalone Torch allocation policy explicitly.
    """
    key = _device(device)
    if region is None:
        _regions.pop(key, None)
    else:
        _regions[key] = region


@contextlib.contextmanager
def persistent_buffer_region(device: torch.device | str) -> Iterator[None]:
    """Enter the configured region, or the standalone Torch allocator context."""
    key = _device(device)
    region = _regions.get(key)
    device_context = (
        torch.cuda.device(key)
        if region is not None and key.type == "cuda"
        else contextlib.nullcontext()
    )
    with device_context:
        if (
            region is not None
            and key.type == "cuda"
            and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError("Warm retained kernel buffers before CUDA graph capture")
        with contextlib.nullcontext() if region is None else region():
            yield


def observe_persistent_buffer(buffer: torch.Tensor) -> torch.Tensor:
    """Return ``buffer`` and weakly observe the storage its provider retains."""
    base = buffer
    while base._base is not None:
        base = base._base
    _buffers[id(base)] = base
    return buffer


def persistent_buffer_tensors(device: torch.device | str) -> tuple[torch.Tensor, ...]:
    """Snapshot live retained buffers for drained lifecycle verification.

    The returned tuple holds references only for its caller's lifetime.
    This observation does not access device values or synchronize the device.
    """
    expected = _device(device)
    return tuple(
        buffer
        for ref in _buffers.valuerefs()
        if (buffer := ref()) is not None and buffer.device == expected
    )
