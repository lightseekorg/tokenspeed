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

"""Shared per-stream workspace guard for DeepGEMM persistent allocations."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TypeVar

import torch
from tokenspeed_kernel.workspace import persistent_workspace_region

_T = TypeVar("_T")


class DeepGemmStreamWorkspace:
    """Guard first-launch DeepGEMM persistent allocations per CUDA stream.

    DeepGEMM caches per-stream barriers or cuBLASLt workspaces keyed by
    ``(device, cuda_stream)`` in its C++ state on that stream's first launch.
    Running the first launch inside ``persistent_workspace_region`` keeps the
    allocation's address and contents across memory releases instead of
    pinning an ordinary allocator segment.
    """

    def __init__(self, kernel_name: str) -> None:
        self._kernel_name = kernel_name
        self._lock = threading.Lock()
        self._initialized_streams: set[tuple[int, int]] = set()

    def launch(self, device: torch.device, fn: Callable[[], _T]) -> _T:
        """Invoke ``fn``, wrapping a stream's first launch in the workspace."""
        device_index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        stream_key = (
            device_index,
            int(torch.cuda.current_stream(device).cuda_stream),
        )
        if stream_key in self._initialized_streams:
            return fn()
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"{self._kernel_name} needs an uncaptured launch on this CUDA "
                "stream before graph capture, so its per-stream workspace is "
                "allocated in the workspace region"
            )
        with self._lock:
            if stream_key in self._initialized_streams:
                return fn()
            with persistent_workspace_region():
                result = fn()
            self._initialized_streams.add(stream_key)
            return result
