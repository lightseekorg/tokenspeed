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

"""Kernel state that must start zeroed, including under CUDA/HIP graph capture.

Some kernels keep device state across their own programs, such as split-K
arrival counters or semaphores. Such state must be zero before a launch and
every launch leaves it zero again, so it needs zeroing once, not per launch.
:func:`zeroed_state` hands out these buffers.

Eager launches share one buffer per stream: same-stream launches are ordered
and each leaves the buffer zeroed for the next.

A graph captured inside :func:`capture_session` takes its buffers from an
arena the session zeroes before capture starts, so replays carry no zeroing
nodes. The arena lives outside the graph's memory pool on purpose: during
capture the pool hands out memory that tensors freed earlier in the capture
used, and their kernels write it again on every replay, before a later
launch's state would be read. The session keeps the arena alive as long as an
owner object, normally the graph, which replays the addresses it captured but
holds no reference to them. Without a session, or once the arena is used up, a
captured launch falls back to zeroing a fresh buffer inside the graph.

Eager buffers and arenas outlive the launches that ask for them, so they are
allocated inside the scope a runtime registers with
:func:`set_zeroed_state_region` (one that keeps their storage across a memory
release). Vendor kernel packages that cache their own buffers across launches
(split-K partials, DSA top-k workspaces) take the same scope through
:func:`add_state_region_setter`.
"""

from __future__ import annotations

import contextlib
import threading
import warnings
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from weakref import WeakKeyDictionary

import torch

_eager_buffers: dict[tuple[int, int, torch.dtype, int], torch.Tensor] = {}
# Allocation scope of eager buffers and arenas (set_zeroed_state_region).
_STATE_REGION: Callable[[], AbstractContextManager[object]] = contextlib.nullcontext
# Vendor packages' setters that follow it (add_state_region_setter).
_REGION_SETTERS: list[
    Callable[[Callable[[], AbstractContextManager[object]]], None]
] = []
# Allocations and prepared plans captured graphs use, kept alive by their owners.
_owned_resources: WeakKeyDictionary[object, dict[int, object]] = WeakKeyDictionary()
_workspace_region_factory: (
    Callable[[], contextlib.AbstractContextManager[None]] | None
) = None


def register_workspace_region(
    region_factory: Callable[[], contextlib.AbstractContextManager[None]] | None,
) -> None:
    """Bind the process's persistent workspace allocation context before warmup.

    Args:
        region_factory: Runtime allocation context factory, or None for the
            ordinary Torch allocator used by standalone kernel calls.
    """
    global _workspace_region_factory
    _workspace_region_factory = region_factory


def persistent_workspace_region() -> contextlib.AbstractContextManager[None]:
    """Return the allocation context for a retained kernel plan or buffer."""
    if _workspace_region_factory is None:
        return contextlib.nullcontext()
    return _workspace_region_factory()


def prepare_torch_blas_workspace(device: torch.device) -> None:
    """Place ATen's retained CUDA BLAS buffers in the registered workspace owner.

    Args:
        device: Device of the GEMM input. CPU, ROCm and standalone calls keep
            their existing allocation behavior. CUDA graph capture reuses the
            current thread/stream's eager warmup without changing allocators.
    """
    if (
        device.type != "cuda"
        or torch.version.cuda is None
        or _workspace_region_factory is None
    ):
        return
    from tokenspeed_kernel.thirdparty.cuda.blas_workspace import prepare

    # Prepare only the library buffers. The GEMM's outputs and temporaries are
    # allocated after this scope, with their ordinary eager/graph ownership.
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return
        with persistent_workspace_region():
            prepare()


# Slices start on this many bytes.
_ALIGN = 256
# A session's arena holds at least this many bytes (1024 slices), or twice the
# most any earlier session asked for.
# The floor keeps the size independent of capture order: a small graph captured
# first must not shrink the arena of a larger one after it.
_MIN_ARENA_BYTES = 256 << 10


class _Arena:
    """Zeroed bytes a capture session carves state from."""

    def __init__(self, num_bytes: int, device: torch.device) -> None:
        with _STATE_REGION():
            self.storage = torch.zeros((num_bytes,), dtype=torch.uint8, device=device)
        self.used = 0
        # Bytes every take asked for, including those that did not fit.
        self.wanted = 0

    def take(self, numel: int, dtype: torch.dtype) -> torch.Tensor | None:
        size = numel * dtype.itemsize
        start = self.used
        end = start + (size + _ALIGN - 1) // _ALIGN * _ALIGN
        self.wanted += end - start
        if end > self.storage.numel():
            return None
        self.used = end
        return self.storage[start : start + size].view(dtype)


class _Sessions(threading.local):
    def __init__(self) -> None:
        # The arena of each open session, innermost last.
        self.arenas: list[_Arena] = []
        self.owners: list[object] = []
        self.peak_bytes = 0


_sessions = _Sessions()


def current_capture_owner() -> object:
    """Return the innermost capture session's owner on this thread.

    Call inside ``capture_session(owner)`` to associate resources with the
    graph that captures their addresses. Raises ``RuntimeError`` if this
    thread has no active session.
    """
    if not _sessions.owners:
        raise RuntimeError("capture kernel resources inside capture_session(owner)")
    return _sessions.owners[-1]


def retain_for_capture(resource: object) -> None:
    """Keep a prepared kernel resource alive until its graph owner is released.

    Args:
        resource: Plan or allocation used by captured launches. Call inside
            ``capture_session(owner)``; the resource must not retain the owner.
    """
    _owned_resources.setdefault(current_capture_owner(), {})[id(resource)] = resource


def zeroed_state(
    numel: int, *, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Return a zeroed buffer that the caller's launch leaves zeroed again.

    Args:
        numel: Number of elements.
        dtype: Element type.
        device: CUDA/HIP device the launch runs on.

    Returns:
        A 1-D tensor of ``numel`` zeros. Eager calls on one stream may return
        the same buffer, so the launch must restore every element to zero
        before it completes. A launch captured in a :func:`capture_session`
        gets a buffer that only that launch uses.
    """
    if torch.cuda.is_current_stream_capturing():
        arena = _sessions.arenas[-1] if _sessions.arenas else None
        index = torch.cuda.current_device() if device.index is None else device.index
        buffer = None
        if arena is not None and arena.storage.device.index == index:
            buffer = arena.take(numel, dtype)
        if buffer is None:
            # No pre-zeroed memory: zero a fresh buffer inside the graph.
            return torch.zeros((numel,), dtype=dtype, device=device)
        return buffer

    device_index = torch.cuda.current_device() if device.index is None else device.index
    stream_id = torch.cuda.current_stream(device_index).cuda_stream
    key = (device_index, stream_id, dtype, numel)
    buffer = _eager_buffers.get(key)
    if buffer is None:
        with _STATE_REGION():
            buffer = torch.zeros((numel,), dtype=dtype, device=device)
        _eager_buffers[key] = buffer
    return buffer


def set_zeroed_state_region(
    region: Callable[[], AbstractContextManager[object]],
) -> None:
    """Allocate later eager state buffers and capture arenas inside ``region()``.

    Both persist past the launches that use them (an eager buffer for its
    stream's later launches, an arena as long as its graph), so a runtime that
    releases memory passes a scope that keeps their addresses and contents
    (zeros) across a release. A process has one such region: the runtime
    registers it once, before kernel warmup and graph capture; buffers
    allocated earlier keep their placement.

    Args:
        region: Factory of the allocation scope entered around each new eager
            buffer and arena. Graph capture never enters it: a session's
            arena is allocated before its capture starts.
    """
    global _STATE_REGION
    _STATE_REGION = region
    for setter in _REGION_SETTERS:
        setter(region)


def add_state_region_setter(
    setter: Callable[[Callable[[], AbstractContextManager[object]]], None],
) -> None:
    """Pass the state region to a vendor package's own persistent buffers.

    ``setter`` receives the current region now and every region
    :func:`set_zeroed_state_region` registers later, so a package's cached
    buffers (such as split-K partials) are placed like this module's.

    Args:
        setter: The package's function that places its cached buffers in
            the given region.
    """
    _REGION_SETTERS.append(setter)
    setter(_STATE_REGION)


@contextlib.contextmanager
def capture_session(owner: object) -> Iterator[None]:
    """Supply zeroed state and own prepared plans for captured launches.

    Enter it before capture starts. On all devices the session exposes the
    owner for resources retained by replay. On CUDA/HIP it also allocates
    the arena that supplies :func:`zeroed_state` on the current device.

    Args:
        owner: Object that outlives every replay of the captured graph or
            graphs, normally the ``torch.cuda.CUDAGraph``; it must support
            weak references.
    """
    num_bytes = max(_MIN_ARENA_BYTES, 2 * _sessions.peak_bytes)
    arena = None
    if torch.cuda.is_available():
        arena = _Arena(num_bytes, torch.device("cuda", torch.cuda.current_device()))
        _sessions.arenas.append(arena)
    _sessions.owners.append(owner)
    try:
        yield
    finally:
        _sessions.owners.pop()
        if arena is not None:
            _sessions.arenas.pop()
    if arena is None:
        return
    _sessions.peak_bytes = max(_sessions.peak_bytes, arena.wanted)
    if arena.wanted > num_bytes:
        warnings.warn(
            f"capture_session arena of {num_bytes} bytes ran out; the rest of the "
            "captured launches zero their state inside the graph",
            stacklevel=3,
        )
    if arena.used:
        _owned_resources.setdefault(owner, {})[id(arena.storage)] = arena.storage


__all__ = [
    "add_state_region_setter",
    "capture_session",
    "current_capture_owner",
    "persistent_workspace_region",
    "prepare_torch_blas_workspace",
    "register_workspace_region",
    "retain_for_capture",
    "set_zeroed_state_region",
    "zeroed_state",
]
