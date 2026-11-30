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

"""Pinned Host buffers with PyTorch or explicit chunked CUDA registration."""

import ctypes
import logging
import mmap
import os
from contextlib import nullcontext

HOST_BUFFER_ALIGNMENT_BYTES = 4096
logger = logging.getLogger(__name__)

# Keep mappings alive if CUDA refuses to release their registrations.
_failed_registrations: list[mmap.mmap] = []


def host_register_enabled() -> bool:
    """Whether the native CUDA host allocator currently uses registration."""
    import torch

    if torch.version.cuda is None or torch.cuda.get_allocator_backend() != "native":
        return False
    return torch.cuda.memory._snapshot()["allocator_settings"][
        "pinned_use_cuda_host_register"
    ]


def allocate_host_buffer(
    nbytes: int, *, align: bool, register_chunk_bytes: int, serialize: bool
):
    """Allocate pinned uint8 storage, optionally returning a 4 KiB-aligned view.

    Zero chunk bytes use PyTorch's current policy. Positive chunk bytes use
    a dedicated page-aligned mapping whose Tensor storage owns registration.
    Chunked buffers must be used on the allocating worker's CUDA device.
    """
    import torch

    if nbytes <= 0:
        raise ValueError("Host buffer size must be positive")
    if register_chunk_bytes < 0:
        raise ValueError("Host registration chunk size must be nonnegative")
    if serialize and not register_chunk_bytes:
        raise ValueError("Serialized registration requires a positive chunk size")
    if register_chunk_bytes:
        if torch.version.cuda is None:
            raise ValueError("Chunked Host registration requires NVIDIA CUDA")
        if register_chunk_bytes % mmap.PAGESIZE:
            raise ValueError("Host registration chunks must be OS-page aligned")
        backing = _RegisteredHostBuffer(registered_host_bytes(nbytes))
        backing.register(register_chunk_bytes, serialize=serialize)
        return torch.frombuffer(backing, dtype=torch.uint8, count=nbytes)
    padding = HOST_BUFFER_ALIGNMENT_BYTES - 1 if align else 0
    backing = torch.empty(nbytes + padding, dtype=torch.uint8, pin_memory=True)
    if not align:
        return backing
    offset = (-backing.data_ptr()) % HOST_BUFFER_ALIGNMENT_BYTES
    return backing[offset : offset + nbytes]


def registered_host_bytes(nbytes: int) -> int:
    """Actual pinned bytes of a dedicated, page-aligned registered mapping."""
    return ((nbytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE


class _RegisteredHostBuffer(mmap.mmap):
    """A mapping retained by Tensor storage, including every derived view.

    Each worker uses this buffer on its current CUDA device. Synchronizing that
    device before unregistering protects outstanding DMA and mapped-host kernels;
    PyTorch's caching host allocator cannot track these external registrations.
    """

    def __new__(cls, nbytes: int):
        return super().__new__(
            cls, -1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
        )

    def __init__(self, nbytes: int):
        import torch

        self._registered: list[int] = []
        self._torch = torch
        self._runtime = torch.cuda.cudart()
        self._device = torch.cuda.current_device()

    def register(self, chunk_bytes: int, *, serialize: bool) -> None:
        import fcntl

        pointer = ctypes.addressof(ctypes.c_char.from_buffer(self))
        # This is host-memory lifetime management, not a kernel dispatch. The
        # CUDA-only option deliberately bypasses the caching host allocator.
        lock = (
            open(f"/tmp/tokenspeed-host-register-{os.getuid()}.lock", "a")
            if serialize
            else nullcontext(None)
        )
        with lock as stream:
            if stream is not None:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                for offset in range(0, len(self), chunk_bytes):
                    size = min(chunk_bytes, len(self) - offset)
                    result = self._runtime.cudaHostRegister(pointer + offset, size, 0)
                    if int(result):
                        raise RuntimeError(
                            f"cudaHostRegister failed: offset={offset}, bytes={size}, "
                            f"total={len(self)}, status={result}"
                        )
                    self._registered.append(pointer + offset)
            except BaseException:
                self._unregister()
                raise
        logger.info(
            f"Registered Host buffer: bytes={len(self)}, "
            f"chunk_bytes={chunk_bytes}, chunks={len(self._registered)}, "
            f"serialize={serialize}"
        )

    def _unregister(self) -> None:
        if not self._registered:
            return
        with self._torch.cuda.device(self._device):
            self._torch.cuda.synchronize(self._device)
            while self._registered:
                pointer = self._registered[-1]
                result = self._runtime.cudaHostUnregister(pointer)
                if int(result):
                    raise RuntimeError(f"cudaHostUnregister failed: status={result}")
                self._registered.pop()

    def close(self) -> None:
        self._unregister()
        super().close()

    def __del__(self):
        try:
            self.close()
        except BaseException:
            # Never unmap memory that CUDA may still access after an error.
            _failed_registrations.append(self)
            logger.exception("Could not release registered Host mapping")
