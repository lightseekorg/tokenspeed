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
import ctypes.util
import logging
import mmap
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext

HOST_BUFFER_ALIGNMENT_BYTES = 4096
logger = logging.getLogger(__name__)

_MPOL_BIND = 2
# Node mask width passed to the memory-policy calls; covers any host's node ids.
_NODE_MASK_BITS = 1024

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
    nbytes: int,
    *,
    align: bool,
    register_chunk_bytes: int,
    serialize: bool,
    numa_node: int | None,
):
    """Allocate pinned uint8 storage, optionally returning a 4 KiB-aligned view.

    Zero chunk bytes use PyTorch's current policy. Positive chunk bytes use
    a dedicated page-aligned mapping whose Tensor storage owns registration.
    Chunked buffers must be used on the allocating worker's CUDA device.
    ``numa_node`` binds the pages this thread pins to that host NUMA node;
    None keeps the thread's memory policy.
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
        with pages_on_node(numa_node):
            backing = _RegisteredHostBuffer(registered_host_bytes(nbytes))
            backing.register(register_chunk_bytes, serialize=serialize)
        return torch.frombuffer(backing, dtype=torch.uint8, count=nbytes)
    padding = HOST_BUFFER_ALIGNMENT_BYTES - 1 if align else 0
    with pages_on_node(numa_node):
        backing = torch.empty(nbytes + padding, dtype=torch.uint8, pin_memory=True)
    if not align:
        return backing
    offset = (-backing.data_ptr()) % HOST_BUFFER_ALIGNMENT_BYTES
    return backing[offset : offset + nbytes]


@contextmanager
def pages_on_node(numa_node: int | None) -> Iterator[None]:
    """Bind the pages this thread allocates to ``numa_node``, then restore its policy.

    Binding, unlike preferring, reclaims the node's page cache instead of
    spilling to a remote node, which a GPU on this node writes several times
    slower and which stalls its other kernels meanwhile. None keeps the policy.
    """
    if numa_node is None:
        yield
        return
    numa = _numa_library()
    word_bits = ctypes.sizeof(ctypes.c_ulong) * 8
    # The kernel reads and writes maxnode - 1 bits of a mask.
    maxnode = _NODE_MASK_BITS + 1
    mode = ctypes.c_int()
    saved = (ctypes.c_ulong * (_NODE_MASK_BITS // word_bits))()
    if numa.get_mempolicy(ctypes.byref(mode), saved, maxnode, None, 0):
        raise OSError(ctypes.get_errno(), "get_mempolicy failed")
    _bind_to_node(numa, numa_node)
    try:
        yield
    finally:
        if numa.set_mempolicy(mode.value, saved, maxnode):
            raise OSError(ctypes.get_errno(), "restoring the memory policy failed")


def bind_pages_to_node(numa_node: int) -> None:
    """Bind the pages this thread and the threads it starts later allocate to ``numa_node``.

    A worker binds when it pins its CPUs, before it creates its CUDA context.
    Unbound, its allocations prefer the node and fall back to the other one
    once the node's free memory runs out, which weight reads filling the
    page cache can do at any point of the startup or of serving when the
    kernel does not reclaim per node (``vm.zone_reclaim_mode`` 0). Bound,
    the node reclaims its page cache instead.
    """
    _bind_to_node(_numa_library(), numa_node)


def numa_binding_available() -> bool:
    """Whether this process may bind Host memory to a node: libnuma is present and
    the memory-policy calls are permitted, which a container's default seccomp
    profile denies without ``CAP_SYS_NICE``."""
    if ctypes.util.find_library("numa") is None:
        return False
    mode = ctypes.c_int()
    return _numa_library().get_mempolicy(ctypes.byref(mode), None, 0, None, 0) == 0


def _numa_library() -> ctypes.CDLL:
    library = ctypes.util.find_library("numa")
    if library is None:
        raise OSError("binding Host memory to a NUMA node needs libnuma")
    numa = ctypes.CDLL(library, use_errno=True)
    numa.get_mempolicy.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_void_p,
        ctypes.c_ulong,
    ]
    numa.set_mempolicy.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    return numa


def _bind_to_node(numa: ctypes.CDLL, numa_node: int) -> None:
    word_bits = ctypes.sizeof(ctypes.c_ulong) * 8
    bound = (ctypes.c_ulong * (_NODE_MASK_BITS // word_bits))()
    bound[numa_node // word_bits] = 1 << (numa_node % word_bits)
    if numa.set_mempolicy(_MPOL_BIND, bound, _NODE_MASK_BITS + 1):
        raise OSError(ctypes.get_errno(), f"binding to NUMA node {numa_node} failed")


def registered_host_bytes(nbytes: int) -> int:
    """Actual pinned bytes of a dedicated, page-aligned registered mapping."""
    return ((nbytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE


@contextmanager
def _host_register_lock():
    """Keep one lock inode in a private directory shared by local workers."""
    import fcntl

    uid = os.getuid()
    directory = (
        os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/tokenspeed-host-register-{uid}"
    )
    try:
        os.mkdir(directory, 0o700)
    except FileExistsError:
        pass
    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(directory_fd)
        if info.st_uid != uid or stat.S_IMODE(info.st_mode) != 0o700:
            raise PermissionError(
                f"Host registration lock directory must be owned by UID {uid} with mode 0700: {directory}. "
                "Check the process umask: it must preserve owner read, write, and search permissions."
            )
        fd = os.open(
            "tokenspeed-host-register.lock",
            os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK,
            0o600,
            dir_fd=directory_fd,
        )
    finally:
        os.close(directory_fd)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != uid
            or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_nlink != 1
        ):
            raise PermissionError(
                "Host registration lock must be a private, singly linked regular file owned by the current user. "
                "Check the process umask: it must preserve owner read and write permissions."
            )
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        # Closing releases flock; do not unlink and allow a second lock inode.
        os.close(fd)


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
        pointer = ctypes.addressof(ctypes.c_char.from_buffer(self))
        # This is host-memory lifetime management, not a kernel dispatch. The
        # CUDA-only option deliberately bypasses the caching host allocator.
        with _host_register_lock() if serialize else nullcontext():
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
