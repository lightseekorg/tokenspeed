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

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import mmap
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from functools import cache
from time import sleep

HOST_BUFFER_ALIGNMENT_BYTES = 4096
logger = logging.getLogger(__name__)

_MPOL_BIND = 2
# Node mask width passed to the memory-policy calls; covers any host's node ids.
_NODE_MASK_BITS = 1024

# Allocation, operating-system, and unknown driver errors can be transient
# while the host reclaims memory. Configuration errors cannot.
_RETRYABLE_HOST_REGISTER_ERRORS = (2, 304, 999)
_HOST_REGISTER_RETRY_DELAYS = (0.25, 1.0)

# Keep mappings alive if CUDA refuses to release their registrations.
_failed_registrations: list[mmap.mmap] = []
_HOST_HEADROOM_CAP_BYTES = 4 << 30
_NUMA_MEMINFO_DIR = "/sys/devices/system/node"


def _numa_node_memory_bytes(numa_node: int) -> tuple[int, int] | None:
    """Return ``(total_bytes, reclaimable_available_bytes)`` for ``numa_node``.

    Reads Linux sysfs meminfo for the target node so callers can fail fast
    before ``MPOL_BIND`` prefaulting drives a single NUMA node into the kernel
    OOM killer. Returns ``None`` if sysfs meminfo is unavailable.
    """
    path = os.path.join(_NUMA_MEMINFO_DIR, f"node{numa_node}", "meminfo")
    try:
        with open(path, encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError:
        return None
    fields_kb: dict[str, int] = {}
    for line in lines:
        parts = line.split()
        if len(parts) < 4 or parts[0] != "Node":
            continue
        key = parts[2].rstrip(":")
        try:
            fields_kb[key] = int(parts[3])
        except ValueError:
            continue
    total_kb = fields_kb.get("MemTotal")
    free_kb = fields_kb.get("MemFree")
    if total_kb is None or free_kb is None:
        return None
    # Active/Inactive file pages and SReclaimable can be reclaimed locally
    # under MPOL_BIND; pinned/Unevictable pages are excluded.
    reclaimable_kb = (
        free_kb
        + fields_kb.get("Active(file)", 0)
        + fields_kb.get("Inactive(file)", 0)
        + fields_kb.get("SReclaimable", 0)
    )
    return total_kb * 1024, min(total_kb, reclaimable_kb) * 1024


def check_host_memory_available(
    required_bytes: int,
    *,
    numa_node: int | None,
) -> None:
    """Reject a Host KV allocation before prefaulting can trigger Linux OOM.

    When ``numa_node`` is set, checks that node's local reclaimable memory
    (matching ``MPOL_BIND`` semantics) rather than aggregate cross-NUMA RAM.
    """
    if required_bytes <= 0:
        return
    if numa_node is not None:
        info = _numa_node_memory_bytes(numa_node)
        if info is None:
            return
        total_bytes, available_bytes = info
        scope = f"NUMA node {numa_node}"
    else:
        try:
            import psutil

            vm = psutil.virtual_memory()
            total_bytes, available_bytes = int(vm.total), int(vm.available)
        except Exception:
            return
        scope = "Host"
    if total_bytes <= 0:
        return
    reserve_bytes = min(_HOST_HEADROOM_CAP_BYTES, total_bytes // 20)
    if required_bytes + reserve_bytes > available_bytes:
        raise MemoryError(
            f"{scope} has {available_bytes / (1 << 30):.2f} GiB available "
            f"(total {total_bytes / (1 << 30):.2f} GiB), which cannot safely "
            f"pin {required_bytes / (1 << 30):.2f} GiB while keeping "
            f"{reserve_bytes / (1 << 30):.2f} GiB headroom; lower host_gb in "
            "--kv-offload-config (remember host_gb is per rank)"
        )


@cache
def _find_cuda_get_last_error():
    candidates: list[str | None] = [None]
    found = ctypes.util.find_library("cudart")
    if found:
        candidates.append(found)
    candidates.append("libcudart.so")
    try:
        import torch

        cuda_version = torch.version.cuda
    except Exception:
        cuda_version = None
    if cuda_version:
        major = cuda_version.split(".", 1)[0]
        if major:
            candidates.append(f"libcudart.so.{major}")
    seen: set[str | None] = set()
    for name in candidates:
        if name in seen:
            continue
        seen.add(name)
        try:
            return ctypes.CDLL(name).cudaGetLastError
        except (AttributeError, OSError):
            continue
    return None


def _clear_cuda_last_error(runtime) -> None:
    """Keep a handled registration failure out of the next launch check."""
    if hasattr(runtime, "cudaGetLastError"):
        runtime.cudaGetLastError()
    else:
        get_last_error = _find_cuda_get_last_error()
        if get_last_error is not None:
            get_last_error()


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
    chunk_alignment_bytes: int = mmap.PAGESIZE,
    min_chunk_bytes: int | None = None,
    prefault: bool = False,
):
    """Allocate pinned uint8 storage, optionally returning a 4 KiB-aligned view.

    Zero chunk bytes use PyTorch's current policy. Positive chunk bytes use
    a dedicated page-aligned mapping whose Tensor storage owns registration.
    Chunked buffers must be used on the allocating worker's CUDA device.
    ``numa_node`` binds the pages this thread pins to that host NUMA node;
    None keeps the thread's memory policy. Chunk boundaries, including on
    retry, respect ``chunk_alignment_bytes``; the last chunk may be shorter.
    NUMA-bound mappings are prefaulted before pinning. Set ``prefault`` to
    prefault under the current memory policy when no node is specified.
    """
    import torch

    if nbytes <= 0:
        raise ValueError("Host buffer size must be positive")
    if register_chunk_bytes < 0:
        raise ValueError("Host registration chunk size must be nonnegative")
    if (serialize or prefault) and not register_chunk_bytes:
        raise ValueError(
            "Serialized or prefaulted registration requires a positive chunk size"
        )
    if register_chunk_bytes:
        backing = allocate_registered_host_buffer(
            nbytes,
            register_chunk_bytes=register_chunk_bytes,
            serialize=serialize,
            numa_node=numa_node,
            chunk_alignment_bytes=chunk_alignment_bytes,
            min_chunk_bytes=min_chunk_bytes,
            prefault=prefault,
        )
        return torch.frombuffer(backing, dtype=torch.uint8, count=nbytes)
    padding = HOST_BUFFER_ALIGNMENT_BYTES - 1 if align else 0
    with pages_on_node(numa_node):
        backing = torch.empty(nbytes + padding, dtype=torch.uint8, pin_memory=True)
    if not align:
        return backing
    offset = (-backing.data_ptr()) % HOST_BUFFER_ALIGNMENT_BYTES
    return backing[offset : offset + nbytes]


def allocate_registered_host_buffer(
    nbytes: int,
    *,
    register_chunk_bytes: int,
    serialize: bool,
    numa_node: int | None,
    chunk_alignment_bytes: int,
    min_chunk_bytes: int | None = None,
    prefault: bool = False,
) -> _RegisteredHostBuffer:
    """Allocate the page-aligned mapping retained by a registered Host tensor.

    The arena retains this owner to discard a quiesced graph probe in place.
    Ordinary callers use ``allocate_host_buffer`` to bind a tensor to the mapping.
    """
    import torch

    if nbytes <= 0 or register_chunk_bytes <= 0:
        raise ValueError("Registered Host size and chunk size must be positive")
    if torch.version.cuda is None:
        raise ValueError("Chunked Host registration requires NVIDIA CUDA")
    if (
        chunk_alignment_bytes <= 0
        or chunk_alignment_bytes % mmap.PAGESIZE
        or register_chunk_bytes % chunk_alignment_bytes
    ):
        raise ValueError(
            "Host registration chunks must respect OS-page and DMA alignment"
        )
    if min_chunk_bytes is None:
        min_chunk_bytes = chunk_alignment_bytes
    if (
        not chunk_alignment_bytes <= min_chunk_bytes <= register_chunk_bytes
        or min_chunk_bytes % chunk_alignment_bytes
    ):
        raise ValueError(
            "Minimum Host registration chunk must be aligned and fit the initial chunk"
        )
    prefault = prefault or numa_node is not None
    node = "default" if numa_node is None else numa_node
    lock = (
        _host_register_lock(f"tokenspeed-host-prefault-node-{node}.lock")
        if prefault
        else nullcontext()
    )
    with pages_on_node(numa_node):
        with lock:
            mapped_bytes = registered_host_bytes(nbytes)
            if prefault:
                check_host_memory_available(mapped_bytes, numa_node=numa_node)
            backing = _RegisteredHostBuffer(mapped_bytes)
            if prefault:
                address = ctypes.addressof(ctypes.c_char.from_buffer(backing))
                ctypes.memset(address, 0, len(backing))
        backing.register(
            register_chunk_bytes,
            serialize=serialize,
            chunk_alignment_bytes=chunk_alignment_bytes,
            min_chunk_bytes=min_chunk_bytes,
        )
        backing._restore_spec = (
            register_chunk_bytes,
            serialize,
            chunk_alignment_bytes,
            min_chunk_bytes,
            numa_node,
            prefault,
        )
    return backing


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
    library = ctypes.util.find_library("numa")
    if library is None:
        raise OSError(f"binding Host memory to NUMA node {numa_node} needs libnuma")
    numa = ctypes.CDLL(library, use_errno=True)
    numa.get_mempolicy.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_void_p,
        ctypes.c_ulong,
    ]
    numa.set_mempolicy.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    word_bits = ctypes.sizeof(ctypes.c_ulong) * 8
    # The kernel reads and writes maxnode - 1 bits of a mask.
    maxnode = _NODE_MASK_BITS + 1
    mode = ctypes.c_int()
    saved = (ctypes.c_ulong * (_NODE_MASK_BITS // word_bits))()
    if numa.get_mempolicy(ctypes.byref(mode), saved, maxnode, None, 0):
        raise OSError(ctypes.get_errno(), "get_mempolicy failed")
    bound = (ctypes.c_ulong * len(saved))()
    bound[numa_node // word_bits] = 1 << (numa_node % word_bits)
    if numa.set_mempolicy(_MPOL_BIND, bound, maxnode):
        raise OSError(ctypes.get_errno(), f"binding to NUMA node {numa_node} failed")
    try:
        yield
    finally:
        if numa.set_mempolicy(mode.value, saved, maxnode):
            raise OSError(ctypes.get_errno(), "restoring the memory policy failed")


def registered_host_bytes(nbytes: int) -> int:
    """Actual pinned bytes of a dedicated, page-aligned registered mapping."""
    return ((nbytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE


@contextmanager
def _host_register_lock(filename: str = "tokenspeed-host-register.lock"):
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
            filename,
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
        self._released = False
        self._restore_spec: tuple[int, bool, int, int, int | None, bool] | None = None

    def register(
        self,
        chunk_bytes: int,
        *,
        serialize: bool,
        chunk_alignment_bytes: int = mmap.PAGESIZE,
        min_chunk_bytes: int | None = None,
    ) -> None:
        if min_chunk_bytes is None:
            min_chunk_bytes = chunk_alignment_bytes
        pointer = ctypes.addressof(ctypes.c_char.from_buffer(self))
        with _host_register_lock() if serialize else nullcontext():
            try:
                offset = 0
                while offset < len(self):
                    size = min(chunk_bytes, len(self) - offset)
                    result = self._register_chunk(pointer + offset, size)
                    status = int(result)
                    if not status:
                        self._registered.append(pointer + offset)
                        offset += size
                        continue
                    _clear_cuda_last_error(self._runtime)
                    error = (
                        f"cudaHostRegister failed on device {self._device}: "
                        f"offset={offset}, bytes={size}, total={len(self)}, "
                        f"status={status} ({result})"
                    )
                    if (
                        status not in _RETRYABLE_HOST_REGISTER_ERRORS
                        or size <= min_chunk_bytes
                    ):
                        raise RuntimeError(error)
                    chunk_bytes = max(
                        min_chunk_bytes,
                        size // (2 * chunk_alignment_bytes) * chunk_alignment_bytes,
                    )
                    logger.warning(f"{error}; retrying with {chunk_bytes} byte chunks")
            except BaseException:
                try:
                    self._unregister()
                except Exception:
                    logger.exception(
                        "Could not release partially registered Host mapping"
                    )
                raise
        logger.info(
            f"Registered Host buffer: bytes={len(self)}, "
            f"chunk_bytes={chunk_bytes}, chunks={len(self._registered)}, "
            f"serialize={serialize}"
        )

    def _register_chunk(self, address: int, size: int):
        result = self._runtime.cudaHostRegister(address, size, 0)
        for delay in _HOST_REGISTER_RETRY_DELAYS:
            if int(result) not in _RETRYABLE_HOST_REGISTER_ERRORS:
                break
            _clear_cuda_last_error(self._runtime)
            sleep(delay)
            result = self._runtime.cudaHostRegister(address, size, 0)
        return result

    def _unregister(self) -> None:
        if not self._registered:
            return
        with self._torch.cuda.device(self._device):
            self._torch.cuda.synchronize(self._device)
            while self._registered:
                pointer = self._registered[-1]
                result = self._runtime.cudaHostUnregister(pointer)
                if int(result):
                    _clear_cuda_last_error(self._runtime)
                    raise RuntimeError(
                        f"cudaHostUnregister failed: status={int(result)} ({result})"
                    )
                self._registered.pop()

    def release(self) -> bool:
        """Unpin and return physical Host pages while keeping the VA mapping."""
        if self._released:
            return False
        self._unregister()
        self.madvise(mmap.MADV_DONTNEED)
        self._released = True
        return True

    def restore(self) -> bool:
        """Re-fault zeroed NUMA-local pages and re-pin them at the same VA."""
        if not self._released:
            return False
        if self._restore_spec is None:
            raise RuntimeError("registered Host buffer cannot be restored")
        (
            chunk_bytes,
            serialize,
            chunk_alignment_bytes,
            min_chunk_bytes,
            numa_node,
            prefault,
        ) = self._restore_spec
        node = "default" if numa_node is None else numa_node
        lock = (
            _host_register_lock(f"tokenspeed-host-prefault-node-{node}.lock")
            if prefault
            else nullcontext()
        )
        address = ctypes.addressof(ctypes.c_char.from_buffer(self))
        with pages_on_node(numa_node):
            try:
                with lock:
                    if prefault:
                        check_host_memory_available(len(self), numa_node=numa_node)
                        ctypes.memset(address, 0, len(self))
                with self._torch.cuda.device(self._device):
                    self.register(
                        chunk_bytes,
                        serialize=serialize,
                        chunk_alignment_bytes=chunk_alignment_bytes,
                        min_chunk_bytes=min_chunk_bytes,
                    )
            except BaseException:
                self.madvise(mmap.MADV_DONTNEED)
                raise
        self._released = False
        return True

    def discard(self) -> None:
        """Release pinned physical pages while retired tensor views still exist."""
        self._unregister()
        self.madvise(mmap.MADV_DONTNEED)
        self._released = True
        self._restore_spec = None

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
