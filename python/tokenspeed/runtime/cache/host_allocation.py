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
import errno
import logging
import math
import mmap
import os
import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext

HOST_BUFFER_ALIGNMENT_BYTES = 4096
logger = logging.getLogger(__name__)

_MPOL_PREFERRED = 1
_MPOL_BIND = 2
_MPOL_INTERLEAVE = 3
_MPOL_LOCAL = 4
# Linux madvise(2) MADV_POPULATE_WRITE (since Linux 5.14).
_MADV_POPULATE_WRITE = 23
# Node mask width passed to the memory-policy calls; covers any host's node ids.
_NODE_MASK_BITS = 1024
_THP_COVERAGE_WARN_RATIO = 0.90
_THP_SYSFS_DIR = "/sys/kernel/mm/transparent_hugepage"

# Keep mappings alive if CUDA refuses to release their registrations.
_failed_registrations: list[mmap.mmap] = []


def _clear_cuda_last_error() -> None:
    """Clear a sticky CUDA runtime error after a failed ``cudaHostRegister``."""
    candidates: list[str | None] = [
        None,
        "libcudart.so",
        "libcudart.so.13",
        "libcudart.so.12",
    ]
    found = ctypes.util.find_library("cudart")
    if found is not None and found not in candidates:
        candidates.append(found)
    if sys.platform == "linux":
        try:
            with open("/proc/self/maps", encoding="utf-8") as handle:
                for line in handle:
                    if "libcudart.so" in line:
                        path = line.strip().split()[-1]
                        if path.startswith("/") and path not in candidates:
                            candidates.append(path)
        except OSError:
            pass
    for lib_name in candidates:
        try:
            fn = getattr(ctypes.CDLL(lib_name), "cudaGetLastError", None)
            if fn is not None:
                fn.restype = ctypes.c_int
                fn()
                return
        except OSError:
            continue


def _thp_pmd_size_bytes() -> int | None:
    """Return the kernel's THP PMD page size from sysfs on Linux, else None."""
    if sys.platform != "linux":
        return None
    try:
        with open(
            os.path.join(_THP_SYSFS_DIR, "hpage_pmd_size"), encoding="utf-8"
        ) as handle:
            size = int(handle.read().strip())
            if size > 0:
                return size
    except (OSError, ValueError):
        return None
    return None


def _active_mthp_size_bytes(pmd_size: int) -> int | None:
    """Return the largest enabled mTHP size when PMD-sized THP is disabled."""
    pmd_kib = pmd_size // 1024
    try:
        with open(
            os.path.join(_THP_SYSFS_DIR, f"hugepages-{pmd_kib}kB", "enabled"),
            encoding="utf-8",
        ) as handle:
            if "[never]" not in handle.read():
                return None
    except OSError:
        return None
    best: int | None = None
    try:
        for entry in os.listdir(_THP_SYSFS_DIR):
            if not (entry.startswith("hugepages-") and entry.endswith("kB")):
                continue
            size_kib = int(entry[len("hugepages-") : -len("kB")])
            size_bytes = size_kib * 1024
            if size_bytes <= mmap.PAGESIZE or size_bytes >= pmd_size:
                continue
            try:
                with open(
                    os.path.join(_THP_SYSFS_DIR, entry, "enabled"), encoding="utf-8"
                ) as handle:
                    mode = handle.read()
            except OSError:
                continue
            if "[always]" in mode or "[madvise]" in mode or "[inherit]" in mode:
                if best is None or size_bytes > best:
                    best = size_bytes
    except (OSError, ValueError):
        return None
    return best


def hugepage_size_bytes() -> int | None:
    """Return the effective THP page size in bytes on Linux, else None.

    Prefers ``/sys/kernel/mm/transparent_hugepage/hpage_pmd_size`` over
    ``/proc/meminfo`` ``Hugepagesize`` so hosts booted with
    ``default_hugepagesz=1G`` still align to the 2 MiB THP granularity. On
    kernels where PMD-sized THP is explicitly disabled (e.g. 512 MiB PMDs on
    ``aarch64+64k``) while multi-size THP is enabled, returns the largest
    enabled mTHP size instead.
    """
    if sys.platform != "linux":
        return None
    pmd_size = _thp_pmd_size_bytes()
    if pmd_size is not None:
        mthp_size = _active_mthp_size_bytes(pmd_size)
        return mthp_size if mthp_size is not None else pmd_size
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("Hugepagesize:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        size_kib = int(parts[1])
                        if size_kib > 0:
                            return size_kib * 1024
                    break
    except (OSError, ValueError):
        return None
    return None


def _smaps_field_bytes(address: int, nbytes: int, field_prefix: str) -> int | None:
    """Return ``field_prefix`` sum in bytes for VMAs overlapping ``[address, address + nbytes)``."""
    if sys.platform != "linux" or nbytes <= 0:
        return None
    target_end = address + nbytes
    total_kib = 0
    matched_any = False
    in_range = False
    try:
        with open("/proc/self/smaps", encoding="utf-8") as handle:
            for line in handle:
                if "-" in line and " " in line and ":" not in line.split(" ", 1)[0]:
                    span = line.split(" ", 1)[0]
                    lo_s, hi_s = span.split("-", 1)
                    lo = int(lo_s, 16)
                    hi = int(hi_s, 16)
                    in_range = lo < target_end and hi > address
                    if in_range:
                        matched_any = True
                elif in_range and line.startswith(field_prefix):
                    parts = line.split()
                    if len(parts) >= 2:
                        total_kib += int(parts[1])
    except (OSError, ValueError):
        return None
    return total_kib * 1024 if matched_any else None


def smaps_anon_hugepages_bytes(address: int, nbytes: int) -> int | None:
    """Return ``AnonHugePages`` in bytes for VMAs overlapping ``[address, address + nbytes)``."""
    return _smaps_field_bytes(address, nbytes, "AnonHugePages:")


def smaps_shmem_hugepages_bytes(address: int, nbytes: int) -> int | None:
    """Return ``ShmemPmdMapped`` in bytes for VMAs overlapping ``[address, address + nbytes)``."""
    return _smaps_field_bytes(address, nbytes, "ShmemPmdMapped:")


def advise_hugepages_vma(region: mmap.mmap, nbytes: int) -> bool:
    """Best-effort ``MADV_HUGEPAGE`` on a whole mapping when large enough for THP."""
    if (
        sys.platform != "linux"
        or nbytes <= 0
        or not hasattr(region, "madvise")
        or not hasattr(mmap, "MADV_HUGEPAGE")
    ):
        return False
    hp_size = hugepage_size_bytes()
    if hp_size is None or hp_size <= mmap.PAGESIZE or nbytes < hp_size:
        return False
    try:
        region.madvise(mmap.MADV_HUGEPAGE)
        return True
    except OSError as exc:
        logger.debug(f"madvise(MADV_HUGEPAGE) skipped: {exc}")
        return False


def advise_and_populate_shmem(region: mmap.mmap, fd: int, nbytes: int) -> None:
    """Request THP and fault shared-memory pages through the live VMA.

    On Linux, ``posix_fallocate`` allocates tmpfs pages without a VMA, so it
    cannot see ``VM_HUGEPAGE`` when ``shmem_enabled=advise``. Faulting via
    ``MADV_POPULATE_WRITE`` while ``region`` carries ``MADV_HUGEPAGE`` lets the
    kernel allocate huge pages directly while preserving pre-allocation
    out-of-space checks (falling back to ``posix_fallocate`` on older kernels).
    """
    advised = advise_hugepages_vma(region, nbytes)
    if advised and hasattr(region, "madvise"):
        try:
            region.madvise(_MADV_POPULATE_WRITE)
            return
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.ENOSYS, errno.EPERM):
                raise
            logger.debug(
                f"madvise(MADV_POPULATE_WRITE) unavailable ({exc}); "
                "falling back to posix_fallocate"
            )
    os.posix_fallocate(fd, 0, nbytes)


def prefer_numa_nodes(
    address: int,
    nbytes: int,
    nodes: tuple[int, ...],
    *,
    warn_on_error: bool = False,
    log_label: str | None = None,
) -> None:
    """Apply a best-effort ``mbind`` NUMA placement policy before pages fault.

    Uses ``MPOL_LOCAL`` when ``nodes`` is empty, ``MPOL_PREFERRED`` for a
    single node, and ``MPOL_INTERLEAVE`` across multiple nodes. Unlike
    :func:`pages_on_node` (which uses ``MPOL_BIND`` for bounded KV-cache host
    arenas), large multi-dozen-GiB host tables such as PLE embeddings use
    ``MPOL_PREFERRED`` deliberately: pages still land on the GPU-local socket
    when capacity allows, while spilling gracefully rather than OOM-killing
    the worker if a single node cannot hold the entire table.
    """
    if sys.platform != "linux" or nbytes <= 0:
        return
    try:
        library = ctypes.util.find_library("numa")
        if library is None:
            raise OSError("libnuma is unavailable")
        bind = ctypes.CDLL(library, use_errno=True).mbind
        bind.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_uint,
        ]
        bind.restype = ctypes.c_int
        mask = None
        maxnode = 0
        policy = _MPOL_LOCAL
        if nodes:
            word_bits = ctypes.sizeof(ctypes.c_ulong) * 8
            words = max(1, (max(nodes) + 1 + word_bits - 1) // word_bits)
            mask = (ctypes.c_ulong * words)()
            for node in nodes:
                mask[node // word_bits] |= 1 << (node % word_bits)
            # Linux consumes maxnode - 1 bits from this bitmap.
            maxnode = words * word_bits + 1
            policy = _MPOL_PREFERRED if len(nodes) == 1 else _MPOL_INTERLEAVE
        if bind(address, nbytes, policy, mask, maxnode, 0) != 0:
            raise OSError(ctypes.get_errno(), f"mbind(policy={policy}) failed")
        if log_label:
            logger.info(f"{log_label} NUMA policy={policy}, GPU host nodes={nodes}")
    except (OSError, AttributeError) as exc:
        if warn_on_error:
            prefix = f"{log_label} " if log_label else ""
            logger.warning(f"Cannot set {prefix}NUMA policy: {exc!s}")
        else:
            logger.debug(f"Cannot set preferred NUMA policy: {exc}")


def prefer_local_numa(address: int, nbytes: int, numa_node: int | None) -> None:
    """Best-effort ``MPOL_PREFERRED`` placement on one node before pages fault."""
    if numa_node is None:
        return
    prefer_numa_nodes(address, nbytes, (numa_node,))


def allocate_exact_pinned_tensor(
    shape: tuple[int, ...],
    dtype,
    *,
    advise_hugepages: bool = True,
    numa_node: int | None = None,
):
    """Allocate a page-locked CPU tensor at its exact size with optional Linux THP.

    Bypasses PyTorch's caching host allocator (which rounds large pinned blocks
    up to powers of two) by backing the tensor with a dedicated anonymous
    mapping registered via ``cudaHostRegister``. When ``advise_hugepages`` is
    enabled and the table is at least one huge page, the mapping is aligned to
    the kernel's huge-page size and advised with ``MADV_HUGEPAGE`` before
    registration faults the pages.

    Falls back to ``torch.empty(..., pin_memory=True)`` on non-CUDA platforms
    or if registration fails.
    """
    import torch

    numel = math.prod(shape)
    element_size = torch.empty((), dtype=dtype).element_size()
    nbytes = numel * element_size
    if nbytes == 0 or torch.version.cuda is None:
        return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)

    reg_bytes = registered_host_bytes(nbytes)
    hp_size = hugepage_size_bytes() if advise_hugepages else None
    align_bytes = (
        hp_size
        if hp_size is not None and hp_size > mmap.PAGESIZE and reg_bytes >= hp_size
        else 0
    )
    backing: _RegisteredHostBuffer | None = None
    try:
        backing = _RegisteredHostBuffer(reg_bytes, align_bytes=align_bytes)
        if numa_node is not None:
            prefer_local_numa(backing.pointer, reg_bytes, numa_node)
        backing.register(reg_bytes, serialize=False, advise_hugepages=bool(align_bytes))
        if align_bytes:
            pmd_size = _thp_pmd_size_bytes()
            if pmd_size is None or align_bytes == pmd_size:
                coverable = (reg_bytes // align_bytes) * align_bytes
                huge_bytes = smaps_anon_hugepages_bytes(backing.pointer, reg_bytes)
                if huge_bytes is not None and coverable > 0:
                    ratio = huge_bytes / coverable
                    if ratio < _THP_COVERAGE_WARN_RATIO:
                        logger.warning(
                            f"Pinned host table ({nbytes / (1 << 30):.2f} GiB) THP coverage "
                            f"is {ratio * 100:.1f}% ({huge_bytes / (1 << 30):.2f}/"
                            f"{coverable / (1 << 30):.2f} GiB, hugepage={align_bytes >> 20} MiB). "
                            "Check /sys/kernel/mm/transparent_hugepage/enabled or host memory fragmentation."
                        )
                    else:
                        logger.info(
                            f"Pinned host table ({nbytes / (1 << 30):.2f} GiB) backed by THP: "
                            f"{ratio * 100:.1f}% ({huge_bytes / (1 << 30):.2f}/"
                            f"{coverable / (1 << 30):.2f} GiB, hugepage={align_bytes >> 20} MiB)"
                        )
            else:
                logger.info(
                    f"Pinned host table ({nbytes / (1 << 30):.2f} GiB) aligned for "
                    f"{align_bytes >> 20} MiB mTHP (PMD hugepage={pmd_size >> 20} MiB disabled)"
                )
        return (
            torch.frombuffer(
                backing, dtype=torch.uint8, count=nbytes, offset=backing.offset
            )
            .view(dtype)
            .view(shape)
        )
    except (OSError, RuntimeError) as exc:
        if backing is not None:
            try:
                backing.close()
            except BaseException:
                pass
        logger.warning(
            f"Exact-size pinned host allocation failed ({exc}); "
            "falling back to torch.empty(..., pin_memory=True)"
        )
        return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)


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

    def __new__(cls, nbytes: int, *, align_bytes: int = 0):
        total = nbytes + align_bytes if align_bytes > mmap.PAGESIZE else nbytes
        return super().__new__(
            cls, -1, total, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
        )

    def __init__(self, nbytes: int, *, align_bytes: int = 0):
        import torch

        base = ctypes.addressof(ctypes.c_char.from_buffer(self))
        self._offset = (-base) % align_bytes if align_bytes > mmap.PAGESIZE else 0
        self._length = nbytes
        self._pointer = base + self._offset
        self._registered: list[int] = []
        self._torch = torch
        self._runtime = torch.cuda.cudart()
        self._device = torch.cuda.current_device()

    @property
    def offset(self) -> int:
        return self._offset

    @property
    def pointer(self) -> int:
        return self._pointer

    def register(
        self,
        chunk_bytes: int,
        *,
        serialize: bool,
        advise_hugepages: bool = False,
    ) -> None:
        if (
            advise_hugepages
            and hasattr(self, "madvise")
            and hasattr(mmap, "MADV_HUGEPAGE")
        ):
            try:
                self.madvise(mmap.MADV_HUGEPAGE, self._offset, self._length)
            except OSError as exc:
                logger.debug(f"madvise(MADV_HUGEPAGE) skipped: {exc}")
        # This is host-memory lifetime management, not a kernel dispatch. The
        # CUDA-only option deliberately bypasses the caching host allocator.
        with _host_register_lock() if serialize else nullcontext():
            try:
                for offset in range(0, self._length, chunk_bytes):
                    size = min(chunk_bytes, self._length - offset)
                    result = self._runtime.cudaHostRegister(
                        self._pointer + offset, size, 0
                    )
                    if int(result):
                        _clear_cuda_last_error()
                        raise RuntimeError(
                            f"cudaHostRegister failed: offset={offset}, bytes={size}, "
                            f"total={self._length}, status={result}"
                        )
                    self._registered.append(self._pointer + offset)
            except BaseException:
                self._unregister()
                raise
        logger.info(
            f"Registered Host buffer: bytes={self._length}, "
            f"chunk_bytes={chunk_bytes}, chunks={len(self._registered)}, "
            f"serialize={serialize}, advise_hugepages={advise_hugepages}"
        )

    def _unregister(self) -> None:
        if not self._registered:
            return
        if sys.is_finalizing():
            self._registered.clear()
            return
        with self._torch.cuda.device(self._device):
            self._torch.cuda.synchronize(self._device)
            while self._registered:
                pointer = self._registered[-1]
                result = self._runtime.cudaHostUnregister(pointer)
                if int(result):
                    _clear_cuda_last_error()
                    raise RuntimeError(f"cudaHostUnregister failed: status={result}")
                self._registered.pop()

    def close(self) -> None:
        self._unregister()
        if not self.closed:
            super().close()

    def __del__(self):
        if sys.is_finalizing():
            return
        try:
            self.close()
        except BaseException:
            # Never unmap memory that CUDA may still access after an error.
            _failed_registrations.append(self)
            logger.exception("Could not release registered Host mapping")
