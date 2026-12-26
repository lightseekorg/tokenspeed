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
import errno
import logging
import math
import mmap
import os
import stat
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import cache
from time import sleep
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

HOST_BUFFER_ALIGNMENT_BYTES = 4096
DEFAULT_HOST_REGISTER_CHUNK_BYTES = 128 << 20
_MAX_SCHEDULER_BLOCK_ID = (1 << 31) - 1
logger = logging.getLogger(__name__)

_KV_MEMORY_HINT = "lower host_gb in --kv-offload-config (remember host_gb is per rank)"
_MPOL_BIND = 2
_MADV_COLLAPSE = 25
# MADV_COLLAPSE fails with EAGAIN or ENOMEM while no free huge page can be
# made; the reclaim it starts can free one for a later attempt. It fails with
# EINVAL when it meets a page that is not present, which a page being migrated
# is until its migration ends.
_RETRYABLE_COLLAPSE_ERRORS = (errno.EAGAIN, errno.ENOMEM, errno.EINVAL)
_COLLAPSE_ATTEMPTS = 10
_COLLAPSE_RETRY_SECONDS = 1.0
# x86-64's PMD page, the transparent huge page the launcher's glibc tunable maps.
_HUGE_PAGE_BYTES = 2 << 20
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
_PREFAULT_MAX_THREADS = 8
_PREFAULT_MIN_SLICE_BYTES = 16 << 20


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
    # Active/Inactive file pages minus Dirty/Writeback and half of
    # SReclaimable can be reclaimed locally under MPOL_BIND; pinned/Unevictable
    # pages are excluded. Shmem is swap-backed on Linux anon LRUs and is
    # already excluded from Active(file)/Inactive(file).
    clean_file_kb = max(
        0,
        fields_kb.get("Active(file)", 0)
        + fields_kb.get("Inactive(file)", 0)
        - fields_kb.get("Dirty", 0)
        - fields_kb.get("Writeback", 0),
    )
    reclaimable_kb = free_kb + clean_file_kb + fields_kb.get("SReclaimable", 0) // 2
    return total_kb * 1024, min(total_kb, reclaimable_kb) * 1024


def _cgroup_hard_memory_bytes() -> tuple[int, int, str] | None:
    """Return ``(limit_bytes, available_bytes, scope)`` for the tightest prefault budget.

    Compare levels after reserving headroom, but return the original counters
    so sizing and allocation checks each deduct the reserve exactly once.
    Only hard limits (``memory.max`` on cgroup v2, ``memory.limit_in_bytes``
    on cgroup v1) count. Exclude dirty and writeback pages from reclaimable
    cache and ignore soft ``memory.high`` thresholds.
    """
    from tokenspeed.runtime.cache.transfer.lanes import (
        _CGROUP_V1_UNLIMITED,
        _memory_cgroup_dirs,
        _read_cgroup_int,
    )

    hard_files = {
        "v2": (
            "memory.max",
            "memory.current",
            ("active_file", "inactive_file"),
            ("file_dirty", "file_writeback"),
        ),
        "v1": (
            "memory.limit_in_bytes",
            "memory.usage_in_bytes",
            ("total_active_file", "total_inactive_file"),
            ("total_dirty", "total_writeback"),
        ),
    }
    tightest: tuple[int, int, str] | None = None
    least_room: int | None = None
    for version, directory, mount in _memory_cgroup_dirs():
        limit_name, usage_name, file_keys, dirty_keys = hard_files[version]
        while True:
            limit = _read_cgroup_int(directory / limit_name)
            usage = _read_cgroup_int(directory / usage_name)
            if (
                limit is not None
                and 0 < limit < _CGROUP_V1_UNLIMITED
                and usage is not None
            ):
                stat_map: dict[str, int] = {}
                try:
                    for line in (directory / "memory.stat").read_text().splitlines():
                        parts = line.split()
                        if len(parts) == 2:
                            stat_map[parts[0]] = int(parts[1])
                except (OSError, ValueError):
                    pass
                clean_file = max(
                    0,
                    sum(stat_map.get(k, 0) for k in file_keys)
                    - sum(stat_map.get(k, 0) for k in dirty_keys),
                )
                available = max(0, limit - max(0, usage - clean_file))
                room = available - _prefault_reserve_bytes(limit)
                if least_room is None or room < least_room:
                    least_room = room
                    tightest = (limit, available, f"cgroup {version} {directory}")
            if directory == mount or directory.parent == directory:
                break
            directory = directory.parent
    return tightest


@contextmanager
def host_prefault_lock(numa_node: int | None) -> Iterator[None]:
    """Serialize Host prefaulting per NUMA node (and per cgroup when capped).

    Lock ordering is always ``cgroup -> node`` so sibling ranks on different
    NUMA nodes inside the same container cannot deadlock.
    """
    node = "default" if numa_node is None else numa_node
    cgroup_lock = (
        _host_register_lock("tokenspeed-host-prefault-cgroup.lock")
        if _cgroup_hard_memory_bytes() is not None
        else nullcontext()
    )
    with cgroup_lock, _host_register_lock(f"tokenspeed-host-prefault-node-{node}.lock"):
        yield


def _prefault_reserve_bytes(total_bytes: int) -> int:
    return min(_HOST_HEADROOM_CAP_BYTES, total_bytes // 20)


def _prefault_host_memory_bytes(numa_node: int | None) -> tuple[int, int, str] | None:
    """Read the same memory scope for sizing and the locked prefault check."""
    if numa_node is not None:
        info = _numa_node_memory_bytes(numa_node)
        if info is None:
            return None
        return (*info, f"NUMA node {numa_node}")
    try:
        import psutil

        vm = psutil.virtual_memory()
        return int(vm.total), int(vm.available), "Host"
    except Exception:
        return None


def host_prefault_share(
    *, numa_node: int | None, ranks_on_numa_node: int, nprocs_per_node: int
) -> tuple[int, str] | None:
    """Split each shared limit after setting aside its prefault reserve once."""
    shares = []
    host_ranks = ranks_on_numa_node if numa_node is not None else nprocs_per_node
    for limit, ranks in (
        (_prefault_host_memory_bytes(numa_node), host_ranks),
        (_cgroup_hard_memory_bytes(), nprocs_per_node),
    ):
        if limit is None:
            continue
        total, available, scope = limit
        room = max(0, available - _prefault_reserve_bytes(total))
        shares.append((room // ranks, f"{scope} prefault budget"))
    return min(shares, default=None)


def check_host_memory_available(
    required_bytes: int,
    *,
    numa_node: int | None,
    config_hint: str = _KV_MEMORY_HINT,
) -> None:
    """Reject a Host allocation before prefaulting can trigger Linux OOM.

    When ``numa_node`` is set, checks that node's local reclaimable memory
    (matching ``MPOL_BIND`` semantics) rather than aggregate cross-NUMA RAM.
    When running under a hard container memory cgroup limit, checks that cap
    too and fails on whichever bound is tighter.
    """
    if required_bytes <= 0:
        return
    for limit in (_prefault_host_memory_bytes(numa_node), _cgroup_hard_memory_bytes()):
        if limit is None:
            continue
        total_bytes, available_bytes, scope = limit
        if total_bytes <= 0:
            continue
        reserve_bytes = _prefault_reserve_bytes(total_bytes)
        if required_bytes + reserve_bytes > available_bytes:
            raise MemoryError(
                f"{scope} has {available_bytes / (1 << 30):.2f} GiB available "
                f"(total {total_bytes / (1 << 30):.2f} GiB), which cannot safely "
                f"pin {required_bytes / (1 << 30):.2f} GiB while keeping "
                f"{reserve_bytes / (1 << 30):.2f} GiB headroom; {config_hint}"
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


def pinned_pages_movable() -> bool:
    """Whether the PyTorch pinned allocator's buffers are movable host pages.

    True when the allocator page-locks by registration (the ROCm launcher's
    default, ``ROCM_HOST_REGISTRATION_DEFAULT`` in
    ``tokenspeed.runtime.utils.launcher``) on a platform whose registered
    pages the kernel can still migrate.
    """
    import torch
    from tokenspeed_kernel.platform import current_platform

    if (
        not current_platform().registered_host_pages_movable
        or torch.cuda.get_allocator_backend() != "native"
    ):
        return False
    settings = torch.cuda.memory._snapshot()["allocator_settings"]
    return bool(
        settings.get(
            "pinned_use_cuda_host_register",
            settings.get("pinned_use_hip_host_register", False),
        )
    )


def _mapping_huge_page_bytes(address: int) -> tuple[int, int]:
    """``(size, AnonHugePages)`` in bytes of the mapping that holds ``address``."""
    inside, size, huge = False, 0, 0
    with open("/proc/self/smaps") as smaps:
        for line in smaps:
            field = line.split()
            if "-" in field[0] and not field[0].endswith(":"):
                low, high = (int(bound, 16) for bound in field[0].split("-"))
                if inside:
                    break
                inside, size = low <= address < high, high - low
            elif inside and field[0] == "AnonHugePages:":
                huge = int(field[1]) << 10
    return size, huge


def collapse_to_huge_pages(buffer, *, purpose: str) -> None:
    """Back the 2 MiB-aligned interior of a movable pinned ``buffer`` with
    transparent huge pages before it serves.

    Compaction migrates movable 4 KiB pages but not huge pages, and each
    migration of a registered page suspends the rank's GPU queues while the
    driver revalidates the whole registration: seconds for a large Host
    cache. The launcher already has glibc map such buffers with huge pages;
    the pages faulted while the host had no free huge page stay 4 KiB, and
    ``MADV_COLLAPSE`` (Linux 6.1+) replaces them now. It fails while no free
    huge page can be made or while one of the pages is being migrated, and
    both can pass, so it is retried a few times a second apart; a few hundred
    MiB left in 4 KiB pages still cost their rank a multi-second stall each
    time compaction moves one.

    Args:
        buffer: A pinned CPU tensor from the PyTorch allocator, whose pages
            ``pinned_pages_movable`` says are movable.
        purpose: Names the buffer in the log.

    A kernel without ``MADV_COLLAPSE`` (before Linux 6.1) only warns: the
    launcher's registration default needs it, so only an explicitly chosen
    registration gets here, and its 4 KiB pages stay movable.

    Raises:
        OSError: ``MADV_COLLAPSE`` failed for a reason that a retry cannot
            change, including an ``EINVAL`` that outlasts the retries in a
            mapping with no huge page. The other errors in
            ``_RETRYABLE_COLLAPSE_ERRORS`` that outlast them are logged
            instead, with the coverage reached.
    """
    import time

    # Imported here: tokenspeed.runtime.utils imports this module, so a
    # module-level import would be circular.
    from tokenspeed.runtime.utils import launcher

    start = buffer.data_ptr()
    stop = start + buffer.numel() * buffer.element_size()
    begin = -(-start // _HUGE_PAGE_BYTES) * _HUGE_PAGE_BYTES
    end = stop // _HUGE_PAGE_BYTES * _HUGE_PAGE_BYTES
    if end <= begin:
        return
    if not launcher.kernel_supports_madv_collapse(launcher.KERNEL_OSRELEASE):
        logger.warning(
            f"{purpose}: this kernel has no MADV_COLLAPSE (Linux 6.1+), so the "
            "pages faulted without a free huge page stay 4 KiB, and each "
            "migration of one will stall this rank"
        )
        return
    libc = ctypes.CDLL(None, use_errno=True)
    began = time.monotonic()
    for attempt in range(1, _COLLAPSE_ATTEMPTS + 1):
        failed = libc.madvise(
            ctypes.c_void_p(begin), ctypes.c_size_t(end - begin), _MADV_COLLAPSE
        )
        error = ctypes.get_errno() if failed else 0
        if error not in _RETRYABLE_COLLAPSE_ERRORS or attempt == _COLLAPSE_ATTEMPTS:
            break
        time.sleep(_COLLAPSE_RETRY_SECONDS)
    size, huge = _mapping_huge_page_bytes(start)
    coverage = (
        f"{huge / (1 << 30):.1f} of {size / (1 << 30):.1f} GiB in huge pages "
        f"after {attempt} MADV_COLLAPSE calls in {time.monotonic() - began:.1f} s"
    )
    # The kernel also returns EINVAL for a mapping that cannot take huge pages.
    # One that already holds some can, so there EINVAL only means pages left over.
    if error in (errno.EAGAIN, errno.ENOMEM) or (error == errno.EINVAL and huge):
        logger.warning(
            f"{purpose}: {coverage}; MADV_COLLAPSE left the rest in 4 KiB pages "
            f"({os.strerror(error)}), whose migrations will stall this rank"
        )
    elif error:
        raise OSError(error, f"MADV_COLLAPSE of {purpose} failed: {os.strerror(error)}")
    else:
        logger.info(f"{purpose}: {coverage}")


class HostCacheSleep:
    """Registered pools owned by one rank, released after its scheduler clears."""

    def __init__(self, numa_node: int | None):
        self.numa_node = numa_node
        self._buffers: list[_RegisteredHostBuffer] = []

    def track(self, backing: _RegisteredHostBuffer) -> None:
        self._buffers.append(backing)

    def release(self) -> None:
        """The caller must fence the device and all transfers first."""
        for backing in self._buffers:
            backing.release(synchronized=True)

    def restore(self) -> None:
        """Re-pin empty pages at the same addresses before the rank can wake."""
        restore_registered_host_buffers(
            [
                (str(i), buf)
                for i, buf in enumerate(self._buffers)
                if buf._state != "pinned"
            ],
            numa_node=self.numa_node,
        )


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
    sleep_buffers: HostCacheSleep | None = None,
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
    Mappings tracked by ``sleep_buffers`` always prefault so each wake checks
    the current memory budget under the same lock as initial allocation.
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
            prefault=prefault or sleep_buffers is not None,
        )
        if sleep_buffers is not None:
            sleep_buffers.track(backing)
        tensor = torch.frombuffer(backing, dtype=torch.uint8, count=nbytes)
        tensor._registered_backing = backing
        return tensor
    if sleep_buffers is not None:
        raise ValueError("Host cache sleep requires registered buffers")
    padding = HOST_BUFFER_ALIGNMENT_BYTES - 1 if align else 0
    with pages_on_node(numa_node):
        backing = torch.empty(nbytes + padding, dtype=torch.uint8, pin_memory=True)
        if pinned_pages_movable():
            collapse_to_huge_pages(
                backing, purpose=f"{nbytes / 1e9:.2f} GB pinned Host buffer"
            )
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
    config_hint: str = _KV_MEMORY_HINT,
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
    lock = host_prefault_lock(numa_node) if prefault else nullcontext()
    with pages_on_node(numa_node):
        with lock:
            mapped_bytes = registered_host_bytes(nbytes)
            if prefault:
                check_host_memory_available(
                    mapped_bytes, numa_node=numa_node, config_hint=config_hint
                )
            backing = _RegisteredHostBuffer(mapped_bytes)
            if prefault:
                try:
                    address = ctypes.addressof(ctypes.c_char.from_buffer(backing))
                    _prefault_mapping(address, len(backing), numa_node=numa_node)
                except BaseException:
                    backing.close()
                    raise
        try:
            backing.register(
                register_chunk_bytes,
                serialize=serialize,
                numa_node=numa_node,
                chunk_alignment_bytes=chunk_alignment_bytes,
                min_chunk_bytes=min_chunk_bytes,
            )
        except BaseException:
            if not backing._registered:
                backing.close()
            raise
        backing._restore_spec = (
            register_chunk_bytes,
            serialize,
            chunk_alignment_bytes,
            min_chunk_bytes,
            numa_node,
            prefault,
        )
    return backing


def allocate_registered_host_buffers(
    specs: list[tuple[str, int, int, bool, int, int | None]],
    *,
    numa_node: int | None,
    device: str | object,
    prefault: bool = True,
) -> dict[str, _RegisteredHostBuffer]:
    """Prefault a rank's Host regions under one NUMA/cgroup lock, then register.

    Holding the prefault lock across the rank's entire batch prevents sibling
    ranks on the same NUMA node or container cgroup from passing aggregate RAM
    checks concurrently and interleaving into OOM, while releasing the prefault
    lock before ``cudaHostRegister`` avoids nesting with the global registration
    lock.
    """
    import torch

    if not specs:
        return {}
    if torch.version.cuda is None:
        raise ValueError("Chunked Host registration requires NVIDIA CUDA")
    validated: list[tuple[str, int, int, bool, int, int]] = []
    for (
        region_id,
        nbytes,
        register_chunk_bytes,
        serialize,
        chunk_alignment_bytes,
        min_chunk_bytes,
    ) in specs:
        if nbytes <= 0 or register_chunk_bytes <= 0:
            raise ValueError("Registered Host size and chunk size must be positive")
        if (
            chunk_alignment_bytes <= 0
            or chunk_alignment_bytes % mmap.PAGESIZE
            or register_chunk_bytes % chunk_alignment_bytes
        ):
            raise ValueError(
                "Host registration chunks must respect OS-page and DMA alignment"
            )
        resolved_min = (
            chunk_alignment_bytes if min_chunk_bytes is None else min_chunk_bytes
        )
        if (
            not chunk_alignment_bytes <= resolved_min <= register_chunk_bytes
            or resolved_min % chunk_alignment_bytes
        ):
            raise ValueError(
                "Minimum Host registration chunk must be aligned and fit the initial chunk"
            )
        validated.append(
            (
                region_id,
                nbytes,
                register_chunk_bytes,
                serialize,
                chunk_alignment_bytes,
                resolved_min,
            )
        )

    do_prefault = prefault or numa_node is not None
    lock = host_prefault_lock(numa_node) if do_prefault else nullcontext()
    created: list[tuple[str, _RegisteredHostBuffer, int, bool, int, int]] = []
    with pages_on_node(numa_node):
        with torch.cuda.device(device):
            try:
                with lock:
                    total_mapped = sum(
                        registered_host_bytes(nbytes)
                        for _, nbytes, _, _, _, _ in validated
                    )
                    if do_prefault:
                        check_host_memory_available(total_mapped, numa_node=numa_node)
                    for (
                        region_id,
                        nbytes,
                        chunk_bytes,
                        serialize,
                        alignment,
                        min_chunk,
                    ) in validated:
                        backing = _RegisteredHostBuffer(registered_host_bytes(nbytes))
                        created.append(
                            (
                                region_id,
                                backing,
                                chunk_bytes,
                                serialize,
                                alignment,
                                min_chunk,
                            )
                        )
                        if do_prefault:
                            address = ctypes.addressof(
                                ctypes.c_char.from_buffer(backing)
                            )
                            _prefault_mapping(
                                address, len(backing), numa_node=numa_node
                            )
                for (
                    _region_id,
                    backing,
                    chunk_bytes,
                    serialize,
                    alignment,
                    min_chunk,
                ) in created:
                    backing.register(
                        chunk_bytes,
                        serialize=serialize,
                        numa_node=numa_node,
                        chunk_alignment_bytes=alignment,
                        min_chunk_bytes=min_chunk,
                    )
                    backing._restore_spec = (
                        chunk_bytes,
                        serialize,
                        alignment,
                        min_chunk,
                        numa_node,
                        do_prefault,
                    )
            except BaseException:
                for _region_id, backing, *_ in reversed(created):
                    try:
                        backing.discard()
                    except Exception:
                        logger.exception(
                            "Could not roll back Host buffer after allocation failure"
                        )
                raise
    return {region_id: backing for region_id, backing, *_ in created}


def restore_registered_host_buffers(
    items: list[tuple[str, _RegisteredHostBuffer]],
    *,
    numa_node: int | None,
) -> set[str]:
    """Re-fault a rank's released Host regions under one lock, then re-pin."""
    if not items:
        return set()
    specs: list[tuple[str, _RegisteredHostBuffer, bool]] = []
    for region_id, backing in items:
        if backing._state == "failed":
            raise RuntimeError(
                f"registered Host buffer {region_id!r} cannot be restored after a failure"
            )
        if backing._restore_spans_spec is not None:
            needs_region_prefault = backing._restore_spans_spec[3]
        elif backing._restore_spec is not None:
            needs_region_prefault = backing._restore_spec[5]
        else:
            raise RuntimeError(
                f"registered Host buffer {region_id!r} cannot be restored"
            )
        specs.append((region_id, backing, needs_region_prefault))

    needs_prefault = any(prefault for _, _, prefault in specs)
    lock = host_prefault_lock(numa_node) if needs_prefault else nullcontext()
    prefaulted: list[_RegisteredHostBuffer] = []
    restored: list[tuple[str, _RegisteredHostBuffer]] = []
    with pages_on_node(numa_node):
        try:
            with lock:
                if needs_prefault:
                    total_bytes = sum(len(backing) for _, backing, _ in specs)
                    check_host_memory_available(total_bytes, numa_node=numa_node)
                for _region_id, backing, prefault in specs:
                    if prefault:
                        address = ctypes.addressof(ctypes.c_char.from_buffer(backing))
                        prefaulted.append(backing)
                        _prefault_mapping(address, len(backing), numa_node=numa_node)
            for region_id, backing, _prefault in specs:
                if backing.restore(prefaulted=True):
                    restored.append((region_id, backing))
        except BaseException:
            restored_ids = {region_id for region_id, _ in restored}
            for region_id, backing in reversed(restored):
                try:
                    backing.release(synchronized=True)
                except Exception:
                    logger.exception(
                        f"Could not roll back restored Host buffer {region_id!r}"
                    )
            for region_id, backing, _spec in specs:
                if (
                    region_id not in restored_ids
                    and backing in prefaulted
                    and not backing._registered
                ):
                    try:
                        backing.madvise(mmap.MADV_DONTNEED)
                    except Exception:
                        logger.exception(
                            f"Could not discard prefaulted Host buffer {region_id!r}"
                        )
            raise
    return {region_id for region_id, _ in restored}


def _prefault_mapping(address: int, size: int, *, numa_node: int | None) -> None:
    """Fault anonymous pages across bounded threads while keeping NUMA binding."""
    if size <= 0:
        return
    workers = min(
        _PREFAULT_MAX_THREADS,
        os.cpu_count() or 1,
        size // _PREFAULT_MIN_SLICE_BYTES,
    )
    page = mmap.PAGESIZE
    slice_bytes = ((size // workers) // page) * page if workers > 1 else 0
    if workers <= 1 or slice_bytes <= 0:
        ctypes.memset(address, 0, size)
        return
    errors: list[BaseException] = []

    def _fault_slice(start: int, length: int) -> None:
        try:
            with pages_on_node(numa_node):
                ctypes.memset(start, 0, length)
        except BaseException as exc:
            errors.append(exc)

    threads: list[threading.Thread] = []
    try:
        for idx in range(1, workers):
            offset = idx * slice_bytes
            length = size - offset if idx == workers - 1 else slice_bytes
            thread = threading.Thread(
                target=_fault_slice,
                args=(address + offset, length),
                daemon=True,
            )
            thread.start()
            threads.append(thread)
        ctypes.memset(address, 0, slice_bytes)
    finally:
        for thread in threads:
            thread.join()
    if errors:
        raise errors[0]


@cache
def _load_libnuma():
    library = ctypes.util.find_library("numa")
    if library is None:
        return None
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
    numa = _numa_library(numa_node)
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
    _bind_to_node(_numa_library(numa_node), numa_node)


def numa_binding_available() -> bool:
    """Whether this process may bind Host memory to a node: libnuma is present and
    the memory-policy calls are permitted, which a container's default seccomp
    profile denies without ``CAP_SYS_NICE``."""
    numa = _load_libnuma()
    return numa is not None and _memory_policy_permitted(numa)


def memory_policy_denied() -> bool:
    """Whether libnuma is present but the memory-policy calls are not permitted."""
    numa = _load_libnuma()
    return numa is not None and not _memory_policy_permitted(numa)


def _memory_policy_permitted(numa: ctypes.CDLL) -> bool:
    mode = ctypes.c_int()
    return numa.get_mempolicy(ctypes.byref(mode), None, 0, None, 0) == 0


def _numa_library(numa_node: int) -> ctypes.CDLL:
    numa = _load_libnuma()
    if numa is None:
        raise OSError(f"binding Host memory to NUMA node {numa_node} needs libnuma")
    return numa


def _bind_to_node(numa: ctypes.CDLL, numa_node: int) -> None:
    word_bits = ctypes.sizeof(ctypes.c_ulong) * 8
    bound = (ctypes.c_ulong * (_NODE_MASK_BITS // word_bits))()
    bound[numa_node // word_bits] = 1 << (numa_node % word_bits)
    if numa.set_mempolicy(_MPOL_BIND, bound, _NODE_MASK_BITS + 1):
        raise OSError(ctypes.get_errno(), f"binding to NUMA node {numa_node} failed")


@dataclass(frozen=True, slots=True)
class RegistrationSpan:
    """One contiguous OS-page-aligned registration region inside an mmap.

    Each span is registered independently in chunks aligned to
    ``alignment_bytes``, guaranteeing that span boundaries (such as Multi-Plane
    ``HostArena`` plane boundaries) always fall on exact CUDA registration
    boundaries and that no block or parent ever spans two registrations.
    """

    offset_bytes: int
    size_bytes: int
    chunk_bytes: int
    alignment_bytes: int
    min_chunk_bytes: int


def plane_registration_spans(
    plane_sizes: Sequence[tuple[int, int]],
    *,
    target_chunk_bytes: int = DEFAULT_HOST_REGISTER_CHUNK_BYTES,
) -> tuple[RegistrationSpan, ...]:
    """Compute CUDA registration spans for contiguous Host planes.

    Args:
        plane_sizes: ``(plane_bytes_per_lcm_block, plane_total_bytes)`` per
            plane, in ascending arena offset order.
        target_chunk_bytes: Desired maximum ``cudaHostRegister`` chunk size in
            bytes. Each span rounds down to a multiple of
            ``lcm(plane_bytes_per_lcm_block, OS_PAGE)`` (at least one unit).

    Returns:
        Contiguous :class:`RegistrationSpan` tuples partitioning the mapped
        buffer. When every plane's total size is a positive multiple of
        ``lcm(plane_bytes_per_lcm_block, OS_PAGE)``, each plane gets its own
        span so every plane boundary lands on an exact registration boundary.
        Otherwise (e.g., sub-page synthetic unit-test planes), returns a single
        span covering the page-rounded total buffer aligned to the LCM of all
        plane parent sizes and ``OS_PAGE``.
    """
    if not plane_sizes:
        raise ValueError("plane_sizes must be non-empty")
    if target_chunk_bytes <= 0:
        raise ValueError("target_chunk_bytes must be positive")
    page = mmap.PAGESIZE
    for unit_bytes, total_bytes in plane_sizes:
        if unit_bytes <= 0 or total_bytes <= 0:
            raise ValueError("plane unit and total sizes must be positive")
    per_plane_aligned = all(
        total_bytes % math.lcm(unit_bytes, page) == 0
        for unit_bytes, total_bytes in plane_sizes
    )
    if per_plane_aligned:
        spans: list[RegistrationSpan] = []
        offset = 0
        for unit_bytes, total_bytes in plane_sizes:
            alignment = math.lcm(unit_bytes, page)
            chunk = max(1, target_chunk_bytes // alignment) * alignment
            spans.append(
                RegistrationSpan(
                    offset_bytes=offset,
                    size_bytes=total_bytes,
                    chunk_bytes=chunk,
                    alignment_bytes=alignment,
                    min_chunk_bytes=alignment,
                )
            )
            offset += total_bytes
        return tuple(spans)
    total_mapped = registered_host_bytes(sum(total for _, total in plane_sizes))
    alignment = page
    for unit_bytes, _ in plane_sizes:
        alignment = math.lcm(alignment, unit_bytes)
    chunk = max(1, target_chunk_bytes // alignment) * alignment
    return (
        RegistrationSpan(
            offset_bytes=0,
            size_bytes=total_mapped,
            chunk_bytes=chunk,
            alignment_bytes=alignment,
            min_chunk_bytes=alignment,
        ),
    )


def ranks_on_numa_node(numa_node: int | None, nprocs_per_node: int, cpu_group) -> int:
    """Count local ranks sharing this NUMA node."""
    if cpu_group is None or nprocs_per_node == 1:
        return nprocs_per_node
    import torch

    # Even ranks without a NUMA binding must join the collective. World
    # ranks are contiguous by host and NUMA IDs repeat on different hosts.
    local = torch.tensor(
        [numa_node if numa_node is not None else -1], dtype=torch.int64
    )
    nodes = torch.empty(torch.distributed.get_world_size(cpu_group), dtype=torch.int64)
    torch.distributed.all_gather_into_tensor(nodes, local, group=cpu_group)
    rank = torch.distributed.get_rank(cpu_group)
    start = rank - rank % nprocs_per_node
    return int((nodes[start : start + nprocs_per_node] == local).sum().item())


def resolve_host_numa_node(device: str | torch.device) -> int | None:
    """Return the host NUMA node local to ``device``, or None on CPU/unknown."""
    import torch

    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        return None
    from tokenspeed_kernel import host_memory

    device_index = (
        target.index if target.index is not None else torch.cuda.current_device()
    )
    return host_memory.host_numa_node(device_index)


@dataclass(frozen=True, slots=True)
class HostDramBudget:
    """Resolved per-rank Host DRAM budget and cluster-agreed parent capacity."""

    numa_node: int | None
    rank_available_bytes: int
    budget_bytes: int
    limiting_scope: str
    num_host_lcm_blocks: int
    allocated_bytes: int


class HostDramAllocator:
    """Unified NUMA-aware Host DRAM budget resolver and pinned buffer allocator.

    Unifies local NUMA node availability, hard cgroup limits, per-rank sharing,
    Gloo ``all_reduce(MIN)`` capacity agreement, and single-mmap chunked
    ``MPOL_BIND + cudaHostRegister`` allocation behind one allocator shared by
    ``HostCacheStorage`` and Host cache consumers.
    """

    def __init__(
        self,
        *,
        device: str | torch.device,
        numa_node: int | None,
        nprocs_per_node: int = 1,
        ranks_per_numa_node: int | None = None,
        register_chunk_bytes: int = DEFAULT_HOST_REGISTER_CHUNK_BYTES,
        register_serialize: bool = True,
    ) -> None:
        if nprocs_per_node <= 0:
            raise ValueError("nprocs_per_node must be positive")
        if ranks_per_numa_node is not None and ranks_per_numa_node <= 0:
            raise ValueError("ranks_per_numa_node must be positive")
        if register_chunk_bytes < 0:
            raise ValueError("register_chunk_bytes must be nonnegative")
        if register_serialize and not register_chunk_bytes:
            raise ValueError(
                "register_serialize requires a positive register_chunk_bytes"
            )
        self.device: str = str(device)
        self.numa_node: int | None = numa_node
        self.nprocs_per_node: int = int(nprocs_per_node)
        self.ranks_per_numa_node: int = (
            int(ranks_per_numa_node)
            if ranks_per_numa_node is not None
            else int(nprocs_per_node)
        )
        self.register_chunk_bytes: int = int(register_chunk_bytes)
        self.register_serialize: bool = bool(register_serialize)

    def available_rank_bytes(
        self,
        *,
        headroom_bytes: int,
        reserved_bytes: int = 0,
    ) -> tuple[int, str]:
        """Return ``(available_bytes, limiting_scope)`` for this rank.

        Checks the GPU-local NUMA node's reclaimable memory (divided by
        ``ranks_per_numa_node``) and the tightest hard cgroup limit (divided by
        ``nprocs_per_node``), takes the tighter bound, and subtracts
        ``headroom_bytes + reserved_bytes``.
        """
        if headroom_bytes < 0:
            raise ValueError("headroom_bytes must be nonnegative")
        if reserved_bytes < 0:
            raise ValueError("reserved_bytes must be nonnegative")

        candidates: list[tuple[int, str]] = []
        if self.numa_node is not None:
            numa_info = _numa_node_memory_bytes(self.numa_node)
            if numa_info is not None:
                numa_total, numa_avail = numa_info
                numa_room = max(0, numa_avail - _prefault_reserve_bytes(numa_total))
                candidates.append(
                    (
                        numa_room // self.ranks_per_numa_node,
                        f"NUMA node {self.numa_node}",
                    )
                )
        if not candidates:
            import psutil

            vm = psutil.virtual_memory()
            host_room = max(
                0, int(vm.available) - _prefault_reserve_bytes(int(vm.total))
            )
            candidates.append((host_room // self.nprocs_per_node, "host (psutil)"))
        cgroup_info = _cgroup_hard_memory_bytes()
        if cgroup_info is not None:
            cgroup_limit, cgroup_avail, cgroup_scope = cgroup_info
            cgroup_room = max(0, cgroup_avail - _prefault_reserve_bytes(cgroup_limit))
            candidates.append((cgroup_room // self.nprocs_per_node, cgroup_scope))

        tightest_share, scope = min(candidates, key=lambda item: item[0])
        available = max(0, tightest_share - headroom_bytes - reserved_bytes)
        return available, scope

    def resolve_num_lcm_blocks(
        self,
        *,
        lcm_block_bytes: int,
        explicit_budget_bytes: int | None,
        headroom_bytes: int,
        reserved_bytes: int = 0,
        reserve_null_parent: bool = True,
        max_packing: int = 1,
        max_lcm_blocks: int | None = None,
        world_cpu_group=None,
    ) -> HostDramBudget:
        """Resolve cluster-agreed ``num_host_lcm_blocks`` under NUMA & cgroup limits.

        When ``world_cpu_group`` is provided, executes Gloo ``all_reduce(MIN)``
        so every rank reads its available Host memory before any rank starts
        prefaulting/pinning and every mirrored scheduler sees the exact same
        parent count. If ``explicit_budget_bytes`` exceeds any rank's available
        memory, every rank fails fast together with :class:`MemoryError`.
        """
        if lcm_block_bytes <= 0:
            raise ValueError("lcm_block_bytes must be positive")
        if max_packing <= 0:
            raise ValueError("max_packing must be positive")
        if max_lcm_blocks is not None and max_lcm_blocks <= 0:
            raise ValueError("max_lcm_blocks must be positive")
        if explicit_budget_bytes is not None and explicit_budget_bytes <= 0:
            raise ValueError("explicit_budget_bytes must be positive")

        rank_available, scope = self.available_rank_bytes(
            headroom_bytes=headroom_bytes,
            reserved_bytes=reserved_bytes,
        )
        local_over_budget = (
            explicit_budget_bytes is not None and explicit_budget_bytes > rank_available
        )
        if explicit_budget_bytes is not None:
            effective_budget = int(explicit_budget_bytes)
            limiting_scope = "explicit"
        else:
            effective_budget = rank_available
            limiting_scope = scope

        null_parents = 1 if reserve_null_parent else 0
        if local_over_budget:
            local_parents = -1
        else:
            upper = effective_budget // lcm_block_bytes - null_parents
            # Keep scheduler total_pages = num_lcm_blocks * max_packing + 1
            # strictly within signed int32_t (<= 2**31 - 1).
            upper = min(upper, ((1 << 31) - 2) // max_packing)
            if max_lcm_blocks is not None:
                upper = min(upper, int(max_lcm_blocks))
            while (
                upper > 0
                and registered_host_bytes((upper + null_parents) * lcm_block_bytes)
                > effective_budget
            ):
                upper -= 1
            local_parents = max(0, upper)

        agreed_parents = local_parents
        if world_cpu_group is not None:
            import torch
            import torch.distributed as dist

            tensor = torch.tensor(local_parents, dtype=torch.int64)
            dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=world_cpu_group)
            agreed_parents = int(tensor.item())

        if agreed_parents < 0:
            assert explicit_budget_bytes is not None
            if local_over_budget:
                raise MemoryError(
                    f"{scope} has {rank_available / (1 << 30):.2f} GiB available "
                    f"for this rank (after {headroom_bytes / (1 << 30):.2f} GiB "
                    f"headroom and {reserved_bytes / (1 << 30):.2f} GiB reserved), "
                    f"which cannot satisfy explicit Host budget "
                    f"{explicit_budget_bytes / (1 << 30):.2f} GiB"
                )
            raise MemoryError(
                "Another rank lacks sufficient Host DRAM for the explicit "
                f"{explicit_budget_bytes / (1 << 30):.2f} GiB Host budget "
                f"(this rank has {rank_available / (1 << 30):.2f} GiB from {scope})"
            )

        if agreed_parents < 1:
            raise MemoryError(
                f"Host DRAM budget ({effective_budget / (1 << 30):.2f} GiB from "
                f"{limiting_scope}) cannot fit even 1 Host LCM parent "
                f"({lcm_block_bytes} bytes/parent, reserve_null_parent={reserve_null_parent})"
            )

        allocated_bytes = registered_host_bytes(
            (agreed_parents + null_parents) * lcm_block_bytes
        )
        return HostDramBudget(
            numa_node=self.numa_node,
            rank_available_bytes=rank_available,
            budget_bytes=effective_budget,
            limiting_scope=limiting_scope,
            num_host_lcm_blocks=agreed_parents,
            allocated_bytes=allocated_bytes,
        )

    def allocate_contiguous(
        self,
        nbytes: int,
        *,
        plane_sizes: Sequence[tuple[int, int]] | None = None,
        prefault: bool = True,
        sleep_buffers: HostCacheSleep | None = None,
    ) -> tuple[torch.Tensor, _RegisteredHostBuffer | None]:
        """Allocate one contiguous pinned ``uint8`` Host buffer.

        On NVIDIA CUDA with ``register_chunk_bytes > 0``, allocates a single
        anonymous ``mmap`` bound via ``MPOL_BIND`` to ``self.numa_node``,
        prefaults under :func:`host_prefault_lock`, and registers plane-aligned
        chunks via ``cudaHostRegister``. Returns ``(tensor, backing)`` where
        ``backing`` exposes :meth:`_RegisteredHostBuffer.release` and
        :meth:`_RegisteredHostBuffer.restore` for VA-invariant sleep/wake.
        """
        import torch

        if nbytes <= 0:
            raise ValueError("Host buffer size must be positive")
        if plane_sizes is not None:
            expected_total = sum(total for _, total in plane_sizes)
            if expected_total != nbytes:
                raise ValueError(
                    f"plane_sizes total {expected_total} != requested nbytes {nbytes}"
                )
        target = torch.device(self.device)
        use_registered = (
            self.register_chunk_bytes > 0
            and target.type == "cuda"
            and torch.version.cuda is not None
        )
        if use_registered:
            mapped_bytes = registered_host_bytes(nbytes)
            if plane_sizes is not None:
                spans = plane_registration_spans(
                    plane_sizes, target_chunk_bytes=self.register_chunk_bytes
                )
            else:
                page = mmap.PAGESIZE
                chunk = max(1, self.register_chunk_bytes // page) * page
                spans = (
                    RegistrationSpan(
                        offset_bytes=0,
                        size_bytes=mapped_bytes,
                        chunk_bytes=chunk,
                        alignment_bytes=page,
                        min_chunk_bytes=page,
                    ),
                )
            do_prefault = (
                prefault or self.numa_node is not None or sleep_buffers is not None
            )
            lock = host_prefault_lock(self.numa_node) if do_prefault else nullcontext()
            with pages_on_node(self.numa_node), torch.cuda.device(target):
                with lock:
                    if do_prefault:
                        check_host_memory_available(
                            mapped_bytes, numa_node=self.numa_node
                        )
                    backing = _RegisteredHostBuffer(mapped_bytes)
                    if do_prefault:
                        try:
                            address = ctypes.addressof(
                                ctypes.c_char.from_buffer(backing)
                            )
                            _prefault_mapping(
                                address, len(backing), numa_node=self.numa_node
                            )
                        except BaseException:
                            backing.close()
                            raise
                try:
                    backing.register_spans(
                        spans,
                        serialize=self.register_serialize,
                        numa_node=self.numa_node,
                    )
                except BaseException:
                    if not backing._registered:
                        backing.close()
                    raise
                backing._restore_spans_spec = (
                    spans,
                    self.register_serialize,
                    self.numa_node,
                    do_prefault,
                )
            tensor = torch.frombuffer(backing, dtype=torch.uint8, count=nbytes)
            if tensor.data_ptr() == 0 or not tensor.is_pinned():
                backing.discard()
                raise RuntimeError(
                    f"Failed to register {nbytes} pinned CPU bytes for Host buffer"
                )
            if sleep_buffers is not None:
                sleep_buffers.track(backing)
            return tensor, backing

        if sleep_buffers is not None:
            raise ValueError("Host cache sleep requires registered buffers")
        if target.type == "cpu":
            return torch.zeros(nbytes, dtype=torch.uint8, device="cpu"), None
        with pages_on_node(self.numa_node):
            tensor = torch.zeros(
                nbytes, dtype=torch.uint8, device="cpu", pin_memory=True
            )
            if pinned_pages_movable():
                collapse_to_huge_pages(
                    tensor, purpose=f"{nbytes / 1e9:.2f} GB pinned Host buffer"
                )
        if tensor.data_ptr() == 0 or not tensor.is_pinned():
            raise RuntimeError(
                f"Failed to allocate {nbytes} pinned CPU bytes for Host buffer"
            )
        return tensor, None


def registered_host_bytes(nbytes: int) -> int:
    """Actual pinned bytes of a dedicated, page-aligned registered mapping."""
    return ((nbytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE


def _open_private_lock_dir(directory: str, uid: int, *, allow_subdir: bool) -> int:
    try:
        os.mkdir(directory, 0o700)
    except FileExistsError:
        pass
    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(directory_fd)
        mode = stat.S_IMODE(info.st_mode)
        if info.st_uid == uid and mode == 0o700:
            return directory_fd
        if allow_subdir and (info.st_uid != uid or (mode & 0o700) == 0o700):
            subdir = f"tokenspeed-host-register-{uid}"
            try:
                os.mkdir(subdir, 0o700, dir_fd=directory_fd)
            except FileExistsError:
                pass
            sub_fd = os.open(
                subdir,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=directory_fd,
            )
            os.close(directory_fd)
            directory_fd = sub_fd
            directory = os.path.join(directory, subdir)
            info = os.fstat(directory_fd)
            mode = stat.S_IMODE(info.st_mode)
            if info.st_uid == uid and mode == 0o700:
                return directory_fd
        raise PermissionError(
            f"Host registration lock directory must be owned by UID {uid} with mode 0700: {directory}. "
            "Check the process umask: it must preserve owner read, write, and search permissions."
        )
    except BaseException:
        os.close(directory_fd)
        raise


@contextmanager
def _host_register_lock(filename: str = "tokenspeed-host-register.lock"):
    """Keep one lock inode in a private directory shared by local workers."""
    import fcntl

    uid = os.getuid()
    fallback_dir = f"/tmp/tokenspeed-host-register-{uid}"
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        try:
            directory_fd = _open_private_lock_dir(xdg, uid, allow_subdir=True)
        except FileNotFoundError:
            # Containers may inherit a host XDG_RUNTIME_DIR whose parent
            # directory (for example /run/user) does not exist inside them.
            directory_fd = _open_private_lock_dir(fallback_dir, uid, allow_subdir=False)
    else:
        directory_fd = _open_private_lock_dir(fallback_dir, uid, allow_subdir=False)
    try:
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
        self._registered_sizes: list[int] = []
        self._torch = torch
        self._runtime = torch.cuda.cudart()
        self._device = torch.cuda.current_device()
        self._state = "unregistered"
        self._restore_spec: tuple[int, bool, int, int, int | None, bool] | None = None
        self._restore_spans_spec: (
            tuple[tuple[RegistrationSpan, ...], bool, int | None, bool] | None
        ) = None

    @property
    def _released(self) -> bool:
        return self._state == "released"

    @property
    def registration_chunks(self) -> tuple[tuple[int, int], ...]:
        """Return ``(address, size_bytes)`` for every active registered chunk."""
        return tuple(zip(self._registered, self._registered_sizes, strict=True))

    def _register_range(
        self,
        *,
        base_pointer: int,
        range_offset: int,
        range_end: int,
        chunk_bytes: int,
        numa_node: int | None = None,
        chunk_alignment_bytes: int,
        min_chunk_bytes: int,
    ) -> int:
        offset = range_offset
        cur_chunk = chunk_bytes
        while offset < range_end:
            size = min(cur_chunk, range_end - offset)
            result = self._register_chunk(base_pointer + offset, size)
            status = int(result)
            if not status:
                self._registered.append(base_pointer + offset)
                self._registered_sizes.append(size)
                offset += size
                continue
            _clear_cuda_last_error(self._runtime)
            memory = (
                _numa_node_memory_bytes(numa_node) if numa_node is not None else None
            )
            error = (
                f"cudaHostRegister failed on device {self._device}: "
                f"offset={offset}, bytes={size}, total={len(self)}, "
                f"status={status} ({result}), numa_node={numa_node}, "
                f"numa_available_bytes={memory[1] if memory is not None else 'unknown'}"
            )
            if status not in _RETRYABLE_HOST_REGISTER_ERRORS or size <= min_chunk_bytes:
                raise RuntimeError(error)
            cur_chunk = max(
                min_chunk_bytes,
                size // (2 * chunk_alignment_bytes) * chunk_alignment_bytes,
            )
            logger.warning(f"{error}; retrying with {cur_chunk} byte chunks")
        return cur_chunk

    def register(
        self,
        chunk_bytes: int,
        *,
        serialize: bool,
        numa_node: int | None = None,
        chunk_alignment_bytes: int = mmap.PAGESIZE,
        min_chunk_bytes: int | None = None,
    ) -> None:
        if self._state == "failed":
            raise RuntimeError(
                "cannot register Host buffer after an earlier registration failure"
            )
        if self._registered:
            raise RuntimeError("Host buffer already has active CUDA registrations")
        if min_chunk_bytes is None:
            min_chunk_bytes = chunk_alignment_bytes
        pointer = ctypes.addressof(ctypes.c_char.from_buffer(self))
        with _host_register_lock() if serialize else nullcontext():
            try:
                final_chunk = self._register_range(
                    base_pointer=pointer,
                    range_offset=0,
                    range_end=len(self),
                    chunk_bytes=chunk_bytes,
                    numa_node=numa_node,
                    chunk_alignment_bytes=chunk_alignment_bytes,
                    min_chunk_bytes=min_chunk_bytes,
                )
            except BaseException:
                try:
                    self._unregister()
                except Exception:
                    self._state = "failed"
                    logger.exception(
                        "Could not release partially registered Host mapping"
                    )
                if self._registered:
                    self._state = "failed"
                raise
        self._state = "pinned"
        logger.info(
            f"Registered Host buffer: bytes={len(self)}, "
            f"chunk_bytes={final_chunk}, chunks={len(self._registered)}, "
            f"serialize={serialize}"
        )

    def register_spans(
        self,
        spans: Sequence[RegistrationSpan],
        *,
        serialize: bool,
        numa_node: int | None = None,
    ) -> None:
        """Register contiguous plane-aligned spans inside this mapping."""
        if self._state == "failed":
            raise RuntimeError(
                "cannot register Host buffer after an earlier registration failure"
            )
        if self._registered:
            raise RuntimeError("Host buffer already has active CUDA registrations")
        if not spans:
            raise ValueError("spans must be non-empty")
        page = mmap.PAGESIZE
        cursor = 0
        for span in spans:
            if span.offset_bytes != cursor:
                raise ValueError(
                    f"registration spans must be contiguous: expected offset "
                    f"{cursor}, got {span.offset_bytes}"
                )
            if (
                span.offset_bytes % page
                or span.size_bytes <= 0
                or span.size_bytes % page
            ):
                raise ValueError(
                    "registration spans must be positive and OS-page aligned"
                )
            if (
                span.alignment_bytes <= 0
                or span.alignment_bytes % page
                or span.chunk_bytes <= 0
                or span.chunk_bytes % span.alignment_bytes
            ):
                raise ValueError(
                    "Host registration chunks must respect OS-page and DMA alignment"
                )
            if (
                not span.alignment_bytes <= span.min_chunk_bytes <= span.chunk_bytes
                or span.min_chunk_bytes % span.alignment_bytes
            ):
                raise ValueError(
                    "Minimum Host registration chunk must be aligned and fit the initial chunk"
                )
            cursor += span.size_bytes
        if cursor != len(self):
            raise ValueError(
                f"registration spans cover {cursor} bytes, expected {len(self)}"
            )
        pointer = ctypes.addressof(ctypes.c_char.from_buffer(self))
        with _host_register_lock() if serialize else nullcontext():
            try:
                for span in spans:
                    self._register_range(
                        base_pointer=pointer,
                        range_offset=span.offset_bytes,
                        range_end=span.offset_bytes + span.size_bytes,
                        chunk_bytes=span.chunk_bytes,
                        numa_node=numa_node,
                        chunk_alignment_bytes=span.alignment_bytes,
                        min_chunk_bytes=span.min_chunk_bytes,
                    )
            except BaseException:
                try:
                    self._unregister()
                except Exception:
                    self._state = "failed"
                    logger.exception(
                        "Could not release partially registered Host mapping"
                    )
                if self._registered:
                    self._state = "failed"
                raise
        self._state = "pinned"
        logger.info(
            f"Registered Host buffer across {len(spans)} span(s): "
            f"bytes={len(self)}, chunks={len(self._registered)}, "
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

    def _unregister(self, *, synchronized: bool = False) -> None:
        if not self._registered:
            return
        with self._torch.cuda.device(self._device):
            if not synchronized:
                self._torch.cuda.synchronize(self._device)
            while self._registered:
                pointer = self._registered[-1]
                result = self._runtime.cudaHostUnregister(pointer)
                if int(result):
                    _clear_cuda_last_error(self._runtime)
                    self._state = "failed"
                    raise RuntimeError(
                        f"cudaHostUnregister failed: status={int(result)} ({result})"
                    )
                self._registered.pop()
                self._registered_sizes.pop()

    def release(self, *, synchronized: bool = False) -> bool:
        """Unpin and return physical Host pages while keeping the VA mapping."""
        if self._state == "released" and not self._registered:
            return False
        if self._state == "failed":
            raise RuntimeError(
                "cannot release Host buffer after an earlier registration failure"
            )
        self._unregister(synchronized=synchronized)
        # All CUDA registrations are cleared; mark released before madvise so
        # an madvise failure never leaves an unpinned mapping claiming pinned.
        self._state = "released"
        if not self._registered:
            self.madvise(mmap.MADV_DONTNEED)
        return True

    def restore(self, *, prefaulted: bool = False) -> bool:
        """Re-fault zeroed NUMA-local pages and re-pin them at the same VA."""
        if self._state == "pinned":
            return False
        if self._state == "failed":
            raise RuntimeError(
                "registered Host buffer cannot be restored after a failure"
            )
        if self._restore_spec is None and self._restore_spans_spec is None:
            raise RuntimeError("registered Host buffer cannot be restored")
        if self._restore_spans_spec is not None:
            spans, serialize, numa_node, prefault = self._restore_spans_spec
        else:
            assert self._restore_spec is not None
            (
                chunk_bytes,
                serialize,
                chunk_alignment_bytes,
                min_chunk_bytes,
                numa_node,
                prefault,
            ) = self._restore_spec
        do_prefault = prefault and not prefaulted
        lock = host_prefault_lock(numa_node) if do_prefault else nullcontext()
        address = ctypes.addressof(ctypes.c_char.from_buffer(self))
        with pages_on_node(numa_node):
            try:
                if do_prefault:
                    with lock:
                        check_host_memory_available(len(self), numa_node=numa_node)
                        _prefault_mapping(address, len(self), numa_node=numa_node)
                with self._torch.cuda.device(self._device):
                    if self._restore_spans_spec is not None:
                        self.register_spans(
                            spans, serialize=serialize, numa_node=numa_node
                        )
                    else:
                        self.register(
                            chunk_bytes,
                            serialize=serialize,
                            numa_node=numa_node,
                            chunk_alignment_bytes=chunk_alignment_bytes,
                            min_chunk_bytes=min_chunk_bytes,
                        )
            except BaseException:
                # Never issue MADV_DONTNEED while CUDA/IOMMU pins remain active;
                # doing so would detach CPU PTEs from still-pinned DMA frames.
                if not self._registered:
                    self.madvise(mmap.MADV_DONTNEED)
                raise
        return True

    def discard(self, *, synchronized: bool = False) -> None:
        """Release pinned physical pages while retired tensor views still exist."""
        self._unregister(synchronized=synchronized)
        self._state = "released"
        self._restore_spec = None
        self._restore_spans_spec = None
        if not self._registered:
            self.madvise(mmap.MADV_DONTNEED)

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
