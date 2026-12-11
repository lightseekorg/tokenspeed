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

"""Page-backed Host memory owned by an Ascend cache tensor's storage."""

import ctypes
import errno
import logging
import mmap
import os
import re
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

HOST_MAPPING_ALIGNMENT = 2 << 20
HOST_REGISTRATION_CHUNK_BYTES = 4 << 30
_ACL_HOST_REGISTER_MAPPED = 0
_MADV_POPULATE_WRITE = 23  # Linux UAPI, available since 5.14.
_TOPO_INFO_MAX_LENGTH = 32
_DCMI_ERR_CODE_NOT_SUPPORT = -8255
_NODE_ROOT = Path("/sys/devices/system/node")
_LOG = logging.getLogger(__name__)
# Keep mappings alive until process exit if DMA retirement or unregister fails.
_QUARANTINED_HOST_MAPPINGS: list[object] = []
_HOST_REGISTER_PROBE_CACHE: dict[tuple[int, int], tuple[bool, str | None]] = {}
_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_long,
]
_libc.mmap.restype = ctypes.c_void_p
_libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]


def _check_syscall(status: int, operation: str) -> None:
    if status != 0:
        code = ctypes.get_errno()
        raise OSError(code, f"{operation}: {os.strerror(code)}")


def _load_runtime():
    runtime = ctypes.CDLL("libascendcl.so")
    runtime.aclrtHostRegister.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    runtime.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
    return runtime


def ascend_host_register_available() -> bool:
    """Check that CANN exports the mapping APIs without calling into CANN."""
    try:
        _load_runtime()
    except (OSError, AttributeError):
        return False
    return True


def clear_host_register_probe_cache() -> None:
    """Clear cached per-device anonymous-mmap registration probe results."""
    _HOST_REGISTER_PROBE_CACHE.clear()


def _run_host_register_probe(device: int) -> tuple[bool, str | None]:
    try:
        runtime = _load_runtime()
    except (OSError, AttributeError) as exc:
        return (False, f"CANN host registration unavailable: {exc}")

    import torch

    try:
        device_module = torch.get_device_module("npu")
    except (RuntimeError, AttributeError) as exc:
        return (False, f"Ascend NPU device module unavailable: {exc}")

    sz = mmap.PAGESIZE
    addr = _libc.mmap(
        None,
        sz,
        mmap.PROT_READ | mmap.PROT_WRITE,
        mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
        -1,
        0,
    )
    if addr == ctypes.c_void_p(-1).value:
        code = ctypes.get_errno()
        return (
            False,
            f"anonymous mmap probe failed: {os.strerror(code)} (errno={code})",
        )

    registered = False
    quarantined = False
    try:
        _check_syscall(
            _libc.madvise(addr, sz, mmap.MADV_DONTFORK),
            "Host L2 probe madvise(MADV_DONTFORK)",
        )
        _libc.madvise(addr, sz, mmap.MADV_NOHUGEPAGE)
        status = _libc.madvise(addr, sz, _MADV_POPULATE_WRITE)
        if status != 0 and ctypes.get_errno() == errno.EINVAL:
            ctypes.memset(addr, 0, sz)
        else:
            _check_syscall(status, "Host L2 probe madvise(MADV_POPULATE_WRITE)")

        alias = ctypes.c_void_p()
        with device_module.device(device):
            reg_status = runtime.aclrtHostRegister(
                addr, sz, _ACL_HOST_REGISTER_MAPPED, ctypes.byref(alias)
            )
            if reg_status != 0:
                return (
                    False,
                    f"aclrtHostRegister rejected anonymous mmap on NPU {device} "
                    f"(status={reg_status})",
                )
            registered = True
            try:
                unreg_status = runtime.aclrtHostUnregister(addr)
            except BaseException:
                quarantined = True
                _QUARANTINED_HOST_MAPPINGS.append((addr, sz))
                _LOG.warning(
                    f"aclrtHostUnregister raised during 1-page probe on NPU {device}; "
                    "quarantining probe page"
                )
                raise
            if unreg_status != 0:
                quarantined = True
                _QUARANTINED_HOST_MAPPINGS.append((addr, sz))
                _LOG.warning(
                    f"aclrtHostUnregister failed during 1-page probe on NPU {device} "
                    f"(status={unreg_status}); quarantining probe page"
                )
                return (
                    False,
                    f"aclrtHostUnregister failed during 1-page probe on NPU {device} "
                    f"(status={unreg_status})",
                )
            registered = False
            return (True, None)
    except OSError as exc:
        return (False, f"Host L2 probe failed on NPU {device}: {exc}")
    finally:
        if not quarantined and not registered:
            if _libc.munmap(addr, sz) != 0:
                code = ctypes.get_errno()
                _LOG.warning(
                    f"munmap failed for Host L2 probe page on NPU {device}: "
                    f"{os.strerror(code)} (errno={code})"
                )


def probe_ascend_host_register(device: int) -> tuple[bool, str | None]:
    """Probe whether CANN accepts anonymous mmap registration on ``device``.

    Some Linux <= 5.10 host kernels/drivers restrict ``aclrtHostRegister`` to
    ``aclrtMallocHost`` buffers, while production 5.10 kernels with backported
    support accept anonymous ``mmap``. Run a lightweight 1-page runtime probe
    before allocating Host L2 so unsupported hosts degrade cleanly without
    hard-blocking working 5.10 deployments.
    """
    if device < 0:
        raise ValueError(f"device must be non-negative, got {device}")
    cache_key = (os.getpid(), device)
    cached = _HOST_REGISTER_PROBE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    result = _run_host_register_probe(device)
    _HOST_REGISTER_PROBE_CACHE[cache_key] = result
    return result


def mapped_host_bytes(nbytes: int) -> int:
    return -(-nbytes // HOST_MAPPING_ALIGNMENT) * HOST_MAPPING_ALIGNMENT


def _parse_cpu_list(value: str) -> tuple[int, ...]:
    if not value.strip():
        return ()
    cpus: set[int] = set()
    for part in value.strip().split(","):
        match = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", part.strip())
        if match is None:
            raise ValueError(f"Invalid CPU range: {part!r}")
        start = int(match[1])
        end = int(match[2]) if match[2] is not None else start
        if end < start:
            raise ValueError(f"Reversed CPU range: {part!r}")
        cpus.update(range(start, end + 1))
    return tuple(sorted(cpus))


def _numa_nodes_for_cpus(cpus: Iterable[int]) -> set[int]:
    target = set(cpus)
    if not target:
        return set()
    nodes: set[int] = set()
    for path in sorted(_NODE_ROOT.glob("node[0-9]*/cpulist")):
        node = int(path.parent.name[4:])
        if target.intersection(_parse_cpu_list(path.read_text())):
            nodes.add(node)
    return nodes


def _detect_npu_affinity_cpus(device: int) -> tuple[int, ...] | None:
    """Query NPU host-local CPUs via ACL + DCMI; returns () if unsupported (A3)."""
    try:
        acl = ctypes.CDLL("libascendcl.so")
        dcmi = ctypes.CDLL("libdcmi.so")
        try:
            get_physical_id = acl.aclrtGetPhyDevIdByUserDevId
        except AttributeError:
            get_physical_id = acl.aclrtGetPhyDevIdByLogicDevId
        get_physical_id.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
        get_physical_id.restype = ctypes.c_int
        dcmi.dcmi_init.argtypes = []
        dcmi.dcmi_init.restype = ctypes.c_int
        get_card_chip = dcmi.dcmi_get_card_id_device_id_from_phyid
        get_card_chip.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_uint,
        ]
        get_card_chip.restype = ctypes.c_int
        get_affinity = dcmi.dcmi_get_affinity_cpu_info_by_device_id
        get_affinity.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char),
            ctypes.POINTER(ctypes.c_int),
        ]
        get_affinity.restype = ctypes.c_int
        if dcmi.dcmi_init() != 0:
            return None
        physical_id = ctypes.c_int32(-1)
        if get_physical_id(device, ctypes.byref(physical_id)) != 0:
            return None
        if physical_id.value < 0:
            return None
        card_id, chip_id = ctypes.c_int(-1), ctypes.c_int(-1)
        if (
            get_card_chip(
                ctypes.byref(card_id), ctypes.byref(chip_id), physical_id.value
            )
            != 0
        ):
            return None
        if card_id.value < 0 or chip_id.value < 0:
            return None
        buffer = ctypes.create_string_buffer(_TOPO_INFO_MAX_LENGTH)
        length = ctypes.c_int()
        status = get_affinity(
            card_id.value, chip_id.value, buffer, ctypes.byref(length)
        )
        if status == _DCMI_ERR_CODE_NOT_SUPPORT:
            return ()
        if status != 0 or not 0 <= length.value < len(buffer):
            return None
        cpus = _parse_cpu_list(buffer.value.decode("ascii"))
        return cpus if cpus else None
    except (OSError, AttributeError, ValueError, UnicodeDecodeError) as exc:
        _LOG.debug(f"Ascend NPU {device} CPU affinity query unavailable: {exc}")
        return None


def host_numa_node(device: int, *, use_thread_affinity: bool = True) -> int | None:
    """Resolve the host NUMA node local to an Ascend NPU, or None if unknown.

    Uses ACL physical-device lookup plus DCMI CPU affinity mapped through
    ``/sys/devices/system/node/node*/cpulist``. When ``use_thread_affinity`` is
    True (for the current process's own NPU) and DCMI reports an NPU spans
    multiple NUMA nodes (or reports ``NOT_SUPPORT`` on uniform A3 supernodes),
    intersects with or falls back to the current thread's ``sched_getaffinity``
    only when that resolves to a unique NUMA node. Pass
    ``use_thread_affinity=False`` when probing peer device indices so the
    caller's own worker CPU affinity never cross-pollutes peer results.
    """
    if device < 0:
        raise ValueError(f"device must be non-negative, got {device}")
    affinity_cpus = _detect_npu_affinity_cpus(device)
    if affinity_cpus is None:
        return None
    try:
        if affinity_cpus:
            nodes = _numa_nodes_for_cpus(affinity_cpus)
            if len(nodes) == 1:
                return next(iter(nodes))
            if len(nodes) > 1 and use_thread_affinity:
                allowed = set(os.sched_getaffinity(0))
                local_nodes = _numa_nodes_for_cpus(
                    set(affinity_cpus).intersection(allowed)
                )
                if len(local_nodes) == 1:
                    return next(iter(local_nodes))
            return None
        if not use_thread_affinity:
            return None
        # DCMI returned NOT_SUPPORT (e.g. A3 supernode): use the worker's
        # single pinned NUMA node when cpu_affinity already confined it.
        nodes = _numa_nodes_for_cpus(os.sched_getaffinity(0))
        return next(iter(nodes)) if len(nodes) == 1 else None
    except (OSError, ValueError, AttributeError) as exc:
        _LOG.debug(f"Could not resolve host NUMA node for NPU {device}: {exc}")
        return None


class _HostMapping:
    def __init__(self, nbytes: int, *, runtime, device_module, device: int):
        self.address = 0
        self.size = 0
        self._tensor_bytes = nbytes
        self._runtime = runtime
        self._device_module = device_module
        self.device = device
        self._pid = os.getpid()
        self._registered: list[int] = []
        self._chunk_bytes: int | None = None
        self._external_registered = False
        self._quarantined = False
        if nbytes <= 0:
            raise ValueError("Host mapping size must be positive")
        aligned_size = mapped_host_bytes(nbytes)
        reserve = aligned_size + HOST_MAPPING_ALIGNMENT
        if reserve > (1 << (ctypes.sizeof(ctypes.c_size_t) * 8)) - 1:
            raise OverflowError("Host mapping size exceeds size_t")
        base = _libc.mmap(
            None,
            reserve,
            mmap.PROT_READ | mmap.PROT_WRITE,
            mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
            -1,
            0,
        )
        if base == ctypes.c_void_p(-1).value:
            _check_syscall(-1, "anonymous Host L2 mmap")
        self.address = base
        self.size = reserve
        try:
            # Set VM_DONTCOPY on the entire reservation before touching any pages.
            _check_syscall(
                _libc.madvise(base, reserve, mmap.MADV_DONTFORK),
                "Host L2 madvise(MADV_DONTFORK)",
            )
            head = (-base) % HOST_MAPPING_ALIGNMENT
            if head:
                _check_syscall(_libc.munmap(base, head), "trim Host L2 mapping head")
                self.address += head
                self.size -= head
            _check_syscall(
                _libc.munmap(self.address + aligned_size, self.size - aligned_size),
                "trim Host L2 mapping tail",
            )
            self.size = aligned_size
            # Older kernels can reject long-term pins on THP. Use base pages
            # for a predictable CANN / io_uring / RDMA registration.
            _libc.madvise(self.address, self.size, mmap.MADV_NOHUGEPAGE)
            status = _libc.madvise(self.address, self.size, _MADV_POPULATE_WRITE)
            if status != 0 and ctypes.get_errno() == errno.EINVAL:
                # Older kernels lack MADV_POPULATE_WRITE. Touch writable
                # pages in native code before any subsystem pins them.
                ctypes.memset(self.address, 0, self.size)
            else:
                _check_syscall(status, "Host L2 madvise(MADV_POPULATE_WRITE)")
        except BaseException:
            self.close()
            raise

    def register(self, chunk_bytes: int) -> None:
        if chunk_bytes <= 0 or chunk_bytes % mmap.PAGESIZE:
            raise ValueError("Ascend Host registration chunks must be OS-page aligned")
        self._chunk_bytes = chunk_bytes
        started = time.monotonic()
        try:
            with self._device_module.device(self.device):
                for offset in range(0, self.size, chunk_bytes):
                    address = self.address + offset
                    size = min(chunk_bytes, self.size - offset)
                    alias = ctypes.c_void_p()
                    status = self._runtime.aclrtHostRegister(
                        address, size, _ACL_HOST_REGISTER_MAPPED, ctypes.byref(alias)
                    )
                    if status:
                        raise RuntimeError(
                            f"aclrtHostRegister failed for Host L2 on NPU {self.device} "
                            f"at offset {offset}, bytes={size}, status={status}"
                        )
                    self._registered.append(address)
        except BaseException:
            self.close()
            raise
        elapsed_ms = (time.monotonic() - started) * 1000
        _LOG.info(
            f"Host L2 host_alloc_mode=mmap_register bytes={self.size} "
            f"chunks={len(self._registered)} registration_ms={elapsed_ms:.2f}"
        )

    def _unregister_owned(self) -> None:
        if self._registered:
            with self._device_module.device(self.device):
                self._device_module.synchronize(self.device)
                while self._registered:
                    status = self._runtime.aclrtHostUnregister(self._registered[-1])
                    if status:
                        raise RuntimeError(
                            f"aclrtHostUnregister failed: status={status}"
                        )
                    self._registered.pop()

    def handoff_cann_registration(self) -> None:
        """Release any local CANN registration before an AscendDirect start."""
        if not self.address or self._pid != os.getpid() or self._external_registered:
            raise RuntimeError("Host L2 mapping cannot hand off its CANN registration")
        self._unregister_owned()
        self._chunk_bytes = None

    def mark_external_registered(
        self, *, region_lengths: Sequence[int] | None = None
    ) -> None:
        """Enable SDMA after the native engine has registered the mapping.

        Args:
            region_lengths: Contiguous external registration lengths covering
                this mapping. A single region covering the mapping allows full
                coalescing; uniform chunks set that chunk stride; non-uniform
                extents or ``None`` (unknown boundaries) disable cross-block
                coalescing.
        """
        if not self.address or self._pid != os.getpid():
            raise RuntimeError("Host L2 mapping is unavailable on this NPU")
        if self._registered or self._external_registered:
            raise RuntimeError("Host L2 mapping already has a CANN registration")
        if region_lengths is None:
            # Unknown external registration extents: refuse cross-block coalescing.
            self._chunk_bytes = 0
        else:
            lengths = tuple(region_lengths)
            if not lengths or any(
                type(length) is not int or length <= 0 for length in lengths
            ):
                raise ValueError(
                    "External Host registration region lengths must be positive integers"
                )
            if sum(lengths) < self._tensor_bytes:
                raise ValueError(
                    "External Host registration regions must cover the Host L2 tensor"
                )
            if len(lengths) == 1:
                self._chunk_bytes = None
            elif (
                all(length == lengths[0] for length in lengths[:-1])
                and lengths[-1] <= lengths[0]
            ):
                self._chunk_bytes = lengths[0]
            else:
                self._chunk_bytes = 0
        self._external_registered = True

    def quarantine(self) -> None:
        """Retain the mapping until process exit when DMA retirement is unproven."""
        if not self._quarantined:
            self._quarantined = True
            _QUARANTINED_HOST_MAPPINGS.append(self)

    def close(self) -> None:
        # A fork child did not inherit the mapping and cannot use the
        # parent's CANN context, even if it inherited the Python object.
        if not self.address or self._pid != os.getpid() or self._quarantined:
            return
        self._unregister_owned()
        _check_syscall(_libc.munmap(self.address, self.size), "unmap Host L2")
        self.address = 0
        self._external_registered = False

    def __del__(self):
        try:
            self.close()
        except BaseException:
            # The OS mapping has no Python-managed destructor. Preserve it
            # until process exit if device synchronization or unregister fails.
            self.quarantine()
            _LOG.exception("Could not release Ascend Host L2 mapping")


class _HostBuffer(ctypes.Array):
    # torch.frombuffer retains this exporter, including through tensor views.
    _type_ = ctypes.c_uint8
    _length_ = 0
    mapping: _HostMapping


def allocate_registered_host(
    nbytes: int, *, chunk_bytes: int, device: int, defer_cann_register: bool
):
    """Map a CPU uint8 tensor and register it unless AscendDirect owns that step."""
    import torch

    if chunk_bytes <= 0 or chunk_bytes % mmap.PAGESIZE:
        raise ValueError("Ascend Host registration chunks must be OS-page aligned")
    device_module = torch.get_device_module("npu")
    mapping = _HostMapping(
        nbytes,
        runtime=None if defer_cann_register else _load_runtime(),
        device_module=device_module,
        device=device,
    )
    if not defer_cann_register:
        mapping.register(chunk_bytes)
    buffer_type = type("_HostBufferView", (_HostBuffer,), {"_length_": nbytes})
    buffer = buffer_type.from_address(mapping.address)
    buffer.mapping = mapping
    tensor = torch.frombuffer(buffer, dtype=torch.uint8)
    tensor._ascend_host_mapping = mapping
    return tensor


def is_registered_host(tensor, device: int) -> bool:
    """Check the CANN registration retained by the original CPU tensor."""
    mapping = tensor.__dict__.get("_ascend_host_mapping")
    return (
        isinstance(mapping, _HostMapping)
        and mapping._pid == os.getpid()
        and mapping.device == device
        and mapping.address == tensor.data_ptr()
        and (bool(mapping._registered) or mapping._external_registered)
    )


def host_registration_chunk_bytes(tensor) -> int | None:
    """Return the CANN registration stride for Host allocations split into chunks.

    Returns ``None`` for a single contiguous registration (coalescing allowed
    across the full buffer), a positive stride for uniform multi-chunk
    registrations, or ``0`` when external registration extents are unknown or
    non-uniform (callers must not coalesce across Host parent blocks).
    """
    mapping = tensor.__dict__.get("_ascend_host_mapping")
    if not isinstance(mapping, _HostMapping) or mapping.address != tensor.data_ptr():
        return None
    if len(mapping._registered) > 1:
        return mapping._registered[1] - mapping._registered[0]
    if mapping._external_registered:
        if mapping._chunk_bytes == 0:
            return 0
        if (
            mapping._chunk_bytes is not None
            and mapping._tensor_bytes > mapping._chunk_bytes
        ):
            return mapping._chunk_bytes
    return None
