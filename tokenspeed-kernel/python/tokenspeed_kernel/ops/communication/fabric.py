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

"""Readiness probes and peer mappings for CUDA fabric-handle (MNNVL) memory.

Multi-node NVLink buffers need the full IMEX stack (nvidia-imex daemon plus
/dev/nvidia-caps-imex-channels), which only exists on NVLink-domain machines
such as GB200 NVL72. Machine-type, device-attribute and NVLS-multicast checks
are all insufficient: drivers report fabric-handle *support* and multicast
support on hosts where the IMEX stack is absent and the allocation itself fails
with CUDA_ERROR_NOT_PERMITTED. Every MNNVL consumer therefore has to probe the
allocation, so the probe lives here instead of being duplicated per consumer.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import socket
import weakref
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path

import torch
from tokenspeed_kernel.platform import current_platform

__all__ = [
    "FabricRowAllocator",
    "fabric_allocation_supported",
    "gather_fabric_map",
    "group_has_fabric",
    "group_has_multicast",
    "group_host_span",
    "host_identity",
    "multicast_reachable",
    "multicast_supported",
    "symm_mem_reachable",
]

logger = logging.getLogger(__name__)

# CUDA driver ABI constants used by the fabric probe (stable since CUDA 12).
_CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED = 128
_CU_MEM_ALLOCATION_TYPE_PINNED = 1
_CU_MEM_HANDLE_TYPE_FABRIC = 8
_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0

_probe_cache: dict[int, bool] = {}
_fabric_map: list[bool] | None = None
_host_map: list[int] | None = None
# Process-wide world multicast map and warning latch gathered once at startup.
_multicast_map: list[bool] | None = None
_warned_missing_multicast_map: bool = False


class _CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CUmemAllocationPropAllocFlags(ctypes.Structure):
    _fields_ = [
        ("compressionType", ctypes.c_ubyte),
        ("gpuDirectRDMACapable", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_ubyte * 4),
    ]


class _CUmemAllocationProp(ctypes.Structure):
    # Mirrors CUmemAllocationProp_st from cuda.h.
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CUmemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", _CUmemAllocationPropAllocFlags),
    ]


def _probe_fabric_allocation(device_index: int) -> bool:
    """Run one granularity-sized fabric-handle ``cuMemCreate`` and release it."""
    for lib_name in ("libcuda.so.1", "libcuda.so"):
        try:
            libcuda = ctypes.CDLL(lib_name)
            break
        except OSError:
            continue
    else:
        return False

    try:
        if libcuda.cuInit(0) != 0:
            return False
        device = ctypes.c_int()
        if libcuda.cuDeviceGet(ctypes.byref(device), device_index) != 0:
            return False
        supported = ctypes.c_int(0)
        if (
            libcuda.cuDeviceGetAttribute(
                ctypes.byref(supported),
                _CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
                device,
            )
            != 0
            or supported.value == 0
        ):
            return False

        # VMM calls need a current context; reuse the caller's (torch usually
        # made one), else retain the device primary context and restore after.
        prev_ctx = ctypes.c_void_p()
        if libcuda.cuCtxGetCurrent(ctypes.byref(prev_ctx)) != 0:
            return False
        retained = False
        if not prev_ctx.value:
            primary_ctx = ctypes.c_void_p()
            if libcuda.cuDevicePrimaryCtxRetain(ctypes.byref(primary_ctx), device) != 0:
                return False
            retained = True
            libcuda.cuCtxSetCurrent(primary_ctx)
        try:
            prop = _CUmemAllocationProp()
            prop.type = _CU_MEM_ALLOCATION_TYPE_PINNED
            prop.requestedHandleTypes = _CU_MEM_HANDLE_TYPE_FABRIC
            prop.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
            prop.location.id = device.value

            granularity = ctypes.c_size_t(0)
            if (
                libcuda.cuMemGetAllocationGranularity(
                    ctypes.byref(granularity),
                    ctypes.byref(prop),
                    _CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                )
                != 0
            ):
                return False

            handle = ctypes.c_ulonglong(0)
            if (
                libcuda.cuMemCreate(
                    ctypes.byref(handle),
                    ctypes.c_size_t(granularity.value),
                    ctypes.byref(prop),
                    ctypes.c_ulonglong(0),
                )
                != 0
            ):
                return False
            libcuda.cuMemRelease(handle)
            return True
        finally:
            if retained:
                libcuda.cuCtxSetCurrent(prev_ctx)
                libcuda.cuDevicePrimaryCtxRelease(device)
    except (OSError, AttributeError):
        return False


def fabric_allocation_supported(device_index: int) -> bool:
    """Return True iff the driver can serve fabric-handle memory on the device.

    Args:
        device_index: CUDA device ordinal to probe.

    Returns:
        Whether a fabric-handle allocation succeeds, i.e. whether MNNVL buffers
        can be created from this process. The result is cached per device
        because callers must all reach the same decision, and because the probe
        touches the driver.
    """
    cached = _probe_cache.get(device_index)
    if cached is None:
        cached = _probe_fabric_allocation(device_index)
        _probe_cache[device_index] = cached
        logger.info(f"fabric allocation on device {device_index!s}: {cached!s}")
    return cached


def _close_fabric_mappings(device: torch.device, mappings: ExitStack) -> None:
    with torch.cuda.device(device):
        try:
            torch.cuda.synchronize(device)
        finally:
            mappings.close()


class FabricRowAllocator:
    """Allocate FABRIC row shards and map them into dense uint8 tensors.

    Args:
        device: CUDA device which reads the mapped rows.
        host: Place the local shard in this GPU's host NUMA node when true, or HBM
            otherwise.

    The ``granularity`` attribute reports the local allocation alignment in bytes.
    """

    def __init__(self, device: torch.device, *, host: bool):
        from tokenspeed_kernel.thirdparty.cuda.dwdp import vmm

        with torch.cuda.device(device):
            self.device = torch.device("cuda", torch.cuda.current_device())
            self._properties, self.granularity = vmm.fabric_allocation_properties(
                self.device.index, host=host
            )

    def map_rows(
        self,
        bounds: Sequence[int],
        row_bytes: int,
        *,
        rank: int,
        granularity: int,
        exchange_handles: Callable[[bytes], Sequence[bytes]],
    ) -> tuple[torch.Tensor, int]:
        """Map row shards into a dense uint8 view.

        ``bounds`` holds row boundaries in rank order, starting at zero. Interior
        byte offsets must align to ``granularity``, a common multiple of all
        owners' granularities. Equal boundaries denote an empty shard.
        ``exchange_handles`` takes the local export, or empty bytes for an empty
        shard, and returns every rank's export.

        Return the [rows, row_bytes] view and the local physical allocation
        size in bytes.
        """
        from tokenspeed_kernel.thirdparty.cuda.dwdp import vmm
        from tokenspeed_kernel.thirdparty.cuda.dwdp.layout import align_up

        offsets = [align_up(row * row_bytes, granularity) for row in bounds]
        local_bytes = offsets[rank + 1] - offsets[rank]
        with (
            torch.cuda.device(self.device),
            ExitStack() as imports,
            ExitStack() as mappings,
        ):
            handle = None
            payload = b""
            if local_bytes:
                handle = vmm.allocate_from_properties(local_bytes, self._properties)
                # A slow peer can import the export as long as this tensor is alive.
                mappings.callback(vmm.release_handle, handle)
                payload = vmm.export(handle, handle_type="fabric")
            handles = exchange_handles(payload)
            if len(handles) != len(bounds) - 1:
                raise ValueError("Expected one FABRIC handle entry per shard")

            # CUDA accepts a power-of-two reservation alignment. Align within the VA
            # range when the owners have different, non-nested granularities.
            alignment = granularity
            reserve_bytes = offsets[-1]
            if alignment & (alignment - 1):
                reserve_bytes += alignment
                alignment = 0
            reservation = vmm.reserve(reserve_bytes, alignment)
            mappings.callback(vmm.free_address, reservation, reserve_bytes)
            base = align_up(reservation, granularity)
            for owner_rank, payload in enumerate(handles):
                shard_bytes = offsets[owner_rank + 1] - offsets[owner_rank]
                if not shard_bytes:
                    continue
                peer = handle
                if owner_rank != rank:
                    if not payload:
                        raise ValueError(f"Missing FABRIC handle for rank {owner_rank}")
                    peer = vmm.import_handle(payload, handle_type="fabric")
                    imports.callback(vmm.release_handle, peer)
                address = base + offsets[owner_rank]
                vmm.map_handle(address, shard_bytes, peer)
                mappings.callback(vmm.unmap, address, shard_bytes)
                vmm.set_access(address, shard_bytes, self.device.index)
            table = vmm.tensor_view(
                base, (bounds[-1], row_bytes), torch.uint8, self.device, owner=mappings
            )
            # The storage retains the original stack. The finalizer owns its callbacks.
            cleanup = mappings.pop_all()
            finalizer = weakref.finalize(
                mappings, _close_fabric_mappings, self.device, cleanup
            )
            finalizer.atexit = False
            return table, local_bytes


def multicast_supported(device_index: int) -> bool:
    """Returns whether NVLS multicast is available on ``device_index``.

    Delegates to PyTorch's ``_SymmetricMemory.has_multicast_support``, which
    checks both ``CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED`` and
    ``TORCH_SYMM_MEM_DISABLE_MULTICAST`` directly.

    Args:
        device_index: CUDA device ordinal to probe.

    Returns:
        True if PyTorch symmetric-memory NVLS multicast is supported on the
        device, False otherwise.
    """
    try:
        from torch._C._autograd import DeviceType
        from torch._C._distributed_c10d import _SymmetricMemory
        from torch.distributed import _symmetric_memory  # noqa: F401

        supported = bool(
            _SymmetricMemory.has_multicast_support(DeviceType.CUDA, device_index)
        )
        logger.info(f"NVLS multicast on device {device_index!s}: {supported!s}")
        return supported
    except (ImportError, AttributeError, RuntimeError) as exc:
        logger.warning(
            f"NVLS multicast probe failed on device {device_index!s}: {exc!s}"
        )
        return False


def host_identity() -> int:
    """An id every rank on one host computes identically, and no other host does.

    The boot id is the host's, not the container's: a launcher that gives each
    worker its own UTS namespace hands them all the same hostname, so hostnames
    would merge two machines into one and skip the fabric test that keeps a
    group off a rendezvous it cannot complete. Hostname is the last resort.
    """
    name = ""
    for path in ("/proc/sys/kernel/random/boot_id", "/etc/machine-id"):
        try:
            name = Path(path).read_text().strip()
        except OSError:
            continue
        if name:
            break
    if not name:
        name = socket.gethostname()
    digest = hashlib.blake2b(name.encode(), digest_size=8).digest()
    # Signed 64-bit, because the gather carries it in an int64 tensor.
    return int.from_bytes(digest, "big") >> 1


def gather_fabric_map() -> list[bool]:
    """Gather and cache every world rank's fabric-allocation verdict and host.

    Fabric handles are an NVIDIA concept, so off NVIDIA the answer is no for
    every rank and is filled in without a collective. Deciding that here rather
    than at the call site keeps the collective out of a lazy path: a caller
    that skipped this on the wrong platform would otherwise trigger the gather
    from a gate, which is the dispatch-time collective this map exists to
    remove.

    That branch is the one thing here the ranks do not agree on by
    construction. ``is_nvidia`` is detected locally, so a job mixing CUDA and
    non-CUDA ranks would have some enter the all_gather and others return, and
    the ones that entered would wait out the NCCL timeout. The caller it
    replaced read a server argument, which was uniform; this reads the machine.
    """
    global _fabric_map, _host_map, _multicast_map, _warned_missing_multicast_map

    if _fabric_map is not None:
        return _fabric_map

    world_size = torch.distributed.get_world_size()
    if not current_platform().is_nvidia:
        # No fabric to map, so every rank is its own host and every span declines.
        _fabric_map = [False] * world_size
        _host_map = list(range(world_size))
        _multicast_map = [False] * world_size
        _warned_missing_multicast_map = False
        return _fabric_map

    device = torch.device("cuda", torch.cuda.current_device())
    local = torch.tensor(
        [
            int(fabric_allocation_supported(device.index)),
            host_identity(),
            int(multicast_supported(device.index)),
        ],
        dtype=torch.int64,
        device=device,
    )
    gathered = [torch.empty_like(local) for _ in range(world_size)]
    torch.distributed.all_gather(gathered, local, group=torch.distributed.group.WORLD)
    _fabric_map = [bool(value[0].item()) for value in gathered]
    _host_map = [int(value[1].item()) for value in gathered]
    _multicast_map = [bool(value[2].item()) for value in gathered]
    _warned_missing_multicast_map = False
    logger.info(
        f"fabric allocation available on {sum(_fabric_map)!s}/{len(_fabric_map)!s} "
        f"ranks, NVLS multicast on {sum(_multicast_map)!s}/{len(_multicast_map)!s} "
        f"ranks across {len(set(_host_map))!s} hosts",
    )
    return _fabric_map


def group_has_fabric(ranks: Sequence[int]) -> bool:
    """Return whether every rank in ``ranks`` reported fabric support.

    Raises if the map has not been gathered, rather than gathering it here.
    This is asked from dispatch, where the ranks present are the group's and
    not the world's, so a lazy gather would run a world collective from a
    stage or a data-parallel subset and hang the ranks that never arrive. A
    missing map means the initialization hook did not run, which is a wiring
    bug; callers outside a server must gather it themselves.
    """
    if _fabric_map is None:
        raise RuntimeError(
            "fabric map was never gathered; call gather_fabric_map() at "
            "distributed initialization before any reachability gate"
        )
    return all(_fabric_map[rank] for rank in ranks)


def group_has_multicast(ranks: Sequence[int]) -> bool:
    """Returns whether every rank in ``ranks`` reported NVLS multicast support.

    Reads the world map gathered by :func:`gather_fabric_map` with no
    dispatch-time collective. Returns ``False`` and logs a one-time warning
    when the map was never gathered, matching :func:`multicast_reachable`'s
    fail-closed contract so ranks cannot split between symmetric memory and
    NCCL while surfacing missing initialization hooks.

    Args:
        ranks: Global ranks belonging to the candidate communication group.

    Returns:
        True iff the multicast map was gathered and every rank in ``ranks``
        reported NVLS multicast support.
    """
    global _warned_missing_multicast_map
    if _multicast_map is None:
        if not _warned_missing_multicast_map:
            _warned_missing_multicast_map = True
            logger.warning(
                "NVLS multicast map was never gathered; call "
                "gather_fabric_map() at distributed initialization. "
                "Declining multicast for all groups."
            )
        return False
    return all(_multicast_map[rank] for rank in ranks)


def group_host_span(ranks: Sequence[int]) -> int | None:
    """How many distinct hosts ``ranks`` occupy, or ``None`` if never gathered.

    Placement is read from the map rather than divided out of the visible device
    count: a job running fewer workers than a host has GPUs puts two hosts inside
    one ``rank // device_count`` window, and a group called node-local that way
    skips the fabric test and hangs in the rendezvous instead of declining.

    ``None`` rather than a raise, because the caller is a gate that declines what
    it cannot establish. ``group_has_fabric`` raises because by the time it is
    asked, the decision to consult the map has already been taken.
    """
    if _host_map is None:
        return None
    return len({_host_map[rank] for rank in ranks})


def _symm_mem_reachable_ranks(ranks: Sequence[int]) -> bool:
    """Whether symmetric-memory peer handles can map across ``ranks``."""
    span = group_host_span(ranks)
    if span is None:
        return False
    if span <= 1:
        return True
    return group_has_fabric(ranks)


def symm_mem_reachable(group: torch.distributed.ProcessGroup) -> bool:
    """Whether symmetric-memory peer handles can map across ``group``'s ranks.

    Unicast peer kernels (such as ``ll_exchange``, ``paged_row_all_gather``,
    and ``dcp_value_tail``) exchange ``buffer_ptrs`` and only need node-local
    NVLink or cross-host MNNVL fabric allocation—never NVLS multicast.

    The host-span test is at group granularity: a node-local subgroup of a
    multi-host job never needs fabric, and probing one would decline a group
    that works over plain NVLink on a machine with no fabric at all. Size alone
    does not establish node-locality, and neither does alignment to the group's
    own width: at eight devices a host, ``[6, 7, 8]`` is contiguous and starts
    on a multiple of three while still living on two hosts. What decides it is
    which host each rank sits on, which the world map records beside the fabric
    verdict.

    All terms come from the map gathered at distributed initialization, so
    every rank makes the same local decision, and a map never gathered declines
    rather than guessing at placement.
    """
    if not torch.distributed.is_initialized():
        return False
    ranks = torch.distributed.get_process_group_ranks(group)
    return _symm_mem_reachable_ranks(ranks)


def multicast_reachable(group: torch.distributed.ProcessGroup) -> bool:
    """Whether NVLS multicast can actually map across ``group``'s ranks.

    ``symm_mem`` importing is not enough: a cross-host group without fabric or
    IMEX still reports multicast support locally and then hangs inside the
    rendezvous instead of letting the caller fall back, while a host or VM
    without NVLS multicast (``CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED == 0``
    or ``TORCH_SYMM_MEM_DISABLE_MULTICAST=1``) completes the rendezvous with
    valid unicast peer pointers and ``multicast_ptr == 0``. Callers that only
    need unicast peer handles should gate on :func:`symm_mem_reachable` so
    disabling multicast does not disable unicast peer kernels.
    """
    if not torch.distributed.is_initialized():
        return False
    ranks = torch.distributed.get_process_group_ranks(group)
    if not _symm_mem_reachable_ranks(ranks):
        return False
    return group_has_multicast(ranks)
