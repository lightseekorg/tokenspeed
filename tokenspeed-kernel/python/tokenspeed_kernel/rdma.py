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

"""What an RDMA registration of device memory costs on this platform, and where
to allocate device memory that RDMA NICs register."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import torch
from tokenspeed_kernel.platform import _get_hip_runtime, current_platform

__all__ = ["device_registration_charges_memory", "registrable_device_pool"]

# The device memory a probe registers; a charge of at least half of it counts.
_PROBE_BYTES = 64 << 20


def device_registration_charges_memory(
    device_index: int, ib_devices: Sequence[str]
) -> bool:
    """Whether registering device memory with these RDMA NICs is charged against
    the device's allocatable memory a second time.

    On amdgpu drivers without the KFD fix for pinned exports, a NIC without
    on-demand paging pins the dma-buf it registers, and the driver counts the
    pin on top of the allocation: free memory drops by the registered size
    while physical use does not change. A rank that registers its whole cache
    arena there cannot allocate afterwards. AMD platforms probe it once per
    device and NIC set by registering a small buffer; NVIDIA and Ascend
    registrations are not charged.

    Args:
        device_index: The device whose memory is registered.
        ib_devices: The RDMA devices the transfer engine registers with; empty
            for all.

    Returns:
        True when any of the NICs' registrations is charged.

    Raises:
        RuntimeError: No listed RDMA device registers device memory.
    """
    if not current_platform().is_amd:
        return False
    return _amd_dmabuf_registration_charged(
        int(device_index), tuple(sorted(set(ib_devices)))
    )


def registrable_device_pool(
    device_index: int, ib_devices: Sequence[str]
) -> torch.cuda.MemPool | None:
    """A memory pool for device buffers these RDMA NICs will register, or None
    when ordinary device allocations register without a second charge.

    Where :func:`device_registration_charges_memory` holds, the pool's segments
    are amdgpu GEM buffer objects from Mooncake's ``HipGemAllocator``: the
    driver charges such a buffer once whether or not a NIC pins it, and
    Mooncake's transfer engine registers it through its own dma-buf. The
    allocator pins each new buffer with a one-page registration so the buffer
    cannot move before the transfer engine registers it; the pin goes through
    the first of ``ib_devices`` unless ``MC_HIP_GEM_PIN_NIC`` names another,
    so it pins like the registrations that follow.

    Allocate under ``torch.cuda.use_mem_pool(pool, device_index)``. The pool
    keeps its segments until it is dropped; drop it once its allocations are
    freed to return their memory to the device. The memory saver cannot remap
    these buffers at fixed addresses, so callers that release and resume memory
    must not allocate from this pool.

    Args:
        device_index: The device the buffers live on.
        ib_devices: The RDMA devices that will register them; empty for all.

    Returns:
        The pool, or None when ordinary allocations need no such pool.

    Raises:
        RuntimeError: Registration is charged twice and the installed Mooncake
            ships no ``HipGemAllocator``, or no listed RDMA device registers
            device memory.
    """
    if not device_registration_charges_memory(device_index, ib_devices):
        return None
    try:
        from mooncake.allocator import HipGemAllocator
    except ImportError as error:
        raise RuntimeError(
            "RDMA registration of device memory is charged twice on this "
            "device, and the installed Mooncake has no HipGemAllocator to "
            "allocate memory that is charged once"
        ) from error
    if ib_devices:
        # Read by the allocator at each allocation; an operator's choice wins.
        os.environ.setdefault("MC_HIP_GEM_PIN_NIC", ib_devices[0])
    with torch.cuda.device(device_index):
        allocator = HipGemAllocator.get_allocator(torch.device("cuda", device_index))
        return torch.cuda.MemPool(allocator.allocator())


def _loaded_library(name: str) -> ctypes.CDLL:
    """The copy of ``name`` the process mapped, else the one beside torch's."""
    with open("/proc/self/maps") as maps:
        for line in maps:
            if name in line:
                return ctypes.CDLL(line.split()[-1])
    beside_torch = Path(torch.__file__).resolve().parent / "lib" / name
    return ctypes.CDLL(str(beside_torch) if beside_torch.exists() else name)


@lru_cache(maxsize=None)
def _amd_dmabuf_registration_charged(
    device_index: int, ib_devices: tuple[str, ...]
) -> bool:
    hip = _get_hip_runtime()
    hsa = _loaded_library("libhsa-runtime64.so")
    ibv = ctypes.CDLL("libibverbs.so.1", use_errno=True)
    hsa.hsa_amd_portable_export_dmabuf.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    ibv.ibv_get_device_list.restype = ctypes.POINTER(ctypes.c_void_p)
    ibv.ibv_get_device_list.argtypes = [ctypes.POINTER(ctypes.c_int)]
    ibv.ibv_free_device_list.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    ibv.ibv_get_device_name.restype = ctypes.c_char_p
    ibv.ibv_get_device_name.argtypes = [ctypes.c_void_p]
    ibv.ibv_open_device.restype = ctypes.c_void_p
    ibv.ibv_open_device.argtypes = [ctypes.c_void_p]
    ibv.ibv_close_device.argtypes = [ctypes.c_void_p]
    ibv.ibv_alloc_pd.restype = ctypes.c_void_p
    ibv.ibv_alloc_pd.argtypes = [ctypes.c_void_p]
    ibv.ibv_dealloc_pd.argtypes = [ctypes.c_void_p]
    ibv.ibv_reg_dmabuf_mr.restype = ctypes.c_void_p
    ibv.ibv_reg_dmabuf_mr.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
    ]
    ibv.ibv_dereg_mr.argtypes = [ctypes.c_void_p]

    def check(status: int, what: str) -> None:
        if status != 0:
            raise RuntimeError(f"{what} failed with status {status}")

    def free_bytes() -> int:
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        check(
            hip.hipMemGetInfo(ctypes.byref(free), ctypes.byref(total)), "hipMemGetInfo"
        )
        return free.value

    previous = ctypes.c_int()
    check(hip.hipGetDevice(ctypes.byref(previous)), "hipGetDevice")
    check(hip.hipSetDevice(device_index), "hipSetDevice")
    # A raw allocation, so no allocator segment outlives the probe.
    pointer = ctypes.c_void_p()
    check(
        hip.hipMalloc(ctypes.byref(pointer), ctypes.c_size_t(_PROBE_BYTES)), "hipMalloc"
    )
    descriptor, offset = ctypes.c_int(-1), ctypes.c_uint64(0)
    count = ctypes.c_int()
    devices = None
    try:
        check(hsa.hsa_init(), "hsa_init")
        try:
            check(
                hsa.hsa_amd_portable_export_dmabuf(
                    pointer,
                    _PROBE_BYTES,
                    ctypes.byref(descriptor),
                    ctypes.byref(offset),
                ),
                "hsa_amd_portable_export_dmabuf",
            )
        finally:
            hsa.hsa_shut_down()
        devices = ibv.ibv_get_device_list(ctypes.byref(count))
        by_name = {
            ibv.ibv_get_device_name(devices[i]).decode(): devices[i]
            for i in range(count.value)
        }
        names = list(ib_devices) if ib_devices else sorted(by_name)
        missing = [name for name in names if name not in by_name]
        if missing or not names:
            raise RuntimeError(f"RDMA devices {missing or names} are not present")
        registered = []
        for name in names:
            context = ibv.ibv_open_device(by_name[name])
            if not context:
                continue
            domain = ibv.ibv_alloc_pd(context)
            before = free_bytes()
            region = (
                ibv.ibv_reg_dmabuf_mr(
                    domain,
                    offset.value,
                    _PROBE_BYTES,
                    pointer.value,
                    descriptor.value,
                    1 | 2 | 4,  # local write, remote write, remote read
                )
                if domain
                else None
            )
            charged = region and before - free_bytes() >= _PROBE_BYTES // 2
            if region:
                registered.append(name)
                ibv.ibv_dereg_mr(region)
            if domain:
                ibv.ibv_dealloc_pd(domain)
            ibv.ibv_close_device(context)
            if charged:
                return True
        if not registered:
            raise RuntimeError(
                f"no RDMA device of {names} registers device memory through dma-buf"
            )
        return False
    finally:
        if devices:
            ibv.ibv_free_device_list(devices)
        if descriptor.value >= 0:
            os.close(descriptor.value)
        hip.hipFree(pointer)
        hip.hipSetDevice(previous.value)
