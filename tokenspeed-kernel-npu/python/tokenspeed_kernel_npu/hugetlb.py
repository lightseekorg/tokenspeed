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


"""Local Host cache backed by explicit 2 MiB HugeTLB pages on Ascend."""

import ctypes
import logging
import mmap
import os
from pathlib import Path

import acl
import torch

logger = logging.getLogger(__name__)
PAGE_BYTES = 2 << 20
_MAP_HUGETLB = 0x40000
_MAP_HUGE_2MB = 21 << 26
_ACL_HOST_REG_PINNED = 0x10000000

# PyTorch's allocator does not know about ACL registrations. Track the exact
# storage extent, excluding the padding on the final page.
_pinned: dict[int, int] = {}
_failed: list[mmap.mmap] = []


def is_pinned(tensor: torch.Tensor) -> bool:
    storage = tensor.untyped_storage()
    return _pinned.get(storage.data_ptr()) == storage.nbytes()


def free_pages(node: int) -> int:
    path = Path(
        f"/sys/devices/system/node/node{node}/hugepages/hugepages-2048kB/free_hugepages"
    )
    return int(path.read_text())


def _prefault(mapping: mmap.mmap) -> None:
    # Have the kernel write one byte per page. If the node runs out or the
    # cgroup refuses a fault, readv reports EFAULT/a short read instead of
    # taking SIGBUS in a userspace store.
    with open("/dev/zero", "rb", buffering=0) as zeros, memoryview(mapping) as view:
        batch = 1024 * PAGE_BYTES
        for start in range(0, len(mapping), batch):
            end = min(start + batch, len(mapping))
            pages = [view[i : i + 1] for i in range(start, end, PAGE_BYTES)]
            if os.readv(zeros.fileno(), pages) != len(pages):
                raise MemoryError("Could not fault all 2 MiB HugeTLB pages")


def _verify_placement(address: int, node: int, pages: int) -> None:
    with open("/proc/self/numa_maps", encoding="ascii", errors="replace") as maps:
        row = next(
            (line.split() for line in maps if line.startswith(f"{address:x} ")), []
        )
    if (
        "huge" not in row
        or "kernelpagesize_kB=2048" not in row
        or f"N{node}={pages}" not in row
    ):
        raise RuntimeError(
            f"Expected {pages} HugeTLB pages of 2 MiB on NUMA node {node} at "
            f"{address:#x}, got numa_maps={row}"
        )


class _PinnedMapping(mmap.mmap):
    """The tensor storage holds this mapping until its last view is gone."""

    def __new__(cls, length: int):
        flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | _MAP_HUGETLB | _MAP_HUGE_2MB
        return super().__new__(cls, -1, length, flags=flags)

    def __init__(self, length: int):
        self._address = 0
        self._device = torch.npu.current_device()

    def pin(self, nbytes: int, node: int) -> None:
        address = ctypes.addressof(ctypes.c_char.from_buffer(self))
        pages = len(self) // PAGE_BYTES
        _prefault(self)
        _verify_placement(address, node, pages)
        status = acl.rt.host_register_v2(address, nbytes, _ACL_HOST_REG_PINNED)
        if status:
            raise RuntimeError(
                f"ACL PINNED at {address:#x}, bytes={nbytes} failed with {status}"
            )
        self._address = address
        _pinned[address] = nbytes
        logger.info(
            f"Host L2 allocator=ascend_hugetlb node={node} address={address:#x} "
            f"bytes={nbytes} pages={pages} page_bytes={PAGE_BYTES} registration=ACL_PINNED"
        )

    def close(self) -> None:
        if self._address:
            address = self._address
            with torch.npu.device(self._device):
                torch.npu.synchronize()
                status = acl.rt.host_unregister(address)
            detail = f"ACL PINNED unregister address={address:#x} bytes={_pinned[address]} status={status}"
            if status:
                # Even "not registered" after peer teardown does not establish
                # that all device mappings have been released.
                raise RuntimeError(detail)
            self._address = 0
            del _pinned[address]
            logger.info(detail)
        super().close()

    def __del__(self):
        try:
            self.close()
        except BaseException:
            _failed.append(self)
            logger.exception("Retaining HugeTLB mapping after failed ACL cleanup")


def allocate(nbytes: int, node: int) -> torch.Tensor:
    """Allocate under the calling thread's NUMA binding."""
    if nbytes <= 0 or node < 0:
        raise ValueError(
            "HugeTLB allocation needs positive bytes and a nonnegative node"
        )
    pages = (nbytes + PAGE_BYTES - 1) // PAGE_BYTES
    available = free_pages(node)
    if pages > available:
        raise MemoryError(
            f"NUMA node {node} has {available} free 2 MiB HugeTLB pages, "
            f"need {pages} for {nbytes} bytes"
        )
    mapping = _PinnedMapping(pages * PAGE_BYTES)
    mapping.pin(nbytes, node)
    return torch.frombuffer(mapping, dtype=torch.uint8, count=nbytes)
