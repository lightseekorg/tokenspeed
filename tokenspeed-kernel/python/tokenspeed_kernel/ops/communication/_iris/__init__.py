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

"""One process-wide Iris heap; operations retain their own group and buffers."""

import ctypes
import logging
import math
import socket
import types

import numpy as np
import torch
import torch.distributed as dist
from tokenspeed_kernel._triton import redirect_triton_to_tokenspeed_triton
from tokenspeed_kernel.ops.communication.fabric import host_identity
from tokenspeed_kernel.platform import current_platform

with redirect_triton_to_tokenspeed_triton():
    import iris
    from iris.host.distributed.topology import TopologyDiscovery
    from iris.host.memory.allocators import TorchAllocator
    from iris.host.platform import hip as iris_hip

logger = logging.getLogger(__name__)

MIN_HEAP_BYTES = 256 << 20
HEAP_HEADROOM_BYTES = 16 << 20
# The leading buffer lies as if the heap began at a multiple of this
# (_leading_gap). On MI355X, decode launches ran faster with the heap 0, 4, 8
# or 24 MiB past such a multiple than 10 MiB past one; the hardware reason is
# not known.
LEADING_BOUNDARY = 64 << 20
# Heap bytes owners reserve before the heap exists (reserve_heap), by owner:
# get_or_create_context adds them to whatever size its caller planned.
_reserved: dict[str, int] = {}
# Owner, shape and dtype of the one buffer that the heap's creation allocates
# before any other (reserve_leading_buffer), and that buffer until it is taken.
_leading: tuple[str, tuple[int, ...], torch.dtype] | None = None
_leading_buffer: torch.Tensor | None = None
_context = None
_heap_size: int | None = None
_allocator_type: str | None = None
_spans_hosts: bool | None = None
_unmapped_reason: str | None = None


def configure_iris(*, heap_size: int | None, allocator_type: str | None) -> None:
    """Set heap options before preparation; None picks the allocator.

    None means vmem_chunked when the world spans hosts and Iris's torch default
    otherwise. A name is passed unchanged to Iris, whose IRIS_ALLOCATOR override
    takes precedence. Neither option may change a live heap.
    """
    global _heap_size, _allocator_type
    if _context is not None and (heap_size, allocator_type) != (
        _heap_size,
        _allocator_type,
    ):
        raise RuntimeError("Configure Iris before preparing communication buffers")
    _heap_size = heap_size
    _allocator_type = allocator_type


def allocation_bytes(shape: tuple[int, ...], dtype: torch.dtype) -> int:
    """Estimate storage using Iris's Torch allocator's 1024-byte alignment.

    vmem_chunked rounds larger allocations up to a power of two and grows the
    heap instead, so the estimate is only its initial capacity.
    """
    return (math.prod(shape) * dtype.itemsize + 1023) // 1024 * 1024


def _gather_world(key: str, value: str) -> list[str]:
    """Every world rank's ``value``, through the c10d store.

    Iris exchanges hostnames the same way, without an NCCL collective. The
    store keeps the first exchange, so use each ``key`` once per process.
    """
    store = dist.distributed_c10d._get_default_store()
    store.set(f"{key}/{dist.get_rank()}", value)
    return [
        store.get(f"{key}/{rank}").decode() for rank in range(dist.get_world_size())
    ]


def _gather_hosts() -> list[tuple[str, str]]:
    """Every world rank's (host identity, hostname); only ``discover_world``
    calls this, once per process."""
    hosts = _gather_world(
        "tokenspeed_iris_hosts", f"{host_identity()} {socket.gethostname()}"
    )
    return [tuple(host.split(" ", 1)) for host in hosts]


def _unmapped(hosts: list[tuple[str, str]]) -> str | None:
    """Why one heap cannot map ranks on ``hosts``, or None when it can."""
    pairs = set(hosts)
    identities = {identity for identity, _ in pairs}
    if not len(identities) == len({hostname for _, hostname in pairs}) == len(pairs):
        # Iris tells hosts apart by hostname, so it would map remote peers as
        # local ones, or local peers over the fabric.
        return "hostnames and boot ids disagree on which ranks share a host"
    if len(identities) == 1:
        return None
    if not current_platform().is_cdna5:
        return "only gfx1250 maps peers on other hosts"
    topology = TopologyDiscovery().discover()
    domains = {info.fabric_info.domain_key for info in topology.gpu_info.values()}
    if len(domains) != 1 or "" in domains:
        return "the GPUs are not all in one fabric domain"
    return None


def discover_world() -> bool:
    """Decide once whether one Iris heap can map every world rank.

    The heap spans the world, so a world on one host qualifies; across hosts
    only gfx1250 does, with every GPU in one fabric domain (the same pod). Hosts
    are told apart by boot id, and Iris's hostnames must agree. The first call
    is a world collective; later calls return the cached answer.
    """
    global _spans_hosts, _unmapped_reason
    if _spans_hosts is None:
        if dist.get_world_size() == 1:
            _spans_hosts = False
        else:
            hosts = _gather_hosts()
            # Set together, so a failed discovery leaves the world undecided.
            _unmapped_reason = _unmapped(hosts)
            _spans_hosts = len({identity for identity, _ in hosts}) > 1
        verdict = "yes" if _unmapped_reason is None else f"no, {_unmapped_reason}"
        logger.info(
            f"Iris heap maps the world: {verdict} (spans hosts: {_spans_hosts!s})"
        )
    return _unmapped_reason is None


def maps_world() -> bool | None:
    """``discover_world``'s answer, or None before it ran."""
    return None if _spans_hosts is None else _unmapped_reason is None


def reserve_heap(owner: str, nbytes: int) -> None:
    """Reserve ``nbytes`` of the shared heap for ``owner``, replacing its
    earlier reservation. The heap is created with every reservation on top of
    the size its creator planned, so call this before the heap exists: a live
    heap does not grow."""
    global _leading
    if _context is not None:
        raise RuntimeError(
            f"{owner} reserved {nbytes} bytes of the Iris heap after it was "
            "created; reserve before preparing communication buffers"
        )
    _reserved[owner] = int(nbytes)
    if _leading is not None and _leading[0] == owner:
        _leading = None


def reserve_leading_buffer(
    owner: str, shape: tuple[int, ...], dtype: torch.dtype
) -> None:
    """Reserve the zeroed buffer that the heap's creation allocates before any
    other, behind the gap that ``_leading_gap`` leaves. With that gap, its
    place within ``LEADING_BOUNDARY`` does not depend on the sizes of the other
    buffers. Get it with ``take_leading_buffer``; call this before the heap
    exists, like ``reserve_heap``, whose earlier reservation for ``owner`` it
    replaces.

    Raises:
        RuntimeError: The heap exists, or another owner has reserved its
            leading buffer.
    """
    global _leading
    if _leading is not None and _leading[0] != owner:
        raise RuntimeError(
            f"{owner} reserved the leading buffer of the Iris heap, which "
            f"{_leading[0]} has reserved"
        )
    reserve_heap(owner, LEADING_BOUNDARY + allocation_bytes(shape, dtype))
    _leading = (owner, tuple(shape), dtype)


def take_leading_buffer(owner: str) -> torch.Tensor:
    """Hand over the buffer that ``owner`` reserved with
    ``reserve_leading_buffer``. It has one user, so a second call raises.

    Raises:
        RuntimeError: The heap does not exist yet, or it holds no buffer of
            ``owner`` that is still to be taken.
    """
    global _leading_buffer
    if _leading_buffer is None or _leading[0] != owner:
        raise RuntimeError(f"The Iris heap holds no leading buffer for {owner}")
    buffer, _leading_buffer = _leading_buffer, None
    return buffer


def _leading_gap(ctx) -> int:
    """The bytes to leave free before the leading buffer, so that it lies as
    if the heap began at a multiple of ``LEADING_BOUNDARY``.

    A configured heap size plans no room for a gap, and only the torch
    allocator puts the next buffer right behind one of any size (see
    ``allocation_bytes``), so other heaps leave none. Ranks address their
    peers' buffers at equal heap offsets, so all of them must leave the same
    gap. Heaps that begin at different places within the boundary have no
    common one and leave none.
    """
    gap = 0
    if _heap_size is None and isinstance(ctx.heap.allocator, TorchAllocator):
        gap = -int(ctx.get_heap_bases()[ctx.get_rank()]) % LEADING_BOUNDARY
    if ctx.get_num_ranks() > 1:
        gaps = _gather_world("tokenspeed_iris_leading_gap", str(gap))
        if len(set(gaps)) > 1:
            logger.warning(
                "Iris heap: no gap before the leading buffer, since the ranks "
                f"need different ones: {gaps} bytes"
            )
            return 0
    logger.info(f"Iris heap: {gap} bytes left free before the leading buffer")
    return gap


def get_or_create_context(*, heap_size: int):
    """Create the shared context at its initial capacity, or return it unchanged.

    The initial capacity is ``heap_size`` plus every reservation
    (``reserve_heap``). A configured heap capacity takes precedence over that
    sum.
    The torch allocator enforces capacity as states allocate their buffers;
    vmem_chunked grows the heap on demand instead. A world left undecided, as
    when the heap is used without distributed initialization, is decided here:
    creating the heap is already a world collective, so this adds no new wait.
    """
    global _context, _leading_buffer
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prepare Iris communication buffers before graph capture")
    if _context is None:
        if not discover_world():
            raise RuntimeError(
                f"One Iris heap cannot map this world: {_unmapped_reason}"
            )
        # A configured size is the whole heap, as without reservations: the
        # torch allocator then fails the first allocation past it, while
        # vmem_chunked grows on demand.
        size = (
            _heap_size
            if _heap_size is not None
            else heap_size + sum(_reserved.values())
        )
        if _reserved:
            logger.info(f"Iris heap: {size} bytes, of which reserved {dict(_reserved)}")
        allocator_type = _allocator_type
        if allocator_type is None and _spans_hosts:
            # Only vmem_chunked maps peers on other hosts.
            allocator_type = "vmem_chunked"
        options = {} if allocator_type is None else {"allocator_type": allocator_type}
        _context = iris.iris(
            heap_size=size, device=torch.cuda.current_device(), **options
        )
        if _leading is not None:
            _, shape, dtype = _leading
            if gap := _leading_gap(_context):
                _context.empty((gap,), dtype=torch.uint8)
            _leading_buffer = _context.zeros(shape, dtype=dtype)
    return _context


def existing_context():
    """The shared context, which the communication preparation created.

    Raises:
        RuntimeError: The heap does not exist yet. Buffers taken from it are
            reserved beforehand (``reserve_heap``); the heap itself is sized
            only by the preparation that creates it.
    """
    if _context is None:
        raise RuntimeError(
            "The Iris heap does not exist yet: prepare the communication "
            "buffers first"
        )
    return _context


def uncached_symmetric_zeros(
    numel: int,
    dtype: torch.dtype,
    group: dist.ProcessGroup,
    rank: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A zeroed buffer of ``numel`` ``dtype`` in uncached device memory on
    every rank of ``group`` (``rank`` this process's rank in it), and the
    ranks' buffer addresses in the group's order (uint64 on ``device``, as
    ``IrisGroup.bases``): a peer's stores to it and polls of it go past the
    caches. The ranks map each other's buffers by HIP IPC; the buffers live
    as long as the process.
    """
    nbytes = numel * dtype.itemsize
    ptr = ctypes.c_void_p()
    # hipDeviceMallocUncached
    iris_hip.gpu_try(
        iris_hip.gpu_runtime.hipExtMallocWithFlags(
            ctypes.byref(ptr), ctypes.c_size_t(nbytes), ctypes.c_uint(3)
        )
    )
    iris_hip.gpu_try(
        iris_hip.gpu_runtime.hipMemset(ptr, ctypes.c_int(0), ctypes.c_size_t(nbytes))
    )
    handle = iris_hip.get_ipc_handle(ptr, rank)
    handles = [None] * group.size()
    dist.all_gather_object(
        handles,
        ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle)),
        group=group,
    )
    addresses = [
        (
            ptr.value
            if peer == rank
            else iris_hip.open_ipc_handle(
                np.frombuffer(data, dtype=np.uint8).copy(), rank
            )
        )
        for peer, data in enumerate(handles)
    ]
    memory = types.SimpleNamespace(
        __cuda_array_interface__={
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr.value, False),
            "version": 3,
        }
    )
    buffer = torch.as_tensor(memory, device=device).view(dtype)
    bases = torch.tensor(addresses, dtype=torch.uint64, device=device)
    return buffer, bases


class IrisGroup:
    """Retain the context and the ordered heap addresses for one process group."""

    def __init__(self, ctx, group: dist.ProcessGroup, rank: int, device: torch.device):
        index = torch.cuda.current_device() if device.index is None else device.index
        if ctx.gpu_id != index:
            raise RuntimeError(
                f"The Iris heap is on GPU {ctx.gpu_id}, but this group runs on {device}"
            )
        self.ctx = ctx
        self.group = group
        self.rank = rank
        self.device = device
        self.world_size = group.size()
        ranks = dist.get_process_group_ranks(group)
        assert ranks[rank] == dist.get_rank()
        self.bases = ctx.get_heap_bases()[ranks].contiguous()
        addresses = [int(address) for address in self.bases.tolist()]
        self.addresses = tuple(addresses + [addresses[-1]] * (8 - len(addresses)))

    def finish_prepare(self) -> None:
        """Publish initialized buffers before any peer can use them."""
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
