"""Initialize ACLSHMEM, the host RMA through which the ranks of a load on Ascend NPUs share what they read."""

import hashlib
import os
import struct
import threading
from typing import NamedTuple, Optional
import warnings

from futuretensor._runtime.budget_plan import collect_records

HEAP_BYTES_ENV = "FUTURETENSOR_SHMEM_HEAP_BYTES"
MIB = 1 << 20
# ACLSHMEM requires the symmetric heap size to be a multiple of 2 MiB.
HEAP_ALIGNMENT = 2 * MIB
SIGNAL_WORD_BYTES = 4


class Heap(NamedTuple):
    """The symmetric heap this process initialized ACLSHMEM with, as which rank of how many, and in which domain."""

    rank: int
    world_size: int
    size: int
    # The same on the ranks that initialized together, which are the only ones this rank's PE indices name.
    domain: int
    device_index: int
    buffer: object
    signals: object

    @property
    def addresses(self):
        return self.buffer.addr, self.signals.addr

    @property
    def buffer_size(self):
        return self.size - _reserve(self.world_size)


# ACLSHMEM is initialized once and never finalized: the library cleans up when the process exits.
_heap: Optional[Heap] = None
_initializing = threading.Lock()
_failed = False

# Whether the rank failed, the size and the domain of its heap or zeros without one, the size it asks for, the
# unique ID length.
_STATE = struct.Struct("!?qQqq")
# The symmetric buffer size and domain this rank can reuse for the load, or zeros without one.
_USABLE = struct.Struct("!qQ")


def _domain_id(unique_id):
    """Return 64 bits that name the domain the ranks join with ``unique_id``, the same in every process."""
    # hash() of bytes differs from one process to another.
    return int.from_bytes(hashlib.blake2b(unique_id, digest_size=8).digest(), "big")


def _reserve(world_size):
    return max(MIB, world_size * SIGNAL_WORD_BYTES)


def required_heap_bytes(device_buffer_size, world_size):
    """Return the heap size for a load: its device buffer, a signal word per rank and room for the allocator.

    The result is rounded up to ACLSHMEM's 2 MiB heap alignment. ``FUTURETENSOR_SHMEM_HEAP_BYTES`` raises it,
    for a later load in the same process that needs a larger buffer.
    """
    required = device_buffer_size + _reserve(world_size)
    override = os.environ.get(HEAP_BYTES_ENV)
    if override:
        try:
            required = max(required, int(override))
        except ValueError:
            raise ValueError(f"Invalid {HEAP_BYTES_ENV}='{override}', must be an integer") from None
    return (required + HEAP_ALIGNMENT - 1) // HEAP_ALIGNMENT * HEAP_ALIGNMENT


def _import_shmem():
    try:
        # pylint: disable=import-outside-toplevel
        import shmem
        import shmem.core  # Loads libshmem.so, which the native loader expects in the process.
    except ImportError as error:
        raise ImportError("Fail to import shmem for a multi-rank load on NPU: "
                          "install the cann-shmem package (pip install cann-shmem)") from error
    return shmem


def _disable_config_store_tls(shmem):
    """The ranks of a load exchange no secrets through the config store, and have no certificates for it."""
    try:
        status = shmem.set_conf_store_tls(False, "")
    except Exception as error:  # pylint: disable=broad-exception-caught
        status = error
    if status:
        # Initialization fails with its own error if the library still wants TLS.
        warnings.warn(f"Fail to disable TLS of the ACLSHMEM config store: {status}", RuntimeWarning)


def _collective_step(process_group, device, operation):
    """Do not enter the next ACLSHMEM barrier until all ranks have left this one successfully."""
    error = result = None
    try:
        result = operation()
    except Exception as failure:  # pylint: disable=broad-exception-caught
        error = failure
    reports = collect_records(bytes([error is not None]), process_group, device)
    if error is not None:
        raise error
    if any(report[0] for report in reports):
        raise RuntimeError("Fail to init ACLSHMEM on another rank")
    return result


def reusable_buffer_bytes(process_group, device, rank, world_size):
    """Return the symmetric buffer capacity every rank can reuse for this load, or zero."""
    if world_size == 1 or device.type != "npu":
        return 0
    heap = _heap if not _failed else None
    usable = (heap is not None and heap.device_index == device.index and
              (heap.rank, heap.world_size) == (rank, world_size))
    record = _USABLE.pack(heap.buffer_size if usable else 0, heap.domain if usable else 0)
    capacities, domains = zip(*(_USABLE.unpack(entry) for entry in collect_records(record, process_group, device)))
    if len(set(capacities)) == 1 and len(set(domains)) == 1:
        return capacities[0]
    return 0


def ensure_initialized(process_group, device, rank, world_size, device_buffer_size):
    """Borrow the process-wide symmetric buffer and signal words for an NPU transfer load."""
    if world_size == 1 or device.type != "npu":
        return None
    acquired = _initializing.acquire(blocking=False)
    try:
        return _prepare_heap(process_group, device, rank, world_size, device_buffer_size, acquired)
    finally:
        if acquired:
            _initializing.release()


def _prepare_heap(process_group, device, rank, world_size, device_buffer_size, acquired):
    global _heap, _failed
    shmem, unique_id, required, error = None, b"", 0, None
    try:
        if not acquired:
            raise RuntimeError("Another NPU load is initializing ACLSHMEM")
        if _failed:
            raise RuntimeError("ACLSHMEM initialization failed earlier, restart the process")
        required = required_heap_bytes(device_buffer_size, world_size)
        if required >= 1 << 63:
            raise ValueError(f"Invalid {HEAP_BYTES_ENV}, aligned heap size must fit in a signed 64-bit integer")
        if _heap is None:
            shmem = _import_shmem()
            _disable_config_store_tls(shmem)
            if rank == 0:
                unique_id = bytes(shmem.core.get_unique_id())
        elif _heap.device_index != device.index:
            raise RuntimeError(f"ACLSHMEM is already initialized on npu:{_heap.device_index}, cannot serve {device}")
        elif (_heap.rank, _heap.world_size) != (rank, world_size):
            raise RuntimeError(f"ACLSHMEM is already initialized as rank={_heap.rank} of {_heap.world_size}, "
                               f"cannot serve rank={rank} of {world_size}")
    except Exception as failure:  # pylint: disable=broad-exception-caught
        # Report the failure in the collective so peers can exit.
        error, required = failure, 0
    heap_size, domain = (0, 0) if _heap is None else (_heap.size, _heap.domain)
    state = _STATE.pack(error is not None, heap_size, domain, required, len(unique_id))
    states = [_STATE.unpack(record) for record in collect_records(state, process_group, device)]
    if error is not None:
        raise error
    failed, heap_sizes, domains, required_sizes, unique_id_lengths = zip(*states)
    if any(failed):
        raise RuntimeError("Fail to init ACLSHMEM on another rank")
    if len(set(required_sizes)) > 1:
        raise ValueError(f"ACLSHMEM heap sizes differ across ranks, set the same {HEAP_BYTES_ENV} on every rank")
    if len(set(heap_sizes)) > 1:
        raise RuntimeError("ACLSHMEM is initialized on some ranks only, or with different heap sizes")
    if len(set(domains)) > 1:
        # The same rank and heap size in another domain: a PE index names a rank outside this group.
        raise RuntimeError("ACLSHMEM is initialized in different domains across ranks, "
                           "a load needs the ranks that initialized it together")
    if _heap is not None:
        if required > _heap.size:
            raise RuntimeError(f"ACLSHMEM is already initialized with a heap of {_heap.size} bytes, this load needs "
                               f"{required}: set {HEAP_BYTES_ENV} to at least that before the first load")
        return _heap.addresses

    # Rank 0 generated the unique ID that the others join with.
    padded = unique_id.ljust(unique_id_lengths[0], b"\0")
    unique_id = collect_records(padded, process_group, device)[0]
    # All three calls contain barriers. Keep the allocations with the heap so a local failure opening files
    # or staging memory never leaves a peer waiting in a collective allocation or free.
    _failed = True

    def initialize():
        shmem.core.init(rank=rank, nranks=world_size, mem_size=required, uid=unique_id, initializer_method="uid")

    _collective_step(process_group, device, initialize)
    signals = _collective_step(process_group, device, lambda: shmem.core.calloc(world_size, SIGNAL_WORD_BYTES))
    buffer = _collective_step(process_group, device, lambda: shmem.core.buffer(required - _reserve(world_size)))
    _heap = Heap(rank, world_size, required, _domain_id(unique_id), device.index, buffer, signals)
    _failed = False
    return _heap.addresses
