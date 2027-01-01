"""Initialize ACLSHMEM, the host RMA through which the ranks of a load on Ascend NPUs share what they read."""

import hashlib
import os
import struct
from typing import NamedTuple, Optional
import warnings

from futuretensor._runtime.budget_plan import collect_records

HEAP_BYTES_ENV = "FUTURETENSOR_SHMEM_HEAP_BYTES"
MIB = 1 << 20
# ACLSHMEM requires the symmetric heap size to be a multiple of 2 MiB.
HEAP_ALIGNMENT = 2 * MIB
SIGNAL_WORD_BYTES = 8


class Heap(NamedTuple):
    """The symmetric heap this process initialized ACLSHMEM with, as which rank of how many, and in which domain."""

    rank: int
    world_size: int
    size: int
    # The same on the ranks that initialized together, which are the only ones this rank's PE indices name.
    domain: int


# ACLSHMEM is initialized once and never finalized: the library cleans up when the process exits.
_heap: Optional[Heap] = None

# Whether the rank failed, the size and the domain of its heap or zeros without one, the size it asks for, the
# unique ID length.
_STATE = struct.Struct("!?qQqq")


def _domain_id(unique_id):
    """Return 64 bits that name the domain the ranks join with ``unique_id``, the same in every process."""
    # hash() of bytes differs from one process to another.
    return int.from_bytes(hashlib.blake2b(unique_id, digest_size=8).digest(), "big")


def required_heap_bytes(device_buffer_size, world_size):
    """Return the heap size for a load: its device buffer, a signal word per rank and room for the allocator.

    The result is rounded up to ACLSHMEM's 2 MiB heap alignment. ``FUTURETENSOR_SHMEM_HEAP_BYTES`` raises it,
    for a later load in the same process that needs a larger buffer.
    """
    required = device_buffer_size + max(MIB, world_size * SIGNAL_WORD_BYTES)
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


def ensure_initialized(process_group, device, rank, world_size, device_buffer_size):
    """Initialize ACLSHMEM on every rank of a multi-rank load on NPU, once per process.

    Every rank of the group calls this at the same point of the load, with the device selected, and makes the
    same collectives whether or not it fails. A load of one rank, or on another kind of device, needs no ACLSHMEM.

    Raises ImportError without the cann-shmem package, ValueError if the ranks ask for different heap sizes, and
    RuntimeError if the heap this process already has is too small or belongs to another group, if the ranks
    initialized ACLSHMEM in different domains, or if another rank failed.
    """
    global _heap
    if world_size == 1 or device.type != "npu":
        return
    shmem, unique_id, required, error = None, b"", 0, None
    try:
        required = required_heap_bytes(device_buffer_size, world_size)
        if _heap is None:
            shmem = _import_shmem()
            _disable_config_store_tls(shmem)
            if rank == 0:
                unique_id = bytes(shmem.core.get_unique_id())
        elif (_heap.rank, _heap.world_size) != (rank, world_size):
            raise RuntimeError(f"ACLSHMEM is already initialized as rank={_heap.rank} of {_heap.world_size}, "
                               f"cannot serve rank={rank} of {world_size}")
    except Exception as failure:  # pylint: disable=broad-exception-caught
        # Report the failure in the collective so peers can exit.
        error = failure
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
        return

    # Rank 0 generated the unique ID that the others join with.
    padded = unique_id.ljust(unique_id_lengths[0], b"\0")
    unique_id = collect_records(padded, process_group, device)[0]
    shmem.core.init(rank=rank, nranks=world_size, mem_size=required, uid=unique_id, initializer_method="uid")
    _heap = Heap(rank, world_size, required, _domain_id(unique_id))
