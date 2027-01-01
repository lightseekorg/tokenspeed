"""HCCL metadata exchange and communicator cleanup. ACLSHMEM handles the tensor transfers."""

import warnings

import torch
import torch.distributed as dist

_WORD_BYTES = 4  # Records travel as int32 words, the type agree_io already reduces.


def place_record(record, rank, world_size):
    """Return this rank's all-reduce contribution: zeros for ``world_size`` records, with ``record`` in slot ``rank``.

    Each slot is the record padded with zeros to whole int32 words.
    """
    slot_bytes = -(-len(record) // _WORD_BYTES) * _WORD_BYTES
    slots = bytearray(world_size * slot_bytes)
    slots[rank * slot_bytes:rank * slot_bytes + len(record)] = record
    # Reinterpreting the bytes, not converting their values, keeps every bit pattern, a set sign bit included.
    return torch.frombuffer(slots, dtype=torch.int32)


def split_records(slots, length, world_size):
    """Return the ``world_size`` records of ``length`` bytes in the summed contributions, in rank order."""
    raw = bytes(slots.cpu().view(torch.uint8).tolist())
    slot_bytes = len(raw) // world_size
    return [raw[offset:offset + length] for offset in range(0, len(raw), slot_bytes)]


def collect_records(record, process_group, device):
    """Return every rank's record, in rank order. The records are bytes of one length on all ranks."""
    length, world_size = len(record), dist.get_world_size(process_group)
    # An all-gather would do, but the first one of a process takes seconds to set up on some backends (HCCL), and
    # the ranks have already made an all-reduce. Only one rank is nonzero in each word, so the sum is that rank's
    # word exactly and cannot overflow.
    host_slots = place_record(record, dist.get_rank(process_group), world_size)
    slots = host_slots.to(device, non_blocking=True)
    dist.all_reduce(slots, op=dist.ReduceOp.SUM, group=process_group)
    return split_records(slots, length, world_size)


def abort(backend):
    """Abort the HCCL communicators of torch_npu's process group, which has no abort() of NCCL's signature.

    Warns and raises RuntimeError if the backend has no abort. The native loader keeps only the first failure of
    a load, so the warning is what reports this one. Whether the abort raises does not decide what is freed: after
    any failed multi-rank load on NPU, the native loader retains the ACLSHMEM device buffers, which peers may
    still write.
    """
    if hasattr(backend, "abort_hccl_comm"):
        backend.abort_hccl_comm("FutureTensor load failed")
    elif hasattr(backend, "abort"):
        backend.abort()
    else:
        message = (f"Fail to abort the HCCL communicator: {type(backend).__name__} has neither abort_hccl_comm nor "
                   "abort")
        warnings.warn(message, RuntimeWarning)
        raise RuntimeError(message)
