"""Agree on the CPU and memory allowances each rank may use for one load."""

import collections
import dataclasses
import hashlib
import os
import re
import struct
from typing import NamedTuple
import uuid

import torch
import torch.distributed as dist

from futuretensor._runtime import cgroup_limits as cgroup
from futuretensor._runtime.devices import device_label
from futuretensor._runtime.devices import device_module

UNLIMITED = (1 << 63) - 1


class Scope(NamedTuple):
    """Something whose CPUs or memory all ranks inside it share: a host, an affinity mask or a cgroup."""

    key: int  # Equal keys identify the same resource scope.
    cpus: int = UNLIMITED
    memory: int = UNLIMITED


_REPORT_HEADER = struct.Struct("!qd??I")
_SCOPE_LAYOUT = struct.Struct("!3q")


@dataclasses.dataclass(frozen=True)
class RankReport:
    """What one rank tells the others: the scopes it is in, the host first, its GPU and its open status."""

    scopes: tuple[Scope, ...]
    gpu_available: int  # Negative if the query failed.
    memory_fraction: float
    in_memory_files: bool = False
    open_failed: bool = False

    def pack(self):
        header = _REPORT_HEADER.pack(self.gpu_available, self.memory_fraction, self.in_memory_files, self.open_failed,
                                     len(self.scopes))
        return header + b"".join(_SCOPE_LAYOUT.pack(*scope) for scope in self.scopes)

    @classmethod
    def unpack(cls, record):
        """Read a report, which may be padded at the end."""
        *others, scope_count = _REPORT_HEADER.unpack_from(record)
        end = _REPORT_HEADER.size + scope_count * _SCOPE_LAYOUT.size
        scopes = _SCOPE_LAYOUT.iter_unpack(record[_REPORT_HEADER.size:end])
        return cls(tuple(map(Scope._make, scopes)), *others)


_FAILED_REPORT = RankReport((), gpu_available=0, memory_fraction=0.0, open_failed=True)


@dataclasses.dataclass(frozen=True)
class ResourceBudget:
    """Per-rank CPU and memory allowances after dividing shared limits."""

    allow_cpus: int
    allow_host: int
    allow_gpu: int
    local_ranks: int
    in_memory_files: bool = False  # All ranks reported memory-backed or cached files.
    can_uring: bool = True
    can_mmap: bool = True


def current_boot_uuid():
    with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as handle:
        return str(uuid.UUID(handle.read().strip()))


def _available_host_memory():
    with open("/proc/meminfo", encoding="ascii") as stream:
        kibibytes = re.search(r"^MemAvailable:\s*(\d+)", stream.read(), re.MULTILINE)
    if kibibytes is None:
        raise ValueError("No MemAvailable entry in /proc/meminfo")
    return int(kibibytes[1]) * 1024


def _attempt(query, errors, fallback):
    try:
        return query()
    except errors:
        return fallback


def scope_key(*identity):
    """Hash what identifies a scope into a word that all ranks can compare."""
    return int.from_bytes(hashlib.blake2b(repr(identity).encode(), digest_size=8).digest(), "big", signed=True)


def inspect_scopes():
    host = current_boot_uuid()
    # The cpuset controller has already narrowed the affinity mask.
    affinity = sorted(os.sched_getaffinity(0))
    scopes = [
        Scope(scope_key(host),
              os.cpu_count() or 1, _attempt(_available_host_memory, (OSError, ValueError), 0)),
        Scope(scope_key(host, "affinity", affinity), cpus=len(affinity)),
    ]
    cpu_quotas, memory_limits = _attempt(cgroup.query_limits, (OSError, ValueError), ((), ()))
    scopes += [Scope(scope_key(host, "cpu", inode), cpus=cpus) for cpus, inode in cpu_quotas]
    scopes += [Scope(scope_key(host, "memory", inode), memory=memory) for memory, inode in memory_limits]
    return tuple(scopes)


def inspect_rank(device, *, memory_fraction, in_memory_files=False, open_failed=False):

    def free_device_memory():
        return device_module(device).mem_get_info(device)[0]

    # Report query failures through the collective so peers can exit.
    gpu_available = _attempt(free_device_memory, (OSError, ValueError, RuntimeError), -1)
    return RankReport(inspect_scopes(), gpu_available, memory_fraction, in_memory_files, open_failed)


def divide_scopes(reports):
    """Return each rank's (CPUs, host memory): its smallest even share of any scope it is in."""
    rank_counts = collections.Counter(scope.key for report in reports for scope in report.scopes)
    return [(max(min(scope.cpus // rank_counts[scope.key] for scope in report.scopes),
                 1), min(scope.memory // rank_counts[scope.key] for scope in report.scopes)) for report in reports]


def agree_io(length, can_uring, can_mmap, process_group, device):
    # Reuse the backend vote to size the gather when ranks have different cgroup depths.
    host_vote = torch.tensor([length, not can_uring, not can_mmap], dtype=torch.int32, device="cpu")
    vote = host_vote.to(device, non_blocking=True)
    dist.all_reduce(vote, op=dist.ReduceOp.MAX, group=process_group)
    width, no_uring, no_mmap = vote.tolist()
    return width, not no_uring, not no_mmap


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


def _check_reports(reports, device):
    """Raise what every rank concludes from the same reports if the load cannot go ahead."""
    for rank, report in enumerate(reports):
        if report.open_failed:
            raise RuntimeError(f"Fail to open on rank={rank}, see the error of that rank")
    if any(report.gpu_available < 0 for report in reports):
        raise RuntimeError(f"Fail to query {device_label(device)} memory on at least one rank")
    if not all(0 < report.memory_fraction <= 1 for report in reports):
        raise ValueError("free_memory_fraction must be in (0, 1] on every rank")
    if len({report.memory_fraction for report in reports}) > 1:
        raise ValueError("free_memory_fraction must be identical on every rank")


def settle_resources(process_group,
                     *,
                     device,
                     memory_fraction,
                     in_memory_files=False,
                     can_uring=True,
                     can_mmap=True,
                     local_error=None) -> ResourceBudget:
    """Return the CPUs, host memory and device memory every rank of the group may use.

    ``local_error`` is what already failed on this rank: the exchange tells the other ranks, and every rank raises.
    """
    try:
        report = inspect_rank(device,
                              memory_fraction=memory_fraction,
                              in_memory_files=in_memory_files,
                              open_failed=local_error is not None)
    except Exception as error:  # pylint: disable=broad-exception-caught
        report, local_error = _FAILED_REPORT, local_error or error
    reports = [report]
    if process_group is not None:
        record = report.pack()
        width, can_uring, can_mmap = agree_io(len(record), can_uring, can_mmap, process_group, device)
        records = collect_records(record.ljust(width, b"\0"), process_group, device)
        reports = [RankReport.unpack(record) for record in records]
    if local_error is not None:
        raise local_error
    _check_reports(reports, device)

    # The shared budget must fit on every rank.
    fraction = reports[0].memory_fraction
    gpu_budget = int(min(report.gpu_available for report in reports) * fraction)
    if gpu_budget == 0:
        raise RuntimeError("Fail to select memory budget: device memory budget is zero on at least one rank")
    cpus, host_memory = map(min, zip(*divide_scopes(reports)))
    ranks_by_host = collections.Counter(report.scopes[0].key for report in reports)
    return ResourceBudget(cpus, int(host_memory * fraction), gpu_budget, max(ranks_by_host.values()),
                          all(report.in_memory_files for report in reports), can_uring, can_mmap)
