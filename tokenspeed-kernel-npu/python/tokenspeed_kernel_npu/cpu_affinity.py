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

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# DCMI's TOPO_INFO_MAX_LENTH; length is an output, not a buffer-size input.
_TOPO_INFO_MAX_LENGTH = 32


def _parse_cpu_list(value: str) -> tuple[int, ...]:
    """Expand DCMI ranges, including non-contiguous x86 SMT CPU sets."""
    if not value.strip():
        return ()
    cpus: set[int] = set()
    for part in value.strip().split(","):
        match = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", part.strip())
        if match is None:
            raise ValueError(f"Invalid DCMI CPU range: {part!r}")
        start = int(match[1])
        end = int(match[2]) if match[2] is not None else start
        if end < start:
            raise ValueError(f"Reversed DCMI CPU range: {part!r}")
        cpus.update(range(start, end + 1))
    return tuple(sorted(cpus))


def _check_status(operation: str, status: int) -> None:
    if status != 0:
        raise RuntimeError(f"{operation} returned {status}")


def detect_npu_cpu_affinity(device_ids: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """Query affinity by Torch-visible ordinal after ACL initialization.

    ACL translates each visible ordinal to a physical chip ID. DCMI maps that
    ID to a card/chip pair, then returns its host-local logical CPU IDs. The
    planner intersects locality with the launcher's allowed whole-core groups.
    Only an explicitly unsupported affinity query permits host-NUMA placement.
    Other failures identify the missing driver/runtime information and abort.
    """
    try:
        acl = ctypes.CDLL("libascendcl.so")
        dcmi = ctypes.CDLL("libdcmi.so")
        try:
            get_physical_id = acl.aclrtGetPhyDevIdByUserDevId
        except AttributeError:
            # Older CANN uses this misleading name for the same user-ID API.
            # See aclcppdevg_03_2060 in the CANN Runtime API reference.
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
        _check_status("dcmi_init", dcmi.dcmi_init())
    except (OSError, AttributeError, RuntimeError) as exc:
        raise RuntimeError(f"Cannot discover NPU CPU affinity: {exc}") from exc

    result: list[tuple[int, ...]] = []
    for user_device_id in device_ids:
        try:
            physical_id = ctypes.c_int32(-1)
            _check_status(
                "ACL physical device lookup",
                get_physical_id(user_device_id, ctypes.byref(physical_id)),
            )
            if physical_id.value < 0:
                raise ValueError(f"Invalid physical device ID: {physical_id.value}")
            card_id, chip_id = ctypes.c_int(-1), ctypes.c_int(-1)
            _check_status(
                "DCMI card/chip lookup",
                get_card_chip(
                    ctypes.byref(card_id), ctypes.byref(chip_id), physical_id.value
                ),
            )
            if card_id.value < 0 or chip_id.value < 0:
                raise ValueError("DCMI returned an invalid card/chip ID")
            buffer = ctypes.create_string_buffer(_TOPO_INFO_MAX_LENGTH)
            length = ctypes.c_int()
            status = get_affinity(
                card_id.value, chip_id.value, buffer, ctypes.byref(length)
            )
            if status == -8255:  # DCMI_ERR_CODE_NOT_SUPPORT: expected on A3 supernodes.
                result.append(())
                continue
            _check_status("DCMI CPU affinity lookup", status)
            if not 0 <= length.value < len(buffer):
                raise ValueError(f"Invalid DCMI CPU list length: {length.value}")
            cpus = _parse_cpu_list(buffer.value.decode("ascii"))
            if not cpus:
                raise ValueError("DCMI returned an empty CPU list without NOT_SUPPORT")
            result.append(cpus)
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(
                f"Cannot map NPU {user_device_id} to CPUs: {exc}"
            ) from exc
    return tuple(result)


def _discover_npu_affinity(device_ids: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """Own an ACL session in the disposable probe, without importing PTA."""
    acl = ctypes.CDLL("libascendcl.so")
    acl.aclInit.argtypes = [ctypes.c_char_p]
    acl.aclInit.restype = ctypes.c_int
    acl.aclFinalize.argtypes = []
    acl.aclFinalize.restype = ctypes.c_int
    _check_status("aclInit", acl.aclInit(None))
    try:
        return detect_npu_cpu_affinity(device_ids)
    finally:
        _check_status("aclFinalize", acl.aclFinalize())


@dataclass(frozen=True)
class CpuCore:
    """Allowed SMT siblings of one physical core on one NUMA node."""

    node: int
    cpus: tuple[int, ...]


@dataclass(frozen=True)
class AffinityPlan:
    worker_cpus: tuple[tuple[int, ...], ...]
    worker_nodes: tuple[int, ...]
    cores_per_worker: int
    reserved_cores: tuple[CpuCore, ...]


def read_cpu_topology(
    allowed_cpus: tuple[int, ...], sysfs_root: Path
) -> tuple[CpuCore, ...]:
    """Read physical-core identity without reconstructing IDs from CPU counts.

    Container CPU counts/online files may be virtualized. The caller's kernel
    affinity mask is the authority for usable IDs; sysfs supplies relationships.
    """
    allowed = set(allowed_cpus)
    if not allowed:
        raise RuntimeError("No CPUs are allowed for the NPU launcher")
    try:
        nodes = {}
        for path in sorted((sysfs_root / "node").glob("node[0-9]*/cpulist")):
            node = int(path.parent.name[4:])
            for cpu in allowed.intersection(_parse_cpu_list(path.read_text())):
                if cpu in nodes:
                    raise ValueError(f"CPU {cpu} appears in multiple NUMA nodes")
                nodes[cpu] = node
        missing = allowed.difference(nodes)
        if missing:
            raise ValueError(f"Missing NUMA placement for CPUs {sorted(missing)}")
        groups = {}
        for cpu in sorted(allowed):
            path = sysfs_root / f"cpu/cpu{cpu}/topology/thread_siblings_list"
            siblings = tuple(
                sorted(allowed.intersection(_parse_cpu_list(path.read_text())))
            )
            if cpu not in siblings or any(nodes[x] != nodes[cpu] for x in siblings):
                raise ValueError(f"Inconsistent SMT/NUMA topology for CPU {cpu}")
            groups[cpu] = siblings
        if any(
            groups[sibling] != siblings
            for siblings in groups.values()
            for sibling in siblings
        ):
            raise ValueError("Asymmetric SMT sibling topology")
        return tuple(
            CpuCore(nodes[cpus[0]], cpus) for cpus in sorted(set(groups.values()))
        )
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Cannot discover physical CPU topology under {sysfs_root}: {exc}. "
            "Expose the host NUMA and SMT topology in the container."
        ) from exc


def _plan_for_core_count(
    count: int,
    cores: tuple[CpuCore, ...],
    partial_cores: tuple[CpuCore, ...],
    choices: list[dict[int, tuple[int, ...]]],
    eligible: list[dict[int, tuple[int, ...]]],
    node_ids: list[int],
    locality: list[int],
    worker_count: int,
) -> AffinityPlan | None:
    candidates = [
        tuple(node for node in node_ids if len(e[node]) >= count) for e in eligible
    ]
    if any(not nodes for nodes in candidates):
        return None
    # Only cores reachable by workers that can fit on this node count.
    capacity = {
        node: len({core for e in eligible if len(e[node]) >= count for core in e[node]})
        for node in node_ids
    }
    if sum(size // count for size in capacity.values()) < worker_count:
        return None
    order = sorted(
        range(worker_count),
        key=lambda rank: (len(candidates[rank]), len(choices[rank]), rank),
    )
    residents = {node: [] for node in node_ids}
    assignments = {}

    def match_node(node, ranks):
        # Match core slots rather than greedily consuming a scarce core
        # required by a later worker with a narrower device-local mask.
        owners = {}

        def assign(slot, seen):
            rank, _ = slot
            for core in eligible[rank][node]:
                if core in seen:
                    continue
                seen.add(core)
                if core not in owners or assign(owners[core], seen):
                    owners[core] = slot
                    return True
            return False

        for rank in ranks:
            for slot in range(count):
                if not assign((rank, slot), set()):
                    return None
        return {
            rank: tuple(i for i, owner in owners.items() if owner[0] == rank)
            for rank in ranks
        }

    failed = set()

    def place(index):
        if index == len(order):
            return True
        state = tuple(
            tuple(sorted(locality[r] for r in residents[n])) for n in node_ids
        )
        if state in failed:
            return False
        rank = order[index]
        nodes = sorted(
            candidates[rank],
            key=lambda node: (
                -(capacity[node] - len(residents[node]) * count),
                node,
            ),
        )
        for node in nodes:
            ranks = residents[node] + [rank]
            matching = match_node(node, ranks)
            if matching is None:
                continue
            previous = {r: assignments[r] for r in residents[node]}
            residents[node].append(rank)
            assignments.update(matching)
            if place(index + 1):
                return True
            residents[node].pop()
            del assignments[rank]
            assignments.update(previous)
        failed.add(state)
        return False

    if not place(0):
        return None
    used = {i for indices in assignments.values() for i in indices}
    masks = tuple(
        tuple(sorted(cpu for i in assignments[r] for cpu in choices[r][i]))
        for r in range(worker_count)
    )
    return AffinityPlan(
        masks,
        tuple(cores[assignments[r][0]].node for r in range(worker_count)),
        count,
        tuple(core for i, core in enumerate(cores) if i not in used) + partial_cores,
    )


def plan_cpu_affinity(
    cores: tuple[CpuCore, ...],
    device_affinities: tuple[tuple[int, ...], ...],
    reserve_percent: int,
) -> AffinityPlan:
    """Maximize equal physical cores per worker without crossing NUMA nodes.

    Empty device affinity means explicitly unsupported NPU locality: place by
    host NUMA. Reserve whole physical cores globally, including their siblings.
    Use every allowed SMT sibling of an assigned core. Never share a physical
    core between workers, including when the container exposes only one sibling.
    """
    if not 0 <= reserve_percent < 100:
        raise ValueError("NPU CPU reserve percent must be in [0, 100)")
    if not device_affinities or not cores:
        raise ValueError("CPU affinity requires at least one worker and physical core")
    all_cpus = [cpu for core in cores for cpu in core.cpus]
    if any(not core.cpus for core in cores) or len(set(all_cpus)) != len(all_cpus):
        raise ValueError("Physical core groups must be nonempty and disjoint")
    widths = {len(core.cpus) for core in cores}
    if len(widths) > 1:
        max_width = max(widths)
        partial_cores = tuple(core for core in cores if len(core.cpus) < max_width)
        cores = tuple(core for core in cores if len(core.cpus) == max_width)
    else:
        partial_cores = ()
    worker_count = len(device_affinities)
    budget = len(cores) * (100 - reserve_percent) // 100
    node_ids = sorted({core.node for core in cores})
    # A worker can use only those allowed siblings also reported as NPU-local.
    choices = []
    for affinity in device_affinities:
        mask = set(affinity)
        choices.append(
            {
                i: core.cpus
                for i, core in enumerate(cores)
                if not mask or set(core.cpus).issubset(mask)
            }
        )

    eligible = [
        {node: tuple(i for i in choice if cores[i].node == node) for node in node_ids}
        for choice in choices
    ]
    # Workers with the same eligible cores are interchangeable on a node.
    classes = {}
    locality = [classes.setdefault(tuple(choice), len(classes)) for choice in choices]
    for count in range(budget // worker_count, 0, -1):
        result = _plan_for_core_count(
            count,
            cores,
            partial_cores,
            choices,
            eligible,
            node_ids,
            locality,
            worker_count,
        )
        if result is not None:
            return result
    partial_note = (
        f" after excluding {len(partial_cores)} partial-SMT core(s)"
        if partial_cores
        else ""
    )
    raise RuntimeError(
        f"Cannot give {worker_count} NPU workers equal nonempty physical-core sets "
        f"within single NUMA nodes while reserving {reserve_percent}%{partial_note}. "
        "Check the container cpuset, NPU-local CPU overlap and local worker count."
    )


@contextmanager
def affinity_for_spawn(cpus: tuple[int, ...]):
    """Narrow only the launching thread; fork/exec and new threads inherit it.

    Restore the launcher even when starting a child fails. No post-fork Python
    callback or rebinding of unrelated launcher threads is required.
    """
    previous = os.sched_getaffinity(0)
    if not cpus or not set(cpus).issubset(previous):
        raise RuntimeError(
            "Planned NPU CPUs are no longer allowed by the launcher cpuset"
        )
    try:
        os.sched_setaffinity(0, cpus)
        if os.sched_getaffinity(0) != set(cpus):
            raise RuntimeError(
                "Kernel did not apply the complete NPU CPU affinity mask"
            )
        yield
    finally:
        os.sched_setaffinity(0, previous)
        if os.sched_getaffinity(0) != previous:
            raise RuntimeError("Failed to restore launcher CPU affinity")


def prepare_worker_cpu_affinity(
    device_ids: tuple[int, ...], reserve_percent: int
) -> Callable[[int], AbstractContextManager[None]]:
    """Plan all local workers together and return a spawn binder keyed by device ID.

    Device IDs use the child's Torch-visible numbering. The caller must give
    independently launched engines disjoint CPU sets (for example P/D roles).
    """
    if not device_ids or min(device_ids) < 0 or len(set(device_ids)) != len(device_ids):
        raise ValueError(
            "NPU worker device IDs must be nonempty, unique and nonnegative"
        )
    if os.environ.get("CPU_AFFINITY_CONF"):
        raise RuntimeError(
            "Unset CPU_AFFINITY_CONF when TokenSpeed NPU affinity is enabled: "
            "PTA thread binding could override the worker's planned CPU set."
        )
    cores = read_cpu_topology(
        tuple(sorted(os.sched_getaffinity(0))), Path("/sys/devices/system")
    )
    # Keep ACL initialization and its default-device context out of the launcher.
    # Visibility is inherited unchanged by both this probe and the real workers.
    # PTA/native initialization can write diagnostics to stdout. Keep the result
    # on a separate channel rather than interpreting those diagnostics as JSON.
    with tempfile.TemporaryDirectory(prefix="tokenspeed-npu-affinity-") as directory:
        result_path = Path(directory) / "affinity.json"
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json, sys; "
                "from pathlib import Path; "
                "from tokenspeed_kernel_npu.cpu_affinity import _discover_npu_affinity; "
                f"Path(sys.argv[1]).write_text(json.dumps(_discover_npu_affinity({device_ids!r})))",
                str(result_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if probe.returncode:
            raise RuntimeError(f"NPU affinity discovery failed: {probe.stderr.strip()}")
        try:
            affinities = json.loads(result_path.read_text())
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"NPU affinity discovery returned no valid result: {exc}"
            ) from exc
    device_affinities = tuple(tuple(mask) for mask in affinities)
    unsupported = tuple(
        device
        for device, mask in zip(device_ids, device_affinities, strict=True)
        if not mask
    )
    if unsupported:
        logger.info(
            "DCMI does not report CPU locality for NPUs %s; "
            "using balanced placement across the allowed host NUMA nodes",
            unsupported,
        )
    widths = {len(core.cpus) for core in cores}
    if len(widths) > 1:
        max_width = max(widths)
        partial_count = sum(len(core.cpus) < max_width for core in cores)
        logger.info(
            "Container cpuset exposes mixed SMT widths %s; "
            "reserving %d partial-SMT physical core(s) outside "
            "worker masks and planning over %d full-width (SMT=%d) core(s)",
            sorted(widths),
            partial_count,
            len(cores) - partial_count,
            max_width,
        )
    plan = plan_cpu_affinity(cores, device_affinities, reserve_percent)
    for device, node, cpus in zip(
        device_ids, plan.worker_nodes, plan.worker_cpus, strict=True
    ):
        logger.info(
            "NPU %d: NUMA %d, %d physical cores, "
            "%d logical CPUs %s; %d physical "
            "cores remain outside this launch's worker masks",
            device,
            node,
            plan.cores_per_worker,
            len(cpus),
            cpus,
            len(plan.reserved_cores),
        )
    cpus_by_device = dict(zip(device_ids, plan.worker_cpus, strict=True))

    def bind_cpu(device_id: int) -> AbstractContextManager[None]:
        return affinity_for_spawn(cpus_by_device[device_id])

    return bind_cpu
