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
import warnings
from collections import Counter
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_DEFAULT_CPU_RESERVE_PERCENT = 10

# DCMI's TOPO_INFO_MAX_LENTH; length is an output, not a buffer-size input.
_TOPO_INFO_MAX_LENGTH = 32


class _AffinityUnavailable(RuntimeError):
    """The launch environment cannot support a safe worker partition."""


def _parse_cpu_list(value: str, *, allowed: set[int] | None = None) -> tuple[int, ...]:
    """Expand Linux CPU lists, checking configured IDs before adding them."""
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
        for cpu in range(start, end + 1):
            if allowed is not None and cpu not in allowed:
                raise ValueError(f"CPU {cpu} is outside the allowed cpuset")
            cpus.add(cpu)
    return tuple(sorted(cpus))


def _check_status(operation: str, status: int) -> None:
    if status != 0:
        raise RuntimeError(f"{operation} returned {status}")


def detect_npu_cpu_affinity(device_ids: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """Query affinity by Torch-visible ordinal after ACL initialization.

    ACL translates each visible ordinal to a physical chip ID. DCMI maps that
    ID to a card/chip pair, then returns its host-local logical CPU IDs. The
    planner intersects locality with the launcher's allowed whole-core groups.
    An empty result for a device marks unsupported locality discovery.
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
            raise _AffinityUnavailable(
                f"Missing NUMA placement for CPUs {sorted(missing)}"
            )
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
    except (FileNotFoundError, PermissionError) as exc:
        raise _AffinityUnavailable(
            f"Expose the host NUMA and SMT topology in the container: {exc}"
        ) from exc
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Cannot discover physical CPU topology under {sysfs_root}: {exc}. "
            "Expose the host NUMA and SMT topology in the container."
        ) from exc


def _numa_distances(
    sysfs_root: Path, device_affinities: tuple[tuple[int, ...], ...]
) -> tuple[dict[int, int], ...] | None:
    """Read optional node distances, including CPU nodes outside the cpuset."""
    root = sysfs_root / "node"
    try:
        # Each row uses online-node order, even when node IDs have gaps.
        nodes = _parse_cpu_list((root / "online").read_text())
        rows = {}
        for node in nodes:
            directory = root / f"node{node}"
            cpus = set(_parse_cpu_list((directory / "cpulist").read_text()))
            values = tuple(map(int, (directory / "distance").read_text().split()))
            if len(values) != len(nodes) or any(value <= 0 for value in values):
                return None
            rows[node] = (cpus, dict(zip(nodes, values)))
    except (FileNotFoundError, PermissionError):
        return None

    costs = []
    for mask in device_affinities:
        local = [row for cpus, row in rows.values() if not cpus.isdisjoint(mask)]
        if not local:
            return None
        costs.append({node: min(row[node] for row in local) for node in nodes})
    return tuple(costs)


# Each NUMA pool groups physical cores by the number of visible siblings.
_CorePool = dict[int, list[CpuCore]]


def _match_node(
    pool: _CorePool,
    ranks: list[int],
    restricted: dict[int, _CorePool],
    demand: dict[int, int],
) -> dict[int, list[CpuCore]] | None:
    """Match overlapping device-local CPU lists before filling unrestricted slots."""
    assigned = {rank: [] for rank in ranks}
    for width, count in demand.items():
        owners = {}

        def assign(rank, seen):
            for core in restricted[rank][width]:
                if core in seen:
                    continue
                seen.add(core)
                if core not in owners or assign(owners[core], seen):
                    owners[core] = rank
                    return True
            return False

        for rank in restricted:
            for _ in range(count):
                if not assign(rank, set()):
                    return None
        for core, rank in owners.items():
            assigned[rank].append(core)
        remaining = (core for core in pool[width] if core not in owners)
        for rank in ranks:
            if rank not in restricted:
                assigned[rank].extend(next(remaining) for _ in range(count))
    return assigned


def _place_workers(
    pools: dict[int, _CorePool],
    local: list[dict[int, _CorePool]],
    distances: tuple[dict[int, int], ...],
    demand: dict[int, int],
    target: tuple[int, int] | None,
) -> tuple[tuple[int, int], dict[int, list[CpuCore]]] | None:
    """Minimize remote workers, then distance, for one common SMT composition."""
    capacity = {
        node: min(len(pool.get(w, ())) // n for w, n in demand.items())
        for node, pool in pools.items()
    }
    if sum(capacity.values()) < len(local):
        return None

    # A local mask may cover only part of a node. A remote placement can
    # use any free core on its chosen node, after satisfying local workers.
    choices = []
    group_sizes = Counter()
    group_slots = {}
    mask_classes = {}
    mask_ids = {}
    reachable = {node: {w: set() for w in demand} for node in pools}
    for rank, eligible in enumerate(local):
        options = []
        for node, slots in capacity.items():
            if not slots:
                continue
            if all(len(eligible[node].get(w, ())) >= n for w, n in demand.items()):
                options.append((0, 0, node))
                for width in demand:
                    reachable[node][width].update(eligible[node][width])
                if all(eligible[node][w] == pools[node][w] for w in demand):
                    continue
                signature = tuple(tuple(eligible[node][w]) for w in demand)
                mask_ids[rank, node] = mask_classes.setdefault(
                    signature, len(mask_classes)
                )
            options.append((1, distances[rank].get(node, 0), node))
        choices.append(options)
        # Workers with the same local options contend for the same slots.
        # A missing mask ID denotes the full pool on this node.
        group = tuple(
            (node, mask_ids.get((rank, node)))
            for remote, _, node in options
            if not remote
        )
        group_sizes[group] += 1
        if group not in group_slots:
            group_slots[group] = sum(
                min(len(eligible[node][w]) // count for w, count in demand.items())
                for node, _ in group
            )

    # Count overlapping local masks only once. Otherwise a scarce subset of
    # a socket can trigger a search over every permutation of identical NPUs.
    local_slots = sum(
        min(len(groups[w]) // n for w, n in demand.items())
        for groups in reachable.values()
    )
    shortage = sum(max(0, size - group_slots[g]) for g, size in group_sizes.items())
    # These bounds can count the same remote workers.
    min_remote = max(shortage, len(local) - local_slots)
    if target is not None and min_remote > target[0]:
        return None
    order = sorted(
        range(len(local)),
        key=lambda rank: sum(remote == 0 for remote, _, _ in choices[rank]),
    )
    # Lower bound ignoring contention. A known target lets larger masks fail
    # early if they would force a local worker onto a remote node.
    floor = [(0, 0)] * (len(order) + 1)
    for i in reversed(range(len(order))):
        remote, distance, _ = min(choices[order[i]])
        floor[i] = (floor[i + 1][0] + remote, floor[i + 1][1] + distance)
    min_distance = min(
        (cost for options in choices for remote, cost, _ in options if remote),
        default=0,
    )
    optimum_bound = max(floor[0], (min_remote, min_remote * min_distance))
    residents = {node: [] for node in pools}
    restricted = {node: {} for node in pools}
    seen = {}
    best = None

    def place(index, remote, distance):
        nonlocal best
        lower = (remote + floor[index][0], distance + floor[index][1])
        if (target is not None and lower > target) or (best and lower >= best[0]):
            return
        if index == len(order):
            assigned = {}
            for node, ranks in residents.items():
                if ranks:
                    matching = _match_node(pools[node], ranks, restricted[node], demand)
                    assert matching is not None
                    assigned.update(matching)
            best = ((remote, distance), assigned)
            return

        # Only the number of slots and the multiset of local masks affect
        # future matches. Keep rank IDs solely for the actual assignments.
        state = tuple(
            (len(residents[n]), tuple(sorted(mask_ids[r, n] for r in restricted[n])))
            for n in pools
        )
        if state in seen and seen[state] <= (remote, distance):
            return
        seen[state] = (remote, distance)
        rank = order[index]

        def priority(option):
            penalty, cost, node = option
            free = capacity[node] - len(residents[node])
            return penalty, cost, -free, node

        for penalty, cost, node in sorted(choices[rank], key=priority):
            ranks = residents[node]
            if len(ranks) >= capacity[node]:
                continue
            limits = restricted[node]
            if not penalty and (rank, node) in mask_ids:
                limits[rank] = local[rank][node]
                if _match_node(pools[node], ranks + [rank], limits, demand) is None:
                    del limits[rank]
                    continue
            ranks.append(rank)
            place(index + 1, remote + penalty, distance + cost)
            ranks.pop()
            limits.pop(rank, None)
            if best and (target is not None or best[0] == optimum_bound):
                return

    place(0, 0, 0)
    return best


def plan_cpu_affinity(
    cores: tuple[CpuCore, ...],
    device_affinities: tuple[tuple[int, ...], ...],
    reserve_percent: int,
    *,
    distances: tuple[dict[int, int], ...] | None = None,
) -> AffinityPlan:
    """Optimize locality, then grow equal masks within the global core budget.

    Each device supplies its local logical CPU IDs. A confirmed uniform device
    can use all cores. Optional distances give each device's cost per host node.
    All workers get the same mix of whole cores inside a single NUMA node.
    """
    if not 0 <= reserve_percent < 100:
        raise ValueError("NPU CPU reserve percent must be in [0, 100)")
    if not device_affinities or not cores:
        raise ValueError("CPU affinity requires at least one worker and physical core")
    if not all(device_affinities):
        raise _AffinityUnavailable("Cannot plan worker masks with unknown NPU locality")
    all_cpus = [cpu for core in cores for cpu in core.cpus]
    if any(not core.cpus for core in cores) or len(set(all_cpus)) != len(all_cpus):
        raise ValueError("Physical core groups must be nonempty and disjoint")
    workers = len(device_affinities)
    if distances is None:
        distances = tuple({} for _ in device_affinities)

    pools = {}
    for core in cores:
        pools.setdefault(core.node, {}).setdefault(len(core.cpus), []).append(core)
    local = []
    for affinity in device_affinities:
        mask = set(affinity)
        local.append(
            {
                node: {
                    width: [core for core in group if mask.issuperset(core.cpus)]
                    for width, group in pool.items()
                }
                for node, pool in pools.items()
            }
        )

    widths = Counter(len(core.cpus) for core in cores)
    budget = len(cores) * (100 - reserve_percent) // 100 // workers
    limits = {w: size // workers for w, size in widths.items()}

    # Any feasible plan can be reduced to one core of one of its widths
    # without worsening locality. Find that optimum before growing the masks.
    best = None
    for width, limit in limits.items():
        if budget and limit:
            result = _place_workers(pools, local, distances, {width: 1}, None)
            if result and (best is None or result[0] < best[0]):
                best = result
    if best is None:
        raise _AffinityUnavailable(
            f"Cannot give {workers} NPU workers equal nonempty physical-core sets "
            f"within single NUMA nodes while reserving {reserve_percent}%. "
            "Check the container cpuset and local worker count."
        )
    target, assignments = best
    # Prefer leaving the same reserve on full-width cores. If narrower
    # cores cannot fill the budget, use the remaining full-width cores.
    stages = sorted(limits.items(), reverse=True)
    if len(stages) > 1:
        widest, limit = stages[0]
        preferred = widths[widest] * (100 - reserve_percent) // 100 // workers
        if preferred < limit:
            stages[0] = (widest, preferred)
            stages.append((widest, limit))

    demand = {}
    for width, limit in stages:
        low = demand.get(width, 0)
        high = min(limit, low + budget - sum(demand.values()))
        while low < high:
            count = (low + high + 1) // 2
            result = _place_workers(
                pools, local, distances, {**demand, width: count}, target
            )
            if result is None:
                high = count - 1
            else:
                low = count
                assignments = result[1]
        if low:
            demand[width] = low

    used = {core for group in assignments.values() for core in group}
    return AffinityPlan(
        tuple(
            tuple(sorted(cpu for core in assignments[r] for cpu in core.cpus))
            for r in range(workers)
        ),
        tuple(assignments[r][0].node for r in range(workers)),
        sum(demand.values()),
        tuple(core for core in cores if core not in used),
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


def _read_worker_masks(
    path: Path, device_ids: tuple[int, ...], allowed: set[int]
) -> tuple[tuple[int, ...], ...]:
    def unique_ids(pairs):
        mapping = {}
        for key, value in pairs:
            if key in mapping:
                raise ValueError(f"Duplicate NPU ID {key!r}")
            mapping[key] = value
        return mapping

    try:
        mapping = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=unique_ids
        )
        if not isinstance(mapping, dict) or set(mapping) != set(map(str, device_ids)):
            raise ValueError(
                f"Expected exactly the visible worker NPU IDs {device_ids}"
            )
        masks = []
        for device in device_ids:
            value = mapping[str(device)]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"NPU {device} requires a nonempty CPU list string")
            masks.append(_parse_cpu_list(value, allowed=allowed))
        return tuple(masks)
    except ValueError as exc:
        raise ValueError(f"Invalid NPU CPU map {path}: {exc}") from exc


def _configured_plan(
    cores: tuple[CpuCore, ...],
    device_ids: tuple[int, ...],
    masks: tuple[tuple[int, ...], ...],
    reserve_percent: int,
) -> AffinityPlan:
    # These are final masks. Validate the entire launch before binding any worker.
    by_cpu = {cpu: core for core in cores for cpu in core.cpus}
    used = set()
    nodes = []
    counts = set()
    for device, mask in zip(device_ids, masks, strict=True):
        selected = {by_cpu[cpu] for cpu in mask}
        if used.intersection(selected):
            raise ValueError(f"NPU {device} shares a physical core with another worker")
        if sum(len(core.cpus) for core in selected) != len(mask):
            raise ValueError(f"NPU {device} must include all allowed SMT siblings")
        node = by_cpu[mask[0]].node
        if any(core.node != node for core in selected):
            raise ValueError(f"NPU {device} CPU mask spans multiple NUMA nodes")
        nodes.append(node)
        used.update(selected)
        counts.add((len(selected), len(mask)))
    if len(counts) != 1:
        raise ValueError("NPU workers must have equal physical and logical CPU counts")
    reserved = tuple(core for core in cores if core not in used)
    if len(reserved) * 100 < len(cores) * reserve_percent:
        raise ValueError(
            f"NPU CPU map leaves {len(reserved)} of {len(cores)} physical cores free, "
            f"below the configured {reserve_percent}% reserve"
        )
    return AffinityPlan(masks, tuple(nodes), len(used) // len(device_ids), reserved)


def _automatic_plan(
    cores: tuple[CpuCore, ...], device_ids: tuple[int, ...], reserve_percent: int
) -> AffinityPlan:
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
    if (
        not isinstance(affinities, list)
        or len(affinities) != len(device_ids)
        or any(
            not isinstance(mask, list)
            or any(type(cpu) is not int or cpu < 0 for cpu in mask)
            for mask in affinities
        )
    ):
        raise RuntimeError("NPU affinity discovery returned invalid CPU lists")
    device_affinities = tuple(tuple(mask) for mask in affinities)
    unsupported = tuple(
        device
        for device, mask in zip(device_ids, device_affinities, strict=True)
        if not mask
    )
    if unsupported:
        raise _AffinityUnavailable(
            f"DCMI does not report CPU locality for NPUs {unsupported}. "
            "Set TOKENSPEED_NPU_CPU_TOPOLOGY_PATH to supply explicit CPU masks."
        )
    distances = _numa_distances(Path("/sys/devices/system"), device_affinities)
    plan = plan_cpu_affinity(
        cores, device_affinities, reserve_percent, distances=distances
    )
    for device, mask, node, cpus in zip(
        device_ids, device_affinities, plan.worker_nodes, plan.worker_cpus, strict=True
    ):
        if not set(cpus).issubset(mask):
            logger.warning(
                "NPU %d cannot receive a fully local CPU set in this partition. "
                "Using NUMA %d outside its reported CPU affinity. Check the container cpuset.",
                device,
                node,
            )
    return plan


def prepare_worker_cpu_affinity(
    device_ids: tuple[int, ...],
    reserve_percent: int,
    *,
    topology_path: str | None,
) -> Callable[[int], AbstractContextManager[None]]:
    """Return a spawn binder for each visible NPU ID, reserving physical cores.

    A nonblank topology_path maps visible IDs to exact Linux CPU lists.
    None or a blank path requests automatic placement.
    Independent launchers must receive disjoint CPU sets from the deployment.
    """
    if not device_ids or min(device_ids) < 0 or len(set(device_ids)) != len(device_ids):
        raise ValueError(
            "NPU worker device IDs must be nonempty, unique and nonnegative"
        )
    if not 0 <= reserve_percent < 100:
        raise ValueError("NPU CPU reserve percent must be in [0, 100)")
    if os.environ.get("CPU_AFFINITY_CONF"):
        raise RuntimeError(
            "PTA and TokenSpeed cannot both bind NPU worker threads. "
            "Unset CPU_AFFINITY_CONF or set TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY=false."
        )
    allowed = os.sched_getaffinity(0)
    masks = None
    if topology_path and topology_path.strip():
        masks = _read_worker_masks(Path(topology_path), device_ids, allowed)
    try:
        cores = read_cpu_topology(tuple(sorted(allowed)), Path("/sys/devices/system"))
        if masks is None:
            plan = _automatic_plan(cores, device_ids, reserve_percent)
        else:
            plan = _configured_plan(cores, device_ids, masks, reserve_percent)
            logger.info("Using explicit NPU CPU masks from %s", topology_path)
    except _AffinityUnavailable as exc:
        if masks is not None:
            logger.warning(
                f"Cannot verify NPU CPU map {topology_path}. No masks were applied. "
                f"All local workers inherit the launcher CPU mask. {exc}"
            )
        else:
            logger.warning(f"Skipping CPU binding for all local NPU workers. {exc}")
        return lambda _: nullcontext()

    for device, node, cpus in zip(
        device_ids, plan.worker_nodes, plan.worker_cpus, strict=True
    ):
        logger.info(
            f"NPU {device}: NUMA {node}, {plan.cores_per_worker} physical cores, "
            f"{len(cpus)} logical CPUs {cpus}; {len(plan.reserved_cores)} physical "
            "cores remain outside this launch's worker masks"
        )
    cpus_by_device = dict(zip(device_ids, plan.worker_cpus, strict=True))

    def bind_cpu(device_id: int) -> AbstractContextManager[None]:
        return affinity_for_spawn(cpus_by_device[device_id])

    return bind_cpu


def prepare_worker_affinity_from_env(
    device_ids: tuple[int, ...],
) -> Callable[[int], AbstractContextManager[None]] | None:
    """Resolve Ascend launch settings and return a binder for the visible NPU IDs."""
    shared = "TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY"
    legacy = "TOKENSPEED_NPU_NUMA_AWARE_WORKER_AFFINITY"
    shared_set = bool(os.getenv(shared, "").strip())
    switch = shared
    if legacy in os.environ:
        action = (
            f"Ignoring it because {shared} is set."
            if shared_set
            else f"Using it until you set {shared}."
        )
        warnings.warn(f"{legacy} is deprecated. {action}", FutureWarning, stacklevel=2)
        if not shared_set:
            switch = legacy
    if shared_set or switch == legacy:
        raw = os.environ[switch].lower()
        if raw in ("false", "0", "no", "n"):
            return None
        if raw not in ("true", "1", "yes", "y"):
            warnings.warn(
                f'Invalid value for {switch}: "{raw}" is not a valid boolean value, using default "True"',
                stacklevel=2,
            )

    name = "TOKENSPEED_NPU_CPU_RESERVE_PERCENT"
    raw = os.getenv(name, str(_DEFAULT_CPU_RESERVE_PERCENT))
    try:
        reserve_percent = int(raw)
    except ValueError:
        warnings.warn(
            f'Invalid value for {name}: "{raw}" is not a valid integer value, '
            f'using default "{_DEFAULT_CPU_RESERVE_PERCENT}"',
            stacklevel=2,
        )
        reserve_percent = _DEFAULT_CPU_RESERVE_PERCENT
    return prepare_worker_cpu_affinity(
        device_ids,
        reserve_percent,
        topology_path=os.getenv("TOKENSPEED_NPU_CPU_TOPOLOGY_PATH"),
    )
