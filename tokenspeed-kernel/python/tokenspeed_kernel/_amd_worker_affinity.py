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

"""CPU slices for ROCm workers: each rank gets its own cores near its GPU."""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

from tokenspeed_kernel.worker_affinity import (
    AFFINITY_SWITCH,
    affinity_enabled,
    affinity_for_spawn,
    parse_cpu_list,
    run_device_probe,
)

logger = logging.getLogger(__name__)

_CPU_ROOT = Path("/sys/devices/system/cpu")
_PCI_ROOT = Path("/sys/bus/pci/devices")


def _read_local_cpus(device_ids: tuple[int, ...]) -> list[list[int]]:
    """Return each visible device's host-local CPUs from its PCI sysfs entry."""
    import torch

    local_cpus = []
    for device_id in device_ids:
        props = torch.cuda.get_device_properties(device_id)
        address = (
            f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:"
            f"{props.pci_device_id:02x}.0"
        )
        cpus = parse_cpu_list((_PCI_ROOT / address / "local_cpulist").read_text())
        local_cpus.append(sorted(cpus))
    return local_cpus


def _physical_cores(cpus: set[int]) -> list[tuple[int, ...]]:
    """Group ``cpus`` by physical core, in the order of each core's first CPU."""
    cores = set()
    for cpu in cpus:
        siblings = _CPU_ROOT / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        cores.add(tuple(sorted(parse_cpu_list(siblings.read_text()) & cpus)))
    return sorted(cores)


def _slice_cpus(
    local_cpus: dict[int, set[int]], allowed: set[int]
) -> dict[int, tuple[int, ...]]:
    """Give each device an equal run of whole cores from its allowed local CPUs.

    Devices with the same local CPUs divide them. Returns no slices when one
    device would get no core: a worker must not share a sliced neighbor's CPUs.
    """
    groups: dict[frozenset[int], list[int]] = {}
    for device_id, cpus in sorted(local_cpus.items()):
        groups.setdefault(frozenset(cpus & allowed), []).append(device_id)
    slices = {}
    for cpus, devices in groups.items():
        cores = _physical_cores(set(cpus))
        count = len(cores) // len(devices)
        if not count:
            return {}
        for i, device_id in enumerate(devices):
            own = cores[i * count : (i + 1) * count]
            slices[device_id] = tuple(sorted(cpu for core in own for cpu in core))
    return slices


def prepare_amd_worker_affinity(
    device_ids: tuple[int, ...], *, stop_requested: Callable[[], bool] | None = None
) -> Callable[[int], AbstractContextManager[None]] | None:
    """Plan one CPU slice per worker inside the CPUs the launcher may use.

    A taskset or container cpuset stays the upper bound: workers divide it
    instead of all running on all of it. Returns None, so that every worker
    inherits the launcher's mask, when the switch is off, a GPU's local CPUs
    are unknown, or the allowed CPUs cannot give each worker a local core.
    """
    if not affinity_enabled(AFFINITY_SWITCH):
        return None
    probed = run_device_probe(__name__, device_ids, stop_requested=stop_requested)
    if probed is None:
        return None
    local_cpus = {i: set(cpus) for i, cpus in zip(device_ids, probed, strict=True)}
    try:
        slices = _slice_cpus(local_cpus, os.sched_getaffinity(0))
    except OSError as exc:
        logger.warning(f"Cannot read the host's CPU topology: {exc}")
        return None
    if not slices:
        logger.warning(
            "The launcher's CPUs do not hold one core near its GPU for each of "
            f"{len(device_ids)} workers: the workers share the launcher's CPUs"
        )
        return None

    @contextmanager
    def bind(device_id: int):
        with affinity_for_spawn(slices[device_id]):
            logger.info(
                f"Launching worker for GPU {device_id} on CPUs {slices[device_id]}"
            )
            # No host node: the worker keeps the inherited memory policy.
            yield None

    return bind


if __name__ == "__main__":
    device_ids = tuple(map(int, sys.argv[2:]))
    Path(sys.argv[1]).write_text(json.dumps(_read_local_cpus(device_ids)))
