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

import os
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from test.ci_system.ci_register import register_cuda_ci

import pytest
from tokenspeed_kernel import platform as kernel_platform
from tokenspeed_kernel.platform import ArchVersion, PlatformInfo

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.utils import common
from tokenspeed.runtime.utils.launcher import prepare_worker_start_context

register_cuda_ci(est_time=5, suite="runtime-1gpu")


class _Process:
    """Affinity is unavailable on macOS; keep state as a Linux task would."""

    pid = 123

    def __init__(self, cpus):
        self.cpus = list(cpus)
        self.memory_nodes = []

    def cpu_affinity(self, cpus=None):
        if cpus is not None:
            self.cpus = list(cpus)
        return list(self.cpus)


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setenv("TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY", "true")
    monkeypatch.delenv("CPU_AFFINITY_CONF", raising=False)
    process = _Process(range(8))
    monkeypatch.setattr(common.psutil, "Process", lambda: process)
    monkeypatch.setattr(common.psutil, "cpu_count", lambda: 8)
    # Device d sits on host node d; record the binds instead of changing this process's policy.
    monkeypatch.setattr(common, "host_numa_node", lambda device_id: device_id)
    monkeypatch.setattr(common, "bind_pages_to_node", process.memory_nodes.append)
    monkeypatch.setattr(common, "numa_binding_available", lambda: True)
    platform = PlatformInfo(
        vendor="nvidia",
        arch_version=ArchVersion(9, 1),
        device_name="test",
        device_count=2,
        total_memory=0,
        memory_bandwidth=0,
        sm_count=0,
        max_threads_per_sm=0,
        max_shared_memory_per_sm=0,
        numa_cpu_affinity=((0, 1, 4, 5), (2, 3, 6, 7)),
    )
    return process, platform


@pytest.mark.parametrize("vendor", ["nvidia", "amd"])
def test_worker_binding_is_vendor_scoped(monkeypatch, worker, vendor):
    process, platform = worker
    monkeypatch.setattr(
        common, "current_platform", lambda: replace(platform, vendor=vendor)
    )
    common.maybe_set_numa_aware_cpu_affinity(1)
    assert process.cpus == ([2, 3, 6, 7] if vendor != "amd" else list(range(8)))
    assert process.memory_nodes == ([1] if vendor != "amd" else [])


@pytest.mark.parametrize("restricted", [False, True])
def test_disabled_or_externally_constrained_affinity_is_preserved(
    monkeypatch, worker, restricted
):
    process, platform = worker
    if restricted:
        process.cpus = [1, 3, 5, 7]
    else:
        monkeypatch.setenv("TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY", "false")
    original = process.cpus[:]
    monkeypatch.setattr(common, "current_platform", lambda: platform)
    common.maybe_set_numa_aware_cpu_affinity(0)
    assert process.cpus == original
    assert process.memory_nodes == []


@pytest.mark.parametrize("missing", ["libnuma", "host node"])
def test_the_pin_holds_without_a_memory_bind(monkeypatch, worker, missing):
    process, platform = worker
    if missing == "libnuma":
        monkeypatch.setattr(common, "numa_binding_available", lambda: False)
    else:
        monkeypatch.setattr(common, "host_numa_node", lambda device_id: None)
    monkeypatch.setattr(common, "current_platform", lambda: platform)
    common.maybe_set_numa_aware_cpu_affinity(1)
    assert process.cpus == [2, 3, 6, 7]
    assert process.memory_nodes == []


def test_pta_affinity_configuration_does_not_change_nvidia(monkeypatch, worker):
    process, platform = worker
    monkeypatch.setenv("CPU_AFFINITY_CONF", "2")
    monkeypatch.setattr(common, "current_platform", lambda: platform)
    common.maybe_set_numa_aware_cpu_affinity(0)
    assert process.cpus == [0, 1, 4, 5]


@pytest.mark.parametrize("device_id,affinity", [(0, ()), (0, ((),)), (2, ((0, 1),))])
def test_unknown_device_affinity_is_not_guessed(
    monkeypatch, worker, device_id, affinity
):
    process, platform = worker
    monkeypatch.setattr(
        common,
        "current_platform",
        lambda: replace(platform, numa_cpu_affinity=affinity),
    )
    common.maybe_set_numa_aware_cpu_affinity(device_id)
    assert process.cpus == list(range(8))


def test_nvidia_permission_errors_still_propagate(monkeypatch, worker):
    process, platform = worker

    def affinity(cpus=None):
        if cpus is not None:
            raise PermissionError("affinity denied")
        return list(range(8))

    monkeypatch.setattr(process, "cpu_affinity", affinity)
    monkeypatch.setattr(common, "current_platform", lambda: platform)
    with pytest.raises(PermissionError):
        common.maybe_set_numa_aware_cpu_affinity(0)
    assert process.cpus == list(range(8))


@pytest.mark.parametrize(
    "device,flag,legacy,expected",
    [
        ("npu", None, None, [4, 2]),
        ("npu", "true", None, [4, 2]),
        ("npu", "false", None, [None, None]),
        ("npu", None, "false", [None, None]),
        ("npu", "false", "true", [None, None]),
        ("npu", "true", "false", [4, 2]),
        ("cuda", "true", None, [None, None]),
    ],
)
@pytest.mark.parametrize("path", [None, "/etc/npu-cpus.json"])
def test_shared_affinity_switch_at_spawn(
    monkeypatch, device, flag, legacy, expected, path
):
    for name, value in (
        ("TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY", flag),
        ("TOKENSPEED_NPU_NUMA_AWARE_WORKER_AFFINITY", legacy),
        ("TOKENSPEED_NPU_CPU_TOPOLOGY_PATH", path),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    bound = []
    configured = []

    @contextmanager
    def bind(device_id):
        bound.append(device_id)
        try:
            yield
        finally:
            bound.pop()

    def prepare(device_ids, reserve, *, topology_path):
        assert device_ids == (2, 4)
        assert topology_path == path
        return bind

    @contextmanager
    def configure():
        configured.append(True)
        try:
            yield
        finally:
            configured.pop()

    monkeypatch.setattr(kernel_platform, "prepare_npu_worker_cpu_affinity", prepare)
    monkeypatch.setattr(
        common, "numa_bound_worker_start", lambda device_id: nullcontext()
    )
    mapping = Mapping(world_size=2, base_gpu_id=2, gpu_id_step=2)
    warning = (
        pytest.warns(FutureWarning, match="Ignoring it" if flag else "Using it")
        if legacy is not None
        else nullcontext()
    )
    with warning:
        start_context = prepare_worker_start_context(device, mapping, 2, configure)
    observed = []
    for rank, expected_id in zip((1, 0), expected):
        # A CUDA start and an enabled NPU policy need a resolved rank to look up the device.
        rank_mapping = Mapping(
            rank=rank if expected_id is not None or device == "cuda" else None,
            world_size=2,
            base_gpu_id=2,
            gpu_id_step=2,
        )
        with pytest.raises(FileNotFoundError):
            with start_context(rank_mapping):
                assert configured
                observed.append(bound[-1] if bound else None)
                raise FileNotFoundError("missing worker executable")
        assert not configured and not bound
    assert observed == expected


@pytest.mark.parametrize(
    "enabled,missing",
    [(True, None), (False, None), (True, "libnuma"), (True, "host node")],
)
def test_a_cuda_worker_starts_on_its_numa_node(monkeypatch, worker, enabled, missing):
    """The launcher creates each CUDA worker while this thread holds the
    device's NUMA-local CPUs and host-node memory policy, so the child
    inherits both; the thread gets its own back afterwards."""
    process, platform = worker
    monkeypatch.setenv("TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY", str(enabled).lower())
    if missing == "libnuma":
        monkeypatch.setattr(common, "numa_binding_available", lambda: False)
    elif missing == "host node":
        monkeypatch.setattr(common, "host_numa_node", lambda device_id: None)
    monkeypatch.setattr(common, "current_platform", lambda: platform)
    affinity = [set(range(8))]
    monkeypatch.setattr(common.os, "sched_getaffinity", lambda pid: affinity[-1])
    monkeypatch.setattr(
        common.os, "sched_setaffinity", lambda pid, cpus: affinity.append(set(cpus))
    )
    nodes = []

    @contextmanager
    def pages_on_node(node):
        nodes.append(node)
        try:
            yield
        finally:
            nodes.pop()

    monkeypatch.setattr(common, "pages_on_node", pages_on_node)
    start_context = prepare_worker_start_context(
        "cuda", Mapping(world_size=2), 2, nullcontext
    )
    seen = []
    for rank in (1, 0):
        with start_context(Mapping(rank=rank, world_size=2)):
            seen.append((affinity[-1], list(nodes)))
        assert affinity[-1] == set(range(8)) and not nodes
    if enabled and missing is None:
        assert seen == [({2, 3, 6, 7}, [1]), ({0, 1, 4, 5}, [0])]
    elif enabled:
        assert seen == [({2, 3, 6, 7}, [None]), ({0, 1, 4, 5}, [None])]
    else:
        assert seen == [(set(range(8)), [])] * 2
    assert process.memory_nodes == []


@pytest.mark.parametrize("shared", [None, "", "  "])
def test_legacy_opt_out_preserves_pta_binding(monkeypatch, shared):
    if shared is None:
        monkeypatch.delenv("TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY", raising=False)
    else:
        monkeypatch.setenv("TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY", shared)
    monkeypatch.setenv("TOKENSPEED_NPU_NUMA_AWARE_WORKER_AFFINITY", "false")
    monkeypatch.setenv("CPU_AFFINITY_CONF", "2")
    mapping = Mapping(world_size=1)
    with pytest.warns(FutureWarning, match="TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY"):
        start_context = prepare_worker_start_context("npu", mapping, 1, nullcontext)
    with start_context(mapping):
        assert os.environ["CPU_AFFINITY_CONF"] == "2"
