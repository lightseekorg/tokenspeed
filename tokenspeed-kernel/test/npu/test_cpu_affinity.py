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

"""NPU affinity planning with simulated driver topology and real Linux spawn tests."""

import ctypes
import json
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import pytest

pytest.importorskip("tokenspeed_kernel_npu")

from tokenspeed_kernel_npu import cpu_affinity as _npu_affinity
from tokenspeed_kernel_npu.cpu_affinity import (
    CpuCore,
    affinity_for_spawn,
    plan_cpu_affinity,
    read_cpu_topology,
)


class _Driver:
    """Small native ABI stand-in; no NPU is required to check ID translation."""

    def __init__(self, physical_ids, cpu_lists, *, legacy=False, failed_id=-1):
        int_ptr = ctypes.POINTER(ctypes.c_int)

        def physical(user_id, output):
            if user_id == failed_id:
                return 7
            output[0] = physical_ids[user_id]
            return 0

        def card_chip(card, chip, physical_id):
            # Deliberately unlike physical_id // 2: callers must use DCMI.
            card[0], chip[0] = 10 + physical_id, physical_id % 2
            return 0

        def affinity(card, chip, output, length):
            value = cpu_lists.get((card, chip))
            if isinstance(value, int):
                return value
            if value is None:
                return -1
            ctypes.memmove(output, value, len(value) + 1)
            length[0] = len(value)
            return 0

        self.aclInit = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p)(lambda _: 0)
        self.aclFinalize = ctypes.CFUNCTYPE(ctypes.c_int)(lambda: 0)
        self.dcmi_init = ctypes.CFUNCTYPE(ctypes.c_int)(lambda: 0)
        lookup = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int32, int_ptr)(physical)
        if legacy:
            self.aclrtGetPhyDevIdByLogicDevId = lookup
        else:
            self.aclrtGetPhyDevIdByUserDevId = lookup
        self.dcmi_get_card_id_device_id_from_phyid = ctypes.CFUNCTYPE(
            ctypes.c_int, int_ptr, int_ptr, ctypes.c_uint
        )(card_chip)
        self.dcmi_get_affinity_cpu_info_by_device_id = ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char),
            int_ptr,
        )(affinity)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    "cpu_list,expected",
    [
        (b"0-13,28-41", tuple(range(14)) + tuple(range(28, 42))),  # x86 SMT
        (b"144-191", tuple(range(144, 192))),  # 910B ARM
        (b"128-255,384-511", tuple(range(128, 256)) + tuple(range(384, 512))),
    ],
)
def test_visible_device_order_and_cpu_topology(monkeypatch, legacy, cpu_list, expected):
    driver = _Driver([7, 2], {(17, 1): cpu_list, (12, 0): b"0-3"}, legacy=legacy)
    monkeypatch.setattr(_npu_affinity.ctypes, "CDLL", lambda _: driver)
    # The runtime API, not an environment parser, owns visibility remapping.
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "1,0")
    assert _npu_affinity.detect_npu_cpu_affinity((0, 1)) == (expected, (0, 1, 2, 3))


@pytest.mark.parametrize("bad_list", [None, b"", b"NA", b"3-1", b"1,,2", b"-1"])
def test_unavailable_topology_preserves_other_device_ordinals(monkeypatch, bad_list):
    driver = _Driver([7, 2], {(17, 1): bad_list, (12, 0): b"4-5"})
    monkeypatch.setattr(_npu_affinity.ctypes, "CDLL", lambda _: driver)
    with pytest.raises(RuntimeError):
        _npu_affinity.detect_npu_cpu_affinity((0, 1))


def test_failed_mapping_is_not_treated_as_physical_device_zero(monkeypatch):
    driver = _Driver([7, 2], {(17, 1): b"0-3", (12, 0): b"4-5"}, failed_id=0)
    monkeypatch.setattr(_npu_affinity.ctypes, "CDLL", lambda _: driver)
    with pytest.raises(RuntimeError):
        _npu_affinity.detect_npu_cpu_affinity((0, 1))


@pytest.mark.parametrize(
    "failure", [OSError("driver unavailable"), AttributeError("old HDK")]
)
def test_optional_driver_unavailable(monkeypatch, failure):
    def unavailable(_):
        raise failure

    monkeypatch.setattr(_npu_affinity.ctypes, "CDLL", unavailable)
    with pytest.raises(RuntimeError, match="Cannot discover"):
        _npu_affinity.detect_npu_cpu_affinity((0, 1))


def test_unsupported_dcmi_marks_locality_unknown(monkeypatch):
    driver = _Driver([0], {(10, 0): -8255})
    monkeypatch.setattr(_npu_affinity.ctypes, "CDLL", lambda _: driver)
    assert _npu_affinity.detect_npu_cpu_affinity((0,)) == ((),)


def test_probe_skips_unused_devices_and_preserves_worker_order(monkeypatch):
    driver = _Driver([0, 1, 2, 3, 4], {(14, 0): b"8-9", (12, 0): b"2-3"}, failed_id=0)
    monkeypatch.setattr(_npu_affinity.ctypes, "CDLL", lambda _: driver)
    assert _npu_affinity._discover_npu_affinity((4, 2)) == ((8, 9), (2, 3))


def _cores(node_sizes, smt=2):
    result = []
    cpu = 0
    for node, size in enumerate(node_sizes):
        for _ in range(size):
            result.append(CpuCore(node, tuple(range(cpu, cpu + smt))))
            cpu += smt
    return tuple(result)


def _uniform(cores, workers):
    return (tuple(cpu for core in cores for cpu in core.cpus),) * workers


def _check_plan(cores, affinities, reserve, expected_cores):
    plan = plan_cpu_affinity(cores, affinities, reserve)
    assert plan.cores_per_worker == expected_cores
    assigned = set()
    node_by_cpu = {cpu: core.node for core in cores for cpu in core.cpus}
    for cpus, node, local in zip(
        plan.worker_cpus, plan.worker_nodes, affinities, strict=True
    ):
        assert cpus and not assigned.intersection(cpus)
        assert {node_by_cpu[cpu] for cpu in cpus} == {node}
        assert set(cpus).issubset(local)
        assigned.update(cpus)
        # Every allowed sibling is either allocated together or left outside the mask.
        for core in cores:
            assert not set(core.cpus).intersection(cpus) or set(core.cpus).issubset(
                cpus
            )
    assert len(set(map(len, plan.worker_cpus))) == 1
    assert len(plan.reserved_cores) * 100 >= len(cores) * reserve
    assert assigned.isdisjoint(cpu for core in plan.reserved_cores for cpu in core.cpus)
    return plan


def test_supernode_uneven_container_numa_uses_all_siblings_and_global_reserve():
    cores = _cores([72, 80, 80, 68])
    plan = _check_plan(cores, _uniform(cores, 16), 20, 15)
    assert [len(cpus) for cpus in plan.worker_cpus] == [30] * 16
    assert len(plan.reserved_cores) == 60


@pytest.mark.parametrize("smt", [1, 2])
def test_device_local_binding_is_not_based_on_host_architecture(smt):
    cores = _cores([48] * 4, smt)
    masks = [
        tuple(c for core in cores if core.node == node for c in core.cpus)
        for node in [3, 3, 2, 2, 0, 0, 1, 1]
    ]
    _check_plan(cores, tuple(masks), 20, 19)


def test_unreachable_node_does_not_inflate_placement_capacity():
    start = time.process_time()
    _check_plan(_cores([32] * 4, 1), (tuple(range(96)),) * 16, 20, 5)
    # The impossible six-core placement must be pruned before backtracking.
    assert time.process_time() - start < 5


def test_shared_numa_does_not_share_cores_between_workers():
    cores = _cores([40])
    _check_plan(cores, _uniform(cores, 8), 20, 4)


def test_matching_preserves_cores_for_worker_with_narrower_locality():
    cores = _cores([8], 1)
    plan = _check_plan(cores, (tuple(range(8)), tuple(range(4))), 0, 4)
    assert plan.worker_cpus[1] == (0, 1, 2, 3)


def test_independent_launchers_respect_disjoint_container_cpusets():
    cores = _cores([72, 80, 80, 68])
    first = tuple(c for i, c in enumerate(cores) if i % 2 == 0)
    second = tuple(c for i, c in enumerate(cores) if i % 2 == 1)
    plans = [_check_plan(cs, _uniform(cs, 8), 20, 15) for cs in (first, second)]
    assert set(sum(plans[0].worker_cpus, ())).isdisjoint(sum(plans[1].worker_cpus, ()))


@pytest.mark.parametrize("reserve", [-1, 100])
def test_invalid_reserve_is_rejected(reserve):
    with pytest.raises(ValueError, match="reserve"):
        plan_cpu_affinity(_cores([10]), ((),), reserve)


def test_no_valid_single_numa_placement_is_an_error():
    cores = _cores([1, 1])
    with pytest.raises(RuntimeError, match="Cannot give"):
        plan_cpu_affinity(cores, _uniform(cores, 3), 20)


def test_unknown_locality_cannot_be_planned_as_uniform():
    with pytest.raises(RuntimeError, match="unknown NPU locality"):
        plan_cpu_affinity(_cores([4, 4]), ((0, 1), ()), 20)


def test_single_visible_numa_keeps_workers_disjoint_when_other_nodes_are_hidden():
    cores = _cores([48], smt=1)
    affinities = tuple(
        tuple(range(node * 48, (node + 1) * 48)) for node in (3, 3, 2, 2, 0, 0, 1, 1)
    )
    plan = plan_cpu_affinity(cores, affinities, 20)
    assert plan.worker_nodes == (0,) * 8
    assert plan.cores_per_worker == 4
    assert len(set().union(*plan.worker_cpus)) == 32
    assert len(plan.reserved_cores) == 16


def test_locality_wins_over_larger_worker_masks():
    cores = _cores([2, 18], smt=1)
    plan = _check_plan(cores, ((0, 1), tuple(range(2, 20))), 20, 2)
    assert plan.worker_nodes == (0, 1)


def test_only_one_worker_moves_if_local_node_is_oversubscribed():
    plan = plan_cpu_affinity(_cores([2, 10], smt=1), ((0, 1),) * 3, 20)
    assert plan.worker_nodes.count(0) == 2
    assert plan.worker_nodes.count(1) == 1
    assert plan.cores_per_worker == 1


def test_overlapping_affinities_do_not_multiply_scarce_core_capacity():
    cores = _cores([48] * 4, smt=1)
    affinity = tuple(range(6))
    start = time.process_time()
    plan = plan_cpu_affinity(
        cores,
        (affinity,) * 16,
        20,
        distances=({0: 10, 1: 20, 2: 30, 3: 40},) * 16,
    )
    assert sum(set(cpus).issubset(affinity) for cpus in plan.worker_cpus) == 6
    assert plan.cores_per_worker == 1
    assert time.process_time() - start < 5


def test_partial_node_masks_with_forced_remote_spill():
    cores = _cores([10, 48, 48, 48], smt=1)
    local = tuple(range(6))
    start = time.process_time()
    plan = plan_cpu_affinity(
        cores, (local,) * 16, 20, distances=({0: 10, 1: 20, 2: 30, 3: 40},) * 16
    )
    # Six workers can stay local and four more can share their NUMA node.
    assert sum(set(mask).issubset(local) for mask in plan.worker_cpus) == 6
    assert sorted(plan.worker_nodes) == [0] * 10 + [1] * 6
    assert len(set().union(*plan.worker_cpus)) == 16
    assert time.process_time() - start < 5


def test_partial_node_masks_preserve_distinct_local_groups():
    cores = _cores([48] * 4, smt=1)
    masks = (tuple(range(6)),) * 14 + (tuple(range(6, 48)),) * 2
    start = time.process_time()
    plan = plan_cpu_affinity(cores, masks, 20)
    assert (
        sum(
            set(cpus).issubset(local)
            for cpus, local in zip(plan.worker_cpus, masks, strict=True)
        )
        == 8
    )
    assert len(set().union(*plan.worker_cpus)) == 16
    assert time.process_time() - start < 5


@pytest.mark.parametrize(
    "sizes,narrow,wide,local_workers",
    [
        ([48] * 8, (0, 1, 2, 48, 49, 50), tuple(range(3, 48)), 8),
        ([3] + [48] * 7, (0, 1, 2), tuple(range(3, 51)), 5),
    ],
)
def test_local_capacity_bound_for_skewed_worker_groups(
    sizes, narrow, wide, local_workers
):
    cores = _cores(sizes, smt=1)
    masks = (narrow,) * 14 + (wide,) * 2
    start = time.process_time()
    plan = plan_cpu_affinity(cores, masks, 20)
    elapsed = time.process_time() - start
    local = sum(
        set(cpus).issubset(mask)
        for cpus, mask in zip(plan.worker_cpus, masks, strict=True)
    )
    assert local == local_workers
    assert plan.cores_per_worker == 1
    assert len(set().union(*plan.worker_cpus)) == 16
    assert elapsed < 5


def test_local_partial_cores_win_over_remote_full_cores():
    cores = _cores([8]) + (CpuCore(1, (16,)), CpuCore(1, (17,)))
    plan = _check_plan(cores, ((16, 17),) * 2, 20, 1)
    assert plan.worker_nodes == (1, 1)


def test_remote_placement_uses_host_distance_in_online_node_order(tmp_path):
    root = tmp_path / "node"
    root.mkdir()
    (root / "online").write_text("0,2,4")
    for node, cpus, row in [
        (0, "0-7", "10 30 40"),
        (2, "8-11", "30 10 20"),
        (4, "12-15", "40 20 10"),
    ]:
        directory = root / f"node{node}"
        directory.mkdir()
        (directory / "cpulist").write_text(cpus)
        (directory / "distance").write_text(row)
    cores = tuple(CpuCore(0 if i < 8 else 2, (i,)) for i in range(12))
    affinity = ((12, 13, 14, 15),)
    distances = _npu_affinity._numa_distances(tmp_path, affinity)
    plan = plan_cpu_affinity(cores, affinity, 20, distances=distances)
    assert plan.worker_nodes == (2,)
    assert plan.worker_cpus == ((8, 9, 10, 11),)


def test_mixed_smt_supplements_full_cores_with_equal_partial_cores():
    plan = _check_plan((CpuCore(0, (0, 1)), CpuCore(0, (2,))), ((0, 1, 2),), 0, 2)
    assert plan.worker_cpus == ((0, 1, 2),)

    full = _cores([40, 40], smt=2)
    partial = tuple(CpuCore(i // 8, (1000 + i,)) for i in range(16))
    mixed_cores = full + partial
    plan_16 = _check_plan(mixed_cores, _uniform(mixed_cores, 16), 20, 4)
    assert [len(cpus) for cpus in plan_16.worker_cpus] == [8] * 16
    assert len(plan_16.reserved_cores) == 32
    plan_8 = _check_plan(mixed_cores, _uniform(mixed_cores, 8), 20, 9)
    assert [len(cpus) for cpus in plan_8.worker_cpus] == [17] * 8
    assert len(plan_8.reserved_cores) == 24
    assert sum(len(c.cpus) == 2 for c in plan_8.reserved_cores) == 16


def test_partial_cores_can_cover_the_global_reserve():
    cores = _cores([8]) + (CpuCore(0, (16,)), CpuCore(0, (17,)))
    plan = _check_plan(cores, _uniform(cores, 8), 20, 1)
    assert set(plan.reserved_cores) == set(cores[-2:])


def test_mixed_smt_can_use_only_partial_cores_when_full_cores_are_insufficient():
    cores = (CpuCore(0, (0, 1)), CpuCore(0, (2, 3))) + tuple(
        CpuCore(0, (10 + i,)) for i in range(16)
    )
    plan = _check_plan(cores, _uniform(cores, 4), 20, 3)
    assert all(len(mask) == 3 for mask in plan.worker_cpus)
    assert set(cores[:2]).issubset(plan.reserved_cores)


@pytest.mark.parametrize("uniform", [False, True])
def test_asymmetric_200_130_container_with_mixed_smt(uniform):
    cores = _cores([90, 50]) + tuple(
        CpuCore(0 if i < 20 else 1, (1000 + i,)) for i in range(50)
    )
    masks = tuple(
        tuple(
            cpu
            for core in cores
            if uniform or core.node == rank // 4
            for cpu in core.cpus
        )
        for rank in range(8)
    )
    plan = _check_plan(cores, masks, 20, 19 if uniform else 17)
    assert plan.worker_nodes.count(0) == (5 if uniform else 4)
    assert {len(mask) for mask in plan.worker_cpus} == {34 if uniform else 29}
    assert len(plan.reserved_cores) == (38 if uniform else 54)


def _sysfs(tmp_path):
    for node, mask in [(0, "16-19"), (1, "600-603")]:
        p = tmp_path / f"node/node{node}/cpulist"
        p.parent.mkdir(parents=True)
        p.write_text(mask)
    for cpu in (16, 17, 18, 19, 600, 601, 602, 603):
        p = tmp_path / f"cpu/cpu{cpu}/topology/thread_siblings_list"
        p.parent.mkdir(parents=True)
        p.write_text(f"{cpu // 2 * 2}-{cpu // 2 * 2 + 1}")
    (tmp_path / "cpu/online").write_text("0-599")
    return tmp_path


@pytest.fixture
def launcher_cpus(tmp_path, monkeypatch):
    root = _sysfs(tmp_path)
    current = {16, 17, 602, 603}

    def set_affinity(pid, cpus):
        current.clear()
        current.update(cpus)

    monkeypatch.delenv("CPU_AFFINITY_CONF", raising=False)
    monkeypatch.setattr(
        os, "sched_getaffinity", lambda pid: current.copy(), raising=False
    )
    monkeypatch.setattr(os, "sched_setaffinity", set_affinity, raising=False)
    monkeypatch.setattr(
        _npu_affinity,
        "read_cpu_topology",
        lambda cpus, sysfs_root: read_cpu_topology(cpus, root),
    )
    return current


@pytest.mark.parametrize("path", [None, "", "  "])
def test_spawn_mask_is_selected_by_visible_device_id(launcher_cpus, monkeypatch, path):
    def probe(args, **kwargs):
        # Model the device-local CPU lists in the requested order (4, 2).
        Path(args[-1]).write_text(json.dumps([[602, 603], [16, 17]]))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", probe)
    current = launcher_cpus
    allowed = current.copy()

    bind = _npu_affinity.prepare_worker_cpu_affinity(
        (4, 2), reserve_percent=0, topology_path=path
    )
    for device_id, expected in [(2, {16, 17}), (4, {602, 603}), (2, {16, 17})]:
        with bind(device_id):
            assert current == expected
        assert current == allowed


@pytest.mark.parametrize(
    "value,expected_cores", [(None, 9), ("invalid", 9), ("20", 8), ("0", 10)]
)
def test_reserve_from_env_controls_worker_mask(
    launcher_cpus, monkeypatch, value, expected_cores
):
    cores = _cores([10], smt=2)
    allowed = {cpu for core in cores for cpu in core.cpus}
    launcher_cpus.clear()
    launcher_cpus.update(allowed)
    monkeypatch.setattr(_npu_affinity, "read_cpu_topology", lambda *_: cores)

    def probe(args, **kwargs):
        Path(args[-1]).write_text(json.dumps([sorted(allowed)]))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", probe)
    monkeypatch.setenv("TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY", "true")
    monkeypatch.delenv("TOKENSPEED_NPU_NUMA_AWARE_WORKER_AFFINITY", raising=False)
    monkeypatch.delenv("TOKENSPEED_NPU_CPU_TOPOLOGY_PATH", raising=False)
    name = "TOKENSPEED_NPU_CPU_RESERVE_PERCENT"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    warning = (
        pytest.warns(UserWarning, match='using default "10"')
        if value == "invalid"
        else nullcontext()
    )
    with warning:
        bind = _npu_affinity.prepare_worker_affinity_from_env((0,))
    with bind(0):
        assert len(launcher_cpus) == expected_cores * 2
    assert launcher_cpus == allowed


def test_exact_masks_bypass_probe_and_preserve_mixed_smt(launcher_cpus, tmp_path):
    launcher_cpus.update({18, 600, 900})
    root = tmp_path
    (root / "node/node1/cpulist").write_text("600-603,900")
    siblings = root / "cpu/cpu900/topology/thread_siblings_list"
    siblings.parent.mkdir(parents=True)
    siblings.write_text("900,901")
    path = tmp_path / "map.json"
    path.write_text('{"2": "16-18", "4": "600,602-603"}')
    original = launcher_cpus.copy()
    bind = _npu_affinity.prepare_worker_cpu_affinity(
        (4, 2), 20, topology_path=str(path)
    )
    for device, expected in [(2, {16, 17, 18}), (4, {600, 602, 603})]:
        with bind(device):
            assert launcher_cpus == expected
        assert launcher_cpus == original


@pytest.mark.parametrize(
    "config,reason",
    [
        ('{"2":"16-17"}', "visible worker NPU IDs"),
        ('{"2":"16-17","4":"602-603","4":"18-19"}', "Duplicate NPU"),
        ('{"2":"16-17","4":""}', "nonempty"),
        ('{"2":"16-17","4":"603-602"}', "Reversed"),
        ('{"2":"16-17","4":"602-9999999999"}', "outside the allowed cpuset"),
        ('{"2":"16","4":"17"}', "all allowed SMT siblings"),
        ('{"2":"16-17","4":"16-17"}', "shares a physical core"),
        ('{"2":"16-17,602-603","4":"18-19"}', "multiple NUMA"),
        ('{"2":"16-19","4":"602-603"}', "equal physical and logical"),
        ('{"2":"16-17","4":"602-603"}', "reserve"),
        ('{"2":', "Invalid NPU CPU map"),
    ],
)
def test_invalid_map_fails_before_spawn(launcher_cpus, tmp_path, config, reason):
    launcher_cpus.update({18, 19})
    path = tmp_path / "map.json"
    path.write_text(config)
    with pytest.raises(ValueError, match=reason):
        _npu_affinity.prepare_worker_cpu_affinity((2, 4), 40, topology_path=str(path))
    assert launcher_cpus == {16, 17, 18, 19, 602, 603}


def test_missing_map_is_a_configuration_error(launcher_cpus, tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.json"):
        _npu_affinity.prepare_worker_cpu_affinity(
            (4, 2), 20, topology_path=str(tmp_path / "missing.json")
        )


@pytest.mark.parametrize(
    "affinities,reserve,reason",
    [
        ([[], [16, 17]], 0, "does not report CPU locality"),
        ([[602, 603], [16, 17]], 20, "Cannot give"),
    ],
)
def test_unavailable_affinity_skips_whole_launch(
    launcher_cpus, monkeypatch, caplog, affinities, reserve, reason
):
    def probe(args, **kwargs):
        Path(args[-1]).write_text(json.dumps(affinities))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", probe)
    bind = _npu_affinity.prepare_worker_cpu_affinity(
        (4, 2), reserve, topology_path=None
    )
    for device in (4, 2):
        with bind(device):
            assert launcher_cpus == {16, 17, 602, 603}
    assert reason in caplog.text


def test_remote_worker_warns_and_still_binds(launcher_cpus, monkeypatch, caplog):
    def probe(args, **kwargs):
        Path(args[-1]).write_text(json.dumps([[900, 901], [16, 17]]))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", probe)
    bind = _npu_affinity.prepare_worker_cpu_affinity((4, 2), 0, topology_path=None)
    with bind(4):
        assert launcher_cpus == {602, 603}
    with bind(2):
        assert launcher_cpus == {16, 17}
    assert "NPU 4 cannot receive a fully local CPU set" in caplog.text
    assert "NPU 2 cannot" not in caplog.text


def test_missing_host_topology_skips_binding(launcher_cpus, tmp_path, caplog):
    (tmp_path / "node/node1/cpulist").unlink()
    bind = _npu_affinity.prepare_worker_cpu_affinity((4, 2), 0, topology_path=None)
    with bind(4):
        assert launcher_cpus == {16, 17, 602, 603}
    assert "Missing NUMA placement" in caplog.text


def test_explicit_map_skipped_with_diagnostic_if_smt_is_missing(
    launcher_cpus, tmp_path, caplog
):
    path = tmp_path / "workers.json"
    path.write_text('{"2":"16-17","4":"602-603"}')
    (tmp_path / "cpu/cpu16/topology/thread_siblings_list").unlink()
    bind = _npu_affinity.prepare_worker_cpu_affinity((2, 4), 0, topology_path=str(path))
    for device in (2, 4):
        with bind(device):
            assert launcher_cpus == {16, 17, 602, 603}
    assert str(path) in caplog.text
    assert "thread_siblings_list" in caplog.text


def test_pta_conflict_names_the_shared_opt_out(monkeypatch):
    monkeypatch.setenv("CPU_AFFINITY_CONF", "2")
    with pytest.raises(
        RuntimeError, match="TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY=false"
    ):
        _npu_affinity.prepare_worker_cpu_affinity((0,), 20, topology_path=None)


def test_failed_probe_aborts_launch(launcher_cpus, monkeypatch):
    def probe(args, **kwargs):
        return subprocess.CompletedProcess(args, 1, stderr="driver error")

    monkeypatch.setattr(subprocess, "run", probe)
    with pytest.raises(RuntimeError, match="driver error"):
        _npu_affinity.prepare_worker_cpu_affinity((4, 2), 0, topology_path=None)


def test_malformed_probe_is_not_unknown_locality(launcher_cpus, monkeypatch):
    def probe(args, **kwargs):
        Path(args[-1]).write_text(json.dumps(["", [16, 17]]))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", probe)
    with pytest.raises(RuntimeError, match="invalid CPU lists"):
        _npu_affinity.prepare_worker_cpu_affinity((4, 2), 0, topology_path=None)


def test_noncontiguous_allowed_ids_override_virtualized_online_count(tmp_path):
    root = _sysfs(tmp_path)
    assert read_cpu_topology((16, 17, 602, 603), root) == (
        CpuCore(0, (16, 17)),
        CpuCore(1, (602, 603)),
    )
    assert read_cpu_topology((16, 602), root) == (CpuCore(0, (16,)), CpuCore(1, (602,)))


def test_missing_and_inconsistent_topology_is_diagnosed(tmp_path):
    root = _sysfs(tmp_path)
    with pytest.raises(RuntimeError, match="Missing NUMA placement"):
        read_cpu_topology((16, 100), root)
    path = root / "cpu/cpu16/topology/thread_siblings_list"
    path.write_text("16")
    with pytest.raises(RuntimeError, match="Asymmetric SMT"):
        read_cpu_topology((16, 17), root)
    path.unlink()
    with pytest.raises(RuntimeError, match="Expose the host"):
        read_cpu_topology((16, 17), root)


def test_standalone_npu_affinity(tmp_path):
    # Reproduce an install containing only the vendor package, even on serving CI.
    (tmp_path / "tokenspeed_kernel_npu").symlink_to(
        Path(_npu_affinity.__file__).resolve().parent, target_is_directory=True
    )
    script = """
import os
from tokenspeed_kernel_npu.cpu_affinity import affinity_for_spawn, prepare_worker_affinity_from_env
assert prepare_worker_affinity_from_env((0,)) is None
if hasattr(os, "sched_getaffinity"):
    original = os.sched_getaffinity(0)
    selected = {min(original)}
    with affinity_for_spawn(tuple(selected)):
        assert os.sched_getaffinity(0) == selected
    assert os.sched_getaffinity(0) == original
"""
    subprocess.run(
        [sys.executable, "-S", "-c", script],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY": "false",
        },
        check=True,
    )


@pytest.mark.skipif(sys.platform != "linux", reason="Requires Linux scheduler affinity")
def test_spawn_and_new_threads_inherit_mask_and_parent_restores():
    previous = os.sched_getaffinity(0)
    selected = tuple(sorted(previous)[:2])
    code = "import os,json,threading; t=threading.Thread(target=lambda: print(json.dumps(sorted(os.sched_getaffinity(0))))); t.start(); t.join()"
    with affinity_for_spawn(selected):
        child = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert json.loads(child) == list(selected)
    assert os.sched_getaffinity(0) == previous
    with pytest.raises(FileNotFoundError):
        with affinity_for_spawn(selected):
            subprocess.run(["/nonexistent-affinity-test-program"], check=True)
    assert os.sched_getaffinity(0) == previous


def test_discovery_owns_an_acl_session_without_pta(monkeypatch):
    driver = _Driver([7], {(17, 1): b"4-5"})
    monkeypatch.setattr(_npu_affinity.ctypes, "CDLL", lambda _: driver)
    assert _npu_affinity._discover_npu_affinity((0,)) == ((4, 5),)
