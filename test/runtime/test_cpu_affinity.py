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

"""Worker affinity with simulated accelerator topology and host CPU masks."""

import ctypes
from dataclasses import dataclass, replace
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch
from tokenspeed_kernel import _npu_affinity
from tokenspeed_kernel import platform as kernel_platform
from tokenspeed_kernel.platform import ArchVersion, PlatformInfo

from tokenspeed.runtime.utils import common

register_cuda_ci(est_time=5, suite="runtime-1gpu")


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
            if value is None:
                return -1
            ctypes.memmove(output, value, len(value) + 1)
            length[0] = len(value)
            return 0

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
    assert _npu_affinity.detect_npu_cpu_affinity(2) == (expected, (0, 1, 2, 3))


@pytest.mark.parametrize("bad_list", [None, b"", b"NA", b"3-1", b"1,,2", b"-1"])
def test_unavailable_topology_preserves_other_device_ordinals(monkeypatch, bad_list):
    driver = _Driver([7, 2], {(17, 1): bad_list, (12, 0): b"4-5"})
    monkeypatch.setattr(_npu_affinity.ctypes, "CDLL", lambda _: driver)
    assert _npu_affinity.detect_npu_cpu_affinity(2) == ((), (4, 5))


def test_failed_mapping_is_not_treated_as_physical_device_zero(monkeypatch):
    driver = _Driver([7, 2], {(17, 1): b"0-3", (12, 0): b"4-5"}, failed_id=0)
    monkeypatch.setattr(_npu_affinity.ctypes, "CDLL", lambda _: driver)
    assert _npu_affinity.detect_npu_cpu_affinity(2) == ((), (4, 5))


@pytest.mark.parametrize(
    "failure", [OSError("driver unavailable"), AttributeError("old HDK")]
)
def test_optional_driver_unavailable(monkeypatch, failure):
    def unavailable(_):
        raise failure

    monkeypatch.setattr(_npu_affinity.ctypes, "CDLL", unavailable)
    assert _npu_affinity.detect_npu_cpu_affinity(2) == ()


class _Process:
    """Affinity is unavailable on macOS; keep state as a Linux task would."""

    pid = 123

    def __init__(self, cpus):
        self.cpus = list(cpus)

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
    platform = PlatformInfo(
        vendor="ascend",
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


@pytest.mark.parametrize("vendor", ["ascend", "nvidia", "amd"])
def test_worker_binding_is_vendor_scoped(monkeypatch, worker, vendor):
    process, platform = worker
    monkeypatch.setattr(
        common, "current_platform", lambda: replace(platform, vendor=vendor)
    )
    common.maybe_set_numa_aware_cpu_affinity(1)
    assert process.cpus == ([2, 3, 6, 7] if vendor != "amd" else list(range(8)))


@pytest.mark.parametrize("vendor", ["ascend", "nvidia"])
@pytest.mark.parametrize("restricted", [False, True])
def test_disabled_or_externally_constrained_affinity_is_preserved(
    monkeypatch, worker, vendor, restricted
):
    process, platform = worker
    if restricted:
        process.cpus = [1, 3, 5, 7]
    else:
        monkeypatch.setenv("TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY", "false")
    original = process.cpus[:]
    monkeypatch.setattr(
        common, "current_platform", lambda: replace(platform, vendor=vendor)
    )
    common.maybe_set_numa_aware_cpu_affinity(0)
    assert process.cpus == original


@pytest.mark.parametrize("vendor", ["ascend", "nvidia"])
def test_pta_affinity_configuration_only_affects_npu(monkeypatch, worker, vendor):
    process, platform = worker
    monkeypatch.setenv("CPU_AFFINITY_CONF", "2")
    monkeypatch.setattr(
        common, "current_platform", lambda: replace(platform, vendor=vendor)
    )
    common.maybe_set_numa_aware_cpu_affinity(0)
    assert process.cpus == (list(range(8)) if vendor == "ascend" else [0, 1, 4, 5])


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


@pytest.mark.parametrize("vendor", ["ascend", "nvidia"])
def test_permission_error_is_optional_only_for_npu(monkeypatch, worker, vendor, caplog):
    process, platform = worker

    def affinity(cpus=None):
        if cpus is not None:
            raise PermissionError("affinity denied")
        return list(range(8))

    monkeypatch.setattr(process, "cpu_affinity", affinity)
    monkeypatch.setattr(
        common, "current_platform", lambda: replace(platform, vendor=vendor)
    )
    if vendor == "nvidia":
        with pytest.raises(PermissionError):
            common.maybe_set_numa_aware_cpu_affinity(0)
    else:
        common.maybe_set_numa_aware_cpu_affinity(0)
        assert "affinity denied" in caplog.text
    assert process.cpus == list(range(8))


@dataclass
class _NpuProperties:
    name: str = "Ascend910B"
    total_memory: int = 64 << 30
    cube_core_num: int = 24


class _Npu:
    def current_device(self):
        return 0

    def get_device_properties(self, device):
        return _NpuProperties()

    def device_count(self):
        return 2


def test_platform_exposes_affinity_in_torch_visible_order(monkeypatch):
    driver = _Driver([7, 2], {(17, 1): b"144-191", (12, 0): b"0-47"})
    monkeypatch.setattr(_npu_affinity.ctypes, "CDLL", lambda _: driver)
    monkeypatch.setattr(torch, "npu", _Npu(), raising=False)
    platform = kernel_platform._detect_npu_platform()
    assert platform.is_npu
    assert platform.device_count == 2
    assert platform.numa_cpu_affinity == (tuple(range(144, 192)), tuple(range(48)))
