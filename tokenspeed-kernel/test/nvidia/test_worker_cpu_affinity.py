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

"""Worker CPU masks across Linux exec and CUDA visible-device remapping."""

import ctypes
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
from tokenspeed_kernel import _nvidia_worker_affinity as affinity


@pytest.mark.skipif(sys.platform != "linux", reason="Requires Linux scheduler affinity")
def test_worker_exec_inherits_each_mask_and_launcher_restores(monkeypatch):
    original = os.sched_getaffinity(0)
    if (
        len(original) < 2
        or original != set(range(os.cpu_count() or 0))
        or original != affinity._online_cpus()
    ):
        pytest.skip("Requires an unrestricted host with at least two online CPUs")
    monkeypatch.setenv("TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY", "true")
    first, second = sorted(original)[:2]
    monkeypatch.setattr(
        affinity,
        "_read_placements",
        lambda ids, *, stop_requested: {
            2: affinity.WorkerPlacement((first,), 0),
            4: affinity.WorkerPlacement((second,), 1),
        },
    )
    bind = affinity.prepare_nvidia_worker_affinity((2, 4))
    code = """
import json, os, threading
cpus = [sorted(os.sched_getaffinity(0))]
thread = threading.Thread(target=lambda: cpus.append(sorted(os.sched_getaffinity(0))))
thread.start()
thread.join()
print(json.dumps(cpus))
"""
    for device, cpu, node in ((4, second, 1), (2, first, 0)):
        with bind(device) as numa_node:
            observed = subprocess.check_output([sys.executable, "-c", code], text=True)
        assert json.loads(observed) == [[cpu], [cpu]]
        assert numa_node == node
        assert os.sched_getaffinity(0) == original
    with pytest.raises(FileNotFoundError):
        with bind(2):
            subprocess.run(["/nonexistent-affinity-test-worker"], check=True)
    assert os.sched_getaffinity(0) == original

    # On musl cpu_count() itself can shrink to the pinned CPUs.
    try:
        os.sched_setaffinity(0, {first})
        assert affinity.prepare_nvidia_worker_affinity((2, 4)) is None
        with bind(4):
            assert os.sched_getaffinity(0) == {first}
    finally:
        os.sched_setaffinity(0, original)


def test_nvml_masks_follow_cuda_pci_identity(monkeypatch):
    from tokenspeed_kernel import platform

    # CUDA ordinals are in a different order than physical PCI addresses.
    # Exercise an out-of-range ID and CPUs beyond the first NVML word.
    buses = (0x83, 0x12, 0x34)
    monkeypatch.setattr(platform.torch.cuda, "device_count", lambda: len(buses))
    monkeypatch.setattr(
        platform.torch.cuda,
        "get_device_properties",
        lambda i: SimpleNamespace(
            pci_domain_id=0, pci_bus_id=buses[i], pci_device_id=0
        ),
    )
    bits = ctypes.sizeof(ctypes.c_ulong) * 8
    monkeypatch.setattr(os, "cpu_count", lambda: 2 * bits)
    by_pci = {"00000000:83:00.0": (0, 4), "00000000:12:00.0": (2, 0)}

    def get_mask(pci_bus_id, size):
        if pci_bus_id == "00000000:34:00.0":
            raise RuntimeError("Device unavailable")
        return by_pci[pci_bus_id][:size]

    monkeypatch.setitem(
        sys.modules,
        "pynvml",
        SimpleNamespace(
            nvmlInit=lambda: None,
            nvmlShutdown=lambda: None,
            nvmlDeviceGetHandleByPciBusId=lambda pci: pci,
            nvmlDeviceGetCpuAffinity=get_mask,
        ),
    )
    assert platform._detect_cuda_numa_cpu_affinity((1, 2, 0, 3)) == (
        (1,),
        (),
        (bits + 2,),
        (),
    )


def test_empty_visibility_does_not_initialize_launcher_cuda():
    code = """
import torch
from tokenspeed_kernel._nvidia_worker_affinity import _read_placements
assert not torch.cuda.is_initialized()
assert _read_placements((0,)) == {}
assert not torch.cuda.is_initialized()
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        timeout=90,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )


def test_the_probe_reports_each_device_node_in_the_worker_device_order(tmp_path):
    """The probe enumerates devices under the worker's visibility, so a
    reordered CUDA_VISIBLE_DEVICES reorders the nodes with the CPU masks."""
    import torch

    # Two of this process's own GPUs, so a shared host's other GPUs stay untouched.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        ids = [
            f"GPU-{torch.cuda.get_device_properties(i).uuid}"
            for i in range(torch.cuda.device_count())
        ]
    else:
        ids = [i.strip() for i in visible.split(",") if i.strip()]
    if len(ids) < 2:
        pytest.skip("Requires two visible GPUs")
    first, second = ids[:2]

    def probe(visible):
        out = tmp_path / f"{visible}.json"
        subprocess.run(
            [sys.executable, "-m", affinity.__name__, str(out), "0", "1"],
            check=True,
            timeout=90,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": visible},
        )
        return json.loads(out.read_text())

    forward, reverse = probe(f"{first},{second}"), probe(f"{second},{first}")
    assert reverse["nodes"] == forward["nodes"][::-1]
    assert reverse["cpus"] == forward["cpus"][::-1]


@pytest.mark.parametrize(
    "driver", ["supported", "no_enum", "not_supported", "invalid_value", "other_error"]
)
def test_a_driver_without_the_host_node_attribute_reports_no_node(driver):
    """Bindings or drivers before r535 lack CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID:
    the GPU reports no node and the placement keeps its CPUs. Any other
    driver error still raises."""
    import enum

    from tokenspeed_kernel.host_memory import _CudaDriver

    class CUresult(enum.Enum):
        CUDA_SUCCESS = 0
        CUDA_ERROR_INVALID_VALUE = 1
        CUDA_ERROR_NOT_SUPPORTED = 801
        CUDA_ERROR_UNKNOWN = 999

    result = {
        "supported": CUresult.CUDA_SUCCESS,
        "not_supported": CUresult.CUDA_ERROR_NOT_SUPPORTED,
        "invalid_value": CUresult.CUDA_ERROR_INVALID_VALUE,
        "other_error": CUresult.CUDA_ERROR_UNKNOWN,
    }.get(driver)
    attributes = (
        SimpleNamespace()
        if driver == "no_enum"
        else SimpleNamespace(CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID=7)
    )
    cuda = _CudaDriver.__new__(_CudaDriver)
    cuda._cu = SimpleNamespace(
        CUresult=CUresult,
        CUdevice_attribute=attributes,
        cuDeviceGetAttribute=lambda attribute, device: (result, 1),
    )
    if driver == "other_error":
        with pytest.raises(RuntimeError, match="CUDA_ERROR_UNKNOWN"):
            cuda.host_numa_node(0)
        return
    assert cuda.host_numa_node(0) == (1 if driver == "supported" else None)
