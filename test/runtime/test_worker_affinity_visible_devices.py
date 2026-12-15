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

"""Check the CPU masks of serving TP ranks after reversing their CUDA UUIDs."""

import ctypes
import os
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import psutil
import pytest
import torch

register_cuda_ci(
    est_time=90,
    suite="runtime-2gpu",
    disabled_on_runners=["amd-*"],
    disabled_on_runners_reason="NVIDIA NVML affinity",
    exclusive_gpu="starts a two-rank serving engine",
)


def _cpu_list(pid: int) -> str:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("Cpus_allowed_list:"):
            return line.split()[1]
    raise AssertionError(f"Missing CPU list for PID {pid}")


def test_serving_workers_inherit_cpu_affinity_after_uuid_reorder():
    if not torch.version.cuda:
        pytest.skip("Requires NVIDIA CUDA")
    assert torch.cuda.device_count() >= 2, "This test requires the two-GPU allocation"
    import pynvml

    from tokenspeed.runtime.entrypoints.wire_driver import WireDriver, generate_request

    # Restrict the engine to devices already allocated to this test.
    uuids = [
        "GPU-" + str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-")
        for i in (1, 0)
    ]
    assert uuids[0] != uuids[1]
    original = os.sched_getaffinity(0)
    online = Path("/sys/devices/system/cpu/online").read_text().strip()
    unrestricted = _cpu_list(os.getpid()) == online and original == set(
        range(os.cpu_count())
    )

    pynvml.nvmlInit()
    try:
        expected = []
        bits = ctypes.sizeof(ctypes.c_ulong) * 8
        ncpus = os.cpu_count()
        for uuid in uuids:
            handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
            words = pynvml.nvmlDeviceGetCpuAffinity(handle, (ncpus + bits - 1) // bits)
            local = {
                cpu for cpu in range(ncpus) if words[cpu // bits] & (1 << (cpu % bits))
            }
            assert local, f"NVML returned no local CPUs for {uuid}"
            expected.append(local if unrestricted else original)
    finally:
        pynvml.nvmlShutdown()

    visibility = ",".join(uuids)
    with WireDriver(
        [
            "--model",
            "Qwen/Qwen3-0.6B",
            "--tensor-parallel-size",
            "2",
            "--load-format",
            "dummy",
            "--enforce-eager",
            "--disable-autotune",
            "--max-model-len",
            "256",
            "--max-num-seqs",
            "2",
            "--gpu-memory-utilization",
            "0.15",
        ],
        num_engines=1,
        routing="round_robin",
        startup_timeout_s=360,
        env={
            # The ranks set their process titles. Preserve /proc/PID/environ for the assertion below.
            "SPT_NOENV": "1",
            "CUDA_VISIBLE_DEVICES": visibility,
            "TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY": "true",
        },
    ) as engine:
        [reply] = engine.generate(
            [generate_request([1, 2, 3], {"max_new_tokens": 1, "temperature": 0})]
        )
        assert len(reply.output_ids) == 1
        launcher = psutil.Process(engine.process.pid)
        assert os.sched_getaffinity(launcher.pid) == original
        workers = {
            child.cmdline()[0]: child
            for child in launcher.children()
            if child.cmdline()
        }
        for rank, uuid in enumerate(uuids):
            worker = workers[f"tokenspeed::scheduler_tp{rank}"]
            actual = os.sched_getaffinity(worker.pid)
            policy = "NUMA-local" if unrestricted else "inherited cpuset"
            print(
                f"Worker affinity rank={rank} visible_device={rank} uuid={uuid} "
                f"policy={policy} cpus={_cpu_list(worker.pid)}",
                flush=True,
            )
            assert worker.environ()["CUDA_VISIBLE_DEVICES"] == visibility
            assert actual == expected[rank], (
                rank,
                uuid,
                sorted(expected[rank]),
                sorted(actual),
            )
