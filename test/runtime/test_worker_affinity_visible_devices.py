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
    est_time=180,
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


def register_worker_device_probe():
    """Record the active CUDA device in each serving process after model init."""
    from tokenspeed.runtime.plugins.registry import register_post_model_init_hook

    def record(_context):
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        path = Path(os.environ["WORKER_DEVICE_PROBE_DIR"]) / f"{os.getpid()}.uuid"
        path.write_text("GPU-" + str(props.uuid).removeprefix("GPU-"))

    register_post_model_init_hook("worker_device_probe", record)


@pytest.fixture(params=["inherited", "taskset"])
def launcher_cpus(request):
    if not torch.version.cuda:
        pytest.skip("Requires NVIDIA CUDA")
    original = os.sched_getaffinity(0)
    if request.param == "inherited":
        yield original
        return
    restricted = set(sorted(original)[: min(8, max(1, len(original) // 2))])
    try:
        os.sched_setaffinity(0, restricted)
        yield restricted
    finally:
        os.sched_setaffinity(0, original)


def test_serving_workers_inherit_cpu_affinity_after_uuid_reorder(
    tmp_path, launcher_cpus
):
    assert torch.cuda.device_count() >= 2, "This test requires the two-GPU allocation"
    from tokenspeed.runtime.entrypoints.wire_driver import WireDriver, generate_request

    # Restrict the engine to devices already allocated to this test.
    uuids = [
        "GPU-" + str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-")
        for i in (1, 0)
    ]
    assert uuids[0] != uuids[1]
    online = Path("/sys/devices/system/cpu/online").read_text().strip()
    unrestricted = _cpu_list(os.getpid()) == online and launcher_cpus == set(
        range(os.cpu_count())
    )

    if unrestricted:
        import pynvml

        pynvml.nvmlInit()
        try:
            expected = []
            bits = ctypes.sizeof(ctypes.c_ulong) * 8
            ncpus = os.cpu_count()
            for uuid in uuids:
                handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
                words = pynvml.nvmlDeviceGetCpuAffinity(
                    handle, (ncpus + bits - 1) // bits
                )
                local = {
                    cpu
                    for cpu in range(ncpus)
                    if words[cpu // bits] & (1 << (cpu % bits))
                }
                assert local, f"NVML returned no local CPUs for {uuid}"
                expected.append(local)
        finally:
            pynvml.nvmlShutdown()
    else:
        expected = [launcher_cpus] * len(uuids)

    # Query inside the worker so container PID namespaces and secondary CUDA
    # contexts on peer GPUs cannot obscure which device the rank actually uses.
    metadata = tmp_path / "worker_device_probe-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: worker-device-probe\nVersion: 1.0\n"
    )
    (metadata / "entry_points.txt").write_text(
        "[tokenspeed.plugins]\nworker-device-probe = "
        "test.runtime.test_worker_affinity_visible_devices:register_worker_device_probe\n"
    )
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
            "PYTHONPATH": os.pathsep.join(
                (
                    str(tmp_path),
                    str(Path(__file__).resolve().parents[2]),
                    os.environ.get("PYTHONPATH", ""),
                )
            ),
            "WORKER_DEVICE_PROBE_DIR": str(tmp_path),
            "CUDA_VISIBLE_DEVICES": visibility,
            "TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY": "true",
        },
    ) as engine:
        [reply] = engine.generate(
            [generate_request([1, 2, 3], {"max_new_tokens": 1, "temperature": 0})]
        )
        assert len(reply.output_ids) == 1
        launcher = psutil.Process(engine.process.pid)
        assert os.sched_getaffinity(launcher.pid) == launcher_cpus
        workers = {
            child.cmdline()[0]: child
            for child in launcher.children()
            if child.cmdline()
        }
        for rank, uuid in enumerate(uuids):
            worker = workers[f"tokenspeed::scheduler_tp{rank}"]
            actual_uuid = (tmp_path / f"{worker.pid}.uuid").read_text()
            actual = os.sched_getaffinity(worker.pid)
            policy = "NUMA-local" if unrestricted else "inherited cpuset"
            print(
                f"Worker affinity rank={rank} pid={worker.pid} uuid={actual_uuid} "
                f"policy={policy} cpus={_cpu_list(worker.pid)}",
                flush=True,
            )
            assert actual_uuid == uuid, (rank, worker.pid, uuid, actual_uuid)
            assert actual == expected[rank], (
                rank,
                uuid,
                sorted(expected[rank]),
                sorted(actual),
            )
