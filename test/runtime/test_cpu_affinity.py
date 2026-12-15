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
import signal
import time
from contextlib import contextmanager, nullcontext
from test.ci_system.ci_register import register_cuda_ci

import pytest
from tokenspeed_kernel import _nvidia_worker_affinity as nvidia_affinity
from tokenspeed_kernel import platform as kernel_platform

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.utils.launcher import prepare_worker_start_context

register_cuda_ci(est_time=5, suite="runtime-1gpu")


@pytest.fixture
def nvidia_cpus(monkeypatch):
    """Model an unrestricted Linux launcher on a CUDA build."""
    allowed = set(range(8))
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(nvidia_affinity, "_online_cpus", lambda: set(range(8)))
    monkeypatch.setattr(
        os, "sched_getaffinity", lambda _: allowed.copy(), raising=False
    )

    def apply(_, cpus):
        allowed.clear()
        allowed.update(cpus)

    monkeypatch.setattr(os, "sched_setaffinity", apply, raising=False)
    monkeypatch.setattr(kernel_platform.torch.version, "cuda", "13.0")
    monkeypatch.setattr(kernel_platform.torch.version, "hip", None)
    monkeypatch.setenv("TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY", "true")
    return allowed


@pytest.fixture
def nvidia_launcher(monkeypatch, nvidia_cpus):
    masks = {0: (0, 1, 4, 5), 1: (2, 3, 6, 7)}
    monkeypatch.setattr(
        nvidia_affinity,
        "_read_masks",
        lambda ids, *, stop_requested: {i: masks[i] for i in ids if i in masks},
    )
    return nvidia_cpus


def test_shutdown_interrupts_and_reaps_cuda_affinity_probe(
    tmp_path, monkeypatch, nvidia_cpus
):
    # Replace the driver probe in the fresh interpreter with a real stalled child.
    package = tmp_path / "tokenspeed_kernel"
    package.mkdir()
    (package / "__init__.py").touch()
    pid_path = tmp_path / "probe.pid"
    (package / "_nvidia_worker_affinity.py").write_text(
        "import os, signal, time\n"
        "from pathlib import Path\n"
        f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        "os.kill(os.getppid(), signal.SIGTERM)\n"
        "time.sleep(10)\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    stopped_at = []

    def request_stop(*_):
        stopped_at.append(time.monotonic())

    previous = signal.signal(signal.SIGTERM, request_stop)
    try:
        with pytest.raises(InterruptedError):
            prepare_worker_start_context(
                "cuda",
                Mapping(world_size=1),
                1,
                nullcontext,
                stop_requested=lambda: bool(stopped_at),
            )
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert time.monotonic() - stopped_at[0] < 5
    with pytest.raises(ChildProcessError):
        os.waitpid(int(pid_path.read_text()), os.WNOHANG)


def test_gpu_spawn_uses_node_local_visible_id(monkeypatch, nvidia_launcher):
    monkeypatch.setenv("CPU_AFFINITY_CONF", "2")
    monkeypatch.setenv("TOKENSPEED_NPU_NUMA_AWARE_WORKER_AFFINITY", "false")
    mapping = Mapping(rank=3, world_size=4, nprocs_per_node=2)
    start = prepare_worker_start_context("cuda", mapping, 2, nullcontext)
    with pytest.raises(FileNotFoundError):
        with start(mapping):
            assert nvidia_launcher == {2, 3, 6, 7}
            raise FileNotFoundError
    assert nvidia_launcher == set(range(8))
    next_rank = Mapping(rank=2, world_size=4, nprocs_per_node=2)
    with start(next_rank):
        assert nvidia_launcher == {0, 1, 4, 5}
    assert nvidia_launcher == set(range(8))


@pytest.mark.parametrize(
    "mode", ["off", "restricted", "late_taskset", "rocm", "unknown"]
)
def test_gpu_preserves_inherited_mask(monkeypatch, nvidia_launcher, mode):
    if mode == "off":
        monkeypatch.setenv("TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY", "false")
    if mode == "restricted":
        nvidia_launcher.difference_update({0, 1})
    if mode == "rocm":
        monkeypatch.setattr(kernel_platform.torch.version, "hip", "7")
    mapping = Mapping(rank=0, world_size=1, base_gpu_id=2 if mode == "unknown" else 0)
    start = prepare_worker_start_context("cuda", mapping, 1, nullcontext)
    if mode == "late_taskset":
        nvidia_launcher.difference_update({0})
    expected = nvidia_launcher.copy()
    with start(mapping):
        assert nvidia_launcher == expected
    assert nvidia_launcher == expected


def test_nvidia_permission_errors_propagate(monkeypatch, nvidia_launcher):
    def deny(_, cpus):
        if set(cpus) != nvidia_launcher:
            raise PermissionError("cannot bind")

    monkeypatch.setattr(os, "sched_setaffinity", deny)
    mapping = Mapping(rank=0, world_size=1)
    start = prepare_worker_start_context("cuda", mapping, 1, nullcontext)
    with pytest.raises(PermissionError, match="cannot bind"):
        with start(mapping):
            pass
    assert nvidia_launcher == set(range(8))


@pytest.mark.parametrize(
    "device,flag,legacy,expected",
    [
        ("npu", None, None, [4, 2]),
        ("npu", "true", None, [4, 2]),
        ("npu", "false", None, [None, None]),
        ("npu", None, "false", [None, None]),
        ("npu", "false", "true", [None, None]),
        ("npu", "true", "false", [4, 2]),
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

    npu = pytest.importorskip("tokenspeed_kernel_npu.cpu_affinity")
    monkeypatch.setattr(npu, "prepare_worker_cpu_affinity", prepare)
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
        # Only an enabled NPU policy needs a resolved rank to look up its device.
        rank_mapping = Mapping(
            rank=rank if expected_id is not None else None,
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


@pytest.mark.parametrize("shared", [None, "", "  "])
def test_legacy_opt_out_preserves_pta_binding(monkeypatch, shared):
    pytest.importorskip("tokenspeed_kernel_npu.cpu_affinity")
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
