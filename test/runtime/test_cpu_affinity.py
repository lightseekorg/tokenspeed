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
from types import SimpleNamespace

import pytest
from tokenspeed_kernel import _amd_worker_affinity as amd_affinity
from tokenspeed_kernel import _nvidia_worker_affinity as nvidia_affinity
from tokenspeed_kernel import platform as kernel_platform
from tokenspeed_kernel import worker_affinity

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.utils import common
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
    # Device d sits on host node d.
    placements = {
        0: nvidia_affinity.WorkerPlacement((0, 1, 4, 5), 0),
        1: nvidia_affinity.WorkerPlacement((2, 3, 6, 7), 1),
    }
    monkeypatch.setattr(
        nvidia_affinity,
        "_read_placements",
        lambda ids, *, stop_requested: {
            i: placements[i] for i in ids if i in placements
        },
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


@pytest.mark.parametrize("mode", ["off", "restricted", "late_taskset", "unknown"])
def test_gpu_preserves_inherited_mask(monkeypatch, nvidia_launcher, mode):
    if mode == "off":
        monkeypatch.setenv("TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY", "false")
    if mode == "restricted":
        nvidia_launcher.difference_update({0, 1})
    mapping = Mapping(rank=0, world_size=1, base_gpu_id=2 if mode == "unknown" else 0)
    start = prepare_worker_start_context("cuda", mapping, 1, nullcontext)
    if mode == "late_taskset":
        nvidia_launcher.difference_update({0})
    expected = nvidia_launcher.copy()
    with start(mapping):
        assert nvidia_launcher == expected
    assert nvidia_launcher == expected


@pytest.fixture
def amd_launcher(tmp_path, monkeypatch, nvidia_cpus):
    """A ROCm build on two host nodes with two GPUs and four 2-thread cores
    each: core c holds CPUs c and c + 8, and cores 0-3 are on node 0."""
    nvidia_cpus.update(range(16))
    monkeypatch.setattr(kernel_platform.torch.version, "cuda", None)
    monkeypatch.setattr(kernel_platform.torch.version, "hip", "7")
    for cpu in range(16):
        topology = tmp_path / f"cpu{cpu}" / "topology"
        topology.mkdir(parents=True)
        siblings = f"{cpu % 8},{cpu % 8 + 8}\n"
        (topology / "thread_siblings_list").write_text(siblings)
    monkeypatch.setattr(worker_affinity, "_CPU_ROOT", tmp_path)
    nodes = [[*range(0, 4), *range(8, 12)], [*range(4, 8), *range(12, 16)]]
    monkeypatch.setattr(
        amd_affinity,
        "run_device_probe",
        lambda _, ids, *, stop_requested: [nodes[i // 2] for i in ids],
    )
    return nvidia_cpus


def _amd_worker_masks(launcher, world_size=4):
    start = prepare_worker_start_context(
        "cuda", Mapping(world_size=world_size), world_size, nullcontext
    )
    before = launcher.copy()
    masks = []
    for rank in range(world_size):
        with start(Mapping(rank=rank, world_size=world_size)):
            masks.append(launcher.copy())
        assert launcher == before
    return masks


@pytest.mark.parametrize(
    "allowed,expected",
    [
        (range(16), [{0, 1, 8, 9}, {2, 3, 10, 11}, {4, 5, 12, 13}, {6, 7, 14, 15}]),
        # A restricted launcher: node 0 has one thread per core, node 1 a spare core.
        ([0, 1, 4, 5, 6, 12, 13, 14], [{0}, {1}, {4, 12}, {5, 13}]),
    ],
    ids=["unrestricted", "restricted"],
)
def test_rocm_workers_divide_the_allowed_cpus_near_their_gpu(
    amd_launcher, allowed, expected
):
    amd_launcher.intersection_update(allowed)
    assert _amd_worker_masks(amd_launcher) == expected


def test_rocm_fair_share_ignores_whole_core_rounding(monkeypatch, amd_launcher):
    # One thread per core: three workers divide the four cores of node 0.
    amd_launcher.intersection_update(range(8))
    near = [[*range(4), *range(8, 12)]] * 3
    monkeypatch.setattr(amd_affinity, "run_device_probe", lambda *_, **__: near)
    assert _amd_worker_masks(amd_launcher, 3) == [{0}, {1}, {2}]


def test_rocm_fair_share_accepts_exactly_half(monkeypatch, amd_launcher):
    # Two nodes with 16 two-thread cores, one allowed thread per core: five
    # workers divide the 16 allowed CPUs of node 0, half of its 32.
    amd_launcher.update(range(32))
    near = [[*range(16), *range(32, 48)]] * 5
    monkeypatch.setattr(amd_affinity, "run_device_probe", lambda *_, **__: near)
    monkeypatch.setattr(
        amd_affinity, "physical_cores", lambda cpus: [(cpu,) for cpu in sorted(cpus)]
    )
    expected = [{*range(cpu, cpu + 3)} for cpu in range(0, 15, 3)]
    assert _amd_worker_masks(amd_launcher, 5) == expected


@pytest.mark.parametrize(
    "mode",
    [
        "off",
        "one_core_for_two",
        "unequal",
        "one_node",
        "mixed_threads",
        "remote_only",
        "overlap",
        "unknown_node",
        "no_probe",
    ],
)
def test_rocm_workers_share_the_launcher_mask_without_a_full_plan(
    monkeypatch, amd_launcher, caplog, mode
):
    if mode == "off":
        monkeypatch.setenv("TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY", "false")
    if mode == "one_core_for_two":
        amd_launcher.difference_update({1, 2, 3, 9, 10, 11})
    if mode in ("unequal", "one_node"):
        # One thread for each GPU of node 0, all eight of node 1.
        amd_launcher.difference_update({2, 3, *range(8, 12)})
    if mode == "mixed_threads":
        # Node 0 keeps two threads of core 0 and one each of cores 1 and 2.
        amd_launcher.difference_update({3, 9, 10, 11})
    if mode == "overlap":
        near = [[*range(16)]] * 2 + [[*range(4), *range(8, 12)]] * 2
        monkeypatch.setattr(amd_affinity, "run_device_probe", lambda *_, **__: near)
    if mode == "unknown_node":
        near = [[*range(16)]] * 3 + [[]]
        monkeypatch.setattr(amd_affinity, "run_device_probe", lambda *_, **__: near)
    if mode == "remote_only":
        amd_launcher.difference_update({*range(4), *range(8, 12)})
    if mode == "no_probe":
        monkeypatch.setattr(amd_affinity, "run_device_probe", lambda *_, **__: None)
    # Two workers run on the two GPUs of node 0.
    workers = 2 if mode in ("one_node", "mixed_threads") else 4
    assert _amd_worker_masks(amd_launcher, workers) == [amd_launcher] * workers
    assert ("host node of GPUs [3] is unknown" in caplog.text) == (
        mode == "unknown_node"
    )
    assert ("fair share" in caplog.text) == (
        mode not in ("off", "unknown_node", "no_probe")
    )


@pytest.mark.parametrize(
    "near,expected",
    [
        (
            [[*range(4), *range(8, 12)]] * 3 + [[*range(4, 8), *range(12, 16)]],
            [{0, 8}, {1, 9}, {2, 10}, {*range(4, 8), *range(12, 16)}],
        ),
        ([[*range(4), *range(8, 12)]] * 3, [{0, 8}, {1, 9}, {2, 10}]),
        ([[0, 1, 8, 9]], [{0, 1, 8, 9}]),
    ],
    ids=["three_and_one", "three_on_one_of_two_nodes", "one_on_one_of_four_nodes"],
)
def test_rocm_workers_divide_the_nodes_their_gpus_use(
    monkeypatch, amd_launcher, near, expected
):
    monkeypatch.setattr(amd_affinity, "run_device_probe", lambda *_, **__: near)
    assert _amd_worker_masks(amd_launcher, len(near)) == expected


@pytest.mark.parametrize(
    "nodes,expected",
    [(1, [[2, 3], [0, 1, 4]]), (2, [[], [0, 1, 4]])],
    ids=["one_node", "two_nodes"],
)
def test_rocm_local_cpus_follow_the_visible_device_order(
    tmp_path, monkeypatch, nodes, expected
):
    # Visible device 0 is the GPU at the higher PCI address. It reports no host
    # node, so its CPU list counts only on a host with a single node.
    for node in range(nodes):
        (tmp_path / f"node{node}").mkdir()
    monkeypatch.setattr(amd_affinity, "_NODE_ROOT", tmp_path)
    for bus, cpus, node in ((0x16, "0-1,4\n", 0), (0xF6, "2-3\n", -1)):
        device = tmp_path / f"0000:{bus:02x}:00.0"
        device.mkdir()
        (device / "local_cpulist").write_text(cpus)
        (device / "numa_node").write_text(f"{node}\n")
    monkeypatch.setattr(amd_affinity, "_PCI_ROOT", tmp_path)
    monkeypatch.setattr(
        kernel_platform.torch.cuda,
        "get_device_properties",
        lambda i: SimpleNamespace(
            pci_domain_id=0, pci_bus_id=(0xF6, 0x16)[i], pci_device_id=0
        ),
    )
    assert amd_affinity._read_local_cpus((0, 1)) == expected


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


@pytest.fixture
def memory_nodes(monkeypatch, nvidia_launcher):
    """An NVIDIA host whose memory binds are recorded instead of changing this
    process's policy; in the worker, device d sits on host node d."""
    platform = kernel_platform.PlatformInfo(
        vendor="nvidia",
        arch_version=kernel_platform.ArchVersion(9, 1),
        device_name="test",
        device_count=2,
        total_memory=0,
        memory_bandwidth=0,
        sm_count=0,
        max_threads_per_sm=0,
        max_shared_memory_per_sm=0,
    )
    monkeypatch.setattr(common, "current_platform", lambda: platform)
    monkeypatch.setattr(common, "host_numa_node", lambda device_id: device_id)
    monkeypatch.setattr(common, "numa_binding_available", lambda: True)
    nodes = []
    monkeypatch.setattr(common, "bind_pages_to_node", nodes.append)

    @contextmanager
    def pages_on_node(node):
        nodes.append(node)
        try:
            yield
        finally:
            nodes.pop()

    monkeypatch.setattr(common, "pages_on_node", pages_on_node)
    return nodes


def _no_driver_query(device_id):
    raise AssertionError("the launcher queried the CUDA driver")


@pytest.mark.parametrize(
    "mode", ["bound", "reordered", "no_node", "off", "restricted", "libnuma"]
)
def test_a_cuda_worker_starts_with_its_memory_on_its_probed_node(
    monkeypatch, nvidia_launcher, memory_nodes, mode
):
    """The launcher creates each CUDA worker while this thread holds the
    memory policy of the node the placement probe found under the worker's
    device order, beside its CPUs; it queries no CUDA driver itself."""
    nodes = memory_nodes
    monkeypatch.setattr(common, "host_numa_node", _no_driver_query)
    if mode == "reordered":
        # The worker's device 1 is the launcher's device 0, on node 0.
        reordered = {1: nvidia_affinity.WorkerPlacement((0, 1, 4, 5), 0)}
        monkeypatch.setattr(
            nvidia_affinity,
            "_read_placements",
            lambda ids, *, stop_requested: reordered,
        )
    if mode == "no_node":
        # A driver before r535: the probe places the CPUs and reports no node.
        unknown = {1: nvidia_affinity.WorkerPlacement((2, 3, 6, 7), None)}
        monkeypatch.setattr(
            nvidia_affinity, "_read_placements", lambda ids, *, stop_requested: unknown
        )
    if mode == "off":
        monkeypatch.setenv("TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY", "false")
    if mode == "restricted":
        nvidia_launcher.difference_update({7})
    if mode == "libnuma":
        monkeypatch.setattr(common, "numa_binding_available", lambda: False)
    start = prepare_worker_start_context("cuda", Mapping(world_size=2), 2, nullcontext)
    with start(Mapping(rank=1, world_size=2)):
        bound = list(nodes)
        placed = set(nvidia_launcher)
    assert not nodes
    if mode in ("bound", "no_node"):
        assert placed == {2, 3, 6, 7}
    # Without a CPU placement the launcher starts the worker with no start context.
    expected = {"bound": [1], "reordered": [0], "off": [], "restricted": []}
    assert bound == expected.get(mode, [None])


@pytest.mark.parametrize("launcher", ["placed", "unplaced", "musl_taskset"])
def test_a_worker_binds_its_memory_unless_its_launcher_placed_it(
    monkeypatch, nvidia_launcher, memory_nodes, launcher
):
    """A worker whose launcher placed its CPUs keeps the memory policy it
    inherited; one started unplaced binds its memory itself. musl can report
    a taskset's CPUs as the online count, so 0-1 must not look unplaced."""
    nodes = memory_nodes
    if launcher == "placed":
        nvidia_launcher.intersection_update({2, 3, 6, 7})
    if launcher == "musl_taskset":
        nvidia_launcher.intersection_update({0, 1})
        monkeypatch.setattr(os, "cpu_count", lambda: 2)
    common.maybe_bind_worker_memory(1)
    assert nodes == ([1] if launcher == "unplaced" else [])
