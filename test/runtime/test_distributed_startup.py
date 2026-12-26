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

"""Communication capacity and free memory at distributed startup."""

import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.distributed_initializer import (
    DistributedConfig,
    DistributedInitializer,
    trtllm_workspace_groups,
)
from tokenspeed.runtime.utils.server_args import PortArgs, ServerArgs

register_cuda_ci(est_time=20, suite="runtime-1gpu", exclusive_group="process-groups")


class _ReductionResources:
    """Stand-in for the unavailable distributed GPU workspace allocator."""

    def __init__(self):
        self.capacities = {}

    def configure_group(self, *, rank, group, max_token_num, hidden_dim):
        self.capacities[group] = (max_token_num, hidden_dim)
        return True


class _Backend:
    def __init__(self):
        self.trtllm_ar = _ReductionResources()


def _prepare_startup(monkeypatch, args, rank):
    import tokenspeed_kernel.ops.communication.fabric as fabric
    import tokenspeed_kernel.ops.communication.iris as kernel_iris

    import tokenspeed.runtime.distributed.comm_backend as comm_backend
    import tokenspeed.runtime.execution.distributed_initializer as initializer

    args.mapping.rank = rank
    ports = PortArgs(
        tokenizer_ipc_name="tcp://127.0.0.1:8295",
        scheduler_input_ipc_name="tcp://127.0.0.1:8299",
        nccl_port=8551,
        rpc_ipc_name="tcp://127.0.0.1:8297",
        metrics_ipc_name="tcp://127.0.0.1:8298",
        tokenizer_worker_ipc_name=None,
        dist_init_addr="127.0.0.1:8294",
    )
    config = DistributedConfig.from_server_args(
        args, ports, gpu_id=0, global_rank=rank, hidden_size=8192, max_num_tokens=8192
    )
    backend = _Backend()
    # Use the test's CPU group and stand in for the GPU and its communicators.
    device = Mock(spec=torch.cuda)
    device.device_count.return_value = 1
    device.current_device.return_value = 0
    device.mem_get_info.return_value = (1 << 30, 288 << 30)
    monkeypatch.setattr(initializer.torch, "get_device_module", lambda _: device)
    monkeypatch.setattr(
        initializer.pg_manager, "init_distributed", lambda *a, **k: None
    )
    monkeypatch.setattr(
        initializer.pg_manager, "init_process_group", lambda *a, **k: None
    )
    monkeypatch.setattr(
        initializer.pg_manager, "get_process_group", lambda *a, **k: dist.group.WORLD
    )
    monkeypatch.setattr(fabric, "gather_fabric_map", lambda: None)
    monkeypatch.setattr(kernel_iris, "discover_iris_world", lambda: True)
    monkeypatch.setattr(comm_backend, "get_global_backend", lambda: backend)
    return config, backend, device


@pytest.mark.parametrize(
    "enabled,fusion_tokens,deterministic,expected_capacity",
    [
        (True, 2048, False, 2048),
        (True, 64, False, 128),
        (False, 2048, False, 128),
        (True, 2048, True, 2048),
        (False, 2048, True, None),
    ],
)
def test_startup_arms_the_complete_selected_fusion_window(
    monkeypatch, enabled, fusion_tokens, deterministic, expected_capacity
):
    args = ServerArgs(
        model="x",
        device="cuda",
        world_size=2,
        nprocs_per_node=2,
        enable_allreduce_fusion=enabled,
        force_deterministic_rsag=deterministic,
        comm_fusion_max_num_tokens=fusion_tokens,
        layer_boundary_norm="fused" if enabled else "unfused",
    )
    config, backend, _ = _prepare_startup(monkeypatch, args, rank=0)
    assert config.comm_fusion_token_capacity == (fusion_tokens if enabled else 0)
    monkeypatch.setattr(dist, "all_reduce", lambda *a, **k: None)
    assert DistributedInitializer.initialize(config) == 1.0
    groups = {
        config.mapping.attn.tp_group,
        config.mapping.moe.tp_ep_group,
    }
    assert groups and all(len(group) == 2 for group in groups)
    if expected_capacity is None:
        assert backend.trtllm_ar.capacities == {}
    else:
        for group in groups:
            assert backend.trtllm_ar.capacities[group] == (expected_capacity, 8192)


def test_single_rank_uses_local_free_memory(monkeypatch):
    args = ServerArgs(model="x", device="cuda", world_size=1, nprocs_per_node=1)
    config, _, device = _prepare_startup(monkeypatch, args, rank=0)
    device.mem_get_info.return_value = (72 << 30, 288 << 30)
    assert DistributedInitializer.initialize(config) == 72


def _check_memory_balance(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=30),
    )
    try:
        with pytest.MonkeyPatch.context() as patch:
            args = ServerArgs(model="x", device="cuda", world_size=4, nprocs_per_node=4)
            config, _, device = _prepare_startup(patch, args, rank)
            for free in ((100, 100, 100, 100), (95, 96, 91, 100), (90, 95, 100, 96)):
                device.mem_get_info.return_value = (free[rank] << 30, 288 << 30)
                assert DistributedInitializer.initialize(config) == min(free)

            # Startup allocations leave one rank below the threshold. That
            # rank must reject startup along with its peers.
            device.mem_get_info.return_value = (100 << 30, 288 << 30)

            def reserve_buffers():
                if rank == 3:
                    device.mem_get_info.return_value = (89 << 30, 288 << 30)

            with pytest.raises(ValueError, match="memory capacity is unbalanced"):
                DistributedInitializer.initialize(
                    config, before_memory_profile=reserve_buffers
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_all_ranks_agree_on_memory_balance(tmp_path):
    mp.spawn(_check_memory_balance, args=((tmp_path / "store").as_uri(),), nprocs=4)


# (attn_tp, moe_tp, moe_ep) on 16 ranks: EP16 across two attention-TP8
# replicas, pure DEP16, and TP16 with a shared attention/MoE group.
@pytest.mark.parametrize(
    "attn_tp,moe_tp,moe_ep,expected_sizes",
    [(8, 1, 16, [16, 8]), (1, 1, 16, [16]), (16, 16, 1, [16])],
)
def test_workspace_groups_arm_in_the_same_role_order_on_every_rank(
    attn_tp: int, moe_tp: int, moe_ep: int, expected_sizes: list[int]
) -> None:
    orders = []
    for rank in range(16):
        mapping = Mapping(
            rank=rank,
            world_size=16,
            attn_tp_size=attn_tp,
            moe_tp_size=moe_tp,
            moe_ep_size=moe_ep,
        )
        groups = trtllm_workspace_groups(mapping)
        assert all(rank in group for group in groups)
        orders.append([len(group) for group in groups])
    # Ranks of different attention replicas own different attention-TP
    # groups, yet every rank arms the same sequence of group roles.
    assert orders == [expected_sizes] * 16


def _check_the_pin_precedes_the_cuda_context() -> None:
    """In a fresh process, initialize rank 0 on the real GPU driver with the
    network stood in for, and record whether this device's primary CUDA
    context exists when the worker pins its NUMA-local CPUs, and the memory
    policy the pin leaves on the thread."""
    import ctypes
    import ctypes.util

    import tokenspeed_kernel.ops.communication.fabric as fabric
    import tokenspeed_kernel.ops.communication.iris as kernel_iris
    from tokenspeed_kernel.host_memory import host_numa_node

    import tokenspeed.runtime.distributed.comm_backend as comm_backend
    import tokenspeed.runtime.execution.distributed_initializer as initializer
    from tokenspeed.runtime.cache.host_allocation import numa_binding_available

    driver = ctypes.CDLL("libcuda.so.1")
    assert driver.cuInit(0) == 0

    def context_active() -> bool:
        device, flags, active = ctypes.c_int(), ctypes.c_uint(), ctypes.c_int()
        assert driver.cuDeviceGet(ctypes.byref(device), 0) == 0
        assert (
            driver.cuDevicePrimaryCtxGetState(
                device, ctypes.byref(flags), ctypes.byref(active)
            )
            == 0
        )
        return bool(active.value)

    args = ServerArgs(model="x", device="cuda", world_size=1, nprocs_per_node=1)
    args.mapping.rank = 0
    ports = PortArgs(
        tokenizer_ipc_name="tcp://127.0.0.1:8295",
        scheduler_input_ipc_name="tcp://127.0.0.1:8299",
        nccl_port=8551,
        rpc_ipc_name="tcp://127.0.0.1:8297",
        metrics_ipc_name="tcp://127.0.0.1:8298",
        tokenizer_worker_ipc_name=None,
        dist_init_addr="127.0.0.1:8294",
    )
    config = DistributedConfig.from_server_args(
        args, ports, gpu_id=0, global_rank=0, hidden_size=8192, max_num_tokens=8192
    )
    pinned_with_context = []
    pin = initializer.maybe_bind_worker_memory

    def recording_pin(gpu_id: int) -> None:
        pinned_with_context.append(context_active())
        pin(gpu_id)
        pinned_with_context.append(context_active())

    initializer.maybe_bind_worker_memory = recording_pin
    query = initializer.get_available_gpu_memory
    # This rank's own query: the cross-rank minimum would need the network.
    initializer.get_available_gpu_memory = lambda device, gpu_id, **_: query(
        device, gpu_id
    )
    for name in ("init_distributed", "init_process_group", "get_process_group"):
        setattr(initializer.pg_manager, name, lambda *a, **k: None)
    fabric.gather_fabric_map = lambda: None
    kernel_iris.discover_iris_world = lambda: True
    comm_backend.get_global_backend = lambda: _Backend()
    unconstrained = os.sched_getaffinity(0) == set(range(os.cpu_count()))
    assert not context_active()
    DistributedInitializer.initialize(config)
    assert pinned_with_context == [False, False]
    assert context_active()
    print("pinned before the CUDA context", flush=True)
    node = host_numa_node(0)
    if not (unconstrained and node is not None and numa_binding_available()):
        print("pin skipped: no unconstrained NUMA pin and libnuma here", flush=True)
        return
    numa = ctypes.CDLL(ctypes.util.find_library("numa"), use_errno=True)
    mode, mask = ctypes.c_int(), (ctypes.c_ulong * 16)()
    assert numa.get_mempolicy(ctypes.byref(mode), mask, 16 * 64 + 1, None, 0) == 0
    nodes = [n for n in range(16 * 64) if mask[n // 64] >> (n % 64) & 1]
    assert (mode.value, nodes) == (2, [node]), (mode.value, nodes)
    print(f"memory bound to host node {node}", flush=True)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="reads the CUDA driver's primary-context state",
)
def test_the_worker_pins_its_numa_node_before_creating_its_cuda_context() -> None:
    """A worker pins its CPUs and binds its memory to its GPU's host NUMA
    node before it creates its CUDA context, so the driver's host-side
    memory, the context's and every CUDA graph's later, stays on that node:
    graphs launched over the other node's memory launch about 2.6x slower.
    Bound, a node whose page cache filled up reclaims it instead of handing
    the worker's allocations to the other node."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test.runtime.test_distributed_startup import "
            + "_check_the_pin_precedes_the_cuda_context as check; check()",
        ],
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY": "true"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
    assert "pinned before the CUDA context" in result.stdout
    if "pin skipped" in result.stdout:
        pytest.skip("the worker pin or its memory bind is a no-op on this host")
    assert "memory bound to host node" in result.stdout


# Run with ``python -S``: the child reports where it starts before importing anything.
_CHILD_PLACEMENT = "\n".join(
    [
        "import ctypes, ctypes.util, json, os",
        "numa = ctypes.CDLL(ctypes.util.find_library('numa'))",
        "mode, mask = ctypes.c_int(), (ctypes.c_ulong * 16)()",
        "numa.get_mempolicy(ctypes.byref(mode), mask, 16 * 64 + 1, None, 0)",
        "nodes = [n for n in range(16 * 64) if mask[n // 64] >> (n % 64) & 1]",
        "print(json.dumps([sorted(os.sched_getaffinity(0)), mode.value, nodes]))",
    ]
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="reads the CUDA driver's host NUMA node of a GPU",
)
def test_a_worker_child_starts_bound(monkeypatch) -> None:
    """A child created inside ``numa_bound_worker_start`` has its memory bound
    to the device's host node from its first instruction, before any import."""
    import json

    from tokenspeed_kernel.host_memory import host_numa_node

    from tokenspeed.runtime.cache.host_allocation import numa_binding_available
    from tokenspeed.runtime.utils.common import numa_bound_worker_start

    monkeypatch.setenv("TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY", "true")
    node = host_numa_node(0)
    if not (
        os.sched_getaffinity(0) == set(range(os.cpu_count()))
        and node is not None
        and numa_binding_available()
    ):
        pytest.skip("needs an unconstrained process, a GPU host node and libnuma")
    with numa_bound_worker_start(0, node):
        child = subprocess.run(
            [sys.executable, "-S", "-c", _CHILD_PLACEMENT],
            capture_output=True,
            text=True,
            timeout=60,
        )
    assert child.returncode == 0, child.stderr[-2000:]
    _, mode, nodes = json.loads(child.stdout)
    # MPOL_BIND to the device's host node.
    assert (mode, nodes) == (2, [node])
    assert os.sched_getaffinity(0) == set(range(os.cpu_count()))
