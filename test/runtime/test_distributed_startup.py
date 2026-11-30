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

"""Communication capacity is resolved before a first prefill can use it."""

from test.ci_system.ci_register import register_cuda_ci

import pytest

from tokenspeed.runtime.execution.distributed_initializer import (
    DistributedConfig,
    DistributedInitializer,
)
from tokenspeed.runtime.utils.server_args import PortArgs, ServerArgs

register_cuda_ci(est_time=5, suite="runtime-1gpu")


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


class _Device:
    def set_device(self, gpu_id):
        pass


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
    import tokenspeed_kernel.ops.communication.fabric as fabric
    import tokenspeed_kernel.ops.communication.iris as kernel_iris

    import tokenspeed.runtime.distributed.comm_backend as comm_backend
    import tokenspeed.runtime.execution.distributed_initializer as initializer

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
    assert config.comm_fusion_token_capacity == (fusion_tokens if enabled else 0)
    backend = _Backend()
    # Only the absent GPU driver and network are substituted. Configuration,
    # mapping, group selection and initialization execute their actual path.
    monkeypatch.setattr(initializer.torch, "get_device_module", lambda _: _Device())
    monkeypatch.setattr(initializer, "get_available_gpu_memory", lambda *a, **k: 1.0)
    monkeypatch.setattr(
        initializer, "maybe_set_numa_aware_cpu_affinity", lambda _: None
    )
    monkeypatch.setattr(
        initializer.pg_manager, "init_distributed", lambda *a, **k: None
    )
    monkeypatch.setattr(
        initializer.pg_manager, "init_process_group", lambda *a, **k: None
    )
    monkeypatch.setattr(
        initializer.pg_manager, "get_process_group", lambda *a, **k: None
    )
    monkeypatch.setattr(fabric, "gather_fabric_map", lambda: None)
    monkeypatch.setattr(kernel_iris, "discover_iris_world", lambda: True)
    monkeypatch.setattr(comm_backend, "get_global_backend", lambda: backend)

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


class _OrderedReductionResources:
    """Records the order in which startup arms each group's workspace."""

    def __init__(self):
        self.order = []

    def configure_group(self, *, rank, group, max_token_num, hidden_dim):
        self.order.append(group)
        return True


@pytest.mark.parametrize("rank", [0, 8])
def test_attention_dp_ranks_arm_shared_and_local_groups_in_one_order(
    monkeypatch, rank
):
    """Every rank arms the shared MoE group before its attention TP group.

    Arming rendezvouses symmetric memory, whose store exchanges torch numbers
    per process. Under TP8/DP2/EP16 the two DP ranks hold different attention
    TP groups, so a hash-ordered set visited the shared MoE group first on one
    and second on the other, and the rendezvous on it never completed.
    """
    import tokenspeed_kernel.ops.communication.fabric as fabric
    import tokenspeed_kernel.ops.communication.iris as kernel_iris

    import tokenspeed.runtime.distributed.comm_backend as comm_backend
    import tokenspeed.runtime.execution.distributed_initializer as initializer

    args = ServerArgs(
        model="x",
        device="cuda",
        world_size=16,
        nnodes=4,
        nprocs_per_node=4,
        attn_tp_size=8,
        data_parallel_size=2,
        ep_size=16,
    )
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
        args,
        ports,
        gpu_id=rank % 4,
        global_rank=rank,
        hidden_size=7168,
        max_num_tokens=8192,
    )
    resources = _OrderedReductionResources()
    backend = _Backend()
    backend.trtllm_ar = resources
    monkeypatch.setattr(initializer.torch, "get_device_module", lambda _: _Device())
    monkeypatch.setattr(initializer, "get_available_gpu_memory", lambda *a, **k: 1.0)
    monkeypatch.setattr(
        initializer, "maybe_set_numa_aware_cpu_affinity", lambda _: None
    )
    monkeypatch.setattr(
        initializer.pg_manager, "init_distributed", lambda *a, **k: None
    )
    monkeypatch.setattr(
        initializer.pg_manager, "init_process_group", lambda *a, **k: None
    )
    monkeypatch.setattr(
        initializer.pg_manager, "get_process_group", lambda *a, **k: None
    )
    monkeypatch.setattr(fabric, "gather_fabric_map", lambda: None)
    monkeypatch.setattr(kernel_iris, "discover_iris_world", lambda: True)
    monkeypatch.setattr(comm_backend, "get_global_backend", lambda: backend)

    assert DistributedInitializer.initialize(config) == 1.0
    attn, moe = config.mapping.attn.tp_group, config.mapping.moe.tp_ep_group
    assert len(attn) == 8 and rank in attn and len(moe) == 16
    assert resources.order == [moe, attn]
