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

import subprocess
import sys
import textwrap
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from importlib.util import find_spec
from test.ci_system.ci_register import register_cuda_ci
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tokenspeed_kernel.ops.communication.iris import iris_all_reduce_max_bytes
from tokenspeed_kernel.platform import ArchVersion, PlatformInfo, current_platform

from tokenspeed.runtime.distributed.comm_backend import auto as auto_module
from tokenspeed.runtime.distributed.comm_backend import iris as iris_module
from tokenspeed.runtime.distributed.comm_backend import nccl as nccl_module
from tokenspeed.runtime.distributed.comm_backend.auto import (
    AutoBackend,
    Collective,
    Route,
    ordered_fold_sum,
)
from tokenspeed.runtime.distributed.comm_backend.iris import (
    IrisBackend,
)
from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend
from tokenspeed.runtime.distributed.comm_backend.trtllm_allreduce import (
    TrtllmAllReduceBackend,
)
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.utils.env import global_server_args_dict

register_cuda_ci(est_time=10, suite="runtime-1gpu")

# These cases fake AMD, whose Iris reach check imports an AMD-only package.
needs_iris = pytest.mark.skipif(
    find_spec("iris") is None, reason="iris is packaged for ROCm only"
)


@pytest.mark.parametrize(("channels", "rows"), [(0, 1), (-8, 1), (8, 178956970)])
def test_lamport_preparation_bounds(monkeypatch, channels, rows):
    from tokenspeed.runtime.distributed.comm_backend import auto

    monkeypatch.setattr(
        auto, "current_platform", lambda: SimpleNamespace(is_nvidia=True)
    )
    backend = AutoBackend()
    assert (
        backend.prepare_shard_exchange((0, 1, 2, 3), channels, rows, torch.bfloat16)
        is False
    )


def test_runtime_import_without_iris():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
                import sys
                sys.modules["iris"] = None
                sys.modules["tokenspeed_kernel.ops.communication._iris"] = None
                from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
                from tokenspeed.runtime.layers.layernorm import RMSNorm
                AutoBackend()
            """),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def backend(monkeypatch):
    instance = AutoBackend()
    monkeypatch.setattr(instance, "_nccl", Mock())
    monkeypatch.setattr(instance, "_rsag", Mock())
    monkeypatch.setattr(instance, "_trtllm_ar", Mock())
    monkeypatch.setattr(instance, "_iris", Mock())
    instance._iris.producer_direct_max_bytes = 1024 * 1024
    instance._iris.can_reduce_outputs.return_value = False
    return instance


def test_all_reduce_rejects_empty_collection(backend):
    with pytest.raises(ValueError, match="requires at least one tensor"):
        backend.all_reduce((), (0, 1))


def test_iris_collection_fallback_reduces_each_tensor(monkeypatch):
    fallback = Mock()
    fallback.all_reduce.side_effect = lambda tensor, _group, op: tensor
    backend = IrisBackend(fallback)
    tensors = tuple(torch.empty(1) for _ in range(3))

    assert backend.all_reduce(tensors, (0, 1)) == tensors
    assert fallback.all_reduce.call_count == len(tensors)
    assert all(
        call.args[0] is tensor
        for call, tensor in zip(fallback.all_reduce.call_args_list, tensors)
    )


def test_word_max_is_not_prepared_for_a_group_its_kernel_does_not_serve():
    """The Lamport word MAX serves groups of 4 and 8 ranks: a 2-rank group
    keeps the all-reduce MAX, and nothing is allocated for it."""
    backend = IrisBackend(Mock())
    assert not backend.prepare_word_max((0, 1), 1024)
    assert not backend.try_word_max(torch.zeros(4, dtype=torch.int64), (0, 1))


def test_broadcast_past_one_round_keeps_rccl():
    """A rank-zero broadcast that the Lamport mailboxes cannot send in one
    round keeps RCCL, and nothing is allocated for it."""
    from tokenspeed_kernel.ops.communication.iris import IRIS_BROADCAST_MAX_BYTES

    backend = IrisBackend(Mock())
    group = tuple(range(8))
    assert not backend.prepare_broadcast(group, IRIS_BROADCAST_MAX_BYTES + 16)
    assert not backend.prepare_broadcast((0, 1), 16)
    assert not backend.broadcast_from_first_rank(
        torch.zeros(4, dtype=torch.int32), group
    )


def test_iris_ordinary_all_reduce_serves_the_group_window(monkeypatch):
    backend = IrisBackend(Mock(), producer_direct_max_bytes=1024 * 1024)
    group = tuple(range(8))
    window_numel = iris_all_reduce_max_bytes(len(group)) // torch.bfloat16.itemsize
    tensor = Mock(
        is_cuda=True,
        is_contiguous=Mock(return_value=True),
        dtype=torch.bfloat16,
    )
    monkeypatch.setattr(
        iris_module,
        "current_platform",
        lambda: SimpleNamespace(is_amd=True),
    )

    tensor.numel.return_value = window_numel
    assert backend.can_run(tensor, group)
    tensor.numel.return_value = window_numel + 1
    assert not backend.can_run(tensor, group)
    assert backend.producer_direct_max_bytes == 1024 * 1024


class _OrdinaryReduction:
    """A prepared reduction that admits payloads up to max_numel elements."""

    def __init__(self, max_numel: int):
        self.max_numel = max_numel
        self.reduced = []

    def can_reduce_ordinary(self, tensor, *, rccl_fallback: bool) -> bool:
        assert rccl_fallback
        return tensor.numel() <= self.max_numel

    def reduce_ordinary(self, tensor):
        self.reduced.append(tensor)
        return tensor


def test_installed_reduction_serves_its_group_past_the_staged_limit(monkeypatch):
    backend = IrisBackend(Mock(), producer_direct_max_bytes=1024 * 1024)
    monkeypatch.setattr(
        iris_module, "current_platform", lambda: SimpleNamespace(is_amd=True)
    )
    group, other_group = tuple(range(8)), tuple(range(8, 16))
    reduction = _OrdinaryReduction(max_numel=172 * 8192)
    backend.install_ordinary_all_reduce(group, reduction)

    def rows(count):
        return torch.empty((count, 8192), dtype=torch.bfloat16, device="meta")

    draft_rows = rows(172)
    assert backend.can_run(draft_rows, group)
    assert backend.all_reduce(draft_rows, group) is draft_rows
    assert reduction.reduced == [draft_rows]

    # Other groups, unsupported operations, and payloads the reduction
    # declines reach the fallback.
    max_op = torch.distributed.ReduceOp.MAX
    larger = rows(173)
    assert not backend.can_run(draft_rows, other_group)
    assert not backend.can_run(draft_rows, group, op=max_op)
    assert not backend.can_run(larger, group)
    backend.all_reduce(draft_rows, other_group)
    backend.all_reduce(draft_rows, group, op=max_op)
    backend.all_reduce(larger, group)
    assert reduction.reduced == [draft_rows]


def test_iris_preparation_keeps_requested_staging(monkeypatch):
    backend = IrisBackend(Mock(), producer_direct_max_bytes=256)
    group = (0, 1)
    state = SimpleNamespace(
        staged_max_numel=512,
        producer_direct_max_numel=512,
        dtype=torch.bfloat16,
    )
    created = []

    def create(requested_group, dtype, staged, producer):
        created.append((requested_group, dtype, staged, producer))
        backend.install(requested_group, state)
        return state

    monkeypatch.setattr(
        iris_module, "current_platform", lambda: SimpleNamespace(is_amd=True)
    )
    monkeypatch.setattr(backend, "_create", create)
    capacities = dict(
        staged_max_numel=512, producer_direct_max_numel=512, dtype=torch.bfloat16
    )
    assert backend.prepare_all_reduce_buffers(group, **capacities)
    assert created == [(group, torch.bfloat16, 512, 512)]
    assert backend.prepare_all_reduce_buffers(group, **capacities)
    assert backend.state(group, torch.bfloat16) is state
    assert len(created) == 1


def test_prepared_group_stages_ordinary_all_reduces_up_to_its_capacity(monkeypatch):
    backend = IrisBackend(Mock(), producer_direct_max_bytes=1024 * 1024)
    group, other_group = (0, 1, 2, 3), (4, 5, 6, 7)
    staged = 8192 * 6144
    monkeypatch.setattr(
        iris_module, "current_platform", lambda: SimpleNamespace(is_amd=True)
    )

    def create(requested_group, dtype, staged_numel, producer_numel):
        state = SimpleNamespace(
            staged_max_numel=staged_numel,
            producer_direct_max_numel=producer_numel,
            dtype=dtype,
        )
        backend.install(requested_group, state)
        return state

    monkeypatch.setattr(backend, "_create", create)
    assert backend.prepare_all_reduce_buffers(
        group,
        staged_max_numel=staged,
        producer_direct_max_numel=512 * 1024,
        dtype=torch.bfloat16,
    )

    def rows(count):
        return Mock(
            is_cuda=True,
            is_contiguous=Mock(return_value=True),
            dtype=torch.bfloat16,
            numel=Mock(return_value=count * 6144),
        )

    assert backend.can_run(rows(8192), group)
    assert not backend.can_run(rows(8193), group)
    # Unprepared groups keep their window (iris_all_reduce_max_bytes).
    assert not backend.can_run(rows(8192), other_group)


class _PullExchange:
    """A two-rank pull exchange whose peer holds ``peer_words``."""

    def __init__(self, max_bytes: int, peer_words: list[int]):
        self.buffer = torch.zeros(max_bytes, dtype=torch.uint8)
        self.peer_words = peer_words
        self.gathered = []

    def input(self, nbytes: int):
        return self.buffer[:nbytes] if nbytes <= self.buffer.numel() else None

    def can_all_gather(self, output, input) -> bool:
        return input.nbytes % 16 == 0 and output.nbytes == 2 * input.nbytes

    def all_gather(self, output, input) -> None:
        words = input.view(torch.int64)
        self.gathered.append(words.tolist())
        output[0].copy_(words)
        output[1].fill_(torch.iinfo(torch.int64).min)
        output[1, : len(self.peer_words)] = torch.tensor(self.peer_words)


@pytest.mark.parametrize("numel", [3, 4])
def test_pull_exchange_word_max_serves_groups_without_lamport(numel):
    backend = IrisBackend(Mock())
    group = (0, 1)
    peer = [5, -2, 7, 1][:numel]
    exchange = _PullExchange(64, peer)
    backend.install_pull_exchange(group, exchange)
    words = torch.tensor([1, 4, -9, 3][:numel], dtype=torch.int64)

    assert backend.try_word_max(words, group)
    assert words.tolist() == [5, 4, 7, 3][:numel]
    # Odd counts send a pad word holding the MAX identity.
    assert len(exchange.gathered[0]) == 4
    assert exchange.gathered[0][numel:] == [torch.iinfo(torch.int64).min] * (4 - numel)

    # Wrong dtype or rank, past capacity, or no exchange: the caller keeps RCCL.
    assert not backend.try_word_max(words.int(), group)
    assert not backend.try_word_max(words.view(1, -1), group)
    assert not backend.try_word_max(torch.zeros(9, dtype=torch.int64), group)
    assert not backend.try_word_max(words, (2, 3))
    assert len(exchange.gathered) == 1


@needs_iris
def test_public_preparation_preserves_capacities(backend, monkeypatch):
    from tokenspeed.runtime.distributed.comm_ops import prepare_all_reduce_buffers

    monkeypatch.setattr(
        "tokenspeed.runtime.distributed.comm_backend.auto.current_platform",
        lambda: SimpleNamespace(is_amd=True, arch_version=ArchVersion(9, 5)),
    )
    monkeypatch.setitem(global_server_args_dict, "force_deterministic_rsag", False)
    monkeypatch.setitem(global_server_args_dict, "mapping", None)
    backend._trtllm_ar.has_trtllm_ar.return_value = False
    backend._iris.prepare_all_reduce_buffers.return_value = True
    capacities = dict(
        staged_max_numel=0, producer_direct_max_numel=512 * 10752, dtype=torch.bfloat16
    )
    group = tuple(range(8))
    assert prepare_all_reduce_buffers(group, **capacities, backend=backend)
    backend._iris.prepare_all_reduce_buffers.assert_called_once_with(
        group, **capacities
    )


def test_unprepared_group_keeps_default_producer_dispatch_limit(monkeypatch):
    backend = IrisBackend(Mock(), producer_direct_max_bytes=1024)
    monkeypatch.setattr(
        iris_module,
        "current_platform",
        lambda: SimpleNamespace(is_amd=True, arch_version=ArchVersion(9, 5)),
    )
    monkeypatch.setattr(
        backend,
        "_get_or_create",
        Mock(side_effect=AssertionError("capacity gate must run first")),
    )

    assert not backend.can_acquire_outputs(
        ((513,),),
        SimpleNamespace(is_cuda=True, dtype=torch.bfloat16),
        (0, 1),
        spans_nodes=False,
    )


def test_prepared_group_uses_its_producer_capacity(monkeypatch):
    backend = IrisBackend(Mock(), producer_direct_max_bytes=1024)
    group = (0, 1)
    max_tokens = 8192
    shapes = ((max_tokens, 3584), (max_tokens, 7168))
    state = SimpleNamespace(
        producer_direct_max_numel=max_tokens * (3584 + 7168), dtype=torch.bfloat16
    )
    backend._instances[group, torch.bfloat16] = state
    monkeypatch.setattr(
        iris_module,
        "current_platform",
        lambda: SimpleNamespace(is_amd=True, arch_version=ArchVersion(9, 5)),
    )
    like = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16)

    assert backend.can_acquire_outputs(shapes, like, group, spans_nodes=False)
    assert not backend.can_acquire_outputs(
        ((max_tokens + 1, 3584), (max_tokens + 1, 7168)),
        like,
        group,
        spans_nodes=False,
    )


def test_iris_output_acquisition_does_not_initialize_iris_off_cdna4(monkeypatch):
    fallback = Mock()
    backend = IrisBackend(fallback)
    get_or_create = Mock(side_effect=AssertionError("must not initialize Iris"))
    monkeypatch.setattr(backend, "_get_or_create", get_or_create)
    monkeypatch.setattr(
        iris_module,
        "current_platform",
        lambda: SimpleNamespace(is_amd=True, arch_version=ArchVersion(9, 4)),
    )

    outputs = backend.acquire_all_reduce_outputs(((2, 4),), torch.empty(2, 4), (0, 1))

    assert tuple(output.shape for output in outputs) == ((2, 4),)
    get_or_create.assert_not_called()


def test_iris_output_acquisition_propagates_iris_setup_failure(monkeypatch):
    fallback = Mock()
    backend = IrisBackend(fallback)
    monkeypatch.setattr(
        iris_module,
        "current_platform",
        lambda: SimpleNamespace(is_amd=True, arch_version=ArchVersion(9, 5)),
    )
    monkeypatch.setattr(
        backend,
        "_get_or_create",
        Mock(side_effect=RuntimeError("Iris setup failed")),
    )
    like = Mock(is_cuda=True, dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="Iris setup failed"):
        backend.acquire_all_reduce_outputs(((2, 4),), like, (0, 1))


@pytest.mark.parametrize("route", ["single", "torch", "torch_uncoalesced", "pynccl"])
@pytest.mark.parametrize("paired", [False, True])
def test_nccl_all_reduce_records_one_scope(monkeypatch, route, paired):
    from tokenspeed_kernel.op_profile import (
        CostRegistry,
        ProfileSession,
        current_op_metadata,
    )
    from tokenspeed_kernel.profile_costs import register_collective_costs

    def reduce(tensor, op, group=None):
        if op == torch.distributed.ReduceOp.SUM:
            tensor.mul_(2)

    class Communicator:
        disabled = False
        all_reduce = staticmethod(reduce)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    monkeypatch.setattr(
        torch.distributed,
        "_coalescing_manager",
        None if route == "torch_uncoalesced" else lambda **kwargs: nullcontext(),
        raising=False,
    )
    group = (0,) if route == "single" else (3, 7)
    backend = NcclBackend(group_name="profile-test")
    backend._resources[group] = {
        "pynccl_comm": Communicator() if route == "pynccl" else None,
        "device_group": None,
        "world_size": len(group),
    }
    tensors = (
        (torch.ones(2, dtype=torch.bfloat16), torch.ones(3, dtype=torch.float32))
        if paired
        else (torch.ones(1), torch.ones(2), torch.ones(3))
    )

    def run(op=None):
        if paired:
            return backend.all_reduce_two(*tensors, group, op=op)
        return backend.all_reduce(tensors, group, op=op)

    session = ProfileSession(run_id="comm", model_id="test", rank=0, backend="none")
    assert current_op_metadata() is None
    with session.iteration(iter_id=0):
        outputs = run()
    assert all(output is tensor for output, tensor in zip(outputs, tensors))
    for tensor in outputs:
        torch.testing.assert_close(
            tensor, torch.full_like(tensor, 1 if route == "single" else 2)
        )
    assert len(session.ops) == 1  # One scope for tuple recursion and paired fallback.
    metadata = session.ops[0].scalar_args
    assert metadata["ranks"] == group
    assert metadata["group_name"] == "profile-test"
    assert metadata["is_sum"] is True
    if route != "single":
        assert metadata["comm_backend"] == "nccl"
        assert metadata["comm_api"] == (
            "pynccl" if route == "pynccl" else "torch.distributed"
        )
    assert current_op_metadata() is None
    costs = CostRegistry()
    register_collective_costs(costs, hbm_policy="logical_io_once")
    cost = session.report(costs=costs)["analysis"]["ops"][0]["cost"]
    total_bytes = 16 if paired else 24
    if route == "single":
        total_bytes = 0
    assert cost["communication"]["total_bytes"] == total_bytes
    assert cost["estimated_hbm_bytes"] == 2 * total_bytes
    with session.iteration(iter_id=1):
        run(op=torch.distributed.ReduceOp.MAX)
    for tensor in tensors:
        torch.testing.assert_close(
            tensor, torch.full_like(tensor, 1 if route == "single" else 2)
        )
    assert (
        "SUM only"
        in session.report(costs=costs)["analysis"]["ops"][-1]["missing_reason"]
    )


def _bytes(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.uint8)


@pytest.mark.parametrize(
    "shape, dtype, dim",
    [
        ((5, 3, 576), torch.float8_e4m3fn, 1),  # 8-byte words
        ((6, 7), torch.uint8, -1),  # runs of 7 bytes
        ((1, 6), torch.bfloat16, -1),  # one outer index: no relayout
        ((2, 3), torch.float32, 0),
    ],
)
def test_nccl_all_gather_concatenates_the_ranks_inputs_along_dim(
    monkeypatch, shape, dtype, dim
):
    # AMD relayouts in 8-byte words; test_comm_ops gathers through movedim.
    monkeypatch.setattr(
        nccl_module, "current_platform", lambda: SimpleNamespace(is_amd=True)
    )
    group = (0, 1, 2, 3)
    backend = NcclBackend()
    backend._resources[group] = {
        "pynccl_comm": None,
        "device_group": None,
        "world_size": len(group),
    }
    inputs = [
        (
            torch.randint(0, 256, shape, dtype=torch.uint8).view(dtype)
            if dtype.itemsize == 1
            else torch.randint(-(2**15), 2**15, shape, dtype=torch.int32).to(dtype)
        )
        for _ in group
    ]

    def land_rank_major(output, tensor, _group):
        _bytes(output).copy_(torch.cat([_bytes(x) for x in inputs]))

    backend.all_gather_single = land_rank_major
    out = backend.all_gather(inputs[0], group, dim)

    assert out.dtype == dtype
    assert torch.equal(_bytes(out), torch.cat([_bytes(x) for x in inputs], dim))


def test_trtllm_collection_uses_fallback_single_tensor_path():
    fallback = Mock()
    fallback.all_reduce.side_effect = lambda tensor, _group, op: tensor
    backend = TrtllmAllReduceBackend(fallback)
    tensors = (torch.empty(1), torch.empty(2), torch.empty(3))

    outputs = backend.all_reduce(tensors, (0, 1))

    assert all(output is tensor for output, tensor in zip(outputs, tensors))
    assert fallback.all_reduce.call_count == len(tensors)


def test_force_deterministic_rsag_preserves_two_tensor_nccl_grouping(
    backend, monkeypatch
):
    monkeypatch.setitem(global_server_args_dict, "force_deterministic_rsag", True)
    tensors = (torch.empty(1, 4), torch.empty(1, 8))
    group = (0, 1)
    backend._nccl.all_reduce_two.return_value = tensors

    assert backend.all_reduce(tensors, group) is tensors
    backend._nccl.all_reduce_two.assert_called_once_with(*tensors, group, op=None)
    backend._nccl.all_reduce.assert_not_called()


@needs_iris
def test_amd_collection_past_iris_capacity_uses_grouped_rccl(
    backend,
    monkeypatch,
):
    monkeypatch.setitem(global_server_args_dict, "force_deterministic_rsag", False)
    monkeypatch.setattr(
        "tokenspeed.runtime.distributed.comm_backend.auto.current_platform",
        lambda: SimpleNamespace(is_amd=True, arch_version=ArchVersion(9, 5)),
    )
    tensors = (
        torch.empty(384 * 1024, dtype=torch.bfloat16),
        torch.empty(256 * 1024, dtype=torch.bfloat16),
    )
    group = (0, 1)
    backend._nccl.all_reduce_two.return_value = tensors

    assert backend.all_reduce(tensors, group) is tensors
    backend._nccl.all_reduce_two.assert_called_once_with(*tensors, group, op=None)


@needs_iris
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a ROCm device")
@pytest.mark.parametrize(
    ("nprocs_per_node", "maps_world"), [(8, True), (4, True), (4, False)]
)
def test_producer_direct_outputs_follow_topology_and_mailbox(
    monkeypatch, nprocs_per_node, maps_world
):
    from tokenspeed_kernel.ops.communication._iris import all_reduce as iris_kernels
    from tokenspeed_kernel.ops.communication.iris import IrisAllReduce

    platform = replace(
        current_platform(), vendor="amd", arch_version=ArchVersion(12, 5)
    )
    for module in (auto_module, iris_module, iris_kernels):
        monkeypatch.setattr(module, "current_platform", lambda: platform)

    backend = AutoBackend()
    # Simulate the fabric verdict and heap of a TP8 group on one device. The
    # backend, mailbox capacity, and producer storage views are real.
    monkeypatch.setattr(backend, "_iris_maps_world", lambda: maps_world)
    monkeypatch.setitem(
        global_server_args_dict,
        "mapping",
        Mapping(rank=0, world_size=8, nprocs_per_node=nprocs_per_node),
    )
    monkeypatch.setitem(global_server_args_dict, "force_deterministic_rsag", False)
    monkeypatch.setitem(global_server_args_dict, "batch_invariant_collectives", False)
    group = tuple(range(8))
    like = torch.empty(1, dtype=torch.bfloat16, device="cuda")
    peers = SimpleNamespace(
        ctx=SimpleNamespace(zeros=partial(torch.zeros, device=like.device)),
        group=None,
        rank=0,
        world_size=len(group),
        device=like.device,
        addresses=(0,) * len(group),
    )
    cap = iris_kernels.ProducerLamport.ALL_REDUCE_MAX_NUMEL
    tile = iris_kernels.ProducerLamport.BLOCK_ELEMENTS
    spans_nodes = nprocs_per_node < len(group)
    if spans_nodes:
        shapes = ((tile,),)
        assert not backend.can_acquire_all_reduce_outputs(shapes, like, group)
        (output,) = backend.acquire_all_reduce_outputs(shapes, like, group)
        assert output.shape == (tile,)

    state = IrisAllReduce(peers, 0, cap + tile, like.dtype)
    backend.iris.install(group, state)

    for numel, lamport_eligible in (
        (cap, True),
        (tile + 4, False),
        (cap + tile, False),
    ):
        shapes = ((tile,), (numel - tile,))
        expected = maps_world and (not spans_nodes or lamport_eligible)
        assert backend.can_acquire_all_reduce_outputs(shapes, like, group) is expected
        outputs = backend.acquire_all_reduce_outputs(shapes, like, group)
        assert tuple(output.shape for output in outputs) == shapes
        assert state.owns_outputs(outputs) is expected


def test_acquire_all_reduce_outputs_non_amd_keeps_existing_delegation(
    backend, monkeypatch
):
    monkeypatch.setitem(global_server_args_dict, "force_deterministic_rsag", False)
    monkeypatch.setitem(global_server_args_dict, "mapping", None)
    monkeypatch.setattr(
        "tokenspeed.runtime.distributed.comm_backend.auto.current_platform",
        lambda: SimpleNamespace(is_amd=False),
    )
    backend._trtllm_ar.has_trtllm_ar.return_value = False
    expected = (torch.empty(1, 7168), torch.empty(1, 3584))
    backend._iris.acquire_all_reduce_outputs.return_value = expected
    like = torch.empty(1, 3584, dtype=torch.bfloat16)
    shapes = ((1, 7168), (1, 3584))

    assert backend.acquire_all_reduce_outputs(shapes, like, (0, 1)) is expected
    backend._iris.acquire_all_reduce_outputs.assert_called_once_with(
        shapes, like, (0, 1), op=None
    )
    backend._iris.can_acquire_outputs.assert_not_called()


def test_acquire_all_reduce_outputs_preserves_trtllm(backend, monkeypatch):
    monkeypatch.setitem(global_server_args_dict, "force_deterministic_rsag", False)
    monkeypatch.setitem(global_server_args_dict, "mapping", None)
    backend._trtllm_ar.has_trtllm_ar.return_value = True
    like = torch.empty(1, 3584, dtype=torch.bfloat16)
    shapes = ((1, 7168), (1, 3584))

    result = backend.acquire_all_reduce_outputs(shapes, like, (0, 1))

    assert tuple(output.shape for output in result) == shapes
    backend._iris.acquire_all_reduce_outputs.assert_not_called()


@needs_iris
@pytest.mark.parametrize("num_outputs", [1, 2])
def test_symmetric_outputs_route_back_to_iris(backend, monkeypatch, num_outputs):
    monkeypatch.setattr(
        "tokenspeed.runtime.distributed.comm_backend.auto.current_platform",
        lambda: SimpleNamespace(is_amd=True, arch_version=ArchVersion(9, 5)),
    )
    monkeypatch.setitem(global_server_args_dict, "force_deterministic_rsag", False)
    backend._iris.can_reduce_outputs.return_value = True
    outputs = (torch.empty(1, 4), torch.empty(1, 8))[:num_outputs]
    backend._iris.all_reduce.return_value = outputs

    assert backend.all_reduce(outputs, (0, 1)) is outputs
    backend._iris.all_reduce.assert_called_once_with(outputs, (0, 1), op=None)
    backend._nccl.all_reduce.assert_not_called()


@needs_iris
def test_prepared_symmetric_outputs_bypass_default_size_gate(backend, monkeypatch):
    monkeypatch.setitem(global_server_args_dict, "force_deterministic_rsag", False)
    monkeypatch.setattr(
        "tokenspeed.runtime.distributed.comm_backend.auto.current_platform",
        lambda: SimpleNamespace(is_amd=True, arch_version=ArchVersion(9, 5)),
    )
    backend._iris.can_reduce_outputs.return_value = True
    outputs = (
        torch.empty(2 * 1024 * 1024, dtype=torch.bfloat16),
        torch.empty(2 * 1024 * 1024, dtype=torch.bfloat16),
    )
    backend._iris.all_reduce.return_value = outputs

    assert backend.all_reduce(outputs, (0, 1)) is outputs
    backend._iris.all_reduce.assert_called_once_with(outputs, (0, 1), op=None)
    backend._nccl.all_reduce_two.assert_not_called()


@pytest.mark.parametrize(
    ("arch", "reaches"),
    [
        (ArchVersion(9, 5), True),
        (ArchVersion(12, 5), True),
        (ArchVersion(12, 0), False),
    ],
    ids=["gfx950", "gfx1250", "gfx1201"],
)
def test_iris_all_reduce_needs_iris_kernels(backend, monkeypatch, arch, reaches):
    # Without Iris kernels the runtime stays unprepared even where the heap
    # maps the world.
    platform = PlatformInfo(
        vendor="amd",
        arch_version=arch,
        device_name="test",
        device_count=2,
        total_memory=32 << 30,
        memory_bandwidth=0.0,
        sm_count=1,
        max_threads_per_sm=0,
        max_shared_memory_per_sm=0,
    )
    monkeypatch.setattr(auto_module, "current_platform", lambda: platform)
    # The verdict needs a process group; this single-node world is mapped.
    monkeypatch.setattr(backend, "_iris_maps_world", lambda: True)
    monkeypatch.setitem(global_server_args_dict, "force_deterministic_rsag", False)
    monkeypatch.setitem(global_server_args_dict, "batch_invariant_collectives", False)
    monkeypatch.setitem(global_server_args_dict, "mapping", None)
    backend._trtllm_ar.has_trtllm_ar.return_value = False
    backend._iris.prepare_all_reduce_runtime.return_value = True

    assert backend.prepare_all_reduce_runtime((0, 1), torch.bfloat16) is reaches
    assert backend._iris.prepare_all_reduce_runtime.called is reaches


# ---- The one routing decision ----------------------------------------------


@pytest.fixture
def routing(backend, monkeypatch):
    """The fixture backend with a controllable multicast verdict; ``mapping``
    None makes every group node-local."""
    monkeypatch.setitem(global_server_args_dict, "mapping", None)
    return backend


def _switches(monkeypatch, *, force: bool, invariant: bool) -> None:
    monkeypatch.setitem(global_server_args_dict, "force_deterministic_rsag", force)
    monkeypatch.setitem(
        global_server_args_dict, "batch_invariant_collectives", invariant
    )


ROWS = torch.empty(4, 16, dtype=torch.bfloat16)
GROUP = (0, 1)
REDUCTIONS = [collective for collective in Collective if collective.is_reduction]


@pytest.mark.parametrize("collective", list(Collective))
def test_force_deterministic_rsag_routes_everything_to_nccl(
    routing, monkeypatch, collective
):
    _switches(monkeypatch, force=True, invariant=False)
    assert routing.route(collective, ROWS, GROUP) is Route.NCCL


@pytest.mark.parametrize("collective", list(Collective))
def test_force_deterministic_rsag_keeps_reductions_on_the_fold(
    routing, monkeypatch, collective
):
    _switches(monkeypatch, force=True, invariant=True)
    expected = Route.ORDERED_FOLD if collective.is_reduction else Route.NCCL
    assert routing.route(collective, ROWS, GROUP) is expected


@pytest.mark.parametrize("collective", REDUCTIONS)
@pytest.mark.parametrize("reachable", [True, False])
@pytest.mark.parametrize(
    "payload",
    [
        torch.empty(4, 16, dtype=torch.bfloat16),
        torch.empty(4, 16, dtype=torch.float32),
        torch.empty(64, dtype=torch.bfloat16),
        torch.empty(4, 12, dtype=torch.bfloat16),
    ],
)
def test_batch_invariant_reductions_always_fold(
    routing, monkeypatch, collective, reachable, payload
):
    # The in-switch reduction's order moves with a row's offset in the buffer,
    # so no reduction takes it under the contract, whatever multicast reaches.
    _switches(monkeypatch, force=False, invariant=True)
    monkeypatch.setattr(
        AutoBackend, "_multicast_reachable", staticmethod(lambda g: reachable)
    )
    assert routing.route(collective, payload, GROUP) is Route.ORDERED_FOLD


@pytest.mark.parametrize(
    "collective", [Collective.ALL_GATHER, Collective.TOKEN_ALL_GATHER]
)
@pytest.mark.parametrize("invariant", [False, True])
def test_gathers_follow_multicast_reachability_whatever_the_envelope(
    routing, monkeypatch, collective, invariant
):
    _switches(monkeypatch, force=False, invariant=invariant)
    assert routing.route(collective, ROWS, GROUP) is Route.MULTIMEM
    monkeypatch.setattr(
        AutoBackend, "_multicast_reachable", staticmethod(lambda g: False)
    )
    assert routing.route(collective, ROWS, GROUP) is Route.NCCL


def test_auto_routes_keep_the_performance_defaults(routing, monkeypatch):
    _switches(monkeypatch, force=False, invariant=False)
    assert routing.route(Collective.ALL_REDUCE, ROWS, GROUP) is Route.TIERED
    assert routing.route(Collective.REDUCE_SCATTER, ROWS, GROUP) is Route.NCCL
    assert routing.route(Collective.TOKEN_REDUCE_SCATTER, ROWS, GROUP) is Route.MULTIMEM


def test_all_gather_takes_the_workspace_exchange_where_it_serves(routing, monkeypatch):
    _switches(monkeypatch, force=False, invariant=False)
    gathered = torch.empty(4, 32, dtype=torch.bfloat16)
    routing._trtllm_ar.lamport_all_gather.return_value = gathered
    assert routing.all_gather(ROWS, GROUP, -1) is gathered
    routing._rsag.all_gather.assert_not_called()
    routing._trtllm_ar.lamport_all_gather.return_value = None
    assert routing.all_gather(ROWS, GROUP, -1) is routing._rsag.all_gather.return_value
    routing._rsag.all_gather.assert_called_once_with(ROWS, GROUP, -1)


def test_nvidia_prepares_the_workspace_exchange_for_column_gathers(
    backend, monkeypatch
):
    _switches(monkeypatch, force=False, invariant=False)
    monkeypatch.setattr(
        "tokenspeed.runtime.distributed.comm_backend.auto.current_platform",
        lambda: SimpleNamespace(is_nvidia=True, is_cdna4=False),
    )
    prepared = backend._trtllm_ar.prepared_lamport_all_gather
    assert backend.get_prepared_all_gather(GROUP, torch.bfloat16) is (
        prepared.return_value
    )
    prepared.assert_called_once_with(GROUP, torch.bfloat16)
    backend._iris.get_prepared_all_gather.assert_not_called()
    # The NCCL-only knob takes no symmetric-memory path, gathers included.
    _switches(monkeypatch, force=True, invariant=False)
    assert backend.get_prepared_all_gather(GROUP, torch.bfloat16) is None
    prepared.assert_called_once()


def test_the_workspace_exchange_is_prepared_for_armed_16_bit_gathers(monkeypatch):
    trtllm = TrtllmAllReduceBackend(fallback=Mock())
    assert trtllm.prepared_lamport_all_gather(GROUP, torch.bfloat16) is None
    device_group = object()
    trtllm._resources[GROUP] = {"device_group": device_group}
    assert trtllm.prepared_lamport_all_gather(GROUP, torch.float32) is None
    gather = trtllm.prepared_lamport_all_gather(GROUP, torch.bfloat16)

    from tokenspeed_kernel.ops.communication import trtllm as kernel_trtllm

    serves = Mock(return_value=True)
    exchange = Mock(return_value=None)
    monkeypatch.setattr(kernel_trtllm, "trtllm_workspace_all_gather_serves", serves)
    monkeypatch.setattr(kernel_trtllm, "trtllm_workspace_all_gather", exchange)
    assert gather.can_run(ROWS)
    serves.assert_called_once_with(ROWS, device_group)
    with pytest.raises(RuntimeError, match="check can_run first"):
        gather.run(ROWS)
    exchange.return_value = gathered = torch.empty(4, 32, dtype=torch.bfloat16)
    assert gather.run(ROWS) is gathered
    exchange.assert_called_with(ROWS, device_group)


@pytest.mark.parametrize(
    "platform",
    (
        SimpleNamespace(is_nvidia=False, is_amd=True, arch_version=ArchVersion(9, 5)),
        SimpleNamespace(is_nvidia=False, is_amd=True, arch_version=ArchVersion(12, 5)),
    ),
    ids=("cdna4", "cdna5"),
)
def test_hidden_gathers_take_iris_on_cdna(routing, monkeypatch, platform):
    _switches(monkeypatch, force=False, invariant=False)
    monkeypatch.setattr(auto_module, "current_platform", lambda: platform)
    # The fixture's groups are node-local, but Iris serves them only once the
    # world verdict says one heap maps every rank, and deciding it needs a real
    # process group.
    monkeypatch.setattr(routing, "_iris_maps_world", lambda: True)
    routing._trtllm_ar.has_trtllm_ar.return_value = False
    group = tuple(range(8))
    assert routing.all_gather(ROWS, group, -1) is routing._iris.all_gather.return_value
    assert (
        routing.get_prepared_all_gather(group, torch.bfloat16)
        is routing._iris.get_prepared_all_gather.return_value
    )
    routing._trtllm_ar.lamport_all_gather.assert_not_called()


def test_route_never_reads_the_row_count(routing, monkeypatch):
    # A site's route must not move with the batch.
    _switches(monkeypatch, force=False, invariant=True)
    for rows in (0, 1, 7, 100_000):
        payload = torch.empty(rows, 16, dtype=torch.bfloat16)
        assert (
            routing.route(Collective.ALL_REDUCE, payload, GROUP) is Route.ORDERED_FOLD
        )


def test_batch_invariant_all_reduce_folds_the_gathered_partials_in_rank_order(
    routing, monkeypatch
):
    _switches(monkeypatch, force=False, invariant=True)
    routing._trtllm_ar.has_trtllm_ar.return_value = False
    monkeypatch.setattr(
        AutoBackend, "_multicast_reachable", staticmethod(lambda g: False)
    )
    # Two partials whose sum rounds differently in bf16 than in fp32: the fold
    # accumulates in fp32 and rounds once.
    mine = torch.full((4, 16), 1.0, dtype=torch.bfloat16)
    peer = torch.full((4, 16), 2.0**-9, dtype=torch.bfloat16)
    routing._nccl.all_gather.side_effect = lambda tensor, group, dim: torch.cat(
        [mine, peer], dim=dim
    )
    tensor = mine.clone()

    assert routing.all_reduce(tensor, GROUP) is tensor

    expected = (mine.float() + peer.float()).to(torch.bfloat16)
    assert torch.equal(tensor, expected)
    routing._nccl.all_reduce.assert_not_called()
    assert not routing._rsag.method_calls
    # Collections take the same route tensor by tensor.
    routing._nccl.all_gather.reset_mock()
    routing.all_reduce((mine.clone(), mine.clone()), GROUP)
    assert routing._nccl.all_gather.call_count == 2


def test_batch_invariant_all_reduce_takes_the_trtllm_fold_where_it_serves(
    routing, monkeypatch
):
    _switches(monkeypatch, force=False, invariant=True)
    monkeypatch.setattr(
        AutoBackend, "_multicast_reachable", staticmethod(lambda g: False)
    )
    routing._trtllm_ar.has_trtllm_ar.return_value = True
    folded = torch.full((4, 16), 3.0, dtype=torch.bfloat16)
    routing._trtllm_ar.ordered_all_reduce.return_value = folded
    routing._nccl.all_gather.side_effect = lambda tensor, group, dim: torch.cat(
        [tensor, tensor], dim=dim
    )
    gather_fold = torch.full((4, 16), 2.0, dtype=torch.bfloat16)
    assert routing.all_reduce(torch.ones(4, 16, dtype=torch.bfloat16), GROUP) is folded

    # The rsag override keeps the fold off the symmetric-memory workspace.
    _switches(monkeypatch, force=True, invariant=True)
    tensor = torch.ones(4, 16, dtype=torch.bfloat16)
    assert routing.all_reduce(tensor, GROUP) is tensor
    assert torch.equal(tensor, gather_fold)

    # A shape the workspace does not serve takes the gather and the fold.
    _switches(monkeypatch, force=False, invariant=True)
    routing._trtllm_ar.ordered_all_reduce.return_value = None
    tensor = torch.ones(4, 16, dtype=torch.bfloat16)
    assert routing.all_reduce(tensor, GROUP) is tensor
    assert torch.equal(tensor, gather_fold)


def test_ordered_fold_sum_stores_a_zero_sum_as_positive_zero():
    # The torch fold matches the kernels: only an all -0.0 sum would keep its sign.
    parts = torch.tensor([[-0.0, -0.0, 1.0], [-0.0, 0.0, -1.0]])
    out = torch.empty(3)
    ordered_fold_sum(parts, out)
    assert out.view(torch.int32).tolist() == [0, 0, 0]


def test_batch_invariant_all_reduce_refuses_order_dependent_non_sum(
    routing, monkeypatch
):
    # MAX and MIN are exact in any order and take NCCL; a floating-point
    # product depends on the order and has no batch-invariant route.
    _switches(monkeypatch, force=False, invariant=True)
    with pytest.raises(ValueError, match="SUM"):
        routing.all_reduce(
            torch.ones(4, 16, dtype=torch.bfloat16),
            GROUP,
            op=torch.distributed.ReduceOp.PRODUCT,
        )
