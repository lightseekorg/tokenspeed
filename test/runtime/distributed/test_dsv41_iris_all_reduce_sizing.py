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

"""DeepSeek V4.1's Iris all-reduce sizing (``prepare_v41_all_reduce_buffers``).

The decode all-reduces after wo_b and the MoE sum take producer-direct only
while their rows fit the prepared buffer; V4.1 sizes it for the largest
verify batch, bounded, so a DSpark c32 step (32 x 6 rows of hidden 5120)
stays off RCCL. The TP4 case reduces such a step on gfx950 and checks it
bit for bit against RCCL."""

import os
import socket
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-4gpu", exclusive_group="process-groups")

_HIDDEN = 5120
_ENGRAM_WIDTH = 6144
_SERVING = {
    "max_cudagraph_capture_size": 32,
    "max_num_seqs": 32,
    "speculative_algorithm": "DSPARK",
    "speculative_num_draft_tokens": 6,
}


def _mapping(group, *, moe_group=None):
    moe_group = group if moe_group is None else moe_group
    return SimpleNamespace(
        attn=SimpleNamespace(
            head_tp_size=len(group),
            head_tp_group=group,
            tp_size=len(group),
            tp_group=group,
        ),
        moe=SimpleNamespace(tp_ep_size=len(moe_group), tp_ep_group=moe_group),
    )


@pytest.fixture
def v41(monkeypatch):
    from tokenspeed.runtime.models import deepseek_v41
    from tokenspeed.runtime.utils.env import global_server_args_dict

    for key, value in _SERVING.items():
        monkeypatch.setitem(global_server_args_dict, key, value)
    monkeypatch.setattr(
        deepseek_v41, "current_platform", lambda: SimpleNamespace(is_cdna4=True)
    )
    return deepseek_v41


@pytest.fixture
def backend(monkeypatch):
    from tokenspeed.runtime.distributed import comm_backend
    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend

    backend = Mock(spec=AutoBackend)
    backend.iris = Mock()
    backend.iris.producer_direct_max_bytes = 1 << 20
    backend.prepare_all_reduce_buffers.return_value = True
    monkeypatch.setattr(comm_backend, "get_global_backend", lambda: backend)
    return backend


def test_dspark_c32_prepares_one_shared_group(v41, backend):
    group = (0, 1, 2, 3)
    assert v41.prepare_v41_all_reduce_buffers(
        _mapping(group), _HIDDEN, _ENGRAM_WIDTH, 8192
    )
    backend.prepare_all_reduce_buffers.assert_called_once_with(
        group,
        staged_max_numel=8192 * _ENGRAM_WIDTH,
        producer_direct_max_numel=32 * 6 * _HIDDEN,
        dtype=torch.bfloat16,
    )


def test_distinct_moe_group_is_prepared_too(v41, backend):
    attn, moe = (0, 1, 2, 3), (0, 1, 2, 3, 4, 5, 6, 7)
    assert v41.prepare_v41_all_reduce_buffers(
        _mapping(attn, moe_group=moe), _HIDDEN, 0, 8192
    )
    groups = [call.args[0] for call in backend.prepare_all_reduce_buffers.mock_calls]
    assert groups == [attn, moe]


def test_reservation_covers_every_new_group(v41, backend, monkeypatch):
    from tokenspeed_kernel.ops.communication import iris

    reserved = []
    monkeypatch.setattr(
        iris.IrisAllReduce,
        "heap_bytes",
        staticmethod(lambda staged, producer, world_size, dtype: staged + producer),
    )
    monkeypatch.setattr(
        iris.IrisAllReduce,
        "lamport_heap_bytes",
        staticmethod(lambda staged, producer, world_size, dtype: 0),
    )
    monkeypatch.setattr(
        iris, "reserve_iris_heap", lambda owner, nbytes: reserved.append(nbytes)
    )
    attn, moe = (0, 1, 2, 3), (0, 1, 2, 3, 4, 5, 6, 7)
    mapping = _mapping(attn, moe_group=moe)
    # Groups with a state (the draft's call) reserve nothing.
    v41.reserve_v41_all_reduce_heap(mapping, _HIDDEN, _ENGRAM_WIDTH, 8192)
    assert reserved == []
    backend.iris.state.return_value = None
    v41.reserve_v41_all_reduce_heap(mapping, _HIDDEN, _ENGRAM_WIDTH, 8192)
    producer = 32 * 6 * _HIDDEN
    assert reserved == [8192 * (_ENGRAM_WIDTH + _HIDDEN) + 2 * producer]


class _State:
    """An Iris all-reduce state stand-in whose two-shot records its capacity."""

    def __init__(self, two_shot=None):
        self.lamport_two_shot = two_shot

    @staticmethod
    def lamport_two_shot_supported(world_size, dtype):
        return world_size == 4 and dtype == torch.bfloat16

    def enable_lamport_two_shot(self, max_numel):
        if self.lamport_two_shot is None:
            self.lamport_two_shot = max_numel
        elif self.lamport_two_shot < max_numel:
            raise RuntimeError("Lamport two-shot was prepared below this capacity")


def test_two_shot_is_enabled_only_where_its_heap_is_reserved(v41, backend, monkeypatch):
    from tokenspeed_kernel.ops.communication import iris

    monkeypatch.setattr(iris, "create_iris_heap", lambda: None)
    group = (0, 1, 2, 3)
    producer = 32 * 6 * _HIDDEN
    states = {}
    backend.iris.state = lambda group, dtype: states.get(group)

    def prepare(group, **kwargs):
        states.setdefault(group, _State())
        return True

    backend.prepare_all_reduce_buffers.side_effect = prepare
    # A state this call creates was reserved with the two-shot's mailboxes.
    v41.prepare_v41_all_reduce_buffers(_mapping(group), _HIDDEN, 0, 8192)
    assert states[group].lamport_two_shot == producer
    # The DSpark draft's call keeps it.
    v41.prepare_v41_all_reduce_buffers(_mapping(group), _HIDDEN, 0, 8192)
    assert states[group].lamport_two_shot == producer
    # A state from before the reservation goes without one: its live heap
    # cannot grow.
    states[group] = _State()
    v41.prepare_v41_all_reduce_buffers(_mapping(group), _HIDDEN, 0, 8192)
    assert states[group].lamport_two_shot is None


def test_capacity_is_bounded(v41, backend, monkeypatch):
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setitem(global_server_args_dict, "max_num_seqs", 1024)
    assert v41.prepare_v41_all_reduce_buffers(
        _mapping((0, 1, 2, 3)), _HIDDEN, 0, 1 << 20
    )
    kwargs = backend.prepare_all_reduce_buffers.call_args.kwargs
    rows = v41._IRIS_PRODUCER_DIRECT_MAX_BYTES // (_HIDDEN * 2)
    assert kwargs["producer_direct_max_numel"] == rows * _HIDDEN
    # Without chunked prefill, the staged buffers stay bounded too.
    rows = v41._IRIS_STAGED_MAX_BYTES // (_HIDDEN * 2)
    assert kwargs["staged_max_numel"] == rows * _HIDDEN


def test_default_producer_capacity_is_kept(v41, backend, monkeypatch):
    from tokenspeed.runtime.utils.env import global_server_args_dict

    # 8 x 6 rows fit the 1 MiB default; prefill still needs the staged rows.
    monkeypatch.setitem(global_server_args_dict, "max_cudagraph_capture_size", 8)
    monkeypatch.setitem(global_server_args_dict, "max_num_seqs", 8)
    assert v41.prepare_v41_all_reduce_buffers(_mapping((0, 1, 2, 3)), _HIDDEN, 0, 8192)
    backend.prepare_all_reduce_buffers.assert_called_once_with(
        (0, 1, 2, 3),
        staged_max_numel=8192 * _HIDDEN,
        producer_direct_max_numel=(1 << 20) // 2,
        dtype=torch.bfloat16,
    )


def test_declined_group_reports_unprepared(v41, backend):
    # Batch-invariant or deterministic collectives decline Iris preparation.
    backend.prepare_all_reduce_buffers.return_value = False
    assert not v41.prepare_v41_all_reduce_buffers(
        _mapping((0, 1, 2, 3)), _HIDDEN, 0, 8192
    )


def test_declined_group_needs_no_heap(v41, backend, monkeypatch):
    from tokenspeed_kernel.ops.communication import iris

    def fail(*args):
        raise AssertionError("a declined group must not touch the Iris heap")

    monkeypatch.setattr(iris, "reserve_iris_heap", fail)
    monkeypatch.setattr(iris, "create_iris_heap", fail)
    backend.iris.state.return_value = None
    backend.can_prepare_all_reduce_buffers.return_value = False
    mapping = _mapping((0, 1, 2, 3))
    v41.reserve_v41_all_reduce_heap(mapping, _HIDDEN, _ENGRAM_WIDTH, 8192)
    assert not v41.prepare_v41_all_reduce_buffers(mapping, _HIDDEN, _ENGRAM_WIDTH, 8192)
    backend.prepare_all_reduce_buffers.assert_not_called()


def test_other_platforms_do_nothing(v41, backend, monkeypatch):
    monkeypatch.setattr(
        v41, "current_platform", lambda: SimpleNamespace(is_cdna4=False)
    )
    assert not v41.prepare_v41_all_reduce_buffers(
        _mapping((0, 1, 2, 3)), _HIDDEN, 0, 8192
    )
    backend.prepare_all_reduce_buffers.assert_not_called()


def _get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _tp4_worker(rank, world_size, port, error_dict):
    try:
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        dist.init_process_group(
            "nccl",
            init_method=f"tcp://localhost:{port}",
            rank=rank,
            world_size=world_size,
        )
        from tokenspeed.runtime.distributed import process_group_manager as pgm
        from tokenspeed.runtime.distributed.comm_backend.registry import (
            initialize_comm_backend,
        )
        from tokenspeed.runtime.distributed.comm_ops import (
            acquire_all_reduce_outputs,
            all_reduce,
            can_acquire_all_reduce_outputs,
        )
        from tokenspeed.runtime.models.deepseek_v41 import (
            prepare_v41_all_reduce_buffers,
            reserve_v41_all_reduce_heap,
        )
        from tokenspeed.runtime.utils.env import global_server_args_dict

        global_server_args_dict.update(_SERVING)
        group = tuple(range(world_size))
        pgm.process_group_manager.register_process_group(
            "nccl", group, dist.group.WORLD
        )
        backend = initialize_comm_backend()
        rows = 32 * 6
        like = torch.empty((1, _HIDDEN), dtype=torch.bfloat16, device=device)
        shape = (rows, _HIDDEN)
        reserve_v41_all_reduce_heap(_mapping(group), _HIDDEN, 0, 8192)
        assert prepare_v41_all_reduce_buffers(_mapping(group), _HIDDEN, 0, 8192)
        # The draft prepares the same group again; the state already fits.
        assert prepare_v41_all_reduce_buffers(_mapping(group), _HIDDEN, 0, 8192)
        assert can_acquire_all_reduce_outputs((shape,), like, group)
        (out,) = acquire_all_reduce_outputs((shape,), like, group)
        assert backend.iris.can_reduce_outputs((out,), group)

        generator = torch.Generator(device=device).manual_seed(1234 + rank)
        # Small integers: every association order sums them exactly.
        payload = torch.randint(-64, 64, shape, generator=generator, device=device).to(
            torch.bfloat16
        )
        out.copy_(payload)
        reduced = all_reduce(
            out, group=group, backend=None, op=dist.ReduceOp.SUM
        ).clone()
        expected = payload.clone()
        dist.all_reduce(expected)
        torch.cuda.synchronize()
        assert torch.equal(reduced, expected), (reduced - expected).abs().max()
        # Random BF16 payloads: within BF16 rounding of the RCCL sum.
        payload = torch.randn(shape, generator=generator, device=device).to(
            torch.bfloat16
        )
        (out,) = acquire_all_reduce_outputs((shape,), like, group)
        out.copy_(payload)
        reduced = all_reduce(
            out, group=group, backend=None, op=dist.ReduceOp.SUM
        ).float()
        expected = payload.float()
        dist.all_reduce(expected)
        torch.testing.assert_close(reduced, expected, rtol=2e-2, atol=2e-2)
    except Exception:
        error_dict[rank] = traceback.format_exc()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_tp4_dspark_c32_step_takes_producer_direct():
    from tokenspeed_kernel.platform import current_platform

    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        pytest.skip("needs 4 GPUs")
    if not current_platform().is_cdna4:
        pytest.skip("producer-direct Iris all-reduce targets gfx950")
    try:
        import iris  # noqa: F401
    except ImportError:
        pytest.skip("iris is not installed")
    error_dict = mp.Manager().dict()
    mp.spawn(_tp4_worker, args=(4, _get_open_port(), error_dict), nprocs=4, join=True)
    if error_dict:
        raise RuntimeError("\n".join(f"Rank {r}: {e}" for r, e in error_dict.items()))
