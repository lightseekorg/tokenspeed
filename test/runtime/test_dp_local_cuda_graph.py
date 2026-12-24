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

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.drafter.base import BaseDrafter
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.forward_step import (
    CapturedDecodeGraph,
    DecodeLadderArgs,
    ForwardStepRunner,
    get_batch_sizes_to_capture,
)
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout


def test_drafter_refuses_an_unsupported_local_graph_scope():
    drafter = BaseDrafter(spec_num_tokens=6)
    drafter.configure_decode_graph_scope(local=False)
    with pytest.raises(ValueError, match="enable-dp-local-cuda-graph"):
        drafter.configure_decode_graph_scope(local=True)
    assert not drafter.dp_local_graph


def test_local_graph_rejects_global_moe_counts_at_startup():
    with pytest.raises(ValueError, match="peer graph capacities"):
        ForwardStepRunner(
            None,
            None,
            None,
            None,
            SimpleNamespace(enable_dp_local_cuda_graph=True),
            moe_source_rows=(object(),),
        )


def _runner(
    *,
    local: bool,
    capture_bs: list[int],
    disable_padding: bool = False,
    verify_width: int = 1,
):
    # Avoid constructing model/cache/GPU resources; exercise the real routing
    # methods with the runner state those methods read.
    runner = ForwardStepRunner.__new__(ForwardStepRunner)
    runner.disable = False
    runner.dp_size = 4
    runner.disable_padding = disable_padding
    runner.dp_local_graph = local
    runner.capture_bs = capture_bs
    runner.max_capture_bs = max(capture_bs)
    runner.graphs = {("default", bs) for bs in capture_bs}
    runner.max_tokens_per_req = verify_width
    return runner


def _context(
    local_bs: int,
    global_bs: list[int],
    *,
    all_decode_or_idle: bool = True,
    verify_width: int = 1,
) -> ForwardContext:
    return ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=local_bs,
        num_extends=0,
        output_layout=ForwardOutputLayout(0, 0, local_bs, verify_width),
        input_num_tokens=local_bs * verify_width,
        forward_mode=ForwardMode.DECODE,
        global_num_tokens=[bs * verify_width for bs in global_bs],
        all_decode_or_idle=all_decode_or_idle,
    )


def test_global_graph_padding_uses_max_dp_batch_for_every_rank():
    runner = _runner(local=False, capture_bs=[1, 2, 4, 8])
    global_bs = [8, 5, 2, 0]

    for local_bs in global_bs:
        ctx = _context(local_bs, global_bs)
        assert runner.can_run(local_bs, ctx)
        assert runner.padded_bs(local_bs, ctx) == 8


@pytest.mark.parametrize("local_bs,expected", [(8, 8), (5, 8), (2, 2), (0, 1)])
@pytest.mark.parametrize("verify_width", [1, 6])
def test_local_graph_padding_rounds_up_each_rank_and_idle_uses_smallest(
    local_bs, expected, verify_width
):
    runner = _runner(local=True, capture_bs=[1, 2, 4, 8], verify_width=verify_width)
    ctx = _context(local_bs, [8, 5, 2, 0], verify_width=verify_width)

    assert runner.can_run(local_bs, ctx)
    assert runner.padded_bs(local_bs, ctx) == expected


def test_mixed_step_and_global_batch_over_ladder_force_the_whole_group_eager():
    runner = _runner(local=True, capture_bs=[1, 2, 4, 8])

    mixed_ctx = _context(2, [8, 5, 2, 0], all_decode_or_idle=False)
    assert not runner.can_run(2, mixed_ctx)

    oversized_ctx = _context(9, [8, 5, 9, 0])
    assert not runner.can_run(9, oversized_ctx)


@pytest.mark.parametrize("disable_padding", [False, True])
def test_idle_respects_the_smallest_explicit_capture_bucket(disable_padding):
    sizes = get_batch_sizes_to_capture(
        DecodeLadderArgs(
            cudagraph_capture_sizes=[4, 8],
            max_num_seqs=32,
            data_parallel_size=4,
            disable_cuda_graph_padding=disable_padding,
            max_cudagraph_capture_size=8,
        )
    )
    runner = _runner(
        local=True, capture_bs=sizes, disable_padding=disable_padding, verify_width=6
    )
    ctx = _context(0, [8, 0, 0, 0], verify_width=6)

    assert sizes == [4, 8]
    assert runner.can_run(0, ctx)
    assert runner.padded_bs(0, ctx) == 4


def test_disable_padding_requires_every_nonzero_peer_graph_to_be_captured():
    runner = _runner(local=True, capture_bs=[1, 2], disable_padding=True)
    global_bs = [4, 2, 0, 0]

    for local_bs in global_bs:
        assert not runner.can_run(local_bs, _context(local_bs, global_bs))


@pytest.mark.parametrize("dp_size", [1, 4])
@pytest.mark.parametrize("disable_padding", [False, True])
def test_all_idle_liveness_uses_smallest_replayable_bucket(dp_size, disable_padding):
    runner = _runner(
        local=False, capture_bs=[1, 2, 4, 8], disable_padding=disable_padding
    )
    runner.dp_size = dp_size
    runner.graphs = {("default", 0), ("default", 4), ("default", 8), ("verify", 2)}
    runner.sampling_backend = None
    ctx = _context(0, [0] * dp_size)
    ctx.liveness_probe = True

    if disable_padding:
        assert not runner.can_run(0, ctx)
        return
    assert runner.can_run(0, ctx)
    assert runner.padded_bs(0, ctx) == 4
    assert ctx.input_num_tokens == 0 and ctx.global_num_tokens == [0] * dp_size
    runner.sampling_backend = SimpleNamespace(
        cuda_graph_replay_variant=lambda width: "verify"
    )
    assert runner.can_run(0, ctx)
    # A peer's last business sampler may differ. Every peer uses the default.
    assert runner.padded_bs(0, ctx) == 4
    runner.graphs.clear()
    assert not runner.can_run(0, ctx)


def test_idle_rank_probing_alongside_work_keeps_collective_shape():
    runner = _runner(local=False, capture_bs=[1, 4, 8])
    ctx = _context(0, [0, 6, 0, 0])
    assert runner.can_run(0, ctx)
    assert runner.padded_bs(0, ctx) == 8


@pytest.mark.parametrize(
    "peer_tokens,disable_padding", [(0, False), (0, True), (6, False)]
)
def test_eager_liveness_completion_submits_scalar_on_execution_stream(
    peer_tokens, disable_padding, monkeypatch
):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    from tokenspeed.runtime.execution.device import DeviceHandle
    from tokenspeed.runtime.execution.model_executor import ModelExecutor

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    stream = torch.cuda.Stream()
    writes = []
    calls = []

    class RecordWrites(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func._schema.is_mutable and isinstance(args[0], torch.Tensor):
                assert torch.cuda.current_stream() == stream
                writes.append(args[0])
            return result

    def forward(ctx, input_ids, **kwargs):
        calls.append((ctx.forward_mode, ctx.input_num_tokens, input_ids.numel()))

    # The test has one GPU. Stand in for its unavailable second NCCL rank.
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )

    participants = (0, 1)
    device_group = object()
    monkeypatch.setattr(
        process_group_manager,
        "get_device_process_group",
        {participants: device_group}.__getitem__,
    )
    reduced = []

    def reduce(value, *, group):
        assert torch.cuda.current_stream() == stream
        assert value.is_cuda and value.numel() == 1
        assert group is device_group
        reduced.append(value.detach().clone())

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    runner = _runner(local=False, capture_bs=[4], disable_padding=disable_padding)
    if not disable_padding:
        runner.graphs.clear()
    runner.sampling_backend = None
    # The mixed round shares an eager phase with the busy peer.
    runner.disable = bool(peer_tokens)
    executor = SimpleNamespace(
        device="cuda",
        device_module=torch.cuda,
        execution_stream=stream,
        default_stream=torch.cuda.current_stream(),
        input_buffers=SimpleNamespace(
            req_pool_indices_buf=torch.zeros(1, device="cuda")
        ),
        runtime_states=SimpleNamespace(valid_cache_lengths=None, vocab_size=8),
        attn_backend=None,
        token_to_kv_pool=None,
        forward_step=runner,
        model_runner=SimpleNamespace(forward=forward),
        _model_input_kwargs=lambda *args: {},
        drafter=None,
    )
    dp = SimpleNamespace(
        global_num_tokens=[0, peer_tokens],
        global_batch_size=[0, int(bool(peer_tokens))],
        global_num_decodes=[0, int(bool(peer_tokens))],
        all_decode_or_idle=True,
        prompt_logprob_ranks=frozenset(),
        liveness_probe=peer_tokens == 0,
        liveness_groups=(participants,),
    )
    handle = DeviceHandle(executor, fence_l2_transfers_before_forward=False)
    with RecordWrites():
        ModelExecutor.execute_idle_forward(executor, dp)
        assert calls == [(ForwardMode.IDLE, 0, 0)]
        assert len(reduced) == int(peer_tokens == 0)
        writes.clear()
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            handle.synchronize_idle_forward()
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        assert stream.query()
    assert calls == [(ForwardMode.IDLE, 0, 0)]
    assert len(reduced) == int(peer_tokens == 0)
    assert len(writes) == 1
    assert writes[0].is_cuda
    assert writes[0].numel() == 1 and writes[0].item() == 1


def test_all_idle_liveness_replay_uses_only_dummy_rows_and_pages():
    from unittest.mock import Mock

    import torch

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.execution.types import DpForwardMetadata
    from tokenspeed.runtime.moe.expert_load_rows import ExpertLoadRowMask

    runner = _runner(local=False, capture_bs=[1, 2, 4, 8])
    runner.dp_size = 1
    runner.world_size = 4
    mapping = Mapping(rank=3, world_size=4, attn_tp_size=4, moe_tp_size=4)
    load_rows = ExpertLoadRowMask(mapping, local_rows=False)
    load_rows.reserve(4, "cpu")
    runner.device = "cpu"
    runner.config = SimpleNamespace(
        spec_algo="DFLASH", max_req_pool_size=9, spec_draft_tree=False
    )
    runner.runtime_states = None
    runner.attn_backend = Mock()
    runner.draft_attn_backend = Mock()
    runner.sampling_backend = SimpleNamespace(
        cuda_graph_replay_variant=lambda width: "verify"
    )
    runner.drafter = Mock(select_layout_before_metadata=False)
    runner.drafter.draft_seq_lens_buf = torch.zeros(8, dtype=torch.int32)
    runner.drafter.prepare_decode_graph_token_layout.side_effect = (
        lambda ctx, actual_bs, padded_bs: padded_bs
    )
    runner.drafter.decode_graph_query_capacities.return_value = (4,)
    runner.drafter.replay_decode_graph.side_effect = (
        lambda graph, **kwargs: graph.replay()
    )
    runner._reported_query_graphs = set()
    runner._graph_debug = False
    runner._expert_load_rows = load_rows
    runner._mega_moe_live_requests = None
    runner.moe_source_rows = ()
    runner.deepep_adapter = Mock()
    replay = Mock()
    # All logical rows of the nonzero TP rank must be masked during replay.
    masks = []
    replay.replay.side_effect = lambda: masks.append(load_rows.rows(4).tolist())
    runner.graphs = {
        ("default", 4): CapturedDecodeGraph(
            graph=replay,
            outputs=(torch.zeros(4), torch.zeros(4), None, None, None),
            state_commit=None,
        )
    }
    tables = {"kv": torch.zeros((4, 1), dtype=torch.int32)}
    runner.placeholder_block_tables = Mock(return_value=tables)
    ib = Mock()
    runner.input_buffers = ib
    ib.req_pool_indices_buf = torch.arange(8)
    ib.seq_lens_buf = torch.full((8,), 10, dtype=torch.int32)
    for name in (
        "extend_prefix_lens_buf",
        "extend_prefix_lens_cpu",
        "extend_seq_lens_buf",
        "extend_seq_lens_cpu",
        "extend_replay_lens_cpu",
        "extend_prompt_lens_cpu",
    ):
        setattr(ib, name, torch.empty(0, dtype=torch.int32))
    executor = SimpleNamespace(
        attn_backend=runner.attn_backend,
        token_to_kv_pool=None,
        input_buffers=ib,
        runtime_states=SimpleNamespace(valid_cache_lengths=None, vocab_size=8),
        device="cpu",
        device_module=torch.cpu,
        default_stream=torch.cpu.current_stream(),
        execution_stream=torch.cpu.Stream(),
        config=SimpleNamespace(output_length=1),
        capturable_grammar=Mock(),
        forward_step=runner,
    )
    metadata = DpForwardMetadata.from_ranks(
        global_num_tokens=[0, 0, 0, 0],
        global_batch_size=[0, 0, 0, 0],
        global_num_extends=[0, 0, 0, 0],
        need_idle_forward=True,
        prompt_logprob_ranks=frozenset(),
        liveness_probe=True,
        # Replay uses captured collectives even when eager has a group to check.
        liveness_groups=((0, 1, 2, 3),),
    )
    ModelExecutor.execute_idle_forward(executor, metadata)
    replay.replay.assert_called_once_with()
    assert masks == [[False] * 4]
    assert load_rows.rows(4).all()
    runner.drafter.replay_decode_graph.assert_called_once_with(replay, bs=0, graph_bs=4)
    ib.fill_dummy_decode_buffers.assert_called_once_with(batch_size=4, total_tokens=4)
    runner.placeholder_block_tables.assert_called_once_with(4)
    for backend in (runner.attn_backend, runner.draft_attn_backend):
        args, kwargs = backend.refresh_decode_metadata.call_args
        assert args[:2] == (4, 0)
        assert args[2].tolist() == [9] * 4
        assert kwargs["block_tables"] is tables
    grammar = executor.capturable_grammar.add_batch.call_args.kwargs
    assert grammar["grammars"] == [None] * 4 and grammar["bs"] == 4
    ctx = runner.drafter.prepare_decode_graph_token_layout.call_args.args[0]
    assert ctx.bs == ctx.input_num_tokens == 0 and ctx.global_num_tokens == [0] * 4


def test_eager_liveness_selects_shared_device_groups_within_participating_ranks():
    from tokenspeed.runtime.distributed.process_group_manager import ProcessGroupManager

    manager = ProcessGroupManager()
    # Distinct device communicators for a dense TP group, attention DP,
    # and their world. Only rank zero's memberships are registered here.
    for ranks in ((0, 2), (0, 1, 2, 3), (0, 1), (0,)):
        manager.register_process_group(
            "nccl", ranks, SimpleNamespace(size=lambda ranks=ranks: len(ranks))
        )
    manager.register_process_group("nccl", (0, 3), SimpleNamespace(size=lambda: 1))
    manager.register_process_group("gloo", (0, 3), object())
    manager.register_process_group("nccl", (0, 3), object(), name="overlap")
    assert manager.liveness_groups((0, 1, 2, 3)) == ((0, 1), (0, 1, 2, 3), (0, 2))
    assert manager.liveness_groups((0, 1)) == ((0, 1),)
    assert manager.liveness_groups((0,)) == ()
