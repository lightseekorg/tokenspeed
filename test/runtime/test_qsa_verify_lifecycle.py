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

"""Check commit order, live acceptance and failure handling after eager or replay.

Exercise execution modes with all consumers, then each optional consumer alone.
The same runner entry also commits ordinary hybrid targets without a Qwen4 root.
A padded replay also marks its filler rows, in MegaMoE's live-request counts and
the expert load row mask, and restores both, even when it fails; the runner arms
the counts only for layouts where every rank stages its whole batch.
"""

import os
import sys
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

# CI registration (AST-parsed, runtime no-op).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution import forward_step, input_buffer
from tokenspeed.runtime.execution.drafter.dummy import DummyDrafter
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.forward_step import (
    CapturedDecodeGraph,
    ForwardStepRunner,
    mega_moe_stages_whole_batches,
)
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (
    HybridLinearAttnBackend,
)
from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (
    Qwen4ExpBackend,
)
from tokenspeed.runtime.moe.expert_load_rows import ExpertLoadRowMask
from tokenspeed.runtime.sampling.backends.base import CUDA_GRAPH_VARIANT_DEFAULT
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter


def _runner(
    *,
    use_graph: bool,
    has_drafter: bool,
    consumers: tuple[str, ...],
    fail_forward: bool,
    packed_query_indptr: tuple[int, ...] | None = None,
):
    events = []
    commits = {"recurrent": [], "ple": [], "qsa": []}
    wrapper = object.__new__(ForwardStepRunner)
    wrapper.moe_source_rows = ()
    wrapper.dp_local_graph = False
    wrapper.runtime_states = None
    wrapper.config = SimpleNamespace(
        spec_algo="MTP", max_req_pool_size=8, spec_draft_tree=False, spec_num_tokens=4
    )
    wrapper.device = "cpu"
    full_backend = object.__new__(AttentionBackend)
    full_backend.device = "cpu"

    def commit_recurrent(accepted_lengths, *, num_extends, accepted_path):
        if num_extends:
            return
        events.append("recurrent")
        commits["recurrent"].append(accepted_lengths.tolist())

    def commit_ple(accepted_lengths):
        events.append("ple")
        commits["ple"].append(accepted_lengths.tolist())

    def commit_qsa(accepted_lengths, *, num_extends):
        events.append("qsa")
        commits["qsa"].append((accepted_lengths.tolist(), num_extends))

    def config(is_draft):
        return SimpleNamespace(
            device="cpu",
            dtype=torch.bfloat16,
            is_draft=is_draft,
            speculative_num_draft_tokens=4,
            component=lambda component_type: SimpleNamespace(
                num_attention_heads=1, num_kv_heads=1, attn_tp_size=1, head_dim=8
            ),
        )

    wrapper.attn_backend = Qwen4ExpBackend(
        config=config(False),
        attention_backend=(
            HybridLinearAttnBackend(
                full_backend,
                SimpleNamespace(
                    commit_state_after_acceptance=commit_recurrent,
                    arm_async_decode_prep=lambda: None,
                    wait_pending_decode_prep=lambda: None,
                ),
                [1, 3],
            )
            if "recurrent" in consumers
            else full_backend
        ),
        ple_backend=(
            SimpleNamespace(
                commit_verified_state=commit_ple,
                arm_async_decode_prep=lambda: None,
                wait_pending_decode_prep=lambda: None,
            )
            if "ple" in consumers
            else None
        ),
        indexer_backend=(
            SimpleNamespace(
                commit_after_mtp_verify=commit_qsa,
                arm_async_decode_prep=lambda: None,
                wait_pending_decode_prep=lambda: None,
            )
            if "qsa" in consumers
            else None
        ),
    )
    draft_backend = Qwen4ExpBackend(
        config=config(True),
        attention_backend=full_backend,
        ple_backend=None,
        indexer_backend=SimpleNamespace(
            commit_after_mtp_verify=lambda *args, **kwargs: events.append("draft_qsa")
        ),
    )
    wrapper.drafter = None
    if has_drafter:
        drafter = object.__new__(DummyDrafter)
        drafter.spec_num_tokens = 4
        drafter.decode_overlap = None
        drafter.attn_backend = draft_backend
        if packed_query_indptr is not None:
            drafter.prepare_decode_graph_token_layout = lambda ctx, **kwargs: (
                packed_query_indptr[-1]
            )
            drafter.mark_packed_verify_rows = lambda mask, *, bs: torch.lt(
                torch.arange(mask.numel(), device=mask.device),
                packed_query_indptr[bs],
                out=mask,
            )
        wrapper.drafter = drafter
    wrapper.max_tokens_per_req = 4
    wrapper.input_buffers = SimpleNamespace(
        req_pool_indices_buf=torch.tensor([2, 3, 0, 0], dtype=torch.int32),
        seq_lens_buf=torch.tensor([10, 10, 1, 1], dtype=torch.int32),
        state_write_req_pool_indices_buf=torch.zeros(4, dtype=torch.int32),
        mark_tails_dirty=lambda **_: None,
    )
    wrapper.token_to_kv_pool = SimpleNamespace(
        arena=SimpleNamespace(cache_group_specs=())
    )
    wrapper._can_use_graph = lambda bs, ctx: use_graph
    wrapper._padded_bs = lambda bs, ctx: 4
    wrapper._prepare_decode_metadata = lambda *args, **kwargs: events.append("metadata")
    wrapper._init_forward_metadata = lambda *args, **kwargs: events.append("metadata")
    wrapper._cuda_graph_key = lambda bs, *, verify_layout: (
        CUDA_GRAPH_VARIANT_DEFAULT,
        bs,
    )
    wrapper._prepare_request_token_history_graph_inputs = lambda **kwargs: None
    wrapper._expert_load_rows = None
    wrapper._mega_moe_live_requests = None
    wrapper._graph_debug = False
    wrapper._reported_query_graphs = set()
    wrapper.deepep_adapter = SimpleNamespace(replay=lambda: None)
    result = (
        torch.arange(16, dtype=torch.int32),
        torch.tensor([3, 1, 99, 99], dtype=torch.int32),
        None,
        None,
        None,
    )

    def execute():
        events.append("execute")
        if fail_forward:
            raise RuntimeError("forward failed")
        return result[0][:8], result[1][:2], None, None, None

    wrapper._forward_func = lambda **kwargs: execute()
    graph_key = (CUDA_GRAPH_VARIANT_DEFAULT, 4)
    wrapper.graphs = {
        graph_key: CapturedDecodeGraph(
            SimpleNamespace(replay=execute), result, state_commit=None
        )
    }
    return wrapper, events, commits


def _run(wrapper, mode, *, bs=2):
    ctx = SimpleNamespace(
        attn_backend=wrapper.attn_backend,
        bs=bs,
        num_extends=1 if mode.is_mixed() else (bs if mode.is_extend() else 0),
        forward_mode=mode,
        global_num_tokens=None,
        all_decode_or_idle=mode.is_decode(),
        capture_hidden_mode=None,
        input_num_tokens=bs * wrapper.max_tokens_per_req,
        output_layout=(
            ForwardOutputLayout(0, 0, bs, wrapper.max_tokens_per_req)
            if mode.is_decode()
            else None
        ),
        query_shard=None,
    )
    empty = torch.empty(0, dtype=torch.int32)
    result = wrapper(
        bs,
        ctx,
        None,
        extend_with_prefix=False,
        extend_prefix_lens=empty,
        extend_prefix_lens_cpu=empty,
        extend_replay_lens_cpu=torch.zeros_like(empty),
        extend_prompt_lens_cpu=empty + empty,
        extend_seq_lens=empty,
        extend_seq_lens_cpu=empty,
        positions=None,
        block_tables={},
        block_tables_cpu={},
        settle=lambda: None,
    )
    assert ctx.bs == bs
    return result


def test_npu_host_length_updates_follow_the_captured_bucket():
    class Graph:
        auto_dispatch_capture = True

        def __init__(self, callbacks):
            self.graph_dispatch_mode = SimpleNamespace(graph_dispatch_records=callbacks)
            self.lengths = []
            self.replays = 0

        def update(self, cpu_update_input):
            self.lengths.append(cpu_update_input[0]["actual_seq_lengths_kv"])

        def replay(self):
            self.replays += 1

    runner, _, _ = _runner(
        use_graph=True, has_drafter=False, consumers=(), fail_forward=False
    )
    runner._padded_bs = lambda bs, ctx: bs
    runner.device = "npu"
    captures = {1: Graph([]), 2: Graph([object()]), 3: Graph(None), 4: Graph([])}
    captures[4].auto_dispatch_capture = False
    outputs = runner.graphs[(CUDA_GRAPH_VARIANT_DEFAULT, 4)].outputs
    for bs, graph in captures.items():
        key = (CUDA_GRAPH_VARIANT_DEFAULT, bs)
        runner.graphs[key] = CapturedDecodeGraph(graph, outputs, state_commit=None)
        for offset in (10, 20):
            lengths = torch.arange(bs) + offset
            if bs == 1:
                # A meta tensor fails if replay tries to materialize CPU lengths.
                lengths = lengths.to("meta")
            runner.input_buffers.seq_lens_buf = lengths
            _run(runner, ForwardMode.DECODE, bs=bs)
        expected = [] if bs == 1 else [list(range(n, n + bs)) for n in (10, 20)]
        assert graph.lengths == expected
        assert graph.replays == 2


@pytest.mark.parametrize(
    "mode,use_graph,has_drafter,consumers,qwen4",
    [
        (ForwardMode.DECODE, False, True, ("recurrent", "ple", "qsa"), True),
        (ForwardMode.DECODE, True, True, ("recurrent", "ple", "qsa"), True),
        (ForwardMode.MIXED, False, True, ("recurrent", "ple", "qsa"), True),
        (ForwardMode.EXTEND, False, True, ("recurrent", "ple", "qsa"), True),
        (ForwardMode.DECODE, False, False, ("recurrent", "ple", "qsa"), True),
        (ForwardMode.DECODE, False, True, ("recurrent",), True),
        (ForwardMode.DECODE, True, True, ("ple",), True),
        (ForwardMode.DECODE, True, True, ("qsa",), True),
        (ForwardMode.DECODE, False, True, (), True),
        (ForwardMode.MIXED, False, True, ("ple",), True),
        (ForwardMode.DECODE, False, True, ("recurrent",), False),
        (ForwardMode.DECODE, True, True, ("recurrent",), False),
        (ForwardMode.MIXED, False, True, ("recurrent",), False),
        (ForwardMode.DECODE, False, True, (), False),
    ],
)
def test_runner_commits_live_acceptance_once_after_execution(
    mode, use_graph, has_drafter, consumers, qwen4
):
    wrapper, events, commits = _runner(
        use_graph=use_graph,
        has_drafter=has_drafter,
        consumers=consumers,
        fail_forward=False,
    )
    if not qwen4:
        wrapper.attn_backend = wrapper.attn_backend.attention_backend
        wrapper.config.spec_algo = "DSPARK"
    _run(wrapper, mode)
    expected_qsa = (
        [([3, 1], int(mode.is_mixed()))]
        if "qsa" in consumers and mode in (ForwardMode.DECODE, ForwardMode.MIXED)
        else []
    )
    assert commits["qsa"] == expected_qsa
    assert events[:2] == ["metadata", "execute"]
    assert "draft_qsa" not in events
    verifies_decode = mode.is_decode()
    expected_commits = []
    for consumer in ("recurrent", "ple"):
        active = verifies_decode and consumer in consumers
        assert commits[consumer] == ([[3, 1]] if active else [])
        if active:
            expected_commits.append(consumer)
    if expected_qsa:
        expected_commits.append("qsa")
    assert events[2:] == expected_commits


@pytest.mark.parametrize("use_graph", [False, True])
def test_failed_execution_does_not_commit_stale_staging(use_graph):
    wrapper, events, commits = _runner(
        use_graph=use_graph,
        has_drafter=True,
        consumers=("recurrent", "ple", "qsa"),
        fail_forward=True,
    )
    with pytest.raises(RuntimeError, match="forward failed"):
        _run(wrapper, ForwardMode.DECODE)
    assert events == ["metadata", "execute"]
    assert commits == {"recurrent": [], "ple": [], "qsa": []}


@pytest.mark.parametrize("has_drafter", [False, True])
@pytest.mark.parametrize("fail_forward", [False, True])
def test_padded_replay_marks_filler_rows_then_restores(fail_forward, has_drafter):
    wrapper, _, _ = _runner(
        use_graph=True,
        has_drafter=has_drafter,
        consumers=(),
        fail_forward=fail_forward,
    )
    live_requests = torch.ones(2, dtype=torch.int32)
    wrapper._mega_moe_live_requests = live_requests
    # One rank's expert load row mask: 4 padded requests of 4 rows each.
    load_rows = ExpertLoadRowMask(Mapping(rank=0, world_size=1), local_rows=False)
    load_rows.reserve(16, "cpu")
    wrapper._expert_load_rows = load_rows
    wrapper.world_size = 1
    seen = []
    graph_key = (CUDA_GRAPH_VARIANT_DEFAULT, 4)
    replay = wrapper.graphs[graph_key].graph.replay

    def recording_replay():
        seen.append((live_requests.tolist(), load_rows.rows(16).tolist()))
        return replay()

    wrapper.graphs[graph_key] = replace(
        wrapper.graphs[graph_key], graph=SimpleNamespace(replay=recording_replay)
    )
    with (
        pytest.raises(RuntimeError, match="forward failed")
        if fail_forward
        else nullcontext()
    ):
        _run(wrapper, ForwardMode.DECODE)
    # MegaMoE routes, and the counters count, the rows of the 2 live of 4
    # padded requests. The replay, even a failed one, restores (1, 1) and the
    # all-live mask, so later eager forwards route and count every row.
    assert seen == [([2, 4], [True] * 8 + [False] * 8)]
    assert live_requests.tolist() == [1, 1]
    assert load_rows.rows(16).tolist() == [True] * 16


@pytest.mark.parametrize("fail_forward", [False, True])
def test_packed_replay_does_not_apply_uniform_request_count_mask(fail_forward):
    wrapper, _, _ = _runner(
        use_graph=True,
        has_drafter=True,
        consumers=(),
        fail_forward=fail_forward,
        packed_query_indptr=(0, 4, 6),
    )
    live_requests = torch.ones(2, dtype=torch.int32)
    wrapper._mega_moe_live_requests = live_requests
    load_rows = ExpertLoadRowMask(Mapping(rank=0, world_size=1), local_rows=False)
    load_rows.reserve(16, "cpu")
    load_rows.mask.zero_()
    load_rows.mark_dirty(16)
    wrapper._expert_load_rows = load_rows
    wrapper.world_size = 1
    seen = []
    graph_key = (CUDA_GRAPH_VARIANT_DEFAULT, 4)
    replay = wrapper.graphs[graph_key].graph.replay

    def recording_replay():
        seen.append((live_requests.tolist(), load_rows.rows(16).tolist()))
        return replay()

    wrapper.graphs[graph_key] = replace(
        wrapper.graphs[graph_key], graph=SimpleNamespace(replay=recording_replay)
    )
    with (
        pytest.raises(RuntimeError, match="forward failed")
        if fail_forward
        else nullcontext()
    ):
        _run(wrapper, ForwardMode.DECODE)
    # Packed rows have unequal query lengths, so a batch-size ratio cannot
    # identify filler requests. Keep MegaMoE's all-live counts; the row mask
    # still marks exactly the packed query rows for expert-load accounting.
    assert seen == [([1, 1], [True] * 6 + [False] * 10)]
    assert live_requests.tolist() == [1, 1]
    assert load_rows.rows(16).tolist() == [True] * 16


@pytest.mark.parametrize("spec_draft_tree", [False, True])
@pytest.mark.parametrize("fail_forward", [False, True])
def test_padded_tree_replay_marks_input_buffer_tails_dirty(
    monkeypatch, spec_draft_tree, fail_forward
):
    """Padded tree replay dirties input tails so steady decode scrubs them."""

    def fake_bulk_pinned(self, *specs):
        return [torch.empty(n, dtype=dtype) for n, dtype in specs]

    def fake_decode_prep(
        positions_ptr,
        seq_lens_out_ptr,
        req_pool_indices,
        valid_cache_lengths,
        uniform_input_length,
        *,
        state_write_req_pool_indices_out=None,
        input_lengths_out=None,
    ):
        starts = valid_cache_lengths[req_pool_indices]
        positions_ptr.copy_(
            (starts[:, None] + torch.arange(uniform_input_length)).flatten()
        )
        seq_lens_out_ptr.copy_(starts + uniform_input_length)

    monkeypatch.setattr(InputBuffers, "_bulk_pinned", fake_bulk_pinned)
    monkeypatch.setattr(input_buffer, "fused_decode_input_prep", fake_decode_prep)

    wrapper, _, _ = _runner(
        use_graph=True,
        has_drafter=False,
        consumers=(),
        fail_forward=fail_forward,
    )
    wrapper.config.spec_draft_tree = spec_draft_tree
    wrapper.sampling_backend = SimpleNamespace(accepted_path=lambda bs, n: None)
    ib = InputBuffers(
        max_bs=4,
        max_num_tokens=16,
        state_write_padding_pool_index=4,
        device="cpu",
    )
    runtime = RuntimeStates(
        req_pool_size=8,
        input_vocab_size=128,
        vocab_size=128,
        output_length=4,
        device="cpu",
    )
    decode_op = SimpleNamespace(
        request_ids=["r0", "r1"],
        request_pool_indices=[2, 3],
        input_lengths=[4, 4],
        decode_input_ids=None,
        execution_slots=[0, 1],
        execution_slot_fresh=[False, False],
        extend_prefix_lens=[],
        prefill_lengths=[],
        extend_replay_lens=[],
        num_extends=lambda: 0,
    )
    # Establish a clean baseline for bs=2, total_tokens=8.
    ib.fill_input_buffers(decode_op, runtime, 8)
    wrapper.input_buffers = ib

    graph_key = (CUDA_GRAPH_VARIANT_DEFAULT, 4)
    replay = wrapper.graphs[graph_key].graph.replay

    def tree_replay():
        # Simulate _compact_accepted_tree shifting padding-row positions.
        ib.positions_buf[8:16].add_(2)
        return replay()

    wrapper.graphs[graph_key] = replace(
        wrapper.graphs[graph_key], graph=SimpleNamespace(replay=tree_replay)
    )
    with (
        pytest.raises(RuntimeError, match="forward failed")
        if fail_forward
        else nullcontext()
    ):
        _run(wrapper, ForwardMode.DECODE)

    # Next steady-size pure-decode step must scrub padding positions when
    # spec_draft_tree is True, and skip the scrub when False.
    ib.fill_input_buffers(decode_op, runtime, 8)
    expected_tail = [0] * 8 if spec_draft_tree else [2] * 8
    assert ib.positions_buf[8:16].tolist() == expected_tail


@pytest.mark.parametrize(
    "tree,use_graph,bs,padded_bs,rows,declared",
    [
        (True, True, 2, 4, 16, [None]),
        (True, True, 2, 4, 8, [2]),
        (True, True, 2, 4, 4, [1]),
        (True, True, 1, 1, 2, [None]),
        (True, True, 1, 1, 1, [1]),
        (False, True, 2, 4, 8, []),
        (True, False, 2, 4, 8, []),
    ],
)
def test_a_tree_verify_replay_declares_its_rows_per_request(
    tree, use_graph, bs, padded_bs, rows, declared
):
    """A replay runs none of the attention backend's Python, so the runner
    declares a tree verify graph's rows per request
    (``tree_verify_query_width`` of the padded batch; ``None``: the window,
    where one request's narrower rows sit). A chain or an eager forward
    (which the backend checks itself) declares none.
    test_gdn_narrow_verify replays such graphs and commits their state."""
    runner, _, _ = _runner(
        use_graph=use_graph, has_drafter=True, consumers=(), fail_forward=False
    )
    widths = []

    class Backend:
        def set_verify_query_width(self, width):
            widths.append(width)

        def wait_pending_decode_prep(self):
            pass

        def commit_state_after_acceptance(
            self, accepted, *, num_extends, accepted_path
        ):
            pass

    runner.attn_backend = Backend()
    runner.config.spec_draft_tree = tree
    runner.sampling_backend = SimpleNamespace(accepted_path=lambda bs, n: None)
    runner._padded_bs = lambda bs, ctx: padded_bs
    runner.drafter.prepare_decode_graph_token_layout = lambda ctx, **kw: rows
    runner.graphs[(CUDA_GRAPH_VARIANT_DEFAULT, padded_bs)] = runner.graphs[
        (CUDA_GRAPH_VARIANT_DEFAULT, 4)
    ]
    _run(runner, ForwardMode.DECODE, bs=bs)
    assert widths == declared


@pytest.mark.parametrize(
    "tree,use_graph,bs,padded_bs,rows,declared",
    [
        (True, True, 2, 4, 16, [None]),
        (True, True, 2, 4, 8, [2]),
        (True, True, 2, 4, 4, [1]),
        (True, True, 1, 1, 2, [None]),
        (True, True, 1, 1, 1, [1]),
        (False, True, 2, 4, 8, []),
        (True, False, 2, 4, 8, []),
    ],
)
def test_a_tree_verify_replay_declares_its_rows_per_request(
    tree, use_graph, bs, padded_bs, rows, declared
):
    """A replay runs none of the attention backend's Python, so the runner
    declares a tree verify graph's rows per request
    (``tree_verify_query_width`` of the padded batch; ``None``: the window,
    where one request's narrower rows sit). A chain or an eager forward
    (which the backend checks itself) declares none.
    test_gdn_narrow_verify replays such graphs and commits their state."""
    runner, _, _ = _runner(
        use_graph=use_graph, has_drafter=True, consumers=(), fail_forward=False
    )
    widths = []

    class Backend:
        def set_verify_query_width(self, width):
            widths.append(width)

        def commit_state_after_acceptance(
            self, accepted, *, num_extends, accepted_path
        ):
            pass

    runner.attn_backend = Backend()
    runner.config.spec_draft_tree = tree
    runner.sampling_backend = SimpleNamespace(accepted_path=lambda bs, n: None)
    runner._padded_bs = lambda bs, ctx: padded_bs
    runner.drafter.prepare_decode_graph_token_layout = lambda ctx, **kw: rows
    runner.graphs[(CUDA_GRAPH_VARIANT_DEFAULT, padded_bs)] = runner.graphs[
        (CUDA_GRAPH_VARIANT_DEFAULT, 4)
    ]
    _run(runner, ForwardMode.DECODE, bs=bs)
    assert widths == declared


@pytest.mark.parametrize(
    "attn_tp_size,moe_ep_size,whole_batches",
    [
        # DeepSeek V4.1 admits MegaMoE with attention TP == MoE TP x EP (the
        # attention all-reduce leaves every rank its group's whole batch) or
        # with attention TP 1 (also Qwen3.5's DP8/TP1/EP8).
        (4, 4, True),
        (8, 8, True),
        (1, 4, True),
        (1, 8, True),
        # Qwen3.5 MegaMoE under DP4/TP2/EP8 and DP2/TP4/EP8 stages
        # reduce-scatter shards with uneven live rows: route every row.
        (2, 8, False),
        (4, 8, False),
    ],
)
def test_whole_batch_layouts_are_attention_tp_1_or_the_moe_size(
    attn_tp_size, moe_ep_size, whole_batches
):
    world_size = max(attn_tp_size, moe_ep_size)
    mapping = Mapping(
        rank=0,
        world_size=world_size,
        attn_tp_size=attn_tp_size,
        attn_dp_size=world_size // attn_tp_size,
        moe_tp_size=1,
        moe_ep_size=moe_ep_size,
    )
    assert (
        mega_moe_stages_whole_batches(
            attention_tp_size=mapping.attn.tp_size,
            moe_tp_ep_size=mapping.moe.tp_ep_size,
        )
        is whole_batches
    )


def _runner_live_pair(monkeypatch, moe_backend, attn_tp_size, moe_ep_size):
    """A CUDA ForwardStepRunner's live-request pair under ``moe_backend``."""
    from tokenspeed.runtime.execution.model_executor import ModelExecutorConfig
    from tokenspeed.runtime.layers.moe import utils as moe_utils

    class Backend:
        def init_cuda_graph_state(self, *args, **kwargs):
            pass

    monkeypatch.setattr(moe_utils, "MOE_BACKEND", moe_backend)
    world_size = max(attn_tp_size, moe_ep_size)
    config = ModelExecutorConfig(
        max_req_pool_size=5,
        output_length=1,
        enforce_eager=False,
        prefix_granularity=128,
        max_num_seqs=32,
        chunked_prefill_size=4096,
        input_vocab_size=32,
        vocab_size=32,
        context_len=4096,
        physical_context_len=4096,
        # The runner creates the pair only on CUDA.
        device="cuda",
        gpu_id=0,
        global_rank=0,
        cudagraph_capture_sizes=[1, 2, 4],
        disable_cuda_graph_padding=False,
        spec_topk=1,
        max_cudagraph_capture_size=4,
        model_is_mrope=False,
        autotune_cache_key=None,
        prefill_only=False,
        full_vocab_top_k=0,
        input_logprob_chunk_tokens=1024,
        decode_only_attention=False,
        prefill_graph_capture_batch_sizes=None,
        enable_adaptive_verify=False,
        enable_dp_local_cuda_graph=False,
        query_shard_size=1,
        query_shard_rank=0,
        enable_memory_saver=False,
        data_parallel_size=world_size // attn_tp_size,
        attention_tp_size=attn_tp_size,
        moe_tp_ep_size=moe_ep_size,
        world_size=world_size,
        acl_graph_memory_policy="discard",
    )
    runner = ForwardStepRunner(
        forward_func=lambda *args, **kwargs: None,
        attn_backend=Backend(),
        token_to_kv_pool=SimpleNamespace(
            arena=SimpleNamespace(cache_group_specs=(), cache_group_page_counts={})
        ),
        input_buffers=object(),
        config=config,
    )
    return runner._mega_moe_live_requests


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "attn_tp_size,moe_ep_size,armed",
    # Whole-batch layouts arm the pair; Qwen3.5's DP4/TP2/EP8 does not.
    [(4, 4, True), (1, 8, True), (2, 8, False)],
)
def test_runner_arms_mega_moe_counts_only_for_whole_batch_layouts(
    monkeypatch, attn_tp_size, moe_ep_size, armed
):
    from tokenspeed_kernel.ops.moe.deep_gemm import mega_moe_live_requests

    from tokenspeed.runtime.layers.moe.utils import MoeBackend

    pair = _runner_live_pair(
        monkeypatch, MoeBackend.MEGA_MOE, attn_tp_size, moe_ep_size
    )
    # Armed, the runner's padded replays write the very pair every MegaMoE
    # staging reads; otherwise it writes none and MegaMoE routes every row.
    expected = mega_moe_live_requests("cuda") if armed else None
    assert pair is expected


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_cdna4,
    reason="Gluon Petit runs on an AMD CDNA4 GPU",
)
@pytest.mark.parametrize(
    "attn_tp_size,moe_ep_size,armed",
    # DeepSeek V4.1 serves Petit at attention DP with TP 1 (DEP4, DEP8).
    [(1, 4, True), (1, 8, True), (2, 8, False)],
)
def test_runner_arms_gluon_petit_live_rows_only_for_whole_batch_layouts(
    monkeypatch, attn_tp_size, moe_ep_size, armed
):
    from tokenspeed_kernel.ops.moe.gluon import gluon_petit_live_requests

    from tokenspeed.runtime.layers.moe.utils import MoeBackend

    pair = _runner_live_pair(
        monkeypatch, MoeBackend.GLUON_PETIT, attn_tp_size, moe_ep_size
    )
    # Armed, a padded decode replay writes the pair every Petit launch reads
    # (its Stage1 dispatch and Combine take num_tokens * live // padded rows),
    # so the replay's filler rows reach no expert.
    expected = (
        gluon_petit_live_requests(torch.device("cuda", torch.cuda.current_device()))
        if armed
        else None
    )
    assert pair is expected
    if armed:
        assert pair.dtype == torch.int32 and pair.tolist() == [1, 1]


@pytest.mark.parametrize("mode", ["chain", "packed", "tree", "overlap", "dependent"])
def test_only_the_recorded_independent_chain_owns_the_state_commit(monkeypatch, mode):
    runner, _, _ = _runner(
        use_graph=True, has_drafter=True, consumers=(), fail_forward=False
    )
    binding = object()
    prepared = []
    forwards = []

    class RecordingBackend(AttentionBackend):
        def __init__(self):
            self._init_pool_binding()

        def refresh_decode_metadata(self, *args, **kwargs):
            pass

        def prepare_graph_state_commit(self, bs):
            prepared.append((bs, len(forwards)))
            return binding

    def forward(*, bs, ctx, sampling_info):
        # The warmup and capture reuse the same context. Snapshot each value.
        forwards.append((forward_step.get_is_capture_mode(), ctx.graph_state_commit))
        return ()

    # Run the real capture loop on CPU without device graphs or a process group.
    class Graph:
        def pool(self):
            return None

    monkeypatch.setattr(forward_step, "global_graph_memory_pool", None)
    monkeypatch.setattr(torch.cpu, "CUDAGraph", Graph, raising=False)
    monkeypatch.setattr(torch.cuda, "graph", lambda *a, **kw: nullcontext())
    runner.device_module = torch.cpu
    runner.stream = torch.cpu.Stream()
    runner.memory_saver_adapter = TorchMemorySaverAdapter.create(False, device="cpu")
    runner._capture_barrier = lambda: None
    runner.deepep_adapter = forward_step.DeepEPCudaGraphRunnerAdapter()
    runner.dp_size = 1
    runner.vocab_size = 32
    runner.grammar_backend = "none"
    runner.capturable_grammar = runner.eager_grammar_buffers = None
    runner.draft_attn_backend = runner.sampling_backend = None
    runner._placeholder_tables = {}
    runner.attn_backend = RecordingBackend()
    runner._forward_func = forward
    runner.config.spec_draft_tree = mode == "tree"
    runner.draft_overlap = (
        SimpleNamespace(capture=nullcontext) if mode == "overlap" else None
    )
    runner.drafter.supports_concurrent_state_commit = mode != "dependent"
    if mode == "packed":
        runner.drafter.decode_graph_query_capacities = lambda bs: (bs * 3,)
        runner.drafter.prepare_decode_graph_token_capture_layout = lambda **kw: None

    (plan,) = runner._cuda_graph_capture_plans(bs=2)
    recorded = runner._capture_one(plan, observer=nullcontext())

    expected = binding if mode == "chain" else None
    assert prepared == ([(plan.bs, 1)] if mode == "chain" else [])
    assert forwards == [(False, None), (True, expected)]
    assert recorded.state_commit is expected


def _runner_with_graph_commit():
    runner, _, commits = _runner(
        use_graph=True, has_drafter=True, consumers=("recurrent",), fail_forward=False
    )
    runner.attn_backend = runner.attn_backend.attention_backend
    key = (CUDA_GRAPH_VARIANT_DEFAULT, 4)
    serial = runner.graphs[key]
    lengths = torch.tensor([0, 2, 99, 99], dtype=torch.int32)
    writes = commits["recurrent"]

    class Binding:
        stale = False

        def prepare_replay(self):
            if self.stale:
                raise RuntimeError("stale pages")

    class Graph:
        fail_after_write = False

        def replay(self):
            writes.append(lengths[:2].tolist())
            if self.fail_after_write:
                raise RuntimeError("failed after publication")

    recorded = CapturedDecodeGraph(
        Graph(),
        (serial.outputs[0], lengths, *serial.outputs[2:]),
        state_commit=Binding(),
    )
    runner.graphs[key] = recorded
    runner.graphs[(f"{CUDA_GRAPH_VARIANT_DEFAULT}:query6", 4)] = serial
    # Use the runner's own query layout selection for the two same-size graphs.
    del runner._cuda_graph_key
    runner.sampling_backend = None
    return runner, recorded, writes


def test_profile_and_metrics_follow_the_replayed_decode_graph():
    from prometheus_client import CollectorRegistry

    from tokenspeed.runtime.execution.device import DeviceHandle
    from tokenspeed.runtime.execution.types import PlannedForward
    from tokenspeed.runtime.metrics.collector import DecodeGraphMetrics

    runner, recorded, _ = _runner_with_graph_commit()
    capacities = iter((16, 16, 6, 16))
    runner.drafter.prepare_decode_graph_token_layout = lambda *a, **kw: next(capacities)

    class CPUExecutor:
        device = "cpu"
        forward_step = runner

        def execute_forward_op(self, op, *args, **kwargs):
            if not sum(op.input_lengths):  # Fully cached prefill skips the step.
                return
            return _run(self.forward_step, ForwardMode.DECODE)

    executor = CPUExecutor()
    handle = DeviceHandle(executor, fence_l2_transfers_before_forward=False)
    batch = SimpleNamespace(
        num_extends=lambda: 0,
        request_ids=["a", "b"],
        input_lengths=[1, 1],
        prefill_lengths=[],
        extend_prefix_lens=[],
    )
    plan = PlannedForward(batch, (1, 2), [], None, None, None, None, None, None, 0, ())
    handle._launch_forward(plan)  # startup
    registry = CollectorRegistry()
    handle.attach_decode_graph_metrics(
        DecodeGraphMetrics(model_name="test", app_key="", dp_rank=1, registry=registry)
    )
    labels = dict(model_name="test", app_key="", dp_rank="1", padded_bs="4")

    def replays(variant):
        return registry.get_sample_value(
            "tokenspeed:decode_graph_replays_total", dict(labels, variant=variant)
        )

    assert replays("default") == replays("default:query6") == 0
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        handle._launch_forward(plan)
        handle._launch_forward(plan)
        recorded.graph.fail_after_write = True
        with pytest.raises(RuntimeError, match="failed after publication"):
            handle._launch_forward(plan)
        runner._can_use_graph = lambda bs, ctx: False
        handle._launch_forward(plan)  # eager after a replay must not reuse its key
    executor.forward_step, _, _ = _runner_with_graph_commit()
    handle._launch_forward(plan)  # same bucket after recapture, profiler off
    cached = SimpleNamespace(num_extends=lambda: 2, input_lengths=[0, 0])
    handle._launch_forward(replace(plan, forward_op=cached))

    markers = [
        e for e in profile.events() if e.name.startswith("tokenspeed.decode_graph.v1:")
    ]
    assert [e.name for e in markers] == [
        "tokenspeed.decode_graph.v1:padded_bs=4,variant=default",
        "tokenspeed.decode_graph.v1:padded_bs=4,variant=default:query6",
    ]
    assert all(e.cpu_parent.name.startswith("tokenspeed.forward.v1:") for e in markers)
    assert replays("default") == 2
    assert replays("default:query6") == 1


def test_startup_profile_cannot_bypass_state_commit_preparation():
    runner, _, writes = _runner_with_graph_commit()

    def profile(query_tokens):
        return runner.decode_graph_for_profile(
            bs=4, query_tokens=query_tokens, variant=CUDA_GRAPH_VARIANT_DEFAULT
        )

    assert profile(16) is None
    serial = profile(6)
    assert serial is not None
    serial.replay()
    assert writes == []


def test_state_commit_belongs_to_the_selected_graph():
    runner, _, writes = _runner_with_graph_commit()
    states = runner.runtime_states = RuntimeStates(8, 32, 32, 4, device="cpu")
    slots = runner.input_buffers.req_pool_indices_buf[:2]

    # Serial publication consumes the frontier prepared for this round.
    # A graph-owned round must not leave a pending acceptance behind.
    class SerialState:
        def __init__(self):
            self.pending = None
            self.published = []

        def arm_async_decode_prep(self):
            pass

        def wait_pending_decode_prep(self):
            pass

        def prepare_recurrent_state_acceptance(self, stopped, frontier, *, allow_defer):
            assert self.pending is None
            self.pending = frontier[slots]

        def commit_state_after_acceptance(
            self, accepted, *, num_extends, accepted_path
        ):
            assert self.pending is not None
            self.published.append((self.pending + accepted).tolist())
            writes.append(accepted.tolist())
            self.pending = None

    serial = runner.attn_backend.linear_attn_backend = SerialState()
    capacities = iter((16, 6, 16))
    runner.drafter.prepare_decode_graph_token_layout = lambda *a, **kw: next(capacities)
    expected = [[0, 2], [3, 1], [0, 2], [3, 1]]
    for step, counts in enumerate(expected):
        if step == len(expected) - 1:
            runner._can_use_graph = lambda bs, ctx: False
        accepted = _run(runner, ForwardMode.DECODE)[1]
        assert accepted.tolist() == counts
        assert serial.pending is None
        states.valid_cache_lengths[slots] += accepted
    assert writes == expected
    assert serial.published == [[3, 3], [6, 6]]


@pytest.mark.parametrize("stale", [True, False])
def test_graph_commit_failure_never_retries_or_suppresses_next_eager(stale):
    runner, recorded, writes = _runner_with_graph_commit()
    recorded.state_commit.stale = stale
    recorded.graph.fail_after_write = True
    message = "stale pages" if stale else "failed after publication"
    with pytest.raises(RuntimeError, match=message):
        _run(runner, ForwardMode.DECODE)
    expected = [] if stale else [[0, 2]]
    assert writes == expected

    runner._can_use_graph = lambda bs, ctx: False
    _run(runner, ForwardMode.DECODE)
    assert writes == [*expected, [3, 1]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
