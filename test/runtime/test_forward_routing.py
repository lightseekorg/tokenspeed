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

"""Per-role forward routing: what each engine role does with one round.

The role is a value on ``DeviceHandle``, so these drive the real entry
point (``execute``) rather than a hand-built dispatcher.
"""

from __future__ import annotations

from contextlib import nullcontext
from test.ci_system.ci_register import register_cuda_ci
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_engine.scheduler import (
    AttnKind,
    CacheGroupConfig,
    RequestSpec,
    Scheduler,
    SchedulerConfig,
)

from tokenspeed.runtime.engine.scheduler_utils import cache_ops_from_plan
from tokenspeed.runtime.execution.device import DeviceHandle, DeviceRole
from tokenspeed.runtime.execution.model_executor import ModelExecutor
from tokenspeed.runtime.execution.types import PlannedForward

register_cuda_ci(est_time=5, suite="runtime-1gpu")


def _execute(handle, plan, planned):
    return handle.execute(
        plan,
        planned,
        cache_ops=cache_ops_from_plan(plan, request_admission={}.__getitem__).device,
    )


class _PrefillPeer:
    """A P-role transfer peer (``TransferPeer``, no ``execute``)."""

    mode = "prefill"


class _DecodePeer:
    """A D-role transfer peer; see _PrefillPeer."""

    mode = "decode"

    def __init__(self, trace) -> None:
        self._trace = trace

    def execute(self, op, *, landing_fences, fence_device=None) -> None:
        del op, fence_device
        for fence in landing_fences:
            fence.synchronize()
        self._trace.append("rdma")


def _handle(trace, kv_transfer=None):
    """A real DeviceHandle over a fake executor, built the way startup builds
    it: the role comes from the peer, so the trace is the complete work, in
    order."""

    def execute_forward_op(forward_op, sampling_params_list, **kwargs):
        trace.append(("forward", kwargs["grammar_inputs"], kwargs))
        return SimpleNamespace(sync=lambda: trace.append("sync"))

    return DeviceHandle(
        SimpleNamespace(
            device="cpu",
            execute_forward_op=execute_forward_op,
            # A drafter's pending round, finished before every task but a
            # forward.
            complete_pending_drafting=lambda: trace.append("settle"),
            prepare_remote_cache_slots=lambda rows, *, remote_prefill: trace.append(
                ("slots", rows)
            ),
            reset_remote_prefill_cache_lengths=lambda op: trace.append("seed-lengths"),
        ),
        kv_transfer=kv_transfer,
        fence_l2_transfers_before_forward=False,
    )


def _plan(*, pages_to_zero=(), cache=(), remote_decode=None, remote_prefill=None):
    """A round's ExecutionPlan as execute() reads it: every cache group is
    listed under ``pages_to_zero``, empty or not."""
    return SimpleNamespace(
        pages_to_zero={"kv": list(pages_to_zero), "state": []},
        pages_to_copy_arrays=dict,
        state_folds_arrays=dict,
        cache=list(cache),
        remote_decode=remote_decode,
        remote_prefill=remote_prefill,
        has_peer_fetches=False,
        state_commit_fence=None,
    )


def _planned(*, num_extends=0):
    return PlannedForward(
        forward_op=SimpleNamespace(
            request_ids=["a"],
            request_pool_indices=[3, 4],
            num_extends=lambda: num_extends,
        ),
        sampling_params_list=[object()],
        dp_metadata=None,
        grammar_inputs="GRAMMAR",
        multimodal_context="MM",
        ngram_inputs=None,
        request_history_seeds=None,
        input_logprob_plan=None,
        sampled_top_k=0,
        stop_criteria=(),
        admission_ids=(1,),
    )


def test_plain_engine_forwards_with_the_batch_grammar():
    trace = []
    results = _execute(_handle(trace), _plan(), _planned())

    assert results is not None
    # A forward finishes a pending draft round itself.
    assert trace[0][1] == "GRAMMAR"
    assert trace[0][2]["capture_next_input_ids"] is False
    # The launch does not wait for the results; only the commit does.
    assert "sync" not in trace


def test_decode_node_triggers_the_receive_from_the_plan_stream():
    """D role: the remote prefill rides plan.remote_prefill, handed to the
    peer without waiting like any forward, behind the zeroing fence."""
    trace = []
    handle = _handle(trace, _DecodePeer(trace))
    executor = handle._executor
    executor.execution_stream = object()
    executor.default_stream = SimpleNamespace(
        wait_stream=lambda stream: trace.append(("wait", stream))
    )
    executor.zero_cache_pages = lambda pages, *, stream: trace.append(("zero", stream))
    executor.device_module = SimpleNamespace(
        Event=lambda: SimpleNamespace(
            record=lambda stream: trace.append(("record", stream)),
            synchronize=lambda: trace.append("landing-sync"),
        )
    )
    remote_prefill = SimpleNamespace(request_pool_indices=[3, 4], num_extends=lambda: 1)

    pending = _execute(
        handle, _plan(pages_to_zero=[7], remote_prefill=remote_prefill), None
    )

    # No model output this round, and the whole path ran in order, with the
    # zeroing barrier before the manifest is published.
    assert pending is None
    assert trace == [
        "settle",
        ("zero", executor.default_stream),
        ("wait", executor.execution_stream),
        ("record", executor.default_stream),
        ("slots", [3]),
        "seed-lengths",
        "landing-sync",
        "rdma",
    ]


def test_decode_node_masks_local_batches_with_the_batch_grammar():
    """The matcher was advanced past the prefill node's token when the
    RemotePrefillDoneEvent landed, so decode masks from the right state."""
    trace = []
    pending = _execute(
        _handle(trace, _DecodePeer(trace)), _plan(), _planned(num_extends=0)
    )

    assert pending is not None
    assert trace[0][1] == "GRAMMAR"


def test_prefill_node_does_not_publish_remote_decodes_on_the_forward_thread():
    """P role: completed prompts' remote decodes publish on the control thread
    off the forward queue; DeviceHandle launches only the forward."""
    trace = []
    remote_decode = SimpleNamespace(request_ids=["done"])

    pending = _execute(
        _handle(trace, _PrefillPeer()),
        _plan(remote_decode=remote_decode),
        _planned(num_extends=1),
    )

    assert pending is not None
    assert len(trace) == 1
    assert trace[0][0] == "forward"
    assert trace[0][2]["capture_next_input_ids"] is True


def test_remote_decode_only_plan_is_a_noop_on_the_device():
    """A plan carrying only remote_decode performs no device work."""
    trace = []
    remote_decode = SimpleNamespace(request_ids=["done"])

    result = _execute(
        _handle(trace, _PrefillPeer()), _plan(remote_decode=remote_decode), None
    )

    assert result is None
    assert trace == []


def test_prefill_node_captures_next_input_ids_for_the_bootstrap_payload():
    trace = []
    peer = _PrefillPeer()

    pending = _execute(_handle(trace, peer), _plan(), _planned(num_extends=1))

    assert pending is not None
    assert len(trace) == 1
    assert trace[0][0] == "forward"
    assert trace[0][2]["capture_next_input_ids"] is True


def test_a_failed_transfer_submission_fails_the_plan():
    """The peer's semantic completion arrives through the transfer events,
    so a submission that RAISED produces no event: it raises from the plan's
    ``execute`` instead of being swallowed."""
    trace = []
    peer = _DecodePeer(trace)

    def _boom(op, *, landing_fences, fence_device=None):
        del op, landing_fences, fence_device
        raise RuntimeError("no bootstrap receiver")

    peer.execute = _boom
    handle = _handle(trace, peer)
    executor = handle._executor
    executor.execution_stream = object()
    executor.default_stream = SimpleNamespace(wait_stream=lambda stream: None)
    executor.device_module = SimpleNamespace(
        Event=lambda: SimpleNamespace(
            record=lambda stream: None,
            synchronize=lambda: None,
        )
    )
    remote_prefill = SimpleNamespace(request_pool_indices=[3], num_extends=lambda: 1)
    with pytest.raises(RuntimeError, match="no bootstrap receiver"):
        _execute(
            handle,
            _plan(remote_prefill=remote_prefill),
            None,
        )


def test_role_values_are_the_disaggregation_modes():
    """The enum's values ARE ``server_args.disaggregation_mode``, so the two
    vocabularies cannot drift into a silent mismatch."""
    assert {role.value for role in DeviceRole} == {"null", "prefill", "decode"}


def test_the_attached_peer_fixes_the_role():
    assert _handle([]).role is DeviceRole.PLAIN
    assert _handle([], _PrefillPeer()).role is DeviceRole.PD_PREFILL
    assert _handle([], _DecodePeer([])).role is DeviceRole.PD_DECODE


def test_an_unrecognized_transfer_peer_is_refused():
    """The role is read off the peer at construction, so a peer of the wrong
    type fails at startup rather than at the first transfer."""
    with pytest.raises(TypeError, match="transfer peer"):
        _handle([], SimpleNamespace())


@pytest.mark.parametrize("proposes_on_prefill", [True, False])
def test_prefill_bootstrap_captures_next_input_ids_after_completing_drafter_round(
    proposes_on_prefill,
):
    """Prefill bootstrap completes the drafter round before copying
    ``future_input_map`` and recording the result fence, so KV and bootstrap
    candidates (such as EAGLE-Harness's verify tree) are both covered by
    ``copy_event``."""
    cfg = SchedulerConfig()
    cfg.prefix_granularity = 16
    cfg.max_scheduled_tokens = 16
    cfg.max_batch_size = 4
    cfg.max_resident_requests = 4
    cfg.num_device_pages = 8
    cfg.num_snapshot_pages = 1
    cfg.disable_l2_cache = True
    cfg.cache_groups = [
        CacheGroupConfig(
            group_id="kv",
            block_granularity=16,
            total_pages=8,
            attn_kind=AttnKind.Full,
        )
    ]
    scheduler = Scheduler(cfg)
    req = RequestSpec()
    req.request_id = "r0"
    req.tokens = [1, 2, 3, 4]
    scheduler.submit_requests([req])
    forward_op = scheduler.next_execution_plan().forward[0]
    slot = forward_op.request_pool_indices[0]

    trace: list[str] = []
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.execution.types import StopCriteria

    states = RuntimeStates(3, 128, 128, 3, "cpu")
    states.future_input_map.fill_(-1)
    if proposes_on_prefill:
        states.init_draft_probs(spec_num_tokens=3, reject_threshold=2.0)
    expected_q = torch.nn.functional.one_hot(torch.tensor([22, 33]), 128).float()

    class _Event:
        def record(self) -> None:
            trace.append("record_event")

    class _Drafter:
        def __init__(self):
            self.proposes_on_prefill = proposes_on_prefill

        def prepare_request_state(self, *args) -> None:
            pass

        def on_slots_reset(self, slots) -> None:
            pass

        def prepare_round_sampling(self, *args) -> None:
            pass

        def finish_round(self, ctx, graph_bs) -> None:
            trace.append("finish_round")

        def observe_round_outcomes(self, *args, **kwargs) -> None:
            pass

        def complete_round(self) -> None:
            trace.append("complete_round")
            if proposes_on_prefill:
                states.draft_probs[slot, :-1].copy_(expected_q)
                states.future_input_map[slot] = torch.tensor(
                    [11, 22, 33], dtype=torch.int32
                )
                states.record_draft_samples(
                    req_pool_indices_buf[:1],
                    states.future_input_map[slot : slot + 1, 1:],
                    step=0,
                )
                states.mark_spec_candidates_drafted(req_pool_indices_buf[:1])

    class _ForwardStep:
        draft_overlap = None
        last_graph_bs = None

        def __call__(self, *, settle, **kwargs):
            settle()
            trace.append("forward_step")
            return (
                torch.tensor([7], dtype=torch.int32),
                torch.tensor([1], dtype=torch.int32),
                None,
                None,
                None,
            )

    executor = ModelExecutor.__new__(ModelExecutor)
    executor.device = "cpu"
    executor.device_module = SimpleNamespace(
        stream=lambda _s: nullcontext(),
        Event=_Event,
    )
    executor.execution_stream = SimpleNamespace(wait_stream=lambda _s: None)
    executor.default_stream = SimpleNamespace(query=lambda: True)
    executor.log_step = 0
    executor._d2h_stream = None
    executor._outputs_ready_event = None
    executor._d2h_done_event = None
    executor._gather_decode_ids_in_forward = False
    executor._update_runtime_state_in_forward = False
    executor.config = SimpleNamespace(
        enable_adaptive_verify=False,
        output_length=1,
        query_shard_size=1,
        query_shard_rank=0,
        overlap_schedule_depth=0,
        spec_algo="eagle_harness",
        spec_num_tokens=3,
        grammar_backend="none",
    )
    executor.forward_step = _ForwardStep()
    executor.drafter = _Drafter()
    executor.dspark_context_producer = None
    executor.tree_spec = None
    executor.nan_guard = SimpleNamespace(
        set_batch_size=lambda _bs: None,
        clear_flags=lambda: None,
        flags_device_view=lambda _bs: None,
        reset=lambda _bs: None,
        flags_cpu=None,
    )
    executor.request_ends = torch.zeros(4, dtype=torch.bool)
    executor.token_to_kv_pool = None
    executor.memory_saver_adapter = SimpleNamespace(
        named_region=lambda _name: nullcontext()
    )
    executor._cache_runtime_contract = SimpleNamespace(
        group_specs=(SimpleNamespace(group_id="kv", attn_kind="full"),),
        virtual_block_counts={"kv": 8},
    )
    executor._validate_page_ids = False
    from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding

    class _Backend(CachePoolBinding):
        skips_incomplete_prefill_outputs = False

    executor.attn_backend = _Backend()
    executor.draft_attn_backend = None
    executor.model_runner = SimpleNamespace(
        mapping=SimpleNamespace(requires_forward_coordination=False)
    )
    executor.mm_runtime = SimpleNamespace(
        build_positions_override=lambda **k: None,
    )
    executor.sampling_backend = SimpleNamespace(
        config=SimpleNamespace(synthetic_acceptance_length=None),
        set_prefill_chunks=lambda *a: None,
        prepare_step=lambda **k: None,
        get_packed_output_d2h=lambda *a: None,
        copy_packed_step_outputs_d2h=lambda *a, **k: None,
    )
    executor.runtime_states = states
    req_pool_indices_buf = torch.tensor([slot, 0, 0, 0], dtype=torch.int64)
    executor.input_buffers = SimpleNamespace(
        req_pool_indices_buf=req_pool_indices_buf,
        state_write_req_pool_indices_buf=req_pool_indices_buf,
        input_lengths_buf=torch.tensor([4, 0, 0, 0], dtype=torch.int32),
        input_ids_buf=torch.zeros(16, dtype=torch.int32),
        extend_prefix_lens_buf=torch.zeros(4, dtype=torch.int32),
        extend_prefix_lens_cpu=torch.zeros(4, dtype=torch.int32),
        extend_seq_lens_buf=torch.tensor([4, 0, 0, 0], dtype=torch.int32),
        extend_seq_lens_cpu=torch.tensor([4, 0, 0, 0], dtype=torch.int32),
        extend_replay_lens_cpu=torch.zeros(4, dtype=torch.int32),
        extend_prompt_lens_cpu=torch.tensor([4, 0, 0, 0], dtype=torch.int32),
        extend_state_checkpoint_lens_cpu=torch.zeros(4, dtype=torch.int32),
        fill_input_buffers=lambda *a, **k: None,
        fresh_execution_slots=lambda: torch.empty(0, dtype=torch.int64),
        load_round_inputs=lambda *a, **k: None,
    )
    executor._reset_valid_cache_length = lambda _op: None
    executor._state_group_ids = lambda: ()
    executor._input_logprob_rows = lambda *a: None
    executor._log_dp_sampling_route = lambda *a: None
    executor._update_runtime_state = lambda **k: None
    executor.complete_pending_drafting = lambda: None
    executor.grammar_runtime = None

    result = executor.execute_forward_op(
        forward_op,
        sampling_params_list=[SimpleNamespace()],
        capture_next_input_ids=True,
        ngram_inputs=None,
        request_history_seeds=None,
        input_logprob_plan=None,
        sampled_top_k=0,
        stop_criteria=[StopCriteria((), 20)],
        admission_ids=[1],
    )

    if proposes_on_prefill:
        assert result.next_input_ids.tolist() == [[11, 22, 33]]
        indices, q = result.bootstrap_draft_probs
        assert indices == [0]
        assert torch.equal(q, expected_q.unsqueeze(0))
    else:
        assert result.next_input_ids is None
        assert result.bootstrap_draft_probs is None
        assert result.output_tokens.tolist() == [7]
    assert trace.index("finish_round") < trace.index("complete_round")
    assert trace[-1] == "record_event"
    assert trace.index("complete_round") < len(trace) - 1
