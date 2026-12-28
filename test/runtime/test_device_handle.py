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

"""The cross-plane contract, at the places that can break it.

Two halves, both stated in the capture contract of ``execution/device.py``.
What a launched forward reads is frozen; and the device side is not
reachable from the control plane at all, because the data plane holds a
``DeviceHandle`` rather than the executor behind it.

The first half is easy to lose in specific spots, so each gets a test: the
PD completion path (device writes issued straight from an event handler)
and the multimodal gather (a live request struct captured by reference).

The second half is exercised the way the forward thread experiences it: the
tests build a real ``DeviceHandle`` over a stub executor and drive its
operations, asserting the work that reaches the device side, in order, and
the facts that come back.
"""

from __future__ import annotations

import functools
import json
import os
import threading
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.cache_pool_test_utils import make_mha_pool_for_groups
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from tokenspeed_engine.scheduler import (
    AttnKind,
    CacheGroupConfig,
    ExecutionEvent,
    ForwardEvent,
    RequestSpec,
    Scheduler,
    SchedulerConfig,
)
from transformers import PretrainedConfig

from tokenspeed.runtime.cache.transfer.ops import (
    HostTier,
    RestoreOp,
    SnapshotOp,
)
from tokenspeed.runtime.distributed.comm_backend.registry import (
    comm_lifecycle_owners,
    register_comm_lifecycle_owner,
    unregister_comm_lifecycle_owner,
)
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.engine import scheduler_utils as scheduler_utils_module
from tokenspeed.runtime.engine.scheduler_utils import cache_ops_from_plan
from tokenspeed.runtime.execution.device import DeviceHandle, EncoderModelFacts
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.types import PlannedForward
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec
from tokenspeed.runtime.multimodal.inputs import (
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
    multimodal_context_for_forward,
)
from tokenspeed.runtime.pd.host_peer import build_host_peer  # noqa: E402

register_cuda_ci(est_time=20, suite="runtime-2gpu", exclusive_group="process-groups")


def _execute(handle, plan, planned):
    return handle.execute(
        plan,
        planned,
        cache_ops=cache_ops_from_plan(
            plan, request_admission={f"r{i}": i for i in range(1, 10)}.__getitem__
        ).device,
    )


@pytest.mark.parametrize(
    "algorithm,has_draft,prefill_only,reserve,warmup_fails,expected_rewarm",
    [
        ("DFLASH", True, False, True, False, True),
        ("DFLASH", True, False, True, True, True),
        ("DFLASH", True, True, True, False, False),
        ("EAGLE3", True, False, True, False, False),
        (None, False, False, True, False, False),
        ("DFLASH", True, False, False, False, False),
    ],
)
# Only a checkpoint with the DSA padded-replay contract runs the aggregated plan check.
@pytest.mark.parametrize("declares_padded_replay", [True, False])
def test_dflash_rebound_stream_is_eagerly_warmed_before_final_capture(
    monkeypatch,
    algorithm,
    has_draft,
    prefill_only,
    reserve,
    warmup_fails,
    expected_rewarm,
    declares_padded_replay,
):
    """Drive real startup/rebind with CPU pools; substitute weights/device work."""
    from tokenspeed.runtime.engine import scheduler_utils
    from tokenspeed.runtime.execution import (
        cudagraph_memory,
        device,
        factory,
        prefill_graph,
    )
    from tokenspeed.runtime.layers.attention import registry

    events = []

    class FinalCapture(Exception):
        pass

    class WarmupFailure(Exception):
        pass

    class Executor:
        attn_backend = draft_attn_backend = None
        # Read by Kimi-K3.1's aggregated plan agreement, faked out below.
        prefill_graph = None

        def __init__(self, token_to_kv_pool):
            self.config = SimpleNamespace(prefill_only=prefill_only)
            self.forward_step = self
            self.generation = 0
            self.token_to_kv_pool = token_to_kv_pool

        def warmup_decode_path(self, *, batch_sizes, graph_phase):
            events.append(("warmup", self.generation, batch_sizes, graph_phase))
            if self.generation:
                assert not torch.is_grad_enabled()
            if self.generation and warmup_fails:
                raise WarmupFailure("rebound initialization failed")

        def autotune(self, *, keep_loaded_tactics):
            assert not keep_loaded_tactics
            events.append(("autotune", self.generation))
            if has_draft and not prefill_only:
                # Two requests, so the rebound DFlash warm-up stays distinct.
                self.warmup_decode_path(batch_sizes=(2,), graph_phase=False)

        def warm_kernels(self):
            events.append(("warm_kernels", self.generation))
            if has_draft and not prefill_only:
                # ModelExecutor._warm_kernels runs its forwards under no_grad.
                with torch.no_grad():
                    self.warmup_decode_path(batch_sizes=(2,), graph_phase=False)

        def release_graphs(self):
            events.append(("release", self.generation))

        def set_cache_pool(self, target, draft):
            self.token_to_kv_pool = target
            self.generation += 1
            events.append(("rebind", self.generation, target, draft))

        def capture_graphs(self, *, entries, observer, prefill_archive=None):
            events.append(("capture", self.generation, entries))
            if entries is None:
                raise FinalCapture

    model = SimpleNamespace(
        model=torch.nn.Module(),
        drafter_impl=None,
        prepare_multimodal_runtime=lambda: None,
        prepare_communication_runtime=lambda count: None,
        lamport_two_shot_capacities=lambda max_decode_tokens: {},
    )
    pools = []
    group = CacheGroupSpec(
        group_id="full_attention",
        attn_kind="full_history",
        rows_per_page=16,
        entry_stride_tokens=1,
        replayable=False,
    )

    def build(*args, **kwargs):
        pool = make_mha_pool_for_groups((group,), device="cpu")
        pools.append(pool)
        return SimpleNamespace(
            # The scheduler's group configs read which groups defer decode state.
            attn_backend=SimpleNamespace(deferred_decode_state_groups=frozenset),
            draft_attn_backend=None,
            token_to_kv_pool=pool,
            draft_token_to_kv_pool=f"draft{len(pools)}",
            profiled_cache_bytes=4096,
        )

    def probe(executor, args, gpu_id, *, startup_resident_bytes):
        executor.capture_graphs(entries=5, observer=None)
        return 4096

    monkeypatch.setattr(
        factory,
        "create_model_runner",
        lambda *args: (model, model if has_draft else None),
    )
    monkeypatch.setattr(
        factory,
        "create_model_executor",
        lambda **kwargs: Executor(kwargs["token_to_kv_pool"]),
    )
    monkeypatch.setattr(
        factory,
        "ModelExecutorConfig",
        SimpleNamespace(from_server_args=lambda **kwargs: None),
    )
    monkeypatch.setattr(registry, "create_attn_components", build)
    monkeypatch.setattr(cudagraph_memory, "probe_cudagraph_memory", probe)
    # The aggregated role checks the prefill plan too: eager DSA breaks run collectives.
    monkeypatch.setattr(
        prefill_graph,
        "check_rank_uniform_prefill_plan",
        lambda owner, server_args, prefill_archive: events.append(("plan-check",)),
    )
    monkeypatch.setattr(device, "probe_arena_floor", lambda *args, **kwargs: 1)
    monkeypatch.setattr(
        device,
        "current_platform",
        lambda: SimpleNamespace(
            is_nvidia=False,
            is_amd=True,
            is_cdna4=False,
            restore_stack_limit=nullcontext,
        ),
    )
    monkeypatch.setattr(
        scheduler_utils,
        "scheduler_cache_geometry_from_pool",
        lambda pool: SimpleNamespace(prefix_granularity=1),
    )
    monkeypatch.setattr(scheduler_utils, "pool_to_cache_groups", lambda pool: [])
    # No Host cache: the boot builds its executor, if any, before the capture.
    monkeypatch.setattr(
        device,
        "_retraction_pool_request",
        lambda *args, **kwargs: SimpleNamespace(disabled=True),
    )
    args = SimpleNamespace(
        disaggregation_mode="null",
        mapping=Mapping(rank=0, world_size=1),
        # Read by the EPD receive pool sizing (#2714): no external encoder here.
        enable_external_encoder=False,
        # Read by communication.prepare: no quantized prefill all-reduce here.
        allreduce_quantization="none",
        chunked_prefill_size=8192,
        attention_backend=None,
        drafter_attention_backend=None,
        disable_cudagraph_memory_reserve=not reserve,
        enforce_eager=False,
        enable_memory_saver=False,
        enable_kvstore=False,
        # Read where the Host cache executor is built: no Host tier and no
        # shared L2 pool here.
        has_host_tier=False,
        shared_l2_config=None,
        spec_context_pad=0,
        device="cuda",
        speculative_algorithm=algorithm,
    )
    failure = WarmupFailure if warmup_fails else FinalCapture
    with pytest.raises(failure):
        device.build_device_side(
            server_args=args,
            model_config=SimpleNamespace(
                dtype=torch.bfloat16,
                context_len=4096,
                is_multimodal_active=False,
                dsa_padded_prefill_replay=declares_padded_replay,
            ),
            draft_model_config=None,
            gpu_id=0,
            global_rank=0,
            attn_tp_rank=0,
            min_per_gpu_mem=0,
            overlap_schedule_depth=0,
            decode_input_tokens=16,
            max_batch_size=16,
            max_resident_requests=16,
            kv_transfer_builder=functools.partial(build_host_peer, outbox=None),
            peer_outbox=None,
            shared_l2_handle=None,
            host_l2_allocator=None,
        )
    # Once, before tuning and capture, only where the checkpoint declares the contract.
    assert events.count(("plan-check",)) == int(declares_padded_replay)
    if declares_padded_replay:
        assert events[0] == ("plan-check",)
    rebound_warmup = ("warmup", 1, (1,), False)
    assert (rebound_warmup in events) == expected_rewarm
    if reserve:
        probe_index = events.index(("capture", 0, 5))
        rebind_index = events.index(("rebind", 1, pools[1], "draft2"))
        assert probe_index < rebind_index
        if has_draft and not prefill_only:
            assert events.index(("warmup", 0, (2,), False)) < probe_index
        if expected_rewarm:
            assert rebind_index < events.index(rebound_warmup)
        if warmup_fails:
            assert ("capture", 1, None) not in events
        else:
            assert events[-1] == ("capture", 1, None)
            # The probe boot tunes; kernels warm again, tuning nothing, on the
            # final pools after the rebind and before the serving capture.
            warms = [e for e in events if e[0] in ("autotune", "warm_kernels")]
            assert warms == [("autotune", 0), ("warm_kernels", 1)]
            assert rebind_index < events.index(("warm_kernels", 1))
    else:
        assert events[-1] == ("capture", 0, None)
        warms = [e for e in events if e[0] in ("autotune", "warm_kernels")]
        assert warms == [("autotune", 0)]


def _peer():
    """A P-role transfer peer the handle will recognize by type (no execute())."""

    class _Peer:
        mode = "prefill"

    return _Peer()


def _handle(trace, *, fence_l2_transfers_before_forward, **kwargs):
    return DeviceHandle(
        SimpleNamespace(
            device="cpu",
            execute_forward_op=lambda *a, **k: trace.append("forward"),
            complete_pending_drafting=lambda: None,
            execution_stream="execution-stream",
            # Named in the submissions; the handle's own waits on it land in
            # the trace.
            default_stream=SimpleNamespace(
                wait_stream=lambda stream: trace.append(("default waits", stream))
            ),
            write_remote_spec_candidate_ids=lambda idx, ids, probs: trace.append(
                ("candidates", idx, list(ids), probs)
            ),
            mark_remote_cache_ready=lambda slot: trace.append(("ready", slot)),
            attn_backend=SimpleNamespace(
                fold_deferred_state=lambda folds, *, stream: trace.append(
                    (
                        "fold",
                        {group: pairs.tolist() for group, pairs in folds.items()},
                        stream,
                    )
                )
            ),
        ),
        fence_l2_transfers_before_forward=fence_l2_transfers_before_forward,
        **kwargs,
    )


def _plan(
    *,
    pages_to_zero=(),
    pages_to_copy=None,
    cache=(),
    remote_decode=None,
    remote_prefill=None,
    has_peer_fetches=False,
    state_commit_fence=None,
    state_folds=None,
):
    """A round's ExecutionPlan as ``execute`` reads it — every field the real
    plan exposes, so a fake cannot hide a renamed one. ``pages_to_zero`` is
    the real plan's shape: every cache group listed, empty or not, with the
    given pages under ``"kv"``. ``pages_to_copy`` and ``state_folds`` are the
    ``*_arrays()`` views: int32 arrays per group id, read-only as the
    binding's are, ``[n, 2]`` (source, destination) copies and ``[n, 2]``
    (page, execution slot) folds."""

    def arrays(rows_by_group, width):
        out = {}
        for group_id, rows in (rows_by_group or {}).items():
            view = np.asarray(rows, dtype=np.int32).reshape(-1, width)
            view.setflags(write=False)
            out[group_id] = view
        return out

    copies = arrays(pages_to_copy, 2)
    folds = arrays(state_folds, 2)
    return SimpleNamespace(
        pages_to_zero={"kv": list(pages_to_zero), "state": []},
        pages_to_copy_arrays=lambda: copies,
        state_folds_arrays=lambda: folds,
        cache=list(cache),
        remote_decode=remote_decode,
        remote_prefill=remote_prefill,
        has_peer_fetches=has_peer_fetches,
        state_commit_fence=state_commit_fence,
    )


@pytest.mark.parametrize("poller", [False, True])
def test_explicit_empty_retirement_waits_for_device_completion(poller):
    from unittest.mock import Mock

    """No recurrent slots still leaves real queued device work to fence."""

    class _Event:
        ready = False

        def record(self, stream):
            pass

        def query(self):
            return self.ready

    event = _Event()

    class _DeviceModule:
        @staticmethod
        def Event():
            return event

        @staticmethod
        def stream(stream):
            return nullcontext()

    class _Executor:
        device = "cpu"
        device_module = _DeviceModule()
        execution_stream = object()

        def complete_pending_drafting(self):
            pass

    # A CPU test substitutes only the unavailable device event and stream.
    handle = DeviceHandle(_Executor(), fence_l2_transfers_before_forward=False)
    if poller:
        emitter = Mock()
        emitter.completed_replay_retirement.return_value = 0
        handle._signal_emitter = emitter
    handle.execute(_plan(), None, cache_ops=(), retirement_id=7)
    if poller:
        emitter.emit_replay_retirement.assert_called_once_with(
            7, stream=handle._executor.execution_stream
        )

    assert handle.poll_replay_retirement() == 0
    event.ready = True
    assert handle.poll_replay_retirement() == 7


class _WriteBackOp:
    """The wire face of ``Cache.WriteBackOp`` (no Python constructor), passed
    through to the executor as one batch."""

    def __init__(self, label) -> None:
        self.label = label
        self.op_ids = [1]

    def __repr__(self) -> str:
        return f"WriteBackOp({self.label!r})"


class _LoadBackOp(_WriteBackOp):
    def __repr__(self) -> str:
        return f"LoadBackOp({self.label!r})"


class _SnapshotBatch:
    """The wire face of ``Cache.SnapshotOp``: ``rows`` is
    ``[(op_id, request_pool_index, snapshot_slot)]``, one per victim, each with
    one tail row of group 0."""

    def __init__(self, rows) -> None:
        self.op_ids = [op_id for op_id, _, _ in rows]
        self.request_ids = [f"r{op_id}" for op_id, _, _ in rows]
        self.request_pool_indices = [slot for _, slot, _ in rows]
        self.snapshot_slots = [blob for _, _, blob in rows]
        self.group_ids = [[0] for _ in rows]
        self.src_pages = [[2] for _ in rows]
        self.dst_pages = [[3] for _ in rows]


class _RestoreBatch:
    """The wire face of ``Cache.RestoreOp``; not a ``_SnapshotBatch`` subclass,
    as the adapter dispatches on the type."""

    def __init__(self, rows) -> None:
        store = _SnapshotBatch(rows)
        self.op_ids = store.op_ids
        self.request_ids = store.request_ids
        self.request_pool_indices = store.request_pool_indices
        self.snapshot_slots = store.snapshot_slots
        self.group_ids = store.group_ids
        self.src_pages = store.src_pages
        self.dst_pages = store.dst_pages
        self.content_hashes = [[""] for _ in rows]
        self.page_offsets = [[0] for _ in rows]
        self.source_tiers = [[int(HostTier.SNAPSHOT_POOL)] for _ in rows]


@pytest.fixture()
def wire_ops(monkeypatch):
    """Dispatch the plan adapter on the fakes above instead of the bindings."""
    monkeypatch.setattr(
        scheduler_utils_module,
        "Cache",
        SimpleNamespace(
            WriteBackOp=_WriteBackOp,
            LoadBackOp=_LoadBackOp,
            SnapshotOp=_SnapshotBatch,
            RestoreOp=_RestoreBatch,
            StorageQueryOp=scheduler_utils_module.Cache.StorageQueryOp,
            StorageGetOp=scheduler_utils_module.Cache.StorageGetOp,
            StoragePutOp=scheduler_utils_module.Cache.StoragePutOp,
            StorageCancelOp=scheduler_utils_module.Cache.StorageCancelOp,
        ),
    )


def _planned(*, num_extends, label=None):
    """A round whose op carries only what routing reads."""
    return PlannedForward(
        forward_op=SimpleNamespace(
            label=label,
            request_ids=["a"],
            request_pool_indices=[0],
            num_extends=lambda: num_extends,
        ),
        sampling_params_list=[],
        dp_metadata=None,
        grammar_inputs=None,
        multimodal_context=None,
        ngram_inputs=None,
        request_history_seeds=None,
        input_logprob_plan=None,
        sampled_top_k=0,
        stop_criteria=(),
        admission_ids=(1,),
    )


def _profile_batch(mode):
    """Real immutable scheduler batches, including a resumed prefill chunk."""
    config = SchedulerConfig()
    config.prefix_granularity = 16
    config.max_scheduled_tokens = 8
    config.max_batch_size = 4
    config.max_resident_requests = 4
    config.num_device_pages = 64
    config.num_snapshot_pages = 1
    config.enable_mixed_prefill_decode = True
    config.cache_groups = [
        CacheGroupConfig(
            group_id="full_attention",
            block_granularity=16,
            total_pages=64,
            attn_kind=AttnKind.Full,
        )
    ]
    scheduler = Scheduler(config)
    request = RequestSpec()
    request.request_id = 'old-"雪'
    request.tokens = list(range(12 if mode == ForwardMode.EXTEND else 3))
    scheduler.submit_requests([request])
    scheduler.next_execution_plan()
    batch = scheduler.next_execution_plan().forward[0]
    if mode != ForwardMode.MIXED:
        return batch
    event = ForwardEvent.ExtendResult()
    event.request_id = request.request_id
    event.tokens = [99]
    scheduler.advance(ExecutionEvent().add_event(event))
    request = RequestSpec()
    request.request_id = "new-\\request"
    request.tokens = list(range(20))
    scheduler.submit_requests([request])
    return scheduler.next_execution_plan().forward[0]


@pytest.mark.parametrize(
    "mode", [ForwardMode.EXTEND, ForwardMode.DECODE, ForwardMode.MIXED]
)
def test_forward_profile_range_preserves_real_batch_metadata_and_result(mode):
    batch = _profile_batch(mode)
    result = object()

    def cpu_forward(op, sampling_params, **kwargs):
        assert op is batch
        assert kwargs["capture_next_input_ids"]
        with torch.profiler.record_function("cpu_model_work"):
            torch.ones(2, device="cpu").add_(1)
        return result

    handle = DeviceHandle(
        SimpleNamespace(device="cpu", execute_forward_op=cpu_forward),
        fence_l2_transfers_before_forward=False,
    )
    planned = replace(_planned(num_extends=batch.num_extends()), forward_op=batch)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profiler:
        assert handle._launch_forward(planned, capture_next_input_ids=True) is result
    ranges = [
        event
        for event in profiler.events()
        if event.name.startswith("tokenspeed.forward.v1:")
    ]
    assert len(ranges) == 1
    metadata = json.loads(ranges[0].name.removeprefix("tokenspeed.forward.v1:"))
    assert metadata == {
        "mode": mode.name,
        "num_extends": batch.num_extends(),
        "request_ids": batch.request_ids,
        "input_lengths": batch.input_lengths,
        "prefill_lengths": batch.prefill_lengths,
        "extend_prefix_lens": batch.extend_prefix_lens,
    }
    if mode == ForwardMode.EXTEND:
        assert metadata["extend_prefix_lens"] == [8]
        assert metadata["input_lengths"] == [4]
        assert metadata["prefill_lengths"] == [12]
    elif mode == ForwardMode.DECODE:
        assert metadata["extend_prefix_lens"] == []
        assert metadata["input_lengths"] == [1]
    else:
        assert metadata["request_ids"] == ["new-\\request", 'old-"雪']
        assert metadata["input_lengths"] == [7, 1]
    inner = next(event for event in profiler.events() if event.name == "cpu_model_work")
    assert inner.thread == ranges[0].thread
    assert inner.time_range.start >= ranges[0].time_range.start
    assert inner.time_range.end <= ranges[0].time_range.end


def test_profile_range_closes_and_propagates_original_forward_exception():
    batch = _profile_batch(ForwardMode.EXTEND)
    failure = RuntimeError("original forward failure")

    def cpu_forward(*args, **kwargs):
        raise failure

    handle = DeviceHandle(
        SimpleNamespace(device="cpu", execute_forward_op=cpu_forward),
        fence_l2_transfers_before_forward=False,
    )
    planned = replace(_planned(num_extends=1), forward_op=batch)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profiler:
        with pytest.raises(RuntimeError) as raised:
            handle._launch_forward(planned)
        assert raised.value is failure
        with torch.profiler.record_function("after_failed_forward"):
            pass
    phase = next(
        event
        for event in profiler.events()
        if event.name.startswith("tokenspeed.forward.v1:")
    )
    after = next(
        event for event in profiler.events() if event.name == "after_failed_forward"
    )
    assert phase.time_range.end <= after.time_range.start


@pytest.mark.parametrize("missing_state", [False, True])
def test_unprofiled_forward_never_reads_profile_metadata(monkeypatch, missing_state):
    # This ordinary test op intentionally has no profile metadata fields.
    # Missing internal profiler support must not break nonprofiled serving.
    if missing_state:
        monkeypatch.delattr(torch.autograd.profiler, "_is_profiler_enabled")
    else:
        assert not torch.autograd.profiler._is_profiler_enabled
    trace = []
    handle = _handle(trace, fence_l2_transfers_before_forward=False)
    handle._launch_forward(_planned(num_extends=0))
    assert trace == ["forward"]


# ----------------------------------------------------------------------
# PD completion: device writes belong to the data plane, in order.
# ----------------------------------------------------------------------


def test_remote_prefill_landing_writes_both_on_the_device():
    trace: list = []
    _handle(trace, fence_l2_transfers_before_forward=False).run_remote_prefill_landing(
        (7, [11, 12], b"q"), 7
    )
    # The candidates precede the readiness arm: hydration reads the row the
    # candidates were just written into.
    assert trace == [("candidates", 7, [11, 12], b"q"), ("ready", 7)]


def test_a_landing_without_device_work_touches_nothing():
    trace: list = []
    _handle(trace, fence_l2_transfers_before_forward=False).run_remote_prefill_landing(
        None, None
    )
    assert trace == []


def test_an_aborted_request_lands_its_candidates_without_arming():
    # The control plane passes no slot for a request aborted while its KV
    # moved: the candidates still land, the slot is not armed.
    trace: list = []
    _handle(trace, fence_l2_transfers_before_forward=False).run_remote_prefill_landing(
        (7, [11, 12], None), None
    )
    assert trace == [("candidates", 7, [11, 12], None)]


# ----------------------------------------------------------------------
# L2 cache plans: write-backs launch AHEAD of the zeroing (a stream-ordered
# one must read the reused pages' old bytes, and fences the caller's stream
# before the zeroing is enqueued), load-backs behind it.
# ----------------------------------------------------------------------


def test_one_plan_orders_write_backs_zeroing_then_load_backs(wire_ops):
    """The plan's order is the correctness order for same-round page reuse:
    the write-backs are submitted ahead of the new owner's zeroing (a
    stream-ordered snapshot copy lands its fence on the default stream the
    zeroing runs on), and the load-backs go behind the zeroing and the
    forwards in flight (one may still write a block an abort freed). Every
    stream is named: the copies are told which stream wrote the pages and
    which one the fence lands on; the loads are told the stream they order
    after. The executor sees the plan's cache ops once, adapted, and the same
    tuple on both submissions."""
    trace: list = []
    store, load = _WriteBackOp("store"), _LoadBackOp("load")
    plan = _plan(pages_to_zero=[3, 4], cache=[store, load])
    handle = _handle(
        trace,
        host_cache_executor=SimpleNamespace(
            submit_write_backs=lambda ops, *, prerequisite_stream, fence_stream: (
                trace.append(("write_backs", ops, prerequisite_stream, fence_stream))
            ),
            submit_load_backs=lambda ops, *, prerequisite_stream: trace.append(
                ("load_backs", ops, prerequisite_stream)
            ),
            poll_results=lambda: ["done"],
        ),
        fence_l2_transfers_before_forward=False,
    )
    handle._executor.zero_cache_pages = lambda pages: trace.append(
        ("zero", {group_id: tuple(ids) for group_id, ids in pages.items()})
    )

    _execute(handle, plan, None)

    default = handle._executor.default_stream
    assert trace == [
        ("write_backs", (store, load), "execution-stream", default),
        ("zero", {"kv": (3, 4)}),
        ("default waits", "execution-stream"),
        ("load_backs", (store, load), default),
    ]
    # Polling only reads the acknowledgments: it submits nothing.
    assert handle.poll_cache_results() == ["done"]
    assert len(trace) == 4


def test_page_copies_follow_the_stores_and_precede_the_zeroing(wire_ops):
    """A prefix hit's private copy (or an owner's move off its published
    block) goes after the stores' fence, before the zeroing -- its source may
    be re-granted and zeroed by this very plan -- and only when some group
    has pairs. Groups without pairs never reach the executor."""
    trace: list = []
    store = _WriteBackOp("store")
    plan = _plan(
        pages_to_zero=[3],
        pages_to_copy={"kv": [(3, 8), (5, 9)], "state": []},
        cache=[store],
    )
    handle = _handle(
        trace,
        host_cache_executor=SimpleNamespace(
            submit_write_backs=lambda ops, *, prerequisite_stream, fence_stream: (
                trace.append(("write_backs", ops))
            ),
            submit_load_backs=lambda ops, *, prerequisite_stream: trace.append(
                ("load_backs", ops)
            ),
        ),
        fence_l2_transfers_before_forward=False,
    )
    handle._executor.copy_cache_pages = lambda pairs: trace.append(
        ("copy", {gid: arr.tolist() for gid, arr in pairs.items()})
    )
    handle._executor.zero_cache_pages = lambda pages: trace.append(
        ("zero", {group_id: tuple(ids) for group_id, ids in pages.items()})
    )

    _execute(handle, plan, None)

    assert trace == [
        ("write_backs", (store,)),
        ("copy", {"kv": [[3, 8], [5, 9]]}),
        ("zero", {"kv": (3,)}),
        ("default waits", "execution-stream"),
        ("load_backs", (store,)),
    ]

    # A plan with no pairs runs no copy at all.
    trace.clear()
    _execute(handle, _plan(pages_to_zero=[2], pages_to_copy={"kv": []}), None)
    assert trace == [("zero", {"kv": (2,)}), ("load_backs", ())]


class _PeerOutbox:
    """The host's peer outbox: records when a plan's landings may be read."""

    def __init__(self, trace: list) -> None:
        self._trace = trace

    def reads_ready(self) -> None:
        self._trace.append("reads_ready")


def _peer_handle(trace, host_cache_executor=None):
    handle = _handle(
        trace,
        peer_outbox=_PeerOutbox(trace),
        host_cache_executor=host_cache_executor,
        fence_l2_transfers_before_forward=False,
    )
    executor = handle._executor
    executor.copy_cache_pages = lambda pairs: trace.append("copy")
    executor.zero_cache_pages = lambda pages: trace.append("zero")

    class _Event:
        def record(self, stream) -> None:
            trace.append(("record", stream))

        def synchronize(self) -> None:
            trace.append("wait_fence")

    executor.device_module = SimpleNamespace(Event=_Event)
    return handle


@pytest.mark.parametrize("forwards", [True, False])
def test_host_peer_fetch_needs_no_device_fence(wire_ops, forwards):
    trace: list = []
    handle = _peer_handle(trace)

    _execute(
        handle,
        _plan(
            pages_to_zero=[3],
            pages_to_copy={"kv": [(3, 8)]},
            has_peer_fetches=True,
        ),
        _planned(num_extends=1) if forwards else None,
    )

    assert trace == ["copy", "zero", *(["forward"] if forwards else [])]


def test_host_peer_fetch_can_overlap_an_unrelated_load(wire_ops):
    trace: list = []
    handle = _peer_handle(trace, host_cache_executor=_l2_with_load_stream(trace))

    _execute(
        handle,
        _plan(cache=[_LoadBackOp("load")], has_peer_fetches=True),
        None,
    )

    assert trace == ["write_backs", ("default waits", "execution-stream"), "load_backs"]


def test_a_plan_without_peer_landings_reports_none(wire_ops):
    """Only a plan with landings has a fence: the host counts one report
    per such plan, in order."""
    trace: list = []
    handle = _peer_handle(trace)

    _execute(handle, _plan(pages_to_zero=[3]), _planned(num_extends=1))

    assert trace == ["zero", "forward"]


def test_a_failed_page_copy_fails_the_plan(wire_ops):
    """The copy has no completion event, so its failure raises from the
    plan's ``execute`` itself, before the zeroing and the forward behind it
    run."""
    trace: list = []
    handle = _handle(trace, fence_l2_transfers_before_forward=False)

    def failing_copy(pairs):
        raise IndexError("local block ID 99 outside [0, 8)")

    handle._executor.copy_cache_pages = failing_copy
    handle._executor.zero_cache_pages = lambda pages: trace.append("zero")
    with pytest.raises(IndexError, match="99"):
        _execute(
            handle,
            _plan(pages_to_zero=[3], pages_to_copy={"kv": [(1, 99)]}),
            _planned(num_extends=0),
        )
    assert trace == []


def test_snapshot_stores_fence_before_zeroing_and_restores_follow_it(wire_ops):
    """A retraction's image rides ``execute`` with no operation of its own:
    the victims' live pages are completed first, on the execution stream the
    stores order behind; the snapshot store goes to ``submit_write_backs``
    (whose stream-ordered lane fences the default stream the zeroing runs
    on) ahead of the zeroing, the restore to ``submit_load_backs`` behind it.
    The binding's batches arrive at the executor as one per-request op each
    -- the unit it exports/imports a slot for -- carrying the victim's slot on
    the store and the new slot on the restore."""
    trace: list = []
    plan = _plan(
        pages_to_zero=[9],
        cache=[
            _WriteBackOp("l2-leg"),
            _SnapshotBatch([(7, 3, 0), (8, 5, 1)]),
            _RestoreBatch([(9, 4, 2)]),
        ],
        state_folds={"state": [(30, 1), (50, 2)]},
    )

    def submit_write_backs(ops, *, prerequisite_stream, fence_stream):
        trace.append(("write_backs", ops, fence_stream))

    def submit_load_backs(ops, *, prerequisite_stream):
        trace.append(("load_backs", ops, prerequisite_stream))

    handle = _handle(
        trace,
        host_cache_executor=SimpleNamespace(
            submit_write_backs=submit_write_backs,
            submit_load_backs=submit_load_backs,
        ),
        fence_l2_transfers_before_forward=False,
    )
    handle._executor.zero_cache_pages = lambda pages: trace.append(
        ("zero", {group_id: tuple(ids) for group_id, ids in pages.items()})
    )

    _execute(handle, plan, None)

    kinds = [entry[0] for entry in trace]
    assert kinds == [
        "fold",
        "write_backs",
        "zero",
        "default waits",
        "load_backs",
    ]
    # The victims' live pages, before anything of the plan reads them.
    assert trace[0] == (
        "fold",
        {"state": [[30, 1], [50, 2]]},
        "execution-stream",
    )
    # Stores precede the zeroing, and the fence they record lands on the
    # stream the zeroing runs on.
    stores = trace[1][1]
    assert trace[1][2] is handle._executor.default_stream
    assert [type(op).__name__ for op in stores] == [
        "_WriteBackOp",
        "SnapshotOp",
        "SnapshotOp",
        "RestoreOp",
    ]
    victims = [op for op in stores if isinstance(op, SnapshotOp)]
    assert [(op.op_id, op.request_pool_index, op.snapshot_slot) for op in victims] == [
        (7, 3, 0),
        (8, 5, 1),
    ]
    # The restore is behind the zeroing and names the resumed request's new
    # slot; it orders after the default stream, where the zeroing ran and
    # which waited for the forwards in flight.
    restores = [op for op in trace[-1][1] if isinstance(op, RestoreOp)]
    assert [(op.op_id, op.request_pool_index, op.snapshot_slot) for op in restores] == [
        (9, 4, 2)
    ]
    assert trace[-1][2] is handle._executor.default_stream
    assert trace[3] == ("default waits", "execution-stream")


def test_a_peer_pins_the_retracted_endpoints_only_behind_their_commit(wire_ops):
    """With peers, the plan carries a state commit fence: its ACK waits on an
    event recorded on the execution stream right behind the victims' commit,
    so it lands only once every endpoint the retractions published holds its
    committed state. The handle keeps the fence's ACK itself, beside the Host
    cache's."""
    trace: list = []
    committed = False

    class _Event:
        def record(self, stream):
            trace.append(("commit recorded", stream))

        def query(self):
            return committed

    plan = _plan(
        cache=[_SnapshotBatch([(7, 3, 0)])],
        state_commit_fence=11,
        state_folds={"state": [(30, 1)]},
    )
    handle = _handle(
        trace,
        host_cache_executor=SimpleNamespace(
            submit_write_backs=lambda ops, *, prerequisite_stream, fence_stream: (
                trace.append("stores")
            ),
            submit_load_backs=lambda ops, *, prerequisite_stream: trace.append(
                "load_backs"
            ),
            poll_results=lambda: [],
        ),
        fence_l2_transfers_before_forward=False,
    )
    handle._executor.device_module = SimpleNamespace(Event=_Event)

    _execute(handle, plan, None)

    assert trace[:3] == [
        ("fold", {"state": [[30, 1]]}, "execution-stream"),
        "stores",
        ("commit recorded", "execution-stream"),
    ]
    assert handle.poll_cache_results() == []
    committed = True
    [ack] = handle.poll_cache_results()
    assert scheduler_utils_module.cache_event_to_payload(ack) == {
        "kind": "StateCommitDoneEvent",
        "op_id": 11,
    }
    assert handle.poll_cache_results() == []


def test_state_commit_fence_orders_behind_copy_cache_pages_without_forward(wire_ops):
    """A copies-only plan carrying ``state_commit_fence`` (such as lone-request
    compaction with peers) records the fence on ``execution_stream`` strictly
    after ``copy_cache_pages`` — which orders ``execution_stream`` behind the
    D2D copy — and emits ``StateCommitDoneEvent`` with no forward and no L2
    executor, on both the CUDA-event fallback and the host-signal lane."""
    # Fallback CUDA-event path with L2 disabled (host_cache_executor=None).
    trace: list = []
    committed = False

    class _Event:
        def record(self, stream):
            trace.append(("commit recorded", stream))

        def query(self):
            return committed

    plan = _plan(
        pages_to_copy={"kv": [(44, 13)]},
        pages_to_zero=[7],
        state_commit_fence=19,
    )
    handle = _handle(
        trace,
        host_cache_executor=None,
        fence_l2_transfers_before_forward=False,
    )
    handle._executor.device_module = SimpleNamespace(Event=_Event)
    handle._executor.copy_cache_pages = lambda copies: trace.append(
        ("copy", {g: pairs.tolist() for g, pairs in copies.items()})
    )
    handle._executor.zero_cache_pages = lambda pages: trace.append(
        ("zero", dict(pages))
    )

    assert _execute(handle, plan, None) is None
    assert trace == [
        ("copy", {"kv": [[44, 13]]}),
        ("commit recorded", "execution-stream"),
        ("zero", {"kv": [7]}),
    ]
    assert handle.poll_cache_results() == []
    committed = True
    [ack] = handle.poll_cache_results()
    assert scheduler_utils_module.cache_event_to_payload(ack) == {
        "kind": "StateCommitDoneEvent",
        "op_id": 19,
    }
    assert handle.poll_cache_results() == []

    # HostSignalEmitter cache-lane path.
    lane_trace: list = []
    emitter = SimpleNamespace(
        cache_lanes=True,
        emit_cache_op=lambda lane, kind, op_ids, *, stream: lane_trace.append(
            ("emit", lane, kind, list(op_ids), stream)
        ),
    )
    lane_handle = _handle(
        lane_trace,
        host_cache_executor=None,
        fence_l2_transfers_before_forward=False,
    )
    lane_handle._signal_emitter = emitter
    lane_handle._executor.copy_cache_pages = lambda copies: lane_trace.append(
        ("copy", {g: pairs.tolist() for g, pairs in copies.items()})
    )
    lane_handle._executor.zero_cache_pages = lambda pages: lane_trace.append(
        ("zero", dict(pages))
    )

    assert _execute(lane_handle, plan, None) is None
    assert lane_trace == [
        ("copy", {"kv": [[44, 13]]}),
        ("emit", 2, "StateCommitDoneEvent", [19], "execution-stream"),
        ("zero", {"kv": [7]}),
    ]
    assert lane_handle.poll_cache_results() == []


def test_a_victims_slot_regranted_in_the_same_plan_is_read_behind_the_fence(
    wire_ops,
):
    """The store's ``request_pool_index`` is the victim's slot, which the
    scheduler frees in the same plan build; its next owner writes it in a
    forward. The handle enqueues every forward behind the store submission,
    whose fence the forward's prologue inherits, so the export reads the
    victim's bytes even when this very plan's batch reuses the slot."""
    trace: list = []
    plan = _plan(
        pages_to_zero=[2],
        cache=[_SnapshotBatch([(1, 6, 0)])],
        state_folds={"state": [(60, 1)]},
    )
    handle = _handle(
        trace,
        host_cache_executor=SimpleNamespace(
            submit_write_backs=lambda ops, *, prerequisite_stream, fence_stream: (
                trace.append(("store", [op.request_pool_index for op in ops]))
            ),
            submit_load_backs=lambda ops, *, prerequisite_stream: trace.append(
                "load_backs"
            ),
        ),
        fence_l2_transfers_before_forward=False,
    )
    handle._executor.zero_cache_pages = lambda pages: trace.append("zero")
    handle._executor.execute_forward_op = lambda op, *a, **k: trace.append(
        ("forward", list(op.request_pool_indices))
    )
    planned = _planned(num_extends=1)
    planned.forward_op.request_pool_indices = [6]  # the slot just freed

    _execute(handle, plan, planned)

    assert trace == [
        ("fold", {"state": [[60, 1]]}, "execution-stream"),
        ("store", [6]),
        "zero",
        ("default waits", "execution-stream"),
        "load_backs",
        ("forward", [6]),
    ]


def test_a_refused_images_folds_run_with_no_cache_op():
    """A retraction whose image the scheduler refuses after publishing aborts
    its victim, which stores nothing, but the endpoint it published stays
    readable: the plan still lists the victim's live pages, and the handle
    folds them behind any pending draft round, with no cache op, zeroing or
    forward to carry them."""
    trace: list = []
    handle = _handle(trace, fence_l2_transfers_before_forward=False)
    handle._executor.complete_pending_drafting = lambda: trace.append("settle")

    _execute(
        handle,
        _plan(state_folds={"state": [(60, 1)], "state2": [(61, 1)]}),
        None,
    )

    assert trace == [
        "settle",
        (
            "fold",
            {"state": [[60, 1]], "state2": [[61, 1]]},
            "execution-stream",
        ),
    ]


def test_page_zeroing_without_l2_runs_only_zeroing():
    trace: list = []
    handle = _handle(trace, fence_l2_transfers_before_forward=False)
    handle._executor.zero_cache_pages = lambda pages: trace.append(
        ("zero", {group_id: tuple(ids) for group_id, ids in pages.items()})
    )

    _execute(handle, _plan(pages_to_zero=[3, 4]), None)

    assert trace == [("zero", {"kv": (3, 4)})]


def test_a_plan_with_no_device_work_only_points_the_load_waits_at_no_load():
    """A plan with no device work enqueues nothing, and it settles no pending
    draft round; it still reaches the Host cache's load-back submission,
    which points the layerwise load waits at the plan's (absent) load."""
    trace: list = []
    handle = _handle(
        trace,
        host_cache_executor=SimpleNamespace(
            submit_load_backs=lambda ops, *, prerequisite_stream: trace.append(
                ("load_backs", ops, prerequisite_stream)
            ),
        ),
        fence_l2_transfers_before_forward=False,
    )
    handle._executor.complete_pending_drafting = lambda: trace.append("settle")

    _execute(handle, _plan(), None)

    assert trace == [("load_backs", (), handle._executor.default_stream)]


def test_a_failed_cache_submission_fails_the_plan(wire_ops):
    """A submission that raised produces no completion acks; it raises from
    the plan's ``execute``, so its ops never sit counted in flight."""
    trace: list = []

    def exploding(ops, *, prerequisite_stream, fence_stream):
        raise ValueError("bad cache op")

    handle = _handle(
        trace,
        host_cache_executor=SimpleNamespace(
            submit_write_backs=exploding,
            submit_load_backs=lambda ops, *, prerequisite_stream: trace.append(
                "load_backs"
            ),
        ),
        fence_l2_transfers_before_forward=False,
    )

    with pytest.raises(ValueError, match="bad cache op"):
        _execute(handle, _plan(cache=[_WriteBackOp("op")]), None)
    assert trace == []


def test_shutdown_cache_closes_the_host_cache():
    trace: list = []
    handle = _handle(
        trace,
        host_cache_executor=SimpleNamespace(
            shutdown=lambda: trace.append("l2_shutdown"),
        ),
        fence_l2_transfers_before_forward=False,
    )

    handle.shutdown_cache()
    # Without a Host cache there is nothing to close.
    _handle(trace, fence_l2_transfers_before_forward=False).shutdown_cache()

    assert trace == ["l2_shutdown"]


def test_device_without_a_host_cache_polls_idle_and_rejects_host_cache_ops(wire_ops):
    handle = _handle([], fence_l2_transfers_before_forward=False)
    assert handle.poll_cache_results() == []
    plan = _plan(cache=[_WriteBackOp("store")])
    with pytest.raises(RuntimeError, match="require a Host cache executor"):
        _execute(handle, plan, None)


# ----------------------------------------------------------------------
# The transfer peer: a ForwardBatch the model does not run.
# ----------------------------------------------------------------------


def test_an_unrecognized_transfer_peer_is_refused():
    """The role is read off the peer at construction, so a peer of the wrong
    type is a startup error, not a surprise at the first transfer."""
    with pytest.raises(TypeError, match="transfer peer"):
        _handle(
            [], kv_transfer=SimpleNamespace(), fence_l2_transfers_before_forward=False
        )
    with pytest.raises(TypeError, match="decode kv_transfer must implement execute"):
        _handle(
            [],
            kv_transfer=SimpleNamespace(mode="decode"),
            fence_l2_transfers_before_forward=False,
        )


def test_remote_decode_does_not_publish_through_device_handle():
    """Completed prefill KV has already passed its completion fence; remote
    decodes publish on the control thread off the forward queue, so
    ``DeviceHandle.execute`` launches only forwards."""
    trace: list = []
    handle = _handle(
        trace, kv_transfer=_peer(), fence_l2_transfers_before_forward=False
    )

    chunk = _planned(num_extends=1, label="CHUNK")
    remote_decode = SimpleNamespace(request_ids=["done"])

    _execute(handle, _plan(), chunk)
    _execute(handle, _plan(remote_decode=remote_decode), None)

    assert trace == ["forward"]


def _decode_peer(trace, *, captured_fences=None):
    """Build a D-role transfer peer that records pulls and landing fences."""

    class _Peer:
        mode = "decode"

        def execute(self, op, *, landing_fences, fence_device=None) -> None:
            del fence_device
            if captured_fences is not None:
                captured_fences.extend(landing_fences)
            trace.append(("pull", op))

    return _Peer()


def _receiving_handle(
    trace, *, prepare=None, host_cache_executor=None, kv_transfer=None
):
    handle = _handle(
        trace,
        kv_transfer=kv_transfer if kv_transfer is not None else _decode_peer(trace),
        host_cache_executor=host_cache_executor,
        fence_l2_transfers_before_forward=False,
    )
    executor = handle._executor
    executor.prepare_remote_cache_slots = prepare or (
        lambda slots, *, remote_prefill: trace.append(("prepare", slots))
    )
    executor.reset_remote_prefill_cache_lengths = lambda op: trace.append("reset")
    executor.zero_cache_pages = lambda pages: trace.append("zero")

    class _Event:
        def record(self, stream) -> None:
            trace.append(("record", stream))

        def synchronize(self) -> None:
            trace.append("wait_fence")

    executor.device_module = SimpleNamespace(Event=_Event)
    return handle


def _l2_with_load_stream(trace):
    """A Host L2 executor that records its submissions and names its load
    stream."""
    return SimpleNamespace(
        submit_write_backs=lambda ops, *, prerequisite_stream, fence_stream: (
            trace.append("write_backs")
        ),
        submit_load_backs=lambda ops, *, prerequisite_stream: trace.append(
            "load_backs"
        ),
        load_stream="load-stream",
    )


def _remote_prefill():
    return SimpleNamespace(num_extends=lambda: 1, request_pool_indices=[3, 9])


@pytest.mark.parametrize("forwards", [True, False])
@pytest.mark.parametrize("zeroes", [True, False])
def test_a_remote_prefill_pulls_behind_the_rounds_forward(forwards, zeroes):
    """Verify remote_prefill hands landing fences to the peer unblocked.

    The landing fence is recorded on the default stream behind the zeroing and
    the forwards in flight, whether or not the plan zeroes anything; the
    round's forward is launched first and the forward thread hands fences to
    the peer without blocking on them.
    """
    trace: list = []
    fences: list = []
    handle = _receiving_handle(
        trace, kv_transfer=_decode_peer(trace, captured_fences=fences)
    )
    remote_prefill = _remote_prefill()

    _execute(
        handle,
        _plan(pages_to_zero=[5] if zeroes else [], remote_prefill=remote_prefill),
        _planned(num_extends=0) if forwards else None,
    )

    assert trace == [
        *(["zero"] if zeroes else []),
        ("default waits", "execution-stream"),
        ("record", handle._executor.default_stream),
        ("prepare", [3]),
        "reset",
        *(["forward"] if forwards else []),
        ("pull", remote_prefill),
    ]
    assert len(fences) == 1
    for fence in fences:
        fence.synchronize()
    assert trace[-1] == "wait_fence"


def test_a_remote_prefill_pulls_behind_the_loads_of_its_host_hit(wire_ops):
    """Verify remote_prefill hands Host-load fences to the peer off-thread.

    A D admission's Host hit loads below its landing. The landed request's
    first forward runs in a later plan, whose layerwise load waits name only
    that plan's loads, so the pull -- whose end releases the request -- waits
    off-thread for this plan's loads, and for the stores reading the victims it
    regranted.
    """
    trace: list = []
    fences: list = []
    store, load = _WriteBackOp("store"), _LoadBackOp("load")
    handle = _receiving_handle(
        trace,
        host_cache_executor=_l2_with_load_stream(trace),
        kv_transfer=_decode_peer(trace, captured_fences=fences),
    )
    remote_prefill = _remote_prefill()

    _execute(
        handle,
        _plan(pages_to_zero=[5], cache=[store, load], remote_prefill=remote_prefill),
        None,
    )

    assert trace == [
        "write_backs",
        "zero",
        ("default waits", "execution-stream"),
        "load_backs",
        ("default waits", "execution-stream"),
        ("record", handle._executor.default_stream),
        ("record", "load-stream"),
        ("prepare", [3]),
        "reset",
        ("pull", remote_prefill),
    ]
    assert len(fences) == 2
    for fence in fences:
        fence.synchronize()
    assert trace[-2:] == ["wait_fence", "wait_fence"]


class _PendingDeviceWork:
    """GPU work with the dependencies captured when it was submitted."""

    def __init__(self, dependencies, action):
        self.dependencies = dependencies
        self.action = action
        self.completed = False

    def complete(self):
        if self.completed:
            return
        for dependency in self.dependencies:
            dependency.complete()
        if self.action is not None:
            self.action()
        self.completed = True


class _OrderedDeviceStream:
    def __init__(self):
        self.work = None

    def submit(self, action):
        dependencies = () if self.work is None else (self.work,)
        self.work = _PendingDeviceWork(dependencies, action)
        return self.work

    def wait_stream(self, stream):
        dependencies = tuple(
            work for work in (self.work, stream.work) if work is not None
        )
        self.work = _PendingDeviceWork(dependencies, None)


class _RecordedDeviceEvent:
    def __init__(self):
        self.work = None

    def record(self, stream):
        self.work = stream.work

    def synchronize(self):
        if self.work is not None:
            self.work.complete()


class _LandingFenceDeviceModule:
    Event = _RecordedDeviceEvent


class _LandingFenceDevice:
    """Substitute GPU queues and model work while driving the real handle.

    Completing the forward follows its actual stream dependencies; a wait
    on the entire load makes it observe the loaded bytes. The landing must
    observe them regardless of whether a forward ran in the plan.
    """

    mode = "decode"

    def __init__(self, device: str | torch.device = "cpu"):
        self.device = device
        self.device_module = _LandingFenceDeviceModule()
        self.default_stream = _OrderedDeviceStream()
        self.execution_stream = _OrderedDeviceStream()
        self.load_stream = _OrderedDeviceStream()
        self.loaded = False
        self.forward_saw_load = None
        self.execute_entered_with_load = None
        self.landing_saw_load = None
        self.landing_device = None

    def complete_pending_drafting(self):
        pass

    def submit_write_backs(self, ops, *, prerequisite_stream, fence_stream):
        pass

    def submit_load_backs(self, ops, *, prerequisite_stream):
        self.load_stream.wait_stream(prerequisite_stream)
        self.load_stream.submit(self._load)

    def _load(self):
        self.loaded = True

    def execute_forward_op(self, *args, **kwargs):
        # ModelExecutor's forward prologue orders model work after this stream.
        self.execution_stream.wait_stream(self.default_stream)
        self.execution_stream.submit(self._forward).complete()

    def _forward(self):
        self.forward_saw_load = self.loaded

    def prepare_remote_cache_slots(self, slots, *, remote_prefill):
        pass

    def reset_remote_prefill_cache_lengths(self, op):
        self.execution_stream.wait_stream(self.default_stream)

    def execute(self, op, *, landing_fences, fence_device=None):
        del op
        self.execute_entered_with_load = self.loaded
        self.landing_device = fence_device
        for fence in landing_fences:
            fence.synchronize()
        self.landing_saw_load = self.loaded

    def reads_ready(self):
        self.landing_saw_load = self.loaded


@pytest.mark.parametrize("landing", ["pd", "peer"])
@pytest.mark.parametrize("forwards", [True, False])
@pytest.mark.parametrize(
    ("device_spec", "expected_fence_device"),
    [("cpu", None), (torch.device("cuda:3"), ("cuda", 3))],
)
def test_landing_waits_for_host_load_without_delaying_current_forward(
    wire_ops, landing, forwards, device_spec, expected_fence_device
):
    """Verify landing fences defer load waits without delaying the forward.

    Also verifies that ``DeviceHandle`` enters ``peer.execute`` before the Host
    load finishes, passes the executor's ``fence_device`` tuple, and lets the
    peer observe the completed load once it synchronizes ``landing_fences``.
    """
    device = _LandingFenceDevice(device=device_spec)
    handle = DeviceHandle(
        device,
        host_cache_executor=device,
        kv_transfer=device if landing == "pd" else None,
        peer_outbox=device if landing == "peer" else None,
        fence_l2_transfers_before_forward=False,
    )
    _execute(
        handle,
        _plan(
            cache=[_LoadBackOp("load")],
            remote_prefill=_remote_prefill() if landing == "pd" else None,
            has_peer_fetches=landing == "peer",
        ),
        _planned(num_extends=0) if forwards else None,
    )

    assert device.forward_saw_load is (False if forwards else None)
    assert device.execute_entered_with_load is (False if landing == "pd" else None)
    assert device.landing_saw_load is (True if landing == "pd" else None)
    assert device.landing_device == (expected_fence_device if landing == "pd" else None)


def test_a_failed_slot_preparation_never_triggers_the_pull():
    """Unprepared slots are never published: the failure surfaces from the
    round itself, before the forward and the pull."""
    trace: list = []

    def prepare(slots, *, remote_prefill):
        raise RuntimeError("slot preparation failed")

    handle = _receiving_handle(trace, prepare=prepare)

    with pytest.raises(RuntimeError, match="slot preparation failed"):
        _execute(
            handle,
            _plan(pages_to_zero=[5], remote_prefill=_remote_prefill()),
            _planned(num_extends=0),
        )

    assert "forward" not in trace
    assert not any(isinstance(entry, tuple) and entry[0] == "pull" for entry in trace)


# ----------------------------------------------------------------------
# EPD receive: the encoder facts a multimodal prefill node reads.
# ----------------------------------------------------------------------


class _DiscreteEncoderModel:
    """A prefill model can declare discrete output without loading a vision tower."""

    def __init__(self, output_width: int) -> None:
        self.config = PretrainedConfig(hidden_size=64)
        self.output_width = output_width

    def get_encoder_output_spec(self) -> tuple[int, torch.dtype]:
        return self.output_width, torch.int64


class _VisionEncoderModel:
    def __init__(self, vision_tower: torch.nn.Module) -> None:
        self.config = PretrainedConfig(hidden_size=64)
        self.vision_tower = vision_tower
        self.num_deepstack_embeddings = 3


def test_encoder_facts_preserve_discrete_output_spec_without_a_vision_tower():
    facts = EncoderModelFacts.from_model(_DiscreteEncoderModel(8), device="cpu")

    assert facts == EncoderModelFacts(
        device="cpu", hidden=8, num_deepstack=0, dtype=torch.int64
    )


@pytest.mark.parametrize("output_width", [0, -1])
def test_encoder_facts_reject_nonpositive_output_width(output_width):
    with pytest.raises(ValueError, match="Encoder output width must be positive"):
        EncoderModelFacts.from_model(_DiscreteEncoderModel(output_width), device="cpu")


def test_encoder_facts_fall_back_to_vision_dtype():
    class VisionTower(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dtype = torch.bfloat16

    facts = EncoderModelFacts.from_model(
        _VisionEncoderModel(VisionTower()), device="cpu"
    )

    assert facts == EncoderModelFacts(
        device="cpu", hidden=64, num_deepstack=3, dtype=torch.bfloat16
    )


def test_encoder_facts_fall_back_to_vision_parameter_dtype():
    vision = torch.nn.Linear(2, 4, bias=False, device="cpu", dtype=torch.float32)
    facts = EncoderModelFacts.from_model(_VisionEncoderModel(vision), device="cpu")

    assert facts == EncoderModelFacts(
        device="cpu", hidden=64, num_deepstack=3, dtype=torch.float32
    )


# ----------------------------------------------------------------------
# Multimodal gather: the forward gets a snapshot, not the live struct.
# ----------------------------------------------------------------------


def _mm_inputs(positions=None, delta=None):
    return MultimodalInputs(
        mm_items=[MultimodalDataItem(modality=Modality.IMAGE, hash=1, pad_value=1)],
        mrope_positions=positions,
        mrope_position_delta=delta,
    )


def _forward_op(num_extends=1):
    return SimpleNamespace(
        request_ids=["r0"],
        num_extends=lambda: num_extends,
        extend_prefix_lens=[0],
        input_lengths=[4],
    )


def test_gathered_context_does_not_see_later_control_plane_edits():
    positions = torch.arange(12, dtype=torch.int64).reshape(3, 4)
    mm = _mm_inputs(positions=positions)
    state = SimpleNamespace(
        multimodal_inputs=mm,
    )

    ctx = multimodal_context_for_forward(
        _forward_op(), {"r0": state}, max_encoder_tokens=1234
    )

    # The next round's gather extends the live struct's table; a forward
    # already dispatched with the previous context must not observe it.
    mm.mrope_positions = torch.zeros(3, 8, dtype=torch.int64)
    assert ctx.mm_inputs[0] is not mm
    assert torch.equal(ctx.mm_inputs[0].mrope_positions, positions)
    assert ctx.max_encoder_tokens == 1234


def test_gather_resolves_the_decode_delta_on_the_live_struct():
    mm = _mm_inputs(delta=torch.tensor([[5]], dtype=torch.int64))
    state = SimpleNamespace(
        multimodal_inputs=mm,
    )

    ctx = multimodal_context_for_forward(
        _forward_op(num_extends=0), {"r0": state}, max_encoder_tokens=8192
    )

    # Resolved on the control plane, so the forward only reads — and resolved
    # on the LIVE struct, so the next round's snapshot inherits it instead of
    # paying the item() again.
    assert mm.mrope_position_delta_scalar == 5
    assert ctx.mm_inputs[0].mrope_position_delta_scalar == 5


# ----------------------------------------------------------------------
# The forward thread's device; the dispatch guard: device work on the
# control thread raises.
# ----------------------------------------------------------------------


@pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="needs a second GPU to tell devices apart"
)
def test_the_forward_thread_takes_the_device_the_handle_was_built_on():
    """Torch starts every new thread on device 0; the handle resolves an
    index-less device on the building thread and gives it to the forward
    thread."""
    seen = []

    def forward_thread(handle):
        seen.append(torch.cuda.current_device())
        handle.bind_device_thread()
        seen.append(torch.cuda.current_device())

    previous = torch.cuda.current_device()
    torch.cuda.set_device(1)
    try:
        handle = DeviceHandle(
            SimpleNamespace(device="cuda"),
            fence_l2_transfers_before_forward=False,
        )
    finally:
        torch.cuda.set_device(previous)
    thread = threading.Thread(target=forward_thread, args=(handle,))
    thread.start()
    thread.join()
    assert seen == [0, 1]


def test_the_guard_rejects_cuda_factories_before_they_run():
    """Caught at dispatch, so this holds even on a CUDA-less machine."""
    from tokenspeed.runtime.execution.device import _NoDeviceWork

    with _NoDeviceWork():
        cpu = torch.zeros(3)
        cpu += 1  # CPU work passes
        with pytest.raises(RuntimeError, match="Principle 1"):
            torch.empty(2, device="cuda")


def test_the_guard_scans_tensor_lists():
    from tokenspeed.runtime.execution.device import _NoDeviceWork

    with _NoDeviceWork():
        # aten::cat takes a List[Tensor]; the scan must descend into it.
        out = torch.cat([torch.ones(2), torch.ones(2)])
        assert out.numel() == 4


def test_the_guard_is_on_by_default(monkeypatch):
    import contextlib

    from tokenspeed.runtime.execution.device import (
        _NoDeviceWork,
        maybe_control_plane_guard,
    )

    monkeypatch.delenv("TOKENSPEED_GUARD_CONTROL_PLANE", raising=False)
    assert isinstance(maybe_control_plane_guard(), _NoDeviceWork)
    monkeypatch.setenv("TOKENSPEED_GUARD_CONTROL_PLANE", "0")
    assert isinstance(maybe_control_plane_guard(), contextlib.nullcontext)


def test_metadata_only_ops_are_recognized_by_schema():
    """Views alias without writing; kernels do not. The rule must separate
    them without an op-by-op allowlist."""
    from tokenspeed.runtime.execution.device import _only_aliases_inputs

    assert _only_aliases_inputs(torch.ops.aten.view.default)
    assert _only_aliases_inputs(torch.ops.aten.slice.Tensor)
    # Data-producing and in-place ops both stay banned.
    assert not _only_aliases_inputs(torch.ops.aten.add.Tensor)
    assert not _only_aliases_inputs(torch.ops.aten.clone.default)
    assert not _only_aliases_inputs(torch.ops.aten.copy_.default)


def test_expert_load_reset_and_dump_ride_the_execution_stream(tmp_path):
    """The load counters are zeroed and read back on the execution stream the
    routing kernels bump them on, and the dump is this rank's record alone:
    no collective, so a profile stop that reaches attention-DP workers
    independently cannot deadlock."""
    import contextlib

    from tokenspeed.runtime.moe import expert_location

    placement = expert_location.ExpertLocationMetadata.from_physical_to_logical_map(
        torch.tensor([[0, 1, 2, 0], [2, 1, 0, 1]]),
        3,
        ep_size=2,
        ep_rank=1,
        ep_rank_nodes=(0, 0),
    )
    placement.enable_load_recording(
        Mapping(rank=1, world_size=2, moe_ep_size=2), local_rows=False, windowed=False
    )
    placement.physical_load.copy_(torch.tensor([[3, 1, 2, 5], [0, 4, 0, 4]]))
    streams: list = []

    class _DeviceModule:
        @staticmethod
        def stream(stream):
            streams.append(stream)
            return contextlib.nullcontext()

    handle = DeviceHandle(
        SimpleNamespace(
            device="cpu",
            device_module=_DeviceModule(),
            execution_stream="execution-stream",
            complete_pending_drafting=lambda: None,
        ),
        fence_l2_transfers_before_forward=False,
    )
    expert_location.set_global_expert_location_metadata(placement)
    try:
        with mock.patch.object(
            torch.distributed, "all_reduce", side_effect=AssertionError("collective")
        ):
            record = handle.dump_expert_load(str(tmp_path / "load.pt"))
        handle.reset_expert_load()
    finally:
        expert_location.set_global_expert_location_metadata(None)
    assert streams == ["execution-stream", "execution-stream"]
    saved = torch.load(tmp_path / "load.pt", weights_only=True)
    assert torch.equal(saved["physical_count"], record["physical_count"])
    assert record["physical_count"].tolist() == [[3, 1, 2, 5], [0, 4, 0, 4]]
    # Logical 0 owns physical 0 and 3 in layer 0, physical 2 in layer 1.
    assert record["logical_count"].tolist() == [[8, 1, 2], [0, 8, 0]]
    assert record["ep_rank"] == 1 and record["ep_size"] == 2
    assert not placement.physical_load.any()
    with pytest.raises(RuntimeError, match="not being recorded"):
        handle.dump_expert_load(str(tmp_path / "none.pt"))


@pytest.mark.parametrize("windowed", [False, True])
def test_first_expert_load_window_excludes_startup_routes(windowed):
    """Autotune, warm-up and capture route tokens through the MoE layers; the
    builder zeroes the counters after capture (device drained, reset on the
    execution stream) and before the handle exists, so the first window a
    rebalance or profile sees is traffic only."""
    import contextlib

    from tokenspeed.runtime.execution.device import start_expert_load_window
    from tokenspeed.runtime.moe import expert_location
    from tokenspeed.runtime.moe.expert_load_rows import LayerExpertLoad

    mapping = Mapping(rank=0, world_size=2, moe_ep_size=2)
    placement = expert_location.ExpertLocationMetadata.from_physical_to_logical_map(
        torch.tensor([[0, 1, 2, 0]]), 3, ep_size=2, ep_rank=0, ep_rank_nodes=(0, 0)
    )
    placement.enable_load_recording(mapping, local_rows=False, windowed=windowed)
    placement.physical_load.copy_(torch.tensor([[3, 1, 2, 5]]))  # startup routes
    draft = expert_location.ExpertLocationMetadata.from_physical_to_logical_map(
        torch.tensor([[1, 0]]), 2, ep_size=2, ep_rank=0, ep_rank_nodes=(0, 0)
    )
    draft.enable_load_recording(mapping, local_rows=False, windowed=windowed)
    draft.physical_load.fill_(3)
    trace: list = []

    class _DeviceModule:
        @staticmethod
        def synchronize():
            trace.append("synchronize")

        @staticmethod
        def stream(stream):
            trace.append(("stream", stream))
            return contextlib.nullcontext()

    executor = SimpleNamespace(
        device="cpu",
        device_module=_DeviceModule(),
        execution_stream="execution-stream",
        draft_model_runner=SimpleNamespace(expert_placement=draft),
    )
    expert_location.set_global_expert_location_metadata(placement)
    try:
        start_expert_load_window(executor)
    finally:
        expert_location.set_global_expert_location_metadata(None)
    assert trace == ["synchronize", ("stream", "execution-stream")]
    for bank in (placement, draft):
        assert not bank.physical_load.any()
        bank.reserve_load_rows(1)
        load = LayerExpertLoad(bank.physical_load[0], bank.load_rows)
        load.record(torch.tensor([[0]]))
        assert bank.physical_load[0, 0].item() == 1
    if windowed:
        handle = DeviceHandle(executor, fence_l2_transfers_before_forward=False)
        expert_location.set_global_expert_location_metadata(placement)
        try:
            with pytest.raises(
                RuntimeError, match="probe failed"
            ), handle.exclude_probe_routes():
                for bank in (placement, draft):
                    LayerExpertLoad(bank.physical_load[0], bank.load_rows).record(
                        torch.tensor([[0]])
                    )
                raise RuntimeError("probe failed")
            for bank in (placement, draft):
                assert bank.physical_load[0, 0].item() == 1
                LayerExpertLoad(bank.physical_load[0], bank.load_rows).record(
                    torch.tensor([[0]])
                )
                assert bank.physical_load[0, 0].item() == 2
        finally:
            expert_location.set_global_expert_location_metadata(None)

    # A static draft placement without load counters beside a recording target
    # must leave the draft untouched while still resetting the target counters.
    static_draft = expert_location.ExpertLocationMetadata.from_physical_to_logical_map(
        torch.tensor([[1, 0, 1, 0]]), 2, ep_size=2, ep_rank=0, ep_rank_nodes=(0, 0)
    )
    placement.physical_load.fill_(9)
    static_executor = SimpleNamespace(
        device="cpu",
        device_module=_DeviceModule(),
        execution_stream="execution-stream",
        draft_model_runner=SimpleNamespace(expert_placement=static_draft),
    )
    expert_location.set_global_expert_location_metadata(placement)
    try:
        start_expert_load_window(static_executor)
        assert not placement.physical_load.any()
        if windowed:
            handle = DeviceHandle(
                static_executor, fence_l2_transfers_before_forward=False
            )
            load = LayerExpertLoad(placement.physical_load[0], placement.load_rows)
            with handle.exclude_probe_routes():
                load.record(torch.tensor([[0]]))
            assert not placement.physical_load.any()
            load.record(torch.tensor([[0]]))
            assert placement.physical_load[0, 0].item() == 1
    finally:
        expert_location.set_global_expert_location_metadata(None)
    assert static_draft.physical_load is None
    # Without load recording there is nothing to reset and nothing is touched.
    start_expert_load_window(SimpleNamespace())


def test_expert_load_snapshot_reads_then_zeroes_on_the_execution_stream():
    """The online rebalance's window boundary: one operation that copies the
    counters to the host and zeroes them on the execution stream, with no
    collective (the gate reduces the result afterwards)."""
    import contextlib

    from tokenspeed.runtime.moe import expert_location

    placement = expert_location.ExpertLocationMetadata.from_physical_to_logical_map(
        torch.tensor([[0, 1, 2, 0], [2, 1, 0, 1]]),
        3,
        ep_size=2,
        ep_rank=1,
        ep_rank_nodes=(0, 0),
    )
    placement.enable_load_recording(
        Mapping(rank=1, world_size=2, moe_ep_size=2), local_rows=False, windowed=False
    )
    placement.physical_load.copy_(torch.tensor([[3, 1, 2, 5], [0, 4, 0, 4]]))
    streams: list = []

    class _DeviceModule:
        @staticmethod
        def stream(stream):
            streams.append(stream)
            return contextlib.nullcontext()

    handle = DeviceHandle(
        SimpleNamespace(
            device="cpu",
            device_module=_DeviceModule(),
            execution_stream="execution-stream",
            complete_pending_drafting=lambda: None,
        ),
        fence_l2_transfers_before_forward=False,
    )
    expert_location.set_global_expert_location_metadata(placement)
    try:
        with mock.patch.object(
            torch.distributed, "all_reduce", side_effect=AssertionError("collective")
        ):
            snapshot = handle.snapshot_expert_load(draft=False)
    finally:
        expert_location.set_global_expert_location_metadata(None)
    assert streams == ["execution-stream"]
    assert snapshot.physical_count.tolist() == [[3, 1, 2, 5], [0, 4, 0, 4]]
    assert snapshot.logical_count.tolist() == [[8, 1, 2], [0, 8, 0]]
    assert torch.equal(
        snapshot.physical_to_logical_map, placement.physical_to_logical_map_cpu
    )
    assert not placement.physical_load.any()


def test_expert_placement_chunk_applies_then_synchronizes_the_execution_stream():
    """A chunk is one blocking operation: the updater moves the weights and
    switches the tables inside the execution stream, and the stream is
    synchronized before the call returns so a P2P failure surfaces in the
    op's reply. Without --enable-eplb there is no updater to run."""
    import contextlib

    from tokenspeed.runtime.moe.expert_rebalance import SlotMoves

    trace: list = []

    class _Stream:
        def synchronize(self):
            trace.append("synchronize")

    class _DeviceModule:
        @staticmethod
        def stream(stream):
            trace.append(("stream", stream))
            return contextlib.nullcontext()

    class _Updater:
        def apply(self, layer_ids, new_rows, moves_by_layer):
            trace.append(("apply", tuple(layer_ids), new_rows.tolist(), moves_by_layer))

    stream = _Stream()
    moves = {0: SlotMoves(recv=(), send=(), local_copy=((1, 0),), free_rider=())}
    rows = torch.tensor([[0, 0, 1, 2]])
    handle = DeviceHandle(
        SimpleNamespace(
            device="cpu",
            device_module=_DeviceModule(),
            execution_stream=stream,
            model_runner=SimpleNamespace(expert_location_updater=_Updater()),
            complete_pending_drafting=lambda: None,
        ),
        fence_l2_transfers_before_forward=False,
    )
    handle.apply_expert_placement((0,), rows, moves, draft=False)
    assert trace == [
        ("stream", stream),
        ("apply", (0,), [[0, 0, 1, 2]], moves),
        "synchronize",
    ]
    handle = DeviceHandle(
        SimpleNamespace(
            device="cpu",
            model_runner=SimpleNamespace(expert_location_updater=None),
            complete_pending_drafting=lambda: None,
        ),
        fence_l2_transfers_before_forward=False,
    )
    with pytest.raises(RuntimeError, match="--enable-eplb"):
        handle.apply_expert_placement((0,), rows, moves, draft=False)


def test_device_rejects_storage_commands_before_submitting_any_work():
    from test.l3_test_utils import storage_ops, storage_scheduler

    plan = storage_scheduler().next_execution_plan()
    trace = []
    handle = _handle(trace, fence_l2_transfers_before_forward=False)
    with pytest.raises(TypeError, match="unsupported Device cache op"):
        handle.execute(plan, None, cache_ops=storage_ops(plan))
    assert trace == []


def test_device_consumes_the_explicit_snapshot_without_reading_plan_cache():
    class Plan:
        def __init__(self):
            self.pages_to_zero = {}
            self.remote_decode = None
            self.remote_prefill = None
            self.state_commit_fence = None
            self.reads = 0

        def pages_to_copy_arrays(self):
            return {}

        def state_folds_arrays(self):
            return {}

        @property
        def cache(self):
            self.reads += 1
            if self.reads > 1:
                raise AssertionError("plan.cache was already captured")
            return ()

    plan = Plan()
    prepared = cache_ops_from_plan(plan, request_admission={}.__getitem__)
    trace = []
    handle = _handle(trace, fence_l2_transfers_before_forward=False)
    handle.execute(plan, None, cache_ops=prepared.device)
    assert plan.reads == 1 and trace == []


def test_every_task_but_a_forward_runs_behind_a_pending_draft_round():
    """A drafter may leave its round pending after a forward; the next forward
    finishes it itself, and every other forward-thread task finishes it
    first."""
    trace: list = []
    handle = _handle(trace, fence_l2_transfers_before_forward=False)
    handle._executor.complete_pending_drafting = lambda: trace.append("settle")
    handle._executor.zero_cache_pages = lambda pages: trace.append("zero")
    handle._executor.execute_idle_forward = lambda dp: trace.append("idle")
    handle._executor.device_module = SimpleNamespace(
        synchronize=lambda: trace.append("synchronize")
    )

    _execute(handle, _plan(), _planned(num_extends=0))
    assert trace == ["forward"]
    trace.clear()
    _execute(handle, _plan(pages_to_zero=[3]), _planned(num_extends=0))
    assert trace == ["settle", "zero", "forward"]
    trace.clear()
    handle.run_idle_forward(None)
    handle.synchronize()
    handle.run_remote_prefill_landing(None, 4)
    assert trace == ["settle", "idle", "settle", "synchronize", "settle", ("ready", 4)]


# ----------------------------------------------------------------------
# Memory-saver release/wake: what surrounds the unmap, in order.
# ----------------------------------------------------------------------


class _SleepArena:
    def __init__(self, trace) -> None:
        self._trace = trace

    def synchronize(self) -> None:
        self._trace.append("arena.synchronize")


class _SleepPool:
    def __init__(self, trace) -> None:
        self._trace = trace
        self.arena = _SleepArena(trace)
        self.skipped_regions = []

    def clear_kv_buffers(self, *, freshly_restored_host_regions=frozenset()) -> None:
        self.skipped_regions.append(freshly_restored_host_regions)
        self._trace.append("clear_kv_buffers")


class _SleepDeviceModule:
    def __init__(self, trace) -> None:
        self._trace = trace

    def synchronize(self) -> None:
        self._trace.append("device.synchronize")

    def empty_cache(self) -> None:
        self._trace.append("device.empty_cache")


class _SleepExecutor:
    """Only what the release/wake operations read off the executor."""

    def __init__(self, trace) -> None:
        self.device = "cpu"
        self.config = SimpleNamespace(enforce_eager=False)
        self.device_module = _SleepDeviceModule(trace)
        self.token_to_kv_pool = _SleepPool(trace)
        self.model_runner = None
        self.draft_model_runner = None
        self.attn_backend = None
        self.draft_attn_backend = None

    def complete_pending_drafting(self) -> None:
        # No drafter.
        pass


class _RegisteringDecodePeer:
    """A decode-role peer: what a sleep release asks of it."""

    mode = "decode"

    def __init__(self, trace) -> None:
        self._trace = trace

    def execute(self, op, *, landing_fences, fence_device=None) -> None:
        del landing_fences, fence_device
        self._trace.append(("receive", op))

    def release_cache_registration(self) -> None:
        self._trace.append("peer.deregister")

    def restore_cache_registration(self) -> None:
        self._trace.append("peer.register")


def test_kv_release_quiesces_copies_and_deregisters_the_peer():
    trace = []
    handle = DeviceHandle(
        _SleepExecutor(trace),
        kv_transfer=_RegisteringDecodePeer(trace),
        fence_l2_transfers_before_forward=False,
    )

    handle.prepare_kv_release()
    # The offload copy streams, then the device, then the registration that
    # pins the pages about to be unmapped.
    assert trace == [
        "arena.synchronize",
        "device.synchronize",
        "peer.deregister",
    ]
    trace.clear()

    handle.finish_kv_resume(synchronize_before_registration=False)
    # Zero the re-mapped garbage before a peer can write into it again.
    assert trace == ["clear_kv_buffers", "peer.register"]


def test_kv_release_frees_host_storage_after_peer_deregister():
    trace = []
    executor = _SleepExecutor(trace)
    executor.token_to_kv_pool.arena.release_host_storage = (
        lambda *, synchronized=False: trace.append(
            ("arena.release_host_storage", synchronized)
        )
    )
    handle = DeviceHandle(
        executor,
        kv_transfer=_RegisteringDecodePeer(trace),
        fence_l2_transfers_before_forward=False,
    )

    handle.prepare_kv_release()
    # Host physical pages must only be unpinned/released after RDMA MRs are gone.
    assert trace == [
        "arena.synchronize",
        "device.synchronize",
        "peer.deregister",
        ("arena.release_host_storage", True),
    ]


def test_kv_release_without_a_peer_only_quiesces_and_repairs():
    trace = []
    handle = DeviceHandle(
        _SleepExecutor(trace), fence_l2_transfers_before_forward=False
    )

    handle.prepare_kv_release()
    handle.finish_kv_resume(synchronize_before_registration=False)
    handle.synchronize()

    assert trace == [
        "arena.synchronize",
        "device.synchronize",
        "clear_kv_buffers",
        "device.synchronize",
    ]


def test_replica_kv_resume_completes_clear_before_registration_and_reply():
    trace = []
    handle = DeviceHandle(
        _SleepExecutor(trace),
        kv_transfer=_RegisteringDecodePeer(trace),
        fence_l2_transfers_before_forward=False,
    )

    with handle.complete_memory_transition():
        handle.finish_kv_resume(synchronize_before_registration=True)

    assert trace == [
        "clear_kv_buffers",
        "device.synchronize",
        "peer.register",
        "device.synchronize",
    ]


@pytest.mark.parametrize("draft", ["none", "distinct", "shared"])
def test_every_release_drops_attention_forward_caches(draft):
    """Both a KV release and a weights-only release drop the caches of past
    forwards' ordinary allocations, before the weights pause, on the target's
    attention backend and on a distinct draft backend (MTP or a block
    drafter). A draft sharing the target's backend is released once."""
    trace = []
    executor = _SleepExecutor(trace)
    executor.model_runner = SimpleNamespace(model=torch.nn.Identity())

    def backend(name):
        return SimpleNamespace(
            prepare_kv_release=lambda: trace.append(f"{name}.prepare_kv_release"),
            release_forward_caches=lambda: trace.append(
                f"{name}.release_forward_caches"
            ),
        )

    executor.attn_backend = backend("attn")
    released = ["attn"]
    if draft == "distinct":
        executor.draft_attn_backend = backend("draft")
        released.append("draft")
    elif draft == "shared":
        executor.draft_attn_backend = executor.attn_backend
    handle = DeviceHandle(executor, fence_l2_transfers_before_forward=False)
    adapter = SimpleNamespace(pause=lambda tag: trace.append(tag))
    handle.release_weights(adapter)
    for name in released:
        assert trace.count(f"{name}.release_forward_caches") == 1
        assert trace.index(f"{name}.release_forward_caches") < trace.index("weights")
    trace.clear()
    handle.prepare_kv_release()
    for name in released:
        assert trace.count(f"{name}.prepare_kv_release") == 1
        assert trace.count(f"{name}.release_forward_caches") == 1


def test_release_forward_caches_empties_resolved_write_slots():
    """release_forward_caches leaves no resolved KVP write slots on the
    backend's share. The memory-saver test in the sparse MQA PR checks the
    ordinary allocator itself."""
    from tokenspeed.runtime.layers.attention.backends.base import (
        AttentionBackend,
        SparseTopKShare,
    )

    backend = object.__new__(AttentionBackend)
    backend._sparse_topk = SparseTopKShare()
    slots = torch.arange(8)
    backend._sparse_topk.write_slots.append(
        (slots, 0, None, False, (slots, torch.ones(8, dtype=torch.bool)))
    )
    backend.release_forward_caches()
    assert backend._sparse_topk.write_slots == []


def test_host_sleep_follows_weights_and_failed_registration_blocks_wake():
    from tokenspeed.runtime.execution.weight_memory import WeightMemoryState

    trace = []
    executor = _SleepExecutor(trace)
    executor.model_runner = SimpleNamespace(model=torch.nn.Identity())
    state = WeightMemoryState(policy="cpu_backup", models=[])

    def fail_restore():
        trace.append("host.restore")
        raise RuntimeError("Host registration failed")

    handle = DeviceHandle(
        executor,
        weight_memory=state,
        host_cache_sleep=SimpleNamespace(
            release=lambda: trace.append("host.release"), restore=fail_restore
        ),
        fence_l2_transfers_before_forward=False,
    )
    adapter = SimpleNamespace(
        pause=lambda tag: trace.append(tag), resume=lambda tag: trace.append(tag)
    )
    handle.prepare_kv_release()
    assert "host.release" not in trace
    trace.clear()
    handle.release_weights(adapter)
    assert trace == ["device.synchronize", "host.release", "weights"]
    trace.clear()
    with pytest.raises(RuntimeError, match="Host registration failed"):
        handle.resume_weights(adapter)
    assert trace == ["weights", "host.restore"]
    assert state.failed and not state.resident
    with pytest.raises(RuntimeError, match="weight transition failed"):
        state.require_usable()
    with pytest.raises(RuntimeError, match="weight transition failed"):
        state.before_kv_resume()


@pytest.mark.parametrize("host_sleep", [False, True])
def test_release_and_resume_weights_manage_moe_external_storage(
    monkeypatch, host_sleep
):
    from tokenspeed_kernel.ops.communication.peer_weights import PreparedExpertWeights

    from tokenspeed.runtime.execution.weight_memory import WeightMemoryState
    from tokenspeed.runtime.layers.moe import expert as expert_module
    from tokenspeed.runtime.layers.moe.expert import MoELayer

    trace = []

    class _RecordingStorage:
        def __init__(self, label: str) -> None:
            self._label = label

        def release_storage(self, *, backup: bool) -> None:
            trace.append((self._label, "release", backup))

        def resume_storage(self, *, backup: bool) -> None:
            trace.append((self._label, "resume", backup))

    class _RecordingAdapter:
        def pause(self, *, tag: str) -> None:
            trace.append(("adapter.pause", tag))

        def resume(self, *, tag: str) -> None:
            trace.append(("adapter.resume", tag))

    storages = {
        0: _RecordingStorage("target"),
        1: None,
        2: _RecordingStorage("draft"),
    }
    monkeypatch.setattr(
        expert_module,
        "kernel_moe_plan",
        lambda *args, **kwargs: {
            "apply_kernel_name": "test_dual_domain",
            "solution": "flashinfer_dual_domain",
            "a2a_backend": "none",
            "dispatch_mode": "none",
        },
    )
    monkeypatch.setattr(
        expert_module, "create_layer_weights", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        expert_module,
        "kernel_moe_process_weights",
        lambda plan, module, **kwargs: PreparedExpertWeights(
            layout="test-localized",
            shards=(),
            storage=storages[module.layer_index],
        ),
    )

    def _make_moe(layer_index: int) -> MoELayer:
        layer = MoELayer(
            top_k=2,
            num_experts=4,
            hidden_size=16,
            intermediate_size=16,
            quant_config=None,
            layer_index=layer_index,
            a2a_backend="none",
        )
        layer.process_weights_after_loading(layer)
        return layer

    target_model = torch.nn.Sequential(_make_moe(0), _make_moe(1))
    draft_model = torch.nn.Sequential(_make_moe(2))
    assert target_model[0].weight_storage is storages[0]
    assert target_model[1].weight_storage is None
    assert draft_model[0].weight_storage is storages[2]

    executor = _SleepExecutor(trace)
    executor.model_runner = SimpleNamespace(model=target_model)
    executor.draft_model_runner = SimpleNamespace(model=draft_model)
    adapter = _RecordingAdapter()

    class _HostPool:
        def release(self):
            trace.append("host.release")

        def restore(self):
            trace.append("host.restore")

    handle = DeviceHandle(
        executor,
        weight_memory=WeightMemoryState(policy="cpu_backup", models=[]),
        host_cache_sleep=_HostPool() if host_sleep else None,
        fence_l2_transfers_before_forward=False,
    )

    for _ in range(2):
        trace.clear()
        handle.release_weights(adapter)
        assert trace == [
            "device.synchronize",
            *(["host.release"] if host_sleep else []),
            ("target", "release", True),
            ("draft", "release", True),
            ("adapter.pause", "weights"),
        ]
        trace.clear()
        handle.resume_weights(adapter)
        assert trace == [
            ("adapter.resume", "weights"),
            ("target", "resume", True),
            ("draft", "resume", True),
            *(["host.restore"] if host_sleep else []),
        ]


@pytest.mark.skipif(
    os.environ.get("RUN_NPU_MEMORY_SAVER_TESTS") != "1",
    reason="requires an exclusively assigned NPU",
)
def test_ascend_weights_only_sleep_keeps_cache_pages_usable():
    from tokenspeed.runtime.execution.ascend_memory_saver_device import (
        AscendMemorySaverDeviceHandle,
    )
    from tokenspeed.runtime.execution.weight_memory import WeightMemoryState
    from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
        CacheFieldSpec,
        pack,
    )

    torch.npu.set_device(0)
    group = CacheGroupSpec("kv", "full_history", 16, 1, replayable=False)
    field = CacheFieldSpec("data", "kv.0", (16, 8), "float16")
    layout = pack([(group, (field,))], prefix_granularity=16)
    arena = CacheArena(
        layout.bind(4),
        "npu",
        cache_group_specs=(group,),
        enable_memory_saver=True,
        backup_device_kv=True,
    )
    saver = arena.memory_saver_adapter
    with saver.region(tag="weights", enable_cpu_backup=True):
        weight = torch.full((16,), 17, device="npu")

    executor = _SleepExecutor([])
    executor.model_runner = SimpleNamespace(memory_saver_adapter=saver)
    executor.device = "npu"
    executor.device_module = torch.npu
    executor.copy_cache_pages = arena.copy_blocks
    executor.zero_cache_pages = lambda pages: arena.zero_blocks(
        {group: np.asarray(ids, np.int32) for group, ids in pages.items()}
    )
    handle = AscendMemorySaverDeviceHandle(
        executor,
        weight_memory=WeightMemoryState(policy="cpu_backup", models=[]),
        fence_l2_transfers_before_forward=False,
    )
    plan = _plan(pages_to_copy={"kv": [(1, 2)]}, pages_to_zero=[1])
    pages = arena.field("data").view(-1, 16, 8)
    pages[1].fill_(5)
    pages[2].zero_()
    try:
        handle.release_weights(saver)
        with pytest.raises(RuntimeError, match="weights"):
            handle.run_idle_forward(None)
        handle.execute(plan, None, cache_ops=())
        torch.testing.assert_close(
            pages[1].cpu(), torch.zeros(16, 8, dtype=pages.dtype)
        )
        torch.testing.assert_close(
            pages[2].cpu(), torch.full((16, 8), 5, dtype=pages.dtype)
        )
        saver.pause("kv_cache")
        with pytest.raises(RuntimeError, match="kv_cache"):
            handle.execute(plan, None, cache_ops=())
        saver.pause("acl_graph")
        saver.resume("kv_cache")
        # The copy uses resident geometry and restored KV even with the graph asleep.
        torch.testing.assert_close(
            pages[2].cpu(), torch.full((16, 8), 5, dtype=pages.dtype)
        )
        pages[1].fill_(9)
        handle.execute(plan, None, cache_ops=())
        torch.testing.assert_close(
            pages[2].cpu(), torch.full((16, 8), 9, dtype=pages.dtype)
        )
        handle.resume_weights(saver)
    finally:
        saver.resume()
    torch.testing.assert_close(weight.cpu(), torch.full((16,), 17))


@pytest.mark.parametrize(
    ("policy", "stale", "clear"),
    [
        ("cpu_backup", False, False),
        ("cpu_backup", True, True),
        ("discard", False, True),
    ],
)
def test_ascend_kv_resume_keeps_fresh_host_regions(policy, stale, clear):
    from tokenspeed.runtime.execution.ascend_memory_saver_device import (
        AscendMemorySaverDeviceHandle,
    )

    executor = _SleepExecutor([])
    handle = AscendMemorySaverDeviceHandle(
        executor,
        weight_memory=SimpleNamespace(policy=policy),
        fence_l2_transfers_before_forward=False,
    )
    handle._stale_kv_backup = stale
    restored = frozenset({"host-kv"})
    handle._restore_kv_contents(freshly_restored_host_regions=restored)
    assert executor.token_to_kv_pool.skipped_regions == ([restored] if clear else [])
    assert not handle._stale_kv_backup


def test_ascend_saver_forwards_replay_retirement():
    from tokenspeed.runtime.execution.ascend_memory_saver_device import (
        AscendMemorySaverDeviceHandle,
    )

    executor = _SleepExecutor([])
    saver = SimpleNamespace(assert_active=mock.Mock())
    executor.model_runner = SimpleNamespace(memory_saver_adapter=saver)
    handle = AscendMemorySaverDeviceHandle(
        executor, fence_l2_transfers_before_forward=False
    )
    with mock.patch.object(handle, "retire_replay") as retire:
        handle.execute(
            _plan(), None, cache_ops=(), retirement_slots=[2], retirement_id=9
        )
    saver.assert_active.assert_called_once_with()
    retire.assert_called_once_with(9, [2])


@pytest.mark.parametrize("operation", ["plan_without_forward", "idle_forward"])
def test_ascend_saver_refuses_to_launch_with_unavailable_pools(operation):
    from tokenspeed.runtime.execution.ascend_memory_saver_device import (
        AscendMemorySaverDeviceHandle,
    )
    from tokenspeed.runtime.execution.weight_memory import WeightMemoryState

    class UnavailableMemorySaver:
        def assert_active(self):
            raise RuntimeError("Memory is unavailable")

    executor = _SleepExecutor([])
    executor.model_runner = SimpleNamespace(
        memory_saver_adapter=UnavailableMemorySaver()
    )
    handle = AscendMemorySaverDeviceHandle(
        executor,
        weight_memory=WeightMemoryState(policy="cpu_backup", models=[]),
        fence_l2_transfers_before_forward=False,
    )

    with pytest.raises(RuntimeError, match="Memory is unavailable"):
        if operation == "plan_without_forward":
            handle.execute(
                None, None, cache_ops=(), retirement_slots=[2], retirement_id=9
            )
        else:
            handle.run_idle_forward(None)


@pytest.mark.parametrize(
    "device_type,enforce_eager,hip",
    [
        ("cpu", False, None),
        ("cuda", False, None),
        ("cuda", True, None),
        ("cuda", False, "6.4"),
        ("cuda", True, "6.4"),
    ],
)
def test_nccl_suspend_and_resume_reach_the_communicators(
    monkeypatch, device_type, enforce_eager, hip
):
    from tokenspeed.runtime.execution import device as device_module

    trace = []
    monkeypatch.setattr(
        device_module, "suspend_nccl_communicators", lambda: trace.append("suspend")
    )
    monkeypatch.setattr(
        device_module, "resume_nccl_communicators", lambda: trace.append("resume")
    )
    handle = DeviceHandle(
        _SleepExecutor(trace), fence_l2_transfers_before_forward=False
    )
    handle._forward_device = torch.device(device_type)
    handle._executor.config.enforce_eager = enforce_eager
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(
        torch._C,
        "_cuda_clearCublasWorkspaces",
        lambda: trace.append("cuBLAS.clear"),
        raising=False,
    )
    monkeypatch.setattr(
        device_module, "trim_cuda_stack", lambda: trace.append("stack.trim") or 2048
    )
    monkeypatch.setattr(
        device_module,
        "restore_cuda_stack",
        lambda limit: trace.append(("stack.restore", limit)),
    )

    handle.suspend_nccl()
    handle.resume_nccl()

    expected = ["device.synchronize", "suspend"]
    if device_type == "cuda" and enforce_eager:
        expected += ["device.synchronize", "cuBLAS.clear"]
    expected.append("device.empty_cache")
    if device_type == "cuda" and hip is None:
        expected += ["stack.trim", ("stack.restore", 2048)]
    assert trace == [*expected, "resume"]


@pytest.mark.parametrize("fence", [True, "decode"])
def test_cooperative_forward_fences_l2_transfers(wire_ops, fence):
    """Cooperative rounds fence pending transfers before active and idle launches."""
    trace: list = []
    store, load = _WriteBackOp("store"), _LoadBackOp("load")
    l2 = SimpleNamespace(
        submit_write_backs=lambda ops, *, prerequisite_stream, fence_stream: (
            trace.append(("write_backs", ops))
        ),
        submit_load_backs=lambda ops, *, prerequisite_stream: trace.append(
            ("load_backs", ops)
        ),
        fence_pending_transfers=lambda stream: trace.append(("fence_l2", stream)),
    )

    unisolated = _handle(
        trace,
        host_cache_executor=l2,
        fence_l2_transfers_before_forward=False,
    )
    _execute(unisolated, _plan(cache=[store, load]), _planned(num_extends=0))
    assert ("fence_l2", unisolated._executor.default_stream) not in trace

    trace.clear()
    isolated = _handle(
        trace,
        host_cache_executor=l2,
        fence_l2_transfers_before_forward=fence,
    )
    default = isolated._executor.default_stream

    # Idle/no-forward plans leave async L2 transfers running asynchronously.
    _execute(isolated, _plan(cache=[store, load]), None)
    assert ("fence_l2", default) not in trace

    # A round with a forward fences pending transfers before forward launch.
    trace.clear()
    _execute(isolated, _plan(cache=[store, load]), _planned(num_extends=0))
    assert trace == [
        ("write_backs", (store, load)),
        ("default waits", "execution-stream"),
        ("load_backs", (store, load)),
        ("fence_l2", default),
        "forward",
    ]

    # Even with empty cache_ops, residual transfers from prior rounds fence.
    trace.clear()
    _execute(isolated, _plan(cache=[]), _planned(num_extends=0))
    assert trace == [("load_backs", ()), ("fence_l2", default), "forward"]

    # A round with prompt rows leaves its load pending under "decode"; the next
    # decode round, which has no transfer of its own, waits for it.
    trace.clear()
    _execute(isolated, _plan(cache=[load]), _planned(num_extends=1))
    assert (("fence_l2", default) in trace) is (fence is True)
    trace.clear()
    _execute(isolated, _plan(cache=[]), _planned(num_extends=0))
    assert trace == [("load_backs", ()), ("fence_l2", default), "forward"]

    # DP-idle rounds participate in MegaMoE collectives and fence as well.
    trace.clear()
    isolated._executor.execute_idle_forward = lambda dp_metadata: trace.append(
        ("idle_forward", dp_metadata)
    )
    isolated.run_idle_forward("dp-meta")
    assert trace == [("fence_l2", default), ("idle_forward", "dp-meta")]


@pytest.mark.parametrize(
    ("moe_backend", "draft_moe_backend", "expected"),
    [
        ("mega_moe", None, True),
        ("deep_gemm_mega_moe", None, True),
        ("gluon_petit", None, True),
        ("flashinfer_trtllm", "mega_moe", True),
        ("flashinfer_trtllm", "deep_gemm_mega_moe", True),
        ("flashinfer_trtllm", "gluon_petit", True),
        ("auto", None, False),
        ("flashinfer_trtllm", "auto", False),
    ],
)
def test_l2_transfer_fence_detects_target_and_draft_backends(
    moe_backend: str, draft_moe_backend: str | None, expected: bool
) -> None:
    """Cooperative MegaMoE detection covers target and draft backends."""
    assert _fence_for(moe_backend, draft_moe_backend) is expected


def _fence_for(moe_backend, draft_moe_backend=None, *, target=None, draft=None):
    """The fence of a server; ``target`` and ``draft`` name the architectures
    under ``--decode-monokernel``."""
    from tokenspeed.runtime.execution.device import _l2_transfer_fence
    from tokenspeed.runtime.utils.server_args import draft_takes_decode_monokernel

    args = SimpleNamespace(
        moe_backend=moe_backend,
        draft_moe_backend=draft_moe_backend,
        decode_monokernel=target is not None,
    )
    draft_config = draft and SimpleNamespace(
        hf_text_config=SimpleNamespace(
            decode_monokernel=draft_takes_decode_monokernel(True, [target], [draft])
        )
    )
    return _l2_transfer_fence(args, draft_config)


@pytest.mark.parametrize(
    ("moe_backend", "target", "draft", "expected"),
    [
        (
            "auto",
            "GlmLoopForConditionalGeneration",
            "GlmLoopForConditionalGenerationNextN",
            True,
        ),
        ("auto", "GlmLoopForConditionalGeneration", None, "decode"),
        # DFlash2 takes monokernels with a Muse Spark target only.
        ("auto", "MuseSparkForConditionalGeneration", "DFlash2DraftModel", True),
        ("auto", "Qwen4ExpForCausalLM", "DFlash2DraftModel", "decode"),
        ("gluon_petit", "GlmLoopForConditionalGeneration", None, True),
    ],
)
def test_l2_transfer_fence_covers_prefill_with_a_monokernel_draft(
    moe_backend, target, draft, expected
):
    assert _fence_for(moe_backend, target=target, draft=draft) == expected


@pytest.fixture
def strict_sync_mode(monkeypatch):
    from tokenspeed.runtime.execution.device import arm_data_plane_sync_debug

    # Emulate CUDA's process-wide debug flag on CPU, leaving the serving
    # entry point and the allow_host_sync context manager in the test path.
    mode = 0

    def set_mode(value):
        nonlocal mode
        mode = 2 if value == "error" else value

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: mode)
    monkeypatch.setattr(torch.cuda, "set_sync_debug_mode", set_mode)
    monkeypatch.setenv("TOKENSPEED_DATA_PLANE_SYNC_DEBUG", "error")
    arm_data_plane_sync_debug("cuda")
    return lambda: mode


def test_registered_communication_owner_graph_lifetime(monkeypatch, strict_sync_mode):
    from tokenspeed.runtime.execution import device as device_module

    trace = []
    executor = _SleepExecutor(trace)
    executor.model_runner = SimpleNamespace(model=object(), dp_linear_max_tokens=None)
    executor.release_graphs = lambda: trace.append("dispose")
    executor.forget_served_inputs = lambda: None
    executor.capture_graphs = lambda **kw: trace.append("capture")
    handle = DeviceHandle(executor, fence_l2_transfers_before_forward=False)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kw: nullcontext())
    monkeypatch.setattr(
        device_module, "suspend_nccl_communicators", lambda: trace.append("suspend")
    )
    monkeypatch.setattr(
        device_module, "resume_nccl_communicators", lambda: trace.append("resume")
    )

    def release():
        assert strict_sync_mode() == 0
        trace.append("release")

    owner = SimpleNamespace(
        release=release,
        restore=lambda: trace.append("restore"),
        close=lambda: trace.append("close"),
    )
    ignored = SimpleNamespace()
    register_comm_lifecycle_owner(ignored)
    unregister_comm_lifecycle_owner(ignored)
    unregister_comm_lifecycle_owner(ignored)
    register_comm_lifecycle_owner(owner)
    register_comm_lifecycle_owner(owner)
    try:
        for _ in range(2):
            handle.suspend_nccl()
            unregister_comm_lifecycle_owner(owner)
            register_comm_lifecycle_owner(ignored)
            handle.resume_nccl()
            handle.finish_memory_resume()
            unregister_comm_lifecycle_owner(ignored)
            register_comm_lifecycle_owner(owner)
            handle.finish_memory_resume()
            assert strict_sync_mode() == 2
        handle.shutdown_model()
        handle.shutdown_model()
    finally:
        unregister_comm_lifecycle_owner(ignored)
        unregister_comm_lifecycle_owner(owner)
    transitions = [op for op in trace if not op.startswith("device.")]
    assert transitions == [
        "dispose",
        "release",
        "suspend",
        "resume",
        "restore",
        "capture",
    ] * 2 + ["dispose", "close"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prefill_recapture_keeps_layerwise_progress(monkeypatch):
    from tokenspeed.runtime.execution import device as device_module
    from tokenspeed.runtime.pd.utils import StepCounter

    counter = StepCounter("cuda", torch.cuda.current_device())
    executor = _SleepExecutor([])
    executor.attn_backend = SimpleNamespace(step_counter=counter)
    executor.model_runner = SimpleNamespace(model=object(), dp_linear_max_tokens=None)
    executor.release_graphs = lambda: None
    executor.forget_served_inputs = lambda: None

    def capture_graphs(**kwargs):
        # Emulate an eager attention break during graph reconstruction.
        executor.attn_backend.step_counter.record_cache()

    executor.capture_graphs = capture_graphs
    handle = DeviceHandle(
        executor,
        kv_transfer=SimpleNamespace(mode="prefill"),
        fence_l2_transfers_before_forward=False,
    )
    monkeypatch.setattr(device_module, "suspend_nccl_communicators", lambda: None)
    monkeypatch.setattr(device_module, "resume_nccl_communicators", lambda: None)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kw: nullcontext())
    owner = SimpleNamespace(release=lambda: None, restore=lambda: None)
    register_comm_lifecycle_owner(owner)
    try:
        for expected in (1, 2):
            counter.record_cache()
            torch.cuda.synchronize()
            handle.suspend_nccl()
            handle.resume_nccl()
            handle.finish_memory_resume()
            torch.cuda.synchronize()
            assert counter.h_ready_cache_step.item() == expected
            assert counter.d_ready_cache_step.item() == expected
    finally:
        unregister_comm_lifecycle_owner(owner)


def _projection_handle(trace, record):
    executor = _SleepExecutor([])
    executor.model_runner = SimpleNamespace(
        dp_linear_max_tokens=32,
        release_dp_linear_communication=lambda: record("release projection"),
        prepare_dp_linear_communication=lambda capacity: record(("prepare", capacity)),
    )
    executor.release_graphs = lambda: trace.append("dispose")
    executor.forget_served_inputs = lambda: trace.append("forget")
    executor.capture_graphs = lambda **kw: record("capture")
    return DeviceHandle(executor, fence_l2_transfers_before_forward=False)


@pytest.mark.parametrize("retry", [False, True], ids=["wake", "retry-then-wake"])
@pytest.mark.parametrize("failure", ["release", "dispose"])
def test_communication_owner_release_failure(
    monkeypatch, strict_sync_mode, retry, failure
):
    from tokenspeed.runtime.execution import device as device_module

    trace = []
    handle = _projection_handle(trace, trace.append)

    def attempt(step):
        trace.append(step)
        if step == failure and trace.count(step) == 1:
            raise RuntimeError(f"{step} failed")

    owner = SimpleNamespace(
        release=lambda: attempt("release"), restore=lambda: trace.append("restore")
    )
    replacement = SimpleNamespace(
        release=lambda: pytest.fail("unexpected release"),
        restore=lambda: pytest.fail("unexpected restore"),
    )
    monkeypatch.setattr(handle._executor, "release_graphs", lambda: attempt("dispose"))
    monkeypatch.setattr(device_module, "suspend_nccl_communicators", lambda: None)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kw: nullcontext())
    votes = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(
        "tokenspeed.runtime.distributed.process_group_manager.process_group_manager",
        mock.Mock(),
    )
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda value, **kw: votes.append(value.item())
    )

    register_comm_lifecycle_owner(owner)
    try:
        with pytest.raises(RuntimeError, match=f"{failure} failed"):
            handle.suspend_nccl()
        assert strict_sync_mode() == 2
        expected = ["dispose"] if failure == "dispose" else ["dispose", "release"]
        assert trace == expected
        unregister_comm_lifecycle_owner(owner)
        register_comm_lifecycle_owner(replacement)
        if retry:
            votes.clear()
            handle._executor.model_runner.dp_linear_max_tokens = None
            handle.suspend_nccl()
            handle.suspend_nccl()
            assert votes == [0, 0]  # Only the graph and owner failure votes.
            expected += ["dispose", "release", "release projection"]
        handle.finish_memory_resume()
        handle.finish_memory_resume()
        assert trace == expected + ["restore", ("prepare", 32), "forget", "capture"]
        assert strict_sync_mode() == 2
    finally:
        unregister_comm_lifecycle_owner(replacement)
        unregister_comm_lifecycle_owner(owner)


def test_communication_owner_multiple_failures(monkeypatch, caplog):
    from tokenspeed.runtime.execution import device as device_module

    monkeypatch.setattr(device_module.logger, "handlers", [caplog.handler])
    caplog.set_level("INFO", logger=device_module.logger.name)
    trace = []
    handle = _projection_handle(trace, trace.append)

    def fail(name):
        raise ValueError(name)

    owners = [
        SimpleNamespace(
            release=functools.partial(fail, name), restore=functools.partial(fail, name)
        )
        for name in ("first", "second")
    ]
    for owner in owners:
        register_comm_lifecycle_owner(owner)
    try:
        for phase, transition in (
            ("release", handle.suspend_nccl),
            ("restore", handle.finish_memory_resume),
        ):
            with pytest.raises(
                ExceptionGroup, match=f"communication lifecycle {phase} failed"
            ) as exc:
                transition()
            assert [str(error) for error in exc.value.exceptions] == ["first", "second"]
        assert trace == ["dispose"]
        messages = [m for m in caplog.messages if "memory resume rank=" in m]
        for stage in (
            "owner[0].SimpleNamespace",
            "owner[1].SimpleNamespace",
            "owner_agreement",
        ):
            events = [m for m in messages if f"pid={os.getpid()} stage={stage} " in m]
            assert len(events) == 2
            assert events[0].endswith(" start")
            assert "end success=False elapsed_ms=" in events[1]
    finally:
        for owner in owners:
            unregister_comm_lifecycle_owner(owner)


def _asymmetric_owner_worker(rank, port):
    from tokenspeed.runtime.execution import device as device_module

    dist = torch.distributed
    dist.init_process_group(
        "gloo",
        store=dist.TCPStore("127.0.0.1", port, is_master=False),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    trace = []

    def collective(step):
        trace.append(step)
        dist.barrier()

    handle = _projection_handle(trace, collective)

    def fail_once(phase):
        trace.append(phase)
        if trace.count(phase) == 1:
            raise ValueError(f"local {phase} failure")

    local = SimpleNamespace(
        release=lambda: fail_once("release"), restore=lambda: fail_once("restore")
    )
    shared = SimpleNamespace(
        release=lambda: collective("shared release"),
        restore=lambda: collective("shared restore"),
    )
    if rank == 0:
        handle._executor.release_graphs = lambda: fail_once("graph release")
        register_comm_lifecycle_owner(local)
    register_comm_lifecycle_owner(shared)
    try:
        with mock.patch.object(
            device_module, "suspend_nccl_communicators"
        ), mock.patch.object(torch.random, "fork_rng", return_value=nullcontext()):
            if rank == 0:
                graph_error = pytest.raises(
                    ValueError, match="local graph release failure"
                )
            else:
                graph_error = pytest.raises(
                    RuntimeError,
                    match="peer rank failed during communication lifecycle graph release",
                )
            with graph_error:
                handle.suspend_nccl()
            assert trace == (["graph release"] if rank == 0 else ["dispose"])
            for phase, transition in (
                ("release", handle.suspend_nccl),
                ("restore", handle.finish_memory_resume),
            ):
                local_rank = rank == 0
                message = (
                    f"local {phase} failure"
                    if local_rank
                    else f"peer rank failed during communication lifecycle {phase}"
                )
                with pytest.raises(
                    ValueError if local_rank else RuntimeError, match=message
                ):
                    transition()
                assert trace[-1] == f"shared {phase}"
                projection = (
                    "release projection" if phase == "release" else ("prepare", 32)
                )
                assert projection not in trace
                assert "capture" not in trace
                transition()
            assert trace.count("release projection") == 1
            assert trace[-3:] == [("prepare", 32), "forget", "capture"]
    finally:
        unregister_comm_lifecycle_owner(shared)
        unregister_comm_lifecycle_owner(local)
        dist.destroy_process_group()


def test_communication_owner_asymmetric_failure():
    # The store listens here, so no other process can take its port before the
    # workers start.
    store = torch.distributed.TCPStore(
        "127.0.0.1", 0, is_master=True, wait_for_workers=False
    )
    torch.multiprocessing.spawn(_asymmetric_owner_worker, args=(store.port,), nprocs=2)


@pytest.mark.parametrize("fail_drain", [False, True])
@pytest.mark.parametrize("fail_weights", [False, True])
@pytest.mark.parametrize("fail_first_close", [False, True])
def test_shutdown_model_with_strict_sync_debug(
    strict_sync_mode, fail_first_close, fail_weights, fail_drain
):
    from tokenspeed.runtime.layers.moe.peer_weights import PeerWeightOwner

    trace = []

    class Model(PeerWeightOwner):
        def close_peer_weights(self):
            trace.append("weights")
            if fail_weights:
                raise RuntimeError("weights close failed")

        def peer_weights_controller(self):
            return None

    executor = _SleepExecutor(trace)
    executor.model_runner = SimpleNamespace(model=Model())
    executor.release_graphs = lambda: trace.append("dispose")
    handle = DeviceHandle(executor, fence_l2_transfers_before_forward=False)

    if fail_drain:

        def fail(step):
            trace.append(step)
            raise RuntimeError(step)

        handle.synchronize = lambda: fail("sync")
        executor.release_graphs = lambda: fail("dispose")

    def close(name):
        assert strict_sync_mode() == 0
        trace.append(name)
        if name == "first" and fail_first_close:
            raise RuntimeError("first close failed")

    owners = [
        SimpleNamespace(close=functools.partial(close, name))
        for name in ("first", "second")
    ]
    for owner in owners:
        register_comm_lifecycle_owner(owner)
    try:
        if fail_first_close or fail_drain:
            with pytest.raises(ExceptionGroup) as exc:
                handle.shutdown_model()
            expected = ["sync", "dispose"] if fail_drain else []
            if fail_first_close:
                expected.append("first close failed")
            if fail_weights:
                expected.append("weights close failed")
            assert [str(error) for error in exc.value.exceptions] == expected
        elif fail_weights:
            with pytest.raises(RuntimeError, match="weights close failed"):
                handle.shutdown_model()
        else:
            handle.shutdown_model()
        assert all(owner not in comm_lifecycle_owners() for owner in owners)
        assert trace[-4:] == ["dispose", "first", "second", "weights"]
        assert strict_sync_mode() == 2
    finally:
        for owner in owners:
            unregister_comm_lifecycle_owner(owner)
