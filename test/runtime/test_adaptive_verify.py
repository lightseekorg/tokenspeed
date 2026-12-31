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

"""CPU policy, lifecycle, cache and layout contracts without device kernels."""

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tokenspeed.runtime.execution.adaptive_verify_layout import (
    mark_verify_live_rows,
    verify_layout_indices,
)
from tokenspeed.runtime.execution.drafter.adaptive_verify import (
    AdaptiveVerifyController,
    GlooVerifyBudgetTransport,
    VerifyBudgetPacket,
    VerifyDecision,
)
from tokenspeed.runtime.execution.drafter.verify_budget import VerifyBudgetPolicy
from tokenspeed.runtime.execution.drafter.verify_calibration import (
    VerifyCalibration,
    VerifyCalibrationCache,
    VerifyCostTable,
)
from tokenspeed.runtime.execution.drafter.verify_feedback import VerifyFeedback
from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
    TorchMemorySaverAdapter,
)


class CPUProvider:
    def __init__(self):
        self.capacity = None
        self.actual_bs = None

    def allocate(self, packet, *, graph_bs, query_capacity, actual_bs):
        self.capacity = query_capacity
        self.actual_bs = actual_bs


@dataclass
class CPUCopy:
    completed: bool = False

    def is_ready(self):
        return self.completed

    def read(self):
        assert self.completed, "pending DMA must not be read"
        return ((0.0,) * 3,) * 2, (100, 120)


def controller():
    c = AdaptiveVerifyController(
        policy=VerifyBudgetPolicy(True, 1, 4, 0.02, reserve_padding_anchors=True),
        feedback=VerifyFeedback(draft_width=3),
        costs=VerifyCostTable(),
    )
    c.costs.install(
        "default",
        (VerifyCalibration(2, 1, 200, 4, 10.0, ((4, 1.0),), 3),),
        policy_ms=0.0,
    )
    return c


def select(c, variant="default"):
    return c.select(
        (c.local_packet(2),),
        graph_bs=2,
        rank_sizes=(2,),
        reward_indices=(0,),
        replay_variant=variant,
    )


@pytest.mark.parametrize(
    "invalidate,reuse", [(False, False), (True, False), (False, True)]
)
def test_feedback_lifetime_and_cost_preservation(invalidate, reuse):
    c, copy = controller(), CPUCopy()
    c.prepare_requests(("a", "b"), (1, 2), num_extends=0)
    c.enqueue(c.feedback.snapshot(), copy)
    c.poll()
    assert len(c.pending) == 1 and select(c).reason == "feedback_unavailable"
    if invalidate:
        c.invalidate()
    ids = ("new", "b") if reuse else ("a", "b")
    if reuse:
        c.prepare_requests(ids, (1, 2), num_extends=0)
    copy.completed = True
    c.poll()
    for _ in range(2):
        c.prepare_requests(ids, (1, 2), num_extends=0)
    assert not c.pending
    assert c.costs.profiles("default")
    decision = select(c)
    if invalidate or reuse:
        assert decision.reason == "feedback_unavailable"
    else:
        assert decision == VerifyDecision(4, "packed", (100, 128))
        assert select(c, "neutral_penalty").reason == "uncalibrated"


def test_cost_variants_and_legacy_disk_identity(tmp_path):
    identity = {"model": "public", "shape": [2, 4]}
    profile = VerifyCalibration(2, 1, 200, 4, 10.0, ((4, 1.0),), 3)
    old = VerifyCalibrationCache(tmp_path, identity=identity)
    old.save((profile,))
    assert VerifyCostTable.cache(
        tmp_path, identity=identity, replay_variant="default"
    ).load() == (profile,)
    for ident, variant in [(identity, "other"), ({"model": "other"}, "default")]:
        assert (
            VerifyCostTable.cache(
                tmp_path, identity=ident, replay_variant=variant
            ).load()
            is None
        )
    c = controller()
    for variant, context in [("other", 100), ("default", 201)]:
        result = c.costs.lookup(
            variant,
            batch_size=2,
            min_context=context,
            max_context=context,
        )
        assert result is None
    with pytest.raises(ValueError, match="overlapping"):
        c.costs.install("default", (profile, profile), policy_ms=0.0)


@pytest.mark.parametrize(
    "counts,capacity", [((0, 1), 2), ((5,), 5), ((3, 3), 5), ((1,), 5)]
)
def test_layout_validation(counts, capacity):
    with pytest.raises(ValueError):
        verify_layout_indices(counts, candidate_width=4, query_capacity=capacity)


def test_live_mask_excludes_dummy_anchors_and_preserves_storage():
    starts, mask = torch.tensor([0, 2, 5, 6]), torch.empty(8, dtype=torch.bool)
    address = mask.data_ptr()
    for n, live in [(2, 5), (0, 0), (3, 6)]:
        mark_verify_live_rows(mask, starts, actual_bs=n)
        assert mask.tolist() == [True] * live + [False] * (8 - live)
        assert mask.data_ptr() == address
    assert verify_layout_indices((2, 3), candidate_width=4, query_capacity=6) == (
        [0, 1, 4, 5, 6],
        [0, 2, 5],
    )


@pytest.fixture
def dspark_class():
    from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
        DeepseekV41DSpark,
    )

    return DeepseekV41DSpark


def host_drafter(dspark_class):
    d = dspark_class.__new__(dspark_class)
    d.device = "cpu"
    d._verify_live_rows = None
    d.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False, device="cpu")
    return d


def host_budget_buffers(packet_size):
    # Host stand-in for the drafter's per-bucket ring and device budget state.
    return SimpleNamespace(
        packet=torch.empty(packet_size),
        packet_hosts=(torch.empty(packet_size),),
        packet_events=[None],
        packet_index=0,
        pending_device=deque(),
        completed_device=None,
        device_cal=None,
        valid_version=0,
    )


def test_cold_startup_restores_costs_across_context_intervals(
    monkeypatch, dspark_class
):
    from tokenspeed.runtime.execution.drafter import verify_calibration, verify_startup

    d = host_drafter(dspark_class)
    d.spec_num_tokens, d.block_size = 4, 3
    d.adaptive_verify = d._new_adaptive_verify(
        VerifyBudgetPolicy(True, 1, 4, 0.02, reserve_padding_anchors=True)
    )
    old_feedback = d.adaptive_verify.feedback
    d.tp_group = (0,)
    d.draft_model = SimpleNamespace(
        mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=1, tp_rank=0))
    )
    d.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=32))
    d._verify_budget_buffers = {1: host_budget_buffers(6)}
    d._verify_budget_graphs = {(1, 2): object()}
    d._verify_budget_counts = {}
    d.decode_graph_query_capacities = lambda bs: (2, 4)
    d._verify_cache = None
    d._cached_verify_profiles = ()
    buffers = SimpleNamespace(
        **{
            name + "_buf": torch.full((4,), -7, dtype=torch.int64)
            for name in (
                "input_ids",
                "positions",
                "req_pool_indices",
                "state_write_req_pool_indices",
                "seq_lens",
            )
        }
    )
    states = SimpleNamespace(
        future_input_map=torch.full((1, 4), -1, dtype=torch.int32),
        **{
            name: torch.zeros(1, dtype=dtype)
            for name, dtype in (
                ("valid_cache_lengths", torch.int32),
                ("spec_candidates_ready", torch.bool),
                ("stopped", torch.bool),
                ("stop_token_ids", torch.int32),
                ("token_limits", torch.int32),
            )
        },
    )
    runner = SimpleNamespace(
        disable=False,
        device="cpu",
        input_buffers=buffers,
        global_rank=0,
        vocab_size=128,
        overlap_schedule_depth=1,
        token_to_kv_pool=SimpleNamespace(
            arena=SimpleNamespace(
                cache_group_specs=(),
                cache_group_page_counts={},
                runtime_contract=SimpleNamespace(virtual_packing=False),
                zero_blocks=lambda blocks: None,
            )
        ),
        decode_graph_for_profile=lambda **kw: object(),
        decode_profile_metadata=lambda **kw: nullcontext(lambda q: None),
    )
    executor = SimpleNamespace(
        forward_step=runner,
        config=SimpleNamespace(context_len=32),
        runtime_states=states,
        slot_state_exporters=lambda: (),
        nan_guard=SimpleNamespace(flags_cpu=None, reset=lambda bs: None),
    )

    # Substitute device profiling only; execute the real host borrow/restore loop,
    # cost validation, feedback lifecycle and scratch tensor restoration.
    def measure(replay, prepare, **kwargs):
        prepare()
        assert torch.equal(states.future_input_map[0], buffers.input_ids_buf)
        return (1.0,) * kwargs["samples"]

    monkeypatch.setattr(verify_calibration, "STARTUP_CONTEXT_ENDPOINTS", (8, 16))
    monkeypatch.setattr(verify_startup, "plan_profile_cache", lambda *a, **kw: ())
    monkeypatch.setattr(verify_startup, "measure_startup_graph", measure)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    assert d.adaptive_verify.costs.policy_ms("default") is None
    d.profile_startup(executor)
    assert d._cached_verify_profiles == d.adaptive_verify.costs.profiles("default")
    assert [
        (p.min_context, p.max_context)
        for p in d.adaptive_verify.costs.profiles("default")
    ] == [
        (1, 8),
        (9, 16),
        (17, 32),
    ]
    assert d.adaptive_verify.costs.policy_ms("default") == 0.0
    assert d.adaptive_verify.feedback is old_feedback
    assert all(torch.all(value == -7) for value in vars(buffers).values())


def test_restore_calibration_is_idempotent_and_preserves_other_regions(
    monkeypatch, dspark_class
):
    d = host_drafter(dspark_class)
    d.block_size, d.spec_num_tokens = 5, 6
    d.adaptive_verify = d._new_adaptive_verify(
        VerifyBudgetPolicy(True, 1, 6, 0.02, reserve_padding_anchors=True)
    )
    d._verify_cache_initialized = True
    d._verify_budget_buffers = {}
    d.decode_graph_query_capacities = lambda bs: (12, 24)
    d._verify_budget_graphs = {(4, 12): object(), (2, 6): object()}
    existing = VerifyCalibration(4, 1, 100, 6, 10.0, ((12, 1.0),), 8)
    later = VerifyCalibration(4, 101, 200, 6, 10.0, ((12, 1.0),), 8)
    other = VerifyCalibration(2, 1, 200, 6, 10.0, ((6, 1.0),), 8)
    d.install_verify_calibration((existing, other), policy_ms=0.0)
    d._cached_verify_profiles = (existing, later)
    for _ in range(2):
        d._restore_verify_calibration(4)
        assert d.adaptive_verify.costs.profiles("default") == (existing, other, later)
    # Conflicting measurements remain invalid; only identical profiles deduplicate.
    d._cached_verify_profiles = (
        VerifyCalibration(4, 50, 150, 6, 20.0, ((12, 2.0),), 8),
    )
    with pytest.raises(ValueError, match="overlapping calibration"):
        d._restore_verify_calibration(4)
    assert d.adaptive_verify.costs.profiles("default") == (existing, other, later)


def test_local_padded_budget_uses_current_policy(dspark_class):
    d = host_drafter(dspark_class)
    d.block_size, d.spec_num_tokens = 5, 6
    d.adaptive_verify = d._new_adaptive_verify(
        VerifyBudgetPolicy(True, 4, 6, 0.02, reserve_padding_anchors=True)
    )
    d.dp_local_graph, d.adaptive_min_batch_size = True, 1
    d.adaptive_verify.policy = VerifyBudgetPolicy(
        True, 1, 6, 0.02, reserve_padding_anchors=True
    )
    d.draft_model = SimpleNamespace(
        mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=2, tp_size=1, tp_rank=0))
    )
    d._verify_budget_buffers = {4: host_budget_buffers(23)}
    d.decode_graph_query_capacities = lambda bs: (12, 24)
    d._verify_budget_graphs = {(4, 12): object()}
    d.install_verify_calibration(
        (VerifyCalibration(4, 1, 16384, 6, 100.0, ((12, 1.0),), 8),),
        policy_ms=0.0,
    )
    allocation = CPUProvider()
    d._allocate_verify_budget = allocation.allocate
    d._record_verify_budget = lambda **kw: None
    ctx = SimpleNamespace(global_bs=[4, 3], global_num_decodes=[4, 3])
    ids = list(range(3))
    d.adaptive_verify.feedback.prepare(ids, ids, num_extends=0)
    # No device budget has settled, so the host packet ring and policy decide.
    assert d.prepare_decode_graph_token_layout(ctx, actual_bs=3, padded_bs=4) == 24
    d.adaptive_verify.feedback.publish(
        d.adaptive_verify.feedback.snapshot(),
        [[0.0] * 5] * 3,
        context_lengths=[120] * 3,
    )
    for _ in range(2):
        d.adaptive_verify.feedback.prepare(ids, ids, num_extends=0)
    assert d.prepare_decode_graph_token_layout(ctx, actual_bs=3, padded_bs=4) == 12
    assert allocation.capacity == 12
    assert allocation.actual_bs == 3
    # The next decision reads the current controller policy.
    d.adaptive_verify.policy = VerifyBudgetPolicy(
        True, 4, 6, 0.02, reserve_padding_anchors=True
    )
    assert d.prepare_decode_graph_token_layout(ctx, actual_bs=3, padded_bs=4) == 24


def _worker(rank, path):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{path}",
        world_size=4,
        rank=rank,
        timeout=timedelta(seconds=30),
    )
    try:
        transport = GlooVerifyBudgetTransport(
            group=dist.group.WORLD, max_bs=2, draft_width=3
        )
        c = controller()
        scores = ((0.0,) * 3,) * 2 if rank < 2 else ()
        packet = VerifyBudgetPacket(0, len(scores), scores, (100, 120))
        # Publish genuine request feedback, then advance to the N-2 generation.
        ids, slots = (("a", "b"), (1, 2)) if rank < 2 else ((), ())
        c.prepare_requests(ids, slots, num_extends=0)
        if rank < 2:
            c.feedback.publish(
                c.feedback.snapshot(), scores, context_lengths=(100, 120)
            )
        for _ in range(2):
            c.prepare_requests(ids, slots, num_extends=0)
        selection = dict(
            graph_bs=2,
            rank_sizes=(2, 2, 0, 0),
            reward_indices=(0, 2),
            replay_variant="default",
        )
        assert (
            c.agree(transport, actual_bs=packet.actual_bs, **selection).query_capacity
            == 4
        )
        # Missing TP feedback forces every rank back to native full width.
        missing = replace(packet, round_id=1, scores=None if rank == 1 else scores)
        decision = c.select(transport.exchange(missing), **selection)
        assert (decision.query_capacity, decision.reason) == (8, "feedback_unavailable")
        # A malformed rank must still join; every rank then selects native width.
        for malformed in [((0.0,) * 3,), ((0.0,), (0.0,))]:
            bad = malformed if rank == 1 else packet.scores
            result = transport.exchange(replace(packet, round_id=2, scores=bad))
            assert c.select(result, **selection).reason == "feedback_unavailable"
        # Wrap the exactly representable tick without changing decision payloads.
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            score = ((0.123456789,) * 3,) * 2 if rank < 2 else ()
            result = transport.exchange(
                replace(packet, round_id=transport.tick_modulus + 7, scores=score)
            )
            assert (
                result[0].scores[0][0]
                == torch.tensor(0.123456789, dtype=torch.float32).item()
            )
        finally:
            torch.set_default_dtype(previous)
        # All peers inspect the gathered ticks, so every peer fails together.
        with pytest.raises(ValueError, match="round mismatch"):
            transport.exchange(replace(packet, round_id=3 if rank == 0 else 2))
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_real_gloo_exchange(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"),), nprocs=4, join=True)


@pytest.mark.parametrize("suffix", [".safetensors", ".bin", ".pt"])
def test_dspark_cache_identity_tracks_output_and_draft_weights(tmp_path, suffix):
    from tokenspeed.runtime.execution.drafter.verify_calibration import (
        dspark_calibration_model_identity,
    )

    draft = tmp_path / "draft"
    draft.mkdir()
    weights = draft / f"model{suffix}"
    weights.write_bytes(b"first")

    def cache(*, logprobs=False, revision="revision"):
        identity = dspark_calibration_model_identity(
            model=str(tmp_path / "target"),
            revision=None,
            draft_model=str(draft),
            draft_revision=revision,
            draft_uses_base=False,
            enable_output_logprobs=logprobs,
            draft_quantization=None,
        )
        return VerifyCalibrationCache(tmp_path, identity=identity)

    profile = VerifyCalibration(2, 1, 200, 4, 10.0, ((4, 1.0),), 3)
    original = cache()
    original.save((profile,))
    assert cache().load() == (profile,)
    assert cache(logprobs=True).load() is None
    assert cache(revision="other").load() is None
    replacement = draft / "replacement"
    replacement.write_bytes(b"other")
    replacement.replace(weights)
    assert cache().load() is None


@dataclass
class CPUCapturedGraph:
    """A graph handle stand-in: CPU tests cannot capture CUDA graphs."""

    replays: int = 0

    def replay(self):
        self.replays += 1


@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("release", [False, True])
def test_dspark_refcount_teardown_without_gc(dspark_class, pending, release):
    import gc
    import weakref

    from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
        _PendingVerifyFeedback,
        _VerifyBudgetBuffers,
    )

    enabled = gc.isenabled()
    gc.disable()
    try:
        d = host_drafter(dspark_class)
        d.block_size = 3
        d.adaptive_verify = d._new_adaptive_verify(
            VerifyBudgetPolicy(True, 1, 4, 0.02, reserve_padding_anchors=True)
        )
        d._verify_budget_buffers = {
            2: _VerifyBudgetBuffers(
                scores=torch.empty(2, 3),
                counts=torch.empty(2, dtype=torch.int32),
                valid=torch.empty(1, dtype=torch.bool),
                packet=torch.empty(9),
                device_decision=torch.empty(3, dtype=torch.int32),
                free_device_slots=deque(),
            )
        }
        d._verify_indptr = torch.tensor([0, 2, 4], dtype=torch.int64)
        d._verify_live_rows = torch.empty(4, dtype=torch.bool)
        d._verify_budget_graphs = {(2, 4): CPUCapturedGraph()}
        # Exercise the real upload and replay path, substituting only the GPU handle.
        d.prepare_verify_budget_layout(
            torch.arange(3, 9, dtype=torch.float32).view(2, 3),
            batch_size=2,
            query_capacity=4,
        )
        assert d._verify_budget_graphs[(2, 4)].replays == 1
        assert d._verify_budget_buffers[2].scores.tolist() == [[3, 4, 5], [6, 7, 8]]
        assert d._verify_live_rows.tolist() == [True, True, True, True]
        if pending:
            d.adaptive_verify.enqueue(
                (),
                _PendingVerifyFeedback(
                    ready=None,
                    scores=torch.zeros(2, 3),
                    contexts=torch.ones(2),
                    owner_buffers=d._verify_budget_buffers[2],
                    feedback_slot=(torch.zeros(2, 3), torch.ones(2)),
                ),
            )
        refs = [
            weakref.ref(obj)
            for obj in (
                d,
                d.adaptive_verify,
                d._verify_budget_buffers[2],
                d._verify_budget_graphs[(2, 4)],
            )
        ]
        if pending:
            refs.append(weakref.ref(d.adaptive_verify.pending[0][1]))
        if release:
            d.release_round_graphs()
            assert refs[3]() is None
        del d
        assert all(ref() is None for ref in refs)
    finally:
        if enabled:
            gc.enable()
