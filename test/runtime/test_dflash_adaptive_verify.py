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

"""Exact probability and CPU host contracts; no accelerator impersonation."""

from dataclasses import dataclass
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

from tokenspeed.runtime.execution.adaptive_verify_layout import (
    AdaptiveVerifyLayout,
    accepted_verify_rows,
)
from tokenspeed.runtime.execution.drafter.adaptive_verify import (
    AdaptiveVerifyController,
)
from tokenspeed.runtime.execution.drafter.dflash_verify import (
    DFlashVerifyState,
)
from tokenspeed.runtime.execution.drafter.verify_budget import VerifyBudgetPolicy
from tokenspeed.runtime.execution.drafter.verify_calibration import (
    VerifyCalibration,
    VerifyCostTable,
)
from tokenspeed.runtime.execution.drafter.verify_feedback import VerifyFeedback
from tokenspeed.runtime.sampling.packed_verify import (
    packed_row_coordinates,
    packed_verify_kind,
)

register_cuda_ci(est_time=60, suite="runtime-1gpu", exclusive_group="process-groups")


def layout(counts, capacity=None):
    capacity = sum(counts) if capacity is None else capacity
    rows = [r * 8 + k for r, n in enumerate(counts) for k in range(n)]
    starts = [0]
    for n in counts:
        starts.append(starts[-1] + n)
    return AdaptiveVerifyLayout(
        capacity,
        8,
        torch.tensor(starts),
        torch.tensor(rows + [0] * (capacity - len(rows))),
    )


@pytest.mark.parametrize(
    "counts,capacity",
    [([1, 7], 8), ([3, 8], 12), ([8, 1, 0], 12), ([1, 1], 4), ([0, 0], 2)],
)
def test_committed_input_rows(counts, capacity):
    l = layout(counts, capacity)
    owner, column, live = packed_row_coordinates(l.query_start_loc, capacity)
    assert l.source_rows[live].tolist() == (owner[live] * 8 + column[live]).tolist()
    for cut in range(9):
        lengths = torch.tensor([min(cut, n) for n in counts])
        committed = accepted_verify_rows(l, lengths)
        assert committed.counts.tolist() == lengths.tolist()
        for i, n in enumerate(lengths.tolist()):
            start = sum(counts[:i])
            assert committed.last_rows[i].item() == (start + n - 1 if n else -1)
    assert (
        accepted_verify_rows(l, torch.full((len(counts),), 99)).counts.tolist()
        == counts
    )


@pytest.mark.parametrize(
    "dense,sparse,expected",
    [(True, False, "dense"), (False, True, "sparse")],
)
def test_dispatch_law(dense, sparse, expected):
    assert (
        packed_verify_kind(
            dense_q=dense,
            sparse_q=sparse,
            dp_sampling=False,
            grammar=False,
        )
        == expected
    )


@pytest.mark.parametrize(
    "dense,sparse,dp,grammar",
    [
        (False, False, False, False),
        (True, True, False, False),
        (True, False, True, False),
        (True, False, False, True),
    ],
)
def test_dispatch_rejects_missing_q_or_unsupported_combinations(
    dense, sparse, dp, grammar
):
    with pytest.raises(ValueError):
        packed_verify_kind(
            dense_q=dense,
            sparse_q=sparse,
            dp_sampling=dp,
            grammar=grammar,
        )


@dataclass
class _SparseProposal:
    q: torch.Tensor
    slot: torch.Tensor
    pos: torch.Tensor


@dataclass
class Info:
    req_pool_indices: torch.Tensor
    draft_probs: torch.Tensor | None = None
    draft_q: _SparseProposal | None = None


@dataclass
class States:
    draft_probs: torch.Tensor | None = None
    future_draft_q: _SparseProposal | None = None


def test_dflash_and_dspark_choose_different_capacities_on_uneven_dp():
    from tokenspeed.runtime.distributed.mapping import Mapping

    controller, _ = DFlashVerifyState.create(
        width=6,
        max_bs=32,
        device="cpu",
        mapping=Mapping(rank=0, world_size=1),
        variants=("default",),
    )
    dspark = VerifyBudgetPolicy(True, 1, 6, 0.02, reserve_padding_anchors=True)
    # The smaller rank fits all 80 high-confidence drafts at capacity 96
    # only when the 16 padding rows do not reserve anchors.
    ranks = ([[-10.0] * 5 for _ in range(32)], [[10.0] * 5 for _ in range(16)])
    costs = dict(
        graph_batch_size=32,
        native_step_ms=10.0,
        adaptive_step_ms={96: 9.0},
        policy_ms=0.0,
    )
    assert controller.policy.select_distributed(ranks, **costs) == 96
    assert dspark.select_distributed(ranks, **costs) == 192


def controller_for(state):
    return AdaptiveVerifyController(
        policy=VerifyBudgetPolicy(
            True, 1, state.width, 0.02, reserve_padding_anchors=False
        ),
        feedback=VerifyFeedback(draft_width=state.width - 1),
        costs=VerifyCostTable(),
    )


@pytest.mark.parametrize("width", [8, 16])
@pytest.mark.parametrize("sparse", [False, True])
def test_default_state_uses_completed_feedback_and_measured_buckets(width, sparse):
    state = DFlashVerifyState(width=width, max_bs=2, device="cpu", single_rank=True)
    controller = controller_for(state)
    slots = torch.tensor([2, 0])
    q = torch.full((3, width, 2), 0.5)
    q[2, :-1, 0] = 0.99
    q[2, :-1, 1] = 0.01
    q[:, -1] = 0
    if sparse:
        states = States(
            future_draft_q=_SparseProposal(
                q=q[:, :-1],
                slot=torch.arange(width).repeat(3, 1) - 1,
                pos=torch.zeros(3, width, dtype=torch.int32),
            )
        )
    else:
        states = States(draft_probs=q)
    buffers = _StepBuffers(
        slots, torch.zeros(2 * width, dtype=torch.long), torch.full((2,), 64)
    )
    pools = _StepPools(torch.full((3,), 2), torch.ones(3))
    state.prepare_step(states, buffers, pools, bs=2, layout=None)
    scores = state.online.feedback_logits(2)
    assert (scores[0] > scores[1]).all()
    capacities = state.query_capacities(2)
    assert capacities == ((8, 12, 16) if width == 8 else (8, 16, 24, 32))
    cap0, cap1, full = capacities[-3:]
    assert full == 2 * width
    assert (cap0, cap1) == (width, 2 * (3 * width // 4))
    assert (
        state.select(controller, actual_bs=2, graph_bs=2, native_required=False) is None
    )
    for _ in range(3):
        controller.prepare_requests(["a", "b"], [2, 0], num_extends=0)
        controller.feedback.publish(
            controller.feedback.snapshot(), scores.tolist(), context_lengths=[64, 64]
        )
    assert (
        state.select(controller, actual_bs=2, graph_bs=2, native_required=False) is None
    )
    captured = state.capture_layout(batch_size=2, query_capacity=cap0)
    pointers = [
        x.data_ptr()
        for x in (captured.query_start_loc, captured.source_rows, captured.live_rows)
    ]
    controller.costs.install(
        "default",
        (VerifyCalibration(2, 1, 512, width, 10.0, ((cap0, 0.1), (cap1, 5.0)), 8),),
        policy_ms=0.0,
    )
    first = state.select(controller, actual_bs=2, graph_bs=2, native_required=False)
    assert first.query_capacity == cap0
    assert first.query_start_loc[-1] == cap0
    assert [
        x.data_ptr()
        for x in (first.query_start_loc, first.source_rows, first.live_rows)
    ] == pointers
    controller.costs.install(
        "default",
        (VerifyCalibration(2, 1, 512, width, 10.0, ((cap0, 9.0), (cap1, 0.1)), 8),),
        policy_ms=0.0,
    )
    second = state.select(controller, actual_bs=2, graph_bs=2, native_required=False)
    assert second.query_capacity == cap1
    assert (
        state.select(controller, actual_bs=2, graph_bs=2, native_required=True) is None
    )
    assert (
        state.select(controller, actual_bs=1, graph_bs=2, native_required=False) is None
    )
    controller.prepare_requests(["new", "b"], [2, 0], num_extends=0)
    assert (
        state.select(controller, actual_bs=2, graph_bs=2, native_required=False) is None
    )


@dataclass
class FeedbackBuffers:
    req_pool_indices_buf: torch.Tensor
    seq_lens_buf: torch.Tensor


def test_admission_fails_closed():
    state = DFlashVerifyState(width=8, max_bs=2, device="cpu", single_rank=True)
    adaptive = state
    with pytest.raises(ValueError, match="packed verification support"):
        adaptive.validate(
            sampler_kinds={"dense"},
            proposal_kind="dense",
            participants=(True, False),
        )
    with pytest.raises(ValueError, match="sampler"):
        adaptive.validate(
            sampler_kinds={"dense"},
            proposal_kind="sparse",
            participants=(True, True),
        )


def _distributed_state_worker(rank, path, tp_size):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=f"file://{path}",
        world_size=4,
        rank=rank,
        timeout=timedelta(seconds=30),
    )
    try:
        state = DFlashVerifyState(
            width=8,
            max_bs=2,
            device="cpu",
            single_rank=False,
            host_group=dist.group.WORLD,
            tp_size=tp_size,
            rank=rank,
            variants=("default", "filtered", "other"),
        )
        groups = [
            dist.new_group(list(range(first, first + tp_size)))
            for first in range(0, 4, tp_size)
        ]
        state.tp_group = groups[rank // tp_size]
        state.tp_leader = rank // tp_size * tp_size
        feature = torch.full((2, 7), float(rank + 1))
        surprise = feature / 2
        has_q = torch.ones(2, dtype=torch.bool)
        for tensor in (feature, surprise, has_q):
            state.broadcast(tensor)
        state.online.predict(feature, surprise, has_q)
        controller = controller_for(state)
        for _ in range(32):
            state.finish_round(
                controller,
                None,
                None,
                actual_bs=2,
                outcomes=(
                    torch.full((2,), rank % tp_size + 1),
                    torch.zeros(2, dtype=torch.bool),
                ),
                qlens=torch.full((2,), 8),
            )
        copies = [torch.empty_like(state.online.params) for _ in range(tp_size)]
        dist.all_gather(copies, state.online.params, group=state.tp_group)
        for params in copies:
            torch.testing.assert_close(params, copies[0], atol=0, rtol=0)
        assert state.online.steps_since_refit == 0
        # TP-only: each rank holds the same two requests. DP2/TP2: one
        # replica is idle. Nonleaders deliberately have no score copies.
        n = 2 if tp_size == 4 or rank < 2 else 0
        for _ in range(3):
            controller.prepare_requests(list(range(n)), list(range(n)), num_extends=0)
            if rank % tp_size == 0 and n:
                controller.feedback.publish(
                    controller.feedback.snapshot(),
                    [[3.0] * 7, [-3.0] * 7],
                    context_lengths=[64, 64],
                )
        variant = "filtered"
        controller.costs.install(
            variant,
            (VerifyCalibration(2, 1, 256, 8, 10.0, ((8, 0.1), (12, 5.0)), 8),),
            policy_ms=0.0,
        )
        selected = state.select(
            controller,
            actual_bs=n,
            graph_bs=2,
            native_required=False,
            replay_variant=variant,
        )
        assert selected.query_capacity == 8
        assert selected.replay_variant == variant
        # Capacity agreement publishes no host CSR. Current device predictions
        # determine prefixes independently of the delayed CPU packet.
        from tokenspeed.runtime.execution.drafter.verify_online import (
            prefix_lengths,
            write_prefix_layout,
        )

        predictions = torch.tensor([[0.99] * 7, [0.01] * 7])
        qlens = prefix_lengths(predictions, torch.tensor([bool(n)] * 2), 8)
        write_prefix_layout(qlens, selected)
        assert selected.query_start_loc.tolist() == ([0, 7, 8] if n else [0, 0, 0])
        assert selected.live_rows.sum().item() == (8 if n else 0)
        if tp_size == 2:
            idle = state.select(
                controller,
                actual_bs=n,
                graph_bs=2,
                native_required=False,
                replay_variant=variant if n else "default",
            )
            assert idle.query_capacity == 8
            assert idle.replay_variant == variant
        # One peer's unsupported sampling forces native globally.
        assert (
            state.select(
                controller,
                actual_bs=n,
                graph_bs=2,
                native_required=rank == 3,
                replay_variant=variant,
            )
            is None
        )
        assert (
            state.select(
                controller,
                actual_bs=n,
                graph_bs=2,
                native_required=False,
                replay_variant="other" if rank == 1 else variant,
            )
            is None
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="Gloo unavailable"
)
def test_default_state_real_gloo_agreement(tmp_path, tp_size):
    import torch.multiprocessing as mp

    mp.spawn(
        _distributed_state_worker,
        args=(str(tmp_path / "rendezvous"), tp_size),
        nprocs=4,
        join=True,
    )


def _dp8_budget_worker(rank, path):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=f"file://{path}",
        rank=rank,
        world_size=8,
        timeout=timedelta(seconds=30),
    )
    try:
        bs = 12
        state = DFlashVerifyState(
            width=8,
            max_bs=bs,
            device="cpu",
            single_rank=False,
            host_group=dist.group.WORLD,
            rank=rank,
            variants=("filtered",),
        )
        controller = controller_for(state)
        n = 0 if rank == 7 else bs - rank
        for _ in range(3):
            controller.prepare_requests(list(range(n)), list(range(n)), num_extends=0)
            if n:
                controller.feedback.publish(
                    controller.feedback.snapshot(),
                    [[0.0] * 7] * n,
                    context_lengths=[32768 + rank] * n,
                )

        def install(cost):
            controller.costs.install(
                "filtered",
                (
                    VerifyCalibration(
                        bs, 1, 65536, 8, 10.0, ((48, cost), (72, 12.0)), 8
                    ),
                ),
                policy_ms=0.0,
            )

        def select(graph_bs=bs):
            return state.select(
                controller,
                actual_bs=n,
                graph_bs=graph_bs,
                native_required=False,
                replay_variant="filtered" if n else "default",
            )

        install(11.0)
        assert select() is None and controller.round_id == 0
        install(0.1)
        # A different graph size must not let a peer skip the veto collective.
        assert select(bs + 1 if rank == 7 else bs) is None
        assert controller.round_id == 0
        layout = select()
        assert layout.query_capacity == 48
        assert layout.replay_variant == "filtered"
        assert controller.round_id == 1
        # Divergent local calibration can only force native, never deadlock.
        if rank == 2:
            install(11.0)
        assert select() is None and controller.round_id == 1
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="Gloo unavailable"
)
def test_dp8_collective_veto_and_dynamic_budget(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_dp8_budget_worker, args=(str(tmp_path / "dp8"),), nprocs=8, join=True)


def test_idle_rank_uses_agreed_packed_graph_key():
    from tokenspeed.runtime.execution.forward_step import ForwardStepRunner
    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend

    state = DFlashVerifyState(width=8, max_bs=2, device="cpu", single_rank=True)
    selected = state.allocate(graph_bs=2, query_capacity=8, replay_variant="filtered")
    runner = ForwardStepRunner.__new__(ForwardStepRunner)
    runner.max_tokens_per_req = 8
    runner.sampling_backend = None  # idle rank has no local variant
    runner.attn_backend = AttentionBackend.__new__(AttentionBackend)
    runner._decode_query_tokens = selected.query_capacity
    runner.graphs = {("filtered:query8", 2): object()}
    assert runner._cuda_graph_key(2, verify_layout=selected) == ("filtered:query8", 2)


class _ReadyEvent:
    def record(self):
        pass

    def query(self):
        return True


@dataclass
class _StepBuffers:
    req_pool_indices_buf: torch.Tensor
    input_ids_buf: torch.Tensor
    seq_lens_buf: torch.Tensor

    def verify_slots(self, slots):
        return slots


@dataclass
class _StepPools:
    top_k: torch.Tensor
    temperature: torch.Tensor


def _attach_cpu_feedback_ring(state):
    state.feedback_ring = [
        (
            torch.empty((state.active.numel(), state.width - 1), dtype=torch.float32),
            torch.empty(state.active.numel(), dtype=torch.int32),
            _ReadyEvent(),
        )
        for _ in range(3)
    ]


def _install_cheap_packed_costs(controller, *, bs, width):
    cap0 = bs * (width // 2)
    cap1 = bs * (3 * width // 4)
    controller.costs.install(
        "default",
        (VerifyCalibration(bs, 1, 512, width, 10.0, ((cap0, 0.1), (cap1, 5.0)), 8),),
        policy_ms=0.0,
    )
    return cap0


def _dense_proposal_states(width, *, high_conf=False):
    q = torch.full((2, width, 2), 0.5)
    if high_conf:
        q[:, :-1, 0] = 0.99
        q[:, :-1, 1] = 0.01
    q[:, -1] = 0.0
    return States(draft_probs=q)


def _sparse_proposal_states(width):
    q = torch.full((2, width - 1, 2), 0.5)
    slot = torch.arange(width, dtype=torch.int32).repeat(2, 1) - 1
    pos = torch.zeros((2, width), dtype=torch.int32)
    return States(future_draft_q=_SparseProposal(q=q, slot=slot, pos=pos))


def test_missing_proposal_stats_retains_native_verification():
    """With no usable calibration signal, valid is all False -> retain native."""
    width = 8
    state = DFlashVerifyState(width=width, max_bs=2, device="cpu", single_rank=True)
    _attach_cpu_feedback_ring(state)
    controller = controller_for(state)
    _install_cheap_packed_costs(controller, bs=2, width=width)
    states = States(draft_probs=None, future_draft_q=None)
    buffers = _StepBuffers(
        req_pool_indices_buf=torch.tensor([0, 1], dtype=torch.int64),
        input_ids_buf=torch.zeros(2 * width, dtype=torch.int64),
        seq_lens_buf=torch.tensor([64, 64], dtype=torch.int32),
    )
    pools = _StepPools(
        top_k=torch.tensor([20, 20], dtype=torch.int32),
        temperature=torch.tensor([1.0, 1.0], dtype=torch.float32),
    )
    initial_params = state.online.params.clone()
    state.prepare_requests(2)
    for _ in range(5):
        controller.prepare_requests(["a", "b"], [0, 1], num_extends=0)
        assert (
            state.select(controller, actual_bs=2, graph_bs=2, native_required=False)
            is None
        )
        state.prepare_step(states, buffers, pools, bs=2, layout=None)
        assert not state.online.has_q[:2].any()
        assert torch.isnan(state.online.feedback_logits(2)).all()
        state.finish_round(
            controller,
            states,
            buffers,
            actual_bs=2,
            outcomes=(
                torch.full((2,), width, dtype=torch.int32),
                torch.zeros(2, dtype=torch.bool),
            ),
            qlens=torch.full((2,), width, dtype=torch.int64),
        )
        controller.poll()
        assert controller.feedback.scores() is None
    torch.testing.assert_close(state.online.params, initial_params)


@pytest.mark.parametrize(
    "top_k,temperature,expected_has_q",
    [
        ([1, 1], [1.0, 1.0], [False, False]),
        ([20, 20], [0.0, 0.0], [False, False]),
        ([20, 1], [1.0, 1.0], [True, False]),
        ([20, 20], [1.0, 0.0], [True, False]),
    ],
)
def test_greedy_and_mixed_batches_retain_native_verification(
    top_k, temperature, expected_has_q
):
    """Greedy rows (top_k==1 or temperature<=0) never publish fixed-prior feedback."""
    width = 8
    state = DFlashVerifyState(width=width, max_bs=2, device="cpu", single_rank=True)
    _attach_cpu_feedback_ring(state)
    controller = controller_for(state)
    _install_cheap_packed_costs(controller, bs=2, width=width)
    states = _dense_proposal_states(width)
    buffers = _StepBuffers(
        req_pool_indices_buf=torch.tensor([0, 1], dtype=torch.int64),
        input_ids_buf=torch.zeros(2 * width, dtype=torch.int64),
        seq_lens_buf=torch.tensor([64, 64], dtype=torch.int32),
    )
    pools = _StepPools(
        top_k=torch.tensor(top_k, dtype=torch.int32),
        temperature=torch.tensor(temperature, dtype=torch.float32),
    )
    state.prepare_requests(2)
    for _ in range(5):
        controller.prepare_requests(["a", "b"], [0, 1], num_extends=0)
        assert (
            state.select(controller, actual_bs=2, graph_bs=2, native_required=False)
            is None
        )
        state.prepare_step(states, buffers, pools, bs=2, layout=None)
        assert state.online.has_q[:2].tolist() == expected_has_q
        fb = state.online.feedback_logits(2)
        for row_idx, has_q in enumerate(expected_has_q):
            assert bool(torch.isfinite(fb[row_idx]).all()) is has_q
        state.finish_round(
            controller,
            states,
            buffers,
            actual_bs=2,
            outcomes=(
                torch.full((2,), width, dtype=torch.int32),
                torch.zeros(2, dtype=torch.bool),
            ),
            qlens=torch.full((2,), width, dtype=torch.int64),
        )
        controller.poll()
        assert controller.feedback.scores() is None


@pytest.mark.parametrize("sparse", [False, True])
def test_sampled_speculative_requests_pack_and_calibrate_online(sparse):
    """Valid recorded proposal laws pack after warmup and refit online weights."""
    width = 8
    state = DFlashVerifyState(width=width, max_bs=2, device="cpu", single_rank=True)
    _attach_cpu_feedback_ring(state)
    controller = controller_for(state)
    cap0 = _install_cheap_packed_costs(controller, bs=2, width=width)
    states = _sparse_proposal_states(width) if sparse else _dense_proposal_states(width)
    buffers = _StepBuffers(
        req_pool_indices_buf=torch.tensor([0, 1], dtype=torch.int64),
        input_ids_buf=torch.zeros(2 * width, dtype=torch.int64),
        seq_lens_buf=torch.tensor([64, 64], dtype=torch.int32),
    )
    pools = _StepPools(
        top_k=torch.tensor([20, 20], dtype=torch.int32),
        temperature=torch.tensor([1.0, 1.0], dtype=torch.float32),
    )
    initial_params = state.online.params.clone()
    state.prepare_requests(2)
    packed_rounds = 0
    for step in range(35):
        controller.prepare_requests(["a", "b"], [0, 1], num_extends=0)
        selected = state.select(
            controller, actual_bs=2, graph_bs=2, native_required=False
        )
        if step < 2:
            assert selected is None
        else:
            assert selected is not None and selected.query_capacity == cap0
            packed_rounds += 1
        state.prepare_step(states, buffers, pools, bs=2, layout=selected)
        assert state.online.has_q[:2].all()
        assert torch.isfinite(state.online.feedback_logits(2)).all()
        qlens = (
            selected.query_start_loc.diff()
            if selected is not None
            else torch.full((2,), width, dtype=torch.int64)
        )
        state.finish_round(
            controller,
            states,
            buffers,
            actual_bs=2,
            outcomes=(
                qlens.to(torch.int32),
                torch.zeros(2, dtype=torch.bool),
            ),
            qlens=qlens,
        )
        controller.poll()
    assert packed_rounds == 33
    assert not torch.equal(state.online.params, initial_params)


def test_external_confidence_source_with_has_q_true_still_packs():
    """External confidence sources providing has_q=True continue to pack and fit."""
    width = 8
    state = DFlashVerifyState(width=width, max_bs=2, device="cpu", single_rank=True)
    _attach_cpu_feedback_ring(state)
    controller = controller_for(state)
    cap0 = _install_cheap_packed_costs(controller, bs=2, width=width)
    buffers = _StepBuffers(
        req_pool_indices_buf=torch.tensor([0, 1], dtype=torch.int64),
        input_ids_buf=torch.zeros(2 * width, dtype=torch.int64),
        seq_lens_buf=torch.tensor([64, 64], dtype=torch.int32),
    )
    feature = torch.zeros((2, width - 1), dtype=torch.float32)
    surprise = torch.zeros_like(feature)
    has_q = torch.ones(2, dtype=torch.bool)
    selected = None
    state.prepare_requests(2)
    for _ in range(3):
        controller.prepare_requests(["a", "b"], [0, 1], num_extends=0)
        selected = state.select(
            controller, actual_bs=2, graph_bs=2, native_required=False
        )
        state.online.predict(feature, surprise, has_q)
        state.finish_round(
            controller,
            States(),
            buffers,
            actual_bs=2,
            outcomes=(
                torch.tensor([3, 3], dtype=torch.int32),
                torch.zeros(2, dtype=torch.bool),
            ),
            qlens=torch.full((2,), width, dtype=torch.int64),
        )
        controller.poll()
    assert selected is not None and selected.query_capacity == cap0
    assert controller.feedback.scores() is not None


@pytest.mark.parametrize("sparse", [False, True])
def test_later_one_hot_proposal_does_not_affect_first_proposal_verification(sparse):
    """Changing a later conditional proposal (k > 0) to one-hot must not bias k = 0."""
    width = 4
    state = DFlashVerifyState(width=width, max_bs=2, device="cpu", single_rank=True)
    state.prepare_requests(2)
    packed = state.allocate(graph_bs=2, query_capacity=4)
    buffers = _StepBuffers(
        req_pool_indices_buf=torch.tensor([0, 1], dtype=torch.int64),
        input_ids_buf=torch.zeros(2 * width, dtype=torch.int64),
        seq_lens_buf=torch.tensor([64, 64], dtype=torch.int32),
    )
    pools = _StepPools(
        top_k=torch.tensor([20, 20], dtype=torch.int32),
        temperature=torch.tensor([1.0, 1.0], dtype=torch.float32),
    )

    def make_states(*, req0_k1_one_hot: bool):
        # Request 0 has a lower-confidence first proposal than request 1, so at
        # capacity=4 (2 draft slots) request 1 wins both slots and request 0's
        # first proposal is not verified. Turning request 0's k=1 conditional
        # proposal into a one-hot must not boost k=0 or flip verification of k=0.
        q = torch.zeros((2, width, 2), dtype=torch.float32)
        q[0, :-1] = torch.tensor([[0.60, 0.40], [0.60, 0.40], [0.60, 0.40]])
        q[1, :-1] = torch.tensor([[0.95, 0.05], [0.95, 0.05], [0.95, 0.05]])
        if req0_k1_one_hot:
            q[0, 1] = torch.tensor([1.0, 0.0])
        if sparse:
            slot = torch.arange(width, dtype=torch.int32).repeat(2, 1) - 1
            pos = torch.zeros((2, width), dtype=torch.int32)
            return States(
                future_draft_q=_SparseProposal(q=q[:, :-1].clone(), slot=slot, pos=pos)
            )
        return States(draft_probs=q)

    state.prepare_step(
        make_states(req0_k1_one_hot=False), buffers, pools, bs=2, layout=packed
    )
    pred0_before = state.online.pred_a[0, 0].item()
    qlens_before = packed.query_start_loc.diff().tolist()
    assert qlens_before == [1, 3]
    assert state.online.has_q[:2].tolist() == [True, True]
    assert torch.isfinite(state.online.feedback_logits(2)).all()

    state.prepare_step(
        make_states(req0_k1_one_hot=True), buffers, pools, bs=2, layout=packed
    )
    pred0_after = state.online.pred_a[0, 0].item()
    qlens_after = packed.query_start_loc.diff().tolist()
    # Position 0 prediction and verification decision are strictly unchanged.
    assert pred0_after == pred0_before
    assert qlens_after == qlens_before
    assert (qlens_after[0] >= 2) == (qlens_before[0] >= 2)
    # Earlier valid positions still update online calibration. Row-wide NaN host
    # feedback excludes request 0 from N-2 host feedback and triggers native fallback.
    assert state.online.has_q[:2].tolist() == [False, True]
    assert torch.isnan(state.online.feedback_logits(2)[0]).all()
    assert torch.isfinite(state.online.feedback_logits(2)[1]).all()
