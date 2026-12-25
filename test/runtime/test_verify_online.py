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

"""Causal calibration, exact allocation, and device replay regressions."""

import math
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

from tokenspeed.runtime.execution.drafter.dflash_verify import (
    DFlashVerifyState,
)
from tokenspeed.runtime.execution.drafter.verify_online import (
    OnlineVerifyCalibration,
    observed_labels,
    prefix_lengths,
    proposal_features,
    write_prefix_layout,
)

register_cuda_ci(est_time=30, suite="runtime-1gpu")


def test_causal_features_and_greedy_fallback():
    maximum = torch.tensor([[0.8, 1.0, 0.5], [1.0, 1.0, 1.0]])
    selected = torch.tensor([[0.2, 1e-12, 0.5], [1.0, 1.0, 1.0]])
    excluded = torch.tensor([[0.2, 1e-3, 0.5], [0.0, 0.0, 0.0]])
    f, e = proposal_features(maximum, selected, excluded, torch.tensor([True, False]))
    torch.testing.assert_close(f[0], torch.tensor([math.log(4), math.log(1000), 0.0]))
    torch.testing.assert_close(e[0], torch.tensor([0.0, math.log(4), 20.0]))
    assert f[1].tolist() == pytest.approx([0.62] * 3)
    assert e[1].tolist() == [0.0] * 3


def test_censored_correction_and_bonus():
    obs, labels = observed_labels(
        torch.tensor([True] * 5 + [False]),
        torch.tensor([False] * 4 + [True, False]),
        torch.tensor([1, 2, 3, 4, 2, 2]),
        torch.tensor([4, 2, 3, 4, 4, 4]),
        3,
    )
    assert obs.tolist() == [
        [True, False, False],
        [True, False, False],
        [True, True, False],
        [True] * 3,
        [False] * 3,
        [False] * 3,
    ]
    assert labels.tolist()[:4] == [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
    ]


@pytest.mark.parametrize("capacity", [4, 5, 8, 16])
@pytest.mark.parametrize(
    "active", [[True] * 4, [True, True, False, False], [False] * 4]
)
@pytest.mark.parametrize("tie", [False, True])
def test_exact_top_m(capacity, active, tie):
    torch.manual_seed(73)
    probs = torch.full((4, 3), 0.5) if tie else torch.rand(4, 3)
    mask = torch.tensor(active)
    got = prefix_lengths(probs, mask, capacity)
    gains = []
    expected = [int(a) for a in active]
    for r in range(4):
        survival = 1.0
        for k in range(3):
            survival *= float(probs[r, k].clamp(1e-5, 1 - 1e-4))
            if active[r]:
                gains.append((-survival, k, r))
    for _, k, r in sorted(gains)[: capacity - sum(active)]:
        expected[r] += 1
    assert got.tolist() == expected
    state = DFlashVerifyState(width=4, max_bs=4, device="cpu", single_rank=True)
    layout = state.allocate(graph_bs=4, query_capacity=capacity)
    write_prefix_layout(got, layout)
    rows = [r * 4 + k for r, n in enumerate(expected) for k in range(n)]
    assert layout.source_rows.tolist() == rows + [0] * (capacity - len(rows))
    assert layout.live_rows.sum() == len(rows)


def test_schur_matches_full_fisher_solve():
    torch.manual_seed(2)
    model = OnlineVerifyCalibration(100, 4, "cpu")
    f, e = torch.randn(100, 3), torch.rand(100, 3) * 2
    model.predict(f, e, torch.ones(100, dtype=torch.bool))
    p = model.pred_a.clone()
    # Fully accepted native rows observe all three positions.
    model.steps_since_refit.fill_(30)
    model.observe_step(
        torch.full((100,), 4), torch.zeros(100, dtype=torch.bool), torch.full((100,), 4)
    )
    design = torch.zeros(100, 3, 5)
    design[:, :, 0] = f
    design[:, :, 1] = e
    for k in range(3):
        design[:, k, 2 + k] = 1
    x = design.reshape(-1, 5).double()
    w = (p * (1 - p)).flatten().double()
    g = x.T @ (1 - p).flatten().double()
    h = x.T @ (w[:, None] * x) + torch.eye(5, dtype=torch.float64)
    step = torch.linalg.solve(h, g)
    sw = (step[0] * 300 / 350).clamp(-0.25, 0.25)
    se = (step[1] * 300 / 350).clamp(-0.25, 0.25)
    sb = ((g[2:] - h[2:, 0] * sw - h[2:, 1] * se) / h.diag()[2:] * 100 / 150).clamp(
        -0.25, 0.25
    )
    before = model.params.clone()
    model.steps_since_refit.fill_(32)
    model.refit()
    torch.testing.assert_close(
        model.params - before,
        torch.cat((sw[None], se[None], sb)).float(),
        atol=1e-6,
        rtol=1e-5,
    )
    assert model.counts.sum() == 0 and model.steps_since_refit == 0


def test_refit_guards_and_window_reset():
    model = OnlineVerifyCalibration(1, 3, "cpu")
    model.counts.fill_(1000)
    model.grad[:, 0].fill_(-1e6)
    model.steps_since_refit.fill_(32)
    model.params[0] = 0.01
    model.refit()
    assert model.params[0] == pytest.approx(0.01)
    before = model.params.clone()
    model.info[:, 0].fill_(-0.5)  # singular shared-slope Schur block
    model.steps_since_refit.fill_(32)
    model.refit()
    torch.testing.assert_close(model.params, before)
    assert torch.isfinite(model.params).all()
    assert model.info.sum() == 0


def _assert_round_feedback(controller, logits, lengths):
    _, receipt = controller.pending[-1]
    scores, context_lengths = receipt.read()
    torch.testing.assert_close(torch.tensor(scores), logits.cpu())
    assert context_lengths == lengths


def test_finish_round_copies_scores_and_context_lengths():
    from test.runtime import test_dflash_adaptive_verify as dflash_tests

    state = DFlashVerifyState(width=4, max_bs=4, device="cpu", single_rank=True)
    dflash_tests._attach_cpu_feedback_ring(state)
    controller = dflash_tests.controller_for(state)
    controller.prepare_requests(["a", "b"], [0, 1], num_extends=0)
    states = dflash_tests._dense_proposal_states(4)
    buffers = dflash_tests._StepBuffers(
        req_pool_indices_buf=torch.arange(2),
        input_ids_buf=torch.zeros(8, dtype=torch.int32),
        seq_lens_buf=torch.tensor([64, 91], dtype=torch.int32),
    )
    pools = dflash_tests._StepPools(
        top_k=torch.tensor([2, 2]), temperature=torch.ones(2)
    )
    state.prepare_requests(2)
    state.prepare_step(states, buffers, pools, bs=2, layout=None)
    state.finish_round(
        controller,
        states,
        buffers,
        actual_bs=2,
        outcomes=(torch.tensor([1, 2]), torch.tensor([False, False])),
        qlens=torch.tensor([4, 4]),
    )
    _assert_round_feedback(controller, state.online.logits[:2], [64, 91])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_graph_replay_uses_current_distribution(monkeypatch):
    monkeypatch.setenv("TOKENSPEED_JIT_COMPILE_CHECK", "error")
    import importlib.util
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[2] / "tokenspeed-kernel" / "test" / "utils.py"
    )
    spec = importlib.util.spec_from_file_location("online_kernel_test_utils", path)
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)

    from tokenspeed_kernel.ops.sampling.triton.packed_chain import _proposal_row_maxima

    state = DFlashVerifyState(width=4, max_bs=4, device="cuda", single_rank=True)
    layout = state.capture_layout(batch_size=4, query_capacity=6)
    from dataclasses import dataclass

    @dataclass
    class States:
        draft_probs: torch.Tensor
        future_draft_q: None = None

    @dataclass
    class Buffers:
        req_pool_indices_buf: torch.Tensor
        input_ids_buf: torch.Tensor
        active_request_mask_buf: torch.Tensor
        seq_lens_buf: torch.Tensor

        def verify_slots(self, slots):
            return slots

    q = torch.full((4, 4, 2), 0.5, device="cuda")
    active = torch.tensor([True, True, False, False], device="cuda")
    states = States(q)
    buffers = Buffers(
        torch.arange(4, device="cuda"),
        torch.zeros(16, dtype=torch.int32, device="cuda"),
        active,
        torch.full((4,), 64, device="cuda", dtype=torch.int32),
    )

    # The feature reader needs only the actual verifier pools, not a sampler.
    @dataclass
    class Pools:
        top_k: torch.Tensor
        temperature: torch.Tensor

    pools = Pools(torch.full((4,), 2, device="cuda"), torch.ones(4, device="cuda"))

    state.prepare_requests(2)

    def forward():
        state.prepare_step(states, buffers, pools, bs=4, layout=layout)

    forward()
    graph = torch.cuda.CUDAGraph()
    with utils.assert_no_triton_compile(_proposal_row_maxima), torch.cuda.graph(graph):
        forward()
    from test.runtime.test_dflash_adaptive_verify import controller_for

    controller = controller_for(state)
    controller.prepare_requests(["a", "b"], [0, 1], num_extends=0)
    accepted = torch.ones(2, dtype=torch.int32, device="cuda")
    ended = torch.zeros(2, dtype=torch.bool, device="cuda")
    initial_params = state.online.params.clone()
    old = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        q[0, :, 0].fill_(0.99)
        q[0, :, 1].fill_(0.01)
        q[1].fill_(0.5)
        graph.replay()
        first = layout.query_start_loc.clone()
        q[0].fill_(0.5)
        q[1, :, 0].fill_(0.99)
        q[1, :, 1].fill_(0.01)
        graph.replay()
        second = layout.query_start_loc.clone()
        state.finish_round(
            controller,
            states,
            buffers,
            actual_bs=2,
            outcomes=(accepted, ended),
            qlens=layout.query_start_loc.diff(),
        )
    finally:
        torch.cuda.set_sync_debug_mode(old)
    torch.cuda.synchronize()
    torch.testing.assert_close(state.online.params, initial_params)
    _assert_round_feedback(controller, state.online.logits[:2], [64, 64])
    assert first.tolist() != second.tolist()
    assert first[-1] == 6 and second[-1] == 6


def test_sampled_dense_and_sparse_statistics():
    from dataclasses import dataclass

    from tokenspeed.runtime.execution.drafter.dflash_verify import proposal_statistics

    @dataclass
    class Sparse:
        q: torch.Tensor
        slot: torch.Tensor
        pos: torch.Tensor

    @dataclass
    class States:
        draft_probs: torch.Tensor | None
        future_draft_q: Sparse | None

    q = torch.tensor([[[0.75, 0.25], [0.2, 0.8], [0.4, 0.6], [0.0, 0.0]]])
    tokens = torch.tensor([[1, 0, 1]])
    slots = torch.tensor([0])
    dense = proposal_statistics(States(q, None), slots, tokens, width=4)
    sparse = proposal_statistics(
        States(
            None,
            Sparse(
                q[:, :3], torch.tensor([[-1, 0, 1, 2]]), torch.tensor([[0, 1, 0, 1]])
            ),
        ),
        slots,
        tokens,
        width=4,
    )
    for x, y in zip(dense, sparse, strict=True):
        torch.testing.assert_close(x, y)
    assert dense[1].tolist()[0] == pytest.approx([0.25, 0.2, 0.6])
    missing = proposal_statistics(States(None, None), slots, tokens, width=4)
    assert not missing[-1].any()
    q[0, 0] = torch.tensor([1.0, 0.0])
    assert not proposal_statistics(States(q, None), slots, tokens, width=4)[-1][0, 0]


def _release_resume_online():
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.named_region("runtime_states"):
        state = DFlashVerifyState(width=4, max_bs=4, device="cuda", single_rank=True)
    with saver.named_region("executor_inputs"):
        probs = torch.full((4, 3), 0.6, device="cuda")
        active = torch.ones(4, dtype=torch.bool, device="cuda")
        accepted = torch.full((4,), 3, device="cuda", dtype=torch.int32)
        ended = torch.zeros(4, device="cuda", dtype=torch.bool)
        qlens = torch.full((4,), 4, device="cuda", dtype=torch.int64)
    layout = state.allocate(graph_bs=4, query_capacity=8)
    model = state.online
    for bs in (1, 4, 2):
        model.predict(probs[:bs], probs[:bs], active[:bs])
        model.observe_step(accepted[:bs], ended[:bs], qlens[:bs])
        write_prefix_layout(prefix_lengths(probs, active, 8), layout)
        tensors = [
            state.starts,
            state.rows,
            state.live,
            *[v for v in vars(model).values() if isinstance(v, torch.Tensor)],
        ]
        for _ in range(3):
            torch.cuda.synchronize()
            retained = [(t, t.data_ptr(), t.cpu()) for t in tensors]
            torch.cuda.empty_cache()
            saver.pause()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            ordinary = sum(
                s["total_size"]
                for s in torch.cuda.memory_snapshot()
                if tuple(s["segment_pool_id"]) == (0, 0)
            )
            assert ordinary == 0, ordinary
            saver.resume()
            for tensor, ptr, ref in retained:
                assert tensor.data_ptr() == ptr
                torch.testing.assert_close(tensor.cpu(), ref, atol=0, rtol=0)
            # Resumed data still determines the same valid layout.
            write_prefix_layout(prefix_lengths(probs, active, 8), layout)
            assert layout.query_start_loc[-1] == 8


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires CUDA VMM",
)
def test_online_release_resume():
    import os
    import subprocess
    import sys

    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_verify_online import _release_resume_online; _release_resume_online()",
            ],
            check=True,
            env=os.environ.copy(),
        )


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_startup_sparse_profile_uses_int32_record_tables(index_dtype):
    from tokenspeed.runtime.execution.drafter.dflash_verify import (
        seed_profile_sparse_proposals,
    )
    from tokenspeed.runtime.sampling.packed_verify import validate_sparse_proposals
    from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ

    sparse = DraftTreeQ.zeros(3, 3, 2, 4, "cpu")
    assert sparse.slot.dtype == sparse.q_ids.dtype == torch.int32
    slots = torch.tensor([2, 0], dtype=index_dtype)
    seed_profile_sparse_proposals(sparse, slots, width=4)
    torch.testing.assert_close(
        sparse.slot[slots], torch.tensor([[-1, 0, 1, 2]] * 2, dtype=torch.int32)
    )
    torch.testing.assert_close(
        sparse.q_ids[slots], torch.tensor([[[0, 1]] * 3] * 2, dtype=torch.int32)
    )
    assert (sparse.q[slots] == 0.5).all()
    assert (sparse.pos[slots] == 0).all()
    # The same validator used before packed RS accepts these synthetic laws.
    validate_sparse_proposals(
        sparse,
        torch.zeros((2, 4), dtype=torch.int32),
        torch.tensor([0, 2, 4]),
        torch.tensor([0, 0, 1, 1]),
        torch.tensor([0, 1, 0, 1]),
        torch.ones(4, dtype=torch.bool),
        slots[torch.tensor([0, 0, 1, 1])],
        2,
    )
    assert (sparse.slot[1] == -1).all() and sparse.q[1].sum() == 0


@pytest.mark.parametrize("actual", [4, 2, 0, 3])
def test_request_mask_tracks_actual_batch_and_excludes_padding(actual):
    state = DFlashVerifyState(width=4, max_bs=4, device="cpu", single_rank=True)
    state.active.fill_(True)
    state.prepare_requests(actual)
    assert state.active.tolist() == [i < actual for i in range(4)]
    layout = state.allocate(graph_bs=4, query_capacity=8)
    lengths = prefix_lengths(torch.full((4, 3), 0.9), state.active, 8)
    write_prefix_layout(lengths, layout)
    assert lengths[actual:].eq(0).all()
    assert layout.live_rows.sum() == lengths.sum()


def test_profile_restores_request_mask():
    from tokenspeed.runtime.execution.drafter.verify_startup import (
        preserve_profile_tensors,
    )

    state = DFlashVerifyState(width=4, max_bs=4, device="cpu", single_rank=True)
    state.prepare_requests(1)
    with preserve_profile_tensors([state.active]):
        state.prepare_requests(4)
    assert state.active.tolist() == [True, False, False, False]


def test_host_controller_and_device_state_have_independent_lifetimes():
    import gc
    import weakref
    from test.runtime.test_dflash_adaptive_verify import controller_for

    enabled = gc.isenabled()
    gc.disable()
    try:
        state = DFlashVerifyState(width=4, max_bs=4, device="cpu", single_rank=True)
        controller = controller_for(state)
        ref = weakref.ref(state)
        del state
        assert ref() is None
        controller.prepare_requests(["request"], [0], num_extends=0)
        assert len(controller.feedback.snapshot()) == 1
    finally:
        if enabled:
            gc.enable()


def test_missing_proposal_law_emits_nan_feedback_and_preserves_prefix_priority():
    model = OnlineVerifyCalibration(2, 4, "cpu")
    # Row 0 has a valid low-confidence proposal; row 1 lacks a proposal law.
    feature = torch.tensor([[-4.0, -4.0, -4.0], [0.62, 0.62, 0.62]])
    surprise = torch.zeros_like(feature)
    has_q = torch.tensor([True, False])
    pred = model.predict(feature, surprise, has_q)
    torch.testing.assert_close(pred[0], model.logits[0].sigmoid())
    assert pred[1].tolist() == pytest.approx([1.0, 1.0, 1.0])
    fb = model.feedback_logits(2)
    torch.testing.assert_close(fb[0], model.logits[0])
    assert torch.isnan(fb[1]).all()
    # If a packed graph replays after a row loses its proposal law mid-round,
    # prefix allocation must not starve that row behind a low-confidence peer.
    qlens = prefix_lengths(pred, torch.tensor([True, True]), 5)
    assert qlens.tolist() == [1, 4]
    # Observations ignore has_q=False rows; all-False never updates parameters.
    before = model.params.clone()
    model.predict(feature, surprise, torch.tensor([False, False]))
    assert torch.isnan(model.feedback_logits(2)).all()
    for _ in range(40):
        model.observe_step(
            torch.tensor([4, 4]),
            torch.tensor([False, False]),
            torch.tensor([4, 4]),
        )
    assert model.steps_since_refit == 0
    torch.testing.assert_close(model.params, before)


def test_per_position_causal_validity_keeps_earlier_features_and_scores_unchanged():
    maximum = torch.tensor([[0.6, 1.0, 0.7], [0.9, 0.9, 0.9]])
    selected = torch.tensor([[0.4, 1.0, 0.7], [0.9, 0.9, 0.9]])
    excluded = torch.tensor([[0.4, 0.0, 0.3], [0.1, 0.1, 0.1]])
    pos_valid = torch.tensor([[True, False, False], [True, True, True]])
    f, e = proposal_features(maximum, selected, excluded, pos_valid)
    assert f[0, 0].item() == pytest.approx(math.log(0.6 / 0.4))
    assert f[0, 1:].tolist() == pytest.approx([0.62, 0.62])
    assert e[0, 0].item() == 0.0
    assert e[0, 1].item() == pytest.approx(math.log(0.6 / 0.4))
    assert e[0, 2].item() == 0.0

    model = OnlineVerifyCalibration(2, 4, "cpu")
    pred = model.predict(f, e, pos_valid)
    torch.testing.assert_close(pred[0, 0], model.logits[0, 0].sigmoid())
    assert pred[0, 1:].tolist() == pytest.approx([1.0, 1.0])
    torch.testing.assert_close(pred[1], model.logits[1].sigmoid())
    assert model.has_q[:2].tolist() == [False, True]
    assert torch.isnan(model.feedback_logits(2)[0]).all()
    torch.testing.assert_close(model.feedback_logits(2)[1], model.logits[1])


def test_missing_later_proposal_does_not_censor_earlier_feedback():
    model = OnlineVerifyCalibration(1, 4, "cpu")
    feature = torch.zeros((1, 3))
    surprise = torch.zeros_like(feature)
    has_q = torch.tensor([[True, False, False]])
    model.predict(feature, surprise, has_q)
    model.observe_step(torch.tensor([4]), torch.tensor([False]), torch.tensor([4]))
    assert model.counts.tolist() == [1.0, 0.0, 0.0]
