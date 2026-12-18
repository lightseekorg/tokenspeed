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

"""0-GPU CPU unit tests for generic adaptive verify budget policy and host hooks."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenspeed.runtime.execution import forward_step as forward_step_mod
from tokenspeed.runtime.execution.adaptive_verify_layout import (
    AdaptiveVerifyLayout,
    layout_owns_recurrent_state_commit,
)
from tokenspeed.runtime.execution.drafter.ascend_dflash_verify import (
    DefaultDFlashVerifyProvider,
    ascend_prefix_lengths,
)
from tokenspeed.runtime.execution.drafter.base import BaseDrafter
from tokenspeed.runtime.execution.drafter.verify_budget import VerifyBudgetPolicy
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.forward_step import ForwardStepRunner
from tokenspeed.runtime.layers.attention.backends.paged.router import CacheGroupRouter
from tokenspeed.runtime.plugins import registry


@pytest.mark.parametrize("bs", [1, 2, 4, 8])
def test_symmetric_first_draft_protection_enumeration(bs):
    """Under extreme skew, protect_first_draft=True guarantees q >= 2 for all live slots."""
    width = 7
    pred = torch.full((bs, width), 0.05, dtype=torch.float32)
    pred[0].fill_(0.98)
    active = torch.ones(bs, dtype=torch.bool)

    for cap in range(2 * bs, bs * 8 + 1, max(1, bs)):
        qlens_prot = ascend_prefix_lengths(pred, active, cap, protect_first_draft=True)
        assert int(qlens_prot.sum().item()) == cap
        assert int(qlens_prot.min().item()) >= 2
        assert int(qlens_prot.max().item()) <= 8

    if bs >= 4:
        qlens_raw = ascend_prefix_lengths(
            pred, active, 2 * bs, protect_first_draft=False
        )
        assert int(qlens_raw.min().item()) == 1


def test_verify_budget_policy_protect_first_draft_matches_device_allocator():
    """VerifyBudgetPolicy(protect_first_draft=True) matches ascend_prefix_lengths ordering."""
    scores = [[4.0] * 7, [-2.0] * 7, [-2.0] * 7, [-2.0] * 7]
    scores_arr = np.asarray([scores], dtype=np.float32)
    sizes_arr = np.asarray([4], dtype=np.int64)

    policy_off = VerifyBudgetPolicy(True, 1, 8, 0.0, protect_first_draft=False)
    policy_on = VerifyBudgetPolicy(True, 1, 8, 0.0, protect_first_draft=True)

    probs = 1.0 / (1.0 + np.exp(-np.asarray(scores, dtype=np.float64)))
    cum = np.cumprod(probs, axis=1)
    rew_full = 4.0 + cum.sum()
    rew_unprot = 4.0 + np.sort(cum.reshape(-1))[::-1][:8].sum()
    rew_prot = 4.0 + cum[:, 0].sum() + cum[0, 1:5].sum()
    assert rew_prot < rew_unprot < rew_full

    native_ms = 40.0
    mid_rew = 0.5 * (rew_prot + rew_unprot)
    cost_t12 = native_ms * (mid_rew / rew_full)

    q_off = policy_off.select_distributed(
        [scores],
        graph_batch_size=4,
        native_step_ms=native_ms,
        adaptive_step_ms={12: cost_t12},
        policy_ms=0.0,
    )
    q_on = policy_on.select_distributed(
        [scores],
        graph_batch_size=4,
        native_step_ms=native_ms,
        adaptive_step_ms={12: cost_t12},
        policy_ms=0.0,
    )
    assert q_off == 12
    assert q_on == 32

    assert (
        policy_on.select_array(
            scores_arr,
            sizes_arr,
            graph_batch_size=4,
            native_step_ms=native_ms,
            adaptive_step_ms={12: cost_t12},
            policy_ms=0.0,
        )
        == q_on
    )
    assert (
        policy_on.select_partial(
            scores_arr,
            sizes_arr,
            graph_batch_size=4,
            native_step_ms=native_ms,
            adaptive_step_ms={12: cost_t12},
            policy_ms=0.0,
            force_full_width=np.zeros((1, 4), dtype=np.bool_),
        )
        == q_on
    )


def test_ascend_prefix_lengths_infeasible_forced_and_tight_budget_tiebreak():
    pred = torch.tensor(
        [
            [0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
            [0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
            [0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90],
            [0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80],
        ],
        dtype=torch.float32,
    )
    active = torch.ones(4, dtype=torch.bool)
    qlens = ascend_prefix_lengths(pred, active, capacity=6, protect_first_draft=True)
    assert qlens.tolist() == [1, 1, 2, 2]

    force = torch.tensor([True, True, False, False])
    qlens_fb = ascend_prefix_lengths(
        pred, active, capacity=12, force_full_width=force, protect_first_draft=True
    )
    assert int(qlens_fb.sum().item()) == 12
    assert int(qlens_fb.min().item()) >= 2

    with pytest.raises(ValueError, match="cannot cover"):
        ascend_prefix_lengths(pred, active, capacity=2, protect_first_draft=True)

    with pytest.raises(ValueError, match="nonnegative"):
        ascend_prefix_lengths(pred, active, capacity=-1, protect_first_draft=True)

    with pytest.raises(ValueError, match="boolean"):
        ascend_prefix_lengths(pred, active, capacity=12, protect_first_draft=1)  # type: ignore[arg-type]


def test_default_provider_and_layout_no_plugin_behavior():
    provider = DefaultDFlashVerifyProvider(
        width=8, max_bs=8, device="cpu", single_rank=True, protect_first_draft=False
    )
    assert provider.protect_first_draft is False
    assert provider.query_capacities(4) == (16, 24, 32)
    assert provider.query_capacities(8) == (24, 32, 64)

    provider_prot = DefaultDFlashVerifyProvider(
        width=8,
        max_bs=8,
        device="cpu",
        single_rank=True,
        protect_first_draft=True,
    )
    assert provider_prot.protect_first_draft is True
    with pytest.raises(ValueError, match="protect_first_draft must be a boolean"):
        DefaultDFlashVerifyProvider(
            width=8, max_bs=8, device="cpu", single_rank=True, protect_first_draft=1  # type: ignore[arg-type]
        )

    policy = VerifyBudgetPolicy(True, 1, 8, 0.02, protect_first_draft=False)
    assert policy.protect_first_draft is False
    with pytest.raises(ValueError, match="protect_first_draft must be a boolean"):
        VerifyBudgetPolicy(True, 1, 8, 0.02, protect_first_draft=1)  # type: ignore[arg-type]

    layout = AdaptiveVerifyLayout(
        query_capacity=32,
        candidate_width=8,
        query_start_loc=torch.zeros(9, dtype=torch.long),
        source_rows=torch.zeros(32, dtype=torch.long),
    )
    assert layout.owns_recurrent_state_commit is False
    assert layout_owns_recurrent_state_commit(layout) is False
    assert layout_owns_recurrent_state_commit(None) is False
    assert layout.decode_write_locations() is None

    owned_layout = AdaptiveVerifyLayout(
        query_capacity=32,
        candidate_width=8,
        query_start_loc=torch.zeros(9, dtype=torch.long),
        source_rows=torch.zeros(32, dtype=torch.long),
        owns_recurrent_state_commit=True,
    )
    assert layout_owns_recurrent_state_commit(owned_layout) is True

    drafter = BaseDrafter(spec_num_tokens=8)
    assert drafter.decode_step_runner_type(ForwardStepRunner) is ForwardStepRunner


def test_router_write_locations_respects_layout_override():
    custom_locs = torch.tensor([10, 20, 30, 40], dtype=torch.int64)

    class CustomLayout(AdaptiveVerifyLayout):
        def decode_write_locations(self):
            return custom_locs

    router = CacheGroupRouter.__new__(CacheGroupRouter)
    router.leaves = {"g0": object()}
    router.decode_write_locations = SimpleNamespace(
        by_group={"g0": torch.arange(8, dtype=torch.int64)},
        tokens_per_req=2,
    )
    router._decode_request_offset = 0
    router._verify_layout = CustomLayout(
        query_capacity=4,
        candidate_width=2,
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int64),
        source_rows=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        live_rows=torch.ones(4, dtype=torch.bool),
    )
    layer = SimpleNamespace(group_id="g0")
    out = router.write_locations(layer, ForwardMode.DECODE)
    assert torch.equal(out, custom_locs)

    # Default AdaptiveVerifyLayout falls through to standard source_rows gather.
    router._verify_layout = AdaptiveVerifyLayout(
        query_capacity=4,
        candidate_width=2,
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int64),
        source_rows=torch.tensor([7, 5, 3, 1], dtype=torch.int64),
        live_rows=torch.tensor([True, True, False, True]),
    )
    gathered = router.write_locations(layer, ForwardMode.DECODE)
    assert gathered.tolist() == [7, 5, 0, 1]


def test_forward_step_capture_scope_state_restore_and_live_row_slicing():
    seen_rows = []
    runner = ForwardStepRunner.__new__(ForwardStepRunner)
    runner._expert_load_rows = SimpleNamespace(
        mark_packed=lambda mask: seen_rows.append(mask.clone())
    )
    layout = AdaptiveVerifyLayout(
        query_capacity=24,
        candidate_width=8,
        query_start_loc=torch.zeros(9, dtype=torch.long),
        source_rows=torch.arange(64, dtype=torch.long),
        live_rows=torch.arange(64) < 20,
    )
    runner.mark_packed_expert_rows(layout)
    assert len(seen_rows) == 1
    assert seen_rows[0].shape == (24,)
    assert int(seen_rows[0].sum().item()) == 20

    class _Graph:
        pass

    assert not forward_step_mod._is_capture_mode
    assert not forward_step_mod._is_cuda_graph_phase
    with runner.graph_capture_scope(_Graph(), nullcontext()):
        assert forward_step_mod._is_capture_mode is True
        assert forward_step_mod._is_cuda_graph_phase is True
    assert not forward_step_mod._is_capture_mode
    assert not forward_step_mod._is_cuda_graph_phase

    # Capture state must also restore cleanly on exceptional exit.
    with pytest.raises(RuntimeError, match="capture aborted"):
        with runner.graph_capture_scope(_Graph(), nullcontext()):
            assert forward_step_mod._is_capture_mode is True
            assert forward_step_mod._is_cuda_graph_phase is True
            raise RuntimeError("capture aborted")
    assert not forward_step_mod._is_capture_mode
    assert not forward_step_mod._is_cuda_graph_phase


def test_post_profile_reserve_hook_validation_duplicate_and_rollback():
    with pytest.raises(ValueError, match="nonempty"):
        registry.register_post_profile_reserve_hook(" ", lambda args, bs: 0)
    with pytest.raises(TypeError, match="callable"):
        registry.register_post_profile_reserve_hook("test.bad", 123)  # type: ignore[arg-type]

    async def async_hook(args, bs):
        return 0

    with pytest.raises(TypeError, match="synchronous"):
        registry.register_post_profile_reserve_hook("test.async", async_hook)  # type: ignore[arg-type]

    before = registry.get_post_profile_reserve_hooks()
    with pytest.raises(RuntimeError, match="rollback"):
        with registry.recording():
            registry.register_post_profile_reserve_hook(
                "test.reserve_hook", lambda args, bs: 1024 * bs
            )
            names = dict(registry.get_post_profile_reserve_hooks())
            assert "test.reserve_hook" in names
            assert names["test.reserve_hook"](None, 8) == 8192
            with pytest.raises(ValueError, match="already registered"):
                registry.register_post_profile_reserve_hook(
                    "test.reserve_hook", lambda args, bs: 0
                )
            raise RuntimeError("rollback")
    assert registry.get_post_profile_reserve_hooks() == before


def test_native_short_circuit_batches_respects_min_gain_and_early_native(monkeypatch):
    """native_short_circuit_batches applies (1 + min_gain) and configures native-only B2."""
    from tokenspeed.runtime.execution.drafter.verify_sync import (
        configure_early_native,
        native_short_circuit_batches,
    )

    monkeypatch.setenv("TOKENSPEED_VERIFY_EARLY_NATIVE", "1")
    policy = VerifyBudgetPolicy(True, 1, 8, 0.02, protect_first_draft=False)

    class _Costs:
        def __init__(self, profs, policy_ms=0.0):
            self._profs = profs
            self._policy_ms = policy_ms

        def profiles(self, variant):
            return self._profs.get(variant, ())

        def policy_ms(self, variant):
            return self._policy_ms

    # 9.9 * (1 + 0.02) = 10.098 >= 10.0 -> must short-circuit B2.
    # 9.5 * (1 + 0.02) = 9.690 < 10.0  -> must NOT short-circuit B4.
    p_b2 = SimpleNamespace(
        batch_size=2, native_step_ms=10.0, adaptive_step_ms=((8, 9.9),)
    )
    p_b4 = SimpleNamespace(
        batch_size=4, native_step_ms=10.0, adaptive_step_ms=((16, 9.5),)
    )
    controller = SimpleNamespace(policy=policy, costs=_Costs({"default": (p_b2, p_b4)}))
    short = native_short_circuit_batches(controller, ("default",))
    assert short == frozenset({2})

    # Native-only B2 capacity (16,) is also auto-included in _early_native_batches.
    controller2 = SimpleNamespace(policy=policy, costs=_Costs({"default": (p_b4,)}))
    provider2 = SimpleNamespace(
        variants=("default",),
        host_group=None,
        world_size=2,
        partial_feedback=False,
        query_capacities=lambda b: (b * 8,) if b <= 2 else (16, 24, 32),
        _early_native_batches=frozenset(),
        _global_graph_scope=None,
    )
    runner2 = SimpleNamespace(
        disable=False,
        dp_local_graph=False,
        dp_size=2,
        capture_bs=(1, 2, 4),
        max_tokens_per_req=8,
    )
    configure_early_native(provider2, controller2, runner2)
    assert 1 in provider2._early_native_batches
    assert 2 in provider2._early_native_batches
    assert 4 not in provider2._early_native_batches


def test_dflash_observe_round_outcomes_gates_on_global_bs_not_local_bs():
    """Local live_bs==1 inside global B4/B8 step still reports feedback; global B1/B2 skips."""
    from tokenspeed.runtime.execution.drafter.dflash import DFlash

    calls = []
    provider = SimpleNamespace(
        is_native_full_batch=lambda bs: bs in (1, 2),
        finish_round=lambda *args, **kwargs: calls.append(kwargs),
    )
    controller = SimpleNamespace(feedback=SimpleNamespace(active=[0]))
    drafter = DFlash.__new__(DFlash)
    drafter.spec_num_tokens = 8
    drafter._native_bs1 = True
    drafter._adaptive_verify = controller
    drafter._adaptive_npu = SimpleNamespace(provider=provider, controller=controller)
    drafter._full_verify_qlens = None
    drafter.runtime_states = SimpleNamespace()
    drafter.input_buffers = SimpleNamespace(max_bs=8)

    out_len = torch.tensor([3], dtype=torch.int64)
    ends = torch.tensor([False], dtype=torch.bool)

    # Local bs=1 while global_bs has max=4 -> MUST call finish_round!
    ctx_b4 = SimpleNamespace(
        num_extends=0, bs=1, global_bs=[4, 1, 0, 2], adaptive_verify_layout=None
    )
    drafter.observe_round_outcomes(ctx_b4, output_lengths=out_len, request_ends=ends)
    assert len(calls) == 1
    assert calls[0]["full_width"] is True
    assert calls[0]["qlens"].tolist() == [8]

    # Global B1 -> skip
    ctx_b1 = SimpleNamespace(
        num_extends=0, bs=1, global_bs=[1, 0, 1], adaptive_verify_layout=None
    )
    drafter.observe_round_outcomes(ctx_b1, output_lengths=out_len, request_ends=ends)
    assert len(calls) == 1

    # Global native-full B2 -> skip
    ctx_b2 = SimpleNamespace(
        num_extends=0, bs=2, global_bs=[2, 1], adaptive_verify_layout=None
    )
    drafter.observe_round_outcomes(ctx_b2, output_lengths=out_len, request_ends=ends)
    assert len(calls) == 1


def test_native_full_b2_publish_draft_confidence_zeros_stale_slots():
    """Native-full B2 zeroes draft_confidence so requests upgrading to B4/B8 carry no stale scores."""
    from tokenspeed.runtime.execution.drafter.dflash import DFlash

    drafter = DFlash.__new__(DFlash)
    drafter.spec_num_tokens = 8
    drafter._native_bs1 = True
    drafter._adaptive_npu = SimpleNamespace(
        provider=SimpleNamespace(is_native_full_batch=lambda bs: bs in (1, 2))
    )
    drafter._next_draft_confidence = torch.full((8, 7, 3), 0.77, dtype=torch.float32)
    drafter.runtime_states = SimpleNamespace(
        draft_confidence=torch.full((16, 7, 3), 0.99, dtype=torch.float32)
    )

    # Native-full B2 step: query_extent == 16, bs == 2 -> must zero slots 2 and 5.
    drafter._adaptive_query_extent = 16
    indices = torch.tensor([2, 5], dtype=torch.long)
    drafter.publish_draft_confidence(indices, slice(0, 2))
    assert float(drafter.runtime_states.draft_confidence[2].abs().max()) == 0.0
    assert float(drafter.runtime_states.draft_confidence[5].abs().max()) == 0.0
    assert float(drafter.runtime_states.draft_confidence[3].min()) == pytest.approx(
        0.99
    )

    # Upgrade to B4: query_extent == 32, bs == 4 -> copies real _next_draft_confidence.
    drafter._adaptive_query_extent = 32
    idx4 = torch.tensor([2, 5, 6, 7], dtype=torch.long)
    drafter.publish_draft_confidence(idx4, slice(0, 4))
    assert float(drafter.runtime_states.draft_confidence[2].min()) == pytest.approx(
        0.77
    )


def test_forward_step_overlaps_draft_metadata_before_resolve_verify_layout():
    """_prepare_decode_metadata runs settle + draft metadata refresh BEFORE resolve_verify_layout."""
    events = []
    layout = AdaptiveVerifyLayout(
        query_capacity=24,
        candidate_width=8,
        query_start_loc=torch.tensor([0, 6, 12, 18, 24], dtype=torch.long),
        source_rows=torch.arange(24, dtype=torch.long),
    )
    runner = ForwardStepRunner.__new__(ForwardStepRunner)
    runner.max_tokens_per_req = 8
    runner.drafter = SimpleNamespace(
        draft_seq_lens_buf=torch.zeros(8, dtype=torch.int32),
        round_block_tables=None,
    )
    runner.draft_attn_backend = SimpleNamespace(
        refresh_decode_metadata=lambda *a, **kw: events.append("draft_refresh")
    )
    runner.attn_backend = SimpleNamespace(
        refresh_decode_metadata=lambda *a, **kw: events.append(
            ("target_refresh", kw.get("verify_layout") is layout, kw.get("num_tokens"))
        )
    )

    def _settle():
        events.append("settle")

    def _resolve():
        events.append("resolve_verify_layout")
        return layout

    runner._prepare_decode_metadata(
        4,
        4,
        torch.arange(4, dtype=torch.long),
        torch.full((4,), 16, dtype=torch.int32),
        ForwardMode.DECODE,
        use_graph=True,
        settle=_settle,
        block_tables={"0": torch.zeros((4, 2), dtype=torch.int32)},
        resolve_verify_layout=_resolve,
    )
    assert events == [
        "settle",
        "draft_refresh",
        "resolve_verify_layout",
        ("target_refresh", True, 24),
    ]


def test_npu_verify_feedback_skips_empty_bs_and_redundant_full_width_copies():
    """NpuVerifyFeedback skips bs==0 and avoids repeated lengths.copy_ on full-width steps."""
    from tokenspeed.runtime.execution.drafter._npu_verify_feedback import (
        NpuVerifyFeedback,
    )

    calls = []
    online = SimpleNamespace(
        observe_step=lambda acc, end, qlens: calls.append(
            (acc.tolist(), end.tolist(), qlens.tolist())
        )
    )
    fb = NpuVerifyFeedback.__new__(NpuVerifyFeedback)
    fb.online = online
    fb.max_bs = 4
    fb.width = 8
    fb.accepted = torch.zeros(4, dtype=torch.int64)
    fb.ended = torch.zeros(4, dtype=torch.bool)
    fb.lengths = torch.full((4,), 8, dtype=torch.int64)
    fb._lengths_full_width = True
    fb.graphs = {
        2: SimpleNamespace(
            replay=lambda: online.observe_step(
                fb.accepted[:2], fb.ended[:2], fb.lengths[:2]
            )
        )
    }

    # Empty batch is a complete no-op.
    fb.observe(
        torch.empty(0, dtype=torch.int64),
        torch.empty(0, dtype=torch.bool),
        None,
    )
    assert calls == []

    # Consecutive full-width steps (lengths=None) reuse pre-filled width buffer.
    fb.observe(
        torch.tensor([3, 2], dtype=torch.int64),
        torch.tensor([False, False]),
        None,
    )
    assert fb._lengths_full_width is True
    assert calls[-1] == ([3, 2], [False, False], [8, 8])

    # Non-full-width step resets flag and writes explicit qlens.
    fb.observe(
        torch.tensor([2, 1], dtype=torch.int64),
        torch.tensor([False, True]),
        torch.tensor([5, 3], dtype=torch.int64),
    )
    assert fb._lengths_full_width is False
    assert calls[-1] == ([2, 1], [False, True], [5, 3])

    # Returning to full-width restores width=8 cleanly.
    fb.observe(
        torch.tensor([4, 4], dtype=torch.int64),
        torch.tensor([False, False]),
        None,
    )
    assert fb._lengths_full_width is True
    assert calls[-1] == ([4, 4], [False, False], [8, 8])
