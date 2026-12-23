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

"""Host contracts and Ascend sampling checks for adaptive DFlash verification."""

import json
import sys
from contextlib import contextmanager
from dataclasses import dataclass, replace
from importlib.util import find_spec
from types import ModuleType, SimpleNamespace

import pytest
import torch

if find_spec("torch_npu") is not None:
    import torch_npu  # noqa: F401

from tokenspeed.runtime.execution.adaptive_verify_layout import (
    AdaptiveVerifyLayout,
    accepted_verify_rows,
    scatter_valid_mask,
)
from tokenspeed.runtime.execution.drafter.ascend_dflash_verify import (
    AscendVerifyCapturePlan,
    DefaultDFlashVerifyProvider,
    DFlashAdaptiveVerify,
    ascend_prefix_lengths,
    ascend_verify_capture_plans,
    ascend_verify_query_capacities,
    build_ascend_verify_capture_plan,
    capture_plan_for_layout,
    should_collect_ascend_draft_confidence,
)
from tokenspeed.runtime.execution.drafter.dflash_controller import (
    AdaptiveVerifyController,
)
from tokenspeed.runtime.execution.drafter.verify_budget import VerifyBudgetPolicy
from tokenspeed.runtime.execution.drafter.verify_calibration import VerifyCostTable
from tokenspeed.runtime.execution.drafter.verify_feedback import VerifyFeedback
from tokenspeed.runtime.execution.drafter.verify_online import (
    prefix_lengths,
    write_prefix_layout,
)
from tokenspeed.runtime.execution.drafter.verify_sync import (
    configure_early_native,
    global_graph_batch,
)
from tokenspeed.runtime.sampling.ascend_packed_verify import packed_acceptance

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()
_HAS_ACCELERATOR = _HAS_NPU or torch.cuda.is_available()


@pytest.fixture
def provider(monkeypatch):
    for key in (
        "BUCKETS",
        "NATIVE_ONLY",
        "PARTIAL_FEEDBACK",
        "DIAG_T4",
        "DIAG_T12_T20",
        "DIAG_PACKED_FULL",
        "DENSE_BUCKETS",
    ):
        monkeypatch.delenv("TOKENSPEED_VERIFY_" + key, raising=False)
    monkeypatch.delenv("TOKENSPEED_ADAPTIVE_VERIFY_MODE", raising=False)
    return DefaultDFlashVerifyProvider(
        width=8, max_bs=8, device="cpu", single_rank=True
    )


def test_ladder(provider, monkeypatch):
    assert provider.query_capacities(1) == (8,)
    assert provider.query_capacities(2) == (8, 16)
    assert provider.query_capacities(3) == (24,)
    assert provider.query_capacities(4) == (16, 24, 32)
    assert provider.query_capacities(8) == (32, 48, 64)
    assert ascend_verify_query_capacities(3, width=16) == (12, 24, 48)
    monkeypatch.setenv("TOKENSPEED_VERIFY_DIAG_T4", "1")
    monkeypatch.setenv("TOKENSPEED_VERIFY_DIAG_T12_T20", "1")
    assert provider.query_capacities(1) == (4, 8)
    assert provider.query_capacities(4) == (12, 16, 20, 24, 32)
    assert provider.query_capacities(8) == (12, 20, 32, 48, 64)
    monkeypatch.setenv("TOKENSPEED_VERIFY_DENSE_BUCKETS", "1")
    assert provider.query_capacities(4) == (8, 12, 16, 20, 24, 28, 32)
    assert provider.query_capacities(8) == (8, 16, 24, 32, 40, 48, 56, 64)


@pytest.mark.parametrize(
    "env_var,value",
    [
        ("TOKENSPEED_VERIFY_NATIVE_ONLY", "1"),
        ("TOKENSPEED_ADAPTIVE_VERIFY_MODE", "adaptive-native"),
    ],
)
def test_native_only_ladder(provider, monkeypatch, env_var, value):
    monkeypatch.setenv("TOKENSPEED_VERIFY_BUCKETS", "1:4,2:8,4:16,8:48")
    monkeypatch.setenv("TOKENSPEED_VERIFY_DIAG_PACKED_FULL", "1")
    monkeypatch.setenv(env_var, value)
    for bs in (1, 2, 3, 4, 8):
        assert provider.query_capacities(bs) == (bs * 8,)
    variants = ("default", "packed_full")
    assert [
        (plan.graph_bs, plan.query_capacity, plan.replay_variant)
        for plan in provider.capture_plans((1, 2, 4, 8), replay_variants=variants)
    ] == [
        (1, 8, "default"),
        (2, 16, "default"),
        (4, 32, "default"),
        (8, 64, "default"),
    ]
    native_provider = DefaultDFlashVerifyProvider(
        width=8, max_bs=8, device="cpu", single_rank=True, variants=variants
    )
    assert native_provider.variants == ("default",)


@pytest.mark.parametrize("native_only", [False, True])
def test_startup_profiles_native_only_variant(provider, monkeypatch, native_only):
    monkeypatch.setenv("TOKENSPEED_VERIFY_NATIVE_ONLY", "1" if native_only else "0")
    monkeypatch.setenv("TOKENSPEED_VERIFY_DIAG_PACKED_FULL", "1")

    class Sampler:
        def packed_profile_variants(self, width):
            return ("default", "packed_full")

    # Exercise startup with no accelerator graphs available to replay.
    runner = SimpleNamespace(
        disable=False,
        dp_local_graph=False,
        dp_size=1,
        capture_bs=(),
        graphs={},
        sampling_backend=Sampler(),
        token_to_kv_pool=SimpleNamespace(arena=None),
        input_buffers=None,
    )
    costs = VerifyCostTable()
    drafter = SimpleNamespace(
        _adaptive_npu=SimpleNamespace(controller=SimpleNamespace(costs=costs))
    )
    executor = SimpleNamespace(
        forward_step=runner, config=SimpleNamespace(context_len=128)
    )
    provider.profile_startup(drafter, executor)
    assert costs.policy_ms("default") == 0.0
    assert costs.policy_ms("packed_full") == (None if native_only else 0.0)


@pytest.mark.parametrize(
    "replay_kind",
    ["legacy", "graph", "commit", "serial", "serial_fallback", "serial_tree"],
)
def test_startup_profiles_captured_graph_replays(provider, monkeypatch, replay_kind):
    if replay_kind != "legacy" and not _HAS_ACCELERATOR:
        from tokenspeed_kernel._triton import triton

        if getattr(triton.runtime.driver, "_active", None) is None:
            monkeypatch.setattr(
                triton.runtime.driver,
                "_active",
                SimpleNamespace(
                    get_current_target=lambda: SimpleNamespace(backend="cuda")
                ),
            )
    from tokenspeed.runtime.execution.drafter import verify_startup
    from tokenspeed.runtime.execution.nan_guard import NanGuard
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

    bs, width, vocab = 2, 8, 64
    monkeypatch.setenv("TOKENSPEED_VERIFY_NATIVE_ONLY", "1")
    controller = _ascend_controller(provider)
    drafter = SimpleNamespace(
        _adaptive_npu=DFlashAdaptiveVerify(controller=controller, provider=provider),
        _adaptive_layout=None,
    )
    states = RuntimeStates(bs, vocab, vocab, width, device="cpu")
    states.valid_cache_lengths.fill_(42)
    states.stopped.fill_(True)
    states.token_limits.fill_(5)
    state_rows = [row for slot in range(bs + 1) for row in states.slot_state_rows(slot)]
    original_state_rows = [row.clone() for row in state_rows]
    inputs = SimpleNamespace(
        input_ids_buf=torch.ones(bs * width, dtype=torch.int32),
        positions_buf=torch.zeros(bs * width, dtype=torch.int64),
        mrope_positions_buf=torch.zeros(3, bs * width, dtype=torch.int64),
        input_lengths_buf=torch.ones(bs, dtype=torch.int32),
        req_pool_indices_buf=torch.full((bs,), bs, dtype=torch.int64),
        state_write_req_pool_indices_buf=torch.full((bs,), bs, dtype=torch.int64),
        seq_lens_buf=torch.ones(bs, dtype=torch.int32),
        input_start_offsets_buf=torch.zeros(bs + 1, dtype=torch.int32),
        active_request_mask_buf=torch.zeros(bs, dtype=torch.bool),
    )
    original_inputs = {name: tensor.clone() for name, tensor in vars(inputs).items()}

    # Model a state group with a separate seed, read, and write per request.
    pages = torch.zeros(16)
    pages[0] = 99
    pages[-1] = 77
    original_pages = pages.clone()
    output_lengths = torch.zeros(bs + 1, dtype=torch.int32)
    tree_path = torch.zeros((bs, width), dtype=torch.int32)
    blocks_in_use = None
    events = []

    def zero_blocks(blocks):
        pages[blocks["state"].tolist()] = 0

    class ProfileBackend:
        def adjust_profile_context(self, context, *, verify_width):
            return context

        def prepare_profile_blocks(self, blocks, *, prefix_len):
            pages[blocks["state"].tolist()] = prefix_len
            output_lengths.zero_()
            events.append("blocks")

    class RecurrentBackend(ProfileBackend):
        def prepare_recurrent_state_acceptance(self, stopped, frontier, *, allow_defer):
            assert stopped is states.stopped
            assert frontier is states.valid_cache_lengths
            assert stopped.tolist() == [False] * bs + [True]
            assert frontier.tolist() == [49] * bs + [42]
            assert allow_defer is (replay_kind != "serial_fallback")
            events.append("acceptance")

        def commit_state_after_acceptance(
            self, accepted_lengths, *, num_extends, accepted_path
        ):
            assert num_extends == 0
            assert accepted_path is (
                tree_path if replay_kind == "serial_tree" else None
            )
            assert accepted_lengths.tolist() == (
                [1, 1] if replay_kind == "serial_fallback" else [2, 4]
            )
            assert pages[blocks_in_use].eq(-1).all()
            pages[blocks_in_use[:, -1]] = accepted_lengths.to(pages.dtype)
            states.valid_cache_lengths[:bs] += accepted_lengths
            events.append("serial_commit")

    @contextmanager
    def decode_profile_metadata(*, bs, variant, block_tables):
        nonlocal blocks_in_use
        blocks_in_use = block_tables["state"].long()
        assert len(set(blocks_in_use.flatten().tolist())) == blocks_in_use.numel()
        assert blocks_in_use.min() > 0

        def prepare_metadata(capacity):
            assert capacity == bs * width
            assert inputs.req_pool_indices_buf.tolist() == list(range(bs))
            assert inputs.state_write_req_pool_indices_buf.tolist() == list(range(bs))
            events.append("metadata")

        yield prepare_metadata

    class MockCommit:
        def prepare_replay(self):
            assert events[-1] == "metadata"
            assert pages[blocks_in_use].eq(48).all()
            events.append("commit")

    class Graph:
        def replay(self):
            assert events[-1] == ("commit" if replay_kind == "commit" else "metadata")
            assert pages[blocks_in_use].eq(48).all()
            pages[blocks_in_use] = -1
            states.valid_cache_lengths[:bs] += 1
            output_lengths.copy_(torch.tensor([2, 4, 7], dtype=torch.int32))
            events.append("replay")

    graph = Graph()
    if replay_kind == "legacy":
        runner = SimpleNamespace(
            graphs={("default", bs): graph}, decode_graph_for_profile=lambda **kw: graph
        )
    else:
        from tokenspeed.runtime.execution.forward_step import (
            CapturedDecodeGraph,
            ForwardStepRunner,
        )

        runner = ForwardStepRunner.__new__(ForwardStepRunner)
        runner.max_tokens_per_req = width
        outputs = (
            (torch.zeros((bs + 1) * width), output_lengths, None, None, None)
            if replay_kind in ("serial", "serial_tree")
            else ()
        )
        runner.graphs = {
            ("default", bs): CapturedDecodeGraph(
                graph, outputs, MockCommit() if replay_kind == "commit" else None
            )
        }
        assert runner.decode_graph_for_profile(
            bs=bs, query_tokens=bs * width, variant="default"
        ) is (None if replay_kind == "commit" else graph)
        assert (
            runner.decode_profile_runner(
                bs=bs, query_tokens=bs * width, variant="uncaptured"
            )
            is None
        )

    arena = SimpleNamespace(
        cache_group_specs=(CacheGroupSpec("state", "state", replayable=False),),
        runtime_contract=SimpleNamespace(virtual_packing={"state": 1}),
        cache_group_page_counts={"state": pages.numel()},
        zero_blocks=zero_blocks,
    )
    pools = SimpleNamespace(
        temperature=torch.zeros(bs), top_k=torch.zeros(bs), top_p=torch.zeros(bs)
    )
    runner.disable = runner.dp_local_graph = False
    runner.dp_size = 1
    runner.capture_bs = (bs,)
    runner.max_tokens_per_req = width
    runner.overlap_schedule_depth = int(replay_kind == "commit")
    runner.token_to_kv_pool = SimpleNamespace(arena=arena)
    runner.input_buffers = inputs
    runner.decode_profile_metadata = decode_profile_metadata
    runner.vocab_size = vocab
    runner.capturable_grammar = None
    serial = replay_kind in ("serial", "serial_fallback", "serial_tree")
    runner.attn_backend = (
        RecurrentBackend() if serial or replay_kind == "commit" else ProfileBackend()
    )
    runner.device = "cpu"
    if serial or replay_kind == "commit":
        runner.runtime_states = states
    if replay_kind in ("serial", "serial_tree", "commit"):
        runner.config = SimpleNamespace(
            spec_num_tokens=width, spec_draft_tree=replay_kind == "serial_tree"
        )

    def accepted_path(actual_bs, spec_num_tokens):
        assert (actual_bs, spec_num_tokens) == (bs, width)
        return tree_path

    runner.sampling_backend = SimpleNamespace(
        speculative_sampling_pools=lambda: pools,
        packed_profile_sampling_parameters=lambda variant: (1, 1.0),
        accepted_path=accepted_path,
    )

    # Substitute the accelerator timer while exercising the real preparation
    # and calibration lifecycle, including every warmup and timed replay.
    def measure(replay, prepare, *, warmup, samples, **kw):
        for _ in range(warmup + samples):
            prepare()
            replay()
        return (1.0,) * samples

    monkeypatch.setattr(verify_startup, "measure_startup_graph", measure)
    executor = SimpleNamespace(
        forward_step=runner,
        config=SimpleNamespace(context_len=64),
        runtime_states=states,
        nan_guard=NanGuard.create(False, bs, "cpu"),
        slot_state_exporters=lambda: (states,),
    )
    provider.profile_startup(drafter, executor)
    (profile,) = controller.costs.profiles("default")
    assert profile.batch_size == bs
    assert profile.native_step_ms == 1.0
    expected = ["blocks", "metadata"]
    if replay_kind == "commit":
        expected.append("commit")
    expected.append("replay")
    if serial:
        expected.extend(("acceptance", "serial_commit"))
    assert events == expected * 10
    torch.testing.assert_close(pages, original_pages)
    for row, original in zip(state_rows, original_state_rows, strict=True):
        torch.testing.assert_close(row, original)
    for name, tensor in vars(inputs).items():
        torch.testing.assert_close(tensor, original_inputs[name])


def _ascend_controller(provider):
    return AdaptiveVerifyController(
        policy=VerifyBudgetPolicy(
            True, 1, provider.width, 0.02, reserve_padding_anchors=False
        ),
        feedback=VerifyFeedback(draft_width=provider.width - 1),
        costs=VerifyCostTable(),
        provider=provider,
    )


@pytest.mark.parametrize(
    "buckets", ["4:16,4:24,8:32,8:48", "8:48  4:16,8:32 4:24 8:48"]
)
def test_configured_ladder(provider, monkeypatch, buckets):
    monkeypatch.setenv("TOKENSPEED_VERIFY_BUCKETS", buckets)
    monkeypatch.setenv("TOKENSPEED_VERIFY_DENSE_BUCKETS", "1")
    assert provider.query_capacities(2) == (16,)
    assert provider.query_capacities(4) == (16, 24, 32)
    assert provider.query_capacities(8) == (32, 48, 64)

    monkeypatch.setenv("TOKENSPEED_VERIFY_BUCKETS", "1:5,4:20,8:40")
    assert provider.query_capacities(1) == (5, 8)
    assert provider.query_capacities(4) == (20, 32)
    assert provider.query_capacities(8) == (40, 64)


@pytest.mark.parametrize(
    "buckets,message",
    [
        ("4=16", "TOKENSPEED_VERIFY_BUCKETS"),
        ("4:3", "TOKENSPEED_VERIFY_BUCKETS"),
        ("4:33", "TOKENSPEED_VERIFY_BUCKETS"),
        ("0:0", "TOKENSPEED_VERIFY_BUCKETS"),
        ("4:18", "T=18 is banned on Ascend verify"),
        ("8:18", "T=18 is banned on Ascend verify"),
        ("3:12", "BS3 verify capture only supports native T=24"),
        ("8:24", "BS8/T24 is dropped from Ascend verify capture; use T=32/48/64"),
    ],
)
def test_invalid_configured_ladder(provider, monkeypatch, buckets, message):
    monkeypatch.setenv("TOKENSPEED_VERIFY_DENSE_BUCKETS", "1")
    monkeypatch.setenv("TOKENSPEED_VERIFY_BUCKETS", buckets)
    with pytest.raises(ValueError, match=f"^{message}"):
        provider.query_capacities(4)


@pytest.mark.parametrize("native_only", ["0", "1"])
def test_t18_is_banned_for_other_candidate_widths(provider, monkeypatch, native_only):
    monkeypatch.setenv("TOKENSPEED_VERIFY_NATIVE_ONLY", native_only)
    monkeypatch.setenv("TOKENSPEED_VERIFY_BUCKETS", "4:18")
    with pytest.raises(ValueError, match="^T=18 is banned on Ascend verify$"):
        ascend_verify_query_capacities(4, width=16)
    with pytest.raises(ValueError, match="^T=18 is banned on Ascend verify$"):
        build_ascend_verify_capture_plan(4, 18, candidate_width=16)


@pytest.mark.parametrize(
    "bs,capacity,message",
    [
        (4, 18, "T=18 is banned on Ascend verify"),
        (8, 18, "T=18 is banned on Ascend verify"),
        (3, 12, "BS3 verify capture only supports native T=24"),
        (8, 24, "BS8/T24 is dropped from Ascend verify capture; use T=32/48/64"),
    ],
)
def test_invalid_capture_plan(provider, bs, capacity, message):
    with pytest.raises(ValueError, match=f"^{message}$"):
        build_ascend_verify_capture_plan(bs, capacity)


def test_dense_ladder_allows_bs8_t24_capture_plan(provider, monkeypatch):
    monkeypatch.setenv("TOKENSPEED_VERIFY_DENSE_BUCKETS", "1")
    assert [plan.query_capacity for plan in provider.capture_plans((8,))] == [
        8,
        16,
        24,
        32,
        40,
        48,
        56,
        64,
    ]


def test_capture_plans_match_configured_ladder(provider, monkeypatch):
    monkeypatch.setenv("TOKENSPEED_VERIFY_DIAG_T12_T20", "1")
    variants = ("default", "packed_full")
    plans = ascend_verify_capture_plans((4, 8), replay_variants=variants)
    assert plans == provider.capture_plans((4, 8), replay_variants=variants)
    assert plans == tuple(
        AscendVerifyCapturePlan(
            bs,
            8,
            capacity,
            variant,
            target_rows,
            draft_rows,
            "bridge",
            "bridge",
            "bridge",
            capacity,
        )
        for bs, capacity, variant, target_rows, draft_rows in (
            (4, 12, "default", 32, 28),
            (4, 16, "default", 16, 28),
            (4, 20, "default", 32, 28),
            (4, 24, "default", 24, 28),
            (4, 32, "default", 32, 28),
            (4, 32, "packed_full", 32, 28),
            (8, 12, "default", 64, 56),
            (8, 20, "default", 64, 56),
            (8, 32, "default", 32, 56),
            (8, 48, "default", 48, 56),
            (8, 64, "default", 64, 56),
            (8, 64, "packed_full", 64, 56),
        )
    )
    for plan in plans:
        assert plan == provider.capture_plan(
            plan.graph_bs, plan.query_capacity, replay_variant=plan.replay_variant
        )
    assert (
        build_ascend_verify_capture_plan(4, 4, candidate_width=1).draft_projection_rows
        == 4
    )


@pytest.mark.parametrize(
    "bs,width,capacity,head_rows,lm_head_layout,moe_layout",
    [
        (4, 8, 12, 32, "bridge", "hccl"),
        (4, 8, 24, 24, "packed", "mega_decode"),
        (8, 8, 48, 48, "packed", "mega_decode"),
        (16, 8, 96, 128, "bridge", "mega_decode"),
        (16, 8, 128, 128, "packed", "mega_decode"),
        (4, 16, 32, 64, "bridge", "hccl"),
    ],
)
def test_capture_plan_for_layout(
    bs, width, capacity, head_rows, lm_head_layout, moe_layout
):
    layout = AdaptiveVerifyLayout(
        query_capacity=capacity,
        candidate_width=width,
        query_start_loc=torch.zeros(bs + 1, dtype=torch.int64),
        source_rows=torch.empty(capacity, dtype=torch.int64),
        replay_variant="custom_variant",
    )
    plan = capture_plan_for_layout(layout)
    assert plan == build_ascend_verify_capture_plan(
        bs, capacity, candidate_width=width, replay_variant="custom_variant"
    )
    assert plan.target_projection_rows == head_rows
    assert plan.lm_head_layout == lm_head_layout
    assert plan.moe_physical_rows == capacity
    assert plan.moe_layout == moe_layout


def test_layout_positional_construction_preserves_replay_variant():
    layout = AdaptiveVerifyLayout(
        16,
        8,
        torch.tensor([0, 8, 16]),
        torch.arange(16),
        torch.ones(16, dtype=torch.bool),
        "custom_variant",
    )
    assert layout.replay_variant == "custom_variant"
    assert layout.widths == ()
    assert layout.scatter_rows is None


@dataclass
class HostBatch:
    global_num_tokens: list[int]
    all_decode_or_idle: bool = True


def test_no_local_shortcut_for_imbalanced_dp():
    scope = ((1, 2, 4, 8), 8)
    assert global_graph_batch(scope, HostBatch([0, 8] * 16), 1)
    assert not global_graph_batch(scope, HostBatch([8] * 31 + [40]), 1)
    assert not global_graph_batch(scope, HostBatch([8], False), 1)


@pytest.mark.parametrize(
    "buckets, native_only, expected",
    [(None, "0", True), ("1:5", "0", False), ("1:5", "1", True)],
)
def test_bs1_shortcuts_respect_configured_ladder(
    provider, monkeypatch, buckets, native_only, expected
):
    from tokenspeed.runtime.distributed.mapping import Mapping

    class GlobalGraphRunner:
        disable = False
        dp_local_graph = False
        dp_size = 2
        capture_bs = (1,)
        max_tokens_per_req = 8

    class Buffers:
        max_bs = 8

    class Target:
        mapping = Mapping(rank=0, world_size=1)

    class Sampler:
        def packed_profile_variants(self, width):
            return ("default",)

    class Drafter:
        spec_num_tokens = 8
        device = torch.device("cpu")
        input_buffers = Buffers()
        target_model = Target()
        _adaptive_sampler = Sampler()
        _native_bs1 = True

    if buckets is not None:
        monkeypatch.setenv("TOKENSPEED_VERIFY_BUCKETS", buckets)
    monkeypatch.setenv("TOKENSPEED_VERIFY_NATIVE_ONLY", native_only)
    monkeypatch.delenv("TOKENSPEED_VERIFY_EARLY_NATIVE", raising=False)
    drafter = Drafter()
    adaptive = DefaultDFlashVerifyProvider.create(drafter)
    assert drafter._native_bs1 is expected
    monkeypatch.setattr(adaptive.provider, "world_size", 2)
    configure_early_native(adaptive.provider, adaptive.controller, GlobalGraphRunner())
    assert adaptive.global_graph_batch(HostBatch([8, 0]), 1) is expected


def test_native_only_bypasses_agreement_for_every_captured_batch(provider, monkeypatch):
    monkeypatch.setenv("TOKENSPEED_VERIFY_NATIVE_ONLY", "1")
    monkeypatch.delenv("TOKENSPEED_VERIFY_EARLY_NATIVE", raising=False)
    monkeypatch.setattr(provider, "world_size", 8)

    class GlobalGraphRunner:
        disable = False
        dp_local_graph = False
        dp_size = 8
        capture_bs = (1, 2, 4, 8)
        max_tokens_per_req = 8

    controller = _ascend_controller(provider)
    configure_early_native(provider, controller, GlobalGraphRunner())
    assert provider._early_native_batches == frozenset({1, 2, 4, 8})
    adaptive = DFlashAdaptiveVerify(controller=controller, provider=provider)
    assert adaptive.global_graph_batch(HostBatch([32] * 8), 4)


@pytest.mark.parametrize(
    "device_type,native_only,adaptive_enabled,observing,expected",
    [
        ("npu", True, True, False, False),
        ("npu", True, True, True, True),
        ("npu", True, False, True, True),
        ("npu", False, True, False, True),
        ("npu", False, False, False, False),
        ("cuda", False, True, True, False),
    ],
)
def test_should_collect_ascend_draft_confidence(
    provider,
    monkeypatch,
    device_type,
    native_only,
    adaptive_enabled,
    observing,
    expected,
):
    monkeypatch.setenv("TOKENSPEED_VERIFY_NATIVE_ONLY", str(int(native_only)))
    assert (
        should_collect_ascend_draft_confidence(
            adaptive_enabled=adaptive_enabled,
            observing=observing,
            device_type=device_type,
        )
        is expected
    )


@pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend draft confidence buffers")
@pytest.mark.parametrize("bs", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("observe", [False, True])
def test_native_only_dflash_skips_adaptation(
    provider, monkeypatch, tmp_path, bs, observe
):
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter import dflash
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.verify_observer import VerifyObserver
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    monkeypatch.setenv("TOKENSPEED_VERIFY_NATIVE_ONLY", "1")
    monkeypatch.delenv("TOKENSPEED_VERIFY_DUMP_DIR", raising=False)
    width, vocab = 8, 64
    device = torch.device("npu")
    capacity = bs * width
    states = RuntimeStates(bs, vocab, vocab, width, device=device)
    states.init_point_proposals(width)
    inputs = InputBuffers(bs, capacity, bs, device=device)
    slots = torch.arange(bs, device=device)
    inputs.req_pool_indices_buf[:bs].copy_(slots)
    inputs.input_ids_buf.copy_(torch.arange(capacity, device=device))
    inputs.seq_lens_buf.fill_(24)
    states.valid_cache_lengths[:bs].fill_(16)
    drafter = dflash.DFlash.__new__(dflash.DFlash)
    BaseDrafter.__init__(drafter, width, runtime_states=states, input_buffers=inputs)
    drafter.device = device
    drafter._adaptive_enabled = True
    drafter._adaptive_verify = _ascend_controller(provider)
    adaptive = DFlashAdaptiveVerify(
        controller=drafter._adaptive_verify, provider=provider
    )
    drafter._adaptive_npu = None
    drafter._adaptive_state = None
    drafter._adaptive_query_extent = capacity
    drafter._native_bs1 = True
    drafter._adaptive_supports_filters = True
    drafter._verify_dump_dir = None
    drafter._confidence_recorder = None
    drafter._next_draft_confidence = None
    drafter._point_confidence_scratch = None
    drafter._observed_confidence = None
    drafter._verify_slot_owners = {}

    def unexpected(*args, **kwargs):
        pytest.fail("native-only DFlash entered adaptive verification")

    class Sampler:
        def cuda_graph_replay_variant(self, width):
            return "default"

        def speculative_sampling_pools(self):
            return None

    drafter._adaptive_sampler = Sampler()
    # Both the synchronous and overlapped selection paths can otherwise agree
    # with peers. The native path must reach neither entry.
    monkeypatch.setattr(provider, "selection_executor", object())
    monkeypatch.setattr(adaptive.controller, "poll", unexpected)
    monkeypatch.setattr(adaptive, "select_layout", unexpected)
    monkeypatch.setattr(dflash, "packed_sampling_supported", unexpected)
    monkeypatch.setattr(provider, "prepare_step", unexpected)
    monkeypatch.setattr(provider, "finish_round", unexpected)
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=bs,
        num_extends=0,
        output_layout=ForwardOutputLayout(0, 0, bs, width),
        input_num_tokens=capacity,
        forward_mode=ForwardMode.DECODE,
    )
    request_ids = list(range(17, 17 + bs))
    raw_lengths = [4] + [5] * (bs - 1)
    committed_lengths = [2] + raw_lengths[1:]
    raw = torch.tensor(raw_lengths, dtype=torch.int32, device=device)
    committed = torch.tensor(committed_lengths, dtype=torch.int32, device=device)
    ends = torch.tensor([1] + [0] * (bs - 1), dtype=torch.int32, device=device)
    observer = (
        VerifyObserver(tmp_path, max_bs=bs, device=device, async_writer=False)
        if observe
        else None
    )
    try:
        if observer is not None:
            drafter.register_verify_observer(observer)
        drafter.initialize_verify_capture()
        assert drafter._adaptive_npu is None
        assert (states.draft_confidence is not None) is observe
        assert (drafter._next_draft_confidence is not None) is observe
        assert (drafter._confidence_recorder is not None) is observe
        assert (drafter._point_confidence_scratch is not None) is observe
        assert (drafter._observed_confidence is not None) is observe
        drafter._adaptive_npu = adaptive
        if observe:
            drafter._next_draft_confidence.fill_(0.5)
            drafter.publish_draft_confidence(slots, slice(None))
        drafter.prepare_request_state(request_ids, list(range(bs)), num_extends=0)

        drafter._adaptive_layout = object()
        drafter.prepare_round_sampling([SamplingParams(temperature=0.5, seed=19)] * bs)
        assert drafter._adaptive_layout is None
        with drafter.overlap_decode_graph_token_layout(
            ctx, actual_bs=bs, padded_bs=bs
        ) as select:
            assert select() == capacity
        assert (
            drafter.prepare_decode_graph_token_layout(ctx, actual_bs=bs, padded_bs=bs)
            == capacity
        )
        with drafter.target_forward_context(ctx):
            assert ctx.adaptive_verify_layout is None
            drafter.capture_raw_verify_accept_len(ctx, raw)
        drafter.observe_round_outcomes(
            ctx, output_lengths=committed, request_ends=ends, graph_bs=bs, step_id=3
        )
    finally:
        if observer is not None:
            observer.close()

    if observe:
        (artifact,) = tmp_path.glob("verify-*.jsonl")
        rows = [json.loads(line) for line in artifact.read_text().splitlines()]
        assert [row["request_id"] for row in rows] == request_ids
        assert [row["raw_verify_accept_len"] for row in rows] == raw_lengths
        assert [row["committed_len"] for row in rows] == committed_lengths
        assert all(row["temperature"] == 0.5 and row["seed"] == 19 for row in rows)
        assert all(row["qlen"] == width and row["valid_flag"] for row in rows)
        assert all(row["q_selected"] == [0.5] * (width - 1) for row in rows)
    else:
        assert not list(tmp_path.glob("verify-*.jsonl"))


@pytest.mark.parametrize(
    "bs,capacity", [(4, 12), (4, 16), (4, 20), (4, 24), (8, 20), (8, 24)]
)
def test_layout_scatter_rows_and_accepted_verify_rows(provider, bs, capacity):
    layout = provider.capture_layout(batch_size=bs, query_capacity=capacity)
    assert int(layout.query_start_loc[-1]) == capacity
    lengths = torch.tensor([5, 3, 1] + [0] * (bs - 3))
    write_prefix_layout(lengths, layout)
    assert layout.scatter_rows is not None
    assert layout.scatter_rows.shape == (bs * 8,)
    assert int(layout.scatter_rows.min()) >= 0
    assert int(layout.scatter_rows.max()) < capacity
    # Each live request prefix maps its columns monotonically into CSR rows.
    starts = layout.query_start_loc[:-1]
    for r, n in enumerate(lengths.tolist()):
        for c in range(n):
            assert int(layout.scatter_rows[r * 8 + c]) == int(starts[r]) + c
    commits = accepted_verify_rows(layout, torch.full((bs,), 8))
    assert torch.equal(commits.counts, lengths)
    assert commits.last_rows.tolist() == [4, 7, 8] + [-1] * (bs - 3)


def test_scatter_valid_isolates_uncomputed_suffixes(provider):
    layout = provider.capture_layout(batch_size=4, query_capacity=16)
    qlens = torch.tensor([2, 6, 0, 8])
    write_prefix_layout(qlens, layout)
    expected = torch.tensor(
        [[True] * n + [False] * (8 - n) for n in qlens.tolist()]
    ).flatten()
    mask = scatter_valid_mask(layout)
    assert mask is layout.scatter_valid
    assert torch.equal(mask, expected)
    assert torch.equal(
        scatter_valid_mask(replace(layout, scatter_valid=None)), expected
    )
    assert torch.equal(layout.scatter_rows[mask], torch.arange(16))
    # Clamping gives these lanes in-bounds indices into other requests.
    assert layout.scatter_rows[2] == 2
    assert layout.scatter_rows[16] == 8
    assert not mask[2] and not mask[16]

    write_prefix_layout(torch.tensor([2, 6, 0, 5]), layout)
    assert not layout.live_rows[13:].any()
    assert not mask.view(4, 8)[3, 5:].any()
    assert torch.equal(layout.scatter_rows[mask], torch.arange(13))


@pytest.mark.parametrize(
    "bs,capacity,variant",
    [
        (4, 24, "default"),
        (8, 32, "default"),
        (8, 48, "default"),
        (8, 64, "packed_full"),
    ],
)
def test_capture_and_replay_publish_scatter_valid(provider, bs, capacity, variant):
    capture = provider.capture_layout(
        batch_size=bs, query_capacity=capacity, replay_variant=variant
    )
    replay = provider.allocate(
        graph_bs=bs, query_capacity=capacity, replay_variant=variant
    )
    assert capture.replay_variant == replay.replay_variant == variant
    mask = scatter_valid_mask(capture)
    assert int(mask.sum()) == capacity
    assert mask.data_ptr() == scatter_valid_mask(replay).data_ptr()
    assert torch.equal(capture.scatter_rows[mask], torch.arange(capacity))

    qlens = torch.tensor([2, 0, 6, 8] + [1] * (bs - 4))
    write_prefix_layout(qlens, replay)
    assert torch.equal(mask.view(bs, 8), torch.arange(8) < qlens[:, None])
    assert torch.equal(capture.scatter_rows[mask], torch.arange(int(qlens.sum())))
    assert not replay.live_rows[qlens.sum() :].any()


def test_choose_24_and_reserve_unknown():
    import numpy as np

    policy = VerifyBudgetPolicy(True, 1, 8, 0.02, reserve_padding_anchors=False)
    scores = np.ones((32, 4, 7), dtype=np.float32)
    common = dict(
        graph_batch_size=4,
        native_step_ms=32.0,
        policy_ms=0.1,
        adaptive_step_ms={16: 26.0, 24: 23.0},
    )
    force = np.zeros((32, 4), dtype=bool)
    sizes = np.full(32, 4)
    assert policy.select_partial(scores, sizes, force_full_width=force, **common) == 24
    force[-1, :3] = True
    scores[force] = 0
    assert policy.select_partial(scores, sizes, force_full_width=force, **common) == 32


def test_csr_acceptance_stops_at_request_boundaries():
    probs = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    candidates = torch.ones((3, 8), dtype=torch.int32)
    count, residual = packed_acceptance(
        probs,
        candidates,
        torch.tensor([0, 2, 3, 3]),
        torch.full((3, 8), 0.5),
        recorded=None,
        threshold_single=1.0,
        threshold_acc=1.0,
    )
    assert count.tolist() == [1, 0, 0]
    assert torch.equal(residual[:2], probs[[1, 2]])


def test_gpu_prefix_lengths_keeps_argsort_and_matches_ascend_without_force():
    gen = torch.Generator().manual_seed(7)
    for bs, width, cap in ((4, 7, 16), (8, 7, 24), (8, 7, 32)):
        pred = torch.rand((bs, width), generator=gen)
        active = torch.tensor([True] * (bs - 1) + [False])
        gpu_q = prefix_lengths(pred, active, cap)
        npu_q = ascend_prefix_lengths(pred, active, cap)
        assert torch.equal(gpu_q, npu_q)
    force = torch.tensor([True, False, False, False])
    active = torch.ones(4, dtype=torch.bool)
    pred = torch.full((4, 7), 0.5)
    forced_q = ascend_prefix_lengths(pred, active, 16, force_full_width=force)
    assert int(forced_q[0]) == 8
    assert int(forced_q.sum()) == 16


def test_sampled_confidence_uses_the_recorded_draw_and_rejects_missing_rows():
    from tokenspeed.runtime.execution.drafter.dflash_verify import (
        dense_draft_confidence,
    )

    table = torch.zeros((3, 3, 4))
    table[1, 0] = torch.tensor([0.6, 0.1, 0.2, 0.1])
    table[1, 1].fill_(2)
    table[0, 0, 2] = 1
    stats = dense_draft_confidence(
        table, torch.tensor([1, 0, 2]), torch.tensor([[2, 0], [2, 5], [0, 0]])
    )
    torch.testing.assert_close(
        stats,
        torch.tensor(
            [
                [[0.6, 0.2, 0.4], [0, 0, 0]],
                [[1, 1, 0], [0, 0, 0]],
                [[0, 0, 0], [0, 0, 0]],
            ]
        ),
    )


@pytest.mark.skipif(not _HAS_ACCELERATOR, reason="runtime requires an accelerator")
def test_bind_target_verify_backend_rejects_unpacked_target_attention():
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )

    drafter = DFlash.__new__(DFlash)
    drafter._adaptive_enabled = True
    drafter._adaptive_target_backend = AttentionBackend.__new__(AttentionBackend)
    assert drafter._adaptive_target_backend.supports_packed_verify is False

    sampler = AscendFullSamplingBackend.__new__(AscendFullSamplingBackend)
    assert sampler.supports_packed_verify is True
    with pytest.raises(
        ValueError, match="target attention does not support packed verification"
    ):
        drafter.bind_target_verify_backend(drafter._adaptive_target_backend, sampler)


@pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
def test_ascend_full_capture_variants_gate_packed_full_behind_diag_env(monkeypatch):
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.utils import env as env_mod

    backend = AscendFullSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="batch",
            logprob_order="torch",
            max_bs=2,
            max_draft_tokens_per_req=8,
            max_req_pool_size=2,
            vocab_size=64,
            device="npu",
            enable_tp_sync=False,
            enable_packed_verify=False,
        )
    )
    monkeypatch.delenv("TOKENSPEED_VERIFY_DIAG_PACKED_FULL", raising=False)
    monkeypatch.setitem(
        env_mod.global_server_args_dict, "enable_adaptive_verify", False
    )
    assert backend.cuda_graph_capture_variants(8) == ("default",)

    # Adaptive verify ON without diagnostic env still captures only "default".
    monkeypatch.setitem(env_mod.global_server_args_dict, "enable_adaptive_verify", True)
    assert backend.cuda_graph_capture_variants(8) == ("default",)

    # Diagnostic env only adds "packed_full" when adaptive verify is also ON.
    monkeypatch.setenv("TOKENSPEED_VERIFY_DIAG_PACKED_FULL", "1")
    assert backend.cuda_graph_capture_variants(8) == ("default", "packed_full")
    assert backend.packed_profile_variants(8) == ("default",)

    monkeypatch.setitem(
        env_mod.global_server_args_dict, "enable_adaptive_verify", False
    )
    assert backend.cuda_graph_capture_variants(8) == ("default",)


@pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
def test_ascend_full_verify_packed_broadcasts_output_pack_and_accumulates_prefix(
    monkeypatch,
):
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    batch, width, vocab = 2, 4, 64
    broadcast_calls: list[tuple[list[int], list[int]]] = []

    def agree_on_another_rank(self, *tensors):
        assert len(tensors) == 1
        assert tensors[0] is self._output_pack_buf
        # Broadcast must happen before prefix counts are accumulated.
        assert self._counts.sum().item() == 0
        pack = tensors[0]
        local_predict = pack[: batch * width].cpu().tolist()
        local_lengths = (
            pack[self._predict_max : self._predict_max + batch].cpu().tolist()
        )
        broadcast_calls.append((local_predict, local_lengths))
        # Simulate rank-0 authoritative overwrite inside _output_pack_buf.
        rank0_predict = torch.tensor(
            [20, 21, 22, 23, 30, 31, 32, 33], dtype=torch.int32, device=pack.device
        )
        rank0_lengths = torch.tensor([2, 3], dtype=torch.int32, device=pack.device)
        pack[: batch * width].copy_(rank0_predict)
        pack[self._predict_max : self._predict_max + batch].copy_(rank0_lengths)

    monkeypatch.setattr(
        AscendFullSamplingBackend, "maybe_broadcast", agree_on_another_rank
    )
    backend = AscendFullSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="batch",
            logprob_order="torch",
            max_bs=batch,
            max_draft_tokens_per_req=width,
            max_req_pool_size=batch,
            vocab_size=vocab,
            device="npu",
            enable_tp_sync=False,
            enable_packed_verify=False,
        )
    )
    params = [
        SamplingParams(temperature=1.0, top_k=1, top_p=1.0, seed=1),
        SamplingParams(temperature=1.0, top_k=1, top_p=1.0, seed=2),
    ]
    backend.prepare_step([11, 12], [1, 2], params, num_tokens_per_req=width)

    logits = torch.full((5, vocab), -20.0, dtype=torch.float32, device="npu")
    logits[0, 5] = 20.0
    logits[1, 6] = 20.0
    logits[2, 7] = 20.0
    logits[3, 10] = 20.0
    logits[4, 11] = 20.0
    logits_output = LogitsProcessorOutput(next_token_logits=logits)
    proposal_table = torch.zeros((batch + 1, width, vocab), device="npu")
    proposal_table[1, [0, 1, 2], [5, 6, 7]] = 1
    proposal_table[2, [0, 1, 2], [12, 13, 14]] = 1
    sampling_info = SamplingBatchInfo(
        req_pool_indices=torch.tensor([1, 2], dtype=torch.int64, device="npu"),
        draft_probs=proposal_table,
    )
    candidates = torch.tensor(
        [[0, 5, 6, 7], [0, 12, 13, 14]], dtype=torch.int32, device="npu"
    )
    query_start_loc = torch.tensor([0, 3, 5], dtype=torch.int64, device="npu")

    pred, lengths = backend.verify(
        logits_output,
        sampling_info,
        candidates,
        tree=None,
        query_start_loc=query_start_loc,
    )

    assert broadcast_calls == [([5, 6, 7, 0, 10, 0, 0, 0], [3, 1])]
    pack_buf = backend._output_pack_buf
    pack_start = pack_buf.data_ptr()
    pack_end = pack_start + pack_buf.numel() * pack_buf.element_size()
    for tensor in (pred, lengths):
        assert (
            tensor.untyped_storage().data_ptr() == pack_buf.untyped_storage().data_ptr()
        )
        assert pack_start <= tensor.data_ptr()
        assert tensor.data_ptr() + tensor.numel() * tensor.element_size() <= pack_end

    assert pred.view(batch, width).cpu().tolist() == [
        [20, 21, 22, 23],
        [30, 31, 32, 33],
    ]
    assert lengths.cpu().tolist() == [2, 3]

    expected_counts = torch.zeros((batch + 1, vocab), dtype=torch.int32)
    expected_counts[1, [20, 21]] = 1
    expected_counts[2, [30, 31, 32]] = 1
    assert torch.equal(backend._counts.cpu(), expected_counts)


@pytest.mark.skipif(not _HAS_ACCELERATOR, reason="runtime requires an accelerator")
@pytest.mark.parametrize("restore", [True, False])
def test_hybrid_verify_metadata_preserves_the_attention_window(restore):
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.forward_step import (
        ForwardStepRunner,
        prepare_capture_metadata,
    )
    from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding
    from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (
        HybridLinearAttnBackend,
    )
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    class Metadata(CachePoolBinding):
        device = "cpu"

        def __init__(self, requires_full_verify_window=False):
            self.requires_full_verify_window = requires_full_verify_window
            self.tokens = None
            self.offsets = None

        def init_forward_metadata_capture_cuda_graph(self, bs, *args, **kwargs):
            self.tokens = kwargs["num_tokens"]
            self.offsets = kwargs.get("decode_query_indptr")

        refresh_decode_metadata = init_forward_metadata_capture_cuda_graph

    full, linear, draft = Metadata(), Metadata(restore), Metadata()
    backend = HybridLinearAttnBackend(full, linear, [0])
    layout = AdaptiveVerifyLayout(
        query_capacity=8,
        candidate_width=8,
        query_start_loc=torch.tensor([0, 3, 8]),
        source_rows=torch.tensor([0, 1, 2, 8, 9, 10, 11, 12]),
    )
    slots = torch.tensor([0, 1])
    lengths = torch.tensor([32, 40])
    prepare_capture_metadata(
        backend,
        draft,
        memory_saver_adapter=TorchMemorySaverAdapter.create(enable=False, device="cpu"),
        batch_size=2,
        req_pool_indices=slots,
        seq_lens=lengths,
        block_tables={},
        num_tokens=8,
        cuda_graph_variant="default",
        verify_layout=layout,
    )
    assert draft.tokens == 16
    assert draft.offsets is None
    for leaf in (full, linear):
        assert leaf.tokens == (16 if restore else 8)
        assert leaf.offsets is (None if restore else layout.query_start_loc)

    runner = ForwardStepRunner.__new__(ForwardStepRunner)
    runner.attn_backend = backend
    runner.draft_attn_backend = None
    runner.max_tokens_per_req = 8
    runner._prepare_decode_metadata(
        2,
        2,
        slots,
        lengths,
        forward_mode=ForwardMode.DECODE,
        use_graph=True,
        settle=lambda: None,
        block_tables={},
        verify_layout=layout,
    )
    for leaf in (full, linear):
        assert leaf.tokens == (16 if restore else 8)
        assert leaf.offsets is (None if restore else layout.query_start_loc)


def test_hybrid_linear_verify_layout_preserved_without_polluting_full_attn(monkeypatch):
    if not _HAS_ACCELERATOR:
        from tokenspeed_kernel._triton import triton

        if getattr(triton.runtime.driver, "_active", None) is None:
            monkeypatch.setattr(
                triton.runtime.driver,
                "_active",
                SimpleNamespace(
                    get_current_target=lambda: SimpleNamespace(backend="cuda")
                ),
            )

    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.forward_step import (
        ForwardStepRunner,
        prepare_capture_metadata,
        target_verify_metadata,
    )
    from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding
    from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (
        HybridLinearAttnBackend,
    )
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    class Metadata(CachePoolBinding):
        device = "cpu"

        def __init__(self, requires_full_verify_window=False):
            self.requires_full_verify_window = requires_full_verify_window
            self.calls = []

        def init_forward_metadata_capture_cuda_graph(self, bs, *args, **kwargs):
            self.calls.append((bs, dict(kwargs)))

        refresh_decode_metadata = init_forward_metadata_capture_cuda_graph

    full, linear = Metadata(False), Metadata(True)
    backend = HybridLinearAttnBackend(full, linear, [0])
    layout = AdaptiveVerifyLayout(
        query_capacity=24,
        candidate_width=8,
        query_start_loc=torch.tensor([0, 6, 12, 18, 24]),
        source_rows=torch.arange(24),
        replay_variant="packed_full",
    )

    metadata = target_verify_metadata(backend, 4, 32, layout)
    assert metadata == {"num_tokens": 32, "linear_verify_layout": layout}
    assert "verify_layout" not in metadata
    assert "decode_query_indptr" not in metadata

    slots = torch.tensor([0, 1, 2, 3])
    lengths = torch.tensor([32, 40, 48, 56])
    prepare_capture_metadata(
        backend,
        None,
        memory_saver_adapter=TorchMemorySaverAdapter.create(enable=False, device="cpu"),
        batch_size=4,
        req_pool_indices=slots,
        seq_lens=lengths,
        block_tables={},
        num_tokens=24,
        cuda_graph_variant="packed_full",
        verify_layout=layout,
    )

    runner = ForwardStepRunner.__new__(ForwardStepRunner)
    runner.attn_backend = backend
    runner.draft_attn_backend = None
    runner.max_tokens_per_req = 8
    runner._prepare_decode_metadata(
        4,
        4,
        slots,
        lengths,
        forward_mode=ForwardMode.DECODE,
        use_graph=True,
        settle=lambda: None,
        block_tables={},
        verify_layout=layout,
    )

    assert len(full.calls) == 2
    assert len(linear.calls) == 2
    for (full_bs, full_kwargs), (linear_bs, linear_kwargs) in zip(
        full.calls, linear.calls, strict=True
    ):
        assert full_bs == 4
        assert full_kwargs["num_tokens"] == 32
        assert "linear_verify_layout" not in full_kwargs
        assert "verify_layout" not in full_kwargs
        assert "decode_query_indptr" not in full_kwargs

        assert linear_bs == 4
        assert linear_kwargs["num_tokens"] == 32
        assert "linear_verify_layout" not in linear_kwargs
        assert "decode_query_indptr" not in linear_kwargs
        got = linear_kwargs["verify_layout"]
        assert got is layout
        plan = capture_plan_for_layout(got)
        assert (plan.graph_bs, plan.query_capacity, plan.replay_variant) == (
            4,
            24,
            "packed_full",
        )


@pytest.mark.skipif(not _HAS_ACCELERATOR, reason="runtime requires an accelerator")
def test_weight_only_update_preserves_ascend_graph_costs(provider):
    from tokenspeed.runtime.execution.drafter.ascend_dflash_verify import (
        DFlashAdaptiveVerify,
    )
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.drafter.dflash_controller import (
        AdaptiveVerifyController,
    )
    from tokenspeed.runtime.execution.drafter.verify_calibration import (
        VerifyCalibration,
        VerifyCostTable,
    )
    from tokenspeed.runtime.execution.drafter.verify_feedback import VerifyFeedback

    controller = AdaptiveVerifyController(
        policy=VerifyBudgetPolicy(True, 1, 8, 0.02, reserve_padding_anchors=False),
        feedback=VerifyFeedback(draft_width=7),
        costs=VerifyCostTable(),
        provider=provider,
    )
    profile = VerifyCalibration(2, 1, 4096, 8, 10.0, ((8, 8.0),), 10)
    controller.costs.install("default", (profile,), policy_ms=0.1)
    controller.prepare_requests(["a", "b"], [1, 2], num_extends=0)
    drafter = object.__new__(DFlash)
    drafter._adaptive_verify = controller
    drafter._adaptive_npu = DFlashAdaptiveVerify(
        controller=controller, provider=provider
    )
    assert controller.feedback.snapshot()
    drafter._invalidate_verify_calibration(release_graphs=False)
    assert not controller.feedback.snapshot()
    assert controller.can_pack(graph_bs=2, replay_variant="default")
    drafter.release_round_graphs()
    assert not controller.can_pack(graph_bs=2, replay_variant="default")


def test_csr_chain_rejection_uses_residual_at_reject_and_target_at_boundary():
    probs = torch.tensor([[0.25, 0.75], [0.6, 0.4], [0.5, 0.5], [0.4, 0.6], [0.7, 0.3]])
    candidates = torch.tensor([[0, 1, 1], [0, 1, 1], [0, -1, -1]])
    table = torch.zeros(5, 3, 2)
    slots = torch.tensor([3, 1, 4])
    table[slots[:2], :-1, 1] = 1
    count, residual = packed_acceptance(
        probs,
        candidates,
        torch.tensor([0, 3, 5, 5]),
        torch.tensor([[0.5, 0.9, 0.0], [0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        recorded=table,
        recorded_slots=slots,
        threshold_single=1.0,
        threshold_acc=1.0,
    )
    assert count.tolist() == [1, 1, 0]
    torch.testing.assert_close(
        residual[:2], torch.stack((torch.tensor([1.0, 0.0]), probs[4]))
    )


@pytest.mark.skipif(not _HAS_ACCELERATOR, reason="runtime requires an accelerator")
@pytest.mark.parametrize("observe", [False, True])
def test_sample_native_block_records_point_confidence_at_bs1(observe):
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates

    width, vocab = 8, 4
    states = RuntimeStates(1, vocab, vocab, width, device="cpu")
    states.init_point_proposals(width)

    @dataclass
    class Buffers:
        state_write_req_pool_indices_buf = torch.tensor([0])

    class CpuConfidence:
        # The production recorder launches Ascend kernels. Use its math on CPU.
        def local_excluded(self, logits, peaks, ids, vocab_start):
            return (logits - peaks[:, None]).exp().sum(1) - 1

        def normalize(self, excluded, out):
            peak = 1 / (1 + excluded)
            out.copy_(torch.stack((peak, peak, excluded * peak), dim=1))

    class Drafter(DFlash):
        def __init__(self):
            BaseDrafter.__init__(
                self, width, runtime_states=states, input_buffers=Buffers()
            )
            self._shares_dp_head = False
            self._native_bs1 = True
            self._adaptive_query_extent = width
            self._raw_verify_accept_len = torch.empty(1) if observe else None
            self._confidence_recorder = CpuConfidence()
            self._next_draft_confidence = torch.full((1, width - 1, 3), -1.0)
            self._point_confidence_scratch = torch.empty(width - 1, 3)
            self._pending_confidence_out = None

        def _draft_block_logits(self, draft_hidden):
            return draft_hidden[:, 1:].transpose(0, 1)

    drafter = Drafter()
    hidden = torch.eye(vocab).repeat(2, 1).unsqueeze(0)
    block_ids = torch.full((1, width), 3, dtype=torch.int32)
    tokens = drafter._sample_native_block(
        hidden, block_ids, torch.empty_like(block_ids), base_ctx=None
    )
    assert tokens.tolist() == [[3, 1, 2, 3, 0, 1, 2, 3]]
    assert torch.equal(states.draft_sample_ids[:1], tokens[:, 1:])
    if observe:
        peak = hidden[:, 1:].softmax(-1).amax(-1)
        torch.testing.assert_close(
            drafter._next_draft_confidence, torch.stack((peak, peak, 1 - peak), -1)
        )
    else:
        assert (drafter._next_draft_confidence == -1).all()
    assert drafter._pending_confidence_out is None


@pytest.mark.skipif(not _HAS_ACCELERATOR, reason="runtime requires an accelerator")
@pytest.mark.parametrize("native_bs1", [False, True])
@pytest.mark.parametrize("dump", [None, "jsonl", "pt"])
def test_observer_sees_raw_and_committed_lengths(
    native_bs1, dump, tmp_path, monkeypatch, request
):
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.execution.types import StopCriteria
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.utils.env import envs

    width, vocab = 8, 16
    device = "npu" if _HAS_NPU else "cpu"
    states = RuntimeStates(1, vocab, vocab, width, device=device)
    states.bind_stop_criteria([1], [0], [StopCriteria((9,), 64)])
    states.valid_cache_lengths[0] = 16
    slots = torch.zeros(1, dtype=torch.int64, device=device)

    @dataclass
    class Buffers:
        max_bs = 1
        req_pool_indices_buf = slots
        state_write_req_pool_indices_buf = slots
        state_write_padding_pool_index = 1
        input_ids_buf = torch.arange(width, dtype=torch.int32, device=device)
        seq_lens_buf = torch.tensor([24], dtype=torch.int32, device=device)
        force_single_token_verify_buf = torch.zeros(1, dtype=torch.bool, device=device)
        input_lengths_buf = torch.full((1,), width, dtype=torch.int32, device=device)
        extend_prompt_lens_buf = input_lengths_buf[:0]

    if dump:
        monkeypatch.setenv("TOKENSPEED_VERIFY_DUMP_DIR", str(tmp_path))
    else:
        monkeypatch.delenv("TOKENSPEED_VERIFY_DUMP_DIR", raising=False)
    if dump == "pt":
        monkeypatch.setitem(
            sys.modules, "tokenspeed.runtime.execution.drafter.verify_observer", None
        )
    snapshots = []
    drafter = DFlash.__new__(DFlash)
    BaseDrafter.__init__(drafter, width, runtime_states=states, input_buffers=Buffers())
    drafter.device = torch.device(device)
    drafter._adaptive_enabled = native_bs1
    drafter._native_bs1 = native_bs1
    drafter._adaptive_verify = None
    drafter._adaptive_layout = None
    drafter._adaptive_npu = object() if native_bs1 else None
    drafter._adaptive_query_extent = width if native_bs1 else None
    drafter._verify_dump_dir = envs.TOKENSPEED_VERIFY_DUMP_DIR.get()
    drafter._confidence_recorder = None
    drafter._next_draft_confidence = None
    drafter._observed_confidence = None
    drafter._verify_slot_owners = {}
    if not dump:
        drafter.register_verify_observer(snapshots.append)
    drafter.initialize_verify_capture()
    if dump == "jsonl":
        request.addfinalizer(drafter._verify_observer.close)
    elif dump == "pt":
        assert drafter._verify_observer is None
    drafter.prepare_request_state([1], [0], 0)
    if _HAS_NPU:
        states.draft_confidence[0].fill_(0.5)

    class FixedSampler:
        config = SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="batch",
            logprob_order="torch",
            enable_packed_verify=False,
        )

    class Executor(ModelExecutor):
        def __init__(self):
            self.drafter = drafter
            self.input_buffers = drafter.input_buffers
            self.runtime_states = states
            self.request_ends = torch.zeros_like(slots, dtype=torch.int32)
            self.full_vocab_topk = None
            self.sampling_backend = FixedSampler()
            self.tokens = torch.tensor(
                [3, 9, 5, 6, 7, 8, 10, 11], dtype=torch.int32, device=device
            )
            self.raw_input = torch.tensor([8], dtype=torch.int32, device=device)
            self.lengths = torch.empty_like(self.raw_input)

        def _sample_and_verify(self, logits_output, sampling_info, ctx, candidates):
            self.lengths.copy_(self.raw_input)
            return self.tokens, self.lengths

    executor = Executor()
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=0,
        output_layout=ForwardOutputLayout(0, 0, 1, width),
        input_num_tokens=width,
        forward_mode=ForwardMode.DECODE,
    )
    output = LogitsProcessorOutput(next_token_logits=None)
    info = SamplingBatchInfo(req_pool_indices=slots)

    def sample():
        with drafter.target_forward_context(ctx):
            return executor._run_sampling(output, info, ctx)[1]

    lengths = sample()
    if _HAS_NPU:
        states.stopped.zero_()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            lengths = sample()
        states.stopped.zero_()
        executor.raw_input.fill_(6)
        graph.replay()

    with monkeypatch.context() as patch:
        if not dump:
            original_to = torch.Tensor.to

            def check_to(tensor, *args, **kwargs):
                dest = kwargs.get("device", args[0] if args else None)
                if (
                    isinstance(dest, (str, torch.device))
                    and torch.device(dest).type == "cpu"
                ):
                    pytest.fail("observer path copied a tensor to CPU")
                return original_to(tensor, *args, **kwargs)

            patch.setattr(torch.Tensor, "to", check_to)
            patch.setattr(
                torch.Tensor,
                "cpu",
                lambda *args, **kwargs: pytest.fail("observer called cpu()"),
            )
        drafter.observe_round_outcomes(
            ctx, output_lengths=lengths, request_ends=executor.request_ends
        )
    assert ctx.adaptive_verify_layout is None
    raw = 6 if _HAS_NPU else 8
    if dump == "jsonl":
        drafter._verify_observer.flush()
        (artifact,) = tmp_path.glob("verify-*.jsonl")
        (row,) = [json.loads(line) for line in artifact.read_text().splitlines()]
        assert not list(tmp_path.glob("verify-*.pt"))
        expected = {
            "raw_verify_accept_len": raw,
            "committed_len": 2,
            "ended": True,
            "qlen": width,
            "candidate_ids": list(range(1, width)),
            "seq_lens": 24,
            "frontier": 16,
            "slot_id": 0,
            "slot_generation": 0,
            "forced_single": False,
            "request_id": 1,
            "actual_bs": 1,
            "graph_bs": 1,
            "query_capacity": width,
            "padded": False,
            "replay_variant": "native",
            "proposal_kind": "point",
            "valid_flag": _HAS_NPU,
        }
        assert {key: row[key] for key in expected} == expected
        for field in ("q_max", "q_selected", "excluded_mass"):
            assert row[field] == [0.5 if _HAS_NPU else 0.0] * (width - 1)
        return
    if dump == "pt":
        assert not list(tmp_path.glob("verify-*.jsonl"))
        (artifact,) = tmp_path.glob("verify-*.pt")
        data = torch.load(artifact, weights_only=True)
    else:
        (snapshot,) = snapshots
        data = vars(snapshot)
        assert snapshot.committed_len is lengths
        assert snapshot.request_ends is executor.request_ends
        assert (
            snapshot.raw_verify_accept_len.data_ptr()
            == drafter._raw_verify_accept_len.data_ptr()
        )
        assert snapshot.candidate_ids.device == lengths.device
    assert data["raw_verify_accept_len"].tolist() == [raw]
    assert data["committed_len"].tolist() == [2]
    assert data["request_ends"].bool().tolist() == [True]
    assert data["query_lengths"].tolist() == [8]
    assert data["candidate_ids"].tolist() == [list(range(1, width))]
    assert data["seq_lens"].tolist() == [24]
    assert data["frontier"].tolist() == [16]
    assert data["slot_id"].tolist() == [0]
    assert data["slot_generation"].tolist() == [0]
    assert data["forced_single"].tolist() == [False]
    assert data["request_id"] == (1,)
    assert data["actual_bs"] == data["graph_bs"] == 1
    assert data["padded"] is False
    assert data["query_capacity"] == width
    assert data["replay_variant"] == "native"
    assert data["proposal_kind"] == "point"
    if _HAS_NPU:
        torch.testing.assert_close(
            data["draft_confidence"],
            torch.full((1, width - 1, 3), 0.5, device=data["draft_confidence"].device),
        )
    else:
        assert data["draft_confidence"] is None


@pytest.mark.skipif(not _HAS_ACCELERATOR, reason="runtime requires an accelerator")
def test_observer_sees_packed_inputs_and_slot_reuse(provider):
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates

    width, graph_bs, capacity = 8, 4, 16
    states = RuntimeStates(3, 64, 64, width, device="cpu")
    states.init_draft_probs(spec_num_tokens=width, reject_threshold=1.0)
    states.init_draft_confidence(width)
    states.valid_cache_lengths[:2] = torch.tensor([17, 30])
    states.draft_confidence[0].fill_(0.2)
    states.draft_confidence[1].fill_(0.4)

    class Buffers:
        max_bs = graph_bs
        req_pool_indices_buf = torch.tensor([1, 0, 0, 0])
        seq_lens_buf = torch.tensor([38, 25, 1, 1], dtype=torch.int32)
        input_ids_buf = torch.arange(graph_bs * width, dtype=torch.int32)
        positions_buf = torch.arange(graph_bs * width)
        mrope_positions_buf = positions_buf.expand(3, -1).clone()
        input_start_offsets_buf = torch.arange(0, (graph_bs + 1) * width, width)
        force_single_token_verify_buf = torch.tensor([False, True, False, False])

        def ngram_model_kwargs(self, num_tokens):
            return {}

    buffers = Buffers()
    drafter = DFlash.__new__(DFlash)
    BaseDrafter.__init__(drafter, width, runtime_states=states, input_buffers=buffers)
    drafter.device = torch.device("cpu")
    drafter._adaptive_verify = drafter._adaptive_npu = None
    drafter._native_bs1 = False
    drafter._verify_slot_owners = {}
    drafter._verify_dump_dir = None
    drafter._adaptive_query_extent = capacity
    layout = provider.capture_layout(batch_size=graph_bs, query_capacity=capacity)
    write_prefix_layout(torch.tensor([6, 2, 0, 0]), layout)
    drafter._adaptive_layout = layout
    observations = []
    drafter.register_verify_observer(observations.append)
    drafter.initialize_verify_capture()

    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=graph_bs,
        num_extends=0,
        output_layout=ForwardOutputLayout(0, 0, graph_bs, width),
        input_num_tokens=width * graph_bs,
        forward_mode=ForwardMode.DECODE,
    )
    # Slot 0 is reused; slot 1 keeps its owner through the batch reorder.
    drafter.prepare_request_state([101, 201], [0, 1], 0)
    drafter.prepare_request_state([102], [0], 1)
    drafter.prepare_request_state([201, 102], [1, 0], 0)
    with drafter.target_forward_context(ctx):
        assert buffers.input_ids_buf[:8].tolist() == [0, 1, 2, 3, 4, 5, 8, 9]
    drafter.capture_raw_verify_accept_len(ctx, torch.tensor([4, 2, 0, 0]))
    ctx.bs = 2

    # The observer must report the verify inputs even after the runtime advances
    # the frontier and reuses input storage.
    states.valid_cache_lengths.add_(2)
    states.draft_confidence.zero_()
    buffers.input_ids_buf.zero_()
    buffers.seq_lens_buf.zero_()
    buffers.req_pool_indices_buf.zero_()
    buffers.force_single_token_verify_buf.zero_()
    drafter.observe_round_outcomes(
        ctx,
        output_lengths=torch.tensor([3, 1]),
        request_ends=torch.tensor([True, False]),
        graph_bs=graph_bs,
        replay_variant="default:query16",
    )
    (snapshot,) = observations
    assert snapshot.request_id == (201, 102)
    assert snapshot.slot_id.tolist() == [1, 0]
    assert snapshot.slot_generation.tolist() == [0, 1]
    assert snapshot.candidate_ids.tolist() == [list(range(1, 8)), list(range(9, 16))]
    assert snapshot.frontier.tolist() == [30, 17]
    assert snapshot.seq_lens.tolist() == [38, 25]
    assert snapshot.forced_single.tolist() == [False, True]
    assert snapshot.raw_verify_accept_len.tolist() == [4, 2]
    assert snapshot.committed_len.tolist() == [3, 1]
    assert snapshot.request_ends.tolist() == [True, False]
    assert snapshot.query_lengths.tolist() == [6, 2]
    expected_confidence = torch.tensor([0.4, 0.2]).view(2, 1, 1).expand(-1, 7, 3)
    torch.testing.assert_close(snapshot.draft_confidence, expected_confidence)
    assert snapshot.actual_bs == 2
    assert snapshot.graph_bs == graph_bs
    assert snapshot.query_capacity == capacity
    assert snapshot.padded
    assert snapshot.replay_variant == "default:query16"
    assert snapshot.proposal_kind == "dense"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_verify_storage_survives_repeated_weights_release():
    pytest.importorskip("torch_memory_saver")

    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    class Buffers:
        max_bs = 2

        def __init__(self):
            self.req_pool_indices_buf = torch.tensor([0, 1], device="cuda")
            self.input_ids_buf = torch.arange(16, dtype=torch.int32, device="cuda")
            self.seq_lens_buf = torch.tensor([16, 24], dtype=torch.int32, device="cuda")
            self.force_single_token_verify_buf = torch.zeros(
                2, dtype=torch.bool, device="cuda"
            )

    drafter = DFlash.__new__(DFlash)
    drafter.device = torch.device("cuda")
    drafter._verify_dump_dir = None
    drafter._verify_slot_owners = {}
    drafter._adaptive_verify = drafter._adaptive_npu = None
    drafter._adaptive_layout = None
    drafter._adaptive_query_extent = None
    drafter._native_bs1 = False
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=2,
        num_extends=0,
        output_layout=ForwardOutputLayout(0, 0, 2, 8),
        input_num_tokens=16,
        forward_mode=ForwardMode.DECODE,
    )
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    snapshots = []
    with saver.named_region("runtime_states"):
        layout_provider = DefaultDFlashVerifyProvider(
            width=8, max_bs=2, device="cuda", single_rank=True
        )
        states = RuntimeStates(2, 16, 16, 8, device="cuda")
        states.init_draft_confidence(8)
        BaseDrafter.__init__(drafter, 8, input_buffers=Buffers(), runtime_states=states)
        drafter.register_verify_observer(snapshots.append)
        drafter.initialize_verify_capture()
        lengths = torch.full((2,), 8, dtype=torch.int32, device="cuda")
        ends = torch.zeros_like(lengths)
    drafter.prepare_request_state([1, 2], [0, 1], 0)

    def observed_addresses(snapshot):
        return tuple(
            tensor.data_ptr()
            for name, tensor in vars(snapshot).items()
            if name != "query_lengths" and isinstance(tensor, torch.Tensor)
        )

    for i in (8, 6):
        layout = layout_provider.capture_layout(batch_size=2, query_capacity=i)
        mask = scatter_valid_mask(layout)
        mask_address = mask.data_ptr()
        lengths.fill_(i)
        states.valid_cache_lengths[:2].fill_(i)
        states.draft_confidence.fill_(0.5)
        with drafter.target_forward_context(ctx):
            pass
        drafter.capture_raw_verify_accept_len(ctx, lengths)
        drafter.observe_round_outcomes(ctx, output_lengths=lengths, request_ends=ends)
        addresses = observed_addresses(snapshots.pop())
        torch.cuda.synchronize()
        saver.pause(tag="weights")
        try:
            torch.cuda.empty_cache()
            assert not any(
                segment["device"] == torch.cuda.current_device()
                and tuple(segment["segment_pool_id"]) == (0, 0)
                for segment in torch.cuda.memory_snapshot()
            )
        finally:
            saver.resume(tag="weights")
        # Observe the restored buffers before capturing the next round.
        drafter.observe_round_outcomes(ctx, output_lengths=lengths, request_ends=ends)
        snapshot = snapshots.pop()
        assert observed_addresses(snapshot) == addresses
        assert mask.data_ptr() == mask_address
        assert mask.view(2, 8).sum(1).tolist() == [i // 2, i // 2]
        assert snapshot.raw_verify_accept_len.tolist() == [i, i]
        assert snapshot.frontier.tolist() == [i, i]
        assert snapshot.slot_generation.tolist() == [0, 0]
        assert snapshot.candidate_ids.tolist() == [
            list(range(1, 8)),
            list(range(9, 16)),
        ]
        assert snapshot.seq_lens.tolist() == [16, 24]
        assert snapshot.slot_id.tolist() == [0, 1]
        assert snapshot.forced_single.tolist() == [False, False]
        assert (snapshot.draft_confidence == 0.5).all()
        del snapshot


def test_ascend_draft_proposal_sampler_logs_branch_once(monkeypatch):
    from tokenspeed.runtime.sampling.backends import ascend_full as af

    vocab = 8
    pool_size = 4
    recorded = []

    @dataclass
    class States:
        vocab_size = vocab
        draft_probs = torch.zeros((pool_size, 8, vocab), dtype=torch.float32)
        draft_probs_sentinel = 0.0
        draft_sample_ids = torch.zeros((pool_size, 8), dtype=torch.int32)

        def record_draft_samples(self, slots, ids, *, step):
            recorded.append((slots.clone(), ids.clone(), step))

    @dataclass
    class Buffers:
        req_pool_indices_buf = torch.tensor([0, 1], dtype=torch.int32)
        state_write_req_pool_indices_buf = torch.tensor([0, 1], dtype=torch.int32)

    @dataclass
    class Backend:
        _temperature_pool = torch.ones(pool_size, dtype=torch.float32)
        _top_k_pool = torch.ones(pool_size, dtype=torch.int32)
        _draft_coins = torch.full((pool_size, 8), 0.5, dtype=torch.float32)

    messages = []
    monkeypatch.setattr(af.logger, "info", messages.append)

    calls = []

    def fake_draft_op(q, coins, forced, write, probs_buf, columns, step, sentinel):
        calls.append((q.shape, columns.dtype, columns.stride(1), step))
        columns.copy_(forced.transpose(0, 1))

    monkeypatch.setattr(af, "resolve_draft_writer", lambda: fake_draft_op)
    sampler = af.AscendDraftProposalSampler(Backend(), States(), Buffers(), None)
    logits = torch.randn(3, 2, vocab, dtype=torch.float32)
    out = torch.empty((2, 3), dtype=torch.int32)
    sampler.propose(logits, step=0, out=out)
    sampler.propose(logits, step=0, out=out)
    assert len(calls) == 2
    assert len(messages) == 1
    assert "writer=npu_post_topk_sample.draft" in messages[0]
    assert "PrivateUse1=" in messages[0]
    assert "columns.dtype=torch.int32" in messages[0]
    assert "columns.stride(1)=1" in messages[0]

    messages.clear()
    monkeypatch.setattr(af, "resolve_draft_writer", lambda: None)
    unfused = af.AscendDraftProposalSampler(Backend(), States(), Buffers(), None)
    monkeypatch.setattr(
        unfused, "_sample_unfused", lambda q, coins, forced, write, cols, step: None
    )
    unfused.propose(logits, step=0, out=out)
    assert len(messages) == 1
    assert "writer=_sample_unfused" in messages[0]
    assert "draft_op_bound=False" in messages[0]


def test_dflash_auto_registers_verify_observer_from_env(tmp_path, monkeypatch):
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.dflash import DFlash

    created = []

    class FakeObserver:
        @classmethod
        def from_env(cls, **kwargs):
            created.append(kwargs)
            return lambda obs: None

    fake_mod = ModuleType("tokenspeed.runtime.execution.drafter.verify_observer")
    fake_mod.VerifyObserver = FakeObserver
    monkeypatch.setitem(
        sys.modules, "tokenspeed.runtime.execution.drafter.verify_observer", fake_mod
    )
    monkeypatch.setenv("TOKENSPEED_VERIFY_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("TOKENSPEED_VERIFY_REPLICA_ID", "1")
    monkeypatch.setenv("TOKENSPEED_VERIFY_EP_GROUP_ID", "2")

    @dataclass
    class Buffers:
        max_bs = 4

    drafter = DFlash.__new__(DFlash)
    BaseDrafter.__init__(drafter, 8, input_buffers=Buffers())
    drafter.device = torch.device("cpu")
    drafter._adaptive_enabled = False
    drafter._native_bs1 = False
    drafter._verify_dump_dir = str(tmp_path)
    drafter.target_model = SimpleNamespace(mapping=SimpleNamespace(rank=5))
    drafter.initialize_verify_capture()

    assert drafter._verify_observer is not None
    assert created == [
        {
            "max_bs": 4,
            "device": torch.device("cpu"),
            "spec_num_tokens": 8,
            "replica_id": 1,
            "ep_group_id": 2,
            "rank": 5,
        }
    ]


def test_observer_receives_step_id_and_idle_rounds():
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout

    @dataclass
    class States:
        future_draft_q = None
        draft_probs = None
        point_proposals = True
        vocab_size = 16
        draft_confidence = None

    @dataclass
    class Buffers:
        max_bs = 4

    observed = []
    drafter = DFlash.__new__(DFlash)
    BaseDrafter.__init__(drafter, 8, runtime_states=States(), input_buffers=Buffers())
    drafter.device = torch.device("cpu")
    drafter._adaptive_enabled = False
    drafter._native_bs1 = False
    drafter._adaptive_verify = None
    drafter._adaptive_npu = None
    drafter._verify_dump_dir = None
    drafter._observed_confidence = None
    drafter.register_verify_observer(observed.append)
    drafter.initialize_verify_capture()

    idle_ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=0,
        num_extends=0,
        output_layout=ForwardOutputLayout(0, 0, 0, 8),
        input_num_tokens=0,
        forward_mode=ForwardMode.IDLE,
    )
    empty = torch.empty(0, dtype=torch.int32)
    drafter.observe_round_outcomes(
        idle_ctx,
        output_lengths=empty,
        request_ends=empty,
        graph_bs=1,
        replay_variant="native",
        step_id=7,
    )
    (snap,) = observed
    assert snap.step_id == 7
    assert snap.actual_bs == 0
    assert snap.graph_bs == 1
    assert snap.query_capacity == 8
    assert snap.padded is True
    assert snap.replay_variant == "native"
    assert snap.proposal_kind == "point"
    assert snap.raw_verify_accept_len.numel() == 0
    assert snap.seq_lens.numel() == 0


def test_executor_step_id_lockstep_between_active_and_idle_ranks(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from tokenspeed.runtime.execution import model_executor as me
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.types import StopCriteria
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    class CpuEvent:
        def record(self):
            pass

    class CpuStream:
        def wait_stream(self, other):
            pass

    class CpuDeviceModule:
        def default_stream(self, device):
            return CpuStream()

        def Stream(self):
            return CpuStream()

        def stream(self, stream):
            return nullcontext()

        def Event(self):
            return CpuEvent()

    orig_tensor = torch.tensor
    monkeypatch.setattr(
        me.torch,
        "tensor",
        lambda *args, **kwargs: orig_tensor(
            *args, **{k: (False if k == "pin_memory" else v) for k, v in kwargs.items()}
        ),
    )
    monkeypatch.setattr(me, "stages_packed_prefill_inputs", lambda device: False)
    monkeypatch.setattr(
        me,
        "build_managed_cache_metadata",
        lambda *args, **kwargs: SimpleNamespace(
            tables=lambda **kw: {}, tables_cpu=lambda **kw: {}
        ),
    )

    def make_rank():
        max_bs, width = 2, 8

        @dataclass
        class States:
            future_draft_q = None
            draft_probs = None
            point_proposals = True
            vocab_size = 16
            draft_confidence = None
            valid_cache_lengths = torch.full((max_bs + 1,), 16, dtype=torch.int32)

            def bind_stop_criteria(self, *args):
                pass

            def reset_states(self, rows, values):
                pass

        @dataclass
        class Buffers:
            req_pool_indices_buf = torch.tensor([0, 1], dtype=torch.int64)
            state_write_req_pool_indices_buf = torch.tensor([0, 1], dtype=torch.int64)
            input_ids_buf = torch.arange(max_bs * width, dtype=torch.int32)
            seq_lens_buf = torch.full((max_bs,), 24, dtype=torch.int32)
            input_lengths_buf = torch.full((max_bs,), width, dtype=torch.int32)
            extend_prefix_lens_buf = torch.zeros(max_bs, dtype=torch.int32)
            extend_prefix_lens_cpu = [0]
            extend_seq_lens_buf = torch.zeros(max_bs, dtype=torch.int32)
            extend_seq_lens_cpu = [0]
            extend_replay_lens_cpu = [0]
            extend_prompt_lens_cpu = [0]
            extend_state_checkpoint_lens_cpu = [0]
            force_single_token_verify_buf = torch.zeros(max_bs, dtype=torch.bool)

            def load_round_inputs(self, *args, **kwargs):
                return None

            def fill_input_buffers(self, *args, **kwargs):
                return None

            def fresh_execution_slots(self):
                return torch.empty(0, dtype=torch.int64)

            def fill_dummy_decode_buffers(self, **kwargs):
                pass

        observed = []
        states = States()
        buffers = Buffers()
        buffers.max_bs = max_bs
        drafter = DFlash.__new__(DFlash)
        BaseDrafter.__init__(
            drafter, width, runtime_states=states, input_buffers=buffers
        )
        drafter.device = torch.device("cpu")
        drafter._adaptive_enabled = False
        drafter._native_bs1 = False
        drafter._adaptive_verify = None
        drafter._adaptive_npu = None
        drafter._adaptive_query_extent = None
        drafter._adaptive_layout = None
        drafter._verify_dump_dir = None
        drafter._observed_confidence = None
        drafter._verify_slot_owners = {}
        drafter._verify_request_ids = ()
        drafter._adaptive_partial_feedback = False
        drafter.draft_model_runner = None
        drafter.on_slots_reset = lambda *args: None
        drafter.finish_round = lambda *args: None
        drafter.register_verify_observer(observed.append)
        drafter.initialize_verify_capture()

        executor = me.ModelExecutor.__new__(me.ModelExecutor)
        executor.device = "cpu"
        executor.device_module = CpuDeviceModule()
        executor.default_stream = CpuStream()
        executor.execution_stream = CpuStream()
        executor.log_step = 0
        executor._verify_step_id = 0
        executor._prev_decode_bs = 0
        executor.drafter = drafter
        executor.runtime_states = states
        executor.input_buffers = buffers
        executor.request_ends = torch.zeros(max_bs, dtype=torch.int32)
        executor.tree_spec = None
        executor.grammar_runtime = None
        executor.memory_saver_adapter = None
        executor._cache_runtime_contract = SimpleNamespace(group_specs=())
        executor._validate_page_ids = False
        executor.config = SimpleNamespace(
            spec_algo="DFLASH",
            spec_num_tokens=width,
            output_length=width,
            query_shard_size=1,
            grammar_backend=None,
            model_is_mrope=False,
            overlap_schedule_depth=0,
            prefill_only=False,
        )
        executor.attn_backend = SimpleNamespace(
            skips_incomplete_prefill_outputs=False,
            needs_remote_cache_admissions=False,
            invalidate_cache_residency=lambda *args, **kwargs: None,
            prepare_remote_cache_slots=lambda *args, **kwargs: None,
            reset_request_workspace=lambda *args, **kwargs: None,
        )
        executor.token_to_kv_pool = None
        executor.dspark_context_producer = None
        executor.mm_runtime = SimpleNamespace(
            build_positions_override=lambda **kwargs: None
        )
        executor.nan_guard = SimpleNamespace(
            reset=lambda bs: None,
            flags_cpu=torch.zeros(max_bs, dtype=torch.bool),
        )
        executor.model_runner = SimpleNamespace(
            mapping=SimpleNamespace(requires_forward_coordination=False)
        )
        executor.sampling_backend = SimpleNamespace(
            config=SimpleNamespace(
                enable_output_logprobs=False, synthetic_acceptance_length=None
            ),
            supports_packed_verify_output_logprobs=True,
            set_prefill_chunks=lambda *args, **kwargs: None,
            prepare_step=lambda **kwargs: None,
            get_packed_output_d2h=lambda tokens, lengths: None,
        )
        executor.complete_pending_drafting = lambda: None
        executor._reset_valid_cache_length = lambda *args: None
        executor._compact_decode_group_ids = lambda: frozenset()
        executor._input_logprob_rows = lambda *args: None
        executor._build_sampling_info = lambda bs, num_extends: SimpleNamespace()
        executor._log_dp_sampling_route = lambda bs, ctx: None
        executor._update_runtime_state = lambda **kwargs: None
        executor.execute_draft_generation = lambda **kwargs: None

        def run_forward_step(*, bs, ctx, **kwargs):
            if bs > 0 and ctx.num_extends == 0:
                drafter.capture_raw_verify_accept_len(
                    ctx, torch.full((bs,), width, dtype=torch.int32)
                )
                with drafter.target_forward_context(ctx):
                    pass
            return (
                torch.zeros(bs * width, dtype=torch.int32),
                torch.full((bs,), 4, dtype=torch.int32),
                None,
                None,
                None,
            )

        executor.__dict__["forward_step"] = type(
            "Step",
            (),
            {
                "draft_overlap": None,
                "last_graph_bs": 1,
                "last_graph_variant": "native",
                "can_run": staticmethod(lambda bs, ctx: True),
                "padded_bs": staticmethod(lambda bs, ctx: max(1, bs)),
                "__call__": staticmethod(run_forward_step),
            },
        )()
        return executor, observed

    active, active_obs = make_rank()
    extend_rank, extend_obs = make_rank()
    idle, idle_obs = make_rank()

    class ForwardOp:
        def __init__(self, extends, lengths):
            self._extends = extends
            self.input_lengths = lengths
            self.request_ids = [f"cmpl-r{i}" for i in range(len(lengths))]
            self.request_pool_indices = list(range(len(lengths)))
            self.extend_prefix_lens = [0] * extends
            self.prefill_lengths = lengths[:extends]
            self.input_ids = list(range(sum(self.prefill_lengths)))

        def num_extends(self):
            return self._extends

    # Simulate auxiliary execution_stream helpers on the active rank before steps;
    # these must NEVER increment _verify_step_id.
    active._write_valid_cache_lengths([0], [16])
    active.prepare_remote_cache_slots([0], remote_prefill=None)
    assert active._verify_step_id == 0

    dp_prefill = SimpleNamespace(
        global_num_tokens=[8, 8, 0],
        global_batch_size=[1, 1, 0],
        global_num_decodes=[0, 0, 0],
        prompt_logprob_ranks=(),
        all_decode_or_idle=False,
        all_extend=True,
    )
    dp_mixed = SimpleNamespace(
        global_num_tokens=[8, 8, 0],
        global_batch_size=[1, 1, 0],
        global_num_decodes=[1, 0, 0],
        prompt_logprob_ranks=(),
        all_decode_or_idle=False,
        all_extend=False,
    )
    dp_decode = SimpleNamespace(
        global_num_tokens=[8, 8, 0],
        global_batch_size=[1, 1, 0],
        global_num_decodes=[1, 1, 0],
        prompt_logprob_ranks=(),
        all_decode_or_idle=True,
        all_extend=False,
    )

    # Step 1: pure prefill across all ranks -> zero observations, step_id=1
    active.execute_forward_op(
        ForwardOp(1, [8]),
        [SamplingParams(seed=17)],
        dp_metadata=dp_prefill,
        ngram_inputs=None,
        request_history_seeds=None,
        input_logprob_plan=None,
        sampled_top_k=0,
        stop_criteria=[StopCriteria((), 64)],
        admission_ids=[10],
    )
    extend_rank.execute_forward_op(
        ForwardOp(1, [8]),
        [SamplingParams(seed=17)],
        dp_metadata=dp_prefill,
        ngram_inputs=None,
        request_history_seeds=None,
        input_logprob_plan=None,
        sampled_top_k=0,
        stop_criteria=[StopCriteria((), 64)],
        admission_ids=[11],
    )
    idle.execute_idle_forward(dp_prefill)
    assert (
        active._verify_step_id
        == extend_rank._verify_step_id
        == idle._verify_step_id
        == 1
    )
    assert active_obs == [] and extend_obs == [] and idle_obs == []

    # Interleave another cache length write before Step 2
    active._write_valid_cache_lengths([0], [17])

    # Step 2: mixed prefill + decode across 3 DP ranks (DECODE, EXTEND, IDLE)
    active.execute_forward_op(
        ForwardOp(0, [8]),
        [SamplingParams(seed=17)],
        dp_metadata=dp_mixed,
        ngram_inputs=None,
        request_history_seeds=None,
        input_logprob_plan=None,
        sampled_top_k=0,
        stop_criteria=[StopCriteria((), 64)],
        admission_ids=[10],
    )
    extend_rank.execute_forward_op(
        ForwardOp(1, [8]),
        [SamplingParams(seed=17)],
        dp_metadata=dp_mixed,
        ngram_inputs=None,
        request_history_seeds=None,
        input_logprob_plan=None,
        sampled_top_k=0,
        stop_criteria=[StopCriteria((), 64)],
        admission_ids=[12],
    )
    idle.execute_idle_forward(dp_mixed)
    assert (
        active._verify_step_id
        == extend_rank._verify_step_id
        == idle._verify_step_id
        == 2
    )

    # Step 3: active decode + active decode + idle peer
    for rank, adm in ((active, 10), (extend_rank, 12)):
        rank.execute_forward_op(
            ForwardOp(0, [8]),
            [SamplingParams(seed=17)],
            dp_metadata=dp_decode,
            ngram_inputs=None,
            request_history_seeds=None,
            input_logprob_plan=None,
            sampled_top_k=0,
            stop_criteria=[StopCriteria((), 64)],
            admission_ids=[adm],
        )
    idle.execute_idle_forward(dp_decode)
    assert (
        active._verify_step_id
        == extend_rank._verify_step_id
        == idle._verify_step_id
        == 3
    )

    for obs_list in (active_obs, extend_obs, idle_obs):
        assert [obs.step_id for obs in obs_list] == [2, 3]
        assert [obs.proposal_step_id for obs in obs_list] == [2, 3]
        assert [obs.feedback_available_step for obs in obs_list] == [4, 5]
    assert [obs.actual_bs for obs in active_obs] == [1, 1]
    assert all(obs.request_id == ("r0",) and obs.seed == (17,) for obs in active_obs)
    assert [obs.actual_bs for obs in extend_obs] == [0, 1]
    assert [obs.actual_bs for obs in idle_obs] == [0, 0]
