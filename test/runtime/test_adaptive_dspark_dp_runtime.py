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

"""Distributed adaptive verification agreement and CED count exchange."""

import gc
import os
import weakref
from contextlib import contextmanager

import pytest
import torch
from torch import nn

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.distributed.process_group_manager import process_group_manager
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import DeepseekV41DSpark
from tokenspeed.runtime.execution.drafter.verify_budget import VerifyBudgetPolicy
from tokenspeed.runtime.execution.drafter.verify_calibration import (
    VerifyCalibration,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
    TorchMemorySaverAdapter,
)


class DraftModel(nn.Module):
    def __init__(self, mapping):
        super().__init__()
        self.mapping = mapping


def _make_drafter(mapping):
    """Build a minimal DeepseekV41DSpark for distributed budget tests."""
    drafter = object.__new__(DeepseekV41DSpark)
    drafter.dp_local_graph = False
    drafter.memory_saver_adapter = TorchMemorySaverAdapter.create(
        enable=False, device="cpu"
    )
    drafter.draft_model = DraftModel(mapping)
    drafter.tp_group = mapping.attn.tp_group
    drafter._verify_cache_initialized = True
    drafter._verify_cache = None
    drafter._cached_verify_profiles = ()
    drafter.device = "cuda"
    drafter.spec_num_tokens = 6
    drafter.block_size = 5
    drafter.adaptive_min_batch_size = 4
    drafter.adaptive_verify = drafter._new_adaptive_verify(
        VerifyBudgetPolicy(True, 4, 6, 0.02)
    )
    drafter.confidence_scores = torch.full((4, 5), float("inf"), device="cuda")
    drafter.input_buffers = InputBuffers(4, 24, 0, device="cuda")
    drafter.input_buffers.req_pool_indices_buf[:4].copy_(
        torch.arange(4, dtype=torch.int64, device="cuda")
    )
    drafter.verify_graph_token_step = 4
    drafter._verify_rows = torch.empty(24, dtype=torch.int64, device="cuda")
    drafter._verify_indptr = torch.empty(5, dtype=torch.int64, device="cuda")
    drafter._verify_layout_counts = None
    drafter._verify_layouts = {}
    drafter._verify_live_rows = None
    drafter._verify_budget_graphs = {}
    drafter._verify_budget_buffers = {}
    drafter._verify_budget_counts = {}
    drafter._verify_budget_context_bounds = None
    return drafter


def _serving_budget(drafter, world):
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=4,
        num_extends=0,
        input_num_tokens=24,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 4, 6),
        global_bs=[4] * world,
        global_num_decodes=[4] * world,
    )
    return drafter.prepare_decode_graph_token_layout(ctx, actual_bs=4, padded_bs=4)


def _publish_context_feedback(drafter, ids, slots, context_lengths):
    drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)
    snapshot = drafter.adaptive_verify.feedback.snapshot()
    drafter.adaptive_verify.feedback.publish(
        snapshot,
        [[0.0] * drafter.block_size for _ in slots],
        context_lengths=context_lengths,
    )
    for _ in range(2):
        drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2,
    reason="requires torchrun with multiple GPUs",
)
@torch.inference_mode()
def test_dp_budget_agreement_and_native_fallback():
    world = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    mapping = Mapping(
        rank=rank,
        world_size=world,
        attn_tp_size=1,
        attn_dp_size=world,
        moe_ep_size=world,
    )
    process_group_manager.init_distributed(
        mapping,
        distributed_init_method="env://",
        backend="nccl",
        timeout=120,
        device_id=torch.device("cuda", local_rank),
    )
    process_group_manager.init_process_group(tuple(range(world)), backend="nccl")
    drafter = _make_drafter(mapping)
    stream = torch.cuda.Stream()
    pool = torch.cuda.graph_pool_handle()
    drafter.capture_round_graphs(2, stream=stream, pool=pool)
    assert not drafter._verify_budget_graphs
    drafter.capture_round_graphs(4, stream=stream, pool=pool)
    graphs = dict(drafter._verify_budget_graphs)
    drafter.capture_round_graphs(4, stream=stream, pool=pool)
    assert drafter._verify_budget_graphs == graphs

    profile = VerifyCalibration(4, 1, 16384, 6, 100.0, ((12, 1.0),), 8)
    drafter.install_verify_calibration((profile,), policy_ms=0.0)
    ids, slots = [f"{rank}-{i}" for i in range(4)], list(range(4))
    drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)
    local_scores = [[float((i + rank) % 4 - 2)] * 5 for i in range(4)]
    # One rank's missing feedback forces all ranks to retain native execution.
    if rank != world - 1:
        drafter.adaptive_verify.feedback.publish(
            drafter.adaptive_verify.feedback.snapshot(),
            local_scores,
            context_lengths=[120 + rank] * 4,
        )
    for _ in range(2):
        drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)
    assert _serving_budget(drafter, world) == 24
    drafter.adaptive_verify.feedback.publish(
        drafter.adaptive_verify.feedback.snapshot(),
        local_scores,
        context_lengths=[120 + rank] * 4,
    )
    for _ in range(2):
        drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)
    assert _serving_budget(drafter, world) == 12
    assert drafter._verify_indptr[-1].item() == 12
    assert drafter._verify_budget_buffers[4].valid.item()
    # Repeated allocations must retain fresh per-rank scores and layouts.
    # Snapshot results on the same stream without synchronizing each iteration.
    pending_layouts = []
    for iteration in range(24):
        favored = (rank + iteration) % 4
        changing_scores = [[20.0 if i == favored else -20.0] * 5 for i in range(4)]
        drafter.adaptive_verify.feedback.publish(
            drafter.adaptive_verify.feedback.snapshot(),
            changing_scores,
            context_lengths=[120 + rank] * 4,
        )
        for _ in range(2):
            drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)
        assert _serving_budget(drafter, world) == 12
        pending_layouts.append(
            (
                favored,
                drafter._verify_indptr.clone(),
                drafter._verify_budget_buffers[4].scores.clone(),
                changing_scores,
            )
        )
    for favored, indptr, scores, expected in pending_layouts:
        counts = indptr.diff().cpu().tolist()
        assert counts[favored] == 6 and sum(counts) == 12
        torch.testing.assert_close(scores.cpu(), torch.tensor(expected), rtol=0, atol=0)
    # The allocation graph reads current GPU confidence without recapture;
    # its budget still comes from the completed host feedback.
    for offset in range(3):
        favored = (rank + offset) % 4
        drafter.confidence_scores.fill_(-20)
        drafter.confidence_scores[favored].fill_(20)
        assert _serving_budget(drafter, world) == 12
        counts = drafter._verify_indptr.diff().tolist()
        assert counts[favored] == 6 and sum(counts) == 12
    drafter.confidence_scores.fill_(float("inf"))
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=4,
        num_extends=0,
        input_num_tokens=24,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 4, 6),
        global_bs=[4] * world,
        global_num_decodes=[4] * world,
    )
    for peer_bs in (0, 3):
        ctx.global_bs[-1] = peer_bs
        ctx.global_num_decodes[-1] = peer_bs
        assert (
            drafter.prepare_decode_graph_token_layout(ctx, actual_bs=4, padded_bs=4)
            == 24
        )
    # Idle peers need no feedback. A shortened active batch still has stale
    # four-request feedback here and must fall back.
    for peer_bs in (0, 3):
        ctx.global_bs[-1] = ctx.global_num_decodes[-1] = peer_bs
        actual_bs = peer_bs if rank == world - 1 else 4
        assert drafter.prepare_decode_graph_token_layout(
            ctx, actual_bs=actual_bs, padded_bs=4
        ) == (12 if peer_bs == 0 else 24)
    # Equal graph padding and batches below the local threshold stay native.
    for actual_bs, padded_bs in ((3, 4), (2, 2)):
        ctx.global_bs = [actual_bs] * world
        ctx.global_num_decodes = [actual_bs] * world
        assert (
            drafter.prepare_decode_graph_token_layout(
                ctx, actual_bs=actual_bs, padded_bs=padded_bs
            )
            == padded_bs * 6
        )
    ctx.global_bs = ctx.global_num_decodes = [4] * world
    assert (
        drafter.prepare_decode_graph_token_layout(ctx, actual_bs=4, padded_bs=4) == 12
    )
    # Startup owns profiling: an uncovered serving shape must remain native,
    # without starting online collection or allocating step timing events.
    profiles = drafter.adaptive_verify.costs.profiles("default")
    policy_ms = drafter.adaptive_verify.costs.policy_ms("default")
    drafter.adaptive_verify.costs.clear()
    for _ in range(3):
        assert (
            drafter.prepare_decode_graph_token_layout(ctx, actual_bs=4, padded_bs=4)
            == 24
        )
    drafter.adaptive_verify.costs.install("default", profiles, policy_ms=policy_ms)
    # CED prefill may narrow each rank to a different count, including zero.
    from tokenspeed.runtime.models.deepseek_v41 import _exchange_decoder_counts

    process_group_manager.init_process_group(
        tuple(range(world)), backend="gloo", name="v41_decoder_counts"
    )
    assert _exchange_decoder_counts(rank * 3, world) == [i * 3 for i in range(world)]
    assert _exchange_decoder_counts(0, world) == [0] * world
    torch.distributed.barrier()


@contextmanager
def _strict_serving_sync():
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        # Test-side tensor inspection may synchronize; serving calls may not.
        torch.cuda.set_sync_debug_mode(previous)


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2,
    reason="requires torchrun with multiple GPUs",
)
@pytest.mark.parametrize("topology", ["dp", "tp", "mixed"])
@torch.inference_mode()
def test_budget_without_forward_thread_sync(topology):
    world = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if topology == "mixed" and (world < 4 or world % 2):
        pytest.skip("mixed TP/DP requires an even world of at least four ranks")
    tp = world if topology == "tp" else (2 if topology == "mixed" else 1)
    torch.cuda.set_device(local_rank)
    mapping = Mapping(
        rank=rank,
        world_size=world,
        attn_tp_size=tp,
        attn_dp_size=world // tp,
        moe_ep_size=world,
    )
    process_group_manager.init_distributed(
        mapping,
        distributed_init_method="env://",
        backend="nccl",
        timeout=120,
        device_id=torch.device("cuda", local_rank),
    )
    process_group_manager.init_process_group(tuple(range(world)), backend="nccl")
    drafter = _make_drafter(mapping)
    drafter.capture_round_graphs(
        4, stream=torch.cuda.Stream(), pool=torch.cuda.graph_pool_handle()
    )
    drafter.install_verify_calibration(
        (VerifyCalibration(4, 1, 16384, 6, 100.0, ((12, 1.0),), 8),),
        policy_ms=0.0,
    )
    ids = [f"{mapping.attn.dp_rank}-{i}" for i in range(4)]
    slots = list(range(4))
    drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)
    favored = mapping.attn.dp_rank % 4
    scores = [[20.0 if i == favored else -20.0] * 5 for i in range(4)]
    # Missing non-root feedback is allowed only for authoritative TP broadcast.
    if rank != world - 1:
        drafter.adaptive_verify.feedback.publish(
            drafter.adaptive_verify.feedback.snapshot(),
            scores,
            context_lengths=[120] * 4,
        )
    for _ in range(2):
        drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)
    missing_feedback_counts = dict(drafter._verify_budget_counts)
    with _strict_serving_sync():
        selected = _serving_budget(drafter, world)
    assert selected == (12 if topology == "tp" else 24)
    if topology != "tp" and rank == 0:
        assert (
            drafter._verify_budget_counts.get((4, 24, "feedback_unavailable"), 0)
            == missing_feedback_counts.get((4, 24, "feedback_unavailable"), 0) + 1
        )
    # Startup must use the same DP feedback agreement, including native fallback
    # when any rank is not ready; TP-only selection would disagree at TP1/DP>1.
    with _strict_serving_sync():
        startup_selected = drafter._prepare_verify_budget(
            actual_bs=4, padded_bs=4, rank_sizes=[4] * world
        )
    assert startup_selected == selected

    drafter.adaptive_verify.feedback.publish(
        drafter.adaptive_verify.feedback.snapshot(), scores, context_lengths=[120] * 4
    )
    for _ in range(2):
        drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)
    with _strict_serving_sync():
        selected = _serving_budget(drafter, world)
    assert selected == 12
    counts = drafter._verify_indptr.diff().cpu().tolist()
    assert counts[favored] == 6 and sum(counts) == 12
    mask = torch.empty(selected, device="cuda", dtype=torch.bool)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        counted = mask.sum()
    for bs in (0, 2, 4):
        with _strict_serving_sync():
            drafter.mark_packed_verify_rows(mask, bs=bs)
        graph.replay()
        assert counted.item() == sum(counts[:bs])
    torch.testing.assert_close(
        drafter._verify_budget_buffers[4].scores.cpu(),
        torch.tensor(scores),
        rtol=0,
        atol=0,
    )
    # Startup forces each measured tier while retaining the complete cost
    # ladder, so host selection does the same work as the installed policy.
    capacities = drafter.decode_graph_query_capacities(4)
    for measured_capacity in capacities[:-1]:
        drafter.install_verify_calibration(
            (
                VerifyCalibration(
                    4,
                    1,
                    16384,
                    6,
                    1e9,
                    tuple(
                        (capacity, 1.0 if capacity == measured_capacity else 1e9)
                        for capacity in capacities[:-1]
                    ),
                    8,
                ),
            ),
            policy_ms=0.0,
        )
        with _strict_serving_sync():
            selected = drafter._prepare_verify_budget(
                actual_bs=4, padded_bs=4, rank_sizes=[4] * world
            )
        assert selected == measured_capacity
        assert drafter._verify_indptr[-1].item() == measured_capacity
    torch.testing.assert_close(
        drafter._verify_budget_buffers[4].scores.cpu(),
        torch.tensor(scores),
        rtol=0,
        atol=0,
    )

    capacities = drafter.decode_graph_query_capacities(4)

    def profile(min_context, max_context, preferred_capacity):
        return VerifyCalibration(
            4,
            min_context,
            max_context,
            6,
            1e9,
            tuple(
                (capacity, 0.01 if capacity == preferred_capacity else 1e9)
                for capacity in capacities[:-1]
            ),
            8,
        )

    profiles = (
        profile(1, 8192, capacities[1]),
        profile(8193, 32768, capacities[2]),
        profile(32769, 65536, capacities[4]),
    )
    drafter.install_verify_calibration(profiles, policy_ms=0.0)

    def assert_context_bucket(context_lengths, expected_capacity):
        counts_before = dict(drafter._verify_budget_counts)
        _publish_context_feedback(drafter, ids, slots, context_lengths)
        with _strict_serving_sync():
            selected = _serving_budget(drafter, world)
        assert selected == expected_capacity
        if expected_capacity != 24:
            assert drafter._verify_indptr[-1].item() == expected_capacity
        if rank == 0:
            reason = "packed" if expected_capacity != 24 else "uncalibrated"
            key = (4, expected_capacity, reason)
            assert drafter._verify_budget_counts.get(key, 0) == (
                counts_before.get(key, 0) + 1
            )

    # The largest active request determines a uniform calibrated cost bucket,
    # even when one rank or several DP ranks span multiple regions.
    assert_context_bucket([4096, 16384, 4096, 16384], capacities[2])
    if topology != "tp":
        contexts = [20000 if mapping.attn.dp_rank % 2 == 0 else 40000] * 4
        assert_context_bucket(contexts, capacities[4])

    # The feedback bound includes the 12-token N-2 allowance at both edges.
    for context_length, expected in (
        (8180, capacities[1]),
        (8181, capacities[2]),
        (32756, capacities[2]),
        (32757, capacities[4]),
    ):
        assert_context_bucket([context_length] * 4, expected)
    assert_context_bucket([65525] * 4, 24)

    # A profile gap remains a native full-width fallback.
    drafter.install_verify_calibration((profiles[0],), policy_ms=0.0)
    assert_context_bucket([16384] * 4, 24)

    # A covered context can still choose the native path when packed costs lose.
    full_profile = VerifyCalibration(
        4,
        1,
        8192,
        6,
        1.0,
        tuple((capacity, 1e9) for capacity in capacities[:-1]),
        8,
    )
    drafter.install_verify_calibration((full_profile,), policy_ms=0.0)
    _publish_context_feedback(drafter, ids, slots, [4096] * 4)
    full_counts_before = dict(drafter._verify_budget_counts)
    with _strict_serving_sync():
        assert _serving_budget(drafter, world) == 24
    if rank == 0:
        assert drafter._verify_budget_counts.get((4, 24, "full"), 0) == (
            full_counts_before.get((4, 24, "full"), 0) + 1
        )
    torch.distributed.barrier()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2,
    reason="requires torchrun with multiple GPUs",
)
@torch.inference_mode()
def test_local_graph_budgets_allow_independent_fallback_and_padding():
    world = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    mapping = Mapping(
        rank=rank,
        world_size=world,
        attn_tp_size=1,
        attn_dp_size=world,
        moe_ep_size=world,
    )
    process_group_manager.init_distributed(
        mapping,
        distributed_init_method="env://",
        backend="nccl",
        timeout=120,
        device_id=torch.device("cuda", int(os.environ["LOCAL_RANK"])),
    )
    process_group_manager.init_process_group(tuple(range(world)), backend="nccl")
    drafter = _make_drafter(mapping)
    # This fixture supplies the real budget/layout owner without model weights.
    # Loaded-model admission is exercised by the model and service tests.
    drafter.dp_local_graph = True
    drafter.adaptive_min_batch_size = 1
    drafter.adaptive_verify.policy = VerifyBudgetPolicy(True, 1, 6, 0.02)
    stream = torch.cuda.Stream()
    pool = torch.cuda.graph_pool_handle()
    for size in (1, 2, 4):
        drafter.capture_round_graphs(size, stream=stream, pool=pool)
    drafter.install_verify_calibration(
        (
            VerifyCalibration(4, 1, 16384, 6, 100.0, ((12, 1.0),), 8),
            VerifyCalibration(2, 1, 16384, 6, 100.0, ((6, 1.0),), 8),
        ),
        policy_ms=0.0,
    )
    sizes = [((4, 3, 2, 0)[peer % 4]) for peer in range(world)]
    actual = sizes[rank]
    padded = (4, 4, 2, 1)[rank % 4]
    ids, slots = [f"local-{rank}-{i}" for i in range(actual)], list(range(actual))
    drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)
    if rank % 4 != 1:
        drafter.adaptive_verify.feedback.publish(
            drafter.adaptive_verify.feedback.snapshot(),
            [[0.0] * 5 for _ in slots],
            context_lengths=[120] * actual,
        )
    for _ in range(2):
        drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=actual,
        num_extends=0,
        input_num_tokens=actual * 6,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, actual, 6),
        global_bs=sizes,
        global_num_decodes=sizes,
        global_num_tokens=[size * 6 for size in sizes],
        all_decode_or_idle=True,
    )
    selected = drafter.prepare_decode_graph_token_layout(
        ctx, actual_bs=actual, padded_bs=padded
    )
    expected = (12, 24, 6, 6)[rank % 4]
    assert selected == expected
    gathered = [None] * world
    torch.distributed.all_gather_object(gathered, selected)
    assert gathered == [(12, 24, 6, 6)[peer % 4] for peer in range(world)]
    if selected != padded * 6:
        counts = drafter._verify_indptr[: padded + 1].diff().cpu().tolist()
        assert sum(counts) <= selected
        assert all(1 <= count <= 6 for count in counts[:actual])
        assert counts[actual:] == [1] * (padded - actual)
        assert drafter._verify_budget_buffers[padded].valid.item()

    # A padded rank acquiring feedback can shorten independently on its next
    # round; no other rank needs to enter a budget collective for this call.
    if rank % 4 == 1:
        drafter.adaptive_verify.feedback.publish(
            drafter.adaptive_verify.feedback.snapshot(),
            [[0.0] * 5 for _ in slots],
            context_lengths=[120] * actual,
        )
        for _ in range(2):
            drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)
        assert (
            drafter.prepare_decode_graph_token_layout(
                ctx, actual_bs=actual, padded_bs=padded
            )
            == 12
        )
        counts = drafter._verify_indptr[: padded + 1].diff().cpu().tolist()
        assert counts[-1] == 1
        assert sum(counts) == 12
    torch.distributed.barrier()
    gc_was_enabled = gc.isenabled()
    try:
        gc.disable()
        layout_graph = weakref.ref(drafter._verify_budget_graphs[(2, 8)])
        del drafter
        assert layout_graph() is None
    finally:
        if gc_was_enabled:
            gc.enable()


def _full_replica_dp_mapping(rank):
    """Two attention-DP ranks that each hold every layer whole."""
    return Mapping(
        rank=rank,
        world_size=2,
        attn_tp_size=1,
        attn_dp_size=2,
        dense_tp_size=1,
        moe_tp_size=1,
        moe_ep_size=1,
    )


@pytest.mark.parametrize("rank", [0, 1])
def test_only_dp_ranks_kept_in_step_agree_one_verify_budget(rank):
    """Attention-DP ranks sharing the MoE agree one budget across the world;
    ranks that each hold a full replica budget alone, like a lone replica."""
    drafter = object.__new__(DeepseekV41DSpark)
    drafter.dp_local_graph = False

    shared = Mapping(rank=rank, world_size=2, attn_tp_size=1, attn_dp_size=2)
    drafter.draft_model = DraftModel(shared)
    drafter.tp_group = shared.attn.tp_group
    assert drafter._verification_group == (0, 1)
    assert drafter._verification_rank == rank

    independent = _full_replica_dp_mapping(rank)
    drafter.draft_model = DraftModel(independent)
    drafter.tp_group = independent.attn.tp_group
    assert drafter._verification_group == (rank,)
    assert drafter._verification_rank == 0

    lone = Mapping(rank=0, world_size=1)
    drafter.draft_model = DraftModel(lone)
    drafter.tp_group = lone.attn.tp_group
    assert drafter._verification_group == (0,)
    assert drafter._verification_rank == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_full_replica_dp_rank_budgets_like_a_lone_replica():
    """A full-replica attention-DP rank captures, selects and lays out its
    packed verification with no peer: this process has no process group, so a
    collective with the other rank would fail."""
    drafter = _make_drafter(_full_replica_dp_mapping(1))
    stream = torch.cuda.Stream()
    pool = torch.cuda.graph_pool_handle()
    drafter.capture_round_graphs(4, stream=stream, pool=pool)
    assert drafter._verify_budget_graphs
    drafter.install_verify_calibration(
        (VerifyCalibration(4, 1, 16384, 6, 100.0, ((12, 1.0),), 8),), policy_ms=0.0
    )
    ids, slots = [f"full-replica-{i}" for i in range(4)], list(range(4))

    def serving_budget():
        # The rank gathers no peer counts: its context names its own batch.
        ctx = ForwardContext(
            attn_backend=None,
            token_to_kv_pool=None,
            bs=4,
            num_extends=0,
            input_num_tokens=24,
            forward_mode=ForwardMode.DECODE,
            output_layout=ForwardOutputLayout(0, 0, 4, 6),
        )
        return drafter.prepare_decode_graph_token_layout(ctx, actual_bs=4, padded_bs=4)

    # Without feedback the rank keeps native verification.
    drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)
    assert serving_budget() == 24
    _publish_context_feedback(drafter, ids, slots, [120] * 4)
    assert serving_budget() == 12
    assert drafter._verify_indptr[4].item() == 12
    assert drafter._verify_budget_buffers[4].valid.item()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2,
    reason="requires torchrun with multiple GPUs",
)
@torch.inference_mode()
def test_local_graph_device_budget_runs_independently_per_rank():
    """Verify DP-local ranks select independent GPU budgets without Gloo."""
    world = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    mapping = Mapping(
        rank=rank,
        world_size=world,
        attn_tp_size=1,
        attn_dp_size=world,
        moe_ep_size=world,
    )
    process_group_manager.init_distributed(
        mapping,
        distributed_init_method="env://",
        backend="nccl",
        timeout=120,
        device_id=torch.device("cuda", local_rank),
    )
    process_group_manager.init_process_group(tuple(range(world)), backend="nccl")
    drafter = _make_drafter(mapping)
    drafter.dp_local_graph = True
    drafter.adaptive_min_batch_size = 1
    drafter.adaptive_verify = drafter._new_adaptive_verify(
        VerifyBudgetPolicy(True, 1, 6, 0.02)
    )
    drafter.input_buffers = InputBuffers(4, 24, 0, device="cuda")
    drafter.input_buffers.req_pool_indices_buf[:4].copy_(
        torch.arange(4, dtype=torch.int32, device="cuda")
    )
    drafter._confidence_admission_ids = [None] * 4
    stream = torch.cuda.Stream()
    pool = torch.cuda.graph_pool_handle()
    drafter.capture_round_graphs(4, stream=stream, pool=pool)
    preferred = 12 if rank % 2 == 0 else 8
    drafter.install_verify_calibration(
        (VerifyCalibration(4, 1, 16384, 6, 100.0, ((preferred, 1.0),), 8),),
        policy_ms=0.0,
    )
    ids, slots = [f"dev-{rank}-{i}" for i in range(4)], list(range(4))
    drafter.prepare_request_state(ids, slots, num_extends=4)
    drafter.confidence_scores.fill_(0.0)
    drafter.input_buffers.seq_lens_buf[:4].fill_(120)
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=4,
        num_extends=0,
        input_num_tokens=24,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 4, 6),
        global_bs=[4] * world,
        global_num_decodes=[4] * world,
        global_num_tokens=[24] * world,
        all_decode_or_idle=True,
    )
    drafter.finish_round(ctx, graph_bs=4)
    assert not drafter.adaptive_verify.pending
    torch.cuda.synchronize()
    drafter.prepare_request_state(ids, slots, num_extends=0)
    with _strict_serving_sync():
        selected = drafter.prepare_decode_graph_token_layout(
            ctx, actual_bs=4, padded_bs=4
        )
    assert selected == preferred
    gathered = [None] * world
    torch.distributed.all_gather_object(gathered, selected)
    assert gathered == [12 if peer % 2 == 0 else 8 for peer in range(world)]
    torch.distributed.barrier()
