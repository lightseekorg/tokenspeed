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

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from test.ci_system.ci_register import register_cuda_ci
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tokenspeed.runtime.execution.adaptive_verify_layout import (
    AdaptiveVerifyLayout,
    accepted_verify_rows,
)
from tokenspeed.runtime.execution.drafter.adaptive_verify import (
    AdaptiveVerifyController,
)
from tokenspeed.runtime.execution.drafter.ascend_dflash_verify import (
    DefaultDFlashVerifyProvider,
    ascend_prefix_lengths,
)
from tokenspeed.runtime.execution.drafter.dflash_verify import DFlashAdaptiveVerify
from tokenspeed.runtime.execution.drafter.verify_budget import VerifyBudgetPolicy
from tokenspeed.runtime.execution.drafter.verify_calibration import VerifyCostTable
from tokenspeed.runtime.execution.drafter.verify_feedback import VerifyFeedback
from tokenspeed.runtime.execution.drafter.verify_online import (
    prefix_lengths,
    write_prefix_layout,
)
from tokenspeed.runtime.execution.drafter.verify_sync import global_graph_batch
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.forward_step import ForwardStepRunner
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.sampling.ascend_packed_verify import packed_acceptance
from tokenspeed.runtime.sampling.backends.base import SpeculativeSamplingPools

register_cuda_ci(est_time=20, suite="runtime-1gpu", exclusive_group="process-groups")

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()


@pytest.fixture
def provider(monkeypatch):
    for key in ("PARTIAL_FEEDBACK", "DIAG_T4", "DIAG_T12_T20", "DENSE_BUCKETS"):
        monkeypatch.delenv("TOKENSPEED_VERIFY_" + key, raising=False)
    return DefaultDFlashVerifyProvider(
        width=8, max_bs=8, device="cpu", single_rank=True
    )


def test_ladder(provider, monkeypatch):
    assert provider.query_capacities(1) == (8,)
    assert provider.query_capacities(2) == (8, 16)
    assert provider.query_capacities(4) == (16, 24, 32)
    assert provider.query_capacities(8) == (24, 32, 64)
    monkeypatch.setenv("TOKENSPEED_VERIFY_DIAG_T4", "1")
    monkeypatch.setenv("TOKENSPEED_VERIFY_DIAG_T12_T20", "1")
    assert provider.query_capacities(1) == (4, 8)
    assert provider.query_capacities(4) == (12, 16, 20, 24, 32)
    assert provider.query_capacities(8) == (12, 20, 24, 32, 64)
    monkeypatch.setenv("TOKENSPEED_VERIFY_DENSE_BUCKETS", "1")
    assert provider.query_capacities(4) == (8, 12, 16, 20, 24, 28, 32)
    assert provider.query_capacities(8) == (8, 16, 24, 32, 40, 48, 56, 64)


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


@pytest.mark.parametrize("protect_first_draft", [False, True])
def test_tp1_budget_charges_only_live_anchors(protect_first_draft):
    policy = VerifyBudgetPolicy(
        True,
        1,
        8,
        0.02,
        reserve_padding_anchors=False,
        protect_first_draft=protect_first_draft,
    )
    padded_policy = VerifyBudgetPolicy(
        True,
        1,
        8,
        0.02,
        reserve_padding_anchors=True,
        protect_first_draft=protect_first_draft,
    )
    sizes = np.array([4, 2, 0])
    scores = np.full((3, 4, 7), 10.0, dtype=np.float32)
    rank_scores = [scores[r, : int(n)].tolist() for r, n in enumerate(sizes)]
    # Near-certain acceptance gives 16 + 16 + 0 rows at capacity 16,
    # versus 32 + 16 + 0 at full width. Charging padding loses two rows.
    for step_ms, expected in ((6.3, 16), (6.7, 32)):
        costs = dict(
            graph_batch_size=4,
            native_step_ms=10.0,
            adaptive_step_ms={16: step_ms},
            policy_ms=0.0,
        )
        assert policy.select_array(scores, sizes, **costs) == expected
        assert policy.select_distributed(rank_scores, **costs) == expected
        assert (
            policy.select_partial(
                scores, sizes, force_full_width=np.zeros((3, 4), dtype=bool), **costs
            )
            == expected
        )
    fast_costs = dict(
        graph_batch_size=4,
        native_step_ms=10.0,
        adaptive_step_ms={16: 6.3},
        policy_ms=0.0,
    )
    assert padded_policy.select_array(scores, sizes, **fast_costs) == 32
    assert padded_policy.select_distributed(rank_scores, **fast_costs) == 32
    assert (
        padded_policy.select_partial(
            scores,
            sizes,
            force_full_width=np.zeros((3, 4), dtype=bool),
            **fast_costs,
        )
        == 32
    )

    # With a forced unknown row on a partially filled rank, reserve_padding_anchors=False
    # reserves 2 + 7 = 9 rows (leaving 7 drafts for row 1, total reward ~9), while
    # reserve_padding_anchors=True reserves 4 + 7 = 11 rows (leaving 5 drafts, reward ~7).
    partial_sizes = np.array([2, 0])
    partial_scores = np.full((2, 4, 7), 10.0, dtype=np.float32)
    partial_force = np.zeros((2, 4), dtype=bool)
    partial_force[0, 0] = True
    partial_scores[partial_force] = 0.0
    partial_costs = dict(
        graph_batch_size=4,
        native_step_ms=10.0,
        adaptive_step_ms={16: 8.5},
        policy_ms=0.0,
    )
    assert (
        policy.select_partial(
            partial_scores,
            partial_sizes,
            force_full_width=partial_force,
            **partial_costs,
        )
        == 16
    )
    assert (
        padded_policy.select_partial(
            partial_scores,
            partial_sizes,
            force_full_width=partial_force,
            **partial_costs,
        )
        == 32
    )


def test_default_provider_create_disables_padding_anchor_reservation():
    from tokenspeed.runtime.distributed.mapping import Mapping

    drafter = SimpleNamespace(
        spec_num_tokens=8,
        device=torch.device("cpu"),
        input_buffers=SimpleNamespace(max_bs=8),
        target_model=SimpleNamespace(mapping=Mapping(rank=0, world_size=1)),
        _adaptive_sampler=SimpleNamespace(
            packed_profile_variants=lambda w: ("default",)
        ),
    )
    bundle = DefaultDFlashVerifyProvider.create(drafter, protect_first_draft=False)
    assert bundle.controller.policy.reserve_padding_anchors is False
    assert bundle.controller.policy.protect_first_draft is False
    with pytest.raises(TypeError):
        VerifyBudgetPolicy(True, 1, 8, 0.02, True, reserve_padding_anchors=False)


@pytest.mark.parametrize("nodes, tp", [(3, 1), (2, 2)])
def test_hierarchical_transport_rejects_unsupported_topology(monkeypatch, nodes, tp):
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.drafter.verify_sync import select_verify_transport

    mapping = Mapping(rank=0, world_size=2 * nodes, nnodes=nodes, attn_tp_size=tp)
    monkeypatch.setenv("TOKENSPEED_VERIFY_TRANSPORT", "hierarchical")
    with pytest.raises(ValueError, match="two equal nodes with TP1"):
        select_verify_transport(mapping)


def test_choose_24_and_reserve_unknown():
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
        draft_probs=torch.full((4, 8, 2), 0.5),
        draft_pool_indices=torch.tensor([3, 1, 2]),
    )
    assert count.tolist() == [1, 0, 0]
    assert torch.equal(residual[:2], probs[[1, 2]])


def test_prefix_lengths_match_ascend_without_forced_rows():
    # Equal survival scores prefer earlier columns, then lower request indices.
    pred = torch.full((4, 7), 0.5)
    active = torch.tensor([True, False, True, True])
    assert prefix_lengths(pred, active, 8).tolist() == [3, 0, 3, 2]
    assert ascend_prefix_lengths(
        pred, active, 8, protect_first_draft=False
    ).tolist() == [3, 0, 3, 2]

    gen = torch.Generator().manual_seed(7)
    for bs, width, cap in ((4, 7, 16), (8, 7, 24), (8, 7, 32)):
        pred = torch.rand((bs, width), generator=gen)
        active = torch.tensor([True] * (bs - 1) + [False])
        gpu_q = prefix_lengths(pred, active, cap)
        npu_q = ascend_prefix_lengths(pred, active, cap, protect_first_draft=False)
        assert torch.equal(gpu_q, npu_q)


def test_ascend_reserves_forced_rows_within_budget():
    force = torch.tensor([True, False, False, False])
    active = torch.ones(4, dtype=torch.bool)
    pred = torch.full((4, 7), 0.5)
    forced_q = ascend_prefix_lengths(
        pred, active, 16, force_full_width=force, protect_first_draft=False
    )
    assert int(forced_q[0]) == 8
    assert int(forced_q.sum()) == 16


def test_packed_rejection_reads_original_slot_and_skips_unavailable_proposals():
    probs = torch.tensor([[0.6, 0.4], [0.0, 1.0], [0.6, 0.4], [0.0, 1.0]])
    q = torch.full((4, 2, 2), 3.0)
    q[3, 0] = torch.tensor([0.1, 0.9])
    count, residual = packed_acceptance(
        probs,
        torch.tensor([[0, 1], [0, 1]]),
        torch.tensor([0, 2, 4]),
        torch.full((2, 2), 0.5),
        draft_probs=q,
        draft_pool_indices=torch.tensor([3, 1]),
    )
    assert count.tolist() == [0, 0]
    torch.testing.assert_close(residual, torch.tensor([[1.0, 0.0], [0.6, 0.4]]))


@pytest.mark.parametrize("token", [-1, 2, 0])
def test_packed_rejection_stops_at_invalid_or_zero_probability_token(token):
    probs = torch.tensor([[0.75, 0.25], [0.0, 1.0]])
    q = torch.tensor([[[0.0, 1.0], [0.0, 0.0]]])
    count, residual = packed_acceptance(
        probs,
        torch.tensor([[1, token]]),
        torch.tensor([0, 2]),
        torch.full((1, 2), 0.5),
        draft_probs=q,
        draft_pool_indices=torch.tensor([0]),
    )
    assert count.tolist() == [0]
    expected = probs[0] if token != 0 else torch.tensor([1.0, 0.0])
    torch.testing.assert_close(residual[0], expected)


def test_bind_target_verify_backend_rejects_unpacked_target_attention():
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )

    drafter = DFlash.__new__(DFlash)
    drafter._adaptive_enabled = True
    backend = AttentionBackend.__new__(AttentionBackend)
    assert backend.supports_packed_verify is False

    sampler = AscendFullSamplingBackend.__new__(AscendFullSamplingBackend)
    sampler.config = SimpleNamespace(enable_output_logprobs=False)
    assert sampler.supports_packed_verify is True
    with pytest.raises(
        ValueError, match="target attention does not support packed verification"
    ):
        drafter.bind_target_verify_backend(backend, sampler)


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
@pytest.mark.parametrize("role", [None, "decode"])
def test_ascend_full_verify_packed_broadcasts_output_pack_and_accumulates_prefix(
    monkeypatch,
    role,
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
        assert self._counts.sum().item() == (batch if role == "decode" else 0)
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
            disaggregation_mode=role,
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

    candidates = torch.tensor(
        [[0, 5, 6, 7], [0, 12, 13, 14]], dtype=torch.int32, device="npu"
    )
    slots = torch.tensor([1, 2], dtype=torch.int64, device="npu")
    q = torch.zeros((batch + 1, width, vocab), device="npu")
    q[slots, :-1] = torch.nn.functional.one_hot(candidates[:, 1:].long(), vocab).float()
    sampling_info = SamplingBatchInfo(req_pool_indices=slots, draft_probs=q)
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
    if role == "decode":
        expected_counts[1:, 0] = 1
    expected_counts[1, [20, 21]] = 1
    expected_counts[2, [30, 31, 32]] = 1
    assert torch.equal(backend._counts.cpu(), expected_counts)


def test_paged_attention_backend_capture_forwards_packed_kwargs():
    from tokenspeed.runtime.layers.attention.backends.paged.base import (
        PagedAttentionBackend,
    )

    class DummyPagedLeaf(PagedAttentionBackend):
        def __init__(self):
            self.calls = []

        def init_forward_metadata(self, *args, **kwargs):
            pass

        def forward_extend(self, *args, **kwargs):
            pass

        def forward_decode(self, *args, **kwargs):
            pass

        def refresh_decode_metadata(
            self,
            bs,
            actual_bs,
            seq_lens,
            page_table,
            *,
            for_graph_replay,
            verify_layout=None,
            decode_query_indptr=None,
        ):
            self.calls.append(
                (
                    bs,
                    actual_bs,
                    for_graph_replay,
                    verify_layout,
                    decode_query_indptr,
                )
            )

    leaf = DummyPagedLeaf()
    seq_lens = torch.tensor([16, 20], dtype=torch.int32)
    page_table = torch.zeros((2, 4), dtype=torch.int32)
    layout = object()
    indptr = torch.tensor([0, 3, 5], dtype=torch.int32)

    leaf.init_forward_metadata_capture_cuda_graph(
        2,
        seq_lens,
        page_table,
        verify_layout=layout,
        decode_query_indptr=indptr,
    )
    assert leaf.calls == [(2, 0, True, layout, indptr)]


def test_packed_sink_survives_context_exit_until_graph_release():
    """DFlash.prepare_target_forward must bind _sink_positions to cloned adaptive_verify_positions.

    target_forward_context restores input_buffers.positions_buf in its finally block
    before deferred target verification runs; binding a view of positions_buf would
    silently compute RoPE with restored unpacked positions.
    """
    import weakref
    from test.runtime.test_dflash2 import cpu_dflash

    class DraftBackend:
        def draft_write_locations_uniform(self, out, starts, width):
            out.copy_((starts[:, None] + torch.arange(width)).flatten())

    bs, width, extent = 4, 8, 16
    orig_positions = torch.arange(100, 100 + bs * width, dtype=torch.long)
    orig_ids = torch.arange(10, 10 + bs * width, dtype=torch.long)
    source_rows = torch.tensor(
        [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27], dtype=torch.long
    )
    query_start_loc = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32)
    layout = AdaptiveVerifyLayout(
        query_capacity=extent,
        candidate_width=width,
        query_start_loc=query_start_loc,
        source_rows=source_rows,
    )

    ib = SimpleNamespace(
        input_ids_buf=orig_ids.clone(),
        positions_buf=orig_positions.clone(),
        mrope_positions_buf=torch.zeros((3, bs * width), dtype=torch.long),
        input_start_offsets_buf=torch.zeros(bs + 1, dtype=torch.int32),
        ngram_model_kwargs=lambda _n: {},
    )
    d = cpu_dflash()
    d.attn_backend = DraftBackend()
    d.context_starts_buf = torch.empty(bs, dtype=torch.long)
    d.context_locs_buf = torch.empty(bs * width, dtype=torch.long)
    d._adaptive_query_extent = extent
    d.spec_num_tokens = width
    d.input_buffers = ib
    d._tap_rows = torch.empty((bs * width, 16), dtype=torch.bfloat16)
    d.target_model = SimpleNamespace(stores_capture_taps=lambda _ctx: False)
    ctx = SimpleNamespace(
        bs=bs,
        num_extends=0,
        input_num_tokens=bs * width,
        global_num_tokens=[bs * width] * 8,
        dspark_context_producer=None,
        adaptive_verify_layout=None,
        adaptive_verify_candidates=None,
        adaptive_verify_positions=None,
        decode_query_indptr=None,
        target_capture_sink=None,
        forward_mode=ForwardMode.DECODE,
    )

    expected_packed_pos = orig_positions.index_select(0, source_rows)
    for _ in range(2):
        d._adaptive_layout = layout
        with d.target_forward_context(ctx):
            d.prepare_target_forward(ctx)
            positions = weakref.ref(ctx.adaptive_verify_positions)
            locations = weakref.ref(d._sink_cache_locs)

        # Deferred taps still need the packed rows after the input is restored.
        assert torch.equal(ib.positions_buf, orig_positions)
        assert torch.equal(d._sink_positions, expected_packed_pos)
        assert torch.equal(d._sink_cache_locs, expected_packed_pos)
        assert d._sink_tokens == extent
        ctx.adaptive_verify_positions = None
        d.release_round_graphs()
        assert d._sink_positions is None and d._sink_cache_locs is None
        assert positions() is None
        assert locations() is None
        assert d._sink_tokens == 0


def test_ascend_admission_accepts_builtin_chain_verifier():
    from tokenspeed.runtime.utils.server_args import ServerArgs

    args = ServerArgs(
        model="x",
        speculative_algorithm="DFLASH",
        speculative_draft_model_path="draft",
        speculative_num_draft_tokens=8,
        sampling_backend="ascend_full",
        enable_adaptive_verify=True,
        disable_prefill_graph=True,
    )
    assert args.enable_adaptive_verify


def _feedback_inputs(slots):
    from tokenspeed.runtime.sampling.sampling_batch_info import DRAFT_REJECT_THRESHOLD

    bs, capacity = len(slots), max(slots)
    states = RuntimeStates(capacity, 2, 2, 8, "cpu")
    states.init_draft_probs(spec_num_tokens=8, reject_threshold=DRAFT_REJECT_THRESHOLD)
    states.draft_probs[1:, :-1] = torch.tensor([0.75, 0.25])
    buffers = InputBuffers(bs, bs * 8, capacity, "cpu")
    buffers.req_pool_indices_buf[:bs] = torch.tensor(slots)
    buffers.active_request_mask_buf.fill_(True)
    buffers.input_ids_buf.zero_()
    pools = SpeculativeSamplingPools(
        torch.ones(capacity + 1),
        torch.full((capacity + 1,), 2, dtype=torch.int32),
        torch.ones(capacity + 1),
        torch.zeros(capacity + 1, dtype=torch.int64),
    )
    return states, buffers, pools


def test_ascend_feedback_uses_only_valid_proposal_prefixes(provider):
    states, buffers, pools = _feedback_inputs([3, 1])
    provider.prepare_step(states, buffers, pools, bs=2, layout=None)
    initial = provider.online.pred_a[:2].clone()
    assert (initial < 1).all()
    states.draft_probs[3, 2] = torch.tensor([1.0, 0.0])
    buffers.isolate_invalid_drafts(torch.tensor([False, True]), 0)
    provider.prepare_step(states, buffers, pools, bs=2, layout=None)
    torch.testing.assert_close(provider.online.pred_a[0, :2], initial[0, :2])
    assert (provider.online.pred_a[0, 2:] == 1).all()
    assert (provider.online.pred_a[1] == 1).all()
    assert provider.online.feedback_logits(2).isnan().all()

    # Restore the first law while the second request remains isolated.
    states.draft_probs[3, 2] = torch.tensor([0.75, 0.25])
    buffers.seq_lens_buf[:2].fill_(64)
    scores = torch.empty(2, 7)
    provider.feedback_ring = [
        (scores, torch.empty(2, dtype=torch.int32), torch.cpu.Event())
    ]
    controller = AdaptiveVerifyController(
        policy=VerifyBudgetPolicy(True, 1, 8, 0.02, reserve_padding_anchors=False),
        feedback=VerifyFeedback(draft_width=7),
        costs=VerifyCostTable(),
    )
    controller.prepare_requests(["valid", "isolated"], [3, 1], num_extends=0)
    provider.prepare_step(states, buffers, pools, bs=2, layout=None)
    assert provider.online.has_q[:2].tolist() == [True, False]
    provider.finish_round(
        controller,
        states,
        buffers,
        actual_bs=2,
        outcomes=(torch.tensor([3, 1]), torch.zeros(2, dtype=torch.bool)),
        qlens=torch.tensor([8, 8]),
    )
    controller.poll()
    assert scores[1].isnan().all()
    assert not controller.feedback.slots[1].completed
    torch.testing.assert_close(scores[0], provider.online.logits[0])
    for _ in range(2):
        controller.prepare_requests(["valid", "isolated"], [3, 1], num_extends=0)
    rows, forced, _ = controller.feedback.partial_rows([128, 128])
    assert rows == (tuple(scores[0].tolist()), None)
    assert forced == (False, True)


def _adaptive_drafter(provider):
    from test.runtime.test_dflash2 import cpu_dflash

    controller = AdaptiveVerifyController(
        policy=VerifyBudgetPolicy(True, 1, 8, 0.02, reserve_padding_anchors=False),
        feedback=VerifyFeedback(draft_width=7),
        costs=VerifyCostTable(),
    )
    drafter = cpu_dflash()
    drafter._adaptive_verify = DFlashAdaptiveVerify(
        controller=controller, provider=provider
    )
    return drafter


@pytest.mark.parametrize("cache_mask", [False, True])
def test_weight_update_keeps_graph_costs_and_discards_old_samples(provider, cache_mask):
    from tokenspeed.runtime.execution.drafter.verify_calibration import (
        VerifyCalibration,
    )

    drafter = _adaptive_drafter(provider)
    drafter.draft_model_runner.model.lm_head = torch.nn.Identity()
    drafter._fused_kv_enabled = False
    controller = drafter._adaptive_verify.controller
    controller.costs.install(
        "default",
        (VerifyCalibration(4, 1, 128, 8, 10.0, ((16, 6.3),), 8),),
        policy_ms=0.1,
    )
    controller.prepare_requests(["request"], [0], num_extends=0)
    stale = controller.feedback.snapshot()
    controller.policy_samples.append(4.0)
    provider.cache_force_mask = cache_mask
    provider.force_full_width = torch.zeros(8, dtype=torch.bool)
    provider._publish_force_mask((True,), 1)
    online = provider.online
    online.predict(torch.ones(1, 7), torch.ones(1, 7), torch.tensor([True]))
    online.observe_step(torch.tensor([3]), torch.tensor([False]), torch.tensor([8]))
    assert online.steps_since_refit.item() == 1

    drafter.on_target_weights_updated()
    assert controller.can_pack(graph_bs=4, replay_variant="default")
    assert not controller.policy_samples
    assert not provider.force_full_width.any()
    provider._publish_force_mask((True,), 1)
    assert provider.force_full_width[0]
    assert online.feedback_logits(1).isnan().all()
    assert online.steps_since_refit.item() == 0
    assert not online.counts.any()
    assert not online.grad.any()
    assert not online.info.any()
    assert not online.surprise_counts.any()

    controller.prepare_requests(["request"], [0], num_extends=0)
    fresh = controller.feedback.snapshot()
    for _ in range(2):
        controller.prepare_requests(["request"], [0], num_extends=0)
    controller.feedback.publish(stale, [[0.0] * 7], context_lengths=[64])
    assert controller.feedback.scores() is None
    controller.feedback.publish(fresh, [[1.0] * 7], context_lengths=[64])
    assert controller.feedback.scores() == ((1.0,) * 7,)
    assert controller.can_pack(graph_bs=4, replay_variant="default")
    drafter.release_round_graphs()
    assert not controller.costs.profiles("default")
    assert not controller.can_pack(graph_bs=4, replay_variant="default")


def test_slot_restore_preserves_shared_policy_cost(provider):
    from tokenspeed.runtime.execution.drafter.adaptive_verify import VerifyBudgetBatch
    from tokenspeed.runtime.execution.drafter.verify_calibration import (
        VerifyCalibration,
    )

    drafter = _adaptive_drafter(provider)
    restored = drafter._adaptive_verify.controller
    peer = _adaptive_drafter(provider)._adaptive_verify.controller
    packets = VerifyBudgetBatch(
        sizes=np.array([4, 4]),
        bounds=np.array([[64, 64], [64, 64]]),
        scores=np.zeros((2, 4, 7)),
        costs=np.array([4.0, 1.0]),
        ready=True,
    )

    def choose(controller):
        return controller.select(
            packets,
            graph_bs=4,
            rank_sizes=(4, 4),
            reward_indices=(0, 1),
            replay_variant="default",
        ).query_capacity

    for controller in (restored, peer):
        controller.costs.install(
            "default",
            (VerifyCalibration(4, 1, 128, 8, 10.0, ((16, 7.0),), 8),),
            policy_ms=0.1,
        )
        assert [choose(controller) for _ in range(3)] == [16, 16, 32]
    restored.prepare_requests(["request"], [0], num_extends=0)
    stale = restored.feedback.snapshot()
    drafter.import_slot_state(
        0, torch.empty(0, dtype=torch.uint8), None, admission_id=1
    )
    restored.prepare_requests(["request"], [0], num_extends=0)
    restored.feedback.publish(stale, [[0.0] * 7], context_lengths=[64])
    assert not restored.feedback.slots[0].completed
    assert choose(restored) == choose(peer) == 32
    drafter.release_round_graphs()
    assert not restored.policy_samples


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("live", [0, 2, 4])
def test_adaptive_replay_without_history_masks_padding(provider, live, overlap):
    from test.runtime.test_qsa_verify_lifecycle import _run, _runner

    runner, _, _ = _runner(
        use_graph=True, has_drafter=False, consumers=(), fail_forward=False
    )
    del runner._can_use_graph
    runner.disable = runner.disable_padding = False
    runner.dp_size = 1
    runner.max_capture_bs = 4
    del runner._prepare_request_token_history_graph_inputs
    del runner._prepare_decode_metadata
    runner.draft_attn_backend = None
    runner._placeholder_tables = {}
    runner.device = "npu"
    runner.max_tokens_per_req = runner.config.spec_num_tokens = 8
    runner.config.enable_adaptive_verify = True
    runner.config.spec_algo = "DFLASH"
    runner.input_buffers = ib = InputBuffers(8, 64, 8, "cpu")
    runner.runtime_states = states = RuntimeStates(8, 2, 2, 8, "cpu")
    states.init_draft_probs(spec_num_tokens=8, reject_threshold=2.0)
    states.draft_probs.fill_(0.5)
    ib.active_request_mask_buf[:4].fill_(live != 4)
    pools = SpeculativeSamplingPools(
        torch.ones(9), torch.full((9,), 2), torch.ones(9), torch.zeros(9)
    )
    provider.force_full_width = torch.tensor([True, True, False, False])
    layout = provider.allocate(graph_bs=4, query_capacity=16)
    runner.drafter = SimpleNamespace(
        select_layout_before_metadata=True,
        overlap_decode_graph_token_layout=lambda *a, **kw: nullcontext(
            (lambda: 16) if overlap else None
        ),
        prepare_decode_graph_token_layout=lambda *a, **kw: 16,
        decode_verify_layout=lambda **kw: layout,
        decode_graph_query_capacities=lambda bs: (16,),
        replay_decode_graph=lambda graph, **kw: graph.replay(),
    )
    runner.attn_backend = SimpleNamespace(
        requires_npu_graph_update=False,
        arm_async_decode_prep=lambda: None,
        wait_pending_decode_prep=lambda: None,
        refresh_decode_metadata=lambda *a, **kw: None,
        prepare_recurrent_state_acceptance=lambda *a, **kw: None,
        commit_state_after_acceptance=lambda *a, **kw: None,
    )
    graph = next(iter(runner.graphs.values())).graph
    graph.replay = lambda: provider.prepare_step(states, ib, pools, bs=4, layout=layout)
    _run(runner, ForwardMode.DECODE, bs=live)
    assert provider.online.has_q[:4].tolist() == [i < live for i in range(4)]
    lengths = layout.query_start_loc.diff()
    assert not lengths[live:].any()
    if live == 2:
        assert lengths.tolist() == [8, 8, 0, 0]

    # The next batch fills the serving buffers but exceeds the capture ladder.
    # Former padding and rows outside the last graph must all contribute feedback.
    def eager_forward(*, bs, ctx, sampling_info):
        provider.prepare_step(states, ib, pools, bs=bs, layout=None)
        return ib.input_ids_buf[: bs * 8], ib.seq_lens_buf[:bs], None, None, None

    runner._forward_func = eager_forward
    _run(runner, ForwardMode.DECODE, bs=ib.max_bs)
    assert provider.online.has_q[: ib.max_bs].all()
    assert torch.isfinite(provider.online.feedback_logits(ib.max_bs)).all()


@pytest.mark.parametrize("updates,callbacks", [(True, [1]), (False, [1]), (True, [])])
def test_profile_replays_current_npu_lengths(provider, monkeypatch, updates, callbacks):
    from tokenspeed.runtime.execution.drafter import verify_startup

    drafter = _adaptive_drafter(provider)
    runner = ForwardStepRunner.__new__(ForwardStepRunner)
    runner.device = "npu"
    runner.disable = False
    runner.vocab_size = 2
    runner.overlap_schedule_depth = 1
    runner.capturable_grammar = None
    runner.input_buffers = InputBuffers(4, 32, 4, "cpu")
    states = RuntimeStates(4, 2, 2, 8, "cpu")
    states.init_draft_probs(spec_num_tokens=8, reject_threshold=2.0)
    runner.token_to_kv_pool = SimpleNamespace(
        arena=SimpleNamespace(
            cache_group_specs=(),
            cache_group_page_counts={},
            runtime_contract=SimpleNamespace(virtual_packing={}),
            zero_blocks=lambda blocks: None,
        )
    )
    runner.attn_backend = SimpleNamespace(
        requires_npu_graph_update=updates,
        adjust_profile_context=lambda context, **kw: context,
        prepare_profile_blocks=lambda *a, **kw: None,
    )
    pools = SpeculativeSamplingPools(
        torch.ones(5), torch.ones(5, dtype=torch.int32), torch.ones(5), torch.zeros(5)
    )
    runner.sampling_backend = SimpleNamespace(
        speculative_sampling_pools=lambda: pools,
        packed_profile_sampling_parameters=lambda variant: (2, 1.0),
    )
    lengths = []

    assert not drafter.supports_concurrent_state_commit

    def replay_graph():
        assert torch.equal(
            states.future_input_map[:2],
            runner.input_buffers.input_ids_buf[:16].view(2, 8),
        )
        assert lengths == ([[56, 56]] if updates and callbacks else [])

    graph = SimpleNamespace(
        auto_dispatch_capture=True,
        graph_dispatch_mode=SimpleNamespace(graph_dispatch_records=callbacks),
        update=lambda cpu_update_input: lengths.append(
            cpu_update_input[0]["actual_seq_lengths_kv"]
        ),
        replay=replay_graph,
    )
    runner.graphs = {("default", 2): graph}
    runner.decode_graph_for_profile = lambda **kw: graph
    runner.decode_profile_metadata = lambda **kw: nullcontext(
        lambda capacity: lengths.clear()
    )
    executor = SimpleNamespace(
        forward_step=runner,
        runtime_states=states,
        config=SimpleNamespace(context_len=64),
        slot_state_exporters=lambda: (),
        nan_guard=SimpleNamespace(flags_cpu=None, reset=lambda bs: None),
    )

    def measure(replay, prepare, *, samples, **kw):
        prepare()
        replay()
        return (1.0,) * samples

    monkeypatch.setattr(verify_startup, "plan_profile_cache", lambda *a, **kw: ())
    monkeypatch.setattr(verify_startup, "measure_startup_graph", measure)
    provider._profile_variant(drafter._adaptive_verify.controller, executor, "default")
    assert drafter._adaptive_verify.controller.costs.profiles("default")
    assert not runner.input_buffers.active_request_mask_buf.any()


def test_recapture_refreshes_full_width_feedback_before_reprofiling(
    provider, monkeypatch
):
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.verify_calibration import (
        VerifyCalibration,
    )
    from tokenspeed.runtime.execution.drafter.verify_sync import configure_early_native

    monkeypatch.setenv("TOKENSPEED_VERIFY_EARLY_NATIVE", "1")
    provider.world_size = 2  # Simulate DP without a process group.
    drafter = _adaptive_drafter(provider)
    drafter.spec_num_tokens = 8
    controller = drafter._adaptive_verify.controller
    runner = SimpleNamespace(
        disable=False,
        dp_local_graph=False,
        dp_size=2,
        capture_bs=(4,),
        max_tokens_per_req=8,
    )

    def profile(packed_ms):
        controller.costs.install(
            "default",
            (VerifyCalibration(4, 1, 128, 8, 10.0, ((16, packed_ms),), 8),),
            policy_ms=0.0,
        )
        configure_early_native(provider, controller, runner)

    ctx = ForwardContext(None, None, 4, 0, 32, ForwardMode.DECODE, None)
    ctx.global_num_tokens = [32, 32]
    ctx.all_decode_or_idle = True
    profile(11.0)
    assert provider.global_graph_batch(ctx, 4)
    assert provider.is_native_full_batch(4)
    drafter.release_round_graphs()

    # Capture precedes the new timings. The full-width graph must refresh
    # proposal features even if the old profile skipped this batch.
    slots = [1, 2, 3, 4]
    drafter.runtime_states, drafter.input_buffers, pools = _feedback_inputs(slots)
    drafter._adaptive_sampler = SimpleNamespace(
        speculative_sampling_pools=lambda: pools
    )
    drafter.prepare_decode_graph_token_capture_layout(bs=4, query_tokens=32)
    drafter.set_decode_graph_query_extent(32)
    with drafter.target_forward_context(ctx):
        assert provider.online.feedback_logits(4).isfinite().all()
    assert not provider.global_graph_batch(ctx, 4)

    profile(6.0)
    assert provider.global_graph_batch(ctx, 4)
    assert not provider.is_native_full_batch(4)
    controller.prepare_requests(range(4), slots, num_extends=0)
    drafter.observe_round_outcomes(
        ctx,
        output_lengths=torch.full((4,), 3),
        request_ends=torch.zeros(4, dtype=torch.bool),
    )
    assert provider.online.steps_since_refit.item() == 1


def test_release_round_graphs_drops_feedback_graph(provider):
    drafter = _adaptive_drafter(provider)
    provider._feedback_graph = object()
    drafter.release_round_graphs()
    assert provider._feedback_graph is None


@pytest.mark.parametrize("policy", [None, "discard", "cpu_backup"])
def test_feedback_recapture_uses_runtime_and_graph_regions(
    provider, monkeypatch, policy
):

    drafter = _adaptive_drafter(provider)
    runner = ForwardStepRunner.__new__(ForwardStepRunner)
    runner.device = "npu"
    runner.stream = object()
    runner.disable = runner.dp_local_graph = False
    runner.dp_size = 1
    runner.capture_bs = (1, 2, 4, 8)
    runner.config = SimpleNamespace(
        enable_memory_saver=policy is not None, acl_graph_memory_policy=policy
    )
    runner.sampling_backend = SimpleNamespace(packed_profile_variants=lambda width: ())
    allocations = []
    captured = []
    region = None

    @contextmanager
    def named_region(name):
        nonlocal region
        region = name
        try:
            yield
        finally:
            region = None

    def capture(graph, **kwargs):
        assert region is None
        captured.append((graph, kwargs))
        return nullcontext()

    runner.memory_saver_adapter = SimpleNamespace(
        named_region=named_region, npu_graph=capture
    )
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            graph=capture,
            NPUGraph=object,
            synchronize=lambda device: None,
        ),
        raising=False,
    )
    for name in ("ones", "full"):
        factory = getattr(torch, name)

        def allocate(*args, factory=factory, **kwargs):
            result = factory(*args, **kwargs)
            if region:
                allocations.append((region, result.data_ptr()))
            return result

        monkeypatch.setattr(torch, name, allocate)
    executor = SimpleNamespace(forward_step=runner)
    monkeypatch.delenv("TOKENSPEED_VERIFY_FEEDBACK_GRAPH", raising=False)
    drafter.profile_startup(executor)
    assert provider._feedback_graph is None

    monkeypatch.setenv("TOKENSPEED_VERIFY_FEEDBACK_GRAPH", "1")
    for _ in range(2):
        captured.clear()
        allocations.clear()
        drafter.profile_startup(executor)
        graph = provider._feedback_graph
        assert graph is not None
        for tensor in (graph.accepted, graph.ended, graph.lengths):
            assert ("runtime_states", tensor.data_ptr()) in allocations
        assert captured
        assert [g for g, _ in captured] == list(graph.graphs.values())
        assert provider.online.steps_since_refit.item() == 0
        for _, options in captured:
            if policy is not None:
                assert options["tag"] == "acl_graph"
                assert options["policy"] == policy
                assert options["stream"] is runner.stream
            else:
                assert "tag" not in options
        drafter.release_round_graphs()
        assert provider._feedback_graph is None


def test_ascend_full_output_logprobs_skips_packed_capture_and_profile(
    provider, monkeypatch
):
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.utils import env as env_mod

    monkeypatch.delenv("TOKENSPEED_VERIFY_DIAG_PACKED_FULL", raising=False)
    monkeypatch.delenv("TOKENSPEED_VERIFY_FEEDBACK_GRAPH", raising=False)
    monkeypatch.setitem(env_mod.global_server_args_dict, "enable_adaptive_verify", True)

    backend = AscendFullSamplingBackend.__new__(AscendFullSamplingBackend)
    backend.config = SimpleNamespace(enable_output_logprobs=False)
    assert backend.packed_profile_variants(8) == ("default",)

    drafter = _adaptive_drafter(provider)
    drafter._adaptive_sampler = backend
    runner = ForwardStepRunner.__new__(ForwardStepRunner)
    runner.device = "npu"
    runner.disable = False
    runner.dp_local_graph = False
    runner.dp_size = 1
    runner.capture_bs = (1, 2, 4, 8)
    runner.max_tokens_per_req = 8
    runner.sampling_backend = backend
    runner.drafter = drafter
    runner.attn_backend = SimpleNamespace(
        decode_graph_capture_variants=lambda variant, bs, q: (variant,)
    )

    assert [p.query_tokens for p in runner._cuda_graph_capture_plans(4)] == [
        32,
        24,
        16,
    ]

    backend.config = SimpleNamespace(enable_output_logprobs=True)
    assert backend.packed_profile_variants(8) == ()
    assert drafter.decode_graph_query_variant_supported("default") is False
    assert [p.query_tokens for p in runner._cuda_graph_capture_plans(4)] == [32]

    profiled = []
    monkeypatch.setattr(
        provider, "_profile_variant", lambda *args: profiled.append(args)
    )
    drafter.profile_startup(SimpleNamespace(forward_step=runner))
    assert profiled == []


def test_output_logprobs_binds_native_even_with_packed_diagnostics(monkeypatch):
    from test.runtime.test_dflash2 import cpu_dflash
    from unittest import TestCase

    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.dflash import logger
    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setitem(global_server_args_dict, "enable_adaptive_verify", True)
    monkeypatch.setenv("TOKENSPEED_VERIFY_DIAG_PACKED_FULL", "1")
    monkeypatch.setenv("TOKENSPEED_VERIFY_PARTIAL_FEEDBACK", "1")
    sampler = AscendFullSamplingBackend.__new__(AscendFullSamplingBackend)
    sampler.config = SimpleNamespace(enable_output_logprobs=True)
    drafter = cpu_dflash()
    drafter.spec_num_tokens = 8
    drafter._adaptive_enabled = True
    # Native decode needs neither a packed target nor a transport group.
    with TestCase().assertLogs(logger, level="WARNING") as logs:
        drafter.bind_target_verify_backend(
            AttentionBackend.__new__(AttentionBackend), sampler
        )
    (warning,) = logs.records
    assert warning.levelname == "WARNING"
    message = warning.getMessage()
    assert "--enable-output-logprobs" in message
    assert "--enable-adaptive-verify" in message
    assert "full-width verification" in message
    assert not drafter.select_layout_before_metadata
    assert not drafter.requires_full_target_logits
    assert sampler.cuda_graph_capture_variants(8) == ("default",)
    assert drafter.decode_graph_query_capacities(4) == (32,)
    ctx = ForwardContext(None, None, 4, 0, 32, ForwardMode.DECODE, None)
    with drafter.overlap_decode_graph_token_layout(
        ctx, actual_bs=4, padded_bs=4
    ) as finish:
        assert finish is None
    assert (
        drafter.prepare_decode_graph_token_layout(ctx, actual_bs=4, padded_bs=4) == 32
    )
    with drafter.target_forward_context(ctx):
        assert ctx.adaptive_verify_layout is None


def _partial_budget_worker(rank, path):
    from datetime import timedelta

    import torch.distributed as dist

    from tokenspeed.runtime.execution.drafter.adaptive_verify import (
        LocalVerifyBudgetTransport,
    )
    from tokenspeed.runtime.execution.drafter.dflash_verify import DFlashVerifyState
    from tokenspeed.runtime.execution.drafter.verify_calibration import (
        VerifyCalibration,
    )

    dist.init_process_group(
        "gloo",
        init_method=f"file://{path}",
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=30),
    )
    try:
        common = {
            "width": 8,
            "max_bs": 4,
            "device": "cpu",
            "single_rank": False,
            "host_group": dist.group.WORLD,
            "rank": rank,
        }
        # The same process environment must not change the regular Gloo contract.
        for state, expected in (
            (DFlashVerifyState(**common), None),
            (DefaultDFlashVerifyProvider(**common), 16),
            (
                DefaultDFlashVerifyProvider(
                    **common, transport_type=LocalVerifyBudgetTransport
                ),
                16,
            ),
        ):
            controller = AdaptiveVerifyController(
                policy=VerifyBudgetPolicy(
                    True, 1, 8, 0.02, reserve_padding_anchors=False
                ),
                feedback=VerifyFeedback(draft_width=7),
                costs=VerifyCostTable(),
            )
            controller.costs.install(
                "default",
                (VerifyCalibration(4, 1, 256, 8, 100.0, ((16, 1.0),), 8),),
                policy_ms=0.0,
            )
            for _ in range(3):
                controller.prepare_requests(range(4), range(4), num_extends=0)
                controller.feedback.publish(
                    controller.feedback.snapshot(),
                    [[1.0] * 7] * 3 + [[float("nan") if rank else 1.0] * 7],
                    context_lengths=[64] * 4,
                )
            if state.partial_feedback:
                controller.safe_context_uppers = (128,) * 4
            if state.can_overlap:
                with state.overlap_selection(
                    controller,
                    actual_bs=4,
                    graph_bs=4,
                    native_required=False,
                    replay_variant="default",
                ) as finish:
                    layout = finish()
                state.selection_executor.shutdown()
                state.transport.close()
            else:
                layout = state.select(
                    controller, actual_bs=4, graph_bs=4, native_required=False
                )
            if expected is None:
                assert layout is None
                assert state.query_capacities(2) == (8, 12, 16)
            else:
                assert layout.query_capacity == expected
                assert state.force_full_width.tolist() == [
                    False,
                    False,
                    False,
                    bool(rank),
                ]
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="Gloo unavailable"
)
def test_partial_feedback_reserves_unknown_rows_only_on_opted_in_transports(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("TOKENSPEED_VERIFY_PARTIAL_FEEDBACK", "1")
    monkeypatch.setenv("TOKENSPEED_VERIFY_OVERLAP", "1")
    torch.multiprocessing.spawn(
        _partial_budget_worker, args=(str(tmp_path / "partial"),), nprocs=2, join=True
    )
