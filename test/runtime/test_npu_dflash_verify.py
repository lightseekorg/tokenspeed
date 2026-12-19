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

import inspect
from dataclasses import dataclass

import pytest
import torch

from tokenspeed.runtime.execution.adaptive_verify_layout import (
    AdaptiveVerifyLayout,
    accepted_verify_rows,
)
from tokenspeed.runtime.execution.drafter.ascend_dflash_verify import (
    DefaultDFlashVerifyProvider,
    ascend_prefix_lengths,
)
from tokenspeed.runtime.execution.drafter.verify_budget import VerifyBudgetPolicy
from tokenspeed.runtime.execution.drafter.verify_online import (
    prefix_lengths,
    write_prefix_layout,
)
from tokenspeed.runtime.execution.drafter.verify_sync import global_graph_batch
from tokenspeed.runtime.sampling.ascend_packed_verify import packed_acceptance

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


def test_choose_24_and_reserve_unknown():
    import numpy as np

    policy = VerifyBudgetPolicy(True, 1, 8, 0.02)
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


def test_gpu_prefix_lengths_keeps_argsort_and_matches_ascend_without_force():
    src = inspect.getsource(prefix_lengths)
    assert "torch.argsort" in src
    assert tuple(inspect.signature(prefix_lengths).parameters) == (
        "pred_a",
        "active",
        "capacity",
    )
    gen = torch.Generator().manual_seed(7)
    for bs, width, cap in ((4, 7, 16), (8, 7, 24), (8, 7, 32)):
        pred = torch.rand((bs, width), generator=gen)
        active = torch.tensor([True] * (bs - 1) + [False])
        gpu_q = prefix_lengths(pred, active, cap)
        npu_q = ascend_prefix_lengths(pred, active, cap, protect_first_draft=False)
        assert torch.equal(gpu_q, npu_q)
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
    torch.testing.assert_close(residual, torch.tensor([[0.5, 0.0], [0.6, 0.4]]))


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


def test_feedback_graph_env_uses_neutral_name():
    import re

    from tokenspeed.runtime.execution.drafter import ascend_dflash_verify

    src = inspect.getsource(ascend_dflash_verify)
    env_keys = set(re.findall(r'os\.environ\.get\(\s*"([^"]+)"', src))
    assert "TOKENSPEED_VERIFY_FEEDBACK_GRAPH" in env_keys
    assert "TOKENSPEED_VERIFY_DENSE_BUCKETS" in env_keys
    assert all(k.startswith("TOKENSPEED_VERIFY_") for k in env_keys), env_keys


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

    class DenseChainBackend(AscendFullSamplingBackend):
        supports_dense_chain_verify = True

    backend = DenseChainBackend(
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


def test_sink_positions_uses_cloned_adaptive_verify_positions_surviving_context_exit():
    """DFlash.prepare_target_forward must bind _sink_positions to cloned adaptive_verify_positions.

    target_forward_context restores input_buffers.positions_buf in its finally block
    before deferred target verification runs; binding a view of positions_buf would
    silently compute RoPE with restored unpacked positions.
    """
    from types import SimpleNamespace

    from tokenspeed.runtime.execution.adaptive_verify_layout import AdaptiveVerifyLayout
    from tokenspeed.runtime.execution.drafter.dflash import DFlash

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
    d = object.__new__(DFlash)
    d._adaptive_npu = None
    d._adaptive_verify = None
    d._native_bs1 = False
    d._adaptive_query_extent = extent
    d._adaptive_layout = layout
    d.spec_num_tokens = width
    d.input_buffers = ib
    d._tap_rows = torch.empty((bs * width, 16), dtype=torch.bfloat16)
    d.target_model = SimpleNamespace(stores_capture_taps=lambda _ctx: False)
    d._context_cache_locations = lambda _ctx: torch.arange(extent, dtype=torch.long)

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
        forward_mode=SimpleNamespace(is_idle=lambda: False),
    )

    expected_packed_pos = orig_positions.index_select(0, source_rows)
    with d.target_forward_context(ctx):
        d.prepare_target_forward(ctx)
        assert d._sink_positions is ctx.adaptive_verify_positions
        assert torch.equal(d._sink_positions, expected_packed_pos)

    # After target_forward_context exits, positions_buf is restored to unpacked values,
    # while d._sink_positions MUST still hold the packed positions untouched!
    assert torch.equal(ib.positions_buf, orig_positions)
    assert torch.equal(d._sink_positions, expected_packed_pos)
    assert not torch.equal(d._sink_positions, ib.positions_buf[:extent])


def test_ascend_admission_requires_a_registered_dense_chain_verifier(monkeypatch):
    from tokenspeed.runtime.sampling import registry
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.utils.server_args import ServerArgs

    class DenseChainBackend(AscendFullSamplingBackend):
        supports_dense_chain_verify = True

    def launch():
        return ServerArgs(
            model="x",
            speculative_algorithm="DFLASH",
            speculative_draft_model_path="draft",
            speculative_num_draft_tokens=8,
            sampling_backend="ascend_full",
            enable_adaptive_verify=True,
            disable_prefill_graph=True,
        )

    monkeypatch.setitem(
        registry._BACKEND_REGISTRY, "ascend_full", AscendFullSamplingBackend
    )
    with pytest.raises(ValueError, match="draft probabilities"):
        launch()
    monkeypatch.setitem(registry._BACKEND_REGISTRY, "ascend_full", DenseChainBackend)
    assert launch().enable_adaptive_verify


def test_ascend_feedback_uses_only_valid_proposal_prefixes(provider):
    from tokenspeed.runtime.execution.drafter.dflash_controller import (
        AdaptiveVerifyController,
    )
    from tokenspeed.runtime.execution.drafter.verify_calibration import VerifyCostTable
    from tokenspeed.runtime.execution.drafter.verify_feedback import VerifyFeedback
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.sampling.backends.base import SpeculativeSamplingPools
    from tokenspeed.runtime.sampling.sampling_batch_info import DRAFT_REJECT_THRESHOLD

    states = RuntimeStates(3, 2, 2, 8, "cpu")
    states.init_draft_probs(spec_num_tokens=8, reject_threshold=DRAFT_REJECT_THRESHOLD)
    states.draft_probs[1:, :-1] = torch.tensor([0.75, 0.25])
    buffers = InputBuffers(2, 16, 3, "cpu")
    buffers.req_pool_indices_buf[:2] = torch.tensor([3, 1])
    buffers.active_request_mask_buf.fill_(True)
    buffers.input_ids_buf.zero_()
    pools = SpeculativeSamplingPools(
        torch.ones(4),
        torch.full((4,), 2, dtype=torch.int32),
        torch.ones(4),
        torch.zeros(4, dtype=torch.int64),
    )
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
        policy=VerifyBudgetPolicy(True, 1, 8, 0.02),
        feedback=VerifyFeedback(draft_width=7),
        costs=VerifyCostTable(),
        provider=provider,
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
    assert controller.feedback.slots[3].completed[0] == tuple(scores[0].tolist())
