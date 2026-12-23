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

from dataclasses import dataclass
from importlib.util import find_spec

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

if find_spec("torch_npu") is not None:
    import torch_npu  # noqa: F401

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()
_HAS_ACCELERATOR = _HAS_NPU or torch.cuda.is_available()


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
@pytest.mark.parametrize("native_bs1", [False, True])
@pytest.mark.parametrize("dump", [False, True])
def test_observer_sees_raw_and_committed_lengths(
    native_bs1, dump, tmp_path, monkeypatch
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
        input_lengths_buf = torch.full((1,), width, dtype=torch.int32, device=device)
        extend_prompt_lens_buf = input_lengths_buf[:0]

    if dump:
        monkeypatch.setenv("TOKENSPEED_VERIFY_DUMP_DIR", str(tmp_path))
    else:
        monkeypatch.delenv("TOKENSPEED_VERIFY_DUMP_DIR", raising=False)
    snapshots = []
    drafter = DFlash.__new__(DFlash)
    BaseDrafter.__init__(drafter, width, runtime_states=states, input_buffers=Buffers())
    drafter.device = torch.device(device)
    drafter._adaptive_enabled = native_bs1
    drafter._native_bs1 = native_bs1
    drafter._adaptive_verify = object() if native_bs1 else None
    drafter._adaptive_npu = object() if native_bs1 else None
    drafter._adaptive_query_extent = width if native_bs1 else None
    drafter._verify_dump_dir = envs.TOKENSPEED_VERIFY_DUMP_DIR.get()
    drafter._confidence_recorder = None
    drafter._next_draft_confidence = None
    drafter._observed_confidence = None
    if not dump:
        drafter.register_verify_observer(snapshots.append)
    drafter.initialize_verify_capture()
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

    drafter.observe_round_outcomes(
        ctx, output_lengths=lengths, request_ends=executor.request_ends
    )
    assert ctx.adaptive_verify_layout is None
    if dump:
        (artifact,) = tmp_path.glob("verify-*.pt")
        data = torch.load(artifact, weights_only=True)
    else:
        (snapshot,) = snapshots
        data = vars(snapshot)
        lengths.zero_()
    assert data["raw_verify_accept_len"].tolist() == ([6] if _HAS_NPU else [8])
    assert data["committed_len"].tolist() == [2]
    assert data["request_ends"].bool().tolist() == [True]
    assert data["query_lengths"].tolist() == [8]
    if _HAS_NPU:
        torch.testing.assert_close(
            data["draft_confidence"], torch.full((1, width - 1, 3), 0.5)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_observer_raw_length_storage_survives_repeated_weights_release():
    pytest.importorskip("torch_memory_saver")

    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    @dataclass
    class Buffers:
        max_bs = 2

    drafter = DFlash.__new__(DFlash)
    BaseDrafter.__init__(drafter, 8, input_buffers=Buffers())
    drafter.device = torch.device("cuda")
    drafter._verify_dump_dir = None
    drafter.register_verify_observer(lambda observation: None)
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
    with saver.named_region("runtime_states"):
        drafter.initialize_verify_capture()
        lengths = torch.full((2,), 8, dtype=torch.int32, device="cuda")
    ptr = drafter._raw_verify_accept_len.data_ptr()
    for i in (8, 6):
        lengths.fill_(i)
        drafter.capture_raw_verify_accept_len(ctx, lengths)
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
        assert drafter._raw_verify_accept_len.data_ptr() == ptr
        assert drafter._raw_verify_accept_len.tolist() == [i, i]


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
