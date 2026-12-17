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

"""Host contracts of the Ascend adaptive DFlash graph ladder."""

import ast
import inspect
from dataclasses import dataclass
from pathlib import Path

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
        recorded=None,
        threshold_single=1.0,
        threshold_acc=1.0,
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
        npu_q = ascend_prefix_lengths(pred, active, cap)
        assert torch.equal(gpu_q, npu_q)
    force = torch.tensor([True, False, False, False])
    active = torch.ones(4, dtype=torch.bool)
    pred = torch.full((4, 7), 0.5)
    forced_q = ascend_prefix_lengths(pred, active, 16, force_full_width=force)
    assert int(forced_q[0]) == 8
    assert int(forced_q.sum()) == 16


def test_off_sample_block_preserves_legacy_subclass_greedy_head_signature():
    dflash_path = (
        Path(__file__).resolve().parents[2]
        / "python/tokenspeed/runtime/execution/drafter/dflash.py"
    )
    tree = ast.parse(dflash_path.read_text(encoding="utf-8"))
    sample_block_fn = next(
        m
        for c in tree.body
        if isinstance(c, ast.ClassDef) and c.name == "DFlash"
        for m in c.body
        if isinstance(m, ast.FunctionDef) and m.name == "_sample_block"
    )
    ns: dict[str, object] = {"torch": torch}
    exec(
        compile(
            ast.Module(body=[sample_block_fn], type_ignores=[]),
            str(dflash_path),
            "exec",
        ),
        ns,
    )
    sample_block = ns["_sample_block"]

    class LegacySubclass:
        draft_sampler = None
        hidden_size = 4
        _pending_confidence_out = None

        def __init__(self):
            self.calls = []

        # Mirrors downstream subclasses that do not accept confidence_out.
        def _greedy_sample_from_vocab_parallel_head(
            self, hidden_states, out=None, *, base_logits=None
        ):
            self.calls.append((tuple(hidden_states.shape), base_logits))
            if out is not None:
                out.fill_(5)
            return out

    sub = LegacySubclass()
    draft_hidden = torch.zeros((2, 8, 4))
    block_ids = torch.full((2, 8), 3, dtype=torch.int32)
    next_tokens = torch.zeros((2, 8), dtype=torch.int32)
    result = sample_block(sub, draft_hidden, block_ids, next_tokens)
    assert sub.calls == [((14, 4), None)]
    assert result[:, 0].tolist() == [3, 3]
    assert (result[:, 1:] == 5).all()

    class ConfidenceAwareSubclass:
        draft_sampler = None
        hidden_size = 4

        def __init__(self, conf):
            self._pending_confidence_out = conf
            self.seen_conf = None

        def _greedy_sample_from_vocab_parallel_head(
            self, hidden_states, out=None, *, base_logits=None, confidence_out=None
        ):
            self.seen_conf = confidence_out
            if out is not None:
                out.fill_(6)
            return out

    conf = torch.zeros((2, 7, 3))
    aware = ConfidenceAwareSubclass(conf)
    sample_block(aware, draft_hidden, block_ids, next_tokens)
    assert aware.seen_conf is conf


def test_feedback_graph_env_uses_neutral_name():
    import re

    from tokenspeed.runtime.execution.drafter import ascend_dflash_verify

    src = inspect.getsource(ascend_dflash_verify)
    env_keys = set(re.findall(r'os\.environ\.get\(\s*"([^"]+)"', src))
    assert "TOKENSPEED_VERIFY_FEEDBACK_GRAPH" in env_keys
    assert "TOKENSPEED_VERIFY_DENSE_BUCKETS" in env_keys
    assert all(k.startswith("TOKENSPEED_VERIFY_") for k in env_keys), env_keys


def _load_ascend_full_method(method_name: str, extra_ns: dict[str, object]):
    ascend_full_path = (
        Path(__file__).resolve().parents[2]
        / "python/tokenspeed/runtime/sampling/backends/ascend_full.py"
    )
    tree = ast.parse(ascend_full_path.read_text(encoding="utf-8"))
    fn = next(
        m
        for c in tree.body
        if isinstance(c, ast.ClassDef) and c.name == "AscendFullSamplingBackend"
        for m in c.body
        if isinstance(m, ast.FunctionDef) and m.name == method_name
    )
    ns: dict[str, object] = dict(extra_ns)
    exec(
        compile(
            ast.Module(body=[fn], type_ignores=[]),
            str(ascend_full_path),
            "exec",
        ),
        ns,
    )
    return ns[method_name]


def test_ascend_full_capture_variants_gate_packed_full_behind_diag_env(monkeypatch):
    import os

    from tokenspeed.runtime.utils import env as env_mod

    cuda_graph_capture_variants = _load_ascend_full_method(
        "cuda_graph_capture_variants", {"os": os}
    )
    monkeypatch.delenv("TOKENSPEED_VERIFY_DIAG_PACKED_FULL", raising=False)
    monkeypatch.setitem(
        env_mod.global_server_args_dict, "enable_adaptive_verify", False
    )
    assert cuda_graph_capture_variants(object(), 8) == ("default",)

    # Adaptive verify ON without diagnostic env still captures only "default".
    monkeypatch.setitem(env_mod.global_server_args_dict, "enable_adaptive_verify", True)
    assert cuda_graph_capture_variants(object(), 8) == ("default",)

    # Diagnostic env only adds "packed_full" when adaptive verify is also ON.
    monkeypatch.setenv("TOKENSPEED_VERIFY_DIAG_PACKED_FULL", "1")
    assert cuda_graph_capture_variants(object(), 8) == ("default", "packed_full")

    monkeypatch.setitem(
        env_mod.global_server_args_dict, "enable_adaptive_verify", False
    )
    assert cuda_graph_capture_variants(object(), 8) == ("default",)


def test_ascend_full_verify_packed_broadcasts_before_accumulate(monkeypatch):
    from types import SimpleNamespace

    from tokenspeed.runtime.sampling import ascend_packed_verify

    events: list[tuple] = []

    def fake_verify_packed_chain(*args, **kwargs):
        return (
            torch.full((16,), 11, dtype=torch.int32),
            torch.tensor([2, 1], dtype=torch.int32),
        )

    monkeypatch.setattr(
        ascend_packed_verify, "verify_packed_chain", fake_verify_packed_chain
    )

    class FakeNanGuard:
        @staticmethod
        def consume_deferred_logits_audit(logits_output):
            return None

    verify_packed = _load_ascend_full_method(
        "_verify_packed",
        {
            "torch": torch,
            "NanGuard": FakeNanGuard,
            "SPECULATIVE_ACCEPT_THRESHOLD_SINGLE": 1.0,
            "SPECULATIVE_ACCEPT_THRESHOLD_ACC": 1.0,
        },
    )

    class FakeBackend:
        def __init__(self):
            self._coins_buf = torch.full((4, 8), 0.5)
            self._final_coins_buf = torch.full((4,), 0.5)
            self._sampling_workspace = object()
            self._predict_buf = torch.zeros(32, dtype=torch.int32)
            self._accept_length_buf = torch.zeros(4, dtype=torch.int32)

        def _prepare_fallback_logits(self, logits_output, info, pending, mask):
            return logits_output.next_token_logits

        def _gather_sampling_scalars(self, slots):
            ones = torch.ones(slots.numel())
            return ones, torch.full((slots.numel(),), -1), ones, torch.zeros_like(ones)

        def _sampling_probs(self, logits, temp, top_k, top_p, min_p):
            return torch.softmax(logits, dim=-1)

        def broadcast_verify_outputs(self):
            events.append(("broadcast", self._accept_length_buf[:2].tolist()))
            # Simulate rank-0 authoritative overwrite visible to all TP ranks.
            self._predict_buf[:16].fill_(42)
            self._accept_length_buf[:2].copy_(torch.tensor([3, 2], dtype=torch.int32))

        def _accumulate_accepted_prefix(self, slots, predict, lengths, width):
            events.append(
                (
                    "accumulate",
                    int(predict[0]),
                    lengths.tolist(),
                    width,
                )
            )

    backend = FakeBackend()
    logits_output = SimpleNamespace(
        next_token_logits=torch.zeros((4, 8)), logits_layout_plan=None
    )
    sampling_info = SimpleNamespace(
        req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
        vocab_mask=None,
        batch_row_offset=0,
        draft_probs=None,
    )
    candidates = torch.zeros((2, 8), dtype=torch.int32)
    indptr = torch.tensor([0, 2, 4], dtype=torch.int32)

    pred, lengths = verify_packed(
        backend,
        logits_output,
        sampling_info,
        candidates,
        tree=None,
        query_start_loc=indptr,
    )
    assert events == [("broadcast", [2, 1]), ("accumulate", 42, [3, 2], 8)]
    assert int(pred[0]) == 42 and lengths.tolist() == [3, 2]
