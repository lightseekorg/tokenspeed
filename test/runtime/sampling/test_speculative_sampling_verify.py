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

"""FlashInfer sampled chains use the slot-indexed FP32 proposal table."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from tokenspeed_kernel.ops.sampling._deferred_target import (
    DEFERRED_TARGET_UNCUT,
    DeferredTargetProbs,
)

from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
from tokenspeed.runtime.sampling.backends import flashinfer as fi
from tokenspeed.runtime.sampling.backends import flashinfer_full as ff
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
from tokenspeed.runtime.utils.env import global_server_args_dict

POOL, VOCAB, MAX_BS, N = 6, 16, 4, 3


def _config() -> SamplingBackendConfig:
    return SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="batch",
        logprob_order="torch",
        max_bs=MAX_BS,
        max_draft_tokens_per_req=N,
        max_req_pool_size=POOL,
        vocab_size=VOCAB,
        device="cpu",
        enable_packed_verify=False,
    )


def _fake_kernels(monkeypatch, module, seen: dict) -> None:
    def gather(
        index, *, temperature, top_k, top_p, min_p=None, seed=None, offsets=None, n=1
    ):
        idx = index.repeat_interleave(n)
        return (
            temperature[idx],
            top_k[idx],
            top_p[idx],
            None if min_p is None else min_p[idx],
            None,
            None,
        )

    def chain(**kwargs):
        seen.update(kwargs)
        seen["draft_probs_arg"] = kwargs["draft_probs"]
        mapping = kwargs.get("draft_pool_indices")
        if mapping is not None:
            seen["draft_probs"] = kwargs["draft_probs"].index_select(0, mapping)
        kwargs["accept_token_num"].zero_()

    monkeypatch.setattr(fi, "_FUSED_TOPK_TOPP_AVAILABLE", False)
    monkeypatch.setattr(module, "gather_and_expand_scalars", gather)
    # Both backends inherit _verify_softmax from flashinfer.
    monkeypatch.setattr(
        fi, "softmax", lambda logits, temperature: torch.softmax(logits.float(), -1)
    )
    monkeypatch.setattr(fi, "top_k_renorm_prob", lambda probs, top_ks: probs)
    monkeypatch.setattr(
        fi, "top_p_renorm_prob", lambda probs, top_ps, is_deterministic: probs
    )
    monkeypatch.setattr(module, "chain_speculative_sampling_target_only", chain)
    if module is ff:
        monkeypatch.setattr(module, "min_p_renorm_prob", lambda probs, min_ps: probs)


def _info(draft_probs: torch.Tensor | None) -> SamplingBatchInfo:
    return SamplingBatchInfo(
        req_pool_indices=torch.tensor([4, 1], dtype=torch.int64),
        valid_cache_lengths=torch.zeros(POOL + 1, dtype=torch.int32),
        draft_probs=draft_probs,
        vocab_size=VOCAB,
        device="cpu",
    )


def _recorded_draft_probs() -> torch.Tensor:
    probs = torch.full((POOL + 1, N, VOCAB), 2.5)
    probs[:, -1] = 0.0
    probs[4, :-1] = torch.softmax(torch.randn(N - 1, VOCAB), -1)
    probs[1, :-1] = torch.softmax(torch.randn(N - 1, VOCAB), -1)
    return probs


@pytest.mark.parametrize("module", [fi, ff], ids=["flashinfer", "flashinfer_full"])
@pytest.mark.parametrize("vocab", [32, 1023, 1024])
def test_verify_small_vocab_uses_generic_filters_and_rank_zero_lengths(
    monkeypatch, module, vocab
):
    _fake_kernels(monkeypatch, module, {})
    backend_cls = (
        fi.FlashInferSamplingBackend
        if module is fi
        else ff.FlashInferFullSamplingBackend
    )
    backend = backend_cls(replace(_config(), vocab_size=vocab))

    def fused(probs, top_ks, top_ps, *, in_place_skip):
        assert probs.shape[1] >= 1024
        return probs

    # The local chain accepts only the bonus. Simulate a different result on
    # rank zero to check that the generic path publishes the agreed lengths.
    monkeypatch.setattr(fi, "_FUSED_TOPK_TOPP_AVAILABLE", True)
    monkeypatch.setattr(fi, "fused_topk_topp_renorm", fused)
    monkeypatch.setattr(fi, "pdl_enabled", lambda: False)
    monkeypatch.setattr(
        backend, "broadcast_verify_outputs", lambda: backend._accept_length_buf.fill_(N)
    )
    _, lengths = backend.verify(
        LogitsProcessorOutput(next_token_logits=torch.zeros(2 * N, vocab)),
        replace(_info(torch.full((POOL + 1, N, vocab), 1 / vocab)), vocab_size=vocab),
        torch.zeros((2, N), dtype=torch.int64),
        tree=None,
    )
    assert lengths.tolist() == [N if vocab < 1024 else 1] * 2


@pytest.mark.parametrize("module", [fi, ff], ids=["flashinfer", "flashinfer_full"])
def test_verify_passes_the_recorded_table_and_request_slots(monkeypatch, module):
    seen: dict = {}
    _fake_kernels(monkeypatch, module, seen)
    backend_cls = (
        fi.FlashInferSamplingBackend
        if module is fi
        else ff.FlashInferFullSamplingBackend
    )
    backend = backend_cls(_config())
    torch.manual_seed(0)
    recorded = _recorded_draft_probs()
    logits = torch.randn(2 * N, VOCAB)
    candidates = torch.randint(0, VOCAB, (2, N), dtype=torch.int64)
    backend.verify(
        LogitsProcessorOutput(next_token_logits=logits),
        _info(recorded),
        candidates,
        tree=None,
    )

    assert seen["use_draft_prob"] is True
    assert seen["reject_draft_prob_threshold"] == 2.0
    draft = seen["draft_probs"]
    assert draft.shape == (2, N, VOCAB)
    assert torch.equal(draft, recorded[[4, 1]])
    assert seen["draft_probs_arg"] is recorded
    assert torch.equal(
        seen["draft_pool_indices"], torch.tensor([4, 1], dtype=torch.int32)
    )
    assert seen["target_probs"].shape == (2, N, VOCAB)


@pytest.mark.parametrize(
    "backend_cls", [fi.FlashInferSamplingBackend, ff.FlashInferFullSamplingBackend]
)
@pytest.mark.parametrize("stream", ["per-request", "batch"])
def test_multistep_verify_requires_full_fp32_proposals(backend_cls, stream):
    backend = backend_cls(replace(_config(), sampling_stream=stream))
    shape = (POOL + 1, N, VOCAB)
    for probs in (
        None,
        torch.empty(shape, dtype=torch.float16),
        torch.empty(shape, device="meta"),
        torch.empty(POOL + 1, N - 1, VOCAB),
        torch.empty(POOL + 1, VOCAB, N).transpose(1, 2),
        torch.empty(2, N, VOCAB),  # A two-request batch can still address slot 4.
    ):
        with pytest.raises(RuntimeError, match="draft_probs"):
            backend.verify(
                LogitsProcessorOutput(next_token_logits=torch.zeros(2 * N, VOCAB)),
                _info(probs),
                torch.zeros(2, N, dtype=torch.int32),
                tree=None,
            )


def _sampled_synthetic_config(monkeypatch, al: float | None) -> SamplingBackendConfig:
    # The rejection method is read from the server args, like ``numerics``.
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "synthetic"
    )
    return replace(_config(), synthetic_acceptance_length=al)


def _block_kernel_must_not_run(**kwargs):
    raise AssertionError("synthetic acceptance replaces the block verifier")


@pytest.mark.parametrize("al, allowed", [(1.0, {1}), (2.4, {2, 3}), (3.0, {3})])
def test_sampled_draft_synthetic_runs_the_draft_prob_rule_then_forces_lengths(
    monkeypatch, al, allowed
):
    seen: dict = {}
    _fake_kernels(monkeypatch, fi, seen)
    monkeypatch.setattr(fi, "block_speculative_sampling", _block_kernel_must_not_run)
    backend = fi.FlashInferSamplingBackend(_sampled_synthetic_config(monkeypatch, al))

    torch.manual_seed(0)
    recorded = _recorded_draft_probs()
    logits = torch.randn(2 * N, VOCAB)
    # The cutoff token must come from the target's support at its position.
    logits[:, VOCAB // 2 :] = float("-inf")
    candidates = torch.randint(0, VOCAB, (2, N), dtype=torch.int64)
    observed = set()
    for _ in range(8):
        # Refreshes synthetic lengths and verify coins like prepare_step, from
        # the capture stream (per-slot refill needs pinned host memory).
        backend.prepare_capture(2, N)
        tokens, lengths = backend.verify(
            LogitsProcessorOutput(next_token_logits=logits.clone()),
            _info(recorded),
            candidates,
            tree=None,
        )
        # The standard rule ran on the recorded proposal law before the override.
        assert seen["use_draft_prob"] is True
        assert torch.equal(seen["draft_probs"], recorded[[4, 1]])
        torch.testing.assert_close(lengths, backend._synthetic_lengths[:2])
        for row, length in enumerate(lengths.tolist()):
            row_tokens = tokens.reshape(2, N)[row]
            assert (
                row_tokens[: length - 1].tolist() == candidates[row, 1:length].tolist()
            )
            assert 0 <= row_tokens[length - 1].item() < VOCAB // 2
            assert backend._accept_index_buf[: 2 * N].view(2, N)[row].tolist() == list(
                range(row * N, row * N + length)
            ) + [-1] * (N - length)
        observed.update(lengths.tolist())
    assert observed <= allowed
    if al == 2.4:
        assert observed == allowed


@pytest.mark.parametrize(
    "cls", [fi.FlashInferSamplingBackend, ff.FlashInferFullSamplingBackend]
)
def test_only_a_single_step_can_omit_recorded_proposals(cls):
    backend = cls(_config())
    assert backend._validate_draft_probs(None, 1) is None
    with pytest.raises(RuntimeError, match="draft_probs"):
        backend.verify(
            LogitsProcessorOutput(next_token_logits=torch.zeros(2 * N, VOCAB)),
            _info(None),
            torch.zeros(2, N, dtype=torch.int32),
            tree=None,
        )


def test_validate_refuses_a_chain_width_the_backend_was_not_sized_for():
    backend = fi.FlashInferSamplingBackend(_config())
    with pytest.raises(RuntimeError, match="geometry"):
        backend._validate_draft_probs(
            torch.zeros(POOL + 1, N + 1, VOCAB),
            N + 1,
        )


def test_speculative_sampling_pools_are_the_verifier_pools():
    backend = fi.FlashInferSamplingBackend(_config())
    pools = backend.speculative_sampling_pools()
    assert pools.temperature is backend._temperature_pool
    assert pools.top_k is backend._top_k_pool
    assert pools.seed is backend._seed_pool
    greedy = GreedySamplingBackend(_config()).speculative_sampling_pools()
    assert greedy.top_k.tolist() == [1] * (POOL + 1)
    assert greedy.temperature.tolist() == [1.0] * (POOL + 1)


def test_sampling_batch_info_slices_keep_the_pool_indexed_draft_probs():
    recorded = _recorded_draft_probs()
    info = SamplingBatchInfo(
        req_pool_indices=torch.arange(4), draft_probs=recorded, device="cpu"
    )
    tail = info[2:]
    assert tail.draft_probs is recorded
    assert tail.req_pool_indices.tolist() == [2, 3]


def test_flashinfer_block_verify_passes_pool_indexed_draft_probs_without_gather(
    monkeypatch,
):
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "block"
    )
    seen: dict = {}
    _fake_kernels(monkeypatch, fi, seen)

    def _capture_block(**kwargs):
        seen.update(kwargs)
        kwargs["accept_token_num"].zero_()
        kwargs["accept_index"].fill_(-1)
        kwargs["accept_index"][:, 0] = (
            torch.arange(kwargs["candidates"].shape[0], dtype=torch.int32)
            * kwargs["candidates"].shape[1]
        )

    monkeypatch.setattr(fi, "block_speculative_sampling", _capture_block)
    backend = fi.FlashInferSamplingBackend(_config())
    backend._req_pool_indices_i32.fill_(-7)

    torch.manual_seed(0)
    recorded = _recorded_draft_probs()
    logits = torch.randn(2 * N, VOCAB)
    candidates = torch.randint(0, VOCAB, (2, N), dtype=torch.int64)
    backend.verify(
        LogitsProcessorOutput(next_token_logits=logits),
        _info(recorded),
        candidates,
        tree=None,
    )

    assert seen["draft_probs"].data_ptr() == recorded.data_ptr()
    assert seen["draft_pool_indices"].tolist() == [4, 1]
    assert seen["target_probs"].shape == (2, N, VOCAB)
    assert (backend._req_pool_indices_i32 == -7).all()


@pytest.mark.parametrize("method", ["standard", "synthetic"])
def test_flashinfer_verify_forwards_deferred_target_to_chain_and_synthetic(
    monkeypatch, method: str
) -> None:
    """Eligible chain and synthetic verify forward deferred descriptors."""
    seen: dict = {}
    _fake_kernels(monkeypatch, fi, seen)
    monkeypatch.setattr(fi, "_FUSED_TOPK_TOPP_AVAILABLE", True)
    monkeypatch.setattr(fi, "_FUSED_TOPK_TOPP_MIN_VOCAB", 1)
    monkeypatch.setattr(fi, "deferred_chain_verify_supports", lambda **_kw: True)
    monkeypatch.setattr(
        fi,
        "fused_topk_topp_renorm",
        lambda probs, top_ks, top_ps, *, in_place_skip: probs,
    )
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", method
    )

    def fake_deferred_softmax(logits, temperatures, top_ks, top_ps):
        rows, vocab = logits.shape
        # Poison target_probs so synthetic sampling must evaluate deferred rows.
        poisoned = torch.full((rows, vocab), float("nan"), dtype=torch.float32)
        winners = logits.argmax(dim=-1).to(torch.int32)
        deferred = DeferredTargetProbs(
            logits=logits,
            row_state=winners,
            row_stats=torch.zeros((rows, 3), dtype=torch.float32),
        )
        seen["created_deferred"] = deferred
        return poisoned, deferred

    monkeypatch.setattr(fi, "try_verify_softmax_deferred", fake_deferred_softmax)
    cfg = replace(
        _config(),
        synthetic_acceptance_length=2.0 if method == "synthetic" else None,
    )
    backend = fi.FlashInferSamplingBackend(cfg)
    torch.manual_seed(9)
    recorded = _recorded_draft_probs()
    logits = torch.randn(2 * N, VOCAB)
    candidates = torch.randint(0, VOCAB, (2, N), dtype=torch.int32)
    backend.prepare_capture(2, N)
    tokens, lengths = backend.verify(
        LogitsProcessorOutput(next_token_logits=logits),
        _info(recorded),
        candidates,
        tree=None,
    )
    assert seen["deferred_target"] is seen["created_deferred"]
    if method == "synthetic":
        expected_winners = logits.argmax(dim=-1).view(2, N)
        assert lengths.tolist() == [2, 2]
        assert tokens.view(2, N)[:, 1].tolist() == expected_winners[:, 1].tolist()


@pytest.mark.parametrize(
    "reason",
    ["output_logprobs", "rl_bitwise", "block_verify", "unsupported_vocab"],
)
def test_flashinfer_verify_disables_deferred_target_when_ineligible(
    monkeypatch, reason: str
) -> None:
    """Ineligible modes keep dense target_probs and deferred_target=None."""
    seen: dict = {}
    _fake_kernels(monkeypatch, fi, seen)
    monkeypatch.setattr(fi, "_FUSED_TOPK_TOPP_AVAILABLE", True)
    monkeypatch.setattr(fi, "_FUSED_TOPK_TOPP_MIN_VOCAB", 1)
    monkeypatch.setattr(
        fi,
        "deferred_chain_verify_supports",
        lambda **_kw: reason != "unsupported_vocab",
    )
    monkeypatch.setattr(
        fi,
        "fused_topk_topp_renorm",
        lambda probs, top_ks, top_ps, *, in_place_skip: probs,
    )
    monkeypatch.setattr(fi, "try_verify_softmax", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        fi,
        "try_verify_softmax_deferred",
        lambda logits, temperatures, top_ks, top_ps: (
            torch.full_like(logits, float("nan"), dtype=torch.float32),
            DeferredTargetProbs(
                logits=logits,
                row_state=torch.full(
                    (logits.shape[0],), DEFERRED_TARGET_UNCUT, dtype=torch.int32
                ),
                row_stats=torch.zeros((logits.shape[0], 3), dtype=torch.float32),
            ),
        ),
    )
    if reason == "rl_bitwise":
        monkeypatch.setitem(global_server_args_dict, "numerics", "rl-bitwise")
        monkeypatch.setattr(
            fi,
            "softmax_batch_invariant",
            lambda logits, *, temperature: torch.softmax(logits.float(), -1),
        )
        monkeypatch.setattr(fi, "canonical_greedy_verify", lambda **_kw: None)
    if reason == "block_verify":
        monkeypatch.setitem(
            global_server_args_dict, "speculative_rejection_sample_method", "block"
        )
        monkeypatch.setattr(
            fi,
            "block_speculative_sampling",
            lambda **kw: (
                seen.update(kw),
                kw["accept_token_num"].zero_(),
            ),
        )
    cfg = replace(
        _config(),
        enable_output_logprobs=(reason == "output_logprobs"),
    )
    backend = fi.FlashInferSamplingBackend(cfg)
    recorded = _recorded_draft_probs()
    logits = torch.randn(2 * N, VOCAB)
    candidates = torch.randint(0, VOCAB, (2, N), dtype=torch.int32)
    backend.verify(
        LogitsProcessorOutput(next_token_logits=logits),
        _info(recorded),
        candidates,
        tree=None,
    )
    assert seen.get("deferred_target") is None
    assert torch.isfinite(seen["target_probs"]).all()
