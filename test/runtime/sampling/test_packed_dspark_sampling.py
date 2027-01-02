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

"""Runtime wiring for FlashInfer packed chain verification."""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=90, suite="runtime-1gpu", disabled_on_runners=["amd-*"])

from tokenspeed_kernel.ops.sampling.full_vocab import FullVocabTopK  # noqa: E402
from tokenspeed_kernel.ops.sampling.packed_verify import (  # noqa: E402
    DRAFT_POS_HASH_MUL,
    RNG_TAG_DRAFT,
    sample_probs,
    verify_packed_chain,
)
from tokenspeed_kernel.platform import current_platform  # noqa: E402

from tokenspeed.runtime.grammar.base_grammar_backend import (  # noqa: E402
    get_apply_vocab_mask_func,
)
from tokenspeed.runtime.layers.logits_processor import (  # noqa: E402
    LogitsProcessorOutput,
)
from tokenspeed.runtime.sampling.backends.base import (  # noqa: E402
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.flashinfer import (  # noqa: E402
    FlashInferSamplingBackend,
)
from tokenspeed.runtime.sampling.sampling_batch_info import (  # noqa: E402
    SamplingBatchInfo,
)
from tokenspeed.runtime.sampling.sampling_params import SamplingParams  # noqa: E402
from tokenspeed.runtime.utils.env import global_server_args_dict  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_nvidia),
    reason="adaptive DSpark sampling requires NVIDIA CUDA",
)

VOCAB, POOL, WIDTH = 32, 8, 4


@pytest.fixture(autouse=True, params=[32, 129280])
def vocabulary(request, monkeypatch):
    monkeypatch.setitem(globals(), "VOCAB", request.param)


def _params(seed: int, temperature: float, top_k: int, top_p: float) -> SamplingParams:
    params = SamplingParams(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        seed=seed,
    )
    params.resolve_seed(f"packed_dspark_{seed}")
    params.normalize(None)
    return params


def _backend(
    monkeypatch,
    max_bs: int = 4,
    *,
    reject_threshold: float = 2.0,
    output_logprobs: bool = False,
    logprob_order: str = "torch",
    dspark: bool = False,
) -> FlashInferSamplingBackend:
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "standard"
    )
    return FlashInferSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order=logprob_order,
            enable_output_logprobs=output_logprobs,
            max_bs=max_bs,
            max_draft_tokens_per_req=WIDTH,
            max_req_pool_size=POOL,
            vocab_size=VOCAB,
            device="cuda",
            enable_packed_verify=False,
        )
    )


def _allow_tokens(allowed: torch.Tensor) -> torch.Tensor:
    mask = torch.zeros(
        (allowed.shape[0], (VOCAB + 31) // 32),
        dtype=torch.int32,
        device=allowed.device,
    )
    rows = torch.arange(allowed.shape[0], device=allowed.device)
    for choice in range(allowed.shape[1]):
        tokens = allowed[:, choice].long()
        bits = (torch.ones_like(tokens) << (tokens % 32)).to(torch.int32)
        mask[rows, tokens // 32] |= bits
    return mask


def _apply_vocab_mask_torch(logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
    bits = torch.arange(32, device=logits.device)
    allowed = (vocab_mask.long().unsqueeze(-1) >> bits) & 1
    allowed = allowed.flatten(1).bool()[:, : logits.shape[1]]
    logits.masked_fill_(~allowed, float("-inf"))


def _vocab_mask_applier():
    return get_apply_vocab_mask_func("xgrammar")


def _masked_reference(logits: torch.Tensor, vocab_mask: torch.Tensor) -> torch.Tensor:
    reference = logits.clone()
    _apply_vocab_mask_torch(reference, vocab_mask)
    return reference


def _assert_packed_logprobs(
    actual: torch.Tensor,
    logits: torch.Tensor,
    vocab_mask: torch.Tensor,
    predict: torch.Tensor,
    accept_index: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> None:
    """Independently map flat request/column indices through the packed CSR."""
    starts = query_start_loc.tolist()
    rows = []
    for request, indices in enumerate(accept_index.tolist()):
        for index in indices:
            column = index - request * WIDTH if index >= 0 else 0
            rows.append(starts[request] + column)
    row_indices = torch.tensor(rows, dtype=torch.int64, device=logits.device)
    reference = _masked_reference(logits, vocab_mask).index_select(0, row_indices)
    expected = torch.log_softmax(reference, dim=-1, dtype=torch.float32).gather(
        1, predict.long().unsqueeze(1)
    )
    torch.testing.assert_close(actual, expected.squeeze(1), atol=1e-6, rtol=1e-6)


def _grammar_rows(rows: int) -> torch.Tensor:
    requests = torch.arange(rows, device="cuda")
    first = (requests * 5 + 3) % VOCAB
    second = (first + 1 + requests % 7) % VOCAB
    # Include a high vocabulary lane while retaining at least two allowed IDs
    # per row, so selected-token logprobs remain sensitive to row alignment.
    allowed = torch.stack((first, second, torch.full_like(first, VOCAB - 1)), dim=1)
    return _allow_tokens(allowed)


def _prepare(backend, rids, slots, params) -> torch.Tensor:
    backend.prepare_step(
        admission_ids=rids,
        request_pool_indices=slots,
        sampling_params_list=params,
        num_tokens_per_req=WIDTH,
    )
    return torch.tensor(slots, device="cuda", dtype=torch.int64)


def _logits(rows: int) -> torch.Tensor:
    columns = torch.arange(VOCAB, device="cuda", dtype=torch.float32)
    result = []
    for row in range(rows):
        center = 4.0 + (row * 7 % (VOCAB - 8))
        result.append(-((columns - center) ** 2) / (3.0 + row % 4) + columns * 1e-3)
    return torch.stack(result).contiguous()


def _reference_probs(
    logits: torch.Tensor,
    params_by_slot: dict[int, SamplingParams],
    row_slots: list[int],
) -> torch.Tensor:
    rows = []
    for row, slot in enumerate(row_slots):
        params = params_by_slot[slot]
        probs = torch.softmax(logits[row].float() / params.temperature, dim=-1)
        if params.top_k < VOCAB:
            ids = torch.topk(probs, params.top_k).indices
            selected = torch.zeros_like(probs)
            selected[ids] = probs[ids]
            probs = selected / selected.sum()
        if params.top_p < 1.0:
            values, ids = torch.sort(probs, descending=True, stable=True)
            keep = min(int((values.cumsum(0) < params.top_p).sum()) + 1, VOCAB)
            selected = torch.zeros_like(probs)
            selected[ids[:keep]] = probs[ids[:keep]]
            probs = selected / selected.sum()
        rows.append(probs)
    return torch.stack(rows)


def _assert_probabilities(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(
        actual.sum(-1), torch.ones(actual.shape[0], device="cuda"), atol=2e-6, rtol=0
    )


def _verify(
    backend,
    *,
    slots: torch.Tensor,
    logits: torch.Tensor,
    candidates: torch.Tensor,
    draft_probs: torch.Tensor,
    query_start_loc: torch.Tensor,
    frontiers: torch.Tensor,
    vocab_mask: torch.Tensor | None = None,
    scores=None,
):
    info = SamplingBatchInfo(
        req_pool_indices=slots,
        valid_cache_lengths=frontiers,
        draft_probs=draft_probs,
        vocab_size=VOCAB,
        vocab_mask=vocab_mask,
        apply_vocab_mask=_vocab_mask_applier() if vocab_mask is not None else None,
        device="cuda",
    )
    output = LogitsProcessorOutput(next_token_logits=logits, logprob_scores=scores)
    predict, lengths = backend.verify(
        output,
        info,
        candidates,
        tree=None,
        query_start_loc=query_start_loc,
    )
    indices = backend._accept_index_buf[: candidates.numel()].view_as(candidates)
    if output.next_token_logprobs is not None:
        return predict, lengths, indices, output.next_token_logprobs
    return predict, lengths, indices


def test_flashinfer_packed_filtered_mixed_requests_and_graph_replay(monkeypatch):
    from tokenspeed.runtime.sampling.sampling_batch_info import DRAFT_REJECT_THRESHOLD

    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    backend = _backend(monkeypatch, dspark=False)
    slots = _prepare(
        backend,
        [111, 222, 333, 444],
        [5, 2, 7, 1],
        [
            _params(111, 1.0, -1, 0.95),
            _params(222, 1.0, 20, 0.95),
            _params(333, 1.0, -1, 1.0),
            _params(444, 0.0, 1, 1.0),
        ],
    )
    bs = slots.numel()
    torch.manual_seed(42)
    native_logits = _logits(bs * WIDTH)
    native_slots = slots.repeat_interleave(WIDTH)
    native_probs = backend._verify_row_probabilities(native_logits, native_slots)
    # An independent mathematical oracle for all filter combinations. The
    # peaked logits leave a margin around the nucleus cutoff despite FP32
    # reduction differences. The native/packed kernels below also check each
    # live row directly against the same native law.
    params_by_slot = {
        5: _params(111, 1.0, -1, 0.95),
        2: _params(222, 1.0, 20, 0.95),
        7: _params(333, 1.0, -1, 1.0),
        1: _params(444, 0.0, 1, 1.0),
    }
    _assert_probabilities(
        native_probs,
        _reference_probs(native_logits, params_by_slot, native_slots.tolist()),
    )
    candidates = torch.zeros(bs, WIDTH, dtype=torch.int32, device="cuda")
    candidates[:, 1:] = (
        native_probs.view(bs, WIDTH, VOCAB)[:, :-1].argmax(-1).to(torch.int32)
    )
    draft_probs = torch.zeros(POOL + 1, WIDTH, VOCAB, device="cuda")
    draft_probs[slots] = native_probs.view(bs, WIDTH, VOCAB)
    # Force a rejection on a token excluded by finite top-k and preserve
    # the fresh-admission sentinel on the unfiltered request.
    excluded = native_probs[WIDTH].argmin()
    assert native_probs[WIDTH, excluded] == 0
    candidates[1, 1] = excluded.to(torch.int32)
    draft_probs[slots[1], 0].zero_()
    draft_probs[slots[1], 0, excluded] = 1
    draft_probs[slots[2], 0].fill_(3)
    frontiers = torch.arange(POOL + 1, device="cuda", dtype=torch.int32) * 11
    capacity = 11
    packed_logits = torch.empty(capacity, VOCAB, device="cuda")
    indptr = torch.empty(bs + 1, dtype=torch.int64, device="cuda")
    info = SamplingBatchInfo(
        req_pool_indices=slots,
        valid_cache_lengths=frontiers,
        draft_probs=draft_probs,
        vocab_size=VOCAB,
        device="cuda",
    )
    ref_predict = torch.empty(bs * WIDTH, dtype=torch.int32, device="cuda")
    ref_index = torch.empty_like(candidates)
    ref_length = torch.empty(bs, dtype=torch.int32, device="cuda")

    def prepare(counts):
        source = [b * WIDTH + j for b, count in enumerate(counts) for j in range(count)]
        indptr.copy_(
            torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], device="cuda")
        )
        packed_logits.zero_()
        packed_logits[: len(source)].copy_(native_logits[source])
        row_slots = slots[
            torch.searchsorted(
                indptr[1:], torch.arange(capacity, device="cuda"), right=True
            ).clamp_max(bs - 1)
        ]
        actual_probs = backend._verify_row_probabilities(packed_logits, row_slots)
        torch.testing.assert_close(
            actual_probs[: len(source)], native_probs[source], atol=2e-6, rtol=2e-6
        )
        # Use native probability rows for the oracle, including padding rows
        # from the packed kernel (which the chain writer never consumes).
        ref_probs = actual_probs.clone()
        ref_probs[: len(source)].copy_(native_probs[source])
        offsets = backend._prepare_sampling_offsets(info)
        verify_packed_chain(
            predicts=ref_predict,
            accept_index=ref_index,
            accept_length=ref_length,
            candidates=candidates,
            target_probs=ref_probs,
            draft_probs=draft_probs,
            draft_pool_indices=slots,
            query_start_loc=indptr,
            seeds=backend._seed_pool[slots],
            positions=offsets[slots],
            reject_draft_prob_threshold=DRAFT_REJECT_THRESHOLD,
        )

    def run():
        return _verify(
            backend,
            slots=slots,
            logits=packed_logits,
            candidates=candidates,
            draft_probs=draft_probs,
            query_start_loc=indptr,
            frontiers=frontiers,
        )

    def check(result, counts):
        for got, ref in zip(result, (ref_predict, ref_length, ref_index), strict=True):
            torch.testing.assert_close(got, ref, atol=0, rtol=0)
        # Equal target and draft laws accept all proposals; the excluded
        # and sentinel candidates must reject immediately.
        assert result[1].tolist() == [
            counts[0],
            min(1, counts[1]),
            min(1, counts[2]),
            counts[3],
        ]
        for b, count in enumerate(counts):
            length = int(result[1][b])
            assert length <= count
            for j in range(length):
                assert native_probs[b * WIDTH + j, result[0][b * WIDTH + j].long()] > 0

    _, native_lengths = backend.verify(
        LogitsProcessorOutput(next_token_logits=native_logits),
        info,
        candidates,
        tree=None,
    )
    assert native_lengths.tolist() == [WIDTH, 1, 1, WIDTH]

    counts = [3, 1, 2, 4]
    prepare(counts)
    check(run(), counts)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for counts in ([1, 3, 4, 2], [4, 0, 3, 3]):
        frontiers[slots] += 37
        prepare(counts)
        graph.replay()
        check(captured, counts)


def test_packed_flashinfer_renorm_keeps_crossing_nucleus_token(monkeypatch):
    backend = _backend(monkeypatch, dspark=False)
    params = _params(17, 1.0, 20, 0.91)
    slots = _prepare(backend, [17], [5], [params])
    # Distinct, nearly tied logits force a nucleus cutoff inside finite top-k.
    logits = -torch.arange(VOCAB, dtype=torch.float32, device="cuda")[None, :] * 0.002
    actual = backend._verify_row_probabilities(logits, slots)
    expected = _reference_probs(logits, {5: params}, [5])
    assert torch.count_nonzero(expected).item() == 19
    _assert_probabilities(actual, expected)
