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

"""Ascend finite top-k normalization and graph replay on real NPU kernels."""

import pytest
import torch

pytest.importorskip("torch_npu", reason="Ascend runtime is not installed")
pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires Ascend NPU"
)


@pytest.mark.parametrize("top_p", [1.0, 0.9])
@pytest.mark.parametrize("implicit_cap", [False, True])
def test_finite_top_k_cap_and_disabled_survive_graph_replay(top_p, implicit_cap):
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    requested = [1, 127, 128, 4095, 4096, 4097, 163840, 1 << 40, -1]
    disabled = 4096 if implicit_cap and top_p < 1 else 1 << 30
    expected = [1, 127, 128, 4095, 4096, 4096, 4096, 4096, disabled]
    vocab = 163840
    rows = len(requested)
    backend = AscendFullSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_speculative_sampling=False,
            sampling_stream="batch",
            logprob_order="torch",
            npu_sampling_top_p_top_k_cap=implicit_cap,
            max_bs=rows,
            max_req_pool_size=rows,
            vocab_size=vocab,
            device="npu",
            enable_tp_sync=False,
        )
    )
    indices = torch.arange(1, rows + 1, device="npu")
    cpu_logits = torch.linspace(-2, 2, vocab).expand(rows, -1).contiguous()
    logits = cpu_logits.to("npu")

    def prepare(ks, generation):
        params = [
            SamplingParams(temperature=1, top_k=k, top_p=top_p, seed=73) for k in ks
        ]
        backend.prepare_step(
            [generation * rows + row + 1 for row in range(rows)],
            list(range(1, rows + 1)),
            params,
            num_tokens_per_req=1,
        )
        # The backend changes its own pool, not the caller's parameters.
        assert [p.top_k for p in params] == [k if k != -1 else 1 << 30 for k in ks]

    def probabilities():
        scalars = backend._gather_sampling_scalars(indices)
        return backend._sampling_probs(logits, *scalars)

    def check(probs, ks):
        actual = probs.cpu()
        assert backend._top_k_pool[1:].cpu().tolist() == ks
        for row, k in enumerate(ks):
            count = min(k, vocab)
            retained = torch.softmax(cpu_logits[row, -count:], dim=-1)
            if top_p < 1:
                descending = retained.flip(0)
                remove = descending.cumsum(0) - descending > top_p
                retained = descending.masked_fill(remove, 0).flip(0)
                retained /= retained.sum()
            reference = torch.zeros(vocab)
            reference[-count:] = retained
            torch.testing.assert_close(actual[row], reference, atol=2e-6, rtol=2e-5)
            assert (actual[row] > 0).sum() == (reference > 0).sum()

    prepare(requested, 0)
    check(probabilities(), expected)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = probabilities()
    graph.replay()
    check(captured, expected)

    # Change the same pool slots after capture. No host scalar is baked into
    # the graph: disabled, greedy and over-limit rows all change on replay.
    prepare(requested[::-1], 1)
    graph.replay()
    check(captured, expected[::-1])


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("implicit_cap", [False, True])
@pytest.mark.parametrize("top_k", [-1, 4097])
def test_sampling_with_nan_detection_is_graph_safe(verify, implicit_cap, top_k):
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    vocab = 8192
    backend = AscendFullSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_speculative_sampling=False,
            sampling_stream="batch",
            logprob_order="torch",
            npu_sampling_top_p_top_k_cap=implicit_cap,
            max_bs=1,
            max_req_pool_size=1,
            vocab_size=vocab,
            device="npu",
            enable_nan_detection=True,
            enable_output_logprobs=True,
            enable_tp_sync=False,
        )
    )
    backend.prepare_step(
        [23],
        [1],
        [SamplingParams(temperature=1, top_k=top_k, top_p=0.95, seed=73)],
        num_tokens_per_req=1,
    )
    info = SamplingBatchInfo(req_pool_indices=torch.tensor([1], device="npu"))
    output = LogitsProcessorOutput(
        next_token_logits=torch.linspace(-2, 2, vocab, device="npu").reshape(1, -1)
    )
    candidates = torch.zeros((1, 1), dtype=torch.int32, device="npu")

    def run():
        if verify:
            return backend.verify(output, info, candidates, tree=None)
        return backend.sample(output, info)

    run()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        tokens, lengths = run()
    graph.replay()
    candidate_count = vocab if top_k == -1 and not implicit_cap else 4096
    candidate_probs = torch.softmax(
        torch.linspace(-2, 2, vocab)[-candidate_count:].flip(0), dim=0
    )
    retained_count = int((candidate_probs.cumsum(0) - candidate_probs <= 0.95).sum())
    assert vocab - retained_count <= tokens.cpu().item() < vocab
    assert lengths.cpu().tolist() == [1]
    assert torch.isfinite(output.next_token_logprobs.cpu()).all()


@pytest.mark.parametrize("tokens_per_req", [1, 8])
def test_ascend_fused_penalties_match_full_backend(tokens_per_req):
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.full_base import FullSamplingBackendBase
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    vocab = 4101
    backend = AscendFullSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_speculative_sampling=False,
            sampling_stream="batch",
            logprob_order="torch",
            npu_sampling_top_p_top_k_cap=False,
            max_bs=3,
            max_req_pool_size=3,
            vocab_size=vocab,
            device="npu",
            enable_tp_sync=False,
        )
    )
    backend.prepare_step(
        [101, 102],
        [2, 1],
        [
            SamplingParams(
                seed=73,
                frequency_penalty=-0.25,
                presence_penalty=0.5,
                repetition_penalty=1.25,
                logit_bias={"1": 0.75},
            ),
            SamplingParams(seed=74),
        ],
        num_tokens_per_req=tokens_per_req,
    )
    backend._counts[2, ::2] = 3
    indices = torch.tensor([2, 1, 2], dtype=torch.int32, device="npu")
    logits = torch.linspace(-3, 3, 3 * tokens_per_req * vocab, device="npu").view(
        -1, vocab
    )
    logits[:, 0] = -float("inf")
    original = logits.clone()
    candidates = (
        torch.ones((indices.numel(), tokens_per_req), dtype=torch.int32, device="npu")
        if tokens_per_req > 1
        else None
    )
    expected = FullSamplingBackendBase._apply_penalties_and_bias_for_indices(
        backend, logits, indices, candidates=candidates
    )
    actual = backend._apply_penalties_and_bias_for_indices(
        logits, indices, candidates=candidates
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(logits, original, rtol=0, atol=0)

    if candidates is not None:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            replayed = backend._apply_penalties_and_bias_for_indices(
                logits, indices, candidates=candidates
            )
        # Reuse one graph and address across repeated, mixed and original drafts.
        mixed = torch.arange(
            candidates.numel(), device=candidates.device, dtype=candidates.dtype
        ).reshape_as(candidates)
        draft_windows = (torch.full_like(candidates, 2), mixed, candidates.clone())
        for step, drafts in enumerate(draft_windows):
            candidates.copy_(drafts)
            graph.replay()
            reference = FullSamplingBackendBase._apply_penalties_and_bias_for_indices(
                backend, logits, indices, candidates=candidates
            )
            assert torch.equal(replayed.view(torch.int32), reference.view(torch.int32))
            if step < 2:
                assert not torch.equal(replayed, actual)
            else:
                assert torch.equal(replayed, actual)
        torch.testing.assert_close(logits, original, rtol=0, atol=0)


@pytest.mark.parametrize("verify", [False, True], ids=["sample", "verify"])
def test_ascend_full_routes_through_prepare_sampling_scores(monkeypatch, verify):
    import tokenspeed.runtime.sampling.backends.ascend_full as ascend_full
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    calls = []
    real_prepare = ascend_full.prepare_sampling_scores

    def spy_prepare(*args, **kwargs):
        calls.append((args[0].dtype, args[-1] is not None))
        return real_prepare(*args, **kwargs)

    monkeypatch.setattr(ascend_full, "prepare_sampling_scores", spy_prepare)

    vocab = 128
    width = 4 if verify else 1
    backend = ascend_full.AscendFullSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_speculative_sampling=False,
            sampling_stream="batch",
            logprob_order="torch",
            npu_sampling_top_p_top_k_cap=False,
            max_bs=1,
            max_draft_tokens_per_req=width,
            max_req_pool_size=1,
            vocab_size=vocab,
            device="npu",
            enable_output_logprobs=False,
            enable_tp_sync=False,
        )
    )
    backend.prepare_step(
        [7],
        [1],
        [SamplingParams(temperature=0.8, top_k=8, top_p=0.95, seed=11)],
        num_tokens_per_req=width,
    )
    info = SamplingBatchInfo(req_pool_indices=torch.tensor([1], device="npu"))
    output = LogitsProcessorOutput(
        next_token_logits=torch.linspace(
            -1.0, 1.0, width * vocab, device="npu", dtype=torch.bfloat16
        ).view(width, vocab)
    )
    if verify:
        candidates = torch.zeros((1, width), dtype=torch.int32, device="npu")
        backend.verify(output, info, candidates, tree=None)
    else:
        backend.sample(output, info)
    assert calls == [(torch.float32, verify)]
