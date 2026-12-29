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
            sampling_stream="batch",
            logprob_order="torch",
            npu_sampling_top_p_top_k_cap=implicit_cap,
            max_bs=rows,
            max_req_pool_size=rows,
            vocab_size=vocab,
            device="npu",
            enable_tp_sync=False,
            enable_packed_verify=False,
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
            enable_packed_verify=False,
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


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("verify", [False, True], ids=["sample", "verify"])
def test_ascend_full_routes_through_prepare_sampling_scores(monkeypatch, verify, dtype):
    import tokenspeed.runtime.sampling.backends.ascend_full as ascend_full
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    calls = []
    mega_calls = []
    real_prepare = ascend_full.prepare_sampling_scores
    real_mega = ascend_full.mega_verify_sampling

    def spy_prepare(*args, **kwargs):
        calls.append((args[0].dtype, args[-1] is not None))
        return real_prepare(*args, **kwargs)

    def spy_mega(*args, **kwargs):
        mega_calls.append(args[3].dtype)
        return real_mega(*args, **kwargs)

    monkeypatch.setattr(ascend_full, "prepare_sampling_scores", spy_prepare)
    monkeypatch.setattr(ascend_full, "mega_verify_sampling", spy_mega)

    vocab = 128
    width = 1
    backend = ascend_full.AscendFullSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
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
            enable_packed_verify=False,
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
            -1.0, 1.0, width * vocab, device="npu", dtype=dtype
        ).view(width, vocab)
    )
    if verify:
        candidates = torch.zeros((1, width), dtype=torch.int32, device="npu")
        if ascend_full.has_mega_verify_sampling():
            backend.verify(output, info, candidates, tree=None)
            assert mega_calls == [dtype]
            assert calls == []
            monkeypatch.setattr(ascend_full, "has_mega_verify_sampling", lambda: False)
        backend.verify(output, info, candidates, tree=None)
    else:
        backend.sample(output, info)
    assert calls == [(dtype, verify)]


@pytest.mark.parametrize("width", [1, 8], ids=["sample", "verify-w8"])
def test_graph_logprobs_use_original_logits(width):
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    vocab = 128
    target = 7
    backend = AscendFullSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="batch",
            logprob_order="torch",
            max_bs=1,
            max_draft_tokens_per_req=width,
            max_req_pool_size=1,
            vocab_size=vocab,
            device="npu",
            enable_output_logprobs=True,
            enable_tp_sync=False,
            enable_packed_verify=False,
        )
    )
    backend.prepare_step(
        [7],
        [1],
        [
            SamplingParams(
                seed=11, top_k=1, temperature=0.5, logit_bias={str(target): 100.0}
            )
        ],
        num_tokens_per_req=width,
    )
    info = SamplingBatchInfo(req_pool_indices=torch.tensor([1], device="npu"))
    if width > 1:
        info.draft_probs = torch.zeros((2, width, vocab), device="npu")
        info.draft_probs[1, :-1, target] = 1
    logits = torch.linspace(-2, 2, width * vocab, device="npu").view(width, vocab)
    output = LogitsProcessorOutput(next_token_logits=logits)
    original = logits.clone()
    expected = original.log_softmax(-1)[:, target]
    candidates = torch.full((1, width), target, dtype=torch.int32, device="npu")

    def run():
        if width == 1:
            return backend.sample(output, info)
        return backend.verify(output, info, candidates, tree=None)

    run()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        tokens, lengths = run()
    for draft in (target + 1, target):
        candidates[:, 1:].fill_(draft)
        if width > 1:
            info.draft_probs.zero_()
            info.draft_probs[1, :-1, draft] = 1
        graph.replay()
        assert lengths.item() == (width if draft == target else 1)
        assert tokens[0].item() == target
        torch.testing.assert_close(output.next_token_logprobs, expected, rtol=0, atol=0)
        torch.testing.assert_close(logits, original, rtol=0, atol=0)
