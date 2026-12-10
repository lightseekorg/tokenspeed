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

"""Bitwise and graph-capture tests for Ascend target sampling & deferred NaN audit."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.nan_guard import NanGuard
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()


def _decode_ctx(bs: int, width: int) -> ForwardContext:
    return ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        input_num_tokens=bs * width,
        forward_mode=ForwardMode.DECODE,
        bs=bs,
        num_extends=0,
        output_layout=ForwardOutputLayout(0, 0, bs, width),
    )


def test_nan_guard_deferred_hook_and_disabled_semantics_cpu():
    guard = NanGuard.create(True, max_bs=4, device="cpu")
    logits = torch.zeros((4, 16), dtype=torch.bfloat16)
    logits[2, 5] = float("nan")
    logits[3, 7] = float("-inf")
    out = LogitsProcessorOutput(next_token_logits=logits)
    guard.audit_logits(out, _decode_ctx(bs=2, width=2))
    assert NanGuard.consume_deferred_logits_audit(out) is None
    assert guard.flags.tolist() == [0, 1, 0, 0]
    assert torch.isfinite(logits).all()

    disabled = NanGuard.create(False, max_bs=4, device="cpu")
    disabled.enable_deferred_logits_audit(True)
    bad = torch.full((2, 8), float("nan"), dtype=torch.bfloat16)
    out_dis = LogitsProcessorOutput(next_token_logits=bad)
    disabled.audit_logits(out_dis, _decode_ctx(bs=1, width=2))
    assert NanGuard.consume_deferred_logits_audit(out_dis) is None
    assert disabled.flags_cpu is None and torch.isnan(bad).all()


def test_nan_guard_create_auto_detects_executor_sampling_backend_cpu():
    class _FakeExecutor:
        def __init__(self, supports: bool):
            self.sampling_backend = SimpleNamespace(_SUPPORTS_DEFERRED_NAN_AUDIT=supports)
            self.guard = NanGuard.create(True, 4, "cpu")

    assert _FakeExecutor(True).guard._supports_deferred_logits_audit is True
    assert _FakeExecutor(False).guard._supports_deferred_logits_audit is False


@pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
@pytest.mark.parametrize("bs", [1, 4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_npu_prepare_sampling_scores_audited_bitwise_parity(bs, dtype):
    import flash_ops  # noqa: F401

    device = torch.device("npu")
    width, vocab = 8, 163840 if bs == 4 else 2053
    pool_rows = bs + 2
    g = torch.Generator(device="cpu").manual_seed(17 + bs)

    logits_cpu = (torch.randint(-32, 33, (bs * width, vocab), generator=g).to(dtype)) / 4
    logits_cpu[0, 5] = float("nan")
    logits_cpu[width - 1, vocab - 1] = float("inf")
    if bs > 1:
        logits_cpu[width, 3] = float("-inf")
    slots = torch.arange(1, bs + 1, dtype=torch.int32, device=device)
    counts = torch.randint(0, 4, (pool_rows, vocab), generator=g, dtype=torch.int32).to(device)
    bias = ((torch.randint(-4, 5, (pool_rows, vocab), generator=g).to(torch.bfloat16)) / 8).to(device)
    rep = torch.tensor([1.0 if i % 2 == 0 else 1.25 for i in range(pool_rows)], dtype=torch.bfloat16, device=device)
    freq = torch.tensor([0.0 if i % 2 == 0 else 0.25 for i in range(pool_rows)], dtype=torch.bfloat16, device=device)
    pres = torch.tensor([0.0 if i % 2 == 0 else 0.5 for i in range(pool_rows)], dtype=torch.bfloat16, device=device)
    temp = torch.tensor([1.0 if i % 2 == 0 else 0.7 for i in range(pool_rows)], dtype=torch.float32, device=device)
    candidates = torch.randint(0, vocab, (bs, width), generator=g, dtype=torch.int32).to(device)

    ref_logits = logits_cpu.clone()
    torch.nan_to_num_(ref_logits, nan=-1e30, posinf=1e30, neginf=-1e30)
    ref_scores = torch.ops.custom.npu_prepare_sampling_scores(
        ref_logits.to(device), slots, counts, bias, rep, freq, pres, temp, candidates
    )

    logits_npu = logits_cpu.to(device)
    nan_flags = torch.zeros((bs + 2,), dtype=torch.int32, device=device)
    out = torch.empty((bs * width, vocab), dtype=torch.float32, device=device)
    torch.ops.custom.npu_prepare_sampling_scores_audited(
        logits_npu, slots, counts, bias, rep, freq, pres, temp, candidates,
        nan_flags, out, True, True, True,
    )
    assert nan_flags[:bs].cpu().tolist() == [1] + [0] * (bs - 1)
    view_t = torch.int16 if dtype == torch.bfloat16 else torch.int32
    assert torch.equal(logits_npu.cpu().view(view_t), ref_logits.view(view_t))
    assert torch.equal(out.cpu().view(torch.int32), ref_scores.cpu().view(torch.int32))


@pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
def test_npu_post_topk_regressions_and_nan_rejection():
    import flash_ops  # noqa: F401

    device = torch.device("npu")
    # FP32 min_p cutoff keeps index 1 at 6 * float32(1/3) == 2.0f.
    p_min = torch.ops.custom.npu_post_topk_min_p(
        torch.tensor([[0.0, 2.0, 6.0, 1.0]], dtype=torch.float32, device=device),
        torch.tensor([1 / 3], dtype=torch.float32, device=device),
    )
    assert torch.equal(p_min.cpu(), torch.tensor([[0.0, 0.25, 0.75, 0.0]], dtype=torch.float32))

    # NaN probability rejection across widths (including non-multiple-of-8).
    for width in (1, 2, 4, 8):
        p_nan = torch.zeros((2, width, 8), dtype=torch.float32, device=device)
        p_nan[:, 0, 1] = float("nan")
        p_nan[:, 0, 3] = 1.0
        pr = torch.full((2 * width,), -7, dtype=torch.int32, device=device)
        ix = torch.full((2, width), -1, dtype=torch.int32, device=device)
        ln = torch.full((2,), -7, dtype=torch.int32, device=device)
        cand = torch.zeros((2, width), dtype=torch.int32, device=device)
        if width > 1:
            cand[:, 1] = 1
        torch.ops.custom.npu_post_topk_chain(
            pr, ix, ln, cand,
            torch.full((2, width), 1e-6, dtype=torch.float32, device=device),
            torch.full((2,), 0.5, dtype=torch.float32, device=device),
            p_nan, 1.0, 1.0,
        )
        assert ln.cpu().tolist() == [0, 0]
        assert pr.view(2, width)[:, 0].cpu().tolist() == [3, 3]


@pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
@pytest.mark.parametrize("enable_logprobs", [False, True])
@pytest.mark.parametrize("dp_sharded", [False, True])
def test_npu_end_to_end_deferred_audit_graph_and_oov(enable_logprobs, dp_sharded):
    from tokenspeed.runtime.sampling.backends.ascend_full import AscendFullSamplingBackend
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    bs, width, vocab = 4, 8, 2048
    backend = AscendFullSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_speculative_sampling=False,
            sampling_stream="batch",
            logprob_order="torch",
            max_bs=bs,
            max_draft_tokens_per_req=width,
            max_req_pool_size=bs,
            vocab_size=vocab,
            device="npu",
            enable_nan_detection=True,
            enable_output_logprobs=enable_logprobs,
            enable_tp_sync=False,
            enable_packed_verify=False,
        )
    )
    guard = NanGuard.create(True, bs, "npu")
    guard.enable_deferred_logits_audit(True)
    params = [
        SamplingParams(temperature=0.0, seed=1),
        SamplingParams(temperature=0.8, top_k=50, top_p=0.9, min_p=0.05, seed=2),
        SamplingParams(temperature=1.0, top_k=1, repetition_penalty=1.2, seed=3),
        SamplingParams(temperature=0.7, top_k=32, top_p=0.95, frequency_penalty=0.3, seed=4),
    ]
    backend.prepare_step([1, 2, 3, 4], [1, 2, 3, 4], params, num_tokens_per_req=width)
    pool_indices = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device="npu")
    candidates = torch.full((bs, width), 7, dtype=torch.int32, device="npu")
    logits = torch.randn((bs * width, vocab), dtype=torch.bfloat16, device="npu")
    logits[:, 7] = 20.0
    logits[9, 13] = float("nan")
    ctx = _decode_ctx(bs=bs, width=width)
    layout_plan = (
        SimpleNamespace(bucket_bs=bs, effective_bs=bs, tp_size=1, num_tokens_per_req=width)
        if dp_sharded
        else None
    )
    if dp_sharded:
        backend._dp_comm = SimpleNamespace(
            prepare_verify_outputs=lambda dtype: None,
            gather_verify_outputs=lambda predict_local, accept_index_local, accept_length_local, pad_bs: (
                predict_local,
                accept_index_local,
                accept_length_local,
            ),
            gather_verify_logprobs=lambda logprobs_local, pad_bs: logprobs_local,
        )
        backend._init_dp_verify_buffers("npu")

    logits_work = logits.clone()
    out = LogitsProcessorOutput(next_token_logits=logits_work, logits_layout_plan=layout_plan)
    info = SamplingBatchInfo(req_pool_indices=pool_indices)

    def step():
        guard.audit_logits(out, ctx)
        tokens, lengths = backend.verify(out, info, candidates, tree=None)
        guard.merge_oov(tokens, ctx, vocab)
        return tokens, lengths

    counts_before = backend._counts.clone()
    guard.reset(bs)
    step()
    backend._counts.copy_(counts_before)
    logits_work.copy_(logits)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        g_tokens, g_lengths = step()

    guard.reset(bs)
    backend._counts.copy_(counts_before)
    logits_work.copy_(logits)
    graph.replay()
    assert guard.flags[:bs].cpu().tolist() == ([0, 0, 0, 0] if dp_sharded else [0, 1, 0, 0])
    assert g_lengths.cpu().tolist() == [width] * bs
    assert g_tokens.view(bs, width)[:, 0].cpu().tolist() == [7] * bs
    if enable_logprobs:
        assert torch.isfinite(out.next_token_logprobs.cpu()).all()
    g_tokens[2 * width + 3] = vocab + 5
    guard.merge_oov(g_tokens, ctx, vocab)
    assert guard.flags[2].cpu().item() == 1
