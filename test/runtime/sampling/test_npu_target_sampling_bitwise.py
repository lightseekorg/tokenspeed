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

"""Bitwise and contract tests for M4a Target Sampling end-to-end fusion."""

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


def _reference_prepare_scores(
    logits: torch.Tensor,
    slots: torch.Tensor,
    counts: torch.Tensor,
    bias: torch.Tensor,
    rep: torch.Tensor,
    freq: torch.Tensor,
    pres: torch.Tensor,
    temp: torch.Tensor,
    candidates: torch.Tensor | None,
    *,
    sanitize: bool = True,
) -> torch.Tensor:
    work = logits.clone()
    if sanitize:
        torch.nan_to_num_(work, nan=-1e30, posinf=1e30, neginf=-1e30)
    scores = work.float()
    bs = slots.numel()
    width = candidates.shape[1] if candidates is not None else 1
    vocab = logits.shape[1]
    for req in range(bs):
        slot = int(slots[req])
        c = counts[slot].clone()
        for step in range(width):
            if candidates is not None and step > 0:
                tok = int(candidates[req, step])
                if 0 <= tok < vocab:
                    c[tok] += 1
            row = req * width + step
            seen = c > 0
            scale = torch.where(seen, rep[slot].float(), 1.0)
            adj = torch.where(scores[row] > 0, scores[row] / scale, scores[row] * scale)
            adj = adj - freq[slot].float() * c.float() - pres[slot].float() * seen.float()
            scores[row] = torch.where(
                torch.isneginf(work[row].float()),
                -torch.inf,
                adj + bias[slot].float(),
            )
            scores[row] = scores[row] / temp[slot]
    return scores


def _reference_min_p(probs: torch.Tensor, min_ps: torch.Tensor) -> torch.Tensor:
    threshold = probs.amax(dim=-1, keepdim=True) * min_ps[:, None]
    retained = probs.double() * (probs >= threshold)
    denom = retained.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    return (retained / denom).float()


def _reference_chain(
    probs: torch.Tensor,
    candidates: torch.Tensor,
    coins: torch.Tensor,
    final_coins: torch.Tensor,
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs, width, vocab = probs.shape
    predicts = torch.full((bs * width,), -7, dtype=torch.int32)
    indices = torch.full((bs, width), -1, dtype=torch.int32)
    lengths = torch.zeros((bs,), dtype=torch.int32)
    for row in range(bs):
        base = row * width
        indices[row, 0] = base
        accepted = 0
        rejected = -1
        for pos in range(width - 1):
            tok = int(candidates[row, pos + 1])
            in_vocab = 0 <= tok < vocab
            prob = float(probs[row, pos, tok]) if in_vocab else 0.0
            keep = in_vocab and (
                prob >= threshold_single or float(coins[row, pos]) <= prob / threshold_acc
            )
            if not keep:
                rejected = tok
                break
            predicts[base + pos] = tok
            indices[row, pos + 1] = base + pos + 1
            accepted += 1
        lengths[row] = accepted
        p = probs[row, accepted].double().clone()
        if 0 <= rejected < vocab:
            p[rejected] = 0.0
        target = float(final_coins[row]) * float(p.sum())
        hits = (p.cumsum(0) > target).nonzero()
        predicts[base + accepted] = int(hits[0]) if hits.numel() else vocab - 1
    return predicts, indices, lengths


def test_nan_guard_deferred_hook_and_disabled_semantics_cpu():
    guard = NanGuard.create(True, max_bs=4, device="cpu")
    logits = torch.zeros((4, 16), dtype=torch.bfloat16)
    logits[2, 5] = float("nan")
    logits[3, 7] = float("-inf")
    out = LogitsProcessorOutput(next_token_logits=logits)
    ctx = _decode_ctx(bs=2, width=2)

    # Without deferred opt-in (e.g. direct callers / non-AscendFull), audit runs eagerly.
    guard.audit_logits(out, ctx)
    assert NanGuard.consume_deferred_logits_audit(out) is None
    assert guard.flags.tolist() == [0, 1, 0, 0]
    assert torch.isfinite(logits).all()

    # Disabled guard remains completely inert.
    disabled = NanGuard.create(False, max_bs=4, device="cpu")
    disabled.enable_deferred_logits_audit(True)
    bad = torch.full((2, 8), float("nan"), dtype=torch.bfloat16)
    out_dis = LogitsProcessorOutput(next_token_logits=bad)
    disabled.audit_logits(out_dis, _decode_ctx(bs=1, width=2))
    assert NanGuard.consume_deferred_logits_audit(out_dis) is None
    assert disabled.flags_cpu is None
    assert torch.isnan(bad).all()


def test_nan_guard_create_auto_detects_executor_sampling_backend_cpu():
    class _FakeExecutor:
        def __init__(self, backend):
            self.sampling_backend = backend
            self.guard = NanGuard.create(True, 4, "cpu")

    exec_deferred = _FakeExecutor(SimpleNamespace(_SUPPORTS_DEFERRED_NAN_AUDIT=True))
    assert exec_deferred.guard._supports_deferred_logits_audit is True

    exec_eager = _FakeExecutor(SimpleNamespace(_SUPPORTS_DEFERRED_NAN_AUDIT=False))
    assert exec_eager.guard._supports_deferred_logits_audit is False


def test_bf16_sanitize_constant_matches_nan_to_num_cpu():
    bf16_sanitized = torch.tensor([float("nan"), float("inf"), float("-inf")], dtype=torch.bfloat16)
    torch.nan_to_num_(bf16_sanitized, nan=-1e30, posinf=1e30, neginf=-1e30)
    widened_bits = bf16_sanitized.float().view(torch.int32).tolist()
    assert widened_bits == [
        int.from_bytes(bytes.fromhex("f14a0000"), "big", signed=True),
        int.from_bytes(bytes.fromhex("714a0000"), "big", signed=True),
        int.from_bytes(bytes.fromhex("f14a0000"), "big", signed=True),
    ]


def test_reference_cutoff_fp32_and_rejected_residual_and_nan_chain_cpu():
    # cutoff_fp32: 6.0f * float32(1/3) == 2.0f keeps index 1 (FP64 would wrongly drop it).
    p = _reference_min_p(
        torch.tensor([[0.0, 2.0, 6.0, 1.0]], dtype=torch.float32),
        torch.tensor([1 / 3], dtype=torch.float32),
    )
    assert p.tolist() == [[0.0, 0.25, 0.75, 0.0]]
    p_drop = _reference_min_p(
        torch.tensor([[0.0, 2.0, 6.0, 1.0]], dtype=torch.float32),
        torch.tensor([torch.nextafter(torch.tensor(1 / 3, dtype=torch.float32), torch.tensor(1.0)).item()], dtype=torch.float32),
    )
    assert p_drop.tolist() == [[0.0, 0.0, 1.0, 0.0]]

    # rejected_residual: token 0 rejected, residual keeps 2^-29 at token 1.
    probs = torch.zeros((1, 2, 1025), dtype=torch.float32)
    probs[0, 0, 0] = 1 - 2**-16
    probs[0, 0, 1] = 2**-29
    probs[0, 0, 1024] = 2**-16
    probs[0, 1, 0] = 1.0
    predicts, indices, lengths = _reference_chain(
        probs,
        torch.tensor([[0, 0]], dtype=torch.int32),
        torch.tensor([[0.99999, 0.5]], dtype=torch.float32),
        torch.tensor([1e-5], dtype=torch.float32),
    )
    assert lengths.tolist() == [0]
    assert predicts[0].item() == 1
    assert indices[0].tolist() == [0, -1]

    # NaN probability must be rejected even with tiny coin.
    nan_probs = torch.zeros((1, 2, 4), dtype=torch.float32)
    nan_probs[0, 0, 1] = float("nan")
    nan_probs[0, 0, 2] = 1.0
    predicts_n, _, lengths_n = _reference_chain(
        nan_probs,
        torch.tensor([[0, 1]], dtype=torch.int32),
        torch.tensor([[1e-6, 0.5]], dtype=torch.float32),
        torch.tensor([0.5], dtype=torch.float32),
    )
    assert lengths_n.tolist() == [0]
    assert predicts_n[0].item() == 2


@pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
@pytest.mark.parametrize("bs", [1, 2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_npu_prepare_sampling_scores_audited_bitwise_parity(bs, dtype):
    import flash_ops  # noqa: F401

    device = torch.device("npu")
    width = 8
    vocab = 163840 if bs == 4 else 2053
    pool_rows = bs + 2
    g = torch.Generator(device="cpu").manual_seed(17 + bs)

    logits_cpu = (torch.randint(-32, 33, (bs * width, vocab), generator=g).to(dtype)) / 4
    logits_cpu[0, 5] = float("nan")
    logits_cpu[width - 1, vocab - 1] = float("inf")
    if bs > 1:
        logits_cpu[width, 3] = float("-inf")
    slots_cpu = torch.arange(1, bs + 1, dtype=torch.int32)
    counts_cpu = torch.randint(0, 4, (pool_rows, vocab), generator=g, dtype=torch.int32)
    bias_cpu = (torch.randint(-4, 5, (pool_rows, vocab), generator=g).to(torch.bfloat16)) / 8
    rep_cpu = torch.tensor([1.0 if i % 2 == 0 else 1.25 for i in range(pool_rows)], dtype=torch.bfloat16)
    freq_cpu = torch.tensor([0.0 if i % 2 == 0 else 0.25 for i in range(pool_rows)], dtype=torch.bfloat16)
    pres_cpu = torch.tensor([0.0 if i % 2 == 0 else 0.5 for i in range(pool_rows)], dtype=torch.bfloat16)
    temp_cpu = torch.tensor([1.0 if i % 2 == 0 else 0.7 for i in range(pool_rows)], dtype=torch.float32)
    candidates_cpu = torch.randint(0, vocab, (bs, width), generator=g, dtype=torch.int32)

    ref_logits = logits_cpu.clone()
    torch.nan_to_num_(ref_logits, nan=-1e30, posinf=1e30, neginf=-1e30)
    ref_scores = torch.ops.custom.npu_prepare_sampling_scores(
        ref_logits.to(device),
        slots_cpu.to(device),
        counts_cpu.to(device),
        bias_cpu.to(device),
        rep_cpu.to(device),
        freq_cpu.to(device),
        pres_cpu.to(device),
        temp_cpu.to(device),
        candidates_cpu.to(device),
    )

    logits_npu = logits_cpu.to(device)
    nan_flags = torch.zeros((bs + 2,), dtype=torch.int32, device=device)
    out = torch.empty((bs * width, vocab), dtype=torch.float32, device=device)
    torch.ops.custom.npu_prepare_sampling_scores_audited(
        logits_npu,
        slots_cpu.to(device),
        counts_cpu.to(device),
        bias_cpu.to(device),
        rep_cpu.to(device),
        freq_cpu.to(device),
        pres_cpu.to(device),
        temp_cpu.to(device),
        candidates_cpu.to(device),
        nan_flags,
        out,
        True,
        True,
        True,
    )
    assert nan_flags[:bs].cpu().tolist() == [1] + [0] * (bs - 1)
    assert torch.equal(
        logits_npu.cpu().view(torch.int16 if dtype == torch.bfloat16 else torch.int32),
        ref_logits.view(torch.int16 if dtype == torch.bfloat16 else torch.int32),
    )
    assert torch.equal(out.cpu().view(torch.int32), ref_scores.cpu().view(torch.int32))
    cpu_ref = _reference_prepare_scores(
        logits_cpu,
        slots_cpu,
        counts_cpu,
        bias_cpu,
        rep_cpu,
        freq_cpu,
        pres_cpu,
        temp_cpu,
        candidates_cpu,
        sanitize=True,
    )
    torch.testing.assert_close(out.cpu(), cpu_ref, rtol=1e-6, atol=1e-6)
    # Requests mapped to slots with exact power-of-two/unit penalties & temperature (even slots) match 0-bit.
    for req_idx in range(bs):
        if int(slots_cpu[req_idx].item()) % 2 == 0:
            row_slice = slice(req_idx * width, (req_idx + 1) * width)
            assert torch.equal(
                out[row_slice].cpu().view(torch.int32),
                cpu_ref[row_slice].view(torch.int32),
            )


@pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
def test_npu_post_topk_regressions_and_nan_rejection():
    import flash_ops  # noqa: F401

    device = torch.device("npu")

    # 1. cutoff_fp32: FP32 threshold keeps index 1 -> [0.0, 0.25, 0.75, 0.0].
    p_min = torch.ops.custom.npu_post_topk_min_p(
        torch.tensor([[0.0, 2.0, 6.0, 1.0]], dtype=torch.float32, device=device),
        torch.tensor([1 / 3], dtype=torch.float32, device=device),
    )
    assert torch.equal(p_min.cpu(), torch.tensor([[0.0, 0.25, 0.75, 0.0]], dtype=torch.float32))
    p_min_drop = torch.ops.custom.npu_post_topk_min_p(
        torch.tensor([[0.0, 2.0, 6.0, 1.0]], dtype=torch.float32, device=device),
        torch.tensor(
            [torch.nextafter(torch.tensor(1 / 3, dtype=torch.float32), torch.tensor(1.0)).item()],
            dtype=torch.float32,
            device=device,
        ),
    )
    assert torch.equal(p_min_drop.cpu(), torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float32))

    # 2. rejected_residual
    probs = torch.zeros((1, 2, 1025), dtype=torch.float32, device=device)
    probs[0, 0, 0] = 1 - 2**-16
    probs[0, 0, 1] = 2**-29
    probs[0, 0, 1024] = 2**-16
    probs[0, 1, 0] = 1.0
    predicts = torch.full((2,), -7, dtype=torch.int32, device=device)
    indices = torch.full((1, 2), -1, dtype=torch.int32, device=device)
    lengths = torch.full((1,), -7, dtype=torch.int32, device=device)
    torch.ops.custom.npu_post_topk_chain(
        predicts,
        indices,
        lengths,
        torch.tensor([[0, 0]], dtype=torch.int32, device=device),
        torch.tensor([[0.99999, 0.5]], dtype=torch.float32, device=device),
        torch.tensor([1e-5], dtype=torch.float32, device=device),
        probs,
        1.0,
        1.0,
    )
    assert lengths.cpu().tolist() == [0]
    assert predicts[0].cpu().item() == 1
    assert indices.cpu().tolist() == [[0, -1]]

    # 3. NaN probability rejection & non-multiple-of-8 width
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
            pr,
            ix,
            ln,
            cand,
            torch.full((2, width), 1e-6, dtype=torch.float32, device=device),
            torch.full((2,), 0.5, dtype=torch.float32, device=device),
            p_nan,
            1.0,
            1.0,
        )
        assert ln.cpu().tolist() == [0, 0]
        assert pr.view(2, width)[:, 0].cpu().tolist() == [3, 3]


@pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
@pytest.mark.parametrize("enable_logprobs", [False, True])
@pytest.mark.parametrize("dp_sharded", [False, True])
def test_npu_end_to_end_deferred_audit_graph_and_oov(enable_logprobs, dp_sharded):
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.dp_sampling_config import (
        DpSamplingRuntimeConfig,
        DpSamplingTopology,
    )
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
    logits[9, 13] = float("nan")  # request 1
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

    # Capture graph without consuming deferred audit outside backend.verify.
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
    expected_flags = [0, 0, 0, 0] if dp_sharded else [0, 1, 0, 0]
    assert guard.flags[:bs].cpu().tolist() == expected_flags
    assert g_lengths.cpu().tolist() == [width] * bs
    assert g_tokens.view(bs, width)[:, 0].cpu().tolist() == [7] * bs
    if enable_logprobs:
        assert torch.isfinite(out.next_token_logprobs.cpu()).all()
    # OOV backstop still catches out-of-vocab tokens even when DP-sharded.
    g_tokens[2 * width + 3] = vocab + 5
    guard.merge_oov(g_tokens, ctx, vocab)
    assert guard.flags[2].cpu().item() == 1
