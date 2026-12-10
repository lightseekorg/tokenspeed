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


def test_prefill_sampling_state_incomplete_rows_flag_cpu():
    from tokenspeed.runtime.sampling.prefill import PrefillSamplingState

    weights = torch.ones((4,), dtype=torch.int32)
    state = PrefillSamplingState(weights)
    assert not state.has_incomplete_rows
    state.set_chunks([0, 4], [2, 4], [8, 8])
    state.prepare(capture=False)
    assert state.has_incomplete_rows
    assert weights[:2].tolist() == [0, 1]
    state.prepare(capture=True)
    assert not state.has_incomplete_rows
    assert weights[:2].tolist() == [1, 1]


@pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
@pytest.mark.parametrize("bs", [1, 4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_npu_prepare_sampling_scores_audited_bitwise_parity(bs, dtype):
    import flash_ops  # noqa: F401

    device = torch.device("npu")
    width, vocab = 8, 163840 if bs == 4 else 2053
    pool_rows = bs + 2
    g = torch.Generator(device="cpu").manual_seed(17 + bs)

    logits_cpu = (
        torch.randint(-32, 33, (bs * width, vocab), generator=g).to(dtype)
    ) / 4
    logits_cpu[0, 5] = float("nan")
    logits_cpu[width - 1, vocab - 1] = float("inf")
    if bs > 1:
        logits_cpu[width, 3] = float("-inf")
    slots = torch.arange(1, bs + 1, dtype=torch.int32, device=device)
    counts = torch.randint(0, 4, (pool_rows, vocab), generator=g, dtype=torch.int32).to(
        device
    )
    bias = (
        (torch.randint(-4, 5, (pool_rows, vocab), generator=g).to(torch.bfloat16)) / 8
    ).to(device)
    rep = torch.tensor(
        [1.0 if i % 2 == 0 else 1.25 for i in range(pool_rows)],
        dtype=torch.bfloat16,
        device=device,
    )
    freq = torch.tensor(
        [0.0 if i % 2 == 0 else 0.25 for i in range(pool_rows)],
        dtype=torch.bfloat16,
        device=device,
    )
    pres = torch.tensor(
        [0.0 if i % 2 == 0 else 0.5 for i in range(pool_rows)],
        dtype=torch.bfloat16,
        device=device,
    )
    temp = torch.tensor(
        [1.0 if i % 2 == 0 else 0.7 for i in range(pool_rows)],
        dtype=torch.float32,
        device=device,
    )
    candidates = torch.randint(
        0, vocab, (bs, width), generator=g, dtype=torch.int32
    ).to(device)

    ref_logits = logits_cpu.clone()
    torch.nan_to_num_(ref_logits, nan=-1e30, posinf=1e30, neginf=-1e30)
    ref_scores = torch.ops.custom.npu_prepare_sampling_scores(
        ref_logits.to(device), slots, counts, bias, rep, freq, pres, temp, candidates
    )

    logits_npu = logits_cpu.to(device)
    nan_flags = torch.zeros((bs + 2,), dtype=torch.int32, device=device)
    out = torch.empty((bs * width, vocab), dtype=torch.float32, device=device)
    torch.ops.custom.npu_prepare_sampling_scores_audited(
        logits_npu,
        slots,
        counts,
        bias,
        rep,
        freq,
        pres,
        temp,
        candidates,
        nan_flags,
        out,
        True,
        True,
        True,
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
    assert torch.equal(
        p_min.cpu(), torch.tensor([[0.0, 0.25, 0.75, 0.0]], dtype=torch.float32)
    )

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
        SamplingParams(
            temperature=0.7, top_k=32, top_p=0.95, frequency_penalty=0.3, seed=4
        ),
    ]
    backend.prepare_step([1, 2, 3, 4], [1, 2, 3, 4], params, num_tokens_per_req=width)
    pool_indices = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device="npu")
    candidates = torch.full((bs, width), 7, dtype=torch.int32, device="npu")
    logits = torch.randn((bs * width, vocab), dtype=torch.bfloat16, device="npu")
    logits[:, 7] = 20.0
    logits[9, 13] = float("nan")
    ctx = _decode_ctx(bs=bs, width=width)
    layout_plan = (
        SimpleNamespace(
            bucket_bs=bs, effective_bs=bs, tp_size=1, num_tokens_per_req=width
        )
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
    out = LogitsProcessorOutput(
        next_token_logits=logits_work, logits_layout_plan=layout_plan
    )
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
    assert guard.flags[:bs].cpu().tolist() == (
        [0, 0, 0, 0] if dp_sharded else [0, 1, 0, 0]
    )
    assert g_lengths.cpu().tolist() == [width] * bs
    assert g_tokens.view(bs, width)[:, 0].cpu().tolist() == [7] * bs
    if enable_logprobs:
        assert torch.isfinite(out.next_token_logprobs.cpu()).all()
    g_tokens[2 * width + 3] = vocab + 5
    guard.merge_oov(g_tokens, ctx, vocab)
    assert guard.flags[2].cpu().item() == 1


@pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
def test_npu_incomplete_chunked_prefill_skips_count_increment():
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    vocab = 1024
    backend = AscendFullSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_speculative_sampling=False,
            sampling_stream="batch",
            logprob_order="torch",
            max_bs=4,
            max_draft_tokens_per_req=1,
            max_req_pool_size=4,
            vocab_size=vocab,
            device="npu",
            enable_nan_detection=False,
            enable_output_logprobs=False,
            enable_tp_sync=False,
            enable_packed_verify=False,
        )
    )
    params = [
        SamplingParams(temperature=0.0, seed=1),
        SamplingParams(temperature=0.0, seed=2),
    ]
    backend.set_prefill_chunks([0, 4], [2, 4], [8, 8])
    backend.prepare_step([1, 2], [1, 2], params, num_tokens_per_req=1)
    logits = torch.full((2, vocab), -10.0, dtype=torch.bfloat16, device="npu")
    logits[0, 11] = 20.0
    logits[1, 17] = 20.0
    out = LogitsProcessorOutput(next_token_logits=logits)
    info = SamplingBatchInfo(
        req_pool_indices=torch.tensor([1, 2], dtype=torch.int64, device="npu")
    )
    sampled, _ = backend.sample(out, info)
    assert sampled.cpu().tolist() == [11, 17]
    # Row 0 (pool slot 1) is an incomplete chunked prefill; its count stays 0.
    assert backend._counts[1, 11].cpu().item() == 0
    assert backend._counts[2, 17].cpu().item() == 1


@pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
def test_npu_gather_expand_scalars_and_minp_chain_parity():
    from tokenspeed_kernel.ops.sampling.ascend import (
        SamplingWorkspace,
        chain_speculative_sampling_minp_target_only,
        chain_speculative_sampling_target_only,
        gather_and_expand_scalars,
        min_p_renorm_prob,
    )

    dev = torch.device("npu")
    idx = torch.tensor([3, 0, 5, 2], dtype=torch.int64, device=dev)
    temp = torch.randn((16,), dtype=torch.float32, device=dev)
    topk = torch.randint(1, 64, (16,), dtype=torch.int32, device=dev)
    topp = torch.rand((16,), dtype=torch.float32, device=dev)
    minp = torch.rand((16,), dtype=torch.float32, device=dev)
    seed = torch.randint(0, 10000, (16,), dtype=torch.int64, device=dev)
    offs = torch.randint(0, 500, (16,), dtype=torch.int32, device=dev)
    got = gather_and_expand_scalars(
        idx,
        temperature=temp,
        top_k=topk,
        top_p=topp,
        min_p=minp,
        seed=seed,
        offsets=offs,
        n=8,
    )
    assert torch.equal(got[0], temp.index_select(0, idx).repeat_interleave(8))
    assert torch.equal(got[1], topk.index_select(0, idx).repeat_interleave(8))
    assert torch.equal(got[2], topp.index_select(0, idx).repeat_interleave(8))
    assert torch.equal(got[3], minp.index_select(0, idx).repeat_interleave(8))
    assert torch.equal(got[4], seed.index_select(0, idx).repeat_interleave(8))
    assert torch.equal(
        got[5], offs.index_select(0, idx).repeat_interleave(8).to(torch.int64)
    )

    vocab, width, bs = 163840, 8, 4
    ws = SamplingWorkspace.create(max_rows=16, vocab_size=vocab, device=dev)
    torch.manual_seed(42)
    raw = torch.rand((bs, width, vocab), dtype=torch.float32, device=dev)
    raw = raw.masked_fill(raw < 0.9995, 0.0)
    raw[:, :, 10] = 0.6
    raw[:, :, 20] = 0.35
    raw[:, :, 30] = 0.05
    raw = raw / raw.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    minps = torch.full((bs * width,), 0.05, dtype=torch.float32, device=dev)
    cands = torch.full((bs, width), 10, dtype=torch.int32, device=dev)
    cands[:, 3:] = 999
    coins = torch.full((bs, width), 0.5, dtype=torch.float32, device=dev)
    fcoins = torch.rand((bs,), dtype=torch.float32, device=dev)

    p_ref = torch.empty((bs * width,), dtype=torch.int32, device=dev)
    i_ref = torch.full((bs, width), -1, dtype=torch.int32, device=dev)
    l_ref = torch.empty((bs,), dtype=torch.int32, device=dev)
    renorm = min_p_renorm_prob(raw.view(bs * width, vocab), minps).view(
        bs, width, vocab
    )
    chain_speculative_sampling_target_only(
        p_ref, i_ref, l_ref, cands, coins, fcoins, renorm, ws
    )

    p_got = torch.empty((bs * width,), dtype=torch.int32, device=dev)
    i_got = torch.full((bs, width), -1, dtype=torch.int32, device=dev)
    l_got = torch.empty((bs,), dtype=torch.int32, device=dev)
    chain_speculative_sampling_minp_target_only(
        p_got, i_got, l_got, cands, coins, fcoins, raw, minps, ws
    )
    torch.npu.synchronize()
    assert torch.equal(l_got, l_ref) and torch.equal(i_got, i_ref)
    for r in range(bs):
        n_out = int(l_ref[r].item()) + 1
        assert torch.equal(
            p_got[r * width : r * width + n_out], p_ref[r * width : r * width + n_out]
        )


def test_accumulate_fallbacks_fixed_shape_and_oov_safe(monkeypatch):
    if _HAS_NPU:
        from tokenspeed_kernel.ops.sampling.ascend import (
            accumulate_accepted_prefix_npu,
            accumulate_counts_single_npu,
        )

        dev = torch.device("npu")
        monkeypatch.setattr(
            torch.ops.custom, "npu_accumulate_accepted_prefix", None, raising=False
        )
        monkeypatch.setattr(
            torch.ops.custom, "npu_accumulate_counts_single", None, raising=False
        )
    else:
        pytest.skip("requires Ascend NPU")

    counts = torch.zeros((4, 16), dtype=torch.int32, device=dev)
    pool_indices = torch.tensor([1, 3], dtype=torch.int64, device=dev)
    predicts = torch.tensor(
        [2, 5, -1, 99, 7, 7, 15, 20], dtype=torch.int32, device=dev
    )
    accept_len = torch.tensor([3, 2], dtype=torch.int32, device=dev)
    single_pool = torch.tensor([0, 2, -1], dtype=torch.int64, device=dev)
    single_toks = torch.tensor([4, 99, 1], dtype=torch.int32, device=dev)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        accumulate_accepted_prefix_npu(counts, pool_indices, predicts, accept_len, 4)
        accumulate_counts_single_npu(counts, single_pool, single_toks)
    torch.npu.synchronize()
    counts.zero_()
    graph.replay()
    torch.npu.synchronize()

    expected = torch.zeros((4, 16), dtype=torch.int32)
    expected[1, 2] = 1
    expected[1, 5] = 1
    expected[3, 7] = 2
    expected[0, 4] = 1
    assert torch.equal(counts.cpu(), expected)


def test_nan_guard_cpu_merge_oov_avoids_ascend_sampling_import(monkeypatch):
    import sys

    from tokenspeed.runtime.execution.nan_guard import NanGuard

    monkeypatch.setitem(sys.modules, "tokenspeed_kernel.ops.sampling.ascend", None)
    guard = NanGuard.create(True, max_bs=4, device="cpu")
    guard.reset(2)
    ctx = _decode_ctx(bs=2, width=2)
    guard.merge_oov(torch.tensor([0, 3, -1, 2], dtype=torch.int32), ctx, vocab_size=8)
    assert guard.flags[:2].tolist() == [0, 1]


@pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
def test_ascend_full_verify_mega_sampling_2d_and_3d_parity(monkeypatch):
    from tokenspeed_kernel.ops.sampling.ascend import has_mega_verify_sampling

    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    if not has_mega_verify_sampling():
        pytest.skip("custom::npu_mega_verify_sampling not available in flash_ops")

    dev = torch.device("npu")
    bs, width, vocab = 4, 8, 250
    tp_size, shard = 4, 64  # tp_size * shard = 256 > vocab (padded tail)
    cfg = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        enable_speculative_sampling=False,
        sampling_stream="batch",
        logprob_order="torch",
        vocab_size=vocab,
        max_bs=bs,
        max_req_pool_size=8,
        max_draft_tokens_per_req=width,
        device="npu",
        enable_nan_detection=True,
        enable_tp_sync=False,
        enable_packed_verify=False,
    )

    def _build_backend() -> AscendFullSamplingBackend:
        b = AscendFullSamplingBackend(cfg)
        params = [
            SamplingParams(temperature=0.0),
            SamplingParams(
                temperature=0.0,
                repetition_penalty=1.2,
                frequency_penalty=0.1,
                presence_penalty=0.2,
            ),
            SamplingParams(temperature=0.0, logit_bias={7: 6.0, 249: -4.0}),
            SamplingParams(temperature=0.8, top_k=16, top_p=0.9, min_p=0.05, seed=99),
        ]
        b.prepare_step([1, 2, 3, 4], [1, 2, 3, 4], params, num_tokens_per_req=width)
        return b

    torch.manual_seed(123)
    padded_3d = torch.randn((bs * width, tp_size, shard), dtype=torch.bfloat16, device=dev)
    # Place a NaN in row 0 (req 0) and huge sentinel in padding columns >= vocab.
    padded_3d[0, 0, 1] = float("nan")
    padded_3d[:, 3, 58:] = 100.0
    view_3d = padded_3d.transpose(0, 1).contiguous().transpose(0, 1)
    logits_2d = view_3d.reshape(bs * width, tp_size * shard)[:, :vocab].contiguous()

    pool_idx = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=dev)
    cands = torch.randint(0, vocab, (bs, width), dtype=torch.int32, device=dev)
    info = SamplingBatchInfo(req_pool_indices=pool_idx, batch_row_offset=0)
    ctx = _decode_ctx(bs=bs, width=width)

    from tokenspeed.runtime.execution.nan_guard import NanGuard

    b_ref = _build_backend()
    b_mega_2d = _build_backend()
    b_mega_3d = _build_backend()
    assert b_mega_3d.supports_untransposed_logits

    g_ref = NanGuard.create(True, max_bs=bs, device=dev)
    g_ref.enable_deferred_logits_audit()
    g_ref.reset(bs)
    out_ref = LogitsProcessorOutput(next_token_logits=logits_2d.clone())
    g_ref.audit_logits(out_ref, ctx)
    monkeypatch.setattr(
        "tokenspeed.runtime.sampling.backends.ascend_full.has_mega_verify_sampling",
        lambda: False,
    )
    p_ref, l_ref = b_ref.verify(out_ref, info, cands, tree=None)

    monkeypatch.undo()
    g_2d = NanGuard.create(True, max_bs=bs, device=dev)
    g_2d.enable_deferred_logits_audit()
    g_2d.reset(bs)
    out_2d = LogitsProcessorOutput(next_token_logits=logits_2d.clone())
    g_2d.audit_logits(out_2d, ctx)
    p_2d, l_2d = b_mega_2d.verify(out_2d, info, cands, tree=None)

    g_3d = NanGuard.create(True, max_bs=bs, device=dev)
    g_3d.enable_deferred_logits_audit()
    g_3d.reset(bs)
    out_3d = LogitsProcessorOutput(
        next_token_logits=view_3d, untransposed_vocab_size=vocab
    )
    g_3d.audit_logits(out_3d, ctx)
    p_3d, l_3d = b_mega_3d.verify(out_3d, info, cands, tree=None)

    torch.npu.synchronize()
    assert torch.equal(l_2d.cpu(), l_ref.cpu())
    assert torch.equal(l_3d.cpu(), l_ref.cpu())
    assert torch.equal(g_2d.flags[:bs].cpu(), g_ref.flags[:bs].cpu())
    assert torch.equal(g_3d.flags[:bs].cpu(), g_ref.flags[:bs].cpu())
    assert g_3d.flags[0].item() == 1
    assert torch.equal(b_mega_2d._counts.cpu(), b_ref._counts.cpu())
    assert torch.equal(
        b_mega_3d._counts.cpu(), b_ref._counts.cpu()
    )
    for r in range(bs):
        n_out = int(l_ref[r].item())
        assert torch.equal(
            p_2d[r * width : r * width + n_out].cpu(),
            p_ref[r * width : r * width + n_out].cpu(),
        )
        assert torch.equal(
            p_3d[r * width : r * width + n_out].cpu(),
            p_ref[r * width : r * width + n_out].cpu(),
        )

    # Also verify NPUGraph capture/replay parity with zero-copy 3-D logits.
    b_graph = _build_backend()
    g_graph = NanGuard.create(True, max_bs=bs, device=dev)
    g_graph.enable_deferred_logits_audit()
    g_graph.reset(bs)
    g_out = LogitsProcessorOutput(
        next_token_logits=view_3d.clone(), untransposed_vocab_size=vocab
    )
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        g_graph.audit_logits(g_out, ctx)
        p_g, l_g = b_graph.verify(g_out, info, cands, tree=None)
    torch.npu.synchronize()
    b_graph._counts.zero_()
    g_graph.reset(bs)
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(l_g.cpu(), l_ref.cpu())
    assert torch.equal(g_graph.flags[:bs].cpu(), g_ref.flags[:bs].cpu())
    assert torch.equal(b_graph._counts.cpu(), b_ref._counts.cpu())
    for r in range(bs):
        n_out = int(l_ref[r].item())
        assert torch.equal(
            p_g[r * width : r * width + n_out].cpu(),
            p_ref[r * width : r * width + n_out].cpu(),
        )
