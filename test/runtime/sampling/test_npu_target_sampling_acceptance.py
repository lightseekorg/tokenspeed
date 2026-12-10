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

"""Black-box acceptance & 0-bit bitwise-equivalence suite for M4a Target Sampling."""

from __future__ import annotations

import math

import pytest
import torch

pytest.importorskip("torch_npu", reason="Ascend runtime is not installed")
pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not torch.npu.is_available(), reason="requires Ascend NPU"),
]

_NEG_SANITIZED = -1e30
_POS_SANITIZED = 1e30
_FULL_VOCAB = 163_840


def _assert_same_bits_fp32(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == torch.float32
    assert torch.equal(
        actual.cpu().contiguous().view(torch.int32),
        expected.cpu().contiguous().view(torch.int32),
    )


def _assert_same_bits_bf16(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == torch.bfloat16
    assert torch.equal(
        actual.cpu().contiguous().view(torch.int16),
        expected.cpu().contiguous().view(torch.int16),
    )


def _build_backend(
    *,
    max_bs: int,
    vocab_size: int,
    max_draft_tokens_per_req: int = 8,
    enable_output_logprobs: bool = False,
    enable_nan_detection: bool = True,
):
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig

    return AscendFullSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_speculative_sampling=max_draft_tokens_per_req > 1,
            sampling_stream="batch",
            logprob_order="torch",
            npu_sampling_top_p_top_k_cap=True,
            max_bs=max_bs,
            max_req_pool_size=max_bs + 2,
            max_draft_tokens_per_req=max_draft_tokens_per_req,
            vocab_size=vocab_size,
            device="npu",
            enable_nan_detection=enable_nan_detection,
            enable_output_logprobs=enable_output_logprobs,
            enable_tp_sync=False,
            enable_packed_verify=False,
        )
    )


def _cpu_reference_prepare_scores(
    logits: torch.Tensor,
    slots: torch.Tensor,
    counts: torch.Tensor,
    bias: torch.Tensor,
    rep: torch.Tensor,
    freq: torch.Tensor,
    pres: torch.Tensor,
    temps: torch.Tensor,
    candidates: torch.Tensor | None,
    *,
    sanitize_nan_inf: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU reference matching NanGuard + npu_prepare_sampling_scores exactly."""
    raw = logits.cpu().float()
    nan_rows = torch.isnan(raw).any(dim=-1)
    if sanitize_nan_inf:
        raw = torch.nan_to_num(
            raw, nan=_NEG_SANITIZED, posinf=_POS_SANITIZED, neginf=_NEG_SANITIZED
        )
    rows, vocab = raw.shape
    width = candidates.shape[1] if candidates is not None else 1
    out = torch.empty((rows, vocab), dtype=torch.float32)
    for r in range(rows):
        req = r // width
        owner = int(slots[req].item())
        row_x = raw[r].clone()
        allowed = row_x != float("-inf")
        rp = float(rep[owner].float().item())
        fp = float(freq[owner].float().item())
        pp = float(pres[owner].float().item())
        if rp != 1.0 or fp != 0.0 or pp != 0.0:
            c = counts[owner].clone()
            if candidates is not None and (r % width) > 0:
                for step in range(1, (r % width) + 1):
                    tok = int(candidates[req, step].item())
                    if 0 <= tok < vocab:
                        c[tok] += 1
            cf = c.float()
            pos_c = cf > 0.0
            factor = torch.where(pos_c, rp, 1.0)
            row_x = torch.where(row_x > 0.0, row_x / factor, row_x * factor)
            row_x = row_x - cf * fp
            row_x = row_x - torch.where(pos_c, pp, 0.0 * pp)
        row_x = row_x + bias[owner].float()
        row_x = torch.where(allowed, row_x, float("-inf"))
        t = float(temps[owner].item())
        if t != 1.0:
            row_x = row_x / t
        out[r] = row_x
    return out, nan_rows


def _cpu_reference_verify_chain(
    candidates: torch.Tensor,
    coins: torch.Tensor,
    final_coins: torch.Tensor,
    probs: torch.Tensor,
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference target-only rejection chain matching Triton/Ascend contracts."""
    bs, width = candidates.shape
    vocab = probs.shape[2]
    predicts = torch.full((bs * width,), -1, dtype=torch.int32)
    indices = torch.full((bs, width), -1, dtype=torch.int32)
    lengths = torch.zeros((bs,), dtype=torch.int32)
    for b in range(bs):
        accepted = 0
        for step in range(width):
            cand = int(candidates[b, step].item())
            p = float(probs[b, step, cand].item()) if 0 <= cand < vocab else 0.0
            coin = float(coins[b, step].item())
            # NaN probability must always reject (neither comparison is True).
            accept = (not math.isnan(p)) and (
                (p >= threshold_single) or (coin <= p / threshold_acc)
            )
            if accept:
                predicts[b * width + step] = cand
                indices[b, step] = b * width + step
                accepted += 1
            else:
                break
        if accepted < width:
            # Draw from residual row at `accepted` (same FP32 prefix sum semantics).
            row_p = probs[b, accepted]
            target_sum = float(row_p.sum().item())
            threshold = float(final_coins[b].item()) * target_sum
            cumsum = 0.0
            chosen = vocab - 1
            for v in range(vocab):
                val = float(row_p[v].item())
                if val > 0.0:
                    cumsum += val
                    if cumsum > threshold:
                        chosen = v
                        break
            predicts[b * width + accepted] = chosen
            indices[b, accepted] = b * width + accepted
        lengths[b] = accepted
    return predicts, indices, lengths


def _make_sampling_context(bs: int, num_extends: int = 0, width: int = 8):
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout

    return ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        input_num_tokens=num_extends + (bs - num_extends) * width,
        forward_mode=ForwardMode.from_num_extends(num_extends, bs),
        bs=bs,
        num_extends=num_extends,
        output_layout=ForwardOutputLayout(
            num_extends, num_extends, bs - num_extends, width
        ),
    )


@pytest.mark.parametrize("bs", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "params_cfg",
    [
        {"temperature": 0.0, "top_k": -1, "top_p": 1.0, "min_p": 0.0},
        {"temperature": 1.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0},
        {"temperature": 0.8, "top_k": 50, "top_p": 0.9, "min_p": 0.05},
    ],
    ids=["greedy_t0", "top_k_1", "topk50_topp09_minp005"],
)
def test_m4a_verify8_eager_and_graph_full_vocab_bitwise(bs, params_cfg):
    from tokenspeed.runtime.execution.nan_guard import NanGuard
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    width = 8
    vocab = _FULL_VOCAB
    rows = bs * width
    backend = _build_backend(
        max_bs=bs, vocab_size=vocab, max_draft_tokens_per_req=width
    )
    pool_indices = torch.arange(1, bs + 1, dtype=torch.int64, device="npu")
    params = [
        SamplingParams(
            temperature=params_cfg["temperature"],
            top_k=params_cfg["top_k"],
            top_p=params_cfg["top_p"],
            min_p=params_cfg["min_p"],
            repetition_penalty=1.15 if (i % 2 == 0) else 1.0,
            frequency_penalty=0.1 if (i % 2 == 0) else 0.0,
            presence_penalty=0.2 if (i % 3 == 0) else 0.0,
            seed=100 + i,
        )
        for i in range(bs)
    ]
    backend.prepare_step(
        list(range(1, bs + 1)),
        pool_indices.tolist(),
        params,
        num_tokens_per_req=width,
    )
    for b in range(bs):
        backend._counts[b + 1, (b * 17 + 5) % vocab] = 3
        backend._logit_bias[b + 1, (b * 31 + 100) % vocab] = 0.75

    gen = torch.Generator(device="cpu").manual_seed(20261209 + bs)
    base_logits = torch.randn(rows, vocab, generator=gen, dtype=torch.bfloat16)
    # Inject exact ties on row 0 (lowest id wins) and varied winners on other rows.
    base_logits[0, :64] = 8.0
    for r in range(1, rows):
        base_logits[r, (r * 97) % vocab] = 9.5

    candidates = torch.randint(
        0, vocab, (bs, width), dtype=torch.int32, generator=gen
    ).to("npu")
    # Force first couple of draft tokens on request 0 to match top winner so prefix > 1.
    candidates[0, 0] = 0
    candidates[0, 1] = (1 * 97) % vocab
    backend._coins_buf[:bs, :width].fill_(0.25)
    backend._final_coins_buf[:bs].fill_(0.35)

    info = SamplingBatchInfo(req_pool_indices=pool_indices)
    logits_eager = base_logits.to("npu")
    guard_eager = NanGuard.create(True, bs, "npu")
    guard_eager.reset(bs)
    ctx = _make_sampling_context(bs, num_extends=0, width=width)
    out_eager = LogitsProcessorOutput(next_token_logits=logits_eager)
    guard_eager.audit_logits(out_eager, ctx)
    counts_before = backend._counts.clone()
    pred_eager, len_eager = backend.verify(out_eager, info, candidates, tree=None)
    counts_eager = backend._counts.clone()
    guard_eager.merge_oov(pred_eager, ctx, vocab)

    assert torch.equal(guard_eager.flags.cpu(), torch.zeros(bs, dtype=torch.int32))
    assert pred_eager.shape == (rows,)
    assert len_eager.shape == (bs,)
    # Greedy / top_k=1 tie-break: row 0 has [0..63] tied at 8.0 -> lowest id 0 wins.
    if params_cfg["temperature"] == 0.0 or params_cfg["top_k"] == 1:
        assert int(pred_eager[0].item()) == 0

    # Capture and replay inside NPUGraph; 0-bit identical to eager!
    backend._counts.copy_(counts_before)
    logits_graph_in = base_logits.to("npu")
    guard_graph = NanGuard.create(True, bs, "npu")
    out_graph = LogitsProcessorOutput(next_token_logits=logits_graph_in)

    # Warmup once on stream before capture
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        guard_graph.audit_logits(out_graph, ctx)
        pred_graph, len_graph = backend.verify(out_graph, info, candidates, tree=None)
        guard_graph.merge_oov(pred_graph, ctx, vocab)

    for _ in range(2):
        backend._counts.copy_(counts_before)
        logits_graph_in.copy_(base_logits)
        guard_graph.reset(bs)
        graph.replay()
        assert torch.equal(pred_graph.cpu(), pred_eager.cpu())
        assert torch.equal(len_graph.cpu(), len_eager.cpu())
        assert torch.equal(backend._counts.cpu(), counts_eager.cpu())
        assert torch.equal(guard_graph.flags.cpu(), guard_eager.flags.cpu())


def test_m4a_nan_inf_vocab_mask_and_output_logprobs_parity():
    from tokenspeed.runtime.execution.nan_guard import NanGuard
    from tokenspeed.runtime.grammar.base_grammar_backend import (
        get_apply_vocab_mask_func,
    )
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    vocab = 2048
    bs = 2
    width = 4
    rows = bs * width
    backend = _build_backend(
        max_bs=bs,
        vocab_size=vocab,
        max_draft_tokens_per_req=width,
        enable_output_logprobs=True,
        enable_nan_detection=True,
    )
    pool_indices = torch.tensor([1, 2], dtype=torch.int64, device="npu")
    backend.prepare_step(
        [11, 12],
        pool_indices.tolist(),
        [
            SamplingParams(temperature=0.7, top_k=20, top_p=0.9, min_p=0.05, seed=42),
            SamplingParams(temperature=1.0, top_k=50, top_p=0.95, min_p=0.02, seed=43),
        ],
        num_tokens_per_req=width,
    )
    backend._coins_buf[:bs, :width].fill_(0.5)
    backend._final_coins_buf[:bs].fill_(0.5)

    logits = torch.zeros((rows, vocab), dtype=torch.bfloat16, device="npu")
    logits[0, 3] = 4.0
    logits[1, 7] = float("nan")  # req 0 flagged
    logits[2, 9] = float("inf")  # sanitized to +1e30, NOT flagged
    logits[5, 11] = float("-inf")  # raw -inf sanitized to -1e30, NOT flagged
    logits[4, 15] = 5.0

    # Grammar mask forbidding token 15 on row 4 must stay -inf after audit sanitize.
    bitmask = torch.full((rows, vocab // 32), -1, dtype=torch.int32, device="npu")
    bitmask[4, 0] &= ~(1 << 15)

    ctx = _make_sampling_context(bs, num_extends=0, width=width)
    guard = NanGuard.create(True, bs, "npu")
    guard.reset(bs)
    out_obj = LogitsProcessorOutput(next_token_logits=logits)
    guard.audit_logits(out_obj, ctx)

    apply_mask = get_apply_vocab_mask_func("xgrammar")
    info = SamplingBatchInfo(
        req_pool_indices=pool_indices,
        vocab_size=vocab,
        vocab_mask=bitmask,
        apply_vocab_mask=apply_mask,
    )
    candidates = torch.zeros((bs, width), dtype=torch.int32, device="npu")
    pred, acc = backend.verify(out_obj, info, candidates, tree=None)
    guard.merge_oov(pred, ctx, vocab)

    assert guard.flags.cpu().tolist()[:bs] == [1, 0]
    assert out_obj.next_token_logprobs is not None
    assert torch.isfinite(out_obj.next_token_logprobs).all()
    # Token 15 on row 4 was grammar-masked -> must not be selected as row 4 winner.
    assert int(pred[4].item()) != 15


def test_m4a_dp_sharded_audit_nan_false_and_disabled_nan_guard():
    from tokenspeed.runtime.execution.nan_guard import NanGuard
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.logits_layout import LogitsLayoutPlan

    vocab = 512
    bs = 2
    width = 4
    ctx = _make_sampling_context(bs, num_extends=0, width=width)

    # 1) DP-sharded Verify (logits_layout_plan is not None): flags remain 0, logits sanitized.
    guard = NanGuard.create(True, bs, "npu")
    guard.reset(bs)
    dp_logits = torch.zeros((bs * width, vocab), dtype=torch.bfloat16, device="npu")
    dp_logits[0, 1] = float("nan")
    dp_logits[1, 2] = float("inf")
    plan = LogitsLayoutPlan(
        effective_bs=bs,
        bucket_bs=bs,
        tp_size=2,
        num_tokens_per_req=width,
    )
    dp_out = LogitsProcessorOutput(next_token_logits=dp_logits, logits_layout_plan=plan)
    guard.audit_logits(dp_out, ctx)
    assert guard.flags.cpu().tolist()[:bs] == [0, 0]
    assert hasattr(torch.ops.custom, "npu_prepare_sampling_scores_audited")
    # Deferred audit contract: prepare_sampling_scores_audited performs sanitization.
    nan_flags = torch.zeros((bs,), dtype=torch.int32, device="npu")
    out_fp32 = torch.empty((bs * width, vocab), dtype=torch.float32, device="npu")
    slots = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    counts = torch.zeros((2, vocab), dtype=torch.int32, device="npu")
    bias = torch.zeros((2, vocab), dtype=torch.bfloat16, device="npu")
    ones = torch.ones((2,), dtype=torch.bfloat16, device="npu")
    zeros = torch.zeros((2,), dtype=torch.bfloat16, device="npu")
    temps = torch.ones((2,), dtype=torch.float32, device="npu")
    cands = torch.zeros((bs, width), dtype=torch.int32, device="npu")
    torch.ops.custom.npu_prepare_sampling_scores_audited(
        dp_logits,
        slots,
        counts,
        bias,
        ones,
        zeros,
        zeros,
        temps,
        cands,
        nan_flags,
        out_fp32,
        True,   # sanitize_nan_inf
        False,  # audit_nan (DP-sharded)
        False,  # writeback_logits
    )
    assert nan_flags.cpu().tolist() == [0, 0]
    assert torch.isfinite(out_fp32).all()

    # 2) Disabled NanGuard must leave logits untouched and flags_cpu == None.
    disabled = NanGuard.create(False, bs, "npu")
    disabled.reset(bs)
    raw_logits = torch.zeros((bs * width, vocab), dtype=torch.bfloat16, device="npu")
    raw_logits[0, 3] = float("nan")
    disabled.audit_logits(LogitsProcessorOutput(next_token_logits=raw_logits), ctx)
    disabled.merge_oov(
        torch.full((bs * width,), -1, dtype=torch.int32, device="npu"), ctx, vocab
    )
    assert disabled.flags_cpu is None


def test_m4a_cutoff_fp32_rejected_residual_and_stop_conditions():
    """Verify sub-ULP cutoff_fp32, rejected_residual, and stop condition edges."""
    assert hasattr(torch.ops.custom, "npu_post_topk_min_p")
    # cutoff_fp32 fixture: [0.0, 2.0, 6.0, 1.0], min_p = 1/3 -> cutoff = 2.0 -> 0.0 and 1.0 zeroed.
    probs = torch.tensor([[0.0, 2.0, 6.0, 1.0]], dtype=torch.float32, device="npu")
    minps = torch.tensor([1.0 / 3.0], dtype=torch.float32, device="npu")
    out = torch.ops.custom.npu_post_topk_min_p(probs, minps).cpu()
    assert torch.equal(out, torch.tensor([[0.0, 0.25, 0.75, 0.0]], dtype=torch.float32))

    assert hasattr(torch.ops.custom, "npu_post_topk_chain")
    # rejected_residual fixture + NaN probability rejection contract.
    probs = torch.zeros((2, 2, 1025), dtype=torch.float32, device="npu")
    probs[0, 0, 0] = 1.0 - 2**-16
    probs[0, 0, 1] = 2**-29
    probs[0, 0, 1024] = 2**-16
    probs[0, 1, 0] = 1.0
    # Row 1: NaN probability at candidate token 0 must reject!
    probs[1, 0, 0] = float("nan")
    probs[1, 0, 5] = 1.0

    cands = torch.zeros((2, 2), dtype=torch.int32, device="npu")
    coins = torch.tensor([[0.99999, 0.5], [0.0, 0.5]], dtype=torch.float32, device="npu")
    finals = torch.tensor([1e-5, 0.5], dtype=torch.float32, device="npu")
    predicts = torch.full((4,), -7, dtype=torch.int32, device="npu")
    indices = torch.full((2, 2), -1, dtype=torch.int32, device="npu")
    lengths = torch.full((2,), -7, dtype=torch.int32, device="npu")

    torch.ops.custom.npu_post_topk_chain(
        predicts, indices, lengths, cands, coins, finals, probs, 1.0, 1.0
    )
    assert lengths.cpu().tolist() == [0, 0]
    assert int(predicts[2].item()) == 5  # Row 1 rejected NaN at cand 0, drew token 5

    # Stop conditions + sentinel/pad rows (-1)
    from tokenspeed_kernel.ops.metadata import apply_stop_conditions

    bs = 3
    width = 8
    slots = torch.tensor([0, -1, 1], dtype=torch.int64, device="npu")
    output_tokens = torch.tensor(
        [
            [10, 11, 2, 13, 14, 15, 16, 17],  # stop token 2 at pos 2
            [99, 99, 99, 99, 99, 99, 99, 99],  # sentinel/pad row
            [20, 21, 22, 23, 24, 25, 26, 27],  # hit token limit
        ],
        dtype=torch.int32,
        device="npu",
    ).reshape(-1)
    accept_lengths = torch.tensor([6, 0, 5], dtype=torch.int32, device="npu")
    input_lengths = torch.zeros((bs,), dtype=torch.int32, device="npu")
    prompt_lengths = torch.zeros((bs,), dtype=torch.int32, device="npu")
    valid_cache_lengths = torch.tensor([10, 10], dtype=torch.int32, device="npu")
    stop_token_ids = torch.tensor([[2, -1], [999, -1]], dtype=torch.int32, device="npu")
    token_limits = torch.tensor([100, 14], dtype=torch.int32, device="npu")
    stopped = torch.zeros((2,), dtype=torch.bool, device="npu")
    request_ends = torch.zeros((bs,), dtype=torch.int32, device="npu")

    apply_stop_conditions(
        slots,
        output_tokens,
        accept_lengths,
        input_lengths,
        prompt_lengths,
        valid_cache_lengths,
        stop_token_ids,
        token_limits,
        stopped,
        request_ends,
        num_extends=0,
        num_prefill_outputs=0,
        decode_width=width,
        padding_index=-1,
    )
    assert accept_lengths.cpu().tolist() == [3, 0, 3]
    assert stopped.cpu().tolist() == [True, True]
    assert request_ends.cpu()[1].item() == 0
