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

"""Tests for direct-from-logits fused small-K sampling and chain verification."""

from __future__ import annotations

from test.utils import assert_no_triton_compile

import pytest
import torch
from tokenspeed_kernel.ops.sampling import (
    FUSED_SMALL_K_MAX_K,
    fused_small_k_chain_verify,
    fused_small_k_sample,
)
from tokenspeed_kernel.ops.sampling.cuda import (
    chain_speculative_sampling_target_only,
    fused_topk_topp_available,
    fused_topk_topp_prepare,
    fused_topk_topp_renorm,
)
from tokenspeed_kernel.ops.sampling.flashinfer import softmax

TOP_K_DISABLED = 1 << 30
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _make_logits(
    rows: int, vocab: int, device: torch.device, seed: int, dtype: torch.dtype
) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn((rows, vocab), generator=g, device=device) * 2.5
    top_ids = torch.randint(0, vocab, (rows, 32), generator=g, device=device)
    boost = torch.linspace(16.0, 5.0, 32, device=device).unsqueeze(0).expand(rows, -1)
    logits.scatter_add_(1, top_ids, boost)
    return logits.to(dtype).contiguous()


def _baseline_verify(
    logits: torch.Tensor,
    temps: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    candidates: torch.Tensor,
    coins: torch.Tensor,
    final_coins: torch.Tensor,
    draft_probs: torch.Tensor,
    pool_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs, n = candidates.shape
    probs = softmax(logits, temperature=temps)
    tprobs = fused_topk_topp_renorm(probs, top_ks, top_ps, in_place_skip=False).reshape(
        bs, n, -1
    )
    pred = torch.zeros(bs * n, dtype=torch.int32, device=logits.device)
    acc_idx = torch.full((bs, n), -1, dtype=torch.int32, device=logits.device)
    acc_len = torch.zeros(bs, dtype=torch.int32, device=logits.device)
    chain_speculative_sampling_target_only(
        predicts=pred,
        accept_index=acc_idx,
        accept_token_num=acc_len,
        candidates=candidates,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=final_coins,
        target_probs=tprobs,
        draft_probs=draft_probs,
        threshold_single=1.0,
        threshold_acc=1.0,
        deterministic=True,
        use_draft_prob=True,
        draft_pool_indices=pool_idx,
        reject_draft_prob_threshold=1.01,
    )
    return pred, acc_idx, acc_len


@pytest.mark.skipif(
    not fused_topk_topp_available, reason="requires CUDA fused_topk_topp"
)
@pytest.mark.parametrize(
    "k_list,p_list,dtype",
    [
        ([20] * 8, [0.95] * 8, torch.bfloat16),
        ([1] * 8, [1.0] * 8, torch.bfloat16),
        (
            [1, 5, 20, 50, 128, 20, 1, 128],
            [1.0, 0.9, 0.95, 0.8, 0.95, 1.0, 0.95, 0.5],
            torch.bfloat16,
        ),
        (
            [20, TOP_K_DISABLED, TOP_K_DISABLED, 256, 1, 128, 5, TOP_K_DISABLED],
            [0.95, 0.95, 1.0, 0.9, 1.0, 0.95, 0.8, 0.7],
            torch.bfloat16,
        ),
        ([20] * 4, [0.95] * 4, torch.float16),
        ([20] * 4, [0.95] * 4, torch.float32),
    ],
)
def test_fused_small_k_chain_verify_matches_baseline(k_list, p_list, dtype):
    device = torch.device("cuda")
    fused_topk_topp_prepare(device)
    vocab = 32768
    bs, n = len(k_list), 4
    logits = _make_logits(bs * n, vocab, device, seed=101, dtype=dtype)
    # Explicit tie at top-1, grammar mask, and extreme values.
    logits[0, 100] = 25.0
    logits[0, 200] = 25.0
    logits[4:8, :2048] = -float("inf")
    temps = torch.full((bs * n,), 0.7, dtype=torch.float32, device=device)
    top_ks = torch.tensor(k_list, dtype=torch.int32, device=device).repeat_interleave(n)
    top_ps = torch.tensor(p_list, dtype=torch.float32, device=device).repeat_interleave(
        n
    )

    g = torch.Generator(device=device).manual_seed(202)
    pool_size = bs + 4
    draft_probs = torch.zeros((pool_size, n, vocab), dtype=torch.float32, device=device)
    pool_idx = torch.arange(2, 2 + bs, dtype=torch.int32, device=device)
    candidates = torch.zeros((bs, n), dtype=torch.int32, device=device)
    topv, topi = torch.topk(logits.float().view(bs, n, vocab), 16, dim=-1)
    for b in range(bs):
        s = int(pool_idx[b].item())
        for step in range(n - 1):
            dp = torch.softmax(topv[b, step] / 0.7, dim=-1)
            draft_probs[s, step, topi[b, step]] = dp
            candidates[b, step + 1] = topi[b, step, 0 if (b + step) % 2 == 0 else 5]
    # Sentinel draft probability row (> reject_thresh) on last request step 0.
    draft_probs[int(pool_idx[-1].item()), 0, :] = 2.0

    coins = torch.rand((bs, n), generator=g, device=device).clamp(1e-6, 1 - 1e-6)
    final_coins = torch.rand((bs,), generator=g, device=device).clamp(1e-6, 1 - 1e-6)
    # Force one all-accept (bonus) and one immediate first-reject.
    coins[0, :] = 1e-6
    coins[1, 0] = 0.999999

    ref_pred, ref_idx, ref_len = _baseline_verify(
        logits,
        temps,
        top_ks,
        top_ps,
        candidates,
        coins,
        final_coins,
        draft_probs,
        pool_idx,
    )
    got_pred = torch.zeros(bs * n, dtype=torch.int32, device=device)
    got_idx = torch.full((bs, n), -1, dtype=torch.int32, device=device)
    got_len = torch.zeros(bs, dtype=torch.int32, device=device)
    fused_small_k_chain_verify(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        candidates=candidates,
        coins=coins,
        final_coins=final_coins,
        draft_probs=draft_probs,
        draft_pool_indices=pool_idx,
        predicts=got_pred,
        accept_index=got_idx,
        accept_token_num=got_len,
        max_k=FUSED_SMALL_K_MAX_K,
        reject_draft_prob_threshold=1.01,
        seed_unscored_argmax=False,
        greedy_raw_logit_argmax=False,
        enable_pdl=False,
        draft_q=None,
        draft_q_ids=None,
        draft_q_slot=None,
        draft_q_pos=None,
    )
    assert torch.equal(ref_len, got_len)
    assert torch.equal(ref_idx, got_idx)
    for b in range(bs):
        al = int(ref_len[b].item())
        assert torch.equal(
            ref_pred[b * n : b * n + al + 1], got_pred[b * n : b * n + al + 1]
        )


def test_fused_small_k_sample_preserves_global_joint_denominator():
    """Verify Top-P in joint sample() uses exact global Z_full, not candidate-only sum."""
    device = torch.device("cuda")
    vocab = 32768
    rows = 8192
    # Leader logit 10.0, four runner-ups at 8.5, tail 32763 tokens at 0.0:
    # - Candidate-only denominator gives leader prob ~0.5284 >= 0.50, dropping
    #   tokens 1..4 so 100% of draws hit token 0.
    # - True full-vocab denominator gives leader prob ~0.2959 < 0.50, keeping
    #   all 5 tokens (leader ~52.8%, each runner-up ~11.8% after renorm).
    base = torch.zeros((1, vocab), dtype=torch.bfloat16, device=device)
    base[0, 0] = 10.0
    base[0, 1:5] = 8.5
    logits = base.expand(rows, vocab).contiguous()
    temps = torch.ones((rows,), dtype=torch.float32, device=device)
    top_ks = torch.full((rows,), 5, dtype=torch.int32, device=device)
    top_ps = torch.full((rows,), 0.5, dtype=torch.float32, device=device)
    seeds = torch.arange(1, rows + 1, dtype=torch.int64, device=device)
    offsets = torch.zeros((rows,), dtype=torch.int64, device=device)
    out = torch.empty((rows,), dtype=torch.int32, device=device)
    fused_small_k_sample(
        logits,
        temps,
        top_ks,
        top_ps,
        seeds,
        offsets,
        out,
        max_k=FUSED_SMALL_K_MAX_K,
        enable_pdl=False,
    )
    counts = torch.bincount(out, minlength=10)[:10].cpu().tolist()
    assert 3800 <= counts[0] <= 4800, counts
    assert all(750 <= counts[i] <= 1200 for i in range(1, 5)), counts
    assert sum(counts[5:]) == 0, counts


def test_fused_small_k_sample_fallback_small_tie_mass():
    """Verify 31-step uint32 bisection preserves small-probability tail ties."""
    device = torch.device("cuda")
    vocab = 32768
    rows = 4096
    # p_0 ~= 0.4021, 32767 ties at p_tail ~= 1.825e-5 (total tail mass ~= 0.5979).
    # With top_p=0.95 and top_k=-1, all tail ties satisfy gt_mass=0.4021 < 0.95.
    base = torch.full((1, vocab), -10.0, dtype=torch.float32, device=device)
    base[0, 0] = 0.0
    logits = base.expand(rows, vocab).contiguous()
    temps = torch.ones((rows,), dtype=torch.float32, device=device)
    top_ks = torch.full((rows,), -1, dtype=torch.int32, device=device)
    top_ps = torch.full((rows,), 0.95, dtype=torch.float32, device=device)
    seeds = torch.arange(1, rows + 1, dtype=torch.int64, device=device)
    offsets = torch.zeros((rows,), dtype=torch.int64, device=device)
    out = torch.empty((rows,), dtype=torch.int32, device=device)
    fused_small_k_sample(
        logits,
        temps,
        top_ks,
        top_ps,
        seeds,
        offsets,
        out,
        max_k=FUSED_SMALL_K_MAX_K,
        enable_pdl=False,
    )
    leader_frac = (out == 0).float().mean().item()
    tail_draws = int((out > 0).sum().item())
    assert 0.34 <= leader_frac <= 0.47, (leader_frac, tail_draws)
    assert tail_draws >= 2000, (leader_frac, tail_draws)


def test_fused_small_k_verify_fallback_tie_overflow_ascending_id():
    """Verify fallback verify preserves ascending token-ID Top-K tie-breaking."""
    device = torch.device("cuda")
    vocab = 131072
    bs, n = 3, 4
    logits = torch.full((bs * n, vocab), -20.0, dtype=torch.bfloat16, device=device)
    # 3000 equal maxima overflow the 2048-entry candidate buffer into fallback verify.
    logits[:, 1024:4024] = 10.0
    temps = torch.ones((bs * n,), dtype=torch.float32, device=device)
    # Req 0 & 1: K=1 (only ID 1024 has prob 1.0). Req 2: K=3 (IDs 1024..1026 only).
    top_ks = torch.tensor(
        [1, 1, 3], dtype=torch.int32, device=device
    ).repeat_interleave(n)
    top_ps = torch.ones((bs * n,), dtype=torch.float32, device=device)
    candidates = torch.tensor(
        [
            [0, 1024, 1024, 1024],
            [0, 2000, 1024, 1024],
            [0, 2000, 1025, 1026],
        ],
        dtype=torch.int32,
        device=device,
    )
    draft_probs = torch.zeros((bs, n, vocab), dtype=torch.float32, device=device)
    draft_probs[0, :, 1024] = 0.5
    draft_probs[1, 0, 2000] = 0.5
    draft_probs[2, 0, 2000] = 0.5
    coins = torch.full((bs, n), 1e-5, dtype=torch.float32, device=device)
    final_coins = torch.full((bs,), 0.5, dtype=torch.float32, device=device)
    pred = torch.zeros(bs * n, dtype=torch.int32, device=device)
    acc_idx = torch.full((bs, n), -1, dtype=torch.int32, device=device)
    acc_len = torch.zeros(bs, dtype=torch.int32, device=device)

    fused_small_k_chain_verify(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        candidates=candidates,
        coins=coins,
        final_coins=final_coins,
        draft_probs=draft_probs,
        draft_pool_indices=None,
        predicts=pred,
        accept_index=acc_idx,
        accept_token_num=acc_len,
        max_k=FUSED_SMALL_K_MAX_K,
        reject_draft_prob_threshold=1.01,
        seed_unscored_argmax=False,
        greedy_raw_logit_argmax=False,
        enable_pdl=False,
        draft_q=None,
        draft_q_ids=None,
        draft_q_slot=None,
        draft_q_pos=None,
    )
    assert acc_len.tolist() == [3, 0, 0]
    assert pred[0:4].tolist() == [1024, 1024, 1024, 1024]
    assert pred[4].item() == 1024
    assert pred[8].item() in (1024, 1025, 1026)


@pytest.mark.parametrize("top_k", [2, 256])
def test_fused_small_k_verify_top_p_one_keeps_tiny_weight(top_k):
    """Verify top_p=1.0 does not drop tiny positive Top-K weights due to FP32 rounding."""
    device = torch.device("cuda")
    vocab = 32768
    bs, n = 1, 4
    logits = torch.full((n, vocab), -float("inf"), dtype=torch.float32, device=device)
    logits[:, 10] = 0.0
    logits[:, 20] = -20.0
    temps = torch.ones((n,), dtype=torch.float32, device=device)
    top_ks = torch.full((n,), top_k, dtype=torch.int32, device=device)
    top_ps = torch.ones((n,), dtype=torch.float32, device=device)
    candidates = torch.tensor([[0, 20, 10, 10]], dtype=torch.int32, device=device)
    draft_probs = torch.zeros((bs, n, vocab), dtype=torch.float32, device=device)
    # exp(-20) ~= 2.06e-9 > 0.5 * 1e-9 = 5e-10, so token 20 must be accepted.
    draft_probs[0, 0, 20] = 1e-9
    draft_probs[0, 1, 10] = 0.5
    draft_probs[0, 2, 10] = 0.5
    coins = torch.full((bs, n), 0.5, dtype=torch.float32, device=device)
    final_coins = torch.full((bs,), 0.5, dtype=torch.float32, device=device)
    pred = torch.zeros(n, dtype=torch.int32, device=device)
    acc_idx = torch.full((bs, n), -1, dtype=torch.int32, device=device)
    acc_len = torch.zeros(bs, dtype=torch.int32, device=device)

    fused_small_k_chain_verify(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        candidates=candidates,
        coins=coins,
        final_coins=final_coins,
        draft_probs=draft_probs,
        draft_pool_indices=None,
        predicts=pred,
        accept_index=acc_idx,
        accept_token_num=acc_len,
        max_k=FUSED_SMALL_K_MAX_K,
        reject_draft_prob_threshold=1.01,
        seed_unscored_argmax=False,
        greedy_raw_logit_argmax=False,
        enable_pdl=False,
        draft_q=None,
        draft_q_ids=None,
        draft_q_slot=None,
        draft_q_pos=None,
    )
    assert acc_len[0].item() == 3
    assert pred[0].item() == 20


@pytest.mark.parametrize(
    "dtype,val0",
    [
        (torch.bfloat16, -0.0),
        (torch.float32, -0.0),
        (torch.float32, -1e-8),
    ],
)
def test_fused_small_k_verify_fp32_prob_tie_break(dtype, val0):
    """Verify verify() breaks -0.0/+0.0 and FP32-probability ties by ascending token ID."""
    device = torch.device("cuda")
    vocab = 32768
    bs, n = 2, 4
    logits = torch.full((bs * n, vocab), -float("inf"), dtype=dtype, device=device)
    logits[:, 0] = val0
    logits[:, 1] = 0.0
    logits[:, 2] = 0.0
    temps = torch.ones((bs * n,), dtype=torch.float32, device=device)
    top_ks = torch.full((bs * n,), 2, dtype=torch.int32, device=device)
    top_ps = torch.ones((bs * n,), dtype=torch.float32, device=device)
    # Native FP32 softmax gives IDs 0, 1, 2 equal probability 1/3 -> Top-K=2 keeps IDs 0 and 1.
    # Req 0 proposes ID 0 (must accept all 3 steps); Req 1 proposes ID 2 (must reject at step 0).
    candidates = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 2, 0, 0],
        ],
        dtype=torch.int32,
        device=device,
    )
    draft_probs = torch.zeros((bs, n, vocab), dtype=torch.float32, device=device)
    draft_probs[0, :, 0] = 0.5
    draft_probs[1, 0, 2] = 0.5
    coins = torch.full((bs, n), 1e-5, dtype=torch.float32, device=device)
    final_coins = torch.full((bs,), 0.5, dtype=torch.float32, device=device)
    pred = torch.zeros(bs * n, dtype=torch.int32, device=device)
    acc_idx = torch.full((bs, n), -1, dtype=torch.int32, device=device)
    acc_len = torch.zeros(bs, dtype=torch.int32, device=device)

    fused_small_k_chain_verify(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        candidates=candidates,
        coins=coins,
        final_coins=final_coins,
        draft_probs=draft_probs,
        draft_pool_indices=None,
        predicts=pred,
        accept_index=acc_idx,
        accept_token_num=acc_len,
        max_k=FUSED_SMALL_K_MAX_K,
        reject_draft_prob_threshold=1.01,
        seed_unscored_argmax=False,
        greedy_raw_logit_argmax=False,
        enable_pdl=False,
        draft_q=None,
        draft_q_ids=None,
        draft_q_slot=None,
        draft_q_pos=None,
    )
    assert acc_len.tolist() == [3, 0]
    assert pred[0:3].tolist() == [0, 0, 0]
    assert pred[3].item() in (0, 1)
    assert pred[4].item() in (0, 1)


@pytest.mark.parametrize("greedy_raw_logit_argmax", [False, True])
def test_fused_small_k_verify_k1_consistent_with_later_row_overflow(
    greedy_raw_logit_argmax: bool,
):
    """Verify K=1 winner selection is identical on fast path and overflow fallback."""
    device = torch.device("cuda")
    vocab = 32768
    bs, n = 1, 4
    # Row 0: [-1e-8, 0.0] + masked:
    # - FP32 prob ranking rounds both weights to 1.0 -> accepts draft ID 0.
    # - Raw-logit ranking selects ID 1 -> rejects draft ID 0 and emits ID 1.
    logits_fast = torch.full(
        (n, vocab), -float("inf"), dtype=torch.float32, device=device
    )
    logits_fast[0, 0] = -1e-8
    logits_fast[0, 1] = 0.0
    logits_fast[1:, 0] = 0.0

    # Same row 0, but row 1 has 32768 equal logits overflowing into fallback verify.
    logits_overflow = logits_fast.clone()
    logits_overflow[1, :] = 0.0

    temps = torch.ones((n,), dtype=torch.float32, device=device)
    top_ks = torch.ones((n,), dtype=torch.int32, device=device)
    top_ps = torch.ones((n,), dtype=torch.float32, device=device)
    candidates = torch.tensor([[0, 0, 0, 0]], dtype=torch.int32, device=device)
    draft_probs = torch.zeros((bs, n, vocab), dtype=torch.float32, device=device)
    draft_probs[0, :, 0] = 0.5
    coins = torch.full((bs, n), 0.1, dtype=torch.float32, device=device)
    final_coins = torch.full((bs,), 0.5, dtype=torch.float32, device=device)

    results = []
    for logits in (logits_fast, logits_overflow):
        pred = torch.zeros(n, dtype=torch.int32, device=device)
        acc_idx = torch.full((bs, n), -1, dtype=torch.int32, device=device)
        acc_len = torch.zeros(bs, dtype=torch.int32, device=device)
        fused_small_k_chain_verify(
            logits=logits,
            temperatures=temps,
            top_ks=top_ks,
            top_ps=top_ps,
            candidates=candidates,
            coins=coins,
            final_coins=final_coins,
            draft_probs=draft_probs,
            draft_pool_indices=None,
            predicts=pred,
            accept_index=acc_idx,
            accept_token_num=acc_len,
            max_k=FUSED_SMALL_K_MAX_K,
            reject_draft_prob_threshold=1.01,
            seed_unscored_argmax=False,
            greedy_raw_logit_argmax=greedy_raw_logit_argmax,
            enable_pdl=False,
            draft_q=None,
            draft_q_ids=None,
            draft_q_slot=None,
            draft_q_pos=None,
        )
        results.append((acc_len[0].item(), pred.tolist()))

    if greedy_raw_logit_argmax:
        assert results[0] == (0, [1, 0, 0, 0])
        assert results[1] == (0, [1, 0, 0, 0])
        # Exact tie on raw logits still selects the lowest ID (0) on both paths.
        tie_fast = logits_fast.clone()
        tie_fast[0, 0] = 0.0
        tie_overflow = tie_fast.clone()
        tie_overflow[1, :] = 0.0
        for logits in (tie_fast, tie_overflow):
            pred = torch.zeros(n, dtype=torch.int32, device=device)
            acc_idx = torch.full((bs, n), -1, dtype=torch.int32, device=device)
            acc_len = torch.zeros(bs, dtype=torch.int32, device=device)
            fused_small_k_chain_verify(
                logits=logits,
                temperatures=temps,
                top_ks=top_ks,
                top_ps=top_ps,
                candidates=candidates,
                coins=coins,
                final_coins=final_coins,
                draft_probs=draft_probs,
                draft_pool_indices=None,
                predicts=pred,
                accept_index=acc_idx,
                accept_token_num=acc_len,
                max_k=FUSED_SMALL_K_MAX_K,
                reject_draft_prob_threshold=1.01,
                seed_unscored_argmax=False,
                greedy_raw_logit_argmax=True,
                enable_pdl=False,
                draft_q=None,
                draft_q_ids=None,
                draft_q_slot=None,
                draft_q_pos=None,
            )
            assert (acc_len[0].item(), pred.tolist()) == (3, [0, 0, 0, 0])
    else:
        assert results[0] == (3, [0, 0, 0, 0])
        assert results[1] == (3, [0, 0, 0, 0])


@pytest.mark.skipif(
    not fused_topk_topp_available, reason="requires CUDA fused_topk_topp"
)
def test_fused_small_k_verify_normalization_induced_tie_matches_native():
    """Verify FP32 normalization-induced ties at Top-K boundary match native softmax+renorm."""
    device = torch.device("cuda")
    fused_topk_topp_prepare(device)
    vocab = 32768
    bs, n = 4, 4
    # Req 0 & 1: [-2^-24, -2^-24, 0.0] + masked: unnormalized exp2 weights are
    # [0.99999994, 0.99999994, 1.0] (which would keep {2, 0}), but multiplying
    # by inv_z = 1/sum rounds all three to the same FP32 probability 0.33333334
    # -> native K=2 keeps {0, 1} and drops ID 2.
    # Req 2 & 3: [-2^-23, -2^-24, 0.0] + masked -> compared directly against native.
    logits = torch.full(
        (bs * n, vocab), -float("inf"), dtype=torch.float32, device=device
    )
    logits[: 2 * n, 0] = -(2.0**-24)
    logits[: 2 * n, 1] = -(2.0**-24)
    logits[: 2 * n, 2] = 0.0
    logits[2 * n :, 0] = -(2.0**-23)
    logits[2 * n :, 1] = -(2.0**-24)
    logits[2 * n :, 2] = 0.0
    temps = torch.ones((bs * n,), dtype=torch.float32, device=device)
    top_ks = torch.full((bs * n,), 2, dtype=torch.int32, device=device)
    top_ps = torch.ones((bs * n,), dtype=torch.float32, device=device)
    # Req 0 proposes ID 1 (kept by normalized {0,1}, dropped by unnorm {2,0}).
    # Req 1 proposes ID 2 (dropped by normalized {0,1}, kept by unnorm {2,0}).
    candidates = torch.tensor(
        [
            [0, 1, 0, 1],
            [0, 2, 0, 1],
            [0, 1, 2, 1],
            [0, 0, 2, 1],
        ],
        dtype=torch.int32,
        device=device,
    )
    pool_idx = torch.arange(bs, dtype=torch.int32, device=device)
    draft_probs = torch.zeros((bs, n, vocab), dtype=torch.float32, device=device)
    for b in range(bs):
        for s in range(n - 1):
            draft_probs[b, s, int(candidates[b, s + 1].item())] = 0.5
    coins = torch.full((bs, n), 1e-5, dtype=torch.float32, device=device)
    final_coins = torch.full((bs,), 0.5, dtype=torch.float32, device=device)

    ref_pred, ref_idx, ref_len = _baseline_verify(
        logits,
        temps,
        top_ks,
        top_ps,
        candidates,
        coins,
        final_coins,
        draft_probs,
        pool_idx,
    )
    got_pred = torch.zeros(bs * n, dtype=torch.int32, device=device)
    got_idx = torch.full((bs, n), -1, dtype=torch.int32, device=device)
    got_len = torch.zeros(bs, dtype=torch.int32, device=device)

    fused_small_k_chain_verify(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        candidates=candidates,
        coins=coins,
        final_coins=final_coins,
        draft_probs=draft_probs,
        draft_pool_indices=pool_idx,
        predicts=got_pred,
        accept_index=got_idx,
        accept_token_num=got_len,
        max_k=FUSED_SMALL_K_MAX_K,
        reject_draft_prob_threshold=1.01,
        seed_unscored_argmax=False,
        greedy_raw_logit_argmax=False,
        enable_pdl=False,
        draft_q=None,
        draft_q_ids=None,
        draft_q_slot=None,
        draft_q_pos=None,
    )
    assert got_len.tolist()[:2] == [3, 0]
    assert torch.equal(ref_len, got_len)
    assert torch.equal(ref_idx, got_idx)
    for b in range(bs):
        al = int(ref_len[b].item())
        assert torch.equal(
            ref_pred[b * n : b * n + al + 1], got_pred[b * n : b * n + al + 1]
        )


def test_fused_small_k_verify_sparse_grammar_row_stays_on_fast_path():
    """Verify a sparse grammar row with <K finite tokens does not overflow into fallback."""
    from tokenspeed_kernel.ops.sampling.triton import fused_small_k as _fsk

    device = torch.device("cuda")
    vocab = 32768
    bs, n = 1, 4
    logits = torch.full((n, vocab), -float("inf"), dtype=torch.bfloat16, device=device)
    logits[:, 1234] = 5.0
    temps = torch.full((n,), 0.7, dtype=torch.float32, device=device)
    top_ks = torch.full((n,), 20, dtype=torch.int32, device=device)
    top_ps = torch.full((n,), 0.95, dtype=torch.float32, device=device)
    candidates = torch.tensor([[0, 1234, 1234, 1234]], dtype=torch.int32, device=device)
    draft_probs = torch.zeros((bs, n, vocab), dtype=torch.float32, device=device)
    draft_probs[0, :, 1234] = 0.5
    coins = torch.full((bs, n), 0.1, dtype=torch.float32, device=device)
    final_coins = torch.full((bs,), 0.5, dtype=torch.float32, device=device)
    pred = torch.zeros(n, dtype=torch.int32, device=device)
    acc_idx = torch.full((bs, n), -1, dtype=torch.int32, device=device)
    acc_len = torch.zeros(bs, dtype=torch.int32, device=device)

    # Check directly that the candidate count stays 1 (not 32768) and req_fallback == 0.
    safe_bounds = torch.empty((n,), dtype=torch.int64, device=device)
    row_counts = torch.empty(
        (n * _fsk._FUSED_SMALL_K_COUNT_STRIDE.value,), dtype=torch.int32, device=device
    )
    req_fallback = torch.zeros((bs,), dtype=torch.int32, device=device)
    cand_keys = torch.empty(
        (n, _fsk._FUSED_SMALL_K_CAP), dtype=torch.int64, device=device
    )
    k_pad = 128
    tiles = (
        vocab + _fsk._FUSED_SMALL_K_VERIFY_SCAN_BLOCK - 1
    ) // _fsk._FUSED_SMALL_K_VERIFY_SCAN_BLOCK
    _fsk._small_k_bounds_kernel[(n,)](
        logits,
        top_ks,
        safe_bounds,
        row_counts,
        req_fallback,
        vocab_size=vocab,
        logits_row_stride=logits.stride(0),
        MAX_K=FUSED_SMALL_K_MAX_K,
        K_PAD=k_pad,
        NUM_LANES=_fsk._FUSED_SMALL_K_LANES,
        STRIPES=_fsk._FUSED_SMALL_K_STRIPES,
        NUM_DRAFT=n,
        IS_16BIT=True,
        ENABLE_PDL=False,
        num_warps=4,
    )
    _fsk._small_k_scan_kernel[(n, tiles)](
        logits,
        safe_bounds,
        cand_keys,
        row_counts,
        cand_keys,
        cand_keys,
        temps,
        vocab_size=vocab,
        tiles=tiles,
        logits_row_stride=logits.stride(0),
        CAP=_fsk._FUSED_SMALL_K_CAP,
        BLOCK_V=_fsk._FUSED_SMALL_K_VERIFY_SCAN_BLOCK,
        COMPUTE_STATS=False,
        INCLUSIVE_TIES=True,
        IS_16BIT=True,
        IS_BF16=True,
        ENABLE_PDL=False,
        num_warps=4,
    )
    counts = [
        int(row_counts[r * _fsk._FUSED_SMALL_K_COUNT_STRIDE.value].item())
        for r in range(n)
    ]
    assert counts == [1, 1, 1, 1], counts
    assert req_fallback[0].item() == 0

    # End-to-end sparse grammar verify produces token 1234 everywhere.
    fused_small_k_chain_verify(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        candidates=candidates,
        coins=coins,
        final_coins=final_coins,
        draft_probs=draft_probs,
        draft_pool_indices=None,
        predicts=pred,
        accept_index=acc_idx,
        accept_token_num=acc_len,
        max_k=FUSED_SMALL_K_MAX_K,
        reject_draft_prob_threshold=1.01,
        seed_unscored_argmax=False,
        greedy_raw_logit_argmax=False,
        enable_pdl=False,
        draft_q=None,
        draft_q_ids=None,
        draft_q_slot=None,
        draft_q_pos=None,
    )
    assert acc_len[0].item() == 3
    assert pred.tolist() == [1234, 1234, 1234, 1234]

    # Empty all -inf row still falls back cleanly without crashing.
    empty_logits = torch.full(
        (n, vocab), -float("inf"), dtype=torch.bfloat16, device=device
    )
    acc_idx.fill_(-1)
    fused_small_k_chain_verify(
        logits=empty_logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        candidates=candidates,
        coins=coins,
        final_coins=final_coins,
        draft_probs=draft_probs,
        draft_pool_indices=None,
        predicts=pred,
        accept_index=acc_idx,
        accept_token_num=acc_len,
        max_k=FUSED_SMALL_K_MAX_K,
        reject_draft_prob_threshold=1.01,
        seed_unscored_argmax=False,
        greedy_raw_logit_argmax=False,
        enable_pdl=False,
        draft_q=None,
        draft_q_ids=None,
        draft_q_slot=None,
        draft_q_pos=None,
    )
    assert acc_len[0].item() == 0


def test_fused_small_k_verify_fallback_seed_unscored_argmax():
    """Verify fallback verify seeds rejected suffix predicts when seed_unscored_argmax=True."""
    device = torch.device("cuda")
    vocab = 32768
    bs, n = 1, 4
    logits = torch.full((n, vocab), -10.0, dtype=torch.bfloat16, device=device)
    logits[0, 111] = 10.0
    logits[1, 222] = 10.0
    logits[2, 333] = 10.0
    logits[3, 444] = 10.0
    logits[3, 555] = 10.0  # Tie broken by lowest token ID (444).
    temps = torch.full((n,), 0.7, dtype=torch.float32, device=device)
    top_ks = torch.full((n,), TOP_K_DISABLED, dtype=torch.int32, device=device)
    top_ps = torch.full((n,), 0.95, dtype=torch.float32, device=device)
    candidates = torch.tensor([[0, 777, 777, 777]], dtype=torch.int32, device=device)
    draft_probs = torch.zeros((bs, n, vocab), dtype=torch.float32, device=device)
    draft_probs[0, 0, 777] = 1.0
    coins = torch.full((bs, n), 0.999999, dtype=torch.float32, device=device)
    final_coins = torch.full((bs,), 0.5, dtype=torch.float32, device=device)
    pred = torch.full((n,), -999, dtype=torch.int32, device=device)
    acc_idx = torch.full((bs, n), -1, dtype=torch.int32, device=device)
    acc_len = torch.zeros(bs, dtype=torch.int32, device=device)

    fused_small_k_chain_verify(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        candidates=candidates,
        coins=coins,
        final_coins=final_coins,
        draft_probs=draft_probs,
        draft_pool_indices=None,
        predicts=pred,
        accept_index=acc_idx,
        accept_token_num=acc_len,
        max_k=FUSED_SMALL_K_MAX_K,
        reject_draft_prob_threshold=1.01,
        seed_unscored_argmax=True,
        greedy_raw_logit_argmax=False,
        enable_pdl=False,
        draft_q=None,
        draft_q_ids=None,
        draft_q_slot=None,
        draft_q_pos=None,
    )
    assert acc_len[0].item() == 0
    assert pred[0].item() == 111
    assert pred[1:4].tolist() == [222, 333, 444]


def test_fused_small_k_chain_verify_validates_draft_probs_batch_size():
    """Verify draft_probs.shape[0] == batch_size is enforced when draft_pool_indices is None."""
    device = torch.device("cuda")
    vocab = 32768
    bs, n = 2, 4
    rows = bs * n
    logits = torch.zeros((rows, vocab), dtype=torch.bfloat16, device=device)
    temps = torch.ones((rows,), dtype=torch.float32, device=device)
    top_ks = torch.full((rows,), 20, dtype=torch.int32, device=device)
    top_ps = torch.full((rows,), 0.95, dtype=torch.float32, device=device)
    candidates = torch.zeros((bs, n), dtype=torch.int32, device=device)
    coins = torch.full((bs, n), 0.5, dtype=torch.float32, device=device)
    final_coins = torch.full((bs,), 0.5, dtype=torch.float32, device=device)
    pred = torch.zeros(rows, dtype=torch.int32, device=device)
    acc_idx = torch.full((bs, n), -1, dtype=torch.int32, device=device)
    acc_len = torch.zeros(bs, dtype=torch.int32, device=device)

    for bad_slots in (bs - 1, bs + 1):
        draft_probs = torch.zeros(
            (bad_slots, n, vocab), dtype=torch.float32, device=device
        )
        with pytest.raises(ValueError, match=r"draft_probs\.shape\[0\]"):
            fused_small_k_chain_verify(
                logits=logits,
                temperatures=temps,
                top_ks=top_ks,
                top_ps=top_ps,
                candidates=candidates,
                coins=coins,
                final_coins=final_coins,
                draft_probs=draft_probs,
                draft_pool_indices=None,
                predicts=pred,
                accept_index=acc_idx,
                accept_token_num=acc_len,
                max_k=FUSED_SMALL_K_MAX_K,
                reject_draft_prob_threshold=1.01,
                seed_unscored_argmax=False,
                greedy_raw_logit_argmax=False,
                enable_pdl=False,
                draft_q=None,
                draft_q_ids=None,
                draft_q_slot=None,
                draft_q_pos=None,
            )


def test_fused_small_k_no_recompile_across_runtime_shapes():
    """Guard against runtime batch-size or sampling-parameter JIT specialization."""
    device = torch.device("cuda")
    vocab = 32768
    n = 4

    def run_both(bs: int, k_val: int, p_val: float):
        rows = bs * n
        logits = _make_logits(
            rows, vocab, device, seed=bs + k_val, dtype=torch.bfloat16
        )
        temps = torch.full((rows,), 0.7, dtype=torch.float32, device=device)
        top_ks = torch.full((rows,), k_val, dtype=torch.int32, device=device)
        top_ps = torch.full((rows,), p_val, dtype=torch.float32, device=device)
        seeds = torch.arange(bs, dtype=torch.int64, device=device)
        offsets = torch.zeros((bs,), dtype=torch.int64, device=device)
        out_s = torch.empty((bs,), dtype=torch.int32, device=device)
        fused_small_k_sample(
            logits[:bs],
            temps[:bs],
            top_ks[:bs],
            top_ps[:bs],
            seeds,
            offsets,
            out_s,
            max_k=FUSED_SMALL_K_MAX_K,
            enable_pdl=False,
        )
        candidates = torch.zeros((bs, n), dtype=torch.int32, device=device)
        coins = torch.full((bs, n), 0.5, dtype=torch.float32, device=device)
        final_coins = torch.full((bs,), 0.5, dtype=torch.float32, device=device)
        draft_probs = torch.zeros((bs, n, vocab), dtype=torch.float32, device=device)
        pool_idx = torch.arange(bs, dtype=torch.int32, device=device)
        pred = torch.zeros(rows, dtype=torch.int32, device=device)
        acc_idx = torch.full((bs, n), -1, dtype=torch.int32, device=device)
        acc_len = torch.zeros(bs, dtype=torch.int32, device=device)
        fused_small_k_chain_verify(
            logits=logits,
            temperatures=temps,
            top_ks=top_ks,
            top_ps=top_ps,
            candidates=candidates,
            coins=coins,
            final_coins=final_coins,
            draft_probs=draft_probs,
            draft_pool_indices=pool_idx,
            predicts=pred,
            accept_index=acc_idx,
            accept_token_num=acc_len,
            max_k=FUSED_SMALL_K_MAX_K,
            reject_draft_prob_threshold=1.01,
            seed_unscored_argmax=False,
            greedy_raw_logit_argmax=False,
            enable_pdl=False,
            draft_q=None,
            draft_q_ids=None,
            draft_q_slot=None,
            draft_q_pos=None,
        )

    from tokenspeed_kernel.ops.sampling.triton.fused_small_k import (
        _small_k_bounds_kernel,
        _small_k_fallback_sample_kernel,
        _small_k_fallback_verify_kernel,
        _small_k_merge_joint_sample_kernel,
        _small_k_scan_kernel,
        _small_k_sparse_chain_verify_kernel,
        _small_k_verify_merge_renorm_kernel,
    )

    # Warm up once.
    run_both(4, 20, 0.95)
    torch.cuda.synchronize()
    with assert_no_triton_compile(
        _small_k_bounds_kernel,
        _small_k_scan_kernel,
        _small_k_merge_joint_sample_kernel,
        _small_k_fallback_sample_kernel,
        _small_k_verify_merge_renorm_kernel,
        _small_k_sparse_chain_verify_kernel,
        _small_k_fallback_verify_kernel,
    ):
        for bs, k_val, p_val in [
            (1, 1, 1.0),
            (7, 5, 0.9),
            (16, 20, 0.95),
            (32, 128, 0.8),
            (12, TOP_K_DISABLED, 0.95),
        ]:
            run_both(bs, k_val, p_val)
    torch.cuda.synchronize()


def test_fused_small_k_cuda_graph_mixed_replay():
    """One captured CUDA graph handles small-K, pure Top-P, and mixed replays."""
    device = torch.device("cuda")
    vocab = 32768
    bs, n = 4, 4
    rows = bs * n
    logits = _make_logits(rows, vocab, device, seed=9, dtype=torch.bfloat16)
    temps = torch.full((rows,), 0.7, dtype=torch.float32, device=device)
    top_ks = torch.full((rows,), 20, dtype=torch.int32, device=device)
    top_ps = torch.full((rows,), 0.95, dtype=torch.float32, device=device)
    candidates = torch.zeros((bs, n), dtype=torch.int32, device=device)
    coins = torch.full((bs, n), 0.5, dtype=torch.float32, device=device)
    final_coins = torch.full((bs,), 0.5, dtype=torch.float32, device=device)
    draft_probs = torch.zeros((bs, n, vocab), dtype=torch.float32, device=device)
    pool_idx = torch.arange(bs, dtype=torch.int32, device=device)
    pred = torch.zeros(rows, dtype=torch.int32, device=device)
    acc_idx = torch.full((bs, n), -1, dtype=torch.int32, device=device)
    acc_len = torch.zeros(bs, dtype=torch.int32, device=device)

    def run():
        acc_idx.fill_(-1)
        fused_small_k_chain_verify(
            logits=logits,
            temperatures=temps,
            top_ks=top_ks,
            top_ps=top_ps,
            candidates=candidates,
            coins=coins,
            final_coins=final_coins,
            draft_probs=draft_probs,
            draft_pool_indices=pool_idx,
            predicts=pred,
            accept_index=acc_idx,
            accept_token_num=acc_len,
            max_k=FUSED_SMALL_K_MAX_K,
            reject_draft_prob_threshold=1.01,
            seed_unscored_argmax=False,
            greedy_raw_logit_argmax=False,
            enable_pdl=False,
            draft_q=None,
            draft_q_ids=None,
            draft_q_slot=None,
            draft_q_pos=None,
        )

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)

    for k_row in (
        [20, 20, 20, 20],
        [TOP_K_DISABLED, 1, 50, TOP_K_DISABLED],
        [1, 1, 1, 1],
    ):
        top_ks.copy_(
            torch.tensor(k_row, dtype=torch.int32, device=device).repeat_interleave(n)
        )
        graph.replay()
        torch.cuda.synchronize()
        assert ((pred >= 0) & (pred < vocab)).all()
        assert ((acc_len >= 0) & (acc_len <= n - 1)).all()


def test_fused_small_k_chain_verify_int64_far_end_draft_pool():
    """Verify 64-bit addressing when draft_probs slot offset exceeds 2^31 elements."""
    device = torch.device("cuda")
    vocab = 32768
    n = 4
    # 17000 slots * 4 * 32768 = 2,228,224,000 > 2^31 elements (~8.9 GB).
    pool_slots = 17000
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes < 12 * (1 << 30):
        pytest.skip("insufficient free GPU memory for >2^31 far-end pool test")
    draft_probs = torch.empty(
        (pool_slots, n, vocab), dtype=torch.float32, device=device
    )
    far_slot = pool_slots - 1
    draft_probs[far_slot].zero_()
    draft_probs[far_slot, 0, 123] = 0.5
    draft_probs[far_slot, 1, 456] = 0.5

    logits = torch.full((n, vocab), -10.0, dtype=torch.bfloat16, device=device)
    logits[0, 123] = 10.0
    logits[1, 456] = 10.0
    logits[2, 789] = 10.0
    logits[3, 999] = 10.0
    temps = torch.ones((n,), dtype=torch.float32, device=device)
    top_ks = torch.full((n,), 20, dtype=torch.int32, device=device)
    top_ps = torch.full((n,), 0.95, dtype=torch.float32, device=device)
    candidates = torch.tensor([[0, 123, 456, 789]], dtype=torch.int32, device=device)
    coins = torch.full((1, n), 0.1, dtype=torch.float32, device=device)
    final_coins = torch.full((1,), 0.5, dtype=torch.float32, device=device)
    pool_idx = torch.tensor([far_slot], dtype=torch.int32, device=device)
    pred = torch.zeros(n, dtype=torch.int32, device=device)
    acc_idx = torch.full((1, n), -1, dtype=torch.int32, device=device)
    acc_len = torch.zeros(1, dtype=torch.int32, device=device)

    fused_small_k_chain_verify(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        candidates=candidates,
        coins=coins,
        final_coins=final_coins,
        draft_probs=draft_probs,
        draft_pool_indices=pool_idx,
        predicts=pred,
        accept_index=acc_idx,
        accept_token_num=acc_len,
        max_k=FUSED_SMALL_K_MAX_K,
        reject_draft_prob_threshold=1.01,
        seed_unscored_argmax=False,
        greedy_raw_logit_argmax=False,
        enable_pdl=False,
        draft_q=None,
        draft_q_ids=None,
        draft_q_slot=None,
        draft_q_pos=None,
    )
    torch.cuda.synchronize()
    assert acc_len[0].item() == 3
    assert pred.tolist() == [123, 456, 789, 999]


def test_fused_small_k_sample_fp32_prob_tie_overflow_triggers_fallback():
    """Distinct logits that collapse to identical FP32 probabilities past K_PAD must trigger fallback."""
    from tokenspeed_kernel._triton import triton
    from tokenspeed_kernel.ops.sampling.triton.fused_small_k import (
        _FUSED_SMALL_K_CAP,
        _FUSED_SMALL_K_COUNT_STRIDE,
        _FUSED_SMALL_K_LANES,
        _FUSED_SMALL_K_MERGE_BLOCK,
        _FUSED_SMALL_K_SAMPLE_SCAN_BLOCK,
        _FUSED_SMALL_K_STRIPES,
        _small_k_bounds_kernel,
        _small_k_merge_joint_sample_kernel,
        _small_k_scan_kernel,
    )

    device = torch.device("cuda")
    vocab = 32768
    max_k = 4
    k = 4
    sample_k_pad = triton.next_power_of_2(max_k + 1)  # 8
    total_tied = sample_k_pad + 6  # 14 > K_PAD

    logits = torch.full((1, vocab), float("-inf"), dtype=torch.float32, device=device)
    logits[0, :k] = 0.0
    logits[0, k:total_tied] = -1e-8

    temps = torch.ones((1,), dtype=torch.float32, device=device)
    top_ks = torch.full((1,), k, dtype=torch.int32, device=device)
    top_ps = torch.ones((1,), dtype=torch.float32, device=device)
    seeds = torch.tensor([12345], dtype=torch.int64, device=device)
    offsets = torch.tensor([0], dtype=torch.int64, device=device)

    # Confirm FP32 softmax collapses all 14 logits to identical FP32 probability.
    probs_ref = (
        softmax(logits, temperature=temps)
        if fused_topk_topp_available
        else torch.softmax(logits, dim=-1)
    )
    assert torch.all(probs_ref[0, :total_tied] == probs_ref[0, 0])
    assert torch.all(probs_ref[0, total_tied:] == 0.0)

    # Directly inspect fallback_flags after bounds -> scan -> merge_joint_sample.
    tiles = triton.cdiv(vocab, _FUSED_SMALL_K_SAMPLE_SCAN_BLOCK)
    pad_tiles = triton.next_power_of_2(tiles)
    safe_bounds = torch.empty((1,), dtype=torch.int64, device=device)
    row_counts = torch.empty(
        (_FUSED_SMALL_K_COUNT_STRIDE.value,), dtype=torch.int32, device=device
    )
    fallback_flags = torch.empty((1,), dtype=torch.int32, device=device)
    cand_keys = torch.empty((1, _FUSED_SMALL_K_CAP), dtype=torch.int64, device=device)
    pmax = torch.empty((1, tiles), dtype=torch.float32, device=device)
    psum = torch.empty((1, tiles), dtype=torch.float32, device=device)
    out_probe = torch.empty((1,), dtype=torch.int32, device=device)

    _small_k_bounds_kernel[(1,)](
        logits,
        top_ks,
        safe_bounds,
        row_counts,
        fallback_flags,
        vocab_size=vocab,
        logits_row_stride=logits.stride(0),
        MAX_K=max_k,
        K_PAD=triton.next_power_of_2(max_k),
        NUM_LANES=_FUSED_SMALL_K_LANES,
        STRIPES=_FUSED_SMALL_K_STRIPES,
        NUM_DRAFT=1,
        IS_16BIT=False,
        ENABLE_PDL=False,
        num_warps=4,
    )
    _small_k_scan_kernel[(1, tiles)](
        logits,
        safe_bounds,
        cand_keys,
        row_counts,
        pmax,
        psum,
        temps,
        vocab_size=vocab,
        tiles=tiles,
        logits_row_stride=logits.stride(0),
        CAP=_FUSED_SMALL_K_CAP,
        BLOCK_V=_FUSED_SMALL_K_SAMPLE_SCAN_BLOCK,
        COMPUTE_STATS=True,
        INCLUSIVE_TIES=True,
        IS_16BIT=False,
        IS_BF16=False,
        ENABLE_PDL=False,
        num_warps=4,
    )
    _small_k_merge_joint_sample_kernel[(1,)](
        cand_keys,
        row_counts,
        safe_bounds,
        fallback_flags,
        pmax,
        psum,
        temps,
        top_ks,
        top_ps,
        seeds,
        offsets,
        out_probe,
        vocab_size=vocab,
        tiles=tiles,
        PAD_TILES=pad_tiles,
        CAP=_FUSED_SMALL_K_CAP,
        K_PAD=sample_k_pad,
        MERGE_BLOCK=max(_FUSED_SMALL_K_MERGE_BLOCK, sample_k_pad),
        IS_16BIT=False,
        IS_BF16=False,
        ENABLE_PDL=False,
        num_warps=4,
    )
    torch.cuda.synchronize()
    assert (
        row_counts[0].item() == total_tied
    ), f"expected scan to keep all {total_tied} near-tie candidates, got {row_counts[0].item()}"
    assert (
        fallback_flags[0].item() == 1
    ), "FP32 probability tie overflow past K_PAD must set fallback_flags=1"

    # End-to-end sample distribution over many seeds must cover all 14 tied
    # candidates uniformly, matching FlashInfer's candidate support and distribution.
    n_draws = 2800
    logits_batch = logits.expand(n_draws, vocab).contiguous()
    out = torch.empty((n_draws,), dtype=torch.int32, device=device)
    fused_small_k_sample(
        logits_batch,
        torch.ones((n_draws,), dtype=torch.float32, device=device),
        torch.full((n_draws,), k, dtype=torch.int32, device=device),
        torch.ones((n_draws,), dtype=torch.float32, device=device),
        torch.arange(1, n_draws + 1, dtype=torch.int64, device=device),
        torch.zeros((n_draws,), dtype=torch.int64, device=device),
        out,
        max_k=max_k,
        enable_pdl=False,
    )
    torch.cuda.synchronize()
    got_counts = torch.bincount(out.long(), minlength=vocab)
    assert got_counts[total_tied:].sum().item() == 0
    assert torch.all(got_counts[:total_tied] > 0)
    got_probs = got_counts[:total_tied].float() / n_draws
    expected_u = torch.full((total_tied,), 1.0 / total_tied, device=device)
    assert (got_probs - expected_u).abs().max().item() < 0.035

    if fused_topk_topp_available:
        from tokenspeed_kernel.ops.sampling.flashinfer import (
            top_k_top_p_sampling_from_probs,
        )

        fi_out = top_k_top_p_sampling_from_probs(
            probs_ref.expand(n_draws, vocab).contiguous(),
            torch.full((n_draws,), k, dtype=torch.int32, device=device),
            torch.ones((n_draws,), dtype=torch.float32, device=device),
            filter_apply_order="joint",
        )
        torch.cuda.synchronize()
        fi_counts = torch.bincount(fi_out.long(), minlength=vocab)
        assert fi_counts[total_tied:].sum().item() == 0
        assert torch.all(fi_counts[:total_tied] > 0)
        fi_probs = fi_counts[:total_tied].float() / n_draws
        assert (got_probs - fi_probs).abs().max().item() < 0.04


def test_fused_small_k_verify_profile_params_avoid_fallback():
    """Verify Adaptive DFlash small-K profile parameters (top_k=20, top_p=0.95) stay on the fused path."""
    from tokenspeed_kernel._triton import triton
    from tokenspeed_kernel.ops.sampling.triton.fused_small_k import (
        _FUSED_SMALL_K_CAP,
        _FUSED_SMALL_K_COUNT_STRIDE,
        _FUSED_SMALL_K_LANES,
        _FUSED_SMALL_K_MERGE_BLOCK,
        _FUSED_SMALL_K_STRIPES,
        _FUSED_SMALL_K_VERIFY_SCAN_BLOCK,
        _small_k_bounds_kernel,
        _small_k_scan_kernel,
        _small_k_verify_merge_renorm_kernel,
    )

    device = torch.device("cuda")
    bs, n, vocab = 4, 4, 32768
    rows = bs * n
    max_k = FUSED_SMALL_K_MAX_K
    torch.manual_seed(2026)
    logits = _make_logits(rows, vocab, device, 2026, torch.bfloat16)
    temps = torch.ones((rows,), dtype=torch.float32, device=device)
    top_ks = torch.full((rows,), 20, dtype=torch.int32, device=device)
    top_ps = torch.full((rows,), 0.95, dtype=torch.float32, device=device)

    k_pad = triton.next_power_of_2(max_k)
    merge_k_pad = triton.next_power_of_2(max_k + 1)
    tiles = triton.cdiv(vocab, _FUSED_SMALL_K_VERIFY_SCAN_BLOCK)
    safe_bounds = torch.empty((rows,), dtype=torch.int64, device=device)
    row_counts = torch.empty(
        (rows * _FUSED_SMALL_K_COUNT_STRIDE.value,), dtype=torch.int32, device=device
    )
    req_fallback = torch.zeros((bs,), dtype=torch.int32, device=device)
    cand_keys = torch.empty(
        (rows, _FUSED_SMALL_K_CAP), dtype=torch.int64, device=device
    )
    sparse_ids = torch.empty((rows, k_pad), dtype=torch.int32, device=device)
    sparse_probs = torch.empty((rows, k_pad), dtype=torch.float32, device=device)

    _small_k_bounds_kernel[(rows,)](
        logits,
        top_ks,
        safe_bounds,
        row_counts,
        req_fallback,
        vocab_size=vocab,
        logits_row_stride=logits.stride(0),
        MAX_K=max_k,
        K_PAD=k_pad,
        NUM_LANES=_FUSED_SMALL_K_LANES,
        STRIPES=_FUSED_SMALL_K_STRIPES,
        NUM_DRAFT=n,
        IS_16BIT=True,
        ENABLE_PDL=False,
        num_warps=4,
    )
    _small_k_scan_kernel[(rows, tiles)](
        logits,
        safe_bounds,
        cand_keys,
        row_counts,
        cand_keys,
        cand_keys,
        temps,
        vocab_size=vocab,
        tiles=tiles,
        logits_row_stride=logits.stride(0),
        CAP=_FUSED_SMALL_K_CAP,
        BLOCK_V=_FUSED_SMALL_K_VERIFY_SCAN_BLOCK,
        COMPUTE_STATS=False,
        INCLUSIVE_TIES=True,
        IS_16BIT=True,
        IS_BF16=True,
        ENABLE_PDL=False,
        num_warps=4,
    )
    _small_k_verify_merge_renorm_kernel[(rows,)](
        cand_keys,
        row_counts,
        safe_bounds,
        req_fallback,
        temps,
        top_ks,
        top_ps,
        sparse_ids,
        sparse_probs,
        vocab_size=vocab,
        CAP=_FUSED_SMALL_K_CAP,
        MERGE_K_PAD=merge_k_pad,
        OUT_K_PAD=k_pad,
        MERGE_BLOCK=max(_FUSED_SMALL_K_MERGE_BLOCK, merge_k_pad),
        NUM_DRAFT=n,
        IS_16BIT=True,
        IS_BF16=True,
        GREEDY_RAW_LOGIT_ARGMAX=False,
        ENABLE_PDL=False,
        num_warps=4,
    )
    torch.cuda.synchronize()
    assert (
        req_fallback.tolist() == [0] * bs
    ), f"small-K profile parameters unexpectedly fell back: {req_fallback.tolist()}"


def test_fused_small_k_sample_zero_mass_tail_does_not_fallback():
    """Low-temperature rows whose K-th probability underflows to 0 must not fall back."""
    from tokenspeed_kernel._triton import triton
    from tokenspeed_kernel.ops.sampling.triton.fused_small_k import (
        _FUSED_SMALL_K_CAP,
        _FUSED_SMALL_K_COUNT_STRIDE,
        _FUSED_SMALL_K_LANES,
        _FUSED_SMALL_K_MERGE_BLOCK,
        _FUSED_SMALL_K_SAMPLE_SCAN_BLOCK,
        _FUSED_SMALL_K_STRIPES,
        _small_k_bounds_kernel,
        _small_k_merge_joint_sample_kernel,
        _small_k_scan_kernel,
    )

    device = torch.device("cuda")
    vocab = 65536
    max_k = FUSED_SMALL_K_MAX_K
    k = 20
    sample_k_pad = triton.next_power_of_2(max_k + 1)
    logits = torch.full((1, vocab), float("-inf"), dtype=torch.float32, device=device)
    logits[0, 0] = 0.0
    logits[0, 1:20] = -10.0
    logits[0, 1024:1124] = -2.0
    logits[0, 1124:1324] = -4.0

    temps = torch.full((1,), 0.01, dtype=torch.float32, device=device)
    top_ks = torch.full((1,), k, dtype=torch.int32, device=device)
    top_ps = torch.ones((1,), dtype=torch.float32, device=device)
    seeds = torch.tensor([77], dtype=torch.int64, device=device)
    offsets = torch.tensor([0], dtype=torch.int64, device=device)

    tiles = triton.cdiv(vocab, _FUSED_SMALL_K_SAMPLE_SCAN_BLOCK)
    pad_tiles = triton.next_power_of_2(tiles)
    safe_bounds = torch.empty((1,), dtype=torch.int64, device=device)
    row_counts = torch.empty(
        (_FUSED_SMALL_K_COUNT_STRIDE.value,), dtype=torch.int32, device=device
    )
    fallback_flags = torch.empty((1,), dtype=torch.int32, device=device)
    cand_keys = torch.empty((1, _FUSED_SMALL_K_CAP), dtype=torch.int64, device=device)
    pmax = torch.empty((1, tiles), dtype=torch.float32, device=device)
    psum = torch.empty((1, tiles), dtype=torch.float32, device=device)
    out = torch.full((1,), -1, dtype=torch.int32, device=device)

    _small_k_bounds_kernel[(1,)](
        logits,
        top_ks,
        safe_bounds,
        row_counts,
        fallback_flags,
        vocab_size=vocab,
        logits_row_stride=logits.stride(0),
        MAX_K=max_k,
        K_PAD=triton.next_power_of_2(max_k),
        NUM_LANES=_FUSED_SMALL_K_LANES,
        STRIPES=_FUSED_SMALL_K_STRIPES,
        NUM_DRAFT=1,
        IS_16BIT=False,
        ENABLE_PDL=False,
        num_warps=4,
    )
    _small_k_scan_kernel[(1, tiles)](
        logits,
        safe_bounds,
        cand_keys,
        row_counts,
        pmax,
        psum,
        temps,
        vocab_size=vocab,
        tiles=tiles,
        logits_row_stride=logits.stride(0),
        CAP=_FUSED_SMALL_K_CAP,
        BLOCK_V=_FUSED_SMALL_K_SAMPLE_SCAN_BLOCK,
        COMPUTE_STATS=True,
        INCLUSIVE_TIES=True,
        IS_16BIT=False,
        IS_BF16=False,
        ENABLE_PDL=False,
        num_warps=4,
    )
    _small_k_merge_joint_sample_kernel[(1,)](
        cand_keys,
        row_counts,
        safe_bounds,
        fallback_flags,
        pmax,
        psum,
        temps,
        top_ks,
        top_ps,
        seeds,
        offsets,
        out,
        vocab_size=vocab,
        tiles=tiles,
        PAD_TILES=pad_tiles,
        CAP=_FUSED_SMALL_K_CAP,
        K_PAD=sample_k_pad,
        MERGE_BLOCK=max(_FUSED_SMALL_K_MERGE_BLOCK, sample_k_pad),
        IS_16BIT=False,
        IS_BF16=False,
        ENABLE_PDL=False,
        num_warps=4,
    )
    torch.cuda.synchronize()
    assert row_counts[0].item() > sample_k_pad
    assert (
        fallback_flags[0].item() == 0
    ), "zero-mass underflowed tail must stay on the fused fast path"
    assert out[0].item() == 0


def test_fused_small_k_chain_verify_sparse_draft_q_parity():
    """Verify sparse DraftTreeQ fast path, fallback path, bad hints, missing slots, and zero-residual fallback."""
    device = torch.device("cuda")
    vocab = 32768
    bs, n, pool, top_k_q = 7, 4, 16, 24
    rows = bs * n
    g = torch.Generator(device=device).manual_seed(2026)

    logits = torch.randn(
        (rows, vocab), dtype=torch.bfloat16, device=device, generator=g
    )
    # Req 0: normal acceptance / rejection with valid hint.
    # Req 1: bonus (all accepted) with wrong pos hint (forces scan in lookup_sparse_q).
    # Req 2: missing proposal (q_slot == -1) -> immediate reject + target draw.
    # Req 3: zero-residual degeneracy (one-hot target at 42, q[42] == 1.0, coin forces reject) -> target fallback 42.
    # Req 4: candidate overflow fallback path (all equal logits on step 0, top_k=20) with valid sparse q.
    # Req 5: overflow fallback path with zero-residual degeneracy -> target fallback.
    # Req 6: overflow fallback on the last pool slot (pool - 1) accepting all draft tokens -> bonus step.
    logits[0, 100] = 8.0
    logits[1, 200] = -8.0
    logits[1, 205] = 8.0
    logits[4:8, :] = -10.0
    logits[4, 300] = 10.0
    logits[5, 301] = 10.0
    logits[6, 302] = 10.0
    logits[7, 303] = 10.0
    logits[8, :] = -10.0
    logits[8, 400] = 10.0
    logits[12, :] = float("-inf")
    logits[12, 42] = 5.0
    logits[16:20, :] = 0.0  # > CAP ties triggers _small_k_fallback_verify_kernel
    logits[20, :] = 0.0  # overflow fallback + zero residual
    logits[20, :10] = 2.0  # 10 tied winners at 0..9
    logits[24:27, :] = 0.0  # > CAP ties -> fallback path on last pool slot
    logits[27, :] = -10.0
    logits[27, 603] = 10.0  # sharp bonus token after accepting all draft tokens

    temps = torch.full((rows,), 0.7, dtype=torch.float32, device=device)
    top_ks = torch.full((rows,), 20, dtype=torch.int32, device=device)
    top_ks[20] = 10
    top_ps = torch.full((rows,), 0.95, dtype=torch.float32, device=device)
    top_ps[20] = 1.0
    top_ps[24:27] = 1.0

    pool_idx = torch.tensor(
        [2, 5, 7, 9, 11, 14, pool - 1], dtype=torch.int32, device=device
    )
    candidates = torch.tensor(
        [
            [0, 100, 200, 210],
            [0, 300, 301, 302],
            [0, 400, 401, 402],
            [0, 42, 43, 44],
            [0, 5, 6, 7],
            [0, 0, 1, 2],
            [0, 0, 1, 2],
        ],
        dtype=torch.int32,
        device=device,
    )
    coins = torch.full((bs, n), 0.25, dtype=torch.float32, device=device)
    coins[3, 0] = 1.0  # Reject step 0 even though p(42) == q(42) == 1.0
    coins[5, 0] = 1.0  # Reject step 0 even though p == q on 0..9
    final_coins = torch.full((bs,), 0.5, dtype=torch.float32, device=device)

    draft_q = torch.zeros((pool, n - 1, top_k_q), dtype=torch.float32, device=device)
    draft_q_ids = torch.zeros((pool, n - 1, top_k_q), dtype=torch.int32, device=device)
    draft_q_slot = torch.full((pool, n), -1, dtype=torch.int32, device=device)
    draft_q_pos = torch.zeros((pool, n), dtype=torch.int32, device=device)

    # Req 0 (pool 2): standard sparse rows with exact hints.
    for s, cand_id in enumerate((100, 200, 210)):
        ids = torch.arange(cand_id, cand_id + top_k_q, dtype=torch.int32, device=device)
        probs = torch.linspace(1.0, 0.1, top_k_q, dtype=torch.float32, device=device)
        probs = probs / probs.sum()
        draft_q[2, s] = probs
        draft_q_ids[2, s] = ids
        draft_q_slot[2, s + 1] = s
        draft_q_pos[2, s + 1] = 0

    # Req 1 (pool 5): deliberately wrong pos hints (force scan), q_ids[s, 17] = cand.
    for s, cand_id in enumerate((300, 301, 302)):
        ids = torch.arange(
            cand_id - 17, cand_id - 17 + top_k_q, dtype=torch.int32, device=device
        )
        probs = torch.full(
            (top_k_q,), 1.0 / top_k_q, dtype=torch.float32, device=device
        )
        draft_q[5, s] = probs
        draft_q_ids[5, s] = ids
        draft_q_slot[5, s + 1] = s
        draft_q_pos[5, s + 1] = 3  # Wrong hint; true lane is 17

    # Req 2 (pool 7): all slots stay -1 (no proposal).

    # Req 3 (pool 9): one-hot q(42) = 1.0 -> zero residual -> target fallback picks 42.
    draft_q[9, 0, 0] = 1.0
    draft_q_ids[9, 0, 0] = 42
    draft_q_slot[9, 1] = 0
    draft_q_pos[9, 1] = 0

    # Req 4 (pool 11): sparse q on candidate-overflow fallback row.
    draft_q[11, 0, :top_k_q] = 1.0 / top_k_q
    draft_q_ids[11, 0, :top_k_q] = torch.arange(
        0, top_k_q, dtype=torch.int32, device=device
    )
    draft_q_slot[11, 1] = 0
    draft_q_pos[11, 1] = 5

    # Req 5 (pool 14): fallback row with q == p on 0..9 (zero residual -> target fallback).
    draft_q[14, 0, :10] = 0.1
    draft_q_ids[14, 0, :10] = torch.arange(0, 10, dtype=torch.int32, device=device)
    draft_q_slot[14, 1] = 0
    draft_q_pos[14, 1] = 0

    # Req 6 (pool - 1 = 15): fallback row accepting all draft tokens -> bonus step
    # must not read past the end of draft_q_slot[pool - 1, n - 1].
    for s in range(n - 1):
        draft_q[pool - 1, s, :top_k_q] = 1.0 / top_k_q
        draft_q_ids[pool - 1, s, :top_k_q] = torch.arange(
            0, top_k_q, dtype=torch.int32, device=device
        )
        draft_q_slot[pool - 1, s + 1] = s
        draft_q_pos[pool - 1, s + 1] = s

    got_pred = torch.full((rows,), -1, dtype=torch.int32, device=device)
    got_idx = torch.full((bs, n), -1, dtype=torch.int32, device=device)
    got_len = torch.zeros((bs,), dtype=torch.int32, device=device)
    fused_small_k_chain_verify(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        candidates=candidates,
        coins=coins,
        final_coins=final_coins,
        draft_probs=None,
        draft_pool_indices=pool_idx,
        predicts=got_pred,
        accept_index=got_idx,
        accept_token_num=got_len,
        max_k=FUSED_SMALL_K_MAX_K,
        reject_draft_prob_threshold=1.01,
        seed_unscored_argmax=True,
        greedy_raw_logit_argmax=False,
        enable_pdl=False,
        draft_q=draft_q,
        draft_q_ids=draft_q_ids,
        draft_q_slot=draft_q_slot,
        draft_q_pos=draft_q_pos,
    )

    # Req 0: step 0 accepts 100, step 1 rejects 200 -> draws 205.
    assert got_len[0].item() == 1
    assert got_pred[0].item() == 100
    assert got_pred[1].item() == 205
    # Req 1: all 3 draft steps accepted (despite wrong hint) + bonus token 303.
    assert got_len[1].item() == 3
    assert got_pred[4:8].tolist() == [300, 301, 302, 303]
    # Req 2: slot == -1 -> rejects immediately and draws target token 400.
    assert got_len[2].item() == 0
    assert got_pred[8].item() == 400
    # Req 3: zero-residual degeneracy on fast path -> target fallback draws 42 (not vocab-1).
    assert got_len[3].item() == 0
    assert got_pred[12].item() == 42
    # Req 4: fallback path accepts step 0 (p(5)=1/20=0.05 > 0.25*(1/24)=0.0104), rejects step 1 (slot=-1).
    assert got_len[4].item() == 1
    assert got_pred[16].item() == 5
    assert 0 <= got_pred[17].item() < 20
    # Req 5: fallback path zero-residual degeneracy -> target fallback draws within 0..9 (not vocab-1).
    assert got_len[5].item() == 0
    assert 0 <= got_pred[20].item() < 10
    # Req 6: fallback path on last pool slot accepts all 3 draft tokens + bonus token 603.
    assert got_len[6].item() == 3
    assert got_pred[24:28].tolist() == [0, 1, 2, 603]

    # Compare dense-equivalent requests (Reqs 0, 1, 2, 4, 6) directly against dense fused_small_k_chain_verify.
    dense_dp = torch.full((pool, n, vocab), 2.0, dtype=torch.float32, device=device)
    for slot_id in (2, 5, 11, pool - 1):
        for s in range(n - 1):
            qs = int(draft_q_slot[slot_id, s + 1].item())
            if qs >= 0:
                dense_dp[slot_id, s].zero_()
                dense_dp[slot_id, s].scatter_(
                    0, draft_q_ids[slot_id, qs].long(), draft_q[slot_id, qs]
                )
    ref_pred = torch.full((rows,), -1, dtype=torch.int32, device=device)
    ref_idx = torch.full((bs, n), -1, dtype=torch.int32, device=device)
    ref_len = torch.zeros((bs,), dtype=torch.int32, device=device)
    fused_small_k_chain_verify(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        candidates=candidates,
        coins=coins,
        final_coins=final_coins,
        draft_probs=dense_dp,
        draft_pool_indices=pool_idx,
        predicts=ref_pred,
        accept_index=ref_idx,
        accept_token_num=ref_len,
        max_k=FUSED_SMALL_K_MAX_K,
        reject_draft_prob_threshold=1.01,
        seed_unscored_argmax=True,
        greedy_raw_logit_argmax=False,
        enable_pdl=False,
        draft_q=None,
        draft_q_ids=None,
        draft_q_slot=None,
        draft_q_pos=None,
    )
    for req_i in (0, 1, 2, 4, 6):
        assert got_len[req_i].item() == ref_len[req_i].item()
        assert torch.equal(got_idx[req_i], ref_idx[req_i])
        al = int(ref_len[req_i].item())
        assert torch.equal(
            got_pred[req_i * n : req_i * n + al + 1],
            ref_pred[req_i * n : req_i * n + al + 1],
        )


def test_fused_small_k_chain_verify_sparse_draft_q_no_recompile_and_validation():
    """Verify sparse DraftTreeQ does not specialize on batch size or dq_top_k and validates inputs."""
    from tokenspeed_kernel.ops.sampling.triton.fused_small_k import (
        _small_k_bounds_kernel,
        _small_k_fallback_verify_kernel,
        _small_k_scan_kernel,
        _small_k_sparse_chain_verify_kernel,
        _small_k_verify_merge_renorm_kernel,
    )

    device = torch.device("cuda")
    vocab = 32768
    n = 4

    def _run(bs: int, top_k_q: int) -> None:
        rows = bs * n
        logits = torch.randn((rows, vocab), dtype=torch.bfloat16, device=device)
        temps = torch.full((rows,), 0.7, dtype=torch.float32, device=device)
        top_ks = torch.full((rows,), 20, dtype=torch.int32, device=device)
        top_ps = torch.full((rows,), 0.95, dtype=torch.float32, device=device)
        candidates = torch.zeros((bs, n), dtype=torch.int32, device=device)
        coins = torch.full((bs, n), 0.5, dtype=torch.float32, device=device)
        final_coins = torch.full((bs,), 0.5, dtype=torch.float32, device=device)
        dq = torch.full(
            (bs, n - 1, top_k_q), 1.0 / top_k_q, dtype=torch.float32, device=device
        )
        dq_ids = (
            torch.arange(top_k_q, dtype=torch.int32, device=device)
            .view(1, 1, top_k_q)
            .expand(bs, n - 1, top_k_q)
            .contiguous()
        )
        dq_slot = torch.full((bs, n), -1, dtype=torch.int32, device=device)
        dq_slot[:, 1:] = torch.arange(n - 1, dtype=torch.int32, device=device)
        dq_pos = torch.zeros((bs, n), dtype=torch.int32, device=device)
        pool_idx = torch.arange(bs, dtype=torch.int32, device=device)
        fused_small_k_chain_verify(
            logits=logits,
            temperatures=temps,
            top_ks=top_ks,
            top_ps=top_ps,
            candidates=candidates,
            coins=coins,
            final_coins=final_coins,
            draft_probs=None,
            draft_pool_indices=pool_idx,
            predicts=torch.empty((rows,), dtype=torch.int32, device=device),
            accept_index=torch.full((bs, n), -1, dtype=torch.int32, device=device),
            accept_token_num=torch.empty((bs,), dtype=torch.int32, device=device),
            max_k=FUSED_SMALL_K_MAX_K,
            reject_draft_prob_threshold=1.01,
            seed_unscored_argmax=False,
            greedy_raw_logit_argmax=False,
            enable_pdl=False,
            draft_q=dq,
            draft_q_ids=dq_ids,
            draft_q_slot=dq_slot,
            draft_q_pos=dq_pos,
        )

    # Warm once, then vary both bs and top_k_q under assert_no_triton_compile.
    _run(bs=2, top_k_q=16)
    torch.cuda.synchronize()
    with assert_no_triton_compile(
        _small_k_bounds_kernel,
        _small_k_scan_kernel,
        _small_k_verify_merge_renorm_kernel,
        _small_k_sparse_chain_verify_kernel,
        _small_k_fallback_verify_kernel,
    ):
        _run(bs=1, top_k_q=32)
        _run(bs=5, top_k_q=96)
        _run(bs=8, top_k_q=128)
        torch.cuda.synchronize()

    # Passing both dense draft_probs and sparse draft_q (or neither) raises ValueError.
    rows = n
    logits = torch.zeros((rows, vocab), dtype=torch.bfloat16, device=device)
    temps = torch.ones((rows,), dtype=torch.float32, device=device)
    top_ks = torch.full((rows,), 20, dtype=torch.int32, device=device)
    top_ps = torch.ones((rows,), dtype=torch.float32, device=device)
    candidates = torch.zeros((1, n), dtype=torch.int32, device=device)
    coins = torch.full((1, n), 0.5, dtype=torch.float32, device=device)
    final_coins = torch.full((1,), 0.5, dtype=torch.float32, device=device)
    dp = torch.zeros((1, n, vocab), dtype=torch.float32, device=device)
    dq = torch.zeros((1, n - 1, 8), dtype=torch.float32, device=device)
    dq_ids = torch.zeros((1, n - 1, 8), dtype=torch.int32, device=device)
    dq_slot = torch.full((1, n), -1, dtype=torch.int32, device=device)
    dq_pos = torch.zeros((1, n), dtype=torch.int32, device=device)
    common = dict(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        candidates=candidates,
        coins=coins,
        final_coins=final_coins,
        draft_pool_indices=None,
        predicts=torch.empty((rows,), dtype=torch.int32, device=device),
        accept_index=torch.full((1, n), -1, dtype=torch.int32, device=device),
        accept_token_num=torch.empty((1,), dtype=torch.int32, device=device),
        max_k=FUSED_SMALL_K_MAX_K,
        reject_draft_prob_threshold=1.01,
        seed_unscored_argmax=False,
        greedy_raw_logit_argmax=False,
        enable_pdl=False,
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        fused_small_k_chain_verify(
            **common,
            draft_probs=dp,
            draft_q=dq,
            draft_q_ids=dq_ids,
            draft_q_slot=dq_slot,
            draft_q_pos=dq_pos,
        )
    with pytest.raises(ValueError, match="either draft_probs or sparse"):
        fused_small_k_chain_verify(
            **common,
            draft_probs=None,
            draft_q=None,
            draft_q_ids=None,
            draft_q_slot=None,
            draft_q_pos=None,
        )
    with pytest.raises(ValueError, match="must all be provided together"):
        fused_small_k_chain_verify(
            **common,
            draft_probs=None,
            draft_q=dq,
            draft_q_ids=None,
            draft_q_slot=None,
            draft_q_pos=None,
        )
