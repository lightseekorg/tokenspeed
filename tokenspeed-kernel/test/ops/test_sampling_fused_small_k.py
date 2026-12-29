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
        enable_pdl=False,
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
    base = torch.zeros((1, vocab), dtype=torch.bfloat16, device=device)
    base[0, :5] = 4.0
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
    # With true Z_full, all 5 tokens survive uniformly (~1638 each); candidate-only would cut to 3.
    assert all(1350 <= counts[i] <= 1950 for i in range(5)), counts
    assert sum(counts[5:]) == 0, counts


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
            enable_pdl=False,
        )

    # Warm up once.
    run_both(4, 20, 0.95)
    torch.cuda.synchronize()
    with assert_no_triton_compile():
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
            enable_pdl=False,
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
        enable_pdl=False,
    )
    torch.cuda.synchronize()
    assert acc_len[0].item() == 3
    assert pred.tolist() == [123, 456, 789, 999]
