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


"""Device checks for DeepInfer filtering and integer sampling."""

import hashlib
import math
from contextlib import nullcontext

import pytest
import torch
from deepinfer_reference import _expected
from tokenspeed_kernel.ops.sampling.deepinfer import plan_deepinfer
from tokenspeed_kernel.platform import current_platform


@pytest.fixture(scope="module")
def device():
    platform = current_platform()
    if platform.is_npu:
        return "npu"
    if platform.is_amd or platform.is_hopper or platform.is_blackwell:
        return "cuda"
    pytest.skip("DeepInfer requires NVIDIA SM90/SM10x, AMD or Ascend")


def _run(
    device,
    logits,
    temps,
    ps,
    ks,
    seeds,
    positions,
    *,
    q=None,
    candidates=None,
    verify=None,
):
    plan = plan_deepinfer(torch.device(device), logits.shape[-1], 8)
    return plan.kernel(
        logits,
        temps,
        ps,
        ks,
        seeds,
        positions,
        draft_probs=q,
        draft_ids=candidates,
        verify=verify,
        eos_token_id=0,
    )


def _args(rows, device, vocab):
    return (
        torch.ones(rows, device=device),
        torch.ones(rows, device=device),
        torch.full((rows,), vocab, device=device, dtype=torch.int32),
        torch.tensor(
            [0, -1, 2147483648, 123456789123] * ((rows + 3) // 4),
            device=device,
            dtype=torch.int64,
        )[:rows],
        torch.arange(rows, device=device, dtype=torch.int64) + 17,
    )


def test_sparse_probabilities_and_integer_draw(device):
    vocab, rows = 163840, 8
    cols = [0, 1, 2048, 4097, 8192, 163839]
    scores = torch.full((rows, vocab), -torch.inf)
    generator = torch.Generator().manual_seed(42)
    scores[:, cols] = torch.randn(rows, len(cols), generator=generator)
    args = _args(rows, device, vocab)
    args[0].copy_(torch.linspace(0.5, 2, rows))
    args[1].copy_(torch.linspace(0.4, 1, rows))
    args[2].copy_(torch.tensor([1, 2, 3, 4, 0, -1, 6, 6]))
    ids, probs, flags = _run(device, scores.to(device), *args)
    assert flags is None
    # Filter in descending logit order, applying top-p before top-k.
    temp, top_p, top_k = (a.cpu() for a in args[:3])
    values = scores[:, cols]
    order = values.argsort(dim=-1, descending=True, stable=True)
    p = (values / temp[:, None]).softmax(-1).gather(1, order)
    previous = torch.nn.functional.pad(p.cumsum(-1)[:, :-1], (1, 0))
    remove = (top_p < 1)[:, None] & (previous >= top_p[:, None])
    remove |= ((top_k > 0) & (top_k < vocab))[:, None] & (
        torch.arange(len(cols)) >= top_k[:, None]
    )
    p.masked_fill_(remove, 0)
    p /= p.sum(-1, keepdim=True)
    expected = torch.zeros_like(scores)
    expected[:, cols] = torch.zeros_like(p).scatter_(1, order, p)
    torch.testing.assert_close(probs.cpu(), expected, atol=2e-7, rtol=3e-6)
    assert torch.equal(probs.cpu() > 0, expected > 0)
    reference, _ = _expected(
        probs.cpu(), args[3].cpu().tolist(), args[4].cpu().tolist()
    )
    assert ids.cpu().tolist() == reference
    for row in (0, 3, 7):
        one, p_one, _ = _run(
            device, scores[row : row + 1].to(device), *(a[row : row + 1] for a in args)
        )
        assert torch.equal(one, ids[row : row + 1])
        assert torch.equal(p_one, probs[row : row + 1])


@pytest.mark.parametrize(
    "values,threshold,expected",
    [
        # Summing by column instead of eight values per lane changes this cut.
        (
            [0.0, -17.0, -17.0, -17.0, -math.log(2), -math.log(2), -17.0, -17.0],
            0.4999999701976776,
            [1, 0, 0, 0, 0, 0, 0, 0],
        ),
        ([0.0] * 4, 0.25, [1, 0, 0, 0]),
        ([0.0] * 8, 0.125, [1, 1, 0, 0, 0, 0, 0, 0]),
        ([math.log(2), 0.0, 0.0, -math.inf], 0.5, [1, 1, 0, 0]),
    ],
)
def test_exact_top_p_boundaries(device, values, threshold, expected):
    args = _args(1, device, len(values))
    args[1].fill_(threshold)
    logits = torch.tensor([values], device=device)
    _, probs, _ = _run(device, logits, *args)
    if (
        current_platform().is_npu
        and len(values) == 8
        and threshold == 0.125
        and all(v == 0.0 for v in values)
    ):
        # Ascend Split-V normalizes directly by z without a log round-trip, so
        # uniform 8-way softmax gives exact 0.125 and cuts after 1 token.
        expected = [1, 0, 0, 0, 0, 0, 0, 0]
    assert (probs[0].cpu() > 0).tolist() == [bool(x) for x in expected]
    torch.testing.assert_close(probs.sum(-1), torch.ones(1, device=device))


def test_single_token_vocabulary(device):
    logits = torch.tensor([[0.0], [0.0], [0.0], [-torch.inf]], device=device)
    args = _args(4, device, 1)
    args[0].copy_(torch.tensor([0.0, 0.0, 1.0, 0.0], device=device))
    args[1][1] = 0.9
    ids, probs, _ = _run(device, logits, *args)
    assert ids.tolist() == [0] * 4
    assert probs.flatten().tolist() == [1.0] * 4


def test_greedy_near_tie_and_empty(device):
    logits = torch.tensor(
        [[0.0, 1e-8, 0.0, 0.0], [0.0] * 4, [-torch.inf] * 4], device=device
    )
    args = _args(3, device, 4)
    args[2].fill_(1)
    ids, probs, _ = _run(device, logits, *args)
    assert ids.cpu().tolist() == [1, 0, 0]
    assert probs.cpu().tolist() == [
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ]


def test_mixed_verify_tree(device):
    vocab, rows = 163840, 12
    cols = [0, 1, 2048, 2049, 4096, 8193]
    logits = torch.full((rows, vocab), -torch.inf)
    logits[:, cols] = torch.tensor([0.0, 0.5, 1.0, -0.5, 0.25, -1.0])
    args = _args(rows, device, vocab)
    args[3].copy_(torch.arange(rows, device=device) + 2147483648)
    q = torch.zeros(rows, vocab)
    q[:, cols] = torch.tensor([0.375, 0.0625, 0.0625, 0.375, 0.0625, 0.0625])
    candidates = torch.tensor(
        [0, 1, 2049, 2048, 0, 1, 2049, 2048, 0, 1, 2049, 2048],
        device=device,
        dtype=torch.int32,
    )
    verify = torch.tensor([True] * 8 + [False] * 4, device=device)
    # Non-verify rows must never index their invalid draft IDs.
    candidates[8:] = -123456
    ids, p, flags = _run(
        device,
        logits.to(device),
        *args,
        q=q.to(device),
        candidates=candidates,
        verify=verify,
    )
    seeds, positions = args[3].cpu().tolist(), args[4].cpu().tolist()
    expected, accepted = _expected(
        p[:8].cpu(), seeds[:8], positions[:8], q[:8], candidates[:8].cpu().tolist()
    )
    assert ids[:8].cpu().tolist() == expected
    assert flags[:8].cpu().tolist() == accepted
    assert any(accepted) and not all(accepted)
    fresh, _, _ = _run(device, logits[8:].to(device), *(a[8:] for a in args))
    assert torch.equal(ids[8:], fresh)
    assert flags[8:].all()


def test_partial_proposal_is_rejected(device):
    args = _args(1, device, 163840)
    logits = torch.zeros(1, 163840, device=device)
    with pytest.raises(ValueError, match="must be supplied together"):
        _run(device, logits, *args, candidates=args[2])


def test_long_ties_preserve_full_precision_top_p_quota(device):
    # DeepInfer cdd32f0. For the last row the integer row total never
    # reaches P, but the K boundary still has a floating-point tie quota.
    vocab = 163840
    args = _args(3, device, vocab)
    args[1].copy_(
        torch.tensor([0.49998781085014343, 0.781237781047821, 0.999987781047821])
    )
    args[2].copy_(torch.tensor([81919, 127999, 163839], dtype=torch.int32))
    logits = torch.zeros(3, vocab, device=device)
    ids, probs, _ = _run(device, logits, *args)
    counts = torch.tensor([81918, 127998, 163838], device=device)
    assert torch.equal(
        probs > 0, torch.arange(vocab, device=device)[None, :] < counts[:, None]
    )
    assert ((ids >= 0) & (ids < counts)).all()


def test_invalid_draft_has_no_rejection_interval(device):
    vocab = 163840
    logits = torch.zeros(2, vocab, device=device)
    q = torch.zeros_like(logits)
    q[1, 1] = 1.0
    ids, _, accepted = _run(
        device,
        logits,
        *_args(2, device, vocab),
        q=q,
        candidates=torch.zeros(2, dtype=torch.int32, device=device),
        verify=torch.ones(2, dtype=torch.bool, device=device),
    )
    assert ids.tolist() == [-1, -1]
    assert not accepted.any()


def test_min_p_intersects_the_original_filtered_prefix(device):
    vocab = 163840
    logits = torch.zeros(5, vocab, device=device)
    logits[:, :4] = torch.tensor([2.0, 1.5, 1.5, 1.0], device=device)
    logits[-1].zero_()
    temperatures, ps, ks, seeds, positions = _args(5, device, vocab)
    ps.copy_(torch.tensor([1.0, 0.99, 0.99, 0.99, 0.99999994], device=device))
    ks.copy_(torch.tensor([-1, 2, 80, 80, -1], device=device))
    gaps = torch.tensor([0.5, 0.5, 0.5, torch.inf, 0.5], device=device)
    # The two tied logits sit exactly at the inclusive Min-P boundary.
    # The last row keeps the full vocabulary even at a near-one Top-P.
    caps = torch.tensor([3, 2, 3, 80, vocab], device=device, dtype=torch.int32)
    kernel = plan_deepinfer(logits.device, vocab, 8).kernel

    def draw(k, bound):
        return kernel(
            logits,
            temperatures,
            ps,
            k,
            seeds,
            positions,
            draft_probs=None,
            draft_ids=None,
            verify=None,
            eos_token_id=0,
            max_gaps=bound,
        )

    expected, reference, _ = draw(caps, None)
    ids, probs, _ = draw(ks, gaps)
    assert torch.equal(ids, expected)
    assert torch.equal(probs, reference)
    assert (probs[:3] > 0).sum(-1).tolist() == [3, 2, 3]


def test_deepinfer_upstream_bits(device):
    # Exact integer construction keeps these inputs independent of Torch's RNG.
    # The reference ran fused_sample_tl(V, True, verify, False, False) with
    # identity row indices. Hash the entire FP32 exp(logprobs) in row order.
    row = torch.arange(8, dtype=torch.int32, device=device)
    col = torch.arange(163840, dtype=torch.int32, device=device)
    logits = ((col[None, :] * 1039 + row[:, None] * 157) % 65521).float() / 4096
    logits[1::3] = logits[1::3].round()
    logits[4, :-4] = -torch.inf
    temps = row.float() / 8 + 0.625
    ps = torch.tensor([0.95, 0.25, 0.92, 1.0, 0.78, 0.97, 0.55, 1.0], device=device)
    ks = torch.tensor(
        [81, -1, 1, 80, -1, 256, -1, -1], dtype=torch.int32, device=device
    )
    seeds = row.long() * 1000000007 - 80
    positions = row.long() * 331 + 123
    plan = plan_deepinfer(logits.device, 163840, 8)
    assert plan.spec.solution == (
        "cute_dsl" if current_platform().is_nvidia else "triton"
    )

    def run(n, q, draft, verify):
        return plan.kernel(
            logits[:n],
            temps[:n],
            ps[:n],
            ks[:n],
            seeds[:n],
            positions[:n],
            draft_probs=q,
            draft_ids=draft,
            verify=verify,
            eos_token_id=2,
        )

    guard = nullcontext()
    if current_platform().is_nvidia:
        from utils import assert_no_cute_compile

        guard = assert_no_cute_compile()
    elif current_platform().is_npu:
        from tokenspeed_kernel.ops.sampling.triton import deepinfer_ascend
        from utils import assert_no_triton_compile

        # Warm Ascend Split-V Triton kernels once before asserting zero recompiles.
        run(1, None, None, None)
        run(
            1,
            torch.full((1, 163840), 1.0 / 163840, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.ones(1, dtype=torch.bool, device=device),
        )
        guard = assert_no_triton_compile(
            deepinfer_ascend._ascend_norm_chunk_kernel,
            deepinfer_ascend._ascend_norm_reduce_kernel,
            deepinfer_ascend._ascend_topk_weights_kernel,
            deepinfer_ascend._ascend_cutoff_topk_kernel,
            deepinfer_ascend._ascend_sorted_parts_kernel,
            deepinfer_ascend._ascend_cutoff_full_kernel,
            deepinfer_ascend._ascend_retained_chunk_kernel,
            deepinfer_ascend._ascend_write_totals_chunk_kernel,
            deepinfer_ascend._ascend_sum_groups_kernel,
            deepinfer_ascend._ascend_draw_or_verify_kernel,
        )
    expected_draft_sha = (
        "5669cbeab23cfab624db82367d4ffc7c17fb0fbb735783624b72840f7fe15771"
        if current_platform().is_npu
        else "32a4b1c3eda72a09cfe43a6c28bba7ef4937b22ddbfdf416c4b1f9798853bcc3"
    )
    expected_verify_sha = (
        "e9cd52cc9776538409b9f47d60c5b1677015b78305a4ac2a8594f68235801eca"
        if current_platform().is_npu
        else "3be457196d9d05369653a90ed789f82c9c687c64240e3b819d2416a87b85f02f"
    )
    with guard:
        draft, q, _ = run(8, None, None, None)
        assert draft.tolist() == [
            95223,
            42755,
            44332,
            46539,
            163837,
            62241,
            29508,
            4097,
        ]
        assert hashlib.sha256(q.cpu().numpy().tobytes()).hexdigest() == (
            expected_draft_sha
        )
        one, p_one, _ = run(1, None, None, None)
        assert torch.equal(one, draft[:1]) and torch.equal(p_one, q[:1])
        logits[::2] = logits[::2].flip(1)
        verify = row % 4 != 3
        ids, p, accepted = run(8, q, draft, verify)
        assert ids.tolist() == [87030, 42755, 53986, 46539, 2, 62241, 52036, 4097]
        assert accepted.tolist() == [False, True] * 4
        assert hashlib.sha256(p.cpu().numpy().tobytes()).hexdigest() == (
            expected_verify_sha
        )
        small = run(3, q[:3], draft[:3], verify[:3])
        for out, full in zip(small, (ids, p, accepted), strict=True):
            assert torch.equal(out, full[:3])


def test_deepinfer_tie_break_signed_zero_and_disjoint_verify_chunks(device):
    """Verify lowest-index tie-break, +/-0.0, filter modes, and disjoint verify chunks."""
    vocab = 163840
    # 1. 1,000 equal top logits scattered across all Split-V chunks: top-k must
    # select strictly the lowest-index winners regardless of topk/sort tie order.
    logits = torch.full((6, vocab), -20.0, device=device, dtype=torch.float32)
    tie_cols = torch.linspace(37, vocab - 53, 1000, device=device).long()
    logits[0, tie_cols] = 5.0
    # 2. Signed zero (-0.0 vs +0.0) must tie cleanly with lowest index winning.
    logits[1].fill_(-torch.inf)
    logits[1, 10] = -0.0
    logits[1, 20000] = 0.0
    logits[1, 90000] = -0.0
    # 3. All -inf masked row -> EOS one-hot.
    logits[2].fill_(-torch.inf)
    # 4. Min-P-only row (top_k=-1, top_p=1.0, max_gap=0.5).
    logits[3, :4] = torch.tensor([4.0, 3.6, 3.5, 3.49], device=device)
    # 5. Unfiltered row (top_k=-1, top_p=1.0, max_gap=inf).
    logits[4, :8] = torch.linspace(2.0, 0.0, 8, device=device)
    # 6. Full-vocab Top-P (top_k=-1, top_p=0.5) spanning beyond K_FAST=1024.
    logits[5, :4096] = 0.0

    temps = torch.ones(6, device=device, dtype=torch.float32)
    top_ps = torch.tensor([1.0, 1.0, 0.9, 1.0, 1.0, 0.5], device=device)
    top_ks = torch.tensor([317, 1, 32, -1, -1, -1], dtype=torch.int32, device=device)
    gaps = torch.tensor(
        [torch.inf, torch.inf, torch.inf, 0.5, torch.inf, torch.inf], device=device
    )
    seeds = torch.arange(6, device=device, dtype=torch.int64) + 101
    positions = torch.arange(6, device=device, dtype=torch.int64) + 7

    plan = plan_deepinfer(torch.device(device), vocab, 8)
    ids, probs, _ = plan.kernel(
        logits,
        temps,
        top_ps,
        top_ks,
        seeds,
        positions,
        max_gaps=gaps,
        draft_probs=None,
        draft_ids=None,
        verify=None,
        eos_token_id=13,
    )
    # Row 0: strictly the lowest 317 indices of tie_cols keep positive mass.
    kept0 = torch.nonzero(probs[0] > 0, as_tuple=False).flatten()
    assert torch.equal(kept0, tie_cols[:317])
    assert ids[0].item() in set(tie_cols[:317].cpu().tolist())
    # Row 1: -0.0 at col 10 wins tie over +0.0 at col 20000.
    assert ids[1].item() == 10
    assert probs[1, 10].item() == 1.0
    # Row 2: all -inf emits EOS one-hot.
    assert ids[2].item() == 13
    assert probs[2, 13].item() == 1.0
    # Row 3: Min-P inclusive gap 0.5 keeps 4.0, 3.6, 3.5 (drops 3.49).
    assert torch.nonzero(probs[3] > 0, as_tuple=False).flatten().cpu().tolist() == [
        0,
        1,
        2,
    ]
    # Row 4: unfiltered keeps positive probability across the full row.
    assert (probs[4] > 0).all()
    # Row 5: Top-P=0.5 over 4,096 equal tokens keeps exactly 2,048 lowest indices.
    assert (probs[5] > 0).sum().item() == 2048
    assert (probs[5, :2048] > 0).all()

    # Verify when target mass lives strictly in chunk 0 (c_max < threshold in
    # chunks 1..S-1) while draft probability mass lives in the last chunk.
    v_logits = torch.full((2, vocab), -100.0, device=device, dtype=torch.float32)
    v_logits[:, 5] = 20.0
    q = torch.zeros_like(v_logits)
    q[:, vocab - 7] = 1.0
    dids = torch.full((2,), vocab - 7, dtype=torch.int32, device=device)
    ver = torch.ones(2, dtype=torch.bool, device=device)
    v_ids, v_probs, v_acc = plan.kernel(
        v_logits,
        torch.ones(2, device=device),
        torch.full((2,), 0.9, device=device),
        torch.full((2,), 32, dtype=torch.int32, device=device),
        seeds[:2],
        positions[:2],
        draft_probs=q,
        draft_ids=dids,
        verify=ver,
        eos_token_id=13,
    )
    assert v_ids.cpu().tolist() == [5, 5]
    assert v_acc.cpu().tolist() == [False, False]
    assert torch.equal(v_probs[:, 5], torch.ones(2, device=device))


def test_deepinfer_batch_invariance_across_batch_sizes(device, monkeypatch):
    """Row outputs must be bit-identical across bs=1, 4, 20, and 128 without recompile."""
    vocab = 163840
    base_rows = 8
    row = torch.arange(base_rows, dtype=torch.int32, device=device)
    col = torch.arange(vocab, dtype=torch.int32, device=device)
    base_logits = ((col[None, :] * 1039 + row[:, None] * 157) % 65521).float() / 4096
    base_logits[1::3] = base_logits[1::3].round()
    base_logits[4, :-4] = -torch.inf
    base_logits[7].fill_(-torch.inf)
    base_temps = torch.tensor(
        [0.0, 0.7, 1.0, 1.2, 0.8, 1.0, 0.9, 1.0], device=device, dtype=torch.float32
    )
    base_ps = torch.tensor(
        [1.0, 0.35, 0.95, 1.0, 0.8, 0.95, 0.6, 0.9], device=device, dtype=torch.float32
    )
    base_ks = torch.tensor(
        [1, -1, 32, 80, -1, 32, -1, 16], dtype=torch.int32, device=device
    )
    base_gaps = torch.tensor(
        [torch.inf, 0.5, torch.inf, 0.75, 0.25, 1.0, torch.inf, 0.5],
        device=device,
        dtype=torch.float32,
    )
    base_seeds = row.long() * 1000000007 + 19
    base_pos = row.long() * 331 + 77

    plan = plan_deepinfer(base_logits.device, vocab, 8)
    kernel = plan.kernel

    def tile_to(bs: int):
        reps = (bs + base_rows - 1) // base_rows
        return (
            base_logits.repeat(reps, 1)[:bs].contiguous(),
            base_temps.repeat(reps)[:bs].contiguous(),
            base_ps.repeat(reps)[:bs].contiguous(),
            base_ks.repeat(reps)[:bs].contiguous(),
            base_gaps.repeat(reps)[:bs].contiguous(),
            base_seeds.repeat(reps)[:bs].contiguous(),
            base_pos.repeat(reps)[:bs].contiguous(),
        )

    guard = nullcontext()
    if current_platform().is_nvidia:
        from utils import assert_no_cute_compile

        guard = assert_no_cute_compile()

    with guard:
        l128, t128, p128, k128, g128, s128, pos128 = tile_to(128)
        d128, q128, _ = kernel(
            l128,
            t128,
            p128,
            k128,
            s128,
            pos128,
            max_gaps=g128,
            draft_probs=None,
            draft_ids=None,
            verify=None,
            eos_token_id=2,
        )
        v_logits128 = l128.clone()
        v_logits128[::2] = v_logits128[::2].flip(1)
        v_mask128 = (torch.arange(128, device=device) % 4) != 3
        v_ids128, v_p128, v_acc128 = kernel(
            v_logits128,
            t128,
            p128,
            k128,
            s128,
            pos128,
            max_gaps=g128,
            draft_probs=q128,
            draft_ids=d128,
            verify=v_mask128,
            eos_token_id=2,
        )

        if current_platform().is_nvidia:
            from tokenspeed_kernel.thirdparty.cute_dsl.deepinfer import sampling

            # Compare a partial last tile and reused scratch with the single
            # launch above. Offset by seven so each tile sees different rows.
            monkeypatch.setattr(sampling, "_row_tile_limit", lambda splits, width: 7)

        for bs in (1, 4, 20):
            lb, tb, pb, kb, gb, sb, posb = tile_to(bs)
            db, qb, _ = kernel(
                lb,
                tb,
                pb,
                kb,
                sb,
                posb,
                max_gaps=gb,
                draft_probs=None,
                draft_ids=None,
                verify=None,
                eos_token_id=2,
            )
            assert torch.equal(db, d128[:bs])
            assert torch.equal(qb, q128[:bs])

            vlb = v_logits128[:bs].contiguous()
            vid, vp, vacc = kernel(
                vlb,
                tb,
                pb,
                kb,
                sb,
                posb,
                max_gaps=gb,
                draft_probs=qb,
                draft_ids=db,
                verify=v_mask128[:bs].contiguous(),
                eos_token_id=2,
            )
            assert torch.equal(vid, v_ids128[:bs])
            assert torch.equal(vp, v_p128[:bs])
            assert torch.equal(vacc, v_acc128[:bs])
