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

"""CUDA top-p no-truncation normalization and reusable graph state."""

from contextlib import contextmanager

import pytest
import torch
from tokenspeed_kernel.numerics.torch.sampling import torch_topk_topp_renorm
from tokenspeed_kernel.ops.sampling import cuda as cuda_sampling
from tokenspeed_kernel.ops.sampling.cuda import (
    chain_speculative_sampling_target_only,
    fused_topk_topp_prepare,
    fused_topk_topp_renorm,
    fused_topk_topp_workspace_size,
)
from tokenspeed_kernel.ops.sampling.flashinfer import softmax
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.thirdparty.cuda.sampling_chain import (
    chain_speculative_sampling_target_only as flashinfer_chain_verify,
)
from tokenspeed_kernel.thirdparty.deepgemm import (
    _cublaslt_stream_workspace,
    cublaslt_gemm_nt_add_inplace,
    has_cublaslt_gemm_nt,
)
from tokenspeed_kernel.workspace import register_workspace_region
from utils import assert_no_triton_compile, recorded_triton_launches

pytestmark = pytest.mark.skipif(
    not current_platform().is_nvidia, reason="CUDA sampling kernels require NVIDIA"
)

_TOP_K_DISABLED = 1 << 30


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_compact_late_winners_and_dense_candidates(enable_pdl: bool) -> None:
    # Only one winner is in the first row's sample.
    # On the other row, every unsampled token beats the safe sample bound.
    vocab = 163840
    probs = torch.ones((2, vocab), device="cuda")
    probs[0, 0] = 4
    probs[0, -127:] = 2
    for start in range(0, vocab, vocab // 16):
        probs[1, start : start + 1024] = 0
    probs[1, -1] = 3
    probs /= probs.sum(-1, keepdim=True)
    ks = torch.tensor([40, 128], device="cuda", dtype=torch.int32)
    expected = torch.argsort(probs, dim=-1, descending=True, stable=True)
    actual = fused_topk_topp_renorm(
        probs,
        ks,
        torch.ones(2, device="cuda"),
        enable_pdl=enable_pdl,
        in_place_skip=False,
    )
    for row, k in enumerate((40, 128)):
        ids = actual[row].nonzero().flatten()
        assert torch.equal(ids, expected[row, :k].sort().values)


@pytest.mark.parametrize("src,dst", [(0, 0), (0, 1), (1, 0)])
def test_compact_rejects_overlapping_output(src: int, dst: int) -> None:
    storage = torch.ones(4097, device="cuda")
    ks = torch.tensor([40, _TOP_K_DISABLED], device="cuda", dtype=torch.int32)
    ps = torch.ones(2, device="cuda")
    with pytest.raises(Exception, match="must not overlap"):
        fused_topk_topp_renorm(
            storage[src : src + 4096].view(2, 2048),
            ks,
            ps,
            out=storage[dst : dst + 4096].view(2, 2048),
            in_place_skip=False,
        )
    assert (storage == 1).all()


def test_compact_empty_batch_and_invalid_vocab() -> None:
    assert fused_topk_topp_workspace_size(0, 2048) == 0
    with pytest.raises(Exception, match="invalid batch or vocabulary size"):
        fused_topk_topp_workspace_size(2, 0)
    out = fused_topk_topp_renorm(
        torch.empty((0, 2048), device="cuda"),
        torch.empty(0, dtype=torch.int32, device="cuda"),
        torch.empty(0, device="cuda"),
        in_place_skip=False,
    )
    assert out.shape == (0, 2048)


@pytest.mark.parametrize("vocab", [2047, 2048, 2049, 163840])
@pytest.mark.parametrize("in_place_skip", [False, True])
def test_compact_replay_changes_active_rows(vocab: int, in_place_skip: bool) -> None:
    # A previously skipped tile must not leak values on the next replay.
    ks = torch.tensor([2, 128, _TOP_K_DISABLED, 64], dtype=torch.int32, device="cuda")
    ps = torch.ones(4, device="cuda")
    storage = torch.empty(4 * vocab + 2, device="cuda")
    out = storage[1:-1].view(4, vocab)
    probs = out if in_place_skip else torch.empty_like(out)
    workspace = torch.empty(
        fused_topk_topp_workspace_size(4, vocab), device="cuda", dtype=torch.uint8
    )
    fused_topk_topp_prepare(probs.device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_topk_topp_renorm(
            probs, ks, ps, workspace=workspace, out=out, in_place_skip=in_place_skip
        )
    for step in range(4):
        ks.copy_(ks.roll(1))
        storage.fill_(-1)
        probs.zero_()
        start = 0 if step % 2 else vocab - 256
        probs[:, start : start + 256] = 1 / 256
        workspace.fill_(0xA5)
        graph.replay()
        count = ks.clamp_max(256)[:, None]
        offset = torch.arange(vocab, device="cuda") - start
        expected = ((offset >= 0) & (offset < count)).float() / count
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        assert storage[0] == -1 and storage[-1] == -1


@pytest.mark.parametrize("in_place_skip", [False, True])
@pytest.mark.parametrize("vocab", [1024, 163841])
def test_top_k_tied_boundary_and_late_winners(in_place_skip: bool, vocab: int) -> None:
    ks = torch.tensor([2, 3, 17, 32, 63, 127, 128], device="cuda", dtype=torch.int32)
    ps = torch.tensor([1, 0.5, 1, 0.5, 0.5, 1, 0.5], device="cuda")
    storage = torch.empty(ks.numel() * vocab + 1, device="cuda")
    probs = storage[1:].view(ks.numel(), vocab)
    workspace = torch.empty(
        fused_topk_topp_workspace_size(*probs.shape), device="cuda", dtype=torch.uint8
    )
    ids = torch.arange(vocab, device="cuda")
    # One more maximum than the largest K, all maxima, then winners at the
    # opposite end. Neither a truncated tie list nor stale slots are valid.
    for start, count in [(vocab - 129, 129), (0, vocab), (0, 129)]:
        probs.zero_()
        probs[:, start : start + count] = 1 / count
        kept = (ks * ps).ceil().int()[:, None]
        expected = ((ids >= start) & (ids < start + kept)).float() / kept
        workspace.fill_(0xA5)
        got = fused_topk_topp_renorm(
            probs, ks, ps, workspace=workspace, in_place_skip=in_place_skip
        )
        torch.testing.assert_close(got, expected, atol=0, rtol=2e-6)


@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize("in_place_skip", [False, True])
def test_top_p_ties_across_mask_words_and_tail(
    enable_pdl: bool, in_place_skip: bool
) -> None:
    # 33/1024 and 32/1024 share a coarse bucket. Only the former survive
    # P=0.375, including ties beyond the prefix that first crosses P.
    # The retained mass is exactly 1/2, so the reciprocal is exact too.
    vocab = 33 * 4096 + 4
    probs = torch.empty((2, vocab), device="cuda")
    out = probs if in_place_skip else torch.empty_like(probs)
    workspace = torch.empty(
        fused_topk_topp_workspace_size(2, vocab), device="cuda", dtype=torch.uint8
    )
    ks = torch.tensor([_TOP_K_DISABLED, 2], device="cuda", dtype=torch.int32)
    ps = torch.tensor([0.375, 1.0], device="cuda")
    fused_topk_topp_prepare(probs.device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_topk_topp_renorm(
            probs,
            ks,
            ps,
            workspace=workspace,
            out=out,
            enable_pdl=enable_pdl,
            in_place_skip=in_place_skip,
        )

    for step in range(4):
        row = step % 2
        winners = [0, 127, 128, 4095, 4096, 131071, 131072, vocab - 1]
        if row:
            winners = [i + 8192 for i in range(8)]
        probs.zero_()
        probs[row, winners] = 33 / 1024
        probs[row, 520] = 248 / 1024
        probs[1 - row, winners[:2]] = 1 / 4
        expected = probs * 2
        probs[:, 512:520] = 32 / 1024
        probs[:, 521:529] = 32 / 1024
        if not in_place_skip:
            out.fill_(float("nan"))
        workspace.fill_(0 if step < 2 else 0xFF)
        graph.replay()
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        ks.copy_(ks.flip(0))
        ps.copy_(ps.flip(0))


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_top_p_retains_distant_ties_across_probability_scales(enable_pdl: bool) -> None:
    # Half the mass lies in a top tie, including the last aligned group.
    # Even at P < 0.5 the tie cannot be split at a group or threshold edge.
    vocab = 16384
    sizes = [16, 32, 128, 512, 2048, 4096]
    probs = torch.zeros((len(sizes), vocab), device="cuda")
    expected = torch.zeros_like(probs)
    for row, size in enumerate(sizes):
        probs[row, : vocab // 2] = 1 / vocab
        probs[row, -size:] = 0.5 / size
        expected[row, -size:] = 1 / size
    ks = torch.full((len(sizes),), _TOP_K_DISABLED, device="cuda", dtype=torch.int32)
    ps = torch.tensor([0.125, 0.375, 0.25, 0.375, 0.25, 0.5], device="cuda")
    got = fused_topk_topp_renorm(
        probs, ks, ps, enable_pdl=enable_pdl, in_place_skip=False
    )
    torch.testing.assert_close(got, expected, atol=0, rtol=0)


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_top_p_small_batch_adjacent_cutoffs(enable_pdl: bool) -> None:
    # Only the last radix digit separates the two 1/8-scale values.
    # Move the budget one FP32 step across an exact cumulative mass.
    probs = torch.zeros((3, 163840), device="cuda")
    ids = [0, 8192, 131072, 163839]
    probs[:2, ids] = torch.tensor(
        [0.5, 0.25 - 2**-20, 0.125 + 2**-20, 0.125], device="cuda"
    )
    # Thread 0 visits one float4 every 512 tokens. All 256 small values
    # survive the cutoff but round away individually after the two peaks.
    # Summing the tail first would give 1 instead of 1 - 2**-18.
    lane = probs[2, ::512]
    lane[0] = 0.5
    lane[1] = 0.5 - 2**-18
    lane[2:258] = 2**-26
    ks = torch.full((3,), _TOP_K_DISABLED, dtype=torch.int32, device="cuda")
    ps = torch.tensor([0.875, 0.875 + 2**-24, 1 - 2**-24], device="cuda")
    got = fused_topk_topp_renorm(
        probs, ks, ps, enable_pdl=enable_pdl, in_place_skip=False
    )
    expected = probs[:2].clone()
    expected[0, 163839] = 0
    assert torch.equal(got[:2] > 0, expected > 0)
    torch.testing.assert_close(
        got[:2], expected / expected.sum(-1, keepdim=True), rtol=2e-6, atol=0
    )
    torch.testing.assert_close(got[2], probs[2] * (1 + 2**-18), rtol=0, atol=0)


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_top_p_mantissa_carry(enable_pdl: bool) -> None:
    # The first 4096 values have mass 0.75. Each mantissa is 2**22, so
    # their sum wraps the low word four times and leaves it exactly zero.
    probs = torch.full((2, 8192), 2**-14, device="cuda", dtype=torch.float32)
    probs[:, :4096] *= 3
    ks = torch.full((2,), _TOP_K_DISABLED, device="cuda", dtype=torch.int32)
    ps = torch.tensor([0.75, 0.75 + 2**-24], device="cuda", dtype=torch.float32)
    expected = probs.clone()
    expected[0, :4096] = 1 / 4096
    expected[0, 4096:] = 0
    got = fused_topk_topp_renorm(
        probs, ks, ps, enable_pdl=enable_pdl, in_place_skip=False
    )
    torch.testing.assert_close(got, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "rows,vocab",
    [(4, 8191), (32, 163840), (4, 4092), (4, 4100), (128, 248320), (192, 248320)],
)
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_uncut_rows_still_renormalize(rows: int, vocab: int, enable_pdl: bool) -> None:
    # This small FP32 mass error must be removed even when no tokens are cut.
    # All additions are exact, so the reference also pins the output rounding.
    probs = torch.zeros((rows, vocab), device="cuda", dtype=torch.float32)
    values = torch.tensor([0.5, 0.25, 0.125, 0.125 + 2**-20], device="cuda")
    probs[:, [0, 1, vocab // 2, vocab - 1]] = values
    original = probs.clone()
    inv = torch.tensor(1.0 / (1.0 + 2**-20), device="cuda", dtype=torch.float32)
    expected = probs * inv
    out = torch.full_like(probs, float("nan"))
    ks = torch.full((rows,), _TOP_K_DISABLED, device="cuda", dtype=torch.int32)
    ps = torch.ones(rows, device="cuda", dtype=torch.float32)
    got = fused_topk_topp_renorm(
        probs, ks, ps, out=out, enable_pdl=enable_pdl, in_place_skip=False
    )
    assert got.data_ptr() == out.data_ptr()
    assert torch.equal(probs, original)
    assert not torch.equal(got, original)
    torch.testing.assert_close(got, expected, atol=0, rtol=0)


@pytest.mark.parametrize("vocab,offset", [(8191, 0), (248320, 1)])
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_mixed_top_p_graph_reuses_workspace(
    vocab: int, offset: int, enable_pdl: bool
) -> None:
    torch.manual_seed(35)
    rows = 8
    storage = torch.empty(rows * vocab + offset, device="cuda")
    probs = storage[offset:].view(rows, vocab)
    probs.copy_(torch.softmax(torch.randn_like(probs) * 3, dim=-1))
    original = probs.clone()
    ks = torch.full((rows,), _TOP_K_DISABLED, device="cuda", dtype=torch.int32)
    ps = torch.full((rows,), 0.8, device="cuda", dtype=torch.float32)
    out = torch.empty_like(probs)
    workspace = torch.full(
        (fused_topk_topp_workspace_size(rows, vocab),),
        0xA5,
        dtype=torch.uint8,
        device="cuda",
    )
    fused_topk_topp_prepare(probs.device)

    def run() -> torch.Tensor:
        return fused_topk_topp_renorm(
            probs,
            ks,
            ps,
            workspace=workspace,
            out=out,
            enable_pdl=enable_pdl,
            in_place_skip=False,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
    stream.synchronize()

    # The same captured pointers transition from active radix to no radix,
    # mixed top-k/top-p/greedy rows, then back to active radix.
    for k_values, p_values in [
        ([_TOP_K_DISABLED] * rows, [0.8] * rows),
        ([_TOP_K_DISABLED] * rows, [1.0] * rows),
        (
            [1, _TOP_K_DISABLED, 64, _TOP_K_DISABLED, 128, 1, 2, _TOP_K_DISABLED],
            [1.0, 1.0, 1.0, 0.9, 0.7, 0.5, 0.8, 0.5],
        ),
        ([_TOP_K_DISABLED] * rows, [0.8] * rows),
    ]:
        ks.copy_(torch.tensor(k_values, dtype=torch.int32, device="cuda"))
        ps.copy_(torch.tensor(p_values, dtype=torch.float32, device="cuda"))
        out.fill_(float("nan"))
        graph.replay()
        actual = out.clone()
        eager = fused_topk_topp_renorm(
            probs, ks, ps, enable_pdl=enable_pdl, in_place_skip=False
        )
        reference = torch_topk_topp_renorm(probs, ks, ps)
        assert torch.equal(actual, eager)
        assert torch.equal(probs, original)
        torch.testing.assert_close(
            actual.sum(-1), torch.ones(rows, device="cuda"), atol=2e-6, rtol=0
        )
        assert ((actual > 0) != (reference > 0)).sum(-1).max().item() <= 1
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-4)
        uncut = (ks == _TOP_K_DISABLED) & (ps == 1)
        normalized = (
            probs[uncut].double() / probs[uncut].double().sum(-1, keepdim=True)
        ).float()
        torch.testing.assert_close(actual[uncut], normalized, atol=0, rtol=2e-6)


@pytest.mark.parametrize("bs", [1, 32, 48])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_uncut_graph_producer_and_verifier(
    bs: int, dtype: torch.dtype, enable_pdl: bool
) -> None:
    """Changing inputs must reach the verifier through the shortened radix path."""
    vocab, width = 248320, 4
    source = torch.full((bs * width, vocab), -torch.inf, dtype=dtype, device="cuda")
    source[:, [17, vocab - 5]] = 0
    logits = torch.empty_like(source)
    probs = torch.empty_like(source, dtype=torch.float32)
    normalized = torch.empty_like(probs)
    top_ks = torch.full(
        (bs * width,), _TOP_K_DISABLED, dtype=torch.int32, device="cuda"
    )
    top_ps = torch.ones(bs * width, device="cuda")
    candidates = torch.full((bs, width), 17, dtype=torch.int32, device="cuda")
    coins = torch.full((bs, width), 0.25, device="cuda")
    final_coins = torch.full((bs,), 0.75, device="cuda")
    predicts = torch.empty(bs * width, dtype=torch.int32, device="cuda")
    indices = torch.empty((bs, width), dtype=torch.int32, device="cuda")
    lengths = torch.empty(bs, dtype=torch.int32, device="cuda")
    workspace = torch.empty(
        fused_topk_topp_workspace_size(bs * width, vocab),
        dtype=torch.uint8,
        device="cuda",
    )
    fused_topk_topp_prepare(source.device)

    def run() -> None:
        predicts.fill_(-1)
        indices.fill_(-1)
        logits.copy_(source)
        softmax(logits, out=probs, enable_pdl=enable_pdl)
        fused_topk_topp_renorm(
            probs,
            top_ks,
            top_ps,
            workspace=workspace,
            out=normalized,
            enable_pdl=enable_pdl,
            in_place_skip=False,
        )
        # No intervening operation may serialize away the consumer's PDL wait.
        chain_speculative_sampling_target_only(
            predicts=predicts,
            accept_index=indices,
            accept_token_num=lengths,
            candidates=candidates,
            uniform_samples=coins,
            uniform_samples_for_final_sampling=final_coins,
            target_probs=normalized.view(bs, width, vocab),
            draft_probs=None,
            threshold_single=1.0,
            threshold_acc=1.0,
            deterministic=True,
            enable_pdl=enable_pdl,
            use_draft_prob=False,
            reject_draft_prob_threshold=1.0,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
    stream.synchronize()

    failures = []
    for step in range(16):
        first, second = 17 + step % 3, vocab - 5 - step % 3
        source.fill_(-torch.inf)
        source[:, [first, second]] = 0
        candidates.fill_(first)
        coins.fill_(0.25 if step % 2 == 0 else 0.75)
        expected_probs = torch.zeros_like(normalized)
        expected_probs[:, [first, second]] = 0.5
        expected_tokens = torch.full_like(predicts, -1).view(bs, width)
        expected_indices = torch.full_like(indices, -1)
        if step % 2 == 0:
            expected_tokens[:, :3] = first
            expected_tokens[:, 3] = second
            expected_indices.copy_(
                torch.arange(bs * width, device="cuda").view(bs, width)
            )
            expected_length = 3
        else:
            expected_tokens[:, 0] = second
            expected_indices[:, 0] = torch.arange(bs, device="cuda") * width
            expected_length = 0
        graph.replay()
        failures.append(
            torch.stack(
                [
                    (normalized != expected_probs).any(),
                    (predicts.view(bs, width) != expected_tokens).any(),
                    (indices != expected_indices).any(),
                    (lengths != expected_length).any(),
                ]
            )
        )
    assert not torch.stack(failures).any().item()


def _make_chain_verify_case(
    bs: int,
    num_draft: int,
    vocab: int,
    *,
    has_pool: bool,
    seed: int,
):
    """Build sparse draft/target distributions and edge rows for chain verify.

    Args:
        bs: Number of batch rows.
        num_draft: Chain width including the anchor column.
        vocab: Vocabulary width.
        has_pool: Whether to index ``draft_probs`` through ``pool_idx``.
        seed: Random seed for reproducible draws.

    Returns:
        Tuple of ``(cands, coins, final_coins, tp, dp, dp_rows, pool_idx)``.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    pool_rows = bs + 19 if has_pool else bs
    tp = torch.zeros((bs, num_draft, vocab), dtype=torch.float32, device="cuda")
    dp_rows = torch.zeros((bs, num_draft, vocab), dtype=torch.float32, device="cuda")
    k_nz = 32
    idxs = torch.randint(0, vocab, (bs, num_draft, k_nz), device="cuda", generator=gen)
    vals_t = torch.rand((bs, num_draft, k_nz), device="cuda", generator=gen)
    vals_t = vals_t / vals_t.sum(dim=-1, keepdim=True)
    tp.scatter_(-1, idxs, vals_t)
    vals_d = torch.rand((bs, num_draft, k_nz), device="cuda", generator=gen)
    vals_d = vals_d / vals_d.sum(dim=-1, keepdim=True)
    dp_rows.scatter_(-1, idxs, vals_d)
    # Exercise sentinel (>1.0), zero-residual (q == p), and zero-draft rows.
    dp_rows[0, 0, :] = 2.0
    if bs > 1:
        dp_rows[1, 0, :] = tp[1, 0, :]
    if bs > 2 and num_draft > 2:
        dp_rows[2, 1, :] = 2.0
    if bs > 3:
        dp_rows[3, 0, :] = 0.0
    if has_pool:
        pool_idx = torch.randperm(pool_rows, device="cuda", generator=gen)[:bs].to(
            torch.int32
        )
        dp = torch.zeros(
            (pool_rows, num_draft, vocab), dtype=torch.float32, device="cuda"
        )
        dp[pool_idx] = dp_rows
    else:
        pool_idx = None
        dp = dp_rows

    cands = torch.randint(0, vocab, (bs, num_draft), dtype=torch.int32, device="cuda")
    cands[:, 1:] = idxs[:, :-1, 0].to(torch.int32)
    coins = torch.rand(
        (bs, num_draft), dtype=torch.float32, device="cuda", generator=gen
    )
    final_coins = torch.rand((bs,), dtype=torch.float32, device="cuda", generator=gen)
    final_coins[0] = 0.0
    if bs > 1:
        final_coins[-1] = 0.99999994
    return cands, coins, final_coins, tp, dp, dp_rows, pool_idx


@pytest.mark.parametrize("vocab", [32768, 40965])
@pytest.mark.parametrize("num_draft", [2, 4, 5])
@pytest.mark.parametrize("has_pool", [False, True])
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_chain_verify_tiled_triton_matches_flashinfer(
    vocab: int, num_draft: int, has_pool: bool, enable_pdl: bool
) -> None:
    """Tiled Triton chain verify matches FlashInfer acceptance and law."""
    bs = 17
    cands, coins, final_coins, tp, dp, dp_rows, pool_idx = _make_chain_verify_case(
        bs, num_draft, vocab, has_pool=has_pool, seed=vocab + num_draft
    )
    dp_before = dp.clone()
    p_triton = torch.full((bs * num_draft,), -1, dtype=torch.int32, device="cuda")
    ai_triton = torch.full((bs, num_draft), -1, dtype=torch.int32, device="cuda")
    an_triton = torch.zeros((bs,), dtype=torch.int32, device="cuda")
    with recorded_triton_launches() as launched:
        chain_speculative_sampling_target_only(
            predicts=p_triton,
            accept_index=ai_triton,
            accept_token_num=an_triton,
            candidates=cands,
            uniform_samples=coins,
            uniform_samples_for_final_sampling=final_coins,
            target_probs=tp,
            draft_probs=dp,
            enable_pdl=enable_pdl,
            use_draft_prob=True,
            reject_draft_prob_threshold=1.0,
            draft_pool_indices=pool_idx,
        )
    assert "_triton_chain_verify_accept" in launched
    assert "_triton_chain_verify_tile_mass" in launched
    assert "_triton_chain_verify_sample" in launched
    assert torch.equal(dp, dp_before)

    p_ref = torch.full((bs * num_draft,), -1, dtype=torch.int32, device="cuda")
    ai_ref = torch.full((bs, num_draft), -1, dtype=torch.int32, device="cuda")
    an_ref = torch.zeros((bs,), dtype=torch.int32, device="cuda")
    flashinfer_chain_verify(
        predicts=p_ref,
        accept_index=ai_ref,
        accept_token_num=an_ref,
        candidates=cands,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=final_coins,
        target_probs=tp,
        draft_probs=dp_rows,
        enable_pdl=enable_pdl,
        use_draft_prob=True,
        reject_draft_prob_threshold=1.0,
    )
    assert torch.equal(an_triton, an_ref)
    assert torch.equal(ai_triton, ai_ref)
    p_triton_2d = p_triton.view(bs, num_draft)
    p_ref_2d = p_ref.view(bs, num_draft)
    # Row 0 is the sentinel row (draft_probs == 2.0) with final_coins[0] == 0.0:
    # a zero coin must select the first positive target token, never the last.
    assert int(an_triton[0].item()) == 0
    sentinel_pos = (tp[0, 0] > 0).nonzero(as_tuple=False).view(-1)
    assert sentinel_pos.numel() > 1
    assert int(p_triton_2d[0, 0].item()) == int(sentinel_pos[0].item())
    for row in range(bs):
        acc = int(an_triton[row].item())
        assert torch.equal(p_triton_2d[row, :acc], p_ref_2d[row, :acc])
        assert torch.equal(p_triton_2d[row, acc + 1 :], p_ref_2d[row, acc + 1 :])
        tok = int(p_triton_2d[row, acc].item())
        assert 0 <= tok < vocab
        q_row = tp[row, acc]
        if acc < num_draft - 1:
            d_row = torch.where(
                dp_rows[row, acc] > 1.0,
                torch.zeros_like(dp_rows[row, acc]),
                dp_rows[row, acc],
            )
            diff = torch.clamp(q_row - d_row, min=0.0)
        else:
            diff = q_row
        if diff.sum().item() > 0.0:
            assert diff[tok].item() > 0.0
        else:
            assert tok == vocab - 1


def test_chain_verify_tiled_triton_batch_invariant_and_no_recompile() -> None:
    """Verify tiled Triton chain verify is batch-invariant and graph-safe."""
    vocab, num_draft, max_bs = 32768, 4, 73
    cands, coins, final_coins, tp, dp, _, pool_idx = _make_chain_verify_case(
        max_bs, num_draft, vocab, has_pool=True, seed=91
    )
    # Row 0: non-sentinel row accepting step 0 (tok 19) and rejecting step 1
    # (tok 23) with a nonzero residual coin across multiple tiles.
    slot0 = int(pool_idx[0].item())
    dp[slot0].zero_()
    tp[0].zero_()
    cands[0] = torch.tensor([7, 19, 23, 29], dtype=torch.int32, device="cuda")
    tp[0, 0, 19] = 1.0
    dp[slot0, 0, 19] = 0.5
    dp[slot0, 1, 23] = 0.5
    tp[0, 1, [31, 8192 + 37, 16384 + 41, 24576 + 43]] = torch.tensor(
        [0.2, 0.3, 0.25, 0.25], dtype=torch.float32, device="cuda"
    )
    coins[0] = torch.tensor([0.25, 0.5, 0.5, 0.5], dtype=torch.float32, device="cuda")
    final_coins[0] = 0.43

    def run(bs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        predicts = torch.full((bs * num_draft,), -1, dtype=torch.int32, device="cuda")
        accept_index = torch.full((bs, num_draft), -1, dtype=torch.int32, device="cuda")
        accept_num = torch.zeros((bs,), dtype=torch.int32, device="cuda")
        chain_speculative_sampling_target_only(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_num,
            candidates=cands[:bs].contiguous(),
            uniform_samples=coins[:bs].contiguous(),
            uniform_samples_for_final_sampling=final_coins[:bs].contiguous(),
            target_probs=tp[:bs].contiguous(),
            draft_probs=dp,
            enable_pdl=False,
            use_draft_prob=True,
            reject_draft_prob_threshold=1.0,
            draft_pool_indices=pool_idx[:bs].contiguous(),
        )
        return predicts, accept_index, accept_num

    solo_p, solo_ai, solo_an = run(1)
    assert int(solo_an[0].item()) == 1
    assert solo_p[:2].tolist() == [19, 8192 + 37]
    kernels = (
        cuda_sampling._triton_chain_verify_accept,
        cuda_sampling._triton_chain_verify_tile_mass,
        cuda_sampling._triton_chain_verify_sample,
    )
    with assert_no_triton_compile(*kernels):
        full_p, full_ai, full_an = run(max_bs)
        assert torch.equal(full_p[:num_draft], solo_p)
        assert torch.equal(full_ai[:1], solo_ai)
        assert torch.equal(full_an[:1], solo_an)
        for bs in (1, 7, 16, 64, max_bs):
            pred, ai, an = run(bs)
            assert torch.equal(pred, full_p[: bs * num_draft])
            assert torch.equal(ai, full_ai[:bs])
            assert torch.equal(an, full_an[:bs])

        # Capture and replay with changed inputs under CUDA graph.
        g_bs = 16
        g_p = torch.full((g_bs * num_draft,), -1, dtype=torch.int32, device="cuda")
        g_ai = torch.full((g_bs, num_draft), -1, dtype=torch.int32, device="cuda")
        g_an = torch.zeros((g_bs,), dtype=torch.int32, device="cuda")
        g_cands = cands[:g_bs].clone()
        g_coins = coins[:g_bs].clone()
        g_final = final_coins[:g_bs].clone()
        g_tp = tp[:g_bs].clone()
        g_pool = pool_idx[:g_bs].clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_p.fill_(-1)
            g_ai.fill_(-1)
            chain_speculative_sampling_target_only(
                predicts=g_p,
                accept_index=g_ai,
                accept_token_num=g_an,
                candidates=g_cands,
                uniform_samples=g_coins,
                uniform_samples_for_final_sampling=g_final,
                target_probs=g_tp,
                draft_probs=dp,
                enable_pdl=False,
                use_draft_prob=True,
                reject_draft_prob_threshold=1.0,
                draft_pool_indices=g_pool,
            )
        graph.replay()
        assert torch.equal(g_p, full_p[: g_bs * num_draft])
        assert torch.equal(g_ai, full_ai[:g_bs])
        assert torch.equal(g_an, full_an[:g_bs])

        # Replay the same graph on a disjoint row slice from the full batch.
        shift = slice(g_bs, 2 * g_bs)
        g_cands.copy_(cands[shift])
        g_coins.copy_(coins[shift])
        g_final.copy_(final_coins[shift])
        g_tp.copy_(tp[shift])
        g_pool.copy_(pool_idx[shift])
        graph.replay()
        shift_ai = torch.where(
            full_ai[shift] >= 0, full_ai[shift] - g_bs * num_draft, -1
        )
        assert torch.equal(g_p, full_p[g_bs * num_draft : 2 * g_bs * num_draft])
        assert torch.equal(g_ai, shift_ai)
        assert torch.equal(g_an, full_an[shift])
        graph.reset()


def test_chain_verify_tiled_triton_uses_int64_pool_offsets() -> None:
    """Slot offsets exceeding 2^31 FP32 elements address the far end safely."""
    vocab, num_draft, bs = 32768, 4, 2
    pool_rows = (1 << 31) // (num_draft * vocab) + 2
    if torch.cuda.mem_get_info()[0] < 9 * (1 << 30):
        pytest.skip("requires 9 GiB free for a >2^31-element pool offset")
    draft_probs = None
    try:
        draft_probs = torch.empty(
            (pool_rows, num_draft, vocab), dtype=torch.float32, device="cuda"
        )
        assert (pool_rows - 1) * draft_probs.stride(0) > (1 << 31)
        pool_idx = torch.tensor([1, pool_rows - 1], dtype=torch.int32, device="cuda")
        draft_probs[pool_idx] = 0.0
        # Row 0 accepts step 0 (tok 10) and rejects step 1 (tok 20) to draw 25.
        draft_probs[1, 0, 10] = 0.5
        draft_probs[1, 1, 20] = 1.0
        # Row 1 at the far slot rejects step 0 (tok 11) and draws tok 32760.
        draft_probs[pool_rows - 1, 0, 11] = 1.0

        target_probs = torch.zeros(
            (bs, num_draft, vocab), dtype=torch.float32, device="cuda"
        )
        target_probs[0, 0, 10] = 1.0
        target_probs[0, 1, [20, 25]] = torch.tensor([0.2, 0.8], device="cuda")
        target_probs[1, 0, [11, 32760]] = torch.tensor([0.1, 0.9], device="cuda")

        cands = torch.tensor(
            [[0, 10, 20, 30], [0, 11, 21, 31]], dtype=torch.int32, device="cuda"
        )
        coins = torch.full((bs, num_draft), 0.5, dtype=torch.float32, device="cuda")
        final_coins = torch.full((bs,), 0.5, dtype=torch.float32, device="cuda")
        predicts = torch.full((bs * num_draft,), -1, dtype=torch.int32, device="cuda")
        accept_index = torch.full((bs, num_draft), -1, dtype=torch.int32, device="cuda")
        accept_num = torch.zeros((bs,), dtype=torch.int32, device="cuda")

        chain_speculative_sampling_target_only(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_num,
            candidates=cands,
            uniform_samples=coins,
            uniform_samples_for_final_sampling=final_coins,
            target_probs=target_probs,
            draft_probs=draft_probs,
            enable_pdl=False,
            use_draft_prob=True,
            reject_draft_prob_threshold=1.0,
            draft_pool_indices=pool_idx,
        )
        assert accept_num.tolist() == [1, 0]
        pred_2d = predicts.view(bs, num_draft)
        assert pred_2d[0, :2].tolist() == [10, 25]
        assert pred_2d[1, 0].item() == 32760
    finally:
        draft_probs = None
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


@pytest.mark.parametrize("threshold", [0.5, float("nan")])
def test_chain_verify_tiled_triton_rejects_invalid_threshold(
    threshold: float,
) -> None:
    """Invalid or NaN reject_draft_prob_threshold fails validation."""
    bs, num_draft, vocab = 4, 4, 32768
    cands, coins, final_coins, tp, dp, _, _ = _make_chain_verify_case(
        bs, num_draft, vocab, has_pool=False, seed=7
    )
    predicts = torch.full((bs * num_draft,), -1, dtype=torch.int32, device="cuda")
    accept_index = torch.full((bs, num_draft), -1, dtype=torch.int32, device="cuda")
    accept_num = torch.zeros((bs,), dtype=torch.int32, device="cuda")
    with pytest.raises(Exception, match="reject_draft_prob_threshold"):
        chain_speculative_sampling_target_only(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_num,
            candidates=cands,
            uniform_samples=coins,
            uniform_samples_for_final_sampling=final_coins,
            target_probs=tp,
            draft_probs=dp,
            enable_pdl=False,
            use_draft_prob=True,
            reject_draft_prob_threshold=threshold,
        )


def test_chain_verify_tiled_triton_boundary_draw_never_emits_masked_token() -> None:
    """Scan-miss boundary coins emit positive tokens; zero mass emits V - 1."""
    vocab, num_draft, bs = 32768, 2, 4
    tp = torch.zeros((bs, num_draft, vocab), dtype=torch.float32, device="cuda")
    dp = torch.zeros((bs, num_draft, vocab), dtype=torch.float32, device="cuda")
    # Row 0: four tiles with masses [0.5, 2^-25, 2^-25, 0.5 - 2^-24], coin 0.5,
    # and masked vocab - 1. Rounding inside tile 2 must never emit vocab - 1.
    tile_tokens = [10, 8192 + 10, 16384 + 10, 24576 + 10]
    tp[0, 0, tile_tokens] = torch.tensor(
        [0.5, 2.0**-25, 2.0**-25, 0.5 - 2.0**-24],
        dtype=torch.float32,
        device="cuda",
    )
    # Row 1 and Row 2: near-1.0 and 1.0 coins with masked vocab - 1.
    tp[1, 0, [100, 16400]] = torch.tensor([0.25, 0.75], device="cuda")
    tp[2, 0, [200, 24600]] = torch.tensor([0.4, 0.6], device="cuda")
    # Row 3: genuinely zero residual mass (q == p) must fall back to vocab - 1.
    tp[3, 0, 50] = 1.0
    dp[3, 0, 50] = 1.0
    # Force rejection at step 0 on every row by drafting a zero-target token.
    cands = torch.tensor(
        [[0, 1], [0, 1], [0, 1], [0, 1]], dtype=torch.int32, device="cuda"
    )
    coins = torch.full((bs, num_draft), 0.5, dtype=torch.float32, device="cuda")
    final_coins = torch.tensor(
        [0.5, 0.99999994, 1.0, 0.5], dtype=torch.float32, device="cuda"
    )
    predicts = torch.full((bs * num_draft,), -1, dtype=torch.int32, device="cuda")
    accept_index = torch.full((bs, num_draft), -1, dtype=torch.int32, device="cuda")
    accept_num = torch.zeros((bs,), dtype=torch.int32, device="cuda")

    chain_speculative_sampling_target_only(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_num,
        candidates=cands,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=final_coins,
        target_probs=tp,
        draft_probs=dp,
        enable_pdl=False,
        use_draft_prob=True,
        reject_draft_prob_threshold=1.0,
    )
    assert accept_num.tolist() == [0, 0, 0, 0]
    drawn = predicts.view(bs, num_draft)[:, 0].tolist()
    assert drawn[0] in tile_tokens
    assert tp[0, 0, drawn[0]].item() > 0.0
    assert drawn[1] == 16400
    assert drawn[2] == 24600
    assert drawn[3] == vocab - 1


def test_chain_verify_tiled_triton_coin_selects_expected_token_across_tiles() -> None:
    """Zero and nonzero coins select the exact CDF token across all tiles."""
    vocab, num_draft = 32768, 2
    # Exact dyadic residual weights across four 8192-wide tiles (total = 0.5).
    residual_tokens = [17, 4099, 8192 + 31, 16384 + 5, 16384 + 5000, 24576 + 9]
    residual_weights = [0.0625, 0.0625, 0.125, 0.0625, 0.0625, 0.125]
    # Coins sit strictly inside each token's CDF interval, off boundaries.
    residual_coins = [0.0, 0.1875, 0.375, 0.5625, 0.6875, 0.875]
    # Bonus-step row (acc == num_draft - 1) with exact 0.25 mass per tile.
    bonus_tokens = [23, 8192 + 41, 16384 + 59, 24576 + 71]
    bs = len(residual_tokens) + 1

    tp = torch.zeros((bs, num_draft, vocab), dtype=torch.float32, device="cuda")
    dp = torch.zeros((bs, num_draft, vocab), dtype=torch.float32, device="cuda")
    # Residual rows reject at step 0 (drafted tok 1 has q=0, p=0.5) and
    # include dominated tokens (q == p == 0.25) to test clamping and scaling.
    for row in range(len(residual_tokens)):
        dp[row, 0, 1] = 0.5
        tp[row, 0, [10, 8192 + 10]] = 0.25
        dp[row, 0, [10, 8192 + 10]] = 0.25
        tp[row, 0, residual_tokens] = torch.tensor(
            residual_weights, dtype=torch.float32, device="cuda"
        )
    # Bonus row accepts step 0 (tok 5 has q=1.0, p=0.5) and draws at step 1.
    tp[-1, 0, 5] = 1.0
    dp[-1, 0, 5] = 0.5
    tp[-1, 1, bonus_tokens] = 0.25

    cands = torch.zeros((bs, num_draft), dtype=torch.int32, device="cuda")
    cands[:-1, 1] = 1
    cands[-1, 1] = 5
    coins = torch.full((bs, num_draft), 0.5, dtype=torch.float32, device="cuda")
    final_coins = torch.tensor(
        [*residual_coins, 0.375], dtype=torch.float32, device="cuda"
    )
    predicts = torch.full((bs * num_draft,), -1, dtype=torch.int32, device="cuda")
    accept_index = torch.full((bs, num_draft), -1, dtype=torch.int32, device="cuda")
    accept_num = torch.zeros((bs,), dtype=torch.int32, device="cuda")

    chain_speculative_sampling_target_only(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_num,
        candidates=cands,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=final_coins,
        target_probs=tp,
        draft_probs=dp,
        enable_pdl=False,
        use_draft_prob=True,
        reject_draft_prob_threshold=1.0,
    )
    assert accept_num.tolist() == [*([0] * len(residual_tokens)), 1]
    pred_2d = predicts.view(bs, num_draft)
    assert pred_2d[:-1, 0].tolist() == residual_tokens
    assert pred_2d[-1].tolist() == [5, bonus_tokens[1]]

    p_ref = torch.full((bs * num_draft,), -1, dtype=torch.int32, device="cuda")
    ai_ref = torch.full((bs, num_draft), -1, dtype=torch.int32, device="cuda")
    an_ref = torch.zeros((bs,), dtype=torch.int32, device="cuda")
    flashinfer_chain_verify(
        predicts=p_ref,
        accept_index=ai_ref,
        accept_token_num=an_ref,
        candidates=cands,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=final_coins,
        target_probs=tp,
        draft_probs=dp,
        enable_pdl=False,
        use_draft_prob=True,
        reject_draft_prob_threshold=1.0,
    )
    assert torch.equal(predicts, p_ref)


@pytest.mark.filterwarnings("ignore:The CUDA Graph is empty:UserWarning")
def test_cublaslt_gemm_nt_add_inplace_cuda_graph_and_workspace_region() -> None:
    """Verify cuBLASLt capture guards, workspace region use, and replay."""
    if not has_cublaslt_gemm_nt():
        pytest.skip("requires deep_gemm.cublaslt_gemm_nt")

    gen = torch.Generator(device="cuda").manual_seed(23)
    m, n, k = 16, 4096, 64
    a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda", generator=gen)
    b = torch.randn((n, k), dtype=torch.bfloat16, device="cuda", generator=gen)
    base = torch.randn((m, n), dtype=torch.float32, device="cuda", generator=gen)
    out = torch.empty_like(base)

    entered: list[bool] = []

    @contextmanager
    def track_workspace():
        entered.append(True)
        yield

    guard = _cublaslt_stream_workspace()
    register_workspace_region(track_workspace)
    cold_stream = torch.cuda.Stream()
    stream = torch.cuda.Stream()
    try:
        cold_key = (torch.cuda.current_device(), int(cold_stream.cuda_stream))
        with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=cold_stream):
            with pytest.raises(RuntimeError, match="before graph capture"):
                out.copy_(base)
                cublaslt_gemm_nt_add_inplace(a, b, out)
        assert cold_key not in guard._initialized_streams
        assert not entered

        # Only a stream's first launch enters the workspace region.
        with torch.cuda.stream(stream):
            out.copy_(base)
            cublaslt_gemm_nt_add_inplace(a, b, out)
            out.copy_(base)
            cublaslt_gemm_nt_add_inplace(a, b, out)
        stream.synchronize()
        assert len(entered) == 1

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out.copy_(base)
            cublaslt_gemm_nt_add_inplace(a, b, out)
        assert len(entered) == 1

        for _ in range(2):
            a.normal_(std=0.25, generator=gen)
            base.normal_(generator=gen)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            eager = base.clone()
            with torch.cuda.stream(stream):
                cublaslt_gemm_nt_add_inplace(a, b, eager)
            stream.synchronize()
            torch.testing.assert_close(out, eager, atol=0, rtol=0)
        graph.reset()
    finally:
        register_workspace_region(None)
