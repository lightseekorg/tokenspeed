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
from sampling_helpers import chain_tail_draws, crossing_tile_weights
from tokenspeed_kernel.numerics.torch.sampling import torch_topk_topp_renorm
from tokenspeed_kernel.ops.sampling import cuda as cuda_sampling
from tokenspeed_kernel.ops.sampling._deferred_target import (
    DEFERRED_TARGET_UNCUT,
    DeferredTargetProbs,
)
from tokenspeed_kernel.ops.sampling.block_verify import torch_block_verify
from tokenspeed_kernel.ops.sampling.cuda import (
    block_speculative_sampling_sparse_q,
    chain_speculative_sampling_sparse_q,
    chain_speculative_sampling_target_only,
    deferred_chain_verify_supports,
    fused_topk_topp_prepare,
    fused_topk_topp_renorm,
    fused_topk_topp_workspace_size,
)
from tokenspeed_kernel.ops.sampling.flashinfer import (
    softmax,
    softmax_batch_invariant,
    sparse_softmax_batch_invariant,
    try_verify_softmax,
    try_verify_softmax_deferred,
)
from tokenspeed_kernel.ops.sampling.triton.large_vocab_softmax import (
    _triton_softmax_pass1,
    _triton_softmax_pass2_deferred,
    triton_large_vocab_softmax_deferred,
)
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
    probs = torch.zeros((4, 163840), device="cuda")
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
    # Three live words for the same warp: pair words 0 and 3, then visit 31.
    # Interleaving the pair would add six small values before the first peak.
    # Word 3 rounds away after the peaks, but word 31 adds its mass in one go.
    words = probs[3, ::512].view(-1, 8)
    words[0, 6] = 0.5
    words[0, 7] = 0.5 - 2**-22
    words[3] = 2**-26
    words[31, 0] = 2**-23
    ks = torch.full((4,), _TOP_K_DISABLED, dtype=torch.int32, device="cuda")
    ps = torch.tensor([0.875, 0.875 + 2**-24, 1 - 2**-24, 1 - 2**-24], device="cuda")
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
    torch.testing.assert_close(got[3], probs[3] * (1 + 2**-23), rtol=0, atol=0)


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
        elif acc < num_draft - 1 and d_row[cands[row, acc + 1]] > 0 and q_row.max() > 0:
            assert tok == q_row.argmax().item()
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


def test_chain_verify_vocab_exceeds_tile_grid() -> None:
    """At 2048 tokens per tile, 2**27 tokens would require 65536 CTAs in grid.y."""
    if torch.cuda.mem_get_info()[0] < 2 * (1 << 30):
        pytest.skip("requires 1 GiB for two large vocabulary rows")
    vocab = 1 << 27
    probs = torch.zeros((1, 2, vocab), dtype=torch.float32, device="cuda")
    probs[0, 0, 1] = 1.0
    probs[0, 1, -2] = 1.0
    predicts = torch.full((2,), -1, dtype=torch.int32, device="cuda")
    chain_speculative_sampling_target_only(
        predicts=predicts,
        accept_index=torch.full((1, 2), -1, dtype=torch.int32, device="cuda"),
        accept_token_num=torch.empty(1, dtype=torch.int32, device="cuda"),
        candidates=torch.tensor([[0, 1]], dtype=torch.int32, device="cuda"),
        uniform_samples=torch.full((1, 2), 0.5, device="cuda"),
        uniform_samples_for_final_sampling=torch.full((1,), 0.5, device="cuda"),
        target_probs=probs,
        draft_probs=probs,
        use_draft_prob=True,
        reject_draft_prob_threshold=1.0,
    )
    assert predicts.tolist() == [1, vocab - 2]


@pytest.mark.parametrize("vocab", [1 << 27, (1 << 20) + 1])
def test_chain_sparse_q_large_vocab(vocab: int) -> None:
    """A full Q62 CDF would take 256 KiB. The odd size ends in a one-token tile."""
    if torch.cuda.mem_get_info()[0] < 2 * vocab * 4 + (1 << 30):
        pytest.skip("requires space for two large vocabulary rows")
    probs = torch.zeros((1, 2, vocab), dtype=torch.float32, device="cuda")
    probs[0, 0, 1] = 0.25
    probs[0, 0, 9] = 0.375
    probs[0, 0, -3] = 0.125
    probs[0, 0, -1] = 0.25
    probs[0, 1, -2] = 1.0
    predicts = torch.empty(2, dtype=torch.int32, device="cuda")
    accepted = torch.empty(1, dtype=torch.int32, device="cuda")

    # Reject ID 1. The residual has mass 0.75, with 0.375 in the first tile.
    # The last case accepts the draft and draws from the bonus row instead.
    for coin, final_coin, count, token in (
        (0.75, 0.25, 0, 9),
        (0.75, 0.5, 0, vocab - 3),  # Exact boundary triggers the FP64 rescan.
        (0.75, 0.625, 0, vocab - 3),
        (0.75, 0.875, 0, vocab - 1),
        (0.0, 0.5, 1, vocab - 2),
    ):
        chain_speculative_sampling_sparse_q(
            predicts=predicts,
            accept_index=torch.full((1, 2), -1, dtype=torch.int32, device="cuda"),
            accept_token_num=accepted,
            candidates=torch.tensor([[0, 1]], dtype=torch.int32, device="cuda"),
            uniform_samples=torch.full((1, 2), coin, device="cuda"),
            uniform_samples_for_final_sampling=torch.full(
                (1,), final_coin, device="cuda"
            ),
            target_probs=probs,
            draft_q=torch.ones((1, 1, 1), device="cuda"),
            draft_q_ids=torch.ones((1, 1, 1), dtype=torch.int32, device="cuda"),
            draft_q_slot=torch.tensor([[-1, 0]], dtype=torch.int32, device="cuda"),
            draft_q_pos=torch.zeros((1, 2), dtype=torch.int32, device="cuda"),
            deterministic=True,
        )
        assert accepted.item() == count
        assert predicts[count].item() == token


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


@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("use_draft_prob", [True, False])
def test_chain_verify_cuda_rounding_never_emits_masked_token(
    deterministic: bool,
    use_draft_prob: bool,
) -> None:
    """A rounded prefix must not leave the output at the masked last ID."""
    bs, width, vocab = 6, 8, 163840
    draft = torch.zeros((bs, width, vocab), dtype=torch.float32, device="cuda")
    draft[:, :, 3] = 1.0
    target = draft.clone()
    # Alternate immediate rejection and a full chain followed by a bonus draw.
    rows = torch.arange(bs, device="cuda")
    pos = (rows % 2) * (width - 1)
    target[rows, pos, 3] = 0.0
    # Separate the four weights across vector lanes. In FP32 the block sum
    # reaches 1, but the deterministic scan can round all four prefixes to u.
    u = 1.0 - 2.0**-24
    target[rows[:4], pos[:4], :16:4] = torch.tensor(
        [u, 3 * 2.0**-27, 3 * 2.0**-27, 2.0**-26], device="cuda"
    )
    # On a scan miss in the crossing tile, do not jump ahead to ID 5002.
    ids = torch.tensor([0, 1, 2, 4, 8, 12, 5000, 5001, 5002], device="cuda")
    target[rows[4:, None], pos[4:, None], ids] = crossing_tile_weights(
        "cuda", increment=3 * 2.0**-56
    )
    candidates = torch.full((bs, width), 3, dtype=torch.int32, device="cuda")
    predicts = torch.full_like(candidates, -1)
    accepted = torch.empty(bs, dtype=torch.int32, device="cuda")
    # Call the CUDA binding directly, bypassing the large-vocabulary Triton path.
    flashinfer_chain_verify(
        predicts=predicts.view(-1),
        accept_index=torch.full_like(candidates, -1),
        accept_token_num=accepted,
        candidates=candidates,
        # A zero coin must still reject a masked candidate in target-only mode.
        uniform_samples=torch.full(
            (bs, width), 0.5 if use_draft_prob else 0.0, device="cuda"
        ),
        uniform_samples_for_final_sampling=torch.tensor(
            [u, u, 1.0, 1.0, 0.5, 0.5], device="cuda"
        ),
        target_probs=target,
        draft_probs=draft if use_draft_prob else None,
        deterministic=deterministic,
        use_draft_prob=use_draft_prob,
        reject_draft_prob_threshold=1.0,
    )
    torch.testing.assert_close(accepted, pos.int())
    assert predicts[rows, pos].tolist() == [4, 4, 12, 12, 12, 12]


@pytest.mark.parametrize("backend", ["cuda", "tiled"])
def test_chain_verify_empty_residual_uses_target_mode(backend: str) -> None:
    """FP32 rounding can leave a real rejected proposal with no positive residual."""
    bs, width, vocab = 4, 8, 32772
    step = 4
    ulp = 2.0**-24
    target = torch.zeros((bs, width, vocab), dtype=torch.float32, device="cuda")
    target[:, :step, 2] = 1.0
    candidates = torch.full((bs, width), 2, dtype=torch.int32, device="cuda")
    candidates[:, step + 1] = 1
    # A mode before the rejected token, a tie across tiles, and a mode in
    # the partial final tile. The last row has no proposal at token 1.
    low, high = 4099, vocab - 2
    target[0, step, 0] = target[2, step, high] = 0.5 + ulp
    target[0, step, 1] = target[2, step, 1] = 0.5 - ulp
    target[1, step, [low, high]] = 0.5
    candidates[1, step + 1] = high
    target[3, step, 50] = 1.0
    draft = target.clone()
    draft[0, step, 1] = draft[2, step, 1] = 0.5
    draft[1, step, high] = 0.5 + ulp

    predicts = torch.full_like(candidates, -1)
    accepted = torch.empty(bs, dtype=torch.int32, device="cuda")
    verify = (
        flashinfer_chain_verify
        if backend == "cuda"
        else chain_speculative_sampling_target_only
    )
    with recorded_triton_launches() as launched:
        verify(
            predicts=predicts.view(-1),
            accept_index=torch.full_like(candidates, -1),
            accept_token_num=accepted,
            candidates=candidates,
            uniform_samples=torch.full((bs, width), 1.0 - ulp, device="cuda"),
            uniform_samples_for_final_sampling=torch.full((bs,), 0.5, device="cuda"),
            target_probs=target,
            draft_probs=draft.flip(0),
            draft_pool_indices=torch.arange(
                bs - 1, -1, -1, dtype=torch.int32, device="cuda"
            ),
            use_draft_prob=True,
            reject_draft_prob_threshold=2.0,
        )
    if backend == "tiled":
        assert "_triton_chain_verify_sample" in launched
    assert accepted.tolist() == [step] * bs
    assert predicts[:, :step].eq(2).all()
    assert predicts[:, step].tolist() == [0, low, high, vocab - 1]


@pytest.mark.parametrize("backend", ["cuda", "sparse", "tiled"])
def test_chain_verify_resolves_small_tail_probabilities(backend: str) -> None:
    """Resolve tiny weights both within the head tile and in distant tiles."""
    case = chain_tail_draws(
        "cuda",
        fixed_coin=False,
        crossing_ids=(4, 5, 8) if backend == "tiled" else (4, 8, 12),
    )
    bs, width = case.candidates.shape
    predicts = torch.full_like(case.candidates, -1)
    accepted = torch.empty(bs, dtype=torch.int32, device="cuda")
    if backend == "sparse":
        verify = chain_speculative_sampling_sparse_q
        # The fixture has at most six nonzero weights per draft row.
        q, ids = case.draft[:, :-1].topk(6)
        slots = torch.arange(-1, width - 1, device="cuda", dtype=torch.int32)
        slots = slots.expand(q.shape[0], -1).contiguous()
        proposal = dict(
            draft_q=q,
            draft_q_ids=ids.int(),
            draft_q_slot=slots,
            draft_q_pos=torch.full_like(slots, -1),
            deterministic=True,
        )
    else:
        verify = (
            flashinfer_chain_verify
            if backend == "cuda"
            else chain_speculative_sampling_target_only
        )
        proposal = dict(
            draft_probs=case.draft,
            use_draft_prob=True,
            reject_draft_prob_threshold=1.0,
        )
    with recorded_triton_launches() as launched:
        verify(
            predicts=predicts.view(-1),
            accept_index=torch.full_like(case.candidates, -1),
            accept_token_num=accepted,
            candidates=case.candidates,
            uniform_samples=torch.full((bs, width), 0.5, device="cuda"),
            uniform_samples_for_final_sampling=case.coins,
            target_probs=case.target,
            draft_pool_indices=case.slots,
            **proposal,
        )
    if backend == "tiled":
        assert "_triton_chain_verify_sample" in launched
    torch.testing.assert_close(accepted.cpu(), case.positions)
    drawn = predicts.cpu()[torch.arange(bs), case.positions]
    torch.testing.assert_close(drawn, case.expected)


def test_chain_verify_tiled_triton_boundary_draw_never_emits_masked_token() -> None:
    """Boundary draws select exact tokens and preserve the missing-proposal sentinel."""
    vocab, num_draft, bs = 32768, 2, 4
    tp = torch.zeros((bs, num_draft, vocab), dtype=torch.float32, device="cuda")
    dp = torch.zeros((bs, num_draft, vocab), dtype=torch.float32, device="cuda")
    # Row 0: the first nonempty tile after the 0.5 prefix must win.
    tile_tokens = [10, 8192 + 10, 16384 + 10, 24576 + 10]
    tp[0, 0, tile_tokens] = torch.tensor(
        [0.5, 2.0**-25, 2.0**-25, 0.5 - 2.0**-24],
        dtype=torch.float32,
        device="cuda",
    )
    # Row 1 and Row 2: near-1.0 and 1.0 coins with masked vocab - 1.
    tp[1, 0, [100, 16400]] = torch.tensor([0.25, 0.75], device="cuda")
    tp[2, 0, [200, 24600]] = torch.tensor([0.4, 0.6], device="cuda")
    # Row 3: both laws assign zero to the proposed ID, so keep the sentinel.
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
    assert drawn[0] == tile_tokens[1]
    assert drawn[1] == 16400
    assert drawn[2] == 24600
    assert drawn[3] == vocab - 1


def test_chain_verify_tiled_triton_coin_selects_expected_token_across_tiles() -> None:
    """Zero and nonzero coins select the exact CDF token across all tiles."""
    vocab, num_draft = 32768, 2
    # Exact dyadic residual weights in separated tiles (total = 0.5).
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


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.filterwarnings("ignore:The CUDA Graph is empty:UserWarning")
def test_cublaslt_gemm_nt_add_inplace_cuda_graph_and_workspace_region(
    out_dtype: torch.dtype,
) -> None:
    """Verify cuBLASLt capture guards, workspace region use, and replay."""
    if not has_cublaslt_gemm_nt():
        pytest.skip("requires deep_gemm.cublaslt_gemm_nt")

    gen = torch.Generator(device="cuda").manual_seed(23)
    m, n, k = 16, 4096, 64
    a = (
        torch.randint(-3, 4, (m, k), device="cuda", generator=gen).float() / 8.0
    ).bfloat16()
    b = (
        torch.randint(-3, 4, (n, k), device="cuda", generator=gen).float() / 8.0
    ).bfloat16()
    base = torch.randn((m, n), dtype=out_dtype, device="cuda", generator=gen)
    out = torch.empty_like(base)

    with pytest.raises(ValueError, match="FP32 or BF16"):
        cublaslt_gemm_nt_add_inplace(a, b, base.half())
    with pytest.raises(ValueError, match="BF16 operands"):
        cublaslt_gemm_nt_add_inplace(a.float(), b, out)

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
            a.copy_(
                (
                    torch.randint(-3, 4, (m, k), device="cuda", generator=gen).float()
                    / 8.0
                ).bfloat16()
            )
            base.normal_(generator=gen)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            eager = base.clone()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                cublaslt_gemm_nt_add_inplace(a, b, eager)
            stream.synchronize()
            torch.testing.assert_close(out, eager, atol=0, rtol=0)
            expected = (base.float() + a.float() @ b.float().T).to(out_dtype)
            tol = 1e-5 if out_dtype == torch.float32 else 2e-2
            torch.testing.assert_close(out, expected, atol=tol, rtol=tol)
        graph.reset()
    finally:
        register_workspace_region(None)


@pytest.mark.parametrize("vocab", [128, 4097, 40001, 163840])
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_chain_speculative_sampling_sparse_q_matches_dense(
    vocab: int, enable_pdl: bool
) -> None:
    """Two-stage sparse-Q verifier matches dense chain verifier bit-for-bit."""
    torch.manual_seed(vocab)
    bs, width, top_k, pool = 8, 8, 16, 16
    slots = torch.tensor([1, 3, 5, 7, 9, 11, 13, 15], dtype=torch.int32, device="cuda")
    draft_q = torch.zeros((pool, width - 1, top_k), dtype=torch.float32, device="cuda")
    draft_q_ids = torch.zeros(
        (pool, width - 1, top_k), dtype=torch.int32, device="cuda"
    )
    draft_q_slot = torch.full((pool, width), -1, dtype=torch.int32, device="cuda")
    draft_q_pos = torch.zeros((pool, width), dtype=torch.int32, device="cuda")
    dense_draft = torch.full(
        (pool, width, vocab), 2.0, dtype=torch.float32, device="cuda"
    )
    candidates = torch.zeros((bs, width), dtype=torch.int32, device="cuda")
    candidates[:, 0] = torch.randint(0, vocab, (bs,), dtype=torch.int32, device="cuda")
    target_logits = (
        torch.randn(bs, width, vocab, device="cuda", dtype=torch.float32) * 1.5
    )

    for b in range(bs):
        s = int(slots[b].item())
        if b == 0:
            # Sentinel / PD-landing row: draft_q_slot stays -1, dense_draft stays 2.0.
            continue
        for step in range(width - 1):
            c_ids = torch.randperm(vocab, device="cuda")[:top_k].to(torch.int32)
            c_scores = torch.randn(1, top_k, device="cuda", dtype=torch.float32) * 2.0
            c_probs = sparse_softmax_batch_invariant(
                c_ids.unsqueeze(0),
                c_scores,
                vocab_size=vocab,
                temperature=0.8,
                enable_pdl=enable_pdl,
            )[0]
            if b == 1:
                c_probs.zero_()
                c_probs[0] = 1.0
            draft_q[s, step] = c_probs
            draft_q_ids[s, step] = c_ids
            draft_q_slot[s, step + 1] = step
            chosen = 0 if b == 1 else int(torch.multinomial(c_probs, 1).item())
            draft_q_pos[s, step + 1] = chosen
            candidates[b, step + 1] = c_ids[chosen]
            dense_draft[s, step].zero_()
            dense_draft[s, step].scatter_(0, c_ids.long(), c_probs)
            if b == 2 or (b >= 3 and step < b - 2):
                target_logits[b, step, c_ids[chosen].long()] = 20.0
            elif b == 1 and step < 4:
                target_logits[b, step, c_ids[0].long()] = 20.0

    target_probs = softmax_batch_invariant(
        target_logits.view(bs * width, vocab),
        temperature=torch.ones(bs * width, device="cuda"),
        enable_pdl=enable_pdl,
    ).view(bs, width, vocab)
    u = torch.rand(bs, width, device="cuda", dtype=torch.float32)
    u_final = torch.rand(bs, device="cuda", dtype=torch.float32)

    p_ref = torch.full((bs * width,), -1, dtype=torch.int32, device="cuda")
    ai_ref = torch.full((bs, width), -1, dtype=torch.int32, device="cuda")
    at_ref = torch.zeros((bs,), dtype=torch.int32, device="cuda")
    flashinfer_chain_verify(
        predicts=p_ref,
        accept_index=ai_ref,
        accept_token_num=at_ref,
        candidates=candidates,
        uniform_samples=u,
        uniform_samples_for_final_sampling=u_final,
        target_probs=target_probs,
        draft_probs=dense_draft,
        threshold_single=1.0,
        threshold_acc=1.0,
        deterministic=True,
        enable_pdl=enable_pdl,
        use_draft_prob=True,
        reject_draft_prob_threshold=1.5,
        draft_pool_indices=slots,
    )

    p_sp = torch.full((bs * width,), -1, dtype=torch.int32, device="cuda")
    ai_sp = torch.full((bs, width), -1, dtype=torch.int32, device="cuda")
    at_sp = torch.zeros((bs,), dtype=torch.int32, device="cuda")
    chain_speculative_sampling_sparse_q(
        predicts=p_sp,
        accept_index=ai_sp,
        accept_token_num=at_sp,
        candidates=candidates,
        uniform_samples=u,
        uniform_samples_for_final_sampling=u_final,
        target_probs=target_probs,
        draft_q=draft_q,
        draft_q_ids=draft_q_ids,
        draft_q_slot=draft_q_slot,
        draft_q_pos=draft_q_pos,
        deterministic=True,
        enable_pdl=enable_pdl,
        draft_pool_indices=slots,
    )
    assert torch.equal(p_sp, p_ref)
    assert torch.equal(ai_sp, ai_ref)
    assert torch.equal(at_sp, at_ref)
    assert at_sp[0].item() == 0
    assert at_sp[2].item() == width - 1


def test_chain_speculative_sampling_sparse_q_graph_replay() -> None:
    """Sparse-Q chain verifier replays in a CUDA Graph with updated inputs."""
    torch.manual_seed(11)
    vocab, bs, width, top_k, pool = 163840, 4, 8, 16, 8
    slots = torch.tensor([1, 2, 4, 6], dtype=torch.int32, device="cuda")
    draft_q = torch.zeros((pool, width - 1, top_k), dtype=torch.float32, device="cuda")
    draft_q_ids = torch.zeros(
        (pool, width - 1, top_k), dtype=torch.int32, device="cuda"
    )
    draft_q_slot = torch.full((pool, width), -1, dtype=torch.int32, device="cuda")
    draft_q_pos = torch.zeros((pool, width), dtype=torch.int32, device="cuda")
    candidates = torch.zeros((bs, width), dtype=torch.int32, device="cuda")
    target_probs = torch.zeros((bs, width, vocab), dtype=torch.float32, device="cuda")
    u = torch.full((bs, width), 0.25, dtype=torch.float32, device="cuda")
    u_final = torch.full((bs,), 0.5, dtype=torch.float32, device="cuda")
    predicts = torch.full((bs * width,), -1, dtype=torch.int32, device="cuda")
    accept_index = torch.full((bs, width), -1, dtype=torch.int32, device="cuda")
    accept_num = torch.zeros((bs,), dtype=torch.int32, device="cuda")

    def run() -> None:
        predicts.fill_(-1)
        accept_index.fill_(-1)
        chain_speculative_sampling_sparse_q(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_num,
            candidates=candidates,
            uniform_samples=u,
            uniform_samples_for_final_sampling=u_final,
            target_probs=target_probs,
            draft_q=draft_q,
            draft_q_ids=draft_q_ids,
            draft_q_slot=draft_q_slot,
            draft_q_pos=draft_q_pos,
            deterministic=True,
            enable_pdl=True,
            draft_pool_indices=slots,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
    stream.synchronize()

    for round_idx in range(3):
        dense_draft = torch.full(
            (pool, width, vocab), 2.0, dtype=torch.float32, device="cuda"
        )
        draft_q_slot.fill_(-1)
        target_logits = (
            torch.randn(bs, width, vocab, device="cuda", dtype=torch.float32) * 1.5
        )
        candidates[:, 0] = round_idx + 10
        for b in range(bs):
            s = int(slots[b].item())
            for step in range(width - 1):
                c_ids = torch.randperm(vocab, device="cuda")[:top_k].to(torch.int32)
                c_probs = torch.softmax(
                    torch.randn(top_k, device="cuda", dtype=torch.float32), dim=0
                )
                draft_q[s, step] = c_probs
                draft_q_ids[s, step] = c_ids
                draft_q_slot[s, step + 1] = step
                draft_q_pos[s, step + 1] = 0
                candidates[b, step + 1] = c_ids[0]
                dense_draft[s, step].zero_()
                dense_draft[s, step].scatter_(0, c_ids.long(), c_probs)
                if step < (round_idx + b) % width:
                    target_logits[b, step, c_ids[0].long()] = 20.0
        target_probs.copy_(
            softmax_batch_invariant(
                target_logits.view(bs * width, vocab),
                temperature=torch.ones(bs * width, device="cuda"),
                enable_pdl=True,
            ).view(bs, width, vocab)
        )
        u.uniform_()
        u_final.uniform_()
        graph.replay()

        p_ref = torch.full((bs * width,), -1, dtype=torch.int32, device="cuda")
        ai_ref = torch.full((bs, width), -1, dtype=torch.int32, device="cuda")
        at_ref = torch.zeros((bs,), dtype=torch.int32, device="cuda")
        flashinfer_chain_verify(
            predicts=p_ref,
            accept_index=ai_ref,
            accept_token_num=at_ref,
            candidates=candidates,
            uniform_samples=u,
            uniform_samples_for_final_sampling=u_final,
            target_probs=target_probs,
            draft_probs=dense_draft,
            threshold_single=1.0,
            threshold_acc=1.0,
            deterministic=True,
            enable_pdl=True,
            use_draft_prob=True,
            reject_draft_prob_threshold=1.5,
            draft_pool_indices=slots,
        )
        assert torch.equal(predicts, p_ref)
        assert torch.equal(accept_index, ai_ref)
        assert torch.equal(accept_num, at_ref)


def test_chain_speculative_sampling_sparse_q_narrow_window() -> None:
    """Narrower verify windows (including N=1) index wider DraftTreeQ tables."""
    torch.manual_seed(19)
    vocab, bs, max_width, top_k, pool = 8192, 4, 8, 16, 8
    slots = torch.tensor([1, 2, 4, 6], dtype=torch.int32, device="cuda")
    draft_q = torch.zeros(
        (pool, max_width - 1, top_k), dtype=torch.float32, device="cuda"
    )
    draft_q_ids = torch.zeros(
        (pool, max_width - 1, top_k), dtype=torch.int32, device="cuda"
    )
    draft_q_slot = torch.full((pool, max_width), -1, dtype=torch.int32, device="cuda")
    draft_q_pos = torch.zeros((pool, max_width), dtype=torch.int32, device="cuda")
    for width in (1, 4):
        dense_draft = torch.full(
            (pool, width, vocab), 2.0, dtype=torch.float32, device="cuda"
        )
        candidates = torch.zeros((bs, width), dtype=torch.int32, device="cuda")
        candidates[:, 0] = 7
        for b in range(bs):
            s = int(slots[b].item())
            for step in range(width - 1):
                c_ids = torch.randperm(vocab, device="cuda")[:top_k].to(torch.int32)
                c_probs = torch.softmax(
                    torch.randn(top_k, device="cuda", dtype=torch.float32), dim=0
                )
                draft_q[s, step] = c_probs
                draft_q_ids[s, step] = c_ids
                draft_q_slot[s, step + 1] = step
                draft_q_pos[s, step + 1] = 0
                candidates[b, step + 1] = c_ids[0]
                dense_draft[s, step].zero_()
                dense_draft[s, step].scatter_(0, c_ids.long(), c_probs)
        target_logits = torch.randn(bs * width, vocab, device="cuda") * 2.0
        target_probs = softmax_batch_invariant(
            target_logits, temperature=torch.ones(bs * width, device="cuda")
        ).view(bs, width, vocab)
        u = torch.rand(bs, width, device="cuda")
        u_final = torch.rand(bs, device="cuda")

        p_ref = torch.full((bs * width,), -1, dtype=torch.int32, device="cuda")
        ai_ref = torch.full((bs, width), -1, dtype=torch.int32, device="cuda")
        at_ref = torch.zeros((bs,), dtype=torch.int32, device="cuda")
        flashinfer_chain_verify(
            predicts=p_ref,
            accept_index=ai_ref,
            accept_token_num=at_ref,
            candidates=candidates,
            uniform_samples=u,
            uniform_samples_for_final_sampling=u_final,
            target_probs=target_probs,
            draft_probs=dense_draft,
            threshold_single=1.0,
            threshold_acc=1.0,
            deterministic=True,
            enable_pdl=False,
            use_draft_prob=True,
            reject_draft_prob_threshold=1.5,
            draft_pool_indices=slots,
        )

        p_sp = torch.full((bs * width,), -1, dtype=torch.int32, device="cuda")
        ai_sp = torch.full((bs, width), -1, dtype=torch.int32, device="cuda")
        at_sp = torch.zeros((bs,), dtype=torch.int32, device="cuda")
        chain_speculative_sampling_sparse_q(
            predicts=p_sp,
            accept_index=ai_sp,
            accept_token_num=at_sp,
            candidates=candidates,
            uniform_samples=u,
            uniform_samples_for_final_sampling=u_final,
            target_probs=target_probs,
            draft_q=draft_q,
            draft_q_ids=draft_q_ids,
            draft_q_slot=draft_q_slot,
            draft_q_pos=draft_q_pos,
            deterministic=True,
            enable_pdl=False,
            draft_pool_indices=slots,
        )
        assert torch.equal(p_sp, p_ref)
        assert torch.equal(ai_sp, ai_ref)
        assert torch.equal(at_sp, at_ref)


@pytest.mark.parametrize("top_k", [16, 48])
@pytest.mark.parametrize("strict_sums", [False, True])
def test_block_speculative_sampling_sparse_q_analytical_and_graph(
    top_k: int, strict_sums: bool
) -> None:
    """Sparse block verify matches analytical Sun et al. decisions and graph replay."""
    bs, width, vocab, pool = 8, 8, 163840, 10
    slots = torch.arange(bs, 0, -1, device="cuda", dtype=torch.int32)
    draft_q = torch.zeros((pool, width - 1, top_k), dtype=torch.float32, device="cuda")
    draft_q_ids = torch.zeros(
        (pool, width - 1, top_k), dtype=torch.int32, device="cuda"
    )
    draft_q_slot = torch.full((pool, width), -1, dtype=torch.int32, device="cuda")
    draft_q_pos = torch.zeros((pool, width), dtype=torch.int32, device="cuda")
    candidates = torch.full((bs, width), 4095, dtype=torch.int32, device="cuda")
    candidates[:, 0] = 42

    # Each row proposes token 4095 with q=1, while target splits 0.5/0.5 on
    # token 4095 and token vocab-1. Prefix ratios are 2^-j, so a later prefix can
    # pass even after every shorter prefix failed, and every residual/bonus draw
    # must land on vocab-1 (outside the entire sparse proposal support).
    draft_q[1:, :, 0] = 1.0
    draft_q_ids[1:, :, :] = torch.arange(4095, 4095 + top_k, device="cuda").int()
    draft_q_slot[1:, 1:] = torch.arange(width - 1, device="cuda", dtype=torch.int32)
    target_probs = torch.zeros((bs, width, vocab), dtype=torch.float32, device="cuda")
    target_probs[:, : width - 1, 4095] = 0.5
    target_probs[:, : width - 1, -1] = 0.5
    target_probs[:, width - 1, -1] = 1.0
    coins = torch.full((bs, width), 0.99, dtype=torch.float32, device="cuda")
    last = torch.full((bs,), 0.5, dtype=torch.float32, device="cuda")
    predicts = torch.empty((bs * width,), dtype=torch.int32, device="cuda")
    accept_index = torch.empty((bs, width), dtype=torch.int32, device="cuda")
    accept_num = torch.empty((bs,), dtype=torch.int32, device="cuda")

    def run() -> None:
        predicts.fill_(-1)
        accept_index.fill_(-1)
        block_speculative_sampling_sparse_q(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_num,
            candidates=candidates,
            uniform_samples=coins,
            uniform_samples_for_final_sampling=last,
            target_probs=target_probs,
            draft_q=draft_q,
            draft_q_ids=draft_q_ids,
            draft_q_slot=draft_q_slot,
            draft_q_pos=draft_q_pos,
            deterministic=True,
            strict_sums=strict_sums,
            enable_pdl=False,
            draft_pool_indices=slots,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
    torch.cuda.current_stream().wait_stream(stream)

    rows = torch.arange(bs, device="cuda")
    cols = rows[None, :]
    for shift in range(bs):
        expected = rows.roll(shift)
        coins.fill_(0.99)
        coins[rows, expected - 1] = 0.0
        graph.replay()
        assert torch.equal(accept_num, expected.int())
        pred_2d = predicts.view(bs, width)
        assert (pred_2d[cols < expected[:, None]] == 4095).all()
        assert (pred_2d[rows, expected] == vocab - 1).all()
        kept = cols <= expected[:, None]
        assert torch.equal(
            accept_index[kept], (rows[:, None] * width + cols)[kept].int()
        )

    # Sentinel slot (-1) and padding slot (0) must reject at step 0 without
    # consuming stale proposals.
    draft_q_slot[slots[0].long(), 1:] = -1
    slots[1] = 0
    coins.zero_()
    graph.replay()
    assert accept_num.tolist() == [0, 0] + [width - 1] * (bs - 2)


@pytest.mark.parametrize("vocab,top_k", [(4097, 16), (40001, 48)])
@pytest.mark.parametrize("strict_sums", [False, True])
def test_block_speculative_sampling_sparse_q_matches_oracle(
    vocab: int, top_k: int, strict_sums: bool
) -> None:
    """Sparse CUDA block verify matches torch_block_verify on dense proposals."""
    torch.manual_seed(vocab + top_k)
    bs, width, pool = 6, 8, 12
    slots = torch.tensor([1, 2, 4, 6, 8, 10], dtype=torch.int32, device="cuda")
    draft_q = torch.zeros((pool, width - 1, top_k), dtype=torch.float32, device="cuda")
    draft_q_ids = torch.zeros(
        (pool, width - 1, top_k), dtype=torch.int32, device="cuda"
    )
    draft_q_slot = torch.full((pool, width), -1, dtype=torch.int32, device="cuda")
    draft_q_pos = torch.zeros((pool, width), dtype=torch.int32, device="cuda")
    dense_draft = torch.full(
        (pool, width, vocab), 2.0, dtype=torch.float32, device="cuda"
    )
    candidates = torch.zeros((bs, width), dtype=torch.int32, device="cuda")
    candidates[:, 0] = 3
    target_logits = torch.randn(bs, width, vocab, device="cuda") * 2.0

    for b in range(bs):
        s = int(slots[b].item())
        if b == 0:
            continue  # sentinel row
        for step in range(width - 1):
            c_ids = torch.randperm(vocab, device="cuda")[:top_k].to(torch.int32)
            c_probs = torch.softmax(torch.randn(top_k, device="cuda") * 2.0, dim=0)
            draft_q[s, step] = c_probs
            draft_q_ids[s, step] = c_ids
            draft_q_slot[s, step + 1] = step
            chosen = step % top_k
            draft_q_pos[s, step + 1] = chosen
            candidates[b, step + 1] = c_ids[chosen]
            dense_draft[s, step].zero_()
            dense_draft[s, step].scatter_(0, c_ids.long(), c_probs)
            if step < b:
                target_logits[b, step, c_ids[chosen].long()] += 6.0

    target_probs = softmax_batch_invariant(
        target_logits.view(bs * width, vocab),
        temperature=torch.ones(bs * width, device="cuda"),
    ).view(bs, width, vocab)
    u = torch.rand(bs, width, device="cuda")
    u_final = torch.rand(bs, device="cuda")

    p_ref = torch.full((bs * width,), -1, dtype=torch.int32)
    ai_ref = torch.full((bs, width), -1, dtype=torch.int32)
    at_ref = torch.zeros((bs,), dtype=torch.int32)
    torch_block_verify(
        predicts=p_ref,
        accept_index=ai_ref,
        accept_token_num=at_ref,
        candidates=candidates.cpu(),
        uniform_samples=u.cpu(),
        uniform_samples_for_final_sampling=u_final.cpu(),
        target_probs=target_probs.cpu(),
        draft_probs=dense_draft.cpu(),
        draft_pool_indices=slots.cpu(),
        reject_draft_prob_threshold=1.5,
    )

    p_sp = torch.full((bs * width,), -1, dtype=torch.int32, device="cuda")
    ai_sp = torch.full((bs, width), -1, dtype=torch.int32, device="cuda")
    at_sp = torch.zeros((bs,), dtype=torch.int32, device="cuda")
    block_speculative_sampling_sparse_q(
        predicts=p_sp,
        accept_index=ai_sp,
        accept_token_num=at_sp,
        candidates=candidates,
        uniform_samples=u,
        uniform_samples_for_final_sampling=u_final,
        target_probs=target_probs,
        draft_q=draft_q,
        draft_q_ids=draft_q_ids,
        draft_q_slot=draft_q_slot,
        draft_q_pos=draft_q_pos,
        deterministic=True,
        strict_sums=strict_sums,
        enable_pdl=False,
        draft_pool_indices=slots,
    )
    assert torch.equal(at_sp.cpu(), at_ref)
    assert torch.equal(ai_sp.cpu(), ai_ref)
    assert torch.equal(p_sp.cpu(), p_ref)


def test_block_speculative_sampling_sparse_q_narrow_window_and_pdl() -> None:
    """Narrower verify windows (including N=1) and PDL match torch_block_verify."""
    torch.manual_seed(29)
    vocab, bs, max_width, top_k, pool = 8192, 4, 8, 16, 8
    slots = torch.tensor([1, 2, 4, 6], dtype=torch.int32, device="cuda")
    draft_q = torch.zeros(
        (pool, max_width - 1, top_k), dtype=torch.float32, device="cuda"
    )
    draft_q_ids = torch.zeros(
        (pool, max_width - 1, top_k), dtype=torch.int32, device="cuda"
    )
    draft_q_slot = torch.full((pool, max_width), -1, dtype=torch.int32, device="cuda")
    draft_q_pos = torch.zeros((pool, max_width), dtype=torch.int32, device="cuda")
    for width in (1, 4):
        dense_draft = torch.full(
            (pool, width, vocab), 2.0, dtype=torch.float32, device="cuda"
        )
        candidates = torch.zeros((bs, width), dtype=torch.int32, device="cuda")
        candidates[:, 0] = 7
        for b in range(bs):
            s = int(slots[b].item())
            for step in range(width - 1):
                c_ids = torch.randperm(vocab, device="cuda")[:top_k].to(torch.int32)
                c_probs = torch.softmax(
                    torch.randn(top_k, device="cuda", dtype=torch.float32), dim=0
                )
                draft_q[s, step] = c_probs
                draft_q_ids[s, step] = c_ids
                draft_q_slot[s, step + 1] = step
                draft_q_pos[s, step + 1] = 0
                candidates[b, step + 1] = c_ids[0]
                dense_draft[s, step].zero_()
                dense_draft[s, step].scatter_(0, c_ids.long(), c_probs)
        target_logits = torch.randn(bs * width, vocab, device="cuda") * 2.0
        target_probs = softmax_batch_invariant(
            target_logits, temperature=torch.ones(bs * width, device="cuda")
        ).view(bs, width, vocab)
        u = torch.rand(bs, width, device="cuda")
        u_final = torch.rand(bs, device="cuda")

        p_ref = torch.full((bs * width,), -1, dtype=torch.int32)
        ai_ref = torch.full((bs, width), -1, dtype=torch.int32)
        at_ref = torch.zeros((bs,), dtype=torch.int32)
        torch_block_verify(
            predicts=p_ref,
            accept_index=ai_ref,
            accept_token_num=at_ref,
            candidates=candidates.cpu(),
            uniform_samples=u.cpu(),
            uniform_samples_for_final_sampling=u_final.cpu(),
            target_probs=target_probs.cpu(),
            draft_probs=dense_draft.cpu(),
            draft_pool_indices=slots.cpu(),
            reject_draft_prob_threshold=1.5,
        )

        p_sp = torch.full((bs * width,), -1, dtype=torch.int32, device="cuda")
        ai_sp = torch.full((bs, width), -1, dtype=torch.int32, device="cuda")
        at_sp = torch.zeros((bs,), dtype=torch.int32, device="cuda")
        block_speculative_sampling_sparse_q(
            predicts=p_sp,
            accept_index=ai_sp,
            accept_token_num=at_sp,
            candidates=candidates,
            uniform_samples=u,
            uniform_samples_for_final_sampling=u_final,
            target_probs=target_probs,
            draft_q=draft_q,
            draft_q_ids=draft_q_ids,
            draft_q_slot=draft_q_slot,
            draft_q_pos=draft_q_pos,
            deterministic=True,
            strict_sums=False,
            enable_pdl=True,
            draft_pool_indices=slots,
        )
        assert torch.equal(at_sp.cpu(), at_ref)
        assert torch.equal(ai_sp.cpu(), ai_ref)
        assert torch.equal(p_sp.cpu(), p_ref)


@pytest.mark.parametrize("vocab,tail_mass", [(256, None), (8192, (5000, 2.0**-30))])
def test_block_speculative_sampling_sparse_q_scan_rounding_never_emits_zero_prob(
    vocab: int, tail_mass: tuple[int, float] | None
) -> None:
    """When deterministic FP32 scan rounds below tile reduction, fall back to last valid ID in the crossing tile."""
    bs, width, top_k, pool = 1, 2, 4, 2
    slots = torch.tensor([1], dtype=torch.int32, device="cuda")
    draft_q = torch.zeros((pool, width - 1, top_k), dtype=torch.float32, device="cuda")
    draft_q_ids = torch.zeros(
        (pool, width - 1, top_k), dtype=torch.int32, device="cuda"
    )
    # Sentinel row: draws directly from target_probs[0, 0].
    draft_q_slot = torch.full((pool, width), -1, dtype=torch.int32, device="cuda")
    draft_q_pos = torch.zeros((pool, width), dtype=torch.int32, device="cuda")
    candidates = torch.tensor([[0, 0]], dtype=torch.int32, device="cuda")

    t = 9.0 * (2.0**-28)
    target_probs = torch.zeros((bs, width, vocab), dtype=torch.float32, device="cuda")
    target_probs[0, 0, 0] = 0.75
    target_probs[0, 0, 128] = 0.1875
    target_probs[0, 0, 132] = t
    target_probs[0, 0, 136] = 0.0625 - t
    if tail_mass is not None:
        target_probs[0, 0, tail_mass[0]] = tail_mass[1]

    coins = torch.zeros((bs, width), dtype=torch.float32, device="cuda")
    u_final = torch.tensor([1.0 - (2.0**-24)], dtype=torch.float32, device="cuda")
    predicts = torch.full((bs * width,), -1, dtype=torch.int32, device="cuda")
    accept_index = torch.full((bs, width), -1, dtype=torch.int32, device="cuda")
    accept_num = torch.full((bs,), -1, dtype=torch.int32, device="cuda")

    block_speculative_sampling_sparse_q(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_num,
        candidates=candidates,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=u_final,
        target_probs=target_probs,
        draft_q=draft_q,
        draft_q_ids=draft_q_ids,
        draft_q_slot=draft_q_slot,
        draft_q_pos=draft_q_pos,
        deterministic=True,
        strict_sums=False,
        enable_pdl=False,
        draft_pool_indices=slots,
    )
    assert accept_num.tolist() == [0]
    assert predicts[0].item() == 136

    # The higher-precision chain verifiers must also select token 136.
    predicts.fill_(-1)
    accept_index.fill_(-1)
    accept_num.fill_(-1)
    chain_speculative_sampling_sparse_q(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_num,
        candidates=candidates,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=u_final,
        target_probs=target_probs,
        draft_q=draft_q,
        draft_q_ids=draft_q_ids,
        draft_q_slot=draft_q_slot,
        draft_q_pos=draft_q_pos,
        deterministic=True,
        enable_pdl=False,
        draft_pool_indices=slots,
    )
    assert accept_num.tolist() == [0]
    assert predicts[0].item() == 136

    dense_draft = torch.full(
        (pool, width, vocab), 2.0, dtype=torch.float32, device="cuda"
    )
    predicts.fill_(-1)
    accept_index.fill_(-1)
    accept_num.fill_(-1)
    flashinfer_chain_verify(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_num,
        candidates=candidates,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=u_final,
        target_probs=target_probs,
        draft_probs=dense_draft,
        threshold_single=1.0,
        threshold_acc=1.0,
        deterministic=True,
        enable_pdl=False,
        use_draft_prob=True,
        reject_draft_prob_threshold=1.5,
        draft_pool_indices=slots,
    )
    assert accept_num.tolist() == [0]
    assert predicts[0].item() == 136


@pytest.mark.parametrize("vocab", [64, 163840])
def test_chain_sparse_q_matches_dense_at_cdf_boundaries(vocab: int) -> None:
    """Resolve small weights and distinguish rounded rejections from absent proposals."""
    bs, width, top_k = 5, 4, 58
    pool = bs + 1
    slots = torch.arange(1, pool, dtype=torch.int32, device="cuda")
    candidates = torch.zeros((bs, width), dtype=torch.int32, device="cuda")
    candidates[0, 1] = 6
    draft_q = torch.zeros((pool, width - 1, top_k), dtype=torch.float32, device="cuda")
    draft_q_ids = (
        torch.arange(top_k, dtype=torch.int32, device="cuda")
        .expand_as(draft_q)
        .contiguous()
    )
    draft_q_slot = torch.full((pool, width), -1, dtype=torch.int32, device="cuda")
    draft_q_slot[1:, 1] = 0
    draft_q_pos = torch.zeros_like(draft_q_slot)
    target_probs = torch.zeros((bs, width, vocab), dtype=torch.float32, device="cuda")

    # The draw is exactly 0.5. In FP32 the increment at ID 1 disappears.
    target_probs[0, 0, :4] = torch.tensor(
        [0.5, 2.0**-26, 0.5 - 2.0**-25, 2.0**-26], device="cuda"
    )
    draft_q[1, 0, 6] = 1.0
    draft_q_pos[1, 1] = 6
    # A rejected proposal with zero residual picks the lowest tied maximum,
    # not a fresh draw from the target (which would give ID 29).
    x = float(torch.tensor(1.0 / top_k, dtype=torch.float32))
    target_probs[1, 0, :top_k] = x
    draft_q[2, 0, :] = x
    draft_q[2, 0, 0] = 1.0 - (top_k - 1) * x
    # A slightly over-normalized one-hot proposal also has zero residual.
    target_probs[2, 0, 0] = 1.0
    draft_q[3, 0, 0] = 1.0 + 2.0**-23
    # No proposal at the candidate ID: keep the padding sentinel.
    target_probs[3, 0, 1] = draft_q[4, 0, 1] = 1.0
    # ID 3 straddles the draw by 128 Q62 ticks on each side. At vocab=64
    # a truncation-only guard accepts it, while the dense FP64 scan rounds
    # its upper endpoint to 0.5. Match the dense backend on each architecture.
    half = [0.5 - 2.0**-25, 2.0**-25 - 2.0**-49, 2.0**-49 - 2.0**-55]
    target_probs[4, 0, :7] = torch.tensor([*half, 2.0**-54, *half], device="cuda")
    candidates[4, 1] = 7
    draft_q[5, 0, 7] = 1.0
    coins = torch.full((bs, width), 1.0 - 2.0**-24, device="cuda")
    u_final = torch.full((bs,), 0.5, device="cuda")

    p_sp = torch.full((bs * width,), -1, dtype=torch.int32, device="cuda")
    ai_sp = torch.full((bs, width), -1, dtype=torch.int32, device="cuda")
    at_sp = torch.full((bs,), -1, dtype=torch.int32, device="cuda")
    chain_speculative_sampling_sparse_q(
        predicts=p_sp,
        accept_index=ai_sp,
        accept_token_num=at_sp,
        candidates=candidates,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=u_final,
        target_probs=target_probs,
        draft_q=draft_q,
        draft_q_ids=draft_q_ids,
        draft_q_slot=draft_q_slot,
        draft_q_pos=draft_q_pos,
        deterministic=True,
        enable_pdl=False,
        draft_pool_indices=slots,
    )

    dense_draft = torch.full(
        (pool, width, vocab), 2.0, dtype=torch.float32, device="cuda"
    )
    dense_draft[:, 0].zero_()
    dense_draft[:, 0].scatter_(1, draft_q_ids[:, 0].long(), draft_q[:, 0])
    p_dn = torch.full((bs * width,), -1, dtype=torch.int32, device="cuda")
    ai_dn = torch.full((bs, width), -1, dtype=torch.int32, device="cuda")
    at_dn = torch.full((bs,), -1, dtype=torch.int32, device="cuda")
    flashinfer_chain_verify(
        predicts=p_dn,
        accept_index=ai_dn,
        accept_token_num=at_dn,
        candidates=candidates,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=u_final,
        target_probs=target_probs,
        draft_probs=dense_draft,
        threshold_single=1.0,
        threshold_acc=1.0,
        deterministic=True,
        enable_pdl=False,
        use_draft_prob=True,
        reject_draft_prob_threshold=1.5,
        draft_pool_indices=slots,
    )
    assert at_dn.tolist() == [0] * bs
    assert p_dn.view(bs, width)[:4, 0].tolist() == [1, 0, 0, vocab - 1]
    assert torch.equal(at_sp, at_dn)
    assert torch.equal(ai_sp, ai_dn)
    assert torch.equal(p_sp, p_dn)


def test_dflash2_sample_path_canonical_and_no_recompile() -> None:
    """Canonical sparse walk matches dense softmax_batch_invariant and avoids scalar recompiles."""
    from tokenspeed_kernel.ops.sampling.triton import (
        canonical_sparse_walk_workspace,
        dflash2_sample_path_canonical,
    )
    from tokenspeed_kernel.ops.sampling.triton.spec_path import (
        _dflash2_canonical_walk_kernel,
        _dflash2_canonical_write_q_kernel,
    )
    from utils import assert_no_triton_compile

    device = "cuda"
    bs, steps, top_k, pool, vocab = 3, 3, 4, 6, 4096
    gen = torch.Generator(device=device).manual_seed(17)
    candidate_ids = torch.stack(
        [
            torch.stack(
                [
                    torch.randperm(vocab, generator=gen, device=device)[:top_k]
                    for _ in range(steps)
                ]
            )
            for _ in range(bs)
        ]
    ).to(torch.int32)
    scores = torch.randn(bs, steps, top_k, top_k, generator=gen, device=device) * 2.0
    # Exercise lowest-global-ID greedy tie-break on request 1, step 0.
    scores[1, 0, :, :] = 1.5
    anchors = torch.tensor([10, 20, 30], dtype=torch.int64, device=device)
    req_pool = torch.tensor([2, 4, 1], dtype=torch.int64, device=device)
    table_rows = torch.tensor([5, 3, 1], dtype=torch.int64, device=device)
    temp_pool = torch.tensor([1.0, 0.8, 0.7, 1.0, 0.0, 1.2], device=device)
    top_k_pool = torch.tensor(
        [1, _TOP_K_DISABLED, _TOP_K_DISABLED, 1, 1, _TOP_K_DISABLED],
        dtype=torch.int32,
        device=device,
    )
    seed_pool = torch.tensor([0, 11, 22, 33, 44, 55], dtype=torch.int64, device=device)
    valid_lens = torch.tensor([0, 12, 24, 36, 48, 60], dtype=torch.int32, device=device)
    round_offsets = torch.tensor([100, 200, 300], dtype=torch.int64, device=device)
    ws = canonical_sparse_walk_workspace(bs * steps, top_k, device)

    def _run_walk(
        *,
        incremental: bool,
        offset_scale: int,
        draft_vocab: int,
        anchor_in: torch.Tensor,
        tokens_out: torch.Tensor,
    ):
        q = torch.full((pool, steps, top_k), -1.0, dtype=torch.float32, device=device)
        q_ids = torch.full((pool, steps, top_k), -1, dtype=torch.int32, device=device)
        pos = torch.full((pool, steps + 1), -1, dtype=torch.int32, device=device)
        slot = torch.full((pool, steps + 1), -1, dtype=torch.int32, device=device)
        if incremental:
            rows = torch.arange(bs, device=device)
            prev = torch.zeros(bs, dtype=torch.long, device=device)
            for s in range(steps):
                dflash2_sample_path_canonical(
                    candidate_ids,
                    scores[rows, s, prev],
                    anchor_in,
                    req_pool,
                    temp_pool,
                    top_k_pool,
                    seed_pool,
                    valid_lens,
                    round_offsets,
                    offset_scale,
                    vocab,
                    tokens_out,
                    table_rows,
                    q,
                    q_ids,
                    pos,
                    slot,
                    ws,
                    draft_vocab_size=draft_vocab,
                    step=s,
                )
                prev = pos[table_rows, s + 1].long()
        else:
            dflash2_sample_path_canonical(
                candidate_ids,
                scores,
                anchor_in,
                req_pool,
                temp_pool,
                top_k_pool,
                seed_pool,
                valid_lens,
                round_offsets,
                offset_scale,
                vocab,
                tokens_out,
                table_rows,
                q,
                q_ids,
                pos,
                slot,
                ws,
                draft_vocab_size=draft_vocab,
            )
        return q, q_ids, pos, slot

    tokens_full = torch.empty((bs, steps + 1), dtype=torch.int32, device=device)
    q_full, q_ids_full, pos_full, slot_full = _run_walk(
        incremental=False,
        offset_scale=steps + 1,
        draft_vocab=vocab,
        anchor_in=anchors,
        tokens_out=tokens_full,
    )
    tokens_inc = torch.empty((bs, steps + 1), dtype=torch.int32, device=device)
    q_inc, q_ids_inc, pos_inc, slot_inc = _run_walk(
        incremental=True,
        offset_scale=steps + 1,
        draft_vocab=vocab,
        anchor_in=anchors,
        tokens_out=tokens_inc,
    )
    assert torch.equal(tokens_full, tokens_inc)
    assert torch.equal(q_full.view(torch.int32), q_inc.view(torch.int32))
    assert torch.equal(q_ids_full, q_ids_inc)
    assert torch.equal(pos_full, pos_inc)
    assert torch.equal(slot_full, slot_inc)

    # Greedy request 1 picks the lowest global token ID on exact score ties and
    # records a one-hot q with valid slot markers.
    min_id_lane = int(torch.argmin(candidate_ids[1, 0]).item())
    assert pos_full[table_rows[1], 1].item() == min_id_lane
    assert tokens_full[1, 1].item() == candidate_ids[1, 0, min_id_lane].item()
    assert slot_full[table_rows[1]].tolist() == [-1, 0, 1, 2]
    assert q_full[table_rows[1], 0, min_id_lane].item() == 1.0

    # Sampled request 0 matches dense softmax_batch_invariant bit-for-bit.
    dense = torch.full(
        (steps, vocab), float("-inf"), dtype=torch.float32, device=device
    )
    prev_lane = 0
    for s in range(steps):
        dense[s].scatter_(0, candidate_ids[0, s].long(), scores[0, s, prev_lane])
        prev_lane = int(pos_full[table_rows[0], s + 1].item())
    ref_probs = softmax_batch_invariant(
        dense,
        temperature=torch.full((steps, 1), 0.7, dtype=torch.float32, device=device),
    ).gather(1, candidate_ids[0].long())
    assert torch.equal(
        q_full[table_rows[0]].view(torch.int32), ref_probs.view(torch.int32)
    )

    # Varying runtime scalars (start_step, anchor_stride, tokens_row_stride,
    # offset_scale, max_token_id) must not recompile either Triton kernel.
    strided_anchors = torch.stack([anchors, anchors], dim=1)[:, 0]
    padded_tokens = torch.empty((bs, steps + 4), dtype=torch.int32, device=device)[
        :, : steps + 1
    ]
    with assert_no_triton_compile(
        _dflash2_canonical_walk_kernel, _dflash2_canonical_write_q_kernel
    ):
        _run_walk(
            incremental=False,
            offset_scale=steps + 5,
            draft_vocab=vocab - 16,
            anchor_in=strided_anchors,
            tokens_out=padded_tokens,
        )
        _run_walk(
            incremental=True,
            offset_scale=steps + 5,
            draft_vocab=vocab - 16,
            anchor_in=strided_anchors,
            tokens_out=padded_tokens,
        )


def test_canonical_gumbel_centering_is_shift_invariant_and_unbiased_at_low_temp() -> (
    None
):
    """Low-T canonical Gumbel draws center finite rows so sparse and dense match and stay unbiased."""
    from tokenspeed_kernel.ops.sampling import (
        draft_sample_and_record,
        draft_sample_workspace,
    )
    from tokenspeed_kernel.ops.sampling.triton import (
        DRAFT_SAMPLE_OFFSET_SALT,
        canonical_sparse_walk_workspace,
        dflash2_sample_path_canonical,
    )

    device = "cuda"
    vocab, steps, top_k = 163840, 1, 3
    bs = 4096
    pool = bs + 1
    ids = (
        torch.tensor([0, 128, 132], dtype=torch.int32, device=device)
        .view(1, 1, top_k)
        .expand(bs, steps, top_k)
        .contiguous()
    )
    anchors = torch.zeros((bs,), dtype=torch.int64, device=device)
    req_pool = torch.arange(1, bs + 1, dtype=torch.int64, device=device)
    table_rows = req_pool.clone()
    temp_pool = torch.full((pool,), 1.1e-6, dtype=torch.float32, device=device)
    top_k_pool = torch.full((pool,), _TOP_K_DISABLED, dtype=torch.int32, device=device)
    seed_pool = torch.arange(-1, bs, dtype=torch.int64, device=device).clamp_min(0)
    seed_pool[1:] = torch.arange(bs, dtype=torch.int64, device=device)
    valid_lens = torch.full((pool,), 16, dtype=torch.int32, device=device)
    round_offsets = torch.full(
        (bs,), DRAFT_SAMPLE_OFFSET_SALT + 32, dtype=torch.int64, device=device
    )
    ws = canonical_sparse_walk_workspace(bs * steps, top_k, device)

    results = []
    for base_score in (20.0, 0.0):
        raw = torch.tensor(
            [base_score, base_score, base_score - 20.0],
            dtype=torch.float32,
            device=device,
        )
        scores = raw.view(1, 1, 1, top_k).expand(bs, steps, top_k, top_k).contiguous()
        tokens = torch.empty((bs, steps + 1), dtype=torch.int32, device=device)
        q = torch.empty((pool, steps, top_k), dtype=torch.float32, device=device)
        q_ids = torch.empty((pool, steps, top_k), dtype=torch.int32, device=device)
        pos = torch.empty((pool, steps + 1), dtype=torch.int32, device=device)
        slot = torch.empty((pool, steps + 1), dtype=torch.int32, device=device)
        dflash2_sample_path_canonical(
            ids,
            scores,
            anchors,
            req_pool,
            temp_pool,
            top_k_pool,
            seed_pool,
            valid_lens,
            round_offsets,
            2,
            vocab,
            tokens,
            table_rows,
            q,
            q_ids,
            pos,
            slot,
            ws,
        )
        tok0 = int((tokens[:, 1] == 0).sum().item())
        assert 1900 <= tok0 <= 2200, f"biased low-T draw: tok0={tok0}/4096"
        assert torch.equal(
            q[1:, 0],
            torch.tensor([0.5, 0.5, 0.0], device=device).expand(bs, top_k),
        )
        results.append(tokens[:, 1].clone())

    # Exact shift invariance across all 4096 seeds.
    assert torch.equal(results[0], results[1])

    # Dense canonical draft_sample_and_record must match bit-for-bit on a slice.
    small = 32
    dense_logits = torch.full(
        (small, vocab), float("-inf"), dtype=torch.float32, device=device
    )
    dense_logits[:, 0] = 20.0
    dense_logits[:, 128] = 20.0
    dense_logits[:, 132] = 0.0
    dense_q = torch.full((small + 1, 2, vocab), 3.0, dtype=torch.float32, device=device)
    dense_out = torch.empty((small,), dtype=torch.int32, device=device)
    dense_ws = draft_sample_workspace(
        small, vocab, device, probability_order="canonical", pool_rows=small + 1
    )
    draft_sample_and_record(
        dense_logits,
        req_pool[:small],
        req_pool[:small],
        temp_pool[: small + 1],
        top_k_pool[: small + 1],
        seed_pool[: small + 1],
        valid_lens[: small + 1],
        round_offsets[:small],
        dense_q,
        dense_ws,
        step=0,
        offset_scale=2,
        sentinel=3.0,
        inverse_vocab_map=None,
        bias=None,
        out=dense_out,
    )
    assert torch.equal(dense_out, results[0][:small])


def test_sparse_verify_addresses_pool_offsets_past_int32() -> None:
    """Sparse chain and block verifiers widen draft_q pool offsets past 2**31 elements."""
    width, slots_per_row, top_k, vocab = 2, 1, 256, 256
    pool_rows = (2**31) // (slots_per_row * top_k) + 2
    assert (pool_rows - 1) * slots_per_row * top_k > 2**31
    # draft_q (fp32) + draft_q_ids (int32) + draft_q_slot/pos (int32) ≈ 16.1 GiB.
    needed_bytes = pool_rows * (slots_per_row * top_k * 8 + width * 8) + (2 << 30)
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < needed_bytes:
        pytest.skip("insufficient free CUDA memory for >2**31 draft_q pool test")

    last_slot = pool_rows - 1
    draft_q = torch.empty(
        (pool_rows, slots_per_row, top_k), dtype=torch.float32, device="cuda"
    )
    draft_q_ids = torch.empty(
        (pool_rows, slots_per_row, top_k), dtype=torch.int32, device="cuda"
    )
    draft_q_slot = torch.empty((pool_rows, width), dtype=torch.int32, device="cuda")
    draft_q_pos = torch.empty((pool_rows, width), dtype=torch.int32, device="cuda")

    draft_q[last_slot].zero_()
    draft_q_ids[last_slot].zero_()
    draft_q[last_slot, 0, 0] = 1.0
    draft_q_ids[last_slot, 0, 0] = 5
    draft_q_slot[last_slot] = torch.tensor([-1, 0], dtype=torch.int32, device="cuda")
    draft_q_pos[last_slot].zero_()

    target_probs = torch.zeros((1, width, vocab), dtype=torch.float32, device="cuda")
    target_probs[0, 0, 5] = 0.25
    target_probs[0, 0, 9] = 0.75
    target_probs[0, 1, 13] = 1.0
    candidates = torch.tensor([[0, 5]], dtype=torch.int32, device="cuda")
    pool_idx = torch.tensor([last_slot], dtype=torch.int32, device="cuda")

    for coin_val, expected_acc, expected_toks in (
        (0.1, [1], [5, 13]),
        (0.9, [0], [9, -1]),
    ):
        coins = torch.full((1, width), coin_val, dtype=torch.float32, device="cuda")
        final_coin = torch.tensor([0.5], dtype=torch.float32, device="cuda")
        for use_block in (False, True):
            predicts = torch.full((width,), -1, dtype=torch.int32, device="cuda")
            accept_index = torch.full((1, width), -1, dtype=torch.int32, device="cuda")
            accept_num = torch.full((1,), -1, dtype=torch.int32, device="cuda")
            if use_block:
                block_speculative_sampling_sparse_q(
                    predicts=predicts,
                    accept_index=accept_index,
                    accept_token_num=accept_num,
                    candidates=candidates,
                    uniform_samples=coins,
                    uniform_samples_for_final_sampling=final_coin,
                    target_probs=target_probs,
                    draft_q=draft_q,
                    draft_q_ids=draft_q_ids,
                    draft_q_slot=draft_q_slot,
                    draft_q_pos=draft_q_pos,
                    strict_sums=False,
                    deterministic=True,
                    enable_pdl=False,
                    draft_pool_indices=pool_idx,
                )
            else:
                chain_speculative_sampling_sparse_q(
                    predicts=predicts,
                    accept_index=accept_index,
                    accept_token_num=accept_num,
                    candidates=candidates,
                    uniform_samples=coins,
                    uniform_samples_for_final_sampling=final_coin,
                    target_probs=target_probs,
                    draft_q=draft_q,
                    draft_q_ids=draft_q_ids,
                    draft_q_slot=draft_q_slot,
                    draft_q_pos=draft_q_pos,
                    deterministic=True,
                    enable_pdl=False,
                    draft_pool_indices=pool_idx,
                )
            assert accept_num.tolist() == expected_acc
            assert predicts.tolist() == expected_toks


@pytest.mark.parametrize("vocab,offset", [(256, 1), (256, 2), (258, 1)])
def test_sparse_verify_accepts_unaligned_contiguous_target_probs(
    vocab: int, offset: int
) -> None:
    """Offset contiguous target_probs views must not fault on vector loads."""
    torch.manual_seed(vocab + offset)
    bs, width, top_k = 2, 4, 8
    raw = torch.empty(offset + bs * width * vocab, dtype=torch.float32, device="cuda")
    target_unaligned = raw[offset:].view(bs, width, vocab)
    assert target_unaligned.is_contiguous()
    assert target_unaligned.data_ptr() % 16 != 0

    logits = torch.randn((bs * width, vocab), dtype=torch.float32, device="cuda") * 2.0
    target_aligned = softmax_batch_invariant(
        logits, temperature=torch.ones(bs * width, device="cuda")
    ).view(bs, width, vocab)
    target_unaligned.copy_(target_aligned)

    draft_q = torch.zeros((bs, width - 1, top_k), dtype=torch.float32, device="cuda")
    draft_q_ids = torch.zeros((bs, width - 1, top_k), dtype=torch.int32, device="cuda")
    draft_q_slot = torch.full((bs, width), -1, dtype=torch.int32, device="cuda")
    draft_q_pos = torch.zeros((bs, width), dtype=torch.int32, device="cuda")
    candidates = torch.zeros((bs, width), dtype=torch.int32, device="cuda")
    candidates[:, 0] = 3
    for b in range(bs):
        for step in range(width - 1):
            c_ids = torch.randperm(vocab, device="cuda")[:top_k].to(torch.int32)
            c_probs = torch.softmax(torch.randn(top_k, device="cuda"), dim=0)
            draft_q[b, step] = c_probs
            draft_q_ids[b, step] = c_ids
            draft_q_slot[b, step + 1] = step
            draft_q_pos[b, step + 1] = 0
            candidates[b, step + 1] = c_ids[0]

    u = torch.rand((bs, width), dtype=torch.float32, device="cuda")
    u_final = torch.rand((bs,), dtype=torch.float32, device="cuda")

    for use_block in (False, True):
        outputs = []
        for target in (target_aligned, target_unaligned):
            predicts = torch.full((bs * width,), -1, dtype=torch.int32, device="cuda")
            accept_index = torch.full((bs, width), -1, dtype=torch.int32, device="cuda")
            accept_num = torch.full((bs,), -1, dtype=torch.int32, device="cuda")
            if use_block:
                block_speculative_sampling_sparse_q(
                    predicts=predicts,
                    accept_index=accept_index,
                    accept_token_num=accept_num,
                    candidates=candidates,
                    uniform_samples=u,
                    uniform_samples_for_final_sampling=u_final,
                    target_probs=target,
                    draft_q=draft_q,
                    draft_q_ids=draft_q_ids,
                    draft_q_slot=draft_q_slot,
                    draft_q_pos=draft_q_pos,
                    strict_sums=True,
                    deterministic=True,
                    enable_pdl=False,
                )
            else:
                chain_speculative_sampling_sparse_q(
                    predicts=predicts,
                    accept_index=accept_index,
                    accept_token_num=accept_num,
                    candidates=candidates,
                    uniform_samples=u,
                    uniform_samples_for_final_sampling=u_final,
                    target_probs=target,
                    draft_q=draft_q,
                    draft_q_ids=draft_q_ids,
                    draft_q_slot=draft_q_slot,
                    draft_q_pos=draft_q_pos,
                    deterministic=True,
                    enable_pdl=False,
                )
            outputs.append((predicts, accept_index, accept_num))
        (p_ref, ai_ref, an_ref), (p_got, ai_got, an_got) = outputs
        assert torch.equal(an_got, an_ref)
        assert torch.equal(ai_got, ai_ref)
        assert torch.equal(p_got, p_ref)


@pytest.mark.parametrize("vocab", [65536, 65539])
@pytest.mark.parametrize("num_draft", [2, 4, 5])
@pytest.mark.parametrize("has_pool", [False, True])
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_chain_verify_deferred_target_matches_materialized(
    vocab: int, num_draft: int, has_pool: bool, enable_pdl: bool
) -> None:
    """Deferred chain verify matches dense materialized target bit-for-bit."""
    bs = 12
    gen = torch.Generator(device="cuda").manual_seed(vocab + 17 * num_draft)
    logits = (
        torch.randn((bs * num_draft, vocab), device="cuda", generator=gen)
        .bfloat16()
        .contiguous()
    )
    # Mix greedy (with ties and all-NaN), uncut (normal + grammar-masked),
    # top-k, and top-p requests inside one batch.
    top_ks_req = torch.tensor(
        [1, 1, _TOP_K_DISABLED, _TOP_K_DISABLED, 32, _TOP_K_DISABLED] * 2,
        dtype=torch.int32,
        device="cuda",
    )
    top_ps_req = torch.tensor(
        [1.0, 1.0, 1.0, 1.0, 1.0, 0.9] * 2,
        dtype=torch.float32,
        device="cuda",
    )
    temps_req = torch.linspace(0.6, 1.3, bs, dtype=torch.float32, device="cuda")
    # Rows 8 and 9: uncut zero-temperature with a masked -inf token.
    temps_req[8:10] = 0.0
    top_ks = top_ks_req.repeat_interleave(num_draft)
    top_ps = top_ps_req.repeat_interleave(num_draft)
    temps = temps_req.repeat_interleave(num_draft)

    # Row 0: greedy tie; Row 1: greedy all-NaN on step 0; Row 3: grammar mask.
    logits[0:num_draft].fill_(float("-inf"))
    logits[0:num_draft, [17, 16384, vocab - 1]] = 6.0
    logits[num_draft].fill_(float("nan"))
    logits[3 * num_draft : 4 * num_draft, vocab // 2 :] = float("-inf")
    logits[8 * num_draft : 10 * num_draft, vocab - 1] = float("-inf")

    cands, coins, final_coins, _, dp, _, pool_idx = _make_chain_verify_case(
        bs, num_draft, vocab, has_pool=has_pool, seed=vocab + num_draft + 5
    )
    # Row 0 drafts its greedy winner; row 8 rejects at the masked -inf token;
    # row 9 accepts all drafts so its bonus draw scans the masked -inf lane.
    cands[0, 1] = 17
    slot0 = int(pool_idx[0].item()) if pool_idx is not None else 0
    dp[slot0, 0].zero_()
    dp[slot0, 0, 17] = 0.5
    cands[8, 1] = vocab - 1
    slot8 = int(pool_idx[8].item()) if pool_idx is not None else 8
    dp[slot8, 0].zero_()
    dp[slot8, 0, vocab - 1] = 0.5
    cands[9, 1:] = 17
    slot9 = int(pool_idx[9].item()) if pool_idx is not None else 9
    dp[slot9, : num_draft - 1].zero_()

    # Materialized reference via try_verify_softmax + fused_topk_topp_renorm.
    dense_tp = try_verify_softmax(logits, temps, top_ks)
    assert dense_tp is not None
    dense_tp = fused_topk_topp_renorm(
        dense_tp, top_ks, top_ps, enable_pdl=enable_pdl, in_place_skip=True
    ).view(bs, num_draft, vocab)

    # Deferred path with poisoned unmaterialized target_probs rows.
    def_tp_flat = torch.full(
        (bs * num_draft, vocab), float("nan"), dtype=torch.float32, device="cuda"
    )
    def_tp_flat, deferred = triton_large_vocab_softmax_deferred(
        logits,
        def_tp_flat,
        temp_arr=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        enable_pdl=enable_pdl,
    )
    def_tp = fused_topk_topp_renorm(
        def_tp_flat, top_ks, top_ps, enable_pdl=enable_pdl, in_place_skip=True
    ).view(bs, num_draft, vocab)

    p_ref = torch.full((bs * num_draft,), -1, dtype=torch.int32, device="cuda")
    ai_ref = torch.full((bs, num_draft), -1, dtype=torch.int32, device="cuda")
    an_ref = torch.zeros((bs,), dtype=torch.int32, device="cuda")
    chain_speculative_sampling_target_only(
        predicts=p_ref,
        accept_index=ai_ref,
        accept_token_num=an_ref,
        candidates=cands,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=final_coins,
        target_probs=dense_tp,
        draft_probs=dp,
        enable_pdl=enable_pdl,
        use_draft_prob=True,
        reject_draft_prob_threshold=1.0,
        draft_pool_indices=pool_idx,
    )

    p_def = torch.full((bs * num_draft,), -1, dtype=torch.int32, device="cuda")
    ai_def = torch.full((bs, num_draft), -1, dtype=torch.int32, device="cuda")
    an_def = torch.zeros((bs,), dtype=torch.int32, device="cuda")
    assert deferred_chain_verify_supports(
        predicts=p_def,
        accept_index=ai_def,
        accept_token_num=an_def,
        candidates=cands,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=final_coins,
        logits=logits,
        draft_probs=dp,
        threshold_single=1.0,
        threshold_acc=1.0,
        use_draft_prob=True,
        reject_draft_prob_threshold=1.0,
        draft_pool_indices=pool_idx,
    )
    chain_speculative_sampling_target_only(
        predicts=p_def,
        accept_index=ai_def,
        accept_token_num=an_def,
        candidates=cands,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=final_coins,
        target_probs=def_tp,
        draft_probs=dp,
        enable_pdl=enable_pdl,
        use_draft_prob=True,
        reject_draft_prob_threshold=1.0,
        draft_pool_indices=pool_idx,
        deferred_target=deferred,
    )

    assert torch.equal(an_def, an_ref)
    assert torch.equal(ai_def, ai_ref)
    assert torch.equal(p_def, p_ref)
    assert an_def[9].item() == num_draft - 1
    assert p_def[9 * num_draft + num_draft - 1].item() != vocab - 1


def test_chain_verify_deferred_no_recompile_and_cuda_graph_filter_switches() -> None:
    """Deferred verify compiles once across batch sizes and filter replays."""
    vocab, num_draft, max_bs = 65536, 4, 33
    gen = torch.Generator(device="cuda").manual_seed(211)
    logits = (
        torch.randn((max_bs * num_draft, vocab), device="cuda", generator=gen)
        .bfloat16()
        .contiguous()
    )
    temps = torch.linspace(
        0.7, 1.3, max_bs * num_draft, dtype=torch.float32, device="cuda"
    )
    top_ks = torch.full(
        (max_bs * num_draft,), _TOP_K_DISABLED, dtype=torch.int32, device="cuda"
    )
    top_ps = torch.ones((max_bs * num_draft,), dtype=torch.float32, device="cuda")
    cands, coins, final_coins, _, dp, _, pool_idx = _make_chain_verify_case(
        max_bs, num_draft, vocab, has_pool=True, seed=213
    )
    fused_topk_topp_prepare(logits.device)

    def run_deferred(bs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = bs * num_draft
        res = try_verify_softmax_deferred(
            logits[:rows], temps[:rows], top_ks[:rows], top_ps[:rows]
        )
        assert res is not None
        tp_flat, deferred = res
        tp = fused_topk_topp_renorm(
            tp_flat, top_ks[:rows], top_ps[:rows], in_place_skip=True
        ).view(bs, num_draft, vocab)
        p = torch.full((rows,), -1, dtype=torch.int32, device="cuda")
        ai = torch.full((bs, num_draft), -1, dtype=torch.int32, device="cuda")
        an = torch.zeros((bs,), dtype=torch.int32, device="cuda")
        chain_speculative_sampling_target_only(
            predicts=p,
            accept_index=ai,
            accept_token_num=an,
            candidates=cands[:bs].contiguous(),
            uniform_samples=coins[:bs].contiguous(),
            uniform_samples_for_final_sampling=final_coins[:bs].contiguous(),
            target_probs=tp,
            draft_probs=dp,
            enable_pdl=False,
            use_draft_prob=True,
            reject_draft_prob_threshold=1.0,
            draft_pool_indices=pool_idx[:bs].contiguous(),
            deferred_target=deferred,
        )
        return p, ai, an

    warm_p, warm_ai, warm_an = run_deferred(4)
    kernels = (
        _triton_softmax_pass1,
        _triton_softmax_pass2_deferred,
        cuda_sampling._triton_chain_verify_accept,
        cuda_sampling._triton_chain_verify_tile_mass,
        cuda_sampling._triton_chain_verify_sample,
    )
    with assert_no_triton_compile(*kernels):
        full_p, full_ai, full_an = run_deferred(max_bs)
        assert torch.equal(warm_p, full_p[: 4 * num_draft])
        assert torch.equal(warm_ai, full_ai[:4])
        assert torch.equal(warm_an, full_an[:4])
        for bs in (1, 7, 16, max_bs):
            p, ai, an = run_deferred(bs)
            assert torch.equal(p, full_p[: bs * num_draft])
            assert torch.equal(ai, full_ai[:bs])
            assert torch.equal(an, full_an[:bs])

        g_bs = 8
        g_rows = g_bs * num_draft
        g_logits = logits[:g_rows].clone()
        g_temps = temps[:g_rows].clone()
        g_ks = top_ks[:g_rows].clone()
        g_ps = top_ps[:g_rows].clone()
        g_cands = cands[:g_bs].clone()
        g_coins = coins[:g_bs].clone()
        g_final = final_coins[:g_bs].clone()
        g_pool = pool_idx[:g_bs].clone()
        g_p = torch.full((g_rows,), -1, dtype=torch.int32, device="cuda")
        g_ai = torch.full((g_bs, num_draft), -1, dtype=torch.int32, device="cuda")
        g_an = torch.zeros((g_bs,), dtype=torch.int32, device="cuda")

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_p.fill_(-1)
            g_ai.fill_(-1)
            g_res = try_verify_softmax_deferred(g_logits, g_temps, g_ks, g_ps)
            assert g_res is not None
            g_tp, g_def = g_res
            g_tp = fused_topk_topp_renorm(g_tp, g_ks, g_ps, in_place_skip=True).view(
                g_bs, num_draft, vocab
            )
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
                deferred_target=g_def,
            )

        for mode in ("open", "mixed", "greedy", "top_p", "top_k", "open"):
            g_ks.fill_(_TOP_K_DISABLED)
            g_ps.fill_(1.0)
            if mode == "mixed":
                g_ks[0:num_draft] = 1
                g_ks[num_draft : 2 * num_draft] = 32
                g_ps[2 * num_draft : 3 * num_draft] = 0.9
            elif mode == "greedy":
                g_ks.fill_(1)
            elif mode == "top_p":
                g_ps.fill_(0.95)
            elif mode == "top_k":
                g_ks.fill_(64)
            graph.replay()

            dense = try_verify_softmax(g_logits, g_temps, g_ks)
            assert dense is not None
            dense = fused_topk_topp_renorm(dense, g_ks, g_ps, in_place_skip=True).view(
                g_bs, num_draft, vocab
            )
            r_p = torch.full((g_rows,), -1, dtype=torch.int32, device="cuda")
            r_ai = torch.full((g_bs, num_draft), -1, dtype=torch.int32, device="cuda")
            r_an = torch.zeros((g_bs,), dtype=torch.int32, device="cuda")
            chain_speculative_sampling_target_only(
                predicts=r_p,
                accept_index=r_ai,
                accept_token_num=r_an,
                candidates=g_cands,
                uniform_samples=g_coins,
                uniform_samples_for_final_sampling=g_final,
                target_probs=dense,
                draft_probs=dp,
                enable_pdl=False,
                use_draft_prob=True,
                reject_draft_prob_threshold=1.0,
                draft_pool_indices=g_pool,
            )
            assert torch.equal(g_an, r_an)
            assert torch.equal(g_ai, r_ai)
            assert torch.equal(g_p, r_p)
        graph.reset()


def test_chain_verify_deferred_uses_int64_logit_and_pool_offsets() -> None:
    """Deferred chain verify addresses >2^31-element logit and pool strides."""
    vocab, num_draft, bs = 32768, 2, 2
    stride = (1 << 30) + 1024
    if torch.cuda.mem_get_info()[0] < 16 * (1 << 30):
        pytest.skip("requires 16 GiB free for >2^31-element logit and pool strides")
    logits_raw = None
    draft_probs = None
    try:
        rows = bs * num_draft
        logits_raw = torch.empty(
            (rows - 1) * stride + vocab, dtype=torch.bfloat16, device="cuda"
        )
        logits = logits_raw.as_strided((rows, vocab), (stride, 1))
        assert 2 * logits.stride(0) > (1 << 31)
        for r in range(rows):
            logits[r].fill_(-20.0)
        # Row 0 (req 0, step 0): accepts tok 10.
        logits[0, 10] = 10.0
        # Row 1 (req 0, step 1): bonus draws tok 25.
        logits[1, 25] = 10.0
        # Row 2 (req 1, step 0): rejects tok 11 and draws tok 32760.
        logits[2, 32760] = 10.0
        # Row 3 (req 1, step 1): unused tail.
        logits[3, 0] = 10.0

        temps = torch.ones((rows,), dtype=torch.float32, device="cuda")
        top_ks = torch.full((rows,), _TOP_K_DISABLED, dtype=torch.int32, device="cuda")
        top_ps = torch.ones((rows,), dtype=torch.float32, device="cuda")
        tp = torch.empty((bs, num_draft, vocab), dtype=torch.float32, device="cuda")
        _, deferred = triton_large_vocab_softmax_deferred(
            logits,
            tp.view(rows, vocab),
            temp_arr=temps,
            top_ks=top_ks,
            top_ps=top_ps,
            enable_pdl=False,
        )

        pool_rows = (1 << 31) // (num_draft * vocab) + 2
        draft_probs = torch.empty(
            (pool_rows, num_draft, vocab), dtype=torch.float32, device="cuda"
        )
        pool_idx = torch.tensor([1, pool_rows - 1], dtype=torch.int32, device="cuda")
        draft_probs[pool_idx] = 0.0
        draft_probs[1, 0, 10] = 0.5
        draft_probs[pool_rows - 1, 0, 11] = 1.0

        cands = torch.tensor([[0, 10], [0, 11]], dtype=torch.int32, device="cuda")
        coins = torch.full((bs, num_draft), 0.5, dtype=torch.float32, device="cuda")
        final_coins = torch.full((bs,), 0.5, dtype=torch.float32, device="cuda")
        predicts = torch.full((rows,), -1, dtype=torch.int32, device="cuda")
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
            draft_probs=draft_probs,
            enable_pdl=False,
            use_draft_prob=True,
            reject_draft_prob_threshold=1.0,
            draft_pool_indices=pool_idx,
            deferred_target=deferred,
        )
        assert accept_num.tolist() == [1, 0]
        assert predicts.view(bs, num_draft)[0].tolist() == [10, 25]
        assert predicts.view(bs, num_draft)[1, 0].item() == 32760
    finally:
        logits_raw = None
        draft_probs = None
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def test_chain_verify_deferred_rejects_invalid_contract() -> None:
    """Deferred chain verify raises explicitly instead of falling back."""
    bs, num_draft, vocab = 2, 4, 32768
    cands, coins, final_coins, tp, dp, _, _ = _make_chain_verify_case(
        bs, num_draft, vocab, has_pool=False, seed=41
    )
    predicts = torch.full((bs * num_draft,), -1, dtype=torch.int32, device="cuda")
    accept_index = torch.full((bs, num_draft), -1, dtype=torch.int32, device="cuda")
    accept_num = torch.zeros((bs,), dtype=torch.int32, device="cuda")
    deferred = DeferredTargetProbs(
        logits=torch.randn(
            (bs * num_draft, vocab), dtype=torch.bfloat16, device="cuda"
        ),
        row_state=torch.full(
            (bs * num_draft,), DEFERRED_TARGET_UNCUT, dtype=torch.int32, device="cuda"
        ),
        row_stats=torch.zeros((bs * num_draft, 3), dtype=torch.float32, device="cuda"),
    )
    # Invalid threshold must raise ValueError rather than falling back to C++.
    with pytest.raises(ValueError, match="reject_draft_prob_threshold"):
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
            reject_draft_prob_threshold=0.5,
            deferred_target=deferred,
        )
    # Target-only mode (use_draft_prob=False) must raise ValueError.
    with pytest.raises(ValueError, match="deferred_target"):
        chain_speculative_sampling_target_only(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_num,
            candidates=cands,
            uniform_samples=coins,
            uniform_samples_for_final_sampling=final_coins,
            target_probs=tp,
            draft_probs=None,
            enable_pdl=False,
            use_draft_prob=False,
            reject_draft_prob_threshold=1.0,
            deferred_target=deferred,
        )
    # Small vocab below tiled Triton cutoff must raise ValueError.
    small_v = 1024
    small_deferred = DeferredTargetProbs(
        logits=torch.randn(
            (bs * num_draft, small_v), dtype=torch.bfloat16, device="cuda"
        ),
        row_state=deferred.row_state,
        row_stats=deferred.row_stats,
    )
    with pytest.raises(ValueError, match="deferred_target"):
        chain_speculative_sampling_target_only(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_num,
            candidates=cands % small_v,
            uniform_samples=coins,
            uniform_samples_for_final_sampling=final_coins,
            target_probs=tp[:, :, :small_v].contiguous(),
            draft_probs=dp[:, :, :small_v].contiguous(),
            enable_pdl=False,
            use_draft_prob=True,
            reject_draft_prob_threshold=1.0,
            deferred_target=small_deferred,
        )


def test_chain_verify_deferred_zero_residual_falls_back_to_target_support() -> None:
    """Deferred chain verify falls back to target support on zero residual."""
    vocab, num_draft, bs = 65536, 2, 3
    allowed = [512 * i for i in range(58)]
    logits = torch.full((bs * num_draft, vocab), float("-inf"), device="cuda")
    # Row 0: 58 equal allowed tokens, draft[0] = 1 - 57 * FP32(1/58) > x,
    # coin = 1 - 2^-24 rejects proposal 0 with zero positive residual mass.
    logits[0, allowed] = 0.0
    logits[1, allowed] = 0.0
    # Row 1: greedy winner 17 with draft prob 1.0 and coin 1.0 (zero residual).
    logits[2, 17] = 4.0
    logits[3, 17] = 4.0
    # Row 2: all-NaN uncut target has zero target mass and emits vocab - 1.
    logits[4].fill_(float("nan"))
    logits[5].fill_(float("nan"))

    temps = torch.ones((bs * num_draft,), dtype=torch.float32, device="cuda")
    top_ks = torch.tensor(
        [_TOP_K_DISABLED, _TOP_K_DISABLED, 1, 1, _TOP_K_DISABLED, _TOP_K_DISABLED],
        dtype=torch.int32,
        device="cuda",
    )
    top_ps = torch.ones((bs * num_draft,), dtype=torch.float32, device="cuda")

    tp_flat = torch.full(
        (bs * num_draft, vocab), float("nan"), dtype=torch.float32, device="cuda"
    )
    tp_flat, deferred = triton_large_vocab_softmax_deferred(
        logits,
        tp_flat,
        temp_arr=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        enable_pdl=False,
    )
    tp = fused_topk_topp_renorm(tp_flat, top_ks, top_ps, in_place_skip=True).view(
        bs, num_draft, vocab
    )

    dp = torch.zeros((bs, num_draft, vocab), dtype=torch.float32, device="cuda")
    x = float(torch.tensor(1.0 / 58.0, dtype=torch.float32).item())
    p0 = float(torch.tensor(1.0 - 57.0 * x, dtype=torch.float32).item())
    dp[0, 0, allowed] = x
    dp[0, 0, 0] = p0
    dp[1, 0, 17] = 1.0
    dp[2, 0, 0] = 1.0

    cands = torch.tensor([[0, 0], [0, 17], [0, 0]], dtype=torch.int32, device="cuda")
    coins = torch.tensor(
        [[1.0 - 2.0**-24, 0.5], [1.0, 0.5], [0.5, 0.5]],
        dtype=torch.float32,
        device="cuda",
    )
    final_coins = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32, device="cuda")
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
        deferred_target=deferred,
    )
    assert accept_num.tolist() == [0, 0, 0]
    drawn = predicts.view(bs, num_draft)[:, 0].tolist()
    assert drawn[0] == min(allowed)  # Match the materialized path on tied maxima.
    assert drawn[1] == 17
    assert drawn[2] == vocab - 1


def test_single_stream_fused_topk_topp_inside_if_node_graph() -> None:
    """Verify single_stream_fused_topk_topp works in an IF node after renorm."""
    from tokenspeed_kernel.ops.sampling import single_stream_fused_topk_topp
    from tokenspeed_kernel.ops.sampling.cuda import (
        fused_topk_topp_available,
    )
    from tokenspeed_kernel.ops.sampling.cuda import (
        single_stream_fused_topk_topp as cuda_single_stream_fused_topk_topp,
    )
    from tokenspeed_kernel.thirdparty.cuda.fused_topk_topp import (
        _get_side_stream_handle,
    )

    if not fused_topk_topp_available:
        pytest.skip("requires fused_topk_topp CUDA extension")
    assert single_stream_fused_topk_topp is cuda_single_stream_fused_topk_topp

    device = torch.device("cuda", torch.cuda.current_device())
    fused_topk_topp_prepare(device)
    side_before = _get_side_stream_handle(device)
    assert side_before != 0
    with single_stream_fused_topk_topp():
        assert _get_side_stream_handle(device) == 0
        with single_stream_fused_topk_topp():
            assert _get_side_stream_handle(device) == 0
        assert _get_side_stream_handle(device) == 0
    assert _get_side_stream_handle(device) == side_before

    with pytest.raises(RuntimeError, match="unwind"):
        with single_stream_fused_topk_topp():
            assert _get_side_stream_handle(device) == 0
            raise RuntimeError("unwind")
    assert _get_side_stream_handle(device) == side_before

    try:
        _ = torch.cuda.CUDAGraph.begin_capture_to_if_node
        _ = torch.cuda.CUDAGraph.end_capture_to_conditional_node
    except AttributeError:
        pytest.skip("requires PyTorch CUDA graph conditional IF-node API")

    rows, vocab = 4, 8256
    gen = torch.Generator(device=device).manual_seed(41)
    src_outer = torch.softmax(
        torch.randn((rows, vocab), device=device, generator=gen), dim=-1
    )
    src_inner = torch.softmax(
        torch.randn((rows, vocab), device=device, generator=gen), dim=-1
    )
    outer_probs = torch.empty_like(src_outer)
    inner_probs = torch.empty_like(src_inner)
    ks = torch.tensor(
        [16, _TOP_K_DISABLED, 1, _TOP_K_DISABLED], dtype=torch.int32, device=device
    )
    ps = torch.tensor([0.9, 0.85, 1.0, 1.0], dtype=torch.float32, device=device)
    ws_outer = torch.empty(
        (fused_topk_topp_workspace_size(rows, vocab),), dtype=torch.uint8, device=device
    )
    ws_inner = torch.empty_like(ws_outer)
    pred = torch.tensor(True, dtype=torch.bool, device=device)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        outer_probs.copy_(src_outer)
        fused_topk_topp_renorm(
            outer_probs, ks, ps, workspace=ws_outer, out=outer_probs, in_place_skip=True
        )
        inner_probs.copy_(src_inner)
        with single_stream_fused_topk_topp():
            fused_topk_topp_renorm(
                inner_probs,
                ks,
                ps,
                workspace=ws_inner,
                out=inner_probs,
                in_place_skip=True,
            )
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            outer_probs.copy_(src_outer)
            fused_topk_topp_renorm(
                outer_probs,
                ks,
                ps,
                workspace=ws_outer,
                out=outer_probs,
                in_place_skip=True,
            )
            inner_probs.copy_(src_inner)
            graph.begin_capture_to_if_node(pred)
            try:
                with single_stream_fused_topk_topp():
                    fused_topk_topp_renorm(
                        inner_probs,
                        ks,
                        ps,
                        workspace=ws_inner,
                        out=inner_probs,
                        in_place_skip=True,
                    )
            finally:
                graph.end_capture_to_conditional_node()

        for run_inner in (False, True, False, True):
            pred.fill_(run_inner)
            src_outer.copy_(
                torch.softmax(
                    torch.randn((rows, vocab), device=device, generator=gen), dim=-1
                )
            )
            src_inner.copy_(
                torch.softmax(
                    torch.randn((rows, vocab), device=device, generator=gen), dim=-1
                )
            )
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()

            ref_outer = fused_topk_topp_renorm(
                src_outer.clone(), ks, ps, in_place_skip=True
            )
            torch.testing.assert_close(outer_probs, ref_outer, atol=0, rtol=0)
            if run_inner:
                ref_inner = fused_topk_topp_renorm(
                    src_inner.clone(), ks, ps, in_place_skip=True
                )
                torch.testing.assert_close(inner_probs, ref_inner, atol=0, rtol=0)
            else:
                torch.testing.assert_close(inner_probs, src_inner, atol=0, rtol=0)
    finally:
        stream.synchronize()
        graph.reset()
