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

import pytest
import torch
from tokenspeed_kernel.numerics.torch.sampling import torch_topk_topp_renorm
from tokenspeed_kernel.ops.sampling.block_verify import torch_block_verify
from tokenspeed_kernel.ops.sampling.cuda import (
    block_speculative_sampling_sparse_q,
    chain_speculative_sampling_sparse_q,
    chain_speculative_sampling_target_only,
    fused_topk_topp_prepare,
    fused_topk_topp_renorm,
    fused_topk_topp_workspace_size,
)
from tokenspeed_kernel.ops.sampling.flashinfer import (
    softmax,
    softmax_batch_invariant,
    sparse_softmax_batch_invariant,
)
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_nvidia, reason="CUDA sampling kernels require NVIDIA"
)

_TOP_K_DISABLED = 1 << 30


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
    chain_speculative_sampling_target_only(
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
        chain_speculative_sampling_target_only(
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
        chain_speculative_sampling_target_only(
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

    # The sparse chain and dense chain verifiers must apply the same last-valid
    # fallback instead of emitting zero-probability token 255.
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
    chain_speculative_sampling_target_only(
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


def test_chain_speculative_sampling_empty_residual_falls_back_to_target() -> None:
    """When FP32 q slightly exceeds a one-hot target and rejects, sample from target."""
    bs, width, vocab, top_k, pool = 1, 4, 163840, 3, 2
    slots = torch.tensor([1], dtype=torch.int32, device="cuda")
    ids = torch.tensor([[0, 128, 132]], dtype=torch.int32, device="cuda")
    # Inject a slightly >1.0 fp32 probability directly so the fallback test does
    # not depend on softmax rounding producing an unnormalized row.
    probs = torch.tensor(
        [[1.0 + (2.0**-23), 0.0, 0.0]], dtype=torch.float32, device="cuda"
    )

    draft_q = torch.zeros((pool, width - 1, top_k), dtype=torch.float32, device="cuda")
    draft_q_ids = torch.zeros(
        (pool, width - 1, top_k), dtype=torch.int32, device="cuda"
    )
    draft_q_slot = torch.full((pool, width), -1, dtype=torch.int32, device="cuda")
    draft_q_pos = torch.zeros((pool, width), dtype=torch.int32, device="cuda")
    draft_q[1, 0] = probs[0]
    draft_q_ids[1, 0] = ids[0]
    draft_q_slot[1, 1] = 0
    candidates = torch.zeros((bs, width), dtype=torch.int32, device="cuda")

    target_probs = torch.zeros((bs, width, vocab), dtype=torch.float32, device="cuda")
    target_probs[0, :, 0] = 1.0
    coins = torch.full(
        (bs, width), 1.0 - (2.0**-24), dtype=torch.float32, device="cuda"
    )
    u_final = torch.tensor([0.5], dtype=torch.float32, device="cuda")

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
    assert at_sp.tolist() == [0]
    assert p_sp[0].item() == 0

    dense_draft = torch.full(
        (pool, width, vocab), 2.0, dtype=torch.float32, device="cuda"
    )
    dense_draft[1, 0].zero_()
    dense_draft[1, 0].scatter_(0, ids[0].long(), probs[0])
    p_dn = torch.full((bs * width,), -1, dtype=torch.int32, device="cuda")
    ai_dn = torch.full((bs, width), -1, dtype=torch.int32, device="cuda")
    at_dn = torch.full((bs,), -1, dtype=torch.int32, device="cuda")
    chain_speculative_sampling_target_only(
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
    assert at_dn.tolist() == [0]
    assert p_dn[0].item() == 0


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
