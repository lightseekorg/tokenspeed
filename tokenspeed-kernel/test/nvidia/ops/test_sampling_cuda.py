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
from tokenspeed_kernel.ops.sampling.cuda import (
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
