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

from __future__ import annotations

from test.utils import assert_no_triton_compile
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.ops.sampling.triton import (
    accumulate_counts_inplace,
    apply_penalties_logit_bias_inplace,
    penalties,
    selected_token_logprobs,
    set_prompt_mask_bits,
    verify,
    verify_chain_target_sampled,
)


def test_verify_chain_target_sampled_prefix_compare(device: str) -> None:
    candidates = torch.tensor(
        [
            [10, 11, 12, 13],
            [20, 21, 22, 23],
            [30, 31, 32, 33],
        ],
        dtype=torch.int32,
        device=device,
    )
    target_sampled = torch.tensor(
        [
            [11, 12, 99, 77],
            [99, 21, 22, 23],
            [31, 32, 33, 34],
        ],
        dtype=torch.int32,
        device=device,
    ).reshape(-1)
    bs, n = candidates.shape
    predicts = torch.full((bs * n,), -1, dtype=torch.int32, device=device)
    accept_index = torch.full((bs, n), -1, dtype=torch.int32, device=device)
    accept_length = torch.full((bs,), -1, dtype=torch.int32, device=device)

    verify_chain_target_sampled(
        predicts,
        accept_index,
        accept_length,
        candidates,
        target_sampled,
        write_rejected_targets=False,
    )

    torch.testing.assert_close(
        accept_length.cpu(), torch.tensor([2, 0, 3], dtype=torch.int32)
    )
    torch.testing.assert_close(
        accept_index.cpu(),
        torch.tensor(
            [[0, 1, 2, -1], [4, -1, -1, -1], [8, 9, 10, 11]],
            dtype=torch.int32,
        ),
    )
    expected_prefixes = [
        (0, torch.tensor([11, 12, 99], dtype=torch.int32)),
        (4, torch.tensor([99], dtype=torch.int32)),
        (8, torch.tensor([31, 32, 33, 34], dtype=torch.int32)),
    ]
    for start, expected in expected_prefixes:
        torch.testing.assert_close(
            predicts[start : start + expected.numel()].cpu(), expected
        )


def test_chain_verifier_reuses_compile_after_one_token_offset(device: str) -> None:
    width = 8
    storage = torch.arange(width + 1, dtype=torch.int32, device=device)
    targets = storage[2:].clone()
    targets = torch.cat((targets, targets[-1:]))
    predicts = torch.zeros_like(targets)
    indices = torch.full_like(targets, -1).view(1, width)
    length = torch.zeros(1, dtype=torch.int32, device=device)

    def run(window):
        verify_chain_target_sampled(
            predicts,
            indices,
            length,
            window.view(1, width),
            targets,
            write_rejected_targets=False,
        )

    kernel = verify._verify_chain_target_sampled_kernel
    kernel.device_caches.clear()
    run(storage[:-1])
    assert length.item() == 0
    with assert_no_triton_compile(kernel):
        run(storage[1:])
    assert length.item() == width - 1
    torch.testing.assert_close(predicts, targets)


def test_chain_verifier_reuses_compile_for_mixed_batch_target_rows(
    device: str,
) -> None:
    """A mixed batch verifies its decode requests' target tokens from the
    request after its extends on, at any row of the sampled targets."""
    # Odd-width rows start later requests' candidates and targets unaligned.
    width = 3
    rows = 6
    sampled = torch.arange(rows * width, dtype=torch.int64, device=device).view(
        rows, width
    )
    candidates = sampled.to(torch.int32).clone()
    candidates[:, 1:] = sampled[:, :-1].to(torch.int32)

    def run(first: int) -> torch.Tensor:
        count = rows - first
        predicts = torch.zeros(count * width, dtype=torch.int32, device=device)
        indices = torch.full((count, width), -1, dtype=torch.int32, device=device)
        lengths = torch.zeros(count, dtype=torch.int32, device=device)
        verify_chain_target_sampled(
            predicts,
            indices,
            lengths,
            candidates[first:],
            sampled[first:],
            write_rejected_targets=True,
        )
        return lengths

    kernel = verify._verify_chain_target_sampled_kernel
    kernel.device_caches.clear()
    assert torch.all(run(0) == width - 1)
    with assert_no_triton_compile(kernel):
        for first in (1, 2, 3):
            assert torch.all(run(first) == width - 1)


@pytest.mark.parametrize("with_prompt", [False, True])
@pytest.mark.parametrize("with_chain", [False, True])
def test_apply_penalties_logit_bias_inplace_matches_torch_reference(
    device: str,
    with_chain: bool,
    with_prompt: bool,
) -> None:
    torch.manual_seed(1234)
    bs, n, vocab_size, pool_rows = 2, 3, 257, 5
    rows = bs * n
    logits = torch.randn((rows, vocab_size), dtype=torch.float32, device=device)
    req_pool_indices = torch.tensor([1, 3], dtype=torch.int32, device=device)
    counts = torch.zeros((pool_rows, vocab_size), dtype=torch.int32, device=device)
    counts[1, torch.tensor([3, 17, 17, 88], device=device)] = torch.tensor(
        [1, 2, 2, 5], dtype=torch.int32, device=device
    )
    counts[3, torch.tensor([5, 99, 101], device=device)] = torch.tensor(
        [4, 1, 3], dtype=torch.int32, device=device
    )
    logit_bias = torch.zeros(
        (pool_rows, vocab_size), dtype=torch.bfloat16, device=device
    )
    logit_bias[1, 3] = 1.25
    logit_bias[1, 99] = -0.5
    logit_bias[3, 5] = -2.0
    logit_bias[3, 101] = 0.75
    freq = torch.tensor(
        [0.0, 0.4, 0.0, -0.25, 0.0], dtype=torch.bfloat16, device=device
    )
    pres = torch.tensor([0.0, 0.2, 0.0, 0.5, 0.0], dtype=torch.bfloat16, device=device)
    rep = torch.tensor([1.0, 1.2, 1.0, 1.5, 1.0], dtype=torch.bfloat16, device=device)

    ref = logits.clone()
    expanded_pool = torch.repeat_interleave(req_pool_indices.long(), n, dim=0)
    counts_sel = counts.index_select(0, expanded_pool)
    candidates = None
    if with_chain:
        candidates = torch.tensor([[5, 17], [17, 5], [17, 99]], device=device).T
        for request in range(bs):
            for pos in range(n):
                for token in candidates[request, 1 : pos + 1]:
                    counts_sel[request * n + pos, token] += 1
    active = counts_sel > 0
    counts_f = counts_sel.to(ref.dtype)
    active_f = active.to(ref.dtype)
    prompt_mask = None
    repeated = active
    if with_prompt:
        # Prompt tokens take the repetition penalty only: 40 and 256 are
        # new to slot 1, 17 is counted too, slot 3 has the word's high bit.
        prompt_mask = torch.zeros(
            (pool_rows, (vocab_size + 31) // 32), dtype=torch.int32, device=device
        )
        prompt = {1: [17, 40, 256, 40], 3: [31, 63, 5000]}
        slots = [slot for slot, ids in prompt.items() for _ in ids]
        set_prompt_mask_bits(
            prompt_mask,
            torch.tensor(slots, dtype=torch.int32, device=device),
            torch.tensor(sum(prompt.values(), []), dtype=torch.int32, device=device),
            vocab_size,
        )
        in_prompt = torch.zeros(
            (pool_rows, vocab_size), dtype=torch.bool, device=device
        )
        for slot, ids in prompt.items():
            in_prompt[slot, [t for t in ids if t < vocab_size]] = True
        repeated = active | in_prompt.index_select(0, expanded_pool)
    rep_sel = rep.index_select(0, expanded_pool).to(ref.dtype).unsqueeze(-1)
    freq_sel = freq.index_select(0, expanded_pool).to(ref.dtype).unsqueeze(-1)
    pres_sel = pres.index_select(0, expanded_pool).to(ref.dtype).unsqueeze(-1)
    scales = torch.where(repeated, rep_sel.expand_as(ref), torch.ones_like(ref))
    ref = torch.where(ref > 0, ref / scales, ref * scales)
    ref = ref - freq_sel * counts_f - pres_sel * active_f
    ref = ref + logit_bias.index_select(0, expanded_pool).to(ref.dtype)

    out = logits.clone()
    returned = apply_penalties_logit_bias_inplace(
        out,
        req_pool_indices,
        counts,
        logit_bias,
        freq,
        pres,
        rep,
        num_tokens_per_req=n,
        candidates=candidates,
        prompt_mask=prompt_mask,
    )

    assert returned.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out, ref, rtol=0, atol=1e-5)


def test_penalty_kernel_reuses_compile_after_one_token_offset(device: str) -> None:
    width, vocab = 8, 32
    storage = torch.arange(width + 1, dtype=torch.int32, device=device)
    aligned = storage[:-1].view(1, width)
    shifted = storage[1:].view(1, width)
    logits = torch.zeros((width, vocab), device=device)
    pool = torch.zeros(1, dtype=torch.int32, device=device)
    counts = torch.zeros((1, vocab), dtype=torch.int32, device=device)
    bias = torch.zeros_like(counts, dtype=torch.bfloat16)
    one = torch.ones(1, dtype=torch.bfloat16, device=device)
    zero = torch.zeros_like(one)

    def run(candidates: torch.Tensor) -> None:
        apply_penalties_logit_bias_inplace(
            logits,
            pool,
            counts,
            bias,
            one,
            zero,
            one,
            num_tokens_per_req=width,
            candidates=candidates,
        )

    kernel = penalties._apply_penalties_logit_bias_inplace_kernel
    kernel.device_caches.clear()
    run(aligned)
    logits.zero_()
    with assert_no_triton_compile(kernel):
        run(shifted)
    # The last row sees shifted draft IDs 2 through width, excluding the anchor.
    expected = torch.zeros_like(logits[-1])
    expected[2 : width + 1] = -1
    torch.testing.assert_close(logits[-1], expected)


def test_prompt_mask_bits_reuse_compile_across_batch_sizes(device: str) -> None:
    vocab = 100
    mask = torch.zeros((3, (vocab + 31) // 32), dtype=torch.int32, device=device)

    def run(slots: list[int], tokens: list[int]) -> None:
        set_prompt_mask_bits(
            mask,
            torch.tensor(slots, dtype=torch.int32, device=device),
            torch.tensor(tokens, dtype=torch.int32, device=device),
            vocab,
        )

    kernel = penalties._set_prompt_mask_bits_kernel
    kernel.device_caches.clear()
    run([1], [0])
    with assert_no_triton_compile(kernel):
        run([2, 2, 1, 2], [31, 31, 99, 100])
    words = mask.cpu()
    assert words[1, 0] == 1 and words[1, 3] == 1 << 3
    assert words[2, 0] == -(2**31)  # bit 31 is the int32 sign bit
    assert words[0].eq(0).all() and words[2, 1:].eq(0).all()


def test_prompt_mask_bits_follow_strides(device: str) -> None:
    vocab = 100
    words = (vocab + 31) // 32
    # Every other word of a wider buffer: the mask view's columns have stride 2.
    storage = torch.zeros((3, 2 * words), dtype=torch.int32, device=device)
    mask = storage[:, ::2]
    tokens = torch.tensor([5, 6, 7, 40], dtype=torch.int32, device=device)[::2]
    slots = torch.tensor([2], dtype=torch.int32, device=device).expand(2)
    assert tokens.stride(0) == 2 and slots.stride(0) == 0
    set_prompt_mask_bits(mask, slots, tokens, vocab)
    words_cpu = mask.cpu()
    assert words_cpu[2, 0] == (1 << 5) | (1 << 7)
    assert words_cpu[2, 1:].eq(0).all() and words_cpu[:2].eq(0).all()
    assert torch.count_nonzero(storage[:, 1::2]).item() == 0


def test_penalty_kernel_reads_strided_prompt_mask(device: str) -> None:
    vocab = 70
    words = (vocab + 31) // 32
    pool = torch.tensor([1], dtype=torch.int32, device=device)
    counts = torch.zeros((2, vocab), dtype=torch.int32, device=device)
    bias = torch.zeros_like(counts, dtype=torch.bfloat16)
    rep = torch.tensor([1.0, 2.0], dtype=torch.bfloat16, device=device)
    zero = torch.zeros_like(rep)
    # Mask words interleaved with words of all ones that must not be read.
    storage = torch.full((2, 2 * words), -1, dtype=torch.int32, device=device)
    mask = storage[:, ::2]
    mask.zero_()
    set_prompt_mask_bits(
        mask,
        torch.ones(2, dtype=torch.int32, device=device),
        torch.tensor([3, 69], dtype=torch.int32, device=device),
        vocab,
    )
    logits = torch.ones((1, vocab), device=device)
    apply_penalties_logit_bias_inplace(
        logits, pool, counts, bias, zero, zero, rep, prompt_mask=mask
    )
    expected = torch.ones((1, vocab), device=device)
    expected[0, [3, 69]] = 0.5
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)


def test_accumulate_counts_inplace_matches_index_put_reference(device: str) -> None:
    counts = torch.zeros((4, 64), dtype=torch.int32, device=device)
    counts[1, 10] = 5
    pool_idx = torch.tensor([1, 1, 2, 2, 2, 3], dtype=torch.int32, device=device)
    tokens = torch.tensor([10, 10, 11, 12, 12, 63], dtype=torch.int32, device=device)
    weights = torch.tensor([1, 2, 1, 0, 3, 4], dtype=torch.int32, device=device)

    ref = counts.clone()
    ref.index_put_((pool_idx, tokens.long()), weights, accumulate=True)
    accumulate_counts_inplace(counts, pool_idx, tokens, weights)

    torch.testing.assert_close(counts, ref)


def _strided_count_case(device: str, bs: int, strided: bool):
    width, vocab = 16, 64
    storage = torch.zeros(
        (4, vocab * (2 if strided else 1)), dtype=torch.int32, device=device
    )
    counts = storage[:, ::2] if strided else storage
    # A valid-but-wrong pool tail makes the old contiguous-pointer bug fail
    # deterministically without intentionally causing a device fault.
    pool_storage = torch.full((16,), 3, dtype=torch.int32, device=device)
    pool_storage[:bs] = torch.arange(1, bs + 1, dtype=torch.int32, device=device)
    pool = pool_storage[:bs].unsqueeze(-1).expand(-1, width).reshape(-1)
    step = 2 if strided else 1
    token_storage = torch.full(
        (bs * width * step,), 63, dtype=torch.int64, device=device
    )
    weight_storage = torch.full(
        (bs * width * step,), 7, dtype=torch.int32, device=device
    )
    tokens, weights = token_storage[::step], weight_storage[::step]
    tokens.copy_(torch.arange(bs * width, device=device) % vocab)
    weights.fill_(1)
    tokens[0], tokens[-1] = -1, vocab
    weights[1] = 0
    return storage, counts, pool, tokens, weights


@pytest.mark.parametrize("bs", [1, 2])
@pytest.mark.parametrize("strided", [False, True])
def test_accumulate_counts_broadcast_and_strided_views(
    device: str, bs: int, strided: bool
) -> None:
    storage, counts, pool, tokens, weights = _strided_count_case(device, bs, strided)
    assert pool.stride(0) == (0 if bs == 1 else 1)
    expected = counts.cpu().clone()
    pool_cpu, token_cpu, weight_cpu = pool.cpu(), tokens.cpu(), weights.cpu()
    valid = (token_cpu >= 0) & (token_cpu < expected.shape[1]) & (weight_cpu != 0)
    expected.index_put_(
        (pool_cpu[valid].long(), token_cpu[valid]), weight_cpu[valid], accumulate=True
    )
    accumulate_counts_inplace(counts, pool, tokens, weights)
    torch.testing.assert_close(counts.cpu(), expected, rtol=0, atol=0)
    if strided:
        assert torch.count_nonzero(storage[:, 1::2]).item() == 0


@pytest.mark.parametrize("bs", [1, 2])
@pytest.mark.parametrize("strided", [False, True])
def test_accumulate_counts_wrapper_forwards_actual_strides(
    monkeypatch, bs: int, strided: bool
) -> None:
    _, counts, pool, tokens, weights = _strided_count_case("cpu", bs, strided)
    launches = []

    class CaptureKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append((args, kwargs))

            return launch

    fake_counts = SimpleNamespace(
        ndim=2,
        device=SimpleNamespace(type="cuda"),
        dtype=counts.dtype,
        shape=counts.shape,
        stride=counts.stride,
    )
    monkeypatch.setattr(penalties, "_accumulate_counts_inplace_kernel", CaptureKernel())
    accumulate_counts_inplace(fake_counts, pool, tokens, weights)
    assert len(launches) == 1
    args, kwargs = launches[0]
    assert kwargs["counts_row_stride"] == counts.stride(0)
    assert kwargs["counts_col_stride"] == counts.stride(1)
    for name, tensor in zip(("pool_idx", "tokens", "weights"), args[1:]):
        assert kwargs[f"{name}_stride"] == tensor.stride(0)
    assert kwargs["pool_idx_stride"] == (0 if bs == 1 else 1)


def test_selected_token_logprobs_matches_torch_reference(device: str) -> None:
    torch.manual_seed(55)
    rows, vocab_size = 5, 513
    logits = torch.randn((rows, vocab_size), dtype=torch.float32, device=device) * 2.0
    logits[2, 17] = float("-inf")
    tokens = torch.tensor([3, 99, 17, 128, 512], dtype=torch.int32, device=device)

    actual = selected_token_logprobs(logits, tokens)
    expected = (
        torch.log_softmax(logits, dim=-1)
        .gather(-1, tokens.long().unsqueeze(-1))
        .squeeze(-1)
    )

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("write_tail", [False, True])
@pytest.mark.parametrize("width", [1, 8])
def test_masked_chain_keeps_inactive_outputs_and_replays(device, write_tail, width):
    candidates = torch.arange(8 * width, device=device, dtype=torch.int32).view(
        8, width
    )
    targets = torch.cat((candidates[:, 1:], candidates[:, -1:]), dim=1).long()
    targets[::2, 0] = -1
    predicts = torch.full((8 * width,), 777, device=device, dtype=torch.int32)
    indices = torch.full((8, width), -1, device=device, dtype=torch.int32)
    lengths = torch.full((8,), 99, device=device, dtype=torch.int32)
    mask_storage = torch.ones(17, device=device, dtype=torch.bool)
    mask = mask_storage[1::2]

    def run(bs):
        verify_chain_target_sampled(
            predicts,
            indices[:bs],
            lengths,
            candidates[:bs],
            targets[:bs],
            write_rejected_targets=write_tail,
            active_mask=mask[:bs],
        )

    run(8)
    kernel = verify._verify_chain_target_sampled_kernel
    graph = torch.cuda.CUDAGraph()
    with assert_no_triton_compile(kernel):
        run(3)
        with torch.cuda.graph(graph):
            run(8)
    for selected in ([False] * 8, [True] * 8, [True, False] * 4):
        mask.copy_(torch.tensor(selected, device=device))
        predicts.fill_(777)
        indices.fill_(-1)
        lengths.fill_(99)
        graph.replay()
        expected_p = torch.full((8, width), 777, dtype=torch.int32)
        expected_i = torch.full((8, width), -1, dtype=torch.int32)
        expected_n = torch.full((8,), 99, dtype=torch.int32)
        draft, target = candidates.cpu(), targets.cpu().to(torch.int32)
        for row in range(8):
            if not selected[row]:
                continue
            accepted = 0
            while (
                accepted + 1 < width
                and draft[row, accepted + 1] == target[row, accepted]
            ):
                accepted += 1
            expected_n[row] = accepted
            expected_i[row, : accepted + 1] = row * width + torch.arange(accepted + 1)
            if write_tail:
                expected_p[row] = target[row]
            else:
                expected_p[row, : accepted + 1] = target[row, : accepted + 1]
        assert torch.equal(predicts.cpu().view(8, width), expected_p)
        assert torch.equal(indices.cpu(), expected_i)
        assert torch.equal(lengths.cpu(), expected_n)


def test_masked_chain_far_mask_stride(device):
    stride = 2**30 + 17
    if torch.cuda.mem_get_info()[0] < 2 * stride + 2**30:
        pytest.skip("large mask-stride test needs 3 GiB")
    storage = torch.empty(2 * stride + 1, device=device, dtype=torch.bool)
    mask = storage[::stride]
    mask.copy_(torch.tensor([False, True, False], device=device))
    candidates = torch.tensor(
        [[0, 1], [2, 3], [4, 5]], device=device, dtype=torch.int32
    )
    target = candidates + 1
    predict = torch.full((6,), 777, device=device, dtype=torch.int32)
    indices = torch.full((3, 2), -1, device=device, dtype=torch.int32)
    lengths = torch.full((3,), 99, device=device, dtype=torch.int32)
    verify_chain_target_sampled(
        predict,
        indices,
        lengths,
        candidates,
        target,
        write_rejected_targets=True,
        active_mask=mask,
    )
    assert predict.cpu().tolist() == [777, 777, 3, 4, 777, 777]
    assert lengths.cpu().tolist() == [99, 1, 99]
    with pytest.raises(ValueError, match="active_mask"):
        verify_chain_target_sampled(
            predict,
            indices,
            lengths,
            candidates,
            target,
            write_rejected_targets=True,
            active_mask=mask.int(),
        )
