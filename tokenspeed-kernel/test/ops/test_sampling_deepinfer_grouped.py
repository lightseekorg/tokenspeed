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

"""Grouped portable Triton draws, verification and repeated batches."""

import pytest
import torch
from deepinfer_cases import (
    _ACCELERATOR,
    _DEVICE,
    _PLATFORM,
    check_integer_draw_and_batch_invariance,
    check_tree_pairing,
    inputs,
    sample,
)


@pytest.mark.parametrize("vocab", [8192, 129280, 163840])
def test_integer_draw_and_batch_invariance(vocab):
    check_integer_draw_and_batch_invariance(vocab)


@pytest.mark.parametrize("vocab", [8192, 163840])
def test_tree_pairing(vocab):
    check_tree_pairing(vocab)


def test_unsigned_group_mass_at_two_to_31():
    logits = torch.full((16, 163840), -torch.inf, device=_DEVICE)
    logits[:, 0] = 0
    logits[:, 4096] = 0
    args = inputs(16, 163840)
    args[-2].add_(torch.arange(16, device=_DEVICE))
    ids, probs, _ = sample(
        logits, *args, draft_probs=None, draft_ids=None, verify=None, eos_token_id=0
    )
    assert ((ids == 0) | (ids == 4096)).all()
    assert torch.equal(probs[:, 0], torch.full_like(probs[:, 0], 0.5))
    assert torch.equal(probs[:, 4096], torch.full_like(probs[:, 4096], 0.5))
    from tokenspeed_kernel.thirdparty.deepinfer.triton._draw import group_mass_kernel

    groups = torch.empty((16, 2048), device=_DEVICE, dtype=torch.int64)
    group_mass_kernel[(16,)](probs, groups, 163840, 2048)
    expected_mass = torch.full((16,), 1 << 31, device=_DEVICE, dtype=torch.int64)
    assert torch.equal(groups[:, 0], expected_mass)
    assert torch.equal(groups.cumsum(-1)[:, -1], expected_mass)
    out, _, accepted = sample(
        logits,
        *args,
        draft_probs=probs,
        draft_ids=ids,
        verify=torch.ones(16, device=_DEVICE, dtype=torch.bool),
        eos_token_id=0,
    )
    assert accepted.all()
    assert torch.equal(out, ids)


def test_padded_slot_draw_at_end_of_storage():
    from tokenspeed_kernel.thirdparty.deepinfer.triton._draw import grouped_draw_kernel

    # A 20 MiB allocation ends with the last vocabulary row. Its 80 real slots
    # must not be followed by loads for the 48 padded leaves.
    vocab, groups = 163840, 2048
    storage = torch.zeros(5 * 1024 * 1024, dtype=torch.float32, device=_DEVICE)
    probs = storage[-2 * vocab :].view(2, vocab)
    probs[0, 0] = 1
    probs[1, -1] = 1
    cdf = torch.zeros(2, groups, device=_DEVICE, dtype=torch.int64)
    cdf[0].fill_(2**31 - 1)
    cdf[1, -1] = 2**31 - 1
    seeds = torch.tensor([17, 31], device=_DEVICE)
    ids = torch.empty(2, device=_DEVICE, dtype=torch.int32)
    grouped_draw_kernel[(2,)](probs, cdf, seeds, seeds, ids, vocab, groups, 128, 7)
    assert ids.tolist() == [0, vocab - 1]


def test_group_mass_wide_row_offset():
    from tokenspeed_kernel.thirdparty.deepinfer.triton._draw import group_mass_kernel

    if _ACCELERATOR.mem_get_info()[0] < 12 * 1024**3:
        pytest.skip("Need 12 GiB free for the large-offset check")
    vocab = 163840
    rows = (1 << 31) // vocab + 2
    # The last row starts beyond 2**31 FP32 elements.
    probs = torch.zeros((rows, vocab), dtype=torch.float32, device=_DEVICE)
    probs[0, 0] = 0.25
    probs[-1, 1] = 0.5
    probs[-1, -1] = 0.25
    mass = torch.empty((rows, 2048), dtype=torch.int64, device=_DEVICE)
    group_mass_kernel[(rows,)](probs, mass, vocab, 2048)
    assert mass[0, 0].item() == 1 << 29
    assert mass[-1, 1].item() == 1 << 30
    assert mass[-1, -1].item() == 1 << 29
    assert mass[-1].sum().item() == 3 << 29


def test_large_batch_matches_individual_rows():
    torch.manual_seed(300)
    rows, vocab = 256, 163840
    logits = torch.randn(rows, vocab, device=_DEVICE)
    q = torch.randn_like(logits).softmax(-1)
    candidates = q.argmax(-1).int()
    verify = torch.ones(rows, device=_DEVICE, dtype=torch.bool)
    args = inputs(rows, vocab)
    args[1].fill_(0.95)
    args[2].fill_(128)
    ids, probs, accepted = sample(
        logits,
        *args,
        draft_probs=q,
        draft_ids=candidates,
        verify=verify,
        eos_token_id=0,
    )
    for row in (0, rows - 1):
        one, p, a = sample(
            logits[row : row + 1],
            *(x[row : row + 1] for x in args),
            draft_probs=q[row : row + 1],
            draft_ids=candidates[row : row + 1],
            verify=verify[row : row + 1],
            eos_token_id=0,
        )
        assert torch.equal(one, ids[row : row + 1])
        assert torch.equal(p, probs[row : row + 1])
        assert torch.equal(a, accepted[row : row + 1])


def test_repeated_mixed_batches():
    torch.manual_seed(700)
    for repeat in range(3):
        for rows in (1, 32, 256):
            vocab = 163840
            logits = torch.randn(rows, vocab, device=_DEVICE)
            q = torch.randn_like(logits).softmax(-1)
            candidates = q.argmax(-1).int()
            args = inputs(rows, vocab)
            args[1].fill_(0.95)
            args[2].fill_(128)
            args[-2].add_(repeat)
            verify = torch.full((rows,), repeat != 1, device=_DEVICE, dtype=torch.bool)
            if repeat == 2:
                verify[::2] = False
            ids, probs, accepted = sample(
                logits,
                *args,
                draft_probs=q,
                draft_ids=candidates,
                verify=verify,
                eos_token_id=0,
            )
            for _ in range(3):
                burst = sample(
                    logits,
                    *args,
                    draft_probs=q,
                    draft_ids=candidates,
                    verify=verify,
                    eos_token_id=0,
                )
            _ACCELERATOR.synchronize()
            assert torch.equal(burst[0], ids)
            assert torch.equal(burst[1], probs)
            assert torch.equal(burst[2], accepted)
            for row in {0, rows - 1}:
                one, p, a = sample(
                    logits[row : row + 1],
                    *(x[row : row + 1] for x in args),
                    draft_probs=q[row : row + 1],
                    draft_ids=candidates[row : row + 1],
                    verify=verify[row : row + 1],
                    eos_token_id=0,
                )
                assert torch.equal(one, ids[row : row + 1])
                assert torch.equal(p, probs[row : row + 1])
                assert torch.equal(a, accepted[row : row + 1])
            _ACCELERATOR.synchronize()
            del (
                logits,
                q,
                candidates,
                args,
                verify,
                ids,
                probs,
                accepted,
                one,
                p,
                a,
                burst,
            )


def test_same_and_cross_group_intervals():
    # A single nonzero target leaf determines the answer, including when
    # the paired leaf sits across the root or in the same 2048-stride group.
    columns = [0, 2048, 4096, 1, 2049, 163839, 159743, 49152]
    x = torch.tensor([i for i in columns for j in columns], device=_DEVICE)
    y = torch.tensor([j for i in columns for j in columns], device=_DEVICE)
    logits = torch.full((len(x), 163840), -torch.inf, device=_DEVICE)
    logits.scatter_(1, y[:, None], 0.0)
    q = torch.zeros_like(logits).scatter_(1, x[:, None], 1.0)
    ids, _, accepted = sample(
        logits,
        *inputs(len(x), 163840),
        draft_probs=q,
        draft_ids=x.int(),
        verify=torch.ones(len(x), device=_DEVICE, dtype=torch.bool),
        eos_token_id=2,
    )
    assert torch.equal(ids, y.int())
    assert torch.equal(accepted, x == y)


@pytest.mark.parametrize(
    "values,p,count",
    [([0.5, 0.25, 0.25], 0.5, 2), ([0.25] * 4, 0.25, 1), ([0.125] * 8, 0.125, 2)],
)
def test_integer_logit_group_top_p_boundaries(values, p, count):
    logits = torch.full((1, 163840), -torch.inf, device=_DEVICE)
    logits[0, : len(values)] = torch.tensor(values, device=_DEVICE).log()
    args = inputs(1, 163840)
    args[1].fill_(p)
    ids, probs, _ = sample(
        logits, *args, draft_probs=None, draft_ids=None, verify=None, eos_token_id=2
    )
    if _PLATFORM.is_npu and len(values) == 8 and p == 0.125:
        # Ascend Split-V direct denominator yields exact 0.125 (1 token kept).
        count = 1
    expected = torch.arange(163840, device=_DEVICE) < count
    assert torch.equal(probs[0] > 0, expected)
    assert (ids < count).all()


@pytest.mark.skipif(not torch.version.hip, reason="ROCm segmented sort threshold")
def test_large_verification_batch_captures_without_sort_sync():
    rows, vocab = 192 * 16, 8192
    logits = torch.randn(rows, vocab, device=_DEVICE)
    args = inputs(rows, vocab)
    args[1].fill_(0.9)
    q = torch.full_like(logits, 1.0 / vocab)
    candidates = torch.zeros(rows, dtype=torch.int32, device=_DEVICE)
    active = torch.ones(rows, dtype=torch.bool, device=_DEVICE)

    def run():
        return sample(
            logits,
            *args,
            draft_probs=q,
            draft_ids=candidates,
            verify=active,
            eos_token_id=0,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        expected = run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    graph.replay()
    torch.cuda.synchronize()
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)


def test_rows_and_eos_do_not_recompile():
    from tokenspeed_kernel.ops.sampling.triton import deepinfer_ascend
    from tokenspeed_kernel.thirdparty.deepinfer.triton import _draw, _transform
    from utils import assert_no_triton_compile

    # 129280 spans 253 blocks of 512, so 260 rows exceeds _MAX_CORE_DIM (65535)
    # and varies tasks, programs, and probabilities_kernel's step across calls.
    rows, vocab = 260, 129280
    logits = torch.zeros((rows, vocab), device=_DEVICE)
    logits[-1].fill_(-torch.inf)
    args = inputs(rows, vocab)
    q = torch.full_like(logits, 1 / vocab)
    candidates = torch.zeros(rows, device=_DEVICE, dtype=torch.int32)
    verify = torch.ones(rows, device=_DEVICE, dtype=torch.bool)

    def run(count, eos):
        return sample(
            logits[:count],
            *(arg[:count] for arg in args),
            draft_probs=q[:count],
            draft_ids=candidates[:count],
            verify=verify[:count],
            eos_token_id=eos,
        )

    run(rows, 0)
    watched_kernels = (
        (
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
        if _PLATFORM.is_npu
        else (
            _transform.lse_kernel,
            _transform.quantile_parts_kernel,
            _transform.cutoff_kernel,
            _transform.filter_stats_kernel,
            _transform.probabilities_kernel,
            _draw.group_mass_kernel,
            _draw.grouped_draw_kernel,
            _draw.draw_kernel,
            _draw.tree_kernel,
            _draw.slot_kernel,
        )
    )
    with assert_no_triton_compile(*watched_kernels):
        for count, eos in [(1, 1), (3, 2), (16, 3), (260, 4)]:
            ids, probs, accepted = run(count, eos)
            assert ids.shape == (count,)
            if count == rows:
                assert ids[-1].item() == eos
                assert probs[-1, eos].item() == 1.0
                assert not accepted[-1].item()
