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

"""Synthetic-acceptance verify outputs match the reference in one launch."""

from test.utils import assert_no_triton_compile

import pytest
import torch
from tokenspeed_kernel.ops.sampling import (
    DeferredTargetProbs,
    sample_synthetic_targets,
    write_synthetic_verify_outputs,
)
from tokenspeed_kernel.ops.sampling._deferred_target import (
    DEFERRED_TARGET_MATERIALIZED,
    DEFERRED_TARGET_UNCUT,
    materialize_deferred_rows_torch,
)
from tokenspeed_kernel.ops.sampling.triton.large_vocab_softmax import (
    triton_large_vocab_softmax,
    triton_large_vocab_softmax_deferred,
)
from tokenspeed_kernel.ops.sampling.triton.synthetic import (
    _synthetic_target_partials,
    _synthetic_target_reduce,
    _write_synthetic_outputs,
)

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)


def _outputs(rows, width, device):
    sentinel = 7777
    return (
        torch.full((rows * width,), sentinel, dtype=torch.int32, device=device),
        torch.full((rows, width), sentinel, dtype=torch.int32, device=device),
        torch.full((rows,), sentinel, dtype=torch.int32, device=device),
    )


def _inputs(rows, width, target_rows, seed):
    generator = torch.Generator().manual_seed(seed)
    # A wider buffer gives the candidates a row stride past their width.
    candidates = torch.randint(
        0, 1 << 20, (rows, width + 3), dtype=torch.int32, generator=generator
    )[:, :width]
    shape = (rows, width) if target_rows else (rows,)
    targets = torch.randint(0, 1 << 20, shape, dtype=torch.int64, generator=generator)
    # Lengths past the width are clamped to it.
    lengths = torch.randint(
        1, width + 3, (rows,), dtype=torch.int32, generator=generator
    )
    return candidates, targets, lengths


def _expected(candidates, targets, lengths):
    rows, width = candidates.shape
    predict, index, accepted = (
        torch.zeros(rows, width, dtype=torch.int32),
        torch.full((rows, width), -1, dtype=torch.int32),
        torch.empty(rows, dtype=torch.int32),
    )
    for row in range(rows):
        length = min(int(lengths[row]), width)
        target = targets[row, length - 1] if targets.ndim == 2 else targets[row]
        predict[row, : length - 1] = candidates[row, 1:length]
        predict[row, length - 1] = target
        index[row, :length] = torch.arange(row * width, row * width + length)
        accepted[row] = length - 1
    return predict.view(-1), index, accepted


@pytest.mark.parametrize("target_rows", [False, True])
@pytest.mark.parametrize("width", [1, 2, 7, 8, 16])
def test_outputs_match_the_reference_on_both_devices(width, target_rows):
    rows = 37
    candidates, targets, lengths = _inputs(rows, width, target_rows, seed=width)
    expected = _expected(candidates, targets, lengths)
    for device in ("cpu", "cuda"):
        outputs = _outputs(rows, width, device)
        write_synthetic_verify_outputs(
            candidates.to(device),
            targets.to(device),
            lengths.to(device),
            *outputs,
        )
        for actual, reference in zip(outputs, expected):
            assert torch.equal(actual.cpu(), reference), device


def test_batch_sizes_and_lengths_reuse_one_kernel():
    width = 8
    candidates, targets, lengths = _inputs(64, width, True, seed=3)
    candidates, targets, lengths = (t.cuda() for t in (candidates, targets, lengths))
    outputs = _outputs(64, width, "cuda")
    write_synthetic_verify_outputs(candidates, targets, lengths, *outputs)
    with assert_no_triton_compile(_write_synthetic_outputs):
        for rows in (1, 3, 16, 64):
            lengths[:rows].random_(1, width + 1)
            sliced = [o[: rows * width] for o in outputs[:1]] + [
                outputs[1][:rows],
                outputs[2][:rows],
            ]
            write_synthetic_verify_outputs(
                candidates[:rows], targets[:rows], lengths[:rows], *sliced
            )
            reference = _expected(
                candidates[:rows].cpu(), targets[:rows].cpu(), lengths[:rows].cpu()
            )
            for actual, ref in zip(sliced, reference):
                assert torch.equal(actual.cpu(), ref)


def test_mixed_batch_row_offsets_reuse_one_kernel():
    """A mixed batch's decode requests follow its extends, so their
    candidates, targets and lengths are slices from any request on; none may
    compile another kernel."""
    width = 4
    rows = 64
    candidates, targets, lengths = _inputs(rows, width, True, seed=5)
    candidates, targets, lengths = (t.cuda() for t in (candidates, targets, lengths))
    outputs = _outputs(rows, width, "cuda")
    write_synthetic_verify_outputs(candidates, targets, lengths, *outputs)
    with assert_no_triton_compile(_write_synthetic_outputs):
        for first in (1, 2, 3, 5):
            decode = slice(first, rows)
            count = rows - first
            sliced = (
                outputs[0][: count * width],
                outputs[1][:count],
                outputs[2][:count],
            )
            write_synthetic_verify_outputs(
                candidates[decode], targets[decode], lengths[decode], *sliced
            )
            reference = _expected(
                candidates[decode].cpu(), targets[decode].cpu(), lengths[decode].cpu()
            )
            for actual, ref in zip(sliced, reference):
                assert torch.equal(actual.cpu(), ref)


def test_misshaped_or_misplaced_inputs_are_refused():
    candidates, targets, lengths = _inputs(4, 8, True, seed=1)
    with pytest.raises(ValueError, match=r"targets must be \[4\] or \[4, 8\]"):
        write_synthetic_verify_outputs(
            candidates, targets[:, :3], lengths, *_outputs(4, 8, "cpu")
        )
    with pytest.raises(ValueError, match="share the candidates' device"):
        write_synthetic_verify_outputs(
            candidates, targets, lengths, *_outputs(4, 8, "cuda")
        )


def test_synthetic_target_draw_reads_the_cutoff_and_preserves_its_law():
    rows, width, vocab = 20000, 5, 2053
    # Sparse support spans three tiles, including the final partial tile.
    probs = torch.zeros(rows, width, vocab, device="cuda")
    lengths = torch.arange(rows, device="cuda", dtype=torch.int32) % width + 1
    row = torch.arange(rows, device="cuda")
    probs[:, :, 3] = 1.0
    probs[row, lengths.long() - 1, 3] = 0.0
    support = torch.tensor([17, 1027, 2052], device="cuda")
    probs[row[:, None], (lengths.long() - 1)[:, None], support] = torch.tensor(
        [0.2, 0.3, 0.5], device="cuda"
    )
    slots = row.flip(0)
    seeds = torch.arange(rows, device="cuda", dtype=torch.int64) + (1 << 40)
    frontiers = torch.full((rows,), 200000, device="cuda", dtype=torch.int32)
    sampled = sample_synthetic_targets(probs, lengths, slots, seeds, frontiers)
    counts = torch.bincount(sampled, minlength=vocab).float() / rows
    assert torch.isin(sampled, support).all().item()
    torch.testing.assert_close(
        counts[support],
        torch.tensor([0.2, 0.3, 0.5], device="cuda"),
        atol=0.01,
        rtol=0,
    )


def test_synthetic_target_draw_replays_and_reuses_compilation():
    rows, vocab = 33, 2053
    probs = torch.rand(rows, 5, vocab, device="cuda")[:, :, ::2]
    lengths = torch.arange(rows, device="cuda", dtype=torch.int32) % 5 + 1
    slots = torch.arange(rows, device="cuda", dtype=torch.int64).flip(0)
    seeds = torch.arange(rows, device="cuda", dtype=torch.int64) + (1 << 45)
    frontiers = torch.arange(rows, device="cuda", dtype=torch.int32)
    expected = sample_synthetic_targets(probs, lengths, slots, seeds, frontiers)
    references = {}
    for width in (1, 3, 5):
        current_lengths = lengths.clamp(max=width)
        references[width] = torch.cat(
            [
                sample_synthetic_targets(
                    probs[i : i + 1, :width],
                    current_lengths[i : i + 1],
                    slots[i : i + 1],
                    seeds,
                    frontiers,
                )
                for i in range(rows)
            ]
        )
    with assert_no_triton_compile(_synthetic_target_partials, _synthetic_target_reduce):
        for batch in (1, 3, 16, rows):
            for width in (1, 3, 5):
                current_lengths = lengths[:batch].clamp(max=width)
                actual = sample_synthetic_targets(
                    probs[:batch, :width],
                    current_lengths,
                    slots[:batch],
                    seeds,
                    frontiers,
                )
                torch.testing.assert_close(
                    actual, references[width][:batch], rtol=0, atol=0
                )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = sample_synthetic_targets(probs, lengths, slots, seeds, frontiers)
    graph.replay()
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    frontiers.add_(100)
    changed = sample_synthetic_targets(probs, lengths, slots, seeds, frontiers)
    graph.replay()
    torch.testing.assert_close(output, changed, rtol=0, atol=0)
    assert not torch.equal(output, expected)


def test_synthetic_target_draw_uses_int64_vocab_offsets():
    # Only the far end is touched; preceding rows need no physical pages.
    stride = (1 << 31) + 1024
    probs = torch.empty(2 * stride, device="cuda").as_strided((2, 1, 7), (stride, 7, 1))
    probs.zero_()
    probs[:, 0, 6] = 1.0
    actual = sample_synthetic_targets(
        probs,
        torch.ones(2, device="cuda", dtype=torch.int32),
        torch.zeros(2, device="cuda", dtype=torch.int64),
        torch.ones(1, device="cuda", dtype=torch.int64),
        torch.zeros(1, device="cuda", dtype=torch.int32),
    )
    assert actual.tolist() == [6, 6]


def test_synthetic_target_draw_dense_contiguous_law_and_no_recompile():
    """Contiguous dense distributions match target probabilities without JIT."""
    rows, width, vocab = 16000, 3, 2053
    probs = torch.full((rows, width, vocab), 1e-6, device="cuda", dtype=torch.float32)
    lengths = torch.arange(rows, device="cuda", dtype=torch.int32) % width + 1
    row = torch.arange(rows, device="cuda")
    support = torch.tensor([5, 1029, 2051], device="cuda")
    target_w = torch.tensor([0.25, 0.35, 0.40], device="cuda")
    probs[row[:, None], (lengths.long() - 1)[:, None], support] = target_w
    probs = probs / probs.sum(dim=-1, keepdim=True)
    slots = row.clone()
    seeds = torch.arange(rows, device="cuda", dtype=torch.int64) + (1 << 41)
    frontiers = torch.full((rows,), 1000, device="cuda", dtype=torch.int32)

    sampled = sample_synthetic_targets(probs, lengths, slots, seeds, frontiers)
    counts = torch.bincount(sampled, minlength=vocab).float() / rows
    torch.testing.assert_close(counts[support], target_w, atol=0.015, rtol=0.0)

    with assert_no_triton_compile(_synthetic_target_partials, _synthetic_target_reduce):
        for batch in (1, 17, 168):
            out = sample_synthetic_targets(
                probs[:batch],
                lengths[:batch],
                slots[:batch],
                seeds,
                frontiers,
            )
            torch.testing.assert_close(out, sampled[:batch], rtol=0, atol=0)


def test_synthetic_target_draw_skips_zero_tiles_and_preserves_law():
    """All-zero tiles write -inf sentinels and never win reduction."""
    rows, width, vocab = 16000, 4, 3077
    probs = torch.zeros(rows, width, vocab, device="cuda", dtype=torch.float32)
    lengths = torch.arange(rows, device="cuda", dtype=torch.int32) % width + 1
    row = torch.arange(rows, device="cuda")
    # Support sits inside tile 0, leaving trailing tiles all zero.
    support = torch.tensor([17, 513, 1020], device="cuda")
    target_w = torch.tensor([0.2, 0.3, 0.5], device="cuda")
    probs[row[:, None], (lengths.long() - 1)[:, None], support] = target_w
    slots = row.flip(0)
    seeds = torch.arange(rows, device="cuda", dtype=torch.int64) + (1 << 42)
    frontiers = torch.full((rows,), 4096, device="cuda", dtype=torch.int32)

    sampled = sample_synthetic_targets(probs, lengths, slots, seeds, frontiers)
    assert torch.isin(sampled, support).all().item()
    counts = torch.bincount(sampled, minlength=vocab).float() / rows
    torch.testing.assert_close(counts[support], target_w, atol=0.015, rtol=0.0)


def test_synthetic_target_draw_deferred_matches_materialized_and_no_recompile():
    """Deferred synthetic target draw matches dense probs without recompile."""
    rows, width, vocab = 24, 5, 4103
    gen = torch.Generator(device="cuda").manual_seed(73)
    logits = torch.randn((rows * width, vocab), device="cuda", generator=gen).bfloat16()
    # Mask trailing half on uncut rows 4..7 to cover deferred zero-tile skips.
    logits[4 * width : 8 * width, vocab // 2 :] = float("-inf")
    # Uncut zero-temperature row with a masked -inf token on request 2.
    logits[2 * width : 3 * width, vocab - 1] = float("-inf")
    # All-NaN greedy sentinel on request 1.
    logits[width : 2 * width].fill_(float("nan"))

    top_k_off = 1 << 30
    top_ks_req = torch.tensor(
        [1, 1, top_k_off, top_k_off, top_k_off, 32] * 4,
        dtype=torch.int32,
        device="cuda",
    )
    top_ps_req = torch.tensor(
        [1.0, 1.0, 1.0, 1.0, 1.0, 0.9] * 4,
        dtype=torch.float32,
        device="cuda",
    )
    temps = torch.linspace(0.6, 1.4, rows * width, device="cuda", dtype=torch.float32)
    temps[2 * width : 3 * width] = 0.0
    top_ks = top_ks_req.repeat_interleave(width)
    top_ps = top_ps_req.repeat_interleave(width)

    poisoned = torch.full(
        (rows * width, vocab), float("nan"), dtype=torch.float32, device="cuda"
    )
    poisoned, deferred = triton_large_vocab_softmax_deferred(
        logits,
        poisoned,
        temp_arr=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        enable_pdl=False,
    )
    poisoned_3d = poisoned.view(rows, width, vocab)
    materialized = materialize_deferred_rows_torch(poisoned_3d, deferred)
    dense_ref = triton_large_vocab_softmax(
        logits,
        torch.empty_like(poisoned),
        temp_arr=temps,
        temp_val=0.0,
        skip_greedy_top_ks=None,
        verify_top_ks=top_ks,
        enable_pdl=False,
    ).view(rows, width, vocab)
    torch.testing.assert_close(
        materialized[2], dense_ref[2], rtol=1e-6, atol=1e-7, equal_nan=True
    )
    assert materialized[2, :, vocab - 1].eq(0.0).all()

    lengths = torch.arange(rows, device="cuda", dtype=torch.int32) % width + 1
    slots = torch.arange(rows, device="cuda", dtype=torch.int64).flip(0)
    seeds = torch.arange(rows, device="cuda", dtype=torch.int64) + (1 << 43)
    frontiers = torch.arange(rows, device="cuda", dtype=torch.int32) * 7

    got = sample_synthetic_targets(
        poisoned_3d,
        lengths,
        slots,
        seeds,
        frontiers,
        deferred_target=deferred,
    )
    ref = sample_synthetic_targets(
        materialized,
        lengths,
        slots,
        seeds,
        frontiers,
    )
    assert torch.equal(got, ref)
    assert int(got[1].item()) == 2147483647

    with assert_no_triton_compile(_synthetic_target_partials, _synthetic_target_reduce):
        for batch in (1, 5, 16, rows):
            for w in (1, 3, width):
                cur_len = lengths[:batch].clamp(max=w)
                cur_def = DeferredTargetProbs(
                    logits=logits.view(rows, width, vocab)[:batch, :w]
                    .contiguous()
                    .view(batch * w, vocab),
                    row_state=deferred.row_state.view(rows, width)[:batch, :w]
                    .contiguous()
                    .view(batch * w),
                    row_stats=deferred.row_stats.view(rows, width, 3)[:batch, :w]
                    .contiguous()
                    .view(batch * w, 3),
                )
                sub_got = sample_synthetic_targets(
                    poisoned_3d[:batch, :w],
                    cur_len,
                    slots[:batch],
                    seeds,
                    frontiers,
                    deferred_target=cur_def,
                )
                sub_ref = sample_synthetic_targets(
                    materialized[:batch, :w],
                    cur_len,
                    slots[:batch],
                    seeds,
                    frontiers,
                )
                assert torch.equal(sub_got, sub_ref)

    # CUDA graph replay switching row_state between deferred and materialized.
    g_state = deferred.row_state.clone()
    g_def = DeferredTargetProbs(
        logits=deferred.logits, row_state=g_state, row_stats=deferred.row_stats
    )
    g_probs = materialized.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out = sample_synthetic_targets(
            g_probs,
            lengths,
            slots,
            seeds,
            frontiers,
            deferred_target=g_def,
        )
    graph.replay()
    assert torch.equal(g_out, ref)
    g_state.fill_(DEFERRED_TARGET_MATERIALIZED)
    graph.replay()
    assert torch.equal(g_out, ref)
    g_state.fill_(DEFERRED_TARGET_UNCUT)
    g_probs.fill_(float("nan"))
    # Recompute stats for all rows so uncut mode is valid on every row.
    all_uncut_ks = torch.full_like(top_ks, top_k_off)
    all_uncut_ps = torch.ones_like(top_ps)
    _, uncut_def = triton_large_vocab_softmax_deferred(
        logits,
        torch.empty_like(poisoned),
        temp_arr=temps,
        top_ks=all_uncut_ks,
        top_ps=all_uncut_ps,
        enable_pdl=False,
    )
    g_def.row_stats.copy_(uncut_def.row_stats)
    graph.replay()
    uncut_ref = sample_synthetic_targets(
        materialize_deferred_rows_torch(g_probs, uncut_def),
        lengths,
        slots,
        seeds,
        frontiers,
    )
    assert torch.equal(g_out, uncut_ref)
    graph.reset()


def test_synthetic_target_draw_deferred_uses_int64_logit_offsets():
    """Deferred synthetic target draw addresses >2^31-element logit strides."""
    stride = (1 << 31) + 1024
    vocab = 7
    raw = torch.empty(stride + vocab, dtype=torch.bfloat16, device="cuda")
    logits = raw.as_strided((2, vocab), (stride, 1))
    logits.fill_(-20.0)
    logits[:, 5] = 10.0
    probs = torch.full((2, 1, vocab), float("nan"), dtype=torch.float32, device="cuda")
    row_state = torch.full(
        (2,), DEFERRED_TARGET_UNCUT, dtype=torch.int32, device="cuda"
    )
    row_stats = torch.tensor(
        [[10.0, 1.4426950408889634, 1.0], [10.0, 1.4426950408889634, 1.0]],
        dtype=torch.float32,
        device="cuda",
    )
    deferred = DeferredTargetProbs(
        logits=logits, row_state=row_state, row_stats=row_stats
    )
    actual = sample_synthetic_targets(
        probs,
        torch.ones(2, device="cuda", dtype=torch.int32),
        torch.zeros(2, device="cuda", dtype=torch.int64),
        torch.ones(1, device="cuda", dtype=torch.int64),
        torch.zeros(1, device="cuda", dtype=torch.int32),
        deferred_target=deferred,
    )
    assert actual.tolist() == [5, 5]
