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
    sample_synthetic_targets,
    write_synthetic_verify_outputs,
)
from tokenspeed_kernel.ops.sampling.torch import torch_synthetic_targets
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


def test_synthetic_target_draw_matches_torch_leaf():
    """Triton and Torch synthetic_targets leaves draw the same tokens."""
    rows, width, vocab = 64, 4, 5003
    probs = torch.zeros(rows, width, vocab, device="cuda")
    support = torch.tensor([11, 2047, 2048, 4099, 5002], device="cuda")
    probs[:, :, support] = torch.tensor([0.1, 0.2, 0.3, 0.25, 0.15], device="cuda")
    lengths = torch.arange(rows, device="cuda", dtype=torch.int32) % width + 1
    slots = torch.arange(rows, device="cuda", dtype=torch.int64).flip(0)
    seeds = torch.arange(rows, device="cuda", dtype=torch.int64) + (1 << 42)
    frontiers = torch.arange(rows, device="cuda", dtype=torch.int32) * 7
    actual = sample_synthetic_targets(probs, lengths, slots, seeds, frontiers)
    expected = torch_synthetic_targets(probs, lengths, slots, seeds, frontiers)
    assert torch.equal(actual, expected)

    # Boundary case where flat vs tiled FP32 prefix reconstruction diverges.
    boundary = torch.zeros(1, 1, 2050, device="cuda")
    boundary[0, 0, [0, 2048, 2049]] = torch.tensor(
        [4194307, 11249847, 18110278], device="cuda", dtype=torch.float32
    ) / (1 << 25)
    b_args = (
        boundary,
        torch.ones(1, device="cuda", dtype=torch.int32),
        torch.zeros(1, device="cuda", dtype=torch.int64),
        torch.tensor([16], device="cuda", dtype=torch.int64),
        torch.zeros(1, device="cuda", dtype=torch.int32),
    )
    assert torch.equal(
        sample_synthetic_targets(*b_args), torch_synthetic_targets(*b_args)
    )


def test_synthetic_target_draw_reaches_sub_fp32_ulp_tokens():
    """FP64 uniform and CDF math reach tokens inside a skipped FP32 ULP."""
    # With seed=14 and length=1, these frontiers map to exact FP64 draws at
    # 0.75 + (j + 0.5078) * 2^-26 for j in 0..3. Rounding to FP32 collapses
    # j=0,1 to 0.75 and j=2,3 to 0.75 + 2^-24, skipping all four 2^-26 bins.
    rows = 4
    lengths = torch.ones(rows, device="cuda", dtype=torch.int32)
    slots = torch.arange(rows, device="cuda", dtype=torch.int64)
    seeds = torch.full((rows,), 14, device="cuda", dtype=torch.int64)
    frontiers = torch.tensor(
        [1967258761, 280828413, 1401158532, 1336768649],
        device="cuda",
        dtype=torch.int32,
    )

    # Cross-tile: 0.75 in tile 0, 2^-26 per token in tile 1, rest in tile 2.
    tiny = 2.0**-26
    cross_tile = torch.zeros(rows, 1, 6144, device="cuda", dtype=torch.float32)
    cross_tile[:, 0, 0] = 0.75
    cross_tile[:, 0, 2048:4096] = tiny
    cross_tile[:, 0, 4096] = 0.25 - 2048 * tiny
    expected_cross = torch.tensor(
        [2048, 2049, 2050, 2051], device="cuda", dtype=torch.int64
    )
    actual_cross = sample_synthetic_targets(
        cross_tile, lengths, slots, seeds, frontiers
    )
    ref_cross = torch_synthetic_targets(cross_tile, lengths, slots, seeds, frontiers)
    assert torch.equal(actual_cross, expected_cross)
    assert torch.equal(ref_cross, expected_cross)

    # Same-tile case: 0.75 followed by four 2^-26 tokens inside tile 0.
    same_tile = torch.zeros(rows, 1, 4096, device="cuda", dtype=torch.float32)
    same_tile[:, 0, 0] = 0.75
    same_tile[:, 0, 1:5] = tiny
    same_tile[:, 0, 2048] = 0.25 - 4 * tiny
    expected_same = torch.tensor([1, 2, 3, 4], device="cuda", dtype=torch.int64)
    actual_same = sample_synthetic_targets(same_tile, lengths, slots, seeds, frontiers)
    ref_same = torch_synthetic_targets(same_tile, lengths, slots, seeds, frontiers)
    assert torch.equal(actual_same, expected_same)
    assert torch.equal(ref_same, expected_same)
