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


"""Check the production distribution, including the CUDA graph replay boundary."""

import math
from test.truncated_reference import distribution, pack

import pytest
import torch
from tokenspeed_kernel.ops.sampling.full_vocab import (
    prepare_truncated_scores,
    truncated_scores,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


def _check_rows(scores, raw, limits, k):
    ids = scores.ids.cpu()
    logq = scores.logq.cpu()
    tokens = torch.where(scores.ids[:, -1] >= 0, scores.ids[:, -1], scores.ids[:, 0])
    wire, selected = scores.pack(tokens)
    assert wire.shape == (len(raw), 2 + 2 * k)
    assert wire.untyped_storage().data_ptr() == selected.untyped_storage().data_ptr()
    for i, (row, (top_k, p)) in enumerate(
        zip(raw.cpu().tolist(), limits.tolist(), strict=True)
    ):
        if top_k == 0:
            assert (ids[i] == -1).all() and logq[i].isneginf().all()
            continue
        expected, reference = distribution(row, int(top_k), p)
        m = len(expected)
        assert ids[i].tolist() == expected + [-1] * (k - m)
        actual = logq[i, :m]
        assert logq[i, m:].isneginf().all()
        assert actual.tolist() == pytest.approx(reference, abs=2e-5, rel=2e-6)
        assert abs(actual.double().exp().sum().item() - 1) < 1e-5
        token = int(tokens[i])
        assert (
            selected[i].view(torch.int32).item()
            == actual[expected.index(token)].view(torch.int32).item()
        )
        assert wire[i].cpu().numpy().tobytes() == pack(
            expected, actual.tolist(), token, k
        )
    for probabilities in (False, True):
        target = torch.full_like(raw, 42.0, dtype=torch.float32)
        scores.write_(target, probabilities=probabilities)
        for i, (top_k, _) in enumerate(limits.tolist()):
            if top_k == 0:
                assert (target[i] == 42).all()
                continue
            valid = ids[i] >= 0
            expected = torch.full_like(target[i].cpu(), -math.inf)
            expected[ids[i, valid].long()] = logq[i, valid]
            if probabilities:
                torch.testing.assert_close(
                    target[i].cpu(), expected.exp(), atol=1e-7, rtol=1e-6
                )
            else:
                assert torch.equal(
                    target[i].cpu().view(torch.int32), expected.view(torch.int32)
                )


@pytest.mark.parametrize("k", [1, 7, 127, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_truncated_scores_match_independent_reference(k, dtype):
    generator = torch.Generator().manual_seed(71)
    raw = torch.randn(7, 4096, generator=generator).to(device="cuda", dtype=dtype)
    raw[1].zero_()
    raw[1, ::2] = -0.0
    raw[2, 1030] = 1200.0
    raw[3] = raw[3].round()
    raw[4].fill_(1)
    raw[4, 3000:] = 4
    raw[6, 0] = 1200.0
    limits = torch.tensor(
        [[k, 0.97], [k, 0.97], [k, 0.97], [min(k, 25), 0.85], [k, 1], [0, 0], [k, 1]],
        dtype=torch.float32,
        device="cuda",
    )
    scores = truncated_scores(raw, limits, k=k)
    _check_rows(scores, raw, limits, k)


def test_exact_prefix_and_adjacent_fp32_thresholds():
    raw = torch.zeros((3, 4096), device="cuda")
    limits = torch.tensor(
        [[4, 0.5 - 2**-25], [4, 0.5], [4, 0.5 + 2**-24]], device="cuda"
    )
    scores = truncated_scores(raw, limits, k=128)
    assert (scores.ids >= 0).sum(1).tolist() == [2, 2, 3]
    _check_rows(scores, raw, limits, 128)


def test_graph_does_not_capture_masks_or_row_selection():
    x = torch.zeros((4, 131072), device="cuda")
    limits = x.new_zeros((4, 2))
    tokens = x.new_zeros(4, dtype=torch.int32)

    def run():
        result = truncated_scores(x, limits, k=128)
        target = torch.zeros_like(x)
        result.write_(target, probabilities=True)
        return (*result.pack(tokens), target)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            static = run()
        for row in (2, 0, 3, 1, 2):
            x.fill_(-4.0)
            x[row, 4000:4200] = 3
            limits.zero_()
            limits[row, 0] = 128 - row
            limits[row, 1] = 0.97 if row != 3 else 0.001
            tokens[row] = 4000
            graph.replay()
            eager = run()
            for replayed, fresh in zip(static, eager, strict=True):
                assert torch.equal(
                    replayed.contiguous().view(torch.int32),
                    fresh.contiguous().view(torch.int32),
                )
            assert static[0][row, 2].item() == 4000
            assert (static[2].sum(-1) > 0).nonzero().flatten().tolist() == [row]
            single = truncated_scores(x[row : row + 1], limits[row : row + 1], k=128)
            assert torch.equal(single.pack(tokens[row : row + 1])[0][0], static[0][row])
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_large_vocab_ties_cross_selection_tiles(dtype):
    from tokenspeed_kernel.ops.sampling.triton.truncated import triton_truncate

    raw = torch.randn(3, 163840, generator=torch.Generator().manual_seed(173)).to(
        device="cuda", dtype=dtype
    )
    raw[1, 19::107] = 8
    raw[2].zero_()
    raw[2, ::3] = -0.0
    limits = raw.new_tensor([[128, 0.97], [127, 1], [128, 0.5]], dtype=torch.float32)
    scores = truncated_scores(raw, limits, k=128)
    _check_rows(scores, raw, limits, 128)
    # Exercise the portable selector even on machines with the CUDA radix path.
    ids, logq = triton_truncate(raw.float(), None, limits, k=128)
    assert torch.equal(ids, scores.ids)
    assert torch.equal(logq.view(torch.int32), scores.logq.view(torch.int32))


def test_draw_uses_the_renormalized_mass():
    # Top-3 drops 1, then p=.75 keeps 4 and 3, including the crossing token.
    rows = 16384
    raw = torch.tensor([4, 3, 2, 1], dtype=torch.float32, device="cuda").log()
    limits = raw.new_tensor([3, 0.75]).repeat(rows, 1)
    scores = truncated_scores(raw.repeat(rows, 1), limits, k=4)
    slots = torch.arange(rows, device="cuda")
    seeds = torch.full_like(slots, 42)
    draws = torch.empty_like(slots, dtype=torch.int32)
    scores.draw(slots, seeds, slots, draws)
    counts = torch.bincount(draws.long(), minlength=4).tolist()
    assert counts[2:] == [0, 0]
    assert counts[0] / rows == pytest.approx(4 / 7, abs=0.02)


def test_serving_shapes_do_not_recompile():
    from test.utils import assert_no_triton_compile

    from tokenspeed_kernel.ops.sampling.triton import truncated

    def run(rows, k, p):
        x = torch.zeros((rows, 32768), device="cuda")
        limits = x.new_tensor([k, p]).repeat(rows, 1)
        scores = truncated_scores(x, limits, k=117)
        slots = torch.arange(rows, device="cuda")
        draws = torch.empty_like(slots, dtype=torch.int32)
        scores.draw(slots, slots, slots, draws)
        scores.write_(x, probabilities=False)
        scores.write_(x, probabilities=True)
        scores.probabilities()
        scores.pack(draws)
        if rows > 1:
            # Decode follows one prefill row. Odd K also offsets ids and logq.
            decode = scores.rows(slice(1, None))
            decode.draw(slots[1:], slots, slots, draws[1:])
            decode.write_(x[1:], probabilities=True)
            decode.probabilities()
            decode.pack(draws[1:])

    prepare_truncated_scores(torch.empty((1, 32768), device="cuda"), k=117)
    with assert_no_triton_compile(
        truncated._truncated_select_keys,
        truncated._truncated_normalize_prefix,
        truncated._truncated_draw,
        truncated._truncated_clear_support,
        truncated._truncated_scatter_support,
        truncated._truncated_pack,
    ):
        # Exercise the large-batch fallback independently of CUDA eligibility.
        x = torch.zeros((3, 32768), device="cuda")
        limits = x.new_tensor([117, 1]).repeat(3, 1)
        truncated.triton_truncate(x, None, limits, k=117)
        run(1, 1, 0.01)
        run(3, 116, 0.97)
        run(16, 4, 0.5)
