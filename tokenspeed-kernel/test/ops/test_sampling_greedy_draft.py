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

"""The one-launch greedy draft step, and its shard keys and pick, draw the tiled sampler's greedy tokens."""

import pytest
import torch
from tokenspeed_kernel.ops.sampling.draft import (
    draft_greedy_pick,
    draft_greedy_shard_keys,
    draft_greedy_step,
    draft_greedy_workspace,
    draft_sample_and_record,
    draft_sample_workspace,
)
from utils import assert_no_triton_compile


def _rows(rows, vocab, dtype, device, seed):
    """Random rows plus the edge cases of the greedy rule, one per row."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    logits = torch.randn(rows, vocab, generator=generator).to(device, dtype)
    bias = (torch.randn(rows, vocab, generator=generator) * 0.1).to(device, dtype)
    cases = [
        # A tie across two tiles: the lower column wins.
        lambda r: (logits[r].__setitem__(5, 40), logits[r].__setitem__(vocab - 3, 40)),
        # Signed zeros at the maximum in different tiles.
        lambda r: (
            logits[r].fill_(-1),
            logits[r].__setitem__(vocab - 2, 0.0),
            logits[r].__setitem__(1, -0.0),
        ),
        lambda r: logits[r].fill_(torch.nan),
        lambda r: logits[r].fill_(-torch.inf),
        lambda r: (
            logits[r].fill_(torch.nan),
            logits[r].__setitem__(vocab - 1, -torch.inf),
        ),
        lambda r: logits[r].__setitem__(vocab // 2, torch.inf),
    ]
    for r, case in zip(range(1, rows), cases):
        case(r)
        bias[r].zero_()
    return logits, bias


def _sampled(logits, bias, table, latent):
    """The tiled sampler's tokens and next embeddings under greedy pools."""
    rows, vocab = logits.shape
    device = logits.device
    pool = rows + 1
    out = torch.full((rows,), -1, dtype=torch.int32, device=device)
    draft_sample_and_record(
        logits,
        torch.arange(rows, device=device),
        torch.arange(rows, device=device),
        torch.ones(pool, device=device),
        torch.ones(pool, dtype=torch.int32, device=device),
        torch.zeros(pool, dtype=torch.int64, device=device),
        torch.zeros(pool, dtype=torch.int32, device=device),
        None,
        torch.zeros((pool, 2, vocab), device=device),
        draft_sample_workspace(
            rows, vocab, device, probability_order="tiled", pool_rows=pool
        ),
        step=0,
        offset_scale=2,
        sentinel=3.0,
        inverse_vocab_map=None,
        bias=bias,
        out=out,
        next_embedding=None if table is None else (table, latent),
    )
    return out


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize(
    "rows,vocab", [(1, 163840), (8, 163840), (64, 2051), (129, 4096), (7, 1025)]
)
def test_greedy_step_matches_the_tiled_sampler(device, rows, vocab, dtype, with_bias):
    logits, bias = _rows(rows, vocab, dtype, device, seed=rows * 31 + vocab)
    bias = bias if with_bias else None
    table = torch.randn(vocab + 9, 24, device=device, dtype=torch.bfloat16)
    expected_latent = torch.zeros(rows, 24, device=device, dtype=torch.bfloat16)
    expected = _sampled(logits, bias, table, expected_latent)
    workspace = draft_greedy_workspace(rows, device)
    latent = torch.full_like(expected_latent, 7)
    out = torch.full((rows,), -1, dtype=torch.int32, device=device)
    draft_greedy_step(
        logits, workspace, bias=bias, out=out, next_embedding=(table, latent)
    )
    assert torch.equal(out, expected)
    assert torch.equal(latent.view(torch.int16), expected_latent.view(torch.int16))
    assert not workspace.keys.view(torch.int64).any() and not workspace.arrivals.any()


def test_greedy_steps_rearm_across_row_counts_and_graph_replays(device):
    """Each step leaves its rows armed, so later steps of any width reuse them."""
    vocab, capacity = 163840, 64
    logits, bias = _rows(capacity, vocab, torch.bfloat16, device, seed=5)
    expected = _sampled(logits, bias, None, None)
    workspace = draft_greedy_workspace(capacity, device)
    out = torch.full((capacity, 2), -1, dtype=torch.int64, device=device)

    def step(count, column):
        draft_greedy_step(
            logits[:count], workspace, bias=bias[:count], out=out[:count, column]
        )

    from tokenspeed_kernel.ops.sampling.triton.draft import _draft_greedy_step

    # Both output columns, as each Markov step's column has its own alignment.
    step(capacity, 0)
    step(capacity, 1)
    with assert_no_triton_compile(_draft_greedy_step):
        for count in (1, 8, 3, capacity, 2, capacity):
            out.fill_(-1)
            step(count, 1)
            assert torch.equal(out[:count, 1], expected[:count].long())
            assert (out[count:, 1] == -1).all()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step(8, 0)
        step(capacity, 1)
    for _ in range(3):
        out.fill_(-1)
        graph.replay()
        assert torch.equal(out[:8, 0], expected[:8].long())
        assert torch.equal(out[:, 1], expected.long())
    assert not workspace.keys.view(torch.int64).any() and not workspace.arrivals.any()


def test_greedy_step_rejects_mismatched_shapes(device):
    workspace = draft_greedy_workspace(2, device)
    logits = torch.zeros(3, 8, device=device)
    with pytest.raises(ValueError, match="workspace rows"):
        draft_greedy_step(
            logits, workspace, bias=None, out=torch.zeros(3, dtype=torch.int32)
        )
    with pytest.raises(ValueError, match="same shape"):
        draft_greedy_step(
            logits[:2],
            workspace,
            bias=torch.zeros(2, 9, device=device),
            out=torch.zeros(2, dtype=torch.int32, device=device),
        )


def _shard_draw(logits, bias, bounds, workspace, keys, out, next_embedding):
    """The pick over each ``[start, end)`` column shard's keys, as ranks would exchange them."""
    keys = keys[:, : logits.shape[0]]
    keys.fill_(-1)
    for shard, (start, end) in enumerate(zip(bounds, bounds[1:])):
        draft_greedy_shard_keys(
            logits[:, start:end],
            workspace,
            bias=None if bias is None else bias[:, start:end],
            vocab_start=start,
            out=keys[shard],
        )
    return draft_greedy_pick(keys, out=out, next_embedding=next_embedding)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize(
    "rows,bounds",
    [
        (1, [20480 * shard for shard in range(9)]),
        (8, [20480 * shard for shard in range(9)]),
        (129, [0, 2048, 4096]),
        (64, [0, 700, 1500, 2051]),
        # One-column shards hold the first and the last column.
        (7, [0, 1, 1024, 1025]),
    ],
)
def test_shard_keys_pick_the_tiled_samplers_draw(
    device, rows, bounds, dtype, with_bias
):
    """Ties, signed zeros and rows without a finite logit span shards as they span tiles."""
    vocab = bounds[-1]
    logits, bias = _rows(rows, vocab, dtype, device, seed=rows * 17 + len(bounds))
    bias = bias if with_bias else None
    table = torch.randn(vocab + 9, 24, device=device, dtype=torch.bfloat16)
    expected_latent = torch.zeros(rows, 24, device=device, dtype=torch.bfloat16)
    expected = _sampled(logits, bias, table, expected_latent)
    workspace = draft_greedy_workspace(rows, device)
    latent = torch.full_like(expected_latent, 7)
    out = torch.full((rows,), -1, dtype=torch.int32, device=device)
    keys = torch.empty((len(bounds) - 1, rows), dtype=torch.int64, device=device)
    _shard_draw(logits, bias, bounds, workspace, keys, out, (table, latent))
    assert torch.equal(out, expected)
    assert torch.equal(latent.view(torch.int16), expected_latent.view(torch.int16))
    assert not workspace.keys.view(torch.int64).any() and not workspace.arrivals.any()


def test_shard_keys_and_pick_rearm_across_row_counts_and_graph_replays(device):
    """Shard starts and row counts stay runtime values, and every launch re-arms its rows."""
    bounds, capacity = [0, 20480, 40960], 64
    logits, bias = _rows(capacity, bounds[-1], torch.bfloat16, device, seed=9)
    expected = _sampled(logits, bias, None, None)
    workspace = draft_greedy_workspace(capacity, device)
    keys = torch.empty((len(bounds) - 1, capacity), dtype=torch.int64, device=device)
    out = torch.full((capacity, 2), -1, dtype=torch.int64, device=device)

    def draw(count, column):
        _shard_draw(
            logits[:count],
            bias[:count],
            bounds,
            workspace,
            keys,
            out[:count, column],
            None,
        )

    from tokenspeed_kernel.ops.sampling.triton.draft import (
        _draft_greedy_pick,
        _draft_greedy_step,
    )

    draw(capacity, 0)
    draw(capacity, 1)
    with assert_no_triton_compile(_draft_greedy_step, _draft_greedy_pick):
        for count in (1, 8, 3, capacity, 2, capacity):
            out.fill_(-1)
            draw(count, 1)
            assert torch.equal(out[:count, 1], expected[:count].long())
            assert (out[count:, 1] == -1).all()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        draw(8, 0)
        draw(capacity, 1)
    for _ in range(3):
        out.fill_(-1)
        graph.replay()
        assert torch.equal(out[:8, 0], expected[:8].long())
        assert torch.equal(out[:, 1], expected.long())
    assert not workspace.keys.view(torch.int64).any() and not workspace.arrivals.any()


def test_shard_keys_and_pick_reject_mismatched_buffers(device):
    workspace = draft_greedy_workspace(2, device)
    logits = torch.zeros(2, 8, device=device)
    keys = torch.zeros(2, dtype=torch.int64, device=device)
    with pytest.raises(ValueError, match="contiguous int64"):
        draft_greedy_shard_keys(
            logits, workspace, bias=None, vocab_start=0, out=keys.int()
        )
    with pytest.raises(ValueError, match="int32"):
        draft_greedy_shard_keys(
            logits, workspace, bias=None, vocab_start=2**31 - 4, out=keys
        )
    with pytest.raises(ValueError, match=r"int64 \[R, B\]"):
        draft_greedy_pick(keys, out=torch.zeros(2, dtype=torch.int32, device=device))
    with pytest.raises(ValueError, match=r"output must be \[B\]"):
        draft_greedy_pick(
            keys.view(1, 2), out=torch.zeros(3, dtype=torch.int32, device=device)
        )
