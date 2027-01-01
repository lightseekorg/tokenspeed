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

import contextlib

import pytest
import torch
from tokenspeed_kernel.ops.sampling.draft import (
    draft_greedy_pick,
    draft_greedy_shard_keys,
    draft_greedy_step,
    draft_greedy_workspace,
    draft_markov_pick,
    draft_markov_shard_keys,
    draft_sample_and_record,
    draft_sample_workspace,
)
from tokenspeed_kernel.selection import kernel_override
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


def _exact_table(rows, rank, scale, device, generator):
    """BF16 multiples of ``scale``: FP32 sums of their products are exact in
    any order, so every bias GEMM rounds alike."""
    values = torch.randint(-8, 9, (rows, rank), generator=generator) * scale
    return values.to(device, torch.bfloat16)


def _greedy_tokens(logits, bias):
    """The greedy draw of ``round(logits + round(bias))``: the lowest column of
    the largest non-NaN value (signed zeros tie), 0 for a row without one."""
    values = (logits.float() + bias.to(logits.dtype).float()).to(logits.dtype).float()
    finite = ~values.isnan()
    masked = torch.where(finite, values, -torch.inf)
    best = masked.amax(dim=1, keepdim=True)
    hits = finite & (masked == best)
    columns = torch.arange(values.shape[1], device=values.device).expand_as(values)
    token = torch.where(hits, columns, values.shape[1]).amin(dim=1)
    return torch.where(hits.any(dim=1), token, 0)


def _markov_walk(logits, anchors, table, projection, bounds, workspace, reduce, tokens):
    """Run the walk of ``draft_markov_shard_keys`` with every ``[start, end)``
    shard as a rank would, exchanging keys by MAX (``reduce``) or gather."""
    steps, rows, _ = logits.shape
    previous = anchors
    for step in range(steps):
        keys = torch.empty(
            (len(bounds) - 1, rows), dtype=torch.int64, device=logits.device
        )
        for shard, (start, end) in enumerate(zip(bounds, bounds[1:])):
            draft_markov_shard_keys(
                logits[step, :, start:end],
                previous,
                table,
                projection[start : min(end, projection.shape[0])],
                workspace,
                vocab_start=start,
                tokens_out=tokens[:, step],
                out=keys[shard],
            )
        previous = keys.amax(dim=0, keepdim=True) if reduce else keys
    draft_markov_pick(previous, out=tokens[:, steps])
    return tokens


# The portable composite, besides whatever the platform selects.
_MARKOV_SOLUTIONS = [None, "triton_draft_markov_shard_keys"]


@pytest.mark.parametrize("solution", _MARKOV_SOLUTIONS)
@pytest.mark.parametrize("reduce", [False, True])
@pytest.mark.parametrize(
    "rows,rank,bounds",
    [
        (1, 512, [20480 * shard for shard in range(9)]),
        (8, 512, [20480 * shard for shard in range(9)]),
        (48, 512, [0, 20480, 40960]),
        (129, 64, [0, 2048, 4096]),
        # A rank of 32 times an odd number: one wave, tiles of 32.
        (8, 96, [0, 2048, 4096]),
        # A one-column shard, and a last shard of three columns, two biased.
        (7, 64, [0, 1, 1024, 1027]),
    ],
)
def test_markov_walk_matches_the_greedy_draw(
    device, rows, rank, bounds, reduce, solution
):
    """Each step draws the greedy token of its logits plus the previous token's
    Markov bias, over shards exchanged by MAX or by gather."""
    vocab, steps = bounds[-1], 3
    generator = torch.Generator(device="cpu").manual_seed(rows * 31 + rank)
    logits = torch.randn(steps, rows, vocab, generator=generator).to(
        device, torch.bfloat16
    )
    table = _exact_table(vocab + 9, rank, 1 / 8, device, generator)
    # The last shard's columns past the Markov head take no bias.
    projection = _exact_table(vocab - 1, rank, 1 / 64, device, generator)
    anchors = torch.randint(-1, vocab + 9, (rows,), generator=generator).to(device)
    workspace = draft_greedy_workspace(rows, device)
    tokens = torch.full((rows, steps + 1), -1, dtype=torch.int32, device=device)
    with (
        contextlib.nullcontext()
        if solution is None
        else kernel_override("sampling", "draft_markov_shard_keys", solution)
    ):
        _markov_walk(
            logits, anchors, table, projection, bounds, workspace, reduce, tokens
        )

    expected = anchors.clamp(min=0)
    assert torch.equal(tokens[:, 0], expected.int())
    padded = torch.cat([projection.float(), projection.new_zeros(1, rank).float()])
    for step in range(steps):
        latent = table[expected.clamp(max=table.shape[0] - 1)].float()
        expected = _greedy_tokens(logits[step], latent @ padded.T)
        assert torch.equal(tokens[:, step + 1], expected.int()), step
    assert not workspace.keys.view(torch.int64).any() and not workspace.arrivals.any()


def test_markov_keys_keep_the_greedy_rules(device):
    """Ties across shards, signed zeros and rows without a non-NaN logit draw as
    the shard keys do, with the bias of a zero table."""
    rows, bounds = 7, [0, 1000, 2051]
    logits, _ = _rows(rows, bounds[-1], torch.bfloat16, device, seed=5)
    table = torch.zeros(16, 64, dtype=torch.bfloat16, device=device)
    projection = torch.ones(bounds[-1], 64, dtype=torch.bfloat16, device=device)
    workspace = draft_greedy_workspace(rows, device)
    for reduce in (False, True):
        tokens = torch.full((rows, 2), -1, dtype=torch.int64, device=device)
        _markov_walk(
            logits[None],
            torch.zeros(rows, dtype=torch.int32, device=device),
            table,
            projection,
            bounds,
            workspace,
            reduce,
            tokens,
        )
        assert torch.equal(
            tokens[:, 1], _greedy_tokens(logits, torch.zeros_like(logits))
        )


def test_markov_step_keys_may_overwrite_the_previous_keys(device):
    """A walk keeps one key buffer: each step reads the reduced keys it then
    overwrites, across row counts and graph replays without recompiling."""
    rows, rank, vocab, steps = 64, 512, 20480, 4
    generator = torch.Generator(device="cpu").manual_seed(3)
    logits = torch.randn(steps, rows, vocab, generator=generator).to(
        device, torch.bfloat16
    )
    table = _exact_table(vocab, rank, 1 / 8, device, generator)
    projection = _exact_table(vocab, rank, 1 / 64, device, generator)
    anchors = torch.randint(0, vocab, (rows,), generator=generator).to(device)
    workspace = draft_greedy_workspace(rows, device)
    keys = torch.empty(rows, dtype=torch.int64, device=device)
    tokens = torch.full((rows, steps + 1), -1, dtype=torch.int64, device=device)

    def walk(count):
        previous = anchors[:count]
        for step in range(steps):
            draft_markov_shard_keys(
                logits[step, :count],
                previous,
                table,
                projection,
                workspace,
                vocab_start=0,
                tokens_out=tokens[:count, step],
                out=keys[:count],
            )
            previous = keys[:count].view(1, count)
        draft_markov_pick(previous, out=tokens[:count, steps])

    reference = torch.full_like(tokens, -1)
    _markov_walk(
        logits, anchors, table, projection, [0, vocab], workspace, False, reference
    )
    walk(rows)
    walk(1)
    walk(17)
    for count in (1, 8, 3, rows, 2, 17):
        tokens.fill_(-1)
        walk(count)
        assert torch.equal(tokens[:count], reference[:count])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        walk(8)
    for _ in range(3):
        tokens.fill_(-1)
        graph.replay()
        assert torch.equal(tokens[:8], reference[:8])
    assert not workspace.keys.view(torch.int64).any() and not workspace.arrivals.any()


def test_markov_step_rejects_mismatched_buffers(device):
    workspace = draft_greedy_workspace(2, device)
    logits = torch.zeros(2, 64, dtype=torch.bfloat16, device=device)
    table = torch.zeros(8, 32, dtype=torch.bfloat16, device=device)
    keys = torch.zeros(2, dtype=torch.int64, device=device)
    tokens = torch.zeros(2, dtype=torch.int32, device=device)

    def step(projection=table, previous=tokens, out=keys):
        draft_markov_shard_keys(
            logits,
            previous,
            table,
            projection,
            workspace,
            vocab_start=0,
            tokens_out=tokens,
            out=out,
        )

    with pytest.raises(ValueError, match="P <= 64"):
        step(projection=torch.zeros(65, 32, dtype=torch.bfloat16, device=device))
    with pytest.raises(ValueError, match=r"int64 \[R, B\]"):
        step(previous=keys.int().view(1, 2))
    with pytest.raises(ValueError, match="within the workspace rows"):
        draft_markov_shard_keys(
            torch.zeros(3, 64, dtype=torch.bfloat16, device=device),
            torch.zeros(3, dtype=torch.int32, device=device),
            table,
            table,
            workspace,
            vocab_start=0,
            tokens_out=torch.zeros(3, dtype=torch.int32, device=device),
            out=torch.zeros(3, dtype=torch.int64, device=device),
        )
    with pytest.raises(ValueError, match=r"int64 \[R, B\]"):
        draft_markov_pick(keys.int().view(1, 2), out=tokens)
