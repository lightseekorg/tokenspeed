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

"""Exact top-p nucleus thresholds against a sort-based reference, and the
Gumbel-Max over the nucleus they define."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling.triton import (
    gumbel_sample_from_pools_in_nucleus,
    gumbel_scratch_shape,
    top_p_threshold_scratch_shapes,
    top_p_thresholds_from_pools,
    topp_threshold,
)
from tokenspeed_kernel.ops.sampling.triton.topp_threshold import _fixed_mass

VOCAB = 151936


def _reference_kept(logits: torch.Tensor, temperature: float, top_p: float):
    """Rank by scaled logit, ties by lower id; keep while the mass before a
    token is below top_p of the total (fp64)."""
    s = logits.float() / temperature
    if top_p >= 1.0:
        return torch.ones_like(s, dtype=torch.bool)
    order = torch.sort(-s, dim=-1, stable=True).indices
    ranked = torch.gather(s, 1, order)
    w = torch.exp(ranked - ranked[:, :1]).double()
    before = torch.cumsum(w, -1) - w
    kept_ranked = before < top_p * w.sum(-1, keepdim=True)
    kept = torch.zeros_like(kept_ranked)
    kept.scatter_(1, order, kept_ranked)
    return kept


class _Thresholds:
    """Pools and scratch for a batch of rows, one request per row."""

    def __init__(self, rows: int, vocab: int, device: str):
        self.pool = torch.arange(rows, dtype=torch.int32, device=device)
        self.scratch = {
            name: torch.empty(shape, dtype=dtype, device=device)
            for name, (shape, dtype) in top_p_threshold_scratch_shapes(
                rows, vocab
            ).items()
        }
        self.threshold = torch.empty(rows, dtype=torch.float32, device=device)
        self.limit = torch.empty(rows, dtype=torch.int32, device=device)
        self.rare = torch.empty(rows, dtype=torch.int32, device=device)

    def kept(self, logits, temperature: torch.Tensor, top_p: torch.Tensor):
        rows, vocab = logits.shape
        threshold, limit = top_p_thresholds_from_pools(
            logits,
            self.pool[:rows],
            temperature,
            top_p,
            self.scratch,
            self.threshold[:rows],
            self.limit[:rows],
            self.rare[:rows],
            num_tokens_per_req=1,
        )
        s = logits.float() / temperature[:, None]
        ids = torch.arange(vocab, device=logits.device)
        return (s > threshold[:, None]) | (
            (s == threshold[:, None]) & (ids[None, :] <= limit[:, None])
        )


def _rows(kind: str, rows: int, device: str) -> torch.Tensor:
    generator = torch.Generator().manual_seed(17)
    if kind == "peaked":
        return (torch.randn(rows, VOCAB, generator=generator) * 4).to(device)
    if kind == "flat":
        # Nuclei of tens of thousands of tokens: past each block's candidates.
        return (torch.randn(rows, VOCAB, generator=generator) * 0.5).to(device)
    if kind == "bf16_ties":
        logits = torch.randn(rows, VOCAB, generator=generator) * 2
        return logits.bfloat16().float().to(device)
    if kind == "tied_tail":
        # A few high tokens, then every other token at one value: the rare
        # path's single-value bracket, resolved by token id.
        logits = torch.zeros(rows, VOCAB)
        logits[:, :5] = 3.0
        return logits.to(device)
    raise ValueError(kind)


@pytest.mark.parametrize("kind", ["peaked", "flat", "bf16_ties", "tied_tail"])
# The mask below divides in torch and compares with the kernel's threshold:
# a power-of-two temperature divides exactly on both sides on every device.
@pytest.mark.parametrize("temperature", [1.0, 0.5])
def test_thresholds_keep_the_reference_nucleus(kind, temperature, device) -> None:
    rows = 8
    logits = _rows(kind, rows, device)
    thresholds = _Thresholds(rows, VOCAB, device)
    for top_p in (0.05, 0.3, 0.9, 0.99):
        temp = torch.full((rows,), temperature, device=device)
        got = thresholds.kept(logits, temp, torch.full((rows,), top_p, device=device))
        want = _reference_kept(logits, temperature, top_p)
        # fp32 sums in the kernel against fp64 in the reference: only tokens
        # whose mass before them is within rounding of the target may differ.
        assert int((got != want).sum(-1).max()) <= 2, f"top_p {top_p}"
        assert bool(got.any(-1).all())


def test_rows_at_top_p_one_keep_every_token(device) -> None:
    rows = 4
    logits = _rows("peaked", rows, device)
    thresholds = _Thresholds(rows, VOCAB, device)
    top_p = torch.tensor([1.0, 0.5, 1.0, 0.9], device=device)
    got = thresholds.kept(logits, torch.ones(rows, device=device), top_p)
    assert bool(got[0].all()) and bool(got[2].all())
    assert not bool(got[1].all()) and not bool(got[3].all())
    assert thresholds.threshold[[0, 2]].isneginf().all()


def test_top_p_underflow_keeps_only_the_first_ranked_token(device) -> None:
    logits = torch.zeros((1, 8192), device=device)
    logits[0, 5:7] = 1.0
    top_p = torch.tensor([1.0e-50], device=device, dtype=torch.float32)
    thresholds = _Thresholds(1, logits.shape[1], device)
    kept = thresholds.kept(logits, torch.ones(1, device=device), top_p)
    assert kept[0].nonzero().flatten().tolist() == [5]


@pytest.mark.parametrize("best", [1.0, 2.0**23])
def test_top_p_underflow_beside_a_nan_keeps_the_first_ranked_token(
    best, device
) -> None:
    """The NaN sends every row to a rare path, where a target of zero would be
    reached before any token."""
    rows = topp_threshold._MAX_RARE_ROWS + 1
    logits = torch.zeros((rows, 8192), device=device)
    logits[:, 5:7] = best
    logits[:, 4000] = float("nan")
    top_p = torch.full((rows,), 1.0e-50, device=device, dtype=torch.float32)
    thresholds = _Thresholds(rows, logits.shape[1], device)
    kept = thresholds.kept(logits, torch.ones(rows, device=device), top_p)
    assert set(thresholds.rare.tolist()) == {
        topp_threshold._RARE_HISTOGRAM,
        topp_threshold._RARE_SEARCH,
    }
    assert kept.nonzero()[:, 1].tolist() == [5] * rows


def test_only_rows_past_the_candidates_take_the_rare_path(device) -> None:
    rows = 4
    logits = torch.cat([_rows("peaked", 2, device), _rows("flat", 2, device)])
    thresholds = _Thresholds(rows, VOCAB, device)
    top_p = torch.full((rows,), 0.95, device=device)
    got = thresholds.kept(logits, torch.ones(rows, device=device), top_p)
    assert thresholds.rare.tolist() == [0, 0, 1, 1]
    want = _reference_kept(logits, 1.0, 0.95)
    assert int((got != want).sum(-1).max()) <= 2


def test_signed_zeros_tie_by_token_id_on_all_three_paths(device) -> None:
    rows, vocab = topp_threshold._MAX_RARE_ROWS + 2, 8192
    logits = torch.full((rows, vocab), -64.0, device=device)
    logits[:, :128] = 0.0
    logits[:, :128:2] = -0.0
    # The first row needs just one candidate. All others need 64 tied
    # tokens from one block, one more row than fits in the histogram slots.
    top_p = torch.full((rows,), 0.5, device=device)
    top_p[0] = 1 / 128
    thresholds = _Thresholds(rows, vocab, device)
    kept = thresholds.kept(logits, torch.ones(rows, device=device), top_p)
    rare = thresholds.rare.tolist()
    assert rare[0] == 0
    assert rare.count(topp_threshold._RARE_HISTOGRAM) == topp_threshold._MAX_RARE_ROWS
    assert rare.count(topp_threshold._RARE_SEARCH) == 1
    ids = torch.arange(vocab, device=device)
    assert torch.equal(kept[0], ids < 1)
    assert torch.equal(kept[1:], (ids < 64).expand(rows - 1, -1))


def test_rare_rows_past_the_histogram_slots_take_the_per_row_search(device) -> None:
    rows = topp_threshold._MAX_RARE_ROWS + 3
    vocab = 8192
    generator = torch.Generator().manual_seed(5)
    logits = (torch.randn(rows, vocab, generator=generator) * 0.3).to(device)
    thresholds = _Thresholds(rows, vocab, device)
    top_p = torch.full((rows,), 0.9, device=device)
    got = thresholds.kept(logits, torch.ones(rows, device=device), top_p)
    rare = thresholds.rare.tolist()
    assert rare.count(topp_threshold._RARE_HISTOGRAM) == topp_threshold._MAX_RARE_ROWS
    assert rare.count(topp_threshold._RARE_SEARCH) == 3
    want = _reference_kept(logits, 1.0, 0.9)
    assert int((got != want).sum(-1).max()) <= 2


def _searched_rows(row: torch.Tensor, top_p: float, device: str):
    """``row`` repeated past the histogram slots, so some copies take the
    per-row search; every copy must keep the reference nucleus."""
    rows = topp_threshold._MAX_RARE_ROWS + 3
    logits = row.expand(rows, -1).contiguous().to(device)
    thresholds = _Thresholds(rows, row.numel(), device)
    got = thresholds.kept(
        logits,
        torch.ones(rows, device=device),
        torch.full((rows,), top_p, device=device),
    )
    assert thresholds.rare.tolist().count(topp_threshold._RARE_SEARCH) == 3
    want = _reference_kept(logits, 1.0, top_p)
    assert int((got != want).sum(-1).max()) <= 2
    return got[thresholds.rare == topp_threshold._RARE_SEARCH]


def test_the_per_row_search_counts_the_lowest_value_of_a_large_magnitude_row(
    device,
) -> None:
    """Scaled logits past 2**24 apart by less than 1: ``row_min - 1`` rounds
    back to ``row_min``, so the search's first lower pivot must lie strictly
    below it for the total to count the row's lowest tokens."""
    _searched_rows(torch.full((8192,), 3.0e7), 0.5, device)


def test_the_per_row_search_keeps_the_first_token_in_the_bracket(device) -> None:
    # The first block's mass is one fp32 step below 128. The next block
    # contributes 0.002, so the target rounds to 128. Adding that token to
    # the first block and then subtracting it also rounds to 128, which
    # would leave the bracket empty and keep the entire vocabulary.
    row = torch.full((8192,), -64.0)
    row[:127] = 0.0
    row[127] = -(2**-17)
    row[1024] = torch.tensor(0.002).log()
    kept = _searched_rows(row, 128 / 128.002, device)
    assert kept[:, 1024].all() and (kept.sum(-1) == 129).all()


def test_the_per_row_search_bracket_keeps_its_lowest_value_inside(device) -> None:
    """Where fp32 spacing is 2, the first round brackets (M - 14, M - 10] around
    a boundary among many tokens at M - 12 and one at M - 10. Halving the gap
    below M - 12 rounds (to even) onto M - 12 itself, which would drop those
    tokens from the bracket; the bracket's low end must stay strictly below
    its lowest value."""
    top = 1.5 * 2**24
    row = torch.full((8192,), top - 4096)
    row[0], row[1], row[2:5002] = top, top - 10, top - 12
    _searched_rows(row, 0.99, device)


def test_rare_path_thresholds_repeat_bitwise(device) -> None:
    """The histograms add in integers, so the order programs add in does not
    change the result."""
    rows = 4
    logits = _rows("flat", rows, device)
    thresholds = _Thresholds(rows, VOCAB, device)
    top_p = torch.full((rows,), 0.7, device=device)
    temperature = torch.ones(rows, device=device)
    results = []
    for _ in range(3):
        thresholds.kept(logits, temperature, top_p)
        results.append((thresholds.threshold.clone(), thresholds.limit.clone()))
    assert (thresholds.rare == topp_threshold._RARE_HISTOGRAM).all()
    for threshold, limit in results[1:]:
        assert torch.equal(threshold, results[0][0])
        assert torch.equal(limit, results[0][1])


def test_the_first_rare_rows_in_row_order_take_the_histogram_slots(device) -> None:
    """The histogram slots go to the rare rows in row order, so each row takes
    the same path on every run, whichever programs finish first."""
    rows, vocab = topp_threshold._MAX_RARE_ROWS + 24, 8192
    generator = torch.Generator().manual_seed(11)
    logits = (torch.randn(rows, vocab, generator=generator) * 0.3).to(device)
    # The candidates resolve every fifth row, so ranks differ from row ids.
    top_p = torch.full((rows,), 0.9, device=device)
    top_p[::5] = 1.0e-3
    temperature = torch.ones(rows, device=device)
    rare_rows = (top_p == 0.9).nonzero().flatten().cpu()
    want = torch.zeros(rows, dtype=torch.int32)
    want[rare_rows[: topp_threshold._MAX_RARE_ROWS]] = topp_threshold._RARE_HISTOGRAM
    want[rare_rows[topp_threshold._MAX_RARE_ROWS :]] = topp_threshold._RARE_SEARCH
    thresholds = _Thresholds(rows, vocab, device)
    runs = []
    for _ in range(3):
        kept = thresholds.kept(logits, temperature, top_p)
        assert torch.equal(thresholds.rare.cpu(), want)
        runs.append((thresholds.threshold.clone(), thresholds.limit.clone()))
    for threshold, limit in runs[1:]:
        assert torch.equal(threshold, runs[0][0])
        assert torch.equal(limit, runs[0][1])
    flat = top_p == 0.9
    reference = _reference_kept(logits[flat], 1.0, 0.9)
    assert int((kept[flat] != reference).sum(-1).max()) <= 2


def test_thresholds_reject_vectors_the_kernels_cannot_index(device) -> None:
    rows, vocab = 4, 8192
    logits = torch.zeros((rows, vocab), device=device)
    thresholds = _Thresholds(rows, vocab, device)
    ones = torch.ones(rows, device=device)
    outputs = {
        "threshold": thresholds.threshold,
        "limit": thresholds.limit,
        "rare": thresholds.rare,
    }

    def call(pool=thresholds.pool, num_tokens_per_req=1, **overrides):
        top_p_thresholds_from_pools(
            logits,
            pool,
            ones,
            ones,
            thresholds.scratch,
            **{**outputs, **overrides},
            num_tokens_per_req=num_tokens_per_req,
        )

    # A [rows] column of a [rows, 2] buffer has the right shape but stride 2.
    for name, dtype in (
        ("threshold", torch.float32),
        ("limit", torch.int32),
        ("rare", torch.int32),
    ):
        column = torch.zeros((rows, 2), dtype=dtype, device=device)[:, 0]
        with pytest.raises(ValueError, match=name):
            call(**{name: column})
        with pytest.raises(ValueError, match=name):
            call(**{name: outputs[name][: rows - 1]})
    with pytest.raises(ValueError, match="req_pool_indices"):
        call(pool=thresholds.pool[: rows - 1])
    with pytest.raises(ValueError, match="num_tokens_per_req"):
        call(num_tokens_per_req=3)

    # The Gumbel-Max indexes the nucleus as flat arrays too.
    ids, scores = (
        torch.empty(gumbel_scratch_shape(rows, vocab), dtype=dtype, device=device)
        for dtype in (torch.int32, torch.float32)
    )
    column = torch.zeros((rows, 2), dtype=torch.float32, device=device)[:, 0]
    vectors = {
        "req_pool_indices": thresholds.pool,
        "temperature_pool": ones,
        "seed_pool": torch.zeros(rows, dtype=torch.int64, device=device),
        "offsets_pool": torch.zeros(rows, dtype=torch.int64, device=device),
        "out": torch.empty(rows, dtype=torch.int32, device=device),
    }

    def sample(ids, scores, nucleus, **overrides):
        gumbel_sample_from_pools_in_nucleus(
            logits,
            local_ids=ids,
            local_scores=scores,
            nucleus=nucleus,
            num_tokens_per_req=1,
            **{**vectors, **overrides},
        )

    with pytest.raises(ValueError, match="threshold"):
        sample(ids, scores, (column, thresholds.limit))
    for name, vector in vectors.items():
        strided = torch.stack([vector, vector], dim=1)[:, 0]
        with pytest.raises(ValueError, match=f"{name} must be contiguous"):
            sample(
                ids,
                scores,
                (thresholds.threshold, thresholds.limit),
                **{name: strided},
            )
    # Both stages index the scores with the IDs' row stride.
    wide_ids = torch.empty((rows, 2 * ids.shape[1]), dtype=torch.int32, device=device)[
        :, : ids.shape[1]
    ]
    with pytest.raises(ValueError, match="row stride"):
        sample(wide_ids, scores, (thresholds.threshold, thresholds.limit))


@triton.jit
def _fixed_mass_probe(s_ptr, row_max_ptr, out_ptr, N: tl.constexpr):
    lanes = tl.arange(0, N)
    s = tl.load(s_ptr + lanes)
    tl.store(out_ptr + lanes, _fixed_mass(s, tl.load(row_max_ptr + lanes)))


def test_a_nan_mass_counts_as_zero(device) -> None:
    """A NaN logit, or an infinite maximum, gives a NaN mass. As an int64 it
    would set the sign bit of the histogram's packed (bin, mass) key and send
    its atomic add far outside the histogram."""
    inf, nan = float("inf"), float("nan")
    s = torch.tensor([nan, inf, 0.0, -1.0, -inf, 0.0, 0.0, 0.0], device=device)
    row_max = torch.tensor([0.0, inf, inf, 0.0, 0.0, 0.0, 0.0, 0.0], device=device)
    out = torch.empty(8, dtype=torch.int64, device=device)
    _fixed_mass_probe[(1,)](s, row_max, out, N=8)
    one = 1 << 40
    assert out[:3].tolist() == [0, 0, 0]
    assert abs(int(out[3]) - one * torch.tensor(-1.0).exp().item()) < 2
    assert out[4:].tolist() == [0, one, one, one]


def test_a_nan_logit_leaves_the_other_rows_nucleus(device) -> None:
    rows, vocab = 2, 8192
    generator = torch.Generator().manual_seed(9)
    logits = (torch.randn(rows, vocab, generator=generator) * 0.3).to(device)
    logits[1, 77] = float("nan")
    thresholds = _Thresholds(rows, vocab, device)
    kept = thresholds.kept(
        logits, torch.ones(rows, device=device), torch.full((rows,), 0.9, device=device)
    )
    torch.cuda.synchronize()
    assert thresholds.rare.tolist() == [topp_threshold._RARE_HISTOGRAM] * rows
    assert int((kept[0] != _reference_kept(logits[:1], 1.0, 0.9)[0]).sum()) <= 2
    assert not bool(kept[1, 77])


@pytest.mark.parametrize("infinite", [(777,), (777, 4000)])
def test_a_row_with_an_infinite_maximum_samples_its_infinite_tokens(
    infinite, device
) -> None:
    """An overflowing logit bias leaves +inf in a row. The masses relative to
    that maximum are NaN, so the row's nucleus is its infinite tokens, both
    alone and behind enough flat rows to use up the histogram slots."""
    vocab = 8192
    generator = torch.Generator().manual_seed(3)
    for rows in (1, topp_threshold._MAX_RARE_ROWS + 2):
        logits = (torch.randn(rows, vocab, generator=generator) * 0.3).to(device)
        logits[-1, list(infinite)] = float("inf")
        ones = torch.ones(rows, device=device)
        thresholds = _Thresholds(rows, vocab, device)
        kept = thresholds.kept(logits, ones, torch.full_like(ones, 0.9))
        assert kept[-1].nonzero().flatten().tolist() == list(infinite)
        assert int(thresholds.rare[-1]) == 0
        ids, scores = (
            torch.empty(gumbel_scratch_shape(rows, vocab), dtype=dtype, device=device)
            for dtype in (torch.int32, torch.float32)
        )
        sampled = gumbel_sample_from_pools_in_nucleus(
            logits,
            thresholds.pool,
            ones,
            torch.arange(rows, dtype=torch.int64, device=device),
            torch.zeros(rows, dtype=torch.int64, device=device),
            ids,
            scores,
            torch.empty(rows, dtype=torch.int32, device=device),
            (thresholds.threshold, thresholds.limit),
            num_tokens_per_req=1,
        )
        assert int(sampled[-1]) in infinite


def test_large_logits_do_not_round_the_noise_away(device) -> None:
    """In fp32, 2**30 plus any noise the kernel draws is 2**30 again: tied
    tokens there must share the draws just as they do at zero, instead of all
    of them going to the lowest id."""
    rows, vocab = 64, 8192
    tied = [5, 1030, 4000, 8000]
    ones = torch.ones(rows, device=device)
    thresholds = _Thresholds(rows, vocab, device)
    ids, scores = (
        torch.empty(gumbel_scratch_shape(rows, vocab), dtype=dtype, device=device)
        for dtype in (torch.int32, torch.float32)
    )
    draws = []
    for value in (0.0, 2.0**30):
        logits = torch.full((rows, vocab), float("-inf"), device=device)
        logits[:, tied] = value
        # Half the mass: the nucleus is the two lowest ids.
        kept = thresholds.kept(logits, ones, torch.full_like(ones, 0.5))
        assert kept[0].nonzero().flatten().tolist() == tied[:2]
        sampled = gumbel_sample_from_pools_in_nucleus(
            logits,
            thresholds.pool,
            ones,
            torch.arange(rows, dtype=torch.int64, device=device),
            torch.zeros(rows, dtype=torch.int64, device=device),
            ids,
            scores,
            torch.empty(rows, dtype=torch.int32, device=device),
            (thresholds.threshold, thresholds.limit),
            num_tokens_per_req=1,
        )
        draws.append(sampled.tolist())
    assert draws[1] == draws[0]
    assert set(draws[0]) == set(tied[:2])


def test_a_rare_row_keeps_one_nucleus_on_either_side_of_the_slot_cutoff(
    device,
) -> None:
    """The histograms and the per-row search share mass units, target and tie
    rule. 50 tied tokens at top_p 0.8 (0.800000011920929 in the fp32 pool) put
    the 41st token's prefix, 40, just below the target: whether or not 64
    earlier rare rows took the histogram slots, the row keeps 41 tokens."""
    vocab = 8192
    tied = torch.full((vocab,), -1000.0)
    tied[:50] = 0.0
    generator = torch.Generator().manual_seed(5)
    fillers = (
        torch.randn(topp_threshold._MAX_RARE_ROWS, vocab, generator=generator) * 0.3
    )
    ids = torch.arange(vocab, device=device)
    paths = []
    for logits in (tied[None], torch.cat([fillers, tied[None]])):
        rows = logits.shape[0]
        thresholds = _Thresholds(rows, vocab, device)
        kept = thresholds.kept(
            logits.to(device),
            torch.ones(rows, device=device),
            torch.full((rows,), 0.8, device=device),
        )
        paths.append(int(thresholds.rare[-1]))
        assert torch.equal(kept[-1], ids < 41)
    assert paths == [topp_threshold._RARE_HISTOGRAM, topp_threshold._RARE_SEARCH]


def test_thresholds_reject_vocabularies_whose_mass_overflows_int64(device) -> None:
    """Each token adds at most 2**40 units: 2**23 equal tokens reach 2**63."""
    vocab = topp_threshold._MAX_VOCAB
    thresholds = _Thresholds(1, 8192, device)
    with pytest.raises(ValueError, match="vocab_size"):
        top_p_thresholds_from_pools(
            torch.zeros((1, vocab), device=device),
            thresholds.pool,
            torch.ones(1, device=device),
            torch.full((1,), 0.5, device=device),
            thresholds.scratch,
            thresholds.threshold,
            thresholds.limit,
            thresholds.rare,
            num_tokens_per_req=1,
        )


def test_thresholds_do_not_recompile_across_row_counts(device) -> None:
    from utils import assert_no_triton_compile

    logits = _rows("peaked", 24, device)
    thresholds = _Thresholds(24, VOCAB, device)
    top_p = torch.full((24,), 0.9, device=device)
    temperature = torch.ones(24, device=device)
    thresholds.kept(logits[:3], temperature[:3], top_p[:3])
    thresholds.kept(logits[:16], temperature[:16], top_p[:16])
    with assert_no_triton_compile(
        topp_threshold._top_p_candidates_kernel,
        topp_threshold._top_p_select_kernel,
        topp_threshold._top_p_rare_slots_kernel,
        topp_threshold._top_p_rare_level_kernel,
        topp_threshold._top_p_threshold_exact_kernel,
    ):
        for rows in (1, 5, 8, 13, 24):
            thresholds.kept(logits[:rows], temperature[:rows], top_p[:rows])


def _nucleus_probs(row: torch.Tensor, fraction: float):
    """A top-p placed mid-way through the mass of the token at ``fraction`` of
    the row's mass, so fp32 rounding cannot move the boundary; returns the
    top-p and the exact nucleus distribution (fp64)."""
    probs = torch.softmax(row.double(), dim=0)
    order = torch.sort(-row, stable=True).indices
    ranked = probs[order]
    before = torch.cumsum(ranked, 0) - ranked
    last = int((before < fraction).sum()) - 1
    top_p = float(before[last] + 0.5 * ranked[last])
    kept = torch.zeros_like(probs)
    kept[order[: last + 1]] = ranked[: last + 1]
    return top_p, kept / kept.sum()


def _chi2_p_value(counts: torch.Tensor, probs: torch.Tensor) -> float:
    """Goodness of fit, pooling bins expected below 5 draws."""
    expected = probs * counts.sum()
    small = expected < 5
    observed = torch.cat([counts[~small], counts[small].sum()[None]])
    expected = torch.cat([expected[~small], expected[small].sum()[None]])
    keep = expected > 0
    observed, expected = observed[keep], expected[keep]
    stat = ((observed - expected) ** 2 / expected).sum()
    dof = torch.tensor((observed.numel() - 1) / 2.0, dtype=torch.float64)
    return float(torch.special.gammaincc(dof, stat / 2))


@pytest.mark.parametrize(
    "kind,scale,fraction,rare",
    [
        # Most mass on a few tokens: the candidates hold the nucleus.
        ("peaked", 3.0, 0.6, 0),
        # A low top-p over a flat-ish head, where a sampler that retries a
        # bounded number of times and then takes the argmax over-draws it.
        ("low_top_p", 1.0, 0.12, 0),
        # A nucleus past every block's candidates: the histogram rare path.
        ("flat", 0.3, 0.5, 1),
    ],
)
def test_sampling_in_the_nucleus_follows_the_top_p_distribution(
    kind, scale, fraction, rare, device
) -> None:
    rows, vocab, draws = 64, 8192, 400
    generator = torch.Generator().manual_seed(23)
    row = torch.randn(vocab, generator=generator, dtype=torch.float64) * scale
    row = row.float()
    top_p, probs = _nucleus_probs(row, fraction)
    # One row per sample, all reading the same logits.
    logits = row.to(device).expand(rows, vocab)
    thresholds = _Thresholds(rows, vocab, device)
    temperature = torch.ones(rows, device=device)
    top_p_pool = torch.full((rows,), top_p, device=device)
    seed = torch.arange(rows, dtype=torch.int64, device=device) * 7919 + 3
    offsets = torch.zeros(rows, dtype=torch.int64, device=device)
    scratch_shape = gumbel_scratch_shape(rows, vocab)
    local_ids = torch.empty(scratch_shape, dtype=torch.int32, device=device)
    local_scores = torch.empty(scratch_shape, dtype=torch.float32, device=device)
    out = torch.empty(rows, dtype=torch.int32, device=device)
    counts = torch.zeros(vocab, dtype=torch.float64, device=device)
    for draw in range(draws):
        offsets.fill_(draw)
        nucleus = top_p_thresholds_from_pools(
            logits,
            thresholds.pool,
            temperature,
            top_p_pool,
            thresholds.scratch,
            thresholds.threshold,
            thresholds.limit,
            thresholds.rare,
            num_tokens_per_req=1,
        )
        sampled = gumbel_sample_from_pools_in_nucleus(
            logits,
            thresholds.pool,
            temperature,
            seed,
            offsets,
            local_ids,
            local_scores,
            out,
            nucleus,
            num_tokens_per_req=1,
        )
        counts += torch.bincount(sampled.long(), minlength=vocab).double()
    assert int(thresholds.rare.max()) == rare
    counts = counts.cpu()
    assert counts[probs == 0].sum() == 0, "a draw outside the nucleus"
    assert _chi2_p_value(counts, probs) > 1.0e-3
