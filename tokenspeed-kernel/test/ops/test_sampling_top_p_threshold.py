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
            num_tokens_per_req=1,
        )
        s = logits.float() / temperature[:, None]
        ids = torch.arange(vocab, device=logits.device)
        return (s > threshold[:, None]) | (
            (s == threshold[:, None]) & (ids[None, :] <= limit[:, None])
        )

    def rare_rows(self) -> list[int]:
        """The rows of the last call that took the rare path."""
        listed = self.scratch["rare_rows"].tolist()
        return sorted(listed[1 : 1 + listed[0]])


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
    """The NaN sends every row to the rare path, where a target of zero would
    be reached before any token."""
    rows = 3
    logits = torch.zeros((rows, 8192), device=device)
    logits[:, 5:7] = best
    logits[:, 4000] = float("nan")
    top_p = torch.full((rows,), 1.0e-50, device=device, dtype=torch.float32)
    thresholds = _Thresholds(rows, logits.shape[1], device)
    kept = thresholds.kept(logits, torch.ones(rows, device=device), top_p)
    assert thresholds.rare_rows() == [0, 1, 2]
    assert kept.nonzero()[:, 1].tolist() == [5] * rows


def test_only_rows_past_the_candidates_take_the_rare_path(device) -> None:
    rows = 4
    logits = torch.cat([_rows("peaked", 2, device), _rows("flat", 2, device)])
    thresholds = _Thresholds(rows, VOCAB, device)
    top_p = torch.full((rows,), 0.95, device=device)
    got = thresholds.kept(logits, torch.ones(rows, device=device), top_p)
    assert thresholds.rare_rows() == [2, 3]
    want = _reference_kept(logits, 1.0, 0.95)
    assert int((got != want).sum(-1).max()) <= 2


def test_signed_zeros_tie_by_token_id_on_both_paths(device) -> None:
    rows, vocab = 2, 8192
    logits = torch.full((rows, vocab), -64.0, device=device)
    logits[:, :128] = 0.0
    logits[:, :128:2] = -0.0
    # The first row needs one candidate, the second 64 tied tokens of a block.
    top_p = torch.tensor([1 / 128, 0.5], device=device)
    thresholds = _Thresholds(rows, vocab, device)
    kept = thresholds.kept(logits, torch.ones(rows, device=device), top_p)
    assert thresholds.rare_rows() == [1]
    ids = torch.arange(vocab, device=device)
    assert torch.equal(kept[0], ids < 1)
    assert torch.equal(kept[1], ids < 64)


@pytest.mark.parametrize("rare", [2, 160, topp_threshold._HIST_PROGRAMS + 32])
def test_a_rare_row_keeps_its_nucleus_however_many_share_the_launches(
    rare, device
) -> None:
    """A few rare rows split their blocks over many programs; with more rare
    rows than programs, a program takes several. Either way a row keeps the
    nucleus it keeps alone."""
    # The candidates resolve every fifth row, from the first on.
    rows, vocab = rare + rare // 4 + 1, 8192
    generator = torch.Generator().manual_seed(11)
    logits = (torch.randn(rows, vocab, generator=generator) * 0.3).to(device)
    top_p = torch.full((rows,), 0.9, device=device)
    top_p[::5] = 1.0e-3
    temperature = torch.ones(rows, device=device)
    thresholds = _Thresholds(rows, vocab, device)
    kept = thresholds.kept(logits, temperature, top_p)
    flat = top_p == 0.9
    rare_rows = thresholds.rare_rows()
    assert len(rare_rows) == rare
    assert rare_rows == flat.nonzero().flatten().tolist()
    want = _reference_kept(logits[flat], 1.0, 0.9)
    assert int((kept[flat] != want).sum(-1).max()) <= 2
    alone = _Thresholds(1, vocab, device)
    for row in (rare_rows[0], rare_rows[-1]):
        one = slice(row, row + 1)
        assert torch.equal(
            alone.kept(logits[one], temperature[one], top_p[one])[0], kept[row]
        )


def _awkward_row(kind: str) -> tuple[torch.Tensor, float]:
    """Rows whose boundary lies between values fp32 barely separates, with
    their top-p."""
    if kind == "subnormal_gap":
        row = torch.full((8192,), float("-inf"))
        row[0], row[1], row[2:5002] = 1.0, 2.0**-149, 0.0
        return row, 0.5
    if kind == "one_ulp_gap":
        above = torch.tensor(2.0**-124)
        row = torch.full((8192,), float("-inf"))
        row[0], row[1] = 1.0, above
        row[2:5002] = torch.nextafter(above, torch.tensor(0.0))
        return row, 0.5
    if kind == "large_ties":
        return torch.full((8192,), 3.0e7), 0.5
    if kind == "large_steps_of_two":
        top = 1.5 * 2**24
        row = torch.full((8192,), top - 4096)
        row[0], row[1], row[2:5002] = top, top - 10, top - 12
        return row, 0.99
    # The first block's mass is one fp32 step below 128 and the next block
    # adds 0.002, so in fp32 the target and both prefix masses are all 128.
    assert kind == "mass_rounds_onto_the_target"
    row = torch.full((8192,), -64.0)
    row[:127] = 0.0
    row[127] = -(2**-17)
    row[1024] = torch.tensor(0.002).log()
    return row, 128 / 128.002


@pytest.mark.parametrize(
    "kind",
    [
        "subnormal_gap",
        "one_ulp_gap",
        "large_ties",
        "large_steps_of_two",
        "mass_rounds_onto_the_target",
    ],
)
def test_the_rare_path_resolves_values_fp32_barely_separates(kind, device) -> None:
    row, top_p = _awkward_row(kind)
    logits = row[None].to(device)
    thresholds = _Thresholds(1, row.numel(), device)
    got = thresholds.kept(
        logits, torch.ones(1, device=device), torch.full((1,), top_p, device=device)
    )
    assert thresholds.rare_rows() == [0]
    want = _reference_kept(logits, 1.0, top_p)
    assert int((got != want).sum()) <= 2


def test_the_rare_path_counts_ties_against_the_fp64_target(device) -> None:
    """50 tied tokens at top_p 0.8 (0.800000011920929 in the fp32 pool) put the
    41st token's prefix, 40, just below the target: the row keeps 41."""
    vocab = 8192
    logits = torch.full((1, vocab), -1000.0, device=device)
    logits[0, :50] = 0.0
    thresholds = _Thresholds(1, vocab, device)
    kept = thresholds.kept(
        logits, torch.ones(1, device=device), torch.full((1,), 0.8, device=device)
    )
    assert thresholds.rare_rows() == [0]
    assert torch.equal(kept[0], torch.arange(vocab, device=device) < 41)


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
    assert thresholds.rare_rows() == [0, 1, 2, 3]
    for threshold, limit in results[1:]:
        assert torch.equal(threshold, results[0][0])
        assert torch.equal(limit, results[0][1])


def test_rows_of_one_request_read_its_pool_slot(device) -> None:
    """A verify step has several rows per request: they share the request's
    temperature, top-p and seed, and the j-th draws at its offset plus j."""
    requests, per_request, vocab = 2, 3, 8192
    rows = requests * per_request
    generator = torch.Generator().manual_seed(7)
    logits = (torch.randn(rows, vocab, generator=generator) * 2).to(device)
    slots = torch.tensor([2, 0], dtype=torch.int32, device=device)
    temperature = torch.tensor([0.5, 9.0, 2.0], device=device)
    top_p = torch.tensor([0.3, 0.01, 0.8], device=device)
    seed = torch.tensor([5, 6, 7], device=device)
    offsets = torch.tensor([11, 12, 13], device=device)

    def draw(slots, temperature, top_p, seed, offsets, num_tokens_per_req):
        scratch = _Thresholds(rows, vocab, device)
        nucleus = top_p_thresholds_from_pools(
            logits,
            slots,
            temperature,
            top_p,
            scratch.scratch,
            scratch.threshold,
            scratch.limit,
            num_tokens_per_req=num_tokens_per_req,
        )
        ids, scores = (
            torch.empty(gumbel_scratch_shape(rows, vocab), dtype=dtype, device=device)
            for dtype in (torch.int32, torch.float32)
        )
        sampled = gumbel_sample_from_pools_in_nucleus(
            logits,
            slots,
            temperature,
            seed,
            offsets,
            ids,
            scores,
            torch.empty(rows, dtype=torch.int32, device=device),
            nucleus,
            num_tokens_per_req=num_tokens_per_req,
        )
        return *nucleus, sampled

    grouped = draw(slots, temperature, top_p, seed, offsets, per_request)
    # The same rows, each as a request with a pool slot of its own.
    source = slots.long().repeat_interleave(per_request)
    position = torch.arange(per_request, device=device).repeat(requests)
    spread = draw(
        torch.arange(rows, dtype=torch.int32, device=device),
        temperature[source],
        top_p[source],
        seed[source],
        offsets[source] + position,
        1,
    )
    for got, want in zip(grouped, spread):
        assert torch.equal(got, want)


def test_thresholds_reject_vectors_the_kernels_cannot_index(device) -> None:
    rows, vocab = 4, 8192
    logits = torch.zeros((rows, vocab), device=device)
    thresholds = _Thresholds(rows, vocab, device)
    ones = torch.ones(rows, device=device)
    outputs = {
        "threshold": thresholds.threshold,
        "limit": thresholds.limit,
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
    for name, dtype in (("threshold", torch.float32), ("limit", torch.int32)):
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
    assert thresholds.rare_rows() == [0, 1]
    assert int((kept[0] != _reference_kept(logits[:1], 1.0, 0.9)[0]).sum()) <= 2
    assert not bool(kept[1, 77])


def test_a_row_without_a_finite_logit_keeps_no_token(device) -> None:
    rows, vocab = 2, 8192
    generator = torch.Generator().manual_seed(9)
    logits = (torch.randn(rows, vocab, generator=generator) * 0.3).to(device)
    logits[0] = float("-inf")
    thresholds = _Thresholds(rows, vocab, device)
    kept = thresholds.kept(
        logits, torch.ones(rows, device=device), torch.full((rows,), 0.9, device=device)
    )
    assert thresholds.rare_rows() == [1]
    assert not bool(kept[0].any()) and bool(thresholds.threshold[0].isneginf())
    assert int((kept[1] != _reference_kept(logits[1:], 1.0, 0.9)[0]).sum()) <= 2


@pytest.mark.parametrize("infinite", [(777,), (777, 4000)])
def test_a_row_with_an_infinite_maximum_samples_its_infinite_tokens(
    infinite, device
) -> None:
    """An overflowing logit bias leaves +inf in a row. The masses relative to
    that maximum are NaN, so the row's nucleus is its infinite tokens, both
    alone and among rows on the rare path."""
    vocab = 8192
    generator = torch.Generator().manual_seed(3)
    for rows in (1, 3):
        logits = (torch.randn(rows, vocab, generator=generator) * 0.3).to(device)
        logits[-1, list(infinite)] = float("inf")
        ones = torch.ones(rows, device=device)
        thresholds = _Thresholds(rows, vocab, device)
        kept = thresholds.kept(logits, ones, torch.full_like(ones, 0.9))
        assert kept[-1].nonzero().flatten().tolist() == list(infinite)
        assert thresholds.rare_rows() == list(range(rows - 1))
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
        topp_threshold._top_p_rare_level_kernel,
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
    "kind,scale,fraction,takes_rare_path",
    [
        # Most mass on a few tokens: the candidates hold the nucleus.
        ("peaked", 3.0, 0.6, False),
        # A low top-p over a flat-ish head, where a sampler that retries a
        # bounded number of times and then takes the argmax over-draws it.
        ("low_top_p", 1.0, 0.12, False),
        # A nucleus past every block's candidates: the rare path.
        ("flat", 0.3, 0.5, True),
    ],
)
def test_sampling_in_the_nucleus_follows_the_top_p_distribution(
    kind, scale, fraction, takes_rare_path, device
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
    assert thresholds.rare_rows() == (list(range(rows)) if takes_rare_path else [])
    counts = counts.cpu()
    assert counts[probs == 0].sum() == 0, "a draw outside the nucleus"
    assert _chi2_p_value(counts, probs) > 1.0e-3
