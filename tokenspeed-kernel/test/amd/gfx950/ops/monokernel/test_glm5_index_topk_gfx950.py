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

"""GLM-5.3's index selection in one launch (``glm5/index_topk.py``).

Most tests choose the scores. A key holds the hexadecimal digits of an integer
for each row of its request, and the row's heads weight them, so that a score
is that integer without any rounding. The answer then follows from the rule of
the launch: the higher score first, and of equal scores the lower position.
"""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest
import torch
from guarded_memory import GuardedMemory
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

import glm5_index_reference as ix  # noqa: E402
from tokenspeed_kernel.ops.attention.dsa import gluon as dsa_gluon  # noqa: E402
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (  # noqa: E402
    launch_gluon_dsa_decode_topk_standard_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (  # noqa: E402
    index_topk,
    topk_score,
)

DEVICE = torch.device("cuda:0")
HEADS, DIM, PAGE, TOPK = 32, 128, 64, 2048
PAGE_BYTES = PAGE * (DIM + 4)
WIDTH = 16_384  # pages of a request's block table, 2^20 keys
DIGITS = 6  # hexadecimal digits of a score
MOST = 16**DIGITS
BIAS = MOST // 2  # every score is an integer less this
SCALE = 1 / 64
SHAPES = [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (2, 1), (2, 4), (2, 6)]


@dataclasses.dataclass(frozen=True)
class Inputs:
    """The tensors of a selection, named as the launcher's arguments."""

    q: torch.Tensor
    q_scales: torch.Tensor
    weights: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    index_k_cache: torch.Tensor

    @property
    def chain(self) -> int:
        return self.q.shape[0] // self.seq_lens.numel()

    def keys_of(self, row: int) -> int:
        """Keys that a row may see."""
        length = int(self.seq_lens[row // self.chain])
        return max(length - (self.chain - 1) + row % self.chain, 0)

    def slots(self, row: int, positions: torch.Tensor) -> torch.Tensor:
        pages = self.block_table[row // self.chain][positions // PAGE]
        return pages * PAGE + (positions % PAGE).int()


@pytest.fixture(scope="module")
def words() -> torch.Tensor:
    """One hand-off buffer for launches of all shapes, as in serving."""
    return torch.zeros(index_topk.WORDS, dtype=torch.int64, device=DEVICE)


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(DEVICE).manual_seed(seed)


def _paged(
    keys: list[torch.Tensor], scales: list[torch.Tensor], *, seed: int, spare: int = 8
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(block table, cache)`` with each request's keys on shuffled pages.
    Every other byte of the cache and entry of the table is garbage."""
    g = _generator(seed)
    pages = [-(-k.shape[0] // PAGE) for k in keys]
    order = torch.randperm(sum(pages) + spare, generator=g, device=DEVICE)
    cache = torch.empty((order.numel(), PAGE_BYTES), dtype=torch.uint8, device=DEVICE)
    cache.random_(0, 256, generator=g)
    table = torch.randint(-(2**31), 2**31, (len(keys), WIDTH), generator=g, device=DEVICE)  # fmt: skip
    table = table.to(torch.int32)
    for r, (key, scale) in enumerate(zip(keys, scales, strict=True)):
        mine, order = order[: pages[r]], order[pages[r] :]
        table[r, : pages[r]] = mine.int()
        at = torch.arange(key.shape[0], device=DEVICE)
        start = mine[at // PAGE] * PAGE_BYTES + at % PAGE * DIM
        flat = cache.view(-1)
        flat[start[:, None] + torch.arange(DIM, device=DEVICE)] = key.to(
            torch.float8_e4m3fn
        ).view(torch.uint8)
        words = cache.view(torch.float32).view(-1)
        words[(mine[at // PAGE] * PAGE_BYTES + PAGE * DIM) // 4 + at % PAGE] = scale
    return table, cache


def _strided(weights: torch.Tensor) -> torch.Tensor:
    """BF16 weights as the indexer gives them: the last columns of the key
    projection."""
    projection = torch.full((weights.shape[0], DIM + HEADS), float("nan"), device=DEVICE)  # fmt: skip
    projection[:, DIM:] = weights
    return projection.to(torch.bfloat16)[:, DIM:]


def _inputs(scores: list[torch.Tensor], *, seed: int = 0) -> Inputs:
    """Inputs whose scores are ``scores`` (a request each, integers ``[rows of
    it, keys]`` in ``[0, MOST)``) less :data:`BIAS`, times :data:`SCALE`."""
    chain = scores[0].shape[0]
    g = _generator(seed)
    keys = []
    for score in scores:
        key = torch.zeros((score.shape[1], DIM), device=DEVICE)
        for r in range(chain):
            for h in range(DIGITS):
                key[:, 8 * r + h] = ((score[r] >> (4 * h)) & 15).float()
        key[:, DIM - 1] = 1
        keys.append(key)
    # Heads without a digit score 0, whatever their weights are.
    rows = len(scores) * chain
    q = torch.zeros((rows, HEADS, DIM), device=DEVICE)
    weights = torch.randn((rows, HEADS), generator=g, device=DEVICE)
    q_scales = 2.0 ** torch.randint(-3, 4, (rows, HEADS), generator=g, device=DEVICE)
    for r in range(rows):
        for h in range(DIGITS):
            q[r, 5 * h, 8 * (r % chain) + h] = 1
            weights[r, 5 * h] = 16**h / q_scales[r, 5 * h]
        q[r, HEADS - 1, DIM - 1] = 1
        weights[r, HEADS - 1] = -BIAS / q_scales[r, HEADS - 1]
    ones = [torch.ones(key.shape[0], device=DEVICE) for key in keys]
    table, cache = _paged(keys, ones, seed=seed)
    lens = [score.shape[1] for score in scores]
    return Inputs(
        q=q.to(torch.float8_e4m3fn),
        q_scales=q_scales.float(),
        weights=_strided(weights),
        seq_lens=torch.tensor(lens, dtype=torch.int32, device=DEVICE),
        block_table=table,
        index_k_cache=cache,
    )


def _select(
    inputs: Inputs, words: torch.Tensor, results: tuple | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = inputs.q.shape[0]
    assert index_topk.fits_index_topk(
        inputs.q,
        inputs.q_scales,
        inputs.weights,
        inputs.seq_lens,
        inputs.block_table,
        inputs.index_k_cache,
        page_size=PAGE,
        topk=TOPK,
        q_len_per_req=inputs.chain,
    )
    if results is None:
        results = (
            torch.full((rows, TOPK), -7, dtype=torch.int32, device=DEVICE),
            torch.full((rows,), -7, dtype=torch.int32, device=DEVICE),
        )
    out, lens = index_topk.launch_gluon_glm5_index_topk_gfx950(
        words,
        **{f.name: getattr(inputs, f.name) for f in dataclasses.fields(inputs)},
        softmax_scale=SCALE,
        q_len_per_req=inputs.chain,
        out=results[0],
        lens_out=results[1],
        trace_buf=None,
    )
    assert not words[: index_topk.WORDS].any(), "words left for the next launch"
    return out, lens


def _best(scores: torch.Tensor) -> torch.Tensor:
    """The positions of the best keys of a row by the rule of the launch."""
    order = scores.sort(descending=True, stable=True).indices
    return order[:TOPK]


def _check_row(
    inputs: Inputs, row: int, want: torch.Tensor, out: torch.Tensor, lens: torch.Tensor
) -> None:
    n = want.numel()
    assert int(lens[row]) == n, f"row {row}"
    assert (out[row, n:] == -1).all(), f"row {row}"
    got = out[row, :n].sort().values
    slots = inputs.slots(row, want).sort().values
    wrong = (got != slots).sum().item()
    assert wrong == 0, f"row {row}: {wrong} of {n} sorted slots differ"


def _check(
    inputs: Inputs, scores: list[torch.Tensor], out: torch.Tensor, lens: torch.Tensor
) -> None:
    chain = inputs.chain
    for row in range(inputs.q.shape[0]):
        seen = scores[row // chain][row % chain, : inputs.keys_of(row)]
        _check_row(inputs, row, _best(seen), out, lens)


def _scores(
    kind: str, chain: int, lens: list[int], *, seed: int = 0
) -> list[torch.Tensor]:
    """Integer scores of ``kind``. The last keys, which only the later rows may
    see, are the best."""
    g = _generator(seed)
    top = {"distinct": MOST, "few": 40, "equal": 1}[kind]
    scores = []
    for n in lens:
        score = torch.randint(0, top, (chain, n), generator=g, device=DEVICE)
        if kind != "equal":
            score[:, max(n - chain + 1, 0) :] = MOST - 1
        scores.append(score)
    return scores


@pytest.mark.parametrize("kind", ["distinct", "few", "equal"])
@pytest.mark.parametrize("reqs,chain", SHAPES)
def test_keeps_the_best_keys(reqs, chain, kind, words):
    scores = _scores(kind, chain, [90_001, 3_000, 40_000][:reqs])
    inputs = _inputs(scores)
    _check(inputs, scores, *_select(inputs, words))


# Around the size of the selection, a page, a step of all tasks (32,768 keys),
# a window of steps, and the page table that the selector keeps on chip.
LENGTHS = [1, 3, 4, 63, 64, 65, 2047, 2048, 2049, 2051, 2055, 4096, 4160, 32_767, 32_768]  # fmt: skip
LENGTHS += [32_771, 65_536, 131_072, 131_077, 163_841, 262_144, 262_209, 400_003]


@pytest.mark.parametrize("kind", ["distinct", "few"])
def test_every_length(kind, words):
    for n in LENGTHS:
        scores = _scores(kind, 4, [n], seed=n)
        inputs = _inputs(scores, seed=n)
        _check(inputs, scores, *_select(inputs, words))
    pairs = [(1, 150_000), (150_000, 1), (2_050, 140_000), (70_000, 70_001)]
    pairs += [(2_048, 2_049), (2_049, 2_048), (2_048, 100), (2**20, 2**20 - 70)]
    for lens in pairs:
        scores = _scores(kind, 6, list(lens))
        inputs = _inputs(scores)
        _check(inputs, scores, *_select(inputs, words))


def _positions(tasks: list[int], length: int) -> torch.Tensor:
    """The positions of a request that the launch deals to ``tasks``."""
    at = ix.dealt(length, DEVICE)[tasks].flatten()
    return at[at < length].long()


def _task_of(length: int) -> torch.Tensor:
    """The task that scores each position of a request."""
    dealt = ix.dealt(length, DEVICE)
    task = torch.empty(dealt.numel(), dtype=torch.int64, device=DEVICE)
    tasks = torch.arange(256, device=DEVICE)[:, None].expand(dealt.shape)
    task[dealt.flatten().long()] = tasks.flatten()
    return task[:length]


def test_best_keys_of_repeating_text_spread_over_the_tasks():
    """Rows whose best keys recur with a period need no task to be scored
    again: every task can list its share."""
    task = _task_of(90_007)
    at = torch.arange(90_007, device=DEVICE)
    for period in (64, 128, 256, 286, 365, 651, 1000, 1024, 3336, 4096, 16_384):
        for run in (1, 4, 8, 16, 32, 128, 512):
            best = at[at % period < run][:TOPK]
            most = int(task[best].bincount().max())
            assert most <= int(topk_score.KEEP), f"period {period}, run {run}"


@pytest.mark.parametrize(
    "period,run,crowded", [(365, 8, False), (2633, 32, True), (4798, 256, True)]
)
def test_rows_whose_best_keys_repeat(period, run, crowded, words):
    """The best keys lie at ``run`` places of a period. ``crowded``: at places
    that give a task just more of them than it lists."""
    scores = _scores("distinct", 4, [90_007])
    task = _task_of(90_007)
    place = torch.arange(90_007, device=DEVICE) % period
    on_task = torch.bincount(place[task == 5], minlength=period)
    order = on_task.argsort(descending=True, stable=True)
    for r in (0, 3):
        noise = scores[0][r] // 2
        for many in range(run + 1):
            places = order.roll(run - many)[:run] if crowded else order.sort()[0][:run]
            scores[0][r] = noise + torch.isin(place, places) * (MOST // 2)
            most = int(task[_best(scores[0][r])].bincount().max())
            if not crowded or most > int(topk_score.KEEP):
                break
        assert (most > int(topk_score.KEEP)) == crowded
    inputs = _inputs(scores)
    _check(inputs, scores, *_select(inputs, words))


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("tasks", [[5], [0, 77, 255], list(range(40, 70))])
@pytest.mark.parametrize("reqs,chain", [(1, 4), (2, 6)])
def test_tasks_with_more_of_the_best_keys_than_they_list(
    reqs, chain, tasks, ties, words
):
    """The best keys all lie with a few tasks, in every other row."""
    lens = [140_000, 90_000][:reqs]
    scores = _scores("distinct", chain, lens)
    for score in scores:
        at = _positions(tasks, score.shape[1])
        for r in range(0, chain, 2):
            score[r] //= 2
            score[r, at] = MOST - 1 if ties else score[r, at] + MOST // 2
    inputs = _inputs(scores)
    _check(inputs, scores, *_select(inputs, words))


def test_a_request_alone_beside_another_and_on_other_pages(words):
    for kind in ("distinct", "few"):
        mine, other = _scores(kind, 4, [70_003, 110_000])
        chosen = []
        for scores, seed in (([mine], 1), ([mine, other], 2), ([other, mine], 3)):
            inputs = _inputs(scores, seed=seed)
            out, _ = _select(inputs, words)
            first = next(i for i, s in enumerate(scores) if s is mine) * inputs.chain
            table = inputs.block_table[first // inputs.chain][: -(-70_003 // PAGE)]
            page_of = torch.empty(
                inputs.index_k_cache.shape[0], dtype=torch.int64, device=DEVICE
            )
            page_of[table.long()] = torch.arange(table.numel(), device=DEVICE)
            slot = out[first : first + inputs.chain].long()
            chosen.append((page_of[slot // PAGE] * PAGE + slot % PAGE).sort().values)
        assert torch.equal(chosen[0], chosen[1])
        assert torch.equal(chosen[0], chosen[2])


def _sharing(inputs: Inputs, pages: int) -> Inputs:
    """``inputs`` whose second request has the first ``pages`` pages of the
    first one, as after a cached prefix. No table names its own any more, and
    they hold NaN."""
    table, cache = inputs.block_table.clone(), inputs.index_k_cache.clone()
    cache[table[1, :pages].long()] = 0x7F
    table[1, :pages] = table[0, :pages]
    return dataclasses.replace(inputs, block_table=table, index_k_cache=cache)


@pytest.mark.parametrize("chain", [1, 4, 6])
def test_two_requests_that_share_a_prefix(chain, words):
    """Against the rule for ties, and against the regular path with queries that
    differ between the requests."""
    lens, pages = [70_003, 61_000], 900
    scores = _scores("few", chain, lens)
    scores[1][:, : pages * PAGE] = scores[0][:, : pages * PAGE]
    inputs = _sharing(_inputs(scores), pages)
    _check(inputs, scores, *_select(inputs, words))
    inputs = _sharing(_random_inputs(chain, lens, seed=9), pages)
    out, count = _select(inputs, words)
    want, want_count = _regular(inputs)
    assert torch.equal(count, want_count)
    assert torch.equal(out.sort(-1).values, want.sort(-1).values)


def _random_inputs(chain: int, lens: list[int], *, seed: int) -> Inputs:
    """Inputs of the served formats, without any structure."""
    g = _generator(seed)
    rows = chain * len(lens)
    keys, scales = [], []
    for n in lens:
        key = torch.randn((n, DIM), generator=g, device=DEVICE)
        scale = key.abs().amax(-1) / 448
        keys.append(key / scale[:, None])
        scales.append(scale)
    table, cache = _paged(keys, scales, seed=seed)
    q = torch.randn((rows, HEADS, DIM), generator=g, device=DEVICE)
    q_scales = q.abs().amax(-1) / 448
    return Inputs(
        q=(q / q_scales[..., None]).to(torch.float8_e4m3fn),
        q_scales=q_scales,
        weights=_strided(torch.randn((rows, HEADS), generator=g, device=DEVICE)),
        seq_lens=torch.tensor(lens, dtype=torch.int32, device=DEVICE),
        block_table=table,
        index_k_cache=cache,
    )


def _regular(
    inputs: Inputs, launch=launch_gluon_dsa_decode_topk_standard_gfx950, **options
) -> tuple[torch.Tensor, torch.Tensor]:
    return launch(
        inputs.q,
        inputs.weights,
        inputs.seq_lens,
        inputs.block_table,
        page_size=PAGE,
        topk=TOPK,
        softmax_scale=SCALE,
        q_len_per_req=inputs.chain,
        index_k_cache=inputs.index_k_cache,
        q_scales=inputs.q_scales,
        **{"slot_order": "selection", **options},
    )


@pytest.mark.parametrize("reqs,chain", SHAPES)
def test_keeps_the_regular_paths_keys(reqs, chain, words):
    for lens in ([50_000, 9_000, 120_000], [1_000, 200_000, 2_100]):
        inputs = _random_inputs(chain, lens[:reqs], seed=reqs * chain)
        out, count = _select(inputs, words)
        want, want_count = _regular(inputs)
        assert torch.equal(count, want_count)
        assert torch.equal(out.sort(-1).values, want.sort(-1).values)


def test_numbers_that_are_not_finite_stay_in_their_row(words):
    """Rows with a NaN or an infinity end with valid slots, and the other rows
    do not change."""
    inputs = _random_inputs(6, [90_000, 30_000], seed=3)
    want, _ = _select(inputs, words)
    nan = torch.tensor(float("nan"), device=DEVICE)
    q, q_scales, weights = (
        t.clone() for t in (inputs.q, inputs.q_scales, inputs.weights)
    )
    q.view(torch.uint8)[1, 3, 17] = 0x7F  # NaN
    q.view(torch.uint8)[2, 30, 0] = 0xFF  # NaN with a sign
    weights[4, 0] = nan
    weights[6, 5] = float("inf")
    weights[7] = -float("inf")
    q_scales[9, 31] = float("inf")
    q_scales[10] = nan
    odd = {1, 2, 4, 6, 7, 9, 10}
    changed = dataclasses.replace(inputs, q=q, q_scales=q_scales, weights=weights)
    out, count = _select(changed, words)
    for row in range(12):
        assert int(count[row]) == TOPK
        if row in odd:
            _check_valid(changed, row, out[row])
        else:
            assert torch.equal(out[row].sort().values, want[row].sort().values)


def _check_valid(inputs: Inputs, row: int, slots: torch.Tensor) -> None:
    """Slots of keys that the row may see, each at most once."""
    seen = inputs.slots(row, torch.arange(inputs.keys_of(row), device=DEVICE))
    assert torch.isin(slots, seen).all(), f"row {row}"
    assert slots.unique().numel() == slots.numel(), f"row {row}"


def test_keys_that_are_not_finite(words):
    """The keys of odd bytes or scales change the choice by themselves only."""
    inputs = _random_inputs(4, [60_000], seed=4)
    cache = inputs.index_k_cache.clone()
    odd = torch.arange(100, 60_000, 599, device=DEVICE)
    slots = inputs.slots(0, odd).long()
    page, place = slots // PAGE, slots % PAGE
    half = odd.numel() // 2
    cache[page[:half], place[:half] * DIM + 9] = 0x7F
    scales = cache.view(torch.float32)
    for i, value in enumerate((float("nan"), float("inf"), -float("inf"), 1e38)):
        at = slice(half + i, None, 4)
        scales[page[at], PAGE * DIM // 4 + place[at]] = value
    changed = dataclasses.replace(inputs, index_k_cache=cache)
    out, _ = _select(changed, words)
    # Without those keys, the rest of the choice is that of a shorter ranking.
    scores = _reference_scores(inputs)
    for row in range(4):
        _check_valid(changed, row, out[row])
        kept = out[row][~torch.isin(out[row], slots.int())]
        seen = torch.arange(inputs.keys_of(row), device=DEVICE)
        seen = seen[~torch.isin(seen, odd)]
        ranked = seen[scores[row, seen].sort(descending=True, stable=True).indices]
        want = inputs.slots(row, ranked[: kept.numel()])
        assert torch.equal(kept.sort().values, want.sort().values)


def _reference_scores(inputs: Inputs) -> torch.Tensor:
    """The FP64 scores ``[rows, keys]`` of a single request."""
    at = torch.arange(int(inputs.seq_lens[0]), device=DEVICE)
    page = inputs.block_table[0][at // PAGE].long()
    cache = inputs.index_k_cache
    planes = cache[:, : PAGE * DIM].view(-1, PAGE, DIM).view(torch.float8_e4m3fn)
    keys = planes.float()[page, at % PAGE].double()
    scales = cache.view(torch.float32)[page, PAGE * DIM // 4 + at % PAGE].double()
    dots = torch.einsum("rhd,nd->rhn", inputs.q.float().double(), keys)
    factors = inputs.weights.double() * inputs.q_scales.double()
    return (dots.clamp(min=0) * factors[..., None]).sum(1) * scales


@pytest.mark.parametrize("place", ["start", "end"])
def test_stays_inside_its_tensors(place):
    """An access outside of an operand faults."""
    memory = GuardedMemory(DEVICE, place=place)
    words = memory.copy(torch.zeros(index_topk.WORDS, dtype=torch.int64, device=DEVICE))
    for chain, lens in ((1, [70]), (4, [2_100]), (5, [90_013]), (6, [33_000, 140_001])):
        scores = _scores("distinct", chain, lens)
        at = _positions([200], lens[0])
        scores[0][0] //= 2
        scores[0][0, at] += MOST // 2  # one task lists too few
        inputs = _inputs(scores)
        inputs = memory.copy(
            dataclasses.replace(
                inputs,
                # As narrow as the lengths allow, and the pool ends with a page
                # of a request.
                block_table=inputs.block_table[:, : max(-(-max(lens) // PAGE), 257)],
            )
        )
        rows = inputs.q.shape[0]
        results = memory.copy(
            (
                torch.empty((rows, TOPK), dtype=torch.int32, device=DEVICE),
                torch.empty((rows,), dtype=torch.int32, device=DEVICE),
            )
        )
        _check(inputs, scores, *_select(inputs, words, results))


def test_pages_behind_two_gibibytes(words):
    """Byte offsets into the pool pass 2**31."""
    scores = _scores("distinct", 4, [20_000])
    near = _inputs(scores)
    pages = near.index_k_cache.shape[0]
    first = 2**31 // PAGE_BYTES + 1
    pool = torch.empty((first + pages, PAGE_BYTES), dtype=torch.uint8, device=DEVICE)
    pool[first:] = near.index_k_cache
    used = -(-20_000 // PAGE)
    table = near.block_table.clone()
    table[:, :used] += first
    far = dataclasses.replace(near, block_table=table, index_k_cache=pool)
    _check(far, scores, *_select(far, words))


def test_lengths_and_table_widths_do_not_recompile(words):
    """Only the number of requests and of a request's rows select a kernel."""
    inputs = _inputs(_scores("distinct", 4, [30_000]))
    _select(inputs, words)
    with assert_no_triton_compile(index_topk.gluon_glm5_index_topk_gfx950):
        for n, width in ((30_001, 8192), (77, 8192), (2_500, 257), (100_000, 1_563)):
            scores = _scores("distinct", 4, [n])
            inputs = _inputs(scores)
            table = inputs.block_table[:, :width].contiguous()
            inputs = dataclasses.replace(inputs, block_table=table)
            _check(inputs, scores, *_select(inputs, words))


@pytest.mark.parametrize("slot_order", ["selection", "sorted"])
@pytest.mark.parametrize("reqs,chain", [(1, 4), (2, 6), (1, 8), (3, 4)])
def test_the_decode_leaf_serves_every_shape(reqs, chain, slot_order):
    """The one launch where it fits, else the regular path."""
    inputs = _random_inputs(chain, [30_000, 1_500, 80_000, 5_000][:reqs], seed=6)
    out, count = _regular(
        inputs,
        index_topk.launch_dsa_decode_topk_gfx950,
        slot_order=slot_order,
        warm_variants=False,
    )
    want, want_count = _regular(inputs, slot_order=slot_order)
    assert torch.equal(count, want_count)
    if slot_order == "selection":
        out, want = out.sort(-1).values, want.sort(-1).values
    assert torch.equal(out, want)


def test_a_cache_that_ends_inside_a_page_is_refused():
    """As by the regular path: a key's scale lies at the end of its page, so
    the last keys of such a cache would read other bytes."""
    keys = 32 * PAGE + 1
    inputs = _random_inputs(4, [keys], seed=9)
    cache = torch.zeros((keys, DIM + 4), dtype=torch.uint8, device=DEVICE)
    table = torch.arange(WIDTH, dtype=torch.int32, device=DEVICE)[None] % 33
    inputs = dataclasses.replace(inputs, block_table=table, index_k_cache=cache)
    with pytest.raises(ValueError, match="index_k_cache"):
        _regular(inputs, index_topk.launch_dsa_decode_topk_gfx950, warm_variants=False)


def _behind(inputs: Inputs, prefills: int, width: int) -> Inputs:
    """``inputs`` as the decode requests of a batch that starts with
    ``prefills`` others, whose block tables are ``width`` pages wide."""

    def slice_of_batch(rows: torch.Tensor) -> torch.Tensor:
        others = torch.full((prefills, *rows.shape[1:]), 7).to(rows)
        return torch.cat((others, rows))[prefills:]

    return dataclasses.replace(
        inputs,
        seq_lens=slice_of_batch(inputs.seq_lens),
        block_table=slice_of_batch(inputs.block_table[:, :width]),
    )


@pytest.mark.parametrize("warm_chain, chain", [(1, 1), (6, 6), (6, 1), (8, 1)])
def test_warmup_compiles_every_batch_of_the_one_launch(warm_chain, chain):
    """A server warms up with one batch size. Later it may decode fewer
    requests, also behind the prefills of a mixed batch, and a draft selects
    for one row a request after a prompt, whether or not the one launch serves
    the target's rows."""
    kernel = index_topk.gluon_glm5_index_topk_gfx950
    leaf = partial(
        dsa_gluon.gluon_dsa_decode_topk_standard_gfx950, logits_dtype=torch.float32
    )
    kernel.device_caches.clear()
    warm = _random_inputs(warm_chain, [9_000] * (index_topk.MAX_REQS + 1), seed=1)
    with kernel_warmup(enabled=True):
        _regular(warm, leaf)
    with assert_no_triton_compile(kernel):
        for lens in ([30_000], [1_500, 40_000]):
            for prefills in (0, 1, 3):
                inputs = _random_inputs(chain, lens, seed=2)
                inputs = _behind(inputs, prefills, 1_563)
                out, count = _regular(inputs, leaf)
                want, want_count = _regular(inputs)
                assert torch.equal(count, want_count)
                assert torch.equal(out.sort(-1).values, want.sort(-1).values)


def _check_words_placement() -> None:
    import tokenspeed_kernel.workspace as workspace
    from amd.gfx950.ops.attention.test_dsa_topk_workspace_memory_gfx950 import (
        _ordinary_bytes,
        _pool_of,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import sparse_mla

    words_pool, inputs_pool = torch.cuda.MemPool(), torch.cuda.MemPool()
    workspace.set_zeroed_state_region(lambda: torch.cuda.use_mem_pool(words_pool))
    # Forwards the region to the kernels.
    import tokenspeed_kernel.ops.attention.dsa  # noqa: F401

    with torch.cuda.use_mem_pool(inputs_pool):
        problems = [
            (
                _random_inputs(6, lens, seed=8),
                torch.empty((6 * len(lens), TOPK), dtype=torch.int32, device=DEVICE),
                torch.empty((6 * len(lens),), dtype=torch.int32, device=DEVICE),
            )
            for lens in ([50_000], [20_000, 70_000])
        ]
        graph = torch.cuda.CUDAGraph()

    def select(problem: int) -> torch.Tensor:
        inputs, out, lens_out = problems[problem]
        _regular(
            inputs,
            index_topk.launch_dsa_decode_topk_gfx950,
            out=out,
            lens_out=lens_out,
            warm_variants=False,
        )
        return out

    # As the runtime captures: warm the capture stream, then capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        select(0)
        with workspace.capture_session(graph), torch.cuda.graph(graph, stream=stream):
            select(0)
    torch.cuda.current_stream().wait_stream(stream)
    expected = select(0).cpu()
    late = None
    for _ in range(3):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        # What a release leaves mapped: nothing outside of the regions.
        assert _ordinary_bytes() == 0
        for on in (torch.cuda.current_stream(), stream):
            with torch.cuda.stream(on):
                (words,) = sparse_mla._persistent_topk_workspace(
                    1, DEVICE, index_topk._allocate_words
                )
            assert _pool_of(words) == words_pool.id
            assert not words.any()
        assert torch.equal(select(0).cpu(), expected)
        problems[0][1].zero_()
        graph.replay()
        assert torch.equal(problems[0][1].cpu(), expected)
        # Another shape, first launched after a release, shares the words.
        if late is None:
            late = select(1).cpu()
        assert torch.equal(select(1).cpu(), late)


def test_hand_off_words_stay_in_the_state_region() -> None:
    # A fresh process, so no earlier test's allocations are counted.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; "
            "sys.path[:0] = ['.', 'amd', 'amd/gfx950/ops/monokernel']; "
            "from amd.gfx950.ops.monokernel.test_glm5_index_topk_gfx950 "
            "import _check_words_placement; "
            "_check_words_placement()",
        ],
        cwd=Path(__file__).resolve().parents[4],
        check=True,
        timeout=600,
    )
