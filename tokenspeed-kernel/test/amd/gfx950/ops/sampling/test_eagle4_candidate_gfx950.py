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

"""Gluon EAGLE-4 candidate head selections on GFX950, through the sampling
family ops: the vocab shard top-k and the tail after the candidate
all-gather."""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the Gluon EAGLE-4 candidate tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.sampling import (  # noqa: E402
    eagle4_candidate_tail,
    eagle4_shard_topk,
)
from tokenspeed_kernel_amd.ops.gfx950.sampling import (  # noqa: E402
    eagle4_candidate as gluon_impl,
)


def _scores(rows: int, cols: int, levels: int, seed: int, device: str) -> torch.Tensor:
    """bf16 scores with many ties (``levels`` distinct values)."""
    gen = torch.Generator().manual_seed(seed)
    values = torch.randint(0, levels, (rows, cols), generator=gen).float() / levels
    return values.to(device, torch.bfloat16)


def _select_reference(values: torch.Tensor, k: int) -> torch.Tensor:
    """Positions of each row's ``k`` largest values in CUDA ``torch.topk(...,
    sorted=False)`` order: those above the k-th largest by position, then the
    first k-th largest ties by position."""
    cols = values.shape[-1]
    kth = torch.topk(values, k, dim=-1).values[:, -1:]
    gt, eq = values > kth, values == kth
    take = gt | (eq & (eq.cumsum(-1) <= k - gt.sum(-1, keepdim=True)))
    pos = torch.arange(cols, device=values.device).expand_as(values)
    order = torch.where(take, torch.where(gt, pos, cols + pos), 3 * cols)
    return order.sort(-1).indices[:, :k]


# Shard vocabs of a 248320 vocab at TP 8, 4 and 1, and a ragged small one.
@pytest.mark.parametrize("cols", [31040, 62080, 248320, 5000])
@pytest.mark.parametrize("levels", [64, 60000])
def test_shard_topk_matches_reference(cols: int, levels: int, device: str) -> None:
    rows = 7
    scores = _scores(rows, cols, levels, cols + levels, device)
    ids = torch.empty((rows, 128), dtype=torch.int64, device=device)
    eagle4_shard_topk(scores, 128, 1000, ids)
    expected = _select_reference(scores.float(), 128) + 1000
    torch.testing.assert_close(ids, expected, rtol=0, atol=0)


# Every candidate count and column count (each pair compiles its own merge),
# with the largest pool (K 256 over the full vocab) kept.
@pytest.mark.parametrize(
    ("k", "cols"),
    [(1, 248320), (1, 4097), (32, 4097), (32, 300), (256, 300), (256, 248320)],
)
def test_shard_topk_matches_reference_over_k(k: int, cols: int, device: str) -> None:
    """Other candidate counts, a split boundary one column wide, and a
    single split; few levels put the k-th largest's ties in many splits."""
    rows = 5
    scores = _scores(rows, cols, 16, cols + k, device)
    ids = torch.empty((rows, k), dtype=torch.int64, device=device)
    eagle4_shard_topk(scores, k, 7, ids)
    expected = _select_reference(scores.float(), k) + 7
    torch.testing.assert_close(ids, expected, rtol=0, atol=0)


# A last split of 2 to k - 1 columns, two to many splits.
@pytest.mark.parametrize(("k", "cols"), [(32, 4098), (32, 4127), (256, 12488)])
def test_shard_topk_keeps_a_short_last_split_in_column_order(
    k: int, cols: int, device: str
) -> None:
    """A last split with fewer than k columns, all above the row's k-th
    largest and their minimum first, keeps them by column."""
    rows = 3
    scores = _scores(rows, cols, 16, cols + k, device) / 2
    tail = cols - (cols - 1) // 4096 * 4096
    scores[:, -tail:] = torch.arange(tail, device=device).to(scores) + 1
    ids = torch.empty((rows, k), dtype=torch.int64, device=device)
    eagle4_shard_topk(scores, k, 7, ids)
    expected = _select_reference(scores.float(), k) + 7
    torch.testing.assert_close(ids, expected, rtol=0, atol=0)


def _key_reference(scores: torch.Tensor, k: int) -> torch.Tensor:
    """``_select_reference`` on torch.topk's order of bf16 values: NaN above
    +inf, -0.0 below +0.0."""
    bits = scores.view(torch.int16).int() & 0xFFFF
    key = torch.where(bits >= 0x8000, bits ^ 0xFFFF, bits ^ 0x8000)
    key = torch.where(scores.isnan(), 0xFFFF, key)
    return _select_reference(key.float(), k)


def test_shard_topk_orders_negatives_nan_and_infinities(device: str) -> None:
    """Negative scores with NaN, +-inf and signed zeros: a few NaN and +inf
    on top, -inf ties as the k-th largest, more NaN than k, -0.0 as the k-th
    largest below +0.0, and fewer NaN than k but more NaN and +inf than k
    (every NaN kept above +inf)."""
    rows, cols, k = 5, 62080, 128
    gen = torch.Generator().manual_seed(3985)
    scores = -(torch.randint(1, 17, (rows, cols), generator=gen).float() / 16)

    def spots(n: int) -> torch.Tensor:
        return torch.randperm(cols, generator=gen)[:n]

    scores[0, spots(20)] = float("nan")
    scores[0, spots(30)] = float("inf")
    scores[0, spots(500)] = float("-inf")
    keep = spots(40)
    finite = scores[1, keep].clone()
    scores[1] = float("-inf")
    scores[1, keep] = finite
    scores[2, spots(300)] = float("nan")
    scores[3, spots(100)] = 0.0
    scores[3, spots(100)] = -0.0
    both = spots(200)
    scores[4, both[:100]] = float("nan")
    scores[4, both[100:]] = float("inf")
    scores = scores.to(device, torch.bfloat16)
    ids = torch.empty((rows, k), dtype=torch.int64, device=device)
    eagle4_shard_topk(scores, k, 11, ids)
    torch.testing.assert_close(ids, _key_reference(scores, k) + 11, rtol=0, atol=0)
    assert int(scores[4, ids[4] - 11].isnan().sum()) == 100
    # The kept values are torch.topk's.
    kept = scores.gather(1, ids - 11).float().sort(-1, descending=True).values
    expected = torch.topk(scores.float(), k, dim=-1).values
    torch.testing.assert_close(kept, expected, rtol=0, atol=0, equal_nan=True)


def test_shard_topk_writes_strided_rows_and_compiles_once(device: str) -> None:
    """Ids land in a row-strided view, and the row count never compiles."""
    scores = _scores(64, 62080, 64, 3, device)
    packed = torch.zeros((64, 160), dtype=torch.int64, device=device)
    eagle4_shard_topk(scores, 128, 0, packed[:, 16:144])
    expected = _select_reference(scores.float(), 128)
    torch.testing.assert_close(packed[:, 16:144], expected, rtol=0, atol=0)
    assert not packed[:, :16].any() and not packed[:, 144:].any()
    with assert_no_triton_compile(
        gluon_impl.gluon_eagle4_shard_topk_local_gfx950,
        gluon_impl.gluon_eagle4_shard_topk_gfx950,
    ):
        for rows in (1, 3, 17, 32, 64):
            eagle4_shard_topk(scores[:rows], 128, 62080, packed[:rows, 16:144])


def _tail_problem(ranks: int, rows: int, nc: int, levels: int, seed: int, device: str):
    logits = _scores(ranks * rows, nc, levels, seed, device) * 8
    gen = torch.Generator().manual_seed(seed + 1)
    tokens = torch.randint(0, 248320, (ranks * rows, nc), generator=gen).to(device)
    return logits.view(ranks, rows, nc), tokens.view(ranks, rows, nc)


# Each pair of candidate count, rank count and top-k (every combination
# compiles its own tail), and the largest of all three; each with many ties
# and with few.
@pytest.mark.parametrize(
    ("nc", "ranks", "top_k"),
    [
        (32, 1, 0),
        (32, 2, 1),
        (32, 2, 8),
        (32, 4, 32),
        (128, 1, 1),
        (128, 2, 32),
        (128, 4, 0),
        (128, 4, 8),
        (256, 1, 8),
        (256, 1, 32),
        (256, 2, 0),
        (256, 4, 1),
        (256, 4, 32),
    ],
)
@pytest.mark.parametrize("levels", [16, 60000])
def test_candidate_tail_matches_reference(
    nc: int, ranks: int, top_k: int, levels: int, device: str
) -> None:
    rows = 6
    cand_logits, cand_tokens = _tail_problem(
        ranks, rows, nc, levels, nc + top_k, device
    )
    logits = torch.empty((rows, nc), device=device)
    tokens = torch.empty((rows, nc), dtype=torch.int64, device=device)
    probs = torch.empty((rows, top_k), device=device) if top_k else None
    top_tokens = (
        torch.empty((rows, top_k), dtype=torch.int64, device=device) if top_k else None
    )
    eagle4_candidate_tail(
        cand_logits, cand_tokens, top_k, logits, tokens, probs, top_tokens
    )

    # The rank-concatenated [M, R * NC] view the all-gather along the last dim makes.
    pool_logits = cand_logits.permute(1, 0, 2).reshape(rows, ranks * nc)
    pool_tokens = cand_tokens.permute(1, 0, 2).reshape(rows, ranks * nc)
    if ranks > 1:
        picked = _select_reference(pool_logits.float(), nc)
        ref_logits = pool_logits.gather(-1, picked).float()
        ref_tokens = pool_tokens.gather(-1, picked)
        torch.testing.assert_close(tokens, ref_tokens, rtol=0, atol=0)
    else:
        ref_logits, ref_tokens = pool_logits.float(), pool_tokens
    torch.testing.assert_close(logits, ref_logits, rtol=0, atol=0)
    if top_k:
        # Tied probabilities in slot order.
        ref_probs, order = torch.softmax(ref_logits, -1).sort(
            dim=-1, descending=True, stable=True
        )
        torch.testing.assert_close(probs, ref_probs[:, :top_k], rtol=0, atol=0)
        torch.testing.assert_close(
            top_tokens, ref_tokens.gather(-1, order[:, :top_k]), rtol=0, atol=0
        )


def test_candidate_tail_takes_strided_views_and_compiles_once(device: str) -> None:
    """The tail reads rank blocks of a packed all-gather buffer in place, and
    neither the row count nor the strides compile."""
    ranks, nc, top_k = 2, 128, 8
    # [R, M, 2 * NC]: logits in the first NC columns, as a packed exchange.
    packed, cand_tokens = _tail_problem(ranks, 64, 2 * nc, 60000, 9, device)
    cand_logits = packed[..., :nc]
    cand_tokens = cand_tokens[..., nc:]
    logits = torch.empty((64, nc), device=device)
    tokens = torch.empty((64, nc), dtype=torch.int64, device=device)
    probs = torch.empty((64, top_k), device=device)
    top_tokens = torch.empty((64, top_k), dtype=torch.int64, device=device)
    eagle4_candidate_tail(
        cand_logits, cand_tokens, top_k, logits, tokens, probs, top_tokens
    )
    picked = _select_reference(
        cand_logits.permute(1, 0, 2).reshape(64, ranks * nc).float(), nc
    )
    ref_tokens = cand_tokens.permute(1, 0, 2).reshape(64, ranks * nc).gather(-1, picked)
    torch.testing.assert_close(tokens, ref_tokens, rtol=0, atol=0)
    with assert_no_triton_compile(gluon_impl.gluon_eagle4_candidate_tail_gfx950):
        for rows in (1, 3, 17, 33):
            eagle4_candidate_tail(
                cand_logits[:, :rows],
                cand_tokens[:, :rows],
                top_k,
                logits[:rows],
                tokens[:rows],
                probs[:rows],
                top_tokens[:rows],
            )
        # A narrower packed exchange: other rank and row strides.
        narrow = packed[:, :32, : nc + 16].contiguous()[..., :nc]
        eagle4_candidate_tail(
            narrow,
            cand_tokens[:, :32],
            top_k,
            logits[:32],
            tokens[:32],
            probs[:32],
            top_tokens[:32],
        )
