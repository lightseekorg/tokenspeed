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

"""Vocab-parallel top-k: the shard selection and the post-gather merge."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.sampling import (
    torch_vocab_shard_topk,
    torch_vocab_topk_merge,
)
from tokenspeed_kernel.ops.sampling import (
    vocab_shard_topk,
    vocab_topk_merge,
)
from tokenspeed_kernel.ops.sampling.triton.vocab_topk import (
    _vocab_shard_topk_kernel,
    _vocab_topk_merge_kernel,
)
from utils import assert_no_triton_compile

# One TP8 shard of a 202048-token vocabulary, and rank 3's first id.
_SHARD = 25256
_VOCAB_START = 3 * _SHARD


def _logits(
    rows: int,
    seed: int,
    device: str,
    levels: int | None,
    columns: int,
    dtype=torch.bfloat16,
) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn(rows, columns, generator=gen) * 4
    if levels is not None:
        # Few distinct values: the k-th largest is tied across many columns.
        logits = torch.round(logits * levels / 4) / levels
    return logits.to(device, dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows", [7, 112])
def test_pairs_preserve_scores_and_global_ids(dtype, rows, device: str):
    logits = _logits(rows, 11, device, 2, _SHARD, dtype)
    out = torch.empty((rows, 32), device=device)
    expected = torch.empty_like(out)
    vocab_shard_topk(
        logits,
        16,
        0.125,
        _VOCAB_START,
        out,
        softcap=None,
        softcap_form=None,
        vocab_mask=None,
        values_out=None,
        halo_out=None,
    )
    torch_vocab_shard_topk(
        logits,
        16,
        0.125,
        _VOCAB_START,
        expected,
        softcap=None,
        softcap_form=None,
        vocab_mask=None,
        values_out=None,
        halo_out=None,
    )
    assert torch.equal(out, expected)


@pytest.mark.parametrize("levels", [None, 2])
# k, the logit scale and the dtype each select a compiled variant; every pair
# of their values is covered, and each variant runs with and without ties.
@pytest.mark.parametrize(
    "k,scale,dtype",
    [
        pytest.param(16, None, torch.bfloat16, id="16-None-bf16"),
        pytest.param(16, 0.1767766952966369, torch.float32, id="16-scaled-fp32"),
        pytest.param(10, None, torch.float32, id="10-None-fp32"),
        pytest.param(10, 0.1767766952966369, torch.bfloat16, id="10-scaled-bf16"),
    ],
)
def test_shard_topk_keeps_the_best_values_lowest_column_first(
    levels, scale, k, dtype, device: str
) -> None:
    """The shard's chunks select in parallel and merge; ties straddling the
    k-th slot (few distinct values) keep the lowest columns."""
    rows = 14
    logits = _logits(rows, 7, device, levels, _SHARD, dtype)
    out = torch.full((rows, 2 * k), -1.0, device=device)

    vocab_shard_topk(
        logits,
        k,
        scale,
        _VOCAB_START,
        out,
        softcap=None,
        softcap_form=None,
        vocab_mask=None,
        values_out=None,
        halo_out=None,
    )

    expected = torch.empty_like(out)
    torch_vocab_shard_topk(
        logits,
        k,
        scale,
        _VOCAB_START,
        expected,
        softcap=None,
        softcap_form=None,
        vocab_mask=None,
        values_out=None,
        halo_out=None,
    )
    assert torch.equal(out, expected)


@pytest.mark.parametrize("k", [16, 10, 1])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_skip_nan_keeps_the_best_numbers(dtype, k, device: str) -> None:
    """Two ranks' shards and their merge drop NaNs; a slot no number fills
    has id -1, and -inf and signed zeros stay candidates."""
    rows, ranks = 6, 2
    logits = _logits(rows, 3, device, 2, ranks * _SHARD, dtype)
    logits[0, ::2] = float("nan")
    logits[1, : _SHARD + 100] = float("nan")
    logits[2] = float("nan")
    logits[2, 5::4000] = float("-inf")
    logits[3] = float("nan")
    logits[4] = -logits[4].abs() - 1
    logits[4, 7::3000] = -0.0
    logits[4, 9::3000] = 0.0
    pairs = torch.empty((ranks, rows, 2 * k), device=device)
    expected_pairs = torch.empty_like(pairs)
    for select, out in (
        (vocab_shard_topk, pairs),
        (torch_vocab_shard_topk, expected_pairs),
    ):
        for rank in range(ranks):
            select(
                logits[:, rank * _SHARD : (rank + 1) * _SHARD],
                k,
                None,
                rank * _SHARD,
                out[rank],
                softcap=None,
                softcap_form=None,
                vocab_mask=None,
                values_out=None,
                halo_out=None,
                skip_nan=True,
            )
    torch.testing.assert_close(pairs, expected_pairs, rtol=0, atol=0, equal_nan=True)
    ids = torch.empty((rows, k), dtype=torch.int32, device=device)
    values = torch.empty((rows, k), device=device)
    expected_ids = torch.empty_like(ids)
    expected_values = torch.empty_like(values)
    vocab_topk_merge(pairs, k, None, ids, values, skip_nan=True)
    torch_vocab_topk_merge(
        expected_pairs, k, None, expected_ids, expected_values, skip_nan=True
    )
    assert torch.equal(ids, expected_ids)
    torch.testing.assert_close(values, expected_values, rtol=0, atol=0, equal_nan=True)
    assert ids[3].tolist() == [-1] * k
    assert ids[2, 0] == 5 and ids[4, 0] == 7


def test_merge_of_any_pairs_skips_nans_and_ties_signed_zeros(device: str) -> None:
    """Pairs no shard selection wrote: a NaN with a token id and a -0.0."""
    nan = float("nan")
    # [2 ranks, 3 rows, value and id].
    pairs = torch.tensor(
        [[[-0.0, 3], [nan, 4], [nan, 5]], [[0.0, 13], [-7.0, 14], [nan, 15]]],
        device=device,
    )
    for merge in (vocab_topk_merge, torch_vocab_topk_merge):
        ids = torch.empty((3, 1), dtype=torch.int32, device=device)
        values = torch.empty((3, 1), device=device)
        merge(pairs, 1, None, ids, values, skip_nan=True)
        assert ids.flatten().tolist() == [3, 14, -1]
        assert values[0] == 0 and values[1] == -7 and values[2].isnan()


@pytest.mark.parametrize("k", [128, 64])
@pytest.mark.parametrize("levels", [None, 2])
def test_shard_topk_splits_a_shard_wider_than_one_program(
    levels, k, device: str
) -> None:
    """A TP4 shard of the same vocabulary has more columns than one program's
    15-bit column key holds; its chunks key only their own columns."""
    rows, columns = 5, 2 * _SHARD
    logits = _logits(rows, 11, device, levels, columns)
    out = torch.full((rows, 2 * k), -1.0, device=device)

    vocab_shard_topk(
        logits,
        k,
        None,
        columns,
        out,
        softcap=None,
        softcap_form=None,
        vocab_mask=None,
        values_out=None,
        halo_out=None,
    )

    expected = torch.empty_like(out)
    torch_vocab_shard_topk(
        logits,
        k,
        None,
        columns,
        expected,
        softcap=None,
        softcap_form=None,
        vocab_mask=None,
        values_out=None,
        halo_out=None,
    )
    assert torch.equal(out, expected)


def test_shard_topk_handles_a_shard_narrower_than_its_block(device: str) -> None:
    # 1000 columns pad to a 1024-wide block; the padding never wins.
    logits = -torch.rand(3, 1000, device=device).to(torch.bfloat16) - 1
    out = torch.empty(3, 8, device=device)
    vocab_shard_topk(
        logits,
        4,
        None,
        0,
        out,
        softcap=None,
        softcap_form=None,
        vocab_mask=None,
        values_out=None,
        halo_out=None,
    )
    expected = torch.empty_like(out)
    torch_vocab_shard_topk(
        logits,
        4,
        None,
        0,
        expected,
        softcap=None,
        softcap_form=None,
        vocab_mask=None,
        values_out=None,
        halo_out=None,
    )
    assert torch.equal(out, expected)


@pytest.mark.parametrize("k", [16, 10])
@pytest.mark.parametrize("ranks", [1, 8])
@pytest.mark.parametrize("softcap", [None, 20.0])
def test_merge_sorts_every_rank_candidates_lowest_slot_first(
    ranks, softcap, k, device: str
) -> None:
    rows = 7
    gen = torch.Generator().manual_seed(ranks)
    # Rows of rank blocks side by side, as a column all-gather lands them;
    # bf16-rounded values tie across ranks.
    values = (torch.randn(rows, ranks, k, generator=gen) * 2).bfloat16().float()
    ids = torch.randint(0, 202048, (rows, ranks, k), generator=gen).float()
    gathered = torch.cat((values, ids), dim=-1).reshape(rows, ranks * 2 * k)
    gathered = gathered.to(device)
    pairs = gathered.view(rows, ranks, 2 * k).transpose(0, 1)
    ids_out = torch.empty(rows, k, dtype=torch.int64, device=device)
    values_out = torch.empty(rows, k, device=device)

    vocab_topk_merge(pairs, k, softcap, ids_out, values_out)

    expected_ids = torch.empty_like(ids_out)
    expected_values = torch.empty_like(values_out)
    torch_vocab_topk_merge(pairs, k, softcap, expected_ids, expected_values)
    assert torch.equal(ids_out, expected_ids)
    if softcap is None:
        assert torch.equal(values_out, expected_values)
    else:
        # Triton's softcap goes through sigmoid, torch's through tanh: a few
        # fp32 steps apart.
        torch.testing.assert_close(values_out, expected_values, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("skip_nan", [False, True])
def test_merge_takes_one_pair_row_for_every_rank_and_row(skip_nan, device: str) -> None:
    """An expanded view: the rank stride and the row stride are both zero."""
    pairs = torch.tensor([[[3.0, 7.0]]], device=device).expand(2, 3, 2)
    ids = torch.empty((3, 1), dtype=torch.int64, device=device)
    values = torch.empty((3, 1), device=device)
    vocab_topk_merge(pairs, 1, None, ids, values, skip_nan=skip_nan)
    assert ids.flatten().tolist() == [7, 7, 7]
    assert values.flatten().tolist() == [3.0, 3.0, 3.0]


def test_merge_reads_ranks_past_int32_element_offsets(device: str) -> None:
    """The second rank's pairs start 2**32 elements in, past int32 even though
    the stride in units of the row width fits. Only both ends are touched."""
    stride = 2**32
    if torch.cuda.mem_get_info()[0] < stride * 4 + 2**30:
        pytest.skip("needs 17 GiB of free device memory")
    storage = torch.empty(stride + 8, device=device)
    pairs = storage.as_strided((2, 2, 4), (stride, 4, 1))
    # Value, value, id, id: the second rank holds the best value of each row.
    pairs[0] = torch.tensor([[5.0, 1.0, 10, 11], [6.0, 2.0, 12, 13]], device=device)
    pairs[1] = torch.tensor([[7.0, 3.0, 20, 21], [8.0, 4.0, 22, 23]], device=device)
    ids = torch.empty((2, 2), dtype=torch.int64, device=device)
    values = torch.empty((2, 2), device=device)
    vocab_topk_merge(pairs, 2, None, ids, values)
    assert ids.tolist() == [[20, 10], [22, 12]]
    assert values.tolist() == [[7.0, 5.0], [8.0, 6.0]]


@pytest.mark.parametrize("k", [16, 1])
def test_row_counts_and_shard_offsets_never_recompile(k, device: str) -> None:
    logits = _logits(24, 1, device, None, _SHARD)
    out = torch.empty(24, 2 * k, device=device)
    landing = torch.randn(8 * 24, 2 * k, device=device)
    ids_out = torch.empty(24, k, dtype=torch.int64, device=device)
    values_out = torch.empty(24, k, device=device)

    def run(rows: int, start: int, scale: float, softcap: float) -> None:
        vocab_shard_topk(
            logits[:rows],
            k,
            scale,
            start,
            out[:rows],
            softcap=softcap,
            softcap_form="sigmoid",
            vocab_mask=None,
            values_out=None,
            halo_out=None,
        )
        # Rank blocks of ``rows`` rows, as a torch all-gather lands them, and
        # rows of 8 ranks' pairs, as a prepared one does.
        for pairs in (
            landing[: 8 * rows].view(8, rows, 2 * k),
            landing[: 8 * rows].view(rows, 8, 2 * k).transpose(0, 1),
        ):
            vocab_topk_merge(pairs, k, softcap, ids_out[:rows], values_out[:rows])

    # At k = 1 the strides of 1 and 8 rows differ in divisibility by 16.
    run(1, 7 * _SHARD, 0.5, 20.0)
    with assert_no_triton_compile(_vocab_shard_topk_kernel, _vocab_topk_merge_kernel):
        for rows, start in ((8, 0), (14, _SHARD), (24, 3 * _SHARD)):
            run(rows, start, 0.1767766952966369, 30.0)
