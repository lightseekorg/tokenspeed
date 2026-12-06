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

"""The wide DSA top-k plan on gfx1250: prefill rows of 65536 or more scores,
as the history-gather prefill indexer selects them, compacting the first
pass's bucket."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna5

if not is_cdna5():
    pytest.skip(
        "AMD CDNA5 is required for the gfx1250 Gluon wide DSA top-k",
        allow_module_level=True,
    )

from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa import sparse_mla  # noqa: E402


def _bounded_rows(rows: int, columns: int, seed: int):
    """Non-negative scores like the indexer's ReLU sums, ragged row ranges,
    one row of every length class."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(rows, columns, device="cuda", generator=gen).abs() * 2.0
    starts = torch.randint(0, 4096, (rows,), device="cuda", generator=gen)
    lengths = torch.randint(
        columns // 2, columns - 4096, (rows,), device="cuda", generator=gen
    )
    lengths[0] = 1000
    lengths[1] = 2048
    ends = starts + lengths
    return logits, starts.to(torch.int32), ends.to(torch.int32)


def _reference_sets(logits, starts, ends, topk):
    """Each row's top-k columns, ties to the lowest columns, sorted."""
    sets = []
    for row in range(logits.shape[0]):
        begin, end = int(starts[row]), int(ends[row])
        values = logits[row, begin:end].double()
        # The stable descending sort keeps tied scores in column order.
        order = torch.sort(values, descending=True, stable=True).indices[:topk]
        sets.append(torch.sort(order + begin).values.to(torch.int32))
    return sets


def _launch(logits, starts, ends, topk, *, block_n, num_warps):
    rows = logits.shape[0]
    out = torch.full((rows, topk), -7, device="cuda", dtype=torch.int32)
    lens = torch.full((rows,), -7, device="cuda", dtype=torch.int32)
    replicas = sparse_mla._TOPK_HIST_REPLICAS
    sparse_mla._dsa_wave32_radix_topk_kernel[(rows,)](
        logits,
        ends,
        starts,
        ends,
        out,
        lens,
        logits.stride(0),
        out.stride(0),
        0,
        page_size=1,
        topk=topk,
        q_len_per_req=1,
        IS_DECODE=False,
        BLOCK_N=block_n,
        LOAD_ELEMS=block_n // (32 * num_warps),
        HIST_REPLICAS=replicas,
        SCAN_EMIT=True,
        COMPACT_CAP=sparse_mla._compact_cap(replicas),
        num_warps=num_warps,
        waves_per_eu=1,
    )
    return out, lens


@pytest.mark.parametrize("topk", [512, 2048])
@pytest.mark.parametrize("columns", [65536, 140000])
def test_wide_topk_selects_each_rows_largest_scores(topk, columns):
    logits, starts, ends = _bounded_rows(6, columns, seed=columns + topk)
    out, lens = sparse_mla.gluon_dsa_logical_topk_gfx1250(
        logits, starts, ends, topk=topk, out=None, lens_out=None
    )
    want = _reference_sets(logits, starts, ends, topk)
    for row in range(logits.shape[0]):
        count = min(int(ends[row] - starts[row]), topk)
        assert int(lens[row]) == count
        assert torch.equal(torch.sort(out[row, :count]).values, want[row])
        assert bool((out[row, count:] == -1).all())


def test_wide_topk_resolves_ties_to_the_lowest_columns():
    columns, topk = 70000, 2048
    logits = torch.zeros(3, columns, device="cuda")
    # 1500 clear winners, then 4000 scores tied at the threshold.
    logits[:, 100:1600] = 5.0
    logits[:, 20000:24000] = 3.0
    starts = torch.zeros(3, device="cuda", dtype=torch.int32)
    ends = torch.full((3,), columns, device="cuda", dtype=torch.int32)
    out, lens = sparse_mla.gluon_dsa_logical_topk_gfx1250(
        logits, starts, ends, topk=topk, out=None, lens_out=None
    )
    want = torch.cat(
        (
            torch.arange(100, 1600, device="cuda"),
            torch.arange(20000, 20000 + topk - 1500, device="cuda"),
        )
    ).to(torch.int32)
    for row in range(3):
        assert int(lens[row]) == topk
        assert torch.equal(torch.sort(out[row]).values, want)


def test_wide_topk_counts_every_bucket_when_the_sample_misleads():
    """The first pass counts only the buckets its sampled runs of keys place
    around the threshold; rows whose high scores the runs miss, or whose runs
    hold only the highest scores, still select exactly."""
    columns, topk = 100000, 2048
    gen = torch.Generator(device="cuda").manual_seed(11)
    logits = torch.rand(4, columns, device="cuda", generator=gen) * 0.1
    # Between the first two sampled runs, every top score.
    logits[0, 5000:30000] += 1.0
    # Low everywhere but in the runs.
    runs = int(sparse_mla._SAMPLE_RUNS)
    run = int(sparse_mla._SAMPLE_N)
    stride = ((columns - run) // (runs - 1)) & -4
    for index in range(runs):
        logits[1, index * stride : index * stride + run] += 5.0
    # Ties across the whole row.
    logits[2] = 1.0
    # Scores rising along the row, so each run sees one level.
    logits[3] = torch.arange(columns, device="cuda") / columns
    starts = torch.zeros(4, device="cuda", dtype=torch.int32)
    ends = torch.full((4,), columns, device="cuda", dtype=torch.int32)
    out, lens = sparse_mla.gluon_dsa_logical_topk_gfx1250(
        logits, starts, ends, topk=topk, out=None, lens_out=None
    )
    want = _reference_sets(logits, starts, ends, topk)
    for row in range(4):
        assert int(lens[row]) == topk
        assert torch.equal(torch.sort(out[row]).values, want[row])
    sixteen, _ = _launch(logits, starts, ends, topk, block_n=4096, num_warps=16)
    assert torch.equal(out, sixteen)


@pytest.mark.parametrize("topk", [512, 1024, 2048])
def test_wide_topk_keeps_the_sixteen_warp_selection_order(topk):
    """The wide plan's warps, tiles and sampled first pass change neither the
    selection nor the order it is written in."""
    logits, starts, ends = _bounded_rows(5, 131072, seed=topk)
    out, lens = sparse_mla.gluon_dsa_logical_topk_gfx1250(
        logits, starts, ends, topk=topk, out=None, lens_out=None
    )
    sixteen, sixteen_lens = _launch(
        logits, starts, ends, topk, block_n=4096, num_warps=16
    )
    assert torch.equal(lens, sixteen_lens)
    assert torch.equal(out, sixteen)
