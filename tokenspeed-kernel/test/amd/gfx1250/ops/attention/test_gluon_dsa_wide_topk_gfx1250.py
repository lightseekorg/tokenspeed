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


def _structured_rows(columns: int) -> torch.Tensor:
    """Rows shaped like causal index scores: raised local context, raised
    sinks, a rising trend, raised interior spans, all ties, a strictly rising
    row, and one whose sampled runs alone hold the high scores."""
    gen = torch.Generator(device="cuda").manual_seed(11)
    logits = torch.rand(7, columns, device="cuda", generator=gen) * 0.1
    logits[0, -2048:] += 1.0
    logits[1, :64] += 1.0
    logits[2] += torch.arange(columns, device="cuda") / columns * 0.2
    for at, width in ((20000, 4096), (50000, 8192), (80000, 16384)):
        logits[3, at : at + width] += 0.5
    logits[4] = 1.0
    logits[5] = torch.arange(columns, device="cuda") / columns
    head, tail = int(sparse_mla._SAMPLE_HEAD), int(sparse_mla._SAMPLE_TAIL)
    runs, run = int(sparse_mla._SAMPLE_RUNS), int(sparse_mla._SAMPLE_RUN)
    spacing = (columns - head - tail) // runs
    for index in range(runs):
        start = (head + index * spacing + (spacing - run) // 2) & -4
        logits[6, start : start + run] += 5.0
    return logits


def test_wide_topk_selects_structured_rows_exactly():
    """The first pass counts only the buckets above a sampled reach; rows
    whose structure skews the sample, up to one that makes the count fall
    short of topk and recount every bucket, still select exactly."""
    columns, topk = 140000, 2048
    logits = _structured_rows(columns)
    rows = logits.shape[0]
    starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
    ends = torch.full((rows,), columns, device="cuda", dtype=torch.int32)
    out, lens = sparse_mla.gluon_dsa_logical_topk_gfx1250(
        logits, starts, ends, topk=topk, out=None, lens_out=None
    )
    want = _reference_sets(logits, starts, ends, topk)
    for row in range(rows):
        assert int(lens[row]) == topk
        assert torch.equal(torch.sort(out[row]).values, want[row])
    sixteen, _ = _launch(logits, starts, ends, topk, block_n=4096, num_warps=16)
    assert torch.equal(out, sixteen)


def _wide_bucket_rows(columns: int, bucket_keys: int, exact_tail: bool, seed: int):
    """1500 winners, ``bucket_keys`` keys in one first-pass bucket and, with
    ``exact_tail``, 548 more just above them in that bucket: the second pass's
    top bucket then holds exactly the keys still needed. Shuffled columns."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.rand(3, columns, device="cuda", generator=gen) * 0.1
    for row in range(3):
        perm = torch.randperm(columns, device="cuda", generator=gen)
        logits[row, perm[:1500]] = 5.0
        logits[row, perm[1500 : 1500 + bucket_keys]] = 3.0 + 0.1 * torch.rand(
            bucket_keys, device="cuda", generator=gen
        )
        if exact_tail:
            base = torch.tensor(3.2).view(torch.int32)
            bits = base + torch.randint(0, 200, (548,), device="cuda", generator=gen)
            logits[row, perm[1500 + bucket_keys : 2048 + bucket_keys]] = bits.to(
                torch.int32
            ).view(torch.float32)
    return logits


@pytest.mark.parametrize("global_stores", [False, True])
@pytest.mark.parametrize("segments", [2, 3, 8])
def test_split_wide_topk_keeps_the_one_program_selection_order(segments, global_stores):
    """Splitting rows over programs keeps the selection and its order, whether
    the first-pass bucket is compacted (up to 4096 keys), merged back into the
    streamed order (up to the list's 16384), or finished on one program (an
    all-ties row, a row whose sample falls short of topk)."""
    cases = [_bounded_rows(6, 140000, seed=segments)]
    ties = torch.zeros(3, 70000, device="cuda")
    ties[:, 100:1600] = 5.0
    ties[:, 20000:24000] = 3.0
    cases.append((ties, *_full_rows(ties)))
    structured = _structured_rows(140000)
    cases.append((structured, *_full_rows(structured)))
    for bucket_keys, exact_tail in ((8000, False), (8000, True), (3000, True)):
        logits = _wide_bucket_rows(150000, bucket_keys, exact_tail, bucket_keys)
        cases.append((logits, *_full_rows(logits)))
    for logits, starts, ends in cases:
        for topk in (512, 2048):
            want, want_lens = _launch(
                logits, starts, ends, topk, block_n=4096, num_warps=16
            )
            out = torch.full_like(want, -7)
            lens = torch.full_like(want_lens, -7)
            sparse_mla._dsa_wide_split_topk(
                logits,
                starts,
                ends,
                topk=topk,
                out=out,
                lens_out=lens,
                segments=segments,
                global_stores=global_stores,
            )
            assert torch.equal(lens, want_lens)
            assert torch.equal(out, want)


def _full_rows(logits: torch.Tensor):
    rows, columns = logits.shape
    starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
    ends = torch.full((rows,), columns, device="cuda", dtype=torch.int32)
    return starts, ends


def test_wide_topk_compaction_tiles_keep_the_split_order():
    """The compaction sweep's tiles load a tile ahead in pairs: even and odd
    tile counts, with and without a partial last tile, select and order as
    the split plan's sweeps do."""
    tile = sparse_mla._TOPK_COMPACT_BLOCK_N
    lengths = (8 * tile, 9 * tile, 9 * tile + 100, 8 * tile + tile - 1, 11 * tile + 1)
    columns = max(lengths) + 64
    gen = torch.Generator(device="cuda").manual_seed(23)
    logits = torch.randn(len(lengths), columns, device="cuda", generator=gen).abs()
    starts = torch.tensor([0, 7, 64, 0, 3], device="cuda", dtype=torch.int32)
    ends = starts + torch.tensor(lengths, device="cuda", dtype=torch.int32)
    for topk in (512, 2048):
        out, lens = sparse_mla.gluon_dsa_logical_topk_gfx1250(
            logits, starts, ends, topk=topk, out=None, lens_out=None
        )
        split = torch.full_like(out, -7)
        split_lens = torch.full_like(lens, -7)
        sparse_mla._dsa_wide_split_topk(
            logits,
            starts,
            ends,
            topk=topk,
            out=split,
            lens_out=split_lens,
            segments=2,
            global_stores=True,
        )
        assert torch.equal(lens, split_lens)
        assert torch.equal(out, split)
        want = _reference_sets(logits, starts, ends, topk)
        for row in range(len(lengths)):
            assert torch.equal(torch.sort(out[row]).values, want[row])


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
