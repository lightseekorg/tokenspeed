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

"""GFX950 DCP selection: the row-bounded logical top-k over owned rows of a
table-wide buffer, the merge of every rank's candidates, and each rank's owned
share of the merged selection."""

from __future__ import annotations

import itertools

import pytest
import torch
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD GFX950 is required for the Gluon DCP top-k", allow_module_level=True
    )

from tokenspeed_kernel.ops.attention.dsa import (  # isort: skip
    dsa_merge_candidates,
    dsa_select_owned_candidates,
    dsa_select_owned_candidates_supported,
)
from tokenspeed_kernel.ops.attention.dsa._triton.index_candidates import (  # isort: skip
    _gather_candidates,
    gather_index_candidates,
)
from tokenspeed_kernel.ops.attention.dsa._triton.candidate_exchange import (  # isort: skip
    pack_index_candidates,
    rank_major_scores,
    select_through_threshold,
)
from tokenspeed_kernel.ops.attention.dsa.triton import (  # isort: skip
    local_topk_to_global_slots,
)
from tokenspeed_kernel.ops.kvcache.triton_cache_placement import (  # isort: skip
    compact_owned_slots,
    virtual_slots_to_local,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.candidate_merge import (  # isort: skip
    gluon_dsa_merge_candidates_gfx950,
    launch_gluon_dsa_merge_candidates_gfx950,
    merge_candidates_supported,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.owned_selection import (  # isort: skip
    _select_owned_from_gathered_kernel,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (  # isort: skip
    sparse_mla,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (  # isort: skip
    gluon_dsa_row_bounded_candidates_gfx950,
    gluon_dsa_row_bounded_logical_topk_gfx950,
)


def _assert_row_topk(logits, offsets, counts, lengths, row, topk):
    """Row ``row`` selects ``min(topk, length)`` distinct columns of its
    prefix holding its largest scores, then ``-1``."""
    count = int(counts[row])
    length = int(lengths[row])
    assert count == min(topk, length)
    assert (offsets[row, count:] == -1).all()
    mine = offsets[row, :count].long()
    assert bool(((mine >= 0) & (mine < length)).all())
    assert len(set(mine.tolist())) == count
    assert torch.equal(
        logits[row, mine].sort().values,
        logits[row, :length].topk(count).values.sort().values,
    )


@pytest.mark.parametrize(
    "topk,width",
    [
        (512, 1 << 20),
        (2048, 1 << 20),
        # Narrower than the top-k: the sort path.
        (512, 256),
    ],
)
def test_row_bounded_topk_selects_each_rows_largest_owned_scores(topk, width):
    # Owned rows a fraction of a max-model-len-wide buffer whose unwritten
    # tail holds larger values than any owned score; without starts every
    # row begins at column zero.
    rows = 64
    generator = torch.Generator(device="cuda").manual_seed(rows + topk)
    logits = torch.rand((rows, width), device="cuda", generator=generator)
    lengths = torch.randint(
        topk // 2, 4 * topk, (rows,), device="cuda", generator=generator
    ).int()
    lengths[0] = 0
    lengths[1] = topk - 3
    lengths[2] = 70000
    lengths %= width + 1
    for row in range(rows):
        logits[row, int(lengths[row]) :] += 2.0

    offsets, counts = gluon_dsa_row_bounded_logical_topk_gfx950(
        logits, None, lengths, topk=topk
    )

    for row in range(rows):
        _assert_row_topk(logits, offsets, counts, lengths, row, topk)


@pytest.mark.parametrize("topk", [512, 2048])
def test_row_bounded_topk_ascends_whatever_the_arrival_order(topk, monkeypatch):
    # The selection stores a row's columns as its waves arrive. Shuffle them
    # after the launch: the result must stay the same, also where many scores
    # tie at the cutoff.
    rows, width = 64, 1 << 20
    generator = torch.Generator(device="cuda").manual_seed(topk)
    logits = torch.randint(0, 997, (rows, width), device="cuda", generator=generator)
    logits = logits.float()
    lengths = torch.randint(
        topk // 2, 40 * topk, (rows,), device="cuda", generator=generator
    ).int()
    lengths[:4] = torch.tensor([0, topk - 3, topk, 300000])
    select = sparse_mla._dsa_oneblock_topk_indices

    def shuffled(*args, **kwargs):
        out, counts = select(*args, **kwargs)
        for row, count in enumerate(counts.tolist()):
            out[row, :count] = out[row, torch.randperm(count, device="cuda")]
        return out, counts

    def ascending():
        return gluon_dsa_row_bounded_logical_topk_gfx950(
            logits, None, lengths, topk=topk, ascending=True
        )

    want, want_counts = ascending()
    monkeypatch.setattr(sparse_mla, "_dsa_oneblock_topk_indices", shuffled)
    for _ in range(3):
        offsets, counts = ascending()
        assert torch.equal(offsets, want) and torch.equal(counts, want_counts)
    for row in range(rows):
        _assert_row_topk(logits, want, want_counts, lengths, row, topk)
        picked = want[row, : int(want_counts[row])]
        assert (picked[1:] > picked[:-1]).all(), f"row {row}"


def test_row_bounded_topk_refuses_to_sort_rows_with_a_start():
    # The sort and the tie order count columns from zero.
    logits = torch.zeros((1, 4096), device="cuda")
    bounds = torch.tensor([1000, 4096], device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="rows from column 0"):
        gluon_dsa_row_bounded_logical_topk_gfx950(
            logits, bounds[:1], bounds[1:], topk=512, ascending=True
        )


def test_row_bounded_topk_reads_rows_past_int32_offsets():
    # A max-model-len-wide buffer whose last rows start past 2**31 logits;
    # the rows before them are empty and never read.
    rows, width, topk, tail = 2112, 1 << 20, 2048, 4
    generator = torch.Generator(device="cuda").manual_seed(31)
    logits = torch.empty((rows, width), device="cuda")
    logits[-tail:] = torch.rand((tail, width), device="cuda", generator=generator)
    lengths = torch.zeros((rows,), device="cuda", dtype=torch.int32)
    lengths[-tail:] = torch.tensor([topk - 3, 70000, 300000, width])
    starts = torch.zeros_like(lengths)
    assert (rows - tail) * logits.stride(0) > 2**31

    offsets, counts = gluon_dsa_row_bounded_logical_topk_gfx950(
        logits, starts, lengths, topk=topk
    )

    assert (counts[:-tail] == 0).all()
    for row in range(rows - tail, rows):
        _assert_row_topk(logits, offsets, counts, lengths, row, topk)


@pytest.mark.parametrize("ascending", [False, True])
@pytest.mark.parametrize("warm_width", [2048, 8192])
def test_row_bounded_topk_warmup_covers_every_row_count_and_width(
    warm_width, ascending
):
    # Rows no wider than the top-k take another kernel than wider ones.
    topk = 2048
    cus = torch.cuda.get_device_properties(0).multi_processor_count

    def run(shape, warm_variants=False):
        rows, width = shape
        gluon_dsa_row_bounded_logical_topk_gfx950(
            torch.zeros((rows, width), device="cuda"),
            None,
            torch.full((rows,), width, device="cuda", dtype=torch.int32),
            topk=topk,
            ascending=ascending,
            warm_variants=warm_variants,
        )

    assert_warmup_covers(
        (
            sparse_mla._dsa_trivial_topk_kernel,
            sparse_mla._dsa_oneblock_manual_radix_topk_kernel,
        )
        + ((sparse_mla._dsa_sort_topk_kernel,) if ascending else ()),
        lambda: run((1, warm_width), warm_variants=True),
        run,
        itertools.product((1, cus, cus + 1), (2048, 8192)),
    )


def test_row_bounded_topk_captures_no_scratch_over_a_table_wide_buffer():
    # KVP decode's owned scores keep the page table's width (max_model_len
    # columns), and every captured batch size holds what its graph allocates:
    # a selection sized by that width (two-kernel scratch: about 0.5 GB at 48
    # rows of 1M columns) would grow the decode graphs per captured size.
    rows, width, topk = 48, 1 << 20, 2048
    generator = torch.Generator(device="cuda").manual_seed(5)
    logits = torch.rand((rows, width), device="cuda", generator=generator)
    lengths = torch.randint(
        topk // 2, 40000, (rows,), device="cuda", generator=generator
    ).int()
    out = torch.empty((rows, topk), device="cuda", dtype=torch.int32)
    counts = torch.empty((rows,), device="cuda", dtype=torch.int32)

    def select():
        gluon_dsa_row_bounded_logical_topk_gfx950(
            logits, None, lengths, topk=topk, out=out, lens_out=counts
        )

    select()
    torch.cuda.synchronize()
    want = out.clone(), counts.clone()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(graph, stream=stream):
        select()
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() == base
    out.fill_(-7)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(counts, want[1])
    for row in range(rows):
        _assert_row_topk(logits, out, counts, lengths, row, topk)


def _owned_candidate_rows(rows, width, topk, page_size, seed):
    """Owned scores of a table-wide buffer (rows of every length up to past
    the top-k, larger values past each row's length) and each row's logical
    pages, as KVP decode's compact owned pages give them."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.rand((rows, width), device="cuda", generator=generator)
    lengths = torch.randint(
        topk // 2, 4 * topk, (rows,), device="cuda", generator=generator
    ).int()
    lengths[0] = 0
    # Fewer live scores than the top-k, one short of a page boundary.
    lengths[1] = topk - 3
    lengths[2] = topk
    lengths[3] = topk
    for row in range(rows):
        logits[row, int(lengths[row]) :] += 2.0
    # A dead score among a row's selected columns is no candidate.
    logits[3, 5] = -torch.inf
    pages = torch.stack(
        [
            torch.randperm(1 << 16, device="cuda", generator=generator)[
                : width // page_size
            ]
            for _ in range(rows)
        ]
    ).int()
    return logits, lengths, pages


@pytest.mark.parametrize("rows", [1, 6, 48])
def test_row_bounded_candidates_are_the_gathered_selection(rows):
    # One launch gives what the selection's offsets give through the
    # candidate gather: the same positions with the same scores, -1 and
    # -inf past the selection.
    topk, width, page_size = 2048, 16384, 64
    logits, lengths, pages = _owned_candidate_rows(
        max(rows, 4), width, topk, page_size, seed=rows
    )
    logits, lengths, pages = logits[:rows], lengths[:rows], pages[:rows]
    offsets, _ = gluon_dsa_row_bounded_logical_topk_gfx950(
        logits, None, lengths, topk=topk
    )
    want_positions, want_scores = gather_index_candidates(
        offsets,
        logits,
        pages,
        page_size,
        lengths=lengths,
        scores_out=torch.empty((rows, topk), device="cuda"),
    )
    scores_out = torch.full((rows, topk), 7.0, device="cuda")

    positions, scores = gluon_dsa_row_bounded_candidates_gfx950(
        logits, lengths, pages, page_size=page_size, topk=topk, scores_out=scores_out
    )

    assert scores is scores_out
    # Scores do not tie, so both pick the same set; the order within a row
    # is the selection's arrival order.
    got, got_order = positions.sort(dim=1)
    want, want_order = want_positions.sort(dim=1)
    assert torch.equal(got, want)
    assert torch.equal(scores.gather(1, got_order), want_scores.gather(1, want_order))
    if rows > 3:
        assert int((positions[1] >= 0).sum()) == topk - 3
        assert int((positions[3] >= 0).sum()) == topk - 1


@pytest.mark.parametrize("width", [24576, 24579])
@pytest.mark.parametrize("packed", [False, True])
def test_row_bounded_candidates_refine_or_fall_back_in_a_graph(width, packed):
    # Both signs, exact prefix capacity and one past it, saturated tails,
    # and enough equal threshold keys to fill only part of the tie.
    topk, page_size, length = 2048, 64, 21293
    sizes = [topk, topk, topk + 1, 4096, 4096, 4096]
    scales = [1.0, -1.0, 1.0, 1e-6, -1e6, 1.0]
    rows = len(sizes)
    generator = torch.Generator(device="cuda").manual_seed(317)
    logits = torch.full((rows, width), torch.inf, device="cuda")
    for row, (size, scale) in enumerate(zip(sizes, scales)):
        # Only the low 16 bits distinguish the scores in the central bin.
        order = torch.randperm(length, device="cuda", generator=generator)
        logits[row, :length] = -torch.inf
        logits[row, order[:137]] = torch.inf
        low = torch.arange(size, device="cuda") // 4
        values = (1 + low * (2.0**-23)) * scale
        if row == rows - 1:
            values.fill_(0)
        logits[row, order[137 : 137 + size]] = values
    lengths = torch.full((rows,), length, device="cuda", dtype=torch.int32)
    pages = (
        torch.arange(
            (width + page_size - 1) // page_size, device="cuda", dtype=torch.int32
        )
        .expand(rows, -1)
        .contiguous()
    )
    scores_out = (
        None if packed else torch.empty((rows, topk + 7), device="cuda")[:, :topk]
    )

    def select():
        return gluon_dsa_row_bounded_candidates_gfx950(
            logits,
            lengths,
            pages,
            page_size=page_size,
            topk=topk,
            scores_out=scores_out,
        )

    select()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(graph, stream=stream):
        positions, scores = select()

    for _ in range(2):
        logits.copy_(logits.roll(1, dims=0))
        graph.replay()
        offsets = positions.long()
        assert ((offsets >= 0) & (offsets < length)).all()
        assert (offsets.sort(1).values.diff(dim=1) > 0).all()
        assert torch.equal(scores, logits.gather(1, offsets))
        assert torch.equal(
            scores.sort(1, descending=True).values,
            logits[:, :length].topk(topk, dim=1).values,
        )


def test_row_bounded_candidates_require_whole_vectors_for_rounded_loads():
    topk, page_size = 2048, 64

    def select(logits):
        rows, width = logits.shape
        pages = torch.arange(
            (width + page_size - 1) // page_size,
            device="cuda",
            dtype=torch.int32,
        ).expand(rows, -1)
        return gluon_dsa_row_bounded_candidates_gfx950(
            logits,
            torch.full((rows,), width, device="cuda", dtype=torch.int32),
            pages,
            page_size=page_size,
            topk=topk,
            scores_out=None,
        )

    # A singleton row may be contiguous with a larger, aligned stride,
    # yet its storage ends at the last scalar. Also test an unaligned
    # starting address with a whole number of 4-vectors.
    trimmed = torch.rand(8191, device="cuda").as_strided((1, 8191), (8192, 1))
    shifted = torch.rand(8193, device="cuda")[1:].view(1, 8192)
    for logits in (trimmed, shifted):
        assert logits.is_contiguous()
        offsets, scores = select(logits)
        assert torch.equal(scores, logits.gather(1, offsets.long()))
        assert torch.equal(scores.topk(topk).values, logits.topk(topk).values)

    with pytest.raises(ValueError, match="logits must be contiguous"):
        select(torch.rand((2, 8192), device="cuda")[:, :-1])


def test_prefill_candidate_warmup_covers_fused_and_narrow_rows():
    from tokenspeed_kernel.ops.attention.dsa.gluon import _select_compact_candidates
    from tokenspeed_kernel.ops.tuning import kernel_warmup

    topk, page_size = 2048, 64

    def select(rows, width):
        # As in prefill the caller provides no score buffer.
        logits = torch.rand((rows, width), device="cuda")
        lengths = torch.full((rows,), width - 3, dtype=torch.int32, device="cuda")
        pages = (
            torch.arange(width // page_size, dtype=torch.int32, device="cuda")
            .expand(rows, -1)
            .contiguous()
        )
        offsets, scores = _select_compact_candidates(
            logits, pages, lengths, page_size, topk, scores_out=None
        )
        assert pack_index_candidates(offsets, scores).data_ptr() == offsets.data_ptr()
        assert torch.equal(
            scores,
            torch.where(
                offsets >= 0, logits.gather(1, offsets.clamp_min(0).long()), -torch.inf
            ),
        )
        expected = logits[:, :-3].topk(min(width - 3, topk), dim=1).values
        assert torch.equal(
            scores.sort(1, descending=True).values[:, : expected.shape[1]], expected
        )

    with kernel_warmup(enabled=True):
        select(1, topk + page_size)
    with assert_no_triton_compile(
        _gather_candidates,
        sparse_mla._dsa_oneblock_manual_radix_topk_kernel,
        sparse_mla._dsa_trivial_topk_kernel,
    ):
        select(8, 1024)
        select(torch.cuda.get_device_properties(0).multi_processor_count + 1, 16384)


def test_row_bounded_candidates_of_rows_past_2_31_output_elements():
    # The last rows' output offsets pass 2**31 int32 elements; they select
    # what they select launched alone. Only they hold live scores, so the
    # rows before them read none.
    topk, page_size, far = 2048, 64, 4
    width = topk + page_size
    rows = (1 << 31) // topk + far
    # FP32 logits and scores, int32 positions and pages.
    required_bytes = 4 * rows * (width + 2 * topk + width // page_size)
    if torch.cuda.mem_get_info()[0] < required_bytes + (1 << 30):
        pytest.skip("requires space for 2**31 output elements")
    generator = torch.Generator(device="cuda").manual_seed(0)
    logits = torch.empty((rows, width), device="cuda")
    logits[-far:] = torch.rand((far, width), device="cuda", generator=generator)
    lengths = torch.zeros((rows,), device="cuda", dtype=torch.int32)
    lengths[-far:] = torch.tensor([width, topk + 1, topk - 3, width])
    pages = torch.zeros((rows, width // page_size), device="cuda", dtype=torch.int32)
    pages[-far:] = torch.stack(
        [
            torch.randperm(1 << 16, device="cuda", generator=generator)[
                : width // page_size
            ]
            for _ in range(far)
        ]
    ).int()

    positions, scores = gluon_dsa_row_bounded_candidates_gfx950(
        logits,
        lengths,
        pages,
        page_size=page_size,
        topk=topk,
        scores_out=torch.empty((rows, topk), device="cuda"),
    )
    want_positions, want_scores = gluon_dsa_row_bounded_candidates_gfx950(
        logits[-far:],
        lengths[-far:],
        pages[-far:],
        page_size=page_size,
        topk=topk,
        scores_out=torch.empty((far, topk), device="cuda"),
    )

    got, got_order = positions[-far:].sort(dim=1)
    want, want_order = want_positions.sort(dim=1)
    assert torch.equal(got, want)
    assert torch.equal(
        scores[-far:].gather(1, got_order), want_scores.gather(1, want_order)
    )


def test_row_bounded_candidates_refuse_rows_no_wider_than_the_topk():
    logits = torch.zeros((2, 2048), device="cuda")
    with pytest.raises(ValueError, match="wider than 2048"):
        gluon_dsa_row_bounded_candidates_gfx950(
            logits,
            torch.full((2,), 2048, device="cuda", dtype=torch.int32),
            torch.zeros((2, 32), device="cuda", dtype=torch.int32),
            page_size=64,
            topk=2048,
            scores_out=torch.empty((2, 2048), device="cuda"),
        )


def test_row_bounded_candidates_warmup_covers_every_row_count_and_width():
    topk, page_size = 2048, 64
    cus = torch.cuda.get_device_properties(0).multi_processor_count

    def run(shape, warm_variants=False):
        rows, width = shape
        gluon_dsa_row_bounded_candidates_gfx950(
            torch.zeros((rows, width), device="cuda"),
            torch.full((rows,), width, device="cuda", dtype=torch.int32),
            torch.zeros((rows, width // page_size), device="cuda", dtype=torch.int32),
            page_size=page_size,
            topk=topk,
            scores_out=torch.empty((rows, topk), device="cuda"),
            warm_variants=warm_variants,
        )

    assert_warmup_covers(
        (sparse_mla._dsa_oneblock_manual_radix_topk_kernel,),
        lambda: run((1, 4096), warm_variants=True),
        run,
        itertools.product((1, 6, cus, cus + 1), (4096, 8192)),
    )


# K3.1's cache geometry: 64-token index pages inside 128-token cache blocks,
# block ``b`` on rank ``(b - 1) % degree``.
_PAGE, _BLOCK = 64, 128


def _owned_candidates(degree: int, rows: int, q_len: int, topk: int, seed: int):
    """A virtual index-page table and every rank's candidates, all on pages
    the rank owns: positions ``[degree, rows, topk]`` (``-1`` invalid) and
    their scores (``-inf`` invalid), with mandatory, signed-zero, NaN, short
    and empty rows."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    requests = rows // q_len
    blocks_per_request = 24 * degree
    virtual_blocks = requests * blocks_per_request + 1
    blocks = 1 + torch.randperm(
        virtual_blocks - 1, device="cuda", generator=generator
    ).view(requests, blocks_per_request)
    pages_per_block = _BLOCK // _PAGE
    table = blocks.unsqueeze(-1) * pages_per_block + torch.arange(
        pages_per_block, device="cuda"
    )
    table = table.view(requests, -1).int()
    owner = (table // pages_per_block - 1) % degree
    positions = torch.full((degree, rows, topk), -1, device="cuda", dtype=torch.int32)
    for source in range(degree):
        for row in range(rows):
            pages = (owner[row // q_len] == source).nonzero().flatten()
            tokens = pages.unsqueeze(1) * _PAGE + torch.arange(_PAGE, device="cuda")
            tokens = tokens.flatten()
            pick = torch.randperm(tokens.numel(), device="cuda", generator=generator)
            pick = tokens[pick[:topk]]
            positions[source, row, : pick.numel()] = pick.int()
    scores = torch.rand((degree, rows, topk), device="cuda", generator=generator)
    scores[:, 0, 3:6] = torch.tensor([torch.inf, torch.inf, -0.0], device="cuda")
    scores[:, 0, 6] = 0.0
    scores[:, 0, 7] = torch.nan
    if rows > 2:
        # A short history: fewer valid candidates in all than topk.
        positions[:, 1, topk // (2 * degree) :] = -1
        # A request step whose history no rank owns.
        positions[:, 2] = -1
    scores[positions < 0] = -torch.inf
    return table, virtual_blocks, positions, scores


def _local_pages(table, virtual_blocks: int, degree: int, rank: int):
    slots, owned = virtual_slots_to_local(
        table.long() * _PAGE,
        rows_per_page=_BLOCK,
        virtual_block_count=virtual_blocks,
        degree=degree,
        rank=rank,
    )
    return torch.where(owned, slots // _PAGE, -1).int()


def _merged_then_compacted(table, virtual_blocks, positions, scores, q_len, topk):
    """Every rank's local slots through the full exchange: the merge's
    selection (``cuda_dsa_merge_candidates``' threshold selection over an
    exact top-k), its scheduler slots, then each rank's owned share."""
    degree = positions.shape[0]
    records = torch.stack((positions, scores.view(torch.int32)), dim=-1)
    merged = rank_major_scores(records)
    order = torch.topk(merged, topk, dim=-1).indices
    selected, counts = select_through_threshold(records, merged, order, topk=topk)
    slots, lens = local_topk_to_global_slots(
        local_topk_offsets=selected,
        block_table=table,
        block_size=_PAGE,
        q_len_per_req=q_len,
    )
    torch.testing.assert_close(lens, counts, atol=0, rtol=0)
    return [
        compact_owned_slots(
            slots,
            lens,
            rows_per_page=_BLOCK,
            virtual_block_count=virtual_blocks,
            degree=degree,
            rank=rank,
        )
        for rank in range(degree)
    ]


# Eight ranks, 16 requests of 4 verify rows, top-2048: K3.1's KVP8 decode.
# The score bands that stress the radix passes and the tie quota run there.
@pytest.mark.parametrize(
    "degree,rows,q_len,topk,band",
    [(2, 64, 4, 512, "uniform"), (4, 64, 4, 2048, "uniform")]
    + [(8, 64, 4, topk, "uniform") for topk in (512, 2048)]
    + [(8, 7, 1, 2048, "uniform")]
    + [(8, 64, 4, 2048, band) for band in ("tied", "narrow", "single")],
)
def test_owned_selection_is_each_ranks_share_of_the_merge(
    degree, rows, q_len, topk, band
):
    table, virtual_blocks, positions, scores = _owned_candidates(
        degree, rows, q_len, topk, seed=degree * 1000 + rows + topk
    )
    if band == "tied":
        # The cutoff falls inside a tied group that spans the ranks.
        generator = torch.Generator(device="cuda").manual_seed(rows + topk)
        ties = torch.randint(
            0, 8, scores.shape, device="cuda", generator=generator
        ).float()
        scores = torch.where(positions < 0, scores, ties)
    elif band == "narrow":
        # Scores sharing their sign, exponent and leading mantissa bits,
        # beside the mandatory, zero and NaN ones.
        scores = torch.where(
            scores.isfinite() & (scores > 0), 5 + scores * 1e-3, scores
        )
    elif band == "single":
        scores = torch.where(positions < 0, scores, 2.5)
    expected = _merged_then_compacted(
        table, virtual_blocks, positions, scores, q_len, topk
    )
    # Each rank's shard of a send buffer wider than the scores.
    gathered = torch.full(
        (degree, rows * topk + 32), torch.nan, device="cuda", dtype=torch.float32
    )
    gathered[:, : rows * topk] = scores.view(degree, -1)
    gathered = gathered[:, : rows * topk].view(degree, rows, topk)
    requests = (torch.arange(rows, device="cuda") // q_len).int()

    for rank, (slots, counts) in enumerate(expected):
        local_slots, local_counts = dsa_select_owned_candidates(
            gathered,
            positions[rank].contiguous(),
            _local_pages(table, virtual_blocks, degree, rank),
            requests,
            rank=rank,
            topk=topk,
            page_size=_PAGE,
            solution="gluon",
        )

        torch.testing.assert_close(local_slots, slots, atol=0, rtol=0)
        torch.testing.assert_close(local_counts, counts, atol=0, rtol=0)
    total = sum(counts for _, counts in expected)
    assert (total <= topk).all()
    assert (total[2] == 0).all()


def test_owned_selection_reads_positions_past_int32_offsets():
    # This rank's candidate positions in rows an int32 stride apart, the last
    # row (one with candidates) past 2**31 elements, selected into the
    # caller's rows of wider buffers.
    degree, rows, topk = 2, 4, 2048
    table, virtual_blocks, positions, scores = _owned_candidates(
        degree, rows, 1, topk, seed=23
    )
    (slots, counts), *_ = _merged_then_compacted(
        table, virtual_blocks, positions, scores, 1, topk
    )
    assert int(counts[-1]) > 0
    stride = (2**31 // (rows - 1) + 64) // 64 * 64
    storage = torch.empty((rows - 1) * stride + topk, device="cuda", dtype=torch.int32)
    far = storage.as_strided((rows, topk), (stride, 1))
    far.copy_(positions[0])
    assert (rows - 1) * far.stride(0) > 2**31
    out = torch.full((rows + 2, topk), 7, device="cuda", dtype=torch.int32)
    lens_out = torch.full((rows + 2,), 7, device="cuda", dtype=torch.int32)

    local_slots, _ = dsa_select_owned_candidates(
        scores,
        far,
        _local_pages(table, virtual_blocks, degree, 0),
        torch.arange(rows, device="cuda", dtype=torch.int32),
        rank=0,
        topk=topk,
        page_size=_PAGE,
        solution="gluon",
        out=out[1 : rows + 1],
        lens_out=lens_out[1 : rows + 1],
    )

    assert local_slots.data_ptr() == out[1].data_ptr()
    torch.testing.assert_close(out[1 : rows + 1], slots, atol=0, rtol=0)
    torch.testing.assert_close(lens_out[1 : rows + 1], counts, atol=0, rtol=0)
    assert (out[0] == 7).all() and (out[rows + 1] == 7).all()
    assert int(lens_out[0]) == 7 and int(lens_out[rows + 1]) == 7


def test_owned_selection_launches_one_specialization_across_batch_rows():
    def select(rows, first=0):
        table, virtual_blocks, positions, scores = _owned_candidates(
            2, rows, 1, 2048, seed=rows
        )
        # A mixed batch's decode rows follow its `first` prefill rows.
        out = torch.empty((first + rows, 2048), device="cuda", dtype=torch.int32)
        lens_out = torch.empty(first + rows, device="cuda", dtype=torch.int32)
        dsa_select_owned_candidates(
            scores,
            positions[1].contiguous(),
            _local_pages(table, virtual_blocks, 2, 1),
            torch.arange(rows, device="cuda", dtype=torch.int32),
            rank=1,
            topk=2048,
            page_size=_PAGE,
            solution="gluon",
            out=out[first:],
            lens_out=lens_out[first:],
        )

    select(1)
    with assert_no_triton_compile(_select_owned_from_gathered_kernel):
        for rows in (3, 8, 37, 64):
            select(rows)
        for first in (1, 2, 3):
            select(8, first)


def test_owned_selection_refuses_gathered_scores_it_cannot_take():
    assert dsa_select_owned_candidates_supported(
        ranks=2, rows=1, topk=2048, rank_stride=2048, score_dtype=torch.float32
    )
    # Such KVP decodes keep the merge.
    for ranks, rank_stride in (
        # Not a power of two.
        (3, 2048),
        # Every rank's share of a row past the registers.
        (16, 2048),
        # Rank chunks read past 32-bit offsets.
        (8, 2**31 // 7),
    ):
        assert not dsa_select_owned_candidates_supported(
            ranks=ranks,
            rows=1,
            topk=2048,
            rank_stride=rank_stride,
            score_dtype=torch.float32,
        )


def _merge_records(degree: int, rows: int, width: int, band: str, seed: int):
    """Every rank's (position, FP32 score bits) candidates as the all-gather
    lays them out, with invalid, mandatory, signed-zero, short and empty
    rows."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    shape = (degree, rows, width)
    ids = torch.randperm(1 << 24, device="cuda", generator=generator)
    ids = ids[: degree * rows * width].int().view(shape) + (1 << 24)
    if band == "tied":
        # The cutoff falls inside a run of equal scores spanning the ranks.
        scores = torch.randint(0, 4, shape, device="cuda", generator=generator)
        scores = scores.float()
    elif band == "single":
        scores = torch.full(shape, 2.5, device="cuda")
    elif band == "signed":
        # Negative and positive scores sharing their leading bits.
        scores = torch.randn(shape, device="cuda", generator=generator) * 1e-3 + 5
        scores = torch.where(scores > 5, scores, -scores)
    else:
        scores = torch.rand(shape, device="cuda", generator=generator)
    if rows:
        # Row 0: an invalid offset, then +inf, -inf, NaN, both zeros, +inf.
        ids[:, 0, -1] = -1
        special = torch.tensor(
            [torch.inf, -torch.inf, torch.nan, -0.0, 0.0, torch.inf], device="cuda"
        )
        scores[:, 0, : min(width, 6)] = special[: min(width, 6)]
        # The last row is short: at most four live candidates per rank.
        scores[:, -1, 4:] = -torch.inf
    if rows > 2:
        # Row 1 has none, as an exchange's padding rows.
        ids[:, 1] = -1
    return torch.stack((ids, scores.view(torch.int32)), dim=-1)


def _threshold_merge(records: torch.Tensor, topk: int):
    """The merge's selection: candidates above the k-th largest score of an
    exact top-k and the first tied ones, in candidate order."""
    scores = rank_major_scores(records)
    order = torch.topk(scores, topk, dim=-1).indices
    return select_through_threshold(records, scores, order, topk=topk)


@pytest.mark.parametrize(
    "degree,rows,width,topk",
    [
        (8, 64, 2048, 2048),
        (16, 5, 2048, 2048),
        (2, 33, 512, 512),
        (4, 7, 1024, 1024),
        (8, 7, 2053, 2049),
        (3, 9, 16, 8),
        (1, 1, 16, 8),
        (8, 0, 2048, 2048),
    ],
)
@pytest.mark.parametrize("band", ["uniform", "tied", "single", "signed"])
def test_merge_is_the_threshold_selection(degree, rows, width, topk, band):
    records = _merge_records(degree, rows, width, band, seed=degree * 100 + rows)
    expected, expected_counts = _threshold_merge(records, topk)

    positions, counts = dsa_merge_candidates(records, topk=topk, solution="gluon")

    torch.testing.assert_close(positions, expected, atol=0, rtol=0)
    torch.testing.assert_close(counts, expected_counts, atol=0, rtol=0)


def test_merge_reads_records_past_int32_offsets():
    # Every rank's rows of 2048 candidates, the last rows of the last rank
    # past 2**31 records; only those rows hold real candidates.
    degree, width, topk = 8, 2048, 2048
    rows = 2**31 // (degree * width) + 2
    tail = _merge_records(degree, 2, width, "tied", seed=29)
    expected, expected_counts = _threshold_merge(tail, topk)
    records = torch.empty((degree, rows, width, 2), device="cuda", dtype=torch.int32)
    records[:, -2:] = tail
    assert ((degree - 1) * rows + rows - 1) * width > 2**31

    positions, counts = launch_gluon_dsa_merge_candidates_gfx950(records, topk=topk)

    torch.testing.assert_close(positions[-2:], expected, atol=0, rtol=0)
    torch.testing.assert_close(counts[-2:], expected_counts, atol=0, rtol=0)


def test_merge_launches_one_specialization_across_batch_rows():
    def merge(rows):
        dsa_merge_candidates(
            _merge_records(8, rows, 2048, "uniform", seed=rows),
            topk=2048,
            solution="gluon",
        )

    merge(1)
    with assert_no_triton_compile(gluon_dsa_merge_candidates_gfx950):
        for rows in (3, 8, 37, 64):
            merge(rows)


def test_merge_refuses_rows_past_the_registers():
    assert merge_candidates_supported(ranks=16, candidates=2048)
    # Such merges keep the portable kernel.
    assert not merge_candidates_supported(ranks=32, candidates=2048)
    records = _merge_records(32, 2, 2048, "uniform", seed=31)
    with pytest.raises(ValueError, match="register-resident"):
        launch_gluon_dsa_merge_candidates_gfx950(records, topk=2048)
    positions, counts = dsa_merge_candidates(records, topk=2048, solution=None)
    expected, expected_counts = _threshold_merge(records, 2048)
    torch.testing.assert_close(positions, expected, atol=0, rtol=0)
    torch.testing.assert_close(counts, expected_counts, atol=0, rtol=0)
