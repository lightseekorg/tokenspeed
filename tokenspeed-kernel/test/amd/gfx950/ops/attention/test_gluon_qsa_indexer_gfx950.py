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

"""GFX950 Gluon QSA indexer scoring and top-k selection checks."""

from __future__ import annotations

import pytest
import torch
from qsa_sparse_helpers import capture
from tokenspeed_kernel.numerics.torch.attention.qsa import (
    torch_qsa_paged_block_scores,
)
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel._triton import triton  # noqa: E402
from tokenspeed_kernel.ops.attention.dsa.triton import (  # noqa: E402
    triton_topk_from_logits,
)
from tokenspeed_kernel.ops.attention.qsa import (  # noqa: E402
    qsa_block_scores,
    qsa_block_topk_select,
    qsa_block_topk_stream,
    qwen4_exp_qsa_block_topk,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.attention.qsa.indexer import (  # noqa: E402
    gluon_qsa_block_scores_gfx950,
    gluon_qsa_block_topk_select_compact_gfx950,
    gluon_qsa_block_topk_select_gfx950,
    gluon_qsa_block_topk_select_histogram_gfx950,
    launch_gluon_qsa_block_scores_gfx950,
    launch_gluon_qsa_block_topk_select_gfx950,
    launch_gluon_qsa_block_topk_stream_gfx950,
    qsa_score_group_max_shape,
)

_PAGE_SIZE = 64


def _inputs(widths, contexts, heads=4, head_dim=128, seed=0):
    """Rows of each request are consecutive positions ending at its context."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    pages = max(contexts) // 4 // _PAGE_SIZE + 2
    table = torch.randperm(len(widths) * pages, generator=generator) + 1
    table = table.view(len(widths), pages).int()
    requests, complete = [], []
    for request, (width, context) in enumerate(zip(widths, contexts)):
        for position in range(context - width, context):
            requests.append(request)
            complete.append((position + 1) // 4)
    rows = len(requests)
    # A strided query view, like the fused projection output.
    wide = torch.randn((rows, heads + 1, head_dim), generator=generator)
    key_cache = torch.randn(((len(widths) * pages + 1) * _PAGE_SIZE, 1, head_dim))
    return (
        wide.bfloat16().cuda()[:, :heads],
        key_cache.bfloat16().cuda(),
        table.cuda(),
        torch.tensor(requests, device="cuda"),
        torch.tensor(complete, dtype=torch.int32, device="cuda"),
    )


def _reference_scores(query, key_cache, table, requests, complete):
    return torch_qsa_paged_block_scores(
        query, key_cache, table, requests, complete, page_size=_PAGE_SIZE
    )


def _reference_topk(logits, topk, lengths):
    """Each row's topk largest scores below its length, as increasing ids
    padded with -1: -inf and NaN never count, and of equal scores the
    smaller id wins. Scores order by their FP32 bits, so +0 beats -0."""
    rows, cols = logits.shape
    host = logits.cpu()
    ends = [cols] * rows if lengths is None else lengths.cpu().tolist()
    out = torch.full((rows, topk), -1, dtype=torch.int32)
    for row in range(rows):
        values = host[row, : min(max(int(ends[row]), 0), cols)]
        ids = torch.nonzero(values >= torch.finfo(torch.float32).min).flatten()
        bits = values[ids].view(torch.int32).long() & 0xFFFFFFFF
        # Larger floats give smaller keys; a stable sort keeps id order.
        keys = torch.where(bits < 1 << 31, 0x7FFFFFFF - bits, bits)
        keep = ids[torch.sort(keys, stable=True).indices[:topk]].sort().values
        out[row, : keep.numel()] = keep.int()
    return out.cuda()


# Prefill-sized single requests, MTP verify runs of four rows and one-row
# drafts, in one-row tiles or (ragged) four-row tiles spanning requests.
@pytest.mark.parametrize(
    ("widths", "contexts", "queries_per_request"),
    [
        ([700], [4000], None),
        ([4] * 6, [300, 900, 2100, 2500, 4000, 64], 4),
        ([1] * 5, [5, 99, 2050, 4000, 9], 1),
        ([1] * 5, [5, 99, 2050, 4000, 9], None),
    ],
)
@pytest.mark.parametrize("metadata_dtype", [torch.int32, torch.int64])
def test_gluon_qsa_block_scores_match_reference(
    widths, contexts, queries_per_request, metadata_dtype
) -> None:
    query, key_cache, table, requests, complete = _inputs(widths, contexts)
    inputs = (
        query,
        key_cache,
        table.to(metadata_dtype),
        requests.to(metadata_dtype),
        complete.to(metadata_dtype),
    )
    scores = launch_gluon_qsa_block_scores_gfx950(
        *inputs, page_size=_PAGE_SIZE, queries_per_request=queries_per_request
    )
    expected = _reference_scores(*inputs)
    valid = torch.arange(scores.shape[1], device="cuda")[None, :] < inputs[-1][:, None]
    torch.testing.assert_close(scores[valid], expected[valid], atol=2e-3, rtol=1e-4)


def test_gluon_qsa_block_scores_do_not_depend_on_the_tile() -> None:
    # A row scores bit-identically in one-row decode tiles, four-row tiles
    # spanning requests and the 16-row prefill tiles of a large batch.
    query, key_cache, table, requests, complete = _inputs([600], [9000])
    large = launch_gluon_qsa_block_scores_gfx950(
        query,
        key_cache,
        table,
        requests,
        complete,
        page_size=_PAGE_SIZE,
        queries_per_request=None,
    )
    rows = torch.arange(0, 600, 75, device="cuda")
    # The picked rows as eight one-row requests over the same pages.
    small_inputs = (
        query[rows],
        key_cache,
        table.expand(rows.numel(), -1).contiguous(),
        torch.arange(rows.numel(), device="cuda"),
        complete[rows],
    )
    valid = (
        torch.arange(large.shape[1], device="cuda")[None, :] < complete[rows][:, None]
    )
    for queries_per_request in (1, None):
        small = launch_gluon_qsa_block_scores_gfx950(
            *small_inputs,
            page_size=_PAGE_SIZE,
            queries_per_request=queries_per_request,
        )
        assert torch.equal(small[valid], large[rows][valid])


def test_gluon_qsa_block_scores_read_padded_key_rows() -> None:
    # Key rows 16-byte aligned but not 32-byte: a 136-element row pitch.
    query, packed, table, requests, complete = _inputs([4] * 3, [900, 3000, 64])
    padded = torch.zeros((packed.shape[0], 1, 136), dtype=torch.bfloat16, device="cuda")
    padded[:, :, :128] = packed
    key_cache = padded[:, :, :128]
    scores = launch_gluon_qsa_block_scores_gfx950(
        query,
        key_cache,
        table,
        requests,
        complete,
        page_size=_PAGE_SIZE,
        queries_per_request=4,
    )
    expected = _reference_scores(query, packed, table, requests, complete)
    valid = torch.arange(scores.shape[1], device="cuda")[None, :] < complete[:, None]
    torch.testing.assert_close(scores[valid], expected[valid], atol=2e-3, rtol=1e-4)


def test_gluon_qsa_block_scores_read_caches_beyond_2gib() -> None:
    # Serving caches exceed the 32-bit byte reach of buffer loads; place the
    # requests' pages at the end of a > 2 GiB compressed cache.
    query, small_cache, table, requests, complete = _inputs([4] * 3, [900, 3000, 64])
    pages = small_cache.shape[0] // _PAGE_SIZE
    total_pages = (2**31 // (_PAGE_SIZE * 128 * 2)) + 2 * pages
    key_cache = torch.empty(
        (total_pages * _PAGE_SIZE, 1, 128), dtype=torch.bfloat16, device="cuda"
    )
    assert key_cache.numel() * key_cache.element_size() > 2**31
    key_cache[-small_cache.shape[0] :] = small_cache
    table = table + (total_pages - pages)
    scores = launch_gluon_qsa_block_scores_gfx950(
        query,
        key_cache,
        table,
        requests,
        complete,
        page_size=_PAGE_SIZE,
        queries_per_request=4,
    )
    expected = _reference_scores(query, key_cache, table, requests, complete)
    valid = torch.arange(scores.shape[1], device="cuda")[None, :] < complete[:, None]
    torch.testing.assert_close(scores[valid], expected[valid], atol=2e-3, rtol=1e-4)


def test_gluon_qsa_scores_refresh_frontiers_without_writing_tails() -> None:
    inputs = _inputs([4] * 3, [900, 3000, 64])
    query, key_cache, table, requests, complete = inputs
    rows, num_blocks = query.shape[0], table.shape[1] * _PAGE_SIZE
    logits = torch.full((rows, num_blocks), float("nan"), device="cuda")

    def forward():
        # Eight splits: one per XCD.
        gluon_qsa_block_scores_gfx950[(triton.cdiv(rows, 4) * 8,)](
            query,
            key_cache,
            table,
            requests,
            complete,
            logits,
            # No group maxima.
            logits,
            rows,
            num_blocks,
            _PAGE_SIZE,
            8,
            query.stride(0),
            query.stride(1),
            key_cache.stride(0),
            table.stride(0),
            logits.stride(0),
            0,
            0,
            NUM_HEADS=4,
            HEADS_PAD=4,
            HEAD_DIM=128,
            HEAD_DIM_PAD=128,
            BLOCK_Q=4,
            BLOCK_N=128,
            NUM_STAGES=2,
            CHUNK_TILES=4,
            NUM_XCDS=8,
            GROUP=0,
            num_warps=4,
        )

    forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    for frontier in (num_blocks, 129, -rows, 17, num_blocks):
        query.normal_()
        complete.copy_(
            (torch.arange(rows, device="cuda", dtype=torch.int32) + frontier).clamp(
                0, num_blocks
            )
        )
        logits.fill_(float("nan"))
        graph.replay()
        expected = _reference_scores(*inputs)
        valid = torch.arange(num_blocks, device="cuda")[None, :] < complete[:, None]
        torch.testing.assert_close(logits[valid], expected[valid], atol=2e-3, rtol=1e-4)
        assert torch.isnan(logits[~valid]).all()


@pytest.mark.parametrize("cols", [300, 2048, 2100, 9000])
@pytest.mark.parametrize("use_lengths", [False, True])
def test_gluon_qsa_block_topk_select_matches_portable_selection(
    cols, use_lengths
) -> None:
    generator = torch.Generator(device="cpu").manual_seed(cols)
    rows, topk = 9, 512
    logits = torch.randn((rows, cols), generator=generator)
    # Coarse values create ties at the threshold; zeros mimic ReLU'd scores.
    logits[1] = torch.randint(0, 5, (cols,), generator=generator).float()
    logits[2] = 0.0
    logits[3, 200:] = -torch.inf
    logits[4] = -torch.inf
    logits[5, :] = torch.linspace(-1, 1, cols)
    logits = logits.cuda()
    lengths = None
    if use_lengths:
        storage = torch.zeros(rows * 2, device="cuda", dtype=torch.int64)
        lengths = storage[::2]
        lengths.copy_(
            torch.tensor([cols, 129, 0, 200, 0, cols + 23, -1, 513, 17], device="cuda")
        )
        valid = torch.arange(cols, device="cuda")[None, :] < lengths[:, None]
        logits.masked_fill_(~valid, float("nan"))
    selected = launch_gluon_qsa_block_topk_select_gfx950(logits, topk, lengths=lengths)
    expected = triton_topk_from_logits(logits, topk, seq_lens=lengths, enable_pdl=False)
    for row in range(rows):
        got = selected[row].tolist()
        assert sorted(got) == sorted(expected[row].tolist())
        valid = [index for index in got if index >= 0]
        assert valid == sorted(valid)


def test_qsa_indexer_public_ops_match_portable_solution() -> None:
    query, key_cache, table, requests, complete = _inputs([4, 4], [3000, 6000])
    kwargs = dict(
        page_size=_PAGE_SIZE,
        queries_per_request=4,
        enable_pdl=False,
    )
    gluon, group_max = qsa_block_scores(
        query,
        key_cache,
        table,
        requests,
        complete,
        **kwargs,
        block_topk=256,
        override=None,
        solution=None,
    )
    # Rows this short are selected without group maxima.
    assert group_max is None
    portable, group_max = qsa_block_scores(
        query,
        key_cache,
        table,
        requests,
        complete,
        **kwargs,
        block_topk=256,
        override=None,
        solution="triton",
    )
    assert group_max is None
    valid = torch.arange(portable.shape[1], device="cuda")[None, :] < complete[:, None]
    torch.testing.assert_close(gluon[valid], portable[valid], rtol=1e-4, atol=1e-3)
    portable.masked_fill_(~valid, float("nan"))
    select_kwargs = dict(
        lengths=complete,
        group_max=None,
        enable_pdl=False,
    )
    ids = qsa_block_topk_select(
        portable, 256, **select_kwargs, override=None, solution=None
    )
    expected = qsa_block_topk_select(
        portable, 256, **select_kwargs, override=None, solution="triton"
    )
    # Ids are an unordered set per row.
    assert torch.equal(ids.sort(dim=1).values, expected.sort(dim=1).values)


def test_gluon_qsa_indexer_does_not_recompile_per_batch() -> None:
    def run(width, requests, length_stride):
        inputs = _inputs([width] * requests, [3000 + 7 * r for r in range(requests)])
        scores = launch_gluon_qsa_block_scores_gfx950(
            *inputs, page_size=_PAGE_SIZE, queries_per_request=width
        )
        lengths = torch.empty(
            inputs[-1].numel() * length_stride, device="cuda", dtype=torch.int32
        )[::length_stride]
        lengths.copy_(inputs[-1])
        launch_gluon_qsa_block_topk_select_gfx950(scores, 512, lengths=lengths)

    # Warm the decode (four- and one-row) and prefill score tiles, and the
    # small- and large-batch selections.
    run(4, 2, 1)
    run(1, 2, 1)
    run(600, 1, 1)
    run(600, 2, 1)
    with assert_no_triton_compile(
        gluon_qsa_block_scores_gfx950, gluon_qsa_block_topk_select_gfx950
    ):
        for width, requests, stride in (
            (1, 3, 1),
            (4, 5, 2),
            (1, 16, 3),
            (777, 1, 2),
            (520, 2, 1),
        ):
            run(width, requests, stride)


def test_gluon_qsa_indexer_does_not_recompile_per_index_alignment() -> None:
    """The per-row request, block-count and length vectors are slices of larger
    buffers in serving, at any 4-byte offset; no alignment class may compile."""

    def shifted(values: torch.Tensor, elements: int) -> torch.Tensor:
        pool = torch.zeros(values.numel() + 8, dtype=values.dtype, device="cuda")
        view = pool[elements : elements + values.numel()]
        view.copy_(values)
        return view

    def run(width, requests, shift):
        query, key_cache, table, row_requests, complete = _inputs(
            [width] * requests, [3000 + 7 * r for r in range(requests)]
        )
        row_requests = shifted(row_requests.int(), shift)
        complete = shifted(complete, shift)
        scores = launch_gluon_qsa_block_scores_gfx950(
            query,
            key_cache,
            table,
            row_requests,
            complete,
            page_size=_PAGE_SIZE,
            queries_per_request=width,
        )
        selected = launch_gluon_qsa_block_topk_select_gfx950(
            scores, 512, lengths=complete
        )
        valid = torch.arange(scores.shape[1], device="cuda")[None] < complete[:, None]
        reference = _reference_scores(query, key_cache, table, row_requests, complete)
        torch.testing.assert_close(
            scores[valid], reference[valid], rtol=1e-4, atol=1e-3
        )
        assert selected.shape == (scores.shape[0], 512)

    run(4, 2, 0)
    run(600, 1, 0)
    with assert_no_triton_compile(
        gluon_qsa_block_scores_gfx950, gluon_qsa_block_topk_select_gfx950
    ):
        for width, requests, shift in (
            (4, 3, 1),
            (4, 5, 2),
            (4, 2, 3),
            (600, 1, 1),
            (600, 1, 4),
        ):
            run(width, requests, shift)


def _selection_rows(cols, generator):
    """Score rows exercising the selection's cases at one width."""
    rows = [
        torch.randn(cols, generator=generator),
        # Heavy ties at the threshold, still listed.
        torch.randint(0, 8, (cols,), generator=generator).float(),
        # One value everywhere: the candidates overflow the list.
        torch.full((cols,), 3.0),
        torch.zeros(cols),
        torch.linspace(-1, 1, cols),
        # ReLU-summed magnitudes like the QSA scores.
        torch.randn(cols, 4, generator=generator).clamp_min(0).sum(1) * 7,
        # Distinct scores crowded into a few percent of an octave, like
        # scores of random-token prompts.
        100.0 + torch.rand(cols, generator=generator) * 4.0,
        # Positive scores above a negative majority.
        torch.where(
            torch.rand(cols, generator=generator) < 0.05,
            torch.rand(cols, generator=generator),
            -torch.rand(cols, generator=generator),
        ),
    ]
    signed_zeros = torch.zeros(cols)
    signed_zeros[::3] = -0.0
    signed_zeros[cols // 2 :: 97] = 1.0
    rows.append(signed_zeros)
    holes = torch.randn(cols, generator=generator)
    holes[::5] = float("-inf")
    holes[1::7] = float("nan")
    rows.append(holes)
    return torch.stack(rows)


@pytest.mark.parametrize("cols", [700, 4096, 9000, 22528, 65536])
@pytest.mark.parametrize("topk", [512, 2048])
def test_gluon_qsa_block_topk_select_matches_reference(cols, topk) -> None:
    generator = torch.Generator(device="cpu").manual_seed(cols + topk)
    logits = _selection_rows(cols, generator).cuda()
    rows = logits.shape[0]
    # Live lengths below and at the width; the tail holds garbage.
    lengths = torch.tensor(
        [cols - 3 * row for row in range(rows)], dtype=torch.int32, device="cuda"
    )
    lengths[0] = cols
    tail = torch.arange(cols, device="cuda")[None, :] >= lengths[:, None]
    logits.masked_fill_(tail, float("inf"))
    selected = launch_gluon_qsa_block_topk_select_gfx950(logits, topk, lengths=lengths)
    torch.testing.assert_close(
        selected, _reference_topk(logits, topk, lengths), rtol=0, atol=0
    )


@pytest.mark.parametrize("batch", [300, 1100])
def test_gluon_qsa_block_topk_select_matches_reference_in_large_batches(
    batch,
) -> None:
    # Batches from 256 rows read one score group per lane and iteration;
    # from 1024 rows they also run fewer warps per row.
    generator = torch.Generator(device="cpu").manual_seed(11)
    cols = 9000
    rows = _selection_rows(cols, generator)
    logits = rows.repeat(batch // rows.shape[0] + 1, 1)[:batch].cuda()
    lengths = torch.randint(
        1, cols + 1, (logits.shape[0],), generator=generator, dtype=torch.int32
    ).cuda()
    selected = launch_gluon_qsa_block_topk_select_gfx950(logits, 512, lengths=lengths)
    torch.testing.assert_close(
        selected, _reference_topk(logits, 512, lengths), rtol=0, atol=0
    )


# Rows that fit the selection's list (4032 scores) are selected from the
# scores as loaded, and rows of at most topk scores keep every finite one:
# lengths around both bounds, in batches of either warp count.
@pytest.mark.parametrize("topk", [512, 2048])
@pytest.mark.parametrize("batch", [10, 1100])
def test_gluon_qsa_block_topk_select_rows_that_fit_the_list(topk, batch) -> None:
    generator = torch.Generator(device="cpu").manual_seed(topk + batch)
    cols = 4608
    rows = _selection_rows(cols, generator)
    logits = rows.repeat(batch // rows.shape[0] + 1, 1)[:batch].cuda()
    bounds = [0, 1, topk - 1, topk, topk + 1, 4031, 4032, 4033, cols]
    lengths = torch.tensor(
        [bounds[(row // rows.shape[0]) % len(bounds)] for row in range(batch)],
        dtype=torch.int32,
        device="cuda",
    )
    if batch < len(bounds) * rows.shape[0]:
        # One row kind per bound instead.
        lengths = torch.tensor(
            [bounds[row % len(bounds)] for row in range(batch)],
            dtype=torch.int32,
            device="cuda",
        )
    tail = torch.arange(cols, device="cuda")[None, :] >= lengths[:, None]
    logits.masked_fill_(tail, float("inf"))
    selected = launch_gluon_qsa_block_topk_select_gfx950(logits, topk, lengths=lengths)
    torch.testing.assert_close(
        selected, _reference_topk(logits, topk, lengths), rtol=0, atol=0
    )
    # A row of at most topk scores selects exactly its finite ones.
    short = torch.nonzero(lengths <= topk).flatten()[:20].tolist()
    host = logits.cpu()
    for row in short:
        finite = int(
            (host[row, : int(lengths[row])] >= torch.finfo(torch.float32).min).sum()
        )
        assert int((selected[row] >= 0).sum()) == finite


def test_gluon_qsa_block_topk_select_rows_beyond_2gib() -> None:
    # Row bases are 64-bit: the second row starts 2 GiB into the scores.
    stride = 1 << 29
    cols = 9000
    storage = torch.empty(stride + cols, dtype=torch.float32, device="cuda")
    logits = storage.as_strided((2, cols), (stride, 1))
    generator = torch.Generator(device="cpu").manual_seed(7)
    logits.copy_(torch.randn((2, cols), generator=generator).cuda())
    assert logits.stride(0) * logits.element_size() >= 1 << 31
    selected = launch_gluon_qsa_block_topk_select_gfx950(logits, 512, lengths=None)
    torch.testing.assert_close(
        selected, _reference_topk(logits, 512, None), rtol=0, atol=0
    )


@pytest.mark.parametrize("budget_rows", [1, 5, 64])
def test_gluon_qsa_block_topk_stream_matches_logits_path(budget_rows) -> None:
    # Ragged requests: a chunk boundary may split a request's rows.
    inputs = _inputs([700, 4, 1, 37], [6000, 2500, 9000, 1500])
    num_blocks = inputs[2].shape[1] * _PAGE_SIZE
    selected = launch_gluon_qsa_block_topk_stream_gfx950(
        *inputs,
        page_size=_PAGE_SIZE,
        block_topk=512,
        max_partial_bytes=budget_rows * num_blocks * 4,
    )
    scores = launch_gluon_qsa_block_scores_gfx950(
        *inputs, page_size=_PAGE_SIZE, queries_per_request=None
    )
    expected = launch_gluon_qsa_block_topk_select_gfx950(
        scores, 512, lengths=inputs[-1]
    )
    torch.testing.assert_close(selected, expected, rtol=0, atol=0)


def test_gluon_qsa_block_topk_stream_rejects_a_budget_below_one_row() -> None:
    inputs = _inputs([4], [3000])
    num_blocks = inputs[2].shape[1] * _PAGE_SIZE
    with pytest.raises(ValueError, match="cannot hold one row"):
        launch_gluon_qsa_block_topk_stream_gfx950(
            *inputs,
            page_size=_PAGE_SIZE,
            block_topk=512,
            max_partial_bytes=num_blocks * 4 - 1,
        )


def test_qsa_stream_and_logits_paths_select_alike_on_gfx950() -> None:
    query, key_cache, table, requests, complete = _inputs([300], [9000])
    common = dict(
        page_size=_PAGE_SIZE,
        block_topk=512,
        queries_per_request=None,
        max_partial_bytes=64 * table.shape[1] * _PAGE_SIZE * 4,
        enable_pdl=False,
        solution=None,
        override=None,
    )
    stream = qsa_block_topk_stream(
        query, key_cache, table, requests, complete, **common
    )
    by_path = {
        path: qwen4_exp_qsa_block_topk(
            query,
            key_cache,
            table,
            requests,
            complete,
            **common,
            max_logits_bytes=1 << 30,
            path=path,
        )
        for path in ("stream", "logits")
    }
    torch.testing.assert_close(stream, by_path["stream"], rtol=0, atol=0)
    torch.testing.assert_close(by_path["stream"], by_path["logits"], rtol=0, atol=0)


# Small batches (up to 16 rows) of long rows (decode at long context) spread
# each row over column chunks: histogram and compaction passes list the row's
# candidates, which the one-program selection then resolves. Rows up to
# 32768 columns in the same call, and larger batches (17 rows), keep the
# one-program path. The ids, their order and the tie
# rule are those of the one-program selection; the score cases include ties
# that overflow the list (recovery over the whole row), signed zeros, NaN
# and -inf holes, a negative majority and ReLU-summed magnitudes.
@pytest.mark.parametrize(
    ("rows", "cols"), [(10, 140000), (4, 262144), (16, 131072), (17, 131072)]
)
def test_gluon_qsa_block_topk_select_chunks_long_rows(rows, cols) -> None:
    generator = torch.Generator(device="cpu").manual_seed(rows + cols)
    cases = _selection_rows(cols, generator)
    logits = cases.repeat(rows // cases.shape[0] + 1, 1)[:rows].cuda()
    # Long and short live prefixes; the tail holds garbage.
    lengths = torch.tensor(
        [cols - 1001 * row if row % 3 else 30000 - 7 * row for row in range(rows)],
        dtype=torch.int32,
        device="cuda",
    )
    tail = torch.arange(cols, device="cuda")[None, :] >= lengths[:, None]
    logits.masked_fill_(tail, float("inf"))
    selected = launch_gluon_qsa_block_topk_select_gfx950(logits, 512, lengths=lengths)
    torch.testing.assert_close(
        selected, _reference_topk(logits, 512, lengths), rtol=0, atol=0
    )


# A decode graph is captured at the score width of the longest context and
# replays any live lengths: chunked and one-program rows change places.
def test_gluon_qsa_block_topk_select_chunks_replay_in_a_captured_graph() -> None:
    rows, cols = 8, 262144
    generator = torch.Generator(device="cpu").manual_seed(3)
    logits = (
        torch.randn((rows, cols, 4), generator=generator).clamp_min(0).sum(-1) * 7
    ).cuda()
    lengths = torch.full((rows,), cols, dtype=torch.int32, device="cuda")

    def run():
        return launch_gluon_qsa_block_topk_select_gfx950(logits, 512, lengths=lengths)

    graph, selected = capture(run)
    for live in (
        [cols] * rows,
        [2000, 40000, 262000, 600, 33000, 32768, 32769, 131072],
        [0, 1, 511, 512, 513, 100000, 5, 70000],
    ):
        lengths.copy_(torch.tensor(live, dtype=torch.int32))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            selected, _reference_topk(logits, 512, lengths), rtol=0, atol=0
        )


def test_gluon_qsa_block_topk_select_chunks_do_not_recompile_per_batch() -> None:
    generator = torch.Generator(device="cpu").manual_seed(4)
    scores = torch.randn((128, 131072), generator=generator).cuda()

    def run(rows, width):
        lengths = torch.full((rows,), width, dtype=torch.int32, device="cuda")
        launch_gluon_qsa_block_topk_select_gfx950(
            scores[:rows, :width], 512, lengths=lengths
        )

    # Chunk counts (32 to 64 here) and row lengths are runtime values; the
    # one-program and chunked selections are two variants.
    for rows in (4, 128):
        run(rows, 131072)
    with assert_no_triton_compile(
        gluon_qsa_block_topk_select_gfx950,
        gluon_qsa_block_topk_select_histogram_gfx950,
        gluon_qsa_block_topk_select_compact_gfx950,
    ):
        for rows, width in (
            (5, 131072),
            (12, 131072),
            (24, 131072),
            (32, 131072),
            (1, 40000),
        ):
            run(rows, width)


# Long score rows: the score kernel also stores the maximum of each 16
# consecutive scores, and the selection takes its candidates from those
# maxima and the scores of about topk groups instead of reading every score.
# The ids, their order and the tie rule are those of the selection without
# the maxima.
_GROUP = 16


def _group_maxima(logits, lengths, topk):
    """Maxima of each _GROUP scores below the rows' lengths, as the score
    kernel stores them (NaN and columns past the length count as -inf);
    groups wholly past a length hold garbage."""
    rows, cols = logits.shape
    shape = qsa_score_group_max_shape(rows, cols, topk)
    padded = torch.full((rows, shape[1] * _GROUP), float("-inf"), device="cuda")
    live = torch.arange(cols, device="cuda")[None, :] < lengths[:, None]
    padded[:, :cols] = torch.where(live & ~logits.isnan(), logits, float("-inf"))
    maxima = padded.view(rows, shape[1], _GROUP).amax(2)
    stale = torch.arange(shape[1], device="cuda")[None, :] * _GROUP >= lengths[:, None]
    return maxima.masked_fill_(stale, float("inf")).contiguous()


def test_qsa_score_group_max_shape_follows_the_score_width_and_topk() -> None:
    assert qsa_score_group_max_shape(8, 16384, 512) is None
    assert qsa_score_group_max_shape(8, 32768, 512) is None
    assert qsa_score_group_max_shape(8, 32769, 512) == (8, 2052)
    assert qsa_score_group_max_shape(3, 262144, 512) == (3, 16384)
    # Whole 16-byte loads per row.
    assert qsa_score_group_max_shape(3, 40000, 64) == (3, 2500)
    assert qsa_score_group_max_shape(3, 40001, 2048) == (3, 2504)
    # A row of fewer than topk groups has no bound from its maxima.
    assert qsa_score_group_max_shape(3, 262144, 4096) is None


# Verify runs of four rows, one-row drafts, ragged two-row tiles and a
# prefill-sized batch (the large tile), with rows ending inside a group and
# at a group edge. Requests of up to 32768 blocks (131072 tokens) get no
# maxima: the selection reads such rows whole.
@pytest.mark.parametrize(
    ("widths", "contexts", "queries_per_request"),
    [
        ([4, 4], [150003, 9000], 4),
        ([4, 4], [131075, 131076], 4),
        ([1] * 6, [140001, 4, 64, 131072, 512, 135000], 1),
        ([2, 3, 2], [40000, 170001, 5], None),
        ([520], [136000], None),
    ],
)
def test_gluon_qsa_block_scores_store_group_maxima(
    widths, contexts, queries_per_request
) -> None:
    query, key_cache, table, requests, complete = _inputs(widths, contexts)
    rows, cols = query.shape[0], table.shape[1] * _PAGE_SIZE
    expected = launch_gluon_qsa_block_scores_gfx950(
        query,
        key_cache,
        table,
        requests,
        complete,
        page_size=_PAGE_SIZE,
        queries_per_request=queries_per_request,
    )
    shape = qsa_score_group_max_shape(rows, cols, 512)
    assert shape is not None
    group_max = torch.full(shape, float("nan"), device="cuda")
    scores = launch_gluon_qsa_block_scores_gfx950(
        query,
        key_cache,
        table,
        requests,
        complete,
        page_size=_PAGE_SIZE,
        queries_per_request=queries_per_request,
        group_max=group_max,
    )
    valid = torch.arange(cols, device="cuda")[None, :] < complete[:, None]
    # The scores do not depend on the maxima.
    assert torch.equal(scores[valid], expected[valid])
    padded = torch.full((rows, shape[1] * _GROUP), float("-inf"), device="cuda")
    padded[:, :cols] = torch.where(valid, scores, float("-inf"))
    maxima = padded.view(rows, shape[1], _GROUP).amax(2)
    # A request's rows share its frontier (its largest complete count).
    frontier = torch.zeros(len(widths), dtype=torch.int32, device="cuda")
    frontier.scatter_reduce_(0, requests.long(), complete, "amax")
    long = frontier[requests.long()] > 32768
    assert bool(long.any())
    written = (
        torch.arange(shape[1], device="cuda")[None, :] * _GROUP < complete[:, None]
    ) & long[:, None]
    assert torch.equal(group_max[written], maxima[written])
    # Groups wholly past a row's complete blocks are not written, nor are
    # short requests' rows.
    assert bool(group_max[~written].isnan().all())


@pytest.mark.parametrize("topk", [64, 512, 1024, 2048])
@pytest.mark.parametrize(
    ("rows", "cols"), [(4, 262144), (10, 140000), (17, 60000), (33, 131072)]
)
def test_gluon_qsa_block_topk_select_with_group_maxima_matches_reference(
    rows, cols, topk
) -> None:
    generator = torch.Generator(device="cpu").manual_seed(rows + cols + topk)
    cases = _selection_rows(cols, generator)
    logits = cases.repeat(rows // cases.shape[0] + 1, 1)[:rows].cuda()
    # Long rows (from the maxima) and short ones (read whole) in one call;
    # the tail holds garbage.
    lengths = torch.tensor(
        [cols - 1001 * row if row % 3 else 32768 - 300 * row for row in range(rows)],
        dtype=torch.int32,
        device="cuda",
    )
    tail = torch.arange(cols, device="cuda")[None, :] >= lengths[:, None]
    logits.masked_fill_(tail, float("inf"))
    selected = launch_gluon_qsa_block_topk_select_gfx950(
        logits, topk, lengths=lengths, group_max=_group_maxima(logits, lengths, topk)
    )
    torch.testing.assert_close(
        selected, _reference_topk(logits, topk, lengths), rtol=0, atol=0
    )


def _group_selection_rows(cols, generator):
    """Score rows aimed at the steps of the selection from group maxima."""
    base = torch.rand(cols, generator=generator)
    rows = []
    # Ties at the threshold within and across groups: the smaller ids win.
    ties = base.clone()
    ties[5::40] = 7.0
    rows.append(ties)
    # More tied groups than the kept-group list holds (recovery).
    many = base.clone()
    many[3::16] = 7.0
    rows.append(many)
    # The top groups are full of equal scores: 16 candidates per group
    # overflow the list (recovery).
    full = base.clone()
    full.view(-1, _GROUP)[::9] = 9.0
    rows.append(full)
    # Group maxima that differ only below the bound's digits.
    close = base.clone()
    close[::16] = 5.0 + torch.arange(cols // 16) * 2.0**-21
    rows.append(close)
    # Exactly topk groups stand out, their maxima at the group's last column.
    few = base.clone()
    few[15 : 512 * 48 : 48] = 3.0 + torch.rand(512, generator=generator)
    rows.append(few)
    # Clustered high scores, like neighbouring blocks of one passage.
    cluster = base.clone()
    start = torch.randint(0, cols - 64, (300,), generator=generator)
    for offset in range(40):
        cluster[start + offset] = 2.0 + torch.rand(300, generator=generator)
    rows.append(cluster)
    # A zero majority: the bound falls in the last bucket (recovery).
    sparse = torch.zeros(cols)
    sparse[7::1000] = 1.0
    rows.append(sparse)
    # Denormals and huge scores.
    wide = base.clone() * 1e-42
    wide[11::333] = 3e38
    wide[12::4444] = float("inf")
    rows.append(wide)
    return torch.stack(rows)


@pytest.mark.parametrize("cols", [32784, 100000, 262144])
@pytest.mark.parametrize("batch", [8, 1030])
def test_gluon_qsa_block_topk_select_with_group_maxima_edge_rows(cols, batch) -> None:
    # Batches from 1024 rows run fewer warps per row.
    generator = torch.Generator(device="cpu").manual_seed(cols + batch)
    cases = _group_selection_rows(cols, generator)
    if batch > cases.shape[0]:
        cols = min(cols, 40000)
        cases = cases[:, :cols]
    logits = cases.repeat(batch // cases.shape[0] + 1, 1)[:batch].cuda()
    lengths = torch.full((batch,), cols, dtype=torch.int32, device="cuda")
    lengths[batch // 2 :] -= torch.arange(batch - batch // 2, device="cuda").int() % 15
    selected = launch_gluon_qsa_block_topk_select_gfx950(
        logits, 512, lengths=lengths, group_max=_group_maxima(logits, lengths, 512)
    )
    torch.testing.assert_close(
        selected, _reference_topk(logits, 512, lengths), rtol=0, atol=0
    )


def _dense_top_group_rows(cols, generator):
    """Score rows whose top groups hold more scores above the selection's
    bound than its candidate list does (4032): every score below 1 is in a
    group the selection must not need."""
    base = torch.rand(cols, generator=generator)
    groups = cols // _GROUP
    rows = []
    # 600 groups of 16 distinct high scores: the threshold falls inside them.
    distinct = base.clone()
    picked = torch.randperm(groups, generator=generator)[:600]
    distinct.view(-1, _GROUP)[picked] = 2.0 + torch.rand(
        (600, _GROUP), generator=generator
    )
    rows.append(distinct)
    # Equal scores across the top groups: the smaller ids win the ties.
    tied = base.clone()
    tied.view(-1, _GROUP)[picked] = 9.0
    rows.append(tied)
    # Two score levels in each top group, the threshold among the lower ties.
    levels = base.clone()
    levels.view(-1, _GROUP)[picked] = 3.0
    levels.view(-1, _GROUP)[picked[:300], ::3] = 5.0
    rows.append(levels)
    # Fewer finite candidates than topk groups' worth: NaN and -inf members.
    holes = distinct.clone()
    holes.view(-1, _GROUP)[picked, 1::2] = float("nan")
    holes.view(-1, _GROUP)[picked, 2::4] = float("-inf")
    rows.append(holes)
    return torch.stack(rows)


# Rows whose candidates overflow the list are selected from the scores of the
# kept groups alone: the scores of every group whose maximum is below the
# bound may hold anything (here +inf, which a pass over the whole row would
# select). Batches from 1024 rows run fewer warps per row.
@pytest.mark.parametrize("cols", [32784, 100000, 262144])
@pytest.mark.parametrize("batch", [6, 1030])
def test_gluon_qsa_block_topk_select_overflowing_candidates_read_kept_groups(
    cols, batch
) -> None:
    generator = torch.Generator(device="cpu").manual_seed(cols + batch)
    if batch > 1024:
        cols = min(cols, 40000)
    cases = _dense_top_group_rows(cols, generator)
    logits = cases.repeat(batch // cases.shape[0] + 1, 1)[:batch].cuda()
    lengths = torch.full((batch,), cols, dtype=torch.int32, device="cuda")
    lengths[batch // 2 :] -= torch.arange(batch - batch // 2, device="cuda").int() % 15
    group_max = _group_maxima(logits, lengths, 512)
    expected = _reference_topk(logits, 512, lengths)
    groups = cols // _GROUP
    unread = group_max[:, :groups] < 1.0
    assert int(unread.sum(1).min()) > groups - 700
    logits[:, : groups * _GROUP].view(batch, groups, _GROUP)[unread] = float("inf")
    selected = launch_gluon_qsa_block_topk_select_gfx950(
        logits, 512, lengths=lengths, group_max=group_max
    )
    torch.testing.assert_close(selected, expected, rtol=0, atol=0)


def test_gluon_qsa_block_topk_select_rejects_misshapen_group_maxima() -> None:
    logits = torch.zeros((2, 40000), device="cuda")
    lengths = torch.full((2,), 40000, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="group maxima"):
        launch_gluon_qsa_block_topk_select_gfx950(
            logits,
            512,
            lengths=lengths,
            group_max=torch.zeros((2, 2500), dtype=torch.float32, device="cuda")[:, 1:],
        )


# The selection decides from the score width and topk whether it takes group
# maxima; maxima it has no use for are an error, not dropped.
@pytest.mark.parametrize(("cols", "topk"), [(32768, 512), (262144, 4096)])
def test_gluon_qsa_block_topk_select_rejects_unused_group_maxima(cols, topk) -> None:
    assert qsa_score_group_max_shape(2, cols, topk) is None
    logits = torch.zeros((2, cols), device="cuda")
    lengths = torch.full((2,), cols, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="takes no group maxima"):
        launch_gluon_qsa_block_topk_select_gfx950(
            logits,
            topk,
            lengths=lengths,
            group_max=torch.zeros(
                (2, triton.cdiv(cols, 4 * _GROUP) * 4), device="cuda"
            ),
        )


def test_portable_select_rejects_group_maxima() -> None:
    logits = torch.zeros((2, 40000), device="cuda")
    lengths = torch.full((2,), 40000, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="takes no group maxima"):
        qsa_block_topk_select(
            logits,
            512,
            lengths=lengths,
            group_max=_group_maxima(logits, lengths, 512),
            enable_pdl=False,
            override=None,
            solution="triton",
        )


_CHUNK_PASSES = (
    gluon_qsa_block_topk_select_histogram_gfx950,
    gluon_qsa_block_topk_select_compact_gfx950,
)


class _SelectLaunches:
    """Records what the selection kernels launch: per launch of the row
    kernel whether it reads group maxima, and the chunk-pass launches."""

    def __init__(self) -> None:
        self.from_group_maxima: list[bool] = []
        self.chunk_passes = 0

    def _row_kernel(self, *args, **kwargs) -> None:
        self.from_group_maxima.append(kwargs["SCORE_GROUP"] == _GROUP)

    def _chunk_pass(self, *args, **kwargs) -> None:
        self.chunk_passes += 1

    def __enter__(self) -> "_SelectLaunches":
        gluon_qsa_block_topk_select_gfx950.add_pre_run_hook(self._row_kernel)
        for kernel in _CHUNK_PASSES:
            kernel.add_pre_run_hook(self._chunk_pass)
        return self

    def __exit__(self, *exc) -> None:
        gluon_qsa_block_topk_select_gfx950.pre_run_hooks.remove(self._row_kernel)
        for kernel in _CHUNK_PASSES:
            kernel.pre_run_hooks.remove(self._chunk_pass)


def _logits_path_topk(inputs, block_topk, queries_per_request):
    return qwen4_exp_qsa_block_topk(
        *inputs,
        page_size=_PAGE_SIZE,
        block_topk=block_topk,
        queries_per_request=queries_per_request,
        max_partial_bytes=1 << 28,
        max_logits_bytes=1 << 34,
        path="logits",
        enable_pdl=False,
        override=None,
        solution=None,
    )


# The logits path launches the selection that reads group maxima for every
# shape that has them (score widths above 32768 columns, up to 2048 selected),
# and the selection from the scores alone, with its chunk passes for small
# batches of long rows, for the others. The ids are the reference's either way.
@pytest.mark.parametrize(
    ("widths", "contexts", "queries_per_request", "block_topk", "from_maxima"),
    [
        ([4, 4], [150003, 9000], 4, 512, True),
        ([1] * 6, [140001, 4, 64, 131072, 512, 135000], 1, 512, True),
        ([2, 3, 2], [40000, 170001, 5], None, 64, True),
        ([4, 4], [262144, 524288], 4, 2048, True),
        ([520], [136000], None, 512, True),
        # Up to 32768 columns: rows are read whole.
        ([4, 4], [130000, 9000], 4, 512, False),
        ([4], [3000], 4, 512, False),
        # Fewer than topk groups in a row: no bound from the maxima.
        ([4, 4], [150003, 9000], 4, 4096, False),
    ],
)
def test_qsa_logits_path_launches_the_group_maxima_selection(
    widths, contexts, queries_per_request, block_topk, from_maxima
) -> None:
    inputs = _inputs(widths, contexts)
    complete = inputs[-1]
    rows, cols = inputs[0].shape[0], inputs[2].shape[1] * _PAGE_SIZE
    assert (qsa_score_group_max_shape(rows, cols, block_topk) is not None) == (
        from_maxima
    )
    with _SelectLaunches() as launches:
        selected = _logits_path_topk(inputs, block_topk, queries_per_request)
    assert launches.from_group_maxima == [from_maxima]
    if from_maxima:
        assert launches.chunk_passes == 0
    scores = launch_gluon_qsa_block_scores_gfx950(
        *inputs, page_size=_PAGE_SIZE, queries_per_request=queries_per_request
    )
    torch.testing.assert_close(
        selected, _reference_topk(scores, block_topk, complete), rtol=0, atol=0
    )


# The public ops: the scores return their group maxima and the logits path
# passes them to the selection, in eager calls and in a captured graph
# replayed at other contexts (a decode graph is captured at the score width
# of the longest context).
def test_qsa_logits_path_selects_alike_with_group_maxima() -> None:
    widths = [4, 4, 4]
    inputs = _inputs(widths, [150000, 150000, 150000])
    query, key_cache, table, requests, complete = inputs
    kwargs = dict(page_size=_PAGE_SIZE, queries_per_request=4, enable_pdl=False)
    names = dict(override=None, solution=None)

    scores, group_max = qsa_block_scores(*inputs, **kwargs, block_topk=512, **names)
    assert group_max.shape == qsa_score_group_max_shape(*scores.shape, 512)
    # Scores that no selection follows come without maxima.
    assert qsa_block_scores(*inputs, **kwargs, block_topk=None, **names)[1] is None
    with _SelectLaunches() as launches:
        selected = qsa_block_topk_select(
            scores,
            512,
            lengths=complete,
            group_max=group_max,
            enable_pdl=False,
            **names,
        )
    assert launches.from_group_maxima == [True]
    torch.testing.assert_close(
        selected, _reference_topk(scores, 512, complete), rtol=0, atol=0
    )

    with _SelectLaunches() as launches:
        graph, selected = capture(lambda: _logits_path_topk(inputs, 512, 4))
    # Captured once (the warmup run of the capture launches too).
    assert launches.from_group_maxima and all(launches.from_group_maxima)
    assert launches.chunk_passes == 0
    for contexts in (
        [150000, 150000, 150000],
        [400, 149000, 2100],
        [131076, 8, 140000],
    ):
        position = torch.arange(-3, 1, device="cuda").repeat(3)
        live = torch.tensor(contexts, device="cuda").repeat_interleave(4) + position
        complete.copy_(((live + 1) // 4).clamp_min(0).int())
        graph.replay()
        torch.cuda.synchronize()
        reference, _ = qsa_block_scores(*inputs, **kwargs, block_topk=None, **names)
        torch.testing.assert_close(
            selected, _reference_topk(reference, 512, complete), rtol=0, atol=0
        )


# Maxima cover the counts they were computed for: a caller selecting below
# other counts passes none and the selection reads the scores.
def test_registered_select_reads_the_scores_without_group_maxima() -> None:
    inputs = _inputs([4], [150000])
    complete = inputs[-1]
    scores, _ = qsa_block_scores(
        *inputs,
        page_size=_PAGE_SIZE,
        queries_per_request=4,
        block_topk=512,
        enable_pdl=False,
        override=None,
        solution=None,
    )
    shorter = (complete - 9000).contiguous()
    with _SelectLaunches() as launches:
        selected = qsa_block_topk_select(
            scores,
            512,
            lengths=shorter,
            group_max=None,
            enable_pdl=False,
            override=None,
            solution=None,
        )
    assert launches.from_group_maxima == [False]
    assert launches.chunk_passes > 0
    torch.testing.assert_close(
        selected, _reference_topk(scores, 512, shorter), rtol=0, atol=0
    )


def test_gluon_qsa_group_maxima_do_not_recompile_per_batch() -> None:
    def run(width, requests, context):
        query, key_cache, table, owners, complete = _inputs(
            [width] * requests, [context] * requests
        )
        cols = table.shape[1] * _PAGE_SIZE
        group_max = torch.empty(
            qsa_score_group_max_shape(query.shape[0], cols, 512), device="cuda"
        )
        scores = launch_gluon_qsa_block_scores_gfx950(
            query,
            key_cache,
            table,
            owners,
            complete,
            page_size=_PAGE_SIZE,
            queries_per_request=width,
            group_max=group_max,
        )
        launch_gluon_qsa_block_topk_select_gfx950(
            scores, 512, lengths=complete, group_max=group_max
        )

    run(4, 2, 160000)
    run(1, 2, 160000)
    with assert_no_triton_compile(
        gluon_qsa_block_scores_gfx950, gluon_qsa_block_topk_select_gfx950
    ):
        for width, requests, context in (
            (4, 5, 160000),
            (1, 9, 160000),
            (4, 1, 160000),
        ):
            run(width, requests, context)


# The streamed selection passes each row chunk's group maxima along: long
# rows (a prefill at a long context), a chunk boundary inside the request and
# a short last chunk select what the one-pass selection without maxima does.
@pytest.mark.parametrize("budget_rows", [7, 64, 1100])
def test_gluon_qsa_block_topk_stream_selects_long_rows_alike(budget_rows) -> None:
    inputs = _inputs([1200, 4], [150000, 139000])
    num_blocks = inputs[2].shape[1] * _PAGE_SIZE
    selected = launch_gluon_qsa_block_topk_stream_gfx950(
        *inputs,
        page_size=_PAGE_SIZE,
        block_topk=512,
        max_partial_bytes=budget_rows * num_blocks * 4,
    )
    scores = launch_gluon_qsa_block_scores_gfx950(
        *inputs, page_size=_PAGE_SIZE, queries_per_request=None
    )
    expected = launch_gluon_qsa_block_topk_select_gfx950(
        scores, 512, lengths=inputs[-1]
    )
    torch.testing.assert_close(selected, expected, rtol=0, atol=0)
    with assert_no_triton_compile(
        gluon_qsa_block_topk_select_histogram_gfx950,
        gluon_qsa_block_topk_select_compact_gfx950,
    ):
        # No chunk passes, whatever the last chunk's rows.
        launch_gluon_qsa_block_topk_stream_gfx950(
            *inputs,
            page_size=_PAGE_SIZE,
            block_topk=512,
            max_partial_bytes=(budget_rows + 3) * num_blocks * 4,
        )


# Startup runs the indexer at short contexts only (a prefill's score width
# follows its context), while group maxima, and the chunk passes of small
# batches without them, start at 32768 blocks: the startup warmup compiles
# those kernels too, so the first long context compiles nothing.
def test_qsa_indexer_warmup_covers_long_contexts() -> None:
    def run(context):
        # Page counts of one alignment class (16 and 640).
        stream_inputs = _inputs([300, 4], [context, context])
        qsa_block_topk_stream(
            *stream_inputs,
            page_size=_PAGE_SIZE,
            block_topk=512,
            queries_per_request=None,
            max_partial_bytes=3 << 29,
            enable_pdl=False,
            solution=None,
            override=None,
        )
        inputs = _inputs([4, 4], [context, context])
        complete = inputs[-1]
        scores, group_max = qsa_block_scores(
            *inputs,
            page_size=_PAGE_SIZE,
            queries_per_request=4,
            block_topk=512,
            enable_pdl=False,
            override=None,
            solution=None,
        )
        # With their maxima long rows select from them; without, they take
        # the chunk passes.
        for maxima in (group_max, None):
            qsa_block_topk_select(
                scores,
                512,
                lengths=complete,
                group_max=maxima,
                enable_pdl=False,
                override=None,
                solution=None,
            )

    def warm():
        with kernel_warmup(enabled=True):
            run(3584)

    assert_warmup_covers(
        (
            gluon_qsa_block_scores_gfx950,
            gluon_qsa_block_topk_select_gfx950,
            gluon_qsa_block_topk_select_histogram_gfx950,
            gluon_qsa_block_topk_select_compact_gfx950,
        ),
        warm,
        run,
        (163328, 3584),
    )
