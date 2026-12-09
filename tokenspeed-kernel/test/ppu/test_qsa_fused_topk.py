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

import gc

import pytest
import torch
from tokenspeed_kernel.ops.attention.qsa import (
    qsa_block_scores,
    qsa_block_topk_select,
    qwen4_exp_qsa_block_topk,
)
from tokenspeed_kernel.ops.attention.qsa.triton import (
    _qwen4_exp_qsa_score_blocks_kernel,
    _qwen4_exp_qsa_stream_block_topk_kernel,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile, assert_warmup_covers, move_pages_past_int32

if current_platform().is_ppu:
    from tokenspeed_kernel_ppu.ops.attention.qsa.topk import fused_prefill_into

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU")


def select(scores, lengths):
    return qsa_block_topk_select(
        scores, 512, lengths=lengths, enable_pdl=False, solution="ppu", override=None
    )


def assert_topk(scores, lengths, ids):
    assert ids.dtype == torch.int32
    assert ids.shape == (scores.shape[0], 512)
    for row, n in enumerate(lengths.tolist()):
        n = min(scores.shape[1], max(n, 0))
        k = min(n, 512)
        selected = ids[row, :k].long()
        assert ((0 <= selected) & (selected < n)).all()
        assert ids[row, k:].eq(-1).all()
        assert len(selected.unique()) == k
        expected = scores[row, :n].topk(k).values
        torch.testing.assert_close(
            scores[row, selected].sort(descending=True).values,
            expected,
            atol=0,
            rtol=0,
            equal_nan=True,
        )


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_graph_ragged_and_overflow(dtype):
    width = 32768
    storage = torch.randn(11, width * 2 + 1, device="cuda")
    scores = storage[:, 1::2]
    # More than 4096 distinct FP32 values in a single coarse bucket.
    ramp = 1 + torch.arange(width, device="cuda") / 8388608
    scores[0] = ramp
    scores[1] = -ramp
    scores[2] = 0
    scores[3, :8192] = ramp[:8192]
    scores[3, 8192:8500] = 2
    scores[3, 8500:] = -1
    # Exercise both sides of the candidate buffer capacity with exact cutoffs.
    scores[4:6] = ramp
    lens_store = torch.empty(22, dtype=dtype, device="cuda")
    lengths = lens_store[1::2]
    lengths.copy_(
        torch.tensor([width, width, width, width, 4096, 4097, 0, 1, 511, 512, 513])
    )
    assert_topk(scores, lengths, select(scores, lengths))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = select(scores, lengths)
    lengths[0] = 511
    lengths[-1] = width
    graph.replay()
    assert_topk(scores, lengths, result)


@pytest.mark.parametrize(
    ("width", "frontier"),
    [
        (516, 513),
        (4096, 4095),
        (8192, 8192),
        (35136, 31019),
        (39040, 38777),
        (63040, 62745),
        (67072, 66887),
    ],
)
def test_fp32_cutoffs_and_ragged_vector_tails(width, frontier):
    generator = torch.Generator(device="cuda").manual_seed(89)
    scores = torch.randn(8, width, generator=generator, device="cuda")
    lengths = torch.full((8,), frontier, dtype=torch.int32, device="cuda")
    # Straddle a magnitude prefix by one ULP on either side. Negative bins
    # run in reverse order, so the 512th value exercises the other endpoint.
    for row, boundary in enumerate((1.015625, -1.015625)):
        value = torch.tensor(boundary)
        around = torch.stack(
            (
                torch.nextafter(value, torch.tensor(-torch.inf)),
                value,
                torch.nextafter(value, torch.tensor(torch.inf)),
            )
        )
        scores[row].fill_(boundary - 1)
        scores[row, :509] = boundary + 1
        scores[row, 509:515] = around.repeat(2).to(device=scores.device)
    scores[2, 1::103] = torch.inf
    scores[3, 1::107] = torch.nan
    scores[4, 2::101] = -torch.tensor(torch.nan)
    scores[5].fill_(-torch.inf)
    scores[5, frontier - 1] = 1
    scores[6].fill_(0)
    scores[6, frontier - 1] = 1
    scores[7] = 1 + torch.arange(width, device="cuda") / (1 << 23)
    scores[:, frontier:] = torch.inf
    assert_topk(scores, lengths, select(scores, lengths))


@pytest.mark.parametrize("width", [32768, 32772, 35136, 36864, 39040, 63040])
def test_select_dense_and_scattered_boundary_candidates(width):
    # 511 strict winners plus 256 scores in the cutoff bin can occupy 767
    # different four-score vectors, or far fewer vectors with multiple hits.
    lengths = torch.tensor([width - 1, width - 2, width - 3], device="cuda")
    scores = torch.full((3, width), -4.0, device=lengths.device)
    scores[:, 1] = -5.0
    ramp = 1 + torch.arange(256, device=scores.device) / (1 << 23)
    for row, frontier in enumerate(lengths.tolist()):
        if row == 0:
            # Spread distinct vectors across the row, including the scalar tail.
            indices = torch.arange(767, device=scores.device) * (
                (frontier // 767) // 4 * 4
            )
        else:
            # Vary how many winners share each four-score vector.
            indices = torch.arange(767, device=scores.device) * row
        indices[-1] = frontier - 1
        scores[row, indices[:511]] = 3
        scores[row, indices[511:]] = ramp if row < 2 else 1
        scores[row, frontier:] = torch.inf

    assert_topk(scores, lengths, select(scores, lengths))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = select(scores, lengths)
    # The 32,772-column case crosses the 32,768-score boundary at replay.
    lengths -= 5
    graph.replay()
    assert_topk(scores, lengths, result)


def test_vector_selector_large_row_stride():
    if torch.cuda.mem_get_info()[0] < 9 * 1024**3:
        pytest.skip("three FP32 rows crossing 2**31 elements require 9 GiB free")
    rows, width, stride = 3, 8192, (1 << 30) + 64
    scores = torch.empty_strided((rows, width), (stride, 1), device="cuda")
    values = torch.arange(width, dtype=scores.dtype, device=scores.device)
    scores[0] = values
    scores[1] = -values
    scores[2] = values.roll(730)
    lengths = torch.tensor([width, width - 1, width - 3], device=scores.device)
    assert_topk(scores, lengths, select(scores, lengths))


@pytest.mark.parametrize("rows, cols", [(0, 1024), (3, 0)])
def test_empty(rows, cols):
    scores = torch.empty((rows, cols), device="cuda")
    lengths = torch.zeros(rows, dtype=torch.int32, device="cuda")
    assert_topk(scores, lengths, select(scores, lengths))


def test_sampled_topk_with_skewed_rows_and_masked_outliers():
    # Put the largest values in short intervals, broad plateaus, or a periodic
    # pattern. Sampling can underestimate or overestimate the surviving count.
    width = 35017
    col = torch.arange(width, device="cuda")
    scores = torch.stack(
        [
            col.float().remainder(257),
            torch.where(col < 28000, -col.float(), col.float()),
            torch.where(col.remainder(31) == 0, col.float() + 50000, -col.float()),
            torch.where(col < 8192, col.float(), 1e8),
            torch.where(col < 29000, 2.0, 3.0),
        ]
    )
    lengths = torch.tensor([width, width - 128, width, 8192, width], device="cuda")
    assert_topk(scores, lengths, select(scores, lengths))


def test_tied_overflow_with_outliers():
    scores = torch.zeros(4, 32768, device="cuda")
    scores[3, 1001] = 8
    scores[1:3, :27000] = -1
    scores[2, -100:] = 1
    lengths = torch.full(
        (scores.size(0),), scores.size(1), dtype=torch.int32, device="cuda"
    )
    assert_topk(scores, lengths, select(scores, lengths))


def test_int64_frontiers_are_clamped_before_narrowing():
    scores = torch.randn(2, 1027, device="cuda")
    lengths = torch.tensor([1 << 34, -(1 << 34)], device="cuda")
    assert_topk(scores, lengths, select(scores, lengths))


@pytest.mark.parametrize("cols", [1 << 26, 1 << 27])
def test_streamed_topk_recovers_long_row_tail(cols):
    # 2**26 * 32 first overflows int32; at 2**27 the old HGCC build
    # actually dropped the last warp's winners even with optimizations on.
    rows, page_size = 17, 512
    query = torch.ones(rows, 4, 128, device="cuda", dtype=torch.bfloat16)
    keys = query.new_zeros((2 * page_size, 1, 128))
    keys[page_size:, 0, 0] = 1
    table = torch.zeros(1, cols // page_size, device=query.device, dtype=torch.int32)
    table[0, -1] = 1
    owners = table.new_zeros((rows,))
    lengths = torch.zeros_like(owners)
    lengths[-1] = cols

    # Only 32 of the sampled scores are positive. The 64th is zero, so
    # every column qualifies and the live row overflows the candidate buffer.
    # Sixteen empty rows supply space for one exact recovery row plus its header.
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        ids = qwen4_exp_qsa_block_topk(
            query,
            keys,
            table,
            owners,
            lengths,
            page_size=page_size,
            block_topk=512,
            queries_per_request=rows,
            max_partial_bytes=rows * (cols // 16) * 4 + (1 << 20),
            max_logits_bytes=0,
            path="stream",
            enable_pdl=False,
            solution="ppu",
            override=None,
        )
        torch.cuda.synchronize()
    assert any(
        "select_failed" in event.name
        for event in profile.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ), "expected the native failed-row selector"
    expected = torch.full((rows, 512), -1, dtype=torch.int32)
    expected[-1] = torch.arange(cols - 512, cols, dtype=torch.int32)
    torch.testing.assert_close(ids.cpu().sort().values, expected)


@pytest.mark.parametrize("uniform,dtype", [(6, torch.bfloat16), (None, torch.float16)])
def test_streamed_topk_across_request_and_tile_boundaries(uniform, dtype):
    # The ten-row budget cuts through the second request, leaving a partial tile.
    rows, pages, page_size, dim = 12, 65, 16, 64
    cols = pages * page_size
    q = torch.randn(rows, 4, dim, dtype=dtype, device="cuda")
    keys = torch.randn(2 * cols, 1, dim, dtype=dtype, device="cuda")
    table = torch.randperm(2 * pages, device="cuda", dtype=torch.int32).view(2, pages)
    owners = torch.arange(rows, device="cuda", dtype=torch.int32)
    owners = owners // 6 if uniform else owners % 2
    lengths = torch.tensor(
        [0, 1, 511, 512, 513, 603, 880, 1001, 33, 55, 832, cols], device="cuda"
    )

    def run():
        return qwen4_exp_qsa_block_topk(
            q,
            keys,
            table,
            owners,
            lengths,
            page_size=page_size,
            block_topk=512,
            queries_per_request=uniform,
            max_partial_bytes=10 * cols * 4,
            max_logits_bytes=0,
            path="auto",
            enable_pdl=False,
            solution="ppu",
            override=None,
        )

    def check(ids):
        # Use the same dot-product accumulation as the logits path, then check the
        # exact score multiset against torch.topk for every valid frontier.
        scores = qsa_block_scores(
            q,
            keys,
            table,
            owners,
            lengths,
            page_size=page_size,
            queries_per_request=uniform,
            enable_pdl=False,
            solution="triton",
            override=None,
        )
        assert_topk(scores, lengths, ids)

    check(run())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    lengths.copy_(lengths.flip(0))
    table.copy_(table.flip(0))
    graph.replay()
    check(result)


@pytest.mark.parametrize(
    "dtype,heads", [(torch.bfloat16, 4), (torch.float16, 3), (torch.float8_e4m3fn, 4)]
)
def test_grouped_scores_follow_request_pages_and_row_frontiers(dtype, heads):
    page_size, pages, dim = 16, 257, 128
    cols = page_size * pages
    q = torch.randint(-3, 4, (128, heads, dim), device="cuda").to(dtype)
    keys = torch.randint(-3, 4, (2 * cols, 1, dim), device="cuda").to(dtype)
    table = torch.randperm(2 * pages, device="cuda", dtype=torch.int32).view(2, pages)
    row = torch.arange(q.size(0), device="cuda", dtype=torch.int32)
    lengths = cols - row
    lengths[::13] = 0
    lengths[1::13] = 513

    def score(width):
        rows = 2 * width
        return qsa_block_scores(
            q[:rows],
            keys,
            table,
            row[:rows] // width,
            lengths[:rows],
            page_size=page_size,
            queries_per_request=width,
            enable_pdl=False,
            solution="triton",
            override=None,
        )

    with kernel_warmup(enabled=True):
        score(4)
    columns = torch.arange(cols)
    slots = (
        table.cpu()[:, columns // page_size].long() * page_size + columns % page_size
    )
    reference_keys = keys.cpu().float()[slots, 0].transpose(1, 2)
    reference_queries = q.cpu().float()
    frontiers = lengths.cpu()
    with assert_no_triton_compile(_qwen4_exp_qsa_score_blocks_kernel):
        # 18, 21 and 25 rows per request also exercise groups of 6, 7 and 5
        # above the launcher's small-grid cutoff.
        for width in (3, 4, 5, 6, 7, 8, 18, 21, 24, 25, 48, 64):
            actual = score(width).cpu().view(2, width, cols)
            queries = reference_queries[: 2 * width].reshape(2, width * heads, dim)
            dots = queries @ reference_keys
            expected = dots.clamp_min_(0).view(2, width, heads, cols).sum(2)
            valid = columns < frontiers[: 2 * width].view(2, width, 1)
            torch.testing.assert_close(actual[valid], expected[valid], rtol=0, atol=0)


@pytest.mark.parametrize("width,page_size", [(3, 32), (4, 64), (5, 96)])
def test_fp8_grouped_scores_replay(width, page_size):
    pages = 37
    cols = pages * page_size
    query = torch.randn(2 * width, 4, 128, device="cuda").to(torch.float8_e4m3fn)
    keys = torch.randn(2 * pages, page_size, 1, 128, device="cuda").to(query.dtype)
    table = torch.arange(2 * pages, device="cuda", dtype=torch.int32).view(2, pages)
    (keys,), table = move_pages_past_int32((keys,), table)
    keys = keys.flatten(0, 1)[:-7]  # The last physical page is partial.
    owners = torch.arange(2, device="cuda", dtype=torch.int32).repeat_interleave(width)
    lengths = cols - 7 - torch.arange(2 * width, device="cuda", dtype=torch.int32)
    lengths[:width] = 0

    def score(solution, run=width):
        return qsa_block_scores(
            query,
            keys,
            table,
            owners,
            lengths,
            page_size=page_size,
            queries_per_request=run,
            enable_pdl=False,
            solution=solution,
            override=None,
        )

    def check(actual):
        expected = score("triton")
        live = torch.arange(cols, device="cuda") < lengths[:, None]
        torch.testing.assert_close(actual[live], expected[live], rtol=0, atol=0)

    def warm():
        with kernel_warmup(enabled=True):
            score(None)

    assert_warmup_covers(
        [_qwen4_exp_qsa_score_blocks_kernel],
        warm,
        lambda run: score(None, run),
        (1, None),
    )
    check(score("ppu"))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scores = score("ppu")
    owners.copy_(owners.flip(0))
    lengths[:width] = 513
    lengths[-1] = 0
    graph.replay()
    check(scores)


@pytest.mark.parametrize("tile_rows", [37, 105])
@pytest.mark.parametrize("overflow", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_native_prefill_ragged_groups_and_repair(tile_rows, overflow, dtype):
    torch.manual_seed(913)
    rows, cols, page_size = 105, 8192, 64
    q = torch.randint(-2, 3, (rows, 4, 128), device="cuda").to(torch.bfloat16)
    keys = torch.randint(-2, 3, (4 * cols, 1, 128), device="cuda").to(q.dtype)
    if overflow:
        # All columns tie above the sampled cutoff, overflowing every long row.
        q.fill_(1)
        keys.fill_(1)
    q, keys = q.to(dtype), keys.to(dtype)
    table = torch.randperm(4 * cols // page_size, device="cuda", dtype=torch.int32)
    table = table.view(4, -1)
    owners = torch.repeat_interleave(
        torch.arange(4, device="cuda", dtype=torch.int32),
        torch.tensor([1, 31, 33, 40], device="cuda"),
    )
    lengths = torch.full_like(owners, cols)
    lengths[:5] = torch.tensor([0, 1, 511, 512, 513], device="cuda")
    output = torch.empty((rows, 512), device="cuda", dtype=torch.int32)
    # A 37-row scratch tile cuts a request and restarts grouping at its own row zero.
    budget = tile_rows * ((cols // 16) * 4 + 4096 * 8 + 8)

    def run():
        fused_prefill_into(
            q, keys, table, owners, lengths, output, page_size, None, budget
        )

    def check():
        scores = qsa_block_scores(
            q,
            keys,
            table,
            owners,
            lengths,
            page_size=page_size,
            queries_per_request=None,
            enable_pdl=False,
            solution="triton",
            override=None,
        )
        assert_topk(scores, lengths, output)

    run()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    owners.copy_(owners.roll(7))
    lengths.copy_(lengths.flip(0))
    graph.replay()
    check()


@pytest.mark.parametrize(
    "requests,solution", [(1, "ppu"), (2, "ppu"), (1, "triton"), (1, None)]
)
def test_streamed_topk_without_query_width(requests, solution):
    rows, cols = (512, 8192) if solution is None else (36, 2048)
    page_size = 64
    query = torch.randint(-2, 3, (rows, 4, 128), device="cuda").to(torch.float8_e4m3fn)
    keys = torch.randint(-2, 3, (requests * cols, 1, 128), device="cuda").to(
        query.dtype
    )
    pages = torch.randperm(
        requests * cols // page_size, device="cuda", dtype=torch.int32
    )
    pages = pages.view(requests, -1)
    owners = torch.arange(rows, device="cuda", dtype=torch.int32) % requests
    lengths = torch.linspace(0, cols, rows, device="cuda").int()
    scores = qsa_block_scores(
        query,
        keys,
        pages,
        owners,
        lengths,
        page_size=page_size,
        queries_per_request=None,
        enable_pdl=False,
        solution="triton",
        override=None,
    )

    def run(n, path="stream"):
        ids = qwen4_exp_qsa_block_topk(
            query[:n],
            keys,
            pages,
            owners[:n],
            lengths[:n],
            page_size=page_size,
            block_topk=512,
            queries_per_request=None,
            max_partial_bytes=32 << 20,
            max_logits_bytes=32 << 20,
            path=path,
            enable_pdl=False,
            solution=solution,
            override=None,
        )
        if solution == "triton":
            # Portable streaming leaves IDs unordered, including the -1 padding.
            ids = ids.sort(dim=1, descending=True).values
        assert_topk(scores[:n], lengths[:n], ids)

    if solution == "triton":
        # One startup shape must cover odd, twice-odd and four-aligned row counts.
        assert_warmup_covers(
            [_qwen4_exp_qsa_stream_block_topk_kernel], lambda: run(33), run, (34, 36)
        )
    elif solution is None:
        # Logits fit the budget, but only the native kernel can infer K reuse.
        assert_warmup_covers(
            [
                _qwen4_exp_qsa_score_blocks_kernel,
                _qwen4_exp_qsa_stream_block_topk_kernel,
            ],
            lambda: run(rows),
            lambda n: run(n, "auto"),
            (rows,),
        )
    else:
        run(33)


def test_streamed_topk_budget_and_dynamic_rows():
    cols = 1024
    q = torch.randn(9, 4, 64, device="cuda", dtype=torch.bfloat16)
    keys = torch.randn(cols, 1, 64, device="cuda", dtype=q.dtype)
    table = torch.arange(cols // 16, device="cuda", dtype=torch.int32)[None]
    owners = torch.zeros(9, device="cuda", dtype=torch.int32)
    lengths = torch.arange(9, device="cuda", dtype=torch.int32) + 3

    def run(rows, budget):
        return qwen4_exp_qsa_block_topk(
            q[:rows],
            keys,
            table,
            owners[:rows],
            lengths[:rows],
            page_size=16,
            block_topk=512,
            queries_per_request=None,
            max_partial_bytes=budget,
            max_logits_bytes=0,
            path="auto",
            enable_pdl=False,
            solution=None,
            override=None,
        )

    # The zero-scratch implementation admits the same rows as the native selector.
    expected = run(9, 0)
    run(5, 9 * cols * 4)
    with assert_no_triton_compile(_qwen4_exp_qsa_score_blocks_kernel):
        for rows in (3, 7, 9):
            torch.testing.assert_close(run(rows, 9 * cols * 4), expected[:rows])


def test_streamed_topk_large_query_stride_and_release():
    if torch.cuda.mem_get_info()[0] < 5 * (1 << 30):
        pytest.skip("a BF16 strided query crossing 2**31 elements needs 5 GiB free")

    def cycle():
        cols, stride = 640, (1 << 30) + 256
        q = torch.empty_strided(
            (3, 4, 64), (stride, 64, 1), device="cuda", dtype=torch.bfloat16
        )
        q.normal_()
        keys = torch.randn(cols, 1, 64, device="cuda", dtype=q.dtype)
        table = torch.arange(cols // 16, device="cuda", dtype=torch.int32)[None]
        owners = torch.zeros(3, device="cuda", dtype=torch.int32)
        lengths = torch.full_like(owners, cols)
        opts = dict(
            page_size=16,
            block_topk=512,
            queries_per_request=3,
            max_partial_bytes=3 * cols * 4,
            max_logits_bytes=0,
            path="auto",
            enable_pdl=False,
            solution="ppu",
            override=None,
        )
        actual = qwen4_exp_qsa_block_topk(q, keys, table, owners, lengths, **opts)
        expected = qwen4_exp_qsa_block_topk(
            q.contiguous(), keys, table, owners, lengths, **opts
        )
        torch.testing.assert_close(actual.sort().values, expected.sort().values)

    for _ in range(2):
        cycle()
        gc.collect()
        torch.cuda.empty_cache()
        ordinary = sum(
            s["total_size"]
            for s in torch.cuda.memory_snapshot()
            if tuple(s["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0
