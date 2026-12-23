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

from __future__ import annotations

from contextlib import nullcontext

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

if not current_platform().is_blackwell:
    pytest.skip(
        "CuTe DSL QSA stream top-k requires NVIDIA Blackwell",
        allow_module_level=True,
    )

import tokenspeed_kernel.thirdparty.cute_dsl.qsa_stream_topk as stream_topk
from tokenspeed_kernel.ops.attention.qsa import (
    qsa_block_topk_stream,
    qwen4_exp_qsa_block_topk,
)
from tokenspeed_kernel.ops.attention.qsa.cute_dsl import (
    can_use_cute_dsl_qwen4_exp_qsa_block_topk,
)
from tokenspeed_kernel.thirdparty.cute_dsl.qsa_stream_topk import (
    kernel as cute_dsl_qsa_stream_topk,
)


@pytest.mark.parametrize(
    ("pages", "rows", "max_partial_bytes", "expected"),
    [
        pytest.param(
            80,
            8,
            32 * 1024 * 1024,
            True,
            id="small-partial-second-tile",
        ),
        pytest.param(81, 8, 32 * 1024 * 1024, True, id="long-small-grid"),
        pytest.param(128, 64, 32 * 1024 * 1024, True, id="long-populated-grid"),
        pytest.param(
            128,
            64,
            64 * 512 * 8,
            True,
            id="long-with-small-partial-budget",
        ),
        pytest.param(
            1024,
            16384,
            32 * 1024 * 1024,
            True,
            id="prefill-256k-capacity",
        ),
        pytest.param(1024, 16384, 0, True, id="prefill-without-partial-budget"),
        pytest.param(1025, 16384, 0, True, id="prefill-with-mtp-padding"),
        pytest.param(
            1025,
            4,
            32 * 1024 * 1024,
            True,
            id="decode-with-mtp-padding",
        ),
        pytest.param(2048, 16384, 0, True, id="prefill-512k-capacity"),
        pytest.param(2049, 16384, 0, False, id="unsupported-capacity"),
    ],
)
def test_cute_dsl_qsa_stream_topk_dispatch_boundary(
    device: str,
    pages: int,
    rows: int,
    max_partial_bytes: int,
    expected: bool,
) -> None:
    query = torch.empty(rows, 4, 128, device=device, dtype=torch.bfloat16)
    key_cache = torch.empty(
        pages * 64,
        1,
        128,
        device=device,
        dtype=torch.bfloat16,
    )
    page_table = torch.arange(
        pages,
        device=device,
        dtype=torch.int32,
    ).unsqueeze(
        0,
    )
    request_indices = torch.zeros(rows, device=device, dtype=torch.int32)
    complete_blocks = torch.full(
        (rows,),
        pages * 64,
        device=device,
        dtype=torch.int32,
    )

    assert (
        can_use_cute_dsl_qwen4_exp_qsa_block_topk(
            query,
            key_cache,
            page_table,
            request_indices,
            complete_blocks,
            page_size=64,
            block_topk=512,
            queries_per_request=rows,
            max_partial_bytes=max_partial_bytes,
        )
        is expected
    )


def _reference_scores(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    page_size: int,
) -> torch.Tensor:
    offsets = torch.arange(page_size, device=query.device)
    slots = (
        page_table[request_indices.long()].long().unsqueeze(2) * page_size
        + offsets.view(1, 1, -1)
    ).flatten(1)
    keys = key_cache[slots, 0].float()
    scores = torch.einsum("rhd,rnd->rhn", query.float(), keys)
    scores = scores.clamp_min_(0).sum(dim=1)
    logical_blocks = torch.arange(scores.shape[1], device=query.device)
    return scores.masked_fill(
        logical_blocks.unsqueeze(0) >= complete_blocks.unsqueeze(1),
        -float("inf"),
    )


def _assert_valid_selection(
    selected: torch.Tensor, complete: torch.Tensor, capacity: int
) -> None:
    expected_count = complete.clamp(0, min(capacity, selected.shape[1])).long()
    torch.testing.assert_close((selected >= 0).sum(1), expected_count)
    assert bool((selected >= -1).all())
    assert bool(((selected < complete[:, None]) | (selected < 0)).all())
    ordered = selected.sort(1).values
    assert bool(((ordered[:, 1:] != ordered[:, :-1]) | (ordered[:, 1:] < 0)).all())


def _assert_matches_reference(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    selected: torch.Tensor,
    page_size: int,
    block_topk: int,
) -> None:
    scores = _reference_scores(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        page_size,
    )
    selected_scores = torch.gather(scores, 1, selected.clamp_min(0).long())
    selected_scores.masked_fill_(selected < 0, -float("inf"))
    expected_scores = torch.full_like(selected_scores, -float("inf"))
    count = min(block_topk, scores.shape[1])
    expected_scores[:, :count] = torch.topk(scores, count, dim=1).values
    torch.testing.assert_close(
        selected_scores.sort(dim=1, descending=True).values,
        expected_scores,
        rtol=1e-5,
        atol=1e-4,
    )
    _assert_valid_selection(selected, complete_blocks, scores.shape[1])


# test_qsa_pdl replays these layouts with int64 requests under both PDL modes.
@pytest.mark.parametrize(
    ("request_dtype", "enable_pdl"), [(torch.int32, False), (torch.int64, True)]
)
@pytest.mark.parametrize(
    ("lengths", "pages", "uniform", "algorithm"),
    [
        pytest.param([129], 9, True, "prefill", id="uniform-prefill-tail"),
        pytest.param([65, 65], 64, True, "dense", id="uniform-dense-tails"),
        pytest.param(
            [67, 67],
            129,
            True,
            "overlap",
            id="uniform-overlap-tails",
        ),
        pytest.param([1] * 129, 9, True, "prefill", id="uniform-singletons"),
        pytest.param(
            [3, 61, 67, 7, 1],
            9,
            False,
            "prefill",
            id="ragged-prefill",
        ),
        pytest.param([65, 72, 9], 64, False, "dense", id="ragged-dense"),
        pytest.param([127, 1, 9], 129, False, "overlap", id="ragged-overlap"),
        pytest.param(
            [3, 2, 1], 1024, False, "overlap", id="ragged-decode-zero-scratch"
        ),
    ],
)
def test_stream_topk_request_tails_and_ragged_graph_replay(
    device, lengths, pages, uniform, algorithm, request_dtype, enable_pdl
):
    torch.manual_seed(163)
    rows = sum(lengths)
    capacity = pages * 64
    query = torch.randn(
        rows,
        5,
        128,
        device=device,
        dtype=torch.bfloat16,
    )[:, :4]
    keys = torch.randn(
        (len(lengths) * pages + 1) * 64,
        1,
        128,
        device=device,
        dtype=torch.bfloat16,
    )
    keys[:64].fill_(float("nan"))
    table = torch.empty(
        (len(lengths), pages + 3),
        device=device,
        dtype=torch.int32,
    )
    table = table[:, :pages]
    table.copy_(
        torch.randperm(len(lengths) * pages, device=device).reshape(
            len(lengths),
            pages,
        )
        + 1
    )
    original_requests = torch.arange(
        len(lengths), device=device, dtype=request_dtype
    ).repeat_interleave(torch.tensor(lengths, device=device))
    requests = original_requests.clone()
    complete = torch.full((rows,), capacity, device=device, dtype=torch.int32)

    def invoke():
        return qsa_block_topk_stream(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=lengths[0] if uniform else None,
            max_partial_bytes=0,
            enable_pdl=enable_pdl,
            solution="cute_dsl",
            override=None,
        )

    selected = invoke()
    config = stream_topk._stream_config(
        rows,
        capacity,
        lengths[0] if uniform else None,
        0,
        sm_count=current_platform().sm_count,
        key_dtype=keys.dtype,
    )
    assert config is not None
    assert config.algorithm == algorithm
    assert config.group_layout == ("uniform" if uniform else "ragged")
    assert (
        query.device.index,
        request_dtype,
        enable_pdl,
        config,
    ) in stream_topk._COMPILED
    _assert_matches_reference(
        query,
        keys,
        table,
        requests,
        complete,
        selected,
        64,
        512,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = invoke()
    row_ids = torch.arange(rows, device=device)
    frontiers = torch.tensor(
        [0, 1, 63, 511, 512, 513, capacity - 1, capacity],
        device=device,
        dtype=torch.int32,
    )
    for step in range(3):
        # A ragged graph must refresh ownership boundaries as well as lengths.
        # Rolling also gives a request multiple non-adjacent runs.
        if not uniform:
            requests.copy_(original_requests.roll(step + 1))
        complete.copy_(frontiers[(row_ids + step) % frontiers.numel()])
        query.normal_()
        graph.replay()
        _assert_matches_reference(
            query, keys, table, requests, complete, selected, 64, 512
        )


@pytest.mark.parametrize("uniform", [False, True])
def test_stream_topk_grouped_tails_reuse_compilation(
    device,
    monkeypatch,
    uniform,
):
    monkeypatch.setattr(stream_topk, "_COMPILED", {})
    compile_count = 0
    original_compile = stream_topk._compile

    def counted_compile(*args):
        nonlocal compile_count
        compile_count += 1
        return original_compile(*args)

    monkeypatch.setattr(stream_topk, "_compile", counted_compile)
    layouts = (
        [([65, 65], 65), ([129], 80), ([67, 67, 67], 100)]
        if uniform
        else [([64, 66], 65), ([8, 129, 1], 80), ([129, 5, 67], 100)]
    )
    torch.manual_seed(167)
    for lengths, pages in layouts:
        rows = sum(lengths)
        query = torch.randn(rows, 5, 256, device=device, dtype=torch.bfloat16)[
            :, :4, :128
        ]
        keys = torch.randn(
            pages * 64,
            1,
            128,
            device=device,
            dtype=torch.bfloat16,
        )
        table = torch.arange(
            pages,
            device=device,
            dtype=torch.int32,
        )[
            None
        ].repeat(len(lengths), 1)
        requests = torch.arange(
            len(lengths), device=device, dtype=torch.int32
        ).repeat_interleave(torch.tensor(lengths, device=device))
        complete = torch.linspace(0, pages * 64, rows, device=device).int()
        selected = cute_dsl_qsa_stream_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=lengths[0] if uniform else None,
            max_partial_bytes=0,
            enable_pdl=False,
        )
        _assert_matches_reference(
            query, keys, table, requests, complete, selected, 64, 512
        )
        configs = [key[-1] for key in stream_topk._COMPILED]
        assert len(configs) == 1
        assert configs[0].algorithm == "overlap"
        assert configs[0].group_layout == ("uniform" if uniform else "ragged")
    assert compile_count == 1


# Request-id loads are layout independent; grouped_tails_reuse covers int32 reuse.
@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize(
    ("page_counts", "small_grid", "algorithm"),
    [
        pytest.param((9, 16, 24, 32), False, "prefill", id="prefill"),
        pytest.param((33, 40, 56, 64), False, "dense", id="dense"),
        pytest.param((65, 80, 100, 128), False, "overlap", id="overlap"),
        pytest.param((129, 160, 200, 256), True, "split", id="split"),
    ],
)
def test_cute_dsl_qsa_stream_topk_reuses_compile_across_layouts(
    device: str,
    monkeypatch: pytest.MonkeyPatch,
    enable_pdl: bool,
    page_counts: tuple[int, ...],
    small_grid: bool,
    algorithm: str,
) -> None:
    torch.manual_seed(89)
    monkeypatch.setattr(stream_topk, "_COMPILED", {})
    compile_count = 0
    original_compile = stream_topk._compile

    def counted_compile(*args):
        nonlocal compile_count
        compile_count += 1
        return original_compile(*args)

    monkeypatch.setattr(stream_topk, "_compile", counted_compile)
    # Widths share aligned and uniform variants for each static query tile.
    # Request counts, page-table widths and Q strides stay dynamic.
    layouts = (
        (256, 8, 4, 128),
        (512, 8, 5, 128),
        (384, 16, 5, 256),
        (640, 32, 4, 128),
        (272, 17, 5, 128),
        (288, 18, 5, 256),
        (285, 19, 5, 256),
        (300, 20, 4, 128),
        (315, 21, 5, 128),
        (330, 22, 5, 256),
        (322, 23, 4, 128),
        (384, 16, 5, 128),
        (285, 19, 4, 128),
    )
    for i, (rows, width, storage_heads, storage_dim) in enumerate(layouts):
        pages = page_counts[i % len(page_counts)]
        if small_grid:
            rows = width * (2 + i % 3)
        query = torch.randn(
            rows,
            storage_heads,
            storage_dim,
            device=device,
            dtype=torch.bfloat16,
        )[:, :4, :128]
        keys = torch.randn(
            pages * 64,
            1,
            128,
            device=device,
            dtype=torch.bfloat16,
        )
        table_storage = torch.stack(
            [torch.randperm(pages, device=device) for _ in range(rows // width)]
        ).to(torch.int32)
        if rows != 256:
            # Eager batched prefill shortens columns without compacting the
            # persistent allocation, including a row stride unaligned to 16B.
            table = torch.empty(
                (rows // width, 1025), device=device, dtype=torch.int32
            )[:, :pages]
            table.copy_(table_storage)
        else:
            table = table_storage
        requests = torch.arange(
            rows // width, device=device, dtype=torch.int64
        ).repeat_interleave(width)
        complete = torch.linspace(0, pages * 64, rows, device=device).to(
            torch.int32,
        )
        assert can_use_cute_dsl_qwen4_exp_qsa_block_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=width,
            max_partial_bytes=32 * 1024 * 1024,
        )
        selected = cute_dsl_qsa_stream_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=width,
            max_partial_bytes=32 * 1024 * 1024,
            enable_pdl=enable_pdl,
        )
        _assert_matches_reference(
            query, keys, table, requests, complete, selected, 64, 512
        )
        configs = [key[-1] for key in stream_topk._COMPILED]
        assert compile_count == len(configs)
        assert len(configs) == len(
            {(config.group_layout, config.query_group) for config in configs}
        )
        assert {config.algorithm for config in configs} == {algorithm}
        assert {config.group_layout for config in configs} == (
            {"aligned"} if i < 4 else {"aligned", "uniform"}
        )
        assert {config.query_group for config in configs} <= (
            {4, 8} if algorithm == "overlap" else {8}
        )


@pytest.mark.parametrize(
    ("pages", "enable_pdl", "complete_counts", "direct"),
    [
        pytest.param(
            9,
            False,
            [0] * 8,
            False,
            id="empty-query-group",
        ),
        pytest.param(
            9,
            True,
            [512] * 8,
            False,
            id="all-blocks-fit-topk",
        ),
        pytest.param(
            9,
            False,
            [0, 1, 63, 511, 512, 513, 575, 576],
            False,
            id="partial-mma-tile",
        ),
        pytest.param(
            64,
            False,
            [0, 1, 511, 512, 513, 1024, 3073, 4096],
            False,
            id="one-stream-tile",
        ),
        pytest.param(
            65,
            False,
            [0, 511, 512, 513, 4095, 4096, 4097, 4160],
            False,
            id="partial-second-stream-tile",
        ),
        pytest.param(
            128,
            False,
            [511, 512, 513, 4095, 4096, 4097, 8191, 8192],
            True,
            id="two-stream-tiles",
        ),
        pytest.param(
            129,
            False,
            [4095, 4096, 4097, 8191, 8192, 8193, 8255, 8256],
            True,
            id="three-stream-tiles",
        ),
        pytest.param(
            193,
            False,
            [4095, 4096, 4097, 8191, 8192, 8193, 12351, 12352],
            True,
            id="four-stream-tiles",
        ),
    ],
)
def test_cute_dsl_qsa_stream_topk_matches_reference(
    device: str,
    pages: int,
    enable_pdl: bool,
    complete_counts: list[int],
    direct: bool,
) -> None:
    torch.manual_seed(83)
    rows, heads, head_dim = 8, 4, 128
    page_size, block_topk = 64, 512
    query_storage = torch.randn(
        rows, heads + 1, head_dim, device=device, dtype=torch.bfloat16
    )
    query = query_storage[:, :heads]
    key_cache = torch.randn(
        pages * page_size, 1, head_dim, device=device, dtype=torch.bfloat16
    )
    page_table = (
        torch.randperm(pages, device=device)
        .to(torch.int32)
        .unsqueeze(
            0,
        )
    )
    request_indices = torch.zeros(rows, device=device, dtype=torch.int64)
    complete_blocks = torch.tensor(
        complete_counts,
        device=device,
        dtype=torch.int32,
    )

    if direct:
        selected = cute_dsl_qsa_stream_topk(
            query,
            key_cache,
            page_table,
            request_indices,
            complete_blocks,
            page_size=page_size,
            block_topk=block_topk,
            queries_per_request=rows,
            max_partial_bytes=32 * 1024 * 1024,
            enable_pdl=enable_pdl,
        )
    else:
        selected = qwen4_exp_qsa_block_topk(
            query,
            key_cache,
            page_table,
            request_indices,
            complete_blocks,
            page_size=page_size,
            block_topk=block_topk,
            queries_per_request=rows,
            max_partial_bytes=32 * 1024 * 1024,
            path="stream",
            max_logits_bytes=256 << 20,
            solution="cute_dsl",
            override=None,
            enable_pdl=enable_pdl,
            fp8_keys=None,
        )
    _assert_matches_reference(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        selected,
        page_size,
        block_topk,
    )


@pytest.mark.parametrize(
    ("queries_per_request", "pages"),
    [(8, 65), (136, 32), (136, 64), (136, 128)],
)
def test_cute_dsl_qsa_stream_topk_keeps_groups_within_requests(
    device: str,
    queries_per_request: int,
    pages: int,
) -> None:
    torch.manual_seed(97)
    rows = 2 * queries_per_request
    heads, head_dim = 4, 128
    page_size, block_topk = 64, 512
    query_storage = torch.randn(
        rows, heads + 1, head_dim, device=device, dtype=torch.bfloat16
    )
    query = query_storage[:, :heads]
    key_cache = torch.randn(
        2 * pages * page_size,
        1,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    first_pages = torch.arange(pages, device=device, dtype=torch.int32)
    second_pages = torch.arange(
        2 * pages - 1, pages - 1, -1, device=device, dtype=torch.int32
    )
    page_table = torch.empty(
        (2, 1025),
        device=device,
        dtype=torch.int32,
    )[:, :pages]
    page_table.copy_(torch.stack((first_pages, second_pages)))
    request_indices = torch.arange(
        2, device=device, dtype=torch.int32
    ).repeat_interleave(queries_per_request)
    complete_counts = [0, 511, 512, 513, 4095, 4096, 4097, 4160]
    complete_blocks = torch.tensor(
        [complete_counts[row % 8] for row in range(rows)],
        device=device,
        dtype=torch.int32,
    )

    selected = qwen4_exp_qsa_block_topk(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        page_size=page_size,
        block_topk=block_topk,
        queries_per_request=queries_per_request,
        max_partial_bytes=32 * 1024 * 1024,
        path="stream",
        max_logits_bytes=256 << 20,
        solution="cute_dsl",
        override=None,
        enable_pdl=False,
        fp8_keys=None,
    )
    _assert_matches_reference(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        selected,
        page_size,
        block_topk,
    )


def test_cute_dsl_qsa_stream_topk_multitile_ties_are_unique(
    device: str,
) -> None:
    """Exercise the full-radix fallback while merging four stream tiles."""

    rows, heads, head_dim = 8, 4, 128
    page_size, pages, block_topk = 64, 193, 512
    query = torch.zeros(
        rows,
        heads,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    key_cache = torch.zeros(
        pages * page_size, 1, head_dim, device=device, dtype=torch.bfloat16
    )
    page_table = (
        torch.randperm(pages, device=device)
        .to(torch.int32)
        .unsqueeze(
            0,
        )
    )
    request_indices = torch.zeros(rows, device=device, dtype=torch.int64)
    complete_blocks = torch.full(
        (rows,), pages * page_size, device=device, dtype=torch.int32
    )

    tied = cute_dsl_qsa_stream_topk(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        page_size=page_size,
        block_topk=block_topk,
        queries_per_request=rows,
        max_partial_bytes=32 * 1024 * 1024,
        enable_pdl=False,
    )
    assert bool(((tied >= 0) & (tied < pages * page_size)).all())
    for row in tied:
        assert torch.unique(row).numel() == block_topk


def test_cute_dsl_qsa_stream_topk_mixes_compact_and_full_refinement(
    device: str,
) -> None:
    """Keep row-local radix scratch isolated when selector paths diverge."""

    torch.manual_seed(109)
    rows, heads, head_dim = 8, 4, 128
    page_size, pages, block_topk = 64, 128, 512
    query = torch.randn(
        rows,
        heads,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    query[0].zero_()
    key_cache = torch.randn(
        pages * page_size, 1, head_dim, device=device, dtype=torch.bfloat16
    )
    page_table = (
        torch.randperm(pages, device=device)
        .to(torch.int32)
        .unsqueeze(
            0,
        )
    )
    request_indices = torch.zeros(rows, device=device, dtype=torch.int32)
    complete_blocks = torch.full(
        (rows,), pages * page_size, device=device, dtype=torch.int32
    )

    selected = cute_dsl_qsa_stream_topk(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        page_size=page_size,
        block_topk=block_topk,
        queries_per_request=rows,
        max_partial_bytes=32 * 1024 * 1024,
        enable_pdl=False,
    )
    _assert_matches_reference(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        selected,
        page_size,
        block_topk,
    )
    for row in selected:
        assert torch.unique(row).numel() == block_topk


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_cute_dsl_qsa_stream_topk_graph_refreshes_mixed_frontiers(
    device: str,
    enable_pdl: bool,
) -> None:
    """Replay mixed selector paths as groups grow, shrink, and become empty."""

    torch.manual_seed(127)
    rows, width, pages = 16, 8, 129
    query = torch.randn(
        rows,
        5,
        128,
        device=device,
        dtype=torch.bfloat16,
    )[:, :4]
    query[::3].zero_()
    keys = torch.randn(
        2 * pages * 64,
        1,
        128,
        device=device,
        dtype=torch.bfloat16,
    )
    table = torch.stack(
        (
            torch.randperm(pages, device=device),
            torch.randperm(pages, device=device) + pages,
        )
    ).to(torch.int32)
    requests = torch.arange(
        2,
        device=device,
        dtype=torch.int32,
    ).repeat_interleave(width)
    complete = torch.full((rows,), pages * 64, device=device, dtype=torch.int32)

    def invoke() -> torch.Tensor:
        return cute_dsl_qsa_stream_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=width,
            max_partial_bytes=32 * 1024 * 1024,
            enable_pdl=enable_pdl,
        )

    invoke()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = invoke()

    for counts in (
        [0, 1, 511, 512, 513, 4096, 4097, 8256],
        [8256, 4097, 4096, 513, 512, 511, 1, 0],
        [0, 1, 63, 64, 255, 511, 512, 0],
        [0] * width,
    ):
        complete.copy_(
            torch.tensor(counts * 2, device=device, dtype=torch.int32),
        )
        graph.replay()
        _assert_matches_reference(
            query, keys, table, requests, complete, selected, 64, 512
        )


@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize("width", [1, 2, 3, 4, 8])
def test_cute_dsl_qsa_stream_topk_overlap_graph_refreshes_candidates(
    device: str,
    enable_pdl: bool,
    width: int,
) -> None:
    """Refresh frontiers while producer halves progress independently."""
    from utils import assert_no_cute_compile

    torch.manual_seed(131)
    rows, pages = 144, 129
    query = torch.randn(
        rows,
        5,
        128,
        device=device,
        dtype=torch.bfloat16,
    )[:, :4]
    query[::3].zero_()
    requests_count = rows // width
    keys = torch.randn(
        requests_count * pages * 64,
        1,
        128,
        device=device,
        dtype=torch.bfloat16,
    )
    table = torch.stack(
        [
            torch.randperm(pages, device=device) + request * pages
            for request in range(requests_count)
        ]
    ).to(torch.int32)
    requests = torch.arange(
        requests_count, device=device, dtype=torch.int32
    ).repeat_interleave(width)
    complete = torch.full((rows,), 8192, device=device, dtype=torch.int32)

    def invoke() -> torch.Tensor:
        return cute_dsl_qsa_stream_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=width,
            max_partial_bytes=0,
            enable_pdl=enable_pdl,
        )

    # More than 128 rows selects the grouped overlap implementation.
    invoke()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with assert_no_cute_compile(), torch.cuda.graph(graph):
        selected = invoke()

    frontiers = [511, 512, 513, 1023, 1024, 1025, 6143, 8192]
    for counts in (
        frontiers,
        list(reversed(frontiers)),
        [0] * 4 + [8192] * 4,
        [8192] * 4 + [0] * 4,
        [512] * 4 + [8192] * 4,
        [8192] * 4 + [512] * 4,
        [0] * width,
    ):
        complete.copy_(
            torch.tensor(
                (counts * ((rows + len(counts) - 1) // len(counts)))[:rows],
                device=device,
                dtype=torch.int32,
            )
        )
        with assert_no_cute_compile():
            graph.replay()
        _assert_matches_reference(
            query, keys, table, requests, complete, selected, 64, 512
        )


@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("pages", [129, 513])
def test_stream_topk_skewed_warp_counts_and_prefetched_pages_refresh(
    device: str, enable_pdl: bool, width: int, pages: int
) -> None:
    """Concentrate accepted scores in different warps for adjacent queries."""
    from utils import assert_no_cute_compile

    torch.manual_seed(821)
    rows, capacity = 144, pages * 64
    query = torch.zeros(rows, 4, 128, device=device, dtype=torch.bfloat16)
    row_ids = torch.arange(rows, device=device)
    query[row_ids, 0, row_ids % 4] = 1
    keys = torch.zeros(capacity, 1, 128, device=device, dtype=torch.bfloat16)
    table = torch.randperm(pages, device=device).int()[None].repeat(rows // width, 1)
    logical = torch.arange(capacity, device=device)
    slots = table[0, logical // 64].long() * 64 + logical % 64
    for channel in range(4):
        scores = torch.where(
            (logical // 32) % 4 == channel,
            1.0 + (capacity - logical) // 128 / 128,
            0.0,
        )
        keys[slots, 0, channel] = scores.to(torch.bfloat16)
    requests = (row_ids // width).int()
    complete = torch.full((rows,), capacity, device=device, dtype=torch.int32)

    def invoke():
        return cute_dsl_qsa_stream_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=width,
            max_partial_bytes=0,
            enable_pdl=enable_pdl,
        )

    invoke()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with assert_no_cute_compile(), torch.cuda.graph(graph):
        selected = invoke()
    for step, frontier in enumerate(
        (capacity, capacity - 1, 2047, 2048, 2049, 0, capacity)
    ):
        complete.fill_(frontier)
        if step == 2:
            table.copy_(table.flip(1))
            query.copy_(query.roll(1, 0))
        with assert_no_cute_compile():
            graph.replay()
        _assert_matches_reference(
            query[:width],
            keys,
            table,
            requests[:width],
            complete[:width],
            selected[:width],
            64,
            512,
        )
        torch.testing.assert_close(
            (selected >= 0).sum(1), complete.clamp_max(512).long()
        )


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_cute_dsl_qsa_stream_topk_prefill_graph_without_global_partial(
    device: str,
    monkeypatch: pytest.MonkeyPatch,
    enable_pdl: bool,
) -> None:
    """Keep 16K-query selection in the CTA under a fixed 256K table capacity."""

    torch.manual_seed(131)
    rows, capacity_pages, page_size, block_topk = 16384, 1024, 64, 512
    query = torch.randn(
        rows,
        5,
        128,
        device=device,
        dtype=torch.bfloat16,
    )[:, :4]
    query[::257].zero_()
    keys = torch.randn(
        capacity_pages * page_size, 1, 128, device=device, dtype=torch.bfloat16
    )
    table = torch.zeros((1, capacity_pages), device=device, dtype=torch.int32)
    table[0, :128] = torch.arange(128, device=device, dtype=torch.int32)
    requests = torch.zeros(rows, device=device, dtype=torch.int32)
    positions = torch.arange(rows, device=device, dtype=torch.int32)
    complete = 4096 + (positions + 1) // 4
    sampled_rows = torch.cat(
        [
            torch.arange(start, start + 8, device=device)
            for start in (0, 4096, 8192, rows - 8)
        ]
    )

    def invoke() -> torch.Tensor:
        return qwen4_exp_qsa_block_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=page_size,
            block_topk=block_topk,
            queries_per_request=rows,
            max_partial_bytes=0,
            path="stream",
            max_logits_bytes=256 << 20,
            solution="cute_dsl",
            override=None,
            enable_pdl=enable_pdl,
            fp8_keys=None,
        )

    invoke()
    torch.cuda.synchronize()
    allocations = []
    original_empty = torch.empty

    def record_empty(*args, **kwargs):
        result = original_empty(*args, **kwargs)
        allocations.append((tuple(result.shape), result.dtype))
        return result

    monkeypatch.setattr(torch, "empty", record_empty)
    complete.fill_(capacity_pages * page_size)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = invoke()
    # The output is the only Torch allocation. In particular, a large table
    # must not allocate the former [2, rows, topk] packed partial workspace.
    assert allocations == [((rows, block_topk), torch.int32)]

    for kv_tokens in (32768, 16384, 49152, 262144, 32768):
        live_pages = kv_tokens // (4 * page_size)
        table[0, :live_pages] = torch.arange(
            live_pages, device=device, dtype=torch.int32
        )
        table[0, live_pages:] = 0
        complete.copy_((kv_tokens - rows) // 4 + (positions + 1) // 4)
        graph.replay()
        _assert_matches_reference(
            query[sampled_rows],
            keys,
            table[:, :live_pages],
            requests[sampled_rows],
            complete[sampled_rows],
            selected[sampled_rows],
            page_size,
            block_topk,
        )
        torch.testing.assert_close(
            (selected >= 0).sum(1), complete.clamp_max(block_topk).long()
        )
        assert bool(((selected < complete[:, None]) | (selected < 0)).all())
        ordered = selected.sort(dim=1).values
        assert bool(
            ((ordered[:, 1:] != ordered[:, :-1]) | (ordered[:, 1:] < 0)).all(),
        )


# Request dtype and PDL do not change pruning, and their kernels are checked elsewhere.
@pytest.mark.parametrize(
    ("rows", "pages", "width", "request_dtype", "enable_pdl"),
    [
        pytest.param(8, 64, 8, torch.int64, True, id="native-linear-int64-pdl"),
        pytest.param(1, 128, 1, torch.int64, False, id="guarded-single-int64"),
        pytest.param(1, 128, 1, torch.int64, True, id="guarded-single-int64-pdl"),
        pytest.param(8, 128, None, torch.int64, True, id="guarded-ragged-int64-pdl"),
        pytest.param(2, 1024, 1, torch.int64, False, id="guarded-long-int64"),
        pytest.param(2, 1024, 1, torch.int64, True, id="guarded-long-int64-pdl"),
        pytest.param(2, 1025, 1, torch.int32, False, id="guarded-mtp-padding-int32"),
        pytest.param(2, 1025, 1, torch.int32, True, id="guarded-mtp-padding-int32-pdl"),
        pytest.param(64, 128, 1, torch.int64, True, id="native-many-rows-int64-pdl"),
        pytest.param(8, 1024, 8, torch.int64, False, id="split-prefill-int64"),
        pytest.param(8, 1024, 8, torch.int64, True, id="split-prefill-int64-pdl"),
        pytest.param(256, 32, 256, torch.int32, False, id="grouped-prefill-int32"),
        pytest.param(256, 64, 256, torch.int32, False, id="dense-prefill-int32"),
        pytest.param(256, 128, 256, torch.int32, False, id="overlap-prefill-int32"),
    ],
)
def test_stream_topk_graph_refreshes_pruning_and_full_refinement(
    device: str,
    rows: int,
    pages: int,
    width: int | None,
    request_dtype: torch.dtype,
    enable_pdl: bool,
) -> None:
    """Retained candidates and full-score fallbacks stay exact after replay."""

    torch.manual_seed(149)
    capacity = pages * 64
    query = torch.randn(
        rows,
        5,
        128,
        device=device,
        dtype=torch.bfloat16,
    )[:, :4]
    keys = torch.randn(
        (pages + 1) * 64,
        1,
        128,
        device=device,
        dtype=torch.bfloat16,
    )
    table = torch.arange(1, pages + 1, device=device, dtype=torch.int32)[None]
    requests = torch.zeros(rows, device=device, dtype=request_dtype)
    complete = torch.full((rows,), capacity, device=device, dtype=torch.int32)

    def invoke() -> torch.Tensor:
        return qwen4_exp_qsa_block_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=width,
            max_partial_bytes=32 * 1024 * 1024,
            path="stream",
            max_logits_bytes=256 << 20,
            solution="cute_dsl",
            override=None,
            enable_pdl=enable_pdl,
            fp8_keys=None,
        )

    invoke()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = invoke()
    samples = torch.linspace(0, rows - 1, min(rows, 8), device=device).long()
    frontiers = torch.tensor(
        [-1, 0, 1, 511, 512, 513, 2048, 2049, capacity, capacity + 1],
        device=device,
        dtype=torch.int32,
    )
    row_ids = torch.arange(rows, device=device)
    for distribution in ("random", "ties", "concentrated", "tiny", "large"):
        query.normal_()
        keys.normal_()
        if distribution == "ties":
            query.zero_()
        elif distribution == "concentrated":
            # A guard retaining only a few keys per tile must reject this
            # candidate pool: all 512 winners occupy only eight key tiles.
            query.fill_(1)
            keys.zero_()
            keys[64:576].fill_(1)
        elif distribution == "tiny":
            query.mul_(0.001)
            keys.mul_(0.001)
        elif distribution == "large":
            query.mul_(1000)
            keys.mul_(1000)
        table.copy_(table.flip(1))
        for step in range(frontiers.numel()):
            complete.copy_(frontiers[(row_ids + step) % frontiers.numel()])
            graph.replay()
            _assert_matches_reference(
                query[samples],
                keys,
                table,
                requests[samples],
                complete[samples],
                selected[samples],
                64,
                512,
            )
            torch.testing.assert_close(
                (selected >= 0).sum(1), complete.clamp(0, 512).long()
            )
            assert bool(
                ((selected < complete[:, None]) | (selected == -1)).all(),
            )
            ordered = selected.sort(dim=1).values
            assert bool(
                (
                    (
                        ordered[:, 1:]
                        != ordered[
                            :,
                            :-1,
                        ]
                    )
                    | (ordered[:, 1:] == -1)
                ).all()
            )


@pytest.mark.parametrize("guarded", [False, True])
def test_stream_topk_small_shapes_reuse_capacity_buckets(
    device: str,
    monkeypatch: pytest.MonkeyPatch,
    guarded: bool,
) -> None:
    torch.manual_seed(151)
    monkeypatch.setattr(stream_topk, "_COMPILED", {})
    compile_count = 0
    original_compile = stream_topk._compile

    def counted_compile(*args):
        nonlocal compile_count
        compile_count += 1
        return original_compile(*args)

    monkeypatch.setattr(stream_topk, "_compile", counted_compile)
    layouts = (
        ((1, 129), (2, 160), (3, 255), (7, 256))
        if guarded
        else (
            (9, 33),
            (10, 40),
            (12, 63),
            (16, 64),
        )
    )
    for rows, pages in layouts:
        query = torch.randn(
            rows,
            5,
            128,
            device=device,
            dtype=torch.bfloat16,
        )[:, :4]
        keys = torch.randn(
            pages * 64,
            1,
            128,
            device=device,
            dtype=torch.bfloat16,
        )
        table = torch.randperm(pages, device=device).to(torch.int32)[None]
        requests = torch.zeros(rows, device=device, dtype=torch.int32)
        complete = torch.linspace(513, pages * 64, rows, device=device).to(
            torch.int32,
        )
        selected = cute_dsl_qsa_stream_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=None,
            max_partial_bytes=32 * 1024 * 1024,
            enable_pdl=True,
        )
        _assert_matches_reference(
            query, keys, table, requests, complete, selected, 64, 512
        )
    assert compile_count == 1


# Warmup enumerates configs by scratch budget alone; one entry site per budget.
@pytest.mark.parametrize(
    (
        "max_partial_bytes",
        "startup_rows",
        "startup_path",
        "max_logits_bytes",
        "enable_pdl",
    ),
    [
        pytest.param(0, 1, "auto", 256 << 20, False, id="auto-logits-zero-scratch"),
        pytest.param(32 << 20, 1, "stream", 256 << 20, False, id="stream-scratch"),
        pytest.param(32 << 20, 1, "stream", 256 << 20, True, id="stream-scratch-pdl"),
    ],
)
def test_stream_topk_startup_warms_algorithm_and_capacity_buckets(
    device,
    monkeypatch,
    max_partial_bytes,
    startup_rows,
    startup_path,
    max_logits_bytes,
    enable_pdl,
):
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel.selection import kernel_override

    monkeypatch.setattr(stream_topk, "_COMPILED", {})
    monkeypatch.setattr(stream_topk, "_WARMED", set())
    torch.manual_seed(157)
    keys = torch.randn(260 * 64, 1, 128, device=device, dtype=torch.bfloat16)
    table_storage = (
        torch.arange(260, device=device, dtype=torch.int32)[None]
        + torch.arange(
            max(256, current_platform().sm_count), device=device, dtype=torch.int32
        )[:, None]
    ) % 260

    def inputs(rows, pages, width):
        query = torch.randn(rows, 4, 128, device=device, dtype=torch.bfloat16)
        if width is None:
            requests = torch.zeros(rows, device=device, dtype=torch.int32)
            request_count = 1
        else:
            requests = (
                torch.arange(
                    rows,
                    device=device,
                    dtype=torch.int32,
                )
                // width
            )
            request_count = rows // width
        complete = torch.linspace(0, pages * 64, rows, device=device).int()
        if rows == 1:
            complete.fill_(pages * 64)
        return query, table_storage[:request_count, :pages], requests, complete

    def forward(values, width, *, path, solution):
        query, table, requests, complete = values
        return qwen4_exp_qsa_block_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=width,
            max_partial_bytes=max_partial_bytes,
            path=path,
            max_logits_bytes=max_logits_bytes,
            solution=solution,
            override=None,
            enable_pdl=enable_pdl,
            fp8_keys=None,
        )

    # A tiny auto-path startup can use logits even though later grouped
    # prefill calls use stream kernels without any global scratch.
    # The logits startup uses its portable selector; this test targets CuTe
    # warmup.
    with (
        kernel_warmup(enabled=True),
        kernel_override("attention", "qsa_block_topk_select", "triton"),
    ):
        forward(
            inputs(startup_rows, 16, startup_rows),
            startup_rows,
            path=startup_path,
            solution=None if startup_path == "auto" else "cute_dsl",
        )
    compiled = dict(stream_topk._COMPILED)
    # Scan all table widths and legal request layouts within this row budget,
    # independently of the representative shapes chosen by warmup.
    layouts = [(rows, None) for rows in range(1, 257)]
    layouts.extend(
        (rows, width)
        for width in range(1, 257)
        for rows in range(
            width,
            257,
            width,
        )
    )
    # Exercise both tile widths after startup, including grids larger than
    # the bounded warmup samples and request widths with partial tiles.
    layouts.extend(
        (requests * width, width)
        for width in (9, 12, 16, 33, 129)
        for requests in (
            max(1, current_platform().sm_count // ((width + 3) // 4)),
            max(1, current_platform().sm_count // ((width + 3) // 4)) + 1,
        )
    )
    layouts.extend(
        (requests * width, width)
        for width in (9, 12, 20, 28, 36)
        for requests in (
            current_platform().sm_count // ((width + 7) // 8) + 1,
            max(1, 2 * current_platform().sm_count // ((width + 3) // 4)),
            max(1, 2 * current_platform().sm_count // ((width + 3) // 4)) + 1,
        )
    )
    configurations = {}
    for pages in range(1, table_storage.shape[1] + 1):
        for rows, width in layouts:
            config = stream_topk._stream_config(
                rows,
                pages * 64,
                width,
                max_partial_bytes,
                sm_count=current_platform().sm_count,
                key_dtype=keys.dtype,
            )
            if config is not None:
                configurations.setdefault(config, (rows, pages, width))
    for rows, pages, width in configurations.values():
        values = inputs(rows, pages, width)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            selected = forward(
                values,
                width,
                path="stream",
                solution="cute_dsl",
            )
        assert stream_topk._COMPILED == compiled
        graph.replay()
        query, table, requests, complete = values
        row_ids = [0, rows // 2, rows - 1]
        if width is not None and rows > width:
            row_ids.extend((width - 1, width))
        _assert_matches_reference(
            query[row_ids],
            keys,
            table,
            requests[row_ids],
            complete[row_ids],
            selected[row_ids],
            64,
            512,
        )
    assert stream_topk._COMPILED == compiled


# Override sources share a resolver; exercise every entry without crossing them.
@pytest.mark.parametrize(
    ("override_source", "entry"),
    [
        ("context", "auto-logits"),
        ("environment", "auto-stream"),
        ("context", "stream"),
        ("environment", "direct"),
    ],
)
def test_stream_topk_startup_respects_kernel_override(
    device, monkeypatch, override_source, entry
):
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel.selection import kernel_override

    monkeypatch.setattr(stream_topk, "_COMPILED", {})
    monkeypatch.setattr(stream_topk, "_WARMED", set())
    torch.manual_seed(181)
    rows = 1 if entry == "auto-logits" else 8
    query = torch.randn(rows, 4, 128, device=device, dtype=torch.bfloat16)
    keys = torch.randn(1024, 1, 128, device=device, dtype=torch.bfloat16)
    table = torch.arange(16, device=device, dtype=torch.int32)[None]
    requests = torch.zeros(rows, device=device, dtype=torch.int32)
    complete = torch.full((rows,), 1024, device=device, dtype=torch.int32)
    kwargs = dict(
        page_size=64,
        block_topk=512,
        queries_per_request=rows,
        max_partial_bytes=32 << 20,
        enable_pdl=False,
        override="cute_dsl",
        solution=None,
    )
    if override_source == "environment":
        monkeypatch.setenv(
            "TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_QSA_BLOCK_TOPK_STREAM",
            "triton",
        )
        context = nullcontext()
    else:
        context = kernel_override(
            "attention",
            "qsa_block_topk_stream",
            "triton",
        )
    with (
        context,
        kernel_override("attention", "qsa_block_scores", "triton"),
        kernel_override("attention", "qsa_block_topk_select", "triton"),
        kernel_warmup(enabled=True),
    ):
        if entry == "direct":
            selected = qsa_block_topk_stream(
                query, keys, table, requests, complete, **kwargs
            )
        else:
            selected = qwen4_exp_qsa_block_topk(
                query,
                keys,
                table,
                requests,
                complete,
                path="stream" if entry == "stream" else "auto",
                max_logits_bytes=0 if entry == "auto-stream" else 256 << 20,
                fp8_keys=None,
                **kwargs,
            )
    _assert_matches_reference(
        query,
        keys,
        table,
        requests,
        complete,
        selected,
        64,
        512,
    )
    assert not stream_topk._COMPILED
    assert not stream_topk._WARMED


# Both entry sites resolve overrides through one helper; pair each source with one.
@pytest.mark.parametrize(
    ("override_source", "entry"),
    [("context", "direct"), ("environment", "auto-logits")],
)
def test_stream_topk_startup_warms_override_with_conflicting_solution(
    device, monkeypatch, override_source, entry
):
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel.selection import kernel_override

    monkeypatch.setattr(stream_topk, "_COMPILED", {})
    monkeypatch.setattr(stream_topk, "_WARMED", set())
    env_key = "TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_QSA_BLOCK_TOPK_STREAM"
    monkeypatch.delenv(env_key, raising=False)
    forced = "cute_dsl_qwen4_exp_qsa_block_topk"
    if override_source == "environment":
        monkeypatch.setenv(env_key, forced)
        context = nullcontext()
    else:
        context = kernel_override("attention", "qsa_block_topk_stream", forced)

    torch.manual_seed(197)
    keys = torch.randn(1024, 1, 128, device=device, dtype=torch.bfloat16)
    table = torch.arange(16, device=device, dtype=torch.int32)[None]

    def inputs(rows):
        query = torch.randn(rows, 4, 128, device=device, dtype=torch.bfloat16)
        requests = torch.zeros(rows, device=device, dtype=torch.int32)
        complete = torch.full((rows,), 1024, device=device, dtype=torch.int32)
        return query, requests, complete

    def forward(query, requests, complete, *, startup):
        kwargs = dict(
            page_size=64,
            block_topk=512,
            queries_per_request=query.shape[0],
            max_partial_bytes=32 << 20,
            enable_pdl=False,
            override=None,
            solution="triton",
        )
        if startup and entry == "auto-logits":
            return qwen4_exp_qsa_block_topk(
                query,
                keys,
                table,
                requests,
                complete,
                path="auto",
                max_logits_bytes=256 << 20,
                fp8_keys=None,
                **kwargs,
            )
        return qsa_block_topk_stream(
            query,
            keys,
            table,
            requests,
            complete,
            **kwargs,
        )

    with context:
        with kernel_warmup(enabled=True):
            first = inputs(1)
            selected = forward(*first, startup=True)
        _assert_matches_reference(
            first[0], keys, table, first[1], first[2], selected, 64, 512
        )
        compiled = dict(stream_topk._COMPILED)
        assert compiled
        for rows in (8, 136):
            query, requests, complete = inputs(rows)
            forward(query, requests, complete, startup=False)
            assert stream_topk._COMPILED == compiled
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                selected = forward(query, requests, complete, startup=False)
            query.mul_(0.75)
            graph.replay()
            row_ids = [0, rows - 1]
            _assert_matches_reference(
                query[row_ids],
                keys,
                table,
                requests[row_ids],
                complete[row_ids],
                selected[row_ids],
                64,
                512,
            )
            assert stream_topk._COMPILED == compiled


@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize(
    ("rows", "width", "pages"),
    [
        pytest.param(2, 1, 1025, id="compact-decode"),
        pytest.param(16, 1, 1025, id="independent-decode"),
        pytest.param(8, 8, 1025, id="split-prefill"),
        pytest.param(136, 136, 1025, id="overlap-prefill"),
        pytest.param(136, 136, 2048, id="overlap-second-window"),
        pytest.param(136, 4, 1025, id="overlap-four-query-window-boundary"),
        pytest.param(136, 4, 2048, id="overlap-four-query-second-window"),
        pytest.param(129, 129, 2048, id="overlap-second-window-tail"),
        pytest.param(137, None, 2048, id="overlap-second-window-ragged"),
        pytest.param(2, 1, 2049, id="portable-long-capacity"),
    ],
)
def test_stream_topk_graph_preserves_ids_above_65535(
    device: str,
    rows: int,
    width: int | None,
    pages: int,
    enable_pdl: bool,
) -> None:
    """MTP padding preserves high IDs through Graph capture."""

    capacity = pages * 64
    query = torch.ones(rows, 4, 128, device=device, dtype=torch.bfloat16)
    keys = torch.zeros(capacity, 1, 128, device=device, dtype=torch.bfloat16)
    table = torch.randperm(pages, device=device).to(torch.int32)[None]
    requests = torch.zeros(rows, device=device, dtype=torch.int64)
    complete = torch.full((rows,), capacity, device=device, dtype=torch.int32)
    winners = torch.arange(capacity - 512, capacity, device=device)
    slots = table[0, winners // 64].long() * 64 + winners % 64
    keys[slots, 0, 0] = torch.arange(1, 513, device=device).to(torch.bfloat16)

    def invoke() -> torch.Tensor:
        return qwen4_exp_qsa_block_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=width,
            max_partial_bytes=32 * 1024 * 1024,
            path="stream",
            max_logits_bytes=256 << 20,
            solution="triton" if pages > 2048 else "cute_dsl",
            override=None,
            enable_pdl=enable_pdl,
            fp8_keys=None,
        )

    invoke()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = invoke()
    for frontier in (capacity, 65536, 65537, capacity - 1, 512, 0, capacity):
        complete.fill_(frontier)
        graph.replay()
        _assert_matches_reference(
            query[:2],
            keys,
            table,
            requests[:2],
            complete[:2],
            selected[:2],
            64,
            512,
        )
        torch.testing.assert_close(
            (selected >= 0).sum(1), complete.clamp(0, 512).long()
        )
        if frontier == capacity:
            torch.testing.assert_close(
                selected.sort(1).values, winners.int()[None].expand(rows, -1)
            )
    if rows == 136:
        # One producer half crosses the offset window while the other finishes
        # earlier; replay must refresh both queues' independent stage counts.
        counts = [capacity] * 4 + [65537] * 4
        complete.copy_(
            torch.tensor(counts * (rows // 8), device=device, dtype=torch.int32)
        )
        graph.replay()
        sampled_rows = torch.tensor(
            [0, 3, 4, 7, rows - 4, rows - 1],
            device=device,
        )
        _assert_matches_reference(
            query[sampled_rows],
            keys,
            table,
            requests[sampled_rows],
            complete[sampled_rows],
            selected[sampled_rows],
            64,
            512,
        )
        torch.testing.assert_close(
            (selected >= 0).sum(1), complete.clamp(0, 512).long()
        )
        complete.fill_(capacity)

    # Sparse winners across every split let guarded decode accept its compact
    # pool, while the concentrated tail above exercises its full-score fallback.
    keys.zero_()
    sparse_winners = torch.arange(512, device=device) * ((pages // 512) * 64)
    sparse_winners[-1] = capacity - 1
    slots = table[0, sparse_winners // 64].long() * 64 + sparse_winners % 64
    keys[slots, 0, 0] = 1
    graph.replay()
    torch.testing.assert_close(
        selected.sort(1).values,
        sparse_winners.int().sort().values[None].expand(rows, -1),
    )


@pytest.mark.parametrize(
    ("rows", "pages", "width"),
    [(8, 128, 1), (64, 1024, 64)],
)
def test_stream_topk_respects_global_workspace_budget(
    device: str,
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    pages: int,
    width: int,
) -> None:
    query = torch.zeros(rows, 4, 128, device=device, dtype=torch.bfloat16)
    keys = torch.zeros(pages * 64, 1, 128, device=device, dtype=torch.bfloat16)
    table = torch.arange(pages, device=device, dtype=torch.int32)[None]
    requests = torch.zeros(rows, device=device, dtype=torch.int32)
    complete = torch.full((rows,), pages * 64, device=device, dtype=torch.int32)
    config = stream_topk._stream_config(
        rows,
        pages * 64,
        width,
        32 * 1024 * 1024,
        sm_count=current_platform().sm_count,
        key_dtype=keys.dtype,
    )
    required = stream_topk._workspace_bytes(rows, config)
    allocations = []
    original_empty = torch.empty
    original_empty_like = torch.empty_like

    def record_empty(*args, **kwargs):
        result = original_empty(*args, **kwargs)
        allocations.append(result.numel() * result.element_size())
        return result

    def record_empty_like(*args, **kwargs):
        result = original_empty_like(*args, **kwargs)
        allocations.append(result.numel() * result.element_size())
        return result

    monkeypatch.setattr(torch, "empty", record_empty)
    monkeypatch.setattr(torch, "empty_like", record_empty_like)
    for budget in (required, required - 1):
        allocations.clear()
        supported = can_use_cute_dsl_qwen4_exp_qsa_block_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=width,
            max_partial_bytes=budget,
        )
        assert supported
        selected = cute_dsl_qsa_stream_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=width,
            max_partial_bytes=budget,
            enable_pdl=False,
        )
        torch.cuda.synchronize()
        assert (
            sum(
                allocations,
            )
            - selected.numel() * selected.element_size()
            <= budget
        )
        _assert_matches_reference(
            query, keys, table, requests, complete, selected, 64, 512
        )


@pytest.mark.parametrize("pages", [32, 64])
@pytest.mark.parametrize("rows", [136, 137])
def test_stream_topk_short_frontier_preserves_output_bounds(
    device: str, pages: int, rows: int
) -> None:
    query = torch.zeros(rows, 4, 128, device=device, dtype=torch.bfloat16)
    keys = torch.zeros(pages * 64, 1, 128, device=device, dtype=query.dtype)
    table = torch.arange(pages, device=device, dtype=torch.int32)[None]
    requests = torch.zeros(rows, device=device, dtype=torch.int32)
    # Back the views with padding so excess CTA threads visibly corrupt the
    # output guard instead of accessing an unrelated allocator block.
    complete_storage = torch.empty((rows + 8,), device=device, dtype=torch.int32)
    complete = complete_storage[:rows]
    output_storage = torch.empty((rows + 8, 512), device=device, dtype=torch.int32)
    selected = output_storage[:rows]
    config = stream_topk._stream_config(
        rows,
        pages * 64,
        rows,
        0,
        sm_count=current_platform().sm_count,
        key_dtype=keys.dtype,
    )
    compiled = stream_topk._compile(
        query, keys, table, requests, complete, selected, [], rows, config, True
    )
    # The frontier is a runtime value, so one compile serves both.
    for frontier in (0, 512):
        complete_storage.fill_(frontier)
        output_storage.fill_(-2)
        compiled[0](
            query,
            keys,
            table,
            requests,
            complete,
            selected,
            query.stride(0),
            query.stride(1),
            rows,
        )
        expected = torch.arange(512, device=device, dtype=torch.int32)
        expected.masked_fill_(expected >= frontier, -1)
        torch.testing.assert_close(selected.sort(1).values, expected.expand(rows, -1))
        assert bool((output_storage[rows:] == -2).all())


# Tails are masked by min(8, width - offset); the shortest and longest cover the rest.
@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize("pages", [32, 64, 128, 574])
@pytest.mark.parametrize("remainder", [1, 7])
def test_stream_topk_request_tails(
    device: str, pages: int, remainder: int, enable_pdl: bool
) -> None:
    """Partial groups stay inside the request and tensor bounds."""
    torch.manual_seed(317)
    width, requests_count = 16 + remainder, 9
    rows, capacity = width * requests_count, pages * 64
    query = torch.randn(
        rows,
        5,
        128,
        device=device,
        dtype=torch.bfloat16,
    )[:, :4]
    keys = torch.randn(capacity, 1, 128, device=device, dtype=query.dtype)
    table = torch.stack(
        [torch.randperm(pages, device=device) for _ in range(requests_count)]
    ).to(torch.int32)
    requests = torch.arange(requests_count, device=device, dtype=torch.int32)
    requests = requests.repeat_interleave(width)
    frontiers = torch.tensor(
        [0, 1, 511, 512, 513, capacity - 1, capacity],
        device=device,
        dtype=torch.int32,
    )
    complete = frontiers[torch.arange(rows, device=device) % frontiers.numel()]
    complete[:width] = 0
    complete[width : 2 * width] = 512
    query[:width] = float("nan")

    def invoke() -> torch.Tensor:
        return qwen4_exp_qsa_block_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=width,
            max_partial_bytes=0,
            max_logits_bytes=0,
            path="auto",
            enable_pdl=enable_pdl,
            solution="cute_dsl",
            override=None,
            fp8_keys=None,
        )

    invoke()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = invoke()
    # Exercise both sides of every request boundary and the final partial group.
    sample = torch.cat(
        [
            torch.arange(requests_count, device=device) * width,
            torch.arange(1, requests_count + 1, device=device) * width - 1,
            torch.arange(rows - remainder, rows, device=device),
        ]
    ).unique()
    for step in range(2):
        if step:
            query[:width].zero_()
            complete.copy_(capacity - complete)
            table.copy_(table.roll(1, dims=0))
        graph.replay()
        torch.testing.assert_close(
            (selected >= 0).sum(1), complete.clamp_max(512).long()
        )
        assert bool(((selected < complete[:, None]) | (selected < 0)).all())
        ordered = selected.sort(1).values
        assert bool(
            (
                (
                    ordered[:, 1:]
                    != ordered[
                        :,
                        :-1,
                    ]
                )
                | (ordered[:, :-1] == -1)
            ).all()
        )
        _assert_matches_reference(
            query[sample],
            keys,
            table,
            requests[sample],
            complete[sample],
            selected[sample],
            64,
            512,
        )


# Tails are masked by min(8, width - offset); the shortest and longest cover the rest.
@pytest.mark.parametrize("remainder", [1, 7])
def test_stream_topk_split_request_tails(device: str, remainder: int) -> None:
    torch.manual_seed(319)
    width, pages = 8 + remainder, 256
    rows, capacity = width * 2, pages * 64
    query = torch.randn(rows, 4, 128, device=device, dtype=torch.bfloat16)
    keys = torch.randn(capacity, 1, 128, device=device, dtype=query.dtype)
    table = torch.stack(
        [
            torch.randperm(pages, device=device),
            torch.randperm(pages, device=device),
        ]
    ).to(torch.int32)
    requests = torch.arange(
        2,
        device=device,
        dtype=torch.int64,
    ).repeat_interleave(width)
    complete = torch.linspace(0, capacity, rows, device=device).to(torch.int32)
    selected = cute_dsl_qsa_stream_topk(
        query,
        keys,
        table,
        requests,
        complete,
        page_size=64,
        block_topk=512,
        queries_per_request=width,
        max_partial_bytes=32 << 20,
        enable_pdl=True,
    )
    config = stream_topk._stream_config(
        rows,
        capacity,
        width,
        32 << 20,
        sm_count=current_platform().sm_count,
        key_dtype=keys.dtype,
    )
    assert config is not None
    assert config.algorithm == "split"
    assert config.group_layout == "uniform"
    assert (
        query.device.index,
        requests.dtype,
        True,
        config,
    ) in stream_topk._COMPILED
    _assert_matches_reference(
        query,
        keys,
        table,
        requests,
        complete,
        selected,
        64,
        512,
    )


@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize("request_dtype", [torch.int32, torch.int64])
def test_stream_topk_graph_switches_homogeneous_and_mixed_groups(
    device: str, request_dtype: torch.dtype, enable_pdl: bool
) -> None:
    """One captured grid handles full groups, mixed owners and partial tails."""
    torch.manual_seed(156)
    rows, pages, requests = 31, 1024, 4
    capacity = pages * 64
    backing = torch.full(
        (rows, 9, 128), float("nan"), device=device, dtype=torch.bfloat16
    )
    query = backing[:, :8:2]
    query.normal_()
    keys = torch.randn(
        (requests * pages + 1) * 64,
        1,
        128,
        device=device,
        dtype=torch.bfloat16,
    )
    keys[:64].fill_(float("nan"))
    table = torch.empty(requests, pages + 3, device=device, dtype=torch.int32)[
        :, :pages
    ]
    physical = (
        torch.randperm(requests * pages, device=device).view(
            requests,
            pages,
        )
        + 1
    ).int()
    table.copy_(physical)
    index = torch.arange(rows, device=device)
    patterns = (
        index // 8,
        torch.zeros_like(index),
        index % requests,
        (index // 3) % requests,
        (index >= 7).long() + (index >= 19).long(),
        (index * 3 + index // 5) % requests,
        index // 8,
        index.flip(0) // 8,
    )
    owners = patterns[0].to(request_dtype)
    complete = torch.full((rows,), capacity, device=device, dtype=torch.int32)
    frontiers = torch.tensor(
        [0, 1, 511, 512, 513, 896, 1120, 65535, 65536, 90001],
        device=device,
        dtype=torch.int32,
    )

    def invoke() -> torch.Tensor:
        return qsa_block_topk_stream(
            query,
            keys,
            table,
            owners,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=None,
            max_partial_bytes=0,
            solution="cute_dsl",
            override=None,
            enable_pdl=enable_pdl,
        )

    _assert_matches_reference(
        query,
        keys,
        table,
        owners,
        complete,
        invoke(),
        64,
        512,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = invoke()
    for step, pattern in enumerate(patterns):
        owners.copy_(pattern)
        query.normal_()
        if step in (1, 5):
            query[::3].zero_()
        table.copy_(physical.flip(1) if step % 2 else physical)
        if step in (2, 6):
            complete.copy_(frontiers[index % frontiers.numel()])
        else:
            complete.fill_(capacity)
        graph.replay()
        _assert_matches_reference(
            query, keys, table, owners, complete, selected, 64, 512
        )


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_stream_topk_ragged_tmem_lifetime_under_occupancy_pressure(
    device: str, enable_pdl: bool
) -> None:
    """TMEM survives eight request segments per CTA with more CTAs than SMs."""
    torch.manual_seed(2821)
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    rows, pages, requests = 8 * (2 * sm_count + 1) + 3, 129, 4
    capacity = pages * 64
    query = torch.randn(rows, 4, 128, device=device, dtype=torch.bfloat16)
    keys = torch.randn(requests * capacity, 1, 128, device=device, dtype=query.dtype)
    table = torch.randperm(requests * pages, device=device).int().view(requests, pages)
    index = torch.arange(rows, device=device)
    owners = (index % requests).int()
    complete = torch.full((rows,), capacity, device=device, dtype=torch.int32)

    def invoke() -> torch.Tensor:
        return qsa_block_topk_stream(
            query,
            keys,
            table,
            owners,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=None,
            max_partial_bytes=0,
            solution="cute_dsl",
            override=None,
            enable_pdl=enable_pdl,
        )

    # Check complete windows and the final three-row window independently.
    sample = torch.cat((index[:16], index[-16:]))
    selected = invoke()
    _assert_matches_reference(
        query[sample],
        keys,
        table,
        owners[sample],
        complete[sample],
        selected[sample],
        64,
        512,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = invoke()
    for step in range(4):
        # Switch between single-owner windows, short runs and per-row changes.
        run_width = (8, 3, 1, 1)[step]
        owners.copy_((index // run_width + step) % requests)
        complete.fill_(capacity)
        complete[step::11] = 0
        query.normal_()
        graph.replay()
        torch.testing.assert_close(
            (selected >= 0).sum(1), complete.clamp(max=512).long()
        )
        _assert_matches_reference(
            query[sample],
            keys,
            table,
            owners[sample],
            complete[sample],
            selected[sample],
            64,
            512,
        )


@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("pages", [1024, 2048])
def test_stream_topk_long_dense_score_refinement(
    device: str, pages: int, uniform: bool, enable_pdl: bool
) -> None:
    """Dense scores cross score-queue and 64K offset boundaries after replay."""
    rows, requests = 16, 2
    capacity = pages * 64
    query = torch.zeros(
        rows,
        9,
        128,
        device=device,
        dtype=torch.bfloat16,
    )[:, :8:2]
    query[:, 0, 0] = 1
    keys = torch.zeros(
        (requests * pages + 1) * 64,
        1,
        128,
        device=device,
        dtype=torch.bfloat16,
    )
    keys[:64].fill_(float("nan"))
    table = (
        torch.randperm(requests * pages, device=device)
        .view(
            requests,
            pages,
        )
        .int()
        + 1
    )
    owners = torch.arange(rows, device=device, dtype=torch.int64) // 8
    complete = torch.full((rows,), capacity, device=device, dtype=torch.int32)
    slots = (
        table.long()[:, :, None] * 64
        + torch.arange(
            64,
            device=device,
        )
    ).flatten()
    increasing = torch.arange(capacity, device=device, dtype=torch.float32)
    distributions = (
        increasing,
        increasing.flip(0),
        torch.zeros_like(increasing),
        torch.ones_like(increasing),
    )

    def invoke() -> torch.Tensor:
        return qsa_block_topk_stream(
            query,
            keys,
            table,
            owners,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=8 if uniform else None,
            max_partial_bytes=0,
            solution="cute_dsl",
            override=None,
            enable_pdl=enable_pdl,
        )

    invoke()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = invoke()
    for step, values in enumerate(distributions):
        keys[slots, 0, 0] = values.repeat(requests).to(torch.bfloat16)
        complete.fill_(capacity)
        if step == 2:
            start = min(capacity - 512, 90000)
            logical = torch.arange(start, start + 512, device=device)
            peaks = (
                table[
                    :,
                    logical // 64,
                ].long()
                * 64
                + logical % 64
            ).flatten()
            keys[peaks, 0, 0] = 100
        elif step == 3:
            complete[::2] = 65536
        graph.replay()
        _assert_matches_reference(
            query, keys, table, owners, complete, selected, 64, 512
        )


@pytest.mark.parametrize(
    ("rows", "pages", "width"),
    [
        pytest.param(3, 64, 1, id="small"),
        pytest.param(3, 128, 1, id="guarded-small"),
        pytest.param(136, 128, 1, id="overlap"),
        pytest.param(136, 32, 136, id="prefill"),
        pytest.param(136, 64, 136, id="dense"),
        pytest.param(16, 256, 8, id="split"),
    ],
)
def test_stream_topk_query_row_offset_exceeds_int32(
    device: str,
    rows: int,
    pages: int,
    width: int,
) -> None:
    """Every algorithm reads large-stride queries eagerly and in graph replay."""
    stride = ((1 << 31) // (rows - 1) + 127) // 128 * 128 + 128
    storage = torch.empty(
        (rows - 1) * stride + 512,
        device=device,
        dtype=torch.bfloat16,
    )
    query = storage.as_strided((rows, 4, 128), (stride, 128, 1))
    query.normal_()
    capacity = pages * 64
    keys = torch.randn(capacity, 1, 128, device=device, dtype=torch.bfloat16)
    table = torch.randperm(pages, device=device).int()[None]
    requests = torch.zeros(rows, device=device, dtype=torch.int32)
    complete = torch.full((rows,), capacity, device=device, dtype=torch.int32)

    def invoke() -> torch.Tensor:
        return qsa_block_topk_stream(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=width,
            max_partial_bytes=32 * 1024 * 1024,
            solution="cute_dsl",
            override=None,
            enable_pdl=False,
        )

    selected = invoke()
    _assert_matches_reference(
        query,
        keys,
        table,
        requests,
        complete,
        selected,
        64,
        512,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = invoke()
    query.normal_()
    complete[::2] = 513
    graph.replay()
    _assert_matches_reference(query, keys, table, requests, complete, selected, 64, 512)


@pytest.mark.parametrize("pages", [32, 128])
def test_stream_topk_key_offset_exceeds_int32(device: str, pages: int) -> None:
    """Both asynchronous copy paths read far pages without int32 wrapping."""
    torch.manual_seed(2822)
    rows, page_size = 8, 64
    first_page = (1 << 31) // (page_size * 128)
    capacity = pages * page_size
    # Allocate the address range but initialize and read only its last pages.
    keys = torch.empty(
        (first_page + pages) * page_size,
        1,
        128,
        device=device,
        dtype=torch.bfloat16,
    )
    keys[first_page * page_size :].normal_()
    table = (torch.randperm(pages, device=device) + first_page).int()[None]
    query = torch.randn(rows, 4, 128, device=device, dtype=keys.dtype)
    requests = torch.zeros(rows, device=device, dtype=torch.int32)
    complete = torch.full((rows,), capacity, device=device, dtype=torch.int32)

    def invoke() -> torch.Tensor:
        return qsa_block_topk_stream(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=page_size,
            block_topk=512,
            queries_per_request=rows,
            max_partial_bytes=0,
            solution="cute_dsl",
            override=None,
            enable_pdl=False,
        )

    selected = invoke()
    _assert_matches_reference(
        query, keys, table, requests, complete, selected, page_size, 512
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = invoke()
    table.copy_(table.flip(1))
    graph.replay()
    _assert_matches_reference(
        query, keys, table, requests, complete, selected, page_size, 512
    )


# One layout per score kernel: prefill, dense and overlap take more than 128
# rows; split, native and both guarded small-grid scorers (with their merges)
# take fewer.
_FAR_OFFSET_LAYOUTS = [
    pytest.param(136, 32, None, "prefill", 0, id="prefill"),
    pytest.param(136, 64, None, "dense", 0, id="dense"),
    pytest.param(136, 128, None, "overlap", 0, id="overlap"),
    pytest.param(136, 128, 4, "overlap", 0, id="overlap-four-query"),
    pytest.param(8, 256, 8, "split", 0, id="split"),
    pytest.param(9, 32, None, "small", 0, id="small"),
    pytest.param(3, 128, None, "small", 16, id="guarded"),
    pytest.param(3, 256, None, "small", 8, id="guarded-compact"),
]


def _far_offset_topk(
    query: torch.Tensor, keys: torch.Tensor, table: torch.Tensor, width: int | None
) -> None:
    requests = torch.zeros(query.shape[0], device=query.device, dtype=torch.int32)
    complete = torch.full_like(requests, table.shape[1] * 64)

    def invoke() -> torch.Tensor:
        return cute_dsl_qsa_stream_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=width,
            max_partial_bytes=32 << 20,
            enable_pdl=False,
        )

    selected = invoke()
    _assert_matches_reference(query, keys, table, requests, complete, selected, 64, 512)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = invoke()
    query.normal_()
    table.copy_(table.flip(1))
    complete[::2] = 513
    graph.replay()
    _assert_matches_reference(query, keys, table, requests, complete, selected, 64, 512)


@pytest.mark.parametrize(
    ("rows", "pages", "width", "algorithm", "keep"), _FAR_OFFSET_LAYOUTS
)
def test_stream_topk_key_offsets_exceed_int32(
    device: str, rows: int, pages: int, width: int | None, algorithm: str, keep: int
) -> None:
    """Keys whose element offsets pass 2**31 are read from the far pool end."""
    # Local import: test_qsa_cute_dsl_barriers imports this module in a
    # subprocess that does not have the test directory on sys.path.
    from utils import move_pages_past_int32

    torch.manual_seed(337)
    config = stream_topk._stream_config(
        rows,
        pages * 64,
        width,
        32 << 20,
        sm_count=current_platform().sm_count,
        key_dtype=torch.bfloat16,
    )
    assert (config.algorithm, config.keep) == (algorithm, keep)
    query = torch.randn(rows, 4, 128, device=device, dtype=torch.bfloat16)
    keys = torch.randn(pages, 64, 1, 128, device=device, dtype=torch.bfloat16)
    table = torch.randperm(pages, device=device).to(torch.int32)[None]
    (pool,), table = move_pages_past_int32((keys,), table)
    # Every table page starts past 2**31 elements; slot ids still fit int32.
    assert int(table.min()) * 64 * 128 > 2**31
    _far_offset_topk(query, pool.view(-1, 1, 128), table, width)


@pytest.mark.parametrize("far_stride", ["row", "head"])
@pytest.mark.parametrize(
    ("rows", "pages", "width", "algorithm", "keep"), _FAR_OFFSET_LAYOUTS
)
def test_stream_topk_query_offsets_exceed_int32(
    device: str,
    rows: int,
    pages: int,
    width: int | None,
    algorithm: str,
    keep: int,
    far_stride: str,
) -> None:
    """Query vectors past 2**31 elements are read from the far storage end."""
    torch.manual_seed(347)
    config = stream_topk._stream_config(
        rows,
        pages * 64,
        width,
        32 << 20,
        sm_count=current_platform().sm_count,
        key_dtype=torch.bfloat16,
    )
    assert (config.algorithm, config.keep) == (algorithm, keep)
    # Each stride fits its int32 argument; only the last row (or the last
    # head of every row, for head-major storage) starts past 2**31.
    if far_stride == "row":
        stride = (2**31 // (rows - 1) // 128 + 1) * 128
        strides, size = (stride, 128, 1), (rows - 1) * stride + 512
    else:
        stride = (2**31 // 3 // 128 + 1) * 128
        strides, size = (128, stride, 1), 3 * stride + rows * 128
    assert (rows - 1) * strides[0] + 3 * strides[1] > 2**31 > max(strides)
    storage = torch.empty(size, device=device, dtype=torch.bfloat16)
    query = storage.as_strided((rows, 4, 128), strides)
    query.normal_()
    keys = torch.randn(pages * 64, 1, 128, device=device, dtype=torch.bfloat16)
    table = torch.randperm(pages, device=device).to(torch.int32)[None]
    _far_offset_topk(query, keys, table, width)


@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize(
    ("width", "rows", "pages"),
    [
        (3, 189, 128),
        (3, 192, 128),
        (3, 288, 128),
        (4, 380, 512),
        (4, 384, 511),
        (4, 384, 512),
        (4, 508, 512),
        (4, 384, 1024),
        (5, 380, 128),
        (5, 385, 127),
        (5, 385, 128),
        (5, 480, 512),
        (7, 378, 128),
        (7, 385, 128),
        (7, 448, 512),
        (9, 378, 128),
        (9, 387, 128),
        (9, 432, 512),
        (13, 390, 128),
        (129, 387, 128),
    ],
)
def test_auto_topk_uniform_requests_refresh_frontiers(
    device: str, width: int, rows: int, pages: int, enable_pdl: bool
) -> None:
    """Both sides of the routing boundary preserve per-query live frontiers."""
    from utils import assert_no_cute_compile, assert_no_triton_compile

    torch.manual_seed(429)
    query = torch.randn(rows, 4, 128, device=device, dtype=torch.bfloat16)
    query[1::17].zero_()
    keys = torch.randn(pages * 64, 1, 128, device=device, dtype=query.dtype)
    requests_count = rows // width
    table = torch.stack(
        [torch.randperm(pages, device=device) for _ in range(requests_count)]
    ).to(torch.int32)
    requests = torch.arange(
        requests_count, device=device, dtype=torch.int32
    ).repeat_interleave(width)
    complete = torch.full((rows,), pages * 64, device=device, dtype=torch.int32)

    def invoke() -> torch.Tensor:
        return qwen4_exp_qsa_block_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=width,
            max_partial_bytes=32 << 20,
            max_logits_bytes=256 << 20,
            path="auto",
            enable_pdl=enable_pdl,
            solution=None,
            override=None,
            fp8_keys=None,
        )

    invoke()
    graph = torch.cuda.CUDAGraph()
    with assert_no_cute_compile(), assert_no_triton_compile(), torch.cuda.graph(graph):
        selected = invoke()
    counts = torch.tensor(
        [0, 511, 512, 513, 1024, pages * 64], device=device, dtype=torch.int32
    )
    sample = torch.cat(
        [torch.arange(12, device=device), torch.arange(rows - 12, rows, device=device)]
    )
    for _ in range(2):
        complete.copy_(counts[torch.arange(rows, device=device) % counts.numel()])
        query.copy_(query.roll(1, dims=0))
        table.copy_(table.roll(1, dims=1))
        graph.replay()
        _assert_valid_selection(selected, complete, pages * 64)
        _assert_matches_reference(
            query[sample],
            keys,
            table,
            requests[sample],
            complete[sample],
            selected[sample],
            64,
            512,
        )
        counts = pages * 64 - counts


@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize(
    ("width", "waves"),
    [(width, 1) for width in (5, 6, 7, 8, 9, 12, 16, 33, 129)]
    + [(width, 2) for width in (9, 12, 20, 28, 36)],
)
@pytest.mark.parametrize("extra_requests", [0, 1])
def test_stream_topk_wide_requests_at_sm_wave_boundary(
    device: str, width: int, waves: int, extra_requests: int, enable_pdl: bool
) -> None:
    """Four- and eight-query tiles preserve request ownership and partial groups."""
    from utils import assert_no_cute_compile

    torch.manual_seed(971)
    tiles_per_request = (width + 3) // 4
    requests_count = (
        max(1, waves * current_platform().sm_count // tiles_per_request)
        + extra_requests
    )
    rows, pages = requests_count * width, 129
    capacity = pages * 64
    query = torch.randn(rows, 5, 128, device=device, dtype=torch.bfloat16)[:, :4]
    query[::11].zero_()
    keys = torch.randn(
        requests_count * capacity, 1, 128, device=device, dtype=query.dtype
    )
    table = torch.stack(
        [
            torch.randperm(pages, device=device) + request * pages
            for request in range(requests_count)
        ]
    ).to(torch.int32)
    requests = torch.arange(
        requests_count, device=device, dtype=torch.int32
    ).repeat_interleave(width)
    complete = torch.full((rows,), capacity, device=device, dtype=torch.int32)

    def invoke() -> torch.Tensor:
        return qsa_block_topk_stream(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=512,
            queries_per_request=width,
            max_partial_bytes=0,
            enable_pdl=enable_pdl,
            solution="cute_dsl",
            override=None,
        )

    invoke()
    graph = torch.cuda.CUDAGraph()
    with assert_no_cute_compile(), torch.cuda.graph(graph):
        selected = invoke()
    sample = torch.cat(
        [torch.arange(12, device=device), torch.arange(rows - 12, rows, device=device)]
    )
    counts = torch.tensor(
        [0, 511, 512, 513, 1023, 1024, capacity - 1, capacity],
        device=device,
        dtype=torch.int32,
    )
    for _ in range(2):
        complete.copy_(counts[torch.arange(rows, device=device) % counts.numel()])
        table.copy_(table.roll(1, dims=1))
        query.copy_(query.roll(1, dims=0))
        graph.replay()
        _assert_valid_selection(selected, complete, pages * 64)
        _assert_matches_reference(
            query[sample],
            keys,
            table,
            requests[sample],
            complete[sample],
            selected[sample],
            64,
            512,
        )
        counts = capacity - counts


def test_stream_topk_warmup_keeps_both_key_dtypes(device, monkeypatch):
    """Reuse the warmed overlap tiles for both key formats without another trace."""
    from utils import assert_no_cute_compile

    monkeypatch.setattr(stream_topk, "_COMPILED", {})
    monkeypatch.setattr(stream_topk, "_WARMED", set())
    capacity = 8192
    width = 8
    # Cross the four-query tile's one-wave limit with the same request width.
    rows = (current_platform().sm_count // 2 + 1) * width
    query = torch.ones(rows, 4, 128, device=device, dtype=torch.bfloat16)
    requests = torch.zeros(rows, device=device, dtype=torch.int32)
    table = torch.arange(capacity // 64, device=device, dtype=torch.int32)[None]
    complete = torch.full_like(requests, capacity)
    keys = torch.zeros(capacity, 1, 128, device=device, dtype=query.dtype)
    keys[::16] = 1
    caches = (keys, keys.roll(1, dims=0).to(torch.float8_e4m3fn))
    for cache in caches:
        stream_topk.warmup(
            query,
            cache,
            requests,
            max_capacity=capacity,
            max_partial_bytes=0,
            enable_pdl=False,
        )

    with assert_no_cute_compile():
        for n in (width, rows):
            for offset, cache in enumerate(caches):
                selected = cute_dsl_qsa_stream_topk(
                    query[:n],
                    cache,
                    table,
                    requests[:n],
                    complete[:n],
                    page_size=64,
                    block_topk=512,
                    queries_per_request=width,
                    max_partial_bytes=0,
                    enable_pdl=False,
                )
                winners = torch.arange(
                    offset, capacity, 16, device=device, dtype=torch.int32
                )
                torch.testing.assert_close(
                    selected.sort(1).values, winners.expand(n, -1)
                )


@pytest.mark.parametrize(
    ("request_dtype", "enable_pdl"), [(torch.int32, False), (torch.int64, True)]
)
def test_stream_topk_deep_k_startup_and_graph_refresh(
    device: str,
    monkeypatch: pytest.MonkeyPatch,
    request_dtype: torch.dtype,
    enable_pdl: bool,
) -> None:
    """Warm both K pipelines, then cross their capacity boundary without JIT."""
    from utils import assert_no_cute_compile

    monkeypatch.setattr(stream_topk, "_COMPILED", {})
    monkeypatch.setattr(stream_topk, "_WARMED", set())
    torch.manual_seed(1281)
    keys = torch.randn(2048 * 64, 1, 128, device=device, dtype=torch.bfloat16)
    prototype = torch.zeros(1, 4, 128, device=device, dtype=keys.dtype)
    prototype_requests = torch.zeros(1, device=device, dtype=request_dtype)
    stream_topk.warmup(
        prototype,
        keys,
        prototype_requests,
        max_capacity=131072,
        max_partial_bytes=0,
        enable_pdl=enable_pdl,
    )
    for width in (None, 8, 12):
        requests_count = (
            46
            if width is None
            else current_platform().sm_count // ((width + 3) // 4) + 1
        )
        rows = 137 if width is None else requests_count * width
        query = torch.randn(rows, 5, 128, device=device, dtype=keys.dtype)[:, :4]
        query[::11].zero_()
        requests = torch.arange(rows, device=device, dtype=request_dtype) // (
            width or 3
        )
        table_storage = torch.stack(
            [torch.randperm(2048, device=device) for _ in range(requests_count)]
        ).to(torch.int32)
        complete = torch.zeros(rows, device=device, dtype=torch.int32)
        sample = torch.tensor([0, 1, width or 3, rows - 1], device=device)
        for pages in (511, 512, 513, 1025, 2048):
            table = table_storage[:, :pages]
            capacity = pages * 64

            def invoke() -> torch.Tensor:
                return cute_dsl_qsa_stream_topk(
                    query,
                    keys,
                    table,
                    requests,
                    complete,
                    page_size=64,
                    block_topk=512,
                    queries_per_request=width,
                    max_partial_bytes=0,
                    enable_pdl=enable_pdl,
                )

            graph = torch.cuda.CUDAGraph()
            with assert_no_cute_compile(), torch.cuda.graph(graph):
                selected = invoke()
            counts = torch.tensor(
                [0, 511, 512, 513, 767, 768, 783, 784, capacity, 65535, 65536, 65537],
                device=device,
                dtype=torch.int32,
            ).clamp_max(capacity)
            for _ in range(2):
                complete.copy_(
                    counts[torch.arange(rows, device=device) % counts.numel()]
                )
                query.copy_(query.roll(1, dims=0))
                table.copy_(table.roll(1, dims=1))
                graph.replay()
                _assert_valid_selection(selected, complete, pages * 64)
                _assert_matches_reference(
                    query[sample],
                    keys,
                    table,
                    requests[sample],
                    complete[sample],
                    selected[sample],
                    64,
                    512,
                )
                counts = capacity - counts
