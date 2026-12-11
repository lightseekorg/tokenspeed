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

"""GFX950/GFX1250 gluon DeepSeek V4.1 CSA2 indexer checks."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.dsv41 import (
    torch_dsv41_cache_quantize,
)
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.ops.attention.dsv41 import _metadata as dsv41_metadata
from tokenspeed_kernel.ops.attention.dsv41 import gluon as gluon_backend
from tokenspeed_kernel.ops.attention.dsv41 import triton as triton_backend
from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gluon_indexer
from tokenspeed_kernel.ops.embedding import FusedMLASetKVBufferArg
from tokenspeed_kernel.ops.embedding.triton import (
    apply_rope_mla_set_kv_buffer_triton,
    mla_rope_set_kv_buffer_args,
)
from tokenspeed_kernel.ops.gemm import bmm
from tokenspeed_kernel.ops.kvcache.triton import index_k_layernorm_fp8_scatter
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from utils import assert_no_triton_compile

pytest.importorskip("tokenspeed_triton")
pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package is optional")

_OPS = Path(__file__).resolve().parents[3] / "ops"
if str(_OPS) not in sys.path:
    sys.path.insert(0, str(_OPS))

from test_attention_dsv41_index_scan import (  # noqa: E402
    run_index_scan_graph_oracle,
    run_index_topk_full_and_reindex,
)


def _index_name() -> str:
    kernel = select_kernel(
        "attention",
        "dsv41_index_topk",
        format_signature(x=dense_tensor_format(torch.bfloat16)),
        traits={
            "native_indexer": False,
            "index_heads": 32,
            "index_k_format": "mxfp4",
            "index_shards": 1,
        },
        solution="gluon",
    )
    return kernel.name


def test_gluon_index_topk_is_selected_on_supported_amd():
    platform = current_platform()
    if platform.is_cdna4:
        assert _index_name() == "gluon_dsv41_index_topk_gfx950"
    elif platform.is_cdna5:
        assert _index_name() == "gluon_dsv41_index_topk_gfx1250"
    else:
        pytest.skip("AMD gluon DSV4.1 indexer")


@pytest.mark.parametrize(
    ("width", "expected"),
    [(32768, 4096), (131072, 1024), (1048576, 128)],
)
def test_gluon_index_topk_query_tile_bounds_logits(monkeypatch, width, expected):
    monkeypatch.setattr(dsv41_metadata, "TILED_INDEX_LOGIT_BYTES", 512 << 20)
    assert gluon_indexer._score_query_tile(8192, width) == expected
    assert expected * width * torch.float32.itemsize <= 512 << 20
    # A short call is one tile whatever the budget.
    assert gluon_indexer._score_query_tile(3, width) == 3


def test_gluon_index_topk_query_tile_keeps_int32_row_offsets(monkeypatch):
    # The scorers address logits rows as int32 row * width.
    monkeypatch.setattr(dsv41_metadata, "TILED_INDEX_LOGIT_BYTES", 64 << 30)
    width = 1 << 20
    rows = gluon_indexer._score_query_tile(1 << 20, width)
    assert rows * width < 2**31 <= (rows + 1) * width


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA/ROCm")
    return torch.device("cuda:0")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_index_scan_graph_oracle_gluon(device, dtype, require, monkeypatch):
    # Force multiple score-query tiles so graph replay covers the bounded path.
    monkeypatch.setattr(dsv41_metadata, "TILED_INDEX_LOGIT_BYTES", 256)
    monkeypatch.setattr(gluon_indexer, "_LOGITS_BUDGET_BYTES", 256)
    run_index_scan_graph_oracle(
        device, 1, dtype, None, require, "gluon", rtol=0.1, atol=0.1
    )


# Every pair of top-k, block selection (none or 17 blocks) and head count, and
# a top-k below the block count: on gfx950 the rows are then selected within the
# selected blocks (24 blocks, 192 of the 256 columns).
@pytest.mark.parametrize(
    ("topk", "candidate_topk", "heads"),
    [
        pytest.param(65, 17, 32, id="65-17-32"),
        pytest.param(65, 0, 8, id="65-0-8"),
        pytest.param(512, 0, 1, id="512-0-1"),
        pytest.param(512, 17, 8, id="512-17-8"),
        pytest.param(16, 24, 8, id="16-24-8"),
    ],
)
def test_index_topk_full_and_reindex_gluon(
    device, heads, candidate_topk, topk, require
):
    run_index_topk_full_and_reindex(
        device, "gluon", heads, candidate_topk, topk, require, match_triton=False
    )


def test_index_topk_gluon_full_above_32k(device, require, monkeypatch):
    from tokenspeed_kernel.ops.attention.dsv41 import triton as implementation

    require("attention", "dsv41_index_topk", "gluon", torch.bfloat16, "x")
    pages = 513
    rows = pages * 64
    q = torch.ones((1, 1, 128), dtype=torch.bfloat16, device=device)
    weights = torch.ones((1, 1), dtype=torch.bfloat16, device=device)
    keys = torch.zeros((rows, 128), dtype=torch.bfloat16, device=device)
    keys[-8:] = 1
    cache = torch.zeros((pages, 64, 68), dtype=torch.uint8, device=device)
    dsv41.cache_scatter(keys, cache, torch.arange(rows, device=device), "index")
    table = torch.arange(pages, dtype=torch.int32, device=device)[None]
    visible = torch.tensor([rows], dtype=torch.int32, device=device)

    def unexpected_fallback(*args, **kwargs):
        raise AssertionError("long Full unexpectedly used portable Triton")

    monkeypatch.setattr(implementation, "index_topk", unexpected_fallback)
    selected, lengths, blocks, block_lengths = dsv41.index_topk(
        q,
        weights,
        cache,
        table,
        visible,
        None,
        8,
        0,
        8,
        256,
        256,
        None,
        None,
        solution="gluon",
    )

    torch.testing.assert_close(
        selected.cpu(),
        torch.arange(rows - 8, rows, dtype=torch.int32)[None],
        rtol=0,
        atol=0,
    )
    assert lengths.item() == 8
    assert blocks.shape == (1, 0)
    assert block_lengths.item() == 0


@pytest.mark.parametrize("candidate_topk", [0, 16])
def test_index_topk_gluon_tiles_share_one_buffer_and_resolve_slots(
    device, require, monkeypatch, candidate_topk
):
    require("attention", "dsv41_index_topk", "gluon", torch.bfloat16, "x")
    if not current_platform().is_cdna4:
        pytest.skip("gfx1250 keeps 32MiB tiles, 256-query chunks and caller slots")
    g = torch.Generator(device=device).manual_seed(11)
    # More queries than the former 256-row chunk cap, over paged request tables.
    queries, requests, pages, ratio = 300, 3, 6, 2
    width = pages * 64
    cache = torch.zeros((pages + 1, 64, 68), dtype=torch.uint8, device=device)
    keys = torch.randn((width, 128), dtype=torch.bfloat16, device=device, generator=g)
    dsv41.cache_scatter(
        keys * 0.1, cache, torch.arange(64, 64 + width, device=device), "index"
    )
    # Page 0 is the null page global_slots never resolves.
    request_tables = torch.stack(
        [torch.randperm(pages, device=device, generator=g) + 1 for _ in range(requests)]
    ).to(torch.int32)
    request_ids = torch.arange(queries, device=device) % requests
    positions = torch.randint(0, width * ratio, (queries,), device=device, generator=g)
    table = request_tables[request_ids]
    visible = ((positions + 1) // ratio).to(torch.int32)
    q = torch.randn(
        (queries, 32, 128), dtype=torch.bfloat16, device=device, generator=g
    )
    weights = torch.randn(
        (queries, 32), dtype=torch.bfloat16, device=device, generator=g
    )
    name = "launch_gfx950_logits"
    launch = getattr(gluon_backend, name)
    tiles = []

    def record(
        values,
        scales,
        w,
        cache_2d,
        table,
        visible,
        candidates,
        logits,
        chunk,
        request_ids,
    ):
        tiles.append((logits.data_ptr(), logits.shape))
        return launch(
            values,
            scales,
            w,
            cache_2d,
            table,
            visible,
            candidates,
            logits,
            chunk,
            request_ids,
        )

    monkeypatch.setattr(gluon_backend, name, record)

    def run(slots):
        return dsv41.index_topk(
            q,
            weights,
            cache,
            table,
            visible,
            None,
            64,
            candidate_topk,
            8,
            queries,
            64,
            None,
            None,
            "gluon",
            slots=slots,
        )

    monkeypatch.setattr(dsv41_metadata, "TILED_INDEX_LOGIT_BYTES", 512 << 20)
    expected = run(None)
    assert tiles == [(tiles[0][0], (queries, width))]
    expected_slots = dsv41.global_slots(
        expected[0], positions, request_ids, request_tables, ratio, cache.shape[0]
    )
    assert (expected_slots >= 0).any()

    # Seven-row tiles: every tile reuses the call's single logits buffer.
    tiles.clear()
    monkeypatch.setattr(dsv41_metadata, "TILED_INDEX_LOGIT_BYTES", 7 * width * 4)
    slots = dsv41.SelectionSlots(
        torch.full((queries, 64), 4444, dtype=torch.int32, device=device),
        positions,
        request_ids,
        request_tables,
        ratio,
        cache.shape[0],
    )
    actual = run(slots)
    assert len(tiles) == -(-queries // 7)
    assert {ptr for ptr, _ in tiles} == {tiles[0][0]}
    assert [shape[0] for _, shape in tiles] == [7] * (queries // 7) + [queries % 7]
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    torch.testing.assert_close(slots.out, expected_slots, rtol=0, atol=0)


def test_index_topk_large_head_count_auto_fallback(device, require):
    run_index_topk_full_and_reindex(
        device, None, 64, 17, 65, require, match_triton=True
    )


def _check_index_logits(device, reindex, score_chunk, index_logits, init=-torch.inf):
    g = torch.Generator(device=device).manual_seed(251)
    keys = torch.randn(512, 128, device=device, dtype=torch.bfloat16, generator=g)
    keys *= 0.1
    _, key_reference = torch_dsv41_cache_quantize(keys, "index")
    # Padding between pages gives a page stride wider than the 64 * 68 payload.
    storage = torch.zeros(8, 64 * 68 + 16, device=device, dtype=torch.uint8)
    cache = storage[:, : 64 * 68].view(8, 64, 68)
    dsv41.cache_scatter(keys, cache, torch.arange(512, device=device), "index")
    q = torch.randn(2, 32, 128, device=device, dtype=torch.bfloat16, generator=g)
    q *= 0.1
    weights = torch.randn(2, 32, device=device, generator=g)
    table = torch.tensor(
        [[3, 1, -1, 2], [7, 5, 4, 6]], device=device, dtype=torch.int32
    )
    visible = torch.tensor([193, 221], device=device, dtype=torch.int32)
    candidates = (
        torch.tensor(
            [[3, 0, -1, 20, 31], [27, 4, 2, 1, -1]], device=device, dtype=torch.int32
        )
        if reindex
        else None
    )
    width = 40 if reindex else 256
    out = torch.full((2, width), init, device=device)
    values, scales, packed_weights = gluon_indexer._pack_index_q(q, weights, None, None)
    index_logits(
        values,
        scales,
        packed_weights,
        cache.flatten(1),
        table,
        visible,
        candidates,
        out,
        score_chunk,
    )

    _, q_reference = torch_dsv41_cache_quantize(q.reshape(-1, 128), "index")
    q_reference = q_reference.reshape(2, 32, 128)
    expected = torch.full((2, width), -torch.inf)
    for row in range(2):
        logical = torch.arange(width)
        if reindex:
            blocks = candidates[row].cpu()[logical // 8].long()
            logical = torch.where(blocks >= 0, blocks * 8 + logical % 8, -1)
        pages = table[row].cpu()[logical.clamp(min=0) // 64].long()
        valid = (logical >= 0) & (logical < int(visible[row])) & (pages >= 0)
        slots = pages[valid] * 64 + logical[valid] % 64
        dots = q_reference[row] @ key_reference[slots].float().T
        expected[row, valid] = (dots.relu() * weights[row].cpu()[:, None]).sum(0)
    torch.testing.assert_close(out.cpu(), expected, atol=2e-4, rtol=2e-4)


# A 40-row score chunk masks part of each CTA's key tile, and in Full mode
# CTAs span page boundaries.
@pytest.mark.parametrize("reindex", [False, True])
@pytest.mark.parametrize("score_chunk", [40, 256])
def test_gfx1250_index_logits_match_reference(device, reindex, score_chunk):
    if not current_platform().is_cdna5:
        pytest.skip("GFX1250 indexer logits")
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsv41.indexer import (
        dsv41_index_logits_gfx1250,
    )

    # Candidate logits need no pre-fill: every candidate column is written.
    _check_index_logits(
        device,
        reindex,
        score_chunk,
        dsv41_index_logits_gfx1250,
        float("nan") if reindex else -torch.inf,
    )


# Every pair of query count, score chunk, length dtype and table broadcast.
@pytest.mark.parametrize(
    ("queries", "score_chunk", "lengths_dtype", "broadcast"),
    [
        (1, 64, torch.int32, False),
        (1, 256, torch.int64, True),
        (5, 64, torch.int64, True),
        (5, 256, torch.int32, True),
        (5, 256, torch.int64, False),
    ],
)
def test_gfx1250_page_tile_index_logits_match_reference(
    device, queries, score_chunk, lengths_dtype, broadcast
):
    """Whole-page scorer: written columns, skipped pages and untouched tails."""
    if not current_platform().is_cdna5:
        pytest.skip("GFX1250 indexer logits")
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsv41.indexer import (
        dsv41_index_logits_gfx1250,
    )

    g = torch.Generator(device=device).manual_seed(253)
    pages = 9
    keys = torch.randn(pages * 64, 128, device=device, generator=g).to(torch.bfloat16)
    keys *= 0.1
    _, key_reference = torch_dsv41_cache_quantize(keys, "index")
    storage = torch.zeros(pages, 64 * 68 + 16, device=device, dtype=torch.uint8)
    cache = storage[:, : 64 * 68].view(pages, 64, 68)
    dsv41.cache_scatter(keys, cache, torch.arange(pages * 64, device=device), "index")
    # A null page, a page past the cache, and a reused page.
    row = torch.tensor([3, 1, -1, 2, 9, 0, 5, 3], device=device, dtype=torch.int32)
    table = (
        row[None].expand(queries, -1)
        if broadcast
        else torch.stack([row.roll(i) for i in range(queries)])
    )
    width = row.numel() * 64
    visible = torch.tensor(
        [600, 0, 61, 300, 129, 448, 7, 512][:queries],
        device=device,
        dtype=lengths_dtype,
    )
    q = torch.randn(queries, 32, 128, device=device, generator=g).to(torch.bfloat16)
    q *= 0.1
    weights = torch.randn(queries, 32, device=device, generator=g)
    values, scales, packed_weights = gluon_indexer._pack_index_q(q, weights, None, None)
    out = torch.full((queries, width), float("nan"), device=device)
    dsv41_index_logits_gfx1250(
        values,
        scales,
        packed_weights,
        cache.flatten(1),
        table,
        visible,
        None,
        out,
        score_chunk,
    )

    _, q_reference = torch_dsv41_cache_quantize(q.reshape(-1, 128), "index")
    q_reference = q_reference.reshape(queries, 32, 128)
    logical = torch.arange(width)
    for query in range(queries):
        visible_rows = min(int(visible[query]), width)
        written = (visible_rows + 7) // 8 * 8
        physical = table[query].cpu()[logical // 64].long()
        valid = (logical < visible_rows) & (physical >= 0) & (physical < pages)
        expected = torch.full((written,), -torch.inf)
        slots = physical[valid] * 64 + logical[valid] % 64
        dots = q_reference[query] @ key_reference[slots].float().T
        expected[valid[:written]] = (dots.relu() * weights[query].cpu()[:, None]).sum(0)
        got = out[query].cpu()
        torch.testing.assert_close(got[:written], expected, atol=2e-4, rtol=2e-4)
        assert got[written:].isnan().all()


@pytest.mark.parametrize("reindex", [False, True])
@pytest.mark.parametrize("score_chunk", [40, 256])
def test_gfx950_index_logits_match_reference(device, reindex, score_chunk):
    if not current_platform().is_cdna4:
        pytest.skip("GFX950 indexer logits")
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer import (
        dsv41_index_logits_gfx950,
    )

    _check_index_logits(
        device,
        reindex,
        score_chunk,
        lambda *args: dsv41_index_logits_gfx950(*args, None),
    )


@pytest.mark.parametrize("solution", ["triton", "gluon"])
@pytest.mark.parametrize("missing_page", [-1, 3])
def test_index_topk_missing_latest_page(device, require, solution, missing_page):
    require("attention", "dsv41_index_topk", solution, torch.bfloat16, "x")
    q = torch.ones((3, 32, 128), dtype=torch.bfloat16, device=device)
    weights = -torch.ones((3, 32), dtype=torch.bfloat16, device=device)
    cache = torch.zeros((3, 64, 68), dtype=torch.uint8, device=device)
    dsv41.cache_scatter(
        torch.ones((192, 128), dtype=torch.bfloat16, device=device),
        cache,
        torch.arange(192, device=device),
        "index",
    )
    table = torch.tensor(
        [[0, missing_page, 2, missing_page], [missing_page] * 4, [0, 1, 2, 0]],
        dtype=torch.int32,
        device=device,
    )
    visible = torch.tensor([256, 256, 0], dtype=torch.int32, device=device)
    rows, row_lens, blocks, block_lens = dsv41.index_topk(
        q, weights, cache, table, visible, None, 512, 32, 8, 2, 64, None, None, solution
    )
    expected_rows = torch.cat(
        [torch.arange(64, device=device), torch.arange(128, 192, device=device)]
    ).to(torch.int32)
    expected_blocks = torch.cat(
        [torch.arange(8, device=device), torch.arange(16, 24, device=device)]
    ).to(torch.int32)
    torch.testing.assert_close(rows[0, :128], expected_rows)
    torch.testing.assert_close(blocks[0, :16], expected_blocks)
    assert row_lens.tolist() == [128, 0, 0]
    assert block_lens.tolist() == [16, 0, 0]
    assert (rows[0, 128:] == -1).all() and (rows[1:] == -1).all()
    assert (blocks[0, 16:] == -1).all() and (blocks[1:] == -1).all()


@pytest.mark.parametrize("solution", ["triton", "gluon"])
@pytest.mark.parametrize(("length", "expected_block"), [(256, 31), (320, 31)])
def test_index_topk_latest_block_outside_table(
    device, require, solution, length, expected_block
):
    require("attention", "dsv41_index_topk", solution, torch.bfloat16, "x")
    q = torch.ones((1, 32, 128), dtype=torch.bfloat16, device=device)
    weights = -torch.ones((1, 32), dtype=torch.bfloat16, device=device)
    cache = torch.zeros((3, 64, 68), dtype=torch.uint8, device=device)
    keys = (
        torch.arange(1, 193, dtype=torch.bfloat16, device=device)[:, None]
        .expand(-1, 128)
        .contiguous()
    )
    dsv41.cache_scatter(keys, cache, torch.arange(192, device=device), "index")
    table = torch.tensor([[0, 1, 2, 2]], dtype=torch.int32, device=device)
    visible = torch.tensor([length], dtype=torch.int32, device=device)
    output = dsv41.index_topk(
        q, weights, cache, table, visible, None, 16, 1, 8, 1, 64, None, None, solution
    )
    assert output[2].item() == expected_block
    assert output[3].item() == 1
    # Visibility is capped to table capacity without modifying the caller's input.
    assert visible.item() == length


# A gap between arena pages leaves a page stride that is not a 16-byte multiple.
# Every page layout under reindexing, and the Full scan over the arena view.
@pytest.mark.parametrize(
    ("reindex", "byte_stride", "page_gap"),
    [
        pytest.param(False, 1, 0, id="False-arena"),
        pytest.param(True, 1, 0, id="True-arena"),
        pytest.param(True, 2, 0, id="True-byte-strided"),
        pytest.param(True, 1, 13, id="True-unaligned-pages"),
    ],
)
def test_index_topk_preserves_arena_page_stride(
    device, require, monkeypatch, reindex, byte_stride, page_gap
):
    require("attention", "dsv41_index_topk", "gluon", torch.bfloat16, "x")
    q = torch.ones((1, 32, 128), dtype=torch.bfloat16, device=device)
    weights = torch.ones((1, 32), dtype=torch.bfloat16, device=device)
    page_bytes = 2 * 64 * 68 * byte_stride
    storage = torch.zeros((4, page_bytes + page_gap), dtype=torch.uint8, device=device)
    arena = storage[:, :page_bytes].view(4, 2, 64, 68 * byte_stride)
    cache = arena[:, 0, :, ::byte_stride]
    assert not cache.is_contiguous()
    dsv41.cache_scatter(
        torch.ones((256, 128), dtype=torch.bfloat16, device=device),
        cache,
        torch.arange(256, device=device),
        "index",
    )
    table = torch.arange(4, dtype=torch.int32, device=device).unsqueeze(0)
    visible = torch.tensor([320], dtype=torch.int32, device=device)
    candidates = (
        torch.tensor([[0, 16, 32, -1]], dtype=torch.int32, device=device)
        if reindex
        else None
    )
    candidate_topk = 0 if reindex else 32

    def run(pages):
        return dsv41.index_topk(
            q,
            weights,
            pages,
            table,
            visible,
            candidates,
            512,
            candidate_topk,
            8,
            1,
            64,
            None,
            None,
            "gluon",
        )

    expected = run(cache.contiguous())
    name = (
        "launch_gfx950_logits"
        if current_platform().is_cdna4
        else "launch_gfx1250_logits"
    )
    launch = getattr(gluon_backend, name)
    calls = []

    def check_page_view(
        values,
        scales,
        w,
        cache_2d,
        table,
        visible,
        candidates,
        logits,
        score_chunk_size,
        **extra,
    ):
        assert cache_2d.stride(1) == 1
        if byte_stride == 1 and not page_gap:
            assert cache_2d.data_ptr() == cache.data_ptr()
            assert cache_2d.stride(0) == cache.stride(0)
        else:
            assert cache_2d.is_contiguous()
            assert cache_2d.data_ptr() != cache.data_ptr()
        calls.append((cache_2d.shape, score_chunk_size))
        return launch(
            values,
            scales,
            w,
            cache_2d,
            table,
            visible,
            candidates,
            logits,
            score_chunk_size,
            **extra,
        )

    monkeypatch.setattr(gluon_backend, name, check_page_view)
    actual = run(cache)
    assert calls == [((4, 64 * 68), 64)]
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert actual[1].item() == (16 if reindex else 256)


# The pack compiles per head count only (rows and strides are runtime, see
# test_index_query_planes_do_not_specialize_on_rows_or_row_strides): every
# head count dense and strided, plus an empty batch.
@pytest.mark.parametrize(
    ("rows", "heads", "strided"),
    [
        (0, 32, False),
        (6, 1, True),
        (6, 4, False),
        (6, 32, True),
        (257, 1, False),
        (257, 4, True),
        (257, 32, False),
    ],
)
def test_index_query_planes_match_codec_and_padding(device, rows, heads, strided):
    torch.manual_seed(333)
    storage = torch.randn(rows, heads * 2, 128, dtype=torch.bfloat16, device=device)
    ws = torch.randn(rows, heads * 2, dtype=torch.bfloat16, device=device)
    q = storage[:, ::2] if strided else storage[:, :heads].contiguous()
    w = ws[:, ::2] if strided else ws[:, :heads].contiguous()
    packed = triton_backend.cache_pack(
        q.contiguous().reshape(rows * heads, 128), "index", None
    )
    expected_values = packed[:, :64].reshape(rows, heads, 64).contiguous()
    expected_scales = (
        packed[:, 64:68].contiguous().view(torch.int32).reshape(rows, heads)
    )
    if heads < 32:
        expected_values = torch.nn.functional.pad(
            expected_values, (0, 0, 0, 32 - heads)
        )
        expected_scales = torch.nn.functional.pad(expected_scales, (0, 32 - heads))
    expected_weights = torch.nn.functional.pad(w.float(), (0, 32 - heads))
    actual = gluon_indexer._pack_index_q(q, w, None, None)
    for got, expected in zip(
        actual, (expected_values, expected_scales, expected_weights)
    ):
        assert got.is_contiguous()
        torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_index_query_planes_large_inner_stride(device):
    stride = 1 << 25
    elements = 191 * stride + 1
    required_bytes = elements * torch.bfloat16.itemsize
    if torch.cuda.mem_get_info(device)[0] < required_bytes + (256 << 20):
        pytest.skip("requires space for a large-stride query view")
    storage = torch.empty(elements, dtype=torch.bfloat16, device=device)
    # Keep wrapped int32 reads in bounds so a regression fails by value.
    storage.as_strided((192,), (stride,)).fill_(-17)
    q = storage.as_strided((1, 1, 128), (0, 0, stride), storage_offset=64 * stride)
    q.copy_(torch.arange(128, dtype=torch.bfloat16, device=device).view(1, 1, 128))
    w = torch.ones(1, 1, dtype=torch.bfloat16, device=device)
    expected = gluon_indexer._pack_index_q(q.contiguous(), w, None, None)
    actual = gluon_indexer._pack_index_q(q, w, None, None)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_index_query_planes_do_not_specialize_on_rows_or_row_strides(device):
    q = torch.randn(257, 32, 128, dtype=torch.bfloat16, device=device)
    w = torch.randn(257, 32, dtype=torch.bfloat16, device=device)
    gluon_indexer._pack_index_q(q[:6], w[:6], None, None)
    with assert_no_triton_compile(gluon_indexer._pack_index_queries_padded):
        for rows in (12, 24, 48, 96, 192, 257):
            gluon_indexer._pack_index_q(q[:rows], w[:rows], None, None)
        for padding in (1, 7, 31):
            padded_q = torch.randn(12, 32 * 128 + padding, dtype=q.dtype, device=device)
            padded_w = torch.randn(12, 32 + padding, dtype=w.dtype, device=device)
            gluon_indexer._pack_index_q(
                padded_q[:, : 32 * 128].view(12, 32, 128), padded_w[:, :32], None, None
            )


# The absorb folds only where it reproduces the grouped decode GEMM's sums:
# 12 heads of 128 by 512, at most 64 rows.
@pytest.mark.parametrize(
    ("rows", "mla", "absorb"),
    [(8, False, False), (8, True, True), (65, True, False)],
    ids=["pack", "mla-absorb", "mla-unfolded"],
)
def test_index_k_scatter_and_pack_query_matches_separate_ops(device, rows, mla, absorb):
    if absorb and not current_platform().is_cdna4:
        pytest.skip("GFX950 MLA query absorb")
    torch.manual_seed(257)
    heads, nope, rope, rank = 12, 128, 64, 512
    slots = torch.randperm(256, device=device)[:rows]
    index_k = torch.randn(rows, 128, device=device, dtype=torch.bfloat16)
    norm_weight, norm_bias = torch.randn(2, 128, device=device, dtype=torch.bfloat16)
    projected = torch.randn(
        rows, heads * (nope + rope) + 32 * 128, device=device, dtype=torch.bfloat16
    )
    mla_q, index_q = projected.split([heads * (nope + rope), 32 * 128], dim=1)
    index_q = index_q.view(rows, 32, 128)
    plane = torch.randint(0, 256, (256, 68), device=device, dtype=torch.uint8)
    expected = {"plane": plane.clone()}
    index_k_layernorm_fp8_scatter(
        expected["plane"],
        index_k,
        norm_weight,
        norm_bias,
        slots,
        eps=1e-6,
        page_size=64,
        group_size=32,
        write_mask=None,
        index_k_format="mxfp4",
    )
    expected["codes"], expected["scales"] = triton_backend.pack_index_queries(index_q)
    actual = {"plane": plane}
    mla_args = {}
    if mla:
        q_nope, q_pe = mla_q.view(rows, heads, -1).split([nope, rope], dim=-1)
        w_kc = torch.randn(
            heads, rank, nope, device=device, dtype=torch.bfloat16
        ).transpose(1, 2)
        latent = torch.randn(rows, 1, rank + rope, device=device, dtype=torch.bfloat16)
        kv = torch.randint(
            0, 256, (4, 64, rank + rope), device=device, dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        absorbed = torch.empty(rows, heads, rank, device=device, dtype=torch.bfloat16)
        bmm(q_nope.transpose(0, 1), w_kc.transpose(1, 2), out=absorbed.transpose(0, 1))

        def mla_write(kv_buffer, absorbed_query, query):
            return {
                "positions": slots,
                "q_rope": q_pe,
                "k_rope": latent[..., rank:],
                "cos_sin_cache": None,
                "is_neox": False,
                "fused_mla_set_kv_buffer_arg": FusedMLASetKVBufferArg(
                    k_nope=latent[..., :rank],
                    kv_buffer=kv_buffer,
                    cache_loc=slots,
                    q_nope=absorbed_query,
                    sanitize=True,
                    write_mask=None,
                ),
                "q_rope_out": query,
            }

        expected["query"] = torch.empty(
            rows, heads, rank + rope, device=device, dtype=torch.float8_e4m3fn
        )
        expected["kv"] = kv.clone()
        apply_rope_mla_set_kv_buffer_triton(
            **mla_write(expected["kv"], absorbed, expected["query"])
        )
        query = actual["query"] = torch.empty_like(expected["query"])
        actual["kv"] = kv
        assert triton_backend.mla_query_absorb_folds(q_nope, w_kc) == absorb
        if absorb:
            mla_args["mla_rope"] = mla_rope_set_kv_buffer_args(
                **mla_write(kv, None, query[..., rank:])
            )
            mla_args["mla_absorb"] = (q_nope, w_kc, query[..., :rank])
        else:
            mla_args["mla_rope"] = mla_rope_set_kv_buffer_args(
                **mla_write(kv, absorbed, query)
            )
    actual["codes"], actual["scales"] = (
        triton_backend.index_k_layernorm_scatter_and_pack_query(
            plane,
            index_k,
            norm_weight,
            norm_bias,
            slots,
            index_q,
            eps=1e-6,
            page_size=64,
            write_mask=None,
            **mla_args,
        )
    )
    for name, want in expected.items():
        assert torch.equal(actual[name].view(torch.uint8), want.view(torch.uint8)), name
