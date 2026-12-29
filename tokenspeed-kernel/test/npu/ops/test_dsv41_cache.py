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


"""Byte-level checks for the Ascend page-planar V4.1 cache fields."""

import pytest
import torch

pytest.importorskip("torch_npu")
from tokenspeed_kernel.numerics.torch.attention.dsv41 import torch_dsv41_cache_quantize
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_ascend_950, reason="requires Ascend 950"
)


@pytest.mark.parametrize(
    "fmt,dim,data_bytes", [("swa", 512, 512), ("global", 512, 256), ("index", 128, 64)]
)
def test_page_planar_round_trip(fmt, dim, data_bytes):
    rng = torch.Generator().manual_seed(4)
    rows = torch.randn(33, dim, generator=rng).bfloat16()
    expected, decoded = torch_dsv41_cache_quantize(rows, fmt)
    packed = dsv41.cache_pack(rows.npu(), fmt, None)
    torch.testing.assert_close(packed.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        dsv41.cache_unpack(packed, fmt, None).cpu(), decoded.bfloat16(), rtol=0, atol=0
    )
    width = packed.size(1)
    cache = torch.full((3, 64, width), 97, device="npu", dtype=torch.uint8)
    pages = cache.cpu().view(3, -1)
    slots = torch.arange(len(rows)) * 2 + 62
    slots[0] = -1
    for row, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        page, offset = divmod(slot, 64)
        pages[page, offset * data_bytes : (offset + 1) * data_bytes] = expected[
            row, :data_bytes
        ]
        scale_start = 64 * data_bytes + offset * (width - data_bytes)
        pages[page, scale_start : scale_start + width - data_bytes] = expected[
            row, data_bytes:
        ]
    dsv41.cache_scatter(rows.npu(), cache, slots.npu(), fmt)
    torch.testing.assert_close(cache.cpu().view_as(pages), pages, rtol=0, atol=0)
    read = dsv41.cache_gather(cache, slots.npu(), fmt, None)
    decoded[0].zero_()
    torch.testing.assert_close(read.cpu(), decoded.bfloat16(), rtol=0, atol=0)


def test_packed_decode_graph_replays_changed_prefixes():
    seq = torch.tensor([12, 31], device="npu", dtype=torch.int32)
    pools = torch.tensor([17, 5], device="npu", dtype=torch.int64)
    starts = torch.tensor([0, 2, 5], device="npu", dtype=torch.int32)
    outputs = tuple(
        torch.empty(n, device="npu", dtype=torch.int64) for n in (8, 8, 2, 2)
    )

    def prepare():
        dsv41.decode_rows(seq, pools, *outputs, 2, 0, 4, query_start_loc=starts)

    prepare()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        prepare()
    for boundaries, positions, requests, lengths in (
        ([0, 2, 5], [8, 9, 27, 28, 29], [0, 0, 1, 1, 1], [10, 30]),
        ([0, 1, 4], [8, 27, 28, 29], [0, 1, 1, 1], [9, 30]),
    ):
        starts.copy_(torch.tensor(boundaries, dtype=starts.dtype))
        graph.replay()
        padding = [-1] * (8 - len(positions))
        expected = (positions + padding, requests + padding, lengths, [17, 5])
        for got, want in zip(outputs, expected, strict=True):
            assert got.tolist() == want

    starts.copy_(torch.tensor([0, 5, 7], dtype=starts.dtype))
    with pytest.raises(ValueError, match="packed query intervals"):
        prepare()


def test_packed_decode_positions_and_window():
    def tensor(values):
        return torch.tensor(values, dtype=torch.int32, device="npu")

    positions, requests = tensor([0] * 4), tensor([0] * 4)
    lengths, pool = tensor([0] * 3), tensor([0] * 3)
    dsv41.decode_rows(
        tensor([9, 3]),
        tensor([12, 23]),
        positions,
        requests,
        lengths,
        pool,
        2,
        0,
        2,
        query_start_loc=tensor([0, 1, 3, 3]),
    )
    assert positions.tolist() == [7, 1, 2, -1]
    assert requests.tolist() == [0, 1, 1, -1]
    assert lengths.tolist() == [8, 3, 0]
    assert pool.tolist() == [12, 23, -1]
    write_slots = torch.empty_like(positions, dtype=torch.int64)
    read_slots = torch.empty((4, 128), device="npu", dtype=torch.int32)
    read_lens = torch.empty_like(positions)
    rope_positions = torch.empty_like(positions, dtype=torch.int32)
    dsv41.decode_window(
        positions,
        requests,
        write_slots,
        read_slots,
        read_lens,
        tensor([[1], [2], [0]]),
        3,
        rope_positions=rope_positions,
    )
    assert write_slots.tolist() == [71, 129, 130, -1]
    assert rope_positions.tolist() == [7, 1, 2, 0]
    assert read_lens.tolist() == [8, 2, 3, 0]
    assert read_slots[0, :9].tolist() == list(range(64, 72)) + [-1]


@pytest.mark.parametrize("width", [1, 4])
def test_decode_head_window_graph_replay(width):
    # Change the active rows, sequence lengths and table between graph replays.
    bs = 23
    n = bs * width
    seq = torch.arange(20, dtype=torch.int32) * 7 + 1
    pools = torch.arange(20, dtype=torch.int64).flip(0)
    source = torch.tensor([[1, 3, 0], [2, 4, 5], [4, 0, 3]], dtype=torch.int32)
    source = source.repeat(7, 1)[:20]
    seq_device, pools_device, source_device = (t.npu() for t in (seq, pools, source))

    def buffers(device):
        def buf(shape, dtype):
            return torch.full(shape, 777, device=device, dtype=dtype)

        return (
            buf((bs, 5), torch.int32),
            buf((n,), torch.int64),
            buf((n,), torch.int32),
            buf((bs,), torch.int32),
            buf((bs,), torch.int64),
            buf((n,), torch.int64),
            buf((n, 128), torch.int32),
            buf((n,), torch.int32),
            buf((n,), torch.int32),
            buf((n,), torch.bool),
            *(buf((n,), torch.int64) for _ in range(5)),
        )

    def refresh(out, src, seq_lens, pool):
        from tokenspeed_kernel.ops.attention.mla._triton.page_table import (
            copy_page_table,
        )

        table, pos, req, lengths, ids, writes, reads, lens, rope, *comp = out
        copy_page_table(src, table, live_rows=20)
        plan = dsv41.DecodeAddressOutputs(
            swa_table=table,
            swa_pages=5,
            swa_write=writes,
            swa_read=reads,
            swa_lens=lens,
            rope_positions=rope,
            tail_table=src,
            tail_pages=5,
            compressor=tuple(comp),
        )
        dsv41.decode_rows(
            seq_lens,
            pool,
            pos,
            req,
            lengths,
            ids,
            20,
            1,
            width,
            query_start_loc=None,
            cache_addresses=plan,
        )

    expected, actual = buffers("cpu"), buffers("npu")
    refresh(actual, source_device, seq_device, pools_device)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        refresh(actual, source_device, seq_device, pools_device)
    for _ in range(3):
        for buf in actual:
            buf.fill_(777)
        refresh(expected, source, seq, pools)
        graph.replay()
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
        seq.add_(64)
        source.copy_(source.roll(1, dims=0))
        seq_device.copy_(seq)
        source_device.copy_(source)


def test_decode_head_packed_predecessors_and_trailing_padding():
    width, bs, n = 5, 8, 22
    boundaries = torch.tensor([0, 2, 7, 10, 14, 19, 20, 20, 20], dtype=torch.int32)
    lengths = torch.tensor([5, 8, 31, 32, 72, 130], dtype=torch.int32)
    pool_ids = torch.tensor([3, 2, 7, 1, 0, 5], dtype=torch.int64)
    table = torch.arange(65, dtype=torch.int32).repeat(bs, 1)

    def prepare(device):
        def integers(size):
            return torch.full((size,), 777, device=device, dtype=torch.int64)

        coords = (integers(n), integers(n), integers(bs), integers(bs))
        compressor = (
            torch.empty(n, dtype=torch.bool, device=device),
            *(integers(n) for _ in range(5)),
        )
        reads = torch.empty((n, 128), dtype=torch.int32, device=device)
        plan = dsv41.DecodeAddressOutputs(
            swa_table=table[:, ::2].to(device),
            swa_pages=5,
            swa_write=integers(n),
            swa_read=reads,
            swa_lens=integers(n),
            rope_positions=torch.empty(n, dtype=torch.int32, device=device),
            tail_table=table.to(device),
            tail_pages=64,
            compressor=compressor,
        )
        dsv41.decode_rows(
            lengths.to(device),
            pool_ids.to(device),
            *coords,
            6,
            0,
            width,
            query_start_loc=boundaries.to(device),
            cache_addresses=plan,
        )
        return (
            *coords,
            *compressor,
            reads,
            plan.swa_write,
            plan.swa_lens,
            plan.rope_positions,
        )

    for actual, expected in zip(prepare("npu"), prepare("cpu"), strict=True):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
def test_decode_ordered_request_ids_are_narrowed_in_paged_schedule(id_dtype):
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
        _paged_mqa_inputs,
    )

    table = torch.tensor([[2], [2], [-1], [4], [0]], dtype=torch.int32, device="npu")
    lens = torch.tensor([17, 18, 0, 1, 0], dtype=torch.int32, device="npu")
    ids = torch.tensor([3, 3, -1, 11, -1], dtype=id_dtype, device="npu")
    meta = dsv41.new_index_metadata(
        table, lens, ids, history_rows=None, sharded_kv=False
    )
    safe, ends, scheduled = _paged_mqa_inputs(table, lens, 5, meta.source.acquire()[2])
    torch.testing.assert_close(safe.cpu(), table.cpu().clamp_min(0), rtol=0, atol=0)
    torch.testing.assert_close(ends.cpu(), lens.cpu(), rtol=0, atol=0)
    first_pad = torch.iinfo(torch.int32).min
    assert scheduled.dtype == torch.int32
    assert scheduled.tolist() == [3, 3, first_pad + 2, 11, first_pad + 4]


@pytest.mark.parametrize("width", [0, 5, 2049, 16385])
def test_decode_head_index_selection_table(width):
    # Repeated, reordered, null and padded request rows with a strided page map.
    source = torch.arange(3 * (2 * width + 1), dtype=torch.int32).view(3, -1)
    source[1, 1::4] = -7
    requests = torch.tensor([1, 0, 1, -1, 3, 2, 0], dtype=torch.int32)
    positions = torch.tensor([3, 0, 7, -1, 4, 1, 31], dtype=torch.int64)
    for ratio in (1, 2):

        def select(device):
            t = source.to(device)[:, 1::2]
            return dsv41.selection_table(
                positions.to(device), requests.to(device), t, ratio
            )

        for actual, expected in zip(select("npu"), select("cpu"), strict=True):
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_decode_head_strided_views_and_page_table_shrink():
    from tokenspeed_kernel.ops.attention.mla._triton.page_table import copy_page_table

    # Unaligned, non-unit row strides and sentinels expose writes outside a view.
    table = torch.arange(7 * 13, dtype=torch.int32).view(7, 13)
    expected = torch.full((9, 19), -77, dtype=torch.int32)
    actual = expected.npu()
    source = table.npu()
    for rows, cols in ((7, 12), (3, 5), (0, 0)):
        copy_page_table(table[:, 1 : 1 + cols], expected[:, 1:17], rows)
        copy_page_table(source[:, 1 : 1 + cols], actual[:, 1:17], rows)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    def make(device):
        def buf(shape):
            return torch.full(shape, -77, dtype=torch.int64, device=device)

        return buf((16,)), buf((8, 259)), buf((16,))

    pos = torch.tensor([-1, 0, 1, 63, 64, 125, 129, 192], dtype=torch.int64)
    req = torch.tensor([0, 2, 3, 5, 7, 3, 6, 1], dtype=torch.int32)
    for dev in ("cpu", "npu"):
        w, r, l = make(dev)
        dsv41.decode_window(
            pos.to(dev),
            req.to(dev),
            w[::2],
            r[:, 1:257:2],
            l[1::2],
            table.to(dev),
            74,
        )
        if dev == "cpu":
            ref = (w, r, l)
        else:
            for got, want in zip((w, r, l), ref, strict=True):
                torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


@pytest.mark.parametrize(
    "strides,offset,heads,padded_weights",
    [
        ((72 * 68, 68, 1), 0, 8, False),
        ((64 * 143, 143, 2), 3, 8, False),
        ((64 * 68 + 2, 68, 1), 0, 8, False),
        ((64 * 68, 68, 1), 1, 8, False),
        ((72 * 68, 68, 1), 0, 12, False),
        ((72 * 68, 68, 1), 0, 12, True),
    ],
)
def test_native_index_selects_scored_rows_and_candidate_blocks(
    strides, offset, heads, padded_weights
):
    pytest.importorskip("deep_gemm")
    # Each row has a different score equal to the number of nonzero keys.
    # Reverse physical page order and leave a hole between the live pages.
    width = 128
    ids = torch.arange(width)
    keys = (torch.arange(width)[None, :] <= ids[:, None]).bfloat16().npu()
    arena = torch.zeros(3 * strides[0] + offset, dtype=torch.uint8, device="npu")
    cache = arena.as_strided((3, 64, 68), strides, offset)
    physical = torch.cat([torch.arange(128, 192), torch.arange(64, 128)]).npu()
    dsv41.cache_scatter(keys, cache, physical, "index")
    table = torch.tensor([[2, -1, 1]], dtype=torch.int32, device="npu").expand(2, -1)
    visible = torch.tensor([0, 188], dtype=torch.int32, device="npu")
    q = torch.ones((2, heads, width), dtype=torch.bfloat16, device="npu")
    weights = torch.ones((2, heads), dtype=torch.bfloat16, device="npu")
    if heads % 8:
        from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
            _pack_queries,
        )

        stride = (heads + 7) // 8 * 8
        if padded_weights:
            # A caller can own a wider row. Its tail must not affect scores.
            backing = weights.new_full((2, stride), float("nan"))
            backing[:, :heads].copy_(weights)
            weights = backing[:, :heads]
        _, packed_weights = _pack_queries(q, weights)
        if padded_weights:
            assert packed_weights is weights
        else:
            physical = packed_weights.as_strided((2, stride), (stride, 1))
            assert not physical[:, heads:].count_nonzero().item()

    def select(candidates, block_count, history_rows=None):
        return dsv41.index_topk(
            q,
            weights,
            cache,
            table,
            visible,
            candidates,
            4,
            block_count,
            8,
            2,
            64,
            None,
            None,
            "deep_gemm",
            dsv41.new_index_metadata(
                table, visible, None, history_rows=history_rows, sharded_kv=False
            ),
        )

    rows, counts, blocks, block_counts = select(None, 2)
    assert rows.tolist() == [[-1] * 4, [184, 185, 186, 187]]
    assert counts.tolist() == [0, 4]
    assert blocks.tolist() == [[-1, -1], [22, 23]]
    assert block_counts.tolist() == [0, 2]
    candidates = torch.tensor([[-1, -1], [0, 16]], dtype=torch.int32, device="npu")
    rows, counts, _, _ = select(candidates, 0)
    assert rows.tolist() == [[-1] * 4, [132, 133, 134, 135]]
    assert counts.tolist() == [0, 4]
    dense = select(None, 2, history_rows=(2,))
    assert dense[0].tolist() == [[-1] * 4, [184, 185, 186, 187]]
    assert dense[2].tolist() == [[-1, -1], [22, 23]]


@pytest.mark.parametrize(
    "topk,candidate_topk", [(513, 0), (1, 2049), (4097, 0), (1, 4097)]
)
def test_index_rejects_capacities_outside_shared_contract(topk, candidate_topk):
    pytest.importorskip("deep_gemm")
    q = torch.ones((1, 8, 128), dtype=torch.bfloat16, device="npu")
    cache = torch.zeros((1, 64, 68), dtype=torch.uint8, device="npu")
    table = torch.zeros((1, 1), dtype=torch.int32, device="npu")
    visible = torch.ones(1, dtype=torch.int32, device="npu")
    with pytest.raises(
        ValueError, match="1 <= topk <= 512, 0 <= candidate_topk <= 2048"
    ):
        dsv41.index_topk(
            q,
            q[:, :, 0].contiguous(),
            cache,
            table,
            visible,
            None,
            topk,
            candidate_topk,
            8,
            1,
            64,
            None,
            None,
            "deep_gemm",
            dsv41.new_index_metadata(
                table, visible, None, history_rows=(1,), sharded_kv=False
            ),
        )


@pytest.mark.parametrize("mode", ["full", "candidate_source", "reindex"])
def test_decode_topk_graph_replay_reads_current_window(mode):
    pytest.importorskip("deep_gemm")
    pytest.importorskip("deep_select")
    cache = torch.zeros((2, 64, 68), dtype=torch.uint8, device="npu")
    ids = torch.arange(128)
    keys = (ids[None, :] <= ids[:, None]).bfloat16().npu()
    dsv41.cache_scatter(keys, cache, ids.npu(), "index")
    table = torch.tensor([[0, -1, 1]], dtype=torch.int32, device="npu")
    visible = torch.full((1,), 132, dtype=torch.int32, device="npu")
    candidates = (
        torch.tensor([[16, 8, 0, 16, -1]], dtype=torch.int32, device="npu")
        if mode == "reindex"
        else None
    )
    q = torch.ones((1, 32, 128), dtype=torch.bfloat16, device="npu")
    weights = torch.ones((1, 32), dtype=torch.bfloat16, device="npu")

    def select():
        return dsv41.index_topk(
            q,
            weights,
            cache,
            table,
            visible,
            candidates,
            4,
            2 if mode == "candidate_source" else 0,
            8,
            1,
            64,
            process_group=None,
            out=None,
            solution="deep_gemm",
        )

    select()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        rows, counts, blocks, block_counts = select()
    for end, expected_rows, expected_blocks in [
        (132, [128, 129, 130, 131], [7, 16]),
        (0, [], []),
        (2, [0, 1], [0]),
    ]:
        visible.fill_(end)
        graph.replay()
        assert counts.item() == len(expected_rows)
        assert rows.tolist() == [expected_rows + [-1] * (4 - len(expected_rows))]
        if mode == "candidate_source":
            assert block_counts.item() == len(expected_blocks)
            assert blocks.tolist() == [
                expected_blocks + [-1] * (2 - len(expected_blocks))
            ]


def test_native_topk_reads_only_visible_scores():
    pytest.importorskip("deep_select")
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
        _select_visible_logits,
    )

    ends = torch.tensor([0, 1, 3, 27, 2041], dtype=torch.int32)
    logits = torch.full((5, 2048), float("nan"), dtype=torch.bfloat16)
    for row, end in enumerate(ends.tolist()):
        # BF16 ties, holes in the visible region, and NaNs beyond the causal end.
        logits[row, :end] = (torch.arange(end) % 11).bfloat16()
        logits[row, 1:end:3] = -torch.inf
    n, k, ck = 5, 5, 3
    out = tuple(
        torch.empty(shape, device="npu", dtype=torch.int32)
        for shape in ((n, k), (n,), (n, ck), (n,))
    )
    table = torch.zeros((n, 32), dtype=torch.int32, device="npu")
    _select_visible_logits(logits.npu(), ends.npu(), table, 1, k, ck, out)
    rows, counts, blocks, block_counts = (x.cpu() for x in out)
    for row, end in enumerate(ends.tolist()):
        visible = logits[row, :end]
        maxima = torch.tensor([visible[b : b + 8].max() for b in range(0, end, 8)])
        if end and maxima[-1] > -torch.inf:
            maxima[-1] = torch.inf
        for scores, ids, count in (
            (visible, rows[row], counts[row]),
            (maxima, blocks[row], block_counts[row]),
        ):
            valid = scores[scores > -torch.inf]
            want = valid.topk(min(len(ids), len(valid))).values
            picked = ids[:count].long()
            assert count == len(want)
            assert torch.all(ids[count:] == -1)
            assert torch.all((picked >= 0) & (picked < len(scores)))
            assert torch.all(picked[1:] > picked[:-1])
            torch.testing.assert_close(
                scores[picked].float().sort(descending=True).values,
                want.float(),
                atol=0,
                rtol=0,
            )


def test_candidate_scores_preserve_nans_holes_and_partial_blocks():
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
        _mask_unselectable_pages,
        _prepare_candidate_blocks,
    )
    from utils import assert_no_triton_compile

    rows, pages = 5, 17
    width = pages * 64
    logits = torch.arange(width, dtype=torch.float32).bfloat16().repeat(rows, 1)
    ends = torch.tensor([0, 71, 68, 1031, width], dtype=torch.int32)
    table = torch.zeros((pages, rows), dtype=torch.int32).T
    table[2, 1] = -1
    table[3, 15] = 1
    logits[1, 70] = torch.nan
    logits[4, -8:] = -torch.inf
    device_logits = logits.npu()
    maxima, counts = _prepare_candidate_blocks(
        device_logits, ends.npu(), table.npu(), 1, 64
    )
    with assert_no_triton_compile(_mask_unselectable_pages):
        shorter = device_logits[:3, :128].contiguous()
        _prepare_candidate_blocks(shorter, ends[:3].npu(), table[:3, :2].npu(), 1, 64)
    expected_counts = (ends + 7) // 8
    torch.testing.assert_close(counts.cpu(), expected_counts)
    holes = (table < 0) | (table >= 1)
    active_holes = holes & (torch.arange(pages) * 64 < ends[:, None])
    logits.masked_fill_(active_holes.repeat_interleave(64, 1), -torch.inf)
    torch.testing.assert_close(device_logits.cpu(), logits, equal_nan=True)
    logits.masked_fill_(torch.arange(width) >= ends[:, None], -torch.inf)
    expected = logits.float().reshape(rows, -1, 8).amax(-1)
    for row, count in enumerate(expected_counts.tolist()):
        if count and expected[row, count - 1] > -torch.inf:
            expected[row, count - 1] = torch.inf
    # Only the prefix passed to DeepSelect is defined. Its end changes on
    # replay even when the same physical score storage is reused.
    for row, count in enumerate(expected_counts.tolist()):
        torch.testing.assert_close(
            maxima[row, :count].float().cpu(),
            expected[row, :count],
            equal_nan=True,
            atol=0,
            rtol=0,
        )


def test_dense_mask_large_row_stride():
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
        _mask_unselectable_pages,
    )

    # Only touch the first and last logical rows in this sparse view.
    stride = 2**31 + 64
    if torch.npu.mem_get_info()[0] < stride * 2 + (256 << 20):
        pytest.skip("requires four GiB of free NPU address space")
    scores = torch.empty_strided(
        (2, 128), (stride, 1), dtype=torch.bfloat16, device="npu"
    )
    ends = torch.tensor([128, 75], dtype=torch.int32, device="npu")
    pages = torch.tensor([[-1, 0], [1, 0]], dtype=torch.int32, device="npu")
    scores.fill_(3)
    _mask_unselectable_pages[(2, 1)](
        scores, ends, pages, stride, 1, *pages.stride(), 2, 2, True, 64
    )
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
        _prepare_candidate_blocks,
    )

    maxima, counts = _prepare_candidate_blocks(scores, ends, pages, 2, 64)
    assert counts.tolist() == [16, 10]
    assert maxima[0, :8].tolist() == [-torch.inf] * 8
    assert maxima[1, 9].item() == torch.inf
    expected = torch.full((2, 128), 3, dtype=torch.bfloat16)
    expected[0, :64] = -torch.inf
    expected[1, 75:] = -torch.inf
    torch.testing.assert_close(scores.cpu(), expected, rtol=0, atol=0)


def test_sorted_picks_compact_holes_across_query_tiles():
    pytest.importorskip("deep_select")
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
        _select_visible_logits,
        _write_sorted_picks,
    )
    from utils import assert_no_triton_compile

    k = 5
    # With only three live positions, selection must return two -inf picks
    # from the holes. DeepSelect orders the picks by ID before filtering.
    logits = torch.full((11, 64), -torch.inf, dtype=torch.bfloat16, device="npu")
    table = torch.zeros((11, 1), dtype=torch.int32, device="npu")
    logits[:, 1:8:3] = 1
    ends = torch.tensor([1, 5, 8, 10, 2, 7, 6, 5, 0, 32, 3], dtype=torch.int32).npu()
    out = tuple(
        torch.full(shape, 99, dtype=torch.int32, device="npu")
        for shape in ((11, k), (11,), (11, 0), (11,))
    )

    def check(n):
        _select_visible_logits(
            logits[:n], ends[:n], table[:n], 1, k, 0, tuple(t[:n] for t in out)
        )
        for actual, count, end in zip(
            out[0][:n].tolist(), out[1][:n].tolist(), ends[:n].tolist()
        ):
            ids = [i for i in (1, 4, 7) if i < end]
            assert count == len(ids)
            assert actual == ids + [-1] * (k - len(ids))

    check(2)
    with assert_no_triton_compile(_write_sorted_picks):
        check(11)


@pytest.mark.parametrize("candidate_topk", [0, 32])
def test_full_decode_topk_replay_tracks_visible_pages_and_holes(candidate_topk):
    pytest.importorskip("deep_select")
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
        _select_visible_logits,
    )
    from tokenspeed_kernel.ops.attention.dsv41._inputs import SelectionSlots

    # The long replay must mask pages beyond the first wave of page shards.
    pages, page_size, k = 1155, 64, 512
    width = pages * page_size
    n = 4
    base = torch.full((n, width), -torch.inf, dtype=torch.bfloat16)
    markers = [0, 7, 64, 511 * 64 + 3, 512 * 64 + 5, 1024 * 64 + 9, width - 2]
    base[:, markers] = 1
    base[:, -1] = torch.nan
    table = torch.arange(1, pages + 1, dtype=torch.int32).expand(n, -1).clone()
    table[1, 512] = -1
    table[2, 1024] = pages + 1
    table[3, 1] = -1
    gpu_table, logits = table.npu(), base.npu()
    ends = torch.zeros(n, dtype=torch.int32, device="npu")
    positions = torch.full_like(ends, -1)
    requests = torch.arange(n, dtype=torch.int32, device="npu")
    out = tuple(
        torch.empty(shape, dtype=torch.int32, device="npu")
        for shape in ((n, k), (n,), (n, candidate_topk), (n,))
    )
    physical = torch.empty_like(out[0])
    slots = SelectionSlots(physical, positions, requests, gpu_table, 2, pages + 1)

    def select():
        _select_visible_logits(
            logits, ends, gpu_table, pages + 1, k, candidate_topk, out, slots=slots
        )

    select()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        select()

    for lengths in (
        [0, 8, 65, 7],
        [0, width - 1, width - 1, width - 1],
        [65, 65, 8, 0],
    ):
        logits.copy_(base)
        ends.copy_(torch.tensor(lengths, dtype=torch.int32))
        positions.copy_(ends * 2 - 1)
        graph.replay()
        logical_out, count_out = out[0].cpu(), out[1].cpu()
        physical_out = physical.cpu()
        for row, end in enumerate(lengths):
            want = [
                x
                for x in markers
                if x < end and 1 <= table[row, x // 64].item() <= pages
            ]
            mapped = [table[row, x // 64].item() * 64 + x % 64 for x in want]
            assert count_out[row].item() == len(want)
            assert logical_out[row].tolist() == want + [-1] * (k - len(want))
            assert physical_out[row].tolist() == mapped + [-1] * (k - len(want))
            if candidate_topk:
                expected_blocks = sorted({index // 8 for index in want})
                assert out[3][row].item() == len(expected_blocks)
                assert out[2][row].tolist() == expected_blocks + [-1] * (
                    candidate_topk - len(expected_blocks)
                )


def test_sorted_picks_full_row_and_candidate_widths():
    pytest.importorskip("deep_select")
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
        _select_visible_logits,
    )

    ends = [0, 1, 16384, 16448] * 3
    ids = [1, 9, 16441]
    logits = torch.full(
        (len(ends), 16448), -torch.inf, dtype=torch.bfloat16, device="npu"
    )
    logits[:, ids] = 1
    out = tuple(
        torch.empty(shape, dtype=torch.int32, device="npu")
        for shape in ((len(ends), 512), (len(ends),), (len(ends), 2048), (len(ends),))
    )
    pages = torch.zeros(
        (len(ends), logits.shape[1] // 64), dtype=torch.int32, device="npu"
    )
    _select_visible_logits(
        logits,
        torch.tensor(ends, dtype=torch.int32, device="npu"),
        pages,
        1,
        512,
        2048,
        out,
    )
    for row, end in enumerate(ends):
        live = [i for i in ids if i < end]
        blocks = [i // 8 for i in live]
        assert out[0][row].tolist() == live + [-1] * (512 - len(live))
        assert out[2][row].tolist() == blocks + [-1] * (2048 - len(blocks))
    assert (
        out[1].tolist()
        == out[3].tolist()
        == [sum(i < end for i in ids) for end in ends]
    )


def test_sorted_picks_large_row_stride():
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
        _write_sorted_picks,
    )

    stride = 2**31 + 16
    if torch.npu.mem_get_info()[0] < stride * 2 + (256 << 20):
        pytest.skip("requires four GiB of free NPU address space")
    values = torch.empty_strided(
        (2, 4), (stride, 1), dtype=torch.bfloat16, device="npu"
    )
    values.copy_(
        torch.tensor([[1, -torch.inf, 2, -torch.inf], [-torch.inf, 3, -torch.inf, 4]])
    )
    picks = torch.arange(4, dtype=torch.int32, device="npu").repeat(2, 1)
    dest = torch.empty_like(picks)
    counts = torch.empty(2, dtype=torch.int32, device="npu")
    _write_sorted_picks[(1,)](values, picks, dest, counts, 2, 4, 4, stride, 4, 8, 4)
    assert dest.tolist() == [[0, 2, -1, -1], [1, 3, -1, -1]]
    assert counts.tolist() == [2, 2]


@pytest.mark.parametrize(
    "chunk,topk,block_topk", [(4, 4, 2), (7, 4, 2), (4, 512, 2048)]
)
def test_batched_dense_request_ranges_and_candidate_ids(chunk, topk, block_topk):
    pytest.importorskip("deep_gemm")
    # Each physical row's score increases with its index. The two requests
    # place the larger scores on different logical pages and have different holes.
    cache = torch.zeros((2, 64, 68), dtype=torch.uint8, device="npu")
    keys = (torch.arange(128)[None, :] <= torch.arange(128)[:, None]).bfloat16()
    dsv41.cache_scatter(keys.npu(), cache, torch.arange(128, device="npu"), "index")
    tables = [[1, -1, 0]] * 3 + [[0, 1, 2]] * 4
    lengths = [0, 70, 190, 1, 66, 127, 192]
    table = torch.tensor(tables, dtype=torch.int32, device="npu")
    visible = torch.tensor(lengths, dtype=torch.int32, device="npu")
    q = torch.ones((7, 8, 128), dtype=torch.bfloat16, device="npu")
    weights = torch.ones_like(q[:, :, 0]).contiguous()
    result = dsv41.index_topk(
        q,
        weights,
        cache,
        table,
        visible,
        None,
        topk,
        block_topk,
        8,
        chunk,
        64,
        None,
        None,
        "deep_gemm",
        dsv41.new_index_metadata(
            table, visible, None, history_rows=(3, 4), sharded_kv=False
        ),
    )
    expected = [[], [], [], []]
    for pages, length in zip(tables, lengths, strict=True):
        scores = {
            i: pages[i // 64] * 64 + i % 64
            for i in range(length)
            if 0 <= pages[i // 64] < 2
        }
        blocks = {}
        for row, score in scores.items():
            block = row // 8
            blocks[block] = max(blocks.get(block, -1), score)
        if (length - 1) // 8 in blocks:
            blocks[(length - 1) // 8] = float("inf")
        for offset, values, k in ((0, scores, topk), (2, blocks, block_topk)):
            picks = sorted(sorted(values, key=values.get, reverse=True)[:k])
            expected[offset].append(picks + [-1] * (k - len(picks)))
            expected[offset + 1].append(len(picks))
    for actual, reference in zip(result, expected, strict=True):
        assert actual.tolist() == reference


@pytest.mark.parametrize(
    "heads,prefill", [(32, False), (32, True), (64, False), (64, True)]
)
def test_reindex_long_history_reads_current_candidate_pages(heads, prefill):
    pytest.importorskip("deep_gemm")

    # Only two pages in a 32K-row logical history are resident. Q0 and Q1
    # disagree on which physical page holds the final (partial) block.
    def ints(x):
        return torch.tensor(x, dtype=torch.int32, device="npu")

    cache = torch.zeros((2, 72, 68), dtype=torch.uint8, device="npu")[:, :64]
    table = torch.full((4, 512), -1, dtype=torch.int32, device="npu")
    table[:, 0] = ints([1, 0, 1, 0])
    table[:, -1] = ints([0, 1, 0, 1])
    ends = ints([32765, 32765, 32765, 0])
    candidates = ints(
        [
            [4095, 16, 0, 4095, -1],
            [0, 4095, 0, 8192, -1],
            [4095, -1, -1, -1, -1],
            [-1] * 5,
        ]
    )
    candidates = candidates.T.contiguous().T
    q = torch.ones((4, heads, 128), dtype=torch.bfloat16, device="npu")
    weights = torch.ones_like(q[:, :, 0])
    slots = torch.arange(128, device="npu")
    rows = torch.arange(128)
    increasing = (rows[None, :] <= rows[:, None]).bfloat16()

    def select(blocks, topk):
        return dsv41.index_topk(
            q,
            weights,
            cache,
            table,
            ends,
            blocks,
            topk,
            0,
            8,
            4,
            64,
            None,
            None,
            "deep_gemm",
            (
                dsv41.new_index_metadata(
                    table, ends, None, history_rows=(1, 1, 1, 1), sharded_kv=False
                )
                if prefill
                else None
            ),
        )[:2]

    for keys, expected in [
        (increasing, [[2, 3, 4, 5, 6, 7], [7, 32760, 32761, 32762, 32763, 32764]]),
        (
            increasing.flip(0),
            [[0, 32760, 32761, 32762, 32763, 32764], [0, 1, 2, 3, 4, 5]],
        ),
    ]:
        dsv41.cache_scatter(keys.npu(), cache, slots, "index")
        selected, lengths = select(candidates, 6)
        assert selected.tolist() == expected + [
            [32760, 32761, 32762, 32763, 32764, -1],
            [-1] * 6,
        ]
        assert lengths.tolist() == [6, 6, 5, 0]
    if prefill and heads == 32:
        from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
            _pack_sparse_candidate_blocks,
        )
        from utils import assert_no_triton_compile

        with assert_no_triton_compile(_pack_sparse_candidate_blocks):
            whole, lens = select(candidates[:, :1], 8)
    else:
        whole, lens = select(candidates[:, :1], 8)
    assert whole.tolist() == [
        [32760, 32761, 32762, 32763, 32764, -1, -1, -1],
        list(range(8)),
        [32760, 32761, 32762, 32763, 32764, -1, -1, -1],
        [-1] * 8,
    ]
    assert lens.tolist() == [5, 8, 5, 0]
    empty, lens = select(candidates[:, :0], 6)
    assert empty.tolist() == [[-1] * 6] * 4
    assert lens.tolist() == [0] * 4


@pytest.mark.parametrize("prefill", [False, True])
def test_paged_reindex_2048_blocks_to_top512(prefill):
    pytest.importorskip("deep_gemm")
    # Each request has 32K compressed rows, and selects half of its blocks.
    # All keys have the same FP4 codes. Only their UE8M0 scales differ.
    n, heads = 2, 32
    cache = torch.empty((3, 72, 68), dtype=torch.uint8, device="npu")[:, :64]
    keys = torch.tensor([1.0, 2.0, 4.0]).repeat_interleave(64)[:, None].expand(-1, 128)
    dsv41.cache_scatter(
        keys.bfloat16().contiguous().npu(),
        cache,
        torch.arange(192, device="npu"),
        "index",
    )
    table = torch.zeros((n, 512), dtype=torch.int32)
    table[0, 248:256] = 1
    table[0, 256:] = 2
    table[1, 256:264] = 1
    table[1, :256] = 2
    candidates = torch.arange(4096, dtype=torch.int32).reshape(n, 2048)
    q = torch.ones((n, heads, 128), dtype=torch.bfloat16, device="npu")
    weights = torch.ones((n, heads), dtype=torch.bfloat16, device="npu")
    table = table.npu()
    visible = torch.full((n,), 32768, dtype=torch.int32, device="npu")
    selected, counts, _, _ = dsv41.index_topk(
        q,
        weights,
        cache,
        table,
        visible,
        candidates.npu(),
        512,
        0,
        8,
        n,
        64,
        None,
        None,
        "deep_gemm",
        dsv41.new_index_metadata(
            table,
            visible,
            None,
            history_rows=(1, 1) if prefill else None,
            sharded_kv=False,
        ),
    )
    expected = torch.arange(248 * 64, 264 * 64, dtype=torch.int32).reshape(n, 512)
    torch.testing.assert_close(selected.cpu(), expected, rtol=0, atol=0)
    assert counts.tolist() == [512, 512]


@pytest.mark.parametrize("candidate_topk", [0, 4])
def test_prefill_full_indexer_query_tile_boundary(monkeypatch, candidate_topk):
    pytest.importorskip("deep_select")
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm import ascend

    n, width = 5, 256
    rng = torch.Generator().manual_seed(412)
    cache = torch.empty((4, 64, 68), dtype=torch.uint8, device="npu")
    keys = torch.randn(width, 128, generator=rng).bfloat16().npu()
    dsv41.cache_scatter(keys, cache, torch.arange(width, device="npu"), "index")
    q = torch.randn(n, 32, 128, generator=rng).bfloat16().npu()
    weights = torch.rand(n, 32, generator=rng).bfloat16().npu()
    table = torch.tensor([[2, -1, 3, 1]], dtype=torch.int32, device="npu").expand(n, -1)
    visible = torch.tensor([0, 73, 128, 193, 251], dtype=torch.int32, device="npu")

    def select(budget):
        monkeypatch.setattr(ascend, "INDEX_LOGIT_BYTES", budget)
        metadata = dsv41.new_index_metadata(
            table, visible, None, history_rows=(n,), sharded_kv=False
        )
        return dsv41.index_topk(
            q,
            weights,
            cache,
            table,
            visible,
            None,
            16,
            candidate_topk,
            8,
            n,
            64,
            None,
            None,
            "deep_gemm",
            metadata,
        )

    # Two full two-row BF16 tiles and a final single row share one history.
    tiled = select(2 * width * 2)
    whole = select(n * width * 2)
    for actual, expected in zip(tiled, whole, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert tiled[1].tolist() == [0, 16, 16, 16, 16]


@pytest.mark.parametrize("reindex", [False, True])
def test_decode_index_query_tiles_preserve_per_request_selection(reindex):
    pytest.importorskip("deep_gemm")
    rng = torch.Generator().manual_seed(412)
    # 33 queries cross the old sparse tile boundary at 30 for 2,048 blocks.
    n, pages = 33, 64
    cache = torch.empty((pages, 64, 68), dtype=torch.uint8, device="npu")
    keys = torch.randn(pages * 64, 128, generator=rng).bfloat16().npu()
    dsv41.cache_scatter(keys, cache, torch.arange(pages * 64, device="npu"), "index")
    q = torch.randn(n, 32, 128, generator=rng).bfloat16().npu()
    weights = torch.rand(n, 32, generator=rng).bfloat16().npu()
    table = torch.randint(pages, (n, 512), dtype=torch.int32, generator=rng)
    table[:, 3::11] = -1
    table = table.npu()
    visible = torch.randint(4096, 32768, (n,), dtype=torch.int32, generator=rng)
    visible[-3:] = torch.tensor([0, 7, 73])
    visible = visible.npu()
    candidates = None
    if reindex:
        candidates = torch.randint(0, 4096, (n, 2048), dtype=torch.int32, generator=rng)
        candidates[:, :4] = torch.tensor([-1, 0, 0, 3])
        candidates = candidates.npu()

    def select(chunk):
        return dsv41.index_topk(
            q,
            weights,
            cache,
            table,
            visible,
            candidates,
            512,
            0 if reindex else 2048,
            8,
            chunk,
            64,
            None,
            None,
            "deep_gemm",
            None,
        )

    tiled = select(7)
    whole = select(n)
    for actual, expected in zip(whole, tiled, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert whole[1][-3].item() == 0
    assert whole[0][-3].eq(-1).all().item()
    assert (whole[0][-2, : whole[1][-2].item()] < 7).all().item()


@pytest.mark.parametrize("rows", [256, 288, 543, 1024])
def test_decode_workspace_covers_full_query_batch(rows):
    columns = 1048640
    keys = 2048 * 8
    for width in (columns, keys):
        workspace = dsv41.paged_decode_index_workspace_bytes(
            "npu", rows, width, candidate_blocks=2048, index_row_bytes=68
        )
        assert workspace == max(3 * rows * width * 2, rows * keys * (68 + 32))


@pytest.mark.parametrize("count", [0, 1, 37, 16896])
def test_compressor_pool_reads_previous_before_tail_write(count):
    rng = torch.Generator().manual_seed(2026)
    projection = torch.randn(count, 1024, generator=rng)
    content, scores = projection.npu().chunk(2, dim=-1)
    # Select a strided LCM field, and reuse its first live slot after pooling.
    storage = torch.randn(7, 2, 2, 640, generator=rng)
    tail = storage.npu()[..., 64:576]
    previous = torch.arange(count, dtype=torch.int32) - 1
    active = torch.arange(count) % 2 == 0
    slots = torch.full((count,), 3, dtype=torch.int64)
    writes = torch.full((count,), -1, dtype=torch.int32)
    writes[:1] = 3
    pred, addresses, mask = previous.npu(), slots.npu(), active.npu()
    weight = torch.randn(512, generator=rng).bfloat16().npu()

    if count:
        first = tail[1, 1].clone()
        old_content = content[pred.clamp_min(0)]
        old_scores = scores[pred.clamp_min(0)]
        old_content[0], old_scores[0] = first[0], first[1]
        w = torch.stack((old_scores, scores), dim=1).softmax(1)
        expected = (w[:, 0] * old_content + w[:, 1] * content).masked_fill(
            ~mask[:, None], 0
        )
    else:
        expected = content
    raw = dsv41.compressor_pool(
        content, scores, pred, tail, addresses, mask, None, None, 0
    )
    torch.testing.assert_close(raw.cpu(), expected.cpu(), atol=2e-6, rtol=1e-6)
    normalized = dsv41.compressor_pool(
        content, scores, pred, tail, addresses, mask, None, weight, 1e-6
    )
    rounded = raw.bfloat16().float()
    reference = (
        rounded
        * torch.rsqrt(rounded.square().mean(-1, keepdim=True) + 1e-6)
        * weight.float()
    ).bfloat16()
    torch.testing.assert_close(normalized.cpu(), reference.cpu(), atol=1e-5, rtol=0.008)
    dsv41.compressor_tail_scatter(content, scores, tail, writes.npu())
    expected_tail = storage[..., 64:576].clone()
    if count:
        expected_tail[1, 1] = projection[0].view(2, 512)
    torch.testing.assert_close(tail.cpu(), expected_tail, atol=0, rtol=0)


def test_decode_index_query_packing_matches_polar_in_graph():
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import _pack_queries
    from tokenspeed_kernel.ops.attention.dsv41._inputs import IndexQueryInput

    rows, heads = 32, 32
    gen = torch.Generator().manual_seed(1210)
    joint = torch.randn(rows, (64 * 512) + (heads * 128), generator=gen)
    q = joint.bfloat16().npu()[:, 64 * 512 :].view(rows, heads, 128)
    weights = torch.randn(rows, heads, generator=gen).bfloat16().npu()
    # E2M1 ties, signed zero and neutral scale groups in the unrotated prefix.
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0], device="npu")
    q[0, :, :8] = midpoints
    q[0, :, 8:16] = -midpoints
    q[0, :, 16:32] = -0.0
    q[0, :, 32:64] = 0
    inv_freq = (100000.0 ** (-torch.arange(32).float() / 32)).npu()
    angles = torch.arange(131073, device="npu", dtype=torch.float32)[:, None] * inv_freq
    table = torch.cat((angles.cos(), angles.sin()), dim=1)
    positions = torch.arange(rows, device="npu", dtype=torch.int64)
    scale = (128 * 32) ** -0.5
    query = IndexQueryInput(q, positions, table, scale)

    _pack_queries(query, weights)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual, actual_weights = _pack_queries(query, weights)
    for ids in (torch.arange(rows) + 131041, torch.tensor([-1, 0, 131072, 8] * 8)):
        positions.copy_(ids)
        # Decode originally forms complex exponentials for each row on device.
        theta = positions.clamp_min(0).float()[:, None] * inv_freq
        freqs = torch.polar(torch.ones_like(theta), theta)
        tail = torch.view_as_complex(
            q[..., -64:].float().contiguous().view(rows, heads, 32, 2)
        )
        rotated = torch.view_as_real(tail * freqs[:, None, :]).flatten(-2).bfloat16()
        expected, expected_weights = _pack_queries(
            torch.cat((q[..., :64], rotated), dim=-1), weights * scale
        )
        graph.replay()
        for result, reference in zip(
            (*actual, actual_weights), (*expected, expected_weights), strict=True
        ):
            torch.testing.assert_close(result.cpu(), reference.cpu(), atol=0, rtol=0)


def test_paged_mqa_input_metadata_follows_graph_replay():
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
        _paged_mqa_inputs,
    )

    rows, pages, physical_pages = 4, 515, 17
    table = torch.zeros((rows, pages * 2), dtype=torch.int64, device="npu")[:, ::2]
    lengths = torch.zeros(rows * 2, dtype=torch.int64, device="npu")[::2]
    _paged_mqa_inputs(table, lengths, physical_pages)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        safe, ends, requests = _paged_mqa_inputs(table, lengths, physical_pages)
    for shift in (0, 13):
        raw = (torch.arange(rows * pages).view(rows, pages) + shift) % 23 - 2
        raw[0, -1] = 1 << 33
        lens = torch.tensor([-17, 9 + shift, pages * 64 - 1, 1 << 34])
        table.copy_(raw)
        lengths.copy_(lens)
        graph.replay()
        expected = raw.masked_fill((raw < 0) | (raw >= physical_pages), 0).int()
        torch.testing.assert_close(safe.cpu(), expected)
        torch.testing.assert_close(ends.cpu(), lens.clamp(0, pages * 64).int())
        torch.testing.assert_close(
            requests.cpu(), torch.arange(rows, dtype=torch.int32)
        )


def test_paged_full_decode_rejects_unsupported_deepselect_width():
    pytest.importorskip("deep_gemm")
    # The column limit must be rejected before allocating huge logits.
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
        _DEEPSELECT_COLUMN_LIMIT,
    )

    pages = _DEEPSELECT_COLUMN_LIMIT // 64
    q = torch.zeros(1, 32, 128, device="npu", dtype=torch.bfloat16)
    weights = torch.ones(1, 32, device="npu", dtype=torch.bfloat16)
    cache = torch.zeros(1, 64, 68, device="npu", dtype=torch.uint8)
    table = torch.zeros(1, pages, device="npu", dtype=torch.int32)
    lens = torch.ones(1, device="npu", dtype=torch.int32)
    with pytest.raises(ValueError, match="logit columns per query"):
        dsv41.index_topk(
            q,
            weights,
            cache,
            table,
            lens,
            None,
            512,
            0,
            8,
            1,
            64,
            None,
            None,
            "deep_gemm",
            None,
        )


def test_paged_full_mqa_shared_queries_match_singletons_on_replay():
    pytest.importorskip("deep_gemm")
    pytest.importorskip("deep_select")
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
        _paged_mqa_inputs,
    )

    rows, pages, physical = 8, 48, 65
    rng = torch.Generator().manual_seed(12085)
    q = torch.randn(rows, 32, 128, generator=rng).bfloat16().npu()
    weights = torch.randn(rows, 32, generator=rng).bfloat16().npu()
    packed = torch.randint(256, (physical, 64 * 68), generator=rng, dtype=torch.uint8)
    packed[:, 64 * 64 :] = 126
    cache = packed.view(physical, 64, 68).npu()
    table = torch.zeros((rows, pages), dtype=torch.int32, device="npu")
    ends = torch.zeros(rows, dtype=torch.int32, device="npu")
    ids = torch.zeros_like(ends)

    def select(group):
        return dsv41.index_topk(
            q,
            weights,
            cache,
            table,
            ends,
            None,
            512,
            0,
            8,
            rows,
            64,
            None,
            None,
            "deep_gemm",
            dsv41.new_index_metadata(
                table, ends, group, history_rows=None, sharded_kv=False
            ),
        )[:2]

    select(ids)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        selected, counts = select(ids)
        _, _, scheduled = _paged_mqa_inputs(table, ends, physical, ids)

    layouts = [
        ([7, 7, 7, 7, 2, 2, 2, 2], [510, 511, 512, 513, 1800, 1801, 1802, 0]),
        ([5, 5, 3, 3, 3, 0, 0, 0], [0, 1, 2001, 2002, 2003, 64, 65, 66]),
        ([1, 0, 3, 2, 7, 4, 9, 5], [10, 0, 1030, 1024, 8, 0, 1025, 1024]),
    ]
    for request_ids, lengths in layouts:
        req = torch.tensor(request_ids, dtype=torch.int32)
        lens = torch.tensor(lengths, dtype=torch.int32)
        # Each request owns a single row of page addresses, including holes.
        page = (req[:, None] * 7 + torch.arange(pages)[None, :]) % physical
        page[:, 9] = -1
        page[:, 10] = physical
        table.copy_(page)
        ends.copy_(lens)
        ids.copy_(req)
        graph.replay()
        ref_selected, ref_counts = select(None)
        torch.testing.assert_close(selected.cpu(), ref_selected.cpu(), atol=0, rtol=0)
        torch.testing.assert_close(counts.cpu(), ref_counts.cpu(), atol=0, rtol=0)
        padding = torch.iinfo(torch.int32).min + torch.arange(rows, dtype=torch.int32)
        torch.testing.assert_close(scheduled.cpu(), torch.where(lens > 0, req, padding))


def test_paged_mqa_metadata_table_strides_and_query_counts():
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
        _paged_mqa_inputs,
        _prepare_paged_mqa_inputs,
    )
    from utils import assert_no_triton_compile

    lengths = torch.arange(32, dtype=torch.int32, device="npu")
    table = torch.tensor([[2, -1, 7, 3, 1]], dtype=torch.int32, device="npu")
    _paged_mqa_inputs(table.expand(32, -1), lengths, 7)
    with assert_no_triton_compile(_prepare_paged_mqa_inputs):
        for rows, pages in ((1, 3), (15, 5), (31, 4)):
            safe, _, _ = _paged_mqa_inputs(
                table[:, :pages].expand(rows, -1), lengths[:rows], 7
            )
            want = torch.tensor([[2, 0, 0, 3, 1]], dtype=torch.int32)
            torch.testing.assert_close(safe.cpu(), want[:, :pages].expand(rows, -1))

    # Access only two cells at either end of a table whose row offset exceeds int32.
    wide = torch.empty_strided((2, 2), (2**31 + 32, 1), dtype=torch.int32, device="npu")
    wide[0].copy_(torch.tensor([3, -1], dtype=torch.int32))
    wide[1].copy_(torch.tensor([4, 9], dtype=torch.int32))
    safe, _, _ = _paged_mqa_inputs(wide, lengths[:2], 7)
    torch.testing.assert_close(
        safe.cpu(), torch.tensor([[3, 0], [4, 0]], dtype=torch.int32)
    )


def test_decode_key_writes_match_polar_on_graph_replay():
    rows = 32
    gen = torch.Generator().manual_seed(2468)
    pos = torch.arange(rows, dtype=torch.int64, device="npu")
    slots = pos.clone()
    inv_freq = (100000.0 ** (-torch.arange(32).float() / 32)).npu()
    angles = torch.arange(131073, device="npu").float()[:, None] * inv_freq
    table = torch.cat((angles.cos(), angles.sin()), dim=1)
    weight = torch.randn(128, generator=gen).bfloat16().npu()
    main = torch.randn(rows, 512, generator=gen).bfloat16().npu()
    index = torch.randn(rows, 128, generator=gen).bfloat16().npu()
    main_cache = torch.full((3, 64, 288), 193, dtype=torch.uint8, device="npu")
    index_cache = torch.full((3, 64, 68), 193, dtype=torch.uint8, device="npu")
    expected_main = main_cache.clone()
    expected_index = index_cache.clone()

    def write_keys():
        dsv41.global_rope_scatter(main, pos, table, main_cache, slots)
        dsv41.index_key_norm_rope_scatter(
            index, weight, pos, table, 1e-6, index_cache, slots
        )

    write_keys()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        write_keys()
    main_cache.fill_(193)
    index_cache.fill_(193)
    for offset in (0, 131041):
        pos.copy_(torch.arange(rows) + offset)
        pos[::7] = -1
        slots.copy_(torch.arange(rows) * 3 + (offset % 64))
        slots[::5] = -1
        theta = pos.clamp_min(0).float()[:, None] * inv_freq
        coeff = torch.polar(torch.ones_like(theta), theta)
        norm_index = index.float()
        norm_index = (
            weight.float()
            * (
                norm_index
                * torch.rsqrt(norm_index.square().mean(-1, keepdim=True) + 1e-6)
            )
        ).bfloat16()
        for x, cache, fmt in (
            (main, expected_main, "global"),
            (norm_index, expected_index, "index"),
        ):
            pairs = torch.view_as_complex(
                x[:, -64:].float().contiguous().view(rows, 32, 2)
            )
            tail = torch.view_as_real(pairs * coeff).flatten(-2).bfloat16()
            dsv41.cache_scatter(torch.cat((x[:, :-64], tail), dim=1), cache, slots, fmt)
        graph.replay()
        torch.testing.assert_close(
            main_cache.cpu(), expected_main.cpu(), rtol=0, atol=0
        )
        torch.testing.assert_close(
            index_cache.cpu(), expected_index.cpu(), rtol=0, atol=0
        )


def test_full_indexer_fused_rope_and_cache_outputs():
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import _pack_queries
    from tokenspeed_kernel.ops.attention.dsv41._inputs import IndexQueryInput

    torch.manual_seed(971)
    n, h = 11, 8
    positions = torch.tensor([-1, 8, 3, 3, 2, 6, 4, 5, 7, 0, 1], device="npu")
    angles = (
        torch.arange(9, device="npu")[:, None]
        * torch.arange(1, 33, device="npu")[None, :].float()
        / 32
    )
    table = torch.cat((angles.cos(), angles.sin()), dim=1)

    def rotate(x):
        coeff = table[positions.clamp_min(0)].reshape(
            (n,) + (1,) * (x.ndim - 2) + (64,)
        )
        cosine, sine = coeff.chunk(2, dim=-1)
        even, odd = x[..., -64:].float().reshape(*x.shape[:-1], 32, 2).unbind(-1)
        rotated = torch.stack(
            (even * cosine - odd * sine, odd * cosine + even * sine), dim=-1
        )
        return torch.cat((x[..., :-64], rotated.flatten(-2).bfloat16()), dim=-1)

    q = torch.randn(n, h, 160).bfloat16().npu()[..., :128]
    q[1, 0, :32] = 0
    q[2, 0, :32] = -0.0
    weights = torch.randn(n, h).bfloat16().npu()
    scale = 0.125
    want, w = _pack_queries(rotate(q), weights * scale)
    got, v = _pack_queries(IndexQueryInput(q, positions, table, scale), weights)
    for actual, expected in zip((*got, v), (*want, w), strict=True):
        torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0, rtol=0)

    slots = torch.tensor([68, -1, 66, 129, 4, 65, 8, 69, 6, 9, 12], device="npu")
    for fmt, dim, size in (("index", 128, 68), ("global", 512, 288)):
        x = torch.randn(n, dim).bfloat16().npu()
        cache = torch.full((3, 64, size), 193, dtype=torch.uint8, device="npu")
        expected = cache.clone()
        if fmt == "index":
            weight = torch.randn(dim).bfloat16().npu()
            ref = x.float()
            ref = (
                ref
                * torch.rsqrt(ref.square().mean(-1, keepdim=True) + 1e-6)
                * weight.float()
            ).bfloat16()
            dsv41.index_key_norm_rope_scatter(
                x, weight, positions, table, 1e-6, cache, slots
            )
        else:
            ref = x
            dsv41.global_rope_scatter(x, positions, table, cache, slots)
        dsv41.cache_scatter(rotate(ref), expected, slots, fmt)
        torch.testing.assert_close(cache.cpu(), expected.cpu(), atol=0, rtol=0)


def test_global_slot_fusion_preserves_replay_floor_and_page_bounds():
    pos = torch.tensor([3, 4, 255, 256, -1, 0, 2**31 + 1], device="npu")
    req = torch.tensor([0, 0, 0, 0, 1, -1, 1], device="npu")
    table = torch.tensor([[2, 1], [0, 3]], dtype=torch.int32, device="npu")
    floor = torch.tensor([5, 0], device="npu")
    for f, expected in [
        (floor, [-1, 130, 127, -1, -1, -1, -1]),
        (None, [129, 130, 127, -1, -1, -1, -1]),
    ]:
        assert dsv41.global_write_slots(pos, req, table, 2, 3, f).tolist() == expected
    selected = torch.tensor(
        [[0, 1], [1, 2], [0, 127], [127, 128], [0, -1], [0, 0], [0, 64]], device="npu"
    )
    assert dsv41.global_slots(selected, pos, req, table, 2, 3).tolist() == [
        [128, 129],
        [129, -1],
        [128, 127],
        [127, -1],
        [-1, -1],
        [-1, -1],
        [-1, -1],
    ]


def test_paged_global_history_decodes_real_cache_and_null_pages():
    from tokenspeed_kernel.ops.attention.dsv41._triton.ascend import (
        _ascend_load_global_history,
    )
    from utils import assert_no_triton_compile

    pages, n = 6, 389
    cache = torch.zeros((pages, 64, 300), device="npu", dtype=torch.uint8)[:, :, :288]
    values = torch.randn((pages * 64, 512)).bfloat16().npu()
    slots = torch.arange(pages * 64, device="npu")
    dsv41.cache_scatter(values, cache, slots, "global")
    table = torch.tensor([5, 0, 4, -1, 2, 6], device="npu", dtype=torch.int32)
    logical = torch.arange(n)
    page = torch.tensor([5, 0, 4, -1, 2, 6, -1])[logical // 64]
    slots = torch.where((page > 0) & (page < pages), page * 64 + logical % 64, -1).npu()
    want = dsv41.cache_gather(cache, slots, "global", None)
    out = torch.empty((n, 513), dtype=torch.bfloat16, device="npu")[:, :512]
    dsv41.load_global_history(cache, table, out)
    torch.testing.assert_close(out.cpu(), want.cpu(), rtol=0, atol=0)
    with assert_no_triton_compile(_ascend_load_global_history):
        dsv41.load_global_history(cache, table[:2], out[:79])


def test_padded_index_query_uses_only_live_positions():
    q = torch.ones((3, 8, 128), dtype=torch.bfloat16, device="npu")
    w = q[:, :, 0].clone()
    p = torch.tensor([-1, 1, 1000], dtype=torch.int32, device="npu")
    cs = torch.cat(
        (torch.ones((2, 32), device="npu"), torch.zeros((2, 32), device="npu")), dim=1
    )
    count = torch.tensor(2, dtype=torch.int64, device="npu")
    (data, sf), out = dsv41.index_query_rope_quant(
        q, w, p, cs, 0.5, torch.float32, count
    )
    assert (
        data[2].cpu().count_nonzero().item() == out[2].cpu().count_nonzero().item() == 0
    )
    assert sf[2].tolist() == [0x01010101] * 8
    assert out[:2].tolist() == [[0.5] * 8] * 2
    assert torch.equal(data[0], data[1]) and torch.equal(sf[0], sf[1])


def test_paged_global_history_reads_above_two_gib():
    page_bytes = 64 * 288
    page = 2**31 // page_bytes + 1
    if torch.npu.mem_get_info()[0] < (page + 1) * page_bytes + (256 << 20):
        pytest.skip("requires two GiB of free NPU address space")
    cache = torch.empty((page + 1, 64, 288), dtype=torch.uint8, device="npu")
    slot = torch.tensor([page * 64], device="npu")
    x = torch.ones((1, 512), dtype=torch.bfloat16, device="npu")
    dsv41.cache_scatter(x, cache, slot, "global")
    out = torch.empty_like(x)
    dsv41.load_global_history(
        cache, torch.tensor([page], dtype=torch.int32, device="npu"), out
    )
    want = dsv41.cache_gather(cache, slot, "global", None)
    torch.testing.assert_close(out.cpu(), want.cpu(), atol=0, rtol=0)
    out.zero_()
    dsv41.load_global_histories(
        cache,
        torch.tensor([[page]], dtype=torch.int32, device="npu"),
        torch.tensor([[0, 0, 1]], device="npu"),
        out,
        max_rows=1,
    )
    torch.testing.assert_close(out.cpu(), want.cpu(), atol=0, rtol=0)


@pytest.mark.parametrize("runs", [(4, 4), (3, 5)])
def test_dense_mqa_compacts_holes_and_restores_logical_indices(runs):
    pytest.importorskip("deep_gemm")
    pytest.importorskip("deep_select")
    cache = torch.empty((2, 64, 68), dtype=torch.uint8, device="npu")
    # Physical row i has exactly i+1 nonzero channels. All live scores differ.
    ids = torch.arange(128)
    keys = (ids[None, :] <= ids[:, None]).bfloat16().npu()
    dsv41.cache_scatter(keys, cache, ids.npu(), "index")
    histories = [[1, -1, 0], [-1, 0, 2]]
    tables = [h for h, run in zip(histories, runs, strict=True) for _ in range(run)]
    ends = [0, 100, 191, 4, 63, 65, 128, 192]
    table = torch.tensor(tables, dtype=torch.int32, device="npu")
    visible = torch.tensor(ends, dtype=torch.int32, device="npu")
    q = torch.ones((8, 8, 128), dtype=torch.bfloat16, device="npu")
    weights = torch.ones_like(q[:, :, 0]).contiguous()
    # The global field has its own page IDs and causal bounds, independent
    # of the packed index-K table used by dense MQA.
    slots = dsv41.SelectionSlots(
        torch.full((8, 4), -27, dtype=torch.int32, device="npu"),
        torch.tensor([0, 41, 382, 7, 22, 2**31 + 8, -1, 100], device="npu"),
        torch.tensor([0, 1, 0, 3, -1, 1, 0, 0], dtype=torch.int32, device="npu"),
        torch.tensor([[4, 0, 2], [7, 3, 1]], device="npu"),
        2,
        6,
    )
    outputs = dsv41.index_topk(
        q,
        weights,
        cache,
        table,
        visible,
        None,
        4,
        0,
        8,
        3,
        64,
        None,
        None,
        "deep_gemm",
        dsv41.new_index_metadata(
            table, visible, None, history_rows=runs, sharded_kv=False
        ),
        slots=slots,
    )
    expected_slots = dsv41.global_slots(
        outputs[0],
        slots.positions,
        slots.requests,
        slots.table,
        slots.ratio,
        slots.pages,
    )
    torch.testing.assert_close(slots.out.cpu(), expected_slots.cpu(), atol=0, rtol=0)
    for pages, end, picks, count in zip(
        tables, ends, outputs[0].tolist(), outputs[1].tolist(), strict=True
    ):
        live = [i for i in range(end) if 0 <= pages[i // 64] < 2]
        selected = sorted(
            live, key=lambda i: pages[i // 64] * 64 + i % 64, reverse=True
        )[:4]
        assert picks == sorted(selected) + [-1] * (4 - len(selected))
        assert count == len(selected)
    assert outputs[3].tolist() == [0] * 8


def test_dense_index_pages_copy_aligned_field_in_unaligned_storage():
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend_dense import (
        pack_dense_histories,
    )

    # The field starts at byte 4 of the allocation, byte 3 of the imported storage.
    page_bytes = 64 * 68
    raw = torch.randint(
        256,
        (4 + 2 * page_bytes,),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(7),
    )
    arena = raw.npu()
    storage = torch.from_dlpack(arena[1:])
    cache = storage.as_strided((2, 64, 68), (page_bytes, 68, 1), 3)
    table = torch.tensor([[1, 0]], dtype=torch.int32, device="npu")
    ends = torch.tensor([128], dtype=torch.int32, device="npu")
    (keys, scales), *_ = pack_dense_histories(
        cache, table, ends, (1,), None, compact_pages=False
    )
    pages = raw[4:].view(2, page_bytes).flip(0)
    assert torch.equal(keys.cpu().view(torch.uint8).reshape(2, -1), pages[:, :4096])
    assert torch.equal(scales.cpu().view(torch.uint8).reshape(2, -1), pages[:, 4096:])


@pytest.mark.parametrize("compact_pages", [True, False])
def test_dense_index_pages_cross_scan_tile_and_large_physical_offset(compact_pages):
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend_dense import (
        _dense_mqa_ranges,
        _dense_page_map,
        _load_dense_index_pages,
        pack_dense_histories,
    )
    from utils import assert_no_triton_compile

    # The Ascend page copy addresses int32 words. Only initialize the last page.
    stride = 2**33
    if torch.npu.mem_get_info()[0] < stride + (256 << 20):
        pytest.skip("requires eight GiB of free NPU address space")
    cache = torch.empty_strided(
        (2, 64, 68), (stride, 68, 1), dtype=torch.uint8, device="npu"
    )
    page = torch.arange(64 * 68, dtype=torch.int32).to(torch.uint8)
    cache[1].copy_(page.reshape(64, 68))
    table = torch.full((1, 130), -1, dtype=torch.int32, device="npu")
    table[0, 129] = 1
    lengths = torch.tensor([129 * 64 + 7], dtype=torch.int32, device="npu")
    counts = torch.ones_like(lengths)
    pack_dense_histories(
        cache, table[:, :129], lengths, (1,), counts, compact_pages=compact_pages
    )

    with assert_no_triton_compile(
        _dense_page_map, _load_dense_index_pages, _dense_mqa_ranges
    ):
        (keys, scales), starts, stops, ends, logical = pack_dense_histories(
            cache, table, lengths, (1,), counts, compact_pages=compact_pages
        )
    base = 0 if compact_pages else 129 * 64
    assert starts.tolist() == [0] and stops.tolist() == ends.tolist() == [base + 7]
    assert counts.tolist() == [0]
    if compact_pages:
        assert logical[0, 0].item() == 129
    else:
        assert logical is None
        assert torch.count_nonzero(keys[:base].cpu()) == 0
        assert (scales[:base].view(torch.uint8).cpu() == 127).all()
    assert torch.equal(
        keys[base : base + 64].view(torch.uint8).cpu().flatten(), page[:4096]
    )
    assert torch.equal(
        scales[base : base + 64].view(torch.uint8).cpu().flatten(), page[4096:]
    )


@pytest.mark.parametrize("padded", [False, True])
def test_batched_global_history_writes_partial_pages_and_holes(padded):
    pages = 7
    cache = torch.zeros(
        (pages, 64, 302 if padded else 288), device="npu", dtype=torch.uint8
    )[:, :, :288]
    cache.random_(0, 126)
    table = torch.tensor(
        [[3, 0, 6], [5, 8, -1], [2, 1, 4]], dtype=torch.int32, device="npu"
    )
    entries = [(2, 0, 33), (0, 33, 197), (1, 230, 151), (0, 381, 0)]
    spans = torch.tensor(entries, dtype=torch.int64, device="npu")
    out = torch.full(
        (383, 513 if padded else 512), 17, device="npu", dtype=torch.bfloat16
    )[:, :512]
    expected = out.clone()
    for req, start, count in entries:
        dsv41.load_global_history(
            cache, table[req], expected[1 + start : 1 + start + count]
        )
    dsv41.load_global_histories(cache, table, spans, out[1:-1], max_rows=197)
    torch.testing.assert_close(
        out.cpu().view(torch.int16), expected.cpu().view(torch.int16), rtol=0, atol=0
    )


@pytest.mark.parametrize("ratio", [1, 2])
def test_full_paged_select_overwrites_poisoned_output(ratio):
    pytest.importorskip("deep_select")
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
        _select_visible_logits,
    )
    from tokenspeed_kernel.ops.attention.dsv41._inputs import SelectionSlots

    n, k, pages = 4, 512, 12
    width = pages * 64
    scores = torch.full((n, width), -torch.inf, dtype=torch.bfloat16)
    scores[0, :k] = 1
    scores[0, k - 1] = torch.inf
    scores[1:, [0, 63, 64, 129, 287, 383, 510, 511, 512]] = 1
    scores[1, 64:128] = torch.nan  # Invalid index page inside the visible range.
    scores[:, -1] = torch.nan  # Outside every visible range.
    index_table = torch.arange(pages, dtype=torch.int32).expand(n, -1).clone()
    index_table[1, 1] = -1
    index_table[2, 4] = pages
    owner_table = torch.tensor(
        [[1, 0, 3, 5, 2, 1, 4, 2, 3, 1, 4, 2], [3, 4, 1, 2, 1, 0, 4, 5, 1, 2, 1, 2]],
        dtype=torch.int32,
    )
    request = [0, 1, 2, 0]
    position = [303 * ratio - 1, 650 * ratio - 1, width * ratio - 1, -1]
    ends = torch.zeros(n, dtype=torch.int32, device="npu")
    logits, table = scores.npu(), index_table.npu()
    out = tuple(
        torch.empty(shape, dtype=torch.int32, device="npu")
        for shape in ((n, k), (n,), (n, 0), (n,))
    )
    mapped = torch.empty_like(out[0])
    slots = SelectionSlots(
        mapped,
        torch.tensor(position, device="npu"),
        torch.tensor(request, device="npu"),
        owner_table.npu(),
        ratio,
        5,
    )

    def select():
        _select_visible_logits(logits, ends, table, pages, k, 0, out, slots=slots)

    select()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        select()
    for lengths in ([0, 2, 130, 8], [width - 1] * 4, [0, 23, 11, 0]):
        for tensor in (*out, mapped):
            tensor.fill_(97)
        logits.copy_(scores)
        ends.copy_(torch.tensor(lengths, dtype=torch.int32))
        graph.replay()
        assert out[3].tolist() == [0] * n
        for i, end in enumerate(lengths):
            ids = [
                j
                for j in range(end)
                if 0 <= index_table[i, j // 64] < pages and scores[i, j] > -torch.inf
            ]
            expected_slots = []
            for j in ids:
                page = (
                    owner_table[request[i], j // 64]
                    if request[i] < len(owner_table)
                    else -1
                )
                expected_slots.append(
                    int(page) * 64 + j % 64
                    if j < (position[i] + 1) // ratio and 1 <= page < 5
                    else -1
                )
            padding = [-1] * (k - len(ids))
            assert out[0][i].tolist() == ids + padding
            assert out[1][i].item() == len(ids)
            assert mapped[i].tolist() == expected_slots + padding


def test_reindex_shared_keys_follow_graph_replay():
    # A later layer uses the same owner's keys, but new Q and a new head mix.
    # Each replay may replace the paged history and the candidate source's output.
    n, blocks = 4, 120
    rng = torch.Generator().manual_seed(1729)
    cache = torch.empty((17, 64, 68), dtype=torch.uint8, device="npu")
    second_cache = torch.empty_like(cache)
    slots = torch.arange(17 * 64, device="npu")
    table = torch.arange(16, dtype=torch.int32, device="npu").repeat(n, 1)
    lengths = torch.tensor([1024, 955, 735, 0], dtype=torch.int32, device="npu")
    candidates = torch.arange(blocks, dtype=torch.int32, device="npu").repeat(n, 1)
    alternate = candidates.flip([1]).contiguous()
    queries = [
        torch.randn(n, 32, 128, generator=rng).bfloat16().npu() for _ in range(4)
    ]
    weights = [torch.randn(n, 32, generator=rng).bfloat16().npu() for _ in queries]

    def write_keys():
        for owner in (cache, second_cache):
            keys = torch.randn(17 * 64, 128, generator=rng).bfloat16().npu()
            dsv41.cache_scatter(keys, owner, slots, "index")

    def select(bound):
        meta = dsv41.new_index_metadata(
            table,
            lengths,
            None,
            history_rows=None,
            sharded_kv=False,
            immutable_index_k=bound,
        )
        if bound is not None:
            meta.bind_immutable_index_k(second_cache)
        return [
            dsv41.index_topk(
                q,
                w,
                owner,
                table,
                lengths,
                chosen,
                32,
                0,
                8,
                n,
                64,
                None,
                None,
                "deep_gemm",
                meta,
            )[:2]
            for q, w, owner, chosen in zip(
                queries,
                weights,
                (cache, second_cache, cache, cache),
                (candidates, candidates, alternate, candidates),
                strict=True,
            )
        ]

    def check(out):
        expected = select(None)
        for (ids, counts), (ref_ids, ref_counts) in zip(out, expected, strict=True):
            torch.testing.assert_close(ids, ref_ids, rtol=0, atol=0)
            torch.testing.assert_close(counts, ref_counts, rtol=0, atol=0)

    write_keys()
    check(select(cache))
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = select(cache)
    graph.replay()
    check(result)
    previous = result[1][0].clone()
    write_keys()
    table.add_(1)
    lengths[0] = 511
    candidates[:, ::2] = -1
    alternate[:, 1::3] = -1
    graph.replay()
    check(result)
    assert not torch.equal(result[1][0], previous)
