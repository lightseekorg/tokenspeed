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
    dsv41.decode_window(
        positions,
        requests,
        write_slots,
        read_slots,
        read_lens,
        tensor([[1], [2], [0]]),
        3,
    )
    assert write_slots.tolist() == [71, 129, 130, -1]
    assert read_lens.tolist() == [8, 2, 3, 0]
    assert read_slots[0, :9].tolist() == list(range(64, 72)) + [-1]


@pytest.mark.parametrize("strided", [False, True])
def test_native_index_selects_scored_rows_and_candidate_blocks(strided):
    pytest.importorskip("deep_gemm")
    # Each row has a different score equal to the number of nonzero keys.
    # Reverse physical page order and leave a hole between the live pages.
    width, heads = 128, 8
    ids = torch.arange(width)
    keys = (torch.arange(width)[None, :] <= ids[:, None]).bfloat16().npu()
    arena = torch.zeros((3, 64, 143), dtype=torch.uint8, device="npu")
    cache = (
        arena[:, :, 3:139:2]
        if strided
        else torch.zeros((3, 72, 68), dtype=torch.uint8, device="npu")[:, :64]
    )
    physical = torch.cat([torch.arange(128, 192), torch.arange(64, 128)]).npu()
    dsv41.cache_scatter(keys, cache, physical, "index")
    table = torch.tensor([[2, -1, 1]], dtype=torch.int32, device="npu").expand(2, -1)
    visible = torch.tensor([0, 188], dtype=torch.int32, device="npu")
    q = torch.ones((2, heads, width), dtype=torch.bfloat16, device="npu")
    weights = torch.ones((2, heads), dtype=torch.bfloat16, device="npu")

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
            dsv41.new_index_metadata(table, visible, None, history_rows=history_rows),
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
    _select_visible_logits(logits.npu(), ends.npu(), k, ck, out)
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
    logits = torch.full((11, 32), -torch.inf, dtype=torch.bfloat16, device="npu")
    logits[:, 1:8:3] = 1
    ends = torch.tensor([1, 5, 8, 10, 2, 7, 6, 5, 0, 32, 3], dtype=torch.int32).npu()
    out = tuple(
        torch.full(shape, 99, dtype=torch.int32, device="npu")
        for shape in ((11, k), (11,), (11, 0), (11,))
    )

    def check(n):
        _select_visible_logits(logits[:n], ends[:n], k, 0, tuple(t[:n] for t in out))
        for actual, count, end in zip(
            out[0][:n].tolist(), out[1][:n].tolist(), ends[:n].tolist()
        ):
            ids = [i for i in (1, 4, 7) if i < end]
            assert count == len(ids)
            assert actual == ids + [-1] * (k - len(ids))

    check(2)
    with assert_no_triton_compile(_write_sorted_picks):
        check(11)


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
    _select_visible_logits(
        logits, torch.tensor(ends, dtype=torch.int32, device="npu"), 512, 2048, out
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
    _write_sorted_picks[(1,)](values, picks, dest, counts, 2, 4, stride, 4, 8, 4)
    assert dest.tolist() == [[0, 2, -1, -1], [1, 3, -1, -1]]
    assert counts.tolist() == [2, 2]


@pytest.mark.parametrize("chunk", [4, 7])
def test_batched_dense_request_ranges_and_candidate_ids(chunk):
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
        4,
        2,
        8,
        chunk,
        64,
        None,
        None,
        "deep_gemm",
        dsv41.new_index_metadata(table, visible, None, history_rows=(3, 4)),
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
        for offset, values, k in ((0, scores, 4), (2, blocks, 2)):
            picks = sorted(sorted(values, key=values.get, reverse=True)[:k])
            expected[offset].append(picks + [-1] * (k - len(picks)))
            expected[offset + 1].append(len(picks))
    for actual, reference in zip(result, expected, strict=True):
        assert actual.tolist() == reference


@pytest.mark.parametrize("heads", [32, 64])
def test_reindex_long_history_reads_current_candidate_pages(heads):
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


def test_paged_reindex_2048_blocks_to_top512():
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
    selected, counts, _, _ = dsv41.index_topk(
        q,
        weights,
        cache,
        table.npu(),
        torch.full((n,), 32768, dtype=torch.int32, device="npu"),
        candidates.npu(),
        512,
        0,
        8,
        n,
        64,
        None,
        None,
        "deep_gemm",
    )
    expected = torch.arange(248 * 64, 264 * 64, dtype=torch.int32).reshape(n, 512)
    torch.testing.assert_close(selected.cpu(), expected, rtol=0, atol=0)
    assert counts.tolist() == [512, 512]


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
