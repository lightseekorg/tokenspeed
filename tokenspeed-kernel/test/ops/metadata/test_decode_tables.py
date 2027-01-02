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

"""Runtime-sized metadata must neither recompile nor wrap large offsets."""

import pytest
import torch
from tokenspeed_kernel.ops.metadata.decode_tables import (
    _decode_tables_kernel,
    _update_slot_block_tables_kernel,
    prepare_decode_tables,
    update_slot_block_tables,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("block_id", [7, 1 << 22])
def test_dynamic_shapes_do_not_compile(block_id):
    from utils import assert_no_triton_compile

    tables = torch.empty((1, 17, 80), dtype=torch.int32, device="cuda")
    locations = torch.empty((1, 17 * 8), dtype=torch.int64, device="cuda")
    lengths = torch.full((17,), 65, dtype=torch.int32, device="cuda")

    def refresh(bs, columns, width, offset):
        raw = torch.full(
            (17, columns + offset), block_id, dtype=torch.int32, device="cuda"
        )[:, offset:]
        prepare_decode_tables(
            (raw,),
            tables,
            locations,
            lengths[:bs],
            actual_bs=bs,
            tokens_per_req=width,
            ratios=(4,),
            atom_pages_per_block=(8,),
            pages=(80,),
            page_sizes=(64,),
            targets=(None,),
        )

    refresh(1, 17, 1, 0)
    with assert_no_triton_compile(_decode_tables_kernel):
        for args in ((3, 19, 4, 1), (16, 32, 8, 0), (17, 33, 3, 3)):
            refresh(*args)
    # Eight atom pages per block and 64 tokens per page: the wide case starts at 2**31.
    first_slot = block_id * 8 * 64
    torch.testing.assert_close(
        locations[0, :3],
        torch.tensor(
            [first_slot + p for p in (62, 63, 64)], device="cuda", dtype=torch.int64
        ),
        atol=0,
        rtol=0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_source_offsets_beyond_int32():
    # Reserve the span but touch only its ends: the second row is > 2**31
    # int32 elements from the base, not merely > 2**31 bytes.
    if torch.cuda.mem_get_info()[0] < 9 * (1 << 30):
        pytest.skip("needs 9 GiB free addressable device memory")
    stride = (1 << 31) + 16
    storage = torch.empty(stride + 4, dtype=torch.int32, device="cuda")
    raw = storage.as_strided((2, 4), (stride, 1))
    raw.fill_(7)
    tables = torch.empty((1, 2, 16), dtype=torch.int32, device="cuda")
    locations = torch.empty((1, 8), dtype=torch.int64, device="cuda")
    lengths = torch.full((2,), 65, dtype=torch.int32, device="cuda")
    prepare_decode_tables(
        (raw,),
        tables,
        locations,
        lengths,
        actual_bs=2,
        tokens_per_req=4,
        ratios=(4,),
        atom_pages_per_block=(8,),
        pages=(16,),
        page_sizes=(64,),
        targets=(None,),
    )
    expected = torch.tensor(
        [56, 57, 58, 59] * 4, dtype=torch.int32, device="cuda"
    ).expand(2, -1)
    torch.testing.assert_close(tables[0], expected, atol=0, rtol=0)
    torch.testing.assert_close(
        locations[0],
        torch.tensor([3645, 3646, 3647, 3648] * 2, dtype=torch.int64, device="cuda"),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("actual_bs", [0, 2, 3])
@pytest.mark.parametrize("width", [1, 4, 8])
@pytest.mark.parametrize("atoms", [(2, 1, 4), (8, 3, 16)])
def test_cpu_decode_buffers(actual_bs, width, atoms):
    ratios, pages, sizes = (2, 1, 4), (5, 7, 3), (4, 2, 2)
    raw = torch.tensor([[-1, 3, 0, 4], [5, 0, -1, 7], [2, 3, 4, 5]], dtype=torch.int32)
    source = raw.repeat_interleave(2, dim=1)[:, ::2]
    tables = torch.full((3, 4, 7), -99, dtype=torch.int32)
    locations = torch.full((3, 3 * width + 4), -99, dtype=torch.int64)
    lengths = torch.tensor([1, 9, 100], dtype=torch.int32)
    targets = tuple(
        (
            (
                torch.empty(6, dtype=torch.int32)[::2],
                torch.empty(3, capacity * 2, dtype=torch.int32)[:, ::2],
                floor,
            )
            if g != 1
            else None
        )
        for g, (capacity, floor) in enumerate(zip(pages, (4, 1, 1)))
    )
    expected_tables, expected_locations = tables.clone(), locations.clone()
    for g in range(3):
        for row in range(3):
            for col in range(7):
                block = col // ratios[g]
                live = row < actual_bs and col < pages[g] and block < raw.shape[1]
                value = int(raw[row, block]) if live else 0
                expected_tables[g, row, col] = (
                    value * atoms[g] + col % ratios[g] if value > 0 else 0
                )
            for step in range(width):
                pos = max(int(lengths[row]) - width + step, 0)
                page_index = pos // sizes[g]
                page = int(expected_tables[g, row, page_index]) if page_index < 7 else 0
                expected_locations[g, row * width + step] = (
                    page * sizes[g] + pos % sizes[g] if page > 0 else 0
                )
    prepare_decode_tables(
        (source,) * 3,
        tables,
        locations,
        lengths,
        actual_bs=actual_bs,
        tokens_per_req=width,
        ratios=ratios,
        atom_pages_per_block=atoms,
        pages=pages,
        page_sizes=sizes,
        targets=targets,
    )
    torch.testing.assert_close(tables, expected_tables, atol=0, rtol=0)
    torch.testing.assert_close(locations, expected_locations, atol=0, rtol=0)
    for g, target in enumerate(targets):
        if target is not None:
            expected_lengths = (
                lengths.clamp_min(target[2]) if target[2] > 1 else lengths
            )
            torch.testing.assert_close(target[0], expected_lengths, atol=0, rtol=0)
            torch.testing.assert_close(
                target[1], expected_tables[g, :3, : pages[g]], atol=0, rtol=0
            )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("actual_bs", [0, 2, 4])
@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("with_row_pages", [False, True])
def test_slot_indexed_prepare_decode_tables_matches_dense(
    device, actual_bs, width, index_dtype, with_row_pages
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires GPU")
    bs = 5
    num_slots = 16
    max_blocks = 16
    ratios = (2, 1, 4)
    atoms = (4, 1, 8)
    pages = (12, 10, 16)
    sizes = (8, 4, 2)
    slot_tables = torch.zeros(
        (3, num_slots, max_blocks), dtype=torch.int32, device=device
    )
    row_slots = torch.tensor([11, 3, 14, 7, 15], dtype=index_dtype, device=device)
    row_pages = torch.tensor([5, 3, 0, 6, 4], dtype=torch.int32, device=device)
    dense_sources = []
    for g in range(3):
        dense = torch.zeros((bs, max_blocks), dtype=torch.int32, device=device)
        for r in range(actual_bs):
            s = int(row_slots[r].item())
            valid = int(row_pages[r].item())
            vals = torch.tensor(
                [(g + 1) * 100 + r * 10 + c if c % 3 != 1 else 0 for c in range(valid)],
                dtype=torch.int32,
                device=device,
            )
            slot_tables[g, s, :valid] = vals
            if with_row_pages:
                # Stale tail entries past row_pages must be masked out when
                # source_row_pages is supplied.
                slot_tables[g, s, valid:8] = 999
            dense[r, :valid] = vals
        dense_sources.append(dense)

    lengths = torch.tensor([25, 11, 1, 39, 1], dtype=torch.int32, device=device)
    ref_tables = torch.full((3, bs, 16), -77, dtype=torch.int32, device=device)
    ref_locs = torch.full((3, bs * width), -77, dtype=torch.int64, device=device)
    got_tables = ref_tables.clone()
    got_locs = ref_locs.clone()

    def make_targets():
        return tuple(
            (
                (
                    torch.full((bs,), -9, dtype=torch.int32, device=device),
                    torch.full((bs, p), -9, dtype=torch.int32, device=device),
                    floor,
                )
                if g != 1
                else None
            )
            for g, (p, floor) in enumerate(zip(pages, (4, 1, 1)))
        )

    ref_targets = make_targets()
    got_targets = make_targets()
    prepare_decode_tables(
        tuple(dense_sources),
        ref_tables,
        ref_locs,
        lengths,
        actual_bs=actual_bs,
        tokens_per_req=width,
        ratios=ratios,
        atom_pages_per_block=atoms,
        pages=pages,
        page_sizes=sizes,
        targets=ref_targets,
    )
    prepare_decode_tables(
        tuple(slot_tables[g] for g in range(3)),
        got_tables,
        got_locs,
        lengths,
        actual_bs=actual_bs,
        tokens_per_req=width,
        ratios=ratios,
        atom_pages_per_block=atoms,
        pages=pages,
        page_sizes=sizes,
        targets=got_targets,
        source_row_indices=(row_slots,) * 3,
        source_row_pages=(row_pages,) * 3 if with_row_pages else None,
        source_columns=(max_blocks,) * 3,
    )
    torch.testing.assert_close(got_tables, ref_tables, atol=0, rtol=0)
    torch.testing.assert_close(got_locs, ref_locs, atol=0, rtol=0)
    for rt, gt in zip(ref_targets, got_targets, strict=True):
        if rt is not None:
            torch.testing.assert_close(gt[0], rt[0], atol=0, rtol=0)
            torch.testing.assert_close(gt[1], rt[1], atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_slot_indexed_prepare_decode_tables_no_recompile_and_graph_replay():
    from utils import assert_no_triton_compile

    num_slots = 32
    max_blocks = 32
    slot_tables = torch.zeros(
        (2, num_slots, max_blocks), dtype=torch.int32, device="cuda"
    )
    slot_tables[0, 5, :4] = torch.tensor(
        [10, 11, 12, 13], dtype=torch.int32, device="cuda"
    )
    slot_tables[1, 5, :4] = torch.tensor(
        [20, 21, 22, 23], dtype=torch.int32, device="cuda"
    )
    slot_tables[0, 19, :3] = torch.tensor(
        [30, 31, 32], dtype=torch.int32, device="cuda"
    )
    slot_tables[1, 19, :3] = torch.tensor(
        [40, 41, 42], dtype=torch.int32, device="cuda"
    )
    tables = torch.zeros((2, 16, 64), dtype=torch.int32, device="cuda")
    locations = torch.zeros((2, 16 * 8), dtype=torch.int64, device="cuda")
    lengths = torch.full((16,), 10, dtype=torch.int32, device="cuda")
    req_slots = torch.zeros((16,), dtype=torch.int64, device="cuda")
    req_slots[:2] = torch.tensor([5, 19], dtype=torch.int64, device="cuda")

    # Warm once on dense (capture-like) with 16-aligned strides; slot-indexed
    # int64 refreshes across varying batch sizes and widths must not recompile.
    prepare_decode_tables(
        (tables[0], tables[1]),
        tables,
        locations,
        lengths[:4],
        actual_bs=0,
        tokens_per_req=1,
        ratios=(2, 1),
        atom_pages_per_block=(2, 1),
        pages=(64, 32),
        page_sizes=(4, 8),
        targets=(None, None),
    )
    with assert_no_triton_compile(_decode_tables_kernel):
        for bs, actual, width in ((1, 1, 1), (4, 2, 4), (16, 2, 8), (8, 0, 2)):
            prepare_decode_tables(
                (slot_tables[0], slot_tables[1]),
                tables,
                locations,
                lengths[:bs],
                actual_bs=actual,
                tokens_per_req=width,
                ratios=(2, 1),
                atom_pages_per_block=(2, 1),
                pages=(64, 32),
                page_sizes=(4, 8),
                targets=(None, None),
                source_row_indices=(req_slots[:bs], req_slots[:bs]),
                source_columns=(max_blocks, max_blocks),
            )

    # Verify CUDA graph replay picks up in-place updates to slot_tables,
    # req_slots, and lengths without re-capturing.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prepare_decode_tables(
                (slot_tables[0], slot_tables[1]),
                tables,
                locations,
                lengths[:4],
                actual_bs=2,
                tokens_per_req=2,
                ratios=(2, 1),
                atom_pages_per_block=(2, 1),
                pages=(64, 32),
                page_sizes=(4, 8),
                targets=(None, None),
                source_row_indices=(req_slots[:4], req_slots[:4]),
                source_columns=(max_blocks, max_blocks),
            )
    torch.cuda.current_stream().wait_stream(stream)
    slot_tables[0, 5, 4] = 99
    lengths[0] = 34
    graph.replay()
    assert tables[0, 0, 8:10].tolist() == [198, 199]
    assert tables[0, 2].abs().sum().item() == 0
    assert locations[0, :2].tolist() == [198 * 4 + 0, 198 * 4 + 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_slot_indexed_source_offsets_beyond_int32():
    if torch.cuda.mem_get_info()[0] < 9 * (1 << 30):
        pytest.skip("needs 9 GiB free addressable device memory")
    stride = (1 << 31) + 16
    storage = torch.empty(stride + 4, dtype=torch.int32, device="cuda")
    slot_table = storage.as_strided((2, 4), (stride, 1))
    slot_table[0].fill_(3)
    slot_table[1].fill_(7)
    row_slots = torch.tensor([1, 0], dtype=torch.int64, device="cuda")
    tables = torch.empty((1, 2, 16), dtype=torch.int32, device="cuda")
    locations = torch.empty((1, 8), dtype=torch.int64, device="cuda")
    lengths = torch.full((2,), 65, dtype=torch.int32, device="cuda")
    prepare_decode_tables(
        (slot_table,),
        tables,
        locations,
        lengths,
        actual_bs=2,
        tokens_per_req=4,
        ratios=(4,),
        atom_pages_per_block=(8,),
        pages=(16,),
        page_sizes=(64,),
        targets=(None,),
        source_row_indices=(row_slots,),
    )
    torch.testing.assert_close(
        tables[0, 0],
        torch.tensor([56, 57, 58, 59] * 4, dtype=torch.int32, device="cuda"),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        tables[0, 1],
        torch.tensor([24, 25, 26, 27] * 4, dtype=torch.int32, device="cuda"),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_update_slot_block_tables_writes_and_clears(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires GPU")
    slot_tables = torch.full((2, 6, 300), 99, dtype=torch.int32, device=device)
    vals = torch.arange(1, 271, dtype=torch.int32, device=device)
    runs = torch.tensor(
        [
            [0, 2, 0, 260, 0],  # multi-block write (> 256 cols)
            [0, 2, 260, 40, -1],  # trailing clear
            [1, 4, 5, 10, 260],  # second group write
            [1, 4, 0, 5, -1],  # leading clear (sliding window)
            [1, 1, 0, 300, -1],  # full-row clear
        ],
        dtype=torch.int32,
        device=device,
    )
    update_slot_block_tables(slot_tables, runs, vals)
    torch.testing.assert_close(slot_tables[0, 2, :260], vals[:260], atol=0, rtol=0)
    assert slot_tables[0, 2, 260:].abs().sum().item() == 0
    assert slot_tables[1, 4, :5].abs().sum().item() == 0
    torch.testing.assert_close(slot_tables[1, 4, 5:15], vals[260:270], atol=0, rtol=0)
    assert (slot_tables[1, 4, 15:] == 99).all()
    assert slot_tables[1, 1].abs().sum().item() == 0
    # Clear-only update with empty values tensor.
    clear_only = torch.tensor([[0, 2, 10, 20, -1]], dtype=torch.int32, device=device)
    update_slot_block_tables(
        slot_tables, clear_only, torch.empty(0, dtype=torch.int32, device=device)
    )
    assert slot_tables[0, 2, 10:30].abs().sum().item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_update_slot_block_tables_no_recompile_and_int64_offsets():
    from utils import assert_no_triton_compile

    tables = torch.zeros((2, 8, 32), dtype=torch.int32, device="cuda")
    runs = torch.tensor([[0, 1, 0, 1, 0]], dtype=torch.int32, device="cuda")
    vals = torch.tensor([42], dtype=torch.int32, device="cuda")
    update_slot_block_tables(tables, runs, vals)
    with assert_no_triton_compile(_update_slot_block_tables_kernel):
        for g, slots, cols, nruns, val_off in (
            (1, 5, 17, 1, 1),
            (3, 19, 64, 4, 3),
            (2, 16, 33, 2, 0),
        ):
            t = torch.zeros((g, slots, cols), dtype=torch.int32, device="cuda")
            v = torch.arange(1, 16, dtype=torch.int32, device="cuda")[val_off:]
            r = torch.tensor(
                [
                    [i % g, (i + 1) % slots, 0, 2, 0 if i % 2 == 0 else -1]
                    for i in range(nruns)
                ],
                dtype=torch.int32,
                device="cuda",
            )
            update_slot_block_tables(t, r, v)

    if torch.cuda.mem_get_info()[0] < 9 * (1 << 30):
        pytest.skip("needs 9 GiB free addressable device memory")
    stride = (1 << 31) + 16
    storage = torch.zeros(stride + 8, dtype=torch.int32, device="cuda")
    wide = storage.as_strided((1, 2, 8), (stride * 2, stride, 1))
    wide_runs = torch.tensor(
        [[0, 1, 2, 3, 0], [0, 1, 5, 2, -1]], dtype=torch.int32, device="cuda"
    )
    wide[0, 1, 5:7] = 77
    wide_vals = torch.tensor([11, 22, 33], dtype=torch.int32, device="cuda")
    update_slot_block_tables(wide, wide_runs, wide_vals)
    assert wide[0, 1].tolist() == [0, 0, 11, 22, 33, 0, 0, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_actual_bs_dev_dynamic_graph_replay_and_no_recompile():
    """One captured graph with actual_bs_dev serves any 0 <= actual_bs <= padded_bs
    and shares the compiled kernel with scalar actual_bs calls."""
    from utils import assert_no_triton_compile

    padded_bs = 8
    num_slots = 32
    max_blocks = 32
    ratios = (2, 1)
    atoms = (4, 1)
    pages = (64, 32)
    sizes = (4, 8)
    width = 2

    slot_tables = torch.zeros(
        (2, num_slots, max_blocks), dtype=torch.int32, device="cuda"
    )
    for s in range(1, num_slots):
        slot_tables[0, s, :6] = torch.tensor(
            [s * 10 + c + 1 for c in range(6)], dtype=torch.int32, device="cuda"
        )
        slot_tables[1, s, :5] = torch.tensor(
            [s * 20 + c + 1 for c in range(5)], dtype=torch.int32, device="cuda"
        )

    tables = torch.zeros((2, padded_bs, 64), dtype=torch.int32, device="cuda")
    locations = torch.zeros((2, padded_bs * width), dtype=torch.int64, device="cuda")
    lengths = torch.ones((padded_bs,), dtype=torch.int32, device="cuda")
    req_slots = torch.zeros((padded_bs,), dtype=torch.int64, device="cuda")
    actual_bs_dev = torch.zeros((1,), dtype=torch.int32, device="cuda")
    leaf_lens = [
        torch.zeros((padded_bs,), dtype=torch.int32, device="cuda") for _ in range(2)
    ]
    leaf_tables = [
        torch.zeros((padded_bs, p), dtype=torch.int32, device="cuda") for p in pages
    ]
    targets = (
        (leaf_lens[0], leaf_tables[0], 2),
        (leaf_lens[1], leaf_tables[1], 1),
    )

    # Warm once with scalar actual_bs and once with actual_bs_dev.
    prepare_decode_tables(
        (slot_tables[0], slot_tables[1]),
        tables,
        locations,
        lengths,
        actual_bs=0,
        tokens_per_req=width,
        ratios=ratios,
        atom_pages_per_block=atoms,
        pages=pages,
        page_sizes=sizes,
        targets=targets,
        source_row_indices=(req_slots, req_slots),
        source_columns=(max_blocks, max_blocks),
    )
    with assert_no_triton_compile(_decode_tables_kernel):
        prepare_decode_tables(
            (slot_tables[0], slot_tables[1]),
            tables,
            locations,
            lengths,
            actual_bs=0,
            actual_bs_dev=actual_bs_dev,
            tokens_per_req=width,
            ratios=ratios,
            atom_pages_per_block=atoms,
            pages=pages,
            page_sizes=sizes,
            targets=targets,
            source_row_indices=(req_slots, req_slots),
            source_columns=(max_blocks, max_blocks),
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prepare_decode_tables(
                (slot_tables[0], slot_tables[1]),
                tables,
                locations,
                lengths,
                actual_bs=0,
                actual_bs_dev=actual_bs_dev,
                tokens_per_req=width,
                ratios=ratios,
                atom_pages_per_block=atoms,
                pages=pages,
                page_sizes=sizes,
                targets=targets,
                source_row_indices=(req_slots, req_slots),
                source_columns=(max_blocks, max_blocks),
            )
    torch.cuda.current_stream().wait_stream(stream)

    ref_tables = torch.zeros_like(tables)
    ref_locs = torch.zeros_like(locations)
    ref_leaf_lens = [torch.zeros_like(x) for x in leaf_lens]
    ref_leaf_tables = [torch.zeros_like(x) for x in leaf_tables]
    ref_targets = (
        (ref_leaf_lens[0], ref_leaf_tables[0], 2),
        (ref_leaf_lens[1], ref_leaf_tables[1], 1),
    )

    for actual_bs, slots_val, lens_val in [
        (0, [], [1] * padded_bs),
        (3, [5, 19, 2], [12, 25, 7, 1, 1, 1, 1, 1]),
        (8, [1, 4, 7, 10, 13, 16, 19, 22], [5, 9, 13, 17, 21, 25, 29, 33]),
        (2, [31, 8], [39, 3, 1, 1, 1, 1, 1, 1]),
        (0, [], [1] * padded_bs),
    ]:
        actual_bs_dev.fill_(actual_bs)
        req_slots.zero_()
        if actual_bs > 0:
            req_slots[:actual_bs] = torch.tensor(
                slots_val, dtype=torch.int64, device="cuda"
            )
        lengths.copy_(torch.tensor(lens_val, dtype=torch.int32, device="cuda"))
        graph.replay()
        prepare_decode_tables(
            (slot_tables[0], slot_tables[1]),
            ref_tables,
            ref_locs,
            lengths,
            actual_bs=actual_bs,
            tokens_per_req=width,
            ratios=ratios,
            atom_pages_per_block=atoms,
            pages=pages,
            page_sizes=sizes,
            targets=ref_targets,
            source_row_indices=(req_slots, req_slots),
            source_columns=(max_blocks, max_blocks),
        )
        torch.testing.assert_close(tables, ref_tables, atol=0, rtol=0)
        torch.testing.assert_close(locations, ref_locs, atol=0, rtol=0)
        for g in range(2):
            torch.testing.assert_close(leaf_lens[g], ref_leaf_lens[g], atol=0, rtol=0)
            torch.testing.assert_close(
                leaf_tables[g], ref_leaf_tables[g], atol=0, rtol=0
            )
    graph.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_actual_bs_dev_source_offsets_beyond_int32():
    if torch.cuda.mem_get_info()[0] < 9 * (1 << 30):
        pytest.skip("needs 9 GiB free addressable device memory")
    stride = (1 << 31) + 16
    storage = torch.empty(stride + 4, dtype=torch.int32, device="cuda")
    slot_table = storage.as_strided((2, 4), (stride, 1))
    slot_table[0].fill_(3)
    slot_table[1].fill_(7)
    row_slots = torch.tensor([1, 0], dtype=torch.int64, device="cuda")
    actual_bs_dev = torch.tensor([2], dtype=torch.int32, device="cuda")
    tables = torch.empty((1, 2, 16), dtype=torch.int32, device="cuda")
    locations = torch.empty((1, 8), dtype=torch.int64, device="cuda")
    lengths = torch.full((2,), 65, dtype=torch.int32, device="cuda")
    prepare_decode_tables(
        (slot_table,),
        tables,
        locations,
        lengths,
        actual_bs=0,
        actual_bs_dev=actual_bs_dev,
        tokens_per_req=4,
        ratios=(4,),
        atom_pages_per_block=(8,),
        pages=(16,),
        page_sizes=(64,),
        targets=(None,),
        source_row_indices=(row_slots,),
    )
    torch.testing.assert_close(
        tables[0, 0],
        torch.tensor([56, 57, 58, 59] * 4, dtype=torch.int32, device="cuda"),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        tables[0, 1],
        torch.tensor([24, 25, 26, 27] * 4, dtype=torch.int32, device="cuda"),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("actual_bs", [0, 2, 4])
@pytest.mark.parametrize("use_dev_bs", [False, True])
def test_length_only_targets_and_target_repeats_parity(
    device: str, actual_bs: int, use_dev_bs: bool
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires GPU")
    bs = 4
    num_slots = 16
    max_blocks = 16
    ratios = (2, 1, 1)
    atoms = (4, 1, 1)
    pages = (12, 8, 8)
    sizes = (8, 4, 4)
    repeats = (4, 2, 1)
    width = 4

    slot_tables = torch.zeros(
        (3, num_slots, max_blocks), dtype=torch.int32, device=device
    )
    row_slots = torch.tensor([11, 3, 14, 7], dtype=torch.int64, device=device)
    for g in range(3):
        for r in range(bs):
            s = int(row_slots[r].item())
            slot_tables[g, s, :5] = torch.tensor(
                [(g + 1) * 50 + r * 7 + c + 1 for c in range(5)],
                dtype=torch.int32,
                device=device,
            )

    # Include seq_len == 0 to verify floor == 1 clamps 0 -> 1 while floor == 0 preserves 0.
    lengths = torch.tensor([0, 3, 17, 1], dtype=torch.int32, device=device)
    actual_bs_dev = (
        torch.tensor([actual_bs], dtype=torch.int32, device=device)
        if use_dev_bs
        else None
    )

    tables = torch.full((3, bs, 16), -77, dtype=torch.int32, device=device)
    locations = torch.full((3, bs * width), -77, dtype=torch.int64, device=device)
    # Group 0: full target (table + lengths, floor=4, repeat=4)
    # Group 1: length-only target (table=None, floor=1, repeat=2)
    # Group 2: length-only target (table=None, floor=0, repeat=1)
    leaf_len0 = torch.full((bs * repeats[0],), -9, dtype=torch.int32, device=device)
    leaf_tbl0 = torch.full(
        (bs * repeats[0], pages[0]), -9, dtype=torch.int32, device=device
    )
    leaf_len1 = torch.full((bs * repeats[1],), -9, dtype=torch.int32, device=device)
    leaf_len2 = torch.full((bs * repeats[2],), -9, dtype=torch.int32, device=device)

    prepare_decode_tables(
        (slot_tables[0], slot_tables[1], slot_tables[2]),
        tables,
        locations,
        lengths,
        actual_bs=0 if use_dev_bs else actual_bs,
        actual_bs_dev=actual_bs_dev,
        tokens_per_req=width,
        ratios=ratios,
        atom_pages_per_block=atoms,
        pages=pages,
        page_sizes=sizes,
        targets=(
            (leaf_len0, leaf_tbl0, 4),
            (leaf_len1, None, 1),
            (leaf_len2, None, 0),
        ),
        source_row_indices=(row_slots,) * 3,
        source_columns=(max_blocks,) * 3,
        target_repeats=repeats,
    )

    # Compare against reference tables computed without repeats/length-only.
    ref_tables = torch.full((3, bs, 16), -77, dtype=torch.int32, device=device)
    ref_locs = torch.full((3, bs * width), -77, dtype=torch.int64, device=device)
    prepare_decode_tables(
        (slot_tables[0], slot_tables[1], slot_tables[2]),
        ref_tables,
        ref_locs,
        lengths,
        actual_bs=actual_bs,
        tokens_per_req=width,
        ratios=ratios,
        atom_pages_per_block=atoms,
        pages=pages,
        page_sizes=sizes,
        targets=(None, None, None),
        source_row_indices=(row_slots,) * 3,
        source_columns=(max_blocks,) * 3,
    )
    torch.testing.assert_close(tables, ref_tables, atol=0, rtol=0)
    torch.testing.assert_close(locations, ref_locs, atol=0, rtol=0)
    torch.testing.assert_close(
        leaf_len0,
        lengths.clamp_min(4).repeat_interleave(repeats[0]),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        leaf_tbl0,
        ref_tables[0, :, : pages[0]].repeat_interleave(repeats[0], dim=0),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        leaf_len1,
        lengths.clamp_min(1).repeat_interleave(repeats[1]),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(leaf_len2, lengths, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_length_only_and_repeated_targets_no_recompile_and_graph_replay() -> None:
    from utils import assert_no_triton_compile

    num_slots = 32
    max_blocks = 16
    slot_tables = torch.zeros(
        (2, num_slots, max_blocks), dtype=torch.int32, device="cuda"
    )
    slot_tables[0, 5, :4] = torch.tensor(
        [10, 11, 12, 13], dtype=torch.int32, device="cuda"
    )
    slot_tables[1, 5, :4] = torch.tensor(
        [20, 21, 22, 23], dtype=torch.int32, device="cuda"
    )
    tables = torch.zeros((2, 16, 16), dtype=torch.int32, device="cuda")
    locations = torch.zeros((2, 16 * 4), dtype=torch.int64, device="cuda")
    lengths = torch.full((16,), 10, dtype=torch.int32, device="cuda")
    req_slots = torch.full((16,), 5, dtype=torch.int64, device="cuda")
    actual_bs_dev = torch.tensor([1], dtype=torch.int32, device="cuda")
    leaf_len0 = torch.zeros((16 * 4,), dtype=torch.int32, device="cuda")
    leaf_tbl0 = torch.zeros((16 * 4, 16), dtype=torch.int32, device="cuda")
    leaf_len1 = torch.zeros((16,), dtype=torch.int32, device="cuda")

    def run(bs: int, live: int, width: int) -> None:
        actual_bs_dev.fill_(live)
        prepare_decode_tables(
            (slot_tables[0], slot_tables[1]),
            tables,
            locations,
            lengths[:bs],
            actual_bs=0,
            actual_bs_dev=actual_bs_dev,
            tokens_per_req=width,
            ratios=(1, 1),
            atom_pages_per_block=(1, 1),
            pages=(16, 16),
            page_sizes=(64, 64),
            targets=(
                (leaf_len0[: bs * 4], leaf_tbl0[: bs * 4], 4),
                (leaf_len1[:bs], None, 1),
            ),
            source_row_indices=(req_slots[:bs], req_slots[:bs]),
            source_columns=(max_blocks, max_blocks),
            target_repeats=(4, 1),
        )

    run(1, 1, 1)
    with assert_no_triton_compile(_decode_tables_kernel):
        for bs, live, width in ((4, 2, 4), (16, 8, 4), (8, 0, 2)):
            run(bs, live, width)

    # Verify CUDA graph replay picks up dynamic actual_bs_dev updates.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prepare_decode_tables(
                (slot_tables[0], slot_tables[1]),
                tables,
                locations,
                lengths[:4],
                actual_bs=0,
                actual_bs_dev=actual_bs_dev,
                tokens_per_req=4,
                ratios=(1, 1),
                atom_pages_per_block=(1, 1),
                pages=(16, 16),
                page_sizes=(64, 64),
                targets=(
                    (leaf_len0[:16], leaf_tbl0[:16], 4),
                    (leaf_len1[:4], None, 1),
                ),
                source_row_indices=(req_slots[:4], req_slots[:4]),
                source_columns=(max_blocks, max_blocks),
                target_repeats=(4, 1),
            )
    torch.cuda.current_stream().wait_stream(stream)
    actual_bs_dev.fill_(1)
    lengths[:4].copy_(torch.tensor([0, 9, 1, 1], dtype=torch.int32, device="cuda"))
    graph.replay()
    assert leaf_len0[:8].tolist() == [4, 4, 4, 4, 9, 9, 9, 9]
    assert leaf_len1[:4].tolist() == [1, 9, 1, 1]
    assert leaf_tbl0[:4, :4].tolist() == [[10, 11, 12, 13]] * 4
    assert leaf_tbl0[4:16].abs().sum().item() == 0
    graph.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_repeated_target_offsets_beyond_int32() -> None:
    if torch.cuda.mem_get_info()[0] < 9 * (1 << 30):
        pytest.skip("needs 9 GiB free addressable device memory")
    stride = (1 << 30) + 16
    storage = torch.zeros(stride * 3 + 16, dtype=torch.int32, device="cuda")
    # Row 3 starts at offset 3 * stride > 2**31 int32 elements.
    leaf_tbl = storage.as_strided((4, 16), (stride, 1))
    leaf_len = torch.zeros((4,), dtype=torch.int32, device="cuda")
    slot_table = torch.zeros((2, 16), dtype=torch.int32, device="cuda")
    slot_table[1, :4] = torch.tensor([5, 6, 7, 8], dtype=torch.int32, device="cuda")
    row_slots = torch.tensor([1], dtype=torch.int64, device="cuda")
    tables = torch.zeros((1, 1, 16), dtype=torch.int32, device="cuda")
    locations = torch.zeros((1, 4), dtype=torch.int64, device="cuda")
    lengths = torch.tensor([12], dtype=torch.int32, device="cuda")

    prepare_decode_tables(
        (slot_table,),
        tables,
        locations,
        lengths,
        actual_bs=1,
        tokens_per_req=4,
        ratios=(1,),
        atom_pages_per_block=(1,),
        pages=(16,),
        page_sizes=(64,),
        targets=((leaf_len, leaf_tbl, 4),),
        source_row_indices=(row_slots,),
        source_columns=(16,),
        target_repeats=(4,),
    )
    assert leaf_len.tolist() == [12, 12, 12, 12]
    for e in range(4):
        assert leaf_tbl[e, :4].tolist() == [5, 6, 7, 8]


@pytest.mark.parametrize(
    "bad", ["target lengths", "target table", "source_row_indices", "source_row_pages"]
)
def test_validate_repeated_target_and_source_rows(bad):
    lengths = torch.ones(2, dtype=torch.int32)
    target = torch.empty(3 if bad == "target lengths" else 4, dtype=torch.int32)
    table = torch.empty((3 if bad == "target table" else 4, 2), dtype=torch.int32)
    vectors = {bad: (lengths[:1],)} if bad.startswith("source") else {}
    with pytest.raises(ValueError, match=bad):
        prepare_decode_tables(
            (table,),
            table[None],
            torch.empty((1, 2), dtype=torch.int64),
            lengths,
            actual_bs=2,
            tokens_per_req=1,
            ratios=(1,),
            atom_pages_per_block=(1,),
            pages=(2,),
            page_sizes=(1,),
            targets=((target, table, 0),),
            target_repeats=(2,),
            **vectors,
        )
