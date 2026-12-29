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

import numpy as np
import pytest
import torch
from tokenspeed_kernel.ops.kvcache import zero_page_groups
from tokenspeed_kernel.ops.kvcache.index_k_scale import (
    decode_index_k_scale,
    encode_index_k_scale,
    index_k_scale_dtype,
    index_k_scale_ue8m0,
    round_index_k_scale,
)
from tokenspeed_kernel.ops.kvcache.triton import (
    _copy_page_fields_kernel,
    _copy_state_rows_kernel,
    _index_k_layernorm_fp8_scatter_kernel,
    _index_k_layernorm_scatter_kernel,
    _state_verify_commit_rows_kernel,
    _store_kv_cache_kernel,
    _store_state_rows_kernel,
    _zero_page_fields_kernel,
    _zero_page_groups_kernel,
    copy_page_fields,
    copy_state_rows,
    fused_fp8_set_kv_buffer,
    index_k_block_split_scatter,
    index_k_layernorm_fp8_scatter,
    index_k_layernorm_scatter,
    state_verify_commit_rows,
    store_kv_cache,
    store_state_rows,
    transfer_kv_all_layer,
    transfer_kv_all_layer_mla,
    transfer_kv_per_layer,
    transfer_kv_per_layer_mla,
    zero_byte_ranges,
    zero_page_fields,
)
from tokenspeed_kernel.ops.kvcache.triton_cache_placement import (
    _count_slots_by_owner,
    _decode_visible_lengths,
    _local_visible_lengths,
    _split_slots_by_owner,
    _translate_virtual_slots,
    kvp_decode_visible_lengths,
    kvp_local_visible_lengths,
    split_slots_by_owner,
    virtual_pages_to_local_table,
    virtual_slots_to_local,
)
from tokenspeed_kernel.platform import current_platform
from utils import (
    ARENA_DIM,
    ARENA_HKV,
    ARENA_HQ,
    ARENA_LARGE_SLOTS,
    ARENA_SMALL_SLOTS,
    ARENA_TOKENS,
    arena_caches,
    arena_slots,
    assert_no_triton_compile,
    assert_warmup_covers,
    needs_amd_arena_key,
    skip_without_arena_memory,
)


def test_kvp_visible_lengths_reuses_compile_across_table_shapes(device: str) -> None:
    def run(batch, cols, queries, padding):
        owned = torch.arange(cols) % 3 == 0
        prefix = torch.zeros((batch, cols + 1 + padding), dtype=torch.int32)
        prefix[:, 1 : cols + 1] = owned.int().cumsum(0)
        visible = torch.zeros((batch, queries + padding), dtype=torch.int32)
        visible[:, :queries] = torch.linspace(0, cols * 64, queries).int()
        endpoints = visible[:, :queries]
        # Count each owned page's intersection with [0, endpoint).
        expected = (
            ((endpoints[..., None] - torch.arange(cols) * 64).clamp(0, 64) * owned)
            .sum(-1)
            .int()
        )
        prefix = prefix.to(device)[:, : cols + 1]
        visible = visible.to(device)[:, :queries]
        backing = torch.full(
            (batch, queries + padding), -1, dtype=torch.int32, device=device
        )
        out = backing[:, :queries]
        local = torch.empty(batch, dtype=torch.int32, device=device)
        kvp_local_visible_lengths(
            prefix, visible, page_size=64, out=out, local_lengths=local
        )
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(local.cpu(), expected[:, -1], rtol=0, atol=0)
        assert (backing[:, queries:] == -1).all()

    # Queries 3 and 4 share the BLOCK=4 bucket. Exact widths and row strides,
    # including their integer alignment classes, must not select new binaries.
    run(1, 17, 3, 0)
    with assert_no_triton_compile(_local_visible_lengths):
        run(3, 63, 4, 0)
        run(2, 129, 3, 13)
        run(5, 1024, 4, 16)


def test_virtual_pages_to_local_table_matches_the_slot_translation(
    device: str,
) -> None:
    page = 64

    def run(block, degree, dtype, shape, seed, first=0):
        pages_per_block = block // page
        virtual = 1 + degree * 37
        generator = torch.Generator().manual_seed(seed)
        # Negative entries, page 0's block, every owner and pages past capacity.
        table = torch.randint(-3, (virtual + 3) * pages_per_block, shape, generator=generator).to(dtype)  # fmt: skip
        table[0, :4] = torch.tensor([-1, 0, pages_per_block - 1, virtual * pages_per_block])  # fmt: skip
        # A column slice: the translation reads any layout.
        table = table[:, : shape[1] - 3]
        device_table = table.to(device)
        if first:
            # A mixed batch's decode rows: a dense table from an odd row on.
            table = table[first:]
            device_table = device_table.contiguous()[first:]
        for rank in range(degree):
            slots, owned = virtual_slots_to_local(
                table.long() * page,
                rows_per_page=block,
                virtual_block_count=virtual,
                degree=degree,
                rank=rank,
            )
            out = virtual_pages_to_local_table(
                device_table,
                pages_per_block=pages_per_block,
                virtual_block_count=virtual,
                degree=degree,
                rank=rank,
            )
            assert out.dtype == torch.int32 and out.is_contiguous()
            expected = torch.where(owned, slots // page, -1).int()
            torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)

    run(128, 4, torch.int32, (7, 45), 1)
    run(64, 8, torch.int64, (3, 20), 2)
    run(256, 2, torch.int32, (5, 33), 3)
    # The table's shape and alignment are runtime values.
    with assert_no_triton_compile(_translate_virtual_slots):
        run(128, 4, torch.int32, (9, 130), 4)
        run(128, 4, torch.int32, (1, 7), 5)
        run(128, 4, torch.int32, (9, 130), 6, first=3)


@pytest.mark.parametrize(
    "queries,offset,len_dtype", [(1, 0, torch.int32), (4, -3, torch.int64)]
)
def test_kvp_decode_visible_lengths_matches_the_separate_launches(
    device: str, queries: int, offset: int, len_dtype: torch.dtype
) -> None:
    page, groups = 64, 6

    def run(batch, cols, padding, start):
        owned = (torch.arange(cols) % 3 == 1) | (torch.arange(cols) == 0)
        prefix = torch.zeros((start + batch, cols + 1 + padding), dtype=torch.int32)
        prefix[:, 1 : cols + 1] = owned.int().cumsum(0)
        # Endpoints from below zero (clamped) through the table's last token.
        seq_lens = torch.randint(0, cols * page + 1, (start + batch,), dtype=len_dtype)
        seq_lens[start] = 1
        seq_lens[-1] = cols * page
        # Rows after ``start`` others, as a mixed round's decode rows follow its extends.
        prefix = prefix.to(device)[start:, : cols + 1]
        seq_lens = seq_lens.to(device)[start:]
        endpoints = (
            (seq_lens[:, None] + torch.arange(offset, offset + queries, device=device))
            .clamp_min_(0)
            .to(torch.int32)
        )
        local = torch.empty_like(endpoints)
        kvp_local_visible_lengths(prefix, endpoints, page_size=page, out=local)
        local = local.reshape(-1)
        cache = local.clamp_min(1).repeat_interleave(groups)
        got_local = torch.full_like(local, -7)
        got_cache = torch.full_like(cache, -7)
        kvp_decode_visible_lengths(
            prefix,
            seq_lens,
            offset=offset,
            queries=queries,
            groups=groups,
            page_size=page,
            local_lengths=got_local,
            cache_lengths=got_cache,
        )
        torch.testing.assert_close(got_local, local, rtol=0, atol=0)
        torch.testing.assert_close(got_cache, cache, rtol=0, atol=0)

    run(1, 17, 0, 0)
    # Batch, table width, row stride and the rows' start are runtime values.
    with assert_no_triton_compile(_decode_visible_lengths):
        run(16, 63, 0, 0)
        run(5, 129, 13, 3)
        run(64, 1024, 16, 1)


@pytest.mark.parametrize("degree", [1, 3, 4, 16])
def test_split_slots_by_owner_matches_the_per_row_layout(
    device: str, degree: int
) -> None:
    rows_per_block = 128

    def run(rows, rank):
        # Distinct shuffled blocks, every row owned: blocks 1.. of a virtual space.
        blocks = torch.randperm(4 * rows // rows_per_block + 64)[: rows // 7 + 1] + 1
        offsets = torch.randint(0, rows_per_block, (rows,))
        slots = (
            blocks[torch.randint(0, blocks.numel(), (rows,))] * rows_per_block + offsets
        ).to(torch.int32)
        owner = (slots.to(torch.int64) // rows_per_block - 1) % degree
        counts = torch.bincount(owner, minlength=degree)
        send_rows = int(counts.max()) + 5
        # The per-row reference: each owner's rows in order.
        expected_index = torch.empty(rows, dtype=torch.int64)
        for o in range(degree):
            positions = torch.nonzero(owner == o).flatten()
            expected_index[positions] = o * send_rows + torch.arange(positions.numel())
        mine = owner == rank
        previous = slots.to(torch.int64) // rows_per_block - 1
        expected_fetch = (
            (previous // degree + 1) * rows_per_block + slots % rows_per_block
        )[mine]
        gathered = torch.full((rows,), -1, dtype=torch.int32, device=device)
        fetch = torch.full((send_rows,), -7, dtype=torch.int32, device=device)
        split_slots_by_owner(
            slots.to(device),
            block_granularity=rows_per_block,
            degree=degree,
            rank=rank,
            send_rows=send_rows,
            gathered_index=gathered,
            fetch=fetch,
        )
        torch.testing.assert_close(
            gathered.cpu().long(), expected_index, rtol=0, atol=0
        )
        own = int(counts[rank])
        torch.testing.assert_close(
            fetch.cpu()[:own].long(), expected_fetch, rtol=0, atol=0
        )
        assert (fetch.cpu()[own:] == -7).all()

    # Several 1024-row blocks and a partial one carry each owner's count;
    # a history-sized row count spans more than a thousand blocks.
    for rank in {0, degree // 2, degree - 1}:
        run(3000, rank)
    run(1_200_007, degree - 1)
    # A rank is fixed per process; row counts and send widths follow the
    # history, and one binary serves them all.
    with assert_no_triton_compile(_count_slots_by_owner, _split_slots_by_owner):
        for rows in (0, 1, 5, 1023, 1024, 1025, 4099):
            run(rows, degree - 1)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("rank", [0, 1, 2])
def test_split_slots_by_owner_preserves_order_and_padding(
    device: str, dtype: torch.dtype, rank: int
) -> None:
    # Owner 1 has no rows. The other owners are unevenly interleaved across
    # two full tiles and a tail; repeated slots must remain separate rows.
    rows = 2051
    positions = torch.arange(rows)
    owner = torch.where(positions % 5 == 0, 2, 0)
    local = 128 + positions % 128
    # Exercise int64 slot arithmetic above the signed int32 range too.
    local_block = 1 if dtype == torch.int32 else 1 << 25
    local += (local_block - 1) * 128
    slots = ((local_block - 1) * 3 + owner + 1) * 128 + positions % 128
    send_rows = int((owner == 0).sum()) + 5
    gathered = torch.full((rows,), -1, dtype=torch.int32, device=device)
    fetch = torch.full((send_rows,), -7, dtype=dtype, device=device)
    split_slots_by_owner(
        slots.to(device=device, dtype=dtype),
        block_granularity=128,
        degree=3,
        rank=rank,
        send_rows=send_rows,
        gathered_index=gathered,
        fetch=fetch,
    )
    expected = torch.empty(rows, dtype=torch.int32)
    for o in range(3):
        indices = torch.nonzero(owner == o).flatten()
        expected[indices] = (o * send_rows + torch.arange(indices.numel())).int()
    torch.testing.assert_close(gathered.cpu(), expected, rtol=0, atol=0)
    owned = local[owner == rank].to(dtype)
    torch.testing.assert_close(fetch.cpu()[: owned.numel()], owned, rtol=0, atol=0)
    assert (fetch.cpu()[owned.numel() :] == -7).all()


def test_split_slots_by_owner_rejects_gather_index_overflow(device: str) -> None:
    slots = torch.tensor([384], dtype=torch.int64, device=device)
    gathered = torch.empty(1, dtype=torch.int32, device=device)
    fetch = torch.empty_like(slots)
    with pytest.raises(ValueError, match="fit int32 indices"):
        split_slots_by_owner(
            slots,
            block_granularity=128,
            degree=3,
            rank=2,
            send_rows=2**30,
            gathered_index=gathered,
            fetch=fetch,
        )


@pytest.mark.parametrize("extra_ranges", [0, 60])
def test_zero_byte_ranges_strides_and_preserves_neighbors(
    device: str, extra_ranges: int
) -> None:
    # Four ranges use a 256-CTA Y cap; 64 ranges use the 32-CTA cap.
    # The largest payload extends three bytes past three 256-KiB spans,
    # exercising repeated loop iterations and a partial final tile.
    ranges = [(3, 7), (31, 27648), (30003, 73729), (110001, 786435)]
    ranges.extend((900001 + i * 16, 3) for i in range(extra_ranges))
    backing = torch.full((901025,), 173, dtype=torch.uint8, device=device)
    expected = torch.full((901025,), 173, dtype=torch.uint8, device="cpu")
    for offset, size in ranges:
        expected[offset : offset + size] = 0

    zero_byte_ranges(backing, ranges)

    # Compare every byte, including leading/trailing guards and inter-range gaps.
    torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)


def test_zero_page_fields_matches_host_expansion_without_recompiling(
    device: str,
) -> None:
    # Three fields with page-major strides: one short plane, one that spans
    # several 1 KiB tiles, and one wide enough for the tile loop to repeat.
    fields = [(64, 4096, 48), (1_000_000, 8192, 3000), (3_000_000, 70_000, 65_537)]
    field_table = torch.tensor(fields, dtype=torch.int64, device=device)
    backing = torch.full((8_000_000,), 173, dtype=torch.uint8, device=device)

    def run(page_ids: list[int], table: torch.Tensor) -> None:
        expected = backing.cpu()
        rows = table.tolist()
        for page in page_ids:
            for base, stride, size in rows:
                expected[base + page * stride : base + page * stride + size] = 0
        zero_page_fields(
            backing,
            torch.tensor(page_ids, dtype=torch.int32, device=device),
            table,
            max_field_bytes=max(size for _, _, size in rows),
        )
        torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)
        backing.fill_(173)

    run([1], field_table)
    with assert_no_triton_compile(_zero_page_fields_kernel):
        # Page and field counts vary per batch and per group; neither may
        # trigger a compile (num_fields is do_not_specialize, so 1 and 16
        # share the binary too).
        run([3, 0, 3, 7], field_table)
        run(list(range(1, 60)), field_table[:2])
        run([5], field_table[:1])
        run(list(range(60)), field_table.repeat(6, 1)[:16])

    with pytest.raises(ValueError):
        zero_page_fields(
            backing,
            torch.zeros(1, dtype=torch.float32, device=device),
            field_table,
            max_field_bytes=1,
        )
    with pytest.raises(ValueError, match="aligned"):
        zero_page_fields(
            backing,
            torch.zeros(4, dtype=torch.int32, device=device)[1:],
            field_table,
            max_field_bytes=1,
        )


@pytest.mark.parametrize("page_dtype", [torch.int32, torch.int64])
def test_zero_page_fields_small_grid_strides_pages_and_fields(
    device: str, page_dtype: torch.dtype
) -> None:
    fields = [(3, 32, 7), (257, 192, 137), (2049, 64, 33)]
    page_ids = [5, 0, 3, 1]
    expected = torch.full((2600,), 173, dtype=torch.uint8)
    backing = expected.to(device)
    for page in page_ids:
        for base, stride, size in fields:
            expected[base + page * stride : base + page * stride + size] = 0

    # Two programs must cover twelve ranges, crossing both pages and fields.
    # Two byte tiles must also loop for the largest field, including its
    # partial final tile.
    _zero_page_fields_kernel[(2, 2)](
        backing,
        torch.tensor(page_ids, dtype=page_dtype, device=device),
        torch.tensor(fields, dtype=torch.int64, device=device),
        len(fields),
        len(page_ids) * len(fields),
        BLOCK_SIZE=32,
        num_warps=4,
    )

    # Check all bytes, including unselected pages, payload tails and guards.
    torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)


def test_zero_page_fields_large_admission_preserves_unselected_bytes(
    device: str,
) -> None:
    # 1025 pages x 12 fields x 32 tiles exceeded Ascend's 65535 launch limit.
    capacity = 1100
    selected = torch.randperm(capacity, generator=torch.Generator().manual_seed(42))[
        :1025
    ]
    fields = []
    offset = 64
    for size in [65537, *range(17, 28)]:
        stride = ((size + 31) // 32 + 1) * 32
        fields.append((offset, stride, size))
        offset += capacity * stride + 64
    expected = torch.full((offset,), 173, dtype=torch.uint8)
    backing = expected.to(device)
    for base, stride, size in fields:
        view = expected[base : base + capacity * stride].view(capacity, stride)
        view[selected, :size] = 0
    zero_page_fields(
        backing,
        selected.to(device=device, dtype=torch.int32),
        torch.tensor(fields, dtype=torch.int64, device=device),
        max_field_bytes=65537,
    )
    # Includes fields, padding bytes, guard gaps and the 75 untouched pages.
    torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)


def test_zero_page_groups_clears_every_group_in_one_launch_without_recompiling(
    device: str,
) -> None:
    # Mixed page strides and field counts, one field spanning several tiles.
    layouts = [
        [(2500, 42_000, 193), (5000, 42_000, 17_287)],
        [(180_000, 36_000, 49)],
        [(400_000, 9_000, 3_001), (403_500, 9_000, 7), (408_000, 9_000, 1)],
    ]
    tables = [
        torch.tensor(fields, dtype=torch.int64, device=device) for fields in layouts
    ]
    backing = torch.full((500_000,), 19, dtype=torch.uint8, device=device)

    def run(pages_by_group: list[list[int]]) -> None:
        expected = backing.cpu()
        groups = []
        for pages, fields, table in zip(pages_by_group, layouts, tables, strict=True):
            groups.append(
                (np.array(pages, dtype=np.int32), table, max(x[2] for x in fields))
            )
            for page in pages:
                for base, stride, size in fields:
                    expected[base + stride * page : base + stride * page + size] = 0
        zero_page_groups(backing, groups)
        torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)
        backing.fill_(19)

    run([[1, 3], [0, 2], [5]])
    with assert_no_triton_compile(_zero_page_groups_kernel):
        # Group, page and field counts vary per admission.
        run([[0], [1, 2, 3, 4], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
        run([[2], [], [7]])


def test_zero_page_groups_vectorized_aligned_and_unaligned_paths(
    device: str,
) -> None:
    """Verify vectorized 16-byte stores, mixed fallback, and compile reuse."""
    # Group 0 uses 16-byte aligned bases, strides and sizes (sub-tile, exact
    # tile, and multi-tile) to hit the vectorized 32-bit store path; Group 1
    # mixes unaligned offsets and non-16-byte sizes in the same launch.
    layouts = [
        [
            (64, 16_384, 48),
            (256, 16_384, 4096),
            (4608, 16_384, 10_256),
            (16_384 * 6 + 128, 8192, 8192),
        ],
        [
            (16_384 * 12 + 17, 5000, 49),
            (16_384 * 12 + 128, 5000, 4113),
            (16_384 * 12 + 4352, 5000, 68),
        ],
    ]
    tables = [
        torch.tensor(fields, dtype=torch.int64, device=device) for fields in layouts
    ]
    raw = torch.full((400_000,), 173, dtype=torch.uint8, device=device)

    def check(arena: torch.Tensor, pages_by_group: list[list[int]]) -> None:
        arena.fill_(173)
        expected = arena.cpu()
        groups = []
        for pages, fields, table in zip(pages_by_group, layouts, tables, strict=True):
            groups.append(
                (np.array(pages, dtype=np.int32), table, max(x[2] for x in fields))
            )
            for page in pages:
                for base, stride, size in fields:
                    expected[base + stride * page : base + stride * page + size] = 0
        zero_page_groups(arena, groups)
        torch.testing.assert_close(arena.cpu(), expected, rtol=0, atol=0)

    # 16-byte aligned slice (not 64-byte aligned) must share the compiled
    # vectorized binary without recompiling across admission shapes.
    assert_warmup_covers(
        [_zero_page_groups_kernel],
        lambda: check(raw, [[0, 2], [1]]),
        lambda case: check(raw[case[0] :], case[1]),
        [
            (0, [[1, 3, 4], [0, 2, 5]]),
            (16, [[0, 5], [3]]),
            (32, [[2], []]),
        ],
    )
    # Unaligned backing falls back cleanly to byte stores without corrupting
    # leading or neighboring sentinel bytes.
    check(raw[1:], [[0, 3], [1, 4]])
    assert int(raw[0].item()) == 173


def test_zero_page_groups_large_offset(device: str) -> None:
    """Verify 64-bit offsets past 2**31 int32 words (8 GiB) on both paths."""
    if torch.cuda.mem_get_info()[0] < 9 * 1024**3:
        pytest.skip("large-offset test requires 9 GiB free")
    # Exceed 2**31 in int32-word units (> 2**33 bytes) so both the vectorized
    # int32 word offset and the unaligned byte offset require 64-bit math.
    base = 2**33 + 64
    stride = 16_384
    aligned_size = 4608
    unaligned_offset = base + 8192 + 3
    unaligned_size = 4113
    backing = None
    try:
        backing = torch.empty(base + 3 * stride, dtype=torch.uint8, device=device)
        window_start = base - 64
        backing[window_start:].fill_(173)
        expected = backing[window_start:].cpu()
        fields = [
            (base, stride, aligned_size),
            (unaligned_offset, stride, unaligned_size),
        ]
        table = torch.tensor(fields, dtype=torch.int64, device=device)
        pages = [0, 2]
        for page in pages:
            for field_base, field_stride, size in fields:
                rel = field_base + field_stride * page - window_start
                expected[rel : rel + size] = 0
        zero_page_groups(
            backing,
            [(np.array(pages, dtype=np.int32), table, max(x[2] for x in fields))],
        )
        torch.testing.assert_close(
            backing[window_start:].cpu(), expected, rtol=0, atol=0
        )
    finally:
        del backing
        torch.cuda.empty_cache()


def test_copy_page_fields_matches_host_expansion_without_recompiling(
    device: str,
) -> None:
    fields = [(64, 4096, 48), (1_000_000, 8192, 3000), (3_000_000, 70_000, 65_537)]
    field_table = torch.tensor(fields, dtype=torch.int64, device=device)
    generator = torch.Generator(device="cpu").manual_seed(0)
    initial = torch.randint(
        0, 256, (8_000_000,), dtype=torch.uint8, generator=generator
    )
    backing = initial.to(device)

    def run(pairs: list[tuple[int, int]], table: torch.Tensor) -> None:
        expected = initial.clone()
        rows = table.tolist()
        for source, destination in pairs:
            for base, stride, size in rows:
                expected[
                    base + destination * stride : base + destination * stride + size
                ] = initial[base + source * stride : base + source * stride + size]
        copy_page_fields(
            backing,
            torch.tensor(pairs, dtype=torch.int32, device=device),
            table,
            max_field_bytes=max(size for _, _, size in rows),
        )
        torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)
        backing.copy_(initial)

    run([(1, 2)], field_table)
    with assert_no_triton_compile(_copy_page_fields_kernel):
        # Pair and field counts vary per batch and per group; neither may
        # trigger a compile.
        run([(3, 0), (7, 4), (1, 9)], field_table)
        run([(i, i + 30) for i in range(1, 30)], field_table[:2])
        run([(5, 6)], field_table[:1])
        run([(i, i + 30) for i in range(30)], field_table.repeat(6, 1)[:16])

    with pytest.raises(ValueError, match="pairs"):
        copy_page_fields(
            backing,
            torch.zeros(2, dtype=torch.int32, device=device),
            field_table,
            max_field_bytes=1,
        )
    with pytest.raises(ValueError, match="aligned"):
        copy_page_fields(
            backing,
            torch.zeros(6, dtype=torch.int32, device=device)[2:].view(2, 2),
            field_table,
            max_field_bytes=1,
        )


@pytest.mark.parametrize("shape", [(4, 8, 16), (3, 7, 9)])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_store_state_rows_skips_negative_blocks_without_recompiling(
    device: str, shape: tuple[int, int, int], transposed: bool, dtype: torch.dtype
) -> None:
    heads, key, value = shape
    slab = torch.full((12, heads, key, value), -7, dtype=dtype, device=device)
    # Page-interleaved slab view, as the arena hands out.
    strided = slab.as_strided(
        (6, heads, key, value), (2 * heads * key * value, key * value, value, 1)
    )

    def run(blocks: list[int]) -> None:
        strided.zero_()
        if transposed:
            states = torch.randn(
                (len(blocks), heads, value, key), dtype=torch.float32, device=device
            ).transpose(-1, -2)
        else:
            states = torch.randn(
                (len(blocks), heads, key, value), dtype=torch.float32, device=device
            )
        expected = slab.clone()
        for row, block in enumerate(blocks):
            # Block 0 is the null block; it and padding stay untouched.
            if block > 0:
                expected[2 * block] = states[row].to(dtype)
        store_state_rows(
            states, strided, torch.tensor(blocks, dtype=torch.int32, device=device)
        )
        torch.testing.assert_close(slab, expected, rtol=0, atol=0)

    run([1, -1, 3])
    with assert_no_triton_compile(_store_state_rows_kernel):
        run([5])
        run([2, 4, -1, -1, 1, 0])
        run([-1, -1])
        run(list(range(6)) + [-1] * 10)

    with pytest.raises(ValueError, match="one destination"):
        store_state_rows(
            torch.zeros((2, heads, key, value), device=device),
            strided,
            torch.zeros(3, dtype=torch.int32, device=device),
        )


def _assert_bitwise(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Compare raw bytes so NaN payloads and signed zeros must match too."""
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


@pytest.mark.parametrize("store_device", ["cpu", "cuda"])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("transposed", [False, True])
def test_store_state_rows_skips_destinations_outside_the_slab(
    store_device: str, index_dtype: torch.dtype, transposed: bool
) -> None:
    torch.manual_seed(0)
    num_blocks, heads, key, value = 6, 2, 7, 9
    # The slab is viewed from the middle of a larger backing: the page before
    # block 0 and the page after the last block are real memory an
    # out-of-range id would reach. The null block 0 holds a NaN sentinel.
    backing = torch.randn(
        num_blocks + 2, heads, key, value, dtype=torch.bfloat16, device=store_device
    )
    backing[1].fill_(float("nan"))
    slab = backing[1:-1]
    blocks = [3, -1, 0, 1, num_blocks, -7, num_blocks - 1, num_blocks + 5, 0]
    if transposed:
        states = torch.randn(
            len(blocks), heads, value, key, dtype=torch.float32, device=store_device
        ).transpose(-1, -2)
    else:
        states = torch.randn(
            len(blocks), heads, key, value, dtype=torch.float32, device=store_device
        )

    # Expected bytes written out per row, independent of the implementation.
    expected = backing.clone()
    for row, block in enumerate(blocks):
        if 0 < block < num_blocks:
            expected[1 + block] = states[row].to(torch.bfloat16)
    store_state_rows(
        states, slab, torch.tensor(blocks, dtype=index_dtype, device=store_device)
    )
    # Covers both guard pages, the NaN null block, and the valid rows.
    _assert_bitwise(backing, expected)
    assert backing[1].isnan().all()


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_store_state_rows_cpu_accepts_slabs_past_int32_block_count(
    index_dtype: torch.dtype,
) -> None:
    num_blocks = 2**31
    # Untouched CPU pages stay unmapped, so this costs a few pages, not 2 GiB.
    slab = torch.empty(num_blocks, dtype=torch.uint8).view(num_blocks, 1, 1, 1)
    probes = [0, 1, 2, num_blocks - 1]
    for block in probes:
        slab[block].fill_(7)
    blocks = [1, 0, -1, num_blocks - 1]
    if index_dtype == torch.int64:
        blocks.append(num_blocks)
    states = torch.arange(10, 10 + len(blocks), dtype=torch.float32).view(-1, 1, 1, 1)
    store_state_rows(states, slab, torch.tensor(blocks, dtype=index_dtype))
    assert [int(slab[block].item()) for block in probes] == [7, 10, 7, 13]


def test_store_state_rows_no_recompile_across_slab_sizes_and_index_offsets(
    device: str,
) -> None:
    heads, key, value = 2, 7, 9

    def launch(num_blocks: int, offset: int, index_dtype: torch.dtype) -> None:
        slab = torch.randn(
            num_blocks, heads, key, value, dtype=torch.bfloat16, device=device
        )
        slab[0].fill_(float("nan"))
        states = torch.randn(4, heads, key, value, dtype=torch.float32, device=device)
        # Offset slices of a larger index buffer, as the runtime hands them over.
        blocks = torch.zeros(8, dtype=index_dtype, device=device)[offset : offset + 4]
        blocks.copy_(torch.tensor([num_blocks - 1, 0, -1, num_blocks]))
        expected = slab.clone()
        expected[num_blocks - 1] = states[0].to(torch.bfloat16)
        store_state_rows(states, slab, blocks)
        _assert_bitwise(slab, expected)

    index_dtypes = (torch.int32, torch.int64)

    def warm() -> None:
        for index_dtype in index_dtypes:
            launch(8, 0, index_dtype)
        torch.cuda.synchronize()

    assert_warmup_covers(
        [_store_state_rows_kernel],
        warm,
        lambda case: launch(*case),
        [
            (num_blocks, offset, index_dtype)
            for num_blocks in (16, 17, 32, 65)
            for offset in (1, 2, 3)
            for index_dtype in index_dtypes
        ],
    )


def test_store_state_rows_large_offsets(device: str) -> None:
    if torch.cuda.mem_get_info()[0] < 9 * 1024**3:
        pytest.skip("large-offset test requires 9 GiB free")
    shape = (2, 7, 9)
    width = 2 * 7 * 9
    row_stride = 2**31 + 128
    backing = torch.empty(row_stride + 2 * width, dtype=torch.float32, device=device)
    states = backing.as_strided((2, *shape), (row_stride, 63, 9, 1))
    slab = backing[width:].as_strided((2, *shape), (row_stride, 63, 9, 1))
    states[1].copy_(torch.arange(width, device=device).reshape(shape))
    slab.fill_(-7)
    store_state_rows(
        states, slab, torch.tensor([-1, 1], dtype=torch.int32, device=device)
    )
    torch.testing.assert_close(slab[1], states[1], rtol=0, atol=0)
    torch.testing.assert_close(slab[0], torch.full_like(slab[0], -7), rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [1, 4, 32])
def test_fused_fp8_set_kv_buffer_matches_qsa_store(device: str, tokens: int) -> None:
    torch.manual_seed(tokens)
    page_size, num_slots = 16, 64
    # Match Qwen4-Exp TP4: Q/Gate precede one 256-wide K and V in the GEMM
    # output, so both inputs are strided views rather than contiguous tensors.
    qkv = torch.randn((tokens, 3584), device=device, dtype=torch.bfloat16)
    k = qkv[:, 3072:3328].view(tokens, 1, 256)
    v = qkv[:, 3328:3584].view(tokens, 1, 256)
    assert k.stride(-1) == v.stride(-1) == 1
    if tokens > 1:
        assert k.stride(0) == qkv.stride(0) == v.stride(0)
    cache_locs = torch.randperm(num_slots, device=device)[:tokens].to(torch.int32)
    k_cache = torch.zeros((num_slots, 1, 256), device=device, dtype=torch.float8_e4m3fn)
    v_cache = torch.zeros_like(k_cache)
    expected_k = torch.zeros_like(k_cache)
    expected_v = torch.zeros_like(v_cache)
    expected_k[cache_locs.to(torch.long)] = k.to(torch.float8_e4m3fn)
    expected_v[cache_locs.to(torch.long)] = v.to(torch.float8_e4m3fn)

    fused_fp8_set_kv_buffer(
        k,
        v,
        k_cache,
        v_cache,
        cache_locs,
        page_size=page_size,
    )
    torch.cuda.synchronize()

    assert torch.equal(k_cache.view(torch.uint8), expected_k.view(torch.uint8))
    assert torch.equal(v_cache.view(torch.uint8), expected_v.view(torch.uint8))


@pytest.mark.parametrize(
    "src_row_dtype,dst_row_dtype",
    [
        (torch.int32, torch.int32),
        (torch.int32, torch.int64),
        (torch.int64, torch.int32),
        (torch.int64, torch.int64),
    ],
)
def test_copy_state_rows_accepts_32_and_64_bit_row_ids(
    device: str, src_row_dtype: torch.dtype, dst_row_dtype: torch.dtype
) -> None:
    num_layers = 2
    row_i32 = 5
    row_stride_i32 = 8
    rows_per_layer = 3
    src_slabs = [
        torch.arange(
            layer * 1_000,
            layer * 1_000 + 5 * row_stride_i32,
            device=device,
            dtype=torch.int32,
        ).reshape(5, row_stride_i32)
        for layer in range(num_layers)
    ]
    dst_slabs = [
        torch.full(
            (6, row_stride_i32),
            -1,
            device=device,
            dtype=torch.int32,
        )
        for _ in range(num_layers)
    ]
    src_rows = torch.tensor([4, -1, 1, 0, 3, 2], device=device, dtype=src_row_dtype)
    # Rows 1 and 4 carry a negative destination: the kernel must skip those
    # stores entirely, leaving dst rows 2 and 3 at their sentinel.
    dst_rows = torch.tensor([0, -1, 4, 1, -1, 5], device=device, dtype=dst_row_dtype)
    src_addresses = torch.tensor(
        [slab.data_ptr() for slab in src_slabs], device=device, dtype=torch.uint64
    )
    dst_addresses = torch.tensor(
        [slab.data_ptr() for slab in dst_slabs], device=device, dtype=torch.uint64
    )
    row_strides = torch.full(
        (num_layers,), row_stride_i32, device=device, dtype=torch.int64
    )

    copy_state_rows(
        src_addresses,
        dst_addresses,
        src_rows,
        dst_rows,
        row_bytes=row_i32 * 4,
        src_row_strides=row_strides,
        dst_row_strides=row_strides,
    )
    torch.cuda.synchronize()

    expected = [torch.full_like(slab, -1) for slab in dst_slabs]
    for layer in range(num_layers):
        for row in range(rows_per_layer):
            work_index = layer * rows_per_layer + row
            dst_row = int(dst_rows[work_index])
            src_row = int(src_rows[work_index])
            if dst_row < 0:
                continue
            if src_row < 0:
                expected[layer][dst_row, :row_i32] = 0
            else:
                expected[layer][dst_row, :row_i32] = src_slabs[layer][src_row, :row_i32]

    for actual, reference in zip(dst_slabs, expected, strict=True):
        assert torch.equal(actual, reference)


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_copy_state_rows_masks_null_destination_pages(
    device: str, enable_pdl: bool, monkeypatch
) -> None:
    """A layer whose destination rows are all null must be left untouched.

    This is the contract PLE's batched post-verify commit depends on: cache
    page id 0 is the null page, the caller maps it to row -1, and the whole
    layer's slab must survive bit-identically while its peers in the same
    launch still commit.
    """

    if enable_pdl and not current_platform().is_hopper_plus:
        pytest.skip("PDL requires NVIDIA SM90+")
    monkeypatch.setattr(
        "tokenspeed_kernel.ops.kvcache.triton.pdl_enabled", lambda: enable_pdl
    )

    num_layers = 3
    rows_per_layer = 4
    row_i32 = 6
    row_stride_i32 = 9
    null_layer = 1
    src_slabs = [
        torch.arange(
            layer * 100,
            layer * 100 + rows_per_layer * row_stride_i32,
            device=device,
            dtype=torch.int32,
        ).reshape(rows_per_layer, row_stride_i32)
        for layer in range(num_layers)
    ]
    dst_slabs = [
        torch.full(
            (rows_per_layer, row_stride_i32), -7, device=device, dtype=torch.int32
        )
        for _ in range(num_layers)
    ]
    before = [slab.clone() for slab in dst_slabs]
    # Every request of the null layer resolves page 0, i.e. destination -1.
    dst_rows = torch.tensor(
        [
            -1 if layer == null_layer else (row + 1) % rows_per_layer
            for layer in range(num_layers)
            for row in range(rows_per_layer)
        ],
        device=device,
        dtype=torch.int64,
    )
    src_rows = torch.arange(
        num_layers * rows_per_layer, device=device, dtype=torch.int64
    )
    src_rows = src_rows % rows_per_layer
    row_strides = torch.full(
        (num_layers,), row_stride_i32, device=device, dtype=torch.int64
    )

    copy_state_rows(
        torch.tensor(
            [slab.data_ptr() for slab in src_slabs], device=device, dtype=torch.uint64
        ),
        torch.tensor(
            [slab.data_ptr() for slab in dst_slabs], device=device, dtype=torch.uint64
        ),
        src_rows,
        dst_rows,
        row_bytes=row_i32 * 4,
        src_row_strides=row_strides,
        dst_row_strides=row_strides,
    )
    torch.cuda.synchronize()

    assert torch.equal(dst_slabs[null_layer], before[null_layer])
    for layer in range(num_layers):
        if layer == null_layer:
            continue
        expected = before[layer].clone()
        for row in range(rows_per_layer):
            expected[(row + 1) % rows_per_layer, :row_i32] = src_slabs[layer][
                row, :row_i32
            ]
        assert torch.equal(dst_slabs[layer], expected)


def test_copy_state_rows_commits_verified_state(device: str) -> None:
    batch_size, draft_tokens, num_layers = 4, 3, 3
    page_size, num_pages = 4, 48
    conv_words, ssm_words = 7, 1100
    scratch_rows = batch_size * (draft_tokens + 1)

    conv_scratch = [
        (
            torch.arange(
                scratch_rows * conv_words, device=device, dtype=torch.int32
            ).view(scratch_rows, conv_words)
            + layer * 100_000
        )
        for layer in range(num_layers)
    ]
    ssm_scratch = [
        (
            torch.arange(
                scratch_rows * ssm_words, device=device, dtype=torch.int32
            ).view(scratch_rows, ssm_words)
            + layer * 1_000_000
        )
        for layer in range(num_layers)
    ]
    conv_committed = [
        torch.full((num_pages, conv_words), -1, device=device, dtype=torch.int32)
        for _ in range(num_layers)
    ]
    ssm_committed = [
        torch.full((num_pages, ssm_words), -1, device=device, dtype=torch.int32)
        for _ in range(num_layers)
    ]

    def pointer_table(tensors: list[torch.Tensor]) -> torch.Tensor:
        return torch.tensor(
            [tensor.data_ptr() for tensor in tensors],
            device=device,
            dtype=torch.uint64,
        )

    def stride_table(tensors: list[torch.Tensor]) -> torch.Tensor:
        return torch.tensor(
            [tensor.stride(0) for tensor in tensors],
            device=device,
            dtype=torch.int64,
        )

    tables = (
        torch.tensor(
            [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]],
            device=device,
            dtype=torch.int32,
        ),
        torch.tensor(
            [
                [21, 22, 23, 24],
                [25, 26, 27, 28],
                [29, 30, 31, 32],
                [33, 34, 35, 36],
            ],
            device=device,
            dtype=torch.int32,
        ),
    )
    group_sel = torch.tensor([0, 1, 0], device=device, dtype=torch.int64)
    committed = torch.tensor([3, 4, 7, 8], device=device, dtype=torch.int64)
    accepted = torch.tensor([1, 2, 3, 9], device=device, dtype=torch.int32)

    expected_conv = [tensor.clone() for tensor in conv_committed]
    expected_ssm = [tensor.clone() for tensor in ssm_committed]
    accepted_ref = accepted.to(torch.int64).clamp(1, draft_tokens)
    for layer in range(num_layers):
        table = tables[int(group_sel[layer])]
        for request in range(batch_size):
            src_row = request * (draft_tokens + 1) + int(accepted_ref[request])
            slot = (
                int(committed[request]) + int(accepted_ref[request]) - 1
            ) // page_size
            slot = min(max(slot, 0), table.shape[1] - 1)
            dst_row = max(int(table[request, slot]), 0)
            expected_conv[layer][dst_row] = conv_scratch[layer][src_row]
            expected_ssm[layer][dst_row] = ssm_scratch[layer][src_row]

    accepted_rows = accepted.clamp(1, draft_tokens)
    src_rows = (
        torch.arange(batch_size, device=device, dtype=torch.int32) * (draft_tokens + 1)
        + accepted_rows
    ).repeat(num_layers)
    slots = torch.div(
        committed + accepted_rows.to(torch.int64) - 1,
        page_size,
        rounding_mode="floor",
    ).clamp(0, tables[0].shape[1] - 1)
    destination_by_group = torch.stack(
        [table.gather(1, slots[:, None]).squeeze(1) for table in tables]
    )
    dst_rows = destination_by_group.index_select(0, group_sel).reshape(-1)

    copy_state_rows(
        pointer_table(conv_scratch),
        pointer_table(conv_committed),
        src_rows,
        dst_rows,
        row_bytes=conv_words * 4,
        src_row_strides=stride_table(conv_scratch),
        dst_row_strides=stride_table(conv_committed),
    )
    copy_state_rows(
        pointer_table(ssm_scratch),
        pointer_table(ssm_committed),
        src_rows,
        dst_rows,
        row_bytes=ssm_words * 4,
        src_row_strides=stride_table(ssm_scratch),
        dst_row_strides=stride_table(ssm_committed),
    )
    torch.cuda.synchronize()

    for actual, expected in zip(conv_committed, expected_conv):
        assert torch.equal(actual, expected)
    for actual, expected in zip(ssm_committed, expected_ssm):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("row_dtype", [torch.int32, torch.int64])
def test_state_verify_commit_rows_matches_torch(
    device: str, row_dtype: torch.dtype
) -> None:
    num_layers, batch_size, verify_width = 3, 4, 3
    # 9 exceeds verify_width and must clamp down; 0 must clamp up to 1.
    accepted = torch.tensor([1, 0, 3, 9], device=device, dtype=torch.int32)
    # Page 0 is the null page; -1 stands in for a pad slot a caller did not
    # clamp, and must map to -1 exactly like the null page does.
    pages = torch.tensor([5, 0, 7, -1], device=device, dtype=torch.int64)
    src_rows = torch.empty(num_layers * batch_size, device=device, dtype=row_dtype)
    dst_rows = torch.empty(num_layers * batch_size, device=device, dtype=row_dtype)

    state_verify_commit_rows(
        accepted,
        pages,
        src_rows,
        dst_rows,
        verify_width=verify_width,
        num_layers=num_layers,
        group_indices=None,
    )
    torch.cuda.synchronize()

    clamped = accepted.to(torch.int64).clamp(1, verify_width)
    expected_src = (
        torch.arange(batch_size, device=device, dtype=torch.int64) * (verify_width + 1)
        + clamped
    ).repeat(num_layers)
    expected_dst = torch.where(
        pages > 0, pages.to(torch.int64), torch.full_like(pages, -1)
    ).repeat(num_layers)
    assert torch.equal(src_rows.to(torch.int64), expected_src)
    assert torch.equal(dst_rows.to(torch.int64), expected_dst)


def test_verify_commit_rows_compile_once_across_batch_sizes(device: str) -> None:
    """Batch and row counts follow the batch every round; neither keys a binary."""
    num_layers, verify_width, words = 2, 3, 40

    def table(tensors: list[torch.Tensor], value) -> torch.Tensor:
        dtype = torch.uint64 if value == "address" else torch.int64
        return torch.tensor(
            [t.data_ptr() if value == "address" else t.stride(0) for t in tensors],
            device=device,
            dtype=dtype,
        )

    def run(batch_size: int) -> None:
        accepted = torch.randint(
            0, verify_width + 2, (batch_size,), device=device, dtype=torch.int32
        )
        pages = torch.arange(1, batch_size + 1, device=device, dtype=torch.int64)
        src_rows = torch.empty(
            num_layers * batch_size, device=device, dtype=torch.int64
        )
        dst_rows = torch.empty_like(src_rows)
        state_verify_commit_rows(
            accepted,
            pages,
            src_rows,
            dst_rows,
            verify_width=verify_width,
            num_layers=num_layers,
            group_indices=None,
        )
        scratch = [
            torch.randint(
                0, 1000, (batch_size * (verify_width + 1), words), device=device
            ).int()
            for _ in range(num_layers)
        ]
        committed = [
            torch.full((batch_size + 1, words), -1, device=device, dtype=torch.int32)
            for _ in range(num_layers)
        ]
        copy_state_rows(
            table(scratch, "address"),
            table(committed, "address"),
            src_rows,
            dst_rows,
            row_bytes=words * 4,
            src_row_strides=table(scratch, "stride"),
            dst_row_strides=table(committed, "stride"),
        )
        rows = torch.arange(batch_size, device=device) * (
            verify_width + 1
        ) + accepted.long().clamp(1, verify_width)
        for layer in range(num_layers):
            assert torch.equal(committed[layer][1:], scratch[layer][rows])

    run(4)
    with assert_no_triton_compile(
        _state_verify_commit_rows_kernel, _copy_state_rows_kernel
    ):
        for batch_size in (1, 16, 17, 33, 64):
            run(batch_size)


def test_verify_commit_rows_do_not_specialize_on_row_pointer_alignment(
    device: str,
) -> None:
    """The commit packs its source and destination rows into one ``[2, layers *
    batch]`` allocation, so the destination row pointer moves ``layers * batch``
    int32 with the batch: every alignment class of it must share one binary."""
    num_layers, verify_width, words = 2, 3, 24

    def run(batch_size: int) -> None:
        accepted = torch.randint(
            0, verify_width + 2, (batch_size,), device=device, dtype=torch.int32
        )
        # Slices of a wider buffer, as the per-batch tables are.
        pool = torch.arange(1, 2 * batch_size + 9, device=device, dtype=torch.int32)
        pages = pool[batch_size % 3 + 1 :][:batch_size]
        src_rows, dst_rows = torch.empty(
            (2, num_layers * batch_size), device=device, dtype=torch.int32
        ).unbind(0)
        state_verify_commit_rows(
            accepted,
            pages,
            src_rows,
            dst_rows,
            verify_width=verify_width,
            num_layers=num_layers,
            group_indices=None,
        )
        scratch = [
            torch.randint(
                0, 1000, (batch_size * (verify_width + 1), words), device=device
            ).int()
            for _ in range(num_layers)
        ]
        committed = [
            torch.full(
                (2 * batch_size + 12, words), -1, device=device, dtype=torch.int32
            )
            for _ in range(num_layers)
        ]

        def table(tensors: list[torch.Tensor], address: bool) -> torch.Tensor:
            return torch.tensor(
                [t.data_ptr() if address else t.stride(0) for t in tensors],
                device=device,
                dtype=torch.uint64 if address else torch.int64,
            )

        copy_state_rows(
            table(scratch, True),
            table(committed, True),
            src_rows,
            dst_rows,
            row_bytes=words * 4,
            src_row_strides=table(scratch, False),
            dst_row_strides=table(committed, False),
        )
        rows = torch.arange(batch_size, device=device) * (
            verify_width + 1
        ) + accepted.long().clamp(1, verify_width)
        for layer in range(num_layers):
            torch.testing.assert_close(
                committed[layer][pages.long()], scratch[layer][rows], rtol=0, atol=0
            )

    run(4)
    with assert_no_triton_compile(
        _state_verify_commit_rows_kernel, _copy_state_rows_kernel
    ):
        for batch_size in (1, 2, 3, 5, 6, 7, 9, 11, 17, 33):
            run(batch_size)


def test_state_verify_commit_rows_single_layer_matches_tiled_prefix(
    device: str,
) -> None:
    """The shared-field launch passes num_layers=1 and slices the first block.

    A single-layer result must equal the first ``batch_size`` entries of the
    tiled one, otherwise the caller's ``rows[:bs]`` view addresses a different
    layer's tile.
    """

    num_layers, batch_size, verify_width = 4, 3, 2
    accepted = torch.tensor([1, 2, 5], device=device, dtype=torch.int32)
    pages = torch.tensor([2, 0, 9], device=device, dtype=torch.int64)
    tiled_src = torch.empty(num_layers * batch_size, device=device, dtype=torch.int64)
    tiled_dst = torch.empty(num_layers * batch_size, device=device, dtype=torch.int64)
    single_src = torch.empty(batch_size, device=device, dtype=torch.int64)
    single_dst = torch.empty(batch_size, device=device, dtype=torch.int64)

    state_verify_commit_rows(
        accepted,
        pages,
        tiled_src,
        tiled_dst,
        verify_width=verify_width,
        num_layers=num_layers,
        group_indices=None,
    )
    state_verify_commit_rows(
        accepted,
        pages,
        single_src,
        single_dst,
        verify_width=verify_width,
        num_layers=1,
        group_indices=None,
    )
    torch.cuda.synchronize()

    assert torch.equal(single_src, tiled_src[:batch_size])
    assert torch.equal(single_dst, tiled_dst[:batch_size])
    for layer in range(num_layers):
        tile = slice(layer * batch_size, (layer + 1) * batch_size)
        assert torch.equal(tiled_src[tile], single_src)
        assert torch.equal(tiled_dst[tile], single_dst)


def test_state_verify_commit_rows_rejects_bad_args(device: str) -> None:
    accepted = torch.tensor([1, 2], device=device, dtype=torch.int32)
    pages = torch.tensor([3, 4], device=device, dtype=torch.int64)
    src = torch.empty(2, device=device, dtype=torch.int64)
    dst = torch.empty(2, device=device, dtype=torch.int64)
    kwargs = {"verify_width": 2, "num_layers": 1, "group_indices": None}

    with pytest.raises(ValueError, match="one page id per request"):
        state_verify_commit_rows(accepted, pages[:1], src, dst, **kwargs)
    with pytest.raises(ValueError, match="num_layers \\* batch_size"):
        state_verify_commit_rows(accepted, pages, src[:1], dst, **kwargs)
    with pytest.raises(ValueError, match="num_layers \\* batch_size"):
        state_verify_commit_rows(accepted, pages, src, dst[:1], **kwargs)
    with pytest.raises(ValueError, match="verify_width"):
        state_verify_commit_rows(
            accepted, pages, src, dst, verify_width=0, num_layers=1, group_indices=None
        )
    with pytest.raises(ValueError, match="num_layers"):
        state_verify_commit_rows(
            accepted, pages, src, dst, verify_width=2, num_layers=0, group_indices=None
        )
    with pytest.raises(ValueError, match="torch.int32 or torch.int64"):
        state_verify_commit_rows(
            accepted,
            pages,
            torch.empty(2, device=device, dtype=torch.float32),
            dst,
            **kwargs,
        )
    for lengths, destinations in (
        (accepted.repeat_interleave(2)[::2], pages),
        (accepted, pages.repeat_interleave(2)[::2]),
    ):
        with pytest.raises(ValueError, match="contiguous"):
            state_verify_commit_rows(lengths, destinations, src, dst, **kwargs)


def test_state_verify_commit_rows_empty_batch_is_noop(device: str) -> None:
    accepted = torch.empty(0, device=device, dtype=torch.int32)
    pages = torch.empty(0, device=device, dtype=torch.int64)
    src = torch.empty(0, device=device, dtype=torch.int64)
    dst = torch.empty(0, device=device, dtype=torch.int64)

    state_verify_commit_rows(
        accepted, pages, src, dst, verify_width=2, num_layers=3, group_indices=None
    )
    torch.cuda.synchronize()
    assert src.numel() == 0 and dst.numel() == 0


@pytest.mark.parametrize("batch_size", [1, 257])
@pytest.mark.parametrize("row_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("cuda_graph", [False, True])
def test_state_verify_commit_rows_grouped_replay(
    device: str, batch_size: int, row_dtype: torch.dtype, cuda_graph: bool
) -> None:
    """Layer order and repeated groups survive live graph updates."""
    num_layers, verify_width = 4, 3
    accepted = torch.arange(batch_size, dtype=row_dtype, device=device)
    accepted.remainder_(6).sub_(1)
    pages = torch.arange(3 * batch_size, dtype=row_dtype, device=device).view(
        3, batch_size
    )
    pages.sub_(3)
    groups = torch.tensor([2, 0, 2, 1], dtype=row_dtype, device=device)
    total = num_layers * batch_size
    src_guard = torch.full((total + 4,), -99, dtype=row_dtype, device=device)
    dst_guard = torch.full_like(src_guard, -99)
    src, dst = src_guard[2:-2], dst_guard[2:-2]

    def launch() -> None:
        state_verify_commit_rows(
            accepted,
            pages,
            src,
            dst,
            verify_width=verify_width,
            num_layers=num_layers,
            group_indices=groups,
        )

    launch()
    graph = None
    if cuda_graph:
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
    for _ in range(2):
        accepted.add_(1)
        pages[:, 0].zero_()
        pages[:, 1:].add_(1)
        if graph is None:
            launch()
        else:
            graph.replay()
        expected_src = (
            torch.arange(batch_size, dtype=row_dtype, device=device)
            * (verify_width + 1)
            + accepted.clamp(1, verify_width)
        ).repeat(num_layers)
        selected = pages.index_select(0, groups.to(torch.int64)).reshape(-1)
        expected_dst = torch.where(selected > 0, selected, -1)
        torch.testing.assert_close(src, expected_src, rtol=0, atol=0)
        torch.testing.assert_close(dst, expected_dst, rtol=0, atol=0)
        assert torch.all(src_guard[:2] == -99) and torch.all(src_guard[-2:] == -99)
        assert torch.all(dst_guard[:2] == -99) and torch.all(dst_guard[-2:] == -99)


def test_state_verify_commit_rows_rejects_invalid_group_layout(device: str) -> None:
    accepted = torch.ones(2, dtype=torch.int32, device=device)
    pages = torch.ones((2, 2), dtype=torch.int32, device=device)
    src = torch.empty(6, dtype=torch.int32, device=device)
    dst = torch.empty_like(src)
    groups = torch.tensor([1, 0, 1], dtype=torch.int64, device=device)
    for invalid in (
        groups[:2],
        groups.float(),
        groups.view(1, 3),
        groups.repeat_interleave(2)[::2],
    ):
        with pytest.raises(ValueError, match="group_indices"):
            state_verify_commit_rows(
                accepted,
                pages,
                src,
                dst,
                verify_width=3,
                num_layers=3,
                group_indices=invalid,
            )
    for invalid in (pages[0], pages[:, :1], pages[:0], pages.T):
        with pytest.raises(ValueError, match="destination_pages"):
            state_verify_commit_rows(
                accepted,
                invalid,
                src,
                dst,
                verify_width=3,
                num_layers=3,
                group_indices=groups,
            )


def test_transfer_kv_per_layer(device: str) -> None:
    num_slots = 6
    num_heads = 8
    head_dim = 128
    element_dim = num_heads * head_dim

    k_cache_dst = torch.zeros(
        num_slots, num_heads, head_dim, device=device, dtype=torch.float16
    )
    v_cache_dst = torch.zeros_like(k_cache_dst)

    k_cache_src = torch.arange(
        num_slots * num_heads * head_dim,
        device=device,
        dtype=torch.float16,
    ).reshape(num_slots, num_heads, head_dim)
    v_cache_src = torch.arange(
        10_000,
        10_000 + num_slots * num_heads * head_dim,
        device=device,
        dtype=torch.float16,
    ).reshape(num_slots, num_heads, head_dim)

    indices_dst = torch.tensor([1, 4], device=device, dtype=torch.int32)
    indices_src = torch.tensor([0, 5], device=device, dtype=torch.int32)

    expected_k = k_cache_dst.clone()
    expected_v = v_cache_dst.clone()
    expected_k[indices_dst.to(torch.int64)] = k_cache_src[indices_src.to(torch.int64)]
    expected_v[indices_dst.to(torch.int64)] = v_cache_src[indices_src.to(torch.int64)]

    transfer_kv_per_layer(
        src_k=k_cache_src,
        dst_k=k_cache_dst,
        src_v=v_cache_src,
        dst_v=v_cache_dst,
        src_indices=indices_src,
        dst_indices=indices_dst,
        item_size=element_dim * k_cache_src.element_size(),
    )

    torch.cuda.synchronize()

    assert torch.equal(k_cache_dst, expected_k)
    assert torch.equal(v_cache_dst, expected_v)


def test_transfer_kv_all_layer(device: str) -> None:
    num_layers = 3
    num_slots = 6
    num_heads = 8
    head_dim = 128

    k_layers_dst = [
        torch.zeros(num_slots, num_heads, head_dim, device=device, dtype=torch.float16)
        for _ in range(num_layers)
    ]
    v_layers_dst = [torch.zeros_like(k_layers_dst[0]) for _ in range(num_layers)]
    k_layers_src = [
        torch.arange(
            layer_idx * num_slots * num_heads * head_dim,
            (layer_idx + 1) * num_slots * num_heads * head_dim,
            device=device,
            dtype=torch.float16,
        ).reshape(num_slots, num_heads, head_dim)
        for layer_idx in range(num_layers)
    ]
    v_layers_src = [
        torch.arange(
            20_000 + layer_idx * num_slots * num_heads * head_dim,
            20_000 + (layer_idx + 1) * num_slots * num_heads * head_dim,
            device=device,
            dtype=torch.float16,
        ).reshape(num_slots, num_heads, head_dim)
        for layer_idx in range(num_layers)
    ]

    k_ptr_dst = torch.tensor(
        [layer.data_ptr() for layer in k_layers_dst], device=device, dtype=torch.uint64
    )
    v_ptr_dst = torch.tensor(
        [layer.data_ptr() for layer in v_layers_dst], device=device, dtype=torch.uint64
    )
    k_ptr_src = torch.tensor(
        [layer.data_ptr() for layer in k_layers_src], device=device, dtype=torch.uint64
    )
    v_ptr_src = torch.tensor(
        [layer.data_ptr() for layer in v_layers_src], device=device, dtype=torch.uint64
    )
    indices_dst = torch.tensor([1, 4], device=device, dtype=torch.int32)
    indices_src = torch.tensor([0, 5], device=device, dtype=torch.int32)
    slot_stride_bytes = k_layers_dst[0].stride(0) * k_layers_dst[0].element_size()

    expected_k = [layer.clone() for layer in k_layers_dst]
    expected_v = [layer.clone() for layer in v_layers_dst]
    for layer_idx in range(num_layers):
        expected_k[layer_idx][indices_dst.to(torch.int64)] = k_layers_src[layer_idx][
            indices_src.to(torch.int64)
        ]
        expected_v[layer_idx][indices_dst.to(torch.int64)] = v_layers_src[layer_idx][
            indices_src.to(torch.int64)
        ]

    transfer_kv_all_layer(
        src_k_layers=k_ptr_src,
        dst_k_layers=k_ptr_dst,
        src_v_layers=v_ptr_src,
        dst_v_layers=v_ptr_dst,
        src_indices=indices_src,
        dst_indices=indices_dst,
        item_size=slot_stride_bytes,
        num_layers=num_layers,
    )

    torch.cuda.synchronize()

    for layer_idx in range(num_layers):
        assert torch.equal(k_layers_dst[layer_idx], expected_k[layer_idx])
        assert torch.equal(v_layers_dst[layer_idx], expected_v[layer_idx])


def test_transfer_kv_per_layer_mla(device: str) -> None:
    num_slots = 6
    kv_cache_dim = 576

    cache_dst = torch.zeros(
        num_slots, 1, kv_cache_dim, device=device, dtype=torch.float16
    )
    cache_src = torch.arange(
        num_slots * kv_cache_dim,
        device=device,
        dtype=torch.float16,
    ).reshape(num_slots, 1, kv_cache_dim)
    indices_dst = torch.tensor([1, 4], device=device, dtype=torch.int32)
    indices_src = torch.tensor([0, 5], device=device, dtype=torch.int32)

    expected = cache_dst.clone()
    expected[indices_dst.to(torch.int64)] = cache_src[indices_src.to(torch.int64)]

    transfer_kv_per_layer_mla(
        src=cache_src,
        dst=cache_dst,
        src_indices=indices_src,
        dst_indices=indices_dst,
        item_size=kv_cache_dim * cache_src.element_size(),
    )

    torch.cuda.synchronize()

    assert torch.equal(cache_dst, expected)


def test_transfer_kv_all_layer_mla(device: str) -> None:
    num_layers = 3
    num_slots = 6
    kv_cache_dim = 576

    layers_dst = [
        torch.zeros(num_slots, 1, kv_cache_dim, device=device, dtype=torch.float16)
        for _ in range(num_layers)
    ]
    layers_src = [
        torch.arange(
            layer_idx * num_slots * kv_cache_dim,
            (layer_idx + 1) * num_slots * kv_cache_dim,
            device=device,
            dtype=torch.float16,
        ).reshape(num_slots, 1, kv_cache_dim)
        for layer_idx in range(num_layers)
    ]
    ptr_dst = torch.tensor(
        [layer.data_ptr() for layer in layers_dst], device=device, dtype=torch.uint64
    )
    ptr_src = torch.tensor(
        [layer.data_ptr() for layer in layers_src], device=device, dtype=torch.uint64
    )
    indices_dst = torch.tensor([1, 4], device=device, dtype=torch.int32)
    indices_src = torch.tensor([0, 5], device=device, dtype=torch.int32)
    slot_stride_bytes = layers_dst[0].stride(0) * layers_dst[0].element_size()

    expected = [layer.clone() for layer in layers_dst]
    for layer_idx in range(num_layers):
        expected[layer_idx][indices_dst.to(torch.int64)] = layers_src[layer_idx][
            indices_src.to(torch.int64)
        ]

    transfer_kv_all_layer_mla(
        src_layers=ptr_src,
        dst_layers=ptr_dst,
        src_indices=indices_src,
        dst_indices=indices_dst,
        item_size=slot_stride_bytes,
        num_layers=num_layers,
    )

    torch.cuda.synchronize()

    for layer_idx in range(num_layers):
        assert torch.equal(layers_dst[layer_idx], expected[layer_idx])


# index_k_block_split_scatter (GLM-5 DSA index-K cache write)


def _index_k_block_views(buf, num_pages, page_size, head_dim, num_groups):
    row = head_dim + num_groups * 4
    page_bytes = page_size * row
    flat = buf.reshape(-1)
    fp8_view = torch.as_strided(
        flat.view(torch.float8_e4m3fn),
        (num_pages, page_size, head_dim),
        (page_bytes, head_dim, 1),
    )
    scale_view = torch.as_strided(
        flat.view(index_k_scale_dtype()),
        (num_pages, page_size, num_groups),
        (page_bytes // 4, num_groups, 1),
        (page_size * head_dim) // 4,
    )
    return fp8_view, scale_view


@pytest.mark.parametrize(
    "head_dim,group_size",
    [
        (128, 128),  # NG=1
        (128, 64),  # NG=2
        (256, 128),  # NG=2
        (384, 128),  # NG=3: non-power-of-2 head_dim and NG
        (384, 64),  # NG=6: non-power-of-2 NG
    ],
)
@pytest.mark.parametrize("tokens", [1, 7, 16, 64])
@pytest.mark.parametrize("loc_dtype", [torch.int32, torch.int64])
def test_index_k_block_split_scatter_matches_index_put(
    device: str, head_dim: int, group_size: int, tokens: int, loc_dtype: torch.dtype
) -> None:
    torch.manual_seed(head_dim + group_size + tokens)
    page_size, num_pages = 64, 32
    num_slots = num_pages * page_size
    ng = head_dim // group_size
    row = head_dim + ng * 4

    k_fp8 = torch.randn(tokens, head_dim, device=device).to(torch.float8_e4m3fn)
    k_scale = encode_index_k_scale(
        round_index_k_scale(
            torch.rand(tokens, ng, device=device, dtype=torch.float32) + 0.1
        )
    )
    loc = torch.randperm(num_slots, device=device)[:tokens].to(loc_dtype)
    page, slot = loc.long() // page_size, loc.long() % page_size

    buf_ref = torch.zeros(num_slots, row, dtype=torch.uint8, device=device)
    buf_k = torch.zeros(num_slots, row, dtype=torch.uint8, device=device)

    fp8_view, scale_view = _index_k_block_views(
        buf_ref, num_pages, page_size, head_dim, ng
    )
    fp8_view[page, slot] = k_fp8.view(-1, head_dim)
    scale_view[page, slot] = k_scale.view(-1, ng)

    index_k_block_split_scatter(
        buf_k,
        k_fp8,
        k_scale,
        loc,
        page_size=page_size,
        head_dim=head_dim,
        group_size=group_size,
        write_mask=None,
    )
    torch.cuda.synchronize()
    assert torch.equal(buf_ref, buf_k)


def test_index_k_block_split_scatter_empty_is_noop(device: str) -> None:
    buf = torch.zeros(64, 132, dtype=torch.uint8, device=device)
    empty_fp8 = torch.empty(0, 128, device=device, dtype=torch.float8_e4m3fn)
    empty_scale = torch.empty(0, 1, device=device, dtype=torch.float32)
    empty_loc = torch.empty(0, dtype=torch.int64, device=device)
    index_k_block_split_scatter(
        buf,
        empty_fp8,
        empty_scale,
        empty_loc,
        page_size=64,
        head_dim=128,
        group_size=128,
        write_mask=None,
    )
    assert torch.count_nonzero(buf) == 0


def test_index_k_scatter_mask_preserves_dummy_page(device):
    from tokenspeed_kernel.ops.kvcache.triton import index_k_block_split_scatter

    page_size, dim = 64, 128
    cache = torch.full((128, 132), 97, device=device, dtype=torch.uint8)
    before = cache.clone()
    values = torch.randn(4, dim, device=device).to(torch.float8_e4m3fn)
    scales = torch.randn(4, 1, device=device)
    slots = torch.tensor([0, 65, 0, 67], device=device)
    owned = torch.tensor([False, True, False, True], device=device)
    index_k_block_split_scatter(
        cache,
        values,
        scales,
        slots,
        page_size=page_size,
        head_dim=dim,
        group_size=128,
        write_mask=owned,
    )
    expected = before.clone()
    data, scale = _index_k_block_views(expected, 2, page_size, dim, 1)
    data[1, [1, 3]] = values.view(torch.uint8)[[1, 3]].view(torch.float8_e4m3fn)
    scale[1, [1, 3]] = scales[[1, 3]].view(scale.dtype)
    assert torch.equal(cache, expected)
    assert torch.equal(cache[:64], before[:64])


# index_k_layernorm_scatter (Kimi-K3.1 DSA bf16 index-K write)


def _layernorm_inputs(tokens, head_dim, row_stride, device):
    """Row-strided pre-norm keys and an FP32 affine, as the indexer passes them."""
    wide = torch.randn(tokens, row_stride, device=device) * 3 + 1
    weight = torch.rand(head_dim, device=device) + 0.5
    bias = torch.randn(head_dim, device=device) * 0.1
    return wide.to(torch.bfloat16)[:, :head_dim], weight, bias


def _assert_layer_norm_rows(actual, keys, weight, bias, eps):
    expected = torch.nn.functional.layer_norm(
        keys.float(), (keys.shape[-1],), weight, bias, eps
    )
    # Within one bf16 rounding: FP32 sum order differs, so boundary values may flip.
    torch.testing.assert_close(actual.float(), expected, rtol=2**-7, atol=1e-5)


@pytest.mark.parametrize("head_dim", [128, 192])
@pytest.mark.parametrize("tokens", [1, 7, 64, 300])
@pytest.mark.parametrize("loc_dtype", [torch.int32, torch.int64])
def test_index_k_layernorm_scatter_matches_layer_norm_index_put(
    device: str, head_dim: int, tokens: int, loc_dtype: torch.dtype
) -> None:
    torch.manual_seed(head_dim + tokens)
    num_slots, eps = 512, 1e-6
    keys, weight, bias = _layernorm_inputs(tokens, head_dim, head_dim + 32, device)
    loc = torch.randperm(num_slots, device=device)[:tokens].to(loc_dtype)
    buf = torch.randn(num_slots, head_dim, device=device).to(torch.bfloat16)
    before = buf.clone()

    index_k_layernorm_scatter(buf, keys, weight, bias, loc, eps=eps, write_mask=None)

    _assert_layer_norm_rows(buf[loc.long()], keys, weight, bias, eps)
    untouched = torch.ones(num_slots, dtype=torch.bool, device=device)
    untouched[loc.long()] = False
    assert torch.equal(buf[untouched], before[untouched])


def test_index_k_layernorm_scatter_write_mask_keeps_foreign_rows(device: str) -> None:
    torch.manual_seed(0)
    keys, weight, bias = _layernorm_inputs(4, 128, 160, device)
    buf = torch.full((128, 128), 7.0, device=device, dtype=torch.bfloat16)
    # Foreign rows point at the dummy slot 0, as unowned tokens do in serving.
    slots = torch.tensor([0, 65, 0, 67], device=device)
    owned = torch.tensor([False, True, False, True], device=device)

    index_k_layernorm_scatter(
        buf, keys, weight, bias, slots, eps=1e-6, write_mask=owned
    )

    _assert_layer_norm_rows(buf[[65, 67]], keys[[1, 3]], weight, bias, 1e-6)
    untouched = torch.ones(128, dtype=torch.bool, device=device)
    untouched[[65, 67]] = False
    assert (buf[untouched] == 7.0).all()


def test_index_k_layernorm_scatter_empty_is_noop(device: str) -> None:
    buf = torch.zeros(64, 128, device=device, dtype=torch.bfloat16)
    weight = torch.ones(128, device=device)
    index_k_layernorm_scatter(
        buf,
        torch.empty(0, 128, device=device, dtype=torch.bfloat16),
        weight,
        torch.zeros_like(weight),
        torch.empty(0, dtype=torch.int64, device=device),
        eps=1e-6,
        write_mask=None,
    )
    assert torch.count_nonzero(buf) == 0


def test_index_k_layernorm_scatter_reuses_compile_across_token_counts(
    device: str,
) -> None:
    buf = torch.zeros(4096, 128, device=device, dtype=torch.bfloat16)

    def run(tokens):
        keys, weight, bias = _layernorm_inputs(tokens, 128, 160, device)
        loc = torch.randperm(buf.shape[0], device=device)[:tokens]
        owned = torch.rand(tokens, device=device) < 0.5
        index_k_layernorm_scatter(
            buf, keys, weight, bias, loc, eps=1e-6, write_mask=owned
        )
        _assert_layer_norm_rows(buf[loc[owned]], keys[owned], weight, bias, 1e-6)

    run(1)
    with assert_no_triton_compile(_index_k_layernorm_scatter_kernel):
        for tokens in (4, 7, 64, 300, 2048):
            run(tokens)


# index_k_layernorm_fp8_scatter (Kimi-K3.1 DSA fp8_scaled index-K write)


def _fp8_plane(num_pages, page_size, head_dim, ng, page_pad, device):
    """A uint8 plane: the slot matrix, or a page view with padded pages."""
    page_bytes = page_size * (head_dim + ng * 4)
    if page_pad == 0:
        return torch.zeros(num_pages * page_size, head_dim + ng * 4, **_u8(device))
    backing = torch.zeros(num_pages, page_bytes + page_pad, **_u8(device))
    return backing[:, :page_bytes]


def _u8(device):
    return {"dtype": torch.uint8, "device": device}


def _plane_pages(buf, page_size, head_dim, ng):
    """``[pages, page_bytes]`` view of a slot matrix or page-view plane."""
    page_bytes = page_size * (head_dim + ng * 4)
    return buf.reshape(-1, page_bytes) if buf.shape[1] != page_bytes else buf


def _read_fp8_rows(buf, slots, page_size, head_dim, ng):
    """The rows at ``slots``: E4M3 codes, per-group scales, dequantized FP32."""
    pages = _plane_pages(buf, page_size, head_dim, ng)
    page, row = slots.long() // page_size, slots.long() % page_size
    picked = pages[page]
    take = torch.arange(slots.numel(), device=slots.device)
    codes = picked[:, : page_size * head_dim].reshape(-1, page_size, head_dim)
    codes = codes[take, row]
    scales = decode_index_k_scale(picked[:, page_size * head_dim :].contiguous())
    scales = scales.view(-1, page_size, ng)[take, row]
    values = codes.view(torch.float8_e4m3fn).float().view(-1, ng, head_dim // ng)
    return codes, scales, (values * scales[..., None]).view(-1, head_dim)


@pytest.mark.parametrize("head_dim,group_size", [(128, 128), (256, 128), (128, 64)])
@pytest.mark.parametrize("tokens", [1, 7, 300])
@pytest.mark.parametrize("page_pad", [0, 256])
def test_index_k_layernorm_fp8_scatter_quantizes_layer_norm_rows(
    device: str, head_dim: int, group_size: int, tokens: int, page_pad: int
) -> None:
    torch.manual_seed(head_dim + group_size + tokens + page_pad)
    page_size, num_pages, eps = 64, 16, 1e-6
    ng = head_dim // group_size
    keys, weight, bias = _layernorm_inputs(tokens, head_dim, head_dim + 32, device)
    loc = torch.randperm(num_pages * page_size, device=device)[:tokens]
    buf = _fp8_plane(num_pages, page_size, head_dim, ng, page_pad, device)
    buf.fill_(0x5A)
    before = buf.clone()

    index_k_layernorm_fp8_scatter(
        buf,
        keys,
        weight,
        bias,
        loc,
        eps=eps,
        page_size=page_size,
        group_size=group_size,
        write_mask=None,
    )

    # Reference: quantize_fp8's token_group arithmetic on the bf16 LayerNorm rows.
    normed = torch.nn.functional.layer_norm(
        keys.float(), (head_dim,), weight, bias, eps
    ).to(torch.bfloat16)
    groups = normed.float().view(tokens, ng, group_size)
    ref_scales = round_index_k_scale(groups.abs().amax(dim=-1).clamp_min(1e-10) / 448.0)
    ref_codes = (
        (groups / ref_scales[..., None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .view(tokens, head_dim)
    )
    codes, scales, values = _read_fp8_rows(buf, loc, page_size, head_dim, ng)
    # A boundary LayerNorm value may round either way, moving its scale one bf16 step.
    torch.testing.assert_close(scales, ref_scales, rtol=2**-7, atol=0)
    assert (codes == ref_codes).float().mean() > 0.99
    # E4M3 keeps 3 mantissa bits: at most half of 32/448 of the amax off, twice
    # that when the scale is rounded up to a power of two.
    amax = groups.abs().amax(dim=-1, keepdim=True)
    step = amax / (12 if index_k_scale_ue8m0() else 24)
    assert ((values.view_as(groups) - groups).abs() <= step).all()
    # Every byte outside the written rows and scales is untouched.
    pages = _plane_pages(buf, page_size, head_dim, ng)
    written = torch.zeros(pages.shape, dtype=torch.bool, device=device)
    for slot in loc.tolist():
        page, row = divmod(slot, page_size)
        written[page, row * head_dim : (row + 1) * head_dim] = True
        scale_off = page_size * head_dim + row * ng * 4
        written[page, scale_off : scale_off + ng * 4] = True
    old = _plane_pages(before, page_size, head_dim, ng)
    assert torch.equal(pages[~written], old[~written])


def test_index_k_layernorm_fp8_scatter_write_mask_keeps_foreign_rows(
    device: str,
) -> None:
    torch.manual_seed(0)
    keys, weight, bias = _layernorm_inputs(4, 128, 160, device)
    buf = torch.full((128, 132), 97, **_u8(device))
    before = buf.clone()
    # Foreign rows point at the dummy slot 0, as unowned tokens do in serving.
    slots = torch.tensor([0, 65, 0, 67], device=device)
    owned = torch.tensor([False, True, False, True], device=device)

    index_k_layernorm_fp8_scatter(
        buf,
        keys,
        weight,
        bias,
        slots,
        eps=1e-6,
        page_size=64,
        group_size=128,
        write_mask=owned,
    )

    assert torch.equal(buf[:64], before[:64])
    _, _, values = _read_fp8_rows(buf, slots[[1, 3]], 64, 128, 1)
    expected = torch.nn.functional.layer_norm(
        keys[[1, 3]].float(), (128,), weight, bias, 1e-6
    )
    assert (values - expected).abs().max() <= expected.abs().max() / 24


def test_index_k_layernorm_fp8_scatter_reuses_compile_across_token_counts(
    device: str,
) -> None:
    buf = torch.zeros(4096, 132, **_u8(device))

    def run(tokens):
        keys, weight, bias = _layernorm_inputs(tokens, 128, 160, device)
        loc = torch.randperm(buf.shape[0], device=device)[:tokens]
        index_k_layernorm_fp8_scatter(
            buf,
            keys,
            weight,
            bias,
            loc,
            eps=1e-6,
            page_size=64,
            group_size=128,
            write_mask=torch.rand(tokens, device=device) < 0.5,
        )

    run(1)
    with assert_no_triton_compile(_index_k_layernorm_fp8_scatter_kernel):
        for tokens in (4, 7, 64, 300, 2048):
            run(tokens)


# A small KV arena and one past 2 GiB: serving sizes the arena after startup's
# warm-up (a small probe arena, then the full one), and on AMD Triton keys a
# binary on whether a tensor's storage fits in 2 GiB, so the kernels that write
# the arena do not specialize its pointers.
@needs_amd_arena_key
def test_store_kv_cache_serves_a_large_arena_with_the_small_arenas_binary():
    skip_without_arena_memory()
    _, k, v = (
        torch.randn(ARENA_TOKENS, (ARENA_HQ + 2 * ARENA_HKV) * ARENA_DIM, device="cuda")
        .bfloat16()
        .split(
            [ARENA_HQ * ARENA_DIM, ARENA_HKV * ARENA_DIM, ARENA_HKV * ARENA_DIM],
            dim=-1,
        )
    )

    def write(slots: int, first: int):
        k_cache, v_cache = arena_caches(slots)
        loc = arena_slots(first)
        store_kv_cache(
            k.view(ARENA_TOKENS, ARENA_HKV, ARENA_DIM),
            v.view(ARENA_TOKENS, ARENA_HKV, ARENA_DIM),
            k_cache,
            v_cache,
            loc,
        )
        return k_cache[loc].clone(), v_cache[loc].clone()

    small = write(ARENA_SMALL_SLOTS, 0)
    with assert_no_triton_compile(_store_kv_cache_kernel):
        large = write(ARENA_LARGE_SLOTS, ARENA_LARGE_SLOTS - ARENA_SMALL_SLOTS)
    torch.cuda.synchronize()
    assert torch.equal(small[0], large[0]) and torch.equal(small[1], large[1])


def test_store_kv_cache_writes_an_unaligned_cache():
    """A cache whose base is not 16-byte aligned (here one element in) takes
    the unaligned stores and holds the same rows."""
    k = torch.randn(ARENA_TOKENS, ARENA_HKV, ARENA_DIM, device="cuda").bfloat16()
    v = torch.randn_like(k)
    loc = arena_slots(0)
    rows = []
    for offset in (0, 1):
        width = ARENA_HKV * ARENA_DIM
        k_cache, v_cache = (
            torch.zeros(
                ARENA_SMALL_SLOTS * width + 1, dtype=torch.bfloat16, device="cuda"
            )[offset : offset + ARENA_SMALL_SLOTS * width].view(
                ARENA_SMALL_SLOTS, ARENA_HKV, ARENA_DIM
            )
            for _ in range(2)
        )
        store_kv_cache(k, v, k_cache, v_cache, loc)
        rows.append((k_cache[loc].clone(), v_cache[loc].clone()))
    assert torch.equal(rows[0][0], k) and torch.equal(rows[0][1], v)
    assert torch.equal(rows[0][0], rows[1][0]) and torch.equal(rows[0][1], rows[1][1])


@pytest.mark.parametrize("page_size", [None, 4])
@pytest.mark.parametrize("loc_dtype", [torch.int32, torch.int64])
def test_store_kv_cache_skips_negative_slots(
    page_size: int | None, loc_dtype: torch.dtype
):
    g = torch.Generator().manual_seed(77)
    heads, dim = 2, 96
    raw_slots = [4, -1, 1, -7, 3]
    n_tokens = len(raw_slots)
    k_src = torch.randn(
        (n_tokens, heads, dim), dtype=torch.bfloat16, generator=g
    ).cuda()
    v_src = torch.randn(
        (n_tokens, heads, dim), dtype=torch.bfloat16, generator=g
    ).cuda()
    loc = torch.tensor(raw_slots, dtype=loc_dtype, device="cuda")
    sentinel = -9.0

    if page_size is None:
        guard_rows = 8
        k_backing = torch.full(
            (guard_rows + 12, heads + 1, dim),
            sentinel,
            dtype=torch.bfloat16,
            device="cuda",
        )
        v_backing = torch.full(
            (guard_rows + 12, heads + 2, dim),
            sentinel,
            dtype=torch.bfloat16,
            device="cuda",
        )
        k_dst = k_backing[guard_rows:, :heads]
        v_dst = v_backing[guard_rows:, :heads]
        expected_k = k_backing.cpu().clone()
        expected_v = v_backing.cpu().clone()
        for row, slot in enumerate(raw_slots):
            if slot >= 0:
                expected_k[guard_rows + slot, :heads] = k_src[row].cpu()
                expected_v[guard_rows + slot, :heads] = v_src[row].cpu()
    else:
        guard_pages = 2
        k_backing = torch.full(
            (guard_pages + 4, page_size + 1, heads, dim),
            sentinel,
            dtype=torch.bfloat16,
            device="cuda",
        )
        v_backing = torch.full(
            (guard_pages + 4, page_size + 2, heads, dim),
            sentinel,
            dtype=torch.bfloat16,
            device="cuda",
        )
        k_dst = k_backing[guard_pages:, :page_size]
        v_dst = v_backing[guard_pages:, :page_size]
        expected_k = k_backing.cpu().clone()
        expected_v = v_backing.cpu().clone()
        for row, slot in enumerate(raw_slots):
            if slot >= 0:
                expected_k[guard_pages + slot // page_size, slot % page_size] = k_src[
                    row
                ].cpu()
                expected_v[guard_pages + slot // page_size, slot % page_size] = v_src[
                    row
                ].cpu()

    store_kv_cache(k_src, v_src, k_dst, v_dst, loc, enable_pdl=False)
    torch.cuda.synchronize()

    torch.testing.assert_close(k_backing.cpu(), expected_k, rtol=0, atol=0)
    torch.testing.assert_close(v_backing.cpu(), expected_v, rtol=0, atol=0)
