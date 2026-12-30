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

"""Full six-query physical FP8 prefill, including a maximum-size distinct union."""

import pytest
import torch
from tokenspeed_kernel.ops.attention.qsa import prefer_qsa_block_prefill
from tokenspeed_kernel.ops.attention.qsa.cute_dsl import cute_dsl_qsa_byte_union_prefill
from tokenspeed_kernel.platform import ArchVersion, current_platform
from utils import assert_no_cute_compile

pytestmark = pytest.mark.skipif(
    not current_platform().is_nvidia
    or current_platform().arch_version != ArchVersion(10, 7),
    reason="byte-union FP8 QSA uses Rubin tensor cores",
)


@pytest.mark.parametrize(
    "changes,expected",
    [
        ({}, True),
        ({"q_heads": 24, "page_size": 128, "block_topk": 256}, True),
        ({"q_dtype": torch.float16}, False),
        ({"head_dim": 128}, False),
        ({"page_size": 0}, False),
        ({"page_size": 63}, False),
        ({"block_size": 8}, False),
        ({"block_topk": 513}, False),
    ],
)
def test_prefill_plan_checks_the_union_layout(changes, expected):
    layout = dict(
        q_heads=16,
        kv_heads=2,
        q_dtype=torch.bfloat16,
        head_dim=256,
        page_size=64,
        block_size=4,
        block_topk=512,
    )
    assert prefer_qsa_block_prefill(**(layout | changes)) is expected


@pytest.fixture
def build_union():
    from tokenspeed_kernel.thirdparty.cute_dsl._qsa_sparse.union_builder import (
        build_qsa_byte_union_and_pack_q,
    )

    return build_qsa_byte_union_and_pack_q


def i32(values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def case():
    """Build three requests with 7, 0, and 3 query rows and holes in the page table.

    Return the four CUDA int32 inputs (selected blocks, query positions, page
    table, cumulative query offsets), the host lengths, and a list of sorted
    visible physical slots per query, including its incomplete causal tail.
    """
    lengths = (7, 0, 3)
    pages = [
        [3, 6, 0, 1, 10, 2, 7, 5, 8, 4, 11, 9],
        [0] * 12,
        [5, 6, 1, 9, 3, 7, 0, 11, 2, 12, 10, 4],
    ]
    blocks, positions, slots = [], [], []
    for owner, length in enumerate(lengths):
        for local in range(length):
            pos = 151 + local
            selected = (
                [8, 999, -1]
                if owner == 0 and local == 0
                else [b for b in range(39, -1, -1) if (b + local) % 5]
            )
            # Duplicates, a future block, padding and an incomplete causal tail.
            selected.extend([selected[0], 999])
            blocks.append(selected + [-1] * (48 - len(selected)))
            positions.append(pos)
            complete_blocks = (pos + 1) // 4
            logical = set()
            for block in selected:
                if 0 <= block < complete_blocks:
                    start = 4 * block
                    logical.update(range(start, start + 4))
            logical.update(range(4 * complete_blocks, pos + 1))
            slots.append(
                sorted(
                    {
                        pages[owner][t // 16] * 16 + t % 16
                        for t in logical
                        if pages[owner][t // 16] > 0
                    }
                )
            )
    return (i32(blocks), i32(positions), i32(pages), i32([0, 7, 7, 10])), lengths, slots


def oracle(q, k, v, slots):
    """Compute FP64 attention over each query row's visible physical slots.

    Each KV head serves a contiguous group of query heads. Empty rows return zeros.
    """
    result = torch.zeros_like(q, dtype=torch.float64)
    keys, values = k.double(), v.double()
    for row, visible in enumerate(slots):
        if visible:
            ids = torch.tensor(visible, dtype=torch.int64, device=q.device)
            scores = torch.einsum(
                "hgd,shd->hgs",
                q[row].double().view(k.shape[1], -1, q.shape[-1]),
                keys[ids],
            )
            result[row] = torch.einsum(
                "hgs,shd->hgd", (scores / 16).softmax(-1), values[ids]
            ).reshape_as(q[row])
    return result


@pytest.mark.parametrize("query_heads", [16, 24])
def test_byte_union_prefill_independent_membership_and_dynamic_rows(query_heads):
    args, lengths, selected = case()
    rng = torch.Generator(device="cuda").manual_seed(17)
    q = torch.randn(
        (len(selected), query_heads, 256),
        device="cuda",
        dtype=torch.bfloat16,
        generator=rng,
    )
    k, v = (
        torch.randn((13 * 16, 2, 256), device="cuda", generator=rng).to(
            torch.float8_e4m3fn
        )
        for _ in range(2)
    )
    out = torch.full_like(q, float("nan"))
    opt = {"scale": 1 / 16, "page_size": 16, "enable_pdl": True}
    actual = cute_dsl_qsa_byte_union_prefill(
        q, k, v, *args, **opt, extend_lens=lengths, out=out
    )
    assert actual.data_ptr() == out.data_ptr()
    torch.testing.assert_close(
        actual.double(), oracle(q, k, v, selected), atol=0.012, rtol=0.02
    )
    # A ragged group of the same model compiles once, including its all-empty replay.
    small = (args[0][:3].clone(), args[1][:3].clone(), args[2][:1], i32([0, 3]))
    out3 = out[:3]
    with assert_no_cute_compile():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cute_dsl_qsa_byte_union_prefill(
                q[:3], k, v, *small, **opt, extend_lens=(3,), out=out3
            )
        graph.replay()
        torch.testing.assert_close(
            out3.double(), oracle(q[:3], k, v, selected[:3]), atol=0.012, rtol=0.02
        )
        small[0].fill_(-1)
        small[1].fill_(3)
        graph.replay()
        assert torch.count_nonzero(out3).item() == 0


@pytest.mark.parametrize("query_heads", [16, 24])
def test_byte_union_prefill_disjoint_full_selections(query_heads):
    # Six disjoint sets have 12288 full-block tokens, beyond a typical 24K
    # replay's union. Give every query an additional private tail of length three.
    rows, topk, page_size = 6, 512, 128
    blocks = torch.arange(rows * topk, device="cuda", dtype=torch.int32).reshape(
        rows, topk
    )
    first_tail = rows * topk * 4
    tail_starts = first_tail + 4 * torch.arange(rows, device="cuda", dtype=torch.int32)
    pages = (first_tail + 4 * rows + page_size - 1) // page_size
    page_table = torch.arange(1, pages + 1, device="cuda", dtype=torch.int32).view(
        1, -1
    )
    q = torch.zeros((rows, query_heads, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(
        ((pages + 1) * page_size, 2, 256), device="cuda", dtype=torch.float8_e4m3fn
    )
    v = torch.zeros_like(k)
    for i in range(rows):
        offset = page_size + i * topk * 4
        v[offset : offset + topk * 4].fill_(i + 1)
        tail = page_size + first_tail + i * 4
        v[tail : tail + 3].fill_(16)
    actual = cute_dsl_qsa_byte_union_prefill(
        q,
        k,
        v,
        blocks,
        tail_starts + 2,
        page_table,
        i32([0, rows]),
        extend_lens=(rows,),
        page_size=page_size,
        scale=1 / 16,
        enable_pdl=False,
    )
    expected = (torch.arange(1, 7, device="cuda") * 2048 + 48) / 2051
    torch.testing.assert_close(
        actual,
        expected.to(actual.dtype)[:, None, None].expand_as(actual),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("query_heads", [16, 24])
def test_byte_union_prefill_large_physical_offset(query_heads):
    # The two touched rows are distant by >2^31 bytes in the physical arena.
    # torch.empty does not initialize its intermediate 2 GiB of unused rows.
    pagesize = 4
    far = 2**31 // (2 * 256) + pagesize
    q = torch.zeros((2, query_heads, 256), dtype=torch.bfloat16, device="cuda")
    k = torch.empty((far + 4, 2, 256), dtype=torch.float8_e4m3fn, device="cuda")
    v = torch.empty_like(k)
    for offset, value in ((4, 2), (far, 7)):
        k[offset : offset + 4].zero_()
        v[offset : offset + 4].fill_(value)
    actual = cute_dsl_qsa_byte_union_prefill(
        q,
        k,
        v,
        i32([[0], [1]]),
        i32([7, 7]),
        i32([[1, far // 4]]),
        i32([0, 2]),
        extend_lens=(2,),
        page_size=pagesize,
        scale=1 / 16,
        enable_pdl=True,
    )
    expected = torch.tensor([2, 7], device="cuda", dtype=q.dtype)[
        :, None, None
    ].expand_as(q)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _slots_for_blocks(blocks: list[int], *, base_slot: int) -> list[int]:
    """Expand one row's four-token blocks in a contiguous physical slot range."""
    slots = []
    for block in blocks:
        start = base_slot + 4 * block
        slots.extend(range(start, start + 4))
    return slots


@pytest.mark.parametrize("query_heads", [16, 24])
def test_byte_union_late_extrema_with_empty_and_live_heads(query_heads):
    # Four tiles share a 512-token union. Queries see different subsets before
    # tile 2 crosses the fixed-pivot bound. Some heads see a very negative first
    # score, others a large positive score, and others stay in range throughout.
    selected = [
        list(range(128)),
        list(range(64, 96)),
        list(range(96, 128)),
        list(range(32)),
        list(range(32, 96)),
        [],
    ]
    blocks = i32([row + [-1] * (128 - len(row)) for row in selected])
    q = torch.zeros((6, query_heads, 256), dtype=torch.bfloat16, device="cuda")
    q[:, :, 0] = torch.tensor(
        [32, -32, 0.5, 1] * (query_heads // 4), dtype=q.dtype, device=q.device
    )
    k = torch.zeros((640, 2, 256), dtype=torch.float8_e4m3fn, device="cuda")
    v = torch.zeros_like(k)
    for tile, (score, value) in enumerate(((0, 1), (0, 2), (-64, 4), (64, 8))):
        begin = 128 + tile * 128
        k[begin : begin + 128, :, 0].fill_(score)
        v[begin : begin + 128].fill_(value)
    out = cute_dsl_qsa_byte_union_prefill(
        q,
        k,
        v,
        blocks,
        i32([511] * 6),
        i32([[1, 2, 3, 4]]),
        i32([0, 6]),
        extend_lens=(6,),
        page_size=128,
        scale=1 / 16,
        enable_pdl=True,
    )
    slots = [_slots_for_blocks(row, base_slot=128) for row in selected]
    torch.testing.assert_close(
        out.double(), oracle(q, k, v, slots), atol=0.014, rtol=0.004
    )
    assert torch.count_nonzero(out[-1]).item() == 0


def test_byte_union_pv_reuse_after_independent_warpgroup_transitions():
    # The three softmax warpgroups own 24 contiguous packed heads each.
    # Different query coordinates cross the bound in different tiles, while
    # the last group stays on the zero pivot. Its early P publication cannot
    # permit a PV to overtake another group's correction.
    group, ntokens, page = 6, 512, 128
    q = torch.zeros((group, 24, 256), device="cuda", dtype=torch.bfloat16)
    q[0, :, 0] = 32
    q[0, 1::2, 0] = -32
    q[3, :, 1] = 32
    q[3, 1::2, 1] = -32
    q[5, :, 2] = 1
    k = torch.zeros(
        (ntokens + page, 2, 256), device=q.device, dtype=torch.float8_e4m3fn
    )
    v = torch.zeros_like(k)
    for tile, (x, y, z, value) in enumerate(
        ((0, 0, 0, 1), (64, 0, 1, 3), (0, 0, 2, 5), (-64, -64, 1, 7))
    ):
        first = page + tile * page
        k[first : first + page, :, 0].fill_(x)
        k[first : first + page, :, 1].fill_(y)
        k[first : first + page, :, 2].fill_(z)
        v[first : first + page].fill_(value)
    chosen = [
        list(range(128)),
        list(range(64, 128)),
        list(range(32)),
        list(range(96, 128)),
        [],
        list(range(32, 128)),
    ]
    blocks = i32([row + [-1] * (128 - len(row)) for row in chosen])
    out = torch.empty_like(q)

    def run():
        return cute_dsl_qsa_byte_union_prefill(
            q,
            k,
            v,
            blocks,
            pos,
            table,
            cu,
            extend_lens=(group,),
            page_size=page,
            scale=1 / 16,
            enable_pdl=True,
            out=out,
        )

    pos, table, cu = i32([511] * group), i32([[1, 2, 3, 4]]), i32([0, group])
    slots = [_slots_for_blocks(row, base_slot=page) for row in chosen]
    run()
    graph = torch.cuda.CUDAGraph()
    with assert_no_cute_compile(), torch.cuda.graph(graph):
        run()
    for phase in range(4):
        # Move extremes to a different packed head and change whether a WG
        # publishes a correction on this replay. Query buffers stay in place.
        if phase:
            q.copy_(q.roll(shifts=1, dims=0))
        graph.replay()
        torch.testing.assert_close(
            out.double(), oracle(q, k, v, slots), atol=0.014, rtol=0.004
        )


@pytest.mark.parametrize("query_heads", [16, 24])
def test_byte_union_prefill_head_stripes_with_ragged_private_tails(query_heads):
    # Each GQA head has distinct logits, including both sides of each
    # eight-head copy and the boundary between adjacent query rows.
    rows, page = 9, 16
    rng = torch.Generator(device="cuda").manual_seed(413)
    q = torch.randn(
        (rows, query_heads, 256), device="cuda", dtype=torch.bfloat16, generator=rng
    )
    k = torch.randn((80, 2, 256), device="cuda", generator=rng).to(torch.float8_e4m3fn)
    v = torch.randn((80, 2, 256), device="cuda", generator=rng).to(torch.float8_e4m3fn)
    # Page zero is reserved. A padded gather must not propagate its FP8 NaNs.
    k[:page].view(torch.uint8).fill_(0x7F)
    v[:page].view(torch.uint8).fill_(0x7F)
    positions = [8, 9, 10, 12, 13, 14, 8, 9, 10]
    blocks = [[row % 2, -1] for row in range(rows)]
    slots = []
    for row, (pos, selected) in enumerate(zip(positions, blocks, strict=True)):
        base = page if row < 6 else page * 3
        start = 4 * selected[0]
        slots.append(
            [base + k for k in range(start, start + 4)]
            + [base + k for k in range(4 * (pos // 4), pos + 1)]
        )
    got = cute_dsl_qsa_byte_union_prefill(
        q,
        k,
        v,
        i32(blocks),
        i32(positions),
        i32([[1], [3]]),
        i32([0, 6, 9]),
        extend_lens=(6, 3),
        page_size=page,
        scale=1 / 16,
        enable_pdl=True,
    )
    torch.testing.assert_close(
        got.double(), oracle(q, k, v, slots), atol=0.012, rtol=0.01
    )


def test_byte_union_normalizes_all_dimensions_for_each_membership():
    # Zero logits give a different, exactly known divisor for each query.
    q = torch.zeros((6, 24, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((128, 2, 256), device="cuda", dtype=torch.float8_e4m3fn)
    token = torch.arange(128, device="cuda")[:, None, None] % 7 - 3
    feature = torch.arange(256, device="cuda")[None, None, :] % 3 - 1
    kv = torch.arange(2, device="cuda")[None, :, None]
    v = (token * feature + kv).to(torch.float8_e4m3fn)
    counts = (1, 2, 3, 4, 5, 0)
    blocks = i32([list(range(n)) + [-1] * (5 - n) for n in counts])
    out = torch.full_like(q, float("nan"))
    cute_dsl_qsa_byte_union_prefill(
        q,
        k,
        v,
        blocks,
        i32([63] * 6),
        i32([[1]]),
        i32([0, 6]),
        extend_lens=(6,),
        page_size=64,
        scale=1 / 16,
        enable_pdl=True,
        out=out,
    )
    for row, n in enumerate(counts):
        if n:
            mean = v[64 : 64 + 4 * n].float().mean(dim=0).bfloat16()
            expected = mean.repeat_interleave(12, dim=0)
            torch.testing.assert_close(out[row], expected, atol=0, rtol=0)
        else:
            assert torch.count_nonzero(out[row]).item() == 0


@pytest.mark.parametrize("page_size", [4, 12, 16, 20])
def test_byte_union_physical_slots_near_int32_limit(page_size, build_union):
    max_slot = 2**31 - 1
    last_page = max_slot // page_size
    first_slot = last_page * page_size
    high_slots = list(range(first_slot, max_slot + 1))
    low_slots = list(range(page_size, 2 * page_size))
    # The last page can be partially representable for a non-power-of-two size.
    # One row selects every block. The other rows add private tails in a valid
    # block, an overflowing page, a missing page, and a regular valid page.
    positions = [
        4 * page_size - 1,
        len(high_slots) - 2,
        page_size + 2,
        2 * page_size + 2,
        3 * page_size + 2,
    ]
    rows = len(positions)
    all_blocks = list(range(page_size))
    inputs = (
        i32([all_blocks] + [[-1] * len(all_blocks)] * (rows - 1)),
        i32(positions),
        i32([[last_page, last_page + 1, 0, 1]]),
        i32([0, rows]),
    )
    query = torch.zeros((rows, 24, 256), device="cuda", dtype=torch.bfloat16)
    slots, words, meta, _ = build_union(
        *inputs, query, extend_lens=(rows,), page_size=page_size
    )
    expected = [high_slots + low_slots, high_slots[-4:-1], [], [], low_slots[:3]]
    count = len(expected[0])
    assert meta.tolist() == [[0, rows, count, 1]]
    assert slots[0, :count].tolist() == expected[0]
    byte_members = words[0, :32].view(torch.uint8).tolist()
    for row, wanted in enumerate(expected):
        assert [
            slot for i, slot in enumerate(expected[0]) if (byte_members[i] >> row) & 1
        ] == wanted
    assert not any(byte_members[count:])


@pytest.mark.parametrize("query_heads", [16, 24])
def test_reader_bytes_and_packed_queries(build_union, query_heads):
    inputs, lengths, selected = case()
    q = torch.randn(
        len(selected), query_heads, 256, dtype=torch.bfloat16, device="cuda"
    )
    slots, words, meta, packed = build_union(
        *inputs,
        q,
        extend_lens=lengths,
        page_size=16,
    )
    groups = meta.tolist()
    assert [(start, nrows) for start, nrows, _, _ in groups] == [(0, 6), (6, 1), (7, 3)]
    for group, (start, nrows, count, ntiles) in enumerate(groups):
        live_slots = slots[group, : ntiles * 128].tolist()
        expected_slots = set().union(*selected[start : start + nrows])
        assert count == len(expected_slots) and ntiles == (count + 127) // 128
        assert set(live_slots[:count]) == expected_slots
        assert not any(live_slots[count:])
        members = words[group, : ntiles * 32].view(torch.uint8).tolist()
        expected_queries = torch.zeros_like(packed[group]).reshape(2, 6, -1, 256)
        for row in range(nrows):
            expected_queries[:, row] = q[start + row].view(2, -1, 256)
            actual = [
                slot for slot, byte in zip(live_slots, members) if byte & (1 << row)
            ]
            assert sorted(actual) == selected[start + row]
        assert all(byte < (1 << nrows) for byte in members)
        assert not any(members[count:])
        torch.testing.assert_close(
            packed[group].view_as(expected_queries), expected_queries, rtol=0, atol=0
        )


def test_byte_union_tail_order_and_reader_alignment(build_union):
    from tokenspeed_kernel.thirdparty.cute_dsl.qsa_sparse import (
        byte_union_fp8_direct_output_kernel,
    )

    # Rows 0 and 2 share a partial block. Row 2 extends it past the first
    # reader's tail. Row 3 sees part of row 4's full block. Row 5 hits a hole.
    q = torch.randn(6, 16, 256, dtype=torch.bfloat16, device="cuda")
    slots, words, meta, packed = build_union(
        i32([[-1, -1], [0, 0], [0, 0], [0, 0], [2, 2], [-1, -1]]),
        i32([4, 12, 6, 9, 15, 17]),
        i32([[3, 0]]),
        i32([0, 6]),
        q,
        extend_lens=(6,),
        page_size=16,
    )
    assert meta.tolist() == [[0, 6, 12, 1]]
    expected = [48, 49, 50, 51, 56, 57, 58, 59, 52, 53, 54, 60]
    masks = [14, 14, 14, 14, 24, 24, 16, 16, 5, 4, 4, 2]
    assert slots[0, :128].tolist() == expected + [0] * 116
    assert words[0, :32].view(torch.uint8).tolist() == masks + [0] * 116

    # Reader words only require int32 alignment even when slot loads use 16 B.
    storage = torch.empty(words.numel() + 1, dtype=torch.int32, device="cuda")
    shifted = storage[1:].view_as(words).copy_(words)
    k, v = (
        torch.randn(65, 2, 256, device="cuda").to(torch.float8_e4m3fn) for _ in range(2)
    )
    actual = byte_union_fp8_direct_output_kernel(
        packed,
        k,
        v,
        slots,
        shifted,
        meta,
        1 / 16,
        torch.empty_like(q),
        enable_pdl=False,
    )
    visible = [
        [slot for slot, mask in zip(expected, masks) if mask & (1 << row)]
        for row in range(6)
    ]
    torch.testing.assert_close(
        actual.double(), oracle(q, k, v, visible), atol=0.012, rtol=0.02
    )


def test_byte_union_rejects_oversized_selection_before_allocation():
    q = torch.empty((1, 24, 256), device="cuda", dtype=torch.bfloat16)
    kv = torch.empty((16, 2, 256), device=q.device, dtype=torch.float8_e4m3fn)
    blocks = torch.full((1, 513), -1, device=q.device, dtype=torch.int32)
    positions, pages, cu_q = i32([0]), i32([[1]]), i32([0, 1])
    torch.cuda.reset_peak_memory_stats(q.device)
    allocated = torch.cuda.memory_allocated(q.device)
    with pytest.raises(ValueError, match="512"):
        cute_dsl_qsa_byte_union_prefill(
            q,
            kv,
            kv,
            blocks,
            positions,
            pages,
            cu_q,
            extend_lens=(1,),
            page_size=4,
            scale=1 / 16,
            enable_pdl=False,
        )
    assert torch.cuda.max_memory_allocated(q.device) == allocated


@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
def test_union_builder_reuses_compilation_for_strided_and_wider_metadata(
    build_union, position_dtype
):
    (blocks, positions, pages, cu_q), lengths, selected = case()
    positions = positions.to(position_dtype)
    q = torch.randn((len(selected), 24, 256), device="cuda", dtype=torch.bfloat16)
    kwargs = {"extend_lens": lengths, "page_size": 16}
    old_slots, old_words, old_meta, old_q = build_union(
        blocks, positions, pages, cu_q, q, **kwargs
    )

    def strided(values):
        storage = values.new_empty((*values.shape, 2))
        view = storage[..., 1]
        view.copy_(values)
        return view

    wider_blocks = torch.nn.functional.pad(blocks, (0, 7), value=-1)
    wider_pages = torch.nn.functional.pad(pages, (0, 17), value=0)
    inputs = [strided(t) for t in (wider_blocks, positions, wider_pages, cu_q)]
    with assert_no_cute_compile():
        slots, words, meta, packed_q = build_union(*inputs, q, **kwargs)
    assert torch.equal(meta, old_meta) and torch.equal(packed_q, old_q)
    for group, ntiles in enumerate(meta[:, 3].tolist()):
        assert torch.equal(
            slots[group, : ntiles * 128], old_slots[group, : ntiles * 128]
        )
        assert torch.equal(words[group, : ntiles * 32], old_words[group, : ntiles * 32])


def test_byte_union_int64_positions_preserve_visibility_at_address_limits():
    q = torch.zeros((4, 24, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((8, 2, 256), device=q.device, dtype=torch.float8_e4m3fn)
    v = torch.zeros_like(k)
    v[4:6].fill_(2)
    v[6:8].fill_(6)
    # The second row's logical tail is beyond the table. The third row can
    # still see its selected block even though its inclusive position is INT64_MAX.
    positions = torch.tensor(
        [1, (1 << 34) + 1, (1 << 63) - 1, -(1 << 63)],
        device=q.device,
        dtype=torch.int64,
    )
    result = cute_dsl_qsa_byte_union_prefill(
        q,
        k,
        v,
        i32([[-1], [-1], [0], [0]]),
        positions,
        i32([[1]]),
        i32([0, 4]),
        extend_lens=(4,),
        page_size=4,
        scale=1 / 16,
        enable_pdl=False,
    )
    expected = torch.tensor([2, 0, 4, 0], dtype=q.dtype, device=q.device)
    torch.testing.assert_close(
        result, expected[:, None, None].expand_as(q), rtol=0, atol=0
    )


def test_byte_union_prefill_writes_both_kv_heads_past_65535_ctas():
    # One extra query starts group 32768, bringing the two-head launch to 65536 CTAs.
    rows = 32767 * 6 + 1
    q = torch.zeros((rows, 24, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((12, 2, 256), device=q.device, dtype=torch.float8_e4m3fn)
    v = torch.zeros_like(k)
    for head in range(2):
        v[4:8, head].fill_(1 + 4 * head)
        v[8:12, head].fill_(3 + 4 * head)
    blocks = torch.zeros((rows, 1), device=q.device, dtype=torch.int32)
    blocks[-3:].fill_(-1)
    positions = torch.arange(rows, device=q.device, dtype=torch.int32)
    pages = torch.zeros((1, (rows + 3) // 4), device=q.device, dtype=torch.int32)
    pages[0, 0], pages[0, -1] = 1, 2
    out = cute_dsl_qsa_byte_union_prefill(
        q,
        k,
        v,
        blocks,
        positions,
        pages,
        i32([0, rows]),
        extend_lens=(rows,),
        page_size=4,
        scale=1 / 16,
        enable_pdl=False,
        out=q,
    )
    # The last three queries attend only to their private tail on the second page.
    for head in range(2):
        values = out[:, head * 12, 0]
        assert (values[:-3] == 1 + 4 * head).all().item()
        assert (values[-3:] == 3 + 4 * head).all().item()


def test_byte_union_rejects_kv_on_another_device():
    q = torch.zeros((1, 24, 256), device="cuda", dtype=torch.bfloat16)
    kv = torch.empty((8, 2, 256), device=q.device, dtype=torch.float8_e4m3fn)
    cpu_kv = torch.empty_like(kv, device="cpu")
    args = (i32([[0]]), i32([3]), i32([[1]]), i32([0, 1]))
    for k, v in ((cpu_kv, kv), (kv, cpu_kv)):
        with pytest.raises(ValueError, match="same CUDA device as q"):
            cute_dsl_qsa_byte_union_prefill(
                q,
                k,
                v,
                *args,
                extend_lens=(1,),
                page_size=4,
                scale=1.0,
                enable_pdl=False,
            )


def test_byte_union_runs_on_query_device_when_another_device_is_current():
    if torch.cuda.device_count() < 2:
        pytest.skip("requires a second CUDA device")
    target = torch.cuda.current_device()
    other = next(index for index in range(torch.cuda.device_count()) if index != target)
    q = torch.zeros((1, 24, 256), device=target, dtype=torch.bfloat16)
    k = torch.zeros((8, 2, 256), device=target, dtype=torch.float8_e4m3fn)
    v = torch.zeros_like(k)
    v[4:8].fill_(3)
    args = (i32([[0]]), i32([3]), i32([[1]]), i32([0, 1]))
    with torch.cuda.device(other):
        out = cute_dsl_qsa_byte_union_prefill(
            q, k, v, *args, extend_lens=(1,), page_size=4, scale=1.0, enable_pdl=False
        )
        assert torch.cuda.current_device() == other
        assert out.device == q.device
        torch.testing.assert_close(out, torch.full_like(q, 3), rtol=0, atol=0)


def test_byte_union_gather_ring_replay():
    # Move the end of the stream across the prefetch depth and ring wrap.
    # Every D half and operand has distinct data. Page zero poisons stray reads.
    rows, page = 6, 128
    pages = [4, 3, 7, 2, 5, 1, 6]
    rng = torch.Generator(device="cuda").manual_seed(91)
    q = torch.randn((rows, 16, 256), device="cuda", dtype=torch.bfloat16, generator=rng)
    k, v = (
        torch.randn(((len(pages) + 1) * page, 2, 256), device="cuda", generator=rng).to(
            torch.float8_e4m3fn
        )
        for _ in range(2)
    )
    for operand in (k, v):
        operand[:page].view(torch.uint8).fill_(0x7F)
    blocks = i32([[-1] * 512] * rows)
    pos = i32([page * len(pages) - 1] * rows)
    table, cu = i32([pages]), i32([0, rows])
    out = torch.empty_like(q)

    def run():
        return cute_dsl_qsa_byte_union_prefill(
            q,
            k,
            v,
            blocks,
            pos,
            table,
            cu,
            extend_lens=(rows,),
            page_size=page,
            scale=1 / 16,
            enable_pdl=True,
            out=out,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with assert_no_cute_compile(), torch.cuda.graph(graph):
        run()
    for tile_count in (1, 2, 3, 7, 0, 4):
        count = tile_count * (page // 4)
        chosen = list(range(count)) * 2
        blocks.copy_(i32([chosen + [-1] * (512 - len(chosen))] * rows))
        graph.replay()
        slots = [p * page + i for p in pages[:tile_count] for i in range(page)]
        torch.testing.assert_close(
            out.double(), oracle(q, k, v, [slots] * rows), atol=0.012, rtol=0.02
        )
