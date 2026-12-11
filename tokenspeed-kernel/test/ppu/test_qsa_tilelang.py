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

"""Physical-slot semantics and graph replay for PPU TileLang QSA."""

from functools import partial

import pytest
import torch
from tokenspeed_kernel.ops.attention.qsa import qsa_sparse_attention
from tokenspeed_kernel.platform import current_platform

if current_platform().is_ppu:
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.common import is_available

pytestmark = pytest.mark.skipif(
    not current_platform().is_ppu or not is_available(), reason="requires PPU TileLang"
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_physical_slots_live_graph(dtype):
    q = torch.zeros((9, 24, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((64, 2, 256), device="cuda", dtype=dtype)
    v = torch.zeros_like(k)
    k[0].fill_(float("nan"))
    v[0].fill_(float("nan"))
    v[7].fill_(3)
    v[9].fill_(6)
    slots = torch.full((9, 19), -1, device="cuda", dtype=torch.int64)
    rows = torch.tensor(
        [[7, 7, 9, 0, 2**32 + 9], [7, 9, 9, -(2**32) + 7, -1]], device="cuda"
    )
    slots[1:3, :5].copy_(rows)

    def forward():
        return qsa_sparse_attention(
            q,
            k,
            v,
            slots,
            scale=256**-0.5,
            max_seqlen_q=3,
            metadata_capacity_rows=None,
            k_scale=None,
            v_scale=None,
            sparse_metadata=None,
            solution=None,
            override="ppu_tilelang_sparse_qsa",
        )

    reference = torch.zeros_like(q)
    reference[1].fill_(4)
    reference[2].fill_(5)
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        out = forward()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=consumer):
            captured = forward()
    torch.cuda.current_stream().wait_stream(consumer)
    torch.testing.assert_close(out, reference, atol=0.05, rtol=0.005)
    with torch.cuda.stream(producer):
        slots.fill_(-1)
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        graph.replay()
    torch.cuda.current_stream().wait_stream(consumer)
    torch.testing.assert_close(captured, torch.zeros_like(captured), atol=0, rtol=0)
    producer.wait_stream(consumer)
    with torch.cuda.stream(producer):
        slots[1:3, :5].copy_(rows.flip(0))
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        graph.replay()
    torch.cuda.current_stream().wait_stream(consumer)
    reference[1:3] = reference[1:3].flip(0)
    torch.testing.assert_close(captured, reference, atol=0.05, rtol=0.005)


@pytest.mark.parametrize(
    "rows,q_per_kv,width",
    [(r, h, 193) for r in (8, 128, 129, 256, 512, 513) for h in (8, 12)]
    + [(4, 1, 1), (17, 7, 17), (128, 32, 32), (4096, 8, 32)],
)
def test_fp8_single_query_matches_fp32(rows, q_per_kv, width):
    from tokenspeed_kernel.ops.attention.qsa import select_qsa_sparse_attention_kernel

    # 128/129 rows cross 256 KV head-rows. 512/513 straddle the former
    # prefill cutoff even though each request still has only one query.
    kv_heads, dim, pool = 2, 256, 127
    rng = torch.Generator().manual_seed(287 + rows)

    def fp8(shape):
        return torch.randn(shape, generator=rng).to(torch.float8_e4m3fn)

    q = fp8((rows, kv_heads * q_per_kv, dim))
    k, v = fp8((pool, kv_heads, dim)), fp8((pool, kv_heads, dim))
    k[19].copy_(k[7])  # Equal scores, distinct values: duplicates affect the mean.
    slots = torch.randint(1, pool, (rows, width), generator=rng, dtype=torch.int32)
    if width > 1:
        slots[:, ::13] = 0
        slots[:, 1::19] = pool
    slots[0].fill_(-1)
    slots[1].fill_(-1)
    slots[1, :3] = torch.tensor([7, 7, 19])[:width]
    tensors = (q.cuda(), k.cuda(), v.cuda(), slots.cuda())
    tensors[1][0].fill_(float("nan"))
    tensors[2][0].fill_(float("nan"))
    options = dict(
        scale=dim**-0.5,
        max_seqlen_q=1,
        k_scale=None,
        v_scale=None,
        sparse_metadata=None,
        solution="ppu",
        override=None,
    )
    selected = select_qsa_sparse_attention_kernel(*tensors, **options)
    assert selected.name == "ppu_tilelang_sparse_qsa"
    options["override"] = (
        selected.name
    )  # A compile fallback must not satisfy this oracle.
    options["q_scale"] = 1.0
    output = qsa_sparse_attention(*tensors, metadata_capacity_rows=None, **options)
    assert output.dtype == torch.bfloat16
    actual = output.cpu().float()
    assert torch.count_nonzero(actual[0]) == 0

    # Compute dense QK in FP32 over the small pool, then softmax only the
    # requested slots. Add repeated slots' weights before multiplying by V.
    valid = (slots > 0) & (slots < pool)
    ids = slots.long().clamp(1, pool - 1)[:, None, :].expand(-1, q_per_kv, -1)
    expected = []
    for head, query in enumerate(q.float().split(q_per_kv, dim=1)):
        logits = (query @ k[:, head].float().T) * options["scale"]
        logits = logits.gather(-1, ids).masked_fill(~valid[:, None, :], -torch.inf)
        logits[0].zero_()
        weights = logits.softmax(-1).masked_fill(~valid[:, None, :], 0)
        by_slot = query.new_zeros((rows, q_per_kv, pool)).scatter_add_(-1, ids, weights)
        expected.append(by_slot @ v[:, head].float())
    expected = torch.cat(expected, dim=1)
    # On one tile both PPU kernels round the same probabilities to E4M3.
    # Require exact agreement there, and independently check the full FP32 reference.
    if width <= 32:
        options["override"] = "ppu_flash_attention_qsa_fp8"
        sail = qsa_sparse_attention(*tensors, metadata_capacity_rows=None, **options)
        torch.testing.assert_close(output, sail, rtol=0, atol=0)
    else:
        torch.testing.assert_close(actual, expected, rtol=0.025, atol=0.045)
    assert (actual - expected).square().mean().sqrt().item() < 0.008


@pytest.mark.parametrize(
    "dtype,heads", [(torch.bfloat16, 4), (torch.float8_e4m3fn, 24)]
)
def test_misaligned_contiguous_query(dtype, heads):
    rows, dim = 2, 256
    flat = torch.randn(rows * heads * dim + 1, device="cuda", dtype=torch.bfloat16)
    q = flat.to(dtype)[1:].view(rows, heads, dim)
    assert q.is_contiguous() and q.data_ptr() % 16
    k, v = (
        torch.randn(8, 2, dim, device="cuda", dtype=torch.bfloat16).to(dtype)
        for _ in range(2)
    )
    slots = torch.tensor([[1, 3, 5], [2, 4, 6]], device="cuda", dtype=torch.int32)

    def attend(query):
        return qsa_sparse_attention(
            query,
            k,
            v,
            slots,
            scale=dim**-0.5,
            q_scale=1.0 if query.dtype == torch.float8_e4m3fn else None,
            max_seqlen_q=1,
            metadata_capacity_rows=None,
            k_scale=None,
            v_scale=None,
            sparse_metadata=None,
            solution=None,
            override="ppu_tilelang_sparse_qsa",
        )

    torch.testing.assert_close(attend(q), attend(q.clone()), atol=0, rtol=0)


@pytest.mark.parametrize("pool", [1 << 26, 1 << 27, (1 << 31) - 1])
def test_union_large_physical_addresses(pool):
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.prepare_indices import (
        prepare_slots,
    )

    # The fifth row sets bit 31 in a packed entry. The highest legal slot is
    # also a valid candidate, even when other rows include the same slot.
    end = pool - 1
    inp = torch.tensor(
        [
            [7, 7, (1 << 27) + 7, end],
            [7, 9, 9, end],
            [-1, 0, pool, 8],
            [end, 8, -1, 0],
            [end, 8, end, 7],
            *([[-1] * 4] * 10),
            [7, (1 << 27) + 7, end, end],
        ],
        device="cuda",
        dtype=torch.int32,
    )
    for block_q in (5, 8, 16):
        ids, masks, counts = prepare_slots(inp, pool, block_q, 1)
        for row, raw in enumerate(inp.cpu().tolist()):
            g, r = divmod(row, block_q)
            n = counts[g].item()
            observed = ids[g, :n][(masks[g, :n].int() & (1 << r)) != 0]
            assert sorted(observed.cpu().tolist()) == sorted(
                i for i in raw if 0 < i < pool
            )


def test_sdk_handles_scaled_and_strided_cache():
    from tokenspeed_kernel.ops.attention.qsa import select_qsa_sparse_attention_kernel

    q = torch.zeros((8, 24, 256), device="cuda", dtype=torch.bfloat16)
    k = q.new_zeros((256, 2, 256), dtype=torch.float8_e4m3fn)
    v = k.clone()
    ids = torch.ones(8, 2051, dtype=torch.int32, device=q.device)
    for key, value, ks, vs in ((k, v, 0.5, 2.0), (k[::2], v[::2], 1.0, 1.0)):
        chosen = select_qsa_sparse_attention_kernel(
            q,
            key,
            value,
            ids,
            max_seqlen_q=1,
            k_scale=ks,
            v_scale=vs,
            sparse_metadata=None,
            solution="ppu",
            override=None,
        )
        assert chosen.name == "ppu_flash_attention_qsa_fp8"
        with pytest.raises(ValueError, match="KV or slot layout"):
            select_qsa_sparse_attention_kernel(
                q,
                key,
                value,
                ids,
                max_seqlen_q=1,
                k_scale=ks,
                v_scale=vs,
                sparse_metadata=None,
                solution=None,
                override="ppu_tilelang_sparse_qsa",
            )


@pytest.mark.parametrize(
    "dtype,query_width,expected",
    [
        (torch.float8_e4m3fn, 1, "ppu_tilelang_sparse_qsa"),
        (torch.float8_e4m3fn, None, "ppu_flash_attention_qsa_fp8"),
        (torch.float8_e4m3fn, 4, "ppu_flash_attention_qsa_fp8"),
        (torch.bfloat16, 1, "ppu_flash_attention_qsa_bf16"),
    ],
)
def test_default_with_physical_slots_only(dtype, query_width, expected):
    from tokenspeed_kernel.ops.attention.qsa import select_qsa_sparse_attention_kernel

    q = torch.empty((8, 24, 256), device="cuda", dtype=torch.bfloat16)
    k = q.new_empty((64, 2, 256), dtype=dtype)
    slots = q.new_empty((8, 2051), dtype=torch.int32)
    selected = select_qsa_sparse_attention_kernel(
        q,
        k,
        k,
        slots,
        max_seqlen_q=query_width,
        k_scale=None,
        v_scale=None,
        sparse_metadata=None,
        solution=None,
        override=None,
    )
    assert selected.name == expected


@pytest.mark.parametrize("page_size", [16, 6])
def test_prefill_logical_blocks_with_permuted_pages(monkeypatch, page_size):
    from tokenspeed_kernel.ops.attention.qsa.metadata import (
        QSASparseMetadata,
        QSAWorkspace,
    )
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang import prepare_indices

    block_size, nrows, split = 4, 525, 258
    positions = torch.cat([torch.arange(7, split + 7), torch.arange(nrows - split)])
    owners = torch.arange(nrows).ge(split).long()
    pages_per_request = (positions.max().item() + page_size) // page_size
    table = torch.arange(1, pages_per_request + 1).repeat(2, 1)
    table[0] = table[0].roll(3)
    table[1] = table[1].flip(0)
    table[1, 0] = 0
    # Include all causal tail lengths, empty rows, and different logical pages
    # referring to the same physical cache across the request boundary.
    complete = (positions + 1) // block_size
    blocks = torch.stack(
        (torch.where(complete > 0, complete - 1, -1), torch.where(complete > 1, 0, -1)),
        dim=1,
    )
    members = (blocks[:, :, None] * block_size + torch.arange(block_size)).flatten(1)
    tail = complete[:, None] * block_size + torch.arange(block_size - 1)
    logical = torch.cat(
        (members, torch.where(tail <= positions[:, None], tail, -1)), dim=1
    )
    p = table[owners[:, None], logical.clamp_min(0) // page_size]
    physical = torch.where(
        (logical >= 0) & (p > 0), p * page_size + logical % page_size, -1
    )
    ids = physical.int().cuda()
    md = QSASparseMetadata(
        blocks.int().T.contiguous().T.cuda(),
        table.int().cuda(),
        owners.int().cuda(),
        positions.int().cuda(),
        (0, split, nrows),
        page_size,
        block_size,
        QSAWorkspace(),
        torch.tensor([split + 7, nrows - split], device="cuda", dtype=torch.int32),
    )
    q = torch.zeros((nrows, 24, 256), device="cuda", dtype=torch.float8_e4m3fn)
    pool = (table.max().item() + 1) * page_size
    k = q.new_zeros((pool, 2, 256))
    values = (torch.arange(pool) % 5).float()
    v = (
        values[:, None, None]
        .expand(k.shape)
        .contiguous()
        .to(device="cuda", dtype=k.dtype)
    )
    calls = []
    original = prepare_indices._build_block_union

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(prepare_indices, "_build_block_union", counted)
    attend = partial(
        qsa_sparse_attention,
        q,
        k,
        v,
        ids,
        scale=256**-0.5,
        max_seqlen_q=None,
        metadata_capacity_rows=None,
        q_scale=1.0,
        k_scale=1.0,
        v_scale=1.0,
        sparse_metadata=md,
        solution=None,
        override="ppu_tilelang_sparse_qsa",
    )
    result = attend()
    assert len(calls) == int(page_size % block_size == 0)
    valid = physical > 0
    expected = (values[physical.clamp_min(0)] * valid).sum(1) / valid.sum(1).clamp_min(
        1
    )
    torch.testing.assert_close(
        result.cpu().float(),
        expected[:, None, None].expand_as(result),
        atol=0.018,
        rtol=0,
    )
    # All V features are identical. Repeated launches expose cross-warp
    # overwrite of a group's slot addresses by its visibility mask.
    samples = torch.stack([attend()[:, :, 0].clone() for _ in range(64)]).cpu().float()
    torch.testing.assert_close(
        samples, expected[None, :, None].expand_as(samples), atol=0.018, rtol=0
    )


@pytest.mark.parametrize("block_size", [3, 4])
def test_grouped_slots_preserve_each_query_multiset(block_size):
    from types import SimpleNamespace

    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.prepare_indices import (
        prepare_slots,
    )

    group, budget, rows = 3, 5, 5
    pool = 8 * block_size
    # Repeated physical blocks within one row, shared across rows, plus a
    # partially valid block and causal tail. The final query is empty.
    blocks = torch.tensor(
        [
            [1, 1, 2, 3, -1],
            [3, 2, 3, 2, 1],
            [2, 2, 2, 1, 1],
            [1, 7, 1, 3, 2],
            [-1, -1, -1, -1, -1],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    members = torch.arange(block_size, device="cuda", dtype=torch.int32)
    complete = (blocks[..., None] * block_size + members).flatten(1)
    tails = torch.full((rows, block_size - 1), -1, device="cuda", dtype=torch.int32)
    tails[0, 0] = block_size
    slots = torch.cat((complete, tails), dim=1)
    slots[0, 1] = -1
    slots[1, 1] = pool
    slots[2, 2] = 0
    metadata = SimpleNamespace(
        selected_blocks=blocks,
        query_positions=torch.full((rows,), pool - 1, device="cuda", dtype=torch.int32),
        token_to_request=torch.zeros(rows, device="cuda", dtype=torch.int32),
        block_table=torch.arange(4, device="cuda", dtype=torch.int32).unsqueeze(0),
        page_size=block_size * 2,
        block_size=block_size,
    )
    result, masks, counts = prepare_slots(slots, pool, group, 1, metadata)
    for row in range(rows):
        tile, bit = divmod(row, group)
        count = int(counts[tile])
        selected = result[tile, :count][(masks[tile, :count].int() & (1 << bit)) != 0]
        expected = slots[row][(slots[row] > 0) & (slots[row] < pool)]
        torch.testing.assert_close(selected.sort().values, expected.sort().values)
    assert slots.shape[1] == budget * block_size + block_size - 1


@pytest.mark.parametrize(
    "heads, kv_heads, expected",
    [(16, 2, "ppu_tilelang_sparse_qsa"), (24, 2, "ppu_flash_attention_qsa_fp8")],
)
def test_ragged_prefill_provider_with_groupable_slots(heads, kv_heads, expected):
    from tokenspeed_kernel.ops.attention.qsa import select_qsa_sparse_attention_kernel
    from tokenspeed_kernel.ops.attention.qsa.metadata import (
        QSASparseMetadata,
        QSAWorkspace,
    )

    rows, block_size, topk = 1024, 4, 512
    q = torch.empty((rows, heads, 256), device="cuda", dtype=torch.bfloat16)
    k = q.new_empty((256, kv_heads, 256), dtype=torch.float8_e4m3fn)
    slots = q.new_empty((rows, topk * block_size + block_size - 1), dtype=torch.int32)
    positions = torch.arange(rows, device=q.device, dtype=torch.int32)
    md = QSASparseMetadata(
        slots[:, :topk],
        slots[:1, :16],
        torch.zeros_like(positions),
        positions,
        (0, rows),
        64,
        block_size,
        QSAWorkspace(),
        positions[-1:],
    )
    kernel = select_qsa_sparse_attention_kernel(
        q,
        k,
        k,
        slots,
        max_seqlen_q=None,
        k_scale=1.0,
        v_scale=1.0,
        sparse_metadata=md,
        solution=None,
        override=None,
    )
    assert kernel.name == expected


def test_only_automatic_prelaunch_compile_errors_use_sail(monkeypatch):
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang import attention_kernel, op

    q = torch.zeros((1, 8, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((64, 1, 256), device="cuda", dtype=torch.float8_e4m3fn)
    v = torch.ones_like(k)
    slots = torch.tensor([[2, 3, 4]], device=q.device, dtype=torch.int32)
    args = dict(
        max_seqlen_q=1,
        metadata_capacity_rows=None,
        scale=0.0625,
        k_scale=None,
        v_scale=None,
        solution="ppu",
        sparse_metadata=None,
    )

    def fail_compile(*args, **kwargs):
        raise RuntimeError("injected compile failure")

    def fail_launch(*args, **kwargs):
        raise RuntimeError("injected launch failure")

    try:
        op._cached_build.cache_clear()
        monkeypatch.setattr(attention_kernel, "sparse_qsa_attention", fail_compile)
        out = qsa_sparse_attention(q, k, v, slots, override=None, **args)
        torch.testing.assert_close(out, torch.ones_like(out))
        with pytest.raises(op.TileLangCompileError, match="injected compile failure"):
            qsa_sparse_attention(
                q, k, v, slots, override="ppu_tilelang_sparse_qsa", **args
            )
        op._cached_build.cache_clear()
        monkeypatch.setattr(
            attention_kernel, "sparse_qsa_attention", lambda *a, **kw: fail_launch
        )
        with pytest.raises(RuntimeError, match="injected launch failure"):
            qsa_sparse_attention(q, k, v, slots, override=None, **args)
    finally:
        op._cached_build.cache_clear()


@pytest.mark.parametrize("logical", [False, True], ids=["indices", "block_union"])
def test_prepare_build_fallback_and_execution_errors(monkeypatch, logical):
    from tilelang.jit.exceptions import EagerJITBuildError
    from tokenspeed_kernel.ops.attention.qsa.metadata import (
        QSASparseMetadata,
        QSAWorkspace,
    )
    from tokenspeed_kernel.ops.attention.qsa.ppu import ppu_tilelang_sparse_qsa
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang import op, prepare_indices

    # With 66 query rows verify processes two rows per tile.
    rows = 66
    q = torch.zeros((rows, 8, 256), device="cuda", dtype=torch.bfloat16)
    k = q.new_zeros((64, 1, 256), dtype=torch.float8_e4m3fn)
    v = torch.ones_like(k)
    slots = torch.tensor([2, 3, -1], device=q.device, dtype=torch.int32).repeat(rows, 1)
    metadata = None
    if logical:
        metadata = QSASparseMetadata(
            torch.zeros_like(slots[:, :1]),
            torch.ones_like(slots[: rows // 2, :2]),
            torch.arange(rows, device=q.device, dtype=torch.int32) // 2,
            torch.arange(rows, device=q.device, dtype=torch.int32) % 2 + 1,
            tuple(range(0, rows + 1, 2)),
            2,
            2,
            QSAWorkspace(),
            torch.full_like(slots[: rows // 2, 0], 3),
        )
        slots[1::2, 2] = 2

    def forward(allow_fallback):
        return ppu_tilelang_sparse_qsa(
            q,
            k,
            v,
            slots,
            scale=256**-0.5,
            max_seqlen_q=2,
            metadata_capacity_rows=None,
            k_scale=None,
            v_scale=None,
            sparse_metadata=metadata,
            allow_compile_fallback=allow_fallback,
        )

    factory = "_prepare_block_union" if logical else "_prepare_indices_kernel"
    attempts = 0

    def fail_build(*args):
        nonlocal attempts
        attempts += 1
        raise EagerJITBuildError("prepare build failed")

    def fail_launch(*args):
        raise RuntimeError("prepare launch failed")

    def out_of_memory(*args):
        raise torch.cuda.OutOfMemoryError("prepare out of memory")

    try:
        op._cached_build.cache_clear()
        monkeypatch.setattr(prepare_indices, factory, fail_build)
        torch.testing.assert_close(forward(True), torch.ones_like(q))
        with pytest.raises(op.TileLangCompileError, match="prepare build failed"):
            forward(False)
        assert attempts == 1

        op._cached_build.cache_clear()
        monkeypatch.setattr(prepare_indices, factory, out_of_memory)
        with pytest.raises(torch.cuda.OutOfMemoryError, match="prepare out of memory"):
            forward(True)
        # A transient OOM must not poison this specialization.
        monkeypatch.setattr(prepare_indices, factory, lambda *args: fail_launch)
        with pytest.raises(RuntimeError, match="prepare launch failed"):
            forward(True)
    finally:
        op._cached_build.cache_clear()
