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

"""Slot semantics, warmup, graph replay and fallback for PPU TileLang QSA."""

from functools import partial

import pytest
import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.ops.attention.qsa import (
    qsa_sparse_attention,
    select_qsa_sparse_attention_kernel,
)
from tokenspeed_kernel.ops.attention.qsa.metadata import QSASparseMetadata, QSAWorkspace
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.registry import KernelRegistry

if current_platform().is_ppu:
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.common import is_available

pytestmark = pytest.mark.skipif(
    not current_platform().is_ppu or not is_available(), reason="requires PPU TileLang"
)


_TILELANG = "ppu_tilelang_sparse_qsa"
_HAS_FLASH = has_optional_package("flash_attn_interface")
_sparse = partial(
    qsa_sparse_attention,
    scale=256**-0.5,
    metadata_capacity_rows=None,
    k_scale=None,
    v_scale=None,
    sparse_metadata=None,
    solution=None,
    override=_TILELANG,
)
_select = partial(
    select_qsa_sparse_attention_kernel,
    k_scale=None,
    v_scale=None,
    sparse_metadata=None,
    solution=None,
    override=None,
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

    forward = partial(_sparse, q, k, v, slots, max_seqlen_q=3)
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

    def replay(reverse):
        producer.wait_stream(consumer)
        with torch.cuda.stream(producer):
            slots.fill_(-1)
            if reverse:
                slots[1:3, :5].copy_(rows.flip(0))
        consumer.wait_stream(producer)
        with torch.cuda.stream(consumer):
            graph.replay()
        torch.cuda.current_stream().wait_stream(consumer)

    replay(reverse=False)
    torch.testing.assert_close(captured, torch.zeros_like(captured), atol=0, rtol=0)
    replay(reverse=True)
    reference[1:3] = reference[1:3].flip(0)
    torch.testing.assert_close(captured, reference, atol=0.05, rtol=0.005)


@pytest.mark.parametrize(
    "rows,q_per_kv,width",
    [(8, 8, 193), (128, 12, 193), (129, 12, 193), (512, 8, 193), (513, 8, 193)]
    + [(4, 1, 1), (17, 7, 17), (128, 32, 32), (4096, 8, 32)],
)
def test_fp8_single_query_matches_fp32(rows, q_per_kv, width):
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
    slots[:2].fill_(-1)
    slots[1, :3] = torch.tensor([7, 7, 19])[:width]
    tensors = (q.cuda(), k.cuda(), v.cuda(), slots.cuda())
    tensors[1][0].fill_(float("nan"))
    tensors[2][0].fill_(float("nan"))
    selected = _select(*tensors, scale=dim**-0.5, max_seqlen_q=1, solution="ppu")
    assert selected.name == _TILELANG
    # Force the selected backend so compile fallback cannot satisfy the oracle.
    run = partial(_sparse, *tensors, max_seqlen_q=1, solution="ppu", q_scale=1.0)
    output = run()
    assert output.dtype == torch.bfloat16
    actual = output.cpu().float()
    assert torch.count_nonzero(actual[0]) == 0

    # Compute dense QK in FP32 over the small pool, then softmax only the
    # requested slots. Add repeated slots' weights before multiplying by V.
    valid = (slots > 0) & (slots < pool)
    ids = slots.long().clamp(1, pool - 1)[:, None, :].expand(-1, q_per_kv, -1)
    expected = []
    for head, query in enumerate(q.float().split(q_per_kv, dim=1)):
        logits = (query @ k[:, head].float().T) * dim**-0.5
        logits = logits.gather(-1, ids).masked_fill(~valid[:, None, :], -torch.inf)
        logits[0].zero_()
        weights = logits.softmax(-1).masked_fill(~valid[:, None, :], 0)
        by_slot = query.new_zeros((rows, q_per_kv, pool)).scatter_add_(-1, ids, weights)
        expected.append(by_slot @ v[:, head].float())
    expected = torch.cat(expected, dim=1)
    # On one tile both PPU kernels round the same probabilities to E4M3.
    # Require exact agreement there, and independently check the full FP32 reference.
    if width <= 32 and _HAS_FLASH:
        sail = run(override="ppu_flash_attention_qsa_fp8")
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
        q_scale = 1.0 if query.dtype == torch.float8_e4m3fn else None
        return _sparse(query, k, v, slots, max_seqlen_q=1, q_scale=q_scale)

    torch.testing.assert_close(attend(q), attend(q.clone()), atol=0, rtol=0)


def _check_slot_multiset(slots, pool, group, metadata=None):
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.prepare_indices import (
        prepare_slots,
    )

    ids, masks, counts = prepare_slots(slots, pool, group, 1, metadata)
    for row, raw in enumerate(slots.cpu().tolist()):
        tile, bit = divmod(row, group)
        count = int(counts[tile])
        visible = (masks[tile, :count].int() & (1 << bit)) != 0
        observed = ids[tile, :count][visible].tolist()
        assert sorted(observed) == sorted(i for i in raw if 0 < i < pool)


@pytest.mark.parametrize("pool", [1 << 26, 1 << 27, (1 << 31) - 1])
def test_union_large_physical_addresses(pool):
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
        _check_slot_multiset(inp, pool, block_q)


@pytest.mark.parametrize(
    "dtype,query_width,stride,scales,expected",
    [
        (torch.float8_e4m3fn, 1, 1, (None, None), "ppu_tilelang_sparse_qsa"),
        (torch.float8_e4m3fn, None, 1, (None, None), "ppu_flash_attention_qsa_fp8"),
        (torch.float8_e4m3fn, 4, 1, (None, None), "ppu_flash_attention_qsa_fp8"),
        (torch.bfloat16, 1, 1, (None, None), "ppu_flash_attention_qsa_bf16"),
        (torch.float8_e4m3fn, 1, 1, (0.5, 2.0), "ppu_flash_attention_qsa_fp8"),
        (torch.float8_e4m3fn, 1, 2, (1.0, 1.0), "ppu_flash_attention_qsa_fp8"),
    ],
)
def test_physical_slot_dispatch(dtype, query_width, stride, scales, expected):
    if expected != _TILELANG and not _HAS_FLASH:
        pytest.skip("requires SAIL FlashAttention")

    q = torch.empty((8, 24, 256), device="cuda", dtype=torch.bfloat16)
    k = q.new_empty((256, 2, 256), dtype=dtype)
    select = partial(
        _select,
        q,
        k[::stride],
        k[::stride],
        q.new_empty((8, 2051), dtype=torch.int32),
        max_seqlen_q=query_width,
        k_scale=scales[0],
        v_scale=scales[1],
    )
    unsupported = stride != 1 or scales[0] not in (None, 1.0)
    assert select(solution="ppu" if unsupported else None).name == expected
    if unsupported:
        with pytest.raises(ValueError, match="KV or slot layout"):
            select(override=_TILELANG)


@pytest.mark.parametrize("page_size", [16, 6])
def test_prefill_logical_blocks_with_permuted_pages(page_size):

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
    attend = partial(
        _sparse,
        q,
        k,
        v,
        ids,
        max_seqlen_q=None,
        q_scale=1.0,
        k_scale=1.0,
        v_scale=1.0,
        sparse_metadata=md,
    )
    result = attend()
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
    group, rows = 3, 5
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
    metadata = QSASparseMetadata(
        blocks,
        torch.arange(4, device="cuda", dtype=torch.int32).unsqueeze(0),
        blocks.new_zeros((rows,)),
        blocks.new_full((rows,), pool - 1),
        (0, rows),
        block_size * 2,
        block_size,
        QSAWorkspace(),
        blocks.new_full((1,), pool),
    )
    _check_slot_multiset(slots, pool, group, metadata)


@pytest.mark.parametrize(
    "heads, kv_heads, expected",
    [(16, 2, "ppu_tilelang_sparse_qsa"), (24, 2, "ppu_flash_attention_qsa_fp8")],
)
def test_ragged_prefill_provider_with_groupable_slots(heads, kv_heads, expected):
    if expected != _TILELANG and not _HAS_FLASH:
        pytest.skip("requires SAIL FlashAttention")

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
    kernel = _select(
        q,
        k,
        k,
        slots,
        max_seqlen_q=None,
        k_scale=1.0,
        v_scale=1.0,
        sparse_metadata=md,
    )
    assert kernel.name == expected


@pytest.mark.parametrize("stage", ["attention", "indices", "block_union"])
def test_only_prelaunch_compile_errors_use_sail(monkeypatch, stage):
    from tilelang.jit.exceptions import EagerJITBuildError
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang import (
        attention_kernel,
        op,
        prepare_indices,
    )

    # A single row uses the public decode path. At 66 rows the prepare
    # kernel processes pairs, either from physical slots or logical blocks.
    rows = 1 if stage == "attention" else 66
    q = torch.zeros((rows, 8, 256), device="cuda", dtype=torch.bfloat16)
    k = q.new_zeros((64, 1, 256), dtype=torch.float8_e4m3fn)
    v = torch.ones_like(k)
    slots = torch.tensor([[2, 3, -1]], device=q.device, dtype=torch.int32).repeat(
        rows, 1
    )
    inputs = q, k, v, slots
    if stage == "attention":
        module, factory = attention_kernel, "sparse_qsa_attention"
        build_error = RuntimeError
        slots[0, 2] = 4

        def forward(allow_fallback):
            return _sparse(
                *inputs,
                max_seqlen_q=1,
                solution="ppu",
                override=None if allow_fallback else _TILELANG,
            )

    else:
        module = prepare_indices
        build_error = EagerJITBuildError
        factory = "_prepare_indices_kernel"
        metadata = None
        if stage == "block_union":
            factory = "_prepare_block_union"
            index = torch.arange(rows, device=q.device, dtype=torch.int32)
            metadata = QSASparseMetadata(
                slots.new_zeros((rows, 1)),
                slots.new_ones((rows // 2, 2)),
                index // 2,
                index % 2 + 1,
                tuple(range(0, rows + 1, 2)),
                2,
                2,
                QSAWorkspace(),
                slots.new_full((rows // 2,), 3),
            )
            slots[1::2, 2] = 2
        # Force the prepare path even when automatic dispatch prefers FA3.
        launch = KernelRegistry.get().get_impl(_TILELANG)

        def forward(allow_fallback):
            return launch(
                *inputs,
                scale=256**-0.5,
                max_seqlen_q=2,
                metadata_capacity_rows=None,
                k_scale=None,
                v_scale=None,
                sparse_metadata=metadata,
                allow_compile_fallback=allow_fallback,
            )

    attempts = 0

    def fail_build(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        raise build_error("injected build failure")

    def fail_launch(*args, **kwargs):
        raise RuntimeError("injected launch failure")

    def out_of_memory(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("injected OOM")

    try:
        op._cached_build.cache_clear()
        monkeypatch.setattr(module, factory, fail_build)
        if _HAS_FLASH:
            torch.testing.assert_close(forward(True), torch.ones_like(q))
        else:
            with pytest.raises(op.TileLangCompileError, match="injected build failure"):
                forward(True)
        with pytest.raises(op.TileLangCompileError, match="injected build failure"):
            forward(False)
        assert attempts == 1

        op._cached_build.cache_clear()
        monkeypatch.setattr(module, factory, out_of_memory)
        with pytest.raises(torch.cuda.OutOfMemoryError, match="injected OOM"):
            forward(True)
        # A transient OOM must not poison this specialization.
        monkeypatch.setattr(module, factory, lambda *a, **kw: fail_launch)
        with pytest.raises(RuntimeError, match="injected launch failure"):
            forward(True)
    finally:
        op._cached_build.cache_clear()


@pytest.mark.parametrize(
    "query_width,override", [(1, None), (3, "ppu_tilelang_sparse_qsa"), (4, None)]
)
def test_max_decode_batch_warms_reachable_tilelang_variants(
    query_width, override, monkeypatch
):
    from tilelang import tvm
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang import heuristics, op

    batches = 256
    rows = batches * query_width
    q = torch.zeros((rows, 16, 256), dtype=torch.bfloat16, device="cuda")
    k = q.new_zeros((64, 2, 256), dtype=torch.float8_e4m3fn)
    v = torch.ones_like(k)
    slots = q.new_full((rows, 2051), -1, dtype=torch.int32)
    slots[:, :4] = torch.arange(8, 12, device=q.device)
    index = torch.arange(rows, device=q.device, dtype=torch.int32)
    positions, owners = index % query_width + 3, index // query_width
    table = slots.new_ones((batches, 1))
    selected_blocks = slots.new_full((rows, 512), -1)
    selected_blocks[:, 0] = 0
    tail = torch.arange(4, 7, device=q.device)
    slots[:, -3:] = torch.where(tail <= positions[:, None], tail + 8, -1)
    lengths = slots.new_full((batches,), query_width + 3)
    workspace = QSAWorkspace()

    def run(batch):
        n = batch * query_width
        metadata = QSASparseMetadata(
            selected_blocks=selected_blocks[:n],
            block_table=table[:batch],
            token_to_request=owners[:n],
            query_positions=positions[:n],
            query_start_loc=tuple(range(0, n + 1, query_width)),
            page_size=8,
            block_size=4,
            workspace=workspace,
            seq_lens=lengths[:batch],
        )
        return _sparse(
            q[:n],
            k,
            v,
            slots[:n],
            max_seqlen_q=query_width,
            k_scale=1.0,
            v_scale=1.0,
            metadata_capacity_rows=rows,
            override=override,
            sparse_metadata=metadata,
        )

    launched = []
    attention = op.attention

    def track_launch(q, k, v, slots, **kwargs):
        result = attention(q, k, v, slots, **kwargs)
        config = heuristics.get_optimal_configs(
            q.shape[1],
            k.shape[1],
            q.shape[0],
            k.dtype,
            queries_per_req=kwargs["queries_per_req"],
            slot_width=slots.shape[1],
        )
        launched.append(config)
        return result

    monkeypatch.setattr(op, "attention", track_launch)
    op._cached_build.cache_clear()
    op._launched.clear()
    with kernel_warmup(enabled=True, decode_bounds=(batches, k.shape[0])):
        run(batches)
    # At full batch, a tile should reuse one request's keys without
    # pulling a neighbor's selection into the union.
    assert launched[-1].block_q == query_width
    warmed = op._cached_build.cache_info().misses
    assert warmed > 1
    startup_configs = set(launched)
    assert len(startup_configs) > 1

    # Another layer executes its own max-batch forward, but startup must
    # reuse the executables it has already linked on this device.
    warm_launches = len(launched)
    with kernel_warmup(enabled=True, decode_bounds=(batches, k.shape[0])):
        run(batches)
    assert len(launched) == warm_launches + 1

    def forbid_host_link(self, *args, **kwargs):
        pytest.fail("QSA linked a native module after decode startup")

    monkeypatch.setattr(tvm.runtime.Executable, "export_library", forbid_host_link)
    for batch in (1, 8, 16, 32, 64, 128, 255):
        calls = len(launched)
        out = run(batch)
        torch.testing.assert_close(out, torch.ones_like(out), atol=0.01, rtol=0)
        assert len(launched) == calls + 1
        if query_width == 4 and batch in (32, 64):
            assert launched[-1].block_q == (2 if batch == 32 else 4)
        assert launched[-1] in startup_configs
        assert op._cached_build.cache_info().misses == warmed
