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

"""Runtime row counts must not specialize offload kernels."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from utils import is_nvidia

if not is_nvidia():
    pytest.skip("NVIDIA GPU required", allow_module_level=True)

from cutlass import cute  # noqa: E402
from tokenspeed_kernel.ops.kvcache import offload  # noqa: E402


@pytest.mark.parametrize("rid_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("output_dtype", [torch.int32, torch.int64])
def test_dynamic_rows_do_not_compile(rid_dtype, output_dtype):
    host = torch.arange(512 * 16, dtype=torch.int16).reshape(512, 1, 16).pin_memory()
    device = torch.zeros((32 * 40, 1, 16), dtype=torch.int16, device="cuda")
    rids = torch.arange(32, dtype=rid_dtype, device="cuda")
    positions = torch.full((32,), 5, dtype=torch.int32, device="cuda")
    full = rids.to(torch.int64) + 200
    keys = torch.full((32 * 40,), -1, dtype=torch.int64, device="cuda")
    slots = torch.empty_like(full)
    accepted = torch.ones_like(rids)
    accepted_full = torch.empty_like(full)
    seeded = torch.zeros_like(rids)
    lru = torch.empty(32 * 32, device="cuda", dtype=torch.int32)
    order = torch.empty_like(lru)
    free_counts = torch.empty_like(rids)
    miss_counts = torch.empty_like(rids)
    miss_ids = torch.empty(32 * 8, device="cuda", dtype=torch.int64)
    miss_dst = torch.empty_like(miss_ids)
    output = torch.empty(miss_ids.shape, dtype=output_dtype, device="cuda")
    entry_dest = torch.empty_like(miss_ids)
    hash_keys = torch.empty(0, device="cuda", dtype=torch.int64)
    hash_owners = torch.empty(0, device="cuda", dtype=torch.int32)

    def run(n):
        selected = rids[:n]
        offload.current_slots(
            selected,
            positions[:n],
            full[:n],
            keys,
            slots[:n],
            hot=32,
            stride=40,
            queries=1,
            cyclic=0,
        )
        offload.copy_rows(host, device, full[:n], slots[:n], writeback=False)
        offload.accepted_ids(full[:n], accepted[:n], accepted_full[:n], queries=1)
        seeded.zero_()
        history = torch.arange(64, 96, dtype=torch.int64, device="cuda").expand(n, -1)
        hot_rows = selected.to(torch.int64)[:, None] * 40 + torch.arange(
            32, dtype=torch.int64, device="cuda"
        )
        offload.seed_rows(host, device, keys, seeded, selected, history, hot_rows)
        offload.reset_lru(lru, None, hot=32)
        offload.reset_lru(lru, selected, hot=32)
        offload.materialize(
            history[:, :8],
            selected,
            keys,
            slots[:n],
            miss_ids,
            miss_dst,
            output,
            host,
            device,
            lru,
            order,
            free_counts,
            miss_counts,
            entry_dest,
            hash_keys,
            hash_owners,
            hot=32,
            stride=40,
            queries=1,
        )

    for n in (1, 2, 16):
        run(n)
    with patch.object(cute, "compile", wraps=cute.compile) as compile_call:
        for n in (0, 3, 4, 17, 31):
            run(n)
    assert compile_call.call_count == 0
    torch.cuda.synchronize()
    assert torch.equal(accepted_full[:31], full[:31])


@pytest.mark.parametrize("queries", [1, 4, 8, 16])
@pytest.mark.parametrize("graph_mode", [False, True])
def test_hash_large_union_and_replay(queries, graph_mode):
    """Exercise shared/global tables, duplicate tags and padding."""
    h, stride, k, r = 4096, 5124, 2048, 4
    n = queries * k
    ints = lambda count, fill=0, dtype=torch.int32: torch.full(
        (count,), fill, dtype=dtype, device="cuda"
    )
    host = torch.arange(10000 * 17, dtype=torch.uint8).view(10000, 1, 17).pin_memory()
    device = torch.zeros((r * stride, 1, 17), dtype=torch.uint8, device="cuda")
    keys = ints(r * stride, -1, torch.int64)
    rids = torch.tensor([1, 2, 0], device="cuda", dtype=torch.int64)
    selected = (
        ((torch.arange(n, device="cuda", dtype=torch.int32) * 37) % 2048 + 1)
        .repeat(3)
        .view(3 * queries, k)
    )
    current = ints(3 * queries, dtype=torch.int64)
    miss, dst, output, dest = [ints(r * n, dtype=torch.int64) for _ in range(4)]
    lru = torch.arange(h, device="cuda", dtype=torch.int32).repeat(r)
    order, free, count = ints(r * h), ints(r), ints(r)
    table, shared = offload.hash_geometry(queries, k)
    hk = ints(0 if shared else r * table, dtype=torch.int64)
    ho = ints(0 if shared else r * table)

    def step():
        offload.materialize(
            selected,
            rids,
            keys,
            current,
            miss,
            dst,
            output,
            host,
            device,
            lru,
            order,
            free,
            count,
            dest,
            hk,
            ho,
            hot=h,
            stride=stride,
            queries=queries,
        )

    step()
    graph = torch.cuda.CUDAGraph()
    if graph_mode:
        with torch.cuda.graph(graph):
            step()
    for iteration in range(3):
        keys.fill_(-1)
        offload.reset_lru(lru, None, hot=h)
        # Two resident copies must map to the smaller physical slot, even
        # though LRU traversal encounters that copy last.
        keys[stride + 2] = 1
        keys[stride + 19] = 1
        lru.view(r, h)[1] = torch.arange(h - 1, -1, -1, device="cuda")
        device[stride + 2].copy_(host[1], non_blocking=True)
        device[stride + 19].copy_(host[1], non_blocking=True)
        if graph_mode:
            graph.replay()
        else:
            step()
        torch.cuda.synchronize()
        mapped = output[:n].long()
        assert mapped[0] == stride + 2
        assert output[2 * n : 3 * n].eq(-1).all()
        assert count[1].item() == 2048
        assert torch.equal(
            device[output[n : 2 * n].long()].cpu(),
            host[selected.flatten()[n : 2 * n].cpu().long()],
        )
        assert count[0].item() == 2047
        assert keys[:stride].eq(-1).all()
        assert torch.equal(
            device[mapped].cpu(), host[selected.flatten()[:n].cpu().long()]
        )
        canonical = list(dict.fromkeys(selected.flatten()[:n].cpu().tolist()))[1:]
        assert miss[:n][miss[:n] > 0].cpu().tolist() == canonical
        # An all-hit round must preserve both copies, mapping and bytes.
        step()
        assert count[0].item() == 0
        assert torch.equal(output[:n].long(), mapped)


@pytest.mark.parametrize("low_smem", [False, True])
def test_w8_hash_compacted_copy_graph(monkeypatch, low_smem):
    queries, topk, hot, stride, dim = 8, 2048, 8192, 9224, 576
    width = queries * topk
    if low_smem:
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda device: SimpleNamespace(shared_memory_per_block_optin=99 * 1024),
        )
    slots, shared = offload.hash_geometry(queries, topk)
    if low_smem:
        assert (slots, shared) == (32768, False)
    else:
        limit = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).shared_memory_per_block_optin
        assert (slots, shared) == ((24576, True) if limit >= 229568 else (32768, False))

    hits, misses_per_query = 1792, 256
    hit_ids = torch.arange(1, hits + 1, dtype=torch.int64)
    missing_ids = torch.arange(hits + 1, hits + 1 + queries * misses_per_query)
    selected = torch.cat(
        (hit_ids.expand(queries, -1), missing_ids.view(queries, misses_per_query)),
        dim=1,
    )
    topk_rows = selected.T.contiguous().cuda().T
    bits = torch.arange(hits + missing_ids.numel() + 1, dtype=torch.int16)[:, None]
    host = (
        (bits ^ torch.arange(dim, dtype=torch.int16)).view(torch.bfloat16).pin_memory()
    )
    device = torch.zeros((2 * stride, dim), dtype=host.dtype, device="cuda")
    device[stride : stride + hits].copy_(host[1 : hits + 1], non_blocking=True)

    initial_keys = torch.full((2 * stride,), -1, dtype=torch.int64, device="cuda")
    initial_keys[stride : stride + hits] = hit_ids.cuda()
    keys = initial_keys.clone()
    rids = torch.ones(1, dtype=torch.int32, device="cuda")
    current = torch.zeros(queries, dtype=torch.int64, device="cuda")
    miss, dst, dest = [
        torch.empty(width, dtype=torch.int64, device="cuda") for _ in range(3)
    ]
    output = torch.empty(width, dtype=torch.int32, device="cuda")
    lru = torch.arange(hot, dtype=torch.int32, device="cuda").repeat(2)
    order = torch.empty(hot, dtype=torch.int32, device="cuda")
    free, count = torch.empty_like(rids), torch.empty_like(rids)
    table_entries = 0 if shared else slots
    hash_keys = torch.empty(table_entries, dtype=torch.int64, device="cuda")
    hash_owners = torch.empty(table_entries, dtype=torch.int32, device="cuda")

    def step():
        offload.materialize(
            topk_rows,
            rids,
            keys,
            current,
            miss,
            dst,
            output,
            host,
            device,
            lru,
            order,
            free,
            count,
            dest,
            hash_keys,
            hash_owners,
            hot=hot,
            stride=stride,
            queries=queries,
        )

    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    keys.copy_(initial_keys)
    offload.reset_lru(lru, None, hot=hot)
    graph.replay()
    miss_count = missing_ids.numel()
    assert count.item() == miss_count
    assert torch.equal(miss[:miss_count].cpu(), missing_ids)
    assert miss[miss_count:].eq(-1).all()
    assert dst[miss_count:].eq(-1).all()
    assert torch.equal(
        dst[:miss_count], output.view(queries, topk)[:, hits:].flatten().long()
    )
    mapped = output.clone()
    assert torch.equal(
        device[mapped.long()].view(torch.int16).cpu(),
        host[selected.flatten()].view(torch.int16),
    )

    graph.replay()
    assert count.item() == 0
    assert miss.eq(-1).all() and dst.eq(-1).all()
    assert torch.equal(output, mapped)


def test_hash_collisions_and_large_positive_ids():
    """A full collision chain, invalid entries and duplicate high-valued tags."""

    def bucket(key):
        x = ((key ^ (key >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
        x = ((x ^ (x >> 15)) * 0x846CA68B) & 0xFFFFFFFF
        return (x ^ (x >> 16)) & 255

    collide = []
    value = 1
    while len(collide) < 64:
        if bucket(value) == 0:
            collide.append(value)
        value += 1
    h, stride, n, r = 128, 132, 128, 3
    ints = lambda count, fill=0, dtype=torch.int32: torch.full(
        (count,), fill, dtype=dtype, device="cuda"
    )
    host = torch.arange(value * 4, dtype=torch.int32).view(value, 1, 4).pin_memory()
    device = torch.zeros((r * stride, 1, 4), dtype=torch.int32, device="cuda")
    keys = ints(r * stride, -1, torch.int64)
    rids, current = ints(1, 1), ints(1)
    high = (1 << 40) + 2147483646
    keys[stride + 4] = high
    keys[stride + 17] = high
    selected = torch.tensor(
        (collide + [high, 0, -1] + collide[:61]), dtype=torch.int64, device="cuda"
    ).view(1, n)
    miss, dst, output, dest = [ints(n, dtype=torch.int64) for _ in range(4)]
    lru = torch.arange(h, device="cuda", dtype=torch.int32).repeat(r)
    order, free, count = ints(r * h), ints(r), ints(r)
    empty_keys = ints(0, dtype=torch.int64)
    empty_owners = ints(0)
    offload.materialize(
        selected,
        rids,
        keys,
        current,
        miss,
        dst,
        output,
        host,
        device,
        lru,
        order,
        free,
        count,
        dest,
        empty_keys,
        empty_owners,
        hot=h,
        stride=stride,
        queries=1,
    )
    torch.cuda.synchronize()
    assert count[0].item() == 64
    assert output[64].item() == stride + 4
    assert output[65:67].tolist() == [-1, -1]
    assert output[:61].tolist() == output[67:].tolist()
    assert torch.equal(device[output[:64].long()].cpu(), host[collide])
    assert miss[miss > 0].tolist() == collide


@pytest.mark.parametrize("cyclic", [0, 8])
def test_current_and_accepted_keep_int64_history_rows(cyclic):
    rids = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    positions = torch.tensor([31, 32, 40, 41], dtype=torch.int32, device="cuda")
    full = torch.tensor(
        [(1 << 31) + 5, (1 << 32) + 5, (1 << 40) + 5, (1 << 40) + 6],
        dtype=torch.int64,
        device="cuda",
    )
    keys = torch.full((3 * 40,), -1, dtype=torch.int64, device="cuda")
    hot = torch.empty_like(full)
    offload.current_slots(
        rids, positions, full, keys, hot, hot=32, stride=40, queries=2, cyclic=cyclic
    )
    expected_hot = (
        [40 + 32 + 31 % 8, 40 + 32, 80 + 32, 80 + 32 + 1]
        if cyclic
        else [40 + 31, 40 + 32 + 1, 80 + 32, 80 + 32 + 1]
    )
    assert hot.tolist() == expected_hot
    assert torch.equal(keys[hot], full)
    accepted = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    accepted_full = torch.empty_like(full)
    offload.accepted_ids(full, accepted, accepted_full, queries=2)
    assert accepted_full.tolist() == [full[0].item(), -1, *full[2:].tolist()]


def test_seed_locations_keep_int64_history_and_hot_rows():
    # Only the metadata is materialized: both address spaces cross int32 without
    # allocating or touching a multi-billion-row payload.
    page = 1 << 30
    stride = (1 << 30) + 16
    table = torch.tensor([[page]], dtype=torch.int32, device="cuda")
    positions = torch.tensor([3], dtype=torch.int32, device="cuda")
    requests = torch.tensor([3], dtype=torch.int32, device="cuda")
    history, hot = offload.seed_locations(
        table,
        positions,
        requests,
        page_size=8,
        hot=8,
        stride=stride,
        queries=1,
        cyclic=0,
    )
    assert history.tolist() == [[page * 8 + i for i in range(3)] + [-1] * 5]
    assert hot.tolist() == [[3 * stride + i for i in range(3)] + [-1] * 5]


def test_ring_short_circuit_geometry_and_w16_smem(monkeypatch):
    # Level 1 (single table) wins on SM90 W8; Level 2 (ring pre-filter) rescues
    # W16 on SM90 and smaller-SMEM GPUs (e.g. 99 KiB with hot=4096) from global.
    sm90_limit = 227 * 1024
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(shared_memory_per_block_optin=sm90_limit),
    )
    assert offload._hash_plan(8, 2048, hot=8192, reserved=1032) == (24576, True, 0)
    assert offload._hash_plan(16, 2048, hot=8192, reserved=1040) == (16384, True, 2048)

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(shared_memory_per_block_optin=99 * 1024),
    )
    assert offload._hash_plan(8, 2048, hot=4096, reserved=1032) == (6144, True, 2048)
    assert offload._hash_plan(8, 2048, hot=8192, reserved=1032) == (32768, False, 0)
    monkeypatch.undo()

    # Exercise the live ring pre-filter kernel path (W16 on SM90, or skipped if
    # the real GPU has <213,248 B opt-in SMEM).
    queries, topk, hot, reserved, dim = 16, 2048, 8192, 1040, 576
    stride = hot + reserved
    width = queries * topk
    slots, shared, ring_slots = offload._hash_plan(
        queries, topk, hot=hot, reserved=reserved
    )
    if not (shared and ring_slots > 0):
        pytest.skip("GPU opt-in SMEM does not select W16 ring-filtered SMEM path")

    # 1024 ring hits + 768 hot hits + 256 unique misses per query -> 4096 misses
    ring_ids = torch.arange(50001, 50001 + reserved, dtype=torch.int64)
    hot_ids = torch.arange(1, 769, dtype=torch.int64)
    miss_ids_all = torch.arange(10001, 10001 + queries * 256, dtype=torch.int64)
    sel_q = torch.cat(
        (
            ring_ids[:1024].expand(queries, -1),
            hot_ids.expand(queries, -1),
            miss_ids_all.view(queries, 256),
        ),
        dim=1,
    )
    topk_rows = sel_q.cuda()
    max_id = int(ring_ids[-1].item()) + 1
    host = (
        torch.arange(max_id * dim, dtype=torch.int32)
        .remainder(127)
        .to(torch.bfloat16)
        .view(max_id, dim)
        .pin_memory()
    )
    device = torch.zeros((2 * stride, dim), dtype=torch.bfloat16, device="cuda")
    device[stride : stride + 768].copy_(host[hot_ids], non_blocking=True)
    device[stride + hot : stride + stride].copy_(host[ring_ids], non_blocking=True)

    initial_keys = torch.full((2 * stride,), -1, dtype=torch.int64, device="cuda")
    initial_keys[stride : stride + 768] = hot_ids.cuda()
    initial_keys[stride + hot : stride + stride] = ring_ids.cuda()
    # Duplicate tag in reserved must resolve to the smaller physical slot.
    initial_keys[stride + hot + reserved - 1] = ring_ids[0].item()
    keys = initial_keys.clone()
    rids = torch.ones(1, dtype=torch.int32, device="cuda")
    current = torch.zeros(queries, dtype=torch.int64, device="cuda")
    miss, dst, dest = [
        torch.empty(width, dtype=torch.int64, device="cuda") for _ in range(3)
    ]
    output = torch.empty(width, dtype=torch.int32, device="cuda")
    lru = torch.arange(hot, dtype=torch.int32, device="cuda").repeat(2)
    order = torch.empty(hot, dtype=torch.int32, device="cuda")
    free, count = torch.empty_like(rids), torch.empty_like(rids)
    empty_k = torch.empty(0, dtype=torch.int64, device="cuda")
    empty_o = torch.empty(0, dtype=torch.int32, device="cuda")

    def step():
        offload.materialize(
            topk_rows,
            rids,
            keys,
            current,
            miss,
            dst,
            output,
            host,
            device,
            lru,
            order,
            free,
            count,
            dest,
            empty_k,
            empty_o,
            hot=hot,
            stride=stride,
            queries=queries,
        )

    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    keys.copy_(initial_keys)
    offload.reset_lru(lru, None, hot=hot)
    graph.replay()
    torch.cuda.synchronize()
    assert count.item() == miss_ids_all.numel()
    assert torch.equal(miss[: miss_ids_all.numel()].cpu(), miss_ids_all)
    # First entry in each query hits ring slot 0 (smaller duplicate slot).
    out_2d = output.view(queries, topk)
    assert out_2d[:, 0].eq(stride + hot).all()
    assert torch.equal(
        device[output.long()].cpu(),
        host[sel_q.flatten()],
    )
    mapped = output.clone()
    # Second replay is 100% hit.
    graph.replay()
    torch.cuda.synchronize()
    assert count.item() == 0
    assert torch.equal(output, mapped)


def test_copy_rows_16b_h2d_and_writeback_parity():
    # Verify 16B-aligned PTX .cv/.cg/.wt paths for both H2D and D2H writeback.
    rows, dim = 64, 576
    host = torch.randn((rows, dim), dtype=torch.bfloat16).pin_memory()
    device = torch.zeros((rows, dim), dtype=torch.bfloat16, device="cuda")
    full_ids = torch.tensor([1, 7, 15, 63], dtype=torch.int64, device="cuda")
    hot_ids = torch.tensor([4, 2, 10, 3], dtype=torch.int64, device="cuda")

    offload.copy_rows(host, device, full_ids, hot_ids, writeback=False)
    torch.cuda.synchronize()
    assert torch.equal(device[hot_ids].cpu(), host[full_ids.cpu()])

    # Mutate device rows and write back through st.global.wt.v2.b64.
    updated = torch.randn((4, dim), dtype=torch.bfloat16, device="cuda")
    device[hot_ids] = updated
    offload.copy_rows(host, device, full_ids, hot_ids, writeback=True)
    torch.cuda.synchronize()
    assert torch.equal(host[full_ids.cpu()], updated.cpu())


@pytest.mark.parametrize("mode", ["single_smem", "global", "ring_smem"])
def test_hash_resolve_prefers_ring_over_ordinary_slot(monkeypatch, mode):
    if mode == "ring_smem":
        queries, topk, hot, reserved = 16, 2048, 8192, 1040
        slots, shared, ring_slots = offload._hash_plan(
            queries, topk, hot=hot, reserved=reserved
        )
        if not (shared and ring_slots > 0):
            pytest.skip("GPU opt-in SMEM does not select ring-filtered SMEM path")
    else:
        queries, topk, hot, reserved = 8, 2048, 8192, 1032
        if mode == "global":
            monkeypatch.setattr(
                torch.cuda,
                "get_device_properties",
                lambda device: SimpleNamespace(shared_memory_per_block_optin=99 * 1024),
            )
        slots, shared, ring_slots = offload._hash_plan(
            queries, topk, hot=hot, reserved=reserved
        )
        if mode == "single_smem":
            if not (shared and ring_slots == 0):
                pytest.skip("GPU opt-in SMEM does not select single SMEM table")
        else:
            assert (shared, ring_slots) == (False, 0)

    stride = hot + reserved
    width = queries * topk
    g_both, g_ord = 500, 600
    host = torch.zeros((1024, 16), dtype=torch.int16).pin_memory()
    host[g_both].fill_(111)
    host[g_ord].fill_(222)
    device = torch.zeros((2 * stride, 16), dtype=torch.int16, device="cuda")
    # Put stale bytes in ordinary slot and live bytes in lowest ring slot.
    device[stride + 2].fill_(999)
    device[stride + hot + 3].fill_(888)
    device[stride + hot + 1].fill_(111)
    device[stride + 5].fill_(222)
    device[stride + 9].fill_(777)

    initial_keys = torch.full((2 * stride,), -1, dtype=torch.int64, device="cuda")
    initial_keys[stride + 2] = g_both
    initial_keys[stride + hot + 3] = g_both
    initial_keys[stride + hot + 1] = g_both
    initial_keys[stride + 5] = g_ord
    initial_keys[stride + 9] = g_ord
    keys = initial_keys.clone()

    selected = torch.full((queries, topk), -1, dtype=torch.int32, device="cuda")
    selected[:, 0] = g_both
    selected[:, 1] = g_ord
    rids = torch.ones(1, dtype=torch.int32, device="cuda")
    current = torch.zeros(queries, dtype=torch.int64, device="cuda")
    miss, dst, dest = [
        torch.empty(width, dtype=torch.int64, device="cuda") for _ in range(3)
    ]
    output = torch.empty(width, dtype=torch.int32, device="cuda")
    lru = torch.arange(hot, dtype=torch.int32, device="cuda").repeat(2)
    order = torch.empty(hot, dtype=torch.int32, device="cuda")
    free, count = torch.empty_like(rids), torch.empty_like(rids)
    table_entries = 0 if shared else slots
    hash_keys = torch.empty(table_entries, dtype=torch.int64, device="cuda")
    hash_owners = torch.empty(table_entries, dtype=torch.int32, device="cuda")

    def step():
        offload.materialize(
            selected,
            rids,
            keys,
            current,
            miss,
            dst,
            output,
            host,
            device,
            lru,
            order,
            free,
            count,
            dest,
            hash_keys,
            hash_owners,
            hot=hot,
            stride=stride,
            queries=queries,
        )

    step()
    torch.cuda.synchronize()
    out_2d = output.view(queries, topk)
    assert count.item() == 0
    assert out_2d[:, 0].eq(stride + hot + 1).all()
    assert out_2d[:, 1].eq(stride + 5).all()
    assert device[out_2d[0, 0]].eq(111).all()
    assert device[out_2d[0, 1]].eq(222).all()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    keys.copy_(initial_keys)
    offload.reset_lru(lru, None, hot=hot)
    graph.replay()
    torch.cuda.synchronize()
    assert count.item() == 0
    assert out_2d[:, 0].eq(stride + hot + 1).all()
    assert out_2d[:, 1].eq(stride + 5).all()


@pytest.mark.parametrize(
    "dtype,row_shape,page_tokens,layers",
    [
        # 16B-aligned paged AoS geometry and unaligned fallback geometry.
        (torch.bfloat16, (1, 576), 128, 6),
        (torch.uint8, (1, 17), 16, 3),
    ],
)
def test_strided_paged_host_copy_seed_materialize_and_graph(
    dtype, row_shape, page_tokens, layers
):
    """3D+ strided paged host views must match 2D flat semantics without recompiling."""
    num_pages = 12
    row_elems = 1
    for dim in row_shape:
        row_elems *= dim
    page_elems = page_tokens * row_elems
    block_elems = layers * page_elems

    raw_backing = (
        torch.arange(num_pages * block_elems, dtype=torch.int32)
        .remainder(251)
        .to(dtype)
        .view(num_pages, layers, page_tokens, *row_shape)
        .pin_memory()
    )
    raw_backing[0].zero_()
    # Middle layer lets adjacent layers act as writeback canaries.
    target_layer = layers // 2
    host_strided = raw_backing[:, target_layer]
    assert host_strided.is_pinned()
    assert not host_strided.is_contiguous()
    assert host_strided.shape == (num_pages, page_tokens, *row_shape)
    assert host_strided.stride(0) == block_elems

    neighbor_before = {
        layer: raw_backing[:, layer].clone()
        for layer in range(layers)
        if layer != target_layer
    }

    flat_ref = host_strided.contiguous().view(num_pages * page_tokens, *row_shape)
    flat_host = flat_ref.clone().pin_memory()

    hot, queries, topk, r = 64, 2, 16, 3
    stride = hot + 8
    width = queries * topk
    device = torch.zeros((r * stride, *row_shape), dtype=dtype, device="cuda")
    keys = torch.full((r * stride,), -1, dtype=torch.int64, device="cuda")
    rids = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    current = torch.zeros(2 * queries, dtype=torch.int64, device="cuda")
    miss = torch.empty(2 * width, dtype=torch.int64, device="cuda")
    dst = torch.empty(2 * width, dtype=torch.int64, device="cuda")
    output = torch.empty(2 * width, dtype=torch.int32, device="cuda")
    dest = torch.empty(2 * width, dtype=torch.int64, device="cuda")
    lru = torch.arange(hot, dtype=torch.int32, device="cuda").repeat(r)
    order = torch.empty(r * hot, dtype=torch.int32, device="cuda")
    free = torch.empty(r, dtype=torch.int32, device="cuda")
    count = torch.empty(r, dtype=torch.int32, device="cuda")
    slots, shared = offload.hash_geometry(queries, topk)
    hash_keys = torch.empty(
        0 if shared else r * slots, dtype=torch.int64, device="cuda"
    )
    hash_owners = torch.empty(
        0 if shared else r * slots, dtype=torch.int32, device="cuda"
    )
    seeded = torch.zeros(r, dtype=torch.int32, device="cuda")

    copy_full = torch.tensor(
        [
            1 * page_tokens + 0,
            1 * page_tokens + page_tokens - 1,
            5 * page_tokens + 3,
            10 * page_tokens + (page_tokens // 2),
        ],
        dtype=torch.int64,
        device="cuda",
    )
    copy_hot = torch.tensor([2, 7, 13, 19], dtype=torch.int64, device="cuda")
    seed_hist = (
        torch.arange(
            2 * page_tokens, 2 * page_tokens + 24, dtype=torch.int64, device="cuda"
        )
        .view(1, 24)
        .expand(2, 24)
        .contiguous()
    )
    seed_hot = rids.to(torch.int64)[:, None] * stride + torch.arange(
        24, dtype=torch.int64, device="cuda"
    )
    sel_ids = torch.tensor(
        [
            [
                (1 + ((q * topk + i) % (num_pages - 1))) * page_tokens
                + ((i * 7 + q * 3) % page_tokens)
                for i in range(topk)
            ]
            for q in range(2 * queries)
        ],
        dtype=torch.int32,
        device="cuda",
    )

    def run_all(h_tensor):
        offload.reset_lru(lru, None, hot=hot)
        offload.copy_rows(h_tensor, device, copy_full, copy_hot, writeback=False)
        offload.copy_rows(h_tensor, device, copy_full, copy_hot, writeback=True)
        seeded.zero_()
        offload.seed_rows(h_tensor, device, keys, seeded, rids, seed_hist, seed_hot)
        offload.materialize(
            sel_ids,
            rids,
            keys,
            current,
            miss,
            dst,
            output,
            h_tensor,
            device,
            lru,
            order,
            free,
            count,
            dest,
            hash_keys,
            hash_owners,
            hot=hot,
            stride=stride,
            queries=queries,
        )

    run_all(flat_host)
    torch.cuda.synchronize()

    # Switching from 2D flat host to 3D strided host must not recompile.
    with patch.object(cute, "compile", wraps=cute.compile) as compile_call:
        device.zero_()
        keys.fill_(-1)
        offload.reset_lru(lru, None, hot=hot)
        offload.copy_rows(host_strided, device, copy_full, copy_hot, writeback=False)
        torch.cuda.synchronize()
        assert torch.equal(device[copy_hot].cpu(), flat_ref[copy_full.cpu()])

        updated = (
            torch.arange(copy_full.numel() * row_elems, dtype=torch.int32)
            .add(77)
            .remainder(251)
            .to(dtype)
            .view(copy_full.numel(), *row_shape)
            .cuda()
        )
        device[copy_hot] = updated
        offload.copy_rows(host_strided, device, copy_full, copy_hot, writeback=True)
        torch.cuda.synchronize()
        for idx, g in enumerate(copy_full.tolist()):
            p, tok = divmod(g, page_tokens)
            assert torch.equal(host_strided[p, tok], updated[idx].cpu())
            flat_ref[g] = updated[idx].cpu()
        for layer, expected in neighbor_before.items():
            assert torch.equal(raw_backing[:, layer], expected)

        device.zero_()
        keys.fill_(-1)
        seeded.zero_()
        offload.seed_rows(host_strided, device, keys, seeded, rids, seed_hist, seed_hot)
        torch.cuda.synchronize()
        assert torch.equal(
            device[seed_hot.flatten()].cpu(), flat_ref[seed_hist.flatten().cpu()]
        )
        assert torch.equal(keys[seed_hot], seed_hist)

        def step_materialize():
            offload.materialize(
                sel_ids,
                rids,
                keys,
                current,
                miss,
                dst,
                output,
                host_strided,
                device,
                lru,
                order,
                free,
                count,
                dest,
                hash_keys,
                hash_owners,
                hot=hot,
                stride=stride,
                queries=queries,
            )

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step_materialize()

        keys.fill_(-1)
        device.zero_()
        offload.reset_lru(lru, None, hot=hot)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(
            device[output.long()].cpu(),
            flat_ref[sel_ids.flatten().cpu().long()],
        )
        mapped = output.clone()
        graph.replay()
        torch.cuda.synchronize()
        assert count[:2].eq(0).all()
        assert torch.equal(output, mapped)

    assert compile_call.call_count == 0


@pytest.mark.parametrize(
    "dtype,row_shape,layers",
    [
        # Contiguous single-field and strided multi-field, both 16B and unaligned.
        (torch.bfloat16, (1, 576), 1),
        (torch.bfloat16, (1, 576), 3),
        (torch.uint8, (1, 17), 1),
        (torch.uint8, (1, 17), 3),
    ],
)
def test_non_power_of_two_paged_host_copy_seed_materialize_and_graph(
    dtype, row_shape, layers
):
    """Non-power-of-two page_tokens=96 works bit-exactly for contiguous and strided Host."""
    page_tokens = 96
    num_pages = 5
    row_elems = 1
    for dim in row_shape:
        row_elems *= dim
    page_elems = page_tokens * row_elems
    block_elems = layers * page_elems

    raw_backing = (
        torch.arange(num_pages * block_elems, dtype=torch.int32)
        .add(11)
        .remainder(251)
        .to(dtype)
        .view(num_pages, layers, page_tokens, *row_shape)
        .pin_memory()
    )
    target_layer = layers // 2
    host_paged = raw_backing[:, target_layer]
    assert host_paged.is_pinned()
    assert host_paged.shape == (num_pages, page_tokens, *row_shape)
    assert host_paged.stride(0) == block_elems
    assert host_paged.is_contiguous() == (layers == 1)

    neighbor_before = {
        layer: raw_backing[:, layer].clone()
        for layer in range(layers)
        if layer != target_layer
    }
    flat_ref = host_paged.contiguous().view(num_pages * page_tokens, *row_shape)
    flat_host = flat_ref.clone().pin_memory()

    hot, queries, topk, r = 64, 2, 16, 3
    stride = hot + 8
    width = queries * topk
    device = torch.zeros((r * stride, *row_shape), dtype=dtype, device="cuda")
    keys = torch.full((r * stride,), -1, dtype=torch.int64, device="cuda")
    rids = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    current = torch.zeros(2 * queries, dtype=torch.int64, device="cuda")
    miss = torch.empty(2 * width, dtype=torch.int64, device="cuda")
    dst = torch.empty(2 * width, dtype=torch.int64, device="cuda")
    output = torch.empty(2 * width, dtype=torch.int32, device="cuda")
    dest = torch.empty(2 * width, dtype=torch.int64, device="cuda")
    lru = torch.arange(hot, dtype=torch.int32, device="cuda").repeat(r)
    order = torch.empty(r * hot, dtype=torch.int32, device="cuda")
    free = torch.empty(r, dtype=torch.int32, device="cuda")
    count = torch.empty(r, dtype=torch.int32, device="cuda")
    slots, shared = offload.hash_geometry(queries, topk)
    hash_keys = torch.empty(
        0 if shared else r * slots, dtype=torch.int64, device="cuda"
    )
    hash_owners = torch.empty(
        0 if shared else r * slots, dtype=torch.int32, device="cuda"
    )
    seeded = torch.zeros(r, dtype=torch.int32, device="cuda")

    # Exercise exact page boundaries around 96, 192, 288, and 384.
    boundary_rows = [95, 96, 191, 192, 287, 288]
    copy_full = torch.tensor(boundary_rows, dtype=torch.int64, device="cuda")
    copy_hot = torch.tensor([2, 7, 13, 19, 25, 31], dtype=torch.int64, device="cuda")
    seed_hist = (
        torch.tensor(
            boundary_rows + list(range(97, 115)), dtype=torch.int64, device="cuda"
        )
        .view(1, 24)
        .expand(2, 24)
        .contiguous()
    )
    seed_hot = rids.to(torch.int64)[:, None] * stride + torch.arange(
        24, dtype=torch.int64, device="cuda"
    )
    sel_ids = torch.tensor(
        [
            [
                (
                    boundary_rows[i % len(boundary_rows)]
                    if i < len(boundary_rows)
                    else 96 + q * 48 + i
                )
                for i in range(topk)
            ]
            for q in range(2 * queries)
        ],
        dtype=torch.int32,
        device="cuda",
    )

    def run_all(h_tensor):
        offload.reset_lru(lru, None, hot=hot)
        offload.copy_rows(h_tensor, device, copy_full, copy_hot, writeback=False)
        offload.copy_rows(h_tensor, device, copy_full, copy_hot, writeback=True)
        seeded.zero_()
        offload.seed_rows(h_tensor, device, keys, seeded, rids, seed_hist, seed_hot)
        offload.materialize(
            sel_ids,
            rids,
            keys,
            current,
            miss,
            dst,
            output,
            h_tensor,
            device,
            lru,
            order,
            free,
            count,
            dest,
            hash_keys,
            hash_owners,
            hot=hot,
            stride=stride,
            queries=queries,
        )

    # Warm flat kernels first so contiguous page_tokens=96 proves zero recompiles.
    run_all(flat_host)
    torch.cuda.synchronize()

    with patch.object(cute, "compile", wraps=cute.compile) as compile_call:
        device.zero_()
        keys.fill_(-1)
        offload.reset_lru(lru, None, hot=hot)
        offload.copy_rows(host_paged, device, copy_full, copy_hot, writeback=False)
        torch.cuda.synchronize()
        assert torch.equal(device[copy_hot].cpu(), flat_ref[copy_full.cpu()])

        updated = (
            torch.arange(copy_full.numel() * row_elems, dtype=torch.int32)
            .add(91)
            .remainder(251)
            .to(dtype)
            .view(copy_full.numel(), *row_shape)
            .cuda()
        )
        device[copy_hot] = updated
        offload.copy_rows(host_paged, device, copy_full, copy_hot, writeback=True)
        torch.cuda.synchronize()
        for idx, g in enumerate(copy_full.tolist()):
            p, tok = divmod(g, page_tokens)
            assert torch.equal(host_paged[p, tok], updated[idx].cpu())
            flat_ref[g] = updated[idx].cpu()
        for layer, expected in neighbor_before.items():
            assert torch.equal(raw_backing[:, layer], expected)

        device.zero_()
        keys.fill_(-1)
        seeded.zero_()
        offload.seed_rows(host_paged, device, keys, seeded, rids, seed_hist, seed_hot)
        torch.cuda.synchronize()
        assert torch.equal(
            device[seed_hot.flatten()].cpu(), flat_ref[seed_hist.flatten().cpu()]
        )
        assert torch.equal(keys[seed_hot], seed_hist)

        def step_materialize():
            offload.materialize(
                sel_ids,
                rids,
                keys,
                current,
                miss,
                dst,
                output,
                host_paged,
                device,
                lru,
                order,
                free,
                count,
                dest,
                hash_keys,
                hash_owners,
                hot=hot,
                stride=stride,
                queries=queries,
            )

        step_materialize()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step_materialize()

        keys.fill_(-1)
        device.zero_()
        offload.reset_lru(lru, None, hot=hot)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(
            device[output.long()].cpu(),
            flat_ref[sel_ids.flatten().cpu().long()],
        )
        mapped = output.clone()
        graph.replay()
        torch.cuda.synchronize()
        assert count[:2].eq(0).all()
        assert torch.equal(output, mapped)

    if layers == 1:
        assert compile_call.call_count == 0
