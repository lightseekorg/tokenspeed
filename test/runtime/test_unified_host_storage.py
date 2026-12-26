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

"""Tests for Route A+ unified AoS HostCacheStorage, HostDramAllocator, and 3D strided SparseKVOffload."""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import mmap
import os
import socket
from contextlib import ExitStack
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.unified_host_test_utils import (
    CUDA_AVAILABLE,
    DISABLED_SNAPSHOT_POOL,
    FakeLoadBackOp,
    FakeWriteBackOp,
    cuda_host_storage,
    full_spec,
    make_host_cache_executor,
    make_mock_host_storage,
    make_stub_pool,
    make_transfer_layout,
    snapshot_pool_req,
    state_spec,
    swa_spec,
)
from types import SimpleNamespace
from unittest.mock import patch

import psutil
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.ops.kvcache import host_transfer as ht

from tokenspeed.runtime.cache import host_allocation
from tokenspeed.runtime.cache.host_allocation import (
    HostDramAllocator,
    _prefault_reserve_bytes,
    ranks_on_numa_node,
    resolve_host_numa_node,
)
from tokenspeed.runtime.cache.host_storage import (
    HostCachePlan,
    HostCacheStorage,
    compute_host_group_packing,
    compute_host_lcm_block_bytes,
)
from tokenspeed.runtime.cache.l2 import executor as executor_module
from tokenspeed.runtime.cache.transfer.lanes import (
    build_host_transfer_geometry,
    build_transfer_geometry,
)
from tokenspeed.runtime.cache.transfer.layout import combine_cache_transfer_layouts
from tokenspeed.runtime.layers.attention.kv_cache.offload import SparseKVOffload
from tokenspeed.runtime.layers.attention.kv_cache.offload_config import KVOffloadConfig

register_cuda_ci(est_time=120, suite="runtime-1gpu", exclusive_group="process-groups")


def _lite_17b_layout_and_specs():
    """Exact 17B-lite geometry from RFC 0008: KDA + 4 DSA groups + Draft SWA."""
    dsa_layer = 128 * 576 * 2  # 144 KiB per layer page (bf16)
    layout = make_transfer_layout(
        [
            ("kda", [("kda_state", 141_250 * 1024)]),
            *(
                (f"dsa_{g}", [(f"dsa_g{g}_l{l}", dsa_layer) for l in range(6)])
                for g in range(4)
            ),
            ("draft_swa", [("draft_kv", 192 * 1024)]),
        ]
    )
    specs = (
        state_spec("kda"),
        *(full_spec(f"dsa_{g}", 128) for g in range(4)),
        swa_spec("draft_swa", 128, 128, replayable=True),
    )
    return layout, specs


def test_17b_lite_aos_exact_tiling_and_null_parent_views():
    """17B-lite AoS HostCacheStorage has exact 138.375 MiB parent and linear 864 KiB page stride."""
    layout, specs = _lite_17b_layout_and_specs()
    dsa_block = 6 * 128 * 576 * 2
    hp = ("dsa_0", "dsa_1", "dsa_2", "dsa_3")
    parent = compute_host_lcm_block_bytes(
        layout, group_specs=specs, block_alignment=4096, host_primary_group_ids=hp
    )
    packing = compute_host_group_packing(
        layout, group_specs=specs, block_alignment=4096, host_primary_group_ids=hp
    )
    assert parent == 164 * dsa_block and parent % dsa_block == 0
    assert packing == (1, 164, 164, 164, 164, 738)

    small_layer = 16 * 64 * 2
    small_block = 4 * small_layer
    small_layout = make_transfer_layout(
        [
            ("kda", [("kda_state", 3 * small_block - 1024)]),
            ("dsa", [(f"dsa_l{i}", small_layer) for i in range(4)]),
            ("draft", [("draft_kv", 4096)]),
        ]
    )
    small_specs = (
        state_spec("kda"),
        full_spec("dsa", 16),
        swa_spec("draft", 16, 16, replayable=True),
    )
    storage = make_mock_host_storage(
        small_layout,
        small_specs,
        num_host_lcm_blocks=3,
        host_primary_group_ids=("dsa",),
    )
    assert storage.has_null_parent and storage.host_lcm_block_bytes == 3 * small_block
    assert storage.group_packing == (1, 3, 6)
    assert storage.host_buffer.numel() == 3 * storage.host_lcm_block_bytes
    assert storage._full_buffer.numel() == 4 * storage.host_lcm_block_bytes

    base_ptr = storage.host_buffer.data_ptr()
    for layer_idx in range(4):
        view = storage.field_pages_view(
            "dsa",
            f"dsa_l{layer_idx}",
            page_tokens=16,
            row_shape=(1, 64),
            dtype=torch.bfloat16,
        )
        assert (
            view.shape == (10, 16, 1, 64)
            and view.stride(0) * view.element_size() == small_block
        )
        assert view[0].eq(0).all()
        for bid in range(1, 10):
            assert view[bid].data_ptr() == base_ptr + storage.host_field_offset(
                1, bid, layer_idx
            )


def test_host_primary_rounds_parent_to_lcm_of_multiple_primary_groups():
    layout = make_transfer_layout(
        [
            ("state", [("s", 20 * 4096)]),
            ("hp_a", [("a0", 3 * 4096)]),
            ("hp_b", [("b0", 4 * 4096)]),
        ]
    )
    specs = (state_spec("state"), full_spec("hp_a"), full_spec("hp_b"))
    parent = compute_host_lcm_block_bytes(
        layout,
        group_specs=specs,
        block_alignment=4096,
        host_primary_group_ids=("hp_a", "hp_b"),
    )
    assert parent == 24 * 4096 and parent % (3 * 4096) == 0 and parent % (4 * 4096) == 0


def _move_pages_node(address: int) -> int:
    libnuma = ctypes.util.find_library("numa")
    if libnuma is None:
        return -1
    numa = ctypes.CDLL(libnuma, use_errno=True)
    numa.move_pages.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
    ]
    pages = (ctypes.c_void_p * 1)(address & ~(mmap.PAGESIZE - 1))
    status = (ctypes.c_int * 1)(-1)
    return int(status[0]) if numa.move_pages(0, 1, pages, None, status, 0) == 0 else -1


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires NVIDIA CUDA")
def test_unified_host_storage_chunks_numa_and_memory_saver_sleep_wake():
    device = torch.device("cuda:0")
    numa_node = resolve_host_numa_node(device)
    layer_bytes = 128 * 576 * 2
    state_bytes = 4 * 6 * layer_bytes
    num_parents = 8
    layout = make_transfer_layout(
        [
            ("kda", [("kda_state", state_bytes)]),
            ("dsa", [(f"dsa_l{i}", layer_bytes) for i in range(6)]),
        ]
    )
    with cuda_host_storage(
        layout,
        (state_spec("kda"), full_spec("dsa", 128)),
        device=device,
        num_parents=num_parents,
        chunk_bytes=2 * state_bytes,
        host_primary_group_ids=("dsa",),
    ) as storage:
        chunks = storage.cuda_registration_chunks()
        assert len(chunks) >= 2
        base_ptr = storage._full_buffer.data_ptr()
        for p in range(num_parents + 1):
            p0 = base_ptr + p * storage.host_lcm_block_bytes
            p1 = p0 + storage.host_lcm_block_bytes
            assert sum(1 for a, s in chunks if a <= p0 and p1 <= a + s) == 1

        if numa_node is not None:
            observed = _move_pages_node(storage.host_buffer.data_ptr())
            if observed >= 0:
                assert observed == numa_node

        view = storage.bind_field_pages_view(
            "dsa", "dsa_l2", page_tokens=128, row_shape=(1, 576), dtype=torch.bfloat16
        )
        orig_ptrs = (
            storage._full_buffer.data_ptr(),
            storage.host_buffer.data_ptr(),
            view.data_ptr(),
        )
        assert view.is_pinned()

        proc = psutil.Process(os.getpid())
        for cycle in range(2):
            view[1 + cycle].fill_(3.0 + cycle)
            rss_pinned = proc.memory_info().rss
            assert storage.release_physical_pages(synchronized=False) is True
            assert storage.cuda_registration_chunks() == ()
            assert proc.memory_info().rss < rss_pinned
            assert storage.restore_physical_pages() is True
            assert (
                storage._full_buffer.data_ptr(),
                storage.host_buffer.data_ptr(),
                view.data_ptr(),
            ) == orig_ptrs
            assert (
                storage.host_buffer.is_pinned()
                and view.is_pinned()
                and view[0].eq(0).all()
            )
            assert len(storage.cuda_registration_chunks()) == len(chunks)
            view[2].fill_(1.5)
            assert torch.equal(view[2].clone().to(device).cpu(), view[2])


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires NVIDIA CUDA")
def test_sparse_kv_offload_e2e_on_strided_aos_host_storage():
    device = torch.device("cuda:0")
    P, row_shape = 128, (1, 576)
    layer_bytes = P * 576 * 2
    parent_bytes = 2 * 4 * layer_bytes
    num_parents = 4
    layout = make_transfer_layout(
        [
            ("kda", [("kda_state", parent_bytes)]),
            ("dsa", [(f"dsa_l{i}", layer_bytes) for i in range(4)]),
        ]
    )
    with cuda_host_storage(
        layout,
        (state_spec("kda"), full_spec("dsa", P)),
        device=device,
        num_parents=num_parents,
        chunk_bytes=2 * parent_bytes,
        host_primary_group_ids=("dsa",),
    ) as storage:
        views = [
            storage.bind_field_pages_view(
                "dsa",
                f"dsa_l{i}",
                page_tokens=P,
                row_shape=row_shape,
                dtype=torch.bfloat16,
            )
            for i in range(4)
        ]
        for layer_idx, v in enumerate(views):
            for p in range(1, num_parents * 2 + 1):
                vals = (
                    torch.arange(P * 576, dtype=torch.int32)
                    .add(layer_idx * 1000 + p * 17)
                    .remainder(251)
                    .to(torch.bfloat16)
                    .view(P, *row_shape)
                )
                v[p].copy_(vals)
        canary_l0, canary_l3 = views[0].clone(), views[3].clone()

        cfg = KVOffloadConfig(
            field_ids=("dsa_l1", "dsa_l2"),
            hot_tokens=64,
            reserved_tokens=8,
            topk=16,
            queries=1,
            host_budget_bytes=16 << 20,
            overlap=True,
            cyclic_tokens=0,
            selection_consumers=(),
            request_slots=4,
            device_rows=4 * 72,
        )
        meta = tuple(cfg.metadata_counts(device=device).items())
        workspaces = tuple(
            SimpleNamespace(
                field_id=fid,
                device_rows=cfg.device_rows,
                row_shape=row_shape,
                metadata=meta,
            )
            for fid in ("dsa_l1", "dsa_l2")
        )
        offload = SparseKVOffload(
            SimpleNamespace(device=device, memory_saver_adapter=None),
            cfg,
            workspaces=workspaces,
            host_storage=storage,
        )
        stream = torch.cuda.current_stream(device)
        offload.begin(
            torch.tensor([1, 2], dtype=torch.int32, device=device),
            num_extends=0,
            stream=stream,
        )

        seed_hist = torch.tensor(
            [[P + i for i in range(16)], [6 * P + i for i in range(16)]],
            dtype=torch.int64,
            device=device,
        )
        seed_hot = torch.tensor(
            [
                [cfg.buffer_tokens + i for i in range(16)],
                [2 * cfg.buffer_tokens + i for i in range(16)],
            ],
            dtype=torch.int64,
            device=device,
        )
        for fid in ("dsa_l1", "dsa_l2"):
            offload.seed(fid, seed_hist, seed_hot)

        topk_rows = torch.tensor(
            [
                [(1 + (i % 4)) * P + (i * 5) % P for i in range(16)],
                [(5 + (i % 4)) * P + (i * 7) % P for i in range(16)],
            ],
            dtype=torch.int32,
            device=device,
        )
        positions = torch.tensor([20, 20], dtype=torch.int32, device=device)
        current_full = torch.tensor(
            [3 * P + 5, 8 * P + 127], dtype=torch.int64, device=device
        )
        offload.prefetch("dsa_l1", topk_rows, positions, current_full)
        idx1, hot1 = offload.resolve("dsa_l1", topk_rows, positions, current_full)
        idx2, hot2 = offload.resolve("dsa_l2", topk_rows, positions, current_full)
        stream.synchronize()

        for name, view, idx_t, hot_t in (
            ("dsa_l1", views[1], idx1, hot1),
            ("dsa_l2", views[2], idx2, hot2),
        ):
            dev_t = offload.fields[name].device
            for b in range(2):
                for j in range(16):
                    p, tok = divmod(int(topk_rows[b, j].item()), P)
                    assert torch.equal(
                        dev_t[int(idx_t[b, j].item())].cpu(), view[p, tok]
                    )
            new_vals = torch.full(
                (2, *row_shape), 42.5, dtype=torch.bfloat16, device=device
            )
            new_vals[1].fill_(-13.25)
            dev_t[hot_t.long()] = new_vals

        offload.commit(torch.tensor([1, 1], dtype=torch.int32, device=device))
        stream.synchronize()
        for view in (views[1], views[2]):
            assert view[3, 5].eq(42.5).all() and view[8, 127].eq(-13.25).all()
        assert torch.equal(views[0], canary_l0) and torch.equal(views[3], canary_l3)
        assert all(v[0].eq(0).all() for v in views)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _gloo_budget_worker(rank: int, world_size: int, port: int, out_dir: str):
    os.environ.update(
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), GLOO_SOCKET_IFNAME="lo"
    )
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        alloc = HostDramAllocator(
            device=torch.device("cpu"),
            numa_node=None,
            nprocs_per_node=1,
            register_chunk_bytes=0,
            register_serialize=False,
        )
        fake_avail = (100 if rank == 0 else 40) << 20
        with patch.object(
            alloc, "available_rank_bytes", return_value=(fake_avail, "fake")
        ):
            common = dict(
                lcm_block_bytes=8 << 20,
                headroom_bytes=0,
                reserve_null_parent=True,
                world_cpu_group=dist.group.WORLD,
            )
            agreed = alloc.resolve_num_lcm_blocks(
                explicit_budget_bytes=None, **common
            ).num_host_lcm_blocks
            failed_fast = False
            try:
                alloc.resolve_num_lcm_blocks(explicit_budget_bytes=80 << 20, **common)
            except MemoryError:
                failed_fast = True
        Path(out_dir, f"rank_{rank}.json").write_text(
            json.dumps({"rank": rank, "agreed": agreed, "failed_fast": failed_fast})
        )
    finally:
        dist.destroy_process_group()


def test_gloo_two_rank_budget_min_and_fail_fast(tmp_path):
    mp.spawn(
        _gloo_budget_worker,
        args=(2, _find_free_port(), str(tmp_path)),
        nprocs=2,
        join=True,
    )
    for rank in range(2):
        item = json.loads(Path(tmp_path, f"rank_{rank}.json").read_text())
        assert item["agreed"] == 4 and item["failed_fast"] is True


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("io_backend", ["direct", "kernel"])
def test_host_cache_executor_reuses_unified_host_storage_round_trip(io_backend):
    device = torch.device("cuda:0")
    P, row_shape = 16, (1, 64)
    layer_bytes, kda_bytes = P * 64 * 2, 4 * P * 64 * 2
    kda_dev = torch.zeros((3, kda_bytes), dtype=torch.uint8, device=device)
    dsa_l0 = torch.zeros((5, layer_bytes), dtype=torch.uint8, device=device)
    dsa_l1 = torch.zeros((5, layer_bytes), dtype=torch.uint8, device=device)
    kda_dev[1].fill_(0x5A)
    dsa_l0[1].fill_(0x3C)
    dsa_l1[1].fill_(0xC3)

    layout = make_transfer_layout(
        [
            ("kda", [("layer.0.kda", 0, kda_bytes)]),
            ("dsa", [("layer.0.dsa", 1, layer_bytes), ("layer.1.dsa", 2, layer_bytes)]),
        ],
        num_lcm_blocks=2,
        group_packing=(1, 2),
        buffers=(kda_dev, dsa_l0, dsa_l1),
        consumers=(("layer.0.kda", "layer.0.dsa"), ("layer.1.dsa",)),
    )
    specs = (state_spec("kda"), full_spec("dsa", P))
    device_pool = make_stub_pool(layout, specs)
    stream = torch.cuda.current_stream(device)

    def _views(st):
        return [
            st.field_pages_view(
                "dsa",
                f"layer.{i}.dsa",
                page_tokens=P,
                row_shape=row_shape,
                dtype=torch.bfloat16,
            )
            for i in (0, 1)
        ]

    with cuda_host_storage(
        layout,
        specs,
        device=device,
        num_parents=3,
        chunk_bytes=2 * kda_bytes,
        host_primary_group_ids=("dsa",),
    ) as storage:
        executor = make_host_cache_executor(
            device_pool, io_backend=io_backend, host_storage=storage
        )
        assert executor.host_storage is storage
        v0, v1 = _views(storage)
        v0[5].view(torch.uint8).fill_(0x3C)
        v1[5].view(torch.uint8).fill_(0xC3)

        with (
            patch.object(executor_module.Cache, "WriteBackOp", FakeWriteBackOp),
            patch.object(executor_module.Cache, "LoadBackOp", FakeLoadBackOp),
        ):
            with pytest.raises(ValueError, match="primary_tier=Host group 'dsa'"):
                executor.submit_write_backs(
                    [FakeWriteBackOp(9, [0, 1], [1, 1], [2, 5])],
                    prerequisite_stream=stream,
                    fence_stream=stream,
                )
            executor.submit_write_backs(
                [FakeWriteBackOp(10, [0], [1], [2])],
                prerequisite_stream=stream,
                fence_stream=stream,
            )
            executor.submit_load_backs(
                [FakeLoadBackOp(11, [0], [2], [2])], prerequisite_stream=stream
            )
            torch.cuda.synchronize()
            assert sorted(int(e.op_id) for e in executor.poll_results()) == [10, 11]

        assert kda_dev[2].eq(0x5A).all()
        assert (
            v0[5].view(torch.uint8).eq(0x3C).all()
            and v1[5].view(torch.uint8).eq(0xC3).all()
        )
        assert v0[0].eq(0).all() and v1[0].eq(0).all()

        # Fused/Prefill L2 mode (no host-primary groups).
        storage_l2 = HostCacheStorage(
            layout,
            group_specs=specs,
            num_host_lcm_blocks=3,
            block_alignment=4096,
            align_host_buffer=True,
            register_chunk_bytes=0,
            register_serialize=False,
            numa_node=0,
            reserve_null_parent=True,
        )
        try:
            exec_l2 = make_host_cache_executor(
                device_pool, io_backend=io_backend, host_storage=storage_l2
            )
            lv0, lv1 = _views(storage_l2)
            with (
                patch.object(executor_module.Cache, "WriteBackOp", FakeWriteBackOp),
                patch.object(executor_module.Cache, "LoadBackOp", FakeLoadBackOp),
            ):
                exec_l2.submit_write_backs(
                    [FakeWriteBackOp(20, [0, 1], [1, 1], [2, 5])],
                    prerequisite_stream=stream,
                    fence_stream=stream,
                )
                exec_l2.submit_load_backs(
                    [FakeLoadBackOp(21, [0, 1], [2, 5], [2, 4])],
                    prerequisite_stream=stream,
                )
                torch.cuda.synchronize()
                assert sorted(int(e.op_id) for e in exec_l2.poll_results()) == [20, 21]
            assert dsa_l0[4].eq(0x3C).all() and dsa_l1[4].eq(0xC3).all()
            assert (
                lv0[5].view(torch.uint8).eq(0x3C).all()
                and lv1[5].view(torch.uint8).eq(0xC3).all()
            )
            assert lv0[0].eq(0).all() and lv1[0].eq(0).all()
        finally:
            storage_l2.discard(synchronized=False)
        assert callable(build_host_transfer_geometry)


def test_copy_blocks_multi_group_aos_6_copy_cycle_no_corruption():
    layout = make_transfer_layout([("g0", [("g0_f", 8192)]), ("g1", [("g1_f", 4096)])])
    specs = (state_spec("g0"), full_spec("g1"))
    for pairs_by_group in (
        {"g0": [(1, 2), (3, 4), (4, 5)], "g1": [(3, 1), (4, 5), (9, 6)]},
        {"g1": [(4, 5), (3, 1), (9, 6)], "g0": [(3, 4), (1, 2), (4, 5)]},
        {"g0": [(1, 2), (3, 5)], "g1": [(3, 11), (11, 1), (4, 5), (9, 6)]},
    ):
        storage = make_mock_host_storage(layout, specs, num_host_lcm_blocks=6)
        assert storage.host_cache_block_bytes == (8192, 4096)
        assert storage.host_lcm_block_bytes == 8192 and storage.group_packing == (1, 2)
        gen = torch.Generator().manual_seed(2026)
        orig = torch.randint(
            0, 256, (storage.host_buffer.numel(),), dtype=torch.uint8, generator=gen
        )
        storage.host_buffer.copy_(orig)
        expected = orig.clone()
        for gid, pairs in pairs_by_group.items():
            g_idx = 0 if gid == "g0" else 1
            b = storage.host_cache_block_bytes[g_idx]
            for s, d in pairs:
                so, do = storage.host_block_offset(g_idx, s), storage.host_block_offset(
                    g_idx, d
                )
                expected[do : do + b] = orig[so : so + b]
        waves, has_cycle = storage.copy_byte_range_waves(pairs_by_group)
        assert not waves and has_cycle is True
        storage.copy_blocks(pairs_by_group)
        assert torch.equal(storage.host_buffer, expected)


def test_combine_cache_transfer_layouts_multi_region_with_draft():
    buf_kda, buf_dsa, buf_extra = object(), object(), object()
    target = make_transfer_layout(
        [
            ("kda", [("layer.0.kda", 0, 128, 4096, 4096)]),
            ("dsa", [("layer.1.dsa", 1, 256, 1024, 1024)]),
        ],
        num_lcm_blocks=8,
        group_packing=(1, 4),
        buffers=(buf_kda, buf_dsa),
    )
    draft = make_transfer_layout(
        [
            (
                "draft_swa",
                [
                    ("layer.2.draft_k", 0, 512, 2048, 2048),
                    ("layer.2.draft_v", 1, 0, 2048, 2048),
                ],
            )
        ],
        num_lcm_blocks=8,
        group_packing=(2,),
        buffers=(buf_dsa, buf_extra),
        consumers=(("layer.2.draft_k", "layer.2.draft_v"),),
    )
    combined = combine_cache_transfer_layouts(
        target, draft, group_ids=("kda", "dsa", "draft_swa")
    )
    assert combined.buffers == (buf_kda, buf_dsa, buf_extra)
    assert tuple(g.group_id for g in combined.groups) == ("kda", "dsa", "draft_swa")
    assert [f.device_buffer_index for g in combined.groups for f in g.fields] == [
        0,
        1,
        1,
        2,
    ]
    assert combined.consumers == (
        ("layer.0.kda",),
        ("layer.1.dsa",),
        ("layer.2.draft_k", "layer.2.draft_v"),
    )

    aliased = make_transfer_layout(
        [("dsa", [("layer.1.dsa", 0, 256, 1024, 1024)])],
        num_lcm_blocks=8,
        group_packing=(4,),
        buffers=(buf_dsa,),
    )
    combined_aliased = combine_cache_transfer_layouts(target, aliased)
    assert (
        combined_aliased.buffers == (buf_kda, buf_dsa)
        and combined_aliased.groups == target.groups
    )
    assert combined_aliased.consumers == (("layer.0.kda",), ("layer.1.dsa",), ())

    disjoint = make_transfer_layout(
        [("draft_swa", [("layer.2.draft_k", 0, 2048)])],
        num_lcm_blocks=8,
        group_packing=(2,),
        buffers=(object(),),
    )
    with pytest.raises(ValueError, match="share one arena"):
        combine_cache_transfer_layouts(target, disjoint)


def test_sub_4kib_host_primary_blocks_are_16_byte_aligned():
    layout = make_transfer_layout(
        [
            ("small_hp", [("s0", 30), ("s1", 30)]),
            ("large_hp", [("l0", 4100)]),
            ("non_hp", [("n0", 30)]),
        ]
    )
    plan = HostCachePlan.build(
        layout,
        group_specs=(
            full_spec("small_hp"),
            full_spec("large_hp"),
            state_spec("non_hp"),
        ),
        block_alignment=1,
        host_primary_group_ids=("small_hp", "large_hp"),
    )
    assert plan.field_offsets[0] == (0, 32) and plan.block_bytes == (64, 8192, 30)


def test_host_dram_allocator_deducts_prefault_reserve_and_ranks_on_numa_node():
    gib = 1 << 30
    total, avail = 80 * gib, 64 * gib
    assert _prefault_reserve_bytes(total) == 4 * gib
    alloc = HostDramAllocator(
        device="cpu",
        numa_node=0,
        nprocs_per_node=8,
        ranks_per_numa_node=4,
        register_chunk_bytes=0,
        register_serialize=False,
    )
    with (
        patch.object(
            host_allocation, "_numa_node_memory_bytes", return_value=(total, avail)
        ),
        patch.object(host_allocation, "_cgroup_hard_memory_bytes", return_value=None),
    ):
        assert alloc.available_rank_bytes(headroom_bytes=0) == (15 * gib, "NUMA node 0")

    with (
        patch.object(
            host_allocation, "_numa_node_memory_bytes", return_value=(total, avail)
        ),
        patch.object(
            host_allocation,
            "_cgroup_hard_memory_bytes",
            return_value=(40 * gib, 34 * gib, "cgroup v2 /test"),
        ),
    ):
        assert alloc.available_rank_bytes(headroom_bytes=0) == (
            4 * gib,
            "cgroup v2 /test",
        )

    alloc_no_numa = HostDramAllocator(
        device="cpu",
        numa_node=None,
        nprocs_per_node=4,
        register_chunk_bytes=0,
        register_serialize=False,
    )
    with (
        patch.object(
            psutil,
            "virtual_memory",
            return_value=SimpleNamespace(total=total, available=avail),
        ),
        patch.object(host_allocation, "_cgroup_hard_memory_bytes", return_value=None),
    ):
        assert alloc_no_numa.available_rank_bytes(headroom_bytes=0) == (
            15 * gib,
            "host (psutil)",
        )

    assert (
        ranks_on_numa_node(0, 4, None) == 4 and ranks_on_numa_node(0, 1, object()) == 1
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires NVIDIA CUDA")
def test_phase_shifted_chunked_storage_boundaries_and_cuda_dma_last_error():
    device = torch.device("cuda:0")
    parent_bytes, num_parents = 6144, 4
    dev_buf = (
        torch.arange((1 + num_parents) * parent_bytes, dtype=torch.int64, device=device)
        .remainder(251)
        .to(torch.uint8)
    )
    layout = make_transfer_layout(
        [("state", [("layer.0.state", 0, parent_bytes)])],
        num_lcm_blocks=num_parents,
        buffers=(dev_buf,),
    )
    with cuda_host_storage(
        layout,
        (state_spec("state"),),
        device=device,
        num_parents=num_parents,
        chunk_bytes=12288,
        block_alignment=1,
        align_host_buffer=False,
        register_chunk_bytes=0,
        numa_node=None,
        reserve_null_parent=True,
    ) as storage:
        assert storage.has_null_parent and storage.host_chunk_boundaries == (
            6144,
            18432,
        )
        geometry = build_transfer_geometry(layout, storage, io_backend="direct")
        assert geometry.host_chunk_boundaries == (6144, 18432)

        ws = ht.HostTransferWorkspace()
        n, _ = ws.load_block_transfers(
            [(0, i, i) for i in range(1, 5)], geometry=geometry
        )
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))

        coalesced_seen = []
        orig = ht._coalesce_dma_ranges
        with patch.object(
            ht,
            "_coalesce_dma_ranges",
            side_effect=lambda r, **kw: (
                res := orig(r, **kw),
                coalesced_seen.append(res),
            )[0],
        ):
            ht.transfer_cache_blocks(
                "d2h",
                layout.buffers,
                storage.host_buffer,
                geometry,
                ws,
                stream,
                num_blocks=n,
                geometry_offset=0,
                num_geometry_rows=1,
                backend="dma",
                grid_cap=None,
                layer_ready_flags=None,
            )
        stream.synchronize()
        assert coalesced_seen == [
            ((0, 6144, 0, 6144), (0, 12288, 6144, 12288), (0, 24576, 18432, 6144))
        ]
        assert torch.equal(
            storage.host_buffer,
            dev_buf[parent_bytes : (1 + num_parents) * parent_bytes].cpu(),
        )

        cudart = ht._get_cuda_runtime()
        assert (
            cudart is not None
            and cudart.cudaGetLastError()[0] == cudart.cudaError_t.cudaSuccess
        )
        ht._transfer_cache_ranges(
            "d2h",
            layout.buffers,
            storage.host_buffer,
            ((0, 6144, 0, 6144), (0, 12288, 6144, 6144)),
            stream,
        )
        stream.synchronize()
        assert cudart.cudaGetLastError()[0] == cudart.cudaError_t.cudaSuccess
        assert (dev_buf[:16] + 1).cpu().numel() == 16


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires NVIDIA CUDA")
def test_executor_p0_2_p0_6_p0_7_p0_13_and_p1_3_hybrid_load_back():
    device = torch.device("cuda:0")
    kda_bytes, dsa_bytes = 512 * 1024, 4096
    dev_kda = torch.zeros((3, kda_bytes), dtype=torch.uint8, device=device)
    dev_dsa = torch.zeros((3, dsa_bytes), dtype=torch.uint8, device=device)
    layout = make_transfer_layout(
        [
            ("kda", [("layer.0.kda", 0, kda_bytes)]),
            ("dsa", [("layer.1.dsa", 1, dsa_bytes)]),
        ],
        num_lcm_blocks=2,
        buffers=(dev_kda, dev_dsa),
    )
    specs = (state_spec("kda"), full_spec("dsa"))
    device_pool = make_stub_pool(layout, specs)
    with cuda_host_storage(
        layout,
        specs,
        device=device,
        num_parents=2,
        chunk_bytes=2 << 20,
        host_primary_group_ids=("dsa",),
    ) as injected:
        # P0-2 + P0-6: D-node HiSparse boots cleanly without tracking injected storage in sleep_buffers.
        d_exec = make_host_cache_executor(
            device_pool,
            l2_tier=False,
            release_host_cache_on_sleep=True,
            release_snapshot_on_sleep=False,
            snapshot_pool=DISABLED_SNAPSHOT_POOL,
            host_storage=injected,
            unified_snapshot_storage=True,
            host_primary_group_ids=("dsa",),
        )
        assert d_exec.host_storage is injected and d_exec.snapshot_storage is None
        assert d_exec.sleep_buffers is not None and d_exec.sleep_buffers._buffers == []

        # P0-7: Reject Huffman with unified_snapshot_storage, host_storage, or host_primary_group_ids.
        for extra in (
            dict(unified_snapshot_storage=True),
            dict(host_storage=injected),
            dict(host_primary_group_ids=("dsa",)),
        ):
            with pytest.raises(ValueError, match="Huffman"):
                make_host_cache_executor(
                    device_pool,
                    host_ratio=1.0,
                    io_backend="kernel",
                    huffman_config=SimpleNamespace(group_id="kda"),
                    **extra,
                )

        # P0-13 + P0-6: Fused non-HiSparse unified snapshot allocates ONE shared AoS host_storage.
        fused_exec = make_host_cache_executor(
            device_pool,
            host_ratio=1.0,
            host_register_chunk_bytes=2 << 20,
            release_host_cache_on_sleep=True,
            release_snapshot_on_sleep=True,
            snapshot_pool=snapshot_pool_req(max_retracted=2),
            slot_state_exporters=(),
            io_backend="hybrid",
            unified_snapshot_storage=True,
        )
        try:
            assert fused_exec.host_storage is not None
            assert fused_exec.snapshot_storage is fused_exec.host_storage
            assert fused_exec.snapshot_block_owners is fused_exec.block_owners
            assert fused_exec._snapshot_geometry is fused_exec._transfer_geometry
            assert fused_exec.num_snapshot_pages == 1
            assert fused_exec.sleep_buffers._buffers == [
                fused_exec.host_storage._registered_backing
            ]

            # P1-3: DMA-only L2 LoadBackOp under hybrid skips Triton/device tables/flags & MegaMoE fence.
            layout.buffers[0][1].fill_(0x6D)
            stream = torch.cuda.current_stream(device)
            with (
                patch.object(executor_module.Cache, "WriteBackOp", FakeWriteBackOp),
                patch.object(executor_module.Cache, "LoadBackOp", FakeLoadBackOp),
            ):
                fused_exec.submit_write_backs(
                    [FakeWriteBackOp(1, [0], [1], [1])],
                    prerequisite_stream=stream,
                    fence_stream=stream,
                )
                torch.cuda.synchronize()
                layout.buffers[0][2].zero_()
                with ExitStack() as stack:
                    for obj, attr in (
                        (ht, "_transfer_cache_blocks_triton"),
                        (ht.HostTransferWorkspace, "commit_block_transfers"),
                        (ht.HostTransferWorkspace, "prepare_layer_ready"),
                    ):
                        stack.enter_context(
                            patch.object(
                                obj, attr, side_effect=AssertionError(f"no {attr}")
                            )
                        )
                    fused_exec.submit_load_backs(
                        [FakeLoadBackOp(2, [0], [1], [2])], prerequisite_stream=stream
                    )
                    assert fused_exec._unretired_load_event is None
                torch.cuda.synchronize()
                assert sorted(int(e.op_id) for e in fused_exec.poll_results()) == [1, 2]
                assert layout.buffers[0][2].eq(0x6D).all()
        finally:
            fused_exec.shutdown()
            if fused_exec.host_storage is not None:
                fused_exec.host_storage.discard(synchronized=False)
