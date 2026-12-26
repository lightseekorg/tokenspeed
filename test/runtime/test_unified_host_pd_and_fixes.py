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

"""Unit & GPU tests for unified AoS HostCacheStorage PD transfers and runtime fixes."""

from __future__ import annotations

import ctypes
import gc
import http.client
import json
import logging
import mmap
from contextlib import contextmanager
from dataclasses import replace
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.unified_host_test_utils import (
    CUDA_AVAILABLE,
    ArenaPoolView,
    DmaSlotStateExporter,
    FakeLoadBackOp,
    FakeWriteBackOp,
    StubDecodePeer,
    TraceStream,
    full_spec,
    hybrid_unified_arena,
    is_hopper_plus,
    make_capacity_model,
    make_cuda_device_handle,
    make_host_cache_executor,
    make_mock_host_storage,
    make_restore_op,
    make_scheduler_config_kwargs,
    make_snapshot_op,
    make_stub_device_handle,
    make_stub_plan,
    make_stub_pool,
    make_transfer_layout,
    mock_host_alloc,
    snapshot_pool_req,
    state_spec,
    strict_no_host_sync,
    swa_spec,
)
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import tokenspeed_kernel.ops.kvcache as kvcache_ops
import tokenspeed_kernel.ops.kvcache.host_transfer as ht_mod
import torch

from tokenspeed.runtime.cache import host_allocation as host_alloc_mod
from tokenspeed.runtime.cache import host_storage as host_storage_mod
from tokenspeed.runtime.cache.host_allocation import HostDramAllocator
from tokenspeed.runtime.cache.host_storage import (
    HostCacheStorage,
    compute_host_lcm_block_bytes,
)
from tokenspeed.runtime.cache.l2 import executor as l2_exec_mod
from tokenspeed.runtime.cache.transfer import layout as transfer_layout_mod
from tokenspeed.runtime.cache.transfer.ops import HostTier
from tokenspeed.runtime.engine.scheduler_utils import (
    make_config,
    snapshot_ops_from_wire,
)
from tokenspeed.runtime.execution import device as device_module
from tokenspeed.runtime.execution import model_executor as me_mod
from tokenspeed.runtime.execution.model_executor import ModelExecutor
from tokenspeed.runtime.execution.slot_state import SlotStateLayout
from tokenspeed.runtime.layers.attention.kv_cache import arena as arena_mod
from tokenspeed.runtime.layers.attention.kv_cache.arena import (
    CacheArena,
    _host_rdma_registration_chunks,
    can_use_cute_host_byte_ops,
)
from tokenspeed.runtime.layers.attention.kv_cache.offload_config import KVOffloadPolicy
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    CacheFieldLayout,
    CacheFieldSpec,
    CachePlaneLayout,
    pack,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.storage import (
    plan_cache_storage,
)
from tokenspeed.runtime.pd.cache_protocol import (
    CacheTransferContract,
    build_arena_cache_transfer_contract,
)
from tokenspeed.runtime.pd.factory import get_kv_args
from tokenspeed.runtime.utils.server_args import ServerArgs

register_cuda_ci(est_time=30, suite="runtime-1gpu")


def _put_bootstrap_route(port: int, payload: dict) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(
            "PUT",
            "/route",
            body=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def _sync_poll_ids(executor) -> list[int]:
    torch.cuda.synchronize()
    return [int(e.op_id) for e in executor.poll_results()]


@pytest.mark.skipif(not is_hopper_plus(), reason="requires NVIDIA SM90+ CUDA")
def test_unified_host_pd_contract_and_rust_bootstrap_validation() -> None:
    from tokenspeed_engine import BootstrapServer

    with hybrid_unified_arena() as arena:
        storage = arena.unified_host_storage
        assert storage is not None
        dev_regions, all_regions = (
            arena.device_registration_regions(),
            arena.registration_regions(),
        )
        assert len(dev_regions) >= 1 and all_regions[: len(dev_regions)] == dev_regions
        assert all_regions[-1] == (
            storage._full_buffer.data_ptr(),
            storage._full_buffer.nbytes,
        )
        assert all(addr != storage._full_buffer.data_ptr() for addr, _ in dev_regions)
        assert (
            arena.size
            == (max(arena.runtime_contract.group_page_counts.values()) - 1)
            * arena.prefix_granularity
        )

        contract, base_addr = build_arena_cache_transfer_contract(arena)
        assert base_addr == dev_regions[0][0]
        g_idx = storage._group_index_by_id["full_attention"]
        packing = storage.group_packing[g_idx]
        expected_pages = storage.num_host_lcm_blocks * packing + 1

        full_group = contract.plan.group("full_attention")
        assert (
            not full_group.independent
            and full_group.cache_blocks_per_lcm_block == packing
        )
        assert full_group.page_count == expected_pages

        plane_ids = {p.plane_id for p in contract.plan.planes}
        assert {"unified_host.full_attention", "shared"} <= plane_ids
        assert not ({"host.layer.1.latent_kv", "host.layer.2.latent_kv"} & plane_ids)
        uplane = contract.plan.plane("unified_host.full_attention")
        assert (
            uplane.bytes_per_lcm_block,
            uplane.arena_offset_bytes,
            uplane.independent_size_bytes,
        ) == (storage.host_lcm_block_bytes, 0, 0)

        for f_idx, fid in enumerate(("layer.1.latent_kv", "layer.2.latent_kv")):
            field = contract.plan.field(fid)
            assert field.plane_id == "unified_host.full_attention"
            assert field.field_offset_bytes == storage.host_field_offsets[g_idx][f_idx]
            assert field.page_stride_bytes == storage.host_cache_block_bytes[g_idx]
            field_base = contract.field_addresses[fid]
            assert field_base == arena.field_address(fid)
            for pid in range(1, expected_pages):
                off = storage.host_field_offset(g_idx, pid, f_idx)
                assert (
                    field_base + pid * field.page_stride_bytes
                    == storage.host_buffer.data_ptr() + off
                )
                assert (
                    arena.field(fid)[pid].data_ptr()
                    == storage.host_buffer.data_ptr() + off
                )
                assert (
                    contract.plan.field_page_byte_offset(fid, pid)
                    == storage.host_lcm_block_bytes + off
                )

        # Simulate RDMA WRITE directly into AoS HostCacheStorage page 5.
        target_field = contract.plan.field("layer.2.latent_kv")
        probe = torch.arange(64 * 576, dtype=torch.bfloat16).view(64, 576)
        dst_addr = (
            contract.field_addresses["layer.2.latent_kv"]
            + 5 * target_field.page_stride_bytes
        )
        ctypes.memmove(dst_addr, probe.data_ptr(), probe.nbytes)
        assert torch.equal(arena.field("layer.2.latent_kv")[5], probe)
        assert torch.equal(storage.field("layer.2.latent_kv")[5], probe)
        assert arena.field("layer.1.latent_kv")[5].eq(0).all()

        all_fields = tuple(f.field_id for f in arena.plan.fields)
        kv_args = get_kv_args(
            engine_rank=0,
            gpu_id=0,
            ib_device="mlx5_0",
            token_to_kv_pool=SimpleNamespace(arena=arena),
            model_config=SimpleNamespace(
                num_attention_layers=4,
                num_key_value_heads=8,
                hf_text_config=SimpleNamespace(),
            ),
            draft_model_config=None,
            cache_fields_by_stage=(all_fields,),
            producer_fields_by_step=tuple((fid,) for fid in all_fields),
            logical_plan=arena.plan,
        )
        assert (
            kv_args.kv_data_ptr == base_addr
            and kv_args.registration_regions == all_regions
        )
        assert kv_args.cache_layout.plan == contract.plan == kv_args.wire_layout.plan
        assert kv_args.wire_layout.field_addresses is None

        def _assert_route_ok(
            wire: bytes, *, world: int, pp: int, port: int, stages: list
        ):
            srv = BootstrapServer(0, cache_layouts=True)
            try:
                status, body = _put_bootstrap_route(
                    srv.port,
                    dict(
                        role="Prefill",
                        world_size=world,
                        dp_size=1,
                        pp_size=pp,
                        rank_ip="127.0.0.1",
                        rank_port=port,
                        engine_rank=0,
                        cache_layout=wire.decode("ascii"),
                        cache_fields_by_stage=stages,
                    ),
                )
                assert (
                    status == 200
                ), f"ts-pd rejected unified contract: {status} {body!r}"
            finally:
                srv.close()

        _assert_route_ok(
            kv_args.wire_layout.to_wire_bytes(),
            world=1,
            pp=1,
            port=19000,
            stages=[list(all_fields)],
        )

        page_bytes = 64 * 576 * 2
        bad_pp = replace(
            arena.plan,
            planes=(
                *arena.plan.planes,
                CachePlaneLayout(
                    "host.layer.9.latent_kv",
                    0,
                    arena.plan.arena_bytes,
                    arena.plan.group("full_attention").page_count * page_bytes,
                ),
            ),
            fields=(
                *arena.plan.fields,
                CacheFieldLayout(
                    "full_attention",
                    "layer.9.latent_kv",
                    "host.layer.9.latent_kv",
                    (64, 576),
                    "bfloat16",
                    0,
                    page_bytes,
                ),
            ),
        )
        with pytest.raises(ValueError, match="missing from unified_host_storage"):
            arena.pd_memory_plan(bad_pp)

        extra_dev = CachePlaneLayout(
            "offstage.swa", page_bytes * 2, arena.plan.arena_bytes, 0
        )
        pp_logical = replace(
            arena.plan,
            lcm_block_bytes=arena.plan.lcm_block_bytes + extra_dev.bytes_per_lcm_block,
            planes=(*arena.plan.planes, extra_dev),
            fields=(
                *arena.plan.fields,
                CacheFieldLayout(
                    "draft_swa",
                    "layer.9.swa_kv",
                    "offstage.swa",
                    (64, 576),
                    "bfloat16",
                    0,
                    page_bytes,
                ),
            ),
        )
        pp_pd_plan = arena.pd_memory_plan(pp_logical)
        assert pp_pd_plan.field("layer.9.swa_kv").plane_id == "offstage.swa"
        pp_wire = CacheTransferContract(
            plan=pp_pd_plan, group_specs=arena.cache_group_specs
        ).to_wire_bytes()
        _assert_route_ok(
            pp_wire,
            world=2,
            pp=2,
            port=19001,
            stages=[list(all_fields), ["layer.9.swa_kv"]],
        )


def test_host_primary_glm53_4kib_alignment_and_sub16b_field_padding() -> None:
    glm_layout = make_transfer_layout(
        [("full", [(f"layer.{i}.kv", 27_808) for i in range(30)])], num_lcm_blocks=2
    )
    glm_specs = (full_spec("full", 64),)
    assert (
        compute_host_lcm_block_bytes(
            glm_layout,
            group_specs=glm_specs,
            block_alignment=1,
            host_primary_group_ids=("full",),
        )
        == 835_584
    )
    storage = make_mock_host_storage(
        glm_layout,
        glm_specs,
        num_host_lcm_blocks=2,
        block_alignment=1,
        register_chunk_bytes=128 << 20,
        host_primary_group_ids=("full",),
    )
    assert (
        storage.host_cache_block_bytes == (835_584,)
        and storage.host_lcm_block_bytes == 835_584
    )
    assert (
        0 < storage.register_chunk_bytes <= (128 << 20)
        and storage.register_chunk_bytes % 835_584 == 0
    )

    sub16 = make_transfer_layout(
        [
            (
                "hp",
                [("hp_meta0", 10), ("hp_kv0", 64), ("hp_meta1", 5), ("hp_kv1", 128)],
            ),
            (
                "dev",
                [
                    ("dev_meta0", 10),
                    ("dev_kv0", 64),
                    ("dev_meta1", 5),
                    ("dev_kv1", 128),
                ],
            ),
        ],
        num_lcm_blocks=2,
    )
    small = make_mock_host_storage(
        sub16,
        (full_spec("hp", 8), state_spec("dev")),
        num_host_lcm_blocks=2,
        block_alignment=1,
        host_primary_group_ids=("hp",),
    )
    assert small.host_field_offsets == ((0, 16, 80, 96), (0, 10, 74, 79))
    assert small.host_cache_block_bytes == (224, 207)


def test_prepare_kv_release_drains_l2_streams_before_host_release() -> None:
    trace: list = []
    l2 = SimpleNamespace(
        write_stream=TraceStream("l2.write_stream", trace),
        load_stream=TraceStream("l2.load_stream", trace),
    )
    peer = StubDecodePeer(trace)
    make_stub_device_handle(trace, l2=l2, kv_transfer=peer).prepare_kv_release()
    assert trace == [
        "arena.synchronize",
        "l2.write_stream.synchronize",
        "l2.load_stream.synchronize",
        "device.synchronize",
        "peer.deregister",
        ("arena.release_host_storage", True),
    ]
    trace.clear()
    make_stub_device_handle(
        trace, l2=SimpleNamespace(), kv_transfer=peer
    ).prepare_kv_release()
    assert trace == [
        "arena.synchronize",
        "device.synchronize",
        "peer.deregister",
        ("arena.release_host_storage", True),
    ]


def test_host_copies_and_host_zero_pages_are_async_on_cuda_with_cycle_fallback() -> (
    None
):
    trace: list = []
    host_buf = torch.full((256,), 7, dtype=torch.uint8)
    waves_state = [([[(0, 64, 32)]], False)]
    fake_storage = SimpleNamespace(
        host_buffer=host_buf,
        copy_byte_range_waves=lambda p: (
            trace.append(("copy_byte_range_waves", list(p))),
            waves_state[0],
        )[1],
        copy_blocks=lambda p: trace.append(("copy_blocks", list(p))),
        zero_blocks=lambda ids: trace.append(("zero_blocks", list(ids))),
        block_byte_ranges=lambda ids: (
            trace.append(("block_byte_ranges", list(ids))),
            [(16, 32), (64, 32)],
        )[1],
    )
    l2 = SimpleNamespace(
        host_primary_group_ids=frozenset({"full_attention"}),
        host_storage=fake_storage,
        write_stream=TraceStream("l2.write_stream", trace),
        load_stream=TraceStream("l2.load_stream", trace),
        submit_write_backs=lambda ops, **kw: trace.append("l2.submit_write_backs"),
        submit_load_backs=lambda ops, **kw: trace.append("l2.submit_load_backs"),
        poll_results=lambda: [],
    )
    offload = SimpleNamespace(
        write_stream=TraceStream("offload.write_stream", trace),
        prefetch_stream=TraceStream("offload.prefetch_stream", trace),
    )
    handle = make_stub_device_handle(trace, device="cuda:0", l2=l2, offload=offload)
    plan_zero = make_stub_plan(
        pages_to_zero={"full_attention": np.array([1, 2], dtype=np.int32)}
    )
    plan_copy = make_stub_plan(
        host_copies={"full_attention": np.array([[2, 3], [1, 2]], dtype=np.int32)}
    )
    pre_waits = [
        "default_stream.wait_stream(execution_stream)",
        "default_stream.wait_stream(offload.write_stream)",
        "default_stream.wait_stream(offload.prefetch_stream)",
        "with_stream(default_stream)",
    ]
    drain = [
        "execution_stream.synchronize",
        "arena.synchronize",
        "l2.write_stream.synchronize",
        "l2.load_stream.synchronize",
    ]

    # 1) host_zero_pages on Hopper+ CUDA: ZERO CPU sync, no wait on l2 streams.
    with (
        strict_no_host_sync(),
        patch.object(device_module, "_can_use_cute_host_byte_ops", return_value=True),
        patch.object(
            device_module,
            "zero_byte_ranges",
            side_effect=lambda b, r, *, device: trace.append(
                ("zero_byte_ranges", b.data_ptr(), r, device)
            ),
        ),
    ):
        handle.execute(plan_zero, planned=None, cache_ops=())
    assert not any(isinstance(ev, str) and ev.endswith(".synchronize") for ev in trace)
    assert trace == [
        ("block_byte_ranges", ["full_attention"]),
        *pre_waits,
        ("zero_byte_ranges", host_buf.data_ptr(), [(16, 32), (64, 32)], "cuda:0"),
        "execution_stream.wait_stream(default_stream)",
        "l2.submit_load_backs",
    ]

    # 2) Acyclic host_copies on Hopper+ CUDA: ZERO CPU sync, downstream waits on l2 + execution_stream.
    trace.clear()
    waves_state[0] = ([[(64, 128, 32)], [(0, 64, 32)]], False)
    with (
        strict_no_host_sync(),
        patch.object(device_module, "_can_use_cute_host_byte_ops", return_value=True),
        patch.object(
            device_module,
            "copy_byte_ranges",
            side_effect=lambda b, r, *, device: trace.append(
                ("copy_byte_ranges", b.data_ptr(), r, device)
            ),
        ),
    ):
        handle.execute(plan_copy, planned=None, cache_ops=())
    assert not any(isinstance(ev, str) and ev.endswith(".synchronize") for ev in trace)
    assert trace == [
        ("copy_byte_range_waves", ["full_attention"]),
        *pre_waits,
        ("copy_byte_ranges", host_buf.data_ptr(), [(64, 128, 32)], "cuda:0"),
        ("copy_byte_ranges", host_buf.data_ptr(), [(0, 64, 32)], "cuda:0"),
        "l2.write_stream.wait_stream(default_stream)",
        "l2.load_stream.wait_stream(default_stream)",
        "execution_stream.wait_stream(default_stream)",
        "l2.submit_load_backs",
    ]

    # 3) Cyclic host_copies on Hopper+ CUDA: drains streams + CPU copy_blocks.
    trace.clear()
    waves_state[0] = ([], True)
    with patch.object(device_module, "_can_use_cute_host_byte_ops", return_value=True):
        handle.execute(plan_copy, planned=None, cache_ops=())
    assert trace == [
        ("copy_byte_range_waves", ["full_attention"]),
        *drain,
        ("copy_blocks", ["full_attention"]),
        "l2.submit_load_backs",
    ]

    # 4) Non-Hopper GPU: drains streams + CPU fallback without touching CuTeDSL.
    waves_state[0] = ([[(0, 64, 32)]], False)
    with (
        patch.object(device_module, "_can_use_cute_host_byte_ops", return_value=False),
        patch.object(
            device_module, "zero_byte_ranges", side_effect=AssertionError("no CuTeDSL")
        ),
        patch.object(
            device_module, "copy_byte_ranges", side_effect=AssertionError("no CuTeDSL")
        ),
    ):
        for plan, expected_op in (
            (plan_zero, ("zero_blocks", ["full_attention"])),
            (plan_copy, ("copy_blocks", ["full_attention"])),
        ):
            trace.clear()
            handle.execute(plan, planned=None, cache_ops=())
            assert trace == [*drain, expected_op, "l2.submit_load_backs"]

    # 5) CPU device: direct CPU paths.
    handle_cpu = make_stub_device_handle(trace, device="cpu", l2=l2, offload=offload)
    for plan, expected_op in (
        (plan_zero, ("zero_blocks", ["full_attention"])),
        (plan_copy, ("copy_blocks", ["full_attention"])),
    ):
        trace.clear()
        handle_cpu.execute(plan, planned=None, cache_ops=())
        assert trace == [expected_op, "l2.submit_load_backs"]

    # 6) Upstream #5065 ordering: state_commit_fence records on execution_stream AFTER
    #    both host_copies and Device copy_cache_pages, and BEFORE Device/Host zeroing.
    trace.clear()
    plan_fence = make_stub_plan(
        host_copies={"full_attention": np.array([[1, 2]], dtype=np.int32)},
        pages_to_copy={"kda": np.array([[1, 2]], dtype=np.int32)},
        pages_to_zero={
            "kda": np.array([3], dtype=np.int32),
            "full_attention": np.array([4], dtype=np.int32),
        },
        state_commit_fence=99,
    )
    handle_cpu.execute(plan_fence, planned=None, cache_ops=())
    assert trace == [
        ("copy_blocks", ["full_attention"]),
        ("copy_cache_pages", ["kda"]),
        "event.record(execution_stream)",
        ("zero_cache_pages", ["kda"]),
        ("zero_blocks", ["full_attention"]),
        "l2.submit_load_backs",
    ]
    assert [int(ev.op_id) for ev in handle_cpu.poll_cache_results()] == [99]


@pytest.mark.skipif(not is_hopper_plus(), reason="requires NVIDIA SM90+ CUDA")
def test_host_zero_pages_cuda_real_async_zero_byte_ranges_no_host_sync() -> None:
    with hybrid_unified_arena() as arena:
        storage = arena.unified_host_storage
        assert storage is not None
        f1, f2 = storage.field("layer.1.latent_kv"), storage.field("layer.2.latent_kv")
        f1[1].fill_(3.5)
        f2[1].fill_(-2.25)
        f1[2].fill_(7.0)
        f2[2].fill_(9.0)
        l2 = SimpleNamespace(
            host_primary_group_ids=frozenset({"full_attention"}),
            host_storage=storage,
            write_stream=torch.cuda.Stream(device="cuda:0"),
            load_stream=torch.cuda.Stream(device="cuda:0"),
            submit_write_backs=lambda *a, **kw: None,
            submit_load_backs=lambda *a, **kw: None,
        )
        handle, default_stream, _ = make_cuda_device_handle(arena=arena, l2=l2)
        handle.execute(
            make_stub_plan(
                pages_to_zero={"full_attention": np.array([3], dtype=np.int32)}
            ),
            planned=None,
            cache_ops=(),
        )
        default_stream.synchronize()
        with strict_no_host_sync():
            handle.execute(
                make_stub_plan(
                    pages_to_zero={"full_attention": np.array([1], dtype=np.int32)}
                ),
                planned=None,
                cache_ops=(),
            )
        default_stream.synchronize()
        assert f1[1].eq(0).all() and f2[1].eq(0).all()
        assert f1[2].eq(7.0).all() and f2[2].eq(9.0).all()


def test_server_args_rejects_memory_saver_with_kv_offload_and_l3_backend() -> None:
    offload_cfg = dict(layers=[1, 3], hot_tokens=4096, host_gb=1.5, overlap=True)
    common = dict(
        model="x",
        disaggregation_mode="null",
        enable_memory_saver=True,
        weight_memory_policy="cpu_backup",
        enable_kvstore=True,
        kv_offload_config=offload_cfg,
    )
    with pytest.raises(ValueError, match="kvstore-storage-backend"):
        ServerArgs(**common, kvstore_storage_backend="mooncake")
    args = ServerArgs(**common)
    assert args.enable_memory_saver and args.kv_offload_config == offload_cfg


def test_can_use_cute_host_byte_ops_platform_gating() -> None:
    assert not can_use_cute_host_byte_ops(
        "cpu"
    ) and not device_module._can_use_cute_host_byte_ops("cpu")
    with patch.object(
        device_module,
        "current_platform",
        return_value=SimpleNamespace(is_hopper_plus=True),
    ):
        with patch.object(torch.version, "hip", None):
            assert device_module._can_use_cute_host_byte_ops("cuda:0") is True
        with patch.object(torch.version, "hip", "6.2"):
            assert not device_module._can_use_cute_host_byte_ops("cuda:0")
            assert not can_use_cute_host_byte_ops("cuda:0")
    with (
        patch.object(
            device_module,
            "current_platform",
            return_value=SimpleNamespace(is_hopper_plus=False),
        ),
        patch.object(torch.version, "hip", None),
    ):
        assert not device_module._can_use_cute_host_byte_ops("cuda:0")


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA")
def test_unified_arena_zero_blocks_and_copy_blocks_no_keyerror_and_partition() -> None:
    with hybrid_unified_arena() as arena:
        storage = arena.unified_host_storage
        assert storage is not None
        g_idx = storage._group_index_by_id["full_attention"]
        assert (
            arena._zero_field_tables["full_attention"][0]
            == storage.num_host_lcm_blocks * storage.group_packing[g_idx] + 1
        )

        kda_f = arena.field("layer.0.recurrent_state")
        f1, f2 = storage.field("layer.1.latent_kv"), storage.field("layer.2.latent_kv")
        kda_f[1].fill_(3.0)
        kda_f[2].fill_(5.0)
        f1[1].fill_(1.5)
        f2[1].fill_(2.5)
        f1[2].fill_(7.5)
        f2[2].fill_(8.5)
        torch.cuda.synchronize()

        arena.zero_blocks({"kda_state": np.array([1], dtype=np.int32)})
        torch.cuda.synchronize()
        assert kda_f[1].eq(0).all() and kda_f[2].eq(5.0).all()

        arena.copy_blocks({"full_attention": np.array([[1, 3]], dtype=np.int32)})
        torch.cuda.synchronize()
        assert f1[3].eq(1.5).all() and f2[3].eq(2.5).all()

        arena.copy_blocks({"full_attention": np.array([[1, 0]], dtype=np.int32)})
        torch.cuda.synchronize()
        assert f1[0].eq(1.5).all()

        arena.zero_blocks(
            {
                "kda_state": np.array([2], dtype=np.int32),
                "full_attention": np.array([0, 3], dtype=np.int32),
            }
        )
        torch.cuda.synchronize()
        assert (
            kda_f[2].eq(0).all()
            and f1[0].eq(0).all()
            and f1[3].eq(0).all()
            and f2[3].eq(0).all()
        )
        assert f1[2].eq(7.5).all() and f2[2].eq(8.5).all()


def test_model_executor_warmup_skips_host_primary_and_warms_parent0() -> None:
    calls: list = []
    fake_storage = SimpleNamespace(
        host_primary_group_ids=("full_attention",),
        has_null_parent=True,
        _full_buffer=SimpleNamespace(is_pinned=lambda: True, data_ptr=lambda: 0x100000),
        host_buffer=SimpleNamespace(data_ptr=lambda: 0x104000),
        host_lcm_block_bytes=16384,
        host_cache_block_bytes=(4096, 1024),
    )
    arena = SimpleNamespace(
        unified_host_storage=fake_storage,
        cache_group_page_counts={"dsa_index": 8, "full_attention": 32},
        cache_group_specs=(
            SimpleNamespace(group_id="dsa_index"),
            SimpleNamespace(group_id="full_attention"),
        ),
        copy_blocks=lambda p: calls.append(("arena.copy_blocks", sorted(p))),
        zero_blocks=lambda p: calls.append(("arena.zero_blocks", sorted(p))),
    )
    noop = lambda *a, **kw: None
    stub_exec = SimpleNamespace(
        device="cuda:0",
        config=SimpleNamespace(decode_only_attention=True, prefill_only=True),
        token_to_kv_pool=SimpleNamespace(arena=arena),
        draft_token_to_kv_pool=None,
        input_buffers=SimpleNamespace(
            state_write_padding_pool_index=0, input_lengths_buf=[0], warmup_kernels=noop
        ),
        runtime_states=SimpleNamespace(
            valid_cache_lengths=None,
            ngram_accepted_tokens=None,
            warmup_admission_kernels=noop,
            apply_stop_conditions=noop,
        ),
        sampling_backend=SimpleNamespace(warmup_sampling_offsets=noop),
        drafter=None,
    )
    with (
        patch.object(arena_mod, "can_use_cute_host_byte_ops", return_value=True),
        patch.object(
            kvcache_ops,
            "copy_byte_ranges",
            side_effect=lambda _b, r, *, device: calls.append(
                ("copy_byte_ranges", r, device)
            ),
        ),
        patch.object(
            kvcache_ops,
            "zero_byte_ranges",
            side_effect=lambda _b, r, *, device: calls.append(
                ("zero_byte_ranges", r, device)
            ),
        ),
        patch.object(me_mod, "expand_block_table_rows", noop),
        patch.object(me_mod, "advance_accepted_frontier", noop),
        patch.object(torch, "tensor", return_value=SimpleNamespace()),
        patch.object(torch, "zeros", return_value=SimpleNamespace()),
        patch.object(
            torch, "ones", return_value=SimpleNamespace(clone=lambda: SimpleNamespace())
        ),
        patch.object(torch, "full", return_value=SimpleNamespace()),
    ):
        ModelExecutor._warmup_runtime_and_scheduler_kernels(stub_exec)
    assert calls == [
        ("arena.copy_blocks", ["dsa_index"]),
        ("arena.zero_blocks", ["dsa_index"]),
        ("copy_byte_ranges", [(0, 16, 16)], "cuda:0"),
        ("zero_byte_ranges", [(0, 16384)], "cuda:0"),
    ]


def test_unified_host_sleep_wake_ownership_kv_pause_and_full_sleep() -> None:
    def _harness(*, l2_on: bool, release_on_sleep: bool):
        trace: list = []
        state = {"released": False}

        def _release(*, synchronized=False):
            state["released"] = True
            trace.append(("arena.release_host_storage", synchronized))

        def _restore():
            if state["released"]:
                state["released"] = False
                trace.append("arena.restore_host_storage->restored")
                return {"unified_host_storage"}
            trace.append("arena.restore_host_storage->noop")
            return set()

        arena = SimpleNamespace(
            offload=None,
            unified_host_storage=SimpleNamespace(tag="unified"),
            synchronize=lambda: trace.append("arena.synchronize"),
            release_host_storage=_release,
            restore_host_storage=_restore,
        )
        pool = SimpleNamespace(
            arena=arena,
            clear_kv_buffers=lambda *, freshly_restored_host_regions=frozenset(): trace.append(
                ("pool.clear_kv_buffers", sorted(freshly_restored_host_regions))
            ),
        )
        l2 = SimpleNamespace(
            write_stream=TraceStream("l2.write_stream", trace),
            load_stream=TraceStream("l2.load_stream", trace),
        )
        handle = make_stub_device_handle(
            trace,
            l2=l2,
            kv_transfer=StubDecodePeer(trace),
            pool=pool,
            l2_tier_enabled=l2_on,
            release_host_cache_on_sleep=release_on_sleep,
        )
        handle._external_weight_controllers = lambda: [
            SimpleNamespace(
                release_storage=lambda *, backup: trace.append(
                    ("weight_controller.release", backup)
                ),
                resume_storage=lambda *, backup: trace.append(
                    ("weight_controller.resume", backup)
                ),
            )
        ]
        adapter = SimpleNamespace(
            pause=lambda *, tag: trace.append(("adapter.pause", tag)),
            resume=lambda *, tag: trace.append(("adapter.resume", tag)),
        )
        return handle, state, adapter, trace

    # Cases 1 & 2: L2 ON, KV-only pause preserves L2 regardless of release_host_cache_on_sleep!
    for rel_flag in (False, True):
        h, st, _, tr = _harness(l2_on=True, release_on_sleep=rel_flag)
        h.prepare_kv_release()
        assert not st["released"] and ("arena.release_host_storage", True) not in tr
        restored = h.before_kv_resume()
        assert restored == set()
        if not rel_flag:
            h.rollback_kv_resume_host()
            assert not st["released"]
        h.finish_kv_resume(
            synchronize_before_registration=False,
            freshly_restored_host_regions=restored,
        )
        assert (
            "pool.clear_kv_buffers",
            ["unified_host_storage"],
        ) in tr and "peer.register" in tr

    # Case 3: L2 ON + release_host_cache_on_sleep=True, FULL sleep -> releases in release_weights.
    h, st, ad, tr = _harness(l2_on=True, release_on_sleep=True)
    h.prepare_kv_release()
    h.release_weights(ad)
    assert st["released"]
    assert (
        tr.index("peer.deregister")
        < tr.index(("arena.release_host_storage", True))
        < tr.index(("weight_controller.release", True))
    )
    h.resume_weights(ad)
    assert st["released"]
    assert h.before_kv_resume() == {"unified_host_storage"} and not st["released"]
    h.rollback_kv_resume_host()
    assert st["released"]
    restored = h.before_kv_resume()
    assert restored == {"unified_host_storage"}
    h.finish_kv_resume(
        synchronize_before_registration=False, freshly_restored_host_regions=restored
    )
    assert ("pool.clear_kv_buffers", ["unified_host_storage"]) in tr

    # Case 4: L2 OFF -> prepare_kv_release releases unified_host_storage after PD deregister.
    h, st, _, tr = _harness(l2_on=False, release_on_sleep=False)
    h.prepare_kv_release()
    assert st["released"] and tr.index("peer.deregister") < tr.index(
        ("arena.release_host_storage", True)
    )
    restored = h.before_kv_resume()
    assert restored == {"unified_host_storage"}
    h.finish_kv_resume(
        synchronize_before_registration=False, freshly_restored_host_regions=restored
    )
    assert ("pool.clear_kv_buffers", ["unified_host_storage"]) in tr


def test_arena_allocate_unified_host_storage_passes_ranks_per_numa_node() -> None:
    captured: dict = {}

    class _FakeAlloc:
        def __init__(self, **kw):
            captured.update(kw)

        def resolve_num_lcm_blocks(self, **kw):
            return SimpleNamespace(num_host_lcm_blocks=16)

    fake_arena = CacheArena.__new__(CacheArena)
    fake_arena.device, fake_arena.plan, fake_arena.storage_plan = (
        "cuda:0",
        SimpleNamespace(fields=()),
        SimpleNamespace(),
    )
    fake_arena.offload_config = SimpleNamespace(
        independent_group_ids=("full_attention",), host_budget_bytes=200 << 30
    )
    sentinel = object()
    with (
        patch.object(
            host_alloc_mod, "ranks_on_numa_node", return_value=4
        ) as mock_ranks,
        patch.object(host_alloc_mod, "HostDramAllocator", _FakeAlloc),
        patch.object(
            transfer_layout_mod, "layout_from_storage_regions", return_value=object()
        ),
        patch.object(
            host_storage_mod, "compute_host_lcm_block_bytes", return_value=1 << 20
        ),
        patch.object(host_storage_mod, "compute_host_group_packing", return_value=(4,)),
        patch.object(host_storage_mod, "HostCacheStorage", return_value=sentinel),
    ):
        res = fake_arena._allocate_unified_host_storage(
            allocated_regions={},
            cache_group_specs=(SimpleNamespace(group_id="full_attention"),),
            host_node=0,
            register_host=True,
            block_alignment=4096,
            register_chunk_bytes=128 << 20,
            register_serialize=False,
            host_headroom_bytes=10 << 30,
            nprocs_per_node=8,
            world_cpu_group=object(),
        )
    assert res is sentinel and mock_ranks.call_count == 1
    assert captured["nprocs_per_node"] == 8 and captured["ranks_per_numa_node"] == 4


def test_fused_non_hisparse_unified_snapshots_and_decode_l2_off_reserve() -> None:
    derived = snapshot_pool_req(max_retracted=8, tail=2)
    base_kw = dict(
        unified_host_storage=None,
        enable_kvstore=True,
        snapshot_pool=derived,
        huffman_config=None,
        shared_l2_config=None,
    )
    assert device_module._use_unified_snapshot_storage(**base_kw)
    for overrides in (
        dict(snapshot_pool=snapshot_pool_req(host_gb=2.0, max_retracted=8)),
        dict(snapshot_pool=snapshot_pool_req(ratio=0.0, max_retracted=0)),
        dict(huffman_config=object()),
        dict(shared_l2_config="{}"),
        dict(release_snapshot_on_sleep=True, release_host_cache_on_sleep=False),
    ):
        assert not device_module._use_unified_snapshot_storage(
            **{**base_kw, **overrides}
        )

    fake_l2 = SimpleNamespace(
        unified_snapshot_storage=True,
        host_storage=SimpleNamespace(num_host_lcm_blocks=64),
    )
    assert (
        device_module._compute_retraction_parent_reserve(
            host_cache_executor=fake_l2, snapshot_pool=derived, l2_tier=True
        )
        == 2
    )

    cfg = make_config(**make_scheduler_config_kwargs(), retraction_parent_reserve=2)
    assert (cfg.num_snapshot_pages, cfg.max_retracted_requests, cfg.num_host_pages) == (
        1,
        8,
        65,
    )
    with pytest.raises(ValueError, match="slot-state rows go together"):
        make_config(**make_scheduler_config_kwargs(disable_l2_cache=True))

    specs = (
        full_spec("full_attention"),
        full_spec("dsa_index"),
        state_spec("linear_attention"),
    )
    packing = {"full_attention": 8, "dsa_index": 16, "linear_attention": 1}
    contract = SimpleNamespace(
        group_specs=specs,
        prefix_granularity=16,
        independent_group_ids=frozenset({"full_attention"}),
    )
    args = SimpleNamespace(
        enable_kvstore=False,
        retraction_snapshot_host_gb=0.0,
        retraction_snapshot_ratio=None,
        retraction_snapshot_max_requests=8,
        disaggregation_mode="decode",
        chunked_prefill_size=2048,
        enable_prefix_caching=True,
    )
    req = device_module._retraction_pool_request(
        args,
        contract,
        host_group_packing=packing,
        max_batch_size=8,
        max_resident_requests=8,
        max_context_len=8192,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
        has_unified_host_storage=True,
    )
    model = make_capacity_model(
        specs, packing, prefix_granularity=16, max_bs=8, max_tokens=2048, max_ctx=8192
    )
    expected = int(
        model.lcm_blocks_needed_for(
            [max(1, int(p)) for p in model.single_request_group_pages(8192)]
        )
    )
    assert expected > 1 and req.tail_lcm_blocks_per_request == expected
    fake_d = SimpleNamespace(
        unified_snapshot_storage=True,
        host_storage=SimpleNamespace(num_host_lcm_blocks=512),
    )
    assert (
        device_module._compute_retraction_parent_reserve(
            host_cache_executor=fake_d, snapshot_pool=req, l2_tier=False
        )
        == expected
    )


def test_unified_host_rdma_registration_chunks_and_kvstore_sizing_warning(
    caplog,
) -> None:
    parent_bytes, base = 56 << 20, 0x7F00_0000_0000
    assert _host_rdma_registration_chunks(base, 10 * parent_bytes, parent_bytes) == (
        (base, 10 * parent_bytes),
    )
    large_total = 4000 * parent_bytes
    chunks = _host_rdma_registration_chunks(base, large_total, parent_bytes)
    assert len(chunks) > 1 and sum(s for _, s in chunks) == large_total
    cursor = base
    for idx, (addr, size) in enumerate(chunks):
        assert (
            addr == cursor
            and 0 < size <= (4 << 30)
            and size % parent_bytes == 0
            and size % mmap.PAGESIZE == 0
        )
        if idx < len(chunks) - 1:
            assert (addr + size - base) % parent_bytes == 0
        cursor += size

    args_def = SimpleNamespace(kvstore_size=0, kvstore_ratio=ServerArgs.kvstore_ratio)
    args_ratio = SimpleNamespace(kvstore_size=0, kvstore_ratio=4.0)
    args_size = SimpleNamespace(
        kvstore_size=128, kvstore_ratio=ServerArgs.kvstore_ratio
    )
    with caplog.at_level(logging.WARNING, logger=device_module.logger.name):
        device_module._warn_if_unified_host_kvstore_sizing_ignored(
            args_def, unified_host_storage=object()
        )
        device_module._warn_if_unified_host_kvstore_sizing_ignored(
            args_ratio, unified_host_storage=None
        )
        assert not caplog.records
        device_module._warn_if_unified_host_kvstore_sizing_ignored(
            args_ratio, unified_host_storage=object()
        )
        device_module._warn_if_unified_host_kvstore_sizing_ignored(
            args_size, unified_host_storage=object()
        )
    assert len(caplog.records) == 2 and all(
        "Unified HostPool is active" in r.message for r in caplog.records
    )


def test_host_storage_copy_byte_range_waves_acyclic_cyclic_and_validation() -> None:
    if not CUDA_AVAILABLE:
        pytest.skip("requires CUDA pinned host allocation")
    layout = make_transfer_layout(
        [("full", [("f0", 0, 64)])],
        num_lcm_blocks=16,
        buffers=(torch.empty(16 * 64, dtype=torch.uint8, device="cuda"),),
    )
    storage = HostCacheStorage(
        layout,
        group_specs=(full_spec("full"),),
        num_host_lcm_blocks=16,
        block_alignment=16,
        align_host_buffer=False,
        register_chunk_bytes=0,
        register_serialize=False,
        numa_node=None,
    )
    waves, has_cycle = storage.copy_byte_range_waves(
        {"full": np.array([[1, 2], [2, 3], [3, 4]], dtype=np.int32)}
    )
    assert not has_cycle and waves == [[(128, 192, 64)], [(64, 128, 64)], [(0, 64, 64)]]
    assert storage.copy_byte_range_waves(
        {"full": np.array([[1, 2], [2, 1]], dtype=np.int32)}
    ) == ([], True)
    for idx, val in enumerate((0x11, 0x22, 0x33, 0x44)):
        storage.host_buffer[idx * 64 : (idx + 1) * 64].fill_(val)
    mixed = {"full": np.array([[3, 4], [1, 2], [2, 1]], dtype=np.int32)}
    assert storage.copy_byte_range_waves(mixed) == ([[(128, 192, 64)]], True)
    storage.copy_blocks(mixed)
    assert (
        storage.host_buffer[0:64].eq(0x22).all()
        and storage.host_buffer[64:128].eq(0x11).all()
    )
    assert storage.host_buffer[192:256].eq(0x33).all()
    with pytest.raises(ValueError, match="overlapping destination"):
        storage.copy_byte_range_waves({"full": np.array([[1, 3], [2, 3]])})
    with pytest.raises(ValueError, match="onto itself"):
        storage.copy_byte_range_waves({"full": np.array([[2, 2]])})


@pytest.mark.skipif(not is_hopper_plus(), reason="requires NVIDIA SM90+ CUDA")
def test_device_handle_async_host_copies_no_host_sync_and_same_plan_snapshot_order() -> (
    None
):
    with hybrid_unified_arena() as arena:
        storage = arena.unified_host_storage
        assert storage is not None
        slot_state = DmaSlotStateExporter()
        l2 = make_host_cache_executor(
            ArenaPoolView(arena),
            host_ratio=1.0,
            snapshot_pool=snapshot_pool_req(max_retracted=2),
            slot_state_exporters=(slot_state,),
            block_alignment=1,
            host_storage=storage,
            unified_snapshot_storage=True,
            host_primary_group_ids=("full_attention",),
        )
        handle, default_stream, _ = make_cuda_device_handle(arena=arena, l2=l2)
        handle.execute(
            make_stub_plan(
                host_copies={"full_attention": np.array([[5, 6]], dtype=np.int32)}
            ),
            planned=None,
            cache_ops=(),
        )
        default_stream.synchronize()

        f1, f2 = storage.field("layer.1.latent_kv"), storage.field("layer.2.latent_kv")
        src1_f1, src1_f2 = torch.randn_like(f1[1]), torch.randn_like(f2[1])
        src2_f1, src2_f2 = torch.randn_like(f1[2]), torch.randn_like(f2[2])
        f1[1].copy_(src1_f1)
        f2[1].copy_(src1_f2)
        f1[2].copy_(src2_f1)
        f2[2].copy_(src2_f2)

        kda_dev = arena.field("layer.0.recurrent_state")
        kda_expected = torch.full_like(kda_dev[1], 1.75)
        kda_dev[1].copy_(kda_expected)
        slot_state.rows[1].copy_(torch.tensor([11, 22, 33, 44], dtype=torch.int32))
        torch.cuda.synchronize()

        with torch.cuda.stream(default_stream):
            torch.cuda._sleep(30_000_000)

        plan = make_stub_plan(
            host_copies={"full_attention": np.array([[1, 2], [2, 3]], dtype=np.int32)}
        )
        kda_gid = next(
            i for i, g in enumerate(l2.layout.groups) if g.group_id == "kda_state"
        )
        with strict_no_host_sync():
            handle.execute(
                plan,
                planned=None,
                cache_ops=(
                    make_snapshot_op(77, [(kda_gid, 1, 1)], source_pinned=True),
                ),
            )
        assert _sync_poll_ids(l2) == [77]
        assert torch.equal(f1[3], src2_f1) and torch.equal(f2[3], src2_f2)
        assert torch.equal(f1[2], src1_f1) and torch.equal(f2[2], src1_f2)
        off = storage.host_field_offset(kda_gid, 1, 0)
        nbytes = kda_expected.numel() * kda_expected.element_size()
        assert torch.equal(
            storage.host_buffer[off : off + nbytes]
            .view(kda_expected.dtype)
            .view(kda_expected.shape),
            kda_expected.cpu(),
        )


def test_snapshot_ops_from_wire_handles_optional_source_pinned() -> None:
    legacy = SimpleNamespace(
        op_ids=[10, 11],
        request_ids=["a", "b"],
        request_pool_indices=[1, 2],
        snapshot_slots=[1, 2],
        group_ids=[[0], [0]],
        src_pages=[[1], [2]],
        dst_pages=[[1], [2]],
    )
    assert [
        o.source_pinned
        for o in snapshot_ops_from_wire(legacy, request_admission=lambda _r: 100)
    ] == [False, False]
    pinned = SimpleNamespace(
        **{**vars(legacy), "op_ids": [20, 21], "source_pinned": [True, False]}
    )
    assert [
        o.source_pinned
        for o in snapshot_ops_from_wire(pinned, request_admission=lambda _r: 200)
    ] == [True, False]
    with pytest.raises(ValueError, match="ragged"):
        snapshot_ops_from_wire(
            SimpleNamespace(**{**vars(pinned), "source_pinned": [True]}),
            request_admission=lambda _r: 200,
        )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA")
def test_snapshot_source_pinned_and_restore_pure_dma_megamoe_overlap() -> None:
    class _NonContigExp(DmaSlotStateExporter):
        def __init__(self) -> None:
            self._cpu = False
            self.strided = torch.zeros((3, 4, 4), dtype=torch.int32, device="cuda")

        def slot_state_rows(self, slot: int) -> list[torch.Tensor]:
            return [self.strided[:, slot]]

    class _KernelExp(DmaSlotStateExporter):
        import_uses_kernel = export_uses_kernel = True

    dma_exp, strided_exp, kernel_exp = (
        DmaSlotStateExporter(),
        _NonContigExp(),
        _KernelExp(),
    )
    for exp, expect in ((dma_exp, False), (strided_exp, True), (kernel_exp, True)):
        lay = SlotStateLayout((exp,))
        assert lay.uses_kernel_import is expect and lay.uses_kernel_export is expect

    def _make_exec(exporter):
        dev = torch.full((128,), 0xCC, dtype=torch.uint8, device="cuda")
        layout = make_transfer_layout(
            [("full", [("layer.0.k", 0, 8, 16, 4)])], buffers=(dev,)
        )
        return (
            make_host_cache_executor(
                make_stub_pool(layout, (full_spec("full"),)),
                host_ratio=1.0,
                snapshot_pool=snapshot_pool_req(ratio=1.0, max_retracted=2, tail=2),
                slot_state_exporters=(exporter,),
                block_alignment=1,
            ),
            dev,
        )

    fence_stream, exec_stream = torch.cuda.Stream(), torch.cuda.Stream()
    marker, observed = torch.zeros(1, dtype=torch.int32, device="cuda"), torch.zeros(
        1, dtype=torch.int32, device="cuda"
    )

    def _hold_and_mark(stream) -> None:
        marker.zero_()
        observed.zero_()
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            torch.cuda._sleep(200_000_000)
            marker.fill_(1)

    def _sample_fence() -> int:
        with torch.cuda.stream(fence_stream):
            observed.copy_(marker)
        fence_stream.synchronize()
        return int(observed.item())

    ex_dma, dev_dma = _make_exec(dma_exp)
    dev_dma[24:28].fill_(0x41)
    dev_dma[40:44].fill_(0x42)
    dma_exp.rows[1].copy_(torch.tensor([1, 2, 3, 4], dtype=torch.int32))
    dma_exp.rows[2].copy_(torch.tensor([5, 6, 7, 8], dtype=torch.int32))
    torch.cuda.synchronize()

    _hold_and_mark(ex_dma.write_stream)
    ex_dma.submit_write_backs(
        [make_snapshot_op(101, [(0, 1, 1)], source_pinned=True)],
        prerequisite_stream=exec_stream,
        fence_stream=fence_stream,
    )
    assert (
        _sample_fence() == 0
        and not ex_dma.write_stream.query()
        and ex_dma._unretired_write_event is None
    )
    ex_dma.fence_pending_transfers(fence_stream)
    assert _sample_fence() == 0 and _sync_poll_ids(ex_dma) == [101]

    _hold_and_mark(ex_dma.write_stream)
    ex_dma.submit_write_backs(
        [
            make_snapshot_op(
                102, [(0, 2, 2)], pool_index=2, snapshot_slot=2, source_pinned=False
            )
        ],
        prerequisite_stream=exec_stream,
        fence_stream=fence_stream,
    )
    assert _sample_fence() == 1 and _sync_poll_ids(ex_dma) == [102]

    dev_dma[56:60].zero_()
    dma_exp.rows[3].zero_()
    restore = make_restore_op(
        103,
        [(0, 1, 3)],
        [HostTier.SNAPSHOT_POOL],
        request_id="r101",
        admission_id=101,
        pool_index=3,
    )
    assert ex_dma.blob_bytes > 0
    _hold_and_mark(ex_dma.load_stream)
    ex_dma.submit_load_backs([restore], prerequisite_stream=fence_stream)
    assert ex_dma._unretired_load_event is None
    ex_dma.fence_pending_transfers(fence_stream)
    assert (
        _sample_fence() == 0
        and not ex_dma.load_stream.query()
        and _sync_poll_ids(ex_dma) == [103]
    )
    assert dev_dma[56:60].tolist() == [0x41] * 4 and dma_exp.rows[3].tolist() == [
        1,
        2,
        3,
        4,
    ]

    ex_kern, _ = _make_exec(kernel_exp)
    _hold_and_mark(ex_kern.load_stream)
    ex_kern.submit_load_backs([restore], prerequisite_stream=fence_stream)
    assert ex_kern._unretired_load_event is not None
    ex_kern.fence_pending_transfers(fence_stream)
    assert _sample_fence() == 1
    _sync_poll_ids(ex_kern)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA")
def test_host_cache_executor_hybrid_backend_pure_kda_megamoe_overlap_and_round_trip() -> (
    None
):
    kda_bytes, meta_bytes = 512 * 1024, 4096
    dev_kda = torch.randint(0, 256, (5 * kda_bytes,), dtype=torch.uint8, device="cuda")
    dev_meta = torch.randint(
        0, 256, (17 * meta_bytes,), dtype=torch.uint8, device="cuda"
    )
    init_kda, init_meta = dev_kda.cpu().clone(), dev_meta.cpu().clone()
    layout = make_transfer_layout(
        [
            ("kda_state", [("layer.0.kda", 0, kda_bytes)]),
            ("meta_small", [("layer.1.meta", 1, meta_bytes)]),
        ],
        group_packing=(1, 4),
        buffers=(dev_kda, dev_meta),
    )
    slot_exp = DmaSlotStateExporter()
    executor = make_host_cache_executor(
        make_stub_pool(layout, (state_spec("kda_state"), full_spec("meta_small"))),
        host_ratio=1.0,
        snapshot_pool=snapshot_pool_req(ratio=1.0, max_retracted=2, tail=2),
        slot_state_exporters=(slot_exp,),
        io_backend="hybrid",
        block_alignment=1,
    )
    assert (
        executor.transfer_backend == "hybrid"
        and executor._transfer_geometry.hybrid_dma_groups() == frozenset({0})
    )

    fence_stream, exec_stream = torch.cuda.Stream(), torch.cuda.Stream()
    with patch.object(l2_exec_mod.Cache, "WriteBackOp", FakeWriteBackOp, create=True):
        executor.submit_write_backs(
            [FakeWriteBackOp(1, [0], [1], [1], pinned=True)],
            prerequisite_stream=exec_stream,
            fence_stream=fence_stream,
        )
        assert executor._unretired_write_event is None and _sync_poll_ids(executor) == [
            1
        ]

        executor.submit_write_backs(
            [FakeWriteBackOp(2, [0, 1], [2, 3], [2, 5], pinned=True)],
            prerequisite_stream=exec_stream,
            fence_stream=fence_stream,
        )
        assert executor._unretired_write_event is not None
        executor.fence_pending_transfers(fence_stream)
        assert executor._unretired_write_event is None and _sync_poll_ids(executor) == [
            2
        ]

    slot_exp.rows[1].copy_(torch.tensor([9, 8, 7, 6], dtype=torch.int32))
    executor.submit_write_backs(
        [make_snapshot_op(3, [(0, 1, 1)], source_pinned=True)],
        prerequisite_stream=exec_stream,
        fence_stream=fence_stream,
    )
    assert executor._unretired_write_event is None and _sync_poll_ids(executor) == [3]

    dev_kda[3 * kda_bytes : 4 * kda_bytes].zero_()
    slot_exp.rows[2].zero_()
    executor.submit_load_backs(
        [
            make_restore_op(
                4,
                [(0, 1, 3)],
                [HostTier.SNAPSHOT_POOL],
                request_id="r3",
                admission_id=3,
                pool_index=2,
            )
        ],
        prerequisite_stream=fence_stream,
    )
    assert executor._unretired_load_event is None and _sync_poll_ids(executor) == [4]
    assert torch.equal(
        dev_kda[3 * kda_bytes : 4 * kda_bytes].cpu(),
        init_kda[kda_bytes : 2 * kda_bytes],
    )
    assert slot_exp.rows[2].tolist() == [9, 8, 7, 6]

    dev_kda[4 * kda_bytes : 5 * kda_bytes].zero_()
    dev_meta[7 * meta_bytes : 8 * meta_bytes].zero_()
    executor.submit_load_backs(
        [
            make_restore_op(
                5, [(0, 2, 4), (1, 5, 7)], [HostTier.L2, HostTier.L2], pool_index=3
            )
        ],
        prerequisite_stream=fence_stream,
    )
    assert executor._unretired_load_event is not None and _sync_poll_ids(executor) == [
        5
    ]
    assert torch.equal(
        dev_kda[4 * kda_bytes : 5 * kda_bytes].cpu(),
        init_kda[2 * kda_bytes : 3 * kda_bytes],
    )
    assert torch.equal(
        dev_meta[7 * meta_bytes : 8 * meta_bytes].cpu(),
        init_meta[3 * meta_bytes : 4 * meta_bytes],
    )

    # [P1-1 & P2-3] Mixed LoadBackOp uses per-layer events (flags=None), routes KDA to DMA,
    # and runs Triton ONLY over hybrid_kernel_device_rows (< 256 KiB)!
    dev_kda[kda_bytes : 2 * kda_bytes].zero_()
    dev_meta[6 * meta_bytes : 7 * meta_bytes].zero_()
    torch.cuda.synchronize()
    dma_calls, triton_calls = [], []
    orig_dma, orig_triton = (
        ht_mod._transfer_cache_ranges,
        ht_mod._transfer_cache_blocks_triton,
    )
    trackers = [tracker for tracker, _ in executor._load_trackers]
    with (
        patch.object(l2_exec_mod.Cache, "LoadBackOp", FakeLoadBackOp, create=True),
        patch.object(
            ht_mod,
            "_transfer_cache_ranges",
            side_effect=lambda d, db, hb, r, *a, **kw: (
                dma_calls.append((d, tuple(r))),
                orig_dma(d, db, hb, r, *a, **kw),
            )[1],
        ),
        patch.object(
            ht_mod,
            "_transfer_cache_blocks_triton",
            side_effect=lambda at, rt, *a, **kw: (
                triton_calls.append(
                    (
                        rt.data_ptr(),
                        kw.get("geometry_offset"),
                        kw.get("num_geometry_rows"),
                        kw.get("layer_ready_flags"),
                    )
                ),
                orig_triton(at, rt, *a, **kw),
            )[1],
        ),
    ):
        executor.submit_load_backs(
            [FakeLoadBackOp(6, [0, 1], [2, 5], [1, 6])],
            prerequisite_stream=fence_stream,
        )
        assert executor._unretired_load_event is not None
        load_events = trackers[0].event_sets[trackers[0].current_load_index]
        assert load_events.layer_ready_flags is None and all(
            ev is not None for ev in load_events.layer_done_events
        )
        assert _sync_poll_ids(executor) == [6]

    assert (
        len(dma_calls) == 1
        and dma_calls[0][0] == "h2d"
        and sum(r[3] for r in dma_calls[0][1]) == kda_bytes
    )
    assert len(triton_calls) == 1
    assert (
        triton_calls[0][0]
        == executor._transfer_geometry.hybrid_kernel_device_rows.data_ptr()
    )
    assert triton_calls[0][0] != executor._transfer_geometry.device_rows.data_ptr()
    assert triton_calls[0][2] == 1 and triton_calls[0][3] is None
    assert torch.equal(
        dev_kda[kda_bytes : 2 * kda_bytes].cpu(),
        init_kda[2 * kda_bytes : 3 * kda_bytes],
    )
    assert torch.equal(
        dev_meta[6 * meta_bytes : 7 * meta_bytes].cpu(),
        init_meta[3 * meta_bytes : 4 * meta_bytes],
    )


def test_rocm_hip_guard_records_unretired_events_for_pure_dma_ops() -> None:
    layout = make_transfer_layout(
        [("full", [("layer.0.k", 0, 16)])],
        buffers=(torch.arange(128, dtype=torch.uint8),),
    )
    pool = make_stub_pool(layout, (full_spec("full"),))
    noop = lambda *_a, **_kw: None
    stub_ev = lambda: SimpleNamespace(
        record=noop, wait=noop, query=lambda: True, synchronize=noop
    )
    stub_st = lambda: SimpleNamespace(
        wait_stream=noop, wait_event=noop, synchronize=noop
    )
    fake_dev_mod = SimpleNamespace(
        __name__="fake_cuda",
        Event=stub_ev,
        Stream=stub_st,
        stream=lambda _s: contextmanager(lambda: (yield))(),
        current_stream=lambda *_a: stub_st(),
        synchronize=noop,
    )
    with (
        patch.object(l2_exec_mod, "device_module", fake_dev_mod),
        patch("tokenspeed.runtime.cache.transfer.lanes.device_module", fake_dev_mod),
        patch("tokenspeed.runtime.cache.l2.layerwise_load.device_module", fake_dev_mod),
        patch("tokenspeed.runtime.cache.transfer.lanes.transfer_cache_blocks", noop),
        patch("tokenspeed.runtime.cache.l2.prefix.transfer_cache_blocks", noop),
        patch.object(l2_exec_mod, "new_cache_stream", side_effect=lambda _p: stub_st()),
        mock_host_alloc(zero=True),
        patch.object(
            torch,
            "empty",
            side_effect=lambda sz, **kw: torch.zeros(
                sz, dtype=kw.get("dtype", torch.float32)
            ),
        ),
    ):
        ex = make_host_cache_executor(
            pool,
            host_ratio=1.0,
            snapshot_pool=snapshot_pool_req(ratio=1.0, max_retracted=2, tail=1),
            slot_state_exporters=(DmaSlotStateExporter(device="cpu"),),
            block_alignment=1,
        )
        prereq, fence = stub_st(), stub_st()
        snap_pinned = make_snapshot_op(2, [(0, 1, 1)], source_pinned=True)
        load_op = FakeLoadBackOp(3, [0], [1], [2])
        restore_op = make_restore_op(
            4,
            [(0, 1, 2)],
            [HostTier.SNAPSHOT_POOL],
            request_id="r2",
            admission_id=2,
            pool_index=2,
        )
        for hip_ver, expect_fence in ((None, False), ("6.2.41134", True)):
            with (
                patch.object(torch.version, "hip", hip_ver),
                patch.object(
                    l2_exec_mod.Cache, "WriteBackOp", FakeWriteBackOp, create=True
                ),
                patch.object(
                    l2_exec_mod.Cache, "LoadBackOp", FakeLoadBackOp, create=True
                ),
            ):
                for op in (
                    FakeWriteBackOp(
                        1 if hip_ver is None else 11, [0], [1], [1], pinned=True
                    ),
                    snap_pinned,
                ):
                    ex.submit_write_backs(
                        [op], prerequisite_stream=prereq, fence_stream=fence
                    )
                    assert (ex._unretired_write_event is not None) is expect_fence
                    if expect_fence:
                        ex.fence_pending_transfers(fence)
                        assert ex._unretired_write_event is None
                for op in (load_op, restore_op):
                    ex.submit_load_backs([op], prerequisite_stream=prereq)
                    assert (ex._unretired_load_event is not None) is expect_fence
                    if expect_fence:
                        ex.fence_pending_transfers(fence)
                        assert ex._unretired_load_event is None


def test_int32_cap_shard_count_packing_token_capacity_clamp_and_retraction_tail() -> (
    None
):
    alloc = HostDramAllocator(
        device="cpu",
        numa_node=None,
        nprocs_per_node=1,
        ranks_per_numa_node=1,
        register_chunk_bytes=0,
        register_serialize=False,
    )
    with patch.object(alloc, "available_rank_bytes", return_value=(1 << 50, "host")):
        for max_p in (1, 2, 7, 164):
            b = alloc.resolve_num_lcm_blocks(
                lcm_block_bytes=4096,
                explicit_budget_bytes=1 << 48,
                headroom_bytes=0,
                reserve_null_parent=True,
                max_packing=max_p,
            )
            assert b.num_host_lcm_blocks == ((1 << 31) - 2) // max_p
            assert b.num_host_lcm_blocks * max_p + 1 <= (1 << 31) - 1

    P = 64
    f_spec, sharded_spec = full_spec("full_attention", P), swa_spec(
        "sharded_index", P, 128, shard_count=8
    )
    specs = (f_spec, sharded_spec)
    layout = pack(
        (
            (
                f_spec,
                (
                    CacheFieldSpec(
                        "layer.0.kv",
                        "host.layer.0.kv",
                        (P, 64),
                        "bfloat16",
                        exact_page_stride=True,
                    ),
                ),
            ),
            (
                sharded_spec,
                (
                    CacheFieldSpec(
                        "layer.1.idx",
                        "shared",
                        (P, 16),
                        "bfloat16",
                        exact_page_stride=False,
                    ),
                ),
            ),
        ),
        prefix_granularity=P,
        cache_blocks_per_lcm_block={"full_attention": 1, "sharded_index": 4},
        max_padding_fraction=2.0,
    )
    policy = KVOffloadPolicy(
        field_ids=("layer.0.kv",),
        hot_tokens=64,
        reserved_tokens=16,
        topk=32,
        queries=1,
        host_budget_bytes=3 * 8192,
        overlap=False,
        cyclic_tokens=16,
        selection_consumers=(("layer.0.kv", "layer.0.kv"),),
        independent_group_ids=("full_attention",),
        require_registered_host=False,
    )
    offload = policy.bind(
        request_slots=4, device_rows=4 * 80, require_registered_host=False
    )
    plan = layout.bind(20, independent_group_page_counts={"full_attention": 3})

    class _CpuOffloadStub:
        def __init__(self, arena, _cfg, *, workspaces, host_storage=None):
            del workspaces, host_storage
            self.device_nbytes = arena.storage_plan.persistent_workspace_bytes
            self.write_stream = self.prefetch_stream = None

    recorded, orig_resolve = [], HostDramAllocator.resolve_num_lcm_blocks
    with (
        patch.object(
            HostDramAllocator,
            "resolve_num_lcm_blocks",
            lambda s, **kw: (recorded.append(kw["max_packing"]), orig_resolve(s, **kw))[
                1
            ],
        ),
        patch.object(arena_mod, "SparseKVOffload", _CpuOffloadStub),
        mock_host_alloc(zero=True),
    ):
        arena = CacheArena(
            plan,
            "cpu",
            cache_group_specs=specs,
            token_capacity=32768,
            storage_plan=plan_cache_storage(plan, specs, offload=offload, device="cpu"),
            use_unified_host_storage=True,
            host_headroom_bytes=0,
        )
    assert recorded == [32] and arena.unified_host_storage.num_host_lcm_blocks == 2
    assert arena.runtime_contract.token_capacity == 128

    captured = []

    class _Stop(Exception):
        pass

    huge_offload = replace(policy, host_budget_bytes=1 << 50).bind(
        request_slots=4, device_rows=4 * 80, require_registered_host=False
    )
    with (
        patch(
            "tokenspeed.runtime.cache.host_storage.HostCacheStorage",
            side_effect=lambda *a, **kw: (
                captured.append(kw["num_host_lcm_blocks"]),
                (_ for _ in ()).throw(_Stop()),
            ),
        ),
        pytest.raises(_Stop),
    ):
        CacheArena(
            plan,
            "cpu",
            cache_group_specs=specs,
            storage_plan=plan_cache_storage(
                plan, specs, offload=huge_offload, device="cpu"
            ),
            use_unified_host_storage=True,
        )
    assert captured == [((1 << 31) - 2) // 32]

    packing = {"full_attention": 1, "sharded_index": 32}
    req_l2 = device_module._retraction_pool_request(
        SimpleNamespace(
            enable_kvstore=True,
            retraction_snapshot_host_gb=1.0,
            retraction_snapshot_ratio=0.25,
            retraction_snapshot_max_requests=4,
            disaggregation_mode="decode",
            chunked_prefill_size=1024,
            enable_prefix_caching=True,
        ),
        SimpleNamespace(
            group_specs=specs,
            prefix_granularity=P,
            independent_group_ids=frozenset({"full_attention"}),
        ),
        host_group_packing=packing,
        max_batch_size=4,
        max_resident_requests=4,
        max_context_len=4096,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
        has_unified_host_storage=True,
    )
    model = make_capacity_model(
        specs, packing, prefix_granularity=P, max_bs=4, max_tokens=1024, max_ctx=4096
    )
    expected_tail = device_module.tail_lcm_blocks_per_request(model, specs, 4096)
    assert expected_tail > 0 and req_l2.tail_lcm_blocks_per_request == expected_tail


def test_cache_arena_direct_unified_host_ops_bidirectional_cross_stream_sync() -> None:
    trace: list = []
    cur_stream = TraceStream("cur_stream", trace)

    class _L2Stub:
        def __init__(self) -> None:
            self.write_stream = TraceStream("l2.write_stream", trace)
            self.load_stream = TraceStream("l2.load_stream", trace)

    def _pinned_buf(nbytes: int):
        buf = torch.zeros(nbytes, dtype=torch.uint8)
        return SimpleNamespace(is_pinned=lambda: True, data_ptr=buf.data_ptr)

    fake_storage = SimpleNamespace(
        has_null_parent=True,
        host_lcm_block_bytes=64,
        host_cache_block_bytes=(64,),
        _group_index_by_id={"full_attention": 0},
        host_buffer=_pinned_buf(256),
        _full_buffer=_pinned_buf(320),
        block_byte_ranges=lambda _b: [(64, 64)],
        copy_byte_range_waves=lambda _p: ([[(0, 64, 64)]], False),
        zero_blocks=lambda b: trace.append(("cpu.zero_blocks", list(b))),
        copy_blocks=lambda p: trace.append(("cpu.copy_blocks", list(p))),
        host_block_offset=lambda _g, bid: (bid - 1) * 64,
    )
    arena = CacheArena.__new__(CacheArena)
    arena.device, arena.unified_host_storage, arena._host_cache_executor_ref = (
        "cuda:0",
        fake_storage,
        None,
    )
    arena.offload = SimpleNamespace(
        write_stream=TraceStream("offload.write_stream", trace),
        prefetch_stream=TraceStream("offload.prefetch_stream", trace),
    )
    l2 = _L2Stub()
    arena.bind_host_cache_executor(l2)

    streams = (
        "offload.write_stream",
        "offload.prefetch_stream",
        "l2.write_stream",
        "l2.load_stream",
    )
    pre = [f"cur_stream.wait_stream({s})" for s in streams]
    post = [f"{s}.wait_stream(cur_stream)" for s in streams]
    drains = ["cur_stream.synchronize", *(f"{s}.synchronize" for s in streams)]

    with (
        patch.object(arena_mod, "can_use_cute_host_byte_ops", return_value=True),
        patch.object(torch.cuda, "current_stream", return_value=cur_stream),
        patch.object(
            arena_mod,
            "zero_byte_ranges",
            side_effect=lambda _b, r, *, device: trace.append(
                ("cute.zero_byte_ranges", r, device)
            ),
        ),
        patch.object(
            arena_mod,
            "copy_byte_ranges",
            side_effect=lambda _b, r, *, device: trace.append(
                ("cute.copy_byte_ranges", r, device)
            ),
        ),
    ):
        arena._zero_unified_host_blocks(
            fake_storage, {"full_attention": np.array([2], dtype=np.int32)}
        )
        assert trace == [*pre, ("cute.zero_byte_ranges", [(64, 64)], "cuda:0"), *post]
        trace.clear()
        arena._copy_unified_host_blocks(
            fake_storage, {"full_attention": np.array([[1, 2]], dtype=np.int32)}
        )
        assert trace == [
            *pre,
            ("cute.copy_byte_ranges", [(0, 64, 64)], "cuda:0"),
            *post,
        ]

    with (
        patch.object(arena_mod, "can_use_cute_host_byte_ops", return_value=False),
        patch.object(torch.cuda, "current_stream", return_value=cur_stream),
    ):
        trace.clear()
        arena._zero_unified_host_blocks(
            fake_storage, {"full_attention": np.array([2], dtype=np.int32)}
        )
        assert trace == [*drains, ("cpu.zero_blocks", ["full_attention"])]
        trace.clear()
        arena._copy_unified_host_blocks(
            fake_storage, {"full_attention": np.array([[1, 2]], dtype=np.int32)}
        )
        assert trace == [*drains, ("cpu.copy_blocks", ["full_attention"])]

    del l2
    gc.collect()
    assert arena._bound_host_cache_executor() is None


def test_async_snapshot_with_host_zero_pages_and_pinned_offload_reset_sync_free() -> (
    None
):
    trace: list = []
    l2 = SimpleNamespace(
        host_primary_group_ids=frozenset({"full_attention"}),
        host_storage=SimpleNamespace(
            host_buffer=torch.zeros(256, dtype=torch.uint8),
            block_byte_ranges=lambda _p: [(16, 32)],
        ),
        write_stream=TraceStream("l2.write_stream", trace),
        load_stream=TraceStream("l2.load_stream", trace),
        submit_write_backs=lambda ops, **kw: trace.append(
            ("l2.submit_write_backs", [o.op_id for o in ops])
        ),
        submit_load_backs=lambda ops, **kw: trace.append(
            ("l2.submit_load_backs", [o.op_id for o in ops])
        ),
    )
    reset_calls: list[tuple[torch.Tensor, object]] = []
    offload = SimpleNamespace(
        write_stream=TraceStream("offload.write_stream", trace),
        prefetch_stream=TraceStream("offload.prefetch_stream", trace),
        reset_requests=lambda slots, *, stream=None: (
            trace.append(("offload.reset_requests", slots.device.type)),
            reset_calls.append((slots, stream)),
        ),
    )
    handle = make_stub_device_handle(trace, l2=l2, offload=offload)
    handle._executor.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    snap = make_snapshot_op(
        101, [(0, 1, 1)], request_id="r_snap", admission_id=1, source_pinned=True
    )
    restore = make_restore_op(
        102,
        [(0, 2, 2)],
        [HostTier.SNAPSHOT_POOL],
        request_id="r_res",
        admission_id=2,
        pool_index=3,
        snapshot_slot=2,
    )
    plan = make_stub_plan(
        pages_to_zero={"full_attention": np.array([2], dtype=np.int32)},
        host_compacted_request_slots=np.array([5], dtype=np.int32),
    )
    if torch.cuda.is_available():
        with (
            strict_no_host_sync(),
            patch.object(
                device_module, "_can_use_cute_host_byte_ops", return_value=True
            ),
            patch.object(
                device_module,
                "zero_byte_ranges",
                side_effect=lambda _b, r, *, device: trace.append(
                    ("zero_byte_ranges", r, device)
                ),
            ),
        ):
            handle.execute(plan, planned=None, cache_ops=(snap, restore))
        assert "default_stream.wait_stream(l2.write_stream)" not in trace
        assert "default_stream.wait_stream(l2.load_stream)" not in trace
        assert (
            "with_stream(execution_stream)" in trace
            and ("offload.reset_requests", "cuda") in trace
        )
        assert len(reset_calls) == 1 and reset_calls[0][0].detach().cpu().tolist() == [
            3,
            5,
        ]
        assert reset_calls[0][1] is handle._executor.execution_stream

        captured: list[torch.Tensor] = []
        exec_stream = torch.cuda.Stream()

        def _record_reset(slots: torch.Tensor, *, stream=None) -> None:
            assert stream is exec_stream and slots.device.type == "cuda"
            captured.append(slots)

        real_handle, _, _ = make_cuda_device_handle(
            arena=SimpleNamespace(
                offload=SimpleNamespace(
                    write_stream=torch.cuda.Stream(),
                    prefetch_stream=torch.cuda.Stream(),
                    reset_requests=_record_reset,
                )
            ),
            default_stream=torch.cuda.Stream(),
            exec_stream=exec_stream,
        )
        with strict_no_host_sync():
            real_handle.execute(
                make_stub_plan(
                    host_compacted_request_slots=np.array([2, 7], dtype=np.int32)
                ),
                planned=None,
                cache_ops=(),
            )
        torch.cuda.synchronize()
        assert len(captured) == 1 and captured[0].cpu().tolist() == [2, 7]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
