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

"""The PD contract must name the allocation actually read by attention."""

import ctypes
import gc
import mmap
import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenspeed_kernel.platform import current_platform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(
    est_time=30,
    suite="runtime-1gpu",
    disabled_on_runners=["amd-*"],
    disabled_on_runners_reason="sparse KV offload CuTe kernels require NVIDIA SM90+",
)
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_hopper_plus,
    reason="sparse KV offload CuTe kernels require NVIDIA SM90+",
)
from tokenspeed.runtime.engine.scheduler_utils import _kv_pool_bytes
from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena
from tokenspeed.runtime.layers.attention.kv_cache.offload_config import KVOffloadConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    CacheFieldSpec,
    pack,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec
from tokenspeed.runtime.layers.attention.kv_cache.recipes.storage import (
    independent_offload_page_counts,
    plan_cache_storage,
)
from tokenspeed.runtime.pd.cache_protocol import build_arena_cache_transfer_contract


def _mixed_arena(prefix_granularity):
    group = CacheGroupSpec(
        group_id="full_attention",
        attn_kind="full_history",
        rows_per_page=8,
        entry_stride_tokens=1,
        transfer_policy="full_suffix",
        replayable=False,
    )
    names = ("layer.0.latent_kv", "layer.1.latent_kv")
    layout = pack(
        ((group, tuple(CacheFieldSpec(n, n, (8, 1, 32), "bfloat16") for n in names)),),
        prefix_granularity=prefix_granularity,
        cache_blocks_per_lcm_block={"full_attention": prefix_granularity // 8},
        alignment=256,
        max_padding_fraction=0.25,
    )
    config = KVOffloadConfig(
        field_ids=(names[1],),
        hot_tokens=32,
        reserved_tokens=8,
        request_slots=3,
        topk=16,
        queries=1,
        host_budget_bytes=1 << 20,
        overlap=True,
        cyclic_tokens=0,
        selection_consumers=(),
        device_rows=512,
    )
    arena = CacheArena(
        layout.bind(16),
        "cuda",
        cache_group_specs=(group,),
        storage_plan=plan_cache_storage(layout.bind(16), (group,), offload=config),
    )
    return arena, names


@pytest.mark.parametrize("prefix_granularity", [8, 16])
def test_segmented_host_device_contract_and_budget(prefix_granularity):
    arena, names = _mixed_arena(prefix_granularity)
    assert arena.field(names[0]).is_cuda
    assert arena.field(names[1]).is_pinned()
    contract, _ = build_arena_cache_transfer_contract(arena)
    for name in names:
        assert contract.field_addresses[name] == arena.field(name).data_ptr()
    # A PD writer uses the advertised landing address, not the hot device view.
    source = torch.arange(32, dtype=torch.bfloat16)
    destination = contract.field_addresses[names[1]] + 8 * 32 * 2
    ctypes.memmove(destination, source.data_ptr(), source.numel() * 2)
    assert torch.equal(arena.field(names[1])[8, 0], source)
    # Sixteen LCM blocks plus the group's dummy page share the flat row view.
    assert arena.field(names[1]).shape == (16 * prefix_granularity + 8, 1, 32)
    assert arena.compute_field(names[1]).is_cuda
    assert (
        arena.compute_field(names[1]).shape[0]
        == arena.storage_plan.workspaces[0].device_rows
    )
    assert sum(n for _, n in arena.registration_regions()) == arena.plan.arena_bytes
    assert arena.allocated_device_bytes == (
        arena.storage_plan.device_history_bytes
        + arena.storage_plan.persistent_workspace_bytes
    )
    assert arena.allocated_host_bytes == arena.storage_plan.host_bytes
    # A compute view can omit layers and cannot count authoritative host
    # history as device memory. The arena counts its regions/workspace once.
    from types import SimpleNamespace

    target = SimpleNamespace(arena=arena)
    draft = SimpleNamespace(arena=arena)
    assert _kv_pool_bytes(target, draft) == arena.allocated_device_bytes
    # Region-bound zeroing must honor stream ordering for pinned host too.
    arena.zero_blocks({"full_attention": np.array([1], dtype=np.int32)})
    torch.cuda.synchronize()
    assert arena.field(names[1])[8:16].eq(0).all()
    device_pages = arena.field(names[0]).view(-1, 8, 1, 32)
    assert device_pages[1].eq(0).all()
    with pytest.raises(ValueError, match="complete plan"):
        replace(contract, field_addresses={names[1]: destination})


@pytest.mark.parametrize("warmed", [False, True])
def test_probe_release_discards_offload_storage_with_retained_views(warmed):
    for _ in range(2):
        probe, names = _mixed_arena(8)
        if warmed:
            probe.offload.begin(
                torch.tensor([1], dtype=torch.int32, device="cuda"),
                num_extends=0,
                stream=torch.cuda.current_stream(),
            )
        buffers = list(probe.regions.values())
        for state in probe.offload.fields.values():
            buffers.extend(
                value
                for field in fields(state)
                if isinstance(value := getattr(state, field.name), torch.Tensor)
            )
        buffers.extend(
            tensor
            for tensor in (probe.offload.requests, probe.offload.valid_requests)
            if tensor is not None
        )
        retained_views = [tensor.view(-1) for tensor in buffers if tensor.numel()]
        assert all(view.untyped_storage().nbytes() > 0 for view in retained_views)

        # The startup caller drains every stream and destroys graphs before release.
        torch.cuda.synchronize()
        probe.release_probe_storage()
        probe.release_probe_storage()
        assert all(view.untyped_storage().nbytes() == 0 for view in retained_views)

        serving, _ = _mixed_arena(8)
        for name in names:
            serving.field(name).fill_(7)
            serving.compute_field(name).fill_(3)
        torch.cuda.synchronize()
        assert serving.field(names[1]).eq(7).all()
        assert all(serving.compute_field(name).eq(3).all() for name in names)


def test_hybrid_kda_pool_kv_size_uses_allocated_device_bytes():
    from tokenspeed.runtime.layers.attention.kv_cache.hybrid_kda import (
        HybridKDATokenToKVPool,
    )

    arena, _ = _mixed_arena(8)
    pool = HybridKDATokenToKVPool(
        arena=arena,
        dtype=torch.bfloat16,
        model_dtype=torch.bfloat16,
        quant_method=None,
        kv_lora_rank=24,
        qk_rope_head_dim=8,
        layer_num=2,
        rank=0,
        layer_types=("full_attention", "full_attention"),
    )
    assert pool.get_kv_size_bytes() == arena.allocated_device_bytes
    assert pool.get_key_buffer(1).is_cuda
    assert (
        pool.get_key_buffer(1).data_ptr()
        == arena.compute_field("layer.1.latent_kv").data_ptr()
    )


def _cuda_address_mapped(address: int) -> bool:
    from cuda.bindings import driver

    location = driver.CUmemLocation()
    location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    location.id = torch.cuda.current_device()
    status, flags = driver.cuMemGetAccess(location, address)
    if status == driver.CUresult.CUDA_ERROR_INVALID_VALUE:
        return False
    assert status == driver.CUresult.CUDA_SUCCESS, (status, flags)
    return flags == driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE


def _check_offload_memory_saver_release_resume(independent: bool) -> None:
    from tokenspeed.runtime.layers.attention.kv_cache.offload import (
        _INVALID_INDEX_FIELDS,
        _ZERO_METADATA_FIELDS,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.storage import (
        independent_offload_page_counts,
    )

    if independent:
        full_group = CacheGroupSpec(
            group_id="full_attention",
            attn_kind="full_history",
            rows_per_page=8,
            entry_stride_tokens=1,
            transfer_policy="full_suffix",
            replayable=False,
        )
        companion_group = CacheGroupSpec(
            group_id="companion",
            attn_kind="full_history",
            rows_per_page=8,
            entry_stride_tokens=1,
            transfer_policy="full_suffix",
            replayable=False,
        )
        groups = (full_group, companion_group)
        layout = pack(
            (
                (
                    full_group,
                    (
                        CacheFieldSpec(
                            "layer.1.latent_kv", "latent", (8, 1, 32), "bfloat16"
                        ),
                    ),
                ),
                (
                    companion_group,
                    (
                        CacheFieldSpec(
                            "layer.0.index_k", "index", (8, 1, 32), "bfloat16"
                        ),
                    ),
                ),
            ),
            prefix_granularity=8,
            cache_blocks_per_lcm_block={"full_attention": 1, "companion": 1},
            alignment=256,
            max_padding_fraction=float("inf"),
        )
        offload_field = "layer.1.latent_kv"
        config = KVOffloadConfig(
            field_ids=(offload_field,),
            hot_tokens=32,
            reserved_tokens=8,
            request_slots=3,
            topk=8,
            queries=2,
            host_budget_bytes=max(128 << 10, 4 * mmap.PAGESIZE),
            overlap=True,
            cyclic_tokens=0,
            selection_consumers=(),
            independent_group_ids=("full_attention",),
            device_rows=128,
        )
        counts = independent_offload_page_counts(layout, config)
        memory_plan = layout.bind(4, independent_group_page_counts=counts)
        assert memory_plan.group("full_attention").page_count > 4 + 1
    else:
        group = CacheGroupSpec(
            group_id="full_attention",
            attn_kind="full_history",
            rows_per_page=8,
            entry_stride_tokens=1,
            transfer_policy="full_suffix",
            replayable=False,
        )
        groups = (group,)
        names = ("layer.0.latent_kv", "layer.1.latent_kv")
        layout = pack(
            (
                (
                    group,
                    tuple(CacheFieldSpec(n, n, (8, 1, 32), "bfloat16") for n in names),
                ),
            ),
            prefix_granularity=8,
            cache_blocks_per_lcm_block={"full_attention": 1},
            alignment=256,
            max_padding_fraction=0.25,
        )
        offload_field = names[1]
        config = KVOffloadConfig(
            field_ids=(offload_field,),
            hot_tokens=32,
            reserved_tokens=8,
            request_slots=3,
            topk=8,
            queries=2,
            host_budget_bytes=max(128 << 10, 4 * mmap.PAGESIZE),
            overlap=True,
            cyclic_tokens=0,
            selection_consumers=(),
            device_rows=128,
        )
        memory_plan = layout.bind(32)

    storage = plan_cache_storage(memory_plan, groups, offload=config, device="cuda")
    assert storage.register_host is independent
    arena = CacheArena(
        memory_plan,
        "cuda",
        cache_group_specs=groups,
        enable_memory_saver=True,
        storage_plan=storage,
    )
    # With enable_memory_saver=True, both coupled and independent Host regions
    # use explicit registration so sleep can release physical Host RAM too.
    assert arena._registered_host_regions
    saver = arena.memory_saver_adapter
    state = arena.offload.fields[offload_field]
    host = arena.field(offload_field)

    device_tensors = [
        arena.regions[r.region_id] for r in storage.regions if r.placement == "device"
    ] + [buf for buf in state.device_buffers if buf.numel() > 0]
    device_addresses = [t.data_ptr() for t in device_tensors]
    host_addresses = {
        r.region_id: arena.regions[r.region_id].data_ptr()
        for r in storage.regions
        if r.placement == "host"
    }

    def run_decode_step(seed: int) -> None:
        rng = torch.Generator().manual_seed(seed)
        # Pick history rows past shared parent capacity when independent=True.
        hist_row = (memory_plan.group("full_attention").page_count - 2) * 8
        write_rows = (hist_row + 4, hist_row + 5)
        hist_vals = torch.randn(4, 1, 32, dtype=torch.bfloat16, generator=rng)
        host[hist_row : hist_row + 4].copy_(hist_vals)
        rejected_before = host[write_rows[1]].clone()
        new_vals = torch.randn(2, 1, 32, dtype=torch.bfloat16, generator=rng)

        rids = torch.tensor([1], dtype=torch.int32, device="cuda")
        positions = torch.tensor([40, 41], dtype=torch.int32, device="cuda")
        full = torch.tensor(list(write_rows), dtype=torch.int32, device="cuda")
        selected = torch.tensor(
            [
                [hist_row, hist_row + 1, hist_row + 2, write_rows[0], -1, -1, -1, -1],
                [hist_row, hist_row + 3, write_rows[0], write_rows[1], -1, -1, -1, -1],
            ],
            dtype=torch.int32,
            device="cuda",
        )
        accepted = torch.tensor([1], dtype=torch.int32, device="cuda")

        arena.offload.begin(rids, num_extends=0, stream=torch.cuda.current_stream())
        arena.offload.prefetch(offload_field, selected, positions, full)
        mapped, write_slots = arena.offload.resolve(
            offload_field, selected, positions, full
        )
        state.device[write_slots.long()] = new_vals.to("cuda")
        torch.cuda.synchronize()
        assert torch.equal(state.device[mapped[0, :3].long()].cpu(), hist_vals[:3])
        assert torch.equal(state.device[mapped[1, 1].long()].cpu(), hist_vals[3])
        assert torch.equal(state.device[mapped[1, 3].long()].cpu(), new_vals[1])
        arena.offload.commit(accepted)
        arena.offload.synchronize()
        assert torch.equal(host[write_rows[0]], new_vals[0])
        assert torch.equal(host[write_rows[1]], rejected_before)

    run_decode_step(11)

    for cycle in range(2):
        assert all(_cuda_address_mapped(addr) for addr in device_addresses)
        assert host.is_pinned()
        arena.prepare_release()
        torch.cuda.synchronize()
        arena.release_host_storage()
        saver.pause(tag="kv_cache")
        try:
            gc.collect()
            torch.cuda.empty_cache()
            ordinary_bytes = sum(
                segment["total_size"]
                for segment in torch.cuda.memory_snapshot()
                if segment["device"] == torch.cuda.current_device()
                and tuple(segment["segment_pool_id"]) == (0, 0)
            )
            assert (
                ordinary_bytes == 0
            ), f"cycle {cycle}: ordinary bytes={ordinary_bytes}"
            assert not any(
                _cuda_address_mapped(addr) for addr in device_addresses
            ), f"cycle {cycle}: kv_cache offload buffer remained mapped"
            assert not host.is_pinned()
            for region_id, expected_ptr in host_addresses.items():
                assert arena.regions[region_id].data_ptr() == expected_ptr
        finally:
            saver.resume(tag="kv_cache")

        assert [t.data_ptr() for t in device_tensors] == device_addresses
        assert all(_cuda_address_mapped(addr) for addr in device_addresses)

        # Simulate arbitrary uninitialized physical pages after VMM remap.
        for buf in state.device_buffers:
            if buf.numel() > 0:
                buf.fill_(7)
        arena.clear()
        torch.cuda.synchronize()

        assert host.is_pinned()
        for region_id, expected_ptr in host_addresses.items():
            assert arena.regions[region_id].data_ptr() == expected_ptr
        assert host.eq(0).all()
        assert state.device.eq(0).all()
        for name in _INVALID_INDEX_FIELDS:
            buf = getattr(state, name)
            assert buf.eq(-1).all(), f"{name} not reset to -1"
        for name in _ZERO_METADATA_FIELDS:
            buf = getattr(state, name)
            if buf.numel() > 0:
                assert buf.eq(0).all(), f"{name} not reset to 0"
        expected_lru = list(range(config.hot_tokens))
        assert state.lru_slots.view(
            config.request_slots, config.hot_tokens
        ).cpu().tolist() == [expected_lru for _ in range(config.request_slots)]
        run_decode_step(23 + cycle)


@pytest.mark.parametrize("independent", [False, True], ids=["coupled", "independent"])
def test_offload_arena_repeated_release_resume_zero_ordinary_segments(independent):
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_offload_placement import "
                "_check_offload_memory_saver_release_resume; "
                f"_check_offload_memory_saver_release_resume({independent!r})",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=180,
        )


def _build_memory_saver_test_plan(
    *, independent: bool, overlap: bool, host_budget: int
):
    if independent:
        full_group = CacheGroupSpec(
            group_id="full_attention",
            attn_kind="full_history",
            rows_per_page=8,
            entry_stride_tokens=1,
            transfer_policy="full_suffix",
            replayable=False,
        )
        companion_group = CacheGroupSpec(
            group_id="companion",
            attn_kind="full_history",
            rows_per_page=8,
            entry_stride_tokens=1,
            transfer_policy="full_suffix",
            replayable=False,
        )
        groups = (full_group, companion_group)
        offload_field = "layer.1.latent_kv"
        layout = pack(
            (
                (
                    full_group,
                    (CacheFieldSpec(offload_field, "p_host", (8, 1, 32), "bfloat16"),),
                ),
                (
                    companion_group,
                    (
                        CacheFieldSpec(
                            "layer.0.index_k", "p_dev", (8, 1, 16), "bfloat16"
                        ),
                    ),
                ),
            ),
            prefix_granularity=8,
            cache_blocks_per_lcm_block={"full_attention": 1, "companion": 1},
            alignment=256,
            max_padding_fraction=float("inf"),
        )
        config = KVOffloadConfig(
            field_ids=(offload_field,),
            hot_tokens=32,
            reserved_tokens=8,
            request_slots=3,
            topk=8,
            queries=2,
            host_budget_bytes=host_budget,
            overlap=overlap,
            cyclic_tokens=0,
            selection_consumers=(),
            independent_group_ids=("full_attention",),
            device_rows=128,
        )
        counts = independent_offload_page_counts(layout, config)
        memory_plan = layout.bind(4, independent_group_page_counts=counts)
    else:
        group = CacheGroupSpec(
            group_id="full_attention",
            attn_kind="full_history",
            rows_per_page=8,
            entry_stride_tokens=1,
            transfer_policy="full_suffix",
            replayable=False,
        )
        groups = (group,)
        names = ("layer.0.latent_kv", "layer.1.latent_kv")
        offload_field = names[1]
        layout = pack(
            (
                (
                    group,
                    tuple(CacheFieldSpec(n, n, (8, 1, 32), "bfloat16") for n in names),
                ),
            ),
            prefix_granularity=8,
            cache_blocks_per_lcm_block={"full_attention": 1},
            alignment=256,
            max_padding_fraction=0.25,
        )
        config = KVOffloadConfig(
            field_ids=(offload_field,),
            hot_tokens=32,
            reserved_tokens=8,
            request_slots=3,
            topk=8,
            queries=2,
            host_budget_bytes=host_budget,
            overlap=overlap,
            cyclic_tokens=0,
            selection_consumers=(),
            require_registered_host=True,
            device_rows=128,
        )
        memory_plan = layout.bind(32)
    return layout, groups, config, memory_plan, offload_field


def _check_offload_cudagraph_replay_across_sleep_wake(
    independent: bool, overlap: bool
) -> None:
    torch.cuda.set_device(0)
    _, groups, config, memory_plan, offload_field = _build_memory_saver_test_plan(
        independent=independent, overlap=overlap, host_budget=4 << 20
    )

    storage = plan_cache_storage(memory_plan, groups, offload=config, device="cuda")
    assert storage.register_host is True
    arena = CacheArena(
        memory_plan,
        "cuda",
        cache_group_specs=groups,
        enable_memory_saver=True,
        storage_plan=storage,
    )
    assert arena._registered_host_regions
    saver = arena.memory_saver_adapter
    state = arena.offload.fields[offload_field]
    host = arena.field(offload_field)

    device_tensors = [
        arena.regions[r.region_id] for r in storage.regions if r.placement == "device"
    ] + [buf for buf in state.device_buffers if buf.numel() > 0]
    device_addresses = [t.data_ptr() for t in device_tensors]
    host_addresses = {
        r.region_id: arena.regions[r.region_id].data_ptr()
        for r in storage.regions
        if r.placement == "host"
    }

    with saver.region(tag="cuda_graph", enable_cpu_backup=True):
        static_rids = torch.zeros(1, dtype=torch.int32, device="cuda")
        static_positions = torch.zeros(2, dtype=torch.int32, device="cuda")
        static_full = torch.zeros(2, dtype=torch.int32, device="cuda")
        static_selected = torch.full((2, 8), -1, dtype=torch.int32, device="cuda")
        static_accepted = torch.zeros(1, dtype=torch.int32, device="cuda")
        static_new_vals = torch.zeros((2, 1, 32), dtype=torch.bfloat16, device="cuda")
        static_out_hist0 = torch.zeros((3, 1, 32), dtype=torch.bfloat16, device="cuda")
        static_out_hist1 = torch.zeros((1, 32), dtype=torch.bfloat16, device="cuda")
        static_out_new1 = torch.zeros((1, 32), dtype=torch.bfloat16, device="cuda")

    graph_pool = torch.cuda.graph_pool_handle()

    def graph_body() -> None:
        stream = torch.cuda.current_stream()
        arena.offload.begin(static_rids, num_extends=0, stream=stream)
        arena.offload.prefetch(
            offload_field, static_selected, static_positions, static_full
        )
        mapped, write_slots = arena.offload.resolve(
            offload_field, static_selected, static_positions, static_full
        )
        state.device.index_copy_(0, write_slots.long(), static_new_vals)
        static_out_hist0.copy_(state.device.index_select(0, mapped[0, :3].long()))
        static_out_hist1.copy_(state.device.index_select(0, mapped[1, 1:2].long())[0])
        static_out_new1.copy_(state.device.index_select(0, mapped[1, 3:4].long())[0])
        arena.offload.commit(static_accepted)

    def prepare_inputs(seed: int, page_offset_from_end: int):
        rng = torch.Generator().manual_seed(seed)
        hist_row = (
            memory_plan.group("full_attention").page_count - page_offset_from_end
        ) * 8
        write_rows = (hist_row + 4, hist_row + 5)
        hist_vals = torch.randn(4, 1, 32, dtype=torch.bfloat16, generator=rng)
        host[hist_row : hist_row + 4].copy_(hist_vals)
        rejected_before = host[write_rows[1]].clone()
        new_vals = torch.randn(2, 1, 32, dtype=torch.bfloat16, generator=rng)

        static_rids.copy_(torch.tensor([1], dtype=torch.int32))
        static_positions.copy_(torch.tensor([40, 41], dtype=torch.int32))
        static_full.copy_(torch.tensor(list(write_rows), dtype=torch.int32))
        static_selected.copy_(
            torch.tensor(
                [
                    [
                        hist_row,
                        hist_row + 1,
                        hist_row + 2,
                        write_rows[0],
                        -1,
                        -1,
                        -1,
                        -1,
                    ],
                    [
                        hist_row,
                        hist_row + 3,
                        write_rows[0],
                        write_rows[1],
                        -1,
                        -1,
                        -1,
                        -1,
                    ],
                ],
                dtype=torch.int32,
            )
        )
        static_accepted.copy_(torch.tensor([1], dtype=torch.int32))
        static_new_vals.copy_(new_vals)
        return hist_vals, new_vals, write_rows, rejected_before

    capture_stream = torch.cuda.Stream()
    with torch.cuda.stream(capture_stream):
        prepare_inputs(seed=7, page_offset_from_end=2)
        graph_body()
    capture_stream.synchronize()
    arena.offload.synchronize()
    arena.clear()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with saver.region(tag="cuda_graph", enable_cpu_backup=True):
        with torch.cuda.graph(graph, pool=graph_pool, stream=capture_stream):
            graph_body()
    torch.cuda.synchronize()
    arena.clear()
    torch.cuda.synchronize()

    def replay_and_verify(seed: int, page_offset_from_end: int) -> None:
        hist_vals, new_vals, write_rows, rejected_before = prepare_inputs(
            seed=seed, page_offset_from_end=page_offset_from_end
        )
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        arena.offload.synchronize()
        assert torch.equal(static_out_hist0.cpu(), hist_vals[:3])
        assert torch.equal(static_out_hist1.cpu(), hist_vals[3])
        assert torch.equal(static_out_new1.cpu(), new_vals[1])
        assert torch.equal(host[write_rows[0]], new_vals[0])
        assert torch.equal(host[write_rows[1]], rejected_before)

    replay_and_verify(seed=11, page_offset_from_end=2)

    for cycle, pause_graph_pool in enumerate((False, True)):
        assert all(_cuda_address_mapped(addr) for addr in device_addresses)
        assert host.is_pinned()
        arena.prepare_release()
        torch.cuda.synchronize()
        arena.release_host_storage(synchronized=True)
        saver.pause(tag="kv_cache")
        if pause_graph_pool:
            saver.pause(tag="cuda_graph")
        try:
            gc.collect()
            torch.cuda.empty_cache()
            ordinary_bytes = sum(
                segment["total_size"]
                for segment in torch.cuda.memory_snapshot()
                if segment["device"] == torch.cuda.current_device()
                and tuple(segment["segment_pool_id"]) == (0, 0)
            )
            assert ordinary_bytes == 0
            assert not any(_cuda_address_mapped(addr) for addr in device_addresses)
            assert not host.is_pinned()
            for region_id, expected_ptr in host_addresses.items():
                assert arena.regions[region_id].data_ptr() == expected_ptr
        finally:
            if pause_graph_pool:
                saver.resume(tag="cuda_graph")
            restored_host = arena.restore_host_storage()
            saver.resume(tag="kv_cache")

        assert [t.data_ptr() for t in device_tensors] == device_addresses
        assert all(_cuda_address_mapped(addr) for addr in device_addresses)
        for buf in state.device_buffers:
            if buf.numel() > 0:
                buf.fill_(7)
        arena.clear(freshly_restored_host_regions=restored_host)
        torch.cuda.synchronize()
        assert host.is_pinned()
        assert host.eq(0).all()
        replay_and_verify(seed=101 + cycle * 37, page_offset_from_end=3 + cycle)


@pytest.mark.parametrize("independent", [False, True], ids=["coupled", "independent"])
@pytest.mark.parametrize("overlap", [True, False], ids=["overlap", "sync"])
def test_offload_cudagraph_replay_across_memory_saver_sleep_wake(independent, overlap):
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_offload_placement import "
                "_check_offload_cudagraph_replay_across_sleep_wake; "
                f"_check_offload_cudagraph_replay_across_sleep_wake({independent!r}, {overlap!r})",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=180,
        )


def test_memory_saver_rejects_unregistrable_coupled_host_budget():
    layout, groups, base_cfg, _, _ = _build_memory_saver_test_plan(
        independent=False, overlap=False, host_budget=4 << 20
    )
    # 3 * 512 = 1536 B fits logical coupled budget but rounds to 4096 B (> 1536 B).
    cfg = replace(base_cfg, host_budget_bytes=3 * 512, require_registered_host=False)
    plan = layout.bind(2)
    storage = plan_cache_storage(plan, groups, offload=cfg, device="cuda")
    assert storage.register_host is False
    with pytest.raises(ValueError, match="explicitly registered NVIDIA CUDA Host"):
        CacheArena(
            plan,
            "cuda",
            cache_group_specs=groups,
            enable_memory_saver=True,
            storage_plan=storage,
        )


@pytest.mark.parametrize("io_backend", ["direct", "kernel"])
def test_independent_offload_gpu_only_snapshot_retract_restore_decode_parity(
    io_backend,
):
    """End-to-end C++ Scheduler + multi-region GPU CacheArena + SparseKVOffload +
    HostCacheExecutor forced retract -> CoW partial tail restore -> decode parity."""
    from unittest.mock import patch

    from tokenspeed_engine import scheduler as ts

    from tokenspeed.runtime.cache.l2 import executor as executor_module
    from tokenspeed.runtime.cache.l2.sizing import RetractionPoolRequest
    from tokenspeed.runtime.cache.transfer.ops import RestoreOp, SnapshotOp
    from tokenspeed.runtime.engine.scheduler_utils import (
        cache_ops_from_plan,
        make_config,
        pool_to_cache_groups,
    )
    from tokenspeed.runtime.execution.slot_state import (
        pack_slot_rows,
        slot_state_image_bytes,
        unpack_slot_rows,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool

    full_group = CacheGroupSpec(
        group_id="full_attention",
        attn_kind="full_history",
        rows_per_page=8,
        entry_stride_tokens=1,
        transfer_policy="full_suffix",
        replayable=False,
    )
    index_group = CacheGroupSpec(
        group_id="dsa_index_k",
        attn_kind="full_history",
        rows_per_page=8,
        entry_stride_tokens=1,
        transfer_policy="full_suffix",
        replayable=False,
    )
    state_group = CacheGroupSpec(
        group_id="linear_state",
        attn_kind="state",
        transfer_policy="latest_snapshot",
        replayable=False,
    )
    swa_group = CacheGroupSpec(
        group_id="draft_swa",
        attn_kind="sliding_window",
        sliding_window_tokens=16,
        rows_per_page=8,
        entry_stride_tokens=1,
        transfer_policy="full_suffix",
        replayable=False,
    )
    groups = (full_group, index_group, state_group, swa_group)
    layout = pack(
        (
            (
                full_group,
                (
                    CacheFieldSpec(
                        "layer.0.latent_kv", "latent", (8, 1, 32), "bfloat16"
                    ),
                ),
            ),
            (
                index_group,
                (CacheFieldSpec("layer.0.index_k", "index", (8, 1, 16), "bfloat16"),),
            ),
            (
                state_group,
                (CacheFieldSpec("layer.1.state", "state", (1, 4, 16), "float32"),),
            ),
            (
                swa_group,
                (CacheFieldSpec("layer.2.k", "swa", (8, 1, 16), "bfloat16"),),
            ),
        ),
        prefix_granularity=8,
        cache_blocks_per_lcm_block={
            "full_attention": 1,
            "dsa_index_k": 2,
            "linear_state": 1,
            "draft_swa": 2,
        },
        alignment=256,
        max_padding_fraction=float("inf"),
    )
    offload_cfg = KVOffloadConfig(
        field_ids=("layer.0.latent_kv",),
        hot_tokens=32,
        reserved_tokens=8,
        request_slots=4,
        topk=4,
        queries=1,
        host_budget_bytes=max(256 << 10, 4 * mmap.PAGESIZE),
        overlap=True,
        cyclic_tokens=0,
        selection_consumers=(),
        independent_group_ids=("full_attention",),
        device_rows=256,
    )
    counts = independent_offload_page_counts(layout, offload_cfg)
    memory_plan = layout.bind(8, independent_group_page_counts=counts)
    storage = plan_cache_storage(
        memory_plan, groups, offload=offload_cfg, device="cuda"
    )
    arena = CacheArena(
        memory_plan,
        "cuda",
        cache_group_specs=groups,
        storage_plan=storage,
    )

    class _TestPool(CachePool):
        def __init__(self, shared_arena):
            self.arena = shared_arena
            self.layer_num = 3
            self._field_layer_offset = 0
            self.load_tracker = None

        def get_key_buffer(self, layer_id: int):
            raise NotImplementedError

        def get_value_buffer(self, layer_id: int):
            raise NotImplementedError

        def get_kv_buffer(self, layer_id: int):
            raise NotImplementedError

        def set_kv_buffer(self, *args, **kwargs):
            raise NotImplementedError

        def register_layerwise_load_tracker(self, tracker):
            self.load_tracker = tracker

    class _CudaSlotState:
        def __init__(self):
            self.rows = torch.zeros((4, 6), dtype=torch.int32, device="cuda")

        def slot_state_bytes(self) -> int:
            return slot_state_image_bytes((self.rows[0],))

        def export_slot_state(
            self, slot: int, out: torch.Tensor, stream, *, admission_id: int
        ) -> None:
            del admission_id
            pack_slot_rows((self.rows[slot],), out, stream)

        def import_slot_state(
            self, slot: int, src: torch.Tensor, stream, *, admission_id: int
        ) -> None:
            del admission_id
            unpack_slot_rows((self.rows[slot],), src, stream)

    pool = _TestPool(arena)
    slot_state = _CudaSlotState()
    snapshot_req = RetractionPoolRequest(
        host_gb=0.0,
        ratio=1.0,
        max_retracted_requests=2,
        tail_lcm_blocks_per_request=4,
    )
    with patch.object(executor_module, "_HOST_MEM_HEADROOM_BYTES", 0):
        host_exec = executor_module.HostCacheExecutor(
            pool,
            l2_tier=False,
            host_ratio=0.0,
            host_size_gb=0,
            host_register_chunk_bytes=0,
            host_register_serialize=False,
            snapshot_pool=snapshot_req,
            slot_state_exporters=(slot_state,),
            io_backend=io_backend,
            block_alignment=256,
            attn_tp_rank=0,
            kvp_rank=0,
            nprocs_per_node=1,
            world_cpu_group=None,
        )

    assert host_exec.host_group_packing[0] == 0
    assert all(p > 0 for p in host_exec.host_group_packing[1:])

    contract = arena.runtime_contract
    sched_cfg = make_config(
        num_device_pages=contract.num_lcm_blocks + 1,
        max_scheduled_tokens=64,
        max_batch_size=2,
        prefix_granularity=8,
        num_host_pages=0,
        disable_l2_cache=True,
        enable_l3_storage=False,
        role="null",
        prefix_cache_evict_policy="lru",
        evict_host_tail_checkpoints_first=False,
        prefix_cache_gds_prefill_cost=None,
        prefix_cache_gds_disk_block_costs=(),
        max_resident_requests=2,
        num_snapshot_pages=host_exec.num_snapshot_pages,
        host_group_packing=host_exec.host_group_packing,
        max_retracted_requests=host_exec.max_retracted_requests,
        storage_config=None,
        num_disk_pages=0,
        disk_config=None,
        host_write_policy="write_through",
        prefill_decode_interval=0,
        prefill_decode_min_interval=0,
        max_consecutive_prefill_rounds=0,
        prefill_interval_min_decoding=0,
        cache_groups=pool_to_cache_groups(pool),
        disable_prefix_cache=False,
        debug_force_retraction_interval=1,
        debug_force_retraction_max_per_request=1,
    )
    scheduler = ts.Scheduler(sched_cfg)
    req = ts.RequestSpec()
    req.request_id = "r_e2e"
    req.admission_id = 7
    req.tokens = list(range(1, 17))  # 16 prompt tokens (2 full pages)
    req.max_new_tokens = 4
    scheduler.submit_requests([req])

    host_kv = arena.field("layer.0.latent_kv")
    index_k = arena.field("layer.0.index_k").view(-1, 8, 1, 16)
    linear_state = arena.field("layer.1.state")
    draft_swa = arena.field("layer.2.k").view(-1, 8, 1, 16)
    offload_state = arena.offload.fields["layer.0.latent_kv"]

    execution_stream = torch.cuda.Stream()
    fence_stream = torch.cuda.Stream()
    usable_host_pages = contract.group_page_counts["full_attention"] - 1

    def _find_forward(plan):
        for op in plan.forward:
            if len(op.request_ids) > 0:
                return op
        return None

    def _gather_rows(req_slot: int, history_rows: list[int], write_row: int):
        req_t = torch.tensor([req_slot], dtype=torch.int32, device="cuda")
        topk_t = torch.tensor([history_rows], dtype=torch.int32, device="cuda")
        pos_t = torch.tensor([17], dtype=torch.int32, device="cuda")
        full_t = torch.tensor([write_row], dtype=torch.int32, device="cuda")
        arena.offload.begin(req_t, num_extends=0, stream=execution_stream)
        read_idx, _ = arena.offload.resolve("layer.0.latent_kv", topk_t, pos_t, full_t)
        with torch.cuda.stream(execution_stream):
            gathered = offload_state.device.index_select(0, read_idx.reshape(-1).long())
        execution_stream.synchronize()
        arena.offload.clear_step_state()
        return gathered.cpu()

    torch.manual_seed(42)
    stored = False
    restored = False
    decoded_after_restore = False
    pre_host_pages = None
    pre_host_full0 = None
    pre_host_full1 = None
    pre_host_tail = None
    pre_host_tail_page = None
    pre_index_gold = None
    pre_state_gold = None
    pre_swa_gold = None
    pre_slot_gold = None
    golden_gathered = None
    restore_cow_pair = None

    for step in range(12):
        plan = scheduler.next_execution_plan()
        assert not plan.aborts
        device_ops = cache_ops_from_plan(
            plan, request_admission=lambda _rid: 7, record_observations=False
        ).device

        # 1. Stream-ordered snapshot stores (must exclude independent Host group 0).
        snap_ops = [op for op in device_ops if isinstance(op, SnapshotOp)]
        if snap_ops:
            assert len(snap_ops) == 1
            assert all(t.group_id != 0 for t in snap_ops[0].transfers)
            assert scheduler.active_lcm_blocks() == 0
            assert (
                scheduler.cache_group_available_pages("full_attention")
                < usable_host_pages
            )
            host_exec.submit_write_backs(
                device_ops,
                prerequisite_stream=execution_stream,
                fence_stream=fence_stream,
            )
            torch.cuda.synchronize()
            done_events = host_exec.poll_results()
            assert [int(e.op_id) for e in done_events] == [int(snap_ops[0].op_id)]
            ev = ts.ExecutionEvent()
            for done in done_events:
                ev.add_event(done)
            scheduler.advance(ev)
            stored = True

            # Simulate GPU pool + slot-state reuse by clobbering all GPU pages & slots.
            index_k.zero_()
            linear_state.zero_()
            draft_swa.zero_()
            slot_state.rows.zero_()
            torch.cuda.synchronize()

        # 2. Device/Host page CoW copies and page zeroing (exact device.py order).
        copies = {
            gid: pairs
            for gid, pairs in plan.pages_to_copy_arrays().items()
            if len(pairs)
        }
        if copies:
            arena.copy_blocks(copies)
        zeroes = {
            gid: np.asarray(page_ids, dtype=np.int32)
            for gid, page_ids in dict(plan.pages_to_zero).items()
            if len(page_ids)
        }
        if zeroes:
            arena.zero_blocks(zeroes)

        # 3. Snapshot restores (must exclude group 0 and CoW the published partial tail).
        restore_ops = [op for op in device_ops if isinstance(op, RestoreOp)]
        if restore_ops:
            assert stored
            assert len(restore_ops) == 1
            assert all(t.group_id != 0 for t in restore_ops[0].transfers)
            assert "full_attention" in copies
            assert copies["full_attention"].shape == (1, 2)
            restore_cow_pair = tuple(int(x) for x in copies["full_attention"][0])
            assert restore_cow_pair[0] == pre_host_pages[2]
            assert restore_cow_pair[1] != pre_host_pages[2]

            host_exec.submit_load_backs(device_ops, prerequisite_stream=fence_stream)
            torch.cuda.synchronize()
            done_events = host_exec.poll_results()
            assert [int(e.op_id) for e in done_events] == [int(restore_ops[0].op_id)]
            ev = ts.ExecutionEvent()
            for done in done_events:
                ev.add_event(done)
            scheduler.advance(ev)
            restored = True

        # 4. Forward execution step.
        batch = _find_forward(plan)
        if batch is not None and len(batch.request_ids) > 0:
            tables = dict(batch.block_tables)
            host_pages = list(tables["full_attention"][0])
            idx_pages = list(tables["dsa_index_k"][0])
            state_pages = list(tables["linear_state"][0])
            swa_pages = list(tables["draft_swa"][0])
            req_slot = int(batch.request_pool_indices[0])

            if not stored and batch.num_extends() == 0:
                # First decode step (computes 17th token -> 2 full pages + 1-token partial tail at slot 2).
                pre_host_pages = list(host_pages)
                pre_host_full0 = torch.randn((8, 1, 32), dtype=torch.bfloat16)
                pre_host_full1 = torch.randn((8, 1, 32), dtype=torch.bfloat16)
                pre_host_tail = torch.randn((8, 1, 32), dtype=torch.bfloat16)
                host_kv[host_pages[0] * 8 : (host_pages[0] + 1) * 8].copy_(
                    pre_host_full0
                )
                host_kv[host_pages[1] * 8 : (host_pages[1] + 1) * 8].copy_(
                    pre_host_full1
                )
                # Write token 16 (row 0 of partial tail page) through SparseKVOffload commit path!
                tail_row = host_pages[2] * 8
                req_t = torch.tensor([req_slot], dtype=torch.int32, device="cuda")
                topk_t = torch.tensor(
                    [
                        [
                            host_pages[0] * 8,
                            host_pages[0] * 8 + 3,
                            host_pages[1] * 8 + 5,
                            tail_row,
                        ]
                    ],
                    dtype=torch.int32,
                    device="cuda",
                )
                pos_t = torch.tensor([16], dtype=torch.int32, device="cuda")
                full_t = torch.tensor([tail_row], dtype=torch.int32, device="cuda")
                arena.offload.begin(req_t, num_extends=0, stream=execution_stream)
                _, hot_write = arena.offload.resolve(
                    "layer.0.latent_kv", topk_t, pos_t, full_t
                )
                with torch.cuda.stream(execution_stream):
                    offload_state.device[hot_write[0].long()].copy_(
                        pre_host_tail[0].to("cuda")
                    )
                arena.offload.commit(
                    torch.tensor([1], dtype=torch.int32, device="cuda")
                )
                execution_stream.synchronize()
                arena.offload.synchronize()
                assert torch.equal(host_kv[tail_row], pre_host_tail[0])
                pre_host_tail_page = host_kv[
                    host_pages[2] * 8 : (host_pages[2] + 1) * 8
                ].clone()

                # Populate GPU pages and slot state.
                pre_index_gold = [
                    torch.randn((8, 1, 16), dtype=torch.bfloat16, device="cuda")
                    for _ in range(3)
                ]
                for s in range(3):
                    index_k[idx_pages[s]].copy_(pre_index_gold[s])
                pre_state_gold = torch.randn(
                    (1, 4, 16), dtype=torch.float32, device="cuda"
                )
                linear_state[state_pages[1]].copy_(pre_state_gold)
                pre_swa_gold = {
                    s: torch.randn((8, 1, 16), dtype=torch.bfloat16, device="cuda")
                    for s, p in enumerate(swa_pages[:3])
                    if p > 0
                }
                for s, val in pre_swa_gold.items():
                    draft_swa[swa_pages[s]].copy_(val)
                pre_slot_gold = torch.tensor(
                    [101, 202, 303, 404, 505, 606], dtype=torch.int32, device="cuda"
                )
                slot_state.rows[req_slot].copy_(pre_slot_gold)
                torch.cuda.synchronize()

                # Baseline SparseKVOffload gather covering both full pages and the partial tail.
                golden_gathered = _gather_rows(
                    req_slot,
                    [
                        host_pages[0] * 8 + 1,
                        host_pages[1] * 8 + 7,
                        tail_row,
                        host_pages[0] * 8 + 4,
                    ],
                    host_pages[2] * 8 + 1,
                )
            elif restored:
                # Verify full Host pages stayed in place and published partial tail CoW'd cleanly.
                assert host_pages[0] == pre_host_pages[0]
                assert host_pages[1] == pre_host_pages[1]
                assert host_pages[2] == restore_cow_pair[1]
                assert host_pages[2] != pre_host_pages[2]
                assert torch.equal(
                    host_kv[host_pages[0] * 8 : (host_pages[0] + 1) * 8], pre_host_full0
                )
                assert torch.equal(
                    host_kv[host_pages[1] * 8 : (host_pages[1] + 1) * 8], pre_host_full1
                )
                assert torch.equal(
                    host_kv[host_pages[2] * 8 : (host_pages[2] + 1) * 8],
                    pre_host_tail_page,
                )
                # Original published tail page stays immutable for prefix hitters.
                assert torch.equal(
                    host_kv[pre_host_pages[2] * 8 : (pre_host_pages[2] + 1) * 8],
                    pre_host_tail_page,
                )

                # Verify restored GPU pages (index_k, linear_state, draft_swa) and slot state.
                for s in range(3):
                    assert torch.equal(index_k[idx_pages[s]], pre_index_gold[s])
                assert torch.equal(linear_state[state_pages[1]], pre_state_gold)
                for s, val in pre_swa_gold.items():
                    assert torch.equal(draft_swa[swa_pages[s]], val)
                assert torch.equal(slot_state.rows[req_slot], pre_slot_gold)

                # Invalidate offload cache residency on rebound slot (matches runtime bind_stop_criteria).
                arena.offload.reset_requests(
                    torch.tensor([req_slot], dtype=torch.int64, device="cuda"),
                    stream=execution_stream,
                )
                restored_tail_row = host_pages[2] * 8
                post_gathered = _gather_rows(
                    req_slot,
                    [
                        host_pages[0] * 8 + 1,
                        host_pages[1] * 8 + 7,
                        restored_tail_row,
                        host_pages[0] * 8 + 4,
                    ],
                    host_pages[2] * 8 + 1,
                )
                assert torch.equal(post_gathered, golden_gathered)
                decoded_after_restore = True

            ext = ts.ForwardEvent.ExtendResult()
            ext.request_id = "r_e2e"
            ext.tokens = [500 + step]
            scheduler.advance(ts.ExecutionEvent().add_event(ext))
            if decoded_after_restore:
                break

    assert stored and restored and decoded_after_restore
    fin = ts.ForwardEvent.Finish()
    fin.request_id = "r_e2e"
    scheduler.advance(ts.ExecutionEvent().add_event(fin))
    scheduler.next_execution_plan()
    assert scheduler.clear_cache()
    assert scheduler.cache_group_available_pages("full_attention") == usable_host_pages
    assert scheduler.empty_lcm_blocks() == arena.runtime_contract.num_lcm_blocks
