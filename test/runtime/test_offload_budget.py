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

"""Fixed hot reservation and the existing scheduler admission gate."""

import mmap
from dataclasses import replace
from test.ci_system.ci_register import register_cuda_ci
from types import SimpleNamespace

import pytest
import tokenspeed_engine.scheduler as ts
import torch
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.layers.attention.kv_cache.offload_config import (
    KVOffloadConfig,
    KVOffloadPolicy,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.ownership import (
    CacheLayerOwnership,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    CacheFieldSpec,
    pack,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import CachePoolSpec
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    FULL_ATTENTION,
    CacheGroupSpec,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.storage import (
    OffloadFieldWorkspace,
    compute_offload_capacity,
    independent_offload_page_counts,
    plan_cache_storage,
)
from tokenspeed.runtime.layers.attention.registry import _narrow_spec_for_pp

register_cuda_ci(est_time=10, suite="runtime-1gpu")


def geometry(*, full_field_id="full", hot_field_id="hot"):
    group = CacheGroupSpec(
        group_id="history",
        attn_kind="full_history",
        rows_per_page=8,
        entry_stride_tokens=1,
        transfer_policy="full_suffix",
        replayable=False,
    )
    layout = pack(
        (
            (
                group,
                (
                    CacheFieldSpec(full_field_id, "full", (8, 1, 32), "bfloat16"),
                    CacheFieldSpec(hot_field_id, "hot", (8, 1, 32), "bfloat16"),
                ),
            ),
        ),
        prefix_granularity=8,
        cache_blocks_per_lcm_block={"history": 1},
        alignment=256,
        max_padding_fraction=0.25,
    )
    config = KVOffloadPolicy((hot_field_id,), 64, 4, 16, 1, 1 << 20, True, 0, ()).bind(
        request_slots=8, device_rows=1024
    )
    return layout, (group,), config


def solve(budget, *, cap, probe=None):
    layout, groups, config = geometry()
    parents, actual = compute_offload_capacity(
        layout,
        groups,
        offload=config,
        device_budget_bytes=budget,
        max_lcm_blocks=cap,
        probe_lcm_blocks=probe,
    )
    plan = plan_cache_storage(layout.bind(parents), groups, offload=actual)
    return actual, plan


def test_spare_memory_does_not_grow_pool_past_configured_concurrency():
    a, p = solve(1 << 20, cap=32)
    b, q = solve((1 << 20) + 4096, cap=32)
    assert a.device_rows == b.device_rows == 544
    assert p.device_history_bytes == q.device_history_bytes == 33 * 8 * 64
    assert a.device_rows == a.hot_rows
    assert p.device_budget_bytes == q.device_budget_bytes < 1 << 20
    assert p.device_budget_bytes - p.fixed_device_bytes == p.device_history_bytes


def test_host_cap_leaves_spare_device_budget_unallocated():
    layout, groups, cfg = geometry()
    cfg = replace(cfg, host_budget_bytes=10 * 8 * 64)
    parents, actual = compute_offload_capacity(
        layout,
        groups,
        offload=cfg,
        device_budget_bytes=1 << 20,
        max_lcm_blocks=128,
        probe_lcm_blocks=None,
    )
    plan = plan_cache_storage(layout.bind(parents), groups, offload=actual)
    assert parents == 9
    assert plan.host_bytes == cfg.host_budget_bytes
    assert actual.device_rows == 544
    assert plan.device_budget_bytes < 1 << 20


@pytest.mark.parametrize(
    ("host_budget", "register_host"),
    [(3 * 512, False), (mmap.PAGESIZE + 2 * 512, False), (3 * mmap.PAGESIZE, True)],
)
def test_coupled_host_budget_preserves_capacity_with_allocator_rounding(
    host_budget, register_host
):
    layout, groups, cfg = geometry()
    parents, cfg = compute_offload_capacity(
        layout,
        groups,
        offload=replace(cfg, host_budget_bytes=host_budget),
        device_budget_bytes=1 << 22,
        max_lcm_blocks=host_budget // 512,
        probe_lcm_blocks=None,
    )
    storage = plan_cache_storage(layout.bind(parents), groups, offload=cfg)
    assert storage.host_bytes == host_budget
    assert storage.register_host is register_host


@pytest.mark.parametrize("budget_rows", [208, 215, 256, 543, 544, 1000])
@pytest.mark.parametrize("probe", [None, 1])
def test_fixed_pool_must_fit_without_reducing_concurrency(budget_rows, probe):
    layout, groups, cfg = geometry()
    unit = plan_cache_storage(layout.bind(1), groups, offload=cfg)
    overhead = unit.fixed_device_bytes - unit.workspaces[0].device_rows * 64
    budget = overhead + unit.device_history_bytes + budget_rows * 64
    if budget_rows < 544:
        with pytest.raises(ValueError, match="fixed hot pool"):
            solve(budget, cap=1, probe=probe)
    else:
        actual, plan = solve(budget, cap=1, probe=probe)
        assert actual.device_rows == 544
        assert plan.device_budget_bytes <= budget


@pytest.mark.parametrize("request_slots,expected_rows", [(3, 208), (4, 272), (8, 544)])
def test_concurrency_sets_pool_demand(request_slots, expected_rows):
    layout, groups, cfg = geometry()
    cfg = replace(cfg, request_slots=request_slots)
    _, actual = compute_offload_capacity(
        layout,
        groups,
        offload=cfg,
        device_budget_bytes=1 << 20,
        max_lcm_blocks=32,
        probe_lcm_blocks=None,
    )
    assert actual.device_rows == expected_rows


@pytest.mark.parametrize("probe", [None, 2])
def test_fixed_pool_does_not_keep_obsolete_extend_staging(probe):
    layout, groups, cfg = geometry()
    cfg = replace(cfg, device_rows=1032)
    _, actual = compute_offload_capacity(
        layout,
        groups,
        offload=cfg,
        device_budget_bytes=1 << 20,
        max_lcm_blocks=32,
        probe_lcm_blocks=probe,
    )
    assert actual.device_rows == 544
    assert actual.device_rows == actual.hot_rows


def test_bound_config_rejects_incomplete_request_partitions():
    _, _, cfg = geometry()
    with pytest.raises(ValueError, match="all request slots"):
        replace(cfg, device_rows=cfg.hot_rows - 1)


def test_history_uses_only_the_balance_after_fixed_costs():
    layout, groups, cfg = geometry()
    actual, unit = solve(1 << 20, cap=1)
    budget = unit.device_budget_bytes + 3 * 512
    parents, bound = compute_offload_capacity(
        layout,
        groups,
        offload=cfg,
        device_budget_bytes=budget,
        max_lcm_blocks=100,
        probe_lcm_blocks=None,
    )
    assert parents == 4
    assert bound.device_rows == actual.device_rows
    plan = plan_cache_storage(layout.bind(parents), groups, offload=bound)
    assert plan.device_budget_bytes == budget


def test_probe_does_not_allocate_the_serving_pool_twice():
    cfg, plan = solve(1 << 30, cap=1024, probe=2)
    assert cfg.device_rows == 544
    assert plan.device_budget_bytes < 1 << 20


def test_remote_pd_landing_holds_the_only_hot_request_partition():
    cfg = ts.SchedulerConfig()
    cfg.role = ts.SchedulerConfig.Role.D
    cfg.prefix_granularity = 64
    cfg.num_device_pages = 129
    cfg.max_batch_size = 1  # The configured B is also the fixed hot partition count.
    cfg.max_resident_requests = 1
    cfg.max_scheduled_tokens = 64
    cfg.decode_input_tokens = 1
    cfg.disable_l2_cache = True
    cfg.num_snapshot_pages = 1
    cfg.disable_prefix_cache = True
    cfg.cache_groups = [
        ts.CacheGroupConfig(
            group_id="history",
            block_granularity=64,
            total_pages=129,
            attn_kind=ts.AttnKind.Full,
            transfer_policy=ts.CacheTransferPolicy.FullSuffix,
        )
    ]
    scheduler = ts.Scheduler(cfg)
    for rid in ("first", "second"):
        spec = ts.RequestSpec()
        spec.request_id, spec.tokens, spec.max_new_tokens = rid, list(range(65)), 16
        scheduler.submit_requests([spec])
        scheduler.advance(ts.ExecutionEvent().add_event(ts.PD.BootstrappedEvent(rid)))
    first = scheduler.next_execution_plan()
    assert list(first.remote_prefill.request_ids) == ["first"]
    assert scheduler.next_execution_plan().remote_prefill is None
    scheduler.advance(
        ts.ExecutionEvent().add_event(ts.PD.RemotePrefillDoneEvent("first", 100))
    )
    decode = scheduler.next_execution_plan()
    assert list(decode.forward[0].request_ids) == ["first"]
    event = ts.ForwardEvent.Abort()
    event.request_id = "first"
    scheduler.advance(ts.ExecutionEvent().add_event(event))
    for _ in range(4):
        plan = scheduler.next_execution_plan()
        assert plan.remote_prefill is None
        assert scheduler.allocated_request_slots() == 1
        assert scheduler.active_decode_slots() == 1

    # Cancellation does not retire a forward that can still write this row.
    result = ts.ForwardEvent.ExtendResult()
    result.request_id, result.tokens = "first", [101]
    scheduler.advance(ts.ExecutionEvent().add_event(result))
    assert scheduler.allocated_request_slots() == 0
    assert scheduler.active_decode_slots() == 0
    admitted = scheduler.next_execution_plan()
    assert list(admitted.remote_prefill.request_ids) == ["second"]
    assert list(admitted.remote_prefill.request_pool_indices) == list(
        first.remote_prefill.request_pool_indices
    )


def test_decode_capacity_abort_releases_the_request_partition_without_recovery():
    cfg = ts.SchedulerConfig()
    cfg.role = ts.SchedulerConfig.Role.D
    cfg.prefix_granularity = 256
    cfg.num_device_pages = 65
    cfg.num_snapshot_pages = 1
    cfg.max_retracted_requests = 0
    cfg.max_batch_size = 2
    cfg.max_resident_requests = 2
    cfg.max_scheduled_tokens = 256
    cfg.decode_input_tokens = 1
    cfg.disable_l2_cache = True
    cfg.disable_prefix_cache = True
    cfg.cache_groups = [
        ts.CacheGroupConfig(
            group_id="history",
            block_granularity=256,
            total_pages=65,
            attn_kind=ts.AttnKind.Full,
            transfer_policy=ts.CacheTransferPolicy.FullSuffix,
        )
    ]
    scheduler = ts.Scheduler(cfg)

    def submit(rid, max_new_tokens):
        spec = ts.RequestSpec()
        spec.request_id = rid
        start = sum(map(ord, rid))
        spec.tokens = list(range(start, start + 65))
        spec.max_new_tokens = max_new_tokens
        scheduler.submit_requests([spec])
        scheduler.advance(ts.ExecutionEvent().add_event(ts.PD.BootstrappedEvent(rid)))

    def complete(plan):
        if plan.remote_prefill is not None:
            for rid, slot in zip(
                plan.remote_prefill.request_ids,
                plan.remote_prefill.request_pool_indices,
                strict=True,
            ):
                slots[rid] = slot
                scheduler.advance(
                    ts.ExecutionEvent().add_event(
                        ts.PD.RemotePrefillDoneEvent(rid, 100)
                    )
                )
        for operation in plan.forward:
            for rid in operation.request_ids:
                event = ts.ForwardEvent.ExtendResult()
                event.request_id = rid
                event.tokens = [101]
                scheduler.advance(ts.ExecutionEvent().add_event(event))

    slots = {}
    submit("first", 12000)
    submit("second", 12000)
    for _ in range(10000):
        plan = scheduler.next_execution_plan()
        if plan.aborts:
            break
        complete(plan)
    else:
        pytest.fail("decode growth never reached the no-pool capacity abort")

    assert len(plan.aborts) == 1
    victim = plan.aborts[0].request_id
    assert victim in slots
    assert scheduler.retracted_size() == 0
    assert not plan.cache, "abort must not create a snapshot or restore operation"
    assert all(victim not in operation.request_ids for operation in plan.forward)
    complete(plan)

    submit("replacement", 1)
    for _ in range(4):
        plan = scheduler.next_execution_plan()
        assert all(victim not in operation.request_ids for operation in plan.forward)
        complete(plan)
        if "replacement" in slots:
            break
    else:
        pytest.fail("capacity abort did not release the request partition")
    assert slots["replacement"] == slots[victim]
    assert scheduler.retracted_size() == 0


def test_all_host_history_uses_the_joint_row_cost():
    layout, groups, cfg = geometry()
    cfg = replace(cfg, field_ids=("full", "hot"))
    unit = plan_cache_storage(layout.bind(1), groups, offload=cfg)
    overhead = unit.fixed_device_bytes - cfg.device_rows * 128
    budget = overhead + cfg.hot_rows * 128
    parents, actual = compute_offload_capacity(
        layout,
        groups,
        offload=cfg,
        device_budget_bytes=budget,
        max_lcm_blocks=32,
        probe_lcm_blocks=None,
    )
    plan = plan_cache_storage(layout.bind(parents), groups, offload=actual)
    assert parents == 32
    assert plan.device_history_bytes == 0
    assert sum(w.row_bytes for w in plan.workspaces) == 128
    assert actual.device_rows == 544
    assert plan.device_budget_bytes <= budget
    assert {w.device_rows for w in plan.workspaces} == {actual.device_rows}


def independent_geometry():
    history = CacheGroupSpec(
        group_id="history",
        attn_kind="full_history",
        rows_per_page=8,
        entry_stride_tokens=1,
        transfer_policy="full_suffix",
        replayable=False,
    )
    device = replace(history, group_id="device")
    layout = pack(
        (
            (history, (CacheFieldSpec("host", "host", (8, 32), "bfloat16"),)),
            (device, (CacheFieldSpec("device", "device", (8, 32), "bfloat16"),)),
        ),
        prefix_granularity=8,
        cache_blocks_per_lcm_block={"history": 1, "device": 1},
        max_padding_fraction=1,
    )
    cfg = KVOffloadPolicy(
        ("host",),
        64,
        4,
        16,
        1,
        mmap.PAGESIZE + 511,
        True,
        0,
        (),
        independent_group_ids=("history",),
    ).bind(request_slots=8, device_rows=544)
    return layout, (history, device), cfg


def test_independent_host_budget_does_not_limit_device_parents():
    layout, groups, cfg = independent_geometry()
    expected_pages = mmap.PAGESIZE // 512
    counts = independent_offload_page_counts(layout, cfg)
    assert counts == {"history": expected_pages}
    unit = layout.bind(1, independent_group_page_counts=counts)
    workspace = plan_cache_storage(unit, groups, offload=cfg).fixed_device_bytes
    parents, cfg = compute_offload_capacity(
        layout,
        groups,
        offload=cfg,
        device_budget_bytes=workspace + 17 * 512,
        max_lcm_blocks=32,
        probe_lcm_blocks=None,
    )
    assert parents == 16
    plan = layout.bind(parents, independent_group_page_counts=counts)
    storage = plan_cache_storage(plan, groups, offload=cfg)
    assert plan.group("device").page_count == 17
    assert plan.lcm_block_bytes == 512
    assert storage.host_bytes == expected_pages * 512
    assert storage.device_history_bytes == 17 * 512
    assert plan.arena_bytes == storage.host_bytes + storage.device_history_bytes
    with pytest.raises(ValueError, match="entire host-only group"):
        independent_offload_page_counts(layout, replace(cfg, field_ids=("device",)))


def test_all_independent_offload_does_not_allocate_max_lcm_parents():
    history = CacheGroupSpec(
        group_id="history",
        attn_kind="full_history",
        rows_per_page=8,
        entry_stride_tokens=1,
        transfer_policy="full_suffix",
        replayable=False,
    )
    layout = pack(
        ((history, (CacheFieldSpec("host", "host", (8, 32), "bfloat16"),)),),
        prefix_granularity=8,
        cache_blocks_per_lcm_block={"history": 1},
        max_padding_fraction=1,
    )
    cfg = KVOffloadPolicy(
        ("host",),
        64,
        4,
        16,
        1,
        mmap.PAGESIZE + 511,
        True,
        0,
        (),
        independent_group_ids=("history",),
    ).bind(request_slots=8, device_rows=544)
    expected_pages = mmap.PAGESIZE // 512
    counts = independent_offload_page_counts(layout, cfg)
    assert counts == {"history": expected_pages}
    parents, _ = compute_offload_capacity(
        layout,
        (history,),
        offload=cfg,
        device_budget_bytes=1 << 24,
        max_lcm_blocks=(1 << 31) - 1,
        probe_lcm_blocks=None,
        independent_group_page_counts=counts,
    )
    # Bounded by usable independent pages (expected_pages - 1), never 2**31 - 1.
    assert parents == expected_pages - 1


def test_independent_page_count_caps_within_int32():
    layout, _, cfg = independent_geometry()
    huge_cfg = replace(cfg, host_budget_bytes=1 << 50)
    counts = independent_offload_page_counts(layout, huge_cfg)
    assert counts == {"history": (1 << 31) - 1}
    with pytest.raises(ValueError, match="independent page count exceeds"):
        layout.bind(1, independent_group_page_counts={"history": 1 << 31})


def test_independent_layout_visualization_has_no_negative_padding():
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.visualization import (
        format_cache_layout,
    )

    layout, _, cfg = independent_geometry()
    counts = independent_offload_page_counts(layout, cfg)
    plan = layout.bind(4, independent_group_page_counts=counts)
    rendered = format_cache_layout(plan)
    assert "padding=-" not in rendered
    assert "independent" in rendered
    assert f"independent_total={counts['history'] * 512:,} B" in rendered


def test_probe_clamps_independent_host_pool_and_validates_budget():
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.base import CacheRecipe

    layout, groups, cfg = independent_geometry()
    history, device = groups
    big_policy = KVOffloadPolicy(
        ("host",),
        64,
        4,
        16,
        1,
        16 << 20,  # 16 MiB -> 32,768 serving pages
        True,
        0,
        (),
        independent_group_ids=("history",),
    )

    class DummyIndependentRecipe(CacheRecipe):
        family = "dummy_indep"
        max_padding_fraction = 1.0

        def __init__(self, *, policy, probe_batch_rows, token_limit=None):
            self._policy = policy
            super().__init__(
                server_args=SimpleNamespace(
                    disaggregation_mode="decode",
                    chunked_prefill_size=256,
                    enable_prefix_caching=True,
                    enable_qsa_prefill_bf16_scratch=False,
                    max_total_tokens=token_limit,
                    mapping=SimpleNamespace(has_pp=False, pp_size=1),
                ),
                model_config=SimpleNamespace(num_attention_layers=2),
                attn_config=SimpleNamespace(
                    device="cpu",
                    max_bs=4,
                    max_resident_requests=4,
                    context_len=1024,
                ),
                draft_model_config=None,
                draft_attn_config=None,
                cache_budget_bytes=1 << 28,
                decode_input_tokens=1,
                overlap_schedule_depth=0,
                probe_batch_rows=probe_batch_rows,
            )

        @property
        def layer_types(self):
            return ("full_attention", "full_attention")

        @property
        def prefix_granularity(self):
            return 8

        def groups(self):
            return (
                (history, (CacheFieldSpec("host", "host", (8, 32), "bfloat16"),)),
                (device, (CacheFieldSpec("device", "device", (8, 32), "bfloat16"),)),
            )

        def packing(self, groups):
            return {"history": 1, "device": 1}

        def offload_policy(self):
            return self._policy

        def select_num_lcm_blocks(self, layout, *, max_lcm_blocks: int) -> int:
            if self.token_limit is None:
                return max_lcm_blocks
            # Verify offload serving path invokes recipe's select_num_lcm_blocks.
            return min(max_lcm_blocks, 7)

    serving = DummyIndependentRecipe(policy=big_policy, probe_batch_rows=None).setup()
    probe = DummyIndependentRecipe(policy=big_policy, probe_batch_rows=2).setup()
    assert serving.spec.memory_plan.group("history").page_count == 32768
    # Probe clamps to 1 + max(1, probe_batch_rows, max_resident_requests) = 3 (not 32,768!).
    assert probe.spec.memory_plan.group("history").page_count == 3
    assert probe.spec.storage_plan.host_bytes == 3 * 512

    # Offload serving path honors recipe select_num_lcm_blocks under --max-total-tokens.
    limited = DummyIndependentRecipe(
        policy=big_policy, probe_batch_rows=None, token_limit=65536
    ).setup()
    assert limited.spec.memory_plan.num_lcm_blocks == 7

    # Probe still fails fast when configured host budget cannot hold null + 1 live page.
    tiny_policy = replace(big_policy, host_budget_bytes=512)
    with pytest.raises(ValueError, match="null page and a live page"):
        DummyIndependentRecipe(policy=tiny_policy, probe_batch_rows=2).setup()


def test_arena_copy_syncs_offload_and_clear_zeroes_host_on_cpu(monkeypatch):
    from tokenspeed.runtime.layers.attention.kv_cache import arena as arena_mod
    from tokenspeed.runtime.layers.attention.kv_cache import offload as offload_mod
    from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena

    layout, groups, cfg = independent_geometry()
    plan = layout.bind(2, independent_group_page_counts={"history": 5})
    storage = plan_cache_storage(plan, groups, offload=cfg, device="cpu")
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: object())
    monkeypatch.setattr(torch.cuda, "Event", object)
    monkeypatch.setattr(offload_mod, "reset_lru", lambda *args, **kwargs: None)

    arena = CacheArena(
        plan, device="cpu", cache_group_specs=groups, storage_plan=storage
    )
    assert arena.unified_host_storage is not None
    sync_calls = 0
    zero_device_calls = []

    def fake_sync():
        nonlocal sync_calls
        sync_calls += 1

    monkeypatch.setattr(arena.offload, "synchronize", fake_sync)
    monkeypatch.setattr(arena.offload, "clear", lambda: None)
    monkeypatch.setattr(
        arena_mod,
        "zero_byte_ranges",
        lambda buf, ranges, device: zero_device_calls.append(buf.device.type),
    )

    import numpy as np

    host_field = arena.field("host")
    expected_pages = cfg.host_budget_bytes // 512
    assert host_field.shape == (expected_pages, 8, 32)
    host_field[1].fill_(7)
    arena.copy_blocks({"history": np.asarray([[1, 2]], dtype=np.int32)})
    assert sync_calls == 1
    assert torch.equal(host_field[2], host_field[1])

    arena.clear()
    assert sync_calls == 2
    assert torch.count_nonzero(host_field) == 0
    # Host region was zeroed on CPU, not via PCIe zero_byte_ranges.
    assert "cpu" not in zero_device_calls


def test_independent_host_arena_on_cpu_skips_cuda_registration_on_cuda_build(
    monkeypatch,
):
    from tokenspeed.runtime.layers.attention.kv_cache import offload as offload_mod
    from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena

    layout, groups, cfg = independent_geometry()
    plan = layout.bind(2, independent_group_page_counts={"history": 5})
    storage = plan_cache_storage(plan, groups, offload=cfg, device="cpu")
    assert storage.register_host
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: object())
    monkeypatch.setattr(torch.cuda, "Event", object)
    monkeypatch.setattr(offload_mod, "reset_lru", lambda *args, **kwargs: None)

    arena = CacheArena(
        plan, device="cpu", cache_group_specs=groups, storage_plan=storage
    )
    assert arena.unified_host_storage is not None
    assert arena.unified_host_storage._registered_backing is None
    expected_pages = cfg.host_budget_bytes // 512
    assert arena.field("host").shape == (expected_pages, 8, 32)


def test_layout_from_lcm_plan_uses_nonnegative_offset_for_independent_plane():
    from tokenspeed.runtime.cache.transfer.layout import layout_from_lcm_plan

    layout, _, cfg = independent_geometry()
    plan = layout.bind(2, independent_group_page_counts={"history": 5})
    transfer = layout_from_lcm_plan(
        plan,
        buffer=torch.empty(plan.arena_bytes, dtype=torch.uint8),
        consumers=(("host", "device"),),
    )
    by_field = {
        field.field_id: field for group in transfer.groups for field in group.fields
    }
    assert by_field[
        "host"
    ].device_block_zero_offset_bytes == plan.field_page_byte_offset("host", 0)
    assert by_field["host"].device_block_zero_offset_bytes >= 0


def test_independent_host_arena_uses_pinned_allocator_without_nvidia_cuda(monkeypatch):
    from tokenspeed.runtime.cache.host_allocation import (
        HOST_BUFFER_ALIGNMENT_BYTES,
        HostDramAllocator,
    )
    from tokenspeed.runtime.layers.attention.kv_cache import offload as offload_mod
    from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena

    layout, groups, cfg = independent_geometry()
    plan = layout.bind(2, independent_group_page_counts={"history": 5})
    storage = plan_cache_storage(plan, groups, offload=cfg, device="cpu")
    assert storage.register_host
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: object())
    monkeypatch.setattr(torch.cuda, "Event", object)
    monkeypatch.setattr(offload_mod, "reset_lru", lambda *args, **kwargs: None)

    arena = CacheArena(
        plan, device="cpu", cache_group_specs=groups, storage_plan=storage
    )
    assert arena.unified_host_storage is not None
    assert arena.unified_host_storage._registered_backing is None
    assert arena.unified_host_storage.register_chunk_bytes == 0
    expected_pages = cfg.host_budget_bytes // 512
    assert arena.field("host").shape == (expected_pages, 8, 32)
    assert arena.allocated_host_bytes == expected_pages * 512

    empty = torch.empty
    pinned_allocations = []

    def empty_without_pinning(*size, pin_memory=False, **kwargs):
        if pin_memory:
            pinned_allocations.append(size)
        return empty(*size, **kwargs)

    monkeypatch.setattr(torch, "empty", empty_without_pinning)
    allocator = HostDramAllocator(
        device="cuda:0",
        numa_node=None,
        register_chunk_bytes=128 << 20,
        register_serialize=False,
    )
    buf, backing = allocator.allocate_contiguous(arena.allocated_host_bytes, align=True)
    assert backing is None
    assert buf.data_ptr() % HOST_BUFFER_ALIGNMENT_BYTES == 0
    assert pinned_allocations == [
        (arena.allocated_host_bytes + HOST_BUFFER_ALIGNMENT_BYTES - 1,)
    ]


def test_independent_host_arena_binds_sparse_rows():
    from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena

    if not torch.cuda.is_available() or not current_platform().is_hopper_plus:
        pytest.skip("sparse KV offload CuTe kernels require NVIDIA SM90+")

    layout, groups, cfg = independent_geometry()
    cfg = replace(cfg, host_budget_bytes=mmap.PAGESIZE)
    plan = layout.bind(2, independent_group_page_counts={"history": 5})
    storage = plan_cache_storage(plan, groups, offload=cfg, device="cuda:0")
    arena = CacheArena(
        plan, device="cuda:0", cache_group_specs=groups, storage_plan=storage
    )
    try:
        expected_pages = mmap.PAGESIZE // 512
        history = arena.field("host")
        assert arena.unified_host_storage is not None
        assert history.is_pinned() and history.is_contiguous()
        assert arena.runtime_contract.virtual_block_counts == {
            "history": expected_pages,
            "device": 3,
        }
        assert (
            arena.allocated_host_bytes
            == expected_pages * 512
            == arena.unified_host_storage.total_allocation_bytes
        )
        assert (
            arena.allocated_device_bytes
            == storage.device_history_bytes + storage.persistent_workspace_bytes
        )
        assert history.shape == (expected_pages, 8, 32)
        history[-1, -1].fill_(3)
        offload = arena.offload
        offload.begin(
            torch.tensor([1], device="cuda:0", dtype=torch.int32),
            num_extends=0,
            stream=torch.cuda.current_stream(),
        )
        hot_row = cfg.buffer_tokens
        last_row = history.shape[0] * history.shape[1] - 1
        offload.seed(
            "host",
            torch.tensor([[last_row]], device="cuda:0", dtype=torch.int64),
            torch.tensor([[hot_row]], device="cuda:0", dtype=torch.int64),
        )
        torch.testing.assert_close(
            offload.fields["host"].device[hot_row].cpu(), history[-1, -1]
        )
    finally:
        arena.release_probe_storage()


def test_large_query_hash_scratch_is_prepaid():
    layout, groups, config = geometry()
    config = replace(
        config,
        hot_tokens=4096,
        reserved_tokens=32,
        topk=2048,
        queries=32,
        device_rows=8 * (4096 + 32),
    )
    plan = plan_cache_storage(layout.bind(1), groups, offload=config)
    metadata = dict(plan.workspaces[0].metadata)
    assert metadata["entry_dest"] == 8 * 32 * 2048
    assert metadata["hash_keys"] == metadata["hash_owners"] == 8 * 131072
    # The allocator consumes exactly this list, so the global-table mode cannot
    # allocate a separate unbudgeted per-request hash after admission.
    assert metadata == config.metadata_counts()


@pytest.mark.parametrize(
    "limit,entries",
    [
        (229568, 0),
        (229567, 0),
        (147648, 0),
        (147647, 8 * 32768),
        (99 * 1024, 8 * 32768),
    ],
)
def test_w8_hash_budget_includes_full_cta_scratch(monkeypatch, limit, entries):
    # Simulate devices with room for the single-table SMEM plan (229,568 B),
    # the two-tier ring-filtered SMEM plan (147,648 B), one byte short of it,
    # or a smaller-SMEM GPU that must fall back to the global table.
    device = torch.device("cuda:1")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda selected_device: SimpleNamespace(
            shared_memory_per_block_optin=limit if selected_device == device else 229568
        ),
    )
    layout, groups, config = geometry(
        full_field_id="layer.0.full", hot_field_id="layer.1.hot"
    )
    config = replace(
        config,
        hot_tokens=8192,
        reserved_tokens=1032,
        queries=8,
        topk=2048,
        device_rows=8 * 9224,
    )
    memory_plan = layout.bind(1)
    plan = plan_cache_storage(memory_plan, groups, offload=config, device=device)
    metadata = dict(plan.workspaces[0].metadata)
    assert metadata["hash_keys"] == metadata["hash_owners"] == entries

    spec = CachePoolSpec(
        family="mha",
        memory_plan=memory_plan,
        layer_types=(FULL_ATTENTION,) * 2,
        cache_group_specs=groups,
        token_capacity=memory_plan.prefix_granularity,
        storage_plan=plan,
    )
    owner = CacheLayerOwnership(2, 0, (1, 2))
    narrowed = _narrow_spec_for_pp(spec, owner, device=device)
    assert (
        tuple(field.field_id for field in narrowed.memory_plan.fields)
        == config.field_ids
    )
    assert narrowed.storage_plan.workspaces == plan.workspaces


def test_host_region_binds_to_gpu_numa_node(monkeypatch):
    from contextlib import contextmanager

    from tokenspeed.runtime.layers.attention.kv_cache import arena as arena_mod
    from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena

    if not torch.cuda.is_available() or not current_platform().is_hopper_plus:
        pytest.skip("sparse KV offload CuTe kernels require NVIDIA SM90+")

    seen_nodes: list[int | None] = []
    queried_devices: list[int] = []

    @contextmanager
    def record_pages_on_node(node):
        seen_nodes.append(node)
        yield

    monkeypatch.setattr(arena_mod, "pages_on_node", record_pages_on_node)
    monkeypatch.setattr(
        arena_mod.host_memory,
        "host_numa_node",
        lambda idx: (queried_devices.append(idx), 1)[1],
    )

    layout, groups, config = geometry()
    memory_plan = layout.bind(2)
    storage = plan_cache_storage(memory_plan, groups, offload=config, device="cuda:0")
    CacheArena(
        memory_plan,
        device="cuda:0",
        cache_group_specs=groups,
        storage_plan=storage,
    )
    assert queried_devices == [0]
    host_regions = sum(1 for r in storage.regions if r.placement == "host")
    device_regions = sum(1 for r in storage.regions if r.placement == "device")
    assert seen_nodes.count(1) == host_regions > 0
    assert seen_nodes.count(None) == device_regions

    seen_nodes.clear()
    queried_devices.clear()
    # Device-only arenas must not query GPU NUMA topology or bind Host pages.
    CacheArena(memory_plan, device="cuda:0", cache_group_specs=groups)
    assert queried_devices == []
    assert all(node is None for node in seen_nodes)


def test_history_rows_can_exceed_int32_without_expanding_hot_reads():
    layout, groups, config = geometry()
    config = replace(config, host_budget_bytes=1 << 40)
    parents = (1 << 31) // 8
    plan = plan_cache_storage(layout.bind(parents), groups, offload=config)
    assert plan.host_bytes == (parents + 1) * 8 * 64
    assert plan.host_bytes > (1 << 31) * 64
    assert config.hot_rows < 1 << 31


def test_attention_read_limit_is_explicit():
    with pytest.raises(ValueError, match="attention read row IDs"):
        KVOffloadPolicy(("kv",), 8, 1 << 30, 8, 1, 1 << 40, False, 0, ()).bind(
            request_slots=3, device_rows=3 * (8 + (1 << 30))
        )


def test_workspace_reserves_complete_row_addresses():
    # Final attention reads remain int32 along with counts and local LRU/owners;
    # the other entries retain complete history/hot addresses through writeback.
    metadata = (
        ("keys", 24),
        ("miss_ids", 8),
        ("miss_dst", 8),
        ("indices", 8),
        ("entry_dest", 8),
        ("hash_keys", 16),
        ("current_full", 3),
        ("current_hot", 3),
        ("accepted_full", 3),
        ("hash_owners", 16),
        ("lru_slots", 24),
        ("slot_order", 24),
        ("seeded", 3),
        ("free_counts", 3),
        ("miss_counts", 3),
    )
    workspace = OffloadFieldWorkspace("kv", (1, 16), "uint8", 16, 24, metadata, 0)
    assert workspace.persistent_bytes == 24 * 16 + 73 * 8 + 81 * 4


def test_metadata_count_limit_is_independent_of_physical_rows():
    with pytest.raises(ValueError, match="metadata counts"):
        KVOffloadPolicy(("kv",), 1 << 30, 1, 8, 1, 1 << 40, False, 0, ()).bind(
            request_slots=3, device_rows=3 * ((1 << 30) + 1)
        )


def test_coupled_memory_saver_rounds_host_budget_to_os_pages():
    layout, groups, cfg = geometry()
    # One page is 512 B; budget = PAGESIZE + 2 * 512 fits PAGESIZE // 512 + 2
    # logical pages (one extra parent) without saver, but OS-page rounding
    # trims the budget to PAGESIZE (PAGESIZE // 512 pages -> expected_parents)
    # when explicit registration is required.
    budget = mmap.PAGESIZE + 2 * 512
    expected_parents = mmap.PAGESIZE // 512 - 1
    parents, actual = compute_offload_capacity(
        layout,
        groups,
        offload=replace(cfg, host_budget_bytes=budget, require_registered_host=True),
        device_budget_bytes=1 << 22,
        max_lcm_blocks=expected_parents + 16,
        probe_lcm_blocks=None,
    )
    storage = plan_cache_storage(layout.bind(parents), groups, offload=actual)
    assert storage.register_host is True
    assert parents == expected_parents
    assert storage.host_bytes <= budget


def test_all_independent_probe_caps_parents_to_usable_independent_pages():
    group = CacheGroupSpec(
        group_id="full_attention",
        attn_kind="full_history",
        rows_per_page=8,
        entry_stride_tokens=1,
        transfer_policy="full_suffix",
        replayable=False,
    )
    layout = pack(
        ((group, (CacheFieldSpec("kv", "p0", (8, 1, 32), "uint8"),)),),
        prefix_granularity=8,
        cache_blocks_per_lcm_block={"full_attention": 1},
        alignment=256,
        max_padding_fraction=float("inf"),
    )
    cfg = KVOffloadConfig(
        field_ids=("kv",),
        hot_tokens=8,
        reserved_tokens=2,
        request_slots=3,
        topk=8,
        queries=1,
        host_budget_bytes=mmap.PAGESIZE,
        overlap=False,
        cyclic_tokens=0,
        selection_consumers=(),
        independent_group_ids=("full_attention",),
        device_rows=32,
    )
    # 5 pages total (4 usable) while probe asks for 10 parents -> capped to 4.
    parents, _ = compute_offload_capacity(
        layout,
        (group,),
        offload=cfg,
        device_budget_bytes=0,
        max_lcm_blocks=100,
        probe_lcm_blocks=10,
        independent_group_page_counts={"full_attention": 5},
    )
    assert parents == 4
