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
from tokenspeed_scheduler import (
    AttnKind,
    Cache,
    CacheGroupConfig,
    CacheTier,
    CacheTransferPolicy,
    DiskConfig,
    ExecutionEvent,
    ForwardEvent,
    KVEvent,
    RequestSpec,
    Scheduler,
    SchedulerConfig,
    SharedL2Config,
    StorageConfig,
    StoragePressure,
)

_CACHE_OP_EVENTS = (
    (Cache.WriteBackOp, Cache.WriteBackDoneEvent),
    (Cache.LoadBackOp, Cache.LoadBackDoneEvent),
    (Cache.SnapshotOp, Cache.SnapshotDoneEvent),
    (Cache.RestoreOp, Cache.RestoreDoneEvent),
)


def _req(
    request_id: str, tokens: list[int], max_new_tokens: int | None = 16
) -> RequestSpec:
    spec = RequestSpec()
    spec.request_id = request_id
    spec.tokens = tokens
    if max_new_tokens is not None:
        spec.max_new_tokens = max_new_tokens
    return spec


def _ack_cache_ops(scheduler: Scheduler, plan) -> tuple[list, list, list, list]:
    buckets: tuple[list, list, list, list] = ([], [], [], [])
    ev = ExecutionEvent()
    has_events = False
    for op in plan.cache:
        for idx, (op_cls, done_cls) in enumerate(_CACHE_OP_EVENTS):
            if isinstance(op, op_cls):
                buckets[idx].append(op)
                for op_id in op.op_ids:
                    done = done_cls()
                    done.op_id = op_id
                    ev.add_event(done)
                    has_events = True
                break
    if plan.state_commit_fence is not None:
        done = Cache.StateCommitDoneEvent()
        done.op_id = plan.state_commit_fence
        ev.add_event(done)
        has_events = True
    if has_events:
        scheduler.advance(ev)
    return buckets


def _complete_forward(
    scheduler: Scheduler,
    plan,
    *,
    finish_ids: set[str] | None = None,
    next_token: int = 7,
) -> list[str]:
    scheduled: list[str] = []
    ev = ExecutionEvent()
    for op in plan.forward:
        for rid in op.request_ids:
            scheduled.append(rid)
            res = ForwardEvent.ExtendResult()
            res.request_id = rid
            res.tokens = [next_token]
            ev.add_event(res)
            if finish_ids and rid in finish_ids:
                fin = ForwardEvent.Finish()
                fin.request_id = rid
                ev.add_event(fin)
    if scheduled:
        scheduler.advance(ev)
    return scheduled


def _op_group_ids(ops) -> set[int]:
    return {gid for op in ops for per_req in op.group_ids for gid in per_req}


def _assert_group_absent(group_id: int, *op_lists) -> None:
    for ops in op_lists:
        assert group_id not in _op_group_ids(ops)


def _run_prompt(
    scheduler: Scheduler,
    rid: str,
    tokens: list[int],
    *,
    max_new_tokens: int | None = 16,
    finish: bool = True,
    drain: bool = False,
    forbid_group: int | None = None,
):
    scheduler.submit_requests([_req(rid, tokens, max_new_tokens=max_new_tokens)])
    plan = scheduler.next_execution_plan()
    wb, lb, sn, rs = _ack_cache_ops(scheduler, plan)
    if forbid_group is not None:
        _assert_group_absent(forbid_group, wb, lb, sn, rs)
    _complete_forward(scheduler, plan, finish_ids={rid} if finish else None)
    if drain:
        wb_d, lb_d, _, _ = _ack_cache_ops(scheduler, scheduler.next_execution_plan())
        if forbid_group is not None:
            _assert_group_absent(forbid_group, wb_d, lb_d)
    return plan


def _group(
    group_id: str,
    block_granularity: int,
    total_pages: int,
    *,
    attn_kind: AttnKind = AttnKind.Full,
    primary_tier: CacheTier = CacheTier.Device,
    cache_blocks_per_lcm_block: int = 1,
) -> CacheGroupConfig:
    return CacheGroupConfig(
        group_id=group_id,
        block_granularity=block_granularity,
        total_pages=total_pages,
        attn_kind=attn_kind,
        primary_tier=primary_tier,
        cache_blocks_per_lcm_block=cache_blocks_per_lcm_block,
    )


def _make_config(
    *,
    cache_groups: list[CacheGroupConfig],
    host_group_packing: list[int],
    num_device_pages: int = 33,
    num_host_pages: int = 17,
    disable_l2_cache: bool = True,
    write_policy: SchedulerConfig.HostWritePolicy = SchedulerConfig.HostWritePolicy.Unspecified,
    retraction_parent_reserve: int = 0,
    num_snapshot_pages: int = 1,
    max_retracted_requests: int = 0,
    max_batch_size: int = 8,
    max_scheduled_tokens: int = 4096,
    prefix_granularity: int = 64,
    disable_prefix_cache: bool = False,
    host_affinity_threshold_pages: int | None = None,
    async_retract_device_headroom_parents: int = 0,
    force_retract_interval: int | None = None,
    enable_kv_cache_events: bool = False,
) -> SchedulerConfig:
    cfg = SchedulerConfig()
    cfg.prefix_granularity = prefix_granularity
    cfg.max_scheduled_tokens = max_scheduled_tokens
    cfg.max_batch_size = max_batch_size
    cfg.max_resident_requests = max_batch_size
    cfg.num_device_pages = num_device_pages
    cfg.num_host_pages = num_host_pages
    cfg.num_snapshot_pages = num_snapshot_pages
    cfg.max_retracted_requests = max_retracted_requests
    cfg.disable_l2_cache = disable_l2_cache
    cfg.host_write_policy = write_policy
    if (
        not disable_l2_cache
        and write_policy == SchedulerConfig.HostWritePolicy.WriteThrough
    ):
        cfg.host_store_hold_max_plans = 0
        cfg.host_store_hold_max_blocks = 0
    cfg.disable_prefix_cache = disable_prefix_cache
    cfg.retraction_parent_reserve = retraction_parent_reserve
    if host_affinity_threshold_pages is not None:
        cfg.host_affinity_threshold_pages = host_affinity_threshold_pages
    if async_retract_device_headroom_parents:
        cfg.async_retract_device_headroom_parents = (
            async_retract_device_headroom_parents
        )
    if force_retract_interval is not None:
        cfg.debug_force_retraction_interval = force_retract_interval
        cfg.debug_force_retraction_max_per_request = 1
    cfg.enable_kv_cache_events = enable_kv_cache_events
    cfg.cache_groups = cache_groups
    cfg.host_group_packing = host_group_packing
    return cfg


def _make_hybrid_config(
    *,
    num_device_pages: int = 33,
    num_host_pages: int = 17,
    dsa_packing: int = 16,
    include_device_full: bool = False,
    prefix_granularity: int = 64,
    **kwargs,
) -> SchedulerConfig:
    groups = [
        _group("kda_state", 0, num_device_pages, attn_kind=AttnKind.State),
        _group(
            "dsa_host",
            prefix_granularity,
            (num_host_pages - 1) * dsa_packing + 1,
            primary_tier=CacheTier.Host,
        ),
    ]
    host_packing = [1, dsa_packing]
    if include_device_full:
        groups.append(
            _group(
                "mla_device",
                prefix_granularity,
                (num_device_pages - 1) * 4 + 1,
                cache_blocks_per_lcm_block=4,
            )
        )
        host_packing.append(4)
    return _make_config(
        cache_groups=groups,
        host_group_packing=host_packing,
        num_device_pages=num_device_pages,
        num_host_pages=num_host_pages,
        prefix_granularity=prefix_granularity,
        **kwargs,
    )


def _make_disk_config(max_host_blocks: int) -> DiskConfig:
    return DiskConfig(
        max_operations=2,
        max_blocks_per_operation=4,
        max_host_blocks=max_host_blocks,
        max_write_host_blocks=4,
        max_queued_cleanings=4,
        min_prefetch_tokens=1,
        wait_timeout_us=1000,
        ready_timeout_us=1000,
        min_clean_tokens=0,
        require_reuse_for_cleaning=False,
    )


def test_legacy_l1_mapped_host_pool_rejected_with_migration_message():
    base_pos = (
        "full_attention",
        64,
        17,
        AttnKind.Full,
        None,
        1,
        CacheTransferPolicy.Unspecified,
        1,
        False,
        1,
        0,
    )
    with pytest.raises(ValueError, match="l1_mapped_host_pool was removed"):
        CacheGroupConfig(*base_pos, True)
    with pytest.raises(ValueError, match="l1_mapped_host_pool was removed"):
        CacheGroupConfig(
            "full_attention", 64, 17, AttnKind.Full, l1_mapped_host_pool=True
        )
    g_false_pos = CacheGroupConfig(*base_pos, False)
    assert g_false_pos.primary_tier == CacheTier.Device
    g_false_kw = CacheGroupConfig(
        "full_attention", 64, 17, AttnKind.Full, l1_mapped_host_pool=False
    )
    assert g_false_kw.primary_tier == CacheTier.Device
    g_false_dev = CacheGroupConfig(
        "full_attention",
        64,
        17,
        AttnKind.Full,
        l1_mapped_host_pool=False,
        primary_tier=CacheTier.Device,
    )
    assert g_false_dev.primary_tier == CacheTier.Device
    with pytest.raises(ValueError, match="conflicts with non-Device primary_tier"):
        CacheGroupConfig(
            "full_attention",
            64,
            17,
            AttnKind.Full,
            l1_mapped_host_pool=False,
            primary_tier=CacheTier.Host,
        )

    g_none = CacheGroupConfig(*base_pos, None)
    assert g_none.primary_tier == CacheTier.Device
    g_kw = CacheGroupConfig(
        "full_attention", 64, 17, AttnKind.Full, primary_tier=CacheTier.Host
    )
    assert g_kw.primary_tier == CacheTier.Host
    g_kw_none = CacheGroupConfig(
        "full_attention", 64, 17, AttnKind.Full, primary_tier=None
    )
    assert g_kw_none.primary_tier == CacheTier.Device

    with pytest.raises(TypeError):
        CacheGroupConfig(*base_pos, None, CacheTier.Host)
    with pytest.raises(ValueError, match="l1_mapped_host_pool was removed"):
        _ = g_kw.l1_mapped_host_pool
    with pytest.raises(ValueError, match="l1_mapped_host_pool was removed"):
        g_kw.l1_mapped_host_pool = False


def test_scheduler_config_validation_for_unified_host_pool():
    default_cfg = SchedulerConfig()
    assert default_cfg.host_affinity_threshold_pages == 32
    assert default_cfg.async_retract_device_headroom_parents == 0

    for bad_reserve in (-1, 4):
        with pytest.raises(ValueError, match="retraction_parent_reserve"):
            Scheduler(
                _make_hybrid_config(
                    num_host_pages=5, retraction_parent_reserve=bad_reserve
                )
            )

    for bad_threshold in (0, -4):
        with pytest.raises(ValueError, match="host_affinity_threshold_pages"):
            Scheduler(
                _make_hybrid_config(
                    num_host_pages=9,
                    dsa_packing=16,
                    host_affinity_threshold_pages=bad_threshold,
                )
            )

    for max_ret, headroom in ((2, -1), (0, 1), (2, 6)):
        with pytest.raises(ValueError, match="async_retract_device_headroom_parents"):
            Scheduler(
                _make_hybrid_config(
                    num_device_pages=7,
                    num_host_pages=9,
                    max_retracted_requests=max_ret,
                    async_retract_device_headroom_parents=headroom,
                )
            )

    l3_cfg = _make_hybrid_config(
        num_device_pages=9, num_host_pages=9, dsa_packing=4, disable_l2_cache=False
    )
    l3_cfg.enable_l3_storage = True
    l3_cfg.storage_config = StorageConfig(
        max_operations=2,
        max_keys_per_operation=4,
        max_host_blocks=4,
        metadata_entries=64,
        max_prefetch_tokens=256,
        min_prefetch_tokens=64,
        wait_timeout_us=1000,
        ready_timeout_us=1000,
        pressure_high=StoragePressure(10, 1024, 1000),
        pressure_low=StoragePressure(2, 256, 200),
    )
    with pytest.raises(
        ValueError, match="primary_tier=Host is not supported with L3 storage"
    ):
        Scheduler(l3_cfg)

    disk_cfg = _make_hybrid_config(
        num_device_pages=9,
        num_host_pages=9,
        dsa_packing=4,
        disable_l2_cache=False,
        write_policy=SchedulerConfig.HostWritePolicy.WriteBack,
    )
    disk_cfg.num_disk_pages = 17
    disk_cfg.disk_config = _make_disk_config(max_host_blocks=4)
    with pytest.raises(
        ValueError, match="primary_tier=Host is not supported with disk cache"
    ):
        Scheduler(disk_cfg)

    shared_cfg = _make_hybrid_config(
        num_device_pages=9,
        num_host_pages=9,
        dsa_packing=4,
        disable_l2_cache=False,
        write_policy=SchedulerConfig.HostWritePolicy.WriteThrough,
    )
    shared_cfg.shared_l2_config = SharedL2Config(
        max_writes_in_flight=2, max_keys_per_write=8
    )
    with pytest.raises(ValueError, match="primary_tier"):
        Scheduler(shared_cfg)

    # retraction_parent_reserve reduces Disk HostBlockCapacity credits: (10 - 3) * 4 = 28.
    cap_cfg = _make_hybrid_config(
        num_device_pages=17,
        num_host_pages=11,
        dsa_packing=4,
        disable_l2_cache=False,
        write_policy=SchedulerConfig.HostWritePolicy.WriteBack,
        retraction_parent_reserve=3,
    )
    groups = list(cap_cfg.cache_groups)
    groups[1].total_pages = 16 * 4 + 1
    groups[1].cache_blocks_per_lcm_block = 4
    groups[1].primary_tier = CacheTier.Device
    cap_cfg.cache_groups = groups
    cap_cfg.num_disk_pages = 17
    cap_cfg.disk_config = _make_disk_config(max_host_blocks=32)
    with pytest.raises(ValueError, match="Disk tier Host credits"):
        Scheduler(cap_cfg)
    cap_cfg.disk_config = _make_disk_config(max_host_blocks=28)
    Scheduler(cap_cfg)


def test_host_primary_with_disable_l2_and_prefix_reuse():
    sched = Scheduler(
        _make_hybrid_config(num_device_pages=17, num_host_pages=9, dsa_packing=16)
    )
    assert sched.host_pool_total_blocks() == 8
    assert sched.host_pool_free_blocks() == 8
    assert sched.host_pool_active_blocks() == 0
    assert sched.cache_group_available_pages("dsa_host") == 8 * 16

    prompt = list(range(1, 257))
    plan1 = _run_prompt(sched, "r1", prompt, forbid_group=1)
    dsa_pages_r1 = list(plan1.forward[0].block_tables["dsa_host"][0])
    assert len(dsa_pages_r1) >= 4 and all(1 <= p <= 8 * 16 for p in dsa_pages_r1)
    assert sched.host_pool_active_blocks() == 0 and sched.active_lcm_blocks() == 0

    sched.submit_requests([_req("r2", prompt + list(range(1000, 1064)))])
    plan2 = sched.next_execution_plan()
    wb2, lb2, _, _ = _ack_cache_ops(sched, plan2)
    assert not wb2 and not lb2 and len(plan2.forward) == 1
    assert list(plan2.forward[0].extend_prefix_lens) == [256]
    assert list(plan2.forward[0].block_tables["dsa_host"][0])[:4] == dsa_pages_r1[:4]
    _complete_forward(sched, plan2, finish_ids={"r2"})
    assert sched.host_pool_active_blocks() == 0 and sched.active_lcm_blocks() == 0


def test_retraction_parent_reserve_enforcement():
    sched = Scheduler(
        _make_hybrid_config(
            num_device_pages=33,
            num_host_pages=11,
            dsa_packing=4,
            disable_l2_cache=False,
            write_policy=SchedulerConfig.HostWritePolicy.WriteBack,
            retraction_parent_reserve=3,
            max_batch_size=12,
        )
    )
    assert (
        sched.host_pool_total_blocks() == 10
        and sched.host_pool_retraction_reserve() == 3
    )
    assert (
        sched.host_pool_free_blocks() == 10
        and sched.host_pool_effective_free_blocks() == 7
    )

    for idx in range(10):
        base = (idx + 1) * 10000
        p = _run_prompt(sched, f"cold-{idx}", list(range(base, base + 192)))
        assert len(p.forward) == 1 and sched.host_pool_free_blocks() >= 3
    assert (
        sched.host_pool_free_blocks() == 3
        and sched.host_pool_effective_free_blocks() == 0
    )

    for idx in range(7):
        base = 200000 + idx * 10000
        p_pin = _run_prompt(
            sched, f"pin-{idx}", list(range(base, base + 192)), finish=False
        )
        assert any(f"pin-{idx}" in op.request_ids for op in p_pin.forward)
    assert (
        sched.host_pool_free_blocks() == 3
        and sched.host_pool_effective_free_blocks() == 0
    )

    sched.submit_requests([_req("blocked-by-reserve", list(range(500000, 500192)))])
    p_blk = sched.next_execution_plan()
    _ack_cache_ops(sched, p_blk)
    assert all("blocked-by-reserve" not in op.request_ids for op in p_blk.forward)
    assert sched.host_pool_free_blocks() == 3


@pytest.mark.parametrize(
    "policy",
    [
        SchedulerConfig.HostWritePolicy.WriteBack,
        SchedulerConfig.HostWritePolicy.WriteThrough,
    ],
)
def test_unified_host_pool_coexists_with_l2_cache(policy):
    sched = Scheduler(
        _make_hybrid_config(
            num_device_pages=5,
            num_host_pages=17,
            dsa_packing=4,
            disable_l2_cache=False,
            write_policy=policy,
            include_device_full=True,
            max_batch_size=4,
        )
    )
    p0 = list(range(1, 257))
    _run_prompt(sched, "p0", p0, drain=True, forbid_group=1)
    for idx in range(1, 4):
        base = idx * 10000
        _run_prompt(
            sched,
            f"fill-{idx}",
            list(range(base, base + 256)),
            drain=True,
            forbid_group=1,
        )

    sched.submit_requests([_req("p0-hit", p0 + list(range(90000, 90064)))])
    saw_load_back = ran_forward = False
    for _ in range(5):
        p = sched.next_execution_plan()
        wb_h, lb_h, _, _ = _ack_cache_ops(sched, p)
        _assert_group_absent(1, wb_h, lb_h)
        if lb_h:
            saw_load_back = True
            assert _op_group_ids(lb_h) <= {0, 2}
        if p.forward:
            assert list(p.forward[0].extend_prefix_lens) == [256]
            _complete_forward(sched, p, finish_ids={"p0-hit"})
            ran_forward = True
            break
    assert saw_load_back and ran_forward


def test_unified_host_pool_retract_and_restore_zero_copy():
    sched = Scheduler(
        _make_hybrid_config(
            num_device_pages=5,
            num_host_pages=9,
            dsa_packing=4,
            num_snapshot_pages=1,
            max_retracted_requests=4,
            retraction_parent_reserve=2,
            max_batch_size=4,
            force_retract_interval=2,
        )
    )
    for idx in range(5):
        base = (idx + 1) * 5000
        _run_prompt(sched, f"cold-{idx}", list(range(base, base + 256)))
    assert sched.host_pool_cached_blocks() > 0 and sched.host_pool_free_blocks() >= 2

    sched.submit_requests([_req("victim", list(range(80000, 80256)), max_new_tokens=6)])
    saw_snapshot = saw_restore = False
    dsa_pages_before = dsa_pages_after = None
    resumed_after_restore = 0
    for _ in range(30):
        p = sched.next_execution_plan()
        wb, lb, sn, rs = _ack_cache_ops(sched, p)
        assert not wb and not lb
        if sn:
            saw_snapshot = True
            _assert_group_absent(1, sn)
        if rs:
            saw_restore = True
            _assert_group_absent(1, rs)
        if p.forward and p.forward[0].request_ids:
            pages = list(p.forward[0].block_tables["dsa_host"][0])[:4]
            if not saw_snapshot:
                dsa_pages_before = pages
            elif saw_restore:
                if dsa_pages_after is None:
                    dsa_pages_after = pages
                resumed_after_restore += 1
            finish = {"victim"} if resumed_after_restore >= 2 else set()
            _complete_forward(sched, p, finish_ids=finish)
            if finish:
                break
    assert saw_snapshot and saw_restore and resumed_after_restore >= 2
    assert dsa_pages_before is not None and dsa_pages_after == dsa_pages_before
    assert sched.clear_cache()
    assert sched.host_pool_free_blocks() == 8 and sched.empty_lcm_blocks() == 4


def test_kv_events_hybrid_and_pure_host_primary_publishability():
    prompt = list(range(1, 257))
    sched_h = Scheduler(
        _make_hybrid_config(
            num_device_pages=17,
            num_host_pages=9,
            dsa_packing=4,
            include_device_full=True,
            disable_l2_cache=False,
            write_policy=SchedulerConfig.HostWritePolicy.WriteThrough,
            max_batch_size=4,
            enable_kv_cache_events=True,
        )
    )
    _run_prompt(sched_h, "r1", prompt, max_new_tokens=1)
    assert (
        sum(
            isinstance(e, KVEvent.BlockStored) and e.medium is None
            for e in sched_h.drain_kv_events()
        )
        >= 4
    )
    _ack_cache_ops(sched_h, sched_h.next_execution_plan())
    assert (
        sum(
            isinstance(e, KVEvent.BlockStored) and e.medium == "CPU_PINNED"
            for e in sched_h.drain_kv_events()
        )
        >= 4
    )

    sched_p = Scheduler(
        _make_hybrid_config(
            num_device_pages=17,
            num_host_pages=9,
            dsa_packing=4,
            max_batch_size=4,
            enable_kv_cache_events=True,
        )
    )
    _run_prompt(sched_p, "p1", prompt, max_new_tokens=1)
    events_p = sched_p.drain_kv_events()
    assert not any(
        isinstance(e, KVEvent.BlockStored) and e.medium is None for e in events_p
    )
    assert (
        sum(
            isinstance(e, KVEvent.BlockStored) and e.medium == "CPU_PINNED"
            for e in events_p
        )
        >= 4
    )


def test_host_compact_exposes_pages_to_copy_arrays_and_slots():
    sched = Scheduler(
        _make_hybrid_config(
            num_device_pages=7,
            num_host_pages=5,
            dsa_packing=6,
            include_device_full=True,
            disable_prefix_cache=True,
            max_retracted_requests=4,
            max_batch_size=8,
            host_affinity_threshold_pages=1,
        )
    )
    for idx in range(4):
        base = (idx + 1) * 10000
        plan = _run_prompt(
            sched,
            f"surv-{idx}",
            list(range(base, base + 64)),
            max_new_tokens=None,
            finish=False,
        )
        empty_arr = plan.pages_to_copy_arrays()["dsa_host"]
        assert empty_arr.dtype == np.int32 and empty_arr.shape == (0, 2)
    assert sched.host_pool_free_blocks() == 0 and sched.active_lcm_blocks() == 6

    saw_compact = saw_snapshot = False
    for _ in range(120):
        plan = sched.next_execution_plan()
        _, _, sn, _ = _ack_cache_ops(sched, plan)
        assert not plan.aborts
        host_copies = plan.pages_to_copy.get("dsa_host", [])
        if host_copies:
            saw_compact = True
            assert len(plan.host_compacted_request_slots) > 0
            assert {s for s, _ in host_copies}.isdisjoint({d for _, d in host_copies})
            arr = plan.pages_to_copy_arrays()["dsa_host"]
            assert arr.dtype == np.int32 and arr.shape == (len(host_copies), 2)
            assert [tuple(row) for row in arr.tolist()] == list(host_copies)
        if sn:
            saw_snapshot = True
            break
        if plan.forward and plan.forward[0].request_ids:
            _complete_forward(sched, plan)
    assert saw_compact and saw_snapshot


def test_proactive_async_retraction_source_pinned_bindings():
    sched = Scheduler(
        _make_hybrid_config(
            num_device_pages=9,
            num_host_pages=17,
            dsa_packing=8,
            include_device_full=True,
            disable_l2_cache=False,
            write_policy=SchedulerConfig.HostWritePolicy.WriteBack,
            max_retracted_requests=4,
            retraction_parent_reserve=2,
            max_batch_size=4,
            async_retract_device_headroom_parents=2,
        )
    )
    _run_prompt(sched, "r1", list(range(1, 251)), max_new_tokens=None, finish=False)
    p2 = sched.next_execution_plan()
    _ack_cache_ops(sched, p2)
    _complete_forward(sched, p2)
    _run_prompt(sched, "r2", list(range(5000, 5760)), max_new_tokens=None, finish=False)
    assert sched.available_lcm_blocks() <= 2 and sched.allocated_request_slots() == 2

    p4 = sched.next_execution_plan()
    assert not p4.aborts and list(p4.forward[0].request_ids) == ["r1"]
    snaps = [op for op in p4.cache if isinstance(op, Cache.SnapshotOp)]
    wbs = [op for op in p4.cache if isinstance(op, Cache.WriteBackOp)]
    assert (
        len(snaps) == 1
        and list(snaps[0].request_ids) == ["r2"]
        and list(snaps[0].source_pinned) == [True]
    )
    assert len(wbs) == 1 and list(wbs[0].source_pinned) == [True]
    assert sched.allocated_request_slots() == 2 and sched.available_lcm_blocks() <= 2

    _ack_cache_ops(sched, p4)
    assert sched.allocated_request_slots() == 1 and sched.available_lcm_blocks() > 2
    _complete_forward(sched, p4, finish_ids={"r1"})
    _, _, _, rests = _ack_cache_ops(sched, sched.next_execution_plan())
    assert len(rests) == 1 and list(rests[0].request_ids) == ["r2"]
    p6 = sched.next_execution_plan()
    _ack_cache_ops(sched, p6)
    _complete_forward(sched, p6, finish_ids={"r2"})
    _ack_cache_ops(sched, sched.next_execution_plan())
    assert (
        sched.clear_cache()
        and sched.allocated_request_slots() == 0
        and sched.empty_lcm_blocks() == 8
    )
