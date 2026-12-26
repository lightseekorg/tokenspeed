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

import pytest
from tokenspeed_scheduler import (
    AttnKind,
    Cache,
    CacheGroupConfig,
    CacheTier,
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
    """Acknowledge all WriteBack/LoadBack/Snapshot/Restore ops in `plan`."""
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
    intermediate_ids: set[str] | None = None,
    next_token: int = 7,
) -> list[str]:
    scheduled: list[str] = []
    ev = ExecutionEvent()
    for op in plan.forward:
        for rid in op.request_ids:
            scheduled.append(rid)
            res = ForwardEvent.ExtendResult()
            res.request_id = rid
            res.tokens = (
                [] if (intermediate_ids and rid in intermediate_ids) else [next_token]
            )
            ev.add_event(res)
            if finish_ids and rid in finish_ids:
                fin = ForwardEvent.Finish()
                fin.request_id = rid
                ev.add_event(fin)
    if scheduled:
        scheduler.advance(ev)
    return scheduled


def _op_group_ids(ops) -> set[int]:
    groups: set[int] = set()
    for op in ops:
        for per_req in op.group_ids:
            groups.update(per_req)
    return groups


def _assert_group_absent(group_id: int, *op_lists) -> None:
    for ops in op_lists:
        assert group_id not in _op_group_ids(ops)


def _drain_write_backs(
    scheduler: Scheduler, *, max_rounds: int = 4, forbid_group: int | None = None
) -> None:
    for _ in range(max_rounds):
        wb, lb, _, _ = _ack_cache_ops(scheduler, scheduler.next_execution_plan())
        if forbid_group is not None:
            _assert_group_absent(forbid_group, wb, lb)
        if not wb and not lb:
            break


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


def _make_disk_config(
    *,
    max_host_blocks: int,
    max_blocks_per_operation: int = 8,
    max_write_host_blocks: int = 8,
    max_queued_cleanings: int = 8,
) -> DiskConfig:
    return DiskConfig(
        max_operations=2,
        max_blocks_per_operation=max_blocks_per_operation,
        max_host_blocks=max_host_blocks,
        max_write_host_blocks=max_write_host_blocks,
        max_queued_cleanings=max_queued_cleanings,
        min_prefetch_tokens=1,
        wait_timeout_us=1000,
        ready_timeout_us=1000,
        min_clean_tokens=0,
        require_reuse_for_cleaning=False,
    )


def test_host_primary_with_disable_l2_and_prefix_reuse():
    sched = Scheduler(
        _make_hybrid_config(num_device_pages=17, num_host_pages=9, dsa_packing=16)
    )
    assert sched.host_pool_total_blocks() == 8
    assert sched.host_pool_free_blocks() == 8
    assert sched.host_pool_active_blocks() == 0
    assert sched.cache_group_available_pages("dsa_host") == 8 * 16

    prompt = list(range(1, 257))  # 4 full pages of 64
    sched.submit_requests([_req("r1", prompt)])
    plan1 = sched.next_execution_plan()
    wb1, lb1, _, _ = _ack_cache_ops(sched, plan1)
    assert not wb1 and not lb1 and len(plan1.forward) == 1
    dsa_pages_r1 = list(plan1.forward[0].block_tables["dsa_host"][0])
    assert len(dsa_pages_r1) >= 4 and all(1 <= p <= 8 * 16 for p in dsa_pages_r1)
    assert sched.host_pool_active_blocks() == 1
    assert sched.active_lcm_blocks() == 1  # only kda_state on DevicePool
    _complete_forward(sched, plan1, finish_ids={"r1"})
    assert sched.host_pool_active_blocks() == 0 and sched.active_lcm_blocks() == 0

    # Second request reuses all 4 pages directly on HostPool with zero LoadBackOp.
    sched.submit_requests([_req("r2", prompt + list(range(1000, 1064)))])
    plan2 = sched.next_execution_plan()
    wb2, lb2, _, _ = _ack_cache_ops(sched, plan2)
    assert not wb2 and not lb2 and len(plan2.forward) == 1
    assert list(plan2.forward[0].extend_prefix_lens) == [256]
    assert list(plan2.forward[0].block_tables["dsa_host"][0])[:4] == dsa_pages_r1[:4]
    _complete_forward(sched, plan2, finish_ids={"r2"})
    assert sched.host_pool_active_blocks() == 0 and sched.active_lcm_blocks() == 0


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
    assert sched.host_pool_total_blocks() == 16

    p0 = list(range(1, 257))
    _run_prompt(sched, "p0", p0, drain=True, forbid_group=1)
    # Evict p0's Device entries (kda_state + mla_device) by running 3 distinct prompts.
    for idx in range(1, 4):
        base = idx * 10000
        _run_prompt(
            sched,
            f"fill-{idx}",
            list(range(base, base + 256)),
            drain=True,
            forbid_group=1,
        )

    # Re-submit p0 + 64 new tokens: Device groups LoadBack, dsa_host (group 1) NEVER loads back.
    sched.submit_requests([_req("p0-hit", p0 + list(range(90000, 90064)))])
    saw_load_back = False
    ran_forward = False
    for _ in range(5):
        p = sched.next_execution_plan()
        wb_h, lb_h, _, _ = _ack_cache_ops(sched, p)
        _assert_group_absent(1, wb_h)
        if lb_h:
            saw_load_back = True
            loaded_groups = _op_group_ids(lb_h)
            assert 1 not in loaded_groups
            assert 0 in loaded_groups or 2 in loaded_groups
        if p.forward:
            assert list(p.forward[0].extend_prefix_lens) == [256]
            _complete_forward(sched, p, finish_ids={"p0-hit"})
            ran_forward = True
            break
    assert saw_load_back and ran_forward


def test_unified_host_pool_elastic_eviction_between_l2_and_host_primary():
    sched = Scheduler(
        _make_hybrid_config(
            num_device_pages=9,
            num_host_pages=7,
            dsa_packing=4,
            disable_l2_cache=False,
            write_policy=SchedulerConfig.HostWritePolicy.WriteThrough,
            max_batch_size=4,
        )
    )
    for idx in range(6):
        base = (idx + 1) * 5000
        _run_prompt(sched, f"cold-{idx}", list(range(base, base + 256)), drain=True)
    assert sched.host_pool_free_blocks() <= 2 and sched.host_pool_cached_blocks() > 0

    # A new request needing 5 Host parents must evict cold HostPool entries and admit.
    evictions_before = sched.host_cache_stats().host_evictions.lru.blocks
    plan = _run_prompt(sched, "big", list(range(90000, 91024)))
    assert len(plan.forward) == 1 and plan.forward[0].request_ids == ["big"]
    assert sched.host_cache_stats().host_evictions.lru.blocks > evictions_before


def test_split_shortfall_device_vs_host_isolation():
    # 1. DevicePool shortfall MUST NOT evict cold HostPool entries.
    sched = Scheduler(
        _make_hybrid_config(
            num_device_pages=3, num_host_pages=11, dsa_packing=4, max_batch_size=4
        )
    )
    _run_prompt(sched, "seed", list(range(1, 257)))
    assert sched.host_pool_cached_blocks() >= 4

    sched.submit_requests(
        [_req("pin1", list(range(1000, 1064))), _req("pin2", list(range(2000, 2064)))]
    )
    p = sched.next_execution_plan()
    assert set(p.forward[0].request_ids) == {"pin1", "pin2"}
    _complete_forward(sched, p)

    host_evictions_before = sched.host_cache_stats().host_evictions.lru.blocks
    sched.submit_requests([_req("blocked-dev", list(range(3000, 3064)))])
    p_blocked = sched.next_execution_plan()
    assert all("blocked-dev" not in op.request_ids for op in p_blocked.forward)
    assert sched.host_cache_stats().host_evictions.lru.blocks == host_evictions_before

    # 2. HostPool shortfall MUST NOT evict cold DevicePool entries.
    sched2 = Scheduler(
        _make_hybrid_config(
            num_device_pages=17, num_host_pages=3, dsa_packing=4, max_batch_size=4
        )
    )
    _run_prompt(sched2, "seed2", list(range(1, 257)))
    sched2.submit_requests(
        [_req("h1", list(range(1000, 1192))), _req("h2", list(range(2000, 2192)))]
    )
    p2 = sched2.next_execution_plan()
    assert set(p2.forward[0].request_ids) == {"h1", "h2"}
    _complete_forward(sched2, p2)
    assert sched2.host_pool_free_blocks() == 0

    dev_evictions_before = sched2.host_cache_stats().device_evictions.admission.blocks
    sched2.submit_requests([_req("blocked-host", list(range(3000, 3256)))])
    p2_blocked = sched2.next_execution_plan()
    assert all("blocked-host" not in op.request_ids for op in p2_blocked.forward)
    assert (
        sched2.host_cache_stats().device_evictions.admission.blocks
        == dev_evictions_before
    )


def test_short_requests_pack_into_shared_parents():
    sched = Scheduler(
        _make_hybrid_config(
            num_device_pages=65,
            num_host_pages=65,
            dsa_packing=164,
            max_batch_size=32,
            max_scheduled_tokens=32 * 256,
            disable_prefix_cache=True,
        )
    )
    sched.submit_requests(
        [
            _req(f"short-{i}", list(range(i * 1000, i * 1000 + 200)), max_new_tokens=4)
            for i in range(32)
        ]
    )
    plan = sched.next_execution_plan()
    assert len(plan.forward) == 1 and len(plan.forward[0].request_ids) == 32
    assert sched.host_pool_active_blocks() <= 2


def test_64_concurrent_interleaved_long_requests_affinity_reclaimability():
    num_requests = 64
    sched = Scheduler(
        _make_hybrid_config(
            num_device_pages=257,
            num_host_pages=161,
            dsa_packing=164,
            max_batch_size=num_requests,
            max_scheduled_tokens=16384,
            disable_prefix_cache=True,
            host_affinity_threshold_pages=16,
        )
    )
    sched.submit_requests(
        [
            _req(
                f"long-{i}",
                list(range(i * 50000 + 1, i * 50000 + 257)),
                max_new_tokens=8192,
            )
            for i in range(num_requests)
        ]
    )

    prefilled: set[str] = set()
    for _ in range(16):
        plan = sched.next_execution_plan()
        assert plan.forward
        for op in plan.forward:
            prefilled.update(op.request_ids)
        _complete_forward(sched, plan)
        if len(prefilled) == num_requests:
            break
    assert len(prefilled) == num_requests

    for _ in range(1280):
        plan = sched.next_execution_plan()
        assert (
            len(plan.forward) == 1 and len(plan.forward[0].request_ids) == num_requests
        )
        _complete_forward(sched, plan)

    active_before = sched.host_pool_active_blocks()
    free_before = sched.host_pool_free_blocks()
    assert active_before >= num_requests

    plan = sched.next_execution_plan()
    _complete_forward(
        sched, plan, finish_ids={f"long-{i}" for i in range(1, num_requests)}
    )
    active_after = sched.host_pool_active_blocks()
    free_after = sched.host_pool_free_blocks()
    reclaimed_ratio = (active_before - active_after) / active_before
    assert (
        active_after <= 3
    ), f"Expected <=3 active parents for 1 surviving request, got {active_after}"
    assert reclaimed_ratio > 0.90, (
        f"Expected >90% parent reclaimability, got {reclaimed_ratio:.3f} "
        f"(active {active_before} -> {active_after})"
    )
    assert free_after - free_before >= active_before - active_after

    _complete_forward(sched, sched.next_execution_plan(), finish_ids={"long-0"})
    assert sched.host_pool_active_blocks() == 0 and sched.host_pool_free_blocks() == 160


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
    assert sched.host_pool_total_blocks() == 10
    assert sched.host_pool_retraction_reserve() == 3
    assert sched.host_pool_free_blocks() == 10
    assert sched.host_pool_effective_free_blocks() == 7

    for idx in range(10):
        base = (idx + 1) * 10000
        p = _run_prompt(sched, f"cold-{idx}", list(range(base, base + 192)))
        assert len(p.forward) == 1 and sched.host_pool_free_blocks() >= 3
    assert sched.host_pool_free_blocks() == 3
    assert sched.host_pool_effective_free_blocks() == 0

    evictions_before = sched.host_cache_stats().host_evictions.lru.blocks
    p_ev = _run_prompt(sched, "evictor", list(range(90000, 90448)))
    assert len(p_ev.forward) == 1 and p_ev.forward[0].request_ids == ["evictor"]
    assert sched.host_pool_free_blocks() >= 3
    assert sched.host_cache_stats().host_evictions.lru.blocks >= evictions_before + 4

    for idx in range(7):
        base = 200000 + idx * 10000
        p_pin = _run_prompt(
            sched, f"pin-{idx}", list(range(base, base + 192)), finish=False
        )
        assert any(f"pin-{idx}" in op.request_ids for op in p_pin.forward)
    assert sched.host_pool_free_blocks() == 3
    assert sched.host_pool_effective_free_blocks() == 0

    sched.submit_requests([_req("blocked-by-reserve", list(range(500000, 500192)))])
    p_blk = sched.next_execution_plan()
    _ack_cache_ops(sched, p_blk)
    assert all("blocked-by-reserve" not in op.request_ids for op in p_blk.forward)
    assert sched.host_pool_free_blocks() == 3

    for bad_reserve in (-1, 4):
        with pytest.raises(ValueError, match="retraction_parent_reserve"):
            Scheduler(
                _make_hybrid_config(
                    num_host_pages=5, retraction_parent_reserve=bad_reserve
                )
            )


def test_host_primary_retraction_and_restore_zero_copy():
    sched = Scheduler(
        _make_hybrid_config(
            num_device_pages=17,
            num_host_pages=9,
            dsa_packing=4,
            num_snapshot_pages=9,
            max_retracted_requests=2,
            max_batch_size=2,
            force_retract_interval=2,
        )
    )
    sched.submit_requests([_req("ret-1", list(range(1, 257)), max_new_tokens=16)])
    saw_snapshot = saw_restore = False
    dsa_pages_before = dsa_pages_after = None

    for step in range(12):
        plan = sched.next_execution_plan()
        _, _, snaps, rests = _ack_cache_ops(sched, plan)
        if snaps:
            saw_snapshot = True
            _assert_group_absent(1, snaps)
        if rests:
            saw_restore = True
            _assert_group_absent(1, rests)
        if plan.forward and plan.forward[0].request_ids:
            pages = list(plan.forward[0].block_tables["dsa_host"][0])
            if not saw_snapshot:
                dsa_pages_before = pages[:4]
            elif saw_restore and dsa_pages_after is None:
                dsa_pages_after = pages[:4]
            done = saw_restore and step >= 6
            _complete_forward(sched, plan, finish_ids={"ret-1"} if done else None)
            if done:
                break

    assert saw_snapshot and saw_restore
    assert dsa_pages_before is not None and dsa_pages_after == dsa_pages_before
    assert sched.host_pool_active_blocks() == 0 and sched.active_lcm_blocks() == 0
    assert sched.snapshot_pool_free_blocks() == 8


def test_unified_host_pool_snapshot_retract_and_restore_without_separate_pool():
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
    assert sched.host_pool_free_blocks() == 8

    for idx in range(5):
        base = (idx + 1) * 5000
        _run_prompt(sched, f"cold-{idx}", list(range(base, base + 256)))
    assert sched.host_pool_cached_blocks() > 0 and sched.host_pool_free_blocks() >= 2

    sched.submit_requests([_req("victim", list(range(80000, 80192)), max_new_tokens=6)])
    saw_snapshot = saw_restore = False
    resumed_after_restore = 0
    for _ in range(30):
        p = sched.next_execution_plan()
        wb, lb, sn, rs = _ack_cache_ops(sched, p)
        assert not wb and not lb
        if sn:
            saw_snapshot = True
            _assert_group_absent(1, sn)
            assert 0 in _op_group_ids(sn) or 2 in _op_group_ids(sn)
        if rs:
            saw_restore = True
            _assert_group_absent(1, rs)
            assert 0 in _op_group_ids(rs) or 2 in _op_group_ids(rs)
        if p.forward and p.forward[0].request_ids:
            if saw_restore:
                resumed_after_restore += 1
            finish = {"victim"} if resumed_after_restore >= 2 else set()
            _complete_forward(sched, p, finish_ids=finish)
            if finish:
                break
    assert saw_snapshot and saw_restore and resumed_after_restore >= 2
    assert sched.clear_cache()
    assert sched.host_pool_free_blocks() == 8 and sched.empty_lcm_blocks() == 4


def test_shortfall_host_triggers_capacity_abort_while_device_triggers_retract():
    # Part 1: Device shortfall with ample HostPool -> Snapshot Retract (0 aborts).
    sched_dev = Scheduler(
        _make_hybrid_config(
            num_device_pages=5,
            num_host_pages=13,
            dsa_packing=4,
            include_device_full=True,
            disable_prefix_cache=True,
            max_retracted_requests=4,
            retraction_parent_reserve=2,
            max_batch_size=4,
        )
    )
    for rid, base in (("d1", 1000), ("d2", 2000)):
        p = _run_prompt(
            sched_dev,
            rid,
            list(range(base, base + 250)),
            max_new_tokens=None,
            finish=False,
        )
        assert rid in p.forward[0].request_ids
    assert sched_dev.empty_lcm_blocks() == 0

    saw_retract = False
    for _ in range(30):
        p2 = sched_dev.next_execution_plan()
        _, _, sn, _ = _ack_cache_ops(sched_dev, p2)
        assert len(p2.aborts) == 0, "Device shortfall must retract, not abort"
        if sn:
            saw_retract = True
            break
        if p2.forward and p2.forward[0].request_ids:
            _complete_forward(sched_dev, p2)
    assert saw_retract, "Device shortfall must trigger Snapshot Retract"

    # Part 2: Host shortfall (Host DRAM pinned full) -> CapacityAbort (0 snapshots).
    sched_host = Scheduler(
        _make_hybrid_config(
            num_device_pages=17,
            num_host_pages=3,
            dsa_packing=4,
            disable_prefix_cache=True,
            max_retracted_requests=4,
            max_batch_size=4,
        )
    )
    sched_host.submit_requests(
        [
            _req("h1", list(range(10000, 10250)), max_new_tokens=None),
            _req("h2", list(range(20000, 20250)), max_new_tokens=None),
        ]
    )
    ph1 = sched_host.next_execution_plan()
    assert set(ph1.forward[0].request_ids) == {"h1", "h2"}
    _complete_forward(sched_host, ph1)
    assert sched_host.host_pool_free_blocks() == 0

    saw_host_abort = False
    for _ in range(30):
        ph2 = sched_host.next_execution_plan()
        _, _, sn_host, _ = _ack_cache_ops(sched_host, ph2)
        assert (
            len(sn_host) == 0
        ), "Host shortfall must NOT snapshot-retract into a full HostPool"
        if ph2.aborts:
            saw_host_abort = True
            assert "Host" in ph2.aborts[0].detail
            break
        if ph2.forward and ph2.forward[0].request_ids:
            _complete_forward(sched_host, ph2)
    assert saw_host_abort, "Host shortfall must trigger CapacityAbort"


def test_host_compact_fragmentation_stress_enables_retraction_and_frees_parents():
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
    for p_idx in range(4):
        base = (p_idx + 1) * 10000
        surv_id = f"surv-{p_idx}"
        p_s = _run_prompt(
            sched,
            surv_id,
            list(range(base, base + 64)),
            max_new_tokens=None,
            finish=False,
        )
        assert surv_id in p_s.forward[0].request_ids
    assert sched.host_pool_free_blocks() == 0, "All 4 Host parents must be bound"
    assert sched.active_lcm_blocks() == 6, "surv-0..3 must pin all 6/6 Device parents"

    saw_compact = saw_snapshot = False
    for _ in range(120):
        plan5 = sched.next_execution_plan()
        _, _, sn, _ = _ack_cache_ops(sched, plan5)
        assert (
            len(plan5.aborts) == 0
        ), "HostCompact should prevent unnecessary CapacityAbort"
        host_copies = plan5.host_pages_to_copy.get("dsa_host", [])
        if host_copies:
            saw_compact = True
            assert len(plan5.host_compacted_request_slots) > 0
            srcs = {s for s, _ in host_copies}
            dsts = {d for _, d in host_copies}
            assert srcs.isdisjoint(dsts)
        if sn:
            saw_snapshot = True
            break
        if plan5.forward and plan5.forward[0].request_ids:
            _complete_forward(sched, plan5)
    assert saw_compact and saw_snapshot


@pytest.mark.parametrize(
    "policy",
    [
        SchedulerConfig.HostWritePolicy.WriteBack,
        SchedulerConfig.HostWritePolicy.WriteThrough,
    ],
)
def test_scenario2_fused_l2_writeback_prefix_hit_loadback_and_retract_evicts_l2(
    policy,
):
    sched = Scheduler(
        _make_hybrid_config(
            num_device_pages=7,
            num_host_pages=15,
            dsa_packing=4,
            include_device_full=True,
            disable_l2_cache=False,
            write_policy=policy,
            max_retracted_requests=4,
            retraction_parent_reserve=1,
            max_batch_size=8,
            max_scheduled_tokens=128,
        )
    )
    wb_groups: set[int] = set()

    def _run_two_chunk(rid: str, tokens: list[int]) -> int:
        sched.submit_requests([_req(rid, tokens, max_new_tokens=1)])
        chunks = 0
        for _ in range(12):
            p = sched.next_execution_plan()
            wb, lb, _, _ = _ack_cache_ops(sched, p)
            wb_groups.update(_op_group_ids(wb))
            _assert_group_absent(1, wb, lb)
            if p.forward and p.forward[0].request_ids:
                chunks += 1
                done = chunks >= 2
                _complete_forward(
                    sched,
                    p,
                    finish_ids={rid} if done else None,
                    intermediate_ids=None if done else {rid},
                )
                if done:
                    break
        return chunks

    shared_prefix = list(range(1000, 1256))
    assert _run_two_chunk("prefill-a", shared_prefix) == 2
    for idx in range(3):
        base = (idx + 2) * 10000
        _run_two_chunk(f"evict-{idx}", list(range(base, base + 256)))
    assert wb_groups <= {0, 2} and len(wb_groups) > 0

    sched.submit_requests(
        [_req("hit-a", shared_prefix + list(range(99000, 99063)), max_new_tokens=None)]
    )
    saw_loadback = False
    hit_prefix_len = 0
    for _ in range(15):
        p = sched.next_execution_plan()
        wb, lb, _, _ = _ack_cache_ops(sched, p)
        _assert_group_absent(1, wb, lb)
        if lb:
            saw_loadback = True
            assert _op_group_ids(lb) <= {0, 2}
        if p.forward and "hit-a" in p.forward[0].request_ids:
            idx = p.forward[0].request_ids.index("hit-a")
            if idx < len(p.forward[0].extend_prefix_lens):
                hit_prefix_len = int(p.forward[0].extend_prefix_lens[idx])
            _complete_forward(sched, p)
            break
    assert saw_loadback and hit_prefix_len == 256

    sched.submit_requests(
        [_req("burst-b", list(range(50000, 50255)), max_new_tokens=None)]
    )
    burst_b_chunks = 0
    saw_snapshot = saw_restore = False
    for _ in range(320):
        p = sched.next_execution_plan()
        wb, lb, sn, rs = _ack_cache_ops(sched, p)
        _assert_group_absent(1, wb, lb, sn, rs)
        assert len(p.aborts) == 0, "Device pressure must retract cleanly, not abort"
        saw_snapshot = saw_snapshot or bool(sn)
        saw_restore = saw_restore or bool(rs)
        if p.forward and p.forward[0].request_ids:
            rids = list(p.forward[0].request_ids)
            intermediate: set[str] = set()
            if "burst-b" in rids:
                burst_b_chunks += 1
                if burst_b_chunks < 2:
                    intermediate.add("burst-b")
            finish = (
                (set(rids) - intermediate) if (saw_snapshot or saw_restore) else set()
            )
            _complete_forward(
                sched, p, finish_ids=finish, intermediate_ids=intermediate
            )
            if saw_restore and finish:
                break
    assert saw_snapshot and saw_restore
    _drain_write_backs(sched, forbid_group=1)
    assert sched.clear_cache()
    assert sched.host_pool_free_blocks() == 14 and sched.empty_lcm_blocks() == 6


def test_kv_events_hybrid_and_pure_host_primary_publishability():
    prompt = list(range(1, 257))
    # 1. Hybrid topology: Device-primary + Host-primary publishes Device medium,
    # and WriteThrough adds Host medium ("CPU_PINNED").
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
    events = sched_h.drain_kv_events()
    assert (
        sum(isinstance(e, KVEvent.BlockStored) and e.medium is None for e in events)
        >= 4
    )
    _ack_cache_ops(sched_h, sched_h.next_execution_plan())
    events_wt = sched_h.drain_kv_events()
    assert (
        sum(
            isinstance(e, KVEvent.BlockStored) and e.medium == "CPU_PINNED"
            for e in events_wt
        )
        >= 4
    )

    # 2. Pure Host-primary closed topology: only Host ("CPU_PINNED"), never Device (None).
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


def test_configurable_host_affinity_threshold_pages():
    default_cfg = SchedulerConfig()
    assert default_cfg.host_affinity_threshold_pages == 32
    assert default_cfg.async_retract_device_headroom_parents == 0

    for bad in (0, -4):
        with pytest.raises(ValueError, match="host_affinity_threshold_pages"):
            Scheduler(
                _make_hybrid_config(
                    num_host_pages=9, dsa_packing=16, host_affinity_threshold_pages=bad
                )
            )

    def _run_batch(prefix: str, threshold: int | None):
        sched = Scheduler(
            _make_hybrid_config(
                num_device_pages=33,
                num_host_pages=33,
                dsa_packing=164,
                max_batch_size=16,
                max_scheduled_tokens=16384,
                disable_prefix_cache=True,
                host_affinity_threshold_pages=threshold,
            )
        )
        sched.submit_requests(
            [
                _req(
                    f"{prefix}-{i}",
                    list(range(i * 10000, i * 10000 + 1200)),
                    max_new_tokens=4,
                )
                for i in range(8)
            ]
        )
        plan = sched.next_execution_plan()
        assert len(plan.forward[0].request_ids) == 8
        return sched, plan

    sched_default, _ = _run_batch("r", None)
    assert sched_default.host_pool_active_blocks() <= 2

    sched_low, plan_low = _run_batch("g", 16)
    assert sched_low.host_pool_active_blocks() == 8
    _complete_forward(sched_low, plan_low, finish_ids={f"g-{i}" for i in range(1, 8)})
    assert sched_low.host_pool_active_blocks() == 1


def test_proactive_async_retraction_source_pinned_and_emergency_fallback():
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

    # 1. Proactive async retraction emits source_pinned=[True] SnapshotOp + WriteBackOp.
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

    p3 = _run_prompt(
        sched, "r2", list(range(5000, 5760)), max_new_tokens=None, finish=False
    )
    assert p3.forward[0].request_ids == ["r2"]
    assert sched.available_lcm_blocks() <= 2 and sched.allocated_request_slots() == 2

    p4 = sched.next_execution_plan()
    assert not p4.aborts
    snaps = [op for op in p4.cache if isinstance(op, Cache.SnapshotOp)]
    wbs = [op for op in p4.cache if isinstance(op, Cache.WriteBackOp)]
    assert len(snaps) == 1 and list(snaps[0].request_ids) == ["r2"]
    assert list(snaps[0].source_pinned) == [True]
    assert len(wbs) == 1 and list(wbs[0].source_pinned) == [True]
    assert list(p4.forward[0].request_ids) == ["r1"]
    assert sched.allocated_request_slots() == 2 and sched.available_lcm_blocks() <= 2

    _ack_cache_ops(sched, p4)
    assert sched.allocated_request_slots() == 1 and sched.available_lcm_blocks() > 2

    _complete_forward(sched, p4, finish_ids={"r1"})
    p5 = sched.next_execution_plan()
    _, _, _, rests = _ack_cache_ops(sched, p5)
    assert len(rests) == 1 and list(rests[0].request_ids) == ["r2"]
    p6 = sched.next_execution_plan()
    _ack_cache_ops(sched, p6)
    assert list(p6.forward[0].request_ids) == ["r2"]
    _complete_forward(sched, p6, finish_ids={"r2"})
    _ack_cache_ops(sched, sched.next_execution_plan())
    assert sched.clear_cache()
    assert sched.allocated_request_slots() == 0 and sched.empty_lcm_blocks() == 8

    # 2. Emergency capacity retraction still emits source_pinned=[False].
    cfg_em = _make_hybrid_config(
        num_device_pages=19,
        num_host_pages=33,
        dsa_packing=8,
        include_device_full=True,
        disable_prefix_cache=True,
        max_retracted_requests=4,
        retraction_parent_reserve=4,
        max_batch_size=4,
        async_retract_device_headroom_parents=1,
    )
    groups_em = list(cfg_em.cache_groups)
    groups_em[2].total_pages = 19
    groups_em[2].cache_blocks_per_lcm_block = 1
    cfg_em.cache_groups = groups_em
    cfg_em.host_group_packing = [1, 8, 1]
    sched_em = Scheduler(cfg_em)
    sched_em.submit_requests(
        [
            _req(f"e{i}", list(range(i * 1000, i * 1000 + 191)), max_new_tokens=None)
            for i in range(1, 5)
        ]
    )
    pe1 = sched_em.next_execution_plan()
    assert len(pe1.forward[0].request_ids) == 4
    _complete_forward(sched_em, pe1)
    assert sched_em.available_lcm_blocks() == 2

    pe_step = sched_em.next_execution_plan()
    assert not [op for op in pe_step.cache if isinstance(op, Cache.SnapshotOp)]
    _complete_forward(sched_em, pe_step)
    assert sched_em.available_lcm_blocks() == 2

    pe_oom = sched_em.next_execution_plan()
    em_snaps = [op for op in pe_oom.cache if isinstance(op, Cache.SnapshotOp)]
    assert len(em_snaps) == 1 and list(em_snaps[0].source_pinned) == [False]
    assert len(pe_oom.forward[0].request_ids) == 3


def test_legacy_l1_mapped_host_pool_property_compat():
    g = CacheGroupConfig(
        group_id="full_attention",
        block_granularity=64,
        total_pages=17,
        attn_kind=AttnKind.Full,
        l1_mapped_host_pool=True,
    )
    assert g.primary_tier == CacheTier.Host and g.l1_mapped_host_pool is True
    g.l1_mapped_host_pool = False
    assert g.primary_tier == CacheTier.Device and g.l1_mapped_host_pool is False
    g.primary_tier = CacheTier.Host
    assert g.l1_mapped_host_pool is True

    with pytest.raises(ValueError, match="conflicts with legacy l1_mapped_host_pool"):
        CacheGroupConfig(
            group_id="full_attention",
            block_granularity=64,
            total_pages=17,
            attn_kind=AttnKind.Full,
            primary_tier=CacheTier.Host,
            l1_mapped_host_pool=False,
        )


def test_p0_10_device_oom_with_cold_host_prefix_cache_retracts_not_aborts():
    sched = Scheduler(
        _make_config(
            num_device_pages=5,
            num_host_pages=7,
            retraction_parent_reserve=1,
            max_retracted_requests=4,
            max_batch_size=4,
            max_scheduled_tokens=1024,
            cache_groups=[
                _group("dsa_host", 64, 25, primary_tier=CacheTier.Host),
                _group("mla_device", 64, 17, cache_blocks_per_lcm_block=4),
            ],
            host_group_packing=[4, 8],
        )
    )
    for idx in range(3):
        base = (idx + 1) * 10000
        _run_prompt(
            sched, f"cold-{idx}", list(range(base, base + 448)), max_new_tokens=1
        )
    assert sched.host_pool_free_blocks() == 1
    assert sched.host_pool_effective_free_blocks() == 0

    sched.submit_requests(
        [
            _req("d1", list(range(100000, 100384)), max_new_tokens=None),
            _req("d2", list(range(200000, 200320)), max_new_tokens=None),
        ]
    )
    p1 = sched.next_execution_plan()
    assert set(p1.forward[0].request_ids) == {"d1", "d2"}
    _complete_forward(sched, p1)
    assert (
        sched.empty_lcm_blocks() == 0 and sched.host_pool_effective_free_blocks() == 0
    )

    saw_retract = False
    for _ in range(320):
        p = sched.next_execution_plan()
        _, _, sn, _ = _ack_cache_ops(sched, p)
        assert (
            len(p.aborts) == 0
        ), "pure Device OOM with cold Host prefix cache must retract, not abort"
        if sn:
            saw_retract = True
            break
        if p.forward and p.forward[0].request_ids:
            _complete_forward(sched, p)
    assert saw_retract


def test_p0_4_rejects_host_primary_with_shared_l2_config():
    cfg = _make_hybrid_config(
        num_device_pages=9,
        num_host_pages=9,
        dsa_packing=4,
        disable_l2_cache=False,
        write_policy=SchedulerConfig.HostWritePolicy.WriteThrough,
    )
    cfg.shared_l2_config = SharedL2Config(max_writes_in_flight=2, max_keys_per_write=8)
    with pytest.raises(ValueError, match="primary_tier"):
        Scheduler(cfg)


@pytest.mark.parametrize(
    "policy",
    [
        SchedulerConfig.HostWritePolicy.WriteBack,
        SchedulerConfig.HostWritePolicy.WriteThrough,
    ],
)
def test_p0_13_regular_fused_uses_unified_host_snapshot_pool(policy):
    sched = Scheduler(
        _make_config(
            num_device_pages=9,
            num_host_pages=9,
            max_retracted_requests=4,
            retraction_parent_reserve=2,
            max_batch_size=4,
            max_scheduled_tokens=1024,
            disable_l2_cache=False,
            write_policy=policy,
            force_retract_interval=2,
            cache_groups=[_group("full_attention", 64, 9)],
            host_group_packing=[1],
        )
    )
    assert sched.host_pool_free_blocks() == 8
    assert sched.host_pool_effective_free_blocks() == 6

    sched.submit_requests([_req("r1", list(range(1, 193)), max_new_tokens=6)])
    saw_snapshot = saw_restore = False
    resumed = 0
    for _ in range(20):
        p = sched.next_execution_plan()
        assert not p.aborts
        _, _, sn, rs = _ack_cache_ops(sched, p)
        saw_snapshot = saw_snapshot or bool(sn)
        saw_restore = saw_restore or bool(rs)
        if p.forward and p.forward[0].request_ids:
            if saw_restore:
                resumed += 1
            finish = {"r1"} if resumed >= 2 else None
            _complete_forward(sched, p, finish_ids=finish)
            if finish:
                break
    assert saw_snapshot and saw_restore
    _drain_write_backs(sched)
    assert sched.clear_cache()
    assert sched.host_pool_free_blocks() == 8 and sched.empty_lcm_blocks() == 8


def test_p1_1_host_only_shortfall_loops_multi_parent_host_compact():
    sched = Scheduler(
        _make_config(
            num_device_pages=33,
            num_host_pages=9,
            max_retracted_requests=4,
            max_scheduled_tokens=1024,
            disable_prefix_cache=True,
            host_affinity_threshold_pages=1,
            cache_groups=[
                _group("host_a", 64, 33, primary_tier=CacheTier.Host),
                _group("host_b", 16, 33, primary_tier=CacheTier.Host),
                _group("linear_attention", 0, 33, attn_kind=AttnKind.State),
            ],
            host_group_packing=[4, 4, 1],
        )
    )
    sched.submit_requests(
        [_req(f"s{i}", [(i + 1) * 10000 + 1], max_new_tokens=None) for i in range(4)]
    )
    for _ in range(2):
        p = sched.next_execution_plan()
        assert len(p.forward[0].request_ids) == 4
        _complete_forward(sched, p)
    assert sched.host_pool_free_blocks() == 0 and sched.host_pool_active_blocks() == 8

    ev = ExecutionEvent()
    for idx, reserve in ((0, 272), (1, 208), (2, 208), (3, 208)):
        u = ForwardEvent.UpdateReserveNumTokens()
        u.request_id = f"s{idx}"
        u.reserve_num_tokens_in_next_schedule_event = reserve
        ev.add_event(u)
    sched.advance(ev)

    plan = sched.next_execution_plan()
    assert not plan.aborts
    total_copies = len(plan.host_pages_to_copy.get("host_a", [])) + len(
        plan.host_pages_to_copy.get("host_b", [])
    )
    assert total_copies >= 2
    assert plan.forward and "s0" in plan.forward[0].request_ids


def test_p1_3_retraction_parent_reserve_reduces_disk_host_block_capacity():
    cfg = _make_hybrid_config(
        num_device_pages=17,
        num_host_pages=11,
        dsa_packing=4,
        disable_l2_cache=False,
        write_policy=SchedulerConfig.HostWritePolicy.WriteBack,
        retraction_parent_reserve=3,
    )
    groups = list(cfg.cache_groups)
    groups[1].total_pages = 16 * 4 + 1
    groups[1].cache_blocks_per_lcm_block = 4
    groups[1].primary_tier = CacheTier.Device
    cfg.cache_groups = groups
    cfg.num_disk_pages = 17
    cfg.disk_config = _make_disk_config(max_host_blocks=32)  # exceeds (10 - 3) * 4 = 28
    with pytest.raises(ValueError, match="Disk tier Host credits"):
        Scheduler(cfg)
    cfg.disk_config = _make_disk_config(max_host_blocks=28)
    Scheduler(cfg)


def test_p1_4_restore_hysteresis_includes_reserve_prefill_demands():
    cfg = _make_hybrid_config(
        num_device_pages=8,
        num_host_pages=17,
        dsa_packing=4,
        include_device_full=True,
        disable_prefix_cache=True,
        max_retracted_requests=4,
        retraction_parent_reserve=2,
        max_batch_size=4,
        prefix_granularity=2,
        async_retract_device_headroom_parents=2,
        force_retract_interval=3,
    )
    groups = list(cfg.cache_groups)
    groups[2].total_pages = 7 * 2 + 1
    groups[2].cache_blocks_per_lcm_block = 2
    cfg.cache_groups = groups
    cfg.host_group_packing = [4, 1, 2]
    sched = Scheduler(cfg)

    sched.submit_requests(
        [
            _req("r_ret", [1, 2, 3], max_new_tokens=None),
            _req("r_hold", [101], max_new_tokens=3),
        ]
    )
    for round_idx in range(2):
        p = sched.next_execution_plan()
        if round_idx == 1:
            assert not [op for op in p.cache if isinstance(op, Cache.SnapshotOp)]
        assert set(p.forward[0].request_ids) == {"r_ret", "r_hold"}
        _complete_forward(sched, p)

    p3 = sched.next_execution_plan()
    _, _, sn, _ = _ack_cache_ops(sched, p3)
    assert len(sn) == 1 and list(sn[0].request_ids) == ["r_ret"]
    _complete_forward(sched, p3)

    p4 = sched.next_execution_plan()
    assert not [op for op in p4.cache if isinstance(op, Cache.RestoreOp)]
    _complete_forward(sched, p4, finish_ids={"r_hold"})

    p5 = sched.next_execution_plan()
    rests = [op for op in p5.cache if isinstance(op, Cache.RestoreOp)]
    assert len(rests) == 1 and list(rests[0].request_ids) == ["r_ret"]


def test_p0_2_rejects_host_primary_with_l3_or_disk():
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
    disk_cfg.disk_config = _make_disk_config(
        max_host_blocks=4,
        max_blocks_per_operation=4,
        max_write_host_blocks=4,
        max_queued_cleanings=4,
    )
    with pytest.raises(
        ValueError, match="primary_tier=Host is not supported with disk cache"
    ):
        Scheduler(disk_cfg)


def test_p2_2_dead_branch_cascade_cleans_host_primary_orphans_without_write_back():
    sched = Scheduler(
        _make_hybrid_config(
            num_device_pages=3, num_host_pages=9, dsa_packing=4, max_batch_size=4
        )
    )
    for idx in range(4):
        base = (idx + 1) * 10000
        _run_prompt(sched, f"p-{idx}", list(range(base, base + 256)), max_new_tokens=1)
    assert sched.host_cache_stats().host_evictions.dead_entry.blocks > 0
    assert sched.host_pool_free_blocks() >= 6


def test_p1_4c_restore_triggers_host_compact_on_sparse_host_parents():
    sched = Scheduler(
        _make_config(
            prefix_granularity=8,
            max_scheduled_tokens=64,
            max_batch_size=4,
            num_device_pages=8,
            num_host_pages=8,
            max_retracted_requests=2,
            disable_prefix_cache=True,
            host_affinity_threshold_pages=1,
            force_retract_interval=4,
            cache_groups=[
                _group("host_a", 4, 15, primary_tier=CacheTier.Host),
                _group("host_b", 8, 29, primary_tier=CacheTier.Host),
                _group("state", 0, 8, attn_kind=AttnKind.State),
            ],
            host_group_packing=[2, 4, 1],
        )
    )
    sched.submit_requests([_req("r_ret", list(range(10, 17)), max_new_tokens=None)])
    _complete_forward(sched, sched.next_execution_plan())
    assert sched.host_pool_free_blocks() == 5

    sched.submit_requests(
        [
            _req("r_s1", list(range(200, 205)), max_new_tokens=None),
            _req("r_s2", list(range(400, 405)), max_new_tokens=None),
        ]
    )
    _complete_forward(sched, sched.next_execution_plan())
    assert sched.host_pool_free_blocks() == 1

    _complete_forward(sched, sched.next_execution_plan())
    assert sched.host_pool_free_blocks() == 1

    p4 = sched.next_execution_plan()
    _, _, sn, _ = _ack_cache_ops(sched, p4)
    assert len(sn) == 1
    _complete_forward(sched, p4)
    assert sched.host_pool_free_blocks() == 0
    assert sched.host_pool_effective_free_blocks() == 0

    p5 = sched.next_execution_plan()
    assert len(p5.host_pages_to_copy.get("host_b", [])) > 0
    restores = [op for op in p5.cache if isinstance(op, Cache.RestoreOp)]
    assert len(restores) == 1 and list(restores[0].request_ids) == ["r_ret"]
