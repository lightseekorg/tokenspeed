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

"""The retraction image through the Python bindings, with a Host L2 cache.

A retracted request's hash-complete prefix travels as ordinary L2 entries
(a stream-ordered ``WriteBackOp`` whose Host rows stay pinned for the
request) and only the tail -- here empty, so the slot-state blob alone --
goes to the snapshot pool. The way back is one ``RestoreOp`` whose rows name
their Host tier; prefix blocks still cached on the Device are claimed rather
than copied. ``test_kv_cache.py`` covers the same cycle without L2.
"""

from __future__ import annotations

import pytest
from conftest import _advance, _find_forward_op, _finish, _spec

ts = pytest.importorskip("tokenspeed_scheduler")

PAGE = 2
DEVICE_PAGES = 17


def _make_config() -> ts.SchedulerConfig:
    cfg = ts.SchedulerConfig()
    cfg.prefix_granularity = PAGE
    cfg.num_device_pages = DEVICE_PAGES
    cfg.num_host_pages = 33
    cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteThrough
    cfg.host_store_hold_max_plans = 0
    cfg.host_store_hold_max_blocks = 0
    cfg.num_snapshot_pages = 9
    cfg.max_retracted_requests = 2
    cfg.max_scheduled_tokens = 64
    cfg.max_batch_size = 8
    cfg.max_resident_requests = cfg.max_batch_size
    cfg.disable_l2_cache = False
    cfg.disable_prefix_cache = False
    cfg.cache_groups = [
        ts.CacheGroupConfig(
            group_id="full",
            block_granularity=PAGE,
            total_pages=DEVICE_PAGES,
            attn_kind=ts.AttnKind.Full,
        )
    ]
    cfg.host_group_packing = [1]
    return cfg


def _ack(scheduler, event) -> None:
    execution_event = ts.ExecutionEvent()
    execution_event.add_event(event)
    scheduler.advance(execution_event)


def _ops(plan, kind) -> list:
    return [op for op in plan.cache if isinstance(op, kind)]


def _host_rows(op) -> dict[str, int]:
    """key -> Host page for every row of a WriteBackOp."""
    return {
        key: page
        for keys, pages in zip(op.content_hashes, op.dst_pages)
        for key, page in zip(keys, pages)
    }


def _ack_write_backs(scheduler, plan, host_rows: dict[str, int]) -> None:
    for op in _ops(plan, ts.Cache.WriteBackOp):
        host_rows.update(_host_rows(op))
        for op_id in op.op_ids:
            event = ts.Cache.WriteBackDoneEvent()
            event.op_id = int(op_id)
            _ack(scheduler, event)


def test_image_splits_into_l2_prefix_and_blob_and_waits_for_both_acks() -> None:
    scheduler = ts.Scheduler(_make_config())
    request_ids = ("a", "b", "c", "d")
    # a: two full pages plus a one-token tail; the others one page each.
    scheduler.submit_requests(
        [_spec("a", [1, 2, 3, 4, 5])]
        + [
            _spec(r, [100 * i + 1, 100 * i + 2])
            for i, r in enumerate(request_ids[1:], 1)
        ]
    )
    prefill_plan = scheduler.next_execution_plan()
    assert tuple(_find_forward_op(prefill_plan).request_ids) == request_ids
    host_rows: dict[str, int] = {}
    _ack_write_backs(scheduler, prefill_plan, host_rows)
    for index, request_id in enumerate(request_ids):
        _advance(scheduler, request_id, [1000 + index])

    # Decode until growth blocks every grower; a, with the most to release,
    # gives way in the round that grants the freed pages to the others.
    a_row: list[int] = []
    next_token = 2000
    for _ in range(16):
        plan = scheduler.next_execution_plan()
        op = _find_forward_op(plan)
        scheduled = () if op is None else tuple(op.request_ids)
        snapshots = _ops(plan, ts.Cache.SnapshotOp)
        if snapshots:
            assert scheduled == ("b", "c", "d")
            break
        if "a" in scheduled:
            a_row = list(dict(op.block_tables)["full"][scheduled.index("a")])
        _ack_write_backs(scheduler, plan, host_rows)
        for request_id in scheduled:
            _advance(scheduler, request_id, [next_token])
            next_token += 1
    else:
        pytest.fail("decode growth never retracted a request")

    [snapshot] = snapshots
    [write_back] = _ops(plan, ts.Cache.WriteBackOp)
    assert scheduler.retracted_size() == 1
    assert scheduler.request_token_size("a") == 11
    # 10 computed tokens = five hash-complete pages: the two prefill pages are
    # Host-cached already (pinned now), the three decode pages are stored by
    # a stream-ordered write-back that releases its Device sources at once.
    assert len(a_row) == 5
    assert list(write_back.source_pinned) == [False]
    [stored_pages] = write_back.src_pages
    assert sorted(stored_pages) == sorted(a_row[2:])
    [stored_keys] = write_back.content_hashes
    assert all(stored_keys)
    assert not set(stored_keys) & set(
        host_rows
    ), "only pages not yet on Host are stored"
    assert scheduler.host_pool_pinned_blocks() == 2
    # The Host counters see the same L2 leg: of the five published slots, two
    # were Host entries already and three are this retraction's own store.
    stats = scheduler.host_cache_stats()
    assert stats.retraction_stores.ops == 1
    assert list(stats.retraction_stores.blocks) == [len(stored_keys)] == [3]
    assert stats.retraction_stores.host_cached == 2
    assert stats.retraction_stores.in_flight == 0
    assert stats.retraction_stores.snapshot_fallback == 0
    assert stats.retraction_stores.image_refused == 0
    # No tail: the snapshot leg carries only the slot-state blob.
    assert list(snapshot.request_ids) == ["a"]
    assert [list(row) for row in snapshot.src_pages] == [[]]
    assert [list(row) for row in snapshot.dst_pages] == [[]]
    [snapshot_slot] = snapshot.snapshot_slots
    assert snapshot_slot >= 1
    assert scheduler.snapshot_pool_free_blocks() == 8

    for request_id in scheduled:
        _advance(scheduler, request_id, [next_token])
        next_token += 1
    # Both legs must land before a can be restored: the snapshot ACK alone,
    # with the Device otherwise idle, restores nothing.
    done = ts.Cache.SnapshotDoneEvent()
    done.op_id = int(snapshot.op_ids[0])
    _ack(scheduler, done)
    for request_id in ("b", "c", "d"):
        _finish(scheduler, request_id)
    idle = scheduler.next_execution_plan()
    assert _find_forward_op(idle) is None
    assert not _ops(idle, ts.Cache.RestoreOp)
    assert scheduler.retracted_size() == 1
    _ack_write_backs(scheduler, idle, host_rows)  # the finished requests' own stores

    landed = ts.Cache.WriteBackDoneEvent()
    landed.op_id = int(write_back.op_ids[0])
    _ack(scheduler, landed)
    host_rows.update(_host_rows(write_back))
    assert scheduler.host_pool_pinned_blocks() == 5

    restore_plan = scheduler.next_execution_plan()
    assert _find_forward_op(restore_plan) is None
    [restore] = _ops(restore_plan, ts.Cache.RestoreOp)
    assert list(restore.request_ids) == ["a"]
    assert list(restore.snapshot_slots) == [snapshot_slot]
    [tiers] = restore.source_tiers
    [sources] = restore.src_pages
    [destinations] = restore.dst_pages
    [keys] = restore.content_hashes
    # Every copied row is an L2 entry (its key travels with it); the prefix
    # pages still cached on the Device are claimed and do not appear.
    assert set(tiers) == {int(ts.Cache.HostTier.L2)}
    assert 0 < len(sources) <= 5
    assert [host_rows[key] for key in keys] == list(sources)
    stats = scheduler.host_cache_stats()
    assert stats.restore_loads.ops == 1
    assert list(stats.restore_loads.blocks) == [len(sources)]
    # A copy fills its destination whole: the plan zeroes none of them.
    zeroed = set(dict(restore_plan.pages_to_zero)["full"])
    assert not set(destinations) & zeroed
    assert scheduler.retracted_size() == 1
    assert scheduler.decoding_size() == 0

    restored = ts.Cache.RestoreDoneEvent()
    restored.op_id = int(restore.op_ids[0])
    _ack(scheduler, restored)
    assert scheduler.retracted_size() == 0
    assert scheduler.decoding_size() == 1
    # The pins are released; the entries stay published.
    assert scheduler.host_pool_pinned_blocks() == 0

    resume = _find_forward_op(scheduler.next_execution_plan())
    assert tuple(resume.request_ids) == ("a",)
    assert list(resume.input_lengths) == [1]
    assert list(resume.extend_prefix_lens) == []
    row = list(dict(resume.block_tables)["full"])[0]
    row = list(row)
    assert len(row) == len(a_row) + 1
    copied_slots = {row.index(page) for page in destinations}
    assert copied_slots <= set(range(5))
    for slot in set(range(5)) - copied_slots:
        assert row[slot] == a_row[slot], "a claimed slot keeps its Device block"
        assert row[slot] not in zeroed
    assert row[5] in zeroed
    assert len(set(row)) == len(row)


def test_finish_while_retracted_releases_the_pins_at_the_acks() -> None:
    scheduler = ts.Scheduler(_make_config())
    request_ids = ("a", "b", "c", "d")
    scheduler.submit_requests(
        [_spec("a", [1, 2, 3, 4, 5])]
        + [
            _spec(r, [100 * i + 1, 100 * i + 2])
            for i, r in enumerate(request_ids[1:], 1)
        ]
    )
    plan = scheduler.next_execution_plan()
    host_rows: dict[str, int] = {}
    _ack_write_backs(scheduler, plan, host_rows)
    for index, request_id in enumerate(request_ids):
        _advance(scheduler, request_id, [1000 + index])
    next_token = 2000
    for _ in range(16):
        plan = scheduler.next_execution_plan()
        snapshots = _ops(plan, ts.Cache.SnapshotOp)
        if snapshots:
            break
        _ack_write_backs(scheduler, plan, host_rows)
        for request_id in _find_forward_op(plan).request_ids:
            _advance(scheduler, request_id, [next_token])
            next_token += 1
    else:
        pytest.fail("decode growth never retracted a request")
    [snapshot] = snapshots
    [write_back] = _ops(plan, ts.Cache.WriteBackOp)
    assert scheduler.host_pool_pinned_blocks() == 2

    _finish(scheduler, "a")
    assert scheduler.retracted_size() == 0
    assert scheduler.waiting_size() == 0
    # The already-cached entries are unpinned at once; the in-flight ones
    # become plain evictable entries when their store lands.
    assert scheduler.host_pool_pinned_blocks() == 0
    landed = ts.Cache.WriteBackDoneEvent()
    landed.op_id = int(write_back.op_ids[0])
    _ack(scheduler, landed)
    done = ts.Cache.SnapshotDoneEvent()
    done.op_id = int(snapshot.op_ids[0])
    _ack(scheduler, done)
    assert scheduler.host_pool_pinned_blocks() == 0
    assert scheduler.snapshot_pool_free_blocks() == 8
    assert scheduler.decoding_size() == 3


def test_under_write_back_the_image_copies_every_published_slot() -> None:
    """Under the write-back policy nothing streams at publication, so a's
    image copies every published slot to the Host itself -- none is a Host
    entry already. Its restore needs pages the finished requests left as
    Device cache: the plan that restores a writes them back, the store
    listed ahead of the restore."""
    cfg = _make_config()
    cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteBack
    cfg.host_store_hold_max_plans = None
    cfg.host_store_hold_max_blocks = None
    scheduler = ts.Scheduler(cfg)
    request_ids = ("a", "b", "c", "d")
    scheduler.submit_requests(
        [_spec("a", [1, 2, 3, 4, 5])]
        + [
            _spec(r, [100 * i + 1, 100 * i + 2])
            for i, r in enumerate(request_ids[1:], 1)
        ]
    )
    prefill_plan = scheduler.next_execution_plan()
    host_rows: dict[str, int] = {}
    assert not _ops(prefill_plan, ts.Cache.WriteBackOp)
    for index, request_id in enumerate(request_ids):
        _advance(scheduler, request_id, [1000 + index])

    a_row: list[int] = []
    next_token = 2000
    for _ in range(16):
        plan = scheduler.next_execution_plan()
        op = _find_forward_op(plan)
        scheduled = () if op is None else tuple(op.request_ids)
        if _ops(plan, ts.Cache.SnapshotOp):
            break
        if "a" in scheduled:
            a_row = list(dict(op.block_tables)["full"][scheduled.index("a")])
        _ack_write_backs(scheduler, plan, host_rows)
        for request_id in scheduled:
            _advance(scheduler, request_id, [next_token])
            next_token += 1
    else:
        pytest.fail("decode growth never retracted a request")

    [snapshot] = _ops(plan, ts.Cache.SnapshotOp)
    [write_back] = _ops(plan, ts.Cache.WriteBackOp)
    assert list(write_back.source_pinned) == [False]
    [stored_pages] = write_back.src_pages
    assert sorted(stored_pages) == sorted(a_row)
    stats = scheduler.host_cache_stats()
    assert stats.retraction_stores.ops == 1
    assert list(stats.retraction_stores.blocks) == [5]
    assert stats.retraction_stores.host_cached == 0
    assert stats.retraction_stores.in_flight == 0

    for request_id in scheduled:
        _advance(scheduler, request_id, [next_token])
        next_token += 1
    _ack_write_backs(scheduler, plan, host_rows)
    done = ts.Cache.SnapshotDoneEvent()
    done.op_id = int(snapshot.op_ids[0])
    _ack(scheduler, done)
    for request_id in ("b", "c", "d"):
        _finish(scheduler, request_id)

    for _ in range(4):
        before = scheduler.host_cache_stats()
        plan = scheduler.next_execution_plan()
        if _ops(plan, ts.Cache.RestoreOp):
            break
        _ack_write_backs(scheduler, plan, host_rows)
    else:
        pytest.fail("a was never restored")
    after = scheduler.host_cache_stats()
    assert list(_ops(plan, ts.Cache.RestoreOp)[0].request_ids) == ["a"]
    assert (
        after.device_evictions.restore.blocks > before.device_evictions.restore.blocks
    )
    assert after.eviction_stores.ops == before.eviction_stores.ops + 1
    kinds = [type(op) for op in plan.cache]
    assert kinds.index(ts.Cache.WriteBackOp) < kinds.index(ts.Cache.RestoreOp)
    _ack_write_backs(scheduler, plan, host_rows)
    [restore] = _ops(plan, ts.Cache.RestoreOp)
    restored = ts.Cache.RestoreDoneEvent()
    restored.op_id = int(restore.op_ids[0])
    _ack(scheduler, restored)
    assert scheduler.retracted_size() == 0
    assert scheduler.decoding_size() == 1
    assert scheduler.host_pool_pinned_blocks() == 0


@pytest.mark.parametrize("packing", [[0], [-1], [1, 1], [1 << 30]])
def test_invalid_snapshot_packing(packing):
    cfg = _make_config()
    cfg.snapshot_group_packing = packing
    with pytest.raises(ValueError, match="packing|int32"):
        ts.Scheduler(cfg)


@pytest.mark.parametrize("prompt_tokens", [9, 10])
def test_raw_snapshot_capacity_is_independent_of_prefix_packing(prompt_tokens):
    # Two prefix slots plus three raw snapshot slots hold five pages. A
    # sixth would fit only if the snapshot incorrectly used prefix packing.
    cfg = _make_config()
    cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteBack
    cfg.num_host_pages = 2
    cfg.host_group_packing = [2]
    cfg.num_snapshot_pages = 4
    cfg.snapshot_group_packing = [1]
    cfg.debug_force_retraction_interval = 1
    cfg.debug_force_retraction_max_per_request = 1
    scheduler = ts.Scheduler(cfg)
    scheduler.submit_requests([_spec("a", list(range(prompt_tokens)))])
    for token in (123, 124):
        plan = scheduler.next_execution_plan()
        assert tuple(_find_forward_op(plan).request_ids) == ("a",)
        _advance(scheduler, "a", [token])
    plan = scheduler.next_execution_plan()
    if prompt_tokens == 10:
        assert not plan.cache
        assert scheduler.retracted_size() == 0
        assert tuple(_find_forward_op(plan).request_ids) == ("a",)
        return
    [snapshot] = _ops(plan, ts.Cache.SnapshotOp)
    [store] = _ops(plan, ts.Cache.WriteBackOp)
    assert sorted(store.dst_pages[0]) == [1, 2]
    assert sorted(snapshot.dst_pages[0]) == [1, 2, 3]
    _ack_write_backs(scheduler, plan, {})
    done = ts.Cache.SnapshotDoneEvent()
    done.op_id = int(snapshot.op_ids[0])
    _ack(scheduler, done)
    [restore] = _ops(scheduler.next_execution_plan(), ts.Cache.RestoreOp)
    restored = ts.Cache.RestoreDoneEvent()
    restored.op_id = int(restore.op_ids[0])
    _ack(scheduler, restored)
    assert scheduler.retracted_size() == 0
    assert scheduler.host_pool_pinned_blocks() == 0


def _tail_scheduler(tail_slots_per_parent):
    cfg = _make_config()
    cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteBack
    cfg.num_host_pages = 3
    cfg.host_group_packing = [4]
    cfg.num_snapshot_pages = 4
    cfg.snapshot_group_packing = [1]
    cfg.debug_force_retraction_interval = 1
    cfg.debug_force_retraction_max_per_request = 1
    cfg.set_host_tails(group=0, parts=2, tail_slots_per_parent=tail_slots_per_parent)
    return ts.Scheduler(cfg)


def _tail_plan(scheduler, rid):
    scheduler.submit_requests([_spec(rid, list(range(9)))])
    for token in (123, 124):
        scheduler.next_execution_plan()
        _advance(scheduler, rid, [token])
    return scheduler.next_execution_plan()


def test_tail_reservations_follow_image_and_last_host_reference():
    scheduler = _tail_scheduler(5)
    tails = scheduler.host_tails
    assert (tails.parents, tails.packing, tails.parts, tails.tail_slots_per_parent) == (
        2,
        [4],
        2,
        5,
    )
    for rid in ("a", "b"):
        plan = _tail_plan(scheduler, rid)
        [store] = _ops(plan, ts.Cache.WriteBackOp)
        [snapshot] = _ops(plan, ts.Cache.SnapshotOp)
        # Four free Host blocks, but only two can spill both parts.
        blocks = list(store.dst_pages[0])
        assert len(blocks) == 2 and len(snapshot.dst_pages[0]) == 3
        assert tails.occupied == 4
        with pytest.raises(RuntimeError, match="unique"):
            tails.begin_write([blocks[0], blocks[0]])
        write = tails.begin_write(blocks)
        assert len(set(write.ids)) == 4
        with pytest.raises(ValueError, match="raw flag"):
            tails.report(write, [1, 0, 2, 0])
        tails.report(write, [0, 1, 1, 0])
        with pytest.raises(RuntimeError, match="stale"):
            tails.report(write, [0] * 4)
        with pytest.raises(RuntimeError, match="not ready"):
            tails.read_ids(blocks)
        assert tails.occupied == 4
        _ack_write_backs(scheduler, plan, {})
        assert tails.occupied == 2
        assert tails.read_ids(blocks[::-1]) == [write.ids[2], -1, -1, write.ids[1]]
        done = ts.Cache.SnapshotDoneEvent()
        done.op_id = int(snapshot.op_ids[0])
        _ack(scheduler, done)
        [restore] = _ops(scheduler.next_execution_plan(), ts.Cache.RestoreOp)
        restored = ts.Cache.RestoreDoneEvent()
        restored.op_id = int(restore.op_ids[0])
        _ack(scheduler, restored)
        _finish(scheduler, rid)
        assert tails.occupied == 2
        assert scheduler.clear_cache()
        assert tails.occupied == 0
        with pytest.raises(RuntimeError, match="not ready"):
            tails.read_ids(blocks)


def test_tail_shortage_refuses_image_before_reserving_any_block():
    scheduler = _tail_scheduler(3)
    plan = _tail_plan(scheduler, "a")
    assert not plan.cache
    assert scheduler.retracted_size() == 0
    assert scheduler.host_tails.occupied == 0
    assert tuple(_find_forward_op(plan).request_ids) == ("a",)


def test_write_ack_requires_worker_tail_report():
    scheduler = _tail_scheduler(4)
    plan = _tail_plan(scheduler, "a")
    with pytest.raises(RuntimeError, match="missing tail feedback"):
        _ack_write_backs(scheduler, plan, {})
    assert scheduler.host_tails.occupied == 4
    assert scheduler.host_pool_cached_blocks() == 0


@pytest.mark.parametrize("tail_slots_per_parent", [21, 22])
def test_eviction_reserves_a_whole_segment_before_device_reuse(tail_slots_per_parent):
    cfg = _make_config()
    cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteBack
    cfg.host_group_packing = [4]
    cfg.snapshot_group_packing = [1]
    cfg.num_host_pages = 5
    cfg.set_host_tails(0, 2, tail_slots_per_parent)
    scheduler = ts.Scheduler(cfg)
    tails = scheduler.host_tails
    for rid, first in (("a", 0), ("b", 500)):
        scheduler.submit_requests([_spec(rid, list(range(first, first + 25)))])
        plan = scheduler.next_execution_plan()
        assert tuple(_find_forward_op(plan).request_ids) == (rid,)
        _advance(scheduler, rid, [1220])
        _finish(scheduler, rid)
    stores = _ops(plan, ts.Cache.WriteBackOp)
    if tail_slots_per_parent == 21:
        assert not stores and tails.occupied == 0
    else:
        [store] = stores
        blocks = list(store.dst_pages[0])
        assert len(blocks) == 11 and tails.occupied == 22
        write = tails.begin_write(blocks)
        tails.report(write, [1] * 22)
        _ack_write_backs(scheduler, plan, {})
        assert tails.read_ids(blocks) == write.ids
        assert tails.occupied == 22
    assert scheduler.clear_cache()
    assert tails.occupied == 0


def test_write_back_borrows_free_parents_without_evicting_raw_tails():
    cfg = _make_config()
    cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteBack
    cfg.host_group_packing = [4]
    cfg.snapshot_group_packing = [1]
    cfg.set_host_tails(0, 2, 10)
    scheduler = ts.Scheduler(cfg)
    tails = scheduler.host_tails

    def run_request(i):
        rid = f"r{i}"
        scheduler.submit_requests([_spec(rid, list(range(i * 16, i * 16 + 9)))])
        plan = scheduler.next_execution_plan()
        assert tuple(_find_forward_op(plan).request_ids) == (rid,)
        _advance(scheduler, rid, [1220])
        _finish(scheduler, rid)
        return plan

    # The first batch uses one entire spill parent during calibration.
    for i in range(3):
        assert not _ops(run_request(i), ts.Cache.WriteBackOp)
    first = run_request(3)
    [store] = _ops(first, ts.Cache.WriteBackOp)
    write = tails.begin_write(list(store.dst_pages[0]))
    tails.report(write, [1] * 10)
    second = run_request(4)
    [extra] = _ops(second, ts.Cache.WriteBackOp)
    extra_write = tails.begin_write(list(extra.dst_pages[0]))
    assert set(extra_write.ids).isdisjoint(write.ids)
    tails.report(extra_write, [0] * 10)
    _ack_write_backs(scheduler, second, {})
    _ack_write_backs(scheduler, first, {})
    assert tails.occupied == 10
    assert scheduler.host_pool_free_blocks() > 0

    # Compressed writes release their temporary slots while the raw prefix stays cached.
    for i in (5, 6):
        plan = run_request(i)
        [store] = _ops(plan, ts.Cache.WriteBackOp)
        write = tails.begin_write(list(store.dst_pages[0]))
        assert len(set(write.ids)) == 10
        tails.report(write, [0] * 10)
        _ack_write_backs(scheduler, plan, {})
        assert tails.occupied == 10
    assert scheduler.host_pool_cached_blocks() == 20
    assert scheduler.clear_cache()
    assert tails.occupied == 0


def test_tail_config_requires_local_write_back_and_raw_snapshot_geometry():
    cfg = _make_config()
    cfg.set_host_tails(0, 2, 3)
    with pytest.raises(ValueError, match="write-back"):
        ts.Scheduler(cfg)
    cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteBack
    with pytest.raises(ValueError, match="raw snapshot"):
        ts.Scheduler(cfg)
    cfg.snapshot_group_packing = [1]
    cfg.set_host_tails(0, 2, 0)
    with pytest.raises(ValueError, match="tail group or packing"):
        ts.Scheduler(cfg)
