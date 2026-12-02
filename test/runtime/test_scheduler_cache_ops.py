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

"""The scheduler wire adapter in ``engine/scheduler_utils``: the plan's cache
ops onto the runtime's per-request ops, the five cache ACK kinds across the
rank-sync payload, and the retraction and prefetch fields of ``make_config``."""

from __future__ import annotations

from test.ci_system.ci_register import register_cuda_ci
from test.l3_test_utils import storage_ops, storage_scheduler
from types import SimpleNamespace

import pytest

register_cuda_ci(est_time=10, suite="runtime-1gpu")

ts = pytest.importorskip("tokenspeed_engine.scheduler")

from tokenspeed.runtime.cache.transfer.ops import (  # noqa: E402
    CacheTransfer,
    HostTier,
    RestoreOp,
    SnapshotOp,
)
from tokenspeed.runtime.engine import scheduler_utils  # noqa: E402
from tokenspeed.runtime.engine.scheduler_utils import (  # noqa: E402
    cache_event_to_payload,
    cache_ops_from_plan,
    make_config,
)


class _WriteBackOp(SimpleNamespace):
    pass


class _LoadBackOp(SimpleNamespace):
    pass


class _SnapshotBatch(SimpleNamespace):
    pass


class _RestoreBatch(SimpleNamespace):
    pass


@pytest.fixture()
def wire(monkeypatch):
    # The op bindings have no Python constructor; dispatch on these fakes.
    monkeypatch.setattr(
        scheduler_utils,
        "Cache",
        SimpleNamespace(
            WriteBackOp=_WriteBackOp,
            LoadBackOp=_LoadBackOp,
            SnapshotOp=_SnapshotBatch,
            RestoreOp=_RestoreBatch,
            StorageQueryOp=ts.Cache.StorageQueryOp,
            StorageGetOp=ts.Cache.StorageGetOp,
            StoragePutOp=ts.Cache.StoragePutOp,
            StorageCancelOp=ts.Cache.StorageCancelOp,
            DiskOp=ts.Cache.DiskOp,
            SharedL2ReleaseOp=ts.Cache.SharedL2ReleaseOp,
            SharedL2WriteOp=ts.Cache.SharedL2WriteOp,
            SharedL2TouchOp=ts.Cache.SharedL2TouchOp,
        ),
    )


def _snapshot_batch(**overrides):
    fields = dict(
        op_ids=[4, 5],
        request_ids=["a", "b"],
        request_pool_indices=[1, 2],
        snapshot_slots=[0, 1],
        group_ids=[[0, 1], []],
        src_pages=[[3, 1], []],
        dst_pages=[[7, 2], []],
    )
    fields.update(overrides)
    return _SnapshotBatch(**fields)


def _restore_batch(**overrides):
    fields = dict(
        op_ids=[6],
        request_ids=["a"],
        request_pool_indices=[3],
        snapshot_slots=[0],
        group_ids=[[0, 0, 1]],
        src_pages=[[9, 7, 2]],
        dst_pages=[[11, 12, 4]],
        content_hashes=[["h9", "", ""]],
        page_offsets=[[2, 0, 0]],
        source_tiers=[[0, 1, 1]],
    )
    fields.update(overrides)
    return _RestoreBatch(**fields)


def test_plan_adapter_passes_l2_batches_and_expands_snapshot_batches(wire):
    write_back, load_back = _WriteBackOp(op_ids=[1]), _LoadBackOp(op_ids=[2, 3])
    plan = SimpleNamespace(
        cache=[
            write_back,
            _snapshot_batch(),
            load_back,
            _restore_batch(),
        ]
    )

    ops = cache_ops_from_plan(
        plan, request_admission={"a": 1, "b": 2}.__getitem__
    ).device

    assert ops[0] is write_back and ops[3] is load_back
    assert ops[1] == SnapshotOp(
        op_id=4,
        request_id="a",
        request_pool_index=1,
        snapshot_slot=0,
        transfers=(
            CacheTransfer(0, 3, 7, "", 0),
            CacheTransfer(1, 1, 2, "", 0),
        ),
        admission_id=1,
    )
    # A victim whose every page went to L2 images its slot state alone.
    assert ops[2] == SnapshotOp(
        op_id=5,
        request_id="b",
        request_pool_index=2,
        snapshot_slot=1,
        transfers=(),
        admission_id=2,
    )
    assert ops[4] == RestoreOp(
        op_id=6,
        request_id="a",
        request_pool_index=3,
        snapshot_slot=0,
        transfers=(
            CacheTransfer(0, 9, 11, "h9", 2),
            CacheTransfer(0, 7, 12, "", 0),
            CacheTransfer(1, 2, 4, "", 0),
        ),
        source_tier=(HostTier.L2, HostTier.SNAPSHOT_POOL, HostTier.SNAPSHOT_POOL),
        admission_id=1,
    )
    assert (
        cache_ops_from_plan(
            SimpleNamespace(cache=[]), request_admission={"a": 1, "b": 2}.__getitem__
        ).device
        == ()
    )


def test_plan_adapter_rejects_ragged_batches_and_unknown_kinds(wire):
    with pytest.raises(ValueError, match="ragged _SnapshotBatch batch"):
        cache_ops_from_plan(
            SimpleNamespace(cache=[_snapshot_batch(snapshot_slots=[0])]),
            request_admission={"a": 1, "b": 2}.__getitem__,
        )
    with pytest.raises(ValueError, match="ragged cache operation 4"):
        cache_ops_from_plan(
            SimpleNamespace(cache=[_snapshot_batch(dst_pages=[[7], []])]),
            request_admission={"a": 1, "b": 2}.__getitem__,
        )
    with pytest.raises(ValueError, match="ragged cache operation 6"):
        cache_ops_from_plan(
            SimpleNamespace(cache=[_restore_batch(source_tiers=[[0, 1]])]),
            request_admission={"a": 1, "b": 2}.__getitem__,
        )
    with pytest.raises(ValueError):
        cache_ops_from_plan(
            SimpleNamespace(cache=[_restore_batch(source_tiers=[[0, 1, 7]])]),
            request_admission={"a": 1, "b": 2}.__getitem__,
        )
    with pytest.raises(TypeError, match="unsupported cache op kind: str"):
        cache_ops_from_plan(
            SimpleNamespace(cache=["op"]),
            request_admission={"a": 1, "b": 2}.__getitem__,
        )


def test_plan_adapter_leaves_a_shared_l2_pools_commands_to_the_host():
    scheduler = ts.Scheduler(_pool_config())
    spec = ts.RequestSpec()
    spec.request_id = "r"
    spec.tokens = list(range(1, 8))
    scheduler.submit_requests([spec])
    [lookup] = scheduler.start_shared_l2_lookups()
    # The pool holds the prompt's first two pages.
    slots = [
        ((0, 0, page_hash, 0), 0, 11 + i) for i, page_hash in enumerate(lookup[1][:2])
    ]
    assert (
        len(scheduler.apply_shared_l2_answers([(lookup[0], 7, 4, 4, None, slots)])) == 2
    )

    # The load-back from the proxy blocks is the device's.
    plan = scheduler.next_execution_plan()
    ops = cache_ops_from_plan(plan, request_admission={}.__getitem__)
    [load_back] = ops.device
    assert type(load_back).__name__ == "LoadBackOp"
    assert ops.storage == ()

    # The release of the answer's ticket and the write of what the prompt
    # computed are the pool client's: the adapter passes them to no one, and
    # the host's loop reads them from the plan.
    event = ts.ExecutionEvent()
    event.add_event(ts.Cache.LoadBackDoneEvent(load_back.op_ids[0]))
    scheduler.advance(event)
    plan = scheduler.next_execution_plan()
    assert [type(op).__name__ for op in plan.cache] == [
        "SharedL2ReleaseOp",
        "SharedL2WriteOp",
    ]
    assert cache_ops_from_plan(plan, request_admission={}.__getitem__) == ((), ())


def _prefill_with_shared_l2_hit(device_pages, prompt_tokens, hit_tokens):
    config = _config(
        role="prefill",
        num_device_pages=device_pages,
        num_host_pages=65,
        disable_l2_cache=False,
        host_group_packing=(1,),
        cache_groups=[
            ts.CacheGroupConfig(
                "full",
                2,
                device_pages,
                ts.AttnKind.Full,
                transfer_policy=ts.CacheTransferPolicy.FullSuffix,
            )
        ],
        shared_l2_config=ts.SharedL2Config(
            max_writes_in_flight=2, max_keys_per_write=8
        ),
    )
    scheduler = ts.Scheduler(config)
    spec = ts.RequestSpec()
    spec.request_id = "read-hit"
    spec.tokens = list(range(1, prompt_tokens + 1))
    spec.max_new_tokens = 1
    scheduler.submit_requests([spec])
    ready = ts.ExecutionEvent()
    ready.add_event(ts.PD.BootstrappedEvent(spec.request_id))
    ready.add_event(ts.PD.DestinationReadyEvent(spec.request_id))
    scheduler.advance(ready)
    [lookup] = scheduler.start_shared_l2_lookups()
    keys = [(0, 0, page, 0) for page in lookup[1][: hit_tokens // 2]]
    scheduler.apply_shared_l2_answers(
        [
            (
                spec.request_id,
                7,
                hit_tokens,
                hit_tokens,
                None,
                [(key, 0, 11 + i) for i, key in enumerate(keys)],
            )
        ]
    )
    plan = scheduler.next_execution_plan()
    [load] = [op for op in plan.cache if type(op).__name__ == "LoadBackOp"]
    return scheduler, spec.request_id, keys, load.op_ids[0]


def test_shared_l2_input_does_not_block_admission_for_a_duplicate_store():
    scheduler, rid, _, load_id = _prefill_with_shared_l2_hit(10, 15, 12)
    result = ts.ForwardEvent.ExtendResult()
    result.request_id = rid
    result.tokens = [99]
    landed = ts.ExecutionEvent()
    landed.add_event(ts.Cache.LoadBackDoneEvent(load_id))
    landed.add_event(result)
    scheduler.advance(landed)
    handoff = scheduler.next_execution_plan()
    assert handoff.remote_decode is not None

    done = ts.ExecutionEvent()
    done.add_event(ts.PD.SucceededEvent(rid))
    scheduler.advance(done)

    newcomer = ts.RequestSpec()
    newcomer.request_id = "next"
    newcomer.tokens = [100, 101, 102]
    newcomer.max_new_tokens = 1
    scheduler.submit_requests([newcomer])
    ready = ts.ExecutionEvent()
    ready.add_event(ts.PD.BootstrappedEvent(newcomer.request_id))
    ready.add_event(ts.PD.DestinationReadyEvent(newcomer.request_id))
    scheduler.advance(ready)
    [lookup] = scheduler.start_shared_l2_lookups()
    scheduler.apply_shared_l2_answers([(lookup[0], 0, 0, 0, None, [])])
    plan = scheduler.next_execution_plan()
    assert [rid for batch in plan.forward for rid in batch.request_ids] == ["next"]
    releases = [
        op.ticket for op in plan.cache if type(op).__name__ == "SharedL2ReleaseOp"
    ]
    assert releases == [7]


def test_shared_l2_input_hold_is_released_after_abort():
    scheduler, rid, _, load_id = _prefill_with_shared_l2_hit(32, 7, 4)
    abort = ts.ForwardEvent.Abort()
    abort.request_id = rid
    cancelled = ts.ExecutionEvent()
    cancelled.add_event(ts.Cache.LoadBackDoneEvent(load_id))
    cancelled.add_event(abort)
    scheduler.advance(cancelled)
    waiting = scheduler.next_execution_plan()
    releases = [
        op.ticket for op in waiting.cache if type(op).__name__ == "SharedL2ReleaseOp"
    ]

    result = ts.ForwardEvent.ExtendResult()
    result.request_id = rid
    landed = ts.ExecutionEvent()
    landed.add_event(ts.PD.TransferStoppedEvent(rid))
    landed.add_event(result)
    scheduler.advance(landed)
    plan = scheduler.next_execution_plan()
    releases.extend(
        op.ticket for op in plan.cache if type(op).__name__ == "SharedL2ReleaseOp"
    )
    assert releases == [7]


@pytest.mark.parametrize(
    "kind",
    [
        "WriteBackDoneEvent",
        "SnapshotDoneEvent",
        "RestoreDoneEvent",
        "StateCommitDoneEvent",
    ],
)
def test_cache_acks_become_the_payload_the_host_reads(kind):
    event = getattr(ts.Cache, kind)()
    event.op_id = 42
    assert cache_event_to_payload(event) == {"kind": kind, "op_id": 42}


def test_load_back_acks_become_payloads():
    # A load-back lands or does not happen: no outcome on the ACK.
    payload = cache_event_to_payload(ts.Cache.LoadBackDoneEvent(7))
    assert payload == {"kind": "LoadBackDoneEvent", "op_id": 7}


def _config(**overrides):
    fields = dict(
        prefix_cache_evict_policy="lru",
        prefix_cache_gds_prefill_cost=None,
        prefix_cache_gds_disk_block_costs=(),
        num_device_pages=32,
        max_scheduled_tokens=64,
        max_batch_size=8,
        max_resident_requests=8,
        prefix_granularity=2,
        num_host_pages=0,
        disable_l2_cache=True,
        enable_l3_storage=False,
        role="fused",
        num_snapshot_pages=1,
        host_group_packing=(),
        max_retracted_requests=0,
        host_write_policy="write_through",
        prefill_decode_interval=0,
        prefill_decode_min_interval=0,
        max_consecutive_prefill_rounds=0,
        prefill_interval_min_decoding=0,
        storage_config=None,
        num_disk_pages=0,
        disk_config=None,
    )
    fields.update(overrides)
    return make_config(**fields)


def _pool_config():
    return _config(
        num_host_pages=65,
        disable_l2_cache=False,
        host_group_packing=(1,),
        cache_groups=[ts.CacheGroupConfig("full", 2, 32, ts.AttnKind.Full)],
        shared_l2_config=ts.SharedL2Config(
            max_writes_in_flight=2, max_keys_per_write=8
        ),
    )


def test_make_config_makes_the_host_tier_a_shared_l2_pools_proxy():
    assert _config().shared_l2_config is None
    limits = _pool_config().shared_l2_config
    assert (limits.max_writes_in_flight, limits.max_keys_per_write) == (2, 8)


def test_make_config_states_the_snapshot_pool_on_every_role():
    config = _config()
    assert config.num_snapshot_pages == 1
    assert config.max_retracted_requests == 0
    assert config.debug_force_retraction_interval == 0
    config = _config(
        num_snapshot_pages=9,
        max_retracted_requests=4,
        debug_force_retraction_interval=-2,
    )
    assert (config.num_snapshot_pages, config.max_retracted_requests) == (9, 4)
    assert config.debug_force_retraction_interval == -2
    with pytest.raises(ValueError, match="null page"):
        _config(num_snapshot_pages=0)
    with pytest.raises(ValueError, match="go together"):
        _config(num_snapshot_pages=9)
    with pytest.raises(ValueError, match="go together"):
        _config(max_retracted_requests=4)
    with pytest.raises(TypeError):
        # The retraction fields are keyword-only and required.
        make_config(32, 64, 8, 2, 0, True, False, "fused")


def test_make_config_requires_storage_limits_exactly_with_l3():
    from tokenspeed.runtime.cache.l3.config import StorageRuntimeConfig

    limits = StorageRuntimeConfig.from_extra_config(
        None, host_blocks=7, prefix_granularity=2
    ).scheduler
    with pytest.raises(ValueError, match="storage_config"):
        _config(storage_config=limits)
    with pytest.raises(ValueError, match="storage_config"):
        _config(num_host_pages=8, disable_l2_cache=False, enable_l3_storage=True)
    config = _config(
        num_host_pages=8,
        host_group_packing=(1,),
        disable_l2_cache=False,
        enable_l3_storage=True,
        storage_config=limits,
    )
    config.cache_groups = [ts.CacheGroupConfig("full", 2, 32, ts.AttnKind.Full)]
    scheduler = ts.Scheduler(config)
    request = ts.RequestSpec()
    request.request_id = "waiting"
    request.tokens = [1, 2, 3, 4]
    scheduler.submit_requests([request])
    tick = ts.ExecutionEvent()
    tick.add_event(ts.Cache.StorageTick(1, True, True, ts.StoragePressure(0, 0, 0)))
    scheduler.advance(tick)
    plan = scheduler.next_execution_plan()
    assert all(not batch.request_ids for batch in plan.forward)
    assert storage_ops(plan)[0].kind == ts.StorageKind.Query


def test_cache_plan_keeps_storage_cancel_before_the_next_query():
    scheduler = storage_scheduler()
    first = cache_ops_from_plan(
        scheduler.next_execution_plan(), request_admission={"a": 1, "b": 2}.__getitem__
    )
    assert first.device == () and len(first.storage) == 1
    original = first.storage[0]
    assert isinstance(original, ts.Cache.StorageQueryOp)
    changes = ts.ExecutionEvent()
    changes.add_event(ts.Cache.StorageDetach("waiting"))
    changes.add_event(ts.Cache.StorageTick(2, False, True, ts.StoragePressure(0, 0, 0)))
    scheduler.advance(changes)
    request = ts.RequestSpec()
    request.request_id = "next"
    request.tokens = [5, 6, 7, 8]
    scheduler.submit_requests([request])
    prepared = cache_ops_from_plan(
        scheduler.next_execution_plan(), request_admission={"a": 1, "b": 2}.__getitem__
    )
    assert prepared.device == ()
    assert [op.kind for op in prepared.storage] == [
        ts.StorageKind.Cancel,
        ts.StorageKind.Query,
    ]
    assert prepared.storage[0].op_id == original.op_id
    assert prepared.storage[1].op_id > original.op_id


@pytest.mark.parametrize("cap", [None, 0, 1, 64, 2**31 - 1])
def test_make_config_preserves_optional_forced_cap_exactly(cap):
    # Validation belongs to ServerArgs/native scheduler. This adapter must not
    # turn the invalid explicit zero into the valid unlimited None value.
    config = _config(
        debug_force_retraction_interval=3, debug_force_retraction_max_per_request=cap
    )
    assert config.debug_force_retraction_max_per_request == cap
