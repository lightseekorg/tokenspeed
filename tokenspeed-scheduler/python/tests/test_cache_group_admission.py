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

from collections import deque

import pytest
from tokenspeed_scheduler import (
    AttnKind,
    CacheGroupConfig,
    CacheTier,
    ExecutionEvent,
    ForwardEvent,
    RequestSpec,
    Scheduler,
    SchedulerConfig,
)


def _make_spec(request_id: str, tokens: list[int]) -> RequestSpec:
    spec = RequestSpec()
    spec.request_id = request_id
    spec.tokens = tokens
    return spec


def _advance_tokens(scheduler: Scheduler, request_id: str, tokens: list[int]) -> None:
    event = ForwardEvent.ExtendResult()
    event.request_id = request_id
    event.tokens = tokens
    execution_event = ExecutionEvent()
    execution_event.add_event(event)
    scheduler.advance(execution_event)


def _send_reserve(scheduler: Scheduler, request_id: str, n: int = 0) -> None:
    event = ForwardEvent.UpdateReserveNumTokens()
    event.request_id = request_id
    event.reserve_num_tokens_in_next_schedule_event = n
    execution_event = ExecutionEvent()
    execution_event.add_event(event)
    scheduler.advance(execution_event)


def _base_config(num_device_pages: int = 64) -> SchedulerConfig:
    cfg = SchedulerConfig()
    cfg.prefix_granularity = 64
    cfg.max_scheduled_tokens = 4096
    cfg.max_batch_size = 8
    cfg.max_resident_requests = cfg.max_batch_size
    cfg.num_device_pages = num_device_pages
    cfg.num_snapshot_pages = 1  # never retracts
    cfg.disable_l2_cache = True
    return cfg


def _request_ids_in_plan(plan) -> set[str]:
    out = set()
    for op in plan.forward:
        out.update(op.request_ids)
    return out


def _overlap_admission_scheduler(verify_width: int) -> Scheduler:
    committed_tokens = 3
    reservation_end = committed_tokens - 1 + verify_width
    # One additional verify window stays protected while the scheduler runs
    # one step ahead of the Device.
    protected_pages = verify_width
    total_pages = reservation_end + 1 + protected_pages
    cfg = _base_config(num_device_pages=total_pages)
    cfg.prefix_granularity = 1
    cfg.decode_input_tokens = verify_width
    cfg.overlap_schedule_depth = 1
    # Cache group page 0 is reserved by the allocator.
    cfg.cache_groups = [
        CacheGroupConfig(
            group_id="overlap.history",
            block_granularity=1,
            total_pages=total_pages,
            attn_kind=AttnKind.Full,
        )
    ]
    scheduler = Scheduler(cfg)
    scheduler.submit_requests([_make_spec("r", [1, 2])])
    assert _request_ids_in_plan(scheduler.next_execution_plan()) == {"r"}
    _advance_tokens(scheduler, "r", [3])
    return scheduler


@pytest.mark.parametrize("verify_width", [1, 2, 4, 8])
def test_overlap_decode_admission_uses_runtime_verify_width(verify_width: int):
    scheduler = _overlap_admission_scheduler(verify_width)
    assert _request_ids_in_plan(scheduler.next_execution_plan()) == {"r"}
    assert scheduler.cache_group_available_pages("overlap.history") == verify_width


@pytest.mark.parametrize("overlap_depth", [0, 1])
@pytest.mark.parametrize("accepted_tokens", [1, 3, 4])
@pytest.mark.parametrize("mixed", [False, True])
def test_speculative_reservations_do_not_accumulate_across_prefill_interruptions(
    overlap_depth: int, accepted_tokens: int, mixed: bool
):
    cfg = _base_config(num_device_pages=4096)
    cfg.prefix_granularity = 64
    cfg.decode_input_tokens = 4
    cfg.overlap_schedule_depth = overlap_depth
    cfg.enable_mixed_prefill_decode = mixed
    cfg.disable_prefix_cache = True
    cfg.cache_groups = [
        CacheGroupConfig(
            group_id="history",
            block_granularity=64,
            total_pages=4096,
            attn_kind=AttnKind.Full,
        ),
        CacheGroupConfig(
            group_id="compressor",
            block_granularity=4,
            total_pages=4096,
            attn_kind=AttnKind.SlidingWindow,
            sliding_window_tokens=8,
        ),
        CacheGroupConfig(
            group_id="state",
            block_granularity=0,
            total_pages=4096,
            attn_kind=AttnKind.State,
        ),
    ]
    scheduler = Scheduler(cfg)
    # A declared budget, so its decodes also hold the next verify window.
    long_request = _make_spec("long", list(range(16)))
    long_request.max_new_tokens = 4096
    scheduler.submit_requests([long_request])
    pending = deque()
    for step in range(100):
        if step % 5 == 3:
            scheduler.submit_requests([_make_spec(f"short-{step}", list(range(16)))])
        for op in scheduler.next_execution_plan().forward:
            if "long" in op.request_ids and op.num_extends() == 0:
                row = op.request_ids.index("long")
                table = op.block_tables["compressor"][row]
                committed = scheduler.request_token_size("long") - 1
                reservation_end = (
                    committed + (overlap_depth + 2) * cfg.decode_input_tokens
                )
                assert len(table) <= (reservation_end + 3) // 4
                assert table[committed // 4] > 0
            pending.append(op)
        while len(pending) > overlap_depth:
            op = pending.popleft()
            events = ExecutionEvent()
            for index, rid in enumerate(op.request_ids):
                result = ForwardEvent.ExtendResult()
                result.request_id = rid
                result.tokens = [1] * (
                    accepted_tokens if index >= op.num_extends() else 1
                )
                events.add_event(result)
                if rid != "long":
                    finish = ForwardEvent.Finish()
                    finish.request_id = rid
                    events.add_event(finish)
                elif index >= op.num_extends():
                    reserve = ForwardEvent.UpdateReserveNumTokens()
                    reserve.request_id = rid
                    reserve.reserve_num_tokens_in_next_schedule_event = accepted_tokens
                    events.add_event(reserve)
            scheduler.advance(events)


def _speculative_config(
    verify_width: int, overlap_depth: int, total_pages: int
) -> SchedulerConfig:
    cfg = _base_config(num_device_pages=total_pages)
    cfg.prefix_granularity = 1
    cfg.decode_input_tokens = verify_width
    cfg.overlap_schedule_depth = overlap_depth
    # A sliding group prepays no generation, so it holds exactly what decode reserves; no token expires here.
    cfg.cache_groups = [
        CacheGroupConfig(
            group_id="swa",
            block_granularity=1,
            total_pages=total_pages,
            attn_kind=AttnKind.SlidingWindow,
            sliding_window_tokens=1024,
        )
    ]
    return cfg


def _speculative_scheduler(
    verify_width: int, overlap_depth: int, max_new_tokens: int, total_pages: int = 256
) -> Scheduler:
    """A two-token prompt whose prefill is done: its next plan is the first decode."""
    scheduler = Scheduler(_speculative_config(verify_width, overlap_depth, total_pages))
    spec = _make_spec("r", [1, 2])
    spec.max_new_tokens = max_new_tokens
    scheduler.submit_requests([spec])
    assert _request_ids_in_plan(scheduler.next_execution_plan()) == {"r"}
    _advance_tokens(scheduler, "r", [3])
    return scheduler


def _used_pages(scheduler: Scheduler) -> int:
    # Page 0 is the allocator's.
    return 256 - 1 - scheduler.cache_group_available_pages("swa")


@pytest.mark.parametrize("overlap_depth", [0, 1])
@pytest.mark.parametrize("verify_width", [2, 4, 16])
def test_speculative_decode_reserves_the_next_verify_window(
    overlap_depth: int, verify_width: int
):
    """Draft steps and draft-tree lanes write into the next verify window, so
    from the first decode on a speculative decode holds it too."""
    scheduler = _speculative_scheduler(verify_width, overlap_depth, 64)
    assert _request_ids_in_plan(scheduler.next_execution_plan()) == {"r"}
    assert _used_pages(scheduler) == 2 + 2 * verify_width


def test_an_overlapped_decode_reserves_the_next_verify_window_too():
    """A decode planned before the previous result commits holds the window
    after its own, not only the first decode."""
    scheduler = _speculative_scheduler(4, 1, 64)
    for _ in range(2):
        assert _request_ids_in_plan(scheduler.next_execution_plan()) == {"r"}
    # The in-flight verify window, this decode's and the next one.
    assert _used_pages(scheduler) == 2 + 3 * 4


@pytest.mark.parametrize(
    "max_new_tokens,total_pages,free_pages", [(0, 7, 0), (3, 11, 1), (4, 11, 0)]
)
def test_a_pool_sized_to_the_admission_limit_runs_the_first_decode(
    max_new_tokens: int, total_pages: int, free_pages: int
):
    """A declared budget pays for the full draft window at admission."""
    # Page zero is reserved. A three-token budget caps the draft anchor at
    # position 5, one position before the end of the verify window.
    scheduler = _speculative_scheduler(4, 0, max_new_tokens, total_pages=total_pages)
    assert _request_ids_in_plan(scheduler.next_execution_plan()) == {"r"}
    assert scheduler.cache_group_available_pages("swa") == free_pages


def test_overlap_schedule_depth_defaults_to_zero_and_rejects_deeper_pipeline():
    assert SchedulerConfig().overlap_schedule_depth == 0
    cfg = _base_config()
    cfg.cache_groups = [
        CacheGroupConfig(
            group_id="history",
            block_granularity=cfg.prefix_granularity,
            total_pages=cfg.num_device_pages,
            attn_kind=AttnKind.Full,
        )
    ]
    for invalid_depth in (-1, 2):
        cfg.overlap_schedule_depth = invalid_depth
        with pytest.raises(ValueError, match="overlap_schedule_depth"):
            Scheduler(cfg)

    cfg.overlap_schedule_depth = 1
    cfg.decode_input_tokens = 0
    with pytest.raises(ValueError, match="decode_input_tokens"):
        Scheduler(cfg)

    cfg.overlap_schedule_depth = 0
    cfg.decode_input_tokens = -1
    with pytest.raises(ValueError, match="decode_input_tokens"):
        Scheduler(cfg)


def test_sliding_release_before_admit_prevents_oom():
    cfg = _base_config(num_device_pages=8)
    cfg.prefix_granularity = 2
    cfg.max_scheduled_tokens = 1024
    cfg.cache_groups = [
        CacheGroupConfig(
            group_id="swa.test",
            block_granularity=2,
            total_pages=8,
            attn_kind=AttnKind.SlidingWindow,
            sliding_window_tokens=4,
        )
    ]
    scheduler = Scheduler(cfg)

    scheduler.submit_requests([_make_spec("r0", list(range(8)))])
    scheduler.next_execution_plan()
    scheduler.next_execution_plan()

    for step in range(40):
        _send_reserve(scheduler, "r0", 1)
        plan = scheduler.next_execution_plan()
        assert "r0" in _request_ids_in_plan(plan)
        _advance_tokens(scheduler, "r0", [10_000 + step])


def test_batch_admission_debits_simulated_free_pages():
    # Fourteen usable pages admit one eight-token prompt (two groups of
    # ceil(9 / 2) blocks plus a tail handover and a copy-in block each),
    # never two.
    cfg = _base_config(num_device_pages=15)
    cfg.prefix_granularity = 2
    cfg.max_batch_size = 4
    cfg.max_resident_requests = cfg.max_batch_size
    cfg.max_scheduled_tokens = 512
    cfg.cache_groups = [
        CacheGroupConfig(
            group_id=f"swa.g{i}",
            block_granularity=2,
            total_pages=15,
            attn_kind=AttnKind.SlidingWindow,
            sliding_window_tokens=4,
        )
        for i in range(2)
    ]

    scheduler = Scheduler(cfg)
    scheduler.submit_requests(
        [_make_spec("r0", list(range(8))), _make_spec("r1", list(range(8)))]
    )

    plan = scheduler.next_execution_plan()
    admitted = _request_ids_in_plan(plan)
    assert len(admitted & {"r0", "r1"}) <= 1


def test_group_tables_use_each_groups_block_granularity():
    cfg = _base_config(num_device_pages=17)
    cfg.prefix_granularity = 8
    cfg.cache_groups = [
        CacheGroupConfig(
            group_id="history",
            block_granularity=8,
            total_pages=17,
            attn_kind=AttnKind.Full,
        ),
        CacheGroupConfig(
            group_id="swa",
            block_granularity=2,
            total_pages=65,
            cache_blocks_per_lcm_block=4,
            attn_kind=AttnKind.SlidingWindow,
            sliding_window_tokens=4,
        ),
    ]
    scheduler = Scheduler(cfg)
    scheduler.submit_requests([_make_spec("r", list(range(8)))])

    plan = scheduler.next_execution_plan()
    operation = next(op for op in plan.forward if "r" in op.request_ids)
    tables = dict(operation.block_tables)

    # The first round covers eight prompt tokens plus one decode-reserve token.
    assert len(tables["history"][0]) == 2
    assert len(tables["swa"][0]) == 5


def _hybrid_chunked_scheduler(num_usable_pages: int) -> Scheduler:
    """Fused role, P=4, 8-token chunks: one full-history group beside one
    sliding-window group (window 4), both one page per LCM block."""
    cfg = _base_config(num_device_pages=num_usable_pages + 1)
    cfg.prefix_granularity = 4
    cfg.max_scheduled_tokens = 8
    cfg.decode_input_tokens = 1
    cfg.cache_groups = [
        CacheGroupConfig(
            group_id="history",
            block_granularity=4,
            total_pages=cfg.num_device_pages,
            attn_kind=AttnKind.Full,
        ),
        CacheGroupConfig(
            group_id="swa",
            block_granularity=4,
            total_pages=cfg.num_device_pages,
            attn_kind=AttnKind.SlidingWindow,
            sliding_window_tokens=4,
        ),
    ]
    return Scheduler(cfg)


def test_first_chunk_prepays_prompt_headroom_only_in_full_history_groups():
    # A 32-token prompt with max_new_tokens=8 admits its first 8-token chunk on
    # a decoding role with 24 unscheduled prompt tokens + 8 tokens of decode
    # headroom prepaid. The full-history group must hold that: 8 + 32 tokens
    # -> 10 pages. The sliding-window group recycles slid-out pages, so with no
    # other request holding pages the rest of the prompt costs it nothing: it
    # holds only the chunk, 2 pages.
    # 12 pages fit a 19-page pool (the startup bound admits the 40-token
    # limit); had the headroom been broadcast to both groups (20 pages) the
    # request would have sat in the waiting queue.
    scheduler = _hybrid_chunked_scheduler(num_usable_pages=19)
    request = _make_spec("long", list(range(32)))
    request.max_new_tokens = 8
    scheduler.submit_requests([request])

    plan = scheduler.next_execution_plan()

    operation = next(op for op in plan.forward if "long" in op.request_ids)
    assert operation.input_lengths == [8]
    tables = dict(operation.block_tables)
    assert len(tables["history"][0]) == 10
    assert len(tables["swa"][0]) == 2
    assert scheduler.cache_group_available_pages("history") == 7
    assert scheduler.waiting_size() == 0
    assert scheduler.prefilling_size() == 1


def test_primary_tier_host_config_binding():
    host_group = CacheGroupConfig(
        group_id="full_attention",
        block_granularity=64,
        total_pages=17,
        attn_kind=AttnKind.Full,
        primary_tier=CacheTier.Host,
    )
    assert host_group.primary_tier == CacheTier.Host

    # Legacy l1_mapped_host_pool=False is accepted only for Device-primary groups.
    legacy_false_default = CacheGroupConfig(
        group_id="legacy_device_default",
        block_granularity=64,
        total_pages=17,
        attn_kind=AttnKind.Full,
        l1_mapped_host_pool=False,
    )
    assert legacy_false_default.primary_tier == CacheTier.Device

    legacy_false_device = CacheGroupConfig(
        group_id="legacy_device_explicit",
        block_granularity=64,
        total_pages=17,
        attn_kind=AttnKind.Full,
        l1_mapped_host_pool=False,
        primary_tier=CacheTier.Device,
    )
    assert legacy_false_device.primary_tier == CacheTier.Device

    with pytest.raises(ValueError, match="conflicts with non-Device primary_tier"):
        CacheGroupConfig(
            group_id="legacy_conflict",
            block_granularity=64,
            total_pages=17,
            attn_kind=AttnKind.Full,
            l1_mapped_host_pool=False,
            primary_tier=CacheTier.Host,
        )

    # Legacy l1_mapped_host_pool=True kwarg and property access are rejected with a migration message.
    with pytest.raises(ValueError, match="l1_mapped_host_pool was removed"):
        CacheGroupConfig(
            group_id="legacy_host",
            block_granularity=64,
            total_pages=17,
            attn_kind=AttnKind.Full,
            l1_mapped_host_pool=True,
        )
    with pytest.raises(ValueError, match="l1_mapped_host_pool was removed"):
        _ = host_group.l1_mapped_host_pool
    with pytest.raises(ValueError, match="l1_mapped_host_pool was removed"):
        host_group.l1_mapped_host_pool = False

    gpu_group = CacheGroupConfig(
        group_id="dsa_index_k",
        block_granularity=64,
        total_pages=65,
        attn_kind=AttnKind.Full,
    )
    assert gpu_group.primary_tier == CacheTier.Device

    # Host-primary without L2 cache (HostPool backs primary_tier=Host only).
    cfg = _base_config(num_device_pages=65)
    cfg.num_host_pages = 17
    cfg.host_group_packing = [1, 1]
    cfg.cache_groups = [host_group, gpu_group]
    scheduler = Scheduler(cfg)
    assert scheduler.cache_group_available_pages("full_attention") == 16
    assert scheduler.cache_group_available_pages("dsa_index_k") == 64

    # Unified HostPool: primary_tier=Host + Host L2 cache coexist cleanly.
    unified_host_group = CacheGroupConfig(
        group_id="full_attention",
        block_granularity=64,
        total_pages=33,
        attn_kind=AttnKind.Full,
        primary_tier=CacheTier.Host,
    )
    unified_cfg = _base_config(num_device_pages=65)
    unified_cfg.disable_l2_cache = False
    unified_cfg.host_write_policy = SchedulerConfig.HostWritePolicy.WriteBack
    unified_cfg.num_host_pages = 33
    unified_cfg.host_group_packing = [1, 1]
    unified_cfg.cache_groups = [unified_host_group, gpu_group]
    unified_scheduler = Scheduler(unified_cfg)
    assert unified_scheduler.cache_group_available_pages("full_attention") == 32
    assert unified_scheduler.cache_group_available_pages("dsa_index_k") == 64

    # primary_tier=Host without a Host pool is rejected.
    bad_cfg = _base_config(num_device_pages=65)
    bad_cfg.cache_groups = [host_group, gpu_group]
    with pytest.raises(ValueError, match="primary_tier=Host"):
        Scheduler(bad_cfg)
