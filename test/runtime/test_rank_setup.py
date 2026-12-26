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

"""A rank's scheduler config, from real ServerArgs and a device build.

CPU-only. ``scheduler_config_from_args`` is the one translation of the
server arguments and ``DeviceSpecs`` into ``make_config``'s arguments; these
tests run it with the arguments as an engine resolves them, so a knob that is
unset on some engines (the L3 prefetch threshold without a store) is caught
here rather than at the binding on startup.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import sys
from types import SimpleNamespace

import huggingface_hub.constants
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

ts = pytest.importorskip("tokenspeed_engine.scheduler")

from test.runtime.cache_pool_test_utils import (  # noqa: E402
    make_layer_group_ids,
    specs_for_layers,
)

import tokenspeed.runtime.engine.rank_setup as rank_setup  # noqa: E402
import tokenspeed.runtime.engine.scheduler_utils as scheduler_utils  # noqa: E402
from tokenspeed.runtime.cache.l3.config import StorageRuntimeConfig  # noqa: E402
from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.engine.rank_setup import (  # noqa: E402
    DEFAULT_CHUNKED_PREFILL_SIZE,
    load_model_config,
    rank_process_title,
    scheduler_config_from_args,
)
from tokenspeed.runtime.engine.scheduler_utils import make_config  # noqa: E402
from tokenspeed.runtime.layers.attention.kv_cache.recipes.scheduler_bridge import (  # noqa: E402
    cache_group_config,
)
from tokenspeed.runtime.utils.server_args import (  # noqa: E402
    ServerArgs,
    prepare_server_args,
)


def _specs(*, num_host_pages: int, num_snapshot_pages: int, max_retracted: int):
    return SimpleNamespace(
        cache_geometry=SimpleNamespace(num_device_pages=64, prefix_granularity=16),
        cache_groups=[],
        cache_storage={},
        host_group_packing=(),
        num_host_pages=num_host_pages,
        num_snapshot_pages=num_snapshot_pages,
        max_retracted_requests=max_retracted,
    )


def _rank_chunk(args: ServerArgs) -> int:
    """The chunk the rank resolves for a model without Gluon Petit: an explicit
    --chunked-prefill-size, else the default."""
    if args.chunked_prefill_size is None:
        return DEFAULT_CHUNKED_PREFILL_SIZE
    return args.chunked_prefill_size


def _config(args: ServerArgs, specs):
    storage_config = None
    if args.kvstore_storage_backend is not None:
        storage_config = StorageRuntimeConfig.from_extra_config(
            None, host_blocks=specs.num_host_pages - 1, prefix_granularity=16
        ).scheduler
    return scheduler_config_from_args(
        args,
        specs,
        storage_config=storage_config,
        max_scheduled_tokens=_rank_chunk(args),
        max_batch_size=args.retraction_snapshot_max_requests or 8,
        max_resident_requests=args.retraction_snapshot_max_requests or 8,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
        enable_kv_cache_events=False,
        prefix_replay_tokens=0,
        peer_config=None,
        shared_l2_config=None,
        num_disk_pages=0,
        disk_config=None,
    )


def test_an_engine_without_l3_passes_no_prefetch_threshold():
    # The knob is unset (None) without a store; the binding takes 0.
    args = ServerArgs(model="x", max_num_seqs=8)
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=5, max_retracted=8)
    )
    assert cfg.enable_l3_storage is False
    assert cfg.storage_config is None
    assert cfg.disable_l2_cache is False and cfg.num_host_pages == 17
    assert cfg.host_write_policy == ts.SchedulerConfig.HostWritePolicy.WriteThrough
    assert (cfg.num_snapshot_pages, cfg.max_retracted_requests) == (5, 8)


def test_a_shared_l2_pools_write_limits_reach_the_scheduler_config():
    args = ServerArgs(model="x", max_num_seqs=8)
    # A pool requires --disable-kvstore.
    args.enable_kvstore = False
    specs = _specs(num_host_pages=17, num_snapshot_pages=1, max_retracted=0)
    without = _config(args, specs)
    assert without.shared_l2_config is None and without.disable_l2_cache is True
    # The rank joined a pool (--shared-l2-config).
    args.shared_l2_config = json.dumps(
        {
            "owner_address": "tcp://127.0.0.1:1",
            "device_names": [""],
            "request_timeout_ms": 1000,
            "join_timeout_s": 5,
            "read_workers": 1,
            "write_workers": 1,
            "scheduler": {"max_writes_in_flight": 3, "max_keys_per_write": 16},
        }
    )
    cfg = scheduler_config_from_args(
        args,
        specs,
        storage_config=None,
        num_disk_pages=0,
        disk_config=None,
        max_scheduled_tokens=_rank_chunk(args),
        max_batch_size=8,
        max_resident_requests=8,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
        enable_kv_cache_events=False,
        prefix_replay_tokens=0,
        peer_config=None,
        shared_l2_config=ts.SharedL2Config(
            max_writes_in_flight=3, max_keys_per_write=16
        ),
    )
    limits = cfg.shared_l2_config
    assert (limits.max_writes_in_flight, limits.max_keys_per_write) == (3, 16)
    # The pool is the Host L2: the local one is off, the proxy tier stays.
    assert cfg.disable_l2_cache is False and cfg.num_host_pages == 17


def test_default_cache_policy_starts_and_schedules_without_host():
    args = ServerArgs(model="x", max_num_seqs=8, disable_kvstore=True)
    cfg = _config(args, _specs(num_host_pages=0, num_snapshot_pages=1, max_retracted=0))
    cfg.cache_groups = [
        ts.CacheGroupConfig(
            group_id="full",
            block_granularity=16,
            total_pages=64,
            attn_kind=ts.AttnKind.Full,
            transfer_policy=ts.CacheTransferPolicy.FullSuffix,
        )
    ]
    scheduler = ts.Scheduler(cfg)
    request = ts.RequestSpec()
    request.request_id = "default-policy"
    request.tokens = list(range(32))
    request.max_new_tokens = 1
    scheduler.submit_requests([request])
    plan = scheduler.next_execution_plan()
    assert plan.forward[0].request_ids == [request.request_id]
    assert plan.forward[0].input_lengths == [32]


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("role,interval", [("null", 0), ("null", 2), ("prefill", 0)])
def test_short_prefill_flag_controls_real_scheduler_order(enabled, role, interval):
    flags = ["--enable-short-prefill-first"] if enabled else []
    args = prepare_server_args(
        [
            "--model",
            "x",
            "--max-num-seqs",
            "8",
            "--chunked-prefill-size",
            "64",
            "--disaggregation-mode",
            role,
            "--prefill-decode-interval",
            str(interval),
            *flags,
        ]
    )
    cfg = _config(args, _specs(num_host_pages=0, num_snapshot_pages=1, max_retracted=0))
    cfg.cache_groups = [
        ts.CacheGroupConfig(
            group_id="full",
            block_granularity=16,
            total_pages=64,
            attn_kind=ts.AttnKind.Full,
            transfer_policy=ts.CacheTransferPolicy.FullSuffix,
        )
    ]
    scheduler = ts.Scheduler(cfg)
    requests = []
    for request_id, tokens in [("long", list(range(128))), ("short", [501])]:
        request = ts.RequestSpec()
        request.request_id = request_id
        request.tokens = tokens
        request.max_new_tokens = 1
        requests.append(request)
    scheduler.submit_requests(requests)
    if role == "prefill":
        event = ts.ExecutionEvent()
        for request in requests:
            event.add_event(ts.PD.BootstrappedEvent(request.request_id))
        scheduler.advance(event)
    plan = scheduler.next_execution_plan()
    assert plan.forward[0].request_ids == (["short", "long"] if enabled else ["long"])
    assert plan.forward[0].input_lengths == ([1, 63] if enabled else [64])


@pytest.mark.parametrize(
    "aging,expected",
    [
        (None, "Bypass"),
        ("bypass", "Bypass"),
        ("wait-rounds", "WaitRounds"),
        ("none", "Disabled"),
    ],
)
def test_short_prefill_aging_reaches_the_scheduler(aging, expected):
    flags = [] if aging is None else ["--short-prefill-aging", aging]
    args = prepare_server_args(
        ["--model", "x", "--prefill-scheduling-policy", "short-prefill-first", *flags]
    )
    cfg = _config(args, _specs(num_host_pages=0, num_snapshot_pages=1, max_retracted=0))
    assert cfg.short_prefill_aging == ts.SchedulerConfig.ShortPrefillAging[expected]


@pytest.mark.parametrize(
    "flags",
    [
        ["--enable-short-prefill-first"],
        [
            "--prefill-scheduling-policy",
            "short-prefill-first",
            "--data-parallel-size",
            "2",
            "--attn-tp-size",
            "1",
        ],
    ],
)
def test_wait_time_reaches_scheduler(flags):
    args = prepare_server_args(
        [
            "--model",
            "x",
            *flags,
            "--short-prefill-aging",
            "wait-time",
            "--short-prefill-wait-seconds",
            "900",
        ]
    )
    cfg = _config(args, _specs(num_host_pages=0, num_snapshot_pages=1, max_retracted=0))
    assert cfg.short_prefill_aging == ts.SchedulerConfig.ShortPrefillAging.WaitTime
    assert cfg.short_prefill_wait_seconds == 900


@pytest.mark.parametrize(
    "flags",
    [
        ["--attn-tp-size", "2"],
        ["--pipeline-parallel-size", "2", "--disaggregation-mode", "prefill"],
    ],
)
def test_wait_time_rejects_mirrored_schedulers(flags):
    with pytest.raises(ValueError, match="single rank per replica"):
        prepare_server_args(
            [
                "--model",
                "x",
                "--prefill-scheduling-policy",
                "short-prefill-first",
                "--short-prefill-aging",
                "wait-time",
                "--short-prefill-wait-seconds",
                "900",
                *flags,
            ]
        )


@pytest.mark.parametrize(
    "aging,seconds",
    [
        ("none", "900"),
        ("wait-time", None),
        ("wait-time", "0"),
        ("wait-time", str(2**31)),
    ],
)
def test_wait_time_requires_its_own_positive_limit(aging, seconds):
    flags = [] if seconds is None else ["--short-prefill-wait-seconds", seconds]
    with pytest.raises(ValueError, match="--short-prefill-wait-seconds"):
        prepare_server_args(
            [
                "--model",
                "x",
                "--enable-short-prefill-first",
                "--short-prefill-aging",
                aging,
                *flags,
            ]
        )


@pytest.mark.parametrize("aging", ["wait-rounds", "none"])
def test_nondefault_aging_requires_short_prefill_ordering(aging):
    with pytest.raises(
        ValueError, match=f"{aging} requires short-prefill-first scheduling"
    ):
        prepare_server_args(["--model", "x", "--short-prefill-aging", aging])


@pytest.mark.parametrize("role", ["null", "prefill"])
@pytest.mark.parametrize(
    "policy,request_ids,input_lengths",
    [
        ("fifo", ["long"], [64]),
        ("short-prefill-first", ["short"], [64]),
    ],
)
def test_explicit_prefill_scheduling_policy_controls_real_scheduler_plan(
    role, policy, request_ids, input_lengths
):
    args = prepare_server_args(
        [
            "--model",
            "x",
            "--max-num-seqs",
            "8",
            "--chunked-prefill-size",
            "64",
            "--disaggregation-mode",
            role,
            "--prefill-scheduling-policy",
            policy,
        ]
    )
    cfg = _config(args, _specs(num_host_pages=0, num_snapshot_pages=1, max_retracted=0))
    cfg.cache_groups = [
        ts.CacheGroupConfig(
            group_id="full",
            block_granularity=16,
            total_pages=64,
            attn_kind=ts.AttnKind.Full,
            transfer_policy=ts.CacheTransferPolicy.FullSuffix,
        )
    ]
    scheduler = ts.Scheduler(cfg)
    requests = []
    for request_id, tokens in [
        ("long", list(range(128))),
        ("short", list(range(200, 264))),
    ]:
        request = ts.RequestSpec()
        request.request_id = request_id
        request.tokens = tokens
        request.max_new_tokens = 1
        requests.append(request)
    scheduler.submit_requests(requests)
    if role == "prefill":
        event = ts.ExecutionEvent()
        for request in requests:
            event.add_event(ts.PD.BootstrappedEvent(request.request_id))
        scheduler.advance(event)
    plan = scheduler.next_execution_plan()
    forward = plan.forward[0]
    assert forward.request_ids == request_ids
    assert forward.input_lengths == input_lengths


@pytest.mark.parametrize("policy", ["fifo", "short-prefill-first"])
def test_config_builder_refuses_conflicting_prefill_selectors(policy):
    args = ServerArgs(model="x", max_num_seqs=8, prefill_scheduling_policy=policy)
    # A caller can change resolved args before building the rank config.
    args.enable_short_prefill_first = True
    with pytest.raises(
        ValueError, match="--prefill-scheduling-policy.*--enable-short-prefill-first"
    ):
        _config(args, _specs(num_host_pages=0, num_snapshot_pages=1, max_retracted=0))


def test_make_config_requires_and_maps_the_host_write_policy():
    fields = dict(
        prefix_cache_evict_policy="lru",
        prefix_cache_gds_prefill_cost=None,
        prefix_cache_gds_disk_block_costs=(),
        evict_host_tail_checkpoints_first=False,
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
        storage_config=None,
        num_disk_pages=0,
        disk_config=None,
        host_store_hold_max_plans=None,
        host_store_hold_max_blocks=None,
        prefill_decode_interval=0,
        prefill_decode_min_interval=0,
        max_consecutive_prefill_rounds=0,
        prefill_interval_min_decoding=0,
    )
    # Keyword-only and required, with or without a Host tier.
    with pytest.raises(TypeError, match="host_write_policy"):
        make_config(**fields)
    policy = ts.SchedulerConfig.HostWritePolicy
    cfg = make_config(**fields, host_write_policy="write_through")
    assert cfg.host_write_policy == policy.WriteThrough
    # Mapped as given: the scheduler, not make_config, decides what it runs.
    cfg = make_config(**fields, host_write_policy="write_back")
    assert cfg.host_write_policy == policy.WriteBack


def test_the_prefill_decode_interval_reaches_the_scheduler():
    args = prepare_server_args(
        ["--model", "x", "--max-num-seqs", "8", "--prefill-decode-interval", "64"]
    )
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=5, max_retracted=8)
    )
    assert cfg.prefill_decode_interval == 64


def test_the_prefill_decode_min_interval_reaches_the_scheduler():
    args = prepare_server_args(
        [
            "--model",
            "x",
            "--max-num-seqs",
            "8",
            "--prefill-decode-interval",
            "32",
            "--prefill-decode-min-interval",
            "2",
        ]
    )
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=5, max_retracted=8)
    )
    assert cfg.prefill_decode_interval == 32
    assert cfg.prefill_decode_min_interval == 2


def test_the_prefill_round_cap_reaches_the_scheduler():
    args = prepare_server_args(
        [
            "--model",
            "x",
            "--max-num-seqs",
            "8",
            "--prefill-decode-interval",
            "64",
            "--max-consecutive-prefill-rounds",
            "2",
        ]
    )
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=5, max_retracted=8)
    )
    assert cfg.prefill_decode_interval == 64
    assert cfg.max_consecutive_prefill_rounds == 2


def test_the_prefill_interval_min_decoding_defaults_to_always_owed():
    args = prepare_server_args(
        ["--model", "x", "--max-num-seqs", "8", "--prefill-decode-interval", "4"]
    )
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=5, max_retracted=8)
    )
    assert cfg.prefill_interval_min_decoding == 0


def test_the_prefill_interval_min_decoding_reaches_the_scheduler():
    args = prepare_server_args(
        [
            "--model",
            "x",
            "--max-num-seqs",
            "8",
            "--prefill-decode-interval",
            "128",
            "--max-consecutive-prefill-rounds",
            "1",
            "--prefill-interval-min-decoding",
            "6",
        ]
    )
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=5, max_retracted=8)
    )
    assert cfg.prefill_interval_min_decoding == 6
    assert cfg.max_consecutive_prefill_rounds == 1


@pytest.mark.parametrize(
    "flags,error",
    [
        (["--prefill-decode-interval", "-1"], "must be non-negative"),
        (["--max-consecutive-prefill-rounds", "2"], "needs --prefill-decode-interval"),
        (
            [
                "--prefill-decode-interval",
                "64",
                "--max-consecutive-prefill-rounds",
                "-1",
            ],
            "--max-consecutive-prefill-rounds must be non-negative",
        ),
        (
            ["--prefill-decode-interval", "64", "--disaggregation-mode", "prefill"],
            "needs --disaggregation-mode null",
        ),
        (
            ["--prefill-decode-interval", "64", "--disaggregation-mode", "decode"],
            "needs --disaggregation-mode null",
        ),
        (["--prefill-decode-min-interval", "-1"], "must be non-negative"),
        (
            ["--prefill-decode-min-interval", "2", "--disaggregation-mode", "decode"],
            "needs --disaggregation-mode null",
        ),
        (
            [
                "--prefill-decode-min-interval",
                "2",
                "--prefill-attempt-interval",
                "4",
                "--prefill-any-attempt-interval",
                "64",
            ],
            "--prefill-decode-min-interval cannot be combined",
        ),
        (
            [
                "--prefill-decode-interval",
                "64",
                "--max-consecutive-prefill-rounds",
                "1",
                "--prefill-interval-min-decoding",
                "-1",
            ],
            "--prefill-interval-min-decoding must be non-negative",
        ),
        (
            ["--prefill-decode-interval", "64", "--prefill-interval-min-decoding", "8"],
            "--prefill-interval-min-decoding needs --max-consecutive-prefill-rounds",
        ),
        (
            [
                "--prefill-decode-min-interval",
                "2",
                "--prefill-interval-min-decoding",
                "8",
            ],
            "--prefill-interval-min-decoding needs --max-consecutive-prefill-rounds",
        ),
    ],
)
def test_server_args_refuse_a_prefill_decode_interval_it_cannot_honor(flags, error):
    with pytest.raises(ValueError, match=error):
        prepare_server_args(["--model", "x", "--max-num-seqs", "8", *flags])


@pytest.mark.parametrize(
    "flags,gate,interval",
    [
        ([], None, 0),
        (["--prefill-decode-interval", "64"], None, 64),
        (
            ["--prefill-attempt-interval", "4", "--prefill-any-attempt-interval", "64"],
            (4, 64, False),
            0,
        ),
        (
            [
                "--prefill-attempt-interval",
                "4",
                "--prefill-any-attempt-interval",
                "64",
                "--prefill-single-round",
            ],
            (4, 64, True),
            0,
        ),
    ],
)
def test_prefill_delay_policies_can_be_selected_independently(flags, gate, interval):
    args = prepare_server_args(["--model", "x", "--max-num-seqs", "8", *flags])
    assert args.prefill_delay == gate
    assert args.prefill_decode_interval == interval


@pytest.mark.parametrize("attempt,any_attempt", [(4, None), (None, 64)])
def test_prefill_delay_rejects_an_incomplete_pair_after_configuration_changes(
    attempt, any_attempt
):
    args = ServerArgs(model="x", max_num_seqs=8)
    args.prefill_attempt_interval = attempt
    args.prefill_any_attempt_interval = any_attempt
    with pytest.raises(ValueError, match="must be set together"):
        _ = args.prefill_delay


@pytest.mark.parametrize("attempt,any_attempt", [(4, None), (None, 64)])
def test_prefill_delay_rejects_an_incomplete_pair_at_construction(attempt, any_attempt):
    with pytest.raises(ValueError, match="must be set together"):
        ServerArgs(
            model="x",
            max_num_seqs=8,
            prefill_attempt_interval=attempt,
            prefill_any_attempt_interval=any_attempt,
        )


def test_prefill_single_round_requires_the_gate():
    with pytest.raises(
        ValueError, match="--prefill-single-round requires --prefill-attempt-interval"
    ):
        prepare_server_args(
            ["--model", "x", "--max-num-seqs", "8", "--prefill-single-round"]
        )


def test_prefill_single_round_is_rejected_without_the_gate_after_changes():
    args = ServerArgs(model="x", max_num_seqs=8)
    args.prefill_single_round = True
    with pytest.raises(ValueError, match="--prefill-single-round requires"):
        _ = args.prefill_delay


@pytest.mark.parametrize("mixed", [False, True])
def test_prefill_delay_refuses_a_conflicting_local_interval(mixed):
    flags = [
        "--model",
        "x",
        "--max-num-seqs",
        "8",
        "--prefill-decode-interval",
        "64",
        "--prefill-attempt-interval",
        "4",
        "--prefill-any-attempt-interval",
        "64",
    ]
    if mixed:
        flags.append("--enable-mixed-batch")
    with pytest.raises(
        ValueError, match="--prefill-decode-interval cannot be combined"
    ):
        prepare_server_args(flags)


@pytest.mark.parametrize("tokens,pages", [(None, 0), (1, 1), (16, 1), (17, 2)])
def test_prefill_kv_budget_is_translated_to_scheduler_pages(tokens, pages):
    flags = [] if tokens is None else ["--chunk-prefill-kv-size", str(tokens)]
    args = prepare_server_args(["--model", "x", "--max-num-seqs", "8", *flags])
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=5, max_retracted=8)
    )
    assert cfg.max_kv_page_num == pages


@pytest.mark.parametrize("tokens", [0, -1])
def test_prefill_kv_budget_must_be_positive_when_supplied(tokens):
    with pytest.raises(ValueError, match="chunk-prefill-kv-size"):
        ServerArgs(model="x", max_num_seqs=8, chunk_prefill_kv_size=tokens)


def test_an_engine_with_l3_passes_its_prefetch_threshold():
    args = ServerArgs(model="x", max_num_seqs=8, kvstore_storage_backend="memory")
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=5, max_retracted=8)
    )
    assert cfg.enable_l3_storage is True
    assert cfg.storage_config is not None


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_pd_roles_configure_their_pools_as_resolved(role):
    # The prefill role resolves to no pool, no forced retraction and early
    # admission; the decode role keeps both and has no admission policy.
    args = ServerArgs(
        model="x",
        max_num_seqs=8,
        disaggregation_mode=role,
        debug_force_retraction_interval=3,
        disaggregation_transfer_backend="mooncake",
    )
    pool = (1, 0) if role == "prefill" else (5, 8)
    cfg = _config(
        args,
        _specs(num_host_pages=0, num_snapshot_pages=pool[0], max_retracted=pool[1]),
    )
    assert (cfg.num_snapshot_pages, cfg.max_retracted_requests) == pool
    assert cfg.debug_force_retraction_interval == (0 if role == "prefill" else 3)
    assert cfg.decode_allocation_policy == (
        ts.SchedulerConfig.DecodeAllocationPolicy.Early if role == "prefill" else None
    )


def test_deferred_allocation_reaches_the_prefill_scheduler():
    args = ServerArgs(
        model="x",
        disaggregation_mode="prefill",
        disaggregation_decode_allocation_policy="deferred",
        disaggregation_layerwise_interval=0,
    )
    cfg = _config(args, _specs(num_host_pages=0, num_snapshot_pages=1, max_retracted=0))
    assert (
        cfg.decode_allocation_policy
        == ts.SchedulerConfig.DecodeAllocationPolicy.Deferred
    )


@pytest.mark.parametrize(
    "flags, enabled",
    [([], False), (["--enable-state-checkpoint-in-forward"], True)],
)
def test_the_in_forward_state_checkpoint_is_off_unless_the_flag_is_given(
    flags, enabled
):
    args = prepare_server_args(["--model", "x", "--max-num-seqs", "8", *flags])
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=5, max_retracted=8)
    )
    assert cfg.state_checkpoint_in_forward is enabled


@pytest.mark.parametrize(
    "flags, requests",
    [
        ([], None),
        (["--checkpoint-retention-requests", "0"], 0),
        (["--checkpoint-retention-requests", "300"], 300),
    ],
)
def test_checkpoint_retention_is_passed_only_when_given(flags, requests):
    # Unset keeps the scheduler's default, 16 times the rank's batch size.
    args = prepare_server_args(["--model", "x", "--max-num-seqs", "8", *flags])
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=5, max_retracted=8)
    )
    assert cfg.checkpoint_retention_requests == requests


@pytest.mark.parametrize(
    "flags, leaf_distance",
    [([], 0), (["--checkpoint-retention-leaf-distance", "1"], 1)],
)
def test_checkpoint_retention_leaf_distance_is_passed_when_given(flags, leaf_distance):
    args = prepare_server_args(["--model", "x", "--max-num-seqs", "8", *flags])
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=5, max_retracted=8)
    )
    assert cfg.checkpoint_retention_leaf_distance == leaf_distance


@pytest.mark.parametrize(
    "flags, enabled",
    [([], False), (["--enable-state-checkpoint-in-forward"], True)],
)
def test_a_prefill_server_drops_short_prompt_ends_with_in_forward_checkpoints(
    flags, enabled
):
    args = prepare_server_args(
        [
            "--model",
            "x",
            "--max-num-seqs",
            "8",
            "--disaggregation-mode",
            "prefill",
            "--disaggregation-transfer-backend",
            "mooncake",
            *flags,
        ]
    )
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=1, max_retracted=0)
    )
    assert cfg.state_checkpoint_in_forward is enabled
    assert cfg.drop_short_prompt_end_checkpoints is enabled


def test_a_fused_server_keeps_short_prompt_ends():
    # The drop is a prefill-server policy: fused serving keeps its short
    # prompt ends with in-forward checkpoints on.
    args = ServerArgs(
        model="x", max_num_seqs=8, enable_state_checkpoint_in_forward=True
    )
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=5, max_retracted=8)
    )
    assert cfg.state_checkpoint_in_forward
    assert not cfg.drop_short_prompt_end_checkpoints


@pytest.mark.parametrize("role, pool", [("decode", (5, 8)), ("encode", (1, 0))])
def test_decode_and_encode_servers_drop_no_short_prompt_end(role, pool):
    # A PD launcher may pass the prefill flags to every role; the scheduler
    # refuses the drop outside the P role, so these servers never set it.
    args = ServerArgs(
        model="x",
        max_num_seqs=8,
        disaggregation_mode=role,
        disaggregation_transfer_backend="mooncake",
        enable_state_checkpoint_in_forward=True,
    )
    cfg = _config(
        args,
        _specs(num_host_pages=17, num_snapshot_pages=pool[0], max_retracted=pool[1]),
    )
    assert not cfg.drop_short_prompt_end_checkpoints


def test_the_in_forward_state_checkpoint_is_refused_without_prefix_caching():
    # Its checkpoint is only reachable through a prefix hit.
    with pytest.raises(ValueError, match="requires prefix caching"):
        ServerArgs(
            model="x",
            max_num_seqs=8,
            disable_kvstore=True,
            enable_prefix_caching=False,
            enable_state_checkpoint_in_forward=True,
        )


@pytest.mark.parametrize(
    "flags, enabled",
    [([], False), (["--enable-state-checkpoint-in-forward"], True)],
)
def test_superseded_checkpoint_demotion_comes_with_in_forward_checkpoints(
    flags, enabled
):
    # Only in-forward checkpoints are ever demoted.
    args = prepare_server_args(["--model", "x", "--max-num-seqs", "8", *flags])
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=5, max_retracted=8)
    )
    assert cfg.demote_superseded_state_checkpoints is enabled


def test_a_decode_server_demotes_no_checkpoint():
    # A decode server computes no prompt and writes no in-forward checkpoint,
    # so a PD launcher may pass the flag to both roles.
    args = ServerArgs(
        model="x",
        max_num_seqs=8,
        disaggregation_mode="decode",
        disaggregation_transfer_backend="mooncake",
        disable_kvstore=True,
        enable_state_checkpoint_in_forward=True,
    )
    cfg = _config(args, _specs(num_host_pages=0, num_snapshot_pages=5, max_retracted=8))
    assert not cfg.state_checkpoint_in_forward
    assert not cfg.demote_superseded_state_checkpoints


def test_gds_keeps_production_and_filters_without_superseded_hints():
    args = ServerArgs(
        model="x",
        max_num_seqs=8,
        disaggregation_mode="prefill",
        disaggregation_transfer_backend="mooncake",
        enable_state_checkpoint_in_forward=True,
        prefix_cache_evict_policy="gds",
        prefix_cache_gds_prefill_cost=[1, 0],
        prefix_cache_gds_disk_read_cost=None,
    )
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=1, max_retracted=0)
    )
    assert cfg.state_checkpoint_in_forward
    assert cfg.drop_short_prompt_end_checkpoints
    assert not cfg.demote_superseded_state_checkpoints


@pytest.mark.parametrize(
    "flags, policy, pool",
    [
        ([], ts.SchedulerConfig.HostWritePolicy.WriteThrough, (5, 8)),
        (
            [
                "--disaggregation-mode",
                "prefill",
                "--kvstore-write-policy",
                "write_back",
            ],
            ts.SchedulerConfig.HostWritePolicy.WriteBack,
            (1, 0),
        ),
        (
            [
                "--disaggregation-mode",
                "prefill",
                "--kvstore-write-policy",
                "write_back",
                "--attn-tp-size",
                "2",
            ],
            ts.SchedulerConfig.HostWritePolicy.WriteBack,
            (1, 0),
        ),
        (
            [
                "--disaggregation-mode",
                "prefill",
                "--kvstore-write-policy",
                "write_back",
                "--attn-tp-size",
                "2",
                "--kv-parallel-size",
                "2",
            ],
            ts.SchedulerConfig.HostWritePolicy.WriteBack,
            (1, 0),
        ),
        (
            [
                "--disaggregation-mode",
                "prefill",
                "--kvstore-write-policy",
                "write_back",
                "--attn-tp-size",
                "4",
                "--kv-parallel-size",
                "2",
            ],
            ts.SchedulerConfig.HostWritePolicy.WriteBack,
            (1, 0),
        ),
        (
            ["--kvstore-write-policy", "write_back"],
            ts.SchedulerConfig.HostWritePolicy.WriteBack,
            (5, 8),
        ),
        (
            ["--kvstore-write-policy", "write_back", "--attn-tp-size", "2"],
            ts.SchedulerConfig.HostWritePolicy.WriteBack,
            (5, 8),
        ),
        (
            [
                "--kvstore-write-policy",
                "write_back",
                "--attn-tp-size",
                "8",
                "--kv-parallel-size",
                "8",
                "--decode-context-parallel-size",
                "8",
            ],
            ts.SchedulerConfig.HostWritePolicy.WriteBack,
            (5, 8),
        ),
        (
            [
                "--kvstore-write-policy",
                "write_back",
                "--attn-tp-size",
                "8",
                "--kv-parallel-size",
                "4",
                "--decode-context-parallel-size",
                "4",
            ],
            ts.SchedulerConfig.HostWritePolicy.WriteBack,
            (5, 8),
        ),
        (
            [
                "--disaggregation-mode",
                "decode",
                "--kvstore-write-policy",
                "write_back",
            ],
            ts.SchedulerConfig.HostWritePolicy.WriteBack,
            (5, 8),
        ),
        (
            [
                "--disaggregation-mode",
                "decode",
                "--kvstore-write-policy",
                "write_back",
                "--attn-tp-size",
                "8",
                "--kv-parallel-size",
                "8",
                "--decode-context-parallel-size",
                "8",
            ],
            ts.SchedulerConfig.HostWritePolicy.WriteBack,
            (5, 8),
        ),
    ],
    ids=[
        "default",
        "prefill_write_back",
        "prefill_write_back_attention_tp",
        "prefill_write_back_kvp",
        "prefill_write_back_tp_wider_than_kvp",
        "fused_write_back",
        "fused_write_back_attention_tp",
        "fused_write_back_dcp",
        "fused_write_back_tp_wider_than_dcp",
        "decode_write_back",
        "decode_write_back_dcp",
    ],
)
def test_the_host_write_policy_follows_the_flag(flags, policy, pool):
    args = prepare_server_args(["--model", "x", "--max-num-seqs", "8", *flags])
    cfg = _config(
        args,
        _specs(num_host_pages=17, num_snapshot_pages=pool[0], max_retracted=pool[1]),
    )
    assert cfg.host_write_policy == policy


@pytest.mark.parametrize(
    "flags, refused",
    [
        (
            ["--disaggregation-mode", "prefill", "--disable-kvstore"],
            "--disable-kvstore (no Host L2)",
        ),
        # An encode engine runs without the KVStore.
        (["--disaggregation-mode", "encode"], "--disable-kvstore (no Host L2)"),
        (
            ["--disaggregation-mode", "prefill", "--kvstore-storage-backend", "memory"],
            "--kvstore-storage-backend",
        ),
        (
            [
                "--disaggregation-mode",
                "prefill",
                "--attn-tp-size",
                "2",
                "--kv-parallel-size",
                "2",
                "--query-context-parallel-size",
                "2",
                "--attention-backend",
                "dsa",
            ],
            "--query-context-parallel-size > 1",
        ),
        (
            ["--disaggregation-mode", "prefill", "--pipeline-parallel-size", "2"],
            "--pipeline-parallel-size > 1",
        ),
        (["--pipeline-parallel-size", "2"], "--pipeline-parallel-size > 1"),
    ],
    ids=["no_host", "encode", "l3", "qcp", "pp", "fused_pp"],
)
def test_write_back_is_refused_without_its_prerequisites(flags, refused, monkeypatch):
    # The scheduler writes back on every role; the runtime with
    # Host L2 and no L3, on one pipeline stage, and not yet under a query
    # shard. Attention TP and KV parallelism are accepted (above). Each case
    # breaks one prerequisite, which the write_back check names. The debug
    # switch that runs a pipeline on the fused role does not let write_back
    # through.
    monkeypatch.setenv("TS_PP_DEBUG_ALLOW_NON_PREFILL", "1")
    with pytest.raises(
        ValueError, match=re.escape(f"write_back does not support {refused}")
    ):
        prepare_server_args(
            [
                "--model",
                "x",
                "--max-num-seqs",
                "8",
                "--kvstore-write-policy",
                "write_back",
                *flags,
            ]
        )


@pytest.mark.parametrize(
    "flags, refused",
    [
        (
            ["--attn-tp-size", "8", "--kv-parallel-size", "8"],
            "--kv-parallel-size > 1 on --disaggregation-mode null requires "
            "--decode-context-parallel-size 8",
        ),
        (
            [
                "--disaggregation-mode",
                "prefill",
                "--attn-tp-size",
                "8",
                "--kv-parallel-size",
                "8",
                "--decode-context-parallel-size",
                "8",
            ],
            "--decode-context-parallel-size > 1 requires --disaggregation-mode "
            "null or decode",
        ),
    ],
    ids=["fused_kvp_without_dcp", "prefill_dcp"],
)
def test_write_back_leaves_the_context_parallel_rules_as_they_are(flags, refused):
    # A fused engine writes back over sharded pages only as the DCP engine
    # the context-parallel rules make of it, and a prefill engine takes no
    # DCP: write_back opens none of those layouts.
    with pytest.raises(ValueError, match=re.escape(refused)):
        prepare_server_args(
            [
                "--model",
                "x",
                "--max-num-seqs",
                "8",
                "--kvstore-write-policy",
                "write_back",
                *flags,
            ]
        )


def test_write_back_beside_a_sliding_window_group_starts():
    # The server arguments cannot see the model's cache groups; the scheduler
    # built from the device side's groups takes a sliding-window one under
    # either policy.
    layer_types = ("full_attention", "sliding_attention")
    group_specs = specs_for_layers(
        layer_types=layer_types,
        group_ids=make_layer_group_ids(
            layer_num=2, layer_types=layer_types, sliding_window_tokens=32
        ),
        sliding_window_tokens=32,
        prefix_granularity=16,
        pd_disaggregation_enabled=True,
    )
    specs = _specs(num_host_pages=17, num_snapshot_pages=1, max_retracted=0)
    specs.cache_groups = [
        cache_group_config(spec, total_pages=64, cache_blocks_per_lcm_block=1)
        for spec in group_specs
    ]
    specs.host_group_packing = (1, 1)

    def config(policy: str):
        args = prepare_server_args(
            [
                "--model",
                "x",
                "--max-num-seqs",
                "8",
                "--disaggregation-mode",
                "prefill",
                "--kvstore-write-policy",
                policy,
            ]
        )
        return _config(args, specs)

    ts.Scheduler(config("write_through"))
    ts.Scheduler(config("write_back"))


@pytest.mark.parametrize(
    "role_flags, pool",
    [
        (["--disaggregation-mode", "prefill"], (1, 0)),
        (["--decode-context-parallel-size", "2"], (5, 8)),
    ],
    ids=["prefill", "fused"],
)
def test_a_kv_parallel_engine_writes_back_its_sharded_group(role_flags, pool):
    # A KV-parallel prefill or fused engine (the fused one decoding the
    # sharded pages with DCP and retracting into a snapshot pool) shards its
    # full-attention group over the KVP ranks, as the Kimi K3 recipe does;
    # the scheduler built from it takes write-back as it takes write-through.
    layer_types = ("full_attention",)
    (full,) = specs_for_layers(
        layer_types=layer_types,
        group_ids=make_layer_group_ids(layer_num=1, layer_types=layer_types),
        prefix_granularity=16,
        pd_disaggregation_enabled="prefill" in role_flags,
    )
    specs = _specs(num_host_pages=17, num_snapshot_pages=pool[0], max_retracted=pool[1])
    specs.cache_groups = [
        cache_group_config(
            dataclasses.replace(full, shard_count=2),
            total_pages=1 + 63 * 2,
            cache_blocks_per_lcm_block=2,
        )
    ]
    specs.host_group_packing = (2,)
    policies = ts.SchedulerConfig.HostWritePolicy
    for flag, policy in (
        ("write_back", policies.WriteBack),
        ("write_through", policies.WriteThrough),
    ):
        args = prepare_server_args(
            [
                "--model",
                "x",
                "--max-num-seqs",
                "8",
                *role_flags,
                "--attn-tp-size",
                "2",
                "--kv-parallel-size",
                "2",
                "--kvstore-write-policy",
                flag,
            ]
        )
        cfg = _config(args, specs)
        assert cfg.host_write_policy == policy
        assert cfg.cache_groups[0].shard_count == 2
        ts.Scheduler(cfg)


@pytest.mark.parametrize(
    "world, attn_tp, attn_dp, kvp",
    [(8, 8, 1, 8), (8, 8, 1, 4), (16, 8, 2, 8), (8, 8, 1, 1), (4, 2, 2, 2)],
)
def test_every_kv_group_lies_in_its_attention_tp_group(world, attn_tp, attn_dp, kvp):
    # A segment written back publishes once every rank of the replica holds
    # its ACK, and without a pipeline rust_host.py passes the attention TP
    # group as ``replica_ranks`` (this checks the Mapping, not that wiring).
    # The ranks that own a page between them, its KVP group, must all be in
    # that group, or the segment could publish before an owner copied its
    # rows.
    for rank in range(world):
        mapping = Mapping(
            rank=rank,
            world_size=world,
            attn_tp_size=attn_tp,
            attn_dp_size=attn_dp,
            attn_kvp_size=kvp,
        )
        assert len(mapping.attn.kvp_group) == kvp
        assert set(mapping.attn.kvp_group) <= set(mapping.attn.tp_group)


@pytest.mark.parametrize("enabled", [False, True])
def test_host_tail_checkpoint_eviction_starts_hybrid_scheduler(enabled):
    flags = ["--kvstore-evict-tail-checkpoints-first"] if enabled else []
    args = prepare_server_args(
        ["--model", "x", "--kvstore-write-policy", "write_back", *flags]
    )
    specs = _specs(num_host_pages=17, num_snapshot_pages=1, max_retracted=0)
    specs.cache_groups = [
        ts.CacheGroupConfig("full", 16, 64, ts.AttnKind.Full),
        ts.CacheGroupConfig("state", 0, 64, ts.AttnKind.State),
    ]
    specs.host_group_packing = (1, 1)
    cfg = _config(args, specs)
    assert cfg.evict_host_tail_checkpoints_first is enabled
    ts.Scheduler(cfg)


def test_huffman_option_is_opt_in_and_requires_local_kernel_write_back():
    base = ["--model", "x", "--kvstore-write-policy", "write_back"]
    value = '{"packing":3,"table_path":"table.npz"}'
    option = ["--kvstore-huffman-config", value]
    assert prepare_server_args(base).kvstore_huffman_config is None
    assert prepare_server_args([*base, *option]).kvstore_huffman_config == value
    for invalid in (
        ["--model", "x"],
        [*base, "--kvstore-io-backend", "direct"],
        [*base, "--attn-tp-size", "2"],
    ):
        with pytest.raises(ValueError, match="--kvstore-huffman-config"):
            prepare_server_args([*invalid, *option])
    with pytest.raises(ValueError, match="--kvstore-huffman-config"):
        prepare_server_args([*base, "--kvstore-huffman-config", "{}"])


@pytest.mark.parametrize("watermark, fraction", [(None, None), (0.95, 0.5), (0.8, 1.0)])
def test_device_eviction_watermark_reaches_scheduler(watermark, fraction):
    flags = ["--model", "x", "--disable-kvstore"]
    if watermark is not None:
        flags.extend(["--kv-cache-proactive-eviction-watermark", str(watermark)])
    if fraction is not None:
        flags.extend(["--kv-cache-proactive-eviction-fraction", str(fraction)])
    args = prepare_server_args(flags)
    specs = _specs(num_host_pages=0, num_snapshot_pages=1, max_retracted=0)
    specs.cache_groups = [ts.CacheGroupConfig("full", 16, 64, ts.AttnKind.Full)]
    cfg = _config(args, specs)
    assert cfg.kv_cache_proactive_eviction_watermark == watermark
    assert cfg.kv_cache_proactive_eviction_fraction == fraction
    ts.Scheduler(cfg)


@pytest.mark.parametrize(
    "flag, value",
    [
        ("--kv-cache-proactive-eviction-watermark", "0.95"),
        ("--kv-cache-proactive-eviction-fraction", "0.5"),
    ],
)
def test_device_eviction_rejects_an_incomplete_pair(flag, value):
    with pytest.raises(ValueError, match="must be set together"):
        prepare_server_args(["--model", "x", flag, value])


@pytest.mark.parametrize(
    "flags", [["--disable-prefix-caching"], ["--disaggregation-mode", "encode"]]
)
def test_device_eviction_requires_prefix_caching(flags):
    with pytest.raises(ValueError, match="proactive eviction requires prefix caching"):
        prepare_server_args(
            [
                "--model",
                "x",
                "--disable-kvstore",
                "--kv-cache-proactive-eviction-watermark",
                "0.95",
                "--kv-cache-proactive-eviction-fraction",
                "0.5",
                *flags,
            ]
        )


@pytest.mark.parametrize(
    "watermark, fraction, field",
    [
        (0.0, 0.5, "watermark"),
        (1.0, 0.5, "watermark"),
        (float("nan"), 0.5, "watermark"),
        (0.95, 0.0, "fraction"),
        (0.95, 1.1, "fraction"),
        (0.95, float("inf"), "fraction"),
    ],
)
def test_rejects_invalid_device_eviction_parameters(watermark, fraction, field):
    with pytest.raises(ValueError, match=f"kv-cache-proactive-eviction-{field}"):
        ServerArgs(
            model="x",
            kv_cache_proactive_eviction_watermark=watermark,
            kv_cache_proactive_eviction_fraction=fraction,
        )


def test_an_unknown_host_write_policy_is_refused():
    # The command line offers the two policies; the dataclass checks the same.
    with pytest.raises(ValueError, match="--kvstore-write-policy must be one of"):
        ServerArgs(model="x", max_num_seqs=8, kvstore_write_policy="write_around")


_HOLD = ["--kvstore-store-hold-max-plans", "32", "--kvstore-store-hold-max-blocks"]
_HOLD_OFF = [
    "--kvstore-store-hold-max-plans",
    "0",
    "--kvstore-store-hold-max-blocks",
    "0",
]


@pytest.mark.parametrize(
    "flags, caps",
    [
        ([], (0, 0)),
        ([*_HOLD, "2048"], (32, 2048)),
        (["--disaggregation-mode", "prefill"], (0, 0)),
        (["--disaggregation-mode", "decode"], (None, None)),
        (["--kvstore-write-policy", "write_back"], (None, None)),
        (["--disable-kvstore"], (None, None)),
        (["--disaggregation-mode", "decode", *_HOLD_OFF], (None, None)),
    ],
    ids=["default", "fused", "prefill", "decode", "write_back", "no_host", "decode_0"],
)
def test_the_host_store_hold_follows_its_flags(flags, caps):
    # Write-through streaming to the local Host L2 states the hold, 0 and 0
    # (no hold) when the flags are not given. Elsewhere the caps stay unset,
    # even when given as 0 and 0: SchedulerConfig.Validate accepts unset or
    # 0 and 0 there and refuses positive caps.
    args = prepare_server_args(["--model", "x", "--max-num-seqs", "8", *flags])
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=5, max_retracted=8)
    )
    assert (cfg.host_store_hold_max_plans, cfg.host_store_hold_max_blocks) == caps


@pytest.mark.parametrize(
    "flags, message",
    [
        (
            ["--disaggregation-mode", "decode", *_HOLD, "2048"],
            "apply only to --kvstore-write-policy write_through",
        ),
        (
            ["--kvstore-write-policy", "write_back", *_HOLD, "2048"],
            "apply only to --kvstore-write-policy write_through",
        ),
        (
            ["--disaggregation-mode", "prefill", *_HOLD, "2048"],
            "on a fused server",
        ),
        (["--disable-kvstore", *_HOLD, "2048"], "apply only to"),
        (["--kvstore-store-hold-max-plans", "32"], "must be given together"),
        ([*_HOLD, "0"], r"both be 0 \(no hold\) or both positive"),
        ([*_HOLD, "-1"], "must not be negative"),
        (
            [
                "--kvstore-store-hold-max-plans",
                "-1",
                "--kvstore-store-hold-max-blocks",
                "0",
            ],
            "must not be negative",
        ),
        (
            ["--disaggregation-mode", "decode", *_HOLD, "0"],
            r"both be 0 \(no hold\) or both positive",
        ),
    ],
    ids=[
        "decode",
        "write_back",
        "prefill",
        "no_host",
        "plans_alone",
        "one_zero",
        "negative",
        "negative_plans_zero_blocks",
        "decode_one_zero",
    ],
)
def test_the_host_store_hold_is_refused_where_it_cannot_apply(flags, message):
    with pytest.raises(ValueError, match=message):
        prepare_server_args(["--model", "x", "--max-num-seqs", "8", *flags])


class _ConfigWithoutHold:
    """Stands in for an older engine wheel's SchedulerConfig, which has no
    hold fields and, like a nanobind class, refuses new attributes."""

    __slots__ = ()


@pytest.mark.parametrize("caps", [(None, None), (0, 0)], ids=["unset", "off"])
def test_a_binding_without_the_hold_runs_without_one(caps):
    # A default write-through server passes 0 and 0; an older engine holds
    # nothing, so it starts without setting fields it does not have.
    scheduler_utils.set_store_hold_caps(
        _ConfigWithoutHold(), *caps, binding_holds=False
    )


def test_a_binding_without_the_hold_refuses_positive_caps():
    with pytest.raises(ValueError, match="has no Host store hold"):
        scheduler_utils.set_store_hold_caps(
            _ConfigWithoutHold(), 32, 2048, binding_holds=False
        )


def test_a_decode_server_takes_the_in_forward_state_checkpoint_flag_as_a_no_op():
    # A decode server computes no prompt, so a PD launcher may pass the flag
    # to both roles while disabling prefix caching only on decode; neither
    # its scheduler nor its executor (whose prefill kernels a decode node may
    # lack) turns the checkpoint on.
    args = ServerArgs(
        model="x",
        max_num_seqs=8,
        disaggregation_mode="decode",
        disaggregation_transfer_backend="mooncake",
        disable_kvstore=True,
        enable_prefix_caching=False,
        enable_state_checkpoint_in_forward=True,
    )
    assert not args.writes_state_checkpoints_in_forward
    cfg = _config(args, _specs(num_host_pages=0, num_snapshot_pages=5, max_retracted=8))
    assert not cfg.state_checkpoint_in_forward


def test_the_prefill_chunk_yield_is_off_by_default():
    args = prepare_server_args(["--model", "x", "--max-num-seqs", "8"])
    assert args.prefill_chunk_yield_tokens == 0
    assert args.scheduler_prefill_chunk_yield_tokens == 0
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=5, max_retracted=8)
    )
    assert cfg.prefill_chunk_yield_tokens == 0


@pytest.mark.parametrize("tokens", [1024, 4096])
def test_the_prefill_chunk_yield_reaches_a_prefill_servers_scheduler(tokens):
    # Up to half of the chunk budget.
    args = prepare_server_args(
        [
            "--model",
            "x",
            "--max-num-seqs",
            "8",
            "--disaggregation-mode",
            "prefill",
            "--chunked-prefill-size",
            "8192",
            "--prefill-chunk-yield-tokens",
            str(tokens),
        ]
    )
    assert args.scheduler_prefill_chunk_yield_tokens == tokens
    cfg = _config(
        args, _specs(num_host_pages=17, num_snapshot_pages=1, max_retracted=0)
    )
    assert cfg.prefill_chunk_yield_tokens == tokens
    assert (
        cfg.prefill_chunk_yield_max_rounds
        == ts.SchedulerConfig().prefill_chunk_yield_max_rounds
    )


@pytest.mark.parametrize("role", ["null", "prefill"])
def test_bounded_prefill_chunk_yield_reaches_the_scheduler(role):
    args = prepare_server_args(
        [
            "--model",
            "x",
            "--max-num-seqs",
            "8",
            "--disaggregation-mode",
            role,
            "--chunked-prefill-size",
            "8192",
            "--prefill-chunk-yield-tokens",
            "4096",
            "--prefill-chunk-yield-max-rounds",
            "4",
        ]
    )
    specs = (
        _specs(num_host_pages=17, num_snapshot_pages=1, max_retracted=0)
        if role == "prefill"
        else _specs(num_host_pages=17, num_snapshot_pages=5, max_retracted=8)
    )
    cfg = _config(args, specs)
    assert cfg.prefill_chunk_yield_tokens == 4096
    assert cfg.prefill_chunk_yield_max_rounds == 4


@pytest.mark.parametrize(
    "flags,ids,lengths",
    [
        ([], ["long"], [64]),
        (
            [
                "--prefill-chunk-yield-tokens",
                "16",
                "--prefill-chunk-yield-max-rounds",
                "1",
            ],
            ["short", "long"],
            [16, 48],
        ),
    ],
)
def test_fused_chunk_yield_controls_the_next_resident_chunk(flags, ids, lengths):
    args = prepare_server_args(
        [
            "--model",
            "x",
            "--max-num-seqs",
            "8",
            "--chunked-prefill-size",
            "64",
            "--enable-short-prefill-first",
            "--short-prefill-aging",
            "none",
            *flags,
        ]
    )
    cfg = _config(args, _specs(num_host_pages=0, num_snapshot_pages=1, max_retracted=0))
    cfg.cache_groups = [
        ts.CacheGroupConfig(
            group_id="full",
            block_granularity=16,
            total_pages=64,
            attn_kind=ts.AttnKind.Full,
            transfer_policy=ts.CacheTransferPolicy.FullSuffix,
        )
    ]
    scheduler = ts.Scheduler(cfg)
    long = ts.RequestSpec()
    long.request_id, long.tokens, long.max_new_tokens = "long", list(range(192)), 8
    scheduler.submit_requests([long])
    assert scheduler.next_execution_plan().forward[0].input_lengths == [64]
    result = ts.ForwardEvent.ExtendResult()
    result.request_id, result.tokens = "long", []
    scheduler.advance(ts.ExecutionEvent().add_event(result))
    short = ts.RequestSpec()
    short.request_id, short.tokens, short.max_new_tokens = (
        "short",
        list(range(200, 216)),
        8,
    )
    scheduler.submit_requests([short])
    batch = scheduler.next_execution_plan().forward[0]
    assert batch.request_ids == ids
    assert batch.input_lengths == lengths


@pytest.mark.parametrize("rounds", [None, 4])
def test_a_decode_server_takes_the_prefill_chunk_yield_as_a_no_op(rounds):
    # A decode server computes no prompt, so a PD launcher may pass the flag
    # to both roles.
    args = ServerArgs(
        model="x",
        max_num_seqs=8,
        disaggregation_mode="decode",
        disaggregation_transfer_backend="mooncake",
        disable_kvstore=True,
        prefill_chunk_yield_tokens=4096,
        prefill_chunk_yield_max_rounds=rounds,
    )
    assert args.scheduler_prefill_chunk_yield_tokens == 0
    cfg = _config(args, _specs(num_host_pages=0, num_snapshot_pages=5, max_retracted=8))
    assert cfg.prefill_chunk_yield_tokens == 0
    assert (
        cfg.prefill_chunk_yield_max_rounds
        == ts.SchedulerConfig().prefill_chunk_yield_max_rounds
    )


@pytest.mark.parametrize(
    "flags, match",
    [
        (
            [
                "--disaggregation-mode",
                "encode",
                "--prefill-chunk-yield-tokens",
                "1024",
                "--prefill-chunk-yield-max-rounds",
                "4",
            ],
            "encode",
        ),
        (["--prefill-chunk-yield-tokens", "1024"], "requires.*max-rounds"),
        (["--prefill-chunk-yield-max-rounds", "4"], "requires.*yield-tokens"),
        (
            [
                "--prefill-chunk-yield-tokens",
                "1024",
                "--prefill-chunk-yield-max-rounds",
                "0",
            ],
            "positive",
        ),
        (
            [
                "--prefill-chunk-yield-tokens",
                "1024",
                "--prefill-chunk-yield-max-rounds",
                str(2**31 - 1),
            ],
            "finite",
        ),
        (
            [
                "--chunked-prefill-size",
                "8192",
                "--prefill-chunk-yield-tokens",
                "4097",
                "--prefill-chunk-yield-max-rounds",
                "4",
            ],
            "at most half",
        ),
        (
            [
                "--disaggregation-mode",
                "prefill",
                "--prefill-chunk-yield-tokens",
                "-1",
            ],
            "non-negative",
        ),
        (
            [
                "--disaggregation-mode",
                "prefill",
                "--chunked-prefill-size",
                "8192",
                "--prefill-chunk-yield-tokens",
                "4097",
            ],
            "at most half",
        ),
    ],
    ids=[
        "encode",
        "unbounded_fused",
        "no_tokens",
        "zero_rounds",
        "unbounded_sentinel",
        "above_half_fused",
        "negative",
        "above_half_prefill",
    ],
)
def test_the_prefill_chunk_yield_is_refused_where_it_cannot_run(flags, match):
    with pytest.raises(ValueError, match=match):
        prepare_server_args(["--model", "x", "--max-num-seqs", "8", *flags])


def test_make_config_sets_the_prefill_chunk_yield_only_when_on():
    fields = dict(
        prefix_cache_evict_policy="lru",
        prefix_cache_gds_prefill_cost=None,
        prefix_cache_gds_disk_block_costs=(),
        evict_host_tail_checkpoints_first=False,
        num_device_pages=32,
        max_scheduled_tokens=64,
        max_batch_size=8,
        max_resident_requests=8,
        prefix_granularity=2,
        num_host_pages=0,
        disable_l2_cache=True,
        enable_l3_storage=False,
        role="prefill",
        num_snapshot_pages=1,
        host_group_packing=(),
        max_retracted_requests=0,
        storage_config=None,
        num_disk_pages=0,
        disk_config=None,
        host_write_policy="write_through",
        host_store_hold_max_plans=None,
        host_store_hold_max_blocks=None,
        prefill_decode_interval=0,
        prefill_decode_min_interval=0,
        max_consecutive_prefill_rounds=0,
        prefill_interval_min_decoding=0,
    )
    assert make_config(**fields).prefill_chunk_yield_tokens == 0
    assert (
        make_config(**fields, prefill_chunk_yield_tokens=16).prefill_chunk_yield_tokens
        == 16
    )
    with pytest.raises(ValueError, match="non-negative"):
        make_config(**fields, prefill_chunk_yield_tokens=-1)
    with pytest.raises(ValueError, match="requires positive"):
        make_config(**fields, prefill_chunk_yield_max_rounds=4)
    with pytest.raises(ValueError, match="positive finite"):
        make_config(
            **fields,
            prefill_chunk_yield_tokens=16,
            prefill_chunk_yield_max_rounds=2**31 - 1,
        )


@pytest.mark.parametrize(
    ("mapping", "title"),
    [
        (Mapping(rank=0, world_size=1), "tokenspeed::scheduler_tp0"),
        (Mapping(rank=3, world_size=4, moe_ep_size=4), "tokenspeed::scheduler_tp3_ep3"),
        (Mapping(rank=5, world_size=8, pp_size=2), "tokenspeed::scheduler_tp1_pp1"),
        (
            Mapping(
                rank=6, world_size=8, attn_tp_size=2, attn_dp_size=4, moe_ep_size=8
            ),
            "tokenspeed::scheduler_tp0_ep6_dp3",
        ),
    ],
)
def test_a_rank_is_titled_by_its_parallel_ranks(mapping, title):
    # The attention TP rank always shows; another dimension only when it
    # has more than one rank.
    assert rank_process_title(mapping) == title


_TINY_LLAMA = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "num_hidden_layers": 1,
    "vocab_size": 128,
    "max_position_embeddings": 256,
}


def _cache_repo(cache, repo: str, refs: dict[str, int]) -> None:
    """Caches one snapshot per ref. Each snapshot's hidden size identifies it."""
    repo_dir = cache / f"models--{repo.replace('/', '--')}"
    (repo_dir / "refs").mkdir(parents=True)
    for index, (ref, hidden_size) in enumerate(refs.items()):
        commit = f"{index + 1}" * 40
        snapshot = repo_dir / "snapshots" / commit
        snapshot.mkdir(parents=True)
        config = dict(_TINY_LLAMA, hidden_size=hidden_size)
        (snapshot / "config.json").write_text(json.dumps(config))
        (repo_dir / "refs" / ref).write_text(commit)


@pytest.fixture
def offline_hub(tmp_path, monkeypatch):
    """An offline Hugging Face cache with a target and a separate draft repo.

    Only the target repo has the ref ``pinned``. Repo names are unique per
    test because loaded configs are cached.
    """
    repo = tmp_path.name
    target, draft = f"org/{repo}-target", f"org/{repo}-draft"
    _cache_repo(tmp_path, target, {"main": 64, "pinned": 48})
    _cache_repo(tmp_path, draft, {"main": 32, "v2": 16})
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    return target, draft


def _target_and_draft(server_args: ServerArgs):
    target = load_model_config(server_args, server_args.model, draft_of=None)
    draft = load_model_config(
        server_args, server_args.speculative_draft_model_path, draft_of=target
    )
    return target, draft


@pytest.mark.parametrize("draft_revision, draft_hidden_size", [(None, 32), ("v2", 16)])
def test_a_draft_repository_resolves_its_own_revision(
    offline_hub, draft_revision, draft_hidden_size
):
    # The target's revision is a ref of the target repository only.
    target_repo, draft_repo = offline_hub
    args = ServerArgs(
        model=target_repo,
        revision="pinned",
        speculative_algorithm="DFLASH",
        speculative_draft_model_path=draft_repo,
        speculative_draft_model_revision=draft_revision,
    )
    target, draft = _target_and_draft(args)
    assert target.hf_config.hidden_size == 48
    assert draft.hf_config.hidden_size == draft_hidden_size


def test_a_draft_inside_the_target_checkpoint_shares_its_revision(offline_hub):
    target_repo, _ = offline_hub
    args = ServerArgs(
        model=target_repo,
        revision="pinned",
        speculative_algorithm="EAGLE3",
        speculative_draft_model_path=target_repo,
    )
    _, draft = _target_and_draft(args)
    assert draft.hf_config.hidden_size == 48


@pytest.mark.parametrize(
    "draft, error",
    [
        # The draft is the target checkpoint.
        (
            dict(speculative_algorithm="EAGLE3", speculative_draft_model_path="org/t"),
            "target checkpoint",
        ),
        # No draft model is loaded at all.
        ({}, "no draft model is set"),
        (
            dict(speculative_algorithm="DUMMY", speculative_num_draft_tokens=4),
            "no draft model is set",
        ),
    ],
)
def test_server_args_refuse_a_draft_revision_nothing_uses(draft, error):
    with pytest.raises(ValueError, match=error):
        ServerArgs(
            model="org/t",
            revision="pinned",
            speculative_draft_model_revision="v2",
            **draft,
        )


@pytest.mark.parametrize(
    "explicit,workspace,expected",
    [(None, 512, 32), (1024, 512, 32), (256, 512, 16), (None, 0, 0)],
)
def test_prefill_page_budget_respects_reserved_workspace(explicit, workspace, expected):
    args = ServerArgs(model="x", max_num_seqs=8, chunk_prefill_kv_size=explicit)
    specs = _specs(num_host_pages=0, num_snapshot_pages=1, max_retracted=0)
    specs.cache_storage["prefill_kv_capacity"] = workspace
    cfg = _config(args, specs)
    assert cfg.max_kv_page_num == expected
    assert cfg.num_device_pages == specs.cache_geometry.num_device_pages


@pytest.mark.parametrize("cap", [None, 1, 64, 2**31 - 1])
def test_rank_setup_preserves_optional_forced_retraction_cap(cap):
    args = ServerArgs(
        model="fixture",
        debug_force_retraction_interval=3,
        debug_force_retraction_max_per_request=cap,
    )
    config = _config(
        args, _specs(num_host_pages=0, num_snapshot_pages=17, max_retracted=8)
    )
    assert config.debug_force_retraction_max_per_request == cap
    # Preserve raw optional semantics at the translation boundary too; the
    # native validator rejects this invalid value, rather than seeing None.
    args.debug_force_retraction_max_per_request = 0
    config = _config(
        args, _specs(num_host_pages=0, num_snapshot_pages=17, max_retracted=8)
    )
    assert config.debug_force_retraction_max_per_request == 0
