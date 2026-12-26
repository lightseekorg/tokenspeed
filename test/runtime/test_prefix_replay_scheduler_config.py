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

"""CPU-only checks for scheduler prefix-tail replay configuration plumbing."""

from __future__ import annotations

from test.ci_system.ci_register import register_cuda_ci
from types import SimpleNamespace

import pytest

register_cuda_ci(est_time=10, suite="runtime-1gpu")

pytest.importorskip("tokenspeed_engine.scheduler")

from tokenspeed.runtime.cache.l3.config import StorageRuntimeConfig
from tokenspeed.runtime.engine.scheduler_utils import (
    make_config,
    resolve_dspark_prefix_replay_tokens,
)


def _make_config(*, prefix_replay_tokens: int | None = None):
    kwargs = {}
    if prefix_replay_tokens is not None:
        kwargs["prefix_replay_tokens"] = prefix_replay_tokens
    return make_config(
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
        host_write_policy="write_through",
        host_store_hold_max_plans=None,
        host_store_hold_max_blocks=None,
        prefill_decode_interval=0,
        prefill_decode_min_interval=0,
        max_consecutive_prefill_rounds=0,
        prefill_interval_min_decoding=0,
        storage_config=None,
        **kwargs,
        num_disk_pages=0,
        disk_config=None,
    )


@pytest.mark.parametrize("value", [0, 1, 4, 128])
def test_make_config_preserves_explicit_prefix_replay_tokens(value: int) -> None:
    assert _make_config(prefix_replay_tokens=value).prefix_replay_tokens == value


def test_make_config_defaults_prefix_replay_tokens_to_zero() -> None:
    assert _make_config().prefix_replay_tokens == 0


@pytest.mark.parametrize("value", [-1, 1 << 31])
def test_make_config_rejects_prefix_replay_tokens_outside_int32(value: int) -> None:
    with pytest.raises(ValueError, match="non-negative int32"):
        _make_config(prefix_replay_tokens=value)


def _resolve_replay(**overrides) -> int:
    kwargs = {
        "speculative_algorithm": "DSPARK",
        "enable_prefix_caching": True,
        "has_host_tier": False,
        "disaggregation_mode": "null",
        "draft_model_path_use_base": True,
        "draft_model_config": SimpleNamespace(dspark_prefix_replay_tokens=128),
    }
    kwargs.update(overrides)
    return resolve_dspark_prefix_replay_tokens(**kwargs)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"enable_prefix_caching": False}, 0),
        ({"speculative_algorithm": None}, 0),
        ({"speculative_algorithm": "MTP"}, 0),
        ({"draft_model_config": SimpleNamespace(dspark_prefix_replay_tokens=96)}, 96),
        (
            {
                "draft_model_path_use_base": False,
                "draft_model_config": SimpleNamespace(),
            },
            0,
        ),
    ],
)
def test_resolve_dspark_prefix_replay_input_space(overrides, expected) -> None:
    assert _resolve_replay(**overrides) == expected


@pytest.mark.parametrize("value", [-1, 1 << 31])
def test_resolve_dspark_prefix_replay_rejects_invalid_capability(value: int) -> None:
    with pytest.raises(ValueError, match="non-negative int32"):
        _resolve_replay(
            draft_model_config=SimpleNamespace(dspark_prefix_replay_tokens=value)
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"has_host_tier": True},
        {"disaggregation_mode": "prefill"},
    ],
)
def test_resolve_dspark_cache_resident_windows_need_no_replay(overrides) -> None:
    # A draft whose windows live in the KV cache (V4.1) advertises zero and is
    # free to combine with KVStore, a shared L2 pool and disaggregation.
    assert (
        _resolve_replay(
            draft_model_config=SimpleNamespace(dspark_prefix_replay_tokens=0),
            **overrides,
        )
        == 0
    )


def test_resolve_dspark_prefix_replay_rejects_missing_draft_config() -> None:
    with pytest.raises(ValueError, match="resolved draft model"):
        _resolve_replay(draft_model_config=None)


def test_resolve_dspark_prefix_replay_keeps_same_checkpoint_fail_closed() -> None:
    with pytest.raises(ValueError, match="advertises captured-context replay"):
        _resolve_replay(draft_model_config=SimpleNamespace())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        # The local Host L2, or a shared L2 pool in its place.
        ({"has_host_tier": True}, "does not support KVStore or a shared L2 pool"),
        ({"disaggregation_mode": "prefill"}, "disaggregated serving"),
        ({"disaggregation_mode": "decode"}, "disaggregated serving"),
    ],
)
def test_resolve_dspark_prefix_replay_rejects_unsupported_cache_modes(
    overrides, message
) -> None:
    with pytest.raises(ValueError, match=message):
        _resolve_replay(**overrides)


@pytest.mark.parametrize("enable_l3_storage", [False, True])
def test_make_config_preserves_explicit_l3_storage(enable_l3_storage: bool) -> None:
    config = make_config(
        prefix_cache_evict_policy="lru",
        prefix_cache_gds_prefill_cost=None,
        prefix_cache_gds_disk_block_costs=(),
        evict_host_tail_checkpoints_first=False,
        num_device_pages=32,
        max_scheduled_tokens=64,
        max_batch_size=8,
        max_resident_requests=8,
        prefix_granularity=2,
        num_host_pages=8,
        disable_l2_cache=False,
        enable_l3_storage=enable_l3_storage,
        role="fused",
        num_snapshot_pages=1,
        host_group_packing=(),
        max_retracted_requests=0,
        host_write_policy="write_through",
        host_store_hold_max_plans=0,
        host_store_hold_max_blocks=0,
        prefill_decode_interval=0,
        prefill_decode_min_interval=0,
        max_consecutive_prefill_rounds=0,
        prefill_interval_min_decoding=0,
        storage_config=(
            StorageRuntimeConfig.from_extra_config(
                None, host_blocks=7, prefix_granularity=2, state_checkpoints=False
            ).scheduler
            if enable_l3_storage
            else None
        ),
        enable_kv_cache_events=False,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
        disable_prefix_cache=False,
        cache_groups=None,
        enable_mixed_prefill_decode=False,
        prefix_replay_tokens=0,
        num_disk_pages=0,
        disk_config=None,
    )
    assert config.enable_l3_storage is enable_l3_storage


def test_private_context_rejects_kvstore_even_without_prefix_caching() -> None:
    # The host tier cannot restore a drafter-private context, so KVStore is
    # refused whether or not prefix reuse is on.
    with pytest.raises(ValueError, match="does not support KVStore"):
        _resolve_replay(enable_prefix_caching=False, has_host_tier=True)
