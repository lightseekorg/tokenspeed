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

"""The KV event wire schema (``pd/kv_events.py``), which the Rust publisher
writes byte for byte (``ts-control``'s ``kv_events`` fixture)."""

import os
import sys

import msgspec

# CI registration (AST-parsed, runtime no-op).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.pd.kv_events import (  # noqa: E402
    MEDIUM_DISK,
    MEDIUM_HOST,
    BlockRemoved,
    BlockStored,
    GroupedBlockRemoved,
    GroupedBlockStored,
    GroupedKVEventBatch,
    KVEventBatch,
    KVEventsConfig,
    decode_kv_event_batch,
)


def test_kv_event_batch_msgpack_shape_is_dynamo_compatible() -> None:
    payload = msgspec.msgpack.encode(
        KVEventBatch(
            ts=1.5,
            events=[
                BlockStored(
                    block_hashes=[123],
                    parent_block_hash=None,
                    token_ids=[1, 2],
                    block_size=2,
                ),
                BlockRemoved(block_hashes=[123]),
                BlockStored(
                    block_hashes=[124],
                    parent_block_hash=123,
                    token_ids=[3, 4],
                    block_size=2,
                    medium=MEDIUM_HOST,
                ),
                BlockRemoved(block_hashes=[124], medium=MEDIUM_HOST),
            ],
            attn_dp_rank=2,
        )
    )

    decoded = msgspec.msgpack.decode(payload)

    # vLLM's layout: a store's lora_id (None) then its medium, a removal's
    # medium; None is the GPU cache.
    assert decoded == [
        1.5,
        [
            ["BlockStored", [123], None, [1, 2], 2, None, None],
            ["BlockRemoved", [123], None],
            ["BlockStored", [124], 123, [3, 4], 2, None, "CPU_PINNED"],
            ["BlockRemoved", [124], "CPU_PINNED"],
        ],
        2,
    ]
    typed = decode_kv_event_batch(payload)
    assert len(typed.events) == 4
    assert all(event.group_idx is None for event in typed.events)


def test_kv_events_config_per_group_events_default_and_cli_parsing() -> None:
    assert KVEventsConfig().per_group_events is False
    default_cli = KVEventsConfig.from_cli('{"enable_kv_cache_events": true}')
    assert default_cli.enable_kv_cache_events is True
    assert default_cli.per_group_events is False
    opted_in = KVEventsConfig.from_cli(
        '{"enable_kv_cache_events": true, "per_group_events": true}'
    )
    assert opted_in.per_group_events is True


def test_grouped_kv_event_batch_msgpack_shape_and_round_trip() -> None:
    assert hasattr(GroupedBlockStored, "group_idx")
    assert hasattr(GroupedBlockStored, "kv_cache_spec_kind")
    assert hasattr(GroupedBlockStored, "kv_cache_spec_sliding_window")
    assert hasattr(GroupedBlockRemoved, "group_idx")

    batch = GroupedKVEventBatch(
        ts=2.5,
        events=[
            GroupedBlockStored(
                block_hashes=[10, 11],
                parent_block_hash=None,
                token_ids=[1, 2, 3, 4],
                block_size=2,
                group_idx=0,
                kv_cache_spec_kind="full_attention",
            ),
            GroupedBlockStored(
                block_hashes=[11],
                parent_block_hash=10,
                token_ids=[3, 4],
                block_size=2,
                medium=MEDIUM_HOST,
                group_idx=1,
                kv_cache_spec_kind="sliding_window",
                kv_cache_spec_sliding_window=128,
            ),
            GroupedBlockStored(
                block_hashes=[11],
                parent_block_hash=10,
                token_ids=[3, 4],
                block_size=2,
                medium=MEDIUM_DISK,
                group_idx=2,
                kv_cache_spec_kind="mamba",
            ),
            GroupedBlockRemoved(block_hashes=[11], group_idx=1),
            GroupedBlockRemoved(block_hashes=[11], medium=MEDIUM_DISK, group_idx=2),
        ],
        attn_dp_rank=0,
    )
    payload = msgspec.msgpack.encode(batch)

    raw = msgspec.msgpack.decode(payload)
    assert raw == [
        2.5,
        [
            [
                "BlockStored",
                [10, 11],
                None,
                [1, 2, 3, 4],
                2,
                None,
                None,
                None,
                None,
                0,
                "full_attention",
                None,
            ],
            [
                "BlockStored",
                [11],
                10,
                [3, 4],
                2,
                None,
                "CPU_PINNED",
                None,
                None,
                1,
                "sliding_window",
                128,
            ],
            [
                "BlockStored",
                [11],
                10,
                [3, 4],
                2,
                None,
                "DISK",
                None,
                None,
                2,
                "mamba",
                None,
            ],
            ["BlockRemoved", [11], None, 1],
            ["BlockRemoved", [11], "DISK", 2],
        ],
        0,
    ]

    round_tripped = decode_kv_event_batch(payload)
    assert round_tripped == batch
