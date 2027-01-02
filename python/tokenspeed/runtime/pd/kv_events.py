# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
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

"""KV cache events: their wire schema and the publisher configuration.

Only each replica's leader (attention-TP rank 0 on the first pipeline stage)
records, drains, and publishes its scheduler's KV cache events over ZMQ
(``ts-control``'s ``kv_events``); non-leader TP/PP ranks mirror the scheduler
without KV event tracking. ``KVEventBatch`` defines the flat 7/3-slot wire
schema encoded directly with ``msgspec.msgpack.encode``; ``GroupedKVEventBatch``
defines the opt-in 12/4-slot hybrid schema (and decodes both flat and grouped
wire payloads via :func:`decode_kv_event_batch`).
"""

from typing import Any

import msgspec
from pydantic import BaseModel, model_validator


class EventBatch(
    msgspec.Struct,
    array_like=True,  # type: ignore[call-arg]
    omit_defaults=True,  # type: ignore[call-arg]
    gc=False,  # type: ignore[call-arg]
):
    ts: float
    events: list[Any]
    attn_dp_rank: int | None = None


class KVCacheEvent(
    msgspec.Struct,
    array_like=True,  # type: ignore[call-arg]
    omit_defaults=True,  # type: ignore[call-arg]
    gc=False,  # type: ignore[call-arg]
    tag=True,
):
    """Base class for all KV cache-related events."""


# ``medium`` is the memory an event concerns, as vLLM's events name it: None
# for the GPU cache, ``"CPU_PINNED"`` for the pinned Host cache, ``"DISK"`` for
# the Disk tier. ``lora_id`` keeps its place in the array before it and is
# always None.
MEDIUM_HOST = "CPU_PINNED"
MEDIUM_DISK = "DISK"


class BlockStored(KVCacheEvent):
    block_hashes: list[int]
    parent_block_hash: int | None
    token_ids: list[int]
    block_size: int
    lora_id: int | None = None
    medium: str | None = None


class BlockRemoved(KVCacheEvent):
    block_hashes: list[int]
    medium: str | None = None


class AllBlocksCleared(KVCacheEvent):
    pass


class KVEventBatch(EventBatch):
    events: list[BlockStored | BlockRemoved | AllBlocksCleared]


class GroupedBlockStored(
    msgspec.Struct,
    array_like=True,  # type: ignore[call-arg]
    omit_defaults=True,  # type: ignore[call-arg]
    gc=False,  # type: ignore[call-arg]
    tag="BlockStored",
):
    block_hashes: list[int]
    parent_block_hash: int | None
    token_ids: list[int]
    block_size: int
    lora_id: int | None = None
    medium: str | None = None
    lora_name: str | None = None
    extra_keys: list[Any] | None = None
    group_idx: int | None = None
    kv_cache_spec_kind: str | None = None
    kv_cache_spec_sliding_window: int | None = None


class GroupedBlockRemoved(
    msgspec.Struct,
    array_like=True,  # type: ignore[call-arg]
    omit_defaults=True,  # type: ignore[call-arg]
    gc=False,  # type: ignore[call-arg]
    tag="BlockRemoved",
):
    block_hashes: list[int]
    medium: str | None = None
    group_idx: int | None = None


class GroupedKVEventBatch(EventBatch):
    events: list[GroupedBlockStored | GroupedBlockRemoved | AllBlocksCleared]


def decode_kv_event_batch(payload: bytes) -> GroupedKVEventBatch:
    """Decode either a flat 7/3-slot or grouped 12/4-slot msgpack batch."""
    return msgspec.msgpack.decode(payload, type=GroupedKVEventBatch)


class KVEventsConfig(BaseModel):
    """Configuration for KV event publishing."""

    publisher: str | None = None
    """The publisher to use for publishing kv events. Can be "null", "zmq".
    Defaults to "zmq" when events are enabled and "null" otherwise.
    """

    endpoint: str = "tcp://*:5557"
    """The zmq endpoint to use for publishing kv events.
    """

    replay_endpoint: str | None = None
    """The zmq endpoint to use for replaying kv events.
    """

    buffer_steps: int = 10_000
    """The number of steps to cache for replay endpoint. Will only save
    events from the last N steps for the replay endpoint.
    """

    hwm: int = 100_000
    """The zmq high water mark for the event publisher. After queueing N events,
    events will start dropping if the consumer is not keeping up.
    """

    max_queue_size: int = 100_000
    """The maximum number of events to queue while waiting for publishing.
    """

    topic: str = ""
    """The topic to use for the event publisher. Consumers can subscribe to
    this topic to receive events.
    """

    enable_kv_cache_events: bool = False
    """Whether to publish scheduler KV cache mutation events."""

    per_group_events: bool = False
    """Whether to publish opt-in per-cache-group KV events on hybrid and
    non-Full attention layouts (Full+State, Full+SWA, Full+State+SWA,
    State-only, SWA-only, State+SWA). Defaults to False to preserve the flat
    7/3-slot Full/history wire format. Plain single-group Full models keep the
    flat format even when True."""

    @model_validator(mode="after")
    def _validate_active_publisher_fields(self) -> "KVEventsConfig":
        """Range-check only fields actually consumed by an active publisher."""
        if self.enable_kv_cache_events and self.publisher in (None, "zmq"):
            if self.buffer_steps < 0:
                raise ValueError("buffer_steps must be >= 0")
            if self.max_queue_size < 0:
                raise ValueError("max_queue_size must be >= 0")
        return self

    @classmethod
    def from_cli(cls, cli_value: str) -> "KVEventsConfig":
        """Parse the CLI value for the event publisher config."""
        return KVEventsConfig.model_validate_json(cli_value)
