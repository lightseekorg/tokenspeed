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

"""Pinned host signal-word emitter paired with Rust ``ts_host::signal_poller``.

Each asynchronous device stream (L2 write/load, state commit, replay retire,
EPD publish, forward completion) appends a 4-byte non-blocking D2H copy of a
monotonic 16-bit sequence value into a dedicated pinned host ``int32`` lane.
The Rust control thread polls those lanes via ``AtomicU32::load(Acquire)``
with zero Python GIL acquisition and zero ``cudaEventQuery`` / ``aclrtQueryEvent``.

The forward completion lane feeds only the forward stall check. It is on for
an engine that may commit forwards through async completion; elsewhere the
handle turns it off (``forward_lane``) and forwards enqueue no signal behind
them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from tokenspeed.runtime.execution._draft_overlap import RoundFence

if TYPE_CHECKING:
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

LANE_L2_WRITE = 0
LANE_L2_LOAD = 1
LANE_STATE_COMMIT = 2
LANE_REPLAY_RETIRE = 3
LANE_EPD_RELEASE = 4
LANE_FORWARD_DONE = 5
NUM_LANES = 6

_SEQ_RING_SIZE = 65536
_SEQ_MASK = _SEQ_RING_SIZE - 1


class HostSignalEmitter:
    """Forward-thread writer for pinned host completion signal words."""

    def __init__(
        self,
        handle: Any,
        device: torch.device,
        *,
        memory_saver_adapter: TorchMemorySaverAdapter,
        probe_streams: Sequence[Any] = (),
    ) -> None:
        self._handle = handle
        self._device = torch.device(device)
        if self._device.type not in ("cuda", "npu"):
            raise ValueError(
                f"HostSignalEmitter requires cuda/npu device, got {self._device}"
            )
        self._dev_mod = torch.get_device_module(self._device.type)
        # Keep both tensors alive for the entire lifetime of HostDataPlane.
        # Bind the device sequence table to the KV-cache lifecycle so weights-
        # only sleep (which still permits L2 copies and state_commit_fence)
        # keeps it mapped, while full sleep backs it up and unmaps it without
        # pinning an ordinary caching-allocator segment.
        self._host_words = torch.zeros(NUM_LANES, dtype=torch.int32, pin_memory=True)
        with memory_saver_adapter.kv_persistent_region():
            self._dev_seq_table = torch.arange(
                0, _SEQ_RING_SIZE, dtype=torch.int32, device=self._device
            )
        # Ensure the async `arange` initialization on the current stream is
        # visible to all non-default streams before emitting any signal copy.
        self._dev_mod.current_stream(self._device).synchronize()
        self._signal_stream = self._dev_mod.Stream(device=self._device)
        self._probe_streams: tuple[Any, ...] = tuple(
            stream for stream in probe_streams if stream is not None
        )
        self._lane_streams: list[Any] = [None] * NUM_LANES
        self._seqs = [0] * NUM_LANES
        # Fixed for the poller's lifetime; read once to keep the per-forward
        # check off the handle.
        self._forward_lane: bool = bool(handle.forward_lane)
        self._handle.register_host_buffer(int(self._host_words.data_ptr()), NUM_LANES)

    @property
    def cache_lanes(self) -> bool:
        """Whether Rust owns the L2 and state-commit cache-ACK lanes."""
        return bool(self._handle.cache_lanes)

    def _emit_on_stream(self, lane: int, stream: Any) -> int:
        seq = (self._seqs[lane] + 1) & _SEQ_MASK
        self._seqs[lane] = seq
        self._lane_streams[lane] = stream
        with self._dev_mod.stream(stream):
            self._host_words[lane : lane + 1].copy_(
                self._dev_seq_table[seq : seq + 1], non_blocking=True
            )
        return seq

    def check_device_health(self) -> None:
        """Non-blocking stream query called only when a pending signal stalls.

        Surfaces sticky asynchronous CUDA/NPU execution errors so the control
        loop never spins indefinitely waiting on a signal copy that cannot land.
        """
        seen: set[int] = set()
        for stream in (*self._probe_streams, *self._lane_streams, self._signal_stream):
            if stream is None:
                continue
            sid = id(stream)
            if sid in seen:
                continue
            seen.add(sid)
            stream.query()

    def emit_cache_op(
        self,
        lane: int,
        kind: str,
        op_ids: Sequence[int],
        *,
        stream: Any = None,
        immediate: bool = False,
    ) -> None:
        ids = [int(op_id) for op_id in op_ids]
        if not ids:
            return
        if immediate:
            self._handle.push_cache_op(lane, 0, kind, ids, True)
            return
        seq = self._emit_on_stream(lane, stream)
        self._handle.push_cache_op(lane, seq, kind, ids, False)

    def emit_replay_retirement(
        self,
        retirement_id: int,
        *,
        stream: Any = None,
        immediate: bool = False,
    ) -> None:
        if immediate:
            self._handle.push_replay_retirement(0, int(retirement_id), True)
            return
        seq = self._emit_on_stream(LANE_REPLAY_RETIRE, stream)
        self._handle.push_replay_retirement(seq, int(retirement_id), False)

    def completed_replay_retirement(self) -> int:
        return int(self._handle.completed_replay_retirement())

    def emit_epd_release(
        self,
        slots: Sequence[int],
        *,
        stream: Any = None,
        immediate: bool = False,
    ) -> None:
        slot_list = [int(s) for s in slots]
        if not slot_list:
            return
        if immediate:
            self._handle.push_epd_release(0, slot_list, True)
            return
        seq = self._emit_on_stream(LANE_EPD_RELEASE, stream)
        self._handle.push_epd_release(seq, slot_list, False)

    def emit_forward_done(self, copy_event: Any) -> None:
        # Without the forward lane skip the stream wait and copy, which slow
        # short decode steps.
        if copy_event is None or not self._forward_lane:
            return
        ev = copy_event.done if isinstance(copy_event, RoundFence) else copy_event
        self._signal_stream.wait_event(ev)
        seq = self._emit_on_stream(LANE_FORWARD_DONE, self._signal_stream)
        self._handle.record_forward_signal(seq)

    def clear_cache_ops(self) -> None:
        self._handle.clear_cache_ops()
