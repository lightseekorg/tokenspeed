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

"""HostSignalEmitter device sequence table across memory-saver releases."""

from __future__ import annotations

import gc
import subprocess
import sys
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(
    est_time=30,
    suite="runtime-1gpu",
    exclusive_gpu="checks allocator reclamation through CUDA VMM release",
)


class _FakeSignalHandle:
    """Minimal Python stand-in for Rust's ``SignalPollerHandle``."""

    def __init__(self, *, cache_lanes: bool, forward_lane: bool) -> None:
        self.cache_lanes = cache_lanes
        self.forward_lane = forward_lane
        self.registered: tuple[int, int] | None = None
        self.cache_ops: list[tuple[int, int, str, list[int], bool]] = []
        self.forward_seqs: list[int] = []

    def register_host_buffer(self, ptr: int, num_lanes: int) -> None:
        self.registered = (ptr, num_lanes)

    def push_cache_op(
        self,
        lane: int,
        seq: int,
        kind: str,
        op_ids: list[int],
        immediate: bool,
    ) -> None:
        assert self.cache_lanes
        self.cache_ops.append((lane, seq, kind, op_ids, immediate))

    def record_forward_signal(self, seq: int) -> None:
        assert self.forward_lane
        self.forward_seqs.append(seq)

    def clear_cache_ops(self) -> None:
        self.cache_ops.clear()


@torch.inference_mode()
def _check_host_signal_emitter_release() -> None:
    """Verify HostSignalEmitter binds to ``kv_cache`` and survives weights-only and full sleep."""
    from tokenspeed.runtime.engine.host_signal_emitter import (
        LANE_FORWARD_DONE,
        LANE_L2_WRITE,
        HostSignalEmitter,
    )
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    # Pre-allocate (and retain) a discardable KV tensor so the primary saver
    # pool already holds a discardable segment before HostSignalEmitter creates
    # `_dev_seq_table`; `kv_persistent_region()` must isolate the sequence table
    # from that discardable pool.
    with saver.region(tag="kv_cache", enable_cpu_backup=False):
        discardable_kv = torch.full((4096,), 7, dtype=torch.int32, device="cuda")
    handle = _FakeSignalHandle(cache_lanes=True, forward_lane=True)
    emitter = HostSignalEmitter(
        handle,
        torch.device("cuda"),
        memory_saver_adapter=saver,
    )
    assert int(discardable_kv[0].item()) == 7
    assert emitter.cache_lanes is True
    assert handle.registered == (
        int(emitter._host_words.data_ptr()),
        int(emitter._host_words.numel()),
    )

    work_stream = torch.cuda.Stream()

    def emit_and_verify(expected_seq: int) -> None:
        emitter.emit_cache_op(
            LANE_L2_WRITE, "WriteBackDoneEvent", [expected_seq], stream=work_stream
        )
        ev = torch.cuda.Event()
        ev.record(work_stream)
        emitter.emit_forward_done(ev)
        torch.cuda.synchronize()
        assert int(emitter._host_words[LANE_L2_WRITE].item()) == expected_seq
        assert int(emitter._host_words[LANE_FORWARD_DONE].item()) == expected_seq

    emit_and_verify(1)

    # Weights-only sleep must keep `_dev_seq_table` mapped so L2 cache copies
    # and state_commit_fence signals remain functional while weights are paused.
    torch.cuda.synchronize()
    saver.pause(tag="weights")
    emitter.emit_cache_op(LANE_L2_WRITE, "WriteBackDoneEvent", [99], stream=work_stream)
    torch.cuda.synchronize()
    assert int(emitter._host_words[LANE_L2_WRITE].item()) == 2
    saver.resume(tag="weights")

    for cycle in range(2):
        torch.cuda.synchronize()
        table = emitter._dev_seq_table
        pointer = table.data_ptr()
        snapshot = table.view(torch.uint8).cpu()

        gc.collect()
        torch.cuda.empty_cache()
        saver.pause()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        ordinary = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, ordinary

        saver.resume()
        assert emitter._dev_seq_table.data_ptr() == pointer
        assert torch.equal(emitter._dev_seq_table.view(torch.uint8).cpu(), snapshot)
        emitter.emit_cache_op(
            LANE_L2_WRITE, "WriteBackDoneEvent", [cycle + 3], stream=work_stream
        )
        ev = torch.cuda.Event()
        ev.record(work_stream)
        emitter.emit_forward_done(ev)
        torch.cuda.synchronize()
        assert int(emitter._host_words[LANE_L2_WRITE].item()) == cycle + 3
        assert int(emitter._host_words[LANE_FORWARD_DONE].item()) == cycle + 2


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_host_signal_emitter_survives_release() -> None:
    """Verify HostSignalEmitter's device sequence table survives memory-saver releases."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_host_signal_emitter_memory_saver import "
                "_check_host_signal_emitter_release; _check_host_signal_emitter_release()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=300,
        )
