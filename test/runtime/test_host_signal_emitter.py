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

"""HostSignalEmitter's forward completion lane."""

from __future__ import annotations

from test.ci_system.ci_register import register_cuda_ci
from test.runtime.test_host_signal_emitter_memory_saver import _FakeSignalHandle

import pytest
import torch

register_cuda_ci(est_time=10, suite="runtime-1gpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("forward_lane", [False, True])
def test_forward_done_signals_only_with_the_forward_lane(forward_lane: bool) -> None:
    """A forward signals its completion only when a loop reads the lane."""
    from tokenspeed.runtime.engine.host_signal_emitter import (
        LANE_FORWARD_DONE,
        HostSignalEmitter,
    )
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    handle = _FakeSignalHandle(cache_lanes=True, forward_lane=forward_lane)
    emitter = HostSignalEmitter(
        handle,
        torch.device("cuda"),
        memory_saver_adapter=TorchMemorySaverAdapter.create(False, device="cuda"),
    )
    work_stream = torch.cuda.Stream()
    for _ in range(2):
        event = torch.cuda.Event()
        event.record(work_stream)
        emitter.emit_forward_done(event)
    torch.cuda.synchronize()
    expected = [1, 2] if forward_lane else []
    assert handle.forward_seqs == expected
    landed = int(emitter._host_words[LANE_FORWARD_DONE].item())
    assert landed == (2 if forward_lane else 0)
