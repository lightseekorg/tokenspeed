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

"""Contract tests for symmetric-memory RSAG state initialization."""

from dataclasses import dataclass

import pytest
import tokenspeed_kernel.ops.communication.triton as triton_comm
import torch


@dataclass(frozen=True)
class _FakeSymmMemHandle:
    """Minimal rendezvous handle exposing multicast pointer and pad size.

    Attributes:
        multicast_ptr: Simulated NVLS multicast base address (0 when absent).
        signal_pad_size: Simulated signal pad allocation size in bytes.
    """

    multicast_ptr: int
    signal_pad_size: int


def test_nvidia_create_rsag_state_rejects_zero_multicast_ptr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies nvidia_create_rsag_state raises when multicast_ptr is zero."""
    group = torch.distributed.ProcessGroup(0, 4)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(triton_comm, "_get_available_gpu_memory", lambda _dev: 0.0)
    monkeypatch.setattr(
        triton_comm.symm_mem,
        "empty",
        lambda shape, dtype, device: torch.empty(shape, dtype=dtype),
    )
    monkeypatch.setattr(
        triton_comm.symm_mem,
        "rendezvous",
        lambda buf, group: _FakeSymmMemHandle(
            multicast_ptr=0, signal_pad_size=1024 * 1024
        ),
    )
    with pytest.raises(RuntimeError, match="multicast_ptr=0"):
        triton_comm.nvidia_create_rsag_state(
            group=group,
            rank_in_group=0,
            max_tokens=16,
            hidden_size=64,
            device=torch.device("cpu"),
        )
