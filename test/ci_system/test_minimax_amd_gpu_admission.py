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

"""CPU checks for GPU admission while another workload owns the devices."""

from dataclasses import dataclass
from test.ci_system import minimax_amd_gpu_tests as runner

import pytest


@dataclass(frozen=True)
class GPU:
    name: str = "AMD Instinct MI350X"
    gcnArchName: str = "gfx950"


def hardware(monkeypatch, allocations):
    elapsed = [0.0]
    monkeypatch.setattr(runner.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(runner.torch.cuda, "get_device_properties", lambda _: GPU())
    monkeypatch.setattr(runner.time, "monotonic", lambda: elapsed[0])
    monkeypatch.setattr(
        runner.time,
        "sleep",
        lambda seconds: elapsed.__setitem__(0, elapsed[0] + seconds),
    )
    monkeypatch.setattr(
        runner.torch.cuda,
        "mem_get_info",
        lambda device: (256 * 1024**3 - allocations(elapsed[0], device), 256 * 1024**3),
    )
    return elapsed


def test_waits_until_an_occupied_device_is_released(monkeypatch, tmp_path):
    elapsed = hardware(
        monkeypatch,
        lambda time, device: (1 if time >= 120 and device == 1 else 20) * 1024**3,
    )
    assert runner.wait_for_devices(
        tmp_path, timeout_seconds=240, required_devices=1
    ) == [1]
    assert elapsed[0] == 120


def test_does_not_admit_busy_devices_at_deadline(monkeypatch, tmp_path):
    elapsed = hardware(monkeypatch, lambda time, device: 20 * 1024**3)
    with pytest.raises(RuntimeError, match="idle gfx950"):
        runner.wait_for_devices(tmp_path, timeout_seconds=60, required_devices=1)
    assert elapsed[0] == 60


def test_full_model_requires_every_requested_device(monkeypatch, tmp_path):
    hardware(monkeypatch, lambda time, device: (1 if device == 0 else 20) * 1024**3)
    with pytest.raises(RuntimeError, match="Need 2 idle gfx950"):
        runner.wait_for_devices(tmp_path, timeout_seconds=0, required_devices=2)
