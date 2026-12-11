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

from dataclasses import dataclass

import pytest
import torch
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement, PlatformInfo


@dataclass
class PpuProperties:
    name: str
    major: int = 8
    minor: int = 9
    total_memory: int = 96 * 1024**3
    multi_processor_count: int = 36
    max_threads_per_multi_processor: int = 2048
    shared_memory_per_multiprocessor: int = 256 * 1024


@pytest.fixture
def detect_ppu(monkeypatch):
    def detect(props):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
        monkeypatch.setattr(torch.version, "sail", "ppu", raising=False)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
        return PlatformInfo.detect()

    return detect


@pytest.mark.parametrize(
    "props",
    [
        PpuProperties("ZW-M890L", multi_processor_count=36, total_memory=96 * 1024**3),
        PpuProperties("ZW-M890P", multi_processor_count=39, total_memory=144 * 1024**3),
    ],
    ids=lambda props: props.name,
)
def test_ppu_selects_native_capabilities(detect_ppu, props):
    platform = detect_ppu(props)
    assert platform.sm_count == props.multi_processor_count
    assert platform.total_memory == props.total_memory
    assert platform.vendor == "thead"
    assert platform.arch_version == ArchVersion(1, 5)
    assert not platform.is_nvidia
    assert CapabilityRequirement(
        vendors=frozenset({"thead"}),
        required_features=frozenset({"tensor_core:f4", "runtime:cuda_graph"}),
    ).satisfied_by(platform)
    assert not CapabilityRequirement(vendors=frozenset({"nvidia"})).satisfied_by(
        platform
    )
    for feature in ("memory:tma", "compute:cluster", "comms:nvlink_full"):
        assert not CapabilityRequirement(
            required_features=frozenset({feature})
        ).satisfied_by(platform)


def test_unknown_ppu_generation_is_not_assumed_from_cuda(detect_ppu):
    with pytest.raises(RuntimeError, match="Unsupported PPU device"):
        detect_ppu(PpuProperties("ZW-UNKNOWN"))
