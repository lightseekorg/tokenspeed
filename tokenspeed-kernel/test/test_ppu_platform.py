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

import runpy
import shutil
import subprocess
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from setuptools import Distribution
from test_setup import (
    SETUP_PY,
    _capture_setup_kwargs,
    _load_build_backend,
    _requirements_by_name,
)
from test_triton_adapter import ADAPTER, ROOT, _load_adapter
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


def test_ppu_install_preserves_sdk_dependencies(monkeypatch) -> None:
    kwargs = _capture_setup_kwargs(monkeypatch, "ppu")
    requirements = _requirements_by_name(kwargs["install_requires"])
    assert "tokenspeed-kernel-ppu" in requirements
    assert {"torch", "triton", "tokenspeed-triton", "apache-tvm-ffi"}.isdisjoint(
        requirements
    )
    assert not any(name.startswith("nvidia-") for name in requirements)

    command = kwargs["cmdclass"]["build_ext"](Distribution())
    monkeypatch.setattr(
        subprocess,
        "check_call",
        lambda *args, **kwargs: pytest.fail("PPU must not compile NVIDIA kernels"),
    )
    command.run()


def test_ppu_sdk_detection_precedes_cuda_compatibility_tools(monkeypatch) -> None:
    monkeypatch.delenv("TOKENSPEED_KERNEL_BACKEND", raising=False)
    monkeypatch.setenv("CUDA_HOME", "/sdk")
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: name if name in {"hgcc", "/sdk/bin/nvcc"} else None,
    )
    backend = _load_build_backend()
    assert backend._selected_backend() == "ppu"
    monkeypatch.chdir(SETUP_PY.parent)
    for hook in (
        backend.get_requires_for_build_wheel,
        backend.get_requires_for_build_editable,
    ):
        assert {"torch", "flashinfer-python"}.isdisjoint(_requirements_by_name(hook()))
    monkeypatch.setenv("TOKENSPEED_KERNEL_BACKEND", "cuda")
    assert backend._selected_backend() == "cuda"


def test_platform_import_leaves_cuda_uninitialized():
    if not torch.cuda.is_available():
        pytest.skip("Requires a visible CUDA device")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch; import tokenspeed_kernel.platform; "
            "assert not torch.cuda.is_initialized()",
        ],
        check=True,
    )


def test_ppu_preserves_sdk_triton_imports_without_devices(monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "tokenspeed-kernel-ppu/python")
    # The SDK exposes the same Triton modules under their original names.
    _, gpu_modules = _load_adapter(is_npu=False)
    modules = {
        name.replace("tokenspeed_triton", "triton", 1): module
        for name, module in gpu_modules.items()
    }
    modules["tokenspeed_triton"] = None
    modules["torch"].version.sail = "ppu"
    modules["torch"].cuda = SimpleNamespace(is_available=lambda: False)
    with patch.dict(sys.modules, modules):
        # Reload the provider against the test SDK even on PPU workers.
        sys.modules.pop("tokenspeed_kernel_ppu", None)
        sys.modules.pop("tokenspeed_kernel_ppu._triton", None)
        adapter = runpy.run_path(str(ADAPTER))
        with adapter["redirect_triton_to_tokenspeed_triton"]():
            import triton
            from triton import language

            assert triton is adapter["triton"]
            assert language is adapter["tl"]
        assert sys.modules["triton"] is triton
