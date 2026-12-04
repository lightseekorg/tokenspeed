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

"""Exercise KV allocation scopes without a CUDA driver or kernel packages."""

import importlib.util
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(est_time=3, suite="runtime-1gpu")


@pytest.fixture
def adapter(monkeypatch):
    # Import the allocator adapter independently of optional runtime kernels.
    path = Path(__file__).resolve().parents[2] / "python/tokenspeed/runtime/utils"
    spec = importlib.util.spec_from_file_location(
        "kv_allocator_under_test", path / "torch_memory_saver_adapter.py"
    )
    monkeypatch.setitem(sys.modules, "torch_memory_saver", None)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def allocator(monkeypatch, request):
    config_key, config = getattr(
        request, "param", ("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    )
    settings = {config_key: config, "expandable_segments": True}
    events = []

    def set_settings(value):
        events.append(value)
        settings[config_key] = value
        for option in value.split(","):
            if option.startswith("expandable_segments:"):
                settings["expandable_segments"] = option.endswith(":True")

    def empty_cache():
        assert not settings["expandable_segments"]
        events.append("flush")

    monkeypatch.setattr(torch.version, "cuda", "mock")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda.memory, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(
        torch.cuda.memory, "_snapshot", lambda: {"allocator_settings": settings.copy()}
    )
    monkeypatch.setattr(torch.cuda.memory, "_set_allocator_settings", set_settings)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    return settings, events


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_kv_allocation_scope(adapter, allocator, monkeypatch, enabled, fails):
    settings, events = allocator
    original = settings.copy()
    env = "PYTORCH_ALLOC_CONF"
    monkeypatch.setenv(env, "expandable_segments:True")

    class Saver:
        @contextmanager
        def region(self, *, tag, enable_cpu_backup):
            assert tag == "kv_cache" and not enable_cpu_backup
            assert not settings["expandable_segments"]
            assert adapter.os.environ[env] == "expandable_segments:False"
            events.append("enter saver")
            try:
                yield
            finally:
                assert not settings["expandable_segments"]
                events.append("exit saver")

    monkeypatch.setattr(adapter, "_primary_memory_saver", Saver(), raising=False)
    saver = adapter.TorchMemorySaverAdapter.create(enable=enabled, device="cuda:0")
    outcome = (
        pytest.raises(RuntimeError, match="allocation failed")
        if fails
        else nullcontext()
    )
    with outcome, saver.kv_cache_region(
        device="cuda:0", has_device_regions=True, enable_cpu_backup=False
    ):
        assert not settings["expandable_segments"]
        events.append("allocate")
        if fails:
            raise RuntimeError("allocation failed")

    config = original["PYTORCH_CUDA_ALLOC_CONF"]
    inside = ["enter saver", "allocate", "exit saver"] if enabled else ["allocate"]
    assert events == [
        f"{config},expandable_segments:False",
        "flush",
        *inside,
        "expandable_segments:True",
        config,
    ]
    assert settings == original
    assert adapter.os.environ[env] == "expandable_segments:True"


@pytest.mark.parametrize(
    "allocator",
    [
        ("PYTORCH_HIP_ALLOC_CONF", "max_split_size_mb:128"),
        ("PYTORCH_CUDA_ALLOC_CONF", ""),
    ],
    indirect=True,
)
def test_rocm_kv_allocation(adapter, allocator, monkeypatch):
    settings, events = allocator
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", "6.3")
    env = "PYTORCH_HIP_ALLOC_CONF"
    monkeypatch.setenv(env, "expandable_segments:True")
    if "PYTORCH_CUDA_ALLOC_CONF" in settings:
        # An empty CUDA config still takes precedence over the HIP alias.
        settings[env] = "max_split_size_mb:64"
    original = settings.copy()
    config = settings.get("PYTORCH_CUDA_ALLOC_CONF", settings[env])
    with adapter._non_expandable_allocation(empty_cache=True):
        assert not settings["expandable_segments"]
        assert adapter.os.environ[env] == "expandable_segments:False"
        events.append("allocate")
    assert events == [
        (
            f"{config},expandable_segments:False"
            if config
            else "expandable_segments:False"
        ),
        "flush",
        "allocate",
        "expandable_segments:True",
        config,
    ]
    assert settings == original
    assert adapter.os.environ[env] == "expandable_segments:True"


@pytest.mark.parametrize(
    "reason",
    ["disabled", "unknown", "cpu", "host_only", "unavailable", "async_backend"],
)
def test_kv_allocation_without_toggle(adapter, allocator, monkeypatch, reason):
    settings, events = allocator
    # Even a stale environment claiming True must not enable the runtime flag.
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if reason == "disabled":
        settings["expandable_segments"] = False
    elif reason == "unknown":
        del settings["expandable_segments"]
    elif reason == "unavailable":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    elif reason == "async_backend":
        monkeypatch.setattr(
            torch.cuda.memory, "get_allocator_backend", lambda: "cudaMallocAsync"
        )

    device = "cpu" if reason == "cpu" else "cuda"
    saver = adapter.TorchMemorySaverAdapter.create(enable=False, device=device)
    with saver.kv_cache_region(
        device=device, has_device_regions=reason != "host_only", enable_cpu_backup=False
    ):
        events.append("allocate")
    assert events == ["allocate"]


@pytest.mark.parametrize(
    ("missing", "env", "value", "kv_scope", "warns"),
    [
        (
            "_set_allocator_settings",
            "PYTORCH_ALLOC_CONF",
            "expandable_segments:True",
            True,
            True,
        ),
        (
            "_set_allocator_settings",
            "PYTORCH_HIP_ALLOC_CONF",
            "expandable_segments:True",
            True,
            True,
        ),
        (
            "get_allocator_backend",
            "PYTORCH_CUDA_ALLOC_CONF",
            "max_split_size_mb:128, EXPANDABLE_SEGMENTS : tRuE",
            True,
            True,
        ),
        (
            "expandable_segments",
            "PYTORCH_ALLOC_CONF",
            "expandable_segments:True",
            True,
            True,
        ),
        (
            "PYTORCH_CUDA_ALLOC_CONF",
            "PYTORCH_ALLOC_CONF",
            "expandable_segments:True",
            True,
            True,
        ),
        (
            "expandable_segments",
            "PYTORCH_ALLOC_CONF",
            "expandable_segments:False",
            True,
            False,
        ),
        (
            "expandable_segments",
            "PYTORCH_ALLOC_CONF",
            "expandable_segments:True",
            False,
            False,
        ),
    ],
)
def test_missing_allocator_support_warning(
    adapter, allocator, monkeypatch, caplog, missing, env, value, kv_scope, warns
):
    settings, events = allocator
    if env == "PYTORCH_HIP_ALLOC_CONF":
        monkeypatch.setattr(torch.version, "cuda", None)
        monkeypatch.setattr(torch.version, "hip", "6.3")
    for name in adapter._allocator_env:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(env, value)
    if missing in settings:
        del settings[missing]
    else:
        monkeypatch.delattr(torch.cuda.memory, missing)
    with adapter._non_expandable_allocation(empty_cache=kv_scope):
        assert not events
    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.name == adapter.__name__ and r.levelname == "WARNING"
    ]
    if warns:
        assert len(warnings) == 1
        assert "cannot temporarily disable expandable_segments" in warnings[0]
        assert "RDMA registration" in warnings[0]
    else:
        assert not warnings
