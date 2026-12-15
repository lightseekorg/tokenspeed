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

"""CPU tests for TokenSpeed offload memory optimizations (T1-T4)."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from tokenspeed_kernel import workspace as workspace_mod
from tokenspeed_kernel.ops.communication._cuda.lamport_a2a import (
    TokenSpeedA2ALamportState,
)

from tokenspeed.runtime.distributed.comm_backend import auto as auto_mod
from tokenspeed.runtime.distributed.comm_backend import registry as registry_mod
from tokenspeed.runtime.distributed.comm_backend.triton_rsag import TritonRSAGBackend
from tokenspeed.runtime.execution import device as device_mod
from tokenspeed.runtime.utils import env as env_mod


def test_t1_model_runner_registers_workspace_region_before_load_model(monkeypatch):
    """T1: ModelRunner registers the workspace region before load_model()."""
    from tokenspeed.runtime.execution import model_runner as mr_mod

    events: list[str] = []

    class FakeSaver:
        def named_region(self, name: str):
            events.append(f"named_region:{name}")

            @contextmanager
            def _ctx():
                yield

            return _ctx()

    def fake_register_workspace_region(factory):
        events.append("register_workspace_region")
        with factory():
            pass

    monkeypatch.setattr(
        mr_mod.TorchMemorySaverAdapter, "create", lambda **kwargs: FakeSaver()
    )
    monkeypatch.setattr(
        mr_mod, "register_workspace_region", fake_register_workspace_region
    )
    monkeypatch.setattr(mr_mod, "global_server_args_dict_update", lambda *a, **k: None)
    monkeypatch.setattr(mr_mod, "initialize_moe_config", lambda *a, **k: None)
    monkeypatch.setattr(mr_mod, "get_global_expert_location_metadata", lambda: None)
    monkeypatch.setattr(
        mr_mod, "set_global_expert_location_metadata", lambda *a, **k: None
    )
    monkeypatch.setattr(mr_mod, "build_expert_placement", lambda *a, **k: None)
    monkeypatch.setattr(mr_mod, "model_update_adapter_for", lambda *a, **k: None)
    monkeypatch.setattr(mr_mod, "require_verified_numerics", lambda *a, **k: None)
    monkeypatch.setattr(mr_mod, "resolve_architecture", lambda *a, **k: "TestArch")
    monkeypatch.setattr(
        mr_mod.ModelRunner,
        "load_model",
        lambda self: events.append("load_model"),
    )

    server_args = SimpleNamespace(
        enable_memory_saver=True,
        device="cpu",
        mapping=SimpleNamespace(),
        numerics=None,
        kv_cache_dtype="auto",
        quantization=None,
        enable_eplb=False,
        moe_backend="auto",
        draft_moe_backend=None,
    )
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(),
        vocab_size=1024,
        is_generation=True,
        is_multimodal=False,
        model_profile=None,
        model_profile_architecture="TestArch",
        quantization=None,
        _parse_quant_hf_config=lambda: None,
    )

    mr_mod.ModelRunner(
        model_config=model_config,
        server_args=server_args,
        gpu_id=0,
        global_rank=0,
        is_draft_worker=False,
        checkpoint_load_group=None,
    )

    assert "register_workspace_region" in events
    assert "load_model" in events
    assert events.index("register_workspace_region") < events.index("load_model")
    assert "named_region:workspace" in events


def test_t2_lamport_a2a_fp8_quant_uses_workspace_region_and_close_order(monkeypatch):
    """T2: prepare_fp8_quantization runs in persistent_workspace_region and close drops handles first."""
    entered = []

    @contextmanager
    def fake_region():
        entered.append("enter")
        yield
        entered.append("exit")

    monkeypatch.setattr(workspace_mod, "_workspace_region_factory", fake_region)

    state = TokenSpeedA2ALamportState.__new__(TokenSpeedA2ALamportState)
    state.tp_size = 2
    state.max_rows = 4
    state.channels = 512
    state.output = torch.empty((1,), dtype=torch.bfloat16, device="cpu")
    state.fp8_output = None
    state.fp8_scales = None

    state.prepare_fp8_quantization()
    assert entered == ["enter", "exit"]
    assert state.fp8_output is not None
    assert state.fp8_output.dtype == torch.float8_e4m3fn
    assert state.fp8_scales is not None
    assert state.fp8_scales.dtype == torch.float32

    # Verify close() drops handles before scratch buffers and is idempotent.
    drop_order: list[str] = []

    class TrackedState(TokenSpeedA2ALamportState):
        def __setattr__(self, name, value):
            if (
                value is None
                and hasattr(self, name)
                and getattr(self, name) is not None
            ):
                drop_order.append(name)
            super().__setattr__(name, value)

    tracked = TrackedState.__new__(TrackedState)
    for attr in (
        "handle",
        "chunk_handle",
        "chunk_flag_handle",
        "peers",
        "control",
        "output",
        "chunk_peers",
        "chunk_flag_peers",
        "chunk_control",
        "fp8_output",
        "fp8_scales",
        "scratch",
        "chunk_scratch",
        "chunk_flags",
    ):
        setattr(tracked, attr, object())

    tracked.close()
    tracked.close()  # idempotent

    for h in ("handle", "chunk_handle", "chunk_flag_handle"):
        for s in ("scratch", "chunk_scratch", "chunk_flags"):
            assert drop_order.index(h) < drop_order.index(s)
    assert tracked.scratch is None
    assert tracked.fp8_output is None


def test_t3_device_handle_empty_cache_runs_gc_and_guarded_ipc_collect(monkeypatch):
    """T3: DeviceHandle.empty_cache runs gc.collect, empty_cache, and guarded ipc_collect."""
    calls: list[str] = []

    monkeypatch.setattr(device_mod.gc, "collect", lambda: calls.append("gc.collect"))
    monkeypatch.setattr(
        device_mod.torch.cuda,
        "is_initialized",
        lambda: True,
    )
    monkeypatch.setattr(
        device_mod.torch.cuda,
        "ipc_collect",
        lambda: calls.append("ipc_collect"),
    )

    fake_module = SimpleNamespace(empty_cache=lambda: calls.append("empty_cache"))
    handle = device_mod.DeviceHandle.__new__(device_mod.DeviceHandle)
    handle._forward_device = torch.device("cuda:0")
    handle._released_dp_projections = None
    handle._executor = SimpleNamespace(
        config=SimpleNamespace(enforce_eager=False),
        device_module=fake_module,
    )

    handle.empty_cache()
    assert calls == ["gc.collect", "empty_cache", "ipc_collect"]

    # When CUDA is not initialized, ipc_collect must not be called.
    calls.clear()
    monkeypatch.setattr(device_mod.torch.cuda, "is_initialized", lambda: False)
    handle.empty_cache()
    assert calls == ["gc.collect", "empty_cache"]

    # Non-CUDA devices skip ipc_collect.
    calls.clear()
    monkeypatch.setattr(device_mod.torch.cuda, "is_initialized", lambda: True)
    handle._forward_device = torch.device("cpu")
    handle.empty_cache()
    assert calls == ["gc.collect", "empty_cache"]


def test_t4_triton_rsag_release_restore_close(monkeypatch):
    """T4: TritonRSAGBackend release/restore/close are idempotent and preserve specs."""
    created: list[tuple[tuple[int, ...], int]] = []
    closed: list[tuple[tuple[int, ...], int]] = []

    class FakeState:
        def __init__(self, key):
            self.key = key
            self.closed = False

        def close(self):
            self.closed = True
            closed.append(self.key)

    backend = TritonRSAGBackend(fallback=object())

    def fake_get_or_create(group, hidden_size):
        key = (group, hidden_size)
        if key not in backend._instances:
            created.append(key)
            backend._instances[key] = FakeState(key)
        return backend._instances[key]

    monkeypatch.setattr(backend, "_get_or_create", fake_get_or_create)

    g1 = (0, 1)
    g2 = (2, 3)
    backend._get_or_create(g1, 2048)
    backend._get_or_create(g2, 4096)
    assert len(backend._instances) == 2

    backend.release()
    backend.release()  # idempotent
    assert backend._instances == {}
    assert closed == [(g1, 2048), (g2, 4096)]

    backend.restore()
    backend.restore()  # idempotent
    assert list(backend._instances.keys()) == [(g1, 2048), (g2, 4096)]
    assert created == [(g1, 2048), (g2, 4096), (g1, 2048), (g2, 4096)]

    backend.close()
    assert backend._instances == {}
    assert backend._released_specs == []


def test_t4_auto_backend_opt_in_symmetric_lifecycle(monkeypatch):
    """T4: AutoBackend registers as CommLifecycleOwner only when opted in."""
    monkeypatch.setattr(
        env_mod,
        "global_server_args_dict",
        {"enable_memory_saver": True},
        raising=False,
    )
    monkeypatch.setattr(
        registry_mod,
        "global_server_args_dict",
        {"enable_memory_saver": True},
        raising=False,
    )

    # Default off: TOKENSPEED_RELEASE_SYMMETRIC_COMM_ON_SLEEP=False
    monkeypatch.delenv("TOKENSPEED_RELEASE_SYMMETRIC_COMM_ON_SLEEP", raising=False)
    assert not registry_mod.should_release_symmetric_comm_on_sleep()

    # Opt-in on: TOKENSPEED_RELEASE_SYMMETRIC_COMM_ON_SLEEP=1
    monkeypatch.setenv("TOKENSPEED_RELEASE_SYMMETRIC_COMM_ON_SLEEP", "1")
    assert registry_mod.should_release_symmetric_comm_on_sleep()

    # If memory saver is disabled, opt-in stays False.
    monkeypatch.setattr(
        env_mod,
        "global_server_args_dict",
        {"enable_memory_saver": False},
        raising=False,
    )
    assert not registry_mod.should_release_symmetric_comm_on_sleep()

    # Re-enable memory saver and test AutoBackend lifecycle release/restore/close.
    monkeypatch.setattr(
        env_mod,
        "global_server_args_dict",
        {"enable_memory_saver": True},
        raising=False,
    )

    ab = auto_mod.AutoBackend.__new__(auto_mod.AutoBackend)
    ab._shard_exchanges = {}
    ab._shard_exchange_specs = {}
    ab._small_exchanges = {}
    ab._small_exchange_specs = {}
    ab._broadcasts = {}
    ab._broadcast_specs = {}
    ab._lifecycle_registered = False
    rsag_events: list[str] = []
    ab._rsag = SimpleNamespace(
        release=lambda: rsag_events.append("release"),
        restore=lambda: rsag_events.append("restore"),
        close=lambda: rsag_events.append("close"),
    )

    state_events: list[str] = []

    class FakeCloseable:
        def __init__(self, tag):
            self.tag = tag

        def close(self):
            state_events.append(f"close:{self.tag}")

    ab._shard_exchanges[((0, 1), 512)] = FakeCloseable("shard")
    ab._shard_exchange_specs[((0, 1), 512)] = (64, torch.bfloat16)
    ab._small_exchanges[(0, 1)] = FakeCloseable("small")
    ab._small_exchange_specs[(0, 1)] = (1024, 512, 1000)
    ab._broadcasts[(0, 1)] = FakeCloseable("bcast")
    ab._broadcast_specs[(0, 1)] = (1024, 1000)

    restored: list[str] = []
    monkeypatch.setattr(
        ab,
        "prepare_shard_exchange",
        lambda g, c, m, d: (
            restored.append("shard"),
            ab._shard_exchanges.__setitem__((g, c), FakeCloseable("shard2")),
            True,
        )[-1],
    )
    monkeypatch.setattr(
        ab,
        "prepare_small_exchange",
        lambda g, cb, fcb, t: (
            restored.append("small"),
            ab._small_exchanges.__setitem__(g, FakeCloseable("small2")),
            True,
        )[-1],
    )
    monkeypatch.setattr(
        ab,
        "prepare_broadcast",
        lambda g, cb, t: (
            restored.append("bcast"),
            ab._broadcasts.__setitem__(g, FakeCloseable("bcast2")),
            True,
        )[-1],
    )

    try:
        ab._ensure_symmetric_lifecycle_registered()
        assert ab._lifecycle_registered
        assert ab in registry_mod.comm_lifecycle_owners()

        ab.release()
        assert state_events == ["close:shard", "close:small", "close:bcast"]
        assert ab._shard_exchanges == {}
        assert ab._small_exchanges == {}
        assert ab._broadcasts == {}
        assert rsag_events == ["release"]

        ab.restore()
        assert restored == ["shard", "small", "bcast"]
        assert ((0, 1), 512) in ab._shard_exchanges
        assert (0, 1) in ab._small_exchanges
        assert (0, 1) in ab._broadcasts
        assert rsag_events == ["release", "restore"]

        ab.close()
        assert not ab._lifecycle_registered
        assert ab not in registry_mod.comm_lifecycle_owners()
        assert ab._shard_exchange_specs == {}
        assert ab._small_exchange_specs == {}
        assert ab._broadcast_specs == {}
        assert rsag_events == ["release", "restore", "release", "close"]
    finally:
        registry_mod.unregister_comm_lifecycle_owner(ab)
