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

"""The ``UpdateWeightsFromMooncake`` control operation from the device down
to the SDK call.

The Model Updater SDK is not a dependency: the adapter is exercised against a
fake module installed in ``sys.modules`` under the configured import path.
The host bootstrap test sends real ``ServerArgs`` over the control pipe to
exercise the weight-update protocol check before device initialization.
"""

from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pipe
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch

# CI registration (AST-parsed, runtime no-op).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.distributed.process_group_manager import (  # noqa: E402
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.engine.io_struct import (  # noqa: E402
    UpdateWeightFromDiskReqInput,
    UpdateWeightsFromDistributedReqInput,
    UpdateWeightsFromMooncakeReqInput,
)
from tokenspeed.runtime.execution import model_runner as runner_module  # noqa: E402
from tokenspeed.runtime.execution.ascend_memory_saver_device import (  # noqa: E402
    AscendMemorySaverDeviceHandle,
)
from tokenspeed.runtime.execution.device import DeviceHandle  # noqa: E402
from tokenspeed.runtime.execution.drafter.base import BaseDrafter  # noqa: E402
from tokenspeed.runtime.execution.model_runner import ModelRunner  # noqa: E402
from tokenspeed.runtime.execution.model_update import (  # noqa: E402
    ModelUpdateAdapter,
    model_update_adapter_for,
)
from tokenspeed.runtime.execution.weight_memory import (  # noqa: E402
    WeightMemoryState,
)
from tokenspeed.runtime.models.base import BaseCausalLM  # noqa: E402
from tokenspeed.runtime.utils.server_args import (  # noqa: E402
    ServerArgs,
    prepare_server_args,
)

# --------------------------------------------------------------------------
# Device dispatch: which models the SDK updates
# --------------------------------------------------------------------------


def _mooncake_req(version: int) -> UpdateWeightsFromMooncakeReqInput:
    return UpdateWeightsFromMooncakeReqInput(
        version=version, flush_cache=True, weight_version=None
    )


def _executor(*, draft_policy, with_draft: bool):
    target = SimpleNamespace(name="target")
    draft = SimpleNamespace(name="draft")
    runner = mock.MagicMock()
    runner.model = target
    runner.server_args = SimpleNamespace(model_update_draft_weights=draft_policy)
    runner.update_weights_from_mooncake.return_value = (True, "applied")
    return SimpleNamespace(
        model_runner=runner,
        draft_model_runner=SimpleNamespace(model=draft) if with_draft else None,
        drafter=mock.MagicMock(spec=BaseDrafter) if with_draft else None,
        device="cpu",
        # The weight update is a data-plane task: it finishes a pending draft
        # round first; none is pending here.
        complete_pending_drafting=lambda: None,
    )


@pytest.mark.parametrize(
    ("draft_policy", "with_draft", "expected"),
    [
        ("retain", True, ["target"]),
        ("refresh", True, ["target", "draft"]),
        ("refresh", False, ["target"]),
    ],
)
@pytest.mark.parametrize("snapshot", [None, {"version": 3, "publishers": []}])
def test_device_dispatches_the_model_list_by_draft_policy(
    draft_policy, with_draft, expected, snapshot
):
    executor = _executor(draft_policy=draft_policy, with_draft=with_draft)
    handle = DeviceHandle(executor, fence_l2_transfers_before_forward=False)
    req = _mooncake_req(3)
    req.snapshot = snapshot

    assert handle.update_weights(req) == (True, "applied")

    (call,) = executor.model_runner.update_weights_from_mooncake.call_args_list
    version, models = call.args
    assert version == 3
    assert call.kwargs == {"require_complete": False, "snapshot": snapshot}
    assert [model.name for model in models] == expected
    if with_draft:
        executor.drafter.on_target_weights_updated.assert_called_once_with()


def test_device_does_not_notify_the_drafter_on_failure():
    executor = _executor(draft_policy="retain", with_draft=True)
    executor.model_runner.update_weights_from_mooncake.return_value = (False, "no")
    handle = DeviceHandle(executor, fence_l2_transfers_before_forward=False)

    assert handle.update_weights(_mooncake_req(3)) == (False, "no")
    executor.drafter.on_target_weights_updated.assert_not_called()


def test_device_still_notifies_after_a_distributed_update():
    executor = _executor(draft_policy="retain", with_draft=True)
    executor.model_runner.update_weights_from_distributed.return_value = (True, "ok")
    handle = DeviceHandle(executor, fence_l2_transfers_before_forward=False)
    req = UpdateWeightsFromDistributedReqInput(
        names=[], dtype_names=[], shapes=[], flush_cache=True, weight_version=None
    )
    assert handle.update_weights(req) == (True, "ok")
    executor.drafter.on_target_weights_updated.assert_called_once_with()


# --------------------------------------------------------------------------
# Adapter and runner against a fake SDK module
# --------------------------------------------------------------------------

_CONFIG = {
    "weight_store_config": {"metadata_server": "etcd://x"},
    "local_host": "10.0.0.1",
    "hf_type": "deepseek_v3",
    "hf_safetensors_path": "/ckpt",
}


class _FakeSdk(ModuleType):
    """The surface the adapter uses, recording every construction."""

    def __init__(self) -> None:
        super().__init__("fake_model_updater")
        sdk = self
        self.stores: list = []
        self.updater_configs: list = []
        self.updates: list = []
        self.fail_with: Exception | None = None
        self.result: object | None = None
        self.partial = False

        class EngineType:
            members = {"FLUENT_LLM": "fluent-llm"}

            def __class_getitem__(cls, name):
                return cls.members[name]

        class FluentLlmModelUpdateInitConfig(SimpleNamespace):
            @classmethod
            def from_dict(cls, data):
                return cls(**data)

        class FluentLlmEngineConfig(SimpleNamespace):
            pass

        class ModelUpdaterConfig(SimpleNamespace):
            pass

        class MooncakeWeightStore:
            def __init__(self, store_config, *, local_host):
                self.store_config = store_config
                self.local_host = local_host
                sdk.stores.append(self)

        class _Updater:
            def update_weights(self, models, *, version):
                if sdk.fail_with is not None:
                    raise sdk.fail_with
                for model in models:
                    model.load_weights([("a", torch.ones(1))])
                    if not sdk.partial:
                        model.load_weights([("b", torch.ones(1))])
                sdk.updates.append((models, version))
                return {"version": version} if sdk.result is None else sdk.result

        def make_model_updater(config, *, weight_store):
            sdk.updater_configs.append((config, weight_store))
            return _Updater()

        self.EngineType = EngineType
        self.FluentLlmModelUpdateInitConfig = FluentLlmModelUpdateInitConfig
        self.FluentLlmEngineConfig = FluentLlmEngineConfig
        self.ModelUpdaterConfig = ModelUpdaterConfig
        self.MooncakeWeightStore = MooncakeWeightStore
        self.make_model_updater = make_model_updater


@pytest.fixture
def sdk(monkeypatch):
    module = _FakeSdk()
    monkeypatch.setitem(sys.modules, "fake_model_updater", module)
    return module


def _adapter(reader_rank=5, engine_type="fluent_llm", module="fake_model_updater"):
    return ModelUpdateAdapter(
        sdk_module=module,
        config_json=json.dumps(_CONFIG),
        engine_type=engine_type,
        reader_rank=reader_rank,
    )


def test_adapter_builds_the_sdk_client_once_on_first_update(sdk):
    adapter = _adapter(reader_rank=5)
    assert sdk.stores == []
    model = mock.MagicMock()

    assert adapter.update([model], 9) == "{'version': 9}"
    assert adapter.update([model], 10) == "{'version': 10}"

    (store,) = sdk.stores
    assert (store.store_config, store.local_host) == (
        _CONFIG["weight_store_config"],
        "10.0.0.1",
    )
    ((config, weight_store),) = sdk.updater_configs
    assert weight_store is store
    assert config.role == "target"
    assert config.reader_rank == 5
    assert config.engine_type == "fluent-llm"
    assert (config.engine_config.hf_type, config.engine_config.hf_safetensors_path) == (
        "deepseek_v3",
        "/ckpt",
    )
    assert [version for _, version in sdk.updates] == [9, 10]


def test_adapter_reports_a_missing_sdk_module_clearly():
    adapter = _adapter(module="definitely_not_installed_sdk")
    with pytest.raises(ImportError, match="--model-update-sdk-module"):
        adapter.update([mock.MagicMock()], 1)


def test_adapter_forwards_snapshot_metadata_to_the_selected_sdk(sdk):
    class SnapshotUpdater:
        def __init__(self):
            self.received = None

        def update_weights(self, models, *, version, snapshot):
            self.received = (models, version, snapshot)
            return "loaded"

    updater = SnapshotUpdater()
    adapter = _adapter()
    adapter._updater = updater
    models = []
    snapshot = {"version": 7, "publishers": [{"offset": (1 << 63) + 99}]}
    assert adapter.update(models, 7, snapshot=snapshot) == "loaded"
    assert updater.received == (models, 7, snapshot)
    assert updater.received[2] is snapshot


def test_adapter_rejects_non_dictionary_snapshot_before_creating_the_sdk(sdk):
    adapter = _adapter()
    with pytest.raises(TypeError, match="snapshot must be a dictionary"):
        adapter.update([], 7, snapshot=[])
    assert sdk.stores == []


def test_version_only_sdk_cannot_silently_ignore_explicit_snapshot(sdk):
    adapter = _adapter()
    with pytest.raises(TypeError, match="snapshot"):
        adapter.update([], 7, snapshot={"version": 7})


def test_adapter_rejects_an_unknown_engine_type(sdk):
    adapter = _adapter(engine_type="other_engine")
    with pytest.raises(ValueError, match="--model-update-engine-type"):
        adapter.update([mock.MagicMock()], 1)


def _runner(server_args, global_rank=3, is_draft_worker=False):
    runner = object.__new__(ModelRunner)
    runner.mapping = Mapping(rank=global_rank, world_size=8)
    runner.server_args = server_args
    runner.global_rank = global_rank
    runner.device = "cuda"
    runner.gpu_id = 0
    runner.model_update = model_update_adapter_for(
        server_args, global_rank=global_rank, is_draft_worker=is_draft_worker
    )
    return runner


def _model_update_args(**overrides):
    args = dict(
        peer_prefix_port=None,
        load_format="auto",
        enable_memory_saver=False,
        model_update_config=json.dumps(_CONFIG),
        model_update_sdk_module="fake_model_updater",
        model_update_engine_type="fluent_llm",
        model_update_draft_weights="retain",
    )
    args.update(overrides)
    return SimpleNamespace(**args)


@pytest.mark.parametrize("backend", ["cuda", "npu"])
def test_runner_uses_the_global_rank_as_reader_rank_and_wraps_a_session(
    sdk, monkeypatch, backend
):
    monkeypatch.setattr(torch.cuda, "empty_cache", mock.Mock())
    monkeypatch.setattr(torch.cuda, "synchronize", mock.Mock())
    runner = _runner(_model_update_args(), global_rank=3)
    runner.device = backend
    if backend == "npu":
        monkeypatch.setattr(torch, "get_device_module", lambda _: torch.cuda)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls: list = []

        def load_weights(self, weights):
            self.calls.append([name for name, _ in weights])

    model = _Model()
    ok, message = runner.update_weights_from_mooncake(
        4, [model], require_complete=False
    )

    assert ok, message
    assert "4" in message
    assert sdk.updater_configs[0][0].reader_rank == 3
    assert model.calls == [["a"], ["b"]]
    torch.cuda.empty_cache.assert_called_once_with()
    torch.cuda.synchronize.assert_called_once()


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_runner_turns_an_sdk_error_into_a_failed_result(
    sdk, monkeypatch, cleanup_fails
):
    cleanup_error = RuntimeError("cache cleanup failed") if cleanup_fails else None
    monkeypatch.setattr(torch.cuda, "empty_cache", mock.Mock(side_effect=cleanup_error))
    monkeypatch.setattr(torch.cuda, "synchronize", mock.Mock())
    sdk.fail_with = RuntimeError("store unreachable")
    runner = _runner(_model_update_args())

    assert runner.update_weights_from_mooncake(
        4, [mock.MagicMock()], require_complete=False
    ) == (
        False,
        "store unreachable",
    )
    # The SDK's staging buffers are released on the failure path too.
    torch.cuda.empty_cache.assert_called_once_with()


@pytest.mark.parametrize("device", ["cuda", "npu"])
@pytest.mark.parametrize("peer_port", [None, 7100])
@pytest.mark.parametrize("sdk_fails", [False, True])
def test_saver_preserves_first_mooncake_error(
    sdk, monkeypatch, sdk_fails, device, peer_port
):
    runner = _runner(
        _model_update_args(enable_memory_saver=True, peer_prefix_port=peer_port)
    )
    runner.device = device
    backend = mock.Mock()
    if sdk_fails:
        sdk.fail_with = RuntimeError("SDK submission failed")
        expected = "SDK submission failed"
    else:
        expected = "copy completion failed"
    backend.synchronize.side_effect = (
        [RuntimeError("cleanup sync failed")]
        if sdk_fails
        else [RuntimeError(expected), RuntimeError("cleanup sync failed")]
    )
    backend.empty_cache.side_effect = RuntimeError("cache cleanup failed")
    monkeypatch.setattr(torch, "get_device_module", lambda _: backend)

    assert runner.update_weights_from_mooncake(
        4, [_TinyDiscardModel()], require_complete=False
    ) == (False, expected)
    backend.empty_cache.assert_called_once_with()


def test_gpu_sdk_cleanup_failure_still_propagates(sdk, monkeypatch):
    runner = _runner(_model_update_args())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: None)

    def fail_cleanup():
        raise RuntimeError("cache cleanup failed")

    monkeypatch.setattr(torch.cuda, "empty_cache", fail_cleanup)
    with pytest.raises(RuntimeError, match="cache cleanup failed"):
        runner.update_weights_from_mooncake(
            4, [_TinyDiscardModel()], require_complete=False
        )


def test_runner_without_model_update_config_fails_the_request():
    runner = _runner(_model_update_args(model_update_config=None))
    ok, message = runner.update_weights_from_mooncake(
        4, [mock.MagicMock()], require_complete=False
    )
    assert not ok
    assert "--model-update-config" in message


def test_only_the_target_runner_owns_an_adapter():
    args = _model_update_args()
    assert isinstance(
        model_update_adapter_for(args, global_rank=0, is_draft_worker=False),
        ModelUpdateAdapter,
    )
    assert model_update_adapter_for(args, global_rank=0, is_draft_worker=True) is None
    draft = _runner(args, is_draft_worker=True)
    ok, message = draft.update_weights_from_mooncake(
        4, [mock.MagicMock()], require_complete=False
    )
    assert not ok
    assert "target runner" in message


# --------------------------------------------------------------------------
# Server args
# --------------------------------------------------------------------------

_FLAGS = [
    "--model-update-sdk-module",
    "fake_model_updater",
    "--model-update-engine-type",
    "fluent_llm",
    "--model-update-draft-weights",
    "retain",
]


def test_server_args_parse_the_model_update_flags_together():
    args = prepare_server_args(
        ["model-x", "--model-update-config", json.dumps(_CONFIG), *_FLAGS]
    )
    assert json.loads(args.model_update_config) == _CONFIG
    assert args.model_update_sdk_module == "fake_model_updater"
    assert args.model_update_engine_type == "fluent_llm"
    assert args.model_update_draft_weights == "retain"


def test_server_args_default_to_no_model_update():
    args = ServerArgs(model="model-x")
    assert args.model_update_config is None
    assert args.model_update_sdk_module is None
    assert args.model_update_engine_type is None
    assert args.model_update_draft_weights is None


def test_server_args_require_every_companion_flag_with_the_config():
    with pytest.raises(ValueError, match="--model-update-draft-weights"):
        prepare_server_args(
            ["model-x", "--model-update-config", json.dumps(_CONFIG), *_FLAGS[:4]]
        )


def test_server_args_reject_companion_flags_without_the_config():
    with pytest.raises(ValueError, match="require --model-update-config"):
        prepare_server_args(["model-x", *_FLAGS])


def test_server_args_reject_a_non_object_config():
    with pytest.raises(ValueError, match="JSON object"):
        prepare_server_args(["model-x", "--model-update-config", "[1]", *_FLAGS])


class _TinyDiscardModel(BaseCausalLM):
    """A complete streamed checkpoint and derived buffer, all on the CPU."""

    supports_weight_discard = True

    def __init__(self):
        super().__init__(
            config=SimpleNamespace(), mapping=SimpleNamespace(), encoder_only=True
        )
        self.a = torch.nn.Parameter(torch.tensor([4.0]))
        self.b = torch.nn.Parameter(torch.tensor([5.0]))
        self.register_buffer("constant", torch.tensor([7]))
        self.register_buffer("total", torch.tensor([9.0]))

    def required_weight_update_names(self):
        return {"a", "b"}

    def weight_discard_preserved_tensors(self):
        return (self.constant,)

    def load_weights(self, weights):
        loaded = set()
        with torch.no_grad():
            for name, value in weights:
                getattr(self, name).copy_(value)
                loaded.add(name)
        self.post_load_weights()
        return loaded

    def post_load_weights(self):
        with torch.no_grad():
            self.total.copy_(self.a + self.b)


def _discard_device(monkeypatch, *, backend):
    # Only transport/device operations are replaced. The handle, runner,
    # updater adapter, session, model and validity state are the real classes.
    monkeypatch.setattr(torch.cuda, "empty_cache", mock.Mock())
    monkeypatch.setattr(torch.cuda, "synchronize", mock.Mock())
    model = _TinyDiscardModel()
    state = WeightMemoryState(policy="discard", models=[model])
    runner = _runner(_model_update_args(enable_memory_saver=True))
    runner.model = model
    runner.device = backend
    if backend == "npu":
        monkeypatch.setattr(torch, "get_device_module", lambda _: torch.cuda)
    executor = _executor(draft_policy="retain", with_draft=False)
    executor.model_runner = runner
    return (
        DeviceHandle(
            executor,
            weight_memory=state,
            fence_l2_transfers_before_forward=False,
        ),
        state,
        model,
    )


def _lose_weight_pages(state, model):
    state.mark_kv_released()

    def lose_pages():
        with torch.no_grad():
            model.a.fill_(float("nan"))
            model.b.fill_(float("nan"))
            model.total.fill_(float("nan"))
            model.constant.zero_()

    state.release(lose_pages)


@pytest.mark.parametrize("policy", ["cpu_backup", "discard"])
@pytest.mark.parametrize(
    "request_type", [UpdateWeightFromDiskReqInput, UpdateWeightsFromMooncakeReqInput]
)
def test_ascend_saver_requires_cache_flush_before_weight_update(policy, request_type):
    model = _TinyDiscardModel()
    state = WeightMemoryState(policy=policy, models=[model])
    state.mark_kv_released()
    executor = _executor(draft_policy="retain", with_draft=False)
    handle = AscendMemorySaverDeviceHandle(
        executor, weight_memory=state, fence_l2_transfers_before_forward=False
    )
    fields = {"model_path": "/checkpoint-b"}
    if request_type is UpdateWeightsFromMooncakeReqInput:
        fields = {"version": 2, "weight_version": None}

    ok, message = handle.update_weights(request_type(flush_cache=False, **fields))

    assert not ok and "require flush_cache=true" in message
    assert state.valid and not state.updating and not state.failed
    assert state.kv_released


@pytest.mark.parametrize(
    "backend,result", [("cuda", None), ("cuda", False), ("npu", False)]
)
def test_discarded_device_waits_for_global_commit_before_kv_wake(
    sdk, monkeypatch, backend, result
):
    sdk.result = result
    handle, state, model = _discard_device(monkeypatch, backend=backend)
    address = model.a.data_ptr()
    _lose_weight_pages(state, model)
    state.resume(lambda: None)
    assert model.constant.item() == 7
    with pytest.raises(RuntimeError, match="unavailable"):
        handle.before_kv_resume()

    success, message = handle.update_weights(_mooncake_req(11))
    assert success, message
    assert model.a.item() == model.b.item() == 1
    assert model.total.item() == 2
    assert model.a.data_ptr() == address
    # Even a fully loaded local checkpoint stays unavailable until Rust
    # reports success across the whole replica and all DP ranks.
    with pytest.raises(RuntimeError, match="unavailable"):
        handle.before_kv_resume()
    handle.commit_weight_update(True)
    handle.before_kv_resume()
    state.require_usable()
    assert sdk.updates[0][1] == 11
    if result is False:
        assert message == "applied model version 11: False"


@pytest.mark.parametrize("fail_load", [False, True])
def test_snapshot_update_obeys_the_discard_commit_boundary(sdk, monkeypatch, fail_load):
    snapshot = {"version": 11, "zlib_base64": "opaque-publication-directory"}

    class SnapshotUpdater:
        def update_weights(self, models, *, version, snapshot):
            if snapshot != {
                "version": version,
                "zlib_base64": "opaque-publication-directory",
            }:
                raise ValueError("publication metadata was changed")
            if fail_load:
                raise RuntimeError("snapshot store unavailable")
            for model in models:
                model.load_weights([("a", torch.tensor([2.0]))])
                model.load_weights([("b", torch.tensor([3.0]))])
            return "loaded snapshot"

    monkeypatch.setattr(
        sdk, "make_model_updater", lambda config, *, weight_store: SnapshotUpdater()
    )
    handle, state, model = _discard_device(monkeypatch, backend="cuda")
    address = model.a.data_ptr()
    _lose_weight_pages(state, model)
    state.resume(lambda: None)
    request = _mooncake_req(11)
    request.snapshot = snapshot

    success, message = handle.update_weights(request)
    assert success is not fail_load, message
    with pytest.raises(RuntimeError, match="restart" if fail_load else "unavailable"):
        handle.before_kv_resume()
    handle.commit_weight_update(success)
    if fail_load:
        assert "snapshot store unavailable" in message
        with pytest.raises(RuntimeError, match="restart"):
            handle.before_kv_resume()
    else:
        handle.before_kv_resume()
        state.require_usable()
        assert (model.a.item(), model.b.item(), model.total.item()) == (2, 3, 5)
        assert model.constant.item() == 7
        assert model.a.data_ptr() == address


@pytest.mark.parametrize("remote_failure", [False, True])
def test_discarded_device_poisoned_by_local_or_remote_update_failure(
    sdk, monkeypatch, remote_failure
):
    handle, state, model = _discard_device(monkeypatch, backend="cuda")
    _lose_weight_pages(state, model)
    state.resume(lambda: None)
    if not remote_failure:
        sdk.fail_with = RuntimeError("weight store read failed")
    success, message = handle.update_weights(_mooncake_req(11))
    assert success is remote_failure
    if not remote_failure:
        assert "weight store read failed" in message
    handle.commit_weight_update(False)
    assert state.failed
    with pytest.raises(RuntimeError, match="restart"):
        handle.before_kv_resume()
    with pytest.raises(RuntimeError, match="restart"):
        state.require_usable()
    sdk.fail_with = None
    success, message = handle.update_weights(_mooncake_req(12))
    assert not success and "restart" in message


@pytest.mark.parametrize("unmapped", [False, True])
def test_discarded_device_rejects_update_before_kv_release_or_weight_remap(
    sdk, monkeypatch, unmapped
):
    handle, state, model = _discard_device(monkeypatch, backend="cuda")
    if unmapped:
        _lose_weight_pages(state, model)
    # The control plane's admission check refuses without touching anything.
    ready, reason = handle.check_weight_update(_mooncake_req(11))
    assert not ready
    assert ("Resume weight storage" if unmapped else "Release KV") in reason
    assert not state.failed and not state.updating
    # A direct call refuses the same way.
    success, message = handle.update_weights(_mooncake_req(11))
    assert (success, message) == (False, reason)
    assert sdk.stores == []
    assert sdk.updates == []
    assert not state.failed and not state.updating
    if unmapped:
        state.resume(lambda: None)
    else:
        # Never released: the old weights stay usable.
        state.require_usable()
        assert (model.a.item(), model.b.item()) == (4, 5)
        state.mark_kv_released()
    # Once every rank passes the check, the same request loads and commits.
    assert handle.check_weight_update(_mooncake_req(11))[0]
    assert not state.updating
    success, message = handle.update_weights(_mooncake_req(11))
    assert success, message
    handle.commit_weight_update(True)
    handle.before_kv_resume()
    assert (model.a.item(), model.b.item(), model.total.item()) == (1, 1, 2)


def test_peer_owner_without_owned_updates_is_refused_at_admission(monkeypatch):
    handle, state, _ = _discard_device(monkeypatch, backend="cuda")
    controller = mock.Mock(released=False, owned_updates_enabled=False)
    monkeypatch.setattr(handle, "_peer_weight_controllers", lambda: [controller])
    request = _mooncake_req(11)

    ready, reason = handle.check_weight_update(request)
    assert not ready
    assert "immutable" in reason
    assert not state.failed and not state.updating

    # The direct call refuses before begin_update, so serving stays usable.
    assert handle.update_weights(request) == (False, reason)
    assert not state.failed and not state.updating
    state.require_usable()

    # The model's declaration admits the same request once its storage is ready.
    controller.owned_updates_enabled = True
    state.mark_kv_released()
    assert handle.check_weight_update(request)[0]


def test_discarded_device_refuses_partial_non_sdk_updates(sdk, monkeypatch):
    handle, state, model = _discard_device(monkeypatch, backend="cuda")
    _lose_weight_pages(state, model)
    state.resume(lambda: None)
    success, message = handle.update_weights(
        UpdateWeightsFromDistributedReqInput(
            names=[], dtype_names=[], shapes=[], flush_cache=True, weight_version=None
        )
    )
    assert not success
    assert "complete Model Updater SDK update" in message
    assert sdk.updates == []
    assert not state.failed and not state.updating
    # The refusal touched nothing: a complete SDK update still loads.
    assert handle.check_weight_update(_mooncake_req(11))[0]
    success, message = handle.update_weights(_mooncake_req(11))
    assert success, message
    handle.commit_weight_update(True)
    handle.before_kv_resume()
    assert model.total.item() == 2


@pytest.mark.parametrize("policy", ["retain", "refresh"])
@pytest.mark.parametrize("fail", [False, True])
def test_ascend_mooncake_stream_reaches_npu_with_shared_draft(
    sdk, monkeypatch, policy, fail
):
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU required")

    class Draft(_TinyDiscardModel):
        def required_weight_update_names(self):
            return {"a"}

    target = _TinyDiscardModel().to("npu")
    draft = Draft().to("npu")
    draft.b = target.b
    addresses = (target.a.data_ptr(), draft.a.data_ptr(), draft.b.data_ptr())

    class Updater:
        def update_weights(self, models, *, version, snapshot=None):
            if snapshot != {"version": version}:
                raise ValueError("wrong snapshot")
            models[0].load_weights([("a", torch.full((1,), 10.0))])
            if not fail or policy == "refresh":
                models[0].load_weights([("b", torch.full((1,), 20.0, device="npu"))])
            if len(models) > 1 and not fail:
                models[1].load_weights([("a", torch.full((1,), 30.0))])
            return "loaded"

    monkeypatch.setattr(
        sdk, "make_model_updater", lambda config, *, weight_store: Updater()
    )
    runner = _runner(
        _model_update_args(enable_memory_saver=True, model_update_draft_weights=policy)
    )
    runner.device = "npu"
    runner.model = target
    executor = _executor(draft_policy=policy, with_draft=True)
    executor.device = "npu:0"
    executor.model_runner = runner
    executor.draft_model_runner.model = draft
    models = [target, draft] if policy == "refresh" else [target]
    state = WeightMemoryState(policy="discard", models=models)
    state.mark_kv_released()
    handle = AscendMemorySaverDeviceHandle(
        executor, weight_memory=state, fence_l2_transfers_before_forward=False
    )
    if policy == "refresh":
        ok, reason = handle.check_weight_update(
            UpdateWeightFromDiskReqInput(model_path=".")
        )
        assert not ok and "target and refresh draft together" in reason
    request = _mooncake_req(11)
    request.snapshot = {"version": 11}
    success, message = handle.update_weights(request)
    assert success is not fail, message
    with pytest.raises(RuntimeError, match="restart" if fail else "unavailable"):
        handle.before_kv_resume()
    handle.commit_weight_update(success)
    if fail:
        assert "missing checkpoint weights" in message
        assert target.total.item() == 9  # Neither model ran its post-load hook.
        with pytest.raises(RuntimeError, match="restart"):
            handle.before_kv_resume()
    else:
        handle.before_kv_resume()
        assert (target.a.item(), target.b.item(), target.total.item()) == (10, 20, 30)
        assert draft.a.item() == (30 if policy == "refresh" else 4)
        assert draft.b.item() == 20
        assert addresses == (
            target.a.data_ptr(),
            draft.a.data_ptr(),
            draft.b.data_ptr(),
        )


@pytest.mark.parametrize(
    "partial,global_commit", [(True, False), (False, False), (False, True)]
)
@pytest.mark.parametrize("startup_format", ["dummy", "safetensors"])
@pytest.mark.parametrize("device", ["cuda", "npu"])
def test_peer_weightstore_load_requires_complete_replica_commit(
    sdk, monkeypatch, startup_format, partial, global_commit, device
):
    monkeypatch.setattr(torch.cuda, "empty_cache", mock.Mock())
    monkeypatch.setattr(torch.cuda, "synchronize", mock.Mock())
    monkeypatch.setattr(torch, "get_device_module", lambda _: torch.cuda)
    sdk.partial = partial
    args = _model_update_args(
        enable_memory_saver=True, peer_prefix_port=7100, load_format=startup_format
    )
    runner = _runner(args)
    runner.peer_checkpoint_id = "bootstrap-id"
    runner.model = _TinyDiscardModel()
    runner.device = device
    state = WeightMemoryState(policy="cpu_backup", models=[runner.model])
    state.mark_kv_released()
    executor = _executor(draft_policy="retain", with_draft=False)
    executor.model_runner = runner
    handle_type = AscendMemorySaverDeviceHandle if device == "npu" else DeviceHandle
    handle = handle_type(
        executor,
        weight_memory=state,
        rebuild_peer_geometry=lambda _: None,
        fence_l2_transfers_before_forward=False,
    )

    success, message = handle.update_weights(_mooncake_req(11))
    assert success is not partial, message
    if partial:
        assert "missing checkpoint weights" in message
    assert runner.peer_checkpoint_id == "bootstrap-id"
    handle.commit_weight_update(global_commit)
    if global_commit:
        assert runner.peer_checkpoint_id is None
        sdk.partial = True
        success, message = handle.update_weights(_mooncake_req(12))
        assert not success and "missing checkpoint weights" in message
        handle.commit_weight_update(False)
        with pytest.raises(RuntimeError, match="restart"):
            state.require_usable()
    else:
        assert runner.peer_checkpoint_id == "bootstrap-id"


def test_ascend_backup_sdk_accepts_partial_updates_without_a_discard_contract(
    sdk, monkeypatch
):
    class BackupModel(_TinyDiscardModel):
        supports_weight_discard = False

        def required_weight_update_names(self):
            raise NotImplementedError("No complete replacement contract")

    class Updater:
        def update_weights(self, models, *, version):
            models[0].load_weights([("a", torch.full((1,), 20.0))])
            return "partial"

    monkeypatch.setattr(
        sdk, "make_model_updater", lambda config, *, weight_store: Updater()
    )
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda _: SimpleNamespace(synchronize=lambda _: None, empty_cache=lambda: None),
    )
    model = BackupModel()
    before_b = model.b.detach().clone()
    state = WeightMemoryState(policy="cpu_backup", models=[model])
    runner = _runner(_model_update_args(enable_memory_saver=True))
    runner.device = "npu"
    runner.model = model
    executor = _executor(draft_policy="retain", with_draft=False)
    executor.model_runner = runner
    handle = AscendMemorySaverDeviceHandle(
        executor, weight_memory=state, fence_l2_transfers_before_forward=False
    )
    ok, message = handle.update_weights(_mooncake_req(12))
    assert ok, message
    handle.commit_weight_update(True)
    state.require_usable()
    assert model.a.item() == 20
    torch.testing.assert_close(model.b, before_b)
    assert model.total.item() == 20 + before_b.item()


def test_device_without_memory_saver_admits_every_weight_load():
    handle = DeviceHandle(
        _executor(draft_policy="retain", with_draft=False),
        fence_l2_transfers_before_forward=False,
    )
    assert handle.check_weight_update(_mooncake_req(3)) == (
        True,
        "ready for weight update",
    )
    with pytest.raises(TypeError, match="weight-load request"):
        handle.check_weight_update(object())


def _bootstrap_args(*, device: str, memory_saver: bool, role: str) -> ServerArgs:
    args = ServerArgs(
        model="x",
        device=device,
        enable_memory_saver=memory_saver,
        weight_memory_policy="cpu_backup" if memory_saver else None,
        disaggregation_mode=role,
        disable_prefill_graph=device == "npu",
        disable_pdl=device == "npu",
    )
    args.mapping.rank = 0
    return args


@pytest.mark.parametrize(
    "device,role,memory_saver,protocol,required",
    [
        ("cuda", "null", True, None, 3),
        ("cuda", "null", True, 1, 3),
        ("cuda", "null", True, 2, 3),
        ("cuda", "null", True, 3, None),
        ("cuda", "prefill", True, 3, None),
        ("cuda", "decode", True, 3, None),
        ("cuda", "null", False, None, None),
        ("cuda", "encode", True, 2, None),
        ("npu", "null", True, None, 3),
        ("npu", "null", True, 1, 3),
        ("npu", "null", True, 2, 3),
        ("npu", "null", True, 3, None),
        ("npu", "prefill", True, 3, None),
        ("npu", "decode", True, 3, None),
        ("npu", "null", False, None, None),
        ("npu", "encode", False, 2, None),
        ("npu", "encode", True, 2, None),
    ],
)
def test_host_protocol_and_capability_agree_before_device_build(
    monkeypatch, device, role, memory_saver, protocol, required
):
    from tokenspeed.runtime.engine import rust_host

    if memory_saver and device == "npu":
        # The bootstrap only needs the backend capability before device setup.
        # This keeps the protocol matrix independent of the optional allocator.
        module = ModuleType("tokenspeed.runtime.utils.ascend_memory_saver_adapter")

        class NpuSaver:
            requires_replica_memory_transitions = True

        module.AscendMemorySaverAdapter = NpuSaver
        monkeypatch.setitem(sys.modules, module.__name__, module)

    expected = memory_saver and role != "encode"
    built = object()
    build = mock.Mock(return_value=built)
    monkeypatch.setattr(
        rust_host, "EncodeBootstrap" if role == "encode" else "HostBootstrap", build
    )
    receiver, sender = Pipe(duplex=True)
    with receiver, sender:
        sender.send(
            (
                _bootstrap_args(device=device, memory_saver=memory_saver, role=role),
                None,
                None,
            )
        )
        fd = os.dup(receiver.fileno())
        capability, start = rust_host.prepare_bootstrap(fd)
        assert capability is expected
        build.assert_not_called()

        def invoke():
            return start(
                None, protocol if protocol is not None else 0, None, None, None
            )

        if required is not None:
            with pytest.raises(RuntimeError, match=f"protocol {required}"):
                invoke()
            build.assert_not_called()
        else:
            assert invoke() is built
            if role != "encode":
                assert build.call_args.kwargs["replica_memory_transitions"] is expected


@pytest.mark.parametrize(
    "l2,snapshot,protocol", [(True, False, 4), (False, True, 5), (True, True, 5)]
)
def test_host_cache_sleep_requires_host_clear_protocol(
    monkeypatch, l2, snapshot, protocol
):
    from tokenspeed.runtime.engine import rust_host

    args = _bootstrap_args(device="cuda", memory_saver=True, role="null")
    args.release_host_cache_on_sleep = l2
    args.release_snapshot_on_sleep = snapshot
    build = mock.Mock()
    monkeypatch.setattr(rust_host, "HostBootstrap", build)
    receiver, sender = Pipe(duplex=True)
    with receiver, sender:
        sender.send((args, None, None))
        coordinated, start = rust_host.prepare_bootstrap(os.dup(receiver.fileno()))
        assert coordinated
        with pytest.raises(RuntimeError, match=f"protocol {protocol}"):
            start(None, protocol - 1, None, None, None)
        build.assert_not_called()
        start(None, protocol, None, None, None)
        build.assert_called_once()


@pytest.mark.parametrize("memory_saver", [False, True])
@pytest.mark.parametrize("has_peer_outbox", [False, True])
def test_host_bootstrap_requires_peer_outbox_for_peer_prefix_sharing(
    monkeypatch, has_peer_outbox, memory_saver
):
    from tokenspeed.runtime.engine import rust_host

    built = object()
    build = mock.Mock(return_value=built)
    monkeypatch.setattr(rust_host, "HostBootstrap", build)
    args = ServerArgs(
        model="x",
        device="cuda",
        peer_prefix_port=7100,
        peer_prefix_landing_tier="host",
        enable_memory_saver=memory_saver,
        weight_memory_policy="cpu_backup" if memory_saver else None,
        weight_version="v1",
    )
    peer_outbox = object() if has_peer_outbox else None
    shared_l2_handle = object()
    receiver, sender = Pipe(duplex=True)
    with receiver, sender:
        sender.send((args, None, None))
        fd = os.dup(receiver.fileno())
        capability, start = rust_host.prepare_bootstrap(fd)
        assert capability is memory_saver
        build.assert_not_called()

        def invoke():
            return start(
                None, 3 if memory_saver else 2, None, peer_outbox, shared_l2_handle
            )

        if has_peer_outbox:
            assert invoke() is built
            assert build.call_args.args[-2:] == (peer_outbox, shared_l2_handle)
        else:
            with pytest.raises(RuntimeError, match="--peer-prefix-port requires"):
                invoke()
            build.assert_not_called()


@pytest.fixture(autouse=True)
def _local_weight_update_group(monkeypatch):
    # These CPU adapter tests lack a process group; the multiprocess session
    # regression exercises real rank agreement and collective post-load hooks.
    monkeypatch.setattr(pg_manager, "get_process_group", lambda *a, **kw: None)
