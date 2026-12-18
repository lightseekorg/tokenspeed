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

"""Startup checkpoint metadata remains usable after the source is removed."""

import hashlib
import json
import os
import shutil
import sys
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu", exclusive_group="process-groups")

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.distributed.process_group_manager import process_group_manager
from tokenspeed.runtime.engine.io_struct import UpdateWeightFromDiskReqInput
from tokenspeed.runtime.execution import weight_loader
from tokenspeed.runtime.execution.model_runner import ModelRunner
from tokenspeed.runtime.execution.weight_loader import WeightLoader
from tokenspeed.runtime.model_loader import loader as loader_module
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter


class _CheckpointLinear(torch.nn.Linear):
    """Canonical checkpoint weights are transposed during loading."""

    def __init__(self):
        super().__init__(3, 4)

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        for name, tensor in weights:
            params[name].data.copy_(
                tensor.reshape(3, 4).T if name == "weight" else tensor
            )


def _write_checkpoint(directory, scale):
    directory.mkdir(parents=True, exist_ok=True)
    tensors = {
        "weight": torch.arange(12, dtype=torch.float32).reshape(3, 4) * scale,
        "bias": torch.arange(4, dtype=torch.float32) * scale,
    }
    save_file(tensors, str(directory / "model.safetensors"))
    return tensors


def _startup_runner(source, startup_format, model_type, monkeypatch):
    # Only accelerator setup is substituted; model/checkpoint IO and reloads are real.
    monkeypatch.setattr(weight_loader, "get_available_gpu_memory", lambda *args: 0.0)
    monkeypatch.setattr(
        weight_loader, "DeviceConfig", lambda device: SimpleNamespace(device=device)
    )
    monkeypatch.setattr(loader_module, "_initialize_model", lambda *args: model_type())
    runner = ModelRunner.__new__(ModelRunner)
    runner.device = "cpu"
    runner.gpu_id = 0
    runner.checkpoint_load_group = None
    runner.mapping = Mapping(rank=0)
    runner.model_config = SimpleNamespace(
        model_path=str(source),
        mapping=runner.mapping,
        revision=None,
        dtype=torch.float32,
        vocab_size=4,
    )
    runner.server_args = SimpleNamespace(
        enable_memory_saver=False,
        weight_memory_policy=None,
        load_format=startup_format,
        download_dir=None,
        model_loader_extra_config={},
        ext_yaml=None,
        weight_loader_prefetch_checkpoints=False,
        weight_loader_prefetch_num_threads=1,
        kv_cache_dtype="bfloat16",
        quantization_param_path=None,
        model_update_draft_weights=None,
    )
    runner.is_draft_worker = False
    runner.memory_saver_adapter = TorchMemorySaverAdapter.create(False, device="cpu")
    runner._disk_reload_shapes = {}
    return runner


def test_remappable_bootstrap_identifies_loaded_snapshot_with_updater(
    tmp_path, monkeypatch
):
    cache = tmp_path / "models--org--model"
    (cache / "refs").mkdir(parents=True)
    a, b = [cache / "snapshots" / (c * 40) for c in ("a", "b")]
    _write_checkpoint(a, scale=1)
    expected = _write_checkpoint(b, scale=2)
    resolved = iter((b, a))
    monkeypatch.delenv("TOKENSPEED_USE_MODELSCOPE", raising=False)
    monkeypatch.setattr(
        loader_module,
        "download_weights_from_hf",
        lambda *args, **kwargs: str(next(resolved)),
    )
    monkeypatch.setattr(
        loader_module,
        "download_safetensors_index_file_from_hf",
        lambda *args, **kwargs: None,
    )

    class WithSideTable(_CheckpointLinear):
        def bind_checkpoint_dir(self, folder):
            self.side_table_dir = folder

    def load(path, fmt="safetensors"):
        runner = _startup_runner(path, fmt, WithSideTable, monkeypatch)
        runner.device = "npu"
        runner.server_args.enable_memory_saver = True
        runner.server_args.peer_prefix_port = 7100
        runner.server_args.model_update_config = '{"backend":"weight_store"}'
        runner.server_args.weight_memory_policy = "cpu_backup"
        runner.model_config.hf_config = SimpleNamespace(_commit_hash=a.name)
        monkeypatch.setattr(
            weight_loader, "DeviceConfig", lambda _: SimpleNamespace(device="cpu")
        )
        runner.load_model()
        return runner

    hub = load("org/model")
    assert hub.model.side_table_dir == str(b)
    assert torch.equal(hub.model.weight, expected["weight"].T)
    assert hub.peer_checkpoint_id is not None
    assert hub.peer_checkpoint_id == load(b).peer_checkpoint_id
    assert hub.peer_checkpoint_id != load(a).peer_checkpoint_id
    dummy_id = load(a, "dummy").peer_checkpoint_id
    assert dummy_id is not None and dummy_id != load(a, "dummy").peer_checkpoint_id


@pytest.mark.parametrize(
    "startup_format,source_kind",
    [
        ("auto", "local"),
        ("dummy", "local"),
        ("runai_streamer", "local"),
        ("auto", "hub"),
    ],
)
def test_disk_reload_keeps_shape_validation_after_initial_source_is_removed(
    tmp_path, monkeypatch, startup_format, source_kind
):
    if startup_format == "runai_streamer":
        pytest.importorskip("runai_model_streamer")
    initial = tmp_path / "initial"
    _write_checkpoint(initial, scale=1)
    model_type = _CheckpointLinear
    if source_kind == "hub":
        monkeypatch.delenv("TOKENSPEED_USE_MODELSCOPE", raising=False)
        monkeypatch.setattr(
            loader_module,
            "download_weights_from_hf",
            lambda *args, **kwargs: str(initial),
        )
        monkeypatch.setattr(
            loader_module, "download_safetensors_index_file_from_hf", lambda *args: None
        )

        def offline(*args, **kwargs):
            raise ConnectionError("the hub became unavailable after loading")

        class OfflineAfterLoad(_CheckpointLinear):
            def load_weights(self, weights):
                super().load_weights(weights)
                monkeypatch.setattr(loader_module, "download_weights_from_hf", offline)

        model_type = OfflineAfterLoad
    runner = _startup_runner(initial, startup_format, model_type, monkeypatch)
    if source_kind == "hub":
        runner.model_config.model_path = "fixture/model"
    runner.load_model()
    before = [parameter.detach().clone() for parameter in runner.model.parameters()]
    shutil.rmtree(initial)

    invalid = tmp_path / "invalid"
    invalid.mkdir()
    save_file(
        {"bias": torch.full((4,), 13.0), "weight": torch.ones(8, 3)},
        str(invalid / "model.safetensors"),
    )
    ok, message = runner.update_weights_from_disk(
        UpdateWeightFromDiskReqInput(model_path=str(invalid), load_format="auto")
    )
    assert not ok and "has shape" in message
    assert all(
        torch.equal(actual, expected)
        for actual, expected in zip(runner.model.parameters(), before)
    )

    replacement = tmp_path / "replacement"
    expected = _write_checkpoint(replacement, scale=7)
    ok, message = runner.update_weights_from_disk(
        UpdateWeightFromDiskReqInput(model_path=str(replacement), load_format="auto")
    )
    assert ok, message
    assert torch.equal(runner.model.weight, expected["weight"].T)
    assert torch.equal(runner.model.bias, expected["bias"])


@pytest.mark.parametrize(
    "source", ["s3://test/model", "gs://test/model", "fixture/model"]
)
def test_optional_metadata_does_not_download_weights(tmp_path, monkeypatch, source):
    def offline(*args, **kwargs):
        raise ConnectionError("metadata must not resolve a remote checkpoint")

    monkeypatch.setattr(loader_module, "download_weights_from_hf", offline)
    assert (
        WeightLoader.checkpoint_shapes(
            SimpleNamespace(model_path=source), _CheckpointLinear()
        )
        == {}
    )


@pytest.mark.parametrize("with_metadata", [False, True], ids=["model", "metadata"])
def test_empty_snapshot_does_not_reprobe_the_source(
    tmp_path, monkeypatch, with_metadata
):
    expected = _write_checkpoint(tmp_path, scale=3)
    runner = _startup_runner(tmp_path, "pt", _CheckpointLinear, monkeypatch)
    torch.save(expected, tmp_path / "model.pt")
    # PT loading must not probe an unrelated safetensors file afterwards.
    (tmp_path / "model.safetensors").write_bytes(b"not a readable shard")
    load = (
        WeightLoader.load_model_with_metadata
        if with_metadata
        else WeightLoader.load_model
    )
    loaded = load(
        model_config=runner.model_config,
        server_args=runner.server_args,
        device="cpu",
        gpu_id=0,
        memory_saver_adapter=runner.memory_saver_adapter,
        checkpoint_load_group=None,
        is_draft_worker=False,
    )
    model = loaded.model if with_metadata else loaded
    assert torch.equal(model.weight, expected["weight"].T)
    assert torch.equal(model.bias, expected["bias"])
    if with_metadata:
        assert loaded.checkpoint_shapes == {}


def test_sharded_state_peer_identifies_only_the_loaded_rank(tmp_path, monkeypatch):
    shards = tmp_path / "shards"
    shards.mkdir()
    paths = [shards / f"{rank}-0.safetensors" for rank in range(2)]
    model = _CheckpointLinear()
    save_file(model.state_dict(), str(paths[0]))
    shutil.copyfile(paths[0], paths[1])

    def load(root, rank):
        runner = _startup_runner(root, "sharded_state", _CheckpointLinear, monkeypatch)
        runner.mapping = runner.model_config.mapping = Mapping(
            rank=rank,
            world_size=2,
            attn_dp_size=2,
            attn_tp_size=1,
            dense_tp_size=1,
            moe_tp_size=1,
            moe_ep_size=1,
            moe_weight_sharing_size=2,
        )
        runner.server_args.enable_memory_saver = True
        runner.server_args.peer_prefix_port = 7100
        runner.server_args.model_loader_extra_config = {
            "pattern": "shards/{rank}-{part}.safetensors"
        }
        runner.load_model()
        return runner

    first = load(tmp_path, 0)
    assert first.peer_checkpoint_id is not None
    copied = tmp_path / "copy"
    shutil.copytree(shards, copied / "shards")
    assert load(copied, 1).peer_checkpoint_id == first.peer_checkpoint_id
    model.weight.data.add_(1)
    save_file(model.state_dict(), str(paths[1]))
    second = load(tmp_path, 1)
    torch.testing.assert_close(second.model.weight, first.model.weight + 1)
    reloaded = load(tmp_path, 0)
    assert second.peer_checkpoint_id != reloaded.peer_checkpoint_id
    assert reloaded.peer_checkpoint_id == first.peer_checkpoint_id


def _check_coupled_shards(rank, root):
    root = Path(root)
    dist = torch.distributed
    dist.init_process_group(
        "gloo",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        mapping = Mapping(
            rank=rank,
            world_size=2,
            attn_dp_size=2,
            attn_tp_size=1,
            dense_tp_size=1,
            moe_tp_size=1,
            moe_ep_size=2,
        )
        assert mapping.requires_forward_coordination
        process_group_manager.register_process_group(
            "gloo", mapping.world_group, dist.group.WORLD
        )
        with pytest.MonkeyPatch.context() as mp:
            ids = []
            for directory in ("original", "changed", "copy"):
                runner = _startup_runner(
                    root / directory, "sharded_state", _CheckpointLinear, mp
                )
                runner.mapping = runner.model_config.mapping = mapping
                runner.server_args.enable_memory_saver = True
                runner.server_args.peer_prefix_port = 7100
                runner.load_model()
                ids.append(runner.peer_checkpoint_id)
            assert ids[0] != ids[1] and ids[1] == ids[2]
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo required")
def test_coupled_sharded_state_identifies_other_expert_ranks(tmp_path):
    model = _CheckpointLinear()
    for directory in ("original", "changed"):
        folder = tmp_path / directory
        folder.mkdir()
        for rank in (0, 1):
            model.weight.data.fill_(rank + int(rank == 1 and directory == "changed"))
            save_file(
                model.state_dict(),
                str(folder / f"model-rank-{rank}-part-0.safetensors"),
            )
    shutil.copytree(tmp_path / "changed", tmp_path / "copy")
    torch.multiprocessing.spawn(_check_coupled_shards, args=(str(tmp_path),), nprocs=2)


@pytest.mark.parametrize(
    "startup_format",
    ["sharded_state", loader_module.ShardedStateLoader],
    ids=["sharded-state", "custom-loader"],
)
def test_rank_local_state_does_not_define_canonical_checkpoint_shapes(
    tmp_path, monkeypatch, startup_format
):
    initial = tmp_path / "initial"
    initial.mkdir()
    reference = _CheckpointLinear()
    save_file(reference.state_dict(), str(initial / "model-rank-0-part-0.safetensors"))
    runner = _startup_runner(initial, startup_format, _CheckpointLinear, monkeypatch)
    runner.load_model()
    assert torch.equal(runner.model.weight, reference.weight)
    assert torch.equal(runner.model.bias, reference.bias)
    shutil.rmtree(initial)

    replacement = tmp_path / "replacement"
    expected = _write_checkpoint(replacement, scale=7)
    ok, message = runner.update_weights_from_disk(
        UpdateWeightFromDiskReqInput(model_path=str(replacement), load_format="auto")
    )
    assert ok, message
    assert torch.equal(runner.model.weight, expected["weight"].T)
    assert torch.equal(runner.model.bias, expected["bias"])


@pytest.mark.parametrize("startup_format", ["dummy", "auto"])
@pytest.mark.parametrize(
    "checkpoint_state,error",
    [
        ("truncated", ValueError),
        ("index-ahead", RuntimeError),
        ("missing-weight-map", KeyError),
        ("invalid-weight-map", TypeError),
    ],
)
def test_incomplete_checkpoint_only_prevents_real_weight_loading(
    tmp_path, monkeypatch, caplog, startup_format, checkpoint_state, error
):
    monkeypatch.setattr(weight_loader.logger, "propagate", True)
    _write_checkpoint(tmp_path, scale=1)
    shard = tmp_path / "model.safetensors"
    if checkpoint_state == "truncated":
        shard.write_bytes(shard.read_bytes()[:-1])
    else:
        index = {
            "index-ahead": {"weight_map": {"weight": "pending.safetensors"}},
            "missing-weight-map": {},
            "invalid-weight-map": {"weight_map": None},
        }[checkpoint_state]
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    runner = _startup_runner(tmp_path, startup_format, _CheckpointLinear, monkeypatch)
    if startup_format == "auto":
        with pytest.raises(error):
            runner.load_model()
    else:
        runner.load_model()
        assert runner._disk_reload_shapes == {}
        assert torch.isfinite(runner.model.weight).all()
        assert "optional dummy checkpoint metadata" in caplog.text


def test_pt_reload_discards_the_previous_checkpoint_shapes(tmp_path, monkeypatch):
    initial = tmp_path / "initial"
    tensors = _write_checkpoint(initial, scale=1)
    runner = _startup_runner(initial, "auto", _CheckpointLinear, monkeypatch)
    runner.load_model()
    shutil.rmtree(initial)

    for file_format, scale in (("pt", 3), ("safetensors", 7)):
        path = tmp_path / file_format
        path.mkdir()
        expected = {name: tensor * scale for name, tensor in tensors.items()}
        expected["weight"] = expected["weight"].flatten()
        save = torch.save if file_format == "pt" else save_file
        save(expected, str(path / f"model.{file_format}"))
        ok, message = runner.update_weights_from_disk(
            UpdateWeightFromDiskReqInput(model_path=str(path), load_format=file_format)
        )
        assert ok, message
        assert torch.equal(runner.model.weight, expected["weight"].reshape(3, 4).T)
        assert torch.equal(runner.model.bias, expected["bias"])


@pytest.mark.parametrize("secondary", [False, True])
def test_remappable_runai_peer_identifies_streamed_objects(
    tmp_path, monkeypatch, secondary
):
    from tokenspeed.runtime.cache.l3 import identity
    from tokenspeed.runtime.model_loader import object_store

    bucket = "gs://test/"
    source = bucket + "target"
    bias_source = bucket + "other" if secondary else source
    weight = "model.safetensors"
    bias = "layers/bias.safetensors"
    index = "model.safetensors.index.json"

    def local(uri):
        return tmp_path / uri.removeprefix(bucket)

    local(bias_source + "/layers").mkdir(parents=True)
    local(source).mkdir(exist_ok=True)
    weight_map = {"weight": weight}
    if secondary:
        (local(bias_source) / index).write_text(
            json.dumps({"weight_map": {"bias": bias}})
        )
    else:
        weight_map["bias"] = bias
    (local(source) / index).write_text(json.dumps({"weight_map": weight_map}))
    save_file({"weight": torch.ones(3, 4)}, local(source) / weight)
    bias_path = local(bias_source) / bias
    save_file({"bias": torch.ones(4)}, bias_path)

    # Only the object store and transport are substituted. Run:ai resolves the
    # actual index files and the model consumes the safetensors that it selects.
    def versions(uri):
        root = local(uri)
        return sorted(
            (p.relative_to(root).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest())
            for p in root.rglob("*")
            if p.is_file()
        )

    def stream(uris, **kwargs):
        for uri in uris:
            yield from load_file(local(uri)).items()

    monkeypatch.setattr(
        object_store, "sync_object_store_metadata", lambda uri, **kw: str(local(uri))
    )
    monkeypatch.setattr(identity, "_list_object_store_versions", versions)
    monkeypatch.setattr(loader_module, "runai_streamer_weights_iterator", stream)

    class Model(_CheckpointLinear):
        secondary_weights = (
            [loader_module.DefaultModelLoader.Source(bias_source, None, None)]
            if secondary
            else []
        )

    def load():
        runner = _startup_runner(source, "runai_streamer", Model, monkeypatch)
        runner.server_args.enable_memory_saver = True
        runner.server_args.peer_prefix_port = 7100
        runner.server_args.weight_memory_policy = "cpu_backup"
        runner.load_model()
        return runner

    first = load()
    save_file({"bias": torch.full((4,), 2.0)}, bias_path)
    second = load()
    torch.testing.assert_close(second.model.bias, first.model.bias * 2)
    assert first.peer_checkpoint_id != second.peer_checkpoint_id
    # A top-level shard outside the index does not supply these weights.
    save_file({"bias": torch.zeros(4)}, local(source) / "unused.safetensors")
    assert load().peer_checkpoint_id == second.peer_checkpoint_id


def _wait_for_marker(marker: Path, *, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not marker.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"timed out waiting for {marker}")
        time.sleep(0.01)


def _check_default_loader_gloo_barrier(rank: int, root: str) -> None:
    root_path = Path(root)
    dist = torch.distributed
    dist.init_process_group(
        "gloo",
        init_method=(root_path / "rendezvous_default").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        mapping = Mapping(
            rank=rank,
            world_size=2,
            attn_dp_size=2,
            attn_tp_size=1,
            dense_tp_size=1,
            moe_tp_size=1,
            moe_ep_size=2,
        )
        process_group_manager.register_process_group(
            "gloo", mapping.world_group, dist.group.WORLD
        )
        rank0_read_done = root_path / "rank0_read_done"
        rank1_read_done = root_path / "rank1_read_done"
        rank0_hook_started = root_path / "rank0_hook_started"
        observed_hooks: list[str] = []

        class _HookObservedLinear(_CheckpointLinear):
            def load_weights(self, weights):
                params = dict(self.named_parameters())
                for loaded, (name, tensor) in enumerate(weights, start=1):
                    if rank == 1 and loaded == 1:
                        _wait_for_marker(rank0_read_done)
                        time.sleep(0.15)
                        assert not rank0_hook_started.exists()
                        rank1_read_done.write_text("done")
                    params[name].data.copy_(
                        tensor.reshape(3, 4).T if name == "weight" else tensor
                    )
                    if rank == 0 and loaded == len(params):
                        rank0_read_done.write_text("done")
                self.post_load_weights()

            def post_load_weights(self):
                if rank == 0:
                    rank0_hook_started.write_text("post_load_weights")
                    assert rank1_read_done.exists()
                observed_hooks.append("post_load_weights")

            def process_weights_after_loading(self, _module):
                if rank == 0:
                    assert rank1_read_done.exists()
                observed_hooks.append("process_weights_after_loading")

            def post_quant_warmup(self):
                if rank == 0:
                    assert rank1_read_done.exists()
                observed_hooks.append("post_quant_warmup")

        with pytest.MonkeyPatch.context() as mp:
            runner = _startup_runner(
                root_path / "ckpt", "safetensors", _HookObservedLinear, mp
            )
            runner.mapping = runner.model_config.mapping = mapping
            runner.load_model()
        assert observed_hooks == [
            "post_load_weights",
            "process_weights_after_loading",
            "post_quant_warmup",
        ]

        # A shell rank that returns from load_weights without consuming the
        # weight stream still meets its peer at the post-load Gloo barrier.
        class _ShellOnRank1Linear(_CheckpointLinear):
            def load_weights(self, weights):
                if rank == 1:
                    return
                super().load_weights(weights)

        with pytest.MonkeyPatch.context() as mp:
            runner = _startup_runner(
                root_path / "ckpt", "safetensors", _ShellOnRank1Linear, mp
            )
            runner.mapping = runner.model_config.mapping = mapping
            runner.load_model()

        # A stage-scoped checkpoint_load_group aligns only participating ranks,
        # so a rank outside the group does not block a stage-local load.
        if rank == 0:
            with pytest.MonkeyPatch.context() as mp:
                runner = _startup_runner(
                    root_path / "ckpt", "safetensors", _CheckpointLinear, mp
                )
                runner.mapping = runner.model_config.mapping = mapping
                runner.checkpoint_load_group = (0,)
                runner.load_model()

        dist.barrier(group=dist.group.WORLD)

        # Missing a Gloo group for a multi-rank load fails loudly instead of
        # silently skipping synchronization.
        process_group_manager._process_groups.get(("gloo", None), {}).pop(
            mapping.world_group, None
        )
        if rank == 0:
            with pytest.MonkeyPatch.context() as mp:
                runner = _startup_runner(
                    root_path / "ckpt", "safetensors", _CheckpointLinear, mp
                )
                runner.mapping = runner.model_config.mapping = mapping
                with pytest.raises(KeyError, match="gloo"):
                    runner.load_model()
        dist.barrier(group=dist.group.WORLD)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo required")
def test_default_loader_aligns_ranks_on_gloo_before_post_load_hooks(tmp_path):
    _write_checkpoint(tmp_path / "ckpt", scale=1)
    torch.multiprocessing.spawn(
        _check_default_loader_gloo_barrier, args=(str(tmp_path),), nprocs=2
    )


def _check_sharded_loader_gloo_barrier(rank: int, root: str) -> None:
    root_path = Path(root)
    dist = torch.distributed
    dist.init_process_group(
        "gloo",
        init_method=(root_path / "rendezvous_sharded").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        mapping = Mapping(
            rank=rank,
            world_size=2,
            attn_dp_size=2,
            attn_tp_size=1,
            dense_tp_size=1,
            moe_tp_size=1,
            moe_ep_size=2,
        )
        process_group_manager.register_process_group(
            "gloo", mapping.world_group, dist.group.WORLD
        )
        rank0_prepare_done = root_path / "sharded_rank0_prepare"
        rank0_warmup_started = root_path / "sharded_rank0_warmup"
        rank1_read_ready = root_path / "sharded_rank1_ready"
        warmup_called = False

        class _DelayedShardedLoader(loader_module.ShardedStateLoader):
            def _prepare_weights(self, model_name_or_path, revision):
                result = super()._prepare_weights(model_name_or_path, revision)
                if rank == 0:
                    rank0_prepare_done.write_text("done")
                else:
                    _wait_for_marker(rank0_prepare_done)
                    time.sleep(0.15)
                    assert not rank0_warmup_started.exists()
                    rank1_read_ready.write_text("ready")
                return result

        class _WarmupObservedLinear(_CheckpointLinear):
            def post_quant_warmup(self):
                nonlocal warmup_called
                if rank == 0:
                    rank0_warmup_started.write_text("started")
                    assert rank1_read_ready.exists()
                warmup_called = True

        with pytest.MonkeyPatch.context() as mp:
            runner = _startup_runner(
                root_path / "sharded",
                _DelayedShardedLoader,
                _WarmupObservedLinear,
                mp,
            )
            runner.mapping = runner.model_config.mapping = mapping
            runner.load_model()
        assert warmup_called
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo required")
def test_sharded_state_loader_aligns_ranks_on_gloo_before_post_quant_warmup(tmp_path):
    folder = tmp_path / "sharded"
    folder.mkdir()
    model = _CheckpointLinear()
    for rank in (0, 1):
        model.weight.data.fill_(rank + 1)
        save_file(
            model.state_dict(),
            str(folder / f"model-rank-{rank}-part-0.safetensors"),
        )
    torch.multiprocessing.spawn(
        _check_sharded_loader_gloo_barrier, args=(str(tmp_path),), nprocs=2
    )
