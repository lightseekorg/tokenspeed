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

"""Tests for NextN/MTP draft shard preselection.

Draft models embedded in the target checkpoint expose
``checkpoint_weight_name_filter``; the loader uses it with the safetensors
index to skip shards holding no draft weights (see DefaultModelLoader).
"""

import json
import os
import sys
import tempfile
import weakref
from types import SimpleNamespace

import pytest

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

import torch

from tokenspeed.runtime.configs.load_config import LoadConfig
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.model_loader.loader import DefaultModelLoader
from tokenspeed.runtime.model_loader.weight_utils import (
    CheckpointRowShard,
    filter_duplicate_safetensors_files,
    filter_safetensors_files_by_weight_names,
)


class TestFilterDuplicateSafetensorsFiles:
    def test_keeps_modelopt_input_scales_outside_weight_index(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            shard = os.path.join(tmpdir, "model-00001-of-00001.safetensors")
            scales = os.path.join(tmpdir, "input_scales.safetensors")
            duplicate = os.path.join(tmpdir, "consolidated.safetensors")
            for path in (shard, scales, duplicate):
                with open(path, "wb"):
                    pass
            with open(
                os.path.join(tmpdir, "model.safetensors.index.json"), "w"
            ) as index:
                json.dump(
                    {"weight_map": {"model.weight": os.path.basename(shard)}}, index
                )

            kept = filter_duplicate_safetensors_files(
                [shard, scales, duplicate],
                tmpdir,
                "model.safetensors.index.json",
            )

            assert (kept) == ([shard, scales])


class TestFilterSafetensorsFilesByWeightNames:
    def _write_index(self, tmpdir, weight_map):
        index_path = os.path.join(tmpdir, "model.safetensors.index.json")
        with open(index_path, "w") as f:
            json.dump({"weight_map": weight_map}, f)
        return index_path

    def _touch(self, tmpdir, *names):
        paths = []
        for name in names:
            path = os.path.join(tmpdir, name)
            with open(path, "wb"):
                pass
            paths.append(path)
        return paths

    def test_keeps_only_matching_shards_in_order(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            files = self._touch(tmpdir, "a.safetensors", "b.safetensors")
            self._write_index(
                tmpdir,
                {
                    "model.layers.0.w": "a.safetensors",
                    "mtp.fc.weight": "b.safetensors",
                    "mtp.norm.weight": "b.safetensors",
                },
            )
            kept = filter_safetensors_files_by_weight_names(
                files, tmpdir, "model.safetensors.index.json", lambda n: "mtp" in n
            )
            assert (kept) == (files[1:])

    def test_keeps_shards_absent_from_index(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            files = self._touch(tmpdir, "a.safetensors", "extra.safetensors")
            self._write_index(tmpdir, {"mtp.fc.weight": "a.safetensors"})
            kept = filter_safetensors_files_by_weight_names(
                files, tmpdir, "model.safetensors.index.json", lambda n: "mtp" in n
            )
            assert (kept) == (files)

    def test_missing_index_returns_input(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            files = self._touch(tmpdir, "a.safetensors")
            kept = filter_safetensors_files_by_weight_names(
                files, tmpdir, "model.safetensors.index.json", lambda n: False
            )
            assert (kept) == (files)

    def test_no_match_falls_back_to_all_shards(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            files = self._touch(tmpdir, "a.safetensors")
            self._write_index(tmpdir, {"model.layers.0.w": "a.safetensors"})
            kept = filter_safetensors_files_by_weight_names(
                files, tmpdir, "model.safetensors.index.json", lambda n: "mtp" in n
            )
            assert (kept) == (files)


class TestLoaderSkipsFilteredShards:
    @pytest.mark.parametrize(
        "load_format", ["auto", "safetensors", "futuretensor", "mooncake"]
    )
    def test_exact_files_preserve_selection_outside_target_index(
        self, tmp_path, load_format
    ):
        from safetensors.torch import save_file

        save_file({"draft.weight": torch.arange(4)}, tmp_path / "draft.safetensors")
        (tmp_path / "model.safetensors").write_bytes(b"not the selected checkpoint")
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"target.weight": "model.safetensors"}})
        )
        loader = DefaultModelLoader(LoadConfig(load_format=load_format))
        _, files, safe = loader._prepare_weights(
            str(tmp_path), None, False, ("draft.safetensors",)
        )
        assert safe and files == [str(tmp_path / "draft.safetensors")]

    @pytest.mark.parametrize("load_format", ["pt", "npcache", "mistral"])
    def test_exact_files_reject_incompatible_formats(self, tmp_path, load_format):
        loader = DefaultModelLoader(LoadConfig(load_format=load_format))
        with pytest.raises(ValueError, match="require safetensors loading"):
            loader._prepare_weights(str(tmp_path), None, False, ("draft.safetensors",))

    def test_all_exact_files_are_required(self, tmp_path):
        (tmp_path / "first.safetensors").touch()
        loader = DefaultModelLoader(LoadConfig())
        with pytest.raises(FileNotFoundError, match="second.safetensors"):
            loader._prepare_weights(
                str(tmp_path), None, True, ("first.safetensors", "second.safetensors")
            )

    def test_default_index_discovery_still_excludes_unindexed_draft(self, tmp_path):
        from safetensors.torch import save_file

        save_file({"target.weight": torch.arange(4)}, tmp_path / "model.safetensors")
        (tmp_path / "draft.safetensors").write_bytes(b"not the selected checkpoint")
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"target.weight": "model.safetensors"}})
        )
        loader = DefaultModelLoader(
            LoadConfig(weight_loader_prefetch_checkpoints=False)
        )
        weights = dict(
            loader.get_checkpoint_weights(
                str(tmp_path), None, torch.nn.Linear(2, 2), Mapping(rank=0)
            )
        )
        assert set(weights) == {"target.weight"}
        assert torch.equal(weights["target.weight"], torch.arange(4))

    def test_checkpoint_weights_read_only_draft_shards(self):
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmpdir:
            save_file(
                {"model.layers.0.w": torch.zeros(2)},
                os.path.join(tmpdir, "model-00001-of-00002.safetensors"),
            )
            save_file(
                {"model.mtp.fc.weight": torch.zeros(2)},
                os.path.join(tmpdir, "model-00002-of-00002.safetensors"),
            )
            with open(os.path.join(tmpdir, "model.safetensors.index.json"), "w") as f:
                json.dump(
                    {
                        "weight_map": {
                            "model.layers.0.w": "model-00001-of-00002.safetensors",
                            "model.mtp.fc.weight": "model-00002-of-00002.safetensors",
                        }
                    },
                    f,
                )

            loader = DefaultModelLoader(LoadConfig())
            model = SimpleNamespace(
                checkpoint_weight_name_filter=lambda name: "mtp" in name,
                fall_back_to_pt_during_load=False,
                secondary_weights=(),
            )
            names = [
                name
                for name, _ in loader.get_checkpoint_weights(
                    tmpdir,
                    None,
                    model,
                    Mapping(rank=0),
                )
            ]
            assert (names) == (["model.mtp.fc.weight"])

    def test_target_model_without_filter_reads_everything(self):
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmpdir:
            save_file(
                {"model.layers.0.w": torch.zeros(2)},
                os.path.join(tmpdir, "model.safetensors"),
            )
            loader = DefaultModelLoader(LoadConfig())
            model = SimpleNamespace(
                fall_back_to_pt_during_load=False,
                secondary_weights=(),
            )
            names = [
                name
                for name, _ in loader.get_checkpoint_weights(
                    tmpdir,
                    None,
                    model,
                    Mapping(rank=0),
                )
            ]
            assert (names) == (["model.layers.0.w"])

    def test_checkpoint_load_group_falls_back_to_the_load_config(self, tmp_path):
        from safetensors.torch import save_file

        class StageWeights(torch.nn.Linear):
            checkpoint_load_group = (4, 5)

        expected = torch.arange(4)
        save_file({"weight": expected}, tmp_path / "model.safetensors")
        loader = DefaultModelLoader(LoadConfig(checkpoint_load_group=(4, 5, 6, 7)))
        # The model's group takes precedence; ranks outside it cannot load it.
        with pytest.raises(ValueError):
            list(
                loader.get_checkpoint_weights(
                    str(tmp_path),
                    None,
                    StageWeights(1, 1),
                    Mapping(rank=6, world_size=8, nprocs_per_node=8),
                )
            )
        # Without a model-specific group, the load config admits rank 6, not 0.
        model = torch.nn.Linear(1, 1)
        for rank in (6, 0):
            weights = loader.get_checkpoint_weights(
                str(tmp_path),
                None,
                model,
                Mapping(rank=rank, world_size=8, nprocs_per_node=8),
            )
            if rank == 0:
                with pytest.raises(ValueError):
                    list(weights)
            else:
                assert torch.equal(dict(weights)["weight"], expected)


class TestFutureTensorLoader:
    """Behavior of FutureTensor/Mooncake weight loading, filtering, and validation."""

    def test_futuretensor_matches_safetensors_with_filter_and_glob_chars(
        self, tmp_path
    ):
        pytest.importorskip("futuretensor")
        if not torch.cuda.is_available():
            pytest.skip("requires FutureTensor and CUDA")
        from safetensors.torch import save_file

        # Three shards: one filtered out by header scan (no index), one with glob
        # metacharacters in the tensor name, and one with mixed weights.
        save_file(
            {"unused.layer.weight": torch.arange(8, dtype=torch.float32)},
            tmp_path / "shard-0.safetensors",
        )
        save_file(
            {
                "mtp.layers.[0].w*": torch.arange(6, dtype=torch.float32).reshape(2, 3),
                "other.weight": torch.ones(4, dtype=torch.float32),
            },
            tmp_path / "shard-1.safetensors",
        )
        save_file(
            {"mtp.head.bias?": torch.tensor([1.5, -2.5, 3.0], dtype=torch.float32)},
            tmp_path / "shard-2.safetensors",
        )

        def collect(load_format: str, model: object) -> dict[str, torch.Tensor]:
            loader = DefaultModelLoader(
                LoadConfig(
                    load_format=load_format,
                    weight_loader_prefetch_checkpoints=False,
                )
            )
            return {
                name: tensor.cpu()
                for name, tensor in loader.get_checkpoint_weights(
                    str(tmp_path), None, model, Mapping(rank=0)
                )
            }

        unfiltered = SimpleNamespace(
            fall_back_to_pt_during_load=False, secondary_weights=()
        )
        filtered = SimpleNamespace(
            checkpoint_weight_name_filter=lambda name: name.startswith("mtp."),
            fall_back_to_pt_during_load=False,
            secondary_weights=(),
        )
        empty_match = SimpleNamespace(
            checkpoint_weight_name_filter=lambda name: name.startswith("missing."),
            fall_back_to_pt_during_load=False,
            secondary_weights=(),
        )

        for model in (unfiltered, filtered, empty_match):
            expected = collect("safetensors", model)
            actual = collect("futuretensor", model)
            assert set(actual) == set(expected)
            for name in expected:
                assert torch.equal(actual[name], expected[name])

    def test_futuretensor_group_selection_and_local_limits(self, tmp_path, monkeypatch):
        ft = pytest.importorskip("futuretensor")
        from safetensors.torch import save_file

        from tokenspeed.runtime.distributed.process_group_manager import (
            process_group_manager,
        )

        save_file(
            {"weight": torch.arange(16, dtype=torch.float32)},
            tmp_path / "a.safetensors",
        )
        secondary = tmp_path / "secondary"
        secondary.mkdir()
        save_file(
            {"aux": torch.arange(8, dtype=torch.float32)}, secondary / "b.safetensors"
        )

        calls: list[dict] = []

        class _FakeStream:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return None

            def checkpoint_shapes(self):
                return {"weight": (16,)}

            def tensors(self):
                yield "weight", torch.zeros(16)

        def fake_safe_open(files, **kwargs):
            calls.append({"files": list(files), **kwargs})
            return _FakeStream()

        world_sentinel = object()
        monkeypatch.setattr(ft, "safe_open", fake_safe_open)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda.nccl, "version", lambda: (2, 29, 0))
        monkeypatch.setattr(
            process_group_manager,
            "get_device_process_group",
            lambda group: world_sentinel,
        )
        mapping = Mapping(rank=0, world_size=4, nprocs_per_node=4)

        # Unfiltered primary startup load enters the collective world group.
        loader = DefaultModelLoader(LoadConfig(load_format="futuretensor"))
        model = SimpleNamespace(
            fall_back_to_pt_during_load=False,
            secondary_weights=(
                DefaultModelLoader.Source(str(secondary), None, None, prefix="sec."),
            ),
        )
        list(loader.get_checkpoint_weights(str(tmp_path), None, model, mapping))
        assert len(calls) == 2
        assert calls[0]["process_group"] is world_sentinel
        assert calls[0]["staging_buffer_size"] is None
        assert calls[0]["io_depth"] is None
        # Secondary source stays independent with bounded local staging/io_depth.
        assert calls[1]["process_group"] is None
        assert calls[1]["staging_buffer_size"] is not None
        assert calls[1]["io_depth"] is not None

        # Filtered primary load and rank-local reload stay independent and bounded.
        calls.clear()
        filtered_model = SimpleNamespace(
            checkpoint_weight_name_filter=lambda name: name == "weight",
            fall_back_to_pt_during_load=False,
            secondary_weights=(),
        )
        list(
            loader.get_checkpoint_weights(str(tmp_path), None, filtered_model, mapping)
        )
        assert len(calls) == 1
        assert calls[0]["process_group"] is None
        assert calls[0]["staging_buffer_size"] is not None
        assert calls[0]["io_depth"] is not None

        calls.clear()
        loader.rank_local_reload = True
        plain_model = SimpleNamespace(
            fall_back_to_pt_during_load=False, secondary_weights=()
        )
        list(loader.get_checkpoint_weights(str(tmp_path), None, plain_model, mapping))
        assert len(calls) == 1
        assert calls[0]["process_group"] is None
        assert calls[0]["staging_buffer_size"] is not None
        assert calls[0]["io_depth"] is not None

        # Pinned per-worker CPU slices vs shared cpusets, and URING/MMAP + page-cache.
        import futuretensor._C as ft_c
        from futuretensor import Backend

        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(8)))
        monkeypatch.setattr(ft_c, "is_file_in_memory", lambda _p: False)
        monkeypatch.setattr(ft_c, "page_cache_bytes", lambda _p: (0, 1024, True))
        monkeypatch.setattr(ft_c, "uring_unavailable_reason", lambda: "")
        monkeypatch.delenv("TOKENSPEED_WORKER_DEDICATED_CPUS", raising=False)
        calls.clear()
        list(
            loader.get_checkpoint_weights(
                str(tmp_path),
                None,
                plain_model,
                Mapping(rank=0, world_size=8, nprocs_per_node=8),
            )
        )
        assert calls[0]["backend"] is Backend.URING
        assert calls[0]["io_depth"] == 512 // 8

        # Shared 8-CPU cpuset across 8 ranks under MMAP divides affinity by local_ranks.
        monkeypatch.setattr(ft_c, "uring_unavailable_reason", lambda: "disabled")
        calls.clear()
        list(
            loader.get_checkpoint_weights(
                str(tmp_path),
                None,
                plain_model,
                Mapping(rank=0, world_size=8, nprocs_per_node=8),
            )
        )
        assert calls[0]["backend"] is Backend.MMAP
        assert calls[0]["io_depth"] == 1

        # Dedicated 16-CPU worker slice under page-cached MMAP applies the 2/3 rule.
        monkeypatch.setenv("TOKENSPEED_WORKER_DEDICATED_CPUS", "1")
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(16)))
        monkeypatch.setattr(ft_c, "uring_unavailable_reason", lambda: "")
        monkeypatch.setattr(ft_c, "page_cache_bytes", lambda _p: (1024, 1024, True))
        calls.clear()
        list(
            loader.get_checkpoint_weights(
                str(tmp_path),
                None,
                plain_model,
                Mapping(rank=0, world_size=8, nprocs_per_node=8),
            )
        )
        assert calls[0]["backend"] is Backend.MMAP
        assert calls[0]["io_depth"] == 10

    def test_futuretensor_rejects_non_cuda_old_nccl_and_host_resident_params(
        self, tmp_path, monkeypatch
    ):
        pytest.importorskip("futuretensor")
        from tokenspeed.runtime.configs.load_config import LoadFormat
        from tokenspeed.runtime.model_loader import loader as loader_module

        # Non-CUDA device fails before model initialization.
        initialized = False

        def fail_if_initialized(*args, **kwargs):
            nonlocal initialized
            initialized = True
            return torch.nn.Linear(2, 2)

        monkeypatch.setattr(loader_module, "_initialize_model", fail_if_initialized)
        loader = DefaultModelLoader(LoadConfig(load_format="futuretensor"))
        model_config = SimpleNamespace(
            model_path=str(tmp_path),
            revision=None,
            dtype=torch.float32,
            mapping=Mapping(rank=0),
        )
        with pytest.raises(ValueError, match="requires CUDA"):
            loader.load_model(
                model_config=model_config,
                device_config=SimpleNamespace(device="cpu"),
            )
        assert not initialized

        # Old NCCL version fails when collective loading is requested.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.distributed, "is_nccl_available", lambda: True)
        monkeypatch.setattr(torch.cuda.nccl, "version", lambda: (2, 28, 3))
        with pytest.raises(ValueError, match="2.29 or newer"):
            loader_module.validate_futuretensor_environment(
                LoadFormat.FUTURETENSOR,
                device=torch.device("cuda"),
                collective=True,
            )

        # Models with host-resident parameters are rejected.
        host_model = torch.nn.Linear(2, 2)
        host_model.weight.host_resident = True
        with pytest.raises(ValueError, match="host-resident parameters"):
            list(
                loader.get_checkpoint_weights(
                    str(tmp_path), None, host_model, Mapping(rank=0)
                )
            )

    def test_disk_reload_closes_stream_before_session_error_agreement(
        self, tmp_path, monkeypatch
    ):
        ft = pytest.importorskip("futuretensor")
        from safetensors.torch import save_file

        from tokenspeed.runtime.engine.io_struct import UpdateWeightFromDiskReqInput
        from tokenspeed.runtime.execution.model_runner import ModelRunner
        from tokenspeed.runtime.models.base import weight_update

        save_file(
            {"w1": torch.ones(4), "w2": torch.ones(4)},
            tmp_path / "model.safetensors",
        )
        events: list[str] = []

        class _TrackedStream:
            def __enter__(self):
                events.append("open")
                return self

            def __exit__(self, *_exc):
                events.append("close")
                return None

            def tensors(self):
                yield "w1", torch.ones(4)
                yield "w2", torch.ones(4)

        monkeypatch.setattr(ft, "safe_open", lambda *args, **kwargs: _TrackedStream())
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            torch,
            "get_device_module",
            lambda _dev: SimpleNamespace(synchronize=lambda _gpu: None),
        )
        orig_agree = weight_update._agree_group_errors

        def tracked_agree(cpu_group, local_error, phase):
            events.append(f"agree:{phase}")
            return orig_agree(cpu_group, local_error, phase)

        monkeypatch.setattr(weight_update, "_agree_group_errors", tracked_agree)

        class _FailingModel(torch.nn.Module):
            def load_weights(self, weights):
                for name, _ in weights:
                    events.append(f"load:{name}")
                    raise RuntimeError("rejected tensor")

        runner = ModelRunner.__new__(ModelRunner)
        runner.model = _FailingModel()
        runner.device = "cuda"
        runner.gpu_id = 0
        runner.checkpoint_load_group = None
        runner.mapping = Mapping(rank=0)
        runner.model_config = SimpleNamespace(
            model_path=str(tmp_path), mapping=runner.mapping, revision=None
        )
        runner.server_args = SimpleNamespace(
            enable_memory_saver=False,
            kvstore_storage_backend=None,
            weight_memory_policy=None,
            peer_prefix_port=None,
            model_update_config=None,
            load_format="futuretensor",
            download_dir=None,
            model_loader_extra_config={},
            ext_yaml=None,
            weight_loader_prefetch_checkpoints=False,
            weight_loader_prefetch_num_threads=1,
        )
        runner._disk_reload_shapes = {}

        ok, message = runner.update_weights_from_disk(
            UpdateWeightFromDiskReqInput(
                model_path=str(tmp_path), load_format="futuretensor"
            )
        )
        assert not ok and "rejected tensor" in message
        assert events.index("close") < events.index("agree:before post-load")

    def test_futuretensor_row_shards_require_weight_name_filter(self, tmp_path):
        from safetensors.torch import save_file

        save_file(
            {"embed.weight": torch.zeros((4, 2))},
            tmp_path / "model.safetensors",
        )

        class _RowShardedWithoutFilter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Parameter(torch.zeros((4, 2)))

            def checkpoint_row_shards(self):
                return {
                    "embed.weight": CheckpointRowShard(
                        self.embed,
                        4,
                        0,
                        4,
                        lambda rows, offset: self.embed.data[
                            offset : offset + rows.shape[0]
                        ].copy_(rows),
                    )
                }

        loader = DefaultModelLoader(LoadConfig(load_format="futuretensor"))
        with pytest.raises(ValueError, match="checkpoint_weight_name_filter"):
            list(
                loader.get_checkpoint_weights(
                    str(tmp_path), None, _RowShardedWithoutFilter(), Mapping(rank=0)
                )
            )

    def test_futuretensor_row_parts_release_before_next_part_and_empty_cache(
        self, tmp_path, monkeypatch
    ):
        ft = pytest.importorskip("futuretensor")
        from safetensors.torch import save_file

        save_file(
            {"embed.weight": torch.arange(8, dtype=torch.float32).reshape(4, 2)},
            tmp_path / "model.safetensors",
        )

        class _RowShardedModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Parameter(torch.zeros((4, 2)))

            def checkpoint_weight_name_filter(self, _name: str) -> bool:
                return False

            def checkpoint_row_shards(self):
                return {
                    "embed.weight": CheckpointRowShard(
                        self.embed,
                        4,
                        0,
                        4,
                        lambda rows, offset: self.embed.data[
                            offset : offset + rows.shape[0]
                        ].copy_(rows),
                    )
                }

        refs: list[weakref.ReferenceType[torch.Tensor]] = []
        empty_cache_calls = 0

        class _PartStream:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return None

            def parts(self):
                part = torch.full((2, 2), 3.0)
                refs.append(weakref.ref(part))
                yield "embed.weight", 0, part
                part = None
                assert refs[0]() is None
                part = torch.full((2, 2), 5.0)
                refs.append(weakref.ref(part))
                yield "embed.weight", 2, part
                part = None

        def check_empty_cache():
            nonlocal empty_cache_calls
            empty_cache_calls += 1
            assert all(ref() is None for ref in refs)

        monkeypatch.setattr(ft, "safe_open", lambda *args, **kwargs: _PartStream())
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "empty_cache", check_empty_cache)

        model = _RowShardedModel()
        loader = DefaultModelLoader(LoadConfig(load_format="futuretensor"))
        loaded = dict(
            loader.get_checkpoint_weights(str(tmp_path), None, model, Mapping(rank=0))
        )
        assert loaded["embed.weight"] is model.embed
        assert torch.equal(model.embed[:2], torch.full((2, 2), 3.0))
        assert torch.equal(model.embed[2:], torch.full((2, 2), 5.0))
        assert empty_cache_calls == 1

    def test_disk_reload_reports_partial_update_after_row_part_write(
        self, tmp_path, monkeypatch
    ):
        ft = pytest.importorskip("futuretensor")
        from safetensors.torch import save_file

        from tokenspeed.runtime.engine.io_struct import UpdateWeightFromDiskReqInput
        from tokenspeed.runtime.execution.model_runner import ModelRunner

        save_file(
            {
                "embed.weight": torch.zeros((4, 2)),
                "other.weight": torch.ones(2),
            },
            tmp_path / "model.safetensors",
        )

        class _PartialRowStream:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return None

            def parts(self):
                yield "embed.weight", 0, torch.full((2, 2), 9.0)
                raise RuntimeError("shard read failed")

        class _RowShardedModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Parameter(torch.zeros((4, 2)))

            def checkpoint_weight_name_filter(self, name: str) -> bool:
                return name != "embed.weight"

            def checkpoint_row_shards(self):
                return {
                    "embed.weight": CheckpointRowShard(
                        self.embed,
                        4,
                        0,
                        4,
                        lambda rows, offset: self.embed.data[
                            offset : offset + rows.shape[0]
                        ].copy_(rows),
                    )
                }

            def load_weights(self, weights):
                for _ in weights:
                    pass

        monkeypatch.setattr(
            ft, "safe_open", lambda *args, **kwargs: _PartialRowStream()
        )
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            torch,
            "get_device_module",
            lambda _dev: SimpleNamespace(synchronize=lambda _gpu: None),
        )

        model = _RowShardedModel()
        runner = ModelRunner.__new__(ModelRunner)
        runner.model = model
        runner.device = "cuda"
        runner.gpu_id = 0
        runner.checkpoint_load_group = None
        runner.mapping = Mapping(rank=0)
        runner.model_config = SimpleNamespace(
            model_path=str(tmp_path), mapping=runner.mapping, revision=None
        )
        runner.server_args = SimpleNamespace(
            enable_memory_saver=False,
            kvstore_storage_backend=None,
            weight_memory_policy=None,
            peer_prefix_port=None,
            model_update_config=None,
            load_format="futuretensor",
            download_dir=None,
            model_loader_extra_config={},
            ext_yaml=None,
            weight_loader_prefetch_checkpoints=False,
            weight_loader_prefetch_num_threads=1,
        )
        runner._disk_reload_shapes = {}

        ok, message = runner.update_weights_from_disk(
            UpdateWeightFromDiskReqInput(
                model_path=str(tmp_path), load_format="futuretensor"
            )
        )
        assert not ok
        assert "shard read failed" in message
        assert "may now mix the old and new checkpoints" in message
        assert torch.equal(model.embed[:2], torch.full((2, 2), 9.0))


class TestNextNModelFilters:
    """The predicates must accept every name each ``load_weights`` consumes."""

    def test_qwen3_5_nextn(self):
        from tokenspeed.runtime.models.qwen3_5_nextn import (
            Qwen3_5ForConditionalGenerationNextN,
        )

        model = object.__new__(Qwen3_5ForConditionalGenerationNextN)
        assert model.checkpoint_weight_name_filter("mtp.fc.weight")
        assert model.checkpoint_weight_name_filter("model.mtp.self_attn.q_proj.weight")
        assert not (
            model.checkpoint_weight_name_filter("model.layers.0.mlp.gate.weight")
        )

    def test_deepseek_nextn(self):
        from tokenspeed.runtime.models.deepseek_nextn import DeepseekV3ForCausalLMNextN

        model = object.__new__(DeepseekV3ForCausalLMNextN)
        model.config = SimpleNamespace(num_nextn_predict_layers=1, num_hidden_layers=61)
        assert model.checkpoint_weight_name_filter("model.layers.61.eh_proj.weight")
        assert not (
            model.checkpoint_weight_name_filter("model.layers.60.mlp.gate.weight")
        )
        assert not (model.checkpoint_weight_name_filter("model.embed_tokens.weight"))

        # Standalone draft checkpoint keeps everything.
        model.config = SimpleNamespace(num_nextn_predict_layers=1, num_hidden_layers=1)
        assert model.checkpoint_weight_name_filter("model.layers.0.eh_proj.weight")

    def test_glm_moe_dsa_nextn(self):
        from tokenspeed.runtime.models.glm_moe_dsa_nextn import (
            GlmMoeDsaForCausalLMNextN,
        )

        model = object.__new__(GlmMoeDsaForCausalLMNextN)
        model.config = SimpleNamespace(num_nextn_predict_layers=1, num_hidden_layers=92)
        assert model.checkpoint_weight_name_filter("model.layers.92.eh_proj.weight")
        assert not (
            model.checkpoint_weight_name_filter("model.layers.10.mlp.gate.weight")
        )
        assert not (model.checkpoint_weight_name_filter("lm_head.weight"))

    def test_kimi_k3_nextn(self):
        from tokenspeed.runtime.models.kimi_k3_nextn import (
            KimiK3ForConditionalGenerationNextN,
            KimiK3NextNForCausalLM,
        )

        inner = object.__new__(KimiK3NextNForCausalLM)
        inner.config = SimpleNamespace(num_hidden_layers=48)
        assert inner.checkpoint_weight_name_filter("model.layers.48.eh_proj.weight")
        assert not (
            inner.checkpoint_weight_name_filter("model.layers.47.mlp.gate.weight")
        )

        wrapper = object.__new__(KimiK3ForConditionalGenerationNextN)
        # Bypass nn.Module.__setattr__: the wrapper is deliberately not
        # initialized as a module here.
        object.__setattr__(wrapper, "language_model", inner)
        assert wrapper.checkpoint_weight_name_filter(
            "language_model.model.layers.48.eh_proj.weight"
        )
        assert not (
            wrapper.checkpoint_weight_name_filter("model.layers.48.eh_proj.weight")
        )

    def test_inkling_nextn(self):
        from tokenspeed.runtime.models.inkling_nextn import (
            InklingForConditionalGenerationNextN,
        )

        model = object.__new__(InklingForConditionalGenerationNextN)
        assert model.checkpoint_weight_name_filter("model.mtp.layers.0.qkv.weight")
        assert model.checkpoint_weight_name_filter("model.llm.embed_norm.weight")
        assert not (model.checkpoint_weight_name_filter("model.layers.5.qkv.weight"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
