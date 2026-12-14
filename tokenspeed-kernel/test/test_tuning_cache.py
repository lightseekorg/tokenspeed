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

from __future__ import annotations

import contextlib
import sys
import threading
import types
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from tokenspeed_kernel.ops import tuning
from tokenspeed_kernel.ops.tuning import (
    autotune,
    autotune_cache_path,
    load_autotune_cache,
    save_autotune_cache,
)


class _FakeTuner:
    def __init__(self) -> None:
        self.active = False
        self.is_tuning_mode = False
        self._blocklist = types.SimpleNamespace(_invalid={})

    def load_configs(self, path: str) -> bool:
        assert Path(path).read_bytes() == b"tactics"
        self.active = True
        return True

    def save_configs(self, path: str) -> None:
        target = Path(path)
        target.write_bytes(b"tactics")

    def clear_cache(self) -> None:
        self.active = False


def _install_fake_flashinfer(monkeypatch, *, metadata):
    tuner = _FakeTuner()
    calls = []

    autotuner_module = types.ModuleType("flashinfer.autotuner")

    class AutoTuner:
        choose_one = Mock()
        search_cache = Mock()

        @staticmethod
        def get():
            return tuner

    @contextlib.contextmanager
    def fake_autotune(tune_mode, **kwargs):
        calls.append((tune_mode, kwargs))
        previous, tuner.is_tuning_mode = tuner.is_tuning_mode, tune_mode
        try:
            yield
        finally:
            tuner.is_tuning_mode = previous

    autotuner_module.AutoTuner = AutoTuner
    autotuner_module.autotune = fake_autotune
    autotuner_module._collect_metadata = lambda: metadata

    flashinfer_module = types.ModuleType("flashinfer")
    flashinfer_module.__path__ = []
    flashinfer_module.autotuner = autotuner_module
    monkeypatch.setitem(sys.modules, "flashinfer", flashinfer_module)
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", autotuner_module)
    monkeypatch.setattr(tuning, "_autotuner", autotuner_module)
    return tuner, calls


def test_cache_path_is_environment_and_config_scoped(monkeypatch, tmp_path) -> None:
    metadata = {"gpu": "GB300"}
    _install_fake_flashinfer(monkeypatch, metadata=metadata)
    monkeypatch.setenv("TOKENSPEED_FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path))

    config = {"model": "model-a", "tp": 8, "ep": 1}
    first = autotune_cache_path(config)
    same = autotune_cache_path({"ep": 1, "tp": 8, "model": "model-a"})
    other = autotune_cache_path({**config, "tp": 1, "ep": 8})

    assert first == same
    assert first != other
    assert first is not None
    assert Path(first).parent.parent == tmp_path
    assert Path(first).name == "autotune_configs.json"
    metadata["gpu"] = "B300"
    assert autotune_cache_path(config) != first


def test_autotune_forwards_decode_bucket_override(monkeypatch) -> None:
    tuner, calls = _install_fake_flashinfer(monkeypatch, metadata={})

    with autotune(
        tune_mode=True,
        tuning_buckets=(64, 1, 2, 2),
        round_up=False,
    ):
        pass
    with autotune(tune_mode=False, tuning_buckets=(1, 2, 4), round_up=None):
        pass

    assert calls == [
        (
            True,
            {
                "tuning_buckets": (64, 1, 2, 2),
                "round_up": False,
            },
        ),
        (False, {"tuning_buckets": (1, 2, 4), "round_up": None}),
    ]
    assert tuner._blocklist._invalid["bf16_gemm::TGVRunner"] == set(range(16, 29))


def test_cache_roundtrip_and_failures(monkeypatch, tmp_path) -> None:
    tuner, _ = _install_fake_flashinfer(monkeypatch, metadata={})
    monkeypatch.setenv("TOKENSPEED_FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path))
    path = autotune_cache_path({"model": "model-a"})
    assert save_autotune_cache(path, None, 0)
    assert Path(path).read_bytes() == b"tactics"
    assert load_autotune_cache(path, None, 0)
    assert tuner.active

    assert not load_autotune_cache(str(tmp_path / "missing.json"), None, 0)
    assert not tuner.active

    def failed_load(path):
        tuner.active = True
        raise KeyError("malformed tactic")

    monkeypatch.setattr(tuner, "load_configs", failed_load)
    assert not load_autotune_cache(path, None, 0)
    assert not tuner.active

    monkeypatch.setattr(
        tuner, "save_configs", Mock(side_effect=TypeError("invalid tactic"))
    )
    assert not save_autotune_cache(path, None, 0)


@pytest.mark.parametrize(
    "change",
    [None, "hot", "replays", "shape", "invalid", "blocked", "gpu"],
)
def test_reuse_persisted_cache_ignores_measurement_policy(
    monkeypatch, tmp_path, change
):
    fi = pytest.importorskip("flashinfer.autotuner.autotuner")
    metadata = {"gpu": "gpu-a", "flashinfer_version": "0.7.0"}
    monkeypatch.setattr(fi, "_collect_metadata", lambda: metadata)
    monkeypatch.setattr(tuning, "_autotuner", fi)

    class Runner(fi.TunableRunner):
        def __init__(self):
            self.identity = object()

        def get_valid_tactics(self, inputs, profile):
            return [7]

        def validate_tactic(self, inputs, tactic):
            return change != "invalid" and tactic == 7

        def forward(self, inputs, tactic=-1, **kwargs):
            raise AssertionError("Cache lookup must not launch a kernel")

    runner = Runner()
    inputs = [torch.empty(1, 128)]
    config = fi.TuningConfig(use_cuda_graph=True, use_cold_l2_cache=True)
    writer = fi.AutoTuner()
    monkeypatch.setattr(fi.AutoTuner, "_instance", writer)
    key = writer._get_cache_key("probe", runner, ((1, 128),), config, ())
    writer.profiling_cache[key] = (7, None)
    path = tmp_path / "configs.json"
    assert save_autotune_cache(str(path), None, 0)

    if change == "gpu":
        metadata["gpu"] = "gpu-b"
    reader = fi.AutoTuner()
    monkeypatch.setattr(fi.AutoTuner, "_instance", reader)
    assert load_autotune_cache(str(path), None, 0) == (change != "gpu")
    if change == "blocked":
        reader._blocklist._invalid["probe::Runner"] = {7}
    if change == "shape":
        inputs = [torch.empty(2, 128)]
    config = fi.TuningConfig(
        use_cuda_graph=True,
        use_cold_l2_cache=change != "hot",
        cuda_graph_profile_replays=2 if change == "replays" else 1,
    )
    prepare = Mock(side_effect=RuntimeError("cache miss requires profiling"))
    monkeypatch.setattr(reader, "_prepare_input_tensors", prepare)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    original_search = fi.AutoTuner.search_cache
    with autotune(tune_mode=True, tuning_buckets=None, round_up=None):
        if change in (None, "hot", "replays"):
            assert reader.choose_one("probe", [Runner()], config, inputs)[1] == 7
            prepare.assert_not_called()
        else:
            with pytest.raises(RuntimeError, match="cache miss requires profiling"):
                reader.choose_one("probe", [Runner()], config, inputs)
            prepare.assert_called_once()
        assert reader.is_tuning_mode
    assert fi.AutoTuner.search_cache is original_search


@pytest.mark.parametrize("require_profiling_policy", [False, True])
def test_reuse_cache_preserves_explicit_profiling_policy(
    monkeypatch, require_profiling_policy
):
    fi = pytest.importorskip("flashinfer.autotuner.autotuner")
    monkeypatch.setattr(tuning, "_autotuner", fi)
    monkeypatch.delenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", raising=False)

    class Runner(fi.TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [7]

        def forward(self, inputs, tactic=-1, **kwargs):
            raise AssertionError("Cache lookup must not launch a kernel")

    tuner = fi.AutoTuner()
    runner = Runner()
    config = fi.TuningConfig(use_cuda_graph=True, use_cold_l2_cache=True)
    inputs = [torch.empty(1, 128)]
    shapes = ((1, 128),)
    key = tuner._get_cache_key("probe", runner, shapes, config, ())
    # An entry without measurement provenance is treated as hot-L2. A strict
    # cold-L2 lookup must miss even inside the serving-cache reuse adapter.
    tuner.profiling_cache[key] = (7, None)
    tuner.is_tuning_mode = True
    original_search = fi.AutoTuner.search_cache
    with tuning._reuse_autotune_cache():
        hit, _, tactic, _ = tuner.search_cache(
            "probe",
            [runner],
            shapes,
            config,
            inputs=inputs,
            require_profiling_policy=require_profiling_policy,
        )
        assert hit is not require_profiling_policy
        assert tactic == (-1 if require_profiling_policy else 7)
        assert tuner.is_tuning_mode
    assert fi.AutoTuner.search_cache is original_search


def test_reuse_cache_requires_candidate_coverage(monkeypatch):
    fi = pytest.importorskip("flashinfer.autotuner.autotuner")
    monkeypatch.delenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", raising=False)

    class Runner(fi.TunableRunner):
        def get_tactic_cache_key(self, inputs):
            return (7,)

        def get_valid_tactics(self, inputs, profile):
            return [7]

        def forward(self, inputs, tactic=-1, **kwargs):
            raise AssertionError("Cache lookup must not launch a kernel")

    tuner = fi.AutoTuner()
    tuner.is_tuning_mode = True
    runners = [Runner()]
    config = fi.TuningConfig()
    inputs = [torch.empty(1, 128)]
    shapes = ((1, 128),)
    key = tuner._get_cache_key("probe", runners[0], shapes, config)
    tuner.profiling_cache[key] = (7, None)
    candidates = fi._ProfilingCandidates.from_runners(runners, inputs)

    with tuning._reuse_autotune_cache():
        assert tuner.search_cache(
            "probe", runners, shapes, config, inputs, profiling_candidates=candidates
        ) == (False, 0, -1, None)
        tuner._profiling_cache_candidates[(None, key)] = candidates
        assert tuner.search_cache(
            "probe", runners, shapes, config, inputs, profiling_candidates=candidates
        ) == (True, 0, 7, None)
        assert tuner.is_tuning_mode


def test_reuse_cache_validates_the_profile_shape(monkeypatch):
    fi = pytest.importorskip("flashinfer.autotuner.autotuner")
    monkeypatch.setattr(tuning, "_autotuner", fi)
    monkeypatch.delenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", raising=False)

    class Runner(fi.TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [7]

        def validate_tactic(self, inputs, tactic):
            return tactic == 7 and inputs[0].shape[0] == 32

        def validate_tactic_for_profile(self, inputs, tactic, profile):
            return tactic == 7 and profile.get_opt_shapes()[0][0] == 32

        def forward(self, inputs, tactic=-1, **kwargs):
            raise AssertionError("Cache lookup must not launch a kernel")

    tuner = fi.AutoTuner()
    runner = Runner()
    config = fi.TuningConfig()
    inputs = [torch.empty(1, 128)]
    profile = fi.OptimizationProfile([[fi.StaticDim(32), fi.StaticDim(128)]], [None])
    shapes = profile.get_opt_shapes()
    key = tuner._get_cache_key("probe", runner, shapes, config, ())
    tuner.profiling_cache[key] = (7, profile)
    tuner.is_tuning_mode = True
    with tuning._reuse_autotune_cache():
        hit, _, tactic, _ = tuner.search_cache(
            "probe",
            [runner],
            shapes,
            config,
            inputs=inputs,
            validation_profile=profile,
        )
        assert hit and tactic == 7
        assert tuner.is_tuning_mode


@pytest.mark.parametrize(
    "tokens,local,queries",
    [(512, 112, [512, 64]), (513, 112, [513, 65]), (512, 896, [512])],
)
def test_ep_candidates_keep_full_profile_inputs(monkeypatch, tokens, local, queries):
    seen = []
    inputs = [torch.empty(tokens), torch.empty(tokens, 4)]

    class MoERunner:
        num_experts, num_local_experts = 896, local
        num_fused_shared_experts = 0

        def get_valid_tactics(self, tensors, profile):
            seen.append(tensors[1].shape[0])
            assert tensors[0] is inputs[0]
            return [(128, 17)] if tensors[1].shape[0] > 100 else [(16, 377), (128, 17)]

    class AutoTuner:
        _lock = threading.RLock()

        def choose_one(self, op, runners, config, tensors, **kwargs):
            candidates = runners[0].get_valid_tactics(tensors, None)
            assert tensors is inputs and tensors[1].shape[0] == tokens
            if kwargs.get("fail"):
                raise RuntimeError("profile failed")
            return candidates

    monkeypatch.setitem(
        sys.modules, "flashinfer.autotuner", types.SimpleNamespace(AutoTuner=AutoTuner)
    )
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.fused_moe.core",
        types.SimpleNamespace(
            MoeRunnerInputs=types.SimpleNamespace(idx=lambda name: 1)
        ),
    )
    monkeypatch.setattr(
        tuning, "_autotuner", types.SimpleNamespace(AutoTuner=AutoTuner)
    )
    original_choose, original_valid = AutoTuner.choose_one, MoERunner.get_valid_tactics
    with tuning._ep_moe_candidates():
        args = ("flashinfer::trtllm_fp4_block_scale_moe", [MoERunner()], None, inputs)
        result = AutoTuner().choose_one(*args)
        assert seen == queries
        assert result == ([(128, 17), (16, 377)] if local < 896 else [(128, 17)])
        with pytest.raises(RuntimeError, match="profile failed"):
            AutoTuner().choose_one(*args, fail=True)
        assert MoERunner.get_valid_tactics is original_valid
    assert AutoTuner.choose_one is original_choose


def test_tuning_mode_is_owned_by_flashinfer(monkeypatch):
    _install_fake_flashinfer(monkeypatch, metadata={})
    assert not tuning.is_autotuning()
    with autotune(tune_mode=True, tuning_buckets=None, round_up=None):
        assert tuning.is_autotuning()
        with pytest.raises(RuntimeError), autotune(
            tune_mode=False, tuning_buckets=None, round_up=None
        ):
            assert not tuning.is_autotuning()
            raise RuntimeError("body failed")
        assert tuning.is_autotuning()
    assert not tuning.is_autotuning()


def test_nested_lookup_only_autotune_stops_enclosing_tuning(monkeypatch):
    """A lookup-only block inside a tuning block does not tune, even on error.

    FlashInfer's autotune(False) keeps an enclosing scope's tuning mode, so
    tokenspeed's autotune(tune_mode=False) turns it off for its block and
    restores it on normal exit and on an exception.
    """
    tuner, _ = _install_fake_flashinfer(monkeypatch, metadata={})

    @contextlib.contextmanager
    def flashinfer_autotune(tune_mode, **kwargs):
        if not tune_mode:
            yield
            return
        previous, tuner.is_tuning_mode = tuner.is_tuning_mode, True
        try:
            yield
        finally:
            tuner.is_tuning_mode = previous

    monkeypatch.setattr(tuning._autotuner, "autotune", flashinfer_autotune)
    with autotune(tune_mode=True, tuning_buckets=None, round_up=None):
        with autotune(tune_mode=False, tuning_buckets=None, round_up=None):
            assert not tuning.is_autotuning()
        assert tuning.is_autotuning()
        with pytest.raises(RuntimeError), autotune(
            tune_mode=False, tuning_buckets=None, round_up=None
        ):
            assert not tuning.is_autotuning()
            raise RuntimeError("body failed")
        assert tuning.is_autotuning()
    assert not tuning.is_autotuning()


def test_missing_flashinfer_is_a_noop(monkeypatch, tmp_path):
    monkeypatch.setattr(tuning, "_autotuner", None)
    assert tuning.autotune_cache_path({}) is None
    assert not tuning.load_autotune_cache(str(tmp_path / "cache.json"), None, 0)
    assert not tuning.save_autotune_cache(str(tmp_path / "cache.json"), None, 0)
    tuning.set_autotune_process_group(None)
    with autotune(tune_mode=True, tuning_buckets=None, round_up=None):
        assert not tuning.is_autotuning()


def test_peer_cache_failure_discards_local_results(monkeypatch, tmp_path):
    tuner, _ = _install_fake_flashinfer(monkeypatch, metadata={})
    path = str(tmp_path / "configs.json")
    assert save_autotune_cache(path, None, 0)
    monkeypatch.setattr(tuning.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(tuning.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(
        tuning.dist, "broadcast_object_list", lambda *args, **kwargs: None
    )

    gathers = 0

    def disagree(states, loaded, *, group):
        nonlocal gathers
        gathers += 1
        states[:] = [loaded, loaded if gathers == 1 else False]

    monkeypatch.setattr(tuning.dist, "all_gather_object", disagree)
    assert not load_autotune_cache(path, object(), 0)
    assert not tuner.active


def test_default_cache_directory_is_flashinfer_autotune(monkeypatch, tmp_path):
    _install_fake_flashinfer(monkeypatch, metadata={"gpu": "B300"})
    monkeypatch.delenv("TOKENSPEED_FLASHINFER_AUTOTUNE_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    path = autotune_cache_path({"model": "model-a"})
    assert Path(path).parent.parent == tmp_path / "tokenspeed" / "flashinfer-autotune"
    assert Path(path).name == "autotune_configs.json"


@pytest.mark.parametrize(
    "rank,local_payload",
    [(None, b"tactics"), (0, b"tactics"), (1, b"tactics"), (1, b"stale"), (1, None)],
)
def test_read_only_cache_load_does_not_rewrite_files(
    monkeypatch, tmp_path, rank, local_payload
):
    tuner, _ = _install_fake_flashinfer(monkeypatch, metadata={})
    directory = tmp_path / "read-only"
    directory.mkdir()
    path = directory / "configs.json"
    if local_payload is not None:
        path.write_bytes(local_payload)
        path.chmod(0o444)
    directory.chmod(0o555)
    installer = Mock(side_effect=AssertionError("loading must not rewrite the cache"))
    monkeypatch.setattr(tuning, "_install_autotune_cache_bytes", installer)
    loader = Mock(wraps=tuner.load_configs)
    monkeypatch.setattr(tuner, "load_configs", loader)
    group = None if rank is None else object()
    if group is not None:
        monkeypatch.setattr(tuning.dist, "get_rank", lambda: rank)
        monkeypatch.setattr(tuning.dist, "get_world_size", lambda group: 2)

        def broadcast(payload_box, *, src, group):
            assert src == 0
            assert payload_box == ([b"tactics"] if rank == 0 else [None])
            payload_box[0] = b"tactics"

        def gather(states, loaded, *, group):
            states[:] = [loaded, loaded]

        monkeypatch.setattr(tuning.dist, "broadcast_object_list", broadcast)
        monkeypatch.setattr(tuning.dist, "all_gather_object", gather)
    try:
        assert load_autotune_cache(str(path), group, 0)
        assert tuner.active
        installer.assert_not_called()
        loaded_path = Path(loader.call_args.args[0])
        assert loaded_path != path
        assert not loaded_path.exists()
        if local_payload is None:
            assert not path.exists()
        else:
            assert path.read_bytes() == local_payload
    finally:
        directory.chmod(0o755)
        if path.exists():
            path.chmod(0o644)


def test_owner_loads_the_bytes_it_broadcast(monkeypatch, tmp_path):
    tuner, _ = _install_fake_flashinfer(monkeypatch, metadata={})
    path = tmp_path / "configs.json"
    path.write_bytes(b"tactics")
    monkeypatch.setattr(tuning.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(tuning.dist, "get_world_size", lambda group: 2)

    def broadcast(payload_box, *, src, group):
        # Another engine replaces the file after the owner has read it.
        path.write_bytes(b"rewritten")

    def gather(states, loaded, *, group):
        states[:] = [loaded, loaded]

    monkeypatch.setattr(tuning.dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(tuning.dist, "all_gather_object", gather)
    assert load_autotune_cache(str(path), object(), 0)
    assert tuner.active


@pytest.mark.parametrize("available", [False, True])
def test_mixed_flashinfer_availability_fails_before_cache_broadcast(
    monkeypatch, available
):
    _install_fake_flashinfer(monkeypatch, metadata={})
    if not available:
        monkeypatch.setattr(tuning, "_autotuner", None)
    monkeypatch.setattr(tuning.dist, "get_world_size", lambda group: 2)

    def gather(states, local, *, group):
        assert local is available
        states[:] = [True, False]

    monkeypatch.setattr(tuning.dist, "all_gather_object", gather)
    broadcast = Mock(side_effect=AssertionError("must fail before broadcasting"))
    monkeypatch.setattr(tuning.dist, "broadcast_object_list", broadcast)
    with pytest.raises(RuntimeError, match="availability differs"):
        load_autotune_cache(None, object(), 0)
    broadcast.assert_not_called()


def test_legacy_bundled_configs_do_not_bypass_tuning(monkeypatch):
    _install_fake_flashinfer(monkeypatch, metadata={})
    monkeypatch.setenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "1")
    original = tuning._autotuner.AutoTuner.search_cache
    with tuning._reuse_autotune_cache():
        assert tuning._autotuner.AutoTuner.search_cache is original


def test_partial_rank_cache_hit_profiles_on_every_rank(monkeypatch):
    _install_fake_flashinfer(monkeypatch, metadata={})
    monkeypatch.setattr(tuning, "_autotune_process_group", object(), raising=False)
    monkeypatch.setattr(tuning.dist, "get_world_size", lambda group: 2)

    def gather(states, hit, *, group):
        states[:] = [hit, False]

    monkeypatch.setattr(tuning.dist, "all_gather_object", gather)
    tuner = types.SimpleNamespace(
        _lock=threading.RLock(),
        is_tuning_mode=True,
        _blocklist=types.SimpleNamespace(filter=lambda *args: [7]),
    )
    search = tuning._autotuner.AutoTuner.search_cache
    search.return_value = (True, 0, 7, None)
    with tuning._reuse_autotune_cache():
        assert tuning._autotuner.AutoTuner.search_cache(
            tuner,
            "probe",
            [object()],
            ((1, 128),),
            object(),
            require_profiling_policy=True,
        ) == (False, 0, -1, None)
    assert search.call_args.kwargs["require_profiling_policy"] is True
    assert tuner.is_tuning_mode


def test_save_keeps_rank_specific_tactics(monkeypatch, tmp_path):
    import json

    tuner, _ = _install_fake_flashinfer(monkeypatch, metadata={})
    local = {"_metadata": {}, "rank0": ["Runner", 7]}
    peer = {"_metadata": {}, "rank1": ["Runner", 9]}
    monkeypatch.setattr(
        tuner, "save_configs", lambda path: Path(path).write_text(json.dumps(local))
    )
    monkeypatch.setattr(tuning.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(tuning.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(tuning.dist, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(tuning.dist, "broadcast_object_list", lambda *a, **k: None)

    def gather(states, value, *, group):
        states[:] = [
            value,
            value if isinstance(value, bool) else json.dumps(peer).encode(),
        ]

    monkeypatch.setattr(tuning.dist, "all_gather_object", gather)
    path = tmp_path / "configs.json"
    assert save_autotune_cache(str(path), object(), 0)
    assert json.loads(path.read_bytes()) == local | peer


def test_autotune_cache_ignores_ephemeral_uv_and_pyc_record_entries(
    monkeypatch, tmp_path, request
) -> None:
    import importlib.metadata
    import json

    request.addfinalizer(tuning._stable_package_record_digest.cache_clear)

    class _FakeDist:
        def __init__(self, version: str, record: str | None) -> None:
            self.version = version
            self._record = record

        def read_text(self, filename: str) -> str | None:
            return self._record if filename == "RECORD" else None

    # Mirror real FlashInfer's two-module layout (flashinfer.autotuner
    # re-exporting from flashinfer.autotuner.autotuner).
    impl_mod = types.ModuleType("flashinfer.autotuner.autotuner")
    pkg_mod = types.ModuleType("flashinfer.autotuner")
    fi_root = types.ModuleType("flashinfer")
    fi_root.__path__ = []
    fi_root.autotuner = pkg_mod

    state = {
        "raw_dsl": "",
        "dists": {},
    }

    def raw_collect_metadata() -> dict[str, object]:
        return {
            "gpu": "B300",
            "flashinfer_version": "0.7.5",
            "cutlass_dsl_version": state["raw_dsl"],
        }

    class _ValidatingTuner:
        def __init__(self) -> None:
            self.active = False
            self.is_tuning_mode = False
            self.saved_meta: dict[str, object] | None = None

        def save_configs(self, path: str) -> None:
            meta = impl_mod._collect_metadata()
            self.saved_meta = meta
            Path(path).write_text(
                json.dumps({"_metadata": meta, "op": ["Runner", 7]}),
                encoding="utf-8",
            )

        def load_configs(self, path: str) -> bool:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            if payload.get("_metadata") != impl_mod._collect_metadata():
                return False
            self.active = True
            return True

        def clear_cache(self) -> None:
            self.active = False

    _ValidatingTuner.__module__ = impl_mod.__name__
    tuner = _ValidatingTuner()

    class _AutoTuner:
        @staticmethod
        def get():
            return tuner

    impl_mod._collect_metadata = raw_collect_metadata
    impl_mod.AutoTuner = _AutoTuner
    pkg_mod._collect_metadata = raw_collect_metadata
    pkg_mod.AutoTuner = _AutoTuner

    monkeypatch.setitem(sys.modules, "flashinfer", fi_root)
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", pkg_mod)
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner.autotuner", impl_mod)
    monkeypatch.setattr(tuning, "_autotuner", pkg_mod)
    monkeypatch.setenv("TOKENSPEED_FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path))

    def fake_distribution(name: str):
        if name not in state["dists"]:
            raise importlib.metadata.PackageNotFoundError(name)
        return state["dists"][name]

    monkeypatch.setattr(importlib.metadata, "distribution", fake_distribution)

    host_a_cutlass_record = "\n".join(
        [
            "nvidia_cutlass_dsl/core.py,sha256=aaaa1111,1024",
            "nvidia_cutlass_dsl/lib.so,sha256=bbbb2222,4096",
            "nvidia_cutlass_dsl/INSTALLER,sha256=pkgdata1,16",
            "nvidia_cutlass_dsl-4.8.0.dist-info/METADATA,sha256=cccc3333,512",
            "nvidia_cutlass_dsl-4.8.0.dist-info/direct_url.json,sha256=hostA_whl_path,128",
            "nvidia_cutlass_dsl-4.8.0.dist-info/uv_cache.json,sha256=hostA_ts,96",
            "nvidia_cutlass_dsl-4.8.0.dist-info/INSTALLER,sha256=uv_hash,3",
            "nvidia_cutlass_dsl-4.8.0.dist-info/RECORD,,",
        ]
    )
    host_a_torch_record = "\n".join(
        [
            "torch/__init__.py,sha256=tttt1111,2048",
            "../../../bin/torchrun,sha256=hostA_shebang,256",
            "torch-2.14.0+cu130.dist-info/direct_url.json,sha256=torchA_whl_path,128",
            "torch-2.14.0+cu130.dist-info/uv_cache.json,sha256=torchA_ts,96",
            "torch-2.14.0+cu130.dist-info/RECORD,,",
        ]
    )
    # Host B has identical package code/binaries (in different RECORD order),
    # different direct_url.json wheel paths, different uv_cache.json timestamps,
    # different INSTALLER, and new .pyc files.
    host_b_cutlass_record = "\n".join(
        [
            "nvidia_cutlass_dsl-4.8.0.dist-info/METADATA,sha256=cccc3333,512",
            "nvidia_cutlass_dsl/lib.so,sha256=bbbb2222,4096",
            "nvidia_cutlass_dsl/INSTALLER,sha256=pkgdata1,16",
            "nvidia_cutlass_dsl/core.py,sha256=aaaa1111,1024",
            "nvidia_cutlass_dsl/__pycache__/core.cpython-312.pyc,,",
            "nvidia_cutlass_dsl-4.8.0.dist-info/direct_url.json,sha256=hostB_whl_path,128",
            "nvidia_cutlass_dsl-4.8.0.dist-info/uv_cache.json,sha256=hostB_ts,96",
            "nvidia_cutlass_dsl-4.8.0.dist-info/INSTALLER,sha256=pip_hash,4",
            "nvidia_cutlass_dsl-4.8.0.dist-info/RECORD,,",
        ]
    )
    host_b_torch_record = "\n".join(
        [
            "torch/__init__.py,sha256=tttt1111,2048",
            "../../../bin/torchrun,sha256=hostB_shebang,256",
            "torch/__pycache__/__init__.cpython-312.pyc,,",
            "torch-2.14.0+cu130.dist-info/direct_url.json,sha256=torchB_whl_path,128",
            "torch-2.14.0+cu130.dist-info/uv_cache.json,sha256=torchB_ts,96",
            "torch-2.14.0+cu130.dist-info/RECORD,,",
        ]
    )

    config = {"model": "kimi-k3", "dp": 16, "ep": 16}

    # Host A computes cache path and saves configs.
    tuning._stable_package_record_digest.cache_clear()
    state["raw_dsl"] = "nvidia-cutlass-dsl==4.8.0:raw_a1;torch==2.14.0+cu130:raw_a2"
    state["dists"] = {
        "nvidia-cutlass-dsl": _FakeDist("4.8.0", host_a_cutlass_record),
        "torch": _FakeDist("2.14.0+cu130", host_a_torch_record),
    }
    path_a = autotune_cache_path(config)
    assert path_a is not None
    assert save_autotune_cache(path_a, None, 0)
    assert impl_mod._collect_metadata is raw_collect_metadata
    assert pkg_mod._collect_metadata is raw_collect_metadata
    assert tuner.saved_meta is not None
    assert "raw_a1" not in str(tuner.saved_meta["cutlass_dsl_version"])

    # Host B gets the exact same cache path and loads Host A's saved cache.
    tuning._stable_package_record_digest.cache_clear()
    state["raw_dsl"] = "nvidia-cutlass-dsl==4.8.0:raw_b1;torch==2.14.0+cu130:raw_b2"
    state["dists"] = {
        "nvidia-cutlass-dsl": _FakeDist("4.8.0", host_b_cutlass_record),
        "torch": _FakeDist("2.14.0+cu130", host_b_torch_record),
    }
    path_b = autotune_cache_path(config)
    assert path_b == path_a
    assert load_autotune_cache(path_b, None, 0)
    assert tuner.active
    assert impl_mod._collect_metadata is raw_collect_metadata
    assert pkg_mod._collect_metadata is raw_collect_metadata

    # Host C changes an actual installed file hash (same package version):
    # cache path must change and Host A's saved cache must be rejected.
    tuning._stable_package_record_digest.cache_clear()
    host_c_cutlass_record = host_a_cutlass_record.replace(
        "sha256=aaaa1111", "sha256=modified9"
    )
    state["dists"]["nvidia-cutlass-dsl"] = _FakeDist("4.8.0", host_c_cutlass_record)
    path_c = autotune_cache_path(config)
    assert path_c != path_a
    assert not load_autotune_cache(path_a, None, 0)
    assert not tuner.active

    # Package data files outside *.dist-info with an ephemeral-looking basename
    # (e.g. INSTALLER) remain part of the digest.
    tuning._stable_package_record_digest.cache_clear()
    host_d_cutlass_record = host_a_cutlass_record.replace(
        "sha256=pkgdata1", "sha256=pkgdata2"
    )
    state["dists"]["nvidia-cutlass-dsl"] = _FakeDist("4.8.0", host_d_cutlass_record)
    assert autotune_cache_path(config) != path_a

    # Unhashed RECORD (no content hashes) falls back to FlashInfer's original raw hash.
    tuning._stable_package_record_digest.cache_clear()
    state["dists"]["nvidia-cutlass-dsl"] = _FakeDist(
        "4.8.0", "nvidia_cutlass_dsl/core.py,,\n"
    )
    state["raw_dsl"] = "nvidia-cutlass-dsl==4.8.0:unhashed_1"
    path_unhashed_1 = autotune_cache_path(config)
    state["raw_dsl"] = "nvidia-cutlass-dsl==4.8.0:unhashed_2"
    path_unhashed_2 = autotune_cache_path(config)
    assert path_unhashed_1 != path_unhashed_2
