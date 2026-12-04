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

"""Committed TunableOp BLAS files, their lookup and the online-tuning switch; no GPU."""

from __future__ import annotations

import contextlib
import glob
import os
from unittest.mock import patch

import pytest
import torch
from tokenspeed_kernel.ops.gemm import hipblaslt
from tokenspeed_kernel.ops.gemm._hipblaslt import tuning

# The keys TunableOp stamps on ROCm; a file missing one is rejected at load.
_STAMP_KEYS = {
    "PT_VERSION",
    "HIP_VERSION",
    "HIPBLASLT_VERSION",
    "ROCBLAS_VERSION",
    "GCN_ARCH_NAME",
}


def test_file_is_named_after_device():
    assert tuning.hipblaslt_tuned_file("AMD Instinct MI355X") == os.path.join(
        tuning.TUNED_CONFIG_DIR, "device_name=AMD_Instinct_MI355X.csv"
    )


def _committed_files() -> list[str]:
    return sorted(glob.glob(os.path.join(tuning.TUNED_CONFIG_DIR, "*.csv")))


def test_no_committed_device_file_is_named_after_a_generic_device_name():
    generic = {
        tuning.hipblaslt_tuned_file(name) for name in tuning.GENERIC_DEVICE_NAMES
    }
    assert not generic & set(_committed_files())


def test_tuning_refuses_a_default_device_file_for_a_generic_name():
    name = next(iter(tuning.GENERIC_DEVICE_NAMES))
    with (
        patch.object(torch.cuda, "get_device_name", return_value=name),
        pytest.raises(ValueError, match="generic device name"),
    ):
        # Raises before TunableOp or the GPU are touched.
        tuning.tune_hipblaslt_solutions(
            shapes=[(64, 64)], rows=[8], dtype=torch.bfloat16, cold_bytes=1
        )


def test_mi355x_file_is_committed():
    assert os.path.exists(tuning.hipblaslt_tuned_file("AMD Instinct MI355X"))
    assert os.path.exists(os.path.join(tuning.TUNED_CONFIG_DIR, "gcn_arch=gfx950.csv"))


@pytest.mark.parametrize("path", _committed_files(), ids=os.path.basename)
def test_committed_file_is_wellformed(path):
    name = os.path.basename(path)
    assert name.startswith(("device_name=", "gcn_arch=")) and " " not in name
    assert set(tuning.hipblaslt_file_validators(path)) == _STAMP_KEYS
    entries = 0
    with open(path) as f:
        for line in f:
            fields = line.rstrip("\n").split(",")
            assert len(fields) in (3, 4), line
            if fields[0] == "Validator":
                continue
            op, params, solution, ms = fields
            assert op.startswith("GemmTunableOp_"), line
            assert solution.startswith(("Gemm_Hipblaslt_", "Gemm_Rocblas_")), line
            assert float(ms) > 0
            entries += 1
    assert entries > 0


_GFX950 = "gfx950:sramecc+:xnack-"


def _gemm_keys(path) -> set[tuple[str, str]]:
    with open(path) as f:
        return {
            tuple(line.split(",")[:2]) for line in f if not line.startswith("Validator")
        }


@pytest.mark.parametrize(
    "device_name, arch_name, files, rows",
    [
        # Unchanged from the single MI355X file this split replaced.
        (
            "AMD Instinct MI355X",
            _GFX950,
            ["gcn_arch=gfx950.csv", "device_name=AMD_Instinct_MI355X.csv"],
            105,
        ),
        # A generic name some MI355X drivers report shares the architecture's
        # rows only.
        ("AMD Radeon Graphics", _GFX950, ["gcn_arch=gfx950.csv"], 75),
        ("AMD Instinct MI355X", "gfx942", [], 0),
    ],
)
def test_committed_files_of_a_gpu(device_name, arch_name, files, rows):
    paths = tuning.find_hipblaslt_tuned_files(device_name, arch_name)
    assert [os.path.basename(path) for path in paths] == files
    assert sum(len(_gemm_keys(path)) for path in paths) == rows


@pytest.mark.parametrize("path", _committed_files(), ids=os.path.basename)
def test_device_file_lists_no_gemm_of_its_architecture_file(path):
    # A device file adds GEMMs; one listed in both would leave the
    # architecture file's same-bits row to load order.
    arch_name = tuning.hipblaslt_file_validators(path)["GCN_ARCH_NAME"]
    shared = [
        other
        for other in tuning.find_hipblaslt_tuned_files("", arch_name)
        if other != path and _gemm_keys(other) & _gemm_keys(path)
    ]
    assert not shared


def test_device_file_of_another_architecture_is_skipped_loudly(tmp_path, caplog):
    with open(tmp_path / "device_name=AMD_Instinct_MI355X.csv", "w") as f:
        for key in sorted(_STAMP_KEYS - {"GCN_ARCH_NAME"}):
            f.write(f"Validator,{key},1\n")
        f.write("Validator,GCN_ARCH_NAME,gfx942\n")
    with (
        patch.object(tuning, "TUNED_CONFIG_DIR", str(tmp_path)),
        caplog.at_level("WARNING", logger=tuning.logger.name),
    ):
        assert tuning.find_hipblaslt_tuned_files("AMD Instinct MI355X", _GFX950) == []
    assert "stamped for 'gfx942'" in caplog.text


def test_unreadable_committed_file_is_skipped_loudly(tmp_path, caplog):
    # A directory named like a tuned file cannot be read as one.
    (tmp_path / "gcn_arch=broken.csv").mkdir()
    with (
        patch.object(tuning, "TUNED_CONFIG_DIR", str(tmp_path)),
        caplog.at_level("WARNING", logger=tuning.logger.name),
    ):
        assert tuning.find_hipblaslt_tuned_files("AMD Instinct MI355X", _GFX950) == []
    assert "gcn_arch=broken.csv" in caplog.text


def _write_stamped_file(path, stack: str, arch_name: str = _GFX950) -> None:
    with open(path, "w") as f:
        for key in sorted(_STAMP_KEYS - {"GCN_ARCH_NAME"}):
            f.write(f"Validator,{key},{stack}\n")
        f.write(f"Validator,GCN_ARCH_NAME,{arch_name}\n")


def _stack_stamp(stack: str) -> dict[str, str]:
    return {key: stack for key in _STAMP_KEYS - {"GCN_ARCH_NAME"}} | {
        "GCN_ARCH_NAME": _GFX950
    }


def test_files_of_several_stacks_are_all_found(tmp_path):
    for name, stack in (
        ("gcn_arch=gfx950.csv", "old"),
        ("gcn_arch=gfx950@new.csv", "new"),
        ("device_name=AMD_Instinct_MI355X.csv", "old"),
        ("device_name=AMD_Instinct_MI355X@new.csv", "new"),
        ("device_name=AMD_Instinct_MI350X@new.csv", "new"),
    ):
        _write_stamped_file(tmp_path / name, stack)
    with patch.object(tuning, "TUNED_CONFIG_DIR", str(tmp_path)):
        paths = tuning.find_hipblaslt_tuned_files("AMD Instinct MI355X", _GFX950)
    assert [os.path.basename(path) for path in paths] == [
        "gcn_arch=gfx950.csv",
        "gcn_arch=gfx950@new.csv",
        "device_name=AMD_Instinct_MI355X.csv",
        "device_name=AMD_Instinct_MI355X@new.csv",
    ]


def test_two_files_of_one_stack_are_rejected(tmp_path):
    _write_stamped_file(tmp_path / "device_name=AMD_Instinct_MI355X.csv", "new")
    _write_stamped_file(tmp_path / "device_name=AMD_Instinct_MI355X@new.csv", "new")
    with (
        patch.object(tuning, "TUNED_CONFIG_DIR", str(tmp_path)),
        pytest.raises(ValueError, match="several committed tuned files for one stack"),
    ):
        tuning.find_hipblaslt_tuned_files("AMD Instinct MI355X", _GFX950)


class _ReadingTunable:
    """The ``torch.cuda.tunable`` calls a load makes; records the files read."""

    def __init__(self):
        self.read = []

    def tuning_enable(self, value):
        pass

    def record_untuned_enable(self, value):
        pass

    def set_filename(self, name, insert_device_ordinal=False):
        pass

    def enable(self, value):
        pass

    def read_file(self, path):
        self.read.append(os.path.basename(path))
        return True

    def get_results(self):
        return self.read


class _Gfx950Properties:
    gcnArchName = _GFX950


@pytest.mark.parametrize(
    "running, loaded, warned",
    [
        # The other stack's files are skipped without a warning.
        (
            "new",
            ["gcn_arch=gfx950@new.csv", "device_name=AMD_Instinct_MI355X@new.csv"],
            [],
        ),
        # No device file for this stack: its GEMMs run untuned, loudly.
        ("old", ["gcn_arch=gfx950.csv"], ["device_name=AMD_Instinct_MI355X@new.csv"]),
    ],
)
def test_load_takes_the_running_stacks_files(tmp_path, caplog, running, loaded, warned):
    for name, stack in (
        ("gcn_arch=gfx950.csv", "old"),
        ("gcn_arch=gfx950@new.csv", "new"),
        ("device_name=AMD_Instinct_MI355X@new.csv", "new"),
    ):
        _write_stamped_file(tmp_path / name, stack)
    fake = _ReadingTunable()
    with (
        patch.object(tuning, "TUNED_CONFIG_DIR", str(tmp_path)),
        patch.object(torch.version, "hip", "7.2"),
        patch.object(torch.cuda, "tunable", fake),
        patch.object(torch.cuda, "get_device_name", return_value="AMD Instinct MI355X"),
        patch.object(torch.cuda, "current_device", return_value=0),
        patch.object(
            torch.cuda, "get_device_properties", return_value=_Gfx950Properties()
        ),
        patch.object(tuning, "_current_validators", return_value=_stack_stamp(running)),
        caplog.at_level("WARNING", logger=tuning.logger.name),
    ):
        assert tuning.load_hipblaslt_tuned_solutions()
    assert fake.read == loaded
    warnings = [record.getMessage() for record in caplog.records]
    assert len(warnings) == len(warned)
    for name, message in zip(warned, warnings):
        assert name in message


class _Properties:
    """Device properties with an architecture that has no tuned file."""

    gcnArchName = "gfx000"


def test_gpu_without_file_is_skipped_loudly(caplog):
    with (
        patch.object(torch.version, "hip", "7.2"),
        patch.object(torch.cuda, "get_device_name", return_value="No Such GPU"),
        patch.object(torch.cuda, "current_device", return_value=0),
        patch.object(torch.cuda, "get_device_properties", return_value=_Properties()),
        caplog.at_level("WARNING", logger=tuning.logger.name),
    ):
        # Returns before TunableOp or the GPU are touched.
        assert not tuning.load_hipblaslt_tuned_solutions()
    assert "GEMMs run untuned" in caplog.text
    assert "device_name=No_Such_GPU.csv" in caplog.text


def test_default_load_is_noop_off_rocm():
    hipblaslt._load_default.cache_clear()
    try:
        with (
            patch.object(torch.version, "hip", None),
            patch.object(tuning, "load_hipblaslt_tuned_solutions") as load,
        ):
            assert not hipblaslt.load_hipblaslt_tuned_solutions()
            assert not hipblaslt.load_hipblaslt_tuned_solutions()
        load.assert_not_called()
    finally:
        hipblaslt._load_default.cache_clear()


def test_default_load_runs_once_per_process():
    hipblaslt._load_default.cache_clear()
    try:
        with (
            patch.object(torch.version, "hip", "7.2"),
            patch.object(
                tuning, "load_hipblaslt_tuned_solutions", return_value=False
            ) as load,
        ):
            hipblaslt.load_hipblaslt_tuned_solutions()
            hipblaslt.load_hipblaslt_tuned_solutions()
        load.assert_called_once_with()
    finally:
        hipblaslt._load_default.cache_clear()


class _FakeTunable:
    """The ``torch.cuda.tunable`` calls online tuning makes, with their state."""

    def __init__(self, *, enabled: bool, results: int):
        self.enabled = enabled
        self.tuning = False
        self.filename = "committed.csv" if enabled else ""
        self.rotating_mb = 0
        self.results = [("op", "params", "solution", 1.0)] * results
        self.calls = []

    def is_enabled(self):
        return self.enabled

    def enable(self, value):
        self.calls.append(("enable", value))
        self.enabled = value

    def tuning_enable(self, value):
        self.calls.append(("tuning_enable", value))
        self.tuning = value

    def record_untuned_enable(self, value):
        self.calls.append(("record_untuned_enable", value))

    def set_filename(self, name, insert_device_ordinal=False):
        self.calls.append(("set_filename", name))
        self.filename = name

    def get_rotating_buffer_size(self):
        return self.rotating_mb

    def set_rotating_buffer_size(self, mb):
        self.rotating_mb = mb

    def get_results(self):
        return self.results


@contextlib.contextmanager
def _patched_tunable(fake):
    with (
        patch.object(torch.cuda, "tunable", fake),
        patch.object(torch.cuda, "synchronize"),
    ):
        yield


def test_online_tuning_extends_loaded_file_in_memory():
    fake = _FakeTunable(enabled=True, results=30)
    with _patched_tunable(fake):
        with tuning.hipblaslt_online_tuning(cold_bytes=512 * 2**20):
            assert fake.tuning and fake.enabled
            # New results go nowhere on disk; the committed file stays as is.
            assert fake.filename == os.devnull
            assert fake.rotating_mb == 512
            fake.results = fake.results + [("op", "new", "solution", 1.0)]
    assert not fake.tuning and fake.enabled  # replay continues
    assert fake.filename == os.devnull
    assert fake.rotating_mb == 0
    # The loaded file's TunableOp state is kept, not reset.
    assert ("enable", True) not in fake.calls


def test_online_tuning_without_file_avoids_default_file():
    fake = _FakeTunable(enabled=False, results=0)
    with _patched_tunable(fake):
        with tuning.hipblaslt_online_tuning():
            assert fake.tuning and fake.enabled
    # The file name is set before TunableOp's first lookup reads it.
    assert fake.calls.index(("set_filename", os.devnull)) < fake.calls.index(
        ("enable", True)
    )
    assert not fake.tuning and fake.enabled


def test_online_tuning_stops_on_error():
    fake = _FakeTunable(enabled=True, results=30)
    with _patched_tunable(fake):
        with pytest.raises(RuntimeError):
            with tuning.hipblaslt_online_tuning():
                raise RuntimeError("warmup failed")
    assert not fake.tuning and fake.rotating_mb == 0


@pytest.mark.parametrize(
    "hip, env, expected",
    [("7.2", None, False), ("7.2", "0", False), ("7.2", "1", True), (None, "1", False)],
)
def test_autotune_flag(monkeypatch, hip, env, expected):
    if env is None:
        monkeypatch.delenv(hipblaslt.AUTOTUNE_ENV, raising=False)
    else:
        monkeypatch.setenv(hipblaslt.AUTOTUNE_ENV, env)
    with patch.object(torch.version, "hip", hip):
        assert hipblaslt.hipblaslt_autotune_enabled() is expected


def test_online_tuning_is_noop_off_rocm():
    with (
        patch.object(torch.version, "hip", None),
        patch.object(tuning, "hipblaslt_online_tuning") as online,
    ):
        with hipblaslt.hipblaslt_online_tuning():
            pass
    online.assert_not_called()
