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


def _committed_files() -> list[str]:
    return sorted(glob.glob(os.path.join(tuning.TUNED_CONFIG_DIR, "*.csv")))


@pytest.mark.parametrize("path", _committed_files(), ids=os.path.basename)
def test_committed_file_is_wellformed(path):
    name = os.path.basename(path)
    assert name.startswith("gcn_arch=") and " " not in name
    sections = tuning.hipblaslt_file_sections(path)
    stamps = [stamp for stamp, _ in sections]
    # One section per stack, all of one architecture.
    assert all(set(stamp) == _STAMP_KEYS for stamp in stamps)
    assert len({stamp["GCN_ARCH_NAME"] for stamp in stamps}) == 1
    assert len({tuple(sorted(stamp.items())) for stamp in stamps}) == len(stamps)
    for _, rows in sections:
        assert rows
        for row in rows:
            op, params, solution, ms = row.split(",")
            assert op.startswith("GemmTunableOp_"), row
            assert solution.startswith(("Gemm_Hipblaslt_", "Gemm_Rocblas_")), row
            assert float(ms) > 0


@pytest.mark.parametrize("path", _committed_files(), ids=os.path.basename)
def test_committed_file_lists_each_gemm_once(path):
    # TunableOp keeps one of two rows for a GEMM, by file order.
    for _, rows in tuning.hipblaslt_file_sections(path):
        keys = [tuple(row.split(",")[:2]) for row in rows]
        assert len(keys) == len(set(keys))


_GFX950 = "gfx950:sramecc+:xnack-"


def _gemm_keys(path) -> set[tuple[str, str]]:
    with open(path) as f:
        return {
            tuple(line.split(",")[:2]) for line in f if not line.startswith("Validator")
        }


@pytest.mark.parametrize(
    "arch_name, file, rows",
    [
        # Every gfx950 GPU, whatever name its driver reports, loads one file.
        (_GFX950, "gcn_arch=gfx950.csv", 75),
        ("gfx942", None, 0),
    ],
)
def test_committed_file_of_an_architecture(arch_name, file, rows):
    path = tuning.find_hipblaslt_tuned_file(arch_name)
    assert (path and os.path.basename(path)) == file
    assert (len(_gemm_keys(path)) if path else 0) == rows


def _write_stamped(path, arch_name: str, rows: tuple[str, ...] = ()) -> None:
    with open(path, "w") as f:
        for key in sorted(_STAMP_KEYS - {"GCN_ARCH_NAME"}):
            f.write(f"Validator,{key},1\n")
        f.write(f"Validator,GCN_ARCH_NAME,{arch_name}\n")
        for row in rows:
            f.write(f"{row}\n")


def test_file_is_found_by_its_stamp_not_its_name(tmp_path):
    _write_stamped(tmp_path / "gcn_arch=a.csv", "gfx942")
    _write_stamped(tmp_path / "gcn_arch=b.csv", _GFX950)
    # Named after a GPU model, with this architecture's stamp: never loaded.
    _write_stamped(tmp_path / "device_name=AMD_Instinct_MI355X.csv", _GFX950)
    with patch.object(tuning, "TUNED_CONFIG_DIR", str(tmp_path)):
        assert tuning.find_hipblaslt_tuned_file(_GFX950) == str(
            tmp_path / "gcn_arch=b.csv"
        )
        assert tuning.find_hipblaslt_tuned_file("gfx1250") is None


def test_several_files_of_one_architecture_raise(tmp_path):
    _write_stamped(tmp_path / "gcn_arch=a.csv", _GFX950)
    _write_stamped(tmp_path / "gcn_arch=b.csv", _GFX950)
    with (
        patch.object(tuning, "TUNED_CONFIG_DIR", str(tmp_path)),
        pytest.raises(ValueError, match="several committed tuned files"),
    ):
        tuning.find_hipblaslt_tuned_file(_GFX950)


def test_default_tuning_file_of_an_architecture(tmp_path):
    _write_stamped(tmp_path / "gcn_arch=gfx950.csv", _GFX950)
    with patch.object(tuning, "TUNED_CONFIG_DIR", str(tmp_path)):
        # The committed file of the architecture is extended.
        assert tuning.default_hipblaslt_tuned_file(_GFX950) == str(
            tmp_path / "gcn_arch=gfx950.csv"
        )
        # An architecture without a file gets a new one named after it.
        assert tuning.default_hipblaslt_tuned_file("gfx1250:sramecc+") == str(
            tmp_path / "gcn_arch=gfx1250.csv"
        )
        # Another variant of gfx950 must not take over gfx950's file.
        with pytest.raises(ValueError, match="is not stamped"):
            tuning.default_hipblaslt_tuned_file("gfx950:sramecc-:xnack+")


def test_unreadable_committed_file_is_skipped_loudly(tmp_path, caplog):
    # A directory named like a tuned file cannot be read as one.
    (tmp_path / "gcn_arch=broken.csv").mkdir()
    with (
        patch.object(tuning, "TUNED_CONFIG_DIR", str(tmp_path)),
        caplog.at_level("WARNING", logger=tuning.logger.name),
    ):
        assert tuning.find_hipblaslt_tuned_file(_GFX950) is None
    assert "gcn_arch=broken.csv" in caplog.text


class _Properties:
    """Device properties with an architecture that has no tuned file."""

    gcnArchName = "gfx000"


def test_gpu_without_file_is_skipped_loudly(caplog):
    with (
        patch.object(torch.version, "hip", "7.2"),
        patch.object(torch.cuda, "current_device", return_value=0),
        patch.object(torch.cuda, "get_device_properties", return_value=_Properties()),
        caplog.at_level("WARNING", logger=tuning.logger.name),
    ):
        # Returns before TunableOp or the GPU are touched.
        assert not tuning.load_hipblaslt_tuned_solutions()
    assert "GEMMs run untuned" in caplog.text
    assert "gfx000" in caplog.text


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
        # TunableOp tunes by default; loading a committed file turns it off.
        self.tuning = not enabled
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

    def get_validators(self):
        return [("PT_VERSION", "2.9")]

    def read_file(self, path):
        self.calls.append(("read_file", path, self.tuning))
        with open(path) as f:
            rows = [line.rstrip("\n").split(",") for line in f]
        self.results = self.results + [
            (op, params, solution, float(ms))
            for op, params, solution, ms in (r for r in rows if r[0] != "Validator")
        ]
        return True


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


_COMMITTED = ("GemmTunableOp_BFloat16_TN", "tn_5120_4_6144", "Gemm_Hipblaslt_1", 0.01)
_ONLINE = ("GemmTunableOp_BFloat16_TN", "tn_5120_8_6144", "Gemm_Rocblas_2", 0.02)


def _online_tuning(fake, cache, *, write=True, tuned=((),)):
    # One tuning block per entry of ``tuned``, inside one cache block.
    with (
        _patched_tunable(fake),
        patch.object(tuning, "_current_validators", lambda: {"PT_VERSION": "2.9"}),
    ):
        with tuning.hipblaslt_online_tuning_cache(cache, write=write):
            for block in tuned:
                with tuning.hipblaslt_online_tuning():
                    fake.results = fake.results + list(block)


def _rows(path):
    with open(path) as f:
        return f.read().splitlines()


def test_online_tuning_saves_its_picks_for_the_next_start(tmp_path):
    cache = str(tmp_path / "sub" / "env.hipblaslt.csv")
    fake = _FakeTunable(enabled=True, results=0)
    fake.results = [_COMMITTED]
    _online_tuning(fake, cache, tuned=[[_ONLINE]])
    # The committed rows stay in their file; the new pick is saved, stamped.
    saved = ["Validator,PT_VERSION,2.9", ",".join(map(str, _ONLINE))]
    assert _rows(cache) == saved

    # The next start reads the picks before tuning starts and tunes nothing.
    fake = _FakeTunable(enabled=True, results=0)
    fake.results = [_COMMITTED]
    _online_tuning(fake, cache)
    assert ("read_file", cache, False) in fake.calls
    assert fake.results == [_COMMITTED, _ONLINE]
    assert _rows(cache) == saved


def test_online_tuning_saves_the_picks_of_every_block(tmp_path):
    cache = str(tmp_path / "env.hipblaslt.csv")
    _online_tuning(_FakeTunable(enabled=False, results=0), cache, tuned=[[_ONLINE]])
    later = ("GemmTunableOp_BFloat16_TN", "tn_5120_16_6144", "Gemm_Hipblaslt_3", 0.03)
    # A later start reads the first block's pick, with tuning off, and saves
    # it with the picks of both of its blocks.
    fake = _FakeTunable(enabled=False, results=0)
    _online_tuning(fake, cache, tuned=[[], [later]])
    assert ("read_file", cache, False) in fake.calls
    assert _rows(cache) == [
        "Validator,PT_VERSION,2.9",
        ",".join(map(str, _ONLINE)),
        ",".join(map(str, later)),
    ]


def test_online_tuning_keeps_picks_in_process_without_write(tmp_path):
    cache = str(tmp_path / "env.hipblaslt.csv")
    _online_tuning(_FakeTunable(enabled=False, results=0), cache, write=False)
    assert not os.path.exists(cache)


def test_online_tuning_writes_no_cache_on_error(tmp_path):
    cache = str(tmp_path / "env.hipblaslt.csv")
    with pytest.raises(RuntimeError):
        with (
            _patched_tunable(_FakeTunable(enabled=False, results=0)),
            patch.object(tuning, "_current_validators", lambda: {}),
        ):
            with tuning.hipblaslt_online_tuning_cache(cache, write=True):
                with tuning.hipblaslt_online_tuning():
                    raise RuntimeError("warmup failed")
    assert not os.path.exists(cache)


@pytest.mark.parametrize(
    "rows",
    [
        # Another stack's picks.
        ["Validator,PT_VERSION,2.8", ",".join(map(str, _ONLINE))],
        # A GEMM a committed file lists now.
        ["Validator,PT_VERSION,2.9", ",".join(map(str, _COMMITTED))],
    ],
)
def test_stale_online_cache_is_retuned_and_rewritten(tmp_path, caplog, rows):
    cache = tmp_path / "env.hipblaslt.csv"
    cache.write_text("\n".join(rows) + "\n")
    fake = _FakeTunable(enabled=True, results=0)
    fake.results = [_COMMITTED]
    _online_tuning(fake, str(cache), tuned=[[_ONLINE]])
    assert not any(call[0] == "read_file" for call in fake.calls)
    assert "Ignoring online-tuned BLAS solutions" in caplog.text
    assert _rows(cache) == ["Validator,PT_VERSION,2.9", ",".join(map(str, _ONLINE))]


@pytest.mark.parametrize(
    "hip, env, unified, expected",
    [
        ("7.2", None, None, False),
        ("7.2", "0", None, False),
        ("7.2", "1", None, True),
        (None, "1", None, False),
        # TOKENSPEED_KERNEL_AUTOTUNE=1 turns it on unless its own flag is set.
        ("7.2", None, "1", True),
        ("7.2", "0", "1", False),
        (None, None, "1", False),
    ],
)
def test_autotune_flag(monkeypatch, hip, env, unified, expected):
    for name, value in (
        (hipblaslt.AUTOTUNE_ENV, env),
        ("TOKENSPEED_KERNEL_AUTOTUNE", unified),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    with patch.object(torch.version, "hip", hip):
        assert hipblaslt.hipblaslt_autotune_enabled() is expected


def test_online_tuning_is_noop_off_rocm():
    with (
        patch.object(torch.version, "hip", None),
        patch.object(tuning, "hipblaslt_online_tuning") as online,
        patch.object(tuning, "hipblaslt_online_tuning_cache") as cache,
    ):
        with hipblaslt.hipblaslt_online_tuning_cache("unused.csv", write=True):
            with hipblaslt.hipblaslt_online_tuning():
                pass
    online.assert_not_called()
    cache.assert_not_called()
