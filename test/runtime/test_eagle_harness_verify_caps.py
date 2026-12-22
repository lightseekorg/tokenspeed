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

"""EAGLE-Harness default verify caps: verify width tables (parsing,
lookup, per cost interval), the measured and run directory tables, the
automatic fallback and the environment's override (host only)."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter.eagle_harness.verify_caps import (  # noqa: E402
    MEASURED_W_TABLES,
    RUN_DIR_W_TABLE,
    VerifyCaps,
    WTable,
    gpu_arch,
    parse_w_table,
    resolve_verify_caps,
    run_dir_w_table,
    target_key,
    w_table_caps,
)

QWEN = ("qwen3_5_text", 5120, 64)
_ENV = ("TOKENSPEED_EAGLE_HARNESS_W_TABLE", "TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS")
_TABLE = '{"step": 1024, "caps": {"16": [8, 16], "4": [16, 4]}}'


@pytest.fixture(autouse=True)
def _no_env(monkeypatch) -> None:
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)


def test_w_table_parses_inline_and_file(tmp_path) -> None:
    assert parse_w_table("") is None
    assert parse_w_table("  ") is None
    table = parse_w_table(_TABLE)
    assert table == WTable(step=1024, rows=((4, (16, 4)), (16, (8, 16))))
    assert WTable.from_json(table.to_json()) == table
    path = tmp_path / "w.json"
    path.write_text('{"step": 512, "caps": {"4": [4]}, "meta": {"by": "test"}}')
    assert parse_w_table(str(path)) == WTable(step=512, rows=((4, (4,)),))
    with pytest.raises(OSError):
        parse_w_table(str(tmp_path / "missing.json"))


@pytest.mark.parametrize(
    "bad",
    [
        "{",  # not JSON
        '{"step": 64, "caps": [[1, 8]]}',
        '{"caps": {"1": [8]}}',  # no step
        '{"step": 0, "caps": {"1": [8]}}',
        '{"step": 1.5, "caps": {"1": [8]}}',
        '{"step": 64, "caps": {}}',
        '{"step": 64, "caps": {"0": [8]}}',
        '{"step": 64, "caps": {"x": [8]}}',
        '{"step": 64, "caps": {"1": []}}',
        '{"step": 64, "caps": {"1": [-1]}}',
        '{"step": 64, "caps": {"1": [true]}}',
        '{"step": 64, "caps": {"1": 8}}',
        '{"step": 64, "caps": {"1": [8]}, "stpe": 1}',  # an unknown key
        '{"step": 64, "caps": {"1": [8]}, "capture_size": 0}',
        '{"step": 64, "caps": {"1": [8]}, "capture_size": "80"}',
    ],
)
def test_w_table_rejects_malformed(bad) -> None:
    with pytest.raises(ValueError):
        parse_w_table(bad)


def test_w_table_reads_the_nearest_lower_batch_and_last_bucket() -> None:
    table = parse_w_table(_TABLE)
    # Below the first batch size: no cap.
    assert table.widths(3) is None and table.cap(3, 0, 16) == 16
    assert table.widths(4) == (16, 4) and table.widths(15) == (16, 4)
    assert table.widths(16) == (8, 16) and table.widths(10_000) == (8, 16)
    assert table.cap(8, 1023, 16) == 16
    assert table.cap(8, 1024, 16) == 4
    # Past the table's buckets: its last.
    assert table.cap(8, 100_000, 16) == 4
    assert table.cap(20, 0, 16) == 8 and table.cap(20, 5000, 16) == 16
    # Never past the verify window.
    assert table.cap(20, 5000, 12) == 12


def test_w_table_caps_per_context_bucket() -> None:
    """The device entries are WTable.cap's at each bucket's start: per live
    batch size (row 0: none) and bucket, a shorter row repeating its last."""
    table = parse_w_table('{"step": 64, "caps": {"2": [4, 8, 16], "3": [8]}}')
    caps = w_table_caps(table, 4, 16)
    assert caps == [[16] * 3, [16] * 3, [4, 8, 16], [8] * 3, [8] * 3]
    for bs in range(1, 5):
        for cached_len in (0, 32, 63, 64, 127, 128, 10_000):
            bucket = min(cached_len // table.step, 2)
            assert caps[bs][bucket] == table.cap(bs, cached_len, 16)
    # Never past the verify window.
    assert w_table_caps(table, 2, 8)[2] == [4, 8, 8]


def test_w_table_w0_entries_per_batch_size_and_context() -> None:
    # A bs-only W=0 row (``[0]``: W=0 at every context) still loads.
    old = parse_w_table('{"step": 1024, "caps": {"4": [16, 8], "96": [0], "128": [0]}}')
    assert old.w0_from == 96 and parse_w_table(_TABLE).w0_from == 0
    assert old.w0(96, 0) and old.w0(500, 100_000) and not old.w0(95, 0)
    assert parse_w_table('{"step": 64, "caps": {"1": [0, 0]}}').w0_from == 1
    # W=0 at short contexts alone: W=8 from 3072 tokens.
    table = parse_w_table('{"step": 1024, "caps": {"24": [8], "96": [0, 0, 0, 8]}}')
    assert table.w0_from == 96
    assert table.w0(96, 0) and table.w0(256, 3071)
    assert not table.w0(256, 3072) and not table.w0(256, 100_000)
    assert not table.w0(95, 0) and not table.w0(8, 0)
    assert table.cap(256, 3072, 16) == table.cap(96, 50_000, 16) == 8
    # A drafting round at a W=0 entry reads the nearest lower row's there
    # (no cap below the first).
    assert table.cap(200, 0, 16) == 8 and old.cap(200, 5000, 16) == 8
    assert parse_w_table('{"step": 64, "caps": {"8": [0]}}').cap(8, 0, 16) == 16
    mixed = parse_w_table('{"step": 1024, "caps": {"4": [0, 16], "8": [8, 0]}}')
    assert mixed.w0_from == 4 and mixed.w0(4, 0) and not mixed.w0(8, 0)
    assert mixed.cap(4, 0, 16) == 16 and mixed.cap(8, 5000, 32) == 16
    caps = w_table_caps(old, 100, 16)
    assert caps[3] == [16, 16] and caps[4] == caps[100] == [16, 8]


def test_w_table_w0_rows_a_batch_range_reads() -> None:
    # Row 2 serves 2 and 3, row 4 serves 4 to 15, row 16 every batch above.
    table = parse_w_table('{"step": 1024, "caps": {"2": [0], "4": [8], "16": [8, 0]}}')
    assert not table.w0_between(1, 1)
    assert table.w0_between(1, 2) and table.w0_between(3, 4)
    assert not table.w0_between(4, 15)
    assert table.w0_between(15, 16) and table.w0_between(500, 1000)
    assert not parse_w_table(_TABLE).w0_between(1, 1000)


def test_w_table_w0_priced_on_graphs_a_server_lacks() -> None:
    """A table records the capture size its W=0 rounds were timed at: a
    batch past the server's largest decode graph that reads a W=0 entry
    timed on a graph runs it eagerly."""
    data = {"step": 1024, "caps": {"24": [8], "128": [0, 8], "192": [0]}}
    assert not WTable.from_json(data).w0_priced_past(80, 256)
    table = WTable.from_json({**data, "capture_size": 256})
    assert table.capture_size == 256
    assert WTable.from_json(table.to_json()) == table
    # Graphed to 80: 128 and 192 run eagerly; to 128, 192 alone.
    assert table.w0_priced_past(80, 256) and table.w0_priced_past(128, 256)
    assert not table.w0_priced_past(256, 256)
    # Up to the server's largest batch: 100 requests read no W=0 row.
    assert not table.w0_priced_past(80, 100) and table.w0_priced_past(80, 128)
    # Timed eagerly past 100: 128 and 192 ran eagerly, as they serve.
    built_at_100 = WTable.from_json({**data, "capture_size": 100})
    assert not built_at_100.w0_priced_past(80, 256)
    assert MEASURED_W_TABLES[(*QWEN, 16, "gfx950")].capture_size == 256
    assert MEASURED_W_TABLES[(*QWEN, 32, "gfx950")].capture_size == 80


def test_measured_target_runs_its_table() -> None:
    table = MEASURED_W_TABLES[(*QWEN, 16, "gfx950")]
    caps = [table.cap(bs, 0, 16) for bs in (1, 4, 5, 11, 12, 191)]
    assert caps == [16, 16, 16, 16, 8, 8]
    assert table.cap(6, 2 * 1024 - 1, 16) == 16 and table.cap(6, 2 * 1024, 16) == 8
    assert table.cap(7, 7 * 1024 - 1, 16) == 16 and table.cap(7, 64 * 1024, 16) == 8
    assert table.cap(5, 8 * 1024, 16) == 8 and table.cap(5, 9 * 1024, 16) == 16
    assert table.cap(11, 64 * 1024, 16) == 16 and table.cap(128, 64 * 1024, 16) == 8
    # W=0 from 192 requests below 2k tokens of context.
    assert table.w0_from == 192
    assert table.w0(192, 2 * 1024 - 1) and table.w0(256, 2 * 1024 - 1)
    assert not table.w0(128, 0) and not table.w0(191, 0)
    assert not table.w0(192, 2 * 1024) and not table.w0(256, 2 * 1024)
    assert table.cap(192, 2 * 1024, 16) == table.cap(128, 0, 16) == 8
    assert resolve_verify_caps(QWEN, 16, "gfx950") == VerifyCaps(table, "measured")


def test_measured_h32_table() -> None:
    table = MEASURED_W_TABLES[(*QWEN, 32, "gfx950")]
    caps = [table.cap(bs, 0, 32) for bs in (1, 3, 4, 5, 6, 31, 32, 191)]
    assert caps == [32, 32, 16, 32, 16, 16, 8, 8]
    assert table.window == 32
    # W=0 from 192 requests below 7k tokens of context.
    assert table.w0_from == 192
    assert table.w0(192, 7 * 1024 - 1) and table.w0(256, 0)
    assert not table.w0(192, 7 * 1024) and not table.w0(191, 0) and not table.w0(128, 0)
    assert table.cap(192, 7 * 1024, 32) == 8
    assert resolve_verify_caps(QWEN, 32, "gfx950") == VerifyCaps(table, "measured")


def test_run_dir_table_overrides_the_measured(tmp_path) -> None:
    assert resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path)).source == "measured"
    (tmp_path / RUN_DIR_W_TABLE).write_text(_TABLE)
    want = VerifyCaps(parse_w_table(_TABLE), "run_dir")
    assert resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path)) == want
    # Any target, measured or not.
    assert resolve_verify_caps(("llama", 1, 1), 16, "", str(tmp_path)) == want
    (tmp_path / RUN_DIR_W_TABLE).write_text('{"step": 0}')
    with pytest.raises(ValueError):
        resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path))


def test_run_dir_table_of_the_verify_window(tmp_path) -> None:
    run = str(tmp_path)
    h16 = '{"step": 1024, "caps": {"24": [8]}, "window": 16}'
    h32 = '{"step": 1024, "caps": {"4": [16], "24": [8]}, "window": 32}'
    (tmp_path / run_dir_w_table(16)).write_text(h16)
    (tmp_path / run_dir_w_table(32)).write_text(h32)
    (tmp_path / RUN_DIR_W_TABLE).write_text(_TABLE)
    # Each window its own table, the window-free one for the others.
    assert resolve_verify_caps(QWEN, 16, "gfx950", run).w_table == parse_w_table(h16)
    assert resolve_verify_caps(QWEN, 32, "gfx950", run).w_table == parse_w_table(h32)
    assert resolve_verify_caps(QWEN, 8, "gfx950", run).w_table == parse_w_table(_TABLE)
    assert parse_w_table(h32).window == 32 and parse_w_table(_TABLE).window is None
    assert parse_w_table(h32).to_json()["window"] == 32
    assert "window" not in parse_w_table(_TABLE).to_json()
    # A table names another window: its caps limited to the narrower window.
    (tmp_path / RUN_DIR_W_TABLE).write_text(h32)
    caps = resolve_verify_caps(QWEN, 8, "gfx950", run)
    assert caps.source == "run_dir"
    assert caps.w_table == WTable(1024, ((4, (8,)), (24, (8,))), window=8)


def test_wider_window_table_clamps_to_the_server_window(tmp_path) -> None:
    """A window-32 table on a server limited to window 16 runs with its
    width-32 caps clamped to 16 (and the run directory's table of another
    window after the shipped one of the server's window)."""
    run = str(tmp_path)
    h32 = '{"step": 1024, "caps": {"1": [32, 16], "5": [16], "16": [8]}, "window": 32}'
    (tmp_path / run_dir_w_table(32)).write_text(h32)
    assert resolve_verify_caps(QWEN, 32, "gfx950", run).w_table == parse_w_table(h32)
    # The shipped window-16 table comes before the run directory's window 32.
    want = VerifyCaps(MEASURED_W_TABLES[(*QWEN, 16, "gfx950")], "measured")
    assert resolve_verify_caps(QWEN, 16, "gfx950", run) == want
    # An unshipped target runs the window-32 table, clamped.
    caps = resolve_verify_caps(("llama", 1, 1), 16, "gfx950", run)
    assert caps.source == "run_dir"
    assert caps.w_table == WTable(
        1024, ((1, (16, 16)), (5, (16,)), (16, (8,))), window=16
    )
    # The fitted table keeps its capture size.
    h32_at_80 = h32[:-1] + ', "capture_size": 80}'
    (tmp_path / run_dir_w_table(32)).write_text(h32_at_80)
    caps = resolve_verify_caps(("llama", 1, 1), 16, "gfx950", run)
    assert caps.w_table.capture_size == 80 and caps.w_table.window == 16
    (tmp_path / run_dir_w_table(32)).write_text(h32)
    assert [caps.w_table.cap(bs, 0, 16) for bs in (1, 4, 5, 16)] == [16, 16, 16, 8]
    # The nearest wider window first; then the widest narrower one.
    (tmp_path / run_dir_w_table(64)).write_text('{"step": 1, "caps": {"1": [64]}}')
    (tmp_path / run_dir_w_table(8)).write_text('{"step": 1, "caps": {"1": [4]}}')
    caps = resolve_verify_caps(("llama", 1, 1), 16, "gfx950", run)
    assert caps.w_table.rows[0] == (1, (16, 16))
    caps = resolve_verify_caps(("llama", 1, 1), 128, "gfx950", run)
    assert caps.w_table == WTable(1, ((1, (64,)),), window=128)


def test_narrower_window_table_verifies_at_most_its_window(tmp_path) -> None:
    """A window-16 table on a window-32 server never verifies past 16, also
    below its first batch size."""
    (tmp_path / run_dir_w_table(16)).write_text(
        '{"step": 1024, "caps": {"24": [8]}, "window": 16}'
    )
    caps = resolve_verify_caps(("llama", 1, 1), 32, "gfx950", str(tmp_path))
    assert caps.w_table == WTable(1024, ((1, (16,)), (24, (8,))), window=32)
    assert [caps.w_table.cap(bs, 0, 32) for bs in (1, 23, 24)] == [16, 16, 8]


def test_environment_table_of_another_window_clamps(monkeypatch) -> None:
    monkeypatch.setenv(
        "TOKENSPEED_EAGLE_HARNESS_W_TABLE",
        '{"step": 1, "caps": {"1": [32], "8": [8]}, "window": 32}',
    )
    assert resolve_verify_caps(QWEN, 32, "gfx950").w_table.rows[0] == (1, (32,))
    # The user limits the window to 16: the 32s clamp to 16, no error.
    caps = resolve_verify_caps(QWEN, 16, "gfx950")
    assert caps == VerifyCaps(WTable(1, ((1, (16,)), (8, (8,))), window=16), "env")
    monkeypatch.setenv(
        "TOKENSPEED_EAGLE_HARNESS_W_TABLE",
        '{"step": 1, "caps": {"1": [8]}, "window": 0}',
    )
    with pytest.raises(ValueError):
        resolve_verify_caps(QWEN, 16, "gfx950")


@pytest.mark.parametrize(
    "target, window, arch",
    [
        (("llama", 4096, 32), 16, "gfx950"),
        (QWEN, 8, "gfx950"),  # another verify window
        (QWEN, 16, "gfx942"),  # another GPU
    ],
)
def test_unmeasured_target_runs_no_cap(target, window, arch) -> None:
    assert resolve_verify_caps(target, window, arch) == VerifyCaps(None, "none")


def test_unknown_target_runs_no_cap() -> None:
    assert resolve_verify_caps((), 16, "gfx950") == VerifyCaps(None, "none")


def test_environment_table(monkeypatch, tmp_path) -> None:
    (tmp_path / RUN_DIR_W_TABLE).write_text('{"step": 64, "caps": {"1": [4]}}')
    table = parse_w_table(_TABLE)
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_W_TABLE", _TABLE)
    # The environment's table beats the run directory's and the measured one.
    assert resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path)) == VerifyCaps(
        table, "env"
    )
    # A table file's path.
    path = tmp_path / "other.json"
    path.write_text(_TABLE)
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_W_TABLE", str(path))
    assert resolve_verify_caps(("llama", 1, 1), 16, "") == VerifyCaps(table, "env")
    # W_TABLE="": no table, not even the run directory's or the
    # measured one.
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_W_TABLE", "")
    assert resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path)) == VerifyCaps(
        None, "env"
    )
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_W_TABLE", "{bad")
    with pytest.raises(ValueError):
        resolve_verify_caps(QWEN, 16, "gfx950")


def test_accept_stats_calibration_runs_no_table(monkeypatch, tmp_path) -> None:
    (tmp_path / RUN_DIR_W_TABLE).write_text(_TABLE)
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS", "1")
    # The acceptance curves are measured uncapped: neither the run
    # directory's table nor the measured one.
    want = VerifyCaps(None, "accept_stats")
    assert resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path)) == want
    assert resolve_verify_caps(QWEN, 16, "gfx950") == want
    # A table set in the environment still runs.
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_W_TABLE", _TABLE)
    assert resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path)) == VerifyCaps(
        parse_w_table(_TABLE), "env"
    )
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS", "0")
    monkeypatch.delenv("TOKENSPEED_EAGLE_HARNESS_W_TABLE")
    assert resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path)).source == "run_dir"


def test_target_key_and_arch() -> None:
    config = SimpleNamespace(
        model_type="qwen3_5_text", hidden_size=5120, num_hidden_layers=64
    )
    assert target_key(config) == QWEN
    assert target_key(SimpleNamespace()) == ("", 0, 0)
    assert gpu_arch("cpu") == ""
