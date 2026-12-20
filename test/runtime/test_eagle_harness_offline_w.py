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


"""EAGLE-Harness offline verify width table builder: acceptance log
parsing, the per (batch size, context bucket) widths, compaction and the
build CLI (host only)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter.eagle_harness import (  # noqa: E402
    offline_w,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (  # noqa: E402
    BatchCost,
    IntervalCost,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.offline_w import (  # noqa: E402
    build_w_table,
    compact_w_table,
    parse_accept_logs,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.verify_caps import (  # noqa: E402
    VerifyCaps,
    WTable,
    parse_w_table,
    resolve_verify_caps,
    run_dir_w_table,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.verify_graphs import (  # noqa: E402
    FULL_WINDOW_RECORD,
    write_full_window,
)


def _cost(ms_per_width: list[dict[int, float]], step: int = 1024) -> BatchCost:
    """Cost data with one interval per ``ms_per_width`` entry (its target
    verify ms per width)."""
    intervals = []
    for ms in ms_per_width:
        widths = sorted(ms)
        target = IntervalCost(
            value=[1000 * ms[w] for w in widths],
            ratio=[ms[w] / ms[widths[0]] for w in widths],
            index=[w - 1 for w in widths],
        )
        intervals.append((target, IntervalCost(value=[100.0], ratio=[1.0], index=[0])))
    return BatchCost(
        intervals=intervals,
        cache_length_step=step,
        model_ratio=[1.0] * len(intervals),
    )


def _curves(bs: int, width: int, rounds: int, ms: float, al: dict[int, float]) -> str:
    points = " ".join(f"{w}:{a:.3f}/{a:.1f}" for w, a in al.items())
    return f"bs{bs} w{width} {rounds}r {ms:.2f}ms {bs * rounds}q [{points}]"


_AL = {1: 1.0, 2: 1.7, 4: 2.6, 8: 3.6, 16: 4.0}


def test_parse_accept_logs_reads_each_logs_last_line(tmp_path) -> None:
    a, b = tmp_path / "a.log", tmp_path / "b.log"
    a.write_text(
        "x EAGLE-Harness accept curves: " + _curves(16, 16, 10, 99.0, _AL) + "\n"
        "noise\n"
        "x EAGLE-Harness accept curves: "
        + _curves(16, 16, 100, 30.0, _AL)
        + " | "
        + _curves(16, 8, 50, 24.0, {1: 1.0, 8: 3.5})
        + "\n"
    )
    b.write_text(
        "x EAGLE-Harness accept curves: "
        + _curves(16, 16, 300, 34.0, {1: 1.0, 8: 4.0})
        + " | bs1 w16 5r\n"
    )
    accept = parse_accept_logs([str(a), str(b)])
    e = accept[16][16]
    assert e["rounds"] == 400 and e["requests"] == 16 * 400
    assert e["ms"] == pytest.approx((100 * 30.0 + 300 * 34.0) / 400)
    # Requests-weighted: 100 rounds at 3.6, 300 at 4.0.
    assert e["al"][8] == pytest.approx(3.9)
    assert accept[16][8]["al"] == {1: 1.0, 8: 3.5}
    assert accept[1][16] == {"rounds": 5, "ms": 0.0, "requests": 0, "al": {}}
    empty = tmp_path / "empty.log"
    empty.write_text("nothing\n")
    assert parse_accept_logs([str(empty)]) == {}


def test_build_takes_the_most_tokens_per_round_time() -> None:
    # Widths 1, 4, 8, 16; a second interval 2 ms dearer at 16 only.
    flat = {1: 15.0, 4: 15.0, 8: 18.0, 16: 23.0}
    data = {
        4: _cost([{1: 10.0, 4: 10.0, 8: 10.5, 16: 11.0}]),
        16: _cost([flat, {**flat, 16: 30.0}], step=1024),
    }
    accept = {
        # bs4: w16 well measured, cheap: 4.0 / 20 ms beats 3.6 / 19.5 ms.
        4: {16: {"rounds": 100, "ms": 20.0, "requests": 400, "al": _AL}},
        # bs16 at width 16: 4.0 / 30 ms vs 3.6 / (30 - 5) ms at width 8
        # (from width 16's time); a curve without enough rounds still counts.
        16: {
            16: {"rounds": 100, "ms": 30.0, "requests": 1600, "al": _AL},
            8: {"rounds": 5, "ms": 1.0, "requests": 80, "al": {8: 3.0}},
        },
        # No cost data: no row.
        32: {16: {"rounds": 100, "ms": 30.0, "requests": 3200, "al": _AL}},
    }
    table, report = build_w_table(
        data, accept, verify_num=16, full_window=(), step=1024
    )
    # The cost data's last interval (1) starts at 2k: buckets [0, 1k),
    # [1k, 2k), [2k, 3k); begin_round puts the middles 512, 1536 in interval
    # 0 and 2560 in interval 1.
    assert table == WTable(step=1024, rows=((4, (16, 16, 16)), (16, (8, 8, 8))))
    assert set(report[16][0]) == {4, 8, 16}
    a, ms, tps = report[16][0][8]
    assert (a, ms) == (3.6, 25.0) and tps == pytest.approx(1000 * 3.6 * 16 / 25.0, 0.01)
    # Interval 1, where width 16 is 7 ms dearer.
    assert report[16][2][16][1] == 37.0
    # Buckets past the cost data: middles 3584, 4608 read interval 1 too.
    table, _ = build_w_table(
        data, accept, verify_num=16, full_window=(), step=1024, max_context=4096
    )
    assert table.rows[1] == (16, (8, 8, 8, 8, 8))
    # A narrower window: no wider candidates.
    table, _ = build_w_table(data, accept, verify_num=8, full_window=(), step=1024)
    assert table.rows == ((4, (8, 8, 8)), (16, (8, 8, 8)))
    # Its own well-measured time at a width beats the reference's.
    accept[16][8]["rounds"] = 100
    accept[16][8]["ms"] = 40.0
    table, _ = build_w_table(data, accept, verify_num=16, full_window=(), step=1024)
    # In interval 1 width 4's 2.6 / 22 ms beats width 16's 4.0 / 37 ms.
    assert table.rows[1] == (16, (16, 16, 4))


def test_build_scores_the_cost_datas_last_interval_by_default() -> None:
    # Width 8 is 12 ms dearer in the last interval (contexts 2k+) only.
    flat = {1: 15.0, 4: 15.0, 8: 18.0, 16: 23.0}
    data = {16: _cost([flat, {**flat, 8: 30.0}])}
    accept = {16: {16: {"rounds": 100, "ms": 30.0, "requests": 1600, "al": _AL}}}
    table, _ = build_w_table(data, accept, verify_num=16, full_window=(), step=1024)
    # 3.6 / 25 ms at width 8 until 2k, then 4.0 / 30 ms at 16 beats 3.6 / 37.
    assert table.rows == ((16, (8, 8, 16)),)
    for cached, cap in ((0, 8), (2047, 8), (2048, 16), (100_000, 16)):
        assert compact_w_table(table, 16).cap(16, cached, 16) == cap


def test_build_costs_a_verify_past_the_widest_measured_width() -> None:
    # Window 32 (graphs 4, 8, 16, 32): measure_run timed width 24 on the
    # 32-row graph, which the full-window verify logged at w32 replays.
    data = {16: _cost([{1: 15.0, 4: 15.0, 8: 21.0, 16: 23.0, 24: 33.0}])}
    al = {**_AL, 24: 4.2, 32: 4.3}
    accept = {16: {32: {"rounds": 100, "ms": 40.0, "requests": 1600, "al": al}}}
    table, report = build_w_table(
        data, accept, verify_num=32, full_window=(), step=1024
    )
    # Width 16: 4.0 / (40 - 10) ms beats 2.6 / 22 ms at 4, 3.6 / 28 at 8
    # and 4.3 / 40 ms at 32. Width 24 is no graph: a cap of 24 forwards the
    # 32-row graph.
    assert table.rows == ((16, (16, 16)),)
    assert set(report[16][0]) == {4, 8, 16, 32}
    assert report[16][0][32][1] == 40.0
    assert report[16][0][16][1] == 30.0
    # Cost data up to a rung (16): the w32 verify's graph is not measured.
    data = {16: _cost([{1: 15.0, 4: 15.0, 8: 21.0, 16: 23.0}])}
    with pytest.raises(ValueError):
        build_w_table(data, accept, verify_num=32, full_window=(), step=1024)


def test_build_scores_the_4_row_graph_width_1_timed() -> None:
    # High intensity at 4 requests measures widths 1, 8 and 16: width 1 ran
    # on the batch's 4-row graph, which a cap of 4 replays.
    data = {4: _cost([{1: 10.0, 8: 20.0, 16: 30.0}])}
    accept = {4: {16: {"rounds": 100, "ms": 40.0, "requests": 400, "al": _AL}}}
    table, report = build_w_table(data, accept, verify_num=16, full_window=())
    # 2.6 / (40 + 10 - 30) ms at 4 beats 3.6 / 30 ms at 8 and 4.0 / 40 at 16.
    assert set(report[4][0]) == {4, 8, 16}
    assert report[4][0][4][:2] == (2.6, 20.0)
    assert table.rows == ((4, (4, 4)),)
    # Curves only through 4 still make the row.
    accept = {
        4: {4: {"rounds": 100, "ms": 20.0, "requests": 400, "al": {1: 1.0, 4: 2.6}}}
    }
    table, _ = build_w_table(data, accept, verify_num=16, full_window=())
    assert table.rows == ((4, (4, 4)),)
    # One request: width 1 ran on the 8-row graph, which width 8 measured.
    data = {1: _cost([{1: 10.0, 8: 10.5, 16: 11.0}])}
    accept = {1: {16: {"rounds": 100, "ms": 20.0, "requests": 100, "al": _AL}}}
    _, report = build_w_table(data, accept, verify_num=16, full_window=())
    assert set(report[1][0]) == {8, 16}


def test_build_interpolates_a_window_below_the_widest_measured_width() -> None:
    # Cost data to 32, served at window 12 (graphs 4, 8, 12): widths 16 and
    # 32 ran on wider graphs than the 12-row one, which interpolates 22 ms.
    data = {16: _cost([{1: 15.0, 4: 15.0, 8: 21.0, 16: 23.0, 32: 40.0}])}
    al = {1: 1.0, 2: 1.7, 4: 2.6, 8: 3.6, 12: 3.8}
    accept = {16: {12: {"rounds": 100, "ms": 31.0, "requests": 1600, "al": al}}}
    table, report = build_w_table(data, accept, verify_num=12, full_window=())
    # 3.8 / 31 ms at 12 beats 3.6 / (31 + 21 - 22) ms at 8 and 2.6 / 24 at 4.
    assert set(report[16][0]) == {4, 8, 12}
    assert report[16][0][12][1] == 31.0 and report[16][0][8][1] == 30.0
    assert table.rows == ((16, (12, 12)),)


def test_build_costs_an_eager_batchs_verifies_at_the_full_window() -> None:
    # Window 32, bs16 past the CUDA graph sizes (8; the cost data's
    # full-window record): measure_run timed every width eagerly, at 32 rows;
    # serving logged the full window (w32).
    data = {16: _cost([{1: 30.0, 4: 30.0, 8: 30.2, 16: 30.4}])}
    al = {**_AL, 32: 4.2}
    accept = {16: {32: {"rounds": 100, "ms": 40.0, "requests": 1600, "al": al}}}
    # As graphs, width 16's 16-row graph is not the w32 verify's.
    with pytest.raises(ValueError):
        build_w_table(data, accept, verify_num=32, full_window=(), step=1024)
    table, report = build_w_table(
        data, accept, verify_num=32, step=1024, full_window={16}
    )
    # Every width forwards the same 32 rows: only the full window scores,
    # however the timings of the narrower widths jitter.
    assert table.rows == ((16, (32, 32)),)
    assert set(report[16][0]) == {32} and report[16][0][32][1] == 40.0
    data = {16: _cost([{1: 30.0, 4: 30.0, 8: 20.0, 16: 30.4}])}
    table, _ = build_w_table(data, accept, verify_num=32, step=1024, full_window={16})
    assert table.rows == ((16, (32, 32)),)


def test_build_needs_a_well_measured_curve() -> None:
    data = {4: _cost([{1: 10.0, 8: 11.0}])}
    accept = {4: {8: {"rounds": 5, "ms": 20.0, "requests": 20, "al": _AL}}}
    with pytest.raises(ValueError):
        build_w_table(data, accept, verify_num=8, full_window=())
    assert build_w_table(data, accept, verify_num=8, full_window=(), min_rounds=5)[
        0
    ].rows == ((4, (8, 8)),)


def test_compact_drops_what_reads_the_same() -> None:
    table = WTable(
        step=1024,
        rows=(
            (1, (16, 16)),
            (2, (16, 16)),
            (8, (32, 32)),  # past the window: 16
            (16, (8, 16, 16)),
            (24, (8, 16)),
            (32, (8, 8, 8)),
        ),
    )
    compact = compact_w_table(table, 16)
    assert compact == WTable(step=1024, rows=((16, (8, 16)), (32, (8,))))
    for bs in (1, 8, 16, 23, 24, 31, 32, 256):
        for cached in (0, 1023, 1024, 3000, 100_000):
            assert compact.cap(bs, cached, 16) == table.cap(bs, cached, 16)
    uncapped = compact_w_table(WTable(step=512, rows=((4, (16,)),)), 16)
    assert uncapped == WTable(step=512, rows=((4, (16,)),))


def test_build_cli_writes_the_run_dirs_table(tmp_path, monkeypatch, capsys) -> None:
    flat = {1: 15.0, 4: 15.0, 8: 18.0, 16: 23.0}
    data = {1: _cost([{1: 9.0, 8: 9.0, 16: 9.5}]), 16: _cost([flat])}
    loaded = []

    def load(path):
        loaded.append(path)
        return data

    monkeypatch.setattr(offline_w, "load_cost_data", load)
    log = tmp_path / "acc_c16.log"
    log.write_text(
        "x EAGLE-Harness accept curves: "
        + _curves(1, 16, 100, 12.0, _AL)
        + " | "
        + _curves(16, 16, 100, 30.0, _AL)
        + "\n"
    )
    run = tmp_path / "run"
    run.mkdir()
    offline_w.main(["build", "--run-dir", str(run), "--accept-log", str(log)])
    assert loaded == [os.path.join(str(run), "cost")]
    written = json.loads((run / run_dir_w_table(16)).read_text())
    assert written["step"] == 1024 and written["caps"] == {"16": [8]}
    assert written["window"] == 16
    assert written["meta"]["accept_logs"] == ["acc_c16.log"]
    assert written["meta"]["verify_num"] == 16
    assert written["meta"]["full_window_batch_sizes"] == []
    # The served table reads the same file.
    table = parse_w_table(str(run / run_dir_w_table(16)))
    assert table == WTable(step=1024, rows=((16, (8,)),), window=16)
    for name in ("W_TABLE", "ACCEPT_STATS"):
        monkeypatch.delenv(f"TOKENSPEED_EAGLE_HARNESS_{name}", raising=False)
    assert resolve_verify_caps((), 16, "", str(run)) == VerifyCaps(table, "run_dir")
    assert "bs16" in capsys.readouterr().out
    # -: stdout only.
    (run / run_dir_w_table(16)).unlink()
    offline_w.main(
        ["build", "--run-dir", str(run), "--accept-log", str(log), "--out", "-"]
    )
    assert not (run / run_dir_w_table(16)).exists()
    assert '"caps": {"16": [8]}' in capsys.readouterr().out


def test_build_cli_follows_the_cost_datas_full_window_record(
    tmp_path, monkeypatch
) -> None:
    flat = {1: 15.0, 4: 15.0, 8: 18.0, 16: 23.0}
    data = {1: _cost([{1: 9.0, 8: 9.0, 16: 9.5}]), 16: _cost([flat])}
    monkeypatch.setattr(offline_w, "load_cost_data", lambda path: data)
    log = tmp_path / "acc_c16.log"
    log.write_text(
        "x EAGLE-Harness accept curves: "
        + _curves(1, 16, 100, 12.0, _AL)
        + " | "
        + _curves(16, 16, 100, 30.0, _AL)
        + "\n"
    )
    run = tmp_path / "run"

    def build(*extra: str) -> dict:
        offline_w.main(
            ["build", "--run-dir", str(run), "--accept-log", str(log), *extra]
        )
        return json.loads((run / run_dir_w_table(16)).read_text())

    # measure_run's engine verified bs16 eagerly (say a capture size of 8):
    # every width forwards the full window, so it caps nothing.
    write_full_window(str(run / "cost" / "bs_16"), True)
    written = build()
    assert written["caps"] == {"1": [16]}
    assert written["meta"]["full_window_batch_sizes"] == [16]
    # A batch measured at the full window has no narrower costs: a server
    # capturing it (--max-graph-bs) does not make it a graphed batch.
    written = build("--max-graph-bs", "16")
    assert written["caps"] == {"1": [16]}
    assert written["meta"]["full_window_batch_sizes"] == [16]
    write_full_window(str(run / "cost" / "bs_16"), False)
    assert build()["caps"] == {"16": [8]}
    # --max-graph-bs: a server capturing fewer batch sizes verifies bs16
    # eagerly; without a record (older cost data) it replaces the default 80.
    written = build("--max-graph-bs", "8")
    assert written["caps"] == {"1": [16]}
    assert written["meta"]["full_window_batch_sizes"] == [16]
    (run / "cost" / "bs_16" / FULL_WINDOW_RECORD).unlink()
    assert build()["caps"] == {"16": [8]}
    assert build("--max-graph-bs", "8")["caps"] == {"1": [16]}


def test_the_builder_loads_no_device_kernels() -> None:
    """offline_w runs on hosts without an accelerator: importing it must not
    load tokenspeed_kernel's platform or ops (they need a device)."""
    probe = (
        "import sys\n"
        "import tokenspeed.runtime.execution.drafter.eagle_harness.offline_w\n"
        "print(sorted(m for m in sys.modules if m == 'tokenspeed_kernel.platform'"
        " or m.startswith('tokenspeed_kernel.ops')))\n"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        check=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        text=True,
    ).stdout
    assert loaded.strip() == "[]"
