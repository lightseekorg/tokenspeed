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
    MIN_ROUNDS,
    _nonmonotone_round_times,
    build_w_table,
    compact_w_table,
    parse_accept_logs,
    unpriced_windows,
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
        "x EAGLE-Harness accept curves: window 16: "
        + _curves(16, 16, 10, 99.0, _AL)
        + "\n"
        "noise\n"
        "x EAGLE-Harness accept curves: window 16: "
        + _curves(16, 16, 100, 30.0, _AL)
        + " | "
        + _curves(16, 8, 50, 24.0, {1: 1.0, 8: 3.5})
        + "\n"
    )
    b.write_text(
        "x EAGLE-Harness accept curves: window 16: "
        + _curves(16, 16, 300, 34.0, {1: 1.0, 8: 4.0})
        + " | bs1 w16 5r\n"
    )
    window, accept = parse_accept_logs([str(a), str(b)])
    assert window == 16
    e = accept[16][16]
    assert e["rounds"] == 400 and e["requests"] == 16 * 400
    assert e["ms"] == pytest.approx((100 * 30.0 + 300 * 34.0) / 400)
    # Requests-weighted: 100 rounds at 3.6, 300 at 4.0.
    assert e["al"][8] == pytest.approx(3.9)
    assert accept[16][8]["al"] == {1: 1.0, 8: 3.5}
    assert accept[1][16] == {"rounds": 5, "ms": 0.0, "requests": 0, "al": {}}
    empty = tmp_path / "empty.log"
    empty.write_text("nothing\n")
    assert parse_accept_logs([str(empty)]) == (None, {})
    assert parse_accept_logs([str(empty), str(b)])[0] == 16


def test_parse_accept_logs_refuses_another_verify_window(tmp_path) -> None:
    a, b = tmp_path / "a.log", tmp_path / "b.log"
    a.write_text(
        "x EAGLE-Harness accept curves: window 16: "
        + _curves(16, 16, 100, 30.0, _AL)
        + "\n"
    )
    # Its last line counts: an earlier window-16 line does not make it one.
    b.write_text(
        "x EAGLE-Harness accept curves: window 16: "
        + _curves(16, 16, 100, 30.0, _AL)
        + "\nx EAGLE-Harness accept curves: window 32: "
        + _curves(16, 32, 100, 40.0, _AL)
        + "\n"
    )
    with pytest.raises(ValueError, match="verify window 32, an earlier log's of 16"):
        parse_accept_logs([str(a), str(b)])
    b.write_text("x EAGLE-Harness accept curves: " + _curves(16, 16, 9, 30.0, _AL))
    with pytest.raises(ValueError, match="log no verify window"):
        parse_accept_logs([str(b)])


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
        # bs16: 4.0 / 30 ms at 16 vs 3.6 / (30 - 5) ms at 8; few rounds still count.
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
    # Bucket middles 512 and 1536 read interval 0, 2560 interval 1 (from 2k).
    assert table == WTable(step=1024, rows=((4, (16, 16, 16)), (16, (8, 8, 8))))
    assert set(report[16][0]) == {8, 16}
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
    # Its own well-measured time at a width replaces the reference's.
    accept[16][8]["rounds"] = 100
    accept[16][8]["ms"] = 40.0
    table, report = build_w_table(
        data, accept, verify_num=16, full_window=(), step=1024
    )
    # Width 8's own 3.6 / 40 ms loses to width 16's 4.0 / 30 and 4.0 / 37 ms.
    assert report[16][0][8][1] == 40.0
    assert table.rows[1] == (16, (16, 16, 16))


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
    # Window 32: width 24 was timed on the 32-row graph the w32 verify replays.
    data = {16: _cost([{1: 15.0, 4: 15.0, 8: 21.0, 16: 23.0, 24: 33.0}])}
    al = {**_AL, 24: 4.2, 32: 4.3}
    accept = {16: {32: {"rounds": 100, "ms": 40.0, "requests": 1600, "al": al}}}
    table, report = build_w_table(
        data, accept, verify_num=32, full_window=(), step=1024
    )
    # Width 16: 4.0 / (40 - 10) ms beats 3.6 / 28 at 8 and 4.3 / 40 at 32.
    assert table.rows == ((16, (16, 16)),)
    assert set(report[16][0]) == {8, 16, 32}
    assert report[16][0][32][1] == 40.0
    assert report[16][0][16][1] == 30.0
    # Cost data up to a rung (16): the w32 verify's graph is not measured, so
    # the batch is not scored, and caps nothing.
    data = {16: _cost([{1: 15.0, 4: 15.0, 8: 21.0, 16: 23.0}])}
    assert unpriced_windows(data, 32, ()) == {16: 16}
    assert unpriced_windows(data, 32, {16}) == {} == unpriced_windows(data, 8, ())
    with pytest.raises(ValueError):
        build_w_table(data, accept, verify_num=32, full_window=(), step=1024)
    data[4] = _cost([{1: 10.0, 8: 10.5, 16: 11.0, 32: 12.0}])
    accept[4] = accept[16]
    table, report = build_w_table(
        data, accept, verify_num=32, full_window=(), step=1024
    )
    assert set(report) == {4} and table.rows[1] == (16, (32, 32))


def test_build_scores_the_graph_widths_only() -> None:
    # Width 1 ran on the 8-row graph per request, which a cap of 8 replays.
    data = {4: _cost([{1: 10.0, 8: 20.0, 16: 30.0}])}
    accept = {4: {16: {"rounds": 100, "ms": 40.0, "requests": 400, "al": _AL}}}
    table, report = build_w_table(data, accept, verify_num=16, full_window=())
    # 3.6 / (40 + 20 - 30) ms at 8 beats 4.0 / 40 ms at 16.
    assert set(report[4][0]) == {8, 16}
    assert report[4][0][8][:2] == (3.6, 30.0)
    assert table.rows == ((4, (8, 8)),)


def test_build_interpolates_a_window_below_the_widest_measured_width() -> None:
    # Window 12: widths 16 and 32 ran wider; the 12-row graph interpolates 22 ms.
    data = {16: _cost([{1: 15.0, 4: 15.0, 8: 21.0, 16: 23.0, 32: 40.0}])}
    al = {1: 1.0, 2: 1.7, 4: 2.6, 8: 3.6, 12: 3.8}
    accept = {16: {12: {"rounds": 100, "ms": 31.0, "requests": 1600, "al": al}}}
    table, report = build_w_table(data, accept, verify_num=12, full_window=())
    # 3.8 / 31 ms at 12 beats 3.6 / (31 + 21 - 22) ms at 8.
    assert set(report[16][0]) == {8, 12}
    assert report[16][0][12][1] == 31.0 and report[16][0][8][1] == 30.0
    assert table.rows == ((16, (12, 12)),)


def test_build_costs_a_full_window_batchs_verifies_at_the_full_window() -> None:
    # bs16 measured at the full window: every width was timed at 32 rows.
    data = {16: _cost([{1: 30.0, 4: 30.0, 8: 30.2, 16: 30.4}])}
    al = {**_AL, 32: 4.2}
    accept = {16: {32: {"rounds": 100, "ms": 40.0, "requests": 1600, "al": al}}}
    # As graphs, width 16's 16-row graph is not the w32 verify's.
    with pytest.raises(ValueError):
        build_w_table(data, accept, verify_num=32, full_window=(), step=1024)
    table, report = build_w_table(
        data, accept, verify_num=32, step=1024, full_window={16}
    )
    # Only the full window scores, however the narrower timings jitter.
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


def test_nonmonotone_round_times_lists_times_above_a_larger_batch_size() -> None:
    def logged(ms: float, rounds: int = 100) -> dict:
        return {"rounds": rounds, "ms": ms, "requests": 0, "al": {}}

    # bs192 w8 above bs256's; w16 within the 10% slack; bs256 w4 has too few rounds.
    accept = {
        128: {8: logged(100.0), 16: logged(140.0)},
        192: {8: logged(253.0), 4: logged(120.0), 16: logged(300.0)},
        256: {8: logged(191.0), 4: logged(100.0, rounds=5), 16: logged(280.0)},
    }
    assert _nonmonotone_round_times(accept, MIN_ROUNDS) == [
        "bs192 w8 253.00ms > bs256's 191.00ms"
    ]
    assert _nonmonotone_round_times(accept, 5) == [
        "bs192 w4 120.00ms > bs256's 100.00ms",
        "bs192 w8 253.00ms > bs256's 191.00ms",
    ]
    # The smallest of the larger batch sizes' times bounds a time.
    accept[160] = {8: logged(150.0)}
    accept[224] = {8: logged(240.0)}
    assert _nonmonotone_round_times(accept, MIN_ROUNDS) == [
        "bs192 w8 253.00ms > bs256's 191.00ms",
        "bs224 w8 240.00ms > bs256's 191.00ms",
    ]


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
        "x EAGLE-Harness accept curves: window 16: "
        + _curves(1, 16, 100, 12.0, _AL)
        + " | "
        + _curves(16, 16, 100, 30.0, _AL)
        + "\n"
    )
    run = tmp_path / "run"
    for bs in data:
        write_full_window(str(run / "cost" / f"bs_{bs}"), False)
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
    assert resolve_verify_caps((), 16, 1, "", str(run)) == VerifyCaps(table, "run_dir")
    assert "bs16" in capsys.readouterr().out
    # -: stdout only.
    (run / run_dir_w_table(16)).unlink()
    offline_w.main(
        ["build", "--run-dir", str(run), "--accept-log", str(log), "--out", "-"]
    )
    assert not (run / run_dir_w_table(16)).exists()
    assert '"caps": {"16": [8]}' in capsys.readouterr().out
    none = tmp_path / "none.log"
    none.write_text("no curves\n")
    with pytest.raises(SystemExit, match="no EAGLE-Harness accept curves"):
        offline_w.main(["build", "--run-dir", str(run), "--accept-log", str(none)])
    # Cost data timed at another verify window prices none of these curves.
    (run / "config").mkdir()
    (run / "config" / "measure_config.json").write_text('{"num_draft_tokens": 32}')
    with pytest.raises(SystemExit, match="--num-draft-tokens 32, not 16"):
        offline_w.main(["build", "--run-dir", str(run), "--accept-log", str(log)])


def test_build_cli_follows_the_cost_datas_full_window_record(
    tmp_path, monkeypatch
) -> None:
    flat = {1: 15.0, 4: 15.0, 8: 18.0, 16: 23.0}
    data = {1: _cost([{1: 9.0, 8: 9.0, 16: 9.5}]), 16: _cost([flat])}
    monkeypatch.setattr(offline_w, "load_cost_data", lambda path: data)
    log = tmp_path / "acc_c16.log"
    log.write_text(
        "x EAGLE-Harness accept curves: window 16: "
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

    write_full_window(str(run / "cost" / "bs_1"), False)
    # The engine verified bs16 at the full window: it caps nothing.
    write_full_window(str(run / "cost" / "bs_16"), True)
    written = build()
    assert written["caps"] == {"1": [16]}
    assert written["meta"]["full_window_batch_sizes"] == [16]
    write_full_window(str(run / "cost" / "bs_16"), False)
    assert build()["caps"] == {"16": [8]}
    assert build()["meta"]["full_window_batch_sizes"] == []
    # No record: cost data from before it timed the full window alone.
    (run / "cost" / "bs_16" / FULL_WINDOW_RECORD).unlink()
    written = build()
    assert written["caps"] == {"1": [16]}
    assert written["meta"]["full_window_batch_sizes"] == [16]


def test_build_cli_keeps_an_unscored_full_window_row(tmp_path, monkeypatch) -> None:
    # 96 verified the full window, which its curve does not reach; its row still
    # caps nothing, not reading 64's cap of 8.
    data = {bs: _cost([{1: 5.0, 8: 10.0, 16: 12.0}]) for bs in (64, 96)}
    monkeypatch.setattr(offline_w, "load_cost_data", lambda path: data)
    log = tmp_path / "acc.log"
    log.write_text(
        "x EAGLE-Harness accept curves: window 16: "
        + _curves(64, 8, 100, 30.0, {1: 1.0, 8: 3.0, 16: 3.1})
        + " | "
        + _curves(96, 8, 100, 30.0, {1: 1.0, 8: 3.0})
        + "\n"
    )
    run = tmp_path / "run"
    for bs in (64, 96):
        write_full_window(str(run / "cost" / f"bs_{bs}"), bs == 96)
    offline_w.main(["build", "--run-dir", str(run), "--accept-log", str(log)])
    written = json.loads((run / run_dir_w_table(16)).read_text())
    assert written["meta"]["full_window_batch_sizes"] == [96]
    assert written["caps"] == {"64": [8], "96": [16]}
    table = WTable.from_json(written)
    assert table.cap(64, 0, 16) == 8 and table.cap(96, 0, 16) == 16


def test_build_cli_caps_nothing_where_the_cost_sweep_misses_the_window(
    tmp_path, monkeypatch, capsys
) -> None:
    # Window 12 logs; bs16's cost sweep stops at 8, the widest graph under 12, so
    # no cost prices the w12 verify: scored, bs16 would cap at 8 (its only
    # candidate) though its logs favor 12.
    data = {
        4: _cost([{1: 9.0, 8: 10.0, 16: 14.0}]),
        16: _cost([{1: 15.0, 2: 15.0, 4: 15.0, 8: 18.0}]),
    }
    monkeypatch.setattr(offline_w, "load_cost_data", lambda path: data)
    log = tmp_path / "acc_w12.log"
    log.write_text(
        "x EAGLE-Harness accept curves: window 12: "
        + _curves(4, 12, 100, 15.0, {1: 1.0, 8: 3.0, 12: 3.2})
        + " | "
        + _curves(16, 12, 100, 20.0, {1: 1.0, 8: 3.0, 12: 5.0})
        + " | "
        + _curves(16, 8, 100, 19.0, {1: 1.0, 8: 3.0})
        + "\n"
    )
    run = tmp_path / "run"
    for bs in data:
        write_full_window(str(run / "cost" / f"bs_{bs}"), False)
    offline_w.main(["build", "--run-dir", str(run), "--accept-log", str(log)])
    written = json.loads((run / run_dir_w_table(12)).read_text())
    # bs4: 3.0 / (15 + 10 - 12) ms at 8 beats 3.2 / 15 ms at 12.
    assert written["caps"] == {"4": [8], "16": [12]}
    assert written["meta"]["unpriced_window_batch_sizes"] == [16]
    err = capsys.readouterr().err
    assert "bs16's cost data times verify widths up to 8" in err and "bs4" not in err


def test_the_builder_loads_no_device_kernels() -> None:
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
