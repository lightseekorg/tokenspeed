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

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter.eagle_harness import (  # noqa: E402
    accept_stats,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.accept_stats import (  # noqa: E402
    AcceptStats,
    booked_batch_sizes,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (  # noqa: E402
    BatchCost,
    IntervalCost,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.offline_w import (  # noqa: E402
    MIN_ROUNDS,
    build_w_table,
    parse_accept_logs,
)


def _stats() -> AcceptStats:
    return AcceptStats(8, [0, 1, 2, 4, 4], 4, torch.device("cpu"))


def test_counterfactual_curve():
    stats = _stats()
    # A settled round before, at the same width.
    stats.open_round(2, extends=False)
    stats.verify_width(8)
    stats.open_round(2, extends=False)
    stats.verify_width(8)
    # Request 0 accepts slots 0, 2, 5; request 1 slots 0, 1 (flat indices b * 8 + slot).
    stats.path[:2] = torch.tensor(
        [[0, 2, 5, -1, -1, -1, -1, -1], [8, 9, -1, -1, -1, -1, -1, -1]],
        dtype=torch.int32,
    )
    ranked = torch.arange(1, 9, dtype=torch.float32)
    stats.accepted(2, 0, ranked, torch.zeros(1, dtype=torch.int32))
    # Booked into the sums allocated with the drafter: nothing allocates here.
    assert stats._sums[(2, 8)].data_ptr() == stats._all_sums[1, 7].data_ptr()
    stats.open_round(2, extends=False)
    text = stats.summary()
    assert text.startswith("window 8: bs2 w8 1r")
    # Width 1: 1 + 1, width 2: 1 + 2, width 4: 2 + 2, width 8: 3 + 2 (per request / 2).
    assert "2q [1:1.000/1.000 2:1.500/2.000 4:2.000/4.000 8:2.500/8.000]" in text


def test_curve_counts_what_stopped_requests_commit():
    stats = _stats()
    stats.open_round(3, extends=False)
    stats.verify_width(8)
    # Each request's path holds slots 0-3, but one commits 1 token (its budget),
    # one 2 (an EOS) and one none (finished).
    slots = torch.tensor([0, 1, 2, 3, -1, -1, -1, -1], dtype=torch.int32)
    stats.path[:3] = torch.where(slots >= 0, slots + 8 * torch.arange(3)[:, None], -1)
    stats.lengths[:3] = torch.tensor([1, 2, 0], dtype=torch.int32)
    ranked = torch.arange(1, 9, dtype=torch.float32)
    stats.accepted(3, 0, ranked, torch.zeros(1, dtype=torch.int32))
    # Width 1: 1 + 1 + 0, then 1 + 2 + 0 from width 2 on (per request / 3).
    assert stats.summary().endswith(
        "3q [1:0.667/1.000 2:1.000/2.000 4:1.000/4.000 8:1.000/8.000]"
    )


def test_skips_unclean_rounds():
    stats = _stats()
    flat = torch.zeros(1, dtype=torch.int32)
    ranked = torch.ones(8)
    stats.verify_width(4)
    stats.accepted(2, 0, ranked, flat)
    stats.open_round(2, extends=True)
    stats.verify_width(4)
    stats.accepted(2, 0, ranked, flat)
    stats.open_round(3, extends=False)
    # The open consumed the width: nothing books.
    stats.accepted(3, 0, ranked, torch.ones(1, dtype=torch.int32))
    assert stats.summary() == "window 8: "
    # A batch change, then a mixed round.
    stats.verify_width(4)
    stats.accepted(2, 0, ranked, flat)
    stats.accepted(3, 1, ranked, flat)
    assert stats.summary() == "window 8: "
    # A flat round counts, but not in the curve.
    stats.accepted(3, 0, ranked, torch.ones(1, dtype=torch.int32))
    assert stats.summary() == "window 8: bs4 w4 0r flat 1"


def test_a_single_request_calibration_builds_its_row(tmp_path, monkeypatch):
    clock = iter(0.02 * i for i in range(MIN_ROUNDS + 2))
    monkeypatch.setattr(
        accept_stats, "time", SimpleNamespace(perf_counter=lambda: next(clock))
    )
    stats = _stats()
    ranked = torch.arange(1, 9, dtype=torch.float32)
    stats.open_round(1, extends=False)
    stats.verify_width(8)
    for _ in range(MIN_ROUNDS):
        stats.open_round(1, extends=False)
        stats.verify_width(8)
        stats.path[0] = torch.tensor([0, 2, 5, -1, -1, -1, -1, -1], dtype=torch.int32)
        stats.accepted(1, 0, ranked, torch.ones(1, dtype=torch.int32))
    stats.open_round(1, extends=False)
    text = stats.summary()
    assert text == (
        f"window 8: bs1 w8 {MIN_ROUNDS}r 20.00ms {MIN_ROUNDS}q "
        "[1:1.000/1.000 2:1.000/2.000 4:2.000/4.000 8:3.000/8.000]"
    )
    log = tmp_path / "acc_c1.log"
    log.write_text(f"x EAGLE-Harness accept curves: {text}\n")
    window, accept = parse_accept_logs([str(log)])
    assert window == 8 and accept[1][8]["al"] == {1: 1.0, 2: 1.0, 4: 2.0, 8: 3.0}
    target = IntervalCost(value=[9000.0, 9000.0], ratio=[1.0, 1.0], index=[0, 7])
    draft = IntervalCost(value=[100.0], ratio=[1.0], index=[0])
    cost = BatchCost(
        intervals=[(target, draft)], cache_length_step=1024, model_ratio=[90.0]
    )
    table, _ = build_w_table({1: cost}, accept, verify_num=8, full_window=())
    assert table.rows == ((1, (8, 8)),)


def test_rounds_book_under_the_row_their_batch_reads():
    sizes = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
    booked = booked_batch_sizes(sizes, 130)
    # The largest cost data batch size not above it, graph or eager.
    rows = {1: 1, 3: 2, 13: 12, 15: 12, 16: 16, 23: 16, 80: 64}
    rows |= {81: 64, 96: 96, 97: 96, 128: 128, 129: 128}
    assert {bs: booked[bs] for bs in rows} == rows
    # None below the cost data.
    assert booked_batch_sizes((4, 8), 9) == [0, 0, 0, 0, 4, 4, 4, 4, 8, 8]


def test_a_calibrated_batch_reads_its_own_row(tmp_path, monkeypatch):
    # Cost data at 12 and 16: 15 requests book and read row 12.
    clock = iter(0.02 * i for i in range(MIN_ROUNDS + 2))
    monkeypatch.setattr(
        accept_stats, "time", SimpleNamespace(perf_counter=lambda: next(clock))
    )
    cpu = torch.device("cpu")
    stats = AcceptStats(8, booked_batch_sizes((12, 16), 16), 16, cpu)
    ranked = torch.arange(1, 9, dtype=torch.float32)
    # Every request accepts slots 0, 2, 5 (flat indices b * 8 + slot).
    slots = torch.tensor([0, 2, 5, -1, -1, -1, -1, -1], dtype=torch.int32)
    path = torch.where(slots >= 0, slots + 8 * torch.arange(15)[:, None], -1)
    stats.open_round(15, extends=False)
    stats.verify_width(8)
    for _ in range(MIN_ROUNDS):
        stats.open_round(15, extends=False)
        stats.verify_width(8)
        stats.path[:15] = path
        stats.accepted(15, 0, ranked, torch.zeros(1, dtype=torch.int32))
    stats.open_round(15, extends=False)
    text = stats.summary()
    assert text.startswith(f"window 8: bs12 w8 {MIN_ROUNDS}r 20.00ms")
    log = tmp_path / "acc_c15.log"
    log.write_text(f"x EAGLE-Harness accept curves: {text}\n")
    target = IntervalCost(value=[9000.0, 9000.0], ratio=[1.0, 1.0], index=[0, 7])
    draft = IntervalCost(value=[100.0], ratio=[1.0], index=[0])
    cost = BatchCost(
        intervals=[(target, draft)], cache_length_step=1024, model_ratio=[90.0]
    )
    table, _ = build_w_table(
        {12: cost, 16: cost},
        parse_accept_logs([str(log)])[1],
        verify_num=8,
        full_window=(),
    )
    assert table.rows == ((12, (8, 8)),) and table.widths(15) == (8, 8)


def test_a_batch_booked_nowhere_books_nothing():
    stats = AcceptStats(8, [0, 0], 1, torch.device("cpu"))
    stats.open_round(1, extends=False)
    stats.verify_width(8)
    stats.path[0, :2] = torch.tensor([0, 1], dtype=torch.int32)
    ranked = torch.arange(1, 9, dtype=torch.float32)
    stats.accepted(1, 0, ranked, torch.zeros(1, dtype=torch.int32))
    stats.open_round(1, extends=False)
    assert stats.summary() == "window 8: " and stats._all_sums.numel() == 0


def test_curve_reaches_a_window_of_32():
    stats = AcceptStats(32, [0, 1], 1, torch.device("cpu"))
    stats.open_round(1, extends=False)
    stats.verify_width(32)
    # Accepts slots 0, 3, 20.
    stats.path[0] = -1
    stats.path[0, :3] = torch.tensor([0, 3, 20], dtype=torch.int32)
    stats.accepted(1, 0, torch.ones(32), torch.zeros(1, dtype=torch.int32))
    text = stats.summary()
    assert text.endswith(
        "1q [1:1.000/1.000 2:1.000/1.000 4:2.000/1.000 8:2.000/1.000 "
        "16:2.000/1.000 32:3.000/1.000]"
    ), text


def _clocked(monkeypatch, opens: list[tuple[int, bool, float]]) -> AcceptStats:
    times = []
    for _, _, ms in opens:
        times.append((times[-1] if times else 0.0) + ms / 1000)
    clock = iter(times)
    monkeypatch.setattr(
        accept_stats, "time", SimpleNamespace(perf_counter=lambda: next(clock))
    )
    stats = _stats()
    for bs, extends, _ in opens:
        stats.open_round(bs, extends=extends)
        stats.verify_width(8)
    return stats


def test_the_round_after_a_batch_change_books_no_time(monkeypatch):
    steady = [(3, False, 10.0)] * 3
    join = [(1, True, 12.0), (3, False, 6.0), (3, False, 40.0)]
    stats = _clocked(monkeypatch, steady + join + steady)
    # Only the settled 10 ms rounds book (3 requests: row 4).
    assert stats.summary() == "window 8: bs4 w8 4r 10.00ms"
    shrink = [(3, False, 10.0)] * 3 + [(2, False, 30.0), (2, False, 30.0)]
    stats = _clocked(monkeypatch, shrink + [(2, False, 10.0)] * 2)
    assert stats.summary() == "window 8: bs2 w8 2r 10.00ms | bs4 w8 1r 10.00ms"


def test_the_round_after_a_width_change_books_no_time(monkeypatch):
    clock = iter(0.01 * i for i in range(6))
    monkeypatch.setattr(
        accept_stats, "time", SimpleNamespace(perf_counter=lambda: next(clock))
    )
    stats = _stats()
    for width in (8, 8, 8, 4, 4, 4):
        stats.open_round(2, extends=False)
        stats.verify_width(width)
    # Neither the first round nor the first width 4 round books.
    assert stats.summary() == "window 8: bs2 w4 1r 10.00ms | bs2 w8 2r 10.00ms"


def test_an_interrupted_round_books_no_time(monkeypatch):
    clock = iter(0.01 * i for i in range(7))
    monkeypatch.setattr(
        accept_stats, "time", SimpleNamespace(perf_counter=lambda: next(clock))
    )
    stats = _stats()
    flat = torch.zeros(1, dtype=torch.int32)
    stats.path[:2] = torch.tensor([[0] + [-1] * 7, [8] + [-1] * 7], dtype=torch.int32)
    for i in range(7):
        stats.accepted(2, 0, torch.ones(8), flat)
        stats.open_round(2, extends=False)
        stats.verify_width(8)
        if i == 2:
            stats.interrupt()
    # Opens 0-6: the round opened at 2 is interrupted, the one at 3 unsettled.
    text = stats.summary()
    assert text.startswith("window 8: bs2 w8 3r 10.00ms 12q "), text
