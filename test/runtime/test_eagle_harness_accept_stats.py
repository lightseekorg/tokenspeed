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

"""EAGLE-Harness acceptance curves (CPU)."""

import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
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


class _Event:
    """A round open's timing event, recorded at ``t`` seconds."""

    def __init__(self, t: float, done: bool = True) -> None:
        self.t = t
        self.done = done

    def query(self) -> bool:
        return self.done

    def synchronize(self) -> None:
        self.done = True

    def elapsed_time(self, end: "_Event") -> float:
        return 1000 * (end.t - self.t)


def _clock(monkeypatch, times, done: bool = True) -> list[_Event]:
    """Opens record events at ``times`` (seconds), which the device has
    reached (``done``) or not; returns them."""
    clock = iter(times)
    events = []

    def start() -> _Event:
        events.append(_Event(next(clock), done))
        return events[-1]

    monkeypatch.setattr(accept_stats, "_round_start", start)
    return events


@pytest.fixture(autouse=True)
def _rounds_of_10ms(monkeypatch):
    _clock(monkeypatch, (0.01 * i for i in itertools.count()))


def _stats() -> AcceptStats:
    return AcceptStats(8, [0, 1, 2, 4, 4], 4, torch.device("cpu"))


def test_counterfactual_curve():
    stats = _stats()
    # The batch's round before, at the same width (settled: the next round
    # books its time).
    stats.open_round(2, extends=False, skip=False)
    stats.verify_width(8)
    stats.open_round(2, extends=False, skip=False)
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
    stats.open_round(2, extends=False, skip=False)
    text = stats.summary()
    assert text.startswith("bs2 w8 1r")
    # Width 1: 1 + 1, width 2: 1 + 2, width 4: 2 + 2, width 8: 3 + 2 (per request / 2).
    assert "2q [1:1.000/1.000 2:1.500/2.000 4:2.000/4.000 8:2.500/8.000]" in text


def test_skips_unclean_rounds():
    stats = _stats()
    flat = torch.zeros(1, dtype=torch.int32)
    ranked = torch.ones(8)
    # No tree drafted yet, then a prefill round: each verify sets its width,
    # so only the round's state skips it.
    stats.verify_width(4)
    stats.accepted(2, 0, ranked, flat)
    stats.open_round(2, extends=True, skip=False)
    stats.verify_width(4)
    stats.accepted(2, 0, ranked, flat)
    stats.open_round(3, extends=False, skip=False)
    # The round's open consumed the width: a verify that set none books nothing.
    stats.accepted(3, 0, ranked, torch.ones(1, dtype=torch.int32))
    assert stats.summary() == ""
    # A batch change, then a mixed round.
    stats.verify_width(4)
    stats.accepted(2, 0, ranked, flat)
    stats.accepted(3, 1, ranked, flat)
    assert stats.summary() == ""
    # A flat round counts, but not in the curve.
    stats.accepted(3, 0, ranked, torch.ones(1, dtype=torch.int32))
    assert stats.summary() == "bs4 w4 0r flat 1"


def test_a_single_request_calibration_builds_its_row(tmp_path, monkeypatch):
    # One request's tree rounds rank flat (the policy's tiny batch): its
    # flattened scores are its own, so the curve counts them, and the
    # offline build makes the batch size's row from the logged curve.
    _clock(monkeypatch, (0.02 * i for i in range(MIN_ROUNDS + 2)))
    stats = _stats()
    ranked = torch.arange(1, 9, dtype=torch.float32)
    stats.open_round(1, extends=False, skip=False)
    stats.verify_width(8)
    for _ in range(MIN_ROUNDS):
        stats.open_round(1, extends=False, skip=False)
        stats.verify_width(8)
        stats.path[0] = torch.tensor([0, 2, 5, -1, -1, -1, -1, -1], dtype=torch.int32)
        stats.accepted(1, 0, ranked, torch.ones(1, dtype=torch.int32))
    stats.open_round(1, extends=False, skip=False)
    text = stats.summary()
    assert text == (
        f"bs1 w8 {MIN_ROUNDS}r 20.00ms {MIN_ROUNDS}q "
        "[1:1.000/1.000 2:1.000/2.000 4:2.000/4.000 8:3.000/8.000]"
    )
    log = tmp_path / "acc_c1.log"
    log.write_text(f"x EAGLE-Harness accept curves: {text}\n")
    accept = parse_accept_logs([str(log)])
    assert accept[1][8]["al"] == {1: 1.0, 2: 1.0, 4: 2.0, 8: 3.0}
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
    # The largest cost data batch size not above it, whose table row it
    # reads: a decode graph's batch (1 to 80 by default) and an eager one
    # (past 80) alike.
    rows = {1: 1, 3: 2, 13: 12, 15: 12, 16: 16, 23: 16, 80: 64}
    rows |= {81: 64, 96: 96, 97: 96, 128: 128, 129: 128}
    assert {bs: booked[bs] for bs in rows} == rows
    # None below the cost data.
    assert booked_batch_sizes((4, 8), 9) == [0, 0, 0, 0, 4, 4, 4, 4, 8, 8]


def test_a_calibrated_batch_reads_its_own_row(tmp_path, monkeypatch):
    # 15 requests, cost data at 12 and 16: the rounds build row 12, which
    # 15 requests read (row 16 starts at 16).
    _clock(monkeypatch, (0.02 * i for i in range(MIN_ROUNDS + 2)))
    cpu = torch.device("cpu")
    stats = AcceptStats(8, booked_batch_sizes((12, 16), 16), 16, cpu)
    ranked = torch.arange(1, 9, dtype=torch.float32)
    # Every request accepts slots 0, 2, 5 (flat indices b * 8 + slot).
    slots = torch.tensor([0, 2, 5, -1, -1, -1, -1, -1], dtype=torch.int32)
    path = torch.where(slots >= 0, slots + 8 * torch.arange(15)[:, None], -1)
    stats.open_round(15, extends=False, skip=False)
    stats.verify_width(8)
    for _ in range(MIN_ROUNDS):
        stats.open_round(15, extends=False, skip=False)
        stats.verify_width(8)
        stats.path[:15] = path
        stats.accepted(15, 0, ranked, torch.zeros(1, dtype=torch.int32))
    stats.open_round(15, extends=False, skip=False)
    text = stats.summary()
    assert text.startswith(f"bs12 w8 {MIN_ROUNDS}r 20.00ms")
    log = tmp_path / "acc_c15.log"
    log.write_text(f"x EAGLE-Harness accept curves: {text}\n")
    target = IntervalCost(value=[9000.0, 9000.0], ratio=[1.0, 1.0], index=[0, 7])
    draft = IntervalCost(value=[100.0], ratio=[1.0], index=[0])
    cost = BatchCost(
        intervals=[(target, draft)], cache_length_step=1024, model_ratio=[90.0]
    )
    table, _ = build_w_table(
        {12: cost, 16: cost},
        parse_accept_logs([str(log)]),
        verify_num=8,
        full_window=(),
    )
    assert table.rows == ((12, (8, 8)),) and table.widths(15) == (8, 8)


def test_a_batch_booked_nowhere_books_nothing():
    stats = AcceptStats(8, [0, 0], 1, torch.device("cpu"))
    stats.open_round(1, extends=False, skip=False)
    stats.verify_width(8)
    stats.path[0, :2] = torch.tensor([0, 1], dtype=torch.int32)
    ranked = torch.arange(1, 9, dtype=torch.float32)
    stats.accepted(1, 0, ranked, torch.zeros(1, dtype=torch.int32))
    stats.open_round(1, extends=False, skip=False)
    assert stats.summary() == "" and stats._all_sums.numel() == 0


def test_curve_reaches_a_window_of_32():
    stats = AcceptStats(32, [0, 1], 1, torch.device("cpu"))
    stats.open_round(1, extends=False, skip=False)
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


def test_w0_rounds_book_time_and_no_curve():
    """A W=0 round's verify forwards the roots alone (one row per request,
    or the next width when the batch left W=0): its time is booked at that
    width, never a curve, which would read every width's accepted length as
    1."""
    flat = torch.zeros(1, dtype=torch.int32)
    roots = torch.tensor([[0] + [-1] * 7, [8] + [-1] * 7], dtype=torch.int32)
    for width in (1, 4):
        stats = _stats()
        stats.open_round(2, extends=False, skip=False)
        stats.verify_width(width)
        stats.open_round(2, extends=False, skip=True)
        stats.verify_width(width)
        stats.path[:2] = roots
        stats.accepted(2, 0, torch.ones(8), flat)
        stats.open_round(2, extends=False, skip=False)
        text = stats.summary()
        assert text.startswith(f"bs2 w{width} 1r ") and text.endswith("ms"), text
        assert "q [" not in text, text
        assert not stats._all_sums.any()


def _clocked(monkeypatch, opens: list[tuple[int, bool, float]]) -> AcceptStats:
    """Stats over rounds opened at ``(batch size, extends, ms since the last
    open)``, each verified at width 8."""
    times = []
    for _, _, ms in opens:
        times.append((times[-1] if times else 0.0) + ms / 1000)
    _clock(monkeypatch, times)
    stats = _stats()
    for bs, extends, _ in opens:
        stats.open_round(bs, extends=extends, skip=False)
        stats.verify_width(8)
    return stats


def test_the_round_after_a_batch_change_books_no_time(monkeypatch):
    """Settled rounds alone book: not the first clean round after a prefill
    joined the batch, nor the round after a batch size change or the join
    itself."""
    steady = [(3, False, 10.0)] * 3
    join = [(1, True, 12.0), (3, False, 6.0), (3, False, 40.0)]
    stats = _clocked(monkeypatch, steady + join + steady)
    # The 10 ms rounds alone book (3 requests book under row 4): not the
    # first (nothing settled before it), the join, the round it joined nor
    # the first clean round after the join (40 ms).
    assert stats.summary() == "bs4 w8 4r 10.00ms"
    shrink = [(3, False, 10.0)] * 3 + [(2, False, 30.0), (2, False, 30.0)]
    stats = _clocked(monkeypatch, shrink + [(2, False, 10.0)] * 2)
    assert stats.summary() == "bs2 w8 2r 10.00ms | bs4 w8 1r 10.00ms"


def test_the_round_after_a_width_change_books_no_time():
    """A round verified at another width than the round before it books
    nothing."""
    stats = _stats()
    for width in (8, 8, 8, 4, 4, 4):
        stats.open_round(2, extends=False, skip=False)
        stats.verify_width(width)
    # The first round has no clean round before it; of the rest, all but the
    # first width 4 round book.
    assert stats.summary() == "bs2 w4 1r 10.00ms | bs2 w8 2r 10.00ms"


def test_an_interrupted_round_books_no_time():
    """A forward that opens no round (a prefill-only forward of mid-chunk
    extends) or a host sync logging the curves inside a round: neither the
    round nor the next books its time; the curve still books."""
    stats = _stats()
    flat = torch.zeros(1, dtype=torch.int32)
    stats.path[:2] = torch.tensor([[0] + [-1] * 7, [8] + [-1] * 7], dtype=torch.int32)
    for i in range(7):
        stats.accepted(2, 0, torch.ones(8), flat)
        stats.open_round(2, extends=False, skip=False)
        stats.verify_width(8)
        if i == 2:
            stats.interrupt()
    # Opens 0-6: the round opened at 2 is interrupted, the one at 3 unsettled.
    text = stats.summary()
    assert text.startswith("bs2 w8 3r 10.00ms 12q "), text


def test_a_round_books_its_time_once_the_device_reaches_the_next_open(
    monkeypatch,
):
    """Opens do not wait for the device: a round's time books once its next
    open's event has completed, or at the summary, which waits."""
    events = _clock(monkeypatch, (0.01 * i for i in range(5)), done=False)
    stats = _stats()
    for i in range(5):
        stats.open_round(2, extends=False, skip=False)
        stats.verify_width(8)
        # The device reaches opens 0-3 before the next open.
        events[-1].done = i < 4
    # Opens 0-4: the rounds opened at 1 and 2 book (the first is unsettled),
    # not the one at 3, whose next open the device has not reached.
    assert stats._times == {(2, 8): [2, pytest.approx(0.02)]}
    assert stats.summary() == "bs2 w8 3r 10.00ms"
