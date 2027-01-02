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


"""EAGLE-Harness round costs: the round cost fit and file (host only), and
the round timer (device)."""

from __future__ import annotations

import json
import logging
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
import torch  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter.eagle_harness.round_costs import (  # noqa: E402
    ROUND_COSTS_FILE,
    RoundCosts,
    RoundTimer,
    fit_round_costs,
    load_round_costs,
    read_round_samples,
    round_samples,
    write_round_costs,
)

# A cycle per graph width w at batch 8: F_w = 10 + w / 4 + ctx / 1000 ms, and
# 0.5 + 0.1 * ctx / 1000 ms per depth.
_CAPS = (4, 8, 16)
# The measuring server's config (the drafter's holds more).
_CONFIG = {"window": 16, "widths": list(_CAPS)}


def _f(width: int, ctx: float) -> float:
    return 10.0 + width / 4.0 + ctx / 1000.0


def _dep(ctx: float) -> float:
    return 0.5 + 0.1 * ctx / 1000.0


def _round(key, ctx, width, depth, *, cap, vcap, gap=0.1):
    ds = [_dep(ctx) for _ in range(depth)]
    cycle = _f(width, ctx) + sum(ds)
    return {
        "t": "r",
        "bs": key,
        "ext": 0,
        "key": key,
        "graph": True,
        "ctx": ctx,
        "cap": cap,
        "vw": width,
        "vcap": vcap,
        "fwd": cycle - sum(ds) - 0.2,
        "ds": ds,
        "fin": 0.1,
        "gap": gap,
        "cycle": cycle,
    }


def _records(key: int = 8, config: dict = _CONFIG, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    out = [{"t": "h", "time": 0.0, "config": config}]
    for ctx in (256, 2048, 4096, 7552):
        for _ in range(30):
            for cap in _CAPS:
                depth = {4: 3, 8: 5, 16: 7}[cap]
                out.append(
                    _round(
                        key, ctx + rng.randint(0, 500), cap, depth, cap=cap, vcap=cap
                    )
                )
    # Rounds the fit leaves out (thrice as slow): an eager round, a host
    # stall, a prefill, a round of fewer requests than its padded batch.
    for changed in _LEFT_OUT:
        r = _round(key, 256, 16, 7, cap=16, vcap=16)
        out.append({**r, "cycle": 3 * r["cycle"], **changed(key)})
    return out


_LEFT_OUT = (
    lambda key: {"graph": False},
    lambda key: {"gap": 50.0},
    lambda key: {"ext": 2},
    lambda key: {"bs": key - 1},
)


def test_fit_round_costs_recovers_the_cycle_terms() -> None:
    fitted = fit_round_costs(_records())
    entry = fitted["graph"]["8"]
    a, b = entry["depth"]
    assert a == pytest.approx(0.5, abs=1e-6) and b == pytest.approx(0.1, abs=1e-6)
    assert sorted(int(w) for w in entry["verify"]) == [4, 8, 16]
    for width, (a, b) in entry["verify"].items():
        assert a == pytest.approx(_f(int(width), 0.0), abs=1e-6)
        assert b == pytest.approx(1.0, abs=1e-6)
    assert entry["caps"]["8"]["depth"] == pytest.approx(5.0)
    assert entry["caps"]["8"]["mix"] == {"8": 1.0}
    assert fitted["config"] == _CONFIG
    costs = RoundCosts({"version": 1, **fitted})
    assert costs.verify(8, 3000, 8) == pytest.approx(_f(8, 3000))
    assert costs.depth(8, 3000) == pytest.approx(_dep(3000))


def test_round_samples_leave_out_eager_stalled_prefill_and_padded_rounds() -> None:
    clean = _round(8, 256, 16, 7, cap=16, vcap=16)
    assert len(round_samples([clean])) == 1
    for changed in _LEFT_OUT:
        assert round_samples([{**clean, **changed(8)}]) == []
    # The fixture's 4 contexts x 30 rounds x 3 caps, none of its left-out ones.
    samples = round_samples(_records())
    assert len(samples) == 360
    assert all(s["cycle"] == _f(s["width"], s["ctx"]) + sum(s["ds"]) for s in samples)


def test_fit_round_costs_skips_widths_and_keys_of_too_few_rounds() -> None:
    """A width needs ``_MIN_WIDTH_SAMPLES`` rounds and a key
    ``_MIN_DEPTH_SAMPLES`` depth times: batch 24's 9 rounds at 16 price no
    16, and batch 16's 12 one-depth rounds price nothing."""
    records = _records(8)
    for i in range(30):
        records.append(_round(24, 256 + 250 * i, 4, 3, cap=4, vcap=4))
    for i in range(9):
        records.append(_round(24, 256 + 800 * i, 16, 7, cap=16, vcap=16))
    for i in range(12):
        records.append(_round(16, 256 + 600 * i, 8, 1, cap=8, vcap=8))
    fitted = fit_round_costs(records)
    assert sorted(fitted["graph"], key=int) == ["8", "24"]
    assert sorted(fitted["graph"]["24"]["verify"]) == ["4"]


def test_round_samples_leave_out_disturbed_rounds() -> None:
    # A stretch another job slowed threefold: its depths spread (one thrice
    # the others), and the one-depth rounds among them.
    slow = []
    for i in range(40):
        r = _round(8, 1024, 8, 5, cap=8, vcap=8)
        r["ds"][2] *= 3
        slow.append({**r, "cycle": 3 * r["cycle"]})
        if i % 8 == 4:
            one = _round(8, 1024, 4, 1, cap=4, vcap=4)
            slow.append({**one, "cycle": 3 * one["cycle"]})
    assert round_samples(_records() + slow) == round_samples(_records())


def test_round_samples_tell_disturbed_rounds_per_file_by_decode_graphs() -> None:
    """A disturbed round tells nothing of another file's rounds (another
    run), and an eager or prefill round's depths (launched from the host)
    spread on their own: the W=0 rounds beside either are kept. Within a
    file, a decode graph round's spread still marks them."""
    header = {"t": "h", "time": 0.0, "config": _CONFIG}
    w0 = [_round(8, 1024, 1, 0, cap=0, vcap=0) for _ in range(30)]
    disturbed = _round(8, 1024, 8, 5, cap=8, vcap=8)
    disturbed["ds"][2] *= 3
    assert len(round_samples([header, disturbed, header, *w0])) == 30
    assert len(round_samples([header, *w0, header, disturbed])) == 30
    for changed in ({"graph": False}, {"ext": 2}):
        jittery = {**disturbed, **changed}
        assert len(round_samples([header, jittery, *w0, jittery])) == 30
    assert round_samples([header, disturbed, *w0]) == []
    assert round_samples([header, *w0, disturbed]) == []


def _slow(key: int) -> list[dict]:
    """``key``'s records, every round's verify twice as slow (no spread to
    tell by)."""
    return [
        {**r, "cycle": r["cycle"] + _f(r["vw"], r["ctx"])} if r.get("t") == "r" else r
        for r in _records(key)
    ]


def _scaled(key: int, scale: float) -> list[dict]:
    """``key``'s records, every round ``scale`` times as long, its depths too
    (no spread to tell by)."""
    return [
        (
            {**r, "ds": [d * scale for d in r["ds"]], "cycle": r["cycle"] * scale}
            if r.get("t") == "r"
            else r
        )
        for r in _records(key)
    ]


# The default ladder's first keys, and eight keys 8 apart.
_LADDER = (1, 2, 4, 8, 16, 24, 32)
_EIGHT = (8, 16, 24, 32, 40, 48, 56, 64)


def _flat(key: int) -> float:
    return 1.0


def _rising(key: int) -> float:
    """A cost per key, over the fixture's, rising linearly in the batch."""
    return 1.0 + key / 20.0


def test_fit_round_costs_trims_one_sided_slow_rounds() -> None:
    """Slow rounds are one-sided: a fifth of the rounds up to 3 ms slower
    pull the least-squares line up, off the clean rounds, and are trimmed
    about the median residual."""
    rng = random.Random(2)
    records = []
    for r in _records():
        if r.get("t") == "r":
            slow = rng.uniform(0.0, 3.0) if rng.random() < 0.2 else 0.0
            r = {**r, "cycle": r["cycle"] + rng.gauss(0.0, 0.005) + slow}
        records.append(r)
    entry = fit_round_costs(records)["graph"]["8"]
    assert sorted(entry["verify"], key=int) == ["4", "8", "16"]
    for width, (a, b) in entry["verify"].items():
        assert a == pytest.approx(_f(int(width), 0.0), abs=0.02)
        assert b == pytest.approx(1.0, abs=0.01)


def test_fit_round_costs_drops_a_key_off_its_neighbours(caplog) -> None:
    # Batch 16's widths' lines read between batches 8 and 24 instead.
    records = _records(8) + _slow(16) + _records(24) + _records(32)
    with caplog.at_level(logging.WARNING):
        fitted = fit_round_costs(records)
    assert fitted["graph"]["16"]["verify"] == {}
    assert fitted["graph"]["16"]["depth"] == pytest.approx([0.5, 0.1])
    costs = RoundCosts({"version": 1, **fitted})
    assert costs.verify(16, 2000, 8) == pytest.approx(_f(8, 2000))
    for key in ("8", "24", "32"):
        assert sorted(fitted["graph"][key]["verify"]) == ["16", "4", "8"]
    dropped = [m for m in caplog.messages if "dropped batch size 16's width" in m]
    assert len(dropped) == 3


def test_fit_round_costs_drops_a_first_or_last_key_off_its_neighbours() -> None:
    """A disturbed first or last key throws the clean keys beside it off the
    line between their neighbours': it is the one dropped, and every key
    reads the clean cost."""
    for bad in (8, 32):
        records = []
        for key in (8, 16, 24, 32):
            records += _slow(key) if key == bad else _records(key)
        fitted = fit_round_costs(records)
        widths = {k: sorted(e["verify"], key=int) for k, e in fitted["graph"].items()}
        assert widths == {
            str(k): [] if k == bad else ["4", "8", "16"] for k in (8, 16, 24, 32)
        }
        costs = RoundCosts({"version": 1, **fitted})
        for key in (8, 16, 24, 32):
            assert costs.verify(key, 2000, 8) == pytest.approx(_f(8, 2000))
    # A limit: of four keys, two slow at one end read as one off at the other.
    records = sum((_scaled(k, 1.1 if k < 4 else 1.0) for k in (1, 2, 4, 8)), [])
    fitted = fit_round_costs(records)
    assert [k for k, e in fitted["graph"].items() if not e["verify"]] == ["8"]


def test_fit_round_costs_writes_a_fit_through_a_few_percent_of_noise() -> None:
    """A few percent of noise on two keys throws the line extrapolated to the
    end key beside them off, where the keys between are on their
    neighbours' lines: those are no candidates, and the fit drops the end
    key's lines or, of four keys, keeps them, with a warning."""
    for scales, dropped in (
        ({1: 0.97, 2: 0.97, 4: 1.03, 8: 0.97}, []),
        ({1: 0.96, 2: 0.96, 4: 0.96, 8: 0.96, 16: 1.04, 24: 0.96, 32: 1.04}, ["32"]),
    ):
        records = sum((_scaled(key, scale) for key, scale in scales.items()), [])
        fitted = fit_round_costs(records)
        assert [k for k, e in fitted["graph"].items() if not e["verify"]] == dropped
        costs = RoundCosts({"version": 1, **fitted})
        for key in scales:
            assert costs.verify(key, 2000, 8) == pytest.approx(_f(8, 2000), rel=0.05)


def _roofline(key: int) -> float:
    """A roofline's cost per key, over the fixture's: flat up to batch 16,
    then rising half the batch-16 cost every 10 batches."""
    return 1.0 + 0.05 * max(key - 16, 0)


def test_fit_round_costs_keeps_a_roofline_knee(caplog) -> None:
    """Where a roofline turns, the knee is off the line across its
    neighbours' but on both lines of the two keys on either side of it:
    every key is kept. Through a few percent of noise, a knee reading fast
    is between those lines (at batch 16, at batch 8 of a roofline turning
    there, and at batch 24 past a gap in the batch sizes): every key is
    kept, with a warning. A disturbed knee is on neither: it is dropped."""
    keys = (1, 2, 4, 8, 16, 32, 64, 128)
    with caplog.at_level(logging.WARNING):
        fitted = fit_round_costs(sum((_scaled(k, _roofline(k)) for k in keys), []))
    assert not caplog.messages
    costs = RoundCosts({"version": 1, **fitted})
    for key in keys:
        assert costs.verify(key, 2000, 8) == pytest.approx(_roofline(key) * _f(8, 2000))
    noise = {1: 0.96, 2: 0.96, 4: 1.04, 8: 0.96, 16: 0.96, 24: 1.04, 32: 0.96}
    knee8 = (1.0, 0.96, 1.04, 1.0, 0.96, 1.04, 1.0)
    for costs_of in (
        {k: _roofline(k) * s for k, s in noise.items()},
        {k: (1.0 + 0.1 * max(k - 8, 0)) * s for k, s in zip(noise, knee8)},
        dict(
            zip(
                (1, 2, 4, 8, 24, 32, 40, 48),
                (1.0, 1.0, 1.03, 0.97, 1.0, 1.456, 1.728, 2.2),
            )
        ),
    ):
        caplog.clear()
        records = sum((_scaled(k, c) for k, c in costs_of.items()), [])
        with caplog.at_level(logging.WARNING):
            costs = RoundCosts({"version": 1, **fit_round_costs(records)})
        assert any(m.endswith("knee: kept") for m in caplog.messages)
        for key, c in costs_of.items():
            assert costs.verify(key, 2000, 8) == pytest.approx(c * _f(8, 2000))
    for scale in (1.5, 2.0):
        records = []
        for key in keys:
            records += _scaled(key, _roofline(key) * (scale if key == 16 else 1.0))
        fitted = fit_round_costs(records)
        assert [k for k, e in fitted["graph"].items() if not e["verify"]] == ["16"]
        assert fitted["graph"]["16"]["depth"] is None
        costs = RoundCosts({"version": 1, **fitted})
        for key in keys:
            if key != 16:
                assert costs.verify(key, 2000, 8) == pytest.approx(
                    _roofline(key) * _f(8, 2000)
                )


def test_fit_round_costs_keeps_a_roofline_turning_between_keys(caplog) -> None:
    """A roofline turning between two keys leaves them off their neighbours'
    lines, each on the line of the two keys beyond it, those lines crossing
    between them: every key is kept, with a warning. With one key only
    beyond them, a disturbed key reads the same: the fit refuses, naming the
    keys to measure again and, should they read alike, another batch size
    near them, and that batch size clears it."""
    eight = (1, 2, 4, 8, 16, 32, 64, 128)
    for keys, turn in ((_LADDER, 10), (eight, 20), (eight, 10)):
        caplog.clear()
        records = sum((_scaled(k, max(1.0, k / turn)) for k in keys), [])
        with caplog.at_level(logging.WARNING):
            costs = RoundCosts({"version": 1, **fit_round_costs(records)})
        assert any(m.endswith("knee: kept") for m in caplog.messages)
        for key in keys:
            cost = max(1.0, key / turn) * _f(8, 2000)
            assert costs.verify(key, 2000, 8) == pytest.approx(cost)
    records = sum((_scaled(k, max(1.0, k / 48)) for k in eight), [])
    with pytest.raises(ValueError, match="again; .* another batch size near 32 and 64"):
        fit_round_costs(records)
    costs = RoundCosts(
        {"version": 1, **fit_round_costs(records + _file(1.0, _scaled(48, 1.0)))}
    )
    for key in (*eight, 48):
        cost = max(1.0, key / 48) * _f(8, 2000)
        assert costs.verify(key, 2000, 8) == pytest.approx(cost)


def _two(key: int, short: float, long: float, seed: int = 0) -> list[dict]:
    """``key``'s records (of ``seed``), every round's verify on the line
    across ``short`` times the fixture's at context 1000 and ``long`` times it
    at 4000 (each context's cost its own shape in the batch)."""

    def verify(width: int, ctx: float) -> float:
        y0, y1 = short * _f(width, 1000.0), long * _f(width, 4000.0)
        return y0 + (y1 - y0) * (ctx - 1000.0) / 3000.0

    return [
        (
            {
                **r,
                "cycle": r["cycle"] - _f(r["vw"], r["ctx"]) + verify(r["vw"], r["ctx"]),
            }
            if r.get("t") == "r"
            else r
        )
        for r in _records(key, seed=seed)
    ]


# A roofline turning between batches 8 and 16 on _LADDER (max(1, key / 10)),
# and a knee at batch 24 past a gap in the batch sizes through a few percent
# of noise.
_TURN_10 = (1.0, 1.0, 1.0, 1.0, 1.6, 2.4, 3.2)
_KNEE_24 = (1.0, 1.0, 1.03, 0.97, 1.0, 1.456, 1.728, 2.2)


@pytest.mark.parametrize(
    "keys, short, long",
    [
        # A turn at the longer context; the shorter one flat, a little slow
        # at the first keys, or falling a little.
        (_LADDER, (1.0,) * 7, _TURN_10),
        (_LADDER, (1.02, 1.02, 1.015, 1.0, 1.0, 1.0, 1.0), _TURN_10),
        (_LADDER, (1.04, 1.04, 1.03, 1.02, 1.01, 1.0, 0.998), _TURN_10),
        # A knee at batch 24 past a gap in the batch sizes at the longer
        # context; the shorter one flat, or through a few percent of noise.
        ((1, 2, 4, 8, 24, 32, 40, 48), (1.0,) * 8, _KNEE_24),
        (
            (1, 2, 4, 8, 24, 32, 40, 48),
            (1.0, 1.0, 1.03, 0.97, 1.0, 1.0, 1.0, 1.0),
            _KNEE_24,
        ),
        (
            (1, 2, 4, 8, 24, 32, 40, 48),
            (1.0, 1.0, 1.0, 1.0, 1.01, 1.0, 1.0, 1.0),
            _KNEE_24,
        ),
        (
            (1, 2, 4, 8, 24, 32, 40, 48),
            (1.0, 1.0, 1.03, 0.97, 0.97, 1.0, 1.0, 1.0),
            _KNEE_24,
        ),
        # Rooflines turning at other batches at the two contexts (about 29
        # and 20, and 20 and 14): the knee at the longer context is on the
        # line before it at the shorter one, which the line after it crosses
        # before the next key.
        (
            (1, 2, 4, 8, 24, 32, 40, 48),
            tuple(max(12, 1 + 0.375 * k) / 12 for k in (1, 2, 4, 8, 24, 32, 40, 48)),
            tuple(max(12, 0.75 * k - 3) / 12 for k in (1, 2, 4, 8, 24, 32, 40, 48)),
        ),
        (
            (1, 2, 4, 8, 16, 24, 32, 40),
            tuple(max(75, 3.75 * k) / 75 for k in (1, 2, 4, 8, 16, 24, 32, 40)),
            tuple(max(150, 10.875 * k) / 150 for k in (1, 2, 4, 8, 16, 24, 32, 40)),
        ),
        # The shorter context's roofline turning at the key after the knee
        # at the longer one (24), or just past it (26): the line after the
        # knee meets the line before it at that key.
        (
            (1, 2, 4, 8, 16, 24, 32, 40),
            tuple(max(1, 1 + 0.025 * (k - 24)) for k in (1, 2, 4, 8, 16, 24, 32, 40)),
            tuple(max(150, 10.875 * k) / 150 for k in (1, 2, 4, 8, 16, 24, 32, 40)),
        ),
        (
            (1, 2, 4, 8, 16, 24, 32, 40),
            tuple(max(1, k / 26) for k in (1, 2, 4, 8, 16, 24, 32, 40)),
            tuple(max(150, 10.875 * k) / 150 for k in (1, 2, 4, 8, 16, 24, 32, 40)),
        ),
        # Past a gap in the batch sizes, the key after the line after the
        # knee above that line (the shorter context turning at about 27, past
        # the key after the knee), on a rising line with the key after it.
        (
            (1, 2, 4, 8, 16, 24, 32, 64, 96),
            tuple(
                1.01 if k == 4 else max(1, k / 27)
                for k in (1, 2, 4, 8, 16, 24, 32, 64, 96)
            ),
            tuple(max(1, 10.875 * k / 150) for k in (1, 2, 4, 8, 16, 24, 32, 64, 96)),
        ),
    ],
)
def test_fit_round_costs_keeps_a_knee_at_the_longer_context_only(
    caplog, keys, short, long
) -> None:
    """A short context's cost is often flat in the batch (launch-bound)
    where a longer context's roofline turns, or turns at another batch:
    keys off their neighbours' lines at the longer context only, at a knee
    or a turn there, are kept, with a warning."""
    _assert_kept(caplog, keys, short, long)


@pytest.mark.parametrize("seed", range(8))
def test_fit_round_costs_keeps_a_knee_whose_next_key_meets_the_line_before(
    caplog, seed
) -> None:
    """The shorter context's roofline turning past the key after the knee
    at the longer one (about 34 and 20): the line after the knee meets the
    line before it at that key, kept through the fit's rounding for any
    sampled contexts."""
    keys = (1, 2, 4, 8, 24, 32, 40, 48)
    short = tuple(max(1, k / 34) for k in keys)
    long = tuple(max(12, 0.75 * k - 3) / 12 for k in keys)
    _assert_kept(caplog, keys, short, long, seed)


@pytest.mark.parametrize("seed", range(8))
def test_fit_round_costs_keeps_a_roofline_turning_at_a_key(caplog, seed) -> None:
    """Rooflines turning at batch 24 at the shorter context and at 10 at the
    longer one, past a gap in the batch sizes: the lines beside batches 8
    and 24 cross at batch 24 at the shorter context, kept through the fit's
    rounding for any sampled contexts."""
    keys = (1, 2, 4, 8, 24, 32, 40, 48)
    short = tuple(max(1, k / 24) for k in keys)
    long = tuple(max(1, k / 10) for k in keys)
    _assert_kept(caplog, keys, short, long, seed)


@pytest.mark.parametrize(
    "keys, short, long",
    [
        # The line after the knee at the shorter context below its value by
        # _OFF_NEIGHBOURS exactly (17 / 20 and 25.5 / 30).
        (
            (1, 2, 4, 8, 16, 24, 32, 40, 48),
            tuple(max(20, 23 * k / 32) / 20 for k in (1, 2, 4, 8, 16, 24, 32, 40, 48)),
            tuple(max(25, 29 * k / 16) / 25 for k in (1, 2, 4, 8, 16, 24, 32, 40, 48)),
        ),
        (
            (1, 2, 4, 8, 16, 24, 32, 40),
            tuple(v / 30 for v in (30, 30, 30, 30, 30, 30, 34.5, 39)),
            tuple(v / 41.5 for v in (41.5, 41.5, 41.5, 41.5, 48, 72, 96, 120)),
        ),
        # Past a gap in the batch sizes, the key after the line after the
        # knee above that line by _OFF_NEIGHBOURS exactly (at width 8).
        (
            (1, 2, 4, 8, 16, 24, 32, 64, 96),
            (1.0,) * 6 + (1.233, 2.48975, 3.7465),
            tuple(max(1, 10.875 * k / 150) for k in (1, 2, 4, 8, 16, 24, 32, 64, 96)),
        ),
        # The shorter context's cost stepping down by _OFF_NEIGHBOURS exactly
        # at the knee at the longer one (past a gap in the batch sizes), or
        # at the key after a turn there.
        ((1, 2, 4, 8, 24, 32, 40, 48), (1.0,) * 4 + (0.85,) * 4, _KNEE_24),
        (_LADDER, (1.0,) * 4 + (0.85,) * 3, _TURN_10),
    ],
)
def test_fit_round_costs_keeps_a_knee_at_the_bounds_of_its_checks(
    caplog, keys, short, long
) -> None:
    """A roofline's knee or turn with its lines at the bounds of the checks
    (``_OFF_NEIGHBOURS`` exactly) is kept, whatever the fit's rounding of
    the sampled contexts."""
    for seed in range(20):
        caplog.clear()
        _assert_kept(caplog, keys, short, long, seed)


@pytest.mark.parametrize("top, key, scale", [(256, 248, 1.011), (128, 112, 1.025)])
def test_fit_round_costs_keeps_a_knee_through_noise_at_a_high_key(
    caplog, top, key, scale
) -> None:
    """Rooflines turning at about 26 at the shorter context and 14 at the
    longer one on the default batch sizes up to ``top``, the shorter
    context's cost at one high key a few percent slow: the knee's checks
    read the keys near it only, and the fit keeps it."""
    keys = (1, 2, 4, *range(8, top + 1, 8))
    short = tuple(max(1, k / 26) * (scale if k == key else 1.0) for k in keys)
    long = tuple(max(1, 10.875 * k / 150) for k in keys)
    for seed in range(8):
        caplog.clear()
        _assert_kept(caplog, keys, short, long, seed)


def _assert_kept(caplog, keys, short, long, seed: int = 0) -> None:
    """Fit ``_two``'s records of ``keys`` (of ``seed``): the knee is kept,
    with a warning, and each key's cost is on its contexts' lines."""
    records = sum((_two(k, s, l, seed) for k, s, l in zip(keys, short, long)), [])
    with caplog.at_level(logging.WARNING):
        costs = RoundCosts({"version": 1, **fit_round_costs(records)})
    assert any(m.endswith("knee: kept") for m in caplog.messages)
    for key, s, l in zip(keys, short, long):
        y0 = s * _f(8, 1000.0)
        cost = y0 + (l * _f(8, 4000.0) - y0) / 3.0
        assert costs.verify(key, 2000, 8) == pytest.approx(cost)


@pytest.mark.parametrize(
    "keys, short, long",
    [
        # The shorter context's cost falling by more than _OFF_NEIGHBOURS
        # between or past the keys the longer context's roofline turns
        # between (in a step, on a line, or past the turn), or past a knee
        # there.
        (_LADDER, (1.0, 1.0, 1.0, 1.0, 0.8, 0.8, 0.8), _TURN_10),
        (_LADDER, tuple(1 - 0.02 * key for key in _LADDER), _TURN_10),
        (_LADDER, (1.18, 1.18, 1.18, 1.18, 1.18, 0.99, 0.8), _TURN_10),
        (_LADDER, (1.15, 1.15, 1.15, 1.15, 1.25, 1.05, 0.85), _TURN_10),
        (
            (1, 2, 4, 8, 24, 32, 40, 48),
            (1.0, 1.0, 1.0, 1.0, 1.0, 0.84, 0.8, 0.8),
            _KNEE_24,
        ),
        # In a step by a little more than _OFF_NEIGHBOURS (15.0001%), at the
        # key after the turn or at the knee.
        (_LADDER, (1.0,) * 4 + (0.849999,) * 3, _TURN_10),
        ((1, 2, 4, 8, 24, 32, 40, 48), (1.0,) * 4 + (0.849999,) * 4, _KNEE_24),
        # A slow flat block past a knee across a gap in the batch sizes at
        # the longer context, the shorter one flat.
        (
            (1, 2, 4, 8, 24, 32, 40, 48),
            (1.0,) * 8,
            (1.0, 1.0, 1.03, 0.97, 1.0, 1.29, 1.291, 1.29),
        ),
        # A slow end block past a knee at batch 24 at the longer context
        # (max(1, key / 20)), a step at the shorter one.
        (
            (1, 2, 4, 8, 24, 32, 40, 48),
            (1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.2, 1.2),
            (1.0, 1.0, 1.0, 1.0, 1.2, 1.92, 2.4, 2.88),
        ),
        # A knee at batch 16 at the longer context (max(150, 10.875 * key)
        # / 150); at the shorter one, a cost falling into a dip past it, or
        # a slow flat end block from the key after the next.
        (
            (1, 2, 4, 8, 16, 24, 32, 40),
            (1.18, 1.18, 1.18, 1.11, 1.0, 0.89, 1.0, 1.11),
            tuple(max(150, 10.875 * k) / 150 for k in (1, 2, 4, 8, 16, 24, 32, 40)),
        ),
        (
            (1, 2, 4, 8, 16, 24, 32, 40, 48),
            (1.0, 1.0, 1.0, 1.0, 1.0, 1.04, 1.33, 1.33, 1.33),
            tuple(max(150, 10.875 * k) / 150 for k in (1, 2, 4, 8, 16, 24, 32, 40, 48)),
        ),
        (
            (1, 2, 4, 8, 16, 24, 32, 40, 48),
            (1.0, 1.0, 1.0, 1.0, 1.0, 1.02, 1.29, 1.29, 1.29),
            tuple(max(150, 10.875 * k) / 150 for k in (1, 2, 4, 8, 16, 24, 32, 40, 48)),
        ),
        # A slow end block from the key after the next, a little up at its
        # second key, or flat to the fit's rounding.
        (
            (1, 2, 4, 8, 16, 24, 32, 40, 48),
            (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.21, 1.2),
            tuple(max(150, 10.875 * k) / 150 for k in (1, 2, 4, 8, 16, 24, 32, 40, 48)),
        ),
        (
            (1, 2, 4, 8, 16, 24, 32, 40),
            (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.21),
            tuple(max(150, 10.875 * k) / 150 for k in (1, 2, 4, 8, 16, 24, 32, 40)),
        ),
        (
            (1, 2, 4, 8, 16, 24, 32, 40, 48),
            (1.0, 1.0, 1.0, 1.0, 1.0, 1.04, 1.33, 1.38, 1.33),
            tuple(max(150, 10.875 * k) / 150 for k in (1, 2, 4, 8, 16, 24, 32, 40, 48)),
        ),
        (
            (1, 2, 4, 8, 16, 24, 32, 40),
            (1.0, 1.0, 1.0, 1.0, 1.0, 1.04, 1.33, 1.38),
            tuple(max(150, 10.875 * k) / 150 for k in (1, 2, 4, 8, 16, 24, 32, 40)),
        ),
        (
            (1, 2, 4, 8, 16, 24, 32, 40, 48),
            (1.0, 1.0, 1.0, 1.0, 1.0, 0.9999999999, 1.2, 1.2000000001, 1.2),
            tuple(max(150, 10.875 * k) / 150 for k in (1, 2, 4, 8, 16, 24, 32, 40, 48)),
        ),
        # A knee at batch 16 at the longer context; at the shorter one, a
        # cost falling by more than _OFF_NEIGHBOURS past the keys the knee's
        # checks read (48 to 56, or to 56 and on to 64), the keys beside the
        # fall within _OFF_NEIGHBOURS of their neighbours' lines.
        (
            (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72),
            (1.0,) * 6 + (1.2, 1.4, 1.52, 1.26, 1.26, 1.26),
            tuple(
                max(1, 0.0725 * k) for k in (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72)
            ),
        ),
        (
            (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80),
            tuple(v / 13 for v in (13,) * 6 + (15.6, 18.2, 19.76, 16.38, 13, 13, 13)),
            tuple(
                max(1, 10.875 * k / 150)
                for k in (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80)
            ),
        ),
        # Three keys, the last at half the cost of the one before it.
        ((8, 16, 24), (1.0, 2.0, 1.0), (1.0, 2.0, 1.0)),
    ],
)
def test_fit_round_costs_refuses_a_knee_or_turn_at_one_context_only(
    keys, short, long
) -> None:
    """A cost does not fall with the batch, and a slow block is no knee, at
    any context: where the longer context's roofline reads as turning, the
    shorter context's cost falling by more than ``_OFF_NEIGHBOURS`` from key
    to key there or past it, or the longer one's a slow flat block past a
    knee, or the shorter one's stepping, falling into a dip or flat in a slow
    block past a knee at the longer one, the fit refuses; as it does for a
    cost falling by more than that of too few keys to tell a knee."""
    records = sum((_two(k, s, l) for k, s, l in zip(keys, short, long)), [])
    with pytest.raises(ValueError, match="again"):
        fit_round_costs(records)


@pytest.mark.parametrize("key", [128, 160, 200, 240])
@pytest.mark.parametrize("context", ["short", "long"])
def test_fit_round_costs_refuses_a_cost_falling_far_past_a_knee(
    caplog, key, context
) -> None:
    """Rooflines turning at about 26 at the shorter context and 14 at the
    longer one on the default batch sizes up to 256, one context's cost
    falling by 18% to ``key``, far past the keys the knee's checks read, and
    rising on its roofline from there (no key off its neighbours' lines
    there): the fit refuses, naming the two keys of the fall, and warns of
    no knee kept."""
    keys = (1, 2, 4, *range(8, 257, 8))
    shapes = {
        "short": lambda k: max(1, k / 26),
        "long": lambda k: max(1, 10.875 * k / 150),
    }
    fall = 0.82 * shapes[context](key - 8) / shapes[context](key)
    short, long = (
        tuple(shapes[c](k) * (fall if c == context and k >= key else 1.0) for k in keys)
        for c in ("short", "long")
    )
    again = rf"measure batch sizes \[{key - 8}, {key}\] again"
    for seed in range(4):
        caplog.clear()
        records = sum((_two(k, s, l, seed) for k, s, l in zip(keys, short, long)), [])
        with caplog.at_level(logging.WARNING), pytest.raises(ValueError, match=again):
            fit_round_costs(records)
        assert not caplog.messages


def _at_two_contexts(costs: dict[int, tuple]) -> list[dict]:
    """A header and ten rounds of width 8 per key of ``costs`` at each of
    contexts 1000 and 8000, each round's verify at the key's cost there
    (``costs[key]``, ms) and its one depth 0.5 ms."""
    out = [{"t": "h", "time": 0.0, "config": _CONFIG}]
    for key, at in costs.items():
        for ctx, cost in zip((1000.0, 8000.0), at):
            for _ in range(10):
                r = _round(key, ctx, 8, 1, cap=8, vcap=8)
                out.append({**r, "ds": [0.5], "cycle": cost + 0.5})
    return out


@pytest.mark.parametrize(
    "first, kept, fallen",
    [
        # Batch 16's line through 17 ms at context 1000, fitted a rounding
        # below it (16.999999999999996).
        ((20.0, 20.0), (17.0, 23.5), (16.9999, 23.5)),
        # 85% of 11.8 ms, a rounding above 10.03 ms (10.030000000000001).
        ((11.8, 11.8), (10.03, 10.03), (10.0299, 10.0299)),
    ],
)
def test_fit_round_costs_keeps_a_cost_falling_by_off_neighbours_exactly(
    caplog, first, kept, fallen
) -> None:
    """Batch 16's cost ``kept``, below batch 8's ``first`` by
    ``_OFF_NEIGHBOURS`` exactly at context 1000 (within the fit's rounding),
    is kept, with no warning; ``fallen``, below it by more, the fit refuses,
    naming the two keys to measure again."""
    with caplog.at_level(logging.WARNING):
        fitted = fit_round_costs(_at_two_contexts({8: first, 16: kept}))
    assert not caplog.messages
    costs = RoundCosts({"version": 1, **fitted})
    for key, (short, long) in ((8, first), (16, kept)):
        assert costs.verify(key, 1000, 8) == pytest.approx(short)
        assert costs.verify(key, 8000, 8) == pytest.approx(long)
    with pytest.raises(ValueError, match=r"measure batch sizes \[8, 16\] again"):
        fit_round_costs(_at_two_contexts({8: first, 16: fallen}))


# Batch sizes past a gap after batch 32, through 56 and 64.
_GAP_56 = (1, 2, 4, 8, 16, 24, 32, 48, 56)
_GAP_64 = (*_GAP_56, 64)


@pytest.mark.parametrize(
    "keys, short",
    [
        # From the key after the next, flat or up a little at its second key.
        ((1, 2, 4, 8, 16, 24, 32, 40, 48), (1.0,) * 6 + (1.2, 1.2, 1.2)),
        ((1, 2, 4, 8, 16, 24, 32, 40, 48), (1.0,) * 6 + (1.2, 1.201, 1.2)),
        ((1, 2, 4, 8, 16, 24, 32, 40), (1.0,) * 6 + (1.2, 1.2)),
        ((1, 2, 4, 8, 16, 24, 32, 40), (1.0,) * 6 + (1.2, 1.201)),
        # Past a key a little slow, flat or up a little at its second key
        # (by the fit's rounding or by less than 1%), with a key past it on
        # the block or not.
        (_GAP_64, (1.0,) * 6 + (1.18, 1.8, 1.8, 1.8)),
        (_GAP_64, (1.0,) * 6 + (1.18, 1.8, 1.8000000001, 1.8)),
        (_GAP_64, (1.0,) * 6 + (1.18, 1.8, 1.801, 1.8)),
        (_GAP_56, (1.0,) * 6 + (1.16, 1.75, 1.75)),
        (_GAP_56, (1.0,) * 6 + (1.16, 1.75, 1.76)),
        (_GAP_56, (1.0,) * 6 + (1.18, 1.75, 1.75)),
        (_GAP_64, (1.0,) * 6 + (1.16, 1.75, 1.75, 1.75)),
        (_GAP_64, (1.0,) * 6 + (1.16, 1.75, 1.76, 1.75)),
        # Up 1% at its second key, from each key past the knee through the
        # fourth, past a key a little slow or not.
        (_GAP_64, (1.0,) * 5 + (1.8, 1.818, 1.8, 1.8, 1.8)),
        (_GAP_64, (1.0,) * 5 + (1.18, 1.8, 1.818, 1.8, 1.8)),
        (_GAP_64, (1.0,) * 6 + (1.18, 1.8, 1.818, 1.8)),
        (_GAP_64, (1.0,) * 7 + (1.18, 1.8, 1.818)),
    ],
)
def test_fit_round_costs_refuses_a_flat_slow_end_block_past_a_knee(keys, short) -> None:
    """A slow end block past a knee at the longer context (max(150, 10.875
    * key) / 150), from any key after it, flat at the shorter one or up a
    little at its second key, is no roofline turning there, a key a little
    slow before it or not, whatever the fit's rounding of the sampled
    contexts: the fit refuses."""
    long = tuple(max(150, 10.875 * k) / 150 for k in keys)
    for seed in range(20):
        records = sum((_two(k, s, l, seed) for k, s, l in zip(keys, short, long)), [])
        with pytest.raises(ValueError, match="again"):
            fit_round_costs(records)


@pytest.mark.parametrize(
    "slow, scale", [((24, 32), 1.25), ((16,), 1.15), ((1,), 0.83), ((32,), 0.83)]
)
def test_fit_round_costs_reads_keys_disturbed_at_an_end_as_no_turn(slow, scale) -> None:
    """Keys disturbed at or near an end of a flat cost, the keys beside them
    on their neighbours' lines, are no roofline turning between keys: the fit
    refuses, naming the keys to measure again, and no other batch size."""
    records = sum((_scaled(k, scale if k in slow else 1.0) for k in _LADDER), [])
    with pytest.raises(ValueError, match="again") as raised:
        fit_round_costs(records)
    assert "another batch size" not in str(raised.value)


@pytest.mark.parametrize(
    "scales",
    [
        {1: 1.0, 8: 1.0, 64: 4.0},
        {1: 1.0, 2: 1.0, 64: 3.0, 128: 6.0},
        # A wiggle, down by less than _OFF_NEIGHBOURS past its top.
        {8: 1.0, 16: 2.0, 24: 1.8},
        # _rising, one key 1.1 times as slow.
        {8: 1.4, 16: 1.8 * 1.1, 24: 2.2, 32: 2.6},
        {1: 1.05, 2: 1.1 * 1.1, 4: 1.2, 8: 1.4},
    ],
)
def test_fit_round_costs_keeps_the_lines_of_too_few_keys(caplog, scales) -> None:
    """Three keys, or four with no key clearly to drop (a roofline's knee, a
    key disturbed a little, or a wiggle not falling by more than
    ``_OFF_NEIGHBOURS``), cannot tell which: every line is kept, with a
    warning. Two keys are not checked against each other's lines."""
    records = sum((_scaled(key, scale) for key, scale in scales.items()), [])
    with caplog.at_level(logging.WARNING):
        costs = RoundCosts({"version": 1, **fit_round_costs(records)})
    assert any(m.endswith("knee: kept") for m in caplog.messages)
    for key, scale in scales.items():
        assert costs.verify(key, 2000, 8) == pytest.approx(scale * _f(8, 2000))
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        fitted = fit_round_costs(_records(8) + _slow(16))
    assert not caplog.messages
    costs = RoundCosts({"version": 1, **fitted})
    assert costs.verify(16, 2000, 8) == pytest.approx(2 * _f(8, 2000))


@pytest.mark.parametrize(
    "keys, shape, slow, scale",
    [
        (_EIGHT, _flat, (24, 32), 2.0),
        (_EIGHT, _flat, (56, 64), 2.0),
        (_EIGHT, _flat, (24, 32, 40), 2.0),
        (_EIGHT, _flat, (24, 32, 40), 3.0),
        (_EIGHT, _rising, (16, 24), 2.0),
        (_EIGHT, _rising, (32, 40, 48), 2.0),
        (_LADDER, _flat, (8, 16, 24), 2.0),
        (_LADDER, _flat, (24, 32), 1.5),
        (_LADDER, _rising, (24, 32), 1.5),
        (_LADDER, _flat, (1, 2, 4), 2.0),
        (_LADDER, _rising, (16, 24, 32), 2.0),
        (_LADDER, _flat, (16, 24, 32), 1.5),
        ((*_LADDER, 48, 64), _flat, (32, 48, 64), 1.5),
        ((1, 2, 4, 8, 16, 32, 64, 128), _rising, (32, 64, 128), 1.5),
        (_EIGHT, _flat, (8, 16, 24), 2.0),
        (_EIGHT, _rising, (48, 56, 64), 2.0),
        (_LADDER, _flat, (24, 32), 1.25),
        (_LADDER, _flat, (16,), 1.15),
        (_LADDER, _flat, (8, 24), 1.15),
        ((1, 2, 4, 8, 16, 32, 64, 128), _roofline, (16, 32, 64), 1.5),
        (_EIGHT, _flat, (16, 24, 32), 1.3),
        (_LADDER, _roofline, (16,), 1.25),
        # A slow last key on a roofline and a fast key before it read as a
        # roofline turning before them: measured again, they clear it.
        (_LADDER, _roofline, (32,), 1.5),
        (_LADDER, _roofline, (32,), 1.3),
        (_LADDER, _roofline, (24,), 0.86),
        # Two keys off a rising line (20 + key), one slow and one fast: the
        # lines beside them are one line, which crosses no other.
        (_LADDER, lambda key: (20 + key) / 21, (8, 16), (32 / 28, 31 / 36)),
        # A slow first block, its cost falling into the clean keys, a key
        # reading fast two keys past a slow one (no turn), and a slow flat
        # block past a knee across a gap in the batch sizes (through a
        # little noise too).
        (_LADDER, _flat, (1, 2, 4), (1.56, 1.47, 1.45)),
        (_LADDER, _flat, (1, 2, 4), (1.648, 1.552, 1.552)),
        (_LADDER, _flat, (1, 2, 4), (2.2, 2.0, 1.6)),
        (_LADDER, _roofline, (2, 8), (1.1, 0.8)),
        (
            (1, 2, 4, 8, 16, 32, 64, 128),
            _flat,
            (1, 2, 4, 8),
            (1.45, 1.45 * 1.025, 1.45 * 0.975, 1.45),
        ),
        (
            (1, 2, 4, 8, 24, 32, 40, 48),
            lambda key: {4: 1.03, 8: 0.97}.get(key, 1.0),
            (32, 40, 48),
            1.29,
        ),
        (
            (1, 2, 4, 8, 24, 32, 40, 48),
            lambda key: {4: 1.03, 8: 0.97}.get(key, 1.0),
            (32, 40, 48),
            (1.28, 1.30, 1.29),
        ),
        (
            (1, 2, 4, 8, 24, 32, 40, 48),
            lambda key: {4: 1.03, 8: 0.97}.get(key, 1.0),
            (32, 40, 48),
            (1.29, 1.291, 1.29),
        ),
        # Fast keys near a roofline's knee are no knee: a dip beside it, a dip
        # on a rising line, a roofline turning at batch 12, _roofline through
        # a few percent of noise, and a key before a slow end block (past a
        # gap in the batch sizes, of a shallower line, and on the default
        # ladder's first keys).
        (_LADDER, _roofline, (8,), 0.75),
        (_LADDER, _rising, (8,), 0.75),
        (_LADDER, lambda key: max(1.0, key / 12.0), (1, 2, 4), 1.5),
        (
            _LADDER,
            lambda key: _roofline(key) * {4: 1.02, 8: 0.98, 16: 1.04}.get(key, 1.0),
            (24,),
            1.15,
        ),
        (
            (1, 2, 4, 8, 24, 32, 40, 48),
            lambda key: 1.0 + 0.02 * max(key - 8, 0),
            (32, 40, 48),
            1.35,
        ),
        (
            (1, 2, 4, 8, 24, 32, 40, 48),
            lambda key: 1.0 + 0.018 * max(key - 8, 0),
            (32, 40, 48),
            1.35,
        ),
        (
            (1, 2, 4, 8, 16, 24, 32, 40, 48),
            lambda key: 1.0 + 0.02 * max(key - 8, 0),
            (24, 32, 40, 48),
            1.35,
        ),
        (
            (1, 2, 4, 8, 16, 24, 32, 40, 48),
            lambda key: 1.0 + 0.02 * max(key - 8, 0),
            (24, 32, 40, 48),
            1.4,
        ),
    ],
)
def test_fit_round_costs_refuses_two_or_three_disturbed_keys(
    keys, shape, slow, scale
) -> None:
    """Keys side by side one run measured disturbed alike, or a key
    disturbed so little it is on its side's line: no key is clearly the one
    to drop (a clean key whose drop leaves the rest on each other's lines is
    on its other side's line, below the line of the keys beside it, as no
    slower key is, or one of two such keys): the fit refuses, naming the
    keys from the first off its neighbours', whose drop does or beside a
    candidate to the last, through the nearer end when the key beyond on
    one side is off the line of the two beyond on the other (a disturbed end
    block), and from an end two keys further: the disturbed ones among
    them. Measured again in a newer file, they clear it."""
    scales = dict(
        zip(slow, scale if isinstance(scale, tuple) else (scale,) * len(slow))
    )
    records = []
    for key in keys:
        records += _scaled(key, shape(key) * scales.get(key, 1.0))
    with pytest.raises(ValueError, match="again") as raised:
        fit_round_costs(records)
    named = re.search(r"measure batch sizes \[([\d, ]+)\] again", str(raised.value))
    again = [int(key) for key in named.group(1).split(", ")]
    assert set(slow) <= set(again)
    newer = _file(1.0, *(_scaled(key, shape(key)) for key in again))
    costs = RoundCosts({"version": 1, **fit_round_costs(records + newer)})
    for key in keys:
        assert costs.verify(key, 2000, 8) == pytest.approx(shape(key) * _f(8, 2000))


def test_round_costs_interpolate_between_keys() -> None:
    def entry(scale: float) -> dict:
        return {"verify": {"16": [10.0 * scale, 1.0]}, "depth": [scale, 0.0]}

    costs = RoundCosts({"version": 1, "graph": {"8": entry(1.0), "16": entry(2.0)}})
    assert costs.verify(12, 0, 16) == pytest.approx(15.0)
    assert costs.verify(4, 1000, 16) == pytest.approx(11.0)  # nearest
    assert costs.verify(64, 0, 16) == pytest.approx(20.0)
    assert costs.depth(12, 0) == pytest.approx(1.5)
    assert costs.verify(12, 0, 4) is None
    with pytest.raises(ValueError):
        RoundCosts({"version": 99})


def test_round_costs_prior_reads_the_nearest_key() -> None:
    def entry(depth: float) -> dict:
        caps = {"8": {"depth": depth, "mix": {"8": 1.0}}}
        return {"verify": {"8": [10.0, 0.0]}, "caps": caps}

    costs = RoundCosts({"version": 1, "graph": {"8": entry(3.0), "32": entry(5.0)}})
    assert costs.prior(12, 8)["depth"] == 3.0
    assert costs.prior(28, 8)["depth"] == 5.0
    assert costs.prior(20, 8)["depth"] == 5.0  # a tie: the larger key
    assert costs.prior(4, 8)["depth"] == 3.0
    assert costs.prior(8, 16) is None


def test_round_costs_scale_a_width_past_the_keys_holding_it() -> None:
    # Batches 64 and 256's measured rounds never verified 16: their 8 scaled
    # by 16/8 at 128, the last key holding 16 (12, nearer 16, is held no
    # nearer them than 16), past them too.
    costs = RoundCosts(
        {
            "version": 1,
            "graph": {
                "64": {"verify": {"8": [40.0, 0.0]}},
                "128": {
                    "verify": {"8": [70.0, 0.0], "12": [90.0, 0.0], "16": [112.0, 0.0]}
                },
                "256": {"verify": {"8": [130.0, 0.0]}},
            },
        }
    )
    ratio = 112.0 / 70.0
    assert costs.verify(256, 0, 16) == pytest.approx(130.0 * ratio)
    assert costs.verify(192, 0, 16) == pytest.approx(100.0 * ratio)
    assert costs.verify(128, 0, 16) == pytest.approx(112.0)
    assert costs.verify(320, 0, 16) == pytest.approx(130.0 * ratio)
    assert costs.verify(96, 0, 16) == pytest.approx(55.0 * ratio)
    assert costs.verify(32, 0, 16) == pytest.approx(40.0 * ratio)
    assert costs.verify(320, 0, 12) == pytest.approx(130.0 * 90.0 / 70.0)


def test_round_costs_scale_no_line_below_zero_into_a_cost() -> None:
    """Past the keys holding a width, a line at or below zero (a rising
    line's negative intercept at a short context) is not scaled into a cost:
    the width's own line below zero is read unscaled, and a reference width
    below zero at the key is passed over for the next one held."""
    # 16's line at 128 is -3 ms at context 500: read as is, though 8 is below
    # zero at 256 too (their ratio would price 16 at +0.29 ms).
    costs = RoundCosts(
        {
            "version": 1,
            "graph": {
                "128": {"verify": {"8": [10.0, 1.0], "16": [-4.0, 2.0]}},
                "256": {"verify": {"8": [-2.0, 2.0]}},
            },
        }
    )
    assert costs.verify(256, 500, 16) == pytest.approx(-3.0)
    # 8, the nearest width held at 256, is -1 ms there: 4 scales 16 instead.
    costs = RoundCosts(
        {
            "version": 1,
            "graph": {
                "128": {
                    "verify": {
                        "4": [50.0, 1.0],
                        "8": [70.0, 1.0],
                        "16": [112.0, 1.0],
                    }
                },
                "256": {"verify": {"4": [100.0, 1.0], "8": [-2.0, 2.0]}},
            },
        }
    )
    assert costs.verify(256, 500, 16) == pytest.approx(100.5 * 112.5 / 50.5)


def test_fit_round_costs_reads_f1_off_w0_rounds() -> None:
    """A W=0 round drafts no depth: its cycle is ``F_1``, the one-row
    verify of the roots. The rounds entering W=0 (a drafted tree's verify,
    then a round drafting nothing, whose finalize writes the root alone) and
    leaving it (the roots' verify, then a drafted tree's first step and
    finalize, which no W=0 round runs) are left out, and W=0 holds no cap's
    depth or verify widths."""
    rng = random.Random(1)
    w0 = []
    for ctx in (256, 2048, 4096, 7552):
        for _ in range(30):
            c = ctx + rng.randint(0, 500)
            w0.append({**_round(8, c, 16, 0, cap=0, vcap=16), "cycle": 1.0})
            w0.append(_round(8, c, 1, 0, cap=0, vcap=0))
            leave = _round(8, c, 1, 7, cap=16, vcap=0)
            w0.append({**leave, "cycle": leave["cycle"] + 2.0})
    fitted = fit_round_costs(_records() + w0)
    entry = fitted["graph"]["8"]
    for width in (1, 16):
        a, b = entry["verify"][str(width)]
        assert a == pytest.approx(_f(width, 0.0), abs=1e-6)
        assert b == pytest.approx(1.0, abs=1e-6)
    assert "0" not in entry["caps"] and entry["caps"]["16"]["mix"] == {"16": 1.0}


def test_fit_round_costs_reads_a_falling_line_as_flat() -> None:
    """A round costs no less at a longer context: rounds whose verify falls
    with the context (noise over a short span) fit the median, flat, not a
    line that prices a long context below zero. The depths' rising line
    stands."""
    records = [{"t": "h", "time": 0.0, "config": _CONFIG}]
    for i in range(29):
        ctx = 500 + 25 * i
        for cap in _CAPS:
            r = _round(8, ctx, cap, 3, cap=cap, vcap=cap)
            # F_w falling by 0.5 ms per 1000 tokens of context.
            records.append({**r, "cycle": r["cycle"] - 1.5 * ctx / 1000.0})
    fitted = fit_round_costs(records)
    entry = fitted["graph"]["8"]
    for width in _CAPS:
        # The median round's, at context 850.
        assert entry["verify"][str(width)] == pytest.approx([_f(width, 0) - 0.425, 0])
    assert entry["depth"] == pytest.approx([0.5, 0.1])
    costs = RoundCosts({"version": 1, **fitted})
    assert costs.verify(8, 32000, 16) == pytest.approx(_f(16, 0) - 0.425)


def _file(time: float, *parts: list[dict], **header) -> list[dict]:
    """One :class:`RoundTimer` file started at ``time``: a header (and
    ``header``) and the rounds of ``parts``."""
    rounds = [r for part in parts for r in part if r.get("t") == "r"]
    return [{"t": "h", "time": time, "config": _CONFIG, **header}, *rounds]


def test_fit_round_costs_reads_each_line_from_its_newest_file() -> None:
    """A key's line in more than one file reads its newest file's rounds, of
    those pricing it, whatever order the files are read in: batch 16
    measured again 1.05 times as long reads its new rounds, batch 24's few
    new rounds price nothing, so it reads its old ones, and batch 32
    measured again at cap 4 alone reads its new width 4 and depth and its
    old widths 8 and 16 and their caps' priors."""
    old = _file(1.0, *(_records(key) for key in (8, 16, 24, 32)))
    cap4 = [r for r in _scaled(32, 1.05) if r.get("cap") == 4]
    new = _file(2.0, _scaled(16, 1.05), _scaled(24, 1.05)[1:6], cap4)
    for records in (old + new, new + old):
        fitted = fit_round_costs(records)
        assert sorted(fitted["graph"]["32"]["caps"], key=int) == ["4", "8", "16"]
        costs = RoundCosts({"version": 1, **fitted})
        for key in (8, 16, 24, 32):
            for width in _CAPS:
                scale = 1.05 if key == 16 or (key, width) == (32, 4) else 1.0
                got = costs.verify(key, 2000, width)
                assert got == pytest.approx(scale * _f(width, 2000))
            scale = 1.05 if key in (16, 32) else 1.0
            assert costs.depth(key, 2000) == pytest.approx(scale * _dep(2000))


def test_fit_round_costs_reads_a_file_at_its_batch_sizes_alone() -> None:
    """A file whose header declares its batch sizes prices those keys alone:
    a sweep's larger batches drain through smaller keys' graphs, whose
    rounds there leave those keys' own measured rounds read."""
    old = _file(1.0, *(_records(key) for key in (8, 16, 24, 32)))
    new = _file(2.0, _scaled(32, 1.05), _scaled(8, 1.1), batch_sizes=[32])
    costs = RoundCosts({"version": 1, **fit_round_costs(old + new)})
    assert costs.verify(8, 2000, 8) == pytest.approx(_f(8, 2000))
    assert costs.verify(32, 2000, 8) == pytest.approx(1.05 * _f(8, 2000))


def test_fit_round_costs_refuses_rounds_of_no_or_mixed_configs() -> None:
    """The fit reads files of one config, each from its header."""
    other = {**_CONFIG, "window": 32}
    with pytest.raises(ValueError, match="more than one config"):
        fit_round_costs(_records(8) + _records(16, other))
    for records in (_records(8)[1:], _records(8)[1:] + _records(16)):
        with pytest.raises(ValueError, match="without a header"):
            fit_round_costs(records)


def test_write_round_costs_replaces_the_file_and_loads_its_config(tmp_path) -> None:
    """A fit replaces the file, a server of another config reads none of it
    (naming what differs), and a fit or a file pricing no decode graph is
    refused."""
    cost_dir = str(tmp_path / "cost")
    path = os.path.join(cost_dir, ROUND_COSTS_FILE)
    assert load_round_costs(cost_dir, _CONFIG) is None
    write_round_costs(cost_dir, fit_round_costs(_records(8)))
    write_round_costs(cost_dir, fit_round_costs(_records(16)))
    with open(path) as f:
        data = json.load(f)
    assert sorted(data["graph"]) == ["16"] and data["config"] == _CONFIG
    # A server holds the config's lists as tuples.
    costs = load_round_costs(cost_dir, {"window": 16, "widths": _CAPS})
    assert costs.verify(16, 0, 16) == pytest.approx(_f(16, 0))
    with pytest.raises(ValueError, match=r"window=16, this server runs window=32"):
        load_round_costs(cost_dir, {**_CONFIG, "window": 32})
    with pytest.raises(ValueError, match="platform=None"):
        load_round_costs(cost_dir, {**_CONFIG, "platform": "amd:9.5"})
    # Nothing priced: not written, and not loaded.
    with pytest.raises(ValueError, match="no decode graph"):
        write_round_costs(cost_dir, {"config": _CONFIG, "graph": {}})
    with open(path, "w") as f:
        json.dump({"version": 1, "config": _CONFIG, "graph": {}}, f)
    with pytest.raises(ValueError, match="prices no decode graph"):
        load_round_costs(cost_dir, _CONFIG)
    # Samples round-trip through the JSON lines.
    path = tmp_path / "samples_1.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in _records()) + "\n")
    assert read_round_samples([str(path)]) == _records()


def test_write_round_costs_leaves_the_file_whole_on_a_failed_write(tmp_path) -> None:
    """A write that fails midway leaves the file as it was and no temporary
    file beside it."""
    cost_dir = str(tmp_path)
    path = write_round_costs(cost_dir, fit_round_costs(_records(8)))
    with open(path) as f:
        before = f.read()
    fitted = fit_round_costs(_records(16))
    fitted["graph"]["16"]["samples"] = object()
    with pytest.raises(TypeError):
        write_round_costs(cost_dir, fitted)
    with open(path) as f:
        assert f.read() == before
    assert os.listdir(cost_dir) == [ROUND_COSTS_FILE]


def test_round_timer_closes_its_file(tmp_path) -> None:
    """Leaving a ``with`` block closes the timer's file, its header written;
    closing it again does nothing."""
    with RoundTimer(str(tmp_path), {"config": _CONFIG}) as timer:
        pass
    assert timer._file.closed
    timer.close()
    (header,) = read_round_samples([timer.path])
    assert header["t"] == "h" and header["config"] == _CONFIG


def test_round_timers_of_one_pid_keep_their_own_files(tmp_path, monkeypatch) -> None:
    """Engines in other containers or hosts sharing the sample directory may
    run under one PID: each timer's file stays its own."""
    monkeypatch.setattr(os, "getpid", lambda: 1)
    timers = [RoundTimer(str(tmp_path), {"config": _CONFIG, "sweep": s}) for s in "ab"]
    for timer in timers:
        timer.close()
    assert timers[0].path != timers[1].path
    for timer, sweep in zip(timers, "ab"):
        name = os.path.basename(timer.path)
        assert name.startswith("samples_1_") and name.endswith(".jsonl")
        (header,) = read_round_samples([timer.path])
        assert header["sweep"] == sweep


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_round_timer_writes_a_round_once_the_next_forward_started(tmp_path) -> None:
    """A decode forward's round is written once the next forward's start ran
    on the device: its verify, depths, finalize and gap add up to its cycle.
    A prefill's round is untimed, and so is the decode round it cuts short
    (its finalize reached no next decode forward)."""
    x = torch.randn(512, 512, device="cuda")
    y = torch.empty_like(x)
    timer = RoundTimer(str(tmp_path), {"config": _CONFIG})

    def decode(width: int, depth: int) -> None:
        timer.forward(width, width)
        torch.matmul(x, x, out=y)
        timer.open(bs=8, ext=0, key=8, graph=True, ctx=1000.0, cap=width)
        for _ in range(depth):
            torch.matmul(x, x, out=y)
            timer.depth()
        torch.matmul(x, x, out=y)
        timer.finalized()

    decode(16, 3)
    decode(8, 2)
    timer.open(bs=8, ext=1, key=8, graph=False, ctx=1000.0, cap=8)
    timer.finalized()
    decode(4, 1)
    # Two more forward starts, each once the device ran everything before.
    for _ in range(2):
        torch.cuda.synchronize()
        timer.forward(4, 4)
    timer.close()
    header, *rounds = read_round_samples([timer.path])
    assert header["t"] == "h" and header["config"] == _CONFIG
    assert [(r["vw"], r["vcap"], r["cap"], len(r["ds"])) for r in rounds] == [
        (16, 16, 16, 3),
        (4, 4, 4, 1),
    ]
    for r in rounds:
        assert (r["t"], r["bs"], r["key"], r["ext"], r["graph"]) == ("r", 8, 8, 0, True)
        assert min(r["fwd"], *r["ds"], r["fin"], r["gap"]) >= 0
        parts = r["fwd"] + sum(r["ds"]) + r["fin"] + r["gap"]
        assert r["cycle"] == pytest.approx(parts, abs=1e-3)
