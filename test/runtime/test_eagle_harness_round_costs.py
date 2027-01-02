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


# The default ladder's first keys.
_LADDER = (1, 2, 4, 8, 16, 24, 32)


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


@pytest.mark.parametrize("key", [128, 160, 200, 240])
@pytest.mark.parametrize("context", ["short", "long"])
def test_fit_round_costs_refuses_a_cost_falling_on_a_roofline(
    caplog, key, context
) -> None:
    """Rooflines turning at about 26 at the shorter context and 14 at the
    longer one on the default batch sizes up to 256, one context's cost
    falling by 18% to ``key`` and rising on its roofline from there: the fit
    refuses, naming the two keys of the fall, with no warning."""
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


def test_fit_round_costs_reads_each_line_from_its_fastest_file(caplog) -> None:
    """Of a key's lines of one term in more than one file, the fit reads the
    lowest, whatever order the files are read in, and each cap prior of a
    key the newest file holding it: batch 16 measured again 0.95 times as
    long reads its new lines, batch 24's few new rounds price nothing, and
    batch 32 measured again at cap 4 alone, 1.05 times as long and two
    depths deep, reads its old lines, its new cap 4's prior and its old caps
    8 and 16's. No line is more than ``_OFF_NEIGHBOURS`` above another: no
    warning."""
    old = _file(1.0, *(_records(key) for key in (8, 16, 24, 32)))
    cap4 = [
        {**r, "ds": r["ds"][:2], "cycle": r["cycle"] - r["ds"][2]}
        for r in _scaled(32, 1.05)
        if r.get("cap") == 4
    ]
    new = _file(2.0, _scaled(16, 0.95), _scaled(24, 0.95)[1:6], cap4)
    for records in (old + new, new + old):
        with caplog.at_level(logging.WARNING):
            fitted = fit_round_costs(records)
        assert not caplog.messages
        caps = fitted["graph"]["32"]["caps"]
        assert sorted(caps, key=int) == ["4", "8", "16"]
        assert caps["4"]["depth"] == pytest.approx(2.0)
        assert caps["4"]["mix"] == {"4": 1.0}
        assert caps["8"]["depth"] == pytest.approx(5.0)
        costs = RoundCosts({"version": 1, **fitted})
        for key in (8, 16, 24, 32):
            scale = 0.95 if key == 16 else 1.0
            for width in _CAPS:
                got = costs.verify(key, 2000, width)
                assert got == pytest.approx(scale * _f(width, 2000))
            assert costs.depth(key, 2000) == pytest.approx(scale * _dep(2000))


def test_fit_round_costs_reads_a_file_at_its_batch_sizes_alone() -> None:
    """A file whose header declares its batch sizes prices those keys alone:
    a sweep's larger batches drain through smaller keys' graphs, whose
    rounds there leave those keys' own measured rounds read."""
    old = _file(1.0, *(_records(key) for key in (8, 16, 24, 32)))
    new = _file(2.0, _scaled(32, 0.95), _scaled(8, 0.9), batch_sizes=[32])
    costs = RoundCosts({"version": 1, **fit_round_costs(old + new)})
    assert costs.verify(8, 2000, 8) == pytest.approx(_f(8, 2000))
    assert costs.verify(32, 2000, 8) == pytest.approx(0.95 * _f(8, 2000))


def test_fit_round_costs_keeps_a_roofline_knee_of_one_sweep(caplog) -> None:
    """One sweep of a roofline, 20 * max(1, key / 24) ms at each context on
    the default ladder's first keys, reads as measured, batch 32 at 26.7 ms:
    no shape of the keys' lines tells a knee from a slow key."""
    costs = {k: (20.0 * max(1.0, k / 24),) * 2 for k in _LADDER}
    with caplog.at_level(logging.WARNING):
        fitted = fit_round_costs(_at_two_contexts(costs))
    assert not caplog.messages
    read = RoundCosts({"version": 1, **fitted})
    assert read.verify(32, 1000, 8) == pytest.approx(26.667, abs=1e-3)
    for key, (short, long) in costs.items():
        assert read.verify(key, 1000, 8) == pytest.approx(short)
        assert read.verify(key, 8000, 8) == pytest.approx(long)


@pytest.mark.parametrize("slow_file", [0, 1])
def test_fit_round_costs_reads_a_key_slow_in_one_sweep_from_the_other(
    tmp_path, caplog, slow_file
) -> None:
    """Of two sweeps, one measured batch 16 disturbed, its verify twice as
    slow: each key reads the clean lines, whichever sweep is newer, with a
    warning per width naming batch size 16 and the two files."""
    paths = [str(tmp_path / f"samples_{i}.jsonl") for i in range(2)]
    for i, path in enumerate(paths):
        parts = [
            _slow(k) if (k, i) == (16, slow_file) else _records(k)
            for k in (8, 16, 24, 32)
        ]
        with open(path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in _file(float(i), *parts))
    with caplog.at_level(logging.WARNING):
        fitted = fit_round_costs(read_round_samples(paths))
    costs = RoundCosts({"version": 1, **fitted})
    for key in (8, 16, 24, 32):
        for width in _CAPS:
            assert costs.verify(key, 2000, width) == pytest.approx(_f(width, 2000))
    slow, clean = paths[slow_file], paths[1 - slow_file]
    assert sorted(caplog.messages) == [
        f"EAGLE-Harness round costs: batch size 16's width {w} line in {slow} is "
        f"more than 15% above its line in {clean} (a sweep measured disturbed): "
        "read the lower"
        for w in sorted(str(w) for w in _CAPS)
    ]


def test_fit_round_costs_refuses_a_key_slow_in_both_sweeps() -> None:
    """A key both sweeps measured disturbed reads slow: on a flat cost, the
    key after it is far below it, and the fit refuses, naming those two keys
    to measure again."""
    parts = [_slow(16) if k == 16 else _records(k) for k in (8, 16, 24, 32)]
    records = _file(1.0, *parts) + _file(2.0, *parts)
    with pytest.raises(ValueError, match=r"measure batch sizes \[16, 24\] again"):
        fit_round_costs(records)


def test_fit_round_costs_reads_one_files_lines_as_fitted(caplog) -> None:
    """Of one file, each key's lines read as fitted, with no warning: batch 16
    measured 1.1 times as long reads so, and batch 24 after it, 9% below it,
    is kept."""
    parts = [_scaled(k, 1.1 if k == 16 else 1.0) for k in (8, 16, 24, 32)]
    with caplog.at_level(logging.WARNING):
        fitted = fit_round_costs(_file(1.0, *parts))
    assert not caplog.messages
    costs = RoundCosts({"version": 1, **fitted})
    for key in (8, 16, 24, 32):
        scale = 1.1 if key == 16 else 1.0
        assert costs.verify(key, 2000, 8) == pytest.approx(scale * _f(8, 2000))
        assert costs.depth(key, 2000) == pytest.approx(scale * _dep(2000))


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
    # Samples round-trip through the JSON lines, the header with its path.
    path = tmp_path / "samples_1.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in _records()) + "\n")
    header, *rounds = _records()
    assert read_round_samples([str(path)]) == [{**header, "path": str(path)}, *rounds]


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
