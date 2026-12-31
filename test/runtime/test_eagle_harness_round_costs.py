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

import concurrent.futures
import itertools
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


def _records(key: int = 8, config: dict = _CONFIG) -> list[dict]:
    rng = random.Random(0)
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
    """``key``'s rounds, all twice as slow (no spread to tell by)."""
    return [
        {**r, "cycle": r["cycle"] + _f(r["vw"], r["ctx"])}
        for r in _records(key)
        if r.get("t") == "r"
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


def _fitted(scales: dict[int, float]) -> dict:
    """A run's fit (:func:`fit_round_costs`) of each key's rounds
    ``scales[key]`` times as long as the fixture's."""
    return {
        "config": _CONFIG,
        "graph": {
            str(key): {
                "verify": {str(w): [s * _f(w, 0.0), s] for w in _CAPS},
                "depth": [s * 0.5, s * 0.1],
                "caps": {},
                "samples": 360,
            }
            for key, s in scales.items()
        },
    }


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
    dropped = [m for m in caplog.messages if "dropped key 16's width" in m]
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


def _roofline(key: int) -> float:
    """A roofline's cost per key, over the fixture's: flat up to batch 16,
    then rising half the batch-16 cost every 10 batches."""
    return 1.0 + 0.05 * max(key - 16, 0)


def test_fit_round_costs_keeps_a_roofline_knee(caplog) -> None:
    """Where a roofline turns, the knee is off the line across its
    neighbours' but on both lines of the two keys on either side of it:
    every key is kept. A disturbed knee is on neither: it is dropped."""
    keys = (1, 2, 4, 8, 16, 32, 64, 128)
    with caplog.at_level(logging.WARNING):
        fitted = fit_round_costs(sum((_scaled(k, _roofline(k)) for k in keys), []))
    assert not caplog.messages
    costs = RoundCosts({"version": 1, **fitted})
    for key in keys:
        assert costs.verify(key, 2000, 8) == pytest.approx(_roofline(key) * _f(8, 2000))
    records = []
    for key in keys:
        records += _scaled(key, _roofline(key) * (2.0 if key == 16 else 1.0))
    fitted = fit_round_costs(records)
    assert [k for k, e in fitted["graph"].items() if not e["verify"]] == ["16"]
    assert fitted["graph"]["16"]["depth"] is None
    costs = RoundCosts({"version": 1, **fitted})
    for key in keys:
        if key != 16:
            assert costs.verify(key, 2000, 8) == pytest.approx(
                _roofline(key) * _f(8, 2000)
            )


def test_fit_round_costs_keeps_three_keys_off_each_other(caplog) -> None:
    """Three keys, one of them off, cannot tell which one is: all are kept,
    with a warning."""
    for bad in (8, 16, 24):
        caplog.clear()
        records = []
        for key in (8, 16, 24):
            records += _slow(key) if key == bad else _records(key)
        with caplog.at_level(logging.WARNING):
            fitted = fit_round_costs(records)
        for entry in fitted["graph"].values():
            assert sorted(entry["verify"], key=int) == ["4", "8", "16"]
        assert any("cannot tell which: kept" in m for m in caplog.messages)
        assert not any("dropped" in m for m in caplog.messages)


@pytest.mark.parametrize(
    "keys, shape, slow, scale",
    [
        (_EIGHT, _flat, (24, 32, 40), 2.0),
        (_EIGHT, _flat, (24, 32, 40), 2.5),
        (_EIGHT, _flat, (24, 32, 40), 3.0),
        (_EIGHT, _rising, (8, 16, 24), 2.0),
        (_EIGHT[:6], _flat, (24, 32), 1.5),
    ],
)
def test_fit_round_costs_drops_disturbed_keys_side_by_side(
    keys, shape, slow, scale
) -> None:
    """Keys side by side one run measured disturbed alike are on each
    other's line, off the others': the fewest keys to drop for the rest to
    be on each other's are those, and every clean key is kept."""
    records = []
    for key in keys:
        records += _scaled(key, shape(key) * (scale if key in slow else 1.0))
    fitted = fit_round_costs(records)
    dropped = [int(k) for k, e in fitted["graph"].items() if not e["verify"]]
    assert dropped == list(slow)
    costs = RoundCosts({"version": 1, **fitted})
    for key in keys:
        if key not in slow:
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


def test_write_round_costs_merges_its_configs_rounds_and_loads(tmp_path) -> None:
    """The file merges rounds of its own config alone, a server of another
    config reads none of it (naming what differs), and a fit or a file
    pricing no decode graph is refused."""
    cost_dir = str(tmp_path / "cost")
    path = os.path.join(cost_dir, ROUND_COSTS_FILE)
    assert load_round_costs(cost_dir, _CONFIG) is None
    write_round_costs(cost_dir, fit_round_costs(_records(8)))
    # A fit of the same config as a server holds it (tuples) merges too.
    tuples = {"window": 16, "widths": _CAPS}
    write_round_costs(cost_dir, {**fit_round_costs(_records(16)), "config": tuples})
    with open(path) as f:
        data = json.load(f)
    assert sorted(data["graph"]) == ["16", "8"] and data["config"] == _CONFIG
    costs = load_round_costs(cost_dir, tuples)
    assert costs.verify(8, 0, 16) == pytest.approx(_f(16, 0))
    with pytest.raises(ValueError, match=r"window=16, this server runs window=32"):
        load_round_costs(cost_dir, {**_CONFIG, "window": 32})
    with pytest.raises(ValueError, match="platform=None"):
        load_round_costs(cost_dir, {**_CONFIG, "platform": "amd:9.5"})
    # Another config's rounds replace the file; mixed configs do not fit.
    other = {**_CONFIG, "window": 32}
    write_round_costs(cost_dir, fit_round_costs(_records(24, other)))
    with open(path) as f:
        data = json.load(f)
    assert sorted(data["graph"]) == ["24"] and data["config"] == other
    with pytest.raises(ValueError, match="more than one config"):
        fit_round_costs(_records(8) + _records(16, other))
    with pytest.raises(ValueError, match="without a header"):
        fit_round_costs(_records(8)[1:])
    # Nothing priced: not written, and not loaded.
    with pytest.raises(ValueError, match="no decode graph"):
        write_round_costs(cost_dir, {"config": other, "graph": {}})
    with open(path, "w") as f:
        json.dump({"version": 1, "config": other, "graph": {}}, f)
    with pytest.raises(ValueError, match="prices no decode graph"):
        load_round_costs(cost_dir, other)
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
    assert sorted(os.listdir(cost_dir)) == [
        ROUND_COSTS_FILE,
        f"{ROUND_COSTS_FILE}.lock",
    ]


def test_write_round_costs_writers_at_once_keep_every_key(tmp_path) -> None:
    """Writers at once merge one at a time: every writer's key stays."""
    cost_dir = str(tmp_path)
    keys = [4, 8, 16, 24, 32, 40, 48, 56]
    fits = [fit_round_costs(_records(key)) for key in keys]
    with concurrent.futures.ThreadPoolExecutor(len(fits)) as pool:
        list(pool.map(lambda fitted: write_round_costs(cost_dir, fitted), fits))
    with open(os.path.join(cost_dir, ROUND_COSTS_FILE)) as f:
        assert sorted(json.load(f)["graph"], key=int) == [str(key) for key in keys]


def test_write_round_costs_checks_merged_keys_against_their_neighbours(
    tmp_path,
) -> None:
    """One run's fit checks its keys against each other alone; the file's
    reader checks them all. A disturbed run of one key, written as it ran,
    reads between the file's keys, as one run of them all reads it; a run
    whose fit dropped a key's lines keeps the file's."""
    header = {"t": "h", "time": 0.0, "config": _CONFIG}
    widths = ["width 4", "width 8", "width 16"]
    cost_dir = str(tmp_path / "split")
    write_round_costs(
        cost_dir, fit_round_costs(_records(8) + _records(24) + _records(32))
    )
    write_round_costs(cost_dir, fit_round_costs([header, *_slow(16)]))
    with open(os.path.join(cost_dir, ROUND_COSTS_FILE)) as f:
        written = json.load(f)["graph"]["16"]["verify"]
    assert sorted(written, key=int) == ["4", "8", "16"]
    costs = load_round_costs(cost_dir, _CONFIG)
    one = fit_round_costs(_records(8) + _slow(16) + _records(24) + _records(32))
    once = RoundCosts({"version": 1, **one}).verify(16, 2000, 8)
    assert costs.verify(16, 2000, 8) == pytest.approx(once)
    assert once == pytest.approx(_f(8, 2000))
    assert costs.passed_over == {16: widths}
    cost_dir = str(tmp_path / "again")
    clean = fit_round_costs(sum((_records(key) for key in (8, 16, 24, 32)), []))
    write_round_costs(cost_dir, clean)
    write_round_costs(cost_dir, one)
    with open(os.path.join(cost_dir, ROUND_COSTS_FILE)) as f:
        assert json.load(f)["graph"]["16"]["verify"] == clean["graph"]["16"]["verify"]
    assert sorted(clean["graph"]["16"]["verify"], key=int) == ["4", "8", "16"]
    assert load_round_costs(cost_dir, _CONFIG).passed_over == {}


def test_round_costs_read_a_key_measured_again_off_its_neighbours_as_before(
    tmp_path,
) -> None:
    """A disturbed run of one key the file holds (too few keys to check
    itself) is written as it ran, the lines it replaces kept as the key's
    ``prev``: off their neighbours', its new lines read those. Disturbed
    again, the key still reads its clean lines; measured again within its
    neighbours', its new ones."""
    cost_dir = str(tmp_path)
    clean = fit_round_costs(sum((_records(key) for key in (8, 16, 24, 32)), []))
    write_round_costs(cost_dir, clean)
    for scale in (2.0, 3.0):
        write_round_costs(cost_dir, fit_round_costs(_scaled(32, scale)))
        with open(os.path.join(cost_dir, ROUND_COSTS_FILE)) as f:
            entry = json.load(f)["graph"]["32"]
        assert entry["depth"] == pytest.approx([0.5 * scale, 0.1 * scale])
        assert entry["prev"]["depth"] == pytest.approx([0.5, 0.1])
        assert entry["prev"]["verify"] == clean["graph"]["32"]["verify"]
        costs = load_round_costs(cost_dir, _CONFIG)
        assert costs.verify(32, 2000, 8) == pytest.approx(_f(8, 2000))
        assert costs.depth(32, 2000) == pytest.approx(_dep(2000))
        assert costs.passed_over == {32: ["width 4", "width 8", "width 16", "depth"]}
    write_round_costs(cost_dir, fit_round_costs(_scaled(32, 1.1)))
    costs = load_round_costs(cost_dir, _CONFIG)
    assert costs.verify(32, 2000, 8) == pytest.approx(1.1 * _f(8, 2000))
    assert costs.passed_over == {}


def test_round_costs_pass_over_disturbed_keys_side_by_side(tmp_path) -> None:
    """Two disturbed keys side by side past the file's last: the first throws
    the clean key beside it off, which is on its other neighbours' line, so
    the disturbed ones are passed over, in one run's fit as in the file, and
    the clean keys read their own costs."""
    header = {"t": "h", "time": 0.0, "config": _CONFIG}
    clean = sum((_records(key) for key in (8, 16, 24, 32)), [])
    fitted = fit_round_costs(clean + _slow(40) + _slow(48))
    assert fitted["graph"]["40"]["verify"] == fitted["graph"]["48"]["verify"] == {}
    for key in ("8", "16", "24", "32"):
        assert sorted(fitted["graph"][key]["verify"], key=int) == ["4", "8", "16"]
    cost_dir = str(tmp_path)
    write_round_costs(cost_dir, fit_round_costs(clean))
    write_round_costs(cost_dir, fit_round_costs([header, *_slow(40), *_slow(48)]))
    costs = load_round_costs(cost_dir, _CONFIG)
    for key in (8, 16, 24, 32, 40, 48):
        assert costs.verify(key, 2000, 8) == pytest.approx(_f(8, 2000))
    widths = ["width 4", "width 8", "width 16"]
    assert costs.passed_over == {40: widths, 48: widths}


@pytest.mark.parametrize(
    "keys, shape, slow, scale",
    [
        (_LADDER, _flat, (8, 16, 24), 2.0),
        (_EIGHT, _rising, (8, 16, 24), 2.0),
        (_EIGHT, _flat, (24, 32, 40), 2.5),
        (_EIGHT, _flat, (32, 40, 48), 2.0),
        (_EIGHT[:6], _flat, (24, 32), 2.0),
    ],
)
def test_round_costs_read_a_disturbed_pass_over_keys_the_file_holds_as_before(
    tmp_path, caplog, keys, shape, slow, scale
) -> None:
    """A disturbed pass over keys side by side the file holds is written as
    it ran; its keys, on each other's line, are off the others': they read
    their ``prev`` lines, and every other key its own."""
    cost_dir = str(tmp_path)
    clean = sum((_scaled(key, shape(key)) for key in keys), [])
    write_round_costs(cost_dir, fit_round_costs(clean))
    disturbed = sum((_scaled(key, scale * shape(key)) for key in slow), [])
    write_round_costs(cost_dir, fit_round_costs(disturbed))
    with caplog.at_level(logging.WARNING):
        costs = load_round_costs(cost_dir, _CONFIG)
    for key in keys:
        assert costs.verify(key, 2000, 8) == pytest.approx(shape(key) * _f(8, 2000))
        assert costs.depth(key, 2000) == pytest.approx(shape(key) * _dep(2000))
    terms = ["width 4", "width 8", "width 16", "depth"]
    assert costs.passed_over == {key: terms for key in slow}
    assert not any("cannot tell" in m for m in caplog.messages)


def test_round_costs_read_disturbed_keys_side_by_side_anywhere_as_before(
    tmp_path,
) -> None:
    """A pass over one to four keys side by side anywhere on a ladder of 7
    to 19 keys, flat or rising, disturbed 1.5 to 3 times as slow: every key
    reads its clean lines, the pass's keys their ``prev``."""
    terms = ["width 4", "width 8", "width 16", "depth"]
    runs = itertools.product((32, 64, 128), (_flat, _rising), (1.5, 2.0, 3.0))
    for n, (top, shape, scale) in enumerate(runs):
        keys = [1, 2, 4, *range(8, top + 1, 8)]
        clean = {key: shape(key) for key in keys}
        for size, first in itertools.product(range(1, 5), range(len(keys))):
            slow = keys[first : first + size]
            if len(slow) < size:
                continue
            cost_dir = str(tmp_path / f"{n}_{size}_{first}")
            write_round_costs(cost_dir, _fitted(clean))
            write_round_costs(cost_dir, _fitted({k: scale * clean[k] for k in slow}))
            costs = load_round_costs(cost_dir, _CONFIG)
            for key in keys:
                assert costs.verify(key, 2000, 8) == pytest.approx(
                    clean[key] * _f(8, 2000)
                )
            assert costs.passed_over == {key: terms for key in slow}


def test_round_costs_read_a_new_disturbed_key_beside_one_measured_again(
    tmp_path,
) -> None:
    """A disturbed pass over a key new to the file (no ``prev``) and one it
    holds: the new key reads between its neighbours, the other its
    ``prev``."""
    cost_dir = str(tmp_path)
    clean = sum((_records(key) for key in _EIGHT if key != 24), [])
    write_round_costs(cost_dir, fit_round_costs(clean))
    write_round_costs(cost_dir, fit_round_costs(_scaled(24, 2.0) + _scaled(32, 2.0)))
    costs = load_round_costs(cost_dir, _CONFIG)
    for key in _EIGHT:
        assert costs.verify(key, 2000, 8) == pytest.approx(_f(8, 2000))
    assert sorted(costs.passed_over) == [24, 32]


def test_write_round_costs_keeps_the_lines_read_as_prev(tmp_path) -> None:
    """Keys the file reads their ``prev`` for, measured disturbed again, keep
    it: the line a key measured again replaces is kept as its ``prev`` only
    where the file read it."""
    cost_dir = str(tmp_path)
    keys = (8, 16, 24, 32)
    clean = fit_round_costs(sum((_records(key) for key in keys), []))
    write_round_costs(cost_dir, clean)
    for scale in (2.0, 2.1):
        pass_ = fit_round_costs(_scaled(24, scale) + _scaled(32, scale))
        write_round_costs(cost_dir, pass_)
        with open(os.path.join(cost_dir, ROUND_COSTS_FILE)) as f:
            graph = json.load(f)["graph"]
        for key in ("24", "32"):
            assert graph[key]["verify"] == pass_["graph"][key]["verify"]
            assert graph[key]["prev"]["verify"] == clean["graph"][key]["verify"]
        costs = load_round_costs(cost_dir, _CONFIG)
        for key in keys:
            assert costs.verify(key, 2000, 8) == pytest.approx(_f(8, 2000))
        assert sorted(costs.passed_over) == [24, 32]


def test_write_round_costs_keeps_a_ladder_measured_again_in_split_passes(
    tmp_path,
) -> None:
    """Measured again 0.7 times as long (other software or another GPU of
    the config), a ladder split into round passes keeps every key's new
    lines, whatever order the passes write in."""
    keys = [8, 16, 24, 32, 40, 48, 56, 64]
    passes = [[8, 16, 24], [32, 40, 48], [56, 64]]
    old = fit_round_costs(sum((_records(key) for key in keys), []))
    new = [fit_round_costs(sum((_scaled(k, 0.7) for k in p), [])) for p in passes]
    fitted = {k: e for n in new for k, e in n["graph"].items()}
    for order in itertools.permutations(range(len(passes))):
        cost_dir = str(tmp_path / "".join(map(str, order)))
        write_round_costs(cost_dir, old)
        for i in order:
            write_round_costs(cost_dir, new[i])
        with open(os.path.join(cost_dir, ROUND_COSTS_FILE)) as f:
            graph = json.load(f)["graph"]
        for key in keys:
            for term in ("verify", "depth"):
                assert graph[str(key)][term] == fitted[str(key)][term]
        costs = load_round_costs(cost_dir, _CONFIG)
        assert costs.passed_over == {}
        for key in keys:
            assert costs.verify(key, 2000, 8) == pytest.approx(0.7 * _f(8, 2000))
            assert costs.depth(key, 2000) == pytest.approx(0.7 * _dep(2000))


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
