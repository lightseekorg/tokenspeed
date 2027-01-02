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

"""EAGLE-Harness round costs: what one serving round costs, which an online
verify width controller prices each verify cap with.

A round is one cycle of the forward's stream, ``F_w(ctx) + D * dep(ctx)``:
the verify forward at graph width ``w`` with everything a round runs
whatever its depth, plus ``D`` draft depths (none in a W=0 round), each a
line ``a + b * ctx / 1000`` (ms) in the batch's mean context per decode graph
key. They are fitted from serving's own rounds (every cap's, run in turn by
a sweep of the verify caps and timed by :class:`RoundTimer`):
the per-stage costs (:mod:`cost`) miss the cycle's fixed part (1 to 11 ms on
MI355X) and price a draft step as growing with the context about twice as
fast as the rounds show (batches of 1 to 128 on MI355X). Rounds that another
job on the host disturbed are left out.

The device policy still picks each round's depth and ``verify_num`` from the
per-stage costs, as EAGLE-4 does: it reads them only as ratios (the verify's
cost over a draft step's, and the verify widths' to the first) through the
tiers and thresholds EAGLE-4 tuned on them. The two models never price the
same thing: the controller prices a cap by the depths and verify widths the
policy's rounds at it ran, each at its fitted cost. A steeper per-stage slope
can make the policy draft shallower at long contexts, as it does without the
controller; the controller then measures those rounds as they ran.

``<speculative-data-path>/cost/round_costs.json``::

    {"version": 1, "config": {...}, "graph": {"<bs>": entry, ...}}

    entry: {"verify": {"<w>": [a, b], ...}, "depth": [a, b] or null,
            "caps": {"<C>": {"depth": mean depth, "mix": {"<w>": share}}},
            "samples": rounds fitted}

``config``: what the measuring server ran (window, models, draft shape,
compute intensity, platform, TP, dtypes, backends, decode graphs; the sweep's
:class:`RoundTimer` header holds it); a server of another config reads none
of the file. ``caps``: the measured rounds' depth and verify widths per
verify cap, the controller's priors.

One fit reads every sample file of one config and replaces the file: a
key's line (and cap prior) in more than one file reads its newest file's
rounds (of those pricing it), and a file declaring its batch sizes prices
those alone. Per line (a verify width's or the depth's), a key off its
neighbours' lines (a roofline's knee is on both lines of the keys either
side of it) was measured disturbed. If one key is clearly the one whose
drop leaves the rest on each other's, that key's line is dropped (it reads
between its neighbours); with three or four keys and no such key, or where
that key, the only one off, reads fast where it is off, between and near the
lines of the two keys on either side there, on the line after it elsewhere
(or on the line before it, the line after it rising across that line by the
next key, with each key past it rising, along it or above it), and neither it
nor the two keys after it far below the key before, the lines are kept (a
knee or a wiggle cannot be told); so are they where the keys off are of two
side by side, each on the line of the two keys beyond it, those lines
crossing between them at each context either key, or an end key beside them,
is off (a roofline turning there) and at one at least, and no key far below
the one before it (a cost does not fall with the batch). Otherwise the fit
refuses, naming the keys to measure again and, where one key only is beyond
such a pair, another batch size near it to measure should they read alike.
Whatever lines are kept, the fit refuses where a key's is far below the one
before it at a context (a cost does not fall with the batch), naming those
two keys to measure again.

The file is not a ``verify_calibration.VerifyCalibrationCache``: that cache
is filled at boot, under a digest of the whole runtime (the weight files and
every installed module, so any code change misses it), and a server whose
digest misses silently measures again. Round costs come from a separate
sweep a server cannot redo at boot, fit from every sample file of one
config, and keep that config in plain, so a server of another config is
told what differs. The file is published as that cache publishes its own: a
synced temporary file in the same directory, renamed over it.
"""

from __future__ import annotations

import bisect
import collections
import json
import logging
import os
import statistics
import time
import uuid
from collections.abc import Iterable

import torch

__all__ = [
    "ROUND_COSTS_FILE",
    "ROUND_SAMPLES_DIR",
    "ROUND_SAMPLES_PREFIX",
    "RoundCosts",
    "RoundTimer",
    "fit_round_costs",
    "load_round_costs",
    "read_round_samples",
    "round_samples",
    "write_round_costs",
]

logger = logging.getLogger(__name__)

ROUND_COSTS_FILE = "round_costs.json"
# Where a measurement run's RoundTimer files go, under its run directory.
ROUND_SAMPLES_DIR = "test/round"
ROUND_SAMPLES_PREFIX = "samples_"
_VERSION = 1
# A fitted line needs this many samples: per-depth times, and rounds per width.
_MIN_DEPTH_SAMPLES = 20
_MIN_WIDTH_SAMPLES = 10
# Rounds whose host gap exceeds this (ms) stalled on something else.
_MAX_GAP_MS = 5.0
# A round whose slowest depth exceeds its median depth by this factor was
# disturbed (another job on the host or device): its depths run the same
# kernels at one context.
_DISTURBED_DEPTH = 1.3
# A key's line further than this off the line across the keys beside it (at
# the anchor contexts, see _off_keys) was measured while disturbed.
_OFF_NEIGHBOURS = 0.15
# A key on a line can read off it by up to this much (relative) from the
# fit's rounding.
_ROUNDING = 1e-9
_ANCHOR_CTX = (1000.0, 4000.0)


def _line(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """``(a, b)`` of ``y = a + b * x / 1000`` by least squares, refitted
    three times without the points beyond four scaled MADs of the median
    residual (slow rounds are one-sided: they pull the line up, off the clean
    rounds); the median (``b = 0``) when ``x`` spans under 500 or the slope
    falls (a round costs no less at a longer context: a falling slope is
    noise, and extrapolated it prices long contexts below zero)."""
    x = [v / 1000.0 for v in xs]
    keep = list(range(len(ys)))
    a = b = 0.0
    for _ in range(3):
        kx = [x[i] for i in keep]
        ky = [ys[i] for i in keep]
        flat = max(kx) - min(kx) < 0.5
        if not flat:
            mx, my = statistics.fmean(kx), statistics.fmean(ky)
            sxx = sum((v - mx) ** 2 for v in kx)
            b = sum((u - mx) * (v - my) for u, v in zip(kx, ky)) / sxx
            a = my - b * mx
            flat = b < 0
        if flat:
            a, b = statistics.median(ky), 0.0
        res = [ys[i] - (a + b * x[i]) for i in range(len(ys))]
        kres = [res[i] for i in keep]
        med = statistics.median(kres)
        mad = statistics.median(abs(r - med) for r in kres) + 1e-6
        new = [i for i in range(len(ys)) if abs(res[i] - med) < 4 * 1.4826 * mad]
        if len(new) < 2:
            break
        keep = new
    return a, b


class RoundCosts:
    """Fitted round costs (``round_costs.json``), read per key: a key the
    file does not hold reads the line between its nearest held keys. Past
    the keys holding a width (a large batch's measured rounds rarely
    verify the window: its device policy verifies narrower), the width
    reads another width the last key holding it holds, the one held nearest
    the key (on a tie, the nearest width), scaled by the two widths' ratio
    at that last key; with none held nearer the key, that last key's line.
    A reference width at or below zero there or at the key is passed over,
    and a width at or below zero at that last key reads that line unscaled:
    no ratio turns a line pricing nothing into a cost."""

    def __init__(self, data: dict) -> None:
        if data.get("version") != _VERSION:
            raise ValueError(
                f"EAGLE-Harness round costs version {data.get('version')}, "
                f"expected {_VERSION}"
            )
        graph = data.get("graph", {})
        self._entries = {int(k): v for k, v in graph.items()}
        # Each width's and the depth's lines per key, and the keys holding
        # them and each cap's priors, ascending: the entries never change,
        # and a plan reads them many times.
        lines = {term: _lines(graph, term) for term in _terms(graph)}
        self._depth = lines.pop("depth")
        self._verify = {int(t): v for t, v in lines.items() if v}
        self._verify_held = {w: sorted(v) for w, v in self._verify.items()}
        self._depth_held = sorted(self._depth)
        priors = collections.defaultdict(list)
        for key, entry in sorted(self._entries.items()):
            for cap in entry.get("caps", {}):
                priors[int(cap)].append(key)
        self._prior_held: dict[int, list[int]] = dict(priors)

    @staticmethod
    def _term(
        key: int, lines: dict[int, list], held: list[int]
    ) -> tuple[float, float] | None:
        """The line at ``key``, interpolated linearly in the key between the
        ``held`` keys (ascending) of ``lines``."""
        if not held:
            return None
        i = bisect.bisect_left(held, key)
        if i < len(held) and held[i] == key:
            return tuple(lines[key])
        if i == 0 or i == len(held):
            return tuple(lines[held[min(i, len(held) - 1)]])
        lo, hi = held[i - 1], held[i]
        t = (key - lo) / (hi - lo)
        (a0, b0), (a1, b1) = lines[lo], lines[hi]
        return a0 + t * (a1 - a0), b0 + t * (b1 - b0)

    def _held(self, width: int) -> list[int]:
        return self._verify_held.get(width, [])

    def _verify_line(self, key: int, ctx: float, width: int) -> float:
        line = self._term(key, self._verify[width], self._held(width))
        return line[0] + line[1] * ctx / 1000.0

    def verify(self, key: int, ctx: float, width: int) -> float | None:
        """``F_width`` (ms) at mean context ``ctx`` (None: never measured)."""
        held = self._held(width)
        if not held:
            return None
        if held[0] <= key <= held[-1]:
            return self._verify_line(key, ctx, width)
        edge = held[-1] if key > held[-1] else held[0]
        # The edge's line, which the key reads unscaled; at or below zero it
        # prices nothing, and no ratio to another width makes it.
        at_edge = self._verify_line(edge, ctx, width)
        if at_edge <= 0:
            return at_edge
        # Per width the edge holds: how far short of the key its keys stop.
        short = {}
        for w, ref_held in self._verify_held.items():
            if w != width and edge in self._verify[w]:
                short[w] = max(ref_held[0] - key, key - ref_held[-1], 0)
        for ref in sorted(short, key=lambda w: (short[w], abs(w - width))):
            if short[ref] >= abs(key - edge):
                break
            # A reference width scales the key only where it prices a round
            # at both the edge and the key; else the next one held nearest.
            base = self._verify_line(edge, ctx, ref)
            at_key = self._verify_line(key, ctx, ref)
            if base > 0 and at_key > 0:
                return at_key * (at_edge / base)
        return at_edge

    def depth(self, key: int, ctx: float) -> float | None:
        """One draft depth (ms) at mean context ``ctx``."""
        line = self._term(key, self._depth, self._depth_held)
        return None if line is None else line[0] + line[1] * ctx / 1000.0

    def prior(self, key: int, cap: int) -> dict | None:
        """The nearest held key's measured ``{"depth", "mix"}`` at ``cap``."""
        held = self._prior_held.get(cap)
        if not held:
            return None
        nearest = min(held, key=lambda k: (abs(k - key), -k))
        return self._entries[nearest]["caps"][str(cap)]


def load_round_costs(cost_dir: str, config: dict) -> RoundCosts | None:
    """``<cost_dir>/round_costs.json`` for a server running ``config``
    (None: none).

    Raises:
        ValueError: The file is of another version or config, or prices nothing.
    """
    path = os.path.join(cost_dir, ROUND_COSTS_FILE)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    costs = RoundCosts(data)
    # As the file holds it: JSON has no tuples.
    config = json.loads(json.dumps(config))
    measured = data.get("config") or {}
    differ = sorted(
        k for k in config.keys() | measured.keys() if config.get(k) != measured.get(k)
    )
    if differ:
        raise ValueError(
            f"{path} was measured with "
            + ", ".join(f"{k}={measured.get(k)!r}" for k in differ)
            + ", this server runs "
            + ", ".join(f"{k}={config.get(k)!r}" for k in differ)
        )
    if not data.get("graph"):
        raise ValueError(f"{path} prices no decode graph")
    return costs


def write_round_costs(cost_dir: str, fitted: dict) -> str:
    """Write ``fitted`` (:func:`fit_round_costs`) as the round costs file,
    replacing any there.

    Raises:
        ValueError: ``fitted`` prices no decode graph.
    """
    if not fitted["graph"]:
        raise ValueError("EAGLE-Harness round costs: no decode graph's rounds fitted")
    path = os.path.join(cost_dir, ROUND_COSTS_FILE)
    data = {"version": _VERSION, "config": fitted["config"], "graph": fitted["graph"]}
    os.makedirs(cost_dir, exist_ok=True)
    # Writers in other containers or hosts may run under the same PID.
    tmp = f"{path}.{uuid.uuid4().hex}"
    try:
        with open(tmp, "w") as f:
            json.dump(data, f, indent=1, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        # Gone once renamed; a failed write leaves none behind.
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def read_round_samples(paths: Iterable[str]) -> list[dict]:
    """The records of :class:`RoundTimer` files."""
    records = []
    for path in paths:
        with open(path) as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    return records


def _runs(records: Iterable[dict]) -> list[tuple[dict | None, list[dict]]]:
    """Each :class:`RoundTimer` file's header and rounds in ``records``, in
    timing order: each file starts with its header (None: rounds before
    any header)."""
    runs: list[tuple[dict | None, list[dict]]] = [(None, [])]
    for r in records:
        if r.get("t") == "h":
            runs.append((r, []))
        elif r.get("t") == "r":
            runs[-1][1].append(r)
    return [run for run in runs if run[0] is not None or run[1]]


def _disturbed(rounds: list[dict]) -> list[bool]:
    """Per round of one :class:`RoundTimer` file, in timing order: was it
    disturbed? A decode graph round (no prefill) of two or more depths by
    their spread (``_DISTURBED_DEPTH``); any other round if the nearest such
    round on either side was. An eager or prefill round's depths, launched
    from the host, spread on their own: they tell nothing."""
    own = [
        (
            max(r["ds"]) > _DISTURBED_DEPTH * statistics.median(r["ds"])
            if len(r["ds"]) > 1 and r["graph"] and not r["ext"]
            else None
        )
        for r in rounds
    ]
    out = list(own)
    for order in (range(len(own)), range(len(own) - 1, -1, -1)):
        last = False
        for i in order:
            if own[i] is not None:
                last = own[i]
            elif last:
                out[i] = True
    return [bool(x) for x in out]


def round_samples(records: Iterable[dict]) -> list[dict]:
    """The timed rounds a cycle fit reads: decode graph rounds (no prefill)
    of their padded batch's live size whose host gap is short and that were
    not disturbed (:func:`_disturbed`, per file: another run's rounds tell
    nothing), none entering or leaving W=0."""
    rounds, disturbed = [], []
    for _, run in _runs(records):
        rounds += run
        disturbed += _disturbed(run)
    out = []
    for r, was_disturbed in zip(rounds, disturbed):
        if was_disturbed or r["ext"] or not r["graph"] or r["bs"] != r["key"]:
            continue
        if r["bs"] == 0 or r["gap"] > _MAX_GAP_MS:
            continue
        width, depths = r["vw"], r["ds"]
        if width <= 0:
            continue
        if r.get("cap") == 0 and width > 1:
            # Entering W=0: a drafted tree's verify, then a round drafting
            # nothing, whose finalize writes the root alone.
            continue
        if r.get("cap") and r.get("vcap") == 0:
            # Leaving W=0: the roots' verify, then a drafted tree's first
            # step and finalize, which no W=0 round runs.
            continue
        out.append(
            dict(
                key=r["key"],
                ctx=r["ctx"],
                width=width,
                depth=len(depths),
                ds=depths,
                cycle=r["cycle"],
                cap=r.get("cap"),
                vcap=r.get("vcap"),
            )
        )
    return out


def _entry(rows: list[dict]) -> dict | None:
    """One key's entry (see the module) from its samples
    (:func:`round_samples`): ``dep`` from every per-depth time, and ``F_w``
    from each round's cycle less its depths (None: too few rounds)."""
    dx = [s["ctx"] for s in rows for _ in s["ds"]]
    dy = [d for s in rows for d in s["ds"]]
    if len(dy) < _MIN_DEPTH_SAMPLES:
        return None
    entry = {"depth": list(_line(dx, dy)), "verify": {}, "caps": {}}
    for width, n in collections.Counter(s["width"] for s in rows).items():
        if n < _MIN_WIDTH_SAMPLES:
            continue
        sel = [s for s in rows if s["width"] == width]
        entry["verify"][str(width)] = list(
            _line(
                [s["ctx"] for s in sel],
                [s["cycle"] - sum(s["ds"]) for s in sel],
            )
        )
    if not entry["verify"]:
        return None
    caps = collections.defaultdict(lambda: {"depths": [], "widths": []})
    for s in rows:
        if s["cap"]:
            caps[s["cap"]]["depths"].append(s["depth"])
        if s["vcap"]:
            caps[s["vcap"]]["widths"].append(s["width"])
    for cap, seen in caps.items():
        if not seen["depths"] or not seen["widths"]:
            continue
        mix = collections.Counter(seen["widths"])
        entry["caps"][str(cap)] = {
            "depth": statistics.fmean(seen["depths"]),
            "mix": {str(w): n / len(seen["widths"]) for w, n in mix.items()},
        }
    entry["samples"] = len(rows)
    return entry


def fit_round_costs(records: list[dict]) -> dict:
    """Fit round costs (the ``round_costs.json`` layout, see the module) from
    the records of :class:`RoundTimer` files of one config: each key's line
    and cap prior from the rounds of its newest file (by header time; of
    those pricing it, :func:`_entry`; of a header's ``batch_sizes``, its
    keys alone), then each line's key off its neighbours' dropped
    (:func:`_drop_one_off`).

    Raises:
        ValueError: Rounds without a header; files of more than one config
            (their headers'); or lines off their neighbours' that no one
            key's drop leaves on each other's.
    """
    runs = _runs(records)
    if not runs or runs[0][0] is None:
        raise ValueError("EAGLE-Harness round samples without a header (config)")
    config = runs[0][0].get("config")
    if any(header.get("config") != config for header, _ in runs):
        raise ValueError("EAGLE-Harness round samples of more than one config")
    # Newest first; of two files of one time, the later one.
    order = sorted(range(len(runs)), key=lambda i: (runs[i][0]["time"], i))
    graph = {}
    for header, rounds in (runs[i] for i in reversed(order)):
        # A sweep's larger batches drain through smaller keys' graphs.
        declared = header.get("batch_sizes")
        by_key = collections.defaultdict(list)
        for s in round_samples([header, *rounds]):
            if not declared or s["key"] in declared:
                by_key[s["key"]].append(s)
        for key, rows in by_key.items():
            if entry := _entry(rows):
                held = graph.setdefault(key, {**entry, "verify": {}, "caps": {}})
                for part in ("verify", "caps"):
                    held[part] = entry[part] | held[part]
    fitted = {"config": config, "graph": {str(k): graph[k] for k in sorted(graph)}}
    _drop_one_off(fitted["graph"])
    return fitted


def _terms(graph: dict[str, dict]) -> list[str]:
    """The line terms ``graph``'s entries hold: each verify width (its
    ``"<w>"``), ascending, then ``"depth"``."""
    widths = {w for e in graph.values() for w in e["verify"]}
    return sorted(widths, key=int) + ["depth"]


def _lines(graph: dict[str, dict], term: str) -> dict[int, list]:
    """``term``'s line (:func:`_terms`) per key of ``graph`` holding one,
    ascending."""
    out = {}
    for key, entry in sorted(graph.items(), key=lambda item: int(item[0])):
        line = entry.get("depth") if term == "depth" else entry["verify"].get(term)
        if line:
            out[int(key)] = line
    return out


def _nodes(graph: dict[str, dict], term: str) -> list[tuple]:
    """``term``'s lines (:func:`_lines`) as :func:`_drop_one_off` holds them:
    ``(key, values at the anchor contexts)``, ascending."""
    return [
        (key, tuple(line[0] + line[1] * c / 1000.0 for c in _ANCHOR_CTX))
        for key, line in _lines(graph, term).items()
    ]


def _on_at(m: tuple, a: tuple, b: tuple) -> list[bool]:
    """Per anchor context, whether ``m``'s line is within ``_OFF_NEIGHBOURS``
    of the line across ``a``'s and ``b``'s (past them too) there; a line at
    or below zero there (pricing nothing) holds none. Nodes as
    :func:`_drop_one_off` holds them: ``(key, values at the anchor
    contexts)``."""
    return [
        ref > 0 and abs(ym / ref - 1) <= _OFF_NEIGHBOURS
        for ym, ref in zip(m[1], _at(m[0], a, b))
    ]


def _on(m: tuple, a: tuple, b: tuple) -> bool:
    """Whether ``m``'s line is on the line across ``a``'s and ``b``'s at each
    anchor context (:func:`_on_at`)."""
    return all(_on_at(m, a, b))


def _at(key: int, a: tuple, b: tuple) -> list[float]:
    """The line across ``a``'s and ``b``'s (past them too) at ``key``, per
    anchor context (nodes as :func:`_on`)."""
    t = (key - a[0]) / (b[0] - a[0])
    return [(1 - t) * ya + t * yb for ya, yb in zip(a[1], b[1])]


def _below(m: tuple, a: tuple, b: tuple) -> bool:
    """Whether ``m``'s line is below the line across ``a``'s and ``b``'s
    (past them too; by more than ``_ROUNDING``) at every anchor context it
    is off that line (:func:`_on_at`; a context it is on, as on a short
    context's flat cost, does not tell), or, on it at each, at every anchor
    context (nodes as :func:`_on`)."""
    on = _on_at(m, a, b)
    return all(
        ym < y * (1 - _ROUNDING)
        for ym, y, o in zip(m[1], _at(m[0], a, b), on)
        if not o or all(on)
    )


def _knee(nodes: list[tuple], i: int) -> bool:
    """Whether, at every anchor context, the ``i``-th of ``nodes`` is not
    below the key before it by more than ``_OFF_NEIGHBOURS``, nor either of
    the two keys after it below the one before it by more than that (a cost
    does not fall with the batch), and, at a context it is off the line
    across its neighbours' (:func:`_on_at`), between the lines of the two
    keys before it and the two after it (past them, within ``_ROUNDING``),
    with the line after it within twice ``_OFF_NEIGHBOURS`` of its value and
    it within that of the line before it, as a roofline's knee is; at a
    context it is on that line (as on a short context's flat cost), the line
    after it is within ``_OFF_NEIGHBOURS`` of its value (within
    ``_ROUNDING``), or, with it on the line before it and the line after it
    rising across that line by the next key (as a roofline turning at
    another batch there: the next key not below that line or its value,
    within ``_ROUNDING``, each of the two keys past the line after it up
    over half the way from the key before it to the line across the two
    keys before it, as a roofline keeps rising past its turn, and the first
    on the line after it or, with the next key on the line before it, above
    it by ``_OFF_NEIGHBOURS`` at least (within ``_ROUNDING``), with the key
    after it on the line across those two), below its value by more than
    ``_OFF_NEIGHBOURS`` and not more than twice that. Where the line before
    it reads below the key before it (read on across a gap in the batch
    sizes), it is within ``_OFF_NEIGHBOURS`` of that key and the line after
    it rises by more than ``_OFF_NEIGHBOURS`` of its value to the next key,
    that line may instead be within twice ``_OFF_NEIGHBOURS`` of its
    value."""
    if not 2 <= i < len(nodes) - 2:
        return False
    key, ys = nodes[i]
    left, right = _at(key, *nodes[i - 2 : i]), _at(key, *nodes[i + 1 : i + 3])
    on = _on_at(nodes[i], nodes[i - 1], nodes[i + 1])
    on_left = _on_at(nodes[i], *nodes[i - 2 : i])
    left_next = _at(nodes[i + 1][0], *nodes[i - 2 : i])
    next_on_left = _on_at(nodes[i + 1], *nodes[i - 2 : i])
    # Per context: whether each of the two keys past the line after it is up
    # over half the way from the key before it to the line across the two
    # keys before it (a roofline keeps rising past its turn; a flat block
    # does not). Keys past those have the neighbour checks of the fit.
    rises = [
        all(
            m[1][c] > (b[1][c] + _at(m[0], a, b)[c]) / 2
            for a, b, m in zip(
                nodes[i + 1 : i + 3], nodes[i + 2 : i + 4], nodes[i + 3 : i + 5]
            )
        )
        for c in range(len(ys))
    ]
    # The key past the line after it, that line there and whether the key is
    # on it, and whether the key after it is on the line across the two keys
    # before it (none past the last key).
    third = (
        zip(
            nodes[i + 3][1],
            _at(nodes[i + 3][0], *nodes[i + 1 : i + 3]),
            _on_at(nodes[i + 3], *nodes[i + 1 : i + 3]),
        )
        if i + 3 < len(nodes)
        else [(float("inf"), 0.0, True)] * len(ys)
    )
    fourth_on = (
        _on_at(nodes[i + 4], *nodes[i + 2 : i + 4])
        if i + 4 < len(nodes)
        else [False] * len(ys)
    )
    return all(
        y >= p * (1 - _OFF_NEIGHBOURS) * (1 - _ROUNDING)
        and n >= y * (1 - _OFF_NEIGHBOURS) * (1 - _ROUNDING)
        and n2 >= n * (1 - _OFF_NEIGHBOURS) * (1 - _ROUNDING)
        and (
            (
                abs(r / y - 1) <= _OFF_NEIGHBOURS + _ROUNDING
                or ol
                and y * (1 - 2 * _OFF_NEIGHBOURS) <= r < y * (1 - _OFF_NEIGHBOURS)
                and n >= max(y, ln) * (1 - _ROUNDING)
                and rise
                and (
                    o3
                    or o1
                    and n3 >= r3 * (1 + _OFF_NEIGHBOURS) * (1 - _ROUNDING)
                    and o4
                )
            )
            if o
            else (
                min(l, r) * (1 - _ROUNDING) <= y <= max(l, r) * (1 + _ROUNDING)
                and l > 0
                and (
                    abs(y / l - 1) <= 2 * _OFF_NEIGHBOURS
                    or l < p
                    and abs(y / p - 1) <= _OFF_NEIGHBOURS
                    and abs(l / y - 1) <= 2 * _OFF_NEIGHBOURS
                    and n > r + y * _OFF_NEIGHBOURS
                )
                and abs(r / y - 1) <= 2 * _OFF_NEIGHBOURS
            )
        )
        for y, p, l, r, n, n2, o, ol, ln, o1, rise, (n3, r3, o3), o4 in zip(
            ys,
            nodes[i - 1][1],
            left,
            right,
            nodes[i + 1][1],
            nodes[i + 2][1],
            on,
            on_left,
            left_next,
            next_on_left,
            rises,
            third,
            fourth_on,
        )
    )


def _turn(nodes: list[tuple], i: int) -> bool:
    """Whether, at every anchor context, the ``i``-th of ``nodes`` is on the
    line of the two keys before it, the next on the line of the two keys
    after it (past them), the ``i``-th not below the first key of the line
    before it, nor each key after it through the last of the line after
    below the one before it, by more than ``_OFF_NEIGHBOURS`` (a cost does
    not fall with the batch), and, at a context either of the two, or an end
    key beside them, is off the line across its neighbours', those lines
    cross between the two or at one of them (within ``_ROUNDING``; more than
    that apart at the other), the line after above the line before and
    rising (by more than that), as a roofline turning between them does (at
    a context all are on it, as on a short context's flat cost, the lines
    need not cross; at one context at least, they do). With one key only on
    a side, that side's line is the one across it and the pair's key (which
    the data cannot check)."""
    before = nodes[i - 2 : i] if i >= 2 else nodes[max(i - 1, 0) : i + 1]
    after = nodes[i + 2 : i + 4] if i + 4 <= len(nodes) else nodes[i + 1 : i + 3]
    if len(before) < 2 or len(after) < 2:
        return False
    (a, ya), (b, yb) = nodes[i : i + 2]
    ons = [
        _on_at(nodes[i], nodes[i - 1], nodes[i + 1]),
        _on_at(nodes[i + 1], nodes[i], nodes[i + 2]),
    ]
    if i == 1:
        ons.append(_on_at(nodes[0], *nodes[1:3]))
    if i == len(nodes) - 3:
        ons.append(_on_at(nodes[-1], *nodes[-3:-1]))
    on = [all(o) for o in zip(*ons)]
    return (
        not all(on)
        and _on(nodes[i], *before)
        and _on(nodes[i + 1], *after)
        and all(
            (
                o
                or la >= ra * (1 - _ROUNDING)
                and lb <= rb * (1 + _ROUNDING)
                and (la > ra * (1 + _ROUNDING) or lb < rb * (1 - _ROUNDING))
                and ra < rb * (1 - _ROUNDING)
            )
            and y0 >= y * (1 - _OFF_NEIGHBOURS) * (1 - _ROUNDING)
            and y1 >= y0 * (1 - _OFF_NEIGHBOURS) * (1 - _ROUNDING)
            and z0 >= y1 * (1 - _OFF_NEIGHBOURS) * (1 - _ROUNDING)
            and z1 >= z0 * (1 - _OFF_NEIGHBOURS) * (1 - _ROUNDING)
            for la, ra, lb, rb, o, y, y0, y1, z0, z1 in zip(
                _at(a, *before),
                _at(a, *after),
                _at(b, *before),
                _at(b, *after),
                on,
                before[0][1],
                ya,
                yb,
                after[0][1],
                after[1][1],
            )
        )
    )


def _off_keys(nodes: list[tuple]) -> list[int]:
    """The keys of ``nodes`` (ascending) off the others (:func:`_on`): of
    three or more, the first or last off the line of the two beside it, or
    one between two off the line across theirs and not on both lines of the
    two keys either side of it (a knee, where a roofline turns)."""
    out = []
    for j, m in enumerate(nodes if len(nodes) > 2 else ()):
        if j == 0:
            on = _on(m, *nodes[1:3])
        elif j == len(nodes) - 1:
            on = _on(m, *nodes[-3:-1])
        else:
            on = _on(m, nodes[j - 1], nodes[j + 1]) or (
                2 <= j < len(nodes) - 2
                and _on(m, *nodes[j - 2 : j])
                and _on(m, *nodes[j + 1 : j + 3])
            )
        if not on:
            out.append(m[0])
    return out


def _drop_one_off(graph: dict[str, dict]) -> None:
    """Per line term (:func:`_terms`) of ``graph`` with keys off their
    neighbours' (:func:`_off_keys`), drop in place, with a warning, the line
    of the one candidate: a key whose drop leaves the rest on each other's
    (of four keys or more), not on the line of the two keys on either side,
    and not below the line of the keys it is checked against (a disturbed
    key reads slower). The key reads between its neighbours (a dropped depth
    is ``None``). A refusal repeats on each measurement of a steady wiggle:
    three keys, or four with no candidate to drop, cannot tell a disturbed
    key from a roofline's knee or a wiggle, and their lines are kept, with a
    warning; so are those of a candidate, the only key off, below that line
    but between and near the lines of the two keys on either side and not far
    below the key before it (:func:`_knee`), and those of keys off that are
    of two keys a roofline turns between (:func:`_turn`). Then, of every
    term's lines kept, none is below the key before it by more than
    ``_OFF_NEIGHBOURS`` at an anchor context (a cost does not fall with the
    batch, whichever check above kept the lines). The warnings are logged
    once the fit passes that.

    Raises:
        ValueError: Of more keys, no candidate to drop (but a knee or a
            turn), or more than one: names the keys to measure again and,
            where one key only is beyond a turn, another batch size near it
            to measure should they read alike. A kept line far below the key
            before it: names those two keys to measure again.
    """
    notes = []
    for term in _terms(graph):
        name = term if term == "depth" else f"width {term}"
        nodes = _nodes(graph, term)
        off = _off_keys(nodes)
        if not off:
            continue
        keys, n = [key for key, _ in nodes], len(nodes)
        fits = [
            i
            for i in range(n if n > 3 else 0)
            if not _off_keys(nodes[:i] + nodes[i + 1 :])
        ]
        # A clean key beside disturbed ones may be a drop that leaves them on
        # the rest's lines: one on either side's line is no candidate.
        cands = [
            i
            for i in fits
            if not (i >= 2 and _on(nodes[i], *nodes[i - 2 : i]))
            and not (i + 2 < n and _on(nodes[i], *nodes[i + 1 : i + 3]))
        ]
        # The keys each candidate is checked against (:func:`_off_keys`).
        beside = {
            i: [1, 2] if i == 0 else [n - 3, n - 2] if i == n - 1 else [i - 1, i + 1]
            for i in cands
        }
        drop, knee = cands[0] if len(cands) == 1 else None, False
        if drop is not None and _below(nodes[drop], *(nodes[j] for j in beside[drop])):
            drop, knee = None, off == [keys[drop]] and _knee(nodes, drop)
        # A roofline turning between two keys (:func:`_turn`) leaves them off,
        # or, with one key only beyond a side, keys beside them.
        turns = [
            i
            for i in range(1, n - 2)
            if set(off) <= set(keys[i - 1 : i + 3]) and _turn(nodes, i)
        ]
        sure = [i for i in turns if 2 <= i < n - 3 and set(off) <= set(keys[i : i + 2])]
        if drop is None and (n <= 4 or knee or sure):
            why = (
                f"batch size {keys[cands[0]]}'s line reads as a roofline's knee"
                if knee
                else (
                    f"the lines beside batch sizes {keys[sure[0]]} and "
                    f"{keys[sure[0] + 1]} cross between them, at a roofline's knee"
                    if sure
                    else "of too few batch sizes to tell a disturbed one from a "
                    "roofline's knee"
                )
            )
            notes.append(
                f"EAGLE-Harness round costs: the {name} lines of batch sizes "
                f"{off} are off their neighbours', {why}: kept"
            )
            continue
        if drop is None:
            # From the first key that is off, whose drop fits, or that is a
            # candidate or beside one, to the last (of keys side by side
            # disturbed alike, the inner ones are on each other's lines);
            # through the nearer end when the key beyond on one side is off
            # the line of the two beyond on the other (a disturbed end block;
            # both ends when as near); and from an end, two keys further on.
            span = [keys.index(off[0]), keys.index(off[-1]), *fits]
            span += [j for i in cands for j in (i, *beside[i])]
            lo, hi = min(span), max(span) + 1
            if (lo >= 2 and hi < n and not _on(nodes[hi], *nodes[lo - 2 : lo])) or (
                lo > 0 and hi + 2 <= n and not _on(nodes[lo - 1], *nodes[hi : hi + 2])
            ):
                lo, hi = (0 if lo <= n - hi else lo), (n if n - hi <= lo else hi)
            if lo == 0:
                hi = min(n, hi + 2)
            elif hi == n:
                lo = max(0, lo - 2)
            # With one key only beyond a side, a turn reads as a disturbed key
            # there, and alike when measured again.
            ends = [keys[i : i + 2] for i in turns if not 2 <= i < n - 3]
            raise ValueError(
                f"EAGLE-Harness round costs: the {name} lines of batch sizes "
                f"{off} are off their neighbours', and no one batch size's line is "
                f"clearly the one to drop: measure batch sizes {keys[lo:hi]} again"
                + (
                    "; should they read alike, measure another batch size near "
                    f"{ends[0][0]} and {ends[0][1]} (a roofline may turn there)"
                    if ends
                    else ""
                )
            )
        key = keys[drop]
        notes.append(
            f"EAGLE-Harness round costs: dropped batch size {key}'s {name} "
            "line, off its neighbours'"
        )
        entry = graph[str(key)]
        if term == "depth":
            entry["depth"] = None
        else:
            del entry["verify"][term]
    # Whichever check above kept them, no line is below the key before it by
    # more than _OFF_NEIGHBOURS at a context (a cost does not fall with the
    # batch; a line at or below zero there prices nothing).
    for term in _terms(graph):
        nodes = _nodes(graph, term)
        falls = [
            i
            for i in range(1, len(nodes))
            if any(
                0 < p and y < p * (1 - _OFF_NEIGHBOURS) * (1 - _ROUNDING)
                for p, y in zip(nodes[i - 1][1], nodes[i][1])
            )
        ]
        if falls:
            name = term if term == "depth" else f"width {term}"
            again = sorted({nodes[j][0] for i in falls for j in (i - 1, i)})
            raise ValueError(
                f"EAGLE-Harness round costs: the {name} lines of batch sizes "
                f"{[nodes[i][0] for i in falls]} are each more than "
                f"{_OFF_NEIGHBOURS:.0%} below the one before (a cost does not fall "
                f"with the batch): measure batch sizes {again} again"
            )
    for note in notes:
        logger.warning(note)


class RoundTimer:
    """Times serving's rounds on the GPU for :func:`fit_round_costs` (the
    sweep policy only): per decode forward its verify (``fwd``: start to the
    round's open), each depth, the finalize and the gap to the next
    forward's start, from CUDA events read back once the next forward has
    started (``Event.query``, never a synchronization). Writes JSON lines to
    ``<directory>/samples_<pid>_<uuid>.jsonl`` (engines in other containers
    or hosts sharing the directory may run under the same PID): a header
    (``"t": "h"``, the time and ``header``: the server's ``config``, the
    ``sweep`` id and its ``batch_sizes``) and a round (``"r"``) per timed
    forward.
    :meth:`close` (or leaving a ``with`` block) closes the file."""

    def __init__(self, directory: str, header: dict) -> None:
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(
            directory,
            f"{ROUND_SAMPLES_PREFIX}{os.getpid()}_{uuid.uuid4().hex}.jsonl",
        )
        self._file = open(self.path, "x", buffering=1)
        self._write({"t": "h", "time": time.time(), **header})
        self._pool: list[torch.cuda.Event] = []
        self._pending: collections.deque[dict] = collections.deque()
        self._cur: dict | None = None

    def __enter__(self) -> RoundTimer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """Write the rounds whose next forward has started (the last
        forward's never has: it is not timed), then close the file."""
        if self._file.closed:
            return
        self._flush()
        self._file.close()
        self._pending.clear()
        self._cur = None

    def _write(self, record: dict) -> None:
        self._file.write(json.dumps(record, separators=(",", ":")) + "\n")

    def _event(self) -> torch.cuda.Event:
        event = self._pool.pop() if self._pool else torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def forward(self, width: int, vcap: int) -> None:
        """A decode forward starts (its verify at ``width`` rows per request
        of trees drafted under cap ``vcap``), on the forward's stream."""
        prev = self._cur
        self._cur = {"e0": self._event(), "vw": width, "vcap": vcap, "d": []}
        if prev is not None:
            prev["next"] = self._cur["e0"]
            self._pending.append(prev)
        self._flush()

    def open(self, **fields) -> None:
        """The forward's round opens (after its verify and first draft step)."""
        r = self._cur
        if r is None or "e1" in r:
            # A forward without a decode layout (a prefill): untimed.
            r = self._cur = {"vw": 0, "vcap": 0, "d": []}
        r.update(fields, e1=self._event())

    def depth(self) -> None:
        r = self._cur
        if r is not None and "e1" in r:
            r["d"].append(self._event())

    def finalized(self) -> None:
        r = self._cur
        if r is not None and "e1" in r:
            r["ef"] = self._event()

    def _flush(self) -> None:
        while self._pending:
            r = self._pending[0]
            if not r["next"].query():
                return
            self._pending.popleft()
            events = [r.get(k) for k in ("e0", "e1", "ef")] + r["d"]
            if all(r.get(k) is not None for k in ("e0", "e1", "ef")):
                prev, depths = r["e1"], []
                for event in r["d"]:
                    depths.append(prev.elapsed_time(event))
                    prev = event
                fwd = r["e0"].elapsed_time(r["e1"])
                draft = r["e1"].elapsed_time(r["ef"])
                gap = r["ef"].elapsed_time(r["next"])
                fields = {
                    k: v
                    for k, v in r.items()
                    if k not in ("e0", "e1", "ef", "d", "next")
                }
                self._write(
                    {
                        "t": "r",
                        **fields,
                        "fwd": round(fwd, 4),
                        "ds": [round(d, 4) for d in depths],
                        "fin": round(prev.elapsed_time(r["ef"]), 4),
                        "gap": round(gap, 4),
                        "cycle": round(fwd + draft + gap, 4),
                    }
                )
            self._pool.extend(e for e in events if e is not None)
