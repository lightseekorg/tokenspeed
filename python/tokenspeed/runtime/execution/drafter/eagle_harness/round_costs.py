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
:class:`RoundTimer` header holds it). A file merges only rounds of its own config, and a server
of another config reads none of it. ``caps``: the measured rounds' depth and
verify widths per verify cap, the controller's priors.

The file is not a ``verify_calibration.VerifyCalibrationCache``: that cache
is filled at boot, under a digest of the whole runtime (the weight files and
every installed module, so any code change misses it), and a server whose
digest misses silently measures again. Round costs come from a separate
sweep a server cannot redo at boot, merge several runs of one config, and
keep that config in plain, so a server of another config is told what
differs. The file is published as that cache publishes its own: a synced
temporary file in the same directory, renamed over it.
"""

from __future__ import annotations

import bisect
import collections
import copy
import fcntl
import json
import logging
import os
import statistics
import time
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
# A key's line further than this off the line between its held neighbours
# (at the anchor contexts) was measured while disturbed: dropped.
_OFF_NEIGHBOURS = 0.15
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
        self._entries = {int(k): v for k, v in data.get("graph", {}).items()}
        # The keys holding each width's verify line, the depth line and each
        # cap's priors, ascending: the entries never change, and a plan reads
        # them many times.
        verify = collections.defaultdict(list)
        priors = collections.defaultdict(list)
        for key, entry in sorted(self._entries.items()):
            for width, line in entry["verify"].items():
                if line:
                    verify[int(width)].append(key)
            for cap in entry.get("caps", {}):
                priors[int(cap)].append(key)
        self._verify_held: dict[int, list[int]] = dict(verify)
        self._depth_held = [
            k for k, e in sorted(self._entries.items()) if e.get("depth")
        ]
        self._prior_held: dict[int, list[int]] = dict(priors)

    def _term(self, key: int, held: list[int], pick) -> tuple[float, float] | None:
        """``pick(entry)``'s line at ``key``, interpolated linearly in the key
        between the ``held`` keys (ascending) holding one."""
        if not held:
            return None
        entries = self._entries
        i = bisect.bisect_left(held, key)
        if i < len(held) and held[i] == key:
            return tuple(pick(entries[key]))
        if i == 0 or i == len(held):
            return tuple(pick(entries[held[min(i, len(held) - 1)]]))
        lo, hi = held[i - 1], held[i]
        t = (key - lo) / (hi - lo)
        (a0, b0), (a1, b1) = pick(entries[lo]), pick(entries[hi])
        return a0 + t * (a1 - a0), b0 + t * (b1 - b0)

    def _held(self, width: int) -> list[int]:
        return self._verify_held.get(width, [])

    def _verify_line(self, key: int, ctx: float, width: int) -> float:
        line = self._term(key, self._held(width), lambda e: e["verify"][str(width)])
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
        for w in self._entries[edge]["verify"]:
            if int(w) != width:
                ref_held = self._held(int(w))
                short[int(w)] = max(ref_held[0] - key, key - ref_held[-1], 0)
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
        line = self._term(key, self._depth_held, lambda e: e["depth"])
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


def _merge_graph(old: dict[str, dict], new: dict[str, dict]) -> dict[str, dict]:
    """``new``'s entries merged into ``old``'s, line by line: a key measured
    again takes its new verify widths' lines, depth line and caps' priors,
    and keeps each old one its new rounds did not price (too few of them, or
    off their neighbours). One run's fit checks its keys against each other
    alone, so with any old key the merged graph is checked again
    (:func:`_drop_off_neighbours`): a disturbed run of a few keys reads
    between the others' instead."""
    graph = copy.deepcopy(old)
    for key, entry in copy.deepcopy(new).items():
        prev = graph.get(key)
        if prev is not None:
            entry["verify"] = {**prev["verify"], **entry["verify"]}
            entry["depth"] = entry.get("depth") or prev.get("depth")
            entry["caps"] = {**prev.get("caps", {}), **entry.get("caps", {})}
        graph[key] = entry
    if old:
        _drop_off_neighbours(graph)
    return graph


def write_round_costs(cost_dir: str, fitted: dict) -> str:
    """Write ``fitted`` (:func:`fit_round_costs`), merged into the existing
    file of its config (:func:`_merge_graph`: a key measured again takes the
    new lines, keeps the old ones its new rounds dropped, and the merged keys
    are checked against their neighbours); a file of another config is
    replaced. Writers read, merge and write one at a time (an exclusive lock
    on ``round_costs.json.lock``): round passes splitting a run across GPUs
    (``--round-batch-sizes``) each keep the keys the others added.

    Raises:
        ValueError: ``fitted`` prices no decode graph.
    """
    if not fitted["graph"]:
        raise ValueError("EAGLE-Harness round costs: no decode graph's rounds fitted")
    path = os.path.join(cost_dir, ROUND_COSTS_FILE)
    # As the file holds it: JSON has no tuples.
    config = json.loads(json.dumps(fitted["config"]))
    os.makedirs(cost_dir, exist_ok=True)
    # Released when the file closes.
    with open(f"{path}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        graph = {}
        if os.path.exists(path):
            with open(path) as f:
                old = json.load(f)
            if old.get("version") == _VERSION and old.get("config") == config:
                graph = old["graph"]
            else:
                logger.warning(
                    f"EAGLE-Harness round costs: replacing {path} of another config"
                )
        data = {
            "version": _VERSION,
            "config": config,
            "graph": _merge_graph(graph, fitted["graph"]),
        }
        tmp = f"{path}.{os.getpid()}"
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


def _runs(records: Iterable[dict]) -> list[list[dict]]:
    """The rounds of each :class:`RoundTimer` file in ``records``, in timing
    order: each file starts with its header."""
    runs: list[list[dict]] = [[]]
    for r in records:
        if r.get("t") == "h":
            runs.append([])
        elif r.get("t") == "r":
            runs[-1].append(r)
    return [run for run in runs if run]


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
    for run in _runs(records):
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


def fit_round_costs(records: list[dict]) -> dict:
    """Fit round costs (the ``round_costs.json`` layout, see the module) from
    :class:`RoundTimer` records: per key, ``dep`` from every per-depth time,
    and ``F_w`` from each round's cycle less its depths; a key's line far off
    its neighbours' (:func:`_drop_off_neighbours`) is dropped.

    Raises:
        ValueError: The records hold no header, or are of more than one
            config (their headers').
    """
    configs = [r.get("config") for r in records if r.get("t") == "h"]
    if not configs:
        raise ValueError("EAGLE-Harness round samples without a header (config)")
    if any(c != configs[0] for c in configs):
        raise ValueError("EAGLE-Harness round samples of more than one config")
    samples = round_samples(records)
    by_key = collections.defaultdict(list)
    for s in samples:
        by_key[s["key"]].append(s)
    fitted = {"config": configs[0], "graph": {}}
    for key, rows in sorted(by_key.items()):
        dx = [s["ctx"] for s in rows for _ in s["ds"]]
        dy = [d for s in rows for d in s["ds"]]
        if len(dy) < _MIN_DEPTH_SAMPLES:
            continue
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
            continue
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
        fitted["graph"][str(key)] = entry
    _drop_off_neighbours(fitted["graph"])
    return fitted


def _drop_off_neighbours(graph: dict[str, dict]) -> None:
    """Drop from ``graph``, in place and with a warning, keys' lines (a
    width's, the depth's) further than ``_OFF_NEIGHBOURS`` off the line
    between their held neighbours' at an anchor context, the furthest first.
    A key off its neighbours beside the first (last) key, yet on the line of
    the two keys past it, was thrown off by that first (last) key, which goes
    instead. A line at or below zero (past a disturbed key) holds no key.
    Three keys off each other cannot tell which one is: they are kept, with
    a warning. A dropped key reads between its neighbours; a dropped depth
    is ``None``."""
    entries = {int(k): e for k, e in graph.items()}

    def at(line, ctx):
        return line[0] + line[1] * ctx / 1000.0

    def off(pick, k, a, b):
        # Key k's line off the line across keys a and b (past them too), at
        # its worst anchor context.
        t = (k - a) / (b - a)
        worst = 0.0
        for ctx in _ANCHOR_CTX:
            ref = (1 - t) * at(pick(entries[a]), ctx) + t * at(pick(entries[b]), ctx)
            if ref <= 0:
                return float("inf")
            worst = max(worst, abs(at(pick(entries[k]), ctx) / ref - 1))
        return worst

    terms = [
        (
            f"width {w}",
            lambda e, w=w: e["verify"].get(w),
            lambda e, w=w: e["verify"].pop(w),
        )
        for w in sorted({w for e in entries.values() for w in e["verify"]}, key=int)
    ]
    terms.append(("depth", lambda e: e["depth"], lambda e: e.update(depth=None)))
    for name, pick, drop in terms:
        held = sorted(k for k, e in entries.items() if pick(e))
        while True:
            worst, i = _OFF_NEIGHBOURS, None
            for j in range(1, len(held) - 1):
                o = off(pick, held[j], held[j - 1], held[j + 1])
                if o > worst:
                    worst, i = o, j
            if i is None:
                break
            if len(held) < 4:
                logger.warning(
                    f"EAGLE-Harness round costs: the {name} lines of keys {held} "
                    f"are {worst:.0%} off each other, too few to tell which: kept"
                )
                break
            last = len(held) - 1
            if i == 1 and off(pick, held[1], held[2], held[3]) <= _OFF_NEIGHBOURS:
                i = 0
            elif i == last - 1:
                if off(pick, held[i], held[i - 2], held[i - 1]) <= _OFF_NEIGHBOURS:
                    i = last
            key = held.pop(i)
            drop(entries[key])
            logger.warning(
                f"EAGLE-Harness round costs: dropped key {key}'s {name} line, "
                "off its neighbours'"
            )


class RoundTimer:
    """Times serving's rounds on the GPU for :func:`fit_round_costs` (the
    sweep policy only): per decode forward its verify (``fwd``: start to the
    round's open), each depth, the finalize and the gap to the next
    forward's start, from CUDA events read back once the next forward has
    started (``Event.query``, never a synchronization). Writes JSON lines to
    ``<directory>/samples_<pid>.jsonl``: a header (``"t": "h"``, the time and
    ``header``: the server's ``config``, the ``sweep`` id) and a round
    (``"r"``) per timed forward.
    :meth:`close` (or leaving a ``with`` block) closes the file."""

    def __init__(self, directory: str, header: dict) -> None:
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(
            directory, f"{ROUND_SAMPLES_PREFIX}{os.getpid()}.jsonl"
        )
        self._file = open(self.path, "w", buffering=1)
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
