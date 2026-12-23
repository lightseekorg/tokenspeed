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

"""EAGLE-Harness offline verify width tables: the builder.

A verify width table (:class:`~.verify_caps.WTable`) caps each round's verify
width per (live batch size, mean cached length bucket) at the width with the
most accepted tokens per round time, ``AL(W) / t(W, L)``:

* ``AL(W)``: the accepted length per request had the round verified its first
  ``W`` ranked nodes, from the curves ``TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS``
  logs;
* ``t(W, L)``: a settled round's logged host time at width ``R`` (``W`` when
  well measured, else the widest well-measured width) plus measure_run's
  verify cost difference ``cost(W, L) - cost(R, 0)``.

Batch sizes the cost data's full-window record marks (or, without one, those
past speculative serving's default capture size of 80) verified the full
window at every width: they score the full window alone and cap nothing.

Usage (docs/configuration/speculative-decoding.md)::

    python -m tokenspeed.runtime.execution.drafter.eagle_harness.offline_w \\
        build --run-dir RUN --accept-log acc_*.log
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Container

from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (
    BatchCost,
    load_cost_data,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.verify_caps import (
    WTable,
    run_dir_w_table,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.verify_graphs import (
    DEFAULT_SPECULATIVE_CAPTURE_SIZE,
    read_full_window,
    verify_graph_width,
)

__all__ = ["build_w_table", "compact_w_table", "main", "parse_accept_logs"]

# Rounds a (batch size, verify width)'s logged time needs to count.
MIN_ROUNDS = 20
# How far a logged round time may exceed a larger batch size's at its width.
MONOTONE_SLACK = 0.1

_ACCEPT = re.compile(r"bs(\d+) w(\d+) (\d+)r(?: ([\d.]+)ms)?(?: (\d+)q \[([^\]]*)\])?")


def parse_accept_logs(paths: list[str]) -> dict[int, dict[int, dict]]:
    """The last ``EAGLE-Harness accept curves`` line of each server log
    (cumulative over its run), merged over the logs: batch size -> verify
    width -> ``{"rounds", "ms", "requests", "al": {w: accepted length per
    request at width w}}`` (time rounds-weighted, curves requests-weighted)."""
    merged: dict[int, dict[int, dict]] = {}
    for path in paths:
        last = ""
        with open(path, errors="replace") as f:
            for line in f:
                if "EAGLE-Harness accept curves:" in line:
                    last = line.split("accept curves:", 1)[1]
        for m in map(_ACCEPT.search, last.split("|")):
            if m is None:
                continue
            rounds, requests = int(m[3]), int(m[5] or 0)
            e = merged.setdefault(int(m[1]), {}).setdefault(
                int(m[2]), {"rounds": 0, "ms": 0.0, "requests": 0, "al": {}}
            )
            # Weighted sums, made means below.
            e["rounds"] += rounds
            e["ms"] += float(m[4] or 0.0) * rounds
            e["requests"] += requests
            for item in (m[6] or "").split():
                w, actual = item.split(":")
                al = float(actual.split("/")[0]) * requests
                e["al"][int(w)] = e["al"].get(int(w), 0.0) + al
    for e in (e for widths in merged.values() for e in widths.values()):
        e["ms"] = e["ms"] / e["rounds"] if e["rounds"] else 0.0
        n = e["requests"]
        e["al"] = {w: s / n for w, s in e["al"].items()} if n else {}
    return merged


def _nonmonotone_round_times(
    accept: dict[int, dict[int, dict]], min_rounds: int
) -> list[str]:
    """Each well-measured logged round time (``min_rounds``) above the
    smallest of the larger batch sizes' at its width by more than
    ``MONOTONE_SLACK``. A round of more requests at one width takes no less
    time, unless other work ran inside its rounds or its logs ran at a longer
    mean context."""
    by_width: dict[int, list[tuple[int, float]]] = {}
    for bs in sorted(accept):
        for width, e in accept[bs].items():
            if e["rounds"] >= min_rounds and e["ms"] > 0:
                by_width.setdefault(width, []).append((bs, e["ms"]))
    lines = []
    for width, times in sorted(by_width.items()):
        for i, (bs, ms) in enumerate(times[:-1]):
            low_bs, low_ms = min(times[i + 1 :], key=lambda t: t[1])
            if ms > low_ms * (1 + MONOTONE_SLACK):
                lines.append(
                    f"bs{bs} w{width} {ms:.2f}ms > bs{low_bs}'s {low_ms:.2f}ms"
                )
    return lines


def _verify_ms(cost: BatchCost, interval: int) -> dict[int, float]:
    """The target's verify cost in ms at each measured width."""
    target = cost.intervals[min(interval, len(cost.intervals) - 1)][0]
    return {i + 1: v / 1000.0 for i, v in zip(target.index, target.value)}


def _interp(points: dict[int, float], w: int) -> float | None:
    """``points`` at ``w``, linear between measured widths (None outside)."""
    if w in points:
        return points[w]
    lo = [k for k in points if k < w]
    hi = [k for k in points if k > w]
    if not lo or not hi:
        return None
    a, b = max(lo), min(hi)
    return points[a] + (points[b] - points[a]) * (w - a) / (b - a)


def build_w_table(
    cost_data: dict[int, BatchCost],
    accept: dict[int, dict[int, dict]],
    *,
    verify_num: int,
    step: int = 1024,
    max_context: int = 0,
    min_rounds: int = MIN_ROUNDS,
    full_window: Container[int],
) -> tuple[WTable, dict[int, list[dict[int, tuple[float, float, float]]]]]:
    """Per batch size with cost data and a well-measured (``min_rounds``)
    curve and per context bucket of ``step`` tokens up to the one holding
    ``max_context`` (0: the cost data's last interval start): the verify graph
    width with the most accepted tokens per round time. A batch in
    ``full_window`` scores the full window alone; one unscored still gets an
    uncapped row.

    Returns:
        The table (uncompacted), and per batch size and bucket each width's
        (accepted length, round ms, tokens/s) for the report.

    Raises:
        ValueError: No batch size has both cost data and a well-measured
            curve.
    """
    # Interval n - 1 of n starts at n * step (and holds longer contexts).
    max_context = max_context or max(
        len(c.intervals) * c.cache_length_step for c in cost_data.values()
    )
    buckets = max_context // step + 1
    rows, report = [], {}
    for bs in sorted(accept):
        cost = cost_data.get(bs)
        logged = accept[bs]
        measured = {w: e for w, e in logged.items() if e["rounds"] >= min_rounds}
        curves = [w for w, e in logged.items() if e["al"]]
        if cost is None or not measured or not curves:
            continue
        # The widest well-measured curve, with wider widths from wider verifies.
        al: dict[int, float] = {}
        for w in sorted(curves, key=lambda w: (w in measured, w)):
            al.update(logged[w]["al"])
        base = _verify_ms(cost, 0)
        # measure_run times a width on the narrowest verify graph holding it
        # (a full-window batch: the full window). A graph costs its own width's
        # time, else the widest measured width's that ran on it; a window
        # below the widest measured width interpolates.
        full = bs in full_window
        graph = {w: verify_graph_width(bs, w, verify_num, full_only=full) for w in base}

        def cost_width(w: int) -> int:
            if w in base or w == verify_num < max(base):
                return w
            return max((m for m, g in graph.items() if g == w), default=w)

        # The reference: the widest well-measured verify with a cost.
        ref = max(
            (w for w in measured if _interp(base, cost_width(w)) is not None),
            default=None,
        )
        if ref is None:
            continue
        # Each verify graph once (a cap between two graph widths forwards the
        # wider one's rows and accepts fewer).
        if full:
            widths = [verify_num]
        else:
            widths = [w for w in sorted(set(graph.values())) if 1 < w <= verify_num]
        row, scores = [], []
        for k in range(buckets):
            # begin_round's interval of the bucket's middle.
            at = _verify_ms(
                cost, max((k * step + step // 2) // cost.cache_length_step - 1, 0)
            )
            best, best_score, entry = None, 0.0, {}
            for w in widths:
                a = _interp(al, w)
                from_w = w if w in measured else ref
                v_w = _interp(at, cost_width(w))
                v_from = _interp(base, cost_width(from_w))
                if a is None or v_w is None or v_from is None:
                    continue
                ms = measured[from_w]["ms"] + v_w - v_from
                if ms <= 0:
                    continue
                entry[w] = (round(a, 3), round(ms, 2), round(1000 * a * bs / ms, 1))
                if a / ms > best_score:
                    best, best_score = w, a / ms
            if best is None:
                break
            row.append(best)
            scores.append(entry)
        if len(row) == buckets:
            rows.append((bs, tuple(row)))
            report[bs] = scores
    if not rows:
        raise ValueError(
            "verify width table: no batch size has cost data and an acceptance "
            f"curve of {min_rounds}+ rounds"
        )
    # A full-window batch caps nothing, scored or not: its row keeps the caps
    # below it out.
    scored = {bs for bs, _ in rows}
    rows += [
        (bs, (verify_num,) * buckets)
        for bs in cost_data
        if bs in full_window and bs not in scored
    ]
    return WTable(step=step, rows=tuple(sorted(rows))), report


def compact_w_table(table: WTable, verify_num: int) -> WTable:
    """``table`` with its trailing equal buckets, rows equal to the row
    below them and leading uncapped rows dropped: the same caps for every
    batch size and context."""
    rows, previous = [], None
    for bs, widths in table.rows:
        widths = tuple(min(w, verify_num) for w in widths)
        while len(widths) > 1 and widths[-1] == widths[-2]:
            widths = widths[:-1]
        if widths == previous or (previous is None and widths == (verify_num,)):
            continue
        rows.append((bs, widths))
        previous = widths
    if not rows:
        # Uncapped throughout.
        rows = [(table.rows[0][0], (verify_num,))]
    return WTable(step=table.step, rows=tuple(rows))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m tokenspeed.runtime.execution.drafter.eagle_harness.offline_w",
        description=__doc__.split("\n\n")[0],
    )
    b = ap.add_subparsers(dest="command", required=True).add_parser(
        "build", help="build a verify width table"
    )
    b.add_argument("--run-dir", required=True, help="measure_run's run directory")
    b.add_argument(
        "--accept-log", nargs="+", required=True,
        help="server logs with TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS=1",
    )  # fmt: skip
    b.add_argument(
        "--out", default="",
        help="the table's path (default <run-dir>/w_table_h<verify window>.json; "
        "-: stdout only)",
    )  # fmt: skip
    b.add_argument(
        "--verify-num", type=int, default=0,
        help="the verify window (default: the cost data's widest width)",
    )  # fmt: skip
    b.add_argument("--step", type=int, default=1024, help="context bucket tokens")
    b.add_argument(
        "--max-context", type=int, default=0,
        help="a context the last bucket holds (default: the cost data's last "
        "interval start)",
    )  # fmt: skip
    b.add_argument("--min-rounds", type=int, default=MIN_ROUNDS)
    a = ap.parse_args(argv)
    cost_dir = os.path.join(a.run_dir, "cost")
    cost_data = load_cost_data(cost_dir)
    verify_num = a.verify_num or max(max(_verify_ms(c, 0)) for c in cost_data.values())
    full_window = set()
    for bs in cost_data:
        recorded = read_full_window(os.path.join(cost_dir, f"bs_{bs}"))
        if bs > DEFAULT_SPECULATIVE_CAPTURE_SIZE if recorded is None else recorded:
            full_window.add(bs)
    accept = parse_accept_logs(a.accept_log)
    suspect = _nonmonotone_round_times(accept, a.min_rounds)
    for line in suspect:
        print(
            f"warning: round time not monotone in the batch size: {line}",
            file=sys.stderr,
        )
    table, report = build_w_table(
        cost_data, accept, verify_num=verify_num, step=a.step,
        max_context=a.max_context, min_rounds=a.min_rounds, full_window=full_window,
    )  # fmt: skip
    print(f"verify window {verify_num}; per batch size and context bucket:")
    for bs, scores in report.items():
        cells = [
            f"ctx>={k}: "
            + " ".join(f"w{w}={al}/{ms}ms/{t}t/s" for w, (al, ms, t) in entry.items())
            for k, entry in enumerate(scores)
            if not k or entry != scores[k - 1]
        ]
        print(f"  bs{bs}: " + " | ".join(cells))
    data = compact_w_table(table, verify_num).to_json()
    # Served only at this verify window.
    data["window"] = verify_num
    data["meta"] = {
        "run_dir": os.path.abspath(a.run_dir),
        "accept_logs": [os.path.basename(p) for p in a.accept_log],
        "verify_num": verify_num,
        "min_rounds": a.min_rounds,
        # The cost data batch sizes costed as full-window verifies.
        "full_window_batch_sizes": sorted(full_window),
        # Logged round times above a larger batch size's (warnings).
        "nonmonotone_round_times": suspect,
    }
    print(json.dumps(data))
    if a.out != "-":
        out = a.out or os.path.join(a.run_dir, run_dir_w_table(verify_num))
        with open(out, "w") as f:
            json.dump(data, f, indent=1)
            f.write("\n")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
