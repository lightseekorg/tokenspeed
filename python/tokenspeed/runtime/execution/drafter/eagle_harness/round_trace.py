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

"""EAGLE-Harness per-round trace: what each draft tree cost and earned.

``TOKENSPEED_EAGLE_HARNESS_ROUND_TRACE=<path>`` (empty, off, by default) makes
rank 0 append one JSON line per draft tree to ``<path>``. Off, the drafter
holds no trace and its graphs capture nothing for one.

A tree is drafted by round ``r`` (the draft's first step in forward ``r``'s
decode graph, then the depths the policy launches and the finalize writing the
verify tree) and verified by forward ``r + 1``. Its line, written once forward
``r + 1``'s decode graph has ended:

* ``round``, ``bs`` (live requests), ``prefill`` (drafted after an extend).
* ``depth``: the depths the device policy drafted after the first step (the
  depth its stopping decision ran at); ``launched``: the depth graphs the host
  launched (None where the GPU launches them, ``DeviceChain``);
  ``max_depth``: the deepest the round could reach. Draft forwards run:
  ``depth + 1``.
* ``verify``: the nodes the policy verifies (``verify_num``),
  ``verify_count`` (ranked) and ``pool`` (drafted); ``padded``: the rows per
  request the verify forward runs (``--speculative-num-draft-tokens``).
* ``accept``: forward ``r + 1``'s accept lengths (tokens committed per
  request, the bonus token included; None after a forward with extends).
* GPU time in ms, from events (None where a forward ran eagerly):
  ``verify_ms`` (forward ``r + 1``'s decode graph up to its verify outputs:
  target forward, lm_head, sampling and acceptance), ``draft0_ms`` (the rest of
  that graph: the next tree's first draft step), ``depths_ms`` (round ``r``'s
  depths and finalize, on the round stream, host launch gaps included) and
  ``cycle_ms`` (decode graph end to decode graph end, so ``cycle_ms`` minus the
  other three is the time spent outside them: staging, host gaps).

Reading the events never waits: by the time a round completes, its decode
graph has ended (the host waited for a depth decision behind it) except for
rounds whose depths the host launched without waiting (width table rounds) or
the GPU launched; those synchronize on the graph's end event.

``python -m tokenspeed.runtime.execution.drafter.eagle_harness.round_trace
<path>`` summarizes a trace (``summarize``)."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

import torch

__all__ = ["RoundTrace", "TraceSlot", "summarize"]

# Slots in flight: the completing round's, the previous one's, and the next forward's.
_SLOTS = 3


@dataclass(eq=False)
class TraceSlot:
    """One forward's events and the round drafted after it."""

    accept_host: torch.Tensor  # pinned int32 [max_bs]
    counts_host: torch.Tensor  # pinned int32 [4]
    verify_start: torch.cuda.Event = field(
        default_factory=lambda: torch.cuda.Event(enable_timing=True)
    )
    graph_end: torch.cuda.Event = field(
        default_factory=lambda: torch.cuda.Event(enable_timing=True)
    )
    depths_start: torch.cuda.Event = field(
        default_factory=lambda: torch.cuda.Event(enable_timing=True)
    )
    depths_end: torch.cuda.Event = field(
        default_factory=lambda: torch.cuda.Event(enable_timing=True)
    )
    index: int = -1
    replayed: bool = False  # the forward replayed its decode graph
    bs: int = 0
    prefill: bool = False
    max_depth: int = 0
    depths_started: bool = False
    launched: int | None = None


class RoundTrace:
    """Rank 0's per-tree trace lines (see the module docstring).

    Args:
        path: The JSON lines file, appended to.
        max_bs: Most live requests a round drafts for.
        padded: Rows per request the verify forward runs.
        device: The CUDA device the rounds run on.
    """

    def __init__(
        self, path: str, *, max_bs: int, padded: int, device: torch.device
    ) -> None:
        self.path = path
        self.padded = padded
        # Written by the draft's first step (in the decode graph): the verify's accept lengths.
        self.accepted = torch.zeros((max_bs,), dtype=torch.int32, device=device)
        # Recorded inside the decode graph at the verify outputs (external: captured as a node).
        self.verify_end = torch.cuda.Event(enable_timing=True, external=True)
        self._counts = torch.zeros((4,), dtype=torch.int32, device=device)
        self._slots = [
            TraceSlot(
                accept_host=torch.zeros((max_bs,), dtype=torch.int32, pin_memory=True),
                counts_host=torch.zeros((4,), dtype=torch.int32, pin_memory=True),
            )
            for _ in range(_SLOTS)
        ]
        self._forwards = 0
        # The last decode graph replay's slot.
        self._current: TraceSlot | None = None
        # The last completed round's slot, whose line waits for the next verify.
        self._previous: TraceSlot | None = None
        self.lines = 0
        # Line buffered: the server stops on a signal, never closing the trace.
        self._file = open(path, "a", buffering=1, encoding="utf-8")

    def _take(self) -> TraceSlot:
        slot = self._slots[self._forwards % _SLOTS]
        slot.index = self._forwards
        slot.replayed = slot.depths_started = False
        slot.launched = None
        self._forwards += 1
        self._current = slot
        return slot

    def before_replay(self) -> None:
        """Before a decode graph replay of live requests, on its stream."""
        slot = self._take()
        slot.replayed = True
        slot.verify_start.record()

    def after_replay(self, bs: int) -> None:
        """After that replay, on its stream: its accept lengths and end."""
        self._end_forward(self._current, bs)

    def _end_forward(self, slot: TraceSlot, bs: int) -> None:
        slot.accept_host[:bs].copy_(self.accepted[:bs], non_blocking=True)
        slot.graph_end.record()

    def open_round(
        self, bs: int, max_depth: int, prefill: bool, *, replayed: bool
    ) -> TraceSlot:
        """A round of ``bs`` live requests drafts after this forward, which
        ``replayed`` its decode graph (``before_replay``), else ran eagerly and
        ends here, on the forward's stream."""
        if replayed:
            slot = self._current
        else:
            slot = self._take()
            self._end_forward(slot, bs)
        slot.bs, slot.max_depth, slot.prefill = bs, max_depth, prefill
        return slot

    def start_depths(self, slot: TraceSlot) -> None:
        """Before the round's depth 1, on the round stream."""
        slot.depths_start.record()
        slot.depths_started = True

    def complete_round(
        self, slot: TraceSlot, launched: int | None, counts: list[torch.Tensor]
    ) -> None:
        """After the round's finalize, on the round stream: book its end and
        device ``counts`` (verify_num, verify_count, cumu_count, last depth),
        and write the previous round's line, whose verify the forward of this
        round ran."""
        previous = self._previous
        if previous is not None and previous.index == slot.index - 1:
            if not slot.graph_end.query():
                slot.graph_end.synchronize()
            self._write(previous, slot)
        slot.launched = launched
        slot.depths_end.record()
        torch.cat(counts, out=self._counts)
        slot.counts_host.copy_(self._counts, non_blocking=True)
        self._previous = slot

    def _write(self, drafted: TraceSlot, verified: TraceSlot) -> None:
        """The line of the tree ``drafted``'s round wrote and ``verified``'s
        forward verified; every event it reads has completed."""
        verify_num, verify_count, pool, depth = drafted.counts_host.tolist()
        record = {
            "round": drafted.index,
            "bs": drafted.bs,
            "prefill": drafted.prefill,
            "depth": depth,
            "launched": drafted.launched,
            "max_depth": drafted.max_depth,
            "verify": verify_num,
            "verify_count": verify_count,
            "pool": pool,
            "padded": self.padded,
            "accept": (
                None
                if verified.prefill
                else verified.accept_host[: verified.bs].tolist()
            ),
            "verify_ms": None,
            "draft0_ms": None,
            "depths_ms": None,
            "cycle_ms": None,
        }
        if verified.replayed:
            depths_start = (
                drafted.depths_start if drafted.depths_started else drafted.graph_end
            )
            record.update(
                verify_ms=verified.verify_start.elapsed_time(self.verify_end),
                draft0_ms=self.verify_end.elapsed_time(verified.graph_end),
                depths_ms=depths_start.elapsed_time(drafted.depths_end),
                cycle_ms=drafted.graph_end.elapsed_time(verified.graph_end),
            )
        self._file.write(json.dumps(record) + "\n")
        self.lines += 1

    def close(self) -> None:
        self._file.close()


def _bucket(width: int) -> int:
    """The smallest power of two at least ``width``."""
    return 1 << max(width - 1, 0).bit_length()


def _share(counts: Counter, total: int) -> dict[int, float]:
    return {key: round(100.0 * counts[key] / total, 1) for key in sorted(counts)}


def summarize(records: Iterable[dict]) -> dict:
    """A trace's decode trees (drafted after a decode, verified by one):
    their count, mean accept length, the distributions (percent of trees) of
    draft forwards (``depth + 1``), verify widths (exact and by power-of-two
    bucket, with each bucket's mean accept length), whether the host
    launched exactly the depths the policy drafted, and the mean GPU ms per
    cycle of verify, first draft step, depths and the rest (``other``)."""
    trees = [r for r in records if not r["prefill"] and r["accept"]]
    if not trees:
        raise ValueError("the trace holds no decode tree a decode verified")
    accept = [statistics.fmean(r["accept"]) for r in trees]
    steps = Counter(r["depth"] + 1 for r in trees)
    widths = Counter(r["verify"] for r in trees)
    buckets = Counter(_bucket(r["verify"]) for r in trees)
    bucket_accept = {
        bucket: round(
            statistics.fmean(
                a for r, a in zip(trees, accept) if _bucket(r["verify"]) == bucket
            ),
            3,
        )
        for bucket in sorted(buckets)
    }
    host_launched = [r for r in trees if r["launched"] is not None]
    timed = [r for r in trees if r["cycle_ms"] is not None]
    n = len(trees)
    summary = {
        "trees": n,
        "accept_mean": round(statistics.fmean(accept), 3),
        "steps_mean": round(statistics.fmean(r["depth"] + 1 for r in trees), 3),
        "steps_pct": _share(steps, n),
        "max_steps": max(r["max_depth"] + 1 for r in trees),
        "verify_mean": round(statistics.fmean(r["verify"] for r in trees), 2),
        "verify_pct": _share(widths, n),
        "verify_bucket_pct": _share(buckets, n),
        "verify_bucket_accept": bucket_accept,
        "padded": sorted({r["padded"] for r in trees}),
        "host_launched": len(host_launched),
        "launched_eq_depth": sum(r["launched"] == r["depth"] for r in host_launched),
        "timed": len(timed),
    }
    if timed:
        parts = {
            key: statistics.fmean(r[key] for r in timed)
            for key in ("verify_ms", "draft0_ms", "depths_ms", "cycle_ms")
        }
        parts["other_ms"] = (
            parts["cycle_ms"]
            - parts["verify_ms"]
            - parts["draft0_ms"]
            - parts["depths_ms"]
        )
        summary["ms"] = {key: round(value, 3) for key, value in parts.items()}
        by_steps: dict[int, list[float]] = {}
        for r in timed:
            by_steps.setdefault(r["depth"] + 1, []).append(r["depths_ms"])
        summary["depths_ms_by_steps"] = {
            k: round(statistics.fmean(v), 3) for k, v in sorted(by_steps.items())
        }
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=summarize.__doc__)
    parser.add_argument("trace", nargs="+", help="RoundTrace JSON lines files")
    args = parser.parse_args(argv)
    records = []
    for path in args.trace:
        with open(path, encoding="utf-8") as f:
            records.extend(json.loads(line) for line in f if line.strip())
    print(json.dumps(summarize(records), indent=1))


if __name__ == "__main__":
    main()
