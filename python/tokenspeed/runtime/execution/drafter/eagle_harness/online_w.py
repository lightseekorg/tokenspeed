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

"""EAGLE-Harness online verify width: each round's verify cap, chosen while
serving (without it, every round's verify takes the full window). Before each
drafting round the host picks the cap ``C`` maximizing accepted tokens per
millisecond::

    rate(C) = AL(C) / (sum_w mix_C(w) * F_w(ctx) + D_C * dep(ctx))

``F_w`` and ``dep`` are the round costs (:mod:`round_costs`) at the batch's
mean context. The device policy still picks each round's depth and
``verify_num`` (at most ``C``); ``D_C`` and ``mix_C`` (its verify graph widths,
in the batch's size band) are what the rounds at ``C`` did (the measured
rounds' before any ran). ``AL(C)``, the tokens a request's verify delivers
(at most ``C``; a finished request's none leave it out), is an EMA weighted
per request (a round of ``bs`` weighs ``1 - (1 - alpha) ** (bs / full_bs)``:
one request's accepted length is too noisy to move it by ``alpha``) over the
weight it holds, so its first rounds average rather than the first counting
whole:

- at the cap a round ran: its accepted lengths;
- below it: the accepted nodes within each tree's first ``C`` ranks, what
  verifying ``C`` would have accepted of that tree;
- above it: the running cap's times the gains between them in the batch's
  size band as they last ran (each the ratio of two caps' EMAs over the
  same rounds: an EMA of each round's ratio reads one request's gains
  low), kept current by short probes of the widest cap (an interval
  doubling while probes change nothing and the running cap's accepted
  length holds, by an EMA ``8`` times slower that a round's noise barely
  moves).

Where the target verifies a root alone exactly (``w0``), cap 0 is a
candidate too: a W=0 round drafts nothing and the next forward verifies each
request's root alone (``rate(0) = 1 / F_1(ctx)``). Every round counts, fully
accepted or rejected ones too (keeping only ``1 < AL < verify`` biased the
mean by +10 % to -28 %). A switch needs a ``hysteresis`` gain, ``dwell``
rounds since the last one and, the first, ``full_bs`` requests seen at the
widest cap. The counts come back a round late
(``AcceptCounts``), so every decision is host arithmetic, the same on every
TP rank.
"""

from __future__ import annotations

import collections
from collections.abc import Sequence

import torch

from tokenspeed.runtime.execution.drafter.eagle_harness.round_costs import (
    RoundCosts,
)

__all__ = ["AcceptCounts", "OnlineVerifyWidth", "SweepVerifyWidth", "size_band"]

# How much slower the EMA the drift check follows is than the accepted
# lengths' (its noise about a square root of it lower).
_DRIFT_SLOWER = 8

# A verify width whose share of a cap's rounds fell below this fraction of
# one round's weight (``alpha``) has stopped running: its share leaves the mix.
# An EMA never decays to 0, so without it a width the cap last ran thousands of
# rounds ago would still be priced. About 20 rounds after a width last ran at
# the default alpha of 0.3.
_STOPPED_SHARE = 1e-3


def size_band(bs: int) -> int:
    """The batch size band of ``bs`` live requests: 1, 2-3, 4-7, 8-15, ..."""
    return max(int(bs), 1).bit_length()


def _require(ok: bool, what: str) -> None:
    if not ok:
        raise ValueError(f"EAGLE-Harness online verify width: {what}")


def _require_caps(caps: tuple[int, ...]) -> None:
    _require(
        bool(caps) and caps[0] >= 1 and all(a < b for a, b in zip(caps, caps[1:])),
        f"caps {caps} must be positive and ascending",
    )


def _ema(
    old: float | None, weight: float, value: float, a: float
) -> tuple[float, float]:
    """An EMA step of weight ``a`` over the weight the EMA holds (``weight``,
    0 before anything was seen): its first values average by their weights
    rather than the first counting whole. Returns the EMA and its weight."""
    weight = (1.0 - a) * weight + a
    return (value if old is None else old + a / weight * (value - old)), weight


class OnlineVerifyWidth:
    """The online cap decisions (see the module).

    Args:
        costs: The round costs.
        caps: The caps, ascending (the verify graph widths, the window
            last); ``AcceptCounts`` counts per cap in this order.
        w0: Whether cap 0 (a W=0 round) is a candidate too.
        alpha: An accepted length's EMA weight per round of ``full_bs`` or
            more requests (and per round for the depths and widths).
        full_bs: The requests a round needs for the full ``alpha``.
        hysteresis: The rate gain a switch needs.
        dwell: Rounds between switches.
        probe_rounds: Rounds a probe of the widest cap runs.
        probe_interval: Rounds between probes, first and longest.
        drift: The relative accepted length change that probes again soon.

    Raises:
        ValueError: An argument out of its range: ``caps`` not positive and
            ascending, ``alpha`` outside (0, 1], ``full_bs`` or
            ``probe_rounds`` below 1, a negative ``hysteresis``, ``dwell`` or
            ``drift``, or ``probe_interval`` not ``1 <= first <= last``.
    """

    def __init__(
        self,
        costs: RoundCosts,
        *,
        caps: Sequence[int],
        w0: bool,
        alpha: float = 0.3,
        full_bs: int = 16,
        hysteresis: float = 0.02,
        dwell: int = 8,
        probe_rounds: int = 4,
        probe_interval: tuple[int, int] = (64, 1024),
        drift: float = 0.1,
    ) -> None:
        lo, hi = probe_interval
        _require_caps(tuple(caps))
        _require(0.0 < alpha <= 1.0, f"alpha {alpha} must be in (0, 1]")
        _require(full_bs >= 1, f"full_bs {full_bs} must be at least 1")
        _require(probe_rounds >= 1, f"probe_rounds {probe_rounds} must be at least 1")
        _require(
            hysteresis >= 0 and dwell >= 0 and drift >= 0,
            f"hysteresis {hysteresis}, dwell {dwell}, drift {drift} must not be "
            "negative",
        )
        _require(
            1 <= lo <= hi,
            f"probe_interval {probe_interval} must hold 1 <= first <= last",
        )
        self.costs = costs
        self.caps = tuple(caps)
        self._index = {cap: i for i, cap in enumerate(self.caps)}
        self.w0 = w0
        self.alpha = alpha
        self.full_bs = full_bs
        self.hysteresis = hysteresis
        self.dwell = dwell
        self.probe_rounds = probe_rounds
        self.min_interval, self.max_interval = probe_interval
        self.drift = drift
        # AL(C): EMA of the batch's mean accepted tokens (None: never seen)
        # with the weight it holds (_ema), and the slower EMA the drift check
        # follows. Per size band and cap, its gain (at least 1) over the next
        # narrower cap: the ratio of the two caps' EMAs over the rounds that
        # ran it, kept as (its EMA, the narrower's, their weight).
        self.al: dict[int, float | None] = {cap: None for cap in self.caps}
        self.gain: dict[int, dict[int, float]] = {}
        self._al_weight = {cap: 0.0 for cap in self.caps}
        self._pairs: dict[int, dict[int, tuple[float, float, float]]] = {}
        self._slow: dict[int, float | None] = {cap: None for cap in self.caps}
        self._slow_weight = {cap: 0.0 for cap in self.caps}
        # Requests the widest cap's rounds delivered to, until full_bs.
        self._warmup = 0
        # Per cap: the EMA of its rounds' depth; per size band and cap, of
        # its verify graph widths, which a band's batches pick apart.
        self.depth: dict[int, float | None] = {cap: None for cap in self.caps}
        self.mix: dict[tuple[int, int], dict[int, float]] = {}
        # The verify graph widths per request: W=0's root row, then the caps'.
        self.widths = ((1,) if w0 else ()) + self.caps
        self.cur = self.caps[-1]
        self.rounds = 0
        self._since_switch = dwell
        self._probe_left = 0
        self._interval = self.min_interval
        self._next_probe = self.min_interval
        self._probe_switched = False
        self._probe_al: float | None = None
        # The size bands a probe (or a round at the widest cap) covered.
        self._bands: set[int] = set()
        # Rounds per cap since the last summary, and switches and probes.
        self._counts: collections.Counter[int] = collections.Counter()
        self.switches = 0
        self.probes = 0

    # --- Estimates ---

    def _gains(self, band: int, cap: int) -> float | None:
        """``cap``'s gain in ``band``, else in the nearest band holding one."""
        held = [b for b, gains in self.gain.items() if cap in gains]
        if not held:
            return None
        nearest = min(held, key=lambda b: (abs(b - band), -b))
        return self.gain[nearest][cap]

    def _seen(self, cap: int) -> float | None:
        """``cap``'s EMA, at least a narrower cap's (a wider verify accepts at
        least as much), None before anything was seen."""
        best = None
        for c in self.caps:
            if c > cap:
                break
            value = self.al[c]
            if value is not None and (best is None or value > best):
                best = value
        return best

    def estimate(self, cap: int, band: int) -> float | None:
        """``AL(cap)`` for a batch in size ``band``: the EMAs (:meth:`_seen`),
        except above a running cap holding one, where it is the running cap's
        times the band's gains between them as they last ran (the acceptance
        moves together while the wider caps' gain over it changes slowly;
        their own EMAs age between probes). Never above ``cap``: a verify of
        ``cap`` nodes, the root's included, delivers at most that many."""
        cur = self.cur
        if cur < cap and self.al.get(cur) is not None:
            value = self._seen(cur)
            for c in self.caps:
                if cur < c <= cap:
                    gain = self._gains(band, c)
                    if gain is not None:
                        value *= gain
            return min(value, cap)
        return self._seen(cap)

    def _depth(self, key: int, cap: int) -> float | None:
        """``D_C``: its rounds' EMA, else the measured rounds' depth at ``C``
        scaled by the running cap's EMA over its measured one (None: neither)."""
        if self.depth[cap] is not None:
            return self.depth[cap]
        prior = self.costs.prior(key, cap)
        if prior is None:
            return None
        base = prior["depth"]
        ref = self.costs.prior(key, self.cur)
        if ref and self.depth.get(self.cur) is not None and ref["depth"] > 0:
            base *= self.depth[self.cur] / ref["depth"]
        return base

    def _mix(self, key: int, cap: int, band: int) -> dict[int, float]:
        """``mix_C`` in size ``band``: its rounds', else the measured rounds'
        on graph ``key``, else ``C`` alone; each width priced as the narrowest
        verify graph holding it (a measurement's widths may not be this
        server's)."""
        mix = self.mix.get((band, cap))
        if not mix:
            prior = self.costs.prior(key, cap)
            mix = {int(w): s for w, s in prior["mix"].items()} if prior else {cap: 1.0}
        out: dict[int, float] = {}
        for width, share in mix.items():
            graph = next((w for w in self.widths if w >= width), self.caps[-1])
            out[graph] = out.get(graph, 0.0) + share
        return out

    def rate(self, key: int, ctx: float, cap: int, bs: int) -> float | None:
        """Accepted tokens per millisecond at ``cap`` for ``bs`` requests on
        decode graph ``key`` at mean context ``ctx`` (None: unpriced, or a
        cost no round has: a verify of 0 ms or less at a width the cap runs,
        a depth below 0 ms);
        cap 0 (W=0) accepts one token in ``F_1``."""
        costs = self.costs
        if cap == 0:
            ms = costs.verify(key, ctx, 1)
            return None if ms is None or ms <= 0 else 1.0 / ms
        band = size_band(bs)
        al = self.estimate(cap, band)
        dep = costs.depth(key, ctx)
        depth = self._depth(key, cap)
        if al is None or dep is None or dep < 0 or depth is None:
            return None
        verify = 0.0
        for width, share in self._mix(key, cap, band).items():
            ms = costs.verify(key, ctx, width)
            if ms is None:
                # A width the measured rounds ran too rarely to fit at any
                # key: priced as the cap's graph, the widest its verify runs.
                ms = costs.verify(key, ctx, cap)
            if ms is None or ms <= 0:
                return None
            verify += share * ms
        cycle = verify + depth * dep
        return None if cycle <= 0 else al / cycle

    def candidates(self) -> list[int]:
        """The caps a round may take, ascending (W=0's 0 first with ``w0``)."""
        return [0, *self.caps] if self.w0 else list(self.caps)

    # --- Decisions ---

    def _probe_due(self, bs: int) -> bool:
        """Whether a probe of the widest cap starts with the next round of
        ``bs`` requests: its interval passed, or the band never ran it."""
        if self._probe_left > 0 or self.cur == self.caps[-1]:
            return False
        return self.rounds >= self._next_probe or size_band(bs) not in self._bands

    def plan(self, key: int, ctx: float, bs: int) -> int:
        """The cap the next round of ``bs`` requests on decode graph ``key``
        at mean context ``ctx`` takes; changes nothing (:meth:`start_round` commits
        it). The widest cap until ``full_bs`` requests ran it: fewer accepted
        lengths are too noisy to leave it on."""
        candidates = self.candidates()
        widest = candidates[-1]
        if self._probe_left > 0 or self._probe_due(bs) or self._warmup < self.full_bs:
            return widest
        cur = self.cur
        rates = {c: self.rate(key, ctx, c, bs) for c in candidates}
        if rates.get(cur) is None:
            return widest
        best = max((c for c in candidates if rates[c] is not None), key=rates.get)
        if (
            best != cur
            and self._since_switch >= self.dwell
            and rates[best] > rates[cur] * (1.0 + self.hysteresis)
        ):
            return best
        return cur

    def start_round(self, cap: int, bs: int) -> None:
        """Commit the cap of a round of ``bs`` requests (:meth:`plan`'s)."""
        probe = self._probe_due(bs) and cap != self.cur
        self.rounds += 1
        self._counts[cap] += 1
        if cap == self.caps[-1]:
            self._bands.add(size_band(bs))
        if probe:
            # A probe starts (plan returned the widest cap for it).
            self.probes += 1
            self._probe_left = self.probe_rounds
            self._probe_al = self._drift_al()
        if self._probe_left > 0:
            self._probe_left -= 1
            if self._probe_left == 0:
                self._end_probe()
            return
        if cap != self.cur:
            if cap > self.cur > 0 and self.al[self.cur] is not None:
                self._carry_up(cap, size_band(bs))
            self.cur = cap
            self.switches += 1
            self._since_switch = 0
            self._probe_switched = True
            self._probe_al = self._drift_al()
            self._interval = self.min_interval
            self._next_probe = self.rounds + self._interval
        else:
            self._since_switch += 1
            self._check_drift()

    def _carry_up(self, cap: int, band: int) -> None:
        """A switch up to ``cap``: each cap above the running one, up to
        ``cap``, takes the estimate that won the switch (the running cap's
        EMA times the band's gains) as its EMAs. Their own aged while the
        narrower cap ran, and a few requests' rounds would not catch them up
        within ``dwell``: the new cap would price below the old one, switch
        back, and up again."""
        for c in self.caps:
            if self.cur < c <= cap:
                self.al[c] = self._slow[c] = self.estimate(c, band)

    def _end_probe(self) -> None:
        """A probe's rounds were committed: the next probe doubles its
        interval unless a switch happened since the last one."""
        if self._probe_switched:
            self._interval = self.min_interval
        else:
            self._interval = min(self._interval * 2, self.max_interval)
        self._probe_switched = False
        self._next_probe = self.rounds + self._interval

    def _drift_al(self) -> float | None:
        """The accepted length drift follows: the running cap's slower EMA (a
        round's noise barely moves it), at W=0 (whose rounds observe nothing)
        the widest cap's own EMA, which only its probes refresh (a probe's
        few rounds would barely move the slower one)."""
        if self.cur:
            return self._slow[self.cur]
        return self._seen(self.caps[-1])

    def _check_drift(self) -> None:
        """The accepted length drift follows (:meth:`_drift_al`) moved by more
        than ``drift`` since the last probe or switch: the next probe comes
        within ``min_interval`` rather than a doubled interval. Its slower
        EMA keeps one request's noisy accepted lengths from crossing
        ``drift`` while the acceptance holds."""
        if self._probe_al is None:
            return
        al = self._drift_al()
        if al is not None and abs(al / self._probe_al - 1.0) > self.drift:
            self._probe_al = al
            if self._interval > self.min_interval:
                self._interval = self.min_interval
                self._next_probe = min(
                    self._next_probe, self.rounds + self.min_interval
                )

    # --- Observations ---

    def _observed(self, cap: int) -> bool:
        """Whether a round under ``cap`` teaches anything: W=0's (cap 0)
        drafts no tree.

        Raises:
            ValueError: ``cap`` is neither 0 nor one of ``caps``.
        """
        if cap == 0:
            return False
        _require(cap in self._index, f"cap {cap} is neither 0 nor one of {self.caps}")
        return True

    def observe(self, cap: int, bs: int, sums: Sequence[int]) -> None:
        """A clean verify of trees drafted under ``cap`` delivered ``sums[i]``
        nodes in their first ``caps[i]`` ranks, summed over the ``bs``
        requests it delivered any to.

        Raises:
            ValueError: ``cap`` is neither 0 nor one of ``caps``.
        """
        if not self._observed(cap) or bs <= 0:
            return
        share = min(bs / self.full_bs, 1.0)
        a = 1.0 - (1.0 - self.alpha) ** share
        slow = 1.0 - (1.0 - self.alpha / _DRIFT_SLOWER) ** share
        if cap == self.caps[-1]:
            self._warmup += bs
        band = size_band(bs)
        gains = self.gain.setdefault(band, {})
        pairs = self._pairs.setdefault(band, {})
        narrower = None
        for i, c in enumerate(self.caps):
            if c > cap:
                break
            value = sums[i] / bs
            self.al[c], self._al_weight[c] = _ema(
                self.al[c], self._al_weight[c], value, a
            )
            self._slow[c], self._slow_weight[c] = _ema(
                self._slow[c], self._slow_weight[c], value, slow
            )
            if narrower is not None:
                wide, narrow, weight = pairs.get(c, (None, None, 0.0))
                wide = _ema(wide, weight, value, a)[0]
                narrow, weight = _ema(narrow, weight, narrower, a)
                pairs[c] = (wide, narrow, weight)
                if narrow > 0:
                    gains[c] = max(wide / narrow, 1.0)
            narrower = value

    def observe_round(self, cap: int, depth: int) -> None:
        """A drafting round under ``cap`` ran ``depth`` depths.

        Raises:
            ValueError: ``cap`` is neither 0 nor one of ``caps``.
        """
        if not self._observed(cap):
            return
        old = self.depth[cap]
        self.depth[cap] = depth if old is None else old + self.alpha * (depth - old)

    def observe_width(self, cap: int, width: int, bs: int) -> None:
        """A verify of ``bs`` requests' trees drafted under ``cap`` ran at
        graph width ``width`` per request. A width whose share fell below
        ``_STOPPED_SHARE`` of a round's weight leaves the mix.

        Raises:
            ValueError: ``cap`` is neither 0 nor one of ``caps``.
        """
        if not self._observed(cap):
            return
        mix = self.mix.setdefault((size_band(bs), cap), {})
        a = self.alpha
        if not mix:
            mix[width] = 1.0
            return
        for w in mix:
            mix[w] *= 1.0 - a
        mix[width] = mix.get(width, 0.0) + a
        stopped = [w for w, s in mix.items() if s < _STOPPED_SHARE * a]
        if stopped:
            # The widths still running take the stopped ones' share, so the
            # shares keep summing to 1.
            for w in stopped:
                del mix[w]
            total = sum(mix.values())
            for w in mix:
                mix[w] /= total

    def summary(self) -> str:
        """A log line of the running cap, the accepted lengths, and the rounds
        per cap since the last summary (which it resets)."""
        al = " ".join(f"{c}:{v:.2f}" for c, v in self.al.items() if v is not None)
        rounds = " ".join(f"{c}:{n}" for c, n in sorted(self._counts.items()))
        self._counts.clear()
        return (
            f"online W cap {self.cur}, AL {al or '-'}, rounds {rounds}, "
            f"switches {self.switches}, probes {self.probes}"
        )


class SweepVerifyWidth:
    """Runs every cap in turn, ``block`` rounds each, widest first (W=0,
    cap 0, last when ``w0``), so that :class:`round_costs.RoundTimer` times
    every cap's rounds for the round cost fit. Its methods are
    :class:`OnlineVerifyWidth`'s, deciding nothing from the observations.

    Raises:
        ValueError: ``caps`` not positive and ascending, or ``block`` below 1.
    """

    def __init__(
        self,
        *,
        caps: Sequence[int],
        w0: bool,
        block: int = 6,
    ) -> None:
        _require_caps(tuple(caps))
        _require(block >= 1, f"block {block} must be at least 1")
        self.caps = tuple(caps)
        self.w0 = w0
        self.block = block
        self.rounds = 0
        self._counts: collections.Counter[int] = collections.Counter()

    def plan(self, key: int, ctx: float, bs: int) -> int:
        cycle = sorted(self.caps, reverse=True)
        if self.w0:
            cycle.append(0)
        return cycle[(self.rounds // self.block) % len(cycle)]

    def start_round(self, cap: int, bs: int) -> None:
        self.rounds += 1
        self._counts[cap] += 1

    def observe(self, cap: int, bs: int, sums: Sequence[int]) -> None:
        pass

    def observe_round(self, cap: int, depth: int) -> None:
        pass

    def observe_width(self, cap: int, width: int, bs: int) -> None:
        pass

    def summary(self) -> str:
        """A log line of the rounds per cap since the last summary (which it
        resets)."""
        rounds = " ".join(f"{c}:{n}" for c, n in sorted(self._counts.items()))
        self._counts.clear()
        return f"sweep W rounds {rounds}"


class AcceptCounts:
    """Each request's delivered nodes within its tree's first ``caps[i]``
    ranks, and whether it delivered any (the last column), counted on the
    device behind the forward (:meth:`count`), copied to pinned host memory
    (:meth:`enqueue`) and read at the next forward's (:meth:`harvest`): a
    fixed lag, so every TP rank learns from the same rounds. By then the
    round the copy follows has finalized (the next forward's ``verify_num``
    wait), so the event wait returns at once. Its device tensors persist:
    construct it inside the memory saver's region for runtime state."""

    def __init__(self, caps: Sequence[int], window: int, max_bs: int, device) -> None:
        self.window = window
        self.caps = torch.tensor(list(caps), dtype=torch.int64, device=device)
        self._depths = torch.arange(window, device=device)
        columns = len(caps) + 1
        self.counts = torch.zeros((max_bs, columns), dtype=torch.int32, device=device)
        self._free = [
            (
                torch.zeros((max_bs, columns), dtype=torch.int32, pin_memory=True),
                torch.cuda.Event(),
            )
            for _ in range(2)
        ]
        self._pending: collections.deque = collections.deque()

    def count(self, path: torch.Tensor, lengths: torch.Tensor) -> None:
        """From the verify's accepted path (``[bs, window]`` node indices
        within each tree, root first, ``-1`` past the path; a verify of cap
        ``C`` holds a tree's first ``C`` nodes) and the tokens each request
        delivered (``lengths``: the stop conditions' cut, 0 once it
        finished): the path's first ``lengths`` nodes count."""
        bs = path.shape[0]
        delivered = self._depths < lengths[:, None]
        ranks = torch.where(delivered, path, self.window)
        self.counts[:bs, :-1].copy_((ranks[:, :, None] < self.caps).sum(dim=1))
        self.counts[:bs, -1].copy_(lengths > 0)

    def enqueue(self, bs: int, meta: dict) -> None:
        """Copy the first ``bs`` requests' counts behind the current
        stream's work, for the next :meth:`harvest`."""
        if not self._free:
            raise RuntimeError("EAGLE-Harness accepted counts queued unharvested")
        counts, event = self._free.pop()
        counts[:bs].copy_(self.counts[:bs], non_blocking=True)
        event.record()
        self._pending.append((counts, event, bs, meta))

    def harvest(self) -> list[tuple[dict, list[int]]]:
        """Every copy queued so far, oldest first: (meta, the per-cap sums
        and the requests that delivered any, last)."""
        out = []
        while self._pending:
            counts, event, bs, meta = self._pending.popleft()
            event.synchronize()
            out.append((meta, counts[:bs].sum(dim=0).tolist()))
            self._free.append((counts, event))
        return out
