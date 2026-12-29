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

"""Optional DP8 W8 feedback from completed CUDA graphs. No extra collective."""

import logging
from collections import deque
from math import isfinite
from statistics import median

import numpy as np

log = logging.getLogger(__name__)
TIERS = (24, 32, 48)
EMA_ALPHA = 0.05
# Leader sends (per-BS context ceiling, executed tier, elapsed ms, reserved zero).
# Keep feedback statistics, host cost and existing decision traces at the same offsets.
FIELDS = 4 + 2 * 3 + 2 + 1  # include separate exposed cost


class GraphTimer:
    """Supply one completed measurement to all peers without a new collective."""

    def __init__(self, tiers=TIERS):
        self.tiers = tiers
        self.pending = deque()
        self.free = []
        self.generation = 0
        self.reset()

    def reset(self):
        self.generation += 1
        self.upper = None
        self.sample = None
        self.count = 0
        self.counts = {q: 0 for q in self.tiers}

    def start(self):
        if self.free:
            pair = self.free.pop()
        elif len(self.pending) < 8:
            import torch

            pair = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
        else:
            return None
        pair[0].record()
        return pair

    def end(self, pair, q):
        pair[1].record()
        self.pending.append((pair, q, self.upper, self.generation))

    def next_sample(self):
        # A vetoed/non-full step never reaches LiveVerify.select. Reuse the
        # observation until the next successful exchange, then consume it once.
        if self.sample is not None:
            return self.sample
        while self.pending and self.pending[0][0][1].query():
            pair, q, upper, generation = self.pending.popleft()
            self.free.append(pair)
            if generation != self.generation or q not in self.tiers or upper is None:
                continue
            ms = pair[0].elapsed_time(pair[1])
            if 0 < ms < 1000:
                self.sample = (upper, q, ms)
                self.count += 1
                self.counts[q] += 1
                return self.sample
        return (0, 0, 0.0)


class LiveVerify:
    """Only active for the calibrated fully occupied DP8 W8 variant."""

    def __init__(self, level, rank, bs=6, tiers=TIERS):
        if len(tiers) != 3 or not 2 * bs <= tiers[0] < tiers[1] < tiers[2] == 8 * bs:
            raise ValueError("expected two compressed tiers and full W8")
        self.bs = bs
        self.tiers = tiers
        self.full = tiers[-1]
        if level not in (1, 2, 3, 4):
            raise ValueError("bad live policy version")
        self.level = level
        self.rank = rank
        self.timer = GraphTimer(tiers) if rank == 0 else None
        self.reset()

    def reset(self):
        if self.timer is not None:
            self.timer.reset()
        self.eligible = False
        self.steps = 0
        self.prices = {}
        self.reset_risk()
        self.exposed = deque(maxlen=64)
        self.marks = deque()
        self.events = []
        self.last_host = None
        self.rounds = 0
        self.counters = {}
        self.last_detail = None
        self.active_epochs = set()

    def reset_risk(self):
        self.history = deque()
        self.sums = np.zeros(8, dtype=np.float64)
        self.histogram = np.zeros((2, 7), dtype=np.int64)
        self.expected_by_position = np.zeros((2, 7), dtype=np.float64)
        self.stats = (0.0,) * 8
        self.age = 0

    def begin_host(self):
        """Device-visible gaps bracketing only CPU submit and join, no sync."""
        self.rounds += 1
        if self.level < 4 or self.rounds % 16 or len(self.marks) >= 4:
            return None
        import torch

        events = (
            self.events.pop()
            if self.events
            else [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        )
        events[0].record()
        return events

    def finish_host(self, events, submit, join):
        events[3].record()
        self.marks.append((events, submit, join))

    def host_ms(self, fallback):
        while self.marks and self.marks[0][0][3].query():
            ev, submit, join = self.marks.popleft()
            self.events.append(ev)
            visible = min(submit, ev[0].elapsed_time(ev[1])) + min(
                join, ev[2].elapsed_time(ev[3])
            )
            self.last_host = max(0.0, visible)
        return fallback if self.last_host is None else self.last_host

    def track(self, feedback):
        epochs = {feedback.slots[s].epoch for s in feedback.active}
        if self.active_epochs and epochs.isdisjoint(self.active_epochs):
            self.reset_risk()
        self.active_epochs = epochs

    def packet(self, policy_ms):
        update = self.timer.next_sample() if self.timer is not None else (0, 0, 0.0)
        return (*update, 0, *self.stats, self.host_ms(policy_ms))

    def select(self, packets, profile, overhead, min_gain):
        data = packets.live
        if not np.isfinite(data).all():
            return self.full, "bad_live_packet"
        # Only the matching full batch enters this policy. Startup profiles do not overlap
        # and their context ceilings fit exactly in the float32 feedback packet.
        hi = profile.max_context
        upper, tier, ms, reserved = data[0, :4].tolist()
        if reserved or profile.batch_size != self.bs or hi > 2**24:
            return self.full, "bad_live_packet"
        if hi not in self.prices:
            self.prices[hi] = dict(profile.adaptive_step_ms)
            self.prices[hi][self.full] = profile.native_step_ms
        if tier or upper or ms:
            # All eight ranks see the same MAX-reduced startup costs and
            # the same rank-0 sample. It may belong to an earlier bucket.
            row = self.prices.get(upper)
            if row is None or tier not in self.tiers or not 0 < ms < 1000:
                return self.full, "bad_live_packet"
            row[tier] += EMA_ALPHA * (ms - row[tier])
        if self.timer is not None:
            self.timer.sample = None
            self.timer.upper = hi
        self.eligible = True
        self.steps += 1
        self.age += 1
        if self.age > 192:
            self.reset_risk()
        costs = self.prices[hi]
        native = costs[self.full]
        if self.level >= 4:
            self.exposed.append(float(data[:, -1].max()))
            if len(self.exposed) >= 3:
                overhead = median(self.exposed)
        q, reason, detail = self.choose(packets, costs, native, overhead, min_gain)
        if not self.rank:
            key = (q, reason)
            self.counters[key] = self.counters.get(key, 0) + 1
            if self.steps % 512 == 0 or self.steps == 1:
                log.info(
                    "LiveW8 steps=%d ema=%.2f bs=%d context=%d-%d samples=%s "
                    "costs=%s host=%.5f stats=%s decisions=%s positions=%s",
                    self.steps,
                    EMA_ALPHA,
                    profile.batch_size,
                    profile.min_context,
                    hi,
                    self.timer.counts,
                    (costs[self.tiers[0]], costs[self.tiers[1]], native),
                    overhead,
                    detail,
                    self.counters,
                    self.histogram.tolist(),
                )
        self.last_detail = detail
        return q, reason

    def observe(self, logits, accepted):
        """Estimate lost positions ONLY on positive, uncensored full graph rows.

        A submitted correction/bonus occupies one row, so the j-th proposal
        contributes iff accepted > j. No compressed outcome is labelled a miss.
        """
        if not np.isfinite(logits).all() or accepted.min() < 1 or accepted.max() > 8:
            return
        gains = survival(logits)
        labels = accepted[:, None] > POS
        # Same tie order as the device allocator, first proposal never dropped.
        order = np.argsort(-gains[:, 1:].T.ravel(), kind="stable")
        lost = np.ones(6 * self.bs, dtype=bool)
        hist = np.zeros((2, 7), dtype=np.int64)
        model = np.zeros((2, 7), dtype=np.float64)
        row = np.empty(8, dtype=np.float64)
        for i, q in enumerate(self.tiers[:2]):
            lost[order[: q - 2 * self.bs]] = False
            misses = labels[:, 1:] & lost.reshape(6, self.bs).T
            hist[i, 1:] = misses.sum(0)
            model[i, 1:] = (gains[:, 1:] * lost.reshape(6, self.bs).T).sum(0)
            row[3 * i] = model[i].sum()
            row[3 * i + 1] = hist[i].sum()
            row[3 * i + 2] = misses[accepted >= 7].sum()
        row[6:] = accepted.sum(), 1
        self.sums += row
        self.histogram += hist
        self.expected_by_position += model
        self.history.append((row, hist, model))
        if len(self.history) > 48:
            old, counts, estimates = self.history.popleft()
            self.expected_by_position -= estimates
            self.sums -= old
            self.histogram -= counts
        # A sparse position should not dictate the valuation of an entire
        # tier. One prior lost proposal per position shrinks rare residuals.
        expected = np.maximum(0.0, self.expected_by_position)
        calibrated = expected * (self.histogram + 1.0) / (expected + 1.0)
        stats = self.sums.copy()
        stats[[1, 4]] = calibrated.sum(1)
        self.stats = tuple(stats)
        self.age = 0

    def choose(self, packets, costs, native, overhead, min_gain):
        bs = self.bs
        rows = 8 * bs  # eight ranks, each with bs active requests
        unknown = packets.force_full_width[:, :bs]
        known = rows - int(unknown.sum())
        if not known:
            return self.full, "no_peer_feedback", None
        gains = survival(packets.scores[:, :bs])
        if known < rows:
            gains[unknown] = 0.0
            peers = gains.sum((0, 1)) / known
            missing = unknown.sum(1)
        base = rows + float(gains.sum())
        if known < rows:
            base += (rows - known) * peers.sum()
        # Every first draft is reserved. Price the remaining six positions/request.
        if known < rows:
            gains[unknown] = 2.0  # exclude from the known-row loss prefix
        order = np.sort(gains[:, :, 1:].reshape(8, 6 * bs), axis=1)
        stats = packets.live[:, 4:12].sum(axis=0, dtype=np.float64)
        total, samples = stats[6:]
        detail = None
        selected, best, reason = self.full, 1.0 + min_gain, "full"
        for i, q in enumerate(self.tiers[:2]):
            cost = costs[q] + overhead
            if cost <= 0 or not isfinite(cost):
                continue
            if known == rows:
                dropped = order[:, : self.full - q].sum()
            else:
                # Keep fractional mean budgets for unknown rows.
                rem = (bs - missing) * ((self.full - q) / bs)
                j = rem.astype(np.intp)
                prefix = np.cumsum(order, axis=1)
                dropped = (
                    np.where(j, prefix[RANKS, j - 1], 0.0) + (rem - j) * order[RANKS, j]
                ).sum()
                dropped += (rows - known) * (
                    peers[q // bs - 1 :].sum() - (q % bs) / bs * peers[q // bs - 1]
                )
            predicted = dropped / base
            limit = 1.0 - (1.0 + min_gain) * cost / native
            loss, tail = predicted, 0.0
            if self.level >= 2 and samples >= 64 and total > 0:
                expected, missed, long_misses = stats[3 * i : 3 * i + 3]
                tail = long_misses / total
                if self.level >= 3 and expected > 0:
                    # Shrink the shadow estimate to the current prediction.
                    # Give faster changes in the proposal distribution some weight.
                    weight = samples / (samples + 48.0)
                    loss = predicted + weight * (missed - expected) / total
                    loss = max(0.0, loss)
                # A common W8 graph protects the high-acceptance rows without
                # stealing the other requests' row budgets. Charge their full
                # measured contribution to truncation as a lower bound.
                if tail >= limit and loss < limit and selected == self.full:
                    reason = "tail_guard"
                loss = max(loss, tail)
            if i == 1:
                detail = tuple(
                    round(float(x), 6) for x in (predicted, loss, tail, limit, samples)
                )
            rate = (1.0 - loss) * native / cost
            if rate > best:
                selected, best, reason = q, rate, "packed"
        return selected, reason, detail


POS = np.arange(1, 8)
RANKS = np.arange(8)


def survival(logits):
    p = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -60.0, 60.0)))
    return np.cumprod(np.clip(p, 1.0e-5, 1.0 - 1.0e-4), axis=-1)
