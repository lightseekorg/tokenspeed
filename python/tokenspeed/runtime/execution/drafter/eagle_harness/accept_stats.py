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

"""EAGLE-Harness acceptance curves for tuning the verify width
(``TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS``, off by default; logged with the
round stats, every 200 rounds unless ``TOKENSPEED_EAGLE_HARNESS_ROUND_STATS``
sets the interval).

A verify tree lists its nodes in rank order (root first, every node after
its ancestors), so the accepted path of a round verified at width ``W``
also gives the accepted length the round would have had at every narrower
width ``w``: the path's nodes in the first ``w`` slots. Per cost data batch
size (:func:`booked_batch_sizes`) and verify width this books, over the
requests of clean rounds (same batch as the round that drafted the tree, no
prefill; not ranked flat across requests, unless there is only one), the
actual accepted length at each width ``w <= W`` next to the policy's
prediction (its ranked scores' prefix sums, which size the verify), and the
settled rounds' device time (:meth:`AcceptStats.open_round`). W=0 rounds
(the root alone) book their time at width 1 (``bs<B> w1``), which
``offline_w build`` reads as the W=0 round cost.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch

__all__ = ["AcceptStats", "booked_batch_sizes"]


def booked_batch_sizes(cost_batch_sizes: Iterable[int], max_bs: int) -> list[int]:
    """Live batch size (0 to ``max_bs``) -> the cost data batch size its
    rounds book under: the verify width table row it reads, the largest cost
    data batch size not above it (0: none). A decode graph's batch and an
    eager one verify alike (``EagleHarness.prepare_target_forward``)."""
    sizes = sorted(cost_batch_sizes)
    return [0] + [
        max((m for m in sizes if m <= bs), default=0) for bs in range(1, max_bs + 1)
    ]


def _round_start() -> torch.cuda.Event:
    """A timing event the current (the forward's) stream records at a
    round's open."""
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def _curve_widths(width: int) -> list[int]:
    """The widths a ``width`` verify's curve is logged at: the powers of two
    up to ``width``, and ``width``."""
    widths = [1 << i for i in range(width.bit_length()) if 1 << i < width]
    return widths + [width]


class AcceptStats:
    """Actual and predicted accepted lengths per verify width.

    ``draft`` (inside the decode graph) copies the verify's accepted paths
    into :attr:`path`; the host books them at the next round's start.

    Args:
        window: The verify window (widest verify, slots per request).
        cost_batch_size: Live batch size -> the cost data batch size its
            rounds book under (a list indexed by live batch size, entry 0
            unused; 0: not booked; :func:`booked_batch_sizes`).
        max_bs: The largest batch.
        device: The accepted paths' device.
    """

    def __init__(
        self, window: int, cost_batch_size, max_bs: int, device: torch.device
    ) -> None:
        self.window = window
        self.path = torch.full((max_bs, window), -1, dtype=torch.int32, device=device)
        self.cost_batch_size = cost_batch_size
        self.device = device
        # Per cost batch size and verify width, float64 [3, window]: actual
        # sums, predicted sums, [requests, flat rounds, ...] in row 2.
        # Allocated here, with the drafter (in the memory saver's runtime
        # states region): serving books into views of it.
        buckets = sorted(set(cost_batch_size[1:]) - {0})
        self._bucket = {b: i for i, b in enumerate(buckets)}
        self._all_sums = torch.zeros(
            (len(buckets), window, 3, window), dtype=torch.float64, device=device
        )
        # (cost batch size, verify width) -> its booked view.
        self._sums: dict[tuple[int, int], torch.Tensor] = {}
        # (cost batch size, verify width) -> [rounds, seconds].
        self._times: dict[tuple[int, int], list[float]] = {}
        # Settled rounds whose time books once the device reaches the next
        # open: (key, its open's event, the next open's).
        self._timed: list[
            tuple[tuple[int, int], torch.cuda.Event, torch.cuda.Event]
        ] = []
        self._widths = torch.arange(1, window + 1, device=device)
        self._tree_bs: int | None = None
        self._verify_width: int | None = None
        # The last open: (its event, its batch size; None: a prefill round or
        # an interrupted one, whose time books nothing; the width it consumed).
        self._last: tuple[torch.cuda.Event, int | None, int | None] | None = None
        # Whether the round before the pending one was clean (its open and
        # the next at the same batch size, no prefill): the pending round, if
        # clean too, may book its time.
        self._settled = False

    def open_round(self, bs: int, extends: bool, skip: bool) -> None:
        """At a round's start (the tree it drafts is verified by the next
        forward); books the last round's time at its verify width and clears
        the pending width. A W=0 round (``skip``) drafts no tree: the next
        verify forwards its roots alone, at whatever width, so it books its
        time but no curve.

        A round's time is the device time from its open to the next, from
        events the forward's stream records at each open, booked once the
        device has reached the next: one round's drafting and the verify of
        its tree, with any wait for the host. A round books its time when it
        is settled: it and the round before it are clean (their open and the
        next at the same batch size, no prefill) and verify at one width, so
        the time is a steady round's at that batch size and width, which the
        table prices, not one next to a change."""
        now = _round_start()
        # Consumed: a verify that sets no width books nothing, not a stale one.
        width, self._verify_width = self._verify_width, None
        last, self._last = self._last, (now, None if extends else bs, width)
        clean = last is not None and last[1] == bs and not extends
        if clean and self._settled and width == last[2]:
            if width is not None and self.cost_batch_size[bs]:
                self._timed.append(((self.cost_batch_size[bs], width), last[0], now))
        self._settled = clean
        self._tree_bs = None if extends or skip else bs
        self._book(wait=False)

    def _book(self, wait: bool) -> None:
        """Books the settled rounds' times the device has finished (with
        ``wait``, every one: a host sync)."""
        while self._timed and (wait or self._timed[0][2].query()):
            key, start, end = self._timed.pop(0)
            if wait:
                end.synchronize()
            t = self._times.setdefault(key, [0, 0.0])
            t[0] += 1
            t[1] += start.elapsed_time(end) / 1000

    def interrupt(self) -> None:
        """Host work the round's time must not hold ran since its open: a
        forward that opens no round (a prefill-only forward of mid-chunk
        extends, whose chunk would read as a slow decode round) or a host
        sync logging the curves. The round books no time, nor (unsettled)
        the next; its curve (the next verify's) still books."""
        if self._last is not None:
            self._last = (self._last[0], None, self._last[2])

    def verify_width(self, width: int) -> None:
        """The width the pending tree is verified at."""
        self._verify_width = width

    def accepted(
        self, bs: int, num_extends: int, ranked: torch.Tensor, flat: torch.Tensor
    ) -> None:
        """Book the verified round of ``bs`` requests whose accepted paths
        :attr:`path` holds (flat indices, -1 past the path), before the next
        round opens: ``ranked`` the policy's published prefix sums of the
        tree's ranked scores, ``flat`` its flat flag. A flat round's scores
        rank the flattened batch, not each request's nodes: it is only
        counted, unless it has one request, whose flattened scores are its
        own. A W=0 round's verify (the roots alone) has no tree to book
        (:meth:`open_round`)."""
        width = self._verify_width
        if num_extends > 0 or width is None or self._tree_bs != bs or bs <= 0:
            return
        if not self.cost_batch_size[bs]:
            return
        n = self.window
        key = (self.cost_batch_size[bs], width)
        sums = self._sums.get(key)
        if sums is None:
            sums = self._all_sums[self._bucket[key[0]], width - 1]
            self._sums[key] = sums
        path = self.path[:bs]
        valid = path >= 0
        slots = torch.where(valid, path % n, n)
        # Accepted length at width w: the path's slots below w (root included).
        actual = (slots[:, :, None] < self._widths[None, None, :]).sum(dim=(0, 1))
        keep = ((flat.reshape(()) == 0) | (bs == 1)).to(torch.float64)
        sums[0].add_(actual.to(torch.float64) * keep)
        sums[1].add_(ranked[:n].to(torch.float64) * (bs * keep))
        sums[2, 0].add_(bs * keep)
        sums[2, 1].add_(1 - keep)

    def summary(self) -> str:
        """Per ``bs<B> w<W>``: rounds, mean round ms, and at the powers of two
        up to W (and W) the actual / predicted accepted length per request.
        Waits for the device (a host sync)."""
        self._book(wait=True)
        parts = []
        for key in sorted(set(self._sums) | set(self._times)):
            bucket, width = key
            rounds, seconds = self._times.get(key, [0, 0.0])
            text = f"bs{bucket} w{width} {rounds}r"
            if rounds:
                text += f" {1000 * seconds / rounds:.2f}ms"
            sums = self._sums.get(key)
            if sums is not None:
                s = sums.cpu()
                requests = float(s[2, 0])
                if requests > 0:
                    curve = " ".join(
                        f"{w}:{float(s[0, w - 1]) / requests:.3f}/"
                        f"{float(s[1, w - 1]) / requests:.3f}"
                        for w in _curve_widths(width)
                    )
                    text += f" {int(requests)}q [{curve}]"
                if float(s[2, 1]) > 0:
                    text += f" flat {int(s[2, 1])}"
            parts.append(text)
        return " | ".join(parts)
