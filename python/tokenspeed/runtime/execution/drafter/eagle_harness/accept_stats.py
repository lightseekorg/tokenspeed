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

"""EAGLE-Harness acceptance curves per verify width
(``TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS``), logged with the round stats."""

from __future__ import annotations

import time
from collections.abc import Iterable

import torch

__all__ = ["AcceptStats", "booked_batch_sizes"]


def booked_batch_sizes(cost_batch_sizes: Iterable[int], max_bs: int) -> list[int]:
    sizes = sorted(cost_batch_sizes)
    return [0] + [
        max((m for m in sizes if m <= bs), default=0) for bs in range(1, max_bs + 1)
    ]


class AcceptStats:
    """Actual and predicted accepted lengths per verify width. A tree lists its
    nodes in rank order, so a round verified at width W also gives its accepted
    length at every narrower width (the path's nodes in the first w slots)."""

    def __init__(
        self, window: int, cost_batch_size, max_bs: int, device: torch.device
    ) -> None:
        self.window = window
        self.path = torch.full((max_bs, window), -1, dtype=torch.int32, device=device)
        # Each request's committed tokens after stop trimming (0 once finished);
        # the curves count delivered tokens, not the untrimmed path.
        self.lengths = torch.full((max_bs,), window, dtype=torch.int32, device=device)
        self.cost_batch_size = cost_batch_size
        self.device = device
        # Rows: actual sums, predicted sums, [requests, flat rounds]. Allocated
        # with the drafter (memory saver region): serving books into views.
        buckets = sorted(set(cost_batch_size[1:]) - {0})
        self._bucket = {b: i for i, b in enumerate(buckets)}
        self._all_sums = torch.zeros(
            (len(buckets), window, 3, window), dtype=torch.float64, device=device
        )
        self._sums: dict[tuple[int, int], torch.Tensor] = {}
        # (cost batch size, verify width) -> [rounds, host seconds].
        self._times: dict[tuple[int, int], list[float]] = {}
        self._widths = torch.arange(1, window + 1, device=device)
        self._tree_bs: int | None = None
        self._verify_width: int | None = None
        # The last open: (time, batch size or None if it books no time, width).
        self._last: tuple[float, int | None, int | None] | None = None
        # The round before the pending one was clean (same batch, no prefill).
        self._settled = False

    def open_round(self, bs: int, extends: bool) -> None:
        now = time.perf_counter()
        # Consumed: a verify that sets no width books nothing, not a stale one.
        width, self._verify_width = self._verify_width, None
        last, self._last = self._last, (now, None if extends else bs, width)
        clean = last is not None and last[1] == bs and not extends
        # The host runs a forward ahead, so a round's time holds the verify
        # before it: only a clean round after a clean one at one width books.
        if clean and self._settled and width == last[2]:
            if width is not None and self.cost_batch_size[bs]:
                key = (self.cost_batch_size[bs], width)
                t = self._times.setdefault(key, [0, 0.0])
                t[0] += 1
                t[1] += now - last[0]
        self._settled = clean
        self._tree_bs = None if extends else bs

    def interrupt(self) -> None:
        """Host work ran since the open (a mid-chunk prefill, a log sync): neither
        this round nor the next books time; its curve still does."""
        if self._last is not None:
            self._last = (self._last[0], None, self._last[2])

    def verify_width(self, width: int) -> None:
        self._verify_width = width

    def accepted(
        self, bs: int, num_extends: int, ranked: torch.Tensor, flat: torch.Tensor
    ) -> None:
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
        # Accepted length at width w: the path's slots below w (root included), a
        # prefix of it, of which a stopped request commits its length at most.
        per_request = (slots[:, :, None] < self._widths[None, None, :]).sum(dim=1)
        actual = torch.minimum(per_request, self.lengths[:bs, None]).sum(dim=0)
        # A flat round ranks the flattened batch: counted only, unless bs == 1.
        keep = ((flat.reshape(()) == 0) | (bs == 1)).to(torch.float64)
        sums[0].add_(actual.to(torch.float64) * keep)
        sums[1].add_(ranked[:n].to(torch.float64) * (bs * keep))
        sums[2, 0].add_(bs * keep)
        sums[2, 1].add_(1 - keep)

    def summary(self) -> str:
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
                    pow2 = [1 << i for i in range(width.bit_length()) if 1 << i < width]
                    curve = " ".join(
                        f"{w}:{float(s[0, w - 1]) / requests:.3f}/"
                        f"{float(s[1, w - 1]) / requests:.3f}"
                        for w in [*pow2, width]
                    )
                    text += f" {int(requests)}q [{curve}]"
                if float(s[2, 1]) > 0:
                    text += f" flat {int(s[2, 1])}"
            parts.append(text)
        # The window first: offline_w refuses logs of another one.
        return f"window {self.window}: " + " | ".join(parts)
