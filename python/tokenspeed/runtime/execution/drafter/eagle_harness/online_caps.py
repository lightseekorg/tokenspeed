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

"""EAGLE-Harness online verify caps in serving: the round caps
(``drafter.RootVerifyCaps``) that ``EagleHarness._use_online_caps`` gives its
tree rounds under the online (or sweep) verify width policy. Each decode
round's cap is :class:`online_w.OnlineVerifyWidth`'s (the sweep's,
:class:`online_w.SweepVerifyWidth`: every cap in turn, which a
:class:`round_costs.RoundTimer` times), and the caps learn from the rounds
they cap (``drafter.RoundCapsFeedback``)."""

from __future__ import annotations

import torch

from tokenspeed.runtime.execution.drafter.eagle_harness.online_w import (
    AcceptCounts,
    OnlineVerifyWidth,
    SweepVerifyWidth,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.round_costs import RoundTimer

__all__ = ["OnlineRoundCaps"]


class OnlineRoundCaps:
    """Round caps from ``width``'s plans, W=0 included where ``width.w0``
    (its rounds' roots verify one row each), learning from the rounds they
    cap: each clean verify's graph width and, a forward late (``counts``),
    its delivered ranks, and each drafting round's depth.

    A decode graph's round takes ``width``'s plan at the padded batch and
    the batch's mean cached length. A round with prefills keeps the running
    cap (its next forward is mostly a decode graph); an eager decode, which
    verifies the full window, takes the widest. ``timer`` (the sweep's, on
    one rank) times every decode forward's round under its cap."""

    def __init__(
        self,
        width: OnlineVerifyWidth | SweepVerifyWidth,
        counts: AcceptCounts,
        timer: RoundTimer | None = None,
    ) -> None:
        self.width = width
        self.counts = counts
        self.timer = timer
        # The cap of the trees the next verify reads: the last round's.
        self.tree_cap = width.caps[-1]
        # The decode graph and mean cached length of the last W=0 plan
        # (next_round_w0), whose one-row verify's round book_w0_round books.
        self._w0_key: tuple[int, float] | None = None

    # --- RootVerifyCaps ---

    def round_cap(
        self,
        *,
        bs: int,
        batch: int,
        ctx_len: int,
        graph_bs: int | None,
        num_extends: int,
    ) -> int:
        del batch
        width = self.width
        graph = graph_bs is not None
        key = graph_bs if graph else bs
        if num_extends > 0:
            cap = self.tree_cap
        elif not graph:
            cap = width.caps[-1]
        else:
            cap = width.plan(key, ctx_len, bs)
            width.start_round(cap, bs)
        self._open(cap, bs=bs, ext=num_extends, key=key, graph=graph, ctx=ctx_len)
        return cap

    def captures_root_verify(self, graph_bs: int) -> bool:
        del graph_bs
        return self.width.w0

    def next_round_w0(self, *, bs: int, ctx_len: int, graph_bs: int) -> bool:
        # plan changes nothing: book_w0_round (or round_cap) commits it.
        self._w0_key = (graph_bs, ctx_len)
        return self.width.plan(graph_bs, ctx_len, bs) == 0

    def book_w0_round(self, *, bs: int) -> None:
        self.width.start_round(0, bs)
        key, ctx = self._w0_key
        self._open(0, bs=bs, ext=0, key=key, graph=True, ctx=ctx)

    def _open(self, cap: int, **fields) -> None:
        self.tree_cap = cap
        if self.timer is not None:
            self.timer.open(cap=cap, **fields)

    # --- RoundCapsFeedback ---

    def verify_laid_out(self, *, width: int, bs: int, clean: bool) -> None:
        """A decode graph forwards ``width`` rows per request of ``bs``
        requests, before its verify; ``clean``: they verify the last round's
        trees alone, drafted under the running cap."""
        if clean:
            self.width.observe_width(self.tree_cap, width, bs)
        if self.timer is not None:
            self.timer.forward(width, self.tree_cap)

    def verified(self, path: torch.Tensor | None, lengths: torch.Tensor) -> None:
        """A forward's verify committed, on its stream: learn the delivered
        ranks queued a forward ago, and queue this verify's from its accepted
        path (``[bs, window]``; None: not a clean verify of the last round's
        trees) and the tokens each request delivered (``lengths``)."""
        for meta, sums in self.counts.harvest():
            self.width.observe(meta["cap"], sums[-1], sums[:-1])
        # A W=0 round's roots teach nothing.
        if path is not None and self.tree_cap:
            self.counts.count(path, lengths)
            self.counts.enqueue(path.shape[0], {"cap": self.tree_cap})

    def depth_launched(self) -> None:
        """A drafting round launched its next depth, on the round stream."""
        if self.timer is not None:
            self.timer.depth()

    def round_finalized(self, depth: int) -> None:
        """The pending round wrote its verify trees after ``depth`` depths, on
        the round stream."""
        if self.timer is not None:
            self.timer.finalized()
        self.width.observe_round(self.tree_cap, depth)

    def summary(self) -> str:
        """The round stats' line of the caps (which it resets)."""
        return self.width.summary()
