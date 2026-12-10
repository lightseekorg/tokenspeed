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

"""Draft-tree inputs the attention leaves read.

Target verify: every query row of a request sees the whole committed prefix
and, among the verify window's ``N`` nodes, exactly the ancestors named by its
mask. Drafting: ``K`` lane rows per request over the accepted prefix and their
ancestors' slots in the draft cache's lane window. Leaves without a tree path keep these unset
and the service refuses tree drafting for them.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.attention.backends.paged.base import (
        PagedAttentionBackend,
    )

__all__ = ["TreeCascadeRows", "TreeDraftInputs", "TreeVerifyInputs"]


class TreeVerifyInputs:
    """Per-step tree metadata the verify leaves read (one object, shared)."""

    def __init__(
        self,
        mask: torch.Tensor,
        num_nodes: int,
        parent: torch.Tensor,
    ) -> None:
        """Args:
        mask: ``[max_bs * N]`` int64 ancestor-or-self mask per window row,
            refreshed every step by the executor.
        num_nodes: ``N``, verify window width.
        parent: ``[max_bs, N]`` int32 parent node per window row (``-1`` for
            the root), refreshed every step by the executor.
        """
        self.mask = mask
        self.num_nodes = num_nodes
        self.parent = parent
        # A narrower verify of several requests (``pack``) forwards each
        # request's leading ``rows`` nodes; their mask words and parents,
        # request-major and contiguous.
        self.narrow_mask = torch.zeros_like(mask)
        self.narrow_parent = torch.full_like(parent, -1)
        self._packed: tuple[int, int] | None = None

    def _narrow(self, bs: int, rows: int) -> bool:
        """Whether ``bs`` requests' leading ``rows`` nodes are not a prefix of
        the window buffers (several requests, fewer rows than the window)."""
        if rows == self.num_nodes or bs <= 1:
            return False
        if self._packed != (bs, rows):
            raise RuntimeError(
                f"a {rows}-row verify of {bs} requests reads tree metadata that "
                f"was not packed (packed: {self._packed})"
            )
        return True

    def pack(self, bs: int, rows: int) -> None:
        """Gather ``bs`` requests' leading ``rows`` nodes' mask words and
        parents into the narrow buffers (graph-capturable). Rows a request's
        tree does not fill repeat the root and are never accepted; ancestor
        order puts every verified node's ancestors among its leading rows."""
        n = self.num_nodes
        if rows > n:
            raise ValueError(f"a {rows}-row verify exceeds the {n}-node window")
        self.narrow_mask[: bs * rows].view(bs, rows).copy_(
            self.mask[: bs * n].view(bs, n)[:, :rows]
        )
        self.narrow_parent.view(-1)[: bs * rows].view(bs, rows).copy_(
            self.parent[:bs, :rows]
        )
        self._packed = (bs, rows)

    def unpack(self) -> None:
        """End a narrower verify: the window buffers apply again."""
        self._packed = None

    def row_mask(self, bs: int, rows: int) -> torch.Tensor:
        """``[bs * rows]`` int64 mask words of each request's leading ``rows``
        nodes, request-major."""
        if self._narrow(bs, rows):
            return self.narrow_mask[: bs * rows]
        if rows != self.num_nodes and bs == 1:
            return self.mask[:rows]
        return self.mask[: bs * rows]

    def row_ancestors(self, bs: int, rows: int) -> torch.Tensor:
        """``[bs, rows]`` int64 ancestor masks of the leading ``rows`` nodes."""
        if self._narrow(bs, rows):
            return self.narrow_mask[: bs * rows].view(bs, rows)
        return self.mask.view(-1, self.num_nodes)[:bs, :rows]

    def row_parent(self, bs: int, rows: int) -> torch.Tensor:
        """``[bs, rows]`` int32 parents of the leading ``rows`` nodes."""
        if self._narrow(bs, rows):
            return self.narrow_parent.view(-1)[: bs * rows].view(bs, rows)
        return self.parent[:bs, :rows]


class TreeDraftInputs:
    """Drafting lanes of a draft tree: ``K`` query rows per request per step.

    Each request's lane window is the ``(S - 1) * K`` draft-cache slots after
    its accepted frontier: step ``s`` lane ``r`` writes slot
    ``frontier + (s - 1) * K + r`` through the attention prologue, like any
    draft step. A lane row sees the committed prefix and, among the window,
    its own ancestors (``lane_mask`` bit ``j`` for window slot ``j``). Window
    K/V are only valid while this round's tree is drafted. The drafter writes
    everything here.

    Lanes read the leaves' live decode tables and write through the draft
    router's decode window. A drafter whose lanes need more (wider windows,
    per-row tables) subclasses this and overrides :meth:`cascade_rows`.
    """

    def __init__(
        self, topk: int, num_steps: int, max_bs: int, device: torch.device
    ) -> None:
        self.topk = topk
        self.num_slots = (num_steps - 1) * topk
        # True while a lane forward (drafting steps 1 .. S - 1) runs.
        self.active = False
        self.lane_mask = torch.zeros((max_bs * topk,), dtype=torch.int64, device=device)
        # Committed draft keys per request, and those plus the lane window.
        self.frontier = torch.zeros((max_bs,), dtype=torch.int32, device=device)
        self.window_seq_lens = torch.zeros((max_bs,), dtype=torch.int32, device=device)

    @contextmanager
    def lane_forward(self) -> Iterator[None]:
        """Mark a lane forward for its duration; a raising forward must not leave later forwards on the lane cascade."""
        self.active = True
        try:
            yield
        finally:
            self.active = False

    def set_frontier(self, bs: int, frontier: torch.Tensor) -> None:
        self.frontier[:bs].copy_(frontier[:bs])
        torch.add(self.frontier[:bs], self.num_slots, out=self.window_seq_lens[:bs])

    def cascade_rows(self, leaf: PagedAttentionBackend, bs: int) -> TreeCascadeRows:
        """The cascade ``leaf`` runs for the first ``bs`` requests' lane rows."""
        return TreeCascadeRows(
            page_table=leaf.page_table_buf[:bs],
            seq_lens=self.window_seq_lens[:bs],
            prefix_lens=self.frontier[:bs],
            mask=self.lane_mask[: bs * self.topk],
            rows=self.topk,
            window=self.num_slots,
        )


@dataclass(frozen=True)
class TreeCascadeRows:
    """One decode forward's draft-tree attention (verify nodes or drafting lanes):
    ``rows`` query rows per request over its committed prefix and a
    ``window``-key tree window at the end of its keys."""

    page_table: torch.Tensor  # [bs, max_pages] kernel pages
    seq_lens: torch.Tensor  # [bs] keys per request, the window included
    prefix_lens: torch.Tensor  # [bs] committed keys before the window
    mask: torch.Tensor  # [bs * rows * cdiv(window, 64)] int64 window visibility
    rows: int
    window: int
    # Per lane row, for a sliding-window layer that decodes each row's prefix alone.
    row_page_table: torch.Tensor | None = None
    row_prefix_lens: torch.Tensor | None = None
