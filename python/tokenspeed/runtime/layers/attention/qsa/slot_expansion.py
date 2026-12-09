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

"""Per-layer ownership of a physical slot expansion for eager sparse QSA."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.attention.qsa.metadata import QSALayout, QSASelection


@dataclass
class DeferredQSASlots:
    """Borrow one layer's live layout until its attention consumes the selection."""

    selected_blocks: torch.Tensor
    complete_blocks: torch.Tensor
    positions: torch.Tensor
    requests: torch.Tensor
    full_page_table: torch.Tensor
    page_size: int
    ratio: int
    token_topk: int
    enable_pdl: bool
    expand: Callable[..., torch.Tensor]
    _slots: torch.Tensor | None = field(init=False, default=None, repr=False)

    def check_owner(self, selection: QSASelection, layout: QSALayout) -> None:
        if (
            selection.selected_slots is not self
            or selection.selected_blocks is not self.selected_blocks
            or layout.full_page_table is not self.full_page_table
            or layout.logical_positions is not self.positions
            or layout.request_indices is not self.requests
            or layout.complete_blocks is not self.complete_blocks
            or layout.full_kernel_page_size != self.page_size
            or selection.block_size != self.ratio
        ):
            raise RuntimeError("stale deferred QSA selection or row layout")

    def materialize(self) -> torch.Tensor:
        if self._slots is None:
            self._slots = self.expand(
                self.selected_blocks,
                self.complete_blocks,
                self.positions,
                self.requests,
                self.full_page_table,
                self.page_size,
                self.ratio,
                self.token_topk,
                enable_pdl=self.enable_pdl,
            )
        return self._slots


def physical_slots(slots: torch.Tensor | DeferredQSASlots) -> torch.Tensor:
    return slots.materialize() if isinstance(slots, DeferredQSASlots) else slots


def slots_for_attention(
    blocks: torch.Tensor,
    complete: torch.Tensor,
    positions: torch.Tensor,
    requests: torch.Tensor,
    full_page_table: torch.Tensor,
    page_size: int,
    ratio: int,
    token_topk: int,
    *,
    enable_pdl: bool,
    defer_slots: bool,
    expand: Callable[..., torch.Tensor],
) -> torch.Tensor | DeferredQSASlots:
    inputs = (
        blocks,
        complete,
        positions,
        requests,
        full_page_table,
        page_size,
        ratio,
        token_topk,
    )
    if defer_slots:
        return DeferredQSASlots(*inputs, enable_pdl=enable_pdl, expand=expand)
    return expand(*inputs, enable_pdl=enable_pdl)
