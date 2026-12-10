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
    """Borrow one layer's live layout until its attention consumes the selection.

    Attributes:
        selected_blocks: Logical block IDs selected for each query row.
        complete_blocks: Borrowed count of fully compressed blocks per row.
        logical_positions: Borrowed absolute token position for each row.
        request_indices: Borrowed index of the request that owns each row.
        full_page_table: Borrowed mapping from logical pages to full-KV pages.
        full_kernel_page_size: Tokens per full-KV page-table entry.
        compress_ratio: Tokens in one compressed block.
        token_topk: Maximum number of tokens drawn from selected blocks per row.
        enable_pdl: Whether expansion uses programmatic dependent launch.
        expand: Callback that maps selected blocks and row layout to physical slots.
    """

    selected_blocks: torch.Tensor
    complete_blocks: torch.Tensor
    logical_positions: torch.Tensor
    request_indices: torch.Tensor
    full_page_table: torch.Tensor
    full_kernel_page_size: int
    compress_ratio: int
    token_topk: int
    enable_pdl: bool
    expand: Callable[..., torch.Tensor]
    _slots: torch.Tensor | None = field(init=False, default=None, repr=False)

    def check_owner(self, selection: QSASelection, layout: QSALayout) -> None:
        """Raise RuntimeError for stale selection or layout inputs.

        The selection must reference this object and its original block tensor.
        Layout tensors must match by identity and page and block sizes by value.
        """
        if (
            selection.selected_slots is not self
            or selection.selected_blocks is not self.selected_blocks
            or layout.full_page_table is not self.full_page_table
            or layout.logical_positions is not self.logical_positions
            or layout.request_indices is not self.request_indices
            or layout.complete_blocks is not self.complete_blocks
            or layout.full_kernel_page_size != self.full_kernel_page_size
            or selection.block_size != self.compress_ratio
        ):
            raise RuntimeError("stale deferred QSA selection or row layout")

    def materialize(self) -> torch.Tensor:
        """Expand once and return the cached slots on subsequent calls.

        The borrowed inputs must remain valid and unchanged until expansion.
        """
        if self._slots is None:
            self._slots = self.expand(
                self.selected_blocks,
                self.complete_blocks,
                self.logical_positions,
                self.request_indices,
                self.full_page_table,
                self.full_kernel_page_size,
                self.compress_ratio,
                self.token_topk,
                enable_pdl=self.enable_pdl,
            )
        return self._slots


def physical_slots(slots: torch.Tensor | DeferredQSASlots) -> torch.Tensor:
    """Return physical slots, materializing a deferred selection on demand."""
    return slots.materialize() if isinstance(slots, DeferredQSASlots) else slots


def slots_for_attention(
    selected_blocks: torch.Tensor,
    complete_blocks: torch.Tensor,
    logical_positions: torch.Tensor,
    request_indices: torch.Tensor,
    full_page_table: torch.Tensor,
    full_kernel_page_size: int,
    compress_ratio: int,
    token_topk: int,
    *,
    enable_pdl: bool,
    defer_slots: bool,
    expand: Callable[..., torch.Tensor],
) -> torch.Tensor | DeferredQSASlots:
    """Prepare physical slots for immediate or deferred use by attention.

    Args:
        selected_blocks: Selected logical block IDs per query row.
        complete_blocks: Number of fully compressed blocks per row.
        logical_positions: Absolute token position of each query row.
        request_indices: Index into the full page table for each row's request.
        full_page_table: Full-KV page table indexed by request and logical page.
        full_kernel_page_size: Tokens per full-KV page-table entry.
        compress_ratio: Tokens represented by each compressed block.
        token_topk: Maximum number of block-derived tokens per row.
        enable_pdl: Programmatic dependent launch setting passed to expand.
        defer_slots: Borrow the inputs until attention requests physical slots.
        expand: Receives the eight positional inputs in order and enable_pdl
            by keyword, and returns a physical slot tensor.

    Returns:
        DeferredQSASlots when defer_slots is true, otherwise the tensor from expand.
    """
    inputs = (
        selected_blocks,
        complete_blocks,
        logical_positions,
        request_indices,
        full_page_table,
        full_kernel_page_size,
        compress_ratio,
        token_topk,
    )
    if defer_slots:
        return DeferredQSASlots(*inputs, enable_pdl=enable_pdl, expand=expand)
    return expand(*inputs, enable_pdl=enable_pdl)
