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

"""Logical selection metadata for grouped QSA attention implementations."""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch


class QSAWorkspace:
    """Caller-owned attention plans and scratch, shared across query layouts.

    Keep one workspace per KV pool. Rebinding replaces the workspace and
    drops its eager plans. Graph-owned plans live until their capture is released.

    Args:
        allocation_region: Context factory used when plans or scratch retain
            new device allocations. The default uses the ordinary allocator
            for standalone calls and temporary warmup.
    """

    def __init__(
        self,
        *,
        allocation_region: Callable[[], AbstractContextManager[None]] = nullcontext,
    ) -> None:
        self.allocation_region = allocation_region
        self.runners: dict[torch.device, Any] = {}
        self.unity_gates: dict[torch.device, torch.Tensor] = {}

    def clear(self) -> None:
        """Drop eager cache entries. Capture owners retain their resources."""
        self.runners.clear()
        self.unity_gates.clear()


@dataclass(frozen=True)
class QSASparseMetadata:
    """Logical representation of the same candidates as ``selected_slots``.

    ``selected_blocks`` is int32 [tokens, block_topk]. Each row starts with
    min(block_topk, (query_position + 1) // block_size) distinct completed
    block IDs; unused entries follow that prefix. The incomplete causal tail
    is implicit. ``block_table`` maps [request, logical_page] to physical pages.
    ``token_to_request`` is int32 [tokens], and ``query_positions`` contains
    zero-based causal positions, consecutive within each request's prefill span.
    ``query_start_loc`` is the CPU cumulative
    query length tuple, including both endpoints, so groups never cross requests.
    ``cu_query_lens``, when supplied, is an int32 device tensor containing
    the same cumulative offsets as ``query_start_loc``. A padded inline
    prefill forward is the one exception. There the last span of
    ``query_start_loc`` also covers the padding rows, and ``cu_query_lens``
    keeps the live totals.
    ``seq_lens`` is the live int32 [requests] KV length, shared with the forward
    layout. Each nonempty query span ends at its request's KV length.
    ``page_size`` is the physical cache page size; ``block_size`` is the
    indexer's compression ratio. Cache padding must contain finite values.
    ``workspace`` owns reusable plans for this KV pool. Direct CUDA Graph
    capture must run inside ``tokenspeed_kernel.workspace.capture_session``.
    ``decode_warmup_shape`` optionally supplies the maximum decode request
    count and the verification query width for startup kernel preparation.
    """

    selected_blocks: torch.Tensor
    block_table: torch.Tensor
    token_to_request: torch.Tensor
    query_positions: torch.Tensor
    query_start_loc: tuple[int, ...]
    page_size: int
    block_size: int
    workspace: QSAWorkspace
    seq_lens: torch.Tensor
    decode_warmup_shape: tuple[int, int] | None = None
    cu_query_lens: torch.Tensor | None = None

    def validate(
        self, rows: int, selected_width: int, *, query_width: int | None
    ) -> None:
        """Check metadata geometry without reading GPU tensor values."""
        if self.selected_blocks.ndim != 2 or self.selected_blocks.shape[0] != rows:
            raise ValueError("QSA logical blocks must have one row per query")
        if self.block_size < 1 or self.page_size < 1:
            raise ValueError("QSA block and page sizes must be positive")
        if (
            selected_width
            != self.selected_blocks.shape[1] * self.block_size + self.block_size - 1
        ):
            raise ValueError(
                "QSA logical blocks and physical slots have different budgets"
            )
        if self.block_table.ndim != 2:
            raise ValueError("QSA block table must have one row per request")
        if self.seq_lens.shape != (self.block_table.shape[0],):
            raise ValueError("QSA KV lengths must have one entry per request")
        if self.token_to_request.shape != (rows,) or self.query_positions.shape != (
            rows,
        ):
            raise ValueError(
                "QSA request IDs and positions must have one entry per query"
            )
        offsets = self.query_start_loc
        if (
            len(offsets) != self.block_table.shape[0] + 1
            or not offsets
            or offsets[0] != 0
            or offsets[-1] != rows
            or any(end < begin for begin, end in zip(offsets, offsets[1:]))
        ):
            raise ValueError("QSA query offsets must cover the requests and query rows")
        if query_width is not None and any(
            end - begin != query_width for begin, end in zip(offsets, offsets[1:])
        ):
            raise ValueError("QSA query offsets must match the uniform decode width")
