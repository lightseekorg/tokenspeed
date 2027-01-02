# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
#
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

"""Which rows of the MoE input are real tokens, for the expert load counters.

A padded forward -- a decode graph replayed at a ladder batch size, a prefill
graph replayed at a bucket, the idle replay of an attention-DP rank with no
work -- feeds filler rows through every MoE layer, and under attention DP the
filler of every rank is interleaved with the real rows in the all-gathered
MoE input. The router counts routes per physical expert inside the forward
(graph-captured), so it cannot know which rows are filler from the host
ints that decided the padding. ``ExpertLoadRowMask`` carries that knowledge
onto the device: one ``[max_rows]`` bool buffer, True for real rows, that the
graph owners mark before a padded replay and clear right after it, on the
same stream. Eager forwards are never padded and read the all-True mask;
``record_expert_load`` counts a route iff its row is marked. The buffer is
reserved once before the first forward, so captured graphs hold its address.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager

import torch
from tokenspeed_kernel.ops.moe import record_expert_load

from tokenspeed.runtime.distributed.comm_manager import moe_input_row_segments
from tokenspeed.runtime.distributed.mapping import Mapping

__all__ = ["ExpertLoadRowMask", "LayerExpertLoad"]


class ExpertLoadRowMask:
    """The live-row mask of the MoE input, shared by every MoE layer.

    Args:
        local_rows: This model routes only its own rank's token rows.
        mapping: The parallel layout; it decides how the ranks' rows are laid
            out in the MoE input (``moe_input_row_segments``).
    """

    def __init__(self, mapping: Mapping, *, local_rows: bool) -> None:
        self._mapping = mapping
        self.local_rows = local_rows
        # [max_rows] bool on the placement's device; None until reserved.
        self.mask: torch.Tensor | None = None
        # Optional device scalar shared by every captured layer of this bank.
        self.recording_enabled: torch.Tensor | None = None
        # Host mirror of ``recording_enabled`` updated by
        # ``set_recording_enabled`` so uncaptured forwards can skip load
        # recording outside the active window without a device sync.
        self._recording_window_closed: bool = False
        # Exclusive upper bound of indices in ``mask`` that may be False.
        # Every index >= ``_dirty_end`` is guaranteed True; 0 means all-True.
        self._dirty_end: int = 0

    @property
    def is_recording_window_closed(self) -> bool:
        """Whether the windowed recording gate was explicitly closed on host."""
        return self._recording_window_closed

    def set_recording_enabled(self, enabled: bool) -> None:
        """Toggle the windowed recording gate on device and mirror it on host.

        Args:
            enabled: Whether forwards should count routed physical experts into
                the load counters.
        """
        if self.recording_enabled is None:
            raise RuntimeError("expert load recording window is not enabled")
        flag = bool(enabled)
        self.recording_enabled.fill_(flag)
        self._recording_window_closed = not flag

    @property
    def max_rows(self) -> int:
        if self.mask is None:
            raise RuntimeError("the expert load row mask has not been reserved")
        return self.mask.shape[0]

    def reserve(self, max_rows: int, device: torch.device | str) -> None:
        """Allocate the mask (all rows live) before the first forward.

        Args:
            max_rows: Rows of the largest MoE input any forward can carry
                (the MoE TP-EP group size times the per-rank forward bound).
            device: Where the MoE layers run.
        """
        if self.mask is not None:
            raise RuntimeError("the expert load row mask is already reserved")
        if max_rows <= 0:
            raise ValueError("max_rows must be positive")
        self.mask = torch.ones(max_rows, dtype=torch.bool, device=device)
        self._dirty_end = 0

    def rows(self, num_rows: int) -> torch.Tensor:
        """The ``[num_rows]`` view the router reads for a forward of that many rows."""
        if self.mask is None:
            raise RuntimeError(
                "the expert load row mask has not been reserved; "
                "ModelRunner.prepare_communication_runtime reserves it"
            )
        if num_rows > self.mask.shape[0]:
            raise ValueError(
                f"a forward with {num_rows} MoE rows exceeds the reserved "
                f"{self.mask.shape[0]}"
            )
        return self.mask[:num_rows]

    def validate_packed(self) -> None:
        """Reject layouts needing peer masks or reduce-scatter shard offsets.

        Device CSR publication has only this attention rank's live rows;
        unlike ``mark_padded``, it cannot reconstruct peer segments on the host.
        """
        if not self.local_rows and (
            self._mapping.attn.tp_size != self._mapping.moe.tp_ep_size
        ):
            raise ValueError(
                "packed expert-load rows require rank-local routing or equal "
                "attention TP and MoE TP-EP sizes"
            )

    def mark_dirty(self, num_rows: int) -> None:
        """Record that a kernel may have written False into ``[:num_rows]``."""
        if num_rows > self._dirty_end:
            self._dirty_end = num_rows

    def mark_packed(self, live_rows: torch.Tensor) -> None:
        """Publish device live rows when attention and MoE row order agree."""
        self.validate_packed()
        n = live_rows.numel()
        self.rows(n).copy_(live_rows)
        self.mark_dirty(n)

    def mark_local(self, capacity: int, live: int) -> None:
        """Mark the live prefix of a rank-local batch before graph replay."""
        if not 0 <= live <= capacity:
            raise ValueError(f"{live} live expert-load rows exceed capacity {capacity}")
        rows = self.rows(capacity)
        if live == capacity:
            if self._dirty_end > 0:
                self.clear()
            return
        if self._dirty_end > 0:
            rows[:live].fill_(True)
        rows[live:].fill_(False)
        self.mark_dirty(capacity)

    @contextmanager
    def local_replay(self, capacity: int, live: int):
        """Expose this graph's live prefix to its captured routing counters."""
        self.mark_local(capacity, live)
        try:
            yield
        finally:
            self.clear()

    def mark_padded(
        self,
        *,
        padded_global_num_tokens: Sequence[int],
        live_global_num_tokens: Sequence[int],
    ) -> None:
        """Mark the filler rows of a padded forward before it is replayed.

        Args:
            padded_global_num_tokens: Rows every rank feeds the model, by
                global rank (uniform under a graph replay).
            live_global_num_tokens: Real token rows per global rank.
        """
        if self.local_rows:
            rank = self._mapping.rank
            self.mark_local(
                padded_global_num_tokens[rank], live_global_num_tokens[rank]
            )
            return
        segments = moe_input_row_segments(
            self._mapping,
            padded_global_num_tokens=padded_global_num_tokens,
            live_global_num_tokens=live_global_num_tokens,
        )
        total = sum(rows for rows, _ in segments)
        mask = self.rows(total)
        if all(live == rows for rows, live in segments):
            if self._dirty_end > 0:
                self.clear()
            return
        host = torch.zeros(total, dtype=torch.bool, pin_memory=mask.is_cuda)
        start = 0
        for rows, live in segments:
            host[start : start + live] = True
            start += rows
        # A fresh pinned staging per call: a reused one would race the next
        # forward's host writes against this copy (see InputBuffers._bulk_pinned).
        mask.copy_(host, non_blocking=True)
        self.mark_dirty(total)

    def clear(self) -> None:
        """Every row counts again: called right after a padded replay."""
        if self.mask is None:
            raise RuntimeError("the expert load row mask has not been reserved")
        if self._dirty_end == 0:
            return
        self.mask[: self._dirty_end].fill_(True)
        self._dirty_end = 0


class LayerExpertLoad:
    """One MoE layer's view of the load counters.

    Args:
        physical_load: The layer's ``[num_physical_experts]`` int64 row of the
            placement's counters (a view, so captured graphs and an in-place
            table switch keep reading the same storage).
        rows: The model-wide live-row mask.
    """

    def __init__(self, physical_load: torch.Tensor, rows: ExpertLoadRowMask) -> None:
        self.physical_load = physical_load
        self.rows = rows

    def record(self, topk_ids: torch.Tensor) -> None:
        """Count every real route of ``topk_ids`` into the counters.

        ``-1`` marks zero-expert and masked routes; filler rows are not
        routes either. A single fused kernel update honors both the live-row
        mask and optional ``recording_enabled`` gate while staying
        graph-capturable. Uncaptured forwards skip the launch entirely when the
        windowed gate was closed through ``set_recording_enabled(False)``.

        Args:
            topk_ids: ``[rows, top_k]`` physical ids of this layer's routing.
        """
        capturing = topk_ids.is_cuda and torch.cuda.is_current_stream_capturing()
        if not capturing and self.rows.is_recording_window_closed:
            return
        record_expert_load(
            topk_ids,
            self.rows.rows(topk_ids.shape[0]),
            self.physical_load,
            recording_enabled=self.rows.recording_enabled,
            override=None,
            solution=None,
        )
