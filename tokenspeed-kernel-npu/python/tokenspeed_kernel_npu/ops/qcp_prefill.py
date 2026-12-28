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

"""QCP Prefill KV transport shared by DSA and MLA, with KVP owner writes."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.distributed as dist
import torch_npu
from tokenspeed_kernel_npu.ops._qcp_prefill_transport import (
    gather_history,
    pack_current,
    store_current,
)


class StagedHistory(NamedTuple):
    """Staged history send/receive views passed from stage_history_send to exchange_history.

    When ``degree > 1``, ``send_kv`` and ``send_index`` view ``_gather_send``
    (via ``_history_send_kv`` / ``_history_send_index``), which is shared with
    indexed ``gather_current`` (``index is not None``). Callers must finish
    ``exchange_history`` before running indexed ``gather_current``, or pass
    ``index=None`` (zero-copy single-plane KV) which never writes ``_gather_send``.
    """

    kv: torch.Tensor
    index: torch.Tensor | None
    has_history: bool
    history_counts: tuple[int, ...]
    send_kv: torch.Tensor | None
    send_index: torch.Tensor | None
    receive_kv: torch.Tensor | None
    receive_index: torch.Tensor | None


class AscendQCPPrefillTransport:
    """One bounded Torch workspace, reused by successive attention layers.

    History gather, current-row commit and attention run in order on the model
    stream. The backend retains the allocation; layer-local views and cache
    references are passed between calls rather than stored in this workspace.
    """

    def __init__(
        self,
        kv_cache,
        index_cache,
        *,
        ranks,
        history_group,
        layout,
    ):
        self.degree = len(ranks)
        self.rank = ranks.index(dist.get_rank())
        self.device = kv_cache.device
        if kv_cache.dtype == torch.bfloat16:
            self.kv_dtype = torch.bfloat16
            self.kv_width = 576
            self._kv_words = 576
        elif kv_cache.dtype == torch.int8:
            self.kv_dtype = torch.int8
            self.kv_width = 672
            self._kv_words = 336
        else:
            raise ValueError(
                f"Prefill requires BF16 or C8 INT8 kv_cache, got {kv_cache.dtype}"
            )
        self.local_rows = kv_cache.numel() // self.kv_width
        if (
            layout.degree != self.degree
            or layout.has_index != (index_cache is not None)
            or getattr(layout, "kv_row_bytes", 1152) != self._kv_words * 2
        ):
            raise ValueError(
                "Prefill workspace layout must match cache owners, dtype and planes"
            )
        self.layout = layout
        if (
            kv_cache.device != self.device
            or not kv_cache.is_contiguous()
            or kv_cache.ndim < 2
            or kv_cache.shape[-1] != self.kv_width
            or kv_cache.numel() != self.local_rows * self.kv_width
        ):
            raise ValueError("Prefill needs contiguous matching KV cache plane")
        if index_cache is not None and (
            index_cache.device != self.device
            or index_cache.dtype != torch.bfloat16
            or not index_cache.is_contiguous()
            or index_cache.numel() != self.local_rows * 128
        ):
            raise ValueError("Prefill needs matching contiguous BF16 index cache plane")
        if self.degree > 1 and (
            history_group is None
            or tuple(dist.get_process_group_ranks(history_group)) != tuple(ranks)
        ):
            raise ValueError("Prefill collective group must match cache owners")
        self.history_group = history_group
        self._storage = torch.empty(
            self.layout.nbytes // 2, device=self.device, dtype=torch.bfloat16
        )
        storage = self._storage
        offset = 0

        def plane(rows, width):
            nonlocal offset
            result = storage[offset : offset + rows * width].view(rows, width)
            offset += rows * width
            return result

        # Final attention inputs also receive history directly. DSA uses both
        # planes; MLA needs only latent KV.
        self._attention_kv = (
            plane(self.layout.attention_plane_rows, self._kv_words)
            .view(self.kv_dtype)
            .view(self.layout.attention_plane_rows, self.kv_width)
        )
        self._attention_index = (
            plane(self.layout.attention_plane_rows, 128)
            if self.layout.has_index
            else None
        )
        # History/current share send storage. Only current needs a separate
        # receive packet before store_current unpacks into the attention planes.
        self._gather_send = plane(self.layout.gather_send_rows, self.layout.width)
        raw_receive = plane(self.layout.current_receive_rows, self.layout.width)
        self._current_receive = (
            raw_receive
            if self.layout.has_index
            else raw_receive.view(self.kv_dtype).view(
                self.layout.current_receive_rows, self.kv_width
            )
        )
        # History sends use separate contiguous planes so the collectives can
        # write directly to attention's planes. Current packets reuse this space.
        send = self._gather_send.view(-1)
        split = self.layout.gather_send_rows * self._kv_words
        self._history_send_kv = (
            send[:split]
            .view(self.kv_dtype)
            .view(self.layout.gather_send_rows, self.kv_width)
        )
        self._history_send_index = (
            send[split:].view(-1, 128) if self.layout.has_index else None
        )
        # No later operation writes the null page; initialize it once.
        self._attention_kv[: layout.null_rows].zero_()
        if self._attention_index is not None:
            self._attention_index[: layout.null_rows].zero_()
        self.peak_buffer_bytes = 0

    @property
    def workspace_bytes(self):
        return self.layout.nbytes

    def stage_history_send(
        self,
        kv_cache,
        index_cache,
        *,
        total_rows,
        has_history,
        history_slots,
        history_counts,
    ):
        """Copy owner-local history rows into send buffers without running collectives.

        With ``degree > 1``, staged send views alias ``_gather_send``; callers
        must not overlap indexed ``gather_current`` (``index is not None``)
        with an in-flight ``exchange_history``.
        """
        if (
            len(history_counts) != self.degree
            or min(history_counts) < 0
            or sum(history_counts) > self.layout.history_capacity
            or history_slots.numel() != history_counts[self.rank]
            or not 0 <= total_rows <= self.layout.current_capacity
        ):
            raise ValueError("Prefill batch exceeds its planned workspace capacity")
        current_rank_stride = (
            (total_rows + self.degree * 128 - 1) // (self.degree * 128) * 128
        )
        history_rows = self.layout.null_rows + sum(history_counts)
        rows = history_rows + self.degree * current_rank_stride
        kv = self._attention_kv[:rows]
        index = (
            self._attention_index[:rows] if self._attention_index is not None else None
        )
        self.peak_buffer_bytes = max(
            self.peak_buffer_bytes,
            (rows + history_counts[self.rank]) * self.layout.width * 2,
        )
        send_kv = send_index = receive_kv = receive_index = None
        if has_history:
            first = self.layout.null_rows
            receive_kv = kv[first:history_rows]
            receive_index = index[first:history_rows] if index is not None else None
            count = history_counts[self.rank]
            send_kv = receive_kv if self.degree == 1 else self._history_send_kv[:count]
            send_index = (
                (
                    receive_index
                    if self.degree == 1
                    else self._history_send_index[:count]
                )
                if self.layout.has_index
                else None
            )
            gather_history(kv_cache, index_cache, history_slots, send_kv, send_index)
        return StagedHistory(
            kv=kv,
            index=index,
            has_history=has_history,
            history_counts=tuple(history_counts),
            send_kv=send_kv,
            send_index=send_index,
            receive_kv=receive_kv,
            receive_index=receive_index,
        )

    def exchange_history(self, staged: StagedHistory):
        """Run the history AllGatherV collective(s) from staged send buffers."""
        if staged.has_history and self.degree > 1 and sum(staged.history_counts):
            torch_npu.distributed.all_gather_into_tensor_uneven(
                output=staged.receive_kv.view(torch.bfloat16),
                input=staged.send_kv.view(torch.bfloat16),
                output_split_sizes=list(staged.history_counts),
                group=self.history_group,
            )
            if staged.send_index is not None:
                torch_npu.distributed.all_gather_into_tensor_uneven(
                    output=staged.receive_index,
                    input=staged.send_index,
                    output_split_sizes=list(staged.history_counts),
                    group=self.history_group,
                )
        return staged.kv, staged.index

    def gather_history(
        self,
        kv_cache,
        index_cache,
        *,
        total_rows,
        has_history,
        history_slots,
        history_counts,
    ):
        """Gather this layer's batch pages and return its KV/Index-K views."""
        return self.exchange_history(
            self.stage_history_send(
                kv_cache,
                index_cache,
                total_rows=total_rows,
                has_history=has_history,
                history_slots=history_slots,
                history_counts=history_counts,
            )
        )

    def gather_current(self, kv, index, *, row_counts):
        """Gather current rows in rank order, packing only when an index plane is present.

        When ``index is None`` (single-plane KV mode), the collective reads ``kv``
        directly without copying into ``_gather_send``, and for ``degree == 1`` the
        returned tensor aliases ``kv``. Callers must keep ``kv`` alive and unmodified
        until the collective (and, for ``degree == 1``, ``store_current``) finishes
        consuming it—including across streams via ``record_stream`` when overlapping.
        """
        if (
            len(row_counts) != self.degree
            or min(row_counts) < 0
            or sum(row_counts) > self.layout.current_capacity
            or row_counts[self.rank] > self.layout.gather_send_rows
            or (index is not None) != self.layout.has_index
        ):
            raise ValueError("Invalid current row counts or Prefill cache planes")
        local_rows = row_counts[self.rank]
        total_rows = sum(row_counts)
        if index is None:
            # Split/MLA mode has no index plane; send contiguous KV directly
            # instead of launching an identity _pack_current copy.
            if (
                kv.dtype != self.kv_dtype
                or kv.device != self.device
                or not kv.is_contiguous()
                or kv.ndim < 2
                or kv.shape[-1] != self.kv_width
                or kv.numel() != local_rows * self.kv_width
            ):
                dtype_label = (
                    "BF16" if self.kv_dtype == torch.bfloat16 else "C8 INT8"
                )
                raise ValueError(
                    f"Current Prefill planes must be contiguous {dtype_label}"
                    " rows on one device"
                )
            flat_kv = kv.reshape(local_rows, self.kv_width)
            if self.degree == 1:
                return flat_kv
            self.peak_buffer_bytes = max(
                self.peak_buffer_bytes,
                total_rows * self.layout.width * 2,
            )
            receive = self._current_receive[:total_rows]
            if total_rows:
                torch_npu.distributed.all_gather_into_tensor_uneven(
                    output=receive.view(torch.bfloat16),
                    input=flat_kv.view(torch.bfloat16),
                    output_split_sizes=list(row_counts),
                    group=self.history_group,
                )
            return receive
        packet = self._gather_send[:local_rows]
        pack_current(kv, index, packet)
        if self.degree == 1:
            self.peak_buffer_bytes = max(
                self.peak_buffer_bytes,
                local_rows * self.layout.width * 2,
            )
            return packet
        self.peak_buffer_bytes = max(
            self.peak_buffer_bytes,
            (total_rows + local_rows) * self.layout.width * 2,
        )
        receive = self._current_receive[:total_rows]
        if total_rows:
            torch_npu.distributed.all_gather_into_tensor_uneven(
                output=receive,
                input=packet,
                output_split_sizes=list(row_counts),
                group=self.history_group,
            )
        return receive

    def store_current(
        self,
        packet,
        kv,
        index,
        kv_cache,
        index_cache,
        slots,
        direct,
        *,
        mapped_slots,
        history_rows,
        current_rank_stride,
        block_rows,
        virtual_blocks,
    ):
        """Unpack current rows and write both cache planes on their owner rank.

        Complete pages alias the padded current region. Partial pages also
        update their compact history address, as described by the batch plan.
        """
        if (
            slots.numel() != packet.shape[0]
            or slots.dtype not in (torch.int32, torch.int64)
            or not slots.is_contiguous()
        ):
            raise ValueError("Prefill write slots must cover the current rows")
        store_current(
            packet,
            kv,
            index,
            kv_cache,
            index_cache,
            slots,
            mapped_slots,
            direct,
            history_rows=history_rows,
            current_rank_stride=current_rank_stride,
            block_rows=block_rows,
            virtual_blocks=virtual_blocks,
            degree=self.degree,
            rank=self.rank,
        )
