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


"""Rank-local L2 prefix transfers. The executor owns stream and ACK ordering."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, NamedTuple, Protocol

import torch
from tokenspeed_kernel.ops.kvcache.host_transfer import (
    BlockTransferBatch,
    transfer_cache_blocks,
)

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.kvcache.host_transfer import HostTransferGeometry

    from tokenspeed.runtime.cache.host_storage import HostCacheStorage
    from tokenspeed.runtime.cache.transfer.lanes import HostTransferLane
    from tokenspeed.runtime.cache.transfer.layout import CacheTransferLayout

TransferRows = BlockTransferBatch | Sequence[tuple[int, int, int]]


class PrefixWrite(NamedTuple):
    """A source-reuse fence and optional feedback to publish before the first ACK."""

    finish: torch.Event
    report: Callable[[], None] | None


class PrefixLoad(NamedTuple):
    """The resolved transport and its submission, valid for one tracker generation.

    Bind flags before submitting a flagged load. Otherwise supply one event
    per consumer, in layout order, for the transfer to record on its stream.
    """

    backend: str
    uses_kernel: bool
    flags: torch.Tensor | None
    submit: Callable[[Sequence[torch.Event]], None]


class PrefixTransfer(Protocol):
    """Transfer local rows under stream dependencies supplied by the executor."""

    # True when the format itself needs a kernel, even for a DMA binding.
    requires_kernel: bool

    def warmup(self) -> None: ...
    def shutdown(self) -> None: ...
    def write_back(
        self,
        rows: TransferRows,
        lane: HostTransferLane,
        stream: torch.Stream,
        *,
        prerequisite_stream: torch.Stream,
    ) -> PrefixWrite: ...
    def prepare_load(
        self, rows: TransferRows, lane: HostTransferLane, stream: torch.Stream
    ) -> PrefixLoad: ...
    def restore(
        self, rows: TransferRows, lane: HostTransferLane, stream: torch.Stream
    ) -> None: ...


class RawPrefix:
    """Uncompressed L2 blocks using the transport selected for this Host buffer."""

    requires_kernel = False

    def __init__(
        self,
        layout: CacheTransferLayout,
        storage: HostCacheStorage,
        *,
        geometry: HostTransferGeometry,
        backend: str,
    ):
        self._layout = layout
        self._storage = storage
        self._geometry = geometry
        self._backend = backend

    def warmup(self) -> None:
        """Ordinary copies are already warmed with the snapshot lanes."""

    def shutdown(self) -> None:
        """No background work remains after the transfer streams drain."""

    def write_back(self, rows, lane, stream, *, prerequisite_stream) -> PrefixWrite:
        finish = lane.start_d2h(
            rows,
            device_buffers=self._layout.buffers,
            host_buffer=self._storage.host_buffer,
            geometry=self._geometry,
            stream=stream,
            prerequisite_stream=prerequisite_stream,
            backend=self._backend,
        )
        return PrefixWrite(finish, None)

    def restore(self, rows, lane, stream) -> None:
        lane.start_h2d(
            rows,
            device_buffers=self._layout.buffers,
            host_buffer=self._storage.host_buffer,
            geometry=self._geometry,
            stream=stream,
            prerequisite_stream=None,
            backend=self._backend,
        )

    def prepare_load(self, rows, lane, stream) -> PrefixLoad:
        """Resolve the transport before choosing flags or per-layer events."""
        workspace = lane.workspace
        geometry = self._geometry
        buffers = self._layout.buffers
        host = self._storage.host_buffer
        device = buffers[0].device
        num_blocks, _ = workspace.load_block_transfers(rows, geometry=geometry)
        batch_kernel_checker = getattr(geometry, "batch_uses_kernel_transfer", None)
        dma_only_hybrid = (
            self._backend == "hybrid"
            and batch_kernel_checker is not None
            and not bool(batch_kernel_checker(rows, backend="hybrid"))
        )
        effective_backend = "dma" if dma_only_hybrid else self._backend
        mode = workspace.prepare_backend(buffers, host, backend=effective_backend)
        hybrid_dma_checker = getattr(geometry, "hybrid_dma_groups", None)
        has_hybrid_dma = (
            effective_backend == "hybrid"
            and hybrid_dma_checker is not None
            and bool(hybrid_dma_checker())
        )
        use_layer_ready = bool(mode.layer_ready) and not has_hybrid_dma
        used_kernel = effective_backend != "dma" and bool(mode.uses_device_tables)
        if mode.uses_device_tables and (use_layer_ready or used_kernel):
            workspace.commit_block_transfers(num_blocks, device, non_blocking=True)
        flags = (
            workspace.prepare_layer_ready(len(geometry.layer_slices), device)
            if use_layer_ready
            else None
        )

        def copy(offset, count):
            transfer_cache_blocks(
                "h2d",
                buffers,
                host,
                geometry,
                workspace,
                stream,
                num_blocks=num_blocks,
                geometry_offset=offset,
                num_geometry_rows=count,
                backend=effective_backend,
                grid_cap=None,
                layer_ready_flags=flags,
            )

        def submit(events):
            if flags is not None:
                copy(0, geometry.num_field_rows)
            else:
                for event, (offset, count) in zip(
                    events, geometry.layer_slices, strict=True
                ):
                    copy(offset, count)
                    event.record(stream)

        return PrefixLoad(mode.backend, used_kernel, flags, submit)
