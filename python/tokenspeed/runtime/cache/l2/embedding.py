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

"""Per-rank Host pages for the encoder's embedding cache."""

from __future__ import annotations

import logging
from contextlib import nullcontext

import torch

from tokenspeed.runtime.cache import host_allocation

logger = logging.getLogger(__name__)

PAGE_BYTES = 2 << 20
_REGISTER_CHUNK_BYTES = 1 << 30
_MEMORY_HINT = "lower TOKENSPEED_EPD_ENCODE_EMBED_CACHE_DRAM_MB (per encode rank)"

Embedding = tuple[torch.Tensor, torch.Tensor | None]


def _allocate_pinned(nbytes: int) -> torch.Tensor:
    from tokenspeed.runtime.cache.transfer.lanes import (
        largest_pinned_fit,
        pinned_host_bytes,
    )

    # The cached pinned allocator can round its reservation up to a power of two.
    size = largest_pinned_fit(nbytes, block_bytes=PAGE_BYTES)
    if size < nbytes:
        logger.warning(
            f"Reduced encoder L2 from {nbytes >> 20} to {size >> 20} MiB "
            "to fit the pinned allocator's reservation in the host budget"
        )
    with host_allocation.host_prefault_lock(None):
        host_allocation.check_host_memory_available(
            pinned_host_bytes(size), numa_node=None, config_hint=_MEMORY_HINT
        )
        return host_allocation.allocate_host_buffer(
            size, align=False, register_chunk_bytes=0, serialize=False, numa_node=None
        )


def _allocate(nbytes: int, device: torch.device) -> torch.Tensor:
    if device.type == "cpu":
        return torch.empty(nbytes, dtype=torch.uint8, device="cpu")
    if device.type != "cuda" or torch.version.cuda is None:
        return _allocate_pinned(nbytes)

    from tokenspeed_kernel import host_memory

    with torch.cuda.device(device):
        node = host_memory.host_numa_node(torch.cuda.current_device())
        backing = host_allocation.allocate_registered_host_buffer(
            nbytes,
            register_chunk_bytes=_REGISTER_CHUNK_BYTES,
            chunk_alignment_bytes=PAGE_BYTES,
            serialize=True,
            numa_node=node,
            prefault=True,
            config_hint=_MEMORY_HINT,
        )
    return torch.frombuffer(backing, dtype=torch.uint8, count=nbytes)


class HostEmbeddingStorage:
    """Execute every page read and overwrite on the same ordered stream.

    A store follows the send-ring completion event, so the tower output is
    already ready. The forward stream waits for loads on the copy stream.
    """

    def __init__(self, capacity_bytes: int, device: torch.device):
        if capacity_bytes <= 0:
            raise ValueError("Host embedding storage requires a positive capacity")
        self.device = device
        pages = max(1, capacity_bytes // PAGE_BYTES)
        self.buffer = _allocate(pages * PAGE_BYTES, device)
        self.page_count = self.buffer.numel() // PAGE_BYTES
        self._stream = (
            None
            if device.type == "cpu"
            else torch.get_device_module(device.type).Stream(device=device)
        )
        self._layouts: dict[int, tuple[tuple[torch.Size, torch.dtype], ...]] = {}

    def _copy_stream(self):
        if self._stream is None:
            return nullcontext()
        return torch.get_device_module(self.device.type).stream(self._stream)

    def store(self, key: int, pages: list[int], value: Embedding) -> None:
        self._layouts[key] = tuple((t.shape, t.dtype) for t in value if t is not None)
        with self._copy_stream():
            self._copy_pages(pages, value, to_host=True)

    def restore(
        self, key: int, rows: int, widths: tuple[int, int], dtype: torch.dtype
    ) -> None:
        """A successful GET has populated pages without a local store."""
        self._layouts[key] = tuple(
            (torch.Size((rows, width)), dtype) for width in widths if width
        )

    def publish(self, key: int, pages: list[int], value: Embedding) -> None:
        # A PUT transfers whole pages. This synchronous CPU write completes
        # before the copy stream starts filling the rest of the page.
        used = sum(t.nbytes for t in value if t is not None) % PAGE_BYTES
        if used:
            self.buffer.narrow(
                0, pages[-1] * PAGE_BYTES + used, PAGE_BYTES - used
            ).zero_()
        self.store(key, pages, value)

    def record_event(self):
        return self._stream.record_event() if self._stream is not None else None

    def synchronize(self) -> None:
        if self._stream is not None:
            self._stream.synchronize()

    def load(self, key: int, pages: list[int]) -> Embedding:
        layout = self._layouts.pop(key)
        # Allocate on the copy stream so H2D can overlap earlier tower work.
        with self._copy_stream():
            tensors = [
                torch.empty(shape, dtype=dtype, device=self.device)
                for shape, dtype in layout
            ]
            value = (tensors[0], tensors[1] if len(tensors) == 2 else None)
            self._copy_pages(pages, value, to_host=False)
        if self._stream is not None:
            forward = torch.get_device_module(self.device.type).current_stream(
                self.device
            )
            forward.wait_stream(self._stream)
            for tensor in tensors:
                tensor.record_stream(forward)
        return value

    def discard(self, key: int) -> None:
        del self._layouts[key]

    def _copy_pages(self, pages: list[int], value: Embedding, *, to_host: bool) -> None:
        # The main and deepstack tensors share the final partial page. A
        # single DMA must stay inside one registered chunk.
        position = 0
        for tensor in value:
            if tensor is None:
                continue
            if to_host and self._stream is not None:
                tensor.record_stream(self._stream)
            data = tensor.view(-1).view(torch.uint8)
            offset = 0
            while offset < data.numel():
                page, within = divmod(position, PAGE_BYTES)
                size = min(PAGE_BYTES - within, data.numel() - offset)
                host = self.buffer.narrow(0, pages[page] * PAGE_BYTES + within, size)
                device = data.narrow(0, offset, size)
                dst, src = (host, device) if to_host else (device, host)
                dst.copy_(src, non_blocking=self._stream is not None)
                position += size
                offset += size
