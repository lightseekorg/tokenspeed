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

"""Bounded transfers for one Host prefix cache group."""

import logging
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import torch
from tokenspeed_kernel.ops.kvcache.huffman import (
    huffman_decode,
    huffman_encode,
    huffman_fields,
    huffman_host,
    huffman_lookups,
    kv_byte_histogram,
    plan_huffman_write,
)

from tokenspeed.runtime.cache.l2.huffman.config import OnlineCalibration
from tokenspeed.runtime.cache.l2.huffman.tables import HuffmanTables, KVCalibrator
from tokenspeed.runtime.cache.transfer.layout import CacheTransferLayout
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _Scratch:
    pages: torch.Tensor
    slots: torch.Tensor
    tails: torch.Tensor

    def prefix(self, n: int) -> "_Scratch":
        return _Scratch(self.pages[:n], self.slots[:n], self.tails[:n])


def _kv_fields(layout: CacheTransferLayout, group_index: int, field_bytes: int):
    if not 0 <= group_index < len(layout.groups):
        raise ValueError("invalid K/V group index")
    group = layout.groups[group_index]
    blocks = layout.num_lcm_blocks * group.cache_blocks_per_lcm_block
    fields = {f.field_id: f for f in group.fields}
    consumers = []
    rows = [[], []]
    for i, names in enumerate(layout.consumers):
        selected = {name for name in names if name in fields}
        if not selected:
            continue
        keys = [name for name in selected if name.endswith(".k")]
        if len(keys) != 1 or selected != {keys[0], keys[0][:-1] + "v"}:
            raise ValueError("expected one K/V pair per consumer")
        consumers.append(i)
        for row, kind in zip(rows, ("k", "v"), strict=True):
            f = fields[keys[0][:-1] + kind]
            if (
                f.payload_bytes != field_bytes
                or f.device_buffer_index != group.fields[0].device_buffer_index
            ):
                raise ValueError("expected equal K/V fields in one arena")
            row.append((f.device_block_zero_offset_bytes, f.block_stride_bytes))
    arena = layout.buffers[group.fields[0].device_buffer_index]
    if (
        not isinstance(arena, torch.Tensor)
        or arena.dtype != torch.uint8
        or arena.ndim != 1
        or not arena.is_contiguous()
        or any(
            base + blocks * stride + field_bytes > arena.numel()
            for row in rows
            for base, stride in row
        )
    ):
        raise ValueError("K/V fields must fit in a contiguous byte arena")
    return arena, tuple(consumers), rows


@dataclass(frozen=True, slots=True)
class _Codebook:
    groups: torch.Tensor
    enc: torch.Tensor
    lut: torch.Tensor

    @classmethod
    def build(cls, tables: HuffmanTables) -> "_Codebook":
        enc, lut = huffman_lookups(tables.codes(), tables.lengths)
        return cls(
            torch.from_numpy(tables.groups.copy()).pin_memory(),
            enc.pin_memory(),
            lut.pin_memory(),
        )


def _build_codebook(
    ready: torch.Event,
    histogram: torch.Tensor,
    calibrator: KVCalibrator,
    tokens_per_page: int,
) -> _Codebook:
    # Only this short-lived worker waits for the histogram. It never touches
    # Device storage, which can be released as soon as transfers have drained.
    ready.synchronize()
    tables = calibrator.observe(
        histogram.numpy(),
        pages=calibrator.target_pages,
        tokens_per_page=tokens_per_page,
    )
    assert tables is not None
    return _Codebook.build(tables)


class HuffmanPool:
    """One immutable codebook per pool, with separate ordered write and read streams.

    The owner provides pinned Host views, trusted one-based pairs from the
    group's committed block table and zero-based tail reservations. It must
    serialize each direction, keep submitted buffers alive and fence reuse
    and read-after-write with stream completion. Never route snapshots here.
    """

    def __init__(
        self,
        layout: CacheTransferLayout,
        *,
        group_index: int,
        tokens_per_page: int,
        channels: int,
        calibration: OnlineCalibration | HuffmanTables,
        chunk_blocks: int,
        layers_per_chunk: int,
        host_slots: torch.Tensor,
        host_tails: torch.Tensor,
        memory_saver: TorchMemorySaverAdapter,
    ):
        if (
            host_slots.ndim != 4
            or host_tails.ndim != 2
            or min(
                *host_slots.shape,
                *host_tails.shape,
                chunk_blocks,
                layers_per_chunk,
                tokens_per_page,
                channels,
            )
            <= 0
        ):
            raise ValueError("invalid Host or chunk geometry")
        _, _, parts, words = host_slots.shape
        self.arena, self.consumers, rows = _kv_fields(
            layout, group_index, parts * tokens_per_page * channels
        )
        layers = len(self.consumers)
        page_shape = (2, layers, tokens_per_page, channels)
        tail_bytes = 2 * layers * tokens_per_page * channels - 4 * (words - 1)
        if tail_bytes < 4 or host_tails.shape[1] != tail_bytes:
            raise ValueError("expected room for raw pages split across slots and tails")
        self.host_slots = host_slots
        self.host_tails = host_tails
        self.parts = parts
        self.chunk_blocks = chunk_blocks
        self.layers_per_chunk = layers_per_chunk
        self.calibrator: KVCalibrator | None = None
        if isinstance(calibration, OnlineCalibration):
            groups_per_kind = calibration.groups_per_kind
            self.calibrator = KVCalibrator(
                layers=layers,
                channels=channels,
                groups_per_kind=groups_per_kind,
                target_pages=calibration.target_pages,
            )
        else:
            if calibration.groups.shape != (2, layers, channels):
                raise ValueError("codebook and pool geometry disagree")
            groups_per_kind = len(calibration.lengths) // 2
        self.sampled_pages = 0
        self._pending: Future[_Codebook] | None = None
        self._histogram: torch.Tensor | None = None
        device = self.arena.device
        n = chunk_blocks * parts

        def scratch():
            return _Scratch(
                torch.empty((n, *page_shape), dtype=torch.uint8, device=device),
                torch.empty((n, words), dtype=torch.int32, device=device),
                torch.empty((n, tail_bytes), dtype=torch.uint8, device=device),
            )

        with memory_saver.named_region("cache_transfer"):
            self.fields = torch.tensor(rows, device=device, dtype=torch.int64)
            self.counts: torch.Tensor | None = None
            if self.calibrator is not None:
                self.counts = torch.zeros(
                    (2, layers, channels, 256), dtype=torch.int64, device=device
                )
                self._histogram = torch.empty_like(
                    self.counts, device="cpu", pin_memory=True
                )
            self.groups = torch.zeros(
                (2, layers, channels), dtype=torch.uint8, device=device
            )
            # Eight bits per byte plus the directory exceeds even a full-size
            # slot. This forces the ordinary raw path until calibration finishes.
            self.enc = torch.full(
                (2 * groups_per_kind, 256), 8 << 16, dtype=torch.int32, device=device
            )
            self.lut = torch.empty(
                (2 * groups_per_kind, 2048), dtype=torch.int32, device=device
            )
            self.reader = scratch()
        self._direct_write = plan_huffman_write(
            self.arena,
            self.fields,
            self.groups,
            self.enc,
            self.host_slots,
            self.host_tails,
            tokens_per_page=tokens_per_page,
        )
        # Online calibration gathers pages even when later writes go direct.
        self.writer: _Scratch | None = None
        if self.calibrator is not None or self._direct_write is None:
            with memory_saver.named_region("cache_transfer"):
                self.writer = scratch()
        logger.info(
            f"Host Huffman writer={'staged' if self._direct_write is None else 'direct'} "
            f"staged_buffers={self.writer is not None}"
        )
        if isinstance(calibration, HuffmanTables):
            self._install(_Codebook.build(calibration))

    def _chunks(
        self, pairs: torch.Tensor, tail_ids: torch.Tensor
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        if tail_ids.shape != (len(pairs) * self.parts,) or pairs.shape != (
            len(pairs),
            2,
        ):
            raise ValueError("expected one pair per block and one tail ID per page")
        for lo in range(0, len(pairs), self.chunk_blocks):
            hi = min(lo + self.chunk_blocks, len(pairs))
            yield pairs[lo:hi], tail_ids[lo * self.parts : hi * self.parts]

    def _observe(self, pages: torch.Tensor) -> None:
        if self.calibrator is None:
            return
        remaining = self.calibrator.target_pages - self.sampled_pages
        if not remaining:
            return
        assert self.counts is not None
        sample = pages[:remaining]
        kv_byte_histogram(sample, self.counts)
        self.sampled_pages += len(sample)
        if self.sampled_pages == self.calibrator.target_pages:
            assert self._histogram is not None
            self._histogram.copy_(self.counts, non_blocking=True)
            ready = torch.Event()
            ready.record()
            worker = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="kv-calibration"
            )
            try:
                self._pending = worker.submit(
                    _build_codebook,
                    ready,
                    self._histogram,
                    self.calibrator,
                    pages.shape[3],
                )
            finally:
                worker.shutdown(wait=False)
            self._histogram = None

    def _install(self, table: _Codebook) -> None:
        self.groups.copy_(table.groups, non_blocking=True)
        self.enc.copy_(table.enc, non_blocking=True)
        self.lut.copy_(table.lut, non_blocking=True)

    def finish_calibration(self) -> None:
        """At teardown, join a pending build and surface any worker failure."""
        if self._pending is not None:
            self._pending.result()

    def _gather(self, blocks: torch.Tensor, buf: _Scratch) -> None:
        huffman_fields(
            buf.pages,
            self.arena,
            self.fields,
            blocks,
            first_layer=0,
            layer_count=len(self.consumers),
            gather=True,
        )

    def _store(self, blocks: torch.Tensor, ids: torch.Tensor, buf: _Scratch) -> None:
        huffman_encode(buf.pages, self.groups, self.enc, buf.slots, buf.tails)
        huffman_host(
            buf.pages,
            blocks,
            ids,
            buf.slots,
            buf.tails,
            self.host_slots,
            self.host_tails,
            write=True,
            first_layer=0,
            layer_count=len(self.consumers),
        )

    def warmup(self, *, first_tail_row: int) -> None:
        """Round-trip an unassigned block without sampling it for calibration."""
        device = self.arena.device
        blocks = torch.ones((1, 2), dtype=torch.int64, device=device)
        ids = torch.arange(
            first_tail_row,
            first_tail_row + self.parts,
            dtype=torch.int32,
            device=device,
        )
        if self.writer is not None:
            buf = self.writer.prefix(self.parts)
            self._gather(blocks, buf)
            if self.counts is not None:
                kv_byte_histogram(buf.pages, self.counts)
                self.counts.zero_()
            self._store(blocks, ids, buf)
        if self._direct_write is not None:
            # Before calibration the eight-bit placeholder forces a raw page.
            self._direct_write(blocks, ids)
        self.load(blocks, ids, layer_ready=lambda _: None)

    def write_back(self, pairs: torch.Tensor, tail_ids: torch.Tensor) -> None:
        """Enqueue the whole batch on the current write stream before ACK."""
        # Publish on the writer stream before the first encoded batch. The
        # scheduler's ACK orders its readers. Older raw pages never read tables.
        if self._pending is not None and self._pending.done():
            self._install(self._pending.result())
            self._pending = None
            logger.info(
                f"Host Huffman codebook installed after sampling {self.sampled_pages} pages"
            )
        # Sampling needs gathered pages. Use the same writer for every chunk
        # even if the table becomes ready while the batch is in flight.
        calibrated = self.calibrator is None or (
            self.sampled_pages == self.calibrator.target_pages and self._pending is None
        )
        for blocks, ids in self._chunks(pairs, tail_ids):
            if calibrated and self._direct_write is not None:
                self._direct_write(blocks, ids)
                continue
            assert self.writer is not None
            buf = self.writer.prefix(len(ids))
            self._gather(blocks, buf)
            self._observe(buf.pages)
            self._store(blocks, ids, buf)

    def load(
        self,
        pairs: torch.Tensor,
        tail_ids: torch.Tensor,
        *,
        layer_ready: Callable[[int], None],
    ) -> None:
        """Call layer_ready(global consumer index) in stream order after its final scatter."""
        # Publish the first layer early, then amortize launch costs over
        # adjacent layers. Each group visits all blocks before publication.
        first = 0
        while first < len(self.consumers):
            count = (
                1
                if first == 0
                else min(self.layers_per_chunk, len(self.consumers) - first)
            )
            for blocks, ids in self._chunks(pairs, tail_ids):
                buf = self.reader.prefix(len(ids))
                huffman_host(
                    buf.pages,
                    blocks,
                    ids,
                    buf.slots,
                    buf.tails,
                    self.host_slots,
                    self.host_tails,
                    write=False,
                    first_layer=first,
                    layer_count=count,
                )
                huffman_decode(
                    buf.pages,
                    self.groups,
                    self.lut,
                    buf.slots,
                    buf.tails,
                    first_layer=first,
                    layer_count=count,
                )
                huffman_fields(
                    buf.pages,
                    self.arena,
                    self.fields,
                    blocks,
                    first_layer=first,
                    layer_count=count,
                    gather=False,
                )
            for consumer in self.consumers[first : first + count]:
                layer_ready(consumer)
            first += count
