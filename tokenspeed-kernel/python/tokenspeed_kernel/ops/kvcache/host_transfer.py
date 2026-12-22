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

"""Vendor-neutral byte transfer boundary for compact Host cache storage."""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import torch
from tokenspeed_kernel.ops.kvcache.triton import (
    HOST_CACHE_TRANSFER_CHUNK_BYTES,
    STAGED_TRANSFER_BYTE_CHUNK_BYTES,
    STAGED_TRANSFER_WORD_CHUNK_BYTES,
)
from tokenspeed_kernel.ops.kvcache.triton import (
    stage_cache_blocks as _stage_cache_blocks_triton,
)
from tokenspeed_kernel.ops.kvcache.triton import (
    transfer_cache_blocks as _transfer_cache_blocks_triton,
)
from tokenspeed_kernel.ops.kvcache.triton import (
    wait_layer_ready as _wait_layer_ready_triton,
)
from tokenspeed_kernel.platform import current_platform

# Default per-stream HBM staging capacity for Ascend NPU staged SDMA transfers.
# Sized to saturate PCIe/SDMA while staying O(1) with respect to context length.
DEFAULT_NPU_STAGING_BYTES = int(
    os.environ.get("TOKENSPEED_NPU_HOST_STAGING_BYTES", str(32 * 1024 * 1024))
)


class StagingBuffer:
    """Reusable contiguous uint8 Device staging buffer shared by one stream.

    The runtime can supply an ``allocator`` callback so the staging tensor lives
    in a memory-saver discard region (for colocated RL sleep/wake) while
    ``tokenspeed-kernel`` stays independent of runtime lifecycle adapters.
    """

    def __init__(
        self,
        *,
        allocator: Callable[[int, torch.device], torch.Tensor] | None = None,
        default_bytes: int = DEFAULT_NPU_STAGING_BYTES,
    ) -> None:
        if default_bytes <= 0:
            raise ValueError("default_bytes must be positive")
        self._allocator: Callable[[int, torch.device], torch.Tensor] | None = allocator
        self._default_bytes: int = int(default_bytes)
        self._buffer: torch.Tensor | None = None

    def acquire(self, min_bytes: int, device: torch.device) -> torch.Tensor:
        """Return a contiguous uint8 tensor on ``device`` of at least ``min_bytes``."""
        if min_bytes <= 0:
            raise ValueError("min_bytes must be positive")
        needed = max(self._default_bytes, int(min_bytes))
        if (
            self._buffer is None
            or self._buffer.device != device
            or self._buffer.numel() < needed
        ):
            if self._allocator is not None:
                buffer = self._allocator(needed, device)
            else:
                buffer = torch.empty(needed, dtype=torch.uint8, device=device)
            if (
                buffer.device != device
                or buffer.dtype != torch.uint8
                or not buffer.is_contiguous()
                or buffer.numel() < needed
            ):
                raise ValueError(
                    "staging allocator must return a contiguous uint8 tensor on "
                    f"{device} with at least {needed} bytes"
                )
            self._buffer = buffer
        return self._buffer


@dataclass(frozen=True, slots=True)
class HostTransferMode:
    """Resolved transport and explicitly selected completion protocol.

    Attributes:
        backend: Transport used for this buffer binding: ``"triton"`` for
            mapped-Host GPU kernels, ``"staged_dma"`` for NPU HBM-staged
            Triton D2D gather/scatter + batched SDMA, or ``"dma"`` for direct
            DMA range copies.
        layer_ready: Whether H2D publishes per-layer ready flags. Currently
            supported only by NVIDIA mapped-Host Triton transfers; other
            backends use completion events instead.
    """

    backend: Literal["triton", "staged_dma", "dma"]
    layer_ready: bool

    def __post_init__(self) -> None:
        if self.backend != "triton" and self.layer_ready:
            raise ValueError(
                f"{self.backend} does not currently support layer_ready=True"
            )

    @property
    def uses_device_tables(self) -> bool:
        return self.backend in ("triton", "staged_dma")


@dataclass(frozen=True, slots=True, eq=False)
class BlockTransferBatch:
    """Bucketed columnar block pairs grouped by cache group.

    Each entry in ``device_groups`` and ``host_groups`` is a 1-D ``int64``
    NumPy array of 1-based local block IDs for that group. Implements
    ``__len__``, ``__bool__``, and ``__iter__`` so existing inspection/mock
    consumers continue to see ``(group_index, device_block_id, host_block_id)``
    triples lazily while workspace staging copies directly without Python tuple
    boxing.

    Attributes:
        device_groups: Per-group 1-D ``int64`` NumPy arrays of 1-based local
            device block IDs.
        host_groups: Per-group 1-D ``int64`` NumPy arrays of 1-based local host
            block IDs matching ``device_groups`` elementwise.
        group_counts: Number of block pairs in each cache group.
        total_blocks: Total number of block pairs across all cache groups.
    """

    device_groups: tuple[np.ndarray, ...]
    host_groups: tuple[np.ndarray, ...]
    group_counts: tuple[int, ...]
    total_blocks: int

    @classmethod
    def from_group_pairs(
        cls,
        device_groups: Sequence[np.ndarray],
        host_groups: Sequence[np.ndarray],
    ) -> BlockTransferBatch:
        """Build a validated batch from per-group block-ID sequences.

        Args:
            device_groups: Per-group 1-D sequences of 1-based local device
                block IDs, normalized to ``int64`` NumPy arrays.
            host_groups: Per-group 1-D sequences of 1-based local host block
                IDs, normalized to ``int64`` NumPy arrays.

        Returns:
            A :class:`BlockTransferBatch` containing normalized per-group
            ``int64`` arrays, per-group counts, and total block count.

        Raises:
            ValueError: If ``device_groups`` and ``host_groups`` cover
                different numbers of groups, or if any group entry is not a
                matching pair of 1-D arrays.
        """
        if len(device_groups) != len(host_groups):
            raise ValueError("device_groups and host_groups must cover the same groups")
        norm_device: list[np.ndarray] = []
        norm_host: list[np.ndarray] = []
        counts: list[int] = []
        total = 0
        for device_ids, host_ids in zip(device_groups, host_groups):
            d_arr = np.asarray(device_ids, dtype=np.int64)
            h_arr = np.asarray(host_ids, dtype=np.int64)
            if d_arr.ndim != 1 or h_arr.ndim != 1 or d_arr.shape != h_arr.shape:
                raise ValueError(
                    "per-group block IDs must be matching 1-D int64 arrays"
                )
            count = int(d_arr.size)
            norm_device.append(d_arr)
            norm_host.append(h_arr)
            counts.append(count)
            total += count
        return cls(
            device_groups=tuple(norm_device),
            host_groups=tuple(norm_host),
            group_counts=tuple(counts),
            total_blocks=total,
        )

    @property
    def num_groups(self) -> int:
        """The number of cache groups in the batch."""
        return len(self.device_groups)

    def __len__(self) -> int:
        return self.total_blocks

    def __bool__(self) -> bool:
        return self.total_blocks > 0

    def __iter__(self) -> Iterator[tuple[int, int, int]]:
        """Yields ``(group, device_block, host_block)`` rows in group order."""
        for group_index, (device_ids, host_ids) in enumerate(
            zip(self.device_groups, self.host_groups)
        ):
            if device_ids.size == 0:
                continue
            for d_id, h_id in zip(device_ids.tolist(), host_ids.tolist()):
                yield (group_index, d_id, h_id)

    def __eq__(self, other: object) -> bool:
        """Compares group IDs with a batch, or rows with a legacy row list."""
        if isinstance(other, BlockTransferBatch):
            return self.group_counts == other.group_counts and all(
                np.array_equal(d_a, d_b) and np.array_equal(h_a, h_b)
                for d_a, h_a, d_b, h_b in zip(
                    self.device_groups,
                    self.host_groups,
                    other.device_groups,
                    other.host_groups,
                )
            )
        if isinstance(other, (list, tuple)):
            if len(other) != self.total_blocks:
                return False
            return list(self) == list(other)
        return NotImplemented


class _MappedHostUnavailable(RuntimeError):
    pass


def layer_ready_ptx_supported() -> bool:
    """Layer-ready flags use NVIDIA PTX acquire/release; AMD must not compile them."""

    return bool(current_platform().is_nvidia)


_GEOMETRY_ROW_WIDTH = 8
GeometryRow = tuple[int, int, int, int, int, int, int, int]
LayerSlice = tuple[int, int]


def _has_pinned_host_allocator() -> bool:
    return bool(
        torch.cuda.is_available()
        or (hasattr(torch, "npu") and torch.npu.is_available())
    )


def _pinned_host_int64(shape: tuple[int, ...]) -> torch.Tensor:
    if _has_pinned_host_allocator():
        return torch.empty(shape, dtype=torch.int64, pin_memory=True)
    return torch.empty(shape, dtype=torch.int64, device="cpu")


@dataclass(frozen=True, slots=True)
class _StagedGroupSlice:
    """Merged contiguous Host spans for one cache group in a geometry slice."""

    group_index: int
    span_base: int
    staged_block_bytes: int
    spans: tuple[tuple[int, int], ...]
    max_word_chunks: int
    max_byte_chunks: int
    word_aligned_geometry: bool
    buffer_indices: tuple[int, ...]
    packing: int
    host_block_bytes: int


def _merge_host_spans(
    intervals: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = []
    cur_start, cur_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= cur_end:
            if end > cur_end:
                cur_end = end
        else:
            merged.append((cur_start, cur_end - cur_start))
            cur_start, cur_end = start, end
    merged.append((cur_start, cur_end - cur_start))
    return tuple(merged)


@dataclass(frozen=True, slots=True)
class HostTransferGeometry:
    """Immutable field geometry for one executor lifetime.

    Device row and layer-slice tables must both be absent or both reside on
    the same device. Binding publishes the two tables together.
    """

    host_rows: torch.Tensor
    device_rows: torch.Tensor | None
    layer_slices: tuple[LayerSlice, ...]
    group_packing: tuple[int, ...]
    host_group_packing: tuple[int, ...]
    host_lcm_block_bytes: int
    num_host_lcm_blocks: int
    num_device_lcm_blocks: int
    row_work: tuple[tuple[int, int], ...]
    device_layer_slices: torch.Tensor | None
    _staged_slice_cache: dict[tuple[int, int], tuple[_StagedGroupSlice, ...]] = field(
        default_factory=dict,
        repr=False,
        compare=False,
        hash=False,
    )
    _dma_group_cache: dict[tuple, tuple] = field(
        default_factory=dict,
        repr=False,
        compare=False,
        hash=False,
    )

    def staged_group_slices(
        self, geometry_offset: int, num_geometry_rows: int
    ) -> tuple[_StagedGroupSlice, ...]:
        """Return cached per-group merged Host spans for a geometry slice."""
        key = (int(geometry_offset), int(num_geometry_rows))
        cached = self._staged_slice_cache.get(key)
        if cached is not None:
            return cached
        if num_geometry_rows <= 0:
            self._staged_slice_cache[key] = ()
            return ()
        rows = self.host_rows[
            geometry_offset : geometry_offset + num_geometry_rows
        ].tolist()
        grouped: dict[int, list[tuple[int, int, int, int, int, int, int]]] = {}
        for row in rows:
            group_index = int(row[0])
            device_buffer_index = int(row[1])
            device_zero = int(row[2])
            device_stride = int(row[3])
            host_block_bytes = int(row[4])
            host_field_offset = int(row[5])
            packing = int(row[6])
            payload_bytes = int(row[7])
            grouped.setdefault(group_index, []).append(
                (
                    device_buffer_index,
                    device_zero,
                    device_stride,
                    host_field_offset,
                    payload_bytes,
                    packing,
                    host_block_bytes,
                )
            )
        slices: list[_StagedGroupSlice] = []
        for group_index, entries in grouped.items():
            spans = _merge_host_spans(
                [
                    (field_off, field_off + payload)
                    for _, _, _, field_off, payload, _, _ in entries
                ]
            )
            span_base = spans[0][0]
            span_end = spans[-1][0] + spans[-1][1]
            staged_block_bytes = span_end - span_base
            max_word_chunks = max(
                (payload + STAGED_TRANSFER_WORD_CHUNK_BYTES - 1)
                // STAGED_TRANSFER_WORD_CHUNK_BYTES
                for _, _, _, _, payload, _, _ in entries
            )
            max_byte_chunks = max(
                (payload + STAGED_TRANSFER_BYTE_CHUNK_BYTES - 1)
                // STAGED_TRANSFER_BYTE_CHUNK_BYTES
                for _, _, _, _, payload, _, _ in entries
            )
            align_bits = staged_block_bytes
            buffer_indices_seen: dict[int, None] = {}
            for (
                buf_idx,
                dev_zero,
                dev_stride,
                field_off,
                payload,
                _,
                _,
            ) in entries:
                buffer_indices_seen[buf_idx] = None
                align_bits |= dev_zero | dev_stride | (field_off - span_base) | payload
            packing = entries[0][5]
            host_block_bytes = entries[0][6]
            slices.append(
                _StagedGroupSlice(
                    group_index=group_index,
                    span_base=span_base,
                    staged_block_bytes=staged_block_bytes,
                    spans=spans,
                    max_word_chunks=max_word_chunks,
                    max_byte_chunks=max_byte_chunks,
                    word_aligned_geometry=(align_bits & 3) == 0,
                    buffer_indices=tuple(buffer_indices_seen),
                    packing=packing,
                    host_block_bytes=host_block_bytes,
                )
            )
        result = tuple(slices)
        self._staged_slice_cache[key] = result
        return result

    def __post_init__(self) -> None:
        if (self.device_rows is None) != (self.device_layer_slices is None):
            raise ValueError("geometry device tables must be bound together")
        if (
            self.device_rows is not None
            and self.device_layer_slices is not None
            and self.device_rows.device != self.device_layer_slices.device
        ):
            raise ValueError("geometry device tables must reside on the same device")

    @property
    def num_groups(self) -> int:
        return len(self.group_packing)

    @property
    def num_field_rows(self) -> int:
        return int(self.host_rows.shape[0])

    def max_device_block_id(self, group_index: int) -> int:
        return self.num_device_lcm_blocks * self.group_packing[group_index]

    def max_host_block_id(self, group_index: int) -> int:
        return self.num_host_lcm_blocks * self.host_group_packing[group_index]

    def bind(
        self,
        device: torch.device,
        *,
        non_blocking: bool,
    ) -> HostTransferGeometry:
        if self.device_rows is not None:
            if self.device_rows.device != device:
                raise ValueError("geometry is already bound to another device")
            return self
        device_rows = torch.empty_like(self.host_rows, device=device)
        device_rows.copy_(self.host_rows, non_blocking=non_blocking)
        layer_slice_host = torch.tensor(
            self.layer_slices, dtype=torch.int64, device="cpu"
        )
        device_layer_slices = torch.empty(
            layer_slice_host.shape, dtype=torch.int64, device=device
        )
        device_layer_slices.copy_(layer_slice_host, non_blocking=non_blocking)
        return replace(
            self,
            device_rows=device_rows,
            device_layer_slices=device_layer_slices,
        )


def _validate_geometry_row(
    row: Sequence[int],
    *,
    row_index: int,
    group_packing: Sequence[int],
    num_device_buffers: int,
    host_lcm_block_bytes: int,
) -> None:
    if len(row) != _GEOMETRY_ROW_WIDTH:
        raise ValueError(
            f"geometry row {row_index} must have {_GEOMETRY_ROW_WIDTH} columns, "
            f"got {len(row)}"
        )
    (
        group_index,
        device_buffer_index,
        device_block_zero_offset_bytes,
        device_block_stride_bytes,
        host_cache_block_bytes,
        host_field_offset_bytes,
        row_packing,
        payload_bytes,
    ) = (int(value) for value in row)
    if not 0 <= group_index < len(group_packing):
        raise IndexError(
            f"geometry row {row_index} group {group_index} outside "
            f"[0, {len(group_packing)})"
        )
    if not 0 <= device_buffer_index < num_device_buffers:
        raise IndexError(
            f"geometry row {row_index} device_buffer_index {device_buffer_index} "
            f"outside [0, {num_device_buffers})"
        )
    if device_block_zero_offset_bytes < 0:
        raise ValueError(
            f"geometry row {row_index} device_block_zero_offset_bytes must be "
            "non-negative"
        )
    if device_block_stride_bytes <= 0:
        raise ValueError(
            f"geometry row {row_index} device_block_stride_bytes must be positive"
        )
    if host_cache_block_bytes <= 0:
        raise ValueError(
            f"geometry row {row_index} host_cache_block_bytes must be positive"
        )
    if host_field_offset_bytes < 0:
        raise ValueError(
            f"geometry row {row_index} host_field_offset_bytes must be non-negative"
        )
    expected_packing = int(group_packing[group_index])
    if row_packing != expected_packing:
        raise ValueError(
            f"geometry row {row_index} cache_blocks_per_lcm_block {row_packing} "
            f"!= group packing {expected_packing}"
        )
    if payload_bytes <= 0:
        raise ValueError(f"geometry row {row_index} payload_bytes must be positive")
    if payload_bytes > device_block_stride_bytes:
        raise ValueError(
            f"geometry row {row_index} payload_bytes cannot exceed "
            "device_block_stride_bytes"
        )
    if host_field_offset_bytes + payload_bytes > host_cache_block_bytes:
        raise ValueError(
            f"geometry row {row_index} field payload lies outside host cache block"
        )
    if row_packing * host_cache_block_bytes > host_lcm_block_bytes:
        raise ValueError(
            f"geometry row {row_index} packed group lies outside host LCM block"
        )


def build_host_transfer_geometry(
    *,
    rows: Sequence[GeometryRow],
    layer_slices: Sequence[LayerSlice],
    group_packing: Sequence[int],
    host_group_packing: Sequence[int],
    host_lcm_block_bytes: int,
    num_host_lcm_blocks: int,
    num_device_lcm_blocks: int,
    num_device_buffers: int,
) -> HostTransferGeometry:
    """Validate and build Host-side geometry shared by transfer operations.

    Args:
        rows: Consumer-ordered field tuples: ``(group_index,
            device_buffer_index, device_block_zero_offset_bytes,
            device_block_stride_bytes, host_cache_block_bytes,
            host_field_offset_bytes, cache_blocks_per_lcm_block,
            payload_bytes)``. Group and buffer indices are zero-based;
            dynamic cache block IDs are one-based. Device block zero is
            reserved, whereas Host blocks are packed without a reserved slot.
        layer_slices: Contiguous ``(row_offset, row_count)`` slices covering
            all field rows in consumer order. Empty consumers have zero rows.
        group_packing: Device cache-block counts per LCM block, by group.
        host_group_packing: Compact Host cache-block counts per LCM block,
            in the same group order. Host packing can differ from Device.
        host_lcm_block_bytes: Byte stride of a packed Host LCM block.
        num_host_lcm_blocks: Host LCM capacity used to bound dynamic block IDs.
        num_device_lcm_blocks: Device LCM capacity, excluding reserved block
            zero, used with group packing to bound dynamic block IDs.
        num_device_buffers: Number of Device buffers referenced by field rows.

    Returns:
        Validated HostTransferGeometry with Host field rows, layer slices,
        bounds, and precomputed per-field work sizing. Device tables remain
        unbound until ``bind`` is called; DMA uses the Host geometry directly.
    """
    if not rows:
        raise ValueError("geometry must contain at least one field row")
    if not group_packing:
        raise ValueError("geometry must contain at least one cache group")
    if host_lcm_block_bytes <= 0:
        raise ValueError("host_lcm_block_bytes must be positive")
    if num_host_lcm_blocks <= 0:
        raise ValueError("num_host_lcm_blocks must be positive")
    if num_device_lcm_blocks <= 0:
        raise ValueError("num_device_lcm_blocks must be positive")
    if num_device_buffers <= 0:
        raise ValueError("num_device_buffers must be positive")
    if any(packing <= 0 for packing in group_packing):
        raise ValueError("group_packing entries must be positive")
    if len(host_group_packing) != len(group_packing):
        raise ValueError("Host and Device packing must cover the same groups")
    if any(packing <= 0 for packing in host_group_packing):
        raise ValueError("host_group_packing entries must be positive")

    group_host_block_bytes: dict[int, int] = {}
    for row_index, row in enumerate(rows):
        _validate_geometry_row(
            row,
            row_index=row_index,
            group_packing=host_group_packing,
            num_device_buffers=num_device_buffers,
            host_lcm_block_bytes=host_lcm_block_bytes,
        )
        group_index = int(row[0])
        row_host_block_bytes = int(row[4])
        expected_host_block_bytes = group_host_block_bytes.get(group_index)
        if expected_host_block_bytes is None:
            group_host_block_bytes[group_index] = row_host_block_bytes
        elif row_host_block_bytes != expected_host_block_bytes:
            raise ValueError(
                f"geometry row {row_index} host_cache_block_bytes "
                f"{row_host_block_bytes} != group {group_index} "
                f"host_cache_block_bytes {expected_host_block_bytes}"
            )

    row_offset = 0
    for layer_index, (slice_offset, num_rows) in enumerate(layer_slices):
        if slice_offset != row_offset:
            raise ValueError(
                f"layer slice {layer_index} offset {slice_offset} != {row_offset}"
            )
        if num_rows < 0:
            raise ValueError("layer slice row counts must be non-negative")
        row_offset += num_rows
    if row_offset != len(rows):
        raise ValueError("layer slices do not cover all geometry rows")

    host_rows = _pinned_host_int64((len(rows), _GEOMETRY_ROW_WIDTH))
    host_rows.copy_(torch.tensor(rows, dtype=torch.int64, device="cpu"))

    return HostTransferGeometry(
        host_rows=host_rows,
        device_rows=None,
        device_layer_slices=None,
        layer_slices=tuple(layer_slices),
        group_packing=tuple(group_packing),
        host_group_packing=tuple(host_group_packing),
        host_lcm_block_bytes=int(host_lcm_block_bytes),
        num_host_lcm_blocks=int(num_host_lcm_blocks),
        num_device_lcm_blocks=int(num_device_lcm_blocks),
        row_work=tuple(
            (
                int(row[0]),
                (int(row[7]) + HOST_CACHE_TRANSFER_CHUNK_BYTES - 1)
                // HOST_CACHE_TRANSFER_CHUNK_BYTES,
            )
            for row in rows
        ),
    )


class HostTransferWorkspace:
    """Reusable address and block tables for one Host-cache transfer stream."""

    def __init__(self) -> None:
        self._address_key: tuple[int, ...] | None = None
        self._address_host: torch.Tensor | None = None
        self._address_table: torch.Tensor | None = None
        self._block_host: torch.Tensor | None = None
        self._block_device: torch.Tensor | None = None
        self._block_group_offsets_host: torch.Tensor | None = None
        self._block_group_offsets_device: torch.Tensor | None = None
        self._num_loaded_blocks = 0
        self._num_committed_blocks = 0
        self._block_group_offsets_count = 0
        self._block_load_generation = 0
        self._block_commit_generation = -1
        self._layer_ready_flags: torch.Tensor | None = None
        self._layer_cta_counts: torch.Tensor | None = None
        self._num_layer_ready = 0
        self._backend_key = None
        self._mode: HostTransferMode | None = None
        self._staging_buffer: StagingBuffer | None = None
        self._dma_batch_cache: dict[
            tuple[int, int, int, int],
            tuple[int, int, int, np.ndarray, np.ndarray],
        ] = {}
        self._dma_batch_cache_stamp: tuple[int, int, int] | None = None

    def bind_staging_buffer(self, staging_buffer: StagingBuffer) -> None:
        """Attach a shared stream-scoped staging buffer to this workspace."""
        self._staging_buffer = staging_buffer

    def staging_buffer(self) -> StagingBuffer:
        """Return the attached stream-scoped staging buffer."""
        if self._staging_buffer is None:
            raise RuntimeError(
                "staging_buffer must be bound via bind_staging_buffer() "
                "before a staged DMA transfer"
            )
        return self._staging_buffer

    def prepare_backend(
        self,
        device_buffers: Sequence[torch.Tensor],
        host_buffer: torch.Tensor,
        *,
        backend: Literal["auto", "triton", "dma"],
    ) -> HostTransferMode:
        """Resolve capability before submitting payload or publishing waits.

        Args:
            device_buffers: Cache buffers on one device.
            host_buffer: Pinned Host allocation to map.
            backend: Requested transport; ``"auto"`` may fall back to DMA.

        Returns:
            Buffer-scoped transport and layer completion capability. Call on
            the transfer stream so newly allocated address tables are ordered.
        """
        if backend not in ("auto", "triton", "dma"):
            raise ValueError(f"unknown cache transfer backend {backend!r}")
        device = device_buffers[0].device
        if backend == "dma":
            return HostTransferMode("dma", layer_ready=False)
        if device.type == "npu":
            if backend == "triton":
                raise RuntimeError("mapped Host Triton transfer is unavailable on NPU")
            key = (
                device,
                tuple(buffer.data_ptr() for buffer in device_buffers),
                host_buffer.data_ptr(),
                "staged_dma",
            )
            if key != self._backend_key:
                self._backend_key = key
                self._mode = None
            if self._mode is None:
                self._address_table = self.bind_device_addresses(device_buffers)
                self._mode = HostTransferMode("staged_dma", layer_ready=False)
            return self._mode
        key = (
            device,
            tuple(buffer.data_ptr() for buffer in device_buffers),
            host_buffer.data_ptr(),
        )
        if key != self._backend_key:
            self._backend_key = key
            self._mode = None
        if self._mode is None:
            try:
                self._address_table = self.bind_addresses(device_buffers, host_buffer)
            except _MappedHostUnavailable:
                if backend == "triton":
                    raise
                self._mode = HostTransferMode("dma", layer_ready=False)
                warnings.warn(
                    "Mapped Host access is unavailable; falling back to DMA",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                self._mode = HostTransferMode(
                    "triton",
                    layer_ready=device.type == "cuda" and layer_ready_ptx_supported(),
                )
        if backend == "triton" and not self._mode.uses_device_tables:
            raise _MappedHostUnavailable("mapped Host access is not available")
        return self._mode

    def _invalidate_block_commit(self) -> None:
        self._block_load_generation += 1
        self._num_committed_blocks = 0
        self._block_group_offsets_count = 0
        self._block_commit_generation = -1
        self._dma_batch_cache.clear()
        self._dma_batch_cache_stamp = None

    def _require_committed_block_state(self) -> None:
        if self._block_commit_generation != self._block_load_generation:
            raise ValueError("block transfers are not committed for the current load")

    def _require_loaded_block_state(self, num_blocks: int) -> None:
        if self._block_commit_generation == self._block_load_generation:
            raise ValueError("block transfers already committed for this load")
        if num_blocks != self._num_loaded_blocks:
            raise ValueError(
                "num_blocks must equal the number of rows loaded for this generation"
            )

    def bind_device_addresses(
        self,
        device_buffers: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Upload Device buffer base pointers without mapping Host memory."""
        device = device_buffers[0].device
        key = tuple(int(buffer.data_ptr()) for buffer in device_buffers) + (
            int(device.index if device.index is not None else 0),
        )
        if self._address_table is None or self._address_key != key:
            addresses = [int(buffer.data_ptr()) for buffer in device_buffers]
            address_host = _pinned_host_int64((len(addresses),)).view(torch.uint64)
            address_host.copy_(
                torch.tensor(addresses, dtype=torch.uint64, device="cpu")
            )
            self._address_table = address_host.to(device, non_blocking=True)
            self._address_host = address_host
            self._address_key = key
        return self._address_table

    def bind_addresses(
        self,
        device_buffers: Sequence[torch.Tensor],
        host_buffer: torch.Tensor,
    ) -> torch.Tensor:
        device = device_buffers[0].device
        try:
            host_ptr = int(current_platform().device_visible_data_ptr(host_buffer))
        except (AttributeError, RuntimeError) as error:
            if not _triton_is_unavailable(error):
                raise
            raise _MappedHostUnavailable(str(error)) from error
        key = tuple(int(buffer.data_ptr()) for buffer in device_buffers) + (
            host_ptr,
            int(device.index if device.index is not None else 0),
        )
        if self._address_table is None or self._address_key != key:
            addresses = [int(buffer.data_ptr()) for buffer in device_buffers]
            addresses.append(host_ptr)
            # A rebind must not overwrite a pinned source whose previous
            # asynchronous upload may still be in flight. The pinned allocator
            # tracks that copy's completion before recycling the old source.
            address_host = _pinned_host_int64((len(addresses),)).view(torch.uint64)
            address_host.copy_(
                torch.tensor(addresses, dtype=torch.uint64, device="cpu")
            )
            self._address_table = address_host.to(device, non_blocking=True)
            self._address_host = address_host
            self._address_key = key
        return self._address_table

    def _ensure_block_host(self, num_blocks: int) -> torch.Tensor:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if self._block_host is None or self._block_host.shape[0] < num_blocks:
            capacity = num_blocks
            if self._block_host is not None:
                capacity = max(capacity, self._block_host.shape[0] * 2)
            self._block_host = _pinned_host_int64((capacity, 2))
        return self._block_host

    def _ensure_block_group_offsets_host(self, num_groups: int) -> torch.Tensor:
        needed = num_groups + 1
        if (
            self._block_group_offsets_host is None
            or self._block_group_offsets_host.shape[0] < needed
        ):
            capacity = needed
            if self._block_group_offsets_host is not None:
                capacity = max(capacity, self._block_group_offsets_host.shape[0] * 2)
            self._block_group_offsets_host = _pinned_host_int64((capacity,))
        return self._block_group_offsets_host

    def _validate_block_transfer(
        self,
        group_index: int,
        device_block_id: int,
        host_block_id: int,
        *,
        geometry: HostTransferGeometry,
    ) -> None:
        if not 0 <= group_index < geometry.num_groups:
            raise IndexError(f"group {group_index} outside [0, {geometry.num_groups})")
        if device_block_id <= 0 or host_block_id <= 0:
            raise ValueError(
                "device_block_id and host_block_id must be 1-based positive integers"
            )
        if device_block_id > geometry.max_device_block_id(group_index):
            raise IndexError(
                f"device_block_id {device_block_id} outside "
                f"[1, {geometry.max_device_block_id(group_index)}] "
                f"for group {group_index}"
            )
        max_host_block_id = geometry.max_host_block_id(group_index)
        if host_block_id > max_host_block_id:
            raise IndexError(
                f"host_block_id {host_block_id} outside [1, {max_host_block_id}] "
                f"for group {group_index}"
            )

    def _reset_loaded_blocks(self, num_groups: int) -> tuple[int, tuple[int, ...]]:
        """Forget the loaded blocks and zero ``num_groups + 1`` offsets.

        Returns:
            The ``(0, offsets)`` result of a load that stages no blocks.
        """
        group_offset_count = num_groups + 1
        offsets = tuple(0 for _ in range(group_offset_count))
        self._num_loaded_blocks = 0
        self._block_group_offsets_count = group_offset_count
        host_offsets = self._ensure_block_group_offsets_host(num_groups)
        host_offsets[:group_offset_count].zero_()
        return 0, offsets

    def _load_columnar_block_transfers(
        self,
        transfers: BlockTransferBatch,
        *,
        geometry: HostTransferGeometry,
    ) -> tuple[int, tuple[int, ...]]:
        """Stage a columnar batch's block pairs into the pinned host table.

        Checks the batch against ``geometry`` (group count, 1-based IDs and
        per-group bounds), then writes ``[device_id, host_id]`` rows grouped
        by cache group.

        Returns:
            ``(num_blocks, group_offsets)``, where ``group_offsets`` holds the
            ``num_groups + 1`` prefix offsets of each group's staged rows.

        Raises:
            ValueError: On a group-count mismatch or a non-positive block ID.
            IndexError: If a block ID exceeds its group's bound.
        """
        if transfers.num_groups != geometry.num_groups:
            raise ValueError(
                f"transfer batch groups {transfers.num_groups} != "
                f"geometry groups {geometry.num_groups}"
            )
        num_blocks = transfers.total_blocks
        if num_blocks == 0:
            return self._reset_loaded_blocks(geometry.num_groups)

        host = self._ensure_block_host(num_blocks)
        host_np = host[:num_blocks].numpy()
        offset = 0
        group_offsets: list[int] = [0]
        for group_index, (device_ids, host_ids) in enumerate(
            zip(transfers.device_groups, transfers.host_groups)
        ):
            count = int(device_ids.size)
            if count:
                if int(device_ids.min()) <= 0 or int(host_ids.min()) <= 0:
                    raise ValueError(
                        "device_block_id and host_block_id must be 1-based "
                        "positive integers"
                    )
                max_device = int(device_ids.max())
                max_device_limit = geometry.max_device_block_id(group_index)
                if max_device > max_device_limit:
                    raise IndexError(
                        f"device_block_id {max_device} outside "
                        f"[1, {max_device_limit}] for group {group_index}"
                    )
                max_host = int(host_ids.max())
                max_host_limit = geometry.max_host_block_id(group_index)
                if max_host > max_host_limit:
                    raise IndexError(
                        f"host_block_id {max_host} outside "
                        f"[1, {max_host_limit}] for group {group_index}"
                    )
                end = offset + count
                host_np[offset:end, 0] = device_ids
                host_np[offset:end, 1] = host_ids
                offset = end
            group_offsets.append(offset)

        group_offset_count = geometry.num_groups + 1
        offsets_tensor = self._ensure_block_group_offsets_host(geometry.num_groups)
        offsets_tensor[:group_offset_count].numpy()[:] = group_offsets
        self._num_loaded_blocks = num_blocks
        self._block_group_offsets_count = group_offset_count
        return num_blocks, tuple(group_offsets)

    def load_block_transfers(
        self,
        transfers: BlockTransferBatch | Sequence[tuple[int, int, int]],
        *,
        geometry: HostTransferGeometry,
    ) -> tuple[int, tuple[int, ...]]:
        """Load dynamic block mappings bucketed stably by cache group.

        Args:
            transfers: Either a columnar :class:`BlockTransferBatch` or legacy
                ``(group_index, device_block_id, host_block_id)`` rows.
            geometry: Static bounds used to validate 1-based block IDs.

        Returns:
            ``(num_blocks, group_offsets)`` where ``group_offsets`` has length
            ``num_groups + 1`` and indexes the flattened host/device tables.
        """

        self._invalidate_block_commit()
        if isinstance(transfers, BlockTransferBatch):
            return self._load_columnar_block_transfers(transfers, geometry=geometry)
        if not transfers:
            return self._reset_loaded_blocks(geometry.num_groups)

        buckets: list[list[tuple[int, int]]] = [[] for _ in range(geometry.num_groups)]
        for group_index, device_block_id, host_block_id in transfers:
            self._validate_block_transfer(
                int(group_index),
                int(device_block_id),
                int(host_block_id),
                geometry=geometry,
            )
            buckets[int(group_index)].append((int(device_block_id), int(host_block_id)))

        flat_rows: list[tuple[int, int]] = []
        group_offsets: list[int] = [0]
        for bucket in buckets:
            flat_rows.extend(bucket)
            group_offsets.append(len(flat_rows))

        group_offset_count = geometry.num_groups + 1
        num_blocks = len(flat_rows)
        host = self._ensure_block_host(num_blocks)
        host[:num_blocks].copy_(
            torch.tensor(flat_rows, dtype=torch.int64, device="cpu")
        )
        offsets = self._ensure_block_group_offsets_host(geometry.num_groups)
        offsets[:group_offset_count].copy_(
            torch.tensor(group_offsets, dtype=torch.int64, device="cpu")
        )
        self._num_loaded_blocks = num_blocks
        self._block_group_offsets_count = group_offset_count
        return num_blocks, tuple(group_offsets)

    def commit_block_transfers(
        self,
        num_blocks: int,
        device: torch.device,
        *,
        non_blocking: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._require_loaded_block_state(num_blocks)
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if self._block_host is None:
            raise ValueError("block host table is empty")
        if self._block_group_offsets_host is None:
            raise ValueError("block group offsets are empty")
        if self._block_group_offsets_count <= 0:
            raise ValueError("block group offsets are empty")

        if self._block_device is None or self._block_device.shape[0] < num_blocks:
            capacity = num_blocks
            if self._block_device is not None:
                capacity = max(capacity, self._block_device.shape[0] * 2)
            self._block_device = torch.empty(
                (capacity, 2), dtype=torch.int64, device=device
            )

        offset_count = self._block_group_offsets_count
        if (
            self._block_group_offsets_device is None
            or self._block_group_offsets_device.shape[0] < offset_count
        ):
            capacity = offset_count
            if self._block_group_offsets_device is not None:
                capacity = max(capacity, self._block_group_offsets_device.shape[0] * 2)
            self._block_group_offsets_device = torch.empty(
                (capacity,), dtype=torch.int64, device=device
            )

        self._block_device[:num_blocks].copy_(
            self._block_host[:num_blocks], non_blocking=non_blocking
        )
        self._block_group_offsets_device[:offset_count].copy_(
            self._block_group_offsets_host[:offset_count],
            non_blocking=non_blocking,
        )
        self._num_committed_blocks = num_blocks
        self._block_commit_generation = self._block_load_generation
        return (
            self._block_device[:num_blocks],
            self._block_group_offsets_device[:offset_count],
        )

    def block_group_offsets_device(self) -> torch.Tensor:
        self._require_committed_block_state()
        if self._block_group_offsets_device is None:
            raise ValueError("block group offsets are empty")
        if self._block_group_offsets_count <= 0:
            raise ValueError("block group offsets are empty")
        return self._block_group_offsets_device[: self._block_group_offsets_count]

    def committed_block_tables(
        self,
        num_blocks: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one complete committed generation's Device metadata."""

        self._require_committed_block_state()
        if num_blocks != self._num_committed_blocks:
            raise ValueError(
                f"num_blocks {num_blocks} must equal committed block count "
                f"{self._num_committed_blocks}"
            )
        if self._block_device is None:
            raise ValueError("block device table is empty")
        return (
            self._block_device[:num_blocks],
            self.block_group_offsets_device(),
        )

    def host_block_rows(self, num_blocks: int) -> torch.Tensor:
        """Return valid Host block-pair rows for the current load."""

        if num_blocks != self._num_loaded_blocks:
            raise ValueError(
                "num_blocks must equal the number of rows loaded for this generation"
            )
        if self._block_host is None:
            raise ValueError("block host table is empty")
        return self._block_host[:num_blocks]

    def block_group_offsets_host(self) -> torch.Tensor:
        """Return only valid Host group offsets for the current load."""

        if self._block_group_offsets_host is None:
            raise ValueError("block group offsets are empty")
        if self._block_group_offsets_count <= 0:
            raise ValueError("block group offsets are empty")
        return self._block_group_offsets_host[: self._block_group_offsets_count]

    def prepare_layer_ready(
        self,
        num_layers: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Allocate or reuse zeroed per-layer ready flags and CTA counters."""

        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        reusable = (
            self._layer_ready_flags is not None
            and self._layer_cta_counts is not None
            and self._layer_ready_flags.device == device
            and self._layer_ready_flags.shape[0] >= num_layers
            and self._layer_cta_counts.shape[0] >= num_layers
        )
        if not reusable:
            capacity = num_layers
            if self._layer_ready_flags is not None:
                capacity = max(capacity, self._layer_ready_flags.shape[0] * 2)
            self._layer_ready_flags = torch.zeros(
                capacity, dtype=torch.int32, device=device
            )
            self._layer_cta_counts = torch.zeros(
                capacity, dtype=torch.int32, device=device
            )
        else:
            self._layer_ready_flags[:num_layers].zero_()
            self._layer_cta_counts[:num_layers].zero_()
        self._num_layer_ready = num_layers
        return self._layer_ready_flags[:num_layers]

    def layer_cta_counts(self) -> torch.Tensor:
        if self._layer_cta_counts is None or self._num_layer_ready <= 0:
            raise ValueError("layer-ready state has not been prepared")
        return self._layer_cta_counts[: self._num_layer_ready]


def _triton_is_unavailable(error: Exception) -> bool:
    message = str(error).lower()
    return any(
        marker in message
        for marker in (
            "hostgetdevicepointer",
            "mapped host access is not available",
        )
    )


@dataclass(frozen=True, slots=True)
class _BlockRangeColumns:
    """Columnar DMA byte ranges produced by ``_make_block_ranges``.

    Behaves as a tuple-compatible iterable of ``(buf_idx, dev_off, host_off,
    num_bytes)`` entries while allowing ``_validate_ranges`` and
    ``_transfer_dma`` to validate, coalesce, and submit transfers directly from
    contiguous NumPy arrays without Python tuple materialization.
    """

    buf_ids: np.ndarray
    dev_offsets: np.ndarray
    host_offsets: np.ndarray
    sizes: np.ndarray
    max_dev_end_by_buf: tuple[tuple[int, int], ...]
    max_host_end: int
    single_buf_idx: int | None

    def __len__(self) -> int:
        return int(self.sizes.size)

    def __iter__(self) -> Iterator[tuple[int, int, int, int]]:
        return zip(
            self.buf_ids.tolist(),
            self.dev_offsets.tolist(),
            self.host_offsets.tolist(),
            self.sizes.tolist(),
            strict=True,
        )

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _BlockRangeColumns):
            return (
                np.array_equal(self.buf_ids, other.buf_ids)
                and np.array_equal(self.dev_offsets, other.dev_offsets)
                and np.array_equal(self.host_offsets, other.host_offsets)
                and np.array_equal(self.sizes, other.sizes)
            )
        if isinstance(other, tuple):
            return tuple(self) == other
        return NotImplemented


_EMPTY_I64 = np.empty(0, dtype=np.int64)
_EMPTY_U64 = np.empty(0, dtype=np.uint64)
_EMPTY_BLOCK_RANGE_COLUMNS = _BlockRangeColumns(
    buf_ids=_EMPTY_I64,
    dev_offsets=_EMPTY_U64,
    host_offsets=_EMPTY_U64,
    sizes=_EMPTY_U64,
    max_dev_end_by_buf=(),
    max_host_end=0,
    single_buf_idx=None,
)


_MAX_DMA_GROUP_CACHE_ENTRIES = 128


@dataclass(frozen=True, slots=True)
class _DmaGroupTable:
    """Cached per-group static field geometry for vectorized DMA range expansion."""

    group_index: int
    packing: int
    host_block_bytes: int
    buf_idx_arr: np.ndarray
    single_buf_idx: int | None
    dev_zero_arr: np.ndarray
    dev_stride_arr: np.ndarray
    host_off_arr: np.ndarray
    payload_arr: np.ndarray
    dev_bound_specs: tuple[tuple[int, int, int, int], ...]
    max_host_field_end: int


def _get_dma_group_tables(
    geometry: HostTransferGeometry,
    geometry_offset: int,
    num_geometry_rows: int,
) -> tuple[_DmaGroupTable, ...]:
    key = (geometry_offset, num_geometry_rows)
    cached = geometry._dma_group_cache.get(key)
    if cached is not None:
        return cached
    rows = geometry.host_rows[
        geometry_offset : geometry_offset + num_geometry_rows
    ].tolist()
    grouped: dict[int, list[tuple[int, int, int, int, int, int, int]]] = {}
    for row in rows:
        (
            g_idx,
            buf_idx,
            dev_zero,
            dev_stride,
            host_block_bytes,
            host_field_off,
            packing,
            payload_bytes,
        ) = (int(v) for v in row)
        if dev_zero < 0 or host_field_off < 0 or payload_bytes <= 0 or dev_stride <= 0:
            raise ValueError(
                "cache transfer offsets must be non-negative and non-empty"
            )
        grouped.setdefault(g_idx, []).append(
            (
                buf_idx,
                dev_zero,
                dev_stride,
                host_block_bytes,
                host_field_off,
                packing,
                payload_bytes,
            )
        )
    tables: list[_DmaGroupTable] = []
    for g_idx, entries in grouped.items():
        host_block_bytes = entries[0][3]
        packing = entries[0][5]
        if any(e[3] != host_block_bytes for e in entries):
            raise ValueError(
                f"geometry group {g_idx} rows must share host_cache_block_bytes"
            )
        buf_idx_arr = np.array([e[0] for e in entries], dtype=np.int64)
        first_buf = int(buf_idx_arr[0])
        single_buf_idx = (
            first_buf
            if buf_idx_arr.size == 1
            or (
                int(buf_idx_arr.min()) == first_buf
                and int(buf_idx_arr.max()) == first_buf
            )
            else None
        )
        dev_zero_arr = np.array([e[1] for e in entries], dtype=np.uint64)
        dev_stride_arr = np.array([e[2] for e in entries], dtype=np.uint64)
        host_off_arr = np.array([e[4] for e in entries], dtype=np.uint64)
        payload_arr = np.array([e[6] for e in entries], dtype=np.uint64)
        dev_bound_specs = tuple((e[0], e[1], e[2], e[6]) for e in entries)
        max_host_field_end = max(e[4] + e[6] for e in entries)
        tables.append(
            _DmaGroupTable(
                group_index=g_idx,
                packing=packing,
                host_block_bytes=host_block_bytes,
                buf_idx_arr=buf_idx_arr,
                single_buf_idx=single_buf_idx,
                dev_zero_arr=dev_zero_arr,
                dev_stride_arr=dev_stride_arr,
                host_off_arr=host_off_arr,
                payload_arr=payload_arr,
                dev_bound_specs=dev_bound_specs,
                max_host_field_end=max_host_field_end,
            )
        )
    tables_tuple = tuple(tables)
    cache_limit = max(_MAX_DMA_GROUP_CACHE_ENTRIES, len(geometry.layer_slices) * 2 + 16)
    cache = geometry._dma_group_cache
    if key not in cache and len(cache) >= cache_limit:
        cache.pop(next(iter(cache)), None)
    cache[key] = tables_tuple
    return tables_tuple


def _get_dma_batch_group(
    cache: (
        dict[
            tuple[int, int, int, int],
            tuple[int, int, int, np.ndarray, np.ndarray],
        ]
        | None
    ),
    block_rows,
    group_offsets,
    table: _DmaGroupTable,
    host_lcm_int: int,
) -> tuple[int, int, int, np.ndarray, np.ndarray]:
    """Return validated per-batch device/host block offsets cached across layers."""
    cache_key = (
        table.group_index,
        table.packing,
        table.host_block_bytes,
        host_lcm_int,
    )
    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            return cached
    g_start = int(group_offsets[table.group_index].item())
    g_end = int(group_offsets[table.group_index + 1].item())
    count = g_end - g_start
    if count <= 0:
        entry = (0, 0, 0, _EMPTY_U64, _EMPTY_U64)
        if cache is not None:
            cache[cache_key] = entry
        return entry
    if count == 1:
        row0 = block_rows[g_start:g_end][0]
        d0 = int(row0[0].item())
        h0 = int(row0[1].item())
        if d0 < 0:
            raise ValueError(
                "cache transfer offsets must be non-negative and non-empty"
            )
        if h0 < 1:
            raise ValueError("host_block_id must be a 1-based positive integer")
        hp, hc = divmod(h0 - 1, table.packing)
        max_host_blk_off = hp * host_lcm_int + hc * table.host_block_bytes
        dev_u64 = np.array((d0 & 0xFFFFFFFFFFFFFFFF,), dtype=np.uint64)
        host_blk_off = np.array(
            (max_host_blk_off & 0xFFFFFFFFFFFFFFFF,), dtype=np.uint64
        )
        entry = (1, d0, max_host_blk_off, dev_u64, host_blk_off)
        if cache is not None:
            cache[cache_key] = entry
        return entry

    group_rows = block_rows[g_start:g_end].numpy()
    dev_ids = group_rows[:, 0]
    host_ids = group_rows[:, 1]
    if int(dev_ids.min()) < 0:
        raise ValueError("cache transfer offsets must be non-negative and non-empty")
    if int(host_ids.min()) < 1:
        raise ValueError("host_block_id must be a 1-based positive integer")

    # Compute exact arbitrary-precision upper bounds before fixed-width
    # uint64 offset math so oversized block IDs cannot wrap modulo 2**64.
    max_dev_id = int(dev_ids.max())
    max_host_parent, max_host_child = divmod(int(host_ids.max()) - 1, table.packing)
    max_host_blk_off = (
        max_host_parent * host_lcm_int + max_host_child * table.host_block_bytes
    )
    with np.errstate(over="ignore"):
        host_zb = (host_ids - 1).astype(np.uint64)
        if table.packing * table.host_block_bytes == host_lcm_int:
            host_blk_off = host_zb * np.uint64(table.host_block_bytes)
        else:
            packing_u64 = np.uint64(table.packing)
            host_blk_off = (host_zb // packing_u64) * np.uint64(host_lcm_int) + (
                host_zb % packing_u64
            ) * np.uint64(table.host_block_bytes)
        dev_u64 = dev_ids.astype(np.uint64)
    entry = (count, max_dev_id, max_host_blk_off, dev_u64, host_blk_off)
    if cache is not None:
        cache[cache_key] = entry
    return entry


def _make_block_ranges(
    geometry: HostTransferGeometry,
    workspace: HostTransferWorkspace,
    *,
    num_blocks: int,
    geometry_offset: int,
    num_geometry_rows: int,
) -> _BlockRangeColumns:
    tables = _get_dma_group_tables(geometry, geometry_offset, num_geometry_rows)
    if not tables:
        return _EMPTY_BLOCK_RANGE_COLUMNS
    block_rows = workspace.host_block_rows(num_blocks)
    group_offsets = workspace.block_group_offsets_host()
    batch_cache = None
    if isinstance(block_rows, torch.Tensor) and isinstance(group_offsets, torch.Tensor):
        stamp = (
            workspace._block_load_generation,
            block_rows._version,
            group_offsets._version,
        )
        if workspace._dma_batch_cache_stamp != stamp:
            workspace._dma_batch_cache.clear()
            workspace._dma_batch_cache_stamp = stamp
        batch_cache = workspace._dma_batch_cache
    host_lcm_int = int(geometry.host_lcm_block_bytes)

    if len(tables) == 1:
        table = tables[0]
        count, max_dev_id, max_host_blk_off, dev_u64, host_blk_off = (
            _get_dma_batch_group(
                batch_cache, block_rows, group_offsets, table, host_lcm_int
            )
        )
        if count <= 0:
            return _EMPTY_BLOCK_RANGE_COLUMNS
        max_dev_end_map: dict[int, int] = {}
        overflows_u64 = False
        for buf_idx, dev_zero, dev_stride, payload_bytes in table.dev_bound_specs:
            end = dev_zero + max_dev_id * dev_stride + payload_bytes
            if end >= (1 << 64):
                overflows_u64 = True
            prev = max_dev_end_map.get(buf_idx)
            if prev is None or end > prev:
                max_dev_end_map[buf_idx] = end
        max_host_end = max_host_blk_off + table.max_host_field_end
        if max_host_end >= (1 << 64):
            overflows_u64 = True
        if count == 1:
            if overflows_u64:
                with np.errstate(over="ignore"):
                    dev_offsets = table.dev_zero_arr + dev_u64[0] * table.dev_stride_arr
                    host_offsets = table.host_off_arr + host_blk_off[0]
            else:
                dev_offsets = table.dev_zero_arr + dev_u64[0] * table.dev_stride_arr
                host_offsets = table.host_off_arr + host_blk_off[0]
            return _BlockRangeColumns(
                buf_ids=table.buf_idx_arr,
                dev_offsets=dev_offsets,
                host_offsets=host_offsets,
                sizes=table.payload_arr,
                max_dev_end_by_buf=tuple(sorted(max_dev_end_map.items())),
                max_host_end=max_host_end,
                single_buf_idx=table.single_buf_idx,
            )
        if overflows_u64:
            with np.errstate(over="ignore"):
                dev_offsets = (
                    table.dev_zero_arr[:, None]
                    + dev_u64[None, :] * table.dev_stride_arr[:, None]
                ).reshape(-1)
                host_offsets = (
                    table.host_off_arr[:, None] + host_blk_off[None, :]
                ).reshape(-1)
        else:
            dev_offsets = (
                table.dev_zero_arr[:, None]
                + dev_u64[None, :] * table.dev_stride_arr[:, None]
            ).reshape(-1)
            host_offsets = (
                table.host_off_arr[:, None] + host_blk_off[None, :]
            ).reshape(-1)
        return _BlockRangeColumns(
            buf_ids=table.buf_idx_arr.repeat(count),
            dev_offsets=dev_offsets,
            host_offsets=host_offsets,
            sizes=table.payload_arr.repeat(count),
            max_dev_end_by_buf=tuple(sorted(max_dev_end_map.items())),
            max_host_end=max_host_end,
            single_buf_idx=table.single_buf_idx,
        )

    buf_parts: list[np.ndarray] = []
    dev_parts: list[np.ndarray] = []
    host_parts: list[np.ndarray] = []
    size_parts: list[np.ndarray] = []
    max_dev_end_map = {}
    max_host_end = 0
    seen_single_buf: int | None = None
    all_single_buf = True

    for table in tables:
        count, max_dev_id, max_host_blk_off, dev_u64, host_blk_off = (
            _get_dma_batch_group(
                batch_cache, block_rows, group_offsets, table, host_lcm_int
            )
        )
        if count <= 0:
            continue
        for buf_idx, dev_zero, dev_stride, payload_bytes in table.dev_bound_specs:
            end = dev_zero + max_dev_id * dev_stride + payload_bytes
            prev = max_dev_end_map.get(buf_idx)
            if prev is None or end > prev:
                max_dev_end_map[buf_idx] = end
        group_max_host_end = max_host_blk_off + table.max_host_field_end
        if group_max_host_end > max_host_end:
            max_host_end = group_max_host_end

        if table.single_buf_idx is None:
            all_single_buf = False
        elif seen_single_buf is None:
            seen_single_buf = table.single_buf_idx
        elif seen_single_buf != table.single_buf_idx:
            all_single_buf = False

        if count == 1:
            with np.errstate(over="ignore"):
                dev_offsets = table.dev_zero_arr + dev_u64[0] * table.dev_stride_arr
                host_offsets = table.host_off_arr + host_blk_off[0]
            buf_parts.append(table.buf_idx_arr)
            dev_parts.append(dev_offsets)
            host_parts.append(host_offsets)
            size_parts.append(table.payload_arr)
        else:
            with np.errstate(over="ignore"):
                dev_offsets = (
                    table.dev_zero_arr[:, None]
                    + dev_u64[None, :] * table.dev_stride_arr[:, None]
                ).reshape(-1)
                host_offsets = (
                    table.host_off_arr[:, None] + host_blk_off[None, :]
                ).reshape(-1)
            buf_parts.append(table.buf_idx_arr.repeat(count))
            dev_parts.append(dev_offsets)
            host_parts.append(host_offsets)
            size_parts.append(table.payload_arr.repeat(count))

    if not size_parts:
        return _EMPTY_BLOCK_RANGE_COLUMNS
    if len(size_parts) == 1:
        all_bufs, all_dev, all_host, all_sizes = (
            buf_parts[0],
            dev_parts[0],
            host_parts[0],
            size_parts[0],
        )
    else:
        all_bufs = np.concatenate(buf_parts)
        all_dev = np.concatenate(dev_parts)
        all_host = np.concatenate(host_parts)
        all_sizes = np.concatenate(size_parts)
    return _BlockRangeColumns(
        buf_ids=all_bufs,
        dev_offsets=all_dev,
        host_offsets=all_host,
        sizes=all_sizes,
        max_dev_end_by_buf=tuple(sorted(max_dev_end_map.items())),
        max_host_end=max_host_end,
        single_buf_idx=seen_single_buf if all_single_buf else None,
    )


def _block_work_items(
    geometry: HostTransferGeometry,
    workspace: HostTransferWorkspace,
    *,
    geometry_offset: int,
    num_geometry_rows: int,
) -> int:
    """Return the largest real block/chunk count in a geometry slice."""

    group_offsets = workspace.block_group_offsets_host().tolist()
    work_items = 0
    for group_index, num_chunks in geometry.row_work[
        geometry_offset : geometry_offset + num_geometry_rows
    ]:
        group_blocks = int(group_offsets[group_index + 1] - group_offsets[group_index])
        work_items = max(work_items, group_blocks * num_chunks)
    return work_items


def transfer_cache_blocks(
    direction: Literal["d2h", "h2d"],
    device_buffers: Sequence[torch.Tensor],
    host_buffer: torch.Tensor,
    geometry: HostTransferGeometry,
    workspace: HostTransferWorkspace,
    stream,
    *,
    num_blocks: int,
    geometry_offset: int,
    num_geometry_rows: int,
    backend: Literal["auto", "triton", "dma"],
    grid_cap: int | None,
    layer_ready_flags: torch.Tensor | None,
) -> None:
    """Copy compact Host blocks using static geometry and dynamic block IDs.

    Args:
        direction: ``"d2h"`` for writeback or ``"h2d"`` for restore.
        device_buffers: Device tensors referenced by static geometry rows.
        host_buffer: Contiguous pinned uint8 compact Host allocation.
        geometry: Immutable transfer geometry, Device-bound when using Triton.
        workspace: Current dynamic block mapping; Triton requires it committed.
        stream: Device stream ordering the asynchronous copies.
        num_blocks: Number of valid dynamic block-pair rows.
        geometry_offset: First static field row for this layer.
        num_geometry_rows: Number of static field rows for this layer.
        backend: Prefer mapped-Host Triton or lazily expand ranges for DMA.
        grid_cap: Max Triton CTAs, or None to use the configured grid cap.
        layer_ready_flags: Optional per-layer Device flags. On NVIDIA, Triton
            copies every layer slice in one grid and release-stores each flag.
            Other vendors keep the event path; ``auto`` falls back to DMA and
            fills the flags after the full range copy.

    Returns:
        None. Completion is observed by recording an event on ``stream``.
    """

    if direction not in ("d2h", "h2d"):
        raise ValueError(f"unknown cache transfer direction {direction!r}")
    if backend not in ("auto", "triton", "dma"):
        raise ValueError(f"unknown cache transfer backend {backend!r}")
    if geometry_offset < 0 or num_geometry_rows < 0:
        raise ValueError("geometry slice values must be non-negative")
    if geometry_offset + num_geometry_rows > geometry.num_field_rows:
        raise ValueError("geometry slice lies outside the static table")
    if num_blocks < 0:
        raise ValueError("num_blocks must be non-negative")
    if layer_ready_flags is not None:
        if (
            direction != "h2d"
            or geometry_offset != 0
            or num_geometry_rows != geometry.num_field_rows
        ):
            raise ValueError("layer-ready flags require a full-geometry H2D transfer")
        if layer_ready_flags.dtype != torch.int32 or layer_ready_flags.ndim != 1:
            raise ValueError("layer_ready_flags must be a 1-D int32 tensor")
        if layer_ready_flags.numel() != len(geometry.layer_slices):
            raise ValueError("layer_ready_flags must cover every geometry layer")
    if num_blocks == 0:
        return
    if layer_ready_flags is None and num_geometry_rows == 0:
        return

    def _publish_dma_flags() -> None:
        if layer_ready_flags is None:
            return
        device_module = torch.get_device_module(device_buffers[0].device)
        with device_module.stream(stream) if stream is not None else nullcontext():
            layer_ready_flags.fill_(1)

    def transfer_dma() -> None:
        ranges = _make_block_ranges(
            geometry,
            workspace,
            num_blocks=num_blocks,
            geometry_offset=geometry_offset,
            num_geometry_rows=num_geometry_rows,
        )
        _transfer_cache_ranges(
            direction,
            device_buffers,
            host_buffer,
            ranges,
            stream,
        )
        _publish_dma_flags()

    if backend == "dma":
        transfer_dma()
        return
    if layer_ready_flags is not None and not layer_ready_ptx_supported():
        if backend == "triton":
            raise ValueError("flagged Triton transfers require NVIDIA PTX")
        transfer_dma()
        return

    # An empty layer must not map buffers or touch the accelerator runtime.
    work_items = _block_work_items(
        geometry,
        workspace,
        geometry_offset=geometry_offset,
        num_geometry_rows=num_geometry_rows,
    )
    if work_items == 0 and layer_ready_flags is None:
        workspace.host_block_rows(num_blocks)
        return

    device_module = torch.get_device_module(device_buffers[0].device)
    with device_module.stream(stream) if stream is not None else nullcontext():
        mode = workspace.prepare_backend(device_buffers, host_buffer, backend=backend)
        if mode.backend == "dma":
            transfer_dma()
            return
        if geometry.device_rows is None:
            raise ValueError("geometry must be bound before a Triton block transfer")
        block_rows, group_offsets = workspace.committed_block_tables(num_blocks)
        if mode.backend == "staged_dma":
            _transfer_staged_dma(
                direction,
                device_buffers,
                host_buffer,
                geometry,
                workspace,
                block_rows,
                stream,
                num_blocks=num_blocks,
                geometry_offset=geometry_offset,
                num_geometry_rows=num_geometry_rows,
                grid_cap=grid_cap,
            )
            _publish_dma_flags()
            return
        triton_kwargs = {
            "geometry_offset": geometry_offset,
            "num_geometry_rows": num_geometry_rows,
            "host_lcm_block_bytes": geometry.host_lcm_block_bytes,
            "work_items": work_items,
            "num_device_buffers": len(device_buffers),
            "grid_cap": grid_cap,
            "layer_ready_flags": None,
            "layer_slices": None,
            "layer_cta_counts": None,
        }
        if layer_ready_flags is not None:
            if geometry.device_layer_slices is None:
                raise ValueError(
                    "geometry layer slices must be bound before a flagged Triton transfer"
                )
            triton_kwargs["layer_ready_flags"] = layer_ready_flags
            triton_kwargs["layer_slices"] = geometry.device_layer_slices
            triton_kwargs["layer_cta_counts"] = workspace.layer_cta_counts()
        _transfer_cache_blocks_triton(
            workspace._address_table,
            geometry.device_rows,
            block_rows,
            group_offsets,
            0 if direction == "d2h" else 1,
            **triton_kwargs,
        )


def _ascend_stream_and_device(device: torch.device, stream) -> tuple[int, int]:
    """Return ``(device_id, aclrtStream)`` after flushing torch_npu's task queue."""
    device_module = torch.get_device_module(device)
    active_stream = (
        stream if stream is not None else device_module.current_stream(device)
    )
    device_id = int(
        device.index if device.index is not None else device_module.current_device()
    )
    # Accessing ``.npu_stream`` drains torch_npu's host task queue before
    # submitting directly to ``libascendcl``, preserving stream FIFO order.
    return device_id, int(active_stream.npu_stream)


def _copy_staging_host(
    direction: Literal["d2h", "h2d"],
    staging: torch.Tensor,
    host_buffer: torch.Tensor,
    staging_offsets: Sequence[int] | np.ndarray,
    host_offsets: Sequence[int] | np.ndarray,
    sizes: Sequence[int] | np.ndarray,
    *,
    device: torch.device,
    stream,
) -> None:
    if len(sizes) == 0:
        return
    if device.type == "npu":
        from tokenspeed_kernel.thirdparty.ascend.memcpy import (
            ascend_memcpy_batch_async,
        )

        staging_base = np.uint64(int(staging.data_ptr()))
        host_base = np.uint64(int(host_buffer.data_ptr()))
        host_u64 = np.ascontiguousarray(host_offsets, dtype=np.uint64) + host_base
        staging_u64 = (
            np.ascontiguousarray(staging_offsets, dtype=np.uint64) + staging_base
        )
        sizes_u64 = np.ascontiguousarray(sizes, dtype=np.uint64)
        if direction == "d2h":
            dst_addrs, src_addrs = host_u64, staging_u64
        else:
            dst_addrs, src_addrs = staging_u64, host_u64
        # Drain torch_npu's host task queue before each direct libascendcl
        # batch copy so FIFO order with the surrounding Triton staging kernel
        # holds across chunks regardless of torch_npu launch queuing.
        device_id, stream_ptr = _ascend_stream_and_device(device, stream)
        ascend_memcpy_batch_async(
            dst_addrs=dst_addrs,
            src_addrs=src_addrs,
            sizes=sizes_u64,
            direction=direction,
            device_id=device_id,
            stream_ptr=stream_ptr,
        )
        return

    s_iter = (
        staging_offsets.tolist()
        if isinstance(staging_offsets, np.ndarray)
        else staging_offsets
    )
    h_iter = (
        host_offsets.tolist() if isinstance(host_offsets, np.ndarray) else host_offsets
    )
    z_iter = sizes.tolist() if isinstance(sizes, np.ndarray) else sizes
    for staging_offset, host_offset, num_bytes in zip(
        s_iter, h_iter, z_iter, strict=True
    ):
        staging_slice = staging[staging_offset : staging_offset + num_bytes]
        host_slice = host_buffer[host_offset : host_offset + num_bytes]
        if direction == "d2h":
            host_slice.copy_(staging_slice, non_blocking=True)
        else:
            staging_slice.copy_(host_slice, non_blocking=True)


def _transfer_staged_dma(
    direction: Literal["d2h", "h2d"],
    device_buffers: Sequence[torch.Tensor],
    host_buffer: torch.Tensor,
    geometry: HostTransferGeometry,
    workspace: HostTransferWorkspace,
    block_rows_device: torch.Tensor,
    stream,
    *,
    num_blocks: int,
    geometry_offset: int,
    num_geometry_rows: int,
    grid_cap: int | None,
) -> None:
    """Gather/scatter scattered Device fields via HBM staging and batched SDMA.

    For each cache group referenced by ``(geometry_offset, num_geometry_rows)``,
    fields are packed into the group's exact compact Host block layout inside a
    fixed-size HBM staging buffer and moved between staging and Host in one
    batched SDMA transfer per chunk. This collapses dozens of small per-layer /
    per-field copies (such as 4 KB TLS metadata fields) into one contiguous
    transfer per block while keeping HBM usage O(1) with respect to context
    length.
    """
    device = device_buffers[0].device
    if (
        host_buffer.device.type != "cpu"
        or host_buffer.dtype != torch.uint8
        or not host_buffer.is_contiguous()
        or (device.type != "cpu" and not host_buffer.is_pinned())
    ):
        raise ValueError("host_buffer must be contiguous pinned CPU uint8")
    group_slices = geometry.staged_group_slices(geometry_offset, num_geometry_rows)
    if not group_slices:
        return
    group_offsets = workspace.block_group_offsets_host().tolist()
    active_slices = [
        group_slice
        for group_slice in group_slices
        if int(group_offsets[group_slice.group_index + 1])
        > int(group_offsets[group_slice.group_index])
    ]
    if not active_slices:
        return

    host_block_rows = workspace.host_block_rows(num_blocks)
    max_block_bytes = max(
        group_slice.staged_block_bytes for group_slice in active_slices
    )
    staging = workspace.staging_buffer().acquire(max_block_bytes, device)
    staging_bytes = staging.numel()
    stage_direction = 0 if direction == "d2h" else 1
    host_lcm_bytes = geometry.host_lcm_block_bytes
    host_numel = host_buffer.numel()

    for group_slice in active_slices:
        group_start = int(group_offsets[group_slice.group_index])
        group_end = int(group_offsets[group_slice.group_index + 1])
        group_count = group_end - group_start
        host_ids_np = host_block_rows[group_start:group_end, 1].numpy()
        chunk_capacity = max(1, staging_bytes // group_slice.staged_block_bytes)
        span_base = group_slice.span_base
        spans = group_slice.spans
        max_span_end = spans[-1][0] + spans[-1][1]
        packing = group_slice.packing
        host_block_bytes = group_slice.host_block_bytes
        tightly_packed = packing * host_block_bytes == host_lcm_bytes
        staged_block_bytes = group_slice.staged_block_bytes
        multi_span = len(spans) > 1
        if multi_span:
            span_offsets_np = np.array([s[0] for s in spans], dtype=np.int64)
            span_rel_offsets_np = span_offsets_np - span_base
            span_sizes_np = np.array([s[1] for s in spans], dtype=np.int64)
        use_words = (
            group_slice.word_aligned_geometry
            and (staging.data_ptr() & 3) == 0
            and all(
                (device_buffers[buf_idx].data_ptr() & 3) == 0
                for buf_idx in group_slice.buffer_indices
            )
        )
        max_chunks = (
            group_slice.max_word_chunks if use_words else group_slice.max_byte_chunks
        )

        for local_start in range(0, group_count, chunk_capacity):
            local_end = min(local_start + chunk_capacity, group_count)
            chunk_blocks = local_end - local_start
            chunk_host_ids = host_ids_np[local_start:local_end]
            if int(chunk_host_ids.min()) <= 0:
                raise ValueError("host_block_id must be a 1-based positive integer")
            # Validate upper bound in arbitrary-precision Python int before
            # fixed-width NumPy offset math so large IDs cannot wrap around.
            max_host_parent, max_host_child = divmod(
                int(chunk_host_ids.max()) - 1, packing
            )
            if (
                max_host_parent * host_lcm_bytes
                + max_host_child * host_block_bytes
                + max_span_end
                > host_numel
            ):
                raise IndexError("staged cache transfer range lies outside Host buffer")
            host_zero_based = chunk_host_ids - 1
            if tightly_packed:
                host_block_offsets = host_zero_based * host_block_bytes
            else:
                host_parent, host_child = np.divmod(host_zero_based, packing)
                host_block_offsets = (
                    host_parent * host_lcm_bytes + host_child * host_block_bytes
                )
            if not multi_span:
                span_offset, span_bytes = spans[0]
                target_host = host_block_offsets + span_offset
                staging_offs = (
                    np.arange(chunk_blocks, dtype=np.int64) * staged_block_bytes
                )
                if chunk_blocks == 1:
                    staging_offsets = staging_offs
                    host_offsets = target_host
                    sizes = np.array((span_bytes,), dtype=np.int64)
                else:
                    is_start = np.empty(chunk_blocks, dtype=np.bool_)
                    is_start[0] = True
                    is_start[1:] = (target_host[1:] - target_host[:-1]) != span_bytes
                    run_starts = np.flatnonzero(is_start)
                    if run_starts.size == chunk_blocks:
                        staging_offsets = staging_offs
                        host_offsets = target_host
                        sizes = np.full(chunk_blocks, span_bytes, dtype=np.int64)
                    else:
                        run_ends = np.empty(run_starts.size, dtype=np.int64)
                        run_ends[:-1] = run_starts[1:]
                        run_ends[-1] = chunk_blocks
                        staging_offsets = staging_offs[run_starts]
                        host_offsets = target_host[run_starts]
                        sizes = (run_ends - run_starts) * span_bytes
            else:
                all_host = (
                    host_block_offsets[:, None] + span_offsets_np[None, :]
                ).reshape(-1)
                all_staging = (
                    np.arange(chunk_blocks, dtype=np.int64)[:, None]
                    * staged_block_bytes
                    + span_rel_offsets_np[None, :]
                ).reshape(-1)
                all_sizes = np.tile(span_sizes_np, chunk_blocks)
                total_spans = all_sizes.size
                is_start = np.empty(total_spans, dtype=np.bool_)
                is_start[0] = True
                is_start[1:] = (
                    (all_staging[:-1] + all_sizes[:-1]) != all_staging[1:]
                ) | ((all_host[:-1] + all_sizes[:-1]) != all_host[1:])
                run_starts = np.flatnonzero(is_start)
                if run_starts.size == total_spans:
                    staging_offsets = all_staging
                    host_offsets = all_host
                    sizes = all_sizes
                else:
                    staging_offsets = all_staging[run_starts]
                    host_offsets = all_host[run_starts]
                    sizes = np.add.reduceat(all_sizes, run_starts)

            if direction == "d2h":
                _stage_cache_blocks_triton(
                    workspace._address_table,
                    geometry.device_rows,
                    block_rows_device,
                    staging,
                    stage_direction,
                    geometry_offset=geometry_offset,
                    num_geometry_rows=num_geometry_rows,
                    target_group=group_slice.group_index,
                    chunk_start=group_start + local_start,
                    chunk_blocks=chunk_blocks,
                    span_base=span_base,
                    staged_block_bytes=group_slice.staged_block_bytes,
                    work_items=chunk_blocks * max_chunks,
                    use_words=use_words,
                    grid_cap=grid_cap,
                )
                _copy_staging_host(
                    direction,
                    staging,
                    host_buffer,
                    staging_offsets,
                    host_offsets,
                    sizes,
                    device=device,
                    stream=stream,
                )
            else:
                _copy_staging_host(
                    direction,
                    staging,
                    host_buffer,
                    staging_offsets,
                    host_offsets,
                    sizes,
                    device=device,
                    stream=stream,
                )
                _stage_cache_blocks_triton(
                    workspace._address_table,
                    geometry.device_rows,
                    block_rows_device,
                    staging,
                    stage_direction,
                    geometry_offset=geometry_offset,
                    num_geometry_rows=num_geometry_rows,
                    target_group=group_slice.group_index,
                    chunk_start=group_start + local_start,
                    chunk_blocks=chunk_blocks,
                    span_base=span_base,
                    staged_block_bytes=group_slice.staged_block_bytes,
                    work_items=chunk_blocks * max_chunks,
                    use_words=use_words,
                    grid_cap=grid_cap,
                )


def _range_columns_from_tuples(
    ranges: Sequence[tuple[int, int, int, int]],
    *,
    num_device_buffers: int | None = None,
) -> _BlockRangeColumns:
    """Validate and convert raw ``(buf_idx, dev_off, host_off, num_bytes)`` tuples."""
    if not ranges:
        return _EMPTY_BLOCK_RANGE_COLUMNS
    buf_list: list[int] = []
    dev_list: list[int] = []
    host_list: list[int] = []
    size_list: list[int] = []
    max_dev_end_map: dict[int, int] = {}
    max_host_end = 0
    first_buf: int | None = None
    all_same_buf = True
    for buf_idx, dev_off, host_off, num_bytes in ranges:
        if num_device_buffers is not None and not 0 <= buf_idx < num_device_buffers:
            raise IndexError(f"unknown device buffer {buf_idx}")
        if dev_off < 0 or host_off < 0 or num_bytes <= 0:
            raise ValueError(
                "cache transfer offsets must be non-negative and non-empty"
            )
        if first_buf is None:
            first_buf = buf_idx
        elif buf_idx != first_buf:
            all_same_buf = False
        dev_end = dev_off + num_bytes
        prev = max_dev_end_map.get(buf_idx)
        if prev is None or dev_end > prev:
            max_dev_end_map[buf_idx] = dev_end
        host_end = host_off + num_bytes
        if host_end > max_host_end:
            max_host_end = host_end
        buf_list.append(buf_idx)
        dev_list.append(dev_off)
        host_list.append(host_off)
        size_list.append(num_bytes)

    if any(end >= (1 << 64) for end in max_dev_end_map.values()):
        raise IndexError("cache transfer range lies outside its device buffer")
    if max_host_end >= (1 << 64):
        raise IndexError("cache transfer range lies outside Host buffer")
    buf_ids = np.array(buf_list, dtype=np.int64)
    dev_offsets = np.array(dev_list, dtype=np.uint64)
    host_offsets = np.array(host_list, dtype=np.uint64)
    sizes = np.array(size_list, dtype=np.uint64)
    return _BlockRangeColumns(
        buf_ids=buf_ids,
        dev_offsets=dev_offsets,
        host_offsets=host_offsets,
        sizes=sizes,
        max_dev_end_by_buf=tuple(sorted(max_dev_end_map.items())),
        max_host_end=max_host_end,
        single_buf_idx=first_buf if all_same_buf else None,
    )


def _validate_ranges(
    device_buffers: Sequence[torch.Tensor],
    host_buffer: torch.Tensor,
    ranges: Sequence[tuple[int, int, int, int]] | _BlockRangeColumns,
) -> _BlockRangeColumns:
    """Validate buffers and byte ranges, returning normalized ``_BlockRangeColumns``.

    For ``_BlockRangeColumns`` produced by ``_make_block_ranges``, checking only
    ``max_dev_end_by_buf`` and ``max_host_end`` is exact because
    ``build_host_transfer_geometry`` enforces ``device_block_stride_bytes > 0``
    and ``packing * host_cache_block_bytes <= host_lcm_block_bytes``, making
    both device and host offsets monotonically non-decreasing in block ID.
    """
    if (
        host_buffer.device.type != "cpu"
        or host_buffer.dtype != torch.uint8
        or not host_buffer.is_contiguous()
        or not host_buffer.is_pinned()
    ):
        raise ValueError("host_buffer must be contiguous pinned CPU uint8")
    for buffer in device_buffers:
        if buffer.device.type == "cpu" or not buffer.is_contiguous():
            raise ValueError("device cache buffers must be contiguous device tensors")
    devices = {buffer.device for buffer in device_buffers}
    if len(devices) > 1:
        raise ValueError("device cache buffers must be on one device")
    columns = (
        ranges
        if isinstance(ranges, _BlockRangeColumns)
        else _range_columns_from_tuples(ranges, num_device_buffers=len(device_buffers))
    )
    num_device_buffers = len(device_buffers)
    for device_buffer_index, max_device_end in columns.max_dev_end_by_buf:
        if not 0 <= device_buffer_index < num_device_buffers:
            raise IndexError(f"unknown device buffer {device_buffer_index}")
        device_bytes = (
            device_buffers[device_buffer_index].numel()
            * device_buffers[device_buffer_index].element_size()
        )
        if max_device_end > device_bytes:
            raise IndexError("cache transfer range lies outside its device buffer")
    if columns.max_host_end > host_buffer.numel():
        raise IndexError("cache transfer range lies outside Host buffer")
    return columns


def _coalesce_range_columns(
    ranges: _BlockRangeColumns,
) -> _BlockRangeColumns:
    """Merge consecutive columnar ranges contiguous in both Device and Host."""
    buf_ids = ranges.buf_ids
    dev_offsets = ranges.dev_offsets
    host_offsets = ranges.host_offsets
    sizes = ranges.sizes
    n = sizes.size
    if n <= 1:
        return ranges
    if n == 2:
        if (
            (ranges.single_buf_idx is None and buf_ids[0] != buf_ids[1])
            or dev_offsets[0] + sizes[0] != dev_offsets[1]
            or host_offsets[0] + sizes[0] != host_offsets[1]
        ):
            return ranges
        return replace(
            ranges,
            buf_ids=np.array((buf_ids[0],), dtype=np.int64),
            dev_offsets=np.array((dev_offsets[0],), dtype=np.uint64),
            host_offsets=np.array((host_offsets[0],), dtype=np.uint64),
            sizes=np.array((sizes[0] + sizes[1],), dtype=np.uint64),
        )
    is_start = np.empty(n, dtype=np.bool_)
    is_start[0] = True
    breaks = ((dev_offsets[:-1] + sizes[:-1]) != dev_offsets[1:]) | (
        (host_offsets[:-1] + sizes[:-1]) != host_offsets[1:]
    )
    if ranges.single_buf_idx is None:
        breaks |= buf_ids[:-1] != buf_ids[1:]
    is_start[1:] = breaks
    run_starts = np.flatnonzero(is_start)
    if run_starts.size == n:
        return ranges
    return replace(
        ranges,
        buf_ids=np.ascontiguousarray(buf_ids[run_starts]),
        dev_offsets=np.ascontiguousarray(dev_offsets[run_starts]),
        host_offsets=np.ascontiguousarray(host_offsets[run_starts]),
        sizes=np.ascontiguousarray(np.add.reduceat(sizes, run_starts)),
    )


def _transfer_dma(
    direction: Literal["d2h", "h2d"],
    device_buffers: Sequence[torch.Tensor],
    host_buffer: torch.Tensor,
    ranges: Sequence[tuple[int, int, int, int]] | _BlockRangeColumns,
    *,
    stream=None,
) -> None:
    if not ranges:
        return
    columns = (
        ranges
        if isinstance(ranges, _BlockRangeColumns)
        else _range_columns_from_tuples(ranges, num_device_buffers=len(device_buffers))
    )
    if device_buffers and device_buffers[0].device.type == "npu":
        if not host_buffer.is_pinned():
            raise ValueError("host_buffer must be pinned CPU memory for NPU ACL memcpy")
        from tokenspeed_kernel.thirdparty.ascend.memcpy import (
            ascend_memcpy_batch_async,
        )

        # Ascend host buffers are single contiguous allocations, so merging
        # adjacent same-buffer runs safely reduces aclrtMemcpyBatchAsync descriptors.
        coalesced = _coalesce_range_columns(columns)
        host_base = np.uint64(int(host_buffer.data_ptr()))
        if coalesced.single_buf_idx is not None:
            dev_addrs = coalesced.dev_offsets + np.uint64(
                int(device_buffers[coalesced.single_buf_idx].data_ptr())
            )
        else:
            dev_bases_arr = np.array(
                [int(buffer.data_ptr()) for buffer in device_buffers],
                dtype=np.uint64,
            )
            dev_addrs = dev_bases_arr[coalesced.buf_ids] + coalesced.dev_offsets
        host_addrs = coalesced.host_offsets + host_base
        if direction == "d2h":
            dst_addrs, src_addrs = host_addrs, dev_addrs
        else:
            dst_addrs, src_addrs = dev_addrs, host_addrs
        device_id, stream_ptr = _ascend_stream_and_device(
            device_buffers[0].device, stream
        )
        ascend_memcpy_batch_async(
            dst_addrs=dst_addrs,
            src_addrs=src_addrs,
            sizes=coalesced.sizes,
            direction=direction,
            device_id=device_id,
            stream_ptr=stream_ptr,
        )
        return

    # Keep per-field DMA ranges uncoalesced on non-NPU backends (e.g. CUDA
    # chunked host registration where DMA must not span separate registrations).
    byte_buffers = tuple(
        buffer.view(torch.uint8).reshape(-1) for buffer in device_buffers
    )
    for device_buffer_index, device_offset, host_offset, num_bytes in columns:
        device_slice = byte_buffers[device_buffer_index][
            device_offset : device_offset + num_bytes
        ]
        host_slice = host_buffer[host_offset : host_offset + num_bytes]
        destination, source = (
            (host_slice, device_slice)
            if direction == "d2h"
            else (device_slice, host_slice)
        )
        destination.copy_(source, non_blocking=True)


def _transfer_cache_ranges(
    direction: Literal["d2h", "h2d"],
    device_buffers: Sequence[torch.Tensor],
    host_buffer: torch.Tensor,
    ranges: Sequence[tuple[int, int, int, int]] | _BlockRangeColumns,
    stream,
) -> None:
    """Copy byte ranges with asynchronous DMA.

    Args:
        direction: ``"d2h"`` for snapshot/store or ``"h2d"`` for load/recover.
        device_buffers: Device tensors referenced by range buffer indices.
        host_buffer: Contiguous pinned uint8 Host allocation.
        ranges: ``(device_buffer_index, device_offset, host_offset, num_bytes)``
            rows or ``_BlockRangeColumns`` from ``_make_block_ranges``.
        stream: Device stream that orders the asynchronous copies.

    Returns:
        None. Completion is observed by recording an event on ``stream``.
    """

    if direction not in ("d2h", "h2d"):
        raise ValueError(f"unknown cache transfer direction {direction!r}")
    columns = _validate_ranges(device_buffers, host_buffer, ranges)
    if not columns:
        return
    device_module = torch.get_device_module(device_buffers[0].device)
    with device_module.stream(stream) if stream is not None else nullcontext():
        _transfer_dma(direction, device_buffers, host_buffer, columns, stream=stream)


def wait_layer_ready(flags: torch.Tensor, layer_index: int) -> None:
    """Wait on the current stream until layer ``layer_index`` is released.

    NVIDIA-only: the waiter uses ``ld.acquire.gpu``. Other vendors wait on
    recorded CUDA/HIP events instead.

    Args:
        flags: Device int32 per-layer completion flags.
        layer_index: Consumer-local layer to wait for.
    """

    if not layer_ready_ptx_supported():
        raise RuntimeError("wait_layer_ready requires NVIDIA PTX")
    _wait_layer_ready_triton(flags, layer_index)
