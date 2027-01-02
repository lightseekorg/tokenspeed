# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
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

"""Triton implementation of KVStore transfer kernels."""

from __future__ import annotations

import functools
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel._triton import cached_launch, tl, triton
from tokenspeed_kernel.ops.kvcache import valid_fp4_kv_layout
from tokenspeed_kernel.ops.kvcache._triton.kv4 import _round_kv4
from tokenspeed_kernel.ops.kvcache.index_k_scale import (
    index_k_scale_dtype,
    index_k_scale_ue8m0,
    index_k_scale_word,
)
from tokenspeed_kernel.ops.quantization._triton_mxfp4 import (
    _e2m1_encode,
    _mxfp4_index_rows,
    _ue8m0_word,
)
from tokenspeed_kernel.platform import (
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

if TYPE_CHECKING:
    import numpy as np
    from tokenspeed_kernel.ops.kvcache.kv4 import KV4Codebook

_PER_LAYER_GRID_CAP = int(os.environ.get("TOKENSPEED_KV_GRID_CAP", "64"))
_ALL_LAYER_GRID_CAP = int(os.environ.get("TOKENSPEED_KV_ALL_LAYER_GRID_CAP", "32"))
_HOST_CACHE_GRID_CAP = int(os.environ.get("TOKENSPEED_HOST_CACHE_GRID_CAP", "64"))
_NPU_HOST_CACHE_GRID_CAP = int(
    os.environ.get("TOKENSPEED_NPU_HOST_CACHE_GRID_CAP", "32")
)
HOST_CACHE_TRANSFER_CHUNK_BYTES = 4096
STAGED_TRANSFER_WORD_CHUNK_BYTES = 16384
STAGED_TRANSFER_BYTE_CHUNK_BYTES = 4096


logger = logging.getLogger(__name__)

_is_nvidia = current_platform().is_nvidia
_is_npu = current_platform().is_npu


def _use_pdl(enable_pdl: bool | None) -> bool:
    return bool((pdl_enabled() if enable_pdl is None else enable_pdl) and _is_nvidia)


@functools.lru_cache(maxsize=16)
def _npu_vector_core_count(device_index: int) -> int:
    return int(torch.npu.get_device_properties(device_index).vector_core_num)


__all__ = [
    "HOST_CACHE_TRANSFER_CHUNK_BYTES",
    "LatentPlanes",
    "compact_window_rows",
    "copy_page_fields",
    "copy_state_rows",
    "copy_state_rows_compact",
    "dequant_gather_kv_mxfp8",
    "fused_fp8_set_kv_buffer",
    "get_mla_kv_buffer_triton",
    "index_k_block_split_scatter",
    "mla_latent_norm_rope_scatter",
    "quantize_mxfp8_rows",
    "quantize_store_kv_fp4",
    "quantize_store_kv_mxfp8",
    "set_mla_kv_buffer_triton",
    "state_verify_commit_rows",
    "store_kv_cache",
    "store_sf_interleaved",
    "store_state_rows",
    "stage_cache_blocks",
    "transfer_cache_blocks",
    "wait_layer_ready",
    "transfer_kv_all_layer",
    "transfer_kv_all_layer_mla",
    "transfer_kv_per_layer",
    "transfer_kv_per_layer_mla",
    "zero_byte_ranges",
    "zero_page_fields",
]


# -----------------------------------------------------------------------------
# Compact Host Cache Transfer
# -----------------------------------------------------------------------------


@triton.jit
def _copy_geometry_slice(
    buffer_addresses_ptr,
    geometry_ptr,
    block_pairs_ptr,
    group_offsets_ptr,
    geometry_offset,
    num_geometry_rows,
    host_lcm_block_bytes,
    pid,
    nprogs,
    NUM_DEVICE_BUFFERS: tl.constexpr,
    DIRECTION: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    host_address = tl.load(buffer_addresses_ptr + NUM_DEVICE_BUFFERS)
    for row_delta in tl.range(0, num_geometry_rows):
        row_offset = (geometry_offset + row_delta) * 8
        group_index = tl.load(geometry_ptr + row_offset)
        device_buffer_index = tl.load(geometry_ptr + row_offset + 1)
        device_zero = tl.load(geometry_ptr + row_offset + 2)
        device_stride = tl.load(geometry_ptr + row_offset + 3)
        host_block_bytes = tl.load(geometry_ptr + row_offset + 4)
        host_field_offset = tl.load(geometry_ptr + row_offset + 5)
        packing = tl.load(geometry_ptr + row_offset + 6)
        payload_bytes = tl.load(geometry_ptr + row_offset + 7)

        group_start = tl.load(group_offsets_ptr + group_index)
        group_end = tl.load(group_offsets_ptr + group_index + 1)
        num_chunks = (payload_bytes + BLOCK_SIZE - 1) // BLOCK_SIZE
        group_work_items = (group_end - group_start) * num_chunks
        device_address = tl.load(buffer_addresses_ptr + device_buffer_index)

        for work_id in tl.range(pid, group_work_items, nprogs):
            pair_index = group_start + work_id // num_chunks
            chunk_index = work_id % num_chunks
            device_block_id = tl.load(block_pairs_ptr + pair_index * 2)
            host_block_id = tl.load(block_pairs_ptr + pair_index * 2 + 1)
            host_zero_based = host_block_id - 1
            host_parent = host_zero_based // packing
            host_child = host_zero_based % packing
            device_offset = device_zero + device_block_id * device_stride
            host_offset = (
                host_parent * host_lcm_block_bytes
                + host_child * host_block_bytes
                + host_field_offset
            )
            device_base = device_address + device_offset
            host_base = host_address + host_offset
            if ((device_base | host_base | payload_bytes) & 15) == 0:
                # All addresses and the masked final group are 16-byte aligned.
                # Word accesses avoid one memory instruction for every byte.
                word_offsets = chunk_index * (BLOCK_SIZE // 4) + tl.arange(
                    0, BLOCK_SIZE // 4
                )
                word_count = tl.multiple_of(payload_bytes // 4, 4)
                word_mask = word_offsets < word_count
                device_words = tl.cast(
                    tl.multiple_of(device_base, 16), tl.pointer_type(tl.uint32)
                )
                host_words = tl.cast(
                    tl.multiple_of(host_base, 16), tl.pointer_type(tl.uint32)
                )
                if DIRECTION == 0:
                    word_values = tl.load(
                        device_words + word_offsets,
                        mask=word_mask,
                        cache_modifier=".cg",
                    )
                    tl.store(
                        host_words + word_offsets,
                        word_values,
                        mask=word_mask,
                        cache_modifier=".cs",
                    )
                else:
                    word_values = tl.load(
                        host_words + word_offsets, mask=word_mask, cache_modifier=".cg"
                    )
                    tl.store(device_words + word_offsets, word_values, mask=word_mask)
            else:
                byte_offsets = chunk_index * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                byte_mask = byte_offsets < payload_bytes
                device_bytes = tl.cast(device_base, tl.pointer_type(tl.uint8))
                host_bytes = tl.cast(host_base, tl.pointer_type(tl.uint8))
                if DIRECTION == 0:
                    byte_values = tl.load(
                        device_bytes + byte_offsets,
                        mask=byte_mask,
                        cache_modifier=".cg",
                    )
                    tl.store(
                        host_bytes + byte_offsets,
                        byte_values,
                        mask=byte_mask,
                        cache_modifier=".cs",
                    )
                else:
                    byte_values = tl.load(
                        host_bytes + byte_offsets, mask=byte_mask, cache_modifier=".cg"
                    )
                    tl.store(device_bytes + byte_offsets, byte_values, mask=byte_mask)


@triton.jit
def _gpu_acq_rel_fence(dummy_ptr):
    tl.inline_asm_elementwise(
        "fence.acq_rel.gpu; mov.s32 $0, 0;",
        "=r,l",
        [dummy_ptr],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _arrive_and_signal_layer(count_ptr, flag_ptr, last_cta_index):
    tl.inline_asm_elementwise(
        """
        {
            .reg .pred %pleader;
            .reg .pred %plast;
            .reg .b32 %tidx;
            .reg .s32 %old;
            mov.u32 %tidx, %tid.x;
            setp.eq.u32 %pleader, %tidx, 0;
            mov.s32 %old, -1;
            @%pleader atom.acq_rel.gpu.global.add.s32 %old, [$1], 1;
            setp.eq.s32 %plast, %old, $3;
            and.pred %plast, %plast, %pleader;
            @%plast st.release.gpu.global.s32 [$2], 1;
            mov.s32 $0, 0;
        }
        """,
        "=r,l,l,r",
        [count_ptr, flag_ptr, last_cta_index],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _signal_layer_ready(count_ptr, flag_ptr, nprogs):
    tl.debug_barrier()
    _gpu_acq_rel_fence(count_ptr)
    _arrive_and_signal_layer(count_ptr, flag_ptr, nprogs - 1)


# A transfer's geometry rows and their offset follow the cache group it copies,
# so they change between transfers: specializing on them (value 1, a multiple
# of 16) would compile again mid-serve.
@triton.jit(do_not_specialize=["num_geometry_rows", "geometry_offset"])
def _transfer_cache_blocks_kernel(
    buffer_addresses_ptr,
    geometry_ptr,
    block_pairs_ptr,
    group_offsets_ptr,
    num_geometry_rows,
    geometry_offset,
    host_lcm_block_bytes,
    layer_slices_ptr,
    layer_ready_flags_ptr,
    layer_cta_counts_ptr,
    num_layers,
    NUM_DEVICE_BUFFERS: tl.constexpr,
    DIRECTION: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SIGNAL_LAYERS: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    if SIGNAL_LAYERS:
        for layer_index in tl.range(0, num_layers):
            slice_offset = tl.load(layer_slices_ptr + layer_index * 2)
            slice_rows = tl.load(layer_slices_ptr + layer_index * 2 + 1)
            _copy_geometry_slice(
                buffer_addresses_ptr,
                geometry_ptr,
                block_pairs_ptr,
                group_offsets_ptr,
                slice_offset,
                slice_rows,
                host_lcm_block_bytes,
                pid,
                nprogs,
                NUM_DEVICE_BUFFERS,
                DIRECTION,
                BLOCK_SIZE,
            )
            _signal_layer_ready(
                layer_cta_counts_ptr + layer_index,
                layer_ready_flags_ptr + layer_index,
                nprogs,
            )
        return
    _copy_geometry_slice(
        buffer_addresses_ptr,
        geometry_ptr,
        block_pairs_ptr,
        group_offsets_ptr,
        geometry_offset,
        num_geometry_rows,
        host_lcm_block_bytes,
        pid,
        nprogs,
        NUM_DEVICE_BUFFERS,
        DIRECTION,
        BLOCK_SIZE,
    )


@triton.jit
def _ld_acquire_i32(ptr):
    return tl.inline_asm_elementwise(
        "ld.acquire.gpu.global.s32 $0, [$1];",
        "=r,l",
        [ptr],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


# Layer index changes across every consumer layer; specializing on it
# compiles one spin kernel per layer during serving.
@triton.jit(do_not_specialize=["layer_index"])
def _wait_layer_ready_kernel(flag_ptr, layer_index):
    pending = _ld_acquire_i32(flag_ptr + layer_index)
    while pending == 0:
        pending = _ld_acquire_i32(flag_ptr + layer_index)


def wait_layer_ready(flags: torch.Tensor, layer_index: int) -> None:
    """Spin on the current stream until ``flags[layer_index]`` is released.

    Args:
        flags: Device int32 per-layer completion flags.
        layer_index: Consumer-local layer to wait for.
    """

    if flags.dtype != torch.int32 or flags.ndim != 1:
        raise ValueError("flags must be a 1-D int32 tensor")
    if not 0 <= int(layer_index) < flags.numel():
        raise IndexError(f"layer_index {layer_index} outside [0, {flags.numel()})")
    _wait_layer_ready_kernel[(1,)](flags, int(layer_index), num_warps=1)


def transfer_cache_blocks(
    address_table: torch.Tensor,
    geometry_table: torch.Tensor,
    block_pairs: torch.Tensor,
    group_offsets: torch.Tensor,
    direction: int,
    *,
    geometry_offset: int,
    num_geometry_rows: int,
    host_lcm_block_bytes: int,
    work_items: int,
    num_device_buffers: int,
    grid_cap: int | None,
    layer_ready_flags: torch.Tensor | None,
    layer_slices: torch.Tensor | None,
    layer_cta_counts: torch.Tensor | None,
) -> None:
    """Copy compact Host blocks using prepared static and dynamic metadata.

    Args:
        address_table: Device pointers followed by the mapped Host pointer.
        geometry_table: Static int64 field rows.
        block_pairs: Dynamic int64 ``(device_block_id, host_block_id)`` rows.
        group_offsets: Valid group bucket offsets, with ``num_groups + 1`` entries.
        direction: ``0`` for Device-to-Host and ``1`` for Host-to-Device.
        geometry_offset: First static field row for this layer.
        num_geometry_rows: Number of field rows for this layer.
        host_lcm_block_bytes: Byte stride between compact Host LCM blocks.
        work_items: Largest block/chunk work count among this layer's fields.
        num_device_buffers: Count of Device pointers in ``address_table``.
        grid_cap: Max CTAs. Defaults to ``TOKENSPEED_HOST_CACHE_GRID_CAP``.
        layer_ready_flags: Optional per-layer completion flags. When set, one
            grid copies every ``layer_slices`` row and release-stores each flag.
        layer_slices: Device ``(offset, num_rows)`` table matching ``flags``.
        layer_cta_counts: Device arrival counters, one int32 per layer.

    Returns:
        None; copies are enqueued on the current device stream.
    """

    if direction not in (0, 1):
        raise ValueError("direction must be 0 (D2H) or 1 (H2D)")
    signal_layers = layer_ready_flags is not None
    if signal_layers:
        if layer_slices is None or layer_cta_counts is None:
            raise ValueError("layered transfer requires layer slices and CTA counts")
        if layer_ready_flags.dtype != torch.int32 or layer_ready_flags.ndim != 1:
            raise ValueError("layer_ready_flags must be a 1-D int32 tensor")
        if layer_slices.ndim != 2 or layer_slices.shape[1] != 2:
            raise ValueError("layer_slices must have shape (num_layers, 2)")
        if layer_cta_counts.dtype != torch.int32 or layer_cta_counts.ndim != 1:
            raise ValueError("layer_cta_counts must be a 1-D int32 tensor")
        if (
            layer_ready_flags.numel() != layer_slices.shape[0]
            or layer_cta_counts.numel() != layer_slices.shape[0]
        ):
            raise ValueError("layer ready tables must cover the same layers")
    elif work_items <= 0 or num_geometry_rows <= 0:
        return
    cap = _HOST_CACHE_GRID_CAP if grid_cap is None else int(grid_cap)
    if cap <= 0:
        raise ValueError("grid_cap must be positive")
    grid = (max(1, min(cap, work_items if work_items > 0 else 1)),)
    unused = geometry_table
    _transfer_cache_blocks_kernel[grid](
        address_table,
        geometry_table,
        block_pairs,
        group_offsets,
        num_geometry_rows,
        geometry_offset,
        host_lcm_block_bytes,
        layer_slices if signal_layers else unused,
        layer_ready_flags if signal_layers else unused,
        layer_cta_counts if signal_layers else unused,
        int(layer_slices.shape[0]) if signal_layers else 0,
        NUM_DEVICE_BUFFERS=num_device_buffers,
        DIRECTION=direction,
        BLOCK_SIZE=HOST_CACHE_TRANSFER_CHUNK_BYTES,
        SIGNAL_LAYERS=signal_layers,
        num_warps=8,
    )


@triton.jit(
    do_not_specialize=[
        "geometry_offset",
        "num_geometry_rows",
        "target_group",
        "chunk_start",
        "chunk_blocks",
        "span_base",
        "staged_block_bytes",
    ]
)
def _staged_copy_geometry_slice_kernel(
    device_addresses_ptr,
    geometry_ptr,
    block_pairs_ptr,
    staging_ptr,
    geometry_offset,
    num_geometry_rows,
    target_group,
    chunk_start,
    chunk_blocks,
    span_base,
    staged_block_bytes,
    DIRECTION: tl.constexpr,
    USE_WORDS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Gather or scatter one group's chunk between Device pools and HBM staging."""
    pid = tl.program_id(0).to(tl.int64)
    nprogs = tl.num_programs(0).to(tl.int64)
    target_group_i64 = target_group.to(tl.int64)
    chunk_start_i64 = chunk_start.to(tl.int64)
    chunk_blocks_i64 = chunk_blocks.to(tl.int64)
    span_base_i64 = span_base.to(tl.int64)
    staged_block_bytes_i64 = staged_block_bytes.to(tl.int64)
    block_size_i64 = tl.full((), BLOCK_SIZE, tl.int64)
    word_block_i64 = tl.full((), BLOCK_SIZE // 4, tl.int64)

    for row_delta in tl.range(0, num_geometry_rows):
        row_offset = (geometry_offset.to(tl.int64) + row_delta.to(tl.int64)) * 8
        group_index = tl.load(geometry_ptr + row_offset)
        if group_index == target_group_i64:
            device_buffer_index = tl.load(geometry_ptr + row_offset + 1)
            device_zero = tl.load(geometry_ptr + row_offset + 2)
            device_stride = tl.load(geometry_ptr + row_offset + 3)
            host_field_offset = tl.load(geometry_ptr + row_offset + 5)
            payload_bytes = tl.load(geometry_ptr + row_offset + 7)

            num_chunks = (payload_bytes + block_size_i64 - 1) // block_size_i64
            group_work_items = chunk_blocks_i64 * num_chunks
            device_address = tl.load(device_addresses_ptr + device_buffer_index)
            field_staging_offset = host_field_offset - span_base_i64

            if USE_WORDS:
                word_lane = tl.arange(0, BLOCK_SIZE // 4)
                word_count = payload_bytes // 4
                device_words = tl.cast(device_address, tl.pointer_type(tl.int32))
                for work_id in tl.range(pid, group_work_items, nprogs):
                    local_block = work_id // num_chunks
                    chunk_index = work_id % num_chunks
                    pair_index = chunk_start_i64 + local_block
                    device_block_id = tl.load(block_pairs_ptr + pair_index * 2)
                    chunk_word_offset = chunk_index * word_block_i64
                    device_word_base = (
                        device_zero + device_block_id * device_stride
                    ) // 4 + chunk_word_offset
                    staging_word_base = (
                        local_block * staged_block_bytes_i64 + field_staging_offset
                    ) // 4 + chunk_word_offset
                    tile_words = tl.minimum(
                        word_count - chunk_word_offset, word_block_i64
                    ).to(tl.int32)
                    word_mask = word_lane < tile_words
                    if DIRECTION == 0:
                        values = tl.load(
                            device_words + device_word_base + word_lane,
                            mask=word_mask,
                        )
                        tl.store(
                            staging_ptr + staging_word_base + word_lane,
                            values,
                            mask=word_mask,
                        )
                    else:
                        values = tl.load(
                            staging_ptr + staging_word_base + word_lane,
                            mask=word_mask,
                        )
                        tl.store(
                            device_words + device_word_base + word_lane,
                            values,
                            mask=word_mask,
                        )
            else:
                byte_lane = tl.arange(0, BLOCK_SIZE)
                device_bytes = tl.cast(device_address, tl.pointer_type(tl.uint8))
                for work_id in tl.range(pid, group_work_items, nprogs):
                    local_block = work_id // num_chunks
                    chunk_index = work_id % num_chunks
                    pair_index = chunk_start_i64 + local_block
                    device_block_id = tl.load(block_pairs_ptr + pair_index * 2)
                    chunk_byte_offset = chunk_index * block_size_i64
                    device_byte_base = (
                        device_zero
                        + device_block_id * device_stride
                        + chunk_byte_offset
                    )
                    staging_byte_base = (
                        local_block * staged_block_bytes_i64
                        + field_staging_offset
                        + chunk_byte_offset
                    )
                    tile_bytes = tl.minimum(
                        payload_bytes - chunk_byte_offset, block_size_i64
                    ).to(tl.int32)
                    byte_mask = byte_lane < tile_bytes
                    if DIRECTION == 0:
                        values = tl.load(
                            device_bytes + device_byte_base + byte_lane,
                            mask=byte_mask,
                        )
                        tl.store(
                            staging_ptr + staging_byte_base + byte_lane,
                            values,
                            mask=byte_mask,
                        )
                    else:
                        values = tl.load(
                            staging_ptr + staging_byte_base + byte_lane,
                            mask=byte_mask,
                        )
                        tl.store(
                            device_bytes + device_byte_base + byte_lane,
                            values,
                            mask=byte_mask,
                        )


def stage_cache_blocks(
    device_address_table: torch.Tensor,
    geometry_table: torch.Tensor,
    block_pairs: torch.Tensor,
    staging_buffer: torch.Tensor,
    direction: int,
    *,
    geometry_offset: int,
    num_geometry_rows: int,
    target_group: int,
    chunk_start: int,
    chunk_blocks: int,
    span_base: int,
    staged_block_bytes: int,
    work_items: int,
    use_words: bool,
    grid_cap: int | None,
) -> None:
    """Gather or scatter one group's chunk into a contiguous HBM staging buffer.

    Args:
        device_address_table: Device uint64 base pointers of the cache buffers.
        geometry_table: Static int64 field rows bound on the execution device.
        block_pairs: Dynamic int64 ``(device_block_id, host_block_id)`` rows.
        staging_buffer: Contiguous uint8 Device staging buffer (4-byte aligned
            base when ``use_words=True``) holding
            ``chunk_blocks * staged_block_bytes`` bytes.
        direction: ``0`` to gather Device -> Staging (D2H) or ``1`` to scatter
            Staging -> Device (H2D).
        geometry_offset: First static field row in the requested geometry slice.
        num_geometry_rows: Number of static field rows in the slice.
        target_group: Cache group index copied by this launch.
        chunk_start: Starting row index in ``block_pairs`` for this chunk.
        chunk_blocks: Number of blocks in this chunk.
        span_base: Minimum ``host_field_offset`` among ``target_group``'s rows
            in the slice.
        staged_block_bytes: Packed byte stride between consecutive blocks inside
            ``staging_buffer``.
        work_items: Maximum ``chunk_blocks * num_chunks`` across fields of
            ``target_group`` in the slice.
        use_words: Whether all field addresses, offsets, strides, and payload
            lengths in this launch are 4-byte aligned. Selects the 16 KiB
            ``int32`` fast path instead of the 4 KiB ``uint8`` fallback.
        grid_cap: Max Triton programs, or None to use
            ``TOKENSPEED_NPU_HOST_CACHE_GRID_CAP``.
    """
    if direction not in (0, 1):
        raise ValueError("direction must be 0 (D2H gather) or 1 (H2D scatter)")
    if chunk_blocks <= 0 or num_geometry_rows <= 0 or work_items <= 0:
        return
    if staging_buffer.dtype != torch.uint8 or not staging_buffer.is_contiguous():
        raise ValueError("staging_buffer must be a contiguous uint8 tensor")
    required_bytes = int(chunk_blocks) * int(staged_block_bytes)
    if staging_buffer.numel() < required_bytes:
        raise ValueError(
            f"staging_buffer holds {staging_buffer.numel()} bytes, "
            f"need at least {required_bytes}"
        )
    cap = _NPU_HOST_CACHE_GRID_CAP if grid_cap is None else int(grid_cap)
    if cap <= 0:
        raise ValueError("grid_cap must be positive")
    if use_words:
        if staging_buffer.data_ptr() % 4 != 0:
            raise ValueError(
                "staging_buffer base address must be 4-byte aligned when use_words=True"
            )
        aligned_len = (staging_buffer.numel() // 4) * 4
        if aligned_len < required_bytes:
            raise ValueError(
                "staging_buffer must hold aligned 4-byte words for required_bytes"
            )
        staging_view = staging_buffer[:aligned_len].view(torch.int32)
        block_size = STAGED_TRANSFER_WORD_CHUNK_BYTES
    else:
        staging_view = staging_buffer
        block_size = STAGED_TRANSFER_BYTE_CHUNK_BYTES
    grid = (max(1, min(cap, int(work_items))),)
    _staged_copy_geometry_slice_kernel[grid](
        device_address_table,
        geometry_table,
        block_pairs,
        staging_view,
        int(geometry_offset),
        int(num_geometry_rows),
        int(target_group),
        int(chunk_start),
        int(chunk_blocks),
        int(span_base),
        int(staged_block_bytes),
        DIRECTION=direction,
        USE_WORDS=bool(use_words),
        BLOCK_SIZE=block_size,
    )


# -----------------------------------------------------------------------------
# Cache Page Initialization
# -----------------------------------------------------------------------------


@triton.jit
def _zero_byte_ranges_kernel(
    backing_ptr,
    ranges_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    range_id = tl.program_id(0)
    range_offset = tl.load(ranges_ptr + range_id * 2)
    range_size = tl.load(ranges_ptr + range_id * 2 + 1)
    for start in range(
        tl.program_id(1) * BLOCK_SIZE, range_size, tl.num_programs(1) * BLOCK_SIZE
    ):
        byte_offsets = start + tl.arange(0, BLOCK_SIZE)
        tl.store(
            backing_ptr + range_offset + byte_offsets,
            0,
            mask=byte_offsets < range_size,
        )


def zero_byte_ranges(backing: torch.Tensor, ranges: list[tuple[int, int]]) -> None:
    """Zero selected byte ranges in one contiguous cache allocation.

    Args:
        backing: Contiguous uint8 cache allocation.
        ranges: ``(byte_offset, byte_count)`` rows within ``backing``.
    """
    if not ranges:
        return
    if backing.dtype != torch.uint8 or not backing.is_contiguous():
        raise ValueError("backing must be a contiguous uint8 tensor")
    backing_size = backing.numel()
    if any(
        offset < 0 or size <= 0 or offset + size > backing_size
        for offset, size in ranges
    ):
        raise ValueError("ranges must be non-empty and lie within backing")

    range_table = (
        torch.tensor(ranges, dtype=torch.int64)
        .pin_memory()
        .to(backing.device, non_blocking=True)
    )

    block_size = 1024
    max_size = max(size for _, size in ranges)

    # A short range must not launch one CTA for every tile of the largest
    # state field. Bound the rectangle and let each CTA stride its own range.
    # Few large ranges still need enough CTAs to occupy the device.
    tiles_per_range = max(32, triton.cdiv(1024, len(ranges)))
    grid = (
        len(ranges),
        min(tiles_per_range, triton.cdiv(max_size, block_size)),
    )
    _zero_byte_ranges_kernel[grid](
        backing,
        range_table,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )


@triton.jit(do_not_specialize=["num_fields", "num_ranges"])
def _zero_page_fields_kernel(
    backing_ptr,
    pages_ptr,
    fields_ptr,
    # Runtime: the field count follows the cache group and the page count the
    # batch; neither may specialize the binary.
    num_fields,
    num_ranges,
    BLOCK_SIZE: tl.constexpr,
):
    zeros = tl.zeros((BLOCK_SIZE,), dtype=tl.uint8)
    for entry in range(tl.program_id(0), num_ranges, tl.num_programs(0)):
        page = tl.load(pages_ptr + entry // num_fields).to(tl.int64)
        field = fields_ptr + (entry % num_fields) * 3
        range_offset = tl.load(field) + page * tl.load(field + 1)
        range_size = tl.load(field + 2)
        for start in range(
            tl.program_id(1) * BLOCK_SIZE, range_size, tl.num_programs(1) * BLOCK_SIZE
        ):
            byte_offsets = start + tl.arange(0, BLOCK_SIZE)
            tl.store(
                backing_ptr + range_offset + byte_offsets,
                zeros,
                mask=byte_offsets < range_size,
            )


def zero_page_fields(
    backing: torch.Tensor,
    pages: torch.Tensor,
    fields: torch.Tensor,
    *,
    max_field_bytes: int,
) -> None:
    """Zero every field payload of the given pages of one cache group.

    The page x field expansion happens on the device: the host ships only the
    page ids, and the group's field table is fixed once the memory plan is.
    The expanded ranges are trusted: checking them against ``backing`` would
    need the largest page id on the host, so the caller must guarantee that
    every ``offset + page * stride + size`` lies within ``backing`` (the cache
    arena asserts this once per field when it builds the table).

    Args:
        backing: Contiguous uint8 cache allocation.
        pages: Device int32/int64 page ids within the group, ``[num_pages]``.
        fields: Device int64 ``[num_fields, 3]`` rows of
            ``(byte offset of page 0, page stride bytes, payload bytes)``.
        max_field_bytes: The largest payload in ``fields``; sizes the grid.
    """
    if backing.dtype != torch.uint8 or not backing.is_contiguous():
        raise ValueError("backing must be a contiguous uint8 tensor")
    if pages.dim() != 1 or pages.dtype not in (torch.int32, torch.int64):
        raise ValueError("pages must be a 1-D int32/int64 tensor")
    if fields.dim() != 2 or fields.shape[1] != 3 or fields.dtype != torch.int64:
        raise ValueError("fields must be an int64 [num_fields, 3] tensor")
    if not (pages.is_contiguous() and fields.is_contiguous()):
        raise ValueError("pages and fields must be contiguous")
    # Triton keys the binary on 16-byte pointer alignment; a caller slicing a
    # shared staging buffer must hand over aligned spans.
    if pages.data_ptr() % 16 or fields.data_ptr() % 16:
        raise ValueError("pages and fields must be 16-byte aligned")
    if max_field_bytes <= 0:
        raise ValueError("max_field_bytes must be positive")
    num_ranges = pages.numel() * fields.shape[0]
    if num_ranges == 0:
        return

    if backing.device.type == "npu":
        # Wide 16 KB stores over an AIV-core-bounded grid avoid launching
        # tens of thousands of small blocks on Ascend NPU.
        block_size = 16384
        npu_cores = _npu_vector_core_count(backing.device.index or 0)
        if num_ranges >= npu_cores:
            grid = (npu_cores, 1)
        else:
            tiles = min(
                triton.cdiv(max_field_bytes, block_size),
                max(1, npu_cores // num_ranges),
            )
            grid = (num_ranges, tiles)
    else:
        block_size = 1024
        # Same CTA budget as zero_byte_ranges: bound short ranges, keep a few
        # large ones wide enough to occupy the device.
        tiles_per_range = max(32, triton.cdiv(1024, num_ranges))
        grid = (
            num_ranges,
            min(tiles_per_range, triton.cdiv(max_field_bytes, block_size)),
        )
    _zero_page_fields_kernel[grid](
        backing,
        pages,
        fields,
        fields.shape[0],
        num_ranges,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )


@triton.jit(do_not_specialize=["num_groups", "total_work"])
def _zero_page_groups_kernel(
    arena,
    plan,
    num_groups,
    total_work,
    tile: tl.constexpr,
    vectorize: tl.constexpr,
):
    lane = tl.arange(0, tile)
    if vectorize:
        tile_words: tl.constexpr = tile // 4
        w_lane = tl.arange(0, tile_words)
        arena_i32 = arena.to(tl.pointer_type(tl.int32))
    pid = tl.program_id(0).to(tl.int64)
    # A work item is a tile of one field on one page. Adjacent groups can
    # have different physical page sizes and different numbers of fields.
    for item in range(pid, total_work, tl.num_programs(0)):
        lo = 0
        hi = num_groups
        while lo < hi:
            mid = (lo + hi) // 2
            end = tl.load(plan + mid.to(tl.int64) * 5)
            if item >= end:
                lo = mid + 1
            else:
                hi = mid
        base = lo.to(tl.int64) * 5
        start = tl.load(plan + base - 5, lo > 0, 0)
        page_begin = tl.load(plan + base + 1)
        nf = tl.load(plan + base + 2)
        tiles = tl.load(plan + base + 3)
        fields = tl.cast(tl.load(plan + base + 4), tl.pointer_type(tl.int64))
        local = item - start
        field_entry = local // tiles
        page = tl.load(plan + page_begin + field_entry // nf)
        field = fields + (field_entry % nf) * 3
        offset = tl.load(field) + page * tl.load(field + 1)
        size = tl.load(field + 2)
        tile_byte = (local % tiles) * tile
        if tile_byte < size:
            rem = size - tile_byte
            if vectorize:
                if ((offset | size) & 15) == 0:
                    # 16-byte aligned base and byte count enable 128-bit stores.
                    base_vec = (offset + tile_byte) >> 4
                    dst = arena_i32 + base_vec * 4
                    rem_words = tl.multiple_of(rem >> 2, 4)
                    tl.store(
                        dst + w_lane,
                        tl.zeros((tile_words,), dtype=tl.int32),
                        w_lane < rem_words,
                    )
                else:
                    tl.store(
                        arena + offset + tile_byte + lane,
                        tl.zeros((tile,), dtype=tl.uint8),
                        lane < rem,
                    )
            else:
                tl.store(
                    arena + offset + tile_byte + lane,
                    tl.zeros((tile,), dtype=tl.uint8),
                    lane < rem,
                )


@register_kernel(
    "kvcache",
    "zero_page_groups",
    name="ascend_triton_zero_page_groups",
    solution="triton",
    signatures=format_signatures(("backing",), "dense", {torch.uint8}),
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    priority=Priority.PORTABLE,
)
def ascend_triton_zero_page_groups(backing, groups):
    """Clear the selected physical pages across monolithic arena groups in one launch.

    Each entry is a validated host page-ID array, the arena-owned contiguous
    int64 field descriptors and the largest field payload. A fresh pinned packet
    holds exclusive group work ends and all page IDs for this stream.
    """
    _launch_zero_page_groups(
        backing,
        groups,
        tile=16384,
        programs=_npu_vector_core_count(backing.device.index or 0),
        vectorize=False,
        num_warps=4,
    )


@register_kernel(
    "kvcache",
    "zero_page_groups",
    name="triton_zero_page_groups",
    solution="triton",
    signatures=format_signatures(("backing",), "dense", {torch.uint8}),
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    priority=Priority.PORTABLE,
)
def triton_zero_page_groups(
    backing: torch.Tensor, groups: Sequence[tuple[np.ndarray, torch.Tensor, int]]
) -> None:
    """``ascend_triton_zero_page_groups`` on a GPU: one launch, a grid of a few
    programs per SM."""
    _launch_zero_page_groups(
        backing,
        groups,
        tile=4096,
        programs=8 * current_platform().sm_count,
        vectorize=backing.data_ptr() % 16 == 0,
        num_warps=2,
    )


def _launch_zero_page_groups(
    backing: torch.Tensor,
    groups: Sequence[tuple[np.ndarray, torch.Tensor, int]],
    *,
    tile: int,
    programs: int,
    vectorize: bool,
    num_warps: int,
) -> None:
    """Pack ``groups`` into one pinned descriptor and clear them in one launch.

    Args:
        backing: Contiguous 1-D uint8 KV-cache arena tensor on the target
            device.
        groups: Sequence of ``(page_ids, fields, max_bytes)`` tuples describing
            each group's host page IDs, int64 ``[num_fields, 3]`` descriptors
            ``(base, stride, size)``, and largest field byte size.
        tile: Byte width cleared per work item; must be divisible by 16 when
            ``vectorize`` is True.
        programs: Maximum number of Triton programs to launch.
        vectorize: When True, emit 32-bit vectorized stores for fields whose
            starting offset and byte size are 16-byte aligned. Requires
            ``backing.data_ptr() % 16 == 0``.
        num_warps: Warp count per Triton program.
    """
    if vectorize and (tile % 16 != 0 or backing.data_ptr() % 16 != 0):
        raise ValueError(
            "vectorize requires 16-byte aligned backing and tile divisible by 16"
        )
    n = len(groups)
    if not n:
        return
    page_begin = 5 * n
    host = torch.empty(
        page_begin + sum(ids.size for ids, _, _ in groups),
        dtype=torch.int64,
        device="cpu",
        pin_memory=True,
    )
    descriptor = host.numpy()
    work = 0
    for i, (ids, fields, max_bytes) in enumerate(groups):
        tiles = triton.cdiv(max_bytes, tile)
        work += ids.size * fields.shape[0] * tiles
        descriptor[i * 5 : i * 5 + 5] = (
            work,
            page_begin,
            fields.shape[0],
            tiles,
            fields.data_ptr(),
        )
        descriptor[page_begin : page_begin + ids.size] = ids
        page_begin += ids.size
    device_plan = host.to(backing.device, non_blocking=True)
    if work:
        grid = min(work, programs)
        _zero_page_groups_kernel[(grid,)](
            backing,
            device_plan,
            n,
            work,
            tile,
            vectorize=vectorize,
            num_warps=num_warps,
        )


@triton.jit(do_not_specialize=["num_fields"])
def _copy_page_fields_kernel(
    backing_ptr,
    pairs_ptr,
    fields_ptr,
    # Runtime: the field count follows the cache group and the pair count the
    # batch; neither may specialize the binary.
    num_fields,
    BLOCK_SIZE: tl.constexpr,
):
    entry = tl.program_id(0)
    pair = pairs_ptr + (entry // num_fields) * 2
    source = tl.load(pair).to(tl.int64)
    destination = tl.load(pair + 1).to(tl.int64)
    field = fields_ptr + (entry % num_fields) * 3
    field_offset = tl.load(field)
    page_stride = tl.load(field + 1)
    range_size = tl.load(field + 2)
    source_offset = field_offset + source * page_stride
    destination_offset = field_offset + destination * page_stride
    for start in range(
        tl.program_id(1) * BLOCK_SIZE, range_size, tl.num_programs(1) * BLOCK_SIZE
    ):
        byte_offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = byte_offsets < range_size
        payload = tl.load(backing_ptr + source_offset + byte_offsets, mask=mask)
        tl.store(backing_ptr + destination_offset + byte_offsets, payload, mask=mask)


def copy_page_fields(
    backing: torch.Tensor,
    pairs: torch.Tensor,
    fields: torch.Tensor,
    *,
    max_field_bytes: int,
) -> None:
    """Copy every field payload of one cache group's pages onto other pages.

    The pair x field expansion happens on the device, as in
    :func:`zero_page_fields`: the host ships only the page-id pairs, and the
    group's field table is fixed once the memory plan is. The expanded ranges
    are trusted the same way (the cache arena asserts every field reaches no
    further than ``backing`` when it builds the table). The copies run in
    parallel, so the pairs of one call must name distinct destinations and no
    destination may be another pair's source; the caller checks both.

    Args:
        backing: Contiguous uint8 cache allocation.
        pairs: Device int32/int64 ``[num_pairs, 2]`` rows of
            ``(source page, destination page)`` within the group.
        fields: Device int64 ``[num_fields, 3]`` rows of
            ``(byte offset of page 0, page stride bytes, payload bytes)``.
        max_field_bytes: The largest payload in ``fields``; sizes the grid.
    """
    if backing.dtype != torch.uint8 or not backing.is_contiguous():
        raise ValueError("backing must be a contiguous uint8 tensor")
    if (
        pairs.dim() != 2
        or pairs.shape[1] != 2
        or pairs.dtype
        not in (
            torch.int32,
            torch.int64,
        )
    ):
        raise ValueError("pairs must be an int32/int64 [num_pairs, 2] tensor")
    if fields.dim() != 2 or fields.shape[1] != 3 or fields.dtype != torch.int64:
        raise ValueError("fields must be an int64 [num_fields, 3] tensor")
    if not (pairs.is_contiguous() and fields.is_contiguous()):
        raise ValueError("pairs and fields must be contiguous")
    if pairs.data_ptr() % 16 or fields.data_ptr() % 16:
        raise ValueError("pairs and fields must be 16-byte aligned")
    if max_field_bytes <= 0:
        raise ValueError("max_field_bytes must be positive")
    num_ranges = pairs.shape[0] * fields.shape[0]
    if num_ranges == 0:
        return

    block_size = 1024
    tiles_per_range = max(32, triton.cdiv(1024, num_ranges))
    grid = (
        num_ranges,
        min(tiles_per_range, triton.cdiv(max_field_bytes, block_size)),
    )
    _copy_page_fields_kernel[grid](
        backing,
        pairs,
        fields,
        fields.shape[0],
        BLOCK_SIZE=block_size,
        num_warps=4,
    )


# -----------------------------------------------------------------------------
# Batched state-row copies across per-layer slabs (pointer table)
# -----------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=["rows_per_layer", "work_start", "verify_width"],
    do_not_specialize_on_alignment=["src_rows_ptr", "dst_rows_ptr"],
)
def _copy_state_rows_kernel(
    src_addresses_ptr,
    dst_addresses_ptr,
    src_strides_ptr,
    dst_strides_ptr,
    src_rows_ptr,
    dst_rows_ptr,
    rows_per_layer,
    work_start,
    compact_scratch,
    verify_width,
    ROW_ELEMENTS: tl.constexpr,
    BLOCK_ELEMENTS: tl.constexpr,
    COMPACT_STATE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Copy or reconstruct one state row between two slabs of one layer.

    Full rows use int32 strides. Compact scratch is dense and uses the state
    dtype with per-layer destination strides in elements. A negative source
    row id stores zeros. A negative destination row id skips the store.
    """
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    work_index = tl.program_id(0) + work_start
    chunk_index = tl.program_id(1)
    layer_index = work_index // rows_per_layer

    src_address = tl.load(src_addresses_ptr + layer_index)
    dst_address = tl.load(dst_addresses_ptr + layer_index)
    dst_stride = tl.load(dst_strides_ptr + layer_index)

    src_row = tl.load(src_rows_ptr + work_index).to(tl.int64)
    dst_row = tl.load(dst_rows_ptr + work_index).to(tl.int64)

    offsets = chunk_index * BLOCK_ELEMENTS + tl.arange(0, BLOCK_ELEMENTS)
    mask = offsets < ROW_ELEMENTS
    src_mask = mask & (src_row >= 0)
    if COMPACT_STATE:
        src_ptr = tl.cast(src_address, compact_scratch.dtype)
        dst_ptr = tl.cast(dst_address, compact_scratch.dtype)
        request = src_row // (verify_width + 1)
        accepted = src_row % (verify_width + 1)
        channel = offsets // COMPACT_STATE
        position = accepted + offsets % COMPACT_STATE
        carried_or_input = tl.where(
            position < COMPACT_STATE,
            channel * COMPACT_STATE + position,
            (1 + position - COMPACT_STATE) * ROW_ELEMENTS + channel,
        )
        source_offset = request * (verify_width + 1) * ROW_ELEMENTS + carried_or_input
        src_mask &= dst_row >= 0
    else:
        src_ptr = tl.cast(src_address, tl.pointer_type(tl.int32))
        dst_ptr = tl.cast(dst_address, tl.pointer_type(tl.int32))
        src_stride = tl.load(src_strides_ptr + layer_index)
        source_offset = src_row * src_stride + offsets.to(tl.int64)
    values = tl.load(
        src_ptr + source_offset,
        mask=src_mask,
        other=0,
    )
    tl.store(
        dst_ptr + dst_row * dst_stride + offsets.to(tl.int64),
        values,
        mask=mask & (dst_row >= 0),
    )
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _state_row_copy_geometry(
    src_addresses: torch.Tensor,
    dst_addresses: torch.Tensor,
    src_rows: torch.Tensor,
    dst_rows: torch.Tensor,
    dst_row_strides: torch.Tensor,
) -> tuple[int, int]:
    total = src_rows.numel()
    num_layers = src_addresses.numel()
    if total == 0:
        return total, num_layers
    if num_layers == 0 or total % num_layers:
        raise ValueError("src_rows must hold rows_per_layer ids per layer")
    if src_addresses.dtype != torch.uint64 or dst_addresses.dtype != torch.uint64:
        raise ValueError("slab address tables must have dtype torch.uint64")
    row_id_dtypes = (torch.int32, torch.int64)
    if src_rows.dtype not in row_id_dtypes or dst_rows.dtype not in row_id_dtypes:
        raise ValueError("row id tensors must have dtype torch.int32 or torch.int64")
    if dst_row_strides.dtype != torch.int64 or dst_row_strides.numel() != num_layers:
        raise ValueError("row stride tables must be int64 with one entry per layer")
    if dst_rows.numel() != total or dst_addresses.numel() != num_layers:
        raise ValueError("source/destination table sizes must match")
    return total, num_layers


def copy_state_rows(
    src_addresses: torch.Tensor,
    dst_addresses: torch.Tensor,
    src_rows: torch.Tensor,
    dst_rows: torch.Tensor,
    *,
    row_bytes: int,
    src_row_strides: torch.Tensor,
    dst_row_strides: torch.Tensor,
) -> None:
    """Copy state rows between per-layer slabs with a bounded device grid.

    Replaces per-layer ``dst[dst_rows] = src[src_rows]`` gather/scatter chains
    (e.g. MTP verify-scratch seeding and post-verify state commit) with a
    single kernel across all layers of one uniform row size. Per-layer row
    strides let page-interleaved ``as_strided`` slab views and dense scratch
    tensors participate on either side.

    Args:
        src_addresses: CUDA uint64 ``[num_layers]`` base addresses of the
            source slabs (address of row 0).
        dst_addresses: CUDA uint64 ``[num_layers]`` destination base addresses.
        src_rows: CUDA int32 or int64 ``[num_layers * rows_per_layer]`` source
            row ids, layer-major. A negative id zero-fills its destination row.
        dst_rows: CUDA int32 or int64 tensor, same layout, destination row ids.
            A negative id suppresses that row's store, so a caller holding a
            null cache page id can mask it instead of clamping it onto page 0.
        row_bytes: Byte width of a full state row. Divisible by 4 for full copies.
        src_row_strides: CUDA int64 ``[num_layers]`` row-to-row strides of the
            source slabs in int32 units (``stride_bytes // 4``).
        dst_row_strides: CUDA int64 ``[num_layers]`` destination row strides in
            int32 units.

    Returns:
        None. Rows are copied in place. Ascend uses a conservative cap of
        65535 programs per launch; other devices use one launch.
    """
    total, num_layers = _state_row_copy_geometry(
        src_addresses, dst_addresses, src_rows, dst_rows, dst_row_strides
    )
    if total == 0:
        return
    if (
        src_row_strides is None
        or src_row_strides.dtype != torch.int64
        or src_row_strides.numel() != num_layers
    ):
        raise ValueError("row stride tables must be int64 with one entry per layer")
    if row_bytes <= 0 or row_bytes % 4:
        raise ValueError("row_bytes must be positive and divisible by 4")

    enable_pdl = pdl_enabled()
    row_elements, block_elements = row_bytes // 4, 1024
    chunks = triton.cdiv(row_elements, block_elements)
    # Ascend flattens the logical Triton grid into coreDim. Keep a conservative
    # 65535-program cap and split only grids that exceed it.
    rows_per_launch = (
        min(total, 65535 // chunks) if src_addresses.device.type == "npu" else total
    )
    if rows_per_launch == 0:
        raise ValueError("one state row exceeds the NPU kernel launch grid limit")
    for start in range(0, total, rows_per_launch):
        _copy_state_rows_kernel[(min(total - start, rows_per_launch), chunks)](
            src_addresses,
            dst_addresses,
            src_row_strides,
            dst_row_strides,
            src_rows,
            dst_rows,
            total // num_layers,
            start,
            None,
            0,
            ROW_ELEMENTS=row_elements,
            BLOCK_ELEMENTS=block_elements,
            COMPACT_STATE=0,
            ENABLE_PDL=enable_pdl,
            **({"launch_pdl": True} if enable_pdl else {}),
        )


def copy_state_rows_compact(
    src_addresses: torch.Tensor,
    dst_addresses: torch.Tensor,
    src_rows: torch.Tensor,
    dst_rows: torch.Tensor,
    *,
    row_bytes: int,
    dst_row_strides: torch.Tensor,
    scratch: torch.Tensor,
    verify_width: int,
) -> None:
    """Reconstruct accepted state windows from compact verify scratch.

    Args:
        src_addresses: CUDA uint64 base address of each layer's scratch slab.
        dst_addresses: CUDA uint64 base address of each layer's state slab.
        src_rows: Layer-major int32 or int64 row IDs encoded as
            ``request * (verify_width + 1) + accepted_count``. Negative IDs
            zero-fill the destination.
        dst_rows: Layer-major int32 or int64 destination row IDs. Negative IDs
            skip the write.
        row_bytes: Byte width of one destination state window.
        dst_row_strides: Int64 destination stride per layer in state elements.
        scratch: A dense CUDA scratch slab defining the common
            ``[rows, channels, state]`` geometry and dtype. Each request stores
            its carried window followed by one channel vector per candidate.
        verify_width: Number of candidates per request in the scratch layout.

    Returns:
        None. The reconstructed windows are written in place.
    """
    total, num_layers = _state_row_copy_geometry(
        src_addresses, dst_addresses, src_rows, dst_rows, dst_row_strides
    )
    if total == 0:
        return
    channels, state = scratch.shape[1:]
    row_elements = channels * state
    if row_elements == 0:
        return
    if (
        not scratch.is_cuda
        or not scratch.is_contiguous()
        or verify_width < 0
        or row_bytes != row_elements * scratch.element_size()
    ):
        raise ValueError(
            "compact copies require dense CUDA state scratch and matching row_bytes"
        )
    enable_pdl = pdl_enabled()
    block_elements = 256
    _copy_state_rows_kernel[(total, triton.cdiv(row_elements, block_elements))](
        src_addresses,
        dst_addresses,
        None,
        dst_row_strides,
        src_rows,
        dst_rows,
        total // num_layers,
        0,
        scratch,
        verify_width,
        ROW_ELEMENTS=row_elements,
        BLOCK_ELEMENTS=block_elements,
        COMPACT_STATE=state,
        ENABLE_PDL=enable_pdl,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


# The slab block count changes with the pool size and the destination vector is
# often an offset slice of a larger buffer, so neither may key a new
# specialization.
@cached_launch
@triton.jit(
    do_not_specialize=["num_blocks"],
    do_not_specialize_on_alignment=["blocks"],
)
def _store_state_rows_kernel(
    states,
    slab,
    blocks,
    num_blocks,
    state_width: tl.constexpr,
    state_dim_2: tl.constexpr,
    state_dim_3: tl.constexpr,
    state_stride_0,
    state_stride_1: tl.constexpr,
    state_stride_2: tl.constexpr,
    state_stride_3: tl.constexpr,
    slab_stride_0,
    slab_stride_1: tl.constexpr,
    slab_stride_2: tl.constexpr,
    slab_stride_3: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    feature = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    destination = tl.load(blocks + row).to(tl.int64)
    # Block 0 is the null block, and padding (-1) or ids at or past the slab's
    # block count name no block, so masked lanes of such a row touch no state
    # or slab memory.
    live = (feature < state_width) & (destination > 0) & (destination < num_blocks)
    # int64 element offsets: a slab block id times its stride, or a late row of
    # a wide state, exceeds int32 on large pools.
    dim_1_index = feature // (state_dim_2 * state_dim_3)
    remainder = feature % (state_dim_2 * state_dim_3)
    dim_2_index = remainder // state_dim_3
    dim_3_index = remainder % state_dim_3
    state_offset = (
        row * state_stride_0
        + dim_1_index * state_stride_1
        + dim_2_index * state_stride_2
        + dim_3_index * state_stride_3
    )
    slab_offset = (
        destination * slab_stride_0
        + dim_1_index * slab_stride_1
        + dim_2_index * slab_stride_2
        + dim_3_index * slab_stride_3
    )
    value = tl.load(states + state_offset, mask=live)
    tl.store(slab + slab_offset, value.to(slab.dtype.element_ty), mask=live)


def store_state_rows(
    states: torch.Tensor,
    slab: torch.Tensor,
    blocks: torch.Tensor,
) -> None:
    """Scatter one recurrent state per request into its slab block.

    Args:
        states: ``[rows, *state_shape]`` per-request states; strides are
            honoured, so transposed scan outputs need no copy. Cast to the
            slab's dtype on store.
        slab: ``[blocks, *state_shape]`` recurrent-state slab, updated in
            place; strides are honoured (page-interleaved arena views).
        blocks: ``[rows]`` int32/int64 destination block per request. Only
            blocks in ``(0, slab.shape[0])`` are written; any other id skips
            the row and leaves the slab untouched. Block ``0`` is the null
            block, capacity-shaped prefill metadata pads the request
            dimension with ``-1`` rows whose dummy scan result must reach no
            block, and ids at or past the slab's block count name no block.
    """
    if blocks.numel() == 0:
        return
    if states.ndim != 4 or slab.ndim != 4:
        raise ValueError("recurrent states must be four-dimensional")
    if states.shape[1:] != slab.shape[1:]:
        raise ValueError("state and slab shapes must agree past the row dimension")
    if states.shape[0] != blocks.numel():
        raise ValueError("one destination block per state row is required")
    if blocks.dtype not in (torch.int32, torch.int64) or (
        blocks.numel() > 1 and blocks.stride(0) != 1
    ):
        raise ValueError("blocks must be a unit-stride int32/int64 vector")
    if states.device.type not in ("cuda", "npu"):
        # Widen first: comparing int32 ids against a block count past INT32_MAX
        # would narrow the count and reject valid destinations.
        blocks_i64 = blocks.to(torch.int64)
        live = (blocks_i64 > 0) & (blocks_i64 < slab.shape[0])
        slab.index_copy_(0, blocks_i64[live], states[live].to(slab.dtype))
        return
    state_width = states[0].numel()
    block = 512
    _store_state_rows_kernel[(blocks.numel(), triton.cdiv(state_width, block))](
        states,
        slab,
        blocks,
        slab.shape[0],
        state_width,
        states.shape[2],
        states.shape[3],
        *states.stride(),
        *slab.stride(),
        BLOCK=block,
    )


@triton.jit(
    do_not_specialize=["batch_size"],
    do_not_specialize_on_alignment=[
        "accepted_ptr",
        "pages_ptr",
        "src_rows_ptr",
        "dst_rows_ptr",
    ],
)
def _state_verify_commit_rows_kernel(
    accepted_ptr,
    pages_ptr,
    group_indices_ptr,
    src_rows_ptr,
    dst_rows_ptr,
    batch_size,
    verify_width,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Emit one (source scratch row, destination page row) pair per request.

    ``program_id(0)`` tiles requests and ``program_id(1)`` selects the layer.
    Resolve its group in-kernel so the layer-major outputs need no eager
    index_select, source-row arithmetic or repeat. Non-positive pages become
    destination row -1, which the copy kernel skips.
    """
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    request = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    live = request < batch_size
    layer = tl.program_id(1).to(tl.int64)
    out = layer * batch_size + request
    accepted = tl.load(accepted_ptr + request, mask=live, other=1).to(tl.int64)
    accepted = tl.minimum(tl.maximum(accepted, 1), verify_width)
    tl.store(
        src_rows_ptr + out,
        request * (verify_width + 1) + accepted,
        mask=live,
    )
    group = 0
    if group_indices_ptr is not None:
        group = tl.load(group_indices_ptr + layer).to(tl.int64)
    page = tl.load(
        pages_ptr + group * batch_size + request,
        mask=live,
        other=0,
    ).to(tl.int64)
    tl.store(dst_rows_ptr + out, tl.where(page > 0, page, -1), mask=live)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def state_verify_commit_rows(
    accepted_lengths: torch.Tensor,
    destination_pages: torch.Tensor,
    src_rows: torch.Tensor,
    dst_rows: torch.Tensor,
    *,
    verify_width: int,
    num_layers: int,
    group_indices: torch.Tensor | None,
) -> None:
    """Build batched verify-commit row ids for :func:`copy_state_rows`.

    Sinks the ``arange``/``clamp``/``where`` chain that a post-verify state
    commit otherwise runs eagerly into one launch, and tiles it layer-major so
    a single output pair feeds every layer's copy. Each request owns
    ``verify_width + 1`` verify-scratch rows whose first is the carried state,
    so accepting ``k`` tokens reads row ``request * (verify_width + 1) + k``.
    Cache page id 0 is the null page and is emitted as destination row -1,
    which :func:`copy_state_rows` skips instead of writing page 0.
    All input and output tensors must be contiguous.

    Args:
        accepted_lengths: CUDA ``[batch_size]`` per-request accepted widths.
            Values are clamped to ``[1, verify_width]`` because the first
            verified token is always accepted.
        destination_pages: CUDA int32 or int64 committed page ids, shaped
            ``[batch_size]`` when shared by all layers, or
            ``[num_groups, batch_size]`` when ``group_indices`` is supplied.
            Non-positive ids become destination row ``-1``.
        src_rows: CUDA int32 or int64 ``[num_layers * batch_size]`` output,
            layer-major, holding ``request * (verify_width + 1) + accepted``.
        dst_rows: Same layout, holding the destination page id or ``-1``.
        verify_width: Candidate width per request; the scratch row block is
            ``verify_width + 1`` rows whose first row is the carried state.
        num_layers: Layer repetitions to tile, matching ``copy_state_rows``.
        group_indices: CUDA int32 or int64 ``[num_layers]`` mapping each layer
            to a valid row of ``destination_pages``. Pass None explicitly
            when all layers share the same one-dimensional page vector.

    Returns:
        None. Both output tensors are written in place in one launch.

    Raises:
        ValueError: On a size, dtype or value disagreement.
    """
    batch_size = accepted_lengths.numel()
    if batch_size == 0:
        return
    if verify_width < 1:
        raise ValueError("verify_width must be at least one candidate per request")
    if num_layers < 1:
        raise ValueError("num_layers must be at least one")
    row_id_dtypes = (torch.int32, torch.int64)
    if group_indices is None:
        if destination_pages.ndim != 1 or destination_pages.numel() != batch_size:
            raise ValueError(
                "destination_pages must hold exactly one page id per request"
            )
    else:
        if (
            destination_pages.ndim != 2
            or destination_pages.shape[0] < 1
            or destination_pages.shape[1] != batch_size
        ):
            raise ValueError(
                "grouped destination_pages must have shape [num_groups, batch_size]"
            )
        if (
            group_indices.ndim != 1
            or group_indices.numel() != num_layers
            or group_indices.dtype not in row_id_dtypes
            or not group_indices.is_contiguous()
        ):
            raise ValueError(
                "group_indices must hold one int32 or int64 id per layer contiguously"
            )
    total = num_layers * batch_size
    if src_rows.numel() != total or dst_rows.numel() != total:
        raise ValueError("row id outputs must hold num_layers * batch_size entries")
    if any(
        t.dtype not in row_id_dtypes
        for t in (accepted_lengths, destination_pages, src_rows, dst_rows)
    ):
        raise ValueError("row id tensors must have dtype torch.int32 or torch.int64")
    if accepted_lengths.ndim != 1:
        raise ValueError("accepted_lengths must be one-dimensional")
    if any(not t.is_contiguous() for t in (accepted_lengths, destination_pages)):
        raise ValueError("accepted_lengths and destination_pages must be contiguous")
    if any(t.ndim != 1 or not t.is_contiguous() for t in (src_rows, dst_rows)):
        raise ValueError("row id outputs must be contiguous one-dimensional tensors")

    _state_verify_commit_rows_kernel[(triton.cdiv(batch_size, 256), num_layers)](
        accepted_lengths,
        destination_pages,
        group_indices,
        src_rows,
        dst_rows,
        batch_size,
        verify_width,
        BLOCK=256,
        ENABLE_PDL=pdl_enabled(),
        **({"launch_pdl": True} if pdl_enabled() else {}),
    )


# -----------------------------------------------------------------------------
# Flat hybrid cache page sanitization
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# MXFP8 Scale-Factor Scatter (interleaved FA4 atom layout)
# -----------------------------------------------------------------------------


@triton.jit
def _sf_interleaved_offset(slot, page_tokens, sf_page_stride):
    """Head-0 offset (u32 words) of ``slot``'s packed-SF word.

    Page-major: page ``slot // page_tokens`` at ``sf_page_stride`` words
    apart; within the page, the slot's 128-row chunk, then the
    BlockScaledBasicChunk position ``(row % 32) * 4 + row // 32``.
    Callers add ``h * chunks_per_page * 128`` for head ``h``.
    """
    page_idx = slot // page_tokens
    page_off = slot % page_tokens
    chunk_idx = page_off // 128
    row = page_off % 128
    interleaved = chunk_idx * 128 + (row % 32) * 4 + (row // 32)
    return page_idx * sf_page_stride + interleaved


@triton.jit
def _mxfp8_quantize_row(x, HEAD_DIM: tl.constexpr):
    """Quantize one [HEAD_DIM] row to MXFP8 (flashinfer bit-parity on finite inputs).

    Per 32-element group: amax -> ``e8m0 = clamp(ceil(log2(amax / 448)),
    -127, 127) + 127`` and ``fp8 = rn(x * 2^-exp)`` (zero groups quantize
    to exponent -127, data 0). Returns ``(q8, packed_sf)``: the fp8-e4m3
    bits as u8 and the HEAD_DIM // 32 e8m0 bytes packed little-endian in
    one u32.
    """
    xf = x.to(tl.float32)
    # Per-32 groups: amax -> e8m0 exponent (flashinfer rounding).
    g = tl.reshape(tl.abs(xf), (HEAD_DIM // 32, 32))
    amax = tl.max(g, axis=1)
    exp = tl.ceil(tl.log2(amax / 448.0))
    exp = tl.clamp(exp, -127.0, 127.0)
    exp = tl.where(amax > 0, exp, -127.0)
    sf_bytes = (exp + 127.0).to(tl.uint32)  # [HEAD_DIM // 32]
    # Quantize: x * 2^-exp, RN to e4m3.
    scale = tl.exp2(-exp)  # [HEAD_DIM // 32]
    q = tl.reshape(tl.reshape(xf, (HEAD_DIM // 32, 32)) * scale[:, None], (HEAD_DIM,))
    q8 = q.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    # Pack the e8m0 bytes little-endian into one u32.
    idx = tl.arange(0, HEAD_DIM // 32)
    packed = tl.sum(sf_bytes << (8 * idx))
    return q8, packed


@triton.jit
def _store_sf_interleaved_kernel(
    sf_in_ptr,
    sf_out_ptr,
    loc_ptr,
    num_tokens,
    nheads: tl.constexpr,
    page_size: tl.constexpr,
    BLOCK_T: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Scatter per-token MXFP8 scale rows into the FA4 interleaved layout.

    Input is viewed as [num_tokens, nheads] of u32 (4 packed e8m0 scales,
    i.e. head_dim 128 at one scale per 32 elements). Output is
    [num_pages, nheads, page_size // 128, 128] of u32: pages hold
    ``page_size // 128`` consecutive 128-row chunks per head (the
    tile_to_shape order the blockscaled kernel derives for k*128-token
    paged TMA), and within a chunk row ``r`` lands at
    ``(r % 32) * 4 + (r // 32)`` — the BlockScaledBasicChunk (32, 4, 4)
    atom loaded directly under ``kv_sf_interleaved``.
    """
    pid = tl.program_id(0)
    tok_offsets = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    mask = tok_offsets < num_tokens

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    slots = tl.load(loc_ptr + tok_offsets, mask=mask, other=0).to(tl.int64)
    chunks_per_page: tl.constexpr = page_size // 128
    page_stride: tl.constexpr = nheads * chunks_per_page * 128
    sf_base = _sf_interleaved_offset(slots, page_size, page_stride)

    for h in tl.static_range(nheads):
        vals = tl.load(sf_in_ptr + tok_offsets * nheads + h, mask=mask, other=0)
        tl.store(sf_out_ptr + sf_base + h * chunks_per_page * 128, vals, mask=mask)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def store_sf_interleaved(
    sf_in: torch.Tensor,
    sf_out: torch.Tensor,
    loc: torch.Tensor,
    page_size: int = 128,
    enable_pdl: bool | None = None,
) -> None:
    """Scatter per-token MXFP8 scale factors into the interleaved page layout.

    Args:
        sf_in: Per-token scales with shape [num_tokens, num_kv_heads, 4]
            in float8_e8m0fnu (head_dim 128, one scale per 32 elements).
        sf_out: Paged scale buffer in float8_e8m0fnu with shape
            [num_pages, num_kv_heads, 32, 4, 4] (page_size 128) or
            [num_pages, num_kv_heads, page_size // 128, 32, 4, 4]
            (page_size = k*128), laid out as consecutive
            BlockScaledBasicChunk atoms per head — what the blockscaled
            kernel's paged TMA consumes under ``kv_sf_interleaved``.
        loc: Destination slot index per token, shape [num_tokens], integer.
        page_size: Tokens per page; must be a multiple of 128.
        enable_pdl: Whether to use Programmatic Dependent Launch. Defaults to
            the platform policy; pass ``False`` to disable it explicitly.
    """
    assert (
        page_size % 128 == 0
    ), f"interleaved SF layout requires page_size % 128 == 0, got {page_size}"
    num_tokens, nheads, sf_dim = sf_in.shape
    assert sf_dim == 4, f"expected sf_dim=4 (head_dim 128 / 32), got {sf_dim}"
    if num_tokens == 0:
        return

    sf_in_u32 = (
        sf_in.view(torch.uint8)
        .reshape(num_tokens, nheads, 4)
        .contiguous()
        .view(torch.int32)
        .reshape(num_tokens, nheads)
    )
    sf_out_u32 = sf_out.view(torch.uint8).reshape(-1, 4).view(torch.int32).reshape(-1)

    BLOCK_T = 128
    grid = ((num_tokens + BLOCK_T - 1) // BLOCK_T,)
    use_pdl = _use_pdl(enable_pdl)
    kwargs = {}
    if use_pdl:
        kwargs["launch_pdl"] = True
    _store_sf_interleaved_kernel[grid](
        sf_in_u32,
        sf_out_u32,
        loc,
        num_tokens,
        nheads=nheads,
        page_size=page_size,
        BLOCK_T=BLOCK_T,
        ENABLE_PDL=use_pdl,
        **kwargs,
    )


# -----------------------------------------------------------------------------
# MLA KV Cache Scatter/Gather
# -----------------------------------------------------------------------------


@triton.jit
def _set_mla_kv_buffer_kernel(
    kv_buffer_ptr,
    cache_k_nope_ptr,
    cache_k_rope_ptr,
    loc_ptr,
    write_mask_ptr,
    buffer_stride,
    page_stride,
    PAGE_SIZE: tl.constexpr,
    nope_stride: tl.constexpr,
    rope_stride: tl.constexpr,
    nope_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
    SANITIZE: tl.constexpr,
    MAX_FINITE: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    pid_loc = tl.program_id(0).to(tl.int64)
    pid_blk = tl.program_id(1)

    base = pid_blk * BLOCK
    offs = base + tl.arange(0, BLOCK)
    total_dim = nope_dim + rope_dim
    mask = offs < total_dim
    if write_mask_ptr is not None:
        # Some backends load torch.bool storage as a byte; masks must be int1.
        mask &= tl.load(write_mask_ptr + pid_loc).to(tl.int1)

    loc = tl.load(loc_ptr + pid_loc).to(tl.int64)
    dst_ptr = (
        kv_buffer_ptr
        + (loc // PAGE_SIZE) * page_stride
        + (loc % PAGE_SIZE) * buffer_stride
        + offs
    )

    if base + BLOCK <= nope_dim:
        src = tl.load(
            cache_k_nope_ptr + pid_loc * nope_stride + offs,
            mask=mask,
        )
        if SANITIZE:
            src = src.to(tl.float32)
            src = tl.where(src != src, 0.0, src)
            src = tl.where(src == float("inf"), MAX_FINITE, src)
            src = tl.where(src == -float("inf"), -MAX_FINITE, src)
        # Both sides of this runtime branch must produce the same Triton type.
        # Converting here also lets the store quantize mixed-dtype cache inputs.
        src = src.to(kv_buffer_ptr.dtype.element_ty)
    else:
        offs_rope = offs - nope_dim
        src = tl.load(
            cache_k_rope_ptr + pid_loc * rope_stride + offs_rope,
            mask=mask,
        )
        if SANITIZE:
            src = src.to(tl.float32)
            src = tl.where(src != src, 0.0, src)
            src = tl.where(src == float("inf"), MAX_FINITE, src)
            src = tl.where(src == -float("inf"), -MAX_FINITE, src)
        src = src.to(kv_buffer_ptr.dtype.element_ty)

    tl.store(dst_ptr, src, mask=mask)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=["n_loc"],
)
def _set_mla_kv_buffer_per_loc_kernel(
    kv_buffer_ptr,
    cache_k_nope_ptr,
    cache_k_rope_ptr,
    loc_ptr,
    write_mask_ptr,
    n_loc,
    buffer_stride,
    page_stride,
    PAGE_SIZE: tl.constexpr,
    nope_stride: tl.constexpr,
    rope_stride: tl.constexpr,
    nope_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    BLOCK_LOC: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
    SANITIZE: tl.constexpr,
    MAX_FINITE: tl.constexpr,
):
    """Write multiple complete MLA cache entries per CTA."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    pid = tl.program_id(0)
    loc_indices = (pid * BLOCK_LOC + tl.arange(0, BLOCK_LOC)).to(tl.int64)
    loc_mask = loc_indices < n_loc
    locs = tl.load(loc_ptr + loc_indices, mask=loc_mask, other=0).to(tl.int64)
    if write_mask_ptr is not None:
        loc_mask &= tl.load(
            write_mask_ptr + loc_indices, mask=loc_mask, other=False
        ).to(tl.int1)

    nope_offs = tl.arange(0, nope_dim)
    src_nope = tl.load(
        cache_k_nope_ptr + loc_indices[:, None] * nope_stride + nope_offs[None, :],
        mask=loc_mask[:, None],
    )
    if SANITIZE:
        src_nope = src_nope.to(tl.float32)
        src_nope = tl.where(src_nope != src_nope, 0.0, src_nope)
        src_nope = tl.where(src_nope == float("inf"), MAX_FINITE, src_nope)
        src_nope = tl.where(src_nope == -float("inf"), -MAX_FINITE, src_nope)
    tl.store(
        kv_buffer_ptr
        + (locs[:, None] // PAGE_SIZE) * page_stride
        + (locs[:, None] % PAGE_SIZE) * buffer_stride
        + nope_offs[None, :],
        src_nope,
        mask=loc_mask[:, None],
    )

    if rope_dim > 0:
        rope_offs = tl.arange(0, rope_dim)
        src_rope = tl.load(
            cache_k_rope_ptr + loc_indices[:, None] * rope_stride + rope_offs[None, :],
            mask=loc_mask[:, None],
        )
        if SANITIZE:
            src_rope = src_rope.to(tl.float32)
            src_rope = tl.where(src_rope != src_rope, 0.0, src_rope)
            src_rope = tl.where(src_rope == float("inf"), MAX_FINITE, src_rope)
            src_rope = tl.where(src_rope == -float("inf"), -MAX_FINITE, src_rope)
        tl.store(
            kv_buffer_ptr
            + (locs[:, None] // PAGE_SIZE) * page_stride
            + (locs[:, None] % PAGE_SIZE) * buffer_stride
            + nope_dim
            + rope_offs[None, :],
            src_rope,
            mask=loc_mask[:, None],
        )

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


# Rows of a write at or past each bound take the next launch shape, from
# experiments on B200 GPUs: small writes use more CTAs per location, large
# writes wider tiles. Below the first bound one program writes one block of
# one location (``_set_mla_kv_buffer_kernel``).
_MLA_KV_PER_LOC_BUCKETS = (
    (16384, (4, 1, 2)),
    (2048, (4, 4, 2)),
    (512, (2, 4, 2)),
)
_MLA_KV_BLOCK = 256


def _launch_set_mla_kv_buffer(
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    cache_k_nope: torch.Tensor,
    cache_k_rope: torch.Tensor,
    write_mask: torch.Tensor | None,
    *,
    rows: int,
    use_pdl: bool,
    sanitize: bool,
    max_finite: float,
    compile_only: bool,
) -> None:
    """Launch the write of ``rows`` locations, or with ``compile_only`` only
    compile the kernel that many rows take."""
    nope_dim = cache_k_nope.size(-1)
    rope_dim = cache_k_rope.size(-1)
    extra_kwargs = {"launch_pdl": True} if use_pdl else {}
    layout = (
        kv_buffer.stride(1) if kv_buffer.ndim == 4 else kv_buffer.stride(0),
        kv_buffer.stride(0),
        kv_buffer.shape[1] if kv_buffer.ndim == 4 else 1,
        cache_k_nope.stride(0),
        cache_k_rope.stride(0),
        nope_dim,
        rope_dim,
    )
    per_loc = next(
        (config for bound, config in _MLA_KV_PER_LOC_BUCKETS if rows >= bound), None
    )
    if per_loc is not None:
        block_loc, num_warps, num_stages = per_loc
        kernel = _set_mla_kv_buffer_per_loc_kernel
        grid = (triton.cdiv(rows, block_loc),)
        args = (kv_buffer, cache_k_nope, cache_k_rope, loc, write_mask, rows, *layout)
        kwargs = dict(BLOCK_LOC=block_loc, num_warps=num_warps, num_stages=num_stages)
    else:
        if nope_dim % _MLA_KV_BLOCK != 0:
            raise ValueError(
                f"nope_dim ({nope_dim}) must be a multiple of BLOCK ({_MLA_KV_BLOCK})"
            )
        kernel = _set_mla_kv_buffer_kernel
        grid = (rows, triton.cdiv(nope_dim + rope_dim, _MLA_KV_BLOCK))
        args = (kv_buffer, cache_k_nope, cache_k_rope, loc, write_mask, *layout)
        kwargs = dict(BLOCK=_MLA_KV_BLOCK)
    options = dict(
        ENABLE_PDL=use_pdl, SANITIZE=sanitize, MAX_FINITE=max_finite, **extra_kwargs
    )
    if compile_only:
        # Load the binary too, so the first write does not.
        kernel.warmup(*args, **kwargs, **options, grid=grid)._init_handles()
        return
    kernel[grid](*args, **kwargs, **options)


def set_mla_kv_buffer_triton(
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    cache_k_nope: torch.Tensor,
    cache_k_rope: torch.Tensor,
    enable_pdl: bool | None = None,
    sanitize: bool = False,
    *,
    write_mask: torch.Tensor | None,
    warm_variants: bool = False,
) -> None:
    """Scatter split MLA keys into a latent KV cache.

    Args:
        kv_buffer: Destination cache with one combined latent and RoPE row per
            cache slot.
        loc: Destination cache slot for each input row.
        cache_k_nope: Input latent key rows.
        cache_k_rope: Input RoPE key rows.
        enable_pdl: Whether to use Programmatic Dependent Launch. Defaults to
            the platform policy; pass ``False`` to disable it explicitly.
        sanitize: Replace NaN and infinity values before storing.
        write_mask: Required keyword. Boolean mask [rows] that suppresses both
            reads of source rows and writes for false entries; explicitly None
            writes every row. Locations for masked rows must still be safe.
        warm_variants: Also compile, without launching, the kernels the other
            row counts' launch shapes take, for startup warmup.

    Returns:
        None. The cache writes are enqueued on the current device stream.
    """
    n_loc = loc.numel()
    if write_mask is not None and (
        write_mask.shape != (n_loc,)
        or write_mask.dtype != torch.bool
        or write_mask.device != loc.device
        or not write_mask.is_contiguous()
    ):
        raise ValueError(
            "MLA write mask must be contiguous bool [rows] on the slot device"
        )
    if n_loc == 0:
        return
    # Clamp to a value representable by both source and destination. Bitwise
    # viewed pools copy raw words, so no clamp applies to non-floating tensors.
    float_maxes = [
        torch.finfo(t.dtype).max
        for t in (cache_k_nope, cache_k_rope, kv_buffer)
        if t.dtype.is_floating_point
    ]
    options = dict(
        use_pdl=_use_pdl(enable_pdl),
        sanitize=sanitize,
        max_finite=min(float_maxes) if float_maxes else float("inf"),
    )
    if warm_variants:
        # One row count per launch shape: each bucket's bound and one row.
        for rows in (1, *(bound for bound, _ in _MLA_KV_PER_LOC_BUCKETS)):
            _launch_set_mla_kv_buffer(
                kv_buffer,
                loc,
                cache_k_nope,
                cache_k_rope,
                write_mask,
                rows=rows,
                compile_only=True,
                **options,
            )
    _launch_set_mla_kv_buffer(
        kv_buffer,
        loc,
        cache_k_nope,
        cache_k_rope,
        write_mask,
        rows=n_loc,
        compile_only=False,
        **options,
    )


@dataclass(frozen=True, eq=False)
class LatentPlanes:
    """Every layer's latent cache plane, addressed through one pointer table.

    Build it outside CUDA graph capture (it copies the pointers to the device)
    and again whenever the cache pool changes.

    Attributes:
        ptrs: ``[n_layers]`` int64 ``data_ptr()`` of each layer's plane.
        dtype: Element type of the planes; ``bfloat16`` or ``float8_e4m3fn``.
        width: Elements in one cached row, ``kv_lora_rank + rope_dim``.
        row_stride: Elements between consecutive slots within a page.
        page_size: Slots per page; 1 for ``[slots, 1, width]`` planes.
        page_stride: Elements between consecutive pages.
    """

    ptrs: torch.Tensor
    dtype: torch.dtype
    width: int
    row_stride: int
    page_size: int
    page_stride: int

    @classmethod
    def from_buffers(cls, buffers: Sequence[torch.Tensor]) -> LatentPlanes:
        """Describe planes that share one geometry.

        Args:
            buffers: One latent plane per layer, in layer order: dense
                ``[slots, 1, width]`` rows or a strided
                ``[pages, page_size, 1, width]`` view of them, as the MLA pool's
                ``kv_write_target`` returns.

        Returns:
            The planes' pointer table and their shared geometry.

        Raises:
            ValueError: The planes differ in geometry or dtype, or are not
                latent rows.
        """
        if not buffers:
            raise ValueError("latent planes need at least one layer")
        first = buffers[0]
        if first.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError(f"unsupported latent cache dtype {first.dtype}")
        if first.ndim not in (3, 4) or first.shape[-2] != 1 or first.stride(-1) != 1:
            raise ValueError(
                "latent planes are [slots, 1, width] or [pages, page_size, 1, width] "
                f"rows, got shape {tuple(first.shape)} stride {first.stride()}"
            )
        for buffer in buffers[1:]:
            if (
                buffer.dtype != first.dtype
                or buffer.shape[1:] != first.shape[1:]
                or buffer.stride() != first.stride()
                or buffer.device != first.device
            ):
                raise ValueError("every layer's latent plane must share one geometry")
        paged = first.ndim == 4
        return cls(
            ptrs=torch.tensor(
                [buffer.data_ptr() for buffer in buffers],
                dtype=torch.int64,
                device=first.device,
            ),
            dtype=first.dtype,
            width=int(first.shape[-1]),
            row_stride=int(first.stride(1) if paged else first.stride(0)),
            page_size=int(first.shape[1]) if paged else 1,
            page_stride=int(first.stride(0)),
        )


def _flashinfer_row_geometry(width: int) -> tuple[int, int, int]:
    """Threads, vector width, and vectors per thread of FlashInfer's RMSNorm row.

    FlashInfer's CuTe DSL RMSNorm gives one 16-bit row of ``width`` columns to
    ``threads`` lanes of one warp. Lane ``t`` squares and sums, in order, the
    columns ``b * vec * threads + t * vec + e`` for ``b < blocks`` and
    ``e < vec``; the lanes then add their sums in a butterfly. Reproducing that
    order reproduces its bytes.

    Args:
        width: Columns in the normalized row (``kv_lora_rank``).

    Returns:
        ``(threads, vec, blocks)``.

    Raises:
        ValueError: The row spans more than one warp in FlashInfer.
    """
    if not 0 < width <= 3072:
        raise ValueError(f"a {width}-wide row does not fit one FlashInfer warp")
    vec = min(width & -width, 8)
    threads = 8 if width <= 64 else 16 if width <= 128 else 32
    return threads, vec, max(1, -(-(width // vec) // threads))


def check_mla_latent_geometry(kv_lora_rank: int, rope_dim: int) -> None:
    """Raise unless ``mla_latent_norm_rope_scatter`` writes this latent geometry.

    Args:
        kv_lora_rank: Columns of the RMSNormed latent half.
        rope_dim: Columns of the rotated RoPE tail.

    Raises:
        ValueError: ``rope_dim / 2`` is not a power of two, or the latent half
            spans more than one FlashInfer warp.
    """
    if (
        rope_dim <= 0
        or rope_dim % 2
        or rope_dim // 2 != triton.next_power_of_2(rope_dim // 2)
    ):
        raise ValueError(f"rope_dim/2 must be a power of two, got {rope_dim / 2}")
    _flashinfer_row_geometry(kv_lora_rank)


@triton.jit
def _bf16_rne_bits(x):
    """Round fp32 to bf16 bits to nearest even; NaN becomes the canonical 0x7FFF.

    Integer rounding, because a ``to(bfloat16).to(float32)`` round trip can be
    folded away by the compiler.
    """
    bits = x.to(tl.uint32, bitcast=True)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return tl.where(x != x, 0x7FFF, rounded).to(tl.uint16)


@triton.jit
def _lane_tree_sum(x, LANES: tl.constexpr):
    """Sum ``LANES`` lane partials the way a warp butterfly does.

    Neighbours first, then neighbouring pairs, and so on; each level is one
    addition per pair, so the result is the butterfly's bytes.
    """
    if LANES > 16:
        x = tl.sum(tl.reshape(x, [LANES // 2, 2]), axis=1)
    if LANES > 8:
        x = tl.sum(tl.reshape(x, [8, 2]), axis=1)
    if LANES > 4:
        x = tl.sum(tl.reshape(x, [4, 2]), axis=1)
    x = tl.sum(tl.reshape(x, [2, 2]), axis=1)
    return tl.sum(x, axis=0)


@triton.jit
def _store_latent(dst, values_bits, mask, SANITIZE: tl.constexpr, MAX_FINITE):
    """Store bf16 values as ``set_mla_kv_buffer_triton`` stores bf16 rows."""
    src = values_bits.to(tl.bfloat16, bitcast=True)
    if SANITIZE:
        src = src.to(tl.float32)
        src = tl.where(src != src, 0.0, src)
        src = tl.where(src == float("inf"), MAX_FINITE, src)
        src = tl.where(src == -float("inf"), -MAX_FINITE, src)
    tl.store(dst, src.to(dst.dtype.element_ty), mask=mask)


@triton.jit
def _mla_latent_norm_rope_scatter_kernel(
    latent_ptr,  # [total_ctx, n_layers, kv_lora_rank + rope_dim] bf16
    norm_weight_ptr,  # [n_layers, kv_lora_rank]
    eps_ptr,  # [n_layers] fp32
    cos_sin_cache_ptr,  # [max_pos, rope_dim]
    positions_ptr,  # [total_ctx]
    loc_ptr,  # [total_ctx]
    write_mask_ptr,  # [total_ctx] bool, or None
    plane_ptrs_ptr,  # [n_layers] int64, one latent plane data_ptr per layer
    latent_stride_ctx,
    latent_stride_layer,
    norm_weight_stride_layer,
    cos_sin_stride_pos,
    plane_row_stride,
    plane_page_stride,
    PAGE_SIZE: tl.constexpr,
    KV_LORA_RANK: tl.constexpr,
    BLOCK_LORA: tl.constexpr,
    NORM_THREADS: tl.constexpr,
    NORM_VEC: tl.constexpr,
    NORM_BLOCKS: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    IS_NEOX: tl.constexpr,
    IS_FP8: tl.constexpr,
    SANITIZE: tl.constexpr,
    MAX_FINITE: tl.constexpr,
):
    """One latent row of one layer per program. Grid: (total_ctx, n_layers)."""
    ctx_id = tl.program_id(0).to(tl.int64)
    layer_id = tl.program_id(1).to(tl.int64)
    src = latent_ptr + ctx_id * latent_stride_ctx + layer_id * latent_stride_layer

    # FlashInfer's RMSNorm: each lane sums its columns' squares in order (a
    # bf16 square is exact in fp32, so fma and multiply-add agree), then the
    # lanes add their sums in a butterfly.
    lanes = tl.arange(0, NORM_THREADS)
    partial = tl.zeros([NORM_THREADS], dtype=tl.float32)
    for block in tl.static_range(NORM_BLOCKS):
        for element in tl.static_range(NORM_VEC):
            column = block * NORM_VEC * NORM_THREADS + lanes * NORM_VEC + element
            x = tl.load(src + column, mask=column < KV_LORA_RANK, other=0.0)
            x = x.to(tl.float32)
            partial = tl.fma(x, x, partial)
    eps = tl.load(eps_ptr + layer_id)
    rstd = tl.rsqrt(_lane_tree_sum(partial, NORM_THREADS) / KV_LORA_RANK + eps)

    offs = tl.arange(0, BLOCK_LORA)
    lora_mask = offs < KV_LORA_RANK
    x = tl.load(src + offs, mask=lora_mask, other=0.0).to(tl.float32)
    weight = tl.load(
        norm_weight_ptr + layer_id * norm_weight_stride_layer + offs,
        mask=lora_mask,
        other=0.0,
    ).to(tl.float32)
    # FlashInfer's (x * rstd) * (weight + bias) with a zero bias, kept as written.
    nope = _bf16_rne_bits((x * rstd) * (weight + 0.0))

    half = tl.arange(0, HALF_ROPE)
    pos = tl.load(positions_ptr + ctx_id).to(tl.int64)
    cos = tl.load(cos_sin_cache_ptr + pos * cos_sin_stride_pos + half).to(tl.float32)
    sin = tl.load(cos_sin_cache_ptr + pos * cos_sin_stride_pos + HALF_ROPE + half).to(
        tl.float32
    )
    if IS_NEOX:
        first, second = half, HALF_ROPE + half
    else:
        first, second = 2 * half, 2 * half + 1
    x1 = tl.load(src + KV_LORA_RANK + first).to(tl.float32)
    x2 = tl.load(src + KV_LORA_RANK + second).to(tl.float32)
    # The association the CUDA embedding.rope kernel compiles to.
    rope1 = _bf16_rne_bits(tl.fma(x1, cos, -x2 * sin))
    rope2 = _bf16_rne_bits(tl.fma(x2, cos, x1 * sin))

    slot = tl.load(loc_ptr + ctx_id).to(tl.int64)
    lora_store = lora_mask
    rope_store = half < HALF_ROPE
    if write_mask_ptr is not None:
        owned = tl.load(write_mask_ptr + ctx_id).to(tl.int1)
        lora_store = lora_store & owned
        rope_store = rope_store & owned
    if IS_FP8:
        plane = tl.load(plane_ptrs_ptr + layer_id).to(tl.pointer_type(tl.float8e4nv))
    else:
        plane = tl.load(plane_ptrs_ptr + layer_id).to(tl.pointer_type(tl.bfloat16))
    dst = (
        plane
        + (slot // PAGE_SIZE) * plane_page_stride
        + (slot % PAGE_SIZE) * plane_row_stride
    )
    _store_latent(dst + offs, nope, lora_store, SANITIZE, MAX_FINITE)
    _store_latent(dst + KV_LORA_RANK + first, rope1, rope_store, SANITIZE, MAX_FINITE)
    _store_latent(dst + KV_LORA_RANK + second, rope2, rope_store, SANITIZE, MAX_FINITE)


def mla_latent_norm_rope_scatter(
    latent: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    loc: torch.Tensor,
    planes: LatentPlanes,
    *,
    write_mask: torch.Tensor | None,
    is_neox: bool,
    sanitize: bool,
) -> None:
    """Normalize, rotate and store every layer's latent KV in one launch.

    Each ``[kv_lora_rank + rope_dim]`` row is RMSNormed over its latent half
    with that layer's weight and epsilon, rotated over its RoPE tail, and
    stored into that layer's latent cache plane at ``loc``. This is the whole
    context-injection write for an MLA draft: no intermediate tensor is
    materialized.

    The stored bytes are those of the per-layer chain it replaces on NVIDIA:
    FlashInfer's CuTe DSL ``rmsnorm`` (its lane order and rounding), the CUDA
    ``embedding.rope`` kernel (``fma(x1, cos, -x2 * sin)``, ``fma(x2, cos,
    x1 * sin)``), each rounded to bf16, then ``set_mla_kv_buffer_triton``'s
    sanitize and conversion to the cache dtype. The CUDA rope flushes
    subnormals to zero and canonicalizes NaN payloads; this kernel keeps
    subnormals, so outputs below 2**-126 in magnitude can differ.

    Args:
        latent: Pre-norm, pre-RoPE projection rows ``[total_ctx, n_layers,
            kv_lora_rank + rope_dim]`` in bf16; any row and layer strides.
        norm_weight: Per-layer RMSNorm weight ``[n_layers, kv_lora_rank]``.
        eps: Per-layer RMSNorm epsilon ``[n_layers]``, float32.
        cos_sin_cache: ``[max_position, rope_dim]`` packed as concat(cos, sin).
        positions: Token position per row ``[total_ctx]``.
        loc: Destination slot per row ``[total_ctx]``; a masked row's slot
            must still be a valid address.
        planes: The layers' latent cache planes, in ``latent``'s layer order.
        write_mask: ``[total_ctx]`` bool, False for rows another rank owns, or
            None to store every row.
        is_neox: Half-split rotation. False uses GPT-J interleaved pairs.
        sanitize: Replace NaN with zero and infinities with the largest finite
            value before converting to the cache dtype.

    Returns:
        None. The cache writes are enqueued on the current device stream.

    Raises:
        ValueError: The operands are not the shape or dtype the kernel
            indexes with.
    """
    if latent.ndim != 3 or latent.stride(-1) != 1:
        raise ValueError(
            "latent must be [total_ctx, n_layers, width] with dense rows, got "
            f"shape {tuple(latent.shape)} stride {latent.stride()}"
        )
    if latent.dtype != torch.bfloat16:
        raise ValueError(f"latent rows must be bf16, got {latent.dtype}")
    total_ctx, n_layers, width = latent.shape
    kv_lora_rank = norm_weight.shape[-1]
    rope_dim = width - kv_lora_rank
    if (
        norm_weight.shape[0] != n_layers
        or norm_weight.stride(-1) != 1
        or eps.shape != (n_layers,)
        or eps.dtype != torch.float32
        or planes.ptrs.shape != (n_layers,)
    ):
        raise ValueError(
            f"norm_weight, eps and planes must cover {n_layers} layers, got "
            f"{tuple(norm_weight.shape)}, {tuple(eps.shape)} {eps.dtype} and "
            f"{tuple(planes.ptrs.shape)}"
        )
    if planes.width != width:
        raise ValueError(f"cache rows are {planes.width} wide, latent rows {width}")
    if rope_dim <= 0 or cos_sin_cache.shape[-1] != rope_dim:
        raise ValueError(
            f"cos_sin_cache last dim {cos_sin_cache.shape[-1]} must equal the "
            f"{rope_dim}-wide RoPE tail"
        )
    check_mla_latent_geometry(kv_lora_rank, rope_dim)
    if positions.shape != (total_ctx,) or loc.shape != (total_ctx,):
        raise ValueError(f"positions and loc must hold {total_ctx} rows")
    if total_ctx > 1 and (positions.stride(0) != 1 or loc.stride(0) != 1):
        raise ValueError("positions and loc must be dense vectors")
    if write_mask is not None and (
        write_mask.shape != (total_ctx,)
        or write_mask.dtype != torch.bool
        or not write_mask.is_contiguous()
    ):
        raise ValueError("write_mask must be a contiguous bool [total_ctx] vector")
    threads, vec, blocks = _flashinfer_row_geometry(kv_lora_rank)
    if total_ctx == 0:
        return

    # set_mla_kv_buffer_triton clamps to what both bf16 rows and the cache hold.
    max_finite = min(torch.finfo(torch.bfloat16).max, torch.finfo(planes.dtype).max)
    _mla_latent_norm_rope_scatter_kernel[(total_ctx, n_layers)](
        latent,
        norm_weight,
        eps,
        cos_sin_cache,
        positions,
        loc,
        write_mask,
        planes.ptrs,
        latent.stride(0),
        latent.stride(1),
        norm_weight.stride(0),
        cos_sin_cache.stride(0),
        planes.row_stride,
        planes.page_stride,
        PAGE_SIZE=planes.page_size,
        KV_LORA_RANK=kv_lora_rank,
        BLOCK_LORA=triton.next_power_of_2(kv_lora_rank),
        NORM_THREADS=threads,
        NORM_VEC=vec,
        NORM_BLOCKS=blocks,
        HALF_ROPE=rope_dim // 2,
        IS_NEOX=bool(is_neox),
        IS_FP8=planes.dtype == torch.float8_e4m3fn,
        SANITIZE=bool(sanitize),
        MAX_FINITE=max_finite,
        num_warps=1,
    )


@triton.jit
def _get_mla_kv_buffer_kernel(
    kv_buffer_ptr,
    cache_k_nope_ptr,
    cache_k_rope_ptr,
    loc_ptr,
    buffer_stride,
    page_stride,
    PAGE_SIZE: tl.constexpr,
    nope_stride: tl.constexpr,
    rope_stride: tl.constexpr,
    nope_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Read one block of an MLA cache entry per CTA."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    pid_loc = tl.program_id(0).to(tl.int64)
    pid_blk = tl.program_id(1)

    base = pid_blk * BLOCK
    offs = base + tl.arange(0, BLOCK)
    total_dim = nope_dim + rope_dim
    mask = offs < total_dim

    loc = tl.load(loc_ptr + pid_loc).to(tl.int64)
    src = tl.load(
        kv_buffer_ptr
        + (loc // PAGE_SIZE) * page_stride
        + (loc % PAGE_SIZE) * buffer_stride
        + offs,
        mask=mask,
    )

    if base + BLOCK <= nope_dim:
        tl.store(cache_k_nope_ptr + pid_loc * nope_stride + offs, src, mask=mask)
    else:
        offs_rope = offs - nope_dim
        tl.store(cache_k_rope_ptr + pid_loc * rope_stride + offs_rope, src, mask=mask)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _get_mla_kv_buffer_per_loc_kernel(
    kv_buffer_ptr,
    cache_k_nope_ptr,
    cache_k_rope_ptr,
    loc_ptr,
    n_loc,
    buffer_stride,
    page_stride,
    PAGE_SIZE: tl.constexpr,
    nope_stride: tl.constexpr,
    rope_stride: tl.constexpr,
    nope_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    BLOCK_LOC: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Read multiple complete MLA cache entries per CTA."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    pid = tl.program_id(0)
    loc_indices = (pid * BLOCK_LOC + tl.arange(0, BLOCK_LOC)).to(tl.int64)
    loc_mask = loc_indices < n_loc
    locs = tl.load(loc_ptr + loc_indices, mask=loc_mask, other=0).to(tl.int64)

    nope_offs = tl.arange(0, nope_dim)
    src_nope = tl.load(
        kv_buffer_ptr
        + (locs[:, None] // PAGE_SIZE) * page_stride
        + (locs[:, None] % PAGE_SIZE) * buffer_stride
        + nope_offs[None, :],
        mask=loc_mask[:, None],
    )
    tl.store(
        cache_k_nope_ptr + loc_indices[:, None] * nope_stride + nope_offs[None, :],
        src_nope,
        mask=loc_mask[:, None],
    )

    rope_offs = tl.arange(0, rope_dim)
    src_rope = tl.load(
        kv_buffer_ptr
        + (locs[:, None] // PAGE_SIZE) * page_stride
        + (locs[:, None] % PAGE_SIZE) * buffer_stride
        + nope_dim
        + rope_offs[None, :],
        mask=loc_mask[:, None],
    )
    tl.store(
        cache_k_rope_ptr + loc_indices[:, None] * rope_stride + rope_offs[None, :],
        src_rope,
        mask=loc_mask[:, None],
    )

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def get_mla_kv_buffer_triton(
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    cache_k_nope: torch.Tensor,
    cache_k_rope: torch.Tensor,
    enable_pdl: bool | None = None,
) -> None:
    """Gather split MLA keys from a latent KV cache.

    Args:
        kv_buffer: Source cache with one combined latent and RoPE row per slot.
        loc: Source cache slot for each output row.
        cache_k_nope: Destination for latent key rows.
        cache_k_rope: Destination for RoPE key rows.
        enable_pdl: Whether to use Programmatic Dependent Launch. Defaults to
            the platform policy; pass ``False`` to disable it explicitly.

    Returns:
        None. The cache reads are enqueued on the current device stream.
    """
    # Dispatch buckets from experiments on B200 GPUs.
    n_loc = loc.numel()
    nope_dim = cache_k_nope.size(-1)
    rope_dim = cache_k_rope.size(-1)
    use_pdl = _use_pdl(enable_pdl)
    extra_kwargs = {"launch_pdl": True} if use_pdl else {}

    if n_loc >= 512:
        if n_loc >= 16384:
            block_loc, num_warps, num_stages = 8, 1, 2
        elif n_loc >= 2048:
            block_loc, num_warps, num_stages = 8, 1, 3
        else:
            block_loc, num_warps, num_stages = 2, 4, 2
        grid = (triton.cdiv(n_loc, block_loc),)
        _get_mla_kv_buffer_per_loc_kernel[grid](
            kv_buffer,
            cache_k_nope,
            cache_k_rope,
            loc,
            n_loc,
            kv_buffer.stride(1) if kv_buffer.ndim == 4 else kv_buffer.stride(0),
            kv_buffer.stride(0),
            kv_buffer.shape[1] if kv_buffer.ndim == 4 else 1,
            cache_k_nope.stride(0),
            cache_k_rope.stride(0),
            nope_dim,
            rope_dim,
            BLOCK_LOC=block_loc,
            ENABLE_PDL=use_pdl,
            num_warps=num_warps,
            num_stages=num_stages,
            **extra_kwargs,
        )
    else:
        block = 256
        if nope_dim % block != 0:
            raise ValueError(
                f"nope_dim ({nope_dim}) must be a multiple of BLOCK ({block})"
            )
        grid = (n_loc, triton.cdiv(nope_dim + rope_dim, block))
        _get_mla_kv_buffer_kernel[grid](
            kv_buffer,
            cache_k_nope,
            cache_k_rope,
            loc,
            kv_buffer.stride(1) if kv_buffer.ndim == 4 else kv_buffer.stride(0),
            kv_buffer.stride(0),
            kv_buffer.shape[1] if kv_buffer.ndim == 4 else 1,
            cache_k_nope.stride(0),
            cache_k_rope.stride(0),
            nope_dim,
            rope_dim,
            BLOCK=block,
            ENABLE_PDL=use_pdl,
            **extra_kwargs,
        )


# -----------------------------------------------------------------------------
# Per-Layer KV Cache Scatter
# -----------------------------------------------------------------------------


# A destination row's alignment in bytes, which vectorizes the KV store's writes.
_CACHE_ROW_ALIGN_BYTES = tl.constexpr(16)


@functools.cache
def _log_unaligned_store() -> None:
    """Say once that store_kv_cache writes a cache whose rows are off
    _CACHE_ROW_ALIGN_BYTES, which takes slower, unvectorized stores."""
    logger.warning(
        f"store_kv_cache: a K / V cache's rows are not "
        f"{_CACHE_ROW_ALIGN_BYTES.value}-byte aligned, so its writes are not "
        f"vectorized"
    )


# The destination cache pointers are not specialized: Triton keys a binary on
# whether a tensor's storage fits in 2 GB, and the KV arena is sized after
# startup's warm-up. Rows are addressed from int64 offsets, and their
# alignment, which vectorizes the stores, is a launch constant (ROWS_ALIGNED).
@triton.jit(do_not_specialize=["k_dst_ptr", "v_dst_ptr"])
def _store_kv_cache_kernel(
    kv4_table,
    k_src_ptr,
    v_src_ptr,
    k_dst_ptr,
    v_dst_ptr,
    loc_ptr,
    k_src_token_stride,
    v_src_token_stride,
    k_dst_row_stride,
    v_dst_row_stride,
    dst_page_size,
    k_dst_page_stride,
    v_dst_page_stride,
    n_kv_per_token: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
    ROWS_ALIGNED: tl.constexpr,
):
    """Scatter rows of k_src/v_src into k_dst/v_dst at indices loc_ptr.

    Stride-aware: leading axis of src/dst can have any stride; the only
    requirement is ``stride(-1) == 1`` so we can use linear addressing on
    the flattened head_dim×num_kv_heads axis.
    """
    row = tl.program_id(0).to(tl.int64)
    is_v = tl.program_id(1)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n_kv_per_token

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        # Dependents may launch now; their own wait still covers this grid's completion.
        tl.extra.cuda.gdc_launch_dependents()

    dst_row = tl.load(loc_ptr + row).to(tl.int64)
    k_row = (
        k_dst_ptr
        + (dst_row // dst_page_size) * k_dst_page_stride
        + (dst_row % dst_page_size) * k_dst_row_stride
    )
    v_row = (
        v_dst_ptr
        + (dst_row // dst_page_size) * v_dst_page_stride
        + (dst_row % dst_page_size) * v_dst_row_stride
    )
    if ROWS_ALIGNED:
        k_row = tl.multiple_of(k_row, _CACHE_ROW_ALIGN_BYTES)
        v_row = tl.multiple_of(v_row, _CACHE_ROW_ALIGN_BYTES)

    if kv4_table is not None:
        mask = mask & (dst_row != 0)
    if is_v == 1:
        src = tl.load(
            v_src_ptr + row * v_src_token_stride + offsets, mask=mask, other=0
        )
        if kv4_table is not None:
            src = _round_kv4(src, kv4_table)
        tl.store(v_row + offsets, src, mask=mask)
    else:
        src = tl.load(
            k_src_ptr + row * k_src_token_stride + offsets, mask=mask, other=0
        )
        if kv4_table is not None:
            src = _round_kv4(src, kv4_table)
        tl.store(k_row + offsets, src, mask=mask)


@triton.jit(do_not_specialize=["k_dst_ptr", "v_dst_ptr", "n_tokens"])
def _store_kv_cache_npu_kernel(
    k_src_ptr,
    v_src_ptr,
    k_dst_ptr,
    v_dst_ptr,
    loc_ptr,
    n_tokens,
    k_src_token_stride,
    v_src_token_stride,
    k_dst_row_stride,
    v_dst_row_stride,
    dst_page_size,
    k_dst_page_stride,
    v_dst_page_stride,
    n_kv_per_token: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS_ALIGNED: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
):
    """NPU KV scatter: one program per AIV core loops over a token range and writes K and V."""
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n_kv_per_token

    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    rows_per_prog = tl.cdiv(n_tokens, num_progs)
    row_start = tl.minimum(pid * rows_per_prog, n_tokens)
    row_end = tl.minimum(row_start + rows_per_prog, n_tokens)
    for row in range(row_start, row_end):
        dst_row = tl.load(loc_ptr + row).to(tl.int64)
        if PAGE_SHIFT == 0:
            page_id = dst_row
            page_off = tl.zeros((), dtype=tl.int64)
        elif PAGE_SHIFT > 0:
            page_id = dst_row >> PAGE_SHIFT
            page_off = dst_row & ((1 << PAGE_SHIFT) - 1)
        else:
            page_id = dst_row // dst_page_size
            page_off = dst_row - page_id * dst_page_size

        k_src_val = tl.load(
            k_src_ptr + row * k_src_token_stride + offsets, mask=mask, other=0
        )
        v_src_val = tl.load(
            v_src_ptr + row * v_src_token_stride + offsets, mask=mask, other=0
        )
        k_row = k_dst_ptr + page_id * k_dst_page_stride + page_off * k_dst_row_stride
        v_row = v_dst_ptr + page_id * v_dst_page_stride + page_off * v_dst_row_stride
        if ROWS_ALIGNED:
            k_row = tl.multiple_of(k_row, _CACHE_ROW_ALIGN_BYTES)
            v_row = tl.multiple_of(v_row, _CACHE_ROW_ALIGN_BYTES)
        tl.store(k_row + offsets, k_src_val, mask=mask)
        tl.store(v_row + offsets, v_src_val, mask=mask)


def store_kv_cache(
    k_src: torch.Tensor,
    v_src: torch.Tensor,
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    loc: torch.Tensor,
    enable_pdl: bool | None = None,
    *,
    kv4_codebook: KV4Codebook | None = None,
) -> None:
    """Fused per-token KV cache scatter for one layer.

    Replaces ``k_dst[loc] = k_src; v_dst[loc] = v_src`` with a single triton
    launch handling both k and v rows. The last dim of all four tensors must
    be contiguous (stride == 1); the leading axis may have any stride — this
    lets src tensors come from a qkv-split view directly (no contiguous copy
    required). Destinations may also be ``[pages, rows, heads, dim]`` fields
    with an explicit page stride; ``loc`` still indexes token slots.

    ``enable_pdl`` defaults to the platform policy; pass ``False`` to disable
    Programmatic Dependent Launch explicitly. When enabled, the kernel waits
    for its producer before the first load and signals dependents after its
    last store. With ``kv4_codebook``, scatter the supplied E4M3 bytes through
    the same lookup as the attention prologue, leaving padding slot zero alone.
    """
    kv4_table = None
    if kv4_codebook is not None:
        if not _is_nvidia or any(
            t.dtype != torch.uint8 or t.shape[-1] % 16
            for t in (k_src, v_src, k_dst, v_dst)
        ):
            raise ValueError(
                "KV4 scatter requires NVIDIA and E4M3 byte rows in groups of 16"
            )
        kv4_table = kv4_codebook.write_table(k_src.device)
    n_tokens = k_src.shape[0]
    if n_tokens == 0:
        return
    # Ascend flattens the K and V grids and caps the launch at 65,535 tasks.
    max_npu_tokens = 65_535 // 2
    if _is_npu and n_tokens > max_npu_tokens:
        for start in range(0, n_tokens, max_npu_tokens):
            rows = slice(start, start + max_npu_tokens)
            store_kv_cache(
                k_src[rows], v_src[rows], k_dst, v_dst, loc[rows], enable_pdl
            )
        return
    n_kv_k = k_src.numel() // n_tokens
    n_kv_v = v_src.numel() // n_tokens
    assert (
        n_kv_k == n_kv_v
    ), f"k/v must share per-token element count, got {n_kv_k} vs {n_kv_v}"
    assert k_src.stride(-1) == 1 and v_src.stride(-1) == 1
    assert k_dst.stride(-1) == 1 and v_dst.stride(-1) == 1

    k_src_stride = k_src.stride(0) if k_src.dim() > 1 else k_src.shape[-1]
    v_src_stride = v_src.stride(0) if v_src.dim() > 1 else v_src.shape[-1]
    k_dst_stride = (
        k_dst.stride(-3)
        if k_dst.dim() >= 3
        else (k_dst.stride(0) if k_dst.dim() > 1 else k_dst.shape[-1])
    )
    v_dst_stride = (
        v_dst.stride(-3)
        if v_dst.dim() >= 3
        else (v_dst.stride(0) if v_dst.dim() > 1 else v_dst.shape[-1])
    )

    block = triton.next_power_of_2(n_kv_k)
    use_pdl = _use_pdl(enable_pdl)
    kwargs = {}
    # Fixed for a cache: every row starts on _CACHE_ROW_ALIGN_BYTES.
    rows_aligned = all(
        value % _CACHE_ROW_ALIGN_BYTES.value == 0
        for dst in (k_dst, v_dst)
        for value in (
            dst.data_ptr(),
            *(stride * dst.element_size() for stride in dst.stride()[:-1]),
        )
    )
    if not rows_aligned:
        _log_unaligned_store()
    if use_pdl:
        kwargs["launch_pdl"] = True
    dst_page_size = k_dst.shape[1] if k_dst.ndim == 4 else 1
    k_dst_page_stride = k_dst.stride(0) if k_dst.ndim == 4 else k_dst_stride
    v_dst_page_stride = v_dst.stride(0) if v_dst.ndim == 4 else v_dst_stride
    if k_src.device.type == "npu":
        page_shift = (
            dst_page_size.bit_length() - 1
            if dst_page_size > 0 and (dst_page_size & (dst_page_size - 1)) == 0
            else -1
        )
        grid = (min(_npu_vector_core_count(k_src.device.index or 0), n_tokens),)
        _store_kv_cache_npu_kernel[grid](
            k_src,
            v_src,
            k_dst,
            v_dst,
            loc,
            n_tokens,
            k_src_stride,
            v_src_stride,
            k_dst_stride,
            v_dst_stride,
            dst_page_size,
            k_dst_page_stride,
            v_dst_page_stride,
            n_kv_k,
            BLOCK=block,
            ROWS_ALIGNED=rows_aligned,
            PAGE_SHIFT=page_shift,
        )
        return
    _store_kv_cache_kernel[(n_tokens, 2)](
        kv4_table,
        k_src,
        v_src,
        k_dst,
        v_dst,
        loc,
        k_src_stride,
        v_src_stride,
        k_dst_stride,
        v_dst_stride,
        dst_page_size,
        k_dst_page_stride,
        v_dst_page_stride,
        n_kv_k,
        BLOCK=block,
        ENABLE_PDL=use_pdl,
        ROWS_ALIGNED=rows_aligned,
        **kwargs,
    )


# -----------------------------------------------------------------------------
# FP8 KV Cache Write
# -----------------------------------------------------------------------------


@triton.jit
def _process_fp8_kv_tensor(
    token_id,
    head_block_id,
    page_id,
    page_offset,
    input_ptr,
    cache_ptr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    input_stride_token: tl.constexpr,
    input_stride_head: tl.constexpr,
    input_stride_dim: tl.constexpr,
    cache_stride_page: tl.constexpr,
    cache_stride_offset: tl.constexpr,
    cache_stride_head: tl.constexpr,
    cache_stride_dim: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    head_idx = head_block_id * BLOCK_HEAD
    num_heads_in_block = min(BLOCK_HEAD, num_kv_heads - head_idx)

    for dim_idx in range(0, head_dim, BLOCK_DIM):
        num_dims_in_block = min(BLOCK_DIM, head_dim - dim_idx)

        head_offsets = head_idx + tl.arange(0, BLOCK_HEAD)
        dim_offsets = dim_idx + tl.arange(0, BLOCK_DIM)

        head_mask = head_offsets < (head_idx + num_heads_in_block)
        dim_mask = dim_offsets < (dim_idx + num_dims_in_block)
        mask = head_mask[:, None] & dim_mask[None, :]

        input_offsets = (
            token_id * input_stride_token
            + head_offsets[:, None] * input_stride_head
            + dim_offsets[None, :] * input_stride_dim
        )
        block = tl.load(input_ptr + input_offsets, mask=mask, other=0.0)

        cache_offsets = (
            page_id * cache_stride_page
            + page_offset * cache_stride_offset
            + head_offsets[:, None] * cache_stride_head
            + dim_offsets[None, :] * cache_stride_dim
        )
        tl.store(cache_ptr + cache_offsets, block.to(tl.float8e4nv), mask=mask)


@triton.jit
def _fused_fp8_set_kv_buffer_kernel(
    k_ptr,
    v_ptr,
    k_cache_ptr,
    v_cache_ptr,
    cache_loc_ptr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    page_size: tl.constexpr,
    k_stride_token: tl.constexpr,
    k_stride_head: tl.constexpr,
    k_stride_dim: tl.constexpr,
    k_cache_stride_page: tl.constexpr,
    k_cache_stride_offset: tl.constexpr,
    k_cache_stride_head: tl.constexpr,
    k_cache_stride_dim: tl.constexpr,
    v_stride_token: tl.constexpr,
    v_stride_head: tl.constexpr,
    v_stride_dim: tl.constexpr,
    v_cache_stride_page: tl.constexpr,
    v_cache_stride_offset: tl.constexpr,
    v_cache_stride_head: tl.constexpr,
    v_cache_stride_dim: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    token_id = tl.program_id(0).to(tl.int64)
    head_block_id = tl.program_id(1)
    kv_idx = tl.program_id(2)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    cache_loc = tl.load(cache_loc_ptr + token_id).to(tl.int64)
    page_id = cache_loc // page_size
    page_offset = cache_loc % page_size

    if kv_idx == 0:
        _process_fp8_kv_tensor(
            token_id,
            head_block_id,
            page_id,
            page_offset,
            k_ptr,
            k_cache_ptr,
            num_kv_heads,
            head_dim,
            k_stride_token,
            k_stride_head,
            k_stride_dim,
            k_cache_stride_page,
            k_cache_stride_offset,
            k_cache_stride_head,
            k_cache_stride_dim,
            BLOCK_HEAD,
            BLOCK_DIM,
        )
    else:
        _process_fp8_kv_tensor(
            token_id,
            head_block_id,
            page_id,
            page_offset,
            v_ptr,
            v_cache_ptr,
            num_kv_heads,
            head_dim,
            v_stride_token,
            v_stride_head,
            v_stride_dim,
            v_cache_stride_page,
            v_cache_stride_offset,
            v_cache_stride_head,
            v_cache_stride_dim,
            BLOCK_HEAD,
            BLOCK_DIM,
        )

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def fused_fp8_set_kv_buffer(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_loc: torch.Tensor,
    page_size: int = 16,
    enable_pdl: bool | None = None,
) -> None:
    """Quantize K/V tensors to FP8 and scatter them into a paged KV cache.

    Args:
        k: Key tensor with shape ``[num_tokens, num_kv_heads, head_dim]`` or
            ``[num_tokens, num_kv_heads * head_dim]``.
        v: Value tensor with the same shape convention as ``k``.
        k_cache: Destination K cache, either flattened slots
            ``[total_slots, num_kv_heads, head_dim]`` or paged layout
            ``[num_pages, page_size, num_kv_heads, head_dim]``.
        v_cache: Destination V cache with the same shape convention as
            ``k_cache``.
        cache_loc: Cache slot index for each input token.
        page_size: Number of tokens per cache page.
        enable_pdl: Whether to use Programmatic Dependent Launch. Defaults to
            the platform policy; pass ``False`` to disable it explicitly.
    """
    num_tokens = k.shape[0]
    if num_tokens == 0:
        return

    if k_cache.ndim == 3:
        total_slots, num_kv_heads, head_dim = k_cache.shape
        assert (
            total_slots % page_size == 0
        ), f"total_slots ({total_slots}) must be divisible by page_size ({page_size})"
    elif k_cache.ndim == 4:
        _, ps, num_kv_heads, head_dim = k_cache.shape
        assert (
            ps == page_size
        ), f"page_size mismatch: cache has {ps}, expected {page_size}"
    else:
        raise ValueError(f"Unsupported k_cache.ndim={k_cache.ndim}, expected 3 or 4")

    if k.ndim == 3:
        assert (
            k.shape[1] == num_kv_heads
        ), f"num_kv_heads mismatch: k.shape[1]={k.shape[1]} vs cache={num_kv_heads}"
        assert (
            k.shape[2] == head_dim
        ), f"head_dim mismatch: k.shape[2]={k.shape[2]} vs cache={head_dim}"
        assert v.shape[1] == num_kv_heads and v.shape[2] == head_dim, "v shape mismatch"
        k_3d = k
        v_3d = v
    elif k.ndim == 2:
        assert (
            k.shape[1] == num_kv_heads * head_dim
        ), f"k.shape[1]={k.shape[1]} != {num_kv_heads * head_dim}"
        assert (
            v.shape[1] == num_kv_heads * head_dim
        ), f"v.shape[1]={v.shape[1]} != {num_kv_heads * head_dim}"
        k_3d = k.view(num_tokens, num_kv_heads, head_dim)
        v_3d = v.view(num_tokens, num_kv_heads, head_dim)
    else:
        raise ValueError(f"Unsupported k.ndim={k.ndim}, expected 2 or 3")

    if k_cache.ndim == 3:
        k_cache_stride_page = k_cache.stride(0) * page_size
        k_cache_stride_offset = k_cache.stride(0)
        k_cache_stride_head = k_cache.stride(1)
        k_cache_stride_dim = k_cache.stride(2)

        v_cache_stride_page = v_cache.stride(0) * page_size
        v_cache_stride_offset = v_cache.stride(0)
        v_cache_stride_head = v_cache.stride(1)
        v_cache_stride_dim = v_cache.stride(2)
    else:
        k_cache_stride_page = k_cache.stride(0)
        k_cache_stride_offset = k_cache.stride(1)
        k_cache_stride_head = k_cache.stride(2)
        k_cache_stride_dim = k_cache.stride(3)

        v_cache_stride_page = v_cache.stride(0)
        v_cache_stride_offset = v_cache.stride(1)
        v_cache_stride_head = v_cache.stride(2)
        v_cache_stride_dim = v_cache.stride(3)

    block_head = min(triton.next_power_of_2(num_kv_heads), 8)
    block_dim = min(triton.next_power_of_2(head_dim), 128)
    num_head_blocks = (num_kv_heads + block_head - 1) // block_head
    grid = (num_tokens, num_head_blocks, 2)

    use_pdl = _use_pdl(enable_pdl)
    kwargs = {}
    if use_pdl:
        kwargs["launch_pdl"] = True

    _fused_fp8_set_kv_buffer_kernel[grid](
        k_3d,
        v_3d,
        k_cache,
        v_cache,
        cache_loc,
        num_kv_heads,
        head_dim,
        page_size,
        k_3d.stride(0),
        k_3d.stride(1),
        k_3d.stride(2),
        k_cache_stride_page,
        k_cache_stride_offset,
        k_cache_stride_head,
        k_cache_stride_dim,
        v_3d.stride(0),
        v_3d.stride(1),
        v_3d.stride(2),
        v_cache_stride_page,
        v_cache_stride_offset,
        v_cache_stride_head,
        v_cache_stride_dim,
        BLOCK_HEAD=block_head,
        BLOCK_DIM=block_dim,
        ENABLE_PDL=use_pdl,
        **kwargs,
    )


# -----------------------------------------------------------------------------
# Page Table Gather
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# KV Cache Transfer
# -----------------------------------------------------------------------------


@triton.jit
def _kv_transfer_per_layer_capped_kernel(
    k_cache_dst_ptr,
    v_cache_dst_ptr,
    indices_dst_ptr: tl.const,
    k_cache_src_ptr,
    v_cache_src_ptr,
    indices_src_ptr: tl.const,
    kv_cache_src_stride,
    kv_cache_dst_stride,
    length,
    BLOCK_SIZE: tl.constexpr,
):
    """Grid-capped variant: each program strides over multiple indices."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_SIZE)
    for i in range(pid, length, nprog):
        pos_src = tl.load(indices_src_ptr + i).to(tl.int64)
        pos_dst = tl.load(indices_dst_ptr + i).to(tl.int64)
        src_offset = pos_src * kv_cache_src_stride
        dst_offset = pos_dst * kv_cache_dst_stride
        k_src = tl.load(k_cache_src_ptr + src_offset + offs)
        tl.store(k_cache_dst_ptr + dst_offset + offs, k_src)
        v_src = tl.load(v_cache_src_ptr + src_offset + offs)
        tl.store(v_cache_dst_ptr + dst_offset + offs, v_src)


@triton.jit
def _kv_transfer_per_layer_kernel(
    k_cache_dst_ptr,
    v_cache_dst_ptr,
    indices_dst_ptr,
    k_cache_src_ptr,
    v_cache_src_ptr,
    indices_src_ptr,
    kv_cache_src_stride,
    kv_cache_dst_stride,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Transfer KV cache entries for one layer based on src/dst indices.

    Each program handles one index pair (src_idx -> dst_idx) and copies
    BLOCK_SIZE elements at a time.
    """
    pid = tl.program_id(0)

    # Load src and dst positions
    pos_src = tl.load(indices_src_ptr + pid).to(tl.int64)
    pos_dst = tl.load(indices_dst_ptr + pid).to(tl.int64)

    # Calculate base offsets in elements (not bytes, since we use element-based pointers)
    src_offset = pos_src * kv_cache_src_stride
    dst_offset = pos_dst * kv_cache_dst_stride

    # Copy K cache
    offs = tl.arange(0, BLOCK_SIZE)
    k_src = tl.load(k_cache_src_ptr + src_offset + offs)
    tl.store(k_cache_dst_ptr + dst_offset + offs, k_src)

    # Copy V cache
    v_src = tl.load(v_cache_src_ptr + src_offset + offs)
    tl.store(v_cache_dst_ptr + dst_offset + offs, v_src)


@triton.jit
def _kv_transfer_all_layer_kernel(
    k_ptr_dst_ptr: tl.const,
    v_ptr_dst_ptr: tl.const,
    indices_dst_ptr: tl.const,
    k_ptr_src_ptr: tl.const,
    v_ptr_src_ptr: tl.const,
    indices_src_ptr: tl.const,
    length,
    num_layers: tl.constexpr,
    kv_cache_src_stride_words,
    kv_cache_dst_stride_words,
    total_words,
    WORDS_PER_CHUNK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
):
    """
    Transfer KV cache entries for all layers based on src/dst indices.

    Mirror the JIT kernel's execution model: each program iterates over index
    pairs and copies all layers for that pair in 128-byte chunks.
    """
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    word_offsets = tl.arange(0, WORDS_PER_CHUNK)

    for idx in range(pid, length, num_programs):
        pos_src = tl.load(indices_src_ptr + idx).to(tl.int64)
        pos_dst = tl.load(indices_dst_ptr + idx).to(tl.int64)
        src_slot_offset = pos_src * kv_cache_src_stride_words
        dst_slot_offset = pos_dst * kv_cache_dst_stride_words

        for layer in range(num_layers):
            k_cache_src_ptr = tl.load(k_ptr_src_ptr + layer).to(
                tl.pointer_type(tl.uint32)
            )
            v_cache_src_ptr = tl.load(v_ptr_src_ptr + layer).to(
                tl.pointer_type(tl.uint32)
            )
            k_cache_dst_ptr = tl.load(k_ptr_dst_ptr + layer).to(
                tl.pointer_type(tl.uint32)
            )
            v_cache_dst_ptr = tl.load(v_ptr_dst_ptr + layer).to(
                tl.pointer_type(tl.uint32)
            )

            for chunk in range(NUM_CHUNKS):
                chunk_offsets = chunk * WORDS_PER_CHUNK + word_offsets
                mask = chunk_offsets < total_words
                src_offsets = src_slot_offset + chunk_offsets
                dst_offsets = dst_slot_offset + chunk_offsets
                src_offsets = tl.max_contiguous(
                    tl.multiple_of(src_offsets, 4), WORDS_PER_CHUNK
                )
                dst_offsets = tl.max_contiguous(
                    tl.multiple_of(dst_offsets, 4), WORDS_PER_CHUNK
                )

                k_src = tl.load(
                    k_cache_src_ptr + src_offsets,
                    mask=mask,
                    other=0,
                    cache_modifier=".cg",
                )
                v_src = tl.load(
                    v_cache_src_ptr + src_offsets,
                    mask=mask,
                    other=0,
                    cache_modifier=".cg",
                )
                tl.store(
                    k_cache_dst_ptr + dst_offsets,
                    k_src,
                    mask=mask,
                    cache_modifier=".cs",
                )
                tl.store(
                    v_cache_dst_ptr + dst_offsets,
                    v_src,
                    mask=mask,
                    cache_modifier=".cs",
                )


@triton.jit
def _load_cs_u32(ptrs):
    return tl.inline_asm_elementwise(
        "ld.global.cs.b32 $0, [$1];",
        "=r,l",
        [ptrs],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _store_cs_u32(values, ptrs):
    return tl.inline_asm_elementwise(
        "st.global.cs.b32 [$2], $1; mov.b32 $0, $1;",
        "=r,r,l",
        [values, ptrs],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _kv_transfer_all_layer_cs32_kernel(
    k_ptr_dst_ptr,
    v_ptr_dst_ptr,
    indices_dst_ptr,
    k_ptr_src_ptr,
    v_ptr_src_ptr,
    indices_src_ptr,
    length,
    num_layers: tl.constexpr,
    kv_cache_src_stride_words,
    kv_cache_dst_stride_words,
    NUM_CHUNKS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    lane_offsets = tl.arange(0, 32)

    for idx in range(pid, length, num_programs):
        pos_src = tl.load(indices_src_ptr + idx).to(tl.int64)
        pos_dst = tl.load(indices_dst_ptr + idx).to(tl.int64)
        src_slot_offset = pos_src * kv_cache_src_stride_words
        dst_slot_offset = pos_dst * kv_cache_dst_stride_words

        for layer in range(num_layers):
            k_cache_src_ptr = tl.load(k_ptr_src_ptr + layer).to(
                tl.pointer_type(tl.uint32)
            )
            v_cache_src_ptr = tl.load(v_ptr_src_ptr + layer).to(
                tl.pointer_type(tl.uint32)
            )
            k_cache_dst_ptr = tl.load(k_ptr_dst_ptr + layer).to(
                tl.pointer_type(tl.uint32)
            )
            v_cache_dst_ptr = tl.load(v_ptr_dst_ptr + layer).to(
                tl.pointer_type(tl.uint32)
            )

            for chunk in range(NUM_CHUNKS):
                chunk_offsets = chunk * 32 + lane_offsets
                src_offsets = src_slot_offset + chunk_offsets
                dst_offsets = dst_slot_offset + chunk_offsets
                k_src = _load_cs_u32(k_cache_src_ptr + src_offsets)
                v_src = _load_cs_u32(v_cache_src_ptr + src_offsets)
                _store_cs_u32(k_src, k_cache_dst_ptr + dst_offsets)
                _store_cs_u32(v_src, v_cache_dst_ptr + dst_offsets)


def _next_power_of_two(x: int) -> int:
    """Return the smallest power of two >= x."""
    if x <= 0:
        return 1
    return 1 << (x - 1).bit_length()


def _recommended_program_count(
    *,
    length: int,
    element_size: int,
    num_layers: int,
    device: torch.device,
) -> int:
    # Each program copies one indexed token across all layers, so the amount of
    # work scales with both slot size and layer count.
    bytes_per_index = element_size * num_layers * 2
    if bytes_per_index <= 16 * 1024:
        programs_per_sm = 8
    elif bytes_per_index <= 64 * 1024:
        programs_per_sm = 4
    else:
        programs_per_sm = 2

    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    return max(1, min(length, sm_count * programs_per_sm))


def transfer_kv_per_layer(
    src_k: torch.Tensor,
    dst_k: torch.Tensor,
    src_v: torch.Tensor,
    dst_v: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
) -> None:
    """
    Transfer KV cache entries for one layer based on src/dst indices.

    Args:
        src_k: Source K cache tensor [num_slots, num_heads, head_dim]
        dst_k: Destination K cache tensor [num_slots, num_heads, head_dim]
        src_v: Source V cache tensor [num_slots, num_heads, head_dim]
        dst_v: Destination V cache tensor [num_slots, num_heads, head_dim]
        src_indices: Source indices tensor [length]
        dst_indices: Destination indices tensor [length]
        item_size: Number of bytes per cache slot
    """
    if item_size % src_k.element_size() != 0:
        raise ValueError("item_size must be divisible by the KV cache element size.")
    element_dim = item_size // src_k.element_size()

    length = src_indices.numel()
    if length == 0:
        return

    # Flatten to 2D view: [num_slots, element_dim]
    k_cache_src_flat = src_k.view(-1, element_dim)
    v_cache_src_flat = src_v.view(-1, element_dim)
    k_cache_dst_flat = dst_k.view(-1, element_dim)
    v_cache_dst_flat = dst_v.view(-1, element_dim)

    # Strides in elements
    kv_cache_src_stride = k_cache_src_flat.stride(0)
    kv_cache_dst_stride = k_cache_dst_flat.stride(0)

    # BLOCK_SIZE is in elements, must be power of two and cover element_dim
    block_size = _next_power_of_two(element_dim)

    cap = _PER_LAYER_GRID_CAP
    if cap > 0 and length > cap:
        _kv_transfer_per_layer_capped_kernel[(cap,)](
            k_cache_dst_flat,
            v_cache_dst_flat,
            dst_indices,
            k_cache_src_flat,
            v_cache_src_flat,
            src_indices,
            kv_cache_src_stride,
            kv_cache_dst_stride,
            length,
            BLOCK_SIZE=block_size,
        )
        return

    grid = (length,)
    _kv_transfer_per_layer_kernel[grid](
        k_cache_dst_flat,
        v_cache_dst_flat,
        dst_indices,
        k_cache_src_flat,
        v_cache_src_flat,
        src_indices,
        kv_cache_src_stride,
        kv_cache_dst_stride,
        BLOCK_SIZE=block_size,
    )


@triton.jit
def _kv_transfer_per_layer_mla_kernel(
    cache_dst_ptr,
    indices_dst_ptr,
    cache_src_ptr,
    indices_src_ptr,
    cache_src_stride,
    cache_dst_stride,
    ELEMENT_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)

    pos_src = tl.load(indices_src_ptr + pid).to(tl.int64)
    pos_dst = tl.load(indices_dst_ptr + pid).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < ELEMENT_DIM

    src = tl.load(cache_src_ptr + pos_src * cache_src_stride + offs, mask=mask)
    tl.store(cache_dst_ptr + pos_dst * cache_dst_stride + offs, src, mask=mask)


@triton.jit
def _kv_transfer_all_layer_mla_kernel(
    ptr_dst_ptr: tl.const,
    indices_dst_ptr: tl.const,
    ptr_src_ptr: tl.const,
    indices_src_ptr: tl.const,
    length,
    num_layers: tl.constexpr,
    cache_src_stride_words,
    cache_dst_stride_words,
    total_words,
    WORDS_PER_CHUNK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    word_offsets = tl.arange(0, WORDS_PER_CHUNK)

    for idx in range(pid, length, num_programs):
        pos_src = tl.load(indices_src_ptr + idx).to(tl.int64)
        pos_dst = tl.load(indices_dst_ptr + idx).to(tl.int64)
        src_slot_offset = pos_src * cache_src_stride_words
        dst_slot_offset = pos_dst * cache_dst_stride_words

        for layer in range(num_layers):
            cache_src_ptr = tl.load(ptr_src_ptr + layer).to(tl.pointer_type(tl.uint32))
            cache_dst_ptr = tl.load(ptr_dst_ptr + layer).to(tl.pointer_type(tl.uint32))

            for chunk in range(NUM_CHUNKS):
                chunk_offsets = chunk * WORDS_PER_CHUNK + word_offsets
                mask = chunk_offsets < total_words
                src_offsets = src_slot_offset + chunk_offsets
                dst_offsets = dst_slot_offset + chunk_offsets
                src_offsets = tl.max_contiguous(
                    tl.multiple_of(src_offsets, 4), WORDS_PER_CHUNK
                )
                dst_offsets = tl.max_contiguous(
                    tl.multiple_of(dst_offsets, 4), WORDS_PER_CHUNK
                )

                src = tl.load(
                    cache_src_ptr + src_offsets,
                    mask=mask,
                    other=0,
                    cache_modifier=".cg",
                )
                tl.store(
                    cache_dst_ptr + dst_offsets,
                    src,
                    mask=mask,
                    cache_modifier=".cs",
                )


def transfer_kv_per_layer_mla(
    src: torch.Tensor,
    dst: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
    block_quota: int | None = None,
) -> None:
    del block_quota

    if item_size % src.element_size() != 0:
        raise ValueError("item_size must be divisible by the MLA cache element size.")
    element_dim = item_size // src.element_size()

    length = src_indices.numel()
    if length == 0:
        return

    cache_src_flat = src.view(-1, element_dim)
    cache_dst_flat = dst.view(-1, element_dim)
    block_size = _next_power_of_two(element_dim)

    _kv_transfer_per_layer_mla_kernel[(length,)](
        cache_dst_flat,
        dst_indices,
        cache_src_flat,
        src_indices,
        cache_src_flat.stride(0),
        cache_dst_flat.stride(0),
        ELEMENT_DIM=element_dim,
        BLOCK_SIZE=block_size,
    )


def transfer_kv_all_layer_mla(
    src_layers: torch.Tensor,
    dst_layers: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
    num_layers: int,
    block_quota: int | None = None,
) -> None:
    del block_quota

    length = src_indices.numel()
    if length == 0:
        return

    if item_size % 4 != 0:
        raise ValueError(
            "Triton MLA all-layer kernel requires item_size to be a multiple of "
            "4 bytes."
        )

    words_per_chunk = 32
    total_words = item_size // 4
    num_chunks = triton.cdiv(total_words, words_per_chunk)
    grid = (
        _recommended_program_count(
            length=length,
            element_size=item_size,
            num_layers=num_layers,
            device=src_indices.device,
        ),
    )
    _kv_transfer_all_layer_mla_kernel[grid](
        dst_layers,
        dst_indices,
        src_layers,
        src_indices,
        length,
        num_layers=num_layers,
        cache_src_stride_words=item_size // 4,
        cache_dst_stride_words=item_size // 4,
        total_words=total_words,
        WORDS_PER_CHUNK=words_per_chunk,
        NUM_CHUNKS=num_chunks,
        num_warps=1,
        num_stages=1,
    )


def transfer_kv_all_layer(
    src_k_layers: torch.Tensor,
    dst_k_layers: torch.Tensor,
    src_v_layers: torch.Tensor,
    dst_v_layers: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
    num_layers: int,
) -> None:
    """
    Transfer KV cache entries for all layers based on src/dst indices.

    Args:
        src_k_layers: Tensor of source K cache pointers per layer [num_layers]
        dst_k_layers: Tensor of destination K cache pointers per layer [num_layers]
        src_v_layers: Tensor of source V cache pointers per layer [num_layers]
        dst_v_layers: Tensor of destination V cache pointers per layer [num_layers]
        src_indices: Source indices tensor [length]
        dst_indices: Destination indices tensor [length]
        item_size: Number of bytes per cache slot
        num_layers: Number of layers to copy
    """
    length = src_indices.numel()

    if length == 0:
        return

    if item_size % 4 != 0:
        raise ValueError(
            "Triton KV cache all-layer kernel requires item_size to be a multiple of 4 bytes."
        )

    words_per_chunk = 32
    total_words = item_size // 4
    num_chunks = triton.cdiv(total_words, words_per_chunk)
    num_programs = _recommended_program_count(
        length=length,
        element_size=item_size,
        num_layers=num_layers,
        device=src_indices.device,
    )
    if _ALL_LAYER_GRID_CAP > 0:
        num_programs = min(num_programs, _ALL_LAYER_GRID_CAP)
    grid = (num_programs,)
    if _is_nvidia and total_words % words_per_chunk == 0:
        _kv_transfer_all_layer_cs32_kernel[grid](
            dst_k_layers,
            dst_v_layers,
            dst_indices,
            src_k_layers,
            src_v_layers,
            src_indices,
            length,
            num_layers=num_layers,
            kv_cache_src_stride_words=item_size // 4,
            kv_cache_dst_stride_words=item_size // 4,
            NUM_CHUNKS=num_chunks,
            num_warps=1,
            num_stages=1,
        )
        return

    _kv_transfer_all_layer_kernel[grid](
        dst_k_layers,
        dst_v_layers,
        dst_indices,
        src_k_layers,
        src_v_layers,
        src_indices,
        length,
        num_layers=num_layers,
        kv_cache_src_stride_words=item_size // 4,
        kv_cache_dst_stride_words=item_size // 4,
        total_words=total_words,
        WORDS_PER_CHUNK=words_per_chunk,
        NUM_CHUNKS=num_chunks,
        num_warps=1,
        num_stages=1,
    )


# -----------------------------------------------------------------------------
# Fused MXFP8 quantize + KV store + SF scatter (one launch per decode store)
# -----------------------------------------------------------------------------


@triton.jit
def _quantize_store_kv_mxfp8_kernel(
    k_src_ptr,  # [T, H*D] bf16
    v_src_ptr,
    k_dst_ptr,  # fp8 slab rows as u8, row = loc
    v_dst_ptr,
    k_sf_ptr,  # SF slabs as u32 (4 packed e8m0), interleaved atom layout
    v_sf_ptr,
    loc_ptr,
    k_src_token_stride,
    v_src_token_stride,
    k_dst_row_stride,
    v_dst_row_stride,
    sf_page_stride,  # nheads * chunks_per_page * 128 (u32 units)
    page_tokens,  # tokens per page of this layer's group
    nheads: tl.constexpr,
    HEAD_DIM: tl.constexpr,  # 128
    ENABLE_PDL: tl.constexpr,
):
    """Quantize one token's K or V row to MXFP8 and store data + scales.

    Replaces the five-launch sequence (k/v quantize_mxfp8, store_kv_cache,
    2x store_sf_interleaved) with one launch. Bit-parity contract with
    flashinfer's mxfp8_quantize on finite inputs: per 32-element group,
    ``e8m0 = clamp(ceil(log2(amax / 448)), -127, 127) + 127`` and
    ``fp8 = rn(x * 2^-exp)`` (zero rows quantize to exponent -127, data 0).
    SF layout matches _store_sf_interleaved_kernel: page-major, per-head
    chunks_per_page consecutive 128-row BlockScaledBasicChunk atoms,
    row -> (row % 32) * 4 + row // 32, 4 head_dim-group bytes packed
    little-endian in one u32.
    """
    tok = tl.program_id(0).to(tl.int64)
    is_v = tl.program_id(1)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    slot = tl.load(loc_ptr + tok).to(tl.int64)
    d_off = tl.arange(0, HEAD_DIM)  # one head row at a time

    chunks_per_page = page_tokens // 128
    sf_base = _sf_interleaved_offset(slot, page_tokens, sf_page_stride)

    for h in tl.static_range(nheads):
        if is_v == 1:
            x = tl.load(v_src_ptr + tok * v_src_token_stride + h * HEAD_DIM + d_off)
        else:
            x = tl.load(k_src_ptr + tok * k_src_token_stride + h * HEAD_DIM + d_off)
        q8, packed = _mxfp8_quantize_row(x, HEAD_DIM)
        if is_v == 1:
            tl.store(v_dst_ptr + slot * v_dst_row_stride + h * HEAD_DIM + d_off, q8)
        else:
            tl.store(k_dst_ptr + slot * k_dst_row_stride + h * HEAD_DIM + d_off, q8)
        # Scatter the packed-SF u32 into the interleaved slab.
        sf_out_off = sf_base + h * chunks_per_page * 128
        if is_v == 1:
            tl.store(v_sf_ptr + sf_out_off, packed)
        else:
            tl.store(k_sf_ptr + sf_out_off, packed)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def quantize_store_kv_mxfp8(
    k: torch.Tensor,
    v: torch.Tensor,
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    k_sf: torch.Tensor,
    v_sf: torch.Tensor,
    loc: torch.Tensor,
    page_tokens: int = 128,
    enable_pdl: bool | None = None,
) -> None:
    """Fused per-token MXFP8 quantize + KV data store + interleaved SF store.

    Args:
        k, v: Per-token bf16 rows, [T, H, 128] or [T, H * 128]; the leading
            axis may be strided, the trailing element stride must be 1.
        k_dst, v_dst: fp8-e4m3 slab row views (the same per-layer views
            ``set_kv_buffer`` targets); rows are addressed by ``loc``.
        k_sf, v_sf: e8m0 scale slabs in the interleaved atom layout of
            ``store_sf_interleaved`` for this layer's ``page_tokens``.
        loc: [T] destination row per token (layer-view row units).
        page_tokens: Tokens per page of the layer's group (multiple of 128).
        enable_pdl: Whether to use Programmatic Dependent Launch. Defaults to
            the platform policy; pass ``False`` to disable it explicitly.
    """
    assert page_tokens % 128 == 0
    if (
        k_dst.dim() != 3
        or k_dst.shape[-1] != 128
        or (k.dim() == 3 and k.shape[-1] != 128)
        or k.shape[1:].numel() != k_dst.shape[1:].numel()
    ):
        raise ValueError(
            f"MXFP8 KV caches store 128-wide heads, one row per token: "
            f"{tuple(k.shape[1:])} into {tuple(k_dst.shape[1:])}"
        )
    if v.shape != k.shape or v_dst.shape != k_dst.shape or v_dst.dtype != k_dst.dtype:
        raise ValueError("MXFP8 value rows and cache must match the key rows and cache")
    t = k.shape[0]
    if t == 0:
        return
    head_dim = 128
    nheads = k.numel() // (t * head_dim)
    assert k.stride(-1) == 1 and v.stride(-1) == 1
    k2 = k.reshape(t, nheads * head_dim)
    v2 = v.reshape(t, nheads * head_dim)
    k_dst_u8 = k_dst.reshape(k_dst.shape[0], -1).view(torch.uint8)
    v_dst_u8 = v_dst.reshape(v_dst.shape[0], -1).view(torch.uint8)
    k_sf_u32 = k_sf.view(torch.uint8).reshape(-1, 4).view(torch.int32).reshape(-1)
    v_sf_u32 = v_sf.view(torch.uint8).reshape(-1, 4).view(torch.int32).reshape(-1)
    chunks_per_page = page_tokens // 128
    sf_page_stride = nheads * chunks_per_page * 128

    grid = (t, 2)
    use_pdl = _use_pdl(enable_pdl)
    kwargs = {}
    if use_pdl:
        kwargs["launch_pdl"] = True
    _quantize_store_kv_mxfp8_kernel[grid](
        k2,
        v2,
        k_dst_u8,
        v_dst_u8,
        k_sf_u32,
        v_sf_u32,
        loc,
        k2.stride(0),
        v2.stride(0),
        k_dst_u8.stride(0),
        v_dst_u8.stride(0),
        sf_page_stride,
        page_tokens,
        nheads=nheads,
        HEAD_DIM=head_dim,
        ENABLE_PDL=use_pdl,
        **kwargs,
    )


# -----------------------------------------------------------------------------
# Fused FP4 (block-16 E2M1 + E4M3 scales) quantize + KV store
# -----------------------------------------------------------------------------


@triton.jit
def _fp4_value_scale_offset(slot, channel_block, row_stride, SCALE_DIM: tl.constexpr):
    # Within each head, four token rows store [channel_block, token_in_group]
    # in place of [token_in_group, channel_block]. The slot is already int64.
    group_start = slot // 4 * 4
    group_byte = channel_block * 4 + slot % 4
    return (group_start + group_byte // SCALE_DIM) * row_stride + group_byte % SCALE_DIM


@triton.jit
def _quantize_fp4_kv_rows(x, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    """Pack E2M1 values and E4M3 scales over 16-channel blocks in each row."""
    blocks = x.to(tl.float32).reshape(ROWS * (WIDTH // 16), 16)
    absolute = tl.abs(blocks)
    absolute = tl.where(absolute == absolute, absolute, float("inf"))
    amax = tl.max(absolute, 1)
    scale = tl.minimum(tl.maximum(tl.div_rn(amax, 6.0), 2**-9), 448).to(tl.float8e4nv)
    scale_byte = tl.where(
        amax < float("inf"), scale.to(tl.uint8, bitcast=True), 127
    ).to(tl.uint8)
    # Use precise division for ties at the E2M1 boundaries.
    normalized = tl.div_rn(blocks, scale.to(tl.float32)[:, None])
    codes = _e2m1_encode(normalized)
    # The scale carries NaN. A NaN channel's payload keeps only its sign.
    codes = tl.where(normalized == normalized, codes, codes & 8)
    lo, hi = tl.split(codes.reshape(ROWS, WIDTH // 2, 2))
    return lo | (hi << 4), scale_byte.reshape(ROWS, WIDTH // 16)


@triton.jit
def _quantize_store_kv_fp4_kernel(
    k_src_ptr,  # [T, H*D] bf16
    v_src_ptr,
    k_dst_ptr,  # uint8 E2M1 rows, optionally followed by each head's scales
    v_dst_ptr,
    k_sf_ptr,  # uint8 E4M3 scale rows [slots, H, D//16]
    v_sf_ptr,
    loc_ptr,
    k_src_token_stride,
    v_src_token_stride,
    k_dst_row_stride,
    k_dst_head_stride,
    v_dst_row_stride,
    v_dst_head_stride,
    k_sf_row_stride,
    k_sf_head_stride,
    v_sf_row_stride,
    v_sf_head_stride,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    INLINE_SCALES: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Quantize and store one token's K or V heads."""
    tok = tl.program_id(0).to(tl.int64)
    is_v = tl.program_id(1)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    slot = tl.load(loc_ptr + tok).to(tl.int64)
    d = tl.arange(0, HEAD_DIM)
    half = tl.arange(0, HEAD_DIM // 2)
    sf_off = tl.arange(0, HEAD_DIM // 16)

    for h in tl.static_range(NUM_KV_HEADS):
        if is_v == 1:
            x = tl.load(v_src_ptr + tok * v_src_token_stride + h * HEAD_DIM + d).to(
                tl.float32
            )
        else:
            x = tl.load(k_src_ptr + tok * k_src_token_stride + h * HEAD_DIM + d).to(
                tl.float32
            )
        packed, scale_byte = _quantize_fp4_kv_rows(x, 1, HEAD_DIM)
        if is_v == 1:
            payload_ptr = v_dst_ptr + slot * v_dst_row_stride + h * v_dst_head_stride
        else:
            payload_ptr = k_dst_ptr + slot * k_dst_row_stride + h * k_dst_head_stride
        tl.store(payload_ptr + half, packed.reshape(HEAD_DIM // 2), mask=slot > 0)
        scale_bytes = scale_byte.reshape(HEAD_DIM // 16)
        # Store scales inside each branch so AMD can lower each pointer separately.
        if INLINE_SCALES:
            tl.store(payload_ptr + HEAD_DIM // 2 + sf_off, scale_bytes, mask=slot > 0)
        elif is_v == 1:
            scale_ptr = (
                v_sf_ptr
                + h * v_sf_head_stride
                + _fp4_value_scale_offset(slot, sf_off, v_sf_row_stride, HEAD_DIM // 16)
            )
            tl.store(scale_ptr, scale_bytes, mask=slot > 0)
        else:
            scale_ptr = (
                k_sf_ptr + slot * k_sf_row_stride + h * k_sf_head_stride + sf_off
            )
            tl.store(scale_ptr, scale_bytes, mask=slot > 0)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def quantize_store_kv_fp4(
    k: torch.Tensor,
    v: torch.Tensor,
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    k_sf: torch.Tensor | None,
    v_sf: torch.Tensor | None,
    loc: torch.Tensor,
    enable_pdl: bool | None = None,
) -> None:
    """Quantize new K/V rows to FP4 and write them to their cache slots.

    Each block of 16 channels uses E2M1 values and one E4M3 scale byte.

    Args:
        k: BF16 or FP16 keys shaped ``[T, H, D]`` or ``[T, H * D]``. The
            head dimension ``D`` is a power of two divisible by 16. Rows may
            be strided, with a unit stride along the last dimension.
        v: Values with the same shape and stride constraints as ``k``.
        k_dst: Packed keys with width ``D // 2`` for separate scales or
            ``D // 2 + D // 16`` for inline scales.
        v_dst: Packed value storage, with the same layout as ``k_dst``.
        k_sf: Token-major uint8 E4M3 key scales, ``[slots, H, D // 16]``.
        v_sf: Value scales with four consecutive tokens interleaved per head.
            Its storage is shaped like ``k_sf``. Pass ``None`` for both scale
            planes to store each head's K and V scales after its payload.
        loc: ``[T]`` destination row per token (layer-view row units).
            Nonpositive slots are padding. The reserved null page stays zero.
        enable_pdl: Whether to use Programmatic Dependent Launch. ``None``
            uses the platform policy.
    """
    if k.dim() not in (2, 3) or v.shape != k.shape:
        raise ValueError("FP4 KV rows must be [T, H, D] or [T, H * D] and match")
    if k_dst.ndim != 3 or k_dst.shape[1] <= 0:
        raise ValueError("FP4 KV cache requires [slots, heads, bytes] storage")
    num_kv_heads = k_dst.shape[1]
    head_dim = k.shape[-1] if k.dim() == 3 else k.shape[-1] // num_kv_heads
    if head_dim <= 0 or head_dim % 16 or head_dim & (head_dim - 1):
        raise ValueError("FP4 KV needs a power-of-two head dim divisible by 16")
    num_tokens = k.shape[0]
    if k.shape[1:].numel() != num_kv_heads * head_dim or not valid_fp4_kv_layout(
        k_dst, v_dst, k_sf, v_sf, head_dim=head_dim
    ):
        raise ValueError(
            "FP4 KV cache requires matching uint8 payloads and inline or separate scales"
        )
    if num_tokens == 0:
        return
    if loc.numel() != num_tokens:
        raise ValueError("KV rows and output slots must agree")
    if k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("FP4 KV source rows must be channel-contiguous")
    k_rows = k.reshape(num_tokens, num_kv_heads * head_dim)
    v_rows = v.reshape(num_tokens, num_kv_heads * head_dim)
    use_pdl = _use_pdl(enable_pdl)
    kwargs = {}
    if use_pdl:
        kwargs["launch_pdl"] = True
    _quantize_store_kv_fp4_kernel[(num_tokens, 2)](
        k_rows,
        v_rows,
        k_dst,
        v_dst,
        k_sf,
        v_sf,
        loc,
        k_rows.stride(0),
        v_rows.stride(0),
        k_dst.stride(0),
        k_dst.stride(1),
        v_dst.stride(0),
        v_dst.stride(1),
        k_sf.stride(0) if k_sf is not None else 0,
        k_sf.stride(1) if k_sf is not None else 0,
        v_sf.stride(0) if v_sf is not None else 0,
        v_sf.stride(1) if v_sf is not None else 0,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        INLINE_SCALES=k_sf is None,
        ENABLE_PDL=use_pdl,
        **kwargs,
    )


@triton.jit
def _quantize_mxfp8_rows_kernel(
    x_ptr,  # [R, 128] bf16 rows (R = tokens * heads)
    data_ptr,  # [R, 128] u8 (fp8-e4m3 storage)
    sf_ptr,  # [R] u32 (4 packed e8m0 bytes)
    x_row_stride,
    HEAD_DIM: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    R,
    ENABLE_PDL: tl.constexpr,
):
    """Per-row MXFP8 quantize (bit-parity with flashinfer mxfp8_quantize),
    PDL-capable so it keeps the qk_rmsnorm -> shear -> fwd chain intact."""
    pid = tl.program_id(0)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    d_off = tl.arange(0, HEAD_DIM)
    for i in tl.static_range(ROWS_PER_PROG):
        row = pid * ROWS_PER_PROG + i
        if row < R:
            x = tl.load(x_ptr + row * x_row_stride + d_off)
            q8, packed = _mxfp8_quantize_row(x, HEAD_DIM)
            tl.store(data_ptr + row * HEAD_DIM + d_off, q8)
            tl.store(sf_ptr + row, packed)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def quantize_mxfp8_rows(
    x: torch.Tensor,
    enable_pdl: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP8-quantize [R, 128] rows: (fp8-e4m3 [R, 128], e8m0 [R, 4]).

    PDL-capable row quantizer intended for the decode-Q fusion follow-up
    (inkling_mxfp8_attn.md); parity-tested against flashinfer's
    mxfp8_quantize, no runtime caller yet. PDL defaults to the platform policy;
    pass ``False`` to disable it explicitly.
    """
    r, d = x.shape
    assert d == 128 and x.stride(-1) == 1
    data = torch.empty(r, d, dtype=torch.float8_e4m3fn, device=x.device)
    sf = torch.empty(r, 4, dtype=torch.uint8, device=x.device)
    if r == 0:
        return data, sf
    rows_per_prog = 4
    grid = ((r + rows_per_prog - 1) // rows_per_prog,)
    use_pdl = _use_pdl(enable_pdl)
    kwargs = {}
    if use_pdl:
        kwargs["launch_pdl"] = True
    _quantize_mxfp8_rows_kernel[grid](
        x,
        data.view(torch.uint8),
        sf.view(torch.int32).reshape(-1),
        x.stride(0),
        HEAD_DIM=d,
        ROWS_PER_PROG=rows_per_prog,
        R=r,
        ENABLE_PDL=use_pdl,
        **kwargs,
    )
    return data, sf


# -----------------------------------------------------------------------------
# MXFP8 KV dequantize + gather (a BF16 paged view of an MXFP8 cache)
# -----------------------------------------------------------------------------


@triton.jit
def _dequant_mxfp8_tile(src_ptr, sf_ptr, slot, sf_word, valid, row_stride, head_off):
    """Dequantize [ROWS, 128] fp8 rows of one head with their packed UE8M0 words.

    Rows past the request's length read as zero: the pool bytes there may be
    stale fp8 or scale NaNs that would poison P @ V.
    """
    d_off = tl.arange(0, 128)
    q8 = tl.load(
        src_ptr + slot[:, None] * row_stride + head_off + d_off[None, :],
        mask=valid[:, None],
        other=0,
    )
    x = q8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    packed = tl.load(sf_ptr + sf_word, mask=valid, other=0).to(tl.uint32, bitcast=True)
    exp = (packed[:, None] >> (8 * (d_off[None, :] // 32)).to(tl.uint32)) & 0xFF
    y = x * tl.exp2(exp.to(tl.float32) - 127.0)
    return tl.where(valid[:, None], y, 0.0).to(tl.bfloat16)


@triton.jit
def _dequant_gather_kv_mxfp8_kernel(
    k_src_ptr,  # fp8 cache rows as u8, row = slot
    v_src_ptr,
    k_sf_ptr,  # SF slabs as u32 (4 packed e8m0), interleaved atom layout
    v_sf_ptr,
    page_table_ptr,  # [B, W] int32 source pages (kernel-page units)
    seq_lens_ptr,  # [B] int32 tokens per request
    first_page_ptr,  # [B] int32 first gathered logical page
    num_pages_ptr,  # [B] int32 gathered pages
    base_page_ptr,  # [B] int32 first scratch page of the request
    k_dst_ptr,  # bf16 scratch rows, row = scratch slot
    v_dst_ptr,
    out_page_table_ptr,  # [B, W] int32
    page_table_stride,
    out_page_table_stride,
    src_row_stride,
    dst_row_stride,
    sf_page_stride,  # nheads * chunks_per_page * 128 (u32 units)
    page_tokens,  # tokens per page of the layer's group (SF layout unit)
    width,
    capacity_pages,
    KERNEL_PAGE: tl.constexpr,
    NHEADS: tl.constexpr,
    PAGES_PER_PROG: tl.constexpr,
    ROWS: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    seq_len = tl.load(seq_lens_ptr + b)
    first = tl.load(first_page_ptr + b)
    count = tl.load(num_pages_ptr + b)
    base = tl.load(base_page_ptr + b)
    rows = tl.arange(0, ROWS)
    d_off = tl.arange(0, 128)
    chunks_per_page = page_tokens // 128
    for j in range(PAGES_PER_PROG):
        i = chunk * PAGES_PER_PROG + j
        if i < width:
            dst_page = base + i - first
            keep = (i >= first) & (i < first + count) & (dst_page < capacity_pages)
            # Pages outside the gathered range point at scratch page 0: the
            # kernels never read them (outside the window or past the length).
            tl.store(
                out_page_table_ptr + b * out_page_table_stride + i,
                tl.where(keep, dst_page, 0),
            )
            if keep:
                src_page = tl.load(page_table_ptr + b * page_table_stride + i).to(
                    tl.int64
                )
                for r0 in range(0, KERNEL_PAGE, ROWS):
                    valid = i * KERNEL_PAGE + r0 + rows < seq_len
                    slot = src_page * KERNEL_PAGE + r0 + rows
                    dst_slot = dst_page.to(tl.int64) * KERNEL_PAGE + r0 + rows
                    page_off = slot % page_tokens
                    row = page_off % 128
                    sf_word = (
                        (slot // page_tokens) * sf_page_stride
                        + (page_off // 128) * 128
                        + (row % 32) * 4
                        + row // 32
                    )
                    for h in tl.static_range(NHEADS):
                        word = sf_word + h * chunks_per_page * 128
                        dst = (
                            dst_slot[:, None] * dst_row_stride
                            + h * 128
                            + d_off[None, :]
                        )
                        k = _dequant_mxfp8_tile(
                            k_src_ptr,
                            k_sf_ptr,
                            slot,
                            word,
                            valid,
                            src_row_stride,
                            h * 128,
                        )
                        tl.store(k_dst_ptr + dst, k)
                        v = _dequant_mxfp8_tile(
                            v_src_ptr,
                            v_sf_ptr,
                            slot,
                            word,
                            valid,
                            src_row_stride,
                            h * 128,
                        )
                        tl.store(v_dst_ptr + dst, v)


def dequant_gather_kv_mxfp8(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_sf: torch.Tensor,
    v_sf: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    first_page: torch.Tensor,
    num_pages: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    out_page_table: torch.Tensor,
    *,
    kernel_page_size: int,
    page_tokens: int,
) -> None:
    """Dequantize the MXFP8 cache pages an attention call reads into BF16 pages.

    Request ``b`` reads logical pages ``[first_page[b], first_page[b] +
    num_pages[b])`` of its ``page_table`` row; they land on consecutive
    scratch pages (requests in batch order) and ``out_page_table`` maps them,
    so a BF16 paged-attention kernel run on ``(k_out, v_out, out_page_table)``
    sees exactly the dequantized cache. Other ``out_page_table`` entries are 0.
    Rows at or past ``seq_lens[b]`` are zero. Pages beyond the scratch
    capacity are not gathered; callers size the scratch for the batch.

    Args:
        k_cache, v_cache: fp8-e4m3 row views ``[slots, H, 128]`` (the views
            ``quantize_store_kv_mxfp8`` writes), slot = page * kernel_page_size + row.
        k_sf, v_sf: e8m0 scale slabs in the interleaved layout of
            ``quantize_store_kv_mxfp8`` for ``page_tokens``.
        page_table: ``[B, W]`` int32 source pages in kernel-page units.
        seq_lens: ``[B]`` int32 tokens per request.
        first_page, num_pages: ``[B]`` int32 gathered page range per request.
        k_out, v_out: BF16 scratch rows ``[scratch_slots, H, 128]``.
        out_page_table: ``[B, W]`` int32 output page table.
        kernel_page_size: Tokens per page-table entry.
        page_tokens: Tokens per page of the layer's group (multiple of 128).
    """
    assert page_tokens % 128 == 0
    if k_cache.dim() != 3 or k_cache.shape[-1] != 128 or v_cache.shape != k_cache.shape:
        raise ValueError(
            f"MXFP8 KV caches hold [slots, heads, 128] rows: "
            f"{tuple(k_cache.shape)} / {tuple(v_cache.shape)}"
        )
    if k_out.dtype != torch.bfloat16 or k_out.shape[1:] != k_cache.shape[1:]:
        raise ValueError(
            f"scratch {tuple(k_out.shape)} {k_out.dtype} must be BF16 rows of "
            f"the cache's {tuple(k_cache.shape[1:])} heads"
        )
    if v_out.shape != k_out.shape or v_out.dtype != k_out.dtype:
        raise ValueError("the value scratch must match the key scratch")
    if page_table.shape != out_page_table.shape:
        raise ValueError("out_page_table must match page_table")
    for t in (k_cache, v_cache, k_out, v_out):
        assert t.stride(-1) == 1 and t.stride(-2) == 128
    b, width = page_table.shape
    if b == 0:
        return
    nheads = k_cache.shape[1]
    base_page = torch.cumsum(num_pages, 0, dtype=torch.int32) - num_pages
    pages_per_prog = 8
    grid = (b, triton.cdiv(width, pages_per_prog))
    _dequant_gather_kv_mxfp8_kernel[grid](
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        k_sf.view(torch.uint8).reshape(-1, 4).view(torch.int32).reshape(-1),
        v_sf.view(torch.uint8).reshape(-1, 4).view(torch.int32).reshape(-1),
        page_table,
        seq_lens,
        first_page,
        num_pages,
        base_page,
        k_out,
        v_out,
        out_page_table,
        page_table.stride(0),
        out_page_table.stride(0),
        k_cache.stride(0),
        k_out.stride(0),
        nheads * (page_tokens // 128) * 128,
        page_tokens,
        width,
        k_out.shape[0] // kernel_page_size,
        KERNEL_PAGE=kernel_page_size,
        NHEADS=nheads,
        PAGES_PER_PROG=pages_per_prog,
        ROWS=32,
    )


# GLM-5 DSA block-split index-K scatter


@triton.jit
def _index_k_scatter_kernel(
    fp8_buf_ptr,  # uint8 flat view of buf
    scale_buf_ptr,  # float32 flat view of buf (aliases fp8_buf_ptr)
    k_fp8_ptr,  # uint8 [tokens, HD]
    k_scale_ptr,  # float32 [tokens, NG]
    loc_ptr,  # int [tokens] local slot index
    write_mask_ptr,
    HAS_WRITE_MASK: tl.constexpr,
    page_bytes,  # fp8 elements per page
    scale_page_off,  # float32 elements per page (page_bytes // 4)
    scale_base_off,  # float32 offset of the scale region ((ps*hd)//4)
    PAGE_SIZE: tl.constexpr,
    HD: tl.constexpr,
    NG: tl.constexpr,
    BLOCK_HD: tl.constexpr,  # next_pow2(HD); masked so HD need not be pow2
    BLOCK_NG: tl.constexpr,  # next_pow2(NG)
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0).to(tl.int64)
    # loc >= 0 makes // and % exact.
    loc = tl.load(loc_ptr + t).to(tl.int64)
    page = loc // PAGE_SIZE
    slot = loc % PAGE_SIZE

    d = tl.arange(0, BLOCK_HD)
    owned = tl.full((), True, tl.int1)
    if HAS_WRITE_MASK:
        owned = tl.load(write_mask_ptr + t).to(tl.int1)
    hd_mask = (d < HD) & owned
    fp8_dst = page * page_bytes + slot * HD + d
    tl.store(
        fp8_buf_ptr + fp8_dst,
        tl.load(k_fp8_ptr + t * HD + d, mask=hd_mask),
        mask=hd_mask,
    )

    g = tl.arange(0, BLOCK_NG)
    ng_mask = (g < NG) & owned
    sc_dst = scale_base_off + page * scale_page_off + slot * NG + g
    tl.store(
        scale_buf_ptr + sc_dst,
        tl.load(k_scale_ptr + t * NG + g, mask=ng_mask),
        mask=ng_mask,
    )


def index_k_block_split_scatter(
    buf: torch.Tensor,
    index_k_fp8: torch.Tensor,
    index_k_scale: torch.Tensor,
    loc: torch.Tensor,
    *,
    page_size: int,
    head_dim: int,
    group_size: int,
    write_mask: torch.Tensor | None,
) -> None:
    """Scatter FP8 index-K rows + scales into the block-split paged buffer.

    Byte-exact single-launch equivalent of two ``index_put`` writes through
    the block-split ``as_strided`` views (see
    ``DSATokenToKVPool._index_k_block_views``). The ``(page, slot_in_page) =
    (loc // page_size, loc % page_size)`` mapping is derived per token inside
    the kernel, so callers pass raw cache locations.

    Args:
        buf: uint8 slot matrix or paged byte view. Pages may have padding
            between them; bytes within each page must be contiguous.
        index_k_fp8: ``[tokens, head_dim]`` FP8 values.
        index_k_scale: ``[tokens, num_groups]`` scale words in the plane's
            encoding (``kvcache/index_k_scale.py``): float32 scales, or the
            int32 UE8M0 words of a Blackwell plane.
        loc: ``[tokens]`` non-negative int global slot indices (any integer
            dtype).
        write_mask: Required explicit ownership mask, or None to write all rows.
            False entries suppress both source loads and destination writes.
        page_size, head_dim, group_size: layout; ``num_groups = head_dim //
            group_size``.

    Returns:
        None; ``buf`` is written in place.
    """
    tokens = index_k_fp8.shape[0]
    if write_mask is not None and (
        write_mask.shape != (tokens,)
        or write_mask.dtype != torch.bool
        or write_mask.device != loc.device
    ):
        raise ValueError("Index-K write mask must be bool [tokens] on the slot device")
    if tokens == 0:
        return
    ng = head_dim // group_size
    row_bytes = head_dim + ng * 4
    page_bytes = page_size * row_bytes
    if buf.ndim == 3:
        buf = buf.view(buf.shape[0], -1)
    if buf.dtype != torch.uint8 or buf.ndim != 2 or buf.stride(-1) != 1:
        raise ValueError("Index-K cache must be a uint8 slot or page matrix")
    if buf.shape[1] == row_bytes and buf.is_contiguous():
        if buf.shape[0] % page_size:
            raise ValueError("Index-K slot count must contain whole pages")
    elif buf.shape[1] == page_bytes and buf.stride(0) >= page_bytes:
        page_bytes = buf.stride(0)
    else:
        raise ValueError("Index-K cache requires dense rows within each page")
    if buf.storage_offset() % 4 or page_bytes % 4:
        raise ValueError("Index-K pages must be float32 aligned")

    if index_k_scale.dtype not in (torch.float32, torch.int32):
        raise ValueError(
            f"index-K scale words are float32 or int32, got {index_k_scale.dtype}"
        )
    fp8_buf = buf
    scale_buf = buf.view(index_k_scale.dtype)  # aliases the same storage
    k_fp8 = index_k_fp8.reshape(-1, head_dim).contiguous().view(torch.uint8)
    k_scale = index_k_scale.reshape(-1, ng).contiguous()

    use_pdl = _use_pdl(None)
    _index_k_scatter_kernel[(tokens,)](
        fp8_buf,
        scale_buf,
        k_fp8,
        k_scale,
        loc.reshape(-1),
        write_mask,
        write_mask is not None,
        page_bytes,
        page_bytes // 4,
        (page_size * head_dim) // 4,
        PAGE_SIZE=page_size,
        HD=head_dim,
        NG=ng,
        BLOCK_HD=_next_power_of_two(head_dim),
        BLOCK_NG=_next_power_of_two(ng),
        ENABLE_PDL=use_pdl,
        **({"launch_pdl": True} if use_pdl else {}),
    )


# Kimi-K3.1 DSA bf16 index-K write with the key LayerNorm


@triton.jit
def _index_k_layernorm_scatter_kernel(
    buf_ptr,  # bf16 [slots, HD] plane
    x_ptr,  # [tokens, HD] pre-norm keys, unit inner stride
    weight_ptr,  # [HD] LayerNorm weight
    bias_ptr,  # [HD] LayerNorm bias
    loc_ptr,  # int [tokens] slot index
    write_mask_ptr,
    x_row_stride,
    buf_row_stride,
    eps,
    HAS_WRITE_MASK: tl.constexpr,
    HD: tl.constexpr,
    BLOCK_HD: tl.constexpr,  # next_pow2(HD); masked so HD need not be pow2
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BLOCK_HD)
    hd_mask = d < HD
    x = tl.load(x_ptr + t * x_row_stride + d, mask=hd_mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / HD
    centered = tl.where(hd_mask, x - mean, 0.0)
    rstd = 1.0 / tl.sqrt(tl.sum(centered * centered, axis=0) / HD + eps)
    weight = tl.load(weight_ptr + d, mask=hd_mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + d, mask=hd_mask, other=0.0).to(tl.float32)
    y = centered * rstd * weight + bias

    store_mask = hd_mask
    if HAS_WRITE_MASK:
        store_mask = store_mask & tl.load(write_mask_ptr + t).to(tl.int1)
    loc = tl.load(loc_ptr + t).to(tl.int64)
    tl.store(
        buf_ptr + loc * buf_row_stride + d,
        y.to(buf_ptr.dtype.element_ty),
        mask=store_mask,
    )


def index_k_layernorm_scatter(
    buf: torch.Tensor,
    index_k: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    loc: torch.Tensor,
    *,
    eps: float,
    write_mask: torch.Tensor | None,
) -> None:
    """LayerNorm pre-norm index keys into a bf16 index-K plane in one launch.

    Equivalent to ``buf[loc] = layer_norm(index_k.float(), weight, bias,
    eps).to(buf.dtype)``: statistics and affine run in FP32 and only the
    normalized row is rounded.

    Args:
        buf: ``[slots, head_dim]`` bf16 plane with unit inner stride.
        index_k: ``[tokens, head_dim]`` pre-norm keys with unit inner stride;
            the row stride may be padded (a view of a wider projection).
        weight: ``[head_dim]`` LayerNorm weight.
        bias: ``[head_dim]`` LayerNorm bias.
        loc: ``[tokens]`` non-negative integer slot indices (any integer
            dtype).
        eps: Positive LayerNorm epsilon.
        write_mask: Optional bool ``[tokens]`` ownership mask; False rows are
            not written. None writes every row.

    Returns:
        None; ``buf`` is written in place.
    """
    tokens = index_k.shape[0]
    if buf.dtype != torch.bfloat16 or buf.ndim != 2 or buf.stride(-1) != 1:
        raise ValueError("Index-K plane must be a bf16 [slots, head_dim] matrix")
    head_dim = buf.shape[1]
    if index_k.ndim != 2 or index_k.shape[1] != head_dim or index_k.stride(-1) != 1:
        raise ValueError(
            f"index_k must be [tokens, {head_dim}] with unit inner stride, got "
            f"shape {tuple(index_k.shape)} strides {tuple(index_k.stride())}"
        )
    if weight.shape != (head_dim,) or bias.shape != (head_dim,):
        raise ValueError(f"LayerNorm weight and bias must be [{head_dim}]")
    if loc.numel() != tokens:
        raise ValueError(f"loc must hold {tokens} slots, got {loc.numel()}")
    if write_mask is not None and (
        write_mask.shape != (tokens,)
        or write_mask.dtype != torch.bool
        or write_mask.device != loc.device
    ):
        raise ValueError("Index-K write mask must be bool [tokens] on the slot device")
    if tokens == 0:
        return
    use_pdl = _use_pdl(None)
    _index_k_layernorm_scatter_kernel[(tokens,)](
        buf,
        index_k,
        weight.contiguous(),
        bias.contiguous(),
        loc.reshape(-1),
        write_mask,
        index_k.stride(0),
        buf.stride(0),
        float(eps),
        HAS_WRITE_MASK=write_mask is not None,
        HD=head_dim,
        BLOCK_HD=_next_power_of_two(head_dim),
        ENABLE_PDL=use_pdl,
        num_warps=1,
        **({"launch_pdl": True} if use_pdl else {}),
    )


@triton.jit
def _index_k_layernorm_fp8_scatter_row(
    fp8_buf_ptr,  # uint8 flat view of the paged plane
    scale_buf_ptr,  # float32 (int32 for MXFP4) flat view of the same storage
    x_ptr,  # [tokens, HD] pre-norm keys, unit inner stride
    weight_ptr,  # [HD] LayerNorm weight
    bias_ptr,  # [HD] LayerNorm bias
    loc_ptr,  # int [tokens] slot index
    write_mask_ptr,
    t,  # int64 row
    x_row_stride,
    page_bytes,  # bytes per page (page stride)
    scale_base_off,  # 4-byte offset of a page's scales (code bytes // 4)
    eps,
    HAS_WRITE_MASK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HD: tl.constexpr,
    GROUP: tl.constexpr,
    NG: tl.constexpr,
    BLOCK_NG: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MXFP4: tl.constexpr,
    UE8M0: tl.constexpr,
):
    tl.static_assert(not MXFP4 or (HD == 128 and GROUP == 32))
    g = tl.arange(0, BLOCK_NG)[:, None]
    c = tl.arange(0, GROUP)[None, :]
    d = g * GROUP + c
    mask = g < NG
    x = tl.load(x_ptr + t * x_row_stride + d, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(tl.sum(x, axis=1), axis=0) / HD
    centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(tl.sum(centered * centered, axis=1), axis=0) / HD
    rstd = 1.0 / tl.sqrt(var + eps)
    weight = tl.load(weight_ptr + d, mask=mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + d, mask=mask, other=0.0).to(tl.float32)
    # The keys are model-dtype rows before they are quantized.
    y = (centered * rstd * weight + bias).to(x_ptr.dtype.element_ty).to(tl.float32)

    write = True
    if HAS_WRITE_MASK:
        write = tl.load(write_mask_ptr + t).to(tl.int1)
    loc = tl.load(loc_ptr + t).to(tl.int64)
    page = loc // PAGE_SIZE
    slot = loc % PAGE_SIZE
    if MXFP4:
        # DSV4.1's index codec: UE8M0 2**ceil(log2(amax / 6)) per 32 elements.
        grouped = tl.reshape(y, (1, NG, GROUP))
        amax = tl.maximum(tl.max(tl.abs(grouped), 2), 6 * 2.0**-126)
        packed, exponent = _mxfp4_index_rows(grouped, tl.div_rn(amax, 6.0), 1)
        tl.store(
            fp8_buf_ptr
            + page * page_bytes
            + slot * (HD // 2)
            + tl.arange(0, HD // 2)[None, :],
            packed,
            mask=write,
        )
        tl.store(
            scale_buf_ptr
            + page * (page_bytes // 4)
            + scale_base_off
            + slot
            + tl.arange(0, 1),
            _ue8m0_word(exponent),
            mask=write,
        )
    else:
        scale = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-10) / FP8_MAX
        # The plane's scale-word encoding (kvcache/index_k_scale.py).
        scale, word = index_k_scale_word(scale, UE8M0)
        codes = tl.clamp(y / scale[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
        store_mask = mask & write
        tl.store(
            fp8_buf_ptr + page * page_bytes + slot * HD + d,
            codes.to(tl.uint8, bitcast=True),
            mask=store_mask,
        )
        tl.store(
            scale_buf_ptr + page * (page_bytes // 4) + scale_base_off + slot * NG + g,
            word[:, None],
            mask=store_mask,
        )


@cached_launch
@triton.jit
def _index_k_layernorm_fp8_scatter_kernel(
    fp8_buf_ptr,
    scale_buf_ptr,
    x_ptr,
    weight_ptr,
    bias_ptr,
    loc_ptr,
    write_mask_ptr,
    x_row_stride,
    page_bytes,
    scale_base_off,
    eps,
    HAS_WRITE_MASK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HD: tl.constexpr,
    GROUP: tl.constexpr,
    NG: tl.constexpr,
    BLOCK_NG: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MXFP4: tl.constexpr,
    UE8M0: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    _index_k_layernorm_fp8_scatter_row(
        fp8_buf_ptr,
        scale_buf_ptr,
        x_ptr,
        weight_ptr,
        bias_ptr,
        loc_ptr,
        write_mask_ptr,
        tl.program_id(0).to(tl.int64),
        x_row_stride,
        page_bytes,
        scale_base_off,
        eps,
        HAS_WRITE_MASK,
        PAGE_SIZE,
        HD,
        GROUP,
        NG,
        BLOCK_NG,
        FP8_MAX,
        MXFP4,
        UE8M0,
    )


def _index_k_layernorm_fp8_scatter_args(
    buf: torch.Tensor,
    index_k: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    loc: torch.Tensor,
    *,
    eps: float,
    page_size: int,
    group_size: int,
    write_mask: torch.Tensor | None,
    index_k_format: str = "fp8_scaled",
) -> tuple[tuple, dict[str, object]]:
    """Validate an :func:`index_k_layernorm_fp8_scatter` write (same arguments).

    Returns ``(args, constexprs)``: the runtime arguments and the constexprs
    ``_index_k_layernorm_fp8_scatter_kernel`` takes for it.
    """
    if index_k_format not in ("fp8_scaled", "mxfp4"):
        raise ValueError(f"unsupported index_k_format {index_k_format!r}")
    mxfp4 = index_k_format == "mxfp4"
    tokens = index_k.shape[0]
    head_dim = index_k.shape[1] if index_k.ndim == 2 else -1
    if index_k.ndim != 2 or index_k.stride(-1) != 1:
        raise ValueError(
            f"index_k must be [tokens, head_dim] with unit inner stride, got "
            f"shape {tuple(index_k.shape)} strides {tuple(index_k.stride())}"
        )
    if group_size <= 0 or head_dim % group_size or group_size & (group_size - 1):
        raise ValueError(
            f"group_size {group_size} must be a power of two dividing {head_dim}"
        )
    if weight.shape != (head_dim,) or bias.shape != (head_dim,):
        raise ValueError(f"LayerNorm weight and bias must be [{head_dim}]")
    if loc.numel() != tokens:
        raise ValueError(f"loc must hold {tokens} slots, got {loc.numel()}")
    if write_mask is not None and (
        write_mask.shape != (tokens,)
        or write_mask.dtype != torch.bool
        or write_mask.device != loc.device
    ):
        raise ValueError("Index-K write mask must be bool [tokens] on the slot device")
    if mxfp4 and (head_dim != 128 or group_size != 32):
        raise ValueError("mxfp4 index keys need head_dim 128 and group_size 32")
    ng = head_dim // group_size
    code_bytes = head_dim // 2 if mxfp4 else head_dim
    row_bytes = code_bytes + (4 if mxfp4 else ng * 4)
    page_bytes = page_size * row_bytes
    if buf.ndim == 3:
        buf = buf.view(buf.shape[0], -1)
    if buf.dtype != torch.uint8 or buf.ndim != 2 or buf.stride(-1) != 1:
        raise ValueError("Index-K cache must be a uint8 slot or page matrix")
    if buf.shape[1] == row_bytes and buf.is_contiguous():
        if buf.shape[0] % page_size:
            raise ValueError("Index-K slot count must contain whole pages")
    elif buf.shape[1] == page_bytes and buf.stride(0) >= page_bytes:
        page_bytes = buf.stride(0)
    else:
        raise ValueError("Index-K cache requires dense rows within each page")
    if buf.storage_offset() % 4 or page_bytes % 4:
        raise ValueError("Index-K pages must be float32 aligned")
    args = (
        buf,
        # Scale words are stored as int32 in every encoding.
        buf.view(torch.int32),
        index_k,
        weight.contiguous(),
        bias.contiguous(),
        loc.reshape(-1),
        write_mask,
        index_k.stride(0),
        page_bytes,
        (page_size * code_bytes) // 4,
        float(eps),
    )
    constexprs = {
        "HAS_WRITE_MASK": write_mask is not None,
        "PAGE_SIZE": page_size,
        "HD": head_dim,
        "GROUP": group_size,
        "NG": ng,
        "BLOCK_NG": _next_power_of_two(ng),
        "FP8_MAX": float(torch.finfo(torch.float8_e4m3fn).max),
        "MXFP4": mxfp4,
        "UE8M0": not mxfp4 and index_k_scale_ue8m0(),
    }
    return args, constexprs


@triton.jit
def _quantize_index_k_rows_kernel(
    x_ptr,
    codes_ptr,
    words_ptr,
    x_row_stride,
    HD: tl.constexpr,
    GROUP: tl.constexpr,
    NG: tl.constexpr,
    BLOCK_NG: tl.constexpr,
    FP8_MAX: tl.constexpr,
    UE8M0: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0).to(tl.int64)
    g = tl.arange(0, BLOCK_NG)[:, None]
    c = tl.arange(0, GROUP)[None, :]
    d = g * GROUP + c
    mask = g < NG
    y = tl.load(x_ptr + t * x_row_stride + d, mask=mask, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-10) / FP8_MAX
    scale, word = index_k_scale_word(scale, UE8M0)
    codes = tl.clamp(y / scale[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
    tl.store(codes_ptr + t * HD + d, codes, mask=mask)
    tl.store(words_ptr + t * NG + g, word[:, None], mask=mask)


def quantize_index_k_rows(
    index_k: torch.Tensor, *, group_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize index keys to ``fp8_scaled`` rows in the plane's encoding.

    Each ``group_size`` group gets the scale ``max(amax, 1e-10) / 448``, in
    the scale-word encoding of this GPU's planes (``kvcache/index_k_scale.py``),
    and the E4M3 codes of the clamped quotient: the rows
    ``index_k_layernorm_fp8_scatter`` writes for already normalized keys, as
    ``index_k_block_split_scatter`` takes them.

    Args:
        index_k: ``[tokens, head_dim]`` keys with unit inner stride.
        group_size: Elements per scale; a power of two dividing ``head_dim``.

    Returns:
        ``[tokens, head_dim]`` E4M3 codes and ``[tokens, head_dim //
        group_size]`` scale words (float32 scales, or int32 UE8M0 words).
    """
    tokens, head_dim = index_k.shape
    if index_k.ndim != 2 or index_k.stride(-1) != 1:
        raise ValueError("index_k must be [tokens, head_dim] with unit inner stride")
    if group_size <= 0 or head_dim % group_size or group_size & (group_size - 1):
        raise ValueError(
            f"group_size {group_size} must be a power of two dividing {head_dim}"
        )
    ng = head_dim // group_size
    codes = torch.empty(
        (tokens, head_dim), dtype=torch.float8_e4m3fn, device=index_k.device
    )
    words = torch.empty(
        (tokens, ng), dtype=index_k_scale_dtype(), device=index_k.device
    )
    if tokens:
        use_pdl = _use_pdl(None)
        _quantize_index_k_rows_kernel[(tokens,)](
            index_k,
            codes,
            words.view(torch.int32),
            index_k.stride(0),
            HD=head_dim,
            GROUP=group_size,
            NG=ng,
            BLOCK_NG=_next_power_of_two(ng),
            FP8_MAX=float(torch.finfo(torch.float8_e4m3fn).max),
            UE8M0=index_k_scale_ue8m0(),
            ENABLE_PDL=use_pdl,
            num_warps=1,
            **({"launch_pdl": True} if use_pdl else {}),
        )
    return codes, words


def index_k_layernorm_fp8_scatter(
    buf: torch.Tensor,
    index_k: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    loc: torch.Tensor,
    *,
    eps: float,
    page_size: int,
    group_size: int,
    write_mask: torch.Tensor | None,
    index_k_format: str = "fp8_scaled",
) -> None:
    """LayerNorm pre-norm index keys and write them as fp8_scaled rows.

    One launch equivalent of ``index_k_block_split_scatter(buf,
    *quantize_index_k_rows(ln(x)), loc, ...)`` where ``ln`` is the FP32
    LayerNorm rounded to ``index_k``'s dtype: each ``group_size`` group gets
    the scale ``max(amax, 1e-10) / 448`` in the plane's encoding
    (``kvcache/index_k_scale.py``) and the E4M3 codes of the clamped quotient.

    Args:
        buf: uint8 ``index_k_block_split_scatter`` plane: a ``[slots,
            row_bytes]`` slot matrix or a ``[pages, page_bytes]`` page view
            whose pages may sit further apart.
        index_k: ``[tokens, head_dim]`` pre-norm keys with unit inner stride;
            the row stride may be padded.
        weight: ``[head_dim]`` LayerNorm weight.
        bias: ``[head_dim]`` LayerNorm bias.
        loc: ``[tokens]`` non-negative integer slot indices.
        eps: Positive LayerNorm epsilon.
        page_size: Rows per page of the plane.
        group_size: Elements per scale; divides ``head_dim``.
        write_mask: Optional bool ``[tokens]`` ownership mask; False rows are
            not written. None writes every row.
        index_k_format: ``"fp8_scaled"``, or ``"mxfp4"`` for DSV4.1's index
            codec: 64 nibble-packed E2M1 code bytes per row (even element in
            the low nibble) and then each row's four UE8M0 exponents of
            ``2**ceil(log2(max(amax, 6 * 2**-126) / 6))``. mxfp4 needs
            ``head_dim`` 128 and ``group_size`` 32.

    Returns:
        None; ``buf`` is written in place.
    """
    args, constexprs = _index_k_layernorm_fp8_scatter_args(
        buf,
        index_k,
        weight,
        bias,
        loc,
        eps=eps,
        page_size=page_size,
        group_size=group_size,
        write_mask=write_mask,
        index_k_format=index_k_format,
    )
    if index_k.shape[0] == 0:
        return
    use_pdl = _use_pdl(None)
    _index_k_layernorm_fp8_scatter_kernel[(index_k.shape[0],)](
        *args,
        **constexprs,
        ENABLE_PDL=use_pdl,
        num_warps=1,
        **({"launch_pdl": True} if use_pdl else {}),
    )


@triton.jit
def _layernorm_rope_values(
    x_row,  # pointer to one pre-norm key row
    weight_ptr,
    bias_ptr,
    d,  # element indices, any shape
    mask,
    mean,
    rstd,
):
    """The LayerNorm of a row's elements ``d``, rounded to the row's dtype."""
    x = tl.load(x_row + d, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + d, mask=mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + d, mask=mask, other=0.0).to(tl.float32)
    return ((x - mean) * rstd * weight + bias).to(x_row.dtype.element_ty).to(tl.float32)


@triton.jit
def _rope_partners(d, ROT: tl.constexpr, IS_NEOX: tl.constexpr):
    """For lane ``d`` of a ``ROT``-wide rotation: its partner lane, the sign
    of the partner's term, and its cos/sin column, as ``_rope_apply_kernel``
    pairs them."""
    HALF: tl.constexpr = ROT // 2
    if IS_NEOX:
        first = d < HALF
        partner = tl.where(first, d + HALF, d - HALF)
        column = tl.where(first, d, d - HALF)
    else:
        first = (d % 2) == 0
        partner = tl.where(first, d + 1, d - 1)
        column = d // 2
    return partner, tl.where(first, -1.0, 1.0), column


# Query heads per program of the rotating write: one key program and the
# query's head blocks per token run side by side (4 heads measured faster than
# 2, 8 and 16 with the query quantized, and tied unquantized).
_ROTATING_WRITE_QUERY_HEAD_BLOCK = 4


@triton.jit
def _rotate_index_query_heads(
    q_ptr,
    q_out_ptr,
    q_scale_ptr,
    cos_sin,
    t,
    first_head,
    q_stride_t,
    q_stride_h,
    q_out_stride_t,
    q_out_stride_h,
    HD: tl.constexpr,
    ROT: tl.constexpr,
    IS_NEOX: tl.constexpr,
    Q_HEADS: tl.constexpr,
    Q_HEAD_BLOCK: tl.constexpr,
    QUANTIZE_QUERY: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    """Query row ``t``'s heads from ``first_head``, exactly as
    _rope_apply_kernel rotates them; quantized with ``QUANTIZE_QUERY``."""
    HALF: tl.constexpr = ROT // 2
    heads = first_head + tl.arange(0, Q_HEAD_BLOCK)[:, None]
    q_row = q_ptr + t * q_stride_t + heads * q_stride_h
    q_out_row = q_out_ptr + t * q_out_stride_t + heads * q_out_stride_h
    if QUANTIZE_QUERY:
        # Every lane: the rotated ones, then quantize_fp8's token-group
        # quantization of each head (max(amax, 1e-10) / 448, divided).
        lanes = tl.arange(0, HD)[None, :]
        rotary_lanes = lanes < ROT
        partner, sign, column = _rope_partners(lanes, ROT, IS_NEOX)
        cos = tl.load(cos_sin + column, mask=rotary_lanes, other=0.0).to(tl.float32)
        sin = tl.load(cos_sin + HALF + column, mask=rotary_lanes, other=0.0).to(
            tl.float32
        )
        q = tl.load(q_row + lanes)
        q_partner = tl.load(q_row + partner, mask=rotary_lanes, other=0.0)
        rotated = tl.fma(q.to(tl.float32), cos, sign * (q_partner.to(tl.float32) * sin))
        q_values = tl.where(
            rotary_lanes, rotated.to(q.dtype).to(tl.float32), q.to(tl.float32)
        )
        q_scale = tl.maximum(tl.max(tl.abs(q_values), axis=1), 1e-10) / FP8_MAX
        q_codes = tl.clamp(q_values / q_scale[:, None], -FP8_MAX, FP8_MAX)
        tl.store(q_out_row + lanes, q_codes.to(q_out_ptr.dtype.element_ty))
        tl.store(q_scale_ptr + t * Q_HEADS + heads, q_scale[:, None])
    else:
        lanes = tl.arange(0, ROT)[None, :]
        partner, sign, column = _rope_partners(lanes, ROT, IS_NEOX)
        cos = tl.load(cos_sin + column).to(tl.float32)
        sin = tl.load(cos_sin + HALF + column).to(tl.float32)
        q = tl.load(q_row + lanes)
        rotated = tl.fma(
            q.to(tl.float32),
            cos,
            sign * (tl.load(q_row + partner).to(tl.float32) * sin),
        )
        tl.store(q_out_row + lanes, rotated.to(q.dtype))


@triton.jit
def _index_k_layernorm_rope_fp8_scatter_kernel(
    fp8_buf_ptr,
    scale_buf_ptr,
    x_ptr,
    weight_ptr,
    bias_ptr,
    loc_ptr,
    write_mask_ptr,
    positions_ptr,
    cos_sin_ptr,
    q_ptr,
    q_out_ptr,
    q_scale_ptr,
    x_row_stride,
    q_stride_t,
    q_stride_h,
    q_out_stride_t,
    q_out_stride_h,
    cos_sin_stride,
    page_bytes,
    scale_base_off,
    eps,
    HAS_WRITE_MASK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HD: tl.constexpr,
    GROUP: tl.constexpr,
    NG: tl.constexpr,
    BLOCK_NG: tl.constexpr,
    ROT: tl.constexpr,
    IS_NEOX: tl.constexpr,
    Q_HEADS: tl.constexpr,
    Q_HEAD_BLOCK: tl.constexpr,
    QUANTIZE_QUERY: tl.constexpr,
    FP8_MAX: tl.constexpr,
    UE8M0: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Program ``(t, 0)``: key row ``t`` through LayerNorm, RoPE of its first
    ``ROT`` lanes, FP8 quantization and the scatter into its slot. Program
    ``(t, b)``, ``b >= 1``: query row ``t``'s heads ``[(b - 1) *
    Q_HEAD_BLOCK, b * Q_HEAD_BLOCK)`` with their first ``ROT`` lanes rotated,
    or, with ``QUANTIZE_QUERY``, rotated and quantized to E4M3 with one FP32
    scale each (``q_scale_ptr``, ``[tokens, Q_HEADS]``)."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    pos = tl.load(positions_ptr + t).to(tl.int64)
    cos_sin = cos_sin_ptr + pos * cos_sin_stride
    HALF: tl.constexpr = ROT // 2
    if part > 0:
        _rotate_index_query_heads(
            q_ptr,
            q_out_ptr,
            q_scale_ptr,
            cos_sin,
            t,
            (part - 1) * Q_HEAD_BLOCK,
            q_stride_t,
            q_stride_h,
            q_out_stride_t,
            q_out_stride_h,
            HD,
            ROT,
            IS_NEOX,
            Q_HEADS,
            Q_HEAD_BLOCK,
            QUANTIZE_QUERY,
            FP8_MAX,
        )
        return
    # The key: index_k_layernorm_fp8_scatter's LayerNorm, then the rotation.
    g = tl.arange(0, BLOCK_NG)[:, None]
    c = tl.arange(0, GROUP)[None, :]
    d = g * GROUP + c
    mask = g < NG
    x_row = x_ptr + t * x_row_stride
    x = tl.load(x_row + d, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(tl.sum(x, axis=1), axis=0) / HD
    centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(tl.sum(centered * centered, axis=1), axis=0) / HD
    rstd = 1.0 / tl.sqrt(var + eps)
    y = _layernorm_rope_values(x_row, weight_ptr, bias_ptr, d, mask, mean, rstd)
    rotary = mask & (d < ROT)
    key_partner, key_sign, key_column = _rope_partners(d, ROT, IS_NEOX)
    key_cos = tl.load(cos_sin + key_column, mask=rotary, other=0.0).to(tl.float32)
    key_sin = tl.load(cos_sin + HALF + key_column, mask=rotary, other=0.0).to(
        tl.float32
    )
    y_partner = _layernorm_rope_values(
        x_row, weight_ptr, bias_ptr, key_partner, rotary, mean, rstd
    )
    # The rotated keys are model-dtype rows before they are quantized.
    y_rotated = (
        tl.fma(y, key_cos, key_sign * (y_partner * key_sin))
        .to(x_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    y = tl.where(rotary, y_rotated, y)

    write = True
    if HAS_WRITE_MASK:
        write = tl.load(write_mask_ptr + t).to(tl.int1)
    loc = tl.load(loc_ptr + t).to(tl.int64)
    page = loc // PAGE_SIZE
    slot = loc % PAGE_SIZE
    scale = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-10) / FP8_MAX
    # The plane's scale-word encoding (kvcache/index_k_scale.py).
    scale, word = index_k_scale_word(scale, UE8M0)
    codes = tl.clamp(y / scale[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
    store_mask = mask & write
    tl.store(
        fp8_buf_ptr + page * page_bytes + slot * HD + d,
        codes.to(tl.uint8, bitcast=True),
        mask=store_mask,
    )
    tl.store(
        scale_buf_ptr + page * (page_bytes // 4) + scale_base_off + slot * NG + g,
        word[:, None],
        mask=store_mask,
    )


def index_k_layernorm_rope_fp8_scatter(
    buf: torch.Tensor,
    index_k: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    loc: torch.Tensor,
    *,
    eps: float,
    page_size: int,
    group_size: int,
    write_mask: torch.Tensor | None,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    query: torch.Tensor,
    query_out: torch.Tensor,
) -> torch.Tensor:
    """LayerNorm and rotate pre-norm index keys, write them as fp8_scaled
    rows, and rotate the same rows' index queries, in one launch.

    The plane receives the bytes ``index_k_layernorm_fp8_scatter`` writes for
    the keys after the LayerNorm (FP32, rounded to ``index_k``'s dtype) and
    then the rotation ``apply_rope`` applies to their first ``rotary_dim``
    lanes (FP32, rounded again); ``query_out`` receives ``query`` with the
    first ``rotary_dim`` lanes of every head rotated as ``apply_rope`` rotates
    them (the remaining lanes are not written, so ``query_out`` may be
    ``query``).

    Args:
        buf, index_k, weight, bias, loc, eps, page_size, group_size,
            write_mask: As for :func:`index_k_layernorm_fp8_scatter` with an
            ``fp8_scaled`` plane; ``write_mask`` gates the key write only.
        positions: ``[tokens]`` int32 or int64 token positions.
        cos_sin_cache: ``[max_position, rotary_dim]`` concat(cos, sin) rows,
            ``rotary_dim`` even, a power of two and at most ``head_dim``.
        is_neox: Half-split pairs when True, interleaved pairs when False.
        query: ``[tokens, heads, head_dim]`` index queries in ``index_k``'s
            dtype, ``heads`` a power of two, unit inner stride.
        query_out: Same shape and dtype as ``query``; may alias it.

    Returns:
        ``query_out``.
    """
    if (
        query_out.shape != query.shape
        or query_out.dtype != query.dtype
        or query_out.stride(-1) != 1
    ):
        raise ValueError("query_out must match query's shape and dtype")
    _launch_index_k_layernorm_rope_fp8_scatter(
        buf,
        index_k,
        weight,
        bias,
        loc,
        eps=eps,
        page_size=page_size,
        group_size=group_size,
        write_mask=write_mask,
        positions=positions,
        cos_sin_cache=cos_sin_cache,
        is_neox=is_neox,
        query=query,
        query_out=query_out,
        query_scales_out=None,
    )
    return query_out


def index_k_layernorm_rope_fp8_scatter_and_quantize_query(
    buf: torch.Tensor,
    index_k: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    loc: torch.Tensor,
    *,
    eps: float,
    page_size: int,
    group_size: int,
    write_mask: torch.Tensor | None,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    query: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`index_k_layernorm_rope_fp8_scatter` that hands back the rotated
    index queries quantized to FP8 E4M3 instead, in the same launch.

    Each head of the rotated query (the BF16 values
    :func:`index_k_layernorm_rope_fp8_scatter` writes) is quantized as the
    Triton ``quantize_fp8(..., granularity="token_group",
    group_size=head_dim)`` quantizes it on its division path: scale
    ``max(amax, 1e-10) / 448`` in FP32, codes ``RNE(clamp(x / scale))``, with
    Triton's FP32 division (correctly rounded on AMD, approximate on NVIDIA).
    Every row's codes and scale depend on that row alone.

    Args:
        As for :func:`index_k_layernorm_rope_fp8_scatter`, without
        ``query_out``.

    Returns:
        ``[tokens, heads, head_dim]`` E4M3 queries and contiguous FP32
        ``[tokens, heads]`` scales.
    """
    tokens, heads = query.shape[:2] if query.ndim == 3 else (0, 0)
    query_out = torch.empty(query.shape, dtype=torch.float8_e4m3fn, device=query.device)
    query_scales = torch.empty(
        (tokens, heads), dtype=torch.float32, device=query.device
    )
    _launch_index_k_layernorm_rope_fp8_scatter(
        buf,
        index_k,
        weight,
        bias,
        loc,
        eps=eps,
        page_size=page_size,
        group_size=group_size,
        write_mask=write_mask,
        positions=positions,
        cos_sin_cache=cos_sin_cache,
        is_neox=is_neox,
        query=query,
        query_out=query_out,
        query_scales_out=query_scales,
    )
    return query_out, query_scales


def _launch_index_k_layernorm_rope_fp8_scatter(
    buf: torch.Tensor,
    index_k: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    loc: torch.Tensor,
    *,
    eps: float,
    page_size: int,
    group_size: int,
    write_mask: torch.Tensor | None,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    query: torch.Tensor,
    query_out: torch.Tensor,
    query_scales_out: torch.Tensor | None,
) -> None:
    # query_scales_out selects the quantizing form: query_out then holds E4M3.
    args, constexprs = _index_k_layernorm_fp8_scatter_args(
        buf,
        index_k,
        weight,
        bias,
        loc,
        eps=eps,
        page_size=page_size,
        group_size=group_size,
        write_mask=write_mask,
    )
    tokens, head_dim = index_k.shape
    rotary_dim = cos_sin_cache.shape[-1]
    if (
        cos_sin_cache.ndim != 2
        or cos_sin_cache.stride(-1) != 1
        or rotary_dim % 2
        or rotary_dim & (rotary_dim - 1)
        or rotary_dim > head_dim
    ):
        raise ValueError(
            "cos_sin_cache must be [positions, rotary_dim] with a unit inner "
            f"stride and an even power-of-two rotary_dim <= {head_dim}, got "
            f"{tuple(cos_sin_cache.shape)}"
        )
    if positions.shape != (tokens,) or positions.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError(f"positions must be int32 or int64 [{tokens}]")
    heads = query.shape[1] if query.ndim == 3 else -1
    if (
        query.ndim != 3
        or query.shape[0] != tokens
        or query.shape[2] != head_dim
        or heads & (heads - 1)
        or query.stride(-1) != 1
        or query.dtype != index_k.dtype
    ):
        raise ValueError(
            f"query must be [{tokens}, power-of-two heads, {head_dim}] "
            f"{index_k.dtype} with unit inner stride, got {query.dtype} "
            f"{tuple(query.shape)} strides {tuple(query.stride())}"
        )
    if constexprs["MXFP4"]:
        raise ValueError("the rotated index-K write takes an fp8_scaled plane")
    if tokens == 0:
        return
    (
        buf_u8,
        buf_words,
        keys,
        weight,
        bias,
        loc,
        write_mask,
        key_stride,
        page_bytes,
        scale_base_off,
        eps,
    ) = args
    head_block = min(heads, _ROTATING_WRITE_QUERY_HEAD_BLOCK)
    use_pdl = _use_pdl(None)
    _index_k_layernorm_rope_fp8_scatter_kernel[(tokens, 1 + heads // head_block)](
        buf_u8,
        buf_words,
        keys,
        weight,
        bias,
        loc,
        write_mask,
        positions,
        cos_sin_cache,
        query,
        query_out,
        query_out if query_scales_out is None else query_scales_out,
        key_stride,
        query.stride(0),
        query.stride(1),
        query_out.stride(0),
        query_out.stride(1),
        cos_sin_cache.stride(0),
        page_bytes,
        scale_base_off,
        eps,
        HAS_WRITE_MASK=constexprs["HAS_WRITE_MASK"],
        PAGE_SIZE=constexprs["PAGE_SIZE"],
        HD=constexprs["HD"],
        GROUP=constexprs["GROUP"],
        NG=constexprs["NG"],
        BLOCK_NG=constexprs["BLOCK_NG"],
        ROT=rotary_dim,
        IS_NEOX=bool(is_neox),
        Q_HEADS=heads,
        Q_HEAD_BLOCK=head_block,
        QUANTIZE_QUERY=query_scales_out is not None,
        FP8_MAX=constexprs["FP8_MAX"],
        UE8M0=constexprs["UE8M0"],
        ENABLE_PDL=use_pdl,
        # One warp, so the LayerNorm sums as index_k_layernorm_fp8_scatter's does.
        num_warps=1,
        **({"launch_pdl": True} if use_pdl else {}),
    )


# -----------------------------------------------------------------------------
# Draft-tree window compaction
# -----------------------------------------------------------------------------


# The window width N stays a runtime value: a narrower verify varies it per round.
@triton.jit(do_not_specialize=["N"])
def _compact_window_rows_kernel(
    addresses_ptr,  # [num_buffers] int64 base address of each token-row buffer
    locations_ptr,  # [bs * N] int64 token slot of each window row
    path_ptr,  # [bs, N] int32 accepted window row per depth, -1 past the path
    N,
    ROW_I32: tl.constexpr,
    BLOCK_I32: tl.constexpr,
):
    """Program (buffer, request): move the accepted path's rows to the front
    of the request's window, one depth after another."""
    buf = tl.cast(tl.load(addresses_ptr + tl.program_id(0)), tl.pointer_type(tl.int32))
    req = tl.program_id(1)
    offsets = tl.arange(0, BLOCK_I32)
    # The path is increasing, so row d never overwrites a later row's source.
    for d in range(N):
        src = tl.load(path_ptr + req * N + d)
        if (src >= 0) & (src != d):
            src_row = (
                buf + tl.load(locations_ptr + req * N + src).to(tl.int64) * ROW_I32
            )
            dst_row = buf + tl.load(locations_ptr + req * N + d).to(tl.int64) * ROW_I32
            for start in range(0, ROW_I32, BLOCK_I32):
                cols = start + offsets
                row = tl.load(src_row + cols, mask=cols < ROW_I32)
                tl.store(dst_row + cols, row, mask=cols < ROW_I32)


def compact_window_rows(
    addresses: torch.Tensor,
    locations: torch.Tensor,
    path: torch.Tensor,
    *,
    row_bytes: int,
) -> None:
    """Pack each request's accepted draft-tree path to the front of its
    verify window in every token-row buffer, in one launch.

    Args:
        addresses: ``[num_buffers]`` int64 base addresses of contiguous
            token-row buffers (e.g. every layer's K and V planes) of one row
            width; aliased buffers must appear once.
        locations: ``[bs * N]`` int64 token slot of each window row.
        path: ``[bs, N]`` int32 accepted window row at each depth, root
            first, ``-1`` past the path; increasing along each row.
        row_bytes: bytes per token row, a multiple of 4.
    """
    bs, n = path.shape
    if row_bytes % 4:
        raise ValueError(f"token rows of {row_bytes} bytes are not 4-byte words")
    if bs == 0 or addresses.numel() == 0:
        return
    _compact_window_rows_kernel[(addresses.numel(), bs)](
        addresses,
        locations,
        path,
        N=n,
        ROW_I32=row_bytes // 4,
        BLOCK_I32=1024,
    )
