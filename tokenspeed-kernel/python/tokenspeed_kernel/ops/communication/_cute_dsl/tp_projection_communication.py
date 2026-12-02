# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Input publication, receive reuse and in-band reduction for TP projections."""

from typing import Union

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

_RECEIVE_CLEAR_ROWS = 256


@dsl_user_op
def _prefetch_weight_line(address: cutlass.Int64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [address.ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2 [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _publish_input_epoch(
    address: cutlass.Int64, value: cutlass.Int64, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [address.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "multimem.st.release.sys.global.b64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _queue_poll_backoff(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "nanosleep.u32 64;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_payload_128(address: cutlass.Int64, *, l2_only: bool, loc=None, ip=None):
    # Receive buffers are local; TP2 polls their payloads through L2.
    scalar = cutlass.Uint32.mlir_type
    result = llvm.inline_asm(
        llvm.StructType.get_literal([scalar] * 4),
        [address.ir_value(loc=loc, ip=ip)],
        (
            "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];"
            if l2_only
            else "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];"
        ),
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Uint32(llvm.extractvalue(scalar, result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _clear_payload_streaming(address: cutlass.Int64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [address.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 sentinel; mov.b32 sentinel, 0x80008000; st.global.cs.v4.b32 [$0], {sentinel, sentinel, sentinel, sentinel}; }",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sum_bf16_pairs(a, b, c, d, *, loc=None, ip=None):
    # Widen BF16 by restoring the low 16 zero bits. Each packed FP32 lane
    # follows the original producer order and rounds once back to BF16.
    add = "shl.b32 lo, ${i}, 16; and.b32 hi, ${i}, 0xffff0000; "
    add += "mov.b64 pair, {{lo, hi}}; add.rn.f32x2 sum, sum, pair; "
    body = "".join(add.format(i=operand) for operand in range(1, 5))
    result = llvm.inline_asm(
        cutlass.Uint32.mlir_type,
        [value.ir_value(loc=loc, ip=ip) for value in (a, b, c, d)],
        "{ .reg .b32 lo, hi; .reg .b64 sum, pair; mov.b64 sum, 0; "
        + body
        + "mov.b64 {lo, hi}, sum; cvt.rn.bf16x2.f32 $0, hi, lo; }",
        "=r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(result)


@dsl_user_op
def _canonicalize_zero_pair(value: cutlass.Uint32, *, loc=None, ip=None):
    result = llvm.inline_asm(
        cutlass.Uint32.mlir_type,
        [value.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 nonzero; and.b32 nonzero, $1, 0x7fff7fff; add.u32 nonzero, nonzero, 0x7fff7fff; or.b32 nonzero, nonzero, 0x7fff7fff; and.b32 $0, $1, nonzero; }",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(result)


@dsl_user_op
def _publish_epoch_async(
    address: cutlass.Int64, value: cutlass.Int64, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [address.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "multimem.st.async.release.sys.global.b64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


def _row_bucket(rows: int, row_parallel: bool, world_size: int) -> int:
    """Choose prepared row buckets without specializing each batch size."""
    if rows <= 32:
        return 32
    if rows <= 64:
        return 64
    if row_parallel and 128 < rows <= 160:
        return 160
    if row_parallel and 160 < rows <= 192:
        return 192
    if row_parallel and world_size == 4 and 192 < rows <= 224:
        return 224
    if row_parallel and world_size == 4 and 512 < rows <= 576:
        return 576
    if row_parallel and world_size == 4 and 896 < rows <= 960:
        return 960
    # Eight intervals per power-of-two range above 2048 bound startup work.
    step = max(128, 1 << max(0, (rows - 1).bit_length() - 4))
    return (rows + step - 1) // step * step


class TPProjectionCommunication:

    @cute.jit
    def stage_input(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        source_scales: Union[cute.Tensor, None],
        rows: cutlass.Constexpr,
        input_peers: tuple,
        scale_peers: Union[tuple, None],
        flags: cute.Tensor,
        peer_flags: tuple,
        rank: cutlass.Int32,
        peer_ack: tuple,
        notify_address: cutlass.Int64,
        receive: cute.Tensor,
    ):
        # Quantize BF16 once, or forward the supplied FP8 values and scales.
        # Both formats use the same publication and workspace-reuse protocol.
        tid = cute.arch.thread_idx()[0]
        block = self.cta_index()
        blocks = self.num_ctas
        warp = tid // 32
        lane = tid % 32
        valid_rows, width = source.shape
        groups_per_row = width // 128
        epoch = cute.arch.load(
            flags.iterator + 16 + block,
            cutlass.Int64,
            sem="acquire",
            scope="gpu",
        ) + cutlass.Int64(1)
        if cutlass.const_expr(self.row_parallel):
            previous_rows = cute.arch.load(
                flags.iterator + 1, cutlass.Int64, sem="relaxed", scope="gpu"
            )
            previous_valid_rows = cute.arch.load(
                flags.iterator + 2, cutlass.Int64, sem="relaxed", scope="gpu"
            )
            if cutlass.const_expr(
                self.input_phase_clear
                and rows in (224, 256, 576, 640)
                and not self.skip_padded_tiles
            ):
                # These buckets consume all prepared partials, including padding.
                # Completion therefore covers every read of this owner's input.
                # A changed stride still needs the cross-rank layout join.
                join_previous = previous_rows != rows
            else:
                join_previous = (
                    previous_rows != rows or previous_valid_rows != previous_rows
                )
            if join_previous:
                address = peer_ack[0].iterator
                for peer in cutlass.range_constexpr(len(peer_ack)):
                    if tid == peer:
                        address = peer_ack[peer].iterator
                if tid < len(peer_ack):
                    arrival = cute.arch.load(
                        address, cutlass.Int64, sem="acquire", scope="sys"
                    )
                    while arrival < epoch - cutlass.Int64(1):
                        arrival = cute.arch.load(
                            address, cutlass.Int64, sem="acquire", scope="sys"
                        )
                cute.arch.barrier()
        self.copy_input_payload(
            source,
            weight,
            source_scales,
            rows,
            input_peers,
            scale_peers,
            rank,
            receive,
        )
        # The CTA barrier orders every writer before its leader's release.
        # CTA zero joins these device-local arrivals, then publishes one
        # system-release epoch for remote input consumers.
        cute.arch.barrier()
        if tid == 0:
            cute.arch.store(
                flags.iterator + 16 + block,
                epoch,
                sem="release",
                scope="gpu",
            )
        publisher = 0
        if block == publisher:
            if cutlass.const_expr(blocks < self.num_cta_flags):
                # Keep inactive CTA epochs current when prepared buckets use
                # different resident grids. These slots own no work this time.
                if tid >= blocks and tid < self.num_cta_flags:
                    cute.arch.store(
                        flags.iterator + 16 + tid,
                        epoch,
                        sem="relaxed",
                        scope="gpu",
                    )
            required = tid < blocks
            if required:
                arrival = cute.arch.load(
                    flags.iterator + 16 + tid,
                    cutlass.Int64,
                    sem="acquire",
                    scope="gpu",
                )
                while arrival < epoch:
                    arrival = cute.arch.load(
                        flags.iterator + 16 + tid,
                        cutlass.Int64,
                        sem="acquire",
                        scope="gpu",
                    )
            cute.arch.barrier()
            if tid == 0:
                if cutlass.const_expr(self.row_parallel):
                    cute.arch.store(
                        flags.iterator + 1,
                        cutlass.Int64(rows),
                        sem="relaxed",
                        scope="gpu",
                    )
                    cute.arch.store(
                        flags.iterator + 2,
                        cutlass.Int64(valid_rows),
                        sem="relaxed",
                        scope="gpu",
                    )
                if cutlass.const_expr(
                    self.row_parallel and self.use_input_multicast and (rows >= 160)
                ):
                    cute.arch.store(flags.iterator, epoch, sem="relaxed", scope="gpu")
                    if cutlass.const_expr(len(input_peers) == 2):
                        _publish_epoch_async(
                            notify_address
                            + cutlass.Int64((self.epoch_bank_offset + rank * 16) * 8),
                            epoch,
                        )
                    else:
                        _publish_input_epoch(
                            notify_address
                            + cutlass.Int64((self.epoch_bank_offset + rank * 16) * 8),
                            epoch,
                        )
                else:
                    cute.arch.store(flags.iterator, epoch, sem="release", scope="sys")
            cute.arch.barrier()
        # Only the TMA and scale producers read the communicated activation.
        cute.arch.barrier()

    @cute.jit
    def copy_input_payload(
        self,
        source,
        weight,
        source_scales,
        rows: cutlass.Constexpr,
        input_peers,
        scale_peers,
        rank,
        receive,
    ):
        tid = cute.arch.thread_idx()[0]
        block = self.cta_index()
        blocks = self.num_ctas
        warp = tid // 32
        lane = tid % 32
        valid_rows, width = source.shape
        group_width = 128
        if cutlass.const_expr(not self.quantized and self.row_parallel):
            shard_width = width // len(input_peers)
            group_width = min(128, shard_width & -shard_width)
        groups_per_row = width // group_width
        # Eight lanes quantize one 128-channel group in large row buckets.
        # Wider loads reduce loop overhead without mixing neighboring scales.
        values_per_lane = (16 if self.large_row_bucket else 4) if self.quantized else 8
        lanes_per_group = group_width // values_per_lane
        groups_per_warp = 32 // lanes_per_group
        input_values = cute.make_rmem_tensor((values_per_lane,), source.element_type)
        input_copy = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            source.element_type,
            num_bits_per_copy=min(128, values_per_lane * source.element_type.width),
        )
        fragment = cute.make_rmem_tensor((values_per_lane,), cutlass.Float32)
        quantized = cute.make_rmem_tensor((values_per_lane,), self.a_dtype)
        copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.a_dtype,
            num_bits_per_copy=values_per_lane * self.a_dtype.width,
        )
        first_group = (
            block * (self.threads_per_cta // lanes_per_group)
            + warp * groups_per_warp
            + lane // lanes_per_group
        )
        group_stride = blocks * (self.threads_per_cta // lanes_per_group)
        # Direct FP8 copies avoid lookahead bookkeeping at this bucket.
        prefetch_input = (
            (self.row_parallel and rows >= 160)
            or (not self.row_parallel and self.split_accumulator)
        ) and not (self.input_phase_clear and rows == 256 and source_scales is not None)
        pending_input = cute.make_rmem_tensor((values_per_lane,), source.element_type)
        if cutlass.const_expr(prefetch_input):
            pending_input.fill(0)
            if first_group < rows * groups_per_row:
                if first_group // groups_per_row < valid_rows:
                    first_input = cute.make_tensor(
                        source.iterator
                        + cute.assume(
                            cutlass.Int64(first_group) * group_width
                            + (lane % lanes_per_group) * values_per_lane,
                            divby=values_per_lane,
                        ),
                        cute.make_layout((values_per_lane,), stride=(1,)),
                    )
                    cute.copy(input_copy, first_input, pending_input)
        for group in cutlass.range(first_group, rows * groups_per_row, group_stride):
            row = group // groups_per_row
            k_group = group % groups_per_row
            input_tile = cute.make_tensor(
                source.iterator
                + cute.assume(
                    cutlass.Int64(row) * width
                    + cutlass.Int64(k_group) * group_width
                    + (lane % lanes_per_group) * values_per_lane,
                    divby=values_per_lane,
                ),
                cute.make_layout((values_per_lane,), stride=(1,)),
            )
            input_values.fill(0)
            if cutlass.const_expr(prefetch_input):
                input_values.store(pending_input.load())
                # Start the next independent read before processing this group.
                pending_input.fill(0)
                next_group = group + group_stride
                if next_group < rows * groups_per_row:
                    if next_group // groups_per_row < valid_rows:
                        next_input = cute.make_tensor(
                            source.iterator
                            + cute.assume(
                                cutlass.Int64(next_group) * group_width
                                + (lane % lanes_per_group) * values_per_lane,
                                divby=values_per_lane,
                            ),
                            cute.make_layout((values_per_lane,), stride=(1,)),
                        )
                        cute.copy(input_copy, next_input, pending_input)
            else:
                if row < valid_rows:
                    cute.copy(input_copy, input_tile, input_values)
            if cutlass.const_expr(
                self.input_phase_clear and rows > _RECEIVE_CLEAR_ROWS
            ):
                # Clear the owner's receive storage before publishing its input.
                # All output producers await that owner's input epoch, so no
                # new partial can overwrite a clear still in flight.
                # Reduction leaves enough clean storage for every small
                # bucket; larger buckets clear the remainder here.
                prefix_vectors = _RECEIVE_CLEAR_ROWS * receive.shape[1] // 8
                receive_vectors = cute.size(receive) // 8
                quant_vectors = rows * groups_per_row * lanes_per_group
                clear_groups = cute.ceil_div(
                    receive_vectors - prefix_vectors, quant_vectors
                )
                for clear_group in cutlass.range_constexpr(clear_groups):
                    clear_vector = (
                        prefix_vectors
                        + group * lanes_per_group
                        + lane % lanes_per_group
                        + clear_group * quant_vectors
                    )
                    if clear_vector < receive_vectors:
                        _clear_payload_streaming(
                            receive.iterator.toint() + cutlass.Int64(clear_vector) * 16
                        )
            if cutlass.const_expr(not self.quantized):
                quantized.store(input_values.load())
            elif cutlass.const_expr(source_scales is not None):
                # Preserve FP8 bytes and scales; do not dequantize or requantize.
                quantized.store(input_values.load())
                inverse = cutlass.Float32(1.0)
                if cutlass.const_expr(not self.transposed_input_scales):
                    if row < valid_rows:
                        inverse = source_scales[row, k_group]
            else:
                values = input_values.load().to(cutlass.Float32)
                # The reference one-shot AllGather removes its BF16 -0 sentinel
                # up to 128 rows. Larger NCCL gathers preserve source signed zeros.
                if cutlass.const_expr(rows <= 128):
                    zeros = cute.zeros_like(values)
                    fragment.store(cute.where(values == zeros, zeros, values))
                else:
                    fragment.store(values)
                amax = cutlass.Float32(0.0)
                for i in cutlass.range_constexpr(values_per_lane):
                    value = fragment[i]
                    amax = cute.arch.fmax(amax, cute.arch.fmax(value, -value))
                if cutlass.const_expr(self.large_row_bucket):
                    # XOR distances below eight keep each group's maximum separate.
                    for delta in cutlass.range_constexpr(3):
                        amax = cute.arch.fmax(
                            amax, cute.arch.shuffle_sync_bfly(amax, 1 << delta)
                        )
                else:
                    amax = cute.arch.warp_redux_sync(
                        amax,
                        kind="fmax",
                        mask_and_clamp=0xFFFFFFFF,
                        abs=False,
                        nan=False,
                    )
                # Exact FP32 representation of BF16(1e-10), bits 0x2edc0000.
                # A compile-time BF16 literal followed by .to(Float32) preserves
                # the Python literal in this DSL and does not round it to BF16.
                amax = cute.arch.fmax(amax, cutlass.Float32(1.000444171950221e-10))
                multiplier = cutlass.Float32(448.0) / amax
                inverse = cutlass.Float32(1.0) / multiplier
                quantized.store((fragment.load() * multiplier).to(self.a_dtype))
            for peer in cutlass.range_constexpr(len(input_peers)):
                peer_width = width
                peer_group = k_group
                send = cutlass.Boolean(True)
                if cutlass.const_expr(self.row_parallel):
                    peer_width = width // len(input_peers)
                    peer_group = k_group % (peer_width // group_width)
                    send = k_group // (peer_width // group_width) == (
                        rank + peer
                    ) % len(input_peers)
                if send:
                    target = cute.make_tensor(
                        input_peers[peer].iterator
                        + cute.assume(
                            (cutlass.Int64(rank) * rows + cutlass.Int64(row))
                            * peer_width
                            + cutlass.Int64(peer_group) * group_width
                            + (lane % lanes_per_group) * values_per_lane,
                            divby=values_per_lane,
                        ),
                        cute.make_layout((values_per_lane,), stride=(1,)),
                    )
                    cute.copy(copy_atom, quantized, target)
                    if cutlass.const_expr(
                        self.quantized and not self.transposed_input_scales
                    ):
                        if lane % lanes_per_group == 0:
                            scale_peers[peer][
                                rank * rows + row, peer_group, 0
                            ] = inverse
        if cutlass.const_expr(self.transposed_input_scales):
            # Copy scales separately so adjacent lanes store adjacent token rows.
            peer_groups = groups_per_row // len(input_peers)
            for index in cutlass.range(
                block * self.threads_per_cta + tid,
                rows * groups_per_row,
                blocks * self.threads_per_cta,
            ):
                scale_row = index % rows
                group = index // rows
                scale = cutlass.Float32(1)
                if scale_row < valid_rows:
                    scale = source_scales[scale_row, group]
                for peer in cutlass.range_constexpr(len(input_peers)):
                    if group // peer_groups == (rank + peer) % len(input_peers):
                        scale_peers[peer][
                            rank * rows + scale_row, group % peer_groups, 0
                        ] = scale
        if cutlass.const_expr(self.prefetch_weights):
            if warp == self.scale_warp_id:
                # Each lane requests a separate128-byte weight cache line.
                for line in cutlass.range(
                    block * 32 + lane, cute.size(weight) // 64, blocks * 32
                ):
                    _prefetch_weight_line(
                        weight.iterator.toint() + cutlass.Int64(line) * 128
                    )

    @cute.jit
    def await_tile_input_owners(
        self,
        tile_m: cutlass.Int32,
        rows: cutlass.Constexpr,
        flags: cute.Tensor,
        peer_flags: tuple,
        rank: cutlass.Int32,
        ready_mask: cutlass.Int32,
    ):
        first_owner = tile_m * self.cta_tile_shape_mnk[0] // rows
        owners_per_tile = max(1, self.cta_tile_shape_mnk[0] // rows)
        # Cache readiness for every owner touched by the tile.
        if cutlass.const_expr(
            self.row_parallel and rows % self.cta_tile_shape_mnk[0] != 0
        ):
            owners_per_tile = (
                ((tile_m + 1) * self.cta_tile_shape_mnk[0] - 1) // rows
                - first_owner
                + 1
            )
            required = ((cutlass.Int32(1) << owners_per_tile) - 1) << first_owner
        else:
            required = cutlass.Int32((1 << owners_per_tile) - 1) << first_owner
        if (ready_mask & required) != required:
            block = self.cta_index()
            epoch = cute.arch.load(
                flags.iterator + 16 + block,
                cutlass.Int64,
                sem="acquire",
                scope="gpu",
            )
            lane = cute.arch.lane_idx()
            address = peer_flags[0].iterator
            for peer in cutlass.range_constexpr(len(peer_flags)):
                if lane == peer:
                    address = peer_flags[peer].iterator
            owner = (rank + lane) % len(peer_flags)
            if (
                lane < len(peer_flags)
                and owner >= first_owner
                and owner < first_owner + owners_per_tile
                and (ready_mask & (cutlass.Int32(1) << owner)) == 0
            ):
                arrival = cute.arch.load(
                    address, cutlass.Int64, sem="acquire", scope="sys"
                )
                while arrival < epoch:
                    arrival = cute.arch.load(
                        address, cutlass.Int64, sem="acquire", scope="sys"
                    )
            cute.arch.sync_warp()
            cute.arch.fence_proxy("async.global")
        return ready_mask | required

    @cute.jit
    def await_input_owner(
        self,
        tile_m: cutlass.Int32,
        rows: cutlass.Constexpr,
        flags: cute.Tensor,
        peer_flags: tuple,
        rank: cutlass.Int32,
    ):
        tid = cute.arch.thread_idx()[0]
        block = self.cta_index()
        epoch = cute.arch.load(
            flags.iterator + 16 + block,
            cutlass.Int64,
            sem="acquire",
            scope="gpu",
        )
        first_owner = tile_m * self.cta_tile_shape_mnk[0] // rows
        owners_per_tile = max(1, self.cta_tile_shape_mnk[0] // rows)
        # A GEMM tile can cross an owner boundary.
        if cutlass.const_expr(
            self.row_parallel and rows % self.cta_tile_shape_mnk[0] != 0
        ):
            owners_per_tile = (
                ((tile_m + 1) * self.cta_tile_shape_mnk[0] - 1) // rows
                - first_owner
                + 1
            )
        # M is the contiguous scheduler coordinate. A CTA retains its M tile
        # only when the grid stride is a multiple of the number of M tiles.
        # Otherwise later iterations may read any owner, regardless of TP size.
        m_tiles = cute.ceil_div(len(peer_flags) * rows, self.cta_tile_shape_mnk[0])
        if cutlass.const_expr(self.dynamic_gemm or self.gemm_ctas % m_tiles != 0):
            first_owner = cutlass.Int32(0)
            owners_per_tile = len(peer_flags)
        if cutlass.const_expr(self.row_parallel):
            # One lane per peer issues the acquire in parallel. The warp join
            # below orders every TMA/scale producer after all required owners.
            lane = cute.arch.lane_idx()
            owner = (rank + lane) % len(peer_flags)
            address = peer_flags[0].iterator
            for peer in cutlass.range_constexpr(len(peer_flags)):
                if lane == peer:
                    address = peer_flags[peer].iterator
            if (
                lane < len(peer_flags)
                and owner >= first_owner
                and owner < first_owner + owners_per_tile
            ):
                arrival = cute.arch.load(
                    address, cutlass.Int64, sem="acquire", scope="sys"
                )
                while arrival < epoch:
                    arrival = cute.arch.load(
                        address, cutlass.Int64, sem="acquire", scope="sys"
                    )
        else:
            if cute.arch.lane_idx() == 0:
                for peer in cutlass.range_constexpr(len(peer_flags)):
                    owner = (rank + peer) % len(peer_flags)
                    if owner >= first_owner and owner < first_owner + owners_per_tile:
                        column_input_address = peer_flags[peer].iterator
                        arrival = cute.arch.load(
                            column_input_address,
                            cutlass.Int64,
                            sem="acquire",
                            scope="sys",
                        )
                        while arrival < epoch:
                            arrival = cute.arch.load(
                                column_input_address,
                                cutlass.Int64,
                                sem="acquire",
                                scope="sys",
                            )
        cute.arch.sync_warp()
        cute.arch.fence_proxy("async.global")

    @cute.jit
    def phase_exchange(
        self,
        output: cute.Tensor,
        peers: tuple,
        ready: cute.Tensor,
        peer_ready: tuple,
        ack: cute.Tensor,
        peer_ack: tuple,
        rank: cutlass.Int32,
        queue_shared: cute.Tensor,
        notify_address: cutlass.Int64,
        live_rows: cutlass.Int32,
        local_input_flags: cute.Tensor,
        input_output_overlap: cutlass.Boolean,
    ):
        tid = cute.arch.thread_idx()[0]
        block = self.cta_index()
        blocks = self.num_ctas
        width = output.shape[1]
        rows = peers[1].shape[0]
        valid_rows = output.shape[0]
        native_row_ack = self.row_parallel and False
        kernel_end_join = native_row_ack
        epoch = cute.arch.load(
            ready.iterator + 16 + block,
            cutlass.Int64,
            sem="acquire",
            scope=self.ready_flag_scope,
        ) + cutlass.Int64(1)
        cute.arch.barrier()
        if tid == 0:
            cute.arch.store(
                ready.iterator + 16 + block,
                epoch,
                sem="release" if not self.row_parallel or native_row_ack else "relaxed",
                scope=self.ready_flag_scope,
            )
        if cutlass.const_expr(native_row_ack):
            if block == 0:
                # A stride change needs all old GEMMs retired. Receive reuse
                # additionally waits for the destination owner's next input.
                if tid < blocks:
                    gemm_arrival = cute.arch.load(
                        ready.iterator + 16 + tid,
                        cutlass.Int64,
                        sem="acquire",
                        scope="gpu",
                    )
                    while gemm_arrival < epoch:
                        gemm_arrival = cute.arch.load(
                            ready.iterator + 16 + tid,
                            cutlass.Int64,
                            sem="acquire",
                            scope="gpu",
                        )
                cute.arch.barrier()
                if tid == 0:
                    _publish_epoch_async(
                        notify_address
                        + cutlass.Int64((self.epoch_bank_offset + rank * 16 + 1) * 8),
                        epoch,
                    )
        copy_in = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            self.c_dtype,
            num_bits_per_copy=128,
            load_cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL,
        )
        copy_out = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.c_dtype, num_bits_per_copy=128
        )
        if cutlass.const_expr(self.row_parallel):
            if cutlass.const_expr(not self.concurrent_reduction):
                if cutlass.const_expr(self.gemm_ctas == self.num_ctas):
                    self.reduce_output_inband(
                        output,
                        peers,
                        ready,
                        queue_shared,
                        epoch,
                        copy_out,
                        live_rows,
                        False,
                    )
                elif block < self.gemm_ctas:
                    self.reduce_output_inband(
                        output,
                        peers,
                        ready,
                        queue_shared,
                        epoch,
                        copy_out,
                        live_rows,
                        False,
                    )
        else:
            values = cute.make_rmem_tensor((8,), self.c_dtype)
            # M is the contiguous scheduler coordinate. Each copy CTA handles a
            # weight shard and strided N tiles. Smaller row buckets put multiple
            # owners in one GEMM tile, so those N tiles can have different producer
            # CTAs. Acquire each distinct producer before reading its output.
            # Small buckets divide one M tile; larger owners contain whole M tiles.
            # This keeps owner boundaries aligned for remote stores and producer waits.
            assert rows in (32, 64) or (rows >= 128 and rows % 128 == 0)
            world = len(peer_ready)
            shard_width = width // world
            # The prepared buffer bounds valid rows even for a ragged owner.
            wide_offsets = rows * width > 1 << 31
            copy_columns = 128
            copy_vectors = copy_columns // 8
            n_tiles = shard_width // copy_columns
            producer_groups = blocks // world
            producer = block // producer_groups
            first_column_tile = block % producer_groups
            tile_count = (
                n_tiles - first_column_tile + producer_groups - 1
            ) // producer_groups
            # TP2 at the 32-row bucket has one partially filled M tile.
            m_tiles = cute.ceil_div(world * rows, self.cta_tile_shape_mnk[0])
            # For whole-tile owners, advancing by producer_groups N tiles shifts
            # the producer by blocks * (rows / 128), hence wraps to the same CTA.
            # Small buckets repeat after max(1, 128 / rows) such steps.
            # Owners larger than a GEMM tile also need each local M-tile producer.
            # These TP4 buckets acquire one M-tile producer per lane.
            # The CTA barrier below joins these acquires before output reads.
            wait_lanes = 1
            polling_lane = tid == 0
            if cutlass.const_expr(world == 4 and rows in (384, 512)):
                wait_lanes = rows // 128
                polling_lane = tid < wait_lanes
            for row_group in cutlass.range_constexpr(max(1, rows // 128) // wait_lanes):
                row_tile = row_group
                if cutlass.const_expr(wait_lanes > 1):
                    row_tile = tid
                if row_tile * 128 < valid_rows:
                    for step in cutlass.range_constexpr(max(1, 128 // rows)):
                        if step < tile_count:
                            column_tile = first_column_tile + step * producer_groups
                            producer_block = (
                                rank * rows // 128 + row_tile + m_tiles * column_tile
                            ) % blocks
                            for peer in cutlass.range_constexpr(len(peer_ready)):
                                if producer == (rank + peer) % world:
                                    if polling_lane:
                                        column_ready_address = (
                                            peer_ready[peer].iterator
                                            + 16
                                            + producer_block
                                        )
                                        count = cute.arch.load(
                                            column_ready_address,
                                            cutlass.Int64,
                                            sem="acquire",
                                            scope="sys",
                                        )
                                        while count < epoch:
                                            count = cute.arch.load(
                                                column_ready_address,
                                                cutlass.Int64,
                                                sem="acquire",
                                                scope="sys",
                                            )
            cute.arch.barrier()
            # Copy one column tile at a time; row indexing only needs shifts.
            fragments = tuple(
                cute.make_rmem_tensor((8,), self.c_dtype) for _ in range(4)
            )
            for tile_index in cutlass.range(tile_count):
                column_tile = first_column_tile + tile_index * producer_groups
                column_base = producer * shard_width + column_tile * copy_columns
                for base in cutlass.range(
                    tid, valid_rows * copy_vectors, self.threads_per_cta * 4
                ):
                    for item in cutlass.range_constexpr(4):
                        vector = base + item * self.threads_per_cta
                        if vector < valid_rows * copy_vectors:
                            row = vector // copy_vectors
                            column = column_base + (vector % copy_vectors) * 8
                            offset = cute.assume(
                                (cutlass.Int64(row) if wide_offsets else row) * width
                                + column,
                                divby=8,
                            )
                            source = cute.make_tensor(
                                peers[1].iterator + offset,
                                cute.make_layout((8,), stride=(1,)),
                            )
                            cute.copy(copy_in, source, fragments[item])
                    for item in cutlass.range_constexpr(4):
                        vector = base + item * self.threads_per_cta
                        if vector < valid_rows * copy_vectors:
                            row = vector // copy_vectors
                            column = column_base + (vector % copy_vectors) * 8
                            offset = cute.assume(
                                (cutlass.Int64(row) if wide_offsets else row) * width
                                + column,
                                divby=8,
                            )
                            target = cute.make_tensor(
                                output.iterator + offset,
                                cute.make_layout((8,), stride=(1,)),
                            )
                            cute.copy(copy_out, fragments[item], target)
        # Rows join at kernel end; columns retire their local copy here.
        if cutlass.const_expr(not kernel_end_join):
            cute.arch.barrier()
        if tid == 0:
            cute.arch.store(
                ack.iterator + 16 + block,
                epoch,
                sem="relaxed" if kernel_end_join else "release",
                scope="gpu",
            )
        if block == 0:
            if cutlass.const_expr(blocks < self.num_cta_flags):
                if tid >= blocks and tid < self.num_cta_flags:
                    cute.arch.store(
                        ready.iterator + 16 + tid,
                        epoch,
                        sem="relaxed",
                        scope="gpu",
                    )
                    cute.arch.store(
                        ack.iterator + 16 + tid,
                        epoch,
                        sem="relaxed",
                        scope="gpu",
                    )
            if cutlass.const_expr(not kernel_end_join):
                if tid < blocks:
                    arrival = cute.arch.load(
                        ack.iterator + 16 + tid,
                        cutlass.Int64,
                        sem="acquire",
                        scope="gpu",
                    )
                    while arrival < epoch:
                        arrival = cute.arch.load(
                            ack.iterator + 16 + tid,
                            cutlass.Int64,
                            sem="acquire",
                            scope="gpu",
                        )
                cute.arch.barrier()
            if tid == 0:
                # Native paths join these diagnostic updates at kernel end;
                # other paths have already joined local consumption above.
                if cutlass.const_expr(self.row_parallel):
                    # These counters are diagnostic on the native MC path.
                    cute.arch.store(
                        ready.iterator,
                        epoch,
                        sem="relaxed",
                        scope="gpu" if kernel_end_join else "sys",
                    )
                else:
                    cute.arch.store(ready.iterator, epoch, sem="release", scope="sys")
                if cutlass.const_expr(kernel_end_join):
                    cute.arch.store(ack.iterator, epoch, sem="relaxed", scope="gpu")
                elif cutlass.const_expr(self.row_parallel and self.use_input_multicast):
                    cute.arch.store(ack.iterator, epoch, sem="relaxed", scope="gpu")
                    _publish_epoch_async(
                        notify_address
                        + cutlass.Int64((self.epoch_bank_offset + rank * 16 + 1) * 8),
                        epoch,
                    )
                else:
                    cute.arch.store(ack.iterator, epoch, sem="release", scope="sys")
            if cutlass.const_expr(not kernel_end_join):
                cute.arch.barrier()
        # One lane per peer acquires its acknowledgement in CTA zero.
        # Other warps may retire: stream order waits for these polling lanes.
        # Native column owners acquire every producer notice. Native row
        # owners consume every prepared partial, including padding. Their next
        # input publication follows kernel completion and grants receive reuse.
        if cutlass.const_expr(not self.row_parallel and not kernel_end_join):
            if block == 0:
                address = peer_ack[0].iterator
                for step in cutlass.range_constexpr(len(peer_ack)):
                    if tid == step:
                        address = peer_ack[step].iterator
                if tid < len(peer_ack):
                    count = cute.arch.load(
                        address, cutlass.Int64, sem="acquire", scope="sys"
                    )
                    while count < epoch:
                        count = cute.arch.load(
                            address, cutlass.Int64, sem="acquire", scope="sys"
                        )

    @cute.jit
    def store_partial_vector(self, shared, peers, rank, tile_m, tile_n, subtile):
        rows = peers[1].shape[0]
        width = peers[0].shape[1]
        world = len(peers) - 2
        # Each peer pointer already starts at this producer's slice.
        wide_offsets = rows * width > (1 << 31)
        if cutlass.const_expr(rows == 960):
            # A 128-row tile can intersect two owners in the 960-row bucket.
            # Route 64-row pieces; each piece remains contiguous within its owner.
            owner = tile_m * self.mma_tiler[0] // rows
            row_base = tile_m * self.mma_tiler[0] % rows
            first_destination = peers[2].iterator
            next_destination = peers[2].iterator
            for peer in cutlass.range_constexpr(1, world):
                if owner == (rank + peer) % world:
                    first_destination = peers[peer + 2].iterator
                if owner + 1 == (rank + peer) % world:
                    next_destination = peers[peer + 2].iterator
            source = shared[(None, None, subtile)]
            atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), self.c_dtype, num_bits_per_copy=128
            )
            vector_copy = cute.make_tiled_copy_tv(
                atom,
                cute.make_layout((16, 8), stride=(8, 1)),
                cute.make_layout((1, 8), stride=(8, 1)),
            )
            thread_copy = vector_copy.get_slice(cute.arch.thread_idx()[0] % 128)
            for piece in cutlass.range_constexpr(2):
                local_row = row_base + piece * 64
                destination = first_destination
                if local_row >= rows:
                    local_row = local_row - rows
                    destination = next_destination
                offset = (
                    (cutlass.Int64(local_row) if wide_offsets else local_row) * width
                    + tile_n * 128
                    + subtile * self.epi_tile[1]
                )
                target = cute.make_tensor(
                    destination + cute.assume(offset, divby=8),
                    cute.make_layout((64, self.epi_tile[1]), stride=(width, 1)),
                )
                source_piece = cute.local_tile(
                    source, (64, self.epi_tile[1]), (piece, 0)
                )
                source_fragment = thread_copy.partition_S(source_piece)
                target_fragment = thread_copy.partition_D(target)
                values = cute.make_fragment_like(source_fragment)
                cute.copy(vector_copy, source_fragment, values)
                cute.copy(vector_copy, values, target_fragment)
        else:
            owner = tile_m * self.mma_tiler[0] // rows
            destination = peers[2].iterator
            for peer in cutlass.range_constexpr(1, world):
                if owner == (rank + peer) % world:
                    destination = peers[peer + 2].iterator
            row_base = tile_m * self.mma_tiler[0] % rows
            offset = (
                (cutlass.Int64(row_base) if wide_offsets else row_base) * width
                + tile_n * 128
                + subtile * self.epi_tile[1]
            )
            target = cute.make_tensor(
                destination + cute.assume(offset, divby=8),
                cute.make_layout(
                    (self.mma_tiler[0], self.epi_tile[1]), stride=(width, 1)
                ),
            )
            source = shared[(None, None, subtile)]
            atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), self.c_dtype, num_bits_per_copy=128
            )
            vector_copy = cute.make_tiled_copy_tv(
                atom,
                cute.make_layout((16, 8), stride=(8, 1)),
                cute.make_layout((1, 8), stride=(8, 1)),
            )
            thread_copy = vector_copy.get_slice(cute.arch.thread_idx()[0] % 128)
            source_fragment = thread_copy.partition_S(source)
            target_fragment = thread_copy.partition_D(target)
            values = cute.make_fragment_like(source_fragment)
            cute.copy(vector_copy, source_fragment, values)
            cute.copy(vector_copy, values, target_fragment)

    @cute.jit
    def reduction_barrier(self, warp_reduction: cutlass.Constexpr):
        if cutlass.const_expr(warp_reduction):
            self.reduce_sync_barrier.arrive_and_wait()
        else:
            cute.arch.barrier()

    @cute.jit
    def reduce_output_inband(
        self,
        output,
        peers,
        ready,
        queue_shared,
        epoch,
        copy_out,
        live_rows: cutlass.Int32,
        warp_reduction: cutlass.Constexpr,
    ):
        tid = cute.arch.thread_idx()[0]
        group_threads = 128 if warp_reduction else self.threads_per_cta
        vector_count = 1 if warp_reduction else 2
        if cutlass.const_expr(warp_reduction):
            tid = tid % 128
        rows = peers[1].shape[0]
        width = output.shape[1]
        valid_rows = output.shape[0]
        world = len(peers) - 2
        # The receive buffer spans all producer slices. Use its static bound
        # for both the payload offset and the local output offset.
        wide_offsets = world * rows * width > (1 << 31)
        packed_reduce = (
            not self.quantized and world == 4 and rows == 512 and width == 7168
        )
        reduction_columns = (
            128
            if self.concurrent_reduction
            else (64 if packed_reduce or self.reduction_rows == 64 else 128)
        )
        vectors_per_row = reduction_columns // 8
        column_tiles = cute.ceil_div(width, reduction_columns)
        has_column_tail = width % reduction_columns != 0
        reduction_rows = self.reduction_rows
        # One GEMM row tile spans 128/reduction_rows reduction row tiles.
        # Cover the same producer row band before advancing output columns.
        reduction_group_m = self.cache_group_m * (
            self.mma_tiler[0] // reduction_rows if self.concurrent_reduction else 1
        )
        row_tiles = cute.ceil_div(rows, reduction_rows)
        fragment = cute.make_rmem_tensor((8,), self.c_dtype)
        accum = cute.make_rmem_tensor((8,), cutlass.Float32)
        if tid == 0:
            queue_epoch = cute.arch.load(
                ready.iterator + 2, cutlass.Int64, sem="acquire", scope="gpu"
            )
            while queue_epoch < epoch:
                _queue_poll_backoff()
                queue_epoch = cute.arch.load(
                    ready.iterator + 2, cutlass.Int64, sem="acquire", scope="gpu"
                )
        self.reduction_barrier(warp_reduction)
        if tid == 0:
            queue_shared[0, 0] = cute.arch.atomic_add(
                ready.iterator + 1, cutlass.Int64(1), sem="relaxed", scope="gpu"
            ).to(cutlass.Int32)
        self.reduction_barrier(warp_reduction)
        tile = queue_shared[0, 0]
        tile_limit = cutlass.Int32(row_tiles * column_tiles)
        while tile < tile_limit:
            job = tile
            row_tile = job % row_tiles
            column_tile = job // row_tiles
            if cutlass.const_expr(reduction_group_m > 0):
                group_area = reduction_group_m * column_tiles
                group = job // group_area
                within = job % group_area
                active_m = cutlass.Int32(reduction_group_m)
                if cutlass.const_expr(row_tiles % reduction_group_m != 0):
                    if group >= row_tiles // reduction_group_m:
                        active_m = cutlass.Int32(row_tiles % reduction_group_m)
                row_tile = group * reduction_group_m + within % active_m
                column_tile = within // active_m
            live_tile = cutlass.Boolean(True)
            if cutlass.const_expr(self.skip_padded_tiles):
                live_tile = row_tile * reduction_rows < live_rows
            # No GEMM writes a skipped tile. It stays at the receive sentinel
            # established by the previous prefix clear and this input-tail clear.
            if live_tile:
                fragments = tuple(
                    tuple(
                        cute.make_rmem_tensor((8,), self.c_dtype) for _ in range(world)
                    )
                    for _ in range(vector_count)
                )
                for base in cutlass.range(
                    tid, reduction_rows * vectors_per_row, group_threads * vector_count
                ):
                    for item in cutlass.range_constexpr(vector_count):
                        vector = base + item * group_threads
                        row = row_tile * reduction_rows + vector // vectors_per_row
                        column = (
                            column_tile * reduction_columns
                            + (vector % vectors_per_row) * 8
                        )
                        if (
                            vector < reduction_rows * vectors_per_row
                            and row < rows
                            and (not has_column_tail or column < width)
                        ):
                            row_offset = (
                                cutlass.Int64(row) if wide_offsets else row
                            ) * width + column
                            for producer in cutlass.range_constexpr(world):
                                offset = row_offset + producer * rows * width
                                packed = _load_payload_128(
                                    peers[1].iterator.toint()
                                    + cutlass.Int64(offset) * 2,
                                    l2_only=world == 2,
                                )
                                packed_fragment = cute.recast_tensor(
                                    fragments[item][producer], cutlass.Uint32
                                )
                                for word in cutlass.range_constexpr(4):
                                    packed_fragment[word] = packed[word]
                    pending = cutlass.Boolean(True)
                    while pending:
                        pending = cutlass.Boolean(False)
                        for item in cutlass.range_constexpr(vector_count):
                            vector = base + item * group_threads
                            row = row_tile * reduction_rows + vector // vectors_per_row
                            column = (
                                column_tile * reduction_columns
                                + (vector % vectors_per_row) * 8
                            )
                            if (
                                vector < reduction_rows * vectors_per_row
                                and row < rows
                                and (not has_column_tail or column < width)
                            ):
                                for producer in cutlass.range_constexpr(world):
                                    packed_fragment = cute.recast_tensor(
                                        fragments[item][producer], cutlass.Uint32
                                    )
                                    unfinished = cutlass.Boolean(False)
                                    for word in cutlass.range_constexpr(4):
                                        # Detect a negative-zero halfword using the
                                        # standard zero-halfword bit test.
                                        value = packed_fragment[word] ^ cutlass.Uint32(
                                            0x80008000
                                        )
                                        unfinished = unfinished | (
                                            (
                                                (value - cutlass.Uint32(0x00010001))
                                                & ~value
                                                & cutlass.Uint32(0x80008000)
                                            )
                                            != 0
                                        )
                                    if unfinished:
                                        offset = (
                                            (
                                                cutlass.Int64(row)
                                                if wide_offsets
                                                else row
                                            )
                                            * width
                                            + column
                                            + producer * rows * width
                                        )
                                        packed = _load_payload_128(
                                            peers[1].iterator.toint()
                                            + cutlass.Int64(offset) * 2,
                                            l2_only=world == 2,
                                        )
                                        for word in cutlass.range_constexpr(4):
                                            packed_fragment[word] = packed[word]
                                        pending = cutlass.Boolean(True)
                        if pending:
                            _queue_poll_backoff()
                    for item in cutlass.range_constexpr(vector_count):
                        vector = base + item * group_threads
                        row = row_tile * reduction_rows + vector // vectors_per_row
                        column = (
                            column_tile * reduction_columns
                            + (vector % vectors_per_row) * 8
                        )
                        if (
                            vector < reduction_rows * vectors_per_row
                            and row < rows
                            and (not has_column_tail or column < width)
                        ):
                            row_offset = (
                                cutlass.Int64(row) if wide_offsets else row
                            ) * width + column
                            if cutlass.const_expr(packed_reduce):
                                partials = tuple(
                                    cute.recast_tensor(value, cutlass.Uint32)
                                    for value in fragments[item]
                                )
                                result = cute.recast_tensor(fragment, cutlass.Uint32)
                                for word in cutlass.range_constexpr(4):
                                    result[word] = _sum_bf16_pairs(
                                        partials[0][word],
                                        partials[1][word],
                                        partials[2][word],
                                        partials[3][word],
                                    )
                            else:
                                accum.fill(0)
                            for producer in cutlass.range_constexpr(world):
                                if cutlass.const_expr(not packed_reduce):
                                    accum.store(
                                        accum.load()
                                        + fragments[item][producer]
                                        .load()
                                        .to(cutlass.Float32)
                                    )
                                source = cute.make_tensor(
                                    peers[1].iterator
                                    + cute.assume(
                                        row_offset + producer * rows * width, divby=8
                                    ),
                                    cute.make_layout((8,), stride=(1,)),
                                )
                                if cutlass.const_expr(
                                    self.input_phase_clear
                                    and rows > _RECEIVE_CLEAR_ROWS
                                ):
                                    # Receive storage is producer-major. Preserve
                                    # a clean prefix large enough for all small views.
                                    clear_rows = max(
                                        0,
                                        min(
                                            rows,
                                            _RECEIVE_CLEAR_ROWS * world
                                            - producer * rows,
                                        ),
                                    )
                                    if cutlass.const_expr(clear_rows == rows):
                                        _clear_payload_streaming(
                                            source.iterator.toint()
                                        )
                                    elif cutlass.const_expr(clear_rows > 0):
                                        if row < clear_rows:
                                            _clear_payload_streaming(
                                                source.iterator.toint()
                                            )
                                else:
                                    _clear_payload_streaming(source.iterator.toint())
                            if row < valid_rows:
                                if cutlass.const_expr(not packed_reduce):
                                    fragment.store(accum.load().to(self.c_dtype))
                                target = cute.make_tensor(
                                    output.iterator + cute.assume(row_offset, divby=8),
                                    cute.make_layout((8,), stride=(1,)),
                                )
                                cute.copy(copy_out, fragment, target)
            self.reduction_barrier(warp_reduction)
            if tid == 0:
                queue_shared[0, 0] = cute.arch.atomic_add(
                    ready.iterator + 1, cutlass.Int64(1), sem="relaxed", scope="gpu"
                ).to(cutlass.Int32)
            self.reduction_barrier(warp_reduction)
            tile = queue_shared[0, 0]
