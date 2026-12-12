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

"""Early checkpoint TMA for retained GDN verify on Blackwell."""

from __future__ import annotations

from tokenspeed_kernel._triton import gl, gluon, tl


@gluon.jit
def _gdn_mma_v2(lhs, rhs, acc):
    layout: gl.constexpr = acc.type.layout
    a = gl.convert_layout(lhs, gl.DotOperandLayout(0, layout, 2))
    b = gl.convert_layout(rhs, gl.DotOperandLayout(1, layout, 2))
    return gl.nvidia.ampere.mma_v2(a, b, acc)


@gluon.jit
def _gdn_add(lhs, rhs):
    return lhs + rhs


@gluon.jit
def _gdn_scalar(x, index: gl.constexpr):
    i = gl.arange(0, x.shape[0], layout=x.type.layout)
    return gl.sum(gl.where(i == index, x, 0.0), 0)


@gluon.jit
def _gdn_coefficient(x, row: gl.constexpr, column: gl.constexpr):
    layout: gl.constexpr = x.type.layout
    i = gl.full((1, x.shape[1]), row, gl.int32, layout)
    j = gl.full((1, 1), column, gl.int32, layout)
    row_values = gl.gather(x, i, axis=0)
    return gl.sum(gl.sum(gl.gather(row_values, j, axis=1), 1), 0)


@gluon.jit
def _gdn_column(x, index: gl.constexpr):
    layout: gl.constexpr = x.type.layout
    j = gl.full((x.shape[0], 1), index, gl.int32, layout)
    return gl.sum(gl.gather(x, j, axis=1), 1)


@gluon.jit
def _gdn_solve_four_columns(h, gram, values, gate, beta):
    d = gl.exp(gate)
    d0, d1 = _gdn_scalar(d, 0), _gdn_scalar(d, 1)
    d2, d3 = _gdn_scalar(d, 2), _gdn_scalar(d, 3)
    p1 = d0 * d1
    p2 = p1 * d2
    p3 = p2 * d3
    d12 = d1 * d2
    d23 = d2 * d3
    d123 = d12 * d3
    x0 = values[0] - gl.where(d0 > 0, d0 * _gdn_column(h, 1), 0.0)
    x1 = values[1] - gl.where(p1 > 0, p1 * _gdn_column(h, 3), 0.0)
    x2 = values[2] - gl.where(p2 > 0, p2 * _gdn_column(h, 5), 0.0)
    x3 = values[3] - gl.where(p3 > 0, p3 * _gdn_column(h, 7), 0.0)
    u0 = x0 * _gdn_scalar(beta, 0)
    u1 = (x1 - u0 * (d1 * _gdn_coefficient(gram, 3, 1))) * _gdn_scalar(beta, 1)
    u2 = (
        x2
        - u0 * (d12 * _gdn_coefficient(gram, 5, 1))
        - u1 * (d2 * _gdn_coefficient(gram, 5, 3))
    ) * _gdn_scalar(beta, 2)
    u3 = (
        x3
        - u0 * (d123 * _gdn_coefficient(gram, 7, 1))
        - u1 * (d23 * _gdn_coefficient(gram, 7, 3))
        - u2 * (d3 * _gdn_coefficient(gram, 7, 5))
    ) * _gdn_scalar(beta, 3)
    o0 = gl.where(d0 > 0, d0 * _gdn_column(h, 0), 0.0) + u0 * _gdn_coefficient(
        gram, 0, 1
    )
    o1 = (
        gl.where(p1 > 0, p1 * _gdn_column(h, 2), 0.0)
        + u0 * (d1 * _gdn_coefficient(gram, 2, 1))
        + u1 * _gdn_coefficient(gram, 2, 3)
    )
    o2 = (
        gl.where(p2 > 0, p2 * _gdn_column(h, 4), 0.0)
        + u0 * (d12 * _gdn_coefficient(gram, 4, 1))
        + u1 * (d2 * _gdn_coefficient(gram, 4, 3))
        + u2 * _gdn_coefficient(gram, 4, 5)
    )
    o3 = (
        gl.where(p3 > 0, p3 * _gdn_column(h, 6), 0.0)
        + u0 * (d123 * _gdn_coefficient(gram, 6, 1))
        + u1 * (d23 * _gdn_coefficient(gram, 6, 3))
        + u2 * (d3 * _gdn_coefficient(gram, 6, 5))
        + u3 * _gdn_coefficient(gram, 6, 7)
    )
    return (o0, o1, o2, o3), (u0, u1, u2, u3)


@gluon.jit
def _gdn_concat_rows(lhs, rhs):
    rows: gl.constexpr = lhs.shape[0]
    cols: gl.constexpr = lhs.shape[1]
    stacked = gl.permute(gl.join(lhs, rhs), (2, 0, 1))
    return gl.reshape(stacked, (2 * rows, cols))


@gluon.jit
def _gdn_four_record_weights(
    record_base,
    first,
    length,
    value_rows,
    i_hv,
    WIDTH: gl.constexpr,
    H: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    WARPS: gl.constexpr,
    value_axis: gl.constexpr,
):
    scan_layout: gl.constexpr = gl.BlockedLayout([1], [32], [WARPS], [0])
    ranks = gl.arange(0, 4, layout=scan_layout)
    gate_records = record_base + (first + ranks).to(gl.int64) * WIDTH
    gates = gl.load(gate_records + H * K + HV * V + i_hv, first + ranks < length, 0.0)
    rank_axis: gl.constexpr = gl.SliceLayout(0, value_axis)
    ranks_v = first + gl.arange(0, 4, layout=rank_axis)
    delta = gl.load(
        record_base
        + ranks_v[None, :].to(gl.int64) * WIDTH
        + H * K
        + i_hv * V
        + value_rows[:, None],
        ranks_v[None, :] < length,
        0.0,
    )
    return _gdn_weight_four_records(gates, delta, WARPS, value_axis)


@gluon.jit
def _gdn_weight_four_records(
    gates, delta, WARPS: gl.constexpr, value_axis: gl.constexpr
):
    scan_layout: gl.constexpr = gl.BlockedLayout([1], [32], [WARPS], [0])
    ranks = gl.arange(0, 4, layout=scan_layout)
    g0 = _gdn_scalar(gates, 0)
    g1 = _gdn_scalar(gates, 1)
    g2 = _gdn_scalar(gates, 2)
    g3 = _gdn_scalar(gates, 3)
    through_two = g3 + g2
    through_one = through_two + g1
    weights = gl.exp(
        gl.where(
            ranks == 0,
            through_one,
            gl.where(ranks == 1, through_two, gl.where(ranks == 2, g3, 0.0)),
        )
    )
    decay = gl.exp(through_one + g0)
    rank_axis: gl.constexpr = gl.SliceLayout(0, value_axis)
    weights = gl.convert_layout(weights, rank_axis)
    return delta * weights[None, :], decay


@gluon.jit
def _gdn_add_four_record_projections(dense, projections, delta, decay):
    dense = gl.where(decay > 0, dense * decay, 0.0)
    dh = delta.to(gl.bfloat16)
    dl = (delta - dh.to(gl.float32)).to(gl.bfloat16)
    ph = projections.to(gl.bfloat16)
    pl = (projections - ph.to(gl.float32)).to(gl.bfloat16)
    # Pack all four high/residual combinations into one physical K16.
    left_halves = _gdn_concat_rows(gl.permute(dh, (1, 0)), gl.permute(dl, (1, 0)))
    left = gl.permute(_gdn_concat_rows(left_halves, left_halves), (1, 0))
    right = _gdn_concat_rows(_gdn_concat_rows(ph, ph), _gdn_concat_rows(pl, pl))
    return _gdn_mma_v2(left, right, dense)


@gluon.jit(
    do_not_specialize=[
        "T",
        "stride_q_t",
        "stride_k_t",
        "stride_v_t",
        "stride_a_t",
        "stride_b_t",
        "record_slot_stride",
        "record_slot_count",
    ],
    do_not_specialize_on_alignment=["a", "b"],
)
def gdn_chain_verify_kernel_warp_tma(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    o,
    h0_desc,
    h0_indices,
    records,
    record_slots,
    previous_rows,
    previous_lengths,
    record_slot_stride,
    record_slot_count,
    scale,
    T,
    stride_q_t,
    stride_k_t,
    stride_v_t,
    stride_a_t,
    stride_b_t,
    h0_upper_desc,
    H: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BV: gl.constexpr,
    WARPS: gl.constexpr,
    ENABLE_PDL: gl.constexpr,
    FUSE_FIRST_HISTORY_TILE: gl.constexpr,
    ALIGNED_RETAINED: gl.constexpr,
    ALIGNED_FIRST_VALUE: gl.constexpr,
    PACKED_QK_SCALE: gl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    i_v = gl.program_id(0)
    i_n = gl.program_id(1).to(gl.int64)
    i_hv = gl.program_id(2)
    i_h = i_hv // (HV // H)
    base_t = i_n * T
    value_start = i_v * BV
    value_axis: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [WARPS, 1], [0, 1])
    value_rows = value_start + gl.arange(0, BV, layout=gl.SliceLayout(1, value_axis))
    checkpoint_columns: gl.constexpr = h0_desc.block_type.shape[-1]
    staged_checkpoint: gl.constexpr = checkpoint_columns != K
    if staged_checkpoint:
        # The two metadata arrays have one entry per batch row, including
        # rows with an invalid checkpoint index.
        slot_id = gl.load(record_slots + i_n)
        previous_row = gl.load(previous_rows + i_n)
    idx = gl.load(h0_indices + i_n).to(gl.int32)
    if idx < 0:
        for t in gl.static_range(4):
            zero_out = o + ((base_t + t) * HV + i_hv) * V + value_rows
            gl.store(zero_out, 0, t < T)
    else:
        tma_bar = gl.allocate_shared_memory(
            gl.int64, (1,), gl.nvidia.blackwell.mbarrier.MBarrierLayout()
        )
        gl.nvidia.blackwell.mbarrier.init(tma_bar, count=1)
        state_tile = gl.allocate_shared_memory(
            gl.bfloat16, h0_desc.block_type.shape, h0_desc.layout
        )
        panel_rows: gl.constexpr = h0_desc.block_type.shape[-2]
        stream_value: gl.constexpr = panel_rows != BV
        if stream_value:
            gl.static_assert(WARPS == 1 and FUSE_FIRST_HISTORY_TILE and K == 128)
            gl.static_assert(2 * panel_rows == BV)
        if staged_checkpoint:
            gl.static_assert(K == 128 and checkpoint_columns == 32 and WARPS == 1)
            gl.static_assert(not stream_value)
            tail_bar = gl.allocate_shared_memory(
                gl.int64, (1,), gl.nvidia.blackwell.mbarrier.MBarrierLayout()
            )
            gl.nvidia.blackwell.mbarrier.init(tail_bar, count=1)
            plane1 = gl.allocate_shared_memory(
                gl.bfloat16, h0_desc.block_type.shape, h0_desc.layout
            )
            upper_bar = gl.allocate_shared_memory(
                gl.int64, (1,), gl.nvidia.blackwell.mbarrier.MBarrierLayout()
            )
            gl.nvidia.blackwell.mbarrier.init(upper_bar, count=1)
            upper_state = gl.allocate_shared_memory(
                gl.bfloat16, h0_upper_desc.block_type.shape, h0_upper_desc.layout
            )
        key_axis: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [WARPS, 1], [1, 0])
        early_qk_addresses: gl.constexpr = staged_checkpoint or stream_value
        if early_qk_addresses:
            rows = gl.arange(0, 8, layout=gl.SliceLayout(1, key_axis))
            keys = gl.arange(0, K, layout=gl.SliceLayout(0, key_axis))
            time = rows // 2
            is_key = (rows & 1) != 0
            row_mask = time < T
            q_ptr = q + (base_t + time[:, None]) * stride_q_t + i_h * K + keys[None, :]
            k_ptr = k + (base_t + time[:, None]) * stride_k_t + i_h * K + keys[None, :]
        if staged_checkpoint:
            # Current Q/K and the first checkpoint packet are independent.
            # Start the lane loads before adding the K32 TMA to the queue.
            raw_bf16 = gl.load(
                gl.where(is_key[:, None], k_ptr, q_ptr), row_mask[:, None], 0
            )

        gl.nvidia.blackwell.mbarrier.expect(
            tma_bar, 2 * panel_rows * checkpoint_columns
        )
        gl.nvidia.blackwell.tma.async_load(
            h0_desc, (idx, i_hv, value_start, 0), tma_bar, state_tile
        )

        stage_first_value: gl.constexpr = stream_value and ALIGNED_FIRST_VALUE
        if stage_first_value:
            first_read_layout: gl.constexpr = gl.BlockedLayout(
                [1, 1], [1, 32], [1, WARPS], [1, 0]
            )
            # The first V64 panel is independent of the retained slot and length.
            # Its copies join the existing first retained-delta group.
            first_copy_layout: gl.constexpr = gl.BlockedLayout(
                [1, 8], [4, 8], [WARPS, 1], [1, 0]
            )
            first_v_smem = gl.allocate_shared_memory(
                gl.bfloat16, (4, panel_rows), gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
            )
            first_token = gl.arange(0, 4, layout=gl.SliceLayout(1, first_copy_layout))
            first_column = gl.arange(
                0, panel_rows, layout=gl.SliceLayout(0, first_copy_layout)
            )
            aligned_v_stride = gl.multiple_of(stride_v_t, 8)
            first_rows = (
                (base_t + first_token[:, None].to(gl.int64)) * aligned_v_stride
                + i_hv * V
                + value_start
            )
            # Dispatch verifies a 16-byte base and row alignment.
            first_rows_base = gl.multiple_of(v + first_rows, (16, 16))
            gl.nvidia.ampere.async_copy.async_load(
                first_v_smem,
                first_rows_base + first_column[None, :],
                mask=first_token[:, None] < T,
            )

        if staged_checkpoint:
            slot = slot_id.to(gl.int64)
        else:
            slot = gl.load(record_slots + i_n).to(gl.int64)
        live_slot = (slot > 0) & (slot < record_slot_count - 1)
        if staged_checkpoint:
            prev = previous_row.to(gl.int64)
        else:
            prev = gl.load(previous_rows + i_n).to(gl.int64)
        length = gl.load(previous_lengths + prev, live_slot & (prev >= 0), 0)
        width: gl.constexpr = H * K + HV * (V + 1)
        record_base = records + slot * record_slot_stride

        stage_first_records: gl.constexpr = (
            FUSE_FIRST_HISTORY_TILE and WARPS == 1 and (BV == 64 or BV == 128)
        )
        if stage_first_records:
            # These slices depend on the record slot and length, independently
            # of the Q/K Gram and the checkpoint MMA below.
            scan_layout: gl.constexpr = gl.BlockedLayout([1], [32], [WARPS], [0])
            copy_layout: gl.constexpr = gl.BlockedLayout(
                [1, 4], [2, 16], [WARPS, 1], [1, 0]
            )
            gates_smem = gl.allocate_shared_memory(
                gl.float32, (4,), gl.SwizzledSharedLayout(1, 1, 1, [0])
            )
            delta_smem = gl.allocate_shared_memory(
                gl.float32, (4, panel_rows), gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
            )
            gate_rank = gl.arange(0, 4, layout=scan_layout)
            gl.nvidia.ampere.async_copy.async_load(
                gates_smem,
                record_base + gate_rank.to(gl.int64) * width + H * K + HV * V + i_hv,
                mask=gate_rank < length,
            )
            delta_rank = gl.arange(0, 4, layout=gl.SliceLayout(1, copy_layout))
            delta_row = value_start + gl.arange(
                0, panel_rows, layout=gl.SliceLayout(0, copy_layout)
            )
            delta_base = record_base + H * K + i_hv * V
            if ALIGNED_RETAINED:
                # Validate each record row's starting alignment at dispatch.
                delta_base = gl.multiple_of(delta_base, 16)
            gl.nvidia.ampere.async_copy.async_load(
                delta_smem,
                delta_base
                + delta_rank[:, None].to(gl.int64) * width
                + delta_row[None, :],
                mask=delta_rank[:, None] < length,
            )
            gl.nvidia.ampere.async_copy.commit_group()

        if not early_qk_addresses:
            rows = gl.arange(0, 8, layout=gl.SliceLayout(1, key_axis))
            keys = gl.arange(0, K, layout=gl.SliceLayout(0, key_axis))
            time = rows // 2
            is_key = (rows & 1) != 0
            row_mask = time < T
            q_ptr = q + (base_t + time[:, None]) * stride_q_t + i_h * K + keys[None, :]
            k_ptr = k + (base_t + time[:, None]) * stride_k_t + i_h * K + keys[None, :]
        if not staged_checkpoint:
            raw_bf16 = gl.load(
                gl.where(is_key[:, None], k_ptr, q_ptr), row_mask[:, None], 0
            )
        if staged_checkpoint:
            # Add only one small plane while Q/K is in flight.
            gl.nvidia.blackwell.mbarrier.expect(
                tail_bar, 2 * panel_rows * checkpoint_columns
            )
            gl.nvidia.blackwell.tma.async_load(
                h0_desc, (idx, i_hv, value_start, 32), tail_bar, plane1
            )
        raw = raw_bf16.to(gl.float32)
        norm = gl.rsqrt(gl.sum(raw * raw, 1) + 1e-6)
        norm *= gl.where(is_key, 1.0, scale)
        bits = norm.to(gl.int32, bitcast=True)
        exponent = bits & 0x7F800000
        normal = (exponent > 0) & (exponent < 0x7F800000)
        power = gl.where(
            normal, (bits & -0x00800000).to(gl.float32, bitcast=True), norm
        )
        gain = gl.where(
            normal, ((bits & 0x7FFFFF) | 0x3F800000).to(gl.float32, bitcast=True), 1.0
        )
        if PACKED_QK_SCALE:
            packed = gl.inline_asm_elementwise(
                "mul.rn.bf16x2 $0, $1, $2;",
                constraints="=r,r,r",
                args=[raw_bf16, power[:, None].to(gl.bfloat16)],
                dtype=gl.bfloat16,
                is_pure=True,
                pack=2,
            )
        else:
            packed = (raw * power[:, None]).to(gl.bfloat16)
        register_qk: gl.constexpr = WARPS == 1 and K == 128
        if not register_qk:
            qk_smem = gl.allocate_shared_memory(
                gl.bfloat16, (8, K), gl.NVMMASharedLayout(128, 16), packed
            )

        mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
            [2, 0], [WARPS, 1], [16, 8]
        )
        packed_t = gl.permute(packed, (1, 0))
        coeff_axis: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, WARPS], [1, 0])
        products4 = gl.full((4, 8), 0.0, gl.float32, value_axis)
        if FUSE_FIRST_HISTORY_TILE:
            record_ids = gl.arange(0, 4, layout=gl.SliceLayout(1, key_axis))
            prior_keys = record_base + i_h * K + record_ids.to(gl.int64) * width
            if ALIGNED_RETAINED:
                # The retained arena base and both row strides are 16-byte aligned.
                prior_keys = gl.multiple_of(prior_keys, 16)
            prior_k4 = gl.load(
                prior_keys[:, None] + keys[None, :],
                (record_ids < length)[:, None],
                0.0,
            )
            if staged_checkpoint:
                # The retained key demand precedes the remaining large
                # checkpoint transfer. Its conversion and Gram overlap it.
                gl.nvidia.blackwell.mbarrier.expect(upper_bar, 2 * panel_rows * 64)
                gl.nvidia.blackwell.tma.async_load(
                    h0_upper_desc, (idx, i_hv, value_start, 64), upper_bar, upper_state
                )
            kh4 = prior_k4.to(gl.bfloat16)
            kl4 = (prior_k4 - kh4.to(gl.float32)).to(gl.bfloat16)
            old_halves = gl.convert_layout(_gdn_concat_rows(kh4, kl4), key_axis)
            lhs = _gdn_concat_rows(packed, old_halves)
            fused = _gdn_mma_v2(
                lhs, packed_t, gl.full((16, 8), 0.0, gl.float32, mma_layout)
            )
            # Four rows and eight columns fill a warp. Put the row groups
            # into its registers so both splits reuse the same lane layout.
            groups_layout: gl.constexpr = gl.BlockedLayout(
                [1, 1, 2, 2], [4, 8, 1, 1], [WARPS, 1, 1, 1], [1, 0, 2, 3]
            )
            groups = gl.permute(gl.reshape(fused, (2, 2, 4, 8)), (2, 3, 1, 0))
            groups = gl.convert_layout(groups, groups_layout)
            gram_pairs, prior_pairs = gl.split(groups)
            prior_hi, prior_lo = gl.split(prior_pairs)
            gram_rows = gl.reshape(gl.permute(gram_pairs, (2, 0, 1)), (8, 8))
            gram = gl.convert_layout(gram_rows, coeff_axis)
            products4 = gl.convert_layout(prior_hi + prior_lo, value_axis)
        else:
            gram = _gdn_mma_v2(
                packed, packed_t, gl.full((8, 8), 0.0, gl.float32, mma_layout)
            )
            gram = gl.convert_layout(gram, coeff_axis)
        gain_q = gl.convert_layout(gain, gl.SliceLayout(1, coeff_axis))
        gain_k = gl.convert_layout(gain, gl.SliceLayout(0, coeff_axis))
        gram *= gain_q[:, None] * gain_k[None, :]

        append_keys = (
            record_base + (length.to(gl.int64) + time[:, None]) * width + i_h * K
        )
        store_key = live_slot & (i_v == 0) & (i_hv % (HV // H) == 0)
        gl.store(
            append_keys + keys[None, :],
            raw * norm[:, None],
            store_key & (row_mask & is_key)[:, None],
        )

        if FUSE_FIRST_HISTORY_TILE:
            first_delta = gl.full((BV, 4), 0.0, gl.float32, value_axis)
            first_decay = 1.0
            if stage_first_records:
                gl.nvidia.ampere.async_copy.wait_group(0)
            if length > 0 and not stream_value:
                if stage_first_records:
                    staged_gates = gates_smem.load(scan_layout)
                    staged_delta = delta_smem.permute((1, 0)).load(value_axis)
                    first_delta, first_decay = _gdn_weight_four_records(
                        staged_gates, staged_delta, WARPS, value_axis
                    )
                else:
                    first_delta, first_decay = _gdn_four_record_weights(
                        record_base,
                        0,
                        length,
                        value_rows,
                        i_hv,
                        width,
                        H,
                        HV,
                        K,
                        V,
                        WARPS,
                        value_axis,
                    )
        else:
            updates = gl.full((BV, 8), 0.0, gl.float32, value_axis)
            prior_decay = 1.0
            if length > 0:
                if length <= 4:
                    record_ids = gl.arange(0, 4, layout=gl.SliceLayout(1, key_axis))
                    prior = record_base + record_ids.to(gl.int64) * width
                    prior_k4 = gl.load(
                        prior[:, None] + i_h * K + keys[None, :],
                        (record_ids < length)[:, None],
                        0.0,
                    )
                    kh4 = prior_k4.to(gl.bfloat16)
                    kl4 = (prior_k4 - kh4.to(gl.float32)).to(gl.bfloat16)
                    products4 = gl.full((4, 8), 0.0, gl.float32, mma_layout)
                    products4 = _gdn_mma_v2(kh4, packed_t, products4)
                    products4 = _gdn_mma_v2(kl4, packed_t, products4)
                    products4 = gl.convert_layout(products4, value_axis)
                    suffix4 = 0.0
                    for reverse in gl.static_range(4):
                        rank = 3 - reverse
                        record = record_base + rank * width
                        gate = gl.load(
                            record + H * K + HV * V + i_hv, rank < length, 0.0
                        )
                        update = gl.load(
                            record + H * K + i_hv * V + value_rows, rank < length, 0.0
                        )
                        indexes = gl.full((1, 8), rank, gl.int32, value_axis)
                        projection = gl.sum(gl.gather(products4, indexes, axis=0), 0)
                        updates = gl.fma(
                            (gl.exp(suffix4) * update)[:, None],
                            projection[None, :],
                            updates,
                        )
                        suffix4 += gate
                    prior_decay = gl.exp(suffix4)
                else:
                    record_rows = gl.arange(0, 16, layout=gl.SliceLayout(1, key_axis))
                    prior_row = record_base + record_rows.to(gl.int64) * width
                    prior_k = gl.load(
                        prior_row[:, None] + i_h * K + keys[None, :],
                        (record_rows < length)[:, None],
                        0.0,
                    )
                    kh = prior_k.to(gl.bfloat16)
                    kl = (prior_k - kh.to(gl.float32)).to(gl.bfloat16)
                    prev_proj = gl.full((16, 8), 0.0, gl.float32, mma_layout)
                    prev_proj = _gdn_mma_v2(kh, packed_t, prev_proj)
                    prev_proj = _gdn_mma_v2(kl, packed_t, prev_proj)
                    prev_proj = gl.convert_layout(prev_proj, key_axis)
                    log_dst = prior_row + H * K + HV * V + i_hv
                    log_decays = gl.load(log_dst, record_rows < length, 0.0)
                    # A scan needs a 1D blocked layout with contiguous lanes.
                    scan_layout: gl.constexpr = gl.BlockedLayout(
                        [1], [32], [WARPS], [0]
                    )
                    ranks = gl.arange(0, 16, layout=scan_layout)
                    log_decays = gl.convert_layout(log_decays, scan_layout)
                    suffix = gl.associative_scan(log_decays, 0, _gdn_add, reverse=True)
                    after = gl.gather(suffix, gl.minimum(ranks + 1, 15), axis=0)
                    weight = gl.exp(gl.where(ranks < 15, after, 0.0))
                    prior_decay = gl.exp(gl.sum(log_decays, 0))
                    rank_idx = gl.arange(0, 16, layout=gl.SliceLayout(0, value_axis))
                    weight = gl.convert_layout(weight, gl.SliceLayout(0, value_axis))
                    delta = gl.load(
                        record_base
                        + rank_idx[None, :].to(gl.int64) * width
                        + H * K
                        + i_hv * V
                        + value_rows[:, None],
                        (rank_idx < length)[None, :],
                        0.0,
                    )
                    delta *= weight[None, :]
                    dh = delta.to(gl.bfloat16)
                    dl = (delta - dh.to(gl.float32)).to(gl.bfloat16)
                    ph = prev_proj.to(gl.bfloat16)
                    pl = (prev_proj - ph.to(gl.float32)).to(gl.bfloat16)
                    partial = gl.full((BV, 8), 0.0, gl.float32, mma_layout)
                    partial = _gdn_mma_v2(dh, ph, partial)
                    partial = _gdn_mma_v2(dh, pl, partial)
                    partial = _gdn_mma_v2(dl, ph, partial)
                    updates = gl.convert_layout(partial, value_axis)

        gate_t = gl.arange(0, 4, layout=gl.SliceLayout(1, key_axis))
        gate_rows = base_t + gate_t
        dt = gl.load(a + gate_rows * stride_a_t + i_hv, gate_t < T, 0).to(gl.float32)
        dt += gl.load(dt_bias + i_hv).to(gl.float32)
        a_log = gl.load(A_log + i_hv).to(gl.float32)
        b_logit = gl.load(b + gate_rows * stride_b_t + i_hv, gate_t < T, 0).to(
            gl.float32
        )
        log_gate = gl.where(
            gate_t < T,
            gl.maximum(
                -gl.exp(a_log) * gl.where(dt <= 20.0, gl.log(1.0 + gl.exp(dt)), dt),
                -1.0e30,
            ),
            0.0,
        )
        beta = gl.where(gate_t < T, 1.0 / (1.0 + gl.exp(-b_logit)), 0.0)

        if not stream_value:
            values = ()
            for t in gl.static_range(4):
                values += (
                    gl.load(
                        v + (base_t + t) * stride_v_t + i_hv * V + value_rows,
                        t < T,
                        0.0,
                    ).to(gl.float32),
                )
        qk_operand: gl.constexpr = gl.DotOperandLayout(1, mma_layout, 2)
        if register_qk:
            # K64 is a register bit in the warp MMA's K128 operand layout.
            warp_qk: gl.constexpr = gl.to_linear_layout(qk_operand, (K, 8))
        if register_qk and stream_value:
            qk = gl.convert_layout(packed_t, warp_qk)
            first_qk, second_qk = gl.split(
                gl.permute(gl.reshape(qk, (2, 64, 8)), (1, 2, 0))
            )

        for panel in gl.static_range(BV // panel_rows):
            panel_value_rows = (
                value_start
                + panel * panel_rows
                + gl.arange(0, panel_rows, layout=gl.SliceLayout(1, value_axis))
            )
            if staged_checkpoint:
                dense = gl.full((panel_rows, 8), 0.0, gl.float32, mma_layout)
                qk = gl.convert_layout(packed_t, warp_qk)
                qk_first, qk_second = gl.split(
                    gl.permute(gl.reshape(qk, (2, 64, 8)), (1, 2, 0))
                )
                qk_zero, qk_one = gl.split(
                    gl.permute(gl.reshape(qk_first, (2, 32, 8)), (1, 2, 0))
                )
                gl.nvidia.blackwell.mbarrier.wait(tma_bar, phase=0)
                first_h = state_tile.reshape((panel_rows, checkpoint_columns)).load(
                    gl.DotOperandLayout(0, mma_layout, 2)
                )
                dense = gl.nvidia.ampere.mma_v2(
                    first_h, gl.convert_layout(qk_zero, qk_operand), dense
                )
                gl.nvidia.blackwell.mbarrier.wait(tail_bar, phase=0)
                second_h = plane1.reshape((panel_rows, checkpoint_columns)).load(
                    gl.DotOperandLayout(0, mma_layout, 2)
                )
                dense = gl.nvidia.ampere.mma_v2(
                    second_h, gl.convert_layout(qk_one, qk_operand), dense
                )
                gl.nvidia.blackwell.mbarrier.wait(upper_bar, phase=0)
                upper_h = upper_state.reshape((panel_rows, 64)).load(
                    gl.DotOperandLayout(0, mma_layout, 2)
                )
                dense = gl.nvidia.ampere.mma_v2(
                    upper_h, gl.convert_layout(qk_second, qk_operand), dense
                )
                gl.nvidia.blackwell.mbarrier.invalidate(tail_bar)
                gl.nvidia.blackwell.mbarrier.invalidate(upper_bar)
            else:
                gl.nvidia.blackwell.mbarrier.wait(tma_bar, phase=panel)
                checkpoint = state_tile.reshape((panel_rows, K))
                dense = gl.full((panel_rows, 8), 0.0, gl.float32, mma_layout)
                if register_qk and not stream_value:
                    qk = gl.convert_layout(packed_t, warp_qk)
                    first_qk, second_qk = gl.split(
                        gl.permute(gl.reshape(qk, (2, 64, 8)), (1, 2, 0))
                    )
                for offset in gl.static_range(0, K, 64):
                    h_frag = checkpoint.slice(offset, 64, dim=1).load(
                        gl.DotOperandLayout(0, mma_layout, 2)
                    )
                    if register_qk:
                        tile_qk = first_qk if offset == 0 else second_qk
                        qk_frag = gl.convert_layout(tile_qk, qk_operand)
                    else:
                        qk_frag = (
                            qk_smem.slice(offset, 64, dim=1)
                            .permute((1, 0))
                            .load(qk_operand)
                        )
                    dense = gl.nvidia.ampere.mma_v2(h_frag, qk_frag, dense)
            if stream_value and panel == 0:
                # Both checkpoint halves have been consumed by this warp. Fill
                # the same addresses while it finishes replay and output for V64.
                gl.nvidia.blackwell.mbarrier.expect(tma_bar, 2 * panel_rows * K)
                gl.nvidia.blackwell.tma.async_load(
                    h0_desc,
                    (idx, i_hv, value_start + panel_rows, 0),
                    tma_bar,
                    state_tile,
                )
            else:
                gl.nvidia.blackwell.mbarrier.invalidate(tma_bar)
            if FUSE_FIRST_HISTORY_TILE:
                if length > 0:
                    if stream_value:
                        if panel == 1:
                            gl.nvidia.ampere.async_copy.wait_group(0)
                        panel_gates = gates_smem.load(scan_layout)
                        panel_delta = delta_smem.permute((1, 0)).load(value_axis)
                        if panel == 0:
                            # The first delta tile is in registers. Refill its
                            # slab alongside the checkpoint while replay runs.
                            gl.nvidia.ampere.async_copy.async_load(
                                delta_smem,
                                delta_base
                                + delta_rank[:, None].to(gl.int64) * width
                                + delta_row[None, :]
                                + panel_rows,
                                mask=delta_rank[:, None] < length,
                            )
                            gl.nvidia.ampere.async_copy.commit_group()
                        weighted_delta, decay = _gdn_weight_four_records(
                            panel_gates, panel_delta, WARPS, value_axis
                        )
                    else:
                        weighted_delta, decay = first_delta, first_decay
                    dense = _gdn_add_four_record_projections(
                        dense, products4, weighted_delta, decay
                    )
                # Consume and retire each group of four before loading the next.
                # The dense projection carries the decay and updates from prior groups.
                for first in range(4, length, 4):
                    ranks = first + gl.arange(0, 4, layout=gl.SliceLayout(1, key_axis))
                    prior = record_base + ranks.to(gl.int64) * width
                    prior_k = gl.load(
                        prior[:, None] + i_h * K + keys[None, :],
                        (ranks < length)[:, None],
                        0.0,
                    )
                    kh = prior_k.to(gl.bfloat16)
                    kl = (prior_k - kh.to(gl.float32)).to(gl.bfloat16)
                    products = gl.full((4, 8), 0.0, gl.float32, mma_layout)
                    products = _gdn_mma_v2(kh, packed_t, products)
                    products = _gdn_mma_v2(kl, packed_t, products)
                    products = gl.convert_layout(products, value_axis)
                    delta, decay = _gdn_four_record_weights(
                        record_base,
                        first,
                        length,
                        panel_value_rows,
                        i_hv,
                        width,
                        H,
                        HV,
                        K,
                        V,
                        WARPS,
                        value_axis,
                    )
                    dense = _gdn_add_four_record_projections(
                        dense, products, delta, decay
                    )
                h = gl.convert_layout(dense, value_axis)
            else:
                h = gl.convert_layout(dense, value_axis)
                h = gl.where(prior_decay > 0, h * prior_decay, 0.0) + updates
            gain_v = gl.convert_layout(gain, gl.SliceLayout(0, value_axis))
            h *= gain_v[None, :]

            if stream_value:
                values = ()
                for t in gl.static_range(4):
                    if stage_first_value and panel == 0:
                        first_value = first_v_smem.slice(t, 1, dim=0).load(
                            first_read_layout
                        )
                        value = gl.convert_layout(
                            gl.sum(first_value.to(gl.float32), 0),
                            gl.SliceLayout(1, value_axis),
                        )
                    else:
                        value = gl.load(
                            v + (base_t + t) * stride_v_t + i_hv * V + panel_value_rows,
                            t < T,
                            0.0,
                        ).to(gl.float32)
                    values += (value,)
            outputs, corrections = _gdn_solve_four_columns(
                h, gram, values, log_gate, beta
            )
            for t in gl.static_range(4):
                out_record = record_base + (length.to(gl.int64) + t) * width
                p_o = o + ((base_t + t) * HV + i_hv) * V + panel_value_rows
                gl.store(p_o, outputs[t].to(o.dtype.element_ty), t < T)
                gl.store(
                    out_record + H * K + i_hv * V + panel_value_rows,
                    corrections[t],
                    live_slot & (t < T),
                )
                gl.store(
                    out_record + H * K + HV * V + i_hv,
                    _gdn_scalar(log_gate, t),
                    live_slot & (t < T) & (i_v == 0) & (panel == 0),
                )
