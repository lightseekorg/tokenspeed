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

"""GFX950 Gluon KDA decode kernels using V-major recurrent state."""

from __future__ import annotations

import dataclasses
import functools

import torch
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, tl, triton
from tokenspeed_kernel_amd.ops._kda_records import (
    kda_records_launch_metadata,
    kda_retained_panel,
    validate_kda_retained_verify,
)

cdna4 = gl.amd.cdna4

# The verify projects the gate in-kernel up to 64 rows and from six tokens per
# request; other batches run the projection as a GEMM first.
_INLINE_GATE_MAX_ROWS = 64
_INLINE_GATE_MIN_TOKENS = 6


def _kda_inline_gate(rows: int, tokens_per_sequence: int) -> bool:
    return (
        rows <= _INLINE_GATE_MAX_ROWS or tokens_per_sequence >= _INLINE_GATE_MIN_TOKENS
    )


def _kda_value_splits(batch: int) -> int:
    return max(1, min(8, 16 // triton.next_power_of_2(batch)))


# Verify programs at their two-wave occupancy: eight-wave programs fit one per
# CU, four-wave programs two. Eight waves lose from eight tokens per request.
_EIGHT_WAVE_MAX_TOKENS = 6


@functools.cache
def _num_cus(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _kda_verify_warps(
    heads: int, batch: int, value_splits: int, tokens: int, cus: int
) -> int:
    """Waves per verify program: eight walk half as many panels while every
    program still has a CU to itself (5-21 requests at 12 heads on 256 CUs),
    four past that."""
    if (
        tokens <= _EIGHT_WAVE_MAX_TOKENS
        and value_splits <= 2
        and heads * batch * value_splits <= cus
    ):
        return 8
    return 4


def _kda_staged_records(capacity: int, value_splits: int, tokens: int) -> int:
    # Staging pays off once a multi-token program replays the records for four
    # or more panels. Each staged record takes 1.5 KB of LDS per program.
    if tokens == 1 or value_splits > 2:
        return 0
    return min(triton.next_power_of_2(capacity), 16)


@gluon.jit
def _kda_conv_step(
    history0, history1, history2, current, weight0, weight1, weight2, weight3
):
    """Apply one four-tap depthwise convolution step and SiLU."""
    value = (
        history0 * weight0 + history1 * weight1 + history2 * weight2 + current * weight3
    ).to(gl.float32)
    return value * (1.0 / (1.0 + gl.exp(-value)))


@gluon.jit
def _kda_decay(raw_gate, dt_bias, a_value, HAS_LOWER_BOUND: gl.constexpr, LOWER_BOUND):
    """Convert the projected raw gate to the recurrent multiplicative decay."""
    gate = raw_gate + dt_bias
    if HAS_LOWER_BOUND:
        log_decay = LOWER_BOUND / (1.0 + gl.exp(-(a_value * gate)))
    else:
        softplus = gl.maximum(gate, 0.0) + gl.log(1.0 + gl.exp(-gl.abs(gate)))
        log_decay = -a_value * softplus
    return gl.exp(log_decay)


@gluon.jit
def _kda_recurrent_step(running, key, query, value, beta, key_query):
    """Apply one delta-rule update and return the updated state and output.

    The update and the output round as explicit FMAs. Left to the compiler,
    the contraction can differ between a kernel's unrolled tokens and between
    the kernels that share this step.
    """
    prediction = gl.sum(running * key[None, :], axis=1)
    prior_output = gl.sum(running * query[None, :], axis=1)
    delta = beta * (value - prediction)
    running = gl.fma(delta[:, None], key[None, :], running)
    return running, gl.fma(delta, key_query, prior_output), delta


@gluon.jit
def _kda_qkvd_indices(
    head_idx, H: gl.constexpr, D: gl.constexpr, WARPS: gl.constexpr = 4
):
    """Map Q/K/V/decay lanes to their input channels."""
    layout: gl.constexpr = gl.BlockedLayout([4 * D // (64 * WARPS)], [64], [WARPS], [0])
    offsets = gl.arange(0, 4 * D, layout=layout)
    slot_id = offsets // D
    local_offset = offsets - slot_id * D
    projection_width: gl.constexpr = H * D
    qkv_channel = (
        gl.where(
            slot_id == 1,
            projection_width,
            gl.where(slot_id == 2, 2 * projection_width, 0),
        )
        + head_idx * D
        + local_offset
    )
    return qkv_channel, slot_id, local_offset, slot_id == 3


@gluon.jit
def _kda_value_panels(vectors, D: gl.constexpr, VALUE_LAYOUT: gl.constexpr):
    """Load the eight 16-wide value panels from a packed Q/K/V/decay row."""
    return (
        vectors.slice(2 * D + 0, 16, dim=0).load(VALUE_LAYOUT),
        vectors.slice(2 * D + 16, 16, dim=0).load(VALUE_LAYOUT),
        vectors.slice(2 * D + 32, 16, dim=0).load(VALUE_LAYOUT),
        vectors.slice(2 * D + 48, 16, dim=0).load(VALUE_LAYOUT),
        vectors.slice(2 * D + 64, 16, dim=0).load(VALUE_LAYOUT),
        vectors.slice(2 * D + 80, 16, dim=0).load(VALUE_LAYOUT),
        vectors.slice(2 * D + 96, 16, dim=0).load(VALUE_LAYOUT),
        vectors.slice(2 * D + 112, 16, dim=0).load(VALUE_LAYOUT),
    )


@gluon.jit(
    launch_metadata=kda_records_launch_metadata,
    do_not_specialize=[
        "MIXED_ROW_STRIDE",
        "QKV_RING_SLOT_STRIDE",
        "QKV_RING_HEAD_STRIDE",
        "GATE_ROW_STRIDE",
        "F_A_ROW_STRIDE",
        "BETA_ROW_STRIDE",
        "STATE_POOL_PAGE_STRIDE",
        "NUM_POOL_SLOTS",
        "LOWER_BOUND",
        "u_slot_stride",
        "u_head_stride",
        "u_pos_stride",
        "kg_slot_stride",
        "kg_head_stride",
        "kg_pos_stride",
        "read_stride",
        "query_stride",
        "slot_count",
        "slot_stride",
        "d_page_stride",
        "d_head_stride",
        "d_pos_stride",
        "length_stride",
        "live_stride",
        "NORM_GATE_ROW_STRIDE",
        "NORM_EPS",
    ],
)
def gluon_kda_fused_paged_verify_nostore_vmajor_gfx950(
    mixed_qkv: tl.const,
    qkv_ring,
    conv_weights: tl.const,
    qkv_ring_heads: tl.const,
    raw_g: tl.const,
    f_a_out: tl.const,
    f_b_weight: tl.const,
    beta_logits: tl.const,
    state_pool: tl.const,
    read_indices: tl.const,
    output,
    correction,
    query_start_loc,
    retained_key,
    retained_decay,
    retained_length,
    live_indices,
    record_slots,
    u_channel_stride,
    k_channel_stride,
    d_page_stride,
    d_head_stride,
    d_pos_stride,
    d_channel_stride,
    length_stride,
    live_stride,
    slot_stride,
    u_slot_stride,
    u_head_stride,
    u_pos_stride,
    kg_slot_stride,
    kg_head_stride,
    kg_pos_stride,
    read_stride,
    query_stride,
    slot_count,
    a_log: tl.const,
    dt_bias: tl.const,
    norm_gate: tl.const,
    norm_weight: tl.const,
    H: gl.constexpr,
    D: gl.constexpr,
    F_A: gl.constexpr,
    TOKENS_PER_SEQUENCE: gl.constexpr,
    TOKEN_WIDTH: gl.constexpr,
    BATCH_TOKENS: gl.constexpr,
    VALUE_SPLITS: gl.constexpr,
    MIXED_ROW_STRIDE,
    QKV_RING_SLOT_STRIDE,
    CONV_WEIGHT_ROW_STRIDE: gl.constexpr,
    CONV_WEIGHT_COL_STRIDE: gl.constexpr,
    QKV_RING_HEAD_STRIDE,
    QKV_RING_ROW_STRIDE: gl.constexpr,
    GATE_ROW_STRIDE,
    F_A_ROW_STRIDE,
    BETA_ROW_STRIDE,
    CAPACITY: gl.constexpr,
    STAGED_RECORDS: gl.constexpr,
    STATE_POOL_PAGE_STRIDE,
    NUM_POOL_SLOTS,
    HAS_LOWER_BOUND: gl.constexpr,
    LOWER_BOUND,
    NORM_GATE_ROW_STRIDE,
    NORM_EPS,
    WARPS: gl.constexpr = 4,
):
    """Verify candidates into request-slot U, normalized K and decay history.

    BATCH_TOKENS projects inline gates with one MFMA tile and normalizes Q/K
    across the window. It supports up to 16 tokens. The first STAGED_RECORDS
    accepted records are replayed from LDS, any later ones from global memory.
    A norm_gate applies the gated output RMSNorm to the BF16 output, which
    needs one value split. WARPS waves split each state panel's value rows,
    so eight waves walk half as many 32-row panels as four.
    """
    head_program_idx = gl.program_id(0)
    head_idx = head_program_idx // VALUE_SPLITS
    value_split_idx = head_program_idx % VALUE_SPLITS
    sequence_idx = gl.program_id(1).to(gl.int64)

    # Physical state tiles are [V, K].
    state_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8],
        [4, 16],
        [WARPS, 1],
        [1, 0],
    )
    key_layout: gl.constexpr = gl.SliceLayout(0, state_layout)
    value_layout: gl.constexpr = gl.SliceLayout(1, state_layout)
    key_offsets = gl.arange(0, D, layout=key_layout)
    compact_layout: gl.constexpr = gl.BlockedLayout([1], [64], [WARPS], [0])
    output_offsets = gl.arange(0, D, layout=compact_layout)
    shared_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    # The same unswizzled rows, viewed whole for the batched token passes.
    rows_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    shared_vectors = gl.allocate_shared_memory(
        gl.float32, [TOKEN_WIDTH, 4 * D], shared_layout
    )
    if raw_g is None:
        if BATCH_TOKENS:
            # Tokens are the tile's rows and this head's gate channels its
            # columns; rows past the window only feed unused LDS rows.
            gate_layout: gl.constexpr = gl.amd.AMDMFMALayout(
                version=4,
                instr_shape=[16, 16, 32],
                transposed=True,
                warps_per_cta=[1, WARPS],
            )
            gate_lhs: gl.constexpr = gl.DotOperandLayout(0, gate_layout, k_width=8)
            gate_rhs: gl.constexpr = gl.DotOperandLayout(1, gate_layout, k_width=8)
            rhs_k = gl.arange(0, F_A, layout=gl.SliceLayout(1, gate_rhs))
            rhs_n = gl.arange(0, D, layout=gl.SliceLayout(0, gate_rhs))
            f_b_tile = gl.load(
                f_b_weight + (head_idx * D + rhs_n)[None, :] * F_A + rhs_k[:, None]
            )
            gate_rows = gl.arange(0, D, layout=gl.SliceLayout(0, gate_layout))
            projected_decay = gl.allocate_shared_memory(
                gl.float32, [16, D], shared_layout
            )
        else:
            projection_layout: gl.constexpr = gl.BlockedLayout(
                [1, 8], [16, 4], [WARPS, 1], [1, 0]
            )
            gate_rows = gl.arange(0, D, layout=gl.SliceLayout(1, projection_layout))
            f_a_offsets = gl.arange(0, F_A, layout=gl.SliceLayout(0, projection_layout))
            f_b_tile = gl.load(
                f_b_weight
                + (head_idx * D + gate_rows)[:, None] * F_A
                + f_a_offsets[None, :]
            )
            projected_decay = gl.allocate_shared_memory(
                gl.float32, [TOKENS_PER_SEQUENCE, D], shared_layout
            )
        gate_bias = gl.load(dt_bias + head_idx * D + gate_rows).to(gl.float32)
    token_base = gl.load(query_start_loc + sequence_idx * query_stride).to(gl.int64)
    token_count = (
        gl.load(query_start_loc + (sequence_idx + 1) * query_stride).to(gl.int64)
        - token_base
    )
    output_base = (token_base * H + head_idx) * D

    read_idx = gl.load(read_indices + sequence_idx * read_stride)
    recurrent_idx = gl.load(live_indices + sequence_idx.to(gl.int64) * live_stride).to(
        gl.int64
    )
    slot = gl.load(record_slots + sequence_idx.to(gl.int64) * slot_stride).to(gl.int64)
    # The prepare's snapshot: the ring row of this request's first candidate.
    qkv_ring_head = gl.load(
        qkv_ring_heads + sequence_idx.to(gl.int64) * QKV_RING_HEAD_STRIDE
    ).to(gl.int64)
    # Candidates append after the request slot's accepted records. Every
    # layer shares the slot's count; one outside
    # [0, CAPACITY - TOKENS_PER_SEQUENCE] overflowed, and the prepare folded
    # its records into the live page, so none apply.
    start = gl.load(
        retained_length + slot * length_stride,
        mask=(slot >= 0) & (slot < slot_count),
        other=-1,
    ).to(gl.int64)
    start = gl.where((start < 0) | (start > CAPACITY - TOKENS_PER_SEQUENCE), 0, start)
    valid_read = (
        (read_idx > 0)
        & (read_idx < NUM_POOL_SLOTS)
        & (recurrent_idx > 0)
        & (recurrent_idx < NUM_POOL_SLOTS)
        & (slot >= 0)
        & (slot < slot_count)
    )
    if not valid_read:
        if value_split_idx == 0:
            for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
                gl.store(
                    output + output_base + token_offset * H * D + output_offsets,
                    0.0,
                    mask=token_offset < token_count,
                )
        return

    RING: gl.constexpr = TOKENS_PER_SEQUENCE + 3
    valid = (
        (qkv_ring_head >= 0)
        & (qkv_ring_head < RING)
        & (start >= 0)
        & (token_count >= 0)
        & (token_count <= TOKENS_PER_SEQUENCE)
        & (start + token_count <= CAPACITY)
    )
    gl.device_assert(valid, "invalid retained history bounds")
    if not valid:
        return
    if token_count == 0:
        return
    # Rows past the window reload the last live row instead of masking the
    # loads: a uniform mask becomes a branch with a memory wait per load. Only
    # masked stores consume those rows.
    last_row = token_base + token_count - 1

    read_base = recurrent_idx * STATE_POOL_PAGE_STRIDE + head_idx * D * D
    # Widen bounded one-token panels while keeping the same prefetch window.
    panel_rows: gl.constexpr = (
        32
        if TOKENS_PER_SEQUENCE == 1 and VALUE_SPLITS == 1 and HAS_LOWER_BOUND
        else 4 * WARPS
    )
    panel_count: gl.constexpr = D // panel_rows
    panel_value_offsets = gl.arange(0, panel_rows, layout=value_layout)

    panels_per_split: gl.constexpr = panel_count // VALUE_SPLITS

    # Start the first state load before preparing the token vectors.
    off_pipe = ()
    raw_pipe = ()
    if VALUE_SPLITS == 1:
        _off = panel_value_offsets[:, None] * D + key_offsets[None, :]
        _raw = gl.load(state_pool + read_base + _off, cache_modifier=".cg").to(
            gl.float32
        )
        off_pipe = (_off,)
        raw_pipe = (_raw,)
    else:
        first_offsets = (
            panel_value_offsets[:, None]
            + value_split_idx * panels_per_split * panel_rows
        ) * D + key_offsets[None, :]
        first_raw = gl.load(
            state_pool + read_base + first_offsets, cache_modifier=".cg"
        ).to(gl.float32)

    # Process Q/K/V/decay together so Q/K/V share convolution loads.
    # Decay lanes use Q as an in-bounds dummy address and skip state writes.
    qkv_channel, slot_id, local_offset, is_decay = _kda_qkvd_indices(
        head_idx, H, D, WARPS
    )

    # The slot's ring keeps the 3 inputs before the window at rows
    # (head - 3 + i) mod RING, and takes candidate t at row (head + t) mod RING.
    qkv_ring_rows = qkv_ring + slot * QKV_RING_SLOT_STRIDE
    history_row0 = qkv_ring_head - 3
    history_row0 = gl.where(history_row0 < 0, history_row0 + RING, history_row0)
    history_row1 = qkv_ring_head - 2
    history_row1 = gl.where(history_row1 < 0, history_row1 + RING, history_row1)
    history_row2 = qkv_ring_head - 1
    history_row2 = gl.where(history_row2 < 0, history_row2 + RING, history_row2)
    qkv_history0 = gl.load(
        qkv_ring_rows + history_row0 * QKV_RING_ROW_STRIDE + qkv_channel
    ).to(gl.float32)
    qkv_history1 = gl.load(
        qkv_ring_rows + history_row1 * QKV_RING_ROW_STRIDE + qkv_channel
    ).to(gl.float32)
    qkv_history2 = gl.load(
        qkv_ring_rows + history_row2 * QKV_RING_ROW_STRIDE + qkv_channel
    ).to(gl.float32)
    qkv_weight_base = conv_weights + qkv_channel * CONV_WEIGHT_ROW_STRIDE
    weight0 = gl.load(qkv_weight_base)
    weight1 = gl.load(qkv_weight_base + CONV_WEIGHT_COL_STRIDE)
    weight2 = gl.load(qkv_weight_base + 2 * CONV_WEIGHT_COL_STRIDE)
    weight3 = gl.load(qkv_weight_base + 3 * CONV_WEIGHT_COL_STRIDE)
    decay_channel = head_idx * D + local_offset
    a_value = gl.exp(gl.load(a_log + head_idx).to(gl.float32))

    # Issue every token's inputs before the first record store: CDNA retires
    # loads and stores through one in-order counter, so a load issued after a
    # store also waits for that store.
    qkv_inputs = ()
    f_a_values = ()
    raw_gate_values = ()
    beta_inputs = ()
    for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
        load_idx = gl.minimum(token_base + token_offset, last_row)
        qkv_inputs += (gl.load(mixed_qkv + load_idx * MIXED_ROW_STRIDE + qkv_channel),)
        if raw_g is not None:
            raw_gate_values += (
                gl.load(raw_g + load_idx * GATE_ROW_STRIDE + decay_channel).to(
                    gl.float32
                ),
            )
        elif not BATCH_TOKENS:
            f_a_values += (gl.load(f_a_out + load_idx * F_A_ROW_STRIDE + f_a_offsets),)
        beta_inputs += (gl.load(beta_logits + load_idx * BETA_ROW_STRIDE + head_idx),)
    if norm_gate is not None:
        # Each token's BF16 output row, complete once every panel has run.
        output_rows = gl.allocate_shared_memory(
            gl.float32, [TOKEN_WIDTH, D], shared_layout
        )
    if raw_g is not None:
        decay_bias = gl.load(dt_bias + decay_channel).to(gl.float32)
    elif BATCH_TOKENS:
        lhs_tokens = gl.arange(0, 16, layout=gl.SliceLayout(1, gate_lhs))
        lhs_k = gl.arange(0, F_A, layout=gl.SliceLayout(0, gate_lhs))
        lhs_rows = gl.minimum(token_base + lhs_tokens, last_row)
        f_a_tile = gl.load(
            f_a_out + lhs_rows[:, None] * F_A_ROW_STRIDE + lhs_k[None, :]
        )
        projected_gates = (
            cdna4.mfma(f_a_tile, f_b_tile, gl.zeros([16, D], gl.float32, gate_layout))
            .to(mixed_qkv.dtype.element_ty)
            .to(gl.float32)
        )
        projected_decay.reinterpret(gl.float32, [16, D], rows_layout).store(
            _kda_decay(
                projected_gates,
                gate_bias[None, :],
                a_value,
                HAS_LOWER_BOUND,
                LOWER_BOUND,
            )
        )

    # Every panel replays the same accepted records, so stage them in LDS
    # once rather than one dependent round trip per record and panel. Rows
    # past the slot's records are fetched but never applied.
    if STAGED_RECORDS > 0:
        staged_positions = gl.minimum(
            gl.arange(0, STAGED_RECORDS, layout=gl.SliceLayout(1, state_layout)),
            CAPACITY - 1,
        ).to(gl.int64)[:, None]
        staged_channels = key_offsets.to(gl.int64)[None, :]
        retained_u = gl.allocate_shared_memory(
            gl.float32, [STAGED_RECORDS, D], shared_layout
        )
        retained_k = gl.allocate_shared_memory(
            gl.float32, [STAGED_RECORDS, D], shared_layout
        )
        retained_d = gl.allocate_shared_memory(
            gl.float32, [STAGED_RECORDS, D], shared_layout
        )
        retained_u.reinterpret(gl.float32, [STAGED_RECORDS, D], rows_layout).store(
            gl.load(
                correction
                + slot * u_slot_stride
                + head_idx.to(gl.int64) * u_head_stride
                + staged_positions * u_pos_stride
                + staged_channels * u_channel_stride
            )
        )
        retained_k.reinterpret(gl.float32, [STAGED_RECORDS, D], rows_layout).store(
            gl.load(
                retained_key
                + slot * kg_slot_stride
                + head_idx.to(gl.int64) * kg_head_stride
                + staged_positions * kg_pos_stride
                + staged_channels * k_channel_stride
            )
        )
        retained_d.reinterpret(gl.float32, [STAGED_RECORDS, D], rows_layout).store(
            gl.load(
                retained_decay
                + slot * d_page_stride
                + head_idx.to(gl.int64) * d_head_stride
                + staged_positions * d_pos_stride
                + staged_channels * d_channel_stride
            )
        )

    for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
        qkv_input_raw = qkv_inputs[token_offset]
        # One value split retains the pre-convolution bytes for commit, in
        # the candidate's ring row.
        kept_row = qkv_ring_head + token_offset
        kept_row = gl.where(kept_row >= RING, kept_row - RING, kept_row)
        gl.store(
            qkv_ring_rows + kept_row * QKV_RING_ROW_STRIDE + qkv_channel,
            qkv_input_raw.to(qkv_ring.dtype.element_ty),
            mask=(value_split_idx == 0) & (slot_id != 3) & (token_offset < token_count),
        )
        qkv_input = qkv_input_raw.to(gl.float32)
        qkv_value = _kda_conv_step(
            qkv_history0,
            qkv_history1,
            qkv_history2,
            qkv_input,
            weight0,
            weight1,
            weight2,
            weight3,
        )

        # Verify and recovery must normalize the same activation-dtype K.
        qkv_value = qkv_value.to(mixed_qkv.dtype.element_ty).to(gl.float32)

        if raw_g is not None:
            raw_gate_value = raw_gate_values[token_offset]
        elif not BATCH_TOKENS:
            f_a_value = f_a_values[token_offset]
            projected_gate = (
                gl.sum(
                    f_b_tile.to(gl.float32) * f_a_value.to(gl.float32)[None, :], axis=1
                )
                .to(mixed_qkv.dtype.element_ty)
                .to(gl.float32)
            )
        if raw_g is None:
            if not BATCH_TOKENS:
                decay_value = _kda_decay(
                    projected_gate, gate_bias, a_value, HAS_LOWER_BOUND, LOWER_BOUND
                )
                projected_decay.index(token_offset).store(decay_value)
            shared_vectors.index(token_offset).store(qkv_value)
        else:
            decay_value = _kda_decay(
                raw_gate_value,
                decay_bias,
                a_value,
                HAS_LOWER_BOUND,
                LOWER_BOUND,
            )
            combined = gl.where(is_decay, decay_value, qkv_value)
            shared_vectors.index(token_offset).store(combined)

        qkv_history0 = qkv_history1
        qkv_history1 = qkv_history2
        qkv_history2 = qkv_input

    if BATCH_TOKENS:
        # One lane row per token instead of every lane row and warp repeating
        # the window; the per-token path's in-lane order and lane tree remain.
        norm_layout: gl.constexpr = gl.BlockedLayout(
            [1, 8], [4, 16], [2, WARPS // 2], [1, 0]
        )
        token_rows = shared_vectors.reinterpret(
            gl.float32, [TOKEN_WIDTH, 4 * D], rows_layout
        )
        q_rows = token_rows.slice(0, D, dim=1)
        k_rows = token_rows.slice(D, D, dim=1)
        q_tile = q_rows.load(norm_layout)
        k_tile = k_rows.load(norm_layout)
        q_tile *= gl.rsqrt(gl.sum(q_tile * q_tile, axis=1) + 1e-6)[:, None] * (D**-0.5)
        k_tile *= gl.rsqrt(gl.sum(k_tile * k_tile, axis=1) + 1e-6)[:, None]
        # Warps share rows: every read lands before any normalized write.
        gl.barrier()
        q_rows.store(q_tile)
        k_rows.store(k_tile)
        gl.barrier()

    q_values = ()
    k_values = ()
    decay_values = ()
    beta_values = ()
    key_queries = ()
    value_panels_by_token = ()
    for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
        vectors = shared_vectors.index(token_offset)
        q_value = vectors.slice(0, D, dim=0).load(key_layout)
        k_value = vectors.slice(D, D, dim=0).load(key_layout)
        if not BATCH_TOKENS:
            q_value *= gl.rsqrt(gl.sum(q_value * q_value, axis=0) + 1e-6) * (D**-0.5)
            k_value *= gl.rsqrt(gl.sum(k_value * k_value, axis=0) + 1e-6)
        if raw_g is None:
            decay = projected_decay.index(token_offset).load(key_layout)
        else:
            decay = vectors.slice(3 * D, D, dim=0).load(key_layout)
        owner = (value_split_idx == 0) & (token_offset < token_count)
        gl.store(
            retained_key
            + slot * kg_slot_stride
            + head_idx.to(gl.int64) * kg_head_stride
            + (start + token_offset) * kg_pos_stride
            + key_offsets.to(gl.int64) * k_channel_stride,
            k_value,
            mask=owner,
        )
        gl.store(
            retained_decay
            + slot * d_page_stride
            + head_idx.to(gl.int64) * d_head_stride
            + (start + token_offset) * d_pos_stride
            + key_offsets.to(gl.int64) * d_channel_stride,
            decay,
            mask=owner,
        )
        beta_value = beta_inputs[token_offset].to(gl.float32)
        beta_value = 1.0 / (1.0 + gl.exp(-beta_value))
        if panel_rows == 16:
            value_panels = _kda_value_panels(vectors, D, value_layout)
        else:
            value_panels = ()
            for vector_panel_idx in gl.static_range(panel_count):
                value_panels += (
                    vectors.slice(
                        2 * D + vector_panel_idx * panel_rows, panel_rows, dim=0
                    ).load(value_layout),
                )
        q_values = q_values + (q_value,)
        k_values = k_values + (k_value,)
        decay_values = decay_values + (decay,)
        beta_values = beta_values + (beta_value,)
        key_queries = key_queries + (gl.sum(k_value * q_value, axis=0),)
        value_panels_by_token = value_panels_by_token + (value_panels,)

    # Assign each panel to one value split. With one split, the same equation
    # owns every panel and the pipeline window carries loads between iterations.
    pipeline_depth: gl.constexpr = (
        64 // panel_rows if VALUE_SPLITS == 1 and TOKENS_PER_SEQUENCE == 1 else 1
    )
    # Issue more state loads after gate preparation releases the weight registers.
    if VALUE_SPLITS == 1:
        for prefetch_idx in gl.static_range(1, pipeline_depth):
            prefetch_offsets = (
                panel_value_offsets[:, None] + prefetch_idx * panel_rows
            ) * D + key_offsets[None, :]
            prefetch_raw = gl.load(
                state_pool + read_base + prefetch_offsets, cache_modifier=".cg"
            ).to(gl.float32)
            off_pipe = off_pipe + (prefetch_offsets,)
            raw_pipe = raw_pipe + (prefetch_raw,)
    if STAGED_RECORDS > 0:
        gl.barrier()
    for panel_idx in gl.static_range(panel_count):
        if value_split_idx == panel_idx // panels_per_split:
            if VALUE_SPLITS == 1:
                panel_offsets = off_pipe[0]
                running = raw_pipe[0]
                # Issue the next panel before this panel's stores; see above.
                next_idx = panel_idx + pipeline_depth
                if next_idx < panel_count:
                    next_offsets = (
                        panel_value_offsets[:, None] + next_idx * panel_rows
                    ) * D + key_offsets[None, :]
                    next_raw = gl.load(
                        state_pool + read_base + next_offsets, cache_modifier=".cg"
                    ).to(gl.float32)
                    off_pipe = off_pipe[1:] + (next_offsets,)
                    raw_pipe = raw_pipe[1:] + (next_raw,)
                else:
                    off_pipe = off_pipe[1:] + (off_pipe[-1],)
                    raw_pipe = raw_pipe[1:] + (raw_pipe[-1],)
            elif panel_idx % panels_per_split == 0:
                panel_offsets = first_offsets
                running = first_raw
            else:
                panel_offsets = (
                    panel_value_offsets[:, None] + panel_idx * panel_rows
                ) * D + key_offsets[None, :]
                running = gl.load(
                    state_pool + read_base + panel_offsets, cache_modifier=".cg"
                ).to(gl.float32)

            if STAGED_RECORDS > 0:
                for position in gl.static_range(STAGED_RECORDS):
                    if position < start:
                        u = (
                            retained_u.index(position)
                            .slice(panel_idx * panel_rows, panel_rows, dim=0)
                            .load(value_layout)
                        )
                        k = retained_k.index(position).load(key_layout)
                        d = retained_d.index(position).load(key_layout)
                        running = running * d[None, :] + u[:, None] * k[None, :]
            running = kda_retained_panel(
                running,
                correction,
                retained_key,
                retained_decay,
                slot,
                head_idx,
                start,
                u_slot_stride,
                u_head_stride,
                u_pos_stride,
                u_channel_stride,
                kg_slot_stride,
                kg_head_stride,
                kg_pos_stride,
                k_channel_stride,
                d_page_stride,
                d_head_stride,
                d_pos_stride,
                d_channel_stride,
                panel_idx * panel_rows + panel_value_offsets,
                key_offsets,
                STAGED_RECORDS,
            )

            for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
                q_value = q_values[token_offset]
                k_value = k_values[token_offset]
                decay = decay_values[token_offset]
                value_panel = value_panels_by_token[token_offset][panel_idx]
                beta_value = beta_values[token_offset]

                running *= decay[None, :]
                running, panel_out, delta = _kda_recurrent_step(
                    running,
                    k_value,
                    q_value,
                    value_panel,
                    beta_value,
                    key_queries[token_offset],
                )
                if norm_gate is not None:
                    output_rows.index(token_offset).slice(
                        panel_idx * panel_rows, panel_rows, dim=0
                    ).store(panel_out.to(output.dtype.element_ty).to(gl.float32))
                else:
                    gl.store(
                        output
                        + output_base
                        + token_offset * H * D
                        + panel_idx * panel_rows
                        + panel_value_offsets,
                        panel_out.to(output.dtype.element_ty),
                        mask=token_offset < token_count,
                    )
                gl.store(
                    correction
                    + slot * u_slot_stride
                    + head_idx.to(gl.int64) * u_head_stride
                    + (start + token_offset) * u_pos_stride
                    + (panel_idx * panel_rows + panel_value_offsets).to(gl.int64)
                    * u_channel_stride,
                    delta,
                    mask=token_offset < token_count,
                )

    if norm_gate is not None:
        # Loaded only now: held across the panels, the gates cost occupancy.
        norm_scale = gl.load(norm_weight + output_offsets).to(gl.float32)
        gates = ()
        for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
            load_idx = gl.minimum(token_base + token_offset, last_row)
            gates += (
                gl.load(
                    norm_gate
                    + load_idx * NORM_GATE_ROW_STRIDE
                    + head_idx * D
                    + output_offsets
                ),
            )
        # Warps own different value rows of every token's output.
        gl.barrier()
        for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
            core = output_rows.index(token_offset).load(compact_layout)
            rstd = gl.rsqrt(gl.sum(core * core, axis=0) / D + NORM_EPS)
            gate = gates[token_offset].to(gl.float32)
            normed = core * rstd * norm_scale * (1.0 / (1.0 + gl.exp(-gate)))
            gl.store(
                output + output_base + token_offset * H * D + output_offsets,
                normed.to(output.dtype.element_ty),
                mask=token_offset < token_count,
            )


@gluon.jit(
    launch_metadata=kda_records_launch_metadata,
    # Strides keep their divisibility specialization so the record and state
    # loads stay 16 bytes wide; pool sizes and batch bounds change per call.
    do_not_specialize=[
        "NUM_POOL_SLOTS",
        "LOWER_BOUND",
        "slot_count",
        "NORM_EPS",
        "max_row",
    ],
)
def gluon_kda_retained_verify_head_gfx950(
    mixed_qkv: tl.const,
    qkv_ring,
    conv_weights: tl.const,
    qkv_ring_heads: tl.const,
    f_a_out: tl.const,
    f_b_weight: tl.const,
    beta_logits: tl.const,
    state_pool: tl.const,
    read_indices: tl.const,
    output,
    correction,
    query_start_loc,
    retained_key,
    retained_decay,
    retained_length,
    live_indices,
    record_slots,
    u_channel_stride,
    k_channel_stride,
    d_page_stride,
    d_head_stride,
    d_pos_stride,
    d_channel_stride,
    length_stride,
    live_stride,
    slot_stride,
    u_slot_stride,
    u_head_stride,
    u_pos_stride,
    kg_slot_stride,
    kg_head_stride,
    kg_pos_stride,
    read_stride,
    query_stride,
    slot_count,
    max_row,
    a_log: tl.const,
    dt_bias: tl.const,
    norm_gate: tl.const,
    norm_weight: tl.const,
    H: gl.constexpr,
    D: gl.constexpr,
    TOKENS_PER_SEQUENCE: gl.constexpr,
    TOKEN_WIDTH: gl.constexpr,
    MIXED_ROW_STRIDE,
    QKV_RING_SLOT_STRIDE,
    CONV_WEIGHT_ROW_STRIDE: gl.constexpr,
    CONV_WEIGHT_COL_STRIDE: gl.constexpr,
    QKV_RING_HEAD_STRIDE,
    QKV_RING_ROW_STRIDE: gl.constexpr,
    F_A_ROW_STRIDE,
    BETA_ROW_STRIDE,
    CAPACITY: gl.constexpr,
    STAGED_RECORDS: gl.constexpr,
    STATE_POOL_PAGE_STRIDE,
    NUM_POOL_SLOTS,
    HAS_LOWER_BOUND: gl.constexpr,
    LOWER_BOUND,
    NORM_GATE_ROW_STRIDE,
    NORM_EPS,
    WARPS: gl.constexpr,
):
    """Verify one request's candidates for one head in one workgroup.

    The head's whole [V, K] state stays in registers: eight lanes share each
    value row, so row sums take three lane exchanges, and the tokens walk the
    state once. A wave pair convolves each of Q, K and V, two channels per
    lane, carrying the three history rows in registers so that the Q and K
    norms reduce inside one wave, and one MFMA tile projects the window's
    gates. The first STAGED_RECORDS accepted records are replayed from LDS,
    any later ones from global memory. Corrections, outputs and records are
    stored after the last token; a norm_gate applies the gated output RMSNorm.
    """
    gl.static_assert(D == 128, "head verify holds one 128 x 128 state")
    gl.static_assert(WARPS == 8, "head verify lays the state over eight waves")
    gl.static_assert(TOKEN_WIDTH == 8, "head verify stages eight token rows")
    head_idx = gl.program_id(0)
    sequence_idx = gl.program_id(1).to(gl.int64)

    state_layout: gl.constexpr = gl.BlockedLayout([1, 4], [8, 8], [WARPS, 1], [1, 0])
    key_layout: gl.constexpr = gl.SliceLayout(0, state_layout)
    value_layout: gl.constexpr = gl.SliceLayout(1, state_layout)
    key_offsets = gl.arange(0, D, layout=key_layout)
    value_offsets = gl.arange(0, D, layout=value_layout)
    compact_layout: gl.constexpr = gl.BlockedLayout([1], [64], [WARPS], [0])
    output_offsets = gl.arange(0, D, layout=compact_layout)
    # One token's [Q | K | V | V, channel], a part per wave pair: the fourth
    # part rereads V and the second wave of a pair repeats the first.
    token_layout: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [4, 2], [1, 0])
    staged_layout: gl.constexpr = gl.BlockedLayout([1, 4], [2, 32], [WARPS, 1], [1, 0])
    # Buffers index as rows; whole-buffer passes view them in two dims.
    flat1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    flat2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])

    token_base = gl.load(query_start_loc + sequence_idx * query_stride).to(gl.int64)
    token_count = (
        gl.load(query_start_loc + (sequence_idx + 1) * query_stride).to(gl.int64)
        - token_base
    )
    output_base = (token_base * H + head_idx) * D
    read_idx = gl.load(read_indices + sequence_idx * read_stride)
    recurrent_idx = gl.load(live_indices + sequence_idx * live_stride).to(gl.int64)
    slot = gl.load(record_slots + sequence_idx * slot_stride).to(gl.int64)
    qkv_ring_head = gl.load(qkv_ring_heads + sequence_idx * QKV_RING_HEAD_STRIDE).to(
        gl.int64
    )
    # Candidates append after the request slot's accepted records. Every
    # layer shares the slot's count; one outside
    # [0, CAPACITY - TOKENS_PER_SEQUENCE] overflowed, and the prepare folded
    # its records into the live page, so none apply.
    start = gl.load(
        retained_length + slot * length_stride,
        mask=(slot >= 0) & (slot < slot_count),
        other=-1,
    ).to(gl.int64)
    start = gl.where((start < 0) | (start > CAPACITY - TOKENS_PER_SEQUENCE), 0, start)
    valid_read = (
        (read_idx > 0)
        & (read_idx < NUM_POOL_SLOTS)
        & (recurrent_idx > 0)
        & (recurrent_idx < NUM_POOL_SLOTS)
        & (slot >= 0)
        & (slot < slot_count)
    )
    RING: gl.constexpr = TOKENS_PER_SEQUENCE + 3
    valid_head = (qkv_ring_head >= 0) & (qkv_ring_head < RING)
    valid = (
        valid_head
        & (start >= 0)
        & (token_count >= 0)
        & (token_count <= TOKENS_PER_SEQUENCE)
        & (start + token_count <= CAPACITY)
    )
    gl.device_assert(valid | ~valid_read, "invalid retained history bounds")
    live = valid_read & valid & (token_count > 0)
    # The loads issue before the checks resolve, so their indices stay in
    # bounds; nothing is stored unless the request is live.
    last_row = gl.minimum(
        token_base + gl.minimum(gl.maximum(token_count, 1), TOKENS_PER_SEQUENCE) - 1,
        max_row,
    )
    read_idx = gl.where(valid_read, read_idx, 0)
    recurrent_idx = gl.where(valid_read, recurrent_idx, 0)
    slot = gl.where((slot >= 0) & (slot < slot_count), slot, 0)
    qkv_ring_head = gl.where(valid_read & valid_head, qkv_ring_head, 0)
    start = gl.where(live, start, 0)

    # Issue the inputs, then the accepted records, then the state, and store
    # nothing until the state has landed: loads and stores retire through one
    # in-order counter, so the convolution and the gate projection run while
    # the state streams in only if no store sits behind it.
    parts = gl.arange(0, 4, layout=gl.SliceLayout(1, token_layout))[:, None]
    channels = gl.arange(0, D, layout=gl.SliceLayout(0, token_layout))[None, :]
    conv_channels = gl.minimum(parts, 2) * (H * D) + head_idx * D + channels
    token_inputs = ()
    for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
        load_row = gl.minimum(token_base + token_offset, last_row)
        token_inputs += (
            gl.load(mixed_qkv + load_row * MIXED_ROW_STRIDE + conv_channels),
        )
    qkv_ring_rows = qkv_ring + slot * QKV_RING_SLOT_STRIDE
    history_row0 = qkv_ring_head - 3
    history_row0 = gl.where(history_row0 < 0, history_row0 + RING, history_row0)
    history_row1 = qkv_ring_head - 2
    history_row1 = gl.where(history_row1 < 0, history_row1 + RING, history_row1)
    history_row2 = qkv_ring_head - 1
    history_row2 = gl.where(history_row2 < 0, history_row2 + RING, history_row2)
    history0 = gl.load(
        qkv_ring_rows + history_row0 * QKV_RING_ROW_STRIDE + conv_channels
    ).to(gl.float32)
    history1 = gl.load(
        qkv_ring_rows + history_row1 * QKV_RING_ROW_STRIDE + conv_channels
    ).to(gl.float32)
    history2 = gl.load(
        qkv_ring_rows + history_row2 * QKV_RING_ROW_STRIDE + conv_channels
    ).to(gl.float32)
    weight_base = conv_weights + conv_channels * CONV_WEIGHT_ROW_STRIDE
    weight0 = gl.load(weight_base)
    weight1 = gl.load(weight_base + CONV_WEIGHT_COL_STRIDE)
    weight2 = gl.load(weight_base + 2 * CONV_WEIGHT_COL_STRIDE)
    weight3 = gl.load(weight_base + 3 * CONV_WEIGHT_COL_STRIDE)

    gate_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, WARPS]
    )
    gate_lhs: gl.constexpr = gl.DotOperandLayout(0, gate_layout, k_width=8)
    gate_rhs: gl.constexpr = gl.DotOperandLayout(1, gate_layout, k_width=8)
    rhs_k = gl.arange(0, D, layout=gl.SliceLayout(1, gate_rhs))
    rhs_n = gl.arange(0, D, layout=gl.SliceLayout(0, gate_rhs))
    f_b_tile = gl.load(
        f_b_weight + (head_idx * D + rhs_n)[None, :] * D + rhs_k[:, None]
    )
    lhs_tokens = gl.arange(0, 16, layout=gl.SliceLayout(1, gate_lhs))
    lhs_k = gl.arange(0, D, layout=gl.SliceLayout(0, gate_lhs))
    f_a_tile = gl.load(
        f_a_out
        + gl.minimum(token_base + lhs_tokens, last_row)[:, None] * F_A_ROW_STRIDE
        + lhs_k[None, :]
    )
    gate_tokens = gl.arange(0, 16, layout=gl.SliceLayout(1, gate_layout))[:, None]
    gate_channels = gl.arange(0, D, layout=gl.SliceLayout(0, gate_layout))
    gate_bias = gl.load(dt_bias + head_idx * D + gate_channels).to(gl.float32)
    a_value = gl.exp(gl.load(a_log + head_idx).to(gl.float32))
    beta_inputs = ()
    for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
        beta_inputs += (
            gl.load(
                beta_logits
                + gl.minimum(token_base + token_offset, last_row) * BETA_ROW_STRIDE
                + head_idx
            ),
        )

    # The epilogue gives each token row to one wave.
    rows_layout: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [WARPS, 1], [1, 0])
    row_tokens = gl.arange(0, TOKEN_WIDTH, layout=gl.SliceLayout(1, rows_layout))[
        :, None
    ]
    row_channels = gl.arange(0, D, layout=gl.SliceLayout(0, rows_layout))[None, :]
    if norm_gate is not None:
        gates = gl.load(
            norm_gate
            + gl.minimum(token_base + row_tokens, last_row) * NORM_GATE_ROW_STRIDE
            + head_idx * D
            + row_channels
        ).to(gl.float32)
        norm_scale = gl.load(norm_weight + row_channels).to(gl.float32)

    if STAGED_RECORDS > 0:
        staged_positions = gl.arange(
            0, STAGED_RECORDS, layout=gl.SliceLayout(1, staged_layout)
        ).to(gl.int64)[:, None]
        staged_channels = gl.arange(0, D, layout=gl.SliceLayout(0, staged_layout)).to(
            gl.int64
        )[None, :]
        staged_live = staged_positions < start
        staged_u = gl.load(
            correction
            + slot * u_slot_stride
            + head_idx.to(gl.int64) * u_head_stride
            + staged_positions * u_pos_stride
            + staged_channels * u_channel_stride,
            mask=staged_live,
            other=0.0,
        )
        staged_k = gl.load(
            retained_key
            + slot * kg_slot_stride
            + head_idx.to(gl.int64) * kg_head_stride
            + staged_positions * kg_pos_stride
            + staged_channels * k_channel_stride,
            mask=staged_live,
            other=0.0,
        )
        staged_d = gl.load(
            retained_decay
            + slot * d_page_stride
            + head_idx.to(gl.int64) * d_head_stride
            + staged_positions * d_pos_stride
            + staged_channels * d_channel_stride,
            mask=staged_live,
            other=0.0,
        )

    running = gl.load(
        state_pool
        + recurrent_idx * STATE_POOL_PAGE_STRIDE
        + head_idx * D * D
        + value_offsets[:, None] * D
        + key_offsets[None, :],
        cache_modifier=".cg",
    ).to(gl.float32)
    if not live:
        if not valid_read:
            for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
                gl.store(
                    output + output_base + token_offset * H * D + output_offsets,
                    0.0,
                    mask=token_offset < token_count,
                )
        return

    # Row 4 * token + part.
    vectors = gl.allocate_shared_memory(gl.float32, [TOKEN_WIDTH * 4, D], flat1)
    vector_rows = vectors.reinterpret(gl.float32, [TOKEN_WIDTH * 4, D], flat2)
    key_rows = ()
    for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
        current = token_inputs[token_offset].to(gl.float32)
        convolved = _kda_conv_step(
            history0, history1, history2, current, weight0, weight1, weight2, weight3
        )
        # Verify and recovery must normalize the same activation-dtype K.
        convolved = convolved.to(mixed_qkv.dtype.element_ty).to(gl.float32)
        inverse_norm = gl.rsqrt(gl.sum(convolved * convolved, axis=1) + 1e-6)[:, None]
        normalized = convolved * gl.where(
            parts == 0,
            inverse_norm * (D**-0.5),
            gl.where(parts == 1, inverse_norm, 1.0),
        )
        vector_rows.slice(4 * token_offset, 4, dim=0).store(normalized)
        key_rows += (normalized,)
        history0 = history1
        history1 = history2
        history2 = current

    projected = (
        cdna4.mfma(f_a_tile, f_b_tile, gl.zeros([16, D], gl.float32, gate_layout))
        .to(mixed_qkv.dtype.element_ty)
        .to(gl.float32)
    )
    decay_tile = _kda_decay(
        projected, gate_bias[None, :], a_value, HAS_LOWER_BOUND, LOWER_BOUND
    )
    decays = gl.allocate_shared_memory(gl.float32, [16, D], flat1)
    decays.reinterpret(gl.float32, [16, D], flat2).store(decay_tile)
    if STAGED_RECORDS > 0:
        retained_u = gl.allocate_shared_memory(gl.float32, [STAGED_RECORDS, D], flat1)
        retained_k = gl.allocate_shared_memory(gl.float32, [STAGED_RECORDS, D], flat1)
        retained_d = gl.allocate_shared_memory(gl.float32, [STAGED_RECORDS, D], flat1)
        retained_u.reinterpret(gl.float32, [STAGED_RECORDS, D], flat2).store(staged_u)
        retained_k.reinterpret(gl.float32, [STAGED_RECORDS, D], flat2).store(staged_k)
        retained_d.reinterpret(gl.float32, [STAGED_RECORDS, D], flat2).store(staged_d)
    # Each token's correction and output, stored once every token has run.
    deltas = gl.allocate_shared_memory(gl.float32, [TOKEN_WIDTH, D], flat1)
    outputs = gl.allocate_shared_memory(gl.float32, [TOKEN_WIDTH, D], flat1)
    gl.barrier()

    if STAGED_RECORDS > 0:
        for position in gl.static_range(STAGED_RECORDS):
            if position < start:
                u = retained_u.index(position).load(value_layout)
                k = retained_k.index(position).load(key_layout)
                d = retained_d.index(position).load(key_layout)
                running = running * d[None, :] + u[:, None] * k[None, :]
    running = kda_retained_panel(
        running,
        correction,
        retained_key,
        retained_decay,
        slot,
        head_idx,
        start,
        u_slot_stride,
        u_head_stride,
        u_pos_stride,
        u_channel_stride,
        kg_slot_stride,
        kg_head_stride,
        kg_pos_stride,
        k_channel_stride,
        d_page_stride,
        d_head_stride,
        d_pos_stride,
        d_channel_stride,
        value_offsets,
        key_offsets,
        STAGED_RECORDS,
    )

    for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
        q_value = vectors.index(token_offset * 4).load(key_layout)
        k_value = vectors.index(token_offset * 4 + 1).load(key_layout)
        value = vectors.index(token_offset * 4 + 2).load(value_layout)
        decay = decays.index(token_offset).load(key_layout)
        beta_value = beta_inputs[token_offset].to(gl.float32)
        beta_value = 1.0 / (1.0 + gl.exp(-beta_value))
        running *= decay[None, :]
        running, token_out, delta = _kda_recurrent_step(
            running,
            k_value,
            q_value,
            value,
            beta_value,
            gl.sum(k_value * q_value, axis=0),
        )
        deltas.index(token_offset).store(delta)
        outputs.index(token_offset).store(
            token_out.to(output.dtype.element_ty).to(gl.float32)
        )
    gl.store(
        retained_decay
        + slot * d_page_stride
        + head_idx.to(gl.int64) * d_head_stride
        + (start + gate_tokens) * d_pos_stride
        + gate_channels.to(gl.int64)[None, :] * d_channel_stride,
        decay_tile,
        mask=gate_tokens < token_count,
    )
    for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
        live = token_offset < token_count
        gl.store(
            retained_key
            + slot * kg_slot_stride
            + head_idx.to(gl.int64) * kg_head_stride
            + (start + token_offset) * kg_pos_stride
            + (parts * 0 + channels).to(gl.int64) * k_channel_stride,
            key_rows[token_offset],
            mask=(parts == 1) & live,
        )
        kept_row = qkv_ring_head + token_offset
        kept_row = gl.where(kept_row >= RING, kept_row - RING, kept_row)
        gl.store(
            qkv_ring_rows
            + kept_row * QKV_RING_ROW_STRIDE
            + parts * (H * D)
            + head_idx * D
            + channels,
            token_inputs[token_offset].to(qkv_ring.dtype.element_ty),
            mask=(parts < 3) & live,
        )
    gl.barrier()

    row_live = row_tokens < token_count
    gl.store(
        correction
        + slot * u_slot_stride
        + head_idx.to(gl.int64) * u_head_stride
        + (start + row_tokens) * u_pos_stride
        + row_channels.to(gl.int64) * u_channel_stride,
        deltas.reinterpret(gl.float32, [TOKEN_WIDTH, D], flat2).load(rows_layout),
        mask=row_live,
    )
    core = outputs.reinterpret(gl.float32, [TOKEN_WIDTH, D], flat2).load(rows_layout)
    if norm_gate is not None:
        rstd = gl.rsqrt(gl.sum(core * core, axis=1) / D + NORM_EPS)[:, None]
        core = core * rstd * norm_scale * (1.0 / (1.0 + gl.exp(-gates)))
    gl.store(
        output + output_base + row_tokens * H * D + row_channels,
        core.to(output.dtype.element_ty),
        mask=row_live,
    )


def _split_verify_launch_metadata(grid, kernel, args):
    """Report a full window's work and traffic: the window's updates, the
    most records a window can replay, and the gate projection; the state
    rows, every staged record (padding included), the projection rows and
    the stored window."""
    batch = grid[1]
    heads, dim = args["H"], args["D"]
    tokens, records = args["TOKENS_PER_SEQUENCE"], args["STAGED_RECORDS"]
    replayed = args["CAPACITY"] - tokens
    state = args["state_pool"].element_size()
    activation = args["mixed_qkv"].element_size()
    rows = batch * heads * dim
    return {
        "name": kernel.name,
        # Decay, two products and the update per state element and token; a
        # replayed record's decay and FMA; the gate projection.
        "flops32": 8 * rows * dim * tokens
        + 3 * rows * dim * replayed
        + 2 * batch * tokens * heads * dim * dim,
        "bytes": rows * dim * state
        + 3 * rows * (records + tokens) * 4
        + batch * tokens * (4 * heads * dim + dim + heads) * activation
        + heads * dim * dim * activation,
    }


@gluon.jit
def _kda_multiply(a, b):
    return a * b


@gluon.jit
def _kda_conv_weight_taps(
    conv_weights,
    first_channel,
    part_stride,
    ROWS: gl.constexpr,
    COLUMNS: gl.constexpr,
    ROWS_PER_PART: gl.constexpr,
    CONV_WEIGHT_ROW_STRIDE: gl.constexpr,
    CONV_WEIGHT_COL_STRIDE: gl.constexpr,
    COLUMNS_PER_LANE: gl.constexpr,
    COLUMN_LANES: gl.constexpr,
    WARPS: gl.constexpr,
    LAYOUT: gl.constexpr,
):
    """The four tap weights of a [ROWS, COLUMNS] channel tile in LAYOUT, the
    blocked layout of COLUMNS_PER_LANE x COLUMN_LANES columns and WARPS
    warps along the rows.

    Row r, column c convolves channel first_channel + (r // ROWS_PER_PART) *
    part_stride + c. Each lane loads its channels' four taps together."""
    layout3: gl.constexpr = gl.BlockedLayout(
        [1, COLUMNS_PER_LANE, 4],
        [64 // COLUMN_LANES, COLUMN_LANES, 1],
        [WARPS, 1, 1],
        [2, 1, 0],
    )
    rows = gl.arange(0, ROWS, layout=gl.SliceLayout(1, gl.SliceLayout(2, layout3)))
    columns = gl.arange(
        0, COLUMNS, layout=gl.SliceLayout(0, gl.SliceLayout(2, layout3))
    )
    # The weights' strides are unbounded: 64-bit offsets.
    taps = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, layout3))).to(
        gl.int64
    )
    channels = (
        (first_channel + (rows // ROWS_PER_PART) * part_stride)[:, None]
        + columns[None, :]
    ).to(gl.int64)
    weights = gl.load(
        conv_weights
        + channels[:, :, None] * CONV_WEIGHT_ROW_STRIDE
        + taps[None, None, :] * CONV_WEIGHT_COL_STRIDE
    )
    # Taps 0 and 2, then 1 and 3.
    even, odd = gl.split(gl.reshape(weights, [ROWS, COLUMNS, 2, 2]))
    weight0, weight2 = gl.split(even)
    weight1, weight3 = gl.split(odd)
    return (
        gl.convert_layout(weight0, LAYOUT),
        gl.convert_layout(weight1, LAYOUT),
        gl.convert_layout(weight2, LAYOUT),
        gl.convert_layout(weight3, LAYOUT),
    )


@gluon.jit
def _kda_tap_rows(
    mixed_rows,
    qkv_ring_rows,
    tokens,
    tap: gl.constexpr,
    last_row,
    qkv_ring_head,
    MIXED_ROW_STRIDE,
    QKV_RING_ROW_STRIDE: gl.constexpr,
    RING: gl.constexpr,
):
    """Row pointers of convolution tap ``tap`` (input t - 3 + tap) per token:
    the request's projection row, at most ``last_row``, within the window,
    else the ring row (head + t - 3 + tap) mod RING before it."""
    source = tokens + (tap - 3)
    ring_row = qkv_ring_head + source
    ring_row = gl.where(ring_row < 0, ring_row + RING, ring_row)
    return gl.where(
        source >= 0,
        mixed_rows + gl.minimum(source, last_row) * MIXED_ROW_STRIDE,
        qkv_ring_rows + ring_row * QKV_RING_ROW_STRIDE,
    )


@gluon.jit
def _kda_retained_verify_window(
    head_program_idx,
    sequence_idx,
    # Not const: tap rows select it or the ring per row.
    mixed_qkv,
    qkv_ring,
    conv_weights: tl.const,
    qkv_ring_heads: tl.const,
    f_a_out: tl.const,
    f_b_weight: tl.const,
    beta_logits: tl.const,
    state_pool: tl.const,
    read_indices: tl.const,
    output,
    correction,
    query_start_loc,
    retained_key,
    retained_decay,
    retained_length,
    live_indices,
    record_slots,
    u_channel_stride,
    k_channel_stride,
    d_page_stride,
    d_head_stride,
    d_pos_stride,
    d_channel_stride,
    length_stride,
    live_stride,
    slot_stride,
    u_slot_stride,
    u_head_stride,
    u_pos_stride,
    kg_slot_stride,
    kg_head_stride,
    kg_pos_stride,
    read_stride,
    query_stride,
    slot_count,
    max_row,
    a_log: tl.const,
    dt_bias: tl.const,
    norm_gate: tl.const,
    norm_weight: tl.const,
    H: gl.constexpr,
    D: gl.constexpr,
    TOKENS_PER_SEQUENCE: gl.constexpr,
    TOKEN_WIDTH: gl.constexpr,
    VALUE_SPLITS: gl.constexpr,
    HEAD_LANES: gl.constexpr,
    CHUNKED: gl.constexpr,
    MIXED_ROW_STRIDE,
    QKV_RING_SLOT_STRIDE,
    CONV_WEIGHT_ROW_STRIDE: gl.constexpr,
    CONV_WEIGHT_COL_STRIDE: gl.constexpr,
    QKV_RING_HEAD_STRIDE,
    QKV_RING_ROW_STRIDE: gl.constexpr,
    F_A_ROW_STRIDE,
    BETA_ROW_STRIDE,
    CAPACITY: gl.constexpr,
    STAGED_RECORDS: gl.constexpr,
    STATE_POOL_PAGE_STRIDE,
    NUM_POOL_SLOTS,
    HAS_LOWER_BOUND: gl.constexpr,
    LOWER_BOUND,
    NORM_GATE_ROW_STRIDE,
    NORM_EPS,
    WARPS: gl.constexpr,
):
    """Verify request ``sequence_idx``'s candidates for the D / VALUE_SPLITS
    value rows ``head_program_idx`` names (head head_program_idx //
    VALUE_SPLITS, split head_program_idx % VALUE_SPLITS), with every wave
    of the calling workgroup, which must have WARPS waves.

    The standalone kernel runs one item per program; a persistent caller may
    run several in turn on a fixed set of workgroups (each item starts with a
    barrier before it reuses the LDS buffers).

    Every program of a head convolves the window's Q and K and projects its
    gates; it convolves only its own value rows. All loads issue before the
    first store, the convolution inputs first: CDNA retires loads and stores
    through one in-order counter. The accepted records replay from
    registers, and the outputs, corrections, records and ring rows are stored
    after the last token. The state rows, records and tokens follow the
    value-split panel kernel's equations and lane layout bit for bit. A
    norm_gate (one value split) applies the gated output RMSNorm as the
    per-head kernel does.

    ``qkv_ring`` must hold ``mixed_qkv``'s dtype: each convolution tap reads
    the projection or the ring through one pointer.
    """
    gl.static_assert(D == 128, "split verify convolves 128-channel heads")
    gl.static_assert(
        mixed_qkv.dtype.element_ty == qkv_ring.dtype.element_ty,
        "split verify reads each tap through one pointer: the ring must hold "
        "the projection's dtype",
    )
    gl.static_assert(TOKEN_WIDTH <= 8, "split verify stages up to eight tokens")
    gl.static_assert(TOKENS_PER_SEQUENCE <= TOKEN_WIDTH)
    ROWS: gl.constexpr = D // VALUE_SPLITS
    # The window takes positions [start, start + T); start <= CAPACITY - T.
    RECORDS: gl.constexpr = CAPACITY - TOKENS_PER_SEQUENCE
    STAGED: gl.constexpr = STAGED_RECORDS
    gl.static_assert(STAGED >= RECORDS, "split verify stages every accepted record")
    RING: gl.constexpr = TOKENS_PER_SEQUENCE + 3
    RECORD_PREFETCH: gl.constexpr = 3
    head_idx = head_program_idx // VALUE_SPLITS
    split_idx = head_program_idx % VALUE_SPLITS

    # State rows [value, key] and the Q / K norms reduce in the lane order of
    # the per-head kernel (HEAD_LANES: four keys per lane, eight lanes per
    # row; norms over 64 lanes) or of the panel kernel (eight keys per lane,
    # sixteen lanes per row, also for the norms).
    KEYS_PER_LANE: gl.constexpr = 4 if HEAD_LANES else 8
    ROW_LANES: gl.constexpr = 8 if HEAD_LANES else 16
    # CHUNKED holds the rows as the A operand of FP32 MFMAs instead: one
    # 16-row tile per wave, four consecutive keys per lane.
    window_mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 4], transposed=True, warps_per_cta=[WARPS, 1]
    )
    state_layout: gl.constexpr = (
        gl.DotOperandLayout(0, window_mfma, k_width=4)
        if CHUNKED
        else gl.BlockedLayout(
            [1, KEYS_PER_LANE], [64 // ROW_LANES, ROW_LANES], [WARPS, 1], [1, 0]
        )
    )
    NORM_KEYS_PER_LANE: gl.constexpr = 2 if HEAD_LANES else 8
    NORM_LANES: gl.constexpr = 64 if HEAD_LANES else 16
    qk_layout: gl.constexpr = gl.BlockedLayout(
        [1, NORM_KEYS_PER_LANE], [64 // NORM_LANES, NORM_LANES], [WARPS, 1], [1, 0]
    )
    key_layout: gl.constexpr = gl.SliceLayout(0, state_layout)
    value_layout: gl.constexpr = gl.SliceLayout(1, state_layout)
    key_offsets = gl.arange(0, D, layout=key_layout)
    value_channels = split_idx * ROWS + gl.arange(0, ROWS, layout=value_layout)
    flat1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    flat2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])

    # Q and K of every token as one [2 * TOKEN_WIDTH, D] tile, rows
    # part * TOKEN_WIDTH + token, laid out as the state rows so the norms
    # reduce in the panel kernel's order.
    qk_rows = gl.arange(0, 2 * TOKEN_WIDTH, layout=gl.SliceLayout(1, qk_layout))
    qk_part = qk_rows // TOKEN_WIDTH
    qk_token = qk_rows % TOKEN_WIDTH
    qk_columns = gl.arange(0, D, layout=gl.SliceLayout(0, qk_layout))
    qk_channels = (qk_part * (H * D) + head_idx * D)[:, None] + qk_columns[None, :]
    # This program's value channels, one row per token, spread over every
    # lane: the value conv is elementwise, so its layout is free.
    V_PER_LANE: gl.constexpr = max(1, ROWS * TOKEN_WIDTH // (64 * WARPS))
    V_LANES: gl.constexpr = min(64, ROWS // V_PER_LANE)
    v_layout: gl.constexpr = gl.BlockedLayout(
        [1, V_PER_LANE], [64 // V_LANES, V_LANES], [WARPS, 1], [1, 0]
    )
    v_tokens = gl.arange(0, TOKEN_WIDTH, layout=gl.SliceLayout(1, v_layout))
    v_columns = split_idx * ROWS + gl.arange(
        0, ROWS, layout=gl.SliceLayout(0, v_layout)
    )
    v_channels = (2 * H * D + head_idx * D + v_columns)[None, :] + v_tokens[:, None] * 0

    # Loads that need no request index issue first: convolution weights and
    # the gate projection's weights and bias.
    qk_w0, qk_w1, qk_w2, qk_w3 = _kda_conv_weight_taps(
        conv_weights,
        head_idx * D,
        H * D,
        2 * TOKEN_WIDTH,
        D,
        TOKEN_WIDTH,
        CONV_WEIGHT_ROW_STRIDE,
        CONV_WEIGHT_COL_STRIDE,
        NORM_KEYS_PER_LANE,
        NORM_LANES,
        WARPS,
        qk_layout,
    )
    v_w0, v_w1, v_w2, v_w3 = _kda_conv_weight_taps(
        conv_weights,
        2 * H * D + head_idx * D + split_idx * ROWS,
        0,
        TOKEN_WIDTH,
        ROWS,
        TOKEN_WIDTH,
        CONV_WEIGHT_ROW_STRIDE,
        CONV_WEIGHT_COL_STRIDE,
        V_PER_LANE,
        V_LANES,
        WARPS,
        v_layout,
    )
    gate_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, WARPS]
    )
    gate_lhs: gl.constexpr = gl.DotOperandLayout(0, gate_layout, k_width=8)
    gate_rhs: gl.constexpr = gl.DotOperandLayout(1, gate_layout, k_width=8)
    rhs_k = gl.arange(0, D, layout=gl.SliceLayout(1, gate_rhs))
    rhs_n = gl.arange(0, D, layout=gl.SliceLayout(0, gate_rhs))
    f_b_tile = gl.load(
        f_b_weight + (head_idx * D + rhs_n)[None, :] * D + rhs_k[:, None]
    )
    # The window's decays in a compact [TOKEN_WIDTH, D] tile: the gate tile's
    # last rows are padding, so the decay math runs on the live rows only.
    DECAYS_PER_LANE: gl.constexpr = max(2, TOKEN_WIDTH * D // (64 * WARPS))
    decay_layout: gl.constexpr = gl.BlockedLayout(
        [1, DECAYS_PER_LANE],
        [64 * DECAYS_PER_LANE // D, D // DECAYS_PER_LANE],
        [WARPS, 1],
        [1, 0],
    )
    decay_tokens = gl.arange(0, TOKEN_WIDTH, layout=gl.SliceLayout(1, decay_layout))[
        :, None
    ]
    decay_channels = gl.arange(0, D, layout=gl.SliceLayout(0, decay_layout))[None, :]
    gate_bias = gl.load(dt_bias + head_idx * D + decay_channels).to(gl.float32)
    a_value = gl.exp(gl.load(a_log + head_idx).to(gl.float32))
    rows_layout: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [WARPS, 1], [1, 0])
    row_tokens = gl.arange(0, TOKEN_WIDTH, layout=gl.SliceLayout(1, rows_layout))[
        :, None
    ]
    row_channels = gl.arange(0, D, layout=gl.SliceLayout(0, rows_layout))[None, :]
    if norm_gate is not None:
        gl.static_assert(VALUE_SPLITS == 1, "the output norm needs whole heads")
        norm_scale = gl.load(norm_weight + row_channels).to(gl.float32)
    gl.amd.hint.sched_barrier()

    # The request's indices: one round trip of scalar loads. The request
    # index scales metadata strides the launcher does not bound, so it is
    # 64-bit whatever index the caller passes.
    sequence_idx = sequence_idx.to(gl.int64)
    token_base = gl.load(query_start_loc + sequence_idx * query_stride).to(gl.int64)
    token_count = (
        gl.load(query_start_loc + (sequence_idx + 1) * query_stride).to(gl.int64)
        - token_base
    )
    read_idx = gl.load(read_indices + sequence_idx * read_stride)
    recurrent_idx = gl.load(live_indices + sequence_idx * live_stride).to(gl.int64)
    slot = gl.load(record_slots + sequence_idx * slot_stride).to(gl.int64)
    qkv_ring_head = gl.load(qkv_ring_heads + sequence_idx * QKV_RING_HEAD_STRIDE).to(
        gl.int64
    )
    # All six in flight before any use: scalar loads retire out of order, so
    # a use waits for every one issued before it.
    gl.amd.hint.sched_barrier()
    valid_slot = (slot >= 0) & (slot < slot_count)
    valid_read = (
        (read_idx > 0)
        & (read_idx < NUM_POOL_SLOTS)
        & (recurrent_idx > 0)
        & (recurrent_idx < NUM_POOL_SLOTS)
        & valid_slot
    )
    valid_head = (qkv_ring_head >= 0) & (qkv_ring_head < RING)
    # Every load below issues before the checks resolve, so its indices stay
    # in bounds; nothing is stored unless the request is live. Rows past the
    # window reload its last row (the last row of the batch for an empty
    # request), which only masked stores consume.
    last_row = (
        gl.minimum(
            token_base
            + gl.minimum(gl.maximum(token_count, 1), TOKENS_PER_SEQUENCE)
            - 1,
            max_row,
        )
        - token_base
    )
    recurrent_idx = gl.where(valid_read, recurrent_idx, 0)
    slot = gl.where(valid_slot, slot, 0)
    qkv_ring_head = gl.where(valid_read & valid_head, qkv_ring_head, 0)
    # Per-request bases in 64 bits; offsets within a state head stay 32-bit.
    # Projection, ring and record rows take any strides, so the row indices
    # (last_row, the ring head) and record offsets are 64-bit too.
    mixed_rows = mixed_qkv + token_base * MIXED_ROW_STRIDE
    qkv_ring_rows = qkv_ring + slot * QKV_RING_SLOT_STRIDE
    state_rows = (
        state_pool + recurrent_idx * STATE_POOL_PAGE_STRIDE + head_idx * (D * D)
    )
    record_head = head_idx.to(gl.int64)
    u_records = correction + slot * u_slot_stride + record_head * u_head_stride
    k_records = retained_key + slot * kg_slot_stride + record_head * kg_head_stride
    d_records = retained_decay + slot * d_page_stride + record_head * d_head_stride

    start = gl.load(retained_length + slot * length_stride).to(gl.int64)
    start = gl.where((start < 0) | (start > RECORDS), 0, start)
    running = gl.load(
        state_rows + value_channels[:, None] * D + key_offsets[None, :],
        cache_modifier=".cg",
    ).to(gl.float32)
    # Every accepted record the window may follow, one compact load per
    # tensor; they reach the state rows through LDS. The state and records
    # come from HBM, so they issue ahead of the projection rows.
    staged_layout: gl.constexpr = gl.BlockedLayout([1, 4], [2, 32], [WARPS, 1], [1, 0])
    staged_positions = gl.minimum(
        gl.arange(0, STAGED, layout=gl.SliceLayout(1, staged_layout)), CAPACITY - 1
    ).to(gl.int64)[:, None]
    staged_channels = gl.arange(0, D, layout=gl.SliceLayout(0, staged_layout)).to(
        gl.int64
    )[None, :]
    staged_k = gl.load(
        k_records
        + staged_positions * kg_pos_stride
        + staged_channels * k_channel_stride
    )
    staged_d = gl.load(
        d_records + staged_positions * d_pos_stride + staged_channels * d_channel_stride
    )
    U_LANES: gl.constexpr = 64 if ROWS >= 64 else ROWS
    u_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [64 // U_LANES, U_LANES], [WARPS, 1], [1, 0]
    )
    u_positions = gl.minimum(
        gl.arange(0, STAGED, layout=gl.SliceLayout(1, u_layout)), CAPACITY - 1
    ).to(gl.int64)[:, None]
    u_rows = (
        split_idx * ROWS + gl.arange(0, ROWS, layout=gl.SliceLayout(0, u_layout))
    ).to(gl.int64)[None, :]
    staged_u = gl.load(
        u_records + u_positions * u_pos_stride + u_rows * u_channel_stride
    )
    # The convolution's four taps: inputs t - 3 .. t of each token, the three
    # before the window from the slot's ring rows (head - 3 + i) mod R. Each
    # tap row reads the projection or the ring through one unmasked load: a
    # masked load under a uniform condition becomes a branch whose join
    # waits for every load in flight.
    qk_taps = ()
    v_taps = ()
    for tap in gl.static_range(4):
        qk_taps += (
            gl.load(
                _kda_tap_rows(
                    mixed_rows,
                    qkv_ring_rows,
                    qk_token,
                    tap,
                    last_row,
                    qkv_ring_head,
                    MIXED_ROW_STRIDE,
                    QKV_RING_ROW_STRIDE,
                    RING,
                )[:, None]
                + qk_channels
            ),
        )
        v_taps += (
            gl.load(
                _kda_tap_rows(
                    mixed_rows,
                    qkv_ring_rows,
                    v_tokens,
                    tap,
                    last_row,
                    qkv_ring_head,
                    MIXED_ROW_STRIDE,
                    QKV_RING_ROW_STRIDE,
                    RING,
                )[:, None]
                + v_channels
            ),
        )
    lhs_tokens = gl.arange(0, 16, layout=gl.SliceLayout(1, gate_lhs))
    lhs_k = gl.arange(0, D, layout=gl.SliceLayout(0, gate_lhs))
    f_a_tile = gl.load(
        f_a_out
        + token_base * F_A_ROW_STRIDE
        + gl.minimum(lhs_tokens, last_row)[:, None] * F_A_ROW_STRIDE
        + lhs_k[None, :]
    )
    beta_rows = beta_logits + token_base * BETA_ROW_STRIDE + head_idx
    beta_inputs = ()
    for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
        beta_inputs += (
            gl.load(beta_rows + gl.minimum(token_offset, last_row) * BETA_ROW_STRIDE),
        )
    if norm_gate is not None:
        gates = gl.load(
            norm_gate
            + token_base * NORM_GATE_ROW_STRIDE
            + gl.minimum(row_tokens, last_row) * NORM_GATE_ROW_STRIDE
            + head_idx * D
            + row_channels
        )
    # Keep every load above: the scheduler would otherwise sink loads to
    # their uses and wait for each in turn.
    gl.amd.hint.sched_barrier()

    # No branch until the stores: a load the return paths skip would sink
    # past them to its first use.
    output_rows = output + (token_base * H + head_idx) * D
    valid = (
        valid_head
        & (token_count >= 0)
        & (token_count <= TOKENS_PER_SEQUENCE)
        & (start + token_count <= CAPACITY)
    )
    gl.device_assert(valid | ~valid_read, "invalid retained history bounds")
    # Live requests store their window; a request with an invalid page or
    # slot stores zero outputs only.
    live = valid_read & valid
    tokens_stored = gl.where(valid_read & ~valid, 0, token_count)
    start = gl.where(live, start, 0)

    # Convolve, then normalize Q and K per token.
    qk_value = _kda_conv_step(
        qk_taps[0].to(gl.float32),
        qk_taps[1].to(gl.float32),
        qk_taps[2].to(gl.float32),
        qk_taps[3].to(gl.float32),
        qk_w0,
        qk_w1,
        qk_w2,
        qk_w3,
    )
    # Verify and recovery must normalize the same activation-dtype K.
    qk_value = qk_value.to(mixed_qkv.dtype.element_ty).to(gl.float32)
    inverse_norm = gl.rsqrt(gl.sum(qk_value * qk_value, axis=1) + 1e-6)
    qk_value *= gl.where(qk_part == 0, inverse_norm * (D**-0.5), inverse_norm)[:, None]
    v_value = _kda_conv_step(
        v_taps[0].to(gl.float32),
        v_taps[1].to(gl.float32),
        v_taps[2].to(gl.float32),
        v_taps[3].to(gl.float32),
        v_w0,
        v_w1,
        v_w2,
        v_w3,
    )
    v_value = v_value.to(mixed_qkv.dtype.element_ty).to(gl.float32)
    projected = (
        cdna4.mfma(f_a_tile, f_b_tile, gl.zeros([16, D], gl.float32, gate_layout))
        .to(mixed_qkv.dtype.element_ty)
        .to(gl.float32)
    )
    betas = ()
    for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
        beta_value = beta_inputs[token_offset].to(gl.float32)
        betas += (1.0 / (1.0 + gl.exp(-beta_value)),)
    # A persistent caller's previous item may still read the LDS buffers.
    gl.barrier()
    qk_smem = gl.allocate_shared_memory(gl.float32, [2 * TOKEN_WIDTH, D], flat1)
    qk_smem.reinterpret(gl.float32, [2 * TOKEN_WIDTH, D], flat2).store(qk_value)
    v_smem = gl.allocate_shared_memory(gl.float32, [TOKEN_WIDTH, ROWS], flat1)
    v_smem.reinterpret(gl.float32, [TOKEN_WIDTH, ROWS], flat2).store(v_value)
    gate_smem = gl.allocate_shared_memory(gl.float32, [16, D], flat2)
    gate_smem.store(projected)
    record_k = gl.allocate_shared_memory(gl.float32, [STAGED, D], flat1)
    record_k.reinterpret(gl.float32, [STAGED, D], flat2).store(staged_k)
    record_d = gl.allocate_shared_memory(gl.float32, [STAGED, D], flat1)
    record_d.reinterpret(gl.float32, [STAGED, D], flat2).store(staged_d)
    record_u = gl.allocate_shared_memory(gl.float32, [STAGED, ROWS], flat1)
    record_u.reinterpret(gl.float32, [STAGED, ROWS], flat2).store(staged_u)
    gl.barrier()
    decay_tile = _kda_decay(
        gate_smem.slice(0, TOKEN_WIDTH, dim=0).load(decay_layout),
        gate_bias,
        a_value,
        HAS_LOWER_BOUND,
        LOWER_BOUND,
    )
    decay_smem = gl.allocate_shared_memory(gl.float32, [TOKEN_WIDTH, D], flat1)
    decay_smem.reinterpret(gl.float32, [TOKEN_WIDTH, D], flat2).store(decay_tile)

    if CHUNKED:
        # Only the accepted records: each lane of the MFMA operand holds 32
        # keys, so reading every staged position would cost more than the
        # replay. start is at most RECORDS; LDS rows take 32-bit indices.
        for position in range(start.to(gl.int32)):
            running = gl.fma(
                record_u.index(position).load(value_layout)[:, None],
                record_k.index(position).load(key_layout)[None, :],
                running * record_d.index(position).load(key_layout)[None, :],
            )
    else:
        # Each record's rows load RECORD_PREFETCH records ahead of its update,
        # outside the branches, so the reads overlap the updates. The explicit FMA rounds
        # as the other verify kernels' record loops do.
        pending = ()
        for position in gl.static_range(RECORD_PREFETCH):
            if position < RECORDS:
                pending += (
                    (
                        record_u.index(position).load(value_layout),
                        record_k.index(position).load(key_layout),
                        record_d.index(position).load(key_layout),
                    ),
                )
        for position in gl.static_range(RECORDS):
            record = pending[0]
            pending = pending[1:]
            if position + RECORD_PREFETCH < RECORDS:
                pending += (
                    (
                        record_u.index(position + RECORD_PREFETCH).load(value_layout),
                        record_k.index(position + RECORD_PREFETCH).load(key_layout),
                        record_d.index(position + RECORD_PREFETCH).load(key_layout),
                    ),
                )
            if position < start:
                running = gl.fma(
                    record[0][:, None], record[1][None, :], running * record[2][None, :]
                )

    # The decays are in LDS once every wave has stored its rows.
    gl.barrier()
    if CHUNKED:
        # The window in closed form. With Gamma_t the product of the window's
        # decays through token t, the rows before token t's update are
        # A_t = S0 * Gamma_t + sum_{s<t} delta_s (k_s * Gamma_t / Gamma_s)^T,
        # so S0 @ [k_t * Gamma_t | q_t * Gamma_t] (one FP32 MFMA) and the
        # token pairs' M[t, s] = (k_t * Gamma_t) . (k_s / Gamma_s) and
        # N[t, s] = (q_t * Gamma_t) . (k_s / Gamma_s) give every prediction,
        # correction and output; N[t, t] = q_t . k_t.
        gamma_layout: gl.constexpr = gl.BlockedLayout(
            [TOKEN_WIDTH, 1], [1, 64], [1, WARPS], [0, 1]
        )
        gamma = gl.associative_scan(
            decay_smem.reinterpret(gl.float32, [TOKEN_WIDTH, D], flat2).load(
                gamma_layout
            ),
            0,
            _kda_multiply,
        )
        qk_rows_smem = qk_smem.reinterpret(gl.float32, [2 * TOKEN_WIDTH, D], flat2)
        window_k = qk_rows_smem.slice(TOKEN_WIDTH, TOKEN_WIDTH, dim=0).load(
            gamma_layout
        )
        window_q = qk_rows_smem.slice(0, TOKEN_WIDTH, dim=0).load(gamma_layout)
        window_x = gl.allocate_shared_memory(gl.float32, [16, D], flat2)
        window_x.slice(0, TOKEN_WIDTH, dim=0).store(window_k * gamma)
        window_x.slice(TOKEN_WIDTH, TOKEN_WIDTH, dim=0).store(window_q * gamma)
        if 2 * TOKEN_WIDTH < 16:
            window_x.slice(2 * TOKEN_WIDTH, 16 - 2 * TOKEN_WIDTH, dim=0).store(
                gl.zeros([16 - 2 * TOKEN_WIDTH, D], gl.float32, gamma_layout)
            )
        unscaled_k = gl.allocate_shared_memory(gl.float32, [TOKEN_WIDTH, D], flat1)
        unscaled_k.reinterpret(gl.float32, [TOKEN_WIDTH, D], flat2).store(
            window_k / gamma
        )
        gl.barrier()
        window = cdna4.mfma(
            running,
            window_x.permute([1, 0]).load(gl.DotOperandLayout(1, window_mfma, 4)),
            gl.zeros([ROWS, 16], gl.float32, window_mfma),
        )
        pair_layout: gl.constexpr = gl.BlockedLayout(
            [1, 4], [2, 32], [WARPS, 1], [1, 0]
        )
        scaled = window_x.load(pair_layout)
        pair_columns = gl.arange(0, TOKEN_WIDTH, layout=gl.SliceLayout(0, pair_layout))
        pairs = gl.zeros([16, TOKEN_WIDTH], gl.float32, pair_layout)
        for source in gl.static_range(TOKEN_WIDTH):
            pair = gl.sum(
                scaled
                * unscaled_k.index(source).load(gl.SliceLayout(0, pair_layout))[
                    None, :
                ],
                axis=1,
            )
            pairs = gl.where(pair_columns[None, :] == source, pair[:, None], pairs)
        window_smem = gl.allocate_shared_memory(gl.float32, [ROWS, 16], flat2)
        window_smem.store(window)
        pair_smem = gl.allocate_shared_memory(gl.float32, [16, TOKEN_WIDTH], flat1)
        pair_smem.reinterpret(gl.float32, [16, TOKEN_WIDTH], flat2).store(pairs)
        gl.barrier()

        # Forward substitution per value row, every token in the lane.
        solve_layout: gl.constexpr = gl.BlockedLayout(
            [1, TOKEN_WIDTH], [64, 1], [WARPS, 1], [1, 0]
        )
        solve_tokens = gl.arange(0, TOKEN_WIDTH, layout=gl.SliceLayout(0, solve_layout))
        solve_rows = split_idx * ROWS + gl.arange(
            0, ROWS, layout=gl.SliceLayout(1, solve_layout)
        )
        predicted = window_smem.slice(0, TOKEN_WIDTH, dim=1).load(solve_layout)
        prior = window_smem.slice(TOKEN_WIDTH, TOKEN_WIDTH, dim=1).load(solve_layout)
        values = (
            v_smem.reinterpret(gl.float32, [TOKEN_WIDTH, ROWS], flat2)
            .permute([1, 0])
            .load(solve_layout)
        )
        deltas = gl.zeros([ROWS, TOKEN_WIDTH], gl.float32, solve_layout)
        outputs = gl.zeros([ROWS, TOKEN_WIDTH], gl.float32, solve_layout)
        for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
            column = solve_tokens[None, :] == token_offset
            earlier = pair_smem.index(token_offset).load(
                gl.SliceLayout(0, solve_layout)
            )
            # Only earlier tokens' pairs: a later or padded row's key may be
            # NaN (an FP16 convolution past its range), and its zero delta
            # would not cancel it.
            delta = betas[token_offset] * (
                gl.sum(gl.where(column, values - predicted, 0.0), axis=1)
                - gl.sum(
                    deltas
                    * gl.where(solve_tokens < token_offset, earlier, 0.0)[None, :],
                    axis=1,
                )
            )
            deltas = gl.where(column, delta[:, None], deltas)
            query_pairs = pair_smem.index(TOKEN_WIDTH + token_offset).load(
                gl.SliceLayout(0, solve_layout)
            )
            token_out = gl.sum(gl.where(column, prior, 0.0), axis=1) + gl.sum(
                deltas
                * gl.where(solve_tokens <= token_offset, query_pairs, 0.0)[None, :],
                axis=1,
            )
            outputs = gl.where(column, token_out[:, None], outputs)
        window_live = (solve_tokens[None, :] < token_count) & live
        gl.store(
            u_records
            + (start + solve_tokens)[None, :] * u_pos_stride
            + solve_rows.to(gl.int64)[:, None] * u_channel_stride,
            deltas,
            mask=window_live,
        )
        if norm_gate is None:
            gl.store(
                output_rows + solve_tokens[None, :] * (H * D) + solve_rows[:, None],
                gl.where(live, outputs, 0.0).to(output.dtype.element_ty),
                mask=solve_tokens[None, :] < tokens_stored,
            )
    else:
        outputs = ()
        deltas = ()
        for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
            q_value = qk_smem.index(token_offset).load(key_layout)
            k_value = qk_smem.index(TOKEN_WIDTH + token_offset).load(key_layout)
            decay = decay_smem.index(token_offset).load(key_layout)
            value = v_smem.index(token_offset).load(value_layout)
            running *= decay[None, :]
            running, token_out, delta = _kda_recurrent_step(
                running,
                k_value,
                q_value,
                value,
                betas[token_offset],
                gl.sum(k_value * q_value, axis=0),
            )
            outputs += (token_out,)
            deltas += (delta,)

        # Stores, after every load has been consumed.
        for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
            gl.store(
                u_records
                + (start + token_offset) * u_pos_stride
                + value_channels.to(gl.int64) * u_channel_stride,
                deltas[token_offset],
                mask=live & (token_offset < token_count),
            )
            if norm_gate is None:
                gl.store(
                    output_rows + token_offset * (H * D) + value_channels,
                    gl.where(live, outputs[token_offset], 0.0).to(
                        output.dtype.element_ty
                    ),
                    mask=token_offset < tokens_stored,
                )
    # Split 0 keeps the window's normalized K, decay and raw Q / K inputs;
    # every split keeps its value rows' raw inputs.
    record_live = (qk_token < token_count) & (split_idx == 0) & live
    gl.store(
        k_records
        + (start + qk_token)[:, None] * kg_pos_stride
        + qk_columns.to(gl.int64)[None, :] * k_channel_stride,
        qk_value,
        mask=(record_live & (qk_part == 1))[:, None],
    )
    gl.store(
        d_records
        + (start + decay_tokens) * d_pos_stride
        + decay_channels.to(gl.int64) * d_channel_stride,
        decay_tile,
        mask=(decay_tokens < token_count) & (split_idx == 0) & live,
    )
    kept_qk_row = qkv_ring_head + qk_token
    kept_qk_row = gl.where(kept_qk_row >= RING, kept_qk_row - RING, kept_qk_row)
    gl.store(
        qkv_ring_rows + (kept_qk_row * QKV_RING_ROW_STRIDE)[:, None] + qk_channels,
        qk_taps[3].to(qkv_ring.dtype.element_ty),
        mask=record_live[:, None],
    )
    kept_v_row = qkv_ring_head + v_tokens
    kept_v_row = gl.where(kept_v_row >= RING, kept_v_row - RING, kept_v_row)
    gl.store(
        qkv_ring_rows + (kept_v_row * QKV_RING_ROW_STRIDE)[:, None] + v_channels,
        v_taps[3].to(qkv_ring.dtype.element_ty),
        mask=((v_tokens < token_count) & live)[:, None],
    )
    if norm_gate is not None:
        outputs_smem = gl.allocate_shared_memory(gl.float32, [TOKEN_WIDTH, D], flat1)
        if CHUNKED:
            outputs_smem.reinterpret(gl.float32, [TOKEN_WIDTH, D], flat2).permute(
                [1, 0]
            ).store(outputs.to(output.dtype.element_ty).to(gl.float32))
        else:
            for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
                outputs_smem.index(token_offset).store(
                    outputs[token_offset].to(output.dtype.element_ty).to(gl.float32)
                )
        gl.barrier()
        core = outputs_smem.reinterpret(gl.float32, [TOKEN_WIDTH, D], flat2).load(
            rows_layout
        )
        rstd = gl.rsqrt(gl.sum(core * core, axis=1) / D + NORM_EPS)[:, None]
        core = core * rstd * norm_scale * (1.0 / (1.0 + gl.exp(-gates.to(gl.float32))))
        gl.store(
            output_rows + row_tokens * H * D + row_channels,
            gl.where(live, core, 0.0).to(output.dtype.element_ty),
            mask=row_tokens < tokens_stored,
        )


@gluon.jit
def kda_retained_verify_split_program(
    head_program_idx,
    sequence_idx,
    # Not const: tap rows select it or the ring per row.
    mixed_qkv,
    qkv_ring,
    conv_weights: tl.const,
    qkv_ring_heads: tl.const,
    f_a_out: tl.const,
    f_b_weight: tl.const,
    beta_logits: tl.const,
    state_pool: tl.const,
    read_indices: tl.const,
    output,
    correction,
    query_start_loc,
    retained_key,
    retained_decay,
    retained_length,
    live_indices,
    record_slots,
    u_channel_stride,
    k_channel_stride,
    d_page_stride,
    d_head_stride,
    d_pos_stride,
    d_channel_stride,
    length_stride,
    live_stride,
    slot_stride,
    u_slot_stride,
    u_head_stride,
    u_pos_stride,
    kg_slot_stride,
    kg_head_stride,
    kg_pos_stride,
    read_stride,
    query_stride,
    slot_count,
    max_row,
    a_log: tl.const,
    dt_bias: tl.const,
    norm_gate: tl.const,
    norm_weight: tl.const,
    H: gl.constexpr,
    D: gl.constexpr,
    TOKENS_PER_SEQUENCE: gl.constexpr,
    TOKEN_WIDTH: gl.constexpr,
    VALUE_SPLITS: gl.constexpr,
    HEAD_LANES: gl.constexpr,
    MIXED_ROW_STRIDE,
    QKV_RING_SLOT_STRIDE,
    CONV_WEIGHT_ROW_STRIDE: gl.constexpr,
    CONV_WEIGHT_COL_STRIDE: gl.constexpr,
    QKV_RING_HEAD_STRIDE,
    QKV_RING_ROW_STRIDE: gl.constexpr,
    F_A_ROW_STRIDE,
    BETA_ROW_STRIDE,
    CAPACITY: gl.constexpr,
    STAGED_RECORDS: gl.constexpr,
    STATE_POOL_PAGE_STRIDE,
    NUM_POOL_SLOTS,
    HAS_LOWER_BOUND: gl.constexpr,
    LOWER_BOUND,
    NORM_GATE_ROW_STRIDE,
    NORM_EPS,
    WARPS: gl.constexpr,
):
    """Verify request ``sequence_idx``'s candidates for the D / VALUE_SPLITS
    value rows ``head_program_idx`` names (head head_program_idx //
    VALUE_SPLITS, split head_program_idx % VALUE_SPLITS) with the token loop,
    using every wave of the calling workgroup, which must have WARPS waves.

    The standalone kernel runs one item per program; a persistent caller may
    run several in turn on a fixed set of workgroups (each item starts with a
    barrier before it reuses the LDS buffers). ``qkv_ring`` must hold
    ``mixed_qkv``'s dtype, which the window body asserts.
    """
    _kda_retained_verify_window(
        head_program_idx,
        sequence_idx,
        mixed_qkv,
        qkv_ring,
        conv_weights,
        qkv_ring_heads,
        f_a_out,
        f_b_weight,
        beta_logits,
        state_pool,
        read_indices,
        output,
        correction,
        query_start_loc,
        retained_key,
        retained_decay,
        retained_length,
        live_indices,
        record_slots,
        u_channel_stride,
        k_channel_stride,
        d_page_stride,
        d_head_stride,
        d_pos_stride,
        d_channel_stride,
        length_stride,
        live_stride,
        slot_stride,
        u_slot_stride,
        u_head_stride,
        u_pos_stride,
        kg_slot_stride,
        kg_head_stride,
        kg_pos_stride,
        read_stride,
        query_stride,
        slot_count,
        max_row,
        a_log,
        dt_bias,
        norm_gate,
        norm_weight,
        H,
        D,
        TOKENS_PER_SEQUENCE,
        TOKEN_WIDTH,
        VALUE_SPLITS,
        HEAD_LANES,
        False,
        MIXED_ROW_STRIDE,
        QKV_RING_SLOT_STRIDE,
        CONV_WEIGHT_ROW_STRIDE,
        CONV_WEIGHT_COL_STRIDE,
        QKV_RING_HEAD_STRIDE,
        QKV_RING_ROW_STRIDE,
        F_A_ROW_STRIDE,
        BETA_ROW_STRIDE,
        CAPACITY,
        STAGED_RECORDS,
        STATE_POOL_PAGE_STRIDE,
        NUM_POOL_SLOTS,
        HAS_LOWER_BOUND,
        LOWER_BOUND,
        NORM_GATE_ROW_STRIDE,
        NORM_EPS,
        WARPS,
    )


@gluon.jit(
    launch_metadata=_split_verify_launch_metadata,
    # Strides keep their divisibility specialization so the record and state
    # loads stay 16 bytes wide; pool sizes and batch bounds change per call.
    do_not_specialize=[
        "NUM_POOL_SLOTS",
        "LOWER_BOUND",
        "slot_count",
        "NORM_EPS",
        "max_row",
    ],
)
def gluon_kda_retained_verify_split_gfx950(
    # Not const: tap rows select it or the ring per row.
    mixed_qkv,
    qkv_ring,
    conv_weights: tl.const,
    qkv_ring_heads: tl.const,
    f_a_out: tl.const,
    f_b_weight: tl.const,
    beta_logits: tl.const,
    state_pool: tl.const,
    read_indices: tl.const,
    output,
    correction,
    query_start_loc,
    retained_key,
    retained_decay,
    retained_length,
    live_indices,
    record_slots,
    u_channel_stride,
    k_channel_stride,
    d_page_stride,
    d_head_stride,
    d_pos_stride,
    d_channel_stride,
    length_stride,
    live_stride,
    slot_stride,
    u_slot_stride,
    u_head_stride,
    u_pos_stride,
    kg_slot_stride,
    kg_head_stride,
    kg_pos_stride,
    read_stride,
    query_stride,
    slot_count,
    max_row,
    a_log: tl.const,
    dt_bias: tl.const,
    norm_gate: tl.const,
    norm_weight: tl.const,
    H: gl.constexpr,
    D: gl.constexpr,
    TOKENS_PER_SEQUENCE: gl.constexpr,
    TOKEN_WIDTH: gl.constexpr,
    VALUE_SPLITS: gl.constexpr,
    HEAD_LANES: gl.constexpr,
    CHUNKED: gl.constexpr,
    MIXED_ROW_STRIDE,
    QKV_RING_SLOT_STRIDE,
    CONV_WEIGHT_ROW_STRIDE: gl.constexpr,
    CONV_WEIGHT_COL_STRIDE: gl.constexpr,
    QKV_RING_HEAD_STRIDE,
    QKV_RING_ROW_STRIDE: gl.constexpr,
    F_A_ROW_STRIDE,
    BETA_ROW_STRIDE,
    CAPACITY: gl.constexpr,
    STAGED_RECORDS: gl.constexpr,
    STATE_POOL_PAGE_STRIDE,
    NUM_POOL_SLOTS,
    HAS_LOWER_BOUND: gl.constexpr,
    LOWER_BOUND,
    NORM_GATE_ROW_STRIDE,
    NORM_EPS,
    WARPS: gl.constexpr,
):
    """Verify request ``program_id(1)``'s candidates for the value split
    ``program_id(0)`` of a request head: the token loop through
    ``kda_retained_verify_split_program``, or the closed form (``CHUNKED``)
    through the shared body ``_kda_retained_verify_window``."""
    if CHUNKED:
        _kda_retained_verify_window(
            gl.program_id(0),
            gl.program_id(1),
            mixed_qkv,
            qkv_ring,
            conv_weights,
            qkv_ring_heads,
            f_a_out,
            f_b_weight,
            beta_logits,
            state_pool,
            read_indices,
            output,
            correction,
            query_start_loc,
            retained_key,
            retained_decay,
            retained_length,
            live_indices,
            record_slots,
            u_channel_stride,
            k_channel_stride,
            d_page_stride,
            d_head_stride,
            d_pos_stride,
            d_channel_stride,
            length_stride,
            live_stride,
            slot_stride,
            u_slot_stride,
            u_head_stride,
            u_pos_stride,
            kg_slot_stride,
            kg_head_stride,
            kg_pos_stride,
            read_stride,
            query_stride,
            slot_count,
            max_row,
            a_log,
            dt_bias,
            norm_gate,
            norm_weight,
            H,
            D,
            TOKENS_PER_SEQUENCE,
            TOKEN_WIDTH,
            VALUE_SPLITS,
            HEAD_LANES,
            True,
            MIXED_ROW_STRIDE,
            QKV_RING_SLOT_STRIDE,
            CONV_WEIGHT_ROW_STRIDE,
            CONV_WEIGHT_COL_STRIDE,
            QKV_RING_HEAD_STRIDE,
            QKV_RING_ROW_STRIDE,
            F_A_ROW_STRIDE,
            BETA_ROW_STRIDE,
            CAPACITY,
            STAGED_RECORDS,
            STATE_POOL_PAGE_STRIDE,
            NUM_POOL_SLOTS,
            HAS_LOWER_BOUND,
            LOWER_BOUND,
            NORM_GATE_ROW_STRIDE,
            NORM_EPS,
            WARPS,
        )
    else:
        # The persistent callers' entry, so every token-loop launch compiles it.
        kda_retained_verify_split_program(
            gl.program_id(0),
            gl.program_id(1),
            mixed_qkv,
            qkv_ring,
            conv_weights,
            qkv_ring_heads,
            f_a_out,
            f_b_weight,
            beta_logits,
            state_pool,
            read_indices,
            output,
            correction,
            query_start_loc,
            retained_key,
            retained_decay,
            retained_length,
            live_indices,
            record_slots,
            u_channel_stride,
            k_channel_stride,
            d_page_stride,
            d_head_stride,
            d_pos_stride,
            d_channel_stride,
            length_stride,
            live_stride,
            slot_stride,
            u_slot_stride,
            u_head_stride,
            u_pos_stride,
            kg_slot_stride,
            kg_head_stride,
            kg_pos_stride,
            read_stride,
            query_stride,
            slot_count,
            max_row,
            a_log,
            dt_bias,
            norm_gate,
            norm_weight,
            H,
            D,
            TOKENS_PER_SEQUENCE,
            TOKEN_WIDTH,
            VALUE_SPLITS,
            HEAD_LANES,
            MIXED_ROW_STRIDE,
            QKV_RING_SLOT_STRIDE,
            CONV_WEIGHT_ROW_STRIDE,
            CONV_WEIGHT_COL_STRIDE,
            QKV_RING_HEAD_STRIDE,
            QKV_RING_ROW_STRIDE,
            F_A_ROW_STRIDE,
            BETA_ROW_STRIDE,
            CAPACITY,
            STAGED_RECORDS,
            STATE_POOL_PAGE_STRIDE,
            NUM_POOL_SLOTS,
            HAS_LOWER_BOUND,
            LOWER_BOUND,
            NORM_GATE_ROW_STRIDE,
            NORM_EPS,
            WARPS,
        )


# From four to eight tokens per request and four requests onward, one program
# per request head beats the value-split panels.
_HEAD_VERIFY_MIN_TOKENS = 4
_HEAD_VERIFY_MAX_TOKENS = 8
_HEAD_VERIFY_MIN_BATCH = 4


def _kda_head_verify(batch: int, tokens: int, raw_g_given: bool) -> bool:
    return (
        batch >= _HEAD_VERIFY_MIN_BATCH
        and _HEAD_VERIFY_MIN_TOKENS <= tokens <= _HEAD_VERIFY_MAX_TOKENS
        and not raw_g_given
    )


def kda_retained_verify_fuses_output_norm_gfx950(
    batch: int, rows: int, draft_token_num: int, raw_g_given: bool
) -> bool:
    """Whether verify applies the gated output norm for ``batch`` requests.

    It does once one program owns each head and the gate is projected in the
    kernel; next to a separate gate projection the norm costs occupancy.
    """
    return batch > 0 and (
        _kda_head_verify(batch, draft_token_num, raw_g_given)
        or (
            _kda_value_splits(batch) == 1
            and not raw_g_given
            and _kda_inline_gate(rows, draft_token_num)
        )
    )


# Below four requests, windows of four to eight tokens whose gate the kernel
# projects run the split kernel: one program per value split of a request
# head, as many splits as keep every program on its own CU, at most eight.
_SPLIT_VERIFY_MAX_SPLITS = 8
# The split kernel stages every record a window can follow in LDS.
_SPLIT_VERIFY_MAX_RECORDS = 32


def _kda_split_verify(
    batch: int,
    tokens: int,
    raw_g_given: bool,
    capacity: int,
    ring_matches_projection: bool,
) -> bool:
    # The split kernel reads each convolution tap from the projection or the
    # ring through one pointer, so both must hold the same dtype; a BF16 ring
    # beside an FP16 projection takes the panel kernel.
    return (
        batch < _HEAD_VERIFY_MIN_BATCH
        and _HEAD_VERIFY_MIN_TOKENS <= tokens <= _HEAD_VERIFY_MAX_TOKENS
        and not raw_g_given
        and capacity - tokens <= _SPLIT_VERIFY_MAX_RECORDS
        and ring_matches_projection
    )


def _kda_split_value_splits(heads: int, batch: int, cus: int) -> int:
    fitting = max(1, cus // (heads * batch))
    return min(_SPLIT_VERIFY_MAX_SPLITS, 1 << (fitting.bit_length() - 1))


# The per-head kernel's eight-wave programs fit one per CU. Once the request
# heads outnumber the CUs it runs a second round, while the split kernel's
# closed form on whole heads (CHUNKED, four-wave programs) pairs two on a CU,
# which costs less: from there windows of four to eight tokens with a
# projected, bounded gate take the closed form, whose FP32 MFMAs replace the
# token loop. Within one round the per-head kernel is faster; at 6, 12 and 24
# heads on 256 CUs the measured switch is the first request count past the
# CUs. The closed form divides keys by the window's decay products, so it
# needs every product above exp(-48).
_CHUNK_VERIFY_MAX_LOG_DECAY = 48.0


def _kda_chunk_verify(
    batch: int,
    heads: int,
    cus: int,
    tokens: int,
    raw_g_given: bool,
    capacity: int,
    lower_bound: float | None,
    ring_matches_projection: bool,
) -> bool:
    # The split kernel reads the taps as _kda_split_verify describes.
    return (
        _kda_head_verify(batch, tokens, raw_g_given)
        and heads * batch > cus
        and lower_bound is not None
        and tokens * abs(lower_bound) <= _CHUNK_VERIFY_MAX_LOG_DECAY
        and capacity - tokens <= _SPLIT_VERIFY_MAX_RECORDS
        and ring_matches_projection
    )


@dataclasses.dataclass(frozen=True)
class _VerifyPlan:
    """How the retained verify runs one batch: the kernel ("chunk", "head",
    "split" or "panel"), the gate projection, and the launch shape."""

    kernel: str
    # A separate GEMM projects the gate before the panel kernel.
    gate_gemm: bool
    value_splits: int
    warps: int
    staged_records: int


def _verify_plan(
    batch: int,
    rows: int,
    tokens: int,
    raw_g_given: bool,
    heads: int,
    capacity: int,
    cus: int,
    lower_bound: float | None,
    ring_matches_projection: bool,
) -> _VerifyPlan:
    """The verify plan of ``batch`` requests over ``rows`` query rows on
    ``cus`` CUs; ``ring_matches_projection`` says whether the QKV ring holds
    the projection's dtype."""
    if _kda_chunk_verify(
        batch,
        heads,
        cus,
        tokens,
        raw_g_given,
        capacity,
        lower_bound,
        ring_matches_projection,
    ):
        return _VerifyPlan(
            kernel="chunk",
            gate_gemm=False,
            value_splits=1,
            warps=4,
            staged_records=triton.next_power_of_2(max(1, capacity - tokens)),
        )
    if _kda_head_verify(batch, tokens, raw_g_given):
        return _VerifyPlan(
            kernel="head",
            gate_gemm=False,
            value_splits=1,
            warps=8,
            staged_records=min(triton.next_power_of_2(capacity), 16),
        )
    if _kda_split_verify(batch, tokens, raw_g_given, capacity, ring_matches_projection):
        return _VerifyPlan(
            kernel="split",
            gate_gemm=False,
            value_splits=_kda_split_value_splits(heads, batch, cus),
            warps=4,
            # Positions [0, capacity - tokens): every count that fits.
            staged_records=triton.next_power_of_2(max(1, capacity - tokens)),
        )
    value_splits = _kda_value_splits(batch)
    return _VerifyPlan(
        kernel="panel",
        gate_gemm=not raw_g_given and not _kda_inline_gate(rows, tokens),
        value_splits=value_splits,
        warps=_kda_verify_warps(heads, batch, value_splits, tokens, cus),
        staged_records=_kda_staged_records(capacity, value_splits, tokens),
    )


@dataclasses.dataclass(frozen=True)
class _VerifyOperands:
    """The retained verify inputs every plan launches with."""

    mixed_qkv: torch.Tensor
    qkv_ring: torch.Tensor
    qkv_ring_heads: torch.Tensor
    conv_weights: torch.Tensor
    beta_logits: torch.Tensor
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    state_pool: torch.Tensor
    read_indices: torch.Tensor
    output: torch.Tensor
    correction: torch.Tensor
    query_start_loc: torch.Tensor
    retained_key: torch.Tensor
    retained_decay: torch.Tensor
    retained_length: torch.Tensor
    live_indices: torch.Tensor
    record_slots: torch.Tensor
    num_heads: int
    head_dim: int
    draft_token_num: int
    lower_bound: float | None


def _issue_verify(
    ops: _VerifyOperands,
    plan: _VerifyPlan,
    *,
    raw_g: torch.Tensor | None,
    f_a_out: torch.Tensor | None,
    f_b_weight: torch.Tensor | None,
    output_norm: tuple[torch.Tensor, torch.Tensor, float] | None,
    compile_only: bool,
) -> None:
    """Launch ``plan`` over ``ops``, or with ``compile_only`` only compile it."""
    norm_gate, norm_weight, norm_eps = output_norm or (None, None, 0.0)
    batch = ops.read_indices.numel()
    if plan.kernel == "head":
        kernel = gluon_kda_retained_verify_head_gfx950
        grid = (ops.num_heads, batch)
    elif plan.kernel in ("split", "chunk"):
        kernel = gluon_kda_retained_verify_split_gfx950
        grid = (ops.num_heads * plan.value_splits, batch)
    else:
        kernel = gluon_kda_fused_paged_verify_nostore_vmajor_gfx950
        grid = (ops.num_heads * plan.value_splits, batch)
    launch = functools.partial(compile_ahead, kernel) if compile_only else kernel[grid]
    if plan.kernel in ("split", "chunk"):
        launch(
            ops.mixed_qkv,
            ops.qkv_ring,
            ops.conv_weights,
            ops.qkv_ring_heads,
            f_a_out,
            f_b_weight,
            ops.beta_logits,
            ops.state_pool,
            ops.read_indices,
            ops.output,
            ops.correction,
            ops.query_start_loc,
            ops.retained_key,
            ops.retained_decay,
            ops.retained_length,
            ops.live_indices,
            ops.record_slots,
            ops.correction.stride(3),
            ops.retained_key.stride(3),
            ops.retained_decay.stride(0),
            ops.retained_decay.stride(1),
            ops.retained_decay.stride(2),
            ops.retained_decay.stride(3),
            ops.retained_length.stride(0),
            ops.live_indices.stride(0),
            ops.record_slots.stride(0),
            ops.correction.stride(0),
            ops.correction.stride(1),
            ops.correction.stride(2),
            ops.retained_key.stride(0),
            ops.retained_key.stride(1),
            ops.retained_key.stride(2),
            ops.read_indices.stride(0),
            ops.query_start_loc.stride(0),
            ops.correction.shape[0],
            ops.mixed_qkv.shape[0] - 1,
            ops.A_log,
            ops.dt_bias,
            norm_gate,
            norm_weight,
            H=ops.num_heads,
            D=ops.head_dim,
            TOKENS_PER_SEQUENCE=ops.draft_token_num,
            TOKEN_WIDTH=triton.next_power_of_2(ops.draft_token_num),
            VALUE_SPLITS=plan.value_splits,
            # Below four requests the split kernel replaces the panel kernel
            # bit for bit; the closed form keeps the per-head kernel's
            # convolution, norms, records and ring rows bit for bit.
            HEAD_LANES=plan.kernel == "chunk",
            CHUNKED=plan.kernel == "chunk",
            MIXED_ROW_STRIDE=ops.mixed_qkv.stride(0),
            QKV_RING_SLOT_STRIDE=ops.qkv_ring.stride(0),
            CONV_WEIGHT_ROW_STRIDE=ops.conv_weights.stride(0),
            CONV_WEIGHT_COL_STRIDE=ops.conv_weights.stride(1),
            QKV_RING_HEAD_STRIDE=ops.qkv_ring_heads.stride(0),
            QKV_RING_ROW_STRIDE=ops.qkv_ring.stride(1),
            F_A_ROW_STRIDE=f_a_out.stride(0),
            BETA_ROW_STRIDE=ops.beta_logits.stride(0),
            CAPACITY=ops.correction.shape[2],
            STAGED_RECORDS=plan.staged_records,
            STATE_POOL_PAGE_STRIDE=ops.state_pool.stride(0),
            NUM_POOL_SLOTS=ops.state_pool.shape[0],
            HAS_LOWER_BOUND=ops.lower_bound is not None,
            LOWER_BOUND=0.0 if ops.lower_bound is None else ops.lower_bound,
            NORM_GATE_ROW_STRIDE=0 if norm_gate is None else norm_gate.stride(0),
            NORM_EPS=norm_eps,
            WARPS=plan.warps,
            num_warps=plan.warps,
            debug=False,
            sanitize_overflow=False,
        )
        return
    if plan.kernel == "head":
        launch(
            ops.mixed_qkv,
            ops.qkv_ring,
            ops.conv_weights,
            ops.qkv_ring_heads,
            f_a_out,
            f_b_weight,
            ops.beta_logits,
            ops.state_pool,
            ops.read_indices,
            ops.output,
            ops.correction,
            ops.query_start_loc,
            ops.retained_key,
            ops.retained_decay,
            ops.retained_length,
            ops.live_indices,
            ops.record_slots,
            ops.correction.stride(3),
            ops.retained_key.stride(3),
            ops.retained_decay.stride(0),
            ops.retained_decay.stride(1),
            ops.retained_decay.stride(2),
            ops.retained_decay.stride(3),
            ops.retained_length.stride(0),
            ops.live_indices.stride(0),
            ops.record_slots.stride(0),
            ops.correction.stride(0),
            ops.correction.stride(1),
            ops.correction.stride(2),
            ops.retained_key.stride(0),
            ops.retained_key.stride(1),
            ops.retained_key.stride(2),
            ops.read_indices.stride(0),
            ops.query_start_loc.stride(0),
            ops.correction.shape[0],
            ops.mixed_qkv.shape[0] - 1,
            ops.A_log,
            ops.dt_bias,
            norm_gate,
            norm_weight,
            H=ops.num_heads,
            D=ops.head_dim,
            TOKENS_PER_SEQUENCE=ops.draft_token_num,
            TOKEN_WIDTH=8,
            MIXED_ROW_STRIDE=ops.mixed_qkv.stride(0),
            QKV_RING_SLOT_STRIDE=ops.qkv_ring.stride(0),
            CONV_WEIGHT_ROW_STRIDE=ops.conv_weights.stride(0),
            CONV_WEIGHT_COL_STRIDE=ops.conv_weights.stride(1),
            QKV_RING_HEAD_STRIDE=ops.qkv_ring_heads.stride(0),
            QKV_RING_ROW_STRIDE=ops.qkv_ring.stride(1),
            F_A_ROW_STRIDE=f_a_out.stride(0),
            BETA_ROW_STRIDE=ops.beta_logits.stride(0),
            CAPACITY=ops.correction.shape[2],
            STAGED_RECORDS=plan.staged_records,
            STATE_POOL_PAGE_STRIDE=ops.state_pool.stride(0),
            NUM_POOL_SLOTS=ops.state_pool.shape[0],
            HAS_LOWER_BOUND=ops.lower_bound is not None,
            LOWER_BOUND=0.0 if ops.lower_bound is None else ops.lower_bound,
            NORM_GATE_ROW_STRIDE=0 if norm_gate is None else norm_gate.stride(0),
            NORM_EPS=norm_eps,
            WARPS=plan.warps,
            num_warps=plan.warps,
            debug=False,
            sanitize_overflow=False,
        )
        return
    launch(
        ops.mixed_qkv,
        ops.qkv_ring,
        ops.conv_weights,
        ops.qkv_ring_heads,
        raw_g,
        f_a_out,
        f_b_weight,
        ops.beta_logits,
        ops.state_pool,
        ops.read_indices,
        ops.output,
        ops.correction,
        ops.query_start_loc,
        ops.retained_key,
        ops.retained_decay,
        ops.retained_length,
        ops.live_indices,
        ops.record_slots,
        ops.correction.stride(3),
        ops.retained_key.stride(3),
        ops.retained_decay.stride(0),
        ops.retained_decay.stride(1),
        ops.retained_decay.stride(2),
        ops.retained_decay.stride(3),
        ops.retained_length.stride(0),
        ops.live_indices.stride(0),
        ops.record_slots.stride(0),
        ops.correction.stride(0),
        ops.correction.stride(1),
        ops.correction.stride(2),
        ops.retained_key.stride(0),
        ops.retained_key.stride(1),
        ops.retained_key.stride(2),
        ops.read_indices.stride(0),
        ops.query_start_loc.stride(0),
        ops.correction.shape[0],
        ops.A_log,
        ops.dt_bias,
        norm_gate,
        norm_weight,
        H=ops.num_heads,
        D=ops.head_dim,
        F_A=ops.head_dim,
        TOKENS_PER_SEQUENCE=ops.draft_token_num,
        TOKEN_WIDTH=triton.next_power_of_2(ops.draft_token_num),
        # The batched preparation takes at most 16 tokens.
        BATCH_TOKENS=4 <= ops.draft_token_num <= 16,
        VALUE_SPLITS=plan.value_splits,
        MIXED_ROW_STRIDE=ops.mixed_qkv.stride(0),
        QKV_RING_SLOT_STRIDE=ops.qkv_ring.stride(0),
        CONV_WEIGHT_ROW_STRIDE=ops.conv_weights.stride(0),
        CONV_WEIGHT_COL_STRIDE=ops.conv_weights.stride(1),
        QKV_RING_HEAD_STRIDE=ops.qkv_ring_heads.stride(0),
        QKV_RING_ROW_STRIDE=ops.qkv_ring.stride(1),
        GATE_ROW_STRIDE=0 if raw_g is None else raw_g.stride(0),
        F_A_ROW_STRIDE=0 if f_a_out is None else f_a_out.stride(0),
        BETA_ROW_STRIDE=ops.beta_logits.stride(0),
        CAPACITY=ops.correction.shape[2],
        STAGED_RECORDS=plan.staged_records,
        STATE_POOL_PAGE_STRIDE=ops.state_pool.stride(0),
        NUM_POOL_SLOTS=ops.state_pool.shape[0],
        HAS_LOWER_BOUND=ops.lower_bound is not None,
        LOWER_BOUND=0.0 if ops.lower_bound is None else ops.lower_bound,
        NORM_GATE_ROW_STRIDE=0 if norm_gate is None else norm_gate.stride(0),
        NORM_EPS=norm_eps,
        WARPS=plan.warps,
        num_warps=plan.warps,
        num_stages=2,
        debug=False,
        sanitize_overflow=False,
    )


def _warm_verify_plans(
    ops: _VerifyOperands,
    *,
    raw_g_given: bool,
    raw_g: torch.Tensor | None,
    f_a_out: torch.Tensor | None,
    f_b_weight: torch.Tensor | None,
    output_norm: tuple[torch.Tensor, torch.Tensor, float] | None,
) -> None:
    """Compile, without launching, the verify plans other request counts
    take with this call's gate inputs.

    A mixed batch verifies its decode requests at their own count, which
    the decode graphs never captured (three requests take the value-split
    panels that four never do). ``output_norm`` holds the operands of the
    gated output norm the plans that fuse it take, or None when the layer
    has none.
    """
    tokens = ops.draft_token_num
    capacity = ops.correction.shape[2]
    cus = _num_cus(ops.mixed_qkv.device.index)
    seen = set()
    # Past one request per CU and past the inline gate's rows, every count
    # takes one plan: one value split at four waves and a projected gate, or
    # the closed form, which starts by cus + 1 requests at any head count.
    for batch in range(1, max(cus + 1, _INLINE_GATE_MAX_ROWS) + 1):
        rows = batch * tokens
        plan = _verify_plan(
            batch,
            rows,
            tokens,
            raw_g_given,
            ops.num_heads,
            capacity,
            cus,
            ops.lower_bound,
            ops.qkv_ring.dtype == ops.mixed_qkv.dtype,
        )
        fuses_norm = kda_retained_verify_fuses_output_norm_gfx950(
            batch, rows, tokens, raw_g_given
        )
        if (plan, fuses_norm) in seen or (fuses_norm and output_norm is None):
            continue
        seen.add((plan, fuses_norm))
        if plan.gate_gemm and raw_g is None:
            # The GEMM's output: one contiguous row of gates per query row.
            gate = torch.empty(
                (1, f_b_weight.shape[0]), dtype=f_a_out.dtype, device=f_a_out.device
            )
        else:
            gate = raw_g
        _issue_verify(
            ops,
            plan,
            raw_g=gate,
            f_a_out=None if gate is not None else f_a_out,
            f_b_weight=None if gate is not None else f_b_weight,
            output_norm=output_norm if fuses_norm else None,
            compile_only=True,
        )


def _launch_kda_verify_gfx950(
    *,
    mixed_qkv: torch.Tensor,
    qkv_ring: torch.Tensor,
    qkv_ring_heads: torch.Tensor,
    conv_weights: torch.Tensor,
    raw_g: torch.Tensor | None,
    f_a_out: torch.Tensor | None,
    f_b_weight: torch.Tensor | None,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_pool: torch.Tensor,
    read_indices: torch.Tensor,
    correction: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_heads: int,
    head_dim: int,
    draft_token_num: int,
    lower_bound: float | None,
    retained_key,
    retained_decay,
    retained_length,
    live_indices,
    record_slots,
    output_norm: tuple[torch.Tensor, torch.Tensor, float] | None = None,
    warm_variants: bool = False,
    warm_output_norm: tuple[torch.Tensor, torch.Tensor, float] | None = None,
) -> torch.Tensor:
    batch = read_indices.numel()
    rows = mixed_qkv.shape[0]
    raw_g_given = raw_g is not None
    if output_norm is not None:
        norm_gate, norm_weight, _ = output_norm
        if (
            not kda_retained_verify_fuses_output_norm_gfx950(
                batch, rows, draft_token_num, raw_g_given
            )
            or norm_gate.shape != (rows, num_heads * head_dim)
            or norm_gate.stride(-1) != 1
            or norm_weight.shape != (head_dim,)
        ):
            raise ValueError("fused KDA output norm needs one value split per head")
    output = torch.empty(
        (1, rows, num_heads, head_dim),
        device=mixed_qkv.device,
        dtype=mixed_qkv.dtype,
    )
    if not batch or not rows:
        return output
    if (
        conv_weights.shape != (3 * num_heads * head_dim, 4)
        or qkv_ring.ndim != 3
        or qkv_ring.shape[1:] != (draft_token_num + 3, 3 * num_heads * head_dim)
        or qkv_ring.stride(2) != 1
        or state_pool.stride()[1:] != (head_dim * head_dim, head_dim, 1)
    ):
        raise ValueError(
            "fused KDA verify requires four-tap convolution, a window + 3 row "
            "pre-convolution ring and V-major state"
        )
    ops = _VerifyOperands(
        mixed_qkv=mixed_qkv,
        qkv_ring=qkv_ring,
        qkv_ring_heads=qkv_ring_heads,
        conv_weights=conv_weights,
        beta_logits=beta_logits,
        A_log=A_log,
        dt_bias=dt_bias,
        state_pool=state_pool,
        read_indices=read_indices,
        output=output,
        correction=correction,
        query_start_loc=query_start_loc,
        retained_key=retained_key,
        retained_decay=retained_decay,
        retained_length=retained_length,
        live_indices=live_indices,
        record_slots=record_slots,
        num_heads=num_heads,
        head_dim=head_dim,
        draft_token_num=draft_token_num,
        lower_bound=lower_bound,
    )
    plan = _verify_plan(
        batch,
        rows,
        draft_token_num,
        raw_g_given,
        num_heads,
        correction.shape[2],
        _num_cus(mixed_qkv.device.index),
        lower_bound,
        qkv_ring.dtype == mixed_qkv.dtype,
    )
    if warm_variants:
        _warm_verify_plans(
            ops,
            raw_g_given=raw_g_given,
            raw_g=raw_g,
            f_a_out=f_a_out,
            f_b_weight=f_b_weight,
            output_norm=warm_output_norm,
        )
    if plan.gate_gemm:
        raw_g = torch.nn.functional.linear(f_a_out, f_b_weight)
        f_a_out = None
        f_b_weight = None
    _issue_verify(
        ops,
        plan,
        raw_g=raw_g,
        f_a_out=f_a_out,
        f_b_weight=f_b_weight,
        output_norm=output_norm,
        compile_only=False,
    )
    return output


__all__ = [
    "kda_retained_verify_fuses_output_norm_gfx950",
    "launch_gluon_kda_retained_verify_gfx950",
]


def launch_gluon_kda_retained_verify_gfx950(
    *,
    mixed_qkv,
    qkv_ring,
    qkv_ring_heads,
    conv_weights,
    raw_g,
    f_a_out,
    f_b_weight,
    beta_logits,
    A_log,
    dt_bias,
    state_pool,
    read_indices,
    query_start_loc,
    correction,
    retained_key,
    retained_decay,
    retained_length,
    live_indices,
    record_slots,
    num_heads,
    head_dim,
    draft_token_num,
    lower_bound,
    output_norm=None,
    warm_variants=False,
    warm_output_norm=None,
):
    """Launch the gfx950 Gluon fused KDA verify kernel with retained records and QKV ring.

    ``output_norm`` is the gated output norm's ``(gate, weight, eps)`` when
    this request count fuses it (``kda_retained_verify_fuses_output_norm_gfx950``).
    ``warm_variants`` also compiles, without launching, the plans other
    request counts take (``_warm_verify_plans``), for startup warmup; those
    that fuse the norm take ``warm_output_norm``, the layer's norm operands
    whatever this count fuses, or None when it has no norm.
    """
    validate_kda_retained_verify(
        mixed_qkv,
        qkv_ring,
        qkv_ring_heads,
        conv_weights,
        raw_g,
        f_a_out,
        f_b_weight,
        beta_logits,
        A_log,
        dt_bias,
        state_pool,
        read_indices,
        query_start_loc,
        correction,
        retained_key,
        retained_decay,
        retained_length,
        live_indices,
        record_slots,
        num_heads,
        head_dim,
        draft_token_num,
    )
    return _launch_kda_verify_gfx950(
        mixed_qkv=mixed_qkv,
        qkv_ring=qkv_ring,
        qkv_ring_heads=qkv_ring_heads,
        conv_weights=conv_weights,
        raw_g=raw_g,
        f_a_out=f_a_out,
        f_b_weight=f_b_weight,
        beta_logits=beta_logits,
        A_log=A_log,
        dt_bias=dt_bias,
        state_pool=state_pool,
        read_indices=read_indices,
        query_start_loc=query_start_loc,
        correction=correction,
        num_heads=num_heads,
        head_dim=head_dim,
        draft_token_num=draft_token_num,
        lower_bound=lower_bound,
        retained_key=retained_key,
        retained_decay=retained_decay,
        retained_length=retained_length,
        live_indices=live_indices,
        record_slots=record_slots,
        output_norm=output_norm,
        warm_variants=warm_variants,
        warm_output_norm=warm_output_norm,
    )
