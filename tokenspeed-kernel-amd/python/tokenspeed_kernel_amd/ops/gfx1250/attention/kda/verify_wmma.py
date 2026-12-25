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

"""GFX1250 Gluon KDA verify for wide batches: the window's delta rule in
chunked form, its products with the state on FP32 WMMA.

With ``S`` the state after the accepted records, ``G_t`` the window's decay
product through token ``t`` and ``d_i`` token ``i``'s correction, the decayed
state token ``t`` sees is ``S * G_t + sum_{i<t} d_i (k_i * G_t / G_i)^T``, so

    pred_t = S (G_t k_t) + sum_{i<t} M[t, i] d_i,   d_t = beta_t (v_t - pred_t)
    out_t  = S (G_t q_t) + sum_{i<=t} P[t, i] d_i

with ``M[t, i] = sum_c k_t k_i prod_{i<l<=t} a_l`` and ``P`` the same with
``q_t``. The window's ``S (G_t k_t)`` and ``S (G_t q_t)`` rows are one
``[16, D] x [D, D]`` WMMA product; the accepted records enter it as a rank-16
term, ``S = S0 * H + U^T Khat`` with ``H`` their decay product and ``Khat_j``
record ``j``'s key decayed by the records after it. The recurrence itself is
a six-step solve on ``[D]`` vectors instead of six matrix steps over the
state.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton
from tokenspeed_kernel_amd.ops._kda_records import (
    kda_records_launch_metadata,
    retained_ring_row,
)
from tokenspeed_kernel_amd.ops.gfx1250.attention.kda.decode import (
    _kda_conv_step,
    _kda_decay,
    _kda_gated_norm,
    _kda_qkvd_indices,
)

cdna5 = gl.amd.cdna5
# Accepted records the product takes as one rank-16 term; a verify with a
# longer retained history takes the recurrent kernel.
KDA_WMMA_HISTORY_RECORDS = gl.constexpr(16)
# The window's K and Q rows share one 16-row WMMA tile.
KDA_WMMA_MAX_WINDOW = gl.constexpr(8)
# This package runs on gfx1250, and that part has 256 CUs.
_NUM_CUS = 256


@gluon.jit
def _kda_multiply(a, b):
    return a * b


@gluon.jit(
    launch_metadata=kda_records_launch_metadata,
    do_not_specialize=[
        "MIXED_ROW_STRIDE",
        "QKV_RING_HEAD_STRIDE",
        "GATE_ROW_STRIDE",
        "F_A_ROW_STRIDE",
        "BETA_ROW_STRIDE",
        "STATE_POOL_PAGE_STRIDE",
        "NUM_POOL_SLOTS",
        "LOWER_BOUND",
        "read_stride",
        "query_stride",
        "slot_count",
        "slot_stride",
        "length_stride",
        "live_stride",
        "total_rows",
        "NORM_GATE_ROW_STRIDE",
        "norm_eps",
        "apply_norm",
    ],
)
def gluon_kda_fused_paged_verify_wmma_gfx1250(
    query_start_loc,
    read_indices: tl.const,
    qkv_ring_heads: tl.const,
    live_indices,
    record_slots,
    retained_length,
    query_stride,
    read_stride,
    live_stride,
    slot_stride,
    length_stride,
    slot_count,
    f_b_weight: tl.const,
    f_a_out,
    state_pool: tl.const,
    qkv_ring,
    mixed_qkv: tl.const,
    beta_logits: tl.const,
    conv_weights: tl.const,
    raw_g: tl.const,
    output,
    correction,
    retained_key,
    retained_decay,
    u_channel_stride,
    k_channel_stride,
    d_page_stride,
    d_head_stride,
    d_pos_stride,
    d_channel_stride,
    u_slot_stride,
    u_head_stride,
    u_pos_stride,
    kg_slot_stride,
    kg_head_stride,
    kg_pos_stride,
    total_rows,
    a_log: tl.const,
    dt_bias: tl.const,
    H: gl.constexpr,
    D: gl.constexpr,
    F_A: gl.constexpr,
    TOKENS_PER_SEQUENCE: gl.constexpr,
    TOKEN_WIDTH: gl.constexpr,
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
    STATE_POOL_PAGE_STRIDE,
    NUM_POOL_SLOTS,
    HAS_LOWER_BOUND: gl.constexpr,
    LOWER_BOUND,
    norm_gate,
    norm_weight,
    NORM_GATE_ROW_STRIDE,
    norm_eps,
    apply_norm,
    RATIO_MIXES: gl.constexpr,
):
    """Verify candidates into request-slot U, normalized K and decay history,
    as :func:`gluon_kda_fused_paged_verify_nostore_vmajor_gfx1250` does with
    one whole-head program per request, its output norm included.

    ``apply_norm`` is a runtime flag, so the normed and the plain launch run
    one binary and the norm sees exactly the plain output's bits.
    """
    HISTORY: gl.constexpr = KDA_WMMA_HISTORY_RECORDS
    gl.static_assert(
        TOKEN_WIDTH <= KDA_WMMA_MAX_WINDOW, "K and Q rows share one 16-row tile"
    )
    gl.static_assert(
        CAPACITY - TOKENS_PER_SEQUENCE <= HISTORY,
        "the accepted records fit one rank-16 term",
    )
    head_idx = gl.program_id(0)
    sequence_idx = gl.program_id(1).to(gl.int64)
    WARPS: gl.constexpr = gl.num_warps()
    gl.static_assert(WARPS == 8 or WARPS == 4, "the tiles take four or eight warps")
    # The 16-row tiles' 16-column WMMA blocks over the warps, and the warps
    # stacked on one replicated 16 x 16 tile.
    if WARPS == 8:
        COLUMN_WARPS: gl.constexpr = [[0, 1], [0, 2], [0, 4]]
        ROW_WARPS: gl.constexpr = [[1, 0], [2, 0], [4, 0]]
    else:
        COLUMN_WARPS: gl.constexpr = [[0, 1], [0, 2]]
        ROW_WARPS: gl.constexpr = [[1, 0], [2, 0]]

    compact_layout: gl.constexpr = gl.BlockedLayout([1], [32], [WARPS], [0])
    output_offsets = gl.arange(0, D, layout=compact_layout)
    shared_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    rows_shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    # Rows padded by four words: WMMA operand reads walk 16 rows per column.
    padded_rows: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[D, 4]], [16, D], [1, 0]
    )
    rows_layout: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [WARPS, 1], [1, 0])
    token_rows = gl.arange(0, TOKEN_WIDTH, layout=gl.SliceLayout(1, rows_layout))
    row_channels = gl.arange(0, D, layout=gl.SliceLayout(0, rows_layout))
    # Vectors over the channels for the per-token passes; reductions stay in
    # 16 lanes.
    key_layout: gl.constexpr = gl.SliceLayout(0, rows_layout)
    # History scores: the 16 window rows over warps, channels over lanes.
    score_layout: gl.constexpr = gl.BlockedLayout([2, 4], [1, 32], [WARPS, 1], [1, 0])
    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=COLUMN_WARPS,
        reg_bases=[],
        instr_shape=[16, 16, 4],
    )
    lhs_layout: gl.constexpr = gl.DotOperandLayout(0, wmma_layout, k_width=4)
    rhs_layout: gl.constexpr = gl.DotOperandLayout(1, wmma_layout, k_width=4)
    # The convolved Q, K and V are BF16-rounded, so they stage in BF16; a raw
    # gate's decays share the rows in FP32.
    if raw_g is None:
        vector_dtype: gl.constexpr = mixed_qkv.dtype.element_ty
    else:
        vector_dtype: gl.constexpr = gl.float32
    shared_vectors = gl.allocate_shared_memory(
        vector_dtype, [TOKEN_WIDTH, 4 * D], shared_layout
    )

    token_base = gl.load(query_start_loc + sequence_idx * query_stride).to(gl.int64)
    token_count = (
        gl.load(query_start_loc + (sequence_idx + 1) * query_stride).to(gl.int64)
        - token_base
    )
    read_idx = gl.load(read_indices + sequence_idx * read_stride)
    # The prepare's snapshot: the ring row of this request's first candidate.
    qkv_ring_head = gl.load(qkv_ring_heads + sequence_idx * QKV_RING_HEAD_STRIDE).to(
        gl.int64
    )
    recurrent_idx = gl.load(live_indices + sequence_idx.to(gl.int64) * live_stride).to(
        gl.int64
    )
    slot = gl.load(record_slots + sequence_idx.to(gl.int64) * slot_stride).to(gl.int64)
    gl.amd.hint.sched_barrier()
    if raw_g is None:
        GATE_ROWS: gl.constexpr = 16 if TOKEN_WIDTH <= 16 else TOKEN_WIDTH
        gate_layout: gl.constexpr = gl.amd.AMDWMMALayout(
            version=3,
            transposed=True,
            warp_bases=COLUMN_WARPS,
            reg_bases=[],
            instr_shape=[16, 16, 32],
        )
        gate_lhs: gl.constexpr = gl.DotOperandLayout(0, gate_layout, k_width=8)
        gate_rhs: gl.constexpr = gl.DotOperandLayout(1, gate_layout, k_width=8)
        rhs_k = gl.arange(0, F_A, layout=gl.SliceLayout(1, gate_rhs))
        rhs_n = gl.arange(0, D, layout=gl.SliceLayout(0, gate_rhs))
        f_b_tile = gl.load(
            f_b_weight + (head_idx * D + rhs_n)[None, :] * F_A + rhs_k[:, None]
        )
        gate_channels = gl.arange(0, D, layout=gl.SliceLayout(0, gate_layout))
        gate_bias = gl.load(dt_bias + head_idx * D + gate_channels).to(gl.float32)
        lhs_tokens = gl.arange(0, GATE_ROWS, layout=gl.SliceLayout(1, gate_lhs))
        lhs_k = gl.arange(0, F_A, layout=gl.SliceLayout(0, gate_lhs))
        projected_decay = gl.allocate_shared_memory(
            gl.float32, [GATE_ROWS, D], shared_layout
        )
    output_base = (token_base * H + head_idx) * D
    # As in the recurrent kernel: a count outside [0, CAPACITY - window]
    # overflowed and the prepare folded its records into the live page.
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
    last_row = gl.minimum(
        token_base + gl.minimum(gl.maximum(token_count, 1), TOKENS_PER_SEQUENCE) - 1,
        total_rows - 1,
    )
    gl.static_assert(D == 128, "the output norm tile is written for 128-wide heads")
    # rmsnorm_gated_sigmoid's tile and order, so the bits match it.
    norm_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [2, 16], [gl.num_warps(), 1], [1, 0]
    )
    # Each wave normalizes two rows. One tile covers the full window
    # even at four waves, independently of the 16-row K/Q product.
    NORM_ROWS: gl.constexpr = 2 * WARPS
    gl.static_assert(TOKENS_PER_SEQUENCE <= NORM_ROWS)
    norm_tokens = gl.arange(0, NORM_ROWS, layout=gl.SliceLayout(1, norm_layout))
    norm_channels = gl.arange(0, D, layout=gl.SliceLayout(0, norm_layout))
    norm_offsets = norm_tokens[:, None] * (H * D) + norm_channels[None, :]
    norm_live = (norm_tokens[:, None] < token_count) & (norm_channels[None, :] < D)
    # Without a norm the gate and weight stand in at the output, stride 0.
    norm_gate_offsets = (
        gl.minimum(token_base + norm_tokens, last_row)[:, None] * NORM_GATE_ROW_STRIDE
        + head_idx * D
        + norm_channels[None, :]
    )
    # The slot's ring keeps the 3 inputs before the window at rows
    # (head - 3 + i) mod RING and takes candidate t at row (head + t) mod RING.
    RING: gl.constexpr = TOKENS_PER_SEQUENCE + 3
    valid_head = (qkv_ring_head >= 0) & (qkv_ring_head < RING)
    ring_head = gl.where(valid_head, qkv_ring_head, 0).to(gl.int32)
    qkv_ring_rows = qkv_ring + gl.where(valid_read, slot, 0) * QKV_RING_SLOT_STRIDE
    read_base = (
        gl.where(valid_read, recurrent_idx, 0) * STATE_POOL_PAGE_STRIDE
        + head_idx * D * D
    )
    # One TDM load stages the whole [V, K] state while the window's inputs
    # load and convolve.
    state_shared: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[D, 4]], [D, D], [1, 0]
    )
    state_tile = gl.allocate_shared_memory(
        state_pool.dtype.element_ty, [D, D], state_shared
    )
    cdna5.tdm.async_load(
        cdna5.tdm.make_tensor_descriptor(
            base=state_pool + read_base,
            shape=(D, D),
            strides=(D, 1),
            block_shape=(D, D),
            layout=state_shared,
        ),
        [0, 0],
        state_tile,
    )

    qkv_channel, slot_id, local_offset, is_decay = _kda_qkvd_indices(head_idx, H, D)
    qkv_history0 = gl.load(
        qkv_ring_rows
        + retained_ring_row(ring_head - 3, TOKENS_PER_SEQUENCE) * QKV_RING_ROW_STRIDE
        + qkv_channel
    ).to(gl.float32)
    qkv_history1 = gl.load(
        qkv_ring_rows
        + retained_ring_row(ring_head - 2, TOKENS_PER_SEQUENCE) * QKV_RING_ROW_STRIDE
        + qkv_channel
    ).to(gl.float32)
    qkv_history2 = gl.load(
        qkv_ring_rows
        + retained_ring_row(ring_head - 1, TOKENS_PER_SEQUENCE) * QKV_RING_ROW_STRIDE
        + qkv_channel
    ).to(gl.float32)
    qkv_weight_base = conv_weights + qkv_channel * CONV_WEIGHT_ROW_STRIDE
    weight0 = gl.load(qkv_weight_base)
    weight1 = gl.load(qkv_weight_base + CONV_WEIGHT_COL_STRIDE)
    weight2 = gl.load(qkv_weight_base + 2 * CONV_WEIGHT_COL_STRIDE)
    weight3 = gl.load(qkv_weight_base + 3 * CONV_WEIGHT_COL_STRIDE)
    decay_channel = head_idx * D + local_offset
    a_value = gl.exp(gl.load(a_log + head_idx).to(gl.float32))

    qkv_inputs = ()
    raw_gate_values = ()
    for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
        load_idx = gl.minimum(token_base + token_offset, last_row)
        qkv_inputs += (gl.load(mixed_qkv + load_idx * MIXED_ROW_STRIDE + qkv_channel),)
        if raw_g is not None:
            raw_gate_values += (
                gl.load(raw_g + load_idx * GATE_ROW_STRIDE + decay_channel).to(
                    gl.float32
                ),
            )
    # Scalars per token: the solve reads them without a cross-warp reduction.
    beta_logit_values = ()
    for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
        beta_logit_values += (
            gl.load(
                beta_logits
                + gl.minimum(token_base + token_offset, last_row) * BETA_ROW_STRIDE
                + head_idx
            ).to(gl.float32),
        )
    if raw_g is None:
        gate_rows = gl.minimum(token_base + lhs_tokens, last_row)
        f_a_tile = gl.load(
            f_a_out + gate_rows[:, None] * F_A_ROW_STRIDE + lhs_k[None, :]
        )
    else:
        decay_bias = gl.load(dt_bias + decay_channel).to(gl.float32)
    gl.amd.hint.sched_barrier()

    if not valid_read:
        if apply_norm:
            cdna5.buffer_store(
                _kda_gated_norm(
                    gl.zeros([NORM_ROWS, D], gl.float32, norm_layout),
                    gl.load(norm_gate + norm_gate_offsets).to(gl.float32),
                    gl.load(norm_weight + norm_channels).to(gl.float32),
                    norm_eps,
                    D,
                ).to(output.dtype.element_ty),
                output + output_base,
                norm_offsets,
                mask=norm_live,
            )
        else:
            for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
                gl.store(
                    output + output_base + token_offset * H * D + output_offsets,
                    0.0,
                    mask=token_offset < token_count,
                )
        cdna5.tdm.async_wait(0)
        return
    valid = (
        valid_head
        & (start >= 0)
        & (token_count >= 0)
        & (token_count <= TOKENS_PER_SEQUENCE)
        & (start + token_count <= CAPACITY)
    )
    gl.device_assert(valid, "invalid retained history bounds")
    if not valid:
        cdna5.tdm.async_wait(0)
        return
    if token_count == 0:
        cdna5.tdm.async_wait(0)
        return

    if raw_g is None:
        projected_gate = (
            cdna5.wmma(
                f_a_tile, f_b_tile, gl.zeros([GATE_ROWS, D], gl.float32, gate_layout)
            )
            .to(mixed_qkv.dtype.element_ty)
            .to(gl.float32)
        )
        decay_tile = _kda_decay(
            projected_gate, gate_bias[None, :], a_value, HAS_LOWER_BOUND, LOWER_BOUND
        )
        projected_decay.reinterpret(gl.float32, [GATE_ROWS, D], rows_shared).store(
            decay_tile
        )

    raw_vectors = gl.allocate_shared_memory(
        mixed_qkv.dtype.element_ty, [TOKEN_WIDTH, 4 * D], shared_layout
    )
    for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
        qkv_input_raw = qkv_inputs[token_offset]
        raw_vectors.index(token_offset).store(qkv_input_raw)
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
        qkv_value = qkv_value.to(mixed_qkv.dtype.element_ty).to(gl.float32)
        if raw_g is None:
            shared_vectors.index(token_offset).store(qkv_value.to(vector_dtype))
        else:
            decay_value = _kda_decay(
                raw_gate_values[token_offset],
                decay_bias,
                a_value,
                HAS_LOWER_BOUND,
                LOWER_BOUND,
            )
            shared_vectors.index(token_offset).store(
                gl.where(is_decay, decay_value, qkv_value)
            )
        qkv_history0 = qkv_history1
        qkv_history1 = qkv_history2
        qkv_history2 = qkv_input
    # The pre-convolution bytes retained for commit, candidate t in the slot's
    # ring row (head + t) mod RING.
    raw_parts = gl.arange(0, 4 * TOKEN_WIDTH, layout=gl.SliceLayout(1, rows_layout))[
        :, None
    ]
    cdna5.buffer_store(
        raw_vectors.reinterpret(
            mixed_qkv.dtype.element_ty, [4 * TOKEN_WIDTH, D], rows_shared
        )
        .load(rows_layout)
        .to(qkv_ring.dtype.element_ty),
        qkv_ring_rows + head_idx * D,
        retained_ring_row(ring_head + raw_parts // 4, TOKENS_PER_SEQUENCE)
        * QKV_RING_ROW_STRIDE
        + (raw_parts % 4) * (H * D)
        + row_channels[None, :],
        mask=(raw_parts % 4 < 3) & (raw_parts // 4 < token_count),
    )
    vector_rows = shared_vectors.reinterpret(
        vector_dtype, [TOKEN_WIDTH, 4 * D], rows_shared
    )
    q_rows = vector_rows.slice(0, D, dim=1).load(rows_layout).to(gl.float32)
    k_rows = vector_rows.slice(D, D, dim=1).load(rows_layout).to(gl.float32)
    q_rows *= gl.rsqrt(gl.sum(q_rows * q_rows, axis=1) + 1e-6)[:, None] * (D**-0.5)
    k_rows *= gl.rsqrt(gl.sum(k_rows * k_rows, axis=1) + 1e-6)[:, None]
    normalized_q = gl.allocate_shared_memory(
        gl.float32, [TOKEN_WIDTH, D], shared_layout
    )
    normalized_k = gl.allocate_shared_memory(
        gl.float32, [TOKEN_WIDTH, D], shared_layout
    )
    normalized_q.reinterpret(gl.float32, [TOKEN_WIDTH, D], rows_shared).store(q_rows)
    normalized_k.reinterpret(gl.float32, [TOKEN_WIDTH, D], rows_shared).store(k_rows)
    # The solve's values in registers, so the staged rows die early.
    values = ()
    for token in gl.static_range(TOKENS_PER_SEQUENCE):
        values += (
            shared_vectors.index(token)
            .slice(2 * D, D, dim=0)
            .load(compact_layout)
            .to(gl.float32),
        )

    if raw_g is None:
        decays = projected_decay
        decay_column: gl.constexpr = 0
    else:
        decays = shared_vectors
        decay_column: gl.constexpr = 3 * D

    # The accepted records in one round trip; rows past them read as the
    # identity record (zero U and K, unit decay).
    record_head = head_idx.to(gl.int64)
    history_rows = gl.arange(0, HISTORY, layout=gl.SliceLayout(1, rows_layout))[:, None]
    history_live = history_rows < start
    history_u = cdna5.buffer_load(
        correction + slot * u_slot_stride + record_head * u_head_stride,
        history_rows * u_pos_stride + row_channels[None, :] * u_channel_stride,
        mask=history_live,
        other=0.0,
    )
    history_k = cdna5.buffer_load(
        retained_key + slot * kg_slot_stride + record_head * kg_head_stride,
        history_rows * kg_pos_stride + row_channels[None, :] * k_channel_stride,
        mask=history_live,
        other=0.0,
    )
    history_d = cdna5.buffer_load(
        retained_decay + slot * d_page_stride + record_head * d_head_stride,
        history_rows * d_pos_stride + row_channels[None, :] * d_channel_stride,
        mask=history_live,
        other=1.0,
    )

    if raw_g is None:
        decay_rows_shared = projected_decay.reinterpret(
            gl.float32, [GATE_ROWS, D], rows_shared
        ).slice(0, TOKEN_WIDTH, dim=0)
    else:
        decay_rows_shared = vector_rows.slice(3 * D, D, dim=1)
    # Window rows G_t k_t (rows t) and G_t q_t (rows 8 + t), a lane per
    # channel walking the tokens. Product rows are independent, so rows
    # past the window only feed unused rows.
    window_layout: gl.constexpr = gl.BlockedLayout(
        [TOKEN_WIDTH, 1], [1, 32], [1, WARPS], [0, 1]
    )
    window_decay = gl.associative_scan(
        decay_rows_shared.load(window_layout), 0, _kda_multiply
    )
    window_rows = gl.allocate_shared_memory(gl.float32, [16, D], padded_rows)
    window_rows.slice(0, TOKEN_WIDTH, dim=0).store(
        window_decay
        * normalized_k.reinterpret(gl.float32, [TOKEN_WIDTH, D], rows_shared).load(
            window_layout
        )
    )
    window_rows.slice(8, TOKEN_WIDTH, dim=0).store(
        window_decay
        * normalized_q.reinterpret(gl.float32, [TOKEN_WIDTH, D], rows_shared).load(
            window_layout
        )
    )

    # One 16 x 16 WMMA tile that every warp computes, for the window rows'
    # products with the inverse keys and with the records' decayed keys.
    small_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=ROW_WARPS,
        reg_bases=[],
        instr_shape=[16, 16, 4],
    )
    small_lhs: gl.constexpr = gl.DotOperandLayout(0, small_layout, k_width=4)
    small_rhs: gl.constexpr = gl.DotOperandLayout(1, small_layout, k_width=4)
    SMALL_CHUNK: gl.constexpr = 32
    # M[t, i] at t * 16 + i and P[t, i] at (8 + t) * 16 + i: token i's key
    # decayed through token t against token t's key and query. They wait for
    # the solve in LDS: kept in registers they would hold 36 VGPRs through
    # the products.
    mixes = gl.allocate_shared_memory(gl.float32, [256], shared_layout)
    if RATIO_MIXES:
        # A decay bounded below keeps G_t >= exp(window * bound) away from
        # zero, so M and P are the window rows against k_i / G_i: G_t / G_i
        # decays token i's key through t.
        inverse_keys = gl.allocate_shared_memory(gl.float32, [16, D], padded_rows)
        inverse_keys.slice(0, TOKEN_WIDTH, dim=0).store(
            normalized_k.reinterpret(gl.float32, [TOKEN_WIDTH, D], rows_shared).load(
                window_layout
            )
            / window_decay
        )
        mix_tile = gl.zeros([16, 16], gl.float32, small_layout)
        for chunk in gl.static_range(D // SMALL_CHUNK):
            mix_tile = cdna5.wmma(
                window_rows.slice(chunk * SMALL_CHUNK, SMALL_CHUNK, dim=1).load(
                    small_lhs
                ),
                inverse_keys.slice(chunk * SMALL_CHUNK, SMALL_CHUNK, dim=1)
                .permute([1, 0])
                .load(small_rhs),
                mix_tile,
            )
        mixes.reinterpret(gl.float32, [16, 16], rows_shared).store(mix_tile)
    else:
        mix_layout: gl.constexpr = gl.BlockedLayout([1], [32], [WARPS], [0])
        mix_slots = gl.arange(0, 256, layout=mix_layout)
        mix_table = gl.zeros([256], gl.float32, mix_layout)
        for token in gl.static_range(TOKENS_PER_SEQUENCE):
            key = normalized_k.index(token).load(key_layout)
            query = normalized_q.index(token).load(key_layout)
            for earlier in gl.static_range(token + 1):
                carried = normalized_k.index(earlier).load(key_layout)
                for step in gl.static_range(earlier + 1, token + 1):
                    carried *= (
                        decays.index(step)
                        .slice(decay_column, D, dim=0)
                        .load(key_layout)
                    )
                if earlier < token:
                    mix_table = gl.where(
                        mix_slots == token * 16 + earlier,
                        gl.sum(carried * key, axis=0),
                        mix_table,
                    )
                mix_table = gl.where(
                    mix_slots == (8 + token) * 16 + earlier,
                    gl.sum(carried * query, axis=0),
                    mix_table,
                )
        mixes.store(mix_table)

    rows_live = token_rows[:, None] < token_count
    cdna5.buffer_store(
        normalized_k.reinterpret(gl.float32, [TOKEN_WIDTH, D], rows_shared).load(
            rows_layout
        ),
        retained_key
        + slot * kg_slot_stride
        + record_head * kg_head_stride
        + start * kg_pos_stride,
        token_rows[:, None] * kg_pos_stride + row_channels[None, :] * k_channel_stride,
        mask=rows_live,
    )
    cdna5.buffer_store(
        decay_rows_shared.load(rows_layout),
        retained_decay
        + slot * d_page_stride
        + record_head * d_head_stride
        + start * d_pos_stride,
        token_rows[:, None] * d_pos_stride + row_channels[None, :] * d_channel_stride,
        mask=rows_live,
    )
    history_keys = gl.allocate_shared_memory(gl.float32, [HISTORY, D], shared_layout)
    history_decays = gl.allocate_shared_memory(gl.float32, [HISTORY, D], shared_layout)
    history_corrections = gl.allocate_shared_memory(
        gl.float32, [HISTORY, D], padded_rows
    )
    history_keys.reinterpret(gl.float32, [HISTORY, D], rows_shared).store(history_k)
    history_decays.reinterpret(gl.float32, [HISTORY, D], rows_shared).store(history_d)
    history_corrections.store(history_u)

    # The rank-16 term's left factor: window rows against each record's key
    # decayed by the records after it (Khat_j), stored transposed for the
    # WMMA operand; H, the records' decay product, scales the state term.
    score_channels: gl.constexpr = gl.SliceLayout(0, score_layout)
    window_score_rows = window_rows.load(score_layout)
    history_scores = gl.allocate_shared_memory(gl.float32, [HISTORY, 16], shared_layout)
    record_decay = gl.full([D], 1.0, gl.float32, score_channels)
    acc = gl.zeros([16, D], gl.float32, wmma_layout)
    if start > 0:
        # Only the live records score; the rest of the factor is zero, as
        # their corrections are.
        history_scores.reinterpret(gl.float32, [HISTORY, 16], rows_shared).store(
            gl.zeros([HISTORY, 16], gl.float32, rows_layout)
        )
        gl.barrier()
        if TOKENS_PER_SEQUENCE == 6 and CAPACITY == 16 and D == 128 and H == 12:
            # Fetch the next record while scoring the current one. Leave the
            # last score outside the loop so a single record needs no lookahead.
            live_count = start.to(gl.int32)
            this_key = history_keys.index(live_count - 1).load(score_channels)
            this_decay = history_decays.index(live_count - 1).load(score_channels)
            for back in range(live_count - 1):
                current = live_count - 1 - back
                next_key = history_keys.index(current - 1).load(score_channels)
                next_decay = history_decays.index(current - 1).load(score_channels)
                weighted_key = this_key * record_decay
                record_decay *= this_decay
                history_scores.index(current).store(
                    gl.sum(window_score_rows * weighted_key[None, :], axis=1)
                )
                this_key = next_key
                this_decay = next_decay
            final_key = this_key * record_decay
            history_scores.index(0).store(
                gl.sum(window_score_rows * final_key[None, :], axis=1)
            )
            record_decay *= this_decay
        else:
            for back in range(start.to(gl.int32)):
                record = start.to(gl.int32) - 1 - back
                decayed_key = (
                    history_keys.index(record).load(score_channels) * record_decay
                )
                history_scores.index(record).store(
                    gl.sum(window_score_rows * decayed_key[None, :], axis=1)
                )
                record_decay *= history_decays.index(record).load(score_channels)
        acc = cdna5.wmma(
            history_scores.reinterpret(gl.float32, [HISTORY, 16], rows_shared)
            .permute([1, 0])
            .load(lhs_layout),
            history_corrections.load(rhs_layout),
            acc,
        )
    records_decay = gl.allocate_shared_memory(gl.float32, [D], shared_layout)
    records_decay.store(record_decay)

    # In flight under the products and the solve.
    norm_gate_tile = gl.load(norm_gate + norm_gate_offsets)
    norm_weight_row = gl.load(norm_weight + norm_channels)
    CHUNK: gl.constexpr = 32
    cdna5.tdm.async_wait(0)
    for chunk in gl.static_range(D // CHUNK):
        lhs = window_rows.slice(chunk * CHUNK, CHUNK, dim=1).load(lhs_layout)
        lhs *= records_decay.slice(chunk * CHUNK, CHUNK).load(
            gl.SliceLayout(0, lhs_layout)
        )[None, :]
        acc = cdna5.wmma(
            lhs,
            state_tile.slice(chunk * CHUNK, CHUNK, dim=1)
            .permute([1, 0])
            .load(rhs_layout)
            .to(gl.float32),
            acc,
        )
    # Rows t: S (G_t k_t); rows 8 + t: S (G_t q_t).
    products = gl.allocate_shared_memory(gl.float32, [16, D], shared_layout)
    products.reinterpret(gl.float32, [16, D], rows_shared).store(acc)

    # The six-step solve: each lane owns value channels and walks the tokens.
    scalar_layout: gl.constexpr = gl.BlockedLayout([1], [32], [WARPS], [0])
    correction_base = (
        correction
        + slot * u_slot_stride
        + record_head * u_head_stride
        + start * u_pos_stride
    )
    # Rows past the window norm whatever they hold; their stores are masked.
    norm_rows = gl.allocate_shared_memory(
        output.dtype.element_ty, [NORM_ROWS, D], shared_layout
    )
    # For the eight-wave six-token solve, read both triangles from LDS
    # before the dependent updates. The key triangle excludes the diagonal
    # (15 terms). The query triangle includes it (21 terms).
    PREFETCH_MIXES: gl.constexpr = WARPS == 8 and TOKENS_PER_SEQUENCE == 6
    if PREFETCH_MIXES:
        key_mixes = ()
        for row in gl.static_range(TOKENS_PER_SEQUENCE):
            for col in gl.static_range(row):
                key_mixes += (
                    gl.sum(mixes.slice(row * 16 + col, 1).load(scalar_layout), axis=0),
                )
        query_mixes = ()
        for row in gl.static_range(TOKENS_PER_SEQUENCE):
            for col in gl.static_range(row + 1):
                query_mixes += (
                    gl.sum(
                        mixes.slice((8 + row) * 16 + col, 1).load(scalar_layout),
                        axis=0,
                    ),
                )

    # The product rows load ahead of the solve's dependent chain.
    predictions = ()
    priors = ()
    for token in gl.static_range(TOKENS_PER_SEQUENCE):
        predictions += (products.index(token).load(compact_layout),)
        priors += (products.index(8 + token).load(compact_layout),)
    deltas = ()
    for token in gl.static_range(TOKENS_PER_SEQUENCE):
        residual = values[token] - predictions[token]
        for earlier in gl.static_range(token):
            if PREFETCH_MIXES:
                key_mix = key_mixes[token * (token - 1) // 2 + earlier]
            else:
                key_mix = gl.sum(
                    mixes.slice(token * 16 + earlier, 1).load(scalar_layout), axis=0
                )
            residual -= key_mix * deltas[earlier]
        delta = (1.0 / (1.0 + gl.exp(-beta_logit_values[token]))) * residual
        deltas += (delta,)
        token_output = priors[token]
        for earlier in gl.static_range(token + 1):
            if PREFETCH_MIXES:
                query_mix = query_mixes[token * (token + 1) // 2 + earlier]
            else:
                query_mix = gl.sum(
                    mixes.slice((8 + token) * 16 + earlier, 1).load(scalar_layout),
                    axis=0,
                )
            token_output += query_mix * deltas[earlier]
        live = output_offsets < gl.where(token < token_count, D, 0)
        if apply_norm:
            norm_rows.index(token).store(token_output.to(output.dtype.element_ty))
        else:
            cdna5.buffer_store(
                token_output.to(output.dtype.element_ty),
                output + output_base + token * H * D,
                output_offsets,
                mask=live,
            )
        cdna5.buffer_store(
            delta,
            correction_base + token * u_pos_stride,
            output_offsets * u_channel_stride,
            mask=live,
        )

    if apply_norm:
        cdna5.buffer_store(
            _kda_gated_norm(
                norm_rows.reinterpret(
                    output.dtype.element_ty, [NORM_ROWS, D], rows_shared
                )
                .load(norm_layout)
                .to(gl.float32),
                norm_gate_tile.to(gl.float32),
                norm_weight_row.to(gl.float32),
                norm_eps,
                D,
            ).to(output.dtype.element_ty),
            output + output_base,
            norm_offsets,
            mask=norm_live,
        )


def _ratio_mixes(lower_bound: float | None, window: int) -> bool:
    """Whether the window's decay product stays far enough from FP32
    underflow (exp(-80)) for the mixes' k_i / G_i form."""
    return lower_bound is not None and lower_bound * window >= -80.0


def kda_wmma_verify_supported(
    *, draft_token_num: int, capacity: int, head_dim: int
) -> bool:
    """Whether :func:`launch_gluon_kda_wmma_verify_gfx1250` takes a verify of
    this window, retained capacity and head width."""
    return (
        head_dim == 128
        and draft_token_num <= KDA_WMMA_MAX_WINDOW.value
        and capacity - draft_token_num <= KDA_WMMA_HISTORY_RECORDS.value
    )


def _kda_wmma_verify_warps(num_heads: int, batch: int) -> int:
    """Pick the warps of the one whole-head program per head and request.

    Programs that share a compute unit are bound by its instruction issue,
    and four warps issue a third fewer instructions per program than eight,
    every output's bits unchanged; a program alone on its unit keeps eight
    warps' shorter dependent chain.
    """
    return 4 if num_heads * batch > _NUM_CUS else 8


def launch_gluon_kda_wmma_verify_gfx1250(
    *,
    output: torch.Tensor,
    mixed_qkv: torch.Tensor,
    qkv_ring: torch.Tensor,
    qkv_ring_heads: torch.Tensor,
    conv_weights: torch.Tensor,
    raw_g: torch.Tensor | None,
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
    f_a_out: torch.Tensor | None,
    f_b_weight: torch.Tensor | None,
    retained_key: torch.Tensor,
    retained_decay: torch.Tensor,
    retained_length: torch.Tensor,
    live_indices: torch.Tensor,
    record_slots: torch.Tensor,
    output_norm=None,
) -> None:
    """Launch one whole-head program per head and request into ``output``,
    for arguments the recurrent launcher checked and
    :func:`kda_wmma_verify_supported` admits."""
    norm_gate = norm_weight = output
    if output_norm is not None:
        norm_gate, norm_weight = output_norm.gate, output_norm.weight
    gluon_kda_fused_paged_verify_wmma_gfx1250[(num_heads, read_indices.numel())](
        query_start_loc=query_start_loc,
        read_indices=read_indices,
        qkv_ring_heads=qkv_ring_heads,
        live_indices=live_indices,
        record_slots=record_slots,
        retained_length=retained_length,
        query_stride=query_start_loc.stride(0),
        read_stride=read_indices.stride(0),
        live_stride=live_indices.stride(0),
        slot_stride=record_slots.stride(0),
        length_stride=retained_length.stride(0),
        slot_count=correction.shape[0],
        f_b_weight=f_b_weight,
        f_a_out=f_a_out,
        state_pool=state_pool,
        qkv_ring=qkv_ring,
        mixed_qkv=mixed_qkv,
        beta_logits=beta_logits,
        conv_weights=conv_weights,
        raw_g=raw_g,
        output=output,
        correction=correction,
        retained_key=retained_key,
        retained_decay=retained_decay,
        u_channel_stride=correction.stride(3),
        k_channel_stride=retained_key.stride(3),
        d_page_stride=retained_decay.stride(0),
        d_head_stride=retained_decay.stride(1),
        d_pos_stride=retained_decay.stride(2),
        d_channel_stride=retained_decay.stride(3),
        u_slot_stride=correction.stride(0),
        u_head_stride=correction.stride(1),
        u_pos_stride=correction.stride(2),
        kg_slot_stride=retained_key.stride(0),
        kg_head_stride=retained_key.stride(1),
        kg_pos_stride=retained_key.stride(2),
        total_rows=mixed_qkv.shape[0],
        a_log=A_log,
        dt_bias=dt_bias,
        H=num_heads,
        D=head_dim,
        F_A=head_dim,
        TOKENS_PER_SEQUENCE=draft_token_num,
        TOKEN_WIDTH=triton.next_power_of_2(draft_token_num),
        MIXED_ROW_STRIDE=mixed_qkv.stride(0),
        QKV_RING_SLOT_STRIDE=qkv_ring.stride(0),
        CONV_WEIGHT_ROW_STRIDE=conv_weights.stride(0),
        CONV_WEIGHT_COL_STRIDE=conv_weights.stride(1),
        QKV_RING_HEAD_STRIDE=qkv_ring_heads.stride(0),
        QKV_RING_ROW_STRIDE=qkv_ring.stride(1),
        GATE_ROW_STRIDE=0 if raw_g is None else raw_g.stride(0),
        F_A_ROW_STRIDE=0 if f_a_out is None else f_a_out.stride(0),
        BETA_ROW_STRIDE=beta_logits.stride(0),
        CAPACITY=correction.shape[2],
        STATE_POOL_PAGE_STRIDE=state_pool.stride(0),
        NUM_POOL_SLOTS=state_pool.shape[0],
        HAS_LOWER_BOUND=lower_bound is not None,
        LOWER_BOUND=0.0 if lower_bound is None else lower_bound,
        norm_gate=norm_gate,
        norm_weight=norm_weight,
        NORM_GATE_ROW_STRIDE=0 if output_norm is None else norm_gate.stride(0),
        norm_eps=0.0 if output_norm is None else float(output_norm.eps),
        apply_norm=int(output_norm is not None),
        RATIO_MIXES=_ratio_mixes(lower_bound, triton.next_power_of_2(draft_token_num)),
        num_warps=_kda_wmma_verify_warps(num_heads, read_indices.numel()),
        debug=False,
        sanitize_overflow=False,
    )
