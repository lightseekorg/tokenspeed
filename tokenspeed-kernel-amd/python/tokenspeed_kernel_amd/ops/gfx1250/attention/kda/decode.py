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

"""GFX1250 Gluon KDA decode kernels using V-major recurrent state."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton
from tokenspeed_kernel_amd.ops._kda_records import (
    kda_records_launch_metadata,
    kda_retained_panel,
    retained_ring_row,
    validate_kda_retained_verify,
)

cdna5 = gl.amd.cdna5
_NUM_XCDS = gl.constexpr(8)
# Accepted records the verify replays from LDS (1.5 KB each per program); a
# multiple of the replay's four-record groups.
_KDA_STAGED_RECORDS = 16
# From this batch a head's panels take one program, and the chunked WMMA
# verify (verify_wmma.py) replaces their steps, with the same error against
# an FP64 verify, in other low-order bits.
_KDA_WMMA_MIN_BATCH = 12
_norm_arrival_counters: dict[tuple[int, int, int], torch.Tensor] = {}


def _kda_value_splits(batch: int) -> int:
    """Pick how many programs share one head's eight value panels.

    This is the verify grid's choice, which spans only heads and requests.
    gfx1250 runs wave32, so a head's panel loop occupies half the lanes a
    CDNA wave would; splitting the panels wider keeps small batches from
    leaving most of the 256 CUs idle. Beyond 16 rows the grid already fills
    the device and splitting only duplicates the convolution and gate work.
    From two requests the verify norms its output, and a head's norm waits
    for the last of its splits: two requests take four rather than eight.
    """
    return max(1, min(8 if batch == 1 else 4, 16 // triton.next_power_of_2(batch)))


def _kda_verify_panel_rows(value_splits: int) -> int:
    """Return the value rows a verify program updates per step of its panel loop.

    Each split owns one panel of its share of the head, so a program that
    owns a whole head updates all 128 rows per step: two 64-row panels in
    series pay the steps' dependent chain twice.
    """
    return 128 // value_splits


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
    """Apply one delta-rule update and return the updated state and output."""
    prediction = gl.sum(running * key[None, :], axis=1)
    prior_output = gl.sum(running * query[None, :], axis=1)
    delta = beta * (value - prediction)
    running += delta[:, None] * key[None, :]
    return running, prior_output + delta * key_query, delta


@gluon.jit
def _kda_qkvd_indices(head_idx, H: gl.constexpr, D: gl.constexpr):
    """Map Q/K/V/decay lanes to their input channels."""
    layout: gl.constexpr = gl.BlockedLayout(
        [16 // gl.num_warps()], [32], [gl.num_warps()], [0]
    )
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
def _kda_step_inputs(
    token,
    normalized_q,
    normalized_k,
    decays,
    vectors,
    scalars,
    DECAY_COLUMN: gl.constexpr,
    split,
    ROW: gl.constexpr,
    PANEL: gl.constexpr,
    D: gl.constexpr,
    TOKEN_WIDTH: gl.constexpr,
    KEY_LAYOUT: gl.constexpr,
    VALUE_LAYOUT: gl.constexpr,
):
    """Load one step's key vectors and its value, beta and K.Q panel rows."""
    query = normalized_q.index(token).load(KEY_LAYOUT)
    key = normalized_k.index(token).load(KEY_LAYOUT)
    decay = decays.index(token).slice(DECAY_COLUMN, D, dim=0).load(KEY_LAYOUT)
    if split is None:
        value = vectors.index(token).slice(2 * D + ROW, PANEL, dim=0).load(VALUE_LAYOUT)
    else:
        # The third of the four vectors is V. Beta and K.Q are broadcast,
        # so every split can take their first panel (ROW is zero).
        value = vectors.index((4 * token + 2) * (D // PANEL) + split).load(VALUE_LAYOUT)
    return (
        query,
        key,
        decay,
        value,
        scalars.index(token).slice(ROW, PANEL, dim=0).load(VALUE_LAYOUT),
        scalars.index(TOKEN_WIDTH + token).slice(ROW, PANEL, dim=0).load(VALUE_LAYOUT),
    )


@gluon.jit
def _wait_stores():
    """Wait until this wave's global stores are acknowledged."""
    gl.inline_asm_elementwise(
        asm="s_wait_storecnt 0x0",
        constraints="=v,0",
        args=[gl.arange(0, 32, gl.BlockedLayout([1], [32], [gl.num_warps()], [0]))],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _kda_gated_norm(values, gate, weight, eps, D: gl.constexpr):
    """The gated RMSNorm of token rows of one head's output, in
    ``rmsnorm_gated_sigmoid``'s layout and operation order (same bits)."""
    variance = gl.sum(values * values, axis=1) / D
    return (
        values
        * gl.rsqrt(variance + eps)[:, None]
        * weight[None, :]
        * (1 / (1 + gl.exp(-gate)))
    )


@gluon.jit
def _kda_staged_replay(
    running,
    staged_u,
    staged_k,
    staged_d,
    count,
    split,
    PANELS: gl.constexpr,
    ROW: gl.constexpr,
    PANEL: gl.constexpr,
    VALUE_LAYOUT: gl.constexpr,
    KEY_LAYOUT: gl.constexpr,
):
    """Apply the first ``count`` LDS-staged records to one panel, four at a time.

    Rows past the records hold the identity record, so a group may overrun.
    """
    for first in range(0, count, 4):
        for offset in gl.static_range(4):
            position = first + offset
            if split is None:
                u = staged_u.index(position).slice(ROW, PANEL, dim=0).load(VALUE_LAYOUT)
            else:
                u = staged_u.index(position * PANELS + split).load(VALUE_LAYOUT)
            k = staged_k.index(position).load(KEY_LAYOUT)
            d = staged_d.index(position).load(KEY_LAYOUT)
            running = running * d[None, :] + u[:, None] * k[None, :]
    return running


@gluon.jit
def _kda_store_window(
    key_rows,
    decay_rows,
    raw_rows,
    key_base,
    decay_base,
    ring_base,
    token_count,
    ring_head,
    kg_pos_stride,
    k_channel_stride,
    d_pos_stride,
    d_channel_stride,
    QKV_RING_ROW_STRIDE: gl.constexpr,
    TOKENS_PER_SEQUENCE: gl.constexpr,
    TOKEN_WIDTH: gl.constexpr,
    H: gl.constexpr,
    D: gl.constexpr,
    rows_layout: gl.constexpr,
):
    """Store the window's normalized keys and decays as its candidate
    records, and its pre-convolution rows for commit: candidate t in the
    slot's ring row (head + t) mod RING."""
    token_rows = gl.arange(0, TOKEN_WIDTH, layout=gl.SliceLayout(1, rows_layout))
    row_channels = gl.arange(0, D, layout=gl.SliceLayout(0, rows_layout))
    rows_live = token_rows[:, None] < token_count
    cdna5.buffer_store(
        key_rows.load(rows_layout),
        key_base,
        token_rows[:, None] * kg_pos_stride + row_channels[None, :] * k_channel_stride,
        mask=rows_live,
    )
    cdna5.buffer_store(
        decay_rows.load(rows_layout),
        decay_base,
        token_rows[:, None] * d_pos_stride + row_channels[None, :] * d_channel_stride,
        mask=rows_live,
    )
    raw_parts = gl.arange(0, 4 * TOKEN_WIDTH, layout=gl.SliceLayout(1, rows_layout))[
        :, None
    ]
    cdna5.buffer_store(
        raw_rows.load(rows_layout).to(ring_base.dtype.element_ty),
        ring_base,
        retained_ring_row(ring_head + raw_parts // 4, TOKENS_PER_SEQUENCE)
        * QKV_RING_ROW_STRIDE
        + (raw_parts % 4) * (H * D)
        + row_channels[None, :],
        mask=(raw_parts % 4 < 3) & (raw_parts // 4 < token_count),
    )


@gluon.jit(
    launch_metadata=kda_records_launch_metadata,
    # Record and ring slot strides keep their divisibility specialization so
    # the record and window stores stay 16 bytes wide.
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
    ],
)
def gluon_kda_fused_paged_verify_nostore_vmajor_gfx1250(
    # The leading 30 dwords of arguments arrive preloaded in SGPRs: the
    # request metadata and the pointers its first loads need lead the list,
    # so those loads do not wait on a kernel-argument fetch.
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
    VALUE_SPLITS: gl.constexpr,
    PANEL: gl.constexpr,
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
    EARLY_GATE_ROWS: gl.constexpr,
    norm_gate,
    norm_weight,
    norm_arrivals,
    NORM_GATE_ROW_STRIDE,
    norm_eps,
    OUTPUT_NORM: gl.constexpr,
):
    """Verify candidates into request-slot U, normalized K and decay history.

    One WMMA tile projects the window's inline gates and one pass over the
    token rows normalizes Q and K, instead of every lane repeating each token.
    The first STAGED_RECORDS accepted records are replayed from LDS, any later
    ones from global memory.

    With OUTPUT_NORM the output is the layer's gated RMSNorm of the attention
    output. A program that owns the whole head norms it from LDS; split
    programs count their arrivals per head and request, and the last one to
    arrive norms the head's rows the others stored and rezeroes the count.
    """
    head_program_idx = gl.program_id(0)
    if VALUE_SPLITS > 1:
        # Workgroups go round-robin over the XCDs; keep every split of a head
        # on one XCD so the splits sharing its cache lines share one L2.
        xcd_slot = head_program_idx // _NUM_XCDS
        head_idx = head_program_idx % _NUM_XCDS + _NUM_XCDS * (xcd_slot // VALUE_SPLITS)
        value_split_idx = xcd_slot % VALUE_SPLITS
        if head_idx >= H:
            return
    else:
        head_idx = head_program_idx
        value_split_idx = 0
    sequence_idx = gl.program_id(1).to(gl.int64)

    # Physical state tiles are [V, K]; whole value rows per wave32 warp keep
    # the per-panel key reductions inside a wave.
    NUM_PANELS: gl.constexpr = D // PANEL
    state_layout: gl.constexpr = gl.BlockedLayout(
        [PANEL // 16, 8],
        [2, 16],
        [8, 1],
        [1, 0],
    )
    key_layout: gl.constexpr = gl.SliceLayout(0, state_layout)
    value_layout: gl.constexpr = gl.SliceLayout(1, state_layout)
    key_offsets = gl.arange(0, D, layout=key_layout)
    compact_layout: gl.constexpr = gl.BlockedLayout([1], [32], [8], [0])
    output_offsets = gl.arange(0, D, layout=compact_layout)
    shared_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    # The same unswizzled rows, viewed whole for the passes over every token.
    rows_shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    # Token rows reduce in key_layout's in-lane order and lane tree.
    rows_layout: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [8, 1], [1, 0])
    token_rows = gl.arange(0, TOKEN_WIDTH, layout=gl.SliceLayout(1, rows_layout))
    row_channels = gl.arange(0, D, layout=gl.SliceLayout(0, rows_layout))
    shared_vectors = gl.allocate_shared_memory(
        gl.float32, [TOKEN_WIDTH, 4 * D], shared_layout
    )
    # Every load the window needs waits on at most the first metadata round
    # trip, so all of them issue before the checks that wait on the second
    # (the slot's record count). Their indices stay in bounds until then, and
    # nothing is stored unless the request is live.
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
        # Tokens are the tile's rows and this head's gate channels its
        # columns, 16 per wave; rows past the window only feed unused LDS rows.
        GATE_ROWS: gl.constexpr = 16 if TOKEN_WIDTH <= 16 else TOKEN_WIDTH
        gate_layout: gl.constexpr = gl.amd.AMDWMMALayout(
            version=3,
            transposed=True,
            warp_bases=[[0, 1], [0, 2], [0, 4]],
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
        # Serving packs fixed-width windows, so a request's rows normally start
        # at sequence_idx * TOKENS_PER_SEQUENCE. Split programs load those gate
        # inputs with the weights, before the boundaries arrive, so the
        # projection runs under the state loads; other boundaries reload.
        dense_base = sequence_idx.to(gl.int64) * TOKENS_PER_SEQUENCE
        if EARLY_GATE_ROWS:
            dense_rows = gl.minimum(
                dense_base + gl.minimum(lhs_tokens, TOKENS_PER_SEQUENCE - 1),
                total_rows - 1,
            )
            f_a_tile = gl.load(
                f_a_out + dense_rows[:, None] * F_A_ROW_STRIDE + lhs_k[None, :]
            )
            gl.amd.hint.sched_barrier()
    output_base = (token_base * H + head_idx) * D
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
    # Rows past the window reload the last live row instead of masking the
    # loads: a uniform mask becomes a branch with a memory wait per load. Only
    # masked stores consume those rows.
    last_row = gl.minimum(
        token_base + gl.minimum(gl.maximum(token_count, 1), TOKENS_PER_SEQUENCE) - 1,
        total_rows - 1,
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
    panel_value_offsets = gl.arange(0, PANEL, layout=value_layout)
    if OUTPUT_NORM:
        gl.static_assert(D == 128, "the output norm tile is written for 128-wide heads")
        NORM_ROWS: gl.constexpr = 16 if TOKEN_WIDTH <= 16 else TOKEN_WIDTH
        # rmsnorm_gated_sigmoid's tile: a row reduces over eight values in a
        # lane, then over sixteen lanes.
        norm_layout: gl.constexpr = gl.BlockedLayout(
            [1, 8], [2, 16], [gl.num_warps(), 1], [1, 0]
        )
        norm_tokens = gl.arange(0, NORM_ROWS, layout=gl.SliceLayout(1, norm_layout))
        norm_channels = gl.arange(0, D, layout=gl.SliceLayout(0, norm_layout))
        norm_offsets = norm_tokens[:, None] * (H * D) + norm_channels[None, :]
        norm_live = (norm_tokens[:, None] < token_count) & (norm_channels[None, :] < D)
        norm_gate_offsets = (
            gl.minimum(token_base + norm_tokens, last_row)[:, None]
            * NORM_GATE_ROW_STRIDE
            + head_idx * D
            + norm_channels[None, :]
        )

    # With one split the same program owns every panel, so a one-deep window
    # carries the next panel's load across iterations. gfx1250 has half the
    # per-thread register file of CDNA, so the window stays at one panel.
    # static_range permits the unrolled tuple window to change length.
    off_pipe = ()
    raw_pipe = ()
    if VALUE_SPLITS == 1:
        _off = panel_value_offsets[:, None] * D + key_offsets[None, :]
        _raw = gl.load(state_pool + read_base + _off).to(gl.float32)
        off_pipe = (_off,)
        raw_pipe = (_raw,)
    else:
        first_offsets = (
            panel_value_offsets[:, None]
            + value_split_idx * (NUM_PANELS // VALUE_SPLITS) * PANEL
        ) * D + key_offsets[None, :]
        first_raw = gl.load(state_pool + read_base + first_offsets).to(gl.float32)

    # Process Q/K/V/decay together so Q/K/V share convolution loads.
    # Decay lanes use Q as an in-bounds dummy address and skip state writes.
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
    # One vector load covers the window's beta logits; a scalar load per
    # token waits on the address translations issued ahead of it.
    beta_rows = gl.load(
        beta_logits
        + gl.minimum(token_base + token_rows, last_row) * BETA_ROW_STRIDE
        + head_idx
    ).to(gl.float32)
    if raw_g is None:
        gate_rows = gl.minimum(token_base + lhs_tokens, last_row)
        if not EARLY_GATE_ROWS:
            f_a_tile = gl.load(
                f_a_out + gate_rows[:, None] * F_A_ROW_STRIDE + lhs_k[None, :]
            )
    else:
        decay_bias = gl.load(dt_bias + decay_channel).to(gl.float32)
    # Keep the scheduler from sinking later tokens' loads below the earlier
    # tokens' projections, which would wait on each in turn.
    gl.amd.hint.sched_barrier()

    if not valid_read:
        if value_split_idx == 0:
            if OUTPUT_NORM:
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
        return
    if token_count == 0:
        return

    record_head = head_idx.to(gl.int64)
    if STAGED_RECORDS > 0:
        # Fetch the accepted records in one round trip rather than one
        # dependent round trip per record. Rows past them read as the
        # identity record (zero U and K, unit decay).
        staged_positions = gl.arange(
            0, STAGED_RECORDS, layout=gl.SliceLayout(1, rows_layout)
        )[:, None]
        staged_live = staged_positions < start
        staged_u = cdna5.buffer_load(
            correction + slot * u_slot_stride + record_head * u_head_stride,
            staged_positions * u_pos_stride + row_channels[None, :] * u_channel_stride,
            mask=staged_live,
            other=0.0,
        )
        staged_k = cdna5.buffer_load(
            retained_key + slot * kg_slot_stride + record_head * kg_head_stride,
            staged_positions * kg_pos_stride + row_channels[None, :] * k_channel_stride,
            mask=staged_live,
            other=0.0,
        )
        staged_d = cdna5.buffer_load(
            retained_decay + slot * d_page_stride + record_head * d_head_stride,
            staged_positions * d_pos_stride + row_channels[None, :] * d_channel_stride,
            mask=staged_live,
            other=1.0,
        )

    owner_split = value_split_idx == 0
    if raw_g is None:
        # The projection needs neither the state nor the convolution history,
        # so it runs while their loads are in flight.
        if EARLY_GATE_ROWS:
            if token_base != dense_base:
                f_a_tile = gl.load(
                    f_a_out + gate_rows[:, None] * F_A_ROW_STRIDE + lhs_k[None, :]
                )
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

    # Rows 4 * token + part, the decay part unused.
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

        # Verify and recovery must normalize the same activation-dtype K.
        qkv_value = qkv_value.to(mixed_qkv.dtype.element_ty).to(gl.float32)

        if raw_g is None:
            shared_vectors.index(token_offset).store(qkv_value)
        else:
            raw_gate_value = raw_gate_values[token_offset]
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

    if STAGED_RECORDS > 0:
        retained_u = gl.allocate_shared_memory(
            gl.float32, [STAGED_RECORDS, D], shared_layout
        )
        retained_k = gl.allocate_shared_memory(
            gl.float32, [STAGED_RECORDS, D], shared_layout
        )
        retained_d = gl.allocate_shared_memory(
            gl.float32, [STAGED_RECORDS, D], shared_layout
        )
        retained_u.reinterpret(gl.float32, [STAGED_RECORDS, D], rows_shared).store(
            staged_u
        )
        retained_k.reinterpret(gl.float32, [STAGED_RECORDS, D], rows_shared).store(
            staged_k
        )
        retained_d.reinterpret(gl.float32, [STAGED_RECORDS, D], rows_shared).store(
            staged_d
        )

    vector_rows = shared_vectors.reinterpret(
        gl.float32, [TOKEN_WIDTH, 4 * D], rows_shared
    )
    q_rows = vector_rows.slice(0, D, dim=1).load(rows_layout)
    k_rows = vector_rows.slice(D, D, dim=1).load(rows_layout)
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
    # With eight value splits the verify loop would be emitted eight times,
    # even though each program only executes one copy. For the eight-token
    # window with a separate norm, index that split's panel directly in LDS.
    DIRECT: gl.constexpr = (
        VALUE_SPLITS == 8
        and NUM_PANELS == VALUE_SPLITS
        and TOKENS_PER_SEQUENCE == 8
        and STAGED_RECORDS == CAPACITY
        and not OUTPUT_NORM
    )
    # Broadcast beta and K.Q only across the columns the verify loop
    # reads. A directly indexed split always reads the first panel.
    scalar_width: gl.constexpr = PANEL if DIRECT else D
    scalar_layout: gl.constexpr = (
        gl.BlockedLayout([1, 1], [2, 16], [8, 1], [1, 0]) if DIRECT else rows_layout
    )
    lanes: gl.constexpr = gl.SliceLayout(1, scalar_layout)
    token_scalars = gl.allocate_shared_memory(
        gl.float32, [2 * TOKEN_WIDTH, scalar_width], shared_layout
    )
    scalar_rows = token_scalars.reinterpret(
        gl.float32, [2 * TOKEN_WIDTH, scalar_width], rows_shared
    )
    broadcast = gl.zeros([TOKEN_WIDTH, scalar_width], gl.float32, scalar_layout)
    scalar_rows.slice(0, TOKEN_WIDTH, dim=0).store(
        broadcast + gl.convert_layout(1.0 / (1.0 + gl.exp(-beta_rows)), lanes)[:, None]
    )
    scalar_rows.slice(TOKEN_WIDTH, TOKEN_WIDTH, dim=0).store(
        broadcast + gl.convert_layout(gl.sum(k_rows * q_rows, axis=1), lanes)[:, None]
    )

    if raw_g is None:
        decays = projected_decay
        decay_column: gl.constexpr = 0
    else:
        decays = shared_vectors
        decay_column: gl.constexpr = 3 * D

    if raw_g is None:
        decay_rows = projected_decay.reinterpret(
            gl.float32, [GATE_ROWS, D], rows_shared
        ).slice(0, TOKEN_WIDTH, dim=0)
    else:
        decay_rows = vector_rows.slice(3 * D, D, dim=1)
    # A program that owns its head or norms nothing stores the window's
    # records before its panel, so their acknowledgements overlap the steps
    # rather than end the program; split programs that take part in the norm
    # store them after their panel.
    STORE_EARLY: gl.constexpr = VALUE_SPLITS == 1 or not OUTPUT_NORM
    if STORE_EARLY and owner_split:
        _kda_store_window(
            normalized_k.reinterpret(gl.float32, [TOKEN_WIDTH, D], rows_shared),
            decay_rows,
            raw_vectors.reinterpret(
                mixed_qkv.dtype.element_ty, [4 * TOKEN_WIDTH, D], rows_shared
            ),
            retained_key
            + slot * kg_slot_stride
            + record_head * kg_head_stride
            + start * kg_pos_stride,
            retained_decay
            + slot * d_page_stride
            + record_head * d_head_stride
            + start * d_pos_stride,
            qkv_ring_rows + head_idx * D,
            token_count,
            ring_head,
            kg_pos_stride,
            k_channel_stride,
            d_pos_stride,
            d_channel_stride,
            QKV_RING_ROW_STRIDE,
            TOKENS_PER_SEQUENCE,
            TOKEN_WIDTH,
            H,
            D,
            rows_layout,
        )

    # A step's output and correction land in column `step` of a register
    # tile whose rows sit where the step's value rows do, and the tile is
    # stored after the last step: a store between dependent steps stalls the
    # next, and an LDS row per step takes a barrier per step.
    STEP_COLUMNS: gl.constexpr = 16 if TOKEN_WIDTH <= 16 else TOKEN_WIDTH
    step_layout: gl.constexpr = gl.BlockedLayout(
        [PANEL // 16, STEP_COLUMNS // 16], [2, 16], [8, 1], [1, 0]
    )
    step_value_layout: gl.constexpr = gl.SliceLayout(1, step_layout)
    step_rows = gl.arange(0, PANEL, layout=step_value_layout)[:, None]
    step_columns = gl.arange(0, STEP_COLUMNS, layout=gl.SliceLayout(0, step_layout))[
        None, :
    ]
    step_live = step_columns < token_count
    correction_base = (
        correction
        + slot * u_slot_stride
        + record_head * u_head_stride
        + start * u_pos_stride
    )

    if OUTPUT_NORM and VALUE_SPLITS == 1:
        # The head's output rows, value-major, for the norm after the last panel.
        norm_rows = gl.allocate_shared_memory(
            output.dtype.element_ty,
            [D, STEP_COLUMNS],
            gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]),
        )

    # Assign each panel to one value split. With one split, the same program
    # owns every panel and the pipeline window carries loads between iterations.
    panels_per_split: gl.constexpr = NUM_PANELS // VALUE_SPLITS
    if DIRECT:
        split = value_split_idx
        vectors = shared_vectors.reinterpret(
            gl.float32, [TOKEN_WIDTH * 4 * NUM_PANELS, PANEL], shared_layout
        )
        corrections = retained_u.reinterpret(
            gl.float32, [STAGED_RECORDS * NUM_PANELS, PANEL], shared_layout
        )
    else:
        split = None
        vectors = shared_vectors
        if STAGED_RECORDS > 0:
            corrections = retained_u
    for panel_idx in gl.static_range(1 if DIRECT else NUM_PANELS):
        if DIRECT or value_split_idx == panel_idx // panels_per_split:
            value_row = value_split_idx * PANEL if DIRECT else panel_idx * PANEL
            norm_panel: gl.constexpr = (
                OUTPUT_NORM and panel_idx % panels_per_split == panels_per_split - 1
            )
            if norm_panel:
                # In flight under the steps; the norm after them reads both.
                norm_gate_tile = gl.load(norm_gate + norm_gate_offsets)
                norm_weight_row = gl.load(norm_weight + norm_channels)
            if VALUE_SPLITS == 1:
                panel_offsets = off_pipe[0]
                running = raw_pipe[0]
                # Issue the next panel before this panel's steps.
                next_idx = panel_idx + 1
                if next_idx < NUM_PANELS:
                    next_offsets = (
                        panel_value_offsets[:, None] + next_idx * PANEL
                    ) * D + key_offsets[None, :]
                    next_raw = gl.load(state_pool + read_base + next_offsets).to(
                        gl.float32
                    )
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
                    panel_value_offsets[:, None] + panel_idx * PANEL
                ) * D + key_offsets[None, :]
                running = gl.load(state_pool + read_base + panel_offsets).to(gl.float32)

            if STAGED_RECORDS > 0:
                running = _kda_staged_replay(
                    running,
                    corrections,
                    retained_k,
                    retained_d,
                    gl.minimum(start, STAGED_RECORDS).to(gl.int32),
                    split,
                    NUM_PANELS,
                    panel_idx * PANEL,
                    PANEL,
                    value_layout,
                    key_layout,
                )
            if STAGED_RECORDS < CAPACITY:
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
                    panel_idx * PANEL + panel_value_offsets,
                    key_offsets,
                    STAGED_RECORDS,
                )

            # Cold instruction fetch costs far more than the steps' LDS reads,
            # so the steps run as a loop over the live tokens, each reading
            # the next step's rows ahead of its own update.
            q_value, k_value, decay, value_panel, beta_panel, key_query_panel = (
                _kda_step_inputs(
                    0,
                    normalized_q,
                    normalized_k,
                    decays,
                    vectors,
                    token_scalars,
                    decay_column,
                    split,
                    panel_idx * PANEL,
                    PANEL,
                    D,
                    TOKEN_WIDTH,
                    key_layout,
                    value_layout,
                )
            )
            output_tile = gl.zeros([PANEL, STEP_COLUMNS], gl.float32, step_layout)
            delta_tile = gl.zeros([PANEL, STEP_COLUMNS], gl.float32, step_layout)
            for step in range(token_count.to(gl.int32)):
                next_q, next_k, next_decay, next_value, next_beta, next_key_query = (
                    _kda_step_inputs(
                        gl.minimum(step + 1, TOKEN_WIDTH - 1),
                        normalized_q,
                        normalized_k,
                        decays,
                        vectors,
                        token_scalars,
                        decay_column,
                        split,
                        panel_idx * PANEL,
                        PANEL,
                        D,
                        TOKEN_WIDTH,
                        key_layout,
                        value_layout,
                    )
                )
                running *= decay[None, :]
                running, panel_out, delta = _kda_recurrent_step(
                    running, k_value, q_value, value_panel, beta_panel, key_query_panel
                )
                step_column = step_columns == step
                output_tile = gl.where(
                    step_column,
                    gl.convert_layout(panel_out, step_value_layout)[:, None],
                    output_tile,
                )
                delta_tile = gl.where(
                    step_column,
                    gl.convert_layout(delta, step_value_layout)[:, None],
                    delta_tile,
                )
                q_value = next_q
                k_value = next_k
                decay = next_decay
                value_panel = next_value
                beta_panel = next_beta
                key_query_panel = next_key_query
            # Buffer stores drop masked lanes by offset rather than branching
            # around the store.
            if OUTPUT_NORM and VALUE_SPLITS == 1:
                norm_rows.slice(panel_idx * PANEL, PANEL, dim=0).store(
                    output_tile.to(output.dtype.element_ty)
                )
            elif OUTPUT_NORM:
                # Device-scope stores: the head's last split reads them back.
                cdna5.buffer_store(
                    output_tile.to(output.dtype.element_ty),
                    output + output_base + panel_idx * PANEL,
                    step_columns * (H * D) + step_rows,
                    mask=step_live,
                    cache=".cg",
                )
            else:
                cdna5.buffer_store(
                    output_tile.to(output.dtype.element_ty),
                    output + output_base + value_row,
                    step_columns * (H * D) + step_rows,
                    mask=step_live,
                )
            cdna5.buffer_store(
                delta_tile,
                correction_base,
                step_columns * u_pos_stride
                + (value_row + step_rows) * u_channel_stride,
                mask=step_live,
            )
            if norm_panel:
                if VALUE_SPLITS == 1:
                    gl.barrier()
                    cdna5.buffer_store(
                        _kda_gated_norm(
                            norm_rows.permute([1, 0]).load(norm_layout).to(gl.float32),
                            norm_gate_tile.to(gl.float32),
                            norm_weight_row.to(gl.float32),
                            norm_eps,
                            D,
                        ).to(output.dtype.element_ty),
                        output + output_base,
                        norm_offsets,
                        mask=norm_live,
                    )
                else:
                    # ".cg" stores and loads work at device scope, so once
                    # every wave's stores are acknowledged the arrival needs
                    # no release or acquire of its own.
                    _wait_stores()
                    gl.barrier()
                    arrivals = norm_arrivals + sequence_idx * H + head_idx
                    arrived = gl.atomic_add(arrivals, 1, sem="relaxed", scope="gpu")
                    if arrived == VALUE_SPLITS - 1:
                        gl.store(arrivals, gl.full([], 0, gl.int32))
                        head_rows = cdna5.buffer_load(
                            output + output_base,
                            norm_offsets,
                            mask=norm_live,
                            other=0.0,
                            cache=".cg",
                        )
                        cdna5.buffer_store(
                            _kda_gated_norm(
                                head_rows.to(gl.float32),
                                norm_gate_tile.to(gl.float32),
                                norm_weight_row.to(gl.float32),
                                norm_eps,
                                D,
                            ).to(output.dtype.element_ty),
                            output + output_base,
                            norm_offsets,
                            mask=norm_live,
                        )

    if not STORE_EARLY and owner_split:
        _kda_store_window(
            normalized_k.reinterpret(gl.float32, [TOKEN_WIDTH, D], rows_shared),
            decay_rows,
            raw_vectors.reinterpret(
                mixed_qkv.dtype.element_ty, [4 * TOKEN_WIDTH, D], rows_shared
            ),
            retained_key
            + slot * kg_slot_stride
            + record_head * kg_head_stride
            + start * kg_pos_stride,
            retained_decay
            + slot * d_page_stride
            + record_head * d_head_stride
            + start * d_pos_stride,
            qkv_ring_rows + head_idx * D,
            token_count,
            ring_head,
            kg_pos_stride,
            k_channel_stride,
            d_pos_stride,
            d_channel_stride,
            QKV_RING_ROW_STRIDE,
            TOKENS_PER_SEQUENCE,
            TOKEN_WIDTH,
            H,
            D,
            rows_layout,
        )


def _norm_arrivals(entries: int, device: torch.device) -> torch.Tensor:
    """Zero-once arrival counts for split programs' output norm.

    The last program of each head and request rezeroes its count, so the
    counts stay zero between launches on their stream; caching them per
    stream keeps graph-captured pointers alive.
    """
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    stream = int(torch.cuda.current_stream(device_index).cuda_stream)
    key = (device_index, stream, triton.next_power_of_2(entries))
    counts = _norm_arrival_counters.get(key)
    if counts is None:
        counts = torch.zeros(key[2], dtype=torch.int32, device=device)
        _norm_arrival_counters[key] = counts
    return counts


def _launch_kda_verify_gfx1250(
    *,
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
    retained_key,
    retained_decay,
    retained_length,
    live_indices,
    record_slots,
    output_norm=None,
) -> torch.Tensor:
    batch = read_indices.numel()
    output = torch.empty(
        (1, mixed_qkv.shape[0], num_heads, head_dim),
        device=mixed_qkv.device,
        dtype=mixed_qkv.dtype,
    )
    result = output
    if output_norm is not None:
        if (
            head_dim != 128
            or output_norm.gate.shape != (mixed_qkv.shape[0], num_heads * head_dim)
            or output_norm.gate.stride(-1) != 1
            or output_norm.weight.shape != (head_dim,)
        ):
            raise ValueError("the KDA verify output norm must match its rows and heads")
        result = output.view(mixed_qkv.shape[0], num_heads * head_dim)
    if not batch or mixed_qkv.shape[0] == 0:
        return result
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
    if batch >= _KDA_WMMA_MIN_BATCH:
        # Imported here: the WMMA verify builds on this module's helpers.
        from tokenspeed_kernel_amd.ops.gfx1250.attention.kda import verify_wmma

        if verify_wmma.kda_wmma_verify_supported(
            draft_token_num=draft_token_num,
            capacity=correction.shape[2],
            head_dim=head_dim,
        ):
            verify_wmma.launch_gluon_kda_wmma_verify_gfx1250(
                output=output,
                mixed_qkv=mixed_qkv,
                qkv_ring=qkv_ring,
                qkv_ring_heads=qkv_ring_heads,
                conv_weights=conv_weights,
                raw_g=raw_g,
                beta_logits=beta_logits,
                A_log=A_log,
                dt_bias=dt_bias,
                state_pool=state_pool,
                read_indices=read_indices,
                correction=correction,
                query_start_loc=query_start_loc,
                num_heads=num_heads,
                head_dim=head_dim,
                draft_token_num=draft_token_num,
                lower_bound=lower_bound,
                f_a_out=f_a_out,
                f_b_weight=f_b_weight,
                retained_key=retained_key,
                retained_decay=retained_decay,
                retained_length=retained_length,
                live_indices=live_indices,
                record_slots=record_slots,
                output_norm=output_norm,
            )
            return result
    value_splits = _kda_value_splits(batch)
    head_programs = num_heads
    if value_splits > 1:
        head_programs = (
            triton.cdiv(num_heads, _NUM_XCDS.value) * _NUM_XCDS.value * value_splits
        )
    norm_gate = norm_weight = norm_arrivals = output
    if output_norm is not None:
        norm_gate, norm_weight = output_norm.gate, output_norm.weight
        if value_splits > 1:
            norm_arrivals = _norm_arrivals(batch * num_heads, mixed_qkv.device)
    gluon_kda_fused_paged_verify_nostore_vmajor_gfx1250[(head_programs, batch)](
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
        VALUE_SPLITS=value_splits,
        PANEL=_kda_verify_panel_rows(value_splits),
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
        STAGED_RECORDS=_KDA_STAGED_RECORDS,
        STATE_POOL_PAGE_STRIDE=state_pool.stride(0),
        NUM_POOL_SLOTS=state_pool.shape[0],
        HAS_LOWER_BOUND=lower_bound is not None,
        LOWER_BOUND=0.0 if lower_bound is None else lower_bound,
        EARLY_GATE_ROWS=value_splits > 1,
        norm_gate=norm_gate,
        norm_weight=norm_weight,
        norm_arrivals=norm_arrivals,
        NORM_GATE_ROW_STRIDE=0 if output_norm is None else norm_gate.stride(0),
        norm_eps=0.0 if output_norm is None else float(output_norm.eps),
        OUTPUT_NORM=output_norm is not None,
        num_warps=8,
        # Split programs schedule for four waves per SIMD; whole-head
        # programs keep the default.
        waves_per_eu=4 if value_splits > 1 else 0,
        num_stages=2,
        debug=False,
        sanitize_overflow=False,
    )
    return result


__all__ = [
    "launch_gluon_kda_retained_verify_gfx1250",
]


def launch_gluon_kda_retained_verify_gfx1250(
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
):
    """Verify from prepared live history, convolving from the pre-convolution ring.

    With ``output_norm`` (a ``KdaOutputNorm``) the result is its gated RMSNorm
    of the attention output as ``[tokens, heads * head_dim]``, bit for bit
    ``apply_kda_output_norm`` of the plain result.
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
    return _launch_kda_verify_gfx1250(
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
    )
