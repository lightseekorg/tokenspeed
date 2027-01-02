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

"""One Kimi-K3 KDA layer's decode-verify front on gfx950, in one launch.

At a few verify rows (5-16: one or two requests of draft tokens), one launch
of one CTA a CU runs the work between two MoE layer tails:

* ``kpart`` CTAs ``[0, rows)``: the dual AttnRes block partials of one row,
  as ``linear_attnres_partials`` computes them.
* ``kproj`` CTAs ``[rows, CUs)``: the merged input projection, by the decode
  GEMV's MFMA chain. Phase-A tiles hold the columns the verify reads (q, k,
  v, then f_a, beta and the padding), spread over every CTA past the partials
  so that they land early; each is stored past the caches and then flagged.
  The CTAs that host no verify task then stream a tile of the output-gate
  columns, which only the next launch (the MoE tail's gated norm) reads. At
  twelve rows or more, those CTAs load the activation rows as whole cache
  lines and move them to the MFMA operand layout through LDS.
* ``kver``: the split verify window of one (request, head, value split), on
  the first tile CTAs. It issues its own loads (gate weights, records, state,
  ring rows) first, streams its phase-A tile, replays the accepted records,
  waits for the flags of the tiles that hold its columns and reads them past
  the caches. The launch may verify with fewer value splits than the split
  verify's plan, each over more value rows: the splits shape the launch, not
  the arithmetic. A head's splits run on the CTAs of one or two XCDs, so they
  share those loads through the XCD's L2.

The results equal the partials-GEMV launch followed by the split verify
launch bit for bit: every column runs the GEMV's MFMA chain with its K order,
the partials are that launch's own device function, and the verify follows
the split window's arithmetic in its order; only where loads issue changes.
"""

from __future__ import annotations

import bisect
import dataclasses
import functools

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.attention.kda import decode as dec
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import (
    gemv,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import (
    linear_attnres_partials_gfx950 as lap,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage

cdna4 = gl.amd.cdna4

# The model's shapes: hidden size, merged projection rows ([q|k|v|g|f_a|beta|pad] of 12 local heads of 128).
HIDDEN = 7168
HEAD_DIM = 128
# Verify rows a launch serves: the decode GEMV's MFMA tile (one M tile).
MIN_ROWS = 5
MAX_ROWS = gemv.MAX_M
# AttnRes blocks the partials take, as the partials launch bounds them.
_MAX_BLOCKS = 11
# CUs of one gfx950 XCD; workgroups go round-robin over the XCDs.
_CUS_PER_XCD = 32
# The verify CTAs issue their own loads before their phase-A tile: their tiles take this many fewer columns
# than an even split.
_VERIFY_TILE_SHORTFALL = 3
# Measured: rows from which the tile CTAs that host no verify task load the activation as whole cache lines
# (``_tile_sums``); below, the trip through LDS costs more than whole lines save.
_X_LINES_MIN_ROWS = gl.constexpr(12)
# Lanes of wave 0 that poll one column range's tiles (``_front_wait``).
_POLL_LANES = 12


def _launch_metadata(grid, kernel, args):
    """Proton metadata: the projection's weights, the partials' blocks and the verify's state."""
    rows, n, k, h, d = args["M"], args["N"], args["K"], args["H"], args["D"]
    weight_bytes = 2 * n * k
    blocks_bytes = 2 * args["num_blocks"] * rows * k
    # FP32 state rows of every (request, head), the gate weights and records of each head.
    verify_bytes = 4 * (rows // args["T"]) * h * d * d + 2 * h * d * d
    return {
        "name": f"{kernel.name} (rows={rows}, blocks={args['num_blocks']})",
        "flops": 2 * rows * n * k + 4 * rows * h * d * d,
        "bytes": weight_bytes + blocks_bytes + verify_bytes,
    }


# ---------------------------------------------------------------------------------------------------------------------
# Column spaces
# ---------------------------------------------------------------------------------------------------------------------


@gluon.jit
def _column(c, GATE_TILE: gl.constexpr, QKV: gl.constexpr, GATE: gl.constexpr):
    """In-proj column of index ``c``: of the verify's columns (q|k|v then f_a, beta and pad), or with ``GATE_TILE``
    of the output-gate columns."""
    if GATE_TILE:
        return QKV + c
    return gl.where(c < QKV, c, c + GATE)


@gluon.jit
def _phase_a_span(
    t, NV: gl.constexpr, AV: gl.constexpr, TILES: gl.constexpr, NEED: gl.constexpr
):
    """(first column, width) of phase-A tile ``t``: the first ``NV`` tiles (on verify CTAs) take ``AV`` columns, the
    others split the rest, the first ``REM`` of them one more."""
    R: gl.constexpr = NEED - NV * AV
    NN: gl.constexpr = TILES - NV
    AN: gl.constexpr = R // NN
    REM: gl.constexpr = R % NN
    q = gl.maximum(t - NV, 0)
    first = gl.where(t < NV, t * AV, NV * AV + q * AN + gl.minimum(q, REM))
    width = gl.where(t < NV, AV, AN + (q < REM).to(gl.int32))
    return first, width


@gluon.jit
def _phase_a_tile_of(
    c, NV: gl.constexpr, AV: gl.constexpr, TILES: gl.constexpr, NEED: gl.constexpr
):
    """The phase-A tile that holds verify column ``c`` (any layout)."""
    R: gl.constexpr = NEED - NV * AV
    NN: gl.constexpr = TILES - NV
    AN: gl.constexpr = R // NN
    REM: gl.constexpr = R % NN
    BIG: gl.constexpr = REM * (AN + 1)
    cp = gl.maximum(c - NV * AV, 0)
    other = gl.where(cp < BIG, cp // (AN + 1), REM + (cp - BIG) // AN)
    return gl.where(c < NV * AV, c // AV, NV + other)


@gluon.jit
def _gate_span(g, NG: gl.constexpr, GATE: gl.constexpr):
    """(first gate column, width) of gate tile ``g`` of ``NG``."""
    GN: gl.constexpr = GATE // NG
    GREM: gl.constexpr = GATE % NG
    return g * GN + gl.minimum(g, GREM), GN + (g < GREM).to(gl.int32)


# ---------------------------------------------------------------------------------------------------------------------
# Projection tiles: the decode GEMV's MFMA chain over any column set
# ---------------------------------------------------------------------------------------------------------------------


@gluon.jit
def _tile_sums(
    first,
    width,
    GATE_TILE: gl.constexpr,
    x_ptr,
    w_ptr,
    M,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K_: gl.constexpr,
    QKV: gl.constexpr,
    GATE: gl.constexpr,
    X_LINES: gl.constexpr,
):
    """gemv._mfma_tile_sums over columns ``_column(first + i)`` for ``i < width``: the same loads, MFMAs and wave sum
    in the same order, so every column's FP32 sum is bitwise the GEMV's. With ``X_LINES`` the activation rows load
    as whole cache lines (sixteen lanes a row) and move to the MFMA operand layout through LDS; otherwise they load
    straight in the operand layout, as the GEMV loads them, which touches half of each line a load.
    """
    KS: gl.constexpr = gl.num_warps()
    VEC: gl.constexpr = 8
    KITER: gl.constexpr = KS * BLOCK_K_
    ITERS: gl.constexpr = (K + KITER - 1) // KITER
    mfma: gl.constexpr = gemv._mfma_layout(KS)
    a_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    b_l: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    WL: gl.constexpr = gemv._mfma_weight_layout(BLOCK_K_, KS, VEC)
    s = gl.arange(0, KS, gl.SliceLayout(1, gl.SliceLayout(2, WL)))
    kk = gl.arange(0, BLOCK_K_, gl.SliceLayout(0, gl.SliceLayout(2, WL)))
    rn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, gl.SliceLayout(1, WL)))
    row_ok = rn < width
    wrow = _column(first + gl.minimum(rn, width - 1), GATE_TILE, QKV, GATE)
    k = s[:, None, None] * BLOCK_K_ + kk[None, :, None]
    w_offs = k + wrow[None, None, :] * K
    w_mask = row_ok[None, None, :] & (k < K)
    w = gemv._mfma_load_iter(w_ptr, w_offs, w_mask, k, 0, K, KITER)
    if X_LINES:
        XL: gl.constexpr = gl.BlockedLayout(
            [1, 1, VEC], [1, 4, 16], [KS, 1, 1], [2, 1, 0]
        )
    else:
        XL: gl.constexpr = a_l
    a_s = gl.arange(0, KS, gl.SliceLayout(1, gl.SliceLayout(2, XL)))
    a_m = gl.arange(0, BLOCK_M, gl.SliceLayout(0, gl.SliceLayout(2, XL)))
    a_k = gl.arange(0, BLOCK_K_, gl.SliceLayout(0, gl.SliceLayout(1, XL)))
    ak = a_s[:, None, None] * BLOCK_K_ + a_k[None, None, :]
    a_offs = a_m[None, :, None] * K + ak
    a_mask = (a_m < M)[None, :, None] & (ak < K)
    a = cdna4.buffer_load(x_ptr, a_offs, mask=a_mask)
    acc = gl.zeros((KS, BLOCK_M, BLOCK_N), gl.float32, mfma)
    for it in gl.static_range(ITERS):
        if it + 1 < ITERS:
            next_w = gemv._mfma_load_iter(w_ptr, w_offs, w_mask, k, it + 1, K, KITER)
            next_a = cdna4.buffer_load(
                x_ptr,
                a_offs + (it + 1) * KITER,
                mask=a_mask & (ak + (it + 1) * KITER < K),
            )
        b = gl.convert_layout(w, b_l)
        acc = cdna4.mfma(gl.convert_layout(a, a_l), b, acc)
        if it + 1 < ITERS:
            w = next_w
            a = next_a
    return gl.sum(acc, axis=0)


@gluon.jit
def _store_tile(
    out,
    first,
    width,
    GATE_TILE: gl.constexpr,
    proj,
    M,
    N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    QKV: gl.constexpr,
    GATE: gl.constexpr,
    CACHE: gl.constexpr,
):
    out_l: gl.constexpr = gl.SliceLayout(0, gemv._mfma_layout(gl.num_warps()))
    o_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, out_l))
    o_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, out_l))
    col = _column(first + gl.minimum(o_n, width - 1), GATE_TILE, QKV, GATE)
    cdna4.buffer_store(
        out.to(proj.dtype.element_ty),
        proj,
        o_m[:, None] * N + col[None, :],
        mask=(o_m < M)[:, None] & (o_n < width)[None, :],
        cache=CACHE,
    )


@gluon.jit
def _count(steps):
    """This CTA's launch count, loaded past the caches without a wait."""
    one = gl.arange(0, 1, gl.BlockedLayout([1], [64], [gl.num_warps()], [0]))
    return cdna4.buffer_load(steps, gl.program_id(0) + one, cache=".cv")


@gluon.jit
def _mailbox(mb0, count):
    """``mb0`` with this launch's tag, built where the tag is first needed."""
    step = gl.max(count, axis=0).to(gl.uint32)
    return mailbox.Mailbox(mb0.scratch, mailbox.count_tag(step), mb0.plan, mb0.trace)


@gluon.jit
def _phase_a(
    mb0,
    count,
    t,
    x,
    w,
    proj,
    M,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K_: gl.constexpr,
    QKV: gl.constexpr,
    GATE: gl.constexpr,
    NV: gl.constexpr,
    AV: gl.constexpr,
    TILES: gl.constexpr,
    NEED: gl.constexpr,
    X_LINES: gl.constexpr,
):
    """Phase-A tile ``t``: stored write-through, then its flag."""
    mb0.stamp("kproj", trace.START)
    first, width = _phase_a_span(t, NV, AV, TILES, NEED)
    out = _tile_sums(
        first, width, False, x, w, M, K, 16, BLOCK_N, BLOCK_K_, QKV, GATE, X_LINES
    )
    mb0.stamp("kproj", trace.COMPUTED)
    _store_tile(out, first, width, False, proj, M, N, 16, BLOCK_N, QKV, GATE, ".wt")
    mb = _mailbox(mb0, count)
    mb.raise_flag("kpflag", t)
    mb.stamp("kproj", trace.END)


@gluon.jit
def _gate_tile(
    mb0,
    g,
    x,
    w,
    proj,
    M,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K_: gl.constexpr,
    QKV: gl.constexpr,
    GATE: gl.constexpr,
    NG: gl.constexpr,
    X_LINES: gl.constexpr,
):
    mb0.stamp("kgate", trace.START)
    first, width = _gate_span(g, NG, GATE)
    out = _tile_sums(
        first, width, True, x, w, M, K, 16, BLOCK_N, BLOCK_K_, QKV, GATE, X_LINES
    )
    _store_tile(out, first, width, True, proj, M, N, 16, BLOCK_N, QKV, GATE, "")
    mb0.stamp("kgate", trace.END)


# ---------------------------------------------------------------------------------------------------------------------
# The verify: the split verify window's arithmetic, its loads split around the in-launch projection
# ---------------------------------------------------------------------------------------------------------------------


@gluon.jit
def _front_wait(
    mb0,
    count,
    head,
    split,
    H: gl.constexpr,
    D: gl.constexpr,
    VS: gl.constexpr,
    NV: gl.constexpr,
    AV: gl.constexpr,
    TILES: gl.constexpr,
    NEED: gl.constexpr,
):
    """Wait for the phase-A tiles of head ``head``'s q and k columns, split ``split``'s v columns, f_a and the head's
    beta: wave 0 polls, ``LPS`` lanes a column range, each lane one tile (clamped to the range's last).
    """
    mb = _mailbox(mb0, count)
    NW: gl.constexpr = gl.num_warps()
    lanes = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    lane = lanes % 64
    LPS: gl.constexpr = 12
    seg = gl.minimum(lane // LPS, 4)
    j = lane % LPS
    RPS: gl.constexpr = D // VS
    start = gl.where(
        seg == 0,
        head * D,
        gl.where(
            seg == 1,
            H * D + head * D,
            gl.where(
                seg == 2,
                2 * H * D + head * D + split * RPS,
                gl.where(seg == 3, 3 * H * D, 3 * H * D + D + head),
            ),
        ),
    )
    count_cols = gl.where(seg == 2, RPS, gl.where(seg == 4, 1, D))
    first = _phase_a_tile_of(start, NV, AV, TILES, NEED)
    last = _phase_a_tile_of(start + count_cols - 1, NV, AV, TILES, NEED)
    index = gl.minimum(first + j, last)
    mb.poll_waves("kpflag", index, (lanes < 64).to(gl.int32))
    gl.barrier()
    mb.stamp("kver", trace.READY)


@gluon.jit
def _tap_ring(
    qkv_ring_rows,
    tokens,
    channels,
    tap: gl.constexpr,
    qkv_ring_head,
    QKV_RING_ROW_STRIDE: gl.constexpr,
    RING: gl.constexpr,
):
    """Tap ``tap``'s rows before the window, from the slot's ring rows (others masked)."""
    source = tokens[:, None] + (tap - 3) + channels * 0
    ring_row = qkv_ring_head + source
    ring_row = gl.where(ring_row < 0, ring_row + RING, ring_row)
    return gl.load(
        qkv_ring_rows + ring_row * QKV_RING_ROW_STRIDE + channels, mask=source < 0
    )


@gluon.jit
def _tap_window(
    mixed_rows,
    ringed,
    tokens,
    channels,
    tap: gl.constexpr,
    last_row,
    MIXED_ROW_STRIDE,
    CACHE: gl.constexpr,
):
    """Tap ``tap``: rows in the window from the projection past the caches, the others ``ringed``."""
    source = tokens[:, None] + (tap - 3) + channels * 0
    projected = cdna4.buffer_load(
        mixed_rows,
        (gl.maximum(gl.minimum(source, last_row), 0) * MIXED_ROW_STRIDE + channels).to(
            gl.int32
        ),
        mask=source >= 0,
        cache=CACHE,
    )
    if tap == 3:
        return projected
    return gl.where(source >= 0, projected, ringed)


@gluon.jit
def _verify_window(
    head_program_idx,
    sequence_idx,
    vt,
    vi,
    H: gl.constexpr,
    D: gl.constexpr,
    TOKENS_PER_SEQUENCE: gl.constexpr,
    TOKEN_WIDTH: gl.constexpr,
    VALUE_SPLITS: gl.constexpr,
    CONV_WEIGHT_ROW_STRIDE: gl.constexpr,
    CONV_WEIGHT_COL_STRIDE: gl.constexpr,
    QKV_RING_ROW_STRIDE: gl.constexpr,
    CAPACITY: gl.constexpr,
    STAGED_RECORDS: gl.constexpr,
    HAS_LOWER_BOUND: gl.constexpr,
    WARPS: gl.constexpr,
    mb0,
    count,
    tile,
    x,
    w,
    proj,
    M,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NV: gl.constexpr,
    AV: gl.constexpr,
    TILES: gl.constexpr,
    BLOCK_N_A: gl.constexpr,
):
    """The split verify window (``decode._kda_retained_verify_window``: token loop, panel lanes, no output norm) of
    value rows ``head_program_idx``, in its arithmetic order. It issues its own loads first, then streams phase-A
    tile ``tile``, replays the accepted records, waits for the tiles of its projection columns and reads them past
    the caches."""
    (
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
        a_log,
        dt_bias,
    ) = vt
    (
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
        MIXED_ROW_STRIDE,
        QKV_RING_SLOT_STRIDE,
        QKV_RING_HEAD_STRIDE,
        F_A_ROW_STRIDE,
        BETA_ROW_STRIDE,
        STATE_POOL_PAGE_STRIDE,
        NUM_POOL_SLOTS,
        LOWER_BOUND,
    ) = vi
    gl.static_assert(D == 128)
    gl.static_assert(TOKEN_WIDTH <= 8)
    gl.static_assert(TOKENS_PER_SEQUENCE <= TOKEN_WIDTH)
    ROWS: gl.constexpr = D // VALUE_SPLITS
    RECORDS: gl.constexpr = CAPACITY - TOKENS_PER_SEQUENCE
    STAGED: gl.constexpr = STAGED_RECORDS
    gl.static_assert(STAGED >= RECORDS)
    RING: gl.constexpr = TOKENS_PER_SEQUENCE + 3
    RECORD_PREFETCH: gl.constexpr = 3
    head_idx = head_program_idx // VALUE_SPLITS
    split_idx = head_program_idx % VALUE_SPLITS

    state_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [WARPS, 1], [1, 0])
    qk_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [WARPS, 1], [1, 0])
    key_layout: gl.constexpr = gl.SliceLayout(0, state_layout)
    value_layout: gl.constexpr = gl.SliceLayout(1, state_layout)
    key_offsets = gl.arange(0, D, layout=key_layout)
    value_channels = split_idx * ROWS + gl.arange(0, ROWS, layout=value_layout)
    flat1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    flat2: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])

    qk_rows = gl.arange(0, 2 * TOKEN_WIDTH, layout=gl.SliceLayout(1, qk_layout))
    qk_part = qk_rows // TOKEN_WIDTH
    qk_token = qk_rows % TOKEN_WIDTH
    qk_columns = gl.arange(0, D, layout=gl.SliceLayout(0, qk_layout))
    qk_channels = (qk_part * (H * D) + head_idx * D)[:, None] + qk_columns[None, :]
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

    qk_w0, qk_w1, qk_w2, qk_w3 = dec._kda_conv_weight_taps(
        conv_weights,
        head_idx * D,
        H * D,
        2 * TOKEN_WIDTH,
        D,
        TOKEN_WIDTH,
        CONV_WEIGHT_ROW_STRIDE,
        CONV_WEIGHT_COL_STRIDE,
        8,
        16,
        WARPS,
        qk_layout,
    )
    v_w0, v_w1, v_w2, v_w3 = dec._kda_conv_weight_taps(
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
    gl.amd.hint.sched_barrier()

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
    # The taps' rows before the window come from the ring, which no in-launch stage writes: load them now.
    qk_ring = ()
    v_ring = ()
    for tap in gl.static_range(3):
        qk_ring += (
            _tap_ring(
                qkv_ring_rows,
                qk_token,
                qk_channels,
                tap,
                qkv_ring_head,
                QKV_RING_ROW_STRIDE,
                RING,
            ),
        )
        v_ring += (
            _tap_ring(
                qkv_ring_rows,
                v_tokens,
                v_channels,
                tap,
                qkv_ring_head,
                QKV_RING_ROW_STRIDE,
                RING,
            ),
        )
    # Tap 3 reads the window only; its ring operand is unused.
    qk_ring += (qk_ring[0],)
    v_ring += (v_ring[0],)
    gl.amd.hint.sched_barrier()

    QKV: gl.constexpr = 3 * H * D
    GATE: gl.constexpr = H * D
    NEED: gl.constexpr = N - GATE
    _phase_a(
        mb0,
        count,
        tile,
        x,
        w,
        proj,
        M,
        N,
        K,
        BLOCK_N_A,
        BLOCK_K,
        QKV,
        GATE,
        NV,
        AV,
        TILES,
        NEED,
        # Measured: on a verify CTA the activation's trip through LDS costs more than whole lines save.
        False,
    )

    valid = (
        valid_head
        & (token_count >= 0)
        & (token_count <= TOKENS_PER_SEQUENCE)
        & (start + token_count <= CAPACITY)
    )
    gl.device_assert(valid | ~valid_read, "invalid retained history bounds")
    live = valid_read & valid
    tokens_stored = gl.where(valid_read & ~valid, 0, token_count)
    start = gl.where(live, start, 0)

    # The accepted records replay while the projection's other tiles land.
    gl.barrier()
    record_k = gl.allocate_shared_memory(gl.float32, [STAGED, D], flat1)
    record_k.reinterpret(gl.float32, [STAGED, D], flat2).store(staged_k)
    record_d = gl.allocate_shared_memory(gl.float32, [STAGED, D], flat1)
    record_d.reinterpret(gl.float32, [STAGED, D], flat2).store(staged_d)
    record_u = gl.allocate_shared_memory(gl.float32, [STAGED, ROWS], flat1)
    record_u.reinterpret(gl.float32, [STAGED, ROWS], flat2).store(staged_u)
    gl.barrier()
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

    _front_wait(
        mb0,
        count,
        head_program_idx // VALUE_SPLITS,
        head_program_idx % VALUE_SPLITS,
        H,
        D,
        VALUE_SPLITS,
        NV,
        AV,
        TILES,
        NEED,
    )

    qk_taps = ()
    v_taps = ()
    for tap in gl.static_range(4):
        qk_taps += (
            _tap_window(
                mixed_rows,
                qk_ring[tap],
                qk_token,
                qk_channels,
                tap,
                last_row,
                MIXED_ROW_STRIDE,
                ".cv",
            ),
        )
        v_taps += (
            _tap_window(
                mixed_rows,
                v_ring[tap],
                v_tokens,
                v_channels,
                tap,
                last_row,
                MIXED_ROW_STRIDE,
                ".cv",
            ),
        )
    lhs_tokens = gl.arange(0, 16, layout=gl.SliceLayout(1, gate_lhs))
    lhs_k = gl.arange(0, D, layout=gl.SliceLayout(0, gate_lhs))
    f_a_tile = cdna4.buffer_load(
        f_a_out + token_base * F_A_ROW_STRIDE,
        (
            gl.minimum(lhs_tokens, last_row)[:, None] * F_A_ROW_STRIDE + lhs_k[None, :]
        ).to(gl.int32),
        cache=".cv",
    )
    beta_layout: gl.constexpr = gl.BlockedLayout([1], [64], [WARPS], [0])
    beta_tokens = gl.arange(0, TOKEN_WIDTH, layout=beta_layout)
    beta_window = cdna4.buffer_load(
        beta_logits + token_base * BETA_ROW_STRIDE + head_idx,
        (gl.minimum(beta_tokens, last_row) * BETA_ROW_STRIDE).to(gl.int32),
        cache=".cv",
    )
    gl.amd.hint.sched_barrier()

    output_rows = output + (token_base * H + head_idx) * D
    qk_value = dec._kda_conv_step(
        qk_taps[0].to(gl.float32),
        qk_taps[1].to(gl.float32),
        qk_taps[2].to(gl.float32),
        qk_taps[3].to(gl.float32),
        qk_w0,
        qk_w1,
        qk_w2,
        qk_w3,
    )
    qk_value = qk_value.to(mixed_qkv.dtype.element_ty).to(gl.float32)
    inverse_norm = gl.rsqrt(gl.sum(qk_value * qk_value, axis=1) + 1e-6)
    qk_value *= gl.where(qk_part == 0, inverse_norm * (D**-0.5), inverse_norm)[:, None]
    v_value = dec._kda_conv_step(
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
        beta_value = gl.sum(
            gl.where(beta_tokens == token_offset, beta_window.to(gl.float32), 0.0),
            axis=0,
        )
        betas += (1.0 / (1.0 + gl.exp(-beta_value)),)
    qk_smem = gl.allocate_shared_memory(gl.float32, [2 * TOKEN_WIDTH, D], flat1)
    qk_smem.reinterpret(gl.float32, [2 * TOKEN_WIDTH, D], flat2).store(qk_value)
    v_smem = gl.allocate_shared_memory(gl.float32, [TOKEN_WIDTH, ROWS], flat1)
    v_smem.reinterpret(gl.float32, [TOKEN_WIDTH, ROWS], flat2).store(v_value)
    gate_smem = gl.allocate_shared_memory(gl.float32, [16, D], flat2)
    gate_smem.store(projected)
    gl.barrier()
    decay_tile = dec._kda_decay(
        gate_smem.slice(0, TOKEN_WIDTH, dim=0).load(decay_layout),
        gate_bias,
        a_value,
        HAS_LOWER_BOUND,
        LOWER_BOUND,
    )
    decay_smem = gl.allocate_shared_memory(gl.float32, [TOKEN_WIDTH, D], flat1)
    decay_smem.reinterpret(gl.float32, [TOKEN_WIDTH, D], flat2).store(decay_tile)
    gl.barrier()
    mb0.stamp("kver", trace.COMPUTED)

    outputs = ()
    deltas = ()
    for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
        q_value = qk_smem.index(token_offset).load(key_layout)
        k_value = qk_smem.index(TOKEN_WIDTH + token_offset).load(key_layout)
        decay = decay_smem.index(token_offset).load(key_layout)
        value = v_smem.index(token_offset).load(value_layout)
        running *= decay[None, :]
        running, token_out, delta = dec._kda_recurrent_step(
            running,
            k_value,
            q_value,
            value,
            betas[token_offset],
            gl.sum(k_value * q_value, axis=0),
        )
        outputs += (token_out,)
        deltas += (delta,)

    for token_offset in gl.static_range(TOKENS_PER_SEQUENCE):
        gl.store(
            u_records
            + (start + token_offset) * u_pos_stride
            + value_channels.to(gl.int64) * u_channel_stride,
            deltas[token_offset],
            mask=live & (token_offset < token_count),
        )
        gl.store(
            output_rows + token_offset * (H * D) + value_channels,
            gl.where(live, outputs[token_offset], 0.0).to(output.dtype.element_ty),
            mask=token_offset < tokens_stored,
        )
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


# ---------------------------------------------------------------------------------------------------------------------
# The launch
# ---------------------------------------------------------------------------------------------------------------------


@gluon.jit
def _xcd_head_program(slot, PROGRAMS: gl.constexpr, XCDS: gl.constexpr):
    """The (head, value split) program of verify slot ``slot``. Consecutive CTAs land on consecutive XCDs, so with
    ``XCDS`` the programs of one head take slots of one or two XCDs and share their loads of the head's gate weights,
    records and conv weights through that XCD's L2 (``XCDS`` 0: in order)."""
    program = slot
    if XCDS > 0:
        program = (slot % XCDS) * (PROGRAMS // XCDS) + slot // XCDS
    return program


@gluon.jit(launch_metadata=_launch_metadata, do_not_specialize=["num_blocks"])
def gluon_kimi_k3_kda_front_gfx950(
    scratch,
    steps,
    trace_buf,
    x,
    w,
    proj,
    blocks,
    score_a,
    score_b,
    max_a,
    sum_a,
    acc_a,
    max_b,
    sum_b,
    acc_b,
    num_blocks,
    block_stride,
    eps,
    vt,
    vi,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_K: gl.constexpr,
    H: gl.constexpr,
    D: gl.constexpr,
    T: gl.constexpr,
    TW: gl.constexpr,
    VS: gl.constexpr,
    CONV_ROW: gl.constexpr,
    CONV_COL: gl.constexpr,
    RING_ROW: gl.constexpr,
    CAPACITY: gl.constexpr,
    STAGED: gl.constexpr,
    HAS_LB: gl.constexpr,
    PLAN: gl.constexpr,
    NV: gl.constexpr,
    AV: gl.constexpr,
    TILES: gl.constexpr,
    NG: gl.constexpr,
    BLOCK_N_A: gl.constexpr,
    BLOCK_N_G: gl.constexpr,
    XCDS: gl.constexpr,
):
    """One KDA layer's decode-verify front (see the module docstring); ``vt``/``vi`` are the split verify window's
    tensors and scalars (``_verify_operands``)."""
    QKV: gl.constexpr = 3 * H * D
    GATE: gl.constexpr = H * D
    NEED: gl.constexpr = N - GATE
    X_LINES: gl.constexpr = M >= _X_LINES_MIN_ROWS
    count = _count(steps)
    table = trace.allocate(trace_buf)
    mb0 = mailbox.Mailbox(scratch, gl.full((), 0, gl.uint32), PLAN, table)
    task, active = schedule.stage_task(PLAN, "kpart")
    if active:
        mb0.stamp("kpart", trace.START)
        lap._dual_partial_triton_order(
            task,
            blocks,
            score_a,
            score_b,
            max_a,
            sum_a,
            acc_a,
            max_b,
            sum_b,
            acc_b,
            num_blocks,
            block_stride,
            K,
            eps,
        )
        mb0.stamp("kpart", trace.END)
    tile, has_tile = schedule.stage_task(PLAN, "kproj")
    task, active = schedule.stage_task(PLAN, "kver")
    if active:
        mb0.stamp("kver", trace.START)
        head_program = _xcd_head_program(task % (H * VS), H * VS, XCDS)
        _verify_window(
            head_program,
            task // (H * VS),
            vt,
            vi,
            H,
            D,
            T,
            TW,
            VS,
            CONV_ROW,
            CONV_COL,
            RING_ROW,
            CAPACITY,
            STAGED,
            HAS_LB,
            gl.num_warps(),
            mb0,
            count,
            tile,
            x,
            w,
            proj,
            M,
            N,
            K,
            BLOCK_K,
            NV,
            AV,
            TILES,
            BLOCK_N_A,
        )
        mb0.stamp("kver", trace.END)
    elif has_tile:
        _phase_a(
            mb0,
            count,
            tile,
            x,
            w,
            proj,
            M,
            N,
            K,
            BLOCK_N_A,
            BLOCK_K,
            QKV,
            GATE,
            NV,
            AV,
            TILES,
            NEED,
            X_LINES,
        )
        g, has_gate = schedule.stage_task(PLAN, "kgate")
        if has_gate:
            _gate_tile(
                mb0, g, x, w, proj, M, N, K, BLOCK_N_G, BLOCK_K, QKV, GATE, NG, X_LINES
            )
    gl.barrier()
    # The next launch's count, for every CTA (its tags never repeat a pair of this launch).
    one = gl.arange(0, 1, gl.BlockedLayout([1], [64], [gl.num_warps()], [0]))
    nxt = mailbox.next_count(gl.max(count, axis=0).to(gl.uint32)).to(gl.int32)
    cdna4.buffer_store(
        gl.full([1], 0, gl.int32, one.type.layout) + nxt,
        steps,
        gl.program_id(0) + one,
        cache=".wt",
    )
    trace.flush(table, trace_buf)


# ---------------------------------------------------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------------------------------------------------


@functools.cache
def _plan(rows: int, verify_tasks: int, cus: int) -> Plan:
    """Partials on CTAs [0, rows), phase-A tiles on [rows, cus), verify tasks on the first tile CTAs, gate tiles on
    the other tile CTAs."""
    tiles = cus - rows
    return Plan(
        grid=cus,
        stages=(
            Stage("kpart", rows, 0),
            Stage("kproj", tiles, rows, writes=("kpflag",)),
            Stage("kver", verify_tasks, rows, reads=("kpflag",)),
            Stage("kgate", cus - rows - verify_tasks, rows + verify_tasks),
        ),
        regions=(("kpflag", tiles),),
        rows=1,
        chain=1,
    )


def _phase_a_spans(
    verify_tiles: int, verify_width: int, tiles: int, need: int
) -> list[tuple[int, int]]:
    """``_phase_a_span`` of every tile: (first column, columns)."""
    rest = need - verify_tiles * verify_width
    width, wider = divmod(rest, tiles - verify_tiles)
    spans = [(t * verify_width, verify_width) for t in range(verify_tiles)]
    for q in range(tiles - verify_tiles):
        spans.append(
            (
                verify_tiles * verify_width + q * width + min(q, wider),
                width + (q < wider),
            )
        )
    return spans


def _most_tiles_polled(
    spans: list[tuple[int, int]], heads: int, dim: int, splits: int
) -> int:
    """The most tiles that one column range a verify task polls spans (``_front_wait``)."""
    firsts = [first for first, _ in spans]

    def tiles_of(first: int, count: int) -> int:
        return (
            bisect.bisect_right(firsts, first + count - 1)
            - bisect.bisect_right(firsts, first)
            + 1
        )

    width = heads * dim
    ranges = [(part * width + h * dim, dim) for part in range(2) for h in range(heads)]
    ranges += [
        (2 * width + h * dim + s * (dim // splits), dim // splits)
        for h in range(heads)
        for s in range(splits)
    ]
    ranges += [(3 * width, dim)] + [(3 * width + dim + h, 1) for h in range(heads)]
    return max(tiles_of(first, count) for first, count in ranges)


@dataclasses.dataclass(frozen=True)
class KdaFrontWorkspace:
    """A rank's buffers that every layer's launch shares, kept across launches: the mailbox pairs and each CTA's
    launch count (the tag of its pairs). Allocate them once, zeroed (``kda_front_workspace_sizes``).
    """

    scratch: torch.Tensor
    steps: torch.Tensor


def kda_front_workspace_sizes(device: torch.device) -> tuple[int, int]:
    """(int64 scratch pairs, int32 launch counts) of a ``KdaFrontWorkspace`` on ``device``."""
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    # The fewest rows leave the most tiles, so the largest flag region.
    return _plan(MIN_ROWS, 1, cus).scratch_pairs, cus


@dataclasses.dataclass(frozen=True)
class _Layout:
    """A launch's tiling of ``rows`` verify rows of ``batch`` requests."""

    plan: Plan
    value_splits: int
    staged_records: int
    block_k: int
    verify_tiles: int
    verify_width: int
    tiles: int
    gate_tiles: int
    block_n_a: int
    block_n_g: int
    xcds: int


@functools.cache
def _layout(
    rows: int,
    batch: int,
    draft_token_num: int,
    num_heads: int,
    head_dim: int,
    hidden: int,
    projection_rows: int,
    capacity: int,
    lower_bound: float | None,
    ring_matches_projection: bool,
    cus: int,
) -> _Layout | None:
    """The launch's tiling, or None when one launch cannot reproduce the two launches it replaces.

    Each bound says whether it is a correctness requirement or a measured limit."""
    if (
        # Correctness: one MFMA tile holds 16 rows. At 1-4 rows the partials launch projects with its FMA and
        # four-row kernels, whose sums the GEMV's MFMA chain does not reproduce bit for bit.
        not MIN_ROWS <= rows <= MAX_ROWS
        # Correctness: the rows are the requests' verify windows.
        or rows != batch * draft_token_num
        # Correctness: the projection's K loop and the verify's head tiles are written for these sizes.
        or head_dim != HEAD_DIM
        or hidden != HIDDEN
        # Correctness: the projection holds q|k|v, the output gate, f_a and beta.
        or projection_rows < 4 * num_heads * head_dim + head_dim + num_heads
    ):
        return None
    _, _, _, block_k, _, num_warps = gemv._config(rows, projection_rows, hidden, cus)
    # Correctness: a column's sum order depends on the GEMV's waves; the launch runs four.
    if num_warps != 4:
        return None
    verify = dec._verify_plan(
        batch,
        rows,
        draft_token_num,
        False,
        num_heads,
        capacity,
        cus,
        lower_bound,
        ring_matches_projection,
    )
    # Correctness: the launch reproduces the split verify window, at four waves.
    if verify.kernel != "split" or verify.warps != 4:
        return None
    # Not a bound: the value splits shape the split window's launch, not its arithmetic (every value row reduces in
    # the same lane order at any split). Where the plan's splits do not tile the launch (``_split_layout``), fewer
    # splits, each verifying more value rows, may.
    value_splits = verify.value_splits
    while value_splits >= 1:
        layout = _split_layout(
            rows,
            batch,
            value_splits,
            verify.staged_records,
            block_k,
            num_heads,
            head_dim,
            projection_rows,
            cus,
        )
        if layout is not None:
            return layout
        value_splits //= 2
    return None


def _split_layout(
    rows: int,
    batch: int,
    value_splits: int,
    staged_records: int,
    block_k: int,
    num_heads: int,
    head_dim: int,
    projection_rows: int,
    cus: int,
) -> _Layout | None:
    """``_layout`` at ``value_splits`` verify tasks a request head, or None where those do not tile the launch."""
    programs = num_heads * value_splits
    verify_tasks = batch * programs
    tiles = cus - rows
    need = projection_rows - num_heads * head_dim
    verify_width = max(1, need // tiles - _VERIFY_TILE_SHORTFALL)
    # Correctness: every verify task streams a projection tile of its own, and the other tiles take the rest.
    if verify_tasks >= tiles or verify_tasks * verify_width >= need:
        return None
    spans = _phase_a_spans(verify_tasks, verify_width, tiles, need)
    widest = max(w for _, w in spans)
    gate_tiles = cus - rows - verify_tasks
    gate_width = triton.cdiv(num_heads * head_dim, gate_tiles)
    if (
        # Measured: past half the tile CTAs, the verify tasks leave the CTAs that host none too many columns, and
        # fewer value splits run faster.
        2 * verify_tasks > tiles
        # Measured: the decode GEMV's widest MFMA tile (``gemv._MFMA_MAX_BLOCK_N``); wider tiles spill.
        or max(widest, gate_width) > gemv._MFMA_MAX_BLOCK_N
        # Correctness: a verify task's wait has one lane a tile of each column range.
        or _most_tiles_polled(spans, num_heads, head_dim, value_splits) > _POLL_LANES
    ):
        return None
    # Not a bound (measured): a head's verify programs share an XCD's L2 where the programs and the rows split
    # evenly over the XCDs; otherwise the slots stay in launch order.
    xcds = cus // _CUS_PER_XCD
    xcds = xcds if xcds > 1 and programs % xcds == 0 and rows % xcds == 0 else 0
    return _Layout(
        plan=_plan(rows, verify_tasks, cus),
        value_splits=value_splits,
        staged_records=staged_records,
        block_k=block_k,
        verify_tiles=verify_tasks,
        verify_width=verify_width,
        tiles=tiles,
        gate_tiles=gate_tiles,
        block_n_a=max(16, triton.next_power_of_2(widest)),
        block_n_g=max(16, triton.next_power_of_2(gate_width)),
        xcds=xcds,
    )


def kda_front_supported(
    *,
    rows: int,
    batch: int,
    draft_token_num: int,
    num_heads: int,
    head_dim: int,
    hidden: int,
    projection_rows: int,
    capacity: int,
    lower_bound: float | None,
    ring_matches_projection: bool,
    compute_units: int,
) -> bool:
    """Whether one launch serves this step: the rows the GEMV's MFMA tile takes, the split verify's plan and the
    model's shapes, on a GPU of ``compute_units`` CUs."""
    return (
        _layout(
            rows,
            batch,
            draft_token_num,
            num_heads,
            head_dim,
            hidden,
            projection_rows,
            capacity,
            lower_bound,
            ring_matches_projection,
            compute_units,
        )
        is not None
    )


def launch_gluon_kimi_k3_kda_front_gfx950(
    *,
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    projection: torch.Tensor,
    blocks: torch.Tensor,
    score_weight_a: torch.Tensor,
    score_weight_b: torch.Tensor,
    scratch_a: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    scratch_b: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    eps: float,
    qkv_ring: torch.Tensor,
    qkv_ring_heads: torch.Tensor,
    conv_weights: torch.Tensor,
    f_b_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_pool: torch.Tensor,
    read_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    correction: torch.Tensor,
    retained_key: torch.Tensor,
    retained_decay: torch.Tensor,
    retained_length: torch.Tensor,
    live_indices: torch.Tensor,
    record_slots: torch.Tensor,
    num_heads: int,
    head_dim: int,
    draft_token_num: int,
    lower_bound: float | None,
    workspace: KdaFrontWorkspace,
    trace_buffer: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project ``hidden_states`` into ``projection``, write the AttnRes partials, and verify.

    The results equal ``launch_gluon_linear_attnres_partials_gfx950`` into ``projection`` followed by
    ``launch_gluon_kda_retained_verify_gfx950`` over its q|k|v, f_a and beta columns, bit for bit.

    Args:
        hidden_states: The layer's normed input, BF16 [rows, hidden].
        weight: The merged input projection, BF16 [projection rows, hidden]: q|k|v|g|f_a|beta|padding.
        projection: Receives the projection, contiguous BF16 [rows, projection rows], as the partials launch's
            output; the g columns are for the next launch.
        blocks, score_weight_a, score_weight_b, scratch_a, scratch_b, eps: The AttnRes partials' operands, as
            ``launch_gluon_linear_attnres_partials_gfx950`` takes them.
        qkv_ring ... record_slots, num_heads, head_dim, draft_token_num, lower_bound: The retained verify's
            operands, as ``launch_gluon_kda_retained_verify_gfx950`` takes them (no raw gate, no output norm).
        workspace: This rank's ``KdaFrontWorkspace``.
        trace_buffer: Optional monokernel trace stamps (``monokernel.trace``).

    Returns:
        The verify's core output, [1, rows, num_heads, head_dim] in the projection's dtype.
    """
    rows = hidden_states.shape[0]
    batch = read_indices.shape[0]
    proj_local = num_heads * head_dim
    # Correctness: the projection tiles store each row at the projection width,
    # so the verify can read the rows back only from a contiguous projection.
    if projection.shape != (rows, weight.shape[0]) or not projection.is_contiguous():
        raise ValueError("projection must be contiguous [rows, projection rows]")
    mixed_qkv = projection[:, : 3 * proj_local]
    f_a_out = projection[:, 4 * proj_local : 4 * proj_local + head_dim]
    beta_logits = projection[
        :, 4 * proj_local + head_dim : 4 * proj_local + head_dim + num_heads
    ]
    dec.validate_kda_retained_verify(
        mixed_qkv,
        qkv_ring,
        qkv_ring_heads,
        conv_weights,
        None,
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
    if (
        conv_weights.shape != (3 * proj_local, 4)
        or qkv_ring.ndim != 3
        or qkv_ring.shape[1:] != (draft_token_num + 3, 3 * proj_local)
        or qkv_ring.stride(2) != 1
        or state_pool.stride()[1:] != (head_dim * head_dim, head_dim, 1)
    ):
        raise ValueError(
            "the verify needs four-tap convolution, a window + 3 row ring and V-major state"
        )
    for tensor, shape in (
        (hidden_states, (rows, HIDDEN)),
        (weight, (weight.shape[0], HIDDEN)),
        (score_weight_a, (HIDDEN,)),
        (score_weight_b, (HIDDEN,)),
    ):
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != torch.bfloat16
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"expected contiguous BF16 {shape}")
    if (
        blocks.ndim != 3
        or not 1 <= blocks.shape[0] <= _MAX_BLOCKS
        or tuple(blocks.shape[1:]) != (rows, HIDDEN)
        or blocks.dtype != torch.bfloat16
        or not blocks.is_contiguous()
    ):
        raise ValueError(
            f"residual blocks must be contiguous BF16 [1-{_MAX_BLOCKS}, rows, hidden]"
        )
    for scratch in (scratch_a, scratch_b):
        if len(scratch) != 3 or any(
            tuple(tensor.shape) != shape
            or tensor.dtype != torch.float32
            or not tensor.is_contiguous()
            for tensor, shape in zip(scratch, ((rows,), (rows,), (rows, HIDDEN)))
        ):
            raise ValueError(
                "each partials scratch must be contiguous FP32 (max [rows], sum [rows], "
                "accumulator [rows, hidden])"
            )
    if eps <= 0.0:
        raise ValueError("the AttnRes epsilon must be positive")
    cus = workspace.steps.shape[0]
    layout = _layout(
        rows,
        batch,
        draft_token_num,
        num_heads,
        head_dim,
        HIDDEN,
        weight.shape[0],
        correction.shape[2],
        lower_bound,
        qkv_ring.dtype == projection.dtype,
        cus,
    )
    if layout is None:
        raise ValueError("one launch does not serve this step (kda_front_supported)")
    if workspace.scratch.numel() < layout.plan.scratch_pairs:
        raise ValueError("the workspace is smaller than kda_front_workspace_sizes")
    output = torch.empty(
        (1, rows, num_heads, head_dim), device=projection.device, dtype=projection.dtype
    )
    vt = (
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
        A_log,
        dt_bias,
    )
    vi = (
        correction.stride(3),
        retained_key.stride(3),
        retained_decay.stride(0),
        retained_decay.stride(1),
        retained_decay.stride(2),
        retained_decay.stride(3),
        retained_length.stride(0),
        live_indices.stride(0),
        record_slots.stride(0),
        correction.stride(0),
        correction.stride(1),
        correction.stride(2),
        retained_key.stride(0),
        retained_key.stride(1),
        retained_key.stride(2),
        read_indices.stride(0),
        query_start_loc.stride(0),
        correction.shape[0],
        rows - 1,
        projection.stride(0),
        qkv_ring.stride(0),
        qkv_ring_heads.stride(0),
        projection.stride(0),
        projection.stride(0),
        state_pool.stride(0),
        state_pool.shape[0],
        0.0 if lower_bound is None else float(lower_bound),
    )
    gluon_kimi_k3_kda_front_gfx950[(layout.plan.grid,)](
        workspace.scratch,
        workspace.steps,
        trace_buffer,
        hidden_states,
        weight,
        projection,
        blocks,
        score_weight_a,
        score_weight_b,
        *scratch_a,
        *scratch_b,
        blocks.shape[0],
        blocks.stride(0),
        float(eps),
        vt,
        vi,
        M=rows,
        N=weight.shape[0],
        K=HIDDEN,
        BLOCK_K=layout.block_k,
        H=num_heads,
        D=head_dim,
        T=draft_token_num,
        TW=triton.next_power_of_2(draft_token_num),
        VS=layout.value_splits,
        CONV_ROW=conv_weights.stride(0),
        CONV_COL=conv_weights.stride(1),
        RING_ROW=qkv_ring.stride(1),
        CAPACITY=correction.shape[2],
        STAGED=layout.staged_records,
        HAS_LB=lower_bound is not None,
        PLAN=layout.plan.key,
        NV=layout.verify_tiles,
        AV=layout.verify_width,
        TILES=layout.tiles,
        NG=layout.gate_tiles,
        BLOCK_N_A=layout.block_n_a,
        BLOCK_N_G=layout.block_n_g,
        XCDS=layout.xcds,
        num_warps=4,
        debug=False,
        sanitize_overflow=False,
        **extern_compile_options(),
    )
    return output


__all__ = [
    "HEAD_DIM",
    "HIDDEN",
    "MAX_ROWS",
    "MIN_ROWS",
    "KdaFrontWorkspace",
    "gluon_kimi_k3_kda_front_gfx950",
    "kda_front_supported",
    "kda_front_workspace_sizes",
    "launch_gluon_kimi_k3_kda_front_gfx950",
]
