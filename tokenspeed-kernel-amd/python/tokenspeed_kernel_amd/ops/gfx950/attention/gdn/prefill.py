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

"""Chunk-parallel GDN prefill for GFX950.

Gated DeltaNet is the delta rule with one scalar log-space gate per (token,
value head), so the WY chunking the KDA prefill uses applies with scalar
decays. Per 64-token chunk, with ``gc`` the chunk-local gate cumsum:

    Akk = tril(beta_i kn_i.kn_j e^(gc_i - gc_j), -1)      # state-independent
    T   = (I + Akk)^{-1}                                   # FP32, by band
    w   = T (beta kn e^gc),  u = T (beta v)
    Aqk = tril(qn_i.kn_j e^(gc_i - gc_j), 0)
    -- sequential over chunks, S the [V, K] state --
    v   = u - w S^T
    o   = scale (e^gc (qn S^T) + Aqk v)
    S   = e^(gc_last) S + (e^(gc_last - gc) v)^T kn

A plan kernel numbers the chunks from the device bounds. The prepare kernel
fuses the Q/K L2 norm, the gate cumsum, KK^T, the
triangular solve and the W/U recompute (one program per (chunk, value head));
it writes w, u, Aqk, the cumsum and the normalized Q/K once per key head. The
walk fuses the state recurrence with the output, so neither the per-chunk
states nor the new values go to memory. Q/K stay per key head: the value heads
of one key head share them, and the walk applies the scalar decays to v and
to the output rows instead of to Q/K. Few long sequences are split into time
groups exactly as in the KDA prefill (summary, chain, walk).
"""

from __future__ import annotations

import functools

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wave_inclusive_sum_i32
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.attention.kda.prefill import (
    _band_index,
    _mm_f32,
    _shift_bands,
    _walk_copy_layout,
    _walk_group_chunks,
    _walk_ring_layout,
)

GDN_CHUNK_PREFILL_KEY_DIM = 128
GDN_CHUNK_PREFILL_VALUE_DIM = 128
GDN_CHUNK_PREFILL_CHUNK_SIZE = 64

_SUBCHUNK_SIZE = 16
_PREPARE_WARPS = 4
cdna4 = gl.amd.cdna4


def _prefill_launch_metadata(grid, kernel, args):
    return {"name": kernel.name}


@gluon.jit
def _band_gates(
    g,
    beta,
    base,
    rows_left,
    HV: gl.constexpr,
    NB: gl.constexpr,
    BC: gl.constexpr,
    layout: gl.constexpr,
):
    """Chunk-local gate cumsum and beta as [NB, BC] (band, row) in ``layout``.

    Rows past the sequence read a zero gate and beta, so the cumsum stays flat
    there and their rows of Akk vanish.
    """
    row = (
        gl.arange(0, NB, layout=gl.SliceLayout(1, layout))[:, None] * BC
        + gl.arange(0, BC, layout=gl.SliceLayout(0, layout))[None, :]
    )
    mask = row < rows_left
    gate = gl.load(g + base + row * HV, mask=mask, other=0.0).to(gl.float32)
    b = gl.load(beta + base + row * HV, mask=mask, other=0.0).to(gl.float32)
    in_band = gl.cumsum(gate, 1)
    band_total = gl.sum(gate, 1)[:, None] + gl.zeros_like(gate)
    pivot = gl.cumsum(band_total, 0) - band_total
    return pivot + in_band, b, row, mask


@gluon.jit
def _l2norm_rows(x, L2NORM: gl.constexpr):
    """``x / sqrt(sum(x^2) + 1e-6)`` along the last axis in FP32, like the
    Triton ``l2norm_fwd``; rounded to bf16 as its output is."""
    x = x.to(gl.float32)
    if L2NORM:
        x = x / gl.sqrt(gl.sum(x * x, axis=2) + 1e-6)[:, :, None]
    return x.to(gl.bfloat16)


@gluon.jit(launch_metadata=_prefill_launch_metadata)
def gluon_gdn_chunk_prefill_prepare_gfx950(
    q,
    k,
    v,
    g,
    beta,
    qn,
    kn,
    w,
    u,
    aqk,
    gcum,
    cu_seqlens,
    chunk_table,
    HQ: gl.constexpr,
    HV: gl.constexpr,
    D: gl.constexpr,
    BT: gl.constexpr,
    BC: gl.constexpr,
    NW: gl.constexpr,
    L2NORM: gl.constexpr,
):
    """Everything the walk reads for one (chunk, value head), in one program.

    The grid covers a bound on the packed chunk count; each program reads its
    ``(sequence, local chunk)`` from the plan kernel's ``chunk_table``, and
    those past the live chunks (sequence -1) exit. The chunk is held as
    [NB, BC, D] bands, one per warp. Akk and Aqk come from one
    batched band MFMA per column band; I + Akk is inverted in FP32 by band
    (diagonal blocks by repeated squaring, off-diagonal blocks a diagonal at a
    time), then W and U are [BT, BT] x [BT, D] products.
    """
    NB: gl.constexpr = BT // BC
    GROUP: gl.constexpr = HV // HQ
    # Head-major: the programs past the live chunks come last.
    chunk = gl.program_id(0) // HV
    head = gl.program_id(0) % HV
    khead = head // GROUP
    sequence = gl.load(chunk_table + chunk * 2)
    local_chunk = gl.load(chunk_table + chunk * 2 + 1)
    if sequence < 0:
        return
    begin = gl.load(cu_seqlens + sequence).to(gl.int32)
    token0 = local_chunk * BT
    rows_left = gl.load(cu_seqlens + sequence + 1).to(gl.int32) - begin - token0
    first = (begin + token0).to(gl.int64)

    mb: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[NW, 1, 1]
    )
    a3: gl.constexpr = gl.DotOperandLayout(0, mb, k_width=8)
    b3: gl.constexpr = gl.DotOperandLayout(1, mb, k_width=8)
    mf: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 4], transposed=True, warps_per_cta=[NW, 1, 1]
    )
    af: gl.constexpr = gl.DotOperandLayout(0, mf, k_width=1)
    bf: gl.constexpr = gl.DotOperandLayout(1, mf, k_width=1)
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[NW, 1]
    )
    a_op: gl.constexpr = gl.DotOperandLayout(0, mma, k_width=8)
    b_op: gl.constexpr = gl.DotOperandLayout(1, mma, k_width=8)
    gate_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [NB, 64 // NB], [1, NW], [1, 0]
    )

    # Gates: the cumsum and beta, per (band, row).
    gc, b, gate_row, gate_mask = _band_gates(
        g, beta, first * HV + head, rows_left, HV, NB, BC, gate_layout
    )
    gl.store(gcum + first * HV + head + gate_row * HV, gc, mask=gate_mask)
    band = gl.arange(0, NB, layout=gl.SliceLayout(1, gate_layout))[:, None]

    # Q/K tiles of the key head, normalized as the Triton l2norm does.
    row = _band_index(NB, 0, mf) * BC + _band_index(BC, 1, mf)
    tile_mask = row < rows_left
    qk_base = (first * HQ + khead) * D
    qk_offsets = row * (HQ * D) + _band_index(D, 2, mf)
    k_bf = _l2norm_rows(
        cdna4.buffer_load(k + qk_base, qk_offsets, mask=tile_mask, other=0.0), L2NORM
    )
    q_bf = _l2norm_rows(
        cdna4.buffer_load(q + qk_base, qk_offsets, mask=tile_mask, other=0.0), L2NORM
    )
    # The value heads of one key head share its normalized Q/K; the first
    # writes them.
    owner = head % GROUP == 0
    cdna4.buffer_store(k_bf, kn + qk_base, qk_offsets, mask=tile_mask & owner)
    cdna4.buffer_store(q_bf, qn + qk_base, qk_offsets, mask=tile_mask & owner)

    # The W/U right-hand sides wait in LDS until the inverse is done.
    rhs_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[D, 8]], [BT, D], [1, 0]
    )
    gc_mf = gl.convert_layout(gc, gl.SliceLayout(2, mf))[:, :, None]
    b_mf = gl.convert_layout(b, gl.SliceLayout(2, mf))[:, :, None]
    key_rhs = gl.allocate_shared_memory(gl.bfloat16, [BT, D], rhs_layout)
    key_rhs.store(
        gl.reshape(
            (k_bf.to(gl.float32) * (b_mf * gl.exp(gc_mf))).to(gl.bfloat16), [BT, D]
        )
    )
    v_base = (first * HV + head) * D
    v_offsets = row * (HV * D) + _band_index(D, 2, mf)
    v_tile = cdna4.buffer_load(v + v_base, v_offsets, mask=tile_mask, other=0.0)
    value_rhs = gl.allocate_shared_memory(gl.bfloat16, [BT, D], rhs_layout)
    value_rhs.store(gl.reshape((v_tile.to(gl.float32) * b_mf).to(gl.bfloat16), [BT, D]))
    key_rows = gl.allocate_shared_memory(gl.bfloat16, [BT, D], rhs_layout)
    key_rows.store(gl.reshape(k_bf, [BT, D]))
    k_lhs = gl.convert_layout(k_bf, a3)
    q_lhs = gl.convert_layout(q_bf, a3)

    block_row = _band_index(NB, 0, mb) * BC + _band_index(BC, 1, mb)
    block_col = _band_index(BC, 2, mb)
    gc_row = gl.convert_layout(gc, gl.SliceLayout(2, mb))[:, :, None]
    beta_row = gl.convert_layout(b, gl.SliceLayout(2, mb))[:, :, None]
    band_mb = _band_index(NB, 0, mb)
    aqk_base = (first * HV + head) * BT
    aqk_offsets = block_row * (HV * BT) + block_col
    aqk_mask = block_row < rows_left
    n0 = gl.zeros([NB, BC, BC], gl.float32, mb)
    n1 = gl.zeros([NB, BC, BC], gl.float32, mb)
    n2 = gl.zeros([NB, BC, BC], gl.float32, mb)
    n3 = gl.zeros([NB, BC, BC], gl.float32, mb)
    for J in gl.static_range(NB):
        gc_J = gl.sum(gl.where(band == J, gc, 0.0), axis=0)
        gc_col = gl.convert_layout(gc_J, gl.SliceLayout(0, gl.SliceLayout(1, mb)))
        decay = gl.exp(gl.minimum(gc_row - gc_col[None, None, :], 0.0))
        column_band = (
            key_rows.slice(J * BC, BC, dim=0)
            .permute([1, 0])
            .load(gl.SliceLayout(0, b3))
        )
        rhs = gl.broadcast(
            column_band[None, :, :], gl.zeros([NB, D, BC], gl.bfloat16, b3)
        )[0]
        akk = cdna4.mfma(k_lhs, rhs, gl.zeros([NB, BC, BC], gl.float32, mb))
        aqk_block = cdna4.mfma(q_lhs, rhs, gl.zeros([NB, BC, BC], gl.float32, mb))
        column = J * BC + block_col
        cdna4.buffer_store(
            gl.where(block_row >= column, aqk_block * decay, 0.0).to(
                aqk.dtype.element_ty
            ),
            aqk + aqk_base + J * BC,
            aqk_offsets,
            mask=aqk_mask,
        )
        akk = gl.where(block_row > column, -(akk * decay * beta_row), 0.0)
        n0 = gl.where(band_mb == J, akk, n0)
        n1 = gl.where(band_mb == J + 1, akk, n1)
        n2 = gl.where(band_mb == J + 2, akk, n2)
        n3 = gl.where(band_mb == J + 3, akk, n3)

    # Diagonal blocks: (I - N)^-1 = (I + N)(I + N^2)(I + N^4)(I + N^8).
    n0 = gl.convert_layout(n0, mf)
    power = _mm_f32(n0, n0, mf, af, bf)
    x0 = n0 + gl.where(_band_index(BC, 1, mf) == _band_index(BC, 2, mf), 1.0, 0.0)
    x0 += _mm_f32(x0, power, mf, af, bf)
    power = _mm_f32(power, power, mf, af, bf)
    x0 += _mm_f32(x0, power, mf, af, bf)
    power = _mm_f32(power, power, mf, af, bf)
    x0 += _mm_f32(x0, power, mf, af, bf)

    # Off-diagonals X_{b, b-d} = X_bb sum_s N_{b, b-s} X_{b-s, b-d}.
    n1 = gl.convert_layout(n1, af)
    n2 = gl.convert_layout(n2, af)
    n3 = gl.convert_layout(n3, af)
    diagonal_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    diagonal0 = gl.allocate_shared_memory(gl.float32, [BT, BC], diagonal_layout)
    diagonal1 = gl.allocate_shared_memory(gl.float32, [BT, BC], diagonal_layout)
    diagonal2 = gl.allocate_shared_memory(gl.float32, [BT, BC], diagonal_layout)
    diagonal0.store(gl.reshape(x0, [BT, BC]))
    zero = gl.zeros([NB, BC, BC], gl.float32, mf)
    acc = cdna4.mfma(n1, _shift_bands(diagonal0, 1, NB, BC, bf), zero)
    x1 = _mm_f32(x0, acc, mf, af, bf)
    diagonal1.store(gl.reshape(x1, [BT, BC]))
    acc = cdna4.mfma(n1, _shift_bands(diagonal1, 1, NB, BC, bf), zero)
    acc = cdna4.mfma(n2, _shift_bands(diagonal0, 2, NB, BC, bf), acc)
    x2 = _mm_f32(x0, acc, mf, af, bf)
    diagonal2.store(gl.reshape(x2, [BT, BC]))
    acc = cdna4.mfma(n1, _shift_bands(diagonal2, 1, NB, BC, bf), zero)
    acc = cdna4.mfma(n2, _shift_bands(diagonal1, 2, NB, BC, bf), acc)
    acc = cdna4.mfma(n3, _shift_bands(diagonal0, 3, NB, BC, bf), acc)
    x3 = _mm_f32(x0, acc, mf, af, bf)

    # The inverse by column band: band b of column band J is diagonal b - J.
    inverse = gl.allocate_shared_memory(
        gl.bfloat16,
        [BT, BT],
        gl.PaddedSharedLayout.with_identity_for([[BT, 8]], [BT, BT], [1, 0]),
    )
    selector = _band_index(NB, 0, mf)
    for J in gl.static_range(NB):
        block = gl.where(selector == J, x0, 0.0)
        block = gl.where(selector == J + 1, x1, block)
        block = gl.where(selector == J + 2, x2, block)
        block = gl.where(selector == J + 3, x3, block)
        inverse.slice(J * BC, BC, dim=1).store(
            gl.reshape(block.to(gl.bfloat16), [BT, BC])
        )
    inverse_a = inverse.load(a_op)
    flat_rows = gl.arange(0, BT, layout=gl.SliceLayout(1, a_op))[:, None]
    flat_offsets = (
        flat_rows * (HV * D) + gl.arange(0, D, layout=gl.SliceLayout(0, a_op))[None, :]
    )
    flat_mask = flat_rows < rows_left
    zero_flat = gl.zeros([BT, D], gl.float32, mma)
    w_tile = cdna4.mfma(inverse_a, key_rhs.load(b_op), zero_flat)
    cdna4.buffer_store(
        gl.convert_layout(w_tile.to(w.dtype.element_ty), a_op),
        w + v_base,
        flat_offsets,
        mask=flat_mask,
    )
    u_tile = cdna4.mfma(inverse_a, value_rhs.load(b_op), zero_flat)
    cdna4.buffer_store(
        gl.convert_layout(u_tile.to(u.dtype.element_ty), a_op),
        u + v_base,
        flat_offsets,
        mask=flat_mask,
    )


@gluon.jit
def _walk_issue(
    w,
    u,
    kn,
    qn,
    aqk,
    w_ring,
    u_ring,
    k_ring,
    q_ring,
    a_ring,
    slot,
    begin,
    length,
    head,
    khead,
    token0,
    value0,
    HQ: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
    WRITE_OUTPUT: gl.constexpr,
):
    """Start one chunk's copies into ring ``slot`` as a single commit group.

    Rows past the sequence load as zero, so the walk needs no row masks. The
    chunk's first row is folded into the 64-bit base, so the 32-bit offsets
    stay within one chunk.
    """
    rows_left = length - token0
    first = (begin + token0).to(gl.int64)
    key_copy: gl.constexpr = _walk_copy_layout(BT, K, NW)
    rows = gl.arange(0, BT, layout=gl.SliceLayout(1, key_copy))
    keys = gl.arange(0, K, layout=gl.SliceLayout(0, key_copy))
    key_mask = rows[:, None] < rows_left
    cdna4.async_copy.buffer_load_to_shared(
        w_ring.index(slot),
        w + (first * HV + head) * K,
        rows[:, None] * (HV * K) + keys[None, :],
        mask=key_mask,
        other=0.0,
    )
    qk_base = (first * HQ + khead) * K
    qk_offsets = rows[:, None] * (HQ * K) + keys[None, :]
    cdna4.async_copy.buffer_load_to_shared(
        k_ring.index(slot), kn + qk_base, qk_offsets, mask=key_mask, other=0.0
    )
    if WRITE_OUTPUT:
        cdna4.async_copy.buffer_load_to_shared(
            q_ring.index(slot), qn + qk_base, qk_offsets, mask=key_mask, other=0.0
        )
        a_copy: gl.constexpr = _walk_copy_layout(BT, BT, NW)
        a_rows = gl.arange(0, BT, layout=gl.SliceLayout(1, a_copy))
        a_cols = gl.arange(0, BT, layout=gl.SliceLayout(0, a_copy))
        cdna4.async_copy.buffer_load_to_shared(
            a_ring.index(slot),
            aqk + (first * HV + head) * BT,
            a_rows[:, None] * (HV * BT) + a_cols[None, :],
            mask=a_rows[:, None] < rows_left,
            other=0.0,
        )
    u_copy: gl.constexpr = _walk_copy_layout(BT, BV, NW)
    u_rows = gl.arange(0, BT, layout=gl.SliceLayout(1, u_copy))
    u_cols = gl.arange(0, BV, layout=gl.SliceLayout(0, u_copy))
    if BV > V or not WRITE_OUTPUT:
        # Summary blocks hold transfer rows past V, which read no U.
        u_mask = (u_rows[:, None] < rows_left) & (u_cols[None, :] < V - value0)
    else:
        u_mask = u_rows[:, None] < rows_left
    cdna4.async_copy.buffer_load_to_shared(
        u_ring.index(slot),
        u + (first * HV + head) * V,
        u_rows[:, None] * (HV * V) + value0 + u_cols[None, :],
        mask=u_mask,
        other=0.0,
    )
    cdna4.async_copy.commit_group()


@gluon.jit
def _walk_chunks(
    state,
    w,
    u,
    kn,
    qn,
    aqk,
    gcum,
    output,
    checkpoint_states,
    checkpoint_starts,
    checkpoint_every,
    begin,
    length,
    sequence,
    head,
    chunk_lo,
    chunk_hi,
    value0,
    SCALE: gl.constexpr,
    HQ: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
    WRITE_OUTPUT: gl.constexpr,
    STORE_CHECKPOINTS: gl.constexpr,
):
    """Carry ``BV`` state rows from ``value0`` across chunks [chunk_lo, chunk_hi).

    Per chunk, with S the [BV, K] rows:

    ``v = u^T - S w^T``
    ``o = scale (e^gc (qn S^T) + Aqk v^T)``   (WRITE_OUTPUT)
    ``S = e^(gc_last) S + (v e^(gc_last - gc)) kn``

    Each warp owns 16 whole state rows, so S and v stay in registers. w, kn,
    u, qn and Aqk arrive through a two-slot LDS ring.
    """
    GROUP: gl.constexpr = HV // HQ
    khead = head // GROUP
    state_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[NW, 1],
    )
    a_op: gl.constexpr = gl.DotOperandLayout(0, state_layout, k_width=4)
    b_op: gl.constexpr = gl.DotOperandLayout(1, state_layout, k_width=4)
    out_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, NW],
    )
    out_a: gl.constexpr = gl.DotOperandLayout(0, out_layout, k_width=4)
    out_b: gl.constexpr = gl.DotOperandLayout(1, out_layout, k_width=4)
    w_ring = gl.allocate_shared_memory(
        gl.bfloat16, [2, BT, K], _walk_ring_layout(BT, K, 4)
    )
    k_ring = gl.allocate_shared_memory(
        gl.bfloat16, [2, BT, K], _walk_ring_layout(BT, K, 16)
    )
    u_ring = gl.allocate_shared_memory(
        gl.bfloat16, [2, BT, BV], _walk_ring_layout(BT, BV, 4)
    )
    if WRITE_OUTPUT:
        q_ring = gl.allocate_shared_memory(
            gl.bfloat16, [2, BT, K], _walk_ring_layout(BT, K, 4)
        )
        a_ring = gl.allocate_shared_memory(
            gl.bfloat16, [2, BT, BT], _walk_ring_layout(BT, BT, 4)
        )
    else:
        q_ring = w_ring
        a_ring = w_ring

    out_rows = gl.arange(0, BT, layout=gl.SliceLayout(1, out_layout))
    out_cols = gl.arange(0, BV, layout=gl.SliceLayout(0, out_layout))
    token_cols = gl.arange(0, BT, layout=gl.SliceLayout(0, state_layout))
    gate_base = begin.to(gl.int64) * HV + head

    if chunk_lo < chunk_hi:
        _walk_issue(
            w,
            u,
            kn,
            qn,
            aqk,
            w_ring,
            u_ring,
            k_ring,
            q_ring,
            a_ring,
            0,
            begin,
            length,
            head,
            khead,
            chunk_lo * BT,
            value0,
            HQ,
            HV,
            K,
            V,
            BT,
            BV,
            NW,
            WRITE_OUTPUT,
        )
    for local_chunk in range(chunk_lo, chunk_hi):
        token0 = local_chunk * BT
        slot = (local_chunk - chunk_lo) % 2
        rows_left = length - token0
        gates = gcum + gate_base + token0 * HV
        gate_last = gl.load(gates + (gl.minimum(rows_left, BT) - 1) * HV)
        gate_cols = cdna4.buffer_load(
            gates, token_cols * HV, mask=token_cols < rows_left, other=0.0
        )
        if WRITE_OUTPUT:
            gate_rows = cdna4.buffer_load(
                gates, out_rows * HV, mask=out_rows < rows_left, other=0.0
            )
        # Wait before issuing the next chunk, so the wait never covers it.
        cdna4.async_copy.wait_group(0)
        if local_chunk + 1 < chunk_hi:
            _walk_issue(
                w,
                u,
                kn,
                qn,
                aqk,
                w_ring,
                u_ring,
                k_ring,
                q_ring,
                a_ring,
                1 - slot,
                begin,
                length,
                head,
                khead,
                token0 + BT,
                value0,
                HQ,
                HV,
                K,
                V,
                BT,
                BV,
                NW,
                WRITE_OUTPUT,
            )

        state_bf16 = state.to(gl.bfloat16)
        state_a = gl.convert_layout(state_bf16, a_op)
        w_t = w_ring.index(slot).permute([1, 0]).load(b_op)
        zero = gl.zeros([BV, BT], gl.float32, state_layout)
        u_t = u_ring.index(slot).permute([1, 0]).load(state_layout)
        v = u_t.to(gl.float32) - cdna4.mfma(state_a, w_t, zero)
        if WRITE_OUTPUT:
            # o = scale (e^gc qn S^T + Aqk v^T); the producer zero-fills Aqk
            # above the diagonal.
            out = cdna4.mfma(
                q_ring.index(slot).load(out_a),
                gl.convert_layout(gl.permute(state_bf16, [1, 0]), out_b),
                gl.zeros([BT, BV], gl.float32, out_layout),
            )
            out = cdna4.mfma(
                a_ring.index(slot).load(out_a),
                gl.convert_layout(gl.permute(v.to(gl.bfloat16), [1, 0]), out_b),
                out * gl.exp(gate_rows)[:, None],
            )
            cdna4.buffer_store(
                (out * SCALE).to(output.dtype.element_ty),
                output + ((begin + token0).to(gl.int64) * HV + head) * V,
                out_rows[:, None] * (HV * V) + value0 + out_cols[None, :],
                mask=out_rows[:, None] < rows_left,
            )
        v_decayed = (v * gl.exp(gate_last - gate_cols)[None, :]).to(gl.bfloat16)
        k_tile = k_ring.index(slot).load(b_op)
        state = cdna4.mfma(
            gl.convert_layout(v_decayed, a_op), k_tile, state * gl.exp(gate_last)
        )
        if STORE_CHECKPOINTS:
            # The state after every checkpoint_every whole chunks, FP32 K-last
            # [rows, HV, V, K] (GdnStateCheckpoints).
            done = local_chunk + 1
            if (done % checkpoint_every == 0) & (done * BT <= length):
                ck_row = gl.load(checkpoint_starts + sequence).to(gl.int64) + (
                    done // checkpoint_every - 1
                )
                ck_rows = value0 + gl.arange(
                    0, BV, layout=gl.SliceLayout(1, state_layout)
                )
                ck_keys = gl.arange(0, K, layout=gl.SliceLayout(0, state_layout))
                cdna4.buffer_store(
                    state,
                    checkpoint_states + (ck_row * HV + head) * (V * K),
                    ck_rows[:, None] * K + ck_keys[None, :],
                    mask=(ck_rows[:, None] < V) & (ck_keys[None, :] < K),
                )
    return state


@gluon.jit
def _state_rows(
    value0,
    K: gl.constexpr,
    V: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
):
    """Offsets of rows [value0, value0 + BV) of a [V, K] state and their in-range mask."""
    state_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[NW, 1],
    )
    rows = value0 + gl.arange(0, BV, layout=gl.SliceLayout(1, state_layout))
    keys = gl.arange(0, K, layout=gl.SliceLayout(0, state_layout))
    offsets = rows[:, None] * K + keys[None, :]
    return offsets, (rows[:, None] < V) & (keys[None, :] < K), rows, keys


# Time-group split, decided per sequence on device: a sequence of at least
# _SPLIT_MIN_CHUNKS chunks is cut into min(CUs // planes, chunks // 4,
# _SPLIT_MAX_GROUPS) groups, planes being its head count times the number of
# such long sequences, when that is at least _SPLIT_MIN_GROUPS (and, where
# the unsplit walk of the long sequences would already fill the GPU, only past
# _SPLIT_FILL_CHUNKS chunks). It depends on the long sequences' lengths only,
# never on the launch's token extent or sequence count, so a sequence's
# rounding is the same in every shape that holds it.
_SPLIT_MIN_CHUNKS = gl.constexpr(24)
_SPLIT_MIN_GROUPS = gl.constexpr(4)
_SPLIT_MAX_GROUPS = gl.constexpr(32)
_SPLIT_FILL_CHUNKS = gl.constexpr(48)


@gluon.jit(
    launch_metadata=_prefill_launch_metadata,
    do_not_specialize=("num_sequences", "chunk_capacity", "long_capacity"),
)
def gluon_gdn_chunk_prefill_plan_gfx950(
    cu_seqlens,
    num_sequences,
    chunk_capacity,
    long_capacity,
    chunk_table,
    sequence_plan,
    long_plan,
    HV: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    CUS: gl.constexpr,
    SPLIT: gl.constexpr,
):
    """Plan the launch from the device bounds: one program per 64 chunk slots.

    ``chunk_table[c]`` is the ``(sequence, local chunk)`` of packed chunk
    ``c`` (sequence -1 past the live chunks), so the prepare kernel reads its
    chunk as it would read a host chunk index. Every sequence is cut into
    ``BT``-token chunks from its own start, and the chunks are numbered
    sequence after sequence. The bounds are read in blocks of 64 sequences, a
    lane each; the block's chunk ends are then broadcast to every lane, which
    holds one slot and counts the sequences ending at or before it (its
    sequence) and their chunks (its sequence's first chunk).

    With ``SPLIT``, program ``p`` also decides the time groups of sequences
    ``[64 p, 64 p + 64)`` (see ``_SPLIT_MIN_CHUNKS``): ``sequence_plan[s]`` is
    ``(time groups, long rank)``, ``long_plan[0]`` the number of long
    sequences and ``long_plan[1 + r]`` the sequence of long rank ``r`` for
    ``r < long_capacity``.
    """
    BLOCK: gl.constexpr = 64
    tile: gl.constexpr = gl.BlockedLayout([1, BLOCK], [64, 1], [1, 1], [1, 0])
    bounds_layout: gl.constexpr = gl.BlockedLayout([1], [64], [1], [0])
    broadcast: gl.constexpr = gl.SliceLayout(0, tile)
    program = gl.program_id(0)
    slot = program * BLOCK + gl.arange(0, BLOCK, layout=gl.SliceLayout(1, tile))
    lanes = gl.arange(0, BLOCK, layout=bounds_layout)
    sequence = gl.zeros([BLOCK], gl.int32, gl.SliceLayout(1, tile))
    first_chunk = gl.zeros([BLOCK], gl.int32, gl.SliceLayout(1, tile))
    passed = program * 0
    long_count = program * 0
    long_before = program * 0
    own_chunks = gl.zeros([BLOCK], gl.int32, bounds_layout)
    for start in range(0, num_sequences, BLOCK):
        index = start + lanes
        live = index < num_sequences
        lo = gl.load(cu_seqlens + index, mask=live, other=0).to(gl.int32)
        hi = gl.load(cu_seqlens + index + 1, mask=live, other=0).to(gl.int32)
        chunks = (hi - lo + BT - 1) // BT
        after = gl.convert_layout(passed + wave_inclusive_sum_i32(chunks), broadcast)
        ended = after[None, :] <= slot[:, None]
        sequence += gl.sum(ended.to(gl.int32), 1)
        first_chunk += gl.sum(
            gl.where(ended, gl.convert_layout(chunks, broadcast)[None, :], 0), 1
        )
        passed += gl.sum(chunks, 0)
        if SPLIT:
            is_long = (chunks >= _SPLIT_MIN_CHUNKS).to(gl.int32)
            long_count += gl.sum(is_long, 0)
            long_before += gl.sum(gl.where(index < program * BLOCK, is_long, 0), 0)
            own_chunks = gl.where(start == program * BLOCK, chunks, own_chunks)
    # Every sequence ends at or before a slot past the live chunks.
    in_table = slot < chunk_capacity
    gl.store(
        chunk_table + slot * 2,
        gl.where(sequence < num_sequences, sequence, -1),
        mask=in_table,
    )
    gl.store(chunk_table + slot * 2 + 1, slot - first_chunk, mask=in_table)
    if SPLIT:
        # Program p's own block of sequences, kept from the scan.
        index = program * BLOCK + lanes
        live = index < num_sequences
        chunks = own_chunks
        is_long = (chunks >= _SPLIT_MIN_CHUNKS).to(gl.int32)
        rank = long_before + wave_inclusive_sum_i32(is_long) - is_long
        planes = gl.maximum(long_count, 1) * HV
        groups = gl.minimum(gl.minimum(CUS // planes, chunks // 4), _SPLIT_MAX_GROUPS)
        unsplit_fills = planes * (V // 32) >= 3 * CUS // 4
        split = (
            (chunks >= _SPLIT_MIN_CHUNKS)
            & (groups >= _SPLIT_MIN_GROUPS)
            & ((chunks >= _SPLIT_FILL_CHUNKS) | (unsplit_fills == 0))
        )
        gl.store(
            sequence_plan + index * 2, 1 + split.to(gl.int32) * (groups - 1), mask=live
        )
        gl.store(sequence_plan + index * 2 + 1, rank, mask=live)
        gl.store(
            long_plan + 1 + rank,
            index,
            mask=live & (is_long == 1) & (rank < long_capacity),
        )
        gl.store(long_plan + lanes * 0, long_count + lanes * 0, mask=lanes == 0)


@gluon.jit
def _long_sequence(long_plan, sequence_plan, rank):
    """``(sequence, time groups)`` of long rank ``rank``; no groups past the
    long sequences."""
    live = rank < gl.load(long_plan)
    sequence = gl.load(long_plan + 1 + rank) * live.to(gl.int32)
    return sequence, gl.load(sequence_plan + sequence * 2) * live.to(gl.int32)


@gluon.jit(
    launch_metadata=_prefill_launch_metadata,
    do_not_specialize=("num_sequences", "group_planes", "checkpoint_every"),
)
def gluon_gdn_chunk_prefill_gfx950(
    w,
    u,
    kn,
    qn,
    aqk,
    gcum,
    initial_state,
    output,
    final_state,
    group_entry,
    checkpoint_states,
    checkpoint_starts,
    checkpoint_every,
    cu_seqlens,
    sequence_plan,
    long_plan,
    num_sequences,
    group_planes,
    SCALE: gl.constexpr,
    HQ: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
    SPLIT: gl.constexpr,
    STORE_CHECKPOINTS: gl.constexpr,
):
    """Walk one (row block, sequence, value head, time group); write its output.

    Planes ``[0, N * HV)`` walk time group 0 of every (sequence, value head)
    from its initial state. Without ``SPLIT`` (no sequence of the launch can
    split) that is the whole sequence. With it, each sequence takes its time
    groups from the plan, and planes ``N * HV + (g - 1) * group_planes +
    rank_head`` walk group ``g >= 1`` of the long sequences, by long rank;
    those past the long sequences or their groups exit. Each group past the
    first starts from its ``group_entry`` state (``[groups, group_planes, V,
    K]``), which the summary and chain kernels produce. The last group writes
    the FP32 final state.
    """
    value0 = gl.program_id(0) * BV
    plane = gl.program_id(1)
    first_planes = num_sequences * HV
    if SPLIT:
        if plane < first_planes:
            sequence = plane // HV
            head = plane % HV
            group = plane * 0
            num_groups = gl.load(sequence_plan + sequence * 2)
        else:
            extra = plane - first_planes
            group = 1 + extra // group_planes
            head = extra % group_planes % HV
            sequence, num_groups = _long_sequence(
                long_plan, sequence_plan, extra % group_planes // HV
            )
        rank = gl.load(sequence_plan + sequence * 2 + 1)
    else:
        sequence = plane // HV
        head = plane % HV
        group = plane * 0
        num_groups = plane * 0 + 1
        rank = plane * 0
    # Group 0 issues its bounds, its plan and its initial state before the
    # exit test, as an unsplit walk does: behind the plan's round trip the
    # state load costs a 256 x 16-token prefill of 48 value heads ~20 us.
    begin = gl.load(cu_seqlens + sequence).to(gl.int32)
    length = gl.load(cu_seqlens + sequence + 1).to(gl.int32) - begin
    offsets, mask, _, _ = _state_rows(value0, K, V, BV, NW)
    plane = (sequence * HV + head).to(gl.int64) * (V * K)
    state = cdna4.buffer_load(
        initial_state + plane, offsets, mask=mask & (group == 0), other=0.0
    ).to(gl.float32)
    if group >= num_groups:
        return
    chunk_lo, chunk_hi = _walk_group_chunks(gl.cdiv(length, BT), num_groups, group)
    if group > 0:
        entry_plane = (group * group_planes + rank * HV + head).to(gl.int64)
        state = cdna4.buffer_load(
            group_entry + entry_plane * (V * K), offsets, mask=mask, other=0.0
        ).to(gl.float32)
    state = _walk_chunks(
        state,
        w,
        u,
        kn,
        qn,
        aqk,
        gcum,
        output,
        checkpoint_states,
        checkpoint_starts,
        checkpoint_every,
        begin,
        length,
        sequence,
        head,
        chunk_lo,
        chunk_hi,
        value0,
        SCALE,
        HQ,
        HV,
        K,
        V,
        BT,
        BV,
        NW,
        True,
        STORE_CHECKPOINTS,
    )
    if group == num_groups - 1:
        cdna4.buffer_store(state, final_state + plane, offsets, mask=mask)


@gluon.jit(launch_metadata=_prefill_launch_metadata)
def gluon_gdn_chunk_prefill_summary_gfx950(
    w,
    u,
    kn,
    gcum,
    initial_state,
    group_entry,
    group_b,
    group_m,
    cu_seqlens,
    sequence_plan,
    long_plan,
    HQ: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
):
    """Summarize one time group of a split walk as ``S_out = S_in M + B``.

    Program planes are (long rank, value head); a rank past the long
    sequences, or a group past its sequence's last but one, exits. A chunk
    maps the state affinely, so a run of chunks composes to ``S_in M + B``.
    Rows [0, V) start at zero and give B; transfer rows [V, V + K) start as
    the identity, read no u, and give M. Group 0 knows its entry, the initial
    state, and walks it, value rows only, into ``group_entry[1]``. The last
    group needs no summary.
    """
    value0 = gl.program_id(0) * BV
    rank_head = gl.program_id(1)
    group = gl.program_id(2)
    if group == 0 and value0 >= V:
        return
    sequence, num_groups = _long_sequence(long_plan, sequence_plan, rank_head // HV)
    if group >= num_groups - 1:
        return
    head = rank_head % HV
    begin = gl.load(cu_seqlens + sequence).to(gl.int32)
    length = gl.load(cu_seqlens + sequence + 1).to(gl.int32) - begin
    chunk_lo, chunk_hi = _walk_group_chunks(gl.cdiv(length, BT), num_groups, group)
    offsets, mask, rows, keys = _state_rows(value0, K, V, BV, NW)
    planes = gl.num_programs(1)
    group_plane = (group * planes + rank_head).to(gl.int64) * (V * K)
    if group == 0:
        state = cdna4.buffer_load(
            initial_state + (sequence * HV + head).to(gl.int64) * (V * K),
            offsets,
            mask=mask,
            other=0.0,
        ).to(gl.float32)
    else:
        state = gl.where(rows[:, None] - V == keys[None, :], 1.0, 0.0)
    state = _walk_chunks(
        state,
        w,
        u,
        kn,
        w,
        w,
        gcum,
        w,
        gcum,
        cu_seqlens,
        1,
        begin,
        length,
        sequence,
        head,
        chunk_lo,
        chunk_hi,
        value0,
        1.0,
        HQ,
        HV,
        K,
        V,
        BT,
        BV,
        NW,
        False,
        False,
    )
    if group == 0:
        dest = group_entry + planes.to(gl.int64) * (V * K) + group_plane
    else:
        dest = group_b + group_plane
    cdna4.buffer_store(state, dest, offsets, mask=mask)
    if group != 0:
        cdna4.buffer_store(
            state.to(group_m.dtype.element_ty),
            group_m + (group * planes + rank_head).to(gl.int64) * (K * K),
            offsets - V * K,
            mask=(rows[:, None] >= V) & (keys[None, :] < K),
        )


@gluon.jit(launch_metadata=_prefill_launch_metadata)
def gluon_gdn_chunk_prefill_chain_gfx950(
    group_entry,
    group_b,
    group_m,
    sequence_plan,
    long_plan,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BV: gl.constexpr,
):
    """Chain group summaries into entry states: ``entry[g + 1] = entry[g] M_g + B_g``.

    Program planes are (long rank, value head), as in the summary; a
    sequence with at most two groups has nothing to chain.
    """
    NW: gl.constexpr = 4
    rank_head = gl.program_id(1)
    _, num_groups = _long_sequence(long_plan, sequence_plan, rank_head // HV)
    if num_groups <= 2:
        return
    layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, NW],
    )
    a_op: gl.constexpr = gl.DotOperandLayout(0, layout, k_width=8)
    b_op: gl.constexpr = gl.DotOperandLayout(1, layout, k_width=8)
    m_copy: gl.constexpr = _walk_copy_layout(K, K, NW)
    m_ring = gl.allocate_shared_memory(
        gl.bfloat16, [2, K, K], _walk_ring_layout(K, K, 16)
    )
    value0 = gl.program_id(0) * BV
    planes = gl.num_programs(1)
    rows = value0 + gl.arange(0, BV, layout=gl.SliceLayout(1, layout))
    keys = gl.arange(0, K, layout=gl.SliceLayout(0, layout))
    state_offsets = rows[:, None] * K + keys[None, :]
    m_rows = gl.arange(0, K, layout=gl.SliceLayout(1, m_copy))
    m_cols = gl.arange(0, K, layout=gl.SliceLayout(0, m_copy))
    m_offsets = m_rows[:, None] * K + m_cols[None, :]
    plane = (planes + rank_head).to(gl.int64)
    state = cdna4.buffer_load(group_entry + plane * (V * K), state_offsets)
    cdna4.async_copy.buffer_load_to_shared(
        m_ring.index(0), group_m + plane * (K * K), m_offsets
    )
    cdna4.async_copy.commit_group()
    offset = cdna4.buffer_load(group_b + plane * (V * K), state_offsets)
    for group in range(1, num_groups - 1):
        slot = (group - 1) % 2
        plane = (group * planes + rank_head).to(gl.int64)
        cdna4.async_copy.wait_group(0)
        cdna4.async_copy.buffer_load_to_shared(
            m_ring.index(1 - slot), group_m + (plane + planes) * (K * K), m_offsets
        )
        cdna4.async_copy.commit_group()
        next_offset = cdna4.buffer_load(
            group_b + (plane + planes) * (V * K), state_offsets
        )
        state = cdna4.mfma(
            gl.convert_layout(state.to(gl.bfloat16), a_op),
            m_ring.index(slot).load(b_op),
            offset,
        )
        cdna4.buffer_store(
            state, group_entry + (plane + planes) * (V * K), state_offsets
        )
        offset = next_offset


@functools.cache
def _num_cus(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _split_bounds(
    total_tokens: int, num_sequences: int, heads: int, chunk_size: int
) -> tuple[int, int]:
    """``(groups, long sequences)`` bounding the device time-group split.

    Any lengths of this shape give every sequence at most ``groups`` time
    groups and at most ``long sequences`` of them a split (see
    ``_SPLIT_MIN_CHUNKS``); ``(1, 0)`` when no sequence can split.
    """
    cus = _num_cus(torch.cuda.current_device())
    max_chunks = -(-total_tokens // chunk_size)
    min_chunks = _SPLIT_MIN_CHUNKS.value
    min_groups = _SPLIT_MIN_GROUPS.value
    groups = min(cus // heads, max_chunks // 4, _SPLIT_MAX_GROUPS.value)
    # A split needs CUs // (long sequences * heads) >= min_groups.
    long_sequences = min(
        num_sequences,
        total_tokens // ((min_chunks - 1) * chunk_size + 1),
        cus // min_groups // heads,
    )
    if max_chunks < min_chunks or groups < min_groups or not long_sequences:
        return 1, 0
    return groups, long_sequences


def _walk_warps(block: int, value_dim: int, split: bool) -> int:
    """Warps of a walk over ``block`` value rows: one per 16 rows unsplit."""
    if split:
        return 8 if block == value_dim else 4
    return max(block // 16, 2)


# Walk planning knobs, overridable for tuning experiments.
_WALK_CONFIG: dict = {}


def launch_gluon_gdn_chunk_prefill_gfx950(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor | None = None,
    qk_l2norm: bool = True,
    checkpoint_every_n_tokens: int = 0,
    checkpoint_states: torch.Tensor | None = None,
    checkpoint_cu_starts: torch.Tensor | None = None,
    warm_variants: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run chunk-parallel GDN prefill on packed GFX950 inputs.

    Every launch is sized from the packed token extent ``T`` and the sequence
    count ``N`` alone: the prepare grid covers ``ceil(T / 64) + N - 1``
    chunks, which bounds the chunks of any lengths summing to at most ``T``,
    and the walk's grids and group storage bound its time-group split from
    ``(T, N)``. A plan kernel reads the sequence bounds on device, numbers
    the chunks and decides each sequence's split from the live lengths, and
    the other kernels read the plan, so a CUDA graph captured at one
    ``(T, N)`` replays any bounds of that shape, and a sequence's result is
    bitwise the same in every shape holding it.
    Sequences may be empty; rows past the last bound are not read, and their
    output rows are left unwritten.

    Args:
        q: Packed queries ``[1, T, HQ, K]``.
        k: Packed keys ``[1, T, HQ, K]``.
        v: Packed values ``[1, T, HV, V]``; ``HV`` is a multiple of ``HQ`` and
            value head ``h`` reads key head ``h // (HV // HQ)``.
        g: Log-space forget gate ``[1, T, HV]``.
        beta: Delta coefficients ``[1, T, HV]`` (already through the sigmoid).
        scale: Output scale.
        initial_state: K-last initial state ``[N, HV, V, K]`` (any float dtype).
        cu_seqlens: Packed-sequence prefix sums ``[N + 1]`` (int32 or int64),
            non-decreasing, at most ``T``; read on device only.
        chunk_indices: Not read. The plan kernel finds the chunks in
            ``cu_seqlens``, which fixes them. A caller written when the host
            gave the ``[chunks, 2]`` chunk plan here can still pass it.
        qk_l2norm: Whether to L2-normalize Q/K.
        checkpoint_every_n_tokens: Checkpoint interval, a multiple of 64,
            when ``checkpoint_states`` is given.
        checkpoint_states: Optional FP32 K-last ``[rows, HV, V, K]`` buffer
            receiving the state after every interval of each sequence.
        checkpoint_cu_starts: ``[N + 1]`` int32 first checkpoint row of each
            sequence.
        warm_variants: Also compile the walk configurations other batches
            pick, for startup warmup.

    Returns:
        The packed output ``[1, T, HV, V]`` (dtype of ``v``) and the FP32
        K-last final state ``[N, HV, V, K]``.
    """
    if q.ndim != 4 or q.shape[0] != 1:
        raise ValueError("gfx950 Gluon GDN prefill requires packed [1,T,H,K] inputs")
    if k.shape != q.shape or v.ndim != 4 or v.shape[:2] != q.shape[:2]:
        raise ValueError("q, k and v must be packed over the same tokens")
    total_tokens, q_heads, key_dim = q.shape[1:]
    v_heads, value_dim = v.shape[2:]
    if key_dim != GDN_CHUNK_PREFILL_KEY_DIM or value_dim != GDN_CHUNK_PREFILL_VALUE_DIM:
        raise ValueError("gfx950 Gluon GDN prefill specializes K=V=128")
    if v_heads % q_heads:
        raise ValueError("value heads must be a multiple of key heads")
    if g.shape != (1, total_tokens, v_heads) or beta.shape != g.shape:
        raise ValueError("g and beta must have shape [1,T,HV]")
    num_sequences = cu_seqlens.numel() - 1
    if initial_state.shape != (num_sequences, v_heads, value_dim, key_dim):
        raise ValueError("initial_state must have the K-last shape [N,HV,V,K]")

    q = q[0].contiguous()
    k = k[0].contiguous()
    v = v[0].contiguous()
    g = g[0].contiguous()
    beta = beta[0].contiguous()
    initial_state = initial_state.contiguous()
    chunk_size = GDN_CHUNK_PREFILL_CHUNK_SIZE
    # Bounds the chunks of any lengths summing to at most T (one partial chunk
    # per sequence at most); the programs past the live chunks exit.
    chunk_capacity = -(-total_tokens // chunk_size) + max(num_sequences - 1, 0)
    device = q.device
    cus = _num_cus(torch.cuda.current_device())
    groups, long_sequences = _split_bounds(
        total_tokens, num_sequences, v_heads, chunk_size
    )
    # The plan: the chunk table, then (time groups, long rank) per sequence,
    # then the long count and the sequence of each long rank; each part starts
    # 16-byte aligned, so pointer specialization does not vary by batch.
    plan_sizes = [
        -(-size // 4) * 4
        for size in (2 * chunk_capacity, 2 * num_sequences, 1 + long_sequences)
    ]
    plan = torch.empty(sum(plan_sizes), device=device, dtype=torch.int32)
    chunk_table, sequence_plan, long_plan = plan.split(plan_sizes)

    qn = torch.empty_like(q, dtype=torch.bfloat16)
    kn = torch.empty_like(k, dtype=torch.bfloat16)
    w = torch.empty(total_tokens, v_heads, key_dim, device=device, dtype=torch.bfloat16)
    u = torch.empty_like(v, dtype=torch.bfloat16)
    aqk = torch.empty(
        total_tokens, v_heads, chunk_size, device=device, dtype=torch.bfloat16
    )
    gcum = torch.empty(total_tokens, v_heads, device=device, dtype=torch.float32)
    output = torch.empty_like(v)
    final_state = torch.empty(
        num_sequences, v_heads, value_dim, key_dim, device=device, dtype=torch.float32
    )
    plan_args = (
        cu_seqlens,
        num_sequences,
        chunk_capacity,
        long_sequences,
        chunk_table,
        sequence_plan,
        long_plan,
    )
    plan_options = dict(
        HV=v_heads,
        V=value_dim,
        BT=chunk_size,
        CUS=cus,
        num_warps=1,
        **extern_compile_options(),
    )
    if warm_variants:
        for split in (False, True):
            compile_ahead(
                gluon_gdn_chunk_prefill_plan_gfx950,
                *plan_args,
                SPLIT=split,
                **plan_options,
            )
    if total_tokens and num_sequences:
        gluon_gdn_chunk_prefill_plan_gfx950[(-(-chunk_capacity // 64),)](
            *plan_args, SPLIT=groups > 1, **plan_options
        )
        gluon_gdn_chunk_prefill_prepare_gfx950[(chunk_capacity * v_heads,)](
            q,
            k,
            v,
            g,
            beta,
            qn,
            kn,
            w,
            u,
            aqk,
            gcum,
            cu_seqlens,
            chunk_table,
            HQ=q_heads,
            HV=v_heads,
            D=key_dim,
            BT=chunk_size,
            BC=_SUBCHUNK_SIZE,
            NW=_PREPARE_WARPS,
            L2NORM=qk_l2norm,
            num_warps=_PREPARE_WARPS,
            # max-ilp grows prepare to 179 VGPRs, below the three waves per
            # SIMD its LDS allows; iterative-ilp keeps three and is fastest.
            llvm_fn_attrs="amdgpu-sched-strategy=iterative-ilp",
        )
    store_checkpoints = checkpoint_states is not None
    _launch_state_walk(
        walk_args=(w, u, kn, qn, aqk, gcum, initial_state, output, final_state),
        summary_args=(w, u, kn, gcum, initial_state),
        checkpoint_args=(
            (
                checkpoint_states,
                checkpoint_cu_starts,
                checkpoint_every_n_tokens // chunk_size,
            )
            if store_checkpoints
            else (gcum, cu_seqlens, 1)
        ),
        cu_seqlens=cu_seqlens,
        sequence_plan=sequence_plan,
        long_plan=long_plan,
        num_sequences=num_sequences,
        groups=groups,
        group_planes=long_sequences * v_heads,
        cus=cus,
        q_heads=q_heads,
        v_heads=v_heads,
        chunk_capacity=chunk_capacity,
        key_dim=key_dim,
        value_dim=value_dim,
        chunk_size=chunk_size,
        scale=scale,
        store_checkpoints=store_checkpoints,
        warm_variants=warm_variants,
    )
    return output.unsqueeze(0), final_state


def _launch_state_walk(
    *,
    walk_args: tuple,
    summary_args: tuple,
    checkpoint_args: tuple,
    cu_seqlens: torch.Tensor,
    sequence_plan: torch.Tensor,
    long_plan: torch.Tensor,
    num_sequences: int,
    groups: int,
    group_planes: int,
    cus: int,
    q_heads: int,
    v_heads: int,
    chunk_capacity: int,
    key_dim: int,
    value_dim: int,
    chunk_size: int,
    scale: float,
    store_checkpoints: bool,
    warm_variants: bool = False,
) -> None:
    """Walk the chunk recurrence into the output and final state.

    When few long sequences would idle the GPU, each of them is split into
    time groups: every group is summarized at once, the summaries are chained
    into each group's entry state, and every group is then walked at once.
    Which sequences split, and into how many groups, is decided on device
    from the lengths (by the plan kernel); the host sizes the grids and the
    group storage from the token extent and the sequence count
    (``_split_bounds``) and picks bit-neutral row blocks from them.
    """
    initial_state = walk_args[6]
    device = initial_state.device
    planes = num_sequences * v_heads
    chunk_limited = chunk_capacity // max(num_sequences, 1) // 4 < cus // max(
        group_planes, 1
    )
    # Half blocks give a split walk more programs than its groups alone, but
    # every plane walks at least one group: when the half blocks of all planes
    # already exceed the CUs they only queue (a 4 x 1024-token prefill of 48
    # value heads, none of them split: 27 us slower on MI350X).
    split_block = value_dim // 2 if chunk_limited and planes * 2 <= cus else value_dim
    split_block = _WALK_CONFIG.get("split_block", split_block)
    common = dict(
        HQ=q_heads,
        HV=v_heads,
        K=key_dim,
        V=value_dim,
        BT=chunk_size,
        num_stages=1,
        waves_per_eu=1,
    )
    summary_blocks = (value_dim + key_dim, (value_dim + key_dim) // 2)
    unsplit_blocks = (32, 64, value_dim)

    def walk_kernel_args(group_entry, group_planes):
        return (
            *walk_args,
            group_entry,
            *checkpoint_args,
            cu_seqlens,
            sequence_plan,
            long_plan,
            num_sequences,
            group_planes,
        )

    if warm_variants:
        entry = torch.empty(1, dtype=torch.float32, device=device)
        transfer = torch.empty(1, dtype=torch.bfloat16, device=device)
        walks = [(block, False) for block in unsplit_blocks]
        walks += [(block, True) for block in (value_dim // 2, value_dim)]
        for block, split in walks:
            compile_ahead(
                gluon_gdn_chunk_prefill_gfx950,
                *walk_kernel_args(entry if split else initial_state, 2),
                SCALE=scale,
                BV=block,
                NW=_walk_warps(block, value_dim, split),
                SPLIT=split,
                STORE_CHECKPOINTS=store_checkpoints,
                num_warps=_walk_warps(block, value_dim, split),
                **common,
            )
        for block in summary_blocks:
            compile_ahead(
                gluon_gdn_chunk_prefill_summary_gfx950,
                *summary_args,
                entry,
                entry,
                transfer,
                cu_seqlens,
                sequence_plan,
                long_plan,
                BV=block,
                NW=4,
                num_warps=4,
                **common,
            )
        compile_ahead(
            gluon_gdn_chunk_prefill_chain_gfx950,
            entry,
            entry,
            transfer,
            sequence_plan,
            long_plan,
            HV=v_heads,
            K=key_dim,
            V=value_dim,
            BV=16,
            num_warps=4,
        )

    if num_sequences == 0:
        return

    def walk(block: int, group_entry: torch.Tensor) -> None:
        warps = _walk_warps(block, value_dim, groups > 1)
        warps = _WALK_CONFIG.get("warps", warps)
        walk_planes = planes + (groups - 1) * group_planes
        gluon_gdn_chunk_prefill_gfx950[(value_dim // block, walk_planes)](
            *walk_kernel_args(group_entry, group_planes),
            SCALE=scale,
            BV=block,
            NW=warps,
            SPLIT=groups > 1,
            STORE_CHECKPOINTS=store_checkpoints,
            num_warps=warps,
            **common,
        )

    if groups == 1:
        block = next(
            width
            for width in unsplit_blocks
            if width == value_dim or planes * (value_dim // width) <= cus
        )
        block = _WALK_CONFIG.get("block", block)
        walk(block, initial_state)
        return
    group_entry = torch.empty(
        (groups, group_planes, value_dim, key_dim), dtype=torch.float32, device=device
    )
    group_b = torch.empty_like(group_entry)
    group_m = torch.empty(
        (groups, group_planes, key_dim, key_dim), dtype=torch.bfloat16, device=device
    )
    summary_block = summary_blocks[1 if 2 * group_planes * (groups - 1) <= cus else 0]
    gluon_gdn_chunk_prefill_summary_gfx950[
        ((value_dim + key_dim) // summary_block, group_planes, groups - 1)
    ](
        *summary_args,
        group_entry,
        group_b,
        group_m,
        cu_seqlens,
        sequence_plan,
        long_plan,
        BV=summary_block,
        NW=4,
        num_warps=4,
        **common,
    )
    if groups > 2:
        gluon_gdn_chunk_prefill_chain_gfx950[(value_dim // 16, group_planes)](
            group_entry,
            group_b,
            group_m,
            sequence_plan,
            long_plan,
            HV=v_heads,
            K=key_dim,
            V=value_dim,
            BV=16,
            num_warps=4,
        )
    walk(split_block, group_entry)


__all__ = [
    "GDN_CHUNK_PREFILL_CHUNK_SIZE",
    "GDN_CHUNK_PREFILL_KEY_DIM",
    "GDN_CHUNK_PREFILL_VALUE_DIM",
    "launch_gluon_gdn_chunk_prefill_gfx950",
]
