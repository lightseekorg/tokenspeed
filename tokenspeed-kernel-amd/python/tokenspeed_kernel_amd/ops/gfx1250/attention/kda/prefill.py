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

"""Chunk-parallel KDA prefill for GFX1250.

The production ``kda_recurrent`` runs a serial token-by-token scan that is
optimal for decode but leaves the machine idle during long prefills. This module
provides a chunk-parallel prefill built on the gated delta-rule (WY) chunking
scheme (Yang et al., DeltaNet-2). For each chunk the intra-chunk work is a set of
matmuls (parallel across all chunks); only the inter-chunk state carry stays
sequential:

    bg = cumsum(g)                              # per-channel gate
    Akk = tril(diag(beta) . Kd . Ki^T, -1)       # state-independent
    T   = (I + Akk)^{-1}                         # FP32, by band
    u   = T . (beta.V) , W = T . (beta.Kd)
    Aqk = tril(scale.Qd.Ki^T, 0), Kg = Kn.e^(bg_last-bg)
    -- sequential over chunks --
    v_new = u - W . H
    o     = Qd . H + tril(Qd Ki^T, 0) . v_new
    H     = exp(bg_last) . H + (Kn.exp(bg_last-bg))^T . v_new

with Kd = Kn.e^{bg}, Ki = Kn.e^{-bg}, Qd = scale . Qn.e^{bg}.

Variable-length prefill: multiple requests are packed into one flat token buffer
and delimited by ``cu_seqlens`` (a prefix-sum of per-sequence lengths).
``_chunk_indices`` maps each global chunk to
its ``(sequence, local-chunk)`` so chunks never span a sequence boundary, the
chunk-local cumsum resets per sequence, and the sequential scan restarts ``H``
from each sequence's own initial state. A single sequence is just the ``N = 1``
case (``cu_seqlens = [0, T]``).

One program prepares each (chunk, head). It holds the chunk as four 16-token
bands, so pairwise gates are split at band boundaries: each exponential spans
at most one band, or decays between bands. Akk and Aqk come from batched band
WMMAs, I + Akk is inverted in FP32 by band, and W, U, Qg, Kg, Aqk and the
chunk's decay go to memory (W, U, Qg and Kg through LDS, each as one TDM store
of whole rows). The walk then carries the state across chunks.
When too few sequences would idle the GPU, it splits each sequence into time
groups that are summarized, chained and walked in parallel.
"""

from __future__ import annotations

import functools

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton

_CHUNK_SIZE = 64
_SUBCHUNK_SIZE = 16
_PREPARE_WARPS = 4
cdna5 = gl.amd.cdna5


def _prefill_launch_metadata(grid, kernel, args):
    return {"name": kernel.name}


@gluon.constexpr_function
def _wmma_layout(warps, axis, rank, instr_k=32):
    """Transposed WMMA layout with ``warps`` warps stacked along ``axis``."""
    bases = []
    for b in range(warps.bit_length() - 1):
        basis = [0] * rank
        basis[axis] = 1 << b
        bases.append(basis)
    return gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=bases,
        reg_bases=[],
        instr_shape=[16, 16, instr_k],
        rank=rank,
    )


@gluon.jit
def _band_index(n: gl.constexpr, axis: gl.constexpr, layout: gl.constexpr):
    """arange(n) along ``axis`` of a rank-3 tensor in ``layout``."""
    if axis == 0:
        index = gl.arange(0, n, layout=gl.SliceLayout(1, gl.SliceLayout(2, layout)))
        index = index[:, None, None]
    elif axis == 1:
        index = gl.arange(0, n, layout=gl.SliceLayout(0, gl.SliceLayout(2, layout)))
        index = index[None, :, None]
    else:
        index = gl.arange(0, n, layout=gl.SliceLayout(0, gl.SliceLayout(1, layout)))
        index = index[None, None, :]
    return index


@gluon.jit
def _mm_f32(
    lhs, rhs, layout: gl.constexpr, a_layout: gl.constexpr, b_layout: gl.constexpr
):
    acc = gl.zeros(lhs.shape, gl.float32, layout)
    return cdna5.wmma(
        gl.convert_layout(lhs, a_layout), gl.convert_layout(rhs, b_layout), acc
    )


@gluon.jit
def _shift_bands(
    diagonal, s: gl.constexpr, NB: gl.constexpr, BC: gl.constexpr, layout: gl.constexpr
):
    """The [NB * BC, BC] blocks in LDS ``diagonal`` moved down ``s`` bands, as [NB, BC, BC].

    Bands below s are zero.
    """
    band = _band_index(NB, 0, layout)
    shifted = gl.zeros([NB, BC, BC], gl.float32, layout)
    for b in gl.static_range(s, NB):
        part = diagonal.slice((b - s) * BC, BC, dim=0).load(gl.SliceLayout(0, layout))
        shifted = gl.where(band == b, part[None, :, :], shifted)
    return shifted


@gluon.jit(launch_metadata=_prefill_launch_metadata)
def gluon_kda_paged_prefill_prepare_gfx1250(
    q,
    k,
    v,
    raw_g,
    raw_beta,
    a_log,
    dt_bias,
    qg,
    w,
    u,
    kg,
    aqk,
    decay,
    cu_seqlens,
    chunk_indices,
    beta_stride,
    SCALE: gl.constexpr,
    H: gl.constexpr,
    D: gl.constexpr,
    BT: gl.constexpr,
    BC: gl.constexpr,
    NW: gl.constexpr,
    HAS_LOWER_BOUND: gl.constexpr,
    LOWER_BOUND: gl.constexpr,
    PLANNED: gl.constexpr = False,
):
    """Everything the walk reads for one (chunk, head), in one program.

    The chunk is held as [NB, BC, D] bands, one per warp, so the band-local
    gate cumsum and every [BC, BC] block product run batched over bands. Akk
    never leaves registers: block (b, J) of every band comes from one batched
    WMMA per column band J, each band's diagonal block is inverted by repeated
    squaring, and the off-diagonal inverse blocks are built a diagonal at a
    time from band-shifted copies read back from LDS.

    ``PLANNED``: a capacity launch, whose chunk table ends in rows of -1
    past the live chunks.
    """
    NB: gl.constexpr = BT // BC
    LOG2E: gl.constexpr = 1.4426950408889634
    chunk = gl.program_id(0)
    head = gl.program_id(1)
    mb: gl.constexpr = _wmma_layout(NW, 0, 3)
    a3: gl.constexpr = gl.DotOperandLayout(0, mb, k_width=8)
    b3: gl.constexpr = gl.DotOperandLayout(1, mb, k_width=8)
    mf: gl.constexpr = _wmma_layout(NW, 0, 3, 4)
    af: gl.constexpr = gl.DotOperandLayout(0, mf, k_width=2)
    bf: gl.constexpr = gl.DotOperandLayout(1, mf, k_width=2)
    mma: gl.constexpr = _wmma_layout(NW, 0, 2)
    a_op: gl.constexpr = gl.DotOperandLayout(0, mma, k_width=8)
    b_op: gl.constexpr = gl.DotOperandLayout(1, mma, k_width=8)
    # [NB, D] per-band rows, with the bands in each thread.
    band_layout: gl.constexpr = gl.BlockedLayout([NB, 1], [1, 32], [1, NW], [1, 0])

    sequence = gl.load(chunk_indices + chunk * 2).to(gl.int32)
    if PLANNED:
        if sequence < 0:
            return
    a_log_val = gl.load(a_log + head).to(gl.float32)
    bias = gl.load(
        dt_bias
        + head * D
        + gl.arange(0, D, layout=gl.SliceLayout(0, gl.SliceLayout(1, bf)))
    ).to(gl.float32)[None, None, :]
    local_chunk = gl.load(chunk_indices + chunk * 2 + 1).to(gl.int32)
    begin = gl.load(cu_seqlens + sequence).to(gl.int32)
    token0 = local_chunk * BT
    rows_left = gl.load(cu_seqlens + sequence + 1).to(gl.int32) - begin - token0

    # Q, K, the raw gate and V arrive by TDM, which zero-fills rows past the
    # sequence. V stays in LDS as U's right-hand side.
    length = rows_left + token0
    head_base = (begin * H + head) * D
    tile_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[D, 8]], [BT, D], [1, 0]
    )
    g_smem = gl.allocate_shared_memory(raw_g.dtype.element_ty, [BT, D], tile_layout)
    q_smem = gl.allocate_shared_memory(q.dtype.element_ty, [BT, D], tile_layout)
    k_smem = gl.allocate_shared_memory(k.dtype.element_ty, [BT, D], tile_layout)
    value_rhs = gl.allocate_shared_memory(v.dtype.element_ty, [BT, D], tile_layout)
    cdna5.tdm.async_load(
        cdna5.tdm.make_tensor_descriptor(
            raw_g + head_base, (length, D), (H * D, 1), (BT, D), tile_layout
        ),
        [token0, 0],
        g_smem,
    )
    cdna5.tdm.async_load(
        cdna5.tdm.make_tensor_descriptor(
            q + head_base, (length, D), (H * D, 1), (BT, D), tile_layout
        ),
        [token0, 0],
        q_smem,
    )
    cdna5.tdm.async_load(
        cdna5.tdm.make_tensor_descriptor(
            k + head_base, (length, D), (H * D, 1), (BT, D), tile_layout
        ),
        [token0, 0],
        k_smem,
    )
    cdna5.tdm.async_load(
        cdna5.tdm.make_tensor_descriptor(
            v + head_base, (length, D), (H * D, 1), (BT, D), tile_layout
        ),
        [token0, 0],
        value_rhs,
    )

    # [NB, BC, D] tiles live in the FP32 WMMA result layout, a band per warp:
    # the in-band cumsum is a lower-triangular product, which yields it there.
    rate = gl.exp(a_log_val)
    beta_row = (
        gl.arange(0, NB, layout=gl.SliceLayout(1, gl.SliceLayout(2, mf)))[:, None] * BC
        + gl.arange(0, BC, layout=gl.SliceLayout(0, gl.SliceLayout(2, mf)))[None, :]
    )
    beta_mask = beta_row < rows_left
    beta_base = raw_beta + (begin + token0).to(gl.int64) * beta_stride + head
    beta = cdna5.buffer_load(
        beta_base,
        gl.minimum(beta_row, rows_left - 1) * beta_stride,
        mask=beta_mask,
        other=0.0,
    ).to(gl.float32)
    beta = gl.where(beta_mask, gl.fdiv(1.0, 1.0 + gl.exp(-beta)), 0.0)
    # The column betas, the per-band factors and Q's operand wait in LDS until
    # they are used: held in registers they would keep the kernel above 341
    # VGPRs, which fits only 2 programs per CU instead of 3.
    small_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    beta_smem = gl.allocate_shared_memory(gl.float32, [NB, BC], small_layout)
    beta_smem.store(beta)

    cdna5.tdm.async_wait(1)
    g_mask = _band_index(NB, 0, bf) * BC + _band_index(BC, 1, bf) < rows_left
    gate = g_smem.reshape([NB, BC, D]).load(bf).to(gl.float32)
    if HAS_LOWER_BOUND:
        slope = -rate * LOG2E
        gate = gl.fdiv(LOWER_BOUND, 1.0 + gl.exp2(gate * slope + slope * bias))
    else:
        x = gate + bias
        gate = -rate * (gl.maximum(x, 0.0) + gl.log(1.0 + gl.exp(-gl.abs(x))))
    gate = gl.where(g_mask, gate, 0.0)

    # G = pivot + in_band, in log2 units: each band's gate relative to the
    # token before it. exp(G) and exp(last - G) are split into a per-band
    # factor and exp(+-in_band), so no FP32 gate tile stays live.
    lower = gl.where(
        (_band_index(BC, 2, af) <= _band_index(BC, 1, af))
        & (_band_index(NB, 0, af) >= 0),
        LOG2E,
        0.0,
    )
    in_band = cdna5.wmma(lower, gate, gl.zeros([NB, BC, D], gl.float32, mf))
    band_total = gl.convert_layout(gl.sum(gate, axis=1), band_layout) * LOG2E
    pivot = gl.cumsum(band_total, 0) - band_total
    last = gl.sum(band_total, axis=0)
    gl.store(
        decay
        + ((begin // BT + sequence + local_chunk) * H + head) * D
        + gl.arange(0, D, layout=gl.SliceLayout(0, band_layout)),
        gl.exp2(last),
    )
    to_pivot = gl.allocate_shared_memory(gl.float32, [NB, D], small_layout)
    to_last = gl.allocate_shared_memory(gl.float32, [NB, D], small_layout)
    to_pivot.store(gl.exp2(pivot))
    to_last.store(gl.exp2(last[None, :] - pivot))

    # Rows decayed to their band's pivot (lhs) and columns lifted from it; a
    # bridge exp(pivot_b - pivot_J) on row band b's rows meets column band J.
    # Q's rows, K's rows and K's columns are formed one after the other
    # rather than interleaved by the scheduler.
    q_f = q_smem.reshape([NB, BC, D]).load(mf).to(gl.float32)
    q_f = q_f * gl.rsqrt(gl.sum(q_f * q_f, axis=2) + 1e-6)[:, :, None]
    rise = gl.exp2(in_band)
    q_rows = q_f * rise * SCALE
    # Qg, then Kg, leave through one LDS tile, each as one TDM store of whole
    # rows; the descriptor ends at the sequence, so rows past it are clipped.
    out_stage = gl.allocate_shared_memory(qg.dtype.element_ty, [BT, D], tile_layout)
    out_stage.store(
        gl.reshape(
            (q_rows * to_pivot.load(gl.SliceLayout(1, mf))[:, None, :]).to(
                qg.dtype.element_ty
            ),
            [BT, D],
        )
    )
    gl.barrier()
    cdna5.tdm.async_store(
        cdna5.tdm.make_tensor_descriptor(
            qg + head_base, (length, D), (H * D, 1), (BT, D), tile_layout
        ),
        [token0, 0],
        out_stage,
    )
    # The gate is in registers now, so its LDS holds Q's operand, and Q's and
    # K's hold W's right-hand side and the lifted columns, as bf16 whatever
    # the 16-bit input type.
    q_operand = g_smem.reinterpret(gl.bfloat16)
    q_operand.store(gl.reshape(q_rows.to(gl.bfloat16), [BT, D]))
    gl.amd.hint.sched_barrier()
    k_f = k_smem.reshape([NB, BC, D]).load(mf).to(gl.float32)
    k_f = k_f * gl.rsqrt(gl.sum(k_f * k_f, axis=2) + 1e-6)[:, :, None]
    k_rows = k_f * rise
    key_rhs = q_smem.reinterpret(gl.bfloat16)
    key_rhs.store(
        gl.reshape(
            (k_rows * to_pivot.load(gl.SliceLayout(1, mf))[:, None, :]).to(gl.bfloat16),
            [BT, D],
        )
    )
    k_lhs = gl.convert_layout(k_rows.to(gl.bfloat16), a3)
    gl.amd.hint.sched_barrier()
    fall = gl.exp2(-in_band)
    k_cols = k_f * fall
    # Tensor ops retire in order: once none is outstanding, Qg's store has
    # left the tile.
    cdna5.tdm.async_wait(0)
    gl.barrier()
    out_stage.store(
        gl.reshape(
            (k_cols * to_last.load(gl.SliceLayout(1, mf))[:, None, :]).to(
                kg.dtype.element_ty
            ),
            [BT, D],
        )
    )
    gl.barrier()
    cdna5.tdm.async_store(
        cdna5.tdm.make_tensor_descriptor(
            kg + head_base, (length, D), (H * D, 1), (BT, D), tile_layout
        ),
        [token0, 0],
        out_stage,
    )
    lifted = k_smem.reinterpret(gl.bfloat16)
    lifted.store(gl.reshape(k_cols.to(gl.bfloat16), [BT, D]))
    # out_stage stays live until w_stage reuses it below, so Kg's TDM store
    # overlaps the J loop and matrix inversion instead of stalling here.
    gl.barrier()

    block_row = _band_index(NB, 0, mb) * BC + _band_index(BC, 1, mb)
    block_col = _band_index(BC, 2, mb)
    block_beta = gl.convert_layout(beta, gl.SliceLayout(2, mb))[:, :, None]
    band_mb = _band_index(NB, 0, mb)
    aqk_base = ((begin + token0) * H + head) * BT
    aqk_offsets = gl.minimum(block_row, rows_left - 1) * (H * BT) + block_col
    aqk_mask = block_row < rows_left
    pivot_band = gl.arange(0, NB, layout=gl.SliceLayout(1, band_layout))[:, None]
    q_lhs = q_operand.reshape([NB, BC, D]).load(a3)
    n0 = gl.zeros([NB, BC, BC], gl.float32, mb)
    n1 = gl.zeros([NB, BC, BC], gl.float32, mb)
    n2 = gl.zeros([NB, BC, BC], gl.float32, mb)
    n3 = gl.zeros([NB, BC, BC], gl.float32, mb)
    for J in gl.static_range(NB):
        pivot_J = gl.sum(gl.where(pivot_band == J, pivot, 0.0), axis=0)
        # Clamped where b < J, whose blocks are masked anyway. The bridge
        # scales the shared column operand, once for both products.
        bridge = gl.exp2(gl.minimum(pivot - pivot_J[None, :], 0.0))
        bridge = gl.convert_layout(bridge, gl.SliceLayout(2, b3))[:, :, None]
        column_band = (
            lifted.slice(J * BC, BC, dim=0).permute([1, 0]).load(gl.SliceLayout(0, b3))
        )
        rhs = (column_band.to(gl.float32)[None, :, :] * bridge).to(gl.bfloat16)
        akk = cdna5.wmma(k_lhs, rhs, gl.zeros([NB, BC, BC], gl.float32, mb))
        aqk_block = cdna5.wmma(q_lhs, rhs, gl.zeros([NB, BC, BC], gl.float32, mb))
        column = J * BC + block_col
        cdna5.buffer_store(
            gl.where(block_row >= column, aqk_block, 0.0).to(aqk.dtype.element_ty),
            aqk + aqk_base + J * BC,
            aqk_offsets,
            mask=aqk_mask,
        )
        akk = gl.where(block_row > column, -block_beta * akk, 0.0)
        n0 = gl.where(band_mb == J, akk, n0)
        n1 = gl.where(band_mb == J + 1, akk, n1)
        n2 = gl.where(band_mb == J + 2, akk, n2)
        n3 = gl.where(band_mb == J + 3, akk, n3)
        # Overlapping the bands' products would cost occupancy.
        gl.amd.hint.sched_barrier()

    # Diagonal blocks: (I - N)^-1 = (I + N)(I + N^2)(I + N^4)(I + N^8).
    n0 = gl.convert_layout(n0, mf)
    power = _mm_f32(n0, n0, mf, af, bf)
    x0 = n0 + gl.where(_band_index(BC, 1, mf) == _band_index(BC, 2, mf), 1.0, 0.0)
    x0 += _mm_f32(x0, power, mf, af, bf)
    power = _mm_f32(power, power, mf, af, bf)
    x0 += _mm_f32(x0, power, mf, af, bf)
    power = _mm_f32(power, power, mf, af, bf)
    x0 += _mm_f32(x0, power, mf, af, bf)

    # Off-diagonals X_{b, b-d} = X_bb sum_s N_{b, b-s} X_{b-s, b-d}, with
    # X_{b-s, b-d} diagonal d - s shifted down s bands. N_{b, b-s} is zero for
    # b < s, so so is diagonal d below band d.
    n1 = gl.convert_layout(n1, af)
    n2 = gl.convert_layout(n2, af)
    n3 = gl.convert_layout(n3, af)
    diagonal_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    diagonal0 = gl.allocate_shared_memory(gl.float32, [BT, BC], diagonal_layout)
    diagonal1 = gl.allocate_shared_memory(gl.float32, [BT, BC], diagonal_layout)
    diagonal2 = gl.allocate_shared_memory(gl.float32, [BT, BC], diagonal_layout)
    diagonal0.store(gl.reshape(x0, [BT, BC]))
    zero = gl.zeros([NB, BC, BC], gl.float32, mf)
    acc = cdna5.wmma(n1, _shift_bands(diagonal0, 1, NB, BC, bf), zero)
    x1 = _mm_f32(x0, acc, mf, af, bf)
    diagonal1.store(gl.reshape(x1, [BT, BC]))
    acc = cdna5.wmma(n1, _shift_bands(diagonal1, 1, NB, BC, bf), zero)
    acc = cdna5.wmma(n2, _shift_bands(diagonal0, 2, NB, BC, bf), acc)
    x2 = _mm_f32(x0, acc, mf, af, bf)
    diagonal2.store(gl.reshape(x2, [BT, BC]))
    acc = cdna5.wmma(n1, _shift_bands(diagonal2, 1, NB, BC, bf), zero)
    acc = cdna5.wmma(n2, _shift_bands(diagonal1, 2, NB, BC, bf), acc)
    acc = cdna5.wmma(n3, _shift_bands(diagonal0, 3, NB, BC, bf), acc)
    x3 = _mm_f32(x0, acc, mf, af, bf)

    # The inverse by column band, times diag(beta): band b of column band J is
    # diagonal b - J. Then W and U are plain [BT, BT] x [BT, D] products.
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
        column_beta = beta_smem.slice(J, 1, dim=0).load(gl.SliceLayout(1, mf))
        block = block * column_beta[:, None, :]
        inverse.slice(J * BC, BC, dim=1).store(
            gl.reshape(block.to(gl.bfloat16), [BT, BC])
        )
    # Wait for Kg's TDM store to leave out_stage before reusing it as w_stage,
    # and issue W's TDM store before computing U so the store overlaps U's WMMA.
    cdna5.tdm.async_wait(0)
    gl.barrier()
    inverse_a = inverse.load(a_op)
    BN: gl.constexpr = 32
    zero_flat = gl.zeros([BT, BN], gl.float32, mma)
    w_stage = out_stage.reinterpret(w.dtype.element_ty)
    u_stage = gl.allocate_shared_memory(u.dtype.element_ty, [BT, D], tile_layout)
    for n in gl.static_range(D // BN):
        w_tile = cdna5.wmma(
            inverse_a, key_rhs.slice(n * BN, BN, dim=1).load(b_op), zero_flat
        )
        w_stage.slice(n * BN, BN, dim=1).store(w_tile.to(w.dtype.element_ty))
    gl.barrier()
    cdna5.tdm.async_store(
        cdna5.tdm.make_tensor_descriptor(
            w + head_base, (length, D), (H * D, 1), (BT, D), tile_layout
        ),
        [token0, 0],
        w_stage,
    )
    for n in gl.static_range(D // BN):
        value = value_rhs.slice(n * BN, BN, dim=1).load(b_op).to(gl.bfloat16)
        u_tile = cdna5.wmma(inverse_a, value, zero_flat)
        u_stage.slice(n * BN, BN, dim=1).store(u_tile.to(u.dtype.element_ty))
    gl.barrier()
    cdna5.tdm.async_store(
        cdna5.tdm.make_tensor_descriptor(
            u + head_base, (length, D), (H * D, 1), (BT, D), tile_layout
        ),
        [token0, 0],
        u_stage,
    )
    cdna5.tdm.async_wait(0)


@gluon.jit
def _decay_row(
    begin, sequence, head, H: gl.constexpr, K: gl.constexpr, BT: gl.constexpr
):
    """Offset of a sequence's first chunk row in the per-chunk decay table.

    begin // BT + sequence + local_chunk is distinct for every chunk of every
    sequence and stays below T // BT + 2 * N, so the table needs no chunk
    offsets.
    """
    return ((begin // BT + sequence) * H + head) * K


@gluon.constexpr_function
def _walk_ring_layout(rows, cols):
    """Padded LDS image of a [rows, cols] bf16 ring slot."""
    return gl.PaddedSharedLayout.with_identity_for([[cols, 8]], [rows, cols], [1, 0])


@gluon.jit
def _walk_issue(
    w_desc,
    u_desc,
    kg_desc,
    q_desc,
    a_desc,
    w_ring,
    u_ring,
    kg_ring,
    q_ring,
    a_ring,
    slot,
    token0,
    value0,
    WRITE_OUTPUT: gl.constexpr,
    pred=1,
):
    """Start one chunk's TDM copies into ring ``slot``.

    The descriptors end at the sequence (and U's at V), and TDM zero-fills
    past them, so the walk needs no row masks and transfer rows read no U.
    A predicated-off chunk issues no copy but still counts for the waits.
    """
    cdna5.tdm.async_load(w_desc, [token0, 0], w_ring.index(slot), pred=pred)
    cdna5.tdm.async_load(kg_desc, [token0, 0], kg_ring.index(slot), pred=pred)
    if WRITE_OUTPUT:
        cdna5.tdm.async_load(q_desc, [token0, 0], q_ring.index(slot), pred=pred)
        cdna5.tdm.async_load(a_desc, [token0, 0], a_ring.index(slot), pred=pred)
    cdna5.tdm.async_load(u_desc, [token0, value0], u_ring.index(slot), pred=pred)


@gluon.jit
def _walk_chunks(
    state,
    w,
    u,
    kg,
    qg,
    aqk,
    decay,
    output,
    begin,
    length,
    sequence,
    head,
    chunk_lo,
    chunk_hi,
    value0,
    H: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
    WRITE_OUTPUT: gl.constexpr,
    RING: gl.constexpr,
):
    """Carry ``BV`` state rows from ``value0`` across chunks [chunk_lo, chunk_hi).

    Per chunk, with S the [BV, K] rows:

    ``v = U^T - S W^T``
    ``o = Qg S^T + Aqk v^T``   (WRITE_OUTPUT)
    ``S = exp(bg_last) S + v Kg``

    Each warp owns 16 whole state rows, so S and v stay in registers, where
    they are register-trivial conversions of the WMMA result. W, Kg, U, Qg
    and Aqk arrive by TDM through a ``RING``-slot LDS ring, ``RING - 1``
    chunks ahead of the one being walked.
    """
    state_layout: gl.constexpr = _wmma_layout(NW, 0, 2)
    a_op: gl.constexpr = gl.DotOperandLayout(0, state_layout, k_width=8)
    b_op: gl.constexpr = gl.DotOperandLayout(1, state_layout, k_width=8)
    # The output, token-major with warps along value columns, so its stores
    # run along V and S^T and v^T are register-trivial B operands.
    out_layout: gl.constexpr = _wmma_layout(NW, 1, 2)
    out_a: gl.constexpr = gl.DotOperandLayout(0, out_layout, k_width=8)
    out_b: gl.constexpr = gl.DotOperandLayout(1, out_layout, k_width=8)
    key_layout: gl.constexpr = _walk_ring_layout(BT, K)
    u_layout: gl.constexpr = _walk_ring_layout(BT, BV)
    key_base = (begin * H + head) * K
    value_base = (begin * H + head) * V
    w_desc = cdna5.tdm.make_tensor_descriptor(
        w + key_base, (length, K), (H * K, 1), (BT, K), key_layout
    )
    kg_desc = cdna5.tdm.make_tensor_descriptor(
        kg + key_base, (length, K), (H * K, 1), (BT, K), key_layout
    )
    u_desc = cdna5.tdm.make_tensor_descriptor(
        u + value_base, (length, V), (H * V, 1), (BT, BV), u_layout
    )
    w_ring = gl.allocate_shared_memory(gl.bfloat16, [RING, BT, K], key_layout)
    kg_ring = gl.allocate_shared_memory(gl.bfloat16, [RING, BT, K], key_layout)
    u_ring = gl.allocate_shared_memory(gl.bfloat16, [RING, BT, BV], u_layout)
    OUT_SLOTS: gl.constexpr = RING - 1
    if WRITE_OUTPUT:
        a_layout: gl.constexpr = _walk_ring_layout(BT, BT)
        q_desc = cdna5.tdm.make_tensor_descriptor(
            qg + key_base, (length, K), (H * K, 1), (BT, K), key_layout
        )
        a_desc = cdna5.tdm.make_tensor_descriptor(
            aqk + (begin * H + head) * BT, (length, BT), (H * BT, 1), (BT, BT), a_layout
        )
        q_ring = gl.allocate_shared_memory(gl.bfloat16, [RING, BT, K], key_layout)
        a_ring = gl.allocate_shared_memory(gl.bfloat16, [RING, BT, BT], a_layout)
        out_ring = gl.allocate_shared_memory(
            output.dtype.element_ty, [OUT_SLOTS, BT, BV], u_layout
        )
    else:
        q_desc = w_desc
        a_desc = w_desc
        q_ring = w_ring
        a_ring = w_ring
        out_ring = w_ring

    keys = gl.arange(0, K, layout=gl.SliceLayout(0, state_layout))
    decay_base = _decay_row(begin, sequence, head, H, K, BT)

    OPS_PER_CHUNK: gl.constexpr = 6 if WRITE_OUTPUT else 3
    for lead in gl.static_range(RING - 1):
        _walk_issue(
            w_desc,
            u_desc,
            kg_desc,
            q_desc,
            a_desc,
            w_ring,
            u_ring,
            kg_ring,
            q_ring,
            a_ring,
            lead,
            (chunk_lo + lead) * BT,
            value0,
            WRITE_OUTPUT,
            (chunk_lo + lead < chunk_hi).to(gl.int32),
        )
        # Keep the TDM FIFO stride constant across iterations with a clipped
        # zero-row store per lead past the first.
        if WRITE_OUTPUT and lead > 0:
            cdna5.tdm.async_store(
                cdna5.tdm.make_tensor_descriptor(
                    output + value_base, (length, V), (H * V, 1), (BT, BV), u_layout
                ),
                [length, value0],
                out_ring.index(0),
            )
    chunk_decay = cdna5.buffer_load(decay + decay_base, chunk_lo * (H * K) + keys)
    for local_chunk in range(chunk_lo, chunk_hi):
        token0 = local_chunk * BT
        slot = (local_chunk - chunk_lo) % RING
        # Wait for this chunk's copies (and the output store from OUT_SLOTS
        # chunks ago) before reusing their slots.
        cdna5.tdm.async_wait((RING - 2) * OPS_PER_CHUNK)
        ahead = local_chunk + RING - 1
        _walk_issue(
            w_desc,
            u_desc,
            kg_desc,
            q_desc,
            a_desc,
            w_ring,
            u_ring,
            kg_ring,
            q_ring,
            a_ring,
            (slot + RING - 1) % RING,
            ahead * BT,
            value0,
            WRITE_OUTPUT,
            (ahead < chunk_hi).to(gl.int32),
        )
        # The row after a sequence's last chunk is still inside the table.
        next_decay = cdna5.buffer_load(
            decay + decay_base, (local_chunk + 1) * (H * K) + keys
        )

        state_bf16 = state.to(gl.bfloat16)
        state_a = gl.convert_layout(state_bf16, a_op)
        w_t = w_ring.index(slot).permute([1, 0]).load(b_op)
        zero = gl.zeros([BV, BT], gl.float32, state_layout)
        u_t = u_ring.index(slot).permute([1, 0]).load(state_layout)
        v = (u_t.to(gl.float32) - cdna5.wmma(state_a, w_t, zero)).to(gl.bfloat16)
        v_a = gl.convert_layout(v, a_op)
        if WRITE_OUTPUT:
            # o = Qg S^T + Aqk v^T; the producer zero-fills Aqk above the diagonal.
            out = cdna5.wmma(
                q_ring.index(slot).load(out_a),
                gl.convert_layout(gl.permute(state_bf16, [1, 0]), out_b),
                gl.zeros([BT, BV], gl.float32, out_layout),
            )
            out = cdna5.wmma(
                a_ring.index(slot).load(out_a),
                gl.convert_layout(gl.permute(v, [1, 0]), out_b),
                out,
            )
        kg_tile = kg_ring.index(slot).load(b_op)
        state = cdna5.wmma(v_a, kg_tile, state * chunk_decay[None, :])
        chunk_decay = next_decay
        if WRITE_OUTPUT:
            out_slot = (local_chunk - chunk_lo) % OUT_SLOTS
            out_ring.index(out_slot).store(out.to(output.dtype.element_ty))
            gl.barrier()
            cdna5.tdm.async_store(
                cdna5.tdm.make_tensor_descriptor(
                    output + value_base, (length, V), (H * V, 1), (BT, BV), u_layout
                ),
                [token0, value0],
                out_ring.index(out_slot),
            )
    # The predicated-off copies past the walk are still counted.
    cdna5.tdm.async_wait(0)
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
    state_layout: gl.constexpr = _wmma_layout(NW, 0, 2)
    rows = value0 + gl.arange(0, BV, layout=gl.SliceLayout(1, state_layout))
    keys = gl.arange(0, K, layout=gl.SliceLayout(0, state_layout))
    offsets = rows[:, None] * K + keys[None, :]
    return offsets, (rows[:, None] < V) & (keys[None, :] < K), rows, keys


@gluon.jit
def _walk_group_chunks(num_chunks, num_groups, group):
    """Chunks [lo, hi) of one time group: near-equal runs, the first ones a chunk longer."""
    base = num_chunks // num_groups
    extra = num_chunks % num_groups
    lo = group * base + gl.minimum(group, extra)
    hi = lo + base + (group < extra).to(gl.int32)
    return lo, hi


@gluon.jit(launch_metadata=_prefill_launch_metadata, do_not_specialize=("num_groups",))
def gluon_kda_paged_prefill_state_walk_gfx1250(
    w,
    u,
    kg,
    qg,
    aqk,
    decay,
    initial_state,
    output,
    final_state,
    group_entry,
    cu_seqlens,
    num_groups,
    plan,
    H: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
    FROM_GROUP_ENTRY: gl.constexpr,
    RING: gl.constexpr,
    PLANNED: gl.constexpr = False,
    VARIANT: gl.constexpr = 0,
):
    """Walk one (row block, sequence, head, time group) and write its output.

    Unsplit, the single group walks from the initial state. Split, each group
    starts from its ``group_entry`` state, which the summary and chain kernels
    produce. The last group writes the final state.

    ``PLANNED``: a capacity launch reads the time groups from ``plan`` and
    walks only if ``plan`` selects its ``VARIANT`` and the program's
    sequence is live (``plan[2]`` live planes).
    """
    value0 = gl.program_id(0) * BV
    sequence_head = gl.program_id(1)
    group = gl.program_id(2)
    if PLANNED:
        if gl.load(plan + 1) != VARIANT or sequence_head >= gl.load(plan + 2):
            return
        num_groups = gl.load(plan)
        if group >= num_groups:
            return
    sequence = sequence_head // H
    head = sequence_head % H
    begin = gl.load(cu_seqlens + sequence).to(gl.int32)
    length = gl.load(cu_seqlens + sequence + 1).to(gl.int32) - begin
    chunk_lo, chunk_hi = _walk_group_chunks(gl.cdiv(length, BT), num_groups, group)
    plane = sequence_head.to(gl.int64) * (V * K)
    if FROM_GROUP_ENTRY and group != 0:
        start = (
            group_entry + (group * gl.num_programs(1)).to(gl.int64) * (V * K) + plane
        )
    else:
        start = initial_state + plane
    state_layout: gl.constexpr = _wmma_layout(NW, 0, 2)
    state_smem_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[K, 4]], [BV, K], [1, 0]
    )
    init_smem = gl.allocate_shared_memory(gl.float32, [BV, K], state_smem_layout)
    cdna5.tdm.async_load(
        cdna5.tdm.make_tensor_descriptor(
            start, (V, K), (K, 1), (BV, K), state_smem_layout
        ),
        [value0, 0],
        init_smem,
    )
    cdna5.tdm.async_wait(0)
    gl.barrier()
    state = init_smem.load(state_layout)
    gl.barrier()
    state = _walk_chunks(
        state,
        w,
        u,
        kg,
        qg,
        aqk,
        decay,
        output,
        begin,
        length,
        sequence,
        head,
        chunk_lo,
        chunk_hi,
        value0,
        H,
        K,
        V,
        BT,
        BV,
        NW,
        True,
        RING,
    )
    if group == num_groups - 1:
        final_smem = gl.allocate_shared_memory(gl.float32, [BV, K], state_smem_layout)
        gl.barrier()
        final_smem.store(state)
        gl.barrier()
        cdna5.tdm.async_store(
            cdna5.tdm.make_tensor_descriptor(
                final_state + plane, (V, K), (K, 1), (BV, K), state_smem_layout
            ),
            [value0, 0],
            final_smem,
        )
        cdna5.tdm.async_wait(0)


@gluon.jit(launch_metadata=_prefill_launch_metadata, do_not_specialize=("num_groups",))
def gluon_kda_paged_prefill_group_summary_gfx1250(
    w,
    u,
    kg,
    decay,
    initial_state,
    group_entry,
    group_b,
    group_m,
    cu_seqlens,
    num_groups,
    plan,
    H: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
    RING: gl.constexpr,
    PLANNED: gl.constexpr = False,
    VARIANT: gl.constexpr = 0,
):
    """Summarize one time group of a split walk as ``S_out = S_in M + B``.

    A chunk maps the state affinely, ``S' = S (D - W^T Kg) + U^T Kg``, so a
    run of chunks composes to ``S_in M + B``. Rows [0, V) start at zero and
    give B; transfer rows [V, V + K) start as the identity, read no U, and
    give M. Group 0 knows its entry, the initial state: it copies it to
    ``group_entry[0]`` and walks it, value rows only, into ``group_entry[1]``.
    The last group needs no summary and is not launched.

    ``PLANNED``: as the walk's.
    """
    value0 = gl.program_id(0) * BV
    sequence_head = gl.program_id(1)
    group = gl.program_id(2)
    if PLANNED:
        if gl.load(plan + 1) != VARIANT or sequence_head >= gl.load(plan + 2):
            return
        num_groups = gl.load(plan)
        if group >= num_groups - 1:
            return
    if group == 0 and value0 >= V:
        return
    sequence = sequence_head // H
    head = sequence_head % H
    begin = gl.load(cu_seqlens + sequence).to(gl.int32)
    length = gl.load(cu_seqlens + sequence + 1).to(gl.int32) - begin
    chunk_lo, chunk_hi = _walk_group_chunks(gl.cdiv(length, BT), num_groups, group)
    _, _, rows, keys = _state_rows(value0, K, V, BV, NW)
    planes = gl.num_programs(1)
    plane = sequence_head.to(gl.int64) * (V * K)
    group_plane = (group * planes).to(gl.int64) * (V * K) + plane
    state_layout: gl.constexpr = _wmma_layout(NW, 0, 2)
    if group == 0:
        init_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[K, 4]], [BV, K], [1, 0]
        )
        init_smem = gl.allocate_shared_memory(gl.float32, [BV, K], init_layout)
        cdna5.tdm.async_load(
            cdna5.tdm.make_tensor_descriptor(
                initial_state + plane, (V, K), (K, 1), (BV, K), init_layout
            ),
            [value0, 0],
            init_smem,
        )
        cdna5.tdm.async_wait(0)
        gl.barrier()
        state = init_smem.load(state_layout)
        gl.barrier()
    else:
        state = gl.where(rows[:, None] - V == keys[None, :], 1.0, 0.0)
    state = _walk_chunks(
        state,
        w,
        u,
        kg,
        w,
        w,
        decay,
        w,
        begin,
        length,
        sequence,
        head,
        chunk_lo,
        chunk_hi,
        value0,
        H,
        K,
        V,
        BT,
        BV,
        NW,
        False,
        RING,
    )
    if group == 0:
        dest = group_entry + planes.to(gl.int64) * (V * K) + group_plane
    else:
        dest = group_b + group_plane
    if BV <= V:
        if value0 < V:
            f32_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
                [[K, 4]], [BV, K], [1, 0]
            )
            st_f32 = gl.allocate_shared_memory(gl.float32, [BV, K], f32_layout)
            gl.barrier()
            st_f32.store(state)
            gl.barrier()
            cdna5.tdm.async_store(
                cdna5.tdm.make_tensor_descriptor(
                    dest, (V, K), (K, 1), (BV, K), f32_layout
                ),
                [value0, 0],
                st_f32,
            )
            cdna5.tdm.async_wait(0)
        else:
            bf16_layout: gl.constexpr = _walk_ring_layout(BV, K)
            st_bf16 = gl.allocate_shared_memory(gl.bfloat16, [BV, K], bf16_layout)
            gl.barrier()
            st_bf16.store(state.to(group_m.dtype.element_ty))
            gl.barrier()
            m_ptr = group_m + (group * planes + sequence_head).to(gl.int64) * (K * K)
            cdna5.tdm.async_store(
                cdna5.tdm.make_tensor_descriptor(
                    m_ptr, (K, K), (K, 1), (BV, K), bf16_layout
                ),
                [value0 - V, 0],
                st_bf16,
            )
            cdna5.tdm.async_wait(0)
    else:
        state_v, state_m = gl.split(gl.permute(gl.reshape(state, [2, V, K]), [1, 2, 0]))
        f32_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[K, 4]], [V, K], [1, 0]
        )
        bf16_layout: gl.constexpr = _walk_ring_layout(K, K)
        st_f32 = gl.allocate_shared_memory(gl.float32, [V, K], f32_layout)
        st_bf16 = gl.allocate_shared_memory(gl.bfloat16, [K, K], bf16_layout)
        gl.barrier()
        st_f32.store(state_v)
        if group != 0:
            st_bf16.store(state_m.to(group_m.dtype.element_ty))
        gl.barrier()
        cdna5.tdm.async_store(
            cdna5.tdm.make_tensor_descriptor(dest, (V, K), (K, 1), (V, K), f32_layout),
            [0, 0],
            st_f32,
        )
        if group != 0:
            m_ptr = group_m + (group * planes + sequence_head).to(gl.int64) * (K * K)
            cdna5.tdm.async_store(
                cdna5.tdm.make_tensor_descriptor(
                    m_ptr, (K, K), (K, 1), (K, K), bf16_layout
                ),
                [0, 0],
                st_bf16,
            )
        cdna5.tdm.async_wait(0)


@gluon.jit(launch_metadata=_prefill_launch_metadata, do_not_specialize=("num_groups",))
def gluon_kda_paged_prefill_chain_groups_gfx1250(
    group_entry,
    group_b,
    group_m,
    num_groups,
    plan,
    K: gl.constexpr,
    V: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
    PLANNED: gl.constexpr = False,
    VARIANT: gl.constexpr = 0,
):
    """Chain group summaries into entry states: ``entry[g + 1] = entry[g] M_g + B_g``.

    M and B arrive by TDM through an LDS ring a few groups ahead, and each
    produced entry state leaves by TDM through an output ring so the store
    overlaps the next step. M's B-operand reads run down columns, which global
    loads would split into 2-byte accesses.

    ``PLANNED``: as the walk's; two groups need no chain.
    """
    if PLANNED:
        if gl.load(plan + 1) != VARIANT or gl.program_id(1) >= gl.load(plan + 2):
            return
        num_groups = gl.load(plan)
        if num_groups <= 2:
            return
    RING: gl.constexpr = 4
    OUT_SLOTS: gl.constexpr = RING - 1
    layout: gl.constexpr = _wmma_layout(NW, 1, 2)
    a_op: gl.constexpr = gl.DotOperandLayout(0, layout, k_width=8)
    b_op: gl.constexpr = gl.DotOperandLayout(1, layout, k_width=8)
    m_layout: gl.constexpr = _walk_ring_layout(K, K)
    b_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[K, 4]], [BV, K], [1, 0]
    )
    m_ring = gl.allocate_shared_memory(gl.bfloat16, [RING, K, K], m_layout)
    b_ring = gl.allocate_shared_memory(gl.float32, [RING, BV, K], b_layout)
    e_ring = gl.allocate_shared_memory(gl.float32, [OUT_SLOTS, BV, K], b_layout)
    value0 = gl.program_id(0) * BV
    sequence_head = gl.program_id(1)
    planes = gl.num_programs(1)
    # Prefetches past the last group read rows past the table, which TDM
    # zero-fills; dummy stores target row ``total_rows`` so TDM clips them.
    total_rows = num_groups * planes * V
    m_desc = cdna5.tdm.make_tensor_descriptor(
        group_m, (num_groups * planes * K, K), (K, 1), (K, K), m_layout
    )
    b_desc = cdna5.tdm.make_tensor_descriptor(
        group_b, (total_rows, K), (K, 1), (BV, K), b_layout
    )
    e_desc = cdna5.tdm.make_tensor_descriptor(
        group_entry, (total_rows, K), (K, 1), (BV, K), b_layout
    )
    cdna5.tdm.async_load(
        e_desc, [(planes + sequence_head) * V + value0, 0], e_ring.index(0)
    )
    cdna5.tdm.async_wait(0)
    gl.barrier()
    state = e_ring.index(0).load(layout)
    gl.barrier()
    for lead in gl.static_range(RING - 1):
        plane = (lead + 1) * planes + sequence_head
        cdna5.tdm.async_load(m_desc, [plane * K, 0], m_ring.index(lead))
        cdna5.tdm.async_load(b_desc, [plane * V + value0, 0], b_ring.index(lead))
        if lead > 0:
            cdna5.tdm.async_store(e_desc, [total_rows, 0], e_ring.index(0))
    for group in range(1, num_groups - 1):
        slot = (group - 1) % RING
        # Wait for this group's M, B pair and the entry store OUT_SLOTS ago.
        cdna5.tdm.async_wait(3 * (RING - 2))
        ahead = (group + RING - 1) * planes + sequence_head
        cdna5.tdm.async_load(
            m_desc, [ahead * K, 0], m_ring.index((slot + RING - 1) % RING)
        )
        cdna5.tdm.async_load(
            b_desc, [ahead * V + value0, 0], b_ring.index((slot + RING - 1) % RING)
        )
        state = cdna5.wmma(
            gl.convert_layout(state.to(gl.bfloat16), a_op),
            m_ring.index(slot).load(b_op),
            b_ring.index(slot).load(layout),
        )
        entry_slot = (group - 1) % OUT_SLOTS
        e_ring.index(entry_slot).store(state)
        gl.barrier()
        next_plane = (group + 1) * planes + sequence_head
        cdna5.tdm.async_store(
            e_desc, [next_plane * V + value0, 0], e_ring.index(entry_slot)
        )
    cdna5.tdm.async_wait(0)


def launch_gluon_kda_paged_prefill_gfx1250(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_raw: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    lower_bound: float | None,
    cu_seqlens_cpu: torch.Tensor | None = None,
    capacity=None,
    chunk_plans: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run chunk-parallel KDA prefill on packed GFX1250 inputs.

    Args:
        q: Packed queries with shape ``[1,T,H,K]``.
        k: Packed keys with shape ``[1,T,H,K]``.
        v: Packed values with shape ``[1,T,H,V]``.
        g_raw: Raw per-key-channel gates with shape ``[1,T,H,K]``.
        beta_logits: Raw delta coefficients with shape ``[1,T,H]``.
        A_log: Per-head log decay with shape ``[H]``.
        dt_bias: Per-head, per-key-channel gate bias with shape ``[H,K]``.
        initial_state: Initial V-major state ``[N,H,V,K]`` (value-major,
            matching the gfx1250 decode recurrent-state pool layout).
        cu_seqlens: Packed-sequence prefix sums with shape ``[N+1]``.
        lower_bound: Optional lower bound used by the safe decay gate.
        cu_seqlens_cpu: Host copy of ``cu_seqlens``, from which the chunk
            schedule is planned once per forward. Without it, ``cu_seqlens``
            is read back on every call.
        capacity: A ``KdaPrefillCapacity``, the graph planning bounds: ``T``
            is its token capacity and ``N`` its sequence count. The schedule
            is then planned on the device from ``cu_seqlens`` as the host
            plans it, over the first ``capacity.live_sequences[0]``
            sequences when that device count is given (the rest are request
            padding, which this launch neither walks nor stores), so the
            launch can be captured; its launches are sized for the bucket's
            largest schedule and programs past the live one exit.
        chunk_plans: Scratch shared only within one captured forward.
            Each distinct set of boundaries and live count must stay
            unchanged across its layers. Omit for a standalone launch.

    Returns:
        The packed output ``[1,T,H,V]`` and final state ``[N,H,V,K]``.
    """
    tensors = (q, k, v, g_raw, beta_logits, A_log, dt_bias, initial_state)
    if not all(tensor.is_cuda for tensor in tensors):
        raise ValueError("gfx1250 Gluon KDA prefill requires GPU tensors")
    if q.ndim != 4 or q.shape[0] != 1:
        raise ValueError("gfx1250 Gluon KDA prefill requires packed [1,T,H,K] inputs")
    if q.shape != k.shape or q.shape != g_raw.shape:
        raise ValueError("q, k, and raw_g must have identical shapes")
    if v.ndim != 4 or v.shape[:3] != q.shape[:3]:
        raise ValueError("v must match q through the head dimension")
    if beta_logits.shape != q.shape[:-1]:
        raise ValueError("beta_logits must have shape [1,T,H]")
    if initial_state.ndim != 4:
        raise ValueError("initial_state must use the V-major [N,H,V,K] layout")

    q = q[0].contiguous()
    k = k[0].contiguous()
    v = v[0].contiguous()
    g_raw = g_raw[0].contiguous()
    # The model's betas are a column slice of its input projection; the
    # prepare kernel reads them through their token stride.
    beta_logits = beta_logits[0]
    if beta_logits.stride(-1) != 1:
        beta_logits = beta_logits.contiguous()
    heads, key_dim = q.shape[1:]
    value_dim = v.shape[-1]
    if initial_state.shape[1:] != (heads, value_dim, key_dim):
        raise ValueError("initial_state must have shape [N,H,V,K]")
    if key_dim != 128 or value_dim != 128:
        raise ValueError("gfx1250 Gluon KDA prefill currently specializes K=V=128")
    cu_seqlens = cu_seqlens.to(device=q.device).contiguous()
    if cu_seqlens.numel() - 1 != initial_state.shape[0]:
        raise ValueError("cu_seqlens and initial_state must describe the same batch")

    chunk_size = _CHUNK_SIZE
    total_tokens = q.shape[0]
    num_sequences = cu_seqlens.numel() - 1
    plan = None
    if capacity is not None:
        if (capacity.token_capacity, capacity.num_sequences) != (
            total_tokens,
            num_sequences,
        ):
            raise ValueError("the capacity must describe the packed rows and sequences")
        live = getattr(capacity, "live_sequences", None)
        if chunk_plans is None:
            plan, chunk_indices = _plan_capacity_launch(
                cu_seqlens, live, num_sequences, total_tokens, heads, key_dim, value_dim
            )
        else:
            # Keep the boundary tensors themselves as identity keys. The
            # first layer records the planner, so each replay computes the
            # map again from the new lengths in the input buffers.
            key = (cu_seqlens, live, total_tokens, heads, torch.cuda.current_stream())
            if key not in chunk_plans:
                chunk_plans[key] = _plan_capacity_launch(
                    cu_seqlens,
                    live,
                    num_sequences,
                    total_tokens,
                    heads,
                    key_dim,
                    value_dim,
                )
            plan, chunk_indices = chunk_plans[key]
    else:
        if cu_seqlens_cpu is None:
            cu_seqlens_cpu = cu_seqlens.cpu()
        elif cu_seqlens_cpu.shape != cu_seqlens.shape:
            raise ValueError("cu_seqlens_cpu must mirror cu_seqlens")
        chunk_indices = _chunk_indices(cu_seqlens_cpu, chunk_size, q.device)
    num_chunks = chunk_indices.shape[0]

    qg = torch.empty_like(q, dtype=torch.bfloat16)
    w = torch.empty_like(k, dtype=torch.bfloat16)
    kg = torch.empty_like(k, dtype=torch.bfloat16)
    u = torch.empty_like(v, dtype=torch.bfloat16)
    aqk = torch.empty(
        total_tokens, heads, chunk_size, device=q.device, dtype=torch.bfloat16
    )
    # Each chunk's exp(bg_last), one row per chunk at the rows _decay_row assigns.
    decay = torch.empty(
        total_tokens // chunk_size + 2 * num_sequences,
        heads,
        key_dim,
        device=q.device,
        dtype=torch.float32,
    )
    gluon_kda_paged_prefill_prepare_gfx1250[(num_chunks, heads)](
        q,
        k,
        v,
        g_raw,
        beta_logits,
        A_log.contiguous(),
        dt_bias.view(heads, key_dim).contiguous(),
        qg,
        w,
        u,
        kg,
        aqk,
        decay,
        cu_seqlens,
        chunk_indices,
        beta_logits.stride(0),
        key_dim**-0.5,
        H=heads,
        D=key_dim,
        BT=chunk_size,
        BC=_SUBCHUNK_SIZE,
        NW=_PREPARE_WARPS,
        HAS_LOWER_BOUND=lower_bound is not None,
        LOWER_BOUND=0.0 if lower_bound is None else lower_bound,
        PLANNED=plan is not None,
        num_warps=_PREPARE_WARPS,
    )
    initial_state = initial_state.contiguous()
    output = torch.empty_like(v)
    final_state = torch.empty_like(initial_state)
    _launch_state_walk(
        w=w,
        u=u,
        kg=kg,
        qg=qg,
        aqk=aqk,
        decay=decay,
        initial_state=initial_state,
        output=output,
        final_state=final_state,
        cu_seqlens=cu_seqlens,
        num_sequences=num_sequences,
        heads=heads,
        num_chunks=num_chunks,
        key_dim=key_dim,
        value_dim=value_dim,
        chunk_size=chunk_size,
        plan=plan,
    )
    return output.unsqueeze(0), final_state


@functools.cache
def _num_cus(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


# The latest plan: [cu_seqlens_cpu, device, chunk_size, chunk_indices].
_latest_plan: list = []


def _chunk_indices(
    cu_seqlens_cpu: torch.Tensor, chunk_size: int, device: torch.device
) -> torch.Tensor:
    """``[chunks, 2]`` int32 ``(sequence, local_chunk)`` pairs on ``device``.

    Built on the host from ``cu_seqlens_cpu`` and uploaded without blocking.
    The metadata builder makes the host bounds fresh per batch, never writes
    them in place, and hands the same tensor to every layer of a forward, so
    the latest plan is reused by tensor identity.
    """
    if cu_seqlens_cpu.device.type != "cpu" or cu_seqlens_cpu.dim() != 1:
        raise ValueError("cu_seqlens_cpu must be a 1-D host tensor")
    device = torch.device(device)
    if _latest_plan:
        bounds, plan_device, plan_chunk_size, indices = _latest_plan
        if (
            bounds is cu_seqlens_cpu
            and plan_device == device
            and plan_chunk_size == chunk_size
        ):
            return indices
    bounds = cu_seqlens_cpu.to(torch.int64)
    chunks = (bounds[1:] - bounds[:-1] + chunk_size - 1) // chunk_size
    sequence = torch.repeat_interleave(torch.arange(chunks.numel()), chunks)
    first = torch.repeat_interleave(torch.cumsum(chunks, 0) - chunks, chunks)
    local = torch.arange(sequence.numel()) - first
    host = torch.stack([sequence, local], 1).to(torch.int32).pin_memory()
    indices = host.to(device, non_blocking=True)
    _latest_plan[:] = [cu_seqlens_cpu, device, chunk_size, indices]
    return indices


def _scan_groups(
    num_sequences: int, heads: int, num_chunks: int, block_value: int, value_dim: int
) -> int:
    """Time groups per sequence, so few long sequences still fill the GPU."""
    chunks_per_sequence = num_chunks // max(num_sequences, 1)
    planes = num_sequences * heads * (value_dim // block_value)
    cus = _num_cus(torch.cuda.current_device())
    groups = min(cus // planes, chunks_per_sequence // 4, 32)
    # Short sequences whose unsplit walk already fills the GPU skip the split.
    unsplit_fills = num_sequences * heads * (value_dim // 32) >= 3 * cus // 4
    if (
        chunks_per_sequence < 24
        or groups < 4
        or (unsplit_fills and chunks_per_sequence < 48)
    ):
        return 1
    return groups


# LDS a walk's chunk ring may take. A walk step mostly waits for its chunk's
# copies, so the ring holds as many chunks ahead as fit.
_WALK_RING_BYTES = 280 * 1024
_WALK_RING_MAX = 4


def _walk_ring(
    chunk_size: int, key_dim: int, block_value: int, write_output: bool
) -> int:
    """Slots of a walk's chunk ring: its bf16 tiles, rows padded by 8."""

    def tile(columns: int) -> int:
        return chunk_size * (columns + 8) * 2

    slot = 2 * tile(key_dim) + tile(block_value)
    if write_output:
        out_tile = tile(block_value)
        slot += tile(key_dim) + tile(chunk_size)
        # Include the (ring - 1)-slot output staging ring in the LDS budget.
        slots = (_WALK_RING_BYTES + out_tile) // (slot + out_tile)
        return max(2, min(_WALK_RING_MAX, slots))
    return max(2, min(3, _WALK_RING_BYTES // slot))


def _walk_plan(
    num_sequences: int,
    heads: int,
    num_chunks: int,
    key_dim: int,
    value_dim: int,
    cus: int,
) -> tuple[int, int, int, int]:
    """A batch's walk: its time groups, the walk's row block and warps, and
    the group summary's row block (0 when unsplit)."""
    planes = num_sequences * heads
    # When the split runs out of chunks before CUs, its walk takes half-width
    # row blocks, which walk a chunk faster.
    chunk_limited = num_chunks // max(num_sequences, 1) // 4 < cus // planes
    split_block = value_dim // 2 if chunk_limited else value_dim
    groups = _scan_groups(num_sequences, heads, num_chunks, split_block, value_dim)
    if groups == 1:
        # The narrowest row block that still keeps every program on its own
        # CU, with a warp per 16 rows.
        block = value_dim
        for width in (32, 64):
            if planes * (value_dim // width) <= cus:
                block = width
                break
        return 1, block, max(block // 16, 2), 0
    # A summary walks value rows and transfer rows; it halves its row block,
    # down to 16 rows per warp, while that still fits on the CUs.
    summary_block = value_dim + key_dim
    while (
        summary_block > 64
        and 2 * planes * (groups - 1) * (value_dim + key_dim) // summary_block <= cus
    ):
        summary_block //= 2
    return groups, split_block, 8 if split_block == value_dim else 4, summary_block


@functools.cache
def _capacity_variants(
    num_sequences: int,
    heads: int,
    max_chunks: int,
    key_dim: int,
    value_dim: int,
    cus: int,
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int, int, int], ...]]:
    """The walks a capacity launch of ``num_sequences`` slots takes.

    Only the time groups, and so whether the walk splits, move the walk's
    bits; its row blocks and warps do not. So one unsplit walk serves every
    unsplit plan, with the row block the host picks when every slot is
    live, and one split walk every split plan, with the row blocks of the
    plan with the most time groups.

    Returns, per live sequence count and live chunk count up to
    ``max_chunks`` (row ``(live - 1) * (max_chunks + 1) + chunks``), its time
    groups and walk (0 unsplit, 1 split), and per walk its row block, warps,
    summary row block (0 unsplit) and most time groups.
    """
    unsplit = _walk_plan(num_sequences, heads, num_sequences, key_dim, value_dim, cus)
    if unsplit[0] != 1:
        unsplit = (1, value_dim, value_dim // 16, 0)
    table, split = [], None
    for live in range(1, num_sequences + 1):
        # Live sequences hold a chunk each at least and fit the token rows.
        most_chunks = max_chunks - num_sequences + live
        for num_chunks in range(max_chunks + 1):
            plan = _walk_plan(
                live,
                heads,
                min(max(num_chunks, live), most_chunks),
                key_dim,
                value_dim,
                cus,
            )
            if plan[0] > 1 and (split is None or plan[0] > split[0]):
                split = plan
            table.append((plan[0], int(plan[0] > 1)))
    walks = [(*unsplit[1:], 1)]
    if split is not None:
        walks.append((*split[1:], split[0]))
    return tuple(table), tuple(walks)


# Device copies of the _capacity_variants tables, by their arguments and device.
_capacity_tables: dict = {}


@triton.jit
def _kda_capacity_plan_kernel(
    cu_seqlens,
    live_sequences,
    table,
    chunk_indices,
    plan,
    N: tl.constexpr,
    H: tl.constexpr,
    MAX_CHUNKS: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_LIVE: tl.constexpr,
):
    """A capacity launch's plan from its live sequences (the first
    ``live_sequences[0]``, else all N): the chunk table _chunk_indices builds
    on the host, rows of -1 past the live chunks, and in ``plan`` the walk's
    time groups and variant from ``table`` and its live planes."""
    if HAS_LIVE:
        live = tl.load(live_sequences).to(tl.int32)
    else:
        live = N
    seqs = tl.arange(0, BLOCK_N)
    live_seq = seqs < live
    begin = tl.load(cu_seqlens + seqs, mask=live_seq, other=0).to(tl.int32)
    end = tl.load(cu_seqlens + seqs + 1, mask=live_seq, other=0).to(tl.int32)
    chunks = tl.where(live_seq, (end - begin + BT - 1) // BT, 0)
    last = tl.cumsum(chunks, 0)
    total = tl.sum(chunks, 0)
    c = tl.arange(0, BLOCK_C)
    sequence = tl.sum((last[None, :] <= c[:, None]).to(tl.int32), 1)
    first = tl.sum(
        tl.where(seqs[None, :] == sequence[:, None], (last - chunks)[None, :], 0), 1
    )
    live_chunk = c < total
    tl.store(
        chunk_indices + c * 2, tl.where(live_chunk, sequence, -1), mask=c < MAX_CHUNKS
    )
    tl.store(
        chunk_indices + c * 2 + 1,
        tl.where(live_chunk, c - first, -1),
        mask=c < MAX_CHUNKS,
    )
    row = (live - 1) * (MAX_CHUNKS + 1) + total
    tl.store(plan, tl.load(table + row * 2))
    tl.store(plan + 1, tl.load(table + row * 2 + 1))
    tl.store(plan + 2, live * H)


def _plan_capacity_launch(
    cu_seqlens: torch.Tensor,
    live_sequences: torch.Tensor | None,
    num_sequences: int,
    total_tokens: int,
    heads: int,
    key_dim: int,
    value_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A capacity launch's device plan (time groups, walk variant, live
    planes) and its chunk table, ``ceil(T / BT) + N - 1`` rows."""
    device = cu_seqlens.device
    max_chunks = -(-total_tokens // _CHUNK_SIZE) + num_sequences - 1
    cus = _num_cus(
        torch.cuda.current_device() if device.index is None else device.index
    )
    key = (num_sequences, heads, max_chunks, key_dim, value_dim, cus)
    table = _capacity_tables.get((key, device))
    if table is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "a KDA prefill capacity runs once before its graph is captured"
            )
        rows, _ = _capacity_variants(*key)
        table = torch.tensor(rows, dtype=torch.int32).to(device)
        _capacity_tables[key, device] = table
    chunk_indices = torch.empty((max_chunks, 2), dtype=torch.int32, device=device)
    plan = torch.empty(3, dtype=torch.int32, device=device)
    _kda_capacity_plan_kernel[(1,)](
        cu_seqlens,
        live_sequences,
        table,
        chunk_indices,
        plan,
        N=num_sequences,
        H=heads,
        MAX_CHUNKS=max_chunks,
        BT=_CHUNK_SIZE,
        BLOCK_N=triton.next_power_of_2(num_sequences),
        BLOCK_C=triton.next_power_of_2(max_chunks),
        HAS_LIVE=live_sequences is not None,
    )
    return plan, chunk_indices


def _launch_state_walk(
    *,
    w: torch.Tensor,
    u: torch.Tensor,
    kg: torch.Tensor,
    qg: torch.Tensor,
    aqk: torch.Tensor,
    decay: torch.Tensor,
    initial_state: torch.Tensor,
    output: torch.Tensor,
    final_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_sequences: int,
    heads: int,
    num_chunks: int,
    key_dim: int,
    value_dim: int,
    chunk_size: int,
    plan: torch.Tensor | None = None,
) -> None:
    """Walk the chunk recurrence into ``output`` and ``final_state``.

    When too few sequences would idle the GPU, each sequence is split into
    time groups: every group is summarized at once, the summaries are chained
    into each group's entry state, and every group is then walked at once.

    With a capacity ``plan``, ``num_chunks`` is the bucket's chunk bound and
    every walk that bound admits is launched for its largest time groups;
    the one the plan selects runs.
    """
    planes = num_sequences * heads
    cus = _num_cus(torch.cuda.current_device())
    common = dict(
        H=heads, K=key_dim, V=value_dim, BT=chunk_size, num_stages=1, waves_per_eu=1
    )
    walk_args = (w, u, kg, qg, aqk, decay, initial_state, output, final_state)

    def walk(block, warps, group_entry, groups, **planned) -> None:
        gluon_kda_paged_prefill_state_walk_gfx1250[
            (value_dim // block, planes, groups)
        ](
            *walk_args,
            group_entry,
            cu_seqlens,
            groups,
            plan,
            BV=block,
            NW=warps,
            FROM_GROUP_ENTRY=groups > 1,
            RING=_walk_ring(chunk_size, key_dim, block, True),
            num_warps=warps,
            # The backend defaults to coexec only up to four warps.
            llvm_fn_attrs="amdgpu-sched-strategy=coexec",
            **common,
            **planned,
        )

    def summarize(block, group_entry, group_b, group_m, groups, **planned) -> None:
        gluon_kda_paged_prefill_group_summary_gfx1250[
            ((value_dim + key_dim) // block, planes, groups - 1)
        ](
            w,
            u,
            kg,
            decay,
            initial_state,
            group_entry,
            group_b,
            group_m,
            cu_seqlens,
            groups,
            plan,
            BV=block,
            NW=4,
            RING=_walk_ring(chunk_size, key_dim, block, False),
            num_warps=4,
            **common,
            **planned,
        )
        if groups > 2:
            chain_warps = min(8, key_dim // 16)
            gluon_kda_paged_prefill_chain_groups_gfx1250[(value_dim // 16, planes)](
                group_entry,
                group_b,
                group_m,
                groups,
                plan,
                K=key_dim,
                V=value_dim,
                BV=16,
                NW=chain_warps,
                num_warps=chain_warps,
                **planned,
            )

    def group_buffers(groups) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        group_entry = torch.empty(
            (groups, planes, value_dim, key_dim),
            dtype=torch.float32,
            device=initial_state.device,
        )
        group_m = torch.empty(
            (groups, planes, key_dim, key_dim),
            dtype=torch.bfloat16,
            device=initial_state.device,
        )
        return group_entry, torch.empty_like(group_entry), group_m

    if plan is None:
        groups, block, warps, summary_block = _walk_plan(
            num_sequences, heads, num_chunks, key_dim, value_dim, cus
        )
        if groups == 1:
            walk(block, warps, initial_state, 1)
            return
        buffers = group_buffers(groups)
        summarize(summary_block, *buffers, groups)
        walk(block, warps, buffers[0], groups)
        return
    _, variants = _capacity_variants(
        num_sequences, heads, num_chunks, key_dim, value_dim, cus
    )
    most = max((v[3] for v in variants if v[2]), default=1)
    buffers = group_buffers(most) if most > 1 else None
    for variant, (block, warps, summary_block, groups) in enumerate(variants):
        planned = dict(PLANNED=True, VARIANT=variant)
        if not summary_block:
            walk(block, warps, initial_state, 1, **planned)
            continue
        summarize(summary_block, *buffers, groups, **planned)
        walk(block, warps, buffers[0], groups, **planned)


__all__ = ["launch_gluon_kda_paged_prefill_gfx1250"]
