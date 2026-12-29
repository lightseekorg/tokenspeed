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

"""128-key tiles of native-FP8 sparse MLA for AMD GFX950 (512 latent and 64
RoPE dims): the staging layouts, gather and per-tile products that the
union-tile prefill core (``union_prefill.py``) and the 128-key-tile decode
core (``attention.py``) share.

A program holds 32 query-head rows (the M of a 32x32x64 FP8 MFMA block) and
stages ``TILE_K`` = 128 selected keys at a time in LDS. Its four waves split
the keys for the score product and the value columns for the value product,
so every staged byte is read once per product; the probabilities pass
between the two through LDS, each wave's row maxima too (one barrier), and
the row sums stay per wave until the end. The ops README describes the
cores built on it and their schedules.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon, tl
from tokenspeed_kernel_amd.ops.gfx950.attention._common import (
    FP8_PROBABILITY_LOG2_SCALE,
    _mfma_unscaled_fp8,
)


@gluon.constexpr_function
def _klora_shared_layout(D_V, TILE_K, PAD):
    """The staged keys' 512 latent bytes in rows, a ``PAD``-byte pad after
    every two rows, and keys c and c + 16 of each 32 in adjacent rows.

    One gather instruction fills two adjacent rows (1 KB) from 64 lanes.
    The 32x32 score product reads 16 bytes of 16 consecutive keys at a time
    and the value product 8 bytes of 8 consecutive keys: with a 16-byte pad,
    1040 bytes apart, they fall in distinct banks (plain rows 512 bytes
    apart share banks). A 16x16 score product's reads take keys n..n + 3
    and n + 12..n + 15 with keys n + 4..n + 11 16 bytes further, which a
    32-byte pad spreads instead."""
    assert D_V == 512 and TILE_K % 32 == 0
    key_bases = [[0, 16], [0, 1], [0, 2], [0, 4], [0, 8]]
    key_bases += [[0, 1 << b] for b in range(5, TILE_K.bit_length() - 1)]
    dim_bases = [[1 << b, 0] for b in range(D_V.bit_length() - 1)]
    return gl.PaddedSharedLayout(
        [[2 * D_V, PAD]], dim_bases + key_bases, [], [D_V, TILE_K]
    )


@gluon.constexpr_function
def _klora_gather_layout(D_V, TILE_K):
    """Registers of the latent gather matching ``_klora_shared_layout``: 16
    bytes a lane, 32 lanes a key, lanes 32-63 key c + 16, the four waves
    keys c + 1..3, the other key bits in registers."""
    assert D_V == 512 and TILE_K % 32 == 0
    return gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 4], [0, 8]]
        + [[0, 1 << b] for b in range(5, TILE_K.bit_length() - 1)],
        lane_bases=[[16, 0], [32, 0], [64, 0], [128, 0], [256, 0], [0, 16]],
        warp_bases=[[0, 1], [0, 2]],
        block_bases=[],
        shape=[D_V, TILE_K],
    )


@gluon.constexpr_function
def _krope_shared_layout(D_ROPE, TILE_K):
    """The staged keys' 64 RoPE bytes in rows, a 16-byte pad after every 16
    rows, rows ordered so 16 consecutive keys (one score-product read of 16
    bytes each) fall in four rows of four padded 1 KB chunks: distinct
    banks. Row bits 0-1 hold key bits 0-1, row bits 2-3 key bits 4-5, row
    bits 4-5 key bits 2-3."""
    assert D_ROPE == 64 and TILE_K % 64 == 0
    dim_bases = [[1 << b, 0] for b in range(6)]
    key_bases = [[0, 1], [0, 2], [0, 16], [0, 32], [0, 4], [0, 8]]
    key_bases += [[0, 1 << b] for b in range(6, TILE_K.bit_length() - 1)]
    return gl.PaddedSharedLayout(
        [[1024, 16]], dim_bases + key_bases, [], [D_ROPE, TILE_K]
    )


@gluon.constexpr_function
def _krope_gather_layout(D_ROPE, TILE_K):
    """Registers of the RoPE gather matching ``_krope_shared_layout``: 16
    bytes a lane, four lanes a key, each wave instruction one padded 1 KB
    chunk."""
    assert D_ROPE == 64 and TILE_K % 64 == 0
    return gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0]]
        + [[0, 1 << b] for b in range(6, TILE_K.bit_length() - 1)],
        lane_bases=[[16, 0], [32, 0], [0, 1], [0, 2], [0, 16], [0, 32]],
        warp_bases=[[0, 4], [0, 8]],
        block_bases=[],
        shape=[D_ROPE, TILE_K],
    )


@gluon.jit
def _gather_kv_tile(
    dest, kv, kv_bytes, slots, stride_kv_t, dims, KV_INT64: gl.constexpr
):
    """Copy columns ``dims`` of the KV rows ``slots`` (all in the pool) into
    ``dest`` (``[dims, slots]``).

    A pool under 2**32 bytes takes buffer copies through a descriptor of the
    pool's ``kv_bytes`` with unsigned 32-bit offsets, computed in 32 bits:
    they stay below the pool's size. A larger pool takes 64-bit global
    copies with 64-bit offsets."""
    if KV_INT64:
        offs = slots[None, :].to(tl.int64) * stride_kv_t + dims[:, None].to(tl.int64)
        gl.amd.cdna4.async_copy.global_load_to_shared(dest, kv + offs)
    else:
        offs = slots[None, :].to(tl.uint32) * stride_kv_t.to(tl.uint32) + dims[
            :, None
        ].to(tl.uint32)
        gl.amd.cdna4.buffer.load_to_shared(
            dest, gl.amd.cdna4.buffer.make_buffer_descriptor(kv, kv_bytes), offs
        )


@gluon.jit
def _wave_row_sums(x):
    """Row sums of ``x`` (``[M, N]``, its columns split evenly over the
    waves) within each wave: ``[M, waves]``."""
    W: gl.constexpr = gl.num_warps()
    return gl.sum(gl.reshape(x, [x.shape[0], W, x.shape[1] // W]), axis=2)


@gluon.jit
def _q_operand(q, q_row_offs, mask_m, dim0, layout: gl.constexpr, WIDTH: gl.constexpr):
    offs_d = dim0 + gl.arange(0, WIDTH, layout=gl.SliceLayout(0, layout))
    return gl.amd.cdna4.buffer_load(
        ptr=q,
        offsets=(q_row_offs[:, None] + offs_d[None, :].to(tl.int64)).to(tl.int32),
        mask=mask_m[:, None],
        other=0.0,
    )


@gluon.constexpr_function
def _rows_all_waves_layout(BLOCK_M):
    """A row's four wave maxima in one lane, rows over lanes as the MFMA
    output's row slice."""
    assert BLOCK_M == 32
    return gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2]],
        lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 0]],
        warp_bases=[[0, 0], [0, 0]],
        block_bases=[],
        shape=[BLOCK_M, 4],
    )


@gluon.jit
def _attend_tile(
    q0,
    q1,
    q2,
    q3,
    q_rope,
    smem_klora,
    smem_krope,
    smem_probs,
    smem_max,
    member,
    scale_log2,
    m_i,
    l_part,
    acc0,
    acc1,
    acc2,
    acc3,
    mfma: gl.constexpr,
):
    """One staged tile's products and online softmax: the scores of the
    query block (``q0..q3`` latent phases and ``q_rope``, dot operands of
    ``mfma``) against the keys in ``smem_klora`` / ``smem_krope``, kept where
    ``member`` (``[32, TILE_K]``, or ``[1, TILE_K]`` for every row) is set,
    then the value product into the accumulators. Returns ``(m_i, l_part,
    acc0, acc1, acc2, acc3)``.

    Probabilities come out 2^8 larger for the FP8 value product, and the
    row sums (``l_part``, per wave) carry the same factor; ``exp2`` takes
    log2-scaled scores (``scale_log2``)."""
    BLOCK_M: gl.constexpr = smem_probs.shape[0]
    TILE_K: gl.constexpr = smem_probs.shape[1]
    PHASE: gl.constexpr = 128
    row_layout: gl.constexpr = gl.SliceLayout(1, mfma)
    dot_k: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=16)
    dot_p: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_v: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    rows_all_waves: gl.constexpr = _rows_all_waves_layout(BLOCK_M)
    # Operands load a step ahead of their MFMA, and the first value operand
    # during the softmax.
    k0 = smem_klora.slice(0, PHASE, 0).load(dot_k)
    k1 = smem_klora.slice(PHASE, PHASE, 0).load(dot_k)
    gl.amd.hint.sched_barrier()
    scores = _mfma_unscaled_fp8(
        q0, k0, gl.zeros([BLOCK_M, TILE_K], dtype=gl.float32, layout=mfma)
    )
    k2 = smem_klora.slice(2 * PHASE, PHASE, 0).load(dot_k)
    gl.amd.hint.sched_barrier()
    scores = _mfma_unscaled_fp8(q1, k1, scores)
    k3 = smem_klora.slice(3 * PHASE, PHASE, 0).load(dot_k)
    gl.amd.hint.sched_barrier()
    scores = _mfma_unscaled_fp8(q2, k2, scores)
    k_rope = smem_krope.load(dot_k)
    gl.amd.hint.sched_barrier()
    scores = _mfma_unscaled_fp8(q3, k3, scores)
    v0 = smem_klora.slice(0, PHASE, 0).permute([1, 0]).load(dot_v)
    gl.amd.hint.sched_barrier()
    scores = _mfma_unscaled_fp8(q_rope, k_rope, scores)

    scores = gl.where(member, scores * scale_log2, float("-inf"))
    # The row maxima across the waves: each wave's maxima through LDS, one
    # barrier.
    smem_max.store(gl.max(gl.reshape(scores, [BLOCK_M, 4, TILE_K // 4]), axis=2))
    m_new = gl.maximum(
        m_i,
        gl.convert_layout(
            gl.max(smem_max.load(rows_all_waves), axis=1),
            row_layout,
            assert_trivial=True,
        ),
    )
    shift = gl.where(m_new > float("-inf"), m_new, 0.0) - FP8_PROBABILITY_LOG2_SCALE
    alpha = gl.exp2(m_i - FP8_PROBABILITY_LOG2_SCALE - shift)
    probs = gl.exp2(scores - shift[:, None])
    l_part = l_part * gl.convert_layout(
        alpha, gl.SliceLayout(1, l_part.type.layout), assert_trivial=True
    )[:, None] + _wave_row_sums(probs)
    smem_probs.store(probs.to(smem_klora.dtype))
    probs_dot = smem_probs.load(dot_p)

    v1 = smem_klora.slice(PHASE, PHASE, 0).permute([1, 0]).load(dot_v)
    gl.amd.hint.sched_barrier()
    acc0 = _mfma_unscaled_fp8(probs_dot, v0, acc0 * alpha[:, None])
    v2 = smem_klora.slice(2 * PHASE, PHASE, 0).permute([1, 0]).load(dot_v)
    gl.amd.hint.sched_barrier()
    acc1 = _mfma_unscaled_fp8(probs_dot, v1, acc1 * alpha[:, None])
    v3 = smem_klora.slice(3 * PHASE, PHASE, 0).permute([1, 0]).load(dot_v)
    gl.amd.hint.sched_barrier()
    acc2 = _mfma_unscaled_fp8(probs_dot, v2, acc2 * alpha[:, None])
    acc3 = _mfma_unscaled_fp8(probs_dot, v3, acc3 * alpha[:, None])
    return m_new, l_part, acc0, acc1, acc2, acc3


@gluon.jit
def _store_rows(out, acc0, acc1, acc2, acc3, l_part, o_row, mask_m, mfma: gl.constexpr):
    """Store the accumulators normalized by their row sums (``l_part``) as
    ``out``'s dtype at element offsets ``o_row`` (int64 ``[32]``, one per
    MFMA row) plus the column, where ``mask_m``; rows without a live key
    store zeros. Returns the row sums ``l_i``."""
    PHASE: gl.constexpr = 128
    row_layout: gl.constexpr = gl.SliceLayout(1, mfma)
    key_layout: gl.constexpr = gl.SliceLayout(0, mfma)
    l_i = gl.convert_layout(gl.sum(l_part, axis=1), row_layout)
    has_keys = l_i > 0.0
    inv_l = gl.where(has_keys, 1.0 / gl.where(has_keys, l_i, 1.0), 0.0)
    offs_c = gl.arange(0, PHASE, layout=key_layout)
    o_offs = o_row[:, None] + offs_c[None, :].to(tl.int64)
    gl.amd.cdna4.buffer_store(
        stored_value=(acc0 * inv_l[:, None]).to(out.dtype.element_ty),
        ptr=out,
        offsets=o_offs.to(tl.int32),
        mask=mask_m[:, None],
    )
    gl.amd.cdna4.buffer_store(
        stored_value=(acc1 * inv_l[:, None]).to(out.dtype.element_ty),
        ptr=out,
        offsets=(o_offs + PHASE).to(tl.int32),
        mask=mask_m[:, None],
    )
    gl.amd.cdna4.buffer_store(
        stored_value=(acc2 * inv_l[:, None]).to(out.dtype.element_ty),
        ptr=out,
        offsets=(o_offs + 2 * PHASE).to(tl.int32),
        mask=mask_m[:, None],
    )
    gl.amd.cdna4.buffer_store(
        stored_value=(acc3 * inv_l[:, None]).to(out.dtype.element_ty),
        ptr=out,
        offsets=(o_offs + 3 * PHASE).to(tl.int32),
        mask=mask_m[:, None],
    )
    return l_i


@gluon.jit
def _natural_lse(m_i, l_i):
    """Natural-log LSE of the scaled scores from the log2 running maximum
    and the 2^8-scaled row sum: log2(sum 2^s) = m + log2(l) - 8; -inf for a
    row without live keys."""
    LN2: gl.constexpr = 0.6931471805599453
    has_keys = l_i > 0.0
    return gl.where(
        has_keys,
        (m_i + gl.log2(gl.where(has_keys, l_i, 1.0)) - FP8_PROBABILITY_LOG2_SCALE)
        * LN2,
        float("-inf"),
    )
