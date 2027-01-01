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

"""Selected-slot DSA Gluon kernels for AMD GFX950."""

from __future__ import annotations

import functools
import math
from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton
from tokenspeed_kernel_amd.launch_cache import cached_launch
from tokenspeed_kernel_amd.ops.gfx950._xcd import _remap_xcd
from tokenspeed_kernel_amd.ops.gfx950.attention._common import select_kv_splits
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.tile128 import (
    _attend_tile,
    _klora_gather_layout,
    _klora_shared_layout,
    _krope_gather_layout,
    _krope_shared_layout,
    _natural_lse,
    _q_operand,
    _store_rows,
    _wave_row_sums,
)

__all__ = [
    "gluon_dsa_decode_dcp_records_supported_gfx950",
    "gluon_dsa_decode_dcp_records_workspace_bytes_gfx950",
    "gluon_dsa_decode_projected_value_supported_gfx950",
    "launch_gluon_dsa_decode_dcp_records_gfx950",
    "launch_gluon_dsa_decode_gfx950",
    "launch_gluon_dsa_decode_projected_value_gfx950",
    "launch_gluon_dsa_prefill_gfx950",
]

_REGISTERED_TOPK_WIDTHS = (512, 1024, 2048, 2049, 2050, 2051)
_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_GFX950_COMPUTE_UNITS = 256
_GFX950_XCDS = 8
_GLM52_SINGLE_ROW_DECODE_SPLITS = 16
_LOG2E = 1.4426950408889634
# The value projection the grouped decode GEMM serves and the projected
# reduction repeats bit for bit: (heads, value_head_dim, kv_lora_rank).
_PROJECTED_VALUE_SHAPE = (12, 128, 512)
# LDS one projected-reduction program stages: its rows' split partials and
# its value columns.
_PROJECTED_VALUE_STAGE_BYTES = 128 * 1024
# Columns a row's FP8 scale covers in the projected reduction's optional FP8
# output (the token-group quantizer's group, the FP8 block-scale GEMM's K
# block).
_FP8_GROUP_COLUMNS = 128
# Rows past which the plain reduction then a library GEMM's projection is
# faster than the projected reduction, whose programs each re-read their
# head's value columns.
_PROJECTED_VALUE_MAX_ROWS = 256
# CTAs a projected decode over the dense core with native FP8 aims at: one a
# CU, and half as many again when the heads fill at most half of the 16-row
# MFMA block (their merge into the projection reads half the partials). More
# splits add partials for the merged projection to read and push its programs
# into a second wave.
_PROJECTED_TILE32_SPLIT_CTAS = 256


@gluon.constexpr_function
def _value_layout(
    NUM_WARPS: gl.constexpr,
):
    return gl.BlockedLayout([1, 1], [1, 64], [NUM_WARPS, 1], [1, 0])


@gluon.constexpr_function
def _value_output_layout(BLOCK_H: gl.constexpr):
    """Assign each lane two adjacent 16-column groups in ordinary registers."""

    return gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 16]],
        lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 4], [0, 8]],
        warp_bases=[[0, 32], [0, 64]],
        block_bases=[],
        shape=[BLOCK_H, 128],
    )


@gluon.constexpr_function
def _fp8_qlora_shared_layout(BLOCK_H, D_V):
    """The FP8 query's 512-byte head rows, heads h and h + 8 adjacent and a
    32-byte pad after each pair (one copy instruction's 1 KB). The score
    product reads 16 bytes of all 16 heads at a time; these fall in distinct
    banks, where consecutive heads two to a pad share them."""
    assert BLOCK_H == 16 and D_V == 512
    dim_bases = [[0, 1 << b] for b in range(D_V.bit_length() - 1)]
    head_bases = [[8, 0], [1, 0], [2, 0], [4, 0]]
    return gl.PaddedSharedLayout(
        [[2 * D_V, 32]], dim_bases + head_bases, [], [BLOCK_H, D_V]
    )


@gluon.constexpr_function
def _fp8_qlora_copy_layout(BLOCK_H, D_V):
    """Registers of the query copy matching ``_fp8_qlora_shared_layout``: 16
    bytes a lane, 32 lanes a head, lanes 32-63 head h + 8, the four waves
    heads h + 1..3, head h + 4 in registers."""
    assert BLOCK_H == 16 and D_V == 512
    return gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [4, 0]],
        lane_bases=[[0, 16], [0, 32], [0, 64], [0, 128], [0, 256], [8, 0]],
        warp_bases=[[1, 0], [2, 0]],
        block_bases=[],
        shape=[BLOCK_H, D_V],
    )


@gluon.constexpr_function
def _wave_heads_output_layout(BLOCK_H: gl.constexpr):
    """Each wave owns 16 heads and all 128 columns of a phase: the
    ordinary-register twin of the [4, 1] value-product MFMA layout."""

    return gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 16], [0, 32], [0, 64]],
        lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 4], [0, 8]],
        warp_bases=[[16, 0], [32, 0]],
        block_bases=[],
        shape=[BLOCK_H, 128],
    )


@gluon.jit
def _dense_score(
    q,
    kv,
    slots,
    valid,
    q_base,
    kv_dim: gl.constexpr,
    kv_lora_rank: gl.constexpr,
    qk_rope_head_dim: gl.constexpr,
    BLOCK_TOPK: gl.constexpr,
    layout: gl.constexpr,
):
    score = gl.full(
        [BLOCK_TOPK],
        value=0.0,
        dtype=gl.float32,
        layout=gl.SliceLayout(1, layout),
    )
    for dim in gl.static_range(0, kv_lora_rank):
        q_val = gl.load(q + q_base + dim).to(gl.float32)
        k_val = gl.load(
            kv + slots * kv_dim + dim,
            mask=valid,
            other=0.0,
        ).to(gl.float32)
        score += k_val * q_val
    for dim in gl.static_range(0, qk_rope_head_dim):
        q_val = gl.load(q + q_base + kv_lora_rank + dim).to(gl.float32)
        k_val = gl.load(
            kv + slots * kv_dim + kv_lora_rank + dim,
            mask=valid,
            other=0.0,
        ).to(gl.float32)
        score += k_val * q_val
    return score


@gluon.jit
def _packed_score(
    q,
    kv_fp8,
    kv_scale,
    kv_rope,
    slots,
    valid,
    q_base,
    row_bytes: gl.constexpr,
    kv_lora_rank: gl.constexpr,
    qk_rope_head_dim: gl.constexpr,
    BLOCK_TOPK: gl.constexpr,
    layout: gl.constexpr,
):
    score = gl.full(
        [BLOCK_TOPK],
        value=0.0,
        dtype=gl.float32,
        layout=gl.SliceLayout(1, layout),
    )
    for dim in gl.static_range(0, kv_lora_rank):
        q_val = gl.load(q + q_base + dim).to(gl.float32)
        k_val = gl.load(
            kv_fp8 + slots * row_bytes + dim,
            mask=valid,
            other=0.0,
        ).to(gl.float32)
        k_scale = gl.load(
            kv_scale + (slots * row_bytes + kv_lora_rank + (dim // 128) * 4) // 4,
            mask=valid,
            other=0.0,
        ).to(gl.float32)
        score += k_val * k_scale * q_val
    rope_base = (slots * row_bytes + kv_lora_rank + (kv_lora_rank // 128) * 4) // 2
    for dim in gl.static_range(0, qk_rope_head_dim):
        q_val = gl.load(q + q_base + kv_lora_rank + dim).to(gl.float32)
        k_val = gl.load(
            kv_rope + rope_base + dim,
            mask=valid,
            other=0.0,
        ).to(gl.float32)
        score += k_val * q_val
    return score


@gluon.jit
def _dsa_score_4x128(
    q_smem: gl.shared_memory_descriptor,
    kv_smem: gl.shared_memory_descriptor,
    q_layout: gl.constexpr,
    k_layout: gl.constexpr,
    score_layout: gl.constexpr,
    BLOCK_H: gl.constexpr,
    TILE_K: gl.constexpr,
):
    """Compute the 512-wide score product as four phase-local products."""

    phase: gl.constexpr = 128
    q0 = q_smem.slice(0, phase, 1).load(q_layout)
    k0 = kv_smem.slice(0, phase, 0).load(k_layout)
    scores = gl.zeros([BLOCK_H, TILE_K], dtype=gl.float32, layout=score_layout)
    scores = gl.amd.cdna4.mfma(q0, k0, scores)

    for phase_idx in gl.static_range(1, 4):
        q_phase = q_smem.slice(phase_idx * phase, phase, 1).load(q_layout)
        k_phase = kv_smem.slice(phase_idx * phase, phase, 0).load(k_layout)
        score_tile = gl.zeros([BLOCK_H, TILE_K], dtype=gl.float32, layout=score_layout)
        score_tile = gl.amd.cdna4.mfma(q_phase, k_phase, score_tile)
        scores += score_tile
    return scores


@gluon.jit
def _dsa_score_4x128_regs(
    q0,
    q1,
    q2,
    q3,
    kv_smem: gl.shared_memory_descriptor,
    k_layout: gl.constexpr,
    score_layout: gl.constexpr,
    BLOCK_H: gl.constexpr,
    TILE_K: gl.constexpr,
):
    """The 512-wide score product with the query phases already in registers."""

    phase: gl.constexpr = 128
    scores = gl.zeros([BLOCK_H, TILE_K], dtype=gl.float32, layout=score_layout)
    scores = gl.amd.cdna4.mfma(q0, kv_smem.slice(0, phase, 0).load(k_layout), scores)
    score_tile = gl.zeros([BLOCK_H, TILE_K], dtype=gl.float32, layout=score_layout)
    score_tile = gl.amd.cdna4.mfma(
        q1, kv_smem.slice(phase, phase, 0).load(k_layout), score_tile
    )
    scores += score_tile
    score_tile = gl.zeros([BLOCK_H, TILE_K], dtype=gl.float32, layout=score_layout)
    score_tile = gl.amd.cdna4.mfma(
        q2, kv_smem.slice(2 * phase, phase, 0).load(k_layout), score_tile
    )
    scores += score_tile
    score_tile = gl.zeros([BLOCK_H, TILE_K], dtype=gl.float32, layout=score_layout)
    score_tile = gl.amd.cdna4.mfma(
        q3, kv_smem.slice(3 * phase, phase, 0).load(k_layout), score_tile
    )
    scores += score_tile
    return scores


@gluon.jit
def _dsa_value_4x128(
    probs_smem: gl.shared_memory_descriptor,
    kv_smem: gl.shared_memory_descriptor,
    acc0,
    acc1,
    acc2,
    acc3,
    alpha,
    probs,
    p_layout: gl.constexpr,
    v_layout: gl.constexpr,
    acc_layout: gl.constexpr,
    output_layout: gl.constexpr,
    BLOCK_H: gl.constexpr,
    smem_dtype: gl.constexpr,
):
    """Rescale the running outputs and add four phase-local value products."""

    phase: gl.constexpr = 128
    fp8_max: gl.constexpr = 448.0 if smem_dtype == gl.float8e4nv else 1.0
    alpha_out = gl.convert_layout(alpha, gl.SliceLayout(1, output_layout))
    acc0 *= alpha_out[:, None]
    acc1 *= alpha_out[:, None]
    acc2 *= alpha_out[:, None]
    acc3 *= alpha_out[:, None]
    probs_smem.store((probs * fp8_max).to(smem_dtype))
    probs_dot = probs_smem.load(p_layout)

    v0 = kv_smem.slice(0, phase, 0).permute([1, 0]).load(v_layout)
    value_tile = gl.zeros([BLOCK_H, phase], dtype=gl.float32, layout=acc_layout)
    value_tile = gl.amd.cdna4.mfma(probs_dot, v0, value_tile)
    value_tile = gl.convert_layout(value_tile, output_layout, assert_trivial=True)
    acc0 += value_tile * (1.0 / fp8_max)

    v1 = kv_smem.slice(phase, phase, 0).permute([1, 0]).load(v_layout)
    value_tile = gl.zeros([BLOCK_H, phase], dtype=gl.float32, layout=acc_layout)
    value_tile = gl.amd.cdna4.mfma(probs_dot, v1, value_tile)
    value_tile = gl.convert_layout(value_tile, output_layout, assert_trivial=True)
    acc1 += value_tile * (1.0 / fp8_max)

    v2 = kv_smem.slice(2 * phase, phase, 0).permute([1, 0]).load(v_layout)
    value_tile = gl.zeros([BLOCK_H, phase], dtype=gl.float32, layout=acc_layout)
    value_tile = gl.amd.cdna4.mfma(probs_dot, v2, value_tile)
    value_tile = gl.convert_layout(value_tile, output_layout, assert_trivial=True)
    acc2 += value_tile * (1.0 / fp8_max)

    v3 = kv_smem.slice(3 * phase, phase, 0).permute([1, 0]).load(v_layout)
    value_tile = gl.zeros([BLOCK_H, phase], dtype=gl.float32, layout=acc_layout)
    value_tile = gl.amd.cdna4.mfma(probs_dot, v3, value_tile)
    value_tile = gl.convert_layout(value_tile, output_layout, assert_trivial=True)
    acc3 += value_tile * (1.0 / fp8_max)
    return acc0, acc1, acc2, acc3


@gluon.jit
def _dsa_online_softmax(
    scores, valid, mask_h, m_i, l_i, scale, HALF_SUMS: gl.constexpr
):
    """Update the shared online softmax, including empty selected rows.
    With ``HALF_SUMS`` a row sums each 16-key half first and then adds the two
    halves: the order of a layout whose waves split 32 keys."""

    scores = gl.where(valid[None, :] & mask_h[:, None], scores * scale, -float("inf"))
    m_new = gl.maximum(m_i, gl.max(scores, axis=1))
    safe_m_new = gl.where(m_new > -float("inf"), m_new, 0.0)
    alpha = gl.exp(m_i - safe_m_new)
    probs = gl.exp(scores - safe_m_new[:, None])
    if HALF_SUMS:
        rows: gl.constexpr = probs.shape[0]
        cols: gl.constexpr = probs.shape[1]
        halves = gl.sum(gl.reshape(probs, [rows, 2, cols // 2]), axis=2)
        row_sum = gl.convert_layout(gl.sum(halves, axis=1), l_i.type.layout)
        l_new = alpha * l_i + row_sum
    else:
        l_new = alpha * l_i + gl.sum(probs, axis=1)
    return probs, alpha, m_new, l_new


@gluon.jit
def _dsa_store_output(
    out,
    acc0,
    acc1,
    acc2,
    acc3,
    l_i,
    o_base,
    stride_o_h,
    hg_offset,
    num_heads,
    output_layout: gl.constexpr,
    BLOCK_H: gl.constexpr,
    stride_o_r,
    LOCAL_HEADS: gl.constexpr,
):
    """Normalize and store four output phases, keeping empty rows exactly zero.
    With ``LOCAL_HEADS`` head ``r * LOCAL_HEADS + h`` lands at rank ``r``'s
    local head ``h``, as DCP records hold them."""

    l_i_out = gl.convert_layout(l_i, gl.SliceLayout(1, output_layout))
    safe_l_i = gl.where(l_i_out > 0.0, l_i_out, 1.0)
    valid = l_i_out[:, None] > 0.0
    offs_h = hg_offset + gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, output_layout))
    offs_v = gl.arange(0, 128, layout=gl.SliceLayout(0, output_layout))
    if LOCAL_HEADS:
        o_row = (
            o_base
            + (offs_h // LOCAL_HEADS)[:, None].to(tl.int64) * stride_o_r
            + (offs_h % LOCAL_HEADS)[:, None].to(tl.int64) * stride_o_h
        )
    else:
        o_row = o_base + offs_h[:, None].to(tl.int64) * stride_o_h
    mask = (offs_h < num_heads)[:, None]
    if out.dtype.element_ty == gl.float32:
        inverse_l_i = gl.div_rn(1.0, safe_l_i)[:, None]
        acc0 = gl.where(valid, acc0 * inverse_l_i, 0.0)
        acc1 = gl.where(valid, acc1 * inverse_l_i, 0.0)
        acc2 = gl.where(valid, acc2 * inverse_l_i, 0.0)
        acc3 = gl.where(valid, acc3 * inverse_l_i, 0.0)
    else:
        acc0 = gl.where(valid, acc0 / safe_l_i[:, None], 0.0)
        acc1 = gl.where(valid, acc1 / safe_l_i[:, None], 0.0)
        acc2 = gl.where(valid, acc2 / safe_l_i[:, None], 0.0)
        acc3 = gl.where(valid, acc3 / safe_l_i[:, None], 0.0)
    gl.amd.cdna4.buffer_store(
        stored_value=acc0.to(out.dtype.element_ty),
        ptr=out,
        offsets=(o_row + offs_v[None, :].to(tl.int64)).to(tl.int32),
        mask=mask,
    )
    gl.amd.cdna4.buffer_store(
        stored_value=acc1.to(out.dtype.element_ty),
        ptr=out,
        offsets=(o_row + (128 + offs_v[None, :]).to(tl.int64)).to(tl.int32),
        mask=mask,
    )
    gl.amd.cdna4.buffer_store(
        stored_value=acc2.to(out.dtype.element_ty),
        ptr=out,
        offsets=(o_row + (256 + offs_v[None, :]).to(tl.int64)).to(tl.int32),
        mask=mask,
    )
    gl.amd.cdna4.buffer_store(
        stored_value=acc3.to(out.dtype.element_ty),
        ptr=out,
        offsets=(o_row + (384 + offs_v[None, :]).to(tl.int64)).to(tl.int32),
        mask=mask,
    )


@gluon.jit
def _copy_kv_to_shared(dest, kv, offsets, mask, KV_WIDE: gl.constexpr):
    """Copy cache elements at int64 ``offsets`` from ``kv`` to ``dest``,
    zeros where ``mask`` is false. A buffer copy reaches 2**32 bytes through
    uint32 offsets, so a cache spanning more takes 64-bit pointers
    (``KV_WIDE``)."""
    if KV_WIDE:
        gl.amd.cdna4.async_copy.global_load_to_shared(
            dest, kv + offsets, mask=mask, other=0.0
        )
    else:
        gl.amd.cdna4.buffer.load_to_shared(
            dest,
            gl.amd.cdna4.buffer.make_buffer_descriptor(kv, 0xFFFFFFFF),
            offsets.to(gl.uint32),
            mask=mask,
        )


def _kv_needs_wide_offsets(kv: torch.Tensor) -> bool:
    """Whether a byte offset into ``kv`` reaches 2**32, i.e.
    ``_copy_kv_to_shared``'s ``KV_WIDE``."""
    last = sum((size - 1) * stride for size, stride in zip(kv.shape, kv.stride()))
    return (last + 1) * kv.element_size() >= 2**32


def _dense_launch_metadata(grid, kernel, args):
    """Count a full selection per head group and one query per split."""
    rows, groups, splits = grid
    heads, topk = args["num_heads"], args["TOPK"]
    width = args["D_V"] + (args["D_ROPE"] if args["HAS_ROPE"] else 0)
    kv_bytes = rows * groups * topk * (width * args["kv"].element_size() + 4)
    head_bytes = (
        width * args["q"].element_size() + args["D_V"] * args["out"].element_size()
    )
    if args["SPLIT_KV"] or args["STORE_LSE"]:
        head_bytes += 4
    return {
        "name": kernel.name,
        "flops": 2 * rows * heads * topk * (width + args["D_V"]),
        "bytes": kv_bytes + rows * heads * splits * head_bytes,
    }


# The split count and LSE strides follow the batch; output strides stay
# 16-aligned. A mixed batch's decode rows read their top-k rows from its
# first decode row on, at any offset of the forward's workspace.
@cached_launch
@gluon.jit(
    launch_metadata=_dense_launch_metadata,
    do_not_specialize=(
        "stride_lse_t",
        "stride_lse_h",
        "stride_lse_s",
        "num_kv_splits",
        "stride_o_r",
        "stride_lse_r",
        "split_tiles",
    ),
    do_not_specialize_on_alignment=("topk_indices", "topk_lens"),
)
def _dsa_dense_mfma_kv_kernel(
    q,
    kv,
    topk_indices,
    topk_lens,
    out,
    partial_lse,
    stride_q_t: tl.int64,
    stride_q_h: tl.int64,
    # Head r * Q_LOCAL_HEADS + h of a rank-major query is at q[r, token, h];
    # a token-major query has Q_LOCAL_HEADS 0 and no rank stride. The query
    # strides stay specialized: the direct-to-LDS copy needs their 16-element
    # alignment, which every token count shares.
    stride_q_r: tl.int64,
    stride_kv_t: tl.int64,
    stride_o_t: tl.int64,
    stride_o_h: tl.int64,
    stride_o_s: tl.int64,
    stride_lse_t: tl.int64,
    stride_lse_h: tl.int64,
    stride_lse_s: tl.int64,
    stride_topk_t: tl.int64,
    scale: tl.float32,
    num_heads: tl.int32,
    num_kv_splits: tl.int32,
    # A rank-major query writes DCP records: every split's output and LSE
    # land rank-major (these rank strides) in a record-shaped workspace whose
    # split 0 is the records, and a row splits only into as many parts as
    # its live tiles fill split_tiles each (at most num_kv_splits). A row of
    # one split stores its record itself; the reduction merges the rest.
    stride_o_r: tl.int64,
    stride_lse_r: tl.int64,
    split_tiles: tl.int32,
    TOPK: gl.constexpr,
    BLOCK_H: gl.constexpr,
    TILE_K: gl.constexpr,
    D_V: gl.constexpr,
    D_ROPE: gl.constexpr,
    HAS_ROPE: gl.constexpr,
    CONVERT_INPUTS: gl.constexpr,
    NATIVE_FP8: gl.constexpr,
    NATIVE_E5M2: gl.constexpr,
    SPLIT_KV: gl.constexpr,
    STORE_LSE: gl.constexpr,
    Q_LOCAL_HEADS: gl.constexpr,
    O_UNIT: gl.constexpr,
    KV_WIDE: gl.constexpr,
):
    # Records rows are 514 elements apart: their strides arrive in O_UNIT
    # elements so the stores can still be proven 4-byte aligned.
    stride_o_t = stride_o_t * O_UNIT
    stride_o_h = stride_o_h * O_UNIT
    stride_o_s = stride_o_s * O_UNIT
    stride_o_r = stride_o_r * O_UNIT
    # CDNA4 exposes the FP8 MFMA at K=32. Keeping FP8 operands native halves
    # the score/value instruction count and avoids per-tile BF16 expansion.
    instr_k: gl.constexpr = 32 if NATIVE_FP8 else 16
    QK_K_WIDTH: gl.constexpr = 16 if NATIVE_FP8 else 8
    PV_K_WIDTH: gl.constexpr = 8 if NATIVE_FP8 else 4
    INPUT_VEC: gl.constexpr = 16 if NATIVE_FP8 else 8
    ROPE_LOAD_VEC: gl.constexpr = 4 if NATIVE_FP8 else 2
    SHARED_INTERVAL: gl.constexpr = 1024 if NATIVE_FP8 else 512
    SHARED_PADDING: gl.constexpr = 32 if NATIVE_FP8 else 16
    KV_STAGES: gl.constexpr = 1 if CONVERT_INPUTS else 2
    # 16 heads: split selected keys across the four waves and retain that
    # ownership through softmax and the probability store. Four waves cover
    # 64 key columns, so two of them repeat the score products of a 32-key
    # tile. 64 heads: each wave owns 16 heads and all keys instead, so no
    # score product repeats and the softmax stays inside the wave.
    gl.static_assert(BLOCK_H == 16 or BLOCK_H == 64)
    WAVE_HEADS: gl.constexpr = BLOCK_H == 64
    mfma_qk: gl.constexpr = gl.amd.cdna4.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, instr_k],
        transposed=True,
        warps_per_cta=[4, 1] if WAVE_HEADS else [1, 4],
    )
    mfma_s: gl.constexpr = gl.amd.cdna4.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, instr_k],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    softmax_layout: gl.constexpr = mfma_qk
    softmax_scalar_layout: gl.constexpr = gl.SliceLayout(1, softmax_layout)
    mfma_acc: gl.constexpr = gl.amd.cdna4.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, instr_k],
        transposed=True,
        warps_per_cta=[4, 1] if WAVE_HEADS else [1, 4],
        # Each wave owns two adjacent 16-column value-product tiles, or all
        # eight of its own heads.
        tiles_per_warp=[1, 8] if WAVE_HEADS else [1, 2],
    )

    # This ordinary-register layout is linearly identical to the [1, 4]
    # value-product MFMA layout above. Lane[0:4] select the 16 heads,
    # lane[4:6] select four-column fragments, and each wave owns one disjoint
    # 32-column partition. Keeping this as a non-MFMA encoding makes the four
    # persistent output fragments ordinary VGPR values across the key loop.
    # With 64 heads, the twin layout gives each wave its own 16 heads.
    blk_out_phase: gl.constexpr = (
        _wave_heads_output_layout(BLOCK_H)
        if WAVE_HEADS
        else _value_output_layout(BLOCK_H)
    )
    _qrope_tpw_k: gl.constexpr = min(64, D_ROPE // INPUT_VEC)
    _qrope_tpw_m: gl.constexpr = 64 // _qrope_tpw_k
    blk_qrope: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, INPUT_VEC],
        threads_per_warp=[_qrope_tpw_m, _qrope_tpw_k],
        warps_per_cta=[4, 1],
        order=[1, 0],
    )
    _krope_tpw_m: gl.constexpr = min(64, D_ROPE // ROPE_LOAD_VEC)
    _krope_tpw_n: gl.constexpr = 64 // _krope_tpw_m
    blk_krope: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[ROPE_LOAD_VEC, 1],
        threads_per_warp=[_krope_tpw_m, _krope_tpw_n],
        warps_per_cta=[1, 4],
        order=[0, 1],
    )
    if NATIVE_FP8:
        # One copy instruction fills a pair of 512-byte rows: query heads h
        # and h + 8, or keys c and c + 16 (tile128's order), with a 32-byte
        # pad after each pair. The 16x16 score product's operand reads (16
        # bytes of 16 heads or keys) then fall in distinct banks, where
        # consecutive rows two to a pad share them.
        blk_qlora: gl.constexpr = _fp8_qlora_copy_layout(BLOCK_H, D_V)
        sh_qlora: gl.constexpr = _fp8_qlora_shared_layout(BLOCK_H, D_V)
        blk_klora: gl.constexpr = _klora_gather_layout(D_V, TILE_K)
        sh_klora: gl.constexpr = _klora_shared_layout(D_V, TILE_K, 32)
    else:
        _qlora_tpw_k: gl.constexpr = min(64, D_V // INPUT_VEC)
        blk_qlora: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, INPUT_VEC],
            threads_per_warp=[64 // _qlora_tpw_k, _qlora_tpw_k],
            warps_per_cta=[4, 1],
            order=[1, 0],
        )
        sh_qlora: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[SHARED_INTERVAL, SHARED_PADDING]],
            [BLOCK_H, D_V],
            [1, 0],
        )
        _klora_tpw_m: gl.constexpr = min(64, D_V // INPUT_VEC)
        blk_klora: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[INPUT_VEC, 1],
            threads_per_warp=[_klora_tpw_m, 64 // _klora_tpw_m],
            warps_per_cta=[1, 4],
            order=[0, 1],
        )
        sh_klora: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[SHARED_INTERVAL, SHARED_PADDING]],
            [D_V, TILE_K],
            [0, 1],
        )
    sh_qrope: gl.constexpr = gl.SwizzledSharedLayout(
        vec=INPUT_VEC,
        per_phase=2,
        max_phase=8,
        order=[1, 0],
    )
    # A 16-byte pad after each probability row: the rows that one store or
    # PV operand read covers (16 heads at the same keys) then fall in
    # distinct banks, where unpadded rows 64 or 128 bytes apart share them.
    sh_probs: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[TILE_K, 16 if NATIVE_FP8 else 8]],
        [BLOCK_H, TILE_K],
        [1, 0],
    )
    sh_topk: gl.constexpr = gl.SwizzledSharedLayout(
        vec=1,
        per_phase=1,
        max_phase=1,
        order=[0],
    )
    sh_krope: gl.constexpr = gl.SwizzledSharedLayout(
        vec=INPUT_VEC,
        per_phase=2,
        max_phase=8,
        order=[0, 1],
    )

    dot_qlora_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0,
        parent=mfma_qk,
        k_width=QK_K_WIDTH,
    )
    dot_qrope_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0,
        parent=mfma_qk,
        k_width=QK_K_WIDTH,
    )
    dot_klora_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1,
        parent=mfma_qk,
        k_width=QK_K_WIDTH,
    )
    dot_krope_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1,
        parent=mfma_qk,
        k_width=QK_K_WIDTH,
    )
    dot_p_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0,
        parent=mfma_acc,
        k_width=PV_K_WIDTH,
    )
    dot_v_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1,
        parent=mfma_acc,
        k_width=PV_K_WIDTH,
    )

    token_idx = gl.program_id(axis=0)
    hg_idx = gl.program_id(axis=1)
    if SPLIT_KV:
        split_idx = gl.program_id(axis=2)
    else:
        split_idx: gl.constexpr = 0
    hg_offset = hg_idx * BLOCK_H
    valid_len = gl.load(topk_lens + token_idx).to(tl.int32)
    total_tiles = gl.cdiv(
        gl.minimum(gl.maximum(valid_len, 0), TOPK),
        TILE_K,
    )
    if SPLIT_KV:
        if Q_LOCAL_HEADS:
            row_splits = gl.minimum(
                num_kv_splits, gl.maximum(gl.cdiv(total_tiles, split_tiles), 1)
            )
            # Before the query's copy to LDS: nothing may be in flight.
            if split_idx >= row_splits:
                return
        else:
            row_splits = num_kv_splits
        tile_start = (split_idx * total_tiles) // row_splits
        tile_end = ((split_idx + 1) * total_tiles) // row_splits
        split_has_tiles = tile_start < tile_end
        num_tiles = gl.maximum(tile_end - tile_start, 1)
    else:
        tile_start: gl.constexpr = 0
        split_has_tiles: gl.constexpr = True
        num_tiles = gl.maximum(total_tiles, 1)

    offs_h_qlora = hg_offset + gl.arange(
        0,
        BLOCK_H,
        layout=gl.SliceLayout(1, blk_qlora),
    )
    offs_v_qlora = gl.arange(0, D_V, layout=gl.SliceLayout(0, blk_qlora))
    mask_h_qlora = offs_h_qlora < num_heads
    q_base = token_idx.to(tl.int64) * stride_q_t
    if Q_LOCAL_HEADS:
        q_rows_lora = (offs_h_qlora // Q_LOCAL_HEADS).to(tl.int64) * stride_q_r + (
            offs_h_qlora % Q_LOCAL_HEADS
        ).to(tl.int64) * stride_q_h
        q_offs_lora = q_base + q_rows_lora[:, None] + offs_v_qlora[None, :].to(tl.int64)
    else:
        q_offs_lora = (
            q_base
            + offs_h_qlora[:, None].to(tl.int64) * stride_q_h
            + offs_v_qlora[None, :].to(tl.int64)
        )

    offs_h_qrope = hg_offset + gl.arange(
        0,
        BLOCK_H,
        layout=gl.SliceLayout(1, blk_qrope),
    )
    offs_r_qrope = gl.arange(0, D_ROPE, layout=gl.SliceLayout(0, blk_qrope))
    mask_h_qrope = (offs_h_qrope < num_heads) & HAS_ROPE
    if Q_LOCAL_HEADS:
        q_rows_rope = (offs_h_qrope // Q_LOCAL_HEADS).to(tl.int64) * stride_q_r + (
            offs_h_qrope % Q_LOCAL_HEADS
        ).to(tl.int64) * stride_q_h
        q_offs_rope = (
            q_base + q_rows_rope[:, None] + (D_V + offs_r_qrope[None, :]).to(tl.int64)
        )
    else:
        q_offs_rope = (
            q_base
            + offs_h_qrope[:, None].to(tl.int64) * stride_q_h
            + (D_V + offs_r_qrope[None, :]).to(tl.int64)
        )

    smem_dtype: gl.constexpr = (
        gl.float8e5 if NATIVE_E5M2 else gl.float8e4nv if NATIVE_FP8 else gl.bfloat16
    )
    smem_qlora = gl.allocate_shared_memory(
        smem_dtype,
        [BLOCK_H, D_V],
        layout=sh_qlora,
    )
    if HAS_ROPE:
        smem_qrope = gl.allocate_shared_memory(
            smem_dtype,
            [BLOCK_H, D_ROPE],
            layout=sh_qrope,
        )
    if CONVERT_INPUTS:
        q_lora = gl.load(
            q + q_offs_lora,
            mask=mask_h_qlora[:, None],
            other=0.0,
        ).to(smem_dtype)
        smem_qlora.store(q_lora)
        if HAS_ROPE:
            q_rope = gl.load(
                q + q_offs_rope,
                mask=mask_h_qrope[:, None],
                other=0.0,
            ).to(smem_dtype)
            smem_qrope.store(q_rope)
    else:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            dest=smem_qlora,
            ptr=q,
            offsets=q_offs_lora.to(tl.int32),
            mask=mask_h_qlora[:, None],
        )
        if HAS_ROPE:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                dest=smem_qrope,
                ptr=q,
                offsets=q_offs_rope.to(tl.int32),
                mask=mask_h_qrope[:, None],
            )
        gl.amd.cdna4.async_copy.commit_group()

    topk_base = token_idx.to(tl.int64) * stride_topk_t

    first_tile_base = tile_start * TILE_K
    local_offs_klora = gl.arange(0, TILE_K, layout=gl.SliceLayout(0, blk_klora))
    local_offs_krope = gl.arange(0, TILE_K, layout=gl.SliceLayout(0, blk_krope))
    local_offs_mma = gl.arange(0, TILE_K, layout=gl.SliceLayout(0, softmax_layout))
    offs_tile_klora = first_tile_base + local_offs_klora
    offs_tile_krope = first_tile_base + local_offs_krope
    offs_tile_mma = first_tile_base + local_offs_mma

    offs_v_klora = gl.arange(0, D_V, layout=gl.SliceLayout(1, blk_klora))
    offs_r_krope = gl.arange(0, D_ROPE, layout=gl.SliceLayout(1, blk_krope))

    topk_pos_krope = gl.amd.cdna4.buffer_load(
        ptr=topk_indices,
        offsets=topk_base.to(tl.int32) + offs_tile_krope,
        mask=split_has_tiles & (offs_tile_krope < TOPK),
        other=-1,
    )
    topk_pos_mma = gl.amd.cdna4.buffer_load(
        ptr=topk_indices,
        offsets=topk_base.to(tl.int32) + offs_tile_mma,
        mask=split_has_tiles & (offs_tile_mma < TOPK),
        other=-1,
    )
    valid_mma = split_has_tiles & (offs_tile_mma < valid_len) & (topk_pos_mma >= 0)
    # Reuse the score-column index load for the KV gather.
    smem_topk = gl.allocate_shared_memory(gl.int32, [TILE_K], layout=sh_topk)
    # Native inputs stage each next tile's indices with the current tile's
    # keys (64-wide slots keep the copy coalesced).
    blk_idx: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    local_offs_idx = gl.arange(0, 64, layout=blk_idx)
    if not CONVERT_INPUTS:
        smem_idx = gl.allocate_shared_memory(gl.int32, [2, 64], layout=sh_topk)
    # Keep one-tile rows free of an initial shared-index handoff. Longer
    # rows reuse the staged score-column indices inside the tile loop.
    topk_pos_klora = gl.amd.cdna4.buffer_load(
        ptr=topk_indices,
        offsets=topk_base.to(tl.int32) + offs_tile_klora,
        mask=split_has_tiles & (offs_tile_klora < TOPK),
        other=-1,
    )
    valid_klora = (
        split_has_tiles & (offs_tile_klora < valid_len) & (topk_pos_klora >= 0)
    )
    valid_krope = (
        split_has_tiles
        & (offs_tile_krope < valid_len)
        & (topk_pos_krope >= 0)
        & HAS_ROPE
    )
    safe_klora = gl.where(valid_klora, topk_pos_klora, 0)
    safe_krope = gl.where(valid_krope, topk_pos_krope, 0)

    if HAS_ROPE:
        smem_krope = gl.allocate_shared_memory(
            smem_dtype,
            [KV_STAGES, D_ROPE, TILE_K],
            layout=sh_krope,
        )
    smem_klora = gl.allocate_shared_memory(
        smem_dtype,
        [KV_STAGES, D_V, TILE_K],
        layout=sh_klora,
    )
    smem_probs = gl.allocate_shared_memory(
        smem_dtype,
        [BLOCK_H, TILE_K],
        layout=sh_probs,
    )

    klora_offs = safe_klora[None, :].to(tl.int64) * stride_kv_t + offs_v_klora[
        :, None
    ].to(tl.int64)
    krope_offs = safe_krope[None, :].to(tl.int64) * stride_kv_t + (
        D_V + offs_r_krope[:, None]
    ).to(tl.int64)
    if CONVERT_INPUTS:
        k_lora = gl.load(
            kv + klora_offs,
            mask=valid_klora[None, :],
            other=0.0,
        ).to(smem_dtype)
        smem_klora.index(0).store(k_lora)
        if HAS_ROPE:
            k_rope = gl.load(
                kv + krope_offs,
                mask=valid_krope[None, :],
                other=0.0,
            ).to(smem_dtype)
            smem_krope.index(0).store(k_rope)
    else:
        _copy_kv_to_shared(
            smem_klora.index(0), kv, klora_offs, valid_klora[None, :], KV_WIDE
        )
        if HAS_ROPE:
            _copy_kv_to_shared(
                smem_krope.index(0), kv, krope_offs, valid_krope[None, :], KV_WIDE
            )
        idx_next_offs = first_tile_base + TILE_K + local_offs_idx
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            dest=smem_idx.index(1),
            ptr=topk_indices,
            offsets=topk_base.to(tl.int32) + idx_next_offs,
            mask=idx_next_offs < TOPK,
        )
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(1)
    if HAS_ROPE:
        q_rope_dot = smem_qrope.load(dot_qrope_a)

    m_i = gl.full(
        [BLOCK_H],
        float("-inf"),
        dtype=gl.float32,
        layout=softmax_scalar_layout,
    )
    l_i = gl.full(
        [BLOCK_H],
        0.0,
        dtype=gl.float32,
        layout=softmax_scalar_layout,
    )
    # Keep persistent outputs in ordinary VGPRs. Only the short-lived PV
    # scratch in _dsa_value_4x128 uses the MFMA accumulator layout.
    acc0 = gl.zeros([BLOCK_H, 128], dtype=gl.float32, layout=blk_out_phase)
    acc1 = gl.zeros([BLOCK_H, 128], dtype=gl.float32, layout=blk_out_phase)
    acc2 = gl.zeros([BLOCK_H, 128], dtype=gl.float32, layout=blk_out_phase)
    acc3 = gl.zeros([BLOCK_H, 128], dtype=gl.float32, layout=blk_out_phase)
    cur_buf = 0
    for tile_idx in range(num_tiles - 1):
        if not CONVERT_INPUTS:
            next_base = (tile_start + tile_idx + 1) * TILE_K
            next_offs_klora = next_base + local_offs_klora
            next_offs_krope = next_base + local_offs_krope
            next_offs_mma = next_base + local_offs_mma
            next_buf = 1 - cur_buf
            # This tile's keys and the next tile's indices.
            gl.amd.cdna4.async_copy.wait_group(0)
            idx_smem = smem_idx.index(next_buf).slice(0, TILE_K)
            topk_pos_klora_next = idx_smem.load(gl.SliceLayout(0, blk_klora))
            topk_pos_krope_next = idx_smem.load(gl.SliceLayout(0, blk_krope))
            topk_pos_mma_next = idx_smem.load(gl.SliceLayout(0, softmax_layout))
            valid_klora_next = (next_offs_klora < valid_len) & (
                topk_pos_klora_next >= 0
            )
            valid_krope_next = (
                (next_offs_krope < valid_len) & (topk_pos_krope_next >= 0) & HAS_ROPE
            )
            valid_mma_next = (next_offs_mma < valid_len) & (topk_pos_mma_next >= 0)
            safe_klora_next = gl.where(valid_klora_next, topk_pos_klora_next, 0)
            safe_krope_next = gl.where(valid_krope_next, topk_pos_krope_next, 0)
            klora_offs_next = safe_klora_next[None, :].to(
                tl.int64
            ) * stride_kv_t + offs_v_klora[:, None].to(tl.int64)
            krope_offs_next = safe_krope_next[None, :].to(tl.int64) * stride_kv_t + (
                D_V + offs_r_krope[:, None]
            ).to(tl.int64)
            _copy_kv_to_shared(
                smem_klora.index(next_buf),
                kv,
                klora_offs_next,
                valid_klora_next[None, :],
                KV_WIDE,
            )
            if HAS_ROPE:
                _copy_kv_to_shared(
                    smem_krope.index(next_buf),
                    kv,
                    krope_offs_next,
                    valid_krope_next[None, :],
                    KV_WIDE,
                )
            idx_next_offs = next_base + TILE_K + local_offs_idx
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                dest=smem_idx.index(cur_buf),
                ptr=topk_indices,
                offsets=topk_base.to(tl.int32) + idx_next_offs,
                mask=idx_next_offs < TOPK,
            )
            gl.amd.cdna4.async_copy.commit_group()

        klora_smem_cur = smem_klora.index(cur_buf)
        if HAS_ROPE:
            k_rope_t_dot = smem_krope.index(cur_buf).load(dot_krope_b)

        scores = _dsa_score_4x128(
            smem_qlora,
            klora_smem_cur,
            dot_qlora_a,
            dot_klora_b,
            mfma_qk,
            BLOCK_H,
            TILE_K,
        )
        if HAS_ROPE:
            scores = gl.amd.cdna4.mfma(q_rope_dot, k_rope_t_dot, scores)
        offs_h_mma = hg_offset + gl.arange(
            0,
            BLOCK_H,
            layout=softmax_scalar_layout,
        )
        mask_h_mma = offs_h_mma < num_heads
        probs, alpha, m_new, l_new = _dsa_online_softmax(
            scores, valid_mma, mask_h_mma, m_i, l_i, scale, WAVE_HEADS
        )

        acc0, acc1, acc2, acc3 = _dsa_value_4x128(
            smem_probs,
            klora_smem_cur,
            acc0,
            acc1,
            acc2,
            acc3,
            alpha,
            probs,
            dot_p_a,
            dot_v_b,
            mfma_acc,
            blk_out_phase,
            BLOCK_H,
            smem_dtype,
        )
        m_i = m_new
        l_i = l_new
        if CONVERT_INPUTS:
            # Mixed-type conversion is blocking, so loading into an alternate
            # buffer before this tile's matrix work cannot overlap anything.
            # Refill the consumed tile instead, keeping load operands out of
            # the live range of the score/value accumulators.
            next_base = (tile_start + tile_idx + 1) * TILE_K
            next_offs_klora = next_base + local_offs_klora
            next_offs_krope = next_base + local_offs_krope
            next_offs_mma = next_base + local_offs_mma
            topk_pos_krope_next = gl.amd.cdna4.buffer_load(
                ptr=topk_indices,
                offsets=topk_base.to(tl.int32) + next_offs_krope,
                mask=next_offs_krope < TOPK,
                other=-1,
            )
            topk_pos_mma_next = gl.amd.cdna4.buffer_load(
                ptr=topk_indices,
                offsets=topk_base.to(tl.int32) + next_offs_mma,
                mask=next_offs_mma < TOPK,
                other=-1,
            )
            valid_mma_next = (next_offs_mma < valid_len) & (topk_pos_mma_next >= 0)
            smem_topk.store(topk_pos_mma_next)
            topk_pos_klora_next = smem_topk.load(gl.SliceLayout(0, blk_klora))
            valid_klora_next = (next_offs_klora < valid_len) & (
                topk_pos_klora_next >= 0
            )
            valid_krope_next = (
                (next_offs_krope < valid_len) & (topk_pos_krope_next >= 0) & HAS_ROPE
            )
            safe_klora_next = gl.where(valid_klora_next, topk_pos_klora_next, 0)
            safe_krope_next = gl.where(valid_krope_next, topk_pos_krope_next, 0)
            klora_offs_next = safe_klora_next[None, :].to(
                tl.int64
            ) * stride_kv_t + offs_v_klora[:, None].to(tl.int64)
            krope_offs_next = safe_krope_next[None, :].to(tl.int64) * stride_kv_t + (
                D_V + offs_r_krope[:, None]
            ).to(tl.int64)

            k_lora_next = gl.load(
                kv + klora_offs_next,
                mask=valid_klora_next[None, :],
                other=0.0,
            ).to(smem_dtype)
            smem_klora.index(0).store(k_lora_next)
            if HAS_ROPE:
                k_rope_next = gl.load(
                    kv + krope_offs_next,
                    mask=valid_krope_next[None, :],
                    other=0.0,
                ).to(smem_dtype)
                smem_krope.index(0).store(k_rope_next)
        if not CONVERT_INPUTS:
            cur_buf = next_buf
        valid_mma = valid_mma_next

    if not CONVERT_INPUTS:
        gl.amd.cdna4.async_copy.wait_group(0)

    klora_smem_cur = smem_klora.index(cur_buf)
    if HAS_ROPE:
        k_rope_t_dot = smem_krope.index(cur_buf).load(dot_krope_b)

    scores = _dsa_score_4x128(
        smem_qlora,
        klora_smem_cur,
        dot_qlora_a,
        dot_klora_b,
        mfma_qk,
        BLOCK_H,
        TILE_K,
    )
    if HAS_ROPE:
        scores = gl.amd.cdna4.mfma(q_rope_dot, k_rope_t_dot, scores)
    offs_h_mma = hg_offset + gl.arange(
        0,
        BLOCK_H,
        layout=softmax_scalar_layout,
    )
    mask_h_mma = offs_h_mma < num_heads
    probs, alpha, m_new, l_new = _dsa_online_softmax(
        scores, valid_mma, mask_h_mma, m_i, l_i, scale, WAVE_HEADS
    )

    acc0, acc1, acc2, acc3 = _dsa_value_4x128(
        smem_probs,
        klora_smem_cur,
        acc0,
        acc1,
        acc2,
        acc3,
        alpha,
        probs,
        dot_p_a,
        dot_v_b,
        mfma_acc,
        blk_out_phase,
        BLOCK_H,
        smem_dtype,
    )
    if SPLIT_KV:
        o_base = (
            token_idx.to(tl.int64) * stride_o_t + split_idx.to(tl.int64) * stride_o_s
        )
    else:
        o_base = token_idx.to(tl.int64) * stride_o_t
    _dsa_store_output(
        out,
        acc0,
        acc1,
        acc2,
        acc3,
        l_new,
        o_base,
        stride_o_h,
        hg_offset,
        num_heads,
        blk_out_phase,
        BLOCK_H,
        stride_o_r,
        Q_LOCAL_HEADS,
    )
    if SPLIT_KV or STORE_LSE:
        lse = gl.where(l_new > 0.0, m_new + gl.log(l_new), -float("inf"))
        lse = gl.convert_layout(lse, gl.SliceLayout(1, mfma_s))
        offs_h_lse = hg_offset + gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, mfma_s))
        mask_h_lse = offs_h_lse < num_heads
        if Q_LOCAL_HEADS:
            lse_offsets = (
                token_idx.to(tl.int64) * stride_lse_t
                + (offs_h_lse // Q_LOCAL_HEADS).to(tl.int64) * stride_lse_r
                + (offs_h_lse % Q_LOCAL_HEADS).to(tl.int64) * stride_lse_h
            )
        else:
            lse_offsets = (
                token_idx.to(tl.int64) * stride_lse_t
                + offs_h_lse.to(tl.int64) * stride_lse_h
            )
        if SPLIT_KV:
            lse_offsets += split_idx.to(tl.int64) * stride_lse_s
        gl.amd.cdna4.buffer_store(
            stored_value=lse,
            ptr=partial_lse,
            offsets=lse_offsets.to(tl.int32),
            mask=mask_h_lse,
        )


@gluon.jit
def _load_selected(topk_indices, idx_row, offsets, TOPK: gl.constexpr):
    """A row's selected KV slots at ``offsets``, -1 past ``TOPK``."""
    return gl.amd.cdna4.buffer_load(
        ptr=topk_indices, offsets=idx_row + offsets, mask=offsets < TOPK, other=-1
    )


# Same contract as _dsa_dense_mfma_kv_kernel for native FP8 with 64 RoPE dims.
@gluon.jit(
    do_not_specialize=(
        "stride_lse_t",
        "stride_lse_h",
        "stride_lse_s",
        "num_kv_splits",
    )
)
def _dsa_sparse_prefill_fp8_kernel(
    q,
    kv,
    topk_indices,
    topk_lens,
    out,
    partial_lse,
    stride_q_t: tl.int64,
    stride_q_h: tl.int64,
    stride_kv_t: tl.int64,
    stride_o_t: tl.int64,
    stride_o_h: tl.int64,
    stride_o_s: tl.int64,
    stride_lse_t: tl.int64,
    stride_lse_h: tl.int64,
    stride_lse_s: tl.int64,
    stride_topk_t: tl.int64,
    scale: tl.float32,
    num_heads: tl.int32,
    num_kv_splits: tl.int32,
    TOPK: gl.constexpr,
    BLOCK_H: gl.constexpr,
    TILE_K: gl.constexpr,
    D_V: gl.constexpr,
    D_ROPE: gl.constexpr,
    NATIVE_E5M2: gl.constexpr,
    SPLIT_KV: gl.constexpr,
    STORE_LSE: gl.constexpr,
    KV_WIDE: gl.constexpr,
    IS_PREFILL: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """Native-FP8 sparse MLA, one 64-key tile at a time, over prefill rows
    (decode rows take ``_dsa_sparse_decode_fp8_kernel``).

    The per-tile work is a short dependent chain (gather, score, cross-wave
    softmax, value product), so throughput comes from CTAs per CU rather than
    from prefetch depth: the query sits in registers, each tile loads its
    selected indices from global memory (an LDS copy of the row's selection
    would cost a CTA per CU), and one key tile buffer keeps four CTAs per CU
    at the launch's four waves per EU.
    """
    instr_k: gl.constexpr = 32
    QK_K_WIDTH: gl.constexpr = 16
    PV_K_WIDTH: gl.constexpr = 8
    INPUT_VEC: gl.constexpr = 16
    ROPE_LOAD_VEC: gl.constexpr = 4
    SHARED_INTERVAL: gl.constexpr = 1024
    SHARED_PADDING: gl.constexpr = 32
    LAST_TILE: gl.constexpr = (TOPK + TILE_K - 1) // TILE_K - 1
    mfma_qk: gl.constexpr = gl.amd.cdna4.AMDMFMALayout(
        version=4, instr_shape=[16, 16, instr_k], transposed=True, warps_per_cta=[1, 4]
    )
    mfma_s: gl.constexpr = gl.amd.cdna4.AMDMFMALayout(
        version=4, instr_shape=[16, 16, instr_k], transposed=True, warps_per_cta=[4, 1]
    )
    softmax_layout: gl.constexpr = mfma_qk
    softmax_scalar_layout: gl.constexpr = gl.SliceLayout(1, softmax_layout)
    mfma_acc: gl.constexpr = gl.amd.cdna4.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, instr_k],
        transposed=True,
        warps_per_cta=[1, 4],
        tiles_per_warp=[1, 2],
    )
    blk_out_phase: gl.constexpr = _value_output_layout(BLOCK_H)
    _qrope_tpw_k: gl.constexpr = min(64, D_ROPE // INPUT_VEC)
    blk_qrope: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, INPUT_VEC],
        threads_per_warp=[64 // _qrope_tpw_k, _qrope_tpw_k],
        warps_per_cta=[4, 1],
        order=[1, 0],
    )
    _klora_tpw_m: gl.constexpr = min(64, D_V // INPUT_VEC)
    blk_klora: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[INPUT_VEC, 1],
        threads_per_warp=[_klora_tpw_m, 64 // _klora_tpw_m],
        warps_per_cta=[1, 4],
        order=[0, 1],
    )
    _krope_tpw_m: gl.constexpr = min(64, D_ROPE // ROPE_LOAD_VEC)
    blk_krope: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[ROPE_LOAD_VEC, 1],
        threads_per_warp=[_krope_tpw_m, 64 // _krope_tpw_m],
        warps_per_cta=[1, 4],
        order=[0, 1],
    )
    sh_qrope: gl.constexpr = gl.SwizzledSharedLayout(
        vec=INPUT_VEC, per_phase=2, max_phase=8, order=[1, 0]
    )
    sh_klora: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[SHARED_INTERVAL, SHARED_PADDING]], [D_V, TILE_K], [0, 1]
    )
    sh_krope: gl.constexpr = gl.SwizzledSharedLayout(
        vec=INPUT_VEC, per_phase=2, max_phase=8, order=[0, 1]
    )
    sh_probs: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[SHARED_INTERVAL, SHARED_PADDING]], [BLOCK_H, TILE_K], [1, 0]
    )
    dot_qlora_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_qk, k_width=QK_K_WIDTH
    )
    dot_qrope_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_qk, k_width=QK_K_WIDTH
    )
    dot_klora_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_qk, k_width=QK_K_WIDTH
    )
    dot_krope_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_qk, k_width=QK_K_WIDTH
    )
    dot_p_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_acc, k_width=PV_K_WIDTH
    )
    dot_v_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_acc, k_width=PV_K_WIDTH
    )
    smem_dtype: gl.constexpr = gl.float8e5 if NATIVE_E5M2 else gl.float8e4nv

    if IS_PREFILL:
        token_idx = gl.program_id(axis=0)
        hg_idx = gl.program_id(axis=1)
        split_idx = gl.program_id(axis=2) if SPLIT_KV else 0
    else:
        # Keep adjacent verify rows on the same XCD to reuse their keys.
        num_rows = gl.num_programs(axis=0)
        num_groups = gl.num_programs(axis=1)
        program = _remap_xcd(
            gl.program_id(axis=0)
            + num_rows * (gl.program_id(axis=1) + num_groups * gl.program_id(axis=2)),
            num_rows * num_groups * gl.num_programs(axis=2),
            NUM_XCDS,
        )
        token_idx = program % num_rows
        hg_idx = program // num_rows % num_groups
        split_idx = program // (num_rows * num_groups) if SPLIT_KV else 0
    hg_offset = hg_idx * BLOCK_H
    valid_len = gl.load(topk_lens + token_idx).to(tl.int32)
    q_base = token_idx.to(tl.int64) * stride_q_t

    offs_h_qrope = hg_offset + gl.arange(
        0, BLOCK_H, layout=gl.SliceLayout(1, blk_qrope)
    )
    offs_r_qrope = gl.arange(0, D_ROPE, layout=gl.SliceLayout(0, blk_qrope))
    q_offs_rope = (
        q_base
        + offs_h_qrope[:, None].to(tl.int64) * stride_q_h
        + (D_V + offs_r_qrope[None, :]).to(tl.int64)
    )
    smem_qrope = gl.allocate_shared_memory(
        smem_dtype, [BLOCK_H, D_ROPE], layout=sh_qrope
    )
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        dest=smem_qrope,
        ptr=q,
        offsets=q_offs_rope.to(tl.int32),
        mask=(offs_h_qrope < num_heads)[:, None],
    )
    gl.amd.cdna4.async_copy.commit_group()

    offs_h_qdot = hg_offset + gl.arange(
        0, BLOCK_H, layout=gl.SliceLayout(1, dot_qlora_a)
    )
    offs_v_qdot = gl.arange(0, 128, layout=gl.SliceLayout(0, dot_qlora_a))
    q_offs_dot = (
        q_base
        + offs_h_qdot[:, None].to(tl.int64) * stride_q_h
        + offs_v_qdot[None, :].to(tl.int64)
    ).to(tl.int32)
    mask_h_qdot = (offs_h_qdot < num_heads)[:, None]
    q_dot0 = gl.amd.cdna4.buffer_load(
        ptr=q, offsets=q_offs_dot, mask=mask_h_qdot, other=0.0
    )
    q_dot1 = gl.amd.cdna4.buffer_load(
        ptr=q, offsets=q_offs_dot + 128, mask=mask_h_qdot, other=0.0
    )
    q_dot2 = gl.amd.cdna4.buffer_load(
        ptr=q, offsets=q_offs_dot + 256, mask=mask_h_qdot, other=0.0
    )
    q_dot3 = gl.amd.cdna4.buffer_load(
        ptr=q, offsets=q_offs_dot + 384, mask=mask_h_qdot, other=0.0
    )

    idx_row = (token_idx.to(tl.int64) * stride_topk_t).to(tl.int32)

    total_tiles = gl.cdiv(gl.minimum(gl.maximum(valid_len, 0), TOPK), TILE_K)
    if SPLIT_KV:
        tile_start = (split_idx * total_tiles) // num_kv_splits
        tile_end = ((split_idx + 1) * total_tiles) // num_kv_splits
        num_tiles = gl.maximum(tile_end - tile_start, 1)
    else:
        tile_start: gl.constexpr = 0
        tile_end = total_tiles
        num_tiles = gl.maximum(total_tiles, 1)

    local_offs_klora = gl.arange(0, TILE_K, layout=gl.SliceLayout(0, blk_klora))
    local_offs_krope = gl.arange(0, TILE_K, layout=gl.SliceLayout(0, blk_krope))
    local_offs_mma = gl.arange(0, TILE_K, layout=gl.SliceLayout(0, softmax_layout))
    offs_v_klora = gl.arange(0, D_V, layout=gl.SliceLayout(1, blk_klora))
    offs_r_krope = gl.arange(0, D_ROPE, layout=gl.SliceLayout(1, blk_krope))
    smem_krope = gl.allocate_shared_memory(
        smem_dtype, [D_ROPE, TILE_K], layout=sh_krope
    )
    smem_klora = gl.allocate_shared_memory(smem_dtype, [D_V, TILE_K], layout=sh_klora)
    smem_probs = gl.allocate_shared_memory(
        smem_dtype, [BLOCK_H, TILE_K], layout=sh_probs
    )

    gl.amd.cdna4.async_copy.wait_group(0)
    q_rope_dot = smem_qrope.load(dot_qrope_a)
    offs_h_mma = hg_offset + gl.arange(0, BLOCK_H, layout=softmax_scalar_layout)
    mask_h_mma = offs_h_mma < num_heads
    m_i = gl.full(
        [BLOCK_H], float("-inf"), dtype=gl.float32, layout=softmax_scalar_layout
    )
    l_i = gl.full([BLOCK_H], 0.0, dtype=gl.float32, layout=softmax_scalar_layout)
    acc0 = gl.zeros([BLOCK_H, 128], dtype=gl.float32, layout=blk_out_phase)
    acc1 = gl.zeros([BLOCK_H, 128], dtype=gl.float32, layout=blk_out_phase)
    acc2 = gl.zeros([BLOCK_H, 128], dtype=gl.float32, layout=blk_out_phase)
    acc3 = gl.zeros([BLOCK_H, 128], dtype=gl.float32, layout=blk_out_phase)
    for i in range(num_tiles):
        tile = tile_start + i
        live = tile < tile_end
        # An empty split still runs one fully masked tile.
        idx_base = gl.minimum(tile, LAST_TILE) * TILE_K
        idx_k = _load_selected(topk_indices, idx_row, idx_base + local_offs_klora, TOPK)
        idx_r = _load_selected(topk_indices, idx_row, idx_base + local_offs_krope, TOPK)
        valid_k = live & ((tile * TILE_K + local_offs_klora) < valid_len) & (idx_k >= 0)
        valid_r = live & ((tile * TILE_K + local_offs_krope) < valid_len) & (idx_r >= 0)
        klora_offs = gl.where(valid_k, idx_k, 0)[None, :].to(
            tl.int64
        ) * stride_kv_t + offs_v_klora[:, None].to(tl.int64)
        krope_offs = gl.where(valid_r, idx_r, 0)[None, :].to(tl.int64) * stride_kv_t + (
            D_V + offs_r_krope[:, None]
        ).to(tl.int64)
        _copy_kv_to_shared(smem_klora, kv, klora_offs, valid_k[None, :], KV_WIDE)
        _copy_kv_to_shared(smem_krope, kv, krope_offs, valid_r[None, :], KV_WIDE)
        gl.amd.cdna4.async_copy.commit_group()
        idx_m = _load_selected(topk_indices, idx_row, idx_base + local_offs_mma, TOPK)
        valid_mma = live & ((tile * TILE_K + local_offs_mma) < valid_len) & (idx_m >= 0)
        gl.amd.cdna4.async_copy.wait_group(0)

        scores = _dsa_score_4x128_regs(
            q_dot0,
            q_dot1,
            q_dot2,
            q_dot3,
            smem_klora,
            dot_klora_b,
            mfma_qk,
            BLOCK_H,
            TILE_K,
        )
        scores = gl.amd.cdna4.mfma(q_rope_dot, smem_krope.load(dot_krope_b), scores)
        probs, alpha, m_i, l_i = _dsa_online_softmax(
            scores, valid_mma, mask_h_mma, m_i, l_i, scale, False
        )
        acc0, acc1, acc2, acc3 = _dsa_value_4x128(
            smem_probs,
            smem_klora,
            acc0,
            acc1,
            acc2,
            acc3,
            alpha,
            probs,
            dot_p_a,
            dot_v_b,
            mfma_acc,
            blk_out_phase,
            BLOCK_H,
            smem_dtype,
        )

    if SPLIT_KV:
        o_base = (
            token_idx.to(tl.int64) * stride_o_t + split_idx.to(tl.int64) * stride_o_s
        )
    else:
        o_base = token_idx.to(tl.int64) * stride_o_t
    _dsa_store_output(
        out,
        acc0,
        acc1,
        acc2,
        acc3,
        l_i,
        o_base,
        stride_o_h,
        hg_offset,
        num_heads,
        blk_out_phase,
        BLOCK_H,
        0,
        0,
    )
    if SPLIT_KV or STORE_LSE:
        lse = gl.where(l_i > 0.0, m_i + gl.log(l_i), -float("inf"))
        lse = gl.convert_layout(lse, gl.SliceLayout(1, mfma_s))
        offs_h_lse = hg_offset + gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, mfma_s))
        lse_offsets = (
            token_idx.to(tl.int64) * stride_lse_t
            + offs_h_lse.to(tl.int64) * stride_lse_h
        )
        if SPLIT_KV:
            lse_offsets += split_idx.to(tl.int64) * stride_lse_s
        gl.amd.cdna4.buffer_store(
            stored_value=lse,
            ptr=partial_lse,
            offsets=lse_offsets.to(tl.int32),
            mask=offs_h_lse < num_heads,
        )


def _sparse_decode_launch_metadata(grid, kernel, args):
    """Nominal work: every row's full selection width; one 576-byte KV row a
    selected slot, the query block once a split, and each split's partial
    output and LSE."""
    rows, splits = grid[0], grid[2]
    heads, topk = args["num_heads"], args["TOPK"]
    d_v, d_rope = args["D_V"], args["D_ROPE"]
    q_bytes = rows * heads * (d_v + d_rope) * splits
    kv_bytes = rows * topk * (d_v + d_rope + 4)
    out_bytes = rows * heads * splits * (d_v * args["out"].element_size() + 4)
    return {
        "name": kernel.name,
        "flops": 2 * rows * heads * topk * (2 * d_v + d_rope),
        "bytes": q_bytes + kv_bytes + out_bytes,
    }


@gluon.jit
def _selected_slots(
    topk_indices, idx_row, tile, valid_len, local_entry, TILE_K: gl.constexpr
):
    """Tile ``tile`` of a row's selection (``TILE_K`` slots from element
    ``idx_row``), -1 past the row's ``valid_len`` live slots."""
    pos = tile * TILE_K + local_entry
    return gl.amd.cdna4.buffer_load(
        ptr=topk_indices, offsets=idx_row + pos, mask=pos < valid_len, other=-1
    )


@gluon.jit
def _gather_live_kv(
    dest, kv, kv_bytes, entries, stride_kv_t, dims, q, q_base, KV_INT64: gl.constexpr
):
    """Copy columns ``dims`` of the KV rows ``entries`` into ``dest``
    (``[dims, entries]``); an empty entry (-1) reads no pool row, whose
    bytes a free or stale page may hold as NaN.

    A pool under 2**32 bytes takes buffer copies through a descriptor of the
    pool's ``kv_bytes`` with unsigned 32-bit offsets (they stay below the
    pool's size) whose empty lanes read zeros. A larger pool takes 64-bit
    global copies: a masked one would branch around a wholly masked wave and
    break the async-wait counts, so every lane issues and an empty lane
    reads the query row at ``q_base`` instead (finite; its probability is
    exactly zero)."""
    live = (entries >= 0)[None, :]
    slots = gl.maximum(entries, 0)
    if KV_INT64:
        offs = slots[None, :].to(tl.int64) * stride_kv_t + dims[:, None].to(tl.int64)
        gl.amd.cdna4.async_copy.global_load_to_shared(
            dest,
            gl.where(live, kv + offs, q + (q_base + dims[:, None].to(tl.int64))),
        )
    else:
        offs = slots[None, :].to(tl.uint32) * stride_kv_t.to(tl.uint32) + dims[
            :, None
        ].to(tl.uint32)
        gl.amd.cdna4.buffer.load_to_shared(
            dest,
            gl.amd.cdna4.buffer.make_buffer_descriptor(kv, kv_bytes),
            offs,
            mask=live,
        )


@gluon.jit
def _gather_selected(
    dest_klora,
    dest_krope,
    smem_entries,
    kv,
    kv_bytes,
    stride_kv_t,
    offs_v_klora,
    offs_r_krope,
    q,
    q_base,
    blk_klora: gl.constexpr,
    blk_krope: gl.constexpr,
    D_V: gl.constexpr,
    KV_INT64: gl.constexpr,
):
    """Gather the KV rows of the staged tile's slots (``smem_entries``) into
    the two LDS buffers; empty slots (-1) stage zeros, or the query row
    ``q_base`` of ``q`` with 64-bit copies (``_gather_live_kv``)."""
    _gather_live_kv(
        dest_klora,
        kv,
        kv_bytes,
        smem_entries.load(gl.SliceLayout(0, blk_klora)),
        stride_kv_t,
        offs_v_klora,
        q,
        q_base,
        KV_INT64,
    )
    _gather_live_kv(
        dest_krope,
        kv,
        kv_bytes,
        smem_entries.load(gl.SliceLayout(0, blk_krope)),
        stride_kv_t,
        D_V + offs_r_krope,
        q,
        q_base,
        KV_INT64,
    )


# A mixed batch's decode rows read their top-k rows from its first decode
# row on, at any offset of the forward's workspace.
@gluon.jit(
    launch_metadata=_sparse_decode_launch_metadata,
    do_not_specialize=(
        "stride_lse_t",
        "stride_lse_h",
        "stride_lse_s",
        "num_kv_splits",
        "stride_lse_r",
        "split_tiles",
    ),
    do_not_specialize_on_alignment=("topk_indices", "topk_lens"),
)
def _dsa_sparse_decode_fp8_kernel(
    q,
    kv,
    topk_indices,
    topk_lens,
    out,
    partial_lse,
    stride_q_t: tl.int64,
    stride_q_h: tl.int64,
    stride_kv_t: tl.int64,
    stride_o_t: tl.int64,
    stride_o_h: tl.int64,
    stride_o_s: tl.int64,
    stride_lse_t: tl.int64,
    stride_lse_h: tl.int64,
    stride_lse_s: tl.int64,
    stride_topk_t: tl.int64,
    scale_log2: tl.float32,
    num_heads: tl.int32,
    num_kv_splits: tl.int32,
    # Bytes of the KV pool the gather's buffer descriptor admits, as the bits
    # of an unsigned 32-bit value (0 with KV_INT64).
    kv_bytes: tl.int32,
    # With Q_LOCAL_HEADS a rank-major query writes DCP records: head
    # r * Q_LOCAL_HEADS + h sits at rank r's stride (query, output and LSE),
    # and a row splits only into as many parts as its live tiles fill
    # split_tiles each (at most num_kv_splits); split 0 is the record.
    stride_q_r: tl.int64,
    stride_o_r: tl.int64,
    stride_lse_r: tl.int64,
    split_tiles: tl.int32,
    TOPK: gl.constexpr,
    BLOCK_H: gl.constexpr,
    TILE_K: gl.constexpr,
    D_V: gl.constexpr,
    D_ROPE: gl.constexpr,
    NATIVE_E5M2: gl.constexpr,
    SPLIT_KV: gl.constexpr,
    KV_STAGES: gl.constexpr,
    KV_INT64: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    Q_LOCAL_HEADS: gl.constexpr,
):
    """Native-FP8 sparse MLA decode with 64 RoPE dims in 128-key tiles: the
    union-tile prefill core's products (``tile128._attend_tile``) over each
    row's own selection, for decode batches of at least
    ``_DECODE_CORE_MIN_ROWS`` rows. Same contract as
    ``_dsa_sparse_prefill_fp8_kernel`` without an unsplit LSE: a split's
    normalized partial and natural-log LSE, or the unsplit row.

    A program takes one row, ``BLOCK_H`` (32, the MFMA's M) of its heads and
    a contiguous range of its selection's 128-key tiles (a split), in the
    order the top-k leaf emitted them. Against the 64-key core's 16-head
    tiles a step runs full-rate 32x32x64 FP8 MFMAs over twice the keys with
    fewer barriers a key, so a decode's few tiles a program end sooner.
    ``KV_STAGES = 2`` gathers tile ``t + 1`` while tile ``t``'s products run
    (one program a CU: its LDS holds both stages); one stage leaves room for
    two programs a CU.

    With ``Q_LOCAL_HEADS`` (a KVP rank's decode over a rank-major query
    gather) every split stores its normalized partial and natural-log LSE as
    a DCP record (``SPLIT_KV``); a row splits only as its live tiles fill
    ``split_tiles`` each, so a one-split row's record is final.
    """
    PHASE: gl.constexpr = 128
    gl.static_assert(BLOCK_H == 32)
    gl.static_assert((Q_LOCAL_HEADS == 0) | SPLIT_KV)
    gl.static_assert(D_V == 4 * PHASE)
    gl.static_assert((KV_STAGES == 1) | (KV_STAGES == 2))
    mfma: gl.constexpr = gl.amd.cdna4.AMDMFMALayout(
        version=4, instr_shape=[32, 32, 64], transposed=True, warps_per_cta=[1, 4]
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, mfma)
    key_layout: gl.constexpr = gl.SliceLayout(0, mfma)
    dot_q: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=16)
    blk_klora: gl.constexpr = _klora_gather_layout(D_V, TILE_K)
    blk_krope: gl.constexpr = _krope_gather_layout(D_ROPE, TILE_K)
    sh_klora: gl.constexpr = _klora_shared_layout(D_V, TILE_K, 16)
    sh_krope: gl.constexpr = _krope_shared_layout(D_ROPE, TILE_K)
    sh_probs: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[TILE_K, 8]], [BLOCK_H, TILE_K], [1, 0]
    )
    smem_dtype: gl.constexpr = gl.float8e5 if NATIVE_E5M2 else gl.float8e4nv

    # Consecutive rows (a request's verify rows) run on one XCD at about the
    # same time, so the keys they share hit its L2.
    num_rows = gl.num_programs(axis=0)
    num_groups = gl.num_programs(axis=1)
    program = _remap_xcd(
        gl.program_id(axis=0)
        + num_rows * (gl.program_id(axis=1) + num_groups * gl.program_id(axis=2)),
        num_rows * num_groups * gl.num_programs(axis=2),
        NUM_XCDS,
    )
    token_idx = program % num_rows
    hg_offset = program // num_rows % num_groups * BLOCK_H
    if SPLIT_KV:
        split_idx = program // (num_rows * num_groups)
    else:
        split_idx: gl.constexpr = 0
    valid_len = gl.minimum(gl.maximum(gl.load(topk_lens + token_idx), 0), TOPK)
    total_tiles = gl.cdiv(valid_len, TILE_K)
    if SPLIT_KV:
        if Q_LOCAL_HEADS:
            row_splits = gl.minimum(
                num_kv_splits, gl.maximum(gl.cdiv(total_tiles, split_tiles), 1)
            )
            # Before any load or copy: nothing may be in flight.
            if split_idx >= row_splits:
                return
        else:
            row_splits = num_kv_splits
        tile_start = (split_idx * total_tiles) // row_splits
        tile_end = ((split_idx + 1) * total_tiles) // row_splits
    else:
        tile_start = 0
        tile_end = total_tiles
    # Selection offsets stay 32-bit: the launcher bounds the selection below
    # 2**31 bytes.
    idx_row = (token_idx.to(tl.int64) * stride_topk_t).to(tl.int32)
    # A tile's slots: one load a lane, a tile ahead, shared with the gather
    # and mask layouts through LDS.
    entry_layout: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    local_entry = gl.arange(0, TILE_K, layout=entry_layout)
    entries = _selected_slots(
        topk_indices, idx_row, tile_start, valid_len, local_entry, TILE_K
    )

    # The query block in registers: MFMA row m is head hg_offset + m.
    offs_m_q = gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, dot_q))
    head_q = hg_offset + offs_m_q
    mask_m_q = head_q < num_heads
    if Q_LOCAL_HEADS:
        q_row_offs = (
            (head_q // Q_LOCAL_HEADS).to(tl.int64) * stride_q_r
            + token_idx.to(tl.int64) * stride_q_t
            + (head_q % Q_LOCAL_HEADS).to(tl.int64) * stride_q_h
        )
    else:
        q_row_offs = (
            token_idx.to(tl.int64) * stride_q_t + head_q.to(tl.int64) * stride_q_h
        )
    # The row's first head: what an empty slot's 64-bit gather reads.
    q_fallback = token_idx.to(tl.int64) * stride_q_t
    q0 = _q_operand(q, q_row_offs, mask_m_q, 0, dot_q, PHASE)
    q1 = _q_operand(q, q_row_offs, mask_m_q, PHASE, dot_q, PHASE)
    q2 = _q_operand(q, q_row_offs, mask_m_q, 2 * PHASE, dot_q, PHASE)
    q3 = _q_operand(q, q_row_offs, mask_m_q, 3 * PHASE, dot_q, PHASE)
    q_rope = _q_operand(q, q_row_offs, mask_m_q, D_V, dot_q, D_ROPE)
    offs_v_klora = gl.arange(0, D_V, layout=gl.SliceLayout(1, blk_klora))
    offs_r_krope = gl.arange(0, D_ROPE, layout=gl.SliceLayout(1, blk_krope))
    smem_klora = gl.allocate_shared_memory(
        smem_dtype, [KV_STAGES, D_V, TILE_K], layout=sh_klora
    )
    smem_krope = gl.allocate_shared_memory(
        smem_dtype, [KV_STAGES, D_ROPE, TILE_K], layout=sh_krope
    )
    smem_entries = gl.allocate_shared_memory(
        gl.int32,
        [KV_STAGES, TILE_K],
        layout=gl.SwizzledSharedLayout(1, 1, 1, order=[0]),
    )
    smem_probs = gl.allocate_shared_memory(
        smem_dtype, [BLOCK_H, TILE_K], layout=sh_probs
    )
    smem_max = gl.allocate_shared_memory(
        gl.float32, [BLOCK_H, 4], layout=gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    )

    m_i = gl.full([BLOCK_H], float("-inf"), dtype=gl.float32, layout=row_layout)
    # Row sums stay per wave until the end: no cross-wave sum a step.
    l_part = _wave_row_sums(gl.zeros([BLOCK_H, TILE_K], dtype=gl.float32, layout=mfma))
    acc0 = gl.zeros([BLOCK_H, PHASE], dtype=gl.float32, layout=mfma)
    acc1 = gl.zeros([BLOCK_H, PHASE], dtype=gl.float32, layout=mfma)
    acc2 = gl.zeros([BLOCK_H, PHASE], dtype=gl.float32, layout=mfma)
    acc3 = gl.zeros([BLOCK_H, PHASE], dtype=gl.float32, layout=mfma)
    if KV_STAGES == 2:
        # Stage 0 takes the split's first tile before the loop (no pool row
        # for an empty split).
        smem_entries.index(0).store(entries)
        entries = _selected_slots(
            topk_indices, idx_row, tile_start + 1, valid_len, local_entry, TILE_K
        )
        gl.barrier()
        _gather_selected(
            smem_klora.index(0),
            smem_krope.index(0),
            smem_entries.index(0),
            kv,
            kv_bytes,
            stride_kv_t,
            offs_v_klora,
            offs_r_krope,
            q,
            q_fallback,
            blk_klora,
            blk_krope,
            D_V,
            KV_INT64,
        )
        gl.amd.cdna4.async_copy.commit_group()
    for tile in range(tile_start, tile_end):
        if KV_STAGES == 2:
            stage = (tile - tile_start) % 2
            # Every wave has finished tile - 1, which read the other stage.
            smem_entries.index(1 - stage).store(entries)
            entries = _selected_slots(
                topk_indices, idx_row, tile + 2, valid_len, local_entry, TILE_K
            )
            gl.barrier()
            # Past the split's last tile this stages empty slots, unused: a
            # branch around the copies costs more.
            _gather_selected(
                smem_klora.index(1 - stage),
                smem_krope.index(1 - stage),
                smem_entries.index(1 - stage),
                kv,
                kv_bytes,
                stride_kv_t,
                offs_v_klora,
                offs_r_krope,
                q,
                q_fallback,
                blk_klora,
                blk_krope,
                D_V,
                KV_INT64,
            )
            gl.amd.cdna4.async_copy.commit_group()
            member = smem_entries.index(stage).load(key_layout) >= 0
            gl.amd.cdna4.async_copy.wait_group(1)
        else:
            stage = 0
            smem_entries.index(0).store(entries)
            entries = _selected_slots(
                topk_indices, idx_row, tile + 1, valid_len, local_entry, TILE_K
            )
            _gather_selected(
                smem_klora.index(0),
                smem_krope.index(0),
                smem_entries.index(0),
                kv,
                kv_bytes,
                stride_kv_t,
                offs_v_klora,
                offs_r_krope,
                q,
                q_fallback,
                blk_klora,
                blk_krope,
                D_V,
                KV_INT64,
            )
            gl.amd.cdna4.async_copy.commit_group()
            member = smem_entries.index(0).load(key_layout) >= 0
            gl.amd.cdna4.async_copy.wait_group(0)
        m_i, l_part, acc0, acc1, acc2, acc3 = _attend_tile(
            q0,
            q1,
            q2,
            q3,
            q_rope,
            smem_klora.index(stage),
            smem_krope.index(stage),
            smem_probs,
            smem_max,
            member[None, :],
            scale_log2,
            m_i,
            l_part,
            acc0,
            acc1,
            acc2,
            acc3,
            mfma,
        )
    gl.amd.cdna4.async_copy.wait_group(0)

    # Rows (or splits) without a live key store zeros and LSE -inf.
    head_m = hg_offset + gl.arange(0, BLOCK_H, layout=row_layout)
    mask_m = head_m < num_heads
    if Q_LOCAL_HEADS:
        rank_m = (head_m // Q_LOCAL_HEADS).to(tl.int64)
        local_m = (head_m % Q_LOCAL_HEADS).to(tl.int64)
        o_row = (
            rank_m * stride_o_r
            + token_idx.to(tl.int64) * stride_o_t
            + local_m * stride_o_h
        )
        lse_offs = (
            rank_m * stride_lse_r
            + token_idx.to(tl.int64) * stride_lse_t
            + local_m * stride_lse_h
        )
    else:
        o_row = token_idx.to(tl.int64) * stride_o_t + head_m.to(tl.int64) * stride_o_h
        lse_offs = (
            token_idx.to(tl.int64) * stride_lse_t + head_m.to(tl.int64) * stride_lse_h
        )
    if SPLIT_KV:
        o_row += split_idx.to(tl.int64) * stride_o_s
        lse_offs += split_idx.to(tl.int64) * stride_lse_s
    l_i = _store_rows(out, acc0, acc1, acc2, acc3, l_part, o_row, mask_m, mfma)
    if SPLIT_KV:
        gl.amd.cdna4.buffer_store(
            stored_value=_natural_lse(m_i, l_i),
            ptr=partial_lse,
            offsets=lse_offs.to(tl.int32),
            mask=mask_m,
        )


@triton.jit(
    do_not_specialize=(
        "stride_lse_t",
        "stride_lse_h",
        "stride_lo_t",
        "stride_lo_h",
        "num_kv_splits",
    )
)
def _dsa_dense_mfma_reduce_kernel(
    partial_out,
    partial_lse,
    out,
    lse_out,
    stride_po_t,
    stride_po_h,
    stride_lse_t,
    stride_lse_h,
    stride_lse_s,
    stride_o_t,
    stride_o_h,
    stride_lo_t,
    stride_lo_h,
    num_kv_splits,
    D_V: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    STORE_LSE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    offs_v = tl.arange(0, D_V)
    lse_base = token_idx * stride_lse_t + head_idx * stride_lse_h
    partial_base = token_idx * stride_po_t + head_idx * stride_po_h

    max_lse = -float("inf")
    for split_idx in tl.static_range(MAX_SPLITS):
        split_lse = tl.load(
            partial_lse + lse_base + split_idx * stride_lse_s,
            mask=split_idx < num_kv_splits,
            other=-float("inf"),
        )
        max_lse = tl.maximum(max_lse, split_lse)

    denom = 0.0
    acc = tl.zeros([D_V], dtype=tl.float32)
    safe_max_lse = tl.where(max_lse > -float("inf"), max_lse, 0.0)
    for split_idx in tl.static_range(MAX_SPLITS):
        live = split_idx < num_kv_splits
        split_lse = tl.load(
            partial_lse + lse_base + split_idx * stride_lse_s,
            mask=live,
            other=-float("inf"),
        )
        split_valid = split_lse > -float("inf")
        safe_split_lse = tl.where(split_valid, split_lse, 0.0)
        weight = tl.where(split_valid, tl.exp(safe_split_lse - safe_max_lse), 0.0)
        partial = tl.load(
            partial_out + partial_base + split_idx * D_V + offs_v,
            mask=live,
            other=0.0,
        ).to(tl.float32)
        acc += weight * partial
        denom += weight

    safe_denom = tl.where(denom > 0.0, denom, 1.0)
    result = tl.where(denom > 0.0, acc / safe_denom, 0.0)
    tl.store(out + token_idx * stride_o_t + head_idx * stride_o_h + offs_v, result)
    if STORE_LSE:
        tl.store(
            lse_out + token_idx * stride_lo_t + head_idx * stride_lo_h,
            tl.where(denom > 0.0, safe_max_lse + tl.log(safe_denom), -float("inf")),
        )


@triton.jit(
    do_not_specialize=(
        "stride_s",
        "stride_r",
        "stride_t",
        "stride_h",
        "stride_lse_s",
        "stride_lse_r",
        "stride_lse_t",
        "stride_lse_h",
        "num_kv_splits",
        "topk_width",
        "tile_k",
        "split_tiles",
    ),
    # A mixed batch hands the decode rows' lengths at any row offset.
    do_not_specialize_on_alignment=("topk_lens",),
)
def _dsa_dense_mfma_records_reduce_kernel(
    records,
    records_lse,
    topk_lens,
    # Split s of head r * LOCAL_HEADS + h sits at records[s, r, token, h]
    # (its LSE likewise); split 0 is the record, which the merge overwrites.
    # Value strides count pairs of elements.
    stride_s,
    stride_r,
    stride_t,
    stride_h,
    stride_lse_s,
    stride_lse_r,
    stride_lse_t,
    stride_lse_h,
    num_heads,
    # A row ran as many splits as its live tiles fill split_tiles each, at
    # most num_kv_splits; the core stored a one-split row's record itself.
    num_kv_splits,
    topk_width,
    tile_k,
    split_tiles,
    LOCAL_HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    D_V: tl.constexpr,
):
    # Pairs keep the value accesses provably 4-byte aligned.
    stride_s = stride_s * 2
    stride_r = stride_r * 2
    stride_t = stride_t * 2
    stride_h = stride_h * 2
    token_idx = tl.program_id(0)
    valid_len = tl.load(topk_lens + token_idx).to(tl.int32)
    total_tiles = tl.cdiv(tl.minimum(tl.maximum(valid_len, 0), topk_width), tile_k)
    row_splits = tl.minimum(
        num_kv_splits, tl.maximum(tl.cdiv(total_tiles, split_tiles), 1)
    )
    if row_splits == 1:
        return
    offs_h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < num_heads
    rank = offs_h // LOCAL_HEADS
    head = offs_h % LOCAL_HEADS
    base = rank * stride_r + token_idx * stride_t + head * stride_h
    lse_base = rank * stride_lse_r + token_idx * stride_lse_t + head * stride_lse_h
    offs_v = tl.arange(0, D_V)

    max_lse = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    for split_idx in range(row_splits):
        split_lse = tl.load(
            records_lse + lse_base + split_idx * stride_lse_s,
            mask=mask_h,
            other=-float("inf"),
        )
        max_lse = tl.maximum(max_lse, split_lse)

    denom = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, D_V], dtype=tl.float32)
    safe_max_lse = tl.where(max_lse > -float("inf"), max_lse, 0.0)
    for split_idx in range(row_splits):
        split_lse = tl.load(
            records_lse + lse_base + split_idx * stride_lse_s,
            mask=mask_h,
            other=-float("inf"),
        )
        split_valid = split_lse > -float("inf")
        safe_split_lse = tl.where(split_valid, split_lse, 0.0)
        weight = tl.where(split_valid, tl.exp(safe_split_lse - safe_max_lse), 0.0)
        partial = tl.load(
            records + base[:, None] + split_idx * stride_s + offs_v[None, :],
            mask=mask_h[:, None],
            other=0.0,
        ).to(tl.float32)
        acc += weight[:, None] * partial
        denom += weight

    safe_denom = tl.where(denom > 0.0, denom, 1.0)
    result = tl.where(denom[:, None] > 0.0, acc / safe_denom[:, None], 0.0)
    # The merge overwrites split 0 in place, and every warp reads its LSE: no
    # warp may store before all have loaded.
    tl.debug_barrier()
    tl.store(records + base[:, None] + offs_v[None, :], result, mask=mask_h[:, None])
    tl.store(
        records_lse + lse_base,
        tl.where(denom > 0.0, safe_max_lse + tl.log(safe_denom), -float("inf")),
        mask=mask_h,
    )


# How _dsa_dense_mfma_reduce_kernel's 32-split build rounds `acc += weight *
# partial`: bit s set where split s adds a rounded product, clear where it is
# one FMA, for even and odd latents. The projected reduction repeats it.
_REDUCE32_ROUNDED_PRODUCTS_EVEN = 0b1110
_REDUCE32_ROUNDED_PRODUCTS_ODD = 0b1111


def _reduce_project_launch_metadata(grid, kernel, args):
    """The merge reads every row's split partials and LSEs once; the value
    columns are counted once although programs of other rows re-read them."""
    tokens = args["num_tokens"]
    heads, d_v, n = args["HEADS"], args["D_V"], args["N"]
    splits = args["num_kv_splits"]
    partial_bytes = tokens * heads * splits * d_v * args["partial_out"].element_size()
    weight_bytes = heads * n * d_v * args["weight"].element_size()
    out_bytes = tokens * heads * n * args["out"].element_size()
    if args["FP8_OUT"]:
        # One E4M3 code a value and one FP32 scale a 128-column group.
        out_bytes += tokens * heads * n * (1 + 4 / _FP8_GROUP_COLUMNS)
    return {
        "name": kernel.name,
        "flops": 2 * tokens * heads * d_v * (n + splits),
        "bytes": partial_bytes + tokens * heads * splits * 4 + weight_bytes + out_bytes,
    }


@gluon.jit
def _stage_value_columns(
    smem_w,
    weight,
    head,
    n0,
    stride_w_h,
    stride_w_n,
    D_V: gl.constexpr,
    PASS_N: gl.constexpr,
):
    """Copy value columns ``[n0, n0 + PASS_N)`` of ``head`` (``weight`` is
    ``[heads, N, D_V]``) into ``smem_w`` ``[D_V, PASS_N]``, one commit group."""
    w_copy: gl.constexpr = gl.BlockedLayout(
        [8, 1], [64, 1], [1, gl.num_warps()], [0, 1]
    )
    offs_wk = gl.arange(0, D_V, layout=gl.SliceLayout(1, w_copy))
    offs_wn = n0 + gl.arange(0, PASS_N, layout=gl.SliceLayout(0, w_copy))
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smem_w,
        weight,
        (head * stride_w_h + offs_wn[None, :] * stride_w_n + offs_wk[:, None]).to(
            gl.int32
        ),
    )
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _store_projected_values(
    projected,
    gate_raw,
    out,
    rows,
    cols,
    stride_out_t,
    mask,
    GATE: gl.constexpr,
):
    """Round ``projected`` to ``out``'s dtype (after ``sigmoid(gate_raw)`` of
    the rounded values when ``GATE``) and store it at ``rows`` x ``cols``;
    returns the stored values."""
    if GATE:
        projected = projected.to(out.dtype.element_ty).to(gl.float32) * (
            1.0 / (1.0 + gl.exp(-gate_raw.to(gl.float32)))
        )
    values = projected.to(out.dtype.element_ty)
    gl.amd.cdna4.buffer_store(
        stored_value=values,
        ptr=out,
        offsets=(rows[:, None] * stride_out_t + cols[None, :]).to(gl.int32),
        mask=mask,
    )
    return values


@gluon.jit
def _fp8_group_codes(values, inverse_scale, code_ty: gl.constexpr):
    """E4M3 codes of ``values`` times their row's ``inverse_scale``, clamped
    to the finite E4M3 range as the token-group quantizer does."""
    scaled = values.to(gl.float32) * inverse_scale[:, None]
    return gl.minimum(gl.maximum(scaled, -448.0), 448.0).to(code_ty)


@gluon.jit(
    launch_metadata=_reduce_project_launch_metadata,
    do_not_specialize=(
        "num_tokens",
        "stride_lse_t",
        "stride_lse_h",
        "stride_lse_s",
        "num_kv_splits",
    ),
)
def _dsa_dense_mfma_reduce_project_kernel(
    partial_out,
    partial_lse,
    weight,
    gate,
    out,
    num_tokens,
    stride_po_t,
    stride_po_h,
    stride_po_s,
    stride_lse_t,
    stride_lse_h,
    stride_lse_s,
    stride_w_h,
    stride_w_n,
    stride_gate_t,
    stride_out_t,
    num_kv_splits,
    # Trailing, so the BF16-only binary keeps its argument layout.
    fp8_out,
    fp8_scales,
    stride_fp8_t,
    stride_scale_t,
    HEADS: gl.constexpr,
    D_V: gl.constexpr,
    N: gl.constexpr,
    BLOCK_T: gl.constexpr,
    BLOCK_N: gl.constexpr,
    MAX_SPLITS: gl.constexpr,
    ROUNDED_EVEN: gl.constexpr,
    ROUNDED_ODD: gl.constexpr,
    GATE: gl.constexpr,
    FP8_OUT: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """``_dsa_dense_mfma_reduce_kernel`` and the gated grouped value GEMM
    (``gluon_mm_a16w16_medium_gfx950``) in one launch, bit for bit.

    A program merges the splits of ``BLOCK_T`` tokens of one head as the
    reduction does, rounds the latents to BF16 and projects them onto
    ``BLOCK_N`` value columns with the GEMM's MFMA chain, so no program waits
    for another's latents. ``weight`` is ``[heads, N, D_V]``; ``gate`` and
    ``out`` are ``[tokens, heads * N]`` rows.

    With ``FP8_OUT`` a program owns one 128-column group of its rows
    (``BLOCK_N == 128``) and also quantizes the stored BF16 values as the
    token-group quantizer's reciprocal form does: E4M3 codes into ``fp8_out``
    (``[tokens, heads * N]``) and one FP32 scale a row and group into
    ``fp8_scales`` (``[tokens, heads * N / 128]``). It projects the group in
    two passes of 64 columns: the partials and both passes' value columns do
    not fit LDS together, so the second pass's columns land in the partials'
    LDS once the merge has read them.
    """
    NUM_WARPS: gl.constexpr = gl.num_warps()
    NUM_PASSES: gl.constexpr = 2 if FP8_OUT else 1
    PASS_N: gl.constexpr = BLOCK_N // NUM_PASSES
    gl.static_assert(not FP8_OUT or BLOCK_N == 128)
    num_t = gl.cdiv(num_tokens, BLOCK_T)
    num_n: gl.constexpr = N // BLOCK_N
    pid = gl.program_id(axis=0)
    if NUM_XCDS > 1:
        # One XCD's programs share its heads' value columns in L2.
        pid = _remap_xcd(pid, HEADS * num_t * num_n, NUM_XCDS)
    head = pid // (num_t * num_n)
    t0 = (pid % (num_t * num_n)) // num_n * BLOCK_T
    n0 = pid % num_n * BLOCK_N

    # The GEMM's MFMA: its instruction, operand width and K order.
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, NUM_WARPS],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    comb: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [1, NUM_WARPS], [1, 0])
    lse_layout: gl.constexpr = gl.BlockedLayout([1, 1], [64, 1], [NUM_WARPS, 1], [1, 0])
    flat: gl.constexpr = gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[1, 0]
    )
    sh_w: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]], [D_V, PASS_N], [0, 1]
    )

    # Loads complete in issue order: the split LSEs first, then the partials
    # and value columns as direct-to-LDS copies, then the gate.
    offs_ls = gl.arange(0, MAX_SPLITS, layout=gl.SliceLayout(1, lse_layout))
    offs_lt = t0 + gl.arange(0, BLOCK_T, layout=gl.SliceLayout(0, lse_layout))
    lse = gl.amd.cdna4.buffer_load(
        ptr=partial_lse,
        offsets=(
            offs_ls[:, None] * stride_lse_s
            + (offs_lt * stride_lse_t + head * stride_lse_h)[None, :]
        ).to(gl.int32),
        mask=(offs_ls[:, None] < num_kv_splits) & (offs_lt[None, :] < num_tokens),
        other=-float("inf"),
    )

    # Row s * BLOCK_T + t holds split s of token t0 + t.
    p_vec: gl.constexpr = 128 // partial_out.dtype.element_ty.primitive_bitwidth
    p_copy: gl.constexpr = gl.BlockedLayout([1, p_vec], [1, 64], [NUM_WARPS, 1], [1, 0])
    smem_p = gl.allocate_shared_memory(
        partial_out.dtype.element_ty, [MAX_SPLITS * BLOCK_T, D_V], flat
    )
    offs_pr = gl.arange(0, MAX_SPLITS * BLOCK_T, layout=gl.SliceLayout(1, p_copy))
    offs_pv = gl.arange(0, D_V, layout=gl.SliceLayout(0, p_copy))
    p_split = offs_pr // BLOCK_T
    p_token = t0 + offs_pr % BLOCK_T
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smem_p,
        partial_out,
        (
            (p_split * stride_po_s + p_token * stride_po_t + head * stride_po_h)[
                :, None
            ]
            + offs_pv[None, :]
        ).to(gl.int32),
        mask=((p_split < num_kv_splits) & (p_token < num_tokens))[:, None],
    )
    gl.amd.cdna4.async_copy.commit_group()

    smem_w = gl.allocate_shared_memory(weight.dtype.element_ty, [D_V, PASS_N], sh_w)
    _stage_value_columns(
        smem_w, weight, head, n0, stride_w_h, stride_w_n, D_V=D_V, PASS_N=PASS_N
    )

    offs_cm = gl.arange(0, 16, layout=gl.SliceLayout(1, mfma))
    offs_cn = gl.arange(0, PASS_N, layout=gl.SliceLayout(0, mfma))
    rows = t0 + offs_cm
    row_mask = (offs_cm < BLOCK_T) & (rows < num_tokens)
    c_mask = row_mask[:, None] & (offs_cn < PASS_N)[None, :]
    cols = head * N + n0 + offs_cn
    gate_raw = None
    gate_raw1 = None
    if GATE:
        gate_offsets = (rows[:, None] * stride_gate_t + cols[None, :]).to(gl.int32)
        gate_raw = gl.amd.cdna4.buffer_load(
            ptr=gate, offsets=gate_offsets, mask=c_mask, other=0.0
        )
        if FP8_OUT:
            gate_raw1 = gl.amd.cdna4.buffer_load(
                ptr=gate, offsets=gate_offsets + PASS_N, mask=c_mask, other=0.0
            )

    # The reduction's split weights; the max is order-free.
    max_lse = gl.max(lse, axis=0)
    safe_max_lse = gl.where(max_lse > -float("inf"), max_lse, 0.0)
    lse_valid = lse > -float("inf")
    split_weights = gl.where(
        lse_valid, gl.exp(gl.where(lse_valid, lse, 0.0) - safe_max_lse[None, :]), 0.0
    )
    smem_l = gl.allocate_shared_memory(gl.float32, [MAX_SPLITS, BLOCK_T], flat)
    smem_l.store(split_weights)
    gl.amd.cdna4.async_copy.wait_group(1)
    gl.barrier()

    odd = (gl.arange(0, D_V, layout=gl.SliceLayout(0, comb)) % 2 == 1)[None, :]
    denom = gl.zeros([BLOCK_T, 1], gl.float32, comb)
    acc = gl.zeros([BLOCK_T, D_V], gl.float32, comb)
    for split_idx in gl.static_range(MAX_SPLITS):
        weight_s = smem_l.slice(split_idx, 1, 0).permute([1, 0]).load(comb)
        partial = gl.amd.cdna4.async_copy.load_shared_relaxed(
            smem_p.slice(split_idx * BLOCK_T, BLOCK_T, 0), comb
        ).to(gl.float32)
        if (ROUNDED_EVEN >> split_idx) & 1 and (ROUNDED_ODD >> split_idx) & 1:
            acc = acc + weight_s * partial
        elif (ROUNDED_ODD >> split_idx) & 1:
            acc = gl.where(
                odd, acc + weight_s * partial, gl.fma(weight_s, partial, acc)
            )
        elif (ROUNDED_EVEN >> split_idx) & 1:
            acc = gl.where(
                odd, gl.fma(weight_s, partial, acc), acc + weight_s * partial
            )
        else:
            acc = gl.fma(weight_s, partial, acc)
        denom += weight_s

    safe_denom = gl.where(denom > 0.0, denom, 1.0)
    latent = gl.where(denom > 0.0, acc / safe_denom, 0.0)

    # MFMA rows past BLOCK_T read stale LDS; their outputs are never stored.
    sh_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]], [16, D_V], [1, 0]
    )
    smem_a = gl.allocate_shared_memory(gl.bfloat16, [16, D_V], sh_a)
    smem_a.slice(0, BLOCK_T, 0).store(latent.to(gl.bfloat16))
    if FP8_OUT:
        # Every warp has read the partials: the second pass's value columns,
        # allocated past the partials' last use, take their LDS while the
        # first pass projects.
        gl.barrier()
        smem_w1 = gl.allocate_shared_memory(
            weight.dtype.element_ty, [D_V, PASS_N], sh_w
        )
        _stage_value_columns(
            smem_w1,
            weight,
            head,
            n0 + PASS_N,
            stride_w_h,
            stride_w_n,
            D_V=D_V,
            PASS_N=PASS_N,
        )
        gl.amd.cdna4.async_copy.wait_group(1)
    else:
        gl.amd.cdna4.async_copy.wait_group(0)
    gl.barrier()
    latent_a = smem_a.load(dot_a)
    projected = gl.amd.cdna4.mfma(
        latent_a,
        gl.amd.cdna4.async_copy.load_shared_relaxed(smem_w, dot_b),
        gl.zeros([16, PASS_N], gl.float32, mfma),
    )
    values = _store_projected_values(
        projected, gate_raw, out, rows, cols, stride_out_t, c_mask, GATE=GATE
    )
    if FP8_OUT:
        gl.amd.cdna4.async_copy.wait_group(0)
        gl.barrier()
        projected1 = gl.amd.cdna4.mfma(
            latent_a,
            gl.amd.cdna4.async_copy.load_shared_relaxed(smem_w1, dot_b),
            gl.zeros([16, PASS_N], gl.float32, mfma),
        )
        values1 = _store_projected_values(
            projected1,
            gate_raw1,
            out,
            rows,
            cols + PASS_N,
            stride_out_t,
            c_mask,
            GATE=GATE,
        )
        # The token-group quantizer's reciprocal form on the stored values.
        amax = gl.maximum(
            gl.max(gl.abs(values.to(gl.float32)), axis=1),
            gl.max(gl.abs(values1.to(gl.float32)), axis=1),
        )
        scale = gl.maximum(amax, 1e-10) / 448.0
        inverse_scale = 1.0 / scale
        code_ty: gl.constexpr = fp8_out.dtype.element_ty
        fp8_offsets = (rows[:, None] * stride_fp8_t + cols[None, :]).to(gl.int32)
        gl.amd.cdna4.buffer_store(
            stored_value=_fp8_group_codes(values, inverse_scale, code_ty),
            ptr=fp8_out,
            offsets=fp8_offsets,
            mask=c_mask,
        )
        gl.amd.cdna4.buffer_store(
            stored_value=_fp8_group_codes(values1, inverse_scale, code_ty),
            ptr=fp8_out,
            offsets=fp8_offsets + PASS_N,
            mask=c_mask,
        )
        gl.amd.cdna4.buffer_store(
            stored_value=scale,
            ptr=fp8_scales,
            offsets=(rows * stride_scale_t + (head * N + n0) // BLOCK_N).to(gl.int32),
            mask=row_mask,
        )


@gluon.jit
def _dsa_dense_kv_kernel(
    q,
    kv,
    topk_indices,
    topk_lens,
    out,
    lse,
    num_heads: gl.constexpr,
    head_dim: gl.constexpr,
    kv_lora_rank: gl.constexpr,
    qk_rope_head_dim: gl.constexpr,
    kv_dim: gl.constexpr,
    topk: gl.constexpr,
    softmax_scale: gl.constexpr,
    BLOCK_TOPK: gl.constexpr,
    BLOCK_V: gl.constexpr,
    STORE_LSE: gl.constexpr,
):
    token = gl.program_id(0)
    head = gl.program_id(1)
    v_block = gl.program_id(2)
    layout: gl.constexpr = _value_layout(gl.num_warps())
    topk_offsets = gl.arange(0, BLOCK_TOPK, layout=gl.SliceLayout(1, layout))
    v_offsets = v_block * BLOCK_V + gl.arange(
        0, BLOCK_V, layout=gl.SliceLayout(0, layout)
    )
    q_base = (token * num_heads + head) * head_dim
    valid_len = gl.load(topk_lens + token).to(gl.int32)
    max_score = gl.full((), -float("inf"), gl.float32)

    for start in range(0, topk, BLOCK_TOPK):
        cols = start + topk_offsets
        valid = cols < valid_len
        slots = gl.load(topk_indices + token * topk + cols, mask=valid, other=0).to(
            gl.int64
        )
        valid = valid & (slots >= 0)
        score = _dense_score(
            q,
            kv,
            slots,
            valid,
            q_base,
            kv_dim,
            kv_lora_rank,
            qk_rope_head_dim,
            BLOCK_TOPK,
            layout,
        )
        score = gl.where(valid, score * softmax_scale, -float("inf"))
        max_score = gl.maximum(max_score, gl.max(score, axis=0))

    denom = gl.full((), 0.0, gl.float32)
    acc = gl.full(
        [BLOCK_V],
        value=0.0,
        dtype=gl.float32,
        layout=gl.SliceLayout(0, layout),
    )
    v_mask = v_offsets < kv_lora_rank
    for start in range(0, topk, BLOCK_TOPK):
        cols = start + topk_offsets
        valid = cols < valid_len
        slots = gl.load(topk_indices + token * topk + cols, mask=valid, other=0).to(
            gl.int64
        )
        valid = valid & (slots >= 0)
        score = _dense_score(
            q,
            kv,
            slots,
            valid,
            q_base,
            kv_dim,
            kv_lora_rank,
            qk_rope_head_dim,
            BLOCK_TOPK,
            layout,
        )
        score = gl.where(valid, score * softmax_scale, -float("inf"))
        probs = gl.exp(score - max_score)
        probs = gl.where(valid, probs, 0.0)
        denom += gl.sum(probs, axis=0)
        v_vals = gl.load(
            kv + slots[:, None] * kv_dim + v_offsets[None, :],
            mask=valid[:, None] & v_mask[None, :],
            other=0.0,
        ).to(gl.float32)
        acc += gl.sum(probs[:, None] * v_vals, axis=0)

    result = acc / denom
    result = gl.where(denom > 0.0, result, 0.0)
    out_base = (token * num_heads + head) * kv_lora_rank
    gl.store(out + out_base + v_offsets, result, mask=v_mask)
    if STORE_LSE:
        if v_block == 0:
            row_lse = gl.where(denom > 0.0, max_score + gl.log(denom), -float("inf"))
            gl.store(lse + token * num_heads + head, row_lse)


@gluon.jit
def _dsa_packed_kv_kernel(
    q,
    kv_fp8,
    kv_scale,
    kv_rope,
    topk_indices,
    topk_lens,
    out,
    lse,
    num_heads: gl.constexpr,
    head_dim: gl.constexpr,
    kv_lora_rank: gl.constexpr,
    qk_rope_head_dim: gl.constexpr,
    row_bytes: gl.constexpr,
    topk: gl.constexpr,
    softmax_scale: gl.constexpr,
    BLOCK_TOPK: gl.constexpr,
    BLOCK_V: gl.constexpr,
    STORE_LSE: gl.constexpr,
):
    token = gl.program_id(0)
    head = gl.program_id(1)
    v_block = gl.program_id(2)
    layout: gl.constexpr = _value_layout(gl.num_warps())
    topk_offsets = gl.arange(0, BLOCK_TOPK, layout=gl.SliceLayout(1, layout))
    v_offsets = v_block * BLOCK_V + gl.arange(
        0, BLOCK_V, layout=gl.SliceLayout(0, layout)
    )
    q_base = (token * num_heads + head) * head_dim
    valid_len = gl.load(topk_lens + token).to(gl.int32)
    max_score = gl.full((), -float("inf"), gl.float32)

    for start in range(0, topk, BLOCK_TOPK):
        cols = start + topk_offsets
        valid = cols < valid_len
        slots = gl.load(topk_indices + token * topk + cols, mask=valid, other=0).to(
            gl.int64
        )
        valid = valid & (slots >= 0)
        score = _packed_score(
            q,
            kv_fp8,
            kv_scale,
            kv_rope,
            slots,
            valid,
            q_base,
            row_bytes,
            kv_lora_rank,
            qk_rope_head_dim,
            BLOCK_TOPK,
            layout,
        )
        score = gl.where(valid, score * softmax_scale, -float("inf"))
        max_score = gl.maximum(max_score, gl.max(score, axis=0))

    denom = gl.full((), 0.0, gl.float32)
    acc = gl.full(
        [BLOCK_V],
        value=0.0,
        dtype=gl.float32,
        layout=gl.SliceLayout(0, layout),
    )
    v_mask = v_offsets < kv_lora_rank
    for start in range(0, topk, BLOCK_TOPK):
        cols = start + topk_offsets
        valid = cols < valid_len
        slots = gl.load(topk_indices + token * topk + cols, mask=valid, other=0).to(
            gl.int64
        )
        valid = valid & (slots >= 0)
        score = _packed_score(
            q,
            kv_fp8,
            kv_scale,
            kv_rope,
            slots,
            valid,
            q_base,
            row_bytes,
            kv_lora_rank,
            qk_rope_head_dim,
            BLOCK_TOPK,
            layout,
        )
        score = gl.where(valid, score * softmax_scale, -float("inf"))
        probs = gl.exp(score - max_score)
        probs = gl.where(valid, probs, 0.0)
        denom += gl.sum(probs, axis=0)
        v_vals = gl.load(
            kv_fp8 + slots[:, None] * row_bytes + v_offsets[None, :],
            mask=valid[:, None] & v_mask[None, :],
            other=0.0,
        ).to(gl.float32)
        v_scale = gl.load(
            kv_scale
            + (
                slots[:, None] * row_bytes
                + kv_lora_rank
                + (v_offsets[None, :] // 128) * 4
            )
            // 4,
            mask=valid[:, None] & v_mask[None, :],
            other=0.0,
        ).to(gl.float32)
        acc += gl.sum(probs[:, None] * v_vals * v_scale, axis=0)

    result = acc / denom
    result = gl.where(denom > 0.0, result, 0.0)
    out_base = (token * num_heads + head) * kv_lora_rank
    gl.store(out + out_base + v_offsets, result, mask=v_mask)
    if STORE_LSE:
        if v_block == 0:
            row_lse = gl.where(denom > 0.0, max_score + gl.log(denom), -float("inf"))
            gl.store(lse + token * num_heads + head, row_lse)


def _flatten_packed_kv_cache(packed_kv_cache: torch.Tensor) -> torch.Tensor:
    if packed_kv_cache.dim() == 2:
        return packed_kv_cache
    return packed_kv_cache.reshape(-1, packed_kv_cache.shape[-1])


def _flatten_dense_kv_cache(kv_cache: torch.Tensor) -> torch.Tensor:
    if kv_cache.dim() == 2:
        return kv_cache
    if kv_cache.dim() == 3:
        return kv_cache.squeeze(1)
    if kv_cache.shape[1] == 1:
        kv_cache = kv_cache.permute(0, 2, 1, 3)
    return kv_cache.reshape(-1, kv_cache.shape[-1])


def _flatten_query(q: torch.Tensor) -> torch.Tensor:
    if q.dim() == 3:
        return q
    return q.reshape(-1, q.shape[-2], q.shape[-1])


def _check_inputs(
    q: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor | None,
    *,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    page_size: int,
) -> None:
    if q.dtype != torch.bfloat16 and q.dtype not in _FP8_DTYPES:
        raise TypeError(f"Gluon DSA supports BF16/FP8 q, got {q.dtype}")
    if page_size != 64:
        raise ValueError(f"Gluon DSA supports page_size=64, got {page_size}")
    if qk_nope_head_dim not in (128, 192, 256):
        raise ValueError(
            "Gluon DSA supports qk_nope_head_dim in {128, 192, 256}, got "
            f"{qk_nope_head_dim}"
        )
    if kv_lora_rank not in (128, 512):
        raise ValueError(
            f"Gluon DSA supports kv_lora_rank in {{128, 512}}, got {kv_lora_rank}"
        )
    if qk_rope_head_dim not in (0, 64):
        raise ValueError(
            f"Gluon DSA supports qk_rope_head_dim in {{0, 64}}, got {qk_rope_head_dim}"
        )
    expected_head_dim = int(kv_lora_rank) + int(qk_rope_head_dim)
    if q.shape[-1] != expected_head_dim:
        raise ValueError(
            "q head dim must equal kv_lora_rank + qk_rope_head_dim, got "
            f"q={q.shape[-1]}, expected={expected_head_dim}"
        )
    if topk_slots.dtype != torch.int32 or topk_slots.dim() != 2:
        raise ValueError("topk_slots must be int32 with shape [tokens, topk]")
    if topk_lens is None:
        raise ValueError("Gluon DSA requires topk_lens for this milestone")
    if topk_lens.dtype != torch.int32 or topk_lens.shape != (topk_slots.shape[0],):
        raise ValueError("topk_lens must be int32 with shape [tokens]")


def _output_dtype(q: torch.Tensor) -> torch.dtype:
    return torch.bfloat16 if q.dtype in _FP8_DTYPES else q.dtype


def _shares_storage(tensor: torch.Tensor, *others: torch.Tensor | None) -> bool:
    storage_ptr = tensor.untyped_storage().data_ptr()
    return any(
        other is not None and other.untyped_storage().data_ptr() == storage_ptr
        for other in others
    )


class _CorePlan(NamedTuple):
    """The selected-slot core a launch runs and its schedule.

    ``core`` names the kernel: ``"dense"`` (``_dsa_dense_mfma_kv_kernel``,
    double-buffered 32-key tiles, 64 without RoPE), ``"prefill_bf16"``
    (the same kernel with 64-head tiles, 16 heads per wave), ``"prefill_fp8"``
    (``_dsa_sparse_prefill_fp8_kernel``, 64-key tiles) or ``"decode_fp8"``
    (``_dsa_sparse_decode_fp8_kernel``, 128-key tiles). ``splits`` is its
    key splits and ``kv_stages`` the decode core's KV stages (1 for the
    others)."""

    core: str
    splits: int
    kv_stages: int


# Rows from which a native-FP8 decode with 64 RoPE dims runs the 128-key-tile
# decode core instead of the double-buffered 32-key-tile core. It beats the
# 64-key-tile core it replaces there, and the dense core from 8 rows.
# Below 32 rows only the projected decode takes it
# (``_PROJECTED_DECODE_CORE_MIN_ROWS``): the plain decode keeps the dense
# core's split schedule there, which Kimi-K3.1's projected decode
# (``_PROJECTED_VALUE_SHAPE``) repeats bit for bit.
_DECODE_CORE_MIN_ROWS = 32
_PROJECTED_DECODE_CORE_MIN_ROWS = 8
# Programs the decode core aims at: one a CU, each with two KV stages (its
# LDS holds both); past that one stage, two programs a CU.
_DECODE_CORE_PROGRAMS = _GFX950_COMPUTE_UNITS


def _uses_decode_core(
    *,
    tokens: int,
    native_fp8: bool,
    qk_rope_head_dim: int,
    returns_lse: bool,
    min_rows: int,
) -> bool:
    """Whether a decode of ``tokens`` rows runs the 128-key-tile decode core:
    native FP8 with 64 RoPE dims, at least ``min_rows`` rows. A decode
    returning its LSE (a KVP rank's partials) keeps the dense core, so its
    partials stay the bits the DCP records repeat."""
    return (
        native_fp8
        and int(qk_rope_head_dim) == 64
        and int(tokens) >= min_rows
        and not returns_lse
    )


def _decode_core_plan(
    *, tokens: int, heads: int, topk: int, min_splits: int
) -> _CorePlan:
    """The decode core's schedule: the most power-of-two key splits whose
    programs (rows x 32-head groups x splits) fit one a CU, at least
    ``min_splits`` and at most one 128-key tile a split; two KV stages while
    the programs fit one a CU, else one.

    Two stages pay off: rows of a few tiles a split end sooner when their
    next tile's gather runs under the current tile's products."""
    base = int(tokens) * triton.cdiv(int(heads), 32)
    fit = max(1, _DECODE_CORE_PROGRAMS // base)
    splits = max(
        min(1 << (fit.bit_length() - 1), triton.cdiv(int(topk), 128)), min_splits
    )
    kv_stages = 2 if base * splits <= _DECODE_CORE_PROGRAMS else 1
    return _CorePlan("decode_fp8", splits, kv_stages)


def _decode_plan(*, num_tokens: int, returns_lse: bool, **schedule) -> _CorePlan:
    """Select the core and key splits for ``num_tokens`` rows.
    With 64 RoPE dims, native FP8 prefill uses 64-key tiles and unsplit
    BF16 prefill with 64 heads shares each gather across all heads."""
    if not schedule["is_prefill"] and _uses_decode_core(
        tokens=num_tokens,
        native_fp8=schedule["native_fp8"],
        qk_rope_head_dim=schedule["qk_rope_head_dim"],
        returns_lse=returns_lse,
        min_rows=_DECODE_CORE_MIN_ROWS,
    ):
        return _decode_core_plan(
            tokens=num_tokens,
            heads=schedule["num_heads"],
            topk=schedule["topk_width"],
            min_splits=1,
        )
    splits = _select_num_kv_splits(num_tokens=num_tokens, **schedule)
    if schedule["is_prefill"] and int(schedule["qk_rope_head_dim"]) == 64:
        if schedule["native_fp8"]:
            return _CorePlan("prefill_fp8", splits, 1)
        if schedule["split_bf16"] and schedule["num_heads"] == 64 and splits == 1:
            return _CorePlan("prefill_bf16", splits, 1)
    return _CorePlan("dense", splits, 1)


def _tuned_bf16_schedule(num_heads: int, qk_rope_head_dim: int) -> bool:
    return num_heads == 16 and qk_rope_head_dim == 0


def _select_num_kv_splits(
    *,
    num_tokens: int,
    num_heads: int,
    topk_width: int,
    max_seqlen_k: int,
    is_fp8: bool,
    native_fp8: bool,
    split_bf16: bool,
    qk_rope_head_dim: int,
    is_prefill: bool,
) -> int:
    tuned_bf16 = not is_fp8 and _tuned_bf16_schedule(num_heads, qk_rope_head_dim)
    selected_keys = min(topk_width, max_seqlen_k)
    if not is_fp8 and (tuned_bf16 or is_prefill or not split_bf16):
        # The tuned schedule uses the original 32-key work estimate.
        if (
            tuned_bf16
            and 2048 <= topk_width <= 2051
            and triton.cdiv(selected_keys, 32) >= 64
        ):
            if num_tokens == 16:
                return 16
            if num_tokens == 64:
                return 4
        return 1
    tile_k = 64 if not is_fp8 and qk_rope_head_dim == 0 else 32
    work_tiles = triton.cdiv(selected_keys, tile_k)
    if work_tiles <= 8:
        return 1
    if (
        is_fp8
        and int(num_tokens) == 1
        and int(num_heads) == 16
        and int(topk_width) == 2048
        and work_tiles == 64
    ):
        return _GLM52_SINGLE_ROW_DECODE_SPLITS
    base_ctas = max(1, int(num_tokens) * triton.cdiv(int(num_heads), 16))
    if is_fp8 and native_fp8 and int(num_heads) == 16:
        # Large prefill grids already fill the two-wave occupancy target. Splitting
        # them would only multiply the full-rank reduction workspace.
        if is_prefill and base_ctas >= _GFX950_COMPUTE_UNITS * 2:
            return 1
        # Native FP8 DSA CTAs carry enough work that the generic two-wave
        # occupancy target oversplits medium/large graph batches. These
        # thresholds are expressed only in kernel shape terms and keep short
        # selected contexts on the generic schedule.
        if work_tiles >= 64:
            if int(num_tokens) >= 64:
                return 4
            if int(num_tokens) >= 8:
                return 8
        elif work_tiles >= 32 and (int(num_tokens) == 1 or int(num_tokens) >= 8):
            return 4
    return select_kv_splits(
        base_ctas=base_ctas,
        num_pages=work_tiles,
        sm_count=_GFX950_COMPUTE_UNITS,
    )


def _row_records_metadata(grid, kernel, args):
    # Capacity bound: every program gathers each of its row's TOPK keys.
    tokens, programs = grid[0], grid[1]
    heads, topk, d_v = args["num_heads"], args["TOPK"], args["D_V"]
    dim = d_v + args["D_ROPE"]
    return {
        "name": kernel.name,
        "flops8": 2 * tokens * heads * topk * (dim + d_v),
        "bytes": tokens
        * (
            topk * 4
            + programs * topk * dim * args["kv"].element_size()
            + heads * dim * args["q"].element_size()
            + heads * (d_v * args["out"].element_size() + 4)
        ),
    }


@gluon.jit(
    launch_metadata=_row_records_metadata,
    do_not_specialize=("stride_o_r", "stride_lse_r"),
    # A mixed batch hands the decode rows' lengths at any row offset.
    do_not_specialize_on_alignment=("topk_lens",),
)
def gluon_dsa_decode_dcp_records_row_gfx950(
    q,
    kv,
    topk_indices,
    topk_lens,
    out,
    partial_lse,
    stride_q_t: tl.int64,
    stride_q_h: tl.int64,
    stride_q_r: tl.int64,
    stride_kv_t: tl.int64,
    # Record strides count pairs of elements, keeping the stores provably
    # 4-byte aligned.
    stride_o_t: tl.int64,
    stride_o_h: tl.int64,
    stride_o_r: tl.int64,
    stride_lse_t: tl.int64,
    stride_lse_h: tl.int64,
    stride_lse_r: tl.int64,
    stride_topk_t: tl.int64,
    scale: tl.float32,
    num_heads: tl.int32,
    TOPK: gl.constexpr,
    D_V: gl.constexpr,
    D_ROPE: gl.constexpr,
    Q_LOCAL_HEADS: gl.constexpr,
    BLOCK_H: gl.constexpr,
    HEADS_PER_PROGRAM: gl.constexpr,
    TILE_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    PV_WARPS_M: gl.constexpr,
    PV_WARPS_N: gl.constexpr,
    KV_WIDE: gl.constexpr,
):
    """DCP records of one decode row's HEADS_PER_PROGRAM heads (padded to
    BLOCK_H), FP8 query and cache. Each key tile is gathered once for all of
    them through a NUM_BUFFERS-deep LDS ring; the indices of the tile
    NUM_BUFFERS - 1 later land with each tile. Scores run with the waves
    over heads, so the online softmax stays inside a wave."""
    NUM_WARPS: gl.constexpr = PV_WARPS_M * PV_WARPS_N
    IDX_SLOTS: gl.constexpr = 2 * NUM_BUFFERS - 1
    smem_dtype: gl.constexpr = gl.float8e4nv
    fp8_max: gl.constexpr = 448.0
    stride_o_t = stride_o_t * 2
    stride_o_h = stride_o_h * 2
    stride_o_r = stride_o_r * 2

    mfma_qk: gl.constexpr = gl.amd.cdna4.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[NUM_WARPS, 1],
    )
    mfma_acc: gl.constexpr = gl.amd.cdna4.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[PV_WARPS_M, PV_WARPS_N],
    )
    dot_q: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_qk, k_width=16
    )
    dot_k: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_qk, k_width=16
    )
    dot_p: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_acc, k_width=8
    )
    dot_v: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_acc, k_width=8
    )
    row_qk: gl.constexpr = gl.SliceLayout(1, mfma_qk)
    col_qk: gl.constexpr = gl.SliceLayout(0, mfma_qk)
    blk_klora: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[16, 1],
        threads_per_warp=[32, 2],
        warps_per_cta=[1, NUM_WARPS],
        order=[0, 1],
    )
    blk_krope: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[4, 1],
        threads_per_warp=[16, 4],
        warps_per_cta=[1, NUM_WARPS],
        order=[0, 1],
    )
    blk_idx: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    sh_klora: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[1024, 32]], [D_V, TILE_K], [0, 1]
    )
    sh_krope: gl.constexpr = gl.SwizzledSharedLayout(
        vec=16, per_phase=2, max_phase=8, order=[0, 1]
    )
    sh_probs: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[1024, 32]], [BLOCK_H, TILE_K], [1, 0]
    )
    sh_vec: gl.constexpr = gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[0]
    )

    token_idx = gl.program_id(axis=0)
    head_base = gl.program_id(axis=1) * HEADS_PER_PROGRAM
    valid_len = gl.minimum(
        gl.maximum(gl.load(topk_lens + token_idx).to(tl.int32), 0), TOPK
    )
    num_tiles = gl.maximum(gl.cdiv(valid_len, TILE_K), 1)
    topk_base = (token_idx.to(tl.int64) * stride_topk_t).to(tl.int32)

    smem_klora = gl.allocate_shared_memory(
        smem_dtype, [NUM_BUFFERS, D_V, TILE_K], layout=sh_klora
    )
    smem_krope = gl.allocate_shared_memory(
        smem_dtype, [NUM_BUFFERS, D_ROPE, TILE_K], layout=sh_krope
    )
    # 64-wide index slots keep their copies coalesced.
    smem_idx = gl.allocate_shared_memory(gl.int32, [IDX_SLOTS, 64], layout=sh_vec)
    smem_probs = gl.allocate_shared_memory(
        smem_dtype, [BLOCK_H, TILE_K], layout=sh_probs
    )

    offs_v_klora = gl.arange(0, D_V, layout=gl.SliceLayout(1, blk_klora))
    offs_r_krope = gl.arange(0, D_ROPE, layout=gl.SliceLayout(1, blk_krope))
    local_klora = gl.arange(0, TILE_K, layout=gl.SliceLayout(0, blk_klora))
    local_krope = gl.arange(0, TILE_K, layout=gl.SliceLayout(0, blk_krope))
    local_mma = gl.arange(0, TILE_K, layout=col_qk)
    local_idx = gl.arange(0, 64, layout=blk_idx)

    # The query in registers: head r * Q_LOCAL_HEADS + h of the rank-major query.
    offs_hq = gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, dot_q))
    mask_hq = (offs_hq < HEADS_PER_PROGRAM) & (head_base + offs_hq < num_heads)
    offs_hq = head_base + offs_hq
    q_rows = (
        token_idx.to(tl.int64) * stride_q_t
        + (offs_hq // Q_LOCAL_HEADS).to(tl.int64) * stride_q_r
        + (offs_hq % Q_LOCAL_HEADS).to(tl.int64) * stride_q_h
    )
    offs_dq = gl.arange(0, 128, layout=gl.SliceLayout(0, dot_q))
    q_offs = (q_rows[:, None] + offs_dq[None, :].to(tl.int64)).to(tl.int32)
    q_mask = mask_hq[:, None]
    q0 = gl.amd.cdna4.buffer_load(ptr=q, offsets=q_offs, mask=q_mask, other=0.0)
    q1 = gl.amd.cdna4.buffer_load(ptr=q, offsets=q_offs + 128, mask=q_mask, other=0.0)
    q2 = gl.amd.cdna4.buffer_load(ptr=q, offsets=q_offs + 256, mask=q_mask, other=0.0)
    q3 = gl.amd.cdna4.buffer_load(ptr=q, offsets=q_offs + 384, mask=q_mask, other=0.0)
    offs_rq = gl.arange(0, D_ROPE, layout=gl.SliceLayout(0, dot_q))
    q_r = gl.amd.cdna4.buffer_load(
        ptr=q,
        offsets=(q_rows[:, None] + (D_V + offs_rq[None, :]).to(tl.int64)).to(tl.int32),
        mask=q_mask,
        other=0.0,
    )

    # The first NUM_BUFFERS - 1 tiles' indices, then their gathers; each
    # gather's group carries the indices of the tile NUM_BUFFERS - 1 later.
    for s in gl.static_range(NUM_BUFFERS - 1):
        own = s * TILE_K + local_idx
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            dest=smem_idx.index(s),
            ptr=topk_indices,
            offsets=topk_base + own,
            mask=own < TOPK,
        )
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.wait_group(0)
    for s in gl.static_range(NUM_BUFFERS - 1):
        _dsa_row_gather_tile(
            kv,
            topk_indices,
            smem_klora.index(s),
            smem_krope.index(s),
            smem_idx.index(s),
            smem_idx.index((s + NUM_BUFFERS - 1) % IDX_SLOTS),
            s * TILE_K,
            (s + NUM_BUFFERS - 1) * TILE_K,
            True,
            topk_base,
            valid_len,
            stride_kv_t,
            offs_v_klora,
            offs_r_krope,
            local_klora,
            local_krope,
            local_idx,
            TOPK,
            D_V,
            TILE_K,
            blk_klora,
            blk_krope,
            KV_WIDE,
        )

    offs_h = gl.arange(0, BLOCK_H, layout=row_qk)
    mask_h = (offs_h < HEADS_PER_PROGRAM) & (head_base + offs_h < num_heads)
    offs_h = head_base + offs_h
    m_i = gl.full([BLOCK_H], float("-inf"), dtype=gl.float32, layout=row_qk)
    l_i = gl.full([BLOCK_H], 0.0, dtype=gl.float32, layout=row_qk)
    acc0 = gl.zeros([BLOCK_H, 128], dtype=gl.float32, layout=mfma_acc)
    acc1 = gl.zeros([BLOCK_H, 128], dtype=gl.float32, layout=mfma_acc)
    acc2 = gl.zeros([BLOCK_H, 128], dtype=gl.float32, layout=mfma_acc)
    acc3 = gl.zeros([BLOCK_H, 128], dtype=gl.float32, layout=mfma_acc)

    for t in range(num_tiles):
        buf = t % NUM_BUFFERS
        # Tile t and the indices of tile t + NUM_BUFFERS - 1 have landed.
        gl.amd.cdna4.async_copy.wait_group(NUM_BUFFERS - 2)
        pos_mma = smem_idx.index(t % IDX_SLOTS).slice(0, TILE_K).load(col_qk)
        # Issued every iteration (masked past the end) so each group holds
        # the same copies and the wait counts stay exact.
        nt = t + NUM_BUFFERS - 1
        _dsa_row_gather_tile(
            kv,
            topk_indices,
            smem_klora.index(nt % NUM_BUFFERS),
            smem_krope.index(nt % NUM_BUFFERS),
            smem_idx.index(nt % IDX_SLOTS),
            smem_idx.index((nt + NUM_BUFFERS - 1) % IDX_SLOTS),
            nt * TILE_K,
            (nt + NUM_BUFFERS - 1) * TILE_K,
            nt < num_tiles,
            topk_base,
            valid_len,
            stride_kv_t,
            offs_v_klora,
            offs_r_krope,
            local_klora,
            local_krope,
            local_idx,
            TOPK,
            D_V,
            TILE_K,
            blk_klora,
            blk_krope,
            KV_WIDE,
        )

        klora = smem_klora.index(buf)
        scores = gl.zeros([BLOCK_H, TILE_K], dtype=gl.float32, layout=mfma_qk)
        scores = gl.amd.cdna4.mfma(q0, klora.slice(0, 128, 0).load(dot_k), scores)
        scores = gl.amd.cdna4.mfma(q1, klora.slice(128, 128, 0).load(dot_k), scores)
        scores = gl.amd.cdna4.mfma(q2, klora.slice(256, 128, 0).load(dot_k), scores)
        scores = gl.amd.cdna4.mfma(q3, klora.slice(384, 128, 0).load(dot_k), scores)
        scores = gl.amd.cdna4.mfma(q_r, smem_krope.index(buf).load(dot_k), scores)

        valid = (t * TILE_K + local_mma < valid_len) & (pos_mma >= 0)
        scores = gl.where(
            valid[None, :] & mask_h[:, None], scores * scale, float("-inf")
        )
        m_new = gl.maximum(m_i, gl.max(scores, axis=1))
        safe_m = gl.where(m_new > float("-inf"), m_new, 0.0)
        alpha = gl.exp(m_i - safe_m)
        p = gl.exp(scores - safe_m[:, None])
        l_i = alpha * l_i + gl.sum(p, axis=1)
        m_i = m_new

        # FP8 probabilities scaled into the format's range; the output
        # divides the scale back out with the denominator.
        smem_probs.store((p * fp8_max).to(smem_dtype))
        p_dot = smem_probs.load(dot_p)
        alpha_acc = gl.convert_layout(alpha, gl.SliceLayout(1, mfma_acc))[:, None]
        acc0 = gl.amd.cdna4.mfma(
            p_dot, klora.slice(0, 128, 0).permute([1, 0]).load(dot_v), acc0 * alpha_acc
        )
        acc1 = gl.amd.cdna4.mfma(
            p_dot,
            klora.slice(128, 128, 0).permute([1, 0]).load(dot_v),
            acc1 * alpha_acc,
        )
        acc2 = gl.amd.cdna4.mfma(
            p_dot,
            klora.slice(256, 128, 0).permute([1, 0]).load(dot_v),
            acc2 * alpha_acc,
        )
        acc3 = gl.amd.cdna4.mfma(
            p_dot,
            klora.slice(384, 128, 0).permute([1, 0]).load(dot_v),
            acc3 * alpha_acc,
        )

    gl.amd.cdna4.async_copy.wait_group(0)
    l_acc = gl.convert_layout(l_i, gl.SliceLayout(1, mfma_acc))
    inv_l = gl.where(l_acc > 0.0, 1.0 / (l_acc * fp8_max), 0.0)[:, None]
    offs_ho = gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, mfma_acc))
    mask_ho = (offs_ho < HEADS_PER_PROGRAM) & (head_base + offs_ho < num_heads)
    offs_ho = head_base + offs_ho
    o_rows = (
        token_idx.to(tl.int64) * stride_o_t
        + (offs_ho // Q_LOCAL_HEADS).to(tl.int64) * stride_o_r
        + (offs_ho % Q_LOCAL_HEADS).to(tl.int64) * stride_o_h
    )
    offs_vo = gl.arange(0, 128, layout=gl.SliceLayout(0, mfma_acc))
    o_offs = (o_rows[:, None] + offs_vo[None, :].to(tl.int64)).to(tl.int32)
    o_mask = mask_ho[:, None]
    out_ty = out.dtype.element_ty
    gl.amd.cdna4.buffer_store(
        stored_value=(acc0 * inv_l).to(out_ty), ptr=out, offsets=o_offs, mask=o_mask
    )
    gl.amd.cdna4.buffer_store(
        stored_value=(acc1 * inv_l).to(out_ty),
        ptr=out,
        offsets=o_offs + 128,
        mask=o_mask,
    )
    gl.amd.cdna4.buffer_store(
        stored_value=(acc2 * inv_l).to(out_ty),
        ptr=out,
        offsets=o_offs + 256,
        mask=o_mask,
    )
    gl.amd.cdna4.buffer_store(
        stored_value=(acc3 * inv_l).to(out_ty),
        ptr=out,
        offsets=o_offs + 384,
        mask=o_mask,
    )
    lse = gl.where(l_i > 0.0, m_i + gl.log(l_i), float("-inf"))
    lse_offs = (
        token_idx.to(tl.int64) * stride_lse_t
        + (offs_h // Q_LOCAL_HEADS).to(tl.int64) * stride_lse_r
        + (offs_h % Q_LOCAL_HEADS).to(tl.int64) * stride_lse_h
    ).to(tl.int32)
    gl.amd.cdna4.buffer_store(
        stored_value=lse, ptr=partial_lse, offsets=lse_offs, mask=mask_h
    )


@gluon.jit
def _dsa_row_gather_tile(
    kv,
    topk_indices,
    klora_dest,
    krope_dest,
    idx_src,
    idx_dest,
    base_k,
    ahead_k,
    issue,
    topk_base,
    valid_len,
    stride_kv_t,
    offs_v_klora,
    offs_r_krope,
    local_klora,
    local_krope,
    local_idx,
    TOPK: gl.constexpr,
    D_V: gl.constexpr,
    TILE_K: gl.constexpr,
    blk_klora: gl.constexpr,
    blk_krope: gl.constexpr,
    KV_WIDE: gl.constexpr,
):
    """Gather one key tile from its staged indices, stage the indices of a
    later tile, and commit both as one group."""
    idx_tile = idx_src.slice(0, TILE_K)
    pos_klora = idx_tile.load(gl.SliceLayout(0, blk_klora))
    pos_krope = idx_tile.load(gl.SliceLayout(0, blk_krope))
    ok_klora = (base_k + local_klora < valid_len) & (pos_klora >= 0) & issue
    ok_krope = (base_k + local_krope < valid_len) & (pos_krope >= 0) & issue
    _copy_kv_to_shared(
        klora_dest,
        kv,
        gl.where(ok_klora, pos_klora, 0)[None, :].to(tl.int64) * stride_kv_t
        + offs_v_klora[:, None].to(tl.int64),
        ok_klora[None, :],
        KV_WIDE,
    )
    _copy_kv_to_shared(
        krope_dest,
        kv,
        gl.where(ok_krope, pos_krope, 0)[None, :].to(tl.int64) * stride_kv_t
        + (D_V + offs_r_krope[:, None]).to(tl.int64),
        ok_krope[None, :],
        KV_WIDE,
    )
    ahead = ahead_k + local_idx
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        dest=idx_dest,
        ptr=topk_indices,
        offsets=topk_base + ahead,
        mask=(ahead < TOPK) & issue,
    )
    gl.amd.cdna4.async_copy.commit_group()


# Each split of a KVP decode's records row runs at least this many of its live
# key tiles. A rank owns about an eighth of each row's top-k, which the
# launch's split count, sized for full rows, would spread a tile or less per
# split.
_RECORDS_MIN_SPLIT_TILES = 2
# Heads one program of the records reduction merges: few enough that a small
# launch's split rows spread over the CUs, enough that a large launch of
# one-split rows exits in few programs.
_RECORDS_REDUCE_HEADS = 2


# From this many decode rows, records take the row kernel: each program
# gathers a key tile once for 32 or 48 heads, where the dense core's 16-head
# programs gather it once per group. Fewer rows leave CUs idle without the
# dense core's head and key splits.
_ROW_RECORDS_MIN_TOKENS = 64


class _RowRecordsConfig(NamedTuple):
    block_h: int
    heads: int
    pv_warps_m: int
    pv_warps_n: int
    num_buffers: int


# By rows of 96 heads on 256 CUs: up to a program per CU, three 32-head
# programs per row while they fit, else two of 48; past that, 32-head programs
# two per CU with four waves, then four per CU with two waves. Every config
# keeps a two-deep ring.
_ROW_RECORDS_CONFIGS = (
    (85, _RowRecordsConfig(32, 32, 1, 4, 2)),
    (128, _RowRecordsConfig(64, 48, 2, 2, 2)),
    (170, _RowRecordsConfig(32, 32, 1, 4, 2)),
    (None, _RowRecordsConfig(32, 32, 2, 1, 2)),
)


def _row_records_config(tokens: int) -> _RowRecordsConfig:
    for bound, config in _ROW_RECORDS_CONFIGS:
        if bound is None or tokens <= bound:
            return config
    raise AssertionError("the last row records config takes any row count")


def _use_row_records(
    *,
    tokens: int,
    heads: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
) -> bool:
    return (
        tokens >= _ROW_RECORDS_MIN_TOKENS
        and heads % _row_records_config(tokens).heads == 0
        and q_dtype == kv_dtype == torch.float8_e4m3fn
        and kv_lora_rank == 512
        and qk_rope_head_dim == 64
    )


def _launch_row_records(
    q: torch.Tensor,
    dense_kv: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    *,
    softmax_scale: float,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    workspace: torch.Tensor | None,
) -> torch.Tensor:
    ranks, tokens, local_heads, _ = q.shape
    heads = ranks * local_heads
    planes = (ranks, tokens, local_heads, kv_lora_rank // 2 + 1)
    if workspace is None:
        records = torch.empty(planes, dtype=torch.int32, device=q.device)
    else:
        records = workspace[: math.prod(planes)].view(planes)
    # A record is the head's output bits, then its LSE word.
    stage_out = records.view(torch.bfloat16)
    partial_lse = records.view(torch.float32)[..., -1]
    stride_o_r, stride_o_t, stride_o_h = stage_out.stride()[:3]
    stride_lse_r, stride_lse_t, stride_lse_h = partial_lse.stride()
    config = _row_records_config(tokens)
    gluon_dsa_decode_dcp_records_row_gfx950[(tokens, heads // config.heads)](
        q,
        dense_kv,
        topk_slots,
        topk_lens,
        stage_out,
        partial_lse,
        q.stride(1),
        q.stride(2),
        q.stride(0),
        dense_kv.stride(0),
        stride_o_t // 2,
        stride_o_h // 2,
        stride_o_r // 2,
        stride_lse_t,
        stride_lse_h,
        stride_lse_r,
        topk_slots.stride(0),
        softmax_scale,
        heads,
        TOPK=topk_slots.shape[1],
        D_V=kv_lora_rank,
        D_ROPE=qk_rope_head_dim,
        Q_LOCAL_HEADS=local_heads,
        BLOCK_H=config.block_h,
        HEADS_PER_PROGRAM=config.heads,
        TILE_K=32,
        NUM_BUFFERS=config.num_buffers,
        PV_WARPS_M=config.pv_warps_m,
        PV_WARPS_N=config.pv_warps_n,
        KV_WIDE=_kv_needs_wide_offsets(dense_kv),
        num_warps=config.pv_warps_m * config.pv_warps_n,
    )
    return records


# From this many rows a KVP decode's records take the 128-key-tile decode
# core, as the plain decode does: its 32-head programs gather a key tile once
# for twice the dense core's heads. Measured on MI355X with a rank's share of
# a 2048-key selection live (GLM-5.3 KVP4's 4 x 16 heads, K3.1 KVP8's
# 8 x 12): 30 us against the dense core's 36 at 32 rows of 64 heads, 30
# against 48 at 96; below 32 rows its few programs lose (27 against 18 at 8).
_RECORDS_DECODE_CORE_MIN_ROWS = _DECODE_CORE_MIN_ROWS


def _use_decode_core_records(
    *,
    tokens: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
) -> bool:
    """Whether a records decode of ``tokens`` rows runs the decode core:
    native FP8 with 64 RoPE dims, from ``_RECORDS_DECODE_CORE_MIN_ROWS``
    rows (the row kernel's sizes keep it)."""
    return (
        tokens >= _RECORDS_DECODE_CORE_MIN_ROWS
        and q_dtype == kv_dtype
        and q_dtype in _FP8_DTYPES
        and kv_lora_rank == 512
        and qk_rope_head_dim == 64
    )


def _records_decode_core_plan(*, tokens: int, heads: int, topk: int) -> _CorePlan:
    """The decode core's schedule for a records decode: as many key splits
    (record planes) as its rows' 32-head programs leave CUs for, at most a
    128-key tile each over the whole selection; two KV stages while every
    program fits a CU. A row then splits only as far as its own live tiles
    fill (``_records_decode_core_split_tiles``)."""
    base = int(tokens) * triton.cdiv(int(heads), 32)
    splits = min(triton.cdiv(int(topk), 128), max(1, _DECODE_CORE_PROGRAMS // base))
    kv_stages = 2 if base * splits <= _DECODE_CORE_PROGRAMS else 1
    return _CorePlan("decode_fp8", splits, kv_stages)


def _records_decode_core_split_tiles(
    *, ranks: int, topk: int, num_kv_splits: int
) -> int:
    """Live 128-key tiles per split of a decode-core records row: a rank's
    typical share of the selection (``topk / ranks`` keys) fills every split,
    a longer row splits no further and takes more tiles a split."""
    typical = triton.cdiv(triton.cdiv(int(topk), int(ranks)), 128)
    return triton.cdiv(typical, max(1, min(int(num_kv_splits), typical)))


def _records_split_tiles(
    *, tokens: int, heads: int, ranks: int, topk: int, tile_k: int, num_kv_splits: int
) -> int:
    """Live key tiles per split of a KVP decode's records rows.

    A row of a rank's typical share (``topk / ranks`` keys) splits only while
    the launch's rows and head groups fill under three quarters of the CUs,
    into as many parts as reach that; longer rows split proportionally more,
    and a full-width row into all ``num_kv_splits``. Splitting a launch that
    already fills the CUs only adds the reduction.
    """
    typical_tiles = triton.cdiv(triton.cdiv(topk, ranks), tile_k)
    base_ctas = tokens * triton.cdiv(heads, 16)
    splits = max(1, _GFX950_COMPUTE_UNITS * 3 // 4 // base_ctas)
    full_row = triton.cdiv(topk, tile_k) // num_kv_splits
    return max(
        _RECORDS_MIN_SPLIT_TILES,
        min(triton.cdiv(typical_tiles, splits), full_row),
    )


def _trim_topk_slots_for_context(
    topk_slots: torch.Tensor,
    max_seqlen_k: int,
) -> torch.Tensor:
    topk = int(topk_slots.shape[1])
    effective_topk = topk
    # Keep launch shapes on the widths registered by tokenspeed-kernel.
    for supported_topk in _REGISTERED_TOPK_WIDTHS:
        if max_seqlen_k <= supported_topk <= topk:
            effective_topk = supported_topk
            break
    if effective_topk < int(topk_slots.shape[1]):
        return topk_slots[:, :effective_topk].contiguous()
    return topk_slots


def _use_dense_mfma_core(
    *,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
) -> bool:
    """Select phase-local products for the supported dense matrix inputs."""

    return (
        q_dtype in (torch.bfloat16, *_FP8_DTYPES)
        and kv_dtype in (torch.bfloat16, *_FP8_DTYPES)
        and int(kv_lora_rank) == 512
        and int(qk_rope_head_dim) in (0, 64)
    )


def _run_dense_kv(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    *,
    softmax_scale: float,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    is_prefill: bool,
    out: torch.Tensor | None = None,
    warm_split_variants: bool = False,
    lse: torch.Tensor | None,
) -> torch.Tensor:
    tokens, heads = q.shape[0], q.shape[1]
    if out is None:
        out = torch.empty(
            (tokens, heads, kv_lora_rank),
            dtype=_output_dtype(q),
            device=q.device,
        )
    native_fp8 = q.dtype == kv_cache.dtype and q.dtype in _FP8_DTYPES
    # Use the configured selected-key capacity for scheduling.
    # Per-row live/causal lengths stay in topk_lens and are loaded by the
    # kernel. This keeps graph replay on one compiled object when those
    # runtime lengths change.
    schedule = dict(
        num_heads=heads,
        topk_width=topk_slots.shape[1],
        max_seqlen_k=int(topk_slots.shape[1]),
        is_fp8=q.dtype in _FP8_DTYPES,
        native_fp8=native_fp8,
        split_bf16=q.dtype == kv_cache.dtype == torch.bfloat16,
        qk_rope_head_dim=qk_rope_head_dim,
        is_prefill=is_prefill,
    )
    launch = functools.partial(
        _launch_dense_kv,
        softmax_scale=softmax_scale,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        is_prefill=is_prefill,
    )
    returns_lse = lse is not None
    if warm_split_variants and tokens > 0:
        warmup_rows = tokens
        if returns_lse and schedule["split_bf16"] and not is_prefill:
            # Speculative startup may warm fewer rows than eager decode serves.
            # At two rows per CU, the occupancy rule always selects one split.
            warmup_rows = max(tokens, 2 * _GFX950_COMPUTE_UNITS)
        # One row per core and reduce bucket compiles every variant serving
        # can reach.
        for plan in _warmup_split_counts(
            warmup_rows, returns_lse=returns_lse, **schedule
        ):
            launch(
                q[:1],
                kv_cache,
                topk_slots[:1],
                topk_lens[:1],
                out[:1],
                num_kv_splits=plan.splits,
                lse=None if lse is None else lse[:1],
                records=False,
                workspace=None,
                core=plan.core,
                kv_stages=plan.kv_stages,
            )
    plan = _decode_plan(num_tokens=tokens, returns_lse=returns_lse, **schedule)
    return launch(
        q,
        kv_cache,
        topk_slots,
        topk_lens,
        out,
        num_kv_splits=plan.splits,
        lse=lse,
        records=False,
        workspace=None,
        core=plan.core,
        kv_stages=plan.kv_stages,
    )


@functools.cache
def _warmup_split_counts(
    max_tokens: int, *, returns_lse: bool, **schedule
) -> tuple[_CorePlan, ...]:
    """One core plan per core, KV stage count and reduce bucket that up to
    ``max_tokens`` rows select, unsplit variants included."""
    variants: dict[tuple[str, int, int], _CorePlan] = {}
    for num_tokens in range(1, max_tokens + 1):
        plan = _decode_plan(num_tokens=num_tokens, returns_lse=returns_lse, **schedule)
        bucket = triton.next_power_of_2(plan.splits) if plan.splits > 1 else 1
        variants.setdefault((plan.core, plan.kv_stages, bucket), plan)
    return tuple(variants.values())


def _launch_dense_kv(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    out: torch.Tensor | None,
    *,
    num_kv_splits: int,
    softmax_scale: float,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    is_prefill: bool,
    lse: torch.Tensor | None,
    records: bool,
    workspace: torch.Tensor | None,
    core: str,
    kv_stages: int,
    value_projection: tuple | None = None,
    projection_block: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Run ``core`` (see ``_CorePlan``) with ``num_kv_splits`` key splits
    (and ``kv_stages`` KV stages for the decode core), then merge the splits.

    ``q`` is ``[tokens, heads, dim]``; with ``records`` it is a KVP
    gather's rank-major ``[ranks, tokens, local_heads, dim]``, and each head's
    output and LSE land in its DCP record (int32 ``[ranks, tokens,
    local_heads, kv_lora_rank / 2 + 1]``, returned) instead of ``out`` and
    ``lse``. The records then lead ``workspace`` (flat int32) when given.

    With ``value_projection`` (``_launch_dense_mfma_reduce_project``'s
    ``weight, gate, out, fp8_out, fp8_scales_out``) a split decode merges its
    splits straight into the projected rows, returned; ``out`` is not
    written."""
    if value_projection is not None and (
        num_kv_splits == 1 or records or lse is not None
    ):
        raise ValueError("a projected DSA decode merges split keys without an LSE")
    if core not in ("dense", "prefill_bf16", "prefill_fp8", "decode_fp8") or (
        kv_stages not in ((1, 2) if core == "decode_fp8" else (1,))
    ):
        raise ValueError(f"unknown DSA core plan {core!r} with {kv_stages} KV stages")
    if not records:
        tokens, heads = q.shape[0], q.shape[1]
        stride_q_r, stride_q_t, stride_q_h = 0, q.stride(0), q.stride(1)
    else:
        ranks, tokens, q_local_heads = q.shape[:3]
        heads = ranks * q_local_heads
        stride_q_r, stride_q_t, stride_q_h = q.stride()[:3]
    # Direct-to-shared copies preserve the source bits. Mixed inputs must
    # convert to the common BF16 compute format before their shared store.
    convert_inputs = q.dtype != kv_cache.dtype
    native_fp8 = q.dtype == kv_cache.dtype and q.dtype in _FP8_DTYPES
    tile_k = 64 if qk_rope_head_dim == 0 else 32
    split_tiles = 1
    stride_o_r = stride_lse_r = 0
    if records:
        if core == "decode_fp8":
            split_tiles = _records_decode_core_split_tiles(
                ranks=ranks, topk=topk_slots.shape[1], num_kv_splits=num_kv_splits
            )
        else:
            split_tiles = _records_split_tiles(
                tokens=tokens,
                heads=heads,
                ranks=ranks,
                topk=topk_slots.shape[1],
                tile_k=tile_k,
                num_kv_splits=num_kv_splits,
            )
        # One record-shaped plane per split; split 0 is the records, which a
        # one-split row writes directly and the reduction overwrites.
        planes = (num_kv_splits, ranks, tokens, q_local_heads, kv_lora_rank // 2 + 1)
        if workspace is None:
            workspace = torch.empty(planes, dtype=torch.int32, device=q.device)
        else:
            workspace = workspace[: math.prod(planes)].view(planes)
        # A record is the head's output bits, then its LSE word.
        stage_out = workspace.view(_output_dtype(q))
        partial_lse = workspace.view(torch.float32)[..., -1]
        stride_o_s, stride_o_r, stride_o_t, stride_o_h = stage_out.stride()[:4]
        if num_kv_splits == 1:
            # The one plane has no split stride. The batch would set its
            # alignment, which the kernels specialize on.
            stride_o_s = 0
        stride_lse_s, stride_lse_r, stride_lse_t, stride_lse_h = partial_lse.stride()
    elif num_kv_splits == 1:
        stage_out = out
        stride_o_t, stride_o_h = out.stride(0), out.stride(1)
        stride_o_s = 0
        if lse is None:
            partial_lse = out
            stride_lse_t = stride_lse_h = stride_lse_s = 0
        else:
            partial_lse = lse
            stride_lse_t, stride_lse_h = lse.stride()
            stride_lse_s = 0
    else:
        stage_out = torch.empty(
            (tokens, heads, num_kv_splits, kv_lora_rank),
            dtype=_split_output_dtype(
                q, kv_cache.dtype, heads, qk_rope_head_dim, is_prefill
            ),
            device=q.device,
        )
        partial_lse = torch.empty(
            (tokens, heads, num_kv_splits),
            dtype=torch.float32,
            device=q.device,
        )
        stride_o_t, stride_o_h, stride_o_s = stage_out.stride()[:3]
        stride_lse_t, stride_lse_h, stride_lse_s = partial_lse.stride()

    block_h = 64 if core == "prefill_bf16" else 16

    def grid(meta):
        return (
            tokens,
            triton.cdiv(heads, meta["BLOCK_H"]),
            num_kv_splits,
        )

    # Query, selection, output and LSE offsets stay 32-bit: they scale with
    # the rows and heads of one launch, far below 2**31 bytes at any
    # supported size; fail loudly rather than wrap. The KV gather scales with
    # the pool, which can pass 2**31 bytes (4.1M FP8 latent rows at TP8), so
    # its addressing follows the pool's byte span (``_kv_needs_wide_offsets``).
    for name, tensor in (
        ("q", q),
        ("topk_slots", topk_slots),
        ("output", stage_out),
        ("lse", partial_lse),
        ("reduced output", out),
    ):
        if tensor is not None and tensor.numel() * tensor.element_size() >= 2**31:
            raise ValueError(
                f"DSA {name} spans {tensor.numel() * tensor.element_size()} bytes; "
                "its offsets are 32-bit"
            )
    buffers = (q, kv_cache, topk_slots, topk_lens, stage_out, partial_lse)
    scalars = (
        kv_cache.stride(0),
        stride_o_t,
        stride_o_h,
        stride_o_s,
        stride_lse_t,
        stride_lse_h,
        stride_lse_s,
        topk_slots.stride(0),
        float(softmax_scale),
        heads,
        num_kv_splits,
    )
    store_lse = (lse is not None or records) and num_kv_splits == 1
    kv_wide = _kv_needs_wide_offsets(kv_cache)
    if core == "prefill_bf16" and not (
        is_prefill
        and not records
        and heads == 64
        and q.dtype == kv_cache.dtype == torch.bfloat16
        and qk_rope_head_dim == 64
        and num_kv_splits == 1
    ):
        raise ValueError(
            "the DSA prefill_bf16 core needs 64 heads, 64 RoPE dims and one split"
        )
    if core in ("prefill_fp8", "decode_fp8") and not (
        native_fp8 and qk_rope_head_dim == 64 and (core == "decode_fp8" or not records)
    ):
        raise ValueError(
            f"the DSA {core} core takes native FP8 with 64 RoPE dims, and only the "
            "decode core writes DCP records"
        )
    if core == "decode_fp8" and store_lse and not records:
        raise ValueError("the DSA decode_fp8 core returns no unsplit LSE")
    if core == "decode_fp8":
        # Its buffer descriptor admits the pool's bytes, read as unsigned 32
        # bits: pass them as an int32 argument (unused when wide).
        kv_bytes = kv_cache.numel() * kv_cache.element_size()
        kv_bytes = 0 if kv_wide else kv_bytes - (2**32 if kv_bytes >= 2**31 else 0)
        _dsa_sparse_decode_fp8_kernel[grid](
            *buffers,
            stride_q_t,
            stride_q_h,
            kv_cache.stride(0),
            stride_o_t,
            stride_o_h,
            stride_o_s,
            stride_lse_t,
            stride_lse_h,
            stride_lse_s,
            topk_slots.stride(0),
            float(softmax_scale) * _LOG2E,
            heads,
            num_kv_splits,
            kv_bytes,
            stride_q_r,
            stride_o_r,
            stride_lse_r,
            split_tiles,
            TOPK=topk_slots.shape[1],
            BLOCK_H=32,
            TILE_K=128,
            D_V=kv_lora_rank,
            D_ROPE=qk_rope_head_dim,
            NATIVE_E5M2=q.dtype == torch.float8_e5m2,
            # Records always carry their LSE, a one-split row's too.
            SPLIT_KV=num_kv_splits > 1 or records,
            KV_STAGES=kv_stages,
            KV_INT64=kv_wide,
            NUM_XCDS=_GFX950_XCDS,
            Q_LOCAL_HEADS=q_local_heads if records else 0,
            num_warps=4,
            # Two stages fill a CU's LDS with one program; one stage fits two.
            waves_per_eu=3 - kv_stages,
        )
    elif core == "prefill_fp8":
        _dsa_sparse_prefill_fp8_kernel[grid](
            *buffers,
            stride_q_t,
            stride_q_h,
            *scalars,
            TOPK=topk_slots.shape[1],
            BLOCK_H=16,
            TILE_K=64,
            D_V=kv_lora_rank,
            D_ROPE=qk_rope_head_dim,
            NATIVE_E5M2=q.dtype == torch.float8_e5m2,
            SPLIT_KV=num_kv_splits > 1,
            STORE_LSE=store_lse,
            KV_WIDE=kv_wide,
            IS_PREFILL=is_prefill,
            NUM_XCDS=_GFX950_XCDS,
            num_warps=4,
            # Four CTAs per CU: their LDS fits, and 128 VGPRs hold the loop.
            waves_per_eu=4,
        )
    else:
        o_unit = 2 if records else 1
        _dsa_dense_mfma_kv_kernel[grid](
            *buffers,
            stride_q_t,
            stride_q_h,
            stride_q_r,
            kv_cache.stride(0),
            stride_o_t // o_unit,
            stride_o_h // o_unit,
            stride_o_s // o_unit,
            *scalars[4:],
            stride_o_r // o_unit,
            stride_lse_r,
            split_tiles,
            TOPK=topk_slots.shape[1],
            D_V=kv_lora_rank,
            # MFMA-legal shape for no-RoPE models; HAS_ROPE=False removes all RoPE work.
            D_ROPE=max(qk_rope_head_dim, 64),
            HAS_ROPE=qk_rope_head_dim > 0,
            CONVERT_INPUTS=convert_inputs,
            NATIVE_FP8=native_fp8,
            NATIVE_E5M2=(
                q.dtype == torch.float8_e5m2 and kv_cache.dtype == torch.float8_e5m2
            ),
            SPLIT_KV=num_kv_splits > 1,
            STORE_LSE=store_lse,
            # A model's heads per rank: one more binary for the records.
            Q_LOCAL_HEADS=q_local_heads if records else 0,
            O_UNIT=o_unit,
            KV_WIDE=kv_wide,
            BLOCK_H=block_h,
            TILE_K=tile_k,
            num_warps=4,
            # Unbounded SLP splits the in-loop KV prefetch around an LDS wait.
            llvm_cl_opts="slp-schedule-budget=100",
        )
    if num_kv_splits > 1 and records:
        # The splits merge into their split 0, the records.
        _dsa_dense_mfma_records_reduce_kernel[
            (tokens, triton.cdiv(heads, _RECORDS_REDUCE_HEADS))
        ](
            stage_out,
            partial_lse,
            topk_lens,
            stride_o_s // 2,
            stride_o_r // 2,
            stride_o_t // 2,
            stride_o_h // 2,
            stride_lse_s,
            stride_lse_r,
            stride_lse_t,
            stride_lse_h,
            heads,
            num_kv_splits,
            topk_slots.shape[1],
            128 if core == "decode_fp8" else tile_k,
            split_tiles,
            LOCAL_HEADS=q_local_heads,
            BLOCK_H=_RECORDS_REDUCE_HEADS,
            D_V=kv_lora_rank,
            num_warps=4,
        )
    elif num_kv_splits > 1 and value_projection is not None:
        return _launch_dense_mfma_reduce_project(
            stage_out,
            partial_lse,
            *value_projection,
            num_kv_splits=num_kv_splits,
            block=projection_block,
        )
    elif num_kv_splits > 1:
        _dsa_dense_mfma_reduce_kernel[(tokens, heads)](
            stage_out,
            partial_lse,
            out,
            out if lse is None else lse,
            stage_out.stride(0),
            stage_out.stride(1),
            partial_lse.stride(0),
            partial_lse.stride(1),
            partial_lse.stride(2),
            out.stride(0),
            out.stride(1),
            0 if lse is None else lse.stride(0),
            0 if lse is None else lse.stride(1),
            num_kv_splits,
            D_V=kv_lora_rank,
            MAX_SPLITS=triton.next_power_of_2(num_kv_splits),
            STORE_LSE=lse is not None,
            num_warps=4,
        )
    return workspace[0] if records else out


def _split_output_dtype(
    q: torch.Tensor,
    kv_dtype: torch.dtype,
    heads: int,
    qk_rope_head_dim: int,
    is_prefill: bool,
) -> torch.dtype:
    if (
        q.dtype == kv_dtype == torch.bfloat16
        and not is_prefill
        and not _tuned_bf16_schedule(heads, qk_rope_head_dim)
    ):
        return torch.float32
    return _output_dtype(q)


def _projected_value_block(
    tokens: int,
    *,
    heads: int,
    value: int,
    max_splits: int,
    partial_element_size: int,
    fp8_groups: bool,
) -> tuple[int, int]:
    """``(BLOCK_T, BLOCK_N)`` of the projected reduction for ``tokens`` rows:
    a token a program with the narrowest value block whose programs fit one a
    CU, else the most tokens a program (up to the MFMA's 16 rows; each
    program re-reads its head's value columns) whose split partials and value
    columns fit the staged LDS.

    With ``fp8_groups`` a program owns one 128-column FP8 group, and its
    partials share LDS with its second 64-column pass. Each program then
    stages its partials and 128 value columns (128 KB) on a CU of its own
    (their LDS takes one), so of the token blocks whose partials fit, take
    the least staged bytes per CU: waves of programs times each program's
    bytes."""
    partial_row_bytes = 512 * partial_element_size
    if fp8_groups:
        blocks = [
            block_t
            for block_t in (1, 2, 4, 8, 16)
            if max_splits * block_t * partial_row_bytes <= _FP8_GROUP_COLUMNS * 512
        ]

        def staged_bytes_per_cu(block_t: int) -> int:
            programs = (
                heads * triton.cdiv(tokens, block_t) * (value // _FP8_GROUP_COLUMNS)
            )
            waves = triton.cdiv(programs, _GFX950_COMPUTE_UNITS)
            return waves * (
                max_splits * block_t * partial_row_bytes + _FP8_GROUP_COLUMNS * 512 * 2
            )

        # Ties keep the larger block, whose programs re-read fewer columns.
        block_t = min(reversed(blocks), key=staged_bytes_per_cu)
        return block_t, _FP8_GROUP_COLUMNS
    for block_n in (32, 64):
        if heads * tokens * (value // block_n) <= _GFX950_COMPUTE_UNITS:
            return 1, block_n
    block_t = 16
    while block_t > 1 and (
        max_splits * block_t * partial_row_bytes + 64 * 512 * 2
        > _PROJECTED_VALUE_STAGE_BYTES
    ):
        block_t //= 2
    return block_t, 64


def _launch_dense_mfma_reduce_project(
    stage_out: torch.Tensor,
    partial_lse: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None,
    out: torch.Tensor,
    fp8_out: torch.Tensor | None,
    fp8_scales_out: torch.Tensor | None,
    *,
    num_kv_splits: int,
    block: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Merge the split partials ``stage_out`` ``[tokens, heads, splits,
    kv_lora_rank]`` into ``out = (latent @ weight[h].T) * sigmoid(gate)``
    per head, as the reduction then the grouped decode GEMM compute it.

    ``weight`` is contiguous ``[heads, value_head_dim, kv_lora_rank]``;
    ``gate`` (or None) and ``out`` are BF16 ``[tokens, heads *
    value_head_dim]`` rows with unit inner stride. The grouped decode GEMM's
    shape (``_PROJECTED_VALUE_SHAPE``) over 32 splits repeats the reduction's
    rounding bit for bit; any other merges each latent as one FMA chain over
    the splits in order. With ``fp8_out`` (E4M3, ``out``'s shape) and
    ``fp8_scales_out`` (FP32 ``[tokens, heads * value_head_dim / 128]``),
    both contiguous, the stored BF16 rows are also quantized per 128-column
    group."""
    tokens, heads = stage_out.shape[:2]
    value = weight.shape[1]
    max_splits = triton.next_power_of_2(num_kv_splits)
    repeats_reduction = (
        heads,
        value,
        stage_out.shape[3],
    ) == _PROJECTED_VALUE_SHAPE and max_splits == 32
    if (heads, value, stage_out.shape[3]) == _PROJECTED_VALUE_SHAPE and (
        not repeats_reduction
    ):
        raise ValueError(
            f"the projected DSA reduction repeats the 32-split reduction, got "
            f"{num_kv_splits} splits"
        )
    fp8_groups = fp8_out is not None
    block_t, block_n = block or _projected_value_block(
        tokens,
        heads=heads,
        value=value,
        max_splits=max_splits,
        partial_element_size=stage_out.element_size(),
        fp8_groups=fp8_groups,
    )
    # An FP8 program's partials share LDS with its second pass's value
    # columns.
    if fp8_groups and (
        block_n != _FP8_GROUP_COLUMNS
        or max_splits * block_t * stage_out.element_size()
        > block_n // 2 * weight.element_size()
    ):
        raise ValueError(
            f"the FP8 projected DSA reduction takes 128-column programs whose "
            f"partials fit 64 value columns, got {block_n} columns and "
            f"{max_splits} x {block_t} partial rows"
        )
    # Output offsets stay 32-bit: they scale with the rows of one decode
    # launch, which the supported sizes keep far below 2**31 elements.
    for tensor in (out, fp8_out):
        if tensor is not None and tensor.numel() >= 2**31:
            raise ValueError(
                f"DSA projected rows span {tensor.numel()} elements; their "
                "offsets are 32-bit"
            )
    _dsa_dense_mfma_reduce_project_kernel[
        (heads * triton.cdiv(tokens, block_t) * (value // block_n),)
    ](
        stage_out,
        partial_lse,
        weight,
        out if gate is None else gate,
        out,
        tokens,
        stage_out.stride(0),
        stage_out.stride(1),
        stage_out.stride(2),
        partial_lse.stride(0),
        partial_lse.stride(1),
        partial_lse.stride(2),
        weight.stride(0),
        weight.stride(1),
        0 if gate is None else gate.stride(0),
        out.stride(0),
        num_kv_splits,
        out if fp8_out is None else fp8_out,
        out if fp8_scales_out is None else fp8_scales_out,
        0 if fp8_out is None else fp8_out.stride(0),
        0 if fp8_scales_out is None else fp8_scales_out.stride(0),
        HEADS=heads,
        D_V=stage_out.shape[3],
        N=value,
        BLOCK_T=block_t,
        BLOCK_N=block_n,
        MAX_SPLITS=max_splits,
        ROUNDED_EVEN=_REDUCE32_ROUNDED_PRODUCTS_EVEN if repeats_reduction else 0,
        ROUNDED_ODD=_REDUCE32_ROUNDED_PRODUCTS_ODD if repeats_reduction else 0,
        GATE=gate is not None,
        FP8_OUT=fp8_groups,
        NUM_XCDS=_GFX950_XCDS,
        num_warps=4,
        # Products the reduction rounds stay unfused; FMAs are explicit.
        enable_fp_fusion=False,
    )
    return out


def _run_dense_kv_scalar(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    *,
    softmax_scale: float,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    lse: torch.Tensor | None,
) -> torch.Tensor:
    kv_dim = int(kv_lora_rank) + int(qk_rope_head_dim)
    out = torch.empty(
        (q.shape[0], q.shape[1], kv_lora_rank),
        dtype=_output_dtype(q),
        device=q.device,
    )
    _dsa_dense_kv_kernel[(q.shape[0], q.shape[1], triton.cdiv(kv_lora_rank, 64))](
        q,
        kv_cache,
        topk_slots,
        topk_lens,
        out,
        out if lse is None else lse,
        q.shape[1],
        q.shape[2],
        kv_lora_rank,
        qk_rope_head_dim,
        kv_dim,
        topk_slots.shape[1],
        float(softmax_scale),
        BLOCK_TOPK=32,
        BLOCK_V=64,
        STORE_LSE=lse is not None,
        num_warps=4,
    )
    return out


def _run_packed_kv(
    q: torch.Tensor,
    packed_kv: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    *,
    softmax_scale: float,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    lse: torch.Tensor | None,
) -> torch.Tensor:
    row_bytes = int(packed_kv.shape[1])
    out = torch.empty(
        (q.shape[0], q.shape[1], kv_lora_rank),
        dtype=_output_dtype(q),
        device=q.device,
    )
    _dsa_packed_kv_kernel[(q.shape[0], q.shape[1], triton.cdiv(kv_lora_rank, 64))](
        q,
        packed_kv.view(torch.float8_e4m3fn),
        packed_kv.view(torch.float32),
        packed_kv.view(torch.bfloat16),
        topk_slots,
        topk_lens,
        out,
        out if lse is None else lse,
        q.shape[1],
        q.shape[2],
        kv_lora_rank,
        qk_rope_head_dim,
        row_bytes,
        topk_slots.shape[1],
        float(softmax_scale),
        BLOCK_TOPK=32,
        BLOCK_V=64,
        STORE_LSE=lse is not None,
        num_warps=4,
    )
    return out


def _run_dsa(
    *,
    q: torch.Tensor,
    kv_cache: torch.Tensor | None,
    sparse_kv_cache: torch.Tensor | None,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    page_size: int,
    k_scale: float,
    out: torch.Tensor | None,
    max_seqlen_k: int,
    is_prefill: bool,
    warm_split_variants: bool,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    _check_inputs(
        q,
        topk_slots,
        topk_lens,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        page_size=page_size,
    )
    q = _flatten_query(q).contiguous()
    topk_slots = topk_slots.contiguous()
    topk_lens = topk_lens.contiguous()
    length_stable_dense = (
        kv_cache is not None
        and sparse_kv_cache is None
        and _use_dense_mfma_core(
            q_dtype=q.dtype,
            kv_dtype=kv_cache.dtype,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
        )
    )
    if not length_stable_dense:
        topk_slots = _trim_topk_slots_for_context(topk_slots, max_seqlen_k)
    softmax_scale = float(softmax_scale) * float(k_scale)
    out_view = None
    if (
        out is not None
        and out.is_contiguous()
        and out.device == q.device
        and not _shares_storage(
            out,
            q,
            kv_cache,
            sparse_kv_cache,
            topk_slots,
            topk_lens,
        )
    ):
        expected_numel = q.shape[0] * q.shape[1] * kv_lora_rank
        if out.numel() == expected_numel and out.dtype == _output_dtype(q):
            out_view = out.view(q.shape[0], q.shape[1], kv_lora_rank)
    # Natural-log LSE of the scaled scores per (token, head); -inf for rows
    # without a valid key, as the DCP partial merge expects.
    lse = (
        torch.empty((q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )
    # The tiled kernel maps to dense BF16 or FP8 KV. TokenSpeed's packed sparse
    # FP8 rows use a different physical layout, so they use the packed sparse
    # implementation instead of the dense tiled implementation.
    if sparse_kv_cache is not None:
        result = _run_packed_kv(
            q,
            _flatten_packed_kv_cache(sparse_kv_cache).contiguous(),
            topk_slots,
            topk_lens,
            softmax_scale=softmax_scale,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            lse=lse,
        )
    elif kv_cache is not None:
        dense_kv = _flatten_dense_kv_cache(kv_cache).contiguous()
        mfma_dtypes = {torch.bfloat16, *_FP8_DTYPES}
        use_tiled_kernel = (
            q.dtype in mfma_dtypes
            and dense_kv.dtype in mfma_dtypes
            and int(kv_lora_rank) == 512
        )
        if use_tiled_kernel:
            result = _run_dense_kv(
                q,
                dense_kv,
                topk_slots,
                topk_lens,
                softmax_scale=softmax_scale,
                kv_lora_rank=kv_lora_rank,
                qk_rope_head_dim=qk_rope_head_dim,
                is_prefill=is_prefill,
                out=out_view,
                warm_split_variants=warm_split_variants,
                lse=lse,
            )
        else:
            result = _run_dense_kv_scalar(
                q,
                dense_kv,
                topk_slots,
                topk_lens,
                softmax_scale=softmax_scale,
                kv_lora_rank=kv_lora_rank,
                qk_rope_head_dim=qk_rope_head_dim,
                lse=lse,
            )
    else:
        raise ValueError("Gluon DSA requires kv_cache or sparse_kv_cache")
    if out is not None:
        if result is not out_view:
            out.copy_(result.reshape_as(out))
        result = out
    return (result, lse) if return_lse else result


def launch_gluon_dsa_decode_gfx950(
    q: torch.Tensor,
    kv_cache: torch.Tensor | None,
    sparse_kv_cache: torch.Tensor | None,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor | None,
    max_seqlen_k: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    page_size: int,
    q_len_per_req: int = 1,
    logit_cap: float = 0.0,
    k_scale: float = 1.0,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    warm_split_variants: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    del q_len_per_req
    if logit_cap != 0.0:
        raise ValueError("Gluon DSA does not support logit_cap")
    return _run_dsa(
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=sparse_kv_cache,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        page_size=page_size,
        k_scale=k_scale,
        out=out,
        max_seqlen_k=max_seqlen_k,
        is_prefill=False,
        warm_split_variants=warm_split_variants,
        return_lse=return_lse,
    )


def _projected_value_plan(
    *,
    tokens: int,
    heads: int,
    topk: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    qk_rope_head_dim: int,
    value_head_dim: int,
    kv_lora_rank: int,
) -> _CorePlan:
    """The core plan of a projected decode. The grouped decode GEMM's shape
    keeps the dense core and ``launch_gluon_dsa_decode_gfx950``'s splits,
    whose reduction it repeats. The new BF16 schedule also uses the plain
    decode split count. Native FP8 with 64 RoPE dims takes the
    decode core from ``_PROJECTED_DECODE_CORE_MIN_ROWS`` rows, over two
    splits at least (the projected reduction merges them). Other shapes split the
    dense core more than the plain decode, since merging into the projection
    costs less than the reduction and a GEMM after it.

    Over the dense core with native FP8 and 64 RoPE dims (fewer rows) the
    count is the largest power of two whose CTAs fit
    ``_PROJECTED_TILE32_SPLIT_CTAS``, within two to four 32-key tiles a
    split: every split then runs the same number of key tiles, and the
    merge's programs take as many rows as its split bucket allows. Other
    inputs split for occupancy alone (two waves of programs over the
    CUs)."""
    native_fp8 = q_dtype == kv_dtype and q_dtype in _FP8_DTYPES
    split_bf16 = q_dtype == kv_dtype == torch.bfloat16 and not _tuned_bf16_schedule(
        heads, qk_rope_head_dim
    )
    if split_bf16 or (heads, value_head_dim, kv_lora_rank) == _PROJECTED_VALUE_SHAPE:
        return _CorePlan(
            "dense",
            _select_num_kv_splits(
                num_tokens=tokens,
                num_heads=heads,
                topk_width=topk,
                max_seqlen_k=topk,
                is_fp8=q_dtype in _FP8_DTYPES,
                native_fp8=native_fp8,
                split_bf16=split_bf16,
                qk_rope_head_dim=qk_rope_head_dim,
                is_prefill=False,
            ),
            1,
        )
    base_ctas = tokens * triton.cdiv(heads, 16)
    if not native_fp8 or qk_rope_head_dim != 64:
        tile_k = 64 if qk_rope_head_dim == 0 else 32
        return _CorePlan(
            "dense",
            select_kv_splits(
                base_ctas=base_ctas,
                num_pages=triton.cdiv(topk, tile_k),
                sm_count=_GFX950_COMPUTE_UNITS,
            ),
            1,
        )
    if _uses_decode_core(
        tokens=tokens,
        native_fp8=True,
        qk_rope_head_dim=64,
        returns_lse=False,
        min_rows=_PROJECTED_DECODE_CORE_MIN_ROWS,
    ):
        return _decode_core_plan(tokens=tokens, heads=heads, topk=topk, min_splits=2)
    tiles = triton.cdiv(topk, 32)
    ctas = _PROJECTED_TILE32_SPLIT_CTAS
    if heads <= 8:
        ctas += ctas // 2
    fewest = triton.cdiv(tiles, 4)
    splits = min(max(1, tiles // 2), max(fewest, ctas // base_ctas))
    return _CorePlan("dense", 1 << (splits.bit_length() - 1), 1)


def gluon_dsa_decode_projected_value_supported_gfx950(
    *,
    tokens: int,
    heads: int,
    topk: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    value_head_dim: int,
) -> bool:
    """Whether :func:`launch_gluon_dsa_decode_projected_value_gfx950` serves a
    decode of this size: the dense matrix core splits its keys, the value
    projection fits the projected reduction (whole 64-column value blocks
    over a 512-wide latent), and the batch is small enough
    (``_PROJECTED_VALUE_MAX_ROWS``) that the merged projection beats a library
    GEMM's. The grouped decode GEMM's shape (``_PROJECTED_VALUE_SHAPE``) is
    served only over the 32 key splits whose reduction it repeats bit for
    bit. Host values only."""
    if tokens < 1 or not _use_dense_mfma_core(
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
    ):
        return False
    splits = _projected_value_plan(
        tokens=tokens,
        heads=heads,
        topk=topk,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        qk_rope_head_dim=qk_rope_head_dim,
        value_head_dim=value_head_dim,
        kv_lora_rank=kv_lora_rank,
    ).splits
    if (heads, value_head_dim, kv_lora_rank) == _PROJECTED_VALUE_SHAPE:
        return splits > 1 and triton.next_power_of_2(splits) == 32
    return (
        splits > 1
        and tokens <= _PROJECTED_VALUE_MAX_ROWS
        and kv_lora_rank == 512
        and value_head_dim % 64 == 0
        and value_head_dim <= 512
    )


def launch_gluon_dsa_decode_projected_value_gfx950(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    max_seqlen_k: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    page_size: int,
    value_weight: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
    out: torch.Tensor,
    fp8_out: torch.Tensor | None = None,
    fp8_scales_out: torch.Tensor | None = None,
    q_len_per_req: int = 1,
    logit_cap: float = 0.0,
    k_scale: float = 1.0,
    warm_split_variants: bool = False,
) -> torch.Tensor:
    """:func:`launch_gluon_dsa_decode_gfx950`, then the gated value projection
    of its latent the grouped decode GEMM computes, with the split reduction
    and the projection in one launch. For the grouped decode GEMM's shape
    ``out`` matches bit for bit; another shape merges and projects with one
    FMA chain over the splits and one MFMA chain over the latent, within a
    BF16 step of a library GEMM's projection.

    ``value_weight`` is the K-major ``[heads, kv_lora_rank, value_head_dim]``
    view of a contiguous ``[heads, value_head_dim, kv_lora_rank]`` weight;
    ``gate`` (raw, or None) and ``out`` (contiguous) are BF16 ``[tokens, heads
    * value_head_dim]`` with unit inner stride. With ``fp8_out`` (contiguous
    E4M3, ``out``'s shape) and ``fp8_scales_out`` (contiguous FP32 ``[tokens,
    heads * value_head_dim / 128]``), given together, the same launch also
    quantizes the BF16 ``out`` rows per 128-column group exactly as the
    token-group quantizer's reciprocal form does; ``value_head_dim`` must then
    be a multiple of 128, and ``out`` is the same with or without them.
    Returns ``out``. Raises ``ValueError`` for a size
    :func:`gluon_dsa_decode_projected_value_supported_gfx950` refuses."""
    del q_len_per_req, max_seqlen_k
    if logit_cap != 0.0:
        raise ValueError("Gluon DSA does not support logit_cap")
    _check_inputs(
        q,
        topk_slots,
        topk_lens,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        page_size=page_size,
    )
    q = _flatten_query(q).contiguous()
    tokens, heads = q.shape[0], q.shape[1]
    dense_kv = _flatten_dense_kv_cache(kv_cache).contiguous()
    weight = value_weight.transpose(1, 2)
    value = weight.shape[1]
    if not gluon_dsa_decode_projected_value_supported_gfx950(
        tokens=tokens,
        heads=heads,
        topk=topk_slots.shape[1],
        q_dtype=q.dtype,
        kv_dtype=dense_kv.dtype,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        value_head_dim=value,
    ):
        raise ValueError(
            "DSA projected decode needs a key-split decode whose value "
            "projection the projected reduction serves "
            "(check gluon_dsa_decode_projected_value_supported_gfx950 first)"
        )
    rows = (tokens, heads * value)
    if (
        tuple(value_weight.shape) != (heads, kv_lora_rank, value)
        or not weight.is_contiguous()
        or value_weight.dtype != torch.bfloat16
        or tuple(out.shape) != rows
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or (
            gate is not None
            and (
                tuple(gate.shape) != rows
                or gate.dtype != out.dtype
                or gate.stride(1) != 1
            )
        )
    ):
        raise ValueError(
            "DSA projected decode needs a K-major BF16 value weight and BF16 "
            f"{rows} gate and out rows with unit inner stride"
        )
    if (fp8_out is None) != (fp8_scales_out is None):
        raise ValueError("fp8_out and fp8_scales_out must be given together")
    if fp8_out is not None and (
        value % _FP8_GROUP_COLUMNS
        or tuple(fp8_out.shape) != rows
        or fp8_out.dtype != torch.float8_e4m3fn
        or not fp8_out.is_contiguous()
        or tuple(fp8_scales_out.shape) != (tokens, rows[1] // _FP8_GROUP_COLUMNS)
        or fp8_scales_out.dtype != torch.float32
        or not fp8_scales_out.is_contiguous()
    ):
        raise ValueError(
            f"DSA projected FP8 output needs whole {_FP8_GROUP_COLUMNS}-column "
            f"groups a head, contiguous E4M3 {rows} codes and contiguous FP32 "
            f"{(tokens, rows[1] // _FP8_GROUP_COLUMNS)} scales"
        )
    topk_slots = topk_slots.contiguous()
    topk_lens = topk_lens.contiguous()
    plan_of = functools.partial(
        _projected_value_plan,
        heads=heads,
        topk=topk_slots.shape[1],
        q_dtype=q.dtype,
        kv_dtype=dense_kv.dtype,
        qk_rope_head_dim=qk_rope_head_dim,
        value_head_dim=value,
        kv_lora_rank=kv_lora_rank,
    )
    launch = functools.partial(
        _launch_dense_kv,
        softmax_scale=float(softmax_scale) * float(k_scale),
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        is_prefill=False,
        lse=None,
        records=False,
        workspace=None,
    )
    if warm_split_variants:
        # One row per core plan, split bucket and block shape compiles every
        # projected decode serving can reach.
        partial_element_size = _split_output_dtype(
            q, dense_kv.dtype, heads, qk_rope_head_dim, is_prefill=False
        ).itemsize
        variants = {}
        for rows in range(1, tokens + 1):
            plan = plan_of(tokens=rows)
            if plan.splits > 1:
                max_splits = triton.next_power_of_2(plan.splits)
                block = _projected_value_block(
                    rows,
                    heads=heads,
                    value=value,
                    max_splits=max_splits,
                    partial_element_size=partial_element_size,
                    fp8_groups=fp8_out is not None,
                )
                variants.setdefault(
                    (plan.core, plan.kv_stages, max_splits, block), plan
                )
        for (_, _, _, block), plan in sorted(variants.items()):
            launch(
                q[:1],
                dense_kv,
                topk_slots[:1],
                topk_lens[:1],
                None,
                value_projection=(
                    weight,
                    None if gate is None else gate[:1],
                    out[:1],
                    None if fp8_out is None else fp8_out[:1],
                    None if fp8_scales_out is None else fp8_scales_out[:1],
                ),
                projection_block=block,
                num_kv_splits=plan.splits,
                core=plan.core,
                kv_stages=plan.kv_stages,
            )
    plan = plan_of(tokens=tokens)
    return launch(
        q,
        dense_kv,
        topk_slots,
        topk_lens,
        None,
        value_projection=(weight, gate, out, fp8_out, fp8_scales_out),
        num_kv_splits=plan.splits,
        core=plan.core,
        kv_stages=plan.kv_stages,
    )


def gluon_dsa_decode_dcp_records_supported_gfx950(
    *,
    tokens: int,
    heads: int,
    topk: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
) -> bool:
    """Whether :func:`launch_gluon_dsa_decode_dcp_records_gfx950` serves a
    decode of this size: the dense matrix core, whose one-split rows store
    their records and whose reduction merges the others'. Host values
    only."""
    if tokens <= 0 or not _use_dense_mfma_core(
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
    ):
        return False
    # The core's buffer loads and stores and the reduction keep int32 offsets
    # into the query and the split workspace; a decode's are tens of MB.
    query_bytes = tokens * heads * (kv_lora_rank + qk_rope_head_dim) * q_dtype.itemsize
    return query_bytes < 2**31 and (
        gluon_dsa_decode_dcp_records_workspace_bytes_gfx950(
            tokens=tokens,
            heads=heads,
            topk=topk,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
        )
        < 2**31
    )


def gluon_dsa_decode_dcp_records_workspace_bytes_gfx950(
    *,
    tokens: int,
    heads: int,
    topk: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
) -> int:
    """Bytes of the int32 workspace a
    :func:`launch_gluon_dsa_decode_dcp_records_gfx950` decode of this size
    writes: one record-shaped plane per key split, the records first. Host
    values only."""
    splits = _records_num_kv_splits(
        tokens=tokens,
        heads=heads,
        topk=topk,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        qk_rope_head_dim=qk_rope_head_dim,
    )
    return splits * tokens * heads * (kv_lora_rank // 2 + 1) * 4


def _records_num_kv_splits(
    *,
    tokens: int,
    heads: int,
    topk: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    qk_rope_head_dim: int,
) -> int:
    """Use the decode core plan where it applies. Keep the original BF16
    split count to preserve the bits and LSE layout of each DCP record."""
    if _use_decode_core_records(
        tokens=tokens,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        kv_lora_rank=512,
        qk_rope_head_dim=qk_rope_head_dim,
    ) and not _use_row_records(
        tokens=tokens,
        heads=heads,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        kv_lora_rank=512,
        qk_rope_head_dim=qk_rope_head_dim,
    ):
        return _records_decode_core_plan(tokens=tokens, heads=heads, topk=topk).splits
    return _select_num_kv_splits(
        num_tokens=tokens,
        num_heads=heads,
        topk_width=topk,
        max_seqlen_k=topk,
        is_fp8=q_dtype in _FP8_DTYPES,
        native_fp8=q_dtype == kv_dtype and q_dtype in _FP8_DTYPES,
        split_bf16=False,
        qk_rope_head_dim=qk_rope_head_dim,
        is_prefill=False,
    )


def launch_gluon_dsa_decode_dcp_records_gfx950(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    page_size: int,
    logit_cap: float = 0.0,
    k_scale: float = 1.0,
    workspace: torch.Tensor | None = None,
    *,
    warm_split_variants: bool,
) -> torch.Tensor:
    """:func:`launch_gluon_dsa_decode_gfx950` with ``return_lse`` over a
    KVP gather's rank-major query ``[ranks, tokens, local_heads, dim]``,
    returning the DCP records (int32 ``[ranks, tokens, local_heads,
    kv_lora_rank / 2 + 1]``) ``dispatch_dcp_attention_partials`` packs from
    its output and LSE.

    The rows take the row kernel where ``_use_row_records`` admits them,
    else the 128-key-tile decode core from ``_RECORDS_DECODE_CORE_MIN_ROWS``
    rows of native FP8 with 64 RoPE dims, else the dense core. A row runs
    at most as many key splits as its live tiles fill (the decode core's
    :func:`_records_decode_core_split_tiles`, the dense core's
    :func:`_records_split_tiles`). BF16 records keep the original split schedule.
    Different split counts can change the output rounding.
    Ranks may lie further apart than their contiguous rows; other layouts
    are copied first. The records lead ``workspace`` when given (flat
    contiguous int32 of at least
    :func:`gluon_dsa_decode_dcp_records_workspace_bytes_gfx950` bytes).
    Raises ``ValueError`` for a size
    :func:`gluon_dsa_decode_dcp_records_supported_gfx950` refuses."""
    if logit_cap != 0.0:
        raise ValueError("Gluon DSA does not support logit_cap")
    _check_inputs(
        q,
        topk_slots,
        topk_lens,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        page_size=page_size,
    )
    ranks, tokens, local_heads, _ = q.shape
    dense_kv = _flatten_dense_kv_cache(kv_cache).contiguous()
    if not gluon_dsa_decode_dcp_records_supported_gfx950(
        tokens=tokens,
        heads=ranks * local_heads,
        topk=topk_slots.shape[1],
        q_dtype=q.dtype,
        kv_dtype=dense_kv.dtype,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
    ):
        raise ValueError(
            "DSA decode records need the dense matrix core "
            "(check gluon_dsa_decode_dcp_records_supported_gfx950 first)"
        )
    if workspace is not None:
        needed = gluon_dsa_decode_dcp_records_workspace_bytes_gfx950(
            tokens=tokens,
            heads=ranks * local_heads,
            topk=topk_slots.shape[1],
            q_dtype=q.dtype,
            kv_dtype=dense_kv.dtype,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
        )
        if (
            workspace.dtype != torch.int32
            or workspace.dim() != 1
            or not workspace.is_contiguous()
            or workspace.nbytes < needed
        ):
            raise ValueError(
                f"DSA records need a flat contiguous int32 workspace of {needed} "
                f"bytes, got {workspace.dtype} {tuple(workspace.shape)}"
            )
    dim = q.shape[3]
    # The query's direct-to-LDS copy needs a 16-byte-aligned base and
    # 16-element-aligned row offsets, and its buffer loads a span under 2**31
    # bytes.
    if (
        q.stride()[1:] != (local_heads * dim, dim, 1)
        or q.stride(0) % 16
        or q.data_ptr() % 16
        or ((ranks - 1) * q.stride(0) + tokens * local_heads * dim) * q.element_size()
        >= 2**31
    ):
        q = q.contiguous()
    if _use_row_records(
        tokens=tokens,
        heads=ranks * local_heads,
        q_dtype=q.dtype,
        kv_dtype=dense_kv.dtype,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
    ):
        return _launch_row_records(
            q,
            dense_kv,
            topk_slots.contiguous(),
            topk_lens.contiguous(),
            softmax_scale=float(softmax_scale) * float(k_scale),
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            workspace=workspace,
        )
    if _use_decode_core_records(
        tokens=tokens,
        q_dtype=q.dtype,
        kv_dtype=dense_kv.dtype,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
    ):
        plan = _records_decode_core_plan(
            tokens=tokens, heads=ranks * local_heads, topk=topk_slots.shape[1]
        )
        return _launch_dense_kv(
            q,
            dense_kv,
            topk_slots.contiguous(),
            topk_lens.contiguous(),
            None,
            num_kv_splits=plan.splits,
            softmax_scale=float(softmax_scale) * float(k_scale),
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            is_prefill=False,
            lse=None,
            records=True,
            workspace=workspace,
            core=plan.core,
            kv_stages=plan.kv_stages,
        )
    topk_slots = topk_slots.contiguous()
    topk_lens = topk_lens.contiguous()
    heads = ranks * local_heads
    topk = topk_slots.shape[1]
    launch = functools.partial(
        _launch_dense_kv,
        softmax_scale=float(softmax_scale) * float(k_scale),
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        is_prefill=False,
        lse=None,
        records=True,
        core="dense",
        kv_stages=1,
    )
    if warm_split_variants and q.dtype == torch.bfloat16:
        variants = _warmup_split_counts(
            tokens,
            returns_lse=True,
            num_heads=heads,
            topk_width=topk,
            max_seqlen_k=topk,
            is_fp8=False,
            native_fp8=False,
            split_bf16=False,
            qk_rope_head_dim=qk_rope_head_dim,
            is_prefill=False,
        )
        # The records reduction takes a runtime split count and has no buckets.
        for splits in {plan.splits > 1: plan.splits for plan in variants}.values():
            launch(
                q[:, :1],
                dense_kv,
                topk_slots[:1],
                topk_lens[:1],
                None,
                num_kv_splits=splits,
                workspace=None,
            )
    return launch(
        q,
        dense_kv,
        topk_slots,
        topk_lens,
        None,
        num_kv_splits=_records_num_kv_splits(
            tokens=tokens,
            heads=heads,
            topk=topk,
            q_dtype=q.dtype,
            kv_dtype=dense_kv.dtype,
            qk_rope_head_dim=qk_rope_head_dim,
        ),
        workspace=workspace,
    )


def launch_gluon_dsa_prefill_gfx950(
    q: torch.Tensor,
    kv_cache: torch.Tensor | None,
    sparse_kv_cache: torch.Tensor | None,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor | None,
    max_seqlen_k: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    page_size: int,
    q_len_per_req: int = 1,
    logit_cap: float = 0.0,
    k_scale: float = 1.0,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    warm_split_variants: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    del q_len_per_req
    if logit_cap != 0.0:
        raise ValueError("Gluon DSA does not support logit_cap")
    return _run_dsa(
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=sparse_kv_cache,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        page_size=page_size,
        k_scale=k_scale,
        out=out,
        max_seqlen_k=max_seqlen_k,
        is_prefill=True,
        warm_split_variants=warm_split_variants,
        return_lse=return_lse,
    )
