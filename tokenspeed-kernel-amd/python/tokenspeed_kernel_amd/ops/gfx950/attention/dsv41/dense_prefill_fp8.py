# Copyright (c) 2024-2026 Advanced Micro Devices, Inc. All rights reserved.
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

"""CDNA4 FP8-dot prefill attention over an E4M3 dense workspace.

One query row and 64 heads per program: 64-key tiles are gathered by row id
straight into LDS (no dequantization stage), E4M3 QK runs on scaled
16x16x128 MFMA with unit scales, P is quantized to E4M3 for a scaled 32x32x64
PV MFMA, and a lazy running max skips most accumulator rescales.

``indices`` is a dense ``[tokens, width]`` int32 matrix of workspace rows with
``-1`` holes (window rows before a request's first position, selections past
its visible history), and ``lens`` gives each row's active width. Holes and
rows past the workspace are masked out of the scores and read as zeros, so no
host-side compaction is needed. The workspace holds E4M3 codes at unit scale;
q stays BF16 and is quantized in the prologue with one E4M3 scale per head.
"""

from __future__ import annotations

import math

import torch
from tokenspeed_kernel_amd import _scratch
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.dense_prefill import (
    _shares_storage,
)

__all__ = ["launch_gluon_dsv41_dense_prefill_fp8_gfx950"]

LOG2E: gl.constexpr = gl.constexpr(1.4426950408889634)
E4M3_MAX: gl.constexpr = gl.constexpr(448.0)
_LOG2_E4M3_MAX = math.log2(448.0)
BN: gl.constexpr = gl.constexpr(64)  # keys per tile
D: gl.constexpr = gl.constexpr(512)  # latent width = V width


@gluon.jit
def _sched_barrier():
    gl.amd.hint.sched_barrier()


# The loop's f32 math as unpacked VOP3 ops: LLVM would pair them into
# v_pk_*, which cannot issue while an MFMA is in flight.
@gluon.jit
def _fma(a, b, c):
    return gl.inline_asm_elementwise(
        "v_fma_f32 $0, $1, $2, $3", "=v,v,v,v", [a, b, c], dtype=gl.float32,
        is_pure=True, pack=1,
    )  # fmt: skip


@gluon.jit
def _mul(a, b):
    return gl.inline_asm_elementwise(
        "v_mul_f32 $0, $1, $2", "=v,v,v", [a, b], dtype=gl.float32, is_pure=True,
        pack=1,
    )  # fmt: skip


@gluon.jit
def _add(a, b):
    return gl.inline_asm_elementwise(
        "v_add_f32 $0, $1, $2", "=v,v,v", [a, b], dtype=gl.float32, is_pure=True,
        pack=1,
    )  # fmt: skip


# For operands a v_exp_f32 may have just written: LLVM pads the trans
# forwarding hazard for its own instructions but not for inline asm.
@gluon.jit
def _add_after_trans(a, b):
    return gl.inline_asm_elementwise(
        "s_nop 0\n\tv_add_f32 $0, $1, $2", "=v,v,v", [a, b], dtype=gl.float32,
        is_pure=True, pack=1,
    )  # fmt: skip


@gluon.jit
def _relayout(smem, layout: gl.constexpr):
    """The same LDS bytes under another shared layout."""
    return smem.reinterpret(smem.dtype, smem.shape, layout)


@aggregate
class _Config:
    """Compile-time shape and layouts (64 heads, 4 warps, whole rows)."""

    BLOCK_H: gl.constexpr
    NUM_WARPS: gl.constexpr
    LAZY_LOG2: gl.constexpr
    KV_INT64: gl.constexpr
    BLOCK_M: gl.constexpr
    P_SCALE_LOG2: gl.constexpr
    QK_MFMA: gl.constexpr
    PV_MFMA: gl.constexpr
    PV_K_WIDTH: gl.constexpr
    GATHER_L: gl.constexpr
    K_SH: gl.constexpr
    V_SH: gl.constexpr
    P_SH: gl.constexpr
    ROW_L: gl.constexpr
    KEY_L: gl.constexpr
    WIDE_L: gl.constexpr

    @gluon.constexpr_function
    def __init__(self, BLOCK_H, NUM_WARPS, LAZY_LOG2, KV_INT64):
        assert BLOCK_H == 64 and NUM_WARPS == 4
        BLOCK_M = BLOCK_H
        head_waves = min(NUM_WARPS, BLOCK_M // 16)
        key_waves = NUM_WARPS // head_waves
        assert key_waves == 1
        qk = gl.amd.AMDMFMALayout(4, [16, 16, 128], True, [head_waves, key_waves])
        # LDS image of a [64, 512] tile: a 16 B run of dims, then 1 KB blocks
        # with a pad after each, a bank-conflict-free order for the K
        # ds_read_b128 and V^T ds_read_b64_tr_b8 passes.
        pv = gl.amd.AMDMFMALayout(
            4, [32, 32, 64], True, [1, NUM_WARPS],
            tiles_per_warp=[1, 512 // 32 // NUM_WARPS],
        )  # fmt: skip
        kv = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [0, 32],
              [0, 64], [0, 128], [0, 256], [16, 0], [8, 0], [32, 0]]  # fmt: skip
        k_sh = gl.PaddedSharedLayout([[1024, 32]], kv, [], [64, 512])
        p_sh = gl.PaddedSharedLayout.with_identity_for(
            [[64, 16]], [BLOCK_M, 64], [1, 0]
        )
        warp_bits = NUM_WARPS.bit_length() - 1
        block = sorted(kv[10:], key=lambda b: b[0] != 0)
        reg_blocks = len(block) - warp_bits
        gather = gl.DistributedLinearLayout(
            reg_bases=kv[:4] + block[:reg_blocks],
            lane_bases=kv[4:10],
            warp_bases=block[reg_blocks:],
            block_bases=[],
            shape=[64, 512],
        )
        self.BLOCK_H = gl.constexpr(BLOCK_H)
        self.NUM_WARPS = gl.constexpr(NUM_WARPS)
        self.LAZY_LOG2 = gl.constexpr(LAZY_LOG2)
        self.KV_INT64 = gl.constexpr(KV_INT64)
        self.BLOCK_M = gl.constexpr(BLOCK_M)
        self.P_SCALE_LOG2 = gl.constexpr(_LOG2_E4M3_MAX - LAZY_LOG2)
        self.QK_MFMA = gl.constexpr(qk)
        self.PV_MFMA = gl.constexpr(pv)
        self.PV_K_WIDTH = gl.constexpr(16)
        self.GATHER_L = gl.constexpr(gather)
        self.K_SH = gl.constexpr(k_sh)
        self.V_SH = gl.constexpr(k_sh)
        self.P_SH = gl.constexpr(p_sh)
        self.ROW_L = gl.constexpr(gl.SliceLayout(1, qk))
        self.KEY_L = gl.constexpr(gl.SliceLayout(1, gather))
        self.WIDE_L = gl.constexpr(
            gl.BlockedLayout([1, 8], [1, 64], [NUM_WARPS, 1], [1, 0])
        )


@gluon.jit
def _load_row_ids(idx_base, k, n, KL: gl.constexpr):
    """Workspace rows of keys k .. k + 64, clamped to key n - 1 (a holey -1
    stays -1; an empty list reads index -1 as 0)."""
    kg = gl.arange(0, BN, layout=KL)
    return gl.amd.cdna4.buffer_load(idx_base, gl.minimum(k + kg, n - 1))


@gluon.jit
def _gather_tile(cfg, kv_dst, kv_ptr, zero_row, rid, cols, row_bound):
    """One tile of E4M3 rows into a ring slot, as one commit group. Holes and
    rows past the workspace read zeros (masked buffer copies), or with KV_INT64
    a zero row: every lane issues its copy, so the wait counts hold."""
    valid = rid.to(gl.uint32, bitcast=True) < row_bound
    if cfg.KV_INT64:
        rp = gl.where(valid, kv_ptr + rid.to(gl.int64) * D, zero_row)
        gl.amd.cdna4.async_copy.global_load_to_shared(
            kv_dst, rp[:, None] + cols[None, :]
        )
    else:
        safe = gl.where(valid, rid, 0)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            kv_dst, kv_ptr, (safe * D)[:, None] + cols[None, :], mask=valid[:, None]
        )
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _live_keys(cfg, idx_base, k0, n, row_bound):
    """Which of the 32 keys k0 .. k0 + 32 are below n and name a workspace row,
    in the score columns' layout. Loaded before the tile's QK MFMAs, so the
    index reads (L1 hits: the gather read them) overlap them."""
    kcol = gl.arange(0, BN // 2, layout=gl.SliceLayout(0, cfg.QK_MFMA))
    key = k0 + kcol
    ids = gl.amd.cdna4.buffer_load(idx_base, gl.minimum(key, n - 1))
    return (key < n) & (ids.to(gl.uint32, bitcast=True) < row_bound)


@gluon.jit
def _k_chunk(cfg, kvt, i: gl.constexpr, NK: gl.constexpr):
    """K chunk i of the tile as the QK MFMA's B operand: keys (i // 4) * NK ..
    + NK, dims (i % 4) * 128 .. + 128."""
    k_op: gl.constexpr = gl.DotOperandLayout(1, cfg.QK_MFMA, 16)
    kc = kvt.slice((i // 4) * NK, NK, dim=0).slice((i % 4) * 128, 128, dim=1)
    return kc.permute([1, 0]).load(k_op).to(gl.float8e4nv, bitcast=True)


@gluon.jit
def _qk_halves(cfg, kvt, qc):
    """Scores of the tile's two 32-key halves, q in 128-dim chunks qc. Each K
    chunk is read before the previous chunk's MFMAs."""
    HB: gl.constexpr = BN // 2
    S0 = gl.zeros([qc[0].shape[0], HB], gl.float32, cfg.QK_MFMA)
    S1 = S0
    k = _k_chunk(cfg, kvt, 0, HB)
    for i in gl.static_range(8):
        kn = k
        if i + 1 < 8:
            kn = _k_chunk(cfg, kvt, i + 1, HB)
        _sched_barrier()
        if i < 4:
            S0 = gl.amd.cdna4.mfma_scaled(qc[i], None, "e4m3", k, None, "e4m3", S0)
        else:
            S1 = gl.amd.cdna4.mfma_scaled(qc[i - 4], None, "e4m3", k, None, "e4m3", S1)
        _sched_barrier()
        k = kn
    return S0, S1


@gluon.jit
def _attend_tile(
    cfg, kvt, p_smem, alpha_smem, q, c, acc, m_i, l_i, idx_base, k0, n, row_bound
):
    """One tile: keys k0 .. k0 + 64 of a row of n keys."""
    HB: gl.constexpr = BN // 2
    ok0 = _live_keys(cfg, idx_base, k0, n, row_bound)
    ok1 = _live_keys(cfg, idx_base, k0 + HB, n, row_bound)
    S0, S1 = _qk_halves(cfg, kvt, q)
    S0 = gl.where(ok0[None, :], S0, float("-inf"))
    S1 = gl.where(ok1[None, :], S1, float("-inf"))
    mx = gl.maximum(gl.max(S0, axis=1), gl.max(S1, axis=1))
    # c > 0, so the max of the scaled scores is the scaled max
    m_cand = gl.maximum(m_i, mx * c)
    m_new = gl.where(m_cand > m_i + cfg.LAZY_LOG2, m_cand, m_i)
    # A row with no key so far keeps m = -inf: subtract 0, rescale by 1.
    live = m_new > float("-inf")
    alpha = gl.where(live, gl.exp2(m_i - m_new), 1.0)
    m_sub = gl.where(live, m_new - cfg.P_SCALE_LOG2, 0.0)
    c2 = gl.broadcast(c[:, None], S0)[0]
    nm = gl.broadcast(-m_sub[:, None], S0)[0]
    p0 = gl.exp2(_fma(S0, c2, nm))
    p1 = gl.exp2(_fma(S1, c2, nm))
    l_i = _fma(l_i, alpha, gl.reduce(_add_after_trans(p0, p1), 1, _add))
    p_smem.slice(0, HB, dim=1).store(p0.to(gl.float8e4nv).to(gl.uint8, bitcast=True))
    p_smem.slice(HB, HB, dim=1).store(p1.to(gl.float8e4nv).to(gl.uint8, bitcast=True))
    alpha_smem.store(alpha)
    gl.barrier()
    # acc * alpha + P V; a uniform branch: on most tiles no row max moved
    alpha_pv = alpha_smem.load(gl.SliceLayout(1, cfg.PV_MFMA))
    if gl.min(alpha_pv, axis=0) < 1.0:
        acc = _mul(acc, gl.broadcast(alpha_pv[:, None], acc)[0])
    p_op: gl.constexpr = gl.DotOperandLayout(0, cfg.PV_MFMA, cfg.PV_K_WIDTH)
    v_op: gl.constexpr = gl.DotOperandLayout(1, cfg.PV_MFMA, cfg.PV_K_WIDTH)
    v = _relayout(kvt, cfg.V_SH).load(v_op).to(gl.float8e4nv, bitcast=True)
    p = p_smem.load(p_op).to(gl.float8e4nv, bitcast=True)
    acc = gl.amd.cdna4.mfma_scaled(p, None, "e4m3", v, None, "e4m3", acc)
    return acc, m_new, l_i


@gluon.jit
def _load_q(q_ptr, q_stride1: gl.constexpr, C0: gl.constexpr, NC: gl.constexpr,BLOCK_M: gl.constexpr, layout: gl.constexpr):  # fmt: skip
    hq = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, layout))
    cq = gl.arange(0, NC, layout=gl.SliceLayout(0, layout))
    return gl.amd.cdna4.buffer_load(q_ptr + C0, hq[:, None] * q_stride1 + cq[None, :])


@gluon.jit
def _q_fp8(cfg, q_ptr, q_stride1: gl.constexpr):
    """BF16 q as four 128-dim E4M3 dot operands, one scale per head."""
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [cfg.NUM_WARPS, 1], [1, 0])
    BM: gl.constexpr = cfg.BLOCK_M
    q0 = _load_q(q_ptr, q_stride1, 0, 128, BM, ql).to(gl.float32)
    q1 = _load_q(q_ptr, q_stride1, 128, 128, BM, ql).to(gl.float32)
    q2 = _load_q(q_ptr, q_stride1, 256, 128, BM, ql).to(gl.float32)
    q3 = _load_q(q_ptr, q_stride1, 384, 128, BM, ql).to(gl.float32)
    amax = gl.maximum(
        gl.maximum(gl.max(gl.abs(q0), axis=1), gl.max(gl.abs(q1), axis=1)),
        gl.maximum(gl.max(gl.abs(q2), axis=1), gl.max(gl.abs(q3), axis=1)),
    )
    s = gl.maximum(amax, 1e-30) / E4M3_MAX
    q_op: gl.constexpr = gl.DotOperandLayout(0, cfg.QK_MFMA, 16)
    q_dot = (
        gl.convert_layout((q0 / s[:, None]).to(gl.float8e4nv), q_op),
        gl.convert_layout((q1 / s[:, None]).to(gl.float8e4nv), q_op),
        gl.convert_layout((q2 / s[:, None]).to(gl.float8e4nv), q_op),
        gl.convert_layout((q3 / s[:, None]).to(gl.float8e4nv), q_op),
    )
    return q_dot, gl.convert_layout(s, cfg.ROW_L)


def _fp8_prefill_launch_metadata(grid, kernel, args):
    """Report FP8 prefill capacity without reading device-resident lengths."""
    tokens = args["num_queries"]
    heads = args["BLOCK_H"] * args["HEAD_BLOCKS"]
    width = args["width"]
    return {
        "name": kernel.name,
        # QK^T and PV over every selected slot, both as FP8 dots.
        "flops8": 4 * tokens * heads * width * 512,
        # Each program gathers its token's selected E4M3 rows (and indices)
        # once for its 64 heads, and reads BF16 q and writes BF16 out once.
        "bytes": tokens * args["HEAD_BLOCKS"] * width * (512 + 4)
        + 2 * tokens * heads * 512 * 2,
    }


@gluon.jit(
    launch_metadata=_fp8_prefill_launch_metadata,
    do_not_specialize=["num_queries", "num_rows", "width"],
)
def gluon_dsv41_dense_prefill_fp8_gfx950(
    q_ptr,  # [C, H, 512] bf16
    kv_ptr,  # [rows, 512] e4m3 codes (uint8 view)
    zero_row,  # 512 zero bytes, read only under KV_INT64 (holes)
    out_ptr,  # [C, H, 512] bf16
    idx_ptr,  # [C, width] int32 workspace rows, -1 holes
    lens_ptr,  # [C] int32 active widths
    sink_ptr,  # [H] f32
    num_queries,
    num_rows,
    sm_scale,
    width,
    q_stride0: gl.constexpr,
    q_stride1: gl.constexpr,
    out_stride0: gl.constexpr,
    out_stride1: gl.constexpr,
    BLOCK_H: gl.constexpr,
    LAZY_LOG2: gl.constexpr,
    KV_INT64: gl.constexpr,
    HEAD_BLOCKS: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    cfg = _Config(BLOCK_H, gl.num_warps(), LAZY_LOG2, KV_INT64)
    BLOCK_M: gl.constexpr = cfg.BLOCK_M
    # A row's head blocks run at program ids L, L + NUM_XCDS, ..: on one XCD,
    # so the later blocks hit the first one's gathers in L2.
    L = gl.program_id(0)
    row = (L // (NUM_XCDS * HEAD_BLOCKS)) * NUM_XCDS + L % NUM_XCDS
    h0 = (L // NUM_XCDS) % HEAD_BLOCKS * BLOCK_H
    if row >= num_queries:
        return
    q_row = q_ptr + row.to(gl.int64) * q_stride0 + h0 * q_stride1
    idx_base = idx_ptr + row.to(gl.int64) * width
    n = gl.minimum(gl.load(lens_ptr + row), width)
    # One unsigned compare rejects holes (-1 wraps above every bound) and rows
    # past the workspace.
    row_bound = gl.minimum(num_rows, 2**31 - 1).to(gl.uint32)

    # q is quantized before the ring is live
    q, q_s = _q_fp8(cfg, q_row, q_stride1)
    c = q_s * (sm_scale * LOG2E)

    kv0 = gl.allocate_shared_memory(gl.uint8, [BN, D], cfg.K_SH)
    kv1 = gl.allocate_shared_memory(gl.uint8, [BN, D], cfg.K_SH)
    cols = gl.arange(0, D, layout=gl.SliceLayout(0, cfg.GATHER_L))
    p_smem = gl.allocate_shared_memory(gl.uint8, [BLOCK_M, BN], cfg.P_SH)
    alpha_smem = gl.allocate_shared_memory(
        gl.float32, [BLOCK_M], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    m_i = gl.full([BLOCK_M], float("-inf"), gl.float32, cfg.ROW_L)
    l_i = gl.zeros([BLOCK_M], gl.float32, cfg.ROW_L)
    acc = gl.zeros([BLOCK_M, D], gl.float32, cfg.PV_MFMA)

    r = _load_row_ids(idx_base, 0, n, cfg.KEY_L)
    _gather_tile(cfg, kv0, kv_ptr, zero_row, r, cols, row_bound)
    r = _load_row_ids(idx_base, BN, n, cfg.KEY_L)
    # Unrolled over the two slots. An odd tile count runs one fully masked
    # tile.
    for it in range(gl.cdiv(gl.cdiv(n, BN), 2)):
        t = it * 2
        # tile t landed; the wait's barrier also retires the other slot's reads
        gl.amd.cdna4.async_copy.wait_group(0)
        _gather_tile(cfg, kv1, kv_ptr, zero_row, r, cols, row_bound)
        r = _load_row_ids(idx_base, (t + 2) * BN, n, cfg.KEY_L)
        acc, m_i, l_i = _attend_tile(
            cfg, kv0, p_smem, alpha_smem, q, c, acc, m_i, l_i, idx_base, t * BN,
            n, row_bound,
        )  # fmt: skip
        gl.amd.cdna4.async_copy.wait_group(0)
        _gather_tile(cfg, kv0, kv_ptr, zero_row, r, cols, row_bound)
        r = _load_row_ids(idx_base, (t + 3) * BN, n, cfg.KEY_L)
        acc, m_i, l_i = _attend_tile(
            cfg, kv1, p_smem, alpha_smem, q, c, acc, m_i, l_i, idx_base,
            (t + 1) * BN, n, row_bound,
        )  # fmt: skip
    gl.amd.cdna4.async_copy.wait_group(0)

    # Normalize; the sink adds to the denominator. A row with no key outputs
    # zeros, also under a -inf sink, whose exp2(sink - m_i) is NaN there.
    hs = gl.arange(0, BLOCK_M, layout=cfg.ROW_L)
    sink = gl.load(sink_ptr + h0 + hs) * LOG2E
    rs = gl.where(
        m_i > float("-inf"),
        1.0 / (l_i + gl.exp2(sink - m_i + cfg.P_SCALE_LOG2)),
        0.0,
    )
    x = acc * gl.convert_layout(rs, gl.SliceLayout(1, acc.type.layout))[:, None]
    o = gl.convert_layout(x.to(gl.bfloat16), cfg.WIDE_L)
    ho = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.WIDE_L))
    co = gl.arange(0, D, layout=gl.SliceLayout(0, cfg.WIDE_L))
    gl.amd.cdna4.buffer_store(
        o,
        out_ptr + row.to(gl.int64) * out_stride0 + h0 * out_stride1,
        ho[:, None] * out_stride1 + co[None, :],
    )


def launch_gluon_dsv41_dense_prefill_fp8_gfx950(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    lens: torch.Tensor,
    attn_sink: torch.Tensor,
    softmax_scale: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Selected prefill attention of BF16 q over an E4M3 dense workspace.

    Args:
        q: BF16 ``[tokens, heads, 512]`` queries, heads a multiple of 64.
        kv: E4M3 workspace codes at unit scale, reshapeable to rows of 512.
        indices: Int32 ``[tokens, width]`` workspace rows; -1 and rows past
            the workspace are holes.
        lens: Int32 ``[tokens]`` active width of each query row.
        attn_sink: FP32 or BF16 sink logits, at least one per head.
        softmax_scale: Positive, finite scale of the QK scores.
        out: Optional contiguous BF16 output shaped like q.

    Returns:
        The BF16 ``[tokens, heads, 512]`` attention output (``out`` when
        given).
    """
    if q.dtype != torch.bfloat16 or q.ndim != 3 or q.shape[-1] != 512:
        raise ValueError(
            f"q must be BF16 [tokens, heads, 512], got {q.dtype} {tuple(q.shape)}"
        )
    if q.shape[1] % 64:
        raise ValueError(f"FP8 prefill needs a multiple of 64 heads, got {q.shape[1]}")
    if kv.dtype != torch.float8_e4m3fn:
        raise ValueError(f"kv must be an E4M3 workspace, got {kv.dtype}")
    tokens, heads, _ = q.shape
    if indices.dtype != torch.int32 or indices.ndim != 2 or indices.shape[0] != tokens:
        raise ValueError("indices must be int32 [tokens, width]")
    if lens.dtype != torch.int32 or lens.shape != (tokens,):
        raise ValueError("lens must be int32 [tokens]")
    if attn_sink.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"attn_sink must be FP32 or BF16, got {attn_sink.dtype}")
    if attn_sink.device != q.device or not attn_sink.is_contiguous():
        raise ValueError("attn_sink must be contiguous and on the same device as q")
    if attn_sink.numel() < heads:
        raise ValueError("attn_sink must provide at least one value per query head")
    # Holes are masked to -inf before the scale multiplies them.
    if not 0.0 < softmax_scale < math.inf:
        raise ValueError(
            f"softmax_scale must be positive and finite, got {softmax_scale}"
        )
    q = q.contiguous()
    indices = indices.contiguous()
    lens = lens.contiguous()
    kv_rows = kv.reshape(-1, 512)
    if not kv_rows.is_contiguous():
        raise ValueError("kv rows must be contiguous")
    output = torch.empty_like(q) if out is None else out
    if out is not None and (
        out.shape != q.shape or out.dtype != q.dtype or not out.is_contiguous()
    ):
        raise ValueError("out must be a contiguous BF16 tensor shaped like q")
    if out is not None:
        # Programs store their rows while others may still read q.
        for name, tensor in (
            ("q", q),
            ("kv", kv),
            ("indices", indices),
            ("lens", lens),
            ("attn_sink", attn_sink),
        ):
            if _shares_storage(out, tensor):
                raise ValueError(f"out must not alias {name}")
    if tokens == 0:
        return output
    sink = attn_sink.reshape(-1)[:heads].to(torch.float32).contiguous()
    block_h = 64
    head_blocks = heads // block_h
    xcds = 8
    grid = (
        triton.cdiv(tokens, xcds) * xcds * head_blocks if head_blocks > 1 else tokens,
    )
    codes = kv_rows.view(torch.uint8)
    # Holes under KV_INT64 read these zeros, so their V is finite and P = 0
    # keeps it out of the output.
    zero_row = _scratch.device_constant(
        ("dsv41_zero_row",),
        q.device,
        lambda: torch.zeros(1024, dtype=torch.uint8, device=q.device),
    )
    gluon_dsv41_dense_prefill_fp8_gfx950[grid](
        q,
        codes,
        zero_row,
        output,
        indices,
        lens,
        sink,
        tokens,
        kv_rows.shape[0],
        float(softmax_scale),
        width=indices.shape[1],
        q_stride0=q.stride(0),
        q_stride1=q.stride(1),
        out_stride0=output.stride(0),
        out_stride1=output.stride(1),
        BLOCK_H=block_h,
        LAZY_LOG2=8,
        # Sized by the whole allocation, not this view, so every batch's slice
        # of one workspace runs the same compiled kernel.
        KV_INT64=kv_rows.untyped_storage().nbytes() >= 2**31,
        HEAD_BLOCKS=head_blocks,
        NUM_XCDS=xcds,
        num_warps=4,
        waves_per_eu=2,
        llvm_fn_attrs="amdgpu-agpr-alloc=0",
        enable_fp_fusion=True,
    )
    return output
