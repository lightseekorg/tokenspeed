# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from TensorRT-LLM (tensorrt_llm/_torch/kernels/blackwell/mhc/mhc_boundary.py),
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Modified for TokenSpeed from vllm-project/vllm commit
# f5d93296c8ec82b7e7dabdb308d24d43cb1907bf.
"""DeepSeek-V4.1 shifted mHC boundary for decode-size batches (CuTe DSL).

The hidden dimension is split into 16 slices. For every token, a slice's CTA updates its
part of the residual stream, collapses it with the lagged pre-mix, and multiplies the
updated residual with its slice of the mixer weight on BF16 tensor cores. The weight is
rounded to TF32 and split into BF16 high and low parts that sum to it exactly
(`prepare_boundary_weight`), so every product equals the TF32 product of DeepGEMM's
Mega mHC. A 16-CTA cluster owns a tile of tokens and its CTAs push their partial mixes
and sums of squares to the CTA that owns the token through distributed shared memory.

The weight fragments stream from global memory (L2) straight into the mma operands
instead of being staged in shared memory, so a CTA needs at most ~110 KB of shared
memory and two CTAs share an SM: 14 clusters are co-resident on GB300, batches up to
`SINGLE_WAVE_ROWS` run in one wave, and larger batches launch additional `TILE`-row
clusters across waves without an outer persistent loop (avoiding register spills).
Optional CTA-local epilogue quantization writes group-32 E4M3 codes and coalesced
packed MN-major or MegaMoE routed/shared UE8M0 scales, and can omit BF16
`layer_input` writes on FP8-only boundaries. Every reduction runs in a fixed order, so
results are deterministic.
"""

from collections.abc import Callable

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator
from tokenspeed_kernel.thirdparty.cute_dsl.conversion import cvt_f16x2_f32

CLUSTER = 16
# Two CTAs of 320 threads (96 registers each) and at most ~110 KB of shared memory share
# an SM; 14 such 16-CTA clusters are co-resident on GB300.
THREADS = 320
SINKHORN_THREADS = 128
CTAS_PER_SM = 2
MMA_WARPS = 10
CLUSTERS = 14
MULT = 4
MIXES = 24
# floats per pushed token partial: 24 mixes, sum of squares of residual_cur, padding
RECV = 28
TILE = 24
SINGLE_WAVE_ROWS = CLUSTERS * TILE
QUANTIZE_MODES = frozenset({"none", "packed", "mega_moe"})
# k16 steps of weight fragments each MMA warp keeps in flight.
PREFETCH = 4
# Per tile, measured on GB300: (one 8-wide chunk per thread in every elementwise pass,
# the first cluster prefetches the weight into L2 at the start).
_TILE_CONFIG = {
    **{tile: (True, False) for tile in (9, 10, 11, 12, 13, 14, 17, 18, 19, 21)},
    16: (False, True),
    22: (False, True),
}

_ATT = llvm.AsmDialect.AD_ATT


def _asm(result, args, body, constraints, side_effects=True, loc=None, ip=None):
    return llvm.inline_asm(
        result,
        [a.ir_value(loc=loc, ip=ip) for a in args],
        body,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=_ATT,
        loc=loc,
        ip=ip,
    )


def _fields(out, n, ty, wrap, loc, ip):
    return tuple(
        wrap(llvm.extractvalue(ty, out, [i], loc=loc, ip=ip)) for i in range(n)
    )


@dsl_user_op
def lds_v4_u32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int32(addr)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return _fields(out, 4, T.i32(), Uint32, loc, ip)


@dsl_user_op
def lds_v4_f32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int32(addr)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        loc=loc,
        ip=ip,
    )
    return _fields(out, 4, T.f32(), Float32, loc, ip)


@dsl_user_op
def lds_f32(addr, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [Int32(addr)], "ld.shared.f32 $0, [$1];", "=f,r", loc=loc, ip=ip)
    )


@dsl_user_op
def ldsm_x4(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int32(addr)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return _fields(out, 4, T.i32(), Uint32, loc, ip)


@dsl_user_op
def sts_f32(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(addr), Float32(value)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sts_v2_f32(addr, a, b, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(addr), Float32(a), Float32(b)],
        "st.shared.v2.f32 [$0], {$1, $2};",
        "r,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sts_v4_u32(addr, w, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(addr)] + [Uint32(v) for v in w],
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sts_u32(addr, w, *, loc=None, ip=None):
    _asm(
        None, [Int32(addr), Uint32(w)], "st.shared.u32 [$0], $1;", "r,r", loc=loc, ip=ip
    )


@dsl_user_op
def sts_u8(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(addr), Uint32(value)],
        "st.shared.u8 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def lds_u32(addr, *, loc=None, ip=None):
    return Uint32(
        _asm(T.i32(), [Int32(addr)], "ld.shared.u32 $0, [$1];", "=r,r", loc=loc, ip=ip)
    )


@dsl_user_op
def lds_u16(addr, *, loc=None, ip=None):
    return Uint32(
        _asm(
            T.i32(),
            [Int32(addr)],
            "{\n.reg .u16 h;\nld.shared.u16 h, [$1];\ncvt.u32.u16 $0, h;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def sts_i64(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(addr), Int64(value)],
        "st.shared.s64 [$0], $1;",
        "r,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def lds_i64(addr, *, loc=None, ip=None):
    return Int64(
        _asm(T.i64(), [Int32(addr)], "ld.shared.s64 $0, [$1];", "=l,r", loc=loc, ip=ip)
    )


@dsl_user_op
def ldg_v4_u32(addr, ordered=False, *, loc=None, ip=None):
    """Load four u32 words globally via the non-coherent cache.

    `ordered` keeps the load where it is issued (a prefetch), instead of
    letting the compiler sink it to its first use.
    """
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        side_effects=ordered,
        loc=loc,
        ip=ip,
    )
    return _fields(out, 4, T.i32(), Uint32, loc, ip)


@dsl_user_op
def ldg_v4_f32(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(addr)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _fields(out, 4, T.f32(), Float32, loc, ip)


@dsl_user_op
def ldg_f32(addr, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(), [Int64(addr)], "ld.global.nc.f32 $0, [$1];", "=f,l", loc=loc, ip=ip
        )
    )


@dsl_user_op
def stg_v4_u32(addr, w, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr)] + [Uint32(v) for v in w],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def stg_v2_u32(addr, w0, w1, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr), Uint32(w0), Uint32(w1)],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def stg_u32(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr), Uint32(value)],
        "st.global.u32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def stg_u16(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr), Uint32(value)],
        "{\n.reg .u16 h;\ncvt.u16.u32 h, $1;\nst.global.u16 [$0], h;\n}",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def stg_u8(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr), Uint32(value)],
        "st.global.u8 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def stg_f32(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr), Float32(value)],
        "st.global.f32 [$0], $1;",
        "l,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def bulk_g2s(dst, src, size, bar, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(dst), Int64(src), Int32(size), Int32(bar)],
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",  # noqa: E501
        "r,l,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def bulk_prefetch_l2(src, size, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(src), Int32(size)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_async_v4(addr, w, bar, rank, *, loc=None, ip=None):
    """Store four words at the same shared-memory offset of CTA `rank`, completing on
    its `bar`."""
    _asm(
        None,
        [Int32(addr)] + [Uint32(v) for v in w] + [Int32(bar), Int32(rank)],
        "{\n.reg .b32 ra, rb;\nmapa.shared::cluster.u32 ra, $0, $6;\nmapa.shared::cluster.u32 rb, $5, $6;\n"  # noqa: E501
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [ra], {$1, $2, $3, $4}, [rb];\n}",  # noqa: E501
        "r,r,r,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_init(bar, count, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(bar), Int32(count)],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_fence_init(*, loc=None, ip=None):
    _asm(None, [], "fence.mbarrier_init.release.cluster;", "", loc=loc, ip=ip)


@dsl_user_op
def mbar_expect_tx(bar, size, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(bar), Int32(size)],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_wait(bar, phase, *, scope="cta", loc=None, ip=None):
    """Wait for `phase` on an mbarrier.

    `scope="cluster"` acquires data that peers delivered with st.async.
    """
    sem = ".acquire.cluster" if scope == "cluster" else ""
    _asm(
        None,
        [Int32(bar), Int32(phase)],
        "{\n.reg .pred p;\nWAIT:\n"
        f"mbarrier.try_wait.parity{sem}.shared::cta.b64 p, [$0], $1;\n"
        "@!p bra WAIT;\n}",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mma_bf16(a, b, c, *, loc=None, ip=None):
    """mma.sync m16n8k16 BF16 with FP32 accumulation."""
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Uint32(v) for v in a] + [Uint32(v) for v in b] + [Float32(v) for v in c],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, "  # noqa: E501
        "{$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _fields(out, 4, T.f32(), Float32, loc, ip)


@dsl_user_op
def rcp(x, *, loc=None, ip=None):
    """Compute IEEE reciprocal of a normal input.

    Uses the fast path of rcp.rn.f32 without its out-of-range branch.
    """
    return Float32(
        _asm(
            T.f32(),
            [Float32(x)],
            "{\n.reg .f32 r, e;\nrcp.approx.ftz.f32 r, $1;\nfma.rn.f32 e, $1, r, 0fBF800000;\n"  # noqa: E501
            "neg.f32 e, e;\nfma.rn.f32 $0, r, e, r;\n}",
            "=f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def bf16x2_lo(word, *, loc=None, ip=None):
    return Float32(
        llvm.bitcast(
            T.f32(), (Uint32(word) << 16).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
        )
    )


@dsl_user_op
def bf16x2_hi(word, *, loc=None, ip=None):
    high = Uint32(word) & Uint32(0xFFFF0000)
    return Float32(llvm.bitcast(T.f32(), high.ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def f32_bits(value, *, loc=None, ip=None):
    return Uint32(
        llvm.bitcast(T.i32(), Float32(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


@dsl_user_op
def bits_to_f32(bits, *, loc=None, ip=None):
    return Float32(
        llvm.bitcast(T.f32(), Uint32(bits).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


@dsl_user_op
def fabs_f32(value, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [Float32(value)],
            "abs.f32 $0, $1;",
            "=f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pack_fp8_x4(v0, v1, v2, v3, *, loc=None, ip=None):
    """Pack four FP32 values into four E4M3FN bytes in one Uint32 word."""
    return Uint32(
        _asm(
            T.i32(),
            [Float32(v0), Float32(v1), Float32(v2), Float32(v3)],
            "{\n.reg .b16 lo, hi;\n"
            "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n"
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n"
            "mov.b32 $0, {lo, hi};\n}",
            "=r,f,f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


def sigmoid(v):
    """Compute `1 / (1 + exp(-v))`.

    Clamps the denominator below 2^126 so the reciprocal is exact.
    """
    return rcp(cute.arch.fmin(Float32(1.0) + cute.math.exp(-v), Float32(2.0**126)))


def residual_update(pw, cm, xw, rw):
    """Compute BF16 pairs of updated residual streams for 8 hidden elements.

    Evaluates `bf16(post[s] * x + sum_j comb[j][s] * residual[j])` per stream
    `s`, matching `mhc_fused_hc`'s flush-to-zero FMA chain.
    """
    xf = [(bf16x2_lo(xw[p]), bf16x2_hi(xw[p])) for p in range(4)]
    rf = [
        [(bf16x2_lo(rw[j][p]), bf16x2_hi(rw[j][p])) for p in range(4)]
        for j in range(MULT)
    ]
    cur = []
    for s in range(MULT):
        words = []
        for p in range(4):
            nu = cute.arch.mul_packed_f32x2((pw[s], pw[s]), xf[p], ftz=True)
            for j in range(MULT):
                nu = cute.arch.fma_packed_f32x2(
                    (cm[j][s], cm[j][s]), rf[j][p], nu, ftz=True
                )
            words.append(Uint32(cvt_f16x2_f32(nu[0], nu[1], cutlass.BFloat16)))
        cur.append(words)
    return cur


def lagged_collapse(cur, pre, ssq_rc, ssq_li):
    """BF16 pairs of `li = bf16(sum_j pre[j] * residual_cur[j])` for 8 hidden
    elements, with the running sums of squares of residual_cur and li."""
    li = []
    for p in range(4):
        acc = (Float32(0.0), Float32(0.0))
        for j in range(MULT):
            v = (bf16x2_lo(cur[j][p]), bf16x2_hi(cur[j][p]))
            ssq_rc = cute.arch.fma_packed_f32x2(v, v, ssq_rc)
            acc = cute.arch.fma_packed_f32x2((pre[j], pre[j]), v, acc)
        word = Uint32(cvt_f16x2_f32(acc[0], acc[1], cutlass.BFloat16))
        li.append(word)
        v = (bf16x2_lo(word), bf16x2_hi(word))
        ssq_li = cute.arch.fma_packed_f32x2(v, v, ssq_li)
    return li, ssq_rc, ssq_li


class MhcBoundaryKernel:
    """Fused 16-CTA cluster mHC boundary kernel for `tile` tokens per wave.

    CTA `r` owns hidden `[r * slice, (r + 1) * slice)`.

    Mixer GEMM per CTA: `[48, K slice] x [K slice, tokens]` with rows 0-23 the
    high and rows 24-47 the low BF16 part of the weight. Warp `w < MMA_WARPS`
    takes the k16 steps `[w * steps_per_warp, (w + 1) * steps_per_warp)`; its
    A fragments stream from global memory `PREFETCH` steps ahead.

    Each 16-CTA cluster processes one token tile of `tile` rows; batches larger
    than `SINGLE_WAVE_ROWS` launch additional `TILE`-row clusters rather than
    an outer persistent loop so register pressure stays within 96 regs/thread.
    Optional epilogue FP8 quantization (`quantize_mode` `"packed"` or
    `"mega_moe"`) runs CTA-locally across 4-lane quads (`32` elements per
    group), coalesces scale writes through dead shared memory, and supports
    BF16 `layer_input` elision (`store_y_bf16=False`).
    """

    def __init__(
        self,
        hidden: int,
        sinkhorn_iters: int,
        tile: int,
        enable_pdl: bool,
        *,
        quantize_mode: str,
        store_y_bf16: bool,
    ):
        if quantize_mode not in QUANTIZE_MODES:
            raise ValueError(f"Unsupported quantize_mode: {quantize_mode!r}")
        if quantize_mode == "none" and not store_y_bf16:
            raise ValueError("store_y_bf16=False requires FP8 quantization")
        self.enable_pdl = enable_pdl
        self.tile = tile
        self.hidden = hidden
        self.sinkhorn_iters = sinkhorn_iters
        self.quantize_mode = quantize_mode
        self.store_y_bf16 = store_y_bf16
        one_chunk, self.l2_prefetch = _TILE_CONFIG.get(tile, (False, False))
        self.slice = hidden // CLUSTER
        if quantize_mode != "none" and (self.slice % 32 != 0 or hidden % 128 != 0):
            raise ValueError(
                f"FP8 mHC boundary requires slice % 32 == 0 and hidden % 128 == 0, "
                f"got hidden={hidden}"
            )
        self.groups_per_cta = self.slice // 32
        self.coalesce_sf = (self.groups_per_cta % 2) == 0
        self.sf_stride_bytes = ((self.groups_per_cta + 2 + 15) // 16) * 16
        self.sf_slots = (self.groups_per_cta + 3) // 4
        self.chunks = self.slice // 8
        self.parts = self.chunks // 2  # threads per token at two 8-wide chunks each
        self.k_steps = MULT * self.slice // 16
        self.steps_per_warp = self.k_steps // MMA_WARPS
        self.n_tiles = (self.tile + 7) // 8
        # padded token columns of the per-warp partials
        self.cols = 40 if tile > 16 else 24
        self.owned = (
            self.tile + CLUSTER - 1
        ) // CLUSTER  # at most 2: warp 0 runs 16 lanes per owned token
        self.li_words = (self.tile + 3) // 4 * 4
        # Elementwise passes (first token, tokens, 8-wide chunks per thread).
        # Gives each thread one chunk when tokens fit (2 * parts each), else
        # two; trailing tokens are staged in SMEM by bulk copies while pass 0
        # runs.
        one = THREADS // (2 * self.parts)
        self.passes: list[tuple[int, int, int]] = []
        first = 0
        while first < tile:
            if one_chunk or tile - first <= one:
                self.passes.append((first, min(tile - first, one), 1))
            else:
                self.passes.append((first, min(tile - first, 2 * one), 2))
            first += self.passes[-1][1]
        self.staged = tile - self.passes[0][1]
        # residual_cur rows in k16 block order; 16 bytes of padding per 32-wide chunk
        # and per row keep the elementwise stores and the ldmatrix rows on distinct
        # banks. A staged token's raw residual and x slices land in its residual_cur
        # and li rows, which the elementwise pass overwrites in place.
        self.r_chunk = 8 * 32 + 16
        self.r_row = self.slice // 32 * self.r_chunk + 16
        self.x_row = self.slice * 2
        off = 0

        def take(size, align=16):
            nonlocal off
            off = (off + align - 1) // align * align
            start = off
            off += size
            return start

        # residual_cur is dead after the mixer GEMM; per-warp partials reuse it.
        self.o_r = take(
            max(self.tile * self.r_row, MMA_WARPS * MIXES * self.cols * 4), 128
        )
        self.o_x = take(self.tile * self.x_row)
        # per-thread sums of squares of residual_cur and li, [2 parts][tile] each
        self.o_prc = take(self.tile * 2 * self.parts * 4)
        self.o_pli = take(self.tile * 2 * self.parts * 4)
        self.o_cta = take(self.tile * RECV * 4)
        self.o_cli = take(self.li_words * 4)
        self.o_rmix = take(self.owned * CLUSTER * RECV * 4)
        self.o_rli = take(CLUSTER * self.li_words * 4)
        self.o_tot = take(2 * RECV * 4)
        self.o_rows = take(2 * MULT * MULT * 4)
        self.o_rstd = take(self.li_words * 4)
        self.o_hcw = take(32 * 4)
        # pre / post / comb of the staged tokens: [pre | post | comb] blocks
        self.o_coef = take(max(self.staged, 1) * 24 * 4)
        self.o_bar = take(16, 8)
        # Precomputed UTCCP shared-expert scale row indices per token tile.
        self.o_srow = take(self.tile * 8 if self.quantize_mode == "mega_moe" else 0, 8)
        self.smem_bytes = off

    @cute.jit
    def __call__(
        self,
        x,
        residual,
        post,
        comb,
        pre_lag,
        weight,
        scale,
        base,
        norm_w,
        residual_out,
        layer_input,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        norm_eps: Float32,
        stream,
    ):
        tiles = Int32(
            (Int64(residual.shape[0]) + Int64(self.tile - 1)) // Int64(self.tile)
        )
        self.kernel(
            x,
            residual,
            post,
            comb,
            pre_lag,
            weight,
            scale,
            base,
            norm_w,
            residual_out,
            layer_input,
            pre_out,
            post_out,
            comb_out,
            x,
            pre_out,
            pre_out,
            Int64(0),
            Int32(1),
            rms_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            norm_eps,
        ).launch(
            grid=[tiles * CLUSTER, 1, 1],
            block=[THREADS, 1, 1],
            cluster=[CLUSTER, 1, 1],
            stream=stream,
            use_pdl=self.enable_pdl,
            min_blocks_per_mp=CTAS_PER_SM,
            # All of the unified L1 as shared memory: the carveout the compiler
            # derives from the block's size can be too small for two CTAs at
            # some tiles.
            preferred_smem_carveout=100,
        )

    @cute.kernel
    def kernel(
        self,
        x,
        residual,
        post,
        comb,
        pre_lag,
        weight,
        scale,
        base,
        norm_w,
        residual_out,
        layer_input,
        pre_out,
        post_out,
        comb_out,
        y_fp8,
        y_sf,
        y_shared_sf,
        sf_col_stride: Int64,
        shared_sf_block_m: Int32,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        norm_eps: Float32,
    ):
        """Run the 16-CTA cluster decode mHC boundary kernel for one tile."""
        S = self.slice
        tid = cute.arch.thread_idx()[0]
        bid = cute.arch.block_idx()[0]
        rank = bid % CLUSTER
        rows = Int64(residual.shape[0])
        t0 = Int64((bid // CLUSTER) * self.tile)
        staged = self.staged

        smem = SmemAllocator()
        sbase = smem.allocate(self.smem_bytes, 128).toint()
        s_hcw = sbase + self.o_hcw
        bar_in = sbase + self.o_bar
        bar_x = bar_in + 8
        hslice = Int64(rank * S)
        # this CTA's fragments of the stacked mixer:
        # [k16 step][3 m tiles][32 lanes][4]
        g_frag = weight.iterator.toint() + Int64(rank) * Int64(self.k_steps * 1536)

        if tid == 0:
            if cutlass.const_expr(staged > 0):
                mbar_init(bar_in, 1)
            mbar_init(bar_x, 1)
            mbar_fence_init()

        # ---- hc scale and base to shared memory
        if (tid >= 256) & (tid < 256 + 3 + MIXES):
            i = tid - 256
            if i < 3:
                sts_f32(s_hcw + i * 4, ldg_f32(scale.iterator.toint() + i * 4))
            else:
                sts_f32(s_hcw + i * 4, ldg_f32(base.iterator.toint() + (i - 3) * 4))
        # At some tiles the first cluster warms L2 with every slice's fragments.
        prefetchers = CLUSTER if self.l2_prefetch else 0
        if (tid < MMA_WARPS) & (bid < prefetchers):
            bulk_prefetch_l2(
                g_frag + Int64(tid) * Int64(self.steps_per_warp * 1536),
                self.steps_per_warp * 1536,
            )

        # Everything above reads only weights; the activations come from the
        # previous kernel.
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        self.run_tile(
            x,
            residual,
            post,
            comb,
            pre_lag,
            g_frag,
            norm_w,
            residual_out,
            layer_input,
            pre_out,
            post_out,
            comb_out,
            y_fp8,
            y_sf,
            y_shared_sf,
            sf_col_stride,
            shared_sf_block_m,
            rms_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            norm_eps,
            sbase,
            hslice,
            tid,
            rank,
            rows,
            t0,
        )
        # No CTA leaves while its peers may still read its barriers.
        cute.arch.cluster_wait()

    @cute.jit
    def stage_and_update(
        self,
        x,
        residual,
        post,
        comb,
        pre_lag,
        residual_out,
        sbase,
        hslice: Int64,
        tid,
        rank,
        t0: Int64,
        valid,
    ):
        """Arm tile barriers, stage trailing tokens, and update residual/li."""
        H = self.hidden
        S = self.slice
        PARTS = self.parts
        p0 = self.passes[0][1]
        staged = self.staged
        s_r = sbase + self.o_r
        s_x = sbase + self.o_x
        s_coef = sbase + self.o_coef
        bar_in = sbase + self.o_bar
        bar_x = bar_in + 8
        owned_here = (self.tile - rank + CLUSTER - 1) // CLUSTER

        if tid == 0:
            if cutlass.const_expr(staged > 0):
                mbar_expect_tx(
                    bar_in,
                    cutlass.max(valid - p0, 0) * ((MULT + 1) * S * 2 + 24 * 4),
                )
            mbar_expect_tx(
                bar_x, owned_here * CLUSTER * RECV * 4 + CLUSTER * self.li_words * 4
            )
        cute.arch.sync_threads()
        # Peers push into bar_x: every CTA's barriers must be initialized
        # before any peer passes cluster_wait() and starts pushing.
        cute.arch.cluster_arrive_relaxed()

        # ---- stage the tokens after the first elementwise pass: their pre /
        # post / comb rows and this CTA's slices of their residual and x rows
        if cutlass.const_expr(staged > 0):
            if (tid == THREADS - 1) & (valid > p0):
                n = valid - p0
                g0 = t0 + Int64(p0)
                bulk_g2s(
                    s_coef,
                    pre_lag.iterator.toint() + g0 * Int64(16),
                    n * 16,
                    bar_in,
                )
                bulk_g2s(
                    s_coef + staged * 16,
                    post.iterator.toint() + g0 * Int64(16),
                    n * 16,
                    bar_in,
                )
                bulk_g2s(
                    s_coef + staged * 32,
                    comb.iterator.toint() + g0 * Int64(64),
                    n * 64,
                    bar_in,
                )
            if tid < cutlass.max(valid - p0, 0) * (MULT + 1):
                bt = tid // (MULT + 1) + p0
                bj = tid % (MULT + 1)
                gtb = t0 + Int64(bt)
                if bj < MULT:
                    bulk_g2s(
                        s_r + bt * self.r_row + bj * S * 2,
                        residual.iterator.toint()
                        + ((gtb * Int64(MULT) + Int64(bj)) * Int64(H) + hslice)
                        * Int64(2),
                        S * 2,
                        bar_in,
                    )
                else:
                    bulk_g2s(
                        s_x + bt * self.x_row,
                        x.iterator.toint() + (gtb * Int64(H) + hslice) * Int64(2),
                        S * 2,
                        bar_in,
                    )

        # ---- elementwise passes: residual update, lagged collapse li, sums of
        # squares. Thread (t, part) of a pass handles chunk part (and part +
        # PARTS) of token t; the first pass loads straight to registers, later
        # ones read the staged rows. Thread sums go to slot `part` of
        # [2 PARTS][tile]; a two-chunk thread zeroes slot part + PARTS.
        for pi in cutlass.range_constexpr(len(self.passes)):
            first, count, per_thread = self.passes[pi]
            NP = 2 * PARTS // per_thread
            t = first + tid // NP
            part = tid % NP
            tc = cutlass.min(t, valid - 1)
            gt = t0 + Int64(tc)
            chunks = [part] if per_thread == 1 else [part, part + PARTS]
            rws = []
            xws = []
            if cutlass.const_expr(pi == 0):
                pre = ldg_v4_f32(pre_lag.iterator.toint() + gt * Int64(16))
                pw = ldg_v4_f32(post.iterator.toint() + gt * Int64(16))
                cm = [
                    ldg_v4_f32(comb.iterator.toint() + gt * Int64(64) + Int64(j * 16))
                    for j in range(MULT)
                ]
                g_row = residual.iterator.toint() + (
                    gt * Int64(MULT * H) + hslice
                ) * Int64(2)
                g_xrow = x.iterator.toint() + (gt * Int64(H) + hslice) * Int64(2)
                for c in chunks:
                    rws.append(
                        [
                            ldg_v4_u32(g_row + Int64(j * H * 2 + c * 16))
                            for j in range(MULT)
                        ]
                    )
                    xws.append(ldg_v4_u32(g_xrow + Int64(c * 16)))
            else:
                if cutlass.const_expr(pi == 1):
                    mbar_wait(bar_in, Int32(0))
                ci = cutlass.max(tc - p0, 0)
                pre = lds_v4_f32(s_coef + ci * 16)
                pw = lds_v4_f32(s_coef + staged * 16 + ci * 16)
                cm = [
                    lds_v4_f32(s_coef + staged * 32 + ci * 64 + j * 16)
                    for j in range(MULT)
                ]
                row = s_r + tc * self.r_row
                for c in chunks:
                    rws.append(
                        [lds_v4_u32(row + j * S * 2 + c * 16) for j in range(MULT)]
                    )
                    xws.append(lds_v4_u32(s_x + tc * self.x_row + c * 16))
                # every raw read of this pass's rows precedes the in-place writes
                cute.arch.sync_threads()
            if (t < valid) & (tid < count * NP):
                ssq_rc = (Float32(0.0), Float32(0.0))
                ssq_li = (Float32(0.0), Float32(0.0))
                for ci_ in cutlass.range_constexpr(len(chunks)):
                    c = chunks[ci_]
                    r_addr = (
                        s_r + t * self.r_row + (c // 4) * self.r_chunk + (c % 4) * 4
                    )
                    cur = residual_update(pw, cm, xws[ci_], rws[ci_])
                    for s in cutlass.range_constexpr(MULT):
                        stg_v4_u32(
                            residual_out.iterator.toint()
                            + (
                                (gt * Int64(MULT) + Int64(s)) * Int64(H)
                                + hslice
                                + Int64(c * 8)
                            )
                            * Int64(2),
                            cur[s],
                        )
                    # Word w of stream s lands in k16 block 2 * s + w // 2,
                    # fragment column half w % 2.
                    for s in cutlass.range_constexpr(MULT):
                        for w in cutlass.range_constexpr(4):
                            sts_u32(
                                r_addr + (2 * s + w // 2) * 32 + (w % 2) * 16, cur[s][w]
                            )
                    li, ssq_rc, ssq_li = lagged_collapse(cur, pre, ssq_rc, ssq_li)
                    sts_v4_u32(s_x + t * self.x_row + c * 16, li)
                slot = (part * self.tile + t) * 4
                sts_f32(sbase + self.o_prc + slot, ssq_rc[0] + ssq_rc[1])
                sts_f32(sbase + self.o_pli + slot, ssq_li[0] + ssq_li[1])
                if cutlass.const_expr(per_thread == 2):
                    slot = ((part + PARTS) * self.tile + t) * 4
                    sts_f32(sbase + self.o_prc + slot, Float32(0.0))
                    sts_f32(sbase + self.o_pli + slot, Float32(0.0))
        cute.arch.sync_threads()

    @cute.jit
    def mixer_gemm_and_partial(self, g_frag: Int64, sbase, tid):
        """Run the slice's BF16 mixer GEMM and reduce CTA-local partials."""
        PARTS = self.parts
        s_r = sbase + self.o_r
        warp = tid // 32
        lane = tid % 32
        g = lane // 4
        q = lane % 4
        # ldmatrix rows: lanes 0-7 / 8-15 / 16-23 / 24-31 = tokens 0-7 at k,
        # 0-7 at k + 8, 8-15 at k, 8-15 at k + 8
        mrow = (lane % 8) + (lane // 16) * 8
        mk = ((lane // 8) % 2) * 8
        if warp < MMA_WARPS:
            acc = [[[Float32(0.0)] * 4 for _ in range(self.n_tiles)] for _ in range(3)]
            spw = self.steps_per_warp
            g_w = g_frag + Int64(warp * spw * 1536 + lane * 16)
            # A fragments of the stacked [high; low] mixer rows, coalesced
            # 512-byte loads per m tile, issued PREFETCH steps ahead of mma
            pending = [
                [ldg_v4_u32(g_w + Int64(st * 1536 + m * 512), True) for m in range(3)]
                for st in range(min(PREFETCH, spw))
            ]
            for step in cutlass.range_constexpr(spw):
                kk = warp * spw + step
                a = [tuple(words) for words in pending[0]]
                pending = pending[1:]
                if cutlass.const_expr(step + PREFETCH < spw):
                    nxt = g_w + Int64((step + PREFETCH) * 1536)
                    pending.append(
                        [ldg_v4_u32(nxt + Int64(m * 512), True) for m in range(3)]
                    )
                b = []
                for pair in cutlass.range_constexpr((self.n_tiles + 1) // 2):
                    tok = cutlass.min(pair * 16 + mrow, self.tile - 1)
                    m4 = ldsm_x4(
                        s_r
                        + tok * self.r_row
                        + kk // 8 * self.r_chunk
                        + (kk % 8) * 32
                        + mk * 2
                    )
                    b.append((m4[0], m4[1]))
                    b.append((m4[2], m4[3]))
                for nt in cutlass.range_constexpr(self.n_tiles):
                    for mt in cutlass.range_constexpr(3):
                        acc[mt][nt] = list(mma_bf16(a[mt], b[nt], acc[mt][nt]))
            # Rows g / g + 8 of the three m tiles are high g, high g + 8 |
            # high g + 16, low g | low g + 8, low g + 16, so each thread holds
            # both parts of mixes g, g + 8 and g + 16. The partials overwrite
            # residual_cur once every warp is done reading it.
            cute.arch.barrier(barrier_id=1, number_of_threads=MMA_WARPS * 32)
            for nt in cutlass.range_constexpr(self.n_tiles):
                col = nt * 8 + 2 * q
                for mi in cutlass.range_constexpr(3):
                    hi_t, hi_r = ((0, 0), (0, 2), (1, 0))[mi]
                    lo_t, lo_r = ((1, 2), (2, 0), (2, 2))[mi]
                    sts_v2_f32(
                        s_r + ((warp * MIXES + mi * 8 + g) * self.cols + col) * 4,
                        acc[hi_t][nt][hi_r] + acc[lo_t][nt][lo_r],
                        acc[hi_t][nt][hi_r + 1] + acc[lo_t][nt][lo_r + 1],
                    )
        cute.arch.sync_threads()

        # ---- CTA partial per token: 24 mixes (warps in order), sums of
        # squares of residual_cur and li
        s_cta = sbase + self.o_cta
        s_cli = sbase + self.o_cli
        for k in cutlass.range_constexpr((self.tile * 26 + THREADS - 1) // THREADS):
            i = tid + k * THREADS
            if i < self.tile * MIXES:
                n = i // self.tile
                tt = i % self.tile
                parts = [
                    lds_f32(s_r + ((w * MIXES + n) * self.cols + tt) * 4)
                    for w in range(MMA_WARPS)
                ]
                v = Float32(0.0)
                for w in cutlass.range_constexpr(MMA_WARPS):
                    v = v + parts[w]
                sts_f32(s_cta + (tt * RECV + n) * 4, v)
            elif i < self.tile * 26:
                ii = i - self.tile * MIXES
                kind = ii // self.tile
                tt = ii % self.tile
                src = sbase + self.o_prc + kind * (self.o_pli - self.o_prc) + tt * 4
                parts = [lds_f32(src + j * self.tile * 4) for j in range(2 * PARTS)]
                v = Float32(0.0)
                for j in cutlass.range_constexpr(2 * PARTS):
                    v = v + parts[j]
                if kind == 0:
                    sts_f32(s_cta + (tt * RECV + MIXES) * 4, v)
                else:
                    sts_f32(s_cli + tt * 4, v)
        cute.arch.sync_threads()

    @cute.jit
    def exchange_and_reduce_totals(
        self,
        sbase,
        tid,
        rank,
        t0: Int64,
        shared_sf_block_m: Int32,
        norm_eps: Float32,
    ):
        """Exchange CTA partials via DSMEM and reduce totals in rank order."""
        H = self.hidden
        s_cta = sbase + self.o_cta
        s_cli = sbase + self.o_cli
        bar_x = sbase + self.o_bar + 8

        # Push token t's partial to its owner (rank t % 16, slot t // 16)
        # and the li sums to all peers.
        cute.arch.cluster_wait()
        quads = RECV // 4
        li_quads = self.li_words // 4
        if tid < self.tile * quads:
            tt = tid // quads
            j = tid % quads
            dst = (
                sbase
                + self.o_rmix
                + (((tt // CLUSTER) * CLUSTER + rank) * RECV + j * 4) * 4
            )
            st_async_v4(
                dst, lds_v4_u32(s_cta + (tt * RECV + j * 4) * 4), bar_x, tt % CLUSTER
            )
        elif tid < self.tile * quads + CLUSTER * li_quads:
            i = tid - self.tile * quads
            j = i % li_quads
            dst = sbase + self.o_rli + (rank * self.li_words + j * 4) * 4
            st_async_v4(dst, lds_v4_u32(s_cli + j * 16), bar_x, i // li_quads)
        mbar_wait(bar_x, Int32(0), scope="cluster")
        cute.arch.cluster_arrive_relaxed()
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        # Totals in rank order: li rstd of every token, the 24 mixes and
        # sum of squares of owned ones.
        s_tot = sbase + self.o_tot
        s_rstd = sbase + self.o_rstd
        if tid < self.tile:
            parts = [
                lds_f32(sbase + self.o_rli + (p * self.li_words + tid) * 4)
                for p in range(CLUSTER)
            ]
            v = Float32(0.0)
            for p in cutlass.range_constexpr(CLUSTER):
                v = v + parts[p]
            sts_f32(s_rstd + tid * 4, cute.math.rsqrt(v / Float32(H) + norm_eps))
            # Precompute UTCCP shared-expert scale row index once per token.
            if cutlass.const_expr(self.quantize_mode == "mega_moe"):
                gt_t = t0 + Int64(tid)
                bm64 = Int64(shared_sf_block_m)
                aligned_bm = (bm64 + Int64(127)) & Int64(-128)
                m_block = gt_t // bm64
                m_in_block = gt_t - m_block * bm64
                srow = (
                    m_block * aligned_bm
                    + (m_in_block & Int64(-128))
                    + ((m_in_block & Int64(31)) << Int64(2))
                    + ((m_in_block >> Int64(5)) & Int64(3))
                )
                sts_i64(sbase + self.o_srow + tid * 8, srow)
        item = tid - 32
        if (item >= 0) & (item < self.owned * 25):
            o = item // 25
            vi = item % 25
            parts = [
                lds_f32(sbase + self.o_rmix + ((o * CLUSTER + p) * RECV + vi) * 4)
                for p in range(CLUSTER)
            ]
            v = Float32(0.0)
            for p in cutlass.range_constexpr(CLUSTER):
                v = v + parts[p]
            sts_f32(s_tot + (o * RECV + vi) * 4, v)
        cute.arch.sync_threads()

    @cute.jit
    def run_tile(
        self,
        x,
        residual,
        post,
        comb,
        pre_lag,
        g_frag: Int64,
        norm_w,
        residual_out,
        layer_input,
        pre_out,
        post_out,
        comb_out,
        y_fp8,
        y_sf,
        y_shared_sf,
        sf_col_stride: Int64,
        shared_sf_block_m: Int32,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        norm_eps: Float32,
        sbase,
        hslice: Int64,
        tid,
        rank,
        rows: Int64,
        t0: Int64,
    ):
        """Process one token tile `[t0, t0 + valid)` on this 16-CTA cluster."""
        H = self.hidden
        valid = Int32(cutlass.min(Int64(self.tile), rows - t0))
        s_r = sbase + self.o_r
        s_x = sbase + self.o_x
        s_hcw = sbase + self.o_hcw
        s_tot = sbase + self.o_tot
        s_rstd = sbase + self.o_rstd
        lane = tid % 32

        self.stage_and_update(
            x,
            residual,
            post,
            comb,
            pre_lag,
            residual_out,
            sbase,
            hslice,
            tid,
            rank,
            t0,
            valid,
        )
        self.mixer_gemm_and_partial(g_frag, sbase, tid)
        self.exchange_and_reduce_totals(
            sbase, tid, rank, t0, shared_sf_block_m, norm_eps
        )

        if tid < 32:
            # 16 lanes per owned token
            self.coefficients(
                s_tot + (lane // 16) * RECV * 4,
                s_hcw,
                sbase + self.o_rows + (lane // 16) * 64,
                rank + (lane // 16) * CLUSTER,
                lane % 16,
                t0,
                valid,
                pre_out,
                post_out,
                comb_out,
                rms_eps,
                hc_eps,
                sinkhorn_eps,
                post_mult,
            )
        else:
            # layer_input = bf16(li * rstd * norm_w) for this CTA's slice, with
            # optional CTA-local group-32 FP8 quantization.
            for k in cutlass.range_constexpr(
                (self.tile * self.chunks + THREADS - 33) // (THREADS - 32)
            ):
                u = tid - 32 + k * (THREADS - 32)
                tt = u // self.chunks
                c = u % self.chunks
                if cutlass.const_expr(self.quantize_mode == "none"):
                    if tt < valid:
                        out = self.layer_input_words(s_x, s_rstd, norm_w, hslice, tt, c)
                        stg_v4_u32(
                            layer_input.iterator.toint()
                            + ((t0 + Int64(tt)) * Int64(H) + hslice + Int64(c * 8))
                            * Int64(2),
                            out,
                        )
                else:
                    tc = cutlass.min(tt, valid - 1)
                    out = self.layer_input_words(s_x, s_rstd, norm_w, hslice, tc, c)
                    self.store_quantized_chunk(
                        out,
                        sbase,
                        s_r,
                        layer_input,
                        y_fp8,
                        y_sf,
                        y_shared_sf,
                        sf_col_stride,
                        hslice,
                        rank,
                        t0,
                        tt,
                        valid,
                        c,
                    )
        if cutlass.const_expr(self.quantize_mode != "none" and self.coalesce_sf):
            cute.arch.sync_threads()
            self.store_coalesced_scales(
                sbase, s_r, y_sf, y_shared_sf, sf_col_stride, rank, t0, valid, tid
            )

    @cute.jit
    def store_quantized_chunk(
        self,
        out,
        sbase,
        s_r,
        layer_input,
        y_fp8,
        y_sf,
        y_shared_sf,
        sf_col_stride: Int64,
        hslice: Int64,
        rank,
        t0: Int64,
        tt,
        valid,
        c,
    ):
        """Quantize an 8-wide BF16 chunk to group-32 E4M3/UE8M0 and store."""
        H = self.hidden
        vals = []
        amax = Float32(0.0)
        for p in cutlass.range_constexpr(4):
            lo = bf16x2_lo(out[p])
            hi = bf16x2_hi(out[p])
            vals.append(lo)
            vals.append(hi)
            amax = cute.arch.fmax(amax, fabs_f32(lo))
            amax = cute.arch.fmax(amax, fabs_f32(hi))
        # Four consecutive lanes own the 32 elements of one group.
        amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, 1))
        amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, 2))
        raw = cute.arch.fmax(amax, Float32(1.0e-4)) * Float32(1.0 / 448.0)
        bits = f32_bits(raw)
        exp = Int32(((bits + Uint32(0x007FFFFF)) >> Uint32(23)) & Uint32(0xFF))
        exp = cutlass.min(cutlass.max(exp, Int32(1)), Int32(254))
        inv_e = Int32(254) - exp
        inv_bits = (
            Uint32(inv_e) << Uint32(23) if inv_e > Int32(0) else Uint32(0x00400000)
        )
        inv_scale = bits_to_f32(inv_bits)
        fp8_0 = pack_fp8_x4(
            vals[0] * inv_scale,
            vals[1] * inv_scale,
            vals[2] * inv_scale,
            vals[3] * inv_scale,
        )
        fp8_1 = pack_fp8_x4(
            vals[4] * inv_scale,
            vals[5] * inv_scale,
            vals[6] * inv_scale,
            vals[7] * inv_scale,
        )
        if tt < valid:
            gt = t0 + Int64(tt)
            if cutlass.const_expr(self.store_y_bf16):
                stg_v4_u32(
                    layer_input.iterator.toint()
                    + (gt * Int64(H) + hslice + Int64(c * 8)) * Int64(2),
                    out,
                )
            stg_v2_u32(
                y_fp8.iterator.toint() + gt * Int64(H) + hslice + Int64(c * 8),
                fp8_0,
                fp8_1,
            )
            if (c % 4) == 0:
                if cutlass.const_expr(self.coalesce_sf):
                    # Stage scale bytes into dead s_r; odd ranks offset by 2
                    # bytes when groups_per_cta % 4 == 2 so u32/u16 words align.
                    byte_pad = (
                        (rank & 1) * 2
                        if cutlass.const_expr((self.groups_per_cta % 4) == 2)
                        else 0
                    )
                    sts_u8(
                        s_r + tt * self.sf_stride_bytes + byte_pad + (c // 4),
                        Uint32(exp),
                    )
                else:
                    global_grp = rank * self.groups_per_cta + (c // 4)
                    k_word = Int64(global_grp // 4)
                    byte_in_word = Int64(global_grp % 4)
                    if cutlass.const_expr(self.quantize_mode == "packed"):
                        stg_u8(
                            y_sf.iterator.toint()
                            + (k_word * sf_col_stride + gt) * Int64(4)
                            + byte_in_word,
                            Uint32(exp),
                        )
                    else:
                        stg_u8(
                            y_sf.iterator.toint()
                            + (gt * Int64(H // 128) + k_word) * Int64(4)
                            + byte_in_word,
                            Uint32(exp),
                        )
                        shared_row = lds_i64(sbase + self.o_srow + tt * 8)
                        stg_u8(
                            y_shared_sf.iterator.toint()
                            + (k_word * sf_col_stride + shared_row) * Int64(4)
                            + byte_in_word,
                            Uint32(exp),
                        )

    @cute.jit
    def store_coalesced_scales(
        self,
        sbase,
        s_r,
        y_sf,
        y_shared_sf,
        sf_col_stride: Int64,
        rank,
        t0: Int64,
        valid,
        tid,
    ):
        """Write staged UE8M0 scales using coalesced u32 and u16 stores."""
        H = self.hidden
        total_slots = self.sf_slots * self.tile
        for k in cutlass.range_constexpr((total_slots + THREADS - 1) // THREADS):
            idx = tid + k * THREADS
            if idx < total_slots:
                slot = idx // self.tile
                tt = idx % self.tile
                if tt < valid:
                    gt = t0 + Int64(tt)
                    base_word = (rank * self.groups_per_cta) // 4
                    k_word = Int64(base_word + slot)
                    row_sf = s_r + tt * self.sf_stride_bytes
                    if cutlass.const_expr((self.groups_per_cta % 4) == 0):
                        w32 = lds_u32(row_sf + slot * 4)
                        self._write_scale_u32(
                            sbase,
                            y_sf,
                            y_shared_sf,
                            sf_col_stride,
                            H,
                            k_word,
                            gt,
                            tt,
                            w32,
                        )
                    else:
                        # groups_per_cta % 4 == 2 (e.g., 10 groups for H=5120):
                        # even ranks own trailing u16 (+0), odd ranks own
                        # leading u16 (+2) of the shared int32 word.
                        if (rank & 1) == 0:
                            if slot < self.sf_slots - 1:
                                w32 = lds_u32(row_sf + slot * 4)
                                self._write_scale_u32(
                                    sbase,
                                    y_sf,
                                    y_shared_sf,
                                    sf_col_stride,
                                    H,
                                    k_word,
                                    gt,
                                    tt,
                                    w32,
                                )
                            else:
                                h16 = lds_u16(row_sf + slot * 4)
                                self._write_scale_u16(
                                    sbase,
                                    y_sf,
                                    y_shared_sf,
                                    sf_col_stride,
                                    H,
                                    k_word,
                                    gt,
                                    tt,
                                    Int64(0),
                                    h16,
                                )
                        elif slot == 0:
                            h16 = lds_u16(row_sf + 2)
                            self._write_scale_u16(
                                sbase,
                                y_sf,
                                y_shared_sf,
                                sf_col_stride,
                                H,
                                k_word,
                                gt,
                                tt,
                                Int64(2),
                                h16,
                            )
                        else:
                            w32 = lds_u32(row_sf + slot * 4)
                            self._write_scale_u32(
                                sbase,
                                y_sf,
                                y_shared_sf,
                                sf_col_stride,
                                H,
                                k_word,
                                gt,
                                tt,
                                w32,
                            )

    @cute.jit
    def _write_scale_u32(
        self,
        sbase,
        y_sf,
        y_shared_sf,
        sf_col_stride: Int64,
        H: int,
        k_word,
        gt,
        tt,
        w32,
    ):
        if cutlass.const_expr(self.quantize_mode == "packed"):
            stg_u32(
                y_sf.iterator.toint() + (k_word * sf_col_stride + gt) * Int64(4), w32
            )
        else:
            stg_u32(
                y_sf.iterator.toint() + (gt * Int64(H // 128) + k_word) * Int64(4), w32
            )
            srow = lds_i64(sbase + self.o_srow + tt * 8)
            stg_u32(
                y_shared_sf.iterator.toint()
                + (k_word * sf_col_stride + srow) * Int64(4),
                w32,
            )

    @cute.jit
    def _write_scale_u16(
        self,
        sbase,
        y_sf,
        y_shared_sf,
        sf_col_stride: Int64,
        H: int,
        k_word,
        gt,
        tt,
        byte_off: Int64,
        h16,
    ):
        if cutlass.const_expr(self.quantize_mode == "packed"):
            stg_u16(
                y_sf.iterator.toint()
                + (k_word * sf_col_stride + gt) * Int64(4)
                + byte_off,
                h16,
            )
        else:
            stg_u16(
                y_sf.iterator.toint()
                + (gt * Int64(H // 128) + k_word) * Int64(4)
                + byte_off,
                h16,
            )
            srow = lds_i64(sbase + self.o_srow + tt * 8)
            stg_u16(
                y_shared_sf.iterator.toint()
                + (k_word * sf_col_stride + srow) * Int64(4)
                + byte_off,
                h16,
            )

    @cute.jit
    def layer_input_words(self, s_x, s_rstd, norm_w, hslice, tt, c):
        """Return BF16 pairs of `li * rstd * norm_w` for chunk `c` of `tt`."""
        li = lds_v4_u32(s_x + tt * self.x_row + c * 16)
        nw = ldg_v4_u32(norm_w.iterator.toint() + (hslice + Int64(c * 8)) * Int64(2))
        rstd = lds_f32(s_rstd + tt * 4)
        out = []
        for p in cutlass.range_constexpr(4):
            lo = (bf16x2_lo(li[p]) * rstd) * bf16x2_lo(nw[p])
            hi = (bf16x2_hi(li[p]) * rstd) * bf16x2_hi(nw[p])
            out.append(Uint32(cvt_f16x2_f32(lo, hi, cutlass.BFloat16)))
        return out

    @cute.jit
    def coefficients(
        self,
        tot,
        s_hcw,
        s_rows,
        tt,
        r,
        t0,
        valid,
        pre_out,
        post_out,
        comb_out,
        rms_eps: Float32,
        hc_eps: Float32,
        eps: Float32,
        post_mult: Float32,
    ):
        """Compute pre, post, and Sinkhorn comb in `mhc_fused_hc`'s order.

        Lane `r` of the token's 16: 0-3 pre, 4-7 post, 8-11 the softmax of comb row
        `r - 8`; lane 12 then runs the Sinkhorn iterations on the four rows.
        """
        rstd = cute.math.rsqrt(
            lds_f32(tot + MIXES * 4) / Float32(MULT * self.hidden) + rms_eps
        )
        gt = t0 + Int64(tt)
        if r < 2 * MULT:
            v = cute.math.fma(
                lds_f32(tot + r * 4) * rstd,
                lds_f32(s_hcw + (r // MULT) * 4),
                lds_f32(s_hcw + (3 + r) * 4),
            )
            if r < MULT:
                if tt < valid:
                    stg_f32(
                        pre_out.iterator.toint()
                        + (gt * Int64(MULT) + Int64(r)) * Int64(4),
                        sigmoid(v) + hc_eps,
                    )
            elif tt < valid:
                stg_f32(
                    post_out.iterator.toint()
                    + (gt * Int64(MULT) + Int64(r - MULT)) * Int64(4),
                    sigmoid(v) * post_mult,
                )
        elif r < 3 * MULT:
            i = r - 2 * MULT
            s2 = lds_f32(s_hcw + 2 * 4)
            row = [
                cute.math.fma(
                    lds_f32(tot + (8 + 4 * i + k) * 4) * rstd,
                    s2,
                    lds_f32(s_hcw + (11 + 4 * i + k) * 4),
                )
                for k in range(MULT)
            ]
            row_max = cute.arch.fmax(
                cute.arch.fmax(row[0], row[1]), cute.arch.fmax(row[2], row[3])
            )
            row = [cute.math.exp(v - row_max) for v in row]
            inv = rcp(row[0] + row[1] + row[2] + row[3])
            row = [cute.math.fma(v, inv, eps) for v in row]
            for k in cutlass.range_constexpr(MULT):
                sts_f32(s_rows + (4 * i + k) * 4, row[k])
        cute.arch.sync_warp()
        if r == 3 * MULT:
            out = self.sinkhorn(
                [lds_f32(s_rows + k * 4) for k in range(MULT * MULT)], eps
            )
            if tt < valid:
                for i in cutlass.range_constexpr(MULT):
                    stg_v4_u32(
                        comb_out.iterator.toint()
                        + (gt * Int64(16) + Int64(i * 4)) * Int64(4),
                        [f32_bits(v) for v in out[4 * i : 4 * i + 4]],
                    )

    @cute.jit
    def sinkhorn(self, c, eps: Float32):
        """Run Sinkhorn normalization on the 4x4 combine matrix.

        Applies one column normalization followed by `sinkhorn_iters - 1`
        alternating row and column normalizations.
        """
        return self.continue_sinkhorn(self.col_normalize(c, eps), eps)

    @cute.jit
    def continue_sinkhorn(self, c, eps: Float32):
        """Complete the row and column steps after the first column normalization."""
        c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15 = c
        for _ in cutlass.range(self.sinkhorn_iters - 1, unroll=1):
            cc = [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15]
            rr = []
            for i in cutlass.range_constexpr(MULT):
                rinv = rcp(
                    cc[4 * i] + cc[4 * i + 1] + cc[4 * i + 2] + cc[4 * i + 3] + eps
                )
                rr.extend([cc[4 * i + k] * rinv for k in range(MULT)])
            c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15 = (
                self.col_normalize(rr, eps)
            )
        return [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15]

    @staticmethod
    def col_normalize(c, eps):
        """Column sums (r0 + r1) + (r2 + r3), `mhc_fused_hc`'s shuffle order."""
        out = list(c)
        for k in range(MULT):
            inv = rcp((c[k] + c[4 + k]) + (c[8 + k] + c[12 + k]) + eps)
            for i in range(MULT):
                out[4 * i + k] = c[4 * i + k] * inv
        return out


class MhcBoundaryPackedKernel(MhcBoundaryKernel):
    """MhcBoundaryKernel with fused group-32 FP8 and packed MN-major scales."""

    @cute.jit
    def __call__(
        self,
        x,
        residual,
        post,
        comb,
        pre_lag,
        weight,
        scale,
        base,
        norm_w,
        residual_out,
        layer_input,
        pre_out,
        post_out,
        comb_out,
        y_fp8,
        y_sf,
        sf_col_stride: Int64,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        norm_eps: Float32,
        stream,
    ):
        tiles = Int32(
            (Int64(residual.shape[0]) + Int64(self.tile - 1)) // Int64(self.tile)
        )
        self.kernel(
            x,
            residual,
            post,
            comb,
            pre_lag,
            weight,
            scale,
            base,
            norm_w,
            residual_out,
            layer_input,
            pre_out,
            post_out,
            comb_out,
            y_fp8,
            y_sf,
            y_sf,
            sf_col_stride,
            Int32(1),
            rms_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            norm_eps,
        ).launch(
            grid=[tiles * CLUSTER, 1, 1],
            block=[THREADS, 1, 1],
            cluster=[CLUSTER, 1, 1],
            stream=stream,
            use_pdl=self.enable_pdl,
            min_blocks_per_mp=CTAS_PER_SM,
            preferred_smem_carveout=100,
        )


class MhcBoundaryMegaMoeKernel(MhcBoundaryKernel):
    """MhcBoundaryKernel with direct MegaMoE FP8 and routed/shared scales."""

    @cute.jit
    def __call__(
        self,
        x,
        residual,
        post,
        comb,
        pre_lag,
        weight,
        scale,
        base,
        norm_w,
        residual_out,
        layer_input,
        pre_out,
        post_out,
        comb_out,
        y_fp8,
        y_routed_sf,
        y_shared_sf,
        sf_col_stride: Int64,
        shared_sf_block_m: Int32,
        rms_eps: Float32,
        hc_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        norm_eps: Float32,
        stream,
    ):
        tiles = Int32(
            (Int64(residual.shape[0]) + Int64(self.tile - 1)) // Int64(self.tile)
        )
        self.kernel(
            x,
            residual,
            post,
            comb,
            pre_lag,
            weight,
            scale,
            base,
            norm_w,
            residual_out,
            layer_input,
            pre_out,
            post_out,
            comb_out,
            y_fp8,
            y_routed_sf,
            y_shared_sf,
            sf_col_stride,
            shared_sf_block_m,
            rms_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            norm_eps,
        ).launch(
            grid=[tiles * CLUSTER, 1, 1],
            block=[THREADS, 1, 1],
            cluster=[CLUSTER, 1, 1],
            stream=stream,
            use_pdl=self.enable_pdl,
            min_blocks_per_mp=CTAS_PER_SM,
            preferred_smem_carveout=100,
        )


class MhcSinkhornContinuationKernel(MhcBoundaryKernel):
    """Finish the packed boundary's combination matrix in place alongside the FFN."""

    def __init__(self, sinkhorn_iters: int):
        self.sinkhorn_iters = sinkhorn_iters

    @cute.jit
    def __call__(self, comb, eps: Float32, stream):
        self.finish(comb, eps).launch(
            grid=[cute.ceil_div(comb.shape[0], SINKHORN_THREADS), 1, 1],
            block=[SINKHORN_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def finish(self, comb, eps: Float32):
        row = cute.arch.block_idx()[0] * SINKHORN_THREADS + cute.arch.thread_idx()[0]
        if row < comb.shape[0]:
            start = comb.iterator.toint() + Int64(row) * Int64(64)
            values = []
            for i in cutlass.range_constexpr(MULT):
                values.extend(ldg_v4_f32(start + Int64(i * 16)))
            result = self.continue_sinkhorn(values, eps)
            for i in cutlass.range_constexpr(MULT):
                stg_v4_u32(
                    start + Int64(i * 16),
                    [f32_bits(x) for x in result[4 * i : 4 * i + 4]],
                )


def boundary_weight_shape(hidden: int) -> tuple[int, int, int, int, int]:
    """Shape of `prepare_boundary_weight`'s int32 fragments for `hidden`."""
    return (CLUSTER, MULT * (hidden // CLUSTER) // 16, 3, 32, 4)


def prepare_boundary_weight(fn: torch.Tensor) -> torch.Tensor:
    """`fn [24, 4 * hidden]` -> int32 mma A fragments `[16 slices, k16 steps, 3 m16
    tiles, 32 lanes, 4]`.

    The weight is rounded to TF32 (nearest, ties away, as the TF32 tensor-core path) and
    split into BF16 high and low parts whose sum is exact; the 4 words of (m tile, lane)
    are the lane's A fragment of that m16 tile of the stacked `[high; low]` rows, so a
    warp loads one m tile of one k16 step as 512 contiguous bytes. k16 step
    `8 c + kb` of a slice is chunk `c` (hidden `[32 c, 32 c + 32)`), stream `kb
    // 2`; fragment columns `2q, 2q + 1` and `2q + 8, 2q + 9` hold hidden `8 q + 4
    (kb % 2) + {0, 1}` and `+ {2, 3}` of the chunk.
    """
    hidden = fn.shape[1] // MULT
    S = hidden // CLUSTER
    bits = fn.contiguous().view(torch.int32)
    rounded = ((bits + 0x1000) & -0x2000).view(torch.float32)
    hi = rounded.to(torch.bfloat16)
    lo = (rounded - hi.float()).to(torch.bfloat16)
    pairs = torch.cat([hi, lo]).view(torch.int32)
    dev = fn.device
    rank = torch.arange(CLUSTER, device=dev).view(-1, 1, 1, 1)
    kk = torch.arange(MULT * S // 16, device=dev).view(1, -1, 1, 1)
    lane = torch.arange(32, device=dev).view(1, 1, -1, 1)
    g, q = lane // 4, lane % 4
    c, kb = kk // 8, kk % 8
    base = (kb // 2) * hidden + rank * S + c * 32 + q * 8 + (kb % 2) * 4
    rows = torch.tensor([0, 8, 0, 8, 16, 24, 16, 24, 32, 40, 32, 40], device=dev).view(
        1, 1, 1, -1
    )
    upper = torch.tensor([0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2], device=dev).view(
        1, 1, 1, -1
    )
    frags = pairs[rows + g, (base + upper) // 2]
    return frags.view(CLUSTER, MULT * S // 16, 32, 3, 4).transpose(2, 3).contiguous()


def boundary_tile(tokens: int) -> int:
    """Return the per-cluster token tile height for `tokens` rows.

    Spreads single-wave batches (`tokens <= SINGLE_WAVE_ROWS`) across the
    resident clusters and caps larger multi-wave batches at `TILE`.

    Args:
        tokens: Positive token count.

    Returns:
        Tile height in `[1, TILE]`.
    """
    return min((tokens + CLUSTERS - 1) // CLUSTERS, TILE)


def _mat(dtype, *shape, align: int = 16):
    return cute.runtime.make_fake_compact_tensor(
        dtype,
        shape,
        stride_order=tuple(reversed(range(len(shape)))),
        assumed_align=align,
    )


def _mn_major_sf(tokens, hidden: int):
    return cute.runtime.make_fake_tensor(
        Int32,
        (tokens, hidden // 128),
        stride=(1, cute.sym_int64()),
        assumed_align=4,
    )


def compile_mhc_sinkhorn(sinkhorn_iters: int) -> Callable:
    """Compile the in-place continuation for a dynamic number of 4x4 matrices.

    Args:
        sinkhorn_iters: Total iterations, including the boundary's first column step.

    Returns:
        Compiled callable taking a contiguous FP32 [rows, 16] tensor and epsilon.
    """
    return cute.compile(
        MhcSinkhornContinuationKernel(sinkhorn_iters),
        _mat(Float32, cute.sym_int(), MULT * MULT),
        Float32(0.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def compile_mhc_boundary(
    hidden: int,
    sinkhorn_iters: int,
    tile: int,
    enable_pdl: bool,
    *,
    quantize_mode: str,
    store_y_bf16: bool,
) -> Callable:
    """Compile a CuTe DSL mHC boundary specialization with dynamic row count.

    Args:
        hidden: Hidden dimension (e.g., 5120).
        sinkhorn_iters: Positive number of Sinkhorn iterations.
        tile: Cluster token tile height in `[1, TILE]`. Multi-wave batches
            launch `ceil(rows / tile)` clusters of `TILE` rows.
        enable_pdl: Whether to emit Programmatic Dependent Launch guards.
        quantize_mode: Epilogue quantization mode: `"none"`, `"packed"`, or
            `"mega_moe"`.
        store_y_bf16: Whether to store the BF16 normalized layer input.

    Returns:
        Compiled TVM-FFI callable taking runtime tensors and scalars.
    """
    tokens = cute.sym_int()
    bf16 = cutlass.BFloat16
    common_args = (
        _mat(bf16, tokens, hidden),
        _mat(bf16, tokens, MULT, hidden),
        _mat(Float32, tokens, MULT),
        _mat(Float32, tokens, MULT * MULT),
        _mat(Float32, tokens, MULT),
        _mat(Int32, *boundary_weight_shape(hidden)),
        _mat(Float32, 3),
        _mat(Float32, MIXES),
        _mat(bf16, hidden),
        _mat(bf16, tokens, MULT, hidden),
        _mat(bf16, tokens, hidden),
        _mat(Float32, tokens, MULT),
        _mat(Float32, tokens, MULT),
        _mat(Float32, tokens, MULT * MULT),
    )
    scalars = (
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
    )
    fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    options = "--opt-level 2 --enable-tvm-ffi"
    if quantize_mode == "none":
        kernel_cls = MhcBoundaryKernel
        extra_args: tuple = ()
    elif quantize_mode == "packed":
        kernel_cls = MhcBoundaryPackedKernel
        extra_args = (
            _mat(Uint8, tokens, hidden),
            _mn_major_sf(tokens, hidden),
            Int64(0),
        )
    elif quantize_mode == "mega_moe":
        kernel_cls = MhcBoundaryMegaMoeKernel
        extra_args = (
            _mat(Uint8, tokens, hidden),
            _mat(Int32, tokens, hidden // 128, align=4),
            _mn_major_sf(tokens, hidden),
            Int64(0),
            Int32(1),
        )
    else:
        raise ValueError(f"Unsupported quantize_mode: {quantize_mode!r}")
    return cute.compile(
        kernel_cls(
            hidden,
            sinkhorn_iters,
            tile,
            enable_pdl,
            quantize_mode=quantize_mode,
            store_y_bf16=store_y_bf16,
        ),
        *common_args,
        *extra_args,
        *scalars,
        fake_stream,
        options=options,
    )
