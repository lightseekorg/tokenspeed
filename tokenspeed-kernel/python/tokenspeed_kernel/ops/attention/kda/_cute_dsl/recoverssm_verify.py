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

"""RecoverSSM KDA verify in CuTe DSL, one CTA per (value tile, request, head).

Contract: inputs, outputs and records match ``kda_recoverssm_verify``, and the
checkpoint is read only.

Chunked form. For one request and head, let S0 be the [V, K] state: the live
page's dense base advanced over the request's accepted records. G_t is the
cumulative gate (one value per key), k_t and q_t the raw keys and queries,
rk_t = rsqrt(|k_t|^2 + 1e-6) and rq_t = rsqrt(|q_t|^2 + 1e-6) / sqrt(K). Then

    P     = S0 @ [k_0 e^G_0, ..., k_{W-1} e^G_{W-1} | q_0 e^G_0, ...]
    a_tj  = rk_t rk_j sum_k k_t k_j e^(G_t - G_j)      for j < t
    b_tj  = rq_t rk_j sum_k q_t k_j e^(G_t - G_j)      for j <= t
    c_t   = beta_t (v_t - rk_t P[:, t] - sum_{j<t} a_tj c_j)
    out_t = rq_t P[:, W + t] + sum_{j<=t} b_tj c_j

where c_t is the correction record and out_t the verify output.

A CTA of 128 threads bulk-copies the window's token rows and its [rows, K]
base tile into shared memory, forms the gates and the decayed columns (one
thread per key), forms the pair sums, multiplies the tile by the columns on
CUDA cores with K split over eight lanes, finalizes a_tj and b_tj, and solves
the window for c_t and out_t (one thread per value channel). The base copy is
in flight while the columns and pair sums form.

Accepted records. Records p < L map S to S * decay_p + u_p k_p^T, so

    S0 = base * Dc + sum_p u_p w_p^T,  Dc = decay_0 ... decay_{L-1},
    w_p = k_p * decay_{p+1} ... decay_{L-1}

and S0 @ M = (base * Dc) @ M + sum_p u_p (w_p . M). With records, the CTA
writes the rows w_p past the tile's product rows and multiplies them by M in a
pass of their own while the base copy lands, scales the base rows by Dc, and
after the product each value channel adds its sum_p u_p (w_p . M). S0 is
never formed, so a record costs a row of that pass rather than a pass over the
tile; the rounding differs from the fold's record-by-record replay within FP32
error. Without records none of this runs.

Pair sums. With a bounded gate and spec_query_len * |lower_bound| <=
FACTORED_DECAY, e^-G stays a normal FP32 number, so extra tile rows
k_j e^-G_j and q_j e^-G_j ride along in the tile product and yield the pair
sums and norms. Otherwise each pair adds up the gates between j and t.

Numerical limits. Products use raw keys and queries, so |k| e^48 and
|state| |k| K must stay below 3e38 (model activations are far below that), and
e^G is formed before the checkpoint product, so a checkpoint decayed past e^-87
contributes zero (an absolute error below |state| x 1.2e-38).
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import cutlass
import torch
from cuda.bindings.driver import CUstream
from cutlass import BFloat16, Float16, Float32, Int32, Int64, const_expr, cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental.cuda import tensor_map as tmap
from quack.compile_utils import make_fake_tensor
from tokenspeed_kernel.platform import current_platform

__all__ = ["FACTORED_DECAY", "recoverssm_verify", "recoverssm_verify_supported"]

THREADS = 128
LOG2E = 1.4426950408889634
# Largest window decay for which the factored rows' e^-G is a normal FP32 number.
FACTORED_DECAY = 48.0
# Gates are clamped here so sums stay finite; e^-1e30 is already exactly zero.
GATE_FLOOR = -1e30
# The phase-2 product splits K over this many lanes of a warp.
KEY_SPLITS = 8
# Blackwell TMEM columns a whole-head CTA claims: 128 BF16 key channels
# packed two to a 32-bit column.
TMEM_COLUMNS = 64
_DTYPES = {
    torch.bfloat16: BFloat16,
    torch.float16: Float16,
    torch.float32: Float32,
    torch.int32: Int32,
    torch.int64: Int64,
}


from tokenspeed_kernel.ops.attention.kda._cute_dsl.retained import (
    applied_length,
    fake_retained_arguments,
    retained_arguments,
    retained_count,
    retained_row,
)


def _asm(ret, args, text, constraints, side_effects, loc, ip):
    return llvm.inline_asm(
        ret,
        [arg.ir_value(loc=loc, ip=ip) for arg in args],
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _unpack(value, count, loc, ip):
    return [
        Float32(llvm.extractvalue(T.f32(), value, [i], loc=loc, ip=ip))
        for i in range(count)
    ]


@dsl_user_op
def _lds_f32x2(byte_addr: Int32, *, loc=None, ip=None):
    """Two FP32 values from an 8-byte aligned shared-memory address."""
    value = _asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        [Int32(byte_addr)],
        "ld.shared.v2.f32 {$0,$1}, [$2];",
        "=f,=f,r",
        True,
        loc,
        ip,
    )
    return _unpack(value, 2, loc, ip)


@dsl_user_op
def _lds_f32x4(byte_addr: Int32, *, loc=None, ip=None):
    """Four FP32 values from a 16-byte aligned shared-memory address."""
    value = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int32(byte_addr)],
        "ld.shared.v4.f32 {$0,$1,$2,$3}, [$4];",
        "=f,=f,=f,=f,r",
        True,
        loc,
        ip,
    )
    return _unpack(value, 4, loc, ip)


@dsl_user_op
def _ldg_bf16x4(byte_addr: Int64, *, loc=None, ip=None):
    """Four BF16 values from an 8-byte aligned global address, as FP32."""
    value = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(byte_addr)],
        "{ .reg .b32 a, b; ld.global.v2.b32 {a, b}, [$4]; "
        "shl.b32 $0, a, 16; and.b32 $1, a, 0xffff0000; "
        "shl.b32 $2, b, 16; and.b32 $3, b, 0xffff0000; }",
        "=f,=f,=f,=f,l",
        True,
        loc,
        ip,
    )
    return _unpack(value, 4, loc, ip)


@dsl_user_op
def _ldg_b32x2(byte_addr: Int64, *, loc=None, ip=None):
    """Two 32-bit words from an 8-byte aligned global address, left packed."""
    value = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [Int64(byte_addr)],
        "ld.global.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        True,
        loc,
        ip,
    )
    return [
        Int32(llvm.extractvalue(T.i32(), value, [i], loc=loc, ip=ip)) for i in range(2)
    ]


@dsl_user_op
def _unpack_bf16x4(words, *, loc=None, ip=None):
    """The four BF16 values of two packed words, as FP32."""
    value = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int32(words[0]), Int32(words[1])],
        "shl.b32 $0, $4, 16; and.b32 $1, $4, 0xffff0000; "
        "shl.b32 $2, $5, 16; and.b32 $3, $5, 0xffff0000;",
        "=f,=f,=f,=f,r,r",
        False,
        loc,
        ip,
    )
    return [
        Float32(llvm.extractvalue(T.f32(), value, [i], loc=loc, ip=ip))
        for i in range(4)
    ]


@dsl_user_op
def _lds_bf16x4(byte_addr: Int32, *, loc=None, ip=None):
    """Four BF16 values from an 8-byte aligned shared-memory address, as FP32."""
    value = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int32(byte_addr)],
        "{ .reg .b32 a, b; ld.shared.v2.b32 {a, b}, [$4]; shl.b32 $0, a, 16; "
        "and.b32 $1, a, 0xffff0000; shl.b32 $2, b, 16; and.b32 $3, b, 0xffff0000; }",
        "=f,=f,=f,=f,r",
        True,
        loc,
        ip,
    )
    return _unpack(value, 4, loc, ip)


@dsl_user_op
def _sts_f32x4(byte_addr: Int32, values, *, loc=None, ip=None):
    """Store four FP32 values to a 16-byte aligned shared-memory address."""
    _asm(
        None,
        [Int32(byte_addr)] + [Float32(x) for x in values],
        "st.shared.v4.f32 [$0], {$1,$2,$3,$4};",
        "r,f,f,f,f,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _ldg_b32x4(byte_addr: Int64, *, loc=None, ip=None):
    """16-byte global load as four 32-bit words."""
    value = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(byte_addr)],
        "ld.global.v4.b32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,l",
        True,
        loc,
        ip,
    )
    return [
        Int32(llvm.extractvalue(T.i32(), value, [i], loc=loc, ip=ip)) for i in range(4)
    ]


@dsl_user_op
def _sts_b32x4(byte_addr: Int32, words, *, loc=None, ip=None):
    """Store four 32-bit words to a 16-byte aligned shared-memory address."""
    _asm(
        None,
        [Int32(byte_addr)] + [Int32(w) for w in words],
        "st.shared.v4.b32 [$0], {$1,$2,$3,$4};",
        "r,r,r,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _lds_b32x4(byte_addr: Int32, *, loc=None, ip=None):
    """Load four 32-bit words from a 16-byte aligned shared-memory address."""
    value = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int32(byte_addr)],
        "ld.shared.v4.b32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,r",
        True,
        loc,
        ip,
    )
    return [
        Int32(llvm.extractvalue(T.i32(), value, [i], loc=loc, ip=ip)) for i in range(4)
    ]


@dsl_user_op
def _shfl_idx_f32(value: Float32, src_lane: Int32, *, loc=None, ip=None) -> Float32:
    """Indexed warp shuffle of an FP32 value across all 32 lanes."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(value), Int32(src_lane)],
            "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
            "=f,f,r",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _tmem_alloc(smem_addr: Int32, *, loc=None, ip=None):
    """Allocate the CTA's Blackwell TMEM columns (CTA group 1).

    ``tcgen05.alloc`` writes the allocated TMEM address to ``smem_addr``.
    """
    _asm(
        None,
        [Int32(smem_addr)],
        f"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], {TMEM_COLUMNS};",
        "r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _tmem_relinquish_alloc_permit(*, loc=None, ip=None):
    """Release the CTA's Blackwell TMEM allocation permit."""
    _asm(
        None,
        [],
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;",
        "~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _tmem_dealloc(tmem_addr: Int32, *, loc=None, ip=None):
    """Deallocate the CTA's Blackwell TMEM columns (CTA group 1)."""
    _asm(
        None,
        [Int32(tmem_addr)],
        f"tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, {TMEM_COLUMNS};",
        "r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _tmem_fence_before_sync(*, loc=None, ip=None):
    _asm(None, [], "tcgen05.fence::before_thread_sync;", "~{memory}", True, loc, ip)


@dsl_user_op
def _tmem_fence_after_sync(*, loc=None, ip=None):
    _asm(None, [], "tcgen05.fence::after_thread_sync;", "~{memory}", True, loc, ip)


@dsl_user_op
def _tmem_st_x4(tmem_addr: Int32, words, *, loc=None, ip=None):
    """Store 4 32-bit words per lane to TMEM (32x32b.x4)."""
    _asm(
        None,
        [Int32(tmem_addr)] + [Int32(w) for w in words],
        "tcgen05.st.sync.aligned.32x32b.x4.b32 [$0], {$1,$2,$3,$4};",
        "r,r,r,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _tmem_wait_st(*, loc=None, ip=None):
    _asm(None, [], "tcgen05.wait::st.sync.aligned;", "~{memory}", True, loc, ip)


@dsl_user_op
def _tmem_ld_x8_b32(tmem_addr: Int32, *, loc=None, ip=None):
    """Load 8 32-bit words per lane from TMEM (32x32b.x8)."""
    value = _asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int32(tmem_addr)],
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,r",
        True,
        loc,
        ip,
    )
    return [
        Int32(llvm.extractvalue(T.i32(), value, [i], loc=loc, ip=ip)) for i in range(8)
    ]


@dsl_user_op
def _tmem_ld_x8_f32(tmem_addr: Int32, *, loc=None, ip=None):
    """Load 8 FP32 columns per lane from TMEM (32x32b.x8)."""
    value = _asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [Int32(tmem_addr)],
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
        "=f,=f,=f,=f,=f,=f,=f,=f,r",
        True,
        loc,
        ip,
    )
    return [
        Float32(llvm.extractvalue(T.f32(), value, [i], loc=loc, ip=ip))
        for i in range(8)
    ]


@dsl_user_op
def _tmem_ld_x16_f32(tmem_addr: Int32, *, loc=None, ip=None):
    """Load 16 FP32 columns per lane from TMEM (32x32b.x16)."""
    regs = ",".join(f"${i}" for i in range(16))
    value = _asm(
        llvm.StructType.get_literal([T.f32()] * 16),
        [Int32(tmem_addr)],
        f"tcgen05.ld.sync.aligned.32x32b.x16.b32 {{{regs}}}, [$16];",
        ",".join(["=f"] * 16 + ["r"]),
        True,
        loc,
        ip,
    )
    return [
        Float32(llvm.extractvalue(T.f32(), value, [i], loc=loc, ip=ip))
        for i in range(16)
    ]


@dsl_user_op
def _tmem_ld_x32_f32(tmem_addr: Int32, *, loc=None, ip=None):
    """Load 32 FP32 columns per lane from TMEM (32x32b.x32)."""
    regs = ",".join(f"${i}" for i in range(32))
    value = _asm(
        llvm.StructType.get_literal([T.f32()] * 32),
        [Int32(tmem_addr)],
        f"tcgen05.ld.sync.aligned.32x32b.x32.b32 {{{regs}}}, [$32];",
        ",".join(["=f"] * 32 + ["r"]),
        True,
        loc,
        ip,
    )
    return [
        Float32(llvm.extractvalue(T.f32(), value, [i], loc=loc, ip=ip))
        for i in range(32)
    ]


@dsl_user_op
def _tcgen05_mma_k32_bf16(
    tmem_d: Int32,
    a_desc: Int64,
    b_desc: Int64,
    idesc: Int32,
    accumulate: Int32,
    commit_bar: Int32,
    do_commit: Int32,
    *,
    loc=None,
    ip=None,
):
    """Issue two K16 BF16 tcgen05.mma steps for a 64B-swizzled K=32 tile."""
    _asm(
        None,
        [
            Int32(tmem_d),
            Int64(a_desc),
            Int64(b_desc),
            Int32(idesc),
            Int32(accumulate),
            Int32(commit_bar),
            Int32(do_commit),
        ],
        "{ .reg .pred e, p0, pt, pc; .reg .b64 a1, b1; "
        "elect.sync _|e, 0xffffffff; "
        "setp.eq.b32 pt, 0, 0; "
        "setp.ne.b32 p0, $4, 0; "
        "setp.ne.b32 pc, $6, 0; and.pred pc, pc, e; "
        "add.s64 a1, $1, 2; add.s64 b1, $2, 2; "
        "@e tcgen05.mma.cta_group::1.kind::f16 [$0], $1, $2, $3, p0; "
        "@e tcgen05.mma.cta_group::1.kind::f16 [$0], a1, b1, $3, pt; "
        "@pc tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$5]; }",
        "r,l,l,r,r,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _tcgen05_mma_k64_bf16(
    tmem_d: Int32,
    a_desc: Int64,
    b_desc: Int64,
    idesc: Int32,
    accumulate: Int32,
    commit_bar: Int32,
    do_commit: Int32,
    *,
    loc=None,
    ip=None,
):
    """Issue four K16 BF16 tcgen05.mma steps for a 128B-swizzled K=64 tile."""
    _asm(
        None,
        [
            Int32(tmem_d),
            Int64(a_desc),
            Int64(b_desc),
            Int32(idesc),
            Int32(accumulate),
            Int32(commit_bar),
            Int32(do_commit),
        ],
        "{ .reg .pred e, p0, pt, pc; .reg .b64 a1, a2, a3, b1, b2, b3; "
        "elect.sync _|e, 0xffffffff; "
        "setp.eq.b32 pt, 0, 0; "
        "setp.ne.b32 p0, $4, 0; "
        "setp.ne.b32 pc, $6, 0; and.pred pc, pc, e; "
        "add.s64 a1, $1, 2; add.s64 a2, $1, 4; add.s64 a3, $1, 6; "
        "add.s64 b1, $2, 2; add.s64 b2, $2, 4; add.s64 b3, $2, 6; "
        "@e tcgen05.mma.cta_group::1.kind::f16 [$0], $1, $2, $3, p0; "
        "@e tcgen05.mma.cta_group::1.kind::f16 [$0], a1, b1, $3, pt; "
        "@e tcgen05.mma.cta_group::1.kind::f16 [$0], a2, b2, $3, pt; "
        "@e tcgen05.mma.cta_group::1.kind::f16 [$0], a3, b3, $3, pt; "
        "@pc tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$5]; }",
        "r,l,l,r,r,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _store_shared_bf16x2_3term_pair(
    is_even: Int32,
    addr0: Int32,
    addr1: Int32,
    addr2: Int32,
    val: Float32,
    *,
    loc=None,
    ip=None,
):
    """Split FP32 val = m0 + m1 + m2, pair (lane 2i, 2i+1) via xor-1 shuffle,
    and store three bank-conflict-free 32-bit bf16x2 words from even lanes."""
    _asm(
        None,
        [
            Int32(is_even),
            Int32(addr0),
            Int32(addr1),
            Int32(addr2),
            Float32(val),
        ],
        "{ .reg .pred p; .reg .b16 b0, b1, b2; .reg .f32 f0, r1, f1, r2, o0, o1, o2; "
        ".reg .b32 p0, p1, p2; "
        "setp.ne.b32 p, $0, 0; "
        "cvt.rn.bf16.f32 b0, $4; cvt.f32.bf16 f0, b0; sub.f32 r1, $4, f0; "
        "cvt.rn.bf16.f32 b1, r1; cvt.f32.bf16 f1, b1; sub.f32 r2, r1, f1; "
        "cvt.rn.bf16.f32 b2, r2; cvt.f32.bf16 r2, b2; "
        "shfl.sync.bfly.b32 o0, f0, 1, 0x1f, 0xffffffff; "
        "shfl.sync.bfly.b32 o1, f1, 1, 0x1f, 0xffffffff; "
        "shfl.sync.bfly.b32 o2, r2, 1, 0x1f, 0xffffffff; "
        "cvt.rn.bf16x2.f32 p0, o0, f0; "
        "cvt.rn.bf16x2.f32 p1, o1, f1; "
        "cvt.rn.bf16x2.f32 p2, o2, r2; "
        "@p st.shared.b32 [$1], p0; "
        "@p st.shared.b32 [$2], p1; "
        "@p st.shared.b32 [$3], p2; }",
        "r,r,r,r,f,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _store_shared_b32_zero_if(cond: Int32, addr: Int32, *, loc=None, ip=None):
    """Predicated 32-bit zero store to SMEM."""
    _asm(
        None,
        [Int32(cond), Int32(addr)],
        "{ .reg .pred p; setp.ne.b32 p, $0, 0; @p st.shared.b32 [$1], 0; }",
        "r,r,~{memory}",
        True,
        loc,
        ip,
    )


def _smem_desc_s64b(smem_byte_addr: Int32) -> Int64:
    """64-bit Blackwell tcgen05.mma SMEM descriptor for K-major SWIZZLE_64B."""
    return ((Int64(smem_byte_addr) & Int64(0x3FFFF)) >> Int64(4)) | Int64(
        (1 << 16) | (32 << 32) | (1 << 46) | (4 << 61)
    )


def _smem_desc_s128b(smem_byte_addr: Int32) -> Int64:
    """64-bit Blackwell tcgen05.mma SMEM descriptor for K-major SWIZZLE_128B."""
    return ((Int64(smem_byte_addr) & Int64(0x3FFFF)) >> Int64(4)) | Int64(
        (1 << 16) | (64 << 32) | (1 << 46) | (2 << 61)
    )


@dsl_user_op
def _tmem_wait_ld(*, loc=None, ip=None):
    _asm(None, [], "tcgen05.wait::ld.sync.aligned;", "~{memory}", True, loc, ip)


@dsl_user_op
def _bulk_load(
    dst_byte_addr: Int32,
    src_byte_addr: Int64,
    size: int,
    barrier_byte_addr: Int32,
    *,
    loc=None,
    ip=None,
):
    """Copy global memory to shared memory, completing bytes on an mbarrier."""
    _asm(
        None,
        [
            Int32(dst_byte_addr),
            Int64(src_byte_addr),
            Int32(size),
            Int32(barrier_byte_addr),
        ],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[$0], [$1], $2, [$3];",
        "r,l,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _tma_load_3d(
    smem_addr: Int32,
    desc_ptr: Int64,
    mbar_addr: Int32,
    c0: Int32,
    c1: Int32,
    c2: Int32,
    *,
    loc=None,
    ip=None,
):
    """3D TMA tiled load into shared memory (normal L2 caching for reused weights)."""
    _asm(
        None,
        [
            Int32(smem_addr),
            Int64(desc_ptr),
            Int32(c0),
            Int32(c1),
            Int32(c2),
            Int32(mbar_addr),
        ],
        "cp.async.bulk.tensor.3d.shared::cta.global.tile."
        "mbarrier::complete_tx::bytes [$0], [$1, {$2, $3, $4}], [$5];",
        "r,l,r,r,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _tma_load_4d_evict_first(
    smem_addr: Int32,
    desc_ptr: Int64,
    mbar_addr: Int32,
    c0: Int32,
    c1: Int32,
    c2: Int32,
    c3: Int32,
    *,
    loc=None,
    ip=None,
):
    """4D TMA tiled load into shared memory with L2 evict-first hint."""
    _asm(
        None,
        [
            Int32(smem_addr),
            Int64(desc_ptr),
            Int32(c0),
            Int32(c1),
            Int32(c2),
            Int32(c3),
            Int32(mbar_addr),
        ],
        "{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "cp.async.bulk.tensor.4d.shared::cta.global.tile."
        "mbarrier::complete_tx::bytes.L2::cache_hint "
        "[$0], [$1, {$2, $3, $4, $5}], [$6], pol; }",
        "r,l,r,r,r,r,r,~{memory}",
        True,
        loc,
        ip,
    )


def _tma_s0_supported(checkpoint_state: torch.Tensor) -> bool:
    """Whether checkpoint_state meets Blackwell 4D TMA 16B alignment and stride bounds."""
    if checkpoint_state.dtype != torch.bfloat16:
        return False
    s0, s1, s2, s3 = checkpoint_state.stride()
    return (
        s3 == 1
        and s2 == 128
        and ((s0 | s1) & 7) == 0
        and (checkpoint_state.data_ptr() & 15) == 0
        and 0 < checkpoint_state.shape[0] < (1 << 31)
        and s0 < (1 << 39)
        and s1 < (1 << 39)
    )


def _make_s0_tmap(state: cute.Tensor):
    """Build a 4D 128B-swizzled TMA descriptor for [pages, heads, 128, 128] BF16 state."""
    return tmap.create_tensor_map_tiled(
        global_address=state.iterator.toint(),
        dtype=BFloat16,
        global_dims=(128, 128, Int32(state.shape[1]), Int32(state.shape[0])),
        global_strides=(
            Int64(128 * 2 // 16),
            Int64(state.stride[1]) * 2 // 16,
            Int64(state.stride[0]) * 2 // 16,
        ),
        box_dims=(64, 128, 1, 1),
        swizzle=tmap.TensorMapSwizzle.s128b,
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )


def _tma_s0_f32_supported(checkpoint_state: torch.Tensor) -> bool:
    """Whether checkpoint_state meets Blackwell 4D TMA 16B alignment and stride bounds."""
    if checkpoint_state.dtype != torch.float32 or checkpoint_state.ndim != 4:
        return False
    s0, s1, s2, s3 = checkpoint_state.stride()
    return (
        s3 == 1
        and s2 == 128
        and ((s0 | s1) & 3) == 0
        and (checkpoint_state.data_ptr() & 15) == 0
        and 0 < checkpoint_state.shape[0] < (1 << 31)
        and s0 < (1 << 38)
        and s1 < (1 << 38)
    )


def _make_s0_f32_tmap(state: cute.Tensor):
    """Build a 4D 128B-swizzled TMA descriptor for [pages, heads, 128, 128] FP32 state."""
    return tmap.create_tensor_map_tiled(
        global_address=state.iterator.toint(),
        dtype=Float32,
        global_dims=(128, 128, Int32(state.shape[1]), Int32(state.shape[0])),
        global_strides=(
            Int64(128 * 4 // 16),
            Int64(state.stride[1]) * 4 // 16,
            Int64(state.stride[0]) * 4 // 16,
        ),
        box_dims=(32, 128, 1, 1),
        swizzle=tmap.TensorMapSwizzle.s128b,
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )


@dsl_user_op
def _prefetch_l2_line(byte_addr: Int64, *, loc=None, ip=None):
    """Prefetch the 128-byte line holding a global address into L2."""
    _asm(None, [Int64(byte_addr)], "prefetch.global.L2 [$0];", "l", True, loc, ip)


@dsl_user_op
def _ldg_f32_if(present: Int32, byte_addr: Int64, *, loc=None, ip=None) -> Float32:
    """An FP32 global load when present, else zero; a predicate keeps it branch-free."""
    return Float32(
        _asm(
            T.f32(),
            [Int32(present), Int64(byte_addr)],
            "{ .reg .pred p; setp.ne.b32 p, $1, 0; mov.b32 $0, 0; "
            "@p ld.global.f32 $0, [$2]; }",
            "=f,r,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _store_if(
    live: Int32, byte_addr: Int64, value: Float32, bf16: bool, *, loc=None, ip=None
):
    """Store to global memory when live; a predicate keeps the code branch-free."""
    if bf16:
        text = (
            "{ .reg .pred p; .reg .b16 x; setp.ne.b32 p, $0, 0; "
            "cvt.rn.bf16.f32 x, $2; @p st.global.b16 [$1], x; }"
        )
    else:
        text = "{ .reg .pred p; setp.ne.b32 p, $0, 0; @p st.global.f32 [$1], $2; }"
    _asm(
        None,
        [Int32(live), Int64(byte_addr), Float32(value)],
        text,
        "r,l,f",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _rsqrt(x: Float32, *, loc=None, ip=None) -> Float32:
    """Triton's rsqrt: rsqrt.approx.ftz."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(x)],
            "rsqrt.approx.ftz.f32 $0, $1;",
            "=f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _div(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Triton's FP32 division: div.full."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(a), Float32(b)],
            "div.full.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc,
            ip,
        )
    )


@cute.jit
def _exp(x: Float32) -> Float32:
    return cute.math.exp2(x * LOG2E, fastmath=True)


def _load(ptr, offset):
    return cute.make_tensor(ptr + offset, cute.make_layout((1,)))[0]


def _times(values, factors):
    """Four FP32 values times four factors, element by element."""
    low = cute.arch.mul_packed_f32x2((values[0], values[1]), (factors[0], factors[1]))
    high = cute.arch.mul_packed_f32x2((values[2], values[3]), (factors[2], factors[3]))
    return [*low, *high]


def _round_up(x: int, multiple: int) -> int:
    return (x + multiple - 1) // multiple * multiple


class _SumsTable:
    """Word offsets of the per-CTA FP32 table of norms, pair sums and coefficients."""

    def __init__(self, window: int) -> None:
        square = window * window
        # Raw sums: |k_t|^2, |q_t|^2, [t][j] key and query-key pair sums.
        self.key_norm = 0
        self.query_norm = window
        self.key_pairs = 2 * window
        self.query_key_pairs = self.key_pairs + square
        # Finalized: rk_t, rq_t, a_tj and b_tj as [t][j], and beta_t.
        self.key_scale = self.query_key_pairs + square
        self.query_scale = self.key_scale + window
        self.correction_coeffs = self.query_scale + window
        self.output_coeffs = self.correction_coeffs + square
        self.beta = self.output_coeffs + square
        self.words = _round_up(self.beta + window, 4)


class _Shared(NamedTuple):
    """Shared-memory buffers of one CTA and the byte addresses PTX helpers take."""

    tile: cute.Tensor
    tile_addr: Int32
    columns: cute.Tensor
    columns_addr: Int32
    sums: cute.Tensor
    tokens: cute.Tensor
    tokens_addr: Int32
    gate_steps: cute.Tensor | None
    norm: cute.Tensor | None
    history: cute.Tensor | None
    history_addr: Int32 | None
    records: cute.Tensor | None
    tmem: cute.Tensor | None
    tmem_addr: Int32 | None
    s0: cute.Tensor | None
    s0_addr: Int32 | None
    s0_barriers: object | None
    fb_barriers: object | None
    token_barrier: object
    state_barrier: object
    weight_barrier: object
    norm_barrier: object
    records_barrier: object | None
    # Subclasses with ``tensor_product``: the MMAs' mbarriers.
    mma_barriers: object | None = None


class RecoverSsmVerify:
    """Verify kernel for one head shape, window, value tile and gate form.

    Shared memory per CTA:
      tile: the [tile_rows, K] FP32 tile: the base rows (scaled by the
        records' total decay), then (factored) the extra rows k_j e^-G_j and
        q_j e^-G_j, followed by [history_rows, K] rows, one per accepted
        record (``_store_history_rows``); after the product it is reused for
        the [KEY_SPLITS, tile_rows, partial_row_stride] FP32 partial products.
      columns: M, the [K, padded_columns] decayed keys then queries, stored in
        the order the product loads them (see ``_column_offset``).
      sums: norms, pair sums and coefficients (see ``_SumsTable``).
      tokens: BF16 rows q, k, gate as [W, K] each, then this tile's v as [W, VT].
      gate_steps: (pairwise only) each token's FP32 gate as [W, K].
      norm: (subclasses that set ``norm_words``) FP32 output-norm sums.
      history: the history rows' products w_p . M as [history_rows,
        padded_columns], then the records' total decay of each key channel.
      records: (subclasses that set ``copy_records``) the accepted records'
        keys and decays as [history_rows, K] each, then this tile's U as
        [history_rows, VT], bulk-copied from global memory.
    """

    def __init__(
        self,
        key_dim: int,
        value_dim: int,
        window: int,
        value_tile_rows: int,
        capacity: int,
        bounded_gate: bool,
        factored: bool,
        *,
        state_is_f32: bool,
        state_aligned_16b: bool,
    ) -> None:
        # The value channels' history sums split the CTA into THREADS / VT
        # groups of threads; history block b lands in key split b's partial.
        assert THREADS % value_tile_rows == 0 and THREADS // value_tile_rows <= 4
        assert KEY_SPLITS >= 4
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.window = window
        self.value_tile_rows = value_tile_rows
        self.capacity = capacity
        self.bounded_gate = bounded_gate
        self.factored = factored
        # Datacenter Blackwell (sm_100/sm_103/sm_107) whole-head tiles offload S_0
        # into 64 32-bit TMEM columns (128 BF16 key channels, two to a
        # column) and compute V-row = tidx projections without
        # SMEM partials. An FP32 state needs two tcgen05.ld per key split
        # where BF16 needs one, so its TMEM reads cost twice as much and the
        # projection loses what the staging saves (a batch-64 TP8 layer ran
        # 5-12% slower at every window); those keep the shared-memory path.
        self.use_tmem = (
            not state_is_f32
            and value_tile_rows == THREADS
            and key_dim == 128
            and value_dim == 128
            and current_platform().arch_version.major == 10
        )
        # 16B-aligned BF16 whole-head states (window >= 4) stream S_0 asynchronously
        # via 4D TMA into tcgen05.mma (SS mode, 3-term BF16 residual M' = M_0 + M_1 + M_2);
        # small windows (W < 4) and odd-stride states keep the low-overhead TMEM path.
        self.use_tma_s0 = self.use_tmem and state_aligned_16b and window >= 4
        self.mma_n = _round_up(6 * window, 8) if self.use_tma_s0 else 0
        # 4 K-tiles of [mma_n rows x 32 BF16] = 4 * mma_n * 64 bytes = 64 * mma_n FP32 words.
        self.mma_b_words = 64 * self.mma_n if self.use_tma_s0 else 0
        self.padded_columns = _round_up(2 * window, 4)
        self.column_vectors = self.padded_columns // 4
        # Words of M per key (a ``tensor_product`` subclass keeps its MMAs' B operands there).
        self.column_words = self.padded_columns
        # tile_times_columns works on multiples of 16 rows, so the factored
        # rows round up to one; the TMEM path does not use it and keeps only
        # the 2 * window active rows.
        # On the TMA+MMA path, factored norms & pair sums use 0 extra_rows:
        # diagonal items read shared.tokens directly (Warp 0), while off-diagonal
        # items store only W-1 rows of k_j * e^{-G_j} in the unused tail of
        # history_rows (Warps 1..3), saving 5 KiB SMEM (6 CTAs/SM) and doing
        # only W*(W+2) reductions total instead of 4x that.
        self.tma_in_reg_factored = self.use_tma_s0 and factored
        self.extra_rows = (
            0
            if self.tma_in_reg_factored
            else (
                (2 * window if self.use_tmem else _round_up(2 * window, 16))
                if factored
                else 0
            )
        )
        self.tile_rows = value_tile_rows + self.extra_rows
        self.rows_per_thread = self.tile_rows // 16
        # One row per accepted record after the product's rows, multiplied in
        # a pass of its own only when there are records. The retained prepare
        # leaves at most capacity - window records, so the window's own
        # records fit behind them.
        self.history_row = self.extra_rows if self.use_tmem else self.tile_rows
        self.history_rows = _round_up(max(capacity - window, 0), 16)
        # _store_history_rows writes blocks of history_rows // 4 rows; place
        # kg_row strictly past every block that can ever be written for count <= capacity - window.
        hist_block = self.history_rows // 4
        self.used_history_rows = (
            _round_up(max(capacity - window, 0), hist_block) if hist_block > 0 else 0
        )
        self.kg_rows = (window - 1) if self.tma_in_reg_factored else 0
        self.kg_row = self.used_history_rows if self.tma_in_reg_factored else 0
        self.use_tma_gate = False
        # A 128-row tile starts its record loads (its key channel's keys and
        # decays, its value channel's u) with the CTA, so they fly during the
        # token and base copies; at two CTAs per SM it has registers to spare
        # (a batch-64 layer with records runs 6-10% faster on GB300). Smaller
        # tiles load keys and decays in phase 1: started with the CTA, they
        # raised a 32-row tile from 96 to 128 registers and slowed it without
        # records.
        self.early_history_loads = (
            self.history_rows > 0 and value_tile_rows == THREADS and not self.use_tmem
        )
        # Smaller tiles load their u values after phase 1, so the loads fly
        # through the history pass and the base rows' product, when the u
        # and product registers number at most 64; otherwise they load where
        # they are used. Held through a 64-row tile's product at T 8 (80
        # product registers), they slowed a GB300 layer 2-5%; at batch 1 they
        # save 0.1-0.6 us a layer with records.
        self.preload_history_us = (
            self.history_rows > 0
            and not self.early_history_loads
            and not self.use_tmem
            and self.rows_per_thread * self.padded_columns + self._history_u_count()
            <= 64
        )
        # Those tiles also multiply their history rows by M in the base rows'
        # product, beside them, instead of a pass of their own (0.3-0.6 us of a
        # batch-1 layer with records on GB300: the pass's every chunk waited on
        # its loads).
        self.merge_history_pass = self.preload_history_us
        # Those tiles also store the window's records after phase 2, which
        # then neither waits for their decays' exps nor for the key scales'
        # extra barrier (2% of a T 4 batch-1 round on GB300); larger tiles
        # store them on the way, as holding the gate steps to the end slowed
        # T 8 rounds at batch 4-64 by 2-7%. The threads past the value tile
        # store them while the others solve, from the gate steps the tile's
        # threads leave in M's place once the product has read it.
        self.defer_window_records = self.preload_history_us
        # Subclasses may bulk-copy the records' keys, decays and the tile's U
        # into shared memory (``copy_records``); word offsets of the three
        # [history_rows, ...] parts of that region and its size.
        self.copy_records = False
        # Subclasses may multiply the base rows on tensor cores (``tensor_product``).
        self.tensor_product = False
        self.record_keys = 0
        self.record_decays = 0
        self.record_us = 0
        self.record_words = 0
        assert not self.defer_window_records or (
            value_tile_rows < THREADS
            and key_dim * self.padded_columns >= value_tile_rows * window
        )
        # A 32-row tile of a window of at most 2 (4 columns of M) unrolls the
        # product's key chunks in pairs, so one chunk's shared loads fly
        # during the other's FMAs; at T 4 (8 columns) the pairs slowed a
        # batch-1 round 2% on GB300.
        self.product_unroll = (
            2 if value_tile_rows == 32 and self.padded_columns == 4 else 1
        )
        # The +4 words shift consecutive rows and splits across shared-memory banks.
        self.partial_row_stride = self.padded_columns + 4
        self.partial_split_stride = self.tile_rows * self.partial_row_stride + 4
        # Full 32 KiB S_0 lands in prologue; extra_rows + history_rows finish
        # before Pack B, so B aliases them at tile_addr (1024B aligned).
        self.tile_only_words = max(
            (self.extra_rows + self.history_rows) * key_dim,
            (self.kg_row + self.kg_rows) * key_dim,
            self.mma_b_words,
        )
        if self.use_tma_s0:
            # 16 KiB S_0 uses 1x 16 KiB SWIZZLE_128B (K=0..63 in prologue,
            # K=64..127 overlapped in Phase 2); tile holds history_rows/B + M.
            self.tile_words = self.tile_only_words + key_dim * self.padded_columns
        elif self.use_tmem:
            # 16 KiB (4 KiB/warp) XOR-swizzled GMEM->TMEM staging aliases the
            # combined post-load tile (extra_rows + history_rows) and columns M.
            self.tile_words = max(
                4096, self.tile_only_words + key_dim * self.padded_columns
            )
        else:
            self.tile_words = max(
                (self.tile_rows + self.history_rows) * key_dim,
                KEY_SPLITS * self.partial_split_stride,
            )
        # D[p, c] = w_p . M[:, c], then each key channel's total decay.
        self.history_decay = self.history_rows * self.padded_columns
        self.history_words = (
            self.history_decay + key_dim if self.history_rows > 0 else 0
        )
        self.sums = _SumsTable(window)
        self.token_q = 0
        self.token_k = window * key_dim
        self.token_gate = 2 * window * key_dim
        self.token_v = 3 * window * key_dim
        self.token_elems = window * (3 * key_dim + value_tile_rows)
        self.gate_step_words = 0 if factored else window * key_dim
        self.norm_words = 0
        # 512 bytes cover alignment padding between regions and the mbarriers.
        columns_bytes = 0 if self.use_tmem else 4 * key_dim * self.padded_columns
        s0_bytes = 16384 if self.use_tma_s0 else 0
        slack_bytes = 256 if self.use_tma_s0 else 512
        self.smem_bytes = (
            4 * self.tile_words
            + columns_bytes
            + 4 * self.gate_step_words
            + 4 * self.sums.words
            + 4 * self.history_words
            + 2 * self.token_elems
            + s0_bytes
            + (16 if self.use_tmem else 0)
            + slack_bytes
        )

    # Shared-memory index maps, each used by both the producer and the consumer.

    def _column_offset(self, chunk, within, split, column):
        """Element offset of M[32 * chunk + 4 * split + within, column].

        A lane of key split ``split`` loads columns 4c..4c+3 of one key with a
        single 16-byte load, and the eight splits of a chunk share one
        128-byte group, so a warp's load is one wavefront. The splits are
        rotated within that group by ``within``, which a load holds constant:
        the producer instead writes M with one key channel per thread, so each
        phase of a 128-bit store holds the four ``within`` of two splits, and
        unrotated those four share a bank (4x the store wavefronts on GB300).
        """
        return (
            ((chunk * 4 + within) * self.column_vectors + column // 4) * 32
            + ((split + 2 * within) % KEY_SPLITS) * 4
            + column % 4
        )

    def _partial_offset(self, split, row, column):
        """Element offset of the partial product of tile row ``row`` over key split ``split``."""
        return (
            split * self.partial_split_stride + row * self.partial_row_stride + column
        )

    def _tile_row(self, warp, row_group, iteration):
        """Tile row that a lane of ``row_group`` in ``warp`` handles in ``iteration``."""
        return warp * (self.tile_rows // 4) + row_group + 4 * iteration

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        gate: cute.Tensor,
        beta: cute.Tensor,
        a_log: cute.Tensor,
        dt_bias: cute.Tensor,
        retained: tuple,
        correction: cute.Tensor,
        out: cute.Tensor,
        query_start_loc: cute.Tensor,
        state_indices: cute.Tensor,
        lower_bound: Float32,
        stream: CUstream,
    ):
        args = (
            q.iterator,
            k.iterator,
            v.iterator,
            gate.iterator,
            beta.iterator,
            a_log.iterator,
            dt_bias.iterator,
            retained,
            correction.iterator,
            out.iterator,
            query_start_loc.iterator,
            state_indices.iterator,
            lower_bound,
            q.stride[0],
            k.stride[0],
            v.stride[0],
            gate.stride[0],
            beta.stride[0],
            out.stride[0],
            correction.stride[0],
            correction.stride[1],
            correction.stride[2],
        )
        grid = [
            self.value_dim // self.value_tile_rows,
            state_indices.shape[0],
            q.shape[1],
        ]
        if const_expr(self.use_tma_s0):
            s0_tmap = _make_s0_tmap(retained[0])
            self.kernel_tma(s0_tmap, *args).launch(
                grid=grid,
                block=[THREADS, 1, 1],
                smem=self.smem_bytes,
                stream=stream,
            )
        else:
            self.kernel(*args).launch(
                grid=grid,
                block=[THREADS, 1, 1],
                smem=self.smem_bytes,
                stream=stream,
            )

    @cute.kernel
    def kernel_tma(
        self,
        s0_tmap: cutlass.GridConstant[tmap.TensorMap],
        q,
        k,
        v,
        gate,
        beta,
        a_log,
        dt_bias,
        retained: tuple,
        correction,
        out,
        query_start_loc,
        state_indices,
        lower_bound: Float32,
        q_token_stride: Int64,
        k_token_stride: Int64,
        v_token_stride: Int64,
        gate_token_stride: Int64,
        beta_token_stride: Int64,
        out_token_stride: Int64,
        correction_slot_stride: Int64,
        correction_head_stride: Int64,
        correction_position_stride: Int64,
    ):
        self._kernel_body(
            s0_tmap,
            q,
            k,
            v,
            gate,
            beta,
            a_log,
            dt_bias,
            retained,
            correction,
            out,
            query_start_loc,
            state_indices,
            lower_bound,
            q_token_stride,
            k_token_stride,
            v_token_stride,
            gate_token_stride,
            beta_token_stride,
            out_token_stride,
            correction_slot_stride,
            correction_head_stride,
            correction_position_stride,
        )

    @cute.kernel
    def kernel(
        self,
        q,
        k,
        v,
        gate,
        beta,
        a_log,
        dt_bias,
        retained: tuple,
        correction,
        out,
        query_start_loc,
        state_indices,
        lower_bound: Float32,
        q_token_stride: Int64,
        k_token_stride: Int64,
        v_token_stride: Int64,
        gate_token_stride: Int64,
        beta_token_stride: Int64,
        out_token_stride: Int64,
        correction_slot_stride: Int64,
        correction_head_stride: Int64,
        correction_position_stride: Int64,
    ):
        self._kernel_body(
            None,
            q,
            k,
            v,
            gate,
            beta,
            a_log,
            dt_bias,
            retained,
            correction,
            out,
            query_start_loc,
            state_indices,
            lower_bound,
            q_token_stride,
            k_token_stride,
            v_token_stride,
            gate_token_stride,
            beta_token_stride,
            out_token_stride,
            correction_slot_stride,
            correction_head_stride,
            correction_position_stride,
        )

    @cute.jit
    def _kernel_body(
        self,
        s0_tmap,
        q,
        k,
        v,
        gate,
        beta,
        a_log,
        dt_bias,
        retained: tuple,
        correction,
        out,
        query_start_loc,
        state_indices,
        lower_bound: Float32,
        q_token_stride: Int64,
        k_token_stride: Int64,
        v_token_stride: Int64,
        gate_token_stride: Int64,
        beta_token_stride: Int64,
        out_token_stride: Int64,
        correction_slot_stride: Int64,
        correction_head_stride: Int64,
        correction_position_stride: Int64,
    ):
        K = self.key_dim
        W = self.window
        VT = self.value_tile_rows
        tidx, _, _ = cute.arch.thread_idx()
        value_tile, request, head = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        shared = self._allocate_shared()
        tmem_base = Int32(0)
        tmem_warp = Int32(0)
        if const_expr(self.use_tmem):
            if warp == 0:
                _tmem_alloc(shared.tmem_addr)
                _tmem_relinquish_alloc_permit()
            cute.arch.barrier()
            tmem_base = shared.tmem[0]
            tmem_warp = tmem_base + Int32(warp * (32 << 16))

        token_start = Int64(_load(query_start_loc, request))
        valid_tokens = Int32(Int64(_load(query_start_loc, request + 1)) - token_start)
        page = Int64(_load(state_indices, request))
        value_start = value_tile * VT

        live_page, slot = retained_row(retained, request)
        if (
            (page <= 0)
            | (page >= retained[0].shape[0])
            | (live_page <= 0)
            | (live_page >= retained[0].shape[0])
            | (slot < 0)
            | (slot >= retained[1].shape[0])
            | (valid_tokens <= 0)
        ):
            # Padding requests (a nonpositive page or one past the checkpoint
            # pool): zero outputs for their tokens, no records.
            if tidx < VT:
                for t in cutlass.range_constexpr(W):
                    row = out + (
                        (token_start + t) * out_token_stride
                        + head * self.value_dim
                        + value_start
                        + tidx
                    )
                    _store_if(Int32(t < valid_tokens), row.toint(), Float32(0.0), True)
        else:
            # Loaded once, early: phase 1 branches on it. Bounded by
            # ``applied_length`` only once every warp uses it, after the copies.
            count = retained_count(retained, slot)
            if const_expr(self.early_history_loads):
                # The early record loads branch on it at once.
                count = applied_length(count, self.capacity - W)
            history_keys, history_decays, history_us = self._early_history_registers()
            recover_preload_hist = self.use_tma_s0 and self.history_rows > 0
            if const_expr(recover_preload_hist):
                history_keys = cute.make_rmem_tensor((self.history_rows,), Float32)
                history_decays = cute.make_rmem_tensor((self.history_rows,), Float32)
            self._start_early_history(
                retained,
                slot,
                head,
                count,
                value_start,
                tidx,
                history_keys,
                history_decays,
                history_us,
            )
            if tidx == 0:
                cute.arch.mbarrier_init(shared.token_barrier, 1)
                cute.arch.mbarrier_init(shared.state_barrier, 1)
                if const_expr(self.use_tma_s0):
                    for bi in cutlass.range_constexpr(3):
                        cute.arch.mbarrier_init(shared.s0_barriers + bi, 1)
            cute.arch.mbarrier_init_fence()
            if tidx == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(
                    shared.token_barrier, W * (3 * K + VT) * 2
                )
            cute.arch.barrier()
            if const_expr(self.use_tma_s0):
                self._start_tma_s0_prologue(shared, s0_tmap, live_page, head, tidx)
            if const_expr(recover_preload_hist):
                rec_cnt = applied_length(count, self.capacity - W)
                if rec_cnt > 0:
                    self._load_history_channel(
                        retained,
                        slot,
                        head,
                        rec_cnt,
                        tidx,
                        history_keys,
                        history_decays,
                    )
            self._copy_token_rows(
                shared,
                q,
                k,
                v,
                gate,
                q_token_stride,
                k_token_stride,
                v_token_stride,
                gate_token_stride,
                token_start,
                valid_tokens,
                head,
                value_start,
                warp,
                lane,
            )
            if const_expr(not self.use_tmem):
                self._load_base_tile(
                    shared,
                    retained,
                    live_page,
                    head,
                    value_start,
                    tidx,
                    warp,
                    lane,
                    tmem_warp,
                )
            if const_expr(not self.early_history_loads):
                self._prefetch_records(
                    retained, slot, head, value_start, count, warp, lane
                )
            gate_scale = _exp(_load(a_log, head).to(Float32))
            gate_bias = Float32(0.0)
            if tidx < K:
                gate_bias = _load(dt_bias, head * K + tidx).to(Float32)
            if tidx < W:
                token = token_start + cutlass.min(tidx, valid_tokens - 1)
                raw_beta = _load(beta, token * beta_token_stride + head).to(Float32)
                shared.sums[self.sums.beta + tidx] = _div(
                    Float32(1.0), Float32(1.0) + _exp(-raw_beta)
                )
            if const_expr(self.use_tmem and not self.use_tma_s0):
                self._load_base_tile(
                    shared,
                    retained,
                    live_page,
                    head,
                    value_start,
                    tidx,
                    warp,
                    lane,
                    tmem_warp,
                )
            cute.arch.mbarrier_wait(shared.token_barrier, 0)
            if const_expr(not self.early_history_loads):
                count = applied_length(count, self.capacity - W)
            decay_steps, projections = self._project_window(
                shared,
                tidx,
                warp,
                lane,
                gate_bias,
                gate_scale,
                lower_bound,
                retained,
                slot,
                head,
                count,
                value_start,
                Int32(value_tile == 0),
                valid_tokens,
                history_keys,
                history_decays,
                history_us,
                recover_preload_hist,
                tmem_warp,
                s0_tmap,
                live_page,
                None,
                False,
            )

            # Phase 3, one thread per value channel.
            if tidx < VT:
                corrections, outputs = self._solve_window(shared, tidx, projections)
                out_row = out + (
                    token_start * out_token_stride
                    + head * self.value_dim
                    + value_start
                    + tidx
                )
                correction_row = correction + (
                    slot * correction_slot_stride
                    + head * correction_head_stride
                    + value_start
                    + tidx
                )
                for t in cutlass.range_constexpr(W):
                    live = Int32(t < valid_tokens)
                    position = count + t
                    _store_if(
                        live, (out_row + t * out_token_stride).toint(), outputs[t], True
                    )
                    _store_if(
                        live,
                        (
                            correction_row + position * correction_position_stride
                        ).toint(),
                        corrections[t],
                        False,
                    )
            if const_expr(self.defer_window_records):
                # The threads past the tile store them while the others solve.
                if (value_tile == 0) & (tidx >= VT):
                    self._store_surplus_records(
                        shared,
                        retained,
                        slot,
                        head,
                        count,
                        valid_tokens,
                        tidx,
                        decay_steps,
                    )
        if const_expr(self.use_tmem):
            _tmem_fence_before_sync()
            cute.arch.barrier()
            if warp == 0:
                _tmem_fence_after_sync()
                _tmem_dealloc(tmem_base)

    @cute.jit
    def _project_window(
        self,
        shared: _Shared,
        tidx: Int32,
        warp: Int32,
        lane: Int32,
        gate_bias: Float32,
        gate_scale: Float32,
        lower_bound: Float32,
        retained: tuple,
        record_slot: Int64,
        record_head: Int32,
        record_start: Int32,
        value_start: Int32,
        records_keys: Int32,
        valid_tokens: Int32,
        early_keys,
        early_decays,
        early_us,
        channel_loaded: cutlass.Constexpr[bool],
        tmem_warp: Int32,
        s0_tmap=None,
        live_page: Int64 = Int64(0),
        early_gates=None,
        us_loaded: cutlass.Constexpr[bool] = False,
    ):
        """Phases 1 and 2 on the token rows in shared memory.

        Returns this thread's decay steps, filled only with
        ``defer_window_records``, and with ``use_tmem`` its value row's
        projections in registers; otherwise P's partials stay in the tile.
        The coefficients land in the sums table either way, for
        ``_solve_window``. ``record_start`` counts the (slot, head)'s
        accepted records. P is S_L @ M for S_L, the base advanced over them,
        without forming S_L: the base rows scaled by the records' total decay
        give part of it and the history rows the rest (``_store_history_rows``).
        A CTA stores the window's normalized keys and decays after the records
        when ``records_keys`` is set, or with ``defer_window_records`` returns
        each key channel's gate steps, and leaves the value tile's in M's
        place, for ``_store_surplus_records``. ``early_keys``, ``early_decays`` and
        ``early_us`` hold this thread's channels of the records when the CTA
        started loading them (``_start_early_history``), and with
        ``channel_loaded`` the keys and decays its caller started loading;
        otherwise phase 1 loads the keys and decays, and the u load after
        phase 1 (``preload_history_us``) or in ``_add_history_products``.
        """
        K = self.key_dim
        W = self.window
        # Records exist only where the capacity leaves room beside the window.
        has_history = self.history_rows > 0
        late_loads = has_history and not self.early_history_loads
        # With several value tiles per head only tile 0 stores the window's
        # records; the branch is uniform per CTA and skips the others' exps
        # and addresses. A single tile per head always stores them.
        split_value = self.value_tile_rows < self.value_dim
        history_keys = early_keys
        history_decays = early_decays
        history_us = early_us
        if const_expr(late_loads):
            if const_expr(not channel_loaded):
                history_keys = cute.make_rmem_tensor((self.history_rows,), Float32)
                history_decays = cute.make_rmem_tensor((self.history_rows,), Float32)
            if const_expr(not self.use_tmem):
                history_us = cute.make_rmem_tensor((self._history_u_count(),), Float32)
        decay_steps = cute.make_rmem_tensor((W,), Float32)
        # Phase 1, one thread per key; every load precedes every store.
        if tidx < K:
            if const_expr(late_loads and not channel_loaded and not self.copy_records):
                if record_start > 0:
                    # In flight during the key channel's work.
                    self._load_history_channel(
                        retained,
                        record_slot,
                        record_head,
                        record_start,
                        tidx,
                        history_keys,
                        history_decays,
                    )
            steps = self._key_channel(
                shared, tidx, gate_bias, gate_scale, lower_bound, early_gates
            )
            if const_expr(self.defer_window_records):
                for t in cutlass.range_constexpr(W):
                    decay_steps[t] = steps[t]
            elif const_expr(split_value):
                if records_keys != 0:
                    self._store_decay_records(
                        retained,
                        record_slot,
                        record_head,
                        record_start,
                        records_keys,
                        valid_tokens,
                        tidx,
                        steps,
                    )
            else:
                self._store_decay_records(
                    retained,
                    record_slot,
                    record_head,
                    record_start,
                    records_keys,
                    valid_tokens,
                    tidx,
                    steps,
                )
            if const_expr(has_history and self.copy_records):
                if record_start > 0:
                    # The copies the CTA issued after its row loads.
                    cute.arch.mbarrier_wait(shared.records_barrier, 0)
                    # Views of this channel's copied rows: the store reads only
                    # the rows below the count, the ones the copies wrote.
                    rows = cute.make_layout((self.history_rows,), stride=(K,))
                    channel = shared.records.iterator + tidx
                    key_rows = cute.make_tensor(channel + self.record_keys, rows)
                    decay_rows = cute.make_tensor(channel + self.record_decays, rows)
                    self._store_history_rows(
                        shared, key_rows, decay_rows, record_start, tidx
                    )
            elif const_expr(has_history):
                if record_start > 0:
                    self._store_history_rows(
                        shared, history_keys, history_decays, record_start, tidx
                    )
        cute.arch.barrier()
        if const_expr(self.tma_in_reg_factored):
            # 4-warp balanced factored sums (Warp 0: 3W diag from tokens;
            # Warps 1..3: off-diag from kg_row + M); _finalize_coefficients &
            # _store_key_records run in Step 4 overlapped with S_0 K=64..127 TMA!
            self._tma_fast_factored_sums(shared, warp, lane)
            cute.arch.barrier()
        elif const_expr(not self.factored):
            self._pairwise_sums(shared, tidx, lane)
            cute.arch.barrier()
            self._finalize_coefficients(shared.sums, tidx)

        if const_expr(self.preload_history_us and not self.copy_records):
            if record_start > 0:
                self._load_history_us(
                    retained,
                    record_slot,
                    record_head,
                    record_start,
                    value_start,
                    tidx,
                    history_us,
                )

        # Phase 2: tile @ M; the barrier after it frees the tile for partials.
        # The history rows need no base, so their own pass runs while it lands.
        projections = None
        if const_expr(self.use_tmem):
            projections = cute.make_rmem_tensor((2 * W,), Float32)
            if const_expr(self.use_tma_s0):
                # Single unified TMA+MMA path: overlaps _finalize_coefficients,
                # _store_key_records, and u @ D with S_0 K=64..127 TMA!
                self._tma_mma_project_and_history(
                    shared,
                    s0_tmap,
                    live_page,
                    retained,
                    record_slot,
                    record_head,
                    record_start,
                    records_keys,
                    valid_tokens,
                    value_start,
                    tidx,
                    warp,
                    lane,
                    tmem_warp,
                    projections,
                    has_history and self.history_rows > 0,
                    early_us,
                    us_loaded,
                )
            else:
                if const_expr(has_history):
                    if record_start > 0:
                        self._history_times_columns(shared, record_start, warp, lane)
                        cute.arch.barrier()
                        self._tmem_project_and_history(
                            shared,
                            retained,
                            record_slot,
                            record_head,
                            record_start,
                            value_start,
                            tidx,
                            tmem_warp,
                            projections,
                            True,
                        )
                    else:
                        self._tmem_project_and_history(
                            shared,
                            retained,
                            record_slot,
                            record_head,
                            record_start,
                            value_start,
                            tidx,
                            tmem_warp,
                            projections,
                            False,
                        )
                else:
                    self._tmem_project_and_history(
                        shared,
                        retained,
                        record_slot,
                        record_head,
                        record_start,
                        value_start,
                        tidx,
                        tmem_warp,
                        projections,
                        False,
                    )
                if const_expr(self.factored):
                    self._tmem_factored_sums(shared, tidx, lane)
                    cute.arch.barrier()
                    self._finalize_coefficients(shared.sums, tidx)
                    cute.arch.barrier()
                else:
                    cute.arch.barrier()
            # On use_tma_s0, _store_key_records already ran overlapped with S_0 K=64..127 TMA.
            if const_expr(not self.use_tma_s0):
                # A TMEM tile spans the whole head, so split_value is False.
                self._store_key_records(
                    shared,
                    retained,
                    record_slot,
                    record_head,
                    record_start,
                    records_keys,
                    valid_tokens,
                    tidx,
                )
            return decay_steps, projections

        if const_expr(has_history and not self.merge_history_pass):
            if record_start > 0:
                self._history_times_columns(shared, record_start, warp, lane)
        cute.arch.mbarrier_wait(shared.state_barrier, 0)
        products = cute.make_rmem_tensor(
            (self.rows_per_thread * self.padded_columns,), Float32
        )
        if const_expr(has_history):
            if record_start > 0:
                if const_expr(self.merge_history_pass):
                    history_products = cute.make_rmem_tensor(
                        ((self.history_rows // 16) * self.padded_columns,), Float32
                    )
                    self._rows_times_columns(
                        shared,
                        warp,
                        lane,
                        0,
                        self.tile_rows,
                        products,
                        True,
                        history_products,
                    )
                    if warp * (self.history_rows // 4) < record_start:
                        self._store_history_products(
                            shared, history_products, warp, lane
                        )
                else:
                    self._tile_times_columns(shared, warp, lane, products, True)
            else:
                self._tile_times_columns(shared, warp, lane, products, False)
        else:
            self._tile_times_columns(shared, warp, lane, products, False)
        cute.arch.barrier()
        self._store_partials(shared, products, warp, lane)
        if const_expr(self.defer_window_records):
            # M is spent: the value tile's threads leave their key channels'
            # gate steps there for the warps past the tile
            # (``_store_surplus_records``).
            if tidx < self.value_tile_rows:
                for t in cutlass.range_constexpr(W):
                    shared.columns[t * self.value_tile_rows + tidx] = decay_steps[t]
        cute.arch.barrier()
        if const_expr(has_history):
            if record_start > 0:
                self._add_history_products(
                    shared,
                    retained,
                    record_slot,
                    record_head,
                    record_start,
                    value_start,
                    tidx,
                    history_us,
                )
                if const_expr(not self.factored):
                    # The solve reads them next; the factored sums read other
                    # rows of the partials, and their barriers order the adds.
                    cute.arch.barrier()

        if const_expr(self.factored):
            self._factored_sums(shared, tidx)
            cute.arch.barrier()
            self._finalize_coefficients(shared.sums, tidx)
            cute.arch.barrier()

        if const_expr(not self.defer_window_records):
            # The window's normalized keys need the final key scales.
            cute.arch.barrier()
            if const_expr(split_value):
                if records_keys != 0:
                    self._store_key_records(
                        shared,
                        retained,
                        record_slot,
                        record_head,
                        record_start,
                        records_keys,
                        valid_tokens,
                        tidx,
                    )
            else:
                self._store_key_records(
                    shared,
                    retained,
                    record_slot,
                    record_head,
                    record_start,
                    records_keys,
                    valid_tokens,
                    tidx,
                )
        return decay_steps, projections

    @cute.jit
    def _store_window_records(
        self,
        shared: _Shared,
        retained: tuple,
        record_slot: Int64,
        record_head: Int32,
        record_start: Int32,
        valid_tokens: Int32,
        key: Int32,
        steps,
    ):
        """Store key channel ``key``'s window-token decays and normalized keys.

        ``steps`` holds the channel's gate steps of the window tokens.
        """
        if key < self.key_dim:
            self._store_decay_records(
                retained,
                record_slot,
                record_head,
                record_start,
                Int32(1),
                valid_tokens,
                key,
                steps,
            )
        self._store_key_records(
            shared,
            retained,
            record_slot,
            record_head,
            record_start,
            Int32(1),
            valid_tokens,
            key,
        )

    @cute.jit
    def _store_surplus_records(
        self,
        shared: _Shared,
        retained: tuple,
        record_slot: Int64,
        record_head: Int32,
        record_start: Int32,
        valid_tokens: Int32,
        tidx: Int32,
        decay_steps,
    ):
        """Store the window's records from a thread past the value tile.

        With ``defer_window_records`` the one CTA per (request, head) that keeps
        the records stores them from the threads that own no value channel,
        while the others solve: thread t >= VT stores key channel t from its
        own gate steps (``decay_steps``, from ``_project_window``) and channel
        t - VT, when that is a value tile thread's, from the steps that thread
        left in M's place.
        """
        VT = self.value_tile_rows
        W = self.window
        owned = tidx - VT
        if owned < VT:
            self._store_window_records(
                shared,
                retained,
                record_slot,
                record_head,
                record_start,
                valid_tokens,
                owned,
                [shared.columns[t * VT + owned] for t in range(W)],
            )
        self._store_window_records(
            shared,
            retained,
            record_slot,
            record_head,
            record_start,
            valid_tokens,
            tidx,
            [decay_steps[t] for t in range(W)],
        )

    @cute.jit
    def _store_key_records(
        self,
        shared: _Shared,
        retained: tuple,
        record_slot: Int64,
        record_head: Int32,
        record_start: Int32,
        records_keys: Int32,
        valid_tokens: Int32,
        tidx: Int32,
    ):
        """Store key channel ``tidx``'s normalized key of each window token."""
        K = self.key_dim
        if tidx < K:
            key_field = retained[2]
            key_row = key_field.iterator + (
                record_slot * key_field.stride[0]
                + Int64(record_head) * key_field.stride[1]
                + Int64(record_start) * key_field.stride[2]
                + Int64(tidx) * key_field.stride[3]
            )
            for t in cutlass.range_constexpr(self.window):
                stored = Int32((records_keys != 0) & (t < valid_tokens))
                raw_key = shared.tokens[self.token_k + t * K + tidx].to(Float32)
                _store_if(
                    stored,
                    (key_row + t * key_field.stride[2]).toint(),
                    raw_key * shared.sums[self.sums.key_scale + t],
                    False,
                )

    def _allocate_shared(self) -> _Shared:
        smem = cutlass.memory.SmemAllocator()
        # Allocate TMA S_0 first at offset 0 so its base satisfies 1024B
        # alignment for both 64B and 128B hardware swizzle with zero padding.
        s0 = None
        s0_addr = None
        if const_expr(self.use_tma_s0):
            s0 = smem.allocate_tensor(
                BFloat16, cute.make_layout((128 * 64,)), byte_alignment=1024
            )
            s0_addr = Int32(s0.iterator.toint())
        if const_expr(self.use_tmem):
            scratch = smem.allocate_tensor(
                Float32,
                cute.make_layout((self.tile_words,)),
                byte_alignment=1024 if self.use_tma_s0 else 128,
            )
            tile = cute.make_tensor(
                scratch.iterator, cute.make_layout((self.tile_words,))
            )
            columns = cute.make_tensor(
                scratch.iterator + self.tile_only_words,
                cute.make_layout((self.key_dim * self.padded_columns,)),
            )
        else:
            tile = smem.allocate_tensor(
                Float32,
                cute.make_layout((self.tile_words,)),
                byte_alignment=1024 if self.tensor_product else 128,
            )
            columns = smem.allocate_tensor(
                Float32,
                cute.make_layout((self.key_dim * self.column_words,)),
                byte_alignment=1024 if self.tensor_product else 128,
            )
        sums = smem.allocate_tensor(
            Float32, cute.make_layout((self.sums.words,)), byte_alignment=16
        )
        tokens = smem.allocate_tensor(
            BFloat16, cute.make_layout((self.token_elems,)), byte_alignment=128
        )
        gate_steps = None
        if const_expr(not self.factored):
            gate_steps = smem.allocate_tensor(
                Float32, cute.make_layout((self.gate_step_words,)), byte_alignment=128
            )
        norm = None
        if const_expr(self.norm_words > 0):
            norm = smem.allocate_tensor(
                Float32, cute.make_layout((self.norm_words,)), byte_alignment=16
            )
        history = None
        history_addr = None
        if const_expr(self.history_words > 0):
            if const_expr(self.tensor_product):
                # Warp 0 writes D only after the small MMA has released plain B.
                history = cute.make_tensor(
                    columns.iterator + self.key_dim * self.mma_width,
                    cute.make_layout((self.history_words,)),
                )
            else:
                history = smem.allocate_tensor(
                    Float32, cute.make_layout((self.history_words,)), byte_alignment=16
                )
            history_addr = Int32(history.iterator.toint())
        records = None
        if const_expr(self.copy_records):
            records = smem.allocate_tensor(
                Float32, cute.make_layout((self.record_words,)), byte_alignment=128
            )
        tmem = None
        tmem_addr = None
        if const_expr(self.use_tmem or self.tensor_product):
            tmem = smem.allocate_tensor(
                Int32, cute.make_layout((1,)), byte_alignment=16
            )
            tmem_addr = Int32(tmem.iterator.toint())
        num_barriers = (
            10
            if self.use_tma_gate
            else (7 if self.use_tma_s0 else (5 if self.copy_records else 4))
        )
        if const_expr(self.tensor_product):
            # Whole-head tensor products need only the four full and two empty
            # barriers here; they use neither peer nor bulk-copy barriers.
            num_barriers = 6
        barriers = smem.allocate_array(Int64, num_elems=num_barriers)
        mma_barriers = None
        if const_expr(self.tensor_product):
            mma_barriers = smem.allocate_array(Int64, num_elems=2)
        return _Shared(
            tile=tile,
            tile_addr=Int32(tile.iterator.toint()),
            columns=columns,
            columns_addr=Int32(columns.iterator.toint()),
            sums=sums,
            tokens=tokens,
            tokens_addr=Int32(tokens.iterator.toint()),
            gate_steps=gate_steps,
            norm=norm,
            history=history,
            history_addr=history_addr,
            records=records,
            tmem=tmem,
            tmem_addr=tmem_addr,
            s0=s0,
            s0_addr=s0_addr,
            s0_barriers=(
                barriers
                if self.tensor_product
                else (barriers + 4 if self.use_tma_s0 else None)
            ),
            fb_barriers=barriers + 7 if self.use_tma_gate else None,
            token_barrier=barriers,
            state_barrier=barriers + 1,
            weight_barrier=barriers + 2,
            norm_barrier=barriers + 3,
            records_barrier=barriers + 4 if self.copy_records else None,
            mma_barriers=mma_barriers,
        )

    @cute.jit
    def _copy_token_rows(
        self,
        shared: _Shared,
        q,
        k,
        v,
        gate,
        q_token_stride: Int64,
        k_token_stride: Int64,
        v_token_stride: Int64,
        gate_token_stride: Int64,
        token_start: Int64,
        valid_tokens: Int32,
        head: Int32,
        value_start: Int32,
        warp: Int32,
        lane: Int32,
    ):
        """Bulk-copy the window's q, k, gate rows and this tile's v rows, spread over warps."""
        K = self.key_dim
        W = self.window
        copy = lane * 4 + warp
        if copy < 4 * W:
            kind = copy // W
            t = copy % W
            # Past the window's end the last token repeats; its results are not stored.
            token = token_start + cutlass.min(t, valid_tokens - 1)
            barrier = Int32(shared.token_barrier.toint())
            if kind == 0:
                src = q + (token * q_token_stride + head * K)
                self._copy_row(shared, self.token_q + t * K, src, K, barrier)
            elif kind == 1:
                src = k + (token * k_token_stride + head * K)
                self._copy_row(shared, self.token_k + t * K, src, K, barrier)
            elif kind == 2:
                src = gate + (token * gate_token_stride + head * K)
                self._copy_row(shared, self.token_gate + t * K, src, K, barrier)
            else:
                src = v + (token * v_token_stride + head * self.value_dim + value_start)
                self._copy_row(
                    shared,
                    self.token_v + t * self.value_tile_rows,
                    src,
                    self.value_tile_rows,
                    barrier,
                )

    def _copy_row(self, shared: _Shared, token_offset, src, elems: int, barrier: Int32):
        _bulk_load(
            shared.tokens_addr + token_offset * 2, src.toint(), elems * 2, barrier
        )

    @cute.jit
    def _load_base_tile(
        self,
        shared: _Shared,
        retained: tuple,
        page: Int64,
        head: Int32,
        value_start: Int32,
        tidx: Int32,
        warp: Int32,
        lane: Int32,
        tmem_warp: Int32,
    ):
        """Load this tile's rows of the live page's dense base, then the state barrier.

        An FP32 base lands with one bulk copy that stays in flight through
        phase 1; the CTA widens a BF16 base. On Blackwell whole-head tiles
        (``use_tmem``), the base is staged through a 16 KiB XOR-swizzled SMEM
        slice into the CTA's 64 TMEM columns in ``(split, chunk, within)`` order.
        """
        if const_expr(self.use_tmem):
            self._load_base_tile_tmem(
                shared, retained, page, head, value_start, warp, lane, tmem_warp
            )
            return
        K = self.key_dim
        VT = self.value_tile_rows
        state = retained[0]
        base = state.iterator + (
            page * state.stride[0]
            + Int64(head) * state.stride[1]
            + Int64(value_start) * K
        )
        if const_expr(state.element_type == Float32):
            if tidx == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(
                    shared.state_barrier, VT * K * 4
                )
                _bulk_load(
                    shared.tile_addr,
                    base.toint(),
                    VT * K * 4,
                    Int32(shared.state_barrier.toint()),
                )
        else:
            # Each lane widens four channels of its warp's VT / 4 rows, eight
            # rows' loads in flight before their stores.
            rows = VT // 4
            channel = cutlass.min(4 * lane, K - 4)
            for first in cutlass.range_constexpr(0, rows, 8):
                batch = min(8, rows - first)
                values = []
                for r in cutlass.range_constexpr(batch):
                    element = (warp * rows + first + r) * K + channel
                    values.append(_ldg_bf16x4((base + element).toint()))
                for r in cutlass.range_constexpr(batch):
                    element = (warp * rows + first + r) * K + channel
                    if 4 * lane < K:
                        _sts_f32x4(shared.tile_addr + element * 4, values[r])
            cute.arch.barrier()
            if tidx == 0:
                cute.arch.mbarrier_arrive(shared.state_barrier)

    @cute.jit
    def _load_base_tile_tmem(
        self,
        shared: _Shared,
        retained: tuple,
        page: Int64,
        head: Int32,
        value_start: Int32,
        warp: Int32,
        lane: Int32,
        tmem_warp: Int32,
    ):
        """Stage [128, 128] checkpoint state through XOR-swizzled SMEM into TMEM."""
        K = self.key_dim
        state = retained[0]
        base = state.iterator + (
            page * state.stride[0]
            + Int64(head) * state.stride[1]
            + Int64(value_start) * K
        )
        # 4 KiB per warp (1024 uint32 = 32 rows x 32 uint32/row) inside shared.tile.
        warp_smem = shared.tile_addr + warp * 4096
        c = lane % 8
        row_sub = lane // 8
        # 2 passes (p = 0, 1): 8 lanes read 64 BF16 (128 B cache line), 4
        # rows/iter. The accepted head and page strides are multiples of 4
        # BF16, which aligns a row to 8 bytes but not to 16, so each lane's
        # 8 BF16 come from two 8-byte loads the pass merges into one store.
        for p in cutlass.range(2, unroll=1):
            for grp in cutlass.range_constexpr(2):
                loaded = []
                for step in cutlass.range_constexpr(4):
                    r = 4 * (4 * grp + step) + row_sub
                    g_elem = Int64((warp * 32 + r) * K + 64 * p + 8 * c)
                    low = _ldg_b32x2((base + g_elem).toint())
                    high = _ldg_b32x2((base + (g_elem + 4)).toint())
                    loaded.append((low[0], low[1], high[0], high[1]))
                for step in cutlass.range_constexpr(4):
                    r = 4 * (4 * grp + step) + row_sub
                    sw_c = c ^ (r & 7)
                    _sts_b32x4(warp_smem + (r * 32 + sw_c * 4) * 4, loaded[step])
            cute.arch.sync_warp()
            for pair in cutlass.range_constexpr(KEY_SPLITS // 2):
                sw0 = Int32(pair) ^ (lane & 7)
                sw1 = Int32(4 + pair) ^ (lane & 7)
                a = _lds_b32x4(warp_smem + (lane * 32 + sw0 * 4) * 4)
                b = _lds_b32x4(warp_smem + (lane * 32 + sw1 * 4) * 4)
                _tmem_st_x4(
                    tmem_warp + (8 * (2 * pair) + 4 * p),
                    (a[0], a[1], b[0], b[1]),
                )
                _tmem_st_x4(
                    tmem_warp + (8 * (2 * pair + 1) + 4 * p),
                    (a[2], a[3], b[2], b[3]),
                )
            if p == 0:
                cute.arch.sync_warp()
        # Free shared.tile/columns before phase 1 writes M, extra_rows and history_rows.
        cute.arch.barrier()

    @cute.jit
    def _start_tma_s0_prologue(
        self,
        shared: _Shared,
        s0_tmap,
        page: Int64,
        head: Int32,
        tidx: Int32,
    ):
        """Launch the first 16 KiB 128B-swizzled TMA K-half (K=0..63) of S_0 asynchronously."""
        if tidx == 0:
            desc_ptr = s0_tmap.get_ptr().toint()
            bar = shared.s0_barriers
            cute.arch.mbarrier_arrive_and_expect_tx(bar, 16384)
            _tma_load_4d_evict_first(
                shared.s0_addr,
                desc_ptr,
                Int32(bar.toint()),
                Int32(0),
                Int32(0),
                Int32(head),
                Int32(page),
            )

    @cute.jit
    def _tma_fast_factored_sums(self, shared: _Shared, warp: Int32, lane: Int32):
        """4-warp balanced factored norms & pair sums (W*(W+2) reductions total).

        Warp 0 computes the 3W diagonal items (key_norm, query_norm,
        query_key_pairs[t, t]) directly from ``shared.tokens`` in 3-wide
        interleaved butterfly reductions. Warps 1..3 split ``column_vectors``
        to compute the W*(W-1) off-diagonal pairs from ``kg_row`` and ``M``
        using 128-bit ``_lds_f32x4`` and 4-wide interleaved butterfly reductions.
        """
        K = self.key_dim
        W = self.window
        active_cols = 2 * W
        table = self.sums
        chunk = lane // KEY_SPLITS
        split = lane % KEY_SPLITS
        key0 = 32 * chunk + 4 * split
        if warp == 0:
            for t in cutlass.range_constexpr(W):
                kt = _lds_bf16x4(shared.tokens_addr + (self.token_k + t * K + key0) * 2)
                qt = _lds_bf16x4(shared.tokens_addr + (self.token_q + t * K + key0) * 2)
                kn = kt[0] * kt[0] + kt[1] * kt[1] + kt[2] * kt[2] + kt[3] * kt[3]
                qn = qt[0] * qt[0] + qt[1] * qt[1] + qt[2] * qt[2] + qt[3] * qt[3]
                qk = qt[0] * kt[0] + qt[1] * kt[1] + qt[2] * kt[2] + qt[3] * kt[3]
                for off in (16, 8, 4, 2, 1):
                    kn = kn + cute.arch.shuffle_sync_bfly(
                        kn, offset=off, mask=-1, mask_and_clamp=31
                    )
                    qn = qn + cute.arch.shuffle_sync_bfly(
                        qn, offset=off, mask=-1, mask_and_clamp=31
                    )
                    qk = qk + cute.arch.shuffle_sync_bfly(
                        qk, offset=off, mask=-1, mask_and_clamp=31
                    )
                if lane == 0:
                    shared.sums[table.key_norm + t] = kn
                    shared.sums[table.query_norm + t] = qn
                    shared.sums[table.query_key_pairs + t * W + t] = qk
        else:
            for vec in cutlass.range_constexpr(self.column_vectors):
                if warp == (vec % 3) + 1:
                    c0 = 4 * vec
                    ncols = min(4, active_cols - c0)
                    max_j = max(
                        ((c0 + i) if (c0 + i) < W else (c0 + i - W)) - 1
                        for i in range(ncols)
                    )
                    if const_expr(max_j >= 0):
                        m_rows = [
                            _lds_f32x4(
                                shared.columns_addr
                                + self._column_offset(chunk, within, split, c0) * 4
                            )
                            for within in range(4)
                        ]
                        accs = []
                        dsts = []
                        for j in cutlass.range_constexpr(max_j + 1):
                            kg = _lds_f32x4(
                                shared.tile_addr + ((self.kg_row + j) * K + key0) * 4
                            )
                            for idx_c in cutlass.range_constexpr(ncols):
                                c = c0 + idx_c
                                t = c if c < W else c - W
                                if const_expr(j < t):
                                    accs.append(
                                        kg[0] * m_rows[0][idx_c]
                                        + kg[1] * m_rows[1][idx_c]
                                        + kg[2] * m_rows[2][idx_c]
                                        + kg[3] * m_rows[3][idx_c]
                                    )
                                    dsts.append(
                                        (table.key_pairs + t * W + j)
                                        if c < W
                                        else (table.query_key_pairs + t * W + j)
                                    )
                        n_items = len(accs)
                        for b0 in cutlass.range_constexpr(0, n_items, 4):
                            b1 = min(b0 + 4, n_items)
                            vals = [accs[i] for i in range(b0, b1)]
                            for off in (16, 8, 4, 2, 1):
                                vals = [
                                    v
                                    + cute.arch.shuffle_sync_bfly(
                                        v, offset=off, mask=-1, mask_and_clamp=31
                                    )
                                    for v in vals
                                ]
                            if lane == 0:
                                for bi in cutlass.range_constexpr(b1 - b0):
                                    shared.sums[dsts[b0 + bi]] = vals[bi]

    @cute.jit
    def _tma_mma_project_and_history(
        self,
        shared: _Shared,
        s0_tmap,
        page: Int64,
        retained: tuple,
        record_slot: Int64,
        record_head: Int32,
        record_start: Int32,
        records_keys: Int32,
        valid_tokens: Int32,
        value_start: Int32,
        tidx: Int32,
        warp: Int32,
        lane: Int32,
        tmem_warp: Int32,
        projections,
        has_history: cutlass.Constexpr[bool],
        early_us=None,
        us_loaded: cutlass.Constexpr[bool] = False,
    ):
        """Compute P = S_0 @ (diag(d_c) M) + U_hist @ D via 3-term BF16 tcgen05.mma (SS).

        Factored sums were already computed in registers during Phase 1 (no extra_rows
        in SMEM, enabling 6 CTAs/SM). Uses 1x 16 KiB SWIZZLE_128B S_0 buffer (K=0..63
        in prologue, K=64..127 overlapped with u @ D).
        """
        W = self.window
        active_cols = 2 * W
        mma_n = self.mma_n
        columns = self.padded_columns
        max_hist = max(self.capacity - W, 0)
        preload_u = has_history and max_hist <= 16

        # 1. Start parallel burst of all history u[p] loads before _history_times_columns.
        us = early_us
        if const_expr(not us_loaded):
            us = cute.make_rmem_tensor((max(max_hist, 1) if preload_u else 1,), Float32)
        if const_expr(has_history):
            if record_start > 0:
                if const_expr(preload_u and not us_loaded):
                    correction = retained[1]
                    u_row = correction.iterator + (
                        record_slot * correction.stride[0]
                        + Int64(record_head) * correction.stride[1]
                        + Int64(value_start + tidx)
                    )
                    last = record_start - 1
                    for p in cutlass.range_constexpr(max_hist):
                        at = Int64(cutlass.min(Int32(p), last))
                        us[p] = _ldg_f32_if(
                            Int32(p < record_start),
                            (u_row + at * correction.stride[2]).toint(),
                        )
                self._history_times_columns(shared, record_start, warp, lane)
                cute.arch.barrier()

        # 2. Pack conflict-free 32-bit bf16x2 SWIZZLE_128B B = [M_0 | M_1 | M_2]
        # at shared.tile_addr (1024B aligned, reusing history_rows slot).
        chunk = tidx // 32
        split = (tidx % 32) // 4
        within = tidx % 4
        m_vals = []
        for vec in cutlass.range_constexpr(self.column_vectors):
            offset = self._column_offset(chunk, within, split, 4 * vec)
            m_vals += _lds_f32x4(shared.columns_addr + offset * 4)
        dc = Float32(1.0)
        if const_expr(has_history):
            if record_start > 0:
                dc = shared.history[self.history_decay + tidx]
        b_base_addr = shared.tile_addr
        b_block_bytes = mma_n * 128
        kb = tidx // 64
        k_in = tidx % 64
        b_block_base = b_base_addr + kb * b_block_bytes
        is_even = Int32((k_in & 1) == 0)
        c_chunk = k_in // 8
        elem2 = (k_in % 8) * 2
        sw_offs = [((c_chunk ^ s) * 16 + elem2) for s in range(8)]
        for col in cutlass.range_constexpr(active_cols):
            val = m_vals[col] * dc if const_expr(has_history) else m_vals[col]
            r0 = col
            r1 = active_cols + col
            r2 = 2 * active_cols + col
            a0 = b_block_base + r0 * 128 + sw_offs[r0 & 7]
            a1 = b_block_base + r1 * 128 + sw_offs[r1 & 7]
            a2 = b_block_base + r2 * 128 + sw_offs[r2 & 7]
            _store_shared_bf16x2_3term_pair(is_even, a0, a1, a2, val)
        for pad_r in cutlass.range_constexpr(3 * active_cols, mma_n):
            ap = b_block_base + pad_r * 128 + sw_offs[pad_r & 7]
            _store_shared_b32_zero_if(is_even, ap)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier()

        # 3. Warp 0 runs K=0..63 MMA (already landed in prologue) and launches
        # the single 16 KiB 128B-swizzled TMA for K=64..127.
        s0_full = shared.s0_barriers
        mma_empty = shared.s0_barriers + 1
        mma_done = shared.s0_barriers + 2
        idesc = Int32(
            (1 << 4) | (1 << 7) | (1 << 10) | ((mma_n >> 3) << 17) | ((128 >> 4) << 24)
        )
        if warp == 0:
            tmem_base = shared.tmem[0]
            desc_ptr = s0_tmap.get_ptr().toint()
            cute.arch.mbarrier_wait(s0_full, 0)
            _tmem_fence_after_sync()
            _tcgen05_mma_k64_bf16(
                tmem_base,
                _smem_desc_s128b(shared.s0_addr),
                _smem_desc_s128b(b_base_addr),
                idesc,
                Int32(0),
                Int32(mma_empty.toint()),
                Int32(1),
            )
            cute.arch.mbarrier_wait(mma_empty, 0)
            if lane == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(s0_full, 16384)
                _tma_load_4d_evict_first(
                    shared.s0_addr,
                    desc_ptr,
                    Int32(s0_full.toint()),
                    Int32(64),
                    Int32(0),
                    Int32(record_head),
                    Int32(page),
                )

        # 4. Overlap _finalize_coefficients, _store_key_records, and history u @ D
        # with S_0 K=64..127 TMA on all 4 warps (hides HBM latency even at L0!).
        if const_expr(self.tma_in_reg_factored):
            self._finalize_coefficients(shared.sums, tidx)
            cute.arch.barrier()
        self._store_key_records(
            shared,
            retained,
            record_slot,
            record_head,
            record_start,
            records_keys,
            valid_tokens,
            tidx,
        )
        hist_sum = cute.make_rmem_tensor((active_cols,), Float32)
        if const_expr(has_history):
            hist_sum.fill(0.0)
            if record_start > 0:
                if const_expr(preload_u):
                    for p in cutlass.range_constexpr(max_hist):
                        if p < record_start:
                            u = us[p]
                            d_row = []
                            for vec in cutlass.range_constexpr(self.column_vectors):
                                d_addr = (
                                    shared.history_addr + (p * columns + 4 * vec) * 4
                                )
                                d_row += _lds_f32x4(d_addr)
                            for n in cutlass.range_constexpr(0, active_cols, 2):
                                hist_sum[n], hist_sum[n + 1] = (
                                    cute.arch.fma_packed_f32x2(
                                        (u, u),
                                        (d_row[n], d_row[n + 1]),
                                        (hist_sum[n], hist_sum[n + 1]),
                                    )
                                )
                else:
                    correction = retained[1]
                    u_row = correction.iterator + (
                        record_slot * correction.stride[0]
                        + Int64(record_head) * correction.stride[1]
                        + Int64(value_start + tidx)
                    )
                    for p in cutlass.range(record_start, unroll=1):
                        u = _load(u_row, Int64(p) * correction.stride[2])
                        d_row = []
                        for vec in cutlass.range_constexpr(self.column_vectors):
                            d_addr = shared.history_addr + (p * columns + 4 * vec) * 4
                            d_row += _lds_f32x4(d_addr)
                        for n in cutlass.range_constexpr(0, active_cols, 2):
                            hist_sum[n], hist_sum[n + 1] = cute.arch.fma_packed_f32x2(
                                (u, u),
                                (d_row[n], d_row[n + 1]),
                                (hist_sum[n], hist_sum[n + 1]),
                            )

        # 5. Warp 0 issues K=64..127 tcgen05.mma + commit(mma_done), then load TMEM.
        if warp == 0:
            tmem_base = shared.tmem[0]
            cute.arch.mbarrier_wait(s0_full, 1)
            _tcgen05_mma_k64_bf16(
                tmem_base,
                _smem_desc_s128b(shared.s0_addr),
                _smem_desc_s128b(b_base_addr + b_block_bytes),
                idesc,
                Int32(1),
                Int32(mma_done.toint()),
                Int32(1),
            )
        cute.arch.mbarrier_wait(mma_done, 0)
        _tmem_fence_after_sync()
        d_vals = []
        col_off = 0
        if const_expr(mma_n >= 32):
            d_vals += _tmem_ld_x32_f32(tmem_warp)
            col_off += 32
        if const_expr(mma_n - col_off >= 16):
            d_vals += _tmem_ld_x16_f32(tmem_warp + col_off)
            col_off += 16
        if const_expr(mma_n - col_off >= 8):
            d_vals += _tmem_ld_x8_f32(tmem_warp + col_off)
            col_off += 8
        _tmem_wait_ld()
        for c in cutlass.range_constexpr(active_cols):
            val = (d_vals[c] + d_vals[active_cols + c]) + d_vals[2 * active_cols + c]
            if const_expr(has_history):
                val = val + hist_sum[c]
            projections[c] = val

    @cute.jit
    def _prefetch_records(
        self,
        retained: tuple,
        slot: Int64,
        head: Int32,
        value_start: Int32,
        count: Int32,
        warp: Int32,
        lane: Int32,
    ):
        """Prefetch the (slot, head)'s applied records into L2 for the projection.

        Records were written rounds ago and are usually only in DRAM; the
        prefetch overlaps their latency with phase 1. The last warp issues it,
        and only it waits for the stored ``count`` it bounds here.
        Lanes 2p and 2p + 1 cover record p, the even one its key row and this
        tile's u, the odd one its decay row, a 128-byte line at a time over
        dense rows (other layouts prefetch lines the replay may not read).
        Tiles with ``early_history_loads`` skip it: every thread's loads of
        those lines already start with the CTA (``_start_early_history``).
        """
        K = self.key_dim
        VT = self.value_tile_rows
        if warp == THREADS // 32 - 1:
            count = applied_length(count, self.capacity - self.window)
            correction, key, decay = retained[1], retained[2], retained[3]
            for group in cutlass.range((count + 15) // 16, unroll=1):
                record = group * 16 + lane // 2
                position = Int64(record)
                if record < count:
                    if lane % 2 == 0:
                        key_row = key.iterator + (
                            slot * key.stride[0]
                            + Int64(head) * key.stride[1]
                            + position * key.stride[2]
                        )
                        for line in cutlass.range_constexpr((K + 31) // 32):
                            _prefetch_l2_line((key_row + line * 32).toint())
                        u_row = correction.iterator + (
                            slot * correction.stride[0]
                            + Int64(head) * correction.stride[1]
                            + position * correction.stride[2]
                            + Int64(value_start)
                        )
                        for line in cutlass.range_constexpr((VT + 31) // 32):
                            _prefetch_l2_line((u_row + line * 32).toint())
                    else:
                        decay_row = decay.iterator + (
                            slot * decay.stride[0]
                            + Int64(head) * decay.stride[1]
                            + position * decay.stride[2]
                        )
                        for line in cutlass.range_constexpr((K + 31) // 32):
                            _prefetch_l2_line((decay_row + line * 32).toint())

    @cute.jit
    def _key_channel(
        self,
        shared: _Shared,
        key: Int32,
        gate_bias: Float32,
        gate_scale: Float32,
        lower_bound: Float32,
        early_gates=None,
    ):
        """Phase 1 for one key channel: its gates, M row and factored rows.

        Returns the window tokens' gate steps of the channel.
        """
        raw_gates, raw_keys, raw_queries = self._load_key_channel(
            shared, key, early_gates
        )
        steps, prefix_hi, prefix_lo = self._gate_prefix(
            raw_gates, gate_bias, gate_scale, lower_bound
        )
        self._store_key_channel(
            shared, key, raw_keys, raw_queries, steps, prefix_hi, prefix_lo
        )
        return steps

    @cute.jit
    def _store_decay_records(
        self,
        retained: tuple,
        slot: Int64,
        head: Int32,
        start: Int32,
        records_keys: Int32,
        valid_tokens: Int32,
        key: Int32,
        steps,
    ):
        """Store this key channel's window-token decays after the accepted records."""
        decay = retained[3]
        row = decay.iterator + (
            slot * decay.stride[0]
            + Int64(head) * decay.stride[1]
            + Int64(start) * decay.stride[2]
            + Int64(key) * decay.stride[3]
        )
        for t in cutlass.range_constexpr(self.window):
            stored = Int32((records_keys != 0) & (t < valid_tokens))
            _store_if(
                stored, (row + t * decay.stride[2]).toint(), _exp(steps[t]), False
            )

    def _early_history_registers(self):
        """Registers for the records' channels loaded at the CTA's start.

        Keys, decays and u of every history row; None, None, None unless
        ``early_history_loads`` (a 128-row tile with room for records).
        """
        if not self.early_history_loads:
            return None, None, None
        return tuple(
            cute.make_rmem_tensor((self.history_rows,), Float32) for _ in range(3)
        )

    @cute.jit
    def _start_early_history(
        self,
        retained: tuple,
        slot: Int64,
        head: Int32,
        count: Int32,
        value_start: Int32,
        tidx: Int32,
        keys,
        decays,
        us,
    ):
        """Start loading this thread's channels of the records, if any.

        Runs at the start of a live CTA when ``early_history_loads``, so the
        loads are in flight through the token and base copies: key channel
        ``tidx``'s keys and decays, from which phase 1 writes the history
        rows, and value channel ``tidx``'s u of every history row, which
        ``_add_history_products`` weighs. Rows past the count reload the last
        record, whose u meets a zero row.
        """
        if const_expr(self.early_history_loads):
            if count > 0:
                if tidx < self.key_dim:
                    self._load_history_channel(
                        retained, slot, head, count, tidx, keys, decays
                    )
                correction = retained[1]
                u_row = correction.iterator + (
                    slot * correction.stride[0]
                    + Int64(head) * correction.stride[1]
                    + Int64(value_start + tidx)
                )
                for p in cutlass.range_constexpr(self.history_rows):
                    at = Int64(cutlass.min(Int32(p), count - 1))
                    us[p] = _load(u_row, at * correction.stride[2])

    @cute.jit
    def _load_history_channel(
        self,
        retained: tuple,
        slot: Int64,
        head: Int32,
        count: Int32,
        key: Int32,
        keys,
        decays,
    ):
        """Load this key channel's key and decay of every history row into registers.

        The tensor_product path visits all max_records rows and predicates
        each load on p < count. Other paths skip whole blocks beyond count
        and predicate individual loads in the last partial block. Both paths
        compute row offsets in bytes using 64-bit arithmetic.
        """
        key_field, decay_field = retained[2], retained[3]
        key_row = key_field.iterator + (
            slot * key_field.stride[0]
            + Int64(head) * key_field.stride[1]
            + Int64(key) * key_field.stride[3]
        )
        decay_row = decay_field.iterator + (
            slot * decay_field.stride[0]
            + Int64(head) * decay_field.stride[1]
            + Int64(key) * decay_field.stride[3]
        )
        key_addr = key_row.toint()
        decay_addr = decay_row.toint()
        key_step = Int64(key_field.stride[2]) * 4
        decay_step = Int64(decay_field.stride[2]) * 4
        if const_expr(self.tensor_product):
            # The window itself always reserves the last window positions.
            for p in cutlass.range_constexpr(self.max_records):
                present = Int32(p < count)
                keys[p] = _ldg_f32_if(present, key_addr + Int64(p) * key_step)
                decays[p] = _ldg_f32_if(present, decay_addr + Int64(p) * decay_step)
        else:
            block = self.history_rows // 4
            for b in cutlass.range_constexpr(4):
                if b * block < count:
                    for j in cutlass.range_constexpr(block):
                        p = b * block + j
                        present = Int32(p < count)
                        keys[p] = _ldg_f32_if(present, key_addr + Int64(p) * key_step)
                        decays[p] = _ldg_f32_if(
                            present, decay_addr + Int64(p) * decay_step
                        )

    @cute.jit
    def _store_history_rows(
        self, shared: _Shared, keys, decays, count: Int32, key: Int32
    ):
        """Write this key channel's history rows and the records' total decay.

        With records p < L (S <- S * decay_p + u_p k_p^T), the base advanced
        over them is S_L = base * (decay_0 ... decay_{L-1}) + sum_p u_p w_p^T,
        where w_p = k_p * decay_{p+1} ... decay_{L-1}. Row p holds w_p, and the
        rest of each warp's block of rows (``_history_times_columns``) holds
        zeros, so the history pass gives every w_p . M, and the base rows,
        scaled by the total decay, give the rest of S_L @ M. Blocks past the
        count are left unwritten: no pass reads them.
        """
        K = self.key_dim
        block = self.history_rows // 4
        total = Float32(1.0)
        for step in cutlass.range_constexpr(self.history_rows):
            p = self.history_rows - 1 - step
            if (p // block) * block < count:
                row = Float32(0.0)
                if p < count:
                    row = keys[p] * total
                    total = total * decays[p]
                shared.tile[(self.history_row + p) * K + key] = row
        shared.history[self.history_decay + key] = total

    @cute.jit
    def _history_times_columns(
        self, shared: _Shared, count: Int32, warp: Int32, lane: Int32
    ):
        """Store D[p, c] = w_p . M[:, c] for the history rows that hold records.

        Warp w covers the block of rows w * rows / 4 onward and skips it when
        no record falls in it. The eight key-split lanes of a lane group add
        their partials of a row with shuffles, and the first stores the row.
        """
        columns = self.padded_columns
        rows = self.history_rows
        if warp * (rows // 4) < count:
            products = cute.make_rmem_tensor(((rows // 16) * columns,), Float32)
            self._rows_times_columns(
                shared, warp, lane, self.history_row, rows, products, False, None
            )
            self._store_history_products(shared, products, warp, lane)

    @cute.jit
    def _store_history_products(
        self, shared: _Shared, products, warp: Int32, lane: Int32
    ):
        """Add the key splits' partials of this warp's history rows and store D.

        The eight key-split lanes of a lane group add their partials of a row
        with shuffles, and the first stores the row's D[p, :].
        """
        columns = self.padded_columns
        rows = self.history_rows
        split = lane % KEY_SPLITS
        row_group = lane // KEY_SPLITS
        for i in cutlass.range_constexpr(rows // 16):
            row = warp * (rows // 4) + row_group + 4 * i
            values = [products[i * columns + c] for c in range(columns)]
            for offset in (1, 2, 4):
                values = [
                    value
                    + cute.arch.shuffle_sync_bfly(
                        value, offset=offset, mask=-1, mask_and_clamp=31
                    )
                    for value in values
                ]
            if split == 0:
                for vector in cutlass.range_constexpr(self.column_vectors):
                    _sts_f32x4(
                        shared.history_addr + (row * columns + 4 * vector) * 4,
                        values[4 * vector : 4 * vector + 4],
                    )

    def _history_u_count(self):
        """This thread's u values in ``_add_history_products``: its blocks' rows."""
        return (4 // (THREADS // self.value_tile_rows)) * (self.history_rows // 4)

    @cute.jit
    def _load_history_us(
        self,
        retained: tuple,
        slot: Int64,
        head: Int32,
        count: Int32,
        value_start: Int32,
        tidx: Int32,
        us,
    ):
        """Load this thread's u of every row of its history blocks into ``us``.

        Thread t serves value channel t % VT and the blocks t // VT, t // VT +
        THREADS / VT, ... (``_add_history_products``). Rows past the count
        reload the last accepted record, whose u meets a zero D row.
        """
        block = self.history_rows // 4
        VT = self.value_tile_rows
        groups = THREADS // VT
        correction = retained[1]
        u_row = correction.iterator + (
            slot * correction.stride[0]
            + Int64(head) * correction.stride[1]
            + Int64(value_start + tidx % VT)
        )
        last = count - 1
        for i in cutlass.range_constexpr(4 // groups):
            first = (tidx // VT + i * groups) * block
            for j in cutlass.range_constexpr(block):
                at = Int64(cutlass.min(first + j, last))
                us[i * block + j] = _load(u_row, at * correction.stride[2])

    @cute.jit
    def _add_history_products(
        self,
        shared: _Shared,
        retained: tuple,
        slot: Int64,
        head: Int32,
        count: Int32,
        value_start: Int32,
        tidx: Int32,
        history_us,
    ):
        """Add the records' share of S_L @ M to the base rows' products.

        History block b (the rows the history pass's warp b wrote, zero past
        the count) adds sum_p u_p[v] D[p, c] over its rows to value channel
        v's split b partial, which ``_solve_window`` sums with the others.
        Thread t serves channel t % VT and the blocks t // VT, t // VT +
        THREADS / VT, ...: a tile smaller than the CTA spreads the blocks over
        every warp, and each block lands in the same split whatever the tile,
        so the outputs do not depend on it. ``history_us`` holds this thread's
        u of those rows (``_history_u_count``) when they were loaded earlier:
        by ``_start_early_history`` for a 128-row tile (one block group), after
        phase 1 when ``preload_history_us``; otherwise they load here. The
        caller orders the adds before the solve reads them.
        """
        columns = self.padded_columns
        block = self.history_rows // 4
        VT = self.value_tile_rows
        groups = THREADS // VT
        channel = tidx % VT
        group = tidx // VT
        if const_expr(
            not self.early_history_loads
            and not self.preload_history_us
            and not self.copy_records
        ):
            # All in flight before the first use.
            self._load_history_us(
                retained, slot, head, count, value_start, tidx, history_us
            )
        us = []
        if const_expr(self.copy_records):
            # Rows past the count reuse the last record, whose u meets a zero D row.
            last = count - 1
            for i in cutlass.range_constexpr(4 // groups):
                for j in cutlass.range_constexpr(block):
                    at = cutlass.min((group + i * groups) * block + j, last)
                    us.append(shared.records[self.record_us + at * VT + channel])
        else:
            us = [history_us[p] for p in range(self._history_u_count())]
        sums = cute.make_rmem_tensor((columns,), Float32)
        for i in cutlass.range_constexpr(4 // groups):
            b = group + i * groups
            first = b * block
            if first < count:
                sums.fill(0.0)
                for j in cutlass.range_constexpr(block):
                    u = us[i * block + j]
                    for vector in cutlass.range_constexpr(self.column_vectors):
                        products = _lds_f32x4(
                            shared.history_addr
                            + ((first + j) * columns + 4 * vector) * 4
                        )
                        for pair in cutlass.range_constexpr(2):
                            c = 4 * vector + 2 * pair
                            sums[c], sums[c + 1] = cute.arch.fma_packed_f32x2(
                                (u, u),
                                (products[2 * pair], products[2 * pair + 1]),
                                (sums[c], sums[c + 1]),
                            )
                for column in cutlass.range_constexpr(2 * self.window):
                    offset = self._partial_offset(b, channel, column)
                    shared.tile[offset] = shared.tile[offset] + sums[column]

    @cute.jit
    def _load_key_channel(self, shared: _Shared, key: Int32, early_gates=None):
        """Raw gates, keys and queries of one key channel for every window token."""
        K = self.key_dim
        raw_gates = []
        raw_keys = []
        raw_queries = []
        for t in cutlass.range_constexpr(self.window):
            if const_expr(early_gates is not None):
                raw_gates.append(early_gates[t])
            else:
                raw_gates.append(
                    shared.tokens[self.token_gate + t * K + key].to(Float32)
                )
            raw_keys.append(shared.tokens[self.token_k + t * K + key].to(Float32))
            raw_queries.append(shared.tokens[self.token_q + t * K + key].to(Float32))
        return raw_gates, raw_keys, raw_queries

    @cute.jit
    def _gate_prefix(
        self, raw_gates, gate_bias: Float32, gate_scale: Float32, lower_bound: Float32
    ):
        """Per-step gates and their compensated prefix sums G_t = hi_t + lo_t."""
        steps = []
        prefix_hi = []
        prefix_lo = []
        hi = Float32(0.0)
        lo = Float32(0.0)
        for t in cutlass.range_constexpr(self.window):
            x = raw_gates[t] + gate_bias
            step = Float32(0.0)
            if const_expr(self.bounded_gate):
                step = lower_bound * _div(
                    Float32(1.0), Float32(1.0) + _exp(-(gate_scale * x))
                )
            else:
                softplus = x
                if x <= Float32(20.0):
                    softplus = cute.math.log(Float32(1.0) + _exp(x), fastmath=True)
                step = -gate_scale * softplus
            if step < Float32(GATE_FLOOR):
                step = Float32(GATE_FLOOR)
            # TwoSum: lo collects what rounding hi + step dropped.
            total = hi + step
            spill = total - hi
            lo = lo + ((hi - (total - spill)) + (step - spill))
            hi = total
            steps.append(step)
            prefix_hi.append(hi)
            prefix_lo.append(lo)
        return steps, prefix_hi, prefix_lo

    @cute.jit
    def _store_key_channel(
        self,
        shared: _Shared,
        key: Int32,
        raw_keys,
        raw_queries,
        steps,
        prefix_hi,
        prefix_lo,
    ):
        """Write M's row for this key, plus the factored rows or the gate steps."""
        K = self.key_dim
        W = self.window
        extra_row_base = 0 if self.use_tmem else self.value_tile_rows
        quad = key // 4
        chunk = quad // KEY_SPLITS
        split = quad % KEY_SPLITS
        within = key % 4
        for column in cutlass.range_constexpr(2 * W, self.padded_columns):
            shared.columns[self._column_offset(chunk, within, split, column)] = Float32(
                0.0
            )
        for t in cutlass.range_constexpr(W):
            # e^(hi + lo) to first order in lo.
            decay = _exp(prefix_hi[t])
            decay = decay + decay * prefix_lo[t]
            kd = raw_keys[t] * decay
            qd = raw_queries[t] * decay
            shared.columns[self._column_offset(chunk, within, split, t)] = kd
            shared.columns[self._column_offset(chunk, within, split, W + t)] = qd
            if const_expr(self.tma_in_reg_factored):
                if const_expr(t < W - 1):
                    growth = _exp(-prefix_hi[t])
                    growth = growth - growth * prefix_lo[t]
                    shared.tile[(self.kg_row + t) * K + key] = raw_keys[t] * growth
            elif const_expr(self.factored):
                growth = _exp(-prefix_hi[t])
                growth = growth - growth * prefix_lo[t]
                tile_row = extra_row_base + t
                shared.tile[tile_row * K + key] = raw_keys[t] * growth
                shared.tile[(tile_row + W) * K + key] = raw_queries[t] * growth
            else:
                shared.gate_steps[t * K + key] = steps[t]
        if const_expr(self.factored and not self.tma_in_reg_factored):
            for row in cutlass.range_constexpr(2 * W, self.extra_rows):
                shared.tile[(extra_row_base + row) * K + key] = Float32(0.0)

    @cute.jit
    def _pairwise_sums(self, shared: _Shared, tidx: Int32, lane: Int32):
        """Norms and decayed pair sums, one (t, j <= t) item per eight-lane group."""
        K = self.key_dim
        W = self.window
        table = self.sums
        group = tidx // 8
        group_lane = lane % 8
        pairs = W * (W - 1) // 2
        items = pairs + W
        groups = THREADS // 8
        gate_steps_addr = Int32(shared.gate_steps.iterator.toint())
        for it in cutlass.range((items + groups - 1) // groups, unroll=1):
            item = it * groups + group
            # Surplus groups redo the last item so the shuffles below see full warps.
            clamped = cutlass.min(item, items - 1)
            is_pair = clamped < pairs
            t = clamped - pairs
            j = t
            if is_pair:
                # Items 0..pairs-1 enumerate j < t row by row.
                t = Int32(1)
                for row in cutlass.range_constexpr(2, W):
                    if clamped >= row * (row - 1) // 2:
                        t = Int32(row)
                j = clamped - t * (t - 1) // 2
            key_pair = Float32(0.0)
            query_key_pair = Float32(0.0)
            query_norm = Float32(0.0)
            for chunk in cutlass.range_constexpr(K // 32):
                key = 4 * (group_lane + 8 * chunk)
                kt = _lds_bf16x4(shared.tokens_addr + (self.token_k + t * K + key) * 2)
                qt = _lds_bf16x4(shared.tokens_addr + (self.token_q + t * K + key) * 2)
                if is_pair:
                    kj = _lds_bf16x4(
                        shared.tokens_addr + (self.token_k + j * K + key) * 2
                    )
                    # G_t - G_j summed over the gates in (j, t], not prefix sums.
                    d0 = Float32(0.0)
                    d1 = Float32(0.0)
                    d2 = Float32(0.0)
                    d3 = Float32(0.0)
                    for s in cutlass.range_constexpr(1, W):
                        if (s > j) & (s <= t):
                            g = _lds_f32x4(gate_steps_addr + (s * K + key) * 4)
                            d0 = d0 + g[0]
                            d1 = d1 + g[1]
                            d2 = d2 + g[2]
                            d3 = d3 + g[3]
                    decays = (d0, d1, d2, d3)
                    for r in cutlass.range_constexpr(4):
                        decayed_key = kj[r] * _exp(decays[r])
                        key_pair = key_pair + kt[r] * decayed_key
                        query_key_pair = query_key_pair + qt[r] * decayed_key
                else:
                    for r in cutlass.range_constexpr(4):
                        key_pair = key_pair + kt[r] * kt[r]
                        query_key_pair = query_key_pair + qt[r] * kt[r]
                        query_norm = query_norm + qt[r] * qt[r]
            for offset in (4, 2, 1):
                key_pair = key_pair + cute.arch.shuffle_sync_bfly(
                    key_pair, offset=offset, mask=-1, mask_and_clamp=31
                )
                query_key_pair = query_key_pair + cute.arch.shuffle_sync_bfly(
                    query_key_pair, offset=offset, mask=-1, mask_and_clamp=31
                )
                query_norm = query_norm + cute.arch.shuffle_sync_bfly(
                    query_norm, offset=offset, mask=-1, mask_and_clamp=31
                )
            if (group_lane == 0) & (item < items):
                shared.sums[table.query_key_pairs + t * W + j] = query_key_pair
                if is_pair:
                    shared.sums[table.key_pairs + t * W + j] = key_pair
                else:
                    shared.sums[table.key_norm + t] = key_pair
                    shared.sums[table.query_norm + t] = query_norm

    @cute.jit
    def _tile_times_columns(
        self,
        shared: _Shared,
        warp: Int32,
        lane: Int32,
        products,
        decayed: cutlass.Constexpr[bool],
    ):
        """Fill ``products`` with this lane's partial of tile @ M over its key split.

        With ``decayed`` the base rows enter times the records' total decay of
        each key channel, the base part of S_L (``_store_history_rows``).
        """
        self._rows_times_columns(
            shared, warp, lane, 0, self.tile_rows, products, decayed, None
        )

    @cute.jit
    def _rows_times_columns(
        self,
        shared: _Shared,
        warp: Int32,
        lane: Int32,
        first_row: cutlass.Constexpr[int],
        rows: cutlass.Constexpr[int],
        products,
        decayed: cutlass.Constexpr[bool],
        history_products,
    ):
        """Fill ``products`` with this lane's partial of some tile rows @ M.

        The rows are [first_row, first_row + rows), a multiple of 16: warp w
        covers rows / 4 consecutive ones, lane group g of eight lanes its rows
        g, g + 4, ..., each over its key split. With ``decayed`` each row
        before the value tile's end (a base row) is multiplied, as it is read,
        by the records' total decay of each key channel, rounded before the
        product as a separate scaling pass would round it. ``history_products``,
        unless None, gets the partials of the history rows that
        ``_history_times_columns`` would give this lane, in the same order.
        """
        K = self.key_dim
        VT = self.value_tile_rows
        columns = self.padded_columns
        rows_per_thread = rows // 16
        history_per_thread = self.history_rows // 16
        split = lane % KEY_SPLITS
        row_group = lane // KEY_SPLITS
        products.fill(0.0)
        if const_expr(history_products is not None):
            history_products.fill(0.0)
        for chunk in cutlass.range(K // 32, unroll=self.product_unroll):
            key0 = 4 * (split + KEY_SPLITS * chunk)
            decay = None
            if const_expr(decayed):
                decay = _lds_f32x4(
                    shared.history_addr + (self.history_decay + key0) * 4
                )
            tile_values = []
            for i in cutlass.range_constexpr(rows_per_thread):
                row = first_row + warp * (rows // 4) + row_group + 4 * i
                values = _lds_f32x4(shared.tile_addr + (row * K + key0) * 4)
                if const_expr(decayed):
                    # Iteration i reads base rows in every warp, in none, or
                    # only in the warps before the factored rows.
                    if const_expr(first_row + 3 * (rows // 4) + 3 + 4 * i < VT):
                        values = _times(values, decay)
                    elif const_expr(first_row + 4 * i < VT):
                        held = cute.make_rmem_tensor((4,), Float32)
                        for r in cutlass.range_constexpr(4):
                            held[r] = values[r]
                        if row < VT:
                            scaled = _times(values, decay)
                            for r in cutlass.range_constexpr(4):
                                held[r] = scaled[r]
                        values = [held[r] for r in range(4)]
                tile_values.append(values)
            history_values = []
            if const_expr(history_products is not None):
                for i in cutlass.range_constexpr(history_per_thread):
                    row = (
                        self.history_row
                        + warp * (self.history_rows // 4)
                        + row_group
                        + 4 * i
                    )
                    history_values.append(
                        _lds_f32x4(shared.tile_addr + (row * K + key0) * 4)
                    )
            for within in cutlass.range_constexpr(4):
                m_row = []
                for vector in cutlass.range_constexpr(self.column_vectors):
                    offset = self._column_offset(chunk, within, split, 4 * vector)
                    m_row += _lds_f32x4(shared.columns_addr + offset * 4)
                for i in cutlass.range_constexpr(rows_per_thread):
                    s = tile_values[i][within]
                    for n in cutlass.range_constexpr(0, columns, 2):
                        products[i * columns + n], products[i * columns + n + 1] = (
                            cute.arch.fma_packed_f32x2(
                                (s, s),
                                (m_row[n], m_row[n + 1]),
                                (
                                    products[i * columns + n],
                                    products[i * columns + n + 1],
                                ),
                            )
                        )
                for i in cutlass.range_constexpr(len(history_values)):
                    s = history_values[i][within]
                    for n in cutlass.range_constexpr(0, columns, 2):
                        a, b = i * columns + n, i * columns + n + 1
                        history_products[a], history_products[b] = (
                            cute.arch.fma_packed_f32x2(
                                (s, s),
                                (m_row[n], m_row[n + 1]),
                                (history_products[a], history_products[b]),
                            )
                        )

    @cute.jit
    def _store_partials(self, shared: _Shared, products, warp: Int32, lane: Int32):
        """Write this lane's partials over the tile, which the product no longer reads."""
        columns = self.padded_columns
        split = lane % KEY_SPLITS
        row_group = lane // KEY_SPLITS
        for i in cutlass.range_constexpr(self.rows_per_thread):
            row = self._tile_row(warp, row_group, i)
            for vector in cutlass.range_constexpr(self.column_vectors):
                n = 4 * vector
                offset = self._partial_offset(split, row, n)
                _sts_f32x4(
                    shared.tile_addr + offset * 4,
                    [products[i * columns + n + r] for r in range(4)],
                )

    @cute.jit
    def _partial_sum(self, shared: _Shared, row, column):
        total = Float32(0.0)
        for split in cutlass.range_constexpr(KEY_SPLITS):
            total = total + shared.tile[self._partial_offset(split, row, column)]
        return total

    @cute.jit
    def _factored_sums(self, shared: _Shared, tidx: Int32):
        """Norms and pair sums from the products of the extra rows k_j e^-G_j and q_j e^-G_j."""
        W = self.window
        table = self.sums
        key_rows = self.value_tile_rows
        query_rows = self.value_tile_rows + W
        for base in cutlass.range_constexpr(0, W * W, THREADS):
            entry = tidx + base
            if entry < W * W:
                t = entry // W
                j = entry % W
                if j <= t:
                    key_pair = self._partial_sum(shared, key_rows + j, t)
                    shared.sums[table.query_key_pairs + entry] = self._partial_sum(
                        shared, key_rows + j, W + t
                    )
                    if j < t:
                        shared.sums[table.key_pairs + entry] = key_pair
                    else:
                        shared.sums[table.key_norm + t] = key_pair
                        shared.sums[table.query_norm + t] = self._partial_sum(
                            shared, query_rows + t, W + t
                        )

    @cute.jit
    def _finalize_coefficients(self, sums: cute.Tensor, tidx: Int32):
        """rk_t, rq_t, a_tj and b_tj from the raw norms and pair sums."""
        W = self.window
        table = self.sums
        for base in cutlass.range_constexpr(0, W * W, THREADS):
            entry = tidx + base
            if entry < W * W:
                t = entry // W
                j = entry % W
                key_scale_t = _rsqrt(sums[table.key_norm + t] + Float32(1e-6))
                key_scale_j = _rsqrt(sums[table.key_norm + j] + Float32(1e-6))
                query_scale_t = _rsqrt(
                    sums[table.query_norm + t] + Float32(1e-6)
                ) * Float32(self.key_dim**-0.5)
                if j < t:
                    sums[table.correction_coeffs + entry] = (
                        key_scale_t * key_scale_j * sums[table.key_pairs + entry]
                    )
                if j <= t:
                    sums[table.output_coeffs + entry] = (
                        query_scale_t
                        * key_scale_j
                        * sums[table.query_key_pairs + entry]
                    )
                if j == 0:
                    sums[table.key_scale + t] = key_scale_t
                    sums[table.query_scale + t] = query_scale_t

    @cute.jit
    def _tmem_project_and_history(
        self,
        shared: _Shared,
        retained: tuple,
        record_slot: Int64,
        record_head: Int32,
        record_start: Int32,
        value_start: Int32,
        tidx: Int32,
        tmem_warp: Int32,
        projections,
        decayed: cutlass.Constexpr[bool],
    ):
        """Compute P[tidx, :] = (S_0 * Dc) @ M + sum_p u_p[tidx] D[p, :] from TMEM.

        Uses 16-byte/8-byte uniform shared broadcasts on ``_column_offset`` (0
        bank conflicts) and split-ahead ``u_p`` loads to hide both TMEM and
        history DRAM latency behind the FMAs. Accumulates
        the 8 key splits sequentially in registers (adding history block b into
        split b < 4) so rounding matches VT=32/64 bit-for-bit without SMEM partials.
        """
        columns = self.padded_columns
        W = self.window
        active_cols = 2 * W
        block = self.history_rows // 4
        projections.fill(0.0)
        part = cute.make_rmem_tensor((active_cols,), Float32)
        correction = retained[1]
        u_row = correction.iterator + (
            record_slot * correction.stride[0]
            + Int64(record_head) * correction.stride[1]
            + Int64(value_start + tidx)
        )
        # Ensure all base-tile tcgen05.st writes from prologue have landed in TMEM.
        _tmem_wait_st()
        for split in cutlass.range(KEY_SPLITS, unroll=1):
            words = _tmem_ld_x8_b32(tmem_warp + 8 * split)
            part.fill(0.0)
            prefetched_u = cute.make_rmem_tensor((max(block, 1),), Float32)
            if const_expr(decayed and self.history_rows > 0):
                if split < 4:
                    first = split * block
                    if first < record_start:
                        last = record_start - 1
                        for j in cutlass.range_constexpr(block):
                            at = Int64(cutlass.min(Int32(first + j), last))
                            prefetched_u[j] = _load(u_row, at * correction.stride[2])
            _tmem_wait_ld()
            for chunk in cutlass.range_constexpr(4):
                key0 = 32 * chunk + 4 * split
                vals = _unpack_bf16x4(words[2 * chunk : 2 * chunk + 2])
                if const_expr(decayed):
                    decay = _lds_f32x4(
                        shared.history_addr + (self.history_decay + key0) * 4
                    )
                    vals = _times(vals, decay)
                for within in cutlass.range_constexpr(4):
                    s = vals[within]
                    m_row = []
                    for vec in cutlass.range_constexpr(self.column_vectors):
                        offset = self._column_offset(chunk, within, split, 4 * vec)
                        if const_expr(4 * vec + 2 == active_cols):
                            m_row += _lds_f32x2(shared.columns_addr + offset * 4)
                        else:
                            m_row += _lds_f32x4(shared.columns_addr + offset * 4)
                    for n in cutlass.range_constexpr(0, active_cols, 2):
                        part[n], part[n + 1] = cute.arch.fma_packed_f32x2(
                            (s, s), (m_row[n], m_row[n + 1]), (part[n], part[n + 1])
                        )
            if const_expr(decayed and self.history_rows > 0):
                if split < 4:
                    first = split * block
                    if first < record_start:
                        hist_sum = cute.make_rmem_tensor((active_cols,), Float32)
                        hist_sum.fill(0.0)
                        for j in cutlass.range_constexpr(block):
                            u = prefetched_u[j]
                            d_row = []
                            for vec in cutlass.range_constexpr(self.column_vectors):
                                d_addr = (
                                    shared.history_addr
                                    + ((first + j) * columns + 4 * vec) * 4
                                )
                                if const_expr(4 * vec + 2 == active_cols):
                                    d_row += _lds_f32x2(d_addr)
                                else:
                                    d_row += _lds_f32x4(d_addr)
                            for n in cutlass.range_constexpr(0, active_cols, 2):
                                hist_sum[n], hist_sum[n + 1] = (
                                    cute.arch.fma_packed_f32x2(
                                        (u, u),
                                        (d_row[n], d_row[n + 1]),
                                        (hist_sum[n], hist_sum[n + 1]),
                                    )
                                )
                        for n in cutlass.range_constexpr(0, active_cols, 2):
                            part[n], part[n + 1] = cute.arch.add_packed_f32x2(
                                (part[n], part[n + 1]),
                                (hist_sum[n], hist_sum[n + 1]),
                            )
            for n in cutlass.range_constexpr(0, active_cols, 2):
                projections[n], projections[n + 1] = cute.arch.add_packed_f32x2(
                    (projections[n], projections[n + 1]),
                    (part[n], part[n + 1]),
                )

    @cute.jit
    def _tmem_factored_sums(self, shared: _Shared, tidx: Int32, lane: Int32):
        """Norms and pair sums of the factored extra rows via 8-lane warp shuffle."""
        K = self.key_dim
        W = self.window
        table = self.sums
        group = tidx // KEY_SPLITS
        split = lane % KEY_SPLITS
        base_lane = (lane // KEY_SPLITS) * KEY_SPLITS
        active_cols = 2 * W
        for i in cutlass.range_constexpr((2 * W + 15) // 16):
            row = i * 16 + group
            clamped_row = cutlass.min(row, Int32(2 * W - 1))
            part = cute.make_rmem_tensor((active_cols,), Float32)
            part.fill(0.0)
            for chunk in cutlass.range(K // 32, unroll=1):
                key0 = 32 * chunk + 4 * split
                vals = _lds_f32x4(shared.tile_addr + (clamped_row * K + key0) * 4)
                for within in cutlass.range_constexpr(4):
                    s = vals[within]
                    m_row = []
                    for vec in cutlass.range_constexpr(self.column_vectors):
                        offset = self._column_offset(chunk, within, split, 4 * vec)
                        if const_expr(4 * vec + 2 == active_cols):
                            m_row += _lds_f32x2(shared.columns_addr + offset * 4)
                        else:
                            m_row += _lds_f32x4(shared.columns_addr + offset * 4)
                    for n in cutlass.range_constexpr(0, active_cols, 2):
                        part[n], part[n + 1] = cute.arch.fma_packed_f32x2(
                            (s, s),
                            (m_row[n], m_row[n + 1]),
                            (part[n], part[n + 1]),
                        )
            # In-order 0..7 reduction across the 8 key splits matches _partial_sum.
            total = [part[c] for c in range(2 * W)]
            for s_idx in cutlass.range_constexpr(1, KEY_SPLITS):
                src = base_lane + Int32(s_idx)
                for c in cutlass.range_constexpr(2 * W):
                    other = _shfl_idx_f32(part[c], src)
                    total[c] = total[c] + other
            if split == 0:
                if row < W:
                    for t in cutlass.range_constexpr(W):
                        if row <= t:
                            shared.sums[table.query_key_pairs + t * W + row] = total[
                                W + t
                            ]
                            if row < t:
                                shared.sums[table.key_pairs + t * W + row] = total[t]
                            else:
                                shared.sums[table.key_norm + t] = total[t]
                elif row < 2 * W:
                    for t in cutlass.range_constexpr(W):
                        if row == W + t:
                            shared.sums[table.query_norm + t] = total[W + t]

    @cute.jit
    def _solve_window(self, shared: _Shared, channel: Int32, projections_in=None):
        """Corrections c_t and outputs out_t of one value channel, by forward substitution.

        ``projections_in`` is the channel's P row when the caller has it; None sums it from the partials.
        """
        W = self.window
        table = self.sums
        # P[channel, :]: the checkpoint seen through every decayed key and query.
        if const_expr(projections_in is not None):
            projections = [projections_in[c] for c in range(2 * W)]
        else:
            projections = [Float32(0.0) for _ in range(self.padded_columns)]
            for split in cutlass.range_constexpr(KEY_SPLITS):
                for vector in cutlass.range_constexpr(self.column_vectors):
                    offset = self._partial_offset(split, channel, 4 * vector)
                    partial = _lds_f32x4(shared.tile_addr + offset * 4)
                    for r in cutlass.range_constexpr(4):
                        projections[4 * vector + r] = (
                            projections[4 * vector + r] + partial[r]
                        )
        # Every load precedes the solve so the dependent chain runs without stalls.
        values = []
        key_scales = []
        query_scales = []
        betas = []
        correction_coeffs = []
        output_coeffs = []
        for t in cutlass.range_constexpr(W):
            values.append(
                shared.tokens[self.token_v + t * self.value_tile_rows + channel].to(
                    Float32
                )
            )
            key_scales.append(shared.sums[table.key_scale + t])
            query_scales.append(shared.sums[table.query_scale + t])
            betas.append(shared.sums[table.beta + t])
            correction_coeffs.append(
                [shared.sums[table.correction_coeffs + t * W + j] for j in range(t)]
            )
            output_coeffs.append(
                [shared.sums[table.output_coeffs + t * W + j] for j in range(t + 1)]
            )
        corrections = []
        outputs = []
        for t in cutlass.range_constexpr(W):
            residual = values[t] - key_scales[t] * projections[t]
            for j in cutlass.range_constexpr(t):
                residual = residual - correction_coeffs[t][j] * corrections[j]
            corrections.append(residual * betas[t])
            output = query_scales[t] * projections[W + t]
            for j in cutlass.range_constexpr(t + 1):
                output = output + output_coeffs[t][j] * corrections[j]
            outputs.append(output)
        return corrections, outputs


@functools.cache
def _compile(
    key_dim: int,
    value_dim: int,
    heads: int,
    window: int,
    value_tile_rows: int,
    capacity: int,
    state_dtype: torch.dtype,
    live_dtype: torch.dtype,
    slot_dtype: torch.dtype,
    bounded_gate: bool,
    factored: bool,
    beta_dtype: torch.dtype,
    param_dtype: torch.dtype,
    bias_dtype: torch.dtype,
    start_dtype: torch.dtype,
    index_dtype: torch.dtype,
    state_aligned_16b: bool,
):
    tokens = cute.sym_int()
    slots = cute.sym_int()
    batch = cute.sym_int()

    # Separate descriptors keep each token-row tensor's stride independent.
    def token_rows(dim):
        return make_fake_tensor(BFloat16, (tokens, heads, dim), divisibility=8)

    q = token_rows(key_dim)
    k = token_rows(key_dim)
    v = token_rows(value_dim)
    gate = token_rows(key_dim)
    out = token_rows(value_dim)
    beta = make_fake_tensor(_DTYPES[beta_dtype], (tokens, heads))
    a_log = make_fake_tensor(_DTYPES[param_dtype], (heads,))
    dt_bias = make_fake_tensor(_DTYPES[bias_dtype], (heads * key_dim,))
    state = make_fake_tensor(
        _DTYPES[state_dtype],
        (cute.sym_int(), heads, value_dim, key_dim),
        divisibility=8 if state_aligned_16b else 4,
    )
    correction = make_fake_tensor(Float32, (slots, heads, capacity, value_dim))
    normalized_key = make_fake_tensor(
        Float32, (slots, heads, capacity, key_dim), leading_dim=None
    )
    query_start_loc = make_fake_tensor(_DTYPES[start_dtype], (cute.sym_int(),))
    state_indices = make_fake_tensor(_DTYPES[index_dtype], (batch,))
    retained = fake_retained_arguments(
        state,
        correction,
        normalized_key,
        batch=batch,
        live_dtype=_DTYPES[live_dtype],
        slot_dtype=_DTYPES[slot_dtype],
    )
    kernel = RecoverSsmVerify(
        key_dim,
        value_dim,
        window,
        value_tile_rows,
        capacity,
        bounded_gate,
        factored,
        state_is_f32=(state_dtype == torch.float32),
        state_aligned_16b=state_aligned_16b,
    )
    return cute.compile(
        kernel,
        q,
        k,
        v,
        gate,
        beta,
        a_log,
        dt_bias,
        retained,
        correction,
        out,
        query_start_loc,
        state_indices,
        Float32(0.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def _value_tile_rows(batch: int, heads: int, window: int, value_dim: int) -> int:
    """GB300 choice: small grids want more CTAs, large ones less repeated token work."""
    pairs = batch * heads
    if window > 8:
        rows = 32
    elif window >= 4:
        rows = 32 if pairs <= 96 else 128
    elif pairs <= 36:
        rows = 32
    elif pairs <= 192:
        rows = 64
    else:
        rows = 128
    while value_dim % rows:
        rows //= 2
    return rows


def recoverssm_verify_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    checkpoint_state: torch.Tensor,
    retained_history,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    lower_bound: float | None,
    out: torch.Tensor,
) -> bool:
    """Whether this kernel can run inputs that already pass the shared validation.

    It checks only what this implementation adds: dtypes, shape limits, the
    gate's sign, and the alignment and strides its bulk copies and fixed
    descriptors need.
    """
    correction_cache = retained_history.correction
    key_dim, value_dim = q.shape[-1], v.shape[-1]
    floats = (torch.bfloat16, torch.float16, torch.float32)
    rows = (q, k, v, raw_g, out)
    return (
        all(x.dtype == torch.bfloat16 for x in rows)
        # The split verify kernel also uses a signed 32-bit page extent.
        and checkpoint_state.ndim == 4
        and checkpoint_state.shape[0] < (1 << 31)
        and checkpoint_state.dtype in (torch.float32, torch.bfloat16)
        and correction_cache.dtype == torch.float32
        and all(x.dtype in floats for x in (raw_beta, A_log, dt_bias))
        and A_log.stride(0) == 1
        and key_dim % 32 == 0
        and key_dim <= THREADS
        and value_dim % 32 == 0
        and 1 <= spec_query_len <= 16
        # Cumulative gates assume decay; a positive bound would overflow e^G.
        and (lower_bound is None or lower_bound <= 0)
        # Bulk copies need 16-byte aligned token rows and dense state tiles.
        and all(x.stride(1) % 8 == 0 and x.data_ptr() % 16 == 0 for x in rows)
        and checkpoint_state.stride()[2:] == (key_dim, 1)
        and checkpoint_state.stride(0) % 4 == 0
        and checkpoint_state.stride(1) % 4 == 0
        and checkpoint_state.data_ptr() % 16 == 0
        and all(
            x.dtype in (torch.int32, torch.int64) and x.stride(0) == 1
            for x in (
                query_start_loc,
                state_indices,
                retained_history.live_state_indices,
            )
        )
        and correction_cache.stride(3) == 1
    )


def recoverssm_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    checkpoint_state: torch.Tensor,
    retained_history,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Run the CuTe DSL verify; arguments and results match ``kda_recoverssm_verify``."""
    from tokenspeed_kernel.ops.attention.kda.vllm_recoverssm import (
        _validate_retained_request,
    )

    _validate_retained_request(
        retained_history,
        checkpoint_state,
        state_indices,
        query_start_loc,
        spec_query_len,
    )
    correction_cache = retained_history.correction
    _, total_tokens, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    if total_tokens == 0:
        return out
    if not recoverssm_verify_supported(
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        checkpoint_state,
        retained_history,
        query_start_loc,
        state_indices,
        spec_query_len,
        lower_bound,
        out,
    ):
        raise ValueError("CuTe DSL KDA verify cannot address these inputs")
    bounded = lower_bound is not None
    value_tile_rows = _value_tile_rows(
        state_indices.shape[0], heads, spec_query_len, value_dim
    )
    kernel = _compile(
        key_dim,
        value_dim,
        heads,
        spec_query_len,
        value_tile_rows,
        correction_cache.shape[2],
        checkpoint_state.dtype,
        retained_history.live_state_indices.dtype,
        retained_history.record_slots.dtype,
        bounded,
        bounded and spec_query_len * abs(lower_bound) <= FACTORED_DECAY,
        raw_beta.dtype,
        A_log.dtype,
        dt_bias.dtype,
        query_start_loc.dtype,
        state_indices.dtype,
        value_tile_rows == value_dim
        and spec_query_len >= 4
        and _tma_s0_supported(checkpoint_state),
    )
    kernel(
        q[0],
        k[0],
        v[0],
        raw_g[0],
        raw_beta[0],
        A_log,
        dt_bias.reshape(-1),
        retained_arguments(checkpoint_state, retained_history),
        correction_cache,
        out[0],
        query_start_loc,
        state_indices,
        float(lower_bound) if bounded else 0.0,
    )
    return out
