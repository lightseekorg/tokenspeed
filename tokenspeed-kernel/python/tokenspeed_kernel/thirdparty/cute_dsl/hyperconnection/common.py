# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PTX primitives adapted from the TensorRT-LLM gated residual projections."""

import cutlass
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


def _iv(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


def _asm(ret, args, text, constraints, loc, ip, side_effects=False):
    return llvm.inline_asm(
        ret,
        [_iv(a, loc, ip) for a in args],
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _asm4(args, text, constraints, loc, ip, side_effects=False):
    ty = T.i32()
    res = _asm(
        llvm.StructType.get_literal([ty] * 4),
        args,
        text,
        constraints,
        loc,
        ip,
        side_effects,
    )
    return [
        cutlass.Int32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4)
    ]


@dsl_user_op
def _ldg_v4(addr, pred, *, loc=None, ip=None):
    """16 bytes, or zeros where `pred` is 0 (nothing read)."""
    return _asm4(
        [cutlass.Int64(addr), cutlass.Int32(pred)],
        "{ .reg .pred p; setp.ne.b32 p, $5, 0; mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; "
        "mov.b32 $3, 0; @p ld.global.v4.b32 {$0, $1, $2, $3}, [$4]; }",
        "=r,=r,=r,=r,l,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _stg_v4(addr, pred, a, b, c, d, *, loc=None, ip=None):
    """16 bytes where `pred` is not 0."""
    _asm(
        T.i32(),
        [cutlass.Int64(addr), cutlass.Int32(pred)]
        + [cutlass.Int32(v) for v in (a, b, c, d)],
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.global.v4.b32 [$1], {$3, $4, $5, $6}; "
        "mov.u32 $0, 0; }",
        "=r,l,r,r,r,r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _bf16_lo(w, *, loc=None, ip=None):
    """The low bf16 of a word as fp32 (exact)."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Int32(w)],
            "{ .reg .b32 t; shl.b32 t, $1, 16; mov.b32 $0, t; }",
            "=f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _bf16_hi(w, *, loc=None, ip=None):
    """The high bf16 of a word as fp32 (exact)."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Int32(w)],
            "{ .reg .b32 t; and.b32 t, $1, 0xFFFF0000; mov.b32 $0, t; }",
            "=f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _bf16x2(lo, hi, *, loc=None, ip=None):
    """Two fp32 values rounded (RN) into one bf16x2 word, `lo` low."""
    return cutlass.Int32(
        _asm(
            T.i32(),
            [cutlass.Float32(hi), cutlass.Float32(lo)],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _fma(a, b, c, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b), cutlass.Float32(c)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_global_v8(addr, w, *, loc=None, ip=None):
    """One 32-byte `st.global.v8.b32` (sm_100+): a full sector."""
    _asm(
        T.i32(),
        [cutlass.Int64(addr)] + [cutlass.Int32(x) for x in w],
        "{ st.global.v8.b32 [$1], {$2, $3, $4, $5, $6, $7, $8, $9}; mov.u32 $0, 0; }",
        "=r,l" + ",r" * 8,
        loc,
        ip,
        side_effects=True,
    )
