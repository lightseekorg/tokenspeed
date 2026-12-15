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

"""In-tree CuTe DSL high-bandwidth retained-history fold kernels.

Preserves exact per-(v, k) chronological FP32 recurrence for BF16 state and
uses a pure-FP32 backward-suffix factored recurrence for FP32 state (for KDA
decays ``d in [0, 1]``, algebraically equivalent to chronological evaluation
with reassociated FP32 rounding order):
``P[k] = prod_t d[t, k]``, ``k_tilde[t, k] = k[t, k] * prod_{j>t} d[j, k]``,
``S_out[v, k] = fma.rn.f32(S0[v, k], P[k], sum_t u[t, v] * k_tilde[t, k])``,
overlapping ``S0`` loads with ``(u, k_tilde)`` accumulation on aligned vector
state while reducing FP32 shared-memory data by nearly a third.
"""

from __future__ import annotations

from functools import lru_cache

import cutlass
import torch
from cuda.bindings.driver import CUstream
from cutlass import Float32, Int32, Int64, Uint8, const_expr, cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from quack.compile_utils import make_fake_tensor

# Retained commit/prepare descriptor ABI (KDA_RETAINED_COMMIT_DESCRIPTOR_COLUMNS).
_DESCRIPTOR_COLUMNS = 13
_QKV_RING = 0
_CONV = 1
_PAGES = 2
_QKV_RING_ROW_STRIDE = 3
_CONV_PAGE_STRIDE = 4
_CONV_CHANNEL_STRIDE = 5
_CONV_TAP_STRIDE = 6
_STATE = 7
_STATE_PAGE_STRIDE = 8
_STATE_HEAD_STRIDE = 9
_STATE_VALUE_STRIDE = 10
_STATE_KEY_STRIDE = 11
_QKV_RING_SLOT_STRIDE = 12
_QKV_RING_HISTORY = 3

_THREADS = 128
_PREP_THREADS = 128
_DIM = 128
_RPT = 4
_MIN_BLOCKS = 4
_PREP_MIN_BLOCKS = 4
_MAX_GRID_X = (1 << 31) - 1
_MAX_GRID_YZ = 65535

_INT_DTYPES = {
    torch.int32: Int32,
    torch.int64: Int64,
}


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


@dsl_user_op
def _ptr_to_i64(tensor, *, loc=None, ip=None) -> Int64:
    return Int64(llvm.ptrtoint(T.i64(), tensor.iterator.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def _smem_addr(tensor, *, loc=None, ip=None) -> Int32:
    return Int32(llvm.ptrtoint(T.i32(), tensor.iterator.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def _ldg_u64(byte_addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [Int64(byte_addr)],
            "ld.global.nc.u64 $0, [$1];",
            "=l,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _ldg_i64(byte_addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [Int64(byte_addr)],
            "ld.global.nc.s64 $0, [$1];",
            "=l,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _ldg_i32(byte_addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int64(byte_addr)],
            "ld.global.nc.s32 $0, [$1];",
            "=r,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _ldg_u8(byte_addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int64(byte_addr)],
            "{ .reg .u32 v; ld.global.nc.u8 v, [$1]; mov.u32 $0, v; }",
            "=r,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _ldg_u16(byte_addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int64(byte_addr)],
            "{ .reg .u16 v; ld.global.nc.u16 v, [$1]; cvt.u32.u16 $0, v; }",
            "=r,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _stg_u16(byte_addr: Int64, val: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(byte_addr), Int32(val)],
        "{ .reg .u16 v; cvt.u16.u32 v, $1; st.global.u16 [$0], v; }",
        "l,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _stg_i32(byte_addr: Int64, val: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(byte_addr), Int32(val)],
        "st.global.s32 [$0], $1;",
        "l,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _ldg_f32_cs(byte_addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Int64(byte_addr)],
            "ld.global.cs.f32 $0, [$1];",
            "=f,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _stg_f32_cs(byte_addr: Int64, val: Float32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(byte_addr), Float32(val)],
        "st.global.cs.f32 [$0], $1;",
        "l,f,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _ldg_bf16_cs(byte_addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Int64(byte_addr)],
            "{ .reg .b16 h; .reg .b32 w; "
            "ld.global.cs.b16 h, [$1]; cvt.u32.u16 w, h; shl.b32 $0, w, 16; }",
            "=f,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _stg_bf16_cs(byte_addr: Int64, val: Float32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(byte_addr), Float32(val)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.cs.b16 [$0], h; }",
        "l,f,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _ldg_f32x4_cs(byte_addr: Int64, *, loc=None, ip=None):
    v = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(byte_addr)],
        "ld.global.cs.v4.f32 {$0,$1,$2,$3}, [$4];",
        "=f,=f,=f,=f,l",
        True,
        loc,
        ip,
    )
    return [
        Float32(llvm.extractvalue(T.f32(), v, [i], loc=loc, ip=ip)) for i in range(4)
    ]


@dsl_user_op
def _stg_f32x4_cs(byte_addr: Int64, vals, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(byte_addr)] + [Float32(x) for x in vals],
        "st.global.cs.v4.f32 [$0], {$1,$2,$3,$4};",
        "l,f,f,f,f,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _ldg_bf16x4_cs(byte_addr: Int64, *, loc=None, ip=None):
    v = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(byte_addr)],
        "{ .reg .b32 w0, w1; "
        "ld.global.cs.v2.b32 {w0, w1}, [$4]; "
        "shl.b32 $0, w0, 16; and.b32 $1, w0, 0xffff0000; "
        "shl.b32 $2, w1, 16; and.b32 $3, w1, 0xffff0000; }",
        "=f,=f,=f,=f,l",
        True,
        loc,
        ip,
    )
    return [
        Float32(llvm.extractvalue(T.f32(), v, [i], loc=loc, ip=ip)) for i in range(4)
    ]


@dsl_user_op
def _stg_bf16x4_cs(byte_addr: Int64, vals, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(byte_addr)] + [Float32(x) for x in vals],
        "{ .reg .b32 w0, w1; "
        "cvt.rn.bf16x2.f32 w0, $2, $1; "
        "cvt.rn.bf16x2.f32 w1, $4, $3; "
        "st.global.cs.v2.b32 [$0], {w0, w1}; }",
        "l,f,f,f,f,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _ldg_b32x2_cs(byte_addr: Int64, *, loc=None, ip=None):
    v = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(byte_addr)],
        "ld.global.cs.v2.b32 {$0,$1}, [$2];",
        "=r,=r,l",
        True,
        loc,
        ip,
    )
    return [
        Int32(llvm.extractvalue(T.i32(), v, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), v, [1], loc=loc, ip=ip)),
    ]


@dsl_user_op
def _stg_b32x2_cs(byte_addr: Int64, vals, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(byte_addr), Int32(vals[0]), Int32(vals[1])],
        "st.global.cs.v2.b32 [$0], {$1,$2};",
        "l,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _ldg_b16_cs(byte_addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int64(byte_addr)],
            "{ .reg .b16 h; ld.global.cs.b16 h, [$1]; cvt.u32.u16 $0, h; }",
            "=r,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _stg_b16_cs(byte_addr: Int64, val: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(byte_addr), Int32(val)],
        "{ .reg .b16 h; cvt.u16.u32 h, $1; st.global.cs.b16 [$0], h; }",
        "l,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _ldg_b32_cs(byte_addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int64(byte_addr)],
            "ld.global.cs.b32 $0, [$1];",
            "=r,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _stg_b32_cs(byte_addr: Int64, val: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(byte_addr), Int32(val)],
        "st.global.cs.b32 [$0], $1;",
        "l,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _sts_f32(byte_addr: Int32, val: Float32, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(byte_addr), Float32(val)],
        "st.shared.f32 [$0], $1;",
        "r,f,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _sts_f32x4(byte_addr: Int32, vals, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(byte_addr)] + [Float32(x) for x in vals],
        "st.shared.v4.f32 [$0], {$1,$2,$3,$4};",
        "r,f,f,f,f,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _lds_f32x4(byte_addr: Int32, *, loc=None, ip=None):
    v = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int32(byte_addr)],
        "ld.shared.v4.f32 {$0,$1,$2,$3}, [$4];",
        "=f,=f,=f,=f,r",
        True,
        loc,
        ip,
    )
    return [
        Float32(llvm.extractvalue(T.f32(), v, [i], loc=loc, ip=ip)) for i in range(4)
    ]


@dsl_user_op
def _sts_i32(byte_addr: Int32, val: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(byte_addr), Int32(val)],
        "st.shared.s32 [$0], $1;",
        "r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _lds_i32(byte_addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int32(byte_addr)],
            "ld.shared.s32 $0, [$1];",
            "=r,r",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _vote_ballot(pred: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int32(pred)],
            "{ .reg .pred p; setp.ne.s32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xffffffff; }",
            "=r,r",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _bar_red_or(pred: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int32(pred)],
            "{ .reg .pred %p, %q; "
            "setp.ne.s32 %p, $1, 0; "
            "bar.red.or.pred %q, 0, %p; "
            "selp.s32 $0, 1, 0, %q; }",
            "=r,r,~{memory}",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _ctz32(val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int32(val)],
            "{ .reg .b32 r; brev.b32 r, $1; clz.b32 $0, r; }",
            "=r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _fma(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(a), Float32(b), Float32(c)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            False,
            loc,
            ip,
        )
    )


@cute.jit
def _load_idx_raw(base_byte: Int64, index: Int64, elem_bytes: cutlass.Constexpr[int]):
    if const_expr(elem_bytes == 4):
        return _ldg_i32(base_byte + index * Int64(4))
    return _ldg_i64(base_byte + index * Int64(8))


@cute.jit
def _load_idx(
    base_byte: Int64, index: Int64, elem_bytes: cutlass.Constexpr[int]
) -> Int64:
    if const_expr(elem_bytes == 4):
        return Int64(_ldg_i32(base_byte + index * Int64(4)))
    return _ldg_i64(base_byte + index * Int64(8))


@cute.jit
def _load_state_vec4(addr: Int64, state_bytes: cutlass.Constexpr[int]):
    if const_expr(state_bytes == 2):
        return _ldg_bf16x4_cs(addr)
    return _ldg_f32x4_cs(addr)


@cute.jit
def _store_state_vec4(addr: Int64, vals, state_bytes: cutlass.Constexpr[int]):
    if const_expr(state_bytes == 2):
        _stg_bf16x4_cs(addr, vals)
    else:
        _stg_f32x4_cs(addr, vals)


@cute.jit
def _load_state_scalar4(
    row_byte: Int64,
    k_start: Int64,
    key_stride_b: Int64,
    state_bytes: cutlass.Constexpr[int],
):
    out = []
    for i in cutlass.range_constexpr(4):
        addr = row_byte + (k_start + Int64(i)) * key_stride_b
        if const_expr(state_bytes == 2):
            out.append(_ldg_bf16_cs(addr))
        else:
            out.append(_ldg_f32_cs(addr))
    return out


@cute.jit
def _store_state_scalar4(
    row_byte: Int64,
    k_start: Int64,
    key_stride_b: Int64,
    vals,
    state_bytes: cutlass.Constexpr[int],
):
    for i in cutlass.range_constexpr(4):
        addr = row_byte + (k_start + Int64(i)) * key_stride_b
        if const_expr(state_bytes == 2):
            _stg_bf16_cs(addr, vals[i])
        else:
            _stg_f32_cs(addr, vals[i])


@cute.jit
def _ring_row(row: Int32, ring_rows: cutlass.Constexpr[int]) -> Int32:
    r = row
    if r >= Int32(ring_rows):
        r = r - Int32(ring_rows)
    if r < Int32(0):
        r = r + Int32(ring_rows)
    return r


@cute.jit
def _fold_head_dim128(
    tid: Int32,
    sbuf_base: Int32,
    src_head_byte: Int64,
    dst_head_byte: Int64,
    val_stride: Int64,
    key_stride: Int64,
    u_h_byte: Int64,
    k_h_byte: Int64,
    d_h_byte: Int64,
    u_t_bytes: Int64,
    k_t_bytes: Int64,
    d_t_bytes: Int64,
    count: Int32,
    capacity: cutlass.Constexpr[int],
    state_bytes: cutlass.Constexpr[int],
    threads: cutlass.Constexpr[int] = _THREADS,
    allow_zero_copy: cutlass.Constexpr[bool] = True,
    prefetch_rows: cutlass.Constexpr[int] = _RPT,
):
    """Fold ``count`` retained records into one 128x128 head."""
    if const_expr(state_bytes == 4 and threads != _DIM):
        raise ValueError(
            f"FP32 factored fold requires threads == {_DIM}, got {threads}"
        )
    if const_expr(state_bytes == 4 and (prefetch_rows < 0 or prefetch_rows > _RPT)):
        raise ValueError(f"prefetch_rows must be in [0, {_RPT}], got {prefetch_rows}")
    su_base = sbuf_base
    sk_base = sbuf_base + Int32(capacity * _DIM * 4)
    sd_base = sbuf_base + Int32(2 * capacity * _DIM * 4)
    k_group = tid % Int32(32)
    v_lane = tid // Int32(32)
    v_lanes = const_expr(threads // 32)
    v_step = const_expr(v_lanes * _RPT)
    k_smem_off = k_group * Int32(16)
    row_bytes = val_stride * Int64(state_bytes)
    key_stride_b = key_stride * Int64(state_bytes)
    align_mask = Int64(15) if const_expr(state_bytes == 4) else Int64(7)
    fast_vec = (
        (key_stride == Int64(1))
        & ((src_head_byte & align_mask) == Int64(0))
        & ((dst_head_byte & align_mask) == Int64(0))
        & ((row_bytes & align_mask) == Int64(0))
    )

    if const_expr(allow_zero_copy) and count == Int32(0):
        if fast_vec:
            k_byte_off = Int64(k_group * Int32(4 * state_bytes))
            v0 = Int32(0)
            while v0 < Int32(_DIM):
                vr_base = v0 + v_lane * Int32(_RPT)
                if const_expr(state_bytes == 2):
                    raw = []
                    for r in cutlass.range_constexpr(_RPT):
                        raw.append(
                            _ldg_b32x2_cs(
                                src_head_byte
                                + Int64(vr_base + Int32(r)) * row_bytes
                                + k_byte_off
                            )
                        )
                    for r in cutlass.range_constexpr(_RPT):
                        _stg_b32x2_cs(
                            dst_head_byte
                            + Int64(vr_base + Int32(r)) * row_bytes
                            + k_byte_off,
                            raw[r],
                        )
                else:
                    raw = []
                    for r in cutlass.range_constexpr(_RPT):
                        raw.append(
                            _ldg_f32x4_cs(
                                src_head_byte
                                + Int64(vr_base + Int32(r)) * row_bytes
                                + k_byte_off
                            )
                        )
                    for r in cutlass.range_constexpr(_RPT):
                        _stg_f32x4_cs(
                            dst_head_byte
                            + Int64(vr_base + Int32(r)) * row_bytes
                            + k_byte_off,
                            raw[r],
                        )
                v0 = v0 + Int32(v_step)
        else:
            k_start = Int64(k_group * Int32(4))
            v0 = Int32(0)
            while v0 < Int32(_DIM):
                vr_base = v0 + v_lane * Int32(_RPT)
                for r in cutlass.range_constexpr(_RPT):
                    src_row = src_head_byte + Int64(vr_base + Int32(r)) * row_bytes
                    dst_row = dst_head_byte + Int64(vr_base + Int32(r)) * row_bytes
                    for i in cutlass.range_constexpr(4):
                        k_off = (k_start + Int64(i)) * key_stride_b
                        if const_expr(state_bytes == 2):
                            _stg_b16_cs(dst_row + k_off, _ldg_b16_cs(src_row + k_off))
                        else:
                            _stg_b32_cs(dst_row + k_off, _ldg_b32_cs(src_row + k_off))
                v0 = v0 + Int32(v_step)
    else:
        vecs_per_row = const_expr(_DIM // 4)
        rows_per_step = const_expr(threads // vecs_per_row)
        col_vec = tid % Int32(vecs_per_row)
        row_lane = tid // Int32(vecs_per_row)
        col_bytes = Int64(col_vec * Int32(16))
        col_sbytes = col_vec * Int32(16)

        if const_expr(state_bytes == 4):
            t = row_lane
            while t < count:
                t64 = Int64(t)
                s_off = t * Int32(_DIM * 4) + col_sbytes
                _sts_f32x4(
                    su_base + s_off,
                    _ldg_f32x4_cs(u_h_byte + t64 * u_t_bytes + col_bytes),
                )
                t = t + Int32(rows_per_step)

            # Pure-FP32 backward suffix pass: each of the 128 threads owns one key
            # channel k=tid, computing k_tilde[t, k] = k[t, k] * prod_{j>t} d[j, k]
            # and P[k] = prod_t d[t, k]. High-occupancy launches (prefetch_rows < _RPT)
            # use 2-way suffix unrolling to stay within the tighter register budget.
            tid_b = Int64(tid * Int32(4))
            tid_sb = tid * Int32(4)
            suffix = Float32(1.0)
            tb = count - Int32(1)
            if const_expr(prefetch_rows == _RPT):
                while tb >= Int32(3):
                    t0 = Int64(tb)
                    k0v = _ldg_f32_cs(k_h_byte + t0 * k_t_bytes + tid_b)
                    d0v = _ldg_f32_cs(d_h_byte + t0 * d_t_bytes + tid_b)
                    k1v = _ldg_f32_cs(k_h_byte + (t0 - Int64(1)) * k_t_bytes + tid_b)
                    d1v = _ldg_f32_cs(d_h_byte + (t0 - Int64(1)) * d_t_bytes + tid_b)
                    k2v = _ldg_f32_cs(k_h_byte + (t0 - Int64(2)) * k_t_bytes + tid_b)
                    d2v = _ldg_f32_cs(d_h_byte + (t0 - Int64(2)) * d_t_bytes + tid_b)
                    k3v = _ldg_f32_cs(k_h_byte + (t0 - Int64(3)) * k_t_bytes + tid_b)
                    d3v = _ldg_f32_cs(d_h_byte + (t0 - Int64(3)) * d_t_bytes + tid_b)
                    _sts_f32(sk_base + tb * Int32(_DIM * 4) + tid_sb, k0v * suffix)
                    suffix = suffix * d0v
                    _sts_f32(
                        sk_base + (tb - Int32(1)) * Int32(_DIM * 4) + tid_sb,
                        k1v * suffix,
                    )
                    suffix = suffix * d1v
                    _sts_f32(
                        sk_base + (tb - Int32(2)) * Int32(_DIM * 4) + tid_sb,
                        k2v * suffix,
                    )
                    suffix = suffix * d2v
                    _sts_f32(
                        sk_base + (tb - Int32(3)) * Int32(_DIM * 4) + tid_sb,
                        k3v * suffix,
                    )
                    suffix = suffix * d3v
                    tb = tb - Int32(4)
                if tb == Int32(2):
                    k2v = _ldg_f32_cs(k_h_byte + Int64(2) * k_t_bytes + tid_b)
                    d2v = _ldg_f32_cs(d_h_byte + Int64(2) * d_t_bytes + tid_b)
                    k1v = _ldg_f32_cs(k_h_byte + k_t_bytes + tid_b)
                    d1v = _ldg_f32_cs(d_h_byte + d_t_bytes + tid_b)
                    k0v = _ldg_f32_cs(k_h_byte + tid_b)
                    d0v = _ldg_f32_cs(d_h_byte + tid_b)
                    _sts_f32(sk_base + Int32(2 * _DIM * 4) + tid_sb, k2v * suffix)
                    suffix = suffix * d2v
                    _sts_f32(sk_base + Int32(_DIM * 4) + tid_sb, k1v * suffix)
                    suffix = suffix * d1v
                    _sts_f32(sk_base + tid_sb, k0v * suffix)
                    suffix = suffix * d0v
                elif tb == Int32(1):
                    k1v = _ldg_f32_cs(k_h_byte + k_t_bytes + tid_b)
                    d1v = _ldg_f32_cs(d_h_byte + d_t_bytes + tid_b)
                    k0v = _ldg_f32_cs(k_h_byte + tid_b)
                    d0v = _ldg_f32_cs(d_h_byte + tid_b)
                    _sts_f32(sk_base + Int32(_DIM * 4) + tid_sb, k1v * suffix)
                    suffix = suffix * d1v
                    _sts_f32(sk_base + tid_sb, k0v * suffix)
                    suffix = suffix * d0v
                elif tb == Int32(0):
                    k0v = _ldg_f32_cs(k_h_byte + tid_b)
                    d0v = _ldg_f32_cs(d_h_byte + tid_b)
                    _sts_f32(sk_base + tid_sb, k0v * suffix)
                    suffix = suffix * d0v
            else:
                while tb >= Int32(1):
                    t0 = Int64(tb)
                    k0v = _ldg_f32_cs(k_h_byte + t0 * k_t_bytes + tid_b)
                    d0v = _ldg_f32_cs(d_h_byte + t0 * d_t_bytes + tid_b)
                    k1v = _ldg_f32_cs(k_h_byte + (t0 - Int64(1)) * k_t_bytes + tid_b)
                    d1v = _ldg_f32_cs(d_h_byte + (t0 - Int64(1)) * d_t_bytes + tid_b)
                    _sts_f32(sk_base + tb * Int32(_DIM * 4) + tid_sb, k0v * suffix)
                    suffix = suffix * d0v
                    _sts_f32(
                        sk_base + (tb - Int32(1)) * Int32(_DIM * 4) + tid_sb,
                        k1v * suffix,
                    )
                    suffix = suffix * d1v
                    tb = tb - Int32(2)
                if tb == Int32(0):
                    k0v = _ldg_f32_cs(k_h_byte + tid_b)
                    d0v = _ldg_f32_cs(d_h_byte + tid_b)
                    _sts_f32(sk_base + tid_sb, k0v * suffix)
                    suffix = suffix * d0v
            _sts_f32(sd_base + tid_sb, suffix)

            if fast_vec:
                k_byte_off = Int64(k_group * Int32(4 * state_bytes))
                vr_base0 = v_lane * Int32(_RPT)
                s0_pre = []
                for r in cutlass.range_constexpr(prefetch_rows):
                    s0_pre.append(
                        _ldg_f32x4_cs(
                            src_head_byte
                            + Int64(vr_base0 + Int32(r)) * row_bytes
                            + k_byte_off
                        )
                    )
                cute.arch.sync_threads()

                v0 = Int32(0)
                while v0 < Int32(_DIM):
                    vr_base = v0 + v_lane * Int32(_RPT)
                    v_smem_base = vr_base * Int32(4)
                    if v0 > Int32(0):
                        s0_pre = []
                        for r in cutlass.range_constexpr(prefetch_rows):
                            s0_pre.append(
                                _ldg_f32x4_cs(
                                    src_head_byte
                                    + Int64(vr_base + Int32(r)) * row_bytes
                                    + k_byte_off
                                )
                            )
                    acc = []
                    for r in cutlass.range_constexpr(_RPT):
                        acc.append(
                            [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                        )
                    for t in range(count):
                        tk_base = t * Int32(_DIM * 4) + k_smem_off
                        tu_base = su_base + t * Int32(_DIM * 4) + v_smem_base
                        k0 = _lds_f32x4(sk_base + tk_base)
                        u4 = _lds_f32x4(tu_base)
                        for r in cutlass.range_constexpr(_RPT):
                            uv = u4[r]
                            rv = acc[r]
                            acc[r] = [
                                _fma(uv, k0[0], rv[0]),
                                _fma(uv, k0[1], rv[1]),
                                _fma(uv, k0[2], rv[2]),
                                _fma(uv, k0[3], rv[3]),
                            ]
                    s0_rem = []
                    for r in cutlass.range_constexpr(_RPT - prefetch_rows):
                        s0_rem.append(
                            _ldg_f32x4_cs(
                                src_head_byte
                                + Int64(vr_base + Int32(r + prefetch_rows)) * row_bytes
                                + k_byte_off
                            )
                        )
                    p0 = _lds_f32x4(sd_base + k_smem_off)
                    s0_all = [*s0_pre, *s0_rem]
                    for r in cutlass.range_constexpr(_RPT):
                        sv = s0_all[r]
                        rv = acc[r]
                        _store_state_vec4(
                            dst_head_byte
                            + Int64(vr_base + Int32(r)) * row_bytes
                            + k_byte_off,
                            [
                                _fma(sv[0], p0[0], rv[0]),
                                _fma(sv[1], p0[1], rv[1]),
                                _fma(sv[2], p0[2], rv[2]),
                                _fma(sv[3], p0[3], rv[3]),
                            ],
                            state_bytes,
                        )
                    v0 = v0 + Int32(v_step)
            else:
                cute.arch.sync_threads()
                k_start = Int64(k_group * Int32(4))
                v0 = Int32(0)
                while v0 < Int32(_DIM):
                    vr_base = v0 + v_lane * Int32(_RPT)
                    v_smem_base = vr_base * Int32(4)
                    acc = []
                    for r in cutlass.range_constexpr(_RPT):
                        acc.append(
                            [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                        )
                    for t in range(count):
                        tk_base = t * Int32(_DIM * 4) + k_smem_off
                        tu_base = su_base + t * Int32(_DIM * 4) + v_smem_base
                        k0 = _lds_f32x4(sk_base + tk_base)
                        u4 = _lds_f32x4(tu_base)
                        for r in cutlass.range_constexpr(_RPT):
                            uv = u4[r]
                            rv = acc[r]
                            acc[r] = [
                                _fma(uv, k0[0], rv[0]),
                                _fma(uv, k0[1], rv[1]),
                                _fma(uv, k0[2], rv[2]),
                                _fma(uv, k0[3], rv[3]),
                            ]
                    p0 = _lds_f32x4(sd_base + k_smem_off)
                    for r in cutlass.range_constexpr(_RPT):
                        sv = _load_state_scalar4(
                            src_head_byte + Int64(vr_base + Int32(r)) * row_bytes,
                            k_start,
                            key_stride_b,
                            state_bytes,
                        )
                        rv = acc[r]
                        _store_state_scalar4(
                            dst_head_byte + Int64(vr_base + Int32(r)) * row_bytes,
                            k_start,
                            key_stride_b,
                            [
                                _fma(sv[0], p0[0], rv[0]),
                                _fma(sv[1], p0[1], rv[1]),
                                _fma(sv[2], p0[2], rv[2]),
                                _fma(sv[3], p0[3], rv[3]),
                            ],
                            state_bytes,
                        )
                    v0 = v0 + Int32(v_step)
        else:
            t = row_lane
            while t < count:
                t64 = Int64(t)
                s_off = t * Int32(_DIM * 4) + col_sbytes
                _sts_f32x4(
                    su_base + s_off,
                    _ldg_f32x4_cs(u_h_byte + t64 * u_t_bytes + col_bytes),
                )
                _sts_f32x4(
                    sk_base + s_off,
                    _ldg_f32x4_cs(k_h_byte + t64 * k_t_bytes + col_bytes),
                )
                _sts_f32x4(
                    sd_base + s_off,
                    _ldg_f32x4_cs(d_h_byte + t64 * d_t_bytes + col_bytes),
                )
                t = t + Int32(rows_per_step)

            if fast_vec:
                k_byte_off = Int64(k_group * Int32(4 * state_bytes))
                vr_base0 = v_lane * Int32(_RPT)
                acc = []
                for r in cutlass.range_constexpr(_RPT):
                    acc.append(
                        _load_state_vec4(
                            src_head_byte
                            + Int64(vr_base0 + Int32(r)) * row_bytes
                            + k_byte_off,
                            state_bytes,
                        )
                    )
                cute.arch.sync_threads()

                v0 = Int32(0)
                while v0 < Int32(_DIM):
                    vr_base = v0 + v_lane * Int32(_RPT)
                    v_smem_base = vr_base * Int32(4)
                    if v0 > Int32(0):
                        acc = []
                        for r in cutlass.range_constexpr(_RPT):
                            acc.append(
                                _load_state_vec4(
                                    src_head_byte
                                    + Int64(vr_base + Int32(r)) * row_bytes
                                    + k_byte_off,
                                    state_bytes,
                                )
                            )
                    for t in range(count):
                        tk_base = t * Int32(_DIM * 4) + k_smem_off
                        tu_base = su_base + t * Int32(_DIM * 4) + v_smem_base
                        k0 = _lds_f32x4(sk_base + tk_base)
                        d0 = _lds_f32x4(sd_base + tk_base)
                        u4 = _lds_f32x4(tu_base)
                        for r in cutlass.range_constexpr(_RPT):
                            uv = u4[r]
                            rv = acc[r]
                            acc[r] = [
                                _fma(uv, k0[0], rv[0] * d0[0]),
                                _fma(uv, k0[1], rv[1] * d0[1]),
                                _fma(uv, k0[2], rv[2] * d0[2]),
                                _fma(uv, k0[3], rv[3] * d0[3]),
                            ]
                    for r in cutlass.range_constexpr(_RPT):
                        _store_state_vec4(
                            dst_head_byte
                            + Int64(vr_base + Int32(r)) * row_bytes
                            + k_byte_off,
                            acc[r],
                            state_bytes,
                        )
                    v0 = v0 + Int32(v_step)
            else:
                cute.arch.sync_threads()
                k_start = Int64(k_group * Int32(4))
                v0 = Int32(0)
                while v0 < Int32(_DIM):
                    vr_base = v0 + v_lane * Int32(_RPT)
                    v_smem_base = vr_base * Int32(4)
                    acc = []
                    for r in cutlass.range_constexpr(_RPT):
                        acc.append(
                            _load_state_scalar4(
                                src_head_byte + Int64(vr_base + Int32(r)) * row_bytes,
                                k_start,
                                key_stride_b,
                                state_bytes,
                            )
                        )
                    for t in range(count):
                        tk_base = t * Int32(_DIM * 4) + k_smem_off
                        tu_base = su_base + t * Int32(_DIM * 4) + v_smem_base
                        k0 = _lds_f32x4(sk_base + tk_base)
                        d0 = _lds_f32x4(sd_base + tk_base)
                        u4 = _lds_f32x4(tu_base)
                        for r in cutlass.range_constexpr(_RPT):
                            uv = u4[r]
                            rv = acc[r]
                            acc[r] = [
                                _fma(uv, k0[0], rv[0] * d0[0]),
                                _fma(uv, k0[1], rv[1] * d0[1]),
                                _fma(uv, k0[2], rv[2] * d0[2]),
                                _fma(uv, k0[3], rv[3] * d0[3]),
                            ]
                    for r in cutlass.range_constexpr(_RPT):
                        _store_state_scalar4(
                            dst_head_byte + Int64(vr_base + Int32(r)) * row_bytes,
                            k_start,
                            key_stride_b,
                            acc[r],
                            state_bytes,
                        )
                    v0 = v0 + Int32(v_step)


class retained_batched_commit:
    """Single-launch CuTe DSL retained batched commit (symbol keeps 'retained_batched_commit')."""

    def __init__(
        self,
        *,
        heads: int,
        capacity: int,
        window: int,
        state_bytes: int,
        conv_bytes: int,
        group_bytes: int,
        read_bytes: int,
        write_bytes: int,
        accepted_bytes: int,
        start_bytes: int,
        record_slot_bytes: int,
        request_slot_bytes: int,
    ):
        self.heads = heads
        self.capacity = capacity
        self.window = window
        self.state_bytes = state_bytes
        self.conv_bytes = conv_bytes
        self.group_bytes = group_bytes
        self.read_bytes = read_bytes
        self.write_bytes = write_bytes
        self.accepted_bytes = accepted_bytes
        self.start_bytes = start_bytes
        self.record_slot_bytes = record_slot_bytes
        self.request_slot_bytes = request_slot_bytes
        self.threads = _THREADS
        # 6 CTAs/SM * 128 threads allows up to 80 regs/thread (0 local-memory spills).
        # FP32 uses factored SMEM ((2*C+1)*512B + 384B), fitting 6 CTAs/SM up to C=24.
        self.min_blocks = (
            6 if capacity <= (24 if state_bytes == 4 else 16) else _MIN_BLOCKS
        )
        self.smem_elems = (
            2 * capacity + 1 if state_bytes == 4 else 3 * capacity
        ) * _DIM
        # smem_elems * 4B + 16B warp ballot scratch + alignment slack.
        self.smem_bytes = self.smem_elems * 4 + 384

    @cute.jit
    def __call__(
        self,
        descriptors: cute.Tensor,
        groups: cute.Tensor,
        reads: cute.Tensor,
        writes: cute.Tensor,
        accepted: cute.Tensor,
        starts: cute.Tensor,
        record_slots: cute.Tensor,
        request_slots: cute.Tensor,
        request_stopped: cute.Tensor,
        snapshot: cute.Tensor,
        retained_slot_state: cute.Tensor,
        correction: cute.Tensor,
        retained_key: cute.Tensor,
        retained_decay: cute.Tensor,
        batch: Int64,
        layers: Int64,
        group_count: Int64,
        record_slot_count: Int64,
        stopped_count: Int64,
        publishers: Int64,
        stream: CUstream,
    ):
        total_blocks = Int32(publishers + layers * Int64(self.heads))
        self.retained_batched_commit_kernel(
            descriptors,
            groups,
            reads,
            writes,
            accepted,
            starts,
            record_slots,
            request_slots,
            request_stopped,
            snapshot,
            retained_slot_state,
            correction,
            retained_key,
            retained_decay,
            batch,
            layers,
            group_count,
            Int64(reads.stride[0]),
            Int64(reads.stride[1]),
            Int64(writes.stride[0]),
            Int64(writes.stride[1]),
            Int64(accepted.stride[0]),
            Int64(starts.stride[0]),
            Int64(record_slots.stride[0]),
            record_slot_count,
            Int64(request_slots.stride[0]),
            Int64(retained_slot_state.stride[0]),
            stopped_count,
            Int64(request_stopped.stride[0]),
            Int64(correction.stride[0]),
            Int64(correction.stride[1]),
            Int64(correction.stride[2]),
            Int64(correction.stride[3]),
            Int64(retained_key.stride[0]),
            Int64(retained_key.stride[1]),
            Int64(retained_key.stride[2]),
            Int64(retained_key.stride[3]),
            Int64(retained_decay.stride[0]),
            Int64(retained_decay.stride[1]),
            Int64(retained_decay.stride[2]),
            Int64(retained_decay.stride[3]),
            publishers,
        ).launch(
            grid=[total_blocks, 1, 1],
            block=[self.threads, 1, 1],
            smem=self.smem_bytes,
            stream=stream,
            min_blocks_per_mp=self.min_blocks,
        )

    @cute.kernel
    def retained_batched_commit_kernel(
        self,
        descriptors,
        groups,
        reads,
        writes,
        accepted,
        starts,
        record_slots,
        request_slots,
        request_stopped,
        snapshot,
        retained_slot_state,
        correction,
        retained_key,
        retained_decay,
        batch: Int64,
        layers: Int64,
        group_count: Int64,
        read_group_stride: Int64,
        read_row_stride: Int64,
        write_group_stride: Int64,
        write_row_stride: Int64,
        accepted_stride: Int64,
        query_stride: Int64,
        record_slot_stride: Int64,
        record_slot_count: Int64,
        request_slot_stride: Int64,
        state_stride: Int64,
        stopped_count: Int64,
        stopped_stride: Int64,
        u_s0: Int64,
        u_s1: Int64,
        u_s2: Int64,
        u_s3: Int64,
        k_s0: Int64,
        k_s1: Int64,
        k_s2: Int64,
        k_s3: Int64,
        d_s0: Int64,
        d_s1: Int64,
        d_s2: Int64,
        d_s3: Int64,
        publishers: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        program, _, _ = cute.arch.block_idx()
        program64 = Int64(program)
        tid64 = Int64(tid)

        qslots_base = _ptr_to_i64(request_slots)
        stopped_base = _ptr_to_i64(request_stopped)
        ring_rows = const_expr(self.window + _QKV_RING_HISTORY)

        smem = cutlass.memory.SmemAllocator()
        sbuf = smem.allocate_tensor(
            Float32, cute.make_layout((self.smem_elems,)), byte_alignment=128
        )
        warps = const_expr(self.threads // 32)
        sw = smem.allocate_tensor(Int32, cute.make_layout((warps,)), byte_alignment=16)
        sbuf_base = _smem_addr(sbuf)
        sw_base = _smem_addr(sw)

        if program64 < publishers:
            desc_base = _ptr_to_i64(descriptors)
            groups_base = _ptr_to_i64(groups)
            reads_base = _ptr_to_i64(reads)
            writes_base = _ptr_to_i64(writes)
            acc_base = _ptr_to_i64(accepted)
            starts_base = _ptr_to_i64(starts)
            rslots_base = _ptr_to_i64(record_slots)
            snap_base = _ptr_to_i64(snapshot)
            slot_state_base = _ptr_to_i64(retained_slot_state)

            lane_id = tid & Int32(31)
            warp_id = tid >> Int32(5)
            row64 = program64 * Int64(self.threads) + tid64
            in_batch = row64 < batch

            # Wave 1: issue ALL independent cold HBM loads back-to-back with zero
            # intervening register consumers (no cvt/sub/branch between ld.global
            # inline-asm ops), so every miss overlaps into a single HBM round-trip.
            use_bitmask_groups = group_count <= Int64(32)
            has_lg0 = use_bitmask_groups & (tid64 < layers)
            lg0_raw = Int32(0) if const_expr(self.group_bytes == 4) else Int64(0)
            if has_lg0:
                lg0_raw = _load_idx_raw(groups_base, tid64, self.group_bytes)

            pages = Int64(0)
            qslot_raw = (
                Int32(-1) if const_expr(self.request_slot_bytes == 4) else Int64(-1)
            )
            begin_raw = Int32(0) if const_expr(self.start_bytes == 4) else Int64(0)
            next_raw = Int32(0) if const_expr(self.start_bytes == 4) else Int64(0)
            rslot_raw = (
                Int32(-1) if const_expr(self.record_slot_bytes == 4) else Int64(-1)
            )
            take_raw = Int32(0) if const_expr(self.accepted_bytes == 4) else Int64(0)
            old32 = Int32(0)
            head32 = Int32(0)
            s0_raw = Int32(0) if const_expr(self.read_bytes == 4) else Int64(0)
            d0_raw = Int32(0) if const_expr(self.write_bytes == 4) else Int64(0)
            s1_raw = Int32(0) if const_expr(self.read_bytes == 4) else Int64(0)
            d1_raw = Int32(0) if const_expr(self.write_bytes == 4) else Int64(0)
            s2_raw = Int32(0) if const_expr(self.read_bytes == 4) else Int64(0)
            d2_raw = Int32(0) if const_expr(self.write_bytes == 4) else Int64(0)
            s3_raw = Int32(0) if const_expr(self.read_bytes == 4) else Int64(0)
            d3_raw = Int32(0) if const_expr(self.write_bytes == 4) else Int64(0)
            if in_batch:
                # Issue qslot first so Wave-2 stopped load can launch earliest.
                qslot_raw = _load_idx_raw(
                    qslots_base, row64 * request_slot_stride, self.request_slot_bytes
                )
                pages = _ldg_u64(desc_base + Int64(_PAGES * 8))
                begin_raw = _load_idx_raw(
                    starts_base, row64 * query_stride, self.start_bytes
                )
                next_raw = _load_idx_raw(
                    starts_base, (row64 + Int64(1)) * query_stride, self.start_bytes
                )
                rslot_raw = _load_idx_raw(
                    rslots_base, row64 * record_slot_stride, self.record_slot_bytes
                )
                take_raw = _load_idx_raw(
                    acc_base, row64 * accepted_stride, self.accepted_bytes
                )
                old32 = _ldg_i32(snap_base + (row64 * Int64(2)) * Int64(4))
                head32 = _ldg_i32(snap_base + (row64 * Int64(2) + Int64(1)) * Int64(4))
                if group_count <= Int64(4):
                    rr = row64 * read_row_stride
                    wr = row64 * write_row_stride
                    if group_count > Int64(0):
                        s0_raw = _load_idx_raw(reads_base, rr, self.read_bytes)
                        d0_raw = _load_idx_raw(writes_base, wr, self.write_bytes)
                    if group_count > Int64(1):
                        s1_raw = _load_idx_raw(
                            reads_base, read_group_stride + rr, self.read_bytes
                        )
                        d1_raw = _load_idx_raw(
                            writes_base, write_group_stride + wr, self.write_bytes
                        )
                    if group_count > Int64(2):
                        s2_raw = _load_idx_raw(
                            reads_base,
                            Int64(2) * read_group_stride + rr,
                            self.read_bytes,
                        )
                        d2_raw = _load_idx_raw(
                            writes_base,
                            Int64(2) * write_group_stride + wr,
                            self.write_bytes,
                        )
                    if group_count > Int64(3):
                        s3_raw = _load_idx_raw(
                            reads_base,
                            Int64(3) * read_group_stride + rr,
                            self.read_bytes,
                        )
                        d3_raw = _load_idx_raw(
                            writes_base,
                            Int64(3) * write_group_stride + wr,
                            self.write_bytes,
                        )

            # Wave 2: consume qslot_raw first to issue stopped_base load immediately,
            # overlapping its HBM latency with group bitmask reduction and conversions.
            stopped = Int32(0)
            request_slot = Int64(qslot_raw)
            if in_batch:
                if (request_slot >= Int64(0)) & (request_slot < stopped_count):
                    stopped = _ldg_u8(stopped_base + request_slot * stopped_stride)

            listed_mask = Int32(0)
            if use_bitmask_groups:
                my_mask = Int32(0)
                if has_lg0:
                    lg0 = Int64(lg0_raw)
                    if (lg0 >= Int64(0)) & (lg0 < group_count):
                        my_mask = Int32(1) << Int32(lg0)
                ly64 = tid64 + Int64(self.threads)
                while ly64 < layers:
                    lg = _load_idx(groups_base, ly64, self.group_bytes)
                    if (lg >= Int64(0)) & (lg < group_count):
                        my_mask = my_mask | (Int32(1) << Int32(lg))
                    ly64 = ly64 + Int64(self.threads)
                warp_mask = Int32(cute.arch.warp_redux_sync(my_mask, "or"))
                if lane_id == Int32(0):
                    _sts_i32(sw_base + warp_id * Int32(4), warp_mask)
                cute.arch.sync_threads()
                for w in cutlass.range_constexpr(warps):
                    listed_mask = listed_mask | _lds_i32(sw_base + Int32(w * 4))

            if in_batch:
                begin = Int64(begin_raw)
                tok_count = Int64(next_raw) - begin
                record_slot = Int64(rslot_raw)
                take64 = Int64(take_raw)
                paged = Int32(0)
                if group_count <= Int64(4):
                    g_ok_mask = Int32(0)
                    if group_count > Int64(0):
                        s0 = Int64(s0_raw)
                        d0 = Int64(d0_raw)
                        if (
                            (s0 > Int64(0))
                            & (s0 < pages)
                            & (d0 > Int64(0))
                            & (d0 < pages)
                        ):
                            g_ok_mask = g_ok_mask | Int32(1)
                    if group_count > Int64(1):
                        s1 = Int64(s1_raw)
                        d1 = Int64(d1_raw)
                        if (
                            (s1 > Int64(0))
                            & (s1 < pages)
                            & (d1 > Int64(0))
                            & (d1 < pages)
                        ):
                            g_ok_mask = g_ok_mask | Int32(2)
                    if group_count > Int64(2):
                        s2 = Int64(s2_raw)
                        d2 = Int64(d2_raw)
                        if (
                            (s2 > Int64(0))
                            & (s2 < pages)
                            & (d2 > Int64(0))
                            & (d2 < pages)
                        ):
                            g_ok_mask = g_ok_mask | Int32(4)
                    if group_count > Int64(3):
                        s3 = Int64(s3_raw)
                        d3 = Int64(d3_raw)
                        if (
                            (s3 > Int64(0))
                            & (s3 < pages)
                            & (d3 > Int64(0))
                            & (d3 < pages)
                        ):
                            g_ok_mask = g_ok_mask | Int32(8)
                    if (g_ok_mask & listed_mask) != Int32(0):
                        paged = Int32(1)
                else:
                    g64 = Int64(0)
                    while g64 < group_count:
                        listed = Int32(0)
                        if use_bitmask_groups:
                            listed = (listed_mask >> Int32(g64)) & Int32(1)
                        else:
                            ly64 = Int64(0)
                            while ly64 < layers:
                                if (
                                    _load_idx(groups_base, ly64, self.group_bytes)
                                    == g64
                                ):
                                    listed = Int32(1)
                                    ly64 = layers
                                else:
                                    ly64 = ly64 + Int64(1)
                        if listed != Int32(0):
                            src = _load_idx(
                                reads_base,
                                g64 * read_group_stride + row64 * read_row_stride,
                                self.read_bytes,
                            )
                            dst = _load_idx(
                                writes_base,
                                g64 * write_group_stride + row64 * write_row_stride,
                                self.write_bytes,
                            )
                            if (
                                (src > Int64(0))
                                & (src < pages)
                                & (dst > Int64(0))
                                & (dst < pages)
                            ):
                                paged = paged + Int32(1)
                        g64 = g64 + Int64(1)

                carried = (
                    (paged > Int32(0))
                    & (record_slot >= Int64(0))
                    & (record_slot < record_slot_count)
                    & (begin >= Int64(0))
                    & (tok_count > Int64(0))
                    & (tok_count <= Int64(self.window))
                )
                if carried:
                    lim = tok_count
                    if lim > Int64(self.window):
                        lim = Int64(self.window)
                    if take64 < Int64(1):
                        take64 = Int64(1)
                    if take64 > lim:
                        take64 = lim
                    take32 = Int32(take64)
                    new_head = head32 + take32
                    if new_head >= Int32(ring_rows):
                        new_head = new_head - Int32(ring_rows)
                    out_count = Int32(0) if stopped != Int32(0) else (old32 + take32)
                    out_ring = (
                        Int32(0) if stopped != Int32(0) else (new_head + Int32(1))
                    )
                    dst_addr = slot_state_base + (record_slot * state_stride) * Int64(4)
                    _stg_i32(dst_addr, out_count)
                    _stg_i32(dst_addr + Int64(4), out_ring)
        else:
            end_prog64 = program64 - publishers
            layer64 = end_prog64 // Int64(self.heads)
            head64 = end_prog64 % Int64(self.heads)

            lane_id = tid & Int32(31)
            warp_id = tid >> Int32(5)
            first64 = Int64(0)
            while first64 < batch:
                cand64 = first64 + tid64
                is_ended = Int32(0)
                if cand64 < batch:
                    req_slot = _load_idx(
                        qslots_base,
                        cand64 * request_slot_stride,
                        self.request_slot_bytes,
                    )
                    if (req_slot >= Int64(0)) & (req_slot < stopped_count):
                        if _ldg_u8(stopped_base + req_slot * stopped_stride) != Int32(
                            0
                        ):
                            is_ended = Int32(1)
                # Hardware CTA reduction skips 0%-ended chunks with zero SMEM traffic.
                any_ended = _bar_red_or(is_ended)

                if any_ended != Int32(0):
                    wmask = _vote_ballot(is_ended)
                    if lane_id == Int32(0):
                        _sts_i32(sw_base + warp_id * Int32(4), wmask)
                    cute.arch.sync_threads()
                    # Descriptor and group loads execute strictly on ended chunks so the
                    # 0%-ended steady path touches only stop flags.
                    desc_base = _ptr_to_i64(descriptors)
                    groups_base = _ptr_to_i64(groups)
                    reads_base = _ptr_to_i64(reads)
                    writes_base = _ptr_to_i64(writes)
                    acc_base = _ptr_to_i64(accepted)
                    starts_base = _ptr_to_i64(starts)
                    rslots_base = _ptr_to_i64(record_slots)
                    snap_base = _ptr_to_i64(snapshot)
                    layer_desc = desc_base + layer64 * Int64(_DESCRIPTOR_COLUMNS * 8)
                    group = _load_idx(groups_base, layer64, self.group_bytes)
                    group_valid = (group >= Int64(0)) & (group < group_count)
                    pages = _ldg_u64(layer_desc + Int64(_PAGES * 8))

                    w = Int32(0)
                    while w < Int32(warps):
                        mask = _lds_i32(sw_base + w * Int32(4))
                        while mask != Int32(0):
                            bit = _ctz32(mask)
                            mask = mask & (mask - Int32(1))
                            row64 = first64 + Int64(w * Int32(32) + bit)

                            source = Int64(0)
                            target = Int64(0)
                            if group_valid:
                                source = _load_idx(
                                    reads_base,
                                    group * read_group_stride + row64 * read_row_stride,
                                    self.read_bytes,
                                )
                                target = _load_idx(
                                    writes_base,
                                    group * write_group_stride
                                    + row64 * write_row_stride,
                                    self.write_bytes,
                                )
                            begin = _load_idx(
                                starts_base, row64 * query_stride, self.start_bytes
                            )
                            tok_count = (
                                _load_idx(
                                    starts_base,
                                    (row64 + Int64(1)) * query_stride,
                                    self.start_bytes,
                                )
                                - begin
                            )
                            record_slot = _load_idx(
                                rslots_base,
                                row64 * record_slot_stride,
                                self.record_slot_bytes,
                            )
                            valid = (
                                group_valid
                                & (source > Int64(0))
                                & (source < pages)
                                & (target > Int64(0))
                                & (target < pages)
                                & (record_slot >= Int64(0))
                                & (record_slot < record_slot_count)
                                & (begin >= Int64(0))
                                & (tok_count > Int64(0))
                                & (tok_count <= Int64(self.window))
                            )
                            if valid:
                                take64 = _load_idx(
                                    acc_base,
                                    row64 * accepted_stride,
                                    self.accepted_bytes,
                                )
                                lim = tok_count
                                if lim > Int64(self.window):
                                    lim = Int64(self.window)
                                if take64 < Int64(1):
                                    take64 = Int64(1)
                                if take64 > lim:
                                    take64 = lim
                                take32 = Int32(take64)
                                old32 = _ldg_i32(
                                    snap_base + (row64 * Int64(2)) * Int64(4)
                                )
                                head32 = _ldg_i32(
                                    snap_base + (row64 * Int64(2) + Int64(1)) * Int64(4)
                                )

                                # Materialize the 3 conv taps for this head's 3*DIM channel slice.
                                qkv_ring_ptr = _ldg_u64(
                                    layer_desc + Int64(_QKV_RING * 8)
                                )
                                conv_ptr = _ldg_u64(layer_desc + Int64(_CONV * 8))
                                qkv_ring_row_stride = _ldg_u64(
                                    layer_desc + Int64(_QKV_RING_ROW_STRIDE * 8)
                                )
                                qkv_ring_slot_stride = _ldg_u64(
                                    layer_desc + Int64(_QKV_RING_SLOT_STRIDE * 8)
                                )
                                conv_page_stride = _ldg_u64(
                                    layer_desc + Int64(_CONV_PAGE_STRIDE * 8)
                                )
                                conv_ch_stride = _ldg_u64(
                                    layer_desc + Int64(_CONV_CHANNEL_STRIDE * 8)
                                )
                                conv_tap_stride = _ldg_u64(
                                    layer_desc + Int64(_CONV_TAP_STRIDE * 8)
                                )
                                last = head32 + take32
                                r0 = (
                                    Int64(_ring_row(last - Int32(3), ring_rows))
                                    * qkv_ring_row_stride
                                )
                                r1 = (
                                    Int64(_ring_row(last - Int32(2), ring_rows))
                                    * qkv_ring_row_stride
                                )
                                r2 = (
                                    Int64(_ring_row(last - Int32(1), ring_rows))
                                    * qkv_ring_row_stride
                                )
                                ring_slot_b = (
                                    qkv_ring_ptr
                                    + record_slot
                                    * qkv_ring_slot_stride
                                    * Int64(self.conv_bytes)
                                )
                                conv_page_b = (
                                    conv_ptr
                                    + target * conv_page_stride * Int64(self.conv_bytes)
                                )
                                ch_per_head = const_expr(3 * _DIM)
                                ch_base64 = head64 * Int64(ch_per_head)
                                for c_off in cutlass.range_constexpr(
                                    0, ch_per_head, self.threads
                                ):
                                    c_local = Int32(c_off) + tid
                                    if c_local < Int32(ch_per_head):
                                        ch64 = ch_base64 + Int64(c_local)
                                        dst_ch = (
                                            conv_page_b
                                            + ch64
                                            * conv_ch_stride
                                            * Int64(self.conv_bytes)
                                        )
                                        tap_b = conv_tap_stride * Int64(self.conv_bytes)
                                        if const_expr(self.conv_bytes == 2):
                                            x0 = _ldg_u16(
                                                ring_slot_b + (r0 + ch64) * Int64(2)
                                            )
                                            x1 = _ldg_u16(
                                                ring_slot_b + (r1 + ch64) * Int64(2)
                                            )
                                            x2 = _ldg_u16(
                                                ring_slot_b + (r2 + ch64) * Int64(2)
                                            )
                                            _stg_u16(dst_ch, x0)
                                            _stg_u16(dst_ch + tap_b, x1)
                                            _stg_u16(dst_ch + Int64(2) * tap_b, x2)
                                        else:
                                            x0 = _ldg_i32(
                                                ring_slot_b + (r0 + ch64) * Int64(4)
                                            )
                                            x1 = _ldg_i32(
                                                ring_slot_b + (r1 + ch64) * Int64(4)
                                            )
                                            x2 = _ldg_i32(
                                                ring_slot_b + (r2 + ch64) * Int64(4)
                                            )
                                            _stg_i32(dst_ch, x0)
                                            _stg_i32(dst_ch + tap_b, x1)
                                            _stg_i32(dst_ch + Int64(2) * tap_b, x2)

                                fold_count = old32 + take32
                                if (fold_count > Int32(0)) & (
                                    fold_count <= Int32(self.capacity)
                                ):
                                    state_ptr = _ldg_u64(layer_desc + Int64(_STATE * 8))
                                    state_page_stride = _ldg_u64(
                                        layer_desc + Int64(_STATE_PAGE_STRIDE * 8)
                                    )
                                    state_head_stride = _ldg_u64(
                                        layer_desc + Int64(_STATE_HEAD_STRIDE * 8)
                                    )
                                    state_val_stride = _ldg_u64(
                                        layer_desc + Int64(_STATE_VALUE_STRIDE * 8)
                                    )
                                    state_key_stride = _ldg_u64(
                                        layer_desc + Int64(_STATE_KEY_STRIDE * 8)
                                    )
                                    head_byte = state_ptr + (
                                        target * state_page_stride
                                        + head64 * state_head_stride
                                    ) * Int64(self.state_bytes)
                                    _fold_head_dim128(
                                        tid,
                                        sbuf_base,
                                        head_byte,
                                        head_byte,
                                        state_val_stride,
                                        state_key_stride,
                                        _ptr_to_i64(correction)
                                        + (
                                            record_slot * u_s0
                                            + layer64 * u_s1
                                            + head64 * u_s2
                                        )
                                        * Int64(4),
                                        _ptr_to_i64(retained_key)
                                        + (
                                            record_slot * k_s0
                                            + layer64 * k_s1
                                            + head64 * k_s2
                                        )
                                        * Int64(4),
                                        _ptr_to_i64(retained_decay)
                                        + (
                                            record_slot * d_s0
                                            + layer64 * d_s1
                                            + head64 * d_s2
                                        )
                                        * Int64(4),
                                        u_s3 * Int64(4),
                                        k_s3 * Int64(4),
                                        d_s3 * Int64(4),
                                        fold_count,
                                        self.capacity,
                                        self.state_bytes,
                                        self.threads,
                                        allow_zero_copy=False,
                                        prefetch_rows=2,
                                    )
                                    cute.arch.sync_threads()
                        w = w + Int32(1)
                    if first64 + Int64(self.threads) < batch:
                        cute.arch.sync_threads()

                first64 = first64 + Int64(self.threads)


@lru_cache(maxsize=64)
def _compile_batched_commit(
    heads: int,
    capacity: int,
    window: int,
    state_bytes: int,
    conv_bytes: int,
    group_dtype: torch.dtype,
    read_dtype: torch.dtype,
    write_dtype: torch.dtype,
    accepted_dtype: torch.dtype,
    start_dtype: torch.dtype,
    record_slot_dtype: torch.dtype,
    request_slot_dtype: torch.dtype,
):
    layers = cute.sym_int64()
    batch = cute.sym_int64()
    groups_dim = cute.sym_int64()
    slots = cute.sym_int64()
    f_desc = make_fake_tensor(Int64, (layers, _DESCRIPTOR_COLUMNS))
    f_groups = make_fake_tensor(_INT_DTYPES[group_dtype], (layers,), divisibility=1)
    f_reads = make_fake_tensor(
        _INT_DTYPES[read_dtype], (groups_dim, batch), leading_dim=None, divisibility=1
    )
    f_writes = make_fake_tensor(
        _INT_DTYPES[write_dtype], (groups_dim, batch), leading_dim=None, divisibility=1
    )
    f_acc = make_fake_tensor(
        _INT_DTYPES[accepted_dtype], (batch,), leading_dim=None, divisibility=1
    )
    f_starts = make_fake_tensor(
        _INT_DTYPES[start_dtype], (cute.sym_int64(),), leading_dim=None, divisibility=1
    )
    f_rslots = make_fake_tensor(
        _INT_DTYPES[record_slot_dtype], (batch,), leading_dim=None, divisibility=1
    )
    f_qslots = make_fake_tensor(
        _INT_DTYPES[request_slot_dtype], (batch,), leading_dim=None, divisibility=1
    )
    f_stopped = make_fake_tensor(
        Uint8, (cute.sym_int64(),), leading_dim=None, divisibility=1
    )
    f_snap = make_fake_tensor(Int32, (batch, 2), divisibility=1)
    f_slot_state = make_fake_tensor(Int32, (slots, 2), leading_dim=None, divisibility=1)
    f_u = make_fake_tensor(
        Float32,
        (slots, layers, heads, capacity, _DIM),
        leading_dim=None,
        divisibility=1,
    )
    f_k = make_fake_tensor(
        Float32,
        (slots, layers, heads, capacity, _DIM),
        leading_dim=None,
        divisibility=1,
    )
    f_d = make_fake_tensor(
        Float32,
        (slots, layers, heads, capacity, _DIM),
        leading_dim=None,
        divisibility=1,
    )
    kernel_obj = retained_batched_commit(
        heads=heads,
        capacity=capacity,
        window=window,
        state_bytes=state_bytes,
        conv_bytes=conv_bytes,
        group_bytes=group_dtype.itemsize,
        read_bytes=read_dtype.itemsize,
        write_bytes=write_dtype.itemsize,
        accepted_bytes=accepted_dtype.itemsize,
        start_bytes=start_dtype.itemsize,
        record_slot_bytes=record_slot_dtype.itemsize,
        request_slot_bytes=request_slot_dtype.itemsize,
    )
    return cute.compile(
        kernel_obj,
        f_desc,
        f_groups,
        f_reads,
        f_writes,
        f_acc,
        f_starts,
        f_rslots,
        f_qslots,
        f_stopped,
        f_snap,
        f_slot_state,
        f_u,
        f_k,
        f_d,
        Int64(1),
        Int64(1),
        Int64(1),
        Int64(1),
        Int64(1),
        Int64(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def cutedsl_batched_commit_eligible(
    *,
    layers: int,
    batch: int,
    num_heads: int,
    head_dim: int,
    history_capacity: int,
    records: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> bool:
    """Return True when inputs match the CuTe DSL 128-dim aligned fold fast path."""
    # SMEM budget: 3 * capacity * 128 * 4B + 384B (min_blocks_per_mp=6 for capacity <= 16, 4 for 17..32).
    if head_dim != _DIM or history_capacity > 32:
        return False
    publishers = (batch + _THREADS - 1) // _THREADS
    if publishers + layers * num_heads > _MAX_GRID_X:
        return False
    for rec in records:
        if rec.stride(4) != 1 or (rec.data_ptr() & 15) != 0:
            return False
        if any((rec.stride(axis) & 3) != 0 for axis in range(4)):
            return False
    return True


def cutedsl_batched_commit(
    *,
    descriptors: torch.Tensor,
    group_indices: torch.Tensor,
    read_indices: torch.Tensor,
    write_indices: torch.Tensor,
    accepted_length: torch.Tensor,
    query_start_loc: torch.Tensor,
    record_slots: torch.Tensor,
    record_slot_count: int,
    retained_correction: torch.Tensor,
    retained_key: torch.Tensor,
    retained_decay: torch.Tensor,
    retained_slot_state: torch.Tensor,
    prepared_round_state: torch.Tensor,
    request_slots: torch.Tensor,
    request_stopped: torch.Tensor,
    draft_token_num: int,
    history_capacity: int,
    num_heads: int,
    conv_state_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
) -> None:
    """Launch the single-kernel CuTe DSL retained batched commit."""
    layers = descriptors.shape[0]
    batch = accepted_length.numel()
    group_count = read_indices.shape[0]
    publishers = (batch + _THREADS - 1) // _THREADS
    compiled = _compile_batched_commit(
        num_heads,
        history_capacity,
        draft_token_num,
        recurrent_state_dtype.itemsize,
        conv_state_dtype.itemsize,
        group_indices.dtype,
        read_indices.dtype,
        write_indices.dtype,
        accepted_length.dtype,
        query_start_loc.dtype,
        record_slots.dtype,
        request_slots.dtype,
    )
    compiled(
        descriptors.view(torch.int64),
        group_indices,
        read_indices,
        write_indices,
        accepted_length,
        query_start_loc,
        record_slots,
        request_slots,
        request_stopped.view(torch.uint8),
        prepared_round_state,
        retained_slot_state,
        retained_correction,
        retained_key,
        retained_decay,
        batch,
        layers,
        group_count,
        record_slot_count,
        request_stopped.numel(),
        publishers,
    )


class retained_batched_prepare:
    """Single-launch CuTe DSL retained batched prepare (symbol keeps 'retained_batched_prepare')."""

    def __init__(
        self,
        *,
        heads: int,
        capacity: int,
        window: int,
        state_bytes: int,
        conv_bytes: int,
        group_bytes: int,
        source_bytes: int,
        live_bytes: int,
        start_bytes: int,
        record_slot_bytes: int,
        threads: int = _PREP_THREADS,
        min_blocks: int = _PREP_MIN_BLOCKS,
    ):
        self.heads = heads
        self.capacity = capacity
        self.window = window
        self.state_bytes = state_bytes
        self.conv_bytes = conv_bytes
        self.group_bytes = group_bytes
        self.source_bytes = source_bytes
        self.live_bytes = live_bytes
        self.start_bytes = start_bytes
        self.record_slot_bytes = record_slot_bytes
        if state_bytes == 4 and threads != _DIM:
            raise ValueError(
                f"FP32 retained_batched_prepare requires threads == {_DIM}, got {threads}"
            )
        self.threads = threads
        # 8 CTAs/SM (64 regs/thread) keeps zero-overflow drain waves minimal for C<=16.
        # For FP32 17<=C<=24, factored SMEM ((2*C+1)*512B + 384B) fits 7 CTAs/SM (72 regs/thread,
        # 0 local spills, full 4-row S0 prefetch) well inside 228 KiB SMEM.
        if threads == 128 and capacity <= 16:
            self.min_blocks = 8
        elif threads == 128 and state_bytes == 4 and capacity <= 24:
            self.min_blocks = 7
        else:
            self.min_blocks = min_blocks
        self.smem_elems = (
            2 * capacity + 1 if state_bytes == 4 else 3 * capacity
        ) * _DIM
        self.smem_bytes = self.smem_elems * 4 + 384

    @cute.jit
    def __call__(
        self,
        descriptors: cute.Tensor,
        groups: cute.Tensor,
        sources: cute.Tensor,
        lives: cute.Tensor,
        starts: cute.Tensor,
        record_slots: cute.Tensor,
        retained_slot_state: cute.Tensor,
        snapshot: cute.Tensor,
        correction: cute.Tensor,
        retained_key: cute.Tensor,
        retained_decay: cute.Tensor,
        batch: Int64,
        layers: Int64,
        group_count: Int64,
        record_slot_count: Int64,
        splits: Int64,
        stream: CUstream,
    ):
        self.retained_batched_prepare_kernel(
            descriptors,
            groups,
            sources,
            lives,
            starts,
            record_slots,
            retained_slot_state,
            snapshot,
            correction,
            retained_key,
            retained_decay,
            group_count,
            Int64(sources.stride[0]),
            Int64(sources.stride[1]),
            Int64(lives.stride[0]),
            Int64(lives.stride[1]),
            Int64(starts.stride[0]),
            Int64(record_slots.stride[0]),
            record_slot_count,
            Int64(retained_slot_state.stride[0]),
            Int64(correction.stride[0]),
            Int64(correction.stride[1]),
            Int64(correction.stride[2]),
            Int64(correction.stride[3]),
            Int64(retained_key.stride[0]),
            Int64(retained_key.stride[1]),
            Int64(retained_key.stride[2]),
            Int64(retained_key.stride[3]),
            Int64(retained_decay.stride[0]),
            Int64(retained_decay.stride[1]),
            Int64(retained_decay.stride[2]),
            Int64(retained_decay.stride[3]),
        ).launch(
            grid=[Int32(batch), Int32(splits), Int32(layers)],
            block=[self.threads, 1, 1],
            smem=self.smem_bytes,
            stream=stream,
            min_blocks_per_mp=self.min_blocks,
        )

    @cute.kernel
    def retained_batched_prepare_kernel(
        self,
        descriptors,
        groups,
        sources,
        lives,
        starts,
        record_slots,
        retained_slot_state,
        snapshot,
        correction,
        retained_key,
        retained_decay,
        group_count: Int64,
        source_group_stride: Int64,
        source_row_stride: Int64,
        live_group_stride: Int64,
        live_row_stride: Int64,
        query_stride: Int64,
        record_slot_stride: Int64,
        record_slot_count: Int64,
        state_stride: Int64,
        u_s0: Int64,
        u_s1: Int64,
        u_s2: Int64,
        u_s3: Int64,
        k_s0: Int64,
        k_s1: Int64,
        k_s2: Int64,
        k_s3: Int64,
        d_s0: Int64,
        d_s1: Int64,
        d_s2: Int64,
        d_s3: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, split, layer = cute.arch.block_idx()
        _, splits, _ = cute.arch.grid_dim()
        row64 = Int64(row)
        split64 = Int64(split)
        layer64 = Int64(layer)
        splits64 = Int64(splits)

        slot = _load_idx(
            _ptr_to_i64(record_slots),
            row64 * record_slot_stride,
            self.record_slot_bytes,
        )
        resident = (slot >= Int64(0)) & (slot < record_slot_count)
        count = Int32(0)
        qkv_ring_state = Int32(0)
        if resident:
            slot_addr = _ptr_to_i64(retained_slot_state) + (
                slot * state_stride
            ) * Int64(4)
            count = _ldg_i32(slot_addr)
            qkv_ring_state = _ldg_i32(slot_addr + Int64(4))
        overflow = (count < Int32(0)) | (count > Int32(self.capacity - self.window))

        if (layer64 == Int64(0)) & (split64 == Int64(0)) & (tid == Int32(0)):
            snap_addr = _ptr_to_i64(snapshot) + (row64 * Int64(2)) * Int64(4)
            _stg_i32(snap_addr, Int32(0) if overflow else count)
            _stg_i32(
                snap_addr + Int64(4),
                (
                    (qkv_ring_state - Int32(1))
                    if (qkv_ring_state > Int32(0))
                    else Int32(_QKV_RING_HISTORY)
                ),
            )

        active = Int32(0)
        source = Int64(0)
        live = Int64(0)
        layer_desc = Int64(0)
        if resident:
            group = _load_idx(_ptr_to_i64(groups), layer64, self.group_bytes)
            if (group >= Int64(0)) & (group < group_count):
                source = _load_idx(
                    _ptr_to_i64(sources),
                    group * source_group_stride + row64 * source_row_stride,
                    self.source_bytes,
                )
                live = _load_idx(
                    _ptr_to_i64(lives),
                    group * live_group_stride + row64 * live_row_stride,
                    self.live_bytes,
                )
                # Defer descriptor (_PAGES) and query_start_loc loads off the
                # seeded 0%-overflow in-place steady path.
                if (qkv_ring_state == Int32(0)) | overflow | (source != live):
                    desc_base = _ptr_to_i64(descriptors)
                    layer_desc = desc_base + layer64 * Int64(_DESCRIPTOR_COLUMNS * 8)
                    pages = _ldg_u64(layer_desc + Int64(_PAGES * 8))
                    starts_base = _ptr_to_i64(starts)
                    begin = _load_idx(
                        starts_base, row64 * query_stride, self.start_bytes
                    )
                    tokens = (
                        _load_idx(
                            starts_base,
                            (row64 + Int64(1)) * query_stride,
                            self.start_bytes,
                        )
                        - begin
                    )
                    if (
                        (source > Int64(0))
                        & (source < pages)
                        & (live > Int64(0))
                        & (live < pages)
                        & (tokens != Int64(0))
                    ):
                        active = Int32(1)

        if (active != Int32(0)) & (qkv_ring_state == Int32(0)):
            qkv_ring_ptr = _ldg_u64(layer_desc + Int64(_QKV_RING * 8))
            conv_ptr = _ldg_u64(layer_desc + Int64(_CONV * 8))
            qkv_ring_row_stride = _ldg_u64(layer_desc + Int64(_QKV_RING_ROW_STRIDE * 8))
            qkv_ring_slot_stride = _ldg_u64(
                layer_desc + Int64(_QKV_RING_SLOT_STRIDE * 8)
            )
            conv_page_stride = _ldg_u64(layer_desc + Int64(_CONV_PAGE_STRIDE * 8))
            conv_ch_stride = _ldg_u64(layer_desc + Int64(_CONV_CHANNEL_STRIDE * 8))
            conv_tap_stride = _ldg_u64(layer_desc + Int64(_CONV_TAP_STRIDE * 8))
            ring_slot_b = qkv_ring_ptr + slot * qkv_ring_slot_stride * Int64(
                self.conv_bytes
            )
            conv_page_b = conv_ptr + source * conv_page_stride * Int64(self.conv_bytes)
            tap_b = conv_tap_stride * Int64(self.conv_bytes)
            row_b = qkv_ring_row_stride * Int64(self.conv_bytes)
            ch_per_head = const_expr(3 * _DIM)
            h_seed = split64
            while h_seed < Int64(self.heads):
                ch_base64 = h_seed * Int64(ch_per_head)
                for c_off in cutlass.range_constexpr(0, ch_per_head, self.threads):
                    c_local = Int32(c_off) + tid
                    if c_local < Int32(ch_per_head):
                        ch64 = ch_base64 + Int64(c_local)
                        src_ch = conv_page_b + ch64 * conv_ch_stride * Int64(
                            self.conv_bytes
                        )
                        dst_ch = ring_slot_b + ch64 * Int64(self.conv_bytes)
                        if const_expr(self.conv_bytes == 2):
                            x0 = _ldg_u16(src_ch)
                            x1 = _ldg_u16(src_ch + tap_b)
                            x2 = _ldg_u16(src_ch + Int64(2) * tap_b)
                            _stg_u16(dst_ch, x0)
                            _stg_u16(dst_ch + row_b, x1)
                            _stg_u16(dst_ch + Int64(2) * row_b, x2)
                        else:
                            x0 = _ldg_i32(src_ch)
                            x1 = _ldg_i32(src_ch + tap_b)
                            x2 = _ldg_i32(src_ch + Int64(2) * tap_b)
                            _stg_i32(dst_ch, x0)
                            _stg_i32(dst_ch + row_b, x1)
                            _stg_i32(dst_ch + Int64(2) * row_b, x2)
                h_seed = h_seed + splits64

        if (active != Int32(0)) & (overflow | (source != live)):
            fold_count = (
                count
                if (overflow & (count > Int32(0)) & (count <= Int32(self.capacity)))
                else Int32(0)
            )
            if (fold_count > Int32(0)) | (source != live):
                smem = cutlass.memory.SmemAllocator()
                sbuf = smem.allocate_tensor(
                    Float32,
                    cute.make_layout((self.smem_elems,)),
                    byte_alignment=128,
                )
                sbuf_base = _smem_addr(sbuf)

                state_ptr = _ldg_u64(layer_desc + Int64(_STATE * 8))
                state_page_stride = _ldg_u64(layer_desc + Int64(_STATE_PAGE_STRIDE * 8))
                state_head_stride = _ldg_u64(layer_desc + Int64(_STATE_HEAD_STRIDE * 8))
                src_page_b = state_ptr + source * state_page_stride * Int64(
                    self.state_bytes
                )
                dst_page_b = state_ptr + live * state_page_stride * Int64(
                    self.state_bytes
                )
                head_stride_b = state_head_stride * Int64(self.state_bytes)

                if const_expr(self.state_bytes == 4):
                    # Recompute record pointers from kernel args and reload val/key
                    # strides from L1-cached layer_desc per head so 64-reg (C<=16)
                    # and 72-reg (17<=C<=24) FP32 launches stay spill-free.
                    prefetch = const_expr(2 if self.min_blocks >= 8 else _RPT)
                    slot32 = Int32(slot)
                    head32 = Int32(split)
                    while head32 < Int32(self.heads):
                        h64 = Int64(head32)
                        slot_h = Int64(slot32)
                        layer_h = Int64(cute.arch.block_idx()[2])
                        state_val_stride = _ldg_u64(
                            layer_desc + Int64(_STATE_VALUE_STRIDE * 8)
                        )
                        state_key_stride = _ldg_u64(
                            layer_desc + Int64(_STATE_KEY_STRIDE * 8)
                        )
                        _fold_head_dim128(
                            tid,
                            sbuf_base,
                            src_page_b + h64 * head_stride_b,
                            dst_page_b + h64 * head_stride_b,
                            state_val_stride,
                            state_key_stride,
                            _ptr_to_i64(correction)
                            + (slot_h * u_s0 + layer_h * u_s1 + h64 * u_s2) * Int64(4),
                            _ptr_to_i64(retained_key)
                            + (slot_h * k_s0 + layer_h * k_s1 + h64 * k_s2) * Int64(4),
                            _ptr_to_i64(retained_decay)
                            + (slot_h * d_s0 + layer_h * d_s1 + h64 * d_s2) * Int64(4),
                            u_s3 * Int64(4),
                            k_s3 * Int64(4),
                            d_s3 * Int64(4),
                            fold_count,
                            self.capacity,
                            self.state_bytes,
                            self.threads,
                            True,
                            prefetch,
                        )
                        head32 = head32 + Int32(splits)
                        if (fold_count > Int32(0)) & (head32 < Int32(self.heads)):
                            cute.arch.sync_threads()
                else:
                    state_val_stride = _ldg_u64(
                        layer_desc + Int64(_STATE_VALUE_STRIDE * 8)
                    )
                    state_key_stride = _ldg_u64(
                        layer_desc + Int64(_STATE_KEY_STRIDE * 8)
                    )
                    u_base = _ptr_to_i64(correction) + (
                        slot * u_s0 + layer64 * u_s1
                    ) * Int64(4)
                    k_base = _ptr_to_i64(retained_key) + (
                        slot * k_s0 + layer64 * k_s1
                    ) * Int64(4)
                    d_base = _ptr_to_i64(retained_decay) + (
                        slot * d_s0 + layer64 * d_s1
                    ) * Int64(4)
                    u_h_stride_b = u_s2 * Int64(4)
                    k_h_stride_b = k_s2 * Int64(4)
                    d_h_stride_b = d_s2 * Int64(4)
                    u_t_bytes = u_s3 * Int64(4)
                    k_t_bytes = k_s3 * Int64(4)
                    d_t_bytes = d_s3 * Int64(4)

                    head64 = split64
                    while head64 < Int64(self.heads):
                        _fold_head_dim128(
                            tid,
                            sbuf_base,
                            src_page_b + head64 * head_stride_b,
                            dst_page_b + head64 * head_stride_b,
                            state_val_stride,
                            state_key_stride,
                            u_base + head64 * u_h_stride_b,
                            k_base + head64 * k_h_stride_b,
                            d_base + head64 * d_h_stride_b,
                            u_t_bytes,
                            k_t_bytes,
                            d_t_bytes,
                            fold_count,
                            self.capacity,
                            self.state_bytes,
                            self.threads,
                        )
                        head64 = head64 + splits64
                        if (fold_count > Int32(0)) & (head64 < Int64(self.heads)):
                            cute.arch.sync_threads()


@lru_cache(maxsize=64)
def _compile_batched_prepare(
    heads: int,
    capacity: int,
    window: int,
    state_bytes: int,
    conv_bytes: int,
    group_dtype: torch.dtype,
    source_dtype: torch.dtype,
    live_dtype: torch.dtype,
    start_dtype: torch.dtype,
    record_slot_dtype: torch.dtype,
):
    layers = cute.sym_int64()
    batch = cute.sym_int64()
    groups_dim = cute.sym_int64()
    slots = cute.sym_int64()
    f_desc = make_fake_tensor(Int64, (layers, _DESCRIPTOR_COLUMNS))
    f_groups = make_fake_tensor(_INT_DTYPES[group_dtype], (layers,), divisibility=1)
    f_sources = make_fake_tensor(
        _INT_DTYPES[source_dtype],
        (groups_dim, batch),
        leading_dim=None,
        divisibility=1,
    )
    f_lives = make_fake_tensor(
        _INT_DTYPES[live_dtype],
        (groups_dim, batch),
        leading_dim=None,
        divisibility=1,
    )
    f_starts = make_fake_tensor(
        _INT_DTYPES[start_dtype],
        (cute.sym_int64(),),
        leading_dim=None,
        divisibility=1,
    )
    f_rslots = make_fake_tensor(
        _INT_DTYPES[record_slot_dtype],
        (batch,),
        leading_dim=None,
        divisibility=1,
    )
    f_slot_state = make_fake_tensor(Int32, (slots, 2), leading_dim=None, divisibility=1)
    f_snap = make_fake_tensor(Int32, (batch, 2), divisibility=1)
    f_u = make_fake_tensor(
        Float32,
        (slots, layers, heads, capacity, _DIM),
        leading_dim=None,
        divisibility=1,
    )
    f_k = make_fake_tensor(
        Float32,
        (slots, layers, heads, capacity, _DIM),
        leading_dim=None,
        divisibility=1,
    )
    f_d = make_fake_tensor(
        Float32,
        (slots, layers, heads, capacity, _DIM),
        leading_dim=None,
        divisibility=1,
    )
    kernel_obj = retained_batched_prepare(
        heads=heads,
        capacity=capacity,
        window=window,
        state_bytes=state_bytes,
        conv_bytes=conv_bytes,
        group_bytes=group_dtype.itemsize,
        source_bytes=source_dtype.itemsize,
        live_bytes=live_dtype.itemsize,
        start_bytes=start_dtype.itemsize,
        record_slot_bytes=record_slot_dtype.itemsize,
    )
    return cute.compile(
        kernel_obj,
        f_desc,
        f_groups,
        f_sources,
        f_lives,
        f_starts,
        f_rslots,
        f_slot_state,
        f_snap,
        f_u,
        f_k,
        f_d,
        Int64(1),
        Int64(1),
        Int64(1),
        Int64(1),
        Int64(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def cutedsl_batched_prepare_eligible(
    *,
    layers: int,
    batch: int,
    num_heads: int,
    head_dim: int,
    history_capacity: int,
    records: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> bool:
    """Return True when inputs match the CuTe DSL 128-dim aligned prepare fast path."""
    if head_dim != _DIM or history_capacity > 32:
        return False
    if batch > _MAX_GRID_X or num_heads > _MAX_GRID_YZ or layers > _MAX_GRID_YZ:
        return False
    # The FP32 fold loop narrows the record slot index to Int32 (slot32) to
    # save a register pair; `resident` bounds slot by record_slot_count ==
    # records[0].shape[0], so reject pools whose slot ids would not fit.
    if records[0].shape[0] > 0x7FFF_FFFF:
        return False
    for rec in records:
        if rec.stride(4) != 1 or (rec.data_ptr() & 15) != 0:
            return False
        if any((rec.stride(axis) & 3) != 0 for axis in range(4)):
            return False
    return True


def cutedsl_batched_prepare(
    *,
    descriptors: torch.Tensor,
    group_indices: torch.Tensor,
    source_indices: torch.Tensor,
    live_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    record_slots: torch.Tensor,
    record_slot_count: int,
    retained_correction: torch.Tensor,
    retained_key: torch.Tensor,
    retained_decay: torch.Tensor,
    retained_slot_state: torch.Tensor,
    prepared_round_state: torch.Tensor,
    history_capacity: int,
    draft_token_num: int,
    num_heads: int,
    conv_state_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
    splits: int,
) -> None:
    """Launch the single-kernel CuTe DSL retained batched prepare."""
    layers = descriptors.shape[0]
    batch = record_slots.numel()
    group_count = source_indices.shape[0]
    compiled = _compile_batched_prepare(
        num_heads,
        history_capacity,
        draft_token_num,
        recurrent_state_dtype.itemsize,
        conv_state_dtype.itemsize,
        group_indices.dtype,
        source_indices.dtype,
        live_indices.dtype,
        query_start_loc.dtype,
        record_slots.dtype,
    )
    compiled(
        descriptors.view(torch.int64),
        group_indices,
        source_indices,
        live_indices,
        query_start_loc,
        record_slots,
        retained_slot_state,
        prepared_round_state,
        retained_correction,
        retained_key,
        retained_decay,
        batch,
        layers,
        group_count,
        record_slot_count,
        splits,
    )
