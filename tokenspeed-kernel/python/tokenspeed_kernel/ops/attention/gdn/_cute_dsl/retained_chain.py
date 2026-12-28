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

"""Blackwell CuTe DSL BF16 and FP32 retained-history GDN chain verification."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cute.runtime import from_dlpack, make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.memory import SmemAllocator
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import ArchVersion, current_platform, pdl_enabled

_COMPILED: dict[tuple, object] = {}


@dsl_user_op
def _shfl_bfly_f32(val, offset, *, loc=None, ip=None):
    res = llvm.inline_asm(
        T.f32(),
        [val.ir_value(loc=loc, ip=ip), Int32(offset).ir_value(loc=loc, ip=ip)],
        "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
        "=f,f,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _shfl_down_f32(val, offset, *, loc=None, ip=None):
    res = llvm.inline_asm(
        T.f32(),
        [val.ir_value(loc=loc, ip=ip), Int32(offset).ir_value(loc=loc, ip=ip)],
        "shfl.sync.down.b32 $0, $1, $2, 31, 0xffffffff;",
        "=f,f,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _shfl_idx_f32(val, src_lane, *, loc=None, ip=None):
    res = llvm.inline_asm(
        T.f32(),
        [val.ir_value(loc=loc, ip=ip), Int32(src_lane).ir_value(loc=loc, ip=ip)],
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        "=f,f,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _bitcast_f32_to_i32(x, *, loc=None, ip=None):
    return Int32(llvm.bitcast(T.i32(), x.ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def _bitcast_i32_to_f32(x, *, loc=None, ip=None):
    return Float32(llvm.bitcast(T.f32(), x.ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def _load_gmem_i32_pred(ptr, pred, *, loc=None, ip=None):
    code = (
        "{ .reg .pred p;\n"
        "setp.ne.u32 p, $2, 0;\n"
        "mov.s32 $0, 0;\n"
        "@p ld.global.s32 $0, [$1];\n}"
    )
    res = llvm.inline_asm(
        T.i32(),
        [ptr.ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
        code,
        "=r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _load_gmem_bf16x4_to_f32_pred(ptr, pred, *, loc=None, ip=None):
    code = (
        "{ .reg .pred p; .reg .b32 lo, hi; .reg .b16 e0,e1,e2,e3;\n"
        "setp.ne.u32 p, $5, 0;\n"
        "mov.b32 lo, 0; mov.b32 hi, 0;\n"
        "@p ld.global.v2.b32 {lo,hi}, [$4];\n"
        "mov.b32 {e0,e1}, lo; mov.b32 {e2,e3}, hi;\n"
        "cvt.f32.bf16 $0, e0; cvt.f32.bf16 $1, e1;\n"
        "cvt.f32.bf16 $2, e2; cvt.f32.bf16 $3, e3;\n}"
    )
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [ptr.ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
        code,
        "=f,=f,=f,=f,l,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _load_gmem_bf16_to_f32_pred(ptr, pred, *, loc=None, ip=None):
    code = (
        "{ .reg .pred p; .reg .b16 e0;\n"
        "setp.ne.u32 p, $2, 0;\n"
        "mov.b16 e0, 0;\n"
        "@p ld.global.b16 e0, [$1];\n"
        "cvt.f32.bf16 $0, e0;\n}"
    )
    res = llvm.inline_asm(
        T.f32(),
        [ptr.ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
        code,
        "=f,l,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _load_gmem_f32_pred(ptr, pred, *, loc=None, ip=None):
    code = (
        "{ .reg .pred p;\n"
        "setp.ne.u32 p, $2, 0;\n"
        "mov.f32 $0, 0f00000000;\n"
        "@p ld.global.f32 $0, [$1];\n}"
    )
    res = llvm.inline_asm(
        T.f32(),
        [ptr.ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
        code,
        "=f,l,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _load_gmem_f32x2_pred(ptr, pred, *, loc=None, ip=None):
    code = (
        "{ .reg .pred p;\n"
        "setp.ne.u32 p, $3, 0;\n"
        "mov.f32 $0, 0f00000000; mov.f32 $1, 0f00000000;\n"
        "@p ld.global.v2.f32 {$0,$1}, [$2];\n}"
    )
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        [ptr.ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
        code,
        "=f,=f,l,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _load_gmem_f32x4_pred(ptr, pred, *, loc=None, ip=None):
    code = (
        "{ .reg .pred p;\n"
        "setp.ne.u32 p, $5, 0;\n"
        "mov.f32 $0, 0f00000000; mov.f32 $1, 0f00000000;\n"
        "mov.f32 $2, 0f00000000; mov.f32 $3, 0f00000000;\n"
        "@p ld.global.v4.f32 {$0,$1,$2,$3}, [$4];\n}"
    )
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [ptr.ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
        code,
        "=f,=f,=f,=f,l,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _store_gmem_f32x4(ptr, x0, x1, x2, x3, *, loc=None, ip=None):
    res = llvm.inline_asm(
        T.i32(),
        [x.ir_value(loc=loc, ip=ip) for x in (ptr, x0, x1, x2, x3)],
        "{ st.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0; }",
        "=r,l,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _split_bf16x2_pair(x0, x1, *, loc=None, ip=None):
    code = (
        "{ .reg .b16 h0, h1; .reg .f32 f0, f1, r0, r1;\n"
        "cvt.rn.bf16x2.f32 $0, $3, $2;\n"
        "mov.b32 {h0, h1}, $0;\n"
        "cvt.f32.bf16 f0, h0; cvt.f32.bf16 f1, h1;\n"
        "sub.f32 r0, $2, f0; sub.f32 r1, $3, f1;\n"
        "cvt.rn.bf16x2.f32 $1, r1, r0;\n}"
    )
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [x0.ir_value(loc=loc, ip=ip), x1.ir_value(loc=loc, ip=ip)],
        code,
        "=r,=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _store_smem_bf16x4(smem_ptr, x0, x1, x2, x3, *, loc=None, ip=None):
    res = llvm.inline_asm(
        T.i32(),
        [x.ir_value(loc=loc, ip=ip) for x in (smem_ptr, x0, x1, x2, x3)],
        "{ .reg .b32 p0, p1; cvt.rn.bf16x2.f32 p0, $3, $2; cvt.rn.bf16x2.f32 p1, $5, $4; st.shared.v2.b32 [$1], {p0, p1}; mov.u32 $0, 0; }",
        "=r,r,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _load_two_smem_bf16_as_tf32(ptr0, ptr1, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [ptr0.ir_value(loc=loc, ip=ip), ptr1.ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 e0, e1; ld.shared.u16 e0, [$2]; ld.shared.u16 e1, [$3]; shl.b32 $0, e0, 16; shl.b32 $1, e1, 16; }",
        "=r,=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ldmatrix2_tuple(pointer, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [pointer.ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0,$1},[$2];",
        "=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ldmatrix4_tuple(pointer, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [pointer.ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0,$1,$2,$3},[$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _split_tf32_x4_b32(a0, a1, a2, a3, *, loc=None, ip=None):
    code = """{
        .reg .f32 fa0, fa1, fa2, fa3, fh0, fh1, fh2, fh3, r0, r1, r2, r3;
        mov.b32 fa0, $8; mov.b32 fa1, $9; mov.b32 fa2, $10; mov.b32 fa3, $11;
        cvt.rn.tf32.f32 $0, fa0; cvt.rn.tf32.f32 $1, fa1;
        cvt.rn.tf32.f32 $2, fa2; cvt.rn.tf32.f32 $3, fa3;
        mov.b32 fh0, $0; mov.b32 fh1, $1; mov.b32 fh2, $2; mov.b32 fh3, $3;
        sub.f32 r0, fa0, fh0; sub.f32 r1, fa1, fh1;
        sub.f32 r2, fa2, fh2; sub.f32 r3, fa3, fh3;
        cvt.rn.tf32.f32 $4, r0; cvt.rn.tf32.f32 $5, r1;
        cvt.rn.tf32.f32 $6, r2; cvt.rn.tf32.f32 $7, r3;
    }"""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [x.ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3)],
        code,
        ",".join(["=r"] * 8 + ["r"] * 4),
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _split_tf32_x4_f32(a0, a1, a2, a3, *, loc=None, ip=None):
    code = """{
        .reg .f32 fh0, fh1, fh2, fh3, r0, r1, r2, r3;
        cvt.rn.tf32.f32 $0, $8; cvt.rn.tf32.f32 $1, $9;
        cvt.rn.tf32.f32 $2, $10; cvt.rn.tf32.f32 $3, $11;
        mov.b32 fh0, $0; mov.b32 fh1, $1; mov.b32 fh2, $2; mov.b32 fh3, $3;
        sub.f32 r0, $8, fh0; sub.f32 r1, $9, fh1;
        sub.f32 r2, $10, fh2; sub.f32 r3, $11, fh3;
        cvt.rn.tf32.f32 $4, r0; cvt.rn.tf32.f32 $5, r1;
        cvt.rn.tf32.f32 $6, r2; cvt.rn.tf32.f32 $7, r3;
    }"""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [x.ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3)],
        code,
        ",".join(["=r"] * 8 + ["f"] * 4),
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _split_tf32_x2_f32(b0, b1, *, loc=None, ip=None):
    code = """{
        .reg .f32 fb0, fb1, r0, r1;
        cvt.rn.tf32.f32 $0, $4; cvt.rn.tf32.f32 $1, $5;
        mov.b32 fb0, $0; mov.b32 fb1, $1;
        sub.f32 r0, $4, fb0; sub.f32 r1, $5, fb1;
        cvt.rn.tf32.f32 $2, r0; cvt.rn.tf32.f32 $3, r1;
    }"""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [b0.ir_value(loc=loc, ip=ip), b1.ir_value(loc=loc, ip=ip)],
        code,
        "=r,=r,=r,=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _mma_tf32_m16n8k8(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [x.ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)],
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};",
        ",".join(["=f"] * 4 + ["r"] * 6 + ["f"] * 4),
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _mma_bf16_tuple(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [x.ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};",
        ",".join(["=f"] * 4 + ["r"] * 6 + ["f"] * 4),
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [3], loc=loc, ip=ip)),
    )


class GdnRetainedBf16Kernel:
    """Blackwell BF16 retained-history GDN chain verify with slab-ring TMA and GQA reuse."""

    def __init__(
        self,
        heads: int,
        vheads: int,
        dim: int,
        normalize: bool,
        *,
        max_tokens: int,
        max_hist: int,
        aligned_retained: bool,
        heads_per_cta: int,
        bk: int,
        enable_pdl: bool,
    ) -> None:
        self.heads = heads
        self.vheads = vheads
        self.dim = dim
        self.normalize = normalize
        self.max_tokens = max_tokens
        self.n_groups = max_tokens // 4
        self.max_hist = max_hist
        self.num_hist_tiles = max_hist // 16
        self.num_hist_chunks = max_hist // 8
        self.use_smem_pb = (max_tokens > 4) or (max_hist > 16)
        self.aligned_retained = aligned_retained
        self.bv = 128
        self.bk = bk
        self.num_stages = dim // bk
        self.warps = 4
        self.block_threads = 128
        self.heads_per_cta = heads_per_cta
        self.enable_pdl = enable_pdl
        self.qk_stride = dim + 8
        self.width = heads * dim + vheads * (dim + 1)

    @cute.jit
    def __call__(
        self,
        q_ptr,
        k_ptr,
        v_ptr,
        a_ptr,
        b_ptr,
        A_log_ptr,
        dt_bias_ptr,
        o_ptr,
        indices_ptr,
        records_ptr,
        slots_ptr,
        prev_rows_ptr,
        prev_lens_ptr,
        state_tensor,
        batch: Int32,
        T_val: Int32,
        scale: Float32,
        stride_q_t: Int64,
        stride_k_t: Int64,
        stride_v_t: Int64,
        stride_a_t: Int64,
        stride_b_t: Int64,
        record_slot_stride: Int64,
        record_slot_count: Int64,
        stream: cuda.CUstream,
    ):
        g_state = cute.make_tensor(
            state_tensor.iterator,
            cute.make_layout(
                (
                    state_tensor.shape[2],
                    state_tensor.shape[3],
                    state_tensor.shape[1],
                    state_tensor.shape[0],
                ),
                stride=(
                    state_tensor.stride[2],
                    state_tensor.stride[3],
                    state_tensor.stride[1],
                    state_tensor.stride[0],
                ),
            ),
        )
        atom_kind = (
            warpgroup.SmemLayoutAtomKind.K_SW64
            if self.bk == 32
            else warpgroup.SmemLayoutAtomKind.K_SW128
        )
        smem_atom = warpgroup.make_smem_layout_atom(atom_kind, cutlass.BFloat16)
        stage_layout = cute.tile_to_shape(smem_atom, (self.bv, self.bk), (0, 1))
        state_atom, state_source = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            g_state,
            stage_layout,
            (self.bv, self.bk),
        )
        head_groups = self.vheads // self.heads_per_cta
        self.run(
            q_ptr,
            k_ptr,
            v_ptr,
            a_ptr,
            b_ptr,
            A_log_ptr,
            dt_bias_ptr,
            o_ptr,
            indices_ptr,
            records_ptr,
            slots_ptr,
            prev_rows_ptr,
            prev_lens_ptr,
            state_atom,
            state_source,
            batch,
            T_val,
            scale,
            stride_q_t,
            stride_k_t,
            stride_v_t,
            stride_a_t,
            stride_b_t,
            record_slot_stride,
            record_slot_count,
        ).launch(
            grid=(1, batch, head_groups),
            block=(self.block_threads, 1, 1),
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.jit
    def _issue_tma_slab(
        self,
        state_atom,
        state_source,
        s_stage,
        mbar_ptr,
        k_slab: Int32,
        i_hv: Int32,
        idx: Int32,
    ):
        tx_bytes = self.bv * self.bk * 2
        tile_g = cute.local_tile(
            state_source, (self.bv, self.bk), (Int32(0), k_slab, i_hv, idx)
        )
        dst, src = cpasync.tma_partition(
            state_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(s_stage, 0, 2),
            cute.group_modes(tile_g, 0, 2),
        )
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mbar_ptr, tx_bytes)
        cute.copy(state_atom, src, dst, tma_bar_ptr=mbar_ptr)

    @cute.kernel
    def run(
        self,
        q_ptr,
        k_ptr,
        v_ptr,
        a_ptr,
        b_ptr,
        A_log_ptr,
        dt_bias_ptr,
        o_ptr,
        indices_ptr,
        records_ptr,
        slots_ptr,
        prev_rows_ptr,
        prev_lens_ptr,
        state_atom,
        state_source,
        batch: Int32,
        T_val: Int32,
        scale: Float32,
        stride_q_t: Int64,
        stride_k_t: Int64,
        stride_v_t: Int64,
        stride_a_t: Int64,
        stride_b_t: Int64,
        record_slot_stride: Int64,
        record_slot_count: Int64,
    ):
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        tid = cute.arch.thread_idx()[0]
        warp = tid // 32
        lane = tid % 32
        i_n = Int64(cute.arch.block_idx()[1])
        head_groups = self.vheads // self.heads_per_cta
        hg_raw = cute.arch.block_idx()[2]
        hg = (hg_raw + cute.arch.block_idx()[1] % head_groups) % head_groups
        first_hv = hg * self.heads_per_cta
        i_h = first_hv // (self.vheads // self.heads)
        base_t = i_n * Int64(T_val)
        v_row = warp * 32 + lane

        inf_layout = cute.make_layout(9223372036854775807)
        a_t = cute.make_tensor(a_ptr, inf_layout)
        b_t = cute.make_tensor(b_ptr, inf_layout)
        A_log_t = cute.make_tensor(A_log_ptr, inf_layout)
        dt_bias_t = cute.make_tensor(dt_bias_ptr, inf_layout)
        o_t = cute.make_tensor(o_ptr, inf_layout)
        indices_t = cute.make_tensor(indices_ptr, inf_layout)
        records_t = cute.make_tensor(records_ptr, inf_layout)
        slots_t = cute.make_tensor(slots_ptr, inf_layout)
        prev_rows_t = cute.make_tensor(prev_rows_ptr, inf_layout)

        # Prefetch Q/K in parallel with request metadata reads.
        raw_rows = []
        for ri in cutlass.range_constexpr(2 * self.n_groups):
            r = ri * 4 + warp
            t = r // 2
            is_key_r = (r & 1) != 0
            pred_t = Int32(1) if t < T_val else Int32(0)
            base_ptr = k_ptr.toint() if is_key_r else q_ptr.toint()
            st_t = stride_k_t if is_key_r else stride_q_t
            row_byte_base = base_ptr + (
                (base_t + Int64(t)) * st_t + Int64(i_h * self.dim)
            ) * Int64(2)
            raw_rows.append(
                _load_gmem_bf16x4_to_f32_pred(row_byte_base + Int64(lane * 8), pred_t)
            )

        idx_raw = Int64(indices_t[i_n])
        slot = Int64(slots_t[i_n])
        prev = Int64(prev_rows_t[i_n])

        if idx_raw < Int64(0):
            for gh in cutlass.range_constexpr(self.heads_per_cta):
                i_hv = first_hv + gh
                for t in cutlass.range_constexpr(self.max_tokens):
                    if t < T_val:
                        o_t[
                            ((base_t + Int64(t)) * Int64(self.vheads) + Int64(i_hv))
                            * Int64(self.dim)
                            + Int64(v_row)
                        ] = cutlass.BFloat16(0.0)
        else:
            idx = Int32(idx_raw)
            self._run_live(
                tuple(raw_rows),
                v_ptr,
                a_t,
                b_t,
                A_log_t,
                dt_bias_t,
                o_t,
                records_ptr,
                records_t,
                prev_lens_ptr,
                state_atom,
                state_source,
                warp,
                lane,
                first_hv,
                i_h,
                idx,
                slot,
                prev,
                base_t,
                v_row,
                T_val,
                scale,
                stride_v_t,
                stride_a_t,
                stride_b_t,
                record_slot_stride,
                record_slot_count,
            )

    @cute.jit
    def _apply_hist_chunk(
        self,
        d_chunk,
        w_lane: Float32,
        r_offset: int,
        pb_list,
        c0_0,
        c1_0,
        c0_1,
        c1_1,
        s_scratch,
        w_scratch_base: Int32,
        lane: Int32,
        mma_row: Int32,
        mma_col: Int32,
    ):
        c_hi_w = (lane >> Int32(3)) & Int32(1)
        c_lo_w = lane & Int32(7)
        rd_base0 = w_scratch_base + mma_col * Int32(8) + mma_row
        rd_base1 = w_scratch_base + (mma_col ^ Int32(1)) * Int32(8) + mma_row

        c00_0, c01_0, c02_0, c03_0 = c0_0
        c10_0, c11_0, c12_0, c13_0 = c1_0
        c00_1, c01_1, c02_1, c03_1 = c0_1
        c10_1, c11_1, c12_1, c13_1 = c1_1

        cute.arch.sync_warp()
        for r in cutlass.range_constexpr(8):
            wr = _shfl_idx_f32(w_lane, r_offset + r)
            if lane < Int32(16):
                r_pair = r >> 1
                r_odd = r & 1
                addr = (
                    (Int32(r_odd * 2) + c_hi_w) * Int32(32)
                    + ((Int32(r_pair) ^ c_hi_w) * Int32(8))
                    + c_lo_w
                )
                s_scratch[w_scratch_base + addr] = d_chunk[r] * wr
        cute.arch.sync_warp()
        a0h_u0, a0l_u0 = _split_bf16x2_pair(
            s_scratch[rd_base0], s_scratch[rd_base0 + Int32(64)]
        )
        a1h_u0, a1l_u0 = _split_bf16x2_pair(
            s_scratch[rd_base1 + Int32(32)], s_scratch[rd_base1 + Int32(96)]
        )
        pb_h0, pb_l0 = pb_list[0]
        c00_0, c01_0, c02_0, c03_0 = _mma_bf16_tuple(
            a0h_u0,
            a1h_u0,
            Int32(0),
            Int32(0),
            pb_l0,
            Int32(0),
            c00_0,
            c01_0,
            c02_0,
            c03_0,
        )
        c00_0, c01_0, c02_0, c03_0 = _mma_bf16_tuple(
            a0l_u0,
            a1l_u0,
            Int32(0),
            Int32(0),
            pb_h0,
            Int32(0),
            c00_0,
            c01_0,
            c02_0,
            c03_0,
        )
        c00_0, c01_0, c02_0, c03_0 = _mma_bf16_tuple(
            a0h_u0,
            a1h_u0,
            Int32(0),
            Int32(0),
            pb_h0,
            Int32(0),
            c00_0,
            c01_0,
            c02_0,
            c03_0,
        )
        if cutlass.const_expr(self.n_groups > 1):
            pb_h1, pb_l1 = pb_list[1]
            c00_1, c01_1, c02_1, c03_1 = _mma_bf16_tuple(
                a0h_u0,
                a1h_u0,
                Int32(0),
                Int32(0),
                pb_l1,
                Int32(0),
                c00_1,
                c01_1,
                c02_1,
                c03_1,
            )
            c00_1, c01_1, c02_1, c03_1 = _mma_bf16_tuple(
                a0l_u0,
                a1l_u0,
                Int32(0),
                Int32(0),
                pb_h1,
                Int32(0),
                c00_1,
                c01_1,
                c02_1,
                c03_1,
            )
            c00_1, c01_1, c02_1, c03_1 = _mma_bf16_tuple(
                a0h_u0,
                a1h_u0,
                Int32(0),
                Int32(0),
                pb_h1,
                Int32(0),
                c00_1,
                c01_1,
                c02_1,
                c03_1,
            )

        cute.arch.sync_warp()
        for r in cutlass.range_constexpr(8):
            wr = _shfl_idx_f32(w_lane, r_offset + r)
            if lane >= Int32(16):
                r_pair = r >> 1
                r_odd = r & 1
                addr = (
                    (Int32(r_odd * 2) + c_hi_w) * Int32(32)
                    + ((Int32(r_pair) ^ c_hi_w) * Int32(8))
                    + c_lo_w
                )
                s_scratch[w_scratch_base + addr] = d_chunk[r] * wr
        cute.arch.sync_warp()
        a0h_u1, a0l_u1 = _split_bf16x2_pair(
            s_scratch[rd_base0], s_scratch[rd_base0 + Int32(64)]
        )
        a1h_u1, a1l_u1 = _split_bf16x2_pair(
            s_scratch[rd_base1 + Int32(32)], s_scratch[rd_base1 + Int32(96)]
        )
        c10_0, c11_0, c12_0, c13_0 = _mma_bf16_tuple(
            a0h_u1,
            a1h_u1,
            Int32(0),
            Int32(0),
            pb_l0,
            Int32(0),
            c10_0,
            c11_0,
            c12_0,
            c13_0,
        )
        c10_0, c11_0, c12_0, c13_0 = _mma_bf16_tuple(
            a0l_u1,
            a1l_u1,
            Int32(0),
            Int32(0),
            pb_h0,
            Int32(0),
            c10_0,
            c11_0,
            c12_0,
            c13_0,
        )
        c10_0, c11_0, c12_0, c13_0 = _mma_bf16_tuple(
            a0h_u1,
            a1h_u1,
            Int32(0),
            Int32(0),
            pb_h0,
            Int32(0),
            c10_0,
            c11_0,
            c12_0,
            c13_0,
        )
        if cutlass.const_expr(self.n_groups > 1):
            pb_h1, pb_l1 = pb_list[1]
            c10_1, c11_1, c12_1, c13_1 = _mma_bf16_tuple(
                a0h_u1,
                a1h_u1,
                Int32(0),
                Int32(0),
                pb_l1,
                Int32(0),
                c10_1,
                c11_1,
                c12_1,
                c13_1,
            )
            c10_1, c11_1, c12_1, c13_1 = _mma_bf16_tuple(
                a0l_u1,
                a1l_u1,
                Int32(0),
                Int32(0),
                pb_h1,
                Int32(0),
                c10_1,
                c11_1,
                c12_1,
                c13_1,
            )
            c10_1, c11_1, c12_1, c13_1 = _mma_bf16_tuple(
                a0h_u1,
                a1h_u1,
                Int32(0),
                Int32(0),
                pb_h1,
                Int32(0),
                c10_1,
                c11_1,
                c12_1,
                c13_1,
            )

        return (
            (c00_0, c01_0, c02_0, c03_0),
            (c10_0, c11_0, c12_0, c13_0),
            (c00_1, c01_1, c02_1, c03_1),
            (c10_1, c11_1, c12_1, c13_1),
        )

    @cute.jit
    def _project_hist_tile_smem(
        self,
        ht: int,
        pk0_r0_lo,
        pk0_r0_hi,
        pk0_r1_lo,
        pk0_r1_hi,
        pk1_r0_lo,
        pk1_r0_hi,
        pk1_r1_lo,
        pk1_r1_hi,
        b_regs,
        s_qk_base: Int32,
        b_r: Int32,
        b_half: Int32,
        s_proj4,
        s_pb,
        length: Int32,
        warp: Int32,
        lane: Int32,
        mma_row: Int32,
        mma_col: Int32,
    ):
        a0h_0, a0l_0 = _split_bf16x2_pair(pk0_r0_lo[0], pk0_r0_lo[1])
        a1h_0, a1l_0 = _split_bf16x2_pair(pk0_r1_lo[0], pk0_r1_lo[1])
        a2h_0, a2l_0 = _split_bf16x2_pair(pk0_r0_hi[0], pk0_r0_hi[1])
        a3h_0, a3l_0 = _split_bf16x2_pair(pk0_r1_hi[0], pk0_r1_hi[1])
        a0h_1, a0l_1 = _split_bf16x2_pair(pk1_r0_lo[0], pk1_r0_lo[1])
        a1h_1, a1l_1 = _split_bf16x2_pair(pk1_r1_lo[0], pk1_r1_lo[1])
        a2h_1, a2l_1 = _split_bf16x2_pair(pk1_r0_hi[0], pk1_r0_hi[1])
        a3h_1, a3l_1 = _split_bf16x2_pair(pk1_r1_hi[0], pk1_r1_hi[1])

        p_xor = (mma_row >> Int32(2)) & Int32(1)
        pc0 = (mma_col * Int32(2)) ^ p_xor
        pc1 = (mma_col * Int32(2) + Int32(1)) ^ p_xor
        pw_base = warp * Int32(128)
        r0_p = mma_col * Int32(2)
        r1_p = r0_p + Int32(1)
        x0_p = (r0_p >> Int32(2)) & Int32(1)
        idx_a = r0_p * Int32(8) + (mma_row ^ x0_p)
        idx_b = r1_p * Int32(8) + (mma_row ^ x0_p)
        idx_c = (r0_p + Int32(8)) * Int32(8) + (mma_row ^ x0_p)
        idx_d = (r1_p + Int32(8)) * Int32(8) + (mma_row ^ x0_p)

        for ng in cutlass.range_constexpr(self.n_groups):
            if cutlass.const_expr(self.max_tokens == 4):
                b0_0, b1_0 = b_regs[0], b_regs[1]
                b0_1, b1_1 = b_regs[2], b_regs[3]
                if warp == 1:
                    b0_0, b1_0 = b_regs[4], b_regs[5]
                    b0_1, b1_1 = b_regs[6], b_regs[7]
                elif warp == 2:
                    b0_0, b1_0 = b_regs[8], b_regs[9]
                    b0_1, b1_1 = b_regs[10], b_regs[11]
                elif warp == 3:
                    b0_0, b1_0 = b_regs[12], b_regs[13]
                    b0_1, b1_1 = b_regs[14], b_regs[15]
            else:
                ng_row_base = s_qk_base + Int32(
                    ((ng * 8 + b_r) * self.qk_stride + b_half) * 2
                )
                b0_0, b1_0 = _ldmatrix2_tuple(ng_row_base + warp * Int32(64))
                b0_1, b1_1 = _ldmatrix2_tuple(
                    ng_row_base + warp * Int32(64) + Int32(32)
                )

            ph0, ph1, ph2, ph3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            pl0, pl1, pl2, pl3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            ph0, ph1, ph2, ph3 = _mma_bf16_tuple(
                a0h_0, a1h_0, a2h_0, a3h_0, b0_0, b1_0, ph0, ph1, ph2, ph3
            )
            pl0, pl1, pl2, pl3 = _mma_bf16_tuple(
                a0l_0, a1l_0, a2l_0, a3l_0, b0_0, b1_0, pl0, pl1, pl2, pl3
            )
            ph0, ph1, ph2, ph3 = _mma_bf16_tuple(
                a0h_1, a1h_1, a2h_1, a3h_1, b0_1, b1_1, ph0, ph1, ph2, ph3
            )
            pl0, pl1, pl2, pl3 = _mma_bf16_tuple(
                a0l_1, a1l_1, a2l_1, a3l_1, b0_1, b1_1, pl0, pl1, pl2, pl3
            )

            s_proj4[pw_base + mma_row * Int32(8) + pc0] = ph0 + pl0
            s_proj4[pw_base + mma_row * Int32(8) + pc1] = ph1 + pl1
            s_proj4[pw_base + (mma_row + Int32(8)) * Int32(8) + pc0] = ph2 + pl2
            s_proj4[pw_base + (mma_row + Int32(8)) * Int32(8) + pc1] = ph3 + pl3
            cute.arch.sync_threads()

            if warp == 0:
                p_a = (
                    s_proj4[idx_a]
                    + s_proj4[Int32(128) + idx_a]
                    + s_proj4[Int32(256) + idx_a]
                    + s_proj4[Int32(384) + idx_a]
                )
                p_b = (
                    s_proj4[idx_b]
                    + s_proj4[Int32(128) + idx_b]
                    + s_proj4[Int32(256) + idx_b]
                    + s_proj4[Int32(384) + idx_b]
                )
                pb_h, pb_l = _split_bf16x2_pair(p_a, p_b)
                ch_lo = ht * 2
                s_pb[(ch_lo * self.n_groups + ng) * 2, lane] = pb_h
                s_pb[(ch_lo * self.n_groups + ng) * 2 + 1, lane] = pb_l
                if length > Int32(ht * 16 + 8):
                    p_c = (
                        s_proj4[idx_c]
                        + s_proj4[Int32(128) + idx_c]
                        + s_proj4[Int32(256) + idx_c]
                        + s_proj4[Int32(384) + idx_c]
                    )
                    p_d = (
                        s_proj4[idx_d]
                        + s_proj4[Int32(128) + idx_d]
                        + s_proj4[Int32(256) + idx_d]
                        + s_proj4[Int32(384) + idx_d]
                    )
                    pb_hh, pb_hl = _split_bf16x2_pair(p_c, p_d)
                    ch_hi = ht * 2 + 1
                    s_pb[(ch_hi * self.n_groups + ng) * 2, lane] = pb_hh
                    s_pb[(ch_hi * self.n_groups + ng) * 2 + 1, lane] = pb_hl
            cute.arch.sync_threads()

    @cute.jit
    def _run_live(
        self,
        raw_rows,
        v_ptr,
        a_t,
        b_t,
        A_log_t,
        dt_bias_t,
        o_t,
        records_ptr,
        records_t,
        prev_lens_ptr,
        state_atom,
        state_source,
        warp: Int32,
        lane: Int32,
        first_hv: Int32,
        i_h: Int32,
        idx: Int32,
        slot: Int64,
        prev: Int64,
        base_t: Int64,
        v_row: Int32,
        T_val: Int32,
        scale: Float32,
        stride_v_t: Int64,
        stride_a_t: Int64,
        stride_b_t: Int64,
        record_slot_stride: Int64,
        record_slot_count: Int64,
    ):
        record_base = slot * record_slot_stride
        live_slot = (slot > Int64(0)) & (slot < record_slot_count - Int64(1))
        pred_len = Int32(1) if (live_slot & (prev >= Int64(0))) else Int32(0)

        # Dynamic SMEM stays at 37,728 B (<= 37,888 B for 6 CTAs/SM) when max_tokens=4, max_hist=16.
        smem = SmemAllocator()
        atom_kind = (
            warpgroup.SmemLayoutAtomKind.K_SW64
            if self.bk == 32
            else warpgroup.SmemLayoutAtomKind.K_SW128
        )
        smem_atom = warpgroup.make_smem_layout_atom(atom_kind, cutlass.BFloat16)
        s_h0_layout = cute.tile_to_shape(
            smem_atom, (self.bv, self.bk, self.num_stages), (0, 1, 2)
        )
        s_h0 = smem.allocate_tensor(cutlass.BFloat16, s_h0_layout, byte_alignment=128)
        s_qk_raw = smem.allocate_tensor(
            Float32, cute.make_layout(544 * self.n_groups), byte_alignment=128
        )
        s_qk_base = s_qk_raw.iterator.toint()
        s_proj4 = smem.allocate_tensor(
            Float32, cute.make_layout(512), byte_alignment=16
        )
        s_pb = None
        if cutlass.const_expr(self.use_smem_pb):
            s_pb = smem.allocate_tensor(
                Int32,
                cute.make_layout(
                    (self.num_hist_chunks * self.n_groups * 2, 32), stride=(32, 1)
                ),
                byte_alignment=16,
            )
        if cutlass.const_expr(self.max_tokens == 4):
            s_gram = smem.allocate_tensor(
                Float32, cute.make_layout((4, 32), stride=(32, 1)), byte_alignment=16
            )
        else:
            s_gram = smem.allocate_tensor(
                Float32, cute.make_layout(128), byte_alignment=16
            )
        s_meta = smem.allocate_tensor(
            Float32,
            cute.make_layout((4, 2 * self.max_tokens), stride=(2 * self.max_tokens, 1)),
            byte_alignment=16,
        )
        s_gain = smem.allocate_tensor(
            Float32, cute.make_layout(2 * self.max_tokens), byte_alignment=16
        )
        s_full_mbar = smem.allocate_tensor(
            Int64, cute.make_layout(self.num_stages), byte_alignment=8
        )
        s_empty_mbar = smem.allocate_tensor(
            Int64, cute.make_layout(self.num_stages), byte_alignment=8
        )

        mma_row = lane // 4
        mma_col = lane % 4

        length = _load_gmem_i32_pred(prev_lens_ptr.toint() + prev * Int64(4), pred_len)
        if warp == 0:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(self.num_stages):
                    cute.arch.mbarrier_init(s_full_mbar.iterator + s, 1)
                    if cutlass.const_expr(self.heads_per_cta > 1):
                        cute.arch.mbarrier_init(
                            s_empty_mbar.iterator + s, self.block_threads
                        )
            cute.arch.mbarrier_init_fence()
            for s in cutlass.range_constexpr(self.num_stages):
                self._issue_tma_slab(
                    state_atom,
                    state_source,
                    s_h0[None, None, s],
                    s_full_mbar.iterator + s,
                    Int32(s),
                    first_hv,
                    idx,
                )

        store_key_flag = live_slot & (
            (first_hv % (self.vheads // self.heads)) == Int32(0)
        )
        for ri in cutlass.range_constexpr(2 * self.n_groups):
            r = ri * 4 + warp
            t = r // 2
            is_key_r = (r & 1) != 0
            rv0, rv1, rv2, rv3 = raw_rows[ri]
            norm = Float32(1.0)
            if cutlass.const_expr(self.normalize):
                sq_sum = rv0 * rv0 + rv1 * rv1 + rv2 * rv2 + rv3 * rv3
                sq_sum = sq_sum + _shfl_bfly_f32(sq_sum, 16)
                sq_sum = sq_sum + _shfl_bfly_f32(sq_sum, 8)
                sq_sum = sq_sum + _shfl_bfly_f32(sq_sum, 4)
                sq_sum = sq_sum + _shfl_bfly_f32(sq_sum, 2)
                sq_sum = sq_sum + _shfl_bfly_f32(sq_sum, 1)
                norm = cute.math.rsqrt(sq_sum + Float32(1e-6), fastmath=True)
            if not is_key_r:
                norm = norm * scale

            bits = _bitcast_f32_to_i32(norm)
            exponent = bits & Int32(0x7F800000)
            is_normal = (exponent > Int32(0)) & (exponent < Int32(0x7F800000))
            power = (
                _bitcast_i32_to_f32(bits & Int32(-0x00800000)) if is_normal else norm
            )
            gain = (
                _bitcast_i32_to_f32((bits & Int32(0x7FFFFF)) | Int32(0x3F800000))
                if is_normal
                else Float32(1.0)
            )
            if lane == 0:
                s_gain[r] = gain

            smem_row_addr = s_qk_base + Int32(r * self.qk_stride * 2)
            _store_smem_bf16x4(
                smem_row_addr + Int32(lane * 8),
                rv0 * power,
                rv1 * power,
                rv2 * power,
                rv3 * power,
            )
            if is_key_r & store_key_flag & (t < T_val):
                dst_base = records_ptr.toint() + (
                    record_base
                    + (Int64(length) + Int64(t)) * Int64(self.width)
                    + Int64(i_h * self.dim)
                ) * Int64(4)
                if cutlass.const_expr(self.aligned_retained):
                    _store_gmem_f32x4(
                        dst_base + Int64(lane * 16),
                        rv0 * norm,
                        rv1 * norm,
                        rv2 * norm,
                        rv3 * norm,
                    )
                else:
                    k_off = (
                        record_base
                        + (Int64(length) + Int64(t)) * Int64(self.width)
                        + Int64(i_h * self.dim)
                        + Int64(lane * 4)
                    )
                    records_t[k_off + Int64(0)] = rv0 * norm
                    records_t[k_off + Int64(1)] = rv1 * norm
                    records_t[k_off + Int64(2)] = rv2 * norm
                    records_t[k_off + Int64(3)] = rv3 * norm

        pred_r0 = Int32(1) if mma_row < length else Int32(0)
        pred_r1 = Int32(1) if (mma_row + Int32(8)) < length else Int32(0)
        pk_r0_base = records_ptr.toint() + (
            record_base
            + Int64(mma_row) * Int64(self.width)
            + Int64(i_h * self.dim)
            + Int64(warp * 32 + mma_col * 2)
        ) * Int64(4)
        pk_r1_base = pk_r0_base + Int64(8) * Int64(self.width) * Int64(4)
        z2 = (Float32(0.0), Float32(0.0))
        pk0_r0_lo, pk0_r0_hi = z2, z2
        pk0_r1_lo, pk0_r1_hi = z2, z2
        if length > Int32(0):
            if cutlass.const_expr(self.aligned_retained):
                pk0_r0_lo = _load_gmem_f32x2_pred(pk_r0_base, pred_r0)
                pk0_r0_hi = _load_gmem_f32x2_pred(pk_r0_base + Int64(32), pred_r0)
                if length > Int32(8):
                    pk0_r1_lo = _load_gmem_f32x2_pred(pk_r1_base, pred_r1)
                    pk0_r1_hi = _load_gmem_f32x2_pred(pk_r1_base + Int64(32), pred_r1)
            else:
                pk0_r0_lo = (
                    _load_gmem_f32_pred(pk_r0_base, pred_r0),
                    _load_gmem_f32_pred(pk_r0_base + Int64(4), pred_r0),
                )
                pk0_r0_hi = (
                    _load_gmem_f32_pred(pk_r0_base + Int64(32), pred_r0),
                    _load_gmem_f32_pred(pk_r0_base + Int64(36), pred_r0),
                )
                if length > Int32(8):
                    pk0_r1_lo = (
                        _load_gmem_f32_pred(pk_r1_base, pred_r1),
                        _load_gmem_f32_pred(pk_r1_base + Int64(4), pred_r1),
                    )
                    pk0_r1_hi = (
                        _load_gmem_f32_pred(pk_r1_base + Int64(32), pred_r1),
                        _load_gmem_f32_pred(pk_r1_base + Int64(36), pred_r1),
                    )

        cute.arch.sync_threads()

        b_r = lane % 8
        b_half = ((lane % 16) // 8) * 8
        b_row_base = s_qk_base + Int32((b_r * self.qk_stride + b_half) * 2)
        b_row_base_1 = s_qk_base + Int32(((8 + b_r) * self.qk_stride + b_half) * 2)
        b_regs = []
        if cutlass.const_expr(self.max_tokens == 4):
            for ks in cutlass.range_constexpr(8):
                bf0, bf1 = _ldmatrix2_tuple(b_row_base + Int32(ks * 32))
                b_regs.append(bf0)
                b_regs.append(bf1)
            g0, g1, g2, g3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            for ks in cutlass.range_constexpr(8):
                bf0 = b_regs[ks * 2]
                bf1 = b_regs[ks * 2 + 1]
                g0, g1, g2, g3 = _mma_bf16_tuple(
                    bf0, Int32(0), bf1, Int32(0), bf0, bf1, g0, g1, g2, g3
                )
            s_gram[warp, lane] = g1 * s_gain[mma_row] * s_gain[mma_col * 2 + 1]
        else:
            g0_0, g1_0, g2_0, g3_0 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            g0_1, g1_1, g2_1, g3_1 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            for ks in cutlass.range_constexpr(8):
                bf0_0, bf1_0 = _ldmatrix2_tuple(b_row_base + Int32(ks * 32))
                bf0_1, bf1_1 = _ldmatrix2_tuple(b_row_base_1 + Int32(ks * 32))
                g0_0, g1_0, g2_0, g3_0 = _mma_bf16_tuple(
                    bf0_0, bf0_1, bf1_0, bf1_1, bf0_0, bf1_0, g0_0, g1_0, g2_0, g3_0
                )
                g0_1, g1_1, g2_1, g3_1 = _mma_bf16_tuple(
                    bf0_0, bf0_1, bf1_0, bf1_1, bf0_1, bf1_1, g0_1, g1_1, g2_1, g3_1
                )
            if warp == 0:
                gk0 = s_gain[mma_col * Int32(2) + Int32(1)]
                gk1 = s_gain[Int32(8) + mma_col * Int32(2) + Int32(1)]
                gr0 = s_gain[mma_row]
                gr1 = s_gain[mma_row + Int32(8)]
                s_gram[mma_row * Int32(8) + mma_col] = g1_0 * gr0 * gk0
                s_gram[(mma_row + Int32(8)) * Int32(8) + mma_col] = g3_0 * gr1 * gk0
                s_gram[mma_row * Int32(8) + Int32(4) + mma_col] = g1_1 * gr0 * gk1
                s_gram[(mma_row + Int32(8)) * Int32(8) + Int32(4) + mma_col] = (
                    g3_1 * gr1 * gk1
                )

        pb_lo_h, pb_lo_l = Int32(0), Int32(0)
        pb_hi_h, pb_hi_l = Int32(0), Int32(0)
        if length > Int32(0):
            pk1_r0_lo, pk1_r0_hi = z2, z2
            pk1_r1_lo, pk1_r1_hi = z2, z2
            if cutlass.const_expr(self.aligned_retained):
                pk1_r0_lo = _load_gmem_f32x2_pred(pk_r0_base + Int64(64), pred_r0)
                pk1_r0_hi = _load_gmem_f32x2_pred(pk_r0_base + Int64(96), pred_r0)
                if length > Int32(8):
                    pk1_r1_lo = _load_gmem_f32x2_pred(pk_r1_base + Int64(64), pred_r1)
                    pk1_r1_hi = _load_gmem_f32x2_pred(pk_r1_base + Int64(96), pred_r1)
            else:
                pk1_r0_lo = (
                    _load_gmem_f32_pred(pk_r0_base + Int64(64), pred_r0),
                    _load_gmem_f32_pred(pk_r0_base + Int64(68), pred_r0),
                )
                pk1_r0_hi = (
                    _load_gmem_f32_pred(pk_r0_base + Int64(96), pred_r0),
                    _load_gmem_f32_pred(pk_r0_base + Int64(100), pred_r0),
                )
                if length > Int32(8):
                    pk1_r1_lo = (
                        _load_gmem_f32_pred(pk_r1_base + Int64(64), pred_r1),
                        _load_gmem_f32_pred(pk_r1_base + Int64(68), pred_r1),
                    )
                    pk1_r1_hi = (
                        _load_gmem_f32_pred(pk_r1_base + Int64(96), pred_r1),
                        _load_gmem_f32_pred(pk_r1_base + Int64(100), pred_r1),
                    )

            if cutlass.const_expr(not self.use_smem_pb):
                b0_0, b1_0 = b_regs[0], b_regs[1]
                b0_1, b1_1 = b_regs[2], b_regs[3]
                if warp == 1:
                    b0_0, b1_0 = b_regs[4], b_regs[5]
                    b0_1, b1_1 = b_regs[6], b_regs[7]
                elif warp == 2:
                    b0_0, b1_0 = b_regs[8], b_regs[9]
                    b0_1, b1_1 = b_regs[10], b_regs[11]
                elif warp == 3:
                    b0_0, b1_0 = b_regs[12], b_regs[13]
                    b0_1, b1_1 = b_regs[14], b_regs[15]

                ph0, ph1, ph2, ph3 = (
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                )
                pl0, pl1, pl2, pl3 = (
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                )
                a0h, a0l = _split_bf16x2_pair(pk0_r0_lo[0], pk0_r0_lo[1])
                a1h, a1l = _split_bf16x2_pair(pk0_r1_lo[0], pk0_r1_lo[1])
                a2h, a2l = _split_bf16x2_pair(pk0_r0_hi[0], pk0_r0_hi[1])
                a3h, a3l = _split_bf16x2_pair(pk0_r1_hi[0], pk0_r1_hi[1])
                ph0, ph1, ph2, ph3 = _mma_bf16_tuple(
                    a0h, a1h, a2h, a3h, b0_0, b1_0, ph0, ph1, ph2, ph3
                )
                pl0, pl1, pl2, pl3 = _mma_bf16_tuple(
                    a0l, a1l, a2l, a3l, b0_0, b1_0, pl0, pl1, pl2, pl3
                )
                a0h, a0l = _split_bf16x2_pair(pk1_r0_lo[0], pk1_r0_lo[1])
                a1h, a1l = _split_bf16x2_pair(pk1_r1_lo[0], pk1_r1_lo[1])
                a2h, a2l = _split_bf16x2_pair(pk1_r0_hi[0], pk1_r0_hi[1])
                a3h, a3l = _split_bf16x2_pair(pk1_r1_hi[0], pk1_r1_hi[1])
                ph0, ph1, ph2, ph3 = _mma_bf16_tuple(
                    a0h, a1h, a2h, a3h, b0_1, b1_1, ph0, ph1, ph2, ph3
                )
                pl0, pl1, pl2, pl3 = _mma_bf16_tuple(
                    a0l, a1l, a2l, a3l, b0_1, b1_1, pl0, pl1, pl2, pl3
                )

                p_xor = (mma_row >> Int32(2)) & Int32(1)
                pc0 = (mma_col * Int32(2)) ^ p_xor
                pc1 = (mma_col * Int32(2) + Int32(1)) ^ p_xor
                pw_base = warp * Int32(128)
                s_proj4[pw_base + mma_row * Int32(8) + pc0] = ph0 + pl0
                s_proj4[pw_base + mma_row * Int32(8) + pc1] = ph1 + pl1
                s_proj4[pw_base + (mma_row + Int32(8)) * Int32(8) + pc0] = ph2 + pl2
                s_proj4[pw_base + (mma_row + Int32(8)) * Int32(8) + pc1] = ph3 + pl3

                cute.arch.sync_threads()

                r0_p = mma_col * Int32(2)
                r1_p = r0_p + Int32(1)
                x0_p = (r0_p >> Int32(2)) & Int32(1)
                idx_a = r0_p * Int32(8) + (mma_row ^ x0_p)
                idx_b = r1_p * Int32(8) + (mma_row ^ x0_p)
                p_a = (
                    s_proj4[idx_a]
                    + s_proj4[Int32(128) + idx_a]
                    + s_proj4[Int32(256) + idx_a]
                    + s_proj4[Int32(384) + idx_a]
                )
                p_b = (
                    s_proj4[idx_b]
                    + s_proj4[Int32(128) + idx_b]
                    + s_proj4[Int32(256) + idx_b]
                    + s_proj4[Int32(384) + idx_b]
                )
                pb_lo_h, pb_lo_l = _split_bf16x2_pair(p_a, p_b)
                if length > Int32(8):
                    idx_c = (r0_p + Int32(8)) * Int32(8) + (mma_row ^ x0_p)
                    idx_d = (r1_p + Int32(8)) * Int32(8) + (mma_row ^ x0_p)
                    p_c = (
                        s_proj4[idx_c]
                        + s_proj4[Int32(128) + idx_c]
                        + s_proj4[Int32(256) + idx_c]
                        + s_proj4[Int32(384) + idx_c]
                    )
                    p_d = (
                        s_proj4[idx_d]
                        + s_proj4[Int32(128) + idx_d]
                        + s_proj4[Int32(256) + idx_d]
                        + s_proj4[Int32(384) + idx_d]
                    )
                    pb_hi_h, pb_hi_l = _split_bf16x2_pair(p_c, p_d)
            else:
                self._project_hist_tile_smem(
                    0,
                    pk0_r0_lo,
                    pk0_r0_hi,
                    pk0_r1_lo,
                    pk0_r1_hi,
                    pk1_r0_lo,
                    pk1_r0_hi,
                    pk1_r1_lo,
                    pk1_r1_hi,
                    b_regs,
                    s_qk_base,
                    b_r,
                    b_half,
                    s_proj4,
                    s_pb,
                    length,
                    warp,
                    lane,
                    mma_row,
                    mma_col,
                )
                if cutlass.const_expr(self.num_hist_tiles > 1):
                    if length > Int32(16):
                        pred_t1_r0 = (
                            Int32(1) if (mma_row + Int32(16)) < length else Int32(0)
                        )
                        pred_t1_r1 = (
                            Int32(1) if (mma_row + Int32(24)) < length else Int32(0)
                        )
                        pk_t1_r0 = pk_r0_base + Int64(16) * Int64(self.width) * Int64(4)
                        pk_t1_r1 = pk_r0_base + Int64(24) * Int64(self.width) * Int64(4)
                        t1_0_r0_lo, t1_0_r0_hi = z2, z2
                        t1_0_r1_lo, t1_0_r1_hi = z2, z2
                        t1_1_r0_lo, t1_1_r0_hi = z2, z2
                        t1_1_r1_lo, t1_1_r1_hi = z2, z2
                        if cutlass.const_expr(self.aligned_retained):
                            t1_0_r0_lo = _load_gmem_f32x2_pred(pk_t1_r0, pred_t1_r0)
                            t1_0_r0_hi = _load_gmem_f32x2_pred(
                                pk_t1_r0 + Int64(32), pred_t1_r0
                            )
                            t1_1_r0_lo = _load_gmem_f32x2_pred(
                                pk_t1_r0 + Int64(64), pred_t1_r0
                            )
                            t1_1_r0_hi = _load_gmem_f32x2_pred(
                                pk_t1_r0 + Int64(96), pred_t1_r0
                            )
                            if length > Int32(24):
                                t1_0_r1_lo = _load_gmem_f32x2_pred(pk_t1_r1, pred_t1_r1)
                                t1_0_r1_hi = _load_gmem_f32x2_pred(
                                    pk_t1_r1 + Int64(32), pred_t1_r1
                                )
                                t1_1_r1_lo = _load_gmem_f32x2_pred(
                                    pk_t1_r1 + Int64(64), pred_t1_r1
                                )
                                t1_1_r1_hi = _load_gmem_f32x2_pred(
                                    pk_t1_r1 + Int64(96), pred_t1_r1
                                )
                        else:
                            t1_0_r0_lo = (
                                _load_gmem_f32_pred(pk_t1_r0, pred_t1_r0),
                                _load_gmem_f32_pred(pk_t1_r0 + Int64(4), pred_t1_r0),
                            )
                            t1_0_r0_hi = (
                                _load_gmem_f32_pred(pk_t1_r0 + Int64(32), pred_t1_r0),
                                _load_gmem_f32_pred(pk_t1_r0 + Int64(36), pred_t1_r0),
                            )
                            t1_1_r0_lo = (
                                _load_gmem_f32_pred(pk_t1_r0 + Int64(64), pred_t1_r0),
                                _load_gmem_f32_pred(pk_t1_r0 + Int64(68), pred_t1_r0),
                            )
                            t1_1_r0_hi = (
                                _load_gmem_f32_pred(pk_t1_r0 + Int64(96), pred_t1_r0),
                                _load_gmem_f32_pred(pk_t1_r0 + Int64(100), pred_t1_r0),
                            )
                            if length > Int32(24):
                                t1_0_r1_lo = (
                                    _load_gmem_f32_pred(pk_t1_r1, pred_t1_r1),
                                    _load_gmem_f32_pred(
                                        pk_t1_r1 + Int64(4), pred_t1_r1
                                    ),
                                )
                                t1_0_r1_hi = (
                                    _load_gmem_f32_pred(
                                        pk_t1_r1 + Int64(32), pred_t1_r1
                                    ),
                                    _load_gmem_f32_pred(
                                        pk_t1_r1 + Int64(36), pred_t1_r1
                                    ),
                                )
                                t1_1_r1_lo = (
                                    _load_gmem_f32_pred(
                                        pk_t1_r1 + Int64(64), pred_t1_r1
                                    ),
                                    _load_gmem_f32_pred(
                                        pk_t1_r1 + Int64(68), pred_t1_r1
                                    ),
                                )
                                t1_1_r1_hi = (
                                    _load_gmem_f32_pred(
                                        pk_t1_r1 + Int64(96), pred_t1_r1
                                    ),
                                    _load_gmem_f32_pred(
                                        pk_t1_r1 + Int64(100), pred_t1_r1
                                    ),
                                )
                        self._project_hist_tile_smem(
                            1,
                            t1_0_r0_lo,
                            t1_0_r0_hi,
                            t1_0_r1_lo,
                            t1_0_r1_hi,
                            t1_1_r0_lo,
                            t1_1_r0_hi,
                            t1_1_r1_lo,
                            t1_1_r1_hi,
                            b_regs,
                            s_qk_base,
                            b_r,
                            b_half,
                            s_proj4,
                            s_pb,
                            length,
                            warp,
                            lane,
                            mma_row,
                            mma_col,
                        )
        else:
            # Synchronize the CTA when history is empty: for max_tokens == 4,
            # s_scratch aliases s_qk_raw which all warps just loaded above; for
            # max_tokens > 4, warps 1..3 read s_gram written by warp 0.
            cute.arch.sync_threads()

        ld_r = lane % 16
        ld_half = lane // 16
        row_bytes = self.bk * 2
        xor_mask = 3 if self.bk == 32 else 7
        sub_ks_per_stage = self.bk // 16
        r0_off = Int32((warp * 32 + ld_r) * row_bytes)
        r1_off = Int32((warp * 32 + 16 + ld_r) * row_bytes)
        w_scratch_base = warp * Int32(128)
        s_scratch = s_proj4 if self.max_tokens > 4 else s_qk_raw

        gh = Int32(0)
        while gh < Int32(self.heads_per_cta):
            i_hv = first_hv + gh
            phase = gh & Int32(1)
            next_gh = gh + Int32(1)

            if lane < Int32(self.max_tokens):
                lg = Float32(0.0)
                bt = Float32(0.0)
                if lane < T_val:
                    raw_dt = Float32(
                        a_t[(base_t + Int64(lane)) * stride_a_t + Int64(i_hv)]
                    ) + Float32(dt_bias_t[i_hv])
                    raw_alog = Float32(A_log_t[i_hv])
                    raw_blogit = Float32(
                        b_t[(base_t + Int64(lane)) * stride_b_t + Int64(i_hv)]
                    )
                    sp = raw_dt
                    if raw_dt <= Float32(20.0):
                        sp = cute.math.log(
                            Float32(1.0) + cute.math.exp(raw_dt, fastmath=True),
                            fastmath=True,
                        )
                    lg = -cute.math.exp(raw_alog, fastmath=True) * sp
                    lg = cute.arch.fmax(lg, Float32(-1e30))
                    bt = Float32(1.0) / (
                        Float32(1.0) + cute.math.exp(-raw_blogit, fastmath=True)
                    )
                    if (warp == 0) & live_slot:
                        records_t[
                            record_base
                            + (Int64(length) + Int64(lane)) * Int64(self.width)
                            + Int64(
                                self.heads * self.dim + self.vheads * self.dim + i_hv
                            )
                        ] = lg
                s_meta[warp, lane] = cute.math.exp(lg, fastmath=True)
                s_meta[warp, self.max_tokens + lane] = bt

            delta_col_off = Int64(self.heads * self.dim + i_hv * self.dim + v_row)
            delta_row0 = records_ptr.toint() + (record_base + delta_col_off) * Int64(4)

            c00_0, c01_0, c02_0, c03_0 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            c10_0, c11_0, c12_0, c13_0 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            c00_1, c01_1, c02_1, c03_1 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            c10_1, c11_1, c12_1, c13_1 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            g_val = Float32(0.0)
            d_lo = [Float32(0.0)] * 8
            if length > Int32(0):
                if lane < length:
                    g_val = Float32(
                        records_t[
                            record_base
                            + Int64(lane) * Int64(self.width)
                            + Int64(
                                self.heads * self.dim + self.vheads * self.dim + i_hv
                            )
                        ]
                    )
                for r in cutlass.range_constexpr(8):
                    pred = Int32(1) if Int32(r) < length else Int32(0)
                    d_lo[r] = _load_gmem_f32_pred(
                        delta_row0 + Int64(r) * Int64(self.width) * Int64(4), pred
                    )

            v_base = v_ptr.toint() + Int64(i_hv * self.dim + v_row) * Int64(2)
            vs = [Float32(0.0)] * self.max_tokens

            for stg in cutlass.range_constexpr(self.num_stages):
                if cutlass.const_expr(stg == self.num_stages - 1):
                    for t in cutlass.range_constexpr(self.max_tokens):
                        vs[t] = _load_gmem_bf16_to_f32_pred(
                            v_base + (base_t + Int64(t)) * stride_v_t * Int64(2),
                            Int32(1) if Int32(t) < T_val else Int32(0),
                        )

                cute.arch.mbarrier_wait(s_full_mbar.iterator + stg, phase)
                sbase = s_h0[None, None, stg].iterator.toint()
                for sub_k in cutlass.range_constexpr(sub_ks_per_stage):
                    ks = stg * sub_ks_per_stage + sub_k
                    sw_row = (ld_r >> 1) if cutlass.const_expr(self.bk == 32) else ld_r
                    sw = (sub_k * 2 + ld_half) ^ (sw_row & xor_mask)
                    a00, a01, a02, a03 = _ldmatrix4_tuple(
                        sbase + r0_off + Int32(sw * 16)
                    )
                    a10, a11, a12, a13 = _ldmatrix4_tuple(
                        sbase + r1_off + Int32(sw * 16)
                    )
                    if cutlass.const_expr(self.max_tokens == 4):
                        b0 = b_regs[ks * 2]
                        b1 = b_regs[ks * 2 + 1]
                    else:
                        b0, b1 = _ldmatrix2_tuple(b_row_base + Int32(ks * 32))
                    c00_0, c01_0, c02_0, c03_0 = _mma_bf16_tuple(
                        a00, a01, a02, a03, b0, b1, c00_0, c01_0, c02_0, c03_0
                    )
                    c10_0, c11_0, c12_0, c13_0 = _mma_bf16_tuple(
                        a10, a11, a12, a13, b0, b1, c10_0, c11_0, c12_0, c13_0
                    )
                    if cutlass.const_expr(self.n_groups > 1):
                        b0_1, b1_1 = _ldmatrix2_tuple(b_row_base_1 + Int32(ks * 32))
                        c00_1, c01_1, c02_1, c03_1 = _mma_bf16_tuple(
                            a00, a01, a02, a03, b0_1, b1_1, c00_1, c01_1, c02_1, c03_1
                        )
                        c10_1, c11_1, c12_1, c13_1 = _mma_bf16_tuple(
                            a10, a11, a12, a13, b0_1, b1_1, c10_1, c11_1, c12_1, c13_1
                        )
                if cutlass.const_expr(self.heads_per_cta > 1):
                    if next_gh < Int32(self.heads_per_cta):
                        cute.arch.mbarrier_arrive(s_empty_mbar.iterator + stg)
                        if warp == 0:
                            cute.arch.mbarrier_wait(s_empty_mbar.iterator + stg, phase)
                            self._issue_tma_slab(
                                state_atom,
                                state_source,
                                s_h0[None, None, stg],
                                s_full_mbar.iterator + stg,
                                Int32(stg),
                                first_hv + next_gh,
                                idx,
                            )

            if length > Int32(0):
                suf = g_val
                v_s1 = _shfl_down_f32(suf, 1)
                if lane < (self.max_hist - 1):
                    suf = suf + v_s1
                v_s2 = _shfl_down_f32(suf, 2)
                if lane < (self.max_hist - 2):
                    suf = suf + v_s2
                v_s4 = _shfl_down_f32(suf, 4)
                if lane < (self.max_hist - 4):
                    suf = suf + v_s4
                v_s8 = _shfl_down_f32(suf, 8)
                if lane < (self.max_hist - 8):
                    suf = suf + v_s8
                if cutlass.const_expr(self.max_hist > 16):
                    v_s16 = _shfl_down_f32(suf, 16)
                    if lane < 16:
                        suf = suf + v_s16
                next_suf = _shfl_down_f32(suf, 1)
                excl_suf = next_suf if lane < (self.max_hist - 1) else Float32(0.0)
                w_lane = cute.math.exp(excl_suf, fastmath=True)
                prior_decay = _shfl_idx_f32(cute.math.exp(suf, fastmath=True), 0)

                if prior_decay > Float32(0.0):
                    c00_0 = c00_0 * prior_decay
                    c01_0 = c01_0 * prior_decay
                    c02_0 = c02_0 * prior_decay
                    c03_0 = c03_0 * prior_decay
                    c10_0 = c10_0 * prior_decay
                    c11_0 = c11_0 * prior_decay
                    c12_0 = c12_0 * prior_decay
                    c13_0 = c13_0 * prior_decay
                    if cutlass.const_expr(self.n_groups > 1):
                        c00_1 = c00_1 * prior_decay
                        c01_1 = c01_1 * prior_decay
                        c02_1 = c02_1 * prior_decay
                        c03_1 = c03_1 * prior_decay
                        c10_1 = c10_1 * prior_decay
                        c11_1 = c11_1 * prior_decay
                        c12_1 = c12_1 * prior_decay
                        c13_1 = c13_1 * prior_decay
                else:
                    c00_0, c01_0, c02_0, c03_0 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    c10_0, c11_0, c12_0, c13_0 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    if cutlass.const_expr(self.n_groups > 1):
                        c00_1, c01_1, c02_1, c03_1 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        c10_1, c11_1, c12_1, c13_1 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )

                if cutlass.const_expr(not self.use_smem_pb):
                    pb_c0 = ((pb_lo_h, pb_lo_l),)
                else:
                    pb_c0 = tuple(
                        (s_pb[ng * 2, lane], s_pb[ng * 2 + 1, lane])
                        for ng in range(self.n_groups)
                    )
                (
                    (c00_0, c01_0, c02_0, c03_0),
                    (c10_0, c11_0, c12_0, c13_0),
                    (c00_1, c01_1, c02_1, c03_1),
                    (c10_1, c11_1, c12_1, c13_1),
                ) = self._apply_hist_chunk(
                    d_lo,
                    w_lane,
                    0,
                    pb_c0,
                    (c00_0, c01_0, c02_0, c03_0),
                    (c10_0, c11_0, c12_0, c13_0),
                    (c00_1, c01_1, c02_1, c03_1),
                    (c10_1, c11_1, c12_1, c13_1),
                    s_scratch,
                    w_scratch_base,
                    lane,
                    mma_row,
                    mma_col,
                )

                for ch in cutlass.range_constexpr(1, self.num_hist_chunks):
                    if length > Int32(ch * 8):
                        d_ch = [Float32(0.0)] * 8
                        for r in cutlass.range_constexpr(8):
                            rr = ch * 8 + r
                            pred_c = Int32(1) if Int32(rr) < length else Int32(0)
                            d_ch[r] = _load_gmem_f32_pred(
                                delta_row0 + Int64(rr) * Int64(self.width) * Int64(4),
                                pred_c,
                            )
                        if cutlass.const_expr(not self.use_smem_pb):
                            pb_ch = ((pb_hi_h, pb_hi_l),)
                        else:
                            pb_ch = tuple(
                                (
                                    s_pb[(ch * self.n_groups + ng) * 2, lane],
                                    s_pb[(ch * self.n_groups + ng) * 2 + 1, lane],
                                )
                                for ng in range(self.n_groups)
                            )
                        (
                            (c00_0, c01_0, c02_0, c03_0),
                            (c10_0, c11_0, c12_0, c13_0),
                            (c00_1, c01_1, c02_1, c03_1),
                            (c10_1, c11_1, c12_1, c13_1),
                        ) = self._apply_hist_chunk(
                            d_ch,
                            w_lane,
                            ch * 8,
                            pb_ch,
                            (c00_0, c01_0, c02_0, c03_0),
                            (c10_0, c11_0, c12_0, c13_0),
                            (c00_1, c01_1, c02_1, c03_1),
                            (c10_1, c11_1, c12_1, c13_1),
                            s_scratch,
                            w_scratch_base,
                            lane,
                            mma_row,
                            mma_col,
                        )

            de_xm = mma_col * Int32(8)
            de_r = w_scratch_base + mma_col * Int32(32)
            cute.arch.sync_warp()
            s_scratch[de_r + (mma_row ^ de_xm)] = c00_0
            s_scratch[de_r + ((mma_row + Int32(8)) ^ de_xm)] = c02_0
            s_scratch[de_r + ((mma_row + Int32(16)) ^ de_xm)] = c10_0
            s_scratch[de_r + ((mma_row + Int32(24)) ^ de_xm)] = c12_0
            cute.arch.sync_warp()
            h0 = s_scratch[w_scratch_base + Int32(0) + lane] * s_gain[0]
            h2 = s_scratch[w_scratch_base + Int32(32) + (lane ^ Int32(8))] * s_gain[2]
            h4 = s_scratch[w_scratch_base + Int32(64) + (lane ^ Int32(16))] * s_gain[4]
            h6 = s_scratch[w_scratch_base + Int32(96) + (lane ^ Int32(24))] * s_gain[6]
            cute.arch.sync_warp()
            s_scratch[de_r + (mma_row ^ de_xm)] = c01_0
            s_scratch[de_r + ((mma_row + Int32(8)) ^ de_xm)] = c03_0
            s_scratch[de_r + ((mma_row + Int32(16)) ^ de_xm)] = c11_0
            s_scratch[de_r + ((mma_row + Int32(24)) ^ de_xm)] = c13_0
            cute.arch.sync_warp()
            h1 = s_scratch[w_scratch_base + Int32(0) + lane] * s_gain[1]
            h3 = s_scratch[w_scratch_base + Int32(32) + (lane ^ Int32(8))] * s_gain[3]
            h5 = s_scratch[w_scratch_base + Int32(64) + (lane ^ Int32(16))] * s_gain[5]
            h7 = s_scratch[w_scratch_base + Int32(96) + (lane ^ Int32(24))] * s_gain[7]

            if cutlass.const_expr(self.max_tokens == 4):
                d0 = s_meta[warp, 0]
                d1 = s_meta[warp, 1]
                d2 = s_meta[warp, 2]
                d3 = s_meta[warp, 3]
                p1 = d0 * d1
                p2 = p1 * d2
                p3 = p2 * d3
                d12 = d1 * d2
                d23 = d2 * d3
                d123 = d12 * d3

                x0 = vs[0] - (d0 * h1 if d0 > Float32(0.0) else Float32(0.0))
                x1 = vs[1] - (p1 * h3 if p1 > Float32(0.0) else Float32(0.0))
                x2 = vs[2] - (p2 * h5 if p2 > Float32(0.0) else Float32(0.0))
                x3 = vs[3] - (p3 * h7 if p3 > Float32(0.0) else Float32(0.0))

                u0 = x0 * s_meta[warp, 4]
                u1 = (x1 - u0 * (d1 * s_gram[warp, 12])) * s_meta[warp, 5]
                u2 = (
                    x2 - u0 * (d12 * s_gram[warp, 20]) - u1 * (d2 * s_gram[warp, 21])
                ) * s_meta[warp, 6]
                u3 = (
                    x3
                    - u0 * (d123 * s_gram[warp, 28])
                    - u1 * (d23 * s_gram[warp, 29])
                    - u2 * (d3 * s_gram[warp, 30])
                ) * s_meta[warp, 7]

                o0 = (d0 * h0 if d0 > Float32(0.0) else Float32(0.0)) + u0 * s_gram[
                    warp, 0
                ]
                o1 = (
                    (p1 * h2 if p1 > Float32(0.0) else Float32(0.0))
                    + u0 * (d1 * s_gram[warp, 8])
                    + u1 * s_gram[warp, 9]
                )
                o2 = (
                    (p2 * h4 if p2 > Float32(0.0) else Float32(0.0))
                    + u0 * (d12 * s_gram[warp, 16])
                    + u1 * (d2 * s_gram[warp, 17])
                    + u2 * s_gram[warp, 18]
                )
                o3 = (
                    (p3 * h6 if p3 > Float32(0.0) else Float32(0.0))
                    + u0 * (d123 * s_gram[warp, 24])
                    + u1 * (d23 * s_gram[warp, 25])
                    + u2 * (d3 * s_gram[warp, 26])
                    + u3 * s_gram[warp, 27]
                )
                outs = (o0, o1, o2, o3)
                corrs = (u0, u1, u2, u3)
            else:
                cute.arch.sync_warp()
                s_scratch[de_r + (mma_row ^ de_xm)] = c00_1
                s_scratch[de_r + ((mma_row + Int32(8)) ^ de_xm)] = c02_1
                s_scratch[de_r + ((mma_row + Int32(16)) ^ de_xm)] = c10_1
                s_scratch[de_r + ((mma_row + Int32(24)) ^ de_xm)] = c12_1
                cute.arch.sync_warp()
                h8 = s_scratch[w_scratch_base + Int32(0) + lane] * s_gain[8]
                h10 = (
                    s_scratch[w_scratch_base + Int32(32) + (lane ^ Int32(8))]
                    * s_gain[10]
                )
                h12 = (
                    s_scratch[w_scratch_base + Int32(64) + (lane ^ Int32(16))]
                    * s_gain[12]
                )
                h14 = (
                    s_scratch[w_scratch_base + Int32(96) + (lane ^ Int32(24))]
                    * s_gain[14]
                )
                cute.arch.sync_warp()
                s_scratch[de_r + (mma_row ^ de_xm)] = c01_1
                s_scratch[de_r + ((mma_row + Int32(8)) ^ de_xm)] = c03_1
                s_scratch[de_r + ((mma_row + Int32(16)) ^ de_xm)] = c11_1
                s_scratch[de_r + ((mma_row + Int32(24)) ^ de_xm)] = c13_1
                cute.arch.sync_warp()
                h9 = s_scratch[w_scratch_base + Int32(0) + lane] * s_gain[9]
                h11 = (
                    s_scratch[w_scratch_base + Int32(32) + (lane ^ Int32(8))]
                    * s_gain[11]
                )
                h13 = (
                    s_scratch[w_scratch_base + Int32(64) + (lane ^ Int32(16))]
                    * s_gain[13]
                )
                h15 = (
                    s_scratch[w_scratch_base + Int32(96) + (lane ^ Int32(24))]
                    * s_gain[15]
                )

                hqs = (h0, h2, h4, h6, h8, h10, h12, h14)
                hks = (h1, h3, h5, h7, h9, h11, h13, h15)
                u_dec = [Float32(0.0)] * 8
                corrs = [Float32(0.0)] * 8
                outs = [Float32(0.0)] * 8
                p_dec = Float32(1.0)
                for t in cutlass.range_constexpr(8):
                    dt = s_meta[warp, t]
                    p_dec = p_dec * dt
                    for j in cutlass.range_constexpr(t):
                        u_dec[j] = u_dec[j] * dt
                    rhs = vs[t] - (
                        p_dec * hks[t] if p_dec > Float32(0.0) else Float32(0.0)
                    )
                    for j in cutlass.range_constexpr(t):
                        rhs = rhs - u_dec[j] * s_gram[(2 * t + 1) * 8 + j]
                    ut = rhs * s_meta[warp, 8 + t]
                    corrs[t] = ut
                    u_dec[t] = ut
                    ot = p_dec * hqs[t] if p_dec > Float32(0.0) else Float32(0.0)
                    for j in cutlass.range_constexpr(t):
                        ot = ot + u_dec[j] * s_gram[(2 * t) * 8 + j]
                    ot = ot + ut * s_gram[(2 * t) * 8 + t]
                    outs[t] = ot

            for t in cutlass.range_constexpr(self.max_tokens):
                if t < T_val:
                    o_t[
                        ((base_t + Int64(t)) * Int64(self.vheads) + Int64(i_hv))
                        * Int64(self.dim)
                        + Int64(v_row)
                    ] = cutlass.BFloat16(outs[t])
                    if live_slot:
                        records_t[
                            record_base
                            + (Int64(length) + Int64(t)) * Int64(self.width)
                            + delta_col_off
                        ] = corrs[t]

            gh = next_gh


class GdnRetainedFp32Kernel:
    """Blackwell FP32 retained-history GDN chain verify with 2-stage TMA slab ring and GQA reuse."""

    def __init__(
        self,
        heads: int,
        vheads: int,
        dim: int,
        normalize: bool,
        *,
        max_tokens: int,
        max_hist: int,
        aligned_retained: bool,
        heads_per_cta: int,
        bk: int,
        enable_pdl: bool,
    ) -> None:
        self.heads = heads
        self.vheads = vheads
        self.dim = dim
        self.normalize = normalize
        self.max_tokens = max_tokens
        self.n_groups = max_tokens // 4
        self.max_hist = max_hist
        self.num_hist_tiles = max_hist // 16
        self.num_hist_chunks = max_hist // 8
        self.aligned_retained = aligned_retained
        self.bv = 128
        self.bk = bk
        self.num_stages = 2
        self.slabs_per_head = dim // bk
        self.sub_ks_per_slab = bk // 8
        self.warps = 4
        self.block_threads = 128
        self.heads_per_cta = heads_per_cta
        self.enable_pdl = enable_pdl
        self.qk_stride = dim + 8
        self.width = heads * dim + vheads * (dim + 1)

    @cute.jit
    def __call__(
        self,
        q_ptr,
        k_ptr,
        v_ptr,
        a_ptr,
        b_ptr,
        A_log_ptr,
        dt_bias_ptr,
        o_ptr,
        indices_ptr,
        records_ptr,
        slots_ptr,
        prev_rows_ptr,
        prev_lens_ptr,
        state_tensor,
        batch: Int32,
        T_val: Int32,
        scale: Float32,
        stride_q_t: Int64,
        stride_k_t: Int64,
        stride_v_t: Int64,
        stride_a_t: Int64,
        stride_b_t: Int64,
        record_slot_stride: Int64,
        record_slot_count: Int64,
        stream: cuda.CUstream,
    ):
        g_state = cute.make_tensor(
            state_tensor.iterator,
            cute.make_layout(
                (
                    state_tensor.shape[2],
                    state_tensor.shape[3],
                    state_tensor.shape[1],
                    state_tensor.shape[0],
                ),
                stride=(
                    state_tensor.stride[2],
                    state_tensor.stride[3],
                    state_tensor.stride[1],
                    state_tensor.stride[0],
                ),
            ),
        )
        smem_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.K_SW128, Float32
        )
        stage_layout = cute.tile_to_shape(smem_atom, (self.bv, self.bk), (0, 1))
        state_atom, state_source = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            g_state,
            stage_layout,
            (self.bv, self.bk),
        )
        head_groups = self.vheads // self.heads_per_cta
        self.run(
            q_ptr,
            k_ptr,
            v_ptr,
            a_ptr,
            b_ptr,
            A_log_ptr,
            dt_bias_ptr,
            o_ptr,
            indices_ptr,
            records_ptr,
            slots_ptr,
            prev_rows_ptr,
            prev_lens_ptr,
            state_atom,
            state_source,
            batch,
            T_val,
            scale,
            stride_q_t,
            stride_k_t,
            stride_v_t,
            stride_a_t,
            stride_b_t,
            record_slot_stride,
            record_slot_count,
        ).launch(
            grid=(1, batch, head_groups),
            block=(self.block_threads, 1, 1),
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.jit
    def _issue_tma_slab(
        self,
        state_atom,
        state_source,
        s_stage,
        mbar_ptr,
        k_slab: Int32,
        i_hv: Int32,
        idx: Int32,
    ):
        tx_bytes = self.bv * self.bk * 4
        tile_g = cute.local_tile(
            state_source, (self.bv, self.bk), (Int32(0), k_slab, i_hv, idx)
        )
        dst, src = cpasync.tma_partition(
            state_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(s_stage, 0, 2),
            cute.group_modes(tile_g, 0, 2),
        )
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mbar_ptr, tx_bytes)
        cute.copy(state_atom, src, dst, tma_bar_ptr=mbar_ptr)

    @cute.jit
    def _quad_transpose_4x4(self, x0, x1, x2, x3, mma_col: Int32):
        odd = (mma_col & Int32(1)) != Int32(0)
        s0 = x0 if odd else x1
        s1 = x2 if odd else x3
        r0 = _shfl_bfly_f32(s0, 1)
        r1 = _shfl_bfly_f32(s1, 1)
        t0 = r0 if odd else x0
        t1 = x1 if odd else r0
        t2 = r1 if odd else x2
        t3 = x3 if odd else r1
        hi2 = (mma_col & Int32(2)) != Int32(0)
        u0 = t0 if hi2 else t2
        u1 = t1 if hi2 else t3
        v0 = _shfl_bfly_f32(u0, 2)
        v1 = _shfl_bfly_f32(u1, 2)
        out0 = v0 if hi2 else t0
        out1 = v1 if hi2 else t1
        out2 = t2 if hi2 else v0
        out3 = t3 if hi2 else v1
        return out0, out1, out2, out3

    @cute.kernel
    def run(
        self,
        q_ptr,
        k_ptr,
        v_ptr,
        a_ptr,
        b_ptr,
        A_log_ptr,
        dt_bias_ptr,
        o_ptr,
        indices_ptr,
        records_ptr,
        slots_ptr,
        prev_rows_ptr,
        prev_lens_ptr,
        state_atom,
        state_source,
        batch: Int32,
        T_val: Int32,
        scale: Float32,
        stride_q_t: Int64,
        stride_k_t: Int64,
        stride_v_t: Int64,
        stride_a_t: Int64,
        stride_b_t: Int64,
        record_slot_stride: Int64,
        record_slot_count: Int64,
    ):
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        tid = cute.arch.thread_idx()[0]
        warp = tid // 32
        lane = tid % 32
        i_n = Int64(cute.arch.block_idx()[1])
        head_groups = self.vheads // self.heads_per_cta
        hg_raw = cute.arch.block_idx()[2]
        hg = (hg_raw + cute.arch.block_idx()[1] % head_groups) % head_groups
        first_hv = hg * self.heads_per_cta
        i_h = first_hv // (self.vheads // self.heads)
        base_t = i_n * Int64(T_val)
        v_row = warp * 32 + lane

        inf_layout = cute.make_layout(9223372036854775807)
        a_t = cute.make_tensor(a_ptr, inf_layout)
        b_t = cute.make_tensor(b_ptr, inf_layout)
        A_log_t = cute.make_tensor(A_log_ptr, inf_layout)
        dt_bias_t = cute.make_tensor(dt_bias_ptr, inf_layout)
        o_t = cute.make_tensor(o_ptr, inf_layout)
        indices_t = cute.make_tensor(indices_ptr, inf_layout)
        records_t = cute.make_tensor(records_ptr, inf_layout)
        slots_t = cute.make_tensor(slots_ptr, inf_layout)
        prev_rows_t = cute.make_tensor(prev_rows_ptr, inf_layout)

        raw_rows = []
        for ri in cutlass.range_constexpr(2 * self.n_groups):
            r = ri * 4 + warp
            t = r // 2
            is_key_r = (r & 1) != 0
            pred_t = Int32(1) if t < T_val else Int32(0)
            base_ptr = k_ptr.toint() if is_key_r else q_ptr.toint()
            st_t = stride_k_t if is_key_r else stride_q_t
            row_byte_base = base_ptr + (
                (base_t + Int64(t)) * st_t + Int64(i_h * self.dim)
            ) * Int64(2)
            raw_rows.append(
                _load_gmem_bf16x4_to_f32_pred(row_byte_base + Int64(lane * 8), pred_t)
            )

        idx_raw = Int64(indices_t[i_n])
        slot = Int64(slots_t[i_n])
        prev = Int64(prev_rows_t[i_n])

        if idx_raw < Int64(0):
            for gh in cutlass.range_constexpr(self.heads_per_cta):
                i_hv = first_hv + gh
                for t in cutlass.range_constexpr(self.max_tokens):
                    if t < T_val:
                        o_t[
                            ((base_t + Int64(t)) * Int64(self.vheads) + Int64(i_hv))
                            * Int64(self.dim)
                            + Int64(v_row)
                        ] = cutlass.BFloat16(0.0)
        else:
            idx = Int32(idx_raw)
            self._run_live(
                tuple(raw_rows),
                v_ptr,
                a_t,
                b_t,
                A_log_t,
                dt_bias_t,
                o_t,
                records_ptr,
                records_t,
                prev_lens_ptr,
                state_atom,
                state_source,
                warp,
                lane,
                first_hv,
                i_h,
                idx,
                slot,
                prev,
                base_t,
                v_row,
                T_val,
                scale,
                stride_v_t,
                stride_a_t,
                stride_b_t,
                record_slot_stride,
                record_slot_count,
            )

    @cute.jit
    def _project_fp32_hist_tile(
        self,
        ht: int,
        pk_raw_r0_h0,
        pk_raw_r0_h1,
        pk_raw_r1_h0,
        pk_raw_r1_h1,
        s_qk_base: Int32,
        s_proj4,
        s_pb,
        length: Int32,
        warp: Int32,
        lane: Int32,
        mma_row: Int32,
        mma_col: Int32,
    ):
        pk_a0_0, pk_a2_0, pk_a0_1, pk_a2_1 = self._quad_transpose_4x4(
            pk_raw_r0_h0[0], pk_raw_r0_h0[1], pk_raw_r0_h0[2], pk_raw_r0_h0[3], mma_col
        )
        pk_a0_2, pk_a2_2, pk_a0_3, pk_a2_3 = self._quad_transpose_4x4(
            pk_raw_r0_h1[0], pk_raw_r0_h1[1], pk_raw_r0_h1[2], pk_raw_r0_h1[3], mma_col
        )
        pk_a1_0, pk_a3_0, pk_a1_1, pk_a3_1 = (
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
        )
        pk_a1_2, pk_a3_2, pk_a1_3, pk_a3_3 = (
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
        )
        if length > Int32(ht * 16 + 8):
            pk_a1_0, pk_a3_0, pk_a1_1, pk_a3_1 = self._quad_transpose_4x4(
                pk_raw_r1_h0[0],
                pk_raw_r1_h0[1],
                pk_raw_r1_h0[2],
                pk_raw_r1_h0[3],
                mma_col,
            )
            pk_a1_2, pk_a3_2, pk_a1_3, pk_a3_3 = self._quad_transpose_4x4(
                pk_raw_r1_h1[0],
                pk_raw_r1_h1[1],
                pk_raw_r1_h1[2],
                pk_raw_r1_h1[3],
                mma_col,
            )
        pk_a0 = (pk_a0_0, pk_a0_1, pk_a0_2, pk_a0_3)
        pk_a1 = (pk_a1_0, pk_a1_1, pk_a1_2, pk_a1_3)
        pk_a2 = (pk_a2_0, pk_a2_1, pk_a2_2, pk_a2_3)
        pk_a3 = (pk_a3_0, pk_a3_1, pk_a3_2, pk_a3_3)

        p_xor = (mma_row >> Int32(2)) & Int32(1)
        pc0 = (mma_col * Int32(2)) ^ p_xor
        pc1 = (mma_col * Int32(2) + Int32(1)) ^ p_xor
        pw_base = warp * Int32(128)
        idx_p0 = mma_col * Int32(8) + mma_row
        idx_p1 = (mma_col + Int32(4)) * Int32(8) + (mma_row ^ Int32(1))
        idx_p2 = (mma_col + Int32(8)) * Int32(8) + mma_row
        idx_p3 = (mma_col + Int32(12)) * Int32(8) + (mma_row ^ Int32(1))

        for ng in cutlass.range_constexpr(self.n_groups):
            tf32_row_base_ng = s_qk_base + Int32(
                (ng * 8 + mma_row) * self.qk_stride * 2
            )
            ph0, ph1, ph2, ph3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            pl0, pl1, pl2, pl3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            for sub_k in cutlass.range_constexpr(4):
                ks_w = warp * Int32(4) + Int32(sub_k)
                b0_t, b1_t = _load_two_smem_bf16_as_tf32(
                    tf32_row_base_ng + ks_w * Int32(16) + Int32(mma_col * 2),
                    tf32_row_base_ng + ks_w * Int32(16) + Int32((mma_col + 4) * 2),
                )
                ah0, ah1, ah2, ah3, al0, al1, al2, al3 = _split_tf32_x4_f32(
                    pk_a0[sub_k], pk_a1[sub_k], pk_a2[sub_k], pk_a3[sub_k]
                )
                pl0, pl1, pl2, pl3 = _mma_tf32_m16n8k8(
                    al0, al1, al2, al3, b0_t, b1_t, pl0, pl1, pl2, pl3
                )
                ph0, ph1, ph2, ph3 = _mma_tf32_m16n8k8(
                    ah0, ah1, ah2, ah3, b0_t, b1_t, ph0, ph1, ph2, ph3
                )
            s_proj4[pw_base + mma_row * Int32(8) + pc0] = ph0 + pl0
            s_proj4[pw_base + mma_row * Int32(8) + pc1] = ph1 + pl1
            s_proj4[pw_base + (mma_row + Int32(8)) * Int32(8) + pc0] = ph2 + pl2
            s_proj4[pw_base + (mma_row + Int32(8)) * Int32(8) + pc1] = ph3 + pl3

            cute.arch.sync_threads()

            if warp == 0:
                pb_lo0 = (
                    s_proj4[idx_p0]
                    + s_proj4[Int32(128) + idx_p0]
                    + s_proj4[Int32(256) + idx_p0]
                    + s_proj4[Int32(384) + idx_p0]
                )
                pb_lo1 = (
                    s_proj4[idx_p1]
                    + s_proj4[Int32(128) + idx_p1]
                    + s_proj4[Int32(256) + idx_p1]
                    + s_proj4[Int32(384) + idx_p1]
                )
                b0h_lo, b1h_lo, b0l_lo, b1l_lo = _split_tf32_x2_f32(pb_lo0, pb_lo1)
                ch_lo = ht * 2
                pb_lo_base = (ch_lo * self.n_groups + ng) * 4
                s_pb[pb_lo_base, lane] = b0h_lo
                s_pb[pb_lo_base + 1, lane] = b1h_lo
                s_pb[pb_lo_base + 2, lane] = b0l_lo
                s_pb[pb_lo_base + 3, lane] = b1l_lo
                if length > Int32(ht * 16 + 8):
                    pb_hi0 = (
                        s_proj4[idx_p2]
                        + s_proj4[Int32(128) + idx_p2]
                        + s_proj4[Int32(256) + idx_p2]
                        + s_proj4[Int32(384) + idx_p2]
                    )
                    pb_hi1 = (
                        s_proj4[idx_p3]
                        + s_proj4[Int32(128) + idx_p3]
                        + s_proj4[Int32(256) + idx_p3]
                        + s_proj4[Int32(384) + idx_p3]
                    )
                    b0h_hi, b1h_hi, b0l_hi, b1l_hi = _split_tf32_x2_f32(pb_hi0, pb_hi1)
                    ch_hi = ht * 2 + 1
                    pb_hi_base = (ch_hi * self.n_groups + ng) * 4
                    s_pb[pb_hi_base, lane] = b0h_hi
                    s_pb[pb_hi_base + 1, lane] = b1h_hi
                    s_pb[pb_hi_base + 2, lane] = b0l_hi
                    s_pb[pb_hi_base + 3, lane] = b1l_hi
            cute.arch.sync_threads()

    @cute.jit
    def _apply_fp32_hist_chunk(
        self,
        d_chunk,
        w_lane: Float32,
        ch: int,
        c0_0,
        c1_0,
        c0_1,
        c1_1,
        s_pb,
        s_proj4,
        w_scratch_base: Int32,
        lane: Int32,
        mma_row: Int32,
        mma_col: Int32,
    ):
        r_offset = ch * 8
        rd_xor = (mma_col & Int32(2)) << Int32(2)
        rd_c0 = mma_row ^ rd_xor
        rd_c1 = (mma_row + Int32(8)) ^ rd_xor
        rd_r0 = w_scratch_base + mma_col * Int32(16)
        rd_r1 = w_scratch_base + (mma_col + Int32(4)) * Int32(16)

        c00_0, c01_0, c02_0, c03_0 = c0_0
        c10_0, c11_0, c12_0, c13_0 = c1_0
        c00_1, c01_1, c02_1, c03_1 = c0_1
        c10_1, c11_1, c12_1, c13_1 = c1_1

        pb0_base = (ch * self.n_groups) * 4
        b0h_0 = s_pb[pb0_base, lane]
        b1h_0 = s_pb[pb0_base + 1, lane]
        b0l_0 = s_pb[pb0_base + 2, lane]
        b1l_0 = s_pb[pb0_base + 3, lane]

        cute.arch.sync_warp()
        for r in cutlass.range_constexpr(8):
            wr = _shfl_idx_f32(w_lane, r_offset + r)
            if lane < Int32(16):
                st_xor = Int32((r & 2) << 2)
                s_proj4[w_scratch_base + Int32(r * 16) + (lane ^ st_xor)] = (
                    d_chunk[r] * wr
                )
        cute.arch.sync_warp()
        da0 = s_proj4[rd_r0 + rd_c0]
        da1 = s_proj4[rd_r0 + rd_c1]
        da2 = s_proj4[rd_r1 + rd_c0]
        da3 = s_proj4[rd_r1 + rd_c1]
        a0h, a1h, a2h, a3h, a0l, a1l, a2l, a3l = _split_tf32_x4_f32(da0, da1, da2, da3)
        c00_0, c01_0, c02_0, c03_0 = _mma_tf32_m16n8k8(
            a0h, a1h, a2h, a3h, b0l_0, b1l_0, c00_0, c01_0, c02_0, c03_0
        )
        c00_0, c01_0, c02_0, c03_0 = _mma_tf32_m16n8k8(
            a0l, a1l, a2l, a3l, b0h_0, b1h_0, c00_0, c01_0, c02_0, c03_0
        )
        c00_0, c01_0, c02_0, c03_0 = _mma_tf32_m16n8k8(
            a0h, a1h, a2h, a3h, b0h_0, b1h_0, c00_0, c01_0, c02_0, c03_0
        )
        if cutlass.const_expr(self.n_groups > 1):
            pb1_base = (ch * self.n_groups + 1) * 4
            b0h_1 = s_pb[pb1_base, lane]
            b1h_1 = s_pb[pb1_base + 1, lane]
            b0l_1 = s_pb[pb1_base + 2, lane]
            b1l_1 = s_pb[pb1_base + 3, lane]
            c00_1, c01_1, c02_1, c03_1 = _mma_tf32_m16n8k8(
                a0h, a1h, a2h, a3h, b0l_1, b1l_1, c00_1, c01_1, c02_1, c03_1
            )
            c00_1, c01_1, c02_1, c03_1 = _mma_tf32_m16n8k8(
                a0l, a1l, a2l, a3l, b0h_1, b1h_1, c00_1, c01_1, c02_1, c03_1
            )
            c00_1, c01_1, c02_1, c03_1 = _mma_tf32_m16n8k8(
                a0h, a1h, a2h, a3h, b0h_1, b1h_1, c00_1, c01_1, c02_1, c03_1
            )

        cute.arch.sync_warp()
        for r in cutlass.range_constexpr(8):
            wr = _shfl_idx_f32(w_lane, r_offset + r)
            if lane >= Int32(16):
                st_xor = Int32((r & 2) << 2)
                s_proj4[
                    w_scratch_base + Int32(r * 16) + ((lane - Int32(16)) ^ st_xor)
                ] = (d_chunk[r] * wr)
        cute.arch.sync_warp()
        db0 = s_proj4[rd_r0 + rd_c0]
        db1 = s_proj4[rd_r0 + rd_c1]
        db2 = s_proj4[rd_r1 + rd_c0]
        db3 = s_proj4[rd_r1 + rd_c1]
        c0h, c1h, c2h, c3h, c0l, c1l, c2l, c3l = _split_tf32_x4_f32(db0, db1, db2, db3)
        c10_0, c11_0, c12_0, c13_0 = _mma_tf32_m16n8k8(
            c0h, c1h, c2h, c3h, b0l_0, b1l_0, c10_0, c11_0, c12_0, c13_0
        )
        c10_0, c11_0, c12_0, c13_0 = _mma_tf32_m16n8k8(
            c0l, c1l, c2l, c3l, b0h_0, b1h_0, c10_0, c11_0, c12_0, c13_0
        )
        c10_0, c11_0, c12_0, c13_0 = _mma_tf32_m16n8k8(
            c0h, c1h, c2h, c3h, b0h_0, b1h_0, c10_0, c11_0, c12_0, c13_0
        )
        if cutlass.const_expr(self.n_groups > 1):
            pb1_base = (ch * self.n_groups + 1) * 4
            b0h_1 = s_pb[pb1_base, lane]
            b1h_1 = s_pb[pb1_base + 1, lane]
            b0l_1 = s_pb[pb1_base + 2, lane]
            b1l_1 = s_pb[pb1_base + 3, lane]
            c10_1, c11_1, c12_1, c13_1 = _mma_tf32_m16n8k8(
                c0h, c1h, c2h, c3h, b0l_1, b1l_1, c10_1, c11_1, c12_1, c13_1
            )
            c10_1, c11_1, c12_1, c13_1 = _mma_tf32_m16n8k8(
                c0l, c1l, c2l, c3l, b0h_1, b1h_1, c10_1, c11_1, c12_1, c13_1
            )
            c10_1, c11_1, c12_1, c13_1 = _mma_tf32_m16n8k8(
                c0h, c1h, c2h, c3h, b0h_1, b1h_1, c10_1, c11_1, c12_1, c13_1
            )

        return (
            (c00_0, c01_0, c02_0, c03_0),
            (c10_0, c11_0, c12_0, c13_0),
            (c00_1, c01_1, c02_1, c03_1),
            (c10_1, c11_1, c12_1, c13_1),
        )

    @cute.jit
    def _run_live(
        self,
        raw_rows,
        v_ptr,
        a_t,
        b_t,
        A_log_t,
        dt_bias_t,
        o_t,
        records_ptr,
        records_t,
        prev_lens_ptr,
        state_atom,
        state_source,
        warp: Int32,
        lane: Int32,
        first_hv: Int32,
        i_h: Int32,
        idx: Int32,
        slot: Int64,
        prev: Int64,
        base_t: Int64,
        v_row: Int32,
        T_val: Int32,
        scale: Float32,
        stride_v_t: Int64,
        stride_a_t: Int64,
        stride_b_t: Int64,
        record_slot_stride: Int64,
        record_slot_count: Int64,
    ):
        record_base = slot * record_slot_stride
        live_slot = (slot > Int64(0)) & (slot < record_slot_count - Int64(1))
        pred_len = Int32(1) if (live_slot & (prev >= Int64(0))) else Int32(0)

        # For bk=32 (2x16 KiB), dynamic SMEM stays <= 44 KiB even at max_tokens=8, max_hist=32 (5 CTAs/SM).
        smem = SmemAllocator()
        smem_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.K_SW128, Float32
        )
        s_h0_layout = cute.tile_to_shape(
            smem_atom, (self.bv, self.bk, self.num_stages), (0, 1, 2)
        )
        s_h0 = smem.allocate_tensor(Float32, s_h0_layout, byte_alignment=128)
        s_qk = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout(
                (2 * self.max_tokens, self.qk_stride), stride=(self.qk_stride, 1)
            ),
            byte_alignment=128,
        )
        s_qk_base = s_qk.iterator.toint()
        s_proj4 = smem.allocate_tensor(
            Float32, cute.make_layout(512), byte_alignment=16
        )
        s_pb = smem.allocate_tensor(
            Int32,
            cute.make_layout(
                (self.num_hist_chunks * self.n_groups * 4, 32), stride=(32, 1)
            ),
            byte_alignment=16,
        )
        if cutlass.const_expr(self.max_tokens == 4):
            s_gram = smem.allocate_tensor(
                Float32, cute.make_layout((4, 32), stride=(32, 1)), byte_alignment=16
            )
        else:
            s_gram = smem.allocate_tensor(
                Float32, cute.make_layout(128), byte_alignment=16
            )
        s_meta = smem.allocate_tensor(
            Float32,
            cute.make_layout((4, 2 * self.max_tokens), stride=(2 * self.max_tokens, 1)),
            byte_alignment=16,
        )
        s_gain = smem.allocate_tensor(
            Float32, cute.make_layout(2 * self.max_tokens), byte_alignment=16
        )
        s_full_mbar = smem.allocate_tensor(
            Int64, cute.make_layout(self.num_stages), byte_alignment=8
        )
        s_empty_mbar = smem.allocate_tensor(
            Int64, cute.make_layout(self.num_stages), byte_alignment=8
        )

        mma_row = lane // 4
        mma_col = lane % 4
        total_slabs = self.heads_per_cta * self.slabs_per_head
        init_slabs = 1 if self.bk == 64 else self.num_stages

        length = _load_gmem_i32_pred(prev_lens_ptr.toint() + prev * Int64(4), pred_len)
        if warp == 0:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(self.num_stages):
                    cute.arch.mbarrier_init(s_full_mbar.iterator + s, 1)
                    if cutlass.const_expr(total_slabs > self.num_stages):
                        cute.arch.mbarrier_init(
                            s_empty_mbar.iterator + s, self.block_threads
                        )
            cute.arch.mbarrier_init_fence()
            for s in cutlass.range_constexpr(init_slabs):
                self._issue_tma_slab(
                    state_atom,
                    state_source,
                    s_h0[None, None, s],
                    s_full_mbar.iterator + s,
                    Int32(s),
                    first_hv,
                    idx,
                )

        store_key_flag = live_slot & (
            (first_hv % (self.vheads // self.heads)) == Int32(0)
        )
        for ri in cutlass.range_constexpr(2 * self.n_groups):
            r = ri * 4 + warp
            t = r // 2
            is_key_r = (r & 1) != 0
            rv0, rv1, rv2, rv3 = raw_rows[ri]
            norm = Float32(1.0)
            if cutlass.const_expr(self.normalize):
                sq_sum = rv0 * rv0 + rv1 * rv1 + rv2 * rv2 + rv3 * rv3
                sq_sum = sq_sum + _shfl_bfly_f32(sq_sum, 16)
                sq_sum = sq_sum + _shfl_bfly_f32(sq_sum, 8)
                sq_sum = sq_sum + _shfl_bfly_f32(sq_sum, 4)
                sq_sum = sq_sum + _shfl_bfly_f32(sq_sum, 2)
                sq_sum = sq_sum + _shfl_bfly_f32(sq_sum, 1)
                norm = cute.math.rsqrt(sq_sum + Float32(1e-6), fastmath=True)
            if not is_key_r:
                norm = norm * scale

            bits = _bitcast_f32_to_i32(norm)
            exponent = bits & Int32(0x7F800000)
            is_normal = (exponent > Int32(0)) & (exponent < Int32(0x7F800000))
            power = (
                _bitcast_i32_to_f32(bits & Int32(-0x00800000)) if is_normal else norm
            )
            gain = (
                _bitcast_i32_to_f32((bits & Int32(0x7FFFFF)) | Int32(0x3F800000))
                if is_normal
                else Float32(1.0)
            )
            if lane == 0:
                s_gain[r] = gain

            smem_row_addr = s_qk_base + Int32(r * self.qk_stride * 2)
            _store_smem_bf16x4(
                smem_row_addr + Int32(lane * 8),
                rv0 * power,
                rv1 * power,
                rv2 * power,
                rv3 * power,
            )
            if is_key_r & store_key_flag & (t < T_val):
                dst_base = records_ptr.toint() + (
                    record_base
                    + (Int64(length) + Int64(t)) * Int64(self.width)
                    + Int64(i_h * self.dim)
                ) * Int64(4)
                if cutlass.const_expr(self.aligned_retained):
                    _store_gmem_f32x4(
                        dst_base + Int64(lane * 16),
                        rv0 * norm,
                        rv1 * norm,
                        rv2 * norm,
                        rv3 * norm,
                    )
                else:
                    k_off = (
                        record_base
                        + (Int64(length) + Int64(t)) * Int64(self.width)
                        + Int64(i_h * self.dim)
                        + Int64(lane * 4)
                    )
                    records_t[k_off + Int64(0)] = rv0 * norm
                    records_t[k_off + Int64(1)] = rv1 * norm
                    records_t[k_off + Int64(2)] = rv2 * norm
                    records_t[k_off + Int64(3)] = rv3 * norm

        z4 = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
        pk_raw_r0_h0, pk_raw_r0_h1 = z4, z4
        pk_raw_r1_h0, pk_raw_r1_h1 = z4, z4
        pk_r0_base = records_ptr.toint() + (
            record_base
            + Int64(mma_row) * Int64(self.width)
            + Int64(i_h * self.dim)
            + Int64(warp * 32 + mma_col * 4)
        ) * Int64(4)
        if length > Int32(0):
            pred_r0 = Int32(1) if mma_row < length else Int32(0)
            pred_r1 = Int32(1) if (mma_row + Int32(8)) < length else Int32(0)
            pk_r1_base = pk_r0_base + Int64(8) * Int64(self.width) * Int64(4)
            if cutlass.const_expr(self.aligned_retained):
                pk_raw_r0_h0 = _load_gmem_f32x4_pred(pk_r0_base, pred_r0)
                pk_raw_r0_h1 = _load_gmem_f32x4_pred(pk_r0_base + Int64(64), pred_r0)
                if length > Int32(8):
                    pk_raw_r1_h0 = _load_gmem_f32x4_pred(pk_r1_base, pred_r1)
                    pk_raw_r1_h1 = _load_gmem_f32x4_pred(
                        pk_r1_base + Int64(64), pred_r1
                    )
            else:
                pk_raw_r0_h0 = tuple(
                    _load_gmem_f32_pred(pk_r0_base + Int64(j * 4), pred_r0)
                    for j in range(4)
                )
                pk_raw_r0_h1 = tuple(
                    _load_gmem_f32_pred(pk_r0_base + Int64((16 + j) * 4), pred_r0)
                    for j in range(4)
                )
                if length > Int32(8):
                    pk_raw_r1_h0 = tuple(
                        _load_gmem_f32_pred(pk_r1_base + Int64(j * 4), pred_r1)
                        for j in range(4)
                    )
                    pk_raw_r1_h1 = tuple(
                        _load_gmem_f32_pred(pk_r1_base + Int64((16 + j) * 4), pred_r1)
                        for j in range(4)
                    )

        if cutlass.const_expr(self.bk == 64):
            if warp == 0:
                self._issue_tma_slab(
                    state_atom,
                    state_source,
                    s_h0[None, None, 1],
                    s_full_mbar.iterator + 1,
                    Int32(1),
                    first_hv,
                    idx,
                )

        cute.arch.sync_threads()

        b_r = lane % 8
        b_half = ((lane % 16) // 8) * 8
        b_row_base = s_qk_base + Int32((b_r * self.qk_stride + b_half) * 2)
        if cutlass.const_expr(self.max_tokens == 4):
            g0, g1, g2, g3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            for ks in cutlass.range_constexpr(8):
                bf0, bf1 = _ldmatrix2_tuple(b_row_base + Int32(ks * 32))
                g0, g1, g2, g3 = _mma_bf16_tuple(
                    bf0, Int32(0), bf1, Int32(0), bf0, bf1, g0, g1, g2, g3
                )
            s_gram[warp, lane] = g1 * s_gain[mma_row] * s_gain[mma_col * 2 + 1]
        else:
            b_row_base_1 = s_qk_base + Int32(((8 + b_r) * self.qk_stride + b_half) * 2)
            g0_0, g1_0, g2_0, g3_0 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            g0_1, g1_1, g2_1, g3_1 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            for ks in cutlass.range_constexpr(8):
                bf0_0, bf1_0 = _ldmatrix2_tuple(b_row_base + Int32(ks * 32))
                bf0_1, bf1_1 = _ldmatrix2_tuple(b_row_base_1 + Int32(ks * 32))
                g0_0, g1_0, g2_0, g3_0 = _mma_bf16_tuple(
                    bf0_0, bf0_1, bf1_0, bf1_1, bf0_0, bf1_0, g0_0, g1_0, g2_0, g3_0
                )
                g0_1, g1_1, g2_1, g3_1 = _mma_bf16_tuple(
                    bf0_0, bf0_1, bf1_0, bf1_1, bf0_1, bf1_1, g0_1, g1_1, g2_1, g3_1
                )
            if warp == 0:
                gk0 = s_gain[mma_col * Int32(2) + Int32(1)]
                gk1 = s_gain[Int32(8) + mma_col * Int32(2) + Int32(1)]
                gr0 = s_gain[mma_row]
                gr1 = s_gain[mma_row + Int32(8)]
                s_gram[mma_row * Int32(8) + mma_col] = g1_0 * gr0 * gk0
                s_gram[(mma_row + Int32(8)) * Int32(8) + mma_col] = g3_0 * gr1 * gk0
                s_gram[mma_row * Int32(8) + Int32(4) + mma_col] = g1_1 * gr0 * gk1
                s_gram[(mma_row + Int32(8)) * Int32(8) + Int32(4) + mma_col] = (
                    g3_1 * gr1 * gk1
                )

        tf32_row_base = s_qk_base + Int32(mma_row * self.qk_stride * 2)
        tf32_row_base_1 = s_qk_base + Int32((8 + mma_row) * self.qk_stride * 2)
        if length > Int32(0):
            self._project_fp32_hist_tile(
                0,
                pk_raw_r0_h0,
                pk_raw_r0_h1,
                pk_raw_r1_h0,
                pk_raw_r1_h1,
                s_qk_base,
                s_proj4,
                s_pb,
                length,
                warp,
                lane,
                mma_row,
                mma_col,
            )
            if cutlass.const_expr(self.num_hist_tiles > 1):
                if length > Int32(16):
                    pred_t1_r0 = (
                        Int32(1) if (mma_row + Int32(16)) < length else Int32(0)
                    )
                    pred_t1_r1 = (
                        Int32(1) if (mma_row + Int32(24)) < length else Int32(0)
                    )
                    pk_t1_r0 = pk_r0_base + Int64(16) * Int64(self.width) * Int64(4)
                    pk_t1_r1 = pk_r0_base + Int64(24) * Int64(self.width) * Int64(4)
                    t1_r0_h0, t1_r0_h1 = z4, z4
                    t1_r1_h0, t1_r1_h1 = z4, z4
                    if cutlass.const_expr(self.aligned_retained):
                        t1_r0_h0 = _load_gmem_f32x4_pred(pk_t1_r0, pred_t1_r0)
                        t1_r0_h1 = _load_gmem_f32x4_pred(
                            pk_t1_r0 + Int64(64), pred_t1_r0
                        )
                        if length > Int32(24):
                            t1_r1_h0 = _load_gmem_f32x4_pred(pk_t1_r1, pred_t1_r1)
                            t1_r1_h1 = _load_gmem_f32x4_pred(
                                pk_t1_r1 + Int64(64), pred_t1_r1
                            )
                    else:
                        t1_r0_h0 = tuple(
                            _load_gmem_f32_pred(pk_t1_r0 + Int64(j * 4), pred_t1_r0)
                            for j in range(4)
                        )
                        t1_r0_h1 = tuple(
                            _load_gmem_f32_pred(
                                pk_t1_r0 + Int64((16 + j) * 4), pred_t1_r0
                            )
                            for j in range(4)
                        )
                        if length > Int32(24):
                            t1_r1_h0 = tuple(
                                _load_gmem_f32_pred(pk_t1_r1 + Int64(j * 4), pred_t1_r1)
                                for j in range(4)
                            )
                            t1_r1_h1 = tuple(
                                _load_gmem_f32_pred(
                                    pk_t1_r1 + Int64((16 + j) * 4), pred_t1_r1
                                )
                                for j in range(4)
                            )
                    self._project_fp32_hist_tile(
                        1,
                        t1_r0_h0,
                        t1_r0_h1,
                        t1_r1_h0,
                        t1_r1_h1,
                        s_qk_base,
                        s_proj4,
                        s_pb,
                        length,
                        warp,
                        lane,
                        mma_row,
                        mma_col,
                    )
        if cutlass.const_expr(self.max_tokens > 4):
            cute.arch.sync_threads()

        ld_r = lane % 16
        ld_half = lane // 16
        r0_off = Int32((warp * 32 + ld_r) * 128)
        r1_off = Int32((warp * 32 + 16 + ld_r) * 128)
        w_scratch_base = warp * Int32(128)
        atom_bytes = self.bv * 128

        gh = Int32(0)
        while gh < Int32(self.heads_per_cta):
            i_hv = first_hv + gh
            next_gh = gh + Int32(1)

            if lane < Int32(self.max_tokens):
                lg = Float32(0.0)
                bt = Float32(0.0)
                if lane < T_val:
                    raw_dt = Float32(
                        a_t[(base_t + Int64(lane)) * stride_a_t + Int64(i_hv)]
                    ) + Float32(dt_bias_t[i_hv])
                    raw_alog = Float32(A_log_t[i_hv])
                    raw_blogit = Float32(
                        b_t[(base_t + Int64(lane)) * stride_b_t + Int64(i_hv)]
                    )
                    sp = raw_dt
                    if raw_dt <= Float32(20.0):
                        sp = cute.math.log(
                            Float32(1.0) + cute.math.exp(raw_dt, fastmath=True),
                            fastmath=True,
                        )
                    lg = -cute.math.exp(raw_alog, fastmath=True) * sp
                    lg = cute.arch.fmax(lg, Float32(-1e30))
                    bt = Float32(1.0) / (
                        Float32(1.0) + cute.math.exp(-raw_blogit, fastmath=True)
                    )
                    if (warp == 0) & live_slot:
                        records_t[
                            record_base
                            + (Int64(length) + Int64(lane)) * Int64(self.width)
                            + Int64(
                                self.heads * self.dim + self.vheads * self.dim + i_hv
                            )
                        ] = lg
                s_meta[warp, lane] = cute.math.exp(lg, fastmath=True)
                s_meta[warp, self.max_tokens + lane] = bt

            delta_col_off = Int64(self.heads * self.dim + i_hv * self.dim + v_row)
            delta_row0 = records_ptr.toint() + (record_base + delta_col_off) * Int64(4)

            g_val = Float32(0.0)
            d_lo = [Float32(0.0)] * 8
            if length > Int32(0):
                if lane < length:
                    g_val = Float32(
                        records_t[
                            record_base
                            + Int64(lane) * Int64(self.width)
                            + Int64(
                                self.heads * self.dim + self.vheads * self.dim + i_hv
                            )
                        ]
                    )
                for r in cutlass.range_constexpr(8):
                    pred = Int32(1) if Int32(r) < length else Int32(0)
                    d_lo[r] = _load_gmem_f32_pred(
                        delta_row0 + Int64(r) * Int64(self.width) * Int64(4), pred
                    )

            v_base = v_ptr.toint() + Int64(i_hv * self.dim + v_row) * Int64(2)
            vs = [Float32(0.0)] * self.max_tokens

            c0h0, c0h1, c0h2, c0h3 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            c0l0, c0l1, c0l2, c0l3 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            c1h0, c1h1, c1h2, c1h3 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            c1l0, c1l1, c1l2, c1l3 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            c00_1, c01_1, c02_1, c03_1 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            c10_1, c11_1, c12_1, c13_1 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )

            for k_slab in cutlass.range_constexpr(self.slabs_per_head):
                v_load_slab = 0 if self.bk == 64 else (self.slabs_per_head - 1)
                if cutlass.const_expr(k_slab == v_load_slab):
                    for t in cutlass.range_constexpr(self.max_tokens):
                        vs[t] = _load_gmem_bf16_to_f32_pred(
                            v_base + (base_t + Int64(t)) * stride_v_t * Int64(2),
                            Int32(1) if Int32(t) < T_val else Int32(0),
                        )

                step = gh * Int32(self.slabs_per_head) + Int32(k_slab)
                stg = k_slab & 1
                phase = (step >> Int32(1)) & Int32(1)

                cute.arch.mbarrier_wait(s_full_mbar.iterator + stg, phase)
                sbase = s_h0[None, None, stg].iterator.toint()
                for sub_k in cutlass.range_constexpr(self.sub_ks_per_slab):
                    ks = k_slab * self.sub_ks_per_slab + sub_k
                    atom_idx = sub_k // 4
                    atom_sub = sub_k % 4
                    sw = (atom_sub * 2 + ld_half) ^ (ld_r & 7)
                    atom_base = sbase + Int32(atom_idx * atom_bytes)
                    a00, a01, a02, a03 = _ldmatrix4_tuple(
                        atom_base + r0_off + Int32(sw * 16)
                    )
                    a10, a11, a12, a13 = _ldmatrix4_tuple(
                        atom_base + r1_off + Int32(sw * 16)
                    )
                    b0_t, b1_t = _load_two_smem_bf16_as_tf32(
                        tf32_row_base + Int32((ks * 8 + mma_col) * 2),
                        tf32_row_base + Int32((ks * 8 + mma_col + 4) * 2),
                    )
                    ah00, ah01, ah02, ah03, al00, al01, al02, al03 = _split_tf32_x4_b32(
                        a00, a01, a02, a03
                    )
                    if cutlass.const_expr(self.max_tokens == 4):
                        c0l0, c0l1, c0l2, c0l3 = _mma_tf32_m16n8k8(
                            al00, al01, al02, al03, b0_t, b1_t, c0l0, c0l1, c0l2, c0l3
                        )
                        c0h0, c0h1, c0h2, c0h3 = _mma_tf32_m16n8k8(
                            ah00, ah01, ah02, ah03, b0_t, b1_t, c0h0, c0h1, c0h2, c0h3
                        )
                    else:
                        c0h0, c0h1, c0h2, c0h3 = _mma_tf32_m16n8k8(
                            al00, al01, al02, al03, b0_t, b1_t, c0h0, c0h1, c0h2, c0h3
                        )
                        c0h0, c0h1, c0h2, c0h3 = _mma_tf32_m16n8k8(
                            ah00, ah01, ah02, ah03, b0_t, b1_t, c0h0, c0h1, c0h2, c0h3
                        )
                    ah10, ah11, ah12, ah13, al10, al11, al12, al13 = _split_tf32_x4_b32(
                        a10, a11, a12, a13
                    )
                    if cutlass.const_expr(self.max_tokens == 4):
                        c1l0, c1l1, c1l2, c1l3 = _mma_tf32_m16n8k8(
                            al10, al11, al12, al13, b0_t, b1_t, c1l0, c1l1, c1l2, c1l3
                        )
                        c1h0, c1h1, c1h2, c1h3 = _mma_tf32_m16n8k8(
                            ah10, ah11, ah12, ah13, b0_t, b1_t, c1h0, c1h1, c1h2, c1h3
                        )
                    else:
                        c1h0, c1h1, c1h2, c1h3 = _mma_tf32_m16n8k8(
                            al10, al11, al12, al13, b0_t, b1_t, c1h0, c1h1, c1h2, c1h3
                        )
                        c1h0, c1h1, c1h2, c1h3 = _mma_tf32_m16n8k8(
                            ah10, ah11, ah12, ah13, b0_t, b1_t, c1h0, c1h1, c1h2, c1h3
                        )
                    if cutlass.const_expr(self.n_groups > 1):
                        b0_t1, b1_t1 = _load_two_smem_bf16_as_tf32(
                            tf32_row_base_1 + Int32((ks * 8 + mma_col) * 2),
                            tf32_row_base_1 + Int32((ks * 8 + mma_col + 4) * 2),
                        )
                        c00_1, c01_1, c02_1, c03_1 = _mma_tf32_m16n8k8(
                            al00,
                            al01,
                            al02,
                            al03,
                            b0_t1,
                            b1_t1,
                            c00_1,
                            c01_1,
                            c02_1,
                            c03_1,
                        )
                        c00_1, c01_1, c02_1, c03_1 = _mma_tf32_m16n8k8(
                            ah00,
                            ah01,
                            ah02,
                            ah03,
                            b0_t1,
                            b1_t1,
                            c00_1,
                            c01_1,
                            c02_1,
                            c03_1,
                        )
                        c10_1, c11_1, c12_1, c13_1 = _mma_tf32_m16n8k8(
                            al10,
                            al11,
                            al12,
                            al13,
                            b0_t1,
                            b1_t1,
                            c10_1,
                            c11_1,
                            c12_1,
                            c13_1,
                        )
                        c10_1, c11_1, c12_1, c13_1 = _mma_tf32_m16n8k8(
                            ah10,
                            ah11,
                            ah12,
                            ah13,
                            b0_t1,
                            b1_t1,
                            c10_1,
                            c11_1,
                            c12_1,
                            c13_1,
                        )

                if cutlass.const_expr(total_slabs > self.num_stages):
                    next_step = step + Int32(2)
                    if next_step < Int32(total_slabs):
                        cute.arch.mbarrier_arrive(s_empty_mbar.iterator + stg)
                        if warp == 0:
                            cute.arch.mbarrier_wait(s_empty_mbar.iterator + stg, phase)
                            next_hv = first_hv + (
                                next_step // Int32(self.slabs_per_head)
                            )
                            next_k_slab = next_step % Int32(self.slabs_per_head)
                            self._issue_tma_slab(
                                state_atom,
                                state_source,
                                s_h0[None, None, stg],
                                s_full_mbar.iterator + stg,
                                next_k_slab,
                                next_hv,
                                idx,
                            )

            if cutlass.const_expr(self.max_tokens == 4):
                c00_0 = c0h0 + c0l0
                c01_0 = c0h1 + c0l1
                c02_0 = c0h2 + c0l2
                c03_0 = c0h3 + c0l3
                c10_0 = c1h0 + c1l0
                c11_0 = c1h1 + c1l1
                c12_0 = c1h2 + c1l2
                c13_0 = c1h3 + c1l3
            else:
                c00_0, c01_0, c02_0, c03_0 = c0h0, c0h1, c0h2, c0h3
                c10_0, c11_0, c12_0, c13_0 = c1h0, c1h1, c1h2, c1h3

            if length > Int32(0):
                suf = g_val
                v_s1 = _shfl_down_f32(suf, 1)
                if lane < (self.max_hist - 1):
                    suf = suf + v_s1
                v_s2 = _shfl_down_f32(suf, 2)
                if lane < (self.max_hist - 2):
                    suf = suf + v_s2
                v_s4 = _shfl_down_f32(suf, 4)
                if lane < (self.max_hist - 4):
                    suf = suf + v_s4
                v_s8 = _shfl_down_f32(suf, 8)
                if lane < (self.max_hist - 8):
                    suf = suf + v_s8
                if cutlass.const_expr(self.max_hist > 16):
                    v_s16 = _shfl_down_f32(suf, 16)
                    if lane < 16:
                        suf = suf + v_s16
                next_suf = _shfl_down_f32(suf, 1)
                excl_suf = next_suf if lane < (self.max_hist - 1) else Float32(0.0)
                w_lane = cute.math.exp(excl_suf, fastmath=True)
                prior_decay = _shfl_idx_f32(cute.math.exp(suf, fastmath=True), 0)

                if prior_decay > Float32(0.0):
                    c00_0 = c00_0 * prior_decay
                    c01_0 = c01_0 * prior_decay
                    c02_0 = c02_0 * prior_decay
                    c03_0 = c03_0 * prior_decay
                    c10_0 = c10_0 * prior_decay
                    c11_0 = c11_0 * prior_decay
                    c12_0 = c12_0 * prior_decay
                    c13_0 = c13_0 * prior_decay
                    if cutlass.const_expr(self.n_groups > 1):
                        c00_1 = c00_1 * prior_decay
                        c01_1 = c01_1 * prior_decay
                        c02_1 = c02_1 * prior_decay
                        c03_1 = c03_1 * prior_decay
                        c10_1 = c10_1 * prior_decay
                        c11_1 = c11_1 * prior_decay
                        c12_1 = c12_1 * prior_decay
                        c13_1 = c13_1 * prior_decay
                else:
                    c00_0, c01_0, c02_0, c03_0 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    c10_0, c11_0, c12_0, c13_0 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    if cutlass.const_expr(self.n_groups > 1):
                        c00_1, c01_1, c02_1, c03_1 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        c10_1, c11_1, c12_1, c13_1 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )

                (
                    (c00_0, c01_0, c02_0, c03_0),
                    (c10_0, c11_0, c12_0, c13_0),
                    (c00_1, c01_1, c02_1, c03_1),
                    (c10_1, c11_1, c12_1, c13_1),
                ) = self._apply_fp32_hist_chunk(
                    d_lo,
                    w_lane,
                    0,
                    (c00_0, c01_0, c02_0, c03_0),
                    (c10_0, c11_0, c12_0, c13_0),
                    (c00_1, c01_1, c02_1, c03_1),
                    (c10_1, c11_1, c12_1, c13_1),
                    s_pb,
                    s_proj4,
                    w_scratch_base,
                    lane,
                    mma_row,
                    mma_col,
                )

                for ch in cutlass.range_constexpr(1, self.num_hist_chunks):
                    if length > Int32(ch * 8):
                        d_ch = [Float32(0.0)] * 8
                        for r in cutlass.range_constexpr(8):
                            rr = ch * 8 + r
                            pred_c = Int32(1) if Int32(rr) < length else Int32(0)
                            d_ch[r] = _load_gmem_f32_pred(
                                delta_row0 + Int64(rr) * Int64(self.width) * Int64(4),
                                pred_c,
                            )
                        (
                            (c00_0, c01_0, c02_0, c03_0),
                            (c10_0, c11_0, c12_0, c13_0),
                            (c00_1, c01_1, c02_1, c03_1),
                            (c10_1, c11_1, c12_1, c13_1),
                        ) = self._apply_fp32_hist_chunk(
                            d_ch,
                            w_lane,
                            ch,
                            (c00_0, c01_0, c02_0, c03_0),
                            (c10_0, c11_0, c12_0, c13_0),
                            (c00_1, c01_1, c02_1, c03_1),
                            (c10_1, c11_1, c12_1, c13_1),
                            s_pb,
                            s_proj4,
                            w_scratch_base,
                            lane,
                            mma_row,
                            mma_col,
                        )

            de_xm = mma_col * Int32(8)
            de_r = w_scratch_base + mma_col * Int32(32)
            cute.arch.sync_warp()
            s_proj4[de_r + (mma_row ^ de_xm)] = c00_0
            s_proj4[de_r + ((mma_row + Int32(8)) ^ de_xm)] = c02_0
            s_proj4[de_r + ((mma_row + Int32(16)) ^ de_xm)] = c10_0
            s_proj4[de_r + ((mma_row + Int32(24)) ^ de_xm)] = c12_0
            cute.arch.sync_warp()
            h0 = s_proj4[w_scratch_base + Int32(0) + lane] * s_gain[0]
            h2 = s_proj4[w_scratch_base + Int32(32) + (lane ^ Int32(8))] * s_gain[2]
            h4 = s_proj4[w_scratch_base + Int32(64) + (lane ^ Int32(16))] * s_gain[4]
            h6 = s_proj4[w_scratch_base + Int32(96) + (lane ^ Int32(24))] * s_gain[6]
            cute.arch.sync_warp()
            s_proj4[de_r + (mma_row ^ de_xm)] = c01_0
            s_proj4[de_r + ((mma_row + Int32(8)) ^ de_xm)] = c03_0
            s_proj4[de_r + ((mma_row + Int32(16)) ^ de_xm)] = c11_0
            s_proj4[de_r + ((mma_row + Int32(24)) ^ de_xm)] = c13_0
            cute.arch.sync_warp()
            h1 = s_proj4[w_scratch_base + Int32(0) + lane] * s_gain[1]
            h3 = s_proj4[w_scratch_base + Int32(32) + (lane ^ Int32(8))] * s_gain[3]
            h5 = s_proj4[w_scratch_base + Int32(64) + (lane ^ Int32(16))] * s_gain[5]
            h7 = s_proj4[w_scratch_base + Int32(96) + (lane ^ Int32(24))] * s_gain[7]

            if cutlass.const_expr(self.max_tokens == 4):
                d0 = s_meta[warp, 0]
                d1 = s_meta[warp, 1]
                d2 = s_meta[warp, 2]
                d3 = s_meta[warp, 3]
                p1 = d0 * d1
                p2 = p1 * d2
                p3 = p2 * d3
                d12 = d1 * d2
                d23 = d2 * d3
                d123 = d12 * d3

                x0 = vs[0] - (d0 * h1 if d0 > Float32(0.0) else Float32(0.0))
                x1 = vs[1] - (p1 * h3 if p1 > Float32(0.0) else Float32(0.0))
                x2 = vs[2] - (p2 * h5 if p2 > Float32(0.0) else Float32(0.0))
                x3 = vs[3] - (p3 * h7 if p3 > Float32(0.0) else Float32(0.0))

                u0 = x0 * s_meta[warp, 4]
                u1 = (x1 - u0 * (d1 * s_gram[warp, 12])) * s_meta[warp, 5]
                u2 = (
                    x2 - u0 * (d12 * s_gram[warp, 20]) - u1 * (d2 * s_gram[warp, 21])
                ) * s_meta[warp, 6]
                u3 = (
                    x3
                    - u0 * (d123 * s_gram[warp, 28])
                    - u1 * (d23 * s_gram[warp, 29])
                    - u2 * (d3 * s_gram[warp, 30])
                ) * s_meta[warp, 7]

                o0 = (d0 * h0 if d0 > Float32(0.0) else Float32(0.0)) + u0 * s_gram[
                    warp, 0
                ]
                o1 = (
                    (p1 * h2 if p1 > Float32(0.0) else Float32(0.0))
                    + u0 * (d1 * s_gram[warp, 8])
                    + u1 * s_gram[warp, 9]
                )
                o2 = (
                    (p2 * h4 if p2 > Float32(0.0) else Float32(0.0))
                    + u0 * (d12 * s_gram[warp, 16])
                    + u1 * (d2 * s_gram[warp, 17])
                    + u2 * s_gram[warp, 18]
                )
                o3 = (
                    (p3 * h6 if p3 > Float32(0.0) else Float32(0.0))
                    + u0 * (d123 * s_gram[warp, 24])
                    + u1 * (d23 * s_gram[warp, 25])
                    + u2 * (d3 * s_gram[warp, 26])
                    + u3 * s_gram[warp, 27]
                )
                outs = (o0, o1, o2, o3)
                corrs = (u0, u1, u2, u3)
            else:
                cute.arch.sync_warp()
                s_proj4[de_r + (mma_row ^ de_xm)] = c00_1
                s_proj4[de_r + ((mma_row + Int32(8)) ^ de_xm)] = c02_1
                s_proj4[de_r + ((mma_row + Int32(16)) ^ de_xm)] = c10_1
                s_proj4[de_r + ((mma_row + Int32(24)) ^ de_xm)] = c12_1
                cute.arch.sync_warp()
                h8 = s_proj4[w_scratch_base + Int32(0) + lane] * s_gain[8]
                h10 = (
                    s_proj4[w_scratch_base + Int32(32) + (lane ^ Int32(8))] * s_gain[10]
                )
                h12 = (
                    s_proj4[w_scratch_base + Int32(64) + (lane ^ Int32(16))]
                    * s_gain[12]
                )
                h14 = (
                    s_proj4[w_scratch_base + Int32(96) + (lane ^ Int32(24))]
                    * s_gain[14]
                )
                cute.arch.sync_warp()
                s_proj4[de_r + (mma_row ^ de_xm)] = c01_1
                s_proj4[de_r + ((mma_row + Int32(8)) ^ de_xm)] = c03_1
                s_proj4[de_r + ((mma_row + Int32(16)) ^ de_xm)] = c11_1
                s_proj4[de_r + ((mma_row + Int32(24)) ^ de_xm)] = c13_1
                cute.arch.sync_warp()
                h9 = s_proj4[w_scratch_base + Int32(0) + lane] * s_gain[9]
                h11 = (
                    s_proj4[w_scratch_base + Int32(32) + (lane ^ Int32(8))] * s_gain[11]
                )
                h13 = (
                    s_proj4[w_scratch_base + Int32(64) + (lane ^ Int32(16))]
                    * s_gain[13]
                )
                h15 = (
                    s_proj4[w_scratch_base + Int32(96) + (lane ^ Int32(24))]
                    * s_gain[15]
                )

                hqs = (h0, h2, h4, h6, h8, h10, h12, h14)
                hks = (h1, h3, h5, h7, h9, h11, h13, h15)
                u_dec = [Float32(0.0)] * 8
                corrs = [Float32(0.0)] * 8
                outs = [Float32(0.0)] * 8
                p_dec = Float32(1.0)
                for t in cutlass.range_constexpr(8):
                    dt = s_meta[warp, t]
                    p_dec = p_dec * dt
                    for j in cutlass.range_constexpr(t):
                        u_dec[j] = u_dec[j] * dt
                    rhs = vs[t] - (
                        p_dec * hks[t] if p_dec > Float32(0.0) else Float32(0.0)
                    )
                    for j in cutlass.range_constexpr(t):
                        rhs = rhs - u_dec[j] * s_gram[(2 * t + 1) * 8 + j]
                    ut = rhs * s_meta[warp, 8 + t]
                    corrs[t] = ut
                    u_dec[t] = ut
                    ot = p_dec * hqs[t] if p_dec > Float32(0.0) else Float32(0.0)
                    for j in cutlass.range_constexpr(t):
                        ot = ot + u_dec[j] * s_gram[(2 * t) * 8 + j]
                    ot = ot + ut * s_gram[(2 * t) * 8 + t]
                    outs[t] = ot

            for t in cutlass.range_constexpr(self.max_tokens):
                if t < T_val:
                    o_t[
                        ((base_t + Int64(t)) * Int64(self.vheads) + Int64(i_hv))
                        * Int64(self.dim)
                        + Int64(v_row)
                    ] = cutlass.BFloat16(outs[t])
                    if live_slot:
                        records_t[
                            record_base
                            + (Int64(length) + Int64(t)) * Int64(self.width)
                            + delta_col_off
                        ] = corrs[t]

            gh = next_gh


def launch_gdn_retained(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    scale: float | None,
    use_qk_l2norm: bool,
    pending_replay,
) -> torch.Tensor:
    """Launch Blackwell CuTe DSL retained-history GDN chain verify for BF16/FP32 checkpoints."""
    B, T_val, H, D = q.shape
    HV = v.shape[2]
    out = q.new_empty((B, T_val, HV, D))
    if B == 0:
        return out

    max_tokens = 4 if T_val <= 4 else 8
    max_hist = 16 if pending_replay.records.shape[1] <= 16 else 32
    gqa = HV // H
    platform = current_platform()
    sm_count = platform.sm_count
    is_fp32_state = initial_state.dtype == torch.float32
    if is_fp32_state:
        # On SM107 the FP32 K = 32 ring returns wrong products for the first
        # two slabs of a head on warps other than the one issuing the TMA
        # loads, in both of its tiers, so every batch takes the K = 64 tier.
        k32_ring = platform.arch_version != ArchVersion(10, 7)
        if B * HV <= 3 * sm_count or not k32_ring:
            selected_tier = (1, 64)
        elif B * HV <= 5 * sm_count or gqa == 1:
            selected_tier = (1, 32)
        else:
            selected_tier = (gqa, 32)
        if not k32_ring:
            all_tiers = ((1, 64),)
        elif gqa > 1:
            all_tiers = ((1, 64), (1, 32), (gqa, 32))
        else:
            all_tiers = ((1, 64), (1, 32))
    else:
        bf16_wave_ctas = 6 if (max_tokens == 4 and max_hist == 16) else 5
        if gqa > 1 and B * HV > bf16_wave_ctas * sm_count:
            selected_tier = (gqa, 64)
        else:
            selected_tier = (1, 32)
        all_tiers = ((1, 32), (gqa, 64)) if gqa > 1 else ((1, 32),)

    pdl = pdl_enabled()
    aligned_retained = (
        (H * D + HV * (D + 1)) % 4 == 0
        and pending_replay.records.stride(0) % 4 == 0
        and pending_replay.records.data_ptr() % 16 == 0
    )

    state = from_dlpack(initial_state, assumed_align=16).mark_layout_dynamic(
        leading_dim=3
    )
    dt_map = {
        torch.bfloat16: cutlass.BFloat16,
        torch.float16: cutlass.Float16,
        torch.float32: Float32,
        torch.int32: Int32,
        torch.int64: Int64,
    }
    ptr_tensors = (
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        out,
        initial_state_indices,
        pending_replay.records,
        pending_replay.slots,
        pending_replay.previous_rows,
        pending_replay.previous_lengths,
    )
    ptrs = [
        make_ptr(
            dt_map[x.dtype],
            x.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=x.element_size(),
        )
        for x in ptr_tensors
    ]
    dtype_sig = tuple(
        x.dtype
        for x in (
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            initial_state,
            initial_state_indices,
            pending_replay.slots,
            pending_replay.previous_rows,
            pending_replay.previous_lengths,
        )
    )
    base_key = (
        q.device.index,
        H,
        HV,
        D,
        max_tokens,
        max_hist,
        use_qk_l2norm,
        aligned_retained,
        pdl,
        dtype_sig,
    )
    key = (*base_key, *selected_tier)

    with torch.cuda.device(q.device):
        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        args = (
            *ptrs,
            state,
            Int32(B),
            Int32(T_val),
            Float32(D**-0.5 if scale is None else scale),
            Int64(q.stride(1)),
            Int64(k.stride(1)),
            Int64(v.stride(1)),
            Int64(a.stride(1)),
            Int64(b.stride(1)),
            Int64(pending_replay.records.stride(0)),
            Int64(pending_replay.records.shape[0]),
            stream,
        )
        warming_up = is_warming_up()
        if warming_up or key not in _COMPILED:
            tiers_to_compile = all_tiers if warming_up else (selected_tier,)
            kernel_cls = (
                GdnRetainedFp32Kernel if is_fp32_state else GdnRetainedBf16Kernel
            )
            for hpc, bk in tiers_to_compile:
                variant_key = (*base_key, hpc, bk)
                if variant_key in _COMPILED:
                    continue
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "GDN retained chain verify must be warmed before CUDA Graph capture"
                    )
                kern = kernel_cls(
                    H,
                    HV,
                    D,
                    use_qk_l2norm,
                    max_tokens=max_tokens,
                    max_hist=max_hist,
                    aligned_retained=aligned_retained,
                    heads_per_cta=hpc,
                    bk=bk,
                    enable_pdl=pdl,
                )
                _COMPILED[variant_key] = cute.compile(kern, *args)
        _COMPILED[key](*args)
    return out
