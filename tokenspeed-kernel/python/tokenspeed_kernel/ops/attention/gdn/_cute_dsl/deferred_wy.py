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

"""Tiled GDN WY verification and accepted replay with packed BF16 MMA.

One warp moves state tiles through TMA while a second projects the loaded
checkpoint against the normalized prior/current keys and current queries.
The producer computes the forward Gram and the gate warp prepares the replay
basis. Two replay warps update the accepted checkpoint with compensated
BF16 factors and FP32 accumulation.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, vector
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack, make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op
from tokenspeed_kernel.ops.attention.gdn import GdnConvolutionPendingReplay
from tokenspeed_kernel.platform import current_platform, pdl_enabled


@dsl_user_op
def _ldmatrix2(pointer, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [pointer.ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0,$1},[$2];",
        "=r,=r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    values = [llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip) for i in range(2)]
    return cute.TensorSSA(
        vector.from_elements(ir.VectorType.get([2], T.i32()), values, loc=loc, ip=ip),
        2,
        Int32,
    )


@dsl_user_op
def _ldmatrix4(pointer, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [pointer.ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0,$1,$2,$3},[$4];",
        "=r,=r,=r,=r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    values = [llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip) for i in range(4)]
    return cute.TensorSSA(
        vector.from_elements(ir.VectorType.get([4], T.i32()), values, loc=loc, ip=ip),
        4,
        Int32,
    )


@dsl_user_op
def _mma_bf16(a0, a1, a2, a3, b0, b1, c, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [x.ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3, b0, b1)]
        + [c[i].ir_value(loc=loc, ip=ip) for i in range(4)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};",
        ",".join(["=f"] * 4 + ["r"] * 6 + ["f"] * 4),
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    values = [llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip) for i in range(4)]
    return cute.TensorSSA(
        vector.from_elements(ir.VectorType.get([4], T.f32()), values, loc=loc, ip=ip),
        4,
        Float32,
    )


@dsl_user_op
def _ldmatrix_previous_keys(pointer, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [pointer.ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0,$1,$2,$3},[$4];",
        "=r,=r,=r,=r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    values = [llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip) for i in range(4)]
    return cute.TensorSSA(
        vector.from_elements(ir.VectorType.get([4], T.i32()), values, loc=loc, ip=ip),
        4,
        Int32,
    )


@dsl_user_op
def _mma_bf16_k8(a0, a1, b, c, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [x.ir_value(loc=loc, ip=ip) for x in (a0, a1, b)]
        + [c[i].ir_value(loc=loc, ip=ip) for i in range(4)],
        "mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3},{$4,$5},{$6},{$7,$8,$9,$10};",
        ",".join(["=f"] * 4 + ["r"] * 3 + ["f"] * 4),
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    values = [llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip) for i in range(4)]
    return cute.TensorSSA(
        vector.from_elements(ir.VectorType.get([4], T.f32()), values, loc=loc, ip=ip),
        4,
        Float32,
    )


@cute.jit
def _checkpoint_products(h, rows, lane: Int32):
    # B first covers all eight K rows, then the four Q rows. The last four
    # columns in the Q MMA alias valid operands and are ignored.
    products = cute.make_rmem_tensor((4, 2, 2), Float32)
    products.fill(0.0)
    b_half = (lane % 16) // 8 * 8
    for step in cutlass.range_constexpr(8):
        columns = step * 16
        key = cute.make_rmem_tensor(2, Int32)
        query = cute.make_rmem_tensor(2, Int32)
        key.store(
            _ldmatrix2(
                rows.iterator.toint() + ((lane % 8) * 136 + b_half + columns) * 2
            )
        )
        query.store(
            _ldmatrix2(
                rows.iterator.toint() + ((8 + lane % 4) * 136 + b_half + columns) * 2
            )
        )
        for group in cutlass.range_constexpr(2):
            a = cute.make_rmem_tensor(4, Int32)
            value = group * 16 + lane % 16
            a.store(
                _ldmatrix4(
                    h.iterator.toint() + (value * 136 + (lane // 16) * 8 + columns) * 2
                )
            )
            for kind in cutlass.range_constexpr(2):
                operand = key if kind == 0 else query
                acc = products[None, group, kind]
                acc.store(
                    _mma_bf16(
                        a[0], a[1], a[2], a[3], operand[0], operand[1], acc.load()
                    )
                )
    return products.load()


@cute.jit
def _swap_row_group(low, high, lane, lane_bit: cutlass.Constexpr):
    upper = (lane & lane_bit) != 0
    outgoing = low if upper else high
    received = cute.arch.shuffle_sync_bfly(outgoing, lane_bit)
    return received if upper else low, high if upper else received


@cute.jit
def _projected_checkpoint_rows(products, gains, lane):
    # An MMA lane has a pair of columns and four rows. Exchange the
    # two column-group bits with the two high row bits held in registers.
    projections = cute.make_rmem_tensor(12, Float32)
    for kind in cutlass.range_constexpr(2):
        for parity in cutlass.range_constexpr(2):
            even_row, odd_row = _swap_row_group(
                products[parity, 0, kind], products[parity + 2, 0, kind], lane, 1
            )
            even_high, odd_high = _swap_row_group(
                products[parity, 1, kind], products[parity + 2, 1, kind], lane, 1
            )
            col0, col2 = _swap_row_group(even_row, even_high, lane, 2)
            col1, col3 = _swap_row_group(odd_row, odd_high, lane, 2)
            base = 8 * kind + parity
            projections[base] = col0 * gains[base]
            projections[base + 2] = col1 * gains[base + 2]
            if cutlass.const_expr(kind == 0):
                projections[base + 4] = col2 * gains[base + 4]
                projections[base + 6] = col3 * gains[base + 6]
    return projections.load()


@dsl_user_op
def _shared_word(pointer, *, loc=None, ip=None):
    value = llvm.inline_asm(
        T.i32(),
        [pointer.ir_value(loc=loc, ip=ip)],
        "ld.shared.b32 $0,[$1];",
        "=r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Int32(value)


@dsl_user_op
def _write_delta_pair(high_ptr, low_ptr, x0, x1, *, loc=None, ip=None):
    result = llvm.inline_asm(
        T.i32(),
        [x.ir_value(loc=loc, ip=ip) for x in (high_ptr, low_ptr, x0, x1)],
        "{.reg .b32 hp,lp; .reg .b16 h0,h1; .reg .f32 hf0,hf1,l0,l1; cvt.rn.bf16x2.f32 hp,$4,$3; mov.b32 {h0,h1},hp; cvt.f32.bf16 hf0,h0; cvt.f32.bf16 hf1,h1; sub.f32 l0,$3,hf0; sub.f32 l1,$4,hf1; cvt.rn.bf16x2.f32 lp,l1,l0; st.shared.b32 [$1],hp; st.shared.b32 [$2],lp; mov.u32 $0,0;}",
        "=r,r,r,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Int32(result)


@dsl_user_op
def _shuffle_replay_delta(x0, x1, lane, *, loc=None, ip=None):
    # Each source lane owns one V row and one pair of retained corrections.
    # Exchanging the residual with the other eight-row half lets each MMA
    # lane fetch its two fragments with the same source slots.
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [x.ir_value(loc=loc, ip=ip) for x in (x0, x1, lane)],
        """{
            .reg .b32 high, low, cross, first, second, source0, source1, bit;
            .reg .b16 h0, h1;
            .reg .f32 hf0, hf1, l0, l1;
            .reg .pred upper_value_half;
            cvt.rn.bf16x2.f32 high, $3, $2;
            mov.b32 {h0,h1}, high;
            cvt.f32.bf16 hf0, h0;
            cvt.f32.bf16 hf1, h1;
            sub.f32 l0, $2, hf0;
            sub.f32 l1, $3, hf1;
            cvt.rn.bf16x2.f32 low, l1, l0;
            shfl.sync.bfly.b32 cross, low, 8, 31, 0xffffffff;
            and.b32 bit, $4, 8;
            setp.ne.u32 upper_value_half, bit, 0;
            selp.b32 first, cross, high, upper_value_half;
            selp.b32 second, high, cross, upper_value_half;
            shr.u32 source0, $4, 2;
            and.b32 bit, $4, 1;
            shl.b32 bit, bit, 4;
            or.b32 source0, source0, bit;
            and.b32 bit, $4, 2;
            shl.b32 bit, bit, 2;
            or.b32 source0, source0, bit;
            xor.b32 source1, source0, 8;
            shfl.sync.idx.b32 $0, first, source0, 31, 0xffffffff;
            shfl.sync.idx.b32 $1, second, source1, 31, 0xffffffff;
        }""",
        "=r,=r,f,f,r",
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
def _ldmatrix4(pointer, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [pointer.ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0,$1,$2,$3},[$4];",
        "=r,=r,=r,=r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    values = [llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip) for i in range(4)]
    return cute.TensorSSA(
        vector.from_elements(ir.VectorType.get([4], T.i32()), values, loc=loc, ip=ip),
        4,
        Int32,
    )


@dsl_user_op
def _scale_checkpoint_word(word, scale, *, loc=None, ip=None):
    scale_bits = llvm.bitcast(T.i32(), scale.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [word.ir_value(loc=loc, ip=ip), scale_bits],
        """{
            .reg .b32 low, high;
            .reg .b64 values, scales;
            shl.b32 low, $2, 16;
            and.b32 high, $2, 0xffff0000;
            mov.b64 values, {low,high};
            mov.b64 scales, {$3,$3};
            mul.rn.f32x2 values, values, scales;
            mov.b64 {$0,$1}, values;
        }""",
        "=r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    values = [
        llvm.bitcast(
            T.f32(),
            llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
        for i in range(2)
    ]
    return cute.TensorSSA(
        vector.from_elements(ir.VectorType.get([2], T.f32()), values, loc=loc, ip=ip),
        2,
        Float32,
    )


@dsl_user_op
def _store_checkpoint_matrices(pointer, first, second, *, loc=None, ip=None):
    operands = [pointer.ir_value(loc=loc, ip=ip)]
    for fragment in (first, second):
        operands.extend(fragment[i].ir_value(loc=loc, ip=ip) for i in range(4))
    result = llvm.inline_asm(
        T.i32(),
        operands,
        """{
            .reg .b32 p0, p1, p2, p3;
            cvt.rn.bf16x2.f32 p0, $3, $2;
            cvt.rn.bf16x2.f32 p1, $5, $4;
            cvt.rn.bf16x2.f32 p2, $7, $6;
            cvt.rn.bf16x2.f32 p3, $9, $8;
            stmatrix.sync.aligned.m8n8.x4.shared.b16 [$1], {p0, p1, p2, p3};
            mov.u32 $0, 0;
        }""",
        "=r,r,f,f,f,f,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Int32(result)


@dsl_user_op
def _store_shared_pair(pointer, lo, hi, *, loc=None, ip=None):
    value = llvm.inline_asm(
        T.i32(),
        [x.ir_value(loc=loc, ip=ip) for x in (pointer, lo, hi)],
        "{.reg .b32 p; cvt.rn.bf16x2.f32 p,$3,$2; st.shared.b32 [$1],p; mov.u32 $0,0;}",
        "=r,r,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Int32(value)


@dsl_user_op
def _load_raw_four(pointer, *, loc=None, ip=None):
    code = "{.reg .b32 w0,w1;.reg .b16 e0,e1,e2,e3;ld.shared.v2.b32 {w0,w1},[$4];mov.b32 {e0,e1},w0;mov.b32 {e2,e3},w1;"
    for i in range(4):
        code += f"cvt.f32.bf16 ${i},e{i};"
    code += "}"
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [pointer.ir_value(loc=loc, ip=ip)],
        code,
        "=f,=f,=f,=f,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    values = [llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip) for i in range(4)]
    return cute.TensorSSA(
        vector.from_elements(ir.VectorType.get([4], T.f32()), values, loc=loc, ip=ip),
        4,
        Float32,
    )


@dsl_user_op
def _norm_bits(x, *, loc=None, ip=None):
    value = llvm.bitcast(T.i32(), x.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    return Int32(value)


@dsl_user_op
def _norm_float(x, *, loc=None, ip=None):
    value = llvm.bitcast(T.f32(), x.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    return Float32(value)


@cute.jit
def _split_normalizer(norm):
    bits = _norm_bits(norm)
    exponent = bits & Int32(0x7F800000)
    power, gain = norm, Float32(1)
    if exponent > 0 and exponent < Int32(0x7F800000):
        power = _norm_float(bits & Int32(-0x00800000))
        gain = _norm_float((bits & Int32(0x007FFFFF)) | Int32(0x3F800000))
    return power, gain


@cute.jit
def _store_forward_gram(rows, gains, segments, coefficients, lane: Int32):
    accumulator = cute.make_rmem_tensor(4, Float32)
    accumulator.fill(0.0)
    a_row = (lane % 16) % 12
    b_row = lane % 8
    for step in cutlass.range_constexpr(8):
        col = step * 16
        a = cute.make_rmem_tensor(4, Int32)
        b = cute.make_rmem_tensor(2, Int32)
        a.store(
            _ldmatrix4(
                rows.iterator.toint() + (a_row * 136 + (lane // 16) * 8 + col) * 2
            )
        )
        b.store(
            _ldmatrix2(
                rows.iterator.toint() + (b_row * 136 + ((lane % 16) // 8) * 8 + col) * 2
            )
        )
        accumulator.store(
            _mma_bf16(a[0], a[1], a[2], a[3], b[0], b[1], accumulator.load())
        )
    for element in cutlass.range_constexpr(4):
        row = lane // 4 + element // 2 * 8
        source = lane % 4 * 2 + element % 2
        if row < 12:
            target = row
            if row >= 8:
                target = row - 4
            coefficient = Float32(0)
            if source <= target:
                coefficient = (
                    accumulator[element]
                    * gains[row]
                    * gains[source]
                    * segments[target, source]
                )
            coefficients[row, source] = coefficient


_ROLLING_CTAS_PER_SM = 6


class GdnDeferredWYKernel:
    def __init__(
        self,
        heads: int,
        vheads: int,
        normalize: bool,
        enable_pdl: bool,
        prepared_lengths: bool,
        tiles: int,
        packed_current_qk: bool,
        prepare_pending_before_pdl: bool,
        wait_for_convolution_completion: bool,
        flat_checkpoint_tma: bool,
        retain_replay_keys: bool,
    ):
        self.heads = heads
        self.vheads = vheads
        self.normalize = normalize
        self.enable_pdl = enable_pdl
        self.prepared_lengths = prepared_lengths
        self.value_tile = 32
        self.stages = 3 if tiles > 2 else 2
        self.heads_per_cta = 1
        self.tiles_per_head = 4
        self.tiles = tiles
        self.packed_current_qk = packed_current_qk
        self.prepare_pending_before_pdl = prepare_pending_before_pdl
        self.wait_for_convolution_completion = wait_for_convolution_completion
        self.flat_checkpoint_tma = flat_checkpoint_tma
        self.retain_replay_keys = retain_replay_keys
        self.consumer_warps = 3
        self.wy_warps = 1
        self.block_threads = 160
        self.resident_blocks = _ROLLING_CTAS_PER_SM if self.stages == 3 else 8
        self.store_group = 4

    @cute.jit
    def checkpoint_view(self, tensor):
        pages = Int64(tensor.shape[0])
        page_rows = Int64(tensor.stride[0]) // 128
        if cutlass.const_expr(self.flat_checkpoint_tma):
            # Exclude the trailing page gap from the addressable span.
            rows = (pages - 1) * page_rows + self.vheads * 128
            layout = cute.make_layout((rows, 128), stride=(128, 1))
        else:
            layout = cute.make_layout(
                (tensor.shape[2], tensor.shape[3], tensor.shape[1], tensor.shape[0]),
                stride=(
                    tensor.stride[2],
                    tensor.stride[3],
                    tensor.stride[1],
                    tensor.stride[0],
                ),
            )
        return cute.make_tensor(tensor.iterator, layout), (pages, page_rows)

    @cute.jit
    def checkpoint_tile(
        self, tensor, geometry, page, head, tile, rows: cutlass.Constexpr
    ):
        if cutlass.const_expr(self.flat_checkpoint_tma):
            pages, page_rows = geometry
            # Negative or out-of-bounds pages must stay out of the 2-D map,
            # including when the original request index could exceed int32.
            bounded_page = page
            if page < 0:
                bounded_page = Int64(-1)
            if page >= pages:
                bounded_page = pages
            linear_tile = (
                bounded_page * (page_rows // rows) + head * (128 // rows) + tile
            )
            return cute.local_tile(tensor, (rows, 136), (Int32(linear_tile), 0))
        return cute.local_tile(tensor, (rows, 136), (tile, 0, head, page))

    @cute.jit
    def __call__(
        self,
        operands: tuple,
        strides: tuple,
        batch: Int32,
        capacity: Int32,
        scale: Float32,
        qkv_tensors,
        state_tensor,
        output_state_tensor,
        stream: cuda.CUstream,
    ):
        atoms, sources = (), ()
        # Q, current K, previous K, current V, previous V.
        for role in cutlass.range_constexpr(5):
            if cutlass.const_expr(self.packed_current_qk and role == 0):
                query = qkv_tensors[0]
                packed = cute.make_tensor(
                    query.iterator,
                    cute.make_layout(
                        (128, self.heads, 2, 4, query.shape[0]),
                        stride=(
                            1,
                            128,
                            128 * self.heads,
                            query.stride[1],
                            query.stride[0],
                        ),
                    ),
                )
                shared = cute.make_layout((128, 1, 2, 4), stride=(1, 128, 128, 256))
                atom, source = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileG2SOp(), packed, shared, (128, 1, 2, 4)
                )
            elif cutlass.const_expr(self.packed_current_qk and role == 1):
                # The packed request handles both current roles.
                atom, source = atoms[0], sources[0]
            else:
                tensor = qkv_tensors[role]
                columns = 128 if role < 3 else self.value_tile
                if cutlass.const_expr(role == 2 or role == 4):
                    source = cute.make_tensor(
                        tensor.iterator,
                        cute.make_layout(
                            (
                                tensor.shape[2],
                                tensor.shape[4],
                                tensor.shape[3],
                                tensor.shape[1],
                                tensor.shape[0],
                            ),
                            stride=(
                                tensor.stride[2],
                                tensor.stride[4],
                                tensor.stride[3],
                                tensor.stride[1],
                                tensor.stride[0],
                            ),
                        ),
                    )
                else:
                    source = cute.make_tensor(
                        tensor.iterator,
                        cute.make_layout(
                            (
                                tensor.shape[1],
                                tensor.shape[3],
                                tensor.shape[2],
                                tensor.shape[0],
                            ),
                            stride=(
                                tensor.stride[1],
                                tensor.stride[3],
                                tensor.stride[2],
                                tensor.stride[0],
                            ),
                        ),
                    )
                atom, source = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileG2SOp(),
                    source,
                    cute.make_layout((4, columns), stride=(columns, 1)),
                    (4, columns),
                )
            atoms += (atom,)
            sources += (source,)
        h_layout = cute.make_layout((self.value_tile, 136), stride=(136, 1))
        state_source, state_geometry = self.checkpoint_view(state_tensor)
        state_atom, state_source = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            state_source,
            h_layout,
            (self.value_tile, 136),
        )
        store_tensor, store_geometry = self.checkpoint_view(output_state_tensor)
        store_rows = self.value_tile // 2 if self.stages == 3 else self.value_tile
        store_layout = cute.make_layout((store_rows, 136), stride=(136, 1))
        store_atom, store_source = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            store_tensor,
            store_layout,
            (store_rows, 136),
        )
        if cutlass.const_expr(self.stages == 3):
            terminal_atom, terminal_source = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                store_tensor,
                h_layout,
                (self.value_tile, 136),
            )
        else:
            terminal_atom, terminal_source = store_atom, store_source
        self.run(
            operands,
            strides,
            capacity,
            scale,
            atoms,
            sources,
            state_atom,
            state_source,
            state_geometry,
            store_atom,
            store_source,
            terminal_atom,
            terminal_source,
            store_geometry,
        ).launch(
            grid=(
                batch * (self.vheads // self.heads_per_cta) * (4 // self.tiles),
                1,
                1,
            ),
            block=(self.block_threads, 1, 1),
            stream=stream,
            # The kernel still issues its outgoing launch hint. This flag
            # controls admission before convolution has finished.
            use_pdl=self.enable_pdl and not self.wait_for_convolution_completion,
            min_blocks_per_mp=self.resident_blocks,
        )

    @cute.jit
    def prefetch(
        self,
        tile: Int32,
        buffers,
        raw_v,
        barriers,
        atoms: tuple,
        sources: tuple,
        state_atom,
        state_source,
        state_geometry,
        batch: Int32,
        first_hv: Int32,
        index: Int64,
        old_row: Int32,
        old_bank: Int32,
        first_value_tile: Int32,
    ):
        warp = cute.arch.thread_idx()[0] // 32
        if warp == 0:
            stage = tile % self.stages
            hv = first_hv + tile // self.tiles_per_head
            value_tile = first_value_tile + tile % self.tiles_per_head
            bar = barriers.iterator + stage
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar, self.value_tile * (136 * 2 + 8 * 2)
                )
            state = self.checkpoint_tile(
                state_source, state_geometry, index, hv, value_tile, self.value_tile
            )
            target = buffers[None, None, stage]
            dst, src = cpasync.tma_partition(
                state_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(target, 0, 2),
                cute.group_modes(state, 0, 2),
            )
            cute.copy(state_atom, src, dst, tma_bar_ptr=bar)
            for previous in cutlass.range_constexpr(2):
                role = 4 if previous == 0 else 3
                row_offset = 0 if previous == 0 else 4
                target = cute.make_tensor(
                    raw_v.iterator
                    + stage * 8 * self.value_tile
                    + row_offset * self.value_tile,
                    cute.make_layout((4, self.value_tile), stride=(self.value_tile, 1)),
                )
                if cutlass.const_expr(previous == 0):
                    source = cute.local_tile(
                        sources[role],
                        (4, self.value_tile),
                        (0, value_tile, hv, old_row, old_bank),
                    )
                else:
                    source = cute.local_tile(
                        sources[role], (4, self.value_tile), (0, value_tile, hv, batch)
                    )
                dst, src = cpasync.tma_partition(
                    atoms[role],
                    0,
                    cute.make_layout(1),
                    cute.group_modes(target, 0, 2),
                    cute.group_modes(source, 0, 2),
                )
                cute.copy(atoms[role], src, dst, tma_bar_ptr=bar)

    @cute.jit
    def verify(
        self,
        h,
        values,
        packed,
        gains,
        coefficients,
        prefixes,
        beta,
        out,
        batch: Int32,
        hv: Int32,
        value_tile: Int32,
        lane: Int32,
        accepted: Int32,
        correction,
        coefficients_ready,
        replay_ready,
        stage_reusable,
    ):
        products = cute.make_rmem_tensor((4, 2, 2), Float32)
        products.store(_checkpoint_products(h, packed, lane))
        projected = cute.make_rmem_tensor(12, Float32)
        projected.store(_projected_checkpoint_rows(products, gains, lane))
        value = lane // 4 + (lane % 4) * 8

        # State/QK projection is independent of the forward Gram.
        cute.arch.mbarrier_wait(coefficients_ready, 0)
        # All tokens of a value row now belong to the same lane.
        updates = cute.make_rmem_tensor(8, Float32)
        current_v = cute.make_rmem_tensor(4, Float32)
        for token in cutlass.range_constexpr(8):
            if cutlass.const_expr(token == 4):
                # Finish the current V loads before releasing the stage.
                for t in cutlass.range_constexpr(4):
                    current_v[t] = Float32(values[t + 4, value])
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(replay_ready)
                    cute.arch.mbarrier_arrive(stage_reusable)
            u = Float32(0.0)
            if (token >= 4) | (token < accepted):
                base_weight = prefixes[token]
                base_key = Float32(0.0)
                if base_weight > 0:
                    base_key = base_weight * projected[token]
                if cutlass.const_expr(token < 4):
                    residual = Float32(values[token, value]) - base_key
                else:
                    residual = current_v[token - 4] - base_key
                for past_token in cutlass.range_constexpr(token):
                    residual -= coefficients[token, past_token] * updates[past_token]
                u = beta[0, token] * residual
            updates[token] = u
            if cutlass.const_expr(token < 4):
                correction[token, value] = u
            else:
                q_row = 8 + token - 4
                result = Float32(0.0)
                weight = prefixes[token]
                if weight > 0:
                    result = weight * projected[q_row]
                for past_token in cutlass.range_constexpr(token + 1):
                    result += coefficients[q_row, past_token] * updates[past_token]
                out[
                    ((Int64(batch) * 4 + token - 4) * self.vheads + hv) * 128
                    + value_tile * self.value_tile
                    + value
                ] = out.element_type(result)

    @cute.jit
    def replay(
        self,
        h,
        v,
        prefixes,
        accepted: Int32,
        warp: Int32,
        lane: Int32,
        correction,
        packed,
        gains,
        segments,
        replay_keys,
    ):
        value = warp * 16 + lane % 16
        first_rank = (lane // 16) * 2
        delta = cute.make_rmem_tensor(2, Float32)
        delta.fill(0.0)
        for part in cutlass.range_constexpr(2):
            rank = first_rank + part
            if rank < accepted:
                weight = gains[rank] * segments[3, rank]
                delta[part] = correction[rank, value] * weight
        row = warp * 16 + lane // 4
        if cutlass.const_expr(self.stages == 3):
            a0, a1 = _shuffle_replay_delta(delta[0], delta[1], lane)
        else:
            cute.arch.sync_warp()
            address = v.iterator.toint() + (value * 8 + first_rank) * 2
            _write_delta_pair(address, address + 4 * 2, delta[0], delta[1])
            cute.arch.sync_warp()
            pair = (lane % 2) * 2
            address = v.iterator.toint() + (row * 8 + pair) * 2
            if lane % 4 >= 2:
                address += 4 * 2
            a0 = _shared_word(address)
            a1 = _shared_word(address + 8 * 8 * 2)
        # The K8 operand repeats four exact BF16 keys for the high and
        # residual correction halves.
        # Each eight-lane group supplies addresses for one feature block.
        key_row = packed.iterator.toint() + ((lane % 4) * 136 + (lane // 8) * 8) * 2
        scale = prefixes[3]
        for group in cutlass.range_constexpr(16 // self.store_group):
            keys = cute.make_rmem_tensor(self.store_group, Int32)
            if cutlass.const_expr(self.retain_replay_keys):
                keys.store(replay_keys[None, group].load())
            else:
                keys.store(
                    _ldmatrix_previous_keys(key_row + group * self.store_group * 8 * 2)
                )
            accumulators = cute.make_rmem_tensor((4, self.store_group), Float32)
            if cutlass.const_expr(self.stages == 3):
                state_row = (
                    h.iterator.toint()
                    + ((warp * 16 + lane % 16) * 136 + (lane // 16) * 8) * 2
                )
                for pair in cutlass.range_constexpr(self.store_group // 2):
                    block = group * self.store_group + pair * 2
                    state_words = cute.make_rmem_tensor(4, Int32)
                    state_words.store(_ldmatrix4(state_row + block * 8 * 2))
                    # Each seed word contains the two BF16 columns this lane owns.
                    for member in cutlass.range_constexpr(2):
                        part = pair * 2 + member
                        first = _scale_checkpoint_word(state_words[2 * member], scale)
                        second = _scale_checkpoint_word(
                            state_words[2 * member + 1], scale
                        )
                        accumulators[0, part] = first[0]
                        accumulators[1, part] = first[1]
                        accumulators[2, part] = second[0]
                        accumulators[3, part] = second[1]
            else:
                for part in cutlass.range_constexpr(self.store_group):
                    block = group * self.store_group + part
                    column = block * 8 + (lane % 4) * 2
                    accumulators[0, part] = scale * Float32(h[row, column])
                    accumulators[1, part] = scale * Float32(h[row, column + 1])
                    accumulators[2, part] = scale * Float32(h[row + 8, column])
                    accumulators[3, part] = scale * Float32(h[row + 8, column + 1])
            for part in cutlass.range_constexpr(self.store_group):
                accumulators[None, part].store(
                    _mma_bf16_k8(a0, a1, keys[part], accumulators[None, part].load())
                )
            if cutlass.const_expr(self.stages == 3):
                # Each eight-lane group supplies row addresses for one
                # of the four 8x8 matrices in two K8 output fragments.
                store_row = warp * 16 + lane % 16
                for pair in cutlass.range_constexpr(self.store_group // 2):
                    part = pair * 2
                    block = group * self.store_group + part + lane // 16
                    address = h.iterator.toint() + (store_row * 136 + block * 8) * 2
                    _store_checkpoint_matrices(
                        address,
                        accumulators[None, part].load(),
                        accumulators[None, part + 1].load(),
                    )
            else:
                for part in cutlass.range_constexpr(self.store_group):
                    block = group * self.store_group + part
                    column = block * 8 + (lane % 4) * 2
                    _store_shared_pair(
                        h.iterator.toint() + (row * 136 + column) * 2,
                        accumulators[0, part],
                        accumulators[1, part],
                    )
                    _store_shared_pair(
                        h.iterator.toint() + ((row + 8) * 136 + column) * 2,
                        accumulators[2, part],
                        accumulators[3, part],
                    )
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()

    @cute.jit
    def prefetch_previous_key(self, raw_qk, atom, source, key_head, row, bank, barrier):
        target = raw_qk[None, None, 2]
        key = cute.local_tile(source, (4, 128), (0, 0, key_head, row, bank))
        dst, src = cpasync.tma_partition(
            atom,
            0,
            cute.make_layout(1),
            cute.group_modes(target, 0, 2),
            cute.group_modes(key, 0, 2),
        )
        cute.copy(atom, src, dst, tma_bar_ptr=barrier)

    @cute.kernel
    def run(
        self,
        operands: tuple,
        strides: tuple,
        capacity: Int32,
        scale: Float32,
        atoms: tuple,
        sources: tuple,
        state_atom,
        state_source,
        state_geometry,
        store_atom,
        store_source,
        terminal_atom,
        terminal_source,
        store_geometry,
    ):
        if cutlass.const_expr(self.enable_pdl and not self.prepare_pending_before_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        tid = cute.arch.thread_idx()[0]
        warp, lane = tid // 32, tid % 32
        group = cute.arch.block_idx()[0]
        first_value_tile = (group % (4 // self.tiles)) * self.tiles
        group = group // (4 // self.tiles)
        groups = self.vheads // self.heads_per_cta
        batch = group // groups
        first_hv = (group % groups) * self.heads_per_cta
        key_head = first_hv // (self.vheads // self.heads)
        tensors = tuple(
            cute.make_tensor(p, cute.make_layout(9223372036854775807)) for p in operands
        )
        (
            a,
            b,
            pa,
            pb,
            A_log,
            dt_bias,
            indices,
            pending_rows,
            accepts,
            pending_pages,
            out,
        ) = tensors
        ast, bst, past, pbst, payload_bank_stride, page_bank_stride = strides
        index = Int64(indices[batch])
        code = Int32(pending_rows[batch])
        if cutlass.const_expr(self.prepared_lengths):
            prepared_count = Int32(accepts[batch])
        old_row, old_bank = Int32(0), Int32(0)
        accepted, destination = Int32(0), Int64(-1)
        if code >= 0 and Int64(code) < Int64(capacity) * 2 and index > 0:
            old_bank = Int32(code >= capacity)
            old_row = code - old_bank * capacity
            if cutlass.const_expr(self.prepared_lengths):
                accepted = prepared_count
            else:
                page = Int64(
                    pending_pages[Int64(old_bank) * page_bank_stride + old_row]
                )
                if page == index:
                    accepted = Int32(accepts[code])
            if accepted < 0:
                accepted = Int32(0)
            if accepted > 4:
                accepted = Int32(4)
            if accepted > 0:
                destination = index
        smem = cutlass.utils.SmemAllocator()
        raw_qk = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout((4, 128, 3), stride=(128, 1, 512)),
            byte_alignment=128,
        )
        qk_bar = smem.allocate_tensor(Int64, cute.make_layout(1), byte_alignment=8)
        state = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout(
                (self.value_tile, 136, self.stages),
                stride=(136, 1, self.value_tile * 136),
            ),
            byte_alignment=128,
        )
        raw_v = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout(
                (8, self.value_tile, self.stages),
                stride=(self.value_tile, 1, 8 * self.value_tile),
            ),
            byte_alignment=128,
        )
        values = cute.make_tensor(
            raw_v.iterator,
            cute.make_layout(
                (8, self.value_tile, self.stages), stride=(1, 8, 8 * self.value_tile)
            ),
        )
        bars = smem.allocate_tensor(
            Int64, cute.make_layout(self.stages), byte_alignment=8
        )
        free_bars = smem.allocate_tensor(
            Int64, cute.make_layout(self.stages), byte_alignment=8
        )
        projections_ready = smem.allocate_tensor(
            Int64, cute.make_layout(self.stages), byte_alignment=8
        )
        coefficients_ready = smem.allocate_tensor(
            Int64, cute.make_layout(1), byte_alignment=8
        )
        normalized_ready = smem.allocate_tensor(
            Int64, cute.make_layout(1), byte_alignment=8
        )
        gates_ready = smem.allocate_tensor(Int64, cute.make_layout(1), byte_alignment=8)
        packed = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout((12, 136), stride=(136, 1)),
            byte_alignment=16,
        )
        gain = smem.allocate_tensor(Float32, cute.make_layout(12))
        coefficients = smem.allocate_tensor(
            Float32, cute.make_layout((12, 8), stride=(8, 1))
        )
        segments = smem.allocate_tensor(
            Float32, cute.make_layout((8, 8), stride=(8, 1))
        )
        prefixes = smem.allocate_tensor(Float32, cute.make_layout(8))
        # The accepted corrections reuse the retired Q/K TMA storage.
        corrections = cute.make_tensor(
            cute.recast_tensor(raw_qk, Float32).iterator,
            cute.make_layout(
                (4, self.value_tile, self.stages),
                stride=(self.value_tile + 8, 1, 4 * (self.value_tile + 8)),
            ),
        )
        decay = smem.allocate_tensor(
            Float32, cute.make_layout((self.heads_per_cta, 8), stride=(8, 1))
        )
        beta = smem.allocate_tensor(
            Float32, cute.make_layout((self.heads_per_cta, 8), stride=(8, 1))
        )
        if warp == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(qk_bar.iterator, 1)
                cute.arch.mbarrier_init(coefficients_ready.iterator, 1)
                cute.arch.mbarrier_init(normalized_ready.iterator, 4)
                cute.arch.mbarrier_init(gates_ready.iterator, 1)
                for stage in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(bars.iterator + stage, 1)
                    cute.arch.mbarrier_init(
                        free_bars.iterator + stage, self.consumer_warps
                    )
                    cute.arch.mbarrier_init(
                        projections_ready.iterator + stage, self.wy_warps
                    )
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        if cutlass.const_expr(self.prepare_pending_before_pdl):
            if warp == 0:
                qk_bytes = Int32(2 * 4 * 128 * 2)
                if accepted > 0:
                    qk_bytes += Int32(4 * 128 * 2)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(qk_bar.iterator, qk_bytes)
                if accepted > 0:
                    self.prefetch_previous_key(
                        raw_qk,
                        atoms[2],
                        sources[2],
                        key_head,
                        old_row,
                        old_bank,
                        qk_bar.iterator,
                    )
            cute.arch.griddepcontrol_wait()
            # With a complete incoming edge, a single resident wave can let
            # kernel completion trigger the next layer's convolution.
            if cutlass.const_expr(not self.wait_for_convolution_completion):
                cute.arch.griddepcontrol_launch_dependents()
        if warp == 0:
            if cutlass.const_expr(not self.prepare_pending_before_pdl):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        qk_bar.iterator, 3 * 4 * 128 * 2
                    )
            for role in cutlass.range_constexpr(2):
                if cutlass.const_expr(self.packed_current_qk and role == 0):
                    target = cute.make_tensor(
                        raw_qk.iterator,
                        cute.make_layout((128, 1, 2, 4), stride=(1, 128, 128, 256)),
                    )
                    source = cute.local_tile(
                        sources[0], (128, 1, 2, 4), (0, key_head, 0, 0, batch)
                    )
                    dst, src = cpasync.tma_partition(
                        atoms[0],
                        0,
                        cute.make_layout(1),
                        cute.group_modes(target, 0, 4),
                        cute.group_modes(source, 0, 4),
                    )
                    cute.copy(atoms[0], src, dst, tma_bar_ptr=qk_bar.iterator)
                elif cutlass.const_expr(not self.packed_current_qk):
                    target = raw_qk[None, None, role]
                    source = cute.local_tile(
                        sources[role], (4, 128), (0, 0, key_head, batch)
                    )
                    dst, src = cpasync.tma_partition(
                        atoms[role],
                        0,
                        cute.make_layout(1),
                        cute.group_modes(target, 0, 2),
                        cute.group_modes(source, 0, 2),
                    )
                    cute.copy(atoms[role], src, dst, tma_bar_ptr=qk_bar.iterator)
            if cutlass.const_expr(not self.prepare_pending_before_pdl):
                self.prefetch_previous_key(
                    raw_qk,
                    atoms[2],
                    sources[2],
                    key_head,
                    old_row,
                    old_bank,
                    qk_bar.iterator,
                )
        for tile in cutlass.range_constexpr(self.stages):
            if cutlass.const_expr(tile < self.tiles and (self.stages < 3 or tile == 0)):
                self.prefetch(
                    tile,
                    state,
                    raw_v,
                    bars,
                    atoms,
                    sources,
                    state_atom,
                    state_source,
                    state_geometry,
                    batch,
                    first_hv,
                    index,
                    old_row,
                    old_bank,
                    first_value_tile,
                )
        if (warp == self.consumer_warps + 1) & (lane < 8):
            head, token = Int32(0), lane
            hv = first_hv + head
            gate, bt = Float32(0), Float32(0)
            if (token >= 4) | (token < accepted):
                av, bv = Float32(0), Float32(0)
                if token < 4:
                    av = Float32(
                        pa[
                            Int64(old_bank) * payload_bank_stride
                            + Int64(old_row) * past[0]
                            + token * past[1]
                            + hv * past[2]
                        ]
                    )
                    bv = Float32(
                        pb[
                            Int64(old_bank) * payload_bank_stride
                            + Int64(old_row) * pbst[0]
                            + token * pbst[1]
                            + hv * pbst[2]
                        ]
                    )
                else:
                    av = Float32(
                        a[Int64(batch) * ast[0] + (token - 4) * ast[1] + hv * ast[2]]
                    )
                    bv = Float32(
                        b[Int64(batch) * bst[0] + (token - 4) * bst[1] + hv * bst[2]]
                    )
                x = av + Float32(dt_bias[hv])
                sp = x
                if x <= 20.0:
                    sp = cute.math.log(
                        1.0 + cute.math.exp(x, fastmath=True), fastmath=True
                    )
                gate = -cute.math.exp(Float32(A_log[hv]), fastmath=True) * sp
                gate = cute.arch.fmax(gate, Float32(-1e30))
                bt = 1.0 / (1.0 + cute.math.exp(-bv, fastmath=True))
            decay[head, token] = cute.math.exp(gate, fastmath=True)
            beta[head, token] = bt
        cute.arch.mbarrier_wait(qk_bar.iterator, 0)
        if cutlass.const_expr(self.stages == 3):
            self.prefetch(
                1,
                state,
                raw_v,
                bars,
                atoms,
                sources,
                state_atom,
                state_source,
                state_geometry,
                batch,
                first_hv,
                index,
                old_row,
                old_bank,
                first_value_tile,
            )
        if warp < 4:
            rq = cute.make_rmem_tensor(4, Float32)
            rk = cute.make_rmem_tensor(4, Float32)
            rp = cute.make_rmem_tensor(4, Float32)
            sum_q, sum_k, sum_p = Float32(0), Float32(0), Float32(0)
            base = raw_qk.iterator.toint() + lane * 4 * 2
            prior_address = base + (8 + warp) * 128 * 2
            if cutlass.const_expr(self.packed_current_qk):
                address = base + warp * 256 * 2
                key_address = address + 128 * 2
            else:
                address = base + warp * 128 * 2
                key_address = address + 4 * 128 * 2
            rq.store(_load_raw_four(address))
            rk.store(_load_raw_four(key_address))
            rp.fill(0.0)
            if warp < accepted:
                rp.store(_load_raw_four(prior_address))
            for part in cutlass.range_constexpr(4):
                sum_q += rq[part] * rq[part]
                sum_k += rk[part] * rk[part]
                sum_p += rp[part] * rp[part]
            for shift in cutlass.range_constexpr(5):
                sum_q += cute.arch.shuffle_sync_bfly(sum_q, 1 << shift)
                sum_k += cute.arch.shuffle_sync_bfly(sum_k, 1 << shift)
                sum_p += cute.arch.shuffle_sync_bfly(sum_p, 1 << shift)
            iq, ik, ip = scale, Float32(1), Float32(1)
            if cutlass.const_expr(self.normalize):
                iq *= cute.math.rsqrt(sum_q + 1e-6, fastmath=True)
                ik = cute.math.rsqrt(sum_k + 1e-6, fastmath=True)
                ip = cute.math.rsqrt(sum_p + 1e-6, fastmath=True)
            power_p, gain_p = _split_normalizer(ip)
            if cutlass.const_expr(self.normalize):
                # Keep the rank weight at most one when scaling the
                # correction. The key carries the inverse power of two.
                power_p *= 2.0
                gain_p *= 0.5
            power_k, gain_k = _split_normalizer(ik)
            power_q, gain_q = _split_normalizer(iq)
            for part in cutlass.range_constexpr(4):
                feature = lane * 4 + part
                packed[warp, feature] = cutlass.BFloat16(rp[part] * power_p)
                packed[warp + 4, feature] = cutlass.BFloat16(rk[part] * power_k)
                packed[warp + 8, feature] = cutlass.BFloat16(rq[part] * power_q)
            if lane == 0:
                gain[warp] = gain_p
                gain[warp + 4] = gain_k
                gain[warp + 8] = gain_q
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(normalized_ready.iterator)
        if warp == self.consumer_warps + 1:
            cute.arch.sync_warp()
        if (warp == self.consumer_warps + 1) & (lane < 8):
            cumulative = Float32(1.0)
            for step in cutlass.range_constexpr(8):
                token = 7 - step
                if token <= lane:
                    segments[lane, token] = cumulative
                    cumulative *= decay[0, token]
                else:
                    segments[lane, token] = Float32(0.0)
            prefixes[lane] = cumulative
        if warp == self.consumer_warps + 1:
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(gates_ready.iterator)
        if warp == 0:
            cute.arch.mbarrier_wait(normalized_ready.iterator, 0)
            cute.arch.mbarrier_wait(gates_ready.iterator, 0)
            _store_forward_gram(packed, gain, segments, coefficients, lane)
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(coefficients_ready.iterator)
            if cutlass.const_expr(self.stages == 3):
                # The third resident tile follows the first two projections.
                self.prefetch(
                    2,
                    state,
                    raw_v,
                    bars,
                    atoms,
                    sources,
                    state_atom,
                    state_source,
                    state_geometry,
                    batch,
                    first_hv,
                    index,
                    old_row,
                    old_bank,
                    first_value_tile,
                )
            if cutlass.const_expr(self.stages == 3):
                retirement_tiles = self.tiles - self.stages
            else:
                retirement_tiles = self.tiles
            for tile in cutlass.range(retirement_tiles):
                stage = tile % self.stages
                head = tile // self.tiles_per_head
                value_tile = first_value_tile + tile % self.tiles_per_head
                hv = first_hv + head
                cute.arch.mbarrier_wait(
                    free_bars.iterator + stage, (tile // self.stages) % 2
                )
                if cutlass.const_expr(self.stages != 3):
                    if destination >= 0:
                        target = self.checkpoint_tile(
                            store_source,
                            store_geometry,
                            destination,
                            hv,
                            value_tile,
                            self.value_tile,
                        )
                        shared, target = cpasync.tma_partition(
                            store_atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(state[None, None, stage], 0, 2),
                            cute.group_modes(target, 0, 2),
                        )
                        with cute.arch.elect_one():
                            cute.copy(store_atom, shared, target)
                            cute.arch.cp_async_bulk_commit_group()
                            if tile + self.stages < self.tiles:
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                if tile + self.stages < self.tiles:
                    self.prefetch(
                        tile + self.stages,
                        state,
                        raw_v,
                        bars,
                        atoms,
                        sources,
                        state_atom,
                        state_source,
                        state_geometry,
                        batch,
                        first_hv,
                        index,
                        old_row,
                        old_bank,
                        first_value_tile,
                    )
            if cutlass.const_expr(self.stages == 3):
                if destination >= 0:
                    # Each terminal slab is now immutable. The existing
                    # consumer barrier publishes both halves before one store.
                    for tile in cutlass.range(retirement_tiles, self.tiles):
                        stage = tile % self.stages
                        cute.arch.mbarrier_wait(
                            free_bars.iterator + stage, (tile // self.stages) % 2
                        )
                        hv = first_hv + tile // self.tiles_per_head
                        value_tile = first_value_tile + tile % self.tiles_per_head
                        target = self.checkpoint_tile(
                            terminal_source,
                            store_geometry,
                            destination,
                            hv,
                            value_tile,
                            self.value_tile,
                        )
                        shared, target = cpasync.tma_partition(
                            terminal_atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(state[None, None, stage], 0, 2),
                            cute.group_modes(target, 0, 2),
                        )
                        with cute.arch.elect_one():
                            cute.copy(terminal_atom, shared, target)
                            cute.arch.cp_async_bulk_commit_group()
                    with cute.arch.elect_one():
                        cute.arch.cp_async_bulk_wait_group(0)
            else:
                with cute.arch.elect_one():
                    cute.arch.cp_async_bulk_wait_group(0)
        elif warp < 1 + self.wy_warps:
            cute.arch.mbarrier_wait(normalized_ready.iterator, 0)
            for tile in cutlass.range(self.tiles):
                stage = tile % self.stages
                head = tile // self.tiles_per_head
                value_tile = first_value_tile + tile % self.tiles_per_head
                hv = first_hv + head
                cute.arch.mbarrier_wait(
                    bars.iterator + stage, (tile // self.stages) % 2
                )

                self.verify(
                    state[None, None, stage],
                    raw_v[None, None, stage],
                    packed,
                    gain,
                    coefficients,
                    prefixes,
                    beta,
                    out,
                    batch,
                    hv,
                    value_tile,
                    lane,
                    accepted,
                    corrections[None, None, stage],
                    coefficients_ready.iterator,
                    projections_ready.iterator + stage,
                    free_bars.iterator + stage,
                )
        elif warp < 1 + self.consumer_warps:
            replay_warp = warp - 1 - self.wy_warps
            cute.arch.mbarrier_wait(normalized_ready.iterator, 0)
            if cutlass.const_expr(self.retain_replay_keys):
                # Key fragments belong to the head, so every value tile can
                # consume the same four fragments after normalized_ready.
                replay_keys = cute.make_rmem_tensor(
                    (self.store_group, 16 // self.store_group), Int32
                )
                if destination >= 0:
                    key_row = (
                        packed.iterator.toint()
                        + ((lane % 4) * 136 + (lane // 8) * 8) * 2
                    )
                    for group in cutlass.range_constexpr(16 // self.store_group):
                        replay_keys[None, group].store(
                            _ldmatrix_previous_keys(
                                key_row + group * self.store_group * 8 * 2
                            )
                        )
            else:
                replay_keys = None
            for tile in cutlass.range(self.tiles):
                stage = tile % self.stages
                cute.arch.mbarrier_wait(
                    bars.iterator + stage, (tile // self.stages) % 2
                )
                cute.arch.mbarrier_wait(
                    projections_ready.iterator + stage, (tile // self.stages) % 2
                )
                if destination >= 0:
                    self.replay(
                        state[None, None, stage],
                        values[None, None, stage],
                        prefixes,
                        accepted,
                        replay_warp,
                        lane,
                        corrections[None, None, stage],
                        packed,
                        gain,
                        segments,
                        replay_keys,
                    )
                    if cutlass.const_expr(self.stages == 3):
                        if tile + self.stages < self.tiles:
                            rows = self.value_tile // 2
                            value_tile = first_value_tile + tile % self.tiles_per_head
                            hv = first_hv + tile // self.tiles_per_head
                            source = cute.make_tensor(
                                state[None, None, stage].iterator
                                + replay_warp * rows * 136,
                                cute.make_layout((rows, 136), stride=(136, 1)),
                            )
                            target = self.checkpoint_tile(
                                store_source,
                                store_geometry,
                                destination,
                                hv,
                                value_tile * 2 + replay_warp,
                                rows,
                            )
                            shared, target = cpasync.tma_partition(
                                store_atom,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(source, 0, 2),
                                cute.group_modes(target, 0, 2),
                            )
                            with cute.arch.elect_one():
                                cute.copy(store_atom, shared, target)
                                cute.arch.cp_async_bulk_commit_group()
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(free_bars.iterator + stage)
            if cutlass.const_expr(self.stages == 3):
                if destination >= 0:
                    with cute.arch.elect_one():
                        cute.arch.cp_async_bulk_wait_group(0)


_COMPILED: dict[tuple, dict[tuple, object]] = {}
_DTYPES = {
    torch.bfloat16: cutlass.BFloat16,
    torch.float16: cutlass.Float16,
    torch.float32: Float32,
    torch.int32: Int32,
    torch.int64: Int64,
}


def launch_gdn_deferred_wy(
    q,
    k,
    v,
    *,
    A_log,
    a,
    dt_bias,
    b,
    initial_state,
    initial_state_indices,
    scale,
    use_qk_l2norm,
    pending,
):
    """Read a pending prefix by bank/row, commit it, and verify current T4 rows."""
    batch, tokens, heads, dim = q.shape
    vheads = v.shape[2]
    if (
        tokens != 4
        or dim != 128
        or v.shape[-1] != 128
        or initial_state.dtype != torch.bfloat16
    ):
        raise ValueError("pending replay requires T4 and BF16 K128/V128 state")
    row_stride = initial_state.stride(0)
    if (
        initial_state.stride()[1:] != (128 * 128, 128, 1)
        or row_stride < vheads * 128 * 128
    ):
        raise ValueError("pending replay requires dense K-last state rows")
    if initial_state.data_ptr() % 16 or row_stride * initial_state.element_size() % 16:
        raise ValueError("pending replay requires 16-byte aligned state rows")

    capacity = pending.payload.shape[2] // tokens
    prepared_lengths = pending.steps.shape[0] == 1
    # The banked convolution and this replay kernel share the execution stream.
    # Use a completion dependency on both sides of replay while other ops keep PDL.
    pdl = pdl_enabled() and not isinstance(pending, GdnConvolutionPendingReplay)
    flat_checkpoint_tma = False
    out = q.new_empty((batch, 4, vheads, 128))
    state = from_dlpack(initial_state, assumed_align=16).mark_layout_dynamic(
        leading_dim=3
    )
    if (
        pending.payload.stride(-1) == 1
        and pending.payload.shape[-1] * pending.payload.element_size() % 16 == 0
        and A_log.dtype == dt_bias.dtype == torch.float32
        and all(
            x.stride(-1) == 1
            and x.data_ptr() % 16 == 0
            and all(s > 0 and s * x.element_size() % 16 == 0 for s in x.stride()[:-1])
            for x in (q, k, v)
        )
    ):
        kernel = GdnDeferredWYKernel
        packed = (4, True, False)
        packed_after_conv = (4, True, True)
        tile_configs = ((1, False, False), (4, False, False), packed)
        head_ctas = batch * vheads
        if head_ctas < 768:
            tile_config = (1, False, False)
        else:
            packed_current_qk = (
                q.dtype == k.dtype == torch.bfloat16
                and q.stride() == k.stride()
                and q.stride(2) == 128
                and q.stride(1) >= 2 * heads * 128
                and q.stride(0) >= 4 * q.stride(1)
                and k.data_ptr() - q.data_ptr() == heads * 128 * q.element_size()
                and q.untyped_storage().data_ptr() == k.untyped_storage().data_ptr()
            )
            tile_config = (4, packed_current_qk, False)
        # The banked convolution waits before its launch signal. Standalone
        # callers only get the ordering provided by their own stream.
        if (
            tile_config == packed
            and prepared_lengths
            and pdl
            and isinstance(pending, GdnConvolutionPendingReplay)
            and torch.cuda.is_current_stream_capturing()
        ):
            tile_config = packed_after_conv
        single_wave = head_ctas <= _ROLLING_CTAS_PER_SM * current_platform().sm_count
        wait_for_convolution_completion = (
            tile_config == packed_after_conv and single_wave
        )
        retain_replay_keys = (
            prepared_lengths
            and single_wave
            and tile_config in (packed, packed_after_conv)
        )
        # Bound the signed flat tile coordinate before narrowing it in device code.
        state_pages = initial_state.shape[0]
        flat_checkpoint_tma = (
            state_pages > 0
            and row_stride % (32 * 128) == 0
            and state_pages * (row_stride // 128) < 2**31
        )
        tile_configs = tuple(
            (*config, False, flat_checkpoint_tma, False) for config in tile_configs
        )
        if prepared_lengths:
            tile_configs += ((*packed, False, flat_checkpoint_tma, True),)
            if pdl:
                tile_configs += (
                    (*packed_after_conv, False, flat_checkpoint_tma, False),
                    (*packed_after_conv, True, flat_checkpoint_tma, True),
                )
        tile_config = (
            *tile_config,
            wait_for_convolution_completion,
            flat_checkpoint_tma,
            retain_replay_keys,
        )
        width = pending.payload.shape[-1]
        bank_stride = pending.payload.stride(0)
        layer_offset = (
            pending.payload.storage_offset() + pending.layer * pending.payload.stride(1)
        )
        token_strides = (bank_stride, 4 * width, width, 128, 1)
        gate_strides = (bank_stride, 4 * width, width, 1)
        previous_k = pending.payload.as_strided(
            (2, capacity, 4, heads, 128), token_strides, layer_offset
        )
        previous_v = pending.payload.as_strided(
            (2, capacity, 4, vheads, 128), token_strides, layer_offset + heads * 128
        )
        gate_offset = layer_offset + (heads + vheads) * 128
        previous_a = pending.payload.as_strided(
            (2, capacity, 4, vheads), gate_strides, gate_offset
        )
        previous_b = pending.payload.as_strided(
            (2, capacity, 4, vheads), gate_strides, gate_offset + vheads
        )
        tensors = (
            a,
            b,
            previous_a,
            previous_b,
            A_log,
            dt_bias,
            initial_state_indices,
            pending.rows,
            pending.steps,
            pending.pages[:, pending.layer],
            out,
        )
        strides = tuple(tuple(Int64(s) for s in x.stride()) for x in (a, b)) + (
            (Int64(4 * width), Int64(width), Int64(1)),
            (Int64(4 * width), Int64(width), Int64(1)),
            Int64(bank_stride),
            Int64(pending.pages.stride(0)),
        )
        qkv = tuple(
            from_dlpack(x, assumed_align=16).mark_layout_dynamic(leading_dim=x.ndim - 1)
            for x in (q, k, previous_k, v, previous_v)
        )
        layouts = (qkv, state, state)
    else:
        from tokenspeed_kernel.ops.attention.gdn._cute_dsl._deferred_wy_fallback import (
            GdnDeferredWYStridedKernel,
        )

        kernel = GdnDeferredWYStridedKernel
        tile_configs = ((),)
        tile_config = ()
        tensors = (
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            initial_state_indices,
            pending.payload,
            pending.rows,
            pending.steps,
            pending.pages,
            pending.write_bank,
            out,
        )
        strides = tuple(
            tuple(Int64(s) for s in x.stride()) for x in (q, k, v, a, b)
        ) + (
            Int64(pending.payload.stride(0)),
            Int64(pending.layer * pending.payload.stride(1)),
            Int64(pending.pages.stride(0)),
            Int64(pending.layer * pending.pages.stride(1)),
        )
        layouts = (state,)

    pointers = tuple(
        make_ptr(
            _DTYPES[x.dtype],
            x.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=x.element_size(),
        )
        for x in tensors
    )
    kernel_config = (heads, vheads, use_qk_l2norm, pdl, prepared_lengths)
    key = (
        kernel,
        q.device.index,
        *kernel_config,
        flat_checkpoint_tma,
        tuple(x.dtype for x in tensors),
    )
    stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    args = (
        pointers,
        strides,
        Int32(batch),
        Int32(capacity),
        Float32(128**-0.5 if scale is None else scale),
        *layouts,
        stream,
    )
    with torch.cuda.device(q.device):
        if key not in _COMPILED:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("deferred GDN WY must be warmed before capture")
            # Warm all fixed tile layouts together. Runtime changes to batch
            # size or packed input storage reuse compiled functions.
            _COMPILED[key] = {
                config: cute.compile(kernel(*kernel_config, *config), *args)
                for config in tile_configs
            }
        _COMPILED[key][tile_config](*args)
    return out
