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

"""Blackwell SM100/SM103 CuTe DSL Sparse-MQA kernel (head_dim=256, skipping the zero half).

Consumes NemoChonk's native MQA queries ``[tokens, num_heads, 256]`` directly
against either:

* 528-byte packed FP8 rows ``[K e4m3 (256) | V e4m3 (256) | 4 fp32 ceil-pow2 scales]``
  (3-D ``[slots, 1, 528]`` or page-strided 4-D ``[pages, page_size, 1, 528]``), or
* 1024-byte BF16 ``[K (256) | V (256)]`` rows (MTP layer, 3-D or 4-D paged).

Adapts TokenSpeed's ``d=256`` QSA Blackwell ``tcgen05`` design
(``ops/attention/qsa/_cute_dsl/fp8_prefill.py`` and
``thirdparty/cute_dsl/_qsa_tma_gather/``):

* Runs ``tcgen05`` ``F16BF16`` UMMA on ``d=256`` directly (no zero-padded 512-wide
  Q/O, cutting QK/PV FLOPs, TMEM, SMEM, Q loads, and O stores in half).
* Dequantizes each 128-element E4M3 group in registers using PTX
  ``cvt.rn.bf16x2.e4m3x2`` + ``mul.rn.bf16x2`` with exact power-of-two scales
  (zero rounding error: E4M3 has 3 mantissa bits < BF16's 7, and pow2 scales only
  shift the exponent).
* Overlaps V loads into stage 1 of SMEM with the asynchronous ``tcgen05`` QK MMA
  reading stage 0.
* Uses split-KV across CTAs for small token counts (decode) to saturate SM100/SM103
  HBM3e bandwidth, reducing partials via ``_dsa_merge_splits_kernel``, and unsplit
  single-launch execution for large batches/prefill.
* Computes all slot-scaled global addresses in 64-bit integer arithmetic so caches
  exceeding 2^31 bytes never overflow.
"""

from __future__ import annotations

import math

import cutlass
import torch
from cuda.bindings.driver import CUstream
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, cute
from cutlass._mlir.dialects import llvm as _llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims
from tokenspeed_kernel.ops.attention.dsa.triton import _dsa_merge_splits_kernel
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.thirdparty.cute_dsl._qsa_tma_gather.barrier import wait
from tokenspeed_kernel.thirdparty.cute_dsl._qsa_tma_gather.handles import (
    MmaDesc,
    SmemTile,
)
from tokenspeed_kernel.thirdparty.cute_dsl._qsa_tma_gather.mma import mma_ss

_HEAD_DIM = 256
# Packed FP8 row: 512 E4M3 codes and four FP32 group scales.
_PACKED_ROW_BYTES = 528
_TILE_M = 128
_SW128_BOX_ELEMS = 64  # 64 BF16 = 128 bytes per SW128 row
_SW128_BOX_BYTES = _TILE_M * 128  # 16 KiB per (128 tokens x 64 BF16) box
_KV_STAGE_ELEMS = _TILE_M * _HEAD_DIM  # 32768 BF16 = 64 KiB
_SWIZZLE_ROWS = 8
_LN2 = math.log(2.0)
_LOG2_E = math.log2(math.e)


@dsl_user_op
def _pack_bf16x2(scale: Float32, *, loc=None, ip=None) -> Int32:
    """Pack ``(BFloat16(scale), BFloat16(scale))`` into one 32-bit register."""
    return Int32(
        _llvm.inline_asm(
            T.i32(),
            [scale.ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $1, $1;",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _dequant_fp8x2_lo(word: Int32, scale_bf16x2: Int32, *, loc=None, ip=None) -> Int32:
    """Convert low 2 E4M3 bytes of ``word`` to BF16x2 and scale by ``scale_bf16x2``."""
    return Int32(
        _llvm.inline_asm(
            T.i32(),
            [word.ir_value(loc=loc, ip=ip), scale_bf16x2.ir_value(loc=loc, ip=ip)],
            "{\n"
            ".reg .b16 h;\n"
            ".reg .b32 b;\n"
            "cvt.u16.u32 h, $1;\n"
            "cvt.rn.bf16x2.e4m3x2 b, h;\n"
            "mul.rn.bf16x2 $0, b, $2;\n"
            "}",
            "=r,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _dequant_fp8x2_hi(word: Int32, scale_bf16x2: Int32, *, loc=None, ip=None) -> Int32:
    """Convert high 2 E4M3 bytes of ``word`` to BF16x2 and scale by ``scale_bf16x2``."""
    return Int32(
        _llvm.inline_asm(
            T.i32(),
            [word.ir_value(loc=loc, ip=ip), scale_bf16x2.ir_value(loc=loc, ip=ip)],
            "{\n"
            ".reg .b32 s;\n"
            ".reg .b16 h;\n"
            ".reg .b32 b;\n"
            "shr.u32 s, $1, 16;\n"
            "cvt.u16.u32 h, s;\n"
            "cvt.rn.bf16x2.e4m3x2 b, h;\n"
            "mul.rn.bf16x2 $0, b, $2;\n"
            "}",
            "=r,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_smem_v4_u32(
    smem_addr: Int32, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None
):
    """Store 16 bytes (4 x u32) to a 16-byte-aligned shared address."""
    _llvm.inline_asm(
        None,
        [
            smem_addr.ir_value(loc=loc, ip=ip),
            w0.ir_value(loc=loc, ip=ip),
            w1.ir_value(loc=loc, ip=ip),
            w2.ir_value(loc=loc, ip=ip),
            w3.ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_gmem_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    """Load one aligned int32 from a 64-bit global address."""
    return Int32(
        _llvm.inline_asm(
            T.i32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_gmem_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Load one aligned fp32 from a 64-bit global address."""
    return Float32(
        _llvm.inline_asm(
            T.f32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_gmem_f32(addr: Int64, value: Float32, *, loc=None, ip=None):
    """Store one aligned fp32 to a 64-bit global address."""
    _llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_16(smem_addr: Int32, gmem_addr: Int64, *, loc=None, ip=None):
    """Issue one 16-byte asynchronous global-to-shared copy (bypassing L1)."""
    _llvm.inline_asm(
        None,
        [smem_addr.ir_value(loc=loc, ip=ip), gmem_addr.ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_commit(*, loc=None, ip=None):
    """Commit all prior cp.async copies into a group."""
    _llvm.inline_asm(
        None,
        [],
        "cp.async.commit_group;",
        "",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_wait(*, loc=None, ip=None):
    """Wait for all committed cp.async groups to land in shared memory."""
    _llvm.inline_asm(
        None,
        [],
        "cp.async.wait_group 0;",
        "",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_gmem_bf16_from_f32(addr: Int64, value: Float32, *, loc=None, ip=None):
    """Convert one fp32 to bf16 and store to a 2-byte-aligned 64-bit global address."""
    _llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "{\n"
        ".reg .b16 b;\n"
        "cvt.rn.bf16.f32 b, $1;\n"
        "st.global.u16 [$0], b;\n"
        "}",
        "l,f",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


class _SparseMqaBlackwell:
    """Blackwell SM100/SM103 ``tcgen05`` ``F16BF16`` sparse MQA kernel (``d=256``)."""

    def __init__(
        self,
        *,
        tile_n: int,
        is_packed_fp8: bool,
        return_lse: bool,
        is_split: bool,
        enable_pdl: bool,
    ) -> None:
        if tile_n not in (16, 32):
            raise ValueError(f"tile_n must be 16 or 32, got {tile_n}")
        self.tile_n: int = tile_n
        self.is_packed_fp8: bool = is_packed_fp8
        self.return_lse: bool = return_lse
        self.is_split: bool = is_split
        self.enable_pdl: bool = enable_pdl
        self.cols_per_group: int = tile_n // 2
        self.tmem_cols: int = 64 if tile_n == 16 else 128
        self.p_row_bytes: int = tile_n * 2
        self.p_smem_layout: int = 6 if tile_n == 16 else 4

    @cute.jit
    def __call__(
        self,
        q_ptr: cute.Pointer,
        kv_ptr: cute.Pointer,
        slots_ptr: cute.Pointer,
        lens_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        lse_ptr: cute.Pointer,
        tokens: Int32,
        num_heads: Int32,
        topk: Int32,
        num_splits: Int32,
        q_row_stride: Int64,
        q_head_stride: Int64,
        topk_stride: Int64,
        page_size: Int64,
        page_stride_bytes: Int64,
        row_stride_bytes: Int64,
        scale_log2: Float32,
        stream: CUstream,
    ):
        self.kernel(
            q_ptr,
            kv_ptr,
            slots_ptr,
            lens_ptr,
            out_ptr,
            lse_ptr,
            num_heads,
            topk,
            num_splits,
            q_row_stride,
            q_head_stride,
            topk_stride,
            page_size,
            page_stride_bytes,
            row_stride_bytes,
            scale_log2,
        ).launch(
            grid=(tokens, num_splits, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=self.enable_pdl,
            preferred_smem_carveout=100,
        )

    @cute.jit
    def _load_kv_stage(
        self,
        kv_base: Int64,
        raw_kv_addr: Int32,
        stage_byte_off: cutlass.Constexpr[int],
        slot: Int32,
        tok: Int32,
        half: Int32,
        page_size: Int64,
        page_stride_bytes: Int64,
        row_stride_bytes: Int64,
        is_v: cutlass.Constexpr[int],
    ):
        """Load 128 tokens of K (``is_v=0``) or V (``is_v=1``) into SW128 SMEM.

        Thread ``tid`` covers token ``tok = tid // 2`` and 128-element half
        ``half = tid % 2`` (two 64-BF16 SW128 boxes). Invalid slots zero-fill.
        """
        zero = Int32(0)
        tok_row_off = tok * Int32(128)
        tok_swz = tok & Int32(7)
        base_stage = raw_kv_addr + Int32(stage_byte_off)

        if slot >= Int32(0):
            slot_i64 = Int64(slot)
            row_addr = (
                kv_base
                + (slot_i64 // page_size) * page_stride_bytes
                + (slot_i64 % page_size) * row_stride_bytes
            )
            if cutlass.const_expr(self.is_packed_fp8):
                scale_addr = row_addr + Int64(512 + is_v * 8) + Int64(half) * Int64(4)
                scale_f32 = _ld_gmem_f32(scale_addr)
                s_bf16x2 = _pack_bf16x2(scale_f32)
                payload_base = row_addr + Int64(is_v * 256) + Int64(half) * Int64(128)
                for sub_box in cutlass.range_constexpr(2):
                    box = half * Int32(2) + Int32(sub_box)
                    box_smem = base_stage + box * Int32(_SW128_BOX_BYTES) + tok_row_off
                    for pair in cutlass.range_constexpr(4):
                        src = cute.make_tensor(
                            cute.make_ptr(
                                Int32,
                                payload_base + Int64(sub_box * 64 + pair * 16),
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            cute.make_layout(4),
                        )
                        rmem = cute.make_rmem_tensor(4, Int32)
                        cute.autovec_copy(src, rmem)
                        w0 = rmem[0]
                        w1 = rmem[1]
                        w2 = rmem[2]
                        w3 = rmem[3]
                        c0 = Int32(pair * 2) ^ tok_swz
                        c1 = Int32(pair * 2 + 1) ^ tok_swz
                        _st_smem_v4_u32(
                            box_smem + c0 * Int32(16),
                            _dequant_fp8x2_lo(w0, s_bf16x2),
                            _dequant_fp8x2_hi(w0, s_bf16x2),
                            _dequant_fp8x2_lo(w1, s_bf16x2),
                            _dequant_fp8x2_hi(w1, s_bf16x2),
                        )
                        _st_smem_v4_u32(
                            box_smem + c1 * Int32(16),
                            _dequant_fp8x2_lo(w2, s_bf16x2),
                            _dequant_fp8x2_hi(w2, s_bf16x2),
                            _dequant_fp8x2_lo(w3, s_bf16x2),
                            _dequant_fp8x2_hi(w3, s_bf16x2),
                        )
            else:
                payload_base = row_addr + Int64(is_v * 512) + Int64(half) * Int64(256)
                for sub_box in cutlass.range_constexpr(2):
                    box = half * Int32(2) + Int32(sub_box)
                    box_smem = base_stage + box * Int32(_SW128_BOX_BYTES) + tok_row_off
                    for chunk in cutlass.range_constexpr(8):
                        c = Int32(chunk) ^ tok_swz
                        _cp_async_16(
                            box_smem + c * Int32(16),
                            payload_base + Int64(sub_box * 128 + chunk * 16),
                        )
        else:
            for sub_box in cutlass.range_constexpr(2):
                box = half * Int32(2) + Int32(sub_box)
                box_smem = base_stage + box * Int32(_SW128_BOX_BYTES) + tok_row_off
                for chunk in cutlass.range_constexpr(8):
                    c = Int32(chunk) ^ tok_swz
                    _st_smem_v4_u32(box_smem + c * Int32(16), zero, zero, zero, zero)

        if cutlass.const_expr(not self.is_packed_fp8):
            _cp_async_commit()

    @cute.kernel
    def kernel(
        self,
        q_ptr: cute.Pointer,
        kv_ptr: cute.Pointer,
        slots_ptr: cute.Pointer,
        lens_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        lse_ptr: cute.Pointer,
        num_heads: Int32,
        topk: Int32,
        num_splits: Int32,
        q_row_stride: Int64,
        q_head_stride: Int64,
        topk_stride: Int64,
        page_size: Int64,
        page_stride_bytes: Int64,
        row_stride_bytes: Int64,
        scale_log2: Float32,
    ):
        row, split_idx, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % Int32(32)
        warp = tid // Int32(32)
        head_group = tid // Int32(128)
        token_lane = tid % Int32(128)
        kv_tok = tid // Int32(2)
        kv_half = tid % Int32(2)

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        # Two 64 KiB BF16 stages: stage 0 for K, stage 1 for V (overlapped with QK MMA).
        raw_kv = cutlass.Array(
            BFloat16,
            2 * _KV_STAGE_ELEMS,
            alignment=1024,
            space=cutlass.AddressSpace.smem,
        )
        sQ = cutlass.Array(
            BFloat16,
            self.tile_n * _HEAD_DIM,
            alignment=1024,
            space=cutlass.AddressSpace.smem,
        )
        sP = cutlass.Array(
            BFloat16,
            _TILE_M * self.tile_n,
            alignment=1024,
            space=cutlass.AddressSpace.smem,
        )
        reductions = cutlass.Array(
            Float32,
            8 * self.cols_per_group,
            alignment=16,
            space=cutlass.AddressSpace.smem,
        )
        tm = cutlass.Array(Int32, 1, alignment=16, space=cutlass.AddressSpace.smem)
        done = cutlass.Array(Int64, 1, alignment=16, space=cutlass.AddressSpace.smem)

        if tid == Int32(0):
            prims.mbarrier_init(done, 1)
        prims.fence_mbarrier_init()
        if warp == Int32(0):
            prims.tcgen05_alloc(tm, Int32(self.tmem_cols), group=prims.CTAGroup.CTA_1)
            prims.tcgen05_relinquish_alloc_permit(group=prims.CTAGroup.CTA_1)

        # Compute this split's [split_start, split_end) range in topk_slots[row].
        row_len = _ld_gmem_i32(lens_ptr.toint() + Int64(row) * Int64(4))
        if row_len > topk:
            row_len = topk
        if row_len < Int32(0):
            row_len = Int32(0)

        if cutlass.const_expr(self.is_split):
            num_tiles = (row_len + Int32(_TILE_M - 1)) // Int32(_TILE_M)
            tiles_per_split = (num_tiles + num_splits - Int32(1)) // num_splits
            split_start = split_idx * tiles_per_split * Int32(_TILE_M)
            split_end = split_start + tiles_per_split * Int32(_TILE_M)
            if split_end > row_len:
                split_end = row_len
            if split_start > split_end:
                split_start = split_end
        else:
            split_start = Int32(0)
            split_end = row_len

        # Load Q[row, 0:num_heads, 0:256] into SW128-swizzled sQ (zero-pad to tile_n).
        q_base = q_ptr.toint() + Int64(row) * q_row_stride * Int64(2)
        sQ_addr = Int32(sQ.data_ptr().toint())
        q_chunks_per_thread = (self.tile_n * 32) // 256
        zero = Int32(0)
        for it in cutlass.range_constexpr(q_chunks_per_thread):
            idx = tid + Int32(it * 256)
            h = idx // Int32(32)
            col_chunk = idx % Int32(32)
            box = col_chunk // Int32(8)
            chunk = col_chunk % Int32(8)
            dst_addr = (
                sQ_addr
                + box * Int32(self.tile_n * 128)
                + h * Int32(128)
                + (chunk ^ (h & Int32(7))) * Int32(16)
            )
            if h < num_heads:
                src = cute.make_tensor(
                    cute.make_ptr(
                        Int32,
                        q_base
                        + (Int64(h) * q_head_stride + Int64(col_chunk * 8)) * Int64(2),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout(4),
                )
                rmem = cute.make_rmem_tensor(4, Int32)
                cute.autovec_copy(src, rmem)
                _st_smem_v4_u32(dst_addr, rmem[0], rmem[1], rmem[2], rmem[3])
            else:
                _st_smem_v4_u32(dst_addr, zero, zero, zero, zero)

        prims.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()

        tbase = tm.load()
        raw_kv_addr = Int32(raw_kv.data_ptr().toint())
        sP_addr = Int32(sP.data_ptr().toint())
        kv_base = kv_ptr.toint()
        slots_row_base = slots_ptr.toint() + Int64(row) * topk_stride * Int64(4)

        desc_q = SmemTile(
            base=sQ,
            elems_per_stage=self.tile_n * _HEAD_DIM,
            leading_byte_offset=0,
            stride_byte_offset=_SWIZZLE_ROWS * 128,
            layout=2,
        ).desc()
        desc_k = SmemTile(
            base=raw_kv,
            elems_per_stage=_KV_STAGE_ELEMS,
            leading_byte_offset=0,
            stride_byte_offset=_SWIZZLE_ROWS * 128,
            layout=2,
        ).desc()
        desc_p = SmemTile(
            base=sP,
            elems_per_stage=_TILE_M * self.tile_n,
            leading_byte_offset=0,
            stride_byte_offset=_SWIZZLE_ROWS * self.p_row_bytes,
            layout=self.p_smem_layout,
        ).desc()

        qk_desc = MmaDesc(
            M=_TILE_M,
            N=self.tile_n,
            K=_HEAD_DIM,
            bpe_a=2,
            bpe_b=2,
            tile_k_hw=16,
            atranspose=False,
            btranspose=False,
            kind=prims.Tcgen05MMAKind.F16,
            idesc=prims.Tcgen05InstrDesc.build(
                c_dtype=Float32,
                a_dtype=BFloat16,
                b_dtype=BFloat16,
                n_dim=self.tile_n,
                m_dim=_TILE_M,
                k_dim=0,
            ),
        )
        pv_desc = MmaDesc(
            M=_TILE_M,
            N=self.tile_n,
            K=_TILE_M,
            bpe_a=2,
            bpe_b=2,
            tile_k_hw=16,
            atranspose=True,
            btranspose=True,
            kind=prims.Tcgen05MMAKind.F16,
            idesc=prims.Tcgen05InstrDesc.build(
                c_dtype=Float32,
                a_dtype=BFloat16,
                b_dtype=BFloat16,
                n_dim=self.tile_n,
                m_dim=_TILE_M,
                a_major=1,
                b_major=1,
                k_dim=0,
            ),
        )

        maxima = cute.make_rmem_tensor(self.cols_per_group, Float32)
        sums = cute.make_rmem_tensor(self.cols_per_group, Float32)
        output = cute.make_rmem_tensor((self.cols_per_group, 2), Float32)
        alpha = cute.make_rmem_tensor(self.cols_per_group, Float32)
        scaled = cute.make_rmem_tensor(self.cols_per_group, Float32)
        probs = cute.make_rmem_tensor(self.cols_per_group, BFloat16)
        maxima.fill(-float("inf"))
        sums.fill(0.0)
        output.fill(0.0)

        # Prefetch first tile's K into stage 0 before entering the overlapped loop.
        kv_slot = Int32(-1)
        sm_slot = Int32(-1)
        if split_start < split_end:
            kv_col0 = split_start + kv_tok
            kv_slot = (
                _ld_gmem_i32(slots_row_base + Int64(kv_col0) * Int64(4))
                if kv_col0 < split_end
                else Int32(-1)
            )
            sm_col0 = split_start + token_lane
            sm_slot = (
                _ld_gmem_i32(slots_row_base + Int64(sm_col0) * Int64(4))
                if sm_col0 < split_end
                else Int32(-1)
            )
            self._load_kv_stage(
                kv_base,
                raw_kv_addr,
                0,
                kv_slot,
                kv_tok,
                kv_half,
                page_size,
                page_stride_bytes,
                row_stride_bytes,
                0,
            )
            if cutlass.const_expr(not self.is_packed_fp8):
                _cp_async_wait()
            prims.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()

        for start in range(split_start, split_end, _TILE_M):
            # 1. Issue QK MMA asynchronously (stage 0) and overlap V load into stage 1.
            if warp == Int32(0):
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                mma_ss(
                    qk_desc,
                    desc_k,
                    desc_q,
                    prims.make_tmem_ptr(tbase, cutlass.Int8),
                    accumulate=False,
                )
                if prims.elect_sync():
                    prims.tcgen05_commit(done, group=prims.CTAGroup.CTA_1)

            self._load_kv_stage(
                kv_base,
                raw_kv_addr,
                _KV_STAGE_ELEMS * 2,
                kv_slot,
                kv_tok,
                kv_half,
                page_size,
                page_stride_bytes,
                row_stride_bytes,
                1,
            )

            # 2. Wait for QK MMA, read scores from TMEM, run online softmax.
            wait(done, Int32(0))
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            for g in cutlass.range_constexpr(self.cols_per_group // 8):
                scores = prims.tcgen05_ld(
                    "32x32b",
                    prims.make_tmem_ptr(
                        tbase + head_group * Int32(self.cols_per_group) + Int32(g * 8),
                        Float32,
                    ),
                    num=8,
                )
                prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
                for h8 in cutlass.range_constexpr(8):
                    h = g * 8 + h8
                    x = (
                        Float32(scores[h8]) * scale_log2
                        if sm_slot >= Int32(0)
                        else Float32(-float("inf"))
                    )
                    scaled[h] = x
                    m = x
                    for bit in cutlass.range_constexpr(5):
                        m = cute.arch.fmax(
                            m, cute.arch.shuffle_sync_bfly(m, offset=1 << bit)
                        )
                    if lane == Int32(0):
                        reductions.store(
                            m, warp * Int32(self.cols_per_group) + Int32(h)
                        )
            cute.arch.sync_threads()

            for h in cutlass.range_constexpr(self.cols_per_group):
                m_new = maxima[h]
                for w in cutlass.range_constexpr(4):
                    m_new = cute.arch.fmax(
                        m_new,
                        reductions.load(
                            (head_group * Int32(4) + Int32(w))
                            * Int32(self.cols_per_group)
                            + Int32(h)
                        ),
                    )
                safe = Float32(0.0) if m_new == Float32(-float("inf")) else m_new
                a = cute.math.exp2(maxima[h] - safe, fastmath=True)
                p = cute.math.exp2(scaled[h] - safe, fastmath=True)
                alpha[h] = a
                probs[h] = BFloat16(p)
                sums[h] = sums[h] * a + p
                maxima[h] = m_new

            # Write BF16 probabilities into swizzled sP (8 BF16 = 16 bytes per chunk).
            for g in cutlass.range_constexpr(self.cols_per_group // 8):
                if cutlass.const_expr(self.tile_n == 16):
                    swz_chunk = head_group ^ ((token_lane >> Int32(2)) & Int32(1))
                    p_byte = token_lane * Int32(32) + swz_chunk * Int32(16)
                else:
                    raw_chunk = head_group * Int32(2) + Int32(g)
                    swz_chunk = raw_chunk ^ ((token_lane >> Int32(1)) & Int32(3))
                    p_byte = token_lane * Int32(64) + swz_chunk * Int32(16)
                dst_p = cute.make_tensor(
                    cute.make_ptr(
                        BFloat16,
                        sP_addr + p_byte,
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    ),
                    cute.make_layout(8),
                )
                sub_p = cute.make_rmem_tensor(8, BFloat16)
                for h8 in cutlass.range_constexpr(8):
                    sub_p[h8] = probs[g * 8 + h8]
                cute.autovec_copy(sub_p, dst_p)

            if cutlass.const_expr(not self.is_packed_fp8):
                _cp_async_wait()
            prims.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()

            # 3. Issue PV0/PV1 on stage 1 and overlap next tile's K load into stage 0.
            if warp == Int32(0):
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                for block in cutlass.range_constexpr(2):
                    desc_v = SmemTile(
                        base=raw_kv.subview(
                            _KV_STAGE_ELEMS + block * (2 * _TILE_M * _SW128_BOX_ELEMS)
                        ),
                        elems_per_stage=_KV_STAGE_ELEMS,
                        leading_byte_offset=_SW128_BOX_BYTES,
                        stride_byte_offset=_SWIZZLE_ROWS * 128,
                        layout=2,
                    ).desc()
                    mma_ss(
                        pv_desc,
                        desc_v,
                        desc_p,
                        prims.make_tmem_ptr(
                            tbase + Int32(self.tile_n + block * self.tile_n),
                            cutlass.Int8,
                        ),
                        accumulate=False,
                    )
                if prims.elect_sync():
                    prims.tcgen05_commit(done, group=prims.CTAGroup.CTA_1)

            next_start = start + Int32(_TILE_M)
            next_kv_slot = Int32(-1)
            next_sm_slot = Int32(-1)
            if next_start < split_end:
                next_kv_col = next_start + kv_tok
                next_kv_slot = (
                    _ld_gmem_i32(slots_row_base + Int64(next_kv_col) * Int64(4))
                    if next_kv_col < split_end
                    else Int32(-1)
                )
                next_sm_col = next_start + token_lane
                next_sm_slot = (
                    _ld_gmem_i32(slots_row_base + Int64(next_sm_col) * Int64(4))
                    if next_sm_col < split_end
                    else Int32(-1)
                )
                self._load_kv_stage(
                    kv_base,
                    raw_kv_addr,
                    0,
                    next_kv_slot,
                    kv_tok,
                    kv_half,
                    page_size,
                    page_stride_bytes,
                    row_stride_bytes,
                    0,
                )

            wait(done, Int32(1))
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            for block in cutlass.range_constexpr(2):
                for g in cutlass.range_constexpr(self.cols_per_group // 8):
                    partial = prims.tcgen05_ld(
                        "32x32b",
                        prims.make_tmem_ptr(
                            tbase
                            + Int32(self.tile_n + block * self.tile_n)
                            + head_group * Int32(self.cols_per_group)
                            + Int32(g * 8),
                            Float32,
                        ),
                        num=8,
                    )
                    prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
                    for h8 in cutlass.range_constexpr(8):
                        h = g * 8 + h8
                        output[h, block] = output[h, block] * alpha[h] + Float32(
                            partial[h8]
                        )

            if cutlass.const_expr(not self.is_packed_fp8):
                _cp_async_wait()
            prims.fence_proxy("async.shared", space="cta")
            prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
            cute.arch.sync_threads()
            kv_slot = next_kv_slot
            sm_slot = next_sm_slot

        # Final denominator reduction across the 4 warps of each head_group.
        for h in cutlass.range_constexpr(self.cols_per_group):
            total = sums[h]
            for bit in cutlass.range_constexpr(5):
                total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << bit)
            if lane == Int32(0):
                reductions.store(total, warp * Int32(self.cols_per_group) + Int32(h))
        cute.arch.sync_threads()

        out_base = out_ptr.toint()
        lse_base = lse_ptr.toint()
        for h in cutlass.range_constexpr(self.cols_per_group):
            head = head_group * Int32(self.cols_per_group) + Int32(h)
            if head < num_heads:
                total = Float32(0.0)
                for w in cutlass.range_constexpr(4):
                    total = total + reductions.load(
                        (head_group * Int32(4) + Int32(w)) * Int32(self.cols_per_group)
                        + Int32(h)
                    )
                inv_sum = Float32(1.0) / total if total > Float32(0.0) else Float32(0.0)
                row_head = Int64(row) * Int64(num_heads) + Int64(head)
                if cutlass.const_expr(self.is_split):
                    # Layout matches _dsa_merge_splits_kernel:
                    # partial_out [tokens * num_heads, num_splits, 256] FP32
                    # partial_lse [tokens * num_heads, num_splits] base-2 FP32
                    split_row = row_head * Int64(num_splits) + Int64(split_idx)
                    base_p = out_base + split_row * Int64(_HEAD_DIM * 4)
                    _st_gmem_f32(
                        base_p + Int64(token_lane) * Int64(4), output[h, 0] * inv_sum
                    )
                    _st_gmem_f32(
                        base_p + Int64(128 + token_lane) * Int64(4),
                        output[h, 1] * inv_sum,
                    )
                    if token_lane == Int32(0):
                        lse_log2 = (
                            maxima[h] + cute.math.log2(total, fastmath=True)
                            if total > Float32(0.0)
                            else Float32(-float("inf"))
                        )
                        _st_gmem_f32(lse_base + split_row * Int64(4), lse_log2)
                else:
                    base_o = out_base + row_head * Int64(_HEAD_DIM * 2)
                    _st_gmem_bf16_from_f32(
                        base_o + Int64(token_lane) * Int64(2), output[h, 0] * inv_sum
                    )
                    _st_gmem_bf16_from_f32(
                        base_o + Int64(128 + token_lane) * Int64(2),
                        output[h, 1] * inv_sum,
                    )
                    if cutlass.const_expr(self.return_lse):
                        if token_lane == Int32(0):
                            lse_nat = (
                                (maxima[h] + cute.math.log2(total, fastmath=True))
                                * Float32(_LN2)
                                if total > Float32(0.0)
                                else Float32(-float("inf"))
                            )
                            _st_gmem_f32(lse_base + row_head * Int64(4), lse_nat)

        cute.arch.sync_threads()
        if warp == Int32(0):
            prims.tcgen05_dealloc(
                prims.make_tmem_ptr(tbase, cutlass.Int8),
                Int32(self.tmem_cols),
                group=prims.CTAGroup.CTA_1,
            )

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


_COMPILED_KERNELS: dict[tuple[int, int, bool, bool, bool, bool], object] = {}


def _choose_num_splits(tokens: int, topk: int) -> int:
    """Choose power-of-two split-KV count to keep SM100/SM103 saturated on decode."""
    max_tiles = max(1, (topk + _TILE_M - 1) // _TILE_M)
    sm_count = current_platform().sm_count
    if tokens >= sm_count or max_tiles <= 1:
        return 1
    target = max(1, sm_count // max(tokens, 1))
    splits = 1
    while splits * 2 <= min(target, max_tiles, 16):
        splits *= 2
    return splits


def _kv_byte_layout(
    kv_cache: torch.Tensor, *, is_packed_fp8: bool
) -> tuple[torch.Tensor, int, int, int]:
    """Return ``(view, page_size, page_stride_bytes, row_stride_bytes)`` without copying."""
    elem_bytes = 1 if is_packed_fp8 else kv_cache.element_size()
    if kv_cache.ndim == 4:
        view = kv_cache.squeeze(1) if kv_cache.shape[1] == 1 else kv_cache.squeeze(2)
    elif kv_cache.ndim == 3 and kv_cache.shape[1] == 1:
        view = kv_cache.squeeze(1)
    else:
        view = kv_cache
    if view.ndim == 3:
        # [pages, page_size, row]
        return (
            view,
            int(view.shape[1]),
            int(view.stride(0)) * elem_bytes,
            int(view.stride(1)) * elem_bytes,
        )
    stride_bytes = int(view.stride(0)) * elem_bytes
    return view, 1, stride_bytes, stride_bytes


def launch_cute_dsl_sparse_mqa(
    q: torch.Tensor,
    kv_cache: torch.Tensor | None,
    sparse_kv_cache: torch.Tensor | None,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor | None,
    *,
    softmax_scale: float,
    k_scale: float,
    return_lse: bool,
    out: torch.Tensor | None,
    enable_pdl: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Launch the SM100/SM103 CuTe DSL Sparse-MQA kernel (skipping the zero half)."""
    is_packed_fp8 = sparse_kv_cache is not None
    kv = sparse_kv_cache if is_packed_fp8 else kv_cache
    if kv is None:
        raise ValueError("sparse MQA requires either sparse_kv_cache or kv_cache")
    # The loaders read 528-byte packed FP8 rows or 512-channel BF16 [K | V] rows.
    if (
        (kv.dtype, kv.shape[-1]) != (torch.uint8, _PACKED_ROW_BYTES)
        if is_packed_fp8
        else (kv.dtype, kv.shape[-1]) != (torch.bfloat16, 2 * _HEAD_DIM)
    ):
        raise ValueError(
            "CuTe DSL sparse MQA requires uint8 rows of "
            f"{_PACKED_ROW_BYTES} bytes in sparse_kv_cache or bfloat16 rows of "
            f"{2 * _HEAD_DIM} channels in kv_cache, got {kv.dtype} rows of "
            f"{kv.shape[-1]}"
        )

    if q.ndim == 4:
        q_3d = q.reshape(-1, q.shape[2], q.shape[3])
    elif q.ndim == 3:
        q_3d = q
    else:
        raise ValueError(f"Expected 3D or 4D q, got shape {tuple(q.shape)}")

    # The kernels read q and write the result through raw BF16 pointers; an
    # override bypasses signature matching, so the dtype is checked here.
    if q_3d.dtype != torch.bfloat16:
        raise ValueError(f"CuTe DSL sparse MQA requires bfloat16 q, got {q_3d.dtype}")
    tokens, num_heads, head_dim = q_3d.shape
    if head_dim != _HEAD_DIM:
        raise ValueError(f"CuTe DSL sparse MQA requires head_dim=256, got {head_dim}")
    if not 0 < num_heads <= 32:
        raise ValueError(f"CuTe DSL sparse MQA supports 1..32 heads, got {num_heads}")
    # The K-chunk loads are 16-byte vectors: the base and the row and head
    # strides must all be 16-byte (8-element) aligned.
    if (
        q_3d.stride(-1) != 1
        or q_3d.data_ptr() % 16 != 0
        or q_3d.stride(0) % 8 != 0
        or q_3d.stride(1) % 8 != 0
    ):
        # contiguous() keeps an already contiguous view at an offset base.
        q_3d = q_3d.clone(memory_format=torch.contiguous_format)

    topk = int(topk_slots.shape[-1])
    if topk_slots.ndim != 2 or topk_slots.shape[0] != tokens:
        topk_slots = topk_slots.reshape(tokens, topk)
    if topk_slots.dtype != torch.int32 or topk_slots.stride(-1) != 1:
        topk_slots = topk_slots.to(torch.int32).contiguous()

    if topk_lens is None:
        topk_lens = torch.full((tokens,), topk, dtype=torch.int32, device=q.device)
    elif topk_lens.dtype != torch.int32 or not topk_lens.is_contiguous():
        topk_lens = topk_lens.to(torch.int32).contiguous()

    if out is not None and (
        not out.is_contiguous()
        or out.dtype != q.dtype
        or out.device != q.device
        or out.data_ptr() % 16 != 0
    ):
        # The kernels store 16-byte BF16 vectors through raw dense
        # [tokens, heads, 256] addresses.
        raise ValueError(
            "CuTe DSL sparse MQA requires a contiguous, 16-byte aligned out of "
            f"q's dtype and device, got {out.dtype} on {out.device}"
        )
    result = (
        torch.empty((tokens, num_heads, _HEAD_DIM), dtype=q.dtype, device=q.device)
        if out is None
        else out.view(tokens, num_heads, _HEAD_DIM)
    )
    lse_out = (
        torch.empty((tokens, num_heads), dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )
    if tokens == 0:
        # Token-major [tokens, heads, 256], as the Triton cores return.
        final = result if out is None else out
        return (final, lse_out) if return_lse else final

    kv_view, page_size, page_stride_bytes, row_stride_bytes = _kv_byte_layout(
        kv, is_packed_fp8=is_packed_fp8
    )
    # _load_kv_stage reads 16-byte vectors of consecutive channels from every
    # row of every page.
    if (
        kv_view.stride(-1) != 1
        or kv_view.data_ptr() % 16 != 0
        or page_stride_bytes % 16 != 0
        or row_stride_bytes % 16 != 0
    ):
        raise ValueError(
            "CuTe DSL sparse MQA requires a KV cache with unit channel stride and "
            "a 16-byte aligned base and page and row strides, got channel stride "
            f"{kv_view.stride(-1)}, base offset {kv_view.data_ptr() % 16}, "
            f"page stride {page_stride_bytes} B and row stride {row_stride_bytes} B"
        )
    tile_n = 16 if num_heads <= 16 else 32
    num_splits = _choose_num_splits(tokens, topk)
    is_split = num_splits > 1
    scale_log2 = float(softmax_scale) * float(k_scale) * _LOG2_E

    if is_split:
        partial_out = torch.empty(
            (tokens * num_heads, num_splits, _HEAD_DIM),
            dtype=torch.float32,
            device=q.device,
        )
        partial_lse = torch.empty(
            (tokens * num_heads, num_splits),
            dtype=torch.float32,
            device=q.device,
        )
        out_addr = partial_out.data_ptr()
        lse_addr = partial_lse.data_ptr()
        out_elem_dtype = Float32
    else:
        partial_out = None
        partial_lse = None
        out_addr = result.data_ptr()
        lse_addr = lse_out.data_ptr() if lse_out is not None else out_addr
        out_elem_dtype = BFloat16

    gmem = cute.AddressSpace.gmem
    args = (
        cute.runtime.make_ptr(BFloat16, q_3d.data_ptr(), gmem, assumed_align=16),
        cute.runtime.make_ptr(
            Uint8 if is_packed_fp8 else BFloat16,
            kv_view.data_ptr(),
            gmem,
            assumed_align=16,
        ),
        cute.runtime.make_ptr(Int32, topk_slots.data_ptr(), gmem, assumed_align=4),
        cute.runtime.make_ptr(Int32, topk_lens.data_ptr(), gmem, assumed_align=4),
        cute.runtime.make_ptr(out_elem_dtype, out_addr, gmem, assumed_align=16),
        cute.runtime.make_ptr(Float32, lse_addr, gmem, assumed_align=4),
        Int32(tokens),
        Int32(num_heads),
        Int32(topk),
        Int32(num_splits),
        Int64(q_3d.stride(0)),
        Int64(q_3d.stride(1)),
        Int64(topk_slots.stride(0)),
        Int64(page_size),
        Int64(page_stride_bytes),
        Int64(row_stride_bytes),
        Float32(scale_log2),
        CUstream(torch.cuda.current_stream(q.device).cuda_stream),
    )
    key = (q.device.index, tile_n, is_packed_fp8, return_lse, is_split, enable_pdl)
    with torch.cuda.device(q.device):
        compiled = _COMPILED_KERNELS.get(key)
        if compiled is None:
            compiled = cute.compile(
                _SparseMqaBlackwell(
                    tile_n=tile_n,
                    is_packed_fp8=is_packed_fp8,
                    return_lse=return_lse,
                    is_split=is_split,
                    enable_pdl=enable_pdl,
                ),
                *args,
            )
            _COMPILED_KERNELS[key] = compiled
        compiled(*args)

    if is_split:
        assert partial_out is not None and partial_lse is not None
        _dsa_merge_splits_kernel[(tokens * num_heads, 1)](
            partial_out,
            partial_lse,
            result,
            lse_out if lse_out is not None else partial_lse,
            RETURN_LSE=return_lse,
            kv_lora_rank=_HEAD_DIM,
            NUM_SPLITS=num_splits,
            BLOCK_D=_HEAD_DIM,
            ENABLE_PDL=enable_pdl,
            num_warps=4,
            **({"launch_pdl": True} if enable_pdl else {}),
        )

    final = result if out is None else out
    return (final, lse_out) if return_lse else final
