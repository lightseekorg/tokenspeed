# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from NVIDIA/TensorRT-LLM a06f7f7d86547238a5f2c5da627146d6034a0f66
# tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/fp4_paged_mqa_logits.py
# TokenSpeed uses its own schedule, packed BF16 reduction, query tiling
# on grid Y, and asynchronous completion checks. Shared-memory helpers
# adapted from FlashInfer (Apache-2.0).
# Copyright (c) 2025 by FlashInfer team.

"""Paged MXFP4 scoring with up to two MMA passes per KV tile."""

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import (
    BFloat16,
    Float4E2M1FN,
    Float8E8M0FNU,
    Float32,
    Int32,
    Int64,
    cute,
    pipeline,
)
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.arch import get_max_tmem_alloc_cols
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import BaseDSL, dsl_user_op
from cutlass.experimental.primitives import barrier_cta_sync, tcgen05_fence
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from tokenspeed_kernel.thirdparty.cute_dsl.paged_mqa_logits.fp8_paged_mqa_logits import (
    add_bf16x2,
    cvt_rn_relu_bf16x2_f32,
    fadd2_relu2x_f32,
    fma_bf16x2,
    pack_bf16x2,
    query_tile_shape,
    unpack_bf16x2,
)

COMPUTE_BLOCK_KV = 128
_MAX_MMA_COLUMNS = 224
_RND_RN = "rn"
# Cached weights per query row. Leave room for the 128 FP32 accumulators
# of a paired TMEM load. The six-row tile spills with 24 cached weights.
_BF16_W_IN_REG_H64 = {3: 52, 4: 40, 5: 32, 6: 20}
_FP32_W_IN_REG_H32 = {1: 32, 2: 32, 3: 32, 4: 32, 5: 20, 6: 20, 7: 16, 8: 16}


@dsl_user_op
def ld_shared_b32(smem_ptr, *, loc=None, ip=None) -> Int32:
    # `_Pointer.toint()` returns Int32 (SMEM addr fits in 32 bits).
    smem_addr = smem_ptr.toint(loc=loc, ip=ip)
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [smem_addr.ir_value(loc=loc, ip=ip)],
            "ld.shared.b32 $0, [$1];",
            "=r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_shared_b32(smem_ptr, val: Int32, *, loc=None, ip=None) -> None:
    smem_addr = smem_ptr.toint(loc=loc, ip=ip)
    llvm.inline_asm(
        None,
        [smem_addr.ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.b32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _utccp_required_smem_warp_transpose(
    smem_ptr, vector_store: cutlass.Constexpr
) -> None:
    lane_idx = cute.arch.lane_idx()
    values = cute.make_rmem_tensor((4,), Int32)
    # Scalar stores permute the four words to avoid bank conflicts. A
    # 16-byte store per lane already covers contiguous banks in each sector.
    shift = 0 if cutlass.const_expr(vector_store) else lane_idx >> 3
    for i in cutlass.range_constexpr(4):
        offset = (i ^ shift) * 32 + lane_idx
        values[i] = ld_shared_b32(smem_ptr + offset)
    cute.arch.sync_warp(-1)
    if cutlass.const_expr(vector_store):
        dst = cute.make_tensor(smem_ptr + 4 * lane_idx, cute.make_layout(4))
        dst.store(values.load())
    else:
        for i in cutlass.range_constexpr(4):
            offset = lane_idx * 4 + (i ^ shift)
            st_shared_b32(smem_ptr + offset, values[i])


def _max_num_w_in_reg_k31(next_n: int, num_heads: int) -> int:
    if num_heads == 32 and next_n in _FP32_W_IN_REG_H32:
        return min(_FP32_W_IN_REG_H32[next_n], num_heads)
    return min(
        {1: 64, 2: 64, 3: 56, 4: 40, 5: 20, 6: 20, 7: 16, 8: 16}.get(next_n, 16),
        num_heads,
    )


def fp4_mma_width(next_n: int, num_heads: int) -> int:
    """Query-head columns per MMA. Both subpasses share the same KV tile."""
    n = next_n * num_heads
    if n <= _MAX_MMA_COLUMNS:
        return n
    width = ((next_n + 1) // 2) * num_heads
    if width > _MAX_MMA_COLUMNS or width % 8:
        raise ValueError(
            f"Cannot split {next_n} queries with {num_heads} heads into two MMA passes"
        )
    return width


@cute.jit
def _store_last_row(logits, offset, value, valid):
    if valid:
        logits[offset] = value


class K31FP4MQALogitsKernel:
    """MXFP4 paged MQA logits for Blackwell and up to eight queries per atom."""

    def __init__(
        self,
        *,
        block_kv: int,
        phys_block_kv: int,
        num_heads: int,
        head_dim: int,
        next_n: int,
        num_next_n_atoms: int,
        num_sms: int,
        pdl: bool,
        logits_dtype,
    ):
        assert block_kv == COMPUTE_BLOCK_KV
        assert head_dim == 128
        assert num_heads % 4 == 0
        assert block_kv % phys_block_kv == 0 and block_kv // phys_block_kv <= 4
        assert 1 <= next_n <= 8

        self.block_kv = block_kv
        self.phys_block_kv = phys_block_kv
        self.num_blocks_per_mma = block_kv // phys_block_kv
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.next_n = next_n
        # Each pass consumes whole heads and leaves TMEM for the block scales.
        # Two passes share a KV read. Only wider windows need another CTA.
        rows_per_pass = _MAX_MMA_COLUMNS // num_heads
        self.query_tiles, self.tile_rows = query_tile_shape(next_n, 2 * rows_per_pass)
        self.last_tile_rows = next_n - (self.query_tiles - 1) * self.tile_rows
        self.N_sub = fp4_mma_width(self.tile_rows, num_heads)
        self.sub_next_n = self.N_sub // num_heads
        self.n_passes = 1 if self.tile_rows == self.sub_next_n else 2
        # The second pass of a five-row window is padded only in shared memory.
        self.N = self.N_sub * self.n_passes
        # A TMA box holds at most 256 weights or scale words. Use one box
        # per pass when both passes together exceed that limit.
        self.meta_width = self.N_sub if self.N > 256 else self.N
        assert self.N_sub % 8 == 0

        self.num_sms = num_sms
        self.pdl = bool(pdl)
        self.num_next_n_atoms = num_next_n_atoms
        assert logits_dtype in (BFloat16, Float32)
        self.epi_dtype = logits_dtype
        self.output_dtype = logits_dtype
        self.acc_dtype = cutlass.Float32
        self.epi_bytes = logits_dtype.width // 8
        w_stage_bytes = self.N * self.epi_bytes
        self.w_stage_stride = ((w_stage_bytes + 127) // 128 * 128) // self.epi_bytes

        # Tune KV scale stores separately from the final two-row TMEM load.
        if num_heads == 32 and self.n_passes == 1:
            self.vectorize_kv_scale_stores = self.tile_rows >= (
                2 if logits_dtype == BFloat16 else 6
            )
            self.paired_tmem_load = self.tile_rows >= (
                2 if logits_dtype == BFloat16 else 6
            )
        else:
            h64_bf16 = num_heads == 64 and logits_dtype == BFloat16
            self.vectorize_kv_scale_stores = h64_bf16 and self.tile_rows >= 3
            self.paired_tmem_load = h64_bf16 and self.tile_rows >= 3
        self.single_query_bf16 = (
            num_heads == 64 and next_n == 1 and logits_dtype == BFloat16
        )
        self.num_groups = 2
        self.num_math_threads = 256
        self.num_specialized_threads = 128
        # Share the CTA register budget between one specialized and two
        # math warp groups. Two-pass FP32 needs extra registers for TMA.
        if self.N > 256 and logits_dtype == Float32:
            self.specialized_regs, self.math_regs = 72, 216
        elif logits_dtype == BFloat16 and (
            num_heads == 64 or self.n_passes == 2 or self.paired_tmem_load
        ):
            self.specialized_regs, self.math_regs = 56, 224
        else:
            self.specialized_regs, self.math_regs = 24, 240
        self.threads_per_cta = 384
        self.num_q_stages = 3
        self.num_umma_stages = 1
        # Transpose KV scales before waiting for the accumulator. Five KV
        # stages hide the loads without a periodic barrier between issuers.
        self.num_kv_stages = 5

        self.sf_dtype = Float8E8M0FNU
        self.sf_vec_size = 32
        self.umma_inst_k = 64
        self.cta_group = tcgen05.CtaGroup.ONE
        self.cluster_shape_mn = (1, 1)
        self.mma_tiler_mn = (block_kv, self.N_sub)

    def _num_kv(self, q_idx, context_lens):
        # Split atoms index the same page table, with different causal ends.
        atoms = self.num_next_n_atoms
        end = context_lens[q_idx // atoms] - (atoms - 1 - q_idx % atoms) * self.next_n
        return (end + self.block_kv - 1) // self.block_kv

    @cute.jit
    def _next_query(self, q_idx, end_q_idx, end_kv_idx, batch_size, context_lens):
        # Follow the schedule across empty requests, including a CTA ending
        # exactly at an empty row. Q prefetch must skip the same rows.
        q = q_idx + 1
        count = Int32(0)
        if q < batch_size:
            count = self._num_kv(q, context_lens)
        while (count == 0) & (q < batch_size) & ((q != end_q_idx) | (end_kv_idx != 0)):
            q = q + 1
            if q < batch_size:
                count = self._num_kv(q, context_lens)
        return q, count

    def _setup_mma(self, a_dtype, b_dtype, a_major, b_major):
        self.a_dtype = a_dtype
        self.b_dtype = b_dtype
        self.a_major_mode = a_major
        self.b_major_mode = b_major

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            a_dtype,
            b_dtype,
            a_major,
            b_major,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_tiler_mn,
        )
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = self.head_dim // mma_inst_shape_k
        full_k = mma_inst_shape_k * mma_inst_tile_k
        self.mma_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], full_k)
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )
        self.epi_tile = self.cta_tile_shape_mnk[:2]

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, a_dtype, self.num_kv_stages
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, b_dtype, self.num_q_stages
        )

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        self.num_tmem_alloc_cols = tcgen05.find_tmem_tensor_col_offset(tCtAcc_fake)

        sfa_chunk_smem_for_inference = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, 1
        )
        sfb_chunk_smem_for_inference = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, 1
        )
        _tmem_sfa_rank3 = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            cute.slice_(sfa_chunk_smem_for_inference, (None, None, None, 0)),
        )
        _tmem_sfb_rank3 = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            cute.slice_(sfb_chunk_smem_for_inference, (None, None, None, 0)),
        )
        self.tmem_sfa_layout = cute.append(
            _tmem_sfa_rank3, cute.make_layout(1, stride=0)
        )
        self.tmem_sfb_layout = cute.append(
            _tmem_sfb_rank3, cute.make_layout(1, stride=0)
        )

        _sf_kmode_size = cute.size(_tmem_sfa_rank3, mode=[2])
        _mma_inst_tile_k_for_sf = self.head_dim // self.umma_inst_k
        assert _sf_kmode_size % _mma_inst_tile_k_for_sf == 0
        self.sf_k_step = _sf_kmode_size // _mma_inst_tile_k_for_sf

        sf_atom_mn = 32
        self.N_sub_padded = ((self.N_sub + 127) // 128) * 128
        self.num_sfa_tmem_cols = (
            self.cta_tile_shape_mnk[0] // sf_atom_mn
        ) * mma_inst_tile_k
        self.num_sfb_tmem_cols = (self.N_sub_padded // sf_atom_mn) * mma_inst_tile_k

        raw_total = (
            self.num_tmem_alloc_cols * self.num_groups * self.num_umma_stages
            + self.num_sfa_tmem_cols * self.num_groups
            + self.num_sfb_tmem_cols * self.n_passes
        )
        arch = BaseDSL._get_dsl().get_arch_enum()
        self.arch_str = f"sm_{arch.major}{arch.minor}"
        max_tmem_cols = get_max_tmem_alloc_cols(self.arch_str)
        if raw_total <= 512:
            self.num_tmem_alloc_cols_total = max(
                1 << math.ceil(math.log2(raw_total)), 32
            )
        else:
            self.num_tmem_alloc_cols_total = ((raw_total + 31) // 32) * 32
        assert self.num_tmem_alloc_cols_total <= max_tmem_cols

        # Put padding before both accumulators. This keeps scale address
        # preparation off the first MMA's critical path on Blackwell.
        self.tmem_padding_cols = self.num_tmem_alloc_cols_total - raw_total
        self.sfa_chunk_smem_layout = sfa_chunk_smem_for_inference
        self.sfb_chunk_smem_layout = sfb_chunk_smem_for_inference
        self.copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(self.cta_group), self.sf_dtype
        )
        return tiled_mma

    def _cache_weights(self, sW, q_stage, cache, count):
        for t in range(self.tile_rows):
            if self.epi_dtype == BFloat16:
                for h in range(0, count, 2):
                    w = t * self.num_heads + h
                    cache[(t * count + h) // 2] = pack_bf16x2(
                        sW[w, q_stage], sW[w + 1, q_stage]
                    )
            else:
                for h in range(count):
                    cache[t * count + h] = sW[t * self.num_heads + h, q_stage]

    def _epi_subpass(
        self,
        pass_idx: int,
        tTR,
        tiled_copy_ref,
        tTR_rAcc,
        w_cache,
        sW,
        q_stage_local,
        NUM_W_IN_REG: int,
        umma_pipeline,
        umma_cons_state,
        result_arr,
        kv_pos,
        logits_stride0,
        mLogits_row,
    ):
        num_heads = self.num_heads
        t_base = pass_idx * self.sub_next_n
        sub_n = min(self.sub_next_n, self.tile_rows - t_base)
        sw_col = sW[(None, q_stage_local)]

        # Release the accumulator as soon as the last row or pair is in registers.
        last_load = sub_n - (2 if self.paired_tmem_load else 1)
        if self.paired_tmem_load:
            pair_cols = 2 * num_heads
            pair = cute.make_rmem_tensor((pair_cols,), self.acc_dtype)
            pair_copy = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(pair_cols)), self.acc_dtype
            )
        for t in range(sub_n):
            t_global = t_base + t
            if t <= last_load:
                src = tTR[(None, None, None, 0, t)]
                if self.paired_tmem_load and t == last_load:
                    wide = cute.make_tensor(src.iterator, cute.make_layout(pair_cols))
                    cute.copy(pair_copy, wide, pair)
                else:
                    cute.copy(tiled_copy_ref, src, tTR_rAcc)
                cute.arch.fence_view_async_tmem_load()
                if t == last_load:
                    tcgen05_fence("before_thread_sync")
                    umma_pipeline.consumer_release(umma_cons_state)
            if self.paired_tmem_load and t >= last_load:
                rows = cute.flat_divide(pair, (num_heads,))
                acc_vec = rows[None, t - last_load].load()
            else:
                acc_vec = tTR_rAcc.load()
            if self.epi_dtype == BFloat16:
                ps0 = pack_bf16x2(BFloat16(0.0), BFloat16(0.0))
                ps1 = ps0
                for h in range(0, num_heads, 4):
                    a01 = cvt_rn_relu_bf16x2_f32(acc_vec[h], acc_vec[h + 1])
                    a23 = cvt_rn_relu_bf16x2_f32(acc_vec[h + 2], acc_vec[h + 3])
                    if h < NUM_W_IN_REG:
                        r = (t_global * NUM_W_IN_REG + h) // 2
                        w01, w23 = w_cache[r], w_cache[r + 1]
                    else:
                        r = t_global * num_heads + h
                        w01 = ld_shared_b32(sw_col.iterator + r)
                        w23 = ld_shared_b32(sw_col.iterator + (r + 2))
                    ps0 = fma_bf16x2(a01, w01, ps0)
                    ps1 = fma_bf16x2(a23, w23, ps1)
                lo, hi = unpack_bf16x2(add_bf16x2(ps0, ps1))
                result_arr[t] = lo + hi
            else:
                # Match DeepGEMM's packed ReLU and head reduction order, including
                # the final factor of 1/2 for x + abs(x).
                s0x, s0y = Float32(0.0), Float32(0.0)
                s1x, s1y = Float32(0.0), Float32(0.0)
                for h in range(0, num_heads, 4):
                    a01 = fadd2_relu2x_f32(acc_vec[h], acc_vec[h + 1])
                    a23 = fadd2_relu2x_f32(acc_vec[h + 2], acc_vec[h + 3])
                    if h < NUM_W_IN_REG:
                        r = t_global * NUM_W_IN_REG + h
                        w = w_cache
                    else:
                        r = t_global * num_heads + h
                        w = sw_col
                    s0x, s0y = cute.arch.fma_packed_f32x2(
                        a01, (w[r], w[r + 1]), (s0x, s0y), rnd=_RND_RN
                    )
                    s1x, s1y = cute.arch.fma_packed_f32x2(
                        a23, (w[r + 2], w[r + 3]), (s1x, s1y), rnd=_RND_RN
                    )
                result_arr[t] = ((s0x + s1x) + (s0y + s1y)) * Float32(0.5)

        for t in range(sub_n):
            row = t_base + t
            offset = row * logits_stride0 + kv_pos
            if row >= self.last_tile_rows:
                # TMA zero-pads the last query of an odd split. Its output
                # would overwrite the first query of the next request.
                valid = cute.arch.block_idx()[1] < self.query_tiles - 1
                _store_last_row(mLogits_row, offset, result_arr[t], valid)
            else:
                mLogits_row[offset] = result_arr[t]

    @cute.jit
    def __call__(
        self,
        kv_fused: cute.Tensor,
        b: cute.Tensor,
        sf_q: cute.Tensor,
        weights: cute.Tensor,
        logits: cute.Tensor,
        block_table: cute.Tensor,
        context_lens: cute.Tensor,
        schedule_meta: cute.Tensor,
        num_phys_blocks: Int32,
        batch_size: Int32,
        stream: cuda.CUstream,
    ):
        phys_block_kv = self.phys_block_kv
        half_head_dim = self.head_dim // 2
        scale_offset_bytes = phys_block_kv * half_head_dim

        kv_fp4 = cute.recast_tensor(kv_fused, Float4E2M1FN)
        b_fp4 = cute.recast_tensor(b, Float4E2M1FN)
        kv_block_stride_bytes = kv_fused.layout.stride[0]

        kv_layout = cute.make_layout(
            (phys_block_kv, self.head_dim, num_phys_blocks),
            stride=(self.head_dim, 1, kv_block_stride_bytes * 2),
        )
        a = cute.make_tensor(kv_fp4.iterator, kv_layout)

        sf_kv_uint8_layout = cute.make_layout(
            (phys_block_kv * 4, num_phys_blocks),
            stride=(1, kv_block_stride_bytes),
        )
        sf_kv_uint8 = cute.make_tensor(
            kv_fused.iterator + scale_offset_bytes, sf_kv_uint8_layout
        )
        sf_kv = cute.recast_tensor(sf_kv_uint8, Int32)

        a_dtype = a.element_type
        b_dtype = b_fp4.element_type
        a_major = cutlass.tensor_utils.LayoutEnum.from_tensor(a).mma_major_mode()
        b_major = cutlass.tensor_utils.LayoutEnum.ROW_MAJOR.mma_major_mode()

        tiled_mma = self._setup_mma(a_dtype, b_dtype, a_major, b_major)
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp()
        self.a_tma_view_layout = sm100_utils.make_smem_layout(
            cute.nvgpu.OperandMajorMode.K,
            (self.block_kv, self.head_dim),
            a_dtype,
            self.num_kv_stages,
        )
        self.a_tma_view_layout = cute.tiled_divide(
            self.a_tma_view_layout, (self.phys_block_kv, self.head_dim)
        )
        self.a_tma_view_layout = cute.select(self.a_tma_view_layout, mode=[0, 1, 3])
        tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
            tma_load_op,
            a,
            self.a_tma_view_layout[0],
            (self.phys_block_kv, self.head_dim),
        )

        b_op = sm100_utils.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b_fp4,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )

        self.w_smem_layout_staged = cute.make_layout(
            (self.N, self.num_q_stages),
            stride=(1, self.w_stage_stride),
        )
        w_smem_per_stage = cute.make_layout((self.meta_width,))
        tma_atom_w, tma_tensor_w = cpasync.make_tiled_tma_atom(
            tma_load_op,
            weights,
            w_smem_per_stage,
            (self.meta_width,),
        )

        self.sf_kv_smem_layout_staged = cute.make_layout(
            (self.block_kv, self.num_kv_stages)
        )
        sf_kv_smem_per_subblock = cute.make_layout((phys_block_kv,))
        tma_atom_sf_kv, tma_tensor_sf_kv = cpasync.make_tiled_tma_atom(
            tma_load_op,
            sf_kv,
            sf_kv_smem_per_subblock,
            (phys_block_kv,),
        )

        N_padded = self.N_sub_padded * self.n_passes
        self.N_padded = N_padded
        sf_q_stage_bytes = N_padded * 4
        sf_q_stage_stride_int32 = ((sf_q_stage_bytes + 127) // 128 * 128) // 4
        self.sf_q_smem_layout_staged = cute.make_layout(
            (N_padded, self.num_q_stages),
            stride=(1, sf_q_stage_stride_int32),
        )
        # Each MMA pass starts on a complete 128-word transpose tile.
        self.sf_q_tma_smem_layout_staged = cute.make_layout(
            (self.meta_width, self.N // self.meta_width, self.num_q_stages),
            stride=(1, self.N_sub_padded, sf_q_stage_stride_int32),
        )
        sf_q_tma_smem_per_stage = cute.select(
            self.sf_q_tma_smem_layout_staged, mode=[0]
        )
        tma_atom_sf_q, tma_tensor_sf_q = cpasync.make_tiled_tma_atom(
            tma_load_op,
            sf_q,
            sf_q_tma_smem_per_stage,
            (self.meta_width,),
        )

        b_copy_size = cute.size_in_bytes(b_dtype, b_smem_layout)
        w_copy_size = self.N * self.epi_bytes
        kv_tma_bytes_per_subblock = phys_block_kv * half_head_dim
        sf_kv_tma_bytes_per_subblock = phys_block_kv * 4
        self.num_kv_sf_tma_bytes = self.num_blocks_per_mma * (
            kv_tma_bytes_per_subblock + sf_kv_tma_bytes_per_subblock
        )
        sf_q_tma_bytes = self.N * 4
        self.num_q_tma_bytes = (
            self.n_passes * b_copy_size * atom_thr_size + sf_q_tma_bytes + w_copy_size
        )

        @cute.struct
        class SharedStorage:
            kv_mbar_0: cute.struct.MemRange[Int64, self.num_kv_stages * 2]
            kv_mbar_1: cute.struct.MemRange[Int64, self.num_kv_stages * 2]
            q_mbar: cute.struct.MemRange[Int64, self.num_q_stages * 2]
            umma_mbar_0: cute.struct.MemRange[Int64, self.num_umma_stages * 2]
            umma_mbar_1: cute.struct.MemRange[Int64, self.num_umma_stages * 2]
            sfb_mbar: cute.struct.MemRange[Int64, 2]
            tmem_holding_buf: Int32

        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_w,
            tma_tensor_w,
            tma_atom_sf_kv,
            tma_tensor_sf_kv,
            tma_atom_sf_q,
            tma_tensor_sf_q,
            logits,
            block_table,
            context_lens,
            schedule_meta,
            batch_size,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.w_smem_layout_staged,
            self.sf_kv_smem_layout_staged,
            self.sf_q_smem_layout_staged,
            self.sf_q_tma_smem_layout_staged,
            self.tmem_sfa_layout,
            self.tmem_sfb_layout,
            self.sfa_chunk_smem_layout,
            self.sfb_chunk_smem_layout,
            self.copy_atom_s2t,
            self.a_tma_view_layout,
            self.epi_tile,
            SharedStorage,
        ).launch(
            grid=(
                1,
                self.query_tiles,
                (self.num_sms + self.query_tiles - 1) // self.query_tiles,
            ),
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_w: cute.CopyAtom,
        mW_tma: cute.Tensor,
        tma_atom_sf_kv: cute.CopyAtom,
        mSF_KV_tma: cute.Tensor,
        tma_atom_sf_q: cute.CopyAtom,
        mSF_Q_tma: cute.Tensor,
        mLogits: cute.Tensor,
        mBlockTable: cute.Tensor,
        mContextLens: cute.Tensor,
        mScheduleMeta: cute.Tensor,
        batch_size: Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        w_smem_layout_staged: cute.Layout,
        sf_kv_smem_layout_staged: cute.Layout,
        sf_q_smem_layout_staged: cute.Layout,
        sf_q_tma_smem_layout_staged: cute.Layout,
        tmem_sfa_layout: cute.Layout,
        tmem_sfb_layout: cute.Layout,
        sfa_chunk_smem_layout: cute.Layout,
        sfb_chunk_smem_layout: cute.Layout,
        copy_atom_s2t: cute.CopyAtom,
        a_tma_view_layout: cute.ComposedLayout,
        epi_tile: cute.Tile,
        SharedStorage: cutlass.Constexpr,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(
            cute.arch.block_idx_in_cluster()
        )
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )
        tidx, _, _ = cute.arch.thread_idx()

        warpgroup_idx = warp_idx // 4
        is_tma_warp_0 = warp_idx == 8
        is_tma_warp_1 = warp_idx == 9
        is_tma_warp = is_tma_warp_0 | is_tma_warp_1
        is_umma_warp_0 = warp_idx == 10
        is_umma_warp_1 = warp_idx == 11

        NUM_MATH_WG = 2
        NUM_BLOCKS_PER_MMA = self.num_blocks_per_mma
        # Each y tile processes adjacent KV ranges from the same schedule.
        sm_idx = bidz * self.query_tiles
        end_sm = sm_idx + self.query_tiles
        if cutlass.const_expr(self.num_sms % self.query_tiles):
            end_sm = cutlass.min(end_sm, self.num_sms)

        if is_tma_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_w)
            cpasync.prefetch_descriptor(tma_atom_sf_kv)
            cpasync.prefetch_descriptor(tma_atom_sf_q)

        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(SharedStorage)

        block_kv_val = self.block_kv
        num_heads = self.num_heads
        next_n = self.tile_rows
        # Each y tile follows the same KV schedule. The descriptors retain
        # the full query axis so a partial tile cannot read the next atom.
        query_tile = bidy if cutlass.const_expr(self.query_tiles > 1) else 0
        row_start = query_tile * next_n

        prod_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        q_cons_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 8)
        q_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.q_mbar.data_ptr(),
            num_stages=self.num_q_stages,
            producer_group=prod_group,
            consumer_group=q_cons_group,
            tx_count=self.num_q_tma_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            tidx=tidx,
            defer_sync=True,
        )
        q_prod_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_q_stages
        )
        q_cons_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_q_stages
        )
        q_cons_state_umma_0 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_q_stages
        )
        q_cons_state_umma_1 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_q_stages
        )

        kv_cons_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        kv_pipeline_0 = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.kv_mbar_0.data_ptr(),
            num_stages=self.num_kv_stages,
            producer_group=prod_group,
            consumer_group=kv_cons_group,
            tx_count=self.num_kv_sf_tma_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        kv_pipeline_1 = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.kv_mbar_1.data_ptr(),
            num_stages=self.num_kv_stages,
            producer_group=prod_group,
            consumer_group=kv_cons_group,
            tx_count=self.num_kv_sf_tma_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        kv_prod_state_0 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_kv_stages
        )
        kv_prod_state_1 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_kv_stages
        )
        kv_cons_state_umma_0 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_kv_stages
        )
        kv_cons_state_umma_1 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_kv_stages
        )

        math_threads_per_group = self.num_math_threads // 2
        umma_pipeline_0 = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.umma_mbar_0.data_ptr(),
            num_stages=self.num_umma_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, math_threads_per_group
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        umma_pipeline_1 = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.umma_mbar_1.data_ptr(),
            num_stages=self.num_umma_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, math_threads_per_group
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        # SFB is shared. Both issuers commit their previous reads before
        # warp 0 replaces it, and warp 1 waits for the new copy to finish.
        sfb_readers_done = storage.sfb_mbar.data_ptr()
        sfb_ready = sfb_readers_done + 1
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(sfb_readers_done, 2)
                cute.arch.mbarrier_init(sfb_ready, 1)
        umma_prod_state_0 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_umma_stages
        )
        umma_prod_state_1 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_umma_stages
        )
        umma_cons_state_0 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_umma_stages
        )
        umma_cons_state_1 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_umma_stages
        )

        # Only the math and MMA warps wait for TMEM. Use non-aligned
        # barriers because the TMA warps do not participate.
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=320)
        tmem = cutlass.memory.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=0,
            is_two_cta=False,
            arch=self.arch_str,
        )

        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        sKV_0 = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        sKV_1 = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        sQ_0 = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )
        if cutlass.const_expr(self.n_passes == 2):
            sQ_1 = smem.allocate_tensor(
                element_type=self.b_dtype,
                layout=b_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=b_smem_layout_staged.inner,
            )
        else:
            sQ_1 = None
        sSF_Q = smem.allocate_tensor(
            element_type=Int32,
            layout=sf_q_smem_layout_staged,
            byte_alignment=128,
        )
        sW = smem.allocate_tensor(
            element_type=self.epi_dtype,
            layout=w_smem_layout_staged,
            byte_alignment=128,
        )
        sSF_KV_0 = smem.allocate_tensor(
            element_type=Int32,
            layout=sf_kv_smem_layout_staged,
            byte_alignment=128,
        )
        sSF_KV_1 = smem.allocate_tensor(
            element_type=Int32,
            layout=sf_kv_smem_layout_staged,
            byte_alignment=128,
        )

        a_mcast_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
        )
        b_mcast_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
        )

        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        sKV_0_for_tma = cute.make_tensor(sKV_0.iterator, a_tma_view_layout.outer)
        sKV_1_for_tma = cute.make_tensor(sKV_1.iterator, a_tma_view_layout.outer)
        gA = cute.local_tile(
            mA_mkl,
            (self.phys_block_kv, self.head_dim),
            coord=(None, None, None),
        )
        tAsA_0, tAgA_0 = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            sKV_0_for_tma,
            cute.group_modes(gA, 0, 2),
        )
        tAsA_1, tAgA_1 = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            sKV_1_for_tma,
            cute.group_modes(gA, 0, 2),
        )

        gB_nkl = cute.local_tile(
            mB_nkl,
            cute.slice_(self.mma_tiler, (0, None, None)),
            (None, None, None),
        )
        tCgB = thr_mma.partition_B(gB_nkl)
        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        tBsB_0, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sQ_0, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        first_pass = query_tile * self.n_passes
        tBgB_0 = tBgB[(None, first_pass, 0, None)]
        if cutlass.const_expr(self.n_passes == 2):
            tBgB_1 = tBgB[(None, first_pass + 1, 0, None)]
            tBsB_1, _ = cpasync.tma_partition(
                tma_atom_b,
                block_in_cluster_coord_vmnk[1],
                b_cta_layout,
                cute.group_modes(sQ_1, 0, 3),
                cute.group_modes(tCgB, 0, 3),
            )
        else:
            tBsB_1 = None

        if cutlass.const_expr(self.query_tiles > 1):
            mW_tma = cute.local_tile(mW_tma, (self.N,), coord=(query_tile, None))
            mSF_Q_tma = cute.local_tile(mSF_Q_tma, (self.N,), coord=(query_tile, None))
        tile = (self.meta_width,)
        gW = cute.local_tile(mW_tma, tile, (None, None))
        sW_for_tma = cute.local_tile(sW, tile, (None, None))
        tWsW, tWgW = cpasync.tma_partition(
            tma_atom_w,
            0,
            cute.make_layout((1,)),
            sW_for_tma,
            gW,
        )

        sf_kv_tma_view_layout = cute.make_layout(
            (self.phys_block_kv, self.num_blocks_per_mma, self.num_kv_stages),
            stride=(1, self.phys_block_kv, self.block_kv),
        )
        sSF_KV_0_for_tma = cute.make_tensor(sSF_KV_0.iterator, sf_kv_tma_view_layout)
        sSF_KV_1_for_tma = cute.make_tensor(sSF_KV_1.iterator, sf_kv_tma_view_layout)
        gSF_KV = cute.local_tile(mSF_KV_tma, (self.phys_block_kv,), coord=(None, None))
        tSsSF_KV_0, tSgSF_KV_0 = cpasync.tma_partition(
            tma_atom_sf_kv, 0, cute.make_layout(1), sSF_KV_0_for_tma, gSF_KV
        )
        tSsSF_KV_1, tSgSF_KV_1 = cpasync.tma_partition(
            tma_atom_sf_kv, 0, cute.make_layout(1), sSF_KV_1_for_tma, gSF_KV
        )

        gSF_Q = cute.local_tile(mSF_Q_tma, tile, (None, None))
        sSF_Q_for_tma = cute.make_tensor(sSF_Q.iterator, sf_q_tma_smem_layout_staged)
        tSF_Q_sSF_Q, tSF_Q_gSF_Q = cpasync.tma_partition(
            tma_atom_sf_q,
            0,
            cute.make_layout((1,)),
            sSF_Q_for_tma,
            gSF_Q,
        )

        tCrA_0 = tiled_mma.make_fragment_A(sKV_0)
        tCrA_1 = tiled_mma.make_fragment_A(sKV_1)
        tCrB_0 = tiled_mma.make_fragment_B(sQ_0)
        if cutlass.const_expr(self.n_passes == 2):
            tCrB_1 = tiled_mma.make_fragment_B(sQ_1)
        else:
            tCrB_1 = None
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])

        us = self.num_umma_stages
        cols = self.num_tmem_alloc_cols
        acc_shape_staged = cute.append(acc_shape, us)
        tCtAcc_fake_staged = tiled_mma.make_fragment_C(acc_shape_staged)
        cols_per_group = cols * us * (32 // self.acc_dtype.width)
        num_tmem_alloc_cols_total = self.num_tmem_alloc_cols_total

        c_layout = cutlass.tensor_utils.LayoutEnum.ROW_MAJOR
        epi_sub_mn = (epi_tile[0], num_heads)
        # A single BF16 query leaves more of the work to the TMA and MMA
        # warps. Use two 32-column loads for the 64 scores. Both
        # complete before the existing TMEM release.
        load_mn = (
            (epi_tile[0], 32)
            if cutlass.const_expr(self.single_query_bf16)
            else epi_sub_mn
        )
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.cta_tile_shape_mnk,
            c_layout,
            self.acc_dtype,
            self.acc_dtype,
            load_mn,
            use_2cta_instrs,
        )

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()

        start_q = mScheduleMeta[(sm_idx, 0)]
        # The end sentinel assigns this CTA no tiles.
        if start_q == batch_size:
            nvvm.exit()
        start_kv_half = mScheduleMeta[(sm_idx, 1)]
        end_q_idx = mScheduleMeta[(end_sm, 0)]
        end_kv_half = mScheduleMeta[(end_sm, 1)]
        # Keep the bounded index after the early exit. Removing the clamp
        # slows the wide MXFP4 verify kernel on SM103.
        start_q_clamped = cutlass.max(Int32(0), min(start_q, batch_size - 1))
        current_num_kv = self._num_kv(start_q_clamped, mContextLens)

        # All four TMA/MMA warps must execute the same setmaxnreg instruction.
        if warpgroup_idx == NUM_MATH_WG:
            cute.arch.warpgroup_reg_dealloc(self.specialized_regs)

        if is_tma_warp_0:
            end_kv_idx = end_kv_half * NUM_MATH_WG
            next_q_idx = start_q
            next_kv_idx = start_kv_half * NUM_MATH_WG
            next_num_kv = current_num_kv
            q_idx = batch_size
            has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)
            lane_idx = tidx % 32
            cached_blks = [Int32(0) for _ in range(NUM_BLOCKS_PER_MMA)]
            kv_blk_ptr = Int32(32)

            if has_work:
                q_pipeline.producer_acquire(q_prod_state)
                q_bar = q_pipeline.producer_get_barrier(q_prod_state)
                cute.copy(
                    tma_atom_b,
                    tBgB_0[(None, next_q_idx)],
                    tBsB_0[(None, q_prod_state.index)],
                    tma_bar_ptr=q_bar,
                    mcast_mask=b_mcast_mask,
                )
                if cutlass.const_expr(self.n_passes == 2):
                    cute.copy(
                        tma_atom_b,
                        tBgB_1[(None, next_q_idx)],
                        tBsB_1[(None, q_prod_state.index)],
                        tma_bar_ptr=q_bar,
                        mcast_mask=b_mcast_mask,
                    )
                cute.copy(
                    tma_atom_sf_q,
                    tSF_Q_gSF_Q[(None, None, next_q_idx)],
                    tSF_Q_sSF_Q[(None, None, q_prod_state.index)],
                    tma_bar_ptr=q_bar,
                )
                cute.copy(
                    tma_atom_w,
                    tWgW[(None, None, next_q_idx)],
                    tWsW[(None, None, q_prod_state.index)],
                    tma_bar_ptr=q_bar,
                )
                q_prod_state.advance()

            while has_work:
                q_idx_old = q_idx
                q_idx = next_q_idx
                kv_idx = next_kv_idx
                num_kv = next_num_kv

                if q_idx != q_idx_old:
                    kv_blk_ptr = Int32(32)
                    prefetch_next, _ = self._next_query(
                        q_idx, end_q_idx, end_kv_idx, batch_size, mContextLens
                    )
                    need_prefetch = (prefetch_next < end_q_idx) | (
                        (prefetch_next == end_q_idx) & (end_kv_idx > 0)
                    )
                    if need_prefetch:
                        q_pipeline.producer_acquire(q_prod_state)
                        q_bar = q_pipeline.producer_get_barrier(q_prod_state)
                        cute.copy(
                            tma_atom_b,
                            tBgB_0[(None, prefetch_next)],
                            tBsB_0[(None, q_prod_state.index)],
                            tma_bar_ptr=q_bar,
                            mcast_mask=b_mcast_mask,
                        )
                        if cutlass.const_expr(self.n_passes == 2):
                            cute.copy(
                                tma_atom_b,
                                tBgB_1[(None, prefetch_next)],
                                tBsB_1[(None, q_prod_state.index)],
                                tma_bar_ptr=q_bar,
                                mcast_mask=b_mcast_mask,
                            )
                        cute.copy(
                            tma_atom_sf_q,
                            tSF_Q_gSF_Q[(None, None, prefetch_next)],
                            tSF_Q_sSF_Q[(None, None, q_prod_state.index)],
                            tma_bar_ptr=q_bar,
                        )
                        cute.copy(
                            tma_atom_w,
                            tWgW[(None, None, prefetch_next)],
                            tWsW[(None, None, q_prod_state.index)],
                            tma_bar_ptr=q_bar,
                        )
                        q_prod_state.advance()

                if kv_blk_ptr == 32:
                    kv_blk_ptr = Int32(0)
                    prefetch_kv = kv_idx + lane_idx * NUM_MATH_WG
                    max_bt_cols = mBlockTable.shape[1]
                    if prefetch_kv < num_kv:
                        base_phys = prefetch_kv * NUM_BLOCKS_PER_MMA
                        for i in cutlass.range_constexpr(NUM_BLOCKS_PER_MMA):
                            if base_phys + i < max_bt_cols:
                                blk_v = mBlockTable[
                                    (q_idx // self.num_next_n_atoms, base_phys + i)
                                ]
                                cached_blks[i] = cutlass.max(blk_v, Int32(0))
                            else:
                                cached_blks[i] = Int32(0)
                    else:
                        for i in cutlass.range_constexpr(NUM_BLOCKS_PER_MMA):
                            cached_blks[i] = Int32(0)

                phys_blks = [Int32(0)] * NUM_BLOCKS_PER_MMA
                for i in cutlass.range_constexpr(NUM_BLOCKS_PER_MMA):
                    phys_blks[i] = cute.arch.shuffle_sync(cached_blks[i], kv_blk_ptr)
                kv_blk_ptr = kv_blk_ptr + 1

                kv_pipeline_0.producer_acquire(kv_prod_state_0)
                bar = kv_pipeline_0.producer_get_barrier(kv_prod_state_0)
                stage = kv_prod_state_0.index
                for i in cutlass.range_constexpr(NUM_BLOCKS_PER_MMA):
                    cute.copy(
                        tma_atom_a,
                        tAgA_0[(None, 0, 0, phys_blks[i])],
                        tAsA_0[(None, i, stage)],
                        tma_bar_ptr=bar,
                        mcast_mask=a_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_sf_kv,
                        tSgSF_KV_0[(None, 0, phys_blks[i])],
                        tSsSF_KV_0[(None, i, stage)],
                        tma_bar_ptr=bar,
                    )
                kv_prod_state_0.advance()

                next_kv_idx = kv_idx + NUM_MATH_WG
                if next_kv_idx >= num_kv:
                    next_q_idx, next_num_kv = self._next_query(
                        q_idx, end_q_idx, end_kv_idx, batch_size, mContextLens
                    )
                    next_kv_idx = 0
                has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

        elif is_tma_warp_1:
            end_kv_idx = end_kv_half * NUM_MATH_WG
            next_q_idx = start_q
            next_kv_idx = start_kv_half * NUM_MATH_WG
            next_num_kv = current_num_kv
            q_idx = batch_size
            has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)
            lane_idx = tidx % 32
            cached_blks = [Int32(0) for _ in range(NUM_BLOCKS_PER_MMA)]
            kv_blk_ptr = Int32(32)

            while has_work:
                q_idx_old = q_idx
                q_idx = next_q_idx
                kv_idx = next_kv_idx
                num_kv = next_num_kv

                if q_idx != q_idx_old:
                    kv_blk_ptr = Int32(32)

                if kv_blk_ptr == 32:
                    kv_blk_ptr = Int32(0)
                    prefetch_kv = kv_idx + 1 + lane_idx * NUM_MATH_WG
                    max_bt_cols = mBlockTable.shape[1]
                    if prefetch_kv < num_kv:
                        base_phys = prefetch_kv * NUM_BLOCKS_PER_MMA
                        for i in cutlass.range_constexpr(NUM_BLOCKS_PER_MMA):
                            if base_phys + i < max_bt_cols:
                                blk_v = mBlockTable[
                                    (q_idx // self.num_next_n_atoms, base_phys + i)
                                ]
                                cached_blks[i] = cutlass.max(blk_v, Int32(0))
                            else:
                                cached_blks[i] = Int32(0)
                    else:
                        for i in cutlass.range_constexpr(NUM_BLOCKS_PER_MMA):
                            cached_blks[i] = Int32(0)

                phys_blks = [Int32(0)] * NUM_BLOCKS_PER_MMA
                for i in cutlass.range_constexpr(NUM_BLOCKS_PER_MMA):
                    phys_blks[i] = cute.arch.shuffle_sync(cached_blks[i], kv_blk_ptr)
                kv_blk_ptr = kv_blk_ptr + 1

                kv_pipeline_1.producer_acquire(kv_prod_state_1)
                bar = kv_pipeline_1.producer_get_barrier(kv_prod_state_1)
                stage = kv_prod_state_1.index
                for i in cutlass.range_constexpr(NUM_BLOCKS_PER_MMA):
                    cute.copy(
                        tma_atom_a,
                        tAgA_1[(None, 0, 0, phys_blks[i])],
                        tAsA_1[(None, i, stage)],
                        tma_bar_ptr=bar,
                        mcast_mask=a_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_sf_kv,
                        tSgSF_KV_1[(None, 0, phys_blks[i])],
                        tSsSF_KV_1[(None, i, stage)],
                        tma_bar_ptr=bar,
                    )
                kv_prod_state_1.advance()

                next_kv_idx = kv_idx + NUM_MATH_WG
                if next_kv_idx >= num_kv:
                    next_q_idx, next_num_kv = self._next_query(
                        q_idx, end_q_idx, end_kv_idx, batch_size, mContextLens
                    )
                    next_kv_idx = 0
                has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

        elif is_umma_warp_0:
            end_kv_idx = end_kv_half * NUM_MATH_WG
            next_q_idx = start_q
            next_kv_idx = start_kv_half * NUM_MATH_WG
            next_num_kv = current_num_kv
            q_idx = batch_size
            has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

            barrier_cta_sync(
                tmem_alloc_barrier.barrier_id,
                thread_count=tmem_alloc_barrier.num_threads,
            )
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype) + self.tmem_padding_cols
            tCtAcc_base_0 = cute.make_tensor(tmem_ptr, tCtAcc_fake_staged.layout)

            sf_base_offset = (
                self.num_tmem_alloc_cols * self.num_groups * self.num_umma_stages
            )
            sfa_tmem_ptr = cute.recast_ptr(
                tmem_ptr + sf_base_offset, dtype=self.sf_dtype
            )
            sfb0_tmem_ptr = cute.recast_ptr(
                tmem_ptr + sf_base_offset + self.num_sfa_tmem_cols * self.num_groups,
                dtype=self.sf_dtype,
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tmem_sfa_layout)
            tCtSFB_0 = cute.make_tensor(sfb0_tmem_ptr, tmem_sfb_layout)
            if cutlass.const_expr(self.n_passes == 2):
                sfb1_tmem_ptr = cute.recast_ptr(
                    tmem_ptr
                    + sf_base_offset
                    + self.num_sfa_tmem_cols * self.num_groups
                    + self.num_sfb_tmem_cols,
                    dtype=self.sf_dtype,
                )
                tCtSFB_1 = cute.make_tensor(sfb1_tmem_ptr, tmem_sfb_layout)
            else:
                tCtSFB_1 = None

            if is_leader_cta:
                num_k_blocks = cute.size(tCrA_0.shape[2])
                q_stage_0 = Int32(0)
                sfb_phase = Int32(0)

                while has_work:
                    q_idx_old = q_idx
                    q_idx = next_q_idx
                    kv_idx = next_kv_idx
                    num_kv = next_num_kv

                    if q_idx != q_idx_old:
                        if q_idx_old < batch_size:
                            with cute.arch.elect_one():
                                tcgen05.commit(sfb_readers_done)
                            q_cons_state_umma_0.advance()
                        q_pipeline.consumer_wait(q_cons_state_umma_0)
                        q_stage_0 = q_cons_state_umma_0.index

                        sf_q_atoms = self.N_padded // 128
                        for atom_idx in cutlass.range_constexpr(sf_q_atoms):
                            atom_offset = atom_idx * 128
                            stage_offset = q_stage_0 * sSF_Q.layout.stride[1]
                            _utccp_required_smem_warp_transpose(
                                sSF_Q.iterator + stage_offset + atom_offset,
                                vector_store=False,
                            )
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        if q_idx_old < batch_size:
                            cute.arch.mbarrier_wait(sfb_readers_done, sfb_phase)
                            sfb_phase = sfb_phase ^ 1
                        tcgen05_fence("after_thread_sync")

                        sSF_Q_ue8m0 = cute.recast_tensor(sSF_Q, Float8E8M0FNU)
                        stage_off_ue8m0 = q_stage_0 * sSF_Q_ue8m0.layout.stride[1]
                        sSF_Q_chunk_0 = cute.make_tensor(
                            sSF_Q_ue8m0.iterator + stage_off_ue8m0,
                            sfb_chunk_smem_layout,
                        )
                        tCsSFB0_compact = cute.filter_zeros(sSF_Q_chunk_0)
                        tCtSFB0_compact = cute.filter_zeros(tCtSFB_0)
                        tiled_copy_s2t_sfb0 = tcgen05.make_s2t_copy(
                            copy_atom_s2t, tCtSFB0_compact
                        )
                        thr_copy_s2t_sfb0 = tiled_copy_s2t_sfb0.get_slice(0)
                        tCsSFB0_s2t = tcgen05.get_s2t_smem_desc_tensor(
                            tiled_copy_s2t_sfb0,
                            thr_copy_s2t_sfb0.partition_S(tCsSFB0_compact),
                        )
                        tCtSFB0_s2t = thr_copy_s2t_sfb0.partition_D(tCtSFB0_compact)
                        cute.copy(tiled_copy_s2t_sfb0, tCsSFB0_s2t, tCtSFB0_s2t)

                        if cutlass.const_expr(self.n_passes == 2):
                            half_ue8m0_bytes = self.N_sub_padded * 4
                            sSF_Q_chunk_1 = cute.make_tensor(
                                sSF_Q_ue8m0.iterator
                                + stage_off_ue8m0
                                + half_ue8m0_bytes,
                                sfb_chunk_smem_layout,
                            )
                            tCsSFB1_compact = cute.filter_zeros(sSF_Q_chunk_1)
                            tCtSFB1_compact = cute.filter_zeros(tCtSFB_1)
                            tiled_copy_s2t_sfb1 = tcgen05.make_s2t_copy(
                                copy_atom_s2t, tCtSFB1_compact
                            )
                            thr_copy_s2t_sfb1 = tiled_copy_s2t_sfb1.get_slice(0)
                            tCsSFB1_s2t = tcgen05.get_s2t_smem_desc_tensor(
                                tiled_copy_s2t_sfb1,
                                thr_copy_s2t_sfb1.partition_S(tCsSFB1_compact),
                            )
                            tCtSFB1_s2t = thr_copy_s2t_sfb1.partition_D(tCtSFB1_compact)
                            cute.copy(tiled_copy_s2t_sfb1, tCsSFB1_s2t, tCtSFB1_s2t)

                        with cute.arch.elect_one():
                            tcgen05.commit(sfb_ready)

                    kv_pipeline_0.consumer_wait(kv_cons_state_umma_0)
                    kv_stage = kv_cons_state_umma_0.index

                    stage_offset_kv = kv_stage * sSF_KV_0.layout.stride[1]
                    _utccp_required_smem_warp_transpose(
                        sSF_KV_0.iterator + stage_offset_kv,
                        vector_store=self.vectorize_kv_scale_stores,
                    )
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    sSF_KV_0_ue8m0 = cute.recast_tensor(sSF_KV_0, Float8E8M0FNU)
                    stage_off_kv0_ue8m0 = kv_stage * sSF_KV_0_ue8m0.layout.stride[1]
                    sSF_KV_0_chunk = cute.make_tensor(
                        sSF_KV_0_ue8m0.iterator + stage_off_kv0_ue8m0,
                        sfa_chunk_smem_layout,
                    )
                    tCsSFA_compact = cute.filter_zeros(sSF_KV_0_chunk)
                    tCtSFA_compact = cute.filter_zeros(tCtSFA)
                    tiled_copy_s2t_sfa = tcgen05.make_s2t_copy(
                        copy_atom_s2t, tCtSFA_compact
                    )
                    thr_copy_s2t_sfa = tiled_copy_s2t_sfa.get_slice(0)
                    tCsSFA_s2t = tcgen05.get_s2t_smem_desc_tensor(
                        tiled_copy_s2t_sfa, thr_copy_s2t_sfa.partition_S(tCsSFA_compact)
                    )
                    tCtSFA_s2t = thr_copy_s2t_sfa.partition_D(tCtSFA_compact)
                    umma_pipeline_0.producer_acquire(umma_prod_state_0)
                    tcgen05_fence("after_thread_sync")
                    cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    tCtAcc_0 = tCtAcc_base_0[
                        (None, None, None, umma_prod_state_0.index)
                    ]
                    for k_block in cutlass.range_constexpr(num_k_blocks):
                        tCtSFA_k = cute.slice_(
                            tCtSFA, (None, None, k_block * self.sf_k_step, None)
                        )
                        tCtSFB0_k = cute.slice_(
                            tCtSFB_0, (None, None, k_block * self.sf_k_step, None)
                        )
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k.iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB0_k.iterator)
                        cute.gemm(
                            tiled_mma,
                            tCtAcc_0,
                            tCrA_0[None, None, k_block, kv_stage],
                            tCrB_0[None, None, k_block, q_stage_0],
                            tCtAcc_0,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    # Notify math first. With two passes the second MMA still
                    # needs this KV tile, so release KV only after that pass.
                    umma_pipeline_0.producer_commit(umma_prod_state_0)
                    umma_prod_state_0.advance()
                    if cutlass.const_expr(self.n_passes == 1):
                        kv_pipeline_0.consumer_release(kv_cons_state_umma_0)
                        kv_cons_state_umma_0.advance()

                    if cutlass.const_expr(self.n_passes == 2):
                        umma_pipeline_0.producer_acquire(umma_prod_state_0)
                        tcgen05_fence("after_thread_sync")
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        tCtAcc_0b = tCtAcc_base_0[
                            (None, None, None, umma_prod_state_0.index)
                        ]
                        for k_block in cutlass.range_constexpr(num_k_blocks):
                            tCtSFA_k = cute.slice_(
                                tCtSFA, (None, None, k_block * self.sf_k_step, None)
                            )
                            tCtSFB1_k = cute.slice_(
                                tCtSFB_1, (None, None, k_block * self.sf_k_step, None)
                            )
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k.iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB1_k.iterator)
                            cute.gemm(
                                tiled_mma,
                                tCtAcc_0b,
                                tCrA_0[None, None, k_block, kv_stage],
                                tCrB_1[None, None, k_block, q_stage_0],
                                tCtAcc_0b,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        umma_pipeline_0.producer_commit(umma_prod_state_0)
                        umma_prod_state_0.advance()
                        kv_pipeline_0.consumer_release(kv_cons_state_umma_0)
                        kv_cons_state_umma_0.advance()

                    next_kv_idx = kv_idx + NUM_MATH_WG
                    if next_kv_idx >= num_kv:
                        next_q_idx, next_num_kv = self._next_query(
                            q_idx, end_q_idx, end_kv_idx, batch_size, mContextLens
                        )
                        next_kv_idx = 0
                    has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

        elif is_umma_warp_1:
            end_kv_idx = end_kv_half * NUM_MATH_WG
            next_q_idx = start_q
            next_kv_idx = start_kv_half * NUM_MATH_WG
            next_num_kv = current_num_kv
            q_idx = batch_size
            has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

            barrier_cta_sync(
                tmem_alloc_barrier.barrier_id,
                thread_count=tmem_alloc_barrier.num_threads,
            )
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype) + self.tmem_padding_cols
            tCtAcc_base_1 = cute.make_tensor(
                tmem_ptr + cols_per_group, tCtAcc_fake_staged.layout
            )

            sf_base_offset = (
                self.num_tmem_alloc_cols * self.num_groups * self.num_umma_stages
            )
            sfa_tmem_ptr = cute.recast_ptr(
                tmem_ptr + sf_base_offset + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            sfb0_tmem_ptr = cute.recast_ptr(
                tmem_ptr + sf_base_offset + self.num_sfa_tmem_cols * self.num_groups,
                dtype=self.sf_dtype,
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tmem_sfa_layout)
            tCtSFB_0 = cute.make_tensor(sfb0_tmem_ptr, tmem_sfb_layout)
            if cutlass.const_expr(self.n_passes == 2):
                sfb1_tmem_ptr = cute.recast_ptr(
                    tmem_ptr
                    + sf_base_offset
                    + self.num_sfa_tmem_cols * self.num_groups
                    + self.num_sfb_tmem_cols,
                    dtype=self.sf_dtype,
                )
                tCtSFB_1 = cute.make_tensor(sfb1_tmem_ptr, tmem_sfb_layout)
            else:
                tCtSFB_1 = None

            if is_leader_cta:
                num_k_blocks_1 = cute.size(tCrA_1.shape[2])
                q_stage_1 = Int32(0)
                sfb_phase = Int32(0)

                while has_work:
                    q_idx_old = q_idx
                    q_idx = next_q_idx
                    kv_idx = next_kv_idx
                    num_kv = next_num_kv

                    if q_idx != q_idx_old:
                        if q_idx_old < batch_size:
                            with cute.arch.elect_one():
                                tcgen05.commit(sfb_readers_done)
                            q_cons_state_umma_1.advance()
                        q_pipeline.consumer_wait(q_cons_state_umma_1)
                        q_stage_1 = q_cons_state_umma_1.index
                        cute.arch.mbarrier_wait(sfb_ready, sfb_phase)
                        sfb_phase = sfb_phase ^ 1

                    kv_pipeline_1.consumer_wait(kv_cons_state_umma_1)
                    kv_stage_1 = kv_cons_state_umma_1.index

                    stage_offset_kv1 = kv_stage_1 * sSF_KV_1.layout.stride[1]
                    _utccp_required_smem_warp_transpose(
                        sSF_KV_1.iterator + stage_offset_kv1,
                        vector_store=self.vectorize_kv_scale_stores,
                    )
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    sSF_KV_1_ue8m0 = cute.recast_tensor(sSF_KV_1, Float8E8M0FNU)
                    stage_off_kv1_ue8m0 = kv_stage_1 * sSF_KV_1_ue8m0.layout.stride[1]
                    sSF_KV_1_chunk = cute.make_tensor(
                        sSF_KV_1_ue8m0.iterator + stage_off_kv1_ue8m0,
                        sfa_chunk_smem_layout,
                    )
                    tCsSFA_compact_1 = cute.filter_zeros(sSF_KV_1_chunk)
                    tCtSFA_compact_1 = cute.filter_zeros(tCtSFA)
                    tiled_copy_s2t_sfa_1 = tcgen05.make_s2t_copy(
                        copy_atom_s2t, tCtSFA_compact_1
                    )
                    thr_copy_s2t_sfa_1 = tiled_copy_s2t_sfa_1.get_slice(0)
                    tCsSFA_s2t_1 = tcgen05.get_s2t_smem_desc_tensor(
                        tiled_copy_s2t_sfa_1,
                        thr_copy_s2t_sfa_1.partition_S(tCsSFA_compact_1),
                    )
                    tCtSFA_s2t_1 = thr_copy_s2t_sfa_1.partition_D(tCtSFA_compact_1)
                    umma_pipeline_1.producer_acquire(umma_prod_state_1)
                    tcgen05_fence("after_thread_sync")
                    cute.copy(tiled_copy_s2t_sfa_1, tCsSFA_s2t_1, tCtSFA_s2t_1)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    tCtAcc_1 = tCtAcc_base_1[
                        (None, None, None, umma_prod_state_1.index)
                    ]
                    for k_block in cutlass.range_constexpr(num_k_blocks_1):
                        tCtSFA_k = cute.slice_(
                            tCtSFA, (None, None, k_block * self.sf_k_step, None)
                        )
                        tCtSFB0_k = cute.slice_(
                            tCtSFB_0, (None, None, k_block * self.sf_k_step, None)
                        )
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k.iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB0_k.iterator)
                        cute.gemm(
                            tiled_mma,
                            tCtAcc_1,
                            tCrA_1[None, None, k_block, kv_stage_1],
                            tCrB_0[None, None, k_block, q_stage_1],
                            tCtAcc_1,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    umma_pipeline_1.producer_commit(umma_prod_state_1)
                    umma_prod_state_1.advance()
                    if cutlass.const_expr(self.n_passes == 1):
                        kv_pipeline_1.consumer_release(kv_cons_state_umma_1)
                        kv_cons_state_umma_1.advance()

                    if cutlass.const_expr(self.n_passes == 2):
                        umma_pipeline_1.producer_acquire(umma_prod_state_1)
                        tcgen05_fence("after_thread_sync")
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        tCtAcc_1b = tCtAcc_base_1[
                            (None, None, None, umma_prod_state_1.index)
                        ]
                        for k_block in cutlass.range_constexpr(num_k_blocks_1):
                            tCtSFA_k = cute.slice_(
                                tCtSFA, (None, None, k_block * self.sf_k_step, None)
                            )
                            tCtSFB1_k = cute.slice_(
                                tCtSFB_1, (None, None, k_block * self.sf_k_step, None)
                            )
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k.iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB1_k.iterator)
                            cute.gemm(
                                tiled_mma,
                                tCtAcc_1b,
                                tCrA_1[None, None, k_block, kv_stage_1],
                                tCrB_1[None, None, k_block, q_stage_1],
                                tCtAcc_1b,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        umma_pipeline_1.producer_commit(umma_prod_state_1)
                        umma_prod_state_1.advance()
                        kv_pipeline_1.consumer_release(kv_cons_state_umma_1)
                        kv_cons_state_umma_1.advance()

                    next_kv_idx = kv_idx + NUM_MATH_WG
                    if next_kv_idx >= num_kv:
                        next_q_idx, next_num_kv = self._next_query(
                            q_idx, end_q_idx, end_kv_idx, batch_size, mContextLens
                        )
                        next_kv_idx = 0
                    has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

        else:
            cute.arch.warpgroup_reg_alloc(self.math_regs)

            end_kv_idx = end_kv_half * NUM_MATH_WG
            next_q_idx = start_q
            next_kv_idx = start_kv_half * NUM_MATH_WG
            next_num_kv = current_num_kv
            q_idx = batch_size
            has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

            tmem.allocate(num_tmem_alloc_cols_total)
            barrier_cta_sync(
                tmem_alloc_barrier.barrier_id,
                thread_count=tmem_alloc_barrier.num_threads,
            )
            tmem_base = tmem.retrieve_ptr(self.acc_dtype)
            tmem_ptr = tmem_base + self.tmem_padding_cols
            tCtAcc_base_0 = cute.make_tensor(tmem_ptr, tCtAcc_fake_staged.layout)
            tCtAcc_base_1 = cute.make_tensor(
                tmem_ptr + cols_per_group, tCtAcc_fake_staged.layout
            )

            local_tidx = tidx % 128
            cC = cute.make_identity_tensor(epi_sub_mn)
            if cutlass.const_expr(self.epi_dtype == BFloat16):
                NUM_W_IN_REG = (
                    _BF16_W_IN_REG_H64[self.tile_rows]
                    if cutlass.const_expr(num_heads == 64 and self.paired_tmem_load)
                    else num_heads
                )
            else:
                NUM_W_IN_REG = _max_num_w_in_reg_k31(next_n, num_heads)
            # Advance the base in 64 bits only on a query change. All stores
            # inside a query use the bounded 32-bit offsets checked at launch.
            logits_stride0 = Int32(mLogits.layout.stride[0])
            row_layout = cute.make_layout(Int32(next_n) * logits_stride0)

            if cutlass.const_expr(self.epi_dtype == BFloat16):
                w_cache = cute.make_rmem_tensor((NUM_W_IN_REG * next_n // 2,), Int32)
            else:
                w_cache = cute.make_rmem_tensor(
                    (NUM_W_IN_REG * next_n,), self.epi_dtype
                )
            result_arr = cute.make_rmem_tensor((self.sub_next_n,), self.output_dtype)

            if warpgroup_idx == 0:
                tAcc_0_ref = tCtAcc_base_0[(None, None, None, 0)][((None, None), 0, 0)]
                tAcc_0_ref_epi = cute.flat_divide(tAcc_0_ref, epi_sub_mn)
                tiled_copy_ref_0 = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_0_ref_epi[(None, None, 0, 0)]
                )
                thr_copy_ref_0 = tiled_copy_ref_0.get_slice(local_tidx)
                tTR_cC = thr_copy_ref_0.partition_D(cC)
                m_coord = tTR_cC[0][0]
                tTR_rAcc = cute.make_fragment_like(tTR_cC, self.acc_dtype)

                q_stage_local = Int32(0)
                mLogits_row = cute.make_tensor(mLogits.iterator, row_layout)

                while has_work:
                    q_idx_old = q_idx
                    q_idx = next_q_idx
                    kv_idx = next_kv_idx
                    num_kv = next_num_kv

                    if q_idx != q_idx_old:
                        if q_idx_old < batch_size:
                            cute.arch.sync_warp()
                            q_pipeline.consumer_release(q_cons_state)
                            q_cons_state.advance()
                        q_pipeline.consumer_wait(q_cons_state)
                        q_stage_local = q_cons_state.index
                        mLogits_row = cute.make_tensor(
                            mLogits.iterator
                            + (Int64(q_idx) * self.next_n + row_start) * logits_stride0,
                            row_layout,
                        )
                        self._cache_weights(sW, q_stage_local, w_cache, NUM_W_IN_REG)
                    kv_go = cutlass.Boolean(True)
                    while kv_go:
                        kv_pos = kv_idx * block_kv_val + m_coord

                        umma_pipeline_0.consumer_wait(umma_cons_state_0)
                        tcgen05_fence("after_thread_sync")
                        tCtAcc_c0 = tCtAcc_base_0[
                            (None, None, None, umma_cons_state_0.index)
                        ]
                        tAcc_c0_epi = cute.flat_divide(
                            tCtAcc_c0[((None, None), 0, 0)], epi_sub_mn
                        )
                        tTR_0 = thr_copy_ref_0.partition_S(tAcc_c0_epi)
                        self._epi_subpass(
                            0,
                            tTR_0,
                            tiled_copy_ref_0,
                            tTR_rAcc,
                            w_cache,
                            sW,
                            q_stage_local,
                            NUM_W_IN_REG,
                            umma_pipeline_0,
                            umma_cons_state_0,
                            result_arr,
                            kv_pos,
                            logits_stride0,
                            mLogits_row,
                        )
                        umma_cons_state_0.advance()

                        if cutlass.const_expr(self.n_passes == 2):
                            umma_pipeline_0.consumer_wait(umma_cons_state_0)
                            tcgen05_fence("after_thread_sync")
                            tCtAcc_c0b = tCtAcc_base_0[
                                (None, None, None, umma_cons_state_0.index)
                            ]
                            tAcc_c0b_epi = cute.flat_divide(
                                tCtAcc_c0b[((None, None), 0, 0)], epi_sub_mn
                            )
                            tTR_0b = thr_copy_ref_0.partition_S(tAcc_c0b_epi)
                            self._epi_subpass(
                                1,
                                tTR_0b,
                                tiled_copy_ref_0,
                                tTR_rAcc,
                                w_cache,
                                sW,
                                q_stage_local,
                                NUM_W_IN_REG,
                                umma_pipeline_0,
                                umma_cons_state_0,
                                result_arr,
                                kv_pos,
                                logits_stride0,
                                mLogits_row,
                            )
                            umma_cons_state_0.advance()

                        kv_idx = kv_idx + NUM_MATH_WG
                        kv_go = (kv_idx < num_kv) & (
                            (q_idx != end_q_idx) | (kv_idx != end_kv_idx)
                        )

                    if kv_idx >= num_kv:
                        next_q_idx, next_num_kv = self._next_query(
                            q_idx, end_q_idx, end_kv_idx, batch_size, mContextLens
                        )
                        next_kv_idx = 0
                    else:
                        next_q_idx = q_idx
                        next_kv_idx = kv_idx
                    has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

                if q_idx < batch_size:
                    cute.arch.sync_warp()
                    q_pipeline.consumer_release(q_cons_state)
                    q_cons_state.advance()

            else:
                tAcc_1_ref = tCtAcc_base_1[(None, None, None, 0)][((None, None), 0, 0)]
                tAcc_1_ref_epi = cute.flat_divide(tAcc_1_ref, epi_sub_mn)
                tiled_copy_ref_1 = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_1_ref_epi[(None, None, 0, 0)]
                )
                thr_copy_ref_1 = tiled_copy_ref_1.get_slice(local_tidx)
                tTR_cC = thr_copy_ref_1.partition_D(cC)
                m_coord = tTR_cC[0][0]
                tTR_rAcc = cute.make_fragment_like(tTR_cC, self.acc_dtype)

                q_stage_local = Int32(0)
                mLogits_row = cute.make_tensor(mLogits.iterator, row_layout)

                while has_work:
                    q_idx_old = q_idx
                    q_idx = next_q_idx
                    kv_idx = next_kv_idx
                    num_kv = next_num_kv

                    if q_idx != q_idx_old:
                        if q_idx_old < batch_size:
                            cute.arch.sync_warp()
                            q_pipeline.consumer_release(q_cons_state)
                            q_cons_state.advance()
                        q_pipeline.consumer_wait(q_cons_state)
                        q_stage_local = q_cons_state.index
                        mLogits_row = cute.make_tensor(
                            mLogits.iterator
                            + (Int64(q_idx) * self.next_n + row_start) * logits_stride0,
                            row_layout,
                        )
                        self._cache_weights(sW, q_stage_local, w_cache, NUM_W_IN_REG)
                    kv_go = cutlass.Boolean(True)
                    while kv_go:
                        kv_pos = (kv_idx + 1) * block_kv_val + m_coord

                        umma_pipeline_1.consumer_wait(umma_cons_state_1)
                        tcgen05_fence("after_thread_sync")
                        tCtAcc_c1 = tCtAcc_base_1[
                            (None, None, None, umma_cons_state_1.index)
                        ]
                        tAcc_c1_epi = cute.flat_divide(
                            tCtAcc_c1[((None, None), 0, 0)], epi_sub_mn
                        )
                        tTR_1 = thr_copy_ref_1.partition_S(tAcc_c1_epi)
                        self._epi_subpass(
                            0,
                            tTR_1,
                            tiled_copy_ref_1,
                            tTR_rAcc,
                            w_cache,
                            sW,
                            q_stage_local,
                            NUM_W_IN_REG,
                            umma_pipeline_1,
                            umma_cons_state_1,
                            result_arr,
                            kv_pos,
                            logits_stride0,
                            mLogits_row,
                        )
                        umma_cons_state_1.advance()

                        if cutlass.const_expr(self.n_passes == 2):
                            umma_pipeline_1.consumer_wait(umma_cons_state_1)
                            tcgen05_fence("after_thread_sync")
                            tCtAcc_c1b = tCtAcc_base_1[
                                (None, None, None, umma_cons_state_1.index)
                            ]
                            tAcc_c1b_epi = cute.flat_divide(
                                tCtAcc_c1b[((None, None), 0, 0)], epi_sub_mn
                            )
                            tTR_1b = thr_copy_ref_1.partition_S(tAcc_c1b_epi)
                            self._epi_subpass(
                                1,
                                tTR_1b,
                                tiled_copy_ref_1,
                                tTR_rAcc,
                                w_cache,
                                sW,
                                q_stage_local,
                                NUM_W_IN_REG,
                                umma_pipeline_1,
                                umma_cons_state_1,
                                result_arr,
                                kv_pos,
                                logits_stride0,
                                mLogits_row,
                            )
                            umma_cons_state_1.advance()

                        kv_idx = kv_idx + NUM_MATH_WG
                        kv_go = (kv_idx < num_kv) & (
                            (q_idx != end_q_idx) | (kv_idx != end_kv_idx)
                        )

                    if kv_idx >= num_kv:
                        next_q_idx, next_num_kv = self._next_query(
                            q_idx, end_q_idx, end_kv_idx, batch_size, mContextLens
                        )
                        next_kv_idx = 0
                    else:
                        next_q_idx = q_idx
                        next_kv_idx = kv_idx
                    has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

                if q_idx < batch_size:
                    cute.arch.sync_warp()
                    q_pipeline.consumer_release(q_cons_state)
                    q_cons_state.advance()

            cute.arch.fence_view_async_tmem_load()
            barrier_cta_sync(2, thread_count=self.num_math_threads)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_base, num_tmem_alloc_cols_total)

            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_launch_dependents()
