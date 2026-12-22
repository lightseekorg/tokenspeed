# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

from typing import Tuple, Type, Union

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass._mlir import ir
from cutlass._mlir.dialects import cute_nvgpu as nv_ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental.primitives import barrier_cta_sync, mbarrier_inval


# Ported from NVIDIA/TensorRT-LLM at 2f2250fb9d72695aeec990aac62b4eda24514309:
# tensorrt_llm/_torch/moe/kernels/blackwell/blockscaled_contiguous_grouped_gemm.py
# Retains its persistent scheduler, TMA pipeline and FP32 epilogue. Local changes:
# mixed MXFP8/MXFP4 MMA, TMA FP4-to-byte unpacking, runtime int64 row counts,
# static model dimensions, removal of unit alpha and CuTe PDL intrinsics.
# FC2 supports swapped operands with 64/192-row groups and one/two-CTA MMA. FC1 adds
# CP-async row/scale gather and fused SiTU/MXFP8
# output quantization, adapted from the same upstream revision's
# blockscaled_contiguous_gather_grouped_gemm_act_fusion.py. Unpacking follows CUTLASS dense_blockscaled_gemm_persistent.py
# (c900acd6), with the original packed weights retained in global memory.
# The original Apache-2.0 and BSD-3-Clause notices above apply to this port.
@dsl_user_op
def _input_cache_policy(*, loc=None, ip=None):
    return cutlass.Int64(
        llvm.inline_asm(
            cutlass.Int64.mlir_type,
            [],
            "createpolicy.fractional.L2::evict_last.b64 $0, 0.25;",
            "=l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _gather4(atom, dst, bar, k, r0, r1, r2, r3, group, policy, *, loc=None, ip=None):
    dummy = cute.make_ptr(
        cutlass.Uint8, cutlass.Int64(0), cute.AddressSpace.generic, assumed_align=64
    )
    ptr = nv_ir.get_tma_desc_addr(
        dummy.value.type, atom._unpack(tma_bar_ptr=bar, loc=loc, ip=ip), loc=loc, ip=ip
    )
    desc = cutlass.Int64(ptr.toint(loc=loc, ip=ip))
    dst = cutlass.Uint32(dst.toint(loc=loc, ip=ip))
    bar = cutlass.Uint32(bar.toint(loc=loc, ip=ip))
    if group == 2:
        bar = bar & cutlass.Uint32(0xFEFFFFFF)
    vals = [dst, desc, bar, cutlass.Int32(k), r0, r1, r2, r3, policy]
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [v.ir_value(loc=loc, ip=ip) for v in vals],
        f"cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes.L2::cache_hint.cta_group::{group} [$0], [$1, {{$3,$4,$5,$6,$7}}], [$2], $8;",
        "r,l,r,r,r,r,r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _runtime_scaled_mma(
    d,
    a,
    b,
    sfa,
    sfb,
    native_n,
    accumulate,
    swap_ab,
    mma_m,
    cta_group_size,
    a_mn_major,
    b_mn_major,
    *,
    loc=None,
    ip=None,
):
    a_desc = tcgen05.smem_descriptor_to_int(a, loc=loc, ip=ip)
    b_desc = tcgen05.smem_descriptor_to_int(b, loc=loc, ip=ip)
    d_addr = cutlass.Uint32(d.toint(loc=loc, ip=ip))
    a_sf = cutlass.Uint32(sfa.toint(loc=loc, ip=ip))
    b_sf = cutlass.Uint32(sfb.toint(loc=loc, ip=ip))
    # PTX MXF8F6F4 descriptor: non-negated inputs, E8M0,
    # M/128 and N/8. CuTe stores the scale-byte selectors in the upper
    # two bits of each TMEM scale pointer; the instruction has separate
    # fields for those selectors.
    # https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instruction-descriptor
    base = (
        ((5 if swap_ab else 0) << 7)
        | ((0 if swap_ab else 5) << 10)
        | (int(a_mn_major) << 15)
        | (int(b_mn_major) << 16)
        | (1 << 23)
        | ((mma_m // 128) << 27)
    )
    desc = (
        cutlass.Uint32(base)
        | (cutlass.Uint32(native_n >> 3) << 17)
        | ((a_sf >> 1) & cutlass.Uint32(0x60000000))
        | ((b_sf >> 26) & cutlass.Uint32(0x30))
    )
    args = [d_addr, a_desc, b_desc, desc, a_sf, b_sf, cutlass.Int32(accumulate)]
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [x.ir_value(loc=loc, ip=ip) for x in args],
        f"{{ .reg .pred p; setp.ne.u32 p,$6,0; tcgen05.mma.cta_group::{cta_group_size}.kind::mxf8f6f4.block_scale.block32 [$0],$1,$2,$3,[$4],[$5],p; }}",
        "r,l,l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _descriptor_address(atom, bar, *, loc=None, ip=None):
    dummy = cute.make_ptr(
        cutlass.Uint8, cutlass.Int64(0), cute.AddressSpace.generic, assumed_align=64
    )
    ptr = nv_ir.get_tma_desc_addr(
        dummy.value.type, atom._unpack(tma_bar_ptr=bar, loc=loc, ip=ip), loc=loc, ip=ip
    )
    return cutlass.Int64(ptr.toint(loc=loc, ip=ip))


@dsl_user_op
def _copy_native_b(
    desc, dst, bar, k_start, input_row, cta_group_size, b_mn_major, *, loc=None, ip=None
):
    dst = cutlass.Uint32(dst.toint(loc=loc, ip=ip))
    bar = cutlass.Uint32(bar.toint(loc=loc, ip=ip))
    if cta_group_size == 2:
        bar = bar & cutlass.Uint32(0xFEFFFFFF)
    first, second = (input_row, k_start) if b_mn_major else (k_start, input_row)
    values = [dst, desc, bar, cutlass.Int32(first), cutlass.Int32(second)]
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [x.ir_value(loc=loc, ip=ip) for x in values],
        f"cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.cta_group::{cta_group_size} [$0],[$1,{{$3,$4}}],[$2];",
        "r,l,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class Sm100BlockScaledContiguousGroupedGemmKernel:
    """This class implements batched matrix multiplication (C = A x SFA x B x SFB) with support for various data types
    and architectural features specific to Blackwell GPUs with persistent tile scheduling and warp specialization.

    :param sf_vec_size: Scalefactor vector size.
    :type sf_vec_size: int
    :param mma_tiler_mn: Shape of the Matrix Multiply-Accumulate (MMA) tile (M,N)
    :type mma_tiler_mn: Tuple[int, int]
    :param cluster_shape_mn: Cluster dimensions (M,N) for parallel processing
    :type cluster_shape_mn: Tuple[int, int]

    :note: This port uses MXFP8 A and MXFP4 B, with group-32 E8M0 scales.

    :note: Supported combinations of A/B data types, SF data typs and SF vector size:
        - MXF8: A/B: Float8E5M2/Float8E4M3FN + SF: Float8E8M0FNU + sf_vec_size: 32
        - MXF4: A/B: Float4E2M1FN + SF: Float8E8M0FNU + sf_vec_size: 32
        - NVF4: A/B: Float4E2M1FN + SF: Float8E8M0FNU/Float8E4M3FN + sf_vec_size: 16

    :note: Supported accumulator data types:
        - Float32

    :note: Supported C data types:
        - Float32
        - Float16/BFloat16
        - Float8E4M3FN/Float8E5M2

    :note: Constraints:
        - MMA tiler M must be 128 or 256 (use_2cta_instrs)
        - MMA tiler N must be 64/128/192/256
        - Cluster shape M must be multiple of 2 if Mma tiler M is 256
        - Cluster shape M/N must be positive and power of 2, total cluster size <= 16
        - Also, Cluster shape M/N must be <= 4 for scale factor multicasts due to limited size of scale factors

    Example:
        >>> gemm = Sm100BlockScaledContiguousGroupedGemmKernel(
        ...     sf_vec_size=16, mma_tiler_mn=(256, 128), cluster_shape_mn=(2, 1)
        ... )
        >>> gemm(a_tensor, b_tensor, sfa_tensor, sfb_tensor, c_tensor, max_active_clusters, stream)
    """

    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
        raster_along_m: bool,
        enable_pdl: bool,
        situ: tuple[float, float] | None,
        swap_ab: bool,
        mask_padding: bool,
        adaptive_n: bool,
        offset_output_rows: bool,
        combined_tiles: bool,
    ):
        """Initializes the configuration for a Blackwell blockscaled dense GEMM kernel.

        This configuration includes several key aspects:

        1.  MMA Instruction Settings (tcgen05):
            - acc_dtype: Data types for MMA accumulator.
            - mma_tiler_mn: The (M, N) shape of the MMA instruction tiler.

        2.  Cluster Shape:
            - cluster_shape_mn: The (ClusterM, ClusterN) shape of the CTA cluster.

        :param mma_tiler_mn: Tuple (M, N) shape of the MMA instruction.
        :type mma_tiler_mn: Tuple[int, int]
        :param cluster_shape_mn: Tuple (ClusterM, ClusterN) shape of the cluster.
        :type cluster_shape_mn: Tuple[int, int]
        :param raster_along_m: If True, raster along M dimension for tile scheduler.
        :type raster_along_m: bool
        """

        if adaptive_n and not swap_ab:
            raise ValueError("Adaptive route widths require swapped operands")
        self.combined_tiles = combined_tiles
        self.tile_info_size = 6 if combined_tiles else 5
        self.adaptive_n = adaptive_n
        self.offset_output_rows = offset_output_rows
        self.native_columns = (
            tuple(range(16 if combined_tiles else 64, mma_tiler_mn[1] + 1, 16))
            if adaptive_n
            else (mma_tiler_mn[1],)
        )
        self.native_mmas = ()
        self.native_b_smem_layouts = ()
        self.native_tma_load_bytes = ()
        self.mask_padding = mask_padding
        self.swap_ab = swap_ab
        self.situ = situ
        self.fuse_situ = situ is not None
        self.gather_a = self.fuse_situ and not swap_ab
        self.enable_pdl = enable_pdl
        self.sf_vec_size = sf_vec_size
        self.raster_along_m = raster_along_m
        self.acc_dtype = cutlass.Float32
        self.smem_alloc_a_dtype: Type[cutlass.Numeric] = (
            cutlass.Int8 if swap_ab else cutlass.Float8E4M3FN
        )
        self.smem_alloc_b_dtype: Type[cutlass.Numeric] = (
            cutlass.Float8E4M3FN if swap_ab else cutlass.Int8
        )
        self.use_2cta_instrs = mma_tiler_mn[0] == 256
        self.cluster_shape_mn = cluster_shape_mn
        # K dimension is deferred in _setup_attributes
        self.mma_tiler = (*mma_tiler_mn, 1)

        self.cta_group = (
            tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
        )

        self.occupancy = 1
        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.sched_warp_id = 6
        self.relay_warp_id = self.sched_warp_id + 1
        self.first_gather_warp_id = self.relay_warp_id + int(self.use_2cta_instrs)
        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * len(
            (
                *self.epilog_warp_id,
                self.mma_warp_id,
                self.tma_warp_id,
                self.sched_warp_id,
            )
        )
        self.threads_wo_sched = self.threads_per_warp * len(
            (
                *self.epilog_warp_id,
                self.mma_warp_id,
                self.tma_warp_id,
            )
        )
        if self.gather_a:
            self.threads_per_cta += 160 if self.use_2cta_instrs else 128
            self.threads_wo_sched += 160 if self.use_2cta_instrs else 128
        self.num_regs_uniform_warps = 64
        self.num_regs_sched_warps = 64
        if self.fuse_situ and self.combined_tiles:
            # The dynamic SiTU epilogue holds the accumulators and the
            # transpose's input and output fragments in the same warp group.
            self.num_regs_epilogue_warps = 232
        else:
            self.num_regs_epilogue_warps = (
                128 if self.swap_ab and not self.fuse_situ else 216
            )

        # Only the CTA barrier is reached by every warp. Role-specific barriers
        # use barrier_cta_sync at their call sites for non-aligned synchronization.
        self.cta_sync_barrier = pipeline.NamedBarrier(
            barrier_id=1,
            num_threads=self.threads_per_cta,
        )
        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=32 * len(self.epilog_warp_id),
        )
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=3,
            num_threads=32 * len((self.mma_warp_id, *self.epilog_warp_id)),
        )
        self.sched_sync_barrier = pipeline.NamedBarrier(
            barrier_id=4,
            num_threads=self.threads_per_warp,
        )
        self.num_smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        # TMEM offset for final accumulator
        self.tmem_final_offset = 384

    def _setup_attributes(self):
        """Set up configurations that are dependent on GEMM inputs

        This method configures various attributes based on the input tensor properties
        (data types, leading dimensions) and kernel settings:
        - Configuring tiled MMA
        - Computing MMA/cluster/tile shapes
        - Computing cluster layout
        - Computing multicast CTAs for A/B
        - Computing epilogue subtile
        - Setting up A/B/C stage counts in shared memory
        - Computing A/B/C shared memory layout
        - Computing tensor memory allocation columns
        """

        self.mma_inst_shape_mn = (
            self.mma_tiler[0],
            self.mma_tiler[1],
        )
        # (CTA_Tile_Shape_M, Round_Up(MMA_Tile_Shape_N, 128), MMA_Inst_Shape_K)
        self.mma_inst_shape_mn_sfb = (
            self.mma_inst_shape_mn[0] // (2 if self.use_2cta_instrs else 1),
            cute.round_up(self.mma_inst_shape_mn[1], 128),
        )

        # Configure tiled mma
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mn,
        )

        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            cute.nvgpu.tcgen05.CtaGroup.ONE,
            self.mma_inst_shape_mn_sfb,
        )

        # Compute mma/cluster/tile shapes
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4
        self.mma_tiler = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )

        self.mma_tiler_sfb = (
            self.mma_inst_shape_mn_sfb[0],
            self.mma_inst_shape_mn_sfb[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )

        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )

        if self.gather_a and (
            self.cta_tile_shape_mnk[0],
            self.cta_tile_shape_mnk[2],
        ) != (128, 128):
            raise ValueError(
                "The CP-async gather copy requires a 128-row by 128-column A tile"
            )

        self.cta_tile_shape_mnk_sfb = (
            self.mma_tiler_sfb[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler_sfb[1],
            self.mma_tiler_sfb[2],
        )

        # Compute cluster layout
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )

        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma_sfb.thr_id.shape,),
        )

        # Compute number of multicast CTAs for A/B
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        # Compute epilogue subtile
        self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk,
            self.use_2cta_instrs,
            self.c_layout,
            self.c_dtype,
        )

        if self.fuse_situ:
            self.epi_tile = (128, 64 if self.swap_ab else 32)
        elif self.swap_ab:
            # A 64-row load drains the overlapping accumulator columns before
            # the first store. Keep the finer padding mask for 192-row tiles.
            self.epi_tile = (
                128,
                32 if self.mask_padding and self.cta_tile_shape_mnk[1] != 256 else 64,
            )
        self.epi_tile_n = cute.size(self.epi_tile[1])

        # Setup A/B/C/Scale stage count in shared memory and ACC stage count in tensor memory
        (
            self.num_acc_stage,
            self.num_ab_stage,
            self.num_c_stage,
            self.num_tile_stage,
        ) = self._compute_stages(
            tiled_mma,
            self.mma_tiler,
            self.smem_alloc_a_dtype,
            self.smem_alloc_b_dtype,
            self.epi_tile,
            self.c_dtype,
            self.c_layout,
            self.sf_dtype,
            self.sf_vec_size,
            self.num_smem_capacity,
            self.occupancy,
            self.fuse_situ,
        )

        if self.combined_tiles:
            self.num_acc_stage = 2

        if not self.fuse_situ:
            # Each store completes before its shared buffer is reused.
            # A single stage also removes the per-subtile ring arithmetic.
            self.num_c_stage = 1
        # Compute A/B/C/Scale shared memory layout
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma,
            self.mma_tiler,
            self.smem_alloc_a_dtype,
            self.num_ab_stage,
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma,
            self.mma_tiler,
            self.smem_alloc_b_dtype,
            self.num_ab_stage,
        )
        if cutlass.const_expr(self.adaptive_n):
            for native_n in self.native_columns:
                native_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
                    self.a_dtype,
                    self.b_dtype,
                    self.a_major_mode,
                    self.b_major_mode,
                    self.sf_dtype,
                    self.sf_vec_size,
                    self.cta_group,
                    (self.mma_tiler[0], native_n),
                )
                native_layout = sm100_utils.make_smem_layout_b(
                    native_mma,
                    (self.mma_tiler[0], native_n, self.mma_tiler[2]),
                    self.smem_alloc_b_dtype,
                    self.num_ab_stage,
                )
                native_outer = cute.make_layout(
                    native_layout.outer.shape,
                    stride=(
                        *native_layout.outer.stride[:-1],
                        self.b_smem_layout_staged.outer.stride[-1],
                    ),
                )
                native_layout = cute.make_composed_layout(
                    native_layout.inner, native_layout.offset, native_outer
                )
                self.native_mmas += (native_mma,)
                self.native_b_smem_layouts += (native_layout,)

        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            self.num_ab_stage,
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            self.num_ab_stage,
        )

        self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.c_dtype,
            self.c_layout,
            self.epi_tile,
            self.num_c_stage,
        )

        # Overlap and double buffer accumulator when num_acc_stage == 1 for cta_tile_n = 256 case
        self.overlapping_accum = self.num_acc_stage == 1

        # Compute number of TMEM columns for SFA/SFB/Accumulator
        sf_atom_mn = 32
        self.num_sfa_tmem_cols = (
            self.cta_tile_shape_mnk[0] // sf_atom_mn
        ) * mma_inst_tile_k
        self.num_sfb_tmem_cols = (
            self.cta_tile_shape_mnk_sfb[1] // sf_atom_mn
        ) * mma_inst_tile_k
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        self.num_accumulator_tmem_cols = (
            self.cta_tile_shape_mnk[1] * self.num_acc_stage
            if not self.overlapping_accum
            else self.cta_tile_shape_mnk[1] * 2 - self.num_sf_tmem_cols
        )

        # Only when overlapping_accum is enabled, we need to release accumulator buffer early in epilogue
        self.iter_acc_early_release_in_epilogue = self.num_sf_tmem_cols // (
            self.epi_tile_n * (2 if self.fuse_situ else 1)
        )

        # Compute the number of tensor memory allocation columns
        self.num_tmem_alloc_cols = 512

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        sfa: cute.Tensor,
        sfb: cute.Tensor,
        output_scales: cute.Tensor,
        gather_indices: cute.Tensor,
        route_input_rows: cute.Tensor,
        output_row_offset: cute.Tensor,
        source_rows: cutlass.Int64,
        tile_idx_to_group_idx: cute.Tensor,
        num_non_exiting_tiles: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        epilogue_op: cutlass.Constexpr = lambda x: x,
    ):
        """Execute the GEMM operation in steps:
        - Setup static attributes before smem/grid/tma computation
        - Setup TMA load/store atoms and tensors
        - Compute grid size with regard to hardware constraints
        - Define shared storage for kernel
        - Launch the kernel synchronously

        :param a: Input tensor A
        :type a: cute.Tensor
        :param b: Input tensor B
        :type b: cute.Tensor
        :param c: Output tensor C
        :type c: cute.Tensor
        :param sfa: Scale factor tensor A
        :type sfa: cute.Tensor
        :param sfb: Scale factor tensor B
        :type sfb: cute.Tensor
        :param tile_idx_to_group_idx: Mapping from tile index to group ID, shape (permuted_m/cta_tile_m,) where
        cta_tile_m is the CTA tile M size
        :type tile_idx_to_group_idx: cute.Tensor
        :param num_non_exiting_tiles: Number of valid tiles (valid_m/cta_tile_m), shape (1,)
        :type num_non_exiting_tiles: cute.Tensor
        :param max_active_clusters: Maximum number of active clusters
        :type max_active_clusters: cutlass.Constexpr
        :param stream: CUDA stream for asynchronous execution
        :type stream: cuda.CUstream
        :param epilogue_op: Optional elementwise lambda function to apply to the output tensor
        :type epilogue_op: cutlass.Constexpr
        :raises TypeError: If input data types are incompatible with the MMA instruction.
        """
        # Setup static attributes before smem/grid/tma computation
        self.a_dtype: Type[cutlass.Numeric] = a.element_type
        self.b_dtype: Type[cutlass.Numeric] = b.element_type
        # MXF8F6F4 consumes FP4 in byte containers in shared memory. TMA
        # expands the packed global weights without changing their format.
        # FC2 puts the weights on A so routes occupy the MMA N dimension.
        self.c_dtype: Type[cutlass.Numeric] = c.element_type
        self.sf_dtype: Type[cutlass.Numeric] = sfa.element_type
        self.a_major_mode = utils.LayoutEnum.from_tensor(a).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(b).mma_major_mode()
        self.c_layout = utils.LayoutEnum.from_tensor(c)

        # Check if input data types are compatible with MMA instruction
        if cutlass.const_expr(
            self.a_dtype
            != (cutlass.Float4E2M1FN if self.swap_ab else cutlass.Float8E4M3FN)
            or self.b_dtype
            != (cutlass.Float8E4M3FN if self.swap_ab else cutlass.Float4E2M1FN)
            or self.sf_dtype != cutlass.Float8E8M0FNU
            or self.sf_vec_size != 32
        ):
            raise TypeError(
                "This port requires MXFP8/FP4 operands and E8M0 group-32 scales"
            )

        # Setup attributes that dependent on gemm inputs
        self._setup_attributes()

        # Setup sfa/sfb tensor by filling A/B tensor to scale factor atom layout
        # ((Atom_M, Rest_M),(Atom_K, Rest_K),RestL)
        sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(a.shape, self.sf_vec_size)
        sfa = cute.make_tensor(sfa.iterator, sfa_layout)

        # ((Atom_N, Rest_N),(Atom_K, Rest_K),RestL)
        sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(b.shape, self.sf_vec_size)
        sfb = cute.make_tensor(sfb.iterator, sfb_layout)

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mn,
        )

        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            cute.nvgpu.tcgen05.CtaGroup.ONE,
            self.mma_inst_shape_mn_sfb,
        )
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        gather_atom = None
        gather_coord = None
        if cutlass.const_expr(self.gather_a):
            gather_data = cute.make_tensor(
                a.iterator,
                cute.make_layout(
                    (source_rows, cute.size(a.shape[1])),
                    stride=(cute.size(a.shape[1]), 1),
                ),
            )
            gather_layout = cute.make_composed_layout(
                cute.make_swizzle(3, 4, 3),
                0,
                cute.make_layout((1, 128), stride=(128, 1)),
            )
            gather_atom, gather_coord = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), gather_data, gather_layout, (1, 128)
            )

        # Setup TMA load for A
        a_op = sm100_utils.cluster_shape_to_tma_atom_A(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=self.smem_alloc_a_dtype,
        )

        # Setup TMA load for B
        b_op = sm100_utils.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=self.smem_alloc_b_dtype,
        )

        native_tma_atoms_b = ()
        native_tma_tensors_b = ()
        if cutlass.const_expr(self.adaptive_n):
            for i in cutlass.range_constexpr(len(self.native_columns)):
                native_n = self.native_columns[i]
                native_stage_layout = cute.slice_(
                    self.native_b_smem_layouts[i], (None, None, None, 0)
                )
                atom, tensor = cute.nvgpu.make_tiled_tma_atom_B(
                    b_op,
                    b,
                    native_stage_layout,
                    (self.mma_tiler[0], native_n, self.mma_tiler[2]),
                    self.native_mmas[i],
                    self.cluster_layout_vmnk.shape,
                    internal_type=self.smem_alloc_b_dtype,
                )
                native_tma_atoms_b += (atom,)
                native_tma_tensors_b += (tensor,)

        # Setup TMA load for SFA
        sfa_op = sm100_utils.cluster_shape_to_tma_atom_A(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        sfa_smem_layout = cute.slice_(
            self.sfa_smem_layout_staged, (None, None, None, 0)
        )
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            sfa_op,
            sfa,
            sfa_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )

        # Setup TMA load for SFB
        sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        sfb_smem_layout = cute.slice_(
            self.sfb_smem_layout_staged, (None, None, None, 0)
        )
        tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            sfb,
            sfb_smem_layout,
            self.mma_tiler_sfb,
            tiled_mma_sfb,
            self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )

        if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192 and not self.swap_ab):
            x = tma_tensor_sfb.stride[0][1]
            y = cute.ceil_div(tma_tensor_sfb.shape[0][1], 4)

            new_shape = (
                (tma_tensor_sfb.shape[0][0], ((2, 2), y)),
                tma_tensor_sfb.shape[1],
                tma_tensor_sfb.shape[2],
            )
            # Use right multiplication for ScaledBasis (3 * x instead of x * 3)
            x_times_3 = 3 * x
            new_stride = (
                (tma_tensor_sfb.stride[0][0], ((x, x), x_times_3)),
                tma_tensor_sfb.stride[1],
                tma_tensor_sfb.stride[2],
            )
            tma_tensor_sfb_new_layout = cute.make_layout(new_shape, stride=new_stride)
            tma_tensor_sfb = cute.make_tensor(
                tma_tensor_sfb.iterator, tma_tensor_sfb_new_layout
            )

        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        sfa_copy_size = cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
        sfb_copy_size = cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        self.num_tma_load_bytes = (
            (a_copy_size if self.gather_a else a_copy_size + sfa_copy_size)
            + b_copy_size
            + sfb_copy_size
        ) * atom_thr_size

        if cutlass.const_expr(self.adaptive_n):
            for native_layout in self.native_b_smem_layouts:
                native_bytes = cute.size_in_bytes(
                    self.b_dtype, cute.slice_(native_layout, (None, None, None, 0))
                )
                self.native_tma_load_bytes += (
                    self.num_tma_load_bytes
                    + (native_bytes - b_copy_size) * atom_thr_size,
                )

        # Setup TMA store for C
        tma_atom_c = None
        tma_tensor_c = c
        if cutlass.const_expr(not self.fuse_situ):
            epi_smem_layout = cute.slice_(self.c_smem_layout_staged, (None, None, 0))
            tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                c,
                epi_smem_layout,
                self.epi_tile,
            )
        # Compute grid size
        grid_c = c
        if cutlass.const_expr(self.offset_output_rows):
            grid_c = cute.make_tensor(
                c.iterator,
                cute.make_ordered_layout(
                    (
                        cute.size(c.shape[0]),
                        cutlass.Int64(tile_idx_to_group_idx.shape[0])
                        * self.cta_tile_shape_mnk[1],
                        1,
                    ),
                    order=(0, 1, 2),
                ),
            )
        self.tile_sched_params, grid = self._compute_grid(
            grid_c,
            self.cta_tile_shape_mnk,
            self.cluster_shape_mn,
            max_active_clusters,
            self.raster_along_m,
        )

        self.buffer_align_bytes = 1024

        # Define shared storage for kernel
        @cute.struct
        class SharedStorage:
            # Keep ownership metadata at fixed offsets when tile passes reuse
            # this arena with different pipeline barrier counts.
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            # (bidx, bidy, bidz, valid)
            sInfo: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Int32, self.tile_info_size * self.num_tile_stage
                ],
                # 1 byte alignment
                1,
            ]
            sTranspose: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float32,
                    128 * 68 + 16 if self.fuse_situ and self.swap_ab else 1,
                ],
                self.buffer_align_bytes,
            ]
            a_ready_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64,
                self.num_ab_stage if self.gather_a and self.use_2cta_instrs else 1,
            ]
            a_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            ab_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tile_info_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.num_tile_stage * 2
            ]
            overlap_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            # (EPI_TILE_M, EPI_TILE_N, STAGE)
            sC: cute.struct.Align[
                cute.struct.MemRange[
                    self.c_dtype,
                    (
                        1
                        if self.fuse_situ
                        else cute.cosize(self.c_smem_layout_staged.outer)
                    ),
                ],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_M, MMA_K, STAGE)
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.smem_alloc_a_dtype,
                    cute.cosize(self.a_smem_layout_staged.outer),
                ],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_N, MMA_K, STAGE)
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.smem_alloc_b_dtype,
                    cute.cosize(self.b_smem_layout_staged.outer),
                ],
                self.buffer_align_bytes,
            ]
            # (granularity_m, repeat_m), (granularity_k, repeat_k), num_scale_stage)
            sSFA: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            # (granularity_n, repeat_n), (granularity_k, repeat_k), num_scale_stage)
            sSFB: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        args = (
            tiled_mma,
            tiled_mma_sfb,
            gather_atom,
            gather_coord,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            native_tma_atoms_b,
            native_tma_tensors_b,
            self.native_mmas,
            self.native_b_smem_layouts,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_c,
            tma_tensor_c,
            output_scales,
            gather_indices,
            route_input_rows,
            output_row_offset,
            a,
            sfa,
            source_rows,
            tile_idx_to_group_idx,
            num_non_exiting_tiles,
            self.cluster_layout_vmnk,
            self.cluster_layout_sfb_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.c_smem_layout_staged,
            self.epi_tile,
            self.tile_sched_params,
        )

        if cutlass.const_expr(self.combined_tiles):
            return args
        else:
            self.kernel(args, epilogue_op).launch(
                grid=grid,
                block=(self.threads_per_cta, 1, 1),
                cluster=(*self.cluster_shape_mn, 1),
                smem=self.shared_storage.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=self.enable_pdl,
            )

    @cute.kernel
    def kernel(self, args: tuple, epilogue_op: cutlass.Constexpr):
        self.device_pass(*args, epilogue_op)
        cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _load_k_tiles(
        self,
        tma_atom_a,
        tma_atom_b,
        tma_atom_sfa,
        tma_atom_sfb,
        tAgA_slice,
        tBgB_slice,
        tAgSFA_slice,
        tBgSFB_slice,
        tAsA,
        tBsB,
        tAsSFA,
        tBsSFB,
        ab_pipeline,
        ab_producer_state,
        peek_ab_empty_status,
        k_tile_cnt,
        expected_tx,
        a_full_mcast_mask,
        b_full_mcast_mask,
        sfa_full_mcast_mask,
        sfb_full_mcast_mask,
        native_desc,
        input_row,
        native_n,
        cta_v,
    ):
        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
            tAgA_k = tAgA_slice[(None, ab_producer_state.count)]
            tBgB_k = tBgB_slice[(None, ab_producer_state.count)]
            tAgSFA_k = tAgSFA_slice[(None, ab_producer_state.count)]
            tBgSFB_k = tBgSFB_slice[(None, ab_producer_state.count)]
            tAsA_pipe = tAsA[(None, ab_producer_state.index)]
            tBsB_pipe = tBsB[(None, ab_producer_state.index)]
            tAsSFA_pipe = tAsSFA[(None, ab_producer_state.index)]
            tBsSFB_pipe = tBsSFB[(None, ab_producer_state.index)]

            tma_bar = ab_pipeline.producer_get_barrier(ab_producer_state)

            # Conditionally wait for AB buffer empty
            ab_pipeline.producer_acquire(
                ab_producer_state, peek_ab_empty_status, expected_tx=expected_tx
            )

            # TMA load A/B
            if cutlass.const_expr(not self.gather_a):
                cute.copy(
                    tma_atom_a,
                    tAgA_k,
                    tAsA_pipe,
                    tma_bar_ptr=tma_bar,
                    mcast_mask=a_full_mcast_mask,
                )
            if cutlass.const_expr(self.adaptive_n and not self.is_b_mcast):
                with cute.arch.elect_one():
                    _copy_native_b(
                        native_desc,
                        tBsB_pipe.iterator,
                        tma_bar,
                        ab_producer_state.count * self.mma_tiler[2],
                        input_row
                        + cta_v * (native_n // (2 if self.use_2cta_instrs else 1)),
                        2 if self.use_2cta_instrs else 1,
                        self.b_major_mode == tcgen05.OperandMajorMode.MN,
                    )
            else:
                cute.copy(
                    tma_atom_b,
                    tBgB_k,
                    tBsB_pipe,
                    tma_bar_ptr=tma_bar,
                    mcast_mask=b_full_mcast_mask,
                )

            if cutlass.const_expr(not self.gather_a):
                cute.copy(
                    tma_atom_sfa,
                    tAgSFA_k,
                    tAsSFA_pipe,
                    tma_bar_ptr=tma_bar,
                    mcast_mask=sfa_full_mcast_mask,
                )
            cute.copy(
                tma_atom_sfb,
                tBgSFB_k,
                tBsSFB_pipe,
                tma_bar_ptr=tma_bar,
                mcast_mask=sfb_full_mcast_mask,
            )

            # Peek (try_wait) AB buffer empty for k_tile = prefetch_k_tile_cnt + k_tile + 1
            ab_producer_state.advance()
            peek_ab_empty_status = cutlass.Boolean(1)
            if ab_producer_state.count < k_tile_cnt:
                peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                    ab_producer_state
                )

        return ab_producer_state, peek_ab_empty_status

    @cute.jit
    def _consume_k_tiles(
        self,
        tiled_mma,
        tCtAcc,
        tCrA,
        tCrB,
        k_tile_cnt,
        ab_pipeline,
        ab_consumer_state,
        peek_ab_full_status,
        is_leader_cta,
        a_ready,
        a_pipeline,
        tiled_copy_s2t_sfa,
        tiled_copy_s2t_sfb,
        tCsSFA_compact_s2t,
        tCsSFB_compact_s2t,
        tCtSFA_compact_s2t,
        tCtSFB_compact_s2t,
        tCtSFA,
        tCtSFB_mma,
        native_n,
    ):
        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
        unroll = 2 if self.combined_tiles else 1
        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=unroll):
            # Set tensor memory buffer for current tile
            # (MMA, MMA_M, MMA_N)

            if is_leader_cta:
                # Conditionally wait for AB buffer full
                ab_pipeline.consumer_wait(ab_consumer_state, peek_ab_full_status)

                if cutlass.const_expr(self.gather_a):
                    if cutlass.const_expr(self.use_2cta_instrs):
                        a_ready.wait(ab_consumer_state.index, ab_consumer_state.phase)
                    else:
                        a_pipeline.consumer_wait(ab_consumer_state)

                #  Copy SFA/SFB from smem to tmem
                s2t_stage_coord = (
                    None,
                    None,
                    None,
                    None,
                    ab_consumer_state.index,
                )
                tCsSFA_compact_s2t_staged = tCsSFA_compact_s2t[s2t_stage_coord]
                tCsSFB_compact_s2t_staged = tCsSFB_compact_s2t[s2t_stage_coord]
                cute.copy(
                    tiled_copy_s2t_sfa,
                    tCsSFA_compact_s2t_staged,
                    tCtSFA_compact_s2t,
                )
                cute.copy(
                    tiled_copy_s2t_sfb,
                    tCsSFB_compact_s2t_staged,
                    tCtSFB_compact_s2t,
                )

                # tCtAcc += tCrA * tCrSFA * tCrB * tCrSFB
                num_kblocks = cute.size(tCrA, mode=[2])

                if cutlass.const_expr(self.adaptive_n):
                    # One elected lane issues the entire operand stage.
                    with cute.arch.elect_one():
                        for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
                            kblock_coord = (
                                None,
                                None,
                                kblock_idx,
                                ab_consumer_state.index,
                            )

                            sf_kblock_coord = (None, None, kblock_idx)
                            _runtime_scaled_mma(
                                tCtAcc.iterator,
                                tCrA[kblock_coord].iterator,
                                tCrB[kblock_coord].iterator,
                                tCtSFA[sf_kblock_coord].iterator,
                                tCtSFB_mma[sf_kblock_coord].iterator,
                                native_n,
                                (ab_consumer_state.count > 0) | (kblock_idx > 0),
                                self.swap_ab,
                                self.mma_tiler[0],
                                2 if self.use_2cta_instrs else 1,
                                self.a_major_mode == tcgen05.OperandMajorMode.MN,
                                self.b_major_mode == tcgen05.OperandMajorMode.MN,
                            )
                else:
                    for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
                        kblock_coord = (
                            None,
                            None,
                            kblock_idx,
                            ab_consumer_state.index,
                        )

                        # Set SFA/SFB tensor to tiled_mma
                        sf_kblock_coord = (None, None, kblock_idx)
                        tiled_mma.set(
                            tcgen05.Field.SFA,
                            tCtSFA[sf_kblock_coord].iterator,
                        )
                        tiled_mma.set(
                            tcgen05.Field.SFB,
                            tCtSFB_mma[sf_kblock_coord].iterator,
                        )

                        cute.gemm(
                            tiled_mma,
                            tCtAcc,
                            tCrA[kblock_coord],
                            tCrB[kblock_coord],
                            tCtAcc,
                        )
                        # Enable accumulate on tCtAcc after first kblock
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                # Async arrive AB buffer empty
                if cutlass.const_expr(self.gather_a):
                    a_pipeline.consumer_release(ab_consumer_state)
                ab_pipeline.consumer_release(ab_consumer_state)

            # Peek (try_wait) AB buffer full for k_tile = k_tile + 1
            ab_consumer_state.advance()
            peek_ab_full_status = cutlass.Boolean(1)
            if ab_consumer_state.count < k_tile_cnt:
                if is_leader_cta:
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(
                        ab_consumer_state
                    )

        return ab_consumer_state, peek_ab_full_status

    def mainloop_s2t_copy_and_partition(
        self,
        sSF: cute.Tensor,
        tSF: cute.Tensor,
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """
        Make tiledCopy for smem to tmem load for scale factor tensor, then use it to partition smem memory (source)
        and tensor memory (destination).

        :param sSF: The scale factor tensor in smem
        :type sSF: cute.Tensor
        :param tSF: The scale factor tensor in tmem
        :type tSF: cute.Tensor

        :return: A tuple containing (tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t) where:
            - tiled_copy_s2t: The tiled copy operation for smem to tmem load for scale factor tensor(s2t)
            - tCsSF_compact_s2t: The partitioned scale factor tensor in smem
            - tSF_compact_s2t: The partitioned scale factor tensor in tmem
        :rtype: Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]
        """
        # (MMA, MMA_MN, MMA_K, STAGE)
        tCsSF_compact = cute.filter_zeros(sSF)
        # (MMA, MMA_MN, MMA_K)
        tCtSF_compact = cute.filter_zeros(tSF)

        # Make S2T CopyAtom and tiledCopy
        copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(self.cta_group),
            self.sf_dtype,
        )
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)

        # ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K, STAGE)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        # ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K, STAGE)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(
            tiled_copy_s2t, tCsSF_compact_s2t_
        )
        # ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K)
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)

        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t

    # GPU device kernel
    @cute.jit
    def device_pass(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        gather_atom: object,
        gather_coord: object,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        native_tma_atoms_b: tuple,
        native_tma_tensors_b: tuple,
        native_mmas: tuple,
        native_b_smem_layouts: tuple,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        output_scales: cute.Tensor,
        gather_indices: cute.Tensor,
        route_input_rows: cute.Tensor,
        output_row_offset: cute.Tensor,
        source_a: cute.Tensor,
        source_sfa: cute.Tensor,
        source_rows: cutlass.Int64,
        tile_idx_to_group_idx: cute.Tensor,
        num_non_exiting_tiles: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout, None],
        epi_tile: cute.Tile,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        epilogue_op: cutlass.Constexpr,
    ):
        """
        GPU device kernel performing the Persistent batched GEMM computation.
        """
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        #
        # Prefetch tma desc
        #
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            if cutlass.const_expr(not self.fuse_situ):
                cpasync.prefetch_descriptor(tma_atom_c)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        #
        # Setup cta/thread coordinates
        #
        # Coords inside cluster
        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(
            cute.arch.block_idx_in_cluster()
        )
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )

        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )

        # Coord inside cta
        tidx, _, _ = cute.arch.thread_idx()

        #
        # Alloc and init: a+b full/empty, accumulator full/empty, tensor memory dealloc barrier
        #
        epi_tile = self.epi_tile
        storage = self.shared_storage(cute.arch.get_dyn_smem(cutlass.Int8, 1024))

        a_pipeline = None
        if cutlass.const_expr(self.gather_a):
            # CP-async arrivals signal completed loads; UMMA arrivals release
            # storage only after the tensor core has finished consuming it.
            full = pipeline.PipelineTmaUmma._make_sync_object(
                storage.a_mbar_ptr.data_ptr(),
                self.num_ab_stage,
                (
                    pipeline.PipelineOp.AsyncLoad,
                    pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
                ),
            )
            empty = pipeline.PipelineTmaUmma._make_sync_object(
                storage.a_mbar_ptr.data_ptr() + self.num_ab_stage,
                self.num_ab_stage,
                (
                    pipeline.PipelineOp.TCGen05Mma,
                    pipeline.CooperativeGroup(pipeline.Agent.Thread),
                ),
            )
            a_pipeline = pipeline.PipelineAsyncUmma(
                full,
                empty,
                self.num_ab_stage,
                None,
                (
                    pipeline.PipelineAsyncUmma._compute_peer_cta_mask(
                        cluster_layout_vmnk
                    )
                    if self.use_2cta_instrs
                    else None
                ),
                self.cta_group,
            )

        # A relay warp forwards each local CP-async completion to the
        # leading CTA while producers fill later stages. UMMA releases
        # the empty barriers for both CTAs after consuming their data.
        a_ready = None
        if cutlass.const_expr(self.gather_a and self.use_2cta_instrs):
            a_ready = pipeline.PipelineTmaUmma._make_sync_object(
                storage.a_ready_mbar_ptr.data_ptr(),
                self.num_ab_stage,
                (
                    pipeline.PipelineOp.AsyncThread,
                    pipeline.CooperativeGroup(pipeline.Agent.Thread, 2),
                ),
            )

        native_b_smem = ()
        if cutlass.const_expr(self.adaptive_n):
            for i in cutlass.range_constexpr(len(self.native_columns)):
                native_b_smem += (
                    storage.sB.get_tensor(
                        native_b_smem_layouts[i].outer,
                        swizzle=native_b_smem_layouts[i].inner,
                    ),
                )

        # Initialize mainloop ab_pipeline (barrier) and states
        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_tma_producer
        )
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        # Initialize acc_pipeline (barrier) and states
        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = (
            len(self.epilog_warp_id)
            * self.threads_per_warp
            * (2 if use_2cta_instrs else 1)
        )
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_acc_consumer_threads
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        overlap = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.overlap_mbar_ptr.data_ptr(),
            num_stages=1,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        # Initialize tile info pipeline (barrier) and states
        tile_info_pipeline_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.threads_per_warp * 1,
        )
        tile_info_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.threads_wo_sched,
        )
        tile_info_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.tile_info_mbar_ptr.data_ptr(),
            num_stages=self.num_tile_stage,
            producer_group=tile_info_pipeline_producer_group,
            consumer_group=tile_info_pipeline_consumer_group,
        )

        # Tensor memory dealloc barrier init
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr,
        )

        # Cluster arrive after barrier init
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_arrive_relaxed()

        #
        # Setup smem tensor A/B/C/Scale
        #
        # (EPI_TILE_M, EPI_TILE_N, STAGE)
        sC = storage.sC.get_tensor(
            c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner
        )
        # (MMA, MMA_M, MMA_K, STAGE)
        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        # (MMA, MMA_N, MMA_K, STAGE)
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        # (granularity_m, repeat_m), (granularity_k, repeat_k), num_scale_stage)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        # (granularity_n, repeat_n), (granularity_k, repeat_k), num_scale_stage)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        # (bidx, bidy, bidz, valid)
        info_layout = cute.make_layout(
            (self.tile_info_size, self.num_tile_stage), stride=(1, self.tile_info_size)
        )
        sInfo = storage.sInfo.get_tensor(info_layout)

        #
        # Compute multicast mask for A/B buffer full
        #
        a_full_mcast_mask = None
        b_full_mcast_mask = None
        sfa_full_mcast_mask = None
        sfb_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )
            sfa_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_sfb_vmnk, block_in_cluster_coord_sfb_vmnk, mcast_mode=1
            )

        #
        # Local_tile partition global tensors
        #
        # (bM, bK, loopM, loopK, loopL)
        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        # (bN, bK, loopN, loopK, loopL)
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )

        # (bM, bK, RestM, RestK, RestL)
        gSFA_mkl = cute.local_tile(
            mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )

        # (bN, bK, RestN, RestK, RestL)
        gSFB_nkl = cute.local_tile(
            mSFB_nkl,
            cute.slice_(self.mma_tiler_sfb, (0, None, None)),
            (None, None, None),
        )

        # (bM, bN, loopM, loopN, loopL)
        output_base_row = cutlass.Int64(0)
        if cutlass.const_expr(self.combined_tiles):
            output_base_row = cutlass.Int64(output_row_offset[0])
        if cutlass.const_expr(self.offset_output_rows and not self.fuse_situ):
            tma_output_row = output_base_row
            if cutlass.const_expr(not self.combined_tiles):
                tma_output_row = cutlass.Int64(output_row_offset[0])
            mC_mnl = cute.domain_offset((0, tma_output_row, 0), mC_mnl)
        gC_mnl = cute.local_tile(
            mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )
        k_tile_cnt = cutlass.Int32(cute.size(gA_mkl, mode=[3]))

        #
        # Partition global tensor for TiledMMA_A/B/C
        #
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)
        # (MMA, MMA_M, MMA_K, loopM, loopK, loopL)
        tCgA = thr_mma.partition_A(gA_mkl)
        # (MMA, MMA_N, MMA_K, loopN, loopK, loopL)
        tCgB = thr_mma.partition_B(gB_nkl)
        # (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        # (MMA, MMA_N, MMA_K, RestN, RestK, RestL)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        # (MMA, MMA_M, MMA_N, loopM, loopN, loopL)
        tCgC = thr_mma.partition_C(gC_mnl)

        #
        # Partition global/shared tensor for TMA load A/B
        #
        # TMA load A partition_S/D
        a_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
        )
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), loopM, loopK, loopL)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        # TMA load B partition_S/D
        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), loopM, loopK, loopL)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )

        #  TMA load SFA partition_S/D
        sfa_cta_layout = a_cta_layout
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestM, RestK, RestL)

        tAsSFA, tAgSFA = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfa,
            block_in_cluster_coord_vmnk[2],
            sfa_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(tCgSFA, 0, 3),
        )

        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)

        # TMA load SFB partition_S/D
        sfb_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape
        )
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestN, RestK, RestL)
        tBsSFB, tBgSFB = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfb,
            block_in_cluster_coord_sfb_vmnk[1],
            sfb_cta_layout,
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        #
        # Partition shared/tensor memory tensor for TiledMMA_A/B/C
        #
        # (MMA, MMA_M, MMA_K, STAGE)
        tCrA = tiled_mma.make_fragment_A(sA)
        # (MMA, MMA_N, MMA_K, STAGE)
        tCrB = tiled_mma.make_fragment_B(sB)
        # (MMA, MMA_M, MMA_N)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])

        # The combined 256-row variant places stages at columns 0 and 240.
        # Only their 16-column intersection needs an extra ownership barrier.
        if cutlass.const_expr(self.combined_tiles or self.overlapping_accum):
            num_acc_stage_overlapped = 2
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, num_acc_stage_overlapped)
            )
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_fake = cute.make_tensor(
                tCtAcc_fake.iterator,
                cute.make_layout(
                    tCtAcc_fake.shape,
                    stride=(
                        tCtAcc_fake.stride[0],
                        tCtAcc_fake.stride[1],
                        tCtAcc_fake.stride[2],
                        (240 if self.combined_tiles else 256 - self.num_sf_tmem_cols)
                        * tCtAcc_fake.stride[0][1],
                    ),
                ),
            )
        else:
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, self.num_acc_stage)
            )

        #
        # Cluster wait before tensor memory alloc
        #
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_wait()
        else:
            self.cta_sync_barrier.arrive_and_wait()

        cute.arch.griddepcontrol_wait()

        #
        # Specialized Schedule warp
        #
        if warp_idx == self.sched_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.num_regs_sched_warps)
            #
            # Persistent tile scheduling loop
            #
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            # First tile
            work_tile = tile_sched.initial_work_tile_info()

            tile_info_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_tile_stage
            )

            num_valid_tiles = num_non_exiting_tiles[0]

            has_live_work = cutlass.Boolean(True)
            while work_tile.is_valid_tile and has_live_work:
                cur_tile_coord = work_tile.tile_idx
                if cutlass.const_expr(not self.swap_ab):
                    route_tile = cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape)
                else:
                    route_tile = cur_tile_coord[1]
                valid = route_tile < num_valid_tiles
                if cutlass.const_expr(self.raster_along_m == self.swap_ab):
                    has_live_work = valid
                if valid:
                    if cutlass.const_expr(self.combined_tiles):
                        packed = tile_idx_to_group_idx[route_tile]
                        expert_idx = packed >> 9
                        live_rows = packed & 511
                        native_n = cute.max(
                            self.native_columns[0], (live_rows + 15) & -16
                        )
                    else:
                        live_rows = cutlass.Int32(0)
                        expert_idx = tile_idx_to_group_idx[route_tile]
                        native_n = cutlass.Int32(self.cta_tile_shape_mnk[1])
                        if cutlass.const_expr(self.adaptive_n):
                            native_n = cutlass.Int32(self.native_columns[0])
                            if cutlass.const_expr(len(self.native_columns) > 1):
                                # Probe the padding boundaries in parallel instead
                                # of issuing dependent scalar loads for each width.
                                lane = cute.arch.lane_idx()
                                step = self.native_columns[1] - self.native_columns[0]
                                base = cutlass.Int64(route_input_rows[route_tile])
                                token = cutlass.Int32(-1)
                                probe_row = base + self.native_columns[0] + lane * step
                                # The final route tile can extend past source storage.
                                if (
                                    lane < len(self.native_columns) - 1
                                    and probe_row < source_rows
                                ):
                                    token = gather_indices[probe_row]
                                candidate = cutlass.Uint32(self.native_columns[0])
                                if token >= 0:
                                    candidate = cutlass.Uint32(
                                        self.native_columns[0] + (lane + 1) * step
                                    )
                                native_n = cutlass.Int32(
                                    cute.arch.warp_redux_sync(candidate, "umax")
                                )
                    tile_info_pipeline.producer_acquire(tile_info_producer_state)
                    with cute.arch.elect_one():
                        sInfo[(0, tile_info_producer_state.index)] = cur_tile_coord[0]
                        sInfo[(1, tile_info_producer_state.index)] = cur_tile_coord[1]
                        sInfo[(2, tile_info_producer_state.index)] = expert_idx
                        sInfo[(3, tile_info_producer_state.index)] = cutlass.Int32(1)
                        sInfo[(4, tile_info_producer_state.index)] = native_n
                        if cutlass.const_expr(self.combined_tiles):
                            sInfo[(5, tile_info_producer_state.index)] = live_rows
                    cute.arch.fence_proxy("async.shared", space="cta")
                    barrier_cta_sync(
                        self.sched_sync_barrier.barrier_id,
                        thread_count=self.sched_sync_barrier.num_threads,
                    )
                    tile_info_pipeline.producer_commit(tile_info_producer_state)
                    tile_info_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            tile_info_pipeline.producer_acquire(tile_info_producer_state)
            with cute.arch.elect_one():
                sInfo[(0, tile_info_producer_state.index)] = work_tile.tile_idx[0]
                sInfo[(1, tile_info_producer_state.index)] = work_tile.tile_idx[1]
                sInfo[(2, tile_info_producer_state.index)] = -1
                sInfo[(3, tile_info_producer_state.index)] = cutlass.Int32(0)
                sInfo[(4, tile_info_producer_state.index)] = cutlass.Int32(0)
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            barrier_cta_sync(
                self.sched_sync_barrier.barrier_id,
                thread_count=self.sched_sync_barrier.num_threads,
            )
            tile_info_pipeline.producer_commit(tile_info_producer_state)
            tile_info_producer_state.advance()
            tile_info_pipeline.producer_tail(tile_info_producer_state)

        #
        # Specialized TMA load warp
        #
        if warp_idx == self.tma_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.num_regs_uniform_warps)
            #
            # Persistent tile scheduling loop
            #
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            # First tile
            work_tile = tile_sched.initial_work_tile_info()

            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )

            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )

            # Get the first tile info
            tile_info = cute.make_rmem_tensor((self.tile_info_size,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(self.tile_info_size, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            while is_valid_tile:
                mma_tile_coord_mnl = (
                    tile_info[0] // cute.size(tiled_mma.thr_id.shape),
                    tile_info[1],
                    tile_info[2],
                )
                #
                # Slice to per mma tile index
                #
                # ((atom_v, rest_v), loopK)
                a_group = (
                    mma_tile_coord_mnl[2] if cutlass.const_expr(self.swap_ab) else 0
                )
                b_group = (
                    0 if cutlass.const_expr(self.swap_ab) else mma_tile_coord_mnl[2]
                )
                tAgA_slice = tAgA[(None, mma_tile_coord_mnl[0], None, a_group)]
                input_row = cutlass.Int64(0)
                if cutlass.const_expr(not self.swap_ab):
                    tBgB_slice = tBgB[(None, mma_tile_coord_mnl[1], None, b_group)]
                    tAgSFA_slice = tAgSFA[(None, mma_tile_coord_mnl[0], None, a_group)]
                    slice_n = mma_tile_coord_mnl[1]
                    if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                        slice_n = slice_n // 2
                    tBgSFB_slice = tBgSFB[(None, slice_n, None, b_group)]
                else:
                    if cutlass.const_expr(self.combined_tiles):
                        # Every region packs equal-size tiles contiguously.
                        input_row = (
                            output_base_row
                            + cutlass.Int64(mma_tile_coord_mnl[1])
                            * self.cta_tile_shape_mnk[1]
                        )
                    else:
                        input_row = cutlass.Int64(
                            route_input_rows[mma_tile_coord_mnl[1]]
                        )
                    real_b = cute.domain_offset((input_row, 0, 0), mB_nkl)
                    local_b = cute.local_tile(
                        real_b,
                        cute.slice_(self.mma_tiler, (0, None, None)),
                        (None, None, None),
                    )
                    part_b = thr_mma.partition_B(local_b)
                    _, global_b = cpasync.tma_partition(
                        tma_atom_b,
                        block_in_cluster_coord_vmnk[1],
                        b_cta_layout,
                        cute.group_modes(sB, 0, 3),
                        cute.group_modes(part_b, 0, 3),
                    )
                    tBgB_slice = global_b[(None, 0, None, 0)]
                    tAgSFA_slice = tAgSFA[(None, mma_tile_coord_mnl[0], None, a_group)]
                    # Align SFB loads to enclosing 128-row atoms. UMMA selects
                    # the upper half when the input-row offset lands there.
                    scale_row = input_row // 128 * 128
                    real_sf = cute.domain_offset((scale_row, 0, 0), mSFB_nkl)
                    local_sf = cute.local_tile(
                        real_sf,
                        cute.slice_(self.mma_tiler_sfb, (0, None, None)),
                        (None, None, None),
                    )
                    part_sf = thr_mma_sfb.partition_B(local_sf)
                    _, global_sf = cpasync.tma_partition(
                        tma_atom_sfb,
                        block_in_cluster_coord_sfb_vmnk[1],
                        sfb_cta_layout,
                        cute.group_modes(sSFB, 0, 3),
                        cute.group_modes(part_sf, 0, 3),
                    )
                    tBgSFB_slice = cute.filter_zeros(global_sf)[(None, 0, None, 0)]

                # Select the input map once per tile, keeping one K loop.
                # Multicast retains CuTe's cluster partitioning.
                native_desc = cutlass.Int64(0)
                native_b_sources = ()
                native_b_destinations = ()
                expected_tx = cutlass.Int32(self.num_tma_load_bytes)
                if cutlass.const_expr(self.adaptive_n):
                    if cutlass.const_expr(self.is_b_mcast):
                        for i in cutlass.range_constexpr(len(self.native_columns)):
                            native_n = self.native_columns[i]
                            native_b = cute.domain_offset(
                                (input_row, 0, 0), native_tma_tensors_b[i]
                            )
                            local_b = cute.local_tile(
                                native_b,
                                (native_n, self.mma_tiler[2]),
                                (None, None, None),
                            )
                            native_thr_mma = native_mmas[i].get_slice(mma_tile_coord_v)
                            native_part_b = native_thr_mma.partition_B(local_b)
                            local_dest, local_source = cpasync.tma_partition(
                                native_tma_atoms_b[i],
                                block_in_cluster_coord_vmnk[1],
                                b_cta_layout,
                                cute.group_modes(native_b_smem[i], 0, 3),
                                cute.group_modes(native_part_b, 0, 3),
                            )
                            native_b_sources += (local_source[(None, 0, None, 0)],)
                            native_b_destinations += (local_dest,)
                            if tile_info[4] == native_n:
                                expected_tx = cutlass.Int32(
                                    self.native_tma_load_bytes[i]
                                )

                    else:
                        for i in cutlass.range_constexpr(len(self.native_columns)):
                            if tile_info[4] == self.native_columns[i]:
                                native_desc = _descriptor_address(
                                    native_tma_atoms_b[i],
                                    storage.ab_mbar_ptr.data_ptr(),
                                )
                        # B is FP8; the two CTAs together load N*K bytes.
                        expected_tx += (
                            tile_info[4] - self.cta_tile_shape_mnk[1]
                        ) * self.mma_tiler[2]

                # Peek (try_wait) AB buffer empty for k_tile = prefetch_k_tile_cnt
                ab_producer_state.reset_count()
                peek_ab_empty_status = cutlass.Boolean(1)
                if ab_producer_state.count < k_tile_cnt:
                    peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                        ab_producer_state
                    )
                #
                # Tma load loop
                #
                if cutlass.const_expr(self.adaptive_n and self.is_b_mcast):
                    for i in cutlass.range_constexpr(len(self.native_columns)):
                        if tile_info[4] == self.native_columns[i]:
                            ab_producer_state, peek_ab_empty_status = (
                                self._load_k_tiles(
                                    tma_atom_a,
                                    native_tma_atoms_b[i],
                                    tma_atom_sfa,
                                    tma_atom_sfb,
                                    tAgA_slice,
                                    native_b_sources[i],
                                    tAgSFA_slice,
                                    tBgSFB_slice,
                                    tAsA,
                                    native_b_destinations[i],
                                    tAsSFA,
                                    tBsSFB,
                                    ab_pipeline,
                                    ab_producer_state,
                                    peek_ab_empty_status,
                                    k_tile_cnt,
                                    expected_tx,
                                    a_full_mcast_mask,
                                    b_full_mcast_mask,
                                    sfa_full_mcast_mask,
                                    sfb_full_mcast_mask,
                                    native_desc,
                                    input_row,
                                    tile_info[4],
                                    mma_tile_coord_v,
                                )
                            )
                else:
                    ab_producer_state, peek_ab_empty_status = self._load_k_tiles(
                        tma_atom_a,
                        tma_atom_b,
                        tma_atom_sfa,
                        tma_atom_sfb,
                        tAgA_slice,
                        tBgB_slice,
                        tAgSFA_slice,
                        tBgSFB_slice,
                        tAsA,
                        tBsB,
                        tAsSFA,
                        tBsSFB,
                        ab_pipeline,
                        ab_producer_state,
                        peek_ab_empty_status,
                        k_tile_cnt,
                        expected_tx,
                        a_full_mcast_mask,
                        b_full_mcast_mask,
                        sfa_full_mcast_mask,
                        sfb_full_mcast_mask,
                        native_desc,
                        input_row,
                        tile_info[4],
                        mma_tile_coord_v,
                    )

                #
                # Advance to next tile
                #
                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(self.tile_info_size, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy(
                    "async.shared",
                    space="cta",
                )
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            #
            # Wait A/B buffer empty
            #
            ab_pipeline.producer_tail(ab_producer_state)

        if cutlass.const_expr(self.gather_a and self.use_2cta_instrs):
            if warp_idx == self.relay_warp_id:
                cute.arch.warpgroup_reg_dealloc(self.num_regs_uniform_warps)
                state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_ab_stage
                )
                info_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_tile_stage
                )
                info = cute.make_rmem_tensor((self.tile_info_size,), cutlass.Int32)
                tile_info_pipeline.consumer_wait(info_state)
                for j in cutlass.range_constexpr(self.tile_info_size):
                    info[j] = sInfo[(j, info_state.index)]
                tile_info_pipeline.consumer_release(info_state)
                info_state.advance()
                leading = pipeline.PipelineAsyncUmma._compute_leading_cta_rank(2)
                while info[3] == 1:
                    for kt in cutlass.range(k_tile_cnt):
                        a_pipeline.consumer_wait(state)
                        with cute.arch.elect_one():
                            a_ready.arrive(state.index, leading)
                        state.advance()
                    tile_info_pipeline.consumer_wait(info_state)
                    for j in cutlass.range_constexpr(self.tile_info_size):
                        info[j] = sInfo[(j, info_state.index)]
                    tile_info_pipeline.consumer_release(info_state)
                    info_state.advance()

        if cutlass.const_expr(self.gather_a):
            if warp_idx >= self.first_gather_warp_id:
                cute.arch.warpgroup_reg_dealloc(96)
                thread = tidx - self.first_gather_warp_id * 32
                input_policy = _input_cache_policy()
                scale_copy_atom = cute.make_copy_atom(
                    cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS),
                    cutlass.Uint32,
                    num_bits_per_copy=32,
                )
                scale_source_ptr = cute.recast_ptr(
                    source_sfa.iterator, dtype=cutlass.Uint32
                )
                producer = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_ab_stage
                )
                info_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_tile_stage
                )
                info = cute.make_rmem_tensor((self.tile_info_size,), cutlass.Int32)
                tile_info_pipeline.consumer_wait(info_state)
                for j in cutlass.range_constexpr(self.tile_info_size):
                    info[j] = sInfo[(j, info_state.index)]
                tile_info_pipeline.consumer_release(info_state)
                info_state.advance()
                while info[3] == 1:
                    # Consecutive lanes write consecutive scale words. The
                    # logical row order would send four lanes to each bank.
                    scale_local_row = (thread % 4) * 32 + thread // 4
                    scale_row = cutlass.Int64(info[0]) * 128 + scale_local_row
                    scale_token = gather_indices[scale_row]
                    gather_tokens = cute.make_rmem_tensor((32,), cutlass.Int32)
                    gather_base = (
                        cutlass.Int64(info[0]) * 128
                        + (warp_idx - self.first_gather_warp_id) * 32
                    )
                    gather_source = cute.make_tensor(
                        (gather_indices.iterator + gather_base).align(16),
                        cute.make_layout((32,)),
                    )
                    cute.autovec_copy(gather_source, gather_tokens)
                    for kt in cutlass.range(k_tile_cnt):
                        a_pipeline.producer_acquire(producer)
                        with cute.arch.elect_one():
                            for group in cutlass.range_constexpr(8):
                                gg = (warp_idx - self.first_gather_warp_id) * 8 + group
                                row = cutlass.Int64(info[0]) * 128 + gg * 4
                                _gather4(
                                    gather_atom,
                                    storage.sA.data_ptr()
                                    + cutlass.Int64(producer.index) * 16384
                                    + gg * 512,
                                    ab_pipeline.producer_get_barrier(producer),
                                    kt * 128,
                                    gather_tokens[group * 4],
                                    gather_tokens[group * 4 + 1],
                                    gather_tokens[group * 4 + 2],
                                    gather_tokens[group * 4 + 3],
                                    2 if self.use_2cta_instrs else 1,
                                    input_policy,
                                )
                        # One scale word per thread fills the complete scale
                        # tile. Both copies share the activation completion
                        # barrier, so UMMA cannot release either storage early.
                        scale_offset = (
                            cutlass.Int64(scale_token)
                            * (cute.size(mA_mkl.shape[1]) // 128)
                            + kt
                        )
                        scale_source = cute.make_tensor(
                            (scale_source_ptr + scale_offset).align(4),
                            cute.make_layout((1,)),
                        )
                        scale_smem_offset = sfa_smem_layout_staged(
                            (((scale_local_row, 0), (0, 0)), 0, 0, producer.index)
                        )
                        scale_destination = cute.make_tensor(
                            cute.recast_ptr(
                                storage.sSFA.data_ptr() + scale_smem_offset,
                                dtype=cutlass.Uint32,
                            ).align(4),
                            cute.make_layout((1,)),
                        )
                        scale_pred = cute.make_rmem_tensor((1,), cutlass.Boolean)
                        scale_pred[0] = (scale_token >= 0) & (scale_token < source_rows)
                        cute.copy_atom_call(
                            scale_copy_atom,
                            scale_source,
                            scale_destination,
                            pred=scale_pred,
                        )
                        a_pipeline.producer_commit(producer)
                        producer.advance()
                    tile_info_pipeline.consumer_wait(info_state)
                    for j in cutlass.range_constexpr(self.tile_info_size):
                        info[j] = sInfo[(j, info_state.index)]
                    tile_info_pipeline.consumer_release(info_state)
                    info_state.advance()
                a_pipeline.producer_tail(producer)

        #
        # Specialized MMA warp
        #
        if warp_idx == self.mma_warp_id:
            #
            # Bar sync for retrieve tensor memory ptr from shared mem
            #
            barrier_cta_sync(
                self.tmem_alloc_barrier.barrier_id,
                thread_count=self.tmem_alloc_barrier.num_threads,
            )

            #
            # Retrieving tensor memory ptr and make accumulator tensor
            #
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            native_crb = ()
            if cutlass.const_expr(self.adaptive_n):
                for i in cutlass.range_constexpr(len(self.native_columns)):
                    native_crb += (native_mmas[i].make_fragment_B(native_b_smem[i]),)

            # Make SFA tmem tensor
            sfa_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + tcgen05.find_tmem_tensor_col_offset(tCtAcc_base),
                dtype=self.sf_dtype,
            )
            # (MMA, MMA_M, MMA_K)
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)

            # Make SFB tmem tensor
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr
                + tcgen05.find_tmem_tensor_col_offset(tCtAcc_base)
                + tcgen05.find_tmem_tensor_col_offset(tCtSFA),
                dtype=self.sf_dtype,
            )
            # (MMA, MMA_N, MMA_K)
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)

            # Partition for S2T copy of SFA/SFB
            #
            (
                tiled_copy_s2t_sfa,
                tCsSFA_compact_s2t,
                tCtSFA_compact_s2t,
            ) = self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            (
                tiled_copy_s2t_sfb,
                tCsSFB_compact_s2t,
                tCtSFB_compact_s2t,
            ) = self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)

            #
            # Persistent tile scheduling loop
            #
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            ab_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )

            overlap_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, 1
            )

            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )

            # Get the first tile info from pipeline (scheduler has filtered out tiles >= num_non_exiting_tiles)
            tile_info = cute.make_rmem_tensor((self.tile_info_size,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(self.tile_info_size, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            while is_valid_tile:
                # Peek (try_wait) AB buffer full for k_tile = 0
                ab_consumer_state.reset_count()
                peek_ab_full_status = cutlass.Boolean(1)
                if ab_consumer_state.count < k_tile_cnt and is_leader_cta:
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(
                        ab_consumer_state
                    )

                # Peek (try_wait) Acc buffer empty for k_tile = 0
                acc_producer_state.reset_count()
                peek_acc_empty_status = cutlass.Boolean(1)
                if ab_consumer_state.count < k_tile_cnt and is_leader_cta:
                    peek_acc_empty_status = acc_pipeline.producer_try_acquire(
                        acc_producer_state
                    )

                mma_tile_coord_mnl = (
                    tile_info[0] // cute.size(tiled_mma.thr_id.shape),
                    tile_info[1],
                    tile_info[2],
                )

                # Get accumulator stage index
                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_index = acc_producer_state.phase ^ 1
                else:
                    acc_stage_index = acc_producer_state.index

                uses_shared_columns = (
                    self.combined_tiles
                    and self.cta_tile_shape_mnk[1] == 256
                    and ((acc_stage_index != 0) | (tile_info[4] > 240))
                )
                if is_leader_cta and uses_shared_columns:
                    overlap.producer_acquire(overlap_producer_state)
                    overlap_producer_state.advance()
                tCtAcc = tCtAcc_base[(None, None, None, acc_stage_index)]

                tCtSFB_mma = tCtSFB
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
                    # If this is an ODD tile, shift the TMEM start address for cta_tile_shape_n=192 case by two words
                    # (ignores first 64 columns of SFB)
                    # The combined regions start on full scale atoms, so
                    # their half-atom selector follows the region-local tile index.
                    if cutlass.const_expr(self.swap_ab and not self.combined_tiles):
                        odd_scale_atom = (
                            route_input_rows[mma_tile_coord_mnl[1]] % 128 == 64
                        )
                    else:
                        odd_scale_atom = mma_tile_coord_mnl[1] % 2 == 1
                    offset = cutlass.Int32(2) if odd_scale_atom else cutlass.Int32(0)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr
                        + tcgen05.find_tmem_tensor_col_offset(tCtAcc_base)
                        + tcgen05.find_tmem_tensor_col_offset(tCtSFA)
                        + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                    # Input groups and global tile indices can have different
                    # parity: each expert's input starts on a 128-row atom.
                    if cutlass.const_expr(self.swap_ab and not self.combined_tiles):
                        scale_half = (route_input_rows[mma_tile_coord_mnl[1]] // 64) % 2
                    else:
                        scale_half = mma_tile_coord_mnl[1] % 2
                    offset = cutlass.Int32(scale_half * 2)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr
                        + tcgen05.find_tmem_tensor_col_offset(tCtAcc_base)
                        + tcgen05.find_tmem_tensor_col_offset(tCtSFA)
                        + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                    #
                # Wait for accumulator buffer empty
                #
                if is_leader_cta:
                    acc_pipeline.producer_acquire(
                        acc_producer_state, peek_acc_empty_status
                    )
                #
                # Mma mainloop
                #

                #
                # Reset the ACCUMULATE field for each tile
                #
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                ab_consumer_state, peek_ab_full_status = self._consume_k_tiles(
                    tiled_mma,
                    tCtAcc,
                    tCrA,
                    tCrB,
                    k_tile_cnt,
                    ab_pipeline,
                    ab_consumer_state,
                    peek_ab_full_status,
                    is_leader_cta,
                    a_ready,
                    a_pipeline,
                    tiled_copy_s2t_sfa,
                    tiled_copy_s2t_sfb,
                    tCsSFA_compact_s2t,
                    tCsSFB_compact_s2t,
                    tCtSFA_compact_s2t,
                    tCtSFB_compact_s2t,
                    tCtSFA,
                    tCtSFB_mma,
                    tile_info[4],
                )

                #
                # Async arrive accumulator buffer full(each kblock)
                #
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)

                # Peek (try_wait) Acc buffer empty for k_tile = k_tile + 1
                acc_producer_state.advance()
                if acc_producer_state.count < k_tile_cnt:
                    if is_leader_cta:
                        peek_acc_empty_status = acc_pipeline.producer_try_acquire(
                            acc_producer_state
                        )

                #
                # Advance to next tile
                #
                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(self.tile_info_size, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy(
                    "async.shared",
                    space="cta",
                )
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            #
            # Wait for accumulator buffer empty
            #
            acc_pipeline.producer_tail(acc_producer_state)

        #
        # Specialized epilogue warps
        #
        if warp_idx < self.mma_warp_id:
            cute.arch.warpgroup_reg_alloc(self.num_regs_epilogue_warps)
            #
            # Alloc tensor memory buffer
            #
            tmem.allocate(self.num_tmem_alloc_cols)

            #
            # Bar sync for retrieve tensor memory ptr from shared memory
            #
            barrier_cta_sync(
                self.tmem_alloc_barrier.barrier_id,
                thread_count=self.tmem_alloc_barrier.num_threads,
            )

            #
            # Retrieving tensor memory ptr and make accumulator tensor
            #
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            #
            # Partition for epilogue
            #
            epi_tidx = tidx % 128
            (
                tiled_copy_t2r,
                tTR_tAcc_base,
                tTR_rAcc,
            ) = self.epilog_tmem_copy_and_partition(
                epi_tidx, tCtAcc_base, tCgC, epi_tile, use_2cta_instrs
            )

            if cutlass.const_expr(not self.fuse_situ):
                tTR_rC = None
                tiled_copy_r2s = None
                tRS_rC = None
                tRS_sC = None
                bSG_sC = None
                bSG_gC_partitioned = None
                tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
                tiled_copy_r2s, tRS_rC, tRS_sC = self.epilog_smem_copy_and_partition(
                    tiled_copy_t2r, tTR_rC, epi_tidx, sC
                )
                (
                    tma_atom_c,
                    bSG_sC,
                    bSG_gC_partitioned,
                ) = self.epilog_gmem_copy_and_partition(
                    epi_tidx, tma_atom_c, tCgC, epi_tile, sC
                )

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )

            overlap_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, 1
            )

            if cutlass.const_expr(not self.fuse_situ):
                c_pipeline = None
                # Threads/warps participating in tma store pipeline
                c_producer_group = pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    32 * len(self.epilog_warp_id),
                )
                c_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=self.num_c_stage,
                    producer_group=c_producer_group,
                )

            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )

            # Get the first tile info
            tile_info = cute.make_rmem_tensor((self.tile_info_size,), cutlass.Int32)

            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(self.tile_info_size, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            num_prev_subtiles = cutlass.Int32(0)

            while is_valid_tile:
                mma_tile_coord_mnl = (
                    tile_info[0] // cute.size(tiled_mma.thr_id.shape),
                    tile_info[1],
                    tile_info[2],
                )
                valid_subtiles = cutlass.Int32(-1)
                # Subtiles at least as wide as the minimum native MMA width
                # share its padding boundary. Only finer stores need probes.
                if cutlass.const_expr(
                    self.mask_padding
                    and not (
                        self.adaptive_n and self.epi_tile_n >= self.native_columns[0]
                    )
                ):
                    input_base = cutlass.Int64(route_input_rows[mma_tile_coord_mnl[1]])
                    probes = cute.make_rmem_tensor(
                        (self.cta_tile_shape_mnk[1] // self.epi_tile_n,), cutlass.Int32
                    )
                    for probe in cutlass.range_constexpr(
                        self.cta_tile_shape_mnk[1] // self.epi_tile_n
                    ):
                        probes[probe] = cutlass.Int32(-1)
                        input_row = input_base + probe * self.epi_tile_n
                        if input_row < source_rows:
                            probes[probe] = gather_indices[input_row]
                    valid_subtiles = cutlass.Int32(0)
                    for probe in cutlass.range_constexpr(
                        self.cta_tile_shape_mnk[1] // self.epi_tile_n
                    ):
                        valid_subtiles = valid_subtiles | (
                            cutlass.Int32(probes[probe] >= 0) << probe
                        )
                # Fetch validity before the accumulator wait. Padding
                # still participates in TMEM loads and pipeline releases.
                live_row = cutlass.Boolean(True)
                if cutlass.const_expr(self.gather_a):
                    live_row = (
                        gather_indices[cutlass.Int64(tile_info[0]) * 128 + epi_tidx]
                        >= 0
                    )
                #
                # Slice to per mma tile index
                #
                if cutlass.const_expr(not self.fuse_situ):
                    bSG_gC = None
                    # ((ATOM_V, REST_V), EPI_M, EPI_N)
                    bSG_gC = bSG_gC_partitioned[
                        (
                            None,
                            None,
                            None,
                            mma_tile_coord_mnl[0],
                            mma_tile_coord_mnl[1],
                            0,
                        )
                    ]

                # Get accumulator stage index
                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_index = acc_consumer_state.phase
                    reverse_subtile = (
                        cutlass.Boolean(True)
                        if acc_stage_index == 0
                        else cutlass.Boolean(False)
                    )
                else:
                    acc_stage_index = acc_consumer_state.index

                uses_shared_columns = (
                    self.combined_tiles
                    and self.cta_tile_shape_mnk[1] == 256
                    and ((acc_stage_index != 0) | (tile_info[4] > 240))
                )
                if cutlass.const_expr(self.combined_tiles):
                    reverse_subtile = (acc_stage_index == 0) & uses_shared_columns
                # Set tensor memory buffer for current tile
                # (T2R, T2R_M, T2R_N, EPI_M, EPI_M)
                tTR_tAcc = tTR_tAcc_base[
                    (None, None, None, None, None, acc_stage_index)
                ]

                #
                # Wait for accumulator buffer full
                #
                acc_pipeline.consumer_wait(acc_consumer_state)

                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                if cutlass.const_expr(not self.fuse_situ):
                    bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))

                #
                # Store accumulator to global memory in subtiles
                #
                subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])

                if cutlass.const_expr(self.fuse_situ and self.swap_ab):
                    # Transpose so each thread owns 32 output features.
                    # Padding separates paired feature groups while allowing
                    # four adjacent FP32 values per shared-memory store.
                    scratch = storage.sTranspose.get_tensor(
                        cute.make_layout((128 * 68 + 16,))
                    )
                    up_reg = cute.make_rmem_tensor((32,), cutlass.Float32)
                    gate_reg = cute.make_rmem_tensor((32,), cutlass.Float32)
                    output_width = cute.assume(cute.size(mC_mnl.shape[0]) // 2, 128)
                    output_ptr = cute.recast_ptr(
                        mC_mnl.iterator, dtype=cutlass.Float8E4M3FN
                    )
                    column = cutlass.Int64(tile_info[0]) * 64 + (epi_tidx % 2) * 32
                    for group_idx in cutlass.range(subtile_cnt):
                        real_group = group_idx
                        if cutlass.const_expr(
                            self.combined_tiles or self.overlapping_accum
                        ):
                            if reverse_subtile:
                                real_group = subtile_cnt - 1 - group_idx
                        live_group = real_group * 64 < tile_info[4]
                        if live_group:
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, real_group)],
                                tTR_rAcc,
                            )
                            store_source = cute.make_rmem_tensor((64,), cutlass.Float32)
                            for j in cutlass.range_constexpr(64):
                                store_source[j] = tTR_rAcc[j]
                            store_target = cute.make_tensor(
                                (
                                    scratch.iterator
                                    + epi_tidx * 68
                                    + (epi_tidx // 64) * 16
                                ).align(16),
                                cute.make_layout((64,)),
                            )
                            store_copy = cute.make_copy_atom(
                                cute.nvgpu.CopyUniversalOp(),
                                cutlass.Float32,
                                num_bits_per_copy=128,
                            )
                            cute.copy(store_copy, store_source, store_target)
                        if cutlass.const_expr(self.combined_tiles):
                            last_group = subtile_cnt - 1
                            if not reverse_subtile:
                                last_group = (tile_info[4] - 1) // 64
                            if group_idx == last_group:
                                cute.arch.fence_view_async_tmem_load()
                                acc_pipeline.consumer_release(acc_consumer_state)
                        if cutlass.const_expr(self.overlapping_accum):
                            if group_idx == self.iter_acc_early_release_in_epilogue:
                                cute.arch.fence_view_async_tmem_load()
                                acc_pipeline.consumer_release(acc_consumer_state)
                                acc_consumer_state.advance()
                        if uses_shared_columns:
                            if group_idx == 0:
                                cute.arch.fence_view_async_tmem_load()
                                overlap.consumer_release(overlap_consumer_state)
                                overlap_consumer_state.advance()
                        if live_group:
                            barrier_cta_sync(
                                self.epilog_sync_barrier.barrier_id,
                                thread_count=self.epilog_sync_barrier.num_threads,
                            )
                            row = (
                                cutlass.Int64(tile_info[1]) * self.cta_tile_shape_mnk[1]
                                + real_group * 64
                                + epi_tidx // 2
                            )
                            if cutlass.const_expr(self.offset_output_rows):
                                if cutlass.const_expr(self.combined_tiles):
                                    row += output_base_row
                                else:
                                    row += cutlass.Int64(output_row_offset[0])
                            if cutlass.const_expr(self.combined_tiles):
                                valid_row = (
                                    real_group * 64 + epi_tidx // 2 < tile_info[5]
                                )
                            else:
                                source_row = (
                                    cutlass.Int64(route_input_rows[tile_info[1]])
                                    + real_group * 64
                                    + epi_tidx // 2
                                )
                                valid_row = cutlass.Boolean(False)
                                if source_row < source_rows:
                                    valid_row = gather_indices[source_row] >= 0
                            if valid_row and column < output_width:
                                for j in cutlass.range_constexpr(32):
                                    up_reg[j] = scratch[
                                        ((epi_tidx % 2) * 64 + j) * 68
                                        + (epi_tidx % 2) * 16
                                        + epi_tidx // 2
                                    ]
                                    gate_reg[j] = scratch[
                                        ((epi_tidx % 2) * 64 + j + 32) * 68
                                        + (epi_tidx % 2) * 16
                                        + epi_tidx // 2
                                    ]
                                self._store_situ(
                                    up_reg.load(),
                                    gate_reg.load(),
                                    output_ptr,
                                    output_scales,
                                    row,
                                    column,
                                    output_width,
                                )
                            barrier_cta_sync(
                                self.epilog_sync_barrier.barrier_id,
                                thread_count=self.epilog_sync_barrier.num_threads,
                            )
                elif cutlass.const_expr(self.fuse_situ):
                    tGate = cute.make_rmem_tensor(tTR_rAcc.shape, cutlass.Float32)
                    output_width = cute.assume(cute.size(mC_mnl.shape[1]) // 2, 128)
                    row = (
                        cutlass.Int64(tile_info[0]) * self.cta_tile_shape_mnk[0]
                        + epi_tidx
                    )
                    output_ptr = cute.recast_ptr(
                        mC_mnl.iterator, dtype=cutlass.Float8E4M3FN
                    )
                    for pair_idx in cutlass.range(subtile_cnt // 2):
                        real_pair = pair_idx
                        if cutlass.const_expr(
                            self.combined_tiles or self.overlapping_accum
                        ):
                            if reverse_subtile:
                                real_pair = subtile_cnt // 2 - 1 - pair_idx
                        cute.copy(
                            tiled_copy_t2r,
                            tTR_tAcc[(None, None, None, real_pair * 2)],
                            tTR_rAcc,
                        )
                        cute.copy(
                            tiled_copy_t2r,
                            tTR_tAcc[(None, None, None, real_pair * 2 + 1)],
                            tGate,
                        )
                        if cutlass.const_expr(self.overlapping_accum):
                            if pair_idx == self.iter_acc_early_release_in_epilogue:
                                cute.arch.fence_view_async_tmem_load()
                                acc_pipeline.consumer_release(acc_consumer_state)
                                acc_consumer_state.advance()
                        if live_row:
                            column = (
                                cutlass.Int64(tile_info[1])
                                * (self.cta_tile_shape_mnk[1] // 2)
                                + real_pair * 32
                            )
                            self._store_situ(
                                tTR_rAcc.load(),
                                tGate.load(),
                                output_ptr,
                                output_scales,
                                row,
                                column,
                                output_width,
                            )
                else:
                    for subtile_idx in cutlass.range(
                        subtile_cnt, unroll_full=self.swap_ab
                    ):
                        real_subtile_idx = subtile_idx
                        if cutlass.const_expr(
                            self.combined_tiles or self.overlapping_accum
                        ):
                            if reverse_subtile:
                                real_subtile_idx = (
                                    self.cta_tile_shape_mnk[1] // self.epi_tile_n
                                    - 1
                                    - subtile_idx
                                )
                        valid_subtile = cutlass.Boolean(True)
                        if cutlass.const_expr(self.mask_padding):
                            if cutlass.const_expr(
                                self.adaptive_n
                                and self.epi_tile_n >= self.native_columns[0]
                            ):
                                valid_subtile = (
                                    real_subtile_idx * self.epi_tile_n < tile_info[4]
                                )
                            else:
                                valid_subtile = (
                                    (valid_subtiles >> real_subtile_idx) & 1
                                ) != 0
                        if valid_subtile:
                            #
                            # Load accumulator from tensor memory buffer to register
                            #
                            tTR_tAcc_mn = tTR_tAcc[(None, None, None, real_subtile_idx)]
                            cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)
                        if cutlass.const_expr(self.combined_tiles):
                            last_group = subtile_cnt - 1
                            if cutlass.const_expr(self.mask_padding):
                                if not reverse_subtile:
                                    last_group = (tile_info[4] - 1) // self.epi_tile_n
                            if subtile_idx == last_group:
                                cute.arch.fence_view_async_tmem_load()
                                acc_pipeline.consumer_release(acc_consumer_state)
                        if cutlass.const_expr(self.overlapping_accum):
                            if subtile_idx == self.iter_acc_early_release_in_epilogue:
                                cute.arch.fence_view_async_tmem_load()
                                acc_pipeline.consumer_release(acc_consumer_state)
                                acc_consumer_state.advance()
                        if uses_shared_columns:
                            if subtile_idx == 0:
                                cute.arch.fence_view_async_tmem_load()
                                overlap.consumer_release(overlap_consumer_state)
                                overlap_consumer_state.advance()
                        if valid_subtile:
                            #
                            # All MXFP4 weight scaling is carried by E8M0 blocks.
                            # Convert directly rather than loading a unit alpha.
                            #
                            acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
                            acc_vec = epilogue_op(acc_vec.to(self.c_dtype))
                            tRS_rC.store(acc_vec)
                            #
                            # Store C to shared memory
                            #
                            num_prev_subtiles = num_prev_subtiles + 1
                            c_buffer = num_prev_subtiles % self.num_c_stage

                            cute.copy(
                                tiled_copy_r2s,
                                tRS_rC,
                                tRS_sC[(None, None, None, c_buffer)],
                            )
                            # Fence and barrier to make sure shared memory store is visible to TMA store
                            cute.arch.fence_proxy(
                                "async.shared",
                                space="cta",
                            )
                            barrier_cta_sync(
                                self.epilog_sync_barrier.barrier_id,
                                thread_count=self.epilog_sync_barrier.num_threads,
                            )
                            #
                            # TMA store C to global memory
                            #
                            if warp_idx == self.epilog_warp_id[0]:
                                cute.copy(
                                    tma_atom_c,
                                    bSG_sC[(None, c_buffer)],
                                    bSG_gC[(None, real_subtile_idx)],
                                )
                                # Fence and barrier to make sure shared memory store is visible to TMA store
                                c_pipeline.producer_commit()
                                c_pipeline.producer_acquire()
                            barrier_cta_sync(
                                self.epilog_sync_barrier.barrier_id,
                                thread_count=self.epilog_sync_barrier.num_threads,
                            )

                #
                # Async arrive accumulator buffer empty
                #
                if cutlass.const_expr(not self.overlapping_accum):
                    if cutlass.const_expr(not self.combined_tiles):
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()

                #
                # Advance to next tile
                #
                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(self.tile_info_size, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy(
                    "async.shared",
                    space="cta",
                )
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            #
            # Dealloc the tensor memory buffer
            #
            if cutlass.const_expr(not self.combined_tiles):
                tmem.relinquish_alloc_permit()
            barrier_cta_sync(
                self.epilog_sync_barrier.barrier_id,
                thread_count=self.epilog_sync_barrier.num_threads,
            )
            tmem.free(tmem_ptr)
            #
            # Wait for C store complete
            #
            if cutlass.const_expr(not self.fuse_situ):
                c_pipeline.producer_tail()

    @cute.jit
    def _invalidate_pass_barriers(self):
        # Both CTAs have finished the pass before reusing these shared addresses.
        tidx, _, _ = cute.arch.thread_idx()
        if tidx == 0:
            storage = self.shared_storage(cute.arch.get_dyn_smem(cutlass.Int8, 1024))
            barrier_ranges = (
                (storage.tmem_dealloc_mbar_ptr, int(self.use_2cta_instrs)),
                (storage.ab_mbar_ptr.data_ptr(), 2 * self.num_ab_stage),
                (storage.acc_mbar_ptr.data_ptr(), 2 * self.num_acc_stage),
                (storage.tile_info_mbar_ptr.data_ptr(), 2 * self.num_tile_stage),
                (storage.overlap_mbar_ptr.data_ptr(), 2),
            )
            for group in cutlass.range_constexpr(len(barrier_ranges)):
                barrier_ptr, count = barrier_ranges[group]
                for index in cutlass.range_constexpr(count):
                    mbarrier_inval(barrier_ptr + index)
        self.cta_sync_barrier.arrive_and_wait()

    @cute.jit
    def _store_situ(
        self,
        up_values,
        gate_values,
        output_ptr,
        output_scales,
        row,
        column,
        output_width,
    ):
        """Apply the shared FP32 rounding sequence and store one MXFP8 group."""
        tValues = cute.make_rmem_tensor((32,), cutlass.Float32)
        tQuantized = cute.make_rmem_tensor((32,), cutlass.Float8E4M3FN)
        beta, linear_beta = self.situ
        # Explicit pairs select Blackwell's packed FP32 ALU
        # instructions without changing the rounding boundaries.
        for j in cutlass.range_constexpr(16):
            gate = (gate_values[2 * j], gate_values[2 * j + 1])
            up = (up_values[2 * j], up_values[2 * j + 1])
            gate_scaled = cute.arch.mul_packed_f32x2(
                gate, (cutlass.Float32(1.0 / beta),) * 2
            )
            up_scaled = cute.arch.mul_packed_f32x2(
                up, (cutlass.Float32(1.0 / linear_beta),) * 2
            )
            gate_cap = cute.arch.mul_packed_f32x2(
                (
                    cute.math.tanh(gate_scaled[0], approx=True),
                    cute.math.tanh(gate_scaled[1], approx=True),
                ),
                (cutlass.Float32(beta),) * 2,
            )
            up_cap = cute.arch.mul_packed_f32x2(
                (
                    cute.math.tanh(up_scaled[0], approx=True),
                    cute.math.tanh(up_scaled[1], approx=True),
                ),
                (cutlass.Float32(linear_beta),) * 2,
            )
            exponent = cute.arch.mul_packed_f32x2(
                gate, (cutlass.Float32(-1.4426950408889634),) * 2
            )
            denominator = cute.arch.add_packed_f32x2(
                (
                    cute.math.exp2(exponent[0], fastmath=True),
                    cute.math.exp2(exponent[1], fastmath=True),
                ),
                (cutlass.Float32(1.0),) * 2,
            )
            sigmoid = (
                cute.arch.rcp_approx(denominator[0]),
                cute.arch.rcp_approx(denominator[1]),
            )
            values = cute.arch.mul_packed_f32x2(
                cute.arch.mul_packed_f32x2(gate_cap, sigmoid), up_cap
            )
            tValues[2 * j] = values[0]
            tValues[2 * j + 1] = values[1]
        for group in cutlass.range_constexpr(1):
            maximum = cute.math.abs(tValues.load()).reduce(
                cute.ReductionOp.MAX, cutlass.Float32(0.0), 0
            )
            bits = (maximum * cutlass.Float32(1.0 / 448.0)).bitcast(cutlass.Uint32)
            biased = bits >> cutlass.Uint32(23)
            mantissa = bits & cutlass.Uint32(0x7FFFFF)
            tiny = (biased == 0) & (mantissa <= 0x400000)
            bump = cutlass.Uint32((mantissa != 0) & ~tiny)
            scale = cute.min(biased + bump, cutlass.Uint32(254))
            inverse_bits = (cutlass.Uint32(254) - scale) << cutlass.Uint32(23)
            inverse = inverse_bits.bitcast(cutlass.Float32)
            if scale == 0:
                inverse = cutlass.Float32(0.0)
            tValues.store(tValues.load() * inverse)
            sf_column = column // 32 + group
            sf_offset = (
                (row // 128) * (128 * (output_width // 32))
                + (sf_column // 4) * 512
                + (row % 32) * 16
                + ((row % 128) // 32) * 4
                + sf_column % 4
            )
            output_scales[sf_offset] = scale.to(cutlass.Uint8)
        tQuantized.store(tValues.load().to(cutlass.Float8E4M3FN))
        destination = cute.make_tensor(
            (output_ptr + row * output_width + column).align(16),
            cute.make_layout((32,)),
        )
        copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.Float8E4M3FN,
            num_bits_per_copy=128,
        )
        cute.copy(copy_atom, tQuantized, destination)

    def epilog_tmem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        tAcc: cute.Tensor,
        gC_mnl: cute.Tensor,
        epi_tile: cute.Tile,
        use_2cta_instrs: Union[cutlass.Boolean, bool],
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """
        Make tiledCopy for tensor memory load, then use it to partition tensor memory (source) and register array
        (destination).

        :param tidx: The thread index in epilogue warp groups
        :type tidx: cutlass.Int32
        :param tAcc: The accumulator tensor to be copied and partitioned
        :type tAcc: cute.Tensor
        :param gC_mnl: The global tensor C
        :type gC_mnl: cute.Tensor
        :param epi_tile: The epilogue tiler
        :type epi_tile: cute.Tile
        :param use_2cta_instrs: Whether use_2cta_instrs is enabled
        :type use_2cta_instrs: bool

        :return: A tuple containing (tiled_copy_t2r, tTR_tAcc, tTR_rAcc) where:
            - tiled_copy_t2r: The tiled copy operation for tmem to register copy(t2r)
            - tTR_tAcc: The partitioned accumulator tensor
            - tTR_rAcc: The accumulated tensor in register used to hold t2r results
        :rtype: Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]
        """
        # Make tiledCopy for tensor memory load
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.cta_tile_shape_mnk,
            self.c_layout,
            self.c_dtype,
            self.acc_dtype,
            epi_tile,
            use_2cta_instrs,
        )

        # (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N, STAGE)
        tAcc_epi = cute.flat_divide(
            tAcc[((None, None), 0, 0, None)],
            epi_tile,
        )
        # (EPI_TILE_M, EPI_TILE_N)
        tiled_copy_t2r = tcgen05.make_tmem_copy(
            copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
        )

        thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
        # (T2R, T2R_M, T2R_N, EPI_M, EPI_M, STAGE)
        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)

        # (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N, loopM, loopN, loopL)
        gC_mnl_epi = cute.flat_divide(
            gC_mnl[((None, None), 0, 0, None, None, None)], epi_tile
        )
        # (T2R, T2R_M, T2R_N, EPI_M, EPI_N, loopM, loopN, loopL)
        tTR_gC = thr_copy_t2r.partition_D(gC_mnl_epi)

        # (T2R, T2R_M, T2R_N)
        tTR_rAcc = cute.make_rmem_tensor(
            tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
        )

        return tiled_copy_t2r, tTR_tAcc, tTR_rAcc

    def epilog_smem_copy_and_partition(
        self,
        tiled_copy_t2r: cute.TiledCopy,
        tTR_rC: cute.Tensor,
        tidx: cutlass.Int32,
        sC: cute.Tensor,
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """
        Make tiledCopy for shared memory store, then use it to partition register array (source) and shared memory
        (destination).

        :param tiled_copy_t2r: The tiled copy operation for tmem to register copy(t2r)
        :type tiled_copy_t2r: cute.TiledCopy
        :param tTR_rC: The partitioned accumulator tensor
        :type tTR_rC: cute.Tensor
        :param tidx: The thread index in epilogue warp groups
        :type tidx: cutlass.Int32
        :param sC: The shared memory tensor to be copied and partitioned
        :type sC: cute.Tensor
        :type sepi: cute.Tensor

        :return: A tuple containing (tiled_copy_r2s, tRS_rC, tRS_sC) where:
            - tiled_copy_r2s: The tiled copy operation for register to smem copy(r2s)
            - tRS_rC: The partitioned tensor C (register source)
            - tRS_sC: The partitioned tensor C (smem destination)
        :rtype: Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]
        """
        copy_atom_r2s = sm100_utils.get_smem_store_op(
            self.c_layout, self.c_dtype, self.acc_dtype, tiled_copy_t2r
        )
        tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
        # (R2S, R2S_M, R2S_N, PIPE_D)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sC = thr_copy_r2s.partition_D(sC)
        # (R2S, R2S_M, R2S_N)
        tRS_rC = tiled_copy_r2s.retile(tTR_rC)
        return tiled_copy_r2s, tRS_rC, tRS_sC

    def epilog_gmem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        atom: Union[cute.CopyAtom, cute.TiledCopy],
        gC_mnl: cute.Tensor,
        epi_tile: cute.Tile,
        sC: cute.Tensor,
    ) -> Tuple[cute.CopyAtom, cute.Tensor, cute.Tensor]:
        """Make tiledCopy for global memory store, then use it to:
        - partition register array (source) and global memory (destination) for none TMA store version;
        - partition shared memory (source) and global memory (destination) for TMA store version.

        :param tidx: The thread index in epilogue warp groups
        :type tidx: cutlass.Int32
        :param atom: The copy_atom_c to be used for TMA store version, or tiled_copy_t2r for none TMA store version
        :type atom: cute.CopyAtom or cute.TiledCopy
        :param gC_mnl: The global tensor C
        :type gC_mnl: cute.Tensor
        :param epi_tile: The epilogue tiler
        :type epi_tile: cute.Tile
        :param sC: The shared memory tensor to be copied and partitioned
        :type sC: cute.Tensor

        :return: A tuple containing :
            - For TMA store: (tma_atom_c, bSG_sC, bSG_gC) where:
                - tma_atom_c: The TMA copy atom
                - bSG_sC: The partitioned shared memory tensor C
                - bSG_gC: The partitioned global tensor C
        :rtype: Tuple[cute.CopyAtom, cute.Tensor, cute.Tensor]
        """
        # (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N, loopM, loopN, loopL)
        gC_epi = cute.flat_divide(
            gC_mnl[((None, None), 0, 0, None, None, None)], epi_tile
        )
        tma_atom_c = atom
        sC_for_tma_partition = cute.group_modes(sC, 0, 2)
        gC_for_tma_partition = cute.group_modes(gC_epi, 0, 2)
        # ((ATOM_V, REST_V), EPI_M, EPI_N)
        # ((ATOM_V, REST_V), EPI_M, EPI_N, loopM, loopN, loopL)
        bSG_sC, bSG_gC = cpasync.tma_partition(
            tma_atom_c,
            0,
            cute.make_layout(1),
            sC_for_tma_partition,
            gC_for_tma_partition,
        )
        return tma_atom_c, bSG_sC, bSG_gC

    @staticmethod
    def _compute_stages(
        tiled_mma: cute.TiledMma,
        mma_tiler_mnk: Tuple[int, int, int],
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        epi_tile: cute.Tile,
        c_dtype: Type[cutlass.Numeric],
        c_layout: utils.LayoutEnum,
        sf_dtype: Type[cutlass.Numeric],
        sf_vec_size: int,
        num_smem_capacity: int,
        occupancy: int,
        fuse_situ: bool,
    ) -> Tuple[int, int, int, int]:
        """Computes the number of stages for A/B/C operands based on heuristics.

        :param tiled_mma: The tiled MMA object defining the core computation.
        :type tiled_mma: cute.TiledMma
        :param mma_tiler_mnk: The shape (M, N, K) of the MMA tiler.
        :type mma_tiler_mnk: tuple[int, int, int]
        :param a_dtype: Data type of operand A.
        :type a_dtype: type[cutlass.Numeric]
        :param b_dtype: Data type of operand B.
        :type b_dtype: type[cutlass.Numeric]
        :param epi_tile: The epilogue tile shape.
        :type epi_tile: cute.Tile
        :param c_dtype: Data type of operand C (output).
        :type c_dtype: type[cutlass.Numeric]
        :param c_layout: Layout of operand C.
        :type c_layout: utils.LayoutEnum
        :param sf_dtype: Data type of scale factor.
        :type sf_dtype: type[cutlass.Numeric]
        :param sf_vec_size: Vector size of scale factor.
        :type sf_vec_size: int
        :param num_smem_capacity: Total available shared memory capacity in bytes.
        :type num_smem_capacity: int
        :param occupancy: Target number of CTAs per SM (occupancy).
        :type occupancy: int

        :return: A tuple containing the computed number of stages for:
                 (ACC stages, A/B operand stages, C stages, tile-info stages)
        :rtype: tuple[int, int, int, int]
        """
        # Default ACC stages
        num_acc_stage = 1 if mma_tiler_mnk[1] == 256 else 2

        # num_acc_stage = 1

        # FC2 uses one output buffer; reserving two would unnecessarily remove
        # an A/B stage when its epilogue tile spans 64 route rows.
        num_c_stage = 2 if fuse_situ else 1

        # Default Tile info stages
        num_tile_stage = 2

        # Calculate smem layout and size for one stage of A, B, and C
        a_smem_layout_stage_one = sm100_utils.make_smem_layout_a(
            tiled_mma,
            mma_tiler_mnk,
            a_dtype,
            1,  # a tmp 1 stage is provided
        )
        b_smem_layout_staged_one = sm100_utils.make_smem_layout_b(
            tiled_mma,
            mma_tiler_mnk,
            b_dtype,
            1,  # a tmp 1 stage is provided
        )

        sfa_smem_layout_staged_one = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma,
            mma_tiler_mnk,
            sf_vec_size,
            1,  # a tmp 1 stage is provided
        )

        sfb_smem_layout_staged_one = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma,
            mma_tiler_mnk,
            sf_vec_size,
            1,  # a tmp 1 stage is provided
        )

        c_smem_layout_staged_one = sm100_utils.make_smem_layout_epi(
            c_dtype,
            c_layout,
            epi_tile,
            1,
        )

        ab_bytes_per_stage = (
            cute.size_in_bytes(a_dtype, a_smem_layout_stage_one)
            + cute.size_in_bytes(b_dtype, b_smem_layout_staged_one)
            + cute.size_in_bytes(sf_dtype, sfa_smem_layout_staged_one)
            + cute.size_in_bytes(sf_dtype, sfb_smem_layout_staged_one)
        )
        # Reserve aligned pipeline barriers, including the CP-async pipeline.
        mbar_helpers_bytes = 4096
        c_bytes_per_stage = cute.size_in_bytes(c_dtype, c_smem_layout_staged_one)
        # Fused FC1 stores FP8 directly from registers. Its C layout only
        # describes the virtual FP32 accumulator for the tile scheduler.
        c_bytes = (
            ((128 * 68 + 16) * 4 if a_dtype == cutlass.Int8 else 0)
            if fuse_situ
            else c_bytes_per_stage * num_c_stage
        )

        # Calculate A/B stages:
        # Start with total smem per CTA (capacity / occupancy)
        # Subtract reserved bytes and initial C stages bytes
        # Divide remaining by bytes needed per A/B stage
        # cute.printf("num_smem_capacity: {}, occupancy: {}, mbar_helpers_bytes: {}, c_bytes: {}", num_smem_capacity,
        # occupancy, mbar_helpers_bytes, c_bytes)
        # cute.printf("ab_bytes_per_stage: {}", ab_bytes_per_stage)
        num_ab_stage = (
            num_smem_capacity // occupancy - (mbar_helpers_bytes + c_bytes)
        ) // ab_bytes_per_stage

        # Refine epilogue stages:
        # Calculate remaining smem after allocating for A/B stages and reserved bytes
        # Add remaining unused smem to epilogue
        num_c_stage += (
            num_smem_capacity
            - occupancy * ab_bytes_per_stage * num_ab_stage
            - occupancy * (mbar_helpers_bytes + c_bytes)
        ) // (occupancy * c_bytes_per_stage)

        return num_acc_stage, num_ab_stage, num_c_stage, num_tile_stage

    @staticmethod
    def _compute_grid(
        c: cute.Tensor,
        cta_tile_shape_mnk: Tuple[int, int, int],
        cluster_shape_mn: Tuple[int, int],
        max_active_clusters: cutlass.Constexpr,
        raster_along_m: bool = False,
    ) -> Tuple[utils.PersistentTileSchedulerParams, Tuple[int, int, int]]:
        """Use persistent tile scheduler to compute the grid size for the output tensor C.

        :param c: The output tensor C
        :type c: cute.Tensor
        :param cta_tile_shape_mnk: The shape (M, N, K) of the CTA tile.
        :type cta_tile_shape_mnk: tuple[int, int, int]
        :param cluster_shape_mn: Shape of each cluster in M, N dimensions.
        :type cluster_shape_mn: tuple[int, int]
        :param max_active_clusters: Maximum number of active clusters.
        :type max_active_clusters: cutlass.Constexpr
        :param raster_along_m: If True, raster along M dimension for tile scheduler.
        :type raster_along_m: bool

        :return: A tuple containing:
            - tile_sched_params: Parameters for the persistent tile scheduler.
            - grid: Grid shape for kernel launch.
        :rtype: Tuple[utils.PersistentTileSchedulerParams, tuple[int, int, int]]
        """
        c_shape = cute.slice_(cta_tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[(0, (None, None, None))].shape
        cluster_shape_mnl = (*cluster_shape_mn, 1)

        tile_sched_params = utils.PersistentTileSchedulerParams(
            num_ctas_mnl, cluster_shape_mnl, raster_along_m=raster_along_m
        )
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(
            tile_sched_params, max_active_clusters
        )

        return tile_sched_params, grid

    @staticmethod
    def _get_tma_atom_kind(
        atom_sm_cnt: cutlass.Int32, mcast: cutlass.Boolean
    ) -> Union[
        cpasync.CopyBulkTensorTileG2SMulticastOp, cpasync.CopyBulkTensorTileG2SOp
    ]:
        """
        Select the appropriate TMA copy atom based on the number of SMs and the multicast flag.

        :param atom_sm_cnt: The number of SMs
        :type atom_sm_cnt: cutlass.Int32
        :param mcast: The multicast flag
        :type mcast: cutlass.Boolean

        :return: The appropriate TMA copy atom kind
        :rtype: cpasync.CopyBulkTensorTileG2SMulticastOp or cpasync.CopyBulkTensorTileG2SOp

        :raise ValueError: If the atom_sm_cnt is invalid
        """
        if atom_sm_cnt == 2 and mcast:
            return cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
        elif atom_sm_cnt == 2 and not mcast:
            return cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        elif atom_sm_cnt == 1 and mcast:
            return cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.ONE)
        elif atom_sm_cnt == 1 and not mcast:
            return cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)

        raise ValueError(f"Invalid atom_sm_cnt: {atom_sm_cnt} and {mcast}")

    @cute.jit
    def wrapper(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        a_sf_ptr: cute.Pointer,
        b_sf_ptr: cute.Pointer,
        c_sf_ptr: cute.Pointer,
        gather_indices_ptr: cute.Pointer,
        route_input_rows_ptr: cute.Pointer,
        source_rows: cutlass.Int64,
        c_ptr: cute.Pointer,
        output_row_offset_ptr: cute.Pointer,
        output_capacity: cutlass.Int64,
        tile_idx_to_group_idx_ptr: cute.Pointer,
        num_non_exiting_tiles_ptr: cute.Pointer,
        m: cutlass.Int64,
        n: cutlass.Constexpr,
        k: cutlass.Constexpr,
        l: cutlass.Int64,  # noqa: E741
        tile_size: cutlass.Constexpr,
        scaling_vector_size: cutlass.Constexpr,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        epilogue_op: cutlass.Constexpr = lambda x: x,
    ):
        if cutlass.const_expr(scaling_vector_size != self.sf_vec_size):
            raise ValueError("The wrapper scale group must match the MMA scale group")
        num_tiles = m // tile_size
        if cutlass.const_expr(not self.swap_ab):
            a = cute.make_tensor(
                a_ptr, cute.make_ordered_layout((m, k, 1), order=(1, 0, 2))
            )
            b = cute.make_tensor(
                b_ptr, cute.make_ordered_layout((n, k, l), order=(1, 0, 2))
            )
            a_sf = cute.make_tensor(a_sf_ptr, cute.make_layout((1,)))
            b_sf = cute.make_tensor(b_sf_ptr, cute.make_layout((1,)))
            c = cute.make_tensor(
                c_ptr, cute.make_ordered_layout((m, n, 1), order=(1, 0, 2))
            )
        else:
            # Swapping A/B exposes route tiles without changing the
            # physical token-major output or the accumulation precision.
            a = cute.make_tensor(
                b_ptr, cute.make_ordered_layout((n, k, l), order=(1, 0, 2))
            )
            b = cute.make_tensor(
                a_ptr, cute.make_ordered_layout((source_rows, k, 1), order=(1, 0, 2))
            )
            a_sf = cute.make_tensor(b_sf_ptr, cute.make_layout((1,)))
            b_sf = cute.make_tensor(a_sf_ptr, cute.make_layout((1,)))
            c = cute.make_tensor(
                c_ptr,
                cute.make_ordered_layout((n, output_capacity, 1), order=(0, 1, 2)),
            )
        output_scales = cute.make_tensor(c_sf_ptr, cute.make_layout((m * n // 64,)))
        gather_rows = m if cutlass.const_expr(self.fuse_situ) else source_rows
        gather_indices = cute.make_tensor(
            gather_indices_ptr, cute.make_layout((gather_rows,))
        )
        route_input_rows = None
        if cutlass.const_expr(not self.combined_tiles):
            route_input_rows = cute.make_tensor(
                route_input_rows_ptr, cute.make_layout((num_tiles,))
            )
        output_row_offset = cute.make_tensor(
            output_row_offset_ptr, cute.make_layout((1,))
        )
        tile_idx_to_group_idx = cute.make_tensor(
            tile_idx_to_group_idx_ptr, layout=cute.make_layout((num_tiles,))
        )
        num_non_exiting_tiles = cute.make_tensor(
            num_non_exiting_tiles_ptr, layout=cute.make_layout((1,))
        )
        return self(
            a,
            b,
            c,
            a_sf,
            b_sf,
            output_scales,
            gather_indices,
            route_input_rows,
            output_row_offset,
            source_rows,
            tile_idx_to_group_idx,
            num_non_exiting_tiles,
            max_active_clusters=max_active_clusters,
            stream=stream,
            epilogue_op=epilogue_op,
        )


class DynamicRouteTiles:
    """Prepare four tile capacities and run them in one persistent cluster launch."""

    def __init__(self, small, medium, narrow, wide):
        self.geometries = (small, medium, narrow, wide)

    @cute.jit
    def wrapper(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        a_sf_ptr: cute.Pointer,
        b_sf_ptr: cute.Pointer,
        c_sf_ptr: cute.Pointer,
        gather_indices_ptr: cute.Pointer,
        source_rows: cutlass.Int64,
        c_ptr: cute.Pointer,
        output_row_offset_ptr: cute.Pointer,
        output_capacity: cutlass.Int64,
        tile_idx_to_group_idx_ptr: cute.Pointer,
        num_non_exiting_tiles_ptr: cute.Pointer,
        m: cutlass.Int64,
        n: cutlass.Constexpr,
        k: cutlass.Constexpr,
        l: cutlass.Int64,  # noqa: E741
        tile_size: cutlass.Constexpr,
        scaling_vector_size: cutlass.Constexpr,
        max_active_clusters: cutlass.Constexpr,
        wide_ids: cute.Pointer,
        small_ids: cute.Pointer,
        mid_ids: cute.Pointer,
        stream: cuda.CUstream,
        epilogue_op: cutlass.Constexpr = lambda x: x,
    ):
        # Geometry order keeps the two short, bandwidth-limited passes together.
        tables = (
            (64, small_ids, 16, 20),
            (128, mid_ids, 24, 28),
            (192, tile_idx_to_group_idx_ptr, 0, 8),
            (256, wide_ids, 4, 12),
        )
        phases = ()
        smem_bytes = 0
        for i in cutlass.range_constexpr(4):
            capacity, ids, count_index, base_index = tables[i]
            geometry = self.geometries[i]
            phases += (
                geometry.wrapper(
                    a_ptr,
                    b_ptr,
                    a_sf_ptr,
                    b_sf_ptr,
                    c_sf_ptr,
                    gather_indices_ptr,
                    None,
                    source_rows,
                    c_ptr,
                    num_non_exiting_tiles_ptr + base_index,
                    output_capacity,
                    ids,
                    num_non_exiting_tiles_ptr + count_index,
                    output_capacity // capacity * capacity,
                    n,
                    k,
                    l,
                    capacity,
                    scaling_vector_size,
                    max_active_clusters,
                    stream,
                    epilogue_op,
                ),
            )
            smem_bytes = max(smem_bytes, geometry.shared_storage.size_in_bytes())
        geometry = self.geometries[0]
        count_indices = tuple(table[2] for table in tables)
        self.kernel(
            phases, num_non_exiting_tiles_ptr, count_indices, epilogue_op
        ).launch(
            grid=(*geometry.cluster_shape_mn, max_active_clusters),
            block=(geometry.threads_per_cta, 1, 1),
            cluster=(*geometry.cluster_shape_mn, 1),
            smem=smem_bytes,
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=geometry.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        phases: tuple,
        counts: cute.Pointer,
        count_indices: cutlass.Constexpr,
        epilogue_op: cutlass.Constexpr,
    ):
        # The route counts belong to the current replay. Read them after the
        # dependency wait so all CTAs make the same decision for each phase.
        cute.arch.griddepcontrol_wait()
        tile_counts = cute.make_tensor(counts, cute.make_layout((32,)))
        for i in cutlass.range_constexpr(4):
            if tile_counts[count_indices[i]] > 0:
                self.geometries[i].device_pass(*phases[i], epilogue_op)
                if cutlass.const_expr(i < 3):
                    cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()
                    self.geometries[i]._invalidate_pass_barriers()
        # Later tile passes still allocate TMEM in the same CTA.
        if cute.arch.warp_idx() == self.geometries[0].epilog_warp_id[0]:
            cute.arch.relinquish_tmem_alloc_permit(
                is_two_cta=self.geometries[0].use_2cta_instrs
            )
        cute.arch.griddepcontrol_launch_dependents()
