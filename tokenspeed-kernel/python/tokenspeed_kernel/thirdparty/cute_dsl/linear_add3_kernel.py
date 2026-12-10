# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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


"""BF16 projection with two residual additions, adapted from CUTLASS dense GEMM."""

import math
from typing import Optional, Tuple, Type, Union

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait


@cute.jit
def _load_residual(
    source: cute.Tensor,
    destination: cute.Tensor,
    coordinates: cute.Tensor,
    shape: cute.Shape,
):
    common = cute.max_common_layout(source.layout, destination.layout)
    upper = math.gcd(
        source.layout.max_alignment, destination.layout.max_alignment, cute.size(common)
    )
    bits = math.gcd(
        upper * source.element_type.width,
        source.iterator.max_alignment * 8,
        destination.iterator.max_alignment * 8,
        128,
    )
    elements = bits // source.element_type.width
    source_v = cute.logical_divide(
        cute.logical_divide(source, common), cute.make_layout(elements)
    )
    destination_v = cute.logical_divide(
        cute.logical_divide(destination, common), cute.make_layout(elements)
    )
    coordinates_v = cute.logical_divide(
        cute.logical_divide(coordinates, common), cute.make_layout(elements)
    )
    source_v = cute.flatten(source_v)
    destination_v = cute.flatten(destination_v)
    coordinates_v = cute.flatten(coordinates_v)
    source_v = cute.group_modes(source_v, 1, cute.rank(source_v))
    destination_v = cute.group_modes(destination_v, 1, cute.rank(destination_v))
    coordinates_v = cute.group_modes(coordinates_v, 1, cute.rank(coordinates_v))
    pred = cute.make_rmem_tensor(
        (1, cute.size(destination_v.shape[1])), cutlass.Boolean
    )
    for i in cutlass.range_constexpr(cute.size(destination_v.shape[1])):
        pred[0, i] = cute.elem_less(coordinates_v[0, i], shape)
    destination.fill(0)
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyG2ROp(), source.element_type, num_bits_per_copy=bits
    )
    copy_pred = cute.make_tensor(
        pred.iterator,
        cute.make_layout((elements, cute.size(destination_v.shape[1])), stride=(0, 1)),
    )
    cute.copy(atom, source_v, destination_v, pred=copy_pred)


class PersistentAdd3Gemm:

    def __init__(
        self,
        *,
        tile_m: int,
        tile_n: int,
        cta_group: int,
        epilogue_n: int,
        residual_load: str,
        fused: bool,
        enable_pdl: bool,
        smem_capacity: int,
    ):
        self.load_residuals_tma = fused and residual_load == "tma"
        self.fused = fused
        self.enable_pdl = enable_pdl
        self.load_residuals_vector = fused and residual_load == "vector"
        self.acc_dtype = cutlass.Float32
        self.use_2cta_instrs = cta_group == 2
        self.cluster_shape_mn = (cta_group, 1)
        self.mma_tiler_mn = (tile_m, tile_n)
        self.mma_tiler = (*self.mma_tiler_mn, 1)
        self.cta_group = (
            tcgen05.CtaGroup.TWO if cta_group == 2 else tcgen05.CtaGroup.ONE
        )
        self.occupancy = 1
        self.epilogue_n = epilogue_n
        self.epilog_warp_ids = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.epilog_load_warp_id = 6
        self.threads_per_cta = 224 if self.load_residuals_tma else 192
        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.num_smem_capacity = smem_capacity
        self.a_dtype = None
        self.a_major_mode = None
        self.a_smem_layout_staged = None
        self.b_dtype = None
        self.b_major_mode = None
        self.b_smem_layout_staged = None
        self.buffer_align_bytes = None
        self.c_dtype = None
        self.c_smem_layout_staged = None
        self.cd_layout = None
        self.cluster_layout_vmnk = None
        self.cta_tile_shape_mnk = None
        self.d_dtype = None
        self.d_smem_layout_staged = None
        self.epi_tile = None
        self.is_a_mcast = None
        self.is_b_mcast = None
        self.num_ab_stage = None
        self.num_acc_stage = None
        self.num_c_stage = None
        self.num_d_stage = None
        self.num_mcast_ctas_a = None
        self.num_mcast_ctas_b = None
        self.num_tma_load_bytes = None
        self.num_tmem_alloc_cols = None
        self.shared_storage = None
        self.tile_sched_params = None
        self.tma_c_load_bytes = None

    def _setup_attributes(self):
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler[:2],
        )
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4
        self.mma_tiler = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk,
            self.use_2cta_instrs,
            layout_d=self.cd_layout,
            elem_ty_d=self.d_dtype,
            layout_c=self.cd_layout,
            elem_ty_c=self.c_dtype,
        )
        warp_n = 2 if self.cta_tile_shape_mnk[0] == 64 and self.use_2cta_instrs else 1
        self.epi_tile = (
            self.epi_tile[0],
            cute.coalesce(
                cute.make_layout(
                    (self.epilogue_n // warp_n, warp_n),
                    stride=(1, self.cta_tile_shape_mnk[1] // warp_n),
                )
            ),
        )
        self.num_acc_stage, self.num_ab_stage, self.num_c_stage, self.num_d_stage = (
            self._compute_stages(
                tiled_mma,
                self.mma_tiler,
                self.a_dtype,
                self.b_dtype,
                self.epi_tile,
                self.c_dtype,
                self.d_dtype,
                self.cd_layout,
                self.num_smem_capacity,
                self.occupancy,
                self.load_residuals_tma,
                True,
            )
        )
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
        )
        self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.c_dtype, self.cd_layout, self.epi_tile, self.num_c_stage
        )
        self.d_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.d_dtype, self.cd_layout, self.epi_tile, self.num_d_stage
        )
        self.num_tmem_alloc_cols = self._compute_num_tmem_alloc_cols(
            tiled_mma, self.mma_tiler, self.num_acc_stage
        )

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        e: cute.Tensor,
        d: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        self.a_dtype: Type[cutlass.Numeric] = a.element_type
        self.b_dtype: Type[cutlass.Numeric] = b.element_type
        self.c_dtype: Type[cutlass.Numeric] = c.element_type
        self.d_dtype: Type[cutlass.Numeric] = d.element_type
        self.a_major_mode = utils.LayoutEnum.from_tensor(a).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(b).mma_major_mode()
        self.cd_layout = utils.LayoutEnum.from_tensor(c)
        self._setup_attributes()
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler[:2],
        )
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)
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
            internal_type=(
                cutlass.TFloat32 if a.element_type is cutlass.Float32 else None
            ),
        )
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
            internal_type=(
                cutlass.TFloat32 if b.element_type is cutlass.Float32 else None
            ),
        )
        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        self.num_tma_load_bytes = (a_copy_size + b_copy_size) * atom_thr_size
        tma_atom_d = None
        tma_tensor_d = d
        tma_atom_c = None
        tma_tensor_c = c
        tma_atom_e = None
        tma_tensor_e = e
        self.tma_c_load_bytes = 0
        d_smem_layout = cute.slice_(self.d_smem_layout_staged, (None, None, 0))
        tma_atom_d, tma_tensor_d = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), d, d_smem_layout, self.epi_tile
        )
        if cutlass.const_expr(self.load_residuals_tma):
            c_smem_layout = cute.slice_(self.c_smem_layout_staged, (None, None, 0))
            self.tma_c_load_bytes = 2 * cute.size_in_bytes(self.c_dtype, c_smem_layout)
            tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), c, c_smem_layout, self.epi_tile
            )
            tma_atom_e, tma_tensor_e = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), e, c_smem_layout, self.epi_tile
            )
        self.tile_sched_params, grid = self._compute_grid(
            d, self.cta_tile_shape_mnk, self.cluster_shape_mn, max_active_clusters
        )
        self.buffer_align_bytes = 1024
        c_smem_size = (
            cute.cosize(self.c_smem_layout_staged.outer)
            if self.load_residuals_tma
            else 0
        )
        d_smem_size = cute.cosize(self.d_smem_layout_staged.outer)

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            c_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_c_stage]
            c_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_c_stage]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            sD: cute.struct.Align[
                cute.struct.MemRange[self.d_dtype, d_smem_size], self.buffer_align_bytes
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[self.c_dtype, c_smem_size], self.buffer_align_bytes
            ]
            sE: cute.struct.Align[
                cute.struct.MemRange[self.c_dtype, c_smem_size], self.buffer_align_bytes
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)
                ],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)
                ],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_c,
            tma_tensor_c,
            tma_atom_e,
            tma_tensor_e,
            tma_atom_d,
            tma_tensor_d,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.c_smem_layout_staged,
            self.d_smem_layout_staged,
            self.epi_tile,
            self.tile_sched_params,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            use_pdl=self.enable_pdl,
        )
        return

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_c: Optional[cute.CopyAtom],
        mC_mnl: cute.Tensor,
        tma_atom_e: Optional[cute.CopyAtom],
        mE_mnl: cute.Tensor,
        tma_atom_d: Optional[cute.CopyAtom],
        mD_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout, None],
        d_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout, None],
        epi_tile: cute.Tile,
        tile_sched_params: utils.PersistentTileSchedulerParams,
    ):
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            if cutlass.const_expr(self.load_residuals_tma):
                cpasync.prefetch_descriptor(tma_atom_c)
                cpasync.prefetch_descriptor(tma_atom_e)
            cpasync.prefetch_descriptor(tma_atom_d)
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
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_tma_producer
        )
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = len(self.epilog_warp_ids) * (
            2 if use_2cta_instrs else 1
        )
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_acc_consumer_threads
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        c_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        c_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, len(self.epilog_warp_ids)
        )
        c_pipeline = None
        if cutlass.const_expr(self.load_residuals_tma):
            c_pipeline = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.c_full_mbar_ptr.data_ptr(),
                num_stages=self.num_c_stage,
                producer_group=c_producer_group,
                consumer_group=c_consumer_group,
                tx_count=self.tma_c_load_bytes,
                defer_sync=True,
            )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilog_warp_ids)),
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_ids[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        sC, sD, sE = (None, None, None)
        if cutlass.const_expr(self.load_residuals_tma):
            sC = storage.sC.get_tensor(
                c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner
            )
            sE = storage.sE.get_tensor(
                c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner
            )
        sD = storage.sD.get_tensor(
            d_smem_layout_staged.outer, swizzle=d_smem_layout_staged.inner
        )
        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        a_full_mcast_mask = None
        b_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )
        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        gC_mnl = cute.local_tile(
            mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )
        gE_mnl = cute.local_tile(
            mE_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )
        gD_mnl = cute.local_tile(
            mD_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )
        k_tile_cnt = cute.size(gA_mkl, mode=[3])
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)
        tCgE = thr_mma.partition_C(gE_mnl)
        tCgD = thr_mma.partition_C(gD_mnl)
        a_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(
            cute.append(acc_shape, self.num_acc_stage)
        )
        epilog_sync_barrier = pipeline.NamedBarrier(
            self.epilog_sync_bar_id, 32 * len(self.epilog_warp_ids)
        )
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
        if warp_idx == self.tma_warp_id:
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )
                tAgA_slice = tAgA[
                    None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2]
                ]
                tBgB_slice = tBgB[
                    None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2]
                ]
                ab_producer_state.reset_count()
                peek_ab_empty_status = cutlass.Boolean(1)
                if ab_producer_state.count < k_tile_cnt:
                    peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                        ab_producer_state
                    )
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    ab_pipeline.producer_acquire(
                        ab_producer_state, peek_ab_empty_status
                    )
                    cute.copy(
                        tma_atom_a,
                        tAgA_slice[None, ab_producer_state.count],
                        tAsA[None, ab_producer_state.index],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=a_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[None, ab_producer_state.count],
                        tBsB[None, ab_producer_state.index],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=b_full_mcast_mask,
                    )
                    ab_producer_state.advance()
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if ab_producer_state.count < k_tile_cnt:
                        peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                            ab_producer_state
                        )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            ab_pipeline.producer_tail(ab_producer_state)
        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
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
            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )
                tCtAcc = tCtAcc_base[None, None, None, acc_producer_state.index]
                ab_consumer_state.reset_count()
                peek_ab_full_status = cutlass.Boolean(1)
                if ab_consumer_state.count < k_tile_cnt and is_leader_cta:
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(
                        ab_consumer_state
                    )
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k_tile in range(k_tile_cnt):
                    if is_leader_cta:
                        ab_pipeline.consumer_wait(
                            ab_consumer_state, peek_ab_full_status
                        )
                        num_k_blocks = cute.size(tCrA, mode=[2])
                        for k_block_idx in cutlass.range(
                            num_k_blocks, unroll_full=True
                        ):
                            k_block_coord = (
                                None,
                                None,
                                k_block_idx,
                                ab_consumer_state.index,
                            )
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[k_block_coord],
                                tCrB[k_block_coord],
                                tCtAcc,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_pipeline.consumer_release(ab_consumer_state)
                    ab_consumer_state.advance()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if ab_consumer_state.count < k_tile_cnt:
                        if is_leader_cta:
                            peek_ab_full_status = ab_pipeline.consumer_try_wait(
                                ab_consumer_state
                            )
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            acc_pipeline.producer_tail(acc_producer_state)
        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tmem.relinquish_alloc_permit()
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            epi_tidx = tidx
            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = (
                self.epilog_tmem_copy_and_partition(
                    epi_tidx, tCtAcc_base, tCgD, epi_tile, use_2cta_instrs
                )
            )
            tTR_rC = None
            tiled_copy_s2r = None
            tSR_rC = None
            tSR_sC = None
            tTR_rD = None
            tiled_copy_r2s = None
            tRS_rD = None
            tRS_sD = None
            bSG_sD = None
            bSG_gD_partitioned = None
            tTR_rounded = cute.make_rmem_tensor(tTR_rAcc.shape, cutlass.BFloat16)
            tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
            tTR_rE = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
            if cutlass.const_expr(self.load_residuals_vector):
                direct_thread = tiled_copy_t2r.get_slice(epi_tidx)
                c_epi = cute.flat_divide(
                    tCgC[(None, None), 0, 0, None, None, None], epi_tile
                )
                e_epi = cute.flat_divide(
                    tCgE[(None, None), 0, 0, None, None, None], epi_tile
                )
                direct_c_partitioned = direct_thread.partition_D(c_epi)
                direct_e_partitioned = direct_thread.partition_D(e_epi)
                direct_coord_tiles = cute.local_tile(
                    cute.make_identity_tensor(mD_mnl.shape),
                    cute.slice_(self.mma_tiler, (None, None, 0)),
                    (None, None, None),
                )
                direct_mma_coords = thr_mma.partition_C(direct_coord_tiles)
                direct_coords_epi = cute.flat_divide(
                    direct_mma_coords[(None, None), 0, 0, None, None, None], epi_tile
                )
                direct_coords_partitioned = direct_thread.partition_D(direct_coords_epi)
            tTR_rD = cute.make_rmem_tensor(tTR_rAcc.shape, self.d_dtype)
            if cutlass.const_expr(self.load_residuals_tma):
                tiled_copy_s2r, tSR_rC, tSR_sC = (
                    self.epilog_smem_copy_and_partition_load(
                        tiled_copy_t2r, tTR_rC, epi_tidx, sC
                    )
                )
                _, tSR_rE, tSR_sE = self.epilog_smem_copy_and_partition_load(
                    tiled_copy_t2r, tTR_rE, epi_tidx, sE
                )
            tiled_copy_r2s, tRS_rD, tRS_sD = self.epilog_smem_copy_and_partition_store(
                tiled_copy_t2r, tTR_rD, epi_tidx, sD
            )
            tma_atom_d, bSG_sD, bSG_gD_partitioned = (
                self.epilog_gmem_copy_and_partition(
                    epi_tidx, tma_atom_d, tCgD, epi_tile, sD, self.d_dtype
                )
            )
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            d_pipeline = None
            c_pipeline_consumer_state = None
            d_producer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 32 * len(self.epilog_warp_ids)
            )
            d_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_d_stage, producer_group=d_producer_group
            )
            if cutlass.const_expr(self.load_residuals_tma):
                c_pipeline_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_c_stage
                )
            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )
                tTR_gC = None
                bSG_gD = None
                bSG_gD = bSG_gD_partitioned[None, None, None, *mma_tile_coord_mnl]
                tTR_tAcc = tTR_tAcc_base[
                    None, None, None, None, None, acc_consumer_state.index
                ]
                if cutlass.const_expr(not self.load_residuals_vector):
                    acc_pipeline.consumer_wait(acc_consumer_state)
                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                if cutlass.const_expr(self.load_residuals_vector):
                    direct_c = cute.group_modes(
                        direct_c_partitioned[
                            None, None, None, None, None, *mma_tile_coord_mnl
                        ],
                        3,
                        cute.rank(
                            direct_c_partitioned[
                                None, None, None, None, None, *mma_tile_coord_mnl
                            ]
                        ),
                    )
                    direct_e = cute.group_modes(
                        direct_e_partitioned[
                            None, None, None, None, None, *mma_tile_coord_mnl
                        ],
                        3,
                        cute.rank(
                            direct_e_partitioned[
                                None, None, None, None, None, *mma_tile_coord_mnl
                            ]
                        ),
                    )
                    direct_coords = cute.group_modes(
                        direct_coords_partitioned[
                            None, None, None, None, None, *mma_tile_coord_mnl
                        ],
                        3,
                        cute.rank(
                            direct_coords_partitioned[
                                None, None, None, None, None, *mma_tile_coord_mnl
                            ]
                        ),
                    )
                bSG_gD = cute.group_modes(bSG_gD, 1, cute.rank(bSG_gD))
                subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                num_prev_subtiles = tile_sched.num_tiles_executed * subtile_cnt
                for subtile_idx in cutlass.range(subtile_cnt):
                    tTR_tAcc_mn = tTR_tAcc[None, None, None, subtile_idx]
                    if cutlass.const_expr(self.load_residuals_vector):
                        c_fragment = direct_c[None, None, None, subtile_idx]
                        e_fragment = direct_e[None, None, None, subtile_idx]
                        coords_fragment = direct_coords[None, None, None, subtile_idx]
                        full_tile = (
                            (Int64(cur_tile_coord[0]) + 1) * self.cta_tile_shape_mnk[0]
                            <= mD_mnl.shape[0]
                        ) & (
                            (Int64(cur_tile_coord[1]) + 1) * self.cta_tile_shape_mnk[1]
                            <= mD_mnl.shape[1]
                        )
                        if full_tile:
                            cute.autovec_copy(c_fragment, tTR_rC)
                            cute.autovec_copy(e_fragment, tTR_rE)
                        else:
                            _load_residual(
                                c_fragment, tTR_rC, coords_fragment, mD_mnl.shape
                            )
                            _load_residual(
                                e_fragment, tTR_rE, coords_fragment, mD_mnl.shape
                            )
                        if subtile_idx == 0:
                            acc_pipeline.consumer_wait(acc_consumer_state)
                    if cutlass.const_expr(self.fused and cute.size(tTR_rAcc) > 64):
                        atom_t2r = cute.make_copy_atom(
                            tiled_copy_t2r.op, self.acc_dtype
                        )
                        for mi in cutlass.range_constexpr(cute.size(tTR_rAcc.shape[1])):
                            for ni in cutlass.range_constexpr(
                                cute.size(tTR_rAcc.shape[2])
                            ):
                                tmp = cute.make_rmem_tensor(
                                    tTR_rAcc[None, mi, ni].shape, self.acc_dtype
                                )
                                cute.copy(atom_t2r, tTR_tAcc_mn[None, mi, ni], tmp)
                                tTR_rounded[None, mi, ni].store(
                                    tmp.load().to(cutlass.BFloat16)
                                )
                    else:
                        cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)
                    if cutlass.const_expr(self.load_residuals_tma):
                        c_pipeline.consumer_wait(c_pipeline_consumer_state)
                        cute.copy(
                            tiled_copy_s2r,
                            tSR_sC[None, None, None, c_pipeline_consumer_state.index],
                            tSR_rC,
                        )
                        cute.copy(
                            tiled_copy_s2r,
                            tSR_sE[None, None, None, c_pipeline_consumer_state.index],
                            tSR_rE,
                        )
                        cute.arch.fence_proxy("async.shared", space="cta")
                        c_pipeline.consumer_release(c_pipeline_consumer_state)
                        c_pipeline_consumer_state.advance()
                    if cutlass.const_expr(self.fused and cute.size(tTR_rAcc) > 64):
                        projection_vec = tiled_copy_r2s.retile(tTR_rounded).load()
                    else:
                        projection_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
                        if cutlass.const_expr(self.fused):
                            projection_vec = projection_vec.to(cutlass.BFloat16)
                    if cutlass.const_expr(self.load_residuals_tma):
                        c_vec_load = tiled_copy_r2s.retile(tSR_rC).load()
                        e_vec_load = tiled_copy_r2s.retile(tSR_rE).load()
                    if cutlass.const_expr(self.load_residuals_vector):
                        c_vec_load = tiled_copy_r2s.retile(tTR_rC).load()
                        e_vec_load = tiled_copy_r2s.retile(tTR_rE).load()
                    if cutlass.const_expr(self.fused):
                        d_vec = (
                            c_vec_load.to(Float32)
                            + projection_vec.to(Float32)
                            + e_vec_load.to(Float32)
                        ).to(self.d_dtype)
                    else:
                        d_vec = projection_vec.to(self.d_dtype)
                    tRS_rD.store(d_vec)
                    d_buffer = (num_prev_subtiles + subtile_idx) % self.num_d_stage
                    cute.copy(
                        tiled_copy_r2s, tRS_rD, tRS_sD[None, None, None, d_buffer]
                    )
                    cute.arch.fence_proxy("async.shared", space="cta")
                    epilog_sync_barrier.arrive_and_wait()
                    if warp_idx == self.epilog_warp_ids[0]:
                        cute.copy(
                            tma_atom_d,
                            bSG_sD[None, d_buffer],
                            bSG_gD[None, subtile_idx],
                        )
                        d_pipeline.producer_commit()
                        d_pipeline.producer_acquire()
                    epilog_sync_barrier.arrive_and_wait()
                with cute.arch.elect_one():
                    acc_pipeline.consumer_release(acc_consumer_state)
                acc_consumer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            epilog_sync_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)
            d_pipeline.producer_tail()
        if cutlass.const_expr(self.load_residuals_tma):
            if warp_idx == self.epilog_load_warp_id:
                tma_atom_c, bGS_sC, bGS_gC_partitioned = (
                    self.epilog_gmem_copy_and_partition(
                        tidx, tma_atom_c, tCgC, epi_tile, sC, self.c_dtype
                    )
                )
                tma_atom_e, bGS_sE, bGS_gE_partitioned = (
                    self.epilog_gmem_copy_and_partition(
                        tidx, tma_atom_e, tCgE, epi_tile, sE, self.c_dtype
                    )
                )
                tile_sched = utils.StaticPersistentTileScheduler.create(
                    tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
                )
                work_tile = tile_sched.initial_work_tile_info()
                c_pipeline_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_c_stage
                )
                while work_tile.is_valid_tile:
                    cur_tile_coord = work_tile.tile_idx
                    mma_tile_coord_mnl = (
                        cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                        cur_tile_coord[1],
                        cur_tile_coord[2],
                    )
                    bGS_gC = bGS_gC_partitioned[None, None, None, *mma_tile_coord_mnl]
                    bGS_gC = cute.group_modes(bGS_gC, 1, cute.rank(bGS_gC))
                    bGS_gE = bGS_gE_partitioned[None, None, None, *mma_tile_coord_mnl]
                    bGS_gE = cute.group_modes(bGS_gE, 1, cute.rank(bGS_gE))
                    subtile_cnt = cute.size(bGS_gC.shape, mode=[1])
                    for subtile_idx in cutlass.range(subtile_cnt):
                        c_pipeline.producer_acquire(c_pipeline_producer_state)
                        cute.copy(
                            tma_atom_c,
                            bGS_gC[None, subtile_idx],
                            bGS_sC[None, c_pipeline_producer_state.index],
                            tma_bar_ptr=c_pipeline.producer_get_barrier(
                                c_pipeline_producer_state
                            ),
                        )
                        cute.copy(
                            tma_atom_e,
                            bGS_gE[None, subtile_idx],
                            bGS_sE[None, c_pipeline_producer_state.index],
                            tma_bar_ptr=c_pipeline.producer_get_barrier(
                                c_pipeline_producer_state
                            ),
                        )
                        c_pipeline_producer_state.advance()
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()
                c_pipeline.producer_tail(c_pipeline_producer_state)
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    def epilog_tmem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        tAcc: cute.Tensor,
        gC_mnl: cute.Tensor,
        epi_tile: cute.Tile,
        use_2cta_instrs: Union[cutlass.Boolean, bool],
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.cta_tile_shape_mnk,
            self.cd_layout,
            self.c_dtype,
            self.acc_dtype,
            epi_tile,
            use_2cta_instrs,
        )
        # Bound FP32 register liveness while both BF16 residuals are live.
        if self.fused and cute.size(epi_tile[0]) * cute.size(epi_tile[1]) // 128 > 64:
            dp, bits, rep, pack = sm100_utils.get_tmem_copy_properties(copy_atom_t2r)
            if dp == 16:
                op = tcgen05.Ld16x256bOp(tcgen05.Repetition(min(rep, 4)), pack)
            else:
                op = tcgen05.Ld32x32bOp(tcgen05.Repetition(min(rep, 4)), pack)
            copy_atom_t2r = cute.make_copy_atom(op, self.acc_dtype)
        tAcc_epi = cute.flat_divide(tAcc[(None, None), 0, 0, None], epi_tile)
        tiled_copy_t2r = tcgen05.make_tmem_copy(
            copy_atom_t2r, tAcc_epi[None, None, 0, 0, 0]
        )
        thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
        gC_mnl_epi = cute.flat_divide(gC_mnl[(None, None), 0, 0, 0, 0, 0], epi_tile)
        tTR_gC = thr_copy_t2r.partition_D(gC_mnl_epi)
        tTR_rAcc = cute.make_rmem_tensor(
            tTR_gC[None, None, None, 0, 0].shape, self.acc_dtype
        )
        return (tiled_copy_t2r, tTR_tAcc, tTR_rAcc)

    def epilog_smem_copy_and_partition_load(
        self,
        tiled_copy_t2r: cute.TiledCopy,
        tTR_rC: cute.Tensor,
        tidx: cutlass.Int32,
        sC: cute.Tensor,
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        copy_atom_s2r = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.c_dtype)
        tiled_copy_s2r = cute.make_tiled_copy_D(copy_atom_s2r, tiled_copy_t2r)
        thr_copy_s2r = tiled_copy_s2r.get_slice(tidx)
        tSR_sC = thr_copy_s2r.partition_D(sC)
        tSR_rC = tiled_copy_s2r.retile(tTR_rC)
        return (tiled_copy_s2r, tSR_rC, tSR_sC)

    def epilog_smem_copy_and_partition_store(
        self,
        tiled_copy_t2r: cute.TiledCopy,
        tTR_rC: cute.Tensor,
        tidx: cutlass.Int32,
        sC: cute.Tensor,
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        copy_atom_r2s = sm100_utils.get_smem_store_op(
            self.cd_layout, self.d_dtype, self.acc_dtype, tiled_copy_t2r
        )
        tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sC = thr_copy_r2s.partition_D(sC)
        tRS_rC = tiled_copy_r2s.retile(tTR_rC)
        return (tiled_copy_r2s, tRS_rC, tRS_sC)

    def epilog_gmem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        atom: Union[cute.CopyAtom, cute.TiledCopy],
        gC_mnl: cute.Tensor,
        epi_tile: cute.Tile,
        sC: cute.Tensor,
        dtype: Type[cutlass.Numeric],
    ) -> Tuple[cute.CopyAtom, cute.Tensor, cute.Tensor]:
        gC_epi = cute.flat_divide(
            gC_mnl[(None, None), 0, 0, None, None, None], epi_tile
        )
        tma_atom_c = atom
        sC_for_tma_partition = cute.group_modes(sC, 0, 2)
        gC_for_tma_partition = cute.group_modes(gC_epi, 0, 2)
        bSG_sC, bSG_gC = cpasync.tma_partition(
            tma_atom_c,
            0,
            cute.make_layout(1),
            sC_for_tma_partition,
            gC_for_tma_partition,
        )
        return (tma_atom_c, bSG_sC, bSG_gC)

    @staticmethod
    def _compute_stages(
        tiled_mma: cute.TiledMma,
        mma_tiler_mnk: Tuple[int, int, int],
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        epi_tile: cute.Tile,
        c_dtype: Type[cutlass.Numeric],
        d_dtype: Type[cutlass.Numeric],
        cd_layout: utils.LayoutEnum,
        num_smem_capacity: int,
        occupancy: int,
        load_c: bool,
        store_d: bool,
    ) -> Tuple[int, int, int]:
        num_acc_stage = 2
        cta_m = mma_tiler_mnk[0] // cute.size(tiled_mma.thr_id.shape)
        subtiles = (
            cta_m
            * mma_tiler_mnk[1]
            // (cute.size(epi_tile[0]) * cute.size(epi_tile[1]))
        )
        num_c_stage = min(2, subtiles)
        num_d_stage = min(2, subtiles)
        a_smem_layout_stage_one = sm100_utils.make_smem_layout_a(
            tiled_mma, mma_tiler_mnk, a_dtype, 1
        )
        b_smem_layout_staged_one = sm100_utils.make_smem_layout_b(
            tiled_mma, mma_tiler_mnk, b_dtype, 1
        )
        c_smem_layout_staged_one = sm100_utils.make_smem_layout_epi(
            c_dtype, cd_layout, epi_tile, 1
        )
        d_smem_layout_staged_one = sm100_utils.make_smem_layout_epi(
            d_dtype, cd_layout, epi_tile, 1
        )
        ab_bytes_per_stage = cute.size_in_bytes(
            a_dtype, a_smem_layout_stage_one
        ) + cute.size_in_bytes(b_dtype, b_smem_layout_staged_one)
        mbar_helpers_bytes = 1024
        c_bytes_per_stage = cute.size_in_bytes(c_dtype, c_smem_layout_staged_one)
        c_bytes = 2 * c_bytes_per_stage * num_c_stage if load_c else 0
        d_bytes_per_stage = cute.size_in_bytes(d_dtype, d_smem_layout_staged_one)
        d_bytes = d_bytes_per_stage * num_d_stage if store_d else 0
        num_ab_stage = (
            num_smem_capacity // occupancy - (mbar_helpers_bytes + c_bytes + d_bytes)
        ) // ab_bytes_per_stage
        if store_d:
            num_d_stage += (
                num_smem_capacity
                - occupancy * ab_bytes_per_stage * num_ab_stage
                - occupancy * (mbar_helpers_bytes + c_bytes + d_bytes)
            ) // (occupancy * d_bytes_per_stage)
        return (num_acc_stage, num_ab_stage, num_c_stage, num_d_stage)

    @staticmethod
    def _compute_grid(
        d: cute.Tensor,
        cta_tile_shape_mnk: Tuple[int, int, int],
        cluster_shape_mn: Tuple[int, int],
        max_active_clusters: cutlass.Constexpr,
    ) -> Tuple[utils.PersistentTileSchedulerParams, Tuple[int, int, int]]:
        d_shape = cute.slice_(cta_tile_shape_mnk, (None, None, 0))
        gd = cute.zipped_divide(d, tiler=d_shape)
        num_ctas_mnl = gd[0, (None, None, None)].shape
        cluster_shape_mnl = (*cluster_shape_mn, 1)
        tile_sched_params = utils.PersistentTileSchedulerParams(
            num_ctas_mnl, cluster_shape_mnl
        )
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(
            tile_sched_params, max_active_clusters
        )
        return (tile_sched_params, grid)

    @staticmethod
    def _compute_num_tmem_alloc_cols(
        tiled_mma: cute.TiledMma, mma_tiler: Tuple[int, int, int], num_acc_stage: int
    ) -> int:
        acc_shape = tiled_mma.partition_shape_C(mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, num_acc_stage))
        num_tmem_alloc_cols = utils.get_num_tmem_alloc_cols(tCtAcc_fake)
        return num_tmem_alloc_cols
