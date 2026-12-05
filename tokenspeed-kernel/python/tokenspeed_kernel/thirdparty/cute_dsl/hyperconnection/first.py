# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Upstream: qwen4_exp_hc_first_fused.py, sgl-project/sglang@c2f1df56ee2b7c775d2d6bbe463eab9f7a7f24cd
"""Fused hyperconnection residual injection and first projection.

Each CTA pair forms a 256-row residual tile and projects one branch's
unnormalized operand with two tcgen05 MMAs. The reduction kernel applies each
branch's reciprocal RMS to its FP32 partial logits before forming SiLU and the
next injection gate.
"""

from ctypes import c_void_p
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import cute, pipeline, utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from tokenspeed_kernel._triton import libdevice, tl, triton
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.thirdparty.cute_dsl.hyperconnection.common import (
    _asm,
    _bf16_hi,
    _bf16_lo,
    _bf16x2,
    _fma,
    _ldg_v4,
    _st_global_v8,
    _stg_v4,
)

BK = 64


@dsl_user_op
def _shfl_bfly(x, off, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(x), cutlass.Int32(off)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _sts_f32(addr, x, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int32(addr), cutlass.Float32(x)],
        "{ st.shared.f32 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,f",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _lds_f32(addr, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Int32(addr)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _stg_f32(addr, x, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int64(addr), cutlass.Float32(x)],
        "{ st.global.f32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,f",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _lds_v4(addr, *, loc=None, ip=None):
    """16 bytes of shared memory. Side-effecting, so never moved across the barrier
    wait that makes them valid.
    """
    ty = T.i32()
    res = _asm(
        llvm.StructType.get_literal([ty] * 4),
        [cutlass.Int32(addr)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
        side_effects=True,
    )
    return [
        cutlass.Int32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4)
    ]


@dsl_user_op
def _sts_v4(addr, a, b, c, d, *, loc=None, ip=None):
    """16 bytes to shared memory."""
    _asm(
        T.i32(),
        [cutlass.Int32(addr)] + [cutlass.Int32(v) for v in (a, b, c, d)],
        "{ st.shared.v4.b32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }",
        "=r,r,r,r,r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _ldg_f32(addr, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Int64(addr)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _bits(x, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(T.i32(), [cutlass.Float32(x)], "mov.b32 $0, $1;", "=r,f", loc, ip)
    )


@dsl_user_op
def _mul(a, b, *, loc=None, ip=None):
    """`mul.rn.f32`: never contracted into an FMA, so the rounding is the norm's."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _add1(a, *, loc=None, ip=None):
    """`1 + a` in fp32 (`add.rn`): the grouped norm's `(1 + w)`."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a)],
            "add.rn.f32 $0, $1, 0f3F800000;",
            "=f,f",
            loc,
            ip,
        )
    )


class HcFirstFusedKernel:
    """Inject the block output and produce per-branch logits and sums of squares."""

    def __init__(
        self, branches: int, hidden: int, rank: int, packed_rows: int, use_pdl: bool
    ):
        self.hc = branches
        self.hidden = hidden
        self.rank = rank
        self.packed_rows = packed_rows
        self.kt = hidden // BK
        self.use_pdl = use_pdl
        self.num_stages = 4
        self.num_b_stages = 4
        self.groups = 2
        self.acc_dtype = cutlass.Float32
        self.io_dtype = cutlass.BFloat16
        self.cta_group = tcgen05.CtaGroup.TWO
        self.cluster_shape_mn = (2, 1)
        # Balance the two accumulator widths in whole 32-column MMA tiles.
        assert rank > 0 and rank % 64 == 0, "each half-rank must fill 32-column tiles"
        assert (
            packed_rows % 32 == 0 and packed_rows >= rank + branches
        ), "packed projection must fit the rank and injection logits in 32-column tiles"
        half_rank = rank // 2
        self.mma_tiler = (256, packed_rows - half_rank, BK)
        self.mma_tiler1 = (256, half_rank, BK)
        # Two groups of eight warps transform alternating K tiles. The first
        # eight warps also move the two MMA accumulators out of tensor memory.
        self.tw = 16
        self.mma_warp_id = self.tw
        self.tma_warp_id = self.tw + 1
        self.tmb_warp_id = self.tw + 2
        self.threads_per_cta = 32 * (self.tw + 3)
        self.epi_bar_id = 1
        self.tmem_bar_id = 2

        # Populated from the MMA tiles during CuTe tracing.
        self.cluster_layout_vmnk = None
        self.a_smem_staged = self.b_smem_staged = self.b1_smem_staged = None
        self.a_bytes = self.b_bytes = None
        self.num_tmem_cols = 512

    def _setup(self):
        k_major = utils.LayoutEnum.ROW_MAJOR.mma_major_mode()
        tiled_mma = utils.sm100.make_trivial_tiled_mma(
            self.io_dtype,
            self.io_dtype,
            k_major,
            k_major,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler[:2],
        )
        tiled_mma1 = utils.sm100.make_trivial_tiled_mma(
            self.io_dtype,
            self.io_dtype,
            k_major,
            k_major,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler1[:2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.a_smem_staged = utils.sm100.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.io_dtype, self.num_stages
        )
        self.b_smem_staged = utils.sm100.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.io_dtype, self.num_b_stages
        )
        self.b1_smem_staged = utils.sm100.make_smem_layout_b(
            tiled_mma1, self.mma_tiler1, self.io_dtype, self.num_b_stages
        )
        return tiled_mma, tiled_mma1

    @cute.jit
    def __call__(
        self,
        m: cutlass.Int32,
        hc_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        gate_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        ss_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        part2_ptr: cute.Pointer,
        ss2_ptr: cute.Pointer,
        rounds: cutlass.Int32,
        sub_s: cutlass.Int32,
        n_sub: cutlass.Int32,
        grid_pairs: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        width = self.hc * self.hidden
        tiled_mma, tiled_mma1 = self._setup()
        a = cute.make_tensor(
            hc_ptr, cute.make_layout((m, width, 1), stride=(width, 1, 0))
        )
        b = cute.make_tensor(
            b_ptr, cute.make_layout((self.mma_tiler[1], width, 1), stride=(width, 1, 0))
        )
        b1 = cute.make_tensor(
            b_ptr + self.mma_tiler[1] * width,
            cute.make_layout((self.mma_tiler1[1], width, 1), stride=(width, 1, 0)),
        )
        a_one = cute.slice_(self.a_smem_staged, (None, None, None, 0))
        # The raw A tile of a CTA: a plain 1-CTA TMA into the operand stage, transformed
        # in place.
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(),
            a,
            a_one,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        b_op = utils.sm100.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        b_one = cute.slice_(self.b_smem_staged, (None, None, None, 0))
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b, b_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        b1_one = cute.slice_(self.b1_smem_staged, (None, None, None, 0))
        tma_atom_b1, tma_b1 = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b1,
            b1_one,
            self.mma_tiler1,
            tiled_mma1,
            self.cluster_layout_vmnk.shape,
        )
        self.a_bytes = cute.size_in_bytes(self.io_dtype, a_one)
        # The block output's 128 x 64 tile of the same k block (column k mod H), same smem layout as A.
        ymat = cute.make_tensor(
            y_ptr, cute.make_layout((m, self.hidden, 1), stride=(self.hidden, 1, 0))
        )
        tma_atom_y, tma_y = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(),
            ymat,
            a_one,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        # Both MMAs' B, both CTAs of the pair.
        self.b_bytes = (
            cute.size_in_bytes(self.io_dtype, b_one)
            + cute.size_in_bytes(self.io_dtype, b1_one)
        ) * 2
        self.kernel(
            tiled_mma,
            tiled_mma1,
            tma_atom_a,
            tma_a,
            tma_atom_y,
            tma_y,
            tma_atom_b,
            tma_b,
            tma_atom_b1,
            tma_b1,
            w_ptr.toint(),
            gate_ptr.toint(),
            out_ptr.toint(),
            ss_ptr.toint(),
            c_ptr.toint(),
            part2_ptr.toint(),
            ss2_ptr.toint(),
            rounds,
            sub_s,
            n_sub,
            m,
            self.cluster_layout_vmnk,
            self.a_smem_staged,
            self.b_smem_staged,
            self.b1_smem_staged,
        ).launch(
            grid=[2 * grid_pairs, 1, 1],
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    def _item(self, it, pair, npairs, rounds, sub_s):
        """(row tile, stream, k blocks, part, first k block) of this pair's item `it`."""
        is_sub = 1 + ((it - rounds) >> 31)
        u_full = pair + it * npairs
        uu = rounds * npairs + pair // sub_s
        uq = u_full + is_sub * (uu - u_full)
        b = uq % self.hc
        nk = self.kt + is_sub * (self.kt // sub_s - self.kt)
        sub = is_sub * (pair % sub_s)
        return uq // self.hc, b, nk, sub, b * self.kt + sub * nk

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma1: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_y: cute.CopyAtom,
        mY_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_b1: cute.CopyAtom,
        mB1_nkl: cute.Tensor,
        w_base: cutlass.Int64,
        gate_base: cutlass.Int64,
        out_base: cutlass.Int64,
        ss_base: cutlass.Int64,
        c_base: cutlass.Int64,
        part2_base: cutlass.Int64,
        ss2_base: cutlass.Int64,
        rounds: cutlass.Int32,
        sub_s: cutlass.Int32,
        n_sub: cutlass.Int32,
        m: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_staged: cute.ComposedLayout,
        b_smem_staged: cute.ComposedLayout,
        b1_smem_staged: cute.ComposedLayout,
    ):
        hc, hid = self.hc, self.hidden
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        v = bid % 2
        is_leader = v == 0
        pair = bid // 2
        gdx, _, _ = cute.arch.grid_dim()
        npairs = gdx // 2
        # Each persistent pair handles one branch of a row tile per round.
        # Split the final partial wave along K to occupy more CTA pairs.
        n_items = rounds - ((pair - n_sub) >> 31)
        full_rows = cutlass.Int64(rounds) * npairs * (256 // hc)
        lrows = ((cutlass.Int64(m) + 255) // 256) * 256 - full_rows
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cluster_coord = cluster_layout_vmnk.get_flat_coord(cta_rank)
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_y)
        if warp_idx == self.tmb_warp_id:
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_b1)

        @cute.struct
        class SharedStorage:
            raw_full: cute.struct.MemRange[cutlass.Int64, self.num_stages]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.num_b_stages * 2]
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            ss_buf: cute.struct.MemRange[cutlass.Float32, 128]

        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        # Raw tile landed (TMA transaction count), per CTA: the transform warps wait on it.
        raw_full = storage.raw_full.data_ptr()
        if warp_idx == self.tma_warp_id:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.num_stages):
                    cute.arch.mbarrier_init(raw_full + i, 1)
        b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.b_mbar.data_ptr(),
            num_stages=self.num_b_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.b_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        # A operand stages: the TMA warp acquires a stage (the MMA has released it), the
        # transform warps of both CTAs commit it to the leader, the leader's MMA consumes
        # and releases it.
        a_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.a_mbar.data_ptr(),
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 2 * (self.tw // self.groups)
            ),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        a_consumer = a_pipe.make_participants()[1]
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 2 * self.tw
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_bar_id, num_threads=32 * (1 + self.tw)
        )
        tmem = cutlass.memory.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=0,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        sA = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=a_smem_staged.outer,
            byte_alignment=1024,
            swizzle=a_smem_staged.inner,
        )
        sY = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=a_smem_staged.outer,
            byte_alignment=1024,
            swizzle=a_smem_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=b_smem_staged.outer,
            byte_alignment=1024,
            swizzle=b_smem_staged.inner,
        )
        sB1 = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=b1_smem_staged.outer,
            byte_alignment=1024,
            swizzle=b1_smem_staged.inner,
        )

        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        thr_mma = tiled_mma.get_slice(v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        gY_mkl = cute.local_tile(
            mY_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        tCgY = thr_mma.partition_A(gY_mkl)
        tYsY, tYgY = cpasync.tma_partition(
            tma_atom_y,
            0,
            cute.make_layout(1),
            cute.group_modes(sY, 0, 3),
            cute.group_modes(tCgY, 0, 3),
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            cluster_coord[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        gB1_nkl = cute.local_tile(
            mB1_nkl, cute.slice_(self.mma_tiler1, (0, None, None)), (None, None, None)
        )
        tCgB1 = tiled_mma1.get_slice(v).partition_B(gB1_nkl)
        tB1sB1, tB1gB1 = cpasync.tma_partition(
            tma_atom_b1,
            cluster_coord[1],
            b_cta_layout,
            cute.group_modes(sB1, 0, 3),
            cute.group_modes(tCgB1, 0, 3),
        )
        b_mcast = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, cluster_coord, mcast_mode=1
        )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        tCrA1 = tiled_mma1.make_fragment_A(sA)
        tCrB1 = tiled_mma1.make_fragment_B(sB1)
        acc0_fake = tiled_mma.make_fragment_C(
            tiled_mma.partition_shape_C(self.mma_tiler[:2])
        )
        acc1_fake = tiled_mma1.make_fragment_C(
            tiled_mma1.partition_shape_C(self.mma_tiler1[:2])
        )

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        # TMA warp (A, raw)
        if warp_idx == self.tma_warp_id:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            kpb_t = hid // BK
            a_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_stages
            )
            for it in cutlass.range(n_items, unroll=1):
                m_pair, _b, nk, _sub, kt0 = self._item(it, pair, npairs, rounds, sub_s)
                tAgA_t = tAgA[(None, m_pair, None, 0)]
                tYgY_t = tYgY[(None, m_pair, None, 0)]
                for j in cutlass.range(nk, unroll=1):
                    ai = a_state.index
                    a_pipe.producer_acquire(a_state)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            raw_full + ai, 2 * self.a_bytes
                        )
                    cute.copy(
                        tma_atom_a,
                        tAgA_t[(None, kt0 + j)],
                        tAsA[(None, ai)],
                        tma_bar_ptr=raw_full + ai,
                    )
                    cute.copy(
                        tma_atom_y,
                        tYgY_t[(None, (kt0 + j) % kpb_t)],
                        tYsY[(None, ai)],
                        tma_bar_ptr=raw_full + ai,
                    )
                    a_state.advance()

        # TMA warp (B)
        if warp_idx == self.tmb_warp_id:
            for it in cutlass.range(n_items, unroll=1):
                _mp, _b, nk, _sub, kt0 = self._item(it, pair, npairs, rounds, sub_s)
                for j in cutlass.range(nk, unroll=1):
                    handle = b_producer.acquire_and_advance()
                    cute.copy(
                        tma_atom_b,
                        tBgB[(None, 0, kt0 + j, 0)],
                        tBsB[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                        mcast_mask=b_mcast,
                    )
                    cute.copy(
                        tma_atom_b1,
                        tB1gB1[(None, 0, kt0 + j, 0)],
                        tB1sB1[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                        mcast_mask=b_mcast,
                    )
            b_producer.tail()

        # MMA warp
        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc0 = cute.make_tensor(tmem_ptr, acc0_fake.layout)
            tCtAcc1 = cute.make_tensor(tmem_ptr + self.mma_tiler[1], acc1_fake.layout)
            acc_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, 1
            )
            for it in cutlass.range(n_items, unroll=1):
                _mp, _b, nk, _sub, _k0 = self._item(it, pair, npairs, rounds, sub_s)
                if is_leader:
                    acc_pipeline.producer_acquire(acc_state)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    tiled_mma1.set(tcgen05.Field.ACCUMULATE, False)
                    for j in cutlass.range(nk, unroll=1):
                        b_handle = b_consumer.wait_and_advance()
                        a_handle = a_consumer.wait_and_advance()
                        num_kblocks = cute.size(tCrA, mode=[2])
                        for kk in cutlass.range(num_kblocks, unroll_full=True):
                            cute.gemm(
                                tiled_mma,
                                tCtAcc0,
                                tCrA[(None, None, kk, a_handle.index)],
                                tCrB[(None, None, kk, b_handle.index)],
                                tCtAcc0,
                            )
                            cute.gemm(
                                tiled_mma1,
                                tCtAcc1,
                                tCrA1[(None, None, kk, a_handle.index)],
                                tCrB1[(None, None, kk, b_handle.index)],
                                tCtAcc1,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            tiled_mma1.set(tcgen05.Field.ACCUMULATE, True)
                        b_handle.release()
                        a_handle.release()
                    acc_pipeline.producer_commit(acc_state)
                acc_state.advance()
            acc_pipeline.producer_tail(acc_state)

        # transform + epilogue
        if warp_idx < self.tw:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            tmem.allocate(self.num_tmem_cols)
            # Before the transform loop: the MMA warp waits for this allocation, and the
            # MMA must run for the operand ring to drain.
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            # Transform mapping (128B-swizzled K-major 128 x 64 bf16 tile): within its group
            # of `gt` threads, thread t owns the 16-byte chunks at byte offsets 16 (t + gt j),
            # i.e. rows (t >> 3) + (gt / 8) j and the logical 8-column chunk
            # q = (t & 7) ^ ((t >> 3) & 7) of every row it owns. The tile is transformed in
            # place: same offsets in, same out.
            G = self.groups
            gt = 32 * self.tw // G
            nch = 1024 // gt  # chunks a thread
            grp = tidx // gt
            tg = tidx % gt
            q = (tg & 7) ^ ((tg >> 3) & 7)
            op_addr = cutlass.Int32(sA.iterator.toint()) + tg * 16
            op_stage = cute.size_in_bytes(
                self.io_dtype, cute.slice_(a_smem_staged, (None, None, None, 0))
            )
            kpb = hid // BK  # k blocks a stream
            width = hc * hid
            S = self.num_stages
            y_addr = cutlass.Int32(sY.iterator.toint()) + tg * 16
            ss_addr = cutlass.Int32(storage.ss_buf.data_ptr().toint())
            lt = tidx % 128
            half = tidx // 128
            acc_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, 1
            )
            for it in cutlass.range(n_items, unroll=1):
                m_pair, sp, nk, sub, kt0 = self._item(it, pair, npairs, rounds, sub_s)
                # partial / sum-of-squares slot: stream sp in the main [C, m] buffers (part 0), part sub >= 1 of a
                # leftover unit in the [C (sub_s - 1), lrows] side buffers
                is_x = cutlass.Int64(-((-sub) >> 31))
                xslot = cutlass.Int64((sub - 1) * hc + sp)
                jbase = it * self.kt
                row0 = m_pair * 256 + v * 128 + (tg >> 3)
                rows64 = [
                    cutlass.Int64(cutlass.min(row0 + (gt // 8) * jj, m - 1))
                    for jj in range(nch)
                ]
                # 1 for a row inside the tensor (the combined store and the squares), 0 for the tile's padding.
                okr = [
                    1 + ((m - 1 - (row0 + (gt // 8) * jj)) >> 31) for jj in range(nch)
                ]
                # The pair's K range lies in one stream: its gate per row, loaded once.
                br = kt0 // kpb
                gv = [
                    _ldg_f32(gate_base + (rows64[jj] * hc + cutlass.Int64(br)) * 4)
                    for jj in range(nch)
                ]
                ssa = cute.make_rmem_tensor((nch,), cutlass.Float32)
                for jj in cutlass.range_constexpr(nch):
                    ssa[jj] = cutlass.Float32(0.0)
                # 8 bf16 of the norm weight of the group's next k block, one iteration ahead.
                wbuf = cute.make_rmem_tensor((4,), cutlass.Int32)
                kfirst = kt0 + grp
                w0 = _ldg_v4(
                    w_base + cutlass.Int64(kfirst * BK + q * 8) * 2, cutlass.Int32(1)
                )
                for e in cutlass.range_constexpr(4):
                    wbuf[e] = w0[e]
                for j in cutlass.range(grp, nk, G, unroll=1):
                    ww = [wbuf[e] for e in range(4)]
                    ccol = cutlass.Int64((kt0 + j) * BK + q * 8)
                    if j + G < nk:
                        kn = kt0 + j + G
                        wn = _ldg_v4(
                            w_base + cutlass.Int64(kn * BK + q * 8) * 2,
                            cutlass.Int32(1),
                        )
                        for e in cutlass.range_constexpr(4):
                            wbuf[e] = wn[e]
                    w1 = []
                    for word in ww:
                        w1 += [_add1(_bf16_lo(word)), _add1(_bf16_hi(word))]
                    jg = jbase + j
                    ai = jg % S
                    cute.arch.mbarrier_wait(raw_full + ai, (jg // S) % 2)
                    base = op_addr + ai * op_stage
                    ybase = y_addr + ai * op_stage
                    for jj in cutlass.range_constexpr(nch):
                        words = _lds_v4(base + jj * (gt * 16))
                        yy = _lds_v4(ybase + jj * (gt * 16))
                        acc_ss = ssa[jj]
                        cws = []
                        out = []
                        for e in cutlass.range_constexpr(4):
                            # combined = bf16(residual + block * gate): the inject kernel's fma, one rounding.
                            cw = _bf16x2(
                                _fma(_bf16_lo(yy[e]), gv[jj], _bf16_lo(words[e])),
                                _fma(_bf16_hi(yy[e]), gv[jj], _bf16_hi(words[e])),
                            )
                            cws.append(cw)
                            clo = _bf16_lo(cw)
                            chi = _bf16_hi(cw)
                            acc_ss = _fma(clo, clo, acc_ss)
                            acc_ss = _fma(chi, chi, acc_ss)
                            out.append(
                                _bf16x2(_mul(clo, w1[2 * e]), _mul(chi, w1[2 * e + 1]))
                            )
                        ssa[jj] = acc_ss
                        _stg_v4(
                            c_base + (rows64[jj] * width + ccol) * 2,
                            cutlass.Int32(okr[jj]),
                            cws[0],
                            cws[1],
                            cws[2],
                            cws[3],
                        )
                        _sts_v4(base + jj * (gt * 16), *out)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        a_pipe.sync_object_full.arrive(ai, a_pipe.producer_mask)

                # The partial sum of squares per row: the 8 lanes of a row (butterfly, identical on
                # every lane), then group 1's sums handed to group 0 in shared memory (g0 + g1).
                for jj in cutlass.range_constexpr(nch):
                    s = ssa[jj]
                    s = s + _shfl_bfly(s, cutlass.Int32(1))
                    s = s + _shfl_bfly(s, cutlass.Int32(2))
                    s = s + _shfl_bfly(s, cutlass.Int32(4))
                    ssa[jj] = s
                if (grp == 1) & ((tg & 7) == 0):
                    for jj in cutlass.range_constexpr(nch):
                        _sts_f32(ss_addr + ((tg >> 3) + (gt // 8) * jj) * 4, ssa[jj])
                cute.arch.barrier(
                    barrier_id=self.epi_bar_id, number_of_threads=32 * self.tw
                )
                if (grp == 0) & ((tg & 7) == 0):
                    for jj in cutlass.range_constexpr(nch):
                        tot = ssa[jj] + _lds_f32(
                            ss_addr + ((tg >> 3) + (gt // 8) * jj) * 4
                        )
                        if okr[jj] == 1:
                            a_main = ss_base + (cutlass.Int64(sp) * m + rows64[jj]) * 4
                            a_x = (
                                ss2_base + (xslot * lrows + rows64[jj] - full_rows) * 4
                            )
                            _stg_f32(a_main + is_x * (a_x - a_main), tot)
                cute.arch.barrier(
                    barrier_id=self.epi_bar_id, number_of_threads=32 * self.tw
                )

                # Epilogue: warp w reads TMEM lanes 32 (w % 4).. of accumulator w // 4
                # The second accumulator starts after the first MMA tile.
                row = m_pair * 256 + v * 128 + lt
                row64 = cutlass.Int64(row)
                acc_pipeline.consumer_wait(acc_state)
                epi_tile = (128, 16)
                for hh in cutlass.range_constexpr(2):
                    if half == hh:
                        nhh = self.mma_tiler[1] if hh == 0 else self.mma_tiler1[1]
                        acc_t = cute.make_tensor(
                            tmem_ptr + hh * self.mma_tiler[1],
                            (acc0_fake if hh == 0 else acc1_fake).layout,
                        )
                        copy_atom_t2r = utils.sm100.get_tmem_load_op(
                            (128, nhh, BK),
                            utils.LayoutEnum.ROW_MAJOR,
                            self.io_dtype,
                            self.acc_dtype,
                            epi_tile,
                            True,
                        )
                        tAcc_epi = cute.flat_divide(
                            acc_t[((None, None), 0, 0)], epi_tile
                        )
                        tiled_copy_t2r = tcgen05.make_tmem_copy(
                            copy_atom_t2r, tAcc_epi[(None, None, 0, 0)]
                        )
                        thr_copy_t2r = tiled_copy_t2r.get_slice(lt)
                        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
                        tTR_cE = thr_copy_t2r.partition_D(
                            cute.make_identity_tensor(epi_tile)
                        )
                        frag = cute.make_rmem_tensor(tTR_cE.shape, self.acc_dtype)
                        for c in cutlass.range_constexpr(nhh // 16):
                            col = hh * self.mma_tiler[1] + c * 16
                            if cutlass.const_expr(col < self.rank + hc):
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, 0, c)],
                                    frag,
                                )
                                if row < m:
                                    # Unscaled fp32 partial logits of this K range (the combine applies rstd).
                                    p_main = (
                                        out_base
                                        + (
                                            (row64 * hc + cutlass.Int64(sp))
                                            * self.packed_rows
                                            + col
                                        )
                                        * 4
                                    )
                                    p_x = (
                                        part2_base
                                        + (
                                            (
                                                (row64 - full_rows)
                                                * cutlass.Int64(hc * (sub_s - 1))
                                                + xslot
                                            )
                                            * self.packed_rows
                                            + col
                                        )
                                        * 4
                                    )
                                    pbase = p_main + is_x * (p_x - p_main)
                                    for qq in cutlass.range_constexpr(2):
                                        _st_global_v8(
                                            pbase + qq * 32,
                                            [_bits(frag[8 * qq + e]) for e in range(8)],
                                        )
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    acc_pipeline.consumer_release(acc_state)
                acc_state.advance()
            cute.arch.barrier(
                barrier_id=self.epi_bar_id, number_of_threads=32 * self.tw
            )
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


@triton.jit(do_not_specialize=["rows", "full_rows", "tail_rows", "parts"])
def _combine_first_projection(
    partials,
    squares,
    tail_partials,
    tail_squares,
    low,
    totals,
    rstd,
    next_gate,
    rows,
    full_rows,
    tail_rows,
    parts,
    eps,
    RANK: tl.constexpr,
    HC: tl.constexpr,
    HIDDEN: tl.constexpr,
    NCOL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    branch = tl.arange(0, HC)
    col = tl.arange(0, BLOCK)
    valid = (col < RANK + HC)[None, :]
    offset = (row * HC + branch)[:, None] * NCOL + col[None, :]
    logits = tl.load(partials + offset, mask=valid, other=0.0)
    ss = tl.load(squares + branch.to(tl.int64) * rows + row)
    if row >= full_rows:
        tail_row = row - full_rows
        for part in tl.static_range(1, 4):
            if part < parts:
                slot = (part - 1) * HC + branch
                tail_offset = (tail_row * (HC * (parts - 1)) + slot)[:, None] * NCOL
                logits += tl.load(
                    tail_partials + tail_offset + col[None, :], mask=valid, other=0.0
                )
                ss += tl.load(tail_squares + slot.to(tl.int64) * tail_rows + tail_row)

    scale = tl.rsqrt(ss / HIDDEN + eps)
    tl.store(rstd + row * HC + branch, scale)
    acc = tl.sum(logits * scale[:, None], axis=0)
    z = acc * (1.0 / HC)
    tl.store(low + row * RANK + col, z * tl.sigmoid(z), mask=col < RANK)
    gate_col = col - RANK
    tl.store(totals + row * HC + gate_col, acc, mask=(gate_col >= 0) & (gate_col < HC))
    # Only four logits per row need the full-precision sigmoid.
    tl.debug_barrier()
    gate_totals = tl.load(totals + row * HC + branch)
    gate = tl.math.div_rn(
        2.0, 1.0 + libdevice.exp(-tl.math.div_rn(gate_totals, HC * 1.0))
    )
    tl.store(next_gate + row * HC + branch, gate)


@cache
def _compile_first_projection(
    device_index: int,
    branches: int,
    hidden: int,
    rank: int,
    packed_rows: int,
    use_pdl: bool,
):
    # Compile against pointer types and runtime scalars. The cache holds no
    # device storage and is shared by all row counts on this GPU.
    with torch.cuda.device(device_index):
        gm = cute.AddressSpace.gmem
        bf16 = cute.runtime.make_ptr(cutlass.BFloat16, 16, gm, assumed_align=16)
        fp32 = cute.runtime.make_ptr(cutlass.Float32, 16, gm, assumed_align=16)
        return cute.compile(
            HcFirstFusedKernel(branches, hidden, rank, packed_rows, use_pdl),
            cutlass.Int32(0),
            bf16,
            bf16,
            fp32,
            bf16,
            fp32,
            fp32,
            bf16,
            bf16,
            fp32,
            fp32,
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--opt-level 2 --enable-tvm-ffi",
        )


def first_projection(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    first_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inject and project a contiguous four-branch BF16 residual.

    Args:
        block_output: BF16 [rows, hidden] contribution to every branch.
        residual: BF16 [rows, 4 * hidden] residual.
        gate: FP32 [rows, 4] injection gains.
        first_weight: BF16 down/inject projection padded to whole MMA tiles.
        norm_weight: Raw BF16 grouped RMSNorm weight with 4 * hidden elements.
        eps: Variance epsilon applied per branch.
        rank: Number of down-projection rows before the four injection rows.

    Returns:
        BF16 combined residual and SiLU-activated low-rank projection, then
        FP32 projection totals, reciprocal RMS and next injection gains.
    """
    rows, hidden = block_output.shape
    branches = gate.shape[1]
    packed_rows = first_weight.shape[0]
    device = residual.device
    combined = torch.empty_like(residual)
    low = residual.new_empty((rows, rank))
    totals = torch.empty_like(gate)
    rstd = torch.empty_like(gate)
    next_gate = torch.empty_like(gate)
    if rows == 0:
        return combined, low, totals, rstd, next_gate

    # A whole wave must end at a row tile boundary so only the last wave
    # needs the additional split-K storage.
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    pair_capacity = (sms // (2 * branches)) * branches
    tiles = triton.cdiv(rows, 256)
    rounds, tail = divmod(tiles * branches, pair_capacity)
    parts = 1
    for candidate in (4, 2):
        if tail * candidate <= pair_capacity and hidden % (2 * BK * candidate) == 0:
            parts = candidate
            break
    tail_pairs = tail * parts
    grid_pairs = pair_capacity if rounds else tail_pairs
    full_rows = rounds * pair_capacity * (256 // branches)
    tail_rows = tiles * 256 - full_rows

    partials = gate.new_empty((rows, branches, packed_rows))
    squares = gate.new_empty((branches, rows))
    if tail_rows and parts > 1:
        tail_slots = branches * (parts - 1)
        tail_partials = gate.new_empty((tail_rows, tail_slots, packed_rows))
        tail_squares = gate.new_empty((tail_slots, tail_rows))
    else:
        # These pointers are unused when every branch has exactly one part.
        tail_partials, tail_squares = partials, squares

    with torch.cuda.device(device):
        kernel = _compile_first_projection(
            device.index, branches, hidden, rank, packed_rows, pdl_enabled()
        )
        kernel(
            rows,
            c_void_p(residual.data_ptr()),
            c_void_p(norm_weight.data_ptr()),
            c_void_p(gate.data_ptr()),
            c_void_p(first_weight.data_ptr()),
            c_void_p(partials.data_ptr()),
            c_void_p(squares.data_ptr()),
            c_void_p(block_output.data_ptr()),
            c_void_p(combined.data_ptr()),
            c_void_p(tail_partials.data_ptr()),
            c_void_p(tail_squares.data_ptr()),
            rounds,
            parts,
            tail_pairs,
            grid_pairs,
            torch.cuda.current_stream(device),
        )
        _combine_first_projection[(rows,)](
            partials,
            squares,
            tail_partials,
            tail_squares,
            low,
            totals,
            rstd,
            next_gate,
            rows,
            full_rows,
            tail_rows,
            parts,
            eps,
            rank,
            branches,
            hidden,
            packed_rows,
            triton.next_power_of_2(rank + branches),
            num_warps=2,
        )
    return combined, low, totals, rstd, next_gate
