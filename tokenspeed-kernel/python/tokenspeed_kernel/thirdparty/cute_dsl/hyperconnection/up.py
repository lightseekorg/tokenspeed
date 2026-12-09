# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from TensorRT-LLM's qwen4_exp_hc_up_gate_mean_rstd.py.
# https://github.com/NVIDIA/TensorRT-LLM/tree/fe3b5ddcbb48a786a51e1ff11121c9abe12c779c

"""Two-CTA up projection with the stream normalization, gate and mean in its epilogue.

A pair of CTAs multiplies 256 rows of the low-rank activation by 32 hidden
columns from each of the four streams. It retains the activation tile in shared
memory while it walks consecutive hidden slices. Two sets of eight epilogue
warps alternate tiles. Each warp set loads one stream at a time, reduces all
four streams in FP32, and stores the final BF16 result.
"""

from ctypes import c_void_p
from threading import Lock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import make_fake_tensor, make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.thirdparty.cute_dsl.hyperconnection.common import (
    _asm,
    _bf16x2,
    _st_global_v8,
)

# A 128-column MMA tile contains 32 hidden columns from each stream.
_BLOCK_H = 32
_SUB = 16
# Two sets of eight epilogue warps process alternate tiles.
_SETS = 2
_SET_WARPS = 8
# Independent rings stage the up weights and MMA accumulators.
_B_STAGES = 8
_ACC_STAGES = 4


@dsl_user_op
def _ldg_v4_f32(addr, *, loc=None, ip=None):
    """Four fp32 values at a 16-byte aligned global address."""
    ty = T.f32()
    res = _asm(
        llvm.StructType.get_literal([ty] * 4),
        [cutlass.Int64(addr)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc,
        ip,
    )
    return [
        cutlass.Float32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip))
        for i in range(4)
    ]


@dsl_user_op
def _lds_v4_f32(addr, *, loc=None, ip=None):
    """Four fp32 values at a 16-byte aligned shared address (side-effecting: ordered
    after the stage wait).
    """
    ty = T.f32()
    res = _asm(
        llvm.StructType.get_literal([ty] * 4),
        [cutlass.Int32(addr)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        loc,
        ip,
        side_effects=True,
    )
    return [
        cutlass.Float32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip))
        for i in range(4)
    ]


@dsl_user_op
def _bulk_g2s(dst, src, nbytes: int, mbar, *, loc=None, ip=None):
    """One non-tensor bulk copy global -> this CTA's shared memory, completing on
    `mbar`.
    """
    _asm(
        T.i32(),
        [cutlass.Int32(dst), cutlass.Int64(src), cutlass.Int32(mbar)],
        "{ cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$1], [$2], "
        + str(nbytes)
        + ", [$3]; mov.u32 $0, 0; }",
        "=r,r,l,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _gate2(z0, z1, xw, wa, wb, hr, a0, a1, first: bool, *, loc=None, ip=None):
    """One column pair of one stream on the packed fp32 pipe (`f32x2`: each lane is
    the scalar `.rn` operation): `t = tanh.approx(z * 0.5)`, `g = fma(t, hr, hr)`,
    `xw = x * w1`, `acc = fma(g, xw, acc)` (`g * xw` for the first stream). `xw` is
    the stream's bf16x2 word (element 2j in the low half), widened exactly by bit
    shifts.
    """
    tail = (
        "mul.rn.f32x2 a, t, x; "
        if first
        else "mov.b64 a, {$8, $9}; fma.rn.f32x2 a, t, x, a; "
    )
    text = (
        "{ .reg .b64 z, h, t, x, w, a; .reg .f32 c, t0, t1; .reg .b32 xl, xh; "
        "mov.f32 c, 0f3F000000; mov.b64 h, {c, c}; "
        "mov.b64 z, {$2, $3}; mul.rn.f32x2 z, z, h; "
        "mov.b64 {t0, t1}, z; tanh.approx.f32 t0, t0; tanh.approx.f32 t1, t1; "
        "mov.b64 t, {t0, t1}; mov.b64 h, {$7, $7}; fma.rn.f32x2 t, t, h, h; "
        "shl.b32 xl, $4, 16; and.b32 xh, $4, 0xFFFF0000; mov.b64 x, {xl, xh}; "
        "mov.b64 w, {$5, $6}; mul.rn.f32x2 x, x, w; " + tail + "mov.b64 {$0, $1}, a; }"
    )
    ty = T.f32()
    res = _asm(
        llvm.StructType.get_literal([ty, ty]),
        [
            cutlass.Float32(z0),
            cutlass.Float32(z1),
            cutlass.Int32(xw),
            cutlass.Float32(wa),
            cutlass.Float32(wb),
            cutlass.Float32(hr),
            cutlass.Float32(a0),
            cutlass.Float32(a1),
        ],
        text,
        "=f,=f,f,f,r,f,f,f,f,f",
        loc,
        ip,
    )
    return [
        cutlass.Float32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip))
        for i in range(2)
    ]


class UpGateMeanKernel:
    """Fuse a two-CTA up projection with the gate and branch reduction."""

    def __init__(self, hc: int, hidden: int, rank: int, use_pdl: bool):
        assert rank % 64 == 0 and hidden % _BLOCK_H == 0 and hc == 4
        self.bh = _BLOCK_H
        self.sub = _SUB
        self.hc, self.hidden, self.rank = hc, hidden, rank
        self.use_pdl = use_pdl
        self.kb = rank // 64
        self.acc_dtype = cutlass.Float32
        self.io_dtype = cutlass.BFloat16
        self.mma_tiler = (256, hc * self.bh, 64)
        self.cta_group = tcgen05.CtaGroup.TWO
        self.cluster_shape_mn = (2, 1)
        self.epi_sets = _SETS
        self.set_warps = _SET_WARPS
        self.epi_warps = _SETS * _SET_WARPS
        self.mma_warp_id = self.epi_warps
        self.tma_warp_id = self.epi_warps + 1
        self.nrm_warp_id = self.epi_warps + 2
        self.threads_per_cta = 32 * (self.epi_warps + 3)
        self.num_b_stage = _B_STAGES
        self.num_n_stage = self.epi_sets * hc
        self.num_acc_stage = _ACC_STAGES
        self.acc_shift = _ACC_STAGES.bit_length() - 1
        self.set_shift = _SETS.bit_length() - 1
        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.n_box = (128, self.bh)
        # One TMA box of BF16 residuals and one bulk copy of FP32 norm weights.
        self.num_n_bytes = self.n_box[0] * self.bh * 2 + self.bh * 4

    @cute.jit
    def __call__(
        self,
        m: cutlass.Int32,
        low_ptr: cute.Pointer,
        up_ptr: cute.Pointer,
        hc_ptr: cute.Pointer,
        mixed: cute.Tensor,
        rstd_ptr: cute.Pointer,
        w1_ptr: cute.Pointer,
        max_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        bh, hc, hid, rank = self.bh, self.hc, self.hidden, self.rank
        nt = hid // bh
        width = hc * hid
        a = cute.make_tensor(
            low_ptr, cute.make_layout((m, rank, 1), stride=(rank, 1, 0))
        )
        # The `[C*H, R]` up weight viewed as N = (32 hidden, C streams, H/32 slices): an
        # MMA tile's N is one hidden slice of every stream.
        b = cute.make_tensor(
            up_ptr,
            cute.make_layout(
                ((bh, hc, nt), rank, 1), stride=((rank, hid * rank, bh * rank), 1, 0)
            ),
        )
        nrm = cute.make_tensor(hc_ptr, cute.make_layout((m, width), stride=(width, 1)))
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
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        a_smem_layout_staged = utils.sm100.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.io_dtype, self.kb
        )
        b_smem_layout_staged = utils.sm100.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.io_dtype, self.num_b_stage
        )
        n_smem_layout_staged = utils.sm100.make_smem_layout_epi(
            self.io_dtype, utils.LayoutEnum.ROW_MAJOR, self.n_box, self.num_n_stage
        )
        a_op = utils.sm100.cluster_shape_to_tma_atom_A(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        a_smem = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a, a_smem, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
        )
        b_op = utils.sm100.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        b_smem = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b, b_smem, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
        )
        tma_atom_n, tma_n = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            nrm,
            cute.select(n_smem_layout_staged, mode=[0, 1]),
            self.n_box,
        )
        # Both CTAs' A (all k blocks) / B stage land on the leader's barrier.
        a_bytes = cute.size_in_bytes(self.io_dtype, a_smem) * self.kb * 2
        b_bytes = cute.size_in_bytes(self.io_dtype, b_smem) * 2
        total = ((m - 1) // 256 + 1) * nt
        ncl = cutlass.min(total, max_clusters)
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_a,
            tma_atom_b,
            tma_b,
            tma_atom_n,
            tma_n,
            mixed.iterator.toint(),
            rstd_ptr.toint(),
            w1_ptr.toint(),
            m,
            total,
            a_bytes,
            b_bytes,
            cluster_layout_vmnk,
            a_smem_layout_staged,
            b_smem_layout_staged,
            n_smem_layout_staged,
        ).launch(
            grid=[2 * ncl, 1, 1],
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_n: cute.CopyAtom,
        mN_mn: cute.Tensor,
        mixed_base: cutlass.Int64,
        rstd_base: cutlass.Int64,
        w1_base: cutlass.Int64,
        m: cutlass.Int32,
        total: cutlass.Int32,
        a_bytes: cutlass.Constexpr,
        b_bytes: cutlass.Constexpr,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        n_smem_layout_staged: cute.ComposedLayout,
    ):
        hc, hid, bh, sub = self.hc, self.hidden, self.bh, self.sub
        nt = hid // bh
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
        if warp_idx == self.nrm_warp_id:
            cpasync.prefetch_descriptor(tma_atom_n)
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        v = bid % 2
        is_leader = v == 0
        cl = bid // 2
        ncl = nblk // 2
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cluster_coord = cluster_layout_vmnk.get_flat_coord(cta_rank)
        # The pair's contiguous range [t0, t1) of (256-row tile, hidden slice) tiles,
        # row-tile-major.
        t0 = cutlass.Int32(cutlass.Int64(cl) * total // ncl)
        t1 = cutlass.Int32(cutlass.Int64(cl + 1) * total // ncl)
        m_first = t0 // nt
        m_last = (t1 - 1) // nt

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.num_b_stage * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            n_mbar: cute.struct.MemRange[cutlass.Int64, self.num_n_stage * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        a_producer, a_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.a_mbar.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=a_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.b_mbar.data_ptr(),
            num_stages=self.num_b_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=b_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        # An accumulator stage is consumed by one set's warps in each CTA.
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 2 * self.set_warps
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        # combined / (1 + w) stages are per CTA (each CTA its own rows), one set's warps
        # consuming each.
        n_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.n_mbar.data_ptr(),
            num_stages=self.num_n_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.set_warps
            ),
            tx_count=self.num_n_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )
        n_producer = n_pipe.make_participants()[0]
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * (1 + self.epi_warps),
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=0,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        sA = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_staged.inner,
        )
        sN = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=n_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=n_smem_layout_staged.inner,
        )
        sW = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=cute.make_layout((bh, self.num_n_stage), stride=(1, bh)),
            byte_alignment=128,
        )

        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        gN_box = cute.local_tile(mN_mn, self.n_box, (None, None))
        thr_mma = tiled_mma.get_slice(v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        a_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            cluster_coord[2],
            a_cta_layout,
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
        tNsN, tNgN = cpasync.tma_partition(
            tma_atom_n,
            0,
            cute.make_layout(1),
            cute.group_modes(sN, 0, 2),
            cute.group_modes(gN_box, 0, 2),
        )
        a_mcast = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, cluster_coord, mcast_mode=2
        )
        b_mcast = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, cluster_coord, mcast_mode=1
        )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(
            cute.append(acc_shape, self.num_acc_stage)
        )

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        # TMA loads from both CTAs complete on the leading CTA.
        if warp_idx == self.tma_warp_id:
            for mi in cutlass.range(m_first, m_last + 1, 1, unroll=1):
                a_handle = a_producer.acquire_and_advance()
                for kb in cutlass.range_constexpr(self.kb):
                    cute.copy(
                        tma_atom_a,
                        tAgA[(None, mi, kb, 0)],
                        tAsA[(None, kb)],
                        tma_bar_ptr=a_handle.barrier,
                        mcast_mask=a_mcast,
                    )
                n_lo = cutlass.max(t0 - mi * nt, 0)
                n_hi = cutlass.min(t1 - mi * nt, nt)
                for n in cutlass.range(n_lo, n_hi, 1, unroll=1):
                    for kb in cutlass.range_constexpr(self.kb):
                        handle = b_producer.acquire_and_advance()
                        cute.copy(
                            tma_atom_b,
                            tBgB[(None, n, kb, 0)],
                            tBsB[(None, handle.index)],
                            tma_bar_ptr=handle.barrier,
                            mcast_mask=b_mcast,
                        )
            a_producer.tail()
            b_producer.tail()

        # Stage one stream of combined residuals and affine weights per slot.
        if warp_idx == self.nrm_warp_id:
            sw_base = cutlass.Int32(sW.iterator.toint())
            for mi in cutlass.range(m_first, m_last + 1, 1, unroll=1):
                n_lo = cutlass.max(t0 - mi * nt, 0)
                n_hi = cutlass.min(t1 - mi * nt, nt)
                for n in cutlass.range(n_lo, n_hi, 1, unroll=1):
                    for s in cutlass.range_constexpr(hc):
                        handle = n_producer.acquire_and_advance()
                        with cute.arch.elect_one():
                            _bulk_g2s(
                                sw_base + handle.index * (bh * 4),
                                w1_base + cutlass.Int64(s * hid + n * bh) * 4,
                                bh * 4,
                                cutlass.Int32(handle.barrier.toint()),
                            )
                        cute.copy(
                            tma_atom_n,
                            tNgN[(None, 2 * mi + v, s * nt + n)],
                            tNsN[(None, handle.index)],
                            tma_bar_ptr=handle.barrier,
                        )
            n_producer.tail()

        # The leading CTA issues the two-CTA MMA.
        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            # Both CTAs walk the tiles (the accumulator state advances in both); the
            # leader issues.
            for mi in cutlass.range(m_first, m_last + 1, 1, unroll=1):
                n_lo = cutlass.max(t0 - mi * nt, 0)
                n_hi = cutlass.min(t1 - mi * nt, nt)
                if is_leader:
                    a_handle = a_consumer.wait_and_advance()
                    for n in cutlass.range(n_lo, n_hi, 1, unroll=1):
                        tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]
                        acc_pipeline.producer_acquire(acc_state)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for kb in cutlass.range_constexpr(self.kb):
                            handle = b_consumer.wait_and_advance()
                            num_kblocks = cute.size(tCrA, mode=[2])
                            for kk in cutlass.range(num_kblocks, unroll_full=True):
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc,
                                    tCrA[(None, None, kk, kb)],
                                    tCrB[(None, None, kk, handle.index)],
                                    tCtAcc,
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            handle.release()
                        acc_pipeline.producer_commit(acc_state)
                        acc_state.advance()
                    a_handle.release()
                else:
                    for n in cutlass.range(n_lo, n_hi, 1, unroll=1):
                        acc_state.advance()
            acc_pipeline.producer_tail(acc_state)

        # Each CTA reduces and writes its own rows.
        if warp_idx < self.epi_warps:
            num_cols = utils.get_num_tmem_alloc_cols(tCtAcc_fake, arch="sm_100")
            tmem.allocate(num_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            # Set `eset` takes the pair's tiles t0 + eset, t0 + eset + SETS, ...; thread
            # (grp, lt) of a set owns row lt of the CTA's 128 and columns
            # [grp * 16, grp * 16 + 16) of the tile's 32.
            eset = warp_idx // self.set_warps
            lt = tidx % 128
            grp = (tidx // 128) % 2
            epi_tile = (128, sub)
            copy_atom_t2r = utils.sm100.get_tmem_load_op(
                (128, self.mma_tiler[1], self.mma_tiler[2]),
                utils.LayoutEnum.ROW_MAJOR,
                self.io_dtype,
                self.acc_dtype,
                epi_tile,
                True,
            )
            tAcc_epi = cute.flat_divide(
                tCtAcc_base[((None, None), 0, 0, None)], epi_tile
            )
            tiled_copy_t2r = tcgen05.make_tmem_copy(
                copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
            )
            thr_copy_t2r = tiled_copy_t2r.get_slice(lt)
            tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
            tTR_sN = thr_copy_t2r.partition_D(cute.flat_divide(sN, epi_tile))
            sw_addr = cutlass.Int32(sW.iterator.toint())
            frag_shape = tTR_sN[(None, None, None, 0, 0, 0)].shape
            rAcc = cute.make_rmem_tensor(frag_shape, self.acc_dtype)
            rN = cute.make_rmem_tensor(frag_shape, self.io_dtype)
            # sigmoid(z) * r / C = fma(tanh(z / 2), r / 2C, r / 2C): the stream mean and the
            # norm's rstd folded into the gate.
            scale = cutlass.Float32(0.5 / hc)

            # The rows' rstd, reloaded when the row tile changes.
            mi_cur = cutlass.Int32(-1)
            rs0 = cutlass.Float32(0.0)
            rs1 = cutlass.Float32(0.0)
            rs2 = cutlass.Float32(0.0)
            rs3 = cutlass.Float32(0.0)
            for t in cutlass.range(t0 + eset, t1, self.epi_sets, unroll=1):
                j = t - t0
                acc_state = pipeline.PipelineState(
                    self.num_acc_stage,
                    j,
                    j & (self.num_acc_stage - 1),
                    (j >> self.acc_shift) & 1,
                )
                mi = t // nt
                n = t - mi * nt
                row = mi * 256 + v * 128 + lt
                row_ok = row < m
                if mi != mi_cur:
                    rs0, rs1, rs2, rs3 = _ldg_v4_f32(
                        rstd_base + cutlass.Int64(cutlass.min(row, m - 1)) * (hc * 4)
                    )
                    mi_cur = mi
                rs = [rs0, rs1, rs2, rs3]
                col0 = n * bh + grp * sub
                acc_pipeline.consumer_wait(acc_state)
                acc = [cutlass.Float32(0.0)] * sub
                for s in cutlass.range_constexpr(hc):
                    cute.copy(
                        tiled_copy_t2r,
                        tTR_tAcc[(None, None, None, 0, 2 * s + grp, acc_state.index)],
                        rAcc,
                    )
                    # tcgen05.wait::ld: the stream's accumulator columns are in registers;
                    # after the last stream the stage goes back before the math.
                    cute.arch.fence_view_async_tmem_load()
                    if cutlass.const_expr(s == hc - 1):
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_state)
                    hrs = rs[s] * scale
                    q = j * hc + s
                    # Each set owns one stage per stream. Its phase flips on each reuse.
                    n_state = pipeline.PipelineState(
                        self.num_n_stage, q, eset * hc + s, (j >> self.set_shift) & 1
                    )
                    n_pipe.consumer_wait(n_state)
                    cute.autovec_copy(
                        tTR_sN[(None, None, None, 0, grp, n_state.index)], rN
                    )
                    waddr = sw_addr + (n_state.index * bh + grp * sub) * 4
                    w1 = []
                    for c4 in cutlass.range_constexpr(sub // 4):
                        w1 += _lds_v4_f32(waddr + c4 * 16)
                    xw = cute.recast_tensor(rN, cutlass.Int32)
                    for k in cutlass.range_constexpr(sub // 2):
                        acc[2 * k], acc[2 * k + 1] = _gate2(
                            rAcc[2 * k],
                            rAcc[2 * k + 1],
                            xw[k],
                            w1[2 * k],
                            w1[2 * k + 1],
                            hrs,
                            acc[2 * k],
                            acc[2 * k + 1],
                            s == 0,
                        )
                    # Every read of the stage (combined, (1 + w)) is performed before it is
                    # handed back.
                    cute.arch.fence_acq_rel_cta()
                    cute.arch.sync_warp()
                    n_pipe.consumer_release(n_state)  # lane 0 of each warp arrives
                words = [_bf16x2(acc[2 * k], acc[2 * k + 1]) for k in range(sub // 2)]
                if row_ok:
                    _st_global_v8(
                        mixed_base + (cutlass.Int64(row) * hid + col0) * 2, words
                    )

            cute.arch.barrier(
                barrier_id=self.epilog_sync_bar_id,
                number_of_threads=32 * self.epi_warps,
            )
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


_compiled = {}
_compile_lock = Lock()


def _launcher(device: torch.device, hc: int, hidden: int, rank: int, use_pdl: bool):
    key = (device, hc, hidden, rank, use_pdl)
    if key not in _compiled:
        with _compile_lock, torch.cuda.device(device):
            if key not in _compiled:
                rows = cute.sym_int()
                output = make_fake_tensor(
                    cutlass.BFloat16, (rows, hidden), (hidden, 1), assumed_align=32
                )
                gm = cute.AddressSpace.gmem
                bf16 = make_ptr(cutlass.BFloat16, 0, gm, assumed_align=16)
                fp32 = make_ptr(cutlass.Float32, 0, gm, assumed_align=16)
                _compiled[key] = cute.compile(
                    UpGateMeanKernel(hc, hidden, rank, use_pdl),
                    cutlass.Int32(1),
                    bf16,
                    bf16,
                    bf16,
                    output,
                    fp32,
                    fp32,
                    max_clusters=utils.HardwareInfo(
                        device_id=device.index
                    ).get_max_active_clusters(2),
                    stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                    options="--opt-level 2 --enable-tvm-ffi",
                )
    return _compiled[key]


def up_gate_mean(
    low: torch.Tensor,
    up_t: torch.Tensor,
    combined: torch.Tensor,
    rstd: torch.Tensor,
    norm_w1: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    """Return the BF16 mean of the gated, RMS-normalized streams, shaped [T, H].

    Args:
        low: Contiguous BF16 [T, R] bottleneck activation.
        up_t: BF16 [R, C*H] transpose view of the contiguous [C*H, R] up weight.
        combined: Contiguous BF16 [T, C*H] residual streams.
        rstd: Contiguous FP32 [T, C] reciprocal RMS per stream.
        norm_w1: Contiguous FP32 [C*H] normalization multiplier including the unit offset.
        hc_count: Number of streams (four).
    """
    rows, rank = low.shape
    hidden = combined.shape[1] // hc_count
    output = low.new_empty((rows, hidden))
    if rows:
        # Pipeline state counts stream tiles in int32. Address arithmetic widens
        # the row before multiplying by the storage stride.
        if (
            rows > 2**31 - 1
            or ((rows + 255) // 256) * (hidden // _BLOCK_H) * hc_count >= 2**31
        ):
            raise ValueError("prefill exceeds the up-projection tile index range")
        _launcher(low.device, hc_count, hidden, rank, pdl_enabled())(
            rows,
            c_void_p(low.data_ptr()),
            c_void_p(up_t.data_ptr()),
            c_void_p(combined.data_ptr()),
            output,
            c_void_p(rstd.data_ptr()),
            c_void_p(norm_w1.data_ptr()),
        )
    return output
