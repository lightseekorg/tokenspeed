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

"""Persistent MXFP8 x MXFP4 MoE down projection on trtllm-gen route layouts.

The inputs are exactly what the trtllm-gen FC1 leaves for its FC2: permuted
MXFP8 rows with R8c4 group-32 scales, route tiles of ``tile_n`` rows with an
expert and a row limit each, and the shuffled W2 with R128c4 scales. Each CTA
walks (route tile, 128-row hidden tile) units through one TMA ring, so the
next units' weights stream while the current one finishes. Every output is
the K-ordered chain of block-scaled MMAs (the native FC2 config's K) into FP32
that the trtllm-gen FC2 issues, rounded once to BF16.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import cutlass.utils.rubin_helpers as sm107_utils
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05.mma import CollectorOp
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.common.primitives import (
    bf16x2,
    load_tmem,
)

_TILE_M = 128
_TILE_K = 128
_SF_VEC = 32
# Weights stream once per call: evict them from L2 before the reused route rows.
_EVICT_FIRST = Int64(0x12F0000000000000)


def _s2t_broadcast_layout(smem_layout: cute.Layout) -> cute.Layout:
    """Add the stride-0 mode of 4 to the row mode of a compact scale layout.

    With it, the 4x32x128b ``tcgen05.cp`` atom reads each 32-row slab of scales
    once and writes it to all four 32-lane TMEM sub-partitions.

    Args:
        smem_layout: The compact (zero-stride modes dropped) shared-memory layout
            of one operand's staged scale atoms.

    Returns:
        The same layout with the broadcast mode, in the S2T copy's mode order.
    """
    mn = cute.get(smem_layout, mode=[0, 0])
    mn = cute.append(mn, cute.make_layout((4), stride=(0)))
    layout = cute.append(cute.group_modes(mn, 0), cute.get(smem_layout, mode=[0, 1]))
    layout = cute.append(cute.group_modes(layout, 0), cute.get(smem_layout, mode=[1]))
    layout = cute.append(layout, cute.get(smem_layout, mode=[2]))
    return cute.append(layout, cute.get(smem_layout, mode=[3]))


class Mxfp4DownKernel:
    """FC2 of ``tile_n``-row route tiles: out[rows, hidden] = x[rows, k] @ w[e, hidden, k]^T.

    One compile serves every row and route-tile count; the attributes below are
    fixed for it.

    Attributes:
        tile_n: Rows per route tile, a multiple of 8 in [8, 128].
        hidden: Output width (FC2 N), a multiple of 128.
        k: Reduction width (FC2 K, the expert intermediate size), a multiple of 128.
        experts: Local experts in the weight tensors.
        mma_k: K per block-scaled MMA instruction, 32 or 64 (the native FC2
            config's).
        enable_pdl: Whether the launch is a programmatic dependent of FC1.
        a_smem_dtype: Shared-memory element type of the weights: packed E2M1 for
            K64 MMAs, byte containers (Int8) for K32 ones.
        k_tiles: 128-wide K stages per unit (``k / 128``).
        m_tiles: 128-row hidden tiles per route tile (``hidden / 128``).
        num_ab_stage: Stages of the operand ring (weights, their scales, FC1 rows).
        num_acc_stage: FP32 TMEM accumulators (``min(4, 448 // tile_n)``).
        mma_tiler: The (128, tile_n, 128) M x N x K tile of one stage.
        cta_group: ``tcgen05.CtaGroup.ONE``: each CTA issues its own MMAs.
        acc_dtype: ``Float32``, the TMEM accumulator type.
        epi_warps, mma_warp, tma_warp, threads: Warps 0-3 store, warp 4 issues
            MMAs, warp 5 loads; 192 threads per CTA.
        tmem_alloc_barrier: Named barrier 1 over the epilogue and MMA warps
            (160 threads), the TMEM allocator's barrier for retrieving the
            allocated address.
        epi_barrier: Named barrier 2 over the four epilogue warps (128 threads).
        sfb_rows_per_lane: FC1 scale rows each MMA-warp lane fills per stage.
        num_acc_tmem_cols, num_tmem_alloc_cols: TMEM columns of the
            accumulators and of the whole allocation (512).
        tiled_mma, *_smem_layout_staged, tCtSFA_layout, tCtSFB_layout,
        num_sfa_tmem_cols, num_tma_load_bytes, shared_storage: CuTe objects
            and sizes built while ``__call__`` traces; ``None`` until then.
    """

    def __init__(
        self,
        tile_n: int,
        hidden: int,
        k: int,
        experts: int,
        mma_k: int,
        stages: int,
        enable_pdl: bool,
    ):
        if (
            hidden % _TILE_M != 0
            or k % _TILE_K != 0
            or tile_n % 8 != 0
            or not 8 <= tile_n <= 128
        ):
            raise ValueError("unsupported down projection geometry")
        if mma_k not in (32, 64):
            raise ValueError(f"unsupported block-scaled MMA K {mma_k}")
        self.enable_pdl = enable_pdl
        self.mma_k = mma_k
        # K32 MXF8F6F4 MMAs read E2M1 from byte containers; K64 ones read it packed.
        self.a_smem_dtype = cutlass.Int8 if mma_k == 32 else cutlass.Float4E2M1FN
        self.tile_n, self.hidden, self.k, self.experts = tile_n, hidden, k, experts
        self.k_tiles = k // _TILE_K
        self.m_tiles = hidden // _TILE_M
        self.num_ab_stage = stages
        self.mma_tiler = (_TILE_M, tile_n, _TILE_K)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.acc_dtype = Float32
        self.num_acc_stage = min(4, 448 // tile_n)
        self.epi_warps = (0, 1, 2, 3)
        self.mma_warp = 4
        self.tma_warp = 5
        self.threads = 32 * 6
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=32 * 5
        )
        self.epi_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
        # Rows of the scale atom each MMA warp lane fills per k-tile.
        self.sfb_rows_per_lane = (tile_n + 31) // 32
        self.num_acc_tmem_cols = tile_n * self.num_acc_stage
        self.num_tmem_alloc_cols = 512
        # CuTe objects built while ``__call__`` traces (``_setup``), then fixed for the compile.
        self.tiled_mma: cute.TiledMma | None = None
        self.a_smem_layout_staged: cute.ComposedLayout | None = None
        self.b_smem_layout_staged: cute.ComposedLayout | None = None
        self.sfa_smem_layout_staged: cute.Layout | None = None
        self.sfb_smem_layout_staged: cute.Layout | None = None
        self.tCtSFA_layout: cute.Layout | None = None
        self.tCtSFB_layout: cute.Layout | None = None
        self.num_sfa_tmem_cols: int | None = None
        self.num_tma_load_bytes: int | None = None
        self.shared_storage: type | None = None

    def _setup(self) -> None:
        """Build the CuTe MMA and layout state while ``__call__`` traces.

        Sets ``tiled_mma``, the staged shared-memory layouts of the weights, the
        FC1 rows and both scale operands, the scales' TMEM layouts and
        ``num_sfa_tmem_cols``.
        """
        operands = (
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            cutlass.Float8E8M0FNU,
            _SF_VEC,
            self.cta_group,
        )
        if self.mma_k == 64:
            self.tiled_mma = sm107_utils.make_blockscaled_trivial_tiled_mma(
                *operands,
                (_TILE_M, self.tile_n, 64),
                a_collector_op=CollectorOp.DISCARD,
                b_collector_op=CollectorOp.DISCARD,
            )
        else:
            self.tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
                *operands, (_TILE_M, self.tile_n)
            )
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, self.a_smem_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.num_ab_stage
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            self.tiled_mma, self.mma_tiler, _SF_VEC, self.num_ab_stage
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            self.tiled_mma, self.mma_tiler, _SF_VEC, self.num_ab_stage
        )
        self.tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            self.tiled_mma,
            self.mma_tiler,
            _SF_VEC,
            cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0)),
        )
        self.tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            self.tiled_mma,
            self.mma_tiler,
            _SF_VEC,
            cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0)),
        )
        self.num_sfa_tmem_cols = (
            cute.cosize(cute.recast_layout(32, 8, self.tCtSFA_layout)) & 0xFFFF
        )

    def _s2t(self, sSF: cute.Tensor, tSF: cute.Tensor) -> tuple:
        """Build the shared-memory-to-TMEM copy of one operand's block scales.

        The copy is ``tcgen05.cp`` with the 4x32x128b atom: each instruction
        moves a 32-row by 128-bit slab of E8M0 scales from a shared-memory
        descriptor into TMEM. Zero-stride modes of both layouts are dropped first
        (``filter_zeros``), and the source layout gains a stride-0 mode of 4 in
        front of its row mode, so the atom reads each 32-row slab once and
        replicates it across the four 32-lane TMEM sub-partitions the block-scaled
        MMA reads its scales from.

        Args:
            sSF: The operand's staged scale atoms in shared memory.
            tSF: Their TMEM view in the MMA's scale layout.

        Returns:
            ``(tiled_copy, src, dst)``: the tiled S2T copy, the shared-memory
            descriptor tensor it reads (one entry per stage), and the TMEM
            destination partition it writes.
        """
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        atom = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(self.cta_group), cutlass.Float8E8M0FNU
        )
        tiled_copy = tcgen05.make_s2t_copy(atom, tCtSF_compact)
        thr_copy = tiled_copy.get_slice(0)

        src = cute.make_tensor(
            tCsSF_compact.iterator, _s2t_broadcast_layout(tCsSF_compact.layout)
        )
        src = tcgen05.get_s2t_smem_desc_tensor(tiled_copy, thr_copy.partition_S(src))
        return tiled_copy, src, thr_copy.partition_D(tCtSF_compact)

    @cute.jit
    def _gather(self, table, unit, units, stride, lane):
        # Lane i holds the route tile entry of the unit i strides ahead.
        mine = unit + lane * stride
        value = Int32(0)
        if mine < units:
            value = table[mine // self.m_tiles]
        return value

    @cute.jit
    def _load_sfb(self, dst, x_sf, tile, lane):
        for j in cutlass.range_constexpr(self.sfb_rows_per_lane):
            if lane + 32 * j < self.tile_n:
                row = Int64(tile) * self.tile_n + lane + 32 * j
                base = row // 8 * (self.k_tiles * 8) + row % 8
                for kt in cutlass.range_constexpr(self.k_tiles):
                    dst[kt * self.sfb_rows_per_lane + j] = x_sf[base + kt * 8]

    @cute.jit
    def __call__(
        self,
        w_ptr: cute.Pointer,
        w_sf_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        x_sf_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        tile_expert_ptr: cute.Pointer,
        tile_limit_ptr: cute.Pointer,
        num_tiles_ptr: cute.Pointer,
        rows: Int64,
        grid_size: Int32,
        stream: cuda.CUstream,
    ):
        """Launch the FC2 on ``stream`` (compiled once through ``cute.compile``).

        Args:
            w_ptr: Shuffled E2M1 W2, [experts, hidden, k / 2] bytes, K-major.
            w_sf_ptr: Its E8M0 group-32 scales in the R128c4 layout.
            x_ptr: MXFP8 E4M3 FC1 output, [rows, k], in permuted route order.
            x_sf_ptr: Its E8M0 group-32 scales in the R8c4 layout, read as 32-bit words.
            out_ptr: BF16 output, [rows, hidden], written as 32-bit BF16 pairs
                for valid rows only.
            tile_expert_ptr: int32 local expert of each route tile.
            tile_limit_ptr: int32 exclusive row limit of each route tile.
            num_tiles_ptr: int32 [1] count of route tiles.
            rows: Rows of ``x`` and ``out`` (sizes the TMA tensors).
            grid_size: Persistent CTAs, usually the SM count.
            stream: CUDA stream of the launch.
        """
        self._setup()
        hidden, k, experts = self.hidden, self.k, self.experts
        w = cute.make_tensor(
            w_ptr, cute.make_ordered_layout((hidden, k, experts), order=(1, 0, 2))
        )
        w_sf = cute.make_tensor(
            w_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(w.shape, _SF_VEC)
        )
        x = cute.make_tensor(
            x_ptr, cute.make_ordered_layout((rows, k, 1), order=(1, 0, 2))
        )
        # R8c4 activation scales as 32-bit words: [rows / 8][k / 128][8 rows].
        x_sf = cute.make_tensor(x_sf_ptr, cute.make_layout((rows * (k // _TILE_K),)))
        out = cute.make_tensor(out_ptr, cute.make_layout((rows * (hidden // 2),)))
        max_tiles = rows // self.tile_n
        tile_expert = cute.make_tensor(tile_expert_ptr, cute.make_layout((max_tiles,)))
        tile_limit = cute.make_tensor(tile_limit_ptr, cute.make_layout((max_tiles,)))
        num_tiles = cute.make_tensor(num_tiles_ptr, cute.make_layout((1,)))

        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (self.tiled_mma.thr_id.shape,)
        )
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), self.tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            w,
            a_smem_layout,
            self.mma_tiler,
            self.tiled_mma,
            cluster_layout_vmnk.shape,
            internal_type=self.a_smem_dtype,
        )
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), self.tiled_mma.thr_id)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            x,
            b_smem_layout,
            self.mma_tiler,
            self.tiled_mma,
            cluster_layout_vmnk.shape,
        )
        sfa_smem_layout = cute.slice_(
            self.sfa_smem_layout_staged, (None, None, None, 0)
        )
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            w_sf,
            sfa_smem_layout,
            self.mma_tiler,
            self.tiled_mma,
            cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        self.num_tma_load_bytes = (
            # TMA transactions count the packed global bytes even when they land in byte containers.
            cute.size_in_bytes(cutlass.Float4E2M1FN, a_smem_layout)
            + cute.size_in_bytes(cutlass.Float8E4M3FN, b_smem_layout)
            + cute.size_in_bytes(cutlass.Float8E8M0FNU, sfa_smem_layout)
        )

        @cute.struct
        class SharedStorage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tmem_holding_buf: Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_smem_dtype, cute.cosize(self.a_smem_layout_staged.outer)
                ],
                1024,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float8E4M3FN, cute.cosize(self.b_smem_layout_staged.outer)
                ],
                1024,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float8E8M0FNU, cute.cosize(self.sfa_smem_layout_staged)
                ],
                1024,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float8E8M0FNU, cute.cosize(self.sfb_smem_layout_staged)
                ],
                1024,
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            x_sf,
            out,
            tile_expert,
            tile_limit,
            num_tiles,
            cluster_layout_vmnk,
            self.tiled_mma,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.tCtSFA_layout,
            self.tCtSFB_layout,
        ).launch(
            grid=(grid_size, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(1, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA: cute.Tensor,
        x_sf: cute.Tensor,
        out: cute.Tensor,
        tile_expert: cute.Tensor,
        tile_limit: cute.Tensor,
        num_tiles: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        tiled_mma: cute.TiledMma,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        tCtSFA_layout: cute.Layout,
        tCtSFB_layout: cute.Layout,
    ):
        """Persistent FC2 over (route tile, 128-row hidden tile) units, strided by the grid.

        Warp roles and synchronization:

        - TMA warp (5), producer of the operand pipeline (``num_ab_stage``
          128-wide K stages, each holding weights, weight scales and the
          route tile's FC1 rows). Before ``griddepcontrol_wait`` it loads the
          weights and weight scales of the units that fill the ring, since
          they do not depend on FC1; after the wait it loads those units' FC1
          rows, then streams every later unit's stages in order. It signals
          ``launch_dependents`` once every load is issued.
        - MMA warp (4), consumer of the operand pipeline and producer of the
          accumulator pipeline (``num_acc_stage`` TMEM accumulators). It waits
          on FC1 (``griddepcontrol_wait``), reads each unit's R8c4 FC1 scales
          from global memory two units ahead, writes them into the stage's
          scale atom, copies both scale atoms to TMEM, issues the stage's
          block-scaled MMAs in K order into the unit's accumulator, releases
          the stage, and commits the accumulator after the unit's last stage.
        - Epilogue warps (0-3), consumers of the accumulator pipeline. They
          wait on FC1 like the MMA warp, read an accumulator from TMEM,
          release it, round to BF16 and store the unit's valid rows only
          (64-bit row offsets), then free TMEM after the last unit.
        """
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        if warp_idx == self.tma_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epi_warps[0],
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        gA = cute.local_tile(
            mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB = cute.local_tile(
            mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        gSFA = cute.local_tile(
            mSFA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        thr_mma = tiled_mma.get_slice(0)
        tCgA = thr_mma.partition_A(gA)
        tCgB = thr_mma.partition_B(gB)
        tCgSFA = thr_mma.partition_A(gSFA)
        one = cute.make_layout(1)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, one, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, 0, one, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa,
            0,
            one,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(
            cute.append(acc_shape, self.num_acc_stage)
        )

        pipeline_init_wait(cluster_shape_mn=(1, 1))

        units = num_tiles[0] * self.m_tiles
        stride = Int32(cute.arch.grid_dim()[0])
        first = Int32(cute.arch.block_idx()[0])

        if warp_idx == self.tma_warp:
            state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            # Weights and route tables do not depend on FC1: they load before the PDL wait.
            head = self.num_ab_stage // self.k_tiles
            experts = self._gather(tile_expert, first, units, stride, lane)
            for h in cutlass.range_constexpr(head):
                unit = first + h * stride
                expert = cute.arch.shuffle_sync(experts, h)
                if unit < units:
                    tile = unit // self.m_tiles
                    m = unit - tile * self.m_tiles
                    for kt in cutlass.range_constexpr(self.k_tiles):
                        ab_pipeline.producer_acquire(state)
                        bar = ab_pipeline.producer_get_barrier(state)
                        cute.copy(
                            tma_atom_a,
                            tAgA[(None, m, kt, expert)],
                            tAsA[(None, state.index)],
                            tma_bar_ptr=bar,
                            cache_policy=_EVICT_FIRST,
                        )
                        cute.copy(
                            tma_atom_sfa,
                            tAgSFA[(None, m, kt, expert)],
                            tAsSFA[(None, state.index)],
                            tma_bar_ptr=bar,
                        )
                        state.advance()
            cute.arch.griddepcontrol_wait()
            replay = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            for h in cutlass.range_constexpr(head):
                unit = first + h * stride
                if unit < units:
                    tile = unit // self.m_tiles
                    for kt in cutlass.range_constexpr(self.k_tiles):
                        cute.copy(
                            tma_atom_b,
                            tBgB[(None, tile, kt, 0)],
                            tBsB[(None, replay.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(replay),
                        )
                        replay.advance()
            unit = first + head * stride
            batch, slot = Int32(0), Int32(32)
            while unit < units:
                tile = unit // self.m_tiles
                m = unit - tile * self.m_tiles
                if slot == 32:
                    batch, slot = self._gather(
                        tile_expert, unit, units, stride, lane
                    ), Int32(0)
                current = cute.arch.shuffle_sync(batch, slot)
                slot += 1
                for kt in cutlass.range(self.k_tiles, unroll=1):
                    ab_pipeline.producer_acquire(state)
                    bar = ab_pipeline.producer_get_barrier(state)
                    cute.copy(
                        tma_atom_a,
                        tAgA[(None, m, kt, current)],
                        tAsA[(None, state.index)],
                        tma_bar_ptr=bar,
                        cache_policy=_EVICT_FIRST,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB[(None, tile, kt, 0)],
                        tBsB[(None, state.index)],
                        tma_bar_ptr=bar,
                    )
                    cute.copy(
                        tma_atom_sfa,
                        tAgSFA[(None, m, kt, current)],
                        tAsSFA[(None, state.index)],
                        tma_bar_ptr=bar,
                    )
                    state.advance()
                unit += stride
            cute.arch.griddepcontrol_launch_dependents()
            ab_pipeline.producer_tail(state)

        if warp_idx == self.mma_warp:
            cute.arch.griddepcontrol_wait()
            tmem.wait_for_alloc()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
            sfa_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_acc_tmem_cols, dtype=cutlass.Float8E8M0FNU
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_acc_tmem_cols + self.num_sfa_tmem_cols,
                dtype=cutlass.Float8E8M0FNU,
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            sfa_copy, sfa_src, sfa_dst = self._s2t(sSFA, tCtSFA)
            sfb_copy, sfb_src, sfb_dst = self._s2t(sSFB, tCtSFB)
            # SFB stage words: row r of the 128x4 atom sits at byte (r % 32) * 16 + (r // 32) * 4.
            sfb_words = cute.make_tensor(
                cute.recast_ptr(storage.sSFB.data_ptr(), dtype=Uint32),
                cute.make_layout((self.num_ab_stage * 128,)),
            )
            ab_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            acc_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            per_unit = self.k_tiles * self.sfb_rows_per_lane
            words = cute.make_rmem_tensor((per_unit,), Uint32)
            near = cute.make_rmem_tensor((per_unit,), Uint32)
            far = cute.make_rmem_tensor((per_unit,), Uint32)
            unit = first
            if unit < units:
                self._load_sfb(near, x_sf, unit // self.m_tiles, lane)
            if unit + stride < units:
                self._load_sfb(far, x_sf, (unit + stride) // self.m_tiles, lane)
            while unit < units:
                for i in cutlass.range_constexpr(per_unit):
                    words[i] = near[i]
                    near[i] = far[i]
                # Scales load two units ahead of their MMAs.
                if unit + 2 * stride < units:
                    self._load_sfb(far, x_sf, (unit + 2 * stride) // self.m_tiles, lane)
                acc_pipeline.producer_acquire(acc_state)
                tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]
                for kt in cutlass.range_constexpr(self.k_tiles):
                    ab_pipeline.consumer_wait(ab_state)
                    for j in cutlass.range_constexpr(self.sfb_rows_per_lane):
                        if lane + 32 * j < self.tile_n:
                            sfb_words[ab_state.index * 128 + lane * 4 + j] = words[
                                kt * self.sfb_rows_per_lane + j
                            ]
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    stage = (None, None, None, None, ab_state.index)
                    cute.copy(sfa_copy, sfa_src[stage], sfa_dst)
                    cute.copy(sfb_copy, sfb_src[stage], sfb_dst)
                    for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, kt != 0 or kb != 0)
                        cute.gemm(
                            tiled_mma,
                            tCtAcc,
                            [
                                tCrA[(None, None, kb, ab_state.index)],
                                tCtSFA[(None, None, kb)],
                            ],
                            [
                                tCrB[(None, None, kb, ab_state.index)],
                                tCtSFB[(None, None, kb)],
                            ],
                            tCtAcc,
                        )
                    ab_pipeline.consumer_release(ab_state)
                    ab_state.advance()
                acc_pipeline.producer_commit(acc_state)
                acc_state.advance()
                unit += stride
            acc_pipeline.producer_tail(acc_state)

        if warp_idx < self.mma_warp:
            cute.arch.griddepcontrol_wait()
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            acc_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            # Undo the trtllm-gen W2 shuffle: row r of a 32-row group is column 4 * (r % 8) + r // 8.
            column = warp_idx * 32 + 4 * (lane % 8) + lane // 8
            tmem_base = cute.make_tensor(
                storage.tmem_holding_buf.ptr, cute.make_layout(1)
            )[0]
            lane_base = tmem_base + ((warp_idx * 32) << 16)
            words_per_row = self.hidden // 2
            unit = first
            batch, slot = Int32(0), Int32(32)
            while unit < units:
                tile = unit // self.m_tiles
                m = unit - tile * self.m_tiles
                if slot == 32:
                    batch, slot = self._gather(
                        tile_limit, unit, units, stride, lane
                    ), Int32(0)
                valid = cute.arch.shuffle_sync(batch, slot) - tile * self.tile_n
                slot += 1
                acc_pipeline.consumer_wait(acc_state)
                values = load_tmem(
                    lane_base + acc_state.index * self.tile_n, self.tile_n
                )
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(acc_state)
                acc_state.advance()
                row0 = Int64(tile) * self.tile_n
                col = m * _TILE_M + column
                for n in cutlass.range_constexpr(self.tile_n):
                    partner = cute.arch.shuffle_sync_down(values[n], 8)
                    if (lane & 8) == 0 and n < valid:
                        offset = (row0 + n) * words_per_row + col // 2
                        out[offset] = bf16x2(values[n], partner)
                unit += stride
            tmem.relinquish_alloc_permit()
            self.epi_barrier.arrive_and_wait()
            tmem.free(acc_tmem_ptr)


def _stages(tile_n: int, mma_k: int) -> int:
    # The weights (byte containers for K32 MMAs), the route rows and two 512-byte scale atoms per 128-K stage.
    weight_bytes = _TILE_M * _TILE_K // (1 if mma_k == 32 else 2)
    stage_bytes = weight_bytes + tile_n * _TILE_K + 2 * 512
    return min(16, (200 * 1024) // stage_bytes)


@functools.cache
def _compiled(
    tile_n: int,
    hidden: int,
    k: int,
    experts: int,
    mma_k: int,
    enable_pdl: bool,
    device_index: int,
):
    """Compile the down kernel once per specialization and cache the compiled launch.

    The key is the route tile's rows, the model's hidden and K widths, its
    expert count, the MMA K, PDL and the device: values fixed once a server
    starts. Row and route-tile counts, the pointers and the grid size are
    runtime arguments of the compiled launch, so no batch compiles.

    Args:
        tile_n: Rows per route tile.
        hidden: Output width (FC2 N).
        k: Reduction width (FC2 K).
        experts: Local experts of the weight tensors.
        mma_k: K per block-scaled MMA, 32 or 64.
        enable_pdl: Whether launches are programmatic dependents.
        device_index: CUDA device to compile on.

    Returns:
        The compiled launch: ``(w, w_scale, x, x_scale, out, tile_expert,
        tile_limit, num_tiles, rows, grid_size, stream)``.
    """
    from cutlass.cute.runtime import make_ptr

    def ptr(dtype):
        return make_ptr(dtype, 0, cute.AddressSpace.gmem, assumed_align=16)

    kernel = Mxfp4DownKernel(
        tile_n, hidden, k, experts, mma_k, _stages(tile_n, mma_k), enable_pdl
    )
    with torch.cuda.device(device_index):
        return cute.compile(
            kernel,
            ptr(cutlass.Float4E2M1FN),
            ptr(cutlass.Float8E8M0FNU),
            ptr(cutlass.Float8E4M3FN),
            ptr(Uint32),
            ptr(Uint32),
            ptr(Int32),
            ptr(Int32),
            ptr(Int32),
            Int64(tile_n),
            Int32(1),
            cuda.CUstream(0),
        )


def mxfp4_down(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_limit: torch.Tensor,
    num_tiles: torch.Tensor,
    out: torch.Tensor,
    *,
    tile_n: int,
    mma_k: int,
    enable_pdl: bool,
) -> None:
    """Write trtllm-gen FC2 rows: ``out = x @ w[e]^T`` per route tile.

    Args:
        x: [rows, k] MXFP8 E4M3 FC1 output in permuted route order.
        x_scale: R8c4 E8M0 group-32 scales of ``x`` (rows * k / 32 bytes).
        w: [experts, hidden, k / 2] shuffled E2M1 down weights.
        w_scale: [experts, hidden, k / 32] R128c4 E8M0 weight scales.
        tile_expert: int32 local expert of each ``tile_n``-row route tile.
        tile_limit: int32 exclusive row limit of each route tile.
        num_tiles: int32 [1] count of route tiles to compute.
        out: [>= routed rows, hidden] BF16 output, written for valid rows only.
        tile_n: Route tile rows of the routing metadata.
        mma_k: K of each block-scaled MMA, as the trtllm-gen FC2 config issues (32 or 64).
        enable_pdl: Launch as a programmatic dependent of the FC1 kernel.
    """
    from cutlass.cute.runtime import make_ptr

    def ptr(t, dtype):
        return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)

    experts, hidden, half_k = w.shape
    rows = x.shape[0]
    # Units and TMA row coordinates are int32; decode routing slots (<= 8,192 routes) keep them far below 2**31.
    if rows // tile_n * (hidden // _TILE_M) >= 2**31:
        raise ValueError(f"{rows} routed rows overflow the int32 unit indices")
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    _compiled(tile_n, hidden, 2 * half_k, experts, mma_k, enable_pdl, x.device.index)(
        ptr(w, cutlass.Float4E2M1FN),
        ptr(w_scale, cutlass.Float8E8M0FNU),
        ptr(x, cutlass.Float8E4M3FN),
        ptr(x_scale, Uint32),
        ptr(out, Uint32),
        ptr(tile_expert, Int32),
        ptr(tile_limit, Int32),
        ptr(num_tiles, Int32),
        rows,
        sms,
        cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
    )
