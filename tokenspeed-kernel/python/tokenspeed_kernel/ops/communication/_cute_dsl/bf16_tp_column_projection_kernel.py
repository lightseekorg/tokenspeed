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

"""BF16 TP4 column projection: pulled input chunks overlap a 2-CTA GEMM.

Derived from NVIDIA CUTLASS dense_gemm_persistent.py at revision
5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee; retain its BSD license above.

Per call, on every rank of the TP4 group (owner ``o`` holds ``rows[o]`` tokens,
packed in rank order at 32-row aligned offsets of each rank's symmetric input):

- entry: the caller has written this rank's rows into its own input slot;
  one thread publishes them to every peer with a multicast system release;
- pull: pull warps copy each peer row's K group (``GROUP_K`` k-tiles, one bulk
  copy) from the owner's input into the same offset of the local input and
  count it on a GPU-scope (owner, K group) counter;
- GEMM (swap-AB, weight shard = M): 256 x ``tile_n`` tiles, this rank's token
  tile first; the TMA warp waits for an owner's K group before loading it;
- epilogue: each 128 x 32 output subtile is TMA-stored into its owner's
  receive buffer at this rank's column offset;
- exit: CTA 0 waits for every local CTA, then for every rank, so kernel
  completion means every rank's tiles of this rank's rows have landed.

A peer overwrites a rank's input or receive rows of the next call only after
that rank publishes its next input, which stream order places after the
consumers of the previous output.
"""

from typing import Tuple, Type, Union

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from tokenspeed_kernel.thirdparty.cute_dsl.mega_moe.ptx_helpers import (
    cp_async_bulk_s2g,
    tma_load_1d_raw,
)

TP_SIZE = 4
ROW_ALIGN = 32  # owner offsets; one epilogue subtile never spans two owners
CHUNK_K = 64  # BF16 elements per MMA k-tile
GROUP_K = 14  # k-tiles per pull unit and readiness counter
PULL_WARPS = 4
GROUP_BYTES = GROUP_K * CHUNK_K * 2
MAX_GROUPS = 16

# Int64 words of the symmetric control buffer. Peers add to INPUT_READY and
# EXIT through multicast; the other words are local to their rank.
INPUT_READY = 0  # one counter per publishing rank
EXIT = 8
EPOCH = 16
FINISH = 17
LOCAL_DONE = 18
PULL_READY = 32  # TP_SIZE * groups counters, zeroed by each call's last CTA
PEER_INPUTS = 112  # input base pointer per rank
CONTROL_MULTICAST = 116
CONTROL_LOCAL = 117
RANK = 118
CONTROL_WORDS = 128


def _asm(code, cons, args, ret=None, loc=None, ip=None):
    return llvm.inline_asm(
        ret,
        [a.ir_value(loc=loc, ip=ip) for a in args],
        code,
        cons,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_relaxed_gpu(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm("ld.relaxed.gpu.global.u64 $0, [$1];", "=l,l", [addr], T.i64(), loc, ip)
    )


@dsl_user_op
def atom_add_gpu(addr: Int64, val: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            "atom.acq_rel.gpu.global.add.u64 $0, [$1], $2;",
            "=l,l,l",
            [addr, val],
            T.i64(),
            loc,
            ip,
        )
    )


@dsl_user_op
def st_relaxed_gpu(addr: Int64, val: Int64, *, loc=None, ip=None):
    _asm("st.relaxed.gpu.global.u64 [$0], $1;", "l,l", [addr, val], None, loc, ip)


@dsl_user_op
def red_release_gpu(addr: Int64, val: Int64, *, loc=None, ip=None):
    _asm("red.release.gpu.global.add.u64 [$0], $1;", "l,l", [addr, val], None, loc, ip)


@dsl_user_op
def red_release_sys_multicast(addr: Int64, val: Int64, *, loc=None, ip=None):
    _asm(
        "multimem.red.release.sys.global.add.u64 [$0], $1;",
        "l,l",
        [addr, val],
        None,
        loc,
        ip,
    )


@dsl_user_op
def spin_until_gpu(addr: Int64, target: Int64, *, loc=None, ip=None):
    _asm(
        "{ .reg .pred p; .reg .b64 v; W: ld.acquire.gpu.global.u64 v, [$0]; "
        "setp.lt.s64 p, v, $1; @p nanosleep.u32 32; @p bra W; }",
        "l,l",
        [addr, target],
        None,
        loc,
        ip,
    )


@dsl_user_op
def spin_until_gpu_hot(addr: Int64, target: Int64, *, loc=None, ip=None):
    _asm(
        "{ .reg .pred p; .reg .b64 v; W: ld.acquire.gpu.global.u64 v, [$0]; "
        "setp.lt.s64 p, v, $1; @p bra W; }",
        "l,l",
        [addr, target],
        None,
        loc,
        ip,
    )


@dsl_user_op
def spin_until_sys_hot(addr: Int64, target: Int64, *, loc=None, ip=None):
    _asm(
        "{ .reg .pred p; .reg .b64 v; W: ld.acquire.sys.global.u64 v, [$0]; "
        "setp.lt.s64 p, v, $1; @p bra W; }",
        "l,l",
        [addr, target],
        None,
        loc,
        ip,
    )


@dsl_user_op
def spin_until_sys3(
    a0: Int64, a1: Int64, a2: Int64, target: Int64, *, loc=None, ip=None
):
    """Spin until three counters reach target, issuing the three loads together."""
    _asm(
        "{ .reg .pred p, q; .reg .b64 x, y, z; W: ld.acquire.sys.global.u64 x, [$0]; "
        "ld.acquire.sys.global.u64 y, [$1]; ld.acquire.sys.global.u64 z, [$2]; "
        "setp.lt.s64 p, x, $3; setp.lt.s64 q, y, $3; or.pred p, p, q; "
        "setp.lt.s64 q, z, $3; or.pred p, p, q; @p nanosleep.u32 32; @p bra W; }",
        "l,l,l,l",
        [a0, a1, a2, target],
        None,
        loc,
        ip,
    )


@dsl_user_op
def fence_proxy_async_global(*, loc=None, ip=None):
    _asm("fence.proxy.async.global;", "", [], None, loc, ip)


@cute.jit
def _pick_i32(i: Int32, v0: Int32, v1: Int32, v2: Int32, v3: Int32) -> Int32:
    r = v0
    if i == 1:
        r = v1
    if i == 2:
        r = v2
    if i == 3:
        r = v3
    return r


@cute.jit
def _pick_i64(i: Int32, v0: Int64, v1: Int64, v2: Int64, v3: Int64) -> Int64:
    r = v0
    if i == 1:
        r = v1
    if i == 2:
        r = v2
    if i == 3:
        r = v3
    return r


def _compute_stages(
    tiled_mma: cute.TiledMma,
    mma_tiler_mnk: Tuple[int, int, int],
    a_dtype: Type[cutlass.Numeric],
    b_dtype: Type[cutlass.Numeric],
    c_dtype: Type[cutlass.Numeric],
    smem_capacity: int,
    occupancy: int,
    use_tma_store: bool,
    c_smem_layout: Union[cute.Layout, None],
) -> Tuple[int, int, int]:
    """Return (accumulator, A/B, C) stage counts that fill shared memory."""
    num_acc_stage = 2
    num_c_stage = 2 if use_tma_store else 0
    a_smem_layout_stage_one = utils.sm100.make_smem_layout_a(
        tiled_mma, mma_tiler_mnk, a_dtype, 1
    )
    b_smem_layout_staged_one = utils.sm100.make_smem_layout_b(
        tiled_mma, mma_tiler_mnk, b_dtype, 1
    )
    ab_bytes_per_stage = cute.size_in_bytes(
        a_dtype, a_smem_layout_stage_one
    ) + cute.size_in_bytes(b_dtype, b_smem_layout_staged_one)
    mbar_helpers_bytes = 1024
    c_bytes_per_stage = cute.size_in_bytes(c_dtype, c_smem_layout)
    c_bytes = c_bytes_per_stage * num_c_stage
    num_ab_stage = (
        smem_capacity // occupancy - (mbar_helpers_bytes + c_bytes)
    ) // ab_bytes_per_stage
    if use_tma_store:
        num_c_stage += (
            smem_capacity
            - occupancy * ab_bytes_per_stage * num_ab_stage
            - occupancy * (mbar_helpers_bytes + c_bytes)
        ) // (occupancy * c_bytes_per_stage)
    return num_acc_stage, num_ab_stage, num_c_stage


class Bf16TPColumnProjectionKernel:
    """One TP4 column projection launch.

    Compile-time: receive capacity, grid size and token tile width. Runtime:
    rows per owner, the weight shard, and the state's buffers.

    Args:
        capacity: Receive rows per owner, a multiple of 32.
        num_ctas: Persistent grid size, an even CTA count (2-CTA clusters).
        tile_n: Token tile width, a multiple of 32 in [64, 256].
    """

    def __init__(self, capacity: int, num_ctas: int, tile_n: int):
        self.acc_dtype: Type[cutlass.Numeric] = cutlass.Float32
        self.use_2cta_instrs = True
        self.cluster_shape_mn = (2, 1)
        # K is set in _setup_attributes.
        self.mma_tiler_mn = (256, tile_n)
        self.mma_tiler = (256, tile_n, 1)
        self.use_tma_store = True
        self.arch = "sm_100"
        self.cta_group = (
            tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
        )
        self.occupancy = 1
        self.epilogue_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_cta = 32 * len(
            (self.mma_warp_id, self.tma_warp_id, *self.epilogue_warp_id)
        )
        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.tmem_dealloc_sync_bar_id = 3

        if (
            capacity % ROW_ALIGN
            or num_ctas % 2
            or tile_n % 32
            or not 64 <= tile_n <= 256
        ):
            raise ValueError("Unsupported TP4 column projection launch shape")
        self.capacity = capacity
        self.num_ctas = num_ctas
        self.tile_n = tile_n
        self.pull_warp_id = 6
        self.threads_per_cta = 32 * (self.pull_warp_id + PULL_WARPS)

    def _create_tiled_mma(self):
        return utils.sm100.make_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler[:2],
        )

    def _setup_attributes(self):
        """Set tile shapes, cluster layout, stage counts and shared-memory layouts.

        Requires a_dtype, b_dtype, c_dtype, a_major_mode, b_major_mode and
        c_layout to be set from the operands first.
        """
        tiled_mma = self._create_tiled_mma()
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
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        if cutlass.const_expr(self.use_tma_store):
            self.epi_tile = utils.sm100.compute_epilogue_tile_shape(
                self.cta_tile_shape_mnk,
                self.use_2cta_instrs,
                self.c_layout,
                self.c_dtype,
            )
        else:
            self.epi_tile = self.cta_tile_shape_mnk[:2]
        c_smem_layout = None
        if cutlass.const_expr(self.use_tma_store):
            c_smem_layout = utils.sm100.make_smem_layout_epi(
                self.c_dtype, self.c_layout, self.epi_tile, 1
            )
        self.smem_capacity = cutlass.memory.get_smem_capacity_in_bytes()
        self.num_acc_stage, self.num_ab_stage, self.num_c_stage = _compute_stages(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.b_dtype,
            self.c_dtype,
            self.smem_capacity,
            self.occupancy,
            self.use_tma_store,
            c_smem_layout,
        )
        self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
        )
        self.c_smem_layout_staged = None
        if self.use_tma_store:
            self.c_smem_layout_staged = utils.sm100.make_smem_layout_epi(
                self.c_dtype, self.c_layout, self.epi_tile, self.num_c_stage
            )
        self.num_tmem_alloc_cols = self._compute_num_tmem_alloc_cols(
            tiled_mma, self.mma_tiler, self.num_acc_stage, self.arch
        )

    @staticmethod
    def _compute_num_tmem_alloc_cols(
        tiled_mma: cute.TiledMma,
        mma_tiler: Tuple[int, int, int],
        num_acc_stage: int,
        arch: str,
    ) -> int:
        """Tensor-memory columns for num_acc_stage accumulators."""
        acc_shape = tiled_mma.partition_shape_C(mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, num_acc_stage))
        return cutlass.memory.get_num_tmem_alloc_cols(tCtAcc_fake, arch=arch)

    @cute.jit
    def __call__(
        self,
        weight: cute.Tensor,
        inputs: cute.Tensor,
        receive0: cute.Tensor,
        receive1: cute.Tensor,
        receive2: cute.Tensor,
        receive3: cute.Tensor,
        control: cute.Tensor,
        rows0: Int32,
        rows1: Int32,
        rows2: Int32,
        rows3: Int32,
        stream: cuda.CUstream,
    ):
        """weight [Ns, K, 1]; inputs [TP*capacity, K, 1] this rank's symmetric
        input; receiveP [Ns, capacity, 1] owner P's receive buffer at this
        rank's column offset (M-major); control: CONTROL_WORDS int64 words."""
        self.input_size = weight.shape[1]
        self.a_dtype = weight.element_type
        self.b_dtype = inputs.element_type
        self.c_dtype = receive0.element_type
        self.a_major_mode = utils.LayoutEnum.from_tensor(weight).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(inputs).mma_major_mode()
        self.c_layout = utils.LayoutEnum.from_tensor(receive0)
        tiled_mma = self._create_tiled_mma()
        self._setup_attributes()
        # One A/B stage (>= 16 KB) holds the pull warps' two staging slots each.
        self.num_ab_stage -= 1
        self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
        )
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)
        a_op = utils.sm100.cluster_shape_to_tma_atom_A(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        a_smem_layout = cute.select(
            self.a_smem_layout_staged,
            mode=list(range(cute.rank(self.a_smem_layout_staged) - 1)),
        )
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            weight,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        b_op = utils.sm100.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        b_smem_layout = cute.select(
            self.b_smem_layout_staged,
            mode=list(range(cute.rank(self.b_smem_layout_staged) - 1)),
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            inputs,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        self.num_tma_load_bytes = (
            cute.size_in_bytes(self.a_dtype, a_smem_layout)
            + cute.size_in_bytes(self.b_dtype, b_smem_layout)
        ) * atom_thr_size
        epi_smem_layout = cute.select(self.c_smem_layout_staged, mode=[0, 1])
        c_atoms = [
            cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), r, epi_smem_layout, self.epi_tile
            )
            for r in (receive0, receive1, receive2, receive3)
        ]
        self.m_tiles = cute.ceil_div(weight.shape[0], self.mma_tiler[0])
        self.k_tiles = cute.ceil_div(weight.shape[1], self.mma_tiler[2])
        self.groups = (self.k_tiles + GROUP_K - 1) // GROUP_K
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            c_atoms[0][0],
            c_atoms[0][1],
            c_atoms[1][0],
            c_atoms[1][1],
            c_atoms[2][0],
            c_atoms[2][1],
            c_atoms[3][0],
            c_atoms[3][1],
            control,
            rows0,
            rows1,
            rows2,
            rows3,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.c_smem_layout_staged,
            self.epi_tile,
        ).launch(
            grid=[self.num_ctas, 1, 1],
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
        )

    @cute.jit
    def tile_of(self, t: Int32, n_live: Int32, j0: Int32):
        """Work index -> (weight tile, token tile); this rank's token tile first."""
        return t // n_live, (j0 + t % n_live) % n_live

    @cute.jit
    def pull_unit(
        self,
        u: Int32,
        peer_rows: Int32,
        r1: Int32,
        r2: Int32,
        rank: Int32,
        off1: Int32,
        off2: Int32,
        off3: Int32,
        row_bytes: Int64,
    ):
        """Pull unit -> (K group, owner, byte offset in the inputs); group-major,
        so every peer row's first K group lands first."""
        g = u // peer_rows
        pr = u % peer_rows
        o = (rank + 1) % TP_SIZE
        r = pr
        if pr >= r1:
            o = (rank + 2) % TP_SIZE
            r = pr - r1
        if pr >= r1 + r2:
            o = (rank + 3) % TP_SIZE
            r = pr - r1 - r2
        o_off = _pick_i32(o, Int32(0), off1, off2, off3)
        return g, o, Int64(o_off + r) * row_bytes + Int64(g) * GROUP_BYTES

    @cute.jit
    def group_bytes(self, g: Int32) -> Int32:
        return cutlass.min(GROUP_K, self.k_tiles - g * GROUP_K) * (CHUNK_K * 2)

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB: cute.Tensor,
        c_atom0: cute.CopyAtom,
        mC0: cute.Tensor,
        c_atom1: cute.CopyAtom,
        mC1: cute.Tensor,
        c_atom2: cute.CopyAtom,
        mC2: cute.Tensor,
        c_atom3: cute.CopyAtom,
        mC3: cute.Tensor,
        control: cute.Tensor,
        rows0: Int32,
        rows1: Int32,
        rows2: Int32,
        rows3: Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        c_smem_layout_staged,
        epi_tile: cute.Tile,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        rank = Int32(control[RANK])
        base = Int64(control[CONTROL_LOCAL])
        multicast = Int64(control[CONTROL_MULTICAST])
        off1 = (rows0 + ROW_ALIGN - 1) // ROW_ALIGN * ROW_ALIGN
        off2 = off1 + (rows1 + ROW_ALIGN - 1) // ROW_ALIGN * ROW_ALIGN
        off3 = off2 + (rows2 + ROW_ALIGN - 1) // ROW_ALIGN * ROW_ALIGN
        packed = off3 + (rows3 + ROW_ALIGN - 1) // ROW_ALIGN * ROW_ALIGN
        n_live = (packed + self.tile_n - 1) // self.tile_n
        off_rank = _pick_i32(rank, Int32(0), off1, off2, off3)
        j0 = off_rank // self.tile_n
        lap = ld_relaxed_gpu(base + EPOCH * 8) + 1

        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(
            cute.arch.block_idx_in_cluster()
        )
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.num_acc_stage * 2
            ]
            tmem_dealloc_mbar: cutlass.Int64
            pull_mbar: cute.struct.MemRange[cutlass.Int64, 2 * PULL_WARPS]
            tmem_holding_buf: cutlass.Int32

        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            enable_multicast_signaling=True,
            defer_sync=True,
        ).make_participants()
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, len(self.epilogue_warp_id) * 2
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
        )
        tmem = cutlass.memory.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        sA = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )
        a_full_mcast_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
        )
        b_full_mcast_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
        )
        gA = cute.local_tile(
            mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB = cute.local_tile(
            mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        tCgA = thr_mma.partition_A(gA)
        tCgB = thr_mma.partition_B(gB)
        tCgCs = [
            thr_mma.partition_C(
                cute.local_tile(
                    mc, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
                )
            )
            for mc in (mC0, mC1, mC2, mC3)
        ]
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        sC = smem.allocate_tensor(
            element_type=self.c_dtype,
            layout=c_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=c_smem_layout_staged.inner,
        )
        staging = smem.allocate_tensor(
            element_type=cutlass.Uint8,
            layout=cute.make_layout(2 * PULL_WARPS * GROUP_BYTES),
            byte_alignment=128,
        )
        if tidx < 2 * PULL_WARPS:
            cute.arch.mbarrier_init(storage.pull_mbar.data_ptr() + tidx, 1)
        cute.arch.mbarrier_init_fence()
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(
            cute.append(acc_shape, self.num_acc_stage)
        )
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        num_clusters = self.num_ctas // 2
        cluster_id = bidx // 2
        total = self.m_tiles * n_live
        k_tile_cnt = self.k_tiles
        row_bytes = Int64(self.input_size) * 2

        # The caller's input writes precede this launch; the system-scope
        # release orders them for peers.
        if bidx == 0 and tidx == 0:
            red_release_sys_multicast(
                multicast + Int64(INPUT_READY + rank) * 8, Int64(1)
            )

        if warp_idx >= self.pull_warp_id:
            pw = warp_idx - self.pull_warp_id
            lane = cute.arch.lane_idx()
            buf = staging.iterator.toint() + pw * (2 * GROUP_BYTES)
            mbar = storage.pull_mbar.data_ptr() + pw * 2
            local_inputs = Int64(
                _pick_i64(
                    rank,
                    Int64(control[PEER_INPUTS]),
                    Int64(control[PEER_INPUTS + 1]),
                    Int64(control[PEER_INPUTS + 2]),
                    Int64(control[PEER_INPUTS + 3]),
                )
            )
            r1 = _pick_i32((rank + 1) % TP_SIZE, rows0, rows1, rows2, rows3)
            r2 = _pick_i32((rank + 2) % TP_SIZE, rows0, rows1, rows2, rows3)
            r3 = _pick_i32((rank + 3) % TP_SIZE, rows0, rows1, rows2, rows3)
            peer_rows = r1 + r2 + r3
            units = peer_rows * self.groups
            num_pullers = self.num_ctas * PULL_WARPS
            first = bidx * PULL_WARPS + pw
            n_mine = Int32(0)
            if first < units:
                n_mine = (units - 1 - first) // num_pullers + 1
            # A peer with no rows still publishes, so all three are awaited.
            if pw == 0 and lane == 0:
                spin_until_sys3(
                    base + Int64(INPUT_READY + (rank + 1) % TP_SIZE) * 8,
                    base + Int64(INPUT_READY + (rank + 2) % TP_SIZE) * 8,
                    base + Int64(INPUT_READY + (rank + 3) % TP_SIZE) * 8,
                    lap,
                )
            pipeline.NamedBarrier(
                barrier_id=6, num_threads=32 * PULL_WARPS
            ).arrive_and_wait()
            # Two staging slots per warp: load unit k + 1 while storing unit k.
            if n_mine > 0:
                g, o, off = self.pull_unit(
                    first, peer_rows, r1, r2, rank, off1, off2, off3, row_bytes
                )
                if lane == 0:
                    src = _pick_i64(
                        o,
                        Int64(control[PEER_INPUTS]),
                        Int64(control[PEER_INPUTS + 1]),
                        Int64(control[PEER_INPUTS + 2]),
                        Int64(control[PEER_INPUTS + 3]),
                    )
                    nbytes = self.group_bytes(g)
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar, nbytes)
                    tma_load_1d_raw(
                        cute.make_ptr(
                            cutlass.Uint8, buf, cute.AddressSpace.smem, assumed_align=16
                        ),
                        src + off,
                        mbar,
                        nbytes,
                    )
            ph0 = Int32(0)
            ph1 = Int32(0)
            for k in cutlass.range(0, n_mine, 1, unroll=1):
                slot = k % 2
                u = first + k * num_pullers
                g, o, off = self.pull_unit(
                    u, peer_rows, r1, r2, rank, off1, off2, off3, row_bytes
                )
                if k + 1 < n_mine:
                    gn, on, offn = self.pull_unit(
                        u + num_pullers,
                        peer_rows,
                        r1,
                        r2,
                        rank,
                        off1,
                        off2,
                        off3,
                        row_bytes,
                    )
                    if lane == 0:
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                        srcn = _pick_i64(
                            on,
                            Int64(control[PEER_INPUTS]),
                            Int64(control[PEER_INPUTS + 1]),
                            Int64(control[PEER_INPUTS + 2]),
                            Int64(control[PEER_INPUTS + 3]),
                        )
                        nbytes_n = self.group_bytes(gn)
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            mbar + (1 - slot), nbytes_n
                        )
                        tma_load_1d_raw(
                            cute.make_ptr(
                                cutlass.Uint8,
                                buf + (1 - slot) * GROUP_BYTES,
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            srcn + offn,
                            mbar + (1 - slot),
                            nbytes_n,
                        )
                if slot == 0:
                    cute.arch.mbarrier_wait(mbar, ph0)
                    ph0 = ph0 ^ 1
                else:
                    cute.arch.mbarrier_wait(mbar + 1, ph1)
                    ph1 = ph1 ^ 1
                if lane == 0:
                    cp_async_bulk_s2g(
                        cute.make_ptr(
                            cutlass.Uint8,
                            local_inputs + off,
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        cute.make_ptr(
                            cutlass.Uint8,
                            buf + slot * GROUP_BYTES,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        self.group_bytes(g),
                    )
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0, read=False)
                    fence_proxy_async_global()
                    red_release_gpu(
                        base + Int64(PULL_READY + o * self.groups + g) * 8, Int64(1)
                    )
                cute.arch.sync_warp()

        if warp_idx == self.tma_warp_id:
            # Per peer owner, K groups already confirmed complete.
            conf0, conf1, conf2, conf3 = Int32(0), Int32(0), Int32(0), Int32(0)
            for t in cutlass.range(cluster_id, total, num_clusters, unroll=1):
                m_tile, j = self.tile_of(t, n_live, j0)
                need = Int32(0)  # owners whose rows this token tile covers
                for o in cutlass.range_constexpr(TP_SIZE):
                    lo = _pick_i32(Int32(o), Int32(0), off1, off2, off3)
                    hi = lo + _pick_i32(Int32(o), rows0, rows1, rows2, rows3)
                    if lo < (j + 1) * self.tile_n and hi > j * self.tile_n:
                        need = need | (1 << o)
                tAgA_slice = tAgA[(None, m_tile, None, 0)]
                tBgB_slice = tBgB[(None, j, None, 0)]
                ab_producer.reset()
                peek = ab_producer.try_acquire()
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    if k_tile % GROUP_K == 0:
                        g = k_tile // GROUP_K
                        waited = Int32(0)
                        for o in cutlass.range_constexpr(TP_SIZE):
                            conf = _pick_i32(Int32(o), conf0, conf1, conf2, conf3)
                            if o != rank and (need >> o) & 1 == 1 and g >= conf:
                                spin_until_gpu(
                                    base + Int64(PULL_READY + o * self.groups + g) * 8,
                                    Int64(
                                        _pick_i32(Int32(o), rows0, rows1, rows2, rows3)
                                    ),
                                )
                                waited = Int32(1)
                                if o == 0:
                                    conf0 = g + 1
                                if o == 1:
                                    conf1 = g + 1
                                if o == 2:
                                    conf2 = g + 1
                                if o == 3:
                                    conf3 = g + 1
                        if waited == 1:
                            fence_proxy_async_global()
                    handle = ab_producer.acquire_and_advance(peek)
                    cute.copy(
                        tma_atom_a,
                        tAgA_slice[(None, handle.count)],
                        tAsA[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                        mcast_mask=a_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[(None, handle.count)],
                        tBsB[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                        mcast_mask=b_full_mcast_mask,
                    )
                    peek = cutlass.Boolean(1)
                    if handle.count + 1 < k_tile_cnt:
                        peek = ab_producer.try_acquire()
            ab_producer.tail()

        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tCtAcc_base = cute.make_tensor(
                tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            for t in cutlass.range(cluster_id, total, num_clusters, unroll=1):
                tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                ab_consumer.reset()
                peek = cutlass.Boolean(1)
                if is_leader_cta:
                    peek = ab_consumer.try_wait()
                    acc_pipeline.producer_acquire(acc_producer_state)
                for k_tile in range(k_tile_cnt):
                    if is_leader_cta:
                        handle = ab_consumer.wait_and_advance(peek)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                        crd = (None, None, None, handle.index)
                        cute.gemm(tiled_mma, tCtAcc, tCrA[crd], tCrB[crd], tCtAcc)
                        handle.release()
                        peek = cutlass.Boolean(1)
                        if handle.count + 1 < k_tile_cnt:
                            peek = ab_consumer.try_wait()
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
            acc_pipeline.producer_tail(acc_producer_state)

        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            c_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stage,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 32 * len(self.epilogue_warp_id)
                ),
            )
            executed = Int32(0)
            sm = utils.gemm.sm100
            tCtAcc_t = sm.transform_partitioned_tensor_layout(tCtAcc_base)
            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = (
                sm.epilogue_tmem_copy_and_partition(
                    self,
                    tidx,
                    tCtAcc_t,
                    sm.transform_partitioned_tensor_layout(tCgCs[0]),
                    epi_tile,
                    True,
                )
            )
            tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
            tiled_copy_r2s, tRS_rC, tRS_sC = sm.epilogue_smem_copy_and_partition(
                self, tiled_copy_t2r, tTR_rC, tidx, sC
            )
            atoms = (c_atom0, c_atom1, c_atom2, c_atom3)
            parts = []
            bSG_sC = None
            for o in cutlass.range_constexpr(TP_SIZE):
                tCgC_epi = cute.flat_divide(
                    sm.transform_partitioned_tensor_layout(tCgCs[o]), epi_tile
                )
                bSG_sC, part = cpasync.tma_partition(
                    atoms[o],
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sC, 0, 2),
                    cute.group_modes(tCgC_epi, 0, 2),
                )
                parts.append(part)
            subtiles_per_tile = self.tile_n // ROW_ALIGN
            epi_bar = pipeline.NamedBarrier(
                barrier_id=self.epilog_sync_bar_id, num_threads=128
            )
            for t in cutlass.range(cluster_id, total, num_clusters, unroll=1):
                m_tile, j = self.tile_of(t, n_live, j0)
                tTR_tAcc = tTR_tAcc_base[
                    (None, None, None, None, None, acc_consumer_state.index)
                ]
                acc_pipeline.consumer_wait(acc_consumer_state)
                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                subtiles = cute.size(tTR_tAcc.shape, mode=[3])
                for sub in cutlass.range_constexpr(subtiles):
                    cute.copy(
                        tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc
                    )
                    tRS_rC.store(
                        tiled_copy_r2s.retile(tTR_rAcc).load().to(self.c_dtype)
                    )
                    c_buffer = (executed * subtiles + sub) % self.num_c_stage
                    cute.copy(
                        tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)]
                    )
                    cute.arch.fence_proxy("async.shared", space="cta")
                    epi_bar.arrive_and_wait()
                    if warp_idx == self.epilogue_warp_id[0]:
                        n0 = j * self.tile_n + sub * ROW_ALIGN
                        for o in cutlass.range_constexpr(TP_SIZE):
                            lo = _pick_i32(Int32(o), Int32(0), off1, off2, off3)
                            hi = lo + _pick_i32(Int32(o), rows0, rows1, rows2, rows3)
                            if n0 >= lo and n0 < hi:
                                g = (n0 - lo) // ROW_ALIGN
                                dst = parts[o][
                                    (
                                        None,
                                        None,
                                        None,
                                        m_tile,
                                        g // subtiles_per_tile,
                                        0,
                                    )
                                ]
                                dst = cute.group_modes(dst, 1, cute.rank(dst))
                                cute.copy(
                                    atoms[o],
                                    bSG_sC[(None, c_buffer)],
                                    dst[(None, g % subtiles_per_tile)],
                                )
                        c_pipeline.producer_commit()
                        c_pipeline.producer_acquire()
                    epi_bar.arrive_and_wait()
                with cute.arch.elect_one():
                    acc_pipeline.consumer_release(acc_consumer_state)
                acc_consumer_state.advance()
                executed += 1
            c_pipeline.producer_tail()
            if warp_idx == self.epilogue_warp_id[0]:
                cute.arch.cp_async_bulk_wait_group(0, read=False)
                fence_proxy_async_global()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
            exit_bar = pipeline.NamedBarrier(barrier_id=4, num_threads=128)
            exit_bar.arrive_and_wait()
            # Exit: count local CTAs; CTA 0 then joins every rank once.
            if tidx == 0:
                red_release_gpu(base + LOCAL_DONE * 8, Int64(1))
                if bidx == 0:
                    spin_until_gpu_hot(base + LOCAL_DONE * 8, lap * self.num_ctas)
                    red_release_sys_multicast(multicast + EXIT * 8, Int64(1))
                    spin_until_sys_hot(base + EXIT * 8, lap * TP_SIZE)
                # Every pull unit was awaited before the last GEMM tile, so the
                # last CTA may rearm the pull counters for the next call.
                old = atom_add_gpu(base + FINISH * 8, Int64(1))
                if old == lap * self.num_ctas - 1:
                    for i in cutlass.range(TP_SIZE * self.groups, unroll=1):
                        st_relaxed_gpu(base + Int64(PULL_READY + i) * 8, Int64(0))
                    st_relaxed_gpu(base + EPOCH * 8, lap)
