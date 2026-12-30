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

"""BF16 TP projections sharing a persistent 2-CTA GEMM.

Derived from NVIDIA CUTLASS dense_gemm_persistent.py at revision
5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee; retain its BSD license above.

Columns multicast input K groups while GEMM runs and return a borrowed receive
view. Rows reuse the existing input publication, producer-major partials and
in-band reduction protocol. Each CTA joins reduction after its own GEMM work;
there is no global GEMM completion barrier before row reduction.
"""

from dataclasses import dataclass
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
from tokenspeed_kernel.ops.communication._cute_dsl.tp_projection_communication import (
    TPProjectionCommunication,
    _canonicalize_zero_pair,
)

ROW_ALIGN = 32
COLUMN_STORE_STEP = 16
CHUNK_K = 64
GROUP_K = 14
PUSH_WARPS = 4
INPUT_READY = 0


@dataclass(frozen=True)
class ColumnControlLayout:
    exit_count: int
    epoch: int
    finish: int
    local_done: int
    local_group_done: int
    input_group_epoch: int
    input_multicast: int
    control_multicast: int
    control_local: int
    rank: int
    word_count: int


def column_control_layout(world_size: int, groups: int) -> ColumnControlLayout:
    exit_count = max(8, world_size)
    epoch = ceil_div(exit_count + 1, 16) * 16
    local_group_done = epoch + 16
    input_group_epoch = local_group_done + groups
    pointers = ceil_div(input_group_epoch + world_size * groups, 16) * 16
    return ColumnControlLayout(
        exit_count=exit_count,
        epoch=epoch,
        finish=epoch + 1,
        local_done=epoch + 2,
        local_group_done=local_group_done,
        input_group_epoch=input_group_epoch,
        input_multicast=pointers,
        control_multicast=pointers + 1,
        control_local=pointers + 2,
        rank=pointers + 3,
        word_count=pointers + 16,
    )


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
def store_release_sys_multicast(addr: Int64, val: Int64, *, loc=None, ip=None):
    _asm(
        "multimem.st.release.sys.global.b64 [$0], $1;",
        "l,l,~{memory}",
        [addr, val],
        None,
        loc,
        ip,
    )


@dsl_user_op
def store_multicast_bf16x8(
    addr: Int64,
    a: cutlass.Uint32,
    b: cutlass.Uint32,
    c: cutlass.Uint32,
    d: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    _asm(
        "multimem.st.relaxed.sys.global.v4.bf16x2 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        [addr, a, b, c, d],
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
def spin_until_sys_many(addresses: tuple, target: Int64, *, loc=None, ip=None):
    count = len(addresses)
    registers = ", ".join(f"v{i}" for i in range(count))
    code = f"{{ .reg .pred p, q; .reg .b64 {registers}; W: "
    for i in range(count):
        code += f"ld.acquire.sys.global.u64 v{i}, [${i}]; "
    code += f"setp.lt.s64 p, v0, ${count}; "
    for i in range(1, count):
        code += f"setp.lt.s64 q, v{i}, ${count}; or.pred p, p, q; "
    code += "@p nanosleep.u32 32; @p bra W; }"
    _asm(
        code,
        ",".join("l" for _ in range(count + 1)),
        [*addresses, target],
        None,
        loc,
        ip,
    )


@dsl_user_op
def fence_proxy_async_global(*, loc=None, ip=None):
    _asm("fence.proxy.async.global;", "", [], None, loc, ip)


@cute.jit
def _pick_i32(index: Int32, values: tuple) -> Int32:
    result = values[0]
    for i in cutlass.range_constexpr(1, len(values)):
        if index == i:
            result = values[i]
    return result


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


class Bf16TPRowCommunication(TPProjectionCommunication):
    """BF16 specialization of the shared row publication/reduction protocol."""

    def __init__(
        self,
        capacity: int,
        num_ctas: int,
        threads_per_cta: int,
        use_input_multicast: bool,
    ):
        self.row_parallel = True
        self.quantized = False
        self.mma_tiler = (128, 128, 1)
        self.input_phase_clear = False
        self.transposed_input_scales = False
        self.concurrent_reduction = False
        self.cache_group_m = 0
        self.skip_padded_tiles = False
        self.split_accumulator = False
        self.dynamic_gemm = False
        self.ready_flag_scope = "gpu"
        self.use_input_multicast = use_input_multicast
        self.prefetch_weights = capacity == 128
        self.large_row_bucket = capacity >= 128
        self.num_ctas = self.gemm_ctas = self.num_cta_flags = num_ctas
        self.epoch_bank_offset = ((16 + num_ctas + 15) // 16) * 16
        self.threads_per_cta = threads_per_cta
        self.a_dtype = self.c_dtype = cutlass.BFloat16
        self.cta_tile_shape_mnk = (64, 128, CHUNK_K)
        self.scale_warp_id = 6
        self.scale_k_total = 0
        self.reduction_rows = 32

    @cute.jit
    def cta_index(self):
        return cute.arch.block_idx()[0]

    @cute.jit
    def await_owners(
        self,
        tile: Int32,
        rows: cutlass.Constexpr,
        flags: cute.Tensor,
        peer_flags: tuple,
        rank: Int32,
        confirmed: tuple,
    ):
        epoch = cute.arch.load(
            flags.iterator + 16 + self.cta_index(), Int64, sem="acquire", scope="gpu"
        )
        lane = cute.arch.lane_idx()
        updated = ()
        waited = cutlass.Boolean(False)
        for peer in cutlass.range_constexpr(len(peer_flags)):
            owner = (rank + peer) % len(peer_flags)
            lo = owner * rows
            hi = lo + rows
            known = confirmed[peer]
            if (
                not known
                and lo < (tile + 1) * self.cta_tile_shape_mnk[0]
                and hi > tile * self.cta_tile_shape_mnk[0]
            ):
                if lane == peer % 32:
                    value = cute.arch.load(
                        peer_flags[peer].iterator, Int64, sem="acquire", scope="sys"
                    )
                    while value < epoch:
                        value = cute.arch.load(
                            peer_flags[peer].iterator, Int64, sem="acquire", scope="sys"
                        )
                known = cutlass.Boolean(True)
                waited = cutlass.Boolean(True)
            updated += (known,)
        if waited:
            cute.arch.sync_warp()
            cute.arch.fence_proxy("async.global")
        return updated


class Bf16TPProjectionKernel:
    """One column or row projection launch for a configured TP group.

    Receive capacity, grid size and tile sizes are static. Owner row counts,
    the weight shard and the state's buffers are runtime arguments.

    Args:
        capacity: Receive rows per owner, a multiple of 32.
        num_ctas: Persistent grid size, an even CTA count (2-CTA clusters).
        tile_n: Token tile width in [64, 256], divisible by store_rows.
        store_rows: Rows per owner-aligned TMA store. Row reductions require 32.
        row_parallel: Shard input channels and reduce the GEMM partials.
    """

    def __init__(
        self,
        capacity: int,
        num_ctas: int,
        tile_n: int,
        *,
        store_rows: int,
        world_size: int,
        row_parallel: bool,
        use_input_multicast: bool,
        enable_pdl: bool,
    ):
        self.row_parallel = row_parallel
        self.enable_pdl = enable_pdl
        self.world_size = world_size
        self.column_control: ColumnControlLayout | None = None
        self.epilogue_op = lambda value: value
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
            or store_rows not in (COLUMN_STORE_STEP, ROW_ALIGN)
            or (row_parallel and store_rows != ROW_ALIGN)
            or tile_n % store_rows
            or not 64 <= tile_n <= 256
        ):
            raise ValueError("Unsupported TP projection launch shape")
        self.capacity = capacity
        self.num_ctas = num_ctas
        self.tile_n = tile_n
        self.store_rows = store_rows
        self.push_warp_id = 6
        self.threads_per_cta = 32 * (self.push_warp_id + PUSH_WARPS)
        self.communication = (
            Bf16TPRowCommunication(
                capacity, num_ctas, self.threads_per_cta, use_input_multicast
            )
            if row_parallel
            else None
        )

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
            if cutlass.const_expr(self.store_rows == COLUMN_STORE_STEP):
                self.epi_tile = (self.epi_tile[0], self.store_rows)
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
        receives: tuple,
        control: Union[cute.Tensor, None],
        input_source: cute.Tensor,
        row_comm: Union[tuple, None],
        output: Union[cute.Tensor, None],
        owner_rows: tuple,
        stream: cuda.CUstream,
    ):
        """Project packed owner rows into the tuple of owner receive views.

        Weight and receive views use output features as M; input_source holds
        this rank's ordinary input. Owner row counts remain runtime scalars.
        """
        self.gemm_input_size = weight.shape[1]
        self.a_dtype = weight.element_type
        self.b_dtype = inputs.element_type
        self.c_dtype = receives[0].element_type
        self.a_major_mode = utils.LayoutEnum.from_tensor(weight).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(inputs).mma_major_mode()
        self.c_layout = utils.LayoutEnum.from_tensor(receives[0])
        tiled_mma = self._create_tiled_mma()
        self._setup_attributes()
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
            for r in receives
        ]
        self.m_tiles = cute.ceil_div(weight.shape[0], self.mma_tiler[0])
        self.k_tiles = cute.ceil_div(weight.shape[1], self.mma_tiler[2])
        self.groups = (self.k_tiles + GROUP_K - 1) // GROUP_K
        if cutlass.const_expr(not self.row_parallel):
            self.column_control = column_control_layout(self.world_size, self.groups)
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tuple(c_atoms),
            control,
            input_source,
            row_comm,
            output,
            owner_rows,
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
            use_pdl=self.enable_pdl,
        )

    @cute.jit
    def tile_of(self, t: Int32, n_live: Int32, j0: Int32):
        """Work index -> (weight tile, token tile); this rank's token tile first."""
        return t // n_live, (j0 + t % n_live) % n_live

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
        destinations: tuple,
        control: Union[cute.Tensor, None],
        input_source: cute.Tensor,
        row_comm: Union[tuple, None],
        output: Union[cute.Tensor, None],
        owner_rows: tuple,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        c_smem_layout_staged,
        epi_tile: cute.Tile,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        # A TMA store has one destination. Keep every owner's start on a
        # store boundary even when a single MMA tile spans several owners.
        store_rows = cute.size(epi_tile[1])
        offsets = ()
        packed = Int32(0)
        for owner in cutlass.range_constexpr(self.world_size):
            offsets += (packed,)
            packed += (owner_rows[owner] + store_rows - 1) // store_rows * store_rows
        n_live = (packed + self.tile_n - 1) // self.tile_n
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
            for _, mc in destinations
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

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.row_parallel):
            (
                input_peers,
                flags,
                peer_flags,
                ready,
                peer_ready,
                ack,
                peer_ack,
                peers,
                rank,
                notify,
                live_rows,
                raw_weight,
            ) = row_comm
            if bidx == 0 and tidx == 0:
                next_epoch = cute.arch.load(
                    flags.iterator + 16, Int64, sem="acquire", scope="gpu"
                ) + Int64(1)
                cute.arch.store(
                    ready.iterator + 1, Int64(0), sem="relaxed", scope="gpu"
                )
                cute.arch.store(
                    ready.iterator + 2, next_epoch, sem="release", scope="gpu"
                )
            self.communication.stage_input(
                input_source,
                raw_weight,
                None,
                self.capacity,
                input_peers,
                None,
                flags,
                rank,
                peer_ack,
                notify,
                peers[1],
            )
        else:
            rank = Int32(control[self.column_control.rank])
            base = Int64(control[self.column_control.control_local])
            multicast = Int64(control[self.column_control.control_multicast])
        off_rank = _pick_i32(rank, offsets)
        j0 = off_rank // self.tile_n
        if cutlass.const_expr(not self.row_parallel):
            lap = ld_relaxed_gpu(base + self.column_control.epoch * 8) + 1

        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)

        if cutlass.const_expr(not self.row_parallel):
            # Peer entry orders buffer reuse after consumers and counter reset.
            if bidx == 0 and tidx == 0:
                red_release_sys_multicast(
                    multicast + Int64(INPUT_READY + rank) * 8, Int64(1)
                )

            if warp_idx >= self.push_warp_id:
                pw = warp_idx - self.push_warp_id
                lane = cute.arch.lane_idx()
                own_rows = _pick_i32(rank, owner_rows)
                transfer_groups = self.groups
                groups_in_parallel = min(transfer_groups, self.num_ctas)
                group_lane = bidx % groups_in_parallel
                worker = bidx // groups_in_parallel
                workers = (
                    self.num_ctas + groups_in_parallel - 1 - group_lane
                ) // groups_in_parallel
                begin = Int32(Int64(own_rows) * worker // workers)
                end = Int32(Int64(own_rows) * (worker + 1) // workers)
                comm_bar = pipeline.NamedBarrier(
                    barrier_id=6, num_threads=32 * PUSH_WARPS
                )
                if pw == 0 and lane == 0:
                    addresses = tuple(
                        base + Int64(INPUT_READY + (rank + step) % self.world_size) * 8
                        for step in range(1, self.world_size)
                    )
                    spin_until_sys_many(addresses, lap)
                comm_bar.arrive_and_wait()
                read = cute.make_copy_atom(
                    cute.nvgpu.CopyG2ROp(), self.b_dtype, num_bits_per_copy=128
                )
                fragment = cute.make_rmem_tensor((8,), self.b_dtype)
                words = cute.recast_tensor(fragment, cutlass.Uint32)
                input_multicast = Int64(control[self.column_control.input_multicast])
                layout = cute.make_layout((8,), stride=(1,))
                for transfer_group in cutlass.range(
                    group_lane, transfer_groups, groups_in_parallel, unroll=1
                ):
                    g = transfer_group
                    for row in cutlass.range(begin + pw, end, PUSH_WARPS, unroll=1):
                        source_offset = (
                            Int64(row) * input_source.shape[1]
                            + Int64(g) * GROUP_K * CHUNK_K
                        )
                        destination_offset = (
                            Int64(off_rank + row) * self.gemm_input_size
                            + Int64(g) * GROUP_K * CHUNK_K
                        )
                        for vector in cutlass.range(
                            lane, self.group_bytes(g) // 16, 32, unroll=1
                        ):
                            offset = vector * 8
                            src = cute.make_tensor(
                                input_source.iterator
                                + cute.assume(source_offset + offset, divby=8),
                                layout,
                            )
                            cute.copy(read, src, fragment)
                            store_multicast_bf16x8(
                                input_multicast + (destination_offset + offset) * 2,
                                words[0],
                                words[1],
                                words[2],
                                words[3],
                            )
                    # Aggregate locally before the last sender publishes to peers.
                    comm_bar.arrive_and_wait()
                    if pw == 0 and lane == 0 and end > begin:
                        completed = atom_add_gpu(
                            base + Int64(self.column_control.local_group_done + g) * 8,
                            Int64(end - begin),
                        )
                        expected = Int64(own_rows)
                        if completed + Int64(end - begin) == expected:
                            store_release_sys_multicast(
                                multicast
                                + Int64(
                                    self.column_control.input_group_epoch
                                    + rank * self.groups
                                    + g
                                )
                                * 8,
                                lap,
                            )
                    comm_bar.arrive_and_wait()

        if warp_idx == self.tma_warp_id:
            confirmed_groups = tuple(Int32(0) for _ in range(self.world_size))
            confirmed_owners = tuple(
                cutlass.Boolean(False) for _ in range(self.world_size)
            )
            for t in cutlass.range(cluster_id, total, num_clusters, unroll=1):
                m_tile, j = self.tile_of(t, n_live, j0)
                needed = ()
                for owner in cutlass.range_constexpr(self.world_size):
                    lo = offsets[owner]
                    hi = lo + owner_rows[owner]
                    needed += (
                        owner_rows[owner] > 0
                        and lo < (j + 1) * self.tile_n
                        and hi > j * self.tile_n,
                    )
                tAgA_slice = tAgA[(None, m_tile, None, 0)]
                tBgB_slice = tBgB[(None, j, None, 0)]
                if cutlass.const_expr(self.row_parallel):
                    confirmed_owners = self.communication.await_owners(
                        j,
                        self.capacity,
                        flags,
                        peer_flags,
                        rank,
                        confirmed_owners,
                    )
                ab_producer.reset()
                peek = ab_producer.try_acquire()
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    if cutlass.const_expr(not self.row_parallel):
                        if k_tile % GROUP_K == 0:
                            g = k_tile // GROUP_K
                            waited = Int32(0)
                            updated = ()
                            for owner in cutlass.range_constexpr(self.world_size):
                                conf = confirmed_groups[owner]
                                if needed[owner] and g >= conf:
                                    spin_until_sys_hot(
                                        base
                                        + Int64(
                                            self.column_control.input_group_epoch
                                            + owner * self.groups
                                            + g
                                        )
                                        * 8,
                                        lap,
                                    )
                                    conf = g + 1
                                    waited = Int32(1)
                                updated += (conf,)
                            confirmed_groups = updated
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
            atoms = tuple(pair[0] for pair in destinations)
            parts = []
            bSG_sC = None
            for o in cutlass.range_constexpr(self.world_size):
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
            subtiles_per_tile = self.tile_n // store_rows
            epi_bar = pipeline.NamedBarrier(
                barrier_id=self.epilog_sync_bar_id, num_threads=128
            )
            if cutlass.const_expr(self.row_parallel):
                if cluster_id < total and warp_idx == self.epilogue_warp_id[0]:
                    previous_epoch = cute.arch.load(
                        ready.iterator + 16 + bidx, Int64, sem="relaxed", scope="gpu"
                    )
                    _, first_j = self.tile_of(cluster_id, n_live, j0)
                    for peer in cutlass.range_constexpr(self.world_size):
                        owner = (rank + peer) % self.world_size
                        lo = owner * self.capacity
                        hi = lo + self.capacity
                        if cute.arch.lane_idx() == peer:
                            if num_clusters % n_live != 0 or (
                                lo < (first_j + 1) * self.tile_n
                                and hi > first_j * self.tile_n
                            ):
                                arrival = cute.arch.load(
                                    peer_ack[peer].iterator,
                                    Int64,
                                    sem="acquire",
                                    scope="sys",
                                )
                                while arrival < previous_epoch:
                                    arrival = cute.arch.load(
                                        peer_ack[peer].iterator,
                                        Int64,
                                        sem="acquire",
                                        scope="sys",
                                    )
                    cute.arch.sync_warp()
                    fence_proxy_async_global()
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
                        self.epilogue_op(
                            tiled_copy_r2s.retile(tTR_rAcc).load().to(self.c_dtype)
                        )
                    )
                    if cutlass.const_expr(self.row_parallel):
                        bits = cute.recast_tensor(tRS_rC, cutlass.Uint32)
                        for i in cutlass.range_constexpr(cute.size(bits)):
                            bits[i] = _canonicalize_zero_pair(bits[i])
                    c_buffer = (executed * subtiles + sub) % self.num_c_stage
                    cute.copy(
                        tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)]
                    )
                    cute.arch.fence_proxy("async.shared", space="cta")
                    epi_bar.arrive_and_wait()
                    if warp_idx == self.epilogue_warp_id[0]:
                        n0 = j * self.tile_n + sub * store_rows
                        for o in cutlass.range_constexpr(self.world_size):
                            lo = offsets[o]
                            hi = lo + owner_rows[o]
                            if n0 >= lo and n0 < hi:
                                g = (n0 - lo) // store_rows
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
                if cutlass.const_expr(self.enable_pdl and not self.row_parallel):
                    cute.arch.griddepcontrol_launch_dependents()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
            if cutlass.const_expr(not self.row_parallel):
                exit_bar = pipeline.NamedBarrier(barrier_id=4, num_threads=128)
                exit_bar.arrive_and_wait()
                # Exit: count local CTAs; CTA 0 then joins every rank once.
                if tidx == 0:
                    red_release_gpu(base + self.column_control.local_done * 8, Int64(1))
                    if bidx == 0:
                        spin_until_gpu_hot(
                            base + self.column_control.local_done * 8,
                            lap * self.num_ctas,
                        )
                        red_release_sys_multicast(
                            multicast + self.column_control.exit_count * 8, Int64(1)
                        )
                if tidx == 0 and bidx == 0:
                    spin_until_sys_hot(
                        base + self.column_control.exit_count * 8, lap * self.world_size
                    )
                if tidx == 0:
                    # Every transfer was awaited before the last GEMM tile, so the
                    # last CTA may rearm the input counters for the next call.
                    old = atom_add_gpu(base + self.column_control.finish * 8, Int64(1))
                    if old == lap * self.num_ctas - 1:
                        for i in cutlass.range(self.groups, unroll=1):
                            st_relaxed_gpu(
                                base
                                + Int64(self.column_control.local_group_done + i) * 8,
                                Int64(0),
                            )
                        st_relaxed_gpu(base + self.column_control.epoch * 8, lap)

        if cutlass.const_expr(self.row_parallel):
            cute.arch.barrier()
            # TMEM allocation is retired before its pointer storage becomes a queue.
            queue = cute.make_tensor(
                storage.tmem_holding_buf.ptr, cute.make_layout((1, 1))
            )
            self.communication.phase_exchange(
                output,
                peers,
                ready,
                peer_ready,
                ack,
                peer_ack,
                rank,
                queue,
                notify,
                live_rows,
                self.enable_pdl,
            )


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def pick_tile_n(
    shard_rows: int, packed_tokens: int, num_clusters: int, *, max_tile_n: int
) -> int:
    """Smallest token tile matching the largest tile's GEMM wave count."""
    tiles = tuple(n for n in (64, 96, 128, 160, 192, 224, 256) if n <= max_tile_n)
    m_tiles = ceil_div(shard_rows, 256)
    waves = {
        n: ceil_div(m_tiles * ceil_div(packed_tokens, n), num_clusters) for n in tiles
    }
    return min(n for n in tiles if waves[n] == waves[tiles[-1]])


class Bf16TPRowProjectionKernel(Bf16TPProjectionKernel):
    """Adapt the existing row workspace to the shared GEMM's swapped operands."""

    def __init__(
        self,
        capacity: int,
        num_ctas: int,
        tile_n: int,
        rank: int,
        *,
        world_size: int,
        use_input_multicast: bool,
        enable_pdl: bool,
    ) -> None:
        super().__init__(
            capacity,
            num_ctas,
            tile_n,
            store_rows=ROW_ALIGN,
            world_size=world_size,
            row_parallel=True,
            use_input_multicast=use_input_multicast,
            enable_pdl=enable_pdl,
        )
        self.group_rank = rank

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        resident_ctas: cutlass.Constexpr,
        stream: cuda.CUstream,
        output: cute.Tensor,
        peers: tuple,
        ready: cute.Tensor,
        peer_ready: tuple,
        ack: cute.Tensor,
        peer_ack: tuple,
        rank: Int32,
        input_source: cute.Tensor,
        input_peers: tuple,
        input_flags: cute.Tensor,
        peer_input_flags: tuple,
        input_multicast_ptr: Int64,
        live_rows: Int32,
        epilogue_op: cutlass.Constexpr,
    ):
        self.num_ctas = resident_ctas
        self.epilogue_op = epilogue_op
        comm = self.communication
        comm.num_ctas = resident_ctas
        comm.gemm_ctas = resident_ctas
        comm.num_cta_flags = ready.shape[0] - 16
        comm.epoch_bank_offset = (ready.shape[0] + 15) // 16 * 16
        comm.threads_per_cta = self.threads_per_cta
        comm.large_row_bucket = self.capacity >= 128
        comm.a_dtype = b.element_type
        comm.c_dtype = b.element_type
        comm.cta_tile_shape_mnk = (self.tile_n, 128, CHUNK_K)
        comm.scale_warp_id = self.push_warp_id
        comm.scale_k_total = 0
        needed = (self.capacity * (output.shape[1] // 128) + 2 * resident_ctas - 1) // (
            2 * resident_ctas
        )
        comm.reduction_rows = max(32, 1 << (needed - 1).bit_length())
        if cutlass.const_expr(self.capacity >= 512):
            comm.reduction_rows = min(128, comm.reduction_rows)
        destinations = []
        for owner in cutlass.range_constexpr(self.world_size):
            peer = peers[2 + (owner - self.group_rank) % self.world_size]
            destinations.append(
                cute.make_tensor(
                    peer.iterator,
                    cute.make_layout(
                        (peer.shape[1], peer.shape[0], 1), stride=(1, peer.shape[1], 0)
                    ),
                )
            )
        row_comm = (
            input_peers,
            input_flags,
            peer_input_flags,
            ready,
            peer_ready,
            ack,
            peer_ack,
            peers,
            rank,
            input_multicast_ptr,
            live_rows,
            b,
        )
        Bf16TPProjectionKernel.__call__(
            self,
            b,
            a,
            tuple(destinations),
            None,
            input_source,
            row_comm,
            output,
            tuple(Int32(self.capacity) for _ in range(self.world_size)),
            stream,
        )
