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

"""Full-history BF16 paged DSA scores on Hopper."""

from functools import cache

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90
import torch
from cuda.bindings.driver import CUstream
from cutlass import Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.tensor_utils import LayoutEnum
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement, pdl_enabled
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

SM90_WGMMA_M = 64
SM90_WGMMA_K = 16  # BF16
_QUERY_GROUPS = (1, 4, 8)
_TMA_EVICT_FIRST = 0x12F0000000000000


@dsl_user_op
def _evict_last_policy(*, loc=None, ip=None):
    # Scalar L2::evict_last cache policy is not exposed by CUTLASS DSL 4.8.
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [],
            "createpolicy.fractional.L2::evict_last.b64 $0,1.0;",
            "=l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _store_f32_evict_last(address, value, policy, *, loc=None, ip=None):
    # Scalar L2::evict_last store hint is not exposed by CUTLASS DSL 4.8.
    llvm.inline_asm(
        None,
        [
            address.ir_value(loc=loc, ip=ip),
            value.ir_value(loc=loc, ip=ip),
            policy.ir_value(loc=loc, ip=ip),
        ],
        "st.global.wb.L2::cache_hint.f32 [$0],$1,$2;",
        "l,f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _query_group_size(q, q_len_per_req):
    # Flatten the row and head axes only when they form a view. Padded heads
    # are fine as long as the outer stride continues the same sequence.
    if q.stride(0) == q.shape[1] * q.stride(1):
        for size in reversed(_QUERY_GROUPS):
            if q_len_per_req % size == 0:
                return size
    return 1


@register_kernel(
    "attention",
    "dsa_paged_score",
    name="cute_dsl_dsa_paged_score_sm90",
    solution="cute_dsl",
    capability=CapabilityRequirement(
        vendors=frozenset({"nvidia"}),
        min_arch_version=ArchVersion(9, 0),
        max_arch_version=ArchVersion(9, 0),
    ),
    signatures=frozenset(
        {
            format_signature(
                q=dense_tensor_format(torch.bfloat16),
                index_k_cache=dense_tensor_format(torch.bfloat16),
                weights=dense_tensor_format(torch.float32),
                block_table=dense_tensor_format(torch.int32),
                context_lens=dense_tensor_format(torch.int32),
            )
        }
    ),
    traits={
        "index_heads": frozenset({8, 16, 32}),
        "head_dim": frozenset({128}),
        "page_size": frozenset({64, 128}),
    },
    priority=Priority.PERFORMANT,
)
def cute_dsl_dsa_paged_score_sm90(
    q,
    index_k_cache,
    weights,
    block_table,
    context_lens,
    max_seq_len,
    page_size,
    q_len_per_req: int,
    out=None,
):
    rows, heads, dim = q.shape
    cache_length, key_dim = index_k_cache.shape
    if key_dim != dim or cache_length % page_size:
        raise ValueError("Expected matching Q/K head dimensions and whole K pages")
    if (
        weights.shape != (rows, heads)
        or block_table.ndim != 2
        or block_table.stride(-1) != 1
        or context_lens.shape != (rows,)
    ):
        raise ValueError(
            "Expected row weights, a page table and one context length per query"
        )
    if not isinstance(q_len_per_req, int) or q_len_per_req <= 0 or rows % q_len_per_req:
        raise ValueError(
            "q_len_per_req must be a positive integer that divides query rows"
        )

    if block_table.shape[0] < rows // q_len_per_req:
        raise ValueError("Expected one page-table row per request")

    group_size = _query_group_size(q, q_len_per_req)
    groups = rows // group_size
    partitions = 1
    if rows and max_seq_len and cache_length and block_table.numel():
        sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
        max_wave = 16

        tiles = triton.cdiv(max_seq_len, SM90_WGMMA_M)
        tile_wave = 0

        wave_cap = 3
        tiles_per_cta = 8
        max_bucket_tiles = 8192
        bucket_len = 1 << (max_seq_len.bit_length() - 1)
        total_tiles = groups * (bucket_len // SM90_WGMMA_M)

        if 0 < total_tiles <= max_bucket_tiles:
            tile_wave = min(
                wave_cap, triton.cdiv(total_tiles, tiles_per_cta * sm_count)
            )
        if tile_wave:
            partitions = min(tiles, triton.cdiv(tile_wave * sm_count, groups))
        else:
            target = triton.cdiv(max_wave * sm_count, groups)
            partitions = min(tiles, triton.next_power_of_2(target))

        # Tail columns are int32, including the rounded-up tile, CTA offset
        # and the final stride. The row-strided output address is still int64.
        threads = 128 * (1 + triton.cdiv(group_size * heads, 128))
        if max_seq_len + SM90_WGMMA_M - 1 + partitions * threads >= 2**31:
            raise ValueError("Score tail coordinates must fit in int32")

    if out is None:
        out = torch.empty((rows, max_seq_len), device=q.device, dtype=torch.float32)
    elif (
        out.shape != (rows, max_seq_len)
        or out.dtype != torch.float32
        or not out.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous FP32 scores [rows, max_seq_len] on the query device"
        )

    if not out.numel():
        return out
    if not cache_length or not block_table.numel():
        return out.fill_(-float("inf"))

    with torch.cuda.device(q.device):
        packed_q = q.view(groups, group_size * heads, dim)
        _compile_score(heads, page_size, q.device.index, pdl_enabled())(
            *_tensors(index_k_cache, packed_q, weights, block_table, context_lens, out),
            cutlass.Int32(q_len_per_req),
            cutlass.Int32(partitions),
            CUstream(torch.cuda.current_stream(q.device).cuda_stream),
        )
    return out


def _tensors(key, query, weights, page_table, context_lens, output):
    k = from_dlpack(key, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    q = from_dlpack(query, assumed_align=16).mark_layout_dynamic(leading_dim=2)
    rest = [
        from_dlpack(tensor).mark_layout_dynamic(leading_dim=tensor.ndim - 1)
        for tensor in (weights, page_table, context_lens, output)
    ]
    return k, q, *rest


@cache
def _compile_score(heads, page_size, device_index, enable_pdl: bool):
    device = torch.device("cuda", device_index)
    key = torch.empty((page_size, 128), device=device, dtype=torch.bfloat16)
    query = torch.empty((2, heads, 128), device=device, dtype=torch.bfloat16)
    weights = torch.empty((2, heads), device=device, dtype=torch.float32)
    page_table = torch.empty((2, 2), device=device, dtype=torch.int32)
    context_lens = torch.empty((2,), device=device, dtype=torch.int32)
    output = torch.empty((2, SM90_WGMMA_M), device=device, dtype=torch.float32)
    return cute.compile(
        _launch_paged_score,
        heads,
        page_size,
        enable_pdl,
        *_tensors(key, query, weights, page_table, context_lens, output),
        cutlass.Int32(1),
        cutlass.Int32(1),
        CUstream(0),
    )


@cute.jit
def _launch_paged_score(
    heads: cutlass.Constexpr,
    page_size: cutlass.Constexpr,
    enable_pdl: cutlass.Constexpr,
    key: cute.Tensor,
    query: cute.Tensor,
    weights: cute.Tensor,
    page_table: cute.Tensor,
    context_lens: cute.Tensor,
    output: cute.Tensor,
    qolen: cutlass.Int32,
    partitions: cutlass.Int32,
    stream: CUstream,
):
    # Compile the three kernel geometries together. A change in verify width
    # selects a launch in the host stub without retracing or reading the GPU.
    for i in cutlass.range_constexpr(len(_QUERY_GROUPS)):
        size = _QUERY_GROUPS[i]
        if query.shape[1] == size * heads:
            PagedDSAScore(heads, page_size, size, enable_pdl=enable_pdl)(
                key,
                query,
                weights,
                page_table,
                context_lens,
                output,
                qolen,
                partitions,
                stream,
            )


class PagedDSAScore:
    """Score the visible Token K history in logical token order."""

    def __init__(
        self,
        heads: int,
        page_size: int,
        group_size: int,
        enable_pdl: bool = False,
    ):
        self.heads = heads
        self.dim = 128  # Index head dimension supported by this kernel.
        self.group_size = group_size
        self.group_heads = group_size * heads
        self.n = min(128, self.group_heads)
        self.compute_wgs = self.group_heads // self.n
        self.queries_per_wg = self.n // heads
        self.stages = 4
        self.compute_warps = 4 * self.compute_wgs
        self.inner_loop = self.dim // SM90_WGMMA_K
        self.enable_pdl = enable_pdl

        self.page_size = page_size

    @cute.jit
    def __call__(
        self,
        key: cute.Tensor,  # [num_pages * page_size, 128]
        query: cute.Tensor,  # [groups, queries_per_group * nheads, 128]
        weights: cute.Tensor,  # [rows, nheads]
        page_table: cute.Tensor,  # [bsz, max_pages_among_reqs]
        context_lens: cute.Tensor,  # [rows]
        output: cute.Tensor,  # [rows, max_seq_len]
        qolen: cutlass.Int32,
        partitions: cutlass.Int32,
        stream: CUstream,
    ):
        # WGMMA: Key [64,128] @ Query.T [128,self.n]
        # 1. input:  BF16
        # 2. accm_t: FP32
        mma = sm90.make_trivial_tiled_mma(
            cutlass.BFloat16,  # inputA.dtype
            cutlass.BFloat16,  # inputB.dtype
            cute.nvgpu.OperandMajorMode.K,  # inputA.k_major
            cute.nvgpu.OperandMajorMode.K,  # inputB.k_major
            cutlass.Float32,  # accumC
            (1, 1, 1),
            (SM90_WGMMA_M, self.n),  # m64-k16-n(nheads)
        )

        # cute.slice_(mma_tiler_mnk, (None, 0, None))
        # cute.append(a_smem_shape, self.stages)
        # k_smem_layout: [SM90_WGMMA_M, k, stages]
        k_smem_layout = sm90.make_smem_layout_a(
            LayoutEnum.ROW_MAJOR,
            (SM90_WGMMA_M, self.n, 128),
            cutlass.BFloat16,
            self.stages,
        )

        # Q storage contains the complete group, including both WGs' heads.
        q_smem_layout = sm90.make_smem_layout_b(
            LayoutEnum.ROW_MAJOR,
            (SM90_WGMMA_M, self.group_heads, 128),
            cutlass.BFloat16,
            1,
        )

        # Build a TMA descriptor for one full 64-token K tile.
        k_tma_map, k_global_idx = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            key,  # k_hbm
            # [SM90_WGMMA_M, k, stage] -> [SM90_WGMMA_M, k], fixed at stage 0
            cute.slice_(k_smem_layout, (None, None, 0)),
            (SM90_WGMMA_M, self.dim),  # one complete K tile per stage
        )

        # One TMA loads all queries in this group.
        q_copy_layout = cute.slice_(q_smem_layout, (None, None, 0))
        q_tma_layout = cute.make_composed_layout(
            q_copy_layout.inner,
            0,
            cute.make_layout(
                (1, q_copy_layout.outer.shape[0], q_copy_layout.outer.shape[1]),
                stride=(
                    0,
                    q_copy_layout.outer.stride[0],
                    q_copy_layout.outer.stride[1],
                ),
            ),
        )
        q_tma_map, q_global_idx = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            query,  # q_hbm
            q_tma_layout,
            (1, self.group_heads, 128),
        )

        self.kernel(
            k_tma_map,
            k_global_idx,
            q_tma_map,
            q_global_idx,
            weights,
            page_table,
            context_lens,
            output,
            mma,
            k_smem_layout,
            q_smem_layout,
            qolen,
            partitions,
        ).launch(
            grid=(query.shape[0], partitions, 1),
            block=(128 * (1 + self.compute_wgs), 1, 1),
            stream=stream,
        )

    # ========================================================================
    # SECTION 3/6 — CTA resources
    # ========================================================================
    @cute.kernel
    def kernel(
        self,
        k_tma_map: cute.CopyAtom,
        key: cute.Tensor,
        q_tma_map: cute.CopyAtom,
        query: cute.Tensor,
        weights: cute.Tensor,
        page_table: cute.Tensor,
        context_lens: cute.Tensor,
        output: cute.Tensor,
        mma: cute.TiledMma,
        k_smem_layout: cute.ComposedLayout,
        q_smem_layout: cute.ComposedLayout,
        qolen: cutlass.Int32,
        partitions: cutlass.Int32,
    ):
        # Signal even CTAs with no assigned tiles; PDL eligibility requires
        # every CTA in the grid to signal or retire.
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        group, part, _ = cute.arch.block_idx()
        width = output.shape[1]
        tiles = self.group_tiles(group, width, context_lens)
        # Padding stays on the original rectangular grid, including all-empty rows.
        self.fill_score_tail(
            output, cutlass.Int64(group) * self.group_size, tiles, partitions
        )
        if cutlass.const_expr(self.group_size > 1):
            if query.shape[0] > 1 and partitions > 1:
                group, part, partitions, tiles = self.partition_work(
                    group, part, partitions, tiles, query.shape[0], width, context_lens
                )
        tiles_per_cta = cutlass.Int32(cute.ceil_div(tiles, partitions))
        tile_begin = part * tiles_per_cta
        if tile_begin < tiles:
            self.score_range(
                group,
                tile_begin,
                cutlass.min(tiles_per_cta, tiles - tile_begin),
                k_tma_map,
                key,
                q_tma_map,
                query,
                weights,
                page_table,
                context_lens,
                output,
                mma,
                k_smem_layout,
                q_smem_layout,
                qolen,
            )

    @cute.jit
    def group_tiles(self, group, width, context_lens):
        first_row = cutlass.Int64(group) * self.group_size
        longest = cutlass.Int32(0)
        for q in cutlass.range_constexpr(self.group_size):
            longest = cutlass.max(longest, context_lens[first_row + q])
        return self.tiles_in_row(width, longest)

    @cute.jit
    def partition_work(
        self, group, part, partitions, tiles, groups, width, context_lens
    ):
        # One lane per group in small batches. For larger batches each lane
        # sums a contiguous range, then the owning lane's range is refined.
        lane = cute.arch.lane_idx()
        span = cutlass.Int32(cute.ceil_div(groups, 32))
        first = lane * span
        first_tiles = cutlass.Int32(0)
        if first < groups:
            first_tiles = self.group_tiles(first, width, context_lens)
        weight = cutlass.Int64(first_tiles)
        mixed = (first < groups) & (first_tiles != tiles)
        for g in cutlass.range(first + 1, cutlass.min(first + span, groups), unroll=1):
            n = self.group_tiles(g, width, context_lens)
            weight += n
            mixed |= n != tiles

        if cute.arch.vote_ballot_sync(mixed) != 0:
            prefix = weight
            for level in cutlass.range_constexpr(5):
                delta = cute.arch.shuffle_sync_up(prefix, 1 << level)
                if lane >= 1 << level:
                    prefix += delta
            total = cute.arch.shuffle_sync(prefix, 31)
            # Group g owns the CTAs between successive cumulative limits.
            # Give each group one CTA, distributing the rest by visible tiles.
            extra = cutlass.Int64(groups) * (partitions - 1)
            cta = cutlass.Int64(group) * partitions + part
            limit = cutlass.min(first + span, groups) + prefix * extra // total
            owner = cute.arch.popc(cute.arch.vote_ballot_sync(limit <= cta))
            group = cutlass.Int32(owner) * span
            before = cute.arch.shuffle_sync(prefix - weight, owner)
            tiles = cute.arch.shuffle_sync(first_tiles, owner)
            begin = group + before * extra // total
            end = group + 1 + (before + tiles) * extra // total
            while end <= cta:
                group += 1
                before += tiles
                tiles = self.group_tiles(group, width, context_lens)
                begin = end
                end = group + 1 + (before + tiles) * extra // total
            part = cutlass.Int32(cta - begin)
            partitions = cutlass.Int32(end - begin)
        return (
            cute.arch.make_warp_uniform(group),
            cute.arch.make_warp_uniform(part),
            cute.arch.make_warp_uniform(partitions),
            cute.arch.make_warp_uniform(tiles),
        )

    @cute.jit
    def score_range(
        self,
        row,
        tile_begin,
        count,
        k_tma_map,
        key,
        q_tma_map,
        query,
        weights,
        page_table,
        context_lens,
        output,
        mma,
        k_smem_layout,
        q_smem_layout,
        qolen,
    ):
        tid, _, _ = cute.arch.thread_idx()
        first_row = cutlass.Int64(row) * self.group_size
        smem = utils.SmemAllocator()

        # k_smem: [SM90_WGMMA_M, k, stages]
        k_smem = smem.allocate_tensor(
            cutlass.BFloat16,
            k_smem_layout.outer,
            byte_alignment=1024,
            swizzle=k_smem_layout.inner,
        )

        # q_smem: [group_heads, k, 1]
        q_smem = smem.allocate_tensor(
            cutlass.BFloat16,
            q_smem_layout.outer,
            byte_alignment=1024,
            swizzle=q_smem_layout.inner,
        )
        mapped_pages = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout(self.stages)
        )

        # Full/empty barriers; first K tile shares its full barrier with Q.
        barrier_storage = smem.allocate_array(cutlass.Int64, 2 * self.stages)
        full_barriers = barrier_storage
        empty_barriers = barrier_storage + self.stages
        if tid == 0:
            for stage in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(full_barriers + stage, 1)
                cute.arch.mbarrier_init(empty_barriers + stage, self.compute_warps)

        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        # tile shape : [SM90_WGMMA_M, 128]
        # tile no.   : [num_k_tiles, num_dim_tiles]
        # selection  :    (None,            0)
        # k_tiles_hbm: [SM90_WGMMA_M, 128, num_k_tiles]
        k_tiles_hbm = cute.local_tile(
            key,  # [num_pages * page_size, 128]
            (SM90_WGMMA_M, self.dim),
            (None, 0),  # [:, 0]
        )

        # build tma copy map
        # smem_dst: [(SM90_WGMMA_M, 128), n_stages]
        # hbm_src : [(SM90_WGMMA_M, 128), num_k_tiles]
        k_tma_dst_smem, k_tma_src_hbm = cute.nvgpu.cpasync.tma_partition(
            k_tma_map,
            0,
            cute.make_layout(1),  # non-multi_cast
            cute.group_modes(k_smem, 0, 2),
            cute.group_modes(k_tiles_hbm, 0, 2),
        )

        q_tiles_hbm = cute.local_tile(
            query,  # [groups, group_heads, 128]
            (1, self.group_heads, 128),
            (row, 0, 0),  # select row; keep all heads and index dimensions
        )

        # build tma copy map
        # smem_dst: [(nheads, 128), 1]
        # hbm_src : [(nheads, 128), 1]
        q_tma_dst_smem, q_tma_src_hbm = cute.nvgpu.cpasync.tma_partition(
            q_tma_map,
            0,
            cute.make_layout(1),
            cute.group_modes(q_smem, 0, 2),
            cute.group_modes(q_tiles_hbm, 0, 3),
        )

        mma_operand_slice = mma.get_slice(0)

        # k_smem: [SM90_WGMMA_M, 128, n_stages]
        # q_smem: [nheads, 128, 1]
        # layout changed by mma.partition_A
        k_mma_desc = mma.make_fragment_A(mma_operand_slice.partition_A(k_smem))
        wg = cute.arch.make_warp_uniform((tid // 128) % self.compute_wgs)
        q_operand = cute.local_tile(q_smem, (self.n, self.dim), (wg, 0, None))
        q_mma_desc = mma.make_fragment_B(mma_operand_slice.partition_B(q_operand))

        accumulator_coords = mma.get_slice(tid % 128).partition_C(
            cute.make_identity_tensor((SM90_WGMMA_M, self.n))
        )
        # accumulator_coords.shape: (SM90_WGMMA_M * self.n) / 128
        acc0 = cute.make_rmem_tensor(accumulator_coords.shape, cutlass.Float32)
        acc1 = cute.make_rmem_tensor(accumulator_coords.shape, cutlass.Float32)

        if tid >= (self.compute_warps * 32):
            if cutlass.const_expr(self.group_size == 1 or self.compute_wgs == 2):
                cute.arch.setmaxregister_decrease(48)
            if (tid // 32) == self.compute_warps:
                self.produce(
                    k_tma_map,
                    k_tma_dst_smem,
                    k_tma_src_hbm,
                    q_tma_map,
                    q_tma_src_hbm,
                    q_tma_dst_smem,
                    full_barriers,
                    empty_barriers,
                    mapped_pages,
                    tile_begin,
                    count,
                    page_table,
                    first_row // qolen,
                    cutlass.Int64(key.shape[0]),
                )
        else:
            if cutlass.const_expr(self.group_size == 1):
                cute.arch.setmaxregister_increase(248)
            elif cutlass.const_expr(self.compute_wgs == 2):
                # Two N=128 consumers keep both accumulators. The producer
                # gives back registers: 128 * (48 + 2 * 224) = 63,488 per CTA.
                cute.arch.setmaxregister_increase(224)
            self.consume(
                mma,
                k_mma_desc,
                q_mma_desc,
                acc0,
                acc1,
                full_barriers,
                empty_barriers,
                mapped_pages,
                tile_begin,
                count,
                first_row,
                weights,
                context_lens,
                output,
            )
        cute.arch.sync_threads()

    @cute.jit
    def fill_score_tail(self, output, first_row, tiles, partitions):
        _, cta_id_in_query, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        blk_dim, _, _ = cute.arch.block_dim()

        # wgmma::m level write output[row, invalid_idx] with -inf
        tail_begin = tiles * SM90_WGMMA_M
        idx = cta_id_in_query * blk_dim + tid
        for column in cutlass.range(
            tail_begin + idx,
            cutlass.Int32(output.shape[1]),
            partitions * blk_dim,
            unroll=1,
        ):
            for q in cutlass.range_constexpr(self.group_size):
                output[first_row + q, cutlass.Int64(column)] = cutlass.Float32(
                    float("-inf")
                )

    # ========================================================================
    # SECTION 4/6 — TMA producer: Map logical tokens to physical K slots
    # ========================================================================
    @cute.jit
    def tiles_in_row(self, width, context):
        # min(max_histo, own_histo)
        visible_tokens = cutlass.max(
            cutlass.Int32(0), cutlass.min(context, cutlass.Int32(width))
        )
        return cutlass.Int32(cute.ceil_div(visible_tokens, SM90_WGMMA_M))

    @cute.jit
    def produce(
        self,
        k_tma_map,
        k_tma_dst_smem,
        k_tma_src_hbm,
        q_tma_map,
        q_tma_src_hbm,
        q_tma_dst_smem,
        full_barriers,
        empty_barriers,
        mapped_pages,
        tile_begin,
        count,
        page_table,
        req_id,
        cache_length,
    ):
        empty_phase = cutlass.Int32(0)
        for i in cutlass.range(count, unroll=1):
            token_begin = cutlass.Int64(tile_begin + i) * SM90_WGMMA_M
            phy_begin = self.resolve_key_slot(
                token_begin, page_table, req_id, cache_length
            )
            slot = i % self.stages
            if i >= self.stages:
                empty_phase = (i // self.stages - 1) % 2
                cute.arch.mbarrier_wait(empty_barriers + slot, empty_phase)

            self.load_key(
                k_tma_map,
                k_tma_dst_smem,
                k_tma_src_hbm,
                full_barriers,
                mapped_pages,
                slot,
                phy_begin,
                cache_length,
                i == 0,
            )
            if i == 0:
                cute.copy(
                    q_tma_map,
                    q_tma_src_hbm,
                    q_tma_dst_smem[None, 0],
                    tma_bar_ptr=full_barriers,
                )

    @cute.jit
    def resolve_key_slot(
        self,
        token_begin,
        page_table,
        req_id,
        cache_length,
    ):
        # A 64-token tile stays in one physical page.
        logical_page = token_begin // self.page_size
        phy_begin = cache_length  # Out-of-pool TMA source for zero-fill.
        if (
            req_id >= 0
            and req_id < page_table.shape[0]
            and logical_page < page_table.shape[1]
        ):
            page = cutlass.Int64(page_table[req_id, logical_page])
            if page >= 0 and page < cache_length // self.page_size:
                phy_begin = page * self.page_size + token_begin % self.page_size
        return phy_begin

    @cute.jit
    def load_key(
        self,
        k_tma_map: cute.CopyAtom,
        k_tma_dst_smem: cute.Tensor,
        k_tma_src_hbm: cute.Tensor,
        full_barriers: cute.Pointer,
        mapped_pages: cute.Tensor,
        slot: cutlass.Int32,
        phy_begin: cutlass.Int64,
        cache_length: cutlass.Int64,
        first_tile: cutlass.Boolean,
    ):
        element_bytes = cutlass.BFloat16.width // 8  # sizeof(BF16)
        transaction_bytes = SM90_WGMMA_M * self.dim * element_bytes  # a
        if first_tile:
            transaction_bytes += self.group_heads * self.dim * element_bytes

        with cute.arch.elect_one():
            mapped_pages[slot] = cutlass.Int32(phy_begin < cache_length)
            cute.arch.mbarrier_arrive_and_expect_tx(
                full_barriers + slot, transaction_bytes
            )

        cute.copy(
            k_tma_map,
            k_tma_src_hbm[None, phy_begin // SM90_WGMMA_M],
            k_tma_dst_smem[None, slot],
            tma_bar_ptr=full_barriers + slot,
            cache_policy=cutlass.Int64(_TMA_EVICT_FIRST),
        )

    # ========================================================================
    # SECTION 5/6 — WGMMA consumer: Overlap dual accumulators with CUDA core work
    # ========================================================================
    @cute.jit
    def load_weights(
        self,
        weights,
        first_row,
        tid,
    ):
        # Load this lane's head weights once per CTA, then reuse them for all K tiles.
        head_weights = cute.make_rmem_tensor(
            cute.make_layout((self.n // 8, 2)), cutlass.Float32
        )
        for h8 in cutlass.range_constexpr(self.n // 8):
            h = (tid % 4) * 2 + h8 * 8
            row = first_row + h // self.heads
            head = h % self.heads
            head_weights[h8, 0] = weights[row, head]
            head_weights[h8, 1] = weights[row, head + 1]
        return head_weights

    @cute.jit
    def consume(
        self,
        mma,
        k_mma_desc,
        q_mma_desc,
        acc0,
        acc1,
        full_barriers,
        empty_barriers,
        mapped_pages,
        tile_begin,
        count,
        first_row,
        weights,
        context_lens,
        output,
    ):
        tid, _, _ = cute.arch.thread_idx()
        first_row += (tid // 128) * self.queries_per_wg
        contexts = cute.make_rmem_tensor(
            cute.make_layout(self.queries_per_wg), cutlass.Int32
        )
        for q in cutlass.range_constexpr(self.queries_per_wg):
            contexts[q] = context_lens[first_row + q]
        head_weights = self.load_weights(weights, first_row, tid)
        store_policy = _evict_last_policy()

        # each cta trigger 2 wgmma for overlapping
        for pair in cutlass.range(cute.ceil_div(count, 2), unroll=1):
            i = pair * 2
            slot0 = i % self.stages
            slot1 = (i + 1) % self.stages
            is_double = (i + 1) < count

            # logical k-tile index processed by this CTA in this iter
            # each k-tile [SM90_WGMMA_M, 128]
            tile = tile_begin + i
            cute.arch.mbarrier_wait(full_barriers + slot0, i // self.stages % 2)

            cute.nvgpu.warpgroup.fence()
            mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
            for k in cutlass.range_constexpr(self.inner_loop):
                cute.gemm(
                    mma,
                    acc0,
                    k_mma_desc[None, None, k, slot0],  # at stage
                    q_mma_desc[None, None, k, 0],
                    acc0,
                )
                mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)

            cute.nvgpu.warpgroup.commit_group()
            if is_double:
                cute.arch.mbarrier_wait(
                    full_barriers + slot1, (i + 1) // self.stages % 2
                )
                cute.nvgpu.warpgroup.fence()
                mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
                for k in cutlass.range_constexpr(self.inner_loop):
                    cute.gemm(
                        mma,
                        acc1,
                        k_mma_desc[None, None, k, slot1],
                        q_mma_desc[None, None, k, 0],
                        acc1,
                    )
                    mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                cute.nvgpu.warpgroup.commit_group()
                cute.nvgpu.warpgroup.wait_group(1)
            else:
                cute.nvgpu.warpgroup.wait_group(0)

            self.epilogue(
                acc0,
                head_weights,
                output,
                tile,
                self.release_stage(mapped_pages, empty_barriers, slot0),
                first_row,
                contexts,
                store_policy,
            )

            if is_double:
                cute.nvgpu.warpgroup.wait_group(0)
                self.epilogue(
                    acc1,
                    head_weights,
                    output,
                    tile + 1,
                    self.release_stage(mapped_pages, empty_barriers, slot1),
                    first_row,
                    contexts,
                    store_policy,
                )
        cute.nvgpu.warpgroup.wait_group(0)

    # ========================================================================
    # SECTION 6/6 — Epilogue: Reduce head scores to one score per token
    # ========================================================================
    @cute.jit
    def release_stage(self, mapped_pages, empty_barriers, slot):
        # WGMMA is done with K. Snapshot page validity before releasing the
        # stage so the producer can refill it during the head reduction.
        mapped = cutlass.Int32(0)
        if cute.arch.lane_idx() == 0:
            mapped = mapped_pages[slot]
            cute.arch.mbarrier_arrive(empty_barriers + slot)
        return cute.arch.shuffle_sync(mapped, 0)

    @cute.jit
    def epilogue(
        self,
        acc: cute.Tensor,
        head_weights: cute.Tensor,
        output: cute.Tensor,
        tile: cutlass.Int32,
        mapped: cutlass.Int32,
        first_row: cutlass.Int64,
        contexts: cute.Tensor,
        store_policy: Uint64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        lane_id = tid % 32
        warp_id = (tid % 128) // 32

        #  WGMMA::M × self.n / tids (128)
        flat = cute.make_tensor(acc.iterator, cute.make_layout(self.n // 2))
        r = lane_id % 4
        col = tile * SM90_WGMMA_M + warp_id * 16 + lane_id // 4 + r * 8
        row_stride = cutlass.Int64(output.stride[0])
        col_i64 = cutlass.Int64(col)
        for q in cutlass.range_constexpr(self.queries_per_wg):
            v0 = cutlass.Float32(0)
            v1 = cutlass.Float32(0)
            for h8 in cutlass.range_constexpr(self.heads // 8):
                i = q * (self.heads // 8) + h8
                w0 = head_weights[i, 0]
                w1 = head_weights[i, 1]
                v0 = (
                    v0
                    + cutlass.max(flat[4 * i], 0.0) * w0
                    + cutlass.max(flat[4 * i + 1], 0.0) * w1
                )
                v1 = (
                    v1
                    + cutlass.max(flat[4 * i + 2], 0.0) * w0
                    + cutlass.max(flat[4 * i + 3], 0.0) * w1
                )
            v0 = v0 + cute.arch.shuffle_sync_bfly(v0, 1)
            v0 = v0 + cute.arch.shuffle_sync_bfly(v0, 2)
            v1 = v1 + cute.arch.shuffle_sync_bfly(v1, 1)
            v1 = v1 + cute.arch.shuffle_sync_bfly(v1, 2)
            if r < 2 and col < output.shape[1]:
                value = v0 if r == 0 else v1
                if mapped == 0 or col >= contexts[q]:
                    value = cutlass.Float32(-float("inf"))
                offset = (first_row + q) * row_stride + col_i64
                _store_f32_evict_last(
                    (output.iterator + offset).toint(), value, store_policy
                )
