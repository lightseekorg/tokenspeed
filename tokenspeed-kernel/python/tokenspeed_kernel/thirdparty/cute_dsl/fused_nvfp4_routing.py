# SPDX-License-Identifier: Apache-2.0
# The cluster routing algorithm is adapted from SGLang's q38_fused_routing.cuh
# at c2f1df56ee2b7c775d2d6bbe463eab9f7a7f24cd.
# https://github.com/sgl-project/sglang/blob/c2f1df56ee2b7c775d2d6bbe463eab9f7a7f24cd/python/sglang/kernels/jit/csrc/moe/q38_fused_routing.cuh
"""Fused top-10 routing, expert tile maps and NVFP4 activation packing."""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint16, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_tensor
from cutlass.cutlass_dsl import T, dsl_user_op
from flashinfer.cute_dsl.fp4_common import get_ptr_as_int64, st_global_u64
from flashinfer.quantization.quantization_cute_dsl_utils import (
    process_nvfp4_block_bfloat,
)

# One routing cluster holds one mask bit per token for each expert.
MAX_ROUTING_ROWS = 512


@cute.jit
def quantize_block(x, scale, packed, scales, block: Int32):
    """Write one valid group of 16 consecutive BF16 values in one request row."""
    blocks_per_row = x.shape[1] // 16
    row = Int64(block // blocks_per_row)
    col = block % blocks_per_row
    sf, data = process_nvfp4_block_bfloat(
        x[row, None], col * 16, Float32(scale[0]), False
    )
    st_global_u64(get_ptr_as_int64(packed[row, None], col * 8), data)
    scales[row, col] = sf


@dsl_user_op
def _peer_count(ptr: cute.Pointer, rank: Int32, *, loc=None, ip=None):
    peer = cute.arch.map_dsmem_ptr(ptr, rank, loc=loc, ip=ip)
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(peer.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip)],
            "ld.shared::cluster.u32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _top10(logits, ids, weights, row, lane):
    # BF16 radix order, then increasing expert id for identical BF16 values.
    # A warp owns one row. Every lane sees the same (unique) winning key and
    # uses it as the exclusive upper bound for the next slot.
    scores = cute.make_rmem_tensor(cute.make_layout(16), BFloat16)
    raw = cute.recast_tensor(scores, Uint16)
    keys = cute.make_rmem_tensor(cute.make_layout(16), Uint32)
    start = Int64(row) * logits.stride[0] + lane * 16
    src = cute.make_tensor(logits.iterator + start, cute.make_layout(16))
    cute.autovec_copy(src, scores)
    for i in cutlass.range_constexpr(16):
        bits = Uint32(raw[i])
        mask = Uint32(0xFFFF) if (bits & Uint32(0x8000)) != 0 else Uint32(0x8000)
        keys[i] = ((bits ^ mask) << 16) | Uint32(65535 - lane * 16 - i)

    upper = Uint32(0)
    chosen = Uint32(0)
    for slot in cutlass.range_constexpr(10):
        best = Uint32(0)
        for i in cutlass.range_constexpr(16):
            key = Uint32(keys[i])
            take = key > best
            if cutlass.const_expr(slot != 0):
                take = take & (key < upper)
            best = key if take else best
        upper = Uint32(cute.arch.warp_redux_sync(best, "max"))
        if lane == slot:
            chosen = upper

    expert = 65535 - Int32(chosen & Uint32(0xFFFF))
    score = Float32(0)
    if lane < 10:
        score = Float32(logits[Int64(row), expert])
    maximum = cute.arch.shuffle_sync(score, 0)
    mass = Float32(0)
    if lane < 10:
        mass = cute.math.exp(score - maximum, fastmath=True)
    total = cute.arch.warp_reduction_sum(mass)
    if lane < 10:
        ids[Int64(row), lane] = expert
        weights[Int64(row), lane] = BFloat16(mass / total)
    return expert


class _ClusterRouter:
    def __init__(self, ctas, threads, enable_pdl, domains):
        self.domains = domains
        self.local_experts = 512 // domains
        self.ctas = ctas
        self.threads = threads
        self.enable_pdl = enable_pdl
        self.warps = threads // 32
        self.rows_per_warp = MAX_ROUTING_ROWS // (ctas * self.warps)
        self.mask_words = MAX_ROUTING_ROWS // (ctas * 32)

    @cute.jit
    def __call__(
        self,
        logits,
        x,
        scale,
        packed,
        scales,
        ids,
        weights,
        expanded,
        permuted,
        cta_expert,
        cta_limit,
        active_ctas,
        padded,
        counts,
        tile: Int32,
        second_output_row: Int32,
        stream: cuda.CUstream,
    ):
        rows = Int32(x.shape[0])
        quant_clusters = cute.ceil_div(rows * 160, self.ctas * self.threads)
        self.fused_nvfp4_routing_cluster_kernel(
            logits,
            x,
            scale,
            packed,
            scales,
            ids,
            weights,
            expanded,
            permuted,
            cta_expert,
            cta_limit,
            active_ctas,
            padded,
            counts,
            tile,
            second_output_row,
        ).launch(
            grid=((1 + quant_clusters) * self.ctas, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(self.ctas, 1, 1),
            smem=4 * (512 * (self.mask_words + 2) + 16),
            use_pdl=self.enable_pdl,
            stream=stream,
        )

    @cute.kernel
    def fused_nvfp4_routing_cluster_kernel(
        self,
        logits: cute.Tensor,
        x: cute.Tensor,
        scale: cute.Tensor,
        packed: cute.Tensor,
        scales: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        expanded: cute.Tensor,
        permuted: cute.Tensor,
        cta_expert: cute.Tensor,
        cta_limit: cute.Tensor,
        active_ctas: cute.Tensor,
        padded: cute.Tensor,
        counts: cute.Tensor,
        tile: Int32,
        second_output_row: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        rows = Int32(x.shape[0])
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
        if block >= self.ctas:
            if cutlass.const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            item = (block - self.ctas) * self.threads + tid
            if item < rows * 160:
                quantize_block(x, scale, packed, scales, item)
        else:
            smem = utils.SmemAllocator()
            masks = smem.allocate_tensor(
                Uint32, cute.make_layout(512 * self.mask_words), 4
            )
            local_counts = smem.allocate_tensor(Int32, cute.make_layout(512), 4)
            offsets = smem.allocate_tensor(Int32, cute.make_layout(512), 4)
            warp_sums = smem.allocate_tensor(Int32, cute.make_layout(16), 4)
            rank = cute.arch.block_idx_in_cluster()
            lane, warp = tid % 32, tid // 32
            span = cute.ceil_div(rows, self.ctas)
            begin = rank * span
            stop = min(span, rows - begin)
            if tid < 512:
                for word in cutlass.range_constexpr(self.mask_words):
                    masks[word * 512 + tid] = Uint32(0)
            cute.arch.sync_threads()

            experts = cute.make_rmem_tensor(cute.make_layout(self.rows_per_warp), Int32)
            for j in cutlass.range_constexpr(self.rows_per_warp):
                r = warp + j * self.warps
                experts[j] = Int32(0)
                if r < stop:
                    e = _top10(logits, ids, weights, begin + r, lane)
                    if lane < 10:
                        experts[j] = e
                        cute.arch.atomic_or(
                            masks.iterator + ((r >> 5) * 512 + e),
                            Uint32(1) << (r & 31),
                            sem="relaxed",
                            scope="cta",
                        )
            cute.arch.sync_threads()
            if cutlass.const_expr(self.enable_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            if tid < 512:
                n = Int32(0)
                for word in cutlass.range_constexpr(self.mask_words):
                    n += Int32(cute.arch.popc(Int32(masks[word * 512 + tid])))
                local_counts[tid] = n
            # Publish each CTA's per-expert counts to every cluster peer.
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            before, total = Int32(0), Int32(0)
            if tid < 512:
                for peer in cutlass.range_constexpr(self.ctas):
                    n = _peer_count(local_counts.iterator + tid, Int32(peer))
                    total += n
                    if rank > peer:
                        before += n
            cute.arch.cluster_arrive()

            tiles = (total + tile - 1) // tile
            inclusive = tiles
            for shift in cutlass.range_constexpr(5):
                other = cute.arch.shuffle_sync_up(
                    inclusive, 1 << shift, mask_and_clamp=0
                )
                if lane >= 1 << shift:
                    inclusive += other
            if (warp < 16) & (lane == 31):
                warp_sums[warp] = inclusive
            cute.arch.sync_threads()
            earlier = Int32(0)
            if (
                (lane < warp)
                & (lane < 16)
                & (
                    lane
                    >= (warp // (self.local_experts // 32)) * (self.local_experts // 32)
                )
            ):
                earlier = warp_sums[lane]
            first_tile = cute.arch.warp_redux_sync(earlier, "add") + inclusive - tiles
            if tid < 512:
                offsets[tid] = first_tile * tile + before
                if tid % self.ctas == rank:
                    counts[tid] = total
                    domain = tid // self.local_experts
                    cta_base = domain * (Int32(cta_expert.shape[0]) // self.domains)
                    row_base = domain * (Int32(permuted.shape[0]) // self.domains)
                    limit = first_tile * tile + total
                    for c in range(tiles):
                        index = first_tile + c
                        end = (index + 1) * tile
                        live_end = min(limit, end)
                        cta_expert[cta_base + index] = tid % self.local_experts
                        cta_limit[cta_base + index] = live_end
                        for pos in range(live_end, end):
                            permuted[row_base + pos] = Int32(-1)
                if (tid % self.local_experts == self.local_experts - 1) & (rank == 0):
                    active_ctas[tid // self.local_experts] = first_tile + tiles
                    padded[tid // self.local_experts] = (first_tile + tiles) * tile
            cute.arch.sync_threads()
            for j in cutlass.range_constexpr(self.rows_per_warp):
                r = warp + j * self.warps
                if (r < stop) & (lane < 10):
                    e = experts[j]
                    word = r >> 5
                    lower_bits = (Uint32(1) << (r & 31)) - Uint32(1)
                    prefix = Int32(
                        cute.arch.popc(Int32(masks[word * 512 + e] & lower_bits))
                    )
                    if cutlass.const_expr(self.mask_words == 2):
                        if word != 0:
                            prefix += Int32(cute.arch.popc(Int32(masks[e])))
                    dest = offsets[e] + prefix
                    domain = e // self.local_experts
                    expanded[(begin + r) * 10 + lane] = (
                        domain * second_output_row + dest
                    )
                    row_base = domain * (Int32(permuted.shape[0]) // self.domains)
                    permuted[row_base + dest] = begin + r
            # A CTA may exit only after all peers have completed remote loads.
            cute.arch.cluster_wait()


@cache
def _cluster_size(device):
    with torch.cuda.device(device):
        hw = utils.HardwareInfo(device_id=device)
        try:
            capacity = hw.get_max_active_clusters(
                cluster_size=16,
                stream=cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
            )
        except RuntimeError:
            capacity = 0
        return 16 if capacity > 0 else 8


@cache
def _compiled(device, wide, enable_pdl, domains):
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up fused NVFP4 routing before CUDA graph capture")
        if torch.cuda.get_device_capability(device) != (10, 7):
            raise ValueError("Fused NVFP4 cluster routing requires SM107")
        ctas = _cluster_size(device)
        threads = 1024 if wide or ctas == 8 else 512

        def matrix(dtype, width):
            return make_fake_tensor(
                dtype,
                (cute.sym_int(), width),
                stride=(width, 1),
                assumed_align=16 if width % 8 == 0 else dtype.width // 8,
            )

        def vector(dtype):
            return make_fake_tensor(
                dtype, (cute.sym_int(),), stride=(1,), assumed_align=dtype.width // 8
            )

        return cute.compile(
            _ClusterRouter(ctas, threads, enable_pdl, domains),
            matrix(BFloat16, 512),
            matrix(BFloat16, 2560),
            vector(Float32),
            matrix(Uint8, 1280),
            matrix(Uint8, 160),
            matrix(Int32, 10),
            matrix(BFloat16, 10),
            *(vector(Int32) for _ in range(7)),
            Int32(1),
            Int32(0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )


def fused_nvfp4_routing(
    logits, x, global_scale, *, packed, scales, ids, weights, routing, enable_pdl
):
    """Write top-10 IDs, weights, both expert maps and linear NVFP4 into caller-owned storage.

    All tensors must be contiguous on one SM107 device. Input activations and
    logits are BF16. Each token has 2,560 features and 512 expert logits. Each
    cluster represents up to 512 rows. Inputs and outputs must be disjoint.
    """
    _route(
        logits, x, global_scale, packed, scales, ids, weights, routing, enable_pdl, 1, 0
    )


def fused_nvfp4_dual_domain_routing(
    logits,
    x,
    global_scale,
    *,
    packed,
    scales,
    ids,
    weights,
    storage,
    second_output_row,
    enable_pdl,
):
    """Quantize once and generate two domain-local body maps in the routing launch.

    Pass the joined storage from allocate_dual_domain_routing. The global
    inverse map indexes the combined FC2 output; second_output_row is the
    first output row reserved for the second domain, in rows rather than bytes.
    """
    _route(
        logits,
        x,
        global_scale,
        packed,
        scales,
        ids,
        weights,
        storage,
        enable_pdl,
        2,
        second_output_row,
    )


def _route(
    logits,
    x,
    global_scale,
    packed,
    scales,
    ids,
    weights,
    routing,
    enable_pdl,
    domains,
    second_output_row,
):
    rows = x.shape[0]
    if not x.is_cuda or not 33 <= rows <= MAX_ROUTING_ROWS:
        raise ValueError("Expected 33–512 CUDA activation rows")
    if not (
        x.shape == (rows, 2560)
        and logits.shape == (rows, 512)
        and packed.shape == (rows, 1280)
        and scales.shape == (rows, 160)
        and ids.shape == weights.shape == (rows, 10)
    ):
        raise ValueError("Invalid activation, quantization or routing shape")
    if not (
        x.dtype == logits.dtype == weights.dtype == torch.bfloat16
        and packed.dtype == torch.uint8
        and scales.dtype in (torch.uint8, torch.float8_e4m3fn)
        and ids.dtype == torch.int32
        and global_scale.dtype == torch.float32
        and global_scale.numel() == 1
    ):
        raise ValueError("Invalid activation, quantization or routing dtype")
    if weights.data_ptr() != routing.expert_weights.data_ptr():
        raise ValueError("Routing slot must reference the supplied expert weights")

    tile = routing.tile_n
    if not isinstance(tile, int) or not 1 <= tile <= 512:
        raise ValueError("Expected an expert tile width in [1, 512]")
    routes = rows * 10
    nonempty = min(512 // domains, routes)
    tiles = nonempty + (routes - nonempty) // tile
    if (
        domains == 2
        and not tiles * tile <= second_output_row <= (1 << 31) - tiles * tile
    ):
        raise ValueError("second FC2 offset must fit both disjoint row ranges in int32")
    maps = (
        routing.expanded_idx_to_permuted_idx,
        routing.permuted_idx_to_token_idx,
        routing.cta_idx_xy_to_batch_idx,
        routing.cta_idx_xy_to_mn_limit,
        routing.num_non_exiting_ctas,
        routing.total_num_padded_tokens,
        routing.num_tokens_per_expert,
    )
    for tensor, capacity in zip(
        maps,
        (
            routes,
            domains * tiles * tile,
            domains * tiles,
            domains * tiles,
            domains,
            domains,
            512,
        ),
    ):
        if tensor.dtype != torch.int32 or tensor.ndim != 1 or tensor.numel() < capacity:
            raise ValueError(
                "Undersized or incompatible FlashInfer expert routing slot"
            )
    tensors = (
        logits,
        x,
        global_scale.reshape(1),
        packed,
        scales.view(torch.uint8),
        ids,
        weights,
        *maps,
    )
    if not all(t.device == x.device and t.is_contiguous() for t in tensors):
        raise ValueError(
            "Expected contiguous inputs and outputs on the activation device"
        )
    if any(t.data_ptr() % 16 for t in (x, logits, packed, scales)):
        raise ValueError(
            "Activation, logits and packed outputs must be 16-byte aligned"
        )
    _compiled(x.device.index, rows > 256, enable_pdl, domains)(
        *tensors, tile, second_output_row
    )
