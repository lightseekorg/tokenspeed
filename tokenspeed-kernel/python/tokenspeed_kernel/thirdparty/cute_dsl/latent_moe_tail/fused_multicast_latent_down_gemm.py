# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Static-M SIMT skinny GEMM whose epilogue multicasts a latent column shard.

The mirror of :mod:`fused_add_multicast_skinny_gemm`: that kernel takes the
rank's latent shard up to hidden width; this one takes full-width hidden down
to the rank's latent columns, and publishes them straight into every peer's
latent mailbox. The broadcast costs the bytes the GEMM was writing anyway, so
sharding the down-projection's weight 16 ways stops costing an allgather.
There is no shared-expert addend on this side.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int64, const_expr
from cutlass.cute.runtime import from_dlpack
from tokenspeed_kernel.thirdparty.cute_dsl.latent_moe_tail.primitives import (
    CUDAGraphCompatibleWrapper,
    bf16x2_to_u32,
    bf16x4_to_packed_u32x2,
    bf16x8_to_packed_u32x4,
    pdl_enabled,
    sanitize_negative_zero,
    sanitize_negative_zero_u32,
    sanitize_negative_zero_u32x2,
    store_global_u32,
    store_global_u32x2,
    store_global_u32x4,
)


@dataclass(frozen=True)
class DownConfig:
    block_size: int
    outputs_per_block: int
    k_unroll: int
    vector_width: int
    prefetch_b_before_pdl: bool


def config_for_m(num_rows: int, shard_dim: int) -> DownConfig:
    if shard_dim == 448:
        if num_rows >= 6:
            return DownConfig(
                block_size=224,
                outputs_per_block=2,
                k_unroll=1,
                vector_width=8,
                prefetch_b_before_pdl=True,
            )
        outputs_per_block = 2 if num_rows <= 3 else 4
        return DownConfig(
            block_size=448,
            outputs_per_block=outputs_per_block,
            k_unroll=1,
            vector_width=8,
            prefetch_b_before_pdl=True,
        )
    if num_rows == 1:
        return DownConfig(
            block_size=224,
            outputs_per_block=8,
            k_unroll=1,
            vector_width=8,
            prefetch_b_before_pdl=True,
        )
    return DownConfig(
        block_size=224,
        outputs_per_block=4,
        k_unroll=2,
        vector_width=8,
        prefetch_b_before_pdl=True,
    )


def _as_cute(tensor: torch.Tensor):
    return from_dlpack(
        CUDAGraphCompatibleWrapper(tensor.detach()),
        assumed_align=16,
    )


class FusedMulticastLatentDownGemm:
    """SIMT GEMM writing its shard of the latent through the multicast VA."""

    def __init__(
        self,
        *,
        num_rows: int,
        out_row_dim: int,
        config: DownConfig,
    ) -> None:
        # Bind in host Python; the JIT resolves names from self, not module globals.
        self.use_pdl = pdl_enabled()
        if config.block_size % 32:
            raise ValueError("skinny block_size must be a multiple of 32")
        self.num_rows = num_rows
        self.out_row_dim = out_row_dim
        self.block_size = config.block_size
        self.outputs_per_block = config.outputs_per_block
        self.k_unroll = config.k_unroll
        self.vector_width = config.vector_width
        self.prefetch_b_before_pdl = config.prefetch_b_before_pdl
        self.num_warps = config.block_size // 32

    @cute.jit
    def __call__(
        self,
        gA: cute.Tensor,
        gB: cute.Tensor,
        output_multicast_ptr: Int64,
        stream: cuda.CUstream,
    ) -> None:
        n = cute.size(gB, mode=[0])
        k = cute.size(gA, mode=[1])
        copy_a = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=self.vector_width * BFloat16.width,
            load_cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS,
        )
        copy_b = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=self.vector_width * BFloat16.width,
            load_cache_mode=cute.nvgpu.LoadCacheMode.STREAMING,
        )
        self.kernel(
            gA,
            gB,
            output_multicast_ptr,
            k,
            copy_a,
            copy_b,
        ).launch(
            grid=[cute.ceil_div(n, self.outputs_per_block), 1, 1],
            block=[self.block_size, 1, 1],
            smem=(self.num_rows * self.outputs_per_block * self.num_warps * 4),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        gA: cute.Tensor,
        gB: cute.Tensor,
        output_multicast_ptr: Int64,
        k_extent: cutlass.Int32,
        copy_a: cute.CopyAtom,
        copy_b: cute.CopyAtom,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        block_idx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.warp_idx()

        outputs_per_block: cutlass.Constexpr = self.outputs_per_block
        vector_width: cutlass.Constexpr = self.vector_width
        block_size: cutlass.Constexpr = self.block_size
        num_warps: cutlass.Constexpr = self.num_warps
        num_rows: cutlass.Constexpr = self.num_rows

        acc = cute.make_rmem_tensor(
            cute.make_layout(
                (num_rows, outputs_per_block),
                stride=(outputs_per_block, 1),
            ),
            Float32,
        )
        acc.fill(0.0)

        n_base = block_idx * outputs_per_block
        k_tile_size: cutlass.Constexpr = block_size * vector_width
        num_k_tiles = k_extent // k_tile_size
        gA_vec = cute.logical_divide(gA, (None, vector_width))
        gB_vec = cute.logical_divide(gB, (None, vector_width))
        tA_all = cute.logical_divide(gA_vec, (None, (None, block_size)))
        tB_all = cute.logical_divide(gB_vec, (None, (None, block_size)))
        tA = tA_all[None, (None, (tidx, None))]

        a_regs = cute.make_rmem_tensor(
            cute.make_layout(
                (num_rows, vector_width),
                stride=(vector_width, 1),
            ),
            BFloat16,
        )
        b_regs = cute.make_rmem_tensor(
            cute.make_layout(
                (outputs_per_block, vector_width),
                stride=(vector_width, 1),
            ),
            BFloat16,
        )

        if const_expr(self.prefetch_b_before_pdl):
            for ni in cutlass.range_constexpr(outputs_per_block):
                tB = tB_all[n_base + ni, (None, (tidx, None))]
                cute.copy(copy_b, tB[None, 0], b_regs[ni, None])

        cute.arch.griddepcontrol_wait()

        for mi in cutlass.range_constexpr(num_rows):
            cute.copy(copy_a, tA[mi, None, 0], a_regs[mi, None])
        if const_expr(not self.prefetch_b_before_pdl):
            for ni in cutlass.range_constexpr(outputs_per_block):
                tB = tB_all[n_base + ni, (None, (tidx, None))]
                cute.copy(copy_b, tB[None, 0], b_regs[ni, None])
        for vi in cutlass.range_constexpr(vector_width):
            for mi in cutlass.range_constexpr(num_rows):
                for ni in cutlass.range_constexpr(outputs_per_block):
                    acc[mi, ni] = acc[mi, ni] + a_regs[mi, vi].to(Float32) * b_regs[
                        ni, vi
                    ].to(Float32)

        for k_tile in cutlass.range(1, num_k_tiles, unroll=self.k_unroll):
            for mi in cutlass.range_constexpr(num_rows):
                cute.copy(
                    copy_a,
                    tA[mi, None, k_tile],
                    a_regs[mi, None],
                )
            for ni in cutlass.range_constexpr(outputs_per_block):
                tB = tB_all[n_base + ni, (None, (tidx, None))]
                cute.copy(copy_b, tB[None, k_tile], b_regs[ni, None])
            for vi in cutlass.range_constexpr(vector_width):
                for mi in cutlass.range_constexpr(num_rows):
                    for ni in cutlass.range_constexpr(outputs_per_block):
                        acc[mi, ni] = acc[mi, ni] + a_regs[mi, vi].to(Float32) * b_regs[
                            ni, vi
                        ].to(Float32)

        for mi in cutlass.range_constexpr(num_rows):
            for ni in cutlass.range_constexpr(outputs_per_block):
                acc[mi, ni] = cute.arch.warp_reduction_sum(acc[mi, ni])

        smem_layout = cute.make_layout(
            (num_rows, outputs_per_block, num_warps),
            stride=(outputs_per_block * num_warps, num_warps, 1),
        )
        smem = cutlass.utils.SmemAllocator()
        partials = smem.allocate_tensor(
            Float32,
            smem_layout,
            byte_alignment=16,
        )
        with cute.arch.elect_one():
            for mi in cutlass.range_constexpr(num_rows):
                for ni in cutlass.range_constexpr(outputs_per_block):
                    partials[mi, ni, warp_idx] = acc[mi, ni]

        cute.arch.sync_threads()
        if tidx == 0:
            fused = cute.make_rmem_tensor(
                cute.make_layout((outputs_per_block,)),
                BFloat16,
            )
            for mi in cutlass.range_constexpr(num_rows):
                for ni in cutlass.range_constexpr(outputs_per_block):
                    total = (
                        partials[mi, ni, None]
                        .load()
                        .reduce(
                            cute.ReductionOp.ADD,
                            init_val=Float32(0.0),
                            reduction_profile=0,
                        )
                    )
                    # Keep the accumulator in FP32 through the add so the epilogue rounds once.
                    fused[ni] = Float32(total).to(BFloat16)
                output_offset = Int64((mi * self.out_row_dim + n_base) * 2)
                if const_expr(outputs_per_block == 2):
                    packed = sanitize_negative_zero_u32(bf16x2_to_u32(fused.load()))
                    store_global_u32(
                        output_multicast_ptr + output_offset,
                        packed,
                    )
                elif const_expr(outputs_per_block == 4):
                    packed = sanitize_negative_zero_u32x2(
                        bf16x4_to_packed_u32x2(fused.load())
                    )
                    store_global_u32x2(
                        output_multicast_ptr + output_offset,
                        packed,
                    )
                else:
                    packed = sanitize_negative_zero(
                        bf16x8_to_packed_u32x4(fused.load())
                    )
                    store_global_u32x4(
                        output_multicast_ptr + output_offset,
                        packed,
                    )

        cute.arch.griddepcontrol_launch_dependents()


_COMPILED: dict[tuple[object, ...], object] = {}


def compile_kernel(
    *,
    num_rows: int,
    in_dim: int,
    out_row_dim: int,
    shard_dim: int,
    config: DownConfig,
):
    """Compile one static-M down-projection: [M, in_dim] x [in_dim, shard_dim].

    ``out_row_dim`` is the full latent width the mailbox rows carry; the
    caller folds its rank's column base into the multicast pointer, so the
    kernel only offsets by row.
    """
    key = (
        torch.accelerator.current_device_index(),
        num_rows,
        in_dim,
        out_row_dim,
        shard_dim,
        config,
    )
    if key in _COMPILED:
        return _COMPILED[key]

    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    if shard_dim % config.outputs_per_block:
        raise ValueError("shard_dim must be divisible by outputs_per_block")
    if in_dim % (config.block_size * config.vector_width):
        raise ValueError("in_dim must be divisible by block_size * vector_width")
    a = make_fake_tensor(
        BFloat16,
        (num_rows, in_dim),
        stride=(in_dim, 1),
        assumed_align=16,
    )
    b = make_fake_tensor(
        BFloat16,
        (shard_dim, in_dim),
        stride=(in_dim, 1),
        assumed_align=16,
    )
    compiled = cute.compile(
        FusedMulticastLatentDownGemm(
            num_rows=num_rows,
            out_row_dim=out_row_dim,
            config=config,
        ),
        a,
        b,
        Int64(0),
        make_fake_stream(),
        options="--ptxas-options -maxrregcount=128",
    )
    _COMPILED[key] = compiled
    return compiled


class FusedMulticastLatentDownGemmKernel:
    """Buffer-free compiled launcher for one static M.

    Pass the mailbox's raw multicast pointer; ``__call__`` folds this rank's
    column base into it, so every peer receives this rank's shard at the right
    columns and the Lamport sentinels around it stay for the other ranks.

    The caller owns the Lamport contract: the mailbox must hold sentinels in
    this rank's columns before every call, and same-slot rounds must be spaced
    by a rank rendezvous. ``LamportCopy`` releases its PDL dependents before
    re-arming, so an unspaced peer can overwrite fresh data with sentinels and
    hang the round -- see the pool rotation in ``ops/moe/_cute_dsl/latent_tail.py``.
    """

    def __init__(
        self,
        *,
        rank: int,
        tp_size: int,
        in_dim: int,
        latent_dim: int,
        num_rows: int,
    ) -> None:
        if not 1 <= num_rows <= 8:
            raise ValueError("down-shard backend requires static M in [1, 8]")
        if latent_dim % tp_size:
            raise ValueError("latent_dim must be divisible by TP size")
        self.rank = rank
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.shard_dim = latent_dim // tp_size
        self.num_rows = num_rows
        self._gemm = compile_kernel(
            num_rows=num_rows,
            in_dim=in_dim,
            out_row_dim=latent_dim,
            shard_dim=self.shard_dim,
            config=config_for_m(num_rows, self.shard_dim),
        )

    def __call__(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        mailbox: torch.Tensor,
        mailbox_multicast_ptr: int,
    ) -> torch.Tensor:
        device = mailbox.device
        expected = (
            (hidden, (self.num_rows, self.in_dim), "hidden"),
            (weight, (self.shard_dim, self.in_dim), "weight"),
            (mailbox, (1, mailbox.shape[1], self.latent_dim), "mailbox"),
        )
        for tensor, shape, name in expected:
            if (
                tensor.shape != shape
                or tensor.dtype != torch.bfloat16
                or tensor.device != device
            ):
                raise ValueError(f"{name} must be CUDA bf16 {list(shape)}")
        if not hidden.is_contiguous() or not weight.is_contiguous():
            raise ValueError("hidden and weight must be contiguous")
        # A short mailbox is an out-of-bounds multicast store into every peer.
        if mailbox.shape[1] < self.num_rows:
            raise ValueError(
                f"mailbox capacity {mailbox.shape[1]} is smaller than the "
                f"compiled M {self.num_rows}: the kernel writes rows "
                f"0..{self.num_rows - 1} at a row stride of the latent dim "
                f"through the raw pointer"
            )
        if not mailbox.is_contiguous():
            raise ValueError("mailbox must be contiguous")
        column_base = self.rank * self.shard_dim * 2  # bytes into each row
        with torch.accelerator.device_index(device.index):
            self._gemm(
                _as_cute(hidden),
                _as_cute(weight),
                Int64(mailbox_multicast_ptr + column_base),
                cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
            )
        return mailbox
