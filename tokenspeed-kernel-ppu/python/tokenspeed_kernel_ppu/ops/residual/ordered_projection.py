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

"""Striped PPU BF16 projection with ordered FP32 reduction."""

from collections.abc import Callable
from functools import cache

import torch
from tokenspeed_kernel_ppu._triton import tl, triton
from tokenspeed_kernel_ppu.ops.residual import load_fused_hc
from tokenspeed_kernel_ppu.thirdparty import sail


@triton.jit(do_not_specialize=["rows"])
def _striped_bf16_mm(
    x,
    weight,
    partial,
    rows,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    SPLITS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    STRIPE_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    split = tl.program_id(2)
    acc = tl.full((BM, BN), 0, tl.float32)
    tiles_per_stripe: tl.constexpr = STRIPE_K // BK
    for step in range(tl.cdiv(K, STRIPE_K * SPLITS) * tiles_per_stripe):
        stripe = step // tiles_per_stripe * SPLITS + split
        offset = stripe * STRIPE_K + step % tiles_per_stripe * BK
        inner = offset + tl.arange(0, BK)
        mask_a = row[:, None] < rows
        mask_b = col[None, :] < WIDTH
        if K % (STRIPE_K * SPLITS) != 0:
            mask_a = mask_a & (inner[None, :] < K)
            mask_b = mask_b & (inner[:, None] < K)
        a = tl.load(x + row[:, None] * K + inner[None, :], mask=mask_a, other=0)
        b = tl.load(
            weight + col[None, :].to(tl.int64) * K + inner[:, None],
            mask=mask_b,
            cache_modifier=".cg" if STRIPE_K > BK else "",
            other=0,
        )
        acc = tl.dot(a, b, acc)
    index = (split.to(tl.int64) * rows + row[:, None]) * WIDTH + col[None, :]
    tl.store(partial + index, acc, mask=(row[:, None] < rows) & (col[None, :] < WIDTH))


@triton.jit(do_not_specialize=["rows"])
def _ordered_hc_epilogue(
    partial,
    activated,
    inject,
    rows,
    scale,
    WIDTH: tl.constexpr,
    LOWRANK: tl.constexpr,
    HC: tl.constexpr,
    HAS_INJECT: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = row * WIDTH + col
    stride = rows.to(tl.int64) * WIDTH
    total = tl.full((BLOCK,), 0, tl.float32)
    # The vendor sums the stripes in order, then rounds once to BF16.
    for split in tl.static_range(SPLITS):
        total += tl.load(partial + split * stride + offset, mask=col < WIDTH, other=0)
    value = total.to(tl.bfloat16).to(tl.float32) * scale
    tl.store(
        activated + row * LOWRANK + col, value * tl.sigmoid(value), mask=col < LOWRANK
    )
    if HAS_INJECT:
        branch = col - LOWRANK
        tl.store(inject + row * HC + branch, value, mask=(branch >= 0) & (branch < HC))


def ordered_projection(
    normalized: torch.Tensor,
    weight: torch.Tensor,
    lowrank: int,
    hc_count: int,
    projection_rows: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Project small BF16 rows using the PPU vendor's ordered K stripes.

    ``normalized`` is [rows, K], ``weight`` is [padded output, K]. The caller
    selects a layout whose vendor GEMM uses this stripe schedule. Returns
    scaled SiLU mix activations and optional injection logits in BF16.
    """
    rows, k = normalized.shape
    # Match the reference GEMM's FP32 accumulation order before BF16 rounding.
    if projection_rows == lowrank and k == 8192 and rows in (32, 64):
        # Without injection the 32-row reference has eight output tiles,
        # and partitions K nine ways. At 64 rows both layouts use four.
        bm, bn, bk, stripe_k, stages = 32, 32, 128 if rows == 32 else 64, 256, 4
        splits = 9 if rows == 32 else 4
    elif rows <= 24:
        bm, bn, bk, stripe_k, stages = 16, 64, 32, 32, 2
        splits = triton.cdiv(k, 6 * stripe_k)
    else:
        # Each split consumes two consecutive K tiles before the next stripe.
        bm, bn, bk, stripe_k, stages = 32, 32, 128, 256, 4
        splits = 8 if rows <= 32 else 4
    partial = normalized.new_empty((splits, rows, projection_rows), dtype=torch.float32)
    activated = normalized.new_empty((rows, lowrank))
    inject = (
        normalized.new_empty((rows, hc_count)) if projection_rows > lowrank else None
    )
    _striped_bf16_mm[(triton.cdiv(rows, bm), triton.cdiv(projection_rows, bn), splits)](
        normalized,
        weight,
        partial,
        rows,
        k,
        projection_rows,
        splits,
        bm,
        bn,
        bk,
        stripe_k,
        num_warps=4,
        num_stages=stages,
    )
    # Give each lane of this four-warp CTA a column in the ordered reduction.
    block = 128
    _ordered_hc_epilogue[(rows, triton.cdiv(projection_rows, block))](
        partial,
        activated,
        inject if inject is not None else activated,
        rows,
        scale,
        projection_rows,
        lowrank,
        hc_count,
        inject is not None,
        splits,
        block,
        num_warps=4,
    )
    return activated, inject


@cache
def _hc_mono_workspaces(device: int, inject: bool) -> dict[int, int]:
    """Cache native row-to-size decisions, never the per-capture scratch."""
    return dict(load_fused_hc().hc_mono_workspaces(device, inject))


def _projection_schedule(
    device: int, rows: int, layout: tuple[int, int, int], has_inject: bool
) -> tuple[int, bool, tuple[int, ...]]:
    """Return cooperative scratch size, ordered eligibility and warmup row counts."""
    # Only the 8192-wide cooperative grid reads the injection padding rows.
    if layout in ((2048, 256, 264), (2048, 256, 256)):
        size = _hc_mono_workspaces(device, has_inject).get(rows, 0)
        if has_inject:
            return size, 2 <= rows <= 24 or 28 <= rows <= 64, (4, 28, 33)
        return size, rows in (32, 64), (32, 64)
    if layout in ((2560, 320, 320), (2560, 320, 328)):
        return 0, 2 <= rows <= 16, (4,)
    return 0, False, ()


@triton.jit
def _projection_epilogue_kernel(
    projected_ptr,
    activated_ptr,
    inject_ptr,
    projected_row_stride,
    activated_row_stride,
    inject_row_stride,
    projection_scale,
    LOWRANK: tl.constexpr,
    HC_COUNT: tl.constexpr,
    HAS_INJECT: tl.constexpr,
    BLOCK: tl.constexpr,
    COMPACT_INJECT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    down_mask = offsets < LOWRANK
    value = tl.load(
        projected_ptr + row * projected_row_stride + offsets,
        mask=down_mask,
        other=0.0,
    ).to(tl.float32)
    value *= projection_scale
    activated = value * tl.sigmoid(value)
    tl.store(
        activated_ptr + row * activated_row_stride + offsets,
        activated,
        mask=down_mask,
    )
    if HAS_INJECT:
        # The PPU packed projection has only four injection columns per row.
        cols = tl.arange(0, HC_COUNT) if COMPACT_INJECT else offsets
        inject_mask = cols < HC_COUNT
        inject = tl.load(
            projected_ptr + row * projected_row_stride + LOWRANK + cols,
            mask=inject_mask,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            inject_ptr + row * inject_row_stride + cols,
            inject * projection_scale,
            mask=inject_mask,
        )


def projection_epilogue(
    projected: torch.Tensor,
    lowrank: int,
    hc_count: int,
    projection_scale: float,
    *,
    warming_up: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Scale projected rows and apply SiLU to their low-rank columns."""
    rows = projected.shape[0]
    has_inject = projected.shape[1] != lowrank
    activated = projected.new_empty((rows, lowrank))
    inject = projected.new_empty((rows, hc_count)) if has_inject else None
    compact = (
        has_inject
        and lowrank == 256
        and hc_count == 4
        and projected.dtype == torch.bfloat16
    )
    args = (
        projected,
        activated,
        activated if inject is None else inject,
        projected.stride(0),
        activated.stride(0),
        0 if inject is None else inject.stride(0),
        projection_scale,
        lowrank,
        hc_count,
        has_inject,
        triton.next_power_of_2(max(lowrank, hc_count)),
        compact,
    )
    if compact and warming_up:
        for warps in (1, 4):
            compiled = _projection_epilogue_kernel.warmup(
                *args, grid=(1,), num_warps=warps
            )
            if compiled is not None:
                compiled._init_handles()
    _projection_epilogue_kernel[(rows,)](
        *args, num_warps=1 if compact and rows >= 1024 else 4
    )
    return activated, inject


def down_projection(
    normalized: torch.Tensor, weight: torch.Tensor, *, workspace_region: Callable
) -> torch.Tensor:
    # Split-K can change BF16 rounding. Use DeepGEMM only for packed
    # projections where the reference linear layer reduces K in order.
    if (
        normalized.shape[0] >= 4096
        and weight.shape in ((264, 8192), (328, 10240))
        and weight.data_ptr() % 16 == 0
        and sail.available()
    ):
        return sail.bf16_mm(normalized, weight, workspace_region=workspace_region)
    return torch.nn.functional.linear(normalized, weight)


def gated_residual_mix(
    normalized: torch.Tensor,
    projection_weight: torch.Tensor,
    up_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    projection_rows: int,
    projection_scale: float,
    weights_independent: bool,
    packed_up_weight: torch.Tensor | None = None,
    *,
    is_warming_up: Callable[[], bool],
    workspace_region: Callable,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Mix four BF16 branches and return the mixed rows and optional inject logits.

    The cooperative and ordered kernels use the packed projection layout.
    Other shapes use a packed or linear projection and a separate epilogue.
    """
    # Only PDL producers and packed GEMMs use these optional hints.
    del weights_independent, packed_up_weight
    warming_up = is_warming_up()
    native = load_fused_hc()
    rows = normalized.shape[0]
    with torch.cuda.device(normalized.device):
        has_inject = projection_rows > lowrank
        layout = (hidden_size, lowrank, projection_weight.shape[0])
        size, ordered_shape, warm_rows = _projection_schedule(
            normalized.get_device(), rows, layout, has_inject
        )
        down_aligned = (normalized.data_ptr() | projection_weight.data_ptr()) % 16 == 0
        if warming_up and warm_rows and down_aligned:
            sample = normalized
            if rows < warm_rows[-1]:
                sample = normalized.new_zeros((warm_rows[-1], normalized.shape[1]))
            for count in warm_rows:
                # The cooperative path may return without calling the Triton
                # fallback even when the startup batch matches this count.
                ordered_projection(
                    sample[:count],
                    projection_weight,
                    lowrank,
                    hc_count,
                    projection_rows,
                    projection_scale,
                )
            if ordered_shape:
                # A small startup batch can also miss the vendor epilogue.
                projected = normalized.new_zeros((1, projection_weight.shape[0]))
                projection_epilogue(
                    projected[:, :projection_rows],
                    lowrank,
                    hc_count,
                    projection_scale,
                    warming_up=warming_up,
                )
        up_aligned = up_weight.data_ptr() % 16 == 0
        if size and down_aligned and up_aligned:
            # Each capture owns its scratch. No cross-replay counters or resets.
            workspace = normalized.new_empty((size,), dtype=torch.float32)
            mixed = normalized.new_empty((rows, hidden_size))
            inject = normalized.new_empty((rows, hc_count)) if has_inject else None
            native.hc_mono(
                normalized,
                projection_weight,
                up_weight,
                workspace,
                mixed,
                inject if inject is not None else mixed,
                projection_scale,
            )
            return mixed, inject
        if ordered_shape and down_aligned:
            activated, inject = ordered_projection(
                normalized,
                projection_weight,
                lowrank,
                hc_count,
                projection_rows,
                projection_scale,
            )
        else:
            projected = down_projection(
                normalized, projection_weight, workspace_region=workspace_region
            )
            activated, inject = projection_epilogue(
                projected[:, :projection_rows],
                lowrank,
                hc_count,
                projection_scale,
                warming_up=warming_up,
            )
        mixed = normalized.new_empty((rows, hidden_size))
        # These multirow up GEMMs accumulate K tiles in the same order as the fused kernel.
        # Other layouts can select split-K, and a one-row input selects GEMV.
        if (
            rows > 1
            and (hidden_size, lowrank) in ((2048, 256), (2560, 320))
            and up_aligned
        ):
            native.fused_hc_up(activated, normalized, up_weight, mixed)
        else:
            gates = torch.nn.functional.linear(activated, up_weight)
            native.hc_mix_gates(gates, normalized, mixed)
    return mixed, inject
