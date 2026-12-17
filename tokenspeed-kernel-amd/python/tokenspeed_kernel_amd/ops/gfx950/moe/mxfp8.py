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

"""Grouped MXFP8 expert projections with generalized SwiGLU on gfx950.

Weights and activations use row-major E4M3 codes and per-32 UE8M0 scales.
Routing reuses the device-side aligner; no CPU reads or third-party kernels
are needed. Callers supply quantized inputs and own intermediate lifetimes.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton


def _launch_metadata(grid, kernel, args):
    return {"name": kernel.name}


@gluon.jit(launch_metadata=_launch_metadata, do_not_specialize=("tokens",))
def gluon_mxfp8_precomputed_moe_apply_gfx950(
    X,
    XS,
    W,
    WS,
    Sorted,
    Experts,
    Valid,
    Out,
    tokens,
    K: gl.constexpr,
    N: gl.constexpr,
    TOP_K: gl.constexpr,
    GATE_UP: gl.constexpr,
    ALPHA: gl.constexpr,
    BETA: gl.constexpr,
    LIMIT: gl.constexpr,
    BM: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
):
    tile = gl.program_id(0)
    if tile * BM >= gl.load(Valid):
        return
    expert = gl.load(Experts + tile).to(gl.int64)
    if expert < 0:
        return
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128] if BM == 16 else [32, 32, 64],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    a_dot: gl.constexpr = gl.DotOperandLayout(0, mfma, 16)
    b_dot: gl.constexpr = gl.DotOperandLayout(1, mfma, 16)
    a_scale: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(a_dot, [BM, BK // 32])
    b_scale: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(b_dot, [BN, BK // 32])
    load: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [4, 1], [1, 0])
    rows = tile * BM + gl.arange(0, BM, gl.SliceLayout(1, load))
    packed = gl.load(Sorted + rows)
    token = packed & 0xFFFFFF
    slot = (packed.to(gl.uint32) >> 24).to(gl.int32)
    valid = (token < tokens) & (slot < TOP_K)
    route = token.to(gl.int64) * TOP_K + slot
    input_row = token.to(gl.int64) if GATE_UP else route
    cols = gl.program_id(1) * BN + gl.arange(0, BN, gl.SliceLayout(1, load))
    ks = gl.arange(0, BK, gl.SliceLayout(0, load))
    groups = gl.arange(0, BK // 32, gl.SliceLayout(0, load))
    weight_rows: gl.constexpr = N * (2 if GATE_UP else 1)
    # Widen the expert/route offsets before multiplying by model dimensions.
    # A full expert bank can exceed 2 GiB even at a small live batch size.
    w_base = W + expert * weight_rows * K
    ws_base = WS + expert * weight_rows * (K // 32)
    acc = gl.zeros((BM, BN), gl.float32, mfma)
    if GATE_UP:
        up_acc = gl.zeros((BM, BN), gl.float32, mfma)
    for k in range(gl.cdiv(K, BK)):
        col_k = k * BK + ks
        group_k = k * (BK // 32) + groups
        a = gl.load(
            X + input_row[:, None] * K + col_k[None, :],
            valid[:, None] & (col_k < K)[None, :],
            other=0,
        )
        sa = gl.load(
            XS + input_row[:, None] * (K // 32) + group_k[None, :],
            valid[:, None] & (group_k < K // 32)[None, :],
            other=127,
        )
        b = gl.load(
            w_base + cols[:, None] * K + col_k[None, :],
            (cols < N)[:, None] & (col_k < K)[None, :],
            other=0,
        )
        sb = gl.load(
            ws_base + cols[:, None] * (K // 32) + group_k[None, :],
            (cols < N)[:, None] & (group_k < K // 32)[None, :],
            other=127,
        )
        a = gl.convert_layout(a, a_dot).to(gl.float8e4nv, bitcast=True)
        sa = gl.convert_layout(sa, a_scale)
        b = gl.convert_layout(b.T, b_dot).to(gl.float8e4nv, bitcast=True)
        sb = gl.convert_layout(sb, b_scale)
        acc = gl.amd.cdna4.mfma_scaled(a, sa, "e4m3", b, sb, "e4m3", acc)
        if GATE_UP:
            up = gl.load(
                w_base + (cols + N)[:, None] * K + col_k[None, :],
                (cols < N)[:, None] & (col_k < K)[None, :],
                other=0,
            )
            su = gl.load(
                ws_base + (cols + N)[:, None] * (K // 32) + group_k[None, :],
                (cols < N)[:, None] & (group_k < K // 32)[None, :],
                other=127,
            )
            up = gl.convert_layout(up.T, b_dot).to(gl.float8e4nv, bitcast=True)
            su = gl.convert_layout(su, b_scale)
            up_acc = gl.amd.cdna4.mfma_scaled(a, sa, "e4m3", up, su, "e4m3", up_acc)
    if GATE_UP:
        if LIMIT > 0:
            acc = gl.minimum(acc, LIMIT)
            up_acc = gl.minimum(gl.maximum(up_acc, -LIMIT), LIMIT)
        acc = (acc / (1.0 + gl.exp(-ALPHA * acc))) * (up_acc + BETA)
    out = gl.convert_layout(acc, load)
    out_cols = gl.program_id(1) * BN + gl.arange(0, BN, gl.SliceLayout(0, load))
    gl.store(
        Out + route[:, None] * N + out_cols[None, :],
        out,
        valid[:, None] & (out_cols < N)[None, :],
    )


@gluon.jit(launch_metadata=_launch_metadata, do_not_specialize=("tokens",))
def gluon_mxfp8_precomputed_moe_apply_combine_gfx950(
    Routes,
    Ids,
    Weights,
    Out,
    tokens,
    HIDDEN: gl.constexpr,
    TOP_K: gl.constexpr,
    EXPERTS: gl.constexpr,
    BLOCK: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    row = gl.program_id(0).to(gl.int64)
    col = gl.program_id(1) * BLOCK + gl.arange(0, BLOCK, layout)
    acc = gl.zeros((BLOCK,), gl.float32, layout)
    for slot in range(TOP_K):
        route = row * TOP_K + slot
        expert = gl.load(Ids + route)
        valid = (expert >= 0) & (expert < EXPERTS)
        weight = gl.load(Weights + route, valid, other=0)
        values = gl.load(Routes + route * HIDDEN + col, valid & (col < HIDDEN), other=0)
        # Fixed slot order and FP32 accumulation; no BF16 atomics.
        acc = acc + values * weight
    gl.store(Out + row * HIDDEN + col, acc, col < HIDDEN)


def launch_gluon_mxfp8_precomputed_moe_apply_gfx950(
    codes: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    weight_scales: torch.Tensor,
    sorted_ids: torch.Tensor,
    sorted_experts: torch.Tensor,
    num_valid: torch.Tensor,
    *,
    tokens: int,
    top_k: int,
    gate_up: bool,
    alpha: float,
    beta: float,
    limit: float,
    block_m: int,
    block_n: int,
    block_k: int,
) -> torch.Tensor:
    """Project sorted routes, applying generalized SwiGLU for the gate/up leg.

    Codes/scales have shape ``[rows,K]`` / ``[rows,K/32]``; expert weights
    ``[E,2I,H]`` for gate/up or ``[E,H,I]`` for down. Sorted rows encode the
    aligner's ``(slot << 24) | token`` and retain canonical token/slot output
    order. Gate/up returns BF16 ``[tokens*top_k,I]``; down returns FP32 routes.
    Counts remain on-device. The caller handles zero-token batches.
    """
    if block_m not in (16, 32):
        raise ValueError("MXFP8 expert row tiles must be 16 or 32")
    if block_n not in (64, 128, 256) or block_k not in (128, 256, 512):
        raise ValueError("Unsupported MXFP8 projection tile")
    n = weights.shape[1] // 2 if gate_up else weights.shape[1]
    # Invalid routes are absent from the sorted plan. Initialize their activation
    # rows because the common quantizer processes the whole intermediate tensor.
    allocate = torch.zeros if gate_up else torch.empty
    out = allocate(
        (tokens * top_k, n),
        device=codes.device,
        dtype=torch.bfloat16 if gate_up else torch.float32,
    )
    # Scaled MFMA interprets E4M3 bytes directly. Byte loads also give masked
    # tails an exact zero without an unsupported integer-to-FP8 cast.
    gluon_mxfp8_precomputed_moe_apply_gfx950[
        (triton.cdiv(sorted_ids.numel(), block_m), triton.cdiv(n, block_n))
    ](
        codes.view(torch.uint8),
        scales.view(torch.uint8),
        weights.view(torch.uint8),
        weight_scales.view(torch.uint8),
        sorted_ids,
        sorted_experts,
        num_valid,
        out,
        tokens,
        K=codes.shape[1],
        N=n,
        TOP_K=top_k,
        GATE_UP=gate_up,
        ALPHA=alpha,
        BETA=beta,
        LIMIT=limit,
        BM=block_m,
        BN=block_n,
        BK=block_k,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
    )
    return out


def launch_gluon_mxfp8_precomputed_moe_apply_combine_gfx950(
    routes: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    experts: int,
) -> torch.Tensor:
    """Sum FP32 expert routes in slot order and round the final result to BF16.

    Invalid IDs contribute zero without reading uninitialized route storage.
    ``routes`` is ``[tokens*top_k,hidden]``; IDs/weights are ``[tokens,top_k]``.
    """
    tokens, top_k = ids.shape
    hidden = routes.shape[1]
    output = torch.empty((tokens, hidden), device=routes.device, dtype=torch.bfloat16)
    gluon_mxfp8_precomputed_moe_apply_combine_gfx950[
        (tokens, triton.cdiv(hidden, 256))
    ](
        routes,
        ids,
        weights,
        output,
        tokens,
        HIDDEN=hidden,
        TOP_K=top_k,
        EXPERTS=experts,
        BLOCK=256,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output
