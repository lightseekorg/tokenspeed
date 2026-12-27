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

"""Split-K router and routed-latent projection for Kimi K3's row-sharded prefill.

The row-sharded prefill (``moe_row_sharded_inputs`` in the Iris K3 state)
projects the router and routed-latent rows of the packed ``[router; latent;
shared gate; shared up]`` weight for only its own eighth of the tokens: 1024
rows of an 8192-token chunk make 4 x 18 output tiles of 256 x 256, a quarter of
the CUs, each running the whole 7168-wide reduction. This splits that
reduction into as many K parts as keep every part's workgroup in the first
round over the CUs. Each part reuses the large-M dense16 MFMA/LDS tile
(``largem_mfma_lds_tile``) and writes an FP32 partial tile; a second kernel
adds the parts in split order (deterministic), stores the FP32 router logits,
and rounds the routed latent to BF16 and quantizes it to MXFP4 straight into
the caller's buffers, which is the form the Iris gather moves.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.largem import (
    LARGEM_BLOCK_K,
    LARGEM_BLOCK_M,
    LARGEM_BLOCK_N,
    LARGEM_NUM_WARPS,
    LARGEM_NUM_XCDS,
    LARGEM_WARPS_M,
    LARGEM_WARPS_N,
    largem_mfma_lds_tile,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.fp16.latent_input_largem import (
    launch_gluon_latent_input_largem_routed_gfx950,
    validate_k3_latent_input_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.quantize_gluon import (
    _mxfp4_quantize_tile_in_layout,
    _mxfp4_store_cdna4_scale,
    scaled_downcast_layout,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (
    CDNA4_SCALE_K_BLOCK,
    CDNA4_SCALE_N_BLOCK,
    MXFP4_BLOCK,
    is_swizzled_cdna4_mxfp4_scale,
)

cdna4 = gl.amd.cdna4

_K3_HIDDEN = 7168
_K3_ROUTER = 896
_K3_ROUTED = 3584
_ROUTER_ROUTED = _K3_ROUTER + _K3_ROUTED
_BLOCK_M = LARGEM_BLOCK_M
_BLOCK_N = LARGEM_BLOCK_N
_BLOCK_K = LARGEM_BLOCK_K
_NUM_WARPS = LARGEM_NUM_WARPS
_WARPS_M = LARGEM_WARPS_M
_WARPS_N = LARGEM_WARPS_N
_NUM_XCDS = LARGEM_NUM_XCDS
# largem's K loop runs two 64-wide K tiles per step and needs at least two
# steps, so the reduction splits into whole 128-wide units, at least two per
# part.
_SPLIT_K_UNIT = 2 * _BLOCK_K
_SPLIT_K_MIN_UNITS = 2
# Epilogue tile: 128 columns divide both the router and the routed widths, and
# the downcast layout gives each lane 16 consecutive columns.
_EPILOGUE_BLOCK_M = 32
_EPILOGUE_BLOCK_N = 128
_EPILOGUE_NUM_WARPS = 4


def _routed_mxfp4_launch_metadata(grid, kernel, args):
    """Report the split-K partial GEMM's work and traffic to Proton."""
    m, splits = args["M"], args["SPLITS"]
    return {
        "name": kernel.name,
        "flops16": 2 * m * _ROUTER_ROUTED * _K3_HIDDEN,
        "bytes": m * _K3_HIDDEN * args["a_ptr"].element_size()
        + _ROUTER_ROUTED * _K3_HIDDEN * args["b_ptr"].element_size()
        + splits * m * _ROUTER_ROUTED * args["ws_ptr"].element_size(),
    }


def _routed_mxfp4_epilogue_launch_metadata(grid, kernel, args):
    """Report the split sum and MXFP4 quantize traffic to Proton."""
    m, splits = args["M"], args["SPLITS"]
    return {
        "name": kernel.name,
        "bytes": splits * m * _ROUTER_ROUTED * args["ws_ptr"].element_size()
        + m * _K3_ROUTER * args["router_ptr"].element_size()
        + m * (_K3_ROUTED // 2 + _K3_ROUTED // MXFP4_BLOCK),
    }


@gluon.jit(
    launch_metadata=_routed_mxfp4_launch_metadata,
    do_not_specialize=("M", "SPLITS", "stride_ws_split"),
)
def gluon_latent_input_routed_mxfp4_gfx950(
    a_ptr,
    b_ptr,
    ws_ptr,
    M,
    # Follows M (the token count); runtime so every batch shape shares one binary.
    SPLITS,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_ws_split,
    stride_ws_m,
    TOTAL_N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """Project one K part of one router/routed output tile into FP32 partials.

    ``ws[split, row, column]`` receives the part's sum over its K range; the
    epilogue adds the parts in split order.
    """
    num_pid_m = gl.cdiv(M, BLOCK_M)
    num_pid_n: gl.constexpr = (TOTAL_N + BLOCK_N - 1) // BLOCK_N
    grid = num_pid_m * num_pid_n * SPLITS
    # Workgroup w runs on XCD w % NUM_XCDS. Give each XCD a contiguous run of
    # (row tile fastest, column tile, split) work so the row tiles sharing one
    # weight slice fetch it into one L2.
    pid = gl.program_id(0)
    per_xcd = (grid + NUM_XCDS - 1) // NUM_XCDS
    tall_xcds = grid % NUM_XCDS
    tall_xcds = gl.where(tall_xcds == 0, NUM_XCDS, tall_xcds)
    xcd = pid % NUM_XCDS
    local = pid // NUM_XCDS
    work = gl.where(
        xcd < tall_xcds,
        xcd * per_xcd + local,
        tall_xcds * per_xcd + (xcd - tall_xcds) * (per_xcd - 1) + local,
    )
    pid_m = work % num_pid_m
    pid_n = (work // num_pid_m) % num_pid_n
    split = work // (num_pid_m * num_pid_n)

    # Spread the 128-wide K units as evenly as possible; the first
    # ``units % SPLITS`` parts take one more.
    K_UNIT: gl.constexpr = 2 * BLOCK_K
    K_UNITS: gl.constexpr = K // K_UNIT
    base_units = K_UNITS // SPLITS
    extra_units = K_UNITS % SPLITS
    first_unit = split * base_units + gl.minimum(split, extra_units)
    part_units = base_units + (split < extra_units).to(gl.int32)
    k_start = first_unit * K_UNIT

    row_base = pid_m * BLOCK_M
    col_base = pid_n * BLOCK_N
    right_delta = BLOCK_N // 2
    if col_base + right_delta >= TOTAL_N:
        # Park the unused right half of the last column tile on its left half.
        right_delta = 0

    acc_tl, acc_bl, acc_tr, acc_br = largem_mfma_lds_tile(
        a_ptr + k_start * stride_ak,
        b_ptr + k_start * stride_bk,
        row_base,
        col_base,
        M - 1 - row_base,
        TOTAL_N - 1 - col_base,
        right_delta,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        part_units * K_UNIT,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        WARPS_M=WARPS_M,
        WARPS_N=WARPS_N,
    )

    # Each lane holds four consecutive FP32 columns of a transposed MFMA
    # accumulator, one dwordx4 store.
    acc_layout: gl.constexpr = acc_tl.type.layout
    offs_cm = gl.arange(0, BLOCK_M // 2, gl.SliceLayout(1, acc_layout))
    offs_cn = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, acc_layout))
    offsets = offs_cm[:, None] * stride_ws_m + offs_cn[None, :]
    top_mask = (row_base + offs_cm < M)[:, None]
    bottom_mask = (row_base + BLOCK_M // 2 + offs_cm < M)[:, None]
    top = (
        ws_ptr
        + split.to(gl.int64) * stride_ws_split
        + row_base.to(gl.int64) * stride_ws_m
        + col_base
    )
    bottom = top + (BLOCK_M // 2) * stride_ws_m
    cdna4.buffer_store(ptr=top, offsets=offsets, stored_value=acc_tl, mask=top_mask)
    cdna4.buffer_store(
        ptr=bottom, offsets=offsets, stored_value=acc_bl, mask=bottom_mask
    )
    if col_base + BLOCK_N // 2 < TOTAL_N:
        cdna4.buffer_store(
            ptr=top + BLOCK_N // 2,
            offsets=offsets,
            stored_value=acc_tr,
            mask=top_mask,
        )
        cdna4.buffer_store(
            ptr=bottom + BLOCK_N // 2,
            offsets=offsets,
            stored_value=acc_br,
            mask=bottom_mask,
        )


@gluon.jit(
    launch_metadata=_routed_mxfp4_epilogue_launch_metadata,
    do_not_specialize=("M", "SPLITS", "stride_ws_split"),
)
def gluon_latent_input_routed_mxfp4_epilogue_gfx950(
    ws_ptr,
    router_ptr,
    packed_ptr,
    scale_ptr,
    M,
    SPLITS,
    stride_ws_split,
    stride_ws_m,
    stride_router_m,
    stride_packed_m,
    stride_scale_kswizzled,
    stride_scale_mblock,
    ROUTER_N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SCALE_N_BLOCK: gl.constexpr,
    SCALE_K_BLOCK: gl.constexpr,
):
    """Sum the K parts of one tile; store router logits or MXFP4 latent rows.

    The parts add in split order, so the sum is deterministic. A routed tile
    rounds the sum to BF16, as the unsplit projection stores it, then
    quantizes each 32-column group to E2M1 with a CDNA4-swizzled E8M0 scale,
    as ``_quantize_mxfp4_activation`` does for those BF16 rows.
    """
    layout: gl.constexpr = scaled_downcast_layout(BLOCK_M, BLOCK_N, gl.num_warps())
    pid_m = gl.program_id(0)
    n_start = gl.program_id(1) * BLOCK_N
    row_base = pid_m * BLOCK_M
    offs_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, layout))
    offs_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, layout))
    row_mask = (row_base + offs_m < M)[:, None]
    offsets = offs_m[:, None] * stride_ws_m + offs_n[None, :]
    part = ws_ptr + row_base.to(gl.int64) * stride_ws_m + n_start
    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, layout)
    for _ in range(SPLITS):
        acc += cdna4.buffer_load(ptr=part, offsets=offsets, mask=row_mask, other=0.0)
        part += stride_ws_split

    if n_start < ROUTER_N:
        cdna4.buffer_store(
            ptr=router_ptr + row_base.to(gl.int64) * stride_router_m + n_start,
            offsets=offs_m[:, None] * stride_router_m + offs_n[None, :],
            stored_value=acc,
            mask=row_mask,
        )
        return

    packed, scale_byte = _mxfp4_quantize_tile_in_layout(acc)
    packed_layout: gl.constexpr = packed.type.layout
    offs_pm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, packed_layout))
    offs_pn = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, packed_layout))
    column = n_start - ROUTER_N
    cdna4.buffer_store(
        ptr=packed_ptr + row_base.to(gl.int64) * stride_packed_m + column // 2,
        offsets=offs_pm[:, None] * stride_packed_m + offs_pn[None, :],
        stored_value=packed,
        mask=(row_base + offs_pm < M)[:, None],
    )
    scale_layout: gl.constexpr = scale_byte.type.layout
    scale_rows = row_base + gl.arange(0, BLOCK_M, gl.SliceLayout(1, scale_layout))
    scale_groups = column // 32 + gl.arange(
        0, BLOCK_N // 32, gl.SliceLayout(0, scale_layout)
    )
    _mxfp4_store_cdna4_scale(
        scale_ptr,
        scale_byte,
        scale_rows[:, None],
        scale_groups[None, :],
        stride_scale_kswizzled,
        stride_scale_mblock,
        (scale_rows < M)[:, None],
        M_SWIZZLE=SCALE_N_BLOCK,
        K_SWIZZLE=SCALE_K_BLOCK,
    )


def routed_mxfp4_split_count(tokens: int, num_cus: int) -> int:
    """K parts per router/routed output tile for ``tokens`` rows.

    As many as keep every part's workgroup in the first round over the CUs,
    so the GEMM finishes in one tile's partial-K time.
    """
    tiles = triton.cdiv(tokens, _BLOCK_M) * triton.cdiv(_ROUTER_ROUTED, _BLOCK_N)
    max_splits = _K3_HIDDEN // _SPLIT_K_UNIT // _SPLIT_K_MIN_UNITS
    return max(1, min(max_splits, num_cus // tiles))


def launch_gluon_latent_input_routed_mxfp4_gfx950(
    hidden_states: torch.Tensor,
    packed_weight: torch.Tensor,
    latent_out: tuple[torch.Tensor, torch.Tensor],
    *,
    warm_variants: bool = False,
) -> torch.Tensor:
    """Project the router and routed-latent rows, quantizing the latent to MXFP4.

    The reduction splits over ``routed_mxfp4_split_count`` K parts summed in a
    fixed order, so the result is deterministic but rounds differently from
    the unsplit ``launch_gluon_latent_input_largem_routed_gfx950``: router
    logits agree to FP32 rounding, and the latent rows to the BF16 rounding
    that precedes quantization. Where the rows already fill the CUs with one
    part, the unsplit projection and the activation quantizer run instead,
    with their bits: the split one's FP32 parts would only add a round trip.

    Args:
        hidden_states: Contiguous BF16 rows shaped ``[tokens, 7168]``.
        packed_weight: The packed ``[router; latent; shared gate; shared up]``
            BF16 weight, ``[896 + 3584 + 1536, 7168]``.
        latent_out: ``(packed, scales)`` destinations for the MXFP4 latent, as
            ``_quantize_mxfp4_activation``'s ``out`` takes them: contiguous
            uint8 ``[tokens, 1792]`` E2M1 data and a swizzled CDNA4 scale view
            ``[112 * 32, ceil(tokens / 32)]``.
        warm_variants: Passed to the unsplit projection, which compiles its
            variants; the split kernels have a single compilation for every
            row count.

    Returns:
        FP32 router logits shaped ``[tokens, 896]``.
    """
    validate_k3_latent_input_gfx950(
        hidden_states,
        packed_weight[:_K3_ROUTER],
        packed_weight[_K3_ROUTER : _K3_ROUTER + _K3_ROUTED],
        packed_weight[_K3_ROUTER + _K3_ROUTED :],
        packed_weight,
        beta=1.0,
        linear_beta=None,
    )
    tokens = hidden_states.shape[0]
    packed_out, scale_out = latent_out
    k_scale = _K3_ROUTED // MXFP4_BLOCK
    if (
        packed_out.shape != (tokens, _K3_ROUTED // 2)
        or packed_out.dtype != torch.uint8
        or not packed_out.is_contiguous()
        or scale_out.dtype != torch.uint8
        or scale_out.shape
        != (
            triton.cdiv(k_scale, CDNA4_SCALE_K_BLOCK)
            * CDNA4_SCALE_K_BLOCK
            * CDNA4_SCALE_N_BLOCK,
            triton.cdiv(tokens, CDNA4_SCALE_N_BLOCK),
        )
        or not is_swizzled_cdna4_mxfp4_scale(scale_out)
        or packed_out.device != hidden_states.device
        or scale_out.device != hidden_states.device
    ):
        raise ValueError(
            "MXFP4 latent destinations must be contiguous uint8 [tokens, 1792] "
            "data and a complete swizzled scale view"
        )
    device = hidden_states.device
    num_cus = torch.cuda.get_device_properties(device).multi_processor_count
    splits = routed_mxfp4_split_count(tokens, num_cus)
    if splits == 1:
        # One part a tile: the unsplit projection wins (MI355X, 2048 rows:
        # 230 vs 241 us alone, 331 vs 365 us beside the attention gather).
        from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.quantize import (
            _quantize_mxfp4_activation,
        )

        router_out, latent = launch_gluon_latent_input_largem_routed_gfx950(
            hidden_states, packed_weight, warm_variants=warm_variants
        )
        _quantize_mxfp4_activation(latent, out=latent_out)
        return router_out
    workspace = torch.empty(
        (splits, tokens, _ROUTER_ROUTED), dtype=torch.float32, device=device
    )
    router_out = torch.empty((tokens, _K3_ROUTER), dtype=torch.float32, device=device)
    tiles = triton.cdiv(tokens, _BLOCK_M) * triton.cdiv(_ROUTER_ROUTED, _BLOCK_N)
    gluon_latent_input_routed_mxfp4_gfx950[(tiles * splits,)](
        hidden_states,
        packed_weight,
        workspace,
        tokens,
        splits,
        hidden_states.stride(0),
        hidden_states.stride(1),
        packed_weight.stride(1),
        packed_weight.stride(0),
        workspace.stride(0),
        workspace.stride(1),
        TOTAL_N=_ROUTER_ROUTED,
        K=_K3_HIDDEN,
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        WARPS_M=_WARPS_M,
        WARPS_N=_WARPS_N,
        NUM_XCDS=_NUM_XCDS,
        num_warps=_NUM_WARPS,
        llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"),),
    )
    gluon_latent_input_routed_mxfp4_epilogue_gfx950[
        (
            triton.cdiv(tokens, _EPILOGUE_BLOCK_M),
            _ROUTER_ROUTED // _EPILOGUE_BLOCK_N,
        )
    ](
        workspace,
        router_out,
        packed_out,
        scale_out,
        tokens,
        splits,
        workspace.stride(0),
        workspace.stride(1),
        router_out.stride(0),
        packed_out.stride(0),
        scale_out.stride(0),
        scale_out.stride(1),
        ROUTER_N=_K3_ROUTER,
        BLOCK_M=_EPILOGUE_BLOCK_M,
        BLOCK_N=_EPILOGUE_BLOCK_N,
        SCALE_N_BLOCK=CDNA4_SCALE_N_BLOCK,
        SCALE_K_BLOCK=CDNA4_SCALE_K_BLOCK,
        num_warps=_EPILOGUE_NUM_WARPS,
    )
    return router_out


__all__ = [
    "launch_gluon_latent_input_routed_mxfp4_gfx950",
    "routed_mxfp4_split_count",
]
