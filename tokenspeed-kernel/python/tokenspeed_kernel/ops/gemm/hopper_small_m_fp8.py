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

"""Hopper SM90 small-M W8A8 block-128x128 FP8 GEMM via vectorized Split-K + PDL."""

from __future__ import annotations

from functools import cache

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    Platform,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import ScaleFormat, format_signatures
from tokenspeed_kernel.workspace import zeroed_state

HOPPER_SMALL_M_FP8_MAX_ROWS = 32
_BLOCK_N = 64
_BLOCK_K = 128
_LARGE_WEIGHT_ELEMENTS = 3072 * 3072


def _max_rows_for_shape(n: int, k: int) -> int:
    """Maximum M where Hopper small-M FP8 stays faster than large-M kernels."""
    # Rotating-weight SM90 measurements show M in (16, 32] stays faster only for
    # larger weights (>= 9M elements); smaller shapes cross over at M=16.
    return HOPPER_SMALL_M_FP8_MAX_ROWS if n * k >= _LARGE_WEIGHT_ELEMENTS else 16


def hopper_small_m_fp8_shape_eligible(m: int, n: int, k: int) -> bool:
    """Return True when (M, N, K) falls inside Hopper small-M FP8's profitable regime."""
    return (
        n >= _BLOCK_N
        and n % _BLOCK_N == 0
        and k >= _BLOCK_K
        and k % _BLOCK_K == 0
        and 0 < m <= _max_rows_for_shape(n, k)
    )


@cache
def _select_splits(tiles: int, k_blks: int, sm_count: int) -> int:
    """Choose K-splits in (1, 2, 3, 4, 8) for Hopper small-M bandwidth saturation.

    Short-K shapes (<= 8 K-blocks) with enough N-tiles run single-split (zero
    partials/atomics). Larger shapes target 2-4 waves across the device's SMs
    with <= 8 K-blocks per CTA.
    """
    short_k_tiles = max(64, sm_count // 2) if sm_count > 0 else 64
    if k_blks <= 8 and tiles >= short_k_tiles:
        return 1
    target_ctas = max(2 * sm_count, 128) if sm_count > 0 else 192
    max_ctas = max(4 * sm_count, 512) if sm_count > 0 else 512
    best = 1
    for sp in (1, 2, 3, 4, 8):
        if k_blks % sp != 0:
            continue
        ctas = tiles * sp
        if sp > 1 and ctas > max_ctas:
            break
        best = sp
        if ctas >= target_ctas and (k_blks // sp) <= 8:
            return sp
    return best


@triton.jit
def _prefetch_weight_rows_fp8(
    W,
    n0,
    k0,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BYTES: tl.constexpr,
):
    """Issue bulk L2 prefetch for the leading weight bytes of a tile."""
    rows = n0 + tl.arange(0, BN)
    address = (W + tl.minimum(rows, N - 1).to(tl.int64) * K + k0).to(
        tl.pointer_type(tl.int8)
    )
    tl.inline_asm_elementwise(
        """
        {
        cp.async.bulk.prefetch.L2.global [$1], $2;
        mov.u32 $0, 0;
        }
        """,
        "=r,l,r",
        [address, tl.full((BN,), BYTES, tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit(do_not_specialize=["M", "stride_xsm", "stride_xsk", "stride_ym"])
def _hopper_small_m_fp8_kernel(
    Xq,
    Xs,
    W,
    Ws,
    Y,
    Partials,
    Counters,
    M,
    stride_xsm,
    stride_xsk,
    stride_ym,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    w_tile = pid // SPLITS
    split = pid % SPLITS
    K_BLKS: tl.constexpr = K // 128
    BLKS_PER_SPLIT: tl.constexpr = K_BLKS // SPLITS
    k_blk_start = split * BLKS_PER_SPLIT
    n0 = w_tile * BN
    scale_row = n0 // 128

    if ENABLE_PDL:
        PREFETCH_BYTES: tl.constexpr = 256 if BLKS_PER_SPLIT >= 2 else 128
        _prefetch_weight_rows_fp8(W, n0, k_blk_start * 128, N, K, BN, PREFETCH_BYTES)
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    offs_n = n0 + tl.arange(0, BN)
    offs_n_i64 = offs_n.to(tl.int64)
    offs_m = tl.arange(0, BM)
    offs_m_i64 = offs_m.to(tl.int64)
    mask_m = offs_m < M

    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for kb in tl.range(k_blk_start, k_blk_start + BLKS_PER_SPLIT):
        offs_k = kb * 128 + tl.arange(0, 128)
        w_fp8 = tl.load(
            W + offs_n_i64[:, None] * K + offs_k[None, :],
            eviction_policy="evict_first",
        )
        ws = tl.load(Ws + scale_row * K_BLKS + kb).to(tl.float32)
        x_fp8 = tl.load(
            Xq + offs_m_i64[:, None] * K + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
            eviction_policy="evict_last",
        )
        xs = tl.load(
            Xs + offs_m_i64 * stride_xsm + tl.cast(kb, tl.int64) * stride_xsk,
            mask=mask_m,
            other=0.0,
        ).to(tl.float32)
        dot_val = tl.dot(w_fp8, tl.trans(x_fp8), out_dtype=tl.float32)
        acc += (dot_val * xs[None, :]) * ws

    out_mask = mask_m[None, :] & (offs_n < N)[:, None]
    if SPLITS == 1:
        tl.store(
            Y + offs_m_i64[None, :] * stride_ym + offs_n_i64[:, None],
            acc.to(Y.dtype.element_ty),
            mask=out_mask,
        )
    else:
        off_p = tl.arange(0, BN)[:, None] * BM + tl.arange(0, BM)[None, :]
        slot = (w_tile * SPLITS + split).to(tl.int64) * (BN * BM)
        tl.store(Partials + slot + off_p, acc, cache_modifier=".cg")
        # Ensure every warp in the CTA has issued its partial stores before the
        # single-lane arrival atomic releases them to the reducing CTA.
        tl.debug_barrier()
        if (
            tl.atomic_add(Counters + w_tile, 1, sem="acq_rel", scope="gpu")
            == SPLITS - 1
        ):
            base = (w_tile * SPLITS).to(tl.int64) * (BN * BM)
            total = tl.load(Partials + base + off_p, cache_modifier=".cg")
            for s in tl.static_range(1, SPLITS):
                total += tl.load(
                    Partials + base + s * (BN * BM) + off_p,
                    cache_modifier=".cg",
                )
            tl.store(Counters + w_tile, 0)
            tl.store(
                Y + offs_m_i64[None, :] * stride_ym + offs_n_i64[:, None],
                total.to(Y.dtype.element_ty),
                mask=out_mask,
            )


def _validate_operands(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    allow_empty_m: bool,
) -> str | None:
    if not Platform.get().is_hopper:
        return "hopper_small_m_fp8_mm requires an NVIDIA Hopper (SM90) GPU"
    if out_dtype != torch.bfloat16:
        return f"hopper_small_m_fp8_mm requires BF16 output, got {out_dtype}"
    if a.ndim != 2 or b.ndim != 2:
        return f"hopper_small_m_fp8_mm expects 2D operands, got a.ndim={a.ndim}, b.ndim={b.ndim}"
    m, k = a.shape
    n, kb = b.shape
    shape_ok = (
        hopper_small_m_fp8_shape_eligible(1 if allow_empty_m and m == 0 else m, n, k)
        and k == kb
    )
    if (
        not shape_ok
        or not a.is_cuda
        or b.device != a.device
        or a.dtype != torch.float8_e4m3fn
        or b.dtype != torch.float8_e4m3fn
        or a_scales.dtype != torch.float32
        or b_scales.dtype != torch.float32
        or a_scales.device != a.device
        or b_scales.device != a.device
        or tuple(a_scales.shape) != (m, k // _BLOCK_K)
        or tuple(b_scales.shape) != (triton.cdiv(n, _BLOCK_K), k // _BLOCK_K)
        or not a.is_contiguous()
        or not b.is_contiguous()
        or not b_scales.is_contiguous()
        or b.data_ptr() % 16 != 0
    ):
        return (
            "Unsupported operands for hopper_small_m_fp8_mm: "
            f"a={tuple(a.shape)} ({a.dtype}), b={tuple(b.shape)} ({b.dtype}), "
            f"a_scales={tuple(a_scales.shape)} ({a_scales.dtype}), "
            f"b_scales={tuple(b_scales.shape)} ({b_scales.dtype})"
        )
    return None


def hopper_small_m_fp8_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    enable_pdl: bool = False,
) -> torch.Tensor:
    """Hopper SM90 small-M (M <= 32) W8A8 block-128x128 FP8 GEMM -> BF16."""
    out_dtype = torch.bfloat16 if out is None else out.dtype
    error = _validate_operands(a, b, a_scales, b_scales, out_dtype, allow_empty_m=True)
    if error is not None:
        raise ValueError(error)
    m, k = a.shape
    n = b.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    elif (
        tuple(out.shape) != (m, n)
        or out.dtype != torch.bfloat16
        or out.device != a.device
        or out.stride(1) != 1
        or (m > 1 and out.stride(0) < n)
    ):
        raise ValueError(
            f"out must be non-overlapping row-contiguous BF16 {(m, n)} on {a.device}, "
            f"got shape={tuple(out.shape)} dtype={out.dtype} stride={out.stride()}"
        )
    if m == 0:
        return out

    bm = 16 if m <= 16 else 32
    tiles = n // _BLOCK_N
    k_blks = k // _BLOCK_K
    splits = _select_splits(tiles, k_blks, current_platform().sm_count)
    blks_per_split = k_blks // splits
    num_stages = 3 if blks_per_split >= 3 else 2
    num_warps = 8 if (splits == 1 and tiles <= 64) else 4

    if splits > 1:
        partials = torch.empty(
            (tiles * splits * _BLOCK_N * bm,),
            dtype=torch.float32,
            device=a.device,
        )
        counters = zeroed_state(tiles, dtype=torch.int32, device=a.device)
    else:
        partials = out
        counters = out

    _hopper_small_m_fp8_kernel[(tiles * splits,)](
        a,
        a_scales,
        b,
        b_scales,
        out,
        partials,
        counters,
        m,
        a_scales.stride(0),
        a_scales.stride(1),
        out.stride(0),
        N=n,
        K=k,
        SPLITS=splits,
        BM=bm,
        BN=_BLOCK_N,
        ENABLE_PDL=enable_pdl,
        num_warps=num_warps,
        num_stages=num_stages,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return out


@register_kernel(
    "gemm",
    "mm",
    name="triton_mm_fp8_blockscale_hopper_small_m",
    solution="triton",
    capability=CapabilityRequirement(
        vendors=frozenset({"nvidia"}),
        min_arch_version=ArchVersion(9, 0),
        max_arch_version=ArchVersion(9, 9),
    ),
    signatures=format_signatures(
        ("a", "b"),
        "mxfp8",
        {torch.float8_e4m3fn},
        scale=ScaleFormat(
            storage_dtype=torch.float32, granularity="block", block_shape=(128, 128)
        ),
    ),
    traits={
        "m_min": frozenset({1}),
        "m_max": frozenset({HOPPER_SMALL_M_FP8_MAX_ROWS}),
        "n_align": frozenset({_BLOCK_N}),
        "k_align": frozenset({_BLOCK_K}),
        "mnk_problem_filter": frozenset({hopper_small_m_fp8_shape_eligible}),
        "a_contiguous": frozenset({True}),
        "b_contiguous": frozenset({True}),
        "b_scales_contiguous": frozenset({True}),
        "operands_aligned_16": frozenset({True}),
        "block_scale_layout": frozenset({"canonical"}),
        "has_alpha": frozenset({False}),
        "out_dtype": frozenset({torch.bfloat16}),
        "out_inner_stride_one": frozenset({True}),
    },
    priority=Priority.PERFORMANT + 4,
)
def triton_mm_fp8_blockscale_hopper_small_m(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scales: torch.Tensor | None,
    B_scales: torch.Tensor | None,
    out_dtype: torch.dtype,
    *,
    alpha: torch.Tensor | None = None,
    block_size: list[int] | None = None,
    out: torch.Tensor | None = None,
    enable_pdl: bool = False,
) -> torch.Tensor:
    """Registered Hopper SM90 small-M block-FP8 GEMM kernel."""
    if alpha is not None or block_size is None or tuple(block_size) != (128, 128):
        raise ValueError(
            "triton_mm_fp8_blockscale_hopper_small_m requires 128x128 block scales and alpha=None"
        )
    if A_scales is None or B_scales is None:
        raise ValueError(
            "triton_mm_fp8_blockscale_hopper_small_m requires A_scales and B_scales"
        )
    if out_dtype != torch.bfloat16:
        raise ValueError(
            f"triton_mm_fp8_blockscale_hopper_small_m requires BF16 output, got {out_dtype}"
        )
    return hopper_small_m_fp8_mm(
        A, B, A_scales, B_scales, out=out, enable_pdl=enable_pdl
    )


__all__ = [
    "HOPPER_SMALL_M_FP8_MAX_ROWS",
    "hopper_small_m_fp8_mm",
    "hopper_small_m_fp8_shape_eligible",
    "hopper_small_m_fp8_supported",
    "triton_mm_fp8_blockscale_hopper_small_m",
]
