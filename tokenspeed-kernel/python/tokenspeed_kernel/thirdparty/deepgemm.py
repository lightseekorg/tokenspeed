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

from __future__ import annotations

import threading
from functools import cache, lru_cache

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.workspace import persistent_workspace_region

# DeepGEMM caches its per-(device, stream, num_m_blocks) ready buffer inside
# process-global C++ state on first launch, so track initialized buckets here
# to place that allocation under persistent_workspace_region().
_v41f_wv_o_lock = threading.Lock()
_v41f_wv_o_initialized: set[tuple[int, int, int]] = set()
_V41F_WV_O_REQUIRED_SMEM_BYTES = 231424 + 1024


@lru_cache(maxsize=1)
def has_v41f_wv_o_proj() -> bool:
    """Returns whether installed DeepGEMM exposes SM10x ``v41f_wv_o_proj``."""
    try:
        import deep_gemm

        exp = getattr(getattr(deep_gemm, "_C", None), "experimental", None)
        if not callable(getattr(exp, "v41f_wv_o_proj", None)):
            return False
    except (ImportError, OSError):
        return False
    if not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return (
        props.major == 10
        and props.multi_processor_count % 2 == 0
        and props.shared_memory_per_block_optin >= _V41F_WV_O_REQUIRED_SMEM_BYTES
    )


def v41f_wv_o_proj(
    x: torch.Tensor,
    x_scales: torch.Tensor,
    wv_weight: torch.Tensor,
    wv_scales: torch.Tensor,
    o_weight: torch.Tensor,
    o_scales: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Run fused V4.1 grouped ``wo_a``, MXFP8 cast, and ``wo_b`` GEMM.

    Allocates DeepGEMM's per-``(device, stream, num_m_blocks)`` ready buffer
    under ``persistent_workspace_region`` on first launch so memory release
    leaves 0 bytes in ordinary CUDA allocator segments.

    Args:
        x: Contiguous E4M3 ``[tokens, 8, 4096]`` attention output codes.
        x_scales: MN-major packed int32 UE8M0 scales for ``x``.
        wv_weight: E4M3 ``[8, 1024, 4096]`` grouped ``wo_a`` weights.
        wv_scales: Packed int32 scales for ``wv_weight``.
        o_weight: E4M3 ``[5120, 8192]`` ``wo_b`` weights.
        o_scales: Packed int32 scales for ``o_weight``.
        out: Contiguous BF16 ``[tokens, 5120]`` output buffer written in place.

    Returns:
        ``out`` populated with the fused BF16 projection result.

    Raises:
        RuntimeError: If invoked during CUDA graph capture before an uncaptured
            launch has initialized the 256-token M bucket on this stream.
    """
    import deep_gemm

    m = x.shape[0]
    num_m_blocks = ((m + 255) // 256) * 2
    device_index = (
        x.device.index if x.device.index is not None else torch.cuda.current_device()
    )
    key = (
        device_index,
        int(torch.cuda.current_stream(x.device).cuda_stream),
        num_m_blocks,
    )
    fn = deep_gemm._C.experimental.v41f_wv_o_proj
    if key in _v41f_wv_o_initialized:
        fn((x, x_scales), (wv_weight, wv_scales), (o_weight, o_scales), out)
        return out
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "v41f_wv_o_proj needs an uncaptured launch for each 256-token M "
            "bucket on this CUDA stream before graph capture"
        )
    with _v41f_wv_o_lock:
        if key in _v41f_wv_o_initialized:
            fn((x, x_scales), (wv_weight, wv_scales), (o_weight, o_scales), out)
            return out
        with persistent_workspace_region():
            fn((x, x_scales), (wv_weight, wv_scales), (o_weight, o_scales), out)
        _v41f_wv_o_initialized.add(key)
    return out


def prepare_block_fp8_weight(
    weight: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Requantize E4M3/FP32 block weights and pack UE8M0 scales once.

    Args:
        weight: E4M3 [N,K] weights, with K divisible by 128.
        scales: Canonical FP32 [ceil(N/128),K/128] dequantization scales.

    Returns:
        Requantized E4M3 weights and DeepGEMM int32-packed per-row scales.
        Superseded weight/scale allocations are not retained.
    """
    import deep_gemm

    n, k = weight.shape
    padded_n = (n + 127) // 128 * 128
    dequantized = torch.zeros((padded_n, k), device=weight.device, dtype=torch.float32)
    dequantized[:n] = weight.float() * scales.repeat_interleave(128, 0)[
        :n
    ].repeat_interleave(128, 1)
    blocks = dequantized.view(padded_n // 128, 128, k // 128, 128)
    raw_scales = blocks.abs().amax((1, 3)).clamp_min(1e-10) / 448.0
    bits = raw_scales.view(torch.int32)
    exponent = (((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0)).clamp(1, 254)
    ue8m0_scales = (exponent << 23).view(torch.float32)
    quantized = (blocks / ue8m0_scales[:, None, :, None]).clamp(-448, 448)
    quantized = quantized.to(torch.float8_e4m3fn).view(padded_n, k)[:n].contiguous()
    packed = deep_gemm.transform_sf_into_required_layout(ue8m0_scales, n, k, (128, 128))
    return quantized, packed


def block_fp8_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
    *,
    enable_pdl: bool,
) -> torch.Tensor:
    """Run Hopper FP32 scales or already-packed Blackwell UE8M0 scales."""
    import deep_gemm

    if a_scale.dtype == torch.int32:
        deep_gemm.set_pdl(enable_pdl)
        deep_gemm.fp8_gemm_nt(
            (a, a_scale),
            (b, b_scale),
            out,
            recipe_a=(1, 128),
            recipe_b=(1, 128),
        )
        return out

    m, k = a.shape
    n = b.shape[0]
    aligned_m = (m + 3) // 4 * 4
    # Hopper FP8 WGMMA reads 16-byte TMA-aligned MN-major FP32 activation
    # scales (stride(1) == ceil(M/4)*4) and contiguous row-major FP32 weight
    # scales directly; skip DeepGEMM's relayout calls when already aligned.
    a_is_native_mn = (
        a_scale.stride(0) == 1
        and a_scale.stride(1) == aligned_m
        and a_scale.data_ptr() % 16 == 0
    )
    sa = (
        a_scale
        if a_is_native_mn
        else deep_gemm.transform_sf_into_required_layout(
            a_scale, m, k, (1, 128), disable_ue8m0_cast=True
        )
    )
    sb = (
        b_scale
        if b_scale.is_contiguous()
        else deep_gemm.transform_sf_into_required_layout(
            b_scale, n, k, (128, 128), disable_ue8m0_cast=True
        )
    )
    deep_gemm.fp8_gemm_nt(
        (a, sa),
        (b, sb),
        out,
        recipe=(1, 128, 128),
        disable_ue8m0_cast=True,
    )
    return out


def grouped_fp8_weight_scales(scales: torch.Tensor, groups: int) -> torch.Tensor:
    """Pack 1x32 UE8M0 weight scales ``[groups * n, k / 32]`` for ``grouped_fp8_mm``."""
    import deep_gemm

    rows, blocks = scales.shape
    exponents = scales.to(torch.int32) << 23
    return deep_gemm.transform_sf_into_required_layout(
        exponents.view(torch.float32).view(groups, rows // groups, blocks),
        rows // groups,
        blocks * 32,
        (1, 1, 32),
        num_groups=groups,
        is_sfa=False,
    )


def grouped_fp8_mm(
    x: torch.Tensor,
    x_scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    out: torch.Tensor,
    out_scales: torch.Tensor | None,
) -> torch.Tensor:
    """``einsum('tgk,gnk->tgn')`` of E4M3 operands with 1x32 UE8M0 scales.

    With ``out_scales``, ``out`` receives E4M3 codes of the BF16-rounded result
    and ``out_scales`` their packed 1x32 UE8M0 scales over ``out.flatten(1)``.
    """
    import deep_gemm

    deep_gemm.fp8_einsum(
        "bhr,hdr->bhd",
        (x, x_scales),
        (weight, weight_scales),
        out if out_scales is None else (out, out_scales),
        recipe=(1, 1, 32),
    )
    return out


def fp8_weight_scales(scales: torch.Tensor) -> torch.Tensor:
    """Pack 1x32 UE8M0 weight scales ``[n, k / 32]`` for ``fp8_mm``."""
    import deep_gemm

    rows, blocks = scales.shape
    exponents = scales.to(torch.int32) << 23
    return deep_gemm.transform_sf_into_required_layout(
        exponents.view(torch.float32), rows, blocks * 32, (1, 1, 32), is_sfa=False
    )


def fp8_mm(
    x: torch.Tensor,
    x_scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``x @ weight.T`` of E4M3 operands with 1x32 UE8M0 scales into BF16 ``out``."""
    import deep_gemm

    deep_gemm.fp8_gemm_nt(
        (x, x_scales), (weight, weight_scales), out, recipe=(1, 1, 32)
    )
    return out


@cache
def has_cublaslt_gemm_nt() -> bool:
    """Return whether DeepGEMM provides ``cublaslt_gemm_nt``."""
    if not has_optional_package("deep_gemm"):
        return False
    try:
        from deep_gemm import cublaslt_gemm_nt
    except ImportError:
        return False
    return callable(cublaslt_gemm_nt)


@cache
def _cublaslt_stream_workspace():
    """Return the per-stream workspace guard for ``cublaslt_gemm_nt``."""
    from tokenspeed_kernel.thirdparty.cuda._deep_gemm_workspace import (
        DeepGemmStreamWorkspace,
    )

    return DeepGemmStreamWorkspace("cublaslt_gemm_nt")


def cublaslt_gemm_nt_add_inplace(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Accumulate ``a @ b.T`` into ``out`` in place via DeepGEMM cuBLASLt.

    DeepGEMM lazily caches one persistent cuBLASLt workspace per CUDA stream.
    The stream's first launch must run uncaptured so that workspace is
    allocated inside ``persistent_workspace_region()`` rather than pinning an
    ordinary or graph-private allocator segment.

    Args:
        a: ``[m, k]`` row-major BF16 left operand.
        b: ``[n, k]`` row-major BF16 right operand.
        out: ``[m, n]`` FP32 or BF16 accumulator updated in place
            (``out += a @ b.T``).

    Returns:
        ``out``, updated in place.
    """
    if a.ndim != 2 or b.ndim != 2 or out.ndim != 2:
        raise ValueError("cublaslt_gemm_nt_add_inplace requires 2D tensors")
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise ValueError(
            "cublaslt_gemm_nt_add_inplace requires BF16 operands a and b; "
            f"got {a.dtype} and {b.dtype}"
        )
    if out.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            "cublaslt_gemm_nt_add_inplace requires FP32 or BF16 out; "
            f"got {out.dtype}"
        )

    import deep_gemm

    _cublaslt_stream_workspace().launch(
        out.device,
        lambda: deep_gemm.cublaslt_gemm_nt(a, b, out, c=out),
    )
    return out
