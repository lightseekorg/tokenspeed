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

import functools
import logging

import torch
from tokenspeed_kernel.compile_monitor import is_serving
from tokenspeed_kernel.ops.gemm.flashinfer import cublas_fp8_gemm
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, error_fn, register_kernel
from tokenspeed_kernel.signature import (
    ScaleFormat,
    dense_tensor_format,
    format_signature,
    format_signatures,
)
from tokenspeed_kernel.thirdparty.cute_dsl.ll_bf16 import MAX_M, ll_bf16_router
from tokenspeed_kernel.thirdparty.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
    shape_dynamic_skinny_gemm,
)

# ===-----------------------------------------------------------------------===#
# Per-tensor FP8 GEMV (M == 1): CuTe DSL skinny GEMM (NVIDIA SM100+)
# ===-----------------------------------------------------------------------===#


# Captures of an unwarmed shape fall back to the cuBLASLt FP8 GEMM.
if cublas_fp8_gemm is not error_fn:
    from tokenspeed_kernel.ops.gemm.flashinfer import flashinfer_mm_fp8_tensor_scaled

    # 128 threads each load 16 FP8 weights (16 bytes) per K tile.
    _FP8_SKINNY_BLOCK, _FP8_SKINNY_VECTOR = 128, 16
    _fp8_skinny_warmed: set[tuple[int, int, int]] = set()

    @register_kernel(
        "gemm",
        "mm",
        name="cute_dsl_mm_fp8_tensor_scaled_m1",
        solution="cute_dsl",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 0),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=format_signatures(
            ("a", "b"),
            "scaled-fp8",
            {torch.float8_e4m3fn},
            scale=ScaleFormat(storage_dtype=torch.float32, granularity="tensor"),
        ),
        traits={
            "m": frozenset({1}),
            "n_align": frozenset({4}),
            "k_align": frozenset({_FP8_SKINNY_BLOCK * _FP8_SKINNY_VECTOR}),
            "a_inner_stride_one": frozenset({True}),
            "b_inner_stride_one": frozenset({False}),
            "out_dtype": frozenset({torch.bfloat16}),
        },
        priority=Priority.SPECIALIZED,
    )
    def cute_dsl_mm_fp8_tensor_scaled_m1(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor | None,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None = None,
        block_size: list[int] | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-tensor scaled FP8 GEMV for one decode row on CUDA cores.

        At M == 1 the weight read is the whole cost, and this streams it at a
        higher fraction of HBM bandwidth than cuBLASLt's FP8 tiles.

        Args:
            A: ``[1, K]`` row-major FP8 activations.
            B: ``[K, N]`` column-major FP8 weights (a transposed ``[N, K]``).
            A_scales: One-element FP32 activation dequant scale.
            B_scales: One-element FP32 weight dequant scale.
            out_dtype: BF16.
            alpha: Must be None; the per-tensor scales carry the dequant.
            block_size: Must be None; the scales are per tensor.
            out: Optional ``[1, N]`` output buffer.

        Returns:
            ``[1, N]`` BF16 output, ``out`` when given.
        """
        if alpha is not None or block_size is not None:
            raise ValueError("per-tensor FP8 GEMM takes no alpha or block_size")
        n, k = B.shape[1], A.shape[1]
        key = (A.device.index or 0, n, k)
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and key not in _fp8_skinny_warmed:
            # Compiling inside a capture is unsafe; eager warmup compiles first.
            return flashinfer_mm_fp8_tensor_scaled(
                A, B, A_scales, B_scales, out_dtype, out=out
            )
        config = SkinnyGemmConfig(
            1, _FP8_SKINNY_BLOCK, 2 if k >= 8192 else 4, 1, _FP8_SKINNY_VECTOR
        )
        direct = out is not None and out.is_contiguous()
        result = shape_dynamic_skinny_gemm(
            A.contiguous(),
            # A padded leading dimension needs the dense copy cuBLASLt also makes.
            B.t().contiguous(),
            config,
            out=out if direct else None,
            scales=(A_scales.reshape(1), B_scales.reshape(1)),
        )
        if not capturing:
            _fp8_skinny_warmed.add(key)
        if out is None or direct:
            return result
        return out.copy_(result)


# ===-----------------------------------------------------------------------===#
# BF16 router GEMM: CuTe DSL low-latency (NVIDIA SM90+)
# ===-----------------------------------------------------------------------===#


# Registry entry for the vendored CuTe low-latency BF16 router GEMM.

_BF16_IN_FP32_OUT = {
    format_signature(
        hidden_states=dense_tensor_format(torch.bfloat16),
        weight=dense_tensor_format(torch.bfloat16),
    )
}


@register_kernel(
    "gemm",
    "router_projection",
    name="cute_dsl_ll_bf16_router",
    solution="cute_dsl",
    capability=CapabilityRequirement(
        vendors=frozenset({"nvidia"}),
        # Split-K reduces through DSMEM inside a thread block cluster.
        min_arch_version=ArchVersion(9, 0),
    ),
    signatures=_BF16_IN_FP32_OUT,
    priority=Priority.SPECIALIZED,
    traits={"out_dtype": frozenset({torch.float32})},
)
def cute_dsl_ll_bf16_router(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Router logits in FP32 from BF16 operands, for decode-sized M.

    Args:
        hidden_states: ``[M, K]`` contiguous BF16 activation.
        weight: ``[N, K]`` contiguous BF16 router weight.
        out: Optional ``[M, N]`` FP32 destination; allocated when omitted.

    Returns:
        ``[M, N]`` FP32 router logits, ``out`` when it was given.
    """
    return ll_bf16_router(hidden_states, weight, out, enable_pdl=pdl_enabled())


def ll_bf16_router_supported(
    hidden_states: torch.Tensor, weight: torch.Tensor, m: int
) -> bool:
    """Whether the vendored driver can serve this call.

    Once serving, it declines the calls the dot-product kernel would take: that
    kernel compiles once per exact M, so the caller's other GEMM runs them.
    This guard also applies to DSV4 projection selection; startup CUDA graphs
    retain their captured kernels when serving begins.

    Args:
        hidden_states: ``[M, K]`` activation; weight: ``[N, K]`` weight.
        m: Token count, which selects the dot-product or split-K backend.

    Returns:
        True when a vendored kernel is compilable and applicable here.
    """
    return ll_bf16_router.supports(hidden_states, weight, m) and not (
        is_serving() and ll_bf16_router.uses_dotprod(m, hidden_states.shape[1])
    )


def warm_ll_bf16_splitk(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    has_bias: bool,
    enable_pdl: bool,
) -> None:
    """Precompile every ``LLBf16SplitK`` stage variant reachable by ``weight``.

    Safe to call at any ``M`` (including ``M > MAX_M`` during prefill startup
    warmup) so serving batches with ``5 <= M <= 32`` never trigger a split-K
    CuTe compilation. Does nothing on non-Hopper+ NVIDIA platforms or while
    the current stream is capturing.

    Args:
        hidden_states: ``[M, K]`` activation tensor (only device, dtype, and
            ``K`` are checked).
        weight: ``[N, K]`` contiguous BF16 weight tensor.
        out_dtype: Output dtype of the router projection.
        has_bias: Whether the router epilogue adds a bias vector.
        enable_pdl: PDL policy for compilation.
    """
    platform = current_platform()
    if (
        not (platform.is_nvidia and platform.is_hopper_plus)
        or hidden_states.device.type != "cuda"
        or weight.device != hidden_states.device
        or hidden_states.ndim != 2
        or hidden_states.dtype is not torch.bfloat16
        or weight.dtype is not torch.bfloat16
        or weight.ndim != 2
        or not weight.is_contiguous()
        or weight.shape[0] <= 0
        or weight.shape[1] <= 0
        or weight.shape[1] % 8 != 0
        or weight.data_ptr() % 16 != 0
        or hidden_states.shape[-1] != weight.shape[1]
        or not ll_bf16_router.supports_splitk_k(weight.shape[1])
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    ll_bf16_router.warm_splitk(
        hidden_states.device,
        out_dtype=out_dtype,
        has_bias=has_bias,
        enable_pdl=enable_pdl,
    )


@register_kernel(
    "gemm",
    "dsv4_linear_fp32",
    name="cute_dsl_dsv4_linear_fp32",
    solution="cute_dsl",
    capability=CapabilityRequirement(
        vendors=frozenset({"nvidia"}),
        min_arch_version=ArchVersion(9, 0),
    ),
    signatures=_BF16_IN_FP32_OUT,
    priority=Priority.SPECIALIZED + 1,
    traits={
        "ll_bf16_supported": frozenset({True}),
    },
)
def cute_dsl_dsv4_linear_fp32(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    enable_pdl: bool,
) -> torch.Tensor:
    """Project DSV4 inputs with the shared low-latency BF16 router driver.

    Args:
        hidden_states: Contiguous BF16 ``[M, K]`` activations, up to ``MAX_M``
            rows.
        weight: Contiguous BF16 ``[N, K]`` projection weights.
        enable_pdl: PDL policy used for compilation and launch.

    Returns:
        FP32 router logits, accumulated and reduced in FP32.
    """
    return ll_bf16_router(hidden_states, weight, None, enable_pdl=enable_pdl)


# ===-----------------------------------------------------------------------===#
# Cluster split-K projection (NVIDIA SM107 decode widths)
# ===-----------------------------------------------------------------------===#

_platform = current_platform()
_SM107 = ArchVersion(10, 7)
# Widest weight measured against cuBLASLt (README "Cluster split-K projection").
_SPLITK_MAX_N = 1536
_SPLITK_WEIGHT_TILE, _SPLITK_TOKEN_TILES, _SPLITK_K_TILE = 64, 4, 128
# K3's latent and shared gate/up projections run side by side, each on half the SMs.
SPLITK_PROJECTION_CTAS = _platform.sm_count // 2
# Startup-warmed tactics; serving declines others so the forward thread never compiles.
_splitk_compiled: set[tuple[int, int, int, int]] = set()

_splitk_project = error_fn
_splitk_deepest_stages = error_fn
if _platform.is_nvidia and _platform.arch_version == _SM107:
    try:
        from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.gemm.projection import (
            deepest_stages as _splitk_deepest_stages,
        )
        from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.gemm.projection import (
            project as _splitk_project,
        )
    except ImportError as error:
        # Older optional FlashInfer builds keep cuBLASLt.
        logging.getLogger(__name__).warning(
            f"The SM107 cluster split-K projection is unavailable ({error}); "
            "K3's latent and shared projections keep cuBLASLt"
        )


@functools.cache
def _splitk_tactic(
    m: int, n: int, k: int, max_ctas: int
) -> tuple[int, int, int, int] | None:
    """Four token tiles, one 64-row weight tile per CTA, and the deepest K split
    whose grid stays within ``max_ctas``."""
    if n % _SPLITK_WEIGHT_TILE or n > _SPLITK_MAX_N or k % _SPLITK_K_TILE:
        return None
    rows_per_tile = -(-m // _SPLITK_TOKEN_TILES)
    mma_n = -(-rows_per_tile // 16) * 16
    grid = n // _SPLITK_WEIGHT_TILE * -(-m // mma_n)
    k_tiles = k // _SPLITK_K_TILE
    split = next(
        (s for s in (4, 2, 1) if k_tiles % s == 0 and grid * s <= max_ctas), None
    )
    if split is None:
        return None
    stages = _splitk_deepest_stages(_SPLITK_WEIGHT_TILE, mma_n, split)
    return _SPLITK_WEIGHT_TILE, mma_n, split, stages


def _splitk_operand(tensor: torch.Tensor) -> bool:
    """A 2-D matrix the compiled kernel addresses: unit inner stride, a row
    pitch divisible by 64 elements (as `compile_projection` declares) and a
    16-byte aligned base."""
    return (
        tensor.ndim == 2
        and tensor.stride(1) == 1
        and tensor.stride(0) % 64 == 0
        and tensor.data_ptr() % 16 == 0
    )


def splitk_projection_tactic(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor | None,
    *,
    rows: range,
    max_ctas: int,
) -> tuple[int, int, int, int] | None:
    """The cluster split-K tactic for ``out = x @ weight.T`` on SM107, or None.

    Once serving, a tactic that startup did not compile is declined, so no
    batch shape compiles on the forward thread.

    Args:
        x: ``[M, K]`` BF16 activations.
        weight: ``[N, K]`` BF16 weight.
        out: ``[M, N]`` BF16 destination whose rows may be strided, or None for a
            fresh contiguous one.
        rows: The batch widths at which the caller measured the split-K winning.
        max_ctas: Grid budget in CTAs; K3's latent and shared projections run side
            by side and pass ``SPLITK_PROJECTION_CTAS``.

    Returns:
        ``(mma_m, mma_n, split_k, ab_stages)``, or None when M is outside
        ``rows`` or the operands are unsupported.
    """
    if not (
        _splitk_project is not error_fn
        and x.is_cuda
        and x.dtype == weight.dtype == torch.bfloat16
        and x.device == weight.device
        and _splitk_operand(x)
        and _splitk_operand(weight)
        and x.shape[0] in rows
        and x.shape[1] == weight.shape[1]
        and (
            out is None
            or (
                out.dtype == torch.bfloat16
                and out.device == x.device
                and out.shape == (x.shape[0], weight.shape[0])
                and _splitk_operand(out)
            )
        )
    ):
        return None
    tactic = _splitk_tactic(x.shape[0], weight.shape[0], weight.shape[1], max_ctas)
    if tactic is None or (is_serving() and tactic not in _splitk_compiled):
        return None
    return tactic


@register_kernel(
    "gemm",
    "splitk_projection",
    name="cute_dsl_splitk_projection",
    solution="cute_dsl",
    capability=CapabilityRequirement(
        min_arch_version=_SM107,
        max_arch_version=_SM107,
        vendors=frozenset({"nvidia"}),
    ),
    signatures=format_signatures(("x", "weight"), "dense", {torch.bfloat16}),
    priority=Priority.SPECIALIZED,
)
def cute_dsl_splitk_projection(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    tactic: tuple[int, int, int, int],
) -> torch.Tensor:
    """``out = x @ weight.T`` in one cluster split-K launch, reduced through DSMEM.

    Args:
        x: ``[M, K]`` BF16 activations.
        weight: ``[N, K]`` BF16 weight.
        out: ``[M, N]`` BF16 destination; rows may be strided.
        tactic: A tactic from :func:`splitk_projection_tactic`.

    Returns:
        ``out``: the FP32 accumulator rounded once, stored in whole 32-bit words.

    Raises:
        ValueError: The operands disagree with each other or with ``tactic``.
    """
    (m, k), n = x.shape, weight.shape[0]
    mma_m, _, split, _ = tactic
    if (
        weight.shape[1] != k
        or out.shape != (m, n)
        or out.dtype != torch.bfloat16
        or n % mma_m
        or k % (_SPLITK_K_TILE * split)
    ):
        raise ValueError(
            f"split-K projection of x {tuple(x.shape)} by weight "
            f"{tuple(weight.shape)} into {out.dtype} {tuple(out.shape)} does not "
            f"fit tactic {tactic}"
        )
    _splitk_project(x, weight, out, tactic)
    _splitk_compiled.add(tactic)
    return out


__all__ = [
    "MAX_M",
    "SPLITK_PROJECTION_CTAS",
    "cute_dsl_dsv4_linear_fp32",
    "cute_dsl_ll_bf16_router",
    "cute_dsl_splitk_projection",
    "ll_bf16_router_supported",
    "splitk_projection_tactic",
    "warm_ll_bf16_splitk",
]
