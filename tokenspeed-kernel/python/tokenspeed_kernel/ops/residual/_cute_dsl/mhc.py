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

"""CuTe DSL implementation of the shifted mHC boundary for V4.1 decode."""

from __future__ import annotations

from collections.abc import Callable, Collection
from functools import cache
from threading import Lock

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

_FORMAT = format_signature(
    residual=dense_tensor_format(torch.bfloat16),
    packed_weight=dense_tensor_format(torch.int32),
)
# Static serving variants warmed at weight-preparation time so decode never
# triggers CuTe DSL compilation under TOKENSPEED_JIT_COMPILE_CHECK=error.
_WARMED_VARIANTS: tuple[tuple[str, bool], ...] = (
    ("none", True),
    ("packed", True),
    ("packed", False),
    ("mega_moe", True),
)
_WARMED_VARIANT_SET = frozenset(_WARMED_VARIANTS)
_FP8_QUANTIZE_MODES = frozenset({"packed", "mega_moe"})
_QUANTIZE_MODES = frozenset({"none", "packed", "mega_moe"})
# Process-wide cache of compiled CuTe DSL callables keyed only by static traits
# (device, hidden, sinkhorn_iters, enable_pdl, quantize_mode, store_y_bf16).
# Canonical and packed weights belong to the model.
_plans: dict[tuple[torch.device, int, int, bool, str, bool], tuple[Callable, ...]] = {}
_compile_lock = Lock()


@cache
def _supports_device(device: torch.device) -> bool:
    if not (
        device.type == "cuda"
        and current_platform().is_nvidia
        and torch.cuda.get_device_capability(device) in ((10, 0), (10, 3), (10, 7))
        and has_optional_package("cutlass", "cutlass.cute", "tvm_ffi")
    ):
        return False
    from cutlass.utils.hardware_info import HardwareInfo
    from tokenspeed_kernel.thirdparty.cute_dsl.mhc_boundary import CLUSTER

    with torch.cuda.device(device):
        return HardwareInfo(device.index).get_max_active_clusters(CLUSTER) > 0


def _resolve_warmed_variants(
    variants: Collection[tuple[str, bool]] | None,
) -> tuple[tuple[str, bool], ...]:
    """Validate and deduplicate requested decode boundary warmup variants."""
    if variants is None:
        return _WARMED_VARIANTS
    resolved: list[tuple[str, bool]] = []
    seen: set[tuple[str, bool]] = set()
    for item in variants:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], str)
            or not isinstance(item[1], bool)
            or item not in _WARMED_VARIANT_SET
        ):
            raise ValueError(f"Unsupported mHC decode warmup variant: {item!r}")
        if item not in seen:
            seen.add(item)
            resolved.append(item)
    if not resolved:
        raise ValueError("variants must contain at least one warmup variant")
    return tuple(resolved)


def _ensure_plans_compiled(
    device: torch.device,
    hidden: int,
    sinkhorn_iters: int,
    enable_pdl: bool,
    variants: tuple[tuple[str, bool], ...],
) -> None:
    """Compile requested mHC decode boundary variants if absent from cache."""
    missing = [
        variant
        for variant in variants
        if (device, hidden, sinkhorn_iters, enable_pdl, *variant) not in _plans
    ]
    if not missing:
        return
    from tokenspeed_kernel.thirdparty.cute_dsl import mhc_boundary

    with _compile_lock, torch.cuda.device(device):
        for quantize_mode, store_y_bf16 in missing:
            key = (
                device,
                hidden,
                sinkhorn_iters,
                enable_pdl,
                quantize_mode,
                store_y_bf16,
            )
            if key not in _plans:
                _plans[key] = tuple(
                    mhc_boundary.compile_mhc_boundary(
                        hidden,
                        sinkhorn_iters,
                        tile,
                        enable_pdl,
                        quantize_mode=quantize_mode,
                        store_y_bf16=store_y_bf16,
                    )
                    for tile in range(1, mhc_boundary.TILE + 1)
                )


@cache
def _compiled_mhc_sinkhorn(
    device: torch.device, sinkhorn_iters: int
) -> Callable[[torch.Tensor, float], None]:
    from tokenspeed_kernel.thirdparty.cute_dsl import mhc_boundary

    with torch.cuda.device(device):
        return mhc_boundary.compile_mhc_sinkhorn(sinkhorn_iters)


def prepare_mhc_decode_ffn(
    weight: torch.Tensor,
    sinkhorn_iters: int,
    *,
    overlap: bool,
    out: torch.Tensor | None,
    variants: Collection[tuple[str, bool]],
) -> tuple[torch.Tensor | None, Callable[[torch.Tensor, float], None] | None]:
    """Pack the FFN mixer and warm its boundary and optional Sinkhorn continuation.

    Args:
        weight: FP32 mixer accepted by ``prepare_mhc_decode_weight``.
        sinkhorn_iters: Total number of Sinkhorn iterations.
        overlap: Whether the FFN has an auxiliary coefficient stream.
        out: Existing packed buffer to refresh in place, or None on first use.
        variants: Reachable (quantize_mode, store_y_bf16) pairs.

    Returns:
        The packed weight and an optional in-place continuation. When present,
        run the boundary with one iteration and pass the flattened combination
        matrix and epsilon to the continuation on the coefficient stream.
    """
    split = overlap and pdl_enabled()
    # Cap valid counts at one while preserving invalid counts for validation.
    packed = prepare_mhc_decode_weight(
        weight,
        min(1, sinkhorn_iters) if split else sinkhorn_iters,
        out=out,
        variants=variants,
    )
    if packed is None or not split:
        return packed, None
    return packed, _compiled_mhc_sinkhorn(weight.device, sinkhorn_iters)


def prepare_mhc_decode_weight(
    weight: torch.Tensor,
    sinkhorn_iters: int,
    *,
    out: torch.Tensor | None,
    variants: Collection[tuple[str, bool]] | None = None,
) -> torch.Tensor | None:
    """Pack a mixer and warm the CuTe DSL decode boundary kernels.

    Compiles the requested static serving variants for tiles ``1..TILE`` so
    serving and CUDA-graph capture incur zero JIT compilations.

    Args:
        weight: FP32 mixer of shape [24, 4 * 5120] on a supported CUDA device.
        sinkhorn_iters: Positive number of Sinkhorn iterations.
        out: Packed buffer to refresh in place for CUDA Graph replay, or None
            for first-time preparation.
        variants: Optional collection of ``(quantize_mode, store_y_bf16)``
            pairs to warm. Omit (None) to warm all static serving variants.

    Returns:
        The packed buffer, or None for unsupported inputs when out is None.

    Raises:
        ValueError: If ``variants`` is empty or names an unsupported variant,
            or if ``out`` is provided for unsupported inputs or has a shape,
            dtype, or device that differs from the packed layout.
    """
    resolved_variants = _resolve_warmed_variants(variants)
    if (
        weight.shape != (24, 4 * 5120)
        or weight.dtype != torch.float32
        or sinkhorn_iters < 1
        or not _supports_device(weight.device)
    ):
        if out is not None:
            raise ValueError("The loaded mHC mixer no longer fits its captured layout")
        return None
    from tokenspeed_kernel.thirdparty.cute_dsl import mhc_boundary

    hidden = weight.shape[1] // mhc_boundary.MULT
    _ensure_plans_compiled(
        weight.device, hidden, sinkhorn_iters, pdl_enabled(), resolved_variants
    )
    packed = mhc_boundary.prepare_boundary_weight(weight)
    if out is None:
        return packed
    if (
        out.shape != packed.shape
        or out.dtype != packed.dtype
        or out.device != packed.device
    ):
        raise ValueError("The loaded mHC mixer no longer fits its captured layout")
    out.copy_(packed)
    return out


def _validate_decode_boundary_mode(
    quantize_mode: str,
    store_y_bf16: bool,
    y_fp8_out: torch.Tensor | None,
    y_routed_sf_out: torch.Tensor | None,
    y_shared_sf_out: torch.Tensor | None,
    shared_sf_block_m: int | None,
) -> None:
    """Validate quantize mode, BF16 store toggle, and staging arguments."""
    if quantize_mode not in _QUANTIZE_MODES:
        raise ValueError(f"Unsupported mHC decode quantize_mode: {quantize_mode!r}")
    if quantize_mode == "none" and not store_y_bf16:
        raise ValueError("store_y_bf16=False requires FP8 quantization")
    targets = (y_fp8_out, y_routed_sf_out, y_shared_sf_out, shared_sf_block_m)
    if quantize_mode == "mega_moe":
        if any(target is None for target in targets):
            raise ValueError(
                "quantize_mode='mega_moe' requires all MegaMoE staging destinations"
            )
        if shared_sf_block_m <= 0:
            raise ValueError("shared_sf_block_m must be positive")
    elif any(target is not None for target in targets):
        raise ValueError(
            "MegaMoE staging destinations require quantize_mode='mega_moe'"
        )


def _validate_mega_moe_destinations(
    rows: int,
    hidden: int,
    device: torch.device,
    y_fp8_out: torch.Tensor,
    y_routed_sf_out: torch.Tensor,
    y_shared_sf_out: torch.Tensor,
    shared_sf_block_m: int,
) -> None:
    """Validate shapes, dtypes, strides, alignment, and storage for MegaMoE."""
    num_sf_cols = hidden // 128
    shared_rows = ((rows + shared_sf_block_m - 1) // shared_sf_block_m) * (
        (shared_sf_block_m + 127) // 128 * 128
    )
    if (
        y_fp8_out.shape != (rows, hidden)
        or y_fp8_out.dtype != torch.float8_e4m3fn
        or not y_fp8_out.is_contiguous()
        or y_fp8_out.device != device
        or y_fp8_out.data_ptr() % 16
        or y_routed_sf_out.shape != (rows, num_sf_cols)
        or y_routed_sf_out.dtype != torch.int32
        or not y_routed_sf_out.is_contiguous()
        or y_routed_sf_out.device != device
        or y_routed_sf_out.data_ptr() % 4
        or y_shared_sf_out.shape != (rows, num_sf_cols)
        or y_shared_sf_out.dtype != torch.int32
        or y_shared_sf_out.stride(0) != 1
        or y_shared_sf_out.stride(1) < shared_rows
        or (
            y_shared_sf_out.untyped_storage().nbytes() // y_shared_sf_out.element_size()
            - y_shared_sf_out.storage_offset()
            < (num_sf_cols - 1) * y_shared_sf_out.stride(1) + shared_rows
        )
        or y_shared_sf_out.device != device
        or y_shared_sf_out.data_ptr() % 4
    ):
        raise ValueError("Invalid MegaMoE FP8 destinations for the decode mHC boundary")


def _try_mhc_decode_boundary(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_weight: torch.Tensor,
    norm_eps: float,
    *,
    quantize_mode: str,
    store_y_bf16: bool,
    y_fp8_out: torch.Tensor | None = None,
    y_routed_sf_out: torch.Tensor | None = None,
    y_shared_sf_out: torch.Tensor | None = None,
    shared_sf_block_m: int | None = None,
) -> tuple[torch.Tensor | None, ...] | None:
    """Validate inputs and dispatch the packed CuTe DSL decode mHC boundary."""
    _validate_decode_boundary_mode(
        quantize_mode,
        store_y_bf16,
        y_fp8_out,
        y_routed_sf_out,
        y_shared_sf_out,
        shared_sf_block_m,
    )
    if x.ndim != 2:
        return None
    rows, hidden = x.shape
    if rows <= 0:
        return None
    key = (
        x.device,
        hidden,
        sinkhorn_iters,
        pdl_enabled(),
        quantize_mode,
        store_y_bf16,
    )
    if key not in _plans:
        return None
    from tokenspeed_kernel.thirdparty.cute_dsl import mhc_boundary

    operands = (
        (x, (rows, hidden), torch.bfloat16),
        (residual, (rows, 4, hidden), torch.bfloat16),
        (pre, (rows, 4), torch.float32),
        (post, (rows, 4), torch.float32),
        (comb, (rows, 4, 4), torch.float32),
        (packed_weight, mhc_boundary.boundary_weight_shape(hidden), torch.int32),
        (scale, (3,), torch.float32),
        (base, (24,), torch.float32),
        (norm_weight, (hidden,), torch.bfloat16),
    )
    if any(
        t.shape != shape
        or t.dtype != dtype
        or t.device != x.device
        or not t.is_contiguous()
        or t.data_ptr() % 16
        for t, shape, dtype in operands
    ):
        return None
    if quantize_mode == "mega_moe":
        assert (
            y_fp8_out is not None
            and y_routed_sf_out is not None
            and y_shared_sf_out is not None
            and shared_sf_block_m is not None
        )
        _validate_mega_moe_destinations(
            rows,
            hidden,
            x.device,
            y_fp8_out,
            y_routed_sf_out,
            y_shared_sf_out,
            shared_sf_block_m,
        )
    mode = (
        "mhc_shifted_post_pre_norm"
        if quantize_mode == "none"
        else "mhc_shifted_post_pre_norm_quantize_fp8"
    )
    try:
        kernel = select_kernel(
            "residual",
            mode,
            _FORMAT,
            features=frozenset({"packed_decode_boundary"}),
            traits=None,
            override=None,
            solution=None,
        )
    except NoKernelFoundError:
        return None
    if quantize_mode == "none":
        return kernel(
            x,
            residual,
            pre,
            post,
            comb,
            packed_weight,
            scale,
            base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            norm_weight,
            norm_eps,
        )
    return kernel(
        x,
        residual,
        pre,
        post,
        comb,
        packed_weight,
        scale,
        base,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        norm_weight,
        norm_eps,
        quantize_mode=quantize_mode,
        store_y_bf16=store_y_bf16,
        y_fp8_out=y_fp8_out,
        y_routed_sf_out=y_routed_sf_out,
        y_shared_sf_out=y_shared_sf_out,
        shared_sf_block_m=shared_sf_block_m,
    )


def try_mhc_decode_boundary(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> tuple[torch.Tensor, ...] | None:
    """Run the BF16 CuTe DSL decode mHC boundary across arbitrary row counts.

    Updates the residual stream, applies the lagged pre-mix and RMSNorm, and
    computes the next Sinkhorn coefficients using a mixer packed by
    ``prepare_mhc_decode_weight``.

    Args:
        x: Contiguous 16-byte-aligned BF16 sublayer output ``[rows, hidden]``.
        residual: Contiguous 16-byte-aligned BF16 residual ``[rows, 4, hidden]``.
        pre: Contiguous 16-byte-aligned FP32 carried pre-mix ``[rows, 4]``.
        post: Contiguous 16-byte-aligned FP32 post-mix ``[rows, 4]``.
        comb: Contiguous 16-byte-aligned FP32 combine mix ``[rows, 4, 4]``.
        packed_weight: Packed int32 mixer from ``prepare_mhc_decode_weight``.
        scale: Contiguous 16-byte-aligned FP32 HC scales ``[3]``.
        base: Contiguous 16-byte-aligned FP32 HC biases ``[24]``.
        rms_eps: Epsilon for coefficient RMS normalization.
        hc_eps: Epsilon for pre-mix and Sinkhorn normalization.
        sinkhorn_iters: Positive number of Sinkhorn iterations.
        norm_weight: Contiguous 16-byte-aligned BF16 RMSNorm weight ``[hidden]``.
        norm_eps: Input RMSNorm epsilon.

    Returns:
        5-tuple ``(new_residual, normalized, new_pre, new_post, new_comb)``,
        or None when inputs are outside the warmed kernel contract.
    """
    return _try_mhc_decode_boundary(
        x,
        residual,
        pre,
        post,
        comb,
        packed_weight,
        scale,
        base,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        norm_weight,
        norm_eps,
        quantize_mode="none",
        store_y_bf16=True,
    )


def try_mhc_decode_boundary_quantize_fp8(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_weight: torch.Tensor,
    norm_eps: float,
    *,
    quantize_mode: str,
    store_y_bf16: bool,
    y_fp8_out: torch.Tensor | None = None,
    y_routed_sf_out: torch.Tensor | None = None,
    y_shared_sf_out: torch.Tensor | None = None,
    shared_sf_block_m: int | None = None,
) -> tuple[torch.Tensor | None, ...] | None:
    """Run the FP8 CuTe DSL decode mHC boundary across arbitrary row counts.

    Updates the residual stream, applies the lagged pre-mix and RMSNorm,
    computes the next Sinkhorn coefficients, and quantizes the BF16-rounded
    normalized input into group-32 E4M3 codes and UE8M0 scales.

    Args:
        x: Contiguous 16-byte-aligned BF16 sublayer output ``[rows, hidden]``.
        residual: Contiguous 16-byte-aligned BF16 residual ``[rows, 4, hidden]``.
        pre: Contiguous 16-byte-aligned FP32 carried pre-mix ``[rows, 4]``.
        post: Contiguous 16-byte-aligned FP32 post-mix ``[rows, 4]``.
        comb: Contiguous 16-byte-aligned FP32 combine mix ``[rows, 4, 4]``.
        packed_weight: Packed int32 mixer from ``prepare_mhc_decode_weight``.
        scale: Contiguous 16-byte-aligned FP32 HC scales ``[3]``.
        base: Contiguous 16-byte-aligned FP32 HC biases ``[24]``.
        rms_eps: Epsilon for coefficient RMS normalization.
        hc_eps: Epsilon for pre-mix and Sinkhorn normalization.
        sinkhorn_iters: Positive number of Sinkhorn iterations.
        norm_weight: Contiguous 16-byte-aligned BF16 RMSNorm weight ``[hidden]``.
        norm_eps: Input RMSNorm epsilon.
        quantize_mode: FP8 quantization mode: ``"packed"`` (allocate E4M3 codes
            and MN-major packed int32 scales) or ``"mega_moe"`` (write into
            caller MegaMoE staging buffers).
        store_y_bf16: Whether to allocate and write the BF16 normalized input.
            When False, the second returned element is None.
        y_fp8_out: Caller E4M3 codes buffer ``[rows, hidden]`` for
            ``quantize_mode="mega_moe"``.
        y_routed_sf_out: Caller row-major int32 routed scales
            ``[rows, hidden // 128]`` for ``quantize_mode="mega_moe"``.
        y_shared_sf_out: Caller MN-major int32 shared-expert scales
            ``[rows, hidden // 128]`` for ``quantize_mode="mega_moe"``.
        shared_sf_block_m: MegaMoE ``BLOCK_M`` tile height for UTCCP swizzling
            of ``y_shared_sf_out``.

    Returns:
        7-tuple ``(new_residual, normalized, new_pre, new_post, new_comb,
        y_fp8, y_sf)``, where ``y_sf`` is packed MN-major scales for
        ``"packed"`` or ``y_routed_sf_out`` for ``"mega_moe"`` and
        ``normalized`` is None when ``store_y_bf16=False``. Returns None when
        inputs are outside the warmed kernel contract.
    """
    if quantize_mode not in _FP8_QUANTIZE_MODES:
        raise ValueError(f"Unsupported FP8 mHC decode quantize_mode: {quantize_mode!r}")
    return _try_mhc_decode_boundary(
        x,
        residual,
        pre,
        post,
        comb,
        packed_weight,
        scale,
        base,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        norm_weight,
        norm_eps,
        quantize_mode=quantize_mode,
        store_y_bf16=store_y_bf16,
        y_fp8_out=y_fp8_out,
        y_routed_sf_out=y_routed_sf_out,
        y_shared_sf_out=y_shared_sf_out,
        shared_sf_block_m=shared_sf_block_m,
    )


@register_kernel(
    "residual",
    "mhc_shifted_post_pre_norm",
    name="cute_dsl_mhc_shifted_post_pre_norm",
    solution="cute_dsl",
    features={"cuda_graph", "packed_decode_boundary"},
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 7),
        vendors=frozenset({"nvidia"}),
    ),
    signatures=frozenset({_FORMAT}),
    priority=Priority.SPECIALIZED,
)
def cute_dsl_mhc_shifted_post_pre_norm(
    x,
    residual,
    pre,
    post,
    comb,
    weight,
    scale,
    base,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_weight,
    norm_eps,
):
    """Launch the BF16-only CuTe DSL decode mHC boundary kernel."""
    from tokenspeed_kernel.thirdparty.cute_dsl.mhc_boundary import boundary_tile

    rows, hidden = x.shape
    plan = _plans[x.device, hidden, sinkhorn_iters, pdl_enabled(), "none", True][
        boundary_tile(rows) - 1
    ]
    new_residual = torch.empty_like(residual)
    normalized = torch.empty_like(x)
    new_pre = torch.empty_like(pre)
    new_post = torch.empty_like(post)
    new_comb = torch.empty_like(comb)
    with torch.cuda.device(x.device):
        plan(
            x,
            residual,
            post,
            comb.view(rows, 16),
            pre,
            weight,
            scale,
            base,
            norm_weight,
            new_residual,
            normalized,
            new_pre,
            new_post,
            new_comb.view(rows, 16),
            rms_eps,
            hc_eps,
            hc_eps,
            2.0,
            norm_eps,
        )
    return new_residual, normalized, new_pre, new_post, new_comb


@register_kernel(
    "residual",
    "mhc_shifted_post_pre_norm_quantize_fp8",
    name="cute_dsl_mhc_shifted_post_pre_norm_quantize_fp8",
    solution="cute_dsl",
    features={"cuda_graph", "packed_decode_boundary"},
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 7),
        vendors=frozenset({"nvidia"}),
    ),
    signatures=frozenset({_FORMAT}),
    priority=Priority.SPECIALIZED,
)
def cute_dsl_mhc_shifted_post_pre_norm_quantize_fp8(
    x,
    residual,
    pre,
    post,
    comb,
    weight,
    scale,
    base,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_weight,
    norm_eps,
    *,
    quantize_mode: str,
    store_y_bf16: bool,
    y_fp8_out: torch.Tensor | None = None,
    y_routed_sf_out: torch.Tensor | None = None,
    y_shared_sf_out: torch.Tensor | None = None,
    shared_sf_block_m: int | None = None,
):
    """Launch the FP8-quantizing CuTe DSL decode mHC boundary kernel.

    Args:
        x: Contiguous BF16 sublayer output ``[rows, hidden]``.
        residual: Contiguous BF16 residual ``[rows, 4, hidden]``.
        pre: Contiguous FP32 carried pre-mix ``[rows, 4]``.
        post: Contiguous FP32 post-mix ``[rows, 4]``.
        comb: Contiguous FP32 combine mix ``[rows, 4, 4]``.
        weight: Packed int32 mixer from ``prepare_mhc_decode_weight``.
        scale: Contiguous FP32 HC scales ``[3]``.
        base: Contiguous FP32 HC biases ``[24]``.
        rms_eps: Epsilon for coefficient RMS normalization.
        hc_eps: Epsilon for pre-mix and Sinkhorn normalization.
        sinkhorn_iters: Positive number of Sinkhorn iterations.
        norm_weight: Contiguous BF16 RMSNorm weight ``[hidden]``.
        norm_eps: Input RMSNorm epsilon.
        quantize_mode: ``"packed"`` or ``"mega_moe"``.
        store_y_bf16: Whether to allocate and write BF16 normalized input.
        y_fp8_out: Caller E4M3 codes destination for ``"mega_moe"``.
        y_routed_sf_out: Caller routed scales destination for ``"mega_moe"``.
        y_shared_sf_out: Caller shared scales destination for ``"mega_moe"``.
        shared_sf_block_m: MegaMoE ``BLOCK_M`` tile height for ``"mega_moe"``.

    Returns:
        7-tuple ``(new_residual, normalized, new_pre, new_post, new_comb,
        y_fp8, y_sf)`` with ``normalized=None`` when ``store_y_bf16=False``.
    """
    from tokenspeed_kernel.thirdparty.cute_dsl.mhc_boundary import boundary_tile

    rows, hidden = x.shape
    plan = _plans[
        x.device,
        hidden,
        sinkhorn_iters,
        pdl_enabled(),
        quantize_mode,
        store_y_bf16,
    ][boundary_tile(rows) - 1]
    new_residual = torch.empty_like(residual)
    normalized = torch.empty_like(x) if store_y_bf16 else None
    # When store_y_bf16=False, pass x as a dead BF16 placeholder matching
    # [rows, hidden]; the compiled kernel never reads or writes layer_input.
    layer_input_arg = x if normalized is None else normalized
    new_pre = torch.empty_like(pre)
    new_post = torch.empty_like(post)
    new_comb = torch.empty_like(comb)
    if quantize_mode == "packed":
        y_fp8 = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=x.device)
        y_sf_col_stride = (rows + 3) // 4 * 4
        y_sf = torch.empty(
            (hidden // 128, y_sf_col_stride), dtype=torch.int32, device=x.device
        ).mT[:rows]
        with torch.cuda.device(x.device):
            plan(
                x,
                residual,
                post,
                comb.view(rows, 16),
                pre,
                weight,
                scale,
                base,
                norm_weight,
                new_residual,
                layer_input_arg,
                new_pre,
                new_post,
                new_comb.view(rows, 16),
                y_fp8.view(torch.uint8),
                y_sf,
                y_sf_col_stride,
                rms_eps,
                hc_eps,
                hc_eps,
                2.0,
                norm_eps,
            )
        return new_residual, normalized, new_pre, new_post, new_comb, y_fp8, y_sf
    if quantize_mode == "mega_moe":
        assert (
            y_fp8_out is not None
            and y_routed_sf_out is not None
            and y_shared_sf_out is not None
            and shared_sf_block_m is not None
        )
        with torch.cuda.device(x.device):
            plan(
                x,
                residual,
                post,
                comb.view(rows, 16),
                pre,
                weight,
                scale,
                base,
                norm_weight,
                new_residual,
                layer_input_arg,
                new_pre,
                new_post,
                new_comb.view(rows, 16),
                y_fp8_out.view(torch.uint8),
                y_routed_sf_out,
                y_shared_sf_out,
                y_shared_sf_out.stride(1),
                int(shared_sf_block_m),
                rms_eps,
                hc_eps,
                hc_eps,
                2.0,
                norm_eps,
            )
        return (
            new_residual,
            normalized,
            new_pre,
            new_post,
            new_comb,
            y_fp8_out,
            y_routed_sf_out,
        )
    raise ValueError(f"Unsupported FP8 mHC decode quantize_mode: {quantize_mode!r}")
