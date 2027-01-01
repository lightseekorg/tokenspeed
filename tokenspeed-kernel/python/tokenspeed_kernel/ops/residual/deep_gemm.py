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

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.ops.residual.triton import (
    _mhc_mixes_impl,
    _mhc_pre_impl,
    mhc_pre_mix_hc4,
)
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
    prepare_cuda_toolkit_env,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

platform = current_platform()


def mega_mhc_eligible(
    x, residual, pre, post, comb, weight, scale, base, sinkhorn_iters, norm_weight
):
    """Check the native shifted kernel contract without launching GPU work."""
    if platform.is_nvidia and platform.arch_version.major == 10 and x.is_cuda:
        max_tokens = 1 << 20
    elif platform.is_ascend_950 and x.device.type == "npu":
        max_tokens = (1 << 31) - 1
    else:
        return False
    if not (
        x.ndim == 2
        and 0 < x.shape[0] <= max_tokens
        and x.shape[1] > 0
        and x.shape[1] % 1024 == 0
        and sinkhorn_iters >= 1
    ):
        return False
    tokens, hidden = x.shape
    tensors = (
        (x, (tokens, hidden), torch.bfloat16),
        (residual, (tokens, 4, hidden), torch.bfloat16),
        (pre, (tokens, 4), torch.float32),
        (post, (tokens, 4), torch.float32),
        (comb, (tokens, 4, 4), torch.float32),
        (weight, (24, 4 * hidden), torch.float32),
        (scale, (3,), torch.float32),
        (base, (24,), torch.float32),
        (norm_weight, (hidden,), torch.bfloat16),
    )
    if any(
        t.shape != shape
        or t.dtype != dtype
        or t.device != x.device
        or not t.is_contiguous()
        for t, shape, dtype in tensors
    ):
        return False
    if x.device.type == "npu":
        return has_optional_package("deep_gemm")
    from tokenspeed_kernel.thirdparty.cuda.mega_mhc import is_mega_mhc_available

    return is_mega_mhc_available()


def mega_mhc_direct_staging_eligible() -> bool:
    """Whether the installed DeepGEMM writes MegaMoE's staging buffers."""
    if not (platform.is_nvidia and platform.arch_version.major == 10):
        return False
    from tokenspeed_kernel.thirdparty.cuda.mega_mhc import (
        is_mega_mhc_direct_staging_available,
    )

    return is_mega_mhc_direct_staging_available()


def mega_mhc_optional_y_bf16_eligible() -> bool:
    """Whether the installed DeepGEMM mega_mhc accepts ``y_bf16=None``."""
    if not (platform.is_nvidia and platform.arch_version.major == 10):
        return False
    from tokenspeed_kernel.thirdparty.cuda.mega_mhc import (
        is_mega_mhc_optional_y_bf16_available,
    )

    return is_mega_mhc_optional_y_bf16_available()


@register_kernel(
    "residual",
    "mhc_shifted_post_pre_norm",
    name="deep_gemm_mhc_shifted_post_pre_norm",
    solution="deep_gemm",
    features={"canonical_mhc_boundary"},
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 9),
        vendors=frozenset({"nvidia"}),
    ),
    signatures=frozenset(
        {format_signature(residual=dense_tensor_format(torch.bfloat16))}
    ),
    priority=Priority.PERFORMANT,
)
def deep_gemm_mhc_shifted_post_pre_norm(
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
    from tokenspeed_kernel.thirdparty.cuda.mega_mhc import shifted_post_pre_norm

    return shifted_post_pre_norm(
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
    )


@register_kernel(
    "residual",
    "mhc_shifted_post_pre_norm_quantize_fp8",
    name="deep_gemm_mhc_shifted_post_pre_norm_quantize_fp8",
    solution="deep_gemm",
    features={"canonical_mhc_boundary", "optional_y_bf16"},
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 9),
        vendors=frozenset({"nvidia"}),
    ),
    signatures=frozenset(
        {format_signature(residual=dense_tensor_format(torch.bfloat16))}
    ),
    priority=Priority.PERFORMANT,
)
def deep_gemm_mhc_shifted_post_pre_norm_quantize_fp8(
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
    store_y_bf16: bool,
    y_fp8_out=None,
    y_routed_sf_out=None,
    y_shared_sf_out=None,
    shared_sf_block_m=None,
):
    """Run DeepGEMM MegaMHC shifted join with FP8 quantization.

    Args:
        x: Contiguous BF16 sublayer output ``[T, H]``.
        residual: Contiguous BF16 residual streams ``[T, 4, H]``.
        pre: Contiguous FP32 carried pre-mix ``[T, 4]``.
        post: Contiguous FP32 post-mix ``[T, 4]``.
        comb: Contiguous FP32 combine mix ``[T, 4, 4]``.
        weight: Contiguous FP32 mixer projection ``[24, 4 * H]``.
        scale: Contiguous FP32 HC scales ``[3]``.
        base: Contiguous FP32 HC biases ``[24]``.
        rms_eps: Epsilon for coefficient RMS normalization.
        hc_eps: Epsilon for pre-mix and Sinkhorn normalization.
        sinkhorn_iters: Positive number of Sinkhorn iterations.
        norm_weight: Contiguous BF16 RMSNorm weight ``[H]``.
        norm_eps: Input RMSNorm epsilon.
        store_y_bf16: Whether to allocate and write BF16 normalized input.
        y_fp8_out: Optional MegaMoE E4M3 codes destination.
        y_routed_sf_out: Optional MegaMoE routed scales destination.
        y_shared_sf_out: Optional MegaMoE shared scales destination.
        shared_sf_block_m: Optional MegaMoE ``BLOCK_M`` tile height.

    Returns:
        7-tuple ``(new_residual, y, new_pre, new_post, new_comb, y_fp8, y_sf)``
        with ``y=None`` when ``store_y_bf16=False``.
    """
    from tokenspeed_kernel.thirdparty.cuda.mega_mhc import (
        shifted_post_pre_norm_quantize_fp8,
    )

    return shifted_post_pre_norm_quantize_fp8(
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
        store_y_bf16=store_y_bf16,
        y_fp8_out=y_fp8_out,
        y_routed_sf_out=y_routed_sf_out,
        y_shared_sf_out=y_shared_sf_out,
        shared_sf_block_m=shared_sf_block_m,
    )


if platform.is_hopper_plus and has_optional_package("deep_gemm"):
    prepare_cuda_toolkit_env()
    from deep_gemm import (
        get_pdl,
        set_pdl,
        tf32_hc_prenorm_gemm,
    )
    from tokenspeed_kernel.thirdparty.cuda.mhc import mhc_big_fuse

    @register_kernel(
        "residual",
        "mhc_pre",
        name="deep_gemm_mhc_pre",
        solution="deep_gemm",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 0),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    residual=dense_tensor_format(torch.bfloat16),
                    fn=dense_tensor_format(torch.float32),
                    hc_scale=dense_tensor_format(torch.float32),
                    hc_base=dense_tensor_format(torch.float32),
                )
            }
        ),
        priority=Priority.PERFORMANT,
    )
    def deep_gemm_mhc_pre(
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        norm_weight: torch.Tensor | None,
        norm_eps: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run mHC pre-mapping with DeepGEMM prenorm and Triton mixing."""
        if get_pdl() != pdl_enabled():
            set_pdl(pdl_enabled())
        return _mhc_pre_impl(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            tf32_hc_prenorm_gemm,
            pre_reduce_apply_impl=mhc_big_fuse,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
        )

    @register_kernel(
        "residual",
        "mhc_mixes",
        name="deep_gemm_mhc_mixes",
        solution="deep_gemm",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 0),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset(
            {format_signature(residual=dense_tensor_format(torch.bfloat16))}
        ),
        priority=Priority.PERFORMANT,
    )
    def deep_gemm_mhc_mixes(
        residual, weight, scale, base, rms_eps, hc_eps, sinkhorn_iters
    ):
        if get_pdl() != pdl_enabled():
            set_pdl(pdl_enabled())
        return _mhc_mixes_impl(
            residual,
            weight,
            scale,
            base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            tf32_hc_prenorm_gemm,
            mhc_pre_mix_hc4,
        )


if platform.is_ascend_950 and has_optional_package("deep_gemm"):
    for mode in ("mhc_shifted_post_pre_norm", "mhc_shifted_post_pre_norm_quantize_fp8"):
        name = f"ascend_{mode}"
        register_kernel(
            "residual",
            mode,
            name=name,
            features=(
                {"canonical_mhc_boundary", "routed_fp8_output"}
                if mode.endswith("quantize_fp8")
                else {"canonical_mhc_boundary"}
            ),
            solution="deep_gemm",
            capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
            signatures=frozenset(
                {format_signature(residual=dense_tensor_format(torch.bfloat16))}
            ),
            priority=Priority.PERFORMANT,
        )(ImportRef("tokenspeed_kernel_npu.ops.mhc", name))
