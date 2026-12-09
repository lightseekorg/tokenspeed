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

"""Registration shims for AMD Gluon quantization kernels."""

from __future__ import annotations

import torch
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

if current_platform().is_amd:
    from tokenspeed_kernel.ops.quantization.triton import (
        triton_rmsnorm_fp8_group32_ue8m0,
    )
    from tokenspeed_kernel_amd.ops.gfx950.quantization import (
        launch_gluon_quantize_fp8_group32_ue8m0_gfx950,
        launch_gluon_rmsnorm_fp8_group32_ue8m0_gfx950,
        launch_gluon_silu_and_mul_fp8_group32_ue8m0_gfx950,
        launch_gluon_silu_and_mul_fp8_group128_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.quantization import (
        launch_gluon_quantize_fp8_group32_ue8m0_gfx1250,
    )

    # Bit-exact with ``triton_quantize_fp8_group32_ue8m0`` (the V4.1 reference
    # rounding, which differs from generic MXFP8 quantizers).
    @register_kernel(
        "quantization",
        "fp8_with_scale",
        name="gluon_quantize_fp8_group32_ue8m0_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures("x", "dense", {torch.bfloat16, torch.float16}),
        traits={
            "granularity": frozenset({"token_group_32"}),
            "scale_encoding": frozenset({"ue8m0"}),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_quantize_fp8_group32_ue8m0_gfx950(
        x: torch.Tensor,
        granularity: str,
        group_size: int,
        scale_encoding: str,
        enable_pdl: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize group-32 E4M3 data with UE8M0 scales, matching V4.1 act_quant.

        Args:
            x: [M,K] floating input with contiguous K divisible by 32.
            granularity: Must be ``token_group``.
            group_size: Must be 32.
            scale_encoding: Must be ``ue8m0``.
            enable_pdl: Must be False; this kernel has no PDL.

        Returns:
            FP8 [M,K] data and uint8 UE8M0 [M,K/32] scales.
        """
        if (
            granularity != "token_group"
            or group_size != 32
            or scale_encoding != "ue8m0"
        ):
            raise ValueError(
                "gfx950 FP8 quantization requires token_group, group_size=32, ue8m0"
            )
        if enable_pdl:
            raise ValueError("gfx950 FP8 group-32 quantization does not support PDL")
        return launch_gluon_quantize_fp8_group32_ue8m0_gfx950(x)

    @register_kernel(
        "quantization",
        "silu_and_mul_fp8_group128",
        name="gluon_silu_and_mul_fp8_group128_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        traits={},
        priority=Priority.SPECIALIZED,
    )
    def gluon_silu_and_mul_fp8_group128_gfx950(
        x: torch.Tensor, limit: float | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """SwiGLU and group-128 E4M3 quantization with FP32 scales in one launch."""
        return launch_gluon_silu_and_mul_fp8_group128_gfx950(x, limit)

    @register_kernel(
        "quantization",
        "silu_and_mul_fp8_group32_ue8m0",
        name="gluon_silu_and_mul_fp8_group32_ue8m0_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        traits={},
        priority=Priority.SPECIALIZED,
    )
    def gluon_silu_and_mul_fp8_group32_ue8m0_gfx950(
        x: torch.Tensor, limit: float | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """SwiGLU and group-32 E4M3 quantization with UE8M0 scales in one launch.

        Args:
            x: BF16 ``[M, 2 * I]`` rows, gate columns then up columns, with a
                contiguous last axis and ``I`` divisible by 32.
            limit: Positive SwiGLU clamp (``min(gate, limit)``,
                ``clamp(up, -limit, limit)``), or None for no clamp.

        Returns:
            E4M3 codes ``[M, I]`` of silu(gate) * up, and uint8 UE8M0 scales
            ``[M, I / 32]``: one biased exponent per 32 consecutive codes.
        """
        return launch_gluon_silu_and_mul_fp8_group32_ue8m0_gfx950(x, limit)

    @register_kernel(
        "quantization",
        "rmsnorm_fp8_group32_ue8m0",
        name="gluon_rmsnorm_fp8_group32_ue8m0_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        traits={},
        priority=Priority.SPECIALIZED,
    )
    def gluon_rmsnorm_fp8_group32_ue8m0_gfx950(
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        scale_layout: str,
        return_normalized: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """RMSNorm and group-32 E4M3 quantization with canonical UE8M0 scales.

        The swizzled and packed scale layouts, which gfx950 GEMMs do not read,
        keep the Triton kernel.

        Args:
            x: BF16 ``[M, K]`` rows with a contiguous last axis, K divisible
                by 32.
            weight: Contiguous BF16 ``[K]`` RMSNorm weight.
            eps: Positive epsilon added to the row mean square.
            scale_layout: ``"canonical"`` runs the Gluon kernel;
                ``"swizzled"`` and ``"packed"`` go to the Triton kernel.
            return_normalized: Whether to write and return the BF16
                normalized rows; when False, None takes their slot.

        Returns:
            BF16 normalized rows ``[M, K]`` (or None), their E4M3 codes ``[M, K]``, and
            the UE8M0 scales of each 32 codes in ``scale_layout``: uint8
            ``[M, K / 32]`` when canonical.
        """
        if scale_layout != "canonical":
            return triton_rmsnorm_fp8_group32_ue8m0(
                x,
                weight,
                eps,
                scale_layout=scale_layout,
                return_normalized=return_normalized,
            )
        if (
            x.ndim != 2
            or x.dtype != torch.bfloat16
            or x.shape[1] % 32
            or x.stride(1) != 1
            or weight.shape != (x.shape[1],)
            or not weight.is_contiguous()
            or weight.dtype != x.dtype
        ):
            raise ValueError(
                "Expected BF16 [M,K] input and [K] weight, K divisible by 32"
            )
        if eps <= 0:
            raise ValueError("RMSNorm epsilon must be positive")
        return launch_gluon_rmsnorm_fp8_group32_ue8m0_gfx950(
            x, weight, eps, return_normalized
        )

    @register_kernel(
        "quantization",
        "fp8_with_scale",
        name="gluon_quantize_fp8_group32_ue8m0_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures("x", "dense", {torch.bfloat16, torch.float16}),
        traits={
            "granularity": frozenset({"token_group_32"}),
            "scale_encoding": frozenset({"ue8m0"}),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_quantize_fp8_group32_ue8m0_gfx1250(
        x: torch.Tensor,
        granularity: str,
        group_size: int,
        scale_encoding: str,
        enable_pdl: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize group-32 E4M3 data with UE8M0 scales, matching V4.1 act_quant.

        Args:
            x: [M,K] BF16/FP16 input with contiguous K divisible by 32.
            granularity: Must be ``token_group``.
            group_size: Must be 32.
            scale_encoding: Must be ``ue8m0``.
            enable_pdl: Must be False; this kernel has no PDL.

        Returns:
            FP8 [M,K] data and uint8 UE8M0 [M,K/32] scales, bit-identical to
            ``triton_quantize_fp8_group32_ue8m0``.
        """
        if (
            granularity != "token_group"
            or group_size != 32
            or scale_encoding != "ue8m0"
        ):
            raise ValueError(
                "gluon_quantize_fp8_group32_ue8m0_gfx1250 requires token_group "
                "granularity, group_size 32 and ue8m0 scales"
            )
        if enable_pdl:
            raise ValueError("gfx1250 FP8 group-32 quantization does not support PDL")
        return launch_gluon_quantize_fp8_group32_ue8m0_gfx1250(x)
