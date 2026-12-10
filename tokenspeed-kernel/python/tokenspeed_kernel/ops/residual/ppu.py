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

"""PPU BF16 hyperconnection mix."""

import torch
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement, PlatformInfo
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.thirdparty import sail

_PPU_HC_CAPABILITY = CapabilityRequirement(
    vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
)


def supports_ppu_hc(
    platform: PlatformInfo,
    flat: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    contiguous: bool,
) -> bool:
    """Check the native mix contract for both dispatch and explicit overrides."""
    return (
        _PPU_HC_CAPABILITY.satisfied_by(platform)
        and flat.is_cuda
        and flat.dtype == torch.bfloat16
        and hc_count == 4
        # The reference mix can use different FP32 contraction on scalar loads.
        and hidden_size % 16 == 0
        and flat.data_ptr() % 16 == 0
        and contiguous
    )


def _down_projection(normalized: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # Split-K can change BF16 rounding. Use DeepGEMM only for packed
    # projections where the reference linear layer reduces K in order.
    if (
        normalized.shape[0] >= 4096
        and weight.shape in ((264, 8192), (328, 10240))
        and weight.data_ptr() % 16 == 0
        and sail.available()
    ):
        return sail.bf16_mm(normalized, weight)
    return torch.nn.functional.linear(normalized, weight)


@register_kernel(
    "residual",
    "hyperconnection_mix",
    name="ppu_fused_gated_residual_mix",
    solution="ppu",
    capability=_PPU_HC_CAPABILITY,
    signatures=format_signatures(
        ("normalized", "projection_weight", "up_weight"), "dense", {torch.bfloat16}
    ),
    traits={
        "hc_count": frozenset({4}),
        "ppu_hc_supported": frozenset({True}),
        "contiguous": frozenset({True}),
    },
    priority=Priority.SPECIALIZED,
)
def ppu_fused_gated_residual_mix(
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
) -> tuple[torch.Tensor, torch.Tensor | None]:
    from tokenspeed_kernel.ops.residual.triton import _launch_projection_epilogue
    from tokenspeed_kernel_ppu.ops.residual.ordered_projection import gated_residual_mix

    # Only PDL producers and packed GEMMs use these optional hints.
    del weights_independent, packed_up_weight
    return gated_residual_mix(
        normalized,
        projection_weight,
        up_weight,
        hc_count,
        hidden_size,
        lowrank,
        projection_rows,
        projection_scale,
        warming_up=is_warming_up(),
        down_projection=_down_projection,
        projection_epilogue=_launch_projection_epilogue,
    )
