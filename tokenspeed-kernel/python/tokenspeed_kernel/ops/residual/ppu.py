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

from functools import partial

import torch
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.workspace import persistent_workspace_region

HC_CAPABILITY = CapabilityRequirement(
    vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
)

ppu_fused_gated_residual_mix = register_kernel(
    "residual",
    "hyperconnection_mix",
    name="ppu_fused_gated_residual_mix",
    solution="ppu",
    capability=HC_CAPABILITY,
    signatures=format_signatures(
        ("normalized", "projection_weight", "up_weight"), "dense", {torch.bfloat16}
    ),
    traits={
        "hc_count": frozenset({4}),
        "ppu_hc_supported": frozenset({True}),
        "contiguous": frozenset({True}),
    },
    priority=Priority.SPECIALIZED,
)(
    partial(
        ImportRef(
            "tokenspeed_kernel_ppu.ops.residual.ordered_projection",
            "gated_residual_mix",
        ),
        is_warming_up=is_warming_up,
        workspace_region=persistent_workspace_region,
    )
)
