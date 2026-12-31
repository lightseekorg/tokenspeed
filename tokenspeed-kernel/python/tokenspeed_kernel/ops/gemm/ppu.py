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

"""Register the T-HEAD per-channel FP8 GEMM."""

from functools import partial

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import ScaleFormat, format_signatures
from tokenspeed_kernel.workspace import persistent_workspace_region

_PPU_15 = CapabilityRequirement(
    vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
)

ppu_mm_fp8_channel = register_kernel(
    "gemm",
    "mm",
    name="ppu_mm_fp8_channel",
    solution="ppu",
    capability=_PPU_15,
    signatures=format_signatures(
        ("a", "b"),
        "scaled-fp8",
        {torch.float8_e4m3fn},
        scale=ScaleFormat(storage_dtype=torch.float32, granularity="channel"),
    ),
    traits={
        "a_inner_stride_one": frozenset({True}),
        "a_contiguous": frozenset({True}),
        "b_inner_stride_one": frozenset({False}),
        "b_t_contiguous": frozenset({True}),
        "b_layout": frozenset({"KN"}),
        "out_dtype": frozenset({torch.bfloat16}),
        "out_contiguous": frozenset({True}),
        "has_alpha": frozenset({False}),
        "a_scales_per_row": frozenset({True}),
        "b_scales_per_channel": frozenset({True}),
    },
    features={"cuda_graph"},
    availability=partial(has_optional_package, "deep_gemm"),
    priority=Priority.PERFORMANT,
)(
    partial(
        ImportRef("tokenspeed_kernel_ppu.ops.gemm.fp8", "ppu_mm_fp8_channel"),
        workspace_region=persistent_workspace_region,
    )
)
