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

"""Ascend RMSNorm and FP8 activation quantization."""

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.platform import CapabilityRequirement, current_platform
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

if current_platform().is_ascend_950 and has_optional_package("tile_kernels"):
    register_kernel(
        "quantization",
        "rmsnorm_fp8_group32_ue8m0",
        name="ascend_tile_rmsnorm_fp8_group32",
        solution="tile_kernels",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        traits={"ascend_tile_norm_geometry": frozenset({True})},
        priority=Priority.PERFORMANT,
    )(
        ImportRef(
            "tokenspeed_kernel.thirdparty.ascend.tile_kernels",
            "ascend_tile_rmsnorm_fp8_group32",
        )
    )
