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

"""Unsupported block-scaled routes must fail before NPU execution."""

import pytest
import torch
from tokenspeed_kernel.ops.moe.block_scaled import block_scaled_moe_routes_plan
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

pytestmark = pytest.mark.skipif(not current_platform().is_npu, reason="requires Ascend")


@pytest.mark.parametrize("solution", [None, "triton", "torch"])
def test_npu_routes_plan_rejects_unsupported_execution(solution):
    with pytest.raises(NotImplementedError, match="not supported on NPU"):
        block_scaled_moe_routes_plan(
            formats=("nvfp4", "mxfp8"),
            hidden=64,
            intermediate=32,
            device=torch.device("npu"),
            solution=solution,
        )


def test_npu_rejects_mxfp8_routing_at_selection():
    with pytest.raises(NoKernelFoundError):
        select_kernel(
            "moe",
            "mxfp8_quantize_routing",
            format_signature(x=dense_tensor_format(torch.bfloat16)),
        )
