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


"""V4.1 grouped and dense FP8 output projections on Ascend 950."""

import pytest
import torch

pytest.importorskip("torch_npu")
pytest.importorskip("deep_gemm")

from tokenspeed_kernel.ops.gemm import (
    fp8_projection,
    grouped_fp8_projection,
    grouped_fp8_projection_quantize_fp8,
    prepare_fp8_projection,
    prepare_grouped_fp8_projection,
    quantize_grouped_fp8_projection_input,
)
from tokenspeed_kernel.platform import current_platform


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
@pytest.mark.parametrize("tokens", [0, 1, 37, 128])
def test_grouped_fp8_projection_pair(tokens):
    # One nonzero per weight row makes every accumulator exact. Scaling by
    # powers of two makes the FP8 outputs of both projections exact as well.
    groups, width = 2, 256
    fp8 = torch.float8_e4m3fn
    pattern = torch.tensor([0, 1, -2, 4, -8, 16, -32, 64], dtype=torch.bfloat16)
    x = pattern.repeat(tokens, groups, width // 8)
    if tokens:
        x[:, 0, :32] = 0
    a = torch.eye(width).repeat(groups, 1).to(fp8).npu()
    # wo_b selects the second group in reverse channel order.
    b = (
        torch.cat((torch.zeros(width, width), torch.eye(width).flip(0)), dim=1)
        .to(fp8)
        .npu()
    )
    sa = torch.full((groups * width, width // 32), 127, dtype=torch.uint8, device="npu")
    sb = torch.full((width, groups * width // 32), 126, dtype=torch.uint8, device="npu")
    aw = prepare_grouped_fp8_projection(a, sa, groups)
    bw = prepare_fp8_projection(b, sb, upstream_scales=aw)
    assert aw.data_ptr() == sa.data_ptr() and bw.data_ptr() == sb.data_ptr()
    codes, scales = quantize_grouped_fp8_projection_input(x.npu())
    if tokens:
        assert scales.cpu().contiguous().view(torch.uint8)[0, 0, 0].item() == 105
    a = a.view(groups, width, width)
    # The packed views must see changes to the checkpoint's canonical scales.
    for exponent in (127, 128, 126):
        sa.fill_(exponent)
        expected = x * (2.0 ** (exponent - 127))
        projected = grouped_fp8_projection(codes, scales, a, aw, None)
        torch.testing.assert_close(projected.cpu(), expected, rtol=0, atol=0)
        z, sf = grouped_fp8_projection_quantize_fp8(codes, scales, a, aw)
        storage = torch.zeros((tokens, width + 2), dtype=torch.bfloat16, device="npu")
        target = storage[:, 1:-1]
        actual = fp8_projection(z, sf, b, bw, target)
        assert actual is target
        torch.testing.assert_close(
            actual.cpu(), expected[:, 1].flip(-1) * 0.5, rtol=0, atol=0
        )
        assert not storage[:, [0, -1]].cpu().any()
