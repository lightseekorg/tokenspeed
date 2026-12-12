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


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
def test_fused_grouped_output_projection():
    from tokenspeed_kernel.ops.gemm import plan_grouped_fp8_output_projection

    groups, rank, width, hidden = 8, 1024, 4096, 5120
    f8 = torch.float8_e4m3fn

    def selector(rows, cols):
        # Each weight row selects one column. Build the raw E4M3 bytes so that
        # the check covers every group while keeping all accumulations exact.
        data = torch.zeros(rows, cols, dtype=torch.uint8)
        data[torch.arange(rows), (torch.arange(rows) * 17 + 31) % cols] = 0x38
        return data.npu().view(f8)

    a = selector(groups * rank, width).view(groups, rank, width)
    b = selector(hidden, groups * rank)

    def scales(shape):
        raw = (torch.arange(shape[-1]) % 3 + 126).to(torch.uint8).expand(*shape)
        return (
            raw.contiguous()
            .view(torch.int16)
            .transpose(-1, -2)
            .contiguous()
            .npu()
            .transpose(-1, -2)
        )

    sa = scales((groups, rank, width // 32))
    sb = scales((hidden, groups * rank // 32))
    plan = plan_grouped_fp8_output_projection(a, b)
    assert plan is not None
    for tokens in (1, 17, 256):
        generator = torch.Generator().manual_seed(tokens)
        x = (
            torch.randint(-8, 9, (tokens, groups, width), generator=generator)
            .bfloat16()
            .npu()
        )
        codes, sx = quantize_grouped_fp8_projection_input(x)
        sx = sx.permute(1, 2, 0).contiguous().permute(2, 0, 1)
        z, sz = grouped_fp8_projection_quantize_fp8(codes, sx, a, sa)
        expected = fp8_projection(z, sz, b, sb, None)
        actual = plan.kernel(codes, sx, a, sa, b, sb)
        assert actual is not None
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
