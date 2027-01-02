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

import pytest
import torch

pytest.importorskip("torch_npu")

from tokenspeed_kernel.ops.residual import normalized_dot_gate


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an NPU")
@pytest.mark.parametrize("rows", [8, 512])
def test_gate_reference_and_replay(rows):
    hidden, channels, eps = 5120, 4, 1e-20
    generator = torch.Generator().manual_seed(42)

    def rand(*shape):
        return torch.randn(shape, generator=generator, dtype=torch.bfloat16)

    h = rand(rows, channels, hidden)
    kv = rand(rows, (channels + 1) * hidden)
    qw, kw = rand(channels, hidden), rand(channels, hidden)
    mask = torch.arange(rows) % 5 != 0
    args = [x.npu() for x in (h, kv, qw, kw, mask)]
    eager = normalized_dot_gate(*args, eps)
    key, value = kv.float().split([channels * hidden, hidden], dim=-1)
    key = key.reshape_as(h)
    x = h.float()
    rstd = torch.rsqrt(x.square().mean(-1) + eps) * torch.rsqrt(
        key.square().mean(-1) + eps
    )
    dot = (x * (qw.float() * kw.float()) * key).sum(-1) * rstd * hidden**-0.5
    gate = torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot).sigmoid()
    expected = (
        x + gate.masked_fill(~mask[:, None], 0)[:, :, None] * value[:, None]
    ).bfloat16()
    torch.testing.assert_close(eager.cpu(), expected, atol=0.008, rtol=0.008)
    torch.testing.assert_close(eager.cpu()[~mask], h[~mask], atol=0, rtol=0)

    capture = torch.npu.NPUGraph()
    with torch.npu.graph(capture):
        out = normalized_dot_gate(*args, eps)
    for scale in (0.5, -0.75, 1.0):
        args[0].copy_(h * scale)
        eager = normalized_dot_gate(*args, eps)
        capture.replay()
        torch.testing.assert_close(out.cpu(), eager.cpu(), atol=0, rtol=0)


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an NPU")
def test_gate_triton_npu_chunked_grid_above_65535():
    """Verify NPU Triton chunking when tokens * hc exceeds 65,535 programs."""
    # Non-128-multiple hidden width selects the portable Triton kernel rather
    # than the TileKernels path, and 16,400 * 4 = 65,600 crosses the 65,535 cap.
    rows, channels, hidden, eps = 16400, 4, 96, 1e-20
    generator = torch.Generator().manual_seed(7)

    def rand(*shape):
        return torch.randn(shape, generator=generator, dtype=torch.bfloat16)

    h = rand(rows, channels, hidden)
    kv = rand(rows, (channels + 1) * hidden)
    qw, kw = rand(channels, hidden), rand(channels, hidden)
    mask = torch.arange(rows) % 5 != 0
    args = [x.npu() for x in (h, kv, qw, kw, mask)]
    got = normalized_dot_gate(*args, eps).cpu()
    key, value = kv.float().split([channels * hidden, hidden], dim=-1)
    key = key.reshape_as(h)
    x = h.float()
    rstd = torch.rsqrt(x.square().mean(-1) + eps) * torch.rsqrt(
        key.square().mean(-1) + eps
    )
    dot = (x * (qw.float() * kw.float()) * key).sum(-1) * rstd * hidden**-0.5
    gate = torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot).sigmoid()
    expected = (
        x + gate.masked_fill(~mask[:, None], 0)[:, :, None] * value[:, None]
    ).bfloat16()
    torch.testing.assert_close(got, expected, atol=0.008, rtol=0.008)
    torch.testing.assert_close(got[~mask], h[~mask], atol=0, rtol=0)
