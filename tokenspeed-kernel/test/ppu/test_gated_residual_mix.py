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
from tokenspeed_kernel.ops.residual.ppu import _down_projection
from tokenspeed_kernel.platform import ArchVersion, current_platform

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU")


@pytest.mark.parametrize("hidden,rank", [(2048, 256), (2560, 320)])
def test_prefill_down_projection_matches_linear(hidden, rank):
    if current_platform().arch_version < ArchVersion(1, 5):
        pytest.skip("requires PPU 1.5 or newer")
    pytest.importorskip("deep_gemm")
    torch.manual_seed(573)
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    x = torch.randn(4097, 4 * hidden, **opts)
    weight = torch.randn(rank + 8, 4 * hidden, **opts) * 0.01
    _down_projection(x, weight)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        out = _down_projection(x, weight)
    assert "aten::linear" not in {event.key for event in profile.key_averages()}
    torch.testing.assert_close(
        out, torch.nn.functional.linear(x, weight), atol=0, rtol=0
    )
