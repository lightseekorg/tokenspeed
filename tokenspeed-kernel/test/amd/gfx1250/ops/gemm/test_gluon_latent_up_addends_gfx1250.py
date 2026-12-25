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

"""Check masked rows and both BF16 additions in the latent up projection."""

import pytest
import torch
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (  # noqa: E402
    gluon_wmma_tdm_add3_gfx1250,
)


@pytest.mark.parametrize("rows", [8, 64, 65, 78, 97, 127, 128, 129])
def test_latent_up_addends(rows):
    # Two nonzero terms make the exact dot product independent of how the
    # kernel partitions K. Use different row strides for the two addends.
    k, n = 3584, 7168
    rng = torch.Generator(device="cuda").manual_seed(rows)

    def values(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=rng)

    weights = torch.zeros((n, k), dtype=torch.bfloat16, device="cuda")
    weights[:, :2] = values(n, 2)
    x = values(rows, k)
    a = values(rows, n + 7)[:, 1 : n + 1]
    b = values(rows, n + 15)[:, 3 : n + 3]
    product = x[:, :1].float() * weights[None, :, 0].float()
    product += x[:, 1:2].float() * weights[None, :, 1].float()
    for _ in range(2):
        expected = (product.bfloat16() + a) + b
        actual = gluon_wmma_tdm_add3_gfx1250(x, weights, a, b)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        a, b = b, a
