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

import os
import sys

import pytest
import torch

from tokenspeed.runtime.layers.dense import UnquantizedLinearMethod

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")


@torch.no_grad()
@pytest.mark.parametrize("rows", [1, 4, 96, 300])
@pytest.mark.parametrize("use_bias", [False, True])
def test_apply_into_writes_the_result_of_apply(rows: int, use_bias: bool) -> None:
    """A destination (such as producer-direct all-reduce memory) receives the
    bits ``apply`` returns, with no staging copy in between. A biased GEMM
    selected for a destination may add the bias after its own rounding: within
    one BF16 step then."""
    torch.manual_seed(rows)
    layer = torch.nn.Linear(
        2048, 4096, bias=use_bias, device="cuda", dtype=torch.bfloat16
    )
    inputs = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16)
    method = UnquantizedLinearMethod()
    out = torch.full((rows, 4096), float("nan"), device="cuda").bfloat16()

    expected = method.apply(layer, inputs, layer.bias)
    actual = method.apply_into(layer, inputs, layer.bias, None, torch.bfloat16, out)

    assert actual is out
    if use_bias:
        torch.testing.assert_close(out, expected, rtol=2**-7, atol=2**-7)
    else:
        assert torch.equal(out, expected)


def test_apply_into_takes_no_activation_scales() -> None:
    layer = torch.nn.Linear(256, 128, bias=False, dtype=torch.bfloat16)
    inputs = torch.zeros(2, 256, dtype=torch.bfloat16)
    out = torch.empty(2, 128, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="no activation scales"):
        UnquantizedLinearMethod().apply_into(
            layer, inputs, None, torch.ones(2, 2), torch.bfloat16, out
        )
