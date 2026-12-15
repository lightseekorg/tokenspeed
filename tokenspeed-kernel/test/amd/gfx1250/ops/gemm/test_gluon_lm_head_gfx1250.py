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

"""Kimi-K3's TP8 LM head at 17-64 decode rows on gfx1250."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.gemm import torch_mm
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.lm_head import (  # noqa: E402
    K3_LM_HEAD_SHAPE,
    gluon_lm_head_gfx1250,
)

_VOCAB, _HIDDEN = K3_LM_HEAD_SHAPE


@pytest.fixture(scope="module")
def weight() -> torch.Tensor:
    torch.manual_seed(20480)
    return torch.randn(_VOCAB, _HIDDEN, device="cuda", dtype=torch.bfloat16)


def _hidden(rows: int) -> torch.Tensor:
    torch.manual_seed(rows)
    return (
        torch.randn(rows, _HIDDEN, device="cuda", dtype=torch.bfloat16) / _HIDDEN**0.5
    )


@pytest.mark.parametrize("rows", [17, 48, 64])
def test_lm_head_rounds_each_logit_once_and_repeats(weight, rows: int) -> None:
    hidden = _hidden(rows)
    logits = gluon_lm_head_gfx1250(hidden, weight)
    expected = torch_mm(hidden.double(), weight.double(), None, None, torch.float64)
    assert logits.dtype == torch.bfloat16 and logits.shape == (rows, _VOCAB)
    # One BF16 rounding of an FP32 sum: half an ulp is 2**-9 relative.
    torch.testing.assert_close(logits.double(), expected, atol=2e-4, rtol=2**-8)
    assert torch.equal(gluon_lm_head_gfx1250(hidden, weight), logits)
