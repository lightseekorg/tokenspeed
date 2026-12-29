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

"""PPU row-count specializations must not compile on the first live request."""

import pytest
import torch
from tokenspeed_kernel.ops.quantization.triton import (
    _fp8_token_quantize_kernel,
    fp8_quantize_per_token,
)
from tokenspeed_kernel.ops.residual.triton import (
    _launch_projection_epilogue,
    _projection_epilogue_kernel,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform
from utils import assert_warmup_covers

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU")


def _check_boundary(kernel, run, small, large):
    def warm(rows):
        with kernel_warmup(enabled=True):
            run(rows)

    for rows in (small, large):
        assert_warmup_covers((kernel,), lambda n=rows: warm(n), run, (small, large))


def test_projection_and_quantization_warmup():
    x = torch.randn(4096, 2048, device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    projected = x.new_empty((1024, 264)).normal_()

    def quant(n):
        return fp8_quantize_per_token(x[:n])

    def epilogue(n):
        return _launch_projection_epilogue(projected[:n, :260], 256, 4, 0.5)

    for kernel, run, small, large in (
        (_fp8_token_quantize_kernel, quant, 4095, 4096),
        (_projection_epilogue_kernel, epilogue, 1023, 1024),
    ):
        _check_boundary(kernel, run, small, large)
        # Changing the number of warps must preserve every shared row, including
        # the exact FP8 codes and FP32 scales at the dispatch boundary.
        for before, after in zip(run(small), run(large), strict=True):
            assert torch.equal(
                before.view(torch.uint8), after[:small].view(torch.uint8)
            )


def test_unaligned_contiguous_token_quantization():
    storage = torch.randn(4096 * 2048 + 1, device="cuda", dtype=torch.bfloat16)
    x = storage[1:].view(4096, 2048)
    assert x.is_contiguous() and x.data_ptr() % 16 != 0
    for ref, actual in zip(
        fp8_quantize_per_token(x.clone()), fp8_quantize_per_token(x), strict=True
    ):
        assert torch.equal(ref.view(torch.uint8), actual.view(torch.uint8))
