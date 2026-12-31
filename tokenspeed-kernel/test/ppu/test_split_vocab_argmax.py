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
from tokenspeed_kernel.ops.sampling import argmax
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

if current_platform().is_ppu:
    from tokenspeed_kernel_ppu.ops.sampling.argmax import (
        _argmax_merge_kernel,
        _argmax_tiles_kernel,
    )

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU")


@pytest.mark.parametrize(
    "width,dtype",
    [
        (37, torch.float16),
        (8192, torch.bfloat16),
        (8193, torch.float32),
        (4096 * 256 + 3, torch.bfloat16),
    ],
)
def test_split_argmax_strides_ties_and_invalid_rows(device, width, dtype):
    storage = torch.full((4, 2 * width), -torch.inf, device=device, dtype=dtype)
    logits = storage[:, ::2]
    logits[0].fill_(torch.nan)
    logits[1, 0] = torch.nan
    logits[2, 1] = logits[2, -1] = torch.inf
    logits[3, -1] = 2
    indices = torch.full((8,), 99, device=device, dtype=torch.int32)
    result = argmax(logits, out=indices[::2], solution="triton")
    expected = torch.tensor([-1, 1, 1, width - 1], device=device, dtype=torch.int32)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(indices[1::2], torch.full_like(expected, 99))


def test_split_argmax_large_row_offset_and_reused_launch(device):
    width = 8193
    logits = torch.empty_strided(
        (4, width), ((1 << 30) + 16, 1), dtype=torch.float16, device=device
    )
    logits.fill_(0)
    logits[:, -1] = 1
    expected = torch.full((4,), width - 1, device=device, dtype=torch.int64)
    torch.testing.assert_close(argmax(logits[:3], solution="triton"), expected[:3])
    with assert_no_triton_compile(_argmax_tiles_kernel, _argmax_merge_kernel):
        torch.testing.assert_close(argmax(logits, solution="triton"), expected)
