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

"""PPU hyperconnection kernels."""

from functools import cache
from pathlib import Path

import torch
from tokenspeed_kernel_ppu._native import load_hgcc


def supports_hc(
    flat: torch.Tensor, hc_count: int, hidden_size: int, contiguous: bool
) -> bool:
    """Match the vectorized BF16 mix, including for named overrides."""
    return (
        flat.is_cuda
        and flat.dtype == torch.bfloat16
        and hc_count == 4
        # The reference mix can use different FP32 contraction on scalar loads.
        and hidden_size % 16 == 0
        and flat.data_ptr() % 16 == 0
        and contiguous
    )


@cache
def load_fused_hc():
    """Load and cache the native hyperconnection kernels."""
    return load_hgcc(Path(__file__).with_name("fused_hc.cu"), "tokenspeed_hc_")
