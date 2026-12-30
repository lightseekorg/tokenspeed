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

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.gemm import _mm_weight_layout


def test_unquantized_square_weight_is_nk() -> None:
    w = torch.empty(256, 256)
    assert _mm_weight_layout(w, 256, None) == "NK"
    assert _mm_weight_layout(w, 256, "none") == "NK"


def test_unquantized_rectangular_layouts() -> None:
    nk = torch.empty(1000, 512)
    kn = torch.empty(512, 1000)
    assert _mm_weight_layout(nk, 512, None) == "NK"
    assert _mm_weight_layout(kn, 512, None) == "KN"


def test_quantized_square_keeps_shape_heuristic() -> None:
    """Scaled FP8 callers pass a transposed view; keep the old square label."""
    w = torch.empty(256, 256)
    assert _mm_weight_layout(w, 256, "fp8") == "KN"
    assert _mm_weight_layout(w, 256, "mxfp8") == "KN"
