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

"""Triton-free KV row geometry shared by Ascend QCP Prefill transport and tests."""

from typing import NamedTuple

import torch


class KVGeometry(NamedTuple):
    dtype: torch.dtype
    kv_width: int
    kv_words: int
    lane_block: int
    run_block: int


def kv_geometry(plane: torch.Tensor) -> KVGeometry:
    if plane.dtype == torch.bfloat16:
        return KVGeometry(torch.bfloat16, 576, 576, 1024, 32768)
    if plane.dtype == torch.int8:
        return KVGeometry(torch.int8, 672, 336, 512, 16384)
    raise ValueError(f"Prefill requires BF16 or C8 INT8 kv_cache, got {plane.dtype}")
