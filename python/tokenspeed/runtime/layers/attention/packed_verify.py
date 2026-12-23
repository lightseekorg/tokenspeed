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

"""Admission constraints of the packed MHA extend path."""

import torch


def packed_verify_layer_supported(*, fp8_kv_scales, sliding_window_sink):
    return fp8_kv_scales is None and sliding_window_sink <= 0


def packed_mha_supported(
    *, is_hopper, is_draft, kernel_solution, kv_cache_dtype, is_mxfp8, scaled_fp8
):
    is_fp8 = kv_cache_dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    return (
        is_hopper
        and not is_draft
        and kernel_solution in (None, "fa3", "triton")
        and not is_mxfp8
        and kv_cache_dtype != torch.float8_e5m2
        and not (is_fp8 and (kernel_solution == "triton" or scaled_fp8))
    )
