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

"""Optional T-HEAD DeepGEMM entry points; no SGLang runtime dependency."""

from __future__ import annotations

import functools

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.workspace import persistent_workspace_region


def available() -> bool:
    return has_optional_package("deep_gemm")


@functools.cache
def _initialize_runtime(device_index: int) -> None:
    import deep_gemm

    with torch.cuda.device(device_index):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm PPU DeepGEMM before graph capture")
        # DeviceRuntime owns a persistent device tensor. Its first getter must
        # run in the runtime's workspace region, before any GEMM initializes it.
        with persistent_workspace_region():
            deep_gemm.get_num_sms()


def bf16_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply BF16 A by B transposed and return a BF16 result."""
    import deep_gemm

    _initialize_runtime(a.device.index)
    out = a.new_empty((a.shape[0], b.shape[0]))
    deep_gemm.bf16_gemm_nt(a, b, out)
    return out


def fp8_channel_mm(a, b, a_scale, b_scale, out) -> torch.Tensor:
    import deep_gemm

    _initialize_runtime(a.device.index)
    deep_gemm.fp8_gemm_nt((a, a_scale), (b, b_scale), out)
    return out
