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

"""Idle ranks must not pass a null activation pointer to quantized CUTLASS."""

from importlib.util import find_spec
from unittest.mock import Mock

import pytest
import torch
from tokenspeed_kernel.platform import current_platform


@pytest.mark.parametrize(
    "adapter, dtype, output_dtype",
    [
        ("fp8", torch.float16, torch.float16),
        ("fp8", torch.bfloat16, torch.bfloat16),
        ("mxfp4_w4a16", torch.bfloat16, torch.bfloat16),
        ("mxfp4_w4a8", torch.bfloat16, torch.bfloat16),
        ("nvfp4", torch.float16, torch.bfloat16),
        ("nvfp4", torch.bfloat16, torch.bfloat16),
    ],
)
def test_cutlass_quantized_idle_rank(monkeypatch, adapter, dtype, output_dtype):
    if not torch.cuda.is_available() or not current_platform().is_nvidia:
        pytest.skip("NVIDIA CUDA required")
    if find_spec("flashinfer") is None:
        pytest.skip("requires flashinfer")
    import tokenspeed_kernel.ops.moe.flashinfer as moe

    def unexpected_launch(**kwargs):
        pytest.fail("CUTLASS must not run on a zero-row rank")

    monkeypatch.setattr(moe, "cutlass_fused_moe", unexpected_launch)
    apply = getattr(moe, f"flashinfer_cutlass_{adapter}_moe_apply")
    # No architecture-specific weight packing is needed for an idle rank.
    w = Mock(_flashinfer_cutlass_mxfp4_layout=adapter.removeprefix("mxfp4_"))
    x = torch.empty((0, 256), device="cuda", dtype=dtype)
    out = apply(
        {},
        x,
        w,
        None,
        topk_weights=x.new_empty((0, 2), dtype=torch.float32),
        topk_ids=x.new_empty((0, 2), dtype=torch.int32),
        num_tokens_global=8,
        max_num_tokens_per_gpu=8,
    )
    assert out.shape == x.shape
    assert out.dtype == output_dtype
    assert out.device == x.device
