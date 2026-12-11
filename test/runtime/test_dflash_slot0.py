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

"""DFlash native scatter skips reserved destinations without changing live rows."""

import pytest
import torch


@pytest.fixture(params=["cuda", "npu"])
def device(request):
    if request.param == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("requires NPU")
    elif not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


@pytest.mark.parametrize("skip_zero", [False, True])
def test_fused_scatter_sentinels(device, skip_zero):
    from tokenspeed.runtime.execution.drafter._dflash_fused_kv import (
        _fused_norm_rope_stacked_scatter,
        forget_kv_buffer_ptrs,
    )

    kv = (
        torch.arange(1, 5, dtype=torch.bfloat16, device=device)[:, None, None]
        .expand(4, 1, 256)
        .contiguous()
    )
    weights = torch.ones(1, 128, device=device)
    eps = torch.zeros(1, device=device)
    cos_sin = torch.cat((torch.ones(1, 64), torch.zeros(1, 64)), -1).to(device)
    positions = torch.zeros(4, dtype=torch.int64, device=device)
    loc = torch.tensor([-1, 0, 128, -129], dtype=torch.int64, device=device)
    k = torch.full((2, 128, 1, 128), -7.0, dtype=torch.bfloat16, device=device)
    v = torch.full_like(k, -7.0)
    try:
        _fused_norm_rope_stacked_scatter(
            kv,
            weights,
            eps,
            cos_sin,
            positions,
            loc,
            [k],
            [v],
            1,
            128,
            128,
            skip_zero_slot=skip_zero,
        )
        expected = torch.full((256, 1, 128), -7.0, dtype=torch.bfloat16)
        expected[128] = 1.0
        if not skip_zero:
            expected[0] = 1.0
        torch.testing.assert_close(
            k.cpu().reshape_as(expected), expected, rtol=0, atol=0
        )
        expected[128] = 3.0
        if not skip_zero:
            expected[0] = 2.0
        torch.testing.assert_close(
            v.cpu().reshape_as(expected), expected, rtol=0, atol=0
        )
    finally:
        forget_kv_buffer_ptrs()
