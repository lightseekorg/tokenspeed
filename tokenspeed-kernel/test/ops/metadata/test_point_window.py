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
from tokenspeed_kernel.ops.metadata import publish_point_window


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    return request.param


def _check_rows(device, batch, width, start, slot_dtype):
    pool = batch + 5
    slots = torch.arange(batch + start, 0, -1, device=device, dtype=slot_dtype)[start:]
    base = torch.arange(
        (batch + start) * (width + 1), device=device, dtype=torch.int32
    ).reshape(batch + start, width + 1)
    window = base[start:, :width] - 4
    future = torch.full((pool, width), -50, device=device, dtype=torch.int32)
    samples = torch.full((pool, width - 1), -51, device=device, dtype=torch.int32)
    ready = torch.zeros(pool, device=device, dtype=torch.bool)
    ready[-1] = True
    publish_point_window(slots, window, future, samples, ready)
    expected = torch.full_like(future, -50)
    expected[1 : batch + 1] = window.flip(0)
    draws = torch.full_like(samples, -51)
    draws[1 : batch + 1] = expected[1 : batch + 1, 1:]
    flags = torch.zeros_like(ready)
    flags[1 : batch + 1] = True
    flags[-1] = True
    assert torch.equal(future, expected)
    assert torch.equal(samples, draws)
    assert torch.equal(ready, flags)


@pytest.mark.parametrize("batch,width", [(0, 2), (1, 2), (2, 8), (17, 7), (128, 33)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_rows(device, batch, width, dtype):
    _check_rows(device, batch, width, 1, dtype)


def test_padding_sink(device):
    slots = torch.tensor([2, 0, 5, 5, 5], device=device)
    window = torch.arange(40, dtype=torch.int32, device=device).view(5, 8)
    future = torch.zeros((6, 8), dtype=torch.int32, device=device)
    samples = torch.zeros((6, 7), dtype=torch.int32, device=device)
    ready = torch.zeros(6, dtype=torch.bool, device=device)
    publish_point_window(slots, window, future, samples, ready)
    assert torch.equal(future[[2, 0]], window[:2])
    assert torch.equal(samples[[2, 0]], window[:2, 1:])
    assert ready.tolist() == [True, False, True, False, False, True]
    if device == "cuda":
        assert torch.equal(future[5], window[-1])
        assert torch.equal(samples[5], window[-1, 1:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_batch_and_slice_offset_do_not_specialize():
    from tokenspeed_kernel.ops.metadata.point_window import _publish_point_window_kernel
    from utils import assert_no_triton_compile

    _check_rows("cuda", 16, 8, 0, torch.int64)
    with assert_no_triton_compile(_publish_point_window_kernel):
        for batch, start in [(1, 1), (2, 0), (31, 3), (64, 1), (257, 2)]:
            _check_rows("cuda", batch, 8, start, torch.int64)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_last_slot_past_int32_offset():
    if torch.cuda.mem_get_info()[0] < 10 * 2**30:
        pytest.skip("requires a large uninitialized allocation")
    stride = 2**31 + 8
    future = torch.empty_strided((2, 8), (stride, 1), dtype=torch.int32, device="cuda")
    slots = torch.tensor([1], device="cuda")
    window = torch.arange(-1, 7, dtype=torch.int32, device="cuda").view(1, 8)
    samples = torch.zeros((2, 7), device="cuda", dtype=torch.int32)
    ready = torch.zeros(2, device="cuda", dtype=torch.bool)
    publish_point_window(slots, window, future, samples, ready)
    assert torch.equal(future[1], window[0])
    assert torch.equal(samples[1], window[0, 1:])
    assert ready.tolist() == [False, True]
