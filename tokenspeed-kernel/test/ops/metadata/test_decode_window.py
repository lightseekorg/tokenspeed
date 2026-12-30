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
from tokenspeed_kernel.ops.metadata import load_decode_window


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    return request.param


def _check(device, batch, width, offset, dtype, embedding, vocab):
    # Reorder, repeat and offset slot views. Leave padding after the destination.
    slots = (torch.arange(batch + offset, device=device, dtype=dtype).flip(0) % 4)[
        offset:
    ]
    pool = (
        torch.arange(4 * (width + offset) + offset, device=device, dtype=torch.int32)
        - 6
    )
    future = pool[offset:].view(4, -1)[:, :width]
    saved = pool.clone()
    buf = torch.full(
        (offset + batch * width + 2,), -23, device=device, dtype=torch.int32
    )
    output = buf[offset:-2].view(batch, width)
    load_decode_window(
        slots, future, output, input_vocab_size=embedding, vocab_size=vocab
    )
    expected = future.index_select(0, slots).clamp(0, embedding - 1)
    expected[:, 1:].clamp_max_(vocab - 1)
    assert torch.equal(output, expected)
    assert torch.equal(pool, saved)
    assert buf[-2:].tolist() == [-23, -23]
    assert buf[:offset].tolist() == [-23] * offset


@pytest.mark.parametrize("batch,width", [(0, 2), (1, 1), (2, 8), (9, 7), (17, 129)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("embedding,vocab", [(14, 14), (65, 16), (29, 40)])
def test_decode_window(device, batch, width, dtype, embedding, vocab):
    _check(device, batch, width, 1, dtype, embedding, vocab)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_slots_width_and_stride_do_not_specialize():
    from tokenspeed_kernel.ops.metadata.decode_window import _load_decode_window_kernel
    from utils import assert_no_triton_compile

    _check("cuda", 16, 8, 0, torch.int64, 11, 11)
    with assert_no_triton_compile(_load_decode_window_kernel):
        for batch, width, start in [(1, 1, 1), (2, 8, 0), (64, 7, 3), (257, 129, 2)]:
            _check("cuda", batch, width, start, torch.int64, 64, 16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_row_product_exceeds_int32():
    if torch.cuda.mem_get_info()[0] < 10 * 2**30:
        pytest.skip("requires a large uninitialized allocation")
    future = torch.empty_strided(
        (3, 8), (2**30 + 8, 1), dtype=torch.int32, device="cuda"
    )
    future[-1].copy_(torch.arange(9, 17, dtype=torch.int32, device="cuda"))
    result = torch.empty((1, 8), dtype=torch.int32, device="cuda")
    slots = torch.tensor([2], dtype=torch.int32, device="cuda")
    load_decode_window(slots, future, result, input_vocab_size=23, vocab_size=14)
    assert result.tolist() == [[9, 10, 11, 12, 13, 13, 13, 13]]
