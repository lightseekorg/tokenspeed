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

import torch
from tokenspeed_kernel.ops.conv import store_causal_conv_checkpoints
from tokenspeed_kernel.ops.conv.triton import _store_causal_conv_checkpoints_kernel
from utils import assert_no_triton_compile


def test_checkpoint_history_is_per_request_with_strides_padding_and_dynamic_rows():
    x = torch.arange(100, device="cuda", dtype=torch.bfloat16).reshape(10, 10)[:, ::2]
    states = (
        torch.arange(12 * 3 * 5, device="cuda", dtype=x.dtype)
        .reshape(12, 3, 5)
        .transpose(1, 2)
    )
    starts = torch.tensor([0, 2, 5, 10], device="cuda", dtype=torch.int64)
    sources = torch.tensor([1, 2, 3], device="cuda", dtype=torch.int64)
    rows = torch.tensor([0, 1, 0], device="cuda", dtype=torch.int64)
    ends = torch.tensor([1, 4, 0], device="cuda", dtype=torch.int64)
    blocks = torch.tensor([4, 5, -1], device="cuda", dtype=torch.int64)
    expected = [
        torch.cat((states[1], x[:1].T), dim=1)[:, -3:],
        torch.cat((states[2], x[2:4].T), dim=1)[:, -3:],
    ]
    untouched = states[6:].clone()
    store_causal_conv_checkpoints(x, states, starts, rows, ends, sources, blocks)
    torch.testing.assert_close(states[4], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(states[5], expected[1], rtol=0, atol=0)
    torch.testing.assert_close(states[6:], untouched, rtol=0, atol=0)
    shifted = [torch.cat((t[:1], t)) for t in (rows, ends, blocks)]
    with assert_no_triton_compile(_store_causal_conv_checkpoints_kernel):
        store_causal_conv_checkpoints(
            x, states[:, :, :0], starts, rows, ends, sources, blocks
        )
        for count in (1, 3, 2):
            r, e, b = [t[1 : count + 1] for t in shifted]
            store_causal_conv_checkpoints(x, states[:11], starts, r, e, sources, b)
    torch.testing.assert_close(states[4], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(states[5], expected[1], rtol=0, atol=0)


def test_checkpoint_destination_offset_exceeds_int32():
    states = torch.empty_strided(
        (2, 2, 3), (2**31 + 64, 3, 1), device="cuda", dtype=torch.bfloat16
    )
    x = torch.arange(8, device="cuda", dtype=states.dtype).reshape(4, 2)
    starts = torch.tensor([0, 4], device="cuda", dtype=torch.int64)
    rows = torch.tensor([0], device="cuda", dtype=torch.int64)
    ends = torch.tensor([4], device="cuda", dtype=torch.int64)
    sources = torch.tensor([0], device="cuda", dtype=torch.int64)
    blocks = torch.tensor([1], device="cuda", dtype=torch.int64)
    store_causal_conv_checkpoints(x, states, starts, rows, ends, sources, blocks)
    torch.testing.assert_close(states[1], x[1:].T, rtol=0, atol=0)
