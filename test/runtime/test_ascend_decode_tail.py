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

"""Decode graph replay must not read stale positions or request state."""

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
from tokenspeed.runtime.execution.cache_loc_kernel import reset_decode_tail

pytestmark = pytest.mark.skipif(
    not torch_npu.npu.is_available(), reason="Ascend NPU required"
)


@pytest.mark.parametrize("cap,slots", [(1024, 256), (32769, 259)])
def test_decode_padding_across_batch_sizes(cap, slots):
    def make(n, dtype=torch.int64):
        return torch.full((n,), 673, device="npu", dtype=dtype)

    def make_set():
        return (
            make(cap, torch.int32),
            make(cap),
            make(cap * 3).view(3, cap),
            make(slots),
            make(slots),
            make(slots, torch.int32),
            make(cap, torch.int32),
        )

    a = make_set()
    b = make_set()
    for bs in (256, 8, 0, 16, 32, 255, 64, 128, 256):
        total = 4 * bs
        for buf in (a, b):
            for t in buf:
                t.fill_(bs + 500)

        def run(on):
            if on:
                reset_decode_tail(*b, total, bs, slots + 1)
                return b
            ids, pos, mrope, req, state, seq, lengths = a
            ids[total:].fill_(1)
            pos[total:].fill_(0)
            mrope[:, total:].zero_()
            req[bs:].fill_(0)
            state[bs:].fill_(slots + 1)
            seq[bs:].fill_(1)
            lengths[bs:].zero_()
            return a

        for ref, actual in zip(run(False), run(True), strict=True):
            assert torch.equal(ref, actual)
