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
from tokenspeed_kernel.ops.metadata import commit_drafted_rows
from tokenspeed_kernel.ops.metadata.drafted_rows import _commit_drafted_rows_kernel
from utils import assert_no_triton_compile


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_batch_and_slice_offset_do_not_specialize():
    # One prefill row shifts the ID pointer by 12 bytes and the slot pointer by 8.
    ids = torch.arange(15, device="cuda", dtype=torch.int32).view(5, 3)
    slots = torch.tensor([3, 0, 4, 1, 2], device="cuda", dtype=torch.int64)
    expected = ids.clone()
    expected[-1, -1] = 13

    def check(start):
        rows = torch.full_like(ids, -1)
        samples = torch.full_like(ids[:, 1:], -1)
        ready = torch.zeros_like(slots, dtype=torch.bool)
        active = slots[start:]
        commit_drafted_rows(ids[start:], active, rows, ready, samples, vocab_size=14)
        assert torch.equal(rows[active], expected[start:])
        assert torch.equal(samples[active], ids[start:, 1:])
        assert ready[slots].tolist() == [False] * start + [True] * (5 - start)

    check(0)
    with assert_no_triton_compile(_commit_drafted_rows_kernel):
        for start in (1, 2, 3, 4):
            check(start)
