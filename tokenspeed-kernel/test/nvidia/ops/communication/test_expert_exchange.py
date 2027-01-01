# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
#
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

"""Expert slot copy tests on a single device with disjoint storage."""

from test.utils import assert_no_triton_compile

import pytest
import torch
from tokenspeed_kernel.ops.communication._triton.expert_exchange import (
    _copy_expert_slots,
    triton_copy_expert_slots,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA GPU required",
)


@pytest.mark.parametrize("words", [(1,), (1, 1031, 96), (4096, 40, 2048, 64)])
def test_copy_strided_slots_preserves_padding_and_reuses_kernel(words):
    source = [torch.arange(5 * n, device="cuda").view(5, n) for n in words]
    target = [
        torch.full((5, n + 4), -1, device="cuda", dtype=torch.int64) for n in words
    ]
    order = [4, 1, 3, 3, 0]
    pairs = torch.tensor(
        [
            [s[i].data_ptr() for s in source] + [d[j].data_ptr() for d in target]
            for j, i in enumerate(order)
        ],
        dtype=torch.int64,
        device="cuda",
    )
    triton_copy_expert_slots(pairs[:1], words)
    with assert_no_triton_compile(_copy_expert_slots):
        triton_copy_expert_slots(pairs[1:], words)
    for s, d in zip(source, target, strict=True):
        assert torch.equal(d[:, :-4], s[order])
        assert (d[:, -4:] == -1).all()
