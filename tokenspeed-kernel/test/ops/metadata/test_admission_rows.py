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

"""Admitted slots reset and stop rows bind in one upload and one launch each."""

import pytest
import torch
from tokenspeed_kernel.ops.metadata import (
    bind_stop_rows,
    fuses_admission_rows,
    reset_request_rows,
)
from tokenspeed_kernel.platform import current_platform

# Ascend 950 runs the same kernels in test/npu/ops/test_v41_prefill_metadata.py.
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_nvidia,
    reason="requires an NVIDIA GPU",
)
_DEVICE = "cuda"


def test_the_device_fuses_admission_rows_and_the_host_does_not():
    assert fuses_admission_rows(_DEVICE)
    assert not fuses_admission_rows("cpu")


@pytest.mark.parametrize("with_history", [False, True])
def test_admission_rows(with_history):
    device = _DEVICE
    valid = torch.tensor([12, 1, 0, 5], device=device, dtype=torch.int32)
    ready = torch.ones_like(valid, dtype=torch.bool)
    stopped = ready.clone()
    tail = torch.zeros(4, 3, dtype=torch.int64, device=device) if with_history else None
    seed = torch.zeros_like(ready) if with_history else None
    ids = torch.full((4, 16), 77, dtype=torch.int32, device=device)
    limits = torch.full_like(valid, 8)
    rows = bind_stop_rows([3, 1], [(7, (10, 11)), (23, ())], ids, limits)
    reset_request_rows(
        rows, torch.tensor([19, 45], device=device), valid, ready, stopped, tail, seed
    )
    assert rows.cpu().tolist() == [3, 1]
    assert valid.cpu().tolist() == [12, 45, 0, 19]
    assert ready.cpu().tolist() == stopped.cpu().tolist() == [True, False, True, False]
    assert limits.cpu().tolist() == [8, 23, 8, 7]
    assert ids.cpu().tolist() == [[77] * 16, [-1] * 16, [77] * 16, [10, 11] + [-1] * 14]
    if with_history:
        assert tail.cpu().tolist() == [[0] * 3, [-1] * 3, [0] * 3, [-1] * 3]
        assert seed.cpu().tolist() == [False, True, False, True]


def test_bind_stop_rows_int32_limits():
    ids = torch.full((2, 4), -1, dtype=torch.int32, device=_DEVICE)
    limits = torch.zeros(2, dtype=torch.int32, device=_DEVICE)
    low, high = -(2**31), 2**31 - 1
    bind_stop_rows([0, 1], [(low, (11,)), (high, (22,))], ids, limits)
    for limit in (low - 1, high + 1):
        with pytest.raises(OverflowError, match="int32"):
            bind_stop_rows([0], [(limit, (33,))], ids, limits)
    assert limits.tolist() == [low, high]
    assert ids.tolist() == [[11, -1, -1, -1], [22, -1, -1, -1]]
