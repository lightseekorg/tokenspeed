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
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import current_platform
from utils import recorded_triton_launches

pytestmark = pytest.mark.skipif(
    current_platform().vendor not in {"nvidia", "amd"},
    reason="Launching Triton kernels requires a CUDA or HIP GPU",
)


@triton.jit
def _add_one(x):
    tl.store(x, tl.load(x) + 1)


@triton.jit
def _double(x):
    tl.store(x, tl.load(x) * 2)


def _shape_in_name(grid, kernel, args):
    return {"name": f"_add_one_renamed [grid={grid[0]}]"}


@triton.jit(launch_metadata=_shape_in_name)
def _add_one_renamed(x):
    tl.store(x, tl.load(x) + 1)


def test_records_each_launch_in_the_block_in_order():
    x = torch.zeros(1, device="cuda")
    _add_one[(1,)](x)
    with recorded_triton_launches() as launched:
        _add_one[(1,)](x)
        # Compiles its first specialization inside the block.
        _double[(1,)](x)
        _add_one[(1,)](x)
    _double[(1,)](x)
    assert launched == ["_add_one", "_double", "_add_one"]
    assert x.item() == ((1 + 1) * 2 + 1) * 2


def test_stops_recording_when_the_block_raises():
    x = torch.zeros(1, device="cuda")
    with pytest.raises(RuntimeError, match="stop"):
        with recorded_triton_launches() as launched:
            _add_one[(1,)](x)
            raise RuntimeError("stop")
    _add_one[(1,)](x)
    assert launched == ["_add_one"]
    assert x.item() == 2


def test_records_the_compiled_name_when_launch_metadata_renames_the_launch():
    x = torch.zeros(1, device="cuda")
    with recorded_triton_launches() as launched:
        _add_one_renamed[(1,)](x)
    assert launched == ["_add_one_renamed"]
    assert x.item() == 1
