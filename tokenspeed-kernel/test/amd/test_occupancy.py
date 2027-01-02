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

"""Occupancy queries count a kernel's static LDS once."""

import pytest
import torch
from utils import is_amd

if not is_amd():
    pytest.skip("AMD GPU is required", allow_module_level=True)

from tokenspeed_kernel._triton import triton  # noqa: E402
from tokenspeed_kernel.platform import max_active_ctas  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402

_CHUNK = 1024


@gluon.jit
def _round_trip_through_lds(
    source, target, CHUNKS: gl.constexpr, CHUNK: gl.constexpr, WARP: gl.constexpr
):
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, WARP], [1, 4], [1, 0])
    lds_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    rows = gl.arange(0, CHUNKS, layout=gl.SliceLayout(1, layout))
    columns = gl.arange(0, CHUNK, layout=gl.SliceLayout(0, layout))
    offsets = rows[:, None] * CHUNK + columns[None, :]
    lds = gl.allocate_shared_memory(gl.float32, [CHUNKS, CHUNK], lds_layout)
    lds.store(gl.load(source + offsets))
    gl.store(target + offsets, lds.load(layout))


def test_kernel_using_most_of_the_lds_is_resident() -> None:
    # The largest power-of-two LDS allocation a workgroup may take uses more
    # than half of the LDS. Counting its static LDS twice leaves no room.
    properties = triton.runtime.driver.active.utils.get_device_properties(
        torch.cuda.current_device()
    )
    lds_bytes = properties["max_shared_mem"]
    chunks = 1 << ((lds_bytes // (4 * _CHUNK)).bit_length() - 1)
    source = torch.randn(chunks * _CHUNK, device="cuda")
    target = torch.empty_like(source)
    warp = properties["warpSize"]
    kernel = _round_trip_through_lds.warmup(
        source, target, chunks, _CHUNK, warp, num_warps=4, grid=(1,)
    )
    assert lds_bytes // 2 < kernel.metadata.shared <= lds_bytes

    assert max_active_ctas(kernel) >= 1

    _round_trip_through_lds[(1,)](source, target, chunks, _CHUNK, warp, num_warps=4)
    torch.testing.assert_close(target, source, rtol=0, atol=0)
