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


"""Route compaction, quantization and SwiGLU of the routed experts."""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import mxfp8
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop.dims import _BK, _BM, _TOP


@aggregate
class _Outputs:
    routes: gl.tensor
    counts: gl.tensor
    act_codes: gl.tensor
    act_scales: gl.tensor
    act: gl.tensor
    gate_up: gl.tensor
    mid_codes: gl.tensor
    mid_scales: gl.tensor
    mid: gl.tensor


@gluon.jit
def _routes(local, expert):
    """Compact hits in token order, preserving the original flattened picks."""
    layout: gl.constexpr = local.type.layout
    row = gl.arange(0, _BM, gl.SliceLayout(1, layout))
    pick = gl.arange(0, _TOP, gl.SliceLayout(0, layout))
    route = gl.max(
        gl.where(local == expert, row[:, None] * _TOP + pick[None, :], -1), 1
    )
    square: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [4, 1], [1, 0])
    slot = gl.arange(0, _BM, gl.SliceLayout(1, square))
    r = gl.convert_layout(route, gl.SliceLayout(0, square))
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    hits = gl.convert_layout((route >= 0).to(gl.int32), lanes)
    rank = gl.convert_layout(gl.cumsum(hits, 0) - 1, gl.SliceLayout(0, square))
    return gl.max(gl.where(slot[:, None] == rank[None, :], r[None, :], -1), 1)


@gluon.jit
def _quantize(values):
    codes, scales = mxfp8.routed_codes(values.to(gl.float32))
    exponent = scales.to(gl.int32)
    scale = gl.maximum((exponent << 23).to(gl.float32, bitcast=True), 2.0**-127)
    scale = gl.where(exponent == 255, float("nan"), scale)
    decoded = (codes.to(gl.float32) * scale[:, None]).to(gl.bfloat16)
    return codes, scales, decoded


@gluon.jit
def _activation_output(task, ops, out):
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [2, 32], [4, 1], [1, 0])
    group = task.to(gl.int64) * (_BK // 32) + gl.arange(
        0, _BK // 32, gl.SliceLayout(1, layout)
    )
    col = gl.arange(0, 32, gl.SliceLayout(0, layout))
    at = group[:, None] * 32 + col[None, :]
    codes, scales, decoded = _quantize(gl.load(ops.hidden + at))
    gl.store(out.act_codes + at, codes)
    gl.store(out.act_scales + group, scales)
    gl.store(out.act + at, decoded)


@gluon.jit
def weighted_swiglu(gate, up, gamma):
    gate = gate.to(gl.float32)
    up = up.to(gl.float32)
    sigmoid = 1.0 / (1.0 + gl.exp(-gate))
    return (((gate * sigmoid) * up) * gamma[:, None]).to(gl.bfloat16)
