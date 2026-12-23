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


"""Group-32 MXFP8 codecs for the GLM Loop stages."""

from tokenspeed_kernel_amd._triton import gl, gluon, tl


# Adapted from DeepSeek V4.1 moe_input._quantize_e4m3 (bcf59f839).
@gluon.jit
def dense_codes(values):
    """Encode FP32 groups of 32 with the regular dense rule."""
    amax = gl.maximum(gl.max(gl.abs(values), 1), 1.0e-4)
    bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
    return (values * inverse[:, None]).to(gl.float8e4nv), exponent.to(gl.uint8)


# Adapted from Inkling2 quant.mxfp8_groups (c2ab05377).
@gluon.jit
def routed_codes(values):
    """Encode FP32 groups of 32 with the regular routed rule."""
    raw = gl.max(gl.abs(values), 1) * (1.0 / 448.0)
    exponent = ((raw.to(gl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000) >> 23
    exponent = gl.where(raw <= 2.0**-127, 0, gl.minimum(exponent, 254))
    exponent = gl.where(raw != raw, 255, exponent)
    scale = gl.maximum((exponent << 23).to(gl.float32, bitcast=True), 2.0**-127)
    inverse = gl.where(exponent == 0, 2.0**127, gl.div_rn(1.0, scale))
    inverse = gl.where(exponent == 255, 0.0, inverse)
    scaled = values * inverse[:, None]
    clamped = gl.minimum(
        gl.maximum(scaled, -448.0, propagate_nan=tl.PropagateNan.ALL),
        448.0,
        propagate_nan=tl.PropagateNan.ALL,
    )
    return clamped.to(gl.float8e4nv), exponent.to(gl.uint8)


# Adapted from DeepSeek V4.1 moe_input._pack_exponents (bcf59f839).


# Adapted from DeepSeek V4.1 shared._issue_groups and shared._group_chain
# (bcf59f839 and d7e58061b). Use the contiguous K spans of decode.py.


# Adapted from DeepSeek V4.1 front._qkv_row (bcf59f839).
