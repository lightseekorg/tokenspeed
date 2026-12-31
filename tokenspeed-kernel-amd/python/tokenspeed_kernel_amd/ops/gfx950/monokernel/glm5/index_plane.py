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

"""The index-K plane of a layer: a page of :data:`PAGE` keys holds their E4M3
codes, a key after the other, and then the keys' FP32 scales. A query has
:data:`HEADS` heads, each as wide as a key."""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl

HEADS = gl.constexpr(32)
KEY_DIM = gl.constexpr(128)  # columns of a key and of a head's query
PAGE = gl.constexpr(64)  # keys of a page
PAGE_BYTES = gl.constexpr(64 * (128 + 4))

__all__ = ["HEADS", "KEY_DIM", "PAGE", "PAGE_BYTES"]
