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

"""Tensor views and vectorized copies for CuTe kernels.

The FP32 helpers use plain assignment copies: no atomics, no cache policy, no memory
ordering. A 128-bit access is the widest single-instruction vector move, so
callers must guarantee 16-byte alignment and four accessible FP32 elements.
``ptr.align(16)`` communicates alignment to the compiler; it does not validate it.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute


@cute.jit
def load_f32x4(ptr):
    """Load four contiguous FP32 values into registers with one 128-bit access."""
    source = cute.make_tensor(ptr.align(16), cute.make_layout(4))
    values = cute.make_rmem_tensor(4, cutlass.Float32)
    copy = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128
    )
    cute.copy(copy, source, values)
    return values


@cute.jit
def store_f32x4(ptr, values):
    """Store four register-held FP32 values with one 128-bit access."""
    destination = cute.make_tensor(ptr.align(16), cute.make_layout(4))
    copy = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128
    )
    cute.copy(copy, values, destination)


@cute.jit
def load_u32x4(ptr):
    """Load four contiguous Uint32 values into registers with one 128-bit access."""
    source = cute.make_tensor(ptr.align(16), cute.make_layout(4))
    values = cute.make_rmem_tensor(4, cutlass.Uint32)
    copy = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), cutlass.Uint32, num_bits_per_copy=128
    )
    cute.copy(copy, source, values)
    return values


@cute.jit
def store_u32x4(ptr, values):
    """Store four register-held Uint32 values with one 128-bit access."""
    destination = cute.make_tensor(ptr.align(16), cute.make_layout(4))
    copy = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), cutlass.Uint32, num_bits_per_copy=128
    )
    cute.copy(copy, values, destination)
