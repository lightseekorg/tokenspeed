# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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

"""FP32 Gumbel noise from vLLM's v1/worker/gpu/sample/gumbel.py."""

import torch
from tokenspeed_kernel._triton import tl, triton


def _murmur3_u32_torch(seed, position, columns):
    mask = 0xFFFFFFFF

    def mix(h, key):
        # Murmur3 intentionally wraps its integer arithmetic at 32 bits.
        key = (key * 0xCC9E2D51) & mask
        key = ((key << 15) | (key >> 17)) & mask
        h = h ^ ((key * 0x1B873593) & mask)
        h = ((h << 13) | (h >> 19)) & mask
        return (h * 5 + 0xE6546B64) & mask

    h = mix(seed ^ seed, seed & mask)
    h = mix(h, (seed >> 32) & mask)
    h = mix(h, position & mask)
    h = mix(h, columns)
    h = h ^ 16
    h = h ^ (h >> 16)
    h = (h * 0x85EBCA6B) & mask
    h = h ^ (h >> 13)
    h = (h * 0xC2B2AE35) & mask
    return h ^ (h >> 16)


def uniform32_torch(seed, position, columns):
    """Torch reference of the position-keyed Murmur3 uniform draw in (0, 1)."""
    h = _murmur3_u32_torch(seed, position, columns)
    return (h >> 16).float() * 1.52587890625e-05 + (
        (h & 0xFFFF).float() + 0.5
    ) * 2.3283064365386963e-10


def uniform64_torch(seed, position, columns):
    """Exact FP64 position-keyed 32-bit Murmur3 uniform draw in (0, 1)."""
    h = _murmur3_u32_torch(seed, position, columns)
    return (h.to(torch.float64) + 0.5) * 2.3283064365386963e-10


def gumbel_noise_torch(seed, position, columns):
    """Torch reference of the same position-keyed Murmur3 noise."""
    u = uniform32_torch(seed, position, columns)
    log_one_minus_u = torch.where(
        u < 0.25, torch.log1p(-u), (1.0 - u).clamp(min=5.960464477539063e-08).log()
    )
    return -(-log_one_minus_u).log()


@triton.jit
def _rotl32(value, shift: tl.constexpr):
    return (value << shift) | (value >> (32 - shift))


@triton.jit
def _mix(h, key):
    key *= 0xCC9E2D51
    key = _rotl32(key, 15)
    key *= 0x1B873593
    h ^= key
    return _rotl32(h, 13) * 5 + 0xE6546B64


@triton.jit
def _murmur3_u32(seed, position, columns):
    seed = seed.to(tl.int64)
    h = (seed ^ seed).to(tl.uint32)
    h = _mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
    h = _mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
    h = _mix(h, position.to(tl.uint32))
    h = _mix(h, columns.to(tl.uint32))
    h ^= 16
    h ^= h >> 16
    h *= 0x85EBCA6B
    h ^= h >> 13
    h *= 0xC2B2AE35
    return h ^ (h >> 16)


@triton.jit
def _uniform32(seed, position, columns):
    h = _murmur3_u32(seed, position, columns)
    hi = (h >> 16).to(tl.int32)
    lo = (h & 0xFFFF).to(tl.int32)
    return (
        hi.to(tl.float32) * 1.52587890625e-05
        + (lo.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    )


@triton.jit
def _uniform64(seed, position, columns):
    h = _murmur3_u32(seed, position, columns)
    hi = (h >> 16).to(tl.int32).to(tl.float64)
    lo = (h & 0xFFFF).to(tl.int32).to(tl.float64)
    return (hi * 65536.0 + (lo + 0.5)) * 2.3283064365386963e-10


@triton.jit
def gumbel_noise(seed, position, columns):
    u = _uniform32(seed, position, columns)
    # The winning tail is u -> 0; preserve its 32-bit source resolution.
    polynomial = 1.0 / 8.0
    polynomial = 1.0 / 7.0 + u * polynomial
    polynomial = 1.0 / 6.0 + u * polynomial
    polynomial = 1.0 / 5.0 + u * polynomial
    polynomial = 1.0 / 4.0 + u * polynomial
    polynomial = 1.0 / 3.0 + u * polynomial
    polynomial = 1.0 / 2.0 + u * polynomial
    polynomial = 1.0 + u * polynomial
    log_one_minus_u = tl.where(
        u < 0.25,
        -u * polynomial,
        tl.log(tl.maximum(1.0 - u, 5.960464477539063e-08)),
    )
    return -tl.log(-log_one_minus_u)
