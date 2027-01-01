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

"""Check the complete fractional grid and uniform vocabulary normalizers."""

import hashlib

import torch
from deepinfer_cases import _DEVICE
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.thirdparty.deepinfer.triton._math import (
    EXP2_COEFFICIENTS,
    _exp,
    _exp2_mantissa,
    _log,
)
from tokenspeed_kernel.thirdparty.deepinfer.triton.sampling import _LAUNCH_OPTIONS


@triton.jit
def _mantissas(table, out):
    index = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    tl.store(out + index, _exp2_mantissa(index, table))


@triton.jit
def _uniform(table, logs, inv):
    index = tl.program_id(0) * 128 + tl.arange(0, 128)
    value = _log((index + 1).to(tl.float32))
    tl.store(logs + index, value)
    tl.store(inv + index, _exp(-value, table))


def _digest(tensor):
    return hashlib.sha256(tensor.cpu().numpy().tobytes()).hexdigest()


def test_cuda_exponential_and_log_rounding():
    # Frozen B300 results in ascending input order. For q/2**23 take
    # the 24-bit significand of ex2.approx.ftz.f32, including the hidden bit.
    table = torch.tensor(EXP2_COEFFICIENTS, device=_DEVICE, dtype=torch.int32)
    mantissa = torch.empty(1 << 23, device=_DEVICE, dtype=torch.int32)
    _mantissas[(mantissa.numel() // 1024,)](table, mantissa, **_LAUNCH_OPTIONS)
    assert (
        _digest(mantissa)
        == "629a6b6f8ed8a91f6f5842e3c432d400cd663024471e11e7dbc1b27ca58d1a92"
    )
    # The full CUDA FP32 log(n) and exp(-log(n)), n=1..163840.
    logs = torch.empty(163840, device=_DEVICE, dtype=torch.float32)
    inv = torch.empty_like(logs)
    _uniform[(logs.numel() // 128,)](table, logs, inv, **_LAUNCH_OPTIONS)
    assert (
        _digest(logs)
        == "50d98b28aea0b56c4505b5769350143d4be14bc42df9fc075859bd7b859ca1bf"
    )
    assert (
        _digest(inv)
        == "f205370c29884512d4f5057a2fe9a90dfbefe0a6c49f0658093b6883a83186dc"
    )


@triton.jit
def _rounding_cases(table, x, out):
    lane = tl.arange(0, 64)
    value = tl.load(x + lane)
    tl.store(out + lane, _exp(-value, table))
    tl.store(out + 64 + lane, _log(value))


def test_residual_midpoints():
    # Frozen CUDA results where rounding the residual to nearest before
    # adding it to the leading term loses the bit that breaks an FP32 tie.
    bits = torch.tensor(
        [0x3B5D1ABF, 0x40F79571, 0x3F4F313B, 0x3FCF313B], dtype=torch.int32
    )
    x = bits.view(torch.float32).repeat(16).to(_DEVICE)
    table = torch.tensor(EXP2_COEFFICIENTS, device=_DEVICE, dtype=torch.int32)
    out = x.new_empty((2, 64))
    _rounding_cases[(1,)](table, x, out, **_LAUNCH_OPTIONS)
    actual = out.cpu().view(torch.uint32)
    assert actual[0, :2].tolist() == [0x3F7F2344, 0x39E4CA36]
    assert actual[1, 2:4].tolist() == [0xBE589B57, 0x3EF69684]
