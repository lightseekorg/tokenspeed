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
from tokenspeed_kernel.ops.residual import ergo_residual_norm
from tokenspeed_kernel.ops.residual._triton.ergo_boundary import (
    _ergo_boundary_kernel,
)
from torch.nn import functional as F
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")

EPS = 1e-12


def _rms(x, weight):
    return F.rms_norm(x.float(), weight.shape, weight, EPS)


def _gains(width):
    gain = lambda: 1 + 0.5 * torch.randn(width, device="cuda")  # noqa: E731
    scale = 3 * torch.randn(width, device="cuda")
    gate = scale.sigmoid()
    carry = (1 + gate).sqrt() * (-0.5 * F.softplus(scale)).exp()
    return gain(), gain(), gain(), gate, carry


def _rows(rows, width):
    # Residual rows whose RMS spans four decades, as the stream grows.
    magnitude = 10 ** (4 * torch.rand(rows, 1, device="cuda") - 1)
    residual = torch.randn(rows, width, device="cuda") * magnitude
    branch = torch.randn(rows, width, device="cuda").bfloat16()
    shared = (8 * torch.randn(rows, width, device="cuda")).bfloat16()
    return residual, branch, shared


def _boundary(residual, next_weight, branch, post, gate, carry, shared, shared_w):
    return ergo_residual_norm(
        residual,
        next_weight,
        EPS,
        branch=branch,
        post_weight=post,
        branch_coef=gate,
        residual_coef=carry,
        shared=shared,
        shared_weight=shared_w,
        tap=branch is not None,
        out_dtype=torch.bfloat16,
    )


@pytest.mark.parametrize("width", [8192, 96])
@pytest.mark.parametrize("rows", [1, 7, 288, 1000])
@pytest.mark.parametrize("with_shared", [False, True])
def test_ergo_boundary_matches_eager_norms_and_gate(width, rows, with_shared):
    torch.manual_seed(rows + width)
    post, next_weight, shared_w, gate, carry = _gains(width)
    residual, branch, shared = _rows(rows, width)
    if not with_shared:
        shared = None
    out, next_input, tap = _boundary(
        residual, next_weight, branch, post, gate, carry, shared, shared_w
    )
    projected = branch
    if shared is not None:
        projected = branch + _rms(shared, shared_w).bfloat16()
    expected = gate * _rms(projected, post) + carry * residual
    # A shared row's norm can move a BF16 rounding of the branch by one unit.
    atol = 1e-2 if shared is not None else 1e-5
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=atol)
    assert torch.equal(tap, out.bfloat16())
    torch.testing.assert_close(
        next_input.float(),
        _rms(out, next_weight).bfloat16().float(),
        rtol=2**-7,
        atol=0,
    )
    # An FP32 branch rounds to BF16 before anything else.
    rounded, _, _ = _boundary(
        residual, next_weight, branch.float(), post, gate, carry, shared, shared_w
    )
    assert torch.equal(rounded, out)


def test_ergo_initial_norm_and_empty_batch():
    torch.manual_seed(0)
    residual, _, _ = _rows(37, 8192)
    weight = 1 + torch.randn(8192, device="cuda")
    out, next_input, tap = _boundary(
        residual, weight, None, None, None, None, None, None
    )
    assert out is residual and tap is None
    torch.testing.assert_close(
        next_input.float(),
        _rms(residual, weight).bfloat16().float(),
        rtol=2**-7,
        atol=0,
    )
    post, next_weight, shared_w, gate, carry = _gains(8192)
    empty, branch, shared = _rows(0, 8192)
    out, next_input, tap = _boundary(
        empty, next_weight, branch, post, gate, carry, shared, shared_w
    )
    assert out.shape == next_input.shape == tap.shape == (0, 8192)


def test_ergo_boundary_row_count_does_not_recompile():
    post, next_weight, shared_w, gate, carry = _gains(256)
    for rows in (1, 16, 17):
        residual, branch, shared = _rows(rows, 256)
        _boundary(residual, next_weight, branch, post, gate, carry, shared, shared_w)
    with assert_no_triton_compile(_ergo_boundary_kernel):
        for rows in (2, 32, 33, 300, 4097):
            residual, branch, shared = _rows(rows, 256)
            _boundary(
                residual, next_weight, branch, post, gate, carry, shared, shared_w
            )
