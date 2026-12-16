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

"""Two chained RDNA4 monokernel MXFP4 GEMV stages against the regular path
(mxfp4_quantize, then the RDNA4 decode GEMM, per projection): bit for bit."""

from __future__ import annotations

import pytest
import torch
from utils import is_rdna4

if not is_rdna4():
    pytest.skip("AMD RDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.activation.triton import silu_and_mul  # noqa: E402
from tokenspeed_kernel.ops.quantization.triton import mxfp4_quantize  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx120x.gemm import (  # noqa: E402
    launch_gluon_mm_mxfp4_decode_gfx120x,
)
from tokenspeed_kernel_amd.ops.gfx120x.monokernel import mailbox, mx  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    Plan,
    Stage,
    launch_tag,
)

GRID = 32
NUM_WARPS = 16


@gluon.jit
def two_gemv_kernel(
    scratch,
    step,
    W1,
    S1,
    W2,
    S2,
    PLAN: gl.constexpr,
    N1: gl.constexpr,
    K1: gl.constexpr,
    N2: gl.constexpr,
    KMAX: gl.constexpr,
):
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN)
    act = mx.allocate_activation(1, KMAX)
    mx.load_activation(mb, "x", act, K1)
    mx.gemv(mb, "g1", act, W1, S1, N1, K1, mx.put_mxfp4, "y", ())
    mx.load_activation(mb, "y", act, N1)
    mx.gemv(mb, "g2", act, W2, S2, N2, N1, mx.put_mxfp4, "z", ())


def _pairs(tag: int, values: torch.Tensor) -> torch.Tensor:
    return (tag << 32) | (values.to(torch.int64) & 0xFFFFFFFF)


@pytest.mark.parametrize("n1,k1,n2", [(2048, 1024, 1024), (17408, 5120, 5120)])
def test_two_gemv_stages_match_regular_path(n1: int, k1: int, n2: int) -> None:
    torch.manual_seed(n1)
    w1 = torch.randint(0, 256, (n1, k1 // 2), dtype=torch.uint8, device="cuda")
    s1 = torch.randint(118, 124, (n1, k1 // 32), dtype=torch.uint8, device="cuda")
    w2 = torch.randint(0, 256, (n2, n1 // 2), dtype=torch.uint8, device="cuda")
    s2 = torch.randint(118, 124, (n2, n1 // 32), dtype=torch.uint8, device="cuda")
    regions = (
        ("x", mx.region_pairs(k1)),
        ("y", mx.region_pairs(n1)),
        ("z", mx.region_pairs(n2)),
    )
    plan = Plan(
        grid=GRID,
        stages=(
            Stage("g1", n1 // 32, 0, reads=("x",), writes=("y",)),
            Stage("g2", n2 // 32, 0, reads=("y",), writes=("z",)),
        ),
        regions=regions,
        rows=1,
        chain=1,
        external=("x",),
    )
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    for step in (1, 2):
        x = (torch.randn((1, k1), device="cuda") * 3).to(torch.bfloat16)
        xa, xs = mxfp4_quantize(x)
        tag = launch_tag(step, 0)
        base = plan.offset("x")
        scratch[base : base + k1 // 8] = _pairs(tag, xa.view(torch.int32)[0])
        scratch[base + k1 // 8 : base + k1 // 8 + k1 // 32] = _pairs(tag, xs[0])
        two_gemv_kernel[(GRID,)](
            scratch,
            torch.full((1,), step, dtype=torch.int32, device="cuda"),
            w1.view(torch.int32),
            s1,
            w2.view(torch.int32),
            s2,
            plan.key,
            n1,
            k1,
            n2,
            max(n1, k1),
            num_warps=NUM_WARPS,
        )
        y = launch_gluon_mm_mxfp4_decode_gfx120x(x, w1, s1)
        ya, ys = mxfp4_quantize(y)
        z = launch_gluon_mm_mxfp4_decode_gfx120x(y, w2, s2)
        za, zs = mxfp4_quantize(z)
        base = plan.offset("z")
        got = (scratch[base : base + n2 // 8 + n2 // 32] & 0xFFFFFFFF).to(torch.int32)
        torch.testing.assert_close(
            got[: n2 // 8], za.view(torch.int32)[0], rtol=0, atol=0
        )
        torch.testing.assert_close(
            got[n2 // 8 :], zs[0].to(torch.int32), rtol=0, atol=0
        )


@gluon.jit
def swiglu_kernel(
    scratch, step, W, S, PLAN: gl.constexpr, NH: gl.constexpr, K: gl.constexpr
):
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN)
    act = mx.allocate_activation(1, K)
    mx.load_activation(mb, "x", act, K)
    mx.gemv(mb, "gu", act, W, S, NH, K, mx.put_swiglu_mxfp4, "y", (), PAIR=NH)


def test_swiglu_gemv_matches_regular_path() -> None:
    torch.manual_seed(3)
    nh, k = 17408, 5120
    w = torch.randint(0, 256, (2 * nh, k // 2), dtype=torch.uint8, device="cuda")
    s = torch.randint(118, 124, (2 * nh, k // 32), dtype=torch.uint8, device="cuda")
    plan = Plan(
        grid=GRID,
        stages=(Stage("gu", nh // 32, 0, reads=("x",), writes=("y",)),),
        regions=(("x", mx.region_pairs(k)), ("y", mx.region_pairs(nh))),
        rows=1,
        chain=1,
        external=("x",),
    )
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    x = (torch.randn((1, k), device="cuda") * 3).to(torch.bfloat16)
    xa, xs = mxfp4_quantize(x)
    tag = launch_tag(1, 0)
    base = plan.offset("x")
    scratch[base : base + k // 8] = _pairs(tag, xa.view(torch.int32)[0])
    scratch[base + k // 8 : base + k // 8 + k // 32] = _pairs(tag, xs[0])
    swiglu_kernel[(GRID,)](
        scratch,
        torch.ones(1, dtype=torch.int32, device="cuda"),
        w.view(torch.int32),
        s,
        plan.key,
        nh,
        k,
        num_warps=NUM_WARPS,
    )
    gate_up = launch_gluon_mm_mxfp4_decode_gfx120x(x, w, s)
    ya, ys = mxfp4_quantize(
        silu_and_mul(gate_up, torch.empty((1, nh), dtype=torch.bfloat16, device="cuda"))
    )
    base = plan.offset("y")
    got = (scratch[base : base + nh // 8 + nh // 32] & 0xFFFFFFFF).to(torch.int32)
    torch.testing.assert_close(got[: nh // 8], ya.view(torch.int32)[0], rtol=0, atol=0)
    torch.testing.assert_close(got[nh // 8 :], ys[0].to(torch.int32), rtol=0, atol=0)
