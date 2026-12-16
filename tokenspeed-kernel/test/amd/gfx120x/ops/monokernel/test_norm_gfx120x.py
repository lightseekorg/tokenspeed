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

"""RDNA4 monokernel residual add + Gemma RMSNorm feeding an MXFP4 GEMV,
against the regular gemma_rmsnorm + MXFP4 linear."""

from __future__ import annotations

import pytest
import torch
from utils import is_rdna4

if not is_rdna4():
    pytest.skip("AMD RDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.layernorm import gemma_rmsnorm  # noqa: E402
from tokenspeed_kernel.ops.quantization.triton import mxfp4_quantize  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx120x.gemm import (  # noqa: E402
    launch_gluon_mm_mxfp4_decode_gfx120x,
)
from tokenspeed_kernel_amd.ops.gfx120x.monokernel import mailbox, mx, norm  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage  # noqa: E402

GRID = 32
NUM_WARPS = 16
H, N = 5120, 2048


@gluon.jit
def norm_gemv_kernel(scratch, step, X, R, R_OUT, NW_, W, S, eps, PLAN: gl.constexpr):
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN)
    act = mx.allocate_activation(1, 5120)
    index, valid = norm.row_index(5120)
    x = gl.load(X + index, mask=valid, other=0.0).to(gl.float32)
    r = gl.load(R + index, mask=valid, other=0.0).to(gl.float32)
    residual = norm.add_gemma_rmsnorm(x, r, NW_, eps, act, 0, 5120)
    if gl.program_id(0) == 0:
        gl.store(R_OUT + index, residual, mask=valid)
    mx.gemv(mb, "g", act, W, S, 2048, 5120, mx.put_mxfp4, "y", ())


def test_norm_then_gemv_matches_regular_path() -> None:
    torch.manual_seed(0)
    x = (torch.randn((1, H), device="cuda") * 2).to(torch.bfloat16)
    residual = (torch.randn((1, H), device="cuda") * 4).to(torch.bfloat16)
    norm_w = (torch.randn(H, device="cuda") * 0.1).to(torch.bfloat16)
    w = torch.randint(0, 256, (N, H // 2), dtype=torch.uint8, device="cuda")
    s = torch.randint(118, 124, (N, H // 32), dtype=torch.uint8, device="cuda")
    plan = Plan(
        grid=GRID,
        stages=(Stage("g", N // 32, 0, writes=("y",)),),
        regions=(("y", mx.region_pairs(N)),),
        rows=1,
        chain=1,
    )
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    residual_out = torch.empty_like(residual)
    norm_gemv_kernel[(GRID,)](
        scratch,
        torch.ones(1, dtype=torch.int32, device="cuda"),
        x,
        residual,
        residual_out,
        norm_w,
        w.view(torch.int32),
        s,
        1e-6,
        plan.key,
        num_warps=NUM_WARPS,
    )
    normed, new_residual = gemma_rmsnorm(x.clone(), norm_w, 1e-6, residual.clone())
    xa, xs = mxfp4_quantize(normed)
    y = launch_gluon_mm_mxfp4_decode_gfx120x(normed, w, s)
    ya, ys = mxfp4_quantize(y)
    torch.testing.assert_close(residual_out, new_residual, rtol=0, atol=0)
    base = plan.offset("y")
    got = (scratch[base : base + N // 8 + N // 32] & 0xFFFFFFFF).to(torch.int32)
    # The sum of squares runs in another order: rarely a BF16 normed value,
    # and so an output code, differs.
    assert (got[: N // 8] == ya.view(torch.int32)[0]).float().mean() > 0.97
    torch.testing.assert_close(got[N // 8 :], ys[0].to(torch.int32), rtol=0, atol=1)
