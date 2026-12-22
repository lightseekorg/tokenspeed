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

"""The DeepSeek V4.1 MoE input and routing stages (nrm, xq, router, topk) on
a slice of the FFN plan, against TokenSpeed's quantizers and its gfx950
router and top-k kernels."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from monokernel_testing import fill, fill_words, mxfp4, payloads, words  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe import (  # noqa: E402
    launch_gluon_router_sqrt_softplus_topk_gemv_gfx950,
    launch_gluon_sqrt_softplus_topk_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    layer,
    moe_input,
    router,
    seam,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    FLASH_TP4,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import launch_tag  # noqa: E402

STEP = 9
LAYER = 2
ROWS = [1, 6, 12, 48]
H = FLASH_TP4.hidden


def _quantize_e4m3(x: torch.Tensor):
    """The V4.1 reference group-32 E4M3 quantizer (``v41_quantize_fp8``)."""
    grouped = x.float().unflatten(-1, (-1, 32))
    unrounded = grouped.abs().amax(-1).clamp_min(1e-4) * (1.0 / 448.0)
    bits = unrounded.contiguous().view(torch.int32)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    scales = (exponent << 23).view(torch.float32)
    codes = (grouped / scales.unsqueeze(-1)).clamp(-448, 448).flatten(-2)
    return codes.to(torch.float8_e4m3fn), exponent.to(torch.uint8)


@pytest.mark.parametrize("rows", ROWS)
def test_moe_input_and_routing_match_regular_kernels(rows):
    g = torch.Generator().manual_seed(rows)
    plan = layer.ffn_plan(
        FLASH_TP4, rows, 1 if rows == 1 else 6, False, False, None, False
    ).only(("nrm", "xq", "router", "topk"))
    tag = launch_tag(STEP, LAYER)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    y = (torch.randn(rows, H, generator=g) * 2).bfloat16().cuda()
    norm_w = (1 + torch.randn(H, generator=g) / 8).bfloat16().cuda()
    gate_w = (torch.randn(384, H, generator=g) / 64).bfloat16().cuda()
    bias = (torch.randn(384, generator=g) / 16).cuda()
    # The seam's outputs: y as words, its flags and the y^2 partials.
    tasks = H // 32
    partials = y.float().view(rows, tasks, 32).square().sum(-1)
    for r in range(rows):
        fill_words(scratch, plan, "yw", y[r].view(torch.int32), row=r)
        fill(scratch, plan, "yp", y[r].view(torch.int32), tag, row=r)
        sp = torch.zeros(tasks, int(seam.SP), device="cuda")
        sp[:, 0] = partials[r]
        fill(scratch, plan, "sp", sp.view(torch.int32), tag, row=r)
    fill(
        scratch, plan, "yflag", torch.ones(tasks, dtype=torch.int32, device="cuda"), tag
    )
    dummy = torch.zeros(1, device="cuda")
    layer.launch_gluon_deepseek_v41_ffn_gfx950(
        plan,
        scratch=scratch,
        step=torch.full((1,), STEP, dtype=torch.int32, device="cuda"),
        layer=LAYER,
        bases=torch.zeros(FLASH_TP4.world, dtype=torch.int64, device="cuda"),
        parity=0,
        rank=0,
        seam_ops=(dummy,) * 12,
        norm_ops=(norm_w,),
        router_ops=(gate_w, bias),
        shared_ops=(dummy,) * 4,
        expert_ops=(dummy,) * 5 + (0,) * 8,
        trace_buf=None,
    )
    torch.cuda.synchronize()
    xw = torch.stack(
        [words(scratch, plan, "xw", moe_input.xw_words(H), row=r) for r in range(rows)]
    )
    rs = torch.stack(
        [
            payloads(scratch, plan, "rs", 1, tag, row=r).view(torch.float32)
            for r in range(rows)
        ]
    )
    want_rs = torch.rsqrt(partials.double().sum(-1, keepdim=True) / H + layer.RMS_EPS)
    torch.testing.assert_close(rs.double(), want_rs, rtol=1e-6, atol=0)
    # x with the launch's own rs: the norm's arithmetic bit for bit.
    x = ((y.float() * rs) * norm_w.float()).bfloat16()
    got_x = xw[:, : H // 2].contiguous().view(torch.bfloat16)
    assert torch.equal(got_x, x)
    w4 = moe_input.x4_word(H)
    w4s = moe_input.x4s_word(H)
    w8 = moe_input.x8_word(H)
    w8s = moe_input.x8s_word(H)
    want4, want4s = mxfp4(x)
    assert torch.equal(xw[:, w4:w4s].contiguous().view(torch.uint8), want4)
    assert torch.equal(
        xw[:, w4s:w8].contiguous().view(torch.uint8), want4s.view(rows, -1)
    )
    want8, want8s = _quantize_e4m3(x)
    assert torch.equal(
        xw[:, w8:w8s].contiguous().view(torch.uint8), want8.view(torch.uint8)
    )
    assert torch.equal(xw[:, w8s:].contiguous().view(torch.uint8), want8s)
    # The router partials: the regular kernel's partials applied to y times
    # the norm weight (the norm scale applies to their sum; up to 16 rows
    # the launch's partials split K otherwise), and the top-k: the regular
    # kernel's top-k applied to their sum times the norm scale.
    want_parts = launch_gluon_router_sqrt_softplus_topk_gemv_gfx950(
        (y.float() * norm_w.float()).bfloat16(), gate_w
    )
    got_parts = torch.stack(
        [
            payloads(scratch, plan, "lg", H // router.slice_k(rows) * 384, tag, row=r)
            .view(torch.float32)
            .view(-1, 384)
            for r in range(rows)
        ],
        dim=1,
    )
    if got_parts.shape == want_parts.shape:
        assert torch.equal(got_parts, want_parts)
    else:
        want = want_parts.sum(0)
        torch.testing.assert_close(
            got_parts.sum(0), want, rtol=1e-5, atol=1e-5 * want.abs().max().item()
        )
    logits = got_parts[0]
    for part in got_parts[1:]:
        logits = logits + part
    weights, ids, _ = launch_gluon_sqrt_softplus_topk_gfx950(
        (logits * rs)[None], 6, True, bias, None, None, False, 1.5
    )
    rt = torch.stack(
        [payloads(scratch, plan, "rt", 12, tag, row=r) for r in range(rows)]
    )
    assert torch.equal(rt[:, :6], ids.to(torch.int32))
    assert torch.equal(rt[:, 6:].view(torch.float32), weights.float())
