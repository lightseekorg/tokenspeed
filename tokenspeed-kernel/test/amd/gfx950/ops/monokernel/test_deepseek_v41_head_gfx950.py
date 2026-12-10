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

"""Tests of the DeepSeek V4.1 attention output projections.

The DeepSeek V4.1 attention output projections (woa, wob) on a slice
of the FFN plan, against grouped_bf16_projection_quantize_fp8 and the regular
MXFP8 decode GEMM.
"""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from monokernel_testing import payloads, words  # noqa: E402
from test_deepseek_v41_shared_gfx950 import _e4m3, _regular_mm  # noqa: E402
from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    grouped_bf16_projection_quantize_fp8,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    head,
    layer,
    seam,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    FLASH_TP4,
    Dims,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import launch_tag  # noqa: E402

STEP = 13
LAYER = 5
H = FLASH_TP4.hidden


@pytest.mark.parametrize(
    "rows,dims",
    [
        (1, FLASH_TP4),
        (6, FLASH_TP4),
        (12, FLASH_TP4),
        (24, FLASH_TP4),
        (6, Dims(hidden=H, inter=1152, world=2)),
    ],
)
def test_output_projections_match_regular_kernels(rows, dims):
    g = torch.Generator().manual_seed(500 + rows)
    groups = head.groups(dims.world)
    width = groups * 1024
    attn = (torch.randn(rows, 8 * groups, 512, generator=g) / 4).bfloat16().cuda()
    woa = (torch.randn(groups, 1024, 4096, generator=g) / 64).bfloat16().cuda()
    wob, wob_s = _e4m3((H, width), g)
    plan = layer.ffn_plan(
        dims, rows, 1 if rows == 1 else 6, False, True, None, False
    ).only(("woa", "wob"))
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    dummy = torch.zeros(1, device="cuda")
    # Every peer base at 0: the peer stores land in this rank's mailbox.
    layer.launch_gluon_deepseek_v41_ffn_gfx950(
        plan,
        scratch=scratch,
        step=torch.full((1,), STEP, dtype=torch.int32, device="cuda"),
        layer=LAYER,
        bases=torch.zeros(dims.world, dtype=torch.int64, device="cuda"),
        parity=0,
        rank=0,
        seam_ops=(dummy,) * 12,
        norm_ops=(dummy,),
        router_ops=(dummy, dummy),
        shared_ops=(dummy,) * 4,
        expert_ops=(dummy,) * 5 + (0,) * 8,
        trace_buf=None,
        head_ops=(attn, attn.stride(0), woa, wob, wob_s),
    )
    torch.cuda.synchronize()
    codes, scales = grouped_bf16_projection_quantize_fp8(
        attn.view(rows, groups, 4096), woa
    )
    wow = torch.stack(
        [
            words(scratch, plan, "wow", head.wow_words(dims.world), row=r)
            for r in range(rows)
        ]
    )
    got_codes = torch.empty(rows, width // 4, dtype=torch.int32, device="cuda")
    got_codes.copy_(wow[:, : width // 4])
    assert torch.equal(
        got_codes.view(torch.uint8), codes.view(torch.uint8).view(rows, -1)
    )
    assert torch.equal(wow[:, width // 4 :].to(torch.uint8), scales)
    want = _regular_mm(codes.view(rows, -1), scales, wob, wob_s)
    # The partials as tagged pairs up to PAIR_ROWS rows, else as words.
    tag = launch_tag(STEP, LAYER)
    apart = torch.stack(
        [
            (
                payloads(scratch, plan, "apart", H // 2, tag, row=r)
                if rows <= seam.PAIR_ROWS
                else words(scratch, plan, "apart", H // 2, row=r)
            )
            for r in range(rows)
        ]
    ).view(torch.bfloat16)
    # wo_b's warp-group chains add in another order than the regular
    # GEMM's single chain.
    torch.testing.assert_close(
        apart.float(),
        want.float(),
        rtol=2**-6,
        atol=2**-7 * want.float().abs().max().item(),
    )
