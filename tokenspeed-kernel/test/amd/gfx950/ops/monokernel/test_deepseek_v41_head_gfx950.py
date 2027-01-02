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
of the FFN plan, against an FP32 reference of the E4M3 wo_a (the attention
output rounded to group-32 E4M3, as the reference rounds it) and the
regular MXFP8 decode GEMM.
"""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from monokernel_testing import payloads, words  # noqa: E402
from test_deepseek_v41_shared_gfx950 import _e4m3, _regular_mm  # noqa: E402
from tokenspeed_kernel.ops.model.deepseek_v41.monokernel import (  # noqa: E402
    deepseek_v41_woa_codes,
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


def quantize_groups(x: torch.Tensor):
    """Group-32 E4M3 codes and UE8M0 exponents of FP32 ``x [..., K]``, as the
    launch rounds them (``moe_input._quantize_e4m3``)."""
    g = x.reshape(*x.shape[:-1], -1, 32)
    amax = g.abs().amax(dim=-1).clamp_min(1.0e-4)
    bits = (amax * (1.0 / 448.0)).view(torch.int32)
    e = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    scale = (e << 23).view(torch.float32)
    codes = (g * (1.0 / scale)[..., None]).to(torch.float8_e4m3fn)
    return codes.reshape(x.shape), e.to(torch.uint8)


def dequantize_groups(codes: torch.Tensor, exponents: torch.Tensor):
    scale = torch.exp2(exponents.float() - 127.0).repeat_interleave(32, dim=-1)
    return codes.float() * scale


def woa_reference(attn: torch.Tensor, woa: torch.Tensor, woa_s: torch.Tensor):
    """wob's input codes and exponents ``[rows, groups 1024]``: the attention
    output ``[rows, heads, 512]`` rounded to group-32 E4M3, times wo_a's E4M3
    codes ``[groups, 1024, 4096]`` and exponents in FP32, rounded to BF16."""
    rows, groups = attn.shape[0], woa.shape[0]
    x = dequantize_groups(*quantize_groups(attn.float().view(rows, groups, 4096)))
    out = torch.einsum("rgk,gnk->rgn", x, dequantize_groups(woa, woa_s))
    return quantize_groups(out.bfloat16().float().reshape(rows, groups * 1024))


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
    woa, woa_s = _e4m3((groups * 1024, 4096), g)
    woa, woa_s = woa.view(groups, 1024, 4096), woa_s.view(groups, 1024, 128)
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
        head_ops=(attn, attn.stride(0), woa, woa_s, wob, wob_s),
    )
    torch.cuda.synchronize()
    codes, scales = woa_reference(attn, woa, woa_s)
    tag = launch_tag(STEP, LAYER)
    # woa's output as tagged pairs from 2 to 8 rows, else as words.
    wow = torch.stack(
        [
            (
                payloads(scratch, plan, "wowp", head.wow_words(dims.world), tag, row=r)
                if 1 < rows <= 8
                else words(scratch, plan, "wow", head.wow_words(dims.world), row=r)
            )
            for r in range(rows)
        ]
    )
    got_codes = torch.empty(rows, width // 4, dtype=torch.int32, device="cuda")
    got_codes.copy_(wow[:, : width // 4])
    got = dequantize_groups(
        got_codes.view(torch.float8_e4m3fn), wow[:, width // 4 :].to(torch.uint8)
    )
    want_woa = dequantize_groups(codes, scales)
    # The K-split chains add in another order than the reference's sums: a
    # BF16 rounding, then an E4M3 code, can differ.
    torch.testing.assert_close(
        got, want_woa, rtol=2**-3, atol=2**-6 * want_woa.abs().max().item()
    )
    # wob from woa's own codes: a code woa rounds otherwise than the
    # reference would move wob's sums by more than their rounding.
    want = _regular_mm(
        got_codes.view(torch.float8_e4m3fn),
        wow[:, width // 4 :].to(torch.uint8).contiguous(),
        wob,
        wob_s,
    )
    # The partials as tagged pairs up to PAIR_ROWS rows, else as words.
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


def test_woa_codes_hold_a_dequantized_fp8_weight_exactly():
    """A BF16 wo_a dequantized from group-32 E4M3 codes and power-of-two
    scales encodes back to codes that dequantize to it exactly; a group no
    such codes hold (1.0 next to 1.0078125) has none."""
    g = torch.Generator().manual_seed(17)
    codes, scales = _e4m3((2 * 1024, 4096), g)
    woa = dequantize_groups(codes, scales).bfloat16().view(2, 1024, 4096)
    encoded = deepseek_v41_woa_codes(woa)
    assert encoded is not None
    got_codes, got_scales = encoded
    assert got_codes.dtype == torch.float8_e4m3fn and got_codes.shape == woa.shape
    assert got_scales.dtype == torch.uint8 and got_scales.shape == (2, 1024, 128)
    assert torch.equal(dequantize_groups(got_codes, got_scales).bfloat16(), woa)
    woa[0, 0, :2] = torch.tensor([1.0, 1.0078125], dtype=torch.bfloat16)
    assert deepseek_v41_woa_codes(woa) is None
