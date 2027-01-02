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

"""The DeepSeek V4.1 shared expert stages (shu, sha, shd) on a slice of the
FFN plan, against the regular path's gfx950 MXFP8 decode GEMM and its fused
SiLU-and-multiply quantizer."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from monokernel_testing import fill, fill_words, payloads, words  # noqa: E402
from tokenspeed_kernel.ops.quantization import (  # noqa: E402
    silu_and_mul_quantize_fp8_group32,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (  # noqa: E402
    gluon_mm_mxfp8_decode_num_counters_gfx950,
    gluon_mm_mxfp8_decode_partial_scratch_gfx950,
    launch_gluon_mm_mxfp8_decode_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    layer,
    moe_input,
    seam,
    shared,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    FLASH_TP4,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import launch_tag  # noqa: E402

STEP = 11
LAYER = 4
ROWS = [1, 6, 12, 48]
H = FLASH_TP4.hidden
I = FLASH_TP4.inter


def _assert_near(got, want, scales=None):
    """At most 1% of ``got``'s bytes differ from ``want``'s, each by a little.

    With ``(got, want)`` group-32 ``scales`` the bytes are E4M3 codes: in a
    group whose exponents agree, a code sits at most one step off, or within
    7 (1/64 of the E4M3 range: the sums' rounding near zero) of the other.
    Without them they are UE8M0 exponents, at most one apart.
    """
    differ = got.view(torch.uint8) != want.view(torch.uint8)
    assert differ.float().mean().item() < 1e-2, differ.float().mean().item()
    if scales is None:
        diff = got.view(torch.uint8).int() - want.view(torch.uint8).int()
        assert (diff.abs() <= 1).all()
        return
    same = scales[0].view(torch.uint8) == scales[1].view(torch.uint8)
    same = same.repeat_interleave(32, -1).reshape(got.shape)
    g = got.view(torch.float8_e4m3fn).float()
    w = want.view(torch.float8_e4m3fn).float()
    near = (g - w).abs() <= torch.maximum(g.abs(), w.abs()) / 8 + 7
    assert (near | ~same).all(), (g - w)[same].abs().max().item()


def _e4m3(shape, g):
    """Random E4M3 codes (finite) and UE8M0 group scales near 1."""
    codes = torch.randint(0, 126, shape, generator=g, dtype=torch.uint8)
    codes |= torch.randint(0, 2, shape, generator=g, dtype=torch.uint8) << 7
    scales = torch.randint(
        118, 124, (*shape[:-1], shape[-1] // 32), generator=g, dtype=torch.uint8
    )
    return codes.view(torch.float8_e4m3fn).cuda(), scales.cuda()


def _regular_mm(a, a_scales, b, b_scales):
    m, k = a.shape
    n = b.shape[0]
    counters = torch.zeros(
        max(
            gluon_mm_mxfp8_decode_num_counters_gfx950(
                m, n, k, fp32_scales=False, preshuffled=False
            ),
            1,
        ),
        dtype=torch.int32,
        device="cuda",
    )
    return launch_gluon_mm_mxfp8_decode_gfx950(
        a,
        b,
        a_scales,
        b_scales,
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
        counters=counters,
        out=None,
        B_preshuffled=None,
        allocate_partials=gluon_mm_mxfp8_decode_partial_scratch_gfx950,
    )


@pytest.mark.parametrize("rows", ROWS)
def test_shared_expert_matches_regular_kernels(rows):
    g = torch.Generator().manual_seed(100 + rows)
    plan = layer.ffn_plan(
        FLASH_TP4, rows, 1 if rows == 1 else 6, False, False, None, False
    ).only(("shu", "sha", "shd"))
    tag = launch_tag(STEP, LAYER)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    x_codes, x_scales = _e4m3((rows, H), g)
    w13, w13_s = _e4m3((2 * I, H), g)
    w2, w2_s = _e4m3((H, I), g)
    # The MoE input's E4M3 encoding, as xq stores it, and its flags.
    for r in range(rows):
        xw = torch.zeros(moe_input.xw_words(H), dtype=torch.int32, device="cuda")
        w8 = moe_input.x8_word(H)
        xw[w8 : w8 + H // 4] = x_codes[r].view(torch.int32)
        xw[moe_input.x8s_word(H) :] = x_scales[r].view(torch.int32)
        fill_words(scratch, plan, "xw", xw, row=r)
    fill(
        scratch,
        plan,
        "xflag",
        torch.ones(H // 128, dtype=torch.int32, device="cuda"),
        tag,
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
        norm_ops=(dummy,),
        router_ops=(dummy, dummy),
        shared_ops=(w13, w13_s, w2, w2_s),
        expert_ops=(dummy,) * 5 + (0,) * 8,
        trace_buf=None,
    )
    torch.cuda.synchronize()
    gate_up = _regular_mm(x_codes, x_scales, w13, w13_s)
    h_codes, h_scales = silu_and_mul_quantize_fp8_group32(gate_up, 10.0)
    hsw = torch.stack(
        [words(scratch, plan, "hsw", shared.hsw_words(I), row=r) for r in range(rows)]
    )
    # Packed rows (a sliced row keeps its parent's stride).
    got_codes = torch.empty(rows, I // 4, dtype=torch.int32, device="cuda")
    got_codes.copy_(hsw[:, : I // 4])
    got_codes = got_codes.view(torch.uint8)
    got_scales = hsw[:, I // 4 :].to(torch.uint8).clone()
    # The gate / up sums add in another order than the regular GEMM's (scaled
    # MFMA K steps on warp-group chains), and the sigmoid is TokenSpeed's
    # math, not its libdevice call: a code may land one step off where the
    # product sits on a rounding boundary.
    _assert_near(got_scales, h_scales)
    _assert_near(got_codes, h_codes, (got_scales, h_scales))
    # The down projection of the kernel's own intermediate (its warp-group
    # chains add in another order than the regular GEMM's).
    want = _regular_mm(
        got_codes.view(torch.float8_e4m3fn), got_scales.contiguous(), w2, w2_s
    )
    # The rank's partial in sloc (seam.shared_local), else rank 0's in spart
    # (every peer is this rank here): tagged pairs up to the seam's pair
    # rows, else words.
    sd = torch.stack(
        [
            (
                payloads(scratch, plan, "sloc", H // 2, tag, row=r)
                if seam.shared_local(rows)
                else (
                    payloads(scratch, plan, "spart", H // 2, tag, row=r)
                    if rows <= seam.PAIR_ROWS
                    else words(scratch, plan, "spart", H // 2, row=r)
                )
            )
            for r in range(rows)
        ]
    ).view(torch.bfloat16)
    torch.testing.assert_close(
        sd.float(),
        want.float(),
        rtol=2**-6,
        atol=2**-7 * want.float().abs().max().item(),
    )
