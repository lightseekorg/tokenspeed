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

"""Tests of the DeepSeek V4.1 attention core (att, atc).

The DeepSeek V4.1 attention core (att, atc) on a slice of the FFN plan,
against the regular selected_attention_rope.
"""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from monokernel_testing import words  # noqa: E402
from tokenspeed_kernel.ops.attention import dsv41  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    core,
    layer,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    Dims,
)

STEP = 11
LAYER = 3


def _arena(rows, fmt, pad):
    """Place ``rows`` in a padded paged cache.

    ``rows`` in a paged cache of format ``fmt`` whose pages are ``pad``
    bytes apart past their records (rows at slots ``0 ..``).
    """
    width = {"swa": 528, "global": 288}[fmt]
    pages = (rows.shape[0] + 63) // 64
    stride = 64 * width + pad
    raw = torch.zeros(pages * stride, dtype=torch.uint8, device="cuda")
    cache = raw.as_strided((pages, 64, width), (stride, width, 1))
    dsv41.cache_scatter(rows, cache, torch.arange(rows.shape[0], device="cuda"), fmt)
    return cache


# A global width of 0: a layer that attends only its window (the runtime's
# placeholder global operands: one page, no slots).
@pytest.mark.parametrize(
    "rows,world,glb_w",
    [
        (1, 4, 512),
        (6, 4, 512),
        (12, 4, 512),
        (24, 4, 512),
        (48, 4, 512),
        (6, 2, 512),
        (1, 4, 0),
        (6, 4, 0),
        (24, 4, 0),
    ],
)
def test_attention_core_matches_regular_kernels(rows, world, glb_w):
    g = torch.Generator().manual_seed(7 + rows)
    heads = core.local_heads(world)
    swa = _arena(torch.randn(512, 512, generator=g).bfloat16().cuda(), "swa", 512)
    glb = _arena(torch.randn(4096, 512, generator=g).bfloat16().cuda(), "global", 256)
    # Negative slots and slots past the cache read nothing.
    swa_slots = torch.randint(-2, 512, (rows, 128), generator=g).int().cuda()
    glb_slots = torch.randint(-1, 4200, (rows, 512), generator=g).int().cuda()
    swa_lens = torch.randint(0, 129, (rows,), generator=g)
    glb_lens = torch.randint(0, 513, (rows,), generator=g)
    swa_lens[:2] = 128
    glb_lens[:2] = 512
    if glb_w == 0:
        glb_lens.zero_()
    swa_lens, glb_lens = swa_lens.int().cuda(), glb_lens.int().cuda()
    q = torch.randn(rows, heads, 512, generator=g).bfloat16().cuda()
    sink = torch.linspace(-3, 3, heads).cuda()
    positions = torch.arange(rows, dtype=torch.int64, device="cuda") * 37 + 5
    angles = (
        torch.arange(4096 * 32, dtype=torch.float32, device="cuda").reshape(4096, 32)
        * 1e-3
    )
    cos_sin = torch.cat((angles.cos(), -angles.sin()), dim=1).contiguous()
    scale = 512**-0.5
    want = dsv41.selected_attention_rope(
        q,
        swa,
        swa_slots,
        swa_lens,
        glb,
        glb_slots,
        glb_lens,
        sink,
        scale,
        None,
        positions,
        cos_sin,
        None,
    )
    dims = Dims(hidden=5120, inter=2304 // world, world=world)
    plan = layer.ffn_plan(dims, rows, 1, False, True, (128, glb_w), False).only(
        ("att", "atc")
    )
    if glb_w == 0:
        glb = torch.zeros(1, 64, 288, dtype=torch.uint8, device="cuda")
        glb_slots = torch.empty(rows, 0, dtype=torch.int32, device="cuda")
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    dummy = torch.zeros(1, device="cuda")
    layer.launch_gluon_deepseek_v41_ffn_gfx950(
        plan,
        scratch=scratch,
        step=torch.full((1,), STEP, dtype=torch.int32, device="cuda"),
        layer=LAYER,
        bases=torch.zeros(world, dtype=torch.int64, device="cuda"),
        parity=0,
        rank=0,
        seam_ops=(dummy,) * 12,
        norm_ops=(dummy,),
        router_ops=(dummy, dummy),
        shared_ops=(dummy,) * 4,
        expert_ops=(dummy,) * 5 + (0,) * 8,
        trace_buf=None,
        core_ops=(
            q,
            swa,
            swa.stride(0),
            swa.shape[0] * 64,
            swa_slots,
            swa_lens,
            glb,
            glb.stride(0),
            glb.shape[0] * 64,
            glb_slots,
            glb_lens,
            sink,
            positions,
            cos_sin,
            128,
            glb_w,
            scale,
        ),
    )
    torch.cuda.synchronize()
    xo = torch.stack(
        [words(scratch, plan, "xo", heads * 256, row=r) for r in range(rows)]
    )
    got = xo.contiguous().view(torch.bfloat16).view(rows, heads, 512)
    # The tiles' states merge in another order than the regular splits, and
    # the regular splits' partials are BF16.
    torch.testing.assert_close(got.float(), want.float(), rtol=0.008, atol=0.008)
