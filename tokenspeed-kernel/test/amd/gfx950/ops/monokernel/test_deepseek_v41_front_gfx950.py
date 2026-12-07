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

"""The DeepSeek V4.1 attention front launch against the regular decode path:
wq_a_wkv, rmsnorm_quantize_fp8_group32, wq_b and rope_pad_query_swa_scatter."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from test_deepseek_v41_shared_gfx950 import (  # noqa: E402
    _assert_near,
    _e4m3,
    _regular_mm,
)
from tokenspeed_kernel.ops.attention import dsv41  # noqa: E402
from tokenspeed_kernel.ops.quantization import (  # noqa: E402
    rmsnorm_quantize_fp8_group32,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    front,
    layer,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    FLASH_TP4,
    Dims,
)

STEP = 9
LAYER = 3
H = FLASH_TP4.hidden
EPS = 1e-6
PAGES = 8
MAX_POS = 4096


def _swa_cache():
    return torch.zeros(PAGES, 64, 528, dtype=torch.uint8, device="cuda")


# At TP2 wqb runs its 512 tasks in two rounds.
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
def test_front_matches_regular_path(rows, dims):
    g = torch.Generator().manual_seed(300 + rows)
    heads = front.local_heads(dims.world)
    x8, x8s = _e4m3((rows, H), g)
    wqkv, wqkv_s = _e4m3((1792, H), g)
    wqb, wqb_s = _e4m3((heads * 512, 1280), g)
    q_norm = (1 + torch.randn(1280, generator=g) / 8).bfloat16().cuda()
    kv_norm = (1 + torch.randn(512, generator=g) / 8).bfloat16().cuda()
    positions = torch.randint(0, MAX_POS, (rows,), generator=g).cuda()
    angles = torch.rand(MAX_POS, 32, generator=g) * 6.28
    cos_sin = torch.cat((angles.cos(), angles.sin()), -1).cuda()
    slots = (64 + torch.randperm((PAGES - 1) * 64, generator=g)[:rows]).cuda()
    plan = layer.front_plan(dims, rows, 1 if rows == 1 else 6, None, 0, False)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    swa = _swa_cache()
    q_out = torch.empty(rows, heads, 512, dtype=torch.bfloat16, device="cuda")
    qc = torch.empty(rows, 1280, dtype=torch.float8_e4m3fn, device="cuda")
    qs = torch.empty(rows, 40, dtype=torch.uint8, device="cuda")
    layer.launch_gluon_deepseek_v41_front_gfx950(
        plan,
        scratch,
        torch.full((1,), STEP, dtype=torch.int32, device="cuda"),
        LAYER,
        (
            x8,
            x8s,
            wqkv,
            wqkv_s,
            q_norm,
            kv_norm,
            wqb,
            wqb_s,
            positions,
            cos_sin,
            slots,
            swa,
            q_out,
            qc,
            qs,
        ),
        None,
        None,
        None,
        None,
        swa.stride(0),
        PAGES,
        EPS,
        EPS,
        0.0,
        (-1, 1),
        (0, 0.0, 0.0),
        None,
    )
    torch.cuda.synchronize()
    qkv = _regular_mm(x8, x8s, wqkv, wqkv_s)
    qr, kv = qkv.split((1280, 512), -1)
    _, want_qc, want_qs = rmsnorm_quantize_fp8_group32(
        qr.contiguous(),
        q_norm,
        EPS,
        scale_layout="canonical",
        override=None,
        solution="triton",
    )
    # wq_a_wkv's sums and the norm add in another order than the regular
    # kernels': a code may sit one step off.
    _assert_near(qs, want_qs)
    _assert_near(qc, want_qc, (qs, want_qs))
    # wq_b and the query's RoPE of the launch's own codes.
    q = _regular_mm(qc, qs, wqb, wqb_s).unflatten(-1, (heads, 512))
    want_swa = _swa_cache()
    want_q = dsv41.rope_pad_query_swa_scatter(
        q,
        positions,
        cos_sin,
        kv.contiguous(),
        positions,
        cos_sin,
        want_swa,
        slots,
        "swa",
        kv_norm,
        EPS,
        heads,
        None,
    )
    # wq_b's warp-group chains add in another order than the regular GEMM's
    # single chain.
    torch.testing.assert_close(
        q_out.float(),
        want_q.float(),
        rtol=2**-6,
        atol=2**-7 * want_q.float().abs().max().item(),
    )
    # The SWA rows (a page: 64 rows of codes, then their exponents), up to
    # wq_a_wkv's and the kv norm's order.
    got, want = swa.view(PAGES, -1), want_swa.view(PAGES, -1)
    got_s, want_s = got[:, 64 * 512 :], want[:, 64 * 512 :]
    _assert_near(got_s, want_s)
    _assert_near(got[:, : 64 * 512], want[:, : 64 * 512], (got_s, want_s))
    assert got.count_nonzero() > 0
