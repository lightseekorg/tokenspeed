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

"""Qwen3.5 Gated DeltaNet monokernel stages against the regular decode path."""

from __future__ import annotations

import pytest
import torch
from utils import is_rdna4

if not is_rdna4():
    pytest.skip("AMD RDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.numerics.torch.quantization import (  # noqa: E402
    dequantize_mxfp4,
)
from tokenspeed_kernel.ops.attention.gdn import gdn_decode_step  # noqa: E402
from tokenspeed_kernel.ops.conv import causal_conv1d_update  # noqa: E402
from tokenspeed_kernel.ops.layernorm import gated_rmsnorm  # noqa: E402
from tokenspeed_kernel.ops.quantization.triton import mxfp4_quantize  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx120x.gemm import (  # noqa: E402
    launch_gluon_mm_mxfp4_decode_gfx120x,
)
from tokenspeed_kernel_amd.ops.gfx120x.monokernel import mailbox, mx  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx120x.monokernel.qwen3_5 import gdn  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    Plan,
    Stage,
    launch_tag,
)

GRID = 32
NUM_WARPS = 16
HIDDEN = 5120
QKV, PROJ = int(gdn.QKV), int(gdn.PROJ)


def _page(page: int) -> torch.Tensor:
    return torch.tensor([page], dtype=torch.int32, device="cuda")


@gluon.jit
def projection_kernel(scratch, step, W, S, ctx, PLAN: gl.constexpr):
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN)
    act = mx.allocate_activation(1, 5120)
    mx.load_activation(mb, "x", act, 5120)
    mx.gemv(mb, "b1", act, W, S, 16480, 5120, gdn.projection_epilogue, "qkvzba", ctx)


def test_projection_matches_regular_path() -> None:
    torch.manual_seed(0)
    w = torch.randint(0, 256, (PROJ, HIDDEN // 2), dtype=torch.uint8, device="cuda")
    s = torch.randint(118, 124, (PROJ, HIDDEN // 32), dtype=torch.uint8, device="cuda")
    conv_w = (torch.randn(QKV, 4, device="cuda") * 0.5).to(torch.bfloat16)
    # The runtime's channel-major conv state: [pages, QKV, 3].
    pool = torch.randn((4, QKV, 3), device="cuda").to(torch.bfloat16)
    ref_pool = pool.clone()
    slot_in, slot_out = 1, 2
    plan = Plan(
        grid=GRID,
        stages=(Stage("b1", PROJ // 32, 0, reads=("x",), writes=("qkvzba",)),),
        regions=(("x", mx.region_pairs(HIDDEN)),) + gdn.regions(),
        rows=1,
        chain=1,
        external=("x",),
    )
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    x = (torch.randn((1, HIDDEN), device="cuda") * 3).to(torch.bfloat16)
    xa, xs = mxfp4_quantize(x)
    tag = launch_tag(1, 0)
    base = plan.offset("x")
    scratch[base : base + HIDDEN // 8] = (tag << 32) | (
        xa.view(torch.int32)[0].to(torch.int64) & 0xFFFFFFFF
    )
    scratch[base + HIDDEN // 8 : base + HIDDEN // 8 + HIDDEN // 32] = (tag << 32) | xs[
        0
    ].to(torch.int64)
    ctx = (conv_w, pool, _page(slot_in), _page(slot_out), pool.stride(0), 3, 1)
    projection_kernel[(GRID,)](
        scratch,
        torch.ones(1, dtype=torch.int32, device="cuda"),
        w.view(torch.int32),
        s,
        ctx,
        plan.key,
        num_warps=NUM_WARPS,
    )
    y = launch_gluon_mm_mxfp4_decode_gfx120x(x, w, s)
    qkv = causal_conv1d_update(
        y[:, :QKV].contiguous(),
        ref_pool,
        conv_w,
        None,
        "silu",
        conv_state_indices=torch.tensor([slot_in], dtype=torch.int32, device="cuda"),
        output_state_indices=torch.tensor(
            [[slot_out]], dtype=torch.int32, device="cuda"
        ),
        parent_indices=None,
    )
    base = plan.offset("qkvzba")
    got = (
        (scratch[base : base + PROJ] & 0xFFFFFFFF)
        .to(torch.int32)
        .view(torch.float32)
        .to(torch.bfloat16)
    )
    torch.testing.assert_close(got[:QKV], qkv[0], rtol=0, atol=0)
    torch.testing.assert_close(got[QKV:], y[0, QKV:], rtol=0, atol=0)
    torch.testing.assert_close(pool[slot_out], ref_pool[slot_out], rtol=0, atol=0)


@gluon.jit
def recurrence_kernel(scratch, step, ctx, PLAN: gl.constexpr):
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN)
    gdn.recurrence(mb, "b3", ctx)


def test_recurrence_matches_regular_path() -> None:
    torch.manual_seed(1)
    heads, head = int(gdn.VALUE_HEADS), int(gdn.HEAD)
    proj = (torch.randn(PROJ, device="cuda") * 2).to(torch.bfloat16)
    a_log = torch.randn(heads, device="cuda") * 0.5
    dt_bias = torch.randn(heads, device="cuda") * 0.5
    norm_w = (1 + torch.randn(head, device="cuda") * 0.1).to(torch.bfloat16)
    pool = torch.randn((3, heads, head, head), device="cuda") * 0.1
    ref_pool = pool.clone()
    slot_in, slot_out = 0, 2
    plan = Plan(
        grid=GRID,
        stages=(Stage("b3", heads, 0, reads=("qkvzba",), writes=("o",)),),
        regions=gdn.regions(),
        rows=1,
        chain=1,
        external=("qkvzba",),
    )
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    tag = launch_tag(1, 0)
    base = plan.offset("qkvzba")
    scratch[base : base + PROJ] = (tag << 32) | (
        proj.float().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    )
    ctx = (
        a_log,
        dt_bias,
        norm_w,
        pool,
        _page(slot_in),
        _page(slot_out),
        pool.stride(0),
    )
    recurrence_kernel[(GRID,)](
        scratch,
        torch.ones(1, dtype=torch.int32, device="cuda"),
        ctx,
        plan.key,
        num_warps=NUM_WARPS,
    )
    row = proj[None]
    q = row[:, :2048].view(1, 1, 16, head)
    k = row[:, 2048:4096].view(1, 1, 16, head)
    v = row[:, 4096:10240].view(1, 1, heads, head)
    z = row[:, 10240:16384]
    b = row[:, 16384:16432].view(1, 1, heads)
    a = row[:, 16432:].view(1, 1, heads)
    o = gdn_decode_step(
        q,
        k,
        v,
        A_log=a_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=ref_pool,
        initial_state_indices=torch.tensor([slot_in], dtype=torch.int32, device="cuda"),
        output_state_indices=torch.tensor([slot_out], dtype=torch.int32, device="cuda"),
    )
    y = gated_rmsnorm(
        o.reshape(1, -1),
        norm_w,
        z,
        eps=1e-6,
        group_size=head,
        norm_before_gate=True,
        sigmoid_gate=False,
        fp8_scale=None,
        weights_independent=True,
    )
    base = plan.offset("o")
    pairs = (scratch[base : base + 6144 // 8 + 6144 // 32] & 0xFFFFFFFF).to(torch.int32)
    words = pairs[: 6144 // 8].view(torch.uint8)[None]
    scales = pairs[6144 // 8 :].to(torch.uint8)[None]
    got = dequantize_mxfp4(words, scales)
    torch.testing.assert_close(pool[slot_out], ref_pool[slot_out], rtol=1e-4, atol=1e-5)
    ya, ys = mxfp4_quantize(y)
    expected = dequantize_mxfp4(ya, ys)
    # Summation order differs from the regular kernels: an E2M1 code may land
    # one step away.
    assert (got == expected).float().mean() > 0.99
    torch.testing.assert_close(got, expected, rtol=0.25, atol=0.1)
