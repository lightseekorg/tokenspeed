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

"""Qwen4-Exp MoE stages of the decode monokernel, on TokenSpeed's own N16
expert banks, at the Qwen3.8-Flash-Next and Qwen4-35B-A3B dimensions."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

import qwen4_exp_reference as qref  # noqa: E402
from monokernel_testing import (  # noqa: E402
    fill,
    mxfp4,
    random_mxfp4,
    round_mxfp4,
)
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.n16_weights import (  # noqa: E402
    preprocess_n16_mxfp4_weights,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import (  # noqa: E402
    mailbox,
    schedule,
    trace,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    launch_tag,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import (  # noqa: E402
    moe,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp.layer import (  # noqa: E402
    delta_plan,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp.weights import (  # noqa: E402
    alternate_gate_up,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import (  # noqa: E402
    dequantize_mxfp4,
    mxfp4_tiles,
    n32_scales,
)

STEP = 11
TAG = launch_tag(STEP, 0)


@gluon.jit
def _moe_kernel(
    scratch,
    step,
    experts,
    out,
    trace_buf,
    PLAN: gl.constexpr,
):
    table = trace.allocate(trace_buf)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, table)
    weights = moe.Weights(*experts)
    task, active = schedule.stage_task(PLAN, "m3")
    if active:
        moe.router_stage(mb, task, weights, "m_", "m3")
    if schedule.has_stage(PLAN, "m4s"):
        task, active = schedule.stage_task(PLAN, "m4s")
        if active:
            moe.shared_up_stage(mb, task, weights, "m_")
    task, active = schedule.stage_task(PLAN, "m4")
    if active:
        moe.up_stage(mb, task, weights, "m_")
    task, active = schedule.stage_task(PLAN, "m5")
    if active:
        moe.down_stage(mb, task, weights, out, "m_", "w", "")
    trace.flush(table, trace_buf)


@gluon.jit
def _routing_kernel(scratch, step, experts_out, weights_out, PLAN: gl.constexpr):
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None)
    experts, weights = moe.routing(mb)
    R: gl.constexpr = schedule.rows(PLAN)
    lay: gl.constexpr = experts.type.layout
    r = gl.arange(0, experts.shape[0], gl.SliceLayout(1, lay))[:, None]
    k = gl.arange(0, 16, gl.SliceLayout(0, lay))[None, :]
    gl.store(experts_out + r * 16 + k, experts, mask=r < R)
    gl.store(weights_out + r * 16 + k, weights, mask=r < R)


# A wave a row, the rows padded to a power of two: 1, 2, 4 (3 rows, one
# masked) and 8 (5 rows, and all 8) between the geometries, and one row at
# each.
@pytest.mark.parametrize(
    "geo, rows",
    [
        pytest.param(qref.FLASH_NEXT, r, id=f"{qref.FLASH_NEXT.name}-{r}")
        for r in (1, 3, 8)
    ]
    + [
        pytest.param(qref.QWEN4_35B, r, id=f"{qref.QWEN4_35B.name}-{r}")
        for r in (1, 2, 5)
    ],
)
def test_routing_picks_top_experts(geo, rows):
    """Every row's top ``top_k`` experts in rank order (ties: the lower
    expert) and their renormalized softmax weights, from BF16 logits that
    include negative values and ties across the cut."""
    num_experts, top_k = geo.experts, geo.top_k
    g = torch.Generator().manual_seed(rows)
    logits = (torch.randn(rows, num_experts, generator=g) * 2).bfloat16()
    # Ties: equal logits on both sides of the top_k-th place, and at the top.
    logits[:, 7:15] = logits[:, 7].max() + 4
    logits[:, num_experts - 212] = logits[:, 7]
    logits[:, num_experts - 12] = logits[:, 7] + 1
    plan = delta_plan(geo.delta_dims(), False, rows, 1, "mxfp4")
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    for r in range(rows):
        start = plan.offset("lg") + r * plan.row_pairs
        words = logits[r].view(-1, 2).view(torch.int32).flatten().to(torch.int64)
        scratch[start : start + words.numel()] = (TAG << 32) | (words & 0xFFFFFFFF)
    experts = torch.zeros(rows, 16, dtype=torch.int32, device="cuda")
    weights = torch.zeros(rows, 16, dtype=torch.float32, device="cuda")
    step = torch.full((1,), STEP, dtype=torch.int32, device="cuda")
    _routing_kernel[(1,)](scratch, step, experts, weights, plan.key, num_warps=8)
    torch.cuda.synchronize()

    for r in range(rows):
        values = logits[r].float()
        # Logit descending, then expert ascending.
        order = sorted(range(num_experts), key=lambda e: (-values[e].item(), e))[:top_k]
        assert experts[r, :top_k].tolist() == order
        assert experts[r, top_k:].tolist() == [0] * (16 - top_k)
        top = values[order]
        ref = torch.exp(top - top[0])
        ref = ref / ref.sum()
        torch.testing.assert_close(weights[r, :top_k].cpu(), ref, rtol=1e-6, atol=1e-7)
        assert weights[r, top_k:].tolist() == [0.0] * (16 - top_k)


class _Bank(torch.nn.Module):
    def __init__(self, w13, s13, w2, s2):
        super().__init__()
        for name, value in zip(
            ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"),
            (w13, s13, w2, s2),
        ):
            self.register_parameter(
                name, torch.nn.Parameter(value, requires_grad=False)
            )


def test_n32_scales_match_tokenspeed_banks():
    g = torch.Generator().manual_seed(1)
    w13, s13 = random_mxfp4((2, 2 * 64, 512), g)
    w2, s2 = random_mxfp4((2, 512, 64), g)
    bank = _Bank(w13, s13, w2, s2)
    preprocess_n16_mxfp4_weights(bank)
    assert torch.equal(n32_scales(s2[1], 64), bank.w2_weight_scale[1].flatten())
    # Gate / up scales: the bank interleaves 16-row gate and up blocks.
    s13_interleaved = s13[1].view(2, 4, 16, -1).transpose(0, 1).reshape(128, -1)
    assert torch.equal(
        n32_scales(s13_interleaved, 512), bank.w13_weight_scale[1].flatten()
    )


@pytest.mark.parametrize("geo", qref.GEOMETRIES)
def test_moe_matches_tokenspeed_math(geo):
    hidden, experts, inter = geo.hidden, geo.experts, geo.inter
    plan = delta_plan(geo.delta_dims(), False, 1, 1, "mxfp4").only(("m3", "m4", "m5"))
    g = torch.Generator().manual_seed(0)
    dev = "cuda"
    x = (torch.randn(hidden, generator=g) * 0.5).bfloat16().cuda()
    router_w = (torch.randn(experts, hidden, generator=g) * 0.02).bfloat16().cuda()
    gate_w = (torch.randn(hidden, generator=g) * 0.02).bfloat16().cuda()
    w13, s13 = random_mxfp4((experts, 2 * inter, hidden), g)
    w2, s2 = random_mxfp4((experts, hidden, inter), g)
    gu, gu_s = random_mxfp4((2 * inter, hidden), g)
    dn, dn_s = random_mxfp4((hidden, inter), g)
    residual = torch.randn(4 * hidden, generator=g).bfloat16().cuda()
    inject = (torch.randn(2, 4, generator=g)).cuda()

    bank = _Bank(w13.clone(), s13.clone(), w2.clone(), s2.clone())
    preprocess_n16_mxfp4_weights(bank)

    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device=dev)
    codes, exponents = mxfp4(x[None])
    fill(scratch, plan, "m_xbf", x.view(-1, 2).view(torch.int32).flatten(), TAG)
    fill(scratch, plan, "m_x4", codes.view(torch.int32).flatten(), TAG)
    fill(scratch, plan, "m_xe", exponents.int().flatten(), TAG)
    fill(scratch, plan, "m_inj", inject.flatten(), TAG)
    fill(scratch, plan, "w", residual.view(-1, 2).view(torch.int32).flatten(), TAG)
    out = torch.empty(4 * hidden, dtype=torch.bfloat16, device=dev)
    step = torch.full((1,), STEP, dtype=torch.int32, device=dev)
    _moe_kernel[(plan.grid,)](
        scratch,
        step,
        (
            router_w,
            gate_w,
            bank.w13_weight,
            bank.w13_weight_scale,
            alternate_gate_up(mxfp4_tiles(gu, hidden)),
            n32_scales(alternate_gate_up(gu_s), hidden),
            bank.w2_weight,
            bank.w2_weight_scale,
            mxfp4_tiles(dn, inter),
            n32_scales(dn_s, inter),
        ),
        out,
        None,
        plan.key,
        num_warps=8,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()

    # Router.
    logits = (router_w.float() @ x.float()).bfloat16()
    lg = scratch[plan.offset("lg") : plan.offset("lg") + experts // 2] & 0xFFFFFFFF
    got_logits = lg.to(torch.int32).view(torch.bfloat16)
    torch.testing.assert_close(got_logits.float(), logits.float(), rtol=1e-2, atol=1e-3)

    # Experts, on the kernel's own logits.
    probs = torch.softmax(got_logits.float(), 0)
    top_w, top_e = torch.topk(probs, geo.top_k)
    top_w = top_w / top_w.sum()
    x4 = round_mxfp4(x[None])[0]

    def bf(t):
        return t.bfloat16().float()

    def expert(wgu, sgu, wdn, sdn, routed):
        h = bf(dequantize_mxfp4(wgu, sgu) @ x4)
        silu = torch.nn.functional.silu(h[:inter])
        # TokenSpeed's routed epilogue rounds silu(gate); the shared
        # expert's does not.
        h = bf((bf(silu) if routed else silu) * h[inter:])
        return bf(dequantize_mxfp4(wdn, sdn) @ round_mxfp4(h[None])[0])

    routed = bf(
        sum(
            top_w[k] * expert(w13[e], s13[e], w2[e], s2[e], True)
            for k, e in enumerate(top_e.tolist())
        )
    )
    shared = expert(gu, gu_s, dn, dn_s, False)
    shared_gate = torch.sigmoid(gate_w.float() @ x.float())
    block = (routed + shared_gate * shared).bfloat16().float()
    mix = 2 * torch.sigmoid(inject.sum(0).bfloat16().float())
    ref = (residual.float().view(4, hidden) + block[None, :] * mix[:, None]).bfloat16()
    torch.testing.assert_close(
        out.view(4, hidden).float(), ref.float(), rtol=2e-2, atol=2e-2
    )


@pytest.mark.parametrize(
    "geo, rows",
    [
        pytest.param(qref.FLASH_NEXT, 2, id=f"{qref.FLASH_NEXT.name}-2"),
        # Qwen4-35B-A3B runs an even row count as two parts
        # (moe.expert_parts), here with M4 and M5 as separate stages.
        pytest.param(qref.QWEN4_35B, 2, id=f"{qref.QWEN4_35B.name}-2"),
        pytest.param(qref.QWEN4_35B, 4, id=f"{qref.QWEN4_35B.name}-4"),
        pytest.param(qref.QWEN4_35B, 8, id=f"{qref.QWEN4_35B.name}-8"),
    ],
)
def test_moe_rows_equal_one_row_launches(geo, rows):
    """Each row of a multi-row MoE launch equals a launch of that row alone,
    bit for bit."""
    hidden, num_experts, inter = geo.hidden, geo.experts, geo.inter
    g = torch.Generator().manual_seed(rows)
    dev = "cuda"
    x = (torch.randn(rows, hidden, generator=g) * 0.5).bfloat16().cuda()
    router_w = (torch.randn(num_experts, hidden, generator=g) * 0.02).bfloat16().cuda()
    gate_w = (torch.randn(hidden, generator=g) * 0.02).bfloat16().cuda()
    w13, s13 = random_mxfp4((num_experts, 2 * inter, hidden), g)
    w2, s2 = random_mxfp4((num_experts, hidden, inter), g)
    gu, gu_s = random_mxfp4((2 * inter, hidden), g)
    dn, dn_s = random_mxfp4((hidden, inter), g)
    residual = torch.randn(rows, 4 * hidden, generator=g).bfloat16().cuda()
    inject = torch.randn(rows, 2, 4, generator=g).cuda()
    bank = _Bank(w13, s13, w2, s2)
    preprocess_n16_mxfp4_weights(bank)
    experts = (
        router_w,
        gate_w,
        bank.w13_weight,
        bank.w13_weight_scale,
        alternate_gate_up(mxfp4_tiles(gu, hidden)),
        n32_scales(alternate_gate_up(gu_s), hidden),
        bank.w2_weight,
        bank.w2_weight_scale,
        mxfp4_tiles(dn, inter),
        n32_scales(dn_s, inter),
    )

    def launch(first: int, count: int) -> torch.Tensor:
        plan = delta_plan(geo.delta_dims(), False, count, 1, "mxfp4")
        plan = plan.only(
            tuple(n for n in ("m3", "m4s", "m4", "m5") if plan.has_stage(n))
        )
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device=dev)
        for r in range(count):
            row = x[first + r]
            codes, exponents = mxfp4(row[None])
            words = row.view(-1, 2).view(torch.int32).flatten()
            fill(scratch, plan, "m_xbf", words, TAG, row=r)
            fill(scratch, plan, "m_x4", codes.view(torch.int32).flatten(), TAG, row=r)
            fill(scratch, plan, "m_xe", exponents.int().flatten(), TAG, row=r)
            fill(scratch, plan, "m_inj", inject[first + r].flatten(), TAG, row=r)
            stream = residual[first + r].view(-1, 2).view(torch.int32).flatten()
            fill(scratch, plan, "w", stream, TAG, row=r)
        out = torch.empty(count, 4 * hidden, dtype=torch.bfloat16, device=dev)
        step = torch.full((1,), STEP, dtype=torch.int32, device=dev)
        _moe_kernel[(plan.grid,)](
            scratch,
            step,
            experts,
            out,
            None,
            plan.key,
            num_warps=8,
            **extern_compile_options(),
        )
        torch.cuda.synchronize()
        return out

    together = launch(0, rows)
    for r in range(rows):
        assert torch.equal(together[r], launch(r, 1)[0]), f"row {r}"
