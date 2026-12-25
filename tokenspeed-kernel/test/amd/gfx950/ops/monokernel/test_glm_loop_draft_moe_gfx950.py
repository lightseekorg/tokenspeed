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


"""The draft's expert launch: its plan, and parity with the regular kernels."""

from dataclasses import replace

import pytest
import torch
from test_glm_loop_moe_ffn_gfx950 import _ids, _regular, _tiled, routed_bank
from tokenspeed_kernel_amd.ops.gfx950.monokernel import stuck, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import (
    draft_moe,
    moe_ffn,
    moe_mlp,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import count_tag
from utils import assert_no_triton_compile, is_cdna4


@pytest.mark.parametrize("rows", range(1, 17))
def test_plan(rows):
    plan = draft_moe.draft_moe_plan(rows, poll_timeout_shift=None, test_outputs=True)
    ffn = moe_ffn.moe_ffn_plan(rows, poll_timeout_shift=None, test_outputs=True)
    assert (plan.rows, plan.grid, plan.regions) == (rows, 512, ffn.regions[2:])
    assert {s.name for s in ffn.stages} - {s.name for s in plan.stages} == {
        "router",
        "topk",
    }
    for stage in plan.stages:
        served = ffn.stage(stage.name)
        # The ids are an input here, so routed up waits for no top-k.
        assert stage == (
            replace(served, reads=()) if stage.name == "routed_up" else served
        )


@pytest.mark.parametrize("rows", [0, 17])
def test_invalid_rows(rows):
    with pytest.raises(ValueError, match="rows"):
        draft_moe.draft_moe_plan(rows, poll_timeout_shift=27, test_outputs=True)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_cdna4()),
    reason="Requires a visible gfx950 GPU",
)
@pytest.mark.parametrize(
    "rows,diagnostic",
    [(1, False), (4, False), (6, False), (8, False), (16, False), (16, True)],
)
def test_regular_parity(rows, diagnostic, routed_bank):
    g = torch.Generator(device="cuda").manual_seed(191 + rows)
    hidden = torch.randn((rows, 6144), device="cuda", generator=g, dtype=torch.bfloat16)
    hidden[0, :32] = 0
    gamma = torch.rand((rows, 8), device="cuda", generator=g)
    plan = draft_moe.draft_moe_plan(
        rows, poll_timeout_shift=27 if diagnostic else None, test_outputs=True
    )
    served = draft_moe.draft_moe_plan(rows, poll_timeout_shift=None, test_outputs=False)
    served_buffers = moe_ffn.MoeFfnBuffers.allocate(served, "cuda")
    record = (
        stuck.stuck_buffer(plan.grid, draft_moe.NUM_WARPS, None, 0, 0)
        if diagnostic
        else None
    )
    ticks = (
        torch.empty(
            (plan.grid, int(trace.EVENTS), draft_moe.NUM_WARPS),
            device="cuda",
            dtype=torch.int64,
        )
        if diagnostic
        else None
    )
    buffers = moe_ffn.MoeFfnBuffers.allocate(plan, "cuda")
    # The diagnostic run passes the count that comes back to zero.
    first_count = 2**32 - 4 if diagnostic else 0
    buffers.steps.fill_(first_count - 2**32 if diagnostic else 0)
    inputs = dict(
        hidden=hidden,
        ids=_ids(rows, "random").cuda(),
        gamma=gamma,
        w13=routed_bank[0],
        w13_scale=routed_bank[1],
        w2=routed_bank[2],
        w2_scale=routed_bank[3],
    )

    for key, n, k in (("shared_w13", 512, 6144), ("shared_w2", 6144, 256)):
        inputs[key] = (torch.randn((n, k), device="cuda", generator=g) * 32).to(
            torch.float8_e4m3fn
        )
        inputs[key + "_scale"] = torch.randint(
            114, 118, (n, k // 32), dtype=torch.uint8, device="cuda", generator=g
        )

    stored = _tiled(inputs)

    def launch():
        partial = draft_moe.launch_gluon_glm_loop_draft_moe_gfx950(
            plan,
            buffers,
            stored,
            ticks=ticks,
            stuck=record.tensor if diagnostic else None,
        )
        outputs = {key: buffers.outputs[key] for key in moe_mlp.OUTPUT_KEYS}
        assert partial is outputs["partial"]
        return outputs

    launch()
    for pair, case in enumerate(("random", "distinct", "shared"), start=1):
        inputs["ids"].copy_(_ids(rows, case))
        inputs["hidden"][0, 32:].neg_()
        expected = _regular(inputs)
        # The launch keeps the intermediate in its mailbox, not in an output.
        for key in ("mid_codes", "mid_scales", "mid"):
            del expected[key]
        for t in buffers.outputs.values():
            t.view(torch.uint8).fill_(255)
        with assert_no_triton_compile(draft_moe.gluon_glm_loop_draft_moe_gfx950):
            first = {key: value.clone() for key, value in launch().items()}
            second = launch()
        # The second launch of each pair is launch 2, 4 and 6 after
        # warmup. A batched release must leave unused expert slots stale.
        picks = rows * 8
        base = plan.offset("down_ready")
        flags = buffers.scratch[base : base + 96 * picks].view(96, picks)
        live = (expected["counts"] > 0).sum()
        active = torch.arange(picks, device=flags.device) < live
        tag = count_tag(first_count + 2 * pair)
        raised = ((tag - 2**32 if tag >= 2**31 else tag) << 32) | 1
        assert torch.equal(flags == raised, active.expand_as(flags))
        for name, count in (("su_part", 64), ("su_ready", 8)):
            start = plan.offset(name)
            assert (buffers.scratch[start : start + count] == raised).all()
        # The runtime's form writes only the partial, with the same bits.
        served_buffers.storage.fill_(255)
        only = draft_moe.launch_gluon_glm_loop_draft_moe_gfx950(
            served, served_buffers, stored, ticks=None, stuck=None
        )
        assert torch.equal(
            only.view(torch.int16), first["partial"].view(torch.int16)
        ), case
        for actual in (first, second):
            assert actual.keys() == expected.keys()
            for key, a in expected.items():
                b = actual[key]
                assert a.dtype == b.dtype and a.shape == b.shape
                if key == "routes":
                    valid = (
                        torch.arange(a.shape[1], device=a.device)[None, :]
                        < expected["counts"][:, None]
                    )
                    a, b = a[valid], b[valid]
                if a.dtype == torch.float8_e4m3fn:
                    a, b = a.view(torch.uint8), b.view(torch.uint8)
                assert torch.equal(a, b), (case, key)
    assert (buffers.steps == count_tag(first_count + 6)).all()
    if diagnostic:
        assert not stuck.records(record.tensor)
        for i, stage in enumerate(plan.stages):
            if stage.name == "act":
                continue
            events = ticks[:, [4 * i, 4 * i + 1, 4 * i + 3]]
            end = stage.base + stage.tasks
            assert (events[: stage.base] == 0).all()
            assert (events[stage.base : end] != 0).all()
            assert (events[end:] == 0).all()
