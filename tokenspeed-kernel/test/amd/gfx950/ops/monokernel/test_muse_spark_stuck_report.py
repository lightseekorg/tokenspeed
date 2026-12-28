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

"""The stuck-poll report rebuilds the plans that the launches ran from the
record buffer's sidecar (host-only)."""

from __future__ import annotations

import json

import pytest
import torch

# The CPU-side helpers come from the AMD kernel package, which other vendors
# do not install.
pytest.importorskip("tokenspeed_kernel_amd")

from tokenspeed_kernel_amd.ops.gfx950.monokernel import stuck  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import (  # noqa: E402
    front,
    layer,
    stuck_report,
)

FLAGS = {"warm_next": False, "own_qkvg": True, "next_qkvg": False}


@pytest.mark.parametrize("standins", [(4, 5, 6, 7), ()])
def test_the_report_knows_the_ranks_that_did_not_run(tmp_path, monkeypatch, standins):
    """The out stage also polls this rank's comb1 pairs (ss3) when some ranks
    do not run. The rebuilt plan reads the regions that the launch polled,
    also from a record without ``standins``."""
    ran = layer.layer_plan(
        full=False, rows=8, chain=8, check_parity=True, standins=standins, **FLAGS
    )
    assert ("ss3" in ran.stage("out").reads) == bool(standins)
    side = {
        "layers": {"1": {"full": False}},
        "launches": [[8, 8]],
        "check_parity": True,
        "flags": {**FLAGS, "standins": standins} if standins else FLAGS,
    }
    path = tmp_path / "rank0.rec"
    (tmp_path / "rank0.rec.json").write_text(json.dumps(side))
    t = torch.zeros((stuck.buffer_rows(256, 8), stuck.STUCK_WORDS), dtype=torch.int64)
    path.write_bytes(t.numpy().tobytes())
    monkeypatch.setattr(stuck, "summarize", lambda t, plan_of: plan_of(1))
    assert stuck_report.describe_file(str(path)) == [ran]


def test_the_report_rebuilds_the_fronts_and_the_layers_beside_them():
    """Layer 0's front hands no projection on, so layer 1 projects its own;
    layer 60 projects for layer 61's front, which reads it."""
    kinds = {i: {"full": i in (1, 61), "front": i in (0, 61)} for i in range(62)}
    plan_of = stuck_report.plans_of(kinds, [(8, 8)], False, None)

    def layer_plan(full, own_qkvg, next_qkvg):
        return layer.layer_plan(
            full=full,
            rows=8,
            chain=8,
            warm_next=False,
            own_qkvg=own_qkvg,
            next_qkvg=next_qkvg,
            check_parity=False,
        )

    assert plan_of(0) == [front.front_plan(full=False, rows=8, chain=8, own_qkvg=True)]
    assert plan_of(1) == [layer_plan(True, True, True)]
    assert plan_of(60) == [layer_plan(False, False, True)]
    assert plan_of(61) == [front.front_plan(full=True, rows=8, chain=8, own_qkvg=False)]


def test_the_report_counts_a_two_request_steps_launches_from_layer_1():
    """A step of two requests has no front launches, so its first launch, with
    number 0, is layer 1's, and layer 60 hands no projection on."""
    kinds = {i: {"full": i in (1, 61), "front": i in (0, 61)} for i in range(62)}
    plan_of = stuck_report.plans_of(kinds, [(16, 8)], False, None)
    plans = {
        number: layer.layer_plan(
            full=full,
            rows=16,
            chain=8,
            warm_next=False,
            own_qkvg=own_qkvg,
            next_qkvg=next_qkvg,
            check_parity=False,
        )
        for number, full, own_qkvg, next_qkvg in (
            (0, True, True, True),
            (59, False, False, False),
        )
    }
    assert plan_of(0) == [plans[0]]
    assert plan_of(59) == [plans[59]]
    assert plan_of(60) == plan_of(61) == []
