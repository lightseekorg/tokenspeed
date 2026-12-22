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
    layer,
    stuck_report,
)

FLAGS = {"warm_next": False, "own_qkvg": True, "next_qkvg": False}


@pytest.mark.parametrize("region", ["cmb", "cmbz"])
def test_the_report_knows_the_ranks_that_did_not_run(tmp_path, monkeypatch, region):
    """At 8 rows the unpool stage polls the tagged combined rows (cmb) when
    some ranks do not run, and the zero-sentinel ones (cmbz) when all do. The
    rebuilt plan reads the region that the launch polled, also from a record
    without ``standins``."""
    standins = (4, 5, 6, 7) if region == "cmb" else ()
    ran = layer.layer_plan(
        full=False, rows=8, chain=8, check_parity=True, standins=standins, **FLAGS
    )
    assert any(region in s.reads for s in ran.stages)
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
