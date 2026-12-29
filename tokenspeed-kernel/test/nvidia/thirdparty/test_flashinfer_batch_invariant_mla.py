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

"""FlashInfer's batch-invariant sparse MLA plan keeps what TokenSpeed's DSA
decode leaf relies on at the pinned release.

The plan API takes no caller-owned buffers: a row count's list, length and
LSE scratch buffers come from its first call, which the leaf runs inside the
persistent workspace region and then checks, so later calls at that count,
eager or captured, allocate nothing. A FlashInfer change that breaks this
fails here and not in serving.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="FlashInfer's batch-invariant sparse MLA serves SM100, SM103 and SM107",
)


def _run(plan, rows, heads):
    query = torch.zeros((rows, heads, 576), device="cuda", dtype=torch.float8_e4m3fn)
    cache = torch.zeros((64, 576), device="cuda", dtype=torch.float8_e4m3fn)
    indices = torch.full((rows, 8), -1, device="cuda", dtype=torch.int32)
    lengths = torch.zeros((rows,), device="cuda", dtype=torch.int32)
    out = torch.empty((rows, heads, 512), device="cuda", dtype=torch.bfloat16)
    lse = torch.empty((rows, heads), device="cuda", dtype=torch.float32)

    def launch():
        plan.run(
            query,
            cache,
            indices,
            lengths,
            out=out,
            lse=lse,
            return_lse=True,
            softmax_scale=0.07,
            validate=False,
        )

    return launch


def test_a_row_count_keeps_the_buffers_of_its_first_call():
    from flashinfer.batch_invariant.mla import plan as mla_plan

    plan = mla_plan(
        torch.device("cuda", torch.cuda.current_device()),
        96,
        q_dtype=torch.float8_e4m3fn,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
    )
    for rows in (40, 8, 320):
        launch = _run(plan, rows, 96)
        launch()
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
        launch()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == allocated


def test_a_row_count_first_met_under_capture_raises():
    from flashinfer.batch_invariant.mla import plan as mla_plan

    plan = mla_plan(
        torch.device("cuda", torch.cuda.current_device()),
        96,
        q_dtype=torch.float8_e4m3fn,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
    )
    launch = _run(plan, 72, 96)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), pytest.raises(RuntimeError):
        with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
            launch()
