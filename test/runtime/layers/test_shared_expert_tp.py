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

"""Shared-expert TP communication capacity capping and collective routing."""

from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch
from tokenspeed_kernel.ops.communication import trtllm
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.distributed.mapping import DenseLayerMapping
from tokenspeed.runtime.layers import shared_expert_tp
from tokenspeed.runtime.layers.shared_expert_tp import SharedExpertCommunication

register_cuda_ci(est_time=5, suite="runtime-1gpu")


@pytest.mark.skipif(
    not current_platform().is_nvidia, reason="the one-shot states are NVIDIA's"
)
@pytest.mark.parametrize(
    "tp_size, hidden, requested, expected",
    [
        (4, 7168, 256, 256),
        (8, 7168, 2048, 1170),
        (16, 7168, 512, 292),
        (16, 2**22, 1, 0),
    ],
)
def test_shared_expert_communication_caps_fused_rows_to_lamport_bound(
    monkeypatch, tp_size: int, hidden: int, requested: int, expected: int
) -> None:
    bound = trtllm.TrtllmReduceScatterState.max_rows_for
    built: list[tuple[str, int]] = []
    calls: list[str] = []

    class _FakeGatherState:
        def __init__(self, group, max_rows, width, device, oneshot):
            assert max_rows <= bound(tp_size, width)
            self.max_rows = max_rows
            built.append(("gather", max_rows))

    class _FakeReductionState:
        max_rows_for = staticmethod(bound)

        def __init__(self, group, max_rows, width, device):
            assert max_rows <= bound(tp_size, width)
            self.max_rows = max_rows
            built.append(("reduction", max_rows))

        def input_buffer(self, rows: int) -> torch.Tensor:
            return torch.empty((tp_size * rows, 1), dtype=torch.bfloat16)

    def _fake_trtllm_allgather(state, send):
        calls.append("native_ag")
        return torch.empty(
            (tp_size * send.shape[0], hidden),
            dtype=torch.bfloat16,
            device=send.device,
        )

    def _fake_trtllm_reduce_scatter(state, partial, rows):
        calls.append("native_rs")
        return torch.empty((rows, hidden), dtype=torch.bfloat16, device=partial.device)

    def _fake_nccl_all_gather(received, send, tp_group, backend=None):
        calls.append("nccl_ag")

    def _fake_nccl_reduce_scatter(partial, tp_group, backend=None):
        calls.append("nccl_rs")
        return torch.empty(
            (partial.shape[0] // tp_size, hidden),
            dtype=torch.bfloat16,
            device=partial.device,
        )

    monkeypatch.setattr(shared_expert_tp, "group_host_span", lambda group: 1)
    monkeypatch.setattr(
        shared_expert_tp.pg_manager, "get_process_group", lambda backend, group: group
    )
    monkeypatch.setattr(shared_expert_tp, "TrtllmAllGatherState", _FakeGatherState)
    monkeypatch.setattr(
        shared_expert_tp, "TrtllmReduceScatterState", _FakeReductionState
    )
    monkeypatch.setattr(shared_expert_tp, "trtllm_allgather", _fake_trtllm_allgather)
    monkeypatch.setattr(
        shared_expert_tp, "trtllm_reduce_scatter", _fake_trtllm_reduce_scatter
    )
    monkeypatch.setattr(shared_expert_tp, "all_gather_single", _fake_nccl_all_gather)
    monkeypatch.setattr(shared_expert_tp, "reduce_scatter", _fake_nccl_reduce_scatter)

    parallel = DenseLayerMapping(rank=0, world_size=tp_size, tp_size=tp_size, dp_size=1)
    capacity = max(requested, expected + 1)
    comm = SharedExpertCommunication(
        parallel, capacity, hidden, torch.device("meta"), requested
    )

    assert comm.fused_rows == expected
    if expected > 0:
        assert comm.gather is not None and comm.reduction is not None
        assert built == [("gather", expected), ("reduction", expected)]
        assert calls == ["native_rs"]
        assert tp_size**2 * comm.fused_rows * hidden * 2 < 2**30
        if requested > expected:
            assert tp_size**2 * (comm.fused_rows + 1) * hidden * 2 >= 2**30
    else:
        assert comm.gather is None and comm.reduction is None
        assert built == []
        assert calls == []

    calls.clear()
    if expected > 0:
        at_bound = torch.empty((expected, hidden), dtype=torch.bfloat16, device="meta")
        gathered = comm.gather_inputs(at_bound, [expected] * tp_size)
        comm.reduce_outputs(gathered, expected)
        assert calls == ["native_ag", "native_rs"]
        calls.clear()

    over_bound_rows = expected + 1
    over_bound = torch.empty(
        (over_bound_rows, hidden), dtype=torch.bfloat16, device="meta"
    )
    gathered = comm.gather_inputs(over_bound, [over_bound_rows] * tp_size)
    comm.reduce_outputs(gathered, over_bound_rows)
    assert calls == ["nccl_ag", "nccl_rs"]
