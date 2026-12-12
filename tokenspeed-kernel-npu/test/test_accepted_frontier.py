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


"""Ascend frontier updates must leave padding and other requests alone."""

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
from tokenspeed_kernel.ops.metadata import (  # noqa: E402 -- requires torch_npu
    advance_accepted_frontier,
)

pytestmark = pytest.mark.skipif(
    not torch_npu.npu.is_available(), reason="Ascend NPU required"
)


@pytest.mark.parametrize("padding_index", [5, -1, 1 << 40])
@pytest.mark.parametrize("num_extends", [0, 2, 4])
def test_accepted_frontier_preserves_padding_on_graph_replay(
    padding_index, num_extends
):
    slots = torch.tensor([0, padding_index, 4, padding_index], device="npu")
    inputs = torch.tensor([2, 12, 3, 13], dtype=torch.int64)
    accepts = torch.tensor([5, 15, 6, 16], dtype=torch.int32)
    initial = torch.tensor([10, 20, 30, 40, 50, 60], dtype=torch.int32)
    device_inputs, device_accepts, valid = (
        tensor.npu() for tensor in (inputs, accepts, initial)
    )

    def update():
        advance_accepted_frontier(
            slots, device_inputs, device_accepts, valid, num_extends, padding_index
        )

    def expected(slots):
        result = initial.clone()
        for row, slot in enumerate(slots):
            if slot != padding_index:
                result[slot] += inputs[row] if row < num_extends else accepts[row]
        return result

    update()
    torch.testing.assert_close(
        valid.cpu(), expected([0, padding_index, 4, padding_index])
    )

    graph = torch_npu.npu.NPUGraph()
    with torch_npu.npu.graph(graph):
        update()
    for replay_slots in (
        [padding_index, 1, padding_index, 0],
        [padding_index] * 4,
    ):
        slots.copy_(torch.tensor(replay_slots, dtype=torch.int64))
        valid.copy_(initial)
        graph.replay()
        torch.testing.assert_close(valid.cpu(), expected(replay_slots))
