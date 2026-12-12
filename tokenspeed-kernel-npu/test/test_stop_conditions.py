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

"""Ascend stop conditions preserve the CPU oracle in eager and Graph execution."""

import pytest
import torch

pytest.importorskip("torch_npu")

from tokenspeed_kernel.ops.metadata import apply_stop_conditions
from tokenspeed_kernel.ops.metadata.stop_conditions import _apply_stop_conditions_torch
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="Ascend NPU required"
)


@pytest.mark.parametrize(
    "batch,extends,outputs,width,padding",
    [
        (9, 0, 0, 8, None),
        (8, 1, 0, 3, None),
        (8, 1, 1, 3, -1),
        (8, 1, 1, 3, 1 << 40),
        (12, 5, 3, 8, None),
        (6, 6, 0, 1, None),
        (6, 6, 6, 1, None),
        (1, 0, 0, 1, None),
        (200, 70, 70, 5, None),
    ],
)
@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("stop_count", [0, 16])
@pytest.mark.parametrize("implementation", ["public", "triton"])
def test_stop_conditions_match_cpu(
    batch,
    extends,
    outputs,
    width,
    capture,
    stop_count,
    implementation,
    padding,
):
    gen = torch.Generator().manual_seed(batch + width)
    pool = batch + 4
    slots = torch.cat(
        (
            torch.zeros(1, dtype=torch.int64),
            torch.randperm(pool - 2, generator=gen)[: batch - 1] + 1,
        )
    )
    padding_index = pool - 1 if padding is None else padding
    if batch > 1:
        slots[-2:] = padding_index
    valid = torch.randint(0, 50, (pool,), generator=gen, dtype=torch.int32)
    limits = valid + torch.randint(
        0, width + 3, (pool,), generator=gen, dtype=torch.int32
    )
    stop_ids = torch.randint(
        -2, 12, (pool, stop_count), generator=gen, dtype=torch.int32
    )
    stopped = torch.rand(pool, generator=gen) < 0.2
    stopped[0] = False
    if padding is None:
        stopped[padding_index] = False
    stop_ids[0] = -1
    limits[0] = valid[0] + width * 3 + 1
    tokens = torch.randint(
        0, 12, (outputs + (batch - extends) * width,), generator=gen, dtype=torch.int32
    )
    accepts = torch.randint(0, width + 1, (batch,), generator=gen, dtype=torch.int32)
    accepts[:extends] = 1
    inputs = torch.full((batch,), width, dtype=torch.int32)
    prompt_slots = torch.where(slots[:extends] == padding_index, 0, slots[:extends])
    prompts = (valid[prompt_slots] + inputs[:extends]).clone()
    prompts[::2] += 3
    initial = [
        slots,
        tokens,
        accepts,
        inputs,
        prompts,
        valid,
        stop_ids,
        limits,
        stopped,
        # Every row's request end is written; start from a value never reported.
        torch.full((batch,), -1, dtype=torch.int32),
    ]
    device = [tensor.to("npu") for tensor in initial]
    kwargs = {
        "num_extends": extends,
        "num_prefill_outputs": outputs,
        "decode_width": width,
        "padding_index": padding_index,
    }
    if implementation == "triton":
        # Restrict the solution while retaining capability filtering: a plugin
        # must not hide the portable Ascend fallback's numerical behavior.
        kernel = select_kernel(
            "metadata",
            "apply_stop_conditions",
            format_signature(req_pool_indices=dense_tensor_format(torch.int64)),
            solution="triton",
        )

    def run():
        if implementation == "public":
            apply_stop_conditions(*device, **kwargs)
        else:
            kernel(*device, extends, outputs, width, padding_index)

    run()  # compile before capture
    if capture:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            run()
        # Replay must read updated buffers, including stop IDs and accepted widths.
        initial[1] = (tokens + 3) % 12
        initial[6] = torch.where(stop_ids >= 0, (stop_ids + 2) % 12, stop_ids)
        for dst, src in zip(device, initial, strict=True):
            dst.copy_(src)
        graph.replay()
    expected = [tensor.clone() for tensor in initial]
    _apply_stop_conditions_torch(*expected, **kwargs)
    torch.npu.synchronize()
    torch.testing.assert_close(device[2].cpu(), expected[2], rtol=0, atol=0)
    torch.testing.assert_close(device[8].cpu(), expected[8], rtol=0, atol=0)
    torch.testing.assert_close(device[9].cpu(), expected[9], rtol=0, atol=0)
