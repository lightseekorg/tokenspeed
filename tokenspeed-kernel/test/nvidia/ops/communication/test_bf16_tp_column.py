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

"""Pull-overlapped BF16 TP4 projection with changing rows and graph replay."""

import importlib.util
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


@torch.no_grad()
def _worker(rank, rendezvous, input_size, output_size, capacity):
    from tokenspeed_kernel.ops.communication.cute_dsl import (
        create_fused_tp_column_projection_state,
        cute_dsl_fused_bf16_dp_column_linear,
    )

    spec = importlib.util.spec_from_file_location(
        "tp4_test_utils", Path(__file__).resolve().parents[3] / "utils.py"
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        device_id=device,
        timeout=timedelta(seconds=120),
    )
    state = create_fused_tp_column_projection_state(
        dist.group.WORLD,
        device,
        capacity,
        input_size,
        output_size,
        weight_dtype=torch.bfloat16,
    )
    print(f"rank {rank}: state compiled", flush=True)
    torch.manual_seed(42 + rank)
    weight = torch.randint(-3, 4, (output_size // 4, input_size), device=device).to(
        torch.bfloat16
    )
    parts = [torch.empty_like(weight) for _ in range(4)]
    dist.all_gather(parts, weight)
    full_weight = torch.cat(parts).float()
    # Exactly represented FP32 sums isolate transport, padding and synchronization.
    source = torch.randint(-3, 4, (capacity, input_size), device=device).to(
        torch.bfloat16
    )
    patterns = [
        (32,) * 4,
        (1, 0, 17, 32),
        (capacity,) * 4,
        (0, 32, 0, 7),
        (0,) * 4,
        (16,) * 4,
    ]
    for counts in patterns:
        x = state.input_view(counts)
        x.copy_(source[: counts[rank]])
        expected = (source[: counts[rank]].float() @ full_weight.T).to(torch.bfloat16)

        def forward():
            with helper.assert_no_cute_compile():
                return cute_dsl_fused_bf16_dp_column_linear(
                    state, x, weight, None, counts, None
                )

        for _ in range(2):
            result = forward()
            torch.cuda.synchronize()
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = forward()
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        del graph, result, x
        print(f"rank {rank}: rows {counts} exact", flush=True)
    state.close()
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires four NVLink GPUs")
@pytest.mark.parametrize(
    "input_size,output_size,capacity",
    [(256, 1024, 64), (7168, 14592, 128), (7168, 49664, 128)],
)
def test_changing_rows_and_graphs(tmp_path, input_size, output_size, capacity):
    mp.spawn(
        _worker,
        args=(f"file://{tmp_path}/rendezvous", input_size, output_size, capacity),
        nprocs=4,
    )
