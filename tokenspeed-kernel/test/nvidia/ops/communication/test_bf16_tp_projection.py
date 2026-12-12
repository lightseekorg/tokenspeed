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

"""Push-overlapped BF16 TP projection with changing rows and graph replay."""

import importlib.util
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


@torch.no_grad()
def _worker(
    rank, rendezvous, input_size, output_size, capacity, row_parallel, world_size
):
    from tokenspeed_kernel.ops.communication.cute_dsl import (
        create_fused_tp_column_projection_state,
        create_fused_tp_row_projection_state,
        cute_dsl_fused_bf16_dp_column_linear,
        cute_dsl_fused_bf16_dp_row_linear,
    )

    spec = importlib.util.spec_from_file_location(
        "bf16_projection_test_utils", Path(__file__).resolve().parents[3] / "utils.py"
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
        world_size=world_size,
        device_id=device,
        timeout=timedelta(seconds=120),
    )
    factory = (
        create_fused_tp_row_projection_state
        if row_parallel
        else create_fused_tp_column_projection_state
    )
    project = (
        cute_dsl_fused_bf16_dp_row_linear
        if row_parallel
        else cute_dsl_fused_bf16_dp_column_linear
    )
    state = factory(
        dist.group.WORLD,
        device,
        capacity,
        input_size,
        output_size,
        weight_dtype=torch.bfloat16,
    )
    print(f"rank {rank}: state compiled", flush=True)
    torch.manual_seed(42 + rank)
    weight_shape = (
        (output_size, input_size // world_size)
        if row_parallel
        else (output_size // world_size, input_size)
    )
    weight = (
        torch.randint(-3, 4, weight_shape, device=device).to(torch.bfloat16).div_(8)
    )
    parts = [torch.empty_like(weight) for _ in range(world_size)]
    dist.all_gather(parts, weight)
    full_weight = torch.cat(parts).float() if not row_parallel else None
    # Exactly represented FP32 sums isolate transport, padding and synchronization.
    source = (
        torch.randint(-3, 4, (capacity, input_size), device=device)
        .to(torch.bfloat16)
        .div_(8)
    )
    patterns = [
        (32,) * world_size,
        tuple((1, 0, 17, 32)[i % 4] for i in range(world_size)),
        (capacity,) * world_size,
        tuple((0, 32, 0, 7)[i % 4] for i in range(world_size)),
        (0,) * world_size,
        (16,) * world_size,
    ]
    for counts in patterns:
        x = source[: counts[rank]]
        out = (
            source.new_empty((counts[rank], output_size))
            if row_parallel
            else state.borrow_column_output(counts)
        )
        if row_parallel:
            expected = torch.zeros((counts[rank], output_size), device=device)
            for peer in range(world_size):
                shard = x[
                    :,
                    peer
                    * (input_size // world_size) : (peer + 1)
                    * (input_size // world_size),
                ]
                partial = (shard.float() @ parts[peer].float().T).to(torch.bfloat16)
                expected.add_(partial.float())
            expected = expected.to(torch.bfloat16)
        else:
            expected = (x.float() @ full_weight.T).to(torch.bfloat16)

        def forward(x=x, counts=counts, out=out):
            with helper.assert_no_cute_compile():
                return project(state, x, weight, None, counts, out)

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
    if row_parallel:
        # Cancellation distinguishes the public rank-ordered FP32 reduction.
        x = source.new_zeros((32, input_size))
        x[:, :: input_size // world_size] = x.new_tensor(
            ((2**26, 1, -(2**26), 1) + (0,) * world_size)[:world_size]
        )
        w = torch.zeros_like(weight)
        w[:, 0] = 1
        out = source.new_empty((32, output_size))
        project(state, x, w, None, (32,) * world_size, out)
        torch.testing.assert_close(
            out, torch.full_like(out, 2**26 if world_size == 2 else 1), rtol=0, atol=0
        )
    state.close()
    dist.destroy_process_group()


@pytest.mark.parametrize(
    "world_size,input_size,output_size,capacity,row_parallel",
    [(world, 256, world * 256, 64, False) for world in (2, 4, 8)]
    + [(world, world * 192, 528, 64, True) for world in (2, 4, 8)]
    + [
        (4, 7168, 14592, 128, False),
        (4, 7168, 49664, 128, False),
        (4, 12288, 7168, 192, True),
    ],
)
def test_changing_rows_and_graphs(
    tmp_path, world_size, input_size, output_size, capacity, row_parallel
):
    if (
        torch.cuda.device_count() < world_size
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3))
    ):
        pytest.skip(f"requires {world_size} NVLink SM100/SM103 GPUs")
    mp.spawn(
        _worker,
        args=(
            f"file://{tmp_path}/rendezvous",
            input_size,
            output_size,
            capacity,
            row_parallel,
            world_size,
        ),
        nprocs=world_size,
    )
