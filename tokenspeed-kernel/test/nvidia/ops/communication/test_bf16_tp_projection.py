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

import functools
from datetime import timedelta
from itertools import combinations_with_replacement

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import assert_no_cute_compile

pytest.importorskip("cutlass.cute")
from tokenspeed_kernel.ops.communication._cute_dsl.bf16_tp_projection import (  # noqa: E402
    ColumnTilePlan,
)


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
    from tokenspeed_kernel.workspace import register_workspace_region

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
    # Isolate retained metadata from the ordinary allocator, as during startup.
    pool = torch.cuda.MemPool()
    register_workspace_region(functools.partial(torch.cuda.use_mem_pool, pool, device))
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
    if not row_parallel:
        # A temporary weight in this long-lived pool can strand a whole
        # segment after warmup, reducing the subsequent KV cache budget.
        assert not any(
            seg["total_size"] >= weight.nbytes and not seg["allocated_size"]
            for seg in pool.snapshot()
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
    if not row_parallel:
        patterns.extend(
            (n,) * world_size
            for n in (1, 47, 48, 79, 95, 96, 129, 132)
            if n <= capacity
        )
    for counts in patterns:
        x = source[: counts[rank]]
        out = (
            source.new_empty((counts[rank], output_size))
            if row_parallel
            else state.borrow_column_output(counts)
        )
        # Check the final TMA store without materializing another 4 GiB result.
        check = slice(-1, None) if out.numel() > 2**31 else slice(None)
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
            expected = (x[check].float() @ full_weight.T).to(torch.bfloat16)

        def forward():
            with assert_no_cute_compile():
                return project(state, x, weight, None, counts, out)

        for _ in range(2):
            result = forward()
            torch.cuda.synchronize()
            torch.testing.assert_close(result[check], expected, rtol=0, atol=0)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = forward()
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(result[check], expected, rtol=0, atol=0)
        del graph, result, x, out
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
    else:
        # Changing the weight does not require another compilation.
        x = source[:47]
        replacement = -weight
        with assert_no_cute_compile():
            logits = state.run(x, replacement, (len(x),) * world_size)
        assert logits.data_ptr() == state.receive.data_ptr()
        expected = -(x.float() @ full_weight.T).bfloat16()
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        del logits
        with pytest.raises(ValueError, match="weight must be contiguous"):
            state.run(x, weight.T.contiguous().T, (len(x),) * world_size)
        with pytest.raises(ValueError, match="capacity"):
            state.run(x, weight, (capacity + 1,) * world_size)
    state.close()
    register_workspace_region(None)
    if not row_parallel:
        with pytest.raises(RuntimeError, match="closed"):
            state.run(x, weight, (len(x),) * world_size)
    dist.destroy_process_group()


@pytest.mark.parametrize(
    "world_size,input_size,output_size,capacity,row_parallel",
    [(world, 256, world * 256, 64, False) for world in (2, 4, 8)]
    + [(world, world * 192, 528, 64, True) for world in (2, 4, 8)]
    + [
        # Last receive row starts at element 2**31.
        (2, 64, 65536, 32769, False),
        # Uneven final weight tiles, including a full-width TP4 LM head.
        (2, 1024, 4112, 150, False),
        (4, 1024, 129280, 150, False),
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


def test_column_tiles_keep_independent_store_widths():
    # A single plan covers the fused attention projections and LM heads.
    for clusters in (74, 76):
        plan = ColumnTilePlan(4, 150, 5120, 32320, clusters)
        assert plan.select((48,) * 4) == (192, 16)
        assert plan.select((96,) * 4) == (192, 32)
        assert plan.select((132,) * 4) == (144, 16)
    assert ColumnTilePlan(4, 128, 7168, 14592 // 4, 74).select((100,) * 4) == (112, 16)
    assert ColumnTilePlan(4, 128, 7168, 49664 // 4, 74).select((100,) * 4) == (160, 16)


@pytest.mark.parametrize("capacity", [1, 16, 17, 32, 33, 48, 49, 64, 65, 150])
def test_column_plan_reuses_warm_tiles_for_every_partition(capacity):
    plan = ColumnTilePlan(4, capacity, 7168, 49664 // 4, 74)
    # Each nonempty 16-row bucket has identical padding for every count
    # inside it. Include a completely idle owner and a partial last bucket.
    counts = [0, *range(1, capacity + 1, 16)]
    chosen = set()
    for rows in combinations_with_replacement(counts, 4):
        if not any(rows):
            continue
        chosen.add(plan.select(rows))
        assert plan.select(rows[::-1]) == plan.select(rows)
    assert chosen == set(plan.tiles)
