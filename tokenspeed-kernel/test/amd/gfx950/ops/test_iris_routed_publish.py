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

"""The K3 routed MoE reduce-scatter that follows the experts' published row tiles."""

import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.platform import current_platform
from utils import is_amd

pytestmark = pytest.mark.skipif(not is_amd(), reason="Iris requires AMD ROCm")


@pytest.fixture(autouse=True)
def _require_iris():
    pytest.importorskip("tokenspeed_kernel.ops.communication._iris")


def _routed_worker(rank: int, port: int) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=8,
        timeout=timedelta(seconds=180),
    )
    group = dist.new_group(backend="nccl", timeout=timedelta(seconds=180))
    from tokenspeed_kernel.ops.communication._iris.kimi_k3 import (
        prepare_k3_communication,
    )
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.allreduce_sharded import (
        REDUCE_PROGRAMS,
        _ReducingMoeShared,
        iris_k3moe_pull_scatter,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.prefill_publish import (
        launch_gluon_mxfp4_moe_stage2_reduce_publish_rows_gfx950,
        take_package_prefill_publish,
    )

    max_rows = 8192
    k3_state = prepare_k3_communication(
        group=group,
        rank_in_group=rank,
        staged_max_numel=0,
        producer_direct_max_numel=max_rows * 10752,
        attnres_max_numel=0,
        attnres_max_rows=0,
        enable_lamport=True,
        sharded_max_rows=max_rows,
        dtype=torch.bfloat16,
        device=device,
        all_reduce=None,
    )
    state = k3_state.all_reduce
    sharded = k3_state.sharded
    gen = torch.Generator(device=device)
    # Whole and partial owner tiles, one tile and the most; each twice so the
    # running targets carry over.
    for call, rows in enumerate((1024, 2056, 4352, 8192) * 2):
        local = rows // 8
        routed_out, shared_out = state.acquire_outputs(((rows, 3584), (rows, 7168)))
        gen.manual_seed(271 * call + rank)
        partials = torch.randn(
            (rows, 16, 3584), device=device, dtype=torch.bfloat16, generator=gen
        )
        publishing = k3_state.publish_routed(routed_out)
        assert publishing is not None
        context, published = publishing
        # A slow rank keeps its peers' reductions waiting for its tiles.
        if rank == call % 8:
            torch.cuda._sleep(200_000)
        with context:
            # The package prefill consumes the publish target as it finalizes.
            spec = take_package_prefill_publish()
            launch_gluon_mxfp4_moe_stage2_reduce_publish_rows_gfx950(
                partials, routed_out, spec
            )
        side_done = torch.cuda.Event()
        side_done.record()
        record = k3_state.reduce_published_routed(
            published, _ReducingMoeShared(shared_out, side_done, False)
        )
        assert record.routed and record.out.data_ptr() == shared_out.data_ptr()
        torch.cuda.current_stream().wait_event(record.done)
        reduced = sharded.pull.scratch[: local * 3584].clone()
        # The ordinary routed reduce-scatter over the same published partials.
        iris_k3moe_pull_scatter[(REDUCE_PROGRAMS,)](
            state.producer.data,
            sharded.pull.scratch,
            sharded.pull.ready_flags,
            *sharded.heap_bases,
            RANK=rank,
            ROWS=rows,
            FIRST_WIDTH=3584,
            SECOND_WIDTH=0,
            BLOCK_ELEMENTS=2048,
            NUM_PROGRAMS=REDUCE_PROGRAMS,
            NUM_WARPS=4,
            num_warps=4,
        )
        torch.testing.assert_close(
            reduced, sharded.pull.scratch[: local * 3584], atol=0, rtol=0
        )
        # Every peer's reads of these partials end before the next call writes.
        torch.cuda.synchronize()
        dist.barrier()
    # Experts that never publish fail instead of leaving the reduction waiting.
    context, _ = k3_state.publish_routed(routed_out)
    with pytest.raises(RuntimeError, match="did not publish"):
        with context:
            pass
    dist.barrier()
    dist.destroy_process_group()


def test_routed_reduce_follows_published_tiles():
    if not current_platform().is_cdna4 or torch.cuda.device_count() < 8:
        pytest.skip("requires 8 gfx950 GPUs")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_routed_worker, args=(port,), nprocs=8, join=True)
