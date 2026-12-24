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

"""Exercise multi-rank prefill archive admission and replay."""

import importlib.util
import os
import sys
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tokenspeed.runtime.execution.prefill_archive_ranks import (
    agree_on_archive,
    check_archive_ranks,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=65, suite="runtime-2gpu", exclusive_group="process-groups")


@torch.inference_mode()
def _rank(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=25),
    )
    group = dist.group.WORLD
    try:
        plan = [[512, None], [128, None]]
        run, start = agree_on_archive(group, f"run-{rank}", plan, 1, 0, loading=False)
        assert (run, start) == ("run-0", 0)
        assert agree_on_archive(group, run, plan, 1, rank, loading=True) == (run, 1)
        with pytest.raises(ValueError, match="different archives"):
            agree_on_archive(group, f"run-{rank}", plan, 1, 0, loading=True)
        with pytest.raises(ValueError, match="capture plans"):
            agree_on_archive(group, run, plan[rank:], 1, 0, loading=True)
        with pytest.raises(ValueError, match="capture plans"):
            agree_on_archive(group, run, plan, 1 + rank, 0, loading=True)
        with pytest.raises(ValueError, match="different archives"):
            agree_on_archive(group, run, plan, 1, 0, loading=bool(rank))
        with pytest.raises(ValueError, match="No prefill graph variants"):
            agree_on_archive(group, run, plan, 1, rank * 2, loading=True)
        for site in ("layout selection", "before smoke replay"):
            with pytest.raises(ValueError, match="corrupt" if rank else "rank 1"):
                with check_archive_ranks(group, site):
                    if rank == 1:
                        raise ValueError("corrupt archive")
        with check_archive_ranks(group, "valid"):
            pass
    finally:
        dist.destroy_process_group()


def test_prefill_archive_rank_agreement(tmp_path):
    mp.spawn(_rank, args=((tmp_path / "gloo").as_uri(),), nprocs=2)


def _run_sum(rank, root, mode):
    from tokenspeed_kernel.graph_archive import GraphArchive

    from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )
    from tokenspeed.runtime.execution.prefill_graph_archive import PrefillArchive
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    torch.cuda.set_device(rank)
    target = GraphArchive(root / "graphs", rank=rank, loading=mode == "load")
    target.initialize({"rank": rank, "world_size": 2})
    dist.init_process_group(
        "nccl",
        init_method=(root / mode).as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
        device_id=torch.device("cuda", rank),
    )
    try:
        ranks = (0, 1)
        pg_manager.register_process_group("nccl", ranks, dist.group.WORLD)
        group = dist.new_group(backend="gloo")
        nccl = NcclBackend()
        x = torch.ones(8, device="cuda")
        out = torch.empty_like(x)
        archive = PrefillArchive(
            target, torch.nn.Identity(), x, [(8, None)], 1, group=group
        )
        cap, warmup, variant = archive.begin(
            8,
            1,
            memory_saver_adapter=TorchMemorySaverAdapter.create(False, device="cuda"),
        )

        def forward():
            partial = x * 2
            reduced = nccl.all_reduce(partial, ranks)
            assert reduced.data_ptr() == partial.data_ptr()
            return out.copy_(reduced + 3), None

        def record():
            with cap:
                return forward()

        cap.stream.wait_stream(torch.cuda.current_stream())
        with warmup:
            forward()
        torch.cuda.synchronize()
        (output, _), step = archive.capture_or_restore(
            cap, warmup, variant, [out], record, nullcontext()
        )
        cap.replay()
        torch.cuda.synchronize()
        archive.complete(step)
        archive.finish()
        assert archive.restore_start == 0
        for value in (3, 5, 7):
            x.fill_(value + rank)
            output.zero_()
            cap.replay()
            torch.testing.assert_close(
                output, torch.full_like(x, 4 * value + 5), rtol=0, atol=0
            )
    finally:
        pg_manager.shutdown()


def test_restore_compute_around_nccl_sum(tmp_path, monkeypatch):
    spec = importlib.util.find_spec("foundry")
    if spec is None or torch.cuda.device_count() < 2:
        pytest.skip("requires the Foundry extra and two CUDA devices")
    hook = Path(spec.origin).with_name("libcuda_hook.so")
    monkeypatch.setenv("LD_PRELOAD", str(hook), prepend=os.pathsep)
    for mode in ("save", "load"):
        mp.spawn(_run_sum, args=(tmp_path, mode), nprocs=2)
