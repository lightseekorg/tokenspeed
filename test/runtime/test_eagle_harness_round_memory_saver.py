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

"""EAGLE-Harness round graphs release their private pool with the decode graph's."""

import gc
import subprocess
import sys
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(
    est_time=30, suite="runtime-1gpu", exclusive_gpu="measures device-wide free memory"
)


@torch.inference_mode()
def _check_round_graphs_release() -> None:
    """Capture a drafter's round graphs into a fresh private pool, so its
    segments are the round graphs' alone (the executor captures them into the
    decode graph's). Each ``cuda_graph`` release frees at least those bytes,
    and after the resume rounds on the graphs draft the trees eager rounds
    draft."""
    import os
    import random
    from tempfile import TemporaryDirectory
    from test.runtime.test_eagle_harness_round import (
        _TREE,
        MAX_BS,
        _rounds,
        _write_cost_data,
    )

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with TemporaryDirectory() as root:
        _write_cost_data(root)
        graphs = _rounds(root, late=None, forward_cycles=0, shape=_TREE)
        eager = _rounds(root, late=None, forward_cycles=0, shape=_TREE)
        graphs.drafter.bind_memory_saver_adapter(saver)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        pool = torch.cuda.graph_pool_handle()
        graphs.drafter.capture_round_graphs(MAX_BS, stream=stream, pool=pool)
        torch.cuda.current_stream().wait_stream(stream)
        graphs.ladder = (MAX_BS,)
        torch.cuda.synchronize()
        pool_bytes = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if tuple(segment["segment_pool_id"]) == tuple(pool)
        )
        assert pool_bytes > 0
        for _ in range(2):
            gc.collect()
            torch.cuda.empty_cache()
            free_before = torch.cuda.mem_get_info()[0]
            saver.pause("cuda_graph")
            torch.cuda.synchronize()
            released = torch.cuda.mem_get_info()[0] - free_before
            saver.resume("cuda_graph")
            assert released >= pool_bytes, (released, pool_bytes)
            trees = []
            for rounds in (graphs, eager):
                rng = random.Random(0)
                trees.append([])
                for bs in (1, 4, 8, 3):
                    slots = rounds.draft(bs, rng)
                    rounds.finish_round(bs)
                    rounds.drafter.complete_round()
                    trees[-1].append(rounds.verify_tree(slots))
            for graph_tree, eager_tree in zip(*trees, strict=True):
                assert torch.equal(graph_tree, eager_tree)
        graphs.drafter.release_round_graphs()
    print(f"ROUND_GRAPHS_RELEASE_OK pool_bytes={pool_bytes}", flush=True)
    # The subprocess owns preload-backed pools; skip their teardown at exit.
    os._exit(0)


def test_round_graphs_release_with_the_decode_graph():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA VMM memory saver hooks")
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_eagle_harness_round_memory_saver import "
                "_check_round_graphs_release; _check_round_graphs_release()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=300,
        )
