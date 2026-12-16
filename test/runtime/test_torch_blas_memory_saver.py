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

"""Real Torch BLAS workspaces must sleep without invalidating captured pointers."""

import gc
import os
import subprocess
import sys
from functools import partial
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(
    est_time=30, suite="runtime-1gpu", exclusive_gpu="checks zero allocator occupancy"
)


def _check():
    from tokenspeed_kernel.numerics.torch.gemm import torch_mm
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(partial(saver.named_region, "workspace"))
    with saver.named_region("executor_inputs"):
        a = torch.ones((16, 128), dtype=torch.bfloat16, device="cuda")
        b = torch.ones((256, 128), dtype=torch.bfloat16, device="cuda")
        bias = torch.ones((256,), dtype=torch.bfloat16, device="cuda")
        out = torch.empty((16, 256), dtype=torch.bfloat16, device="cuda")

    def forward():
        value = torch_mm(a, b, None, None, a.dtype, bias=bias)
        out.copy_(value)

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            forward()
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            forward()
    stream.synchronize()
    graph.replay()
    torch.cuda.synchronize()
    expected = out.cpu()
    pointers = [t.data_ptr() for t in (a, b, bias, out)]
    for cycle in range(2):
        gc.collect()
        torch.cuda.empty_cache()
        saver.pause(tag="weights")
        saver.pause(tag="cuda_graph")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        ordinary = sum(
            s["total_size"]
            for s in torch.cuda.memory_snapshot()
            if tuple(s["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, f"cycle={cycle}, ordinary_bytes={ordinary}"
        saver.resume(tag="weights")
        saver.resume(tag="cuda_graph")
        assert pointers == [t.data_ptr() for t in (a, b, bias, out)]
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
        # A new stream after resume must acquire managed workspaces too.
        with torch.cuda.stream(torch.cuda.Stream()):
            forward()
        torch.cuda.synchronize()
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires a CUDA GPU and memory saver",
)
@pytest.mark.parametrize("unified", ["0", "1"])
def test_torch_blas_graph_workspaces_survive_release(unified):
    import torch_memory_saver

    with torch_memory_saver.configure_subprocess():
        env = os.environ.copy()
        env["TORCH_CUBLASLT_UNIFIED_WORKSPACE"] = unified
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--check"],
            env=env,
            check=True,
            timeout=120,
        )


if __name__ == "__main__":
    assert sys.argv[1:] == ["--check"]
    _check()
