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

"""Masked argmax survives managed-memory release in eager and graph execution."""

from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(
    est_time=30, suite="runtime-1gpu", exclusive_gpu="checks managed GPU memory release"
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires CUDA memory-saver hooks",
)


def _check_masked_argmax_memory_saver(capture, stride):
    import gc

    from tokenspeed_kernel.ops.sampling import argmax

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.named_region("executor_inputs"):
        logits = torch.zeros(32, 163840, device="cuda", dtype=torch.bfloat16)
        storage = torch.ones(32 * stride + 1, device="cuda", dtype=torch.bool)
        mask = storage[1::stride]

    def run():
        return argmax(logits, active_mask=mask)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), saver.named_region("workspace"):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = None
    actual = None
    if capture:
        graph = torch.cuda.CUDAGraph()
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            actual = run()
    for step in range(3):
        logits.zero_()
        logits[:, 7 + step] = 9
        mask.fill_(step != 1)
        mask[::2] = False
        expected = torch.where(mask.cpu(), 7 + step, 0)
        if capture:
            graph.replay()
        else:
            actual = run()
        assert torch.equal(actual.cpu(), expected)
        if not capture:
            del actual
            actual = None
        torch.cuda.synchronize()
        gc.collect()
        if capture:
            saver.pause("cuda_graph")
        saver.pause("weights")
        torch.cuda.empty_cache()
        ordinary = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, ordinary
        saver.resume("weights")
        if capture:
            saver.resume("cuda_graph")
            graph.replay()
        else:
            actual = run()
        assert torch.equal(actual.cpu(), expected)
        if not capture:
            del actual
            actual = None


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("stride", [1, 2])
def test_masked_argmax_memory_saver(capture, stride):
    import subprocess
    import sys
    from pathlib import Path

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    code = (
        f"import runpy; ns=runpy.run_path({str(Path(__file__).resolve())!r}); "
        f"ns['_check_masked_argmax_memory_saver']({capture!r}, {stride})"
    )
    with TorchMemorySaverAdapter.create(
        enable=True, device="cuda"
    ).configure_subprocess():
        subprocess.run([sys.executable, "-c", code], check=True)
