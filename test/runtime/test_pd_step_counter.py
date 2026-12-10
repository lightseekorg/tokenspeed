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

"""Producer-step counters use the requested accelerator and publish progress."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

# This test imports the full runtime, so schedule it in runtime-1gpu.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.pd.utils import StepCounter  # noqa: E402


@pytest.mark.parametrize("device", ["cuda", "npu"])
def test_counter_publishes_progress_on_selected_device(device):
    if device == "npu":
        pytest.importorskip("torch_npu")
    module = torch.get_device_module(device)
    if not module.is_available():
        pytest.skip(f"{device} is unavailable")
    index = module.current_device()
    counter = StepCounter(device, index)
    address = counter.d_ready_cache_step.data_ptr()
    assert counter.d_ready_cache_step.device == torch.device(device, index)
    assert counter.d_ready_cache_step.item() == 0
    counter.record_cache()
    module.synchronize()
    assert counter.h_ready_cache_step.item() == 1
    counter.d_ready_cache_step.fill_(counter.COUNT_NUM_MAX - 1)
    counter.record_cache()
    module.synchronize()
    assert counter.h_ready_cache_step.item() == 0
    assert counter.d_ready_cache_step.data_ptr() == address

    with pytest.raises(RuntimeError, match="capture failed"):
        with counter.pause_publication():
            counter.record_cache()
            with counter.pause_publication():
                counter.record_cache()
            counter.record_cache()
            raise RuntimeError("capture failed")
    module.synchronize()
    assert counter.d_ready_cache_step.item() == counter.h_ready_cache_step.item() == 0
    counter.record_cache()
    module.synchronize()
    assert counter.h_ready_cache_step.item() == 1
    assert counter.d_ready_cache_step.data_ptr() == address


def _check_managed_counter_capture_and_release():
    from tokenspeed.runtime.execution.breakable_cuda_graph import (
        BreakableCapture,
        break_here,
    )
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    counter = StepCounter.create(
        "cuda", torch.cuda.current_device(), memory_saver_adapter=saver
    )
    with saver.named_region("executor_inputs"):
        source = torch.ones(4, device="cuda")
        output = torch.empty_like(source)
    address = counter.d_ready_cache_step.data_ptr()

    def forward():
        torch.add(source, 1, out=output)
        break_here(counter.record_cache, None)
        torch.mul(output, 2, out=output)

    def capture():
        graph = BreakableCapture(memory_saver_adapter=saver)
        with counter.pause_publication():
            forward()
            torch.cuda.synchronize()
            with graph:
                forward()
            graph.replay()
        return graph

    graph = capture()
    for cycle in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert counter.h_ready_cache_step.item() == cycle + 1
        assert output.cpu().tolist() == [4.0] * 4
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        ordinary = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0
        saver.resume(tag="weights")
        assert counter.d_ready_cache_step.data_ptr() == address
        assert counter.d_ready_cache_step.item() == cycle + 1
        # Rebuild after resume without publishing the dummy cache writes.
        del graph
        graph = capture()
        torch.cuda.synchronize()
        assert counter.d_ready_cache_step.item() == cycle + 1
        assert counter.h_ready_cache_step.item() == cycle + 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_counter_capture_and_repeated_weights_release():
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-c",
                "import os, runpy, sys; "
                "runpy.run_path(sys.argv[1])['_check_managed_counter_capture_and_release'](); "
                "os._exit(0)",
                str(Path(__file__).resolve()),
            ],
            check=True,
            timeout=180,
        )
