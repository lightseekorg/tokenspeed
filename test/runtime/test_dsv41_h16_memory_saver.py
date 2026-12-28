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

"""Small-head paged attention must not retain eager allocation segments."""

import gc
import subprocess
import sys
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(
    est_time=60, suite="runtime-1gpu", exclusive_gpu="checks managed GPU memory release"
)


@torch.inference_mode()
def _check_release():
    from tokenspeed_kernel.ops.attention import dsv41
    from tokenspeed_kernel.ops.gemm import (
        grouped_fp8_projection_quantize_fp8,
        prepare_grouped_fp8_projection,
    )

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.named_region("executor_inputs"):
        generator = torch.Generator().manual_seed(134)
        max_rows = 30
        q = torch.randn(max_rows, 16, 512, generator=generator).bfloat16().cuda()
        sw = torch.empty(2, 64, 528, dtype=torch.uint8, device="cuda")
        kv = torch.empty(8, 64, 288, dtype=torch.uint8, device="cuda")
        si = torch.arange(128, dtype=torch.int32).repeat(max_rows, 1).cuda()
        gi = torch.arange(512, dtype=torch.int32).repeat(max_rows, 1).cuda()
        sl = torch.full((max_rows,), 128, dtype=torch.int32, device="cuda")
        gl = torch.full((max_rows,), 512, dtype=torch.int32, device="cuda")
        sink = torch.randn(16, generator=generator).cuda()
        pos = torch.arange(max_rows, device="cuda")
        freq = torch.randn(max_rows, 64, generator=generator).cuda()
        for field, slots, name in ((sw, si, "swa"), (kv, gi, "global")):
            data = (
                torch.randn(slots.size(1), 512, generator=generator).bfloat16().cuda()
            )
            dsv41.cache_scatter(data, field, slots[0], name)
            del data

    with saver.named_region("executor_inputs"):
        weights = (
            torch.randn(2048, 4096, generator=generator).to(torch.float8_e4m3fn).cuda()
        )
        scales = torch.full((2048, 128), 122, dtype=torch.uint8, device="cuda")
        prepared = prepare_grouped_fp8_projection(weights, scales, 2)
        del scales

    def run(rows):
        result = dsv41.h16_decode(
            q[:rows],
            sw,
            si[:rows],
            sl[:rows],
            kv,
            gi[:rows],
            gl[:rows],
            sink,
            512**-0.5,
            pos[:rows],
            freq,
        )

        return (
            *result,
            *grouped_fp8_projection_quantize_fp8(
                *result, weights.view(2, 1024, 4096), prepared
            ),
        )

    def host(outputs):
        return tuple(x.contiguous().view(torch.uint8).cpu() for x in outputs)

    tensors = (
        q,
        sw,
        si,
        sl,
        kv,
        gi,
        gl,
        sink,
        pos,
        freq,
        weights.view(torch.uint8),
        prepared,
    )
    saved = [(x.data_ptr(), x.cpu()) for x in tensors]
    expected = host(run(6))
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(6)
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            captured = run(6)
    stream.synchronize()
    pointers = [x.data_ptr() for x in captured]
    for rows in (18, 24, max_rows):
        large = host(run(rows))
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        saver.pause()
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            assert not any(
                segment["total_size"]
                for segment in torch.cuda.memory_snapshot()
                if segment["device"] == torch.cuda.current_device()
                and tuple(segment["segment_pool_id"]) == (0, 0)
            )
        finally:
            saver.resume()
        for x, (ptr, value) in zip(tensors, saved, strict=True):
            assert x.data_ptr() == ptr and torch.equal(x.cpu(), value)
        assert [x.data_ptr() for x in captured] == pointers
        graph.replay()
        torch.testing.assert_close(host(captured), expected, rtol=0, atol=0)
        torch.testing.assert_close(host(run(rows)), large, rtol=0, atol=0)


def test_h16_attention_survives_release():
    from tokenspeed_kernel.ops.attention.dsv41.cute_dsl import supports_h16_decode

    if not torch.cuda.is_available() or not supports_h16_decode():
        pytest.skip("requires SM100-SM103 and PTX 9.2")
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_dsv41_h16_memory_saver import _check_release; _check_release()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=300,
        )
