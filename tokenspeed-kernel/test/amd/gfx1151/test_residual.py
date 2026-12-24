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

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from tokenspeed_kernel.ops.residual import gated_residual_mix
from tokenspeed_kernel.platform import ArchVersion, current_platform
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from utils import assert_warmup_covers, recorded_triton_launches

_NAME = "gluon_hyperconnection_mix_gfx1151"
_PORTABLE = "triton_hyperconnection_mix"
_gpu = pytest.mark.skipif(
    not current_platform().is_amd
    or current_platform().arch_version != ArchVersion(11, 5),
    reason="requires RDNA 3.5",
)


@pytest.mark.skipif(not current_platform().is_amd, reason="AMD selection")
def test_mix_selection(mi350_platform):
    def choose(arch, dtype=torch.bfloat16, **changes):
        dense = dense_tensor_format(dtype)
        signature = format_signature(
            normalized=dense, projection_weight=dense, up_weight=dense
        )
        traits = {
            "hc_count": 4,
            "hidden_size": 2048,
            "lowrank": 256,
            "contiguous": True,
            "fused_tma_aligned": True,
            "num_tokens": 2,
            "deterministic": False,
            "weights_independent": True,
        }
        return select_kernel(
            "residual",
            "hyperconnection_mix",
            signature,
            platform=replace(
                mi350_platform, arch_version=arch, sm_features=frozenset()
            ),
            traits=traits | changes,
        ).name

    halo = ArchVersion(11, 5)
    assert choose(halo) == _NAME
    for arch in (ArchVersion(9, 5), ArchVersion(12, 0), ArchVersion(12, 5)):
        assert choose(arch) != _NAME
    for change in (
        {"hc_count": 2},
        {"hidden_size": 2560},
        {"lowrank": 320},
        {"num_tokens": 17},
        {"contiguous": False},
        {"fused_tma_aligned": False},
        {"dtype": torch.float16},
        {"deterministic": True},
    ):
        assert choose(halo, **change) == _PORTABLE


def _inputs(projection_rows):
    gen = torch.Generator(device="cuda").manual_seed(1347)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=gen, dtype=torch.bfloat16)

    return rand(17, 8192), rand(projection_rows, 8192) / 64, rand(8192, 256) / 16


def _run(x, down, up, **kwargs):
    return gated_residual_mix(
        x,
        down,
        up,
        4,
        2048,
        256,
        projection_rows=min(260, down.shape[0]),
        weights_independent=False,
        projection_scale=0.25,
        **kwargs,
    )


@_gpu
@pytest.mark.parametrize("stored_rows", [256, 260, 264])
def test_mix(stored_rows):
    x, down, up = _inputs(stored_rows)
    down[260:] = float("nan")
    for m in (1, 2, 3, 8, 15, 16):
        with recorded_triton_launches() as launches:
            actual = _run(x[:m].view(1, m, -1), down, up)
        assert _NAME in launches
        expected = _run(x[:m].view(1, m, -1), down, up, solution="triton")
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert (actual[1] is None) == (stored_rows == 256)


@_gpu
def test_mix_capture():
    from tokenspeed_kernel_amd.ops.gfx1151.residual import (
        gluon_hyperconnection_mix_gfx1151,
    )

    x, down, up = _inputs(264)

    def run(m):
        return _run(x[:m], down, up)

    assert_warmup_covers(
        [gluon_hyperconnection_mix_gfx1151], lambda: run(2), run, range(1, 17)
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = run(2)
        for _ in range(3):
            x.normal_()
            graph.replay()
            ref = _run(x[:2], down, up, solution="triton")
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
    torch.cuda.current_stream().wait_stream(stream)


@_gpu
def test_mix_fallback():
    x, down, up = _inputs(264)
    offset = x.flatten()[1:8193].reshape(1, -1)
    for a, b in ((x, up), (offset, up), (x[:2], up.T.contiguous().T)):
        with recorded_triton_launches() as launches:
            actual = _run(a, down, b)
        assert _NAME not in launches
        expected = _run(a, down, b, solution="triton")
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        with pytest.raises(ValueError):
            _run(a, down, b, override=_NAME)


@_gpu
def test_mix_deterministic():
    x, down, up = _inputs(264)
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        with recorded_triton_launches() as launches:
            actual = _run(x[:2], down, up)
        assert _NAME not in launches
        expected = _run(x[:2], down, up, solution="triton")
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        with pytest.raises(ValueError, match="Unsupported gfx1151"):
            _run(x[:2], down, up, override=_NAME)
    finally:
        torch.set_deterministic_debug_mode(previous)


def _release_resume():
    import gc

    from tokenspeed_kernel.ops.gemm import mm
    from torch_memory_saver import TorchMemorySaver

    saver = TorchMemorySaver()
    with saver.region(tag="weights", enable_cpu_backup=True):
        x, down, up = _inputs(264)
        weight = x.new_empty((12352, 2048)).normal_()
    saved = [(t, t.data_ptr(), t.cpu()) for t in (x, down, up, weight)]

    def project(m, rows):
        with recorded_triton_launches() as launches:
            product = mm(x.view(-1, 2048)[:m], weight)
            mixed = _run(x[:rows], down, up)
        assert "gluon_mm_bf16_decode_gfx1151" in launches
        assert _NAME in launches
        return tuple(t.cpu() for t in (product, *mixed))

    # Grow both eager outputs, then reuse the smallest shapes.
    for m, rows in ((1, 1), (2, 16), (1, 1)):
        expected = project(m, rows)
        gc.collect()
        torch.cuda.synchronize()
        # Match DeviceHandle.empty_cache after eager GEMMs drain.
        torch._C._cuda_clearCublasWorkspaces()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        ordinary = sum(
            seg["total_size"]
            for seg in torch.cuda.memory_snapshot()
            if seg["device"] == torch.cuda.current_device()
            and tuple(seg["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, ordinary
        saver.resume(tag="weights")
        for tensor, address, value in saved:
            assert tensor.data_ptr() == address
            assert torch.equal(tensor.cpu(), value)
        torch.testing.assert_close(project(m, rows), expected, atol=0, rtol=0)


@_gpu
def test_projection_release_resume():
    import subprocess
    import sys
    from pathlib import Path

    memory_saver = pytest.importorskip("torch_memory_saver")
    path = Path(__file__).resolve()
    source = (
        "import runpy, sys; "
        f"sys.path[:0] = [{str(path.parents[2])!r}, {str(path.parents[3] / 'python')!r}]; "
        f"runpy.run_path({str(path)!r})['_release_resume']()"
    )
    with memory_saver.configure_subprocess():
        subprocess.run([sys.executable, "-c", source], check=True, timeout=300)
