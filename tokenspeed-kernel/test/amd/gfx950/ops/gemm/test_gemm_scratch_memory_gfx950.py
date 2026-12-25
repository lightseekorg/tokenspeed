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

"""The gfx950 GEMMs keep no persistent state in ordinary allocator segments.

Split-K GEMMs cache per-stream FP32 partials across launches and take zeroed
arrival counters from ``zeroed_state``. A memory release unmaps only the
memory saver's regions, so both must sit in the region the runtime registers
with ``set_zeroed_state_region`` (its CPU-backed ``workspace`` region), never
in an ordinary Torch segment (``segment_pool_id == (0, 0)``).
``torch_memory_saver`` has no ROCm build, so private memory pools stand in for
the regions, and the test asserts the placement a release relies on over
repeated eager and graph runs with unchanged results and addresses.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)


def _ordinary_bytes() -> int:
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


# (M, N, K, BF16 activations): the moderate-M kernel split three ways (two M
# buckets), the decode kernel split by its heuristic, the MXFP8 decode
# kernel's FP32-scale form, and BF16 activations the decode kernel quantizes
# itself or the dispatcher quantizes first.
_CASES = [
    (128, 2688, 6144, False),
    (20, 2688, 6144, False),
    (20, 2048, 6144, False),
    (65, 1024, 3072, False),
    (4, 2688, 6144, True),
    (128, 4096, 2048, True),
    # The general path: whole-wave 256x256 rows, then a split-K remainder
    # whose partials grow the per-stream buffer.
    (8192, 2688, 6144, False),
    (3000, 2688, 6144, False),
]


def _check_scratch_placement() -> None:
    import tokenspeed_kernel.workspace as workspace
    from tokenspeed_kernel.ops.gemm import mm
    from tokenspeed_kernel.ops.quantization import quantize_fp8
    from tokenspeed_kernel_amd._scratch import growing_stream_scratch, stream_scratch

    weights_pool = torch.cuda.MemPool()
    workspace_pool = torch.cuda.MemPool()
    inputs_pool = torch.cuda.MemPool()
    # What the executor registers: its CPU-backed workspace region.
    workspace.set_zeroed_state_region(lambda: torch.cuda.use_mem_pool(workspace_pool))
    generator = torch.Generator(device="cuda").manual_seed(3)

    problems = []
    with torch.cuda.use_mem_pool(weights_pool):
        weights = {
            (n, k): (
                (torch.randn(n, k, device="cuda", generator=generator) * 0.05).to(
                    torch.float8_e4m3fn
                ),
                torch.rand(
                    (n + 127) // 128, k // 128, device="cuda", generator=generator
                )
                * 0.01,
            )
            for _, n, k, _ in _CASES
        }
    with torch.cuda.use_mem_pool(inputs_pool):
        for m, n, k, bf16 in _CASES:
            x = torch.randn(m, k, device="cuda", generator=generator).bfloat16()
            codes, scales = quantize_fp8(
                x, granularity="token_group", group_size=128, scale_encoding="float32"
            )
            out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
            problems.append((x if bf16 else codes, None if bf16 else scales, n, k, out))
        graph = torch.cuda.CUDAGraph()

    def run(problem) -> torch.Tensor:
        a, a_scales, n, k, out = problem
        w, w_scales = weights[(n, k)]
        return mm(
            a,
            w,
            A_scales=a_scales,
            B_scales=w_scales,
            out_dtype=torch.bfloat16,
            quant="mxfp8",
            block_size=[128, 128],
            out=out,
        )

    def eager() -> list[torch.Tensor]:
        return [run(problem).cpu() for problem in problems]

    expected = eager()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(problems[0])
        with workspace.capture_session(graph), torch.cuda.graph(graph, stream=stream):
            run(problems[0])
    torch.cuda.current_stream().wait_stream(stream)

    # The scratch the launches cached is in the region, at fixed addresses.
    cached = stream_scratch(
        ("fp32_partials", 3 * 2 * 42 * 64 * 64),
        torch.device("cuda"),
        lambda: torch.empty(0, device="cuda"),
    )
    assert cached.numel() == 3 * 2 * 42 * 64 * 64
    pointer = cached.data_ptr()
    # The general path's partials: one buffer, grown once to the largest run.
    grown = growing_stream_scratch(
        ("mxfp8_split_k_partials",), 1, torch.float32, torch.device("cuda")
    )
    grown_pointer = grown.data_ptr()
    assert grown_pointer != 0

    for _ in range(3):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        # What a release would leave mapped: nothing outside the regions.
        assert _ordinary_bytes() == 0, _ordinary_bytes()
        actual = eager()
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        problems[0][4].zero_()
        graph.replay()
        torch.testing.assert_close(problems[0][4].cpu(), expected[0], rtol=0, atol=0)
        assert cached.data_ptr() == pointer
        assert (
            growing_stream_scratch(
                ("mxfp8_split_k_partials",), 1, torch.float32, torch.device("cuda")
            ).data_ptr()
            == grown_pointer
        )


def _check_grouped_projection() -> None:
    from tokenspeed_kernel.ops.gemm import grouped_bf16_projection

    pool = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(pool):
        x = torch.randn(298, 8, 4096, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(8, 1024, 4096, device="cuda", dtype=x.dtype)
        out = torch.empty(298, 8, 1024, device="cuda", dtype=x.dtype)
        expected = {m: torch.einsum("tgd,grd->tgr", x[:m], w).cpu() for m in (2, 298)}
    pointers = [t.data_ptr() for t in (x, w, out)]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            # Grow the temporary output after a two-token decode.
            for rows in (2, 298):
                out.zero_()
                grouped_bf16_projection(x[:rows], w, out[:rows], "torch")
                torch.testing.assert_close(
                    out[:rows].cpu(), expected[rows], rtol=0, atol=0
                )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                grouped_bf16_projection(x, w, out, "torch")
            out.zero_()
            graph.replay()
            torch.testing.assert_close(out.cpu(), expected[298], rtol=0, atol=0)
            # As in the executor, release BLAS workspaces only after dropping
            # the graph that can still reference their addresses.
            torch.cuda.synchronize()
            graph.reset()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            assert _ordinary_bytes() == 0
            assert pointers == [t.data_ptr() for t in (x, w, out)]


def _run_in_fresh_process(check: str) -> None:
    # A fresh process, so no earlier test's allocations are counted.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, '.'); "
            "from amd.gfx950.ops.gemm.test_gemm_scratch_memory_gfx950 import "
            f"{check}; {check}()",
        ],
        cwd=Path(__file__).resolve().parents[4],
        check=True,
        timeout=600,
    )


def test_split_k_scratch_and_counters_stay_in_the_state_region() -> None:
    _run_in_fresh_process("_check_scratch_placement")


def test_grouped_projection_releases_temporary_output() -> None:
    _run_in_fresh_process("_check_grouped_projection")
