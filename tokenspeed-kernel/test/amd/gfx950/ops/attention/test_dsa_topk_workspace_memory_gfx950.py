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

"""The gfx950 DSA top-k keeps no persistent state in ordinary allocator segments.

The multi-CTA and persistent radix top-k (behind Kimi K3's DSA indexer and
GLM-5.3-Flash's KPool decode and prefill selections) cache zero-once
workspaces per stream and row bucket across launches, and graphs replay their
addresses. A memory release unmaps only the memory saver's regions, so the
cached workspaces must sit in the region the runtime registers with
``set_zeroed_state_region`` (its CPU-backed ``workspace`` region), never in an
ordinary Torch segment (``segment_pool_id == (0, 0)``), and an eager launch
must never take storage that a graph's pool owns. ``torch_memory_saver`` has
no ROCm build that separates regions, so private memory pools stand in for
them, and the test asserts the placement a release relies on over repeated
eager and graph runs, with a row bucket first used between them, unchanged
results and unchanged addresses. The KPool decode's multi-CTA top-k drives the
workspace cache, which every top-k plan shares.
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

_POOL = 4
_PAGE = 16
_KV_PAGE = _POOL * _PAGE
_HEADS = 32
_DIM = 128
_TOPK_POOLS = 512
_SCALE = _DIM**-0.5 * _HEADS**-0.5
_Q_LEN = 4


def _ordinary_bytes() -> int:
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def _pool_of(tensor: torch.Tensor) -> tuple[int, int]:
    pointer = tensor.data_ptr()
    for segment in torch.cuda.memory_snapshot():
        if segment["address"] <= pointer < segment["address"] + segment["total_size"]:
            return tuple(segment["segment_pool_id"])
    raise AssertionError(f"{pointer:#x} is in no allocator segment")


def _kpool_problem(seq_lens: list[int], generator: torch.Generator) -> dict:
    """A GLM-5.3-Flash KPool decode batch: FP8 index pages, shuffled tables."""
    pages = [-(-n // _KV_PAGE) for n in seq_lens]
    num_pages = sum(pages) + 1
    keys = torch.randn(num_pages * _PAGE, _DIM, device="cuda", generator=generator)
    scales = keys.abs().amax(-1, keepdim=True) / 448.0
    plane = torch.empty(num_pages, _PAGE * (_DIM + 4), dtype=torch.uint8, device="cuda")
    plane[:, : _PAGE * _DIM] = (
        (keys / scales).to(torch.float8_e4m3fn).view(torch.uint8).view(num_pages, -1)
    )
    plane[:, _PAGE * _DIM :] = scales.view(num_pages, _PAGE).view(torch.uint8)
    width = max(pages) + 1
    order = torch.randperm(num_pages, device="cuda", generator=generator)
    table = torch.zeros(len(seq_lens), width, dtype=torch.int32, device="cuda")
    used = 0
    for request, count in enumerate(pages):
        table[request, :count] = order[used : used + count].to(torch.int32)
        used += count
    rows = len(seq_lens) * _Q_LEN
    return {
        "q": torch.randn(rows, _HEADS, _DIM, device="cuda", generator=generator).to(
            torch.bfloat16
        ),
        "plane": plane.view(num_pages, _PAGE, _DIM + 4),
        "weights": torch.randn(rows, _HEADS, device="cuda", generator=generator).to(
            torch.bfloat16
        ),
        "seq_lens": torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
        "table": table,
        "max_seq_len": width * _KV_PAGE,
        "out": torch.empty(
            rows, _TOPK_POOLS * _POOL + _POOL - 1, dtype=torch.int32, device="cuda"
        ),
        "lens_out": torch.empty(rows, dtype=torch.int32, device="cuda"),
    }


def _check_topk_workspace_placement() -> None:
    import tokenspeed_kernel.workspace as workspace

    workspace_pool = torch.cuda.MemPool()
    inputs_pool = torch.cuda.MemPool()
    # What the executor registers before the kernels first load: its CPU-backed
    # workspace region, which the top-k then takes through add_state_region_setter.
    workspace.set_zeroed_state_region(lambda: torch.cuda.use_mem_pool(workspace_pool))

    from tokenspeed_kernel.ops.attention.kpool import kpool_decode_topk
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import kpool_decode, sparse_mla

    generator = torch.Generator(device="cuda").manual_seed(11)
    with torch.cuda.use_mem_pool(inputs_pool):
        # 16 verify rows: the multi-CTA top-k (row bucket 16).
        decode = _kpool_problem([70_000, 41_003, 9_001, 120_000], generator)
        # 24 rows, first selected after a release cycle: a new bucket (32).
        late_decode = _kpool_problem([33_000] * 6, generator)
        graph = torch.cuda.CUDAGraph()
        first_graph = torch.cuda.CUDAGraph()
    assert kpool_decode._kpool_topk_plan(16).kind == "multi-cta"
    assert kpool_decode._kpool_topk_plan(24).kind == "multi-cta"

    def select(problem: dict) -> torch.Tensor:
        kpool_decode_topk(
            problem["q"],
            problem["plane"],
            problem["weights"],
            problem["seq_lens"],
            problem["table"],
            problem["table"],
            pool_size=_POOL,
            page_size=_PAGE,
            kv_page_size=_KV_PAGE,
            topk_pools=_TOPK_POOLS,
            softmax_scale=_SCALE,
            q_len_per_req=_Q_LEN,
            max_seq_len=problem["max_seq_len"],
            out=problem["out"],
            lens_out=problem["lens_out"],
        )
        return problem["out"]

    def result(output: torch.Tensor) -> torch.Tensor:
        # The radix selections emit a row's slots in no fixed order.
        return output.sort(dim=1).values.cpu()

    def stream_workspaces(on: torch.cuda.Stream, counts: list[int]):
        with torch.cuda.stream(on):
            return [
                tensor
                for count in counts
                for tensor in sparse_mla._persistent_topk_workspace(
                    count,
                    decode["q"].device,
                    sparse_mla._allocate_multi_cta_topk_workspace,
                )
            ]

    expected = result(select(decode))

    # As the runtime captures: warm the capture stream eagerly, then capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        select(decode)
        with workspace.capture_session(graph), torch.cuda.graph(graph, stream=stream):
            select(decode)
    torch.cuda.current_stream().wait_stream(stream)
    captured = stream_workspaces(stream, [16])
    captured_pointers = [tensor.data_ptr() for tensor in captured]

    # A capture on a stream no eager launch warmed takes its workspace from the
    # graph's pool; the stream's later eager launches must not reuse it.
    first_stream = torch.cuda.Stream()
    first_stream.wait_stream(torch.cuda.current_stream())
    with (
        torch.cuda.stream(first_stream),
        workspace.capture_session(first_graph),
        torch.cuda.graph(first_graph, stream=first_stream),
    ):
        select(decode)
    torch.cuda.current_stream().wait_stream(first_stream)
    decode["out"].zero_()
    first_graph.replay()
    assert torch.equal(result(decode["out"]), expected)
    with torch.cuda.stream(first_stream):
        assert torch.equal(result(select(decode)), expected)
    torch.cuda.current_stream().wait_stream(first_stream)

    # Buckets the eager launches on the default stream have used so far.
    eager_counts = [16]
    late_expected = None
    for _ in range(3):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        # What a release would leave mapped: nothing outside the regions.
        assert _ordinary_bytes() == 0, _ordinary_bytes()
        cached = captured + stream_workspaces(torch.cuda.current_stream(), eager_counts)
        cached += stream_workspaces(first_stream, [16])
        for tensor in cached:
            assert _pool_of(tensor) == workspace_pool.id
            # Every launch leaves its workspace zeroed for the next.
            assert not tensor.any()
        assert [tensor.data_ptr() for tensor in captured] == captured_pointers
        assert torch.equal(result(select(decode)), expected)
        decode["out"].zero_()
        graph.replay()
        assert torch.equal(result(decode["out"]), expected)
        # A bucket first used after a release allocates its workspace lazily.
        if late_expected is None:
            late_expected = result(select(late_decode))
            eager_counts.append(24)
        assert torch.equal(result(select(late_decode)), late_expected)


def test_topk_workspaces_stay_in_the_state_region() -> None:
    # A fresh process, so no earlier test's allocations are counted.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, '.'); "
            "from amd.gfx950.ops.attention.test_dsa_topk_workspace_memory_gfx950 "
            "import _check_topk_workspace_placement; "
            "_check_topk_workspace_placement()",
        ],
        cwd=Path(__file__).resolve().parents[4],
        check=True,
        timeout=600,
    )
