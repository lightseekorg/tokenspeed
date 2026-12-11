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

import math

import pytest
import torch
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.ops.attention.qsa import qsa_block_scores
from tokenspeed_kernel.ops.attention.qsa import triton as qsa
from tokenspeed_kernel.platform import current_platform, max_active_ctas
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(
    not current_platform().is_nvidia, reason="CUDA score occupancy requires NVIDIA"
)


def _score_launch(graph):
    # AMD collects this module too; load CUDA bindings only when the tests run.
    from cuda.bindings import driver as cu

    raw = cu.CUgraph(graph.raw_cuda_graph())
    status, nodes, count = cu.cuGraphGetNodes(raw, 1)
    assert status == cu.CUresult.CUDA_SUCCESS
    assert count == 1
    status, params = cu.cuGraphKernelNodeGetParams(nodes[0])
    assert status == cu.CUresult.CUDA_SUCCESS
    threads = params.blockDimX * params.blockDimY * params.blockDimZ
    status, resident = cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        params.func, threads, params.sharedMemBytes
    )
    assert status == cu.CUresult.CUDA_SUCCESS
    return (params.gridDimX, params.gridDimY, params.gridDimZ), resident


@pytest.mark.parametrize("num_stages", [2, 3, 5])
@pytest.mark.parametrize("batch", [32, 64])
def test_score_wave_budget_tracks_compiled_resources(batch: int, num_stages: int):
    torch.manual_seed(359)
    width, heads, dim, page_size, num_blocks = 4, 4, 128, 64, 65536
    rows = batch * width
    query = torch.randn(rows, heads, dim, device="cuda", dtype=torch.bfloat16)
    keys = torch.randn(256, 1, dim, device="cuda", dtype=query.dtype)
    table = torch.ones(1, num_blocks // page_size, device="cuda", dtype=torch.int32)
    requests = torch.zeros(rows, device="cuda", dtype=torch.int64)
    complete = torch.full((rows,), 129, device="cuda", dtype=torch.int32)
    logits = torch.full((rows, num_blocks), float("nan"), device="cuda")
    args = (
        query,
        keys,
        table,
        requests,
        complete,
        logits,
        heads,
        dim,
        num_blocks,
        batch,
        page_size,
        *query.stride(),
        page_size * keys.stride(0),
        keys.stride(0),
        keys.stride(2),
        table.stride(0),
        logits.stride(0),
    )
    constants = {
        "BLOCK_N": 128,
        "BLOCK_H": heads,
        "BLOCK_D": dim,
        "QUERY_GROUP_SIZE": width,
        "LOOP_QUERY_GROUPS": False,
        "ENABLE_PDL": False,
    }
    kernel = qsa._qwen4_exp_qsa_score_blocks_kernel.warmup(
        *args, **constants, grid=(1,), num_warps=4, num_stages=num_stages
    )
    sm_count = torch.cuda.get_device_properties(query.device).multi_processor_count
    grid = qsa._score_grid(kernel, batch, triton.cdiv(num_blocks, 128), sm_count)
    kernel[grid](*args, *constants.values())
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        kernel[grid](*args, *constants.values())
    actual_grid, resident = _score_launch(graph)
    assert max_active_ctas(kernel) == resident
    launched = math.prod(actual_grid)
    budget = 3 * sm_count * resident
    assert launched <= budget
    # Capacity is large enough to fill the budget to within one group column.
    assert budget - launched < batch
    expected = torch.relu(query.float() @ keys[64:128, 0].float().T).sum(dim=1)
    expected = expected.repeat(1, 3)[:, :129]
    graph.replay()
    torch.testing.assert_close(logits[:, :129], expected, rtol=1e-5, atol=1e-4)
    assert torch.isnan(logits[:, 129:]).all()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("large_batch", [False, True])
def test_score_launch_bounds_waves_and_refreshes_groups(
    enabled: bool, large_batch: bool
):
    torch.manual_seed(367)
    sm_count = torch.cuda.get_device_properties("cuda").multi_processor_count
    # Exceed three waves even at the hardware's maximum block residency.
    rows = 64 * sm_count + 1 if large_batch else 128
    heads, dim, page_size, num_blocks = 3, 32, 64, 1024
    query = torch.randn(rows, heads, dim, device="cuda", dtype=torch.bfloat16)
    keys = torch.randn(192, 1, dim, device="cuda", dtype=query.dtype)
    table = torch.ones(1, num_blocks // page_size, device="cuda", dtype=torch.int32)
    requests = torch.zeros(rows, device="cuda", dtype=torch.int64)
    complete = torch.full((rows,), 129, device="cuda", dtype=torch.int32)

    def forward(query_view):
        return qsa.triton_qsa_block_scores(
            query_view,
            keys,
            table,
            requests,
            complete,
            page_size=page_size,
            queries_per_request=None,
            enable_pdl=enabled,
        )

    forward(query)
    with assert_no_triton_compile(qsa._qwen4_exp_qsa_score_blocks_kernel):
        # Runtime row/group counts must reuse the same specialization.
        forward(query[:-1])
        if not large_batch:
            for count in (1, 3, 16, 32):
                result = forward(query[:count])
                expected = torch.relu(
                    query[:count].float() @ keys[64:128, 0].float().T
                ).sum(dim=1)
                expected = expected.repeat(1, 3)[:, :129]
                torch.testing.assert_close(
                    result[:, :129], expected, rtol=1e-5, atol=1e-4
                )
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            actual = forward(query)
    grid, resident = _score_launch(graph)
    assert math.prod(grid) <= 3 * sm_count * resident
    if large_batch:
        assert grid[0] < rows
    for length in (129, 0, 17, 129):
        query.normal_()
        complete.fill_(length)
        graph.replay()
        expected = torch.relu(query.float() @ keys[64:128, 0].float().T).sum(dim=1)
        expected = expected.repeat(1, triton.cdiv(length, page_size))[:, :length]
        torch.testing.assert_close(actual[:, :length], expected, rtol=1e-5, atol=1e-4)


@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] < 9 if torch.cuda.is_available() else True,
    reason="requires NVIDIA FP8 tensor cores",
)
def test_fp8_score_reads_published_keys_after_graph_page_change():
    torch.manual_seed(439)
    rows, page_size, dim = 4, 64, 128
    query = torch.randn(rows, 4, dim, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(rows, 1, dim, dtype=query.dtype, device="cuda")
    logical = torch.arange(rows, device="cuda")
    owner = torch.zeros_like(logical)
    raw = torch.zeros(2, 4, 1, dim, dtype=k.dtype, device="cuda")
    pos = logical[:, None].expand(-1, 3)
    raw_pos = torch.zeros(2, 3, dtype=torch.int64, device="cuda")
    weights = torch.ones(dim, device="cuda")
    rotary = torch.randn(4, 64, device="cuda")
    table = torch.tensor([[2, 1]], dtype=torch.int32, device="cuda")
    frontiers = torch.tensor([1, 63, 65, 74], dtype=torch.int32, device="cuda")
    bf16 = torch.randn(3, page_size, 1, dim, dtype=k.dtype, device="cuda")
    # Match FlatKV atom bytes. The second half of each FP8 atom is a guard.
    storage = torch.full((3, 2 * page_size, dim), 7.0, device="cuda").to(
        torch.float8_e4m3fn
    )
    mirror = storage[:, :page_size]
    mirror.copy_(bf16[:, :, 0])

    def run():
        qsa.qwen4_exp_qsa_compress_and_store(
            k,
            logical,
            owner,
            logical + 64,
            raw,
            pos,
            raw_pos,
            weights,
            1e-6,
            rotary,
            table[0, 0].long() * 256 + logical,
            bf16,
            64,
            4,
            256,
            fp8_keys=mirror,
            stage_verify_buffers=None,
            stage_draft=False,
        )
        return qsa_block_scores(
            query,
            mirror,
            table,
            owner,
            frontiers,
            page_size=page_size,
            queries_per_request=4,
            enable_pdl=True,
            solution=None,
            override=None,
        )

    def check(scores, before):
        # Only the fourth token completes a group and publishes a key.
        expected = before.clone()
        page = int(table[0, 0])
        expected[page, 0].copy_(
            bf16[page, 0, 0].to(torch.float8_e4m3fn).view(torch.uint8)
        )
        torch.testing.assert_close(storage.view(torch.uint8), expected, rtol=0, atol=0)
        keys = bf16[table[0].long(), :, 0].flatten(0, 1).to(torch.float8_e4m3fn).float()
        ref = (query.to(torch.float8_e4m3fn).float() @ keys.T).relu().sum(1)
        valid = torch.arange(2 * page_size, device="cuda")[None, :] < frontiers[:, None]
        torch.testing.assert_close(scores[valid], ref[valid], atol=2e-4, rtol=1e-5)

    before = storage.view(torch.uint8).clone()
    check(run(), before)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scores = run()
    table.copy_(table.flip([1]))
    k.neg_()
    before = storage.view(torch.uint8).clone()
    graph.replay()
    check(scores, before)
