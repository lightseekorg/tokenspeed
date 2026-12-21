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

"""Run with torchrun on 2, 4, 8 or 16 ranks in one NVLink domain."""

import os

import pytest
import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.communication import DeferredExpertRows
from tokenspeed_kernel.ops.communication import trtllm as comm
from tokenspeed_kernel.ops.quantization import MXFP8Rows
from tokenspeed_kernel.ops.quantization.triton import _quantize_fp8_group32_swizzled
from tokenspeed_kernel.thirdparty.cuda.moe import moe_finalize_fuse_shared

pytestmark = pytest.mark.skipif(
    int(os.getenv("WORLD_SIZE", "1")) not in (2, 4, 8, 16)
    or not torch.cuda.is_available(),
    reason="requires a supported MNNVL group",
)


@pytest.mark.parametrize("quantize", [False, True])
def test_moe_mhc_contribution_and_mxfp8_match_separate_graph(quantize):
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group("nccl", device_id=device)
    group = dist.group.WORLD
    rank = dist.get_rank(group)
    # The two-shot allocation for 256 rows also fits 128 one-shot TP4 rows.
    if not comm.ensure_workspace_initialized(rank, group, 256, 5120, False):
        pytest.skip("No collective workspace")

    def bf(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)

    if not comm.supports_allreduce_mhc_post_norm(bf(6, 5120), bf(5120), group):
        pytest.skip("Requires the MNNVL mHC pattern")
    limit = {2: 128, 4: 128, 8: 12, 16: 6}[dist.get_world_size(group)]
    assert not comm.supports_allreduce_mhc_post_norm(
        bf(limit + 1, 5120), bf(5120), group, routed_top_k=6
    )
    for rows in (1, 6, 12, 18, 24, 26, 30, 52, 64, 127, 128):
        if rows > limit:
            break
        activation = bf(rows, 5120)
        for weighted_dtype in (torch.float32, torch.bfloat16):
            torch.manual_seed(324 + rank)
            routes = bf(6 * rows, 5376)
            index = torch.randperm(6 * rows, device=device, dtype=torch.int32)
            index[::11] = -1
            weights = torch.rand(rows, 6, device=device, dtype=weighted_dtype)
            shared = bf(rows, 5120) if weighted_dtype == torch.bfloat16 else None
            torch.manual_seed(110)
            residual = bf(rows, 4, 5120)
            pre, post = (torch.rand(rows, 4, device=device) for _ in range(2))
            comb = torch.randn(rows, 4, 4, device=device).softmax(-1)
            norm = bf(5120)
            inputs = (residual, post, comb, pre, norm, 1.0e-6, group)

            def reference():
                local = moe_finalize_fuse_shared(
                    routes, index, weights, shared, 6, True, hidden_dim=5120
                )
                res, x = comm.allreduce_mhc_post_norm(local, *inputs)
                if quantize:
                    return res, x, *_quantize_fp8_group32_swizzled(x)
                return res, x

            deferred = DeferredExpertRows(routes, weights, index, shared)
            assert comm.supports_allreduce_mhc_post_norm(
                activation, norm, group, routed_top_k=6
            )
            assert not comm.supports_allreduce_mhc_post_norm(
                activation, norm, group, routed_top_k=8
            )

            def fused():
                out = MXFP8Rows.empty_swizzled(rows, 5120, device) if quantize else None
                res, x = comm.allreduce_mhc_post_norm(deferred, *inputs, fp8_out=out)
                if out is None:
                    return res, x
                return res, x, out.codes, out.scales

            def compare(actual, expected):
                diff = torch.stack(
                    [
                        (a.view(torch.uint8) != b.view(torch.uint8)).sum()
                        for a, b in zip(actual, expected, strict=True)
                    ]
                )
                dist.all_reduce(diff)
                assert not diff.any(), diff.cpu().tolist()

            compare(fused(), reference())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = fused()
            for _ in range(3):
                routes.mul_(-0.9)
                graph.replay()
                compare(captured, reference())
