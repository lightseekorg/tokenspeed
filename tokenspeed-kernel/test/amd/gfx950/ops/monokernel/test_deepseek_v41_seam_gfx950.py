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

"""The DeepSeek V4.1 FFN seam stages (aput, seam, mix) across four ranks,
against the regular path's all-reduce fold and mHC kernels."""

from __future__ import annotations

import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from monokernel_testing import words  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.communication.triton import (  # noqa: E402
    rank_ordered_fold,
)
from tokenspeed_kernel.ops.residual import (  # noqa: E402
    mhc_apply_pre,
    mhc_mixes,
    mhc_post,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    layer,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    FLASH_TP4,
)

WORLD = 4
STEP = 5
LAUNCHES = 3
CASES = [(1, 1), (6, 6), (12, 6), (48, 6)]


def _shared_inputs(rows, launch, device):
    """The inputs every rank holds alike."""
    g = torch.Generator().manual_seed(1000 + launch)
    H = FLASH_TP4.hidden
    res = torch.randn(rows, 4, H, generator=g).bfloat16()
    post = 2 * torch.rand(rows, 4, generator=g)
    comb = torch.rand(rows, 4, 4, generator=g)
    comb = comb / comb.sum(-1, keepdim=True)
    pre = torch.rand(rows, 4, generator=g) + 1e-6
    fn = torch.randn(24, 4 * H, generator=g) / 64
    scale = torch.rand(3, generator=g)
    base = torch.randn(24, generator=g) / 4
    return tuple(t.to(device) for t in (res, post, comb, pre, fn, scale, base))


def _partial(rows, launch, rank, device):
    g = torch.Generator().manual_seed(7 * launch + rank)
    return (torch.randn(rows, FLASH_TP4.hidden, generator=g) / 4).bfloat16().to(device)


def _worker(rank, port, rows, chain):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=300),
    )
    try:
        device = torch.device(f"cuda:{rank}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, rank, device)
        plan = layer.ffn_plan(FLASH_TP4, rows, chain, False, False, None, False).only(
            ("aput", "seam", "mix")
        )
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        group.finish_prepare()
        H = FLASH_TP4.hidden
        for k in range(LAUNCHES):
            step = STEP + k
            res, post, comb, pre, fn, scale, base = _shared_inputs(rows, k, device)
            part = _partial(rows, k, rank, device)
            res_out = torch.zeros_like(res)
            pre_out = torch.zeros(rows, 4, device=device)
            post_out = torch.zeros(rows, 4, device=device)
            comb_out = torch.zeros(rows, 4, 4, device=device)
            dummy = torch.zeros(1, device=device)
            dist.barrier()
            layer.launch_gluon_deepseek_v41_ffn_gfx950(
                plan,
                scratch=scratch,
                step=torch.full((1,), step, dtype=torch.int32, device=device),
                layer=3,
                bases=group.bases,
                parity=k % 2,
                rank=rank,
                seam_ops=(
                    part.view(torch.int32),
                    res,
                    post,
                    comb,
                    pre,
                    fn,
                    scale,
                    base,
                    res_out,
                    pre_out,
                    post_out,
                    comb_out,
                ),
                norm_ops=(dummy,),
                router_ops=(dummy, dummy),
                shared_ops=(dummy,) * 4,
                expert_ops=(dummy,) * 5 + (0,) * 8,
                trace_buf=None,
            )
            torch.cuda.synchronize()
            parts = torch.stack([_partial(rows, k, r, device) for r in range(WORLD)])
            folded = rank_ordered_fold(parts, torch.empty_like(part))
            want_res = mhc_post(folded, res, post.unsqueeze(-1), comb)
            assert torch.equal(res_out, want_res), f"launch {k}: res'"
            want_y = mhc_apply_pre(want_res, pre, norm_weight=None, norm_eps=None)
            got_y = torch.stack(
                [words(scratch, plan, "yw", H // 2, row=r) for r in range(rows)]
            ).view(torch.bfloat16)
            assert torch.equal(got_y, want_y), f"launch {k}: y"
            want_pre, want_post, want_comb = mhc_mixes(
                want_res, fn, scale, base, layer.RMS_EPS, layer.HC_EPS, 20
            )
            torch.testing.assert_close(pre_out, want_pre, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(post_out, want_post, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(comb_out, want_comb, rtol=1e-4, atol=1e-5)
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("rows,chain", CASES, ids=[f"r{r}-c{c}" for r, c in CASES])
def test_seam_folds_posts_and_mixes(rows, chain):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(port, rows, chain), nprocs=WORLD, join=True)
