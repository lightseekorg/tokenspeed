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
against the regular path's all-reduce fold and mHC kernels; and the seam of
a launch from the attention output, fed by wob's tiled partials."""

from __future__ import annotations

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import file_rendezvous, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from monokernel_testing import payloads, words  # noqa: E402
from test_deepseek_v41_head_gfx950 import (  # noqa: E402
    dequantize_groups,
    woa_reference,
)
from test_deepseek_v41_shared_gfx950 import _e4m3, _regular_mm  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.communication.triton import (  # noqa: E402
    rank_ordered_fold,
)
from tokenspeed_kernel.ops.residual import (  # noqa: E402
    mhc_mixes,
    mhc_post,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    head,
    layer,
    seam,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    FLASH_TP4,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import launch_tag  # noqa: E402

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


def _worker(rank, init_method, rows, chain):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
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
            # Match seam.publish's FMA order (normalized mhc_apply_pre's collapse).
            streams = want_res.double()
            pre_f64 = pre.double()
            acc = (pre_f64[:, 0:1] * streams[:, 0]).float()
            for s in range(1, 4):
                acc = (pre_f64[:, s : s + 1] * streams[:, s] + acc.double()).float()
            want_y = acc.bfloat16()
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
    with file_rendezvous() as init_method:
        mp.spawn(_worker, args=(init_method, rows, chain), nprocs=WORLD, join=True)


def _proj_worker(rank, init_method, rows):
    """Run woa, wob and the seam past 16 rows.

    woa, wob and the seam past 16 rows: wob's tasks take a 16-row tile and
    raise the tile's flags, which the seam polls.
    """
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=300),
    )
    try:
        device = torch.device(f"cuda:{rank}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, rank, device)
        plan = layer.ffn_plan(FLASH_TP4, rows, 6, False, True, None, False).only(
            ("woa", "wob", "seam", "mix")
        )
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        group.finish_prepare()
        H = FLASH_TP4.hidden
        groups = head.groups(WORLD)
        g = torch.Generator().manual_seed(600 + rank)
        attn = (torch.randn(rows, 8 * groups, 512, generator=g) / 4).bfloat16()
        attn = attn.to(device)
        woa, woa_s = _e4m3((groups * 1024, 4096), g)
        woa = woa.view(groups, 1024, 4096).to(device)
        woa_s = woa_s.view(groups, 1024, 128).to(device)
        wob, wob_s = _e4m3((H, groups * 1024), g)
        wob, wob_s = wob.to(device), wob_s.to(device)
        res, post, comb, pre, fn, scale, base = _shared_inputs(rows, 0, device)
        res_out = torch.zeros_like(res)
        outs = [torch.zeros(rows, 4, device=device) for _ in range(2)]
        comb_out = torch.zeros(rows, 4, 4, device=device)
        dummy = torch.zeros(1, device=device)
        dist.barrier()
        layer.launch_gluon_deepseek_v41_ffn_gfx950(
            plan,
            scratch=scratch,
            step=torch.full((1,), STEP, dtype=torch.int32, device=device),
            layer=3,
            bases=group.bases,
            parity=0,
            rank=rank,
            seam_ops=(
                dummy,
                res,
                post,
                comb,
                pre,
                fn,
                scale,
                base,
                res_out,
                *outs,
                comb_out,
            ),
            norm_ops=(dummy,),
            router_ops=(dummy, dummy),
            shared_ops=(dummy,) * 4,
            expert_ops=(dummy,) * 5 + (0,) * 8,
            trace_buf=None,
            head_ops=(attn, attn.stride(0), woa, woa_s, wob, wob_s),
        )
        torch.cuda.synchronize()
        dist.barrier()
        # The ranks' partials as this rank received them, [source rank][H].
        # Tagged pairs up to the seam's pair rows, else words.
        apart = torch.stack(
            [
                (
                    payloads(
                        scratch,
                        plan,
                        "apart",
                        WORLD * H // 2,
                        launch_tag(STEP, 3),
                        row=r,
                    )
                    if rows <= seam.PAIR_ROWS
                    else words(scratch, plan, "apart", WORLD * H // 2, row=r)
                )
                for r in range(rows)
            ]
        ).view(rows, WORLD, H // 2)
        parts = apart[:, :WORLD].transpose(0, 1).contiguous().view(torch.bfloat16)
        # This rank's partial: wo_a and wo_b of its attention output.
        # wob from woa's own codes (test_deepseek_v41_head_gfx950), which
        # match the reference's within its rounding.
        width = groups * 1024
        wow = torch.stack(
            [
                words(scratch, plan, "wow", head.wow_words(WORLD), row=r)
                for r in range(rows)
            ]
        )
        codes = wow[:, : width // 4].contiguous().view(torch.float8_e4m3fn)
        scales = wow[:, width // 4 :].to(torch.uint8).contiguous()
        want_codes, want_scales = woa_reference(attn, woa, woa_s)
        torch.testing.assert_close(
            dequantize_groups(codes, scales),
            dequantize_groups(want_codes, want_scales),
            rtol=2**-3,
            atol=2**-6 * dequantize_groups(want_codes, want_scales).abs().max().item(),
        )
        want_part = _regular_mm(codes, scales, wob, wob_s)
        torch.testing.assert_close(
            parts[rank].float(),
            want_part.float(),
            rtol=2**-6,
            atol=2**-7 * want_part.float().abs().max().item(),
        )
        # The seam folded every rank's partial of every tile.
        folded = rank_ordered_fold(parts, torch.empty_like(parts[0]))
        want_res = mhc_post(folded, res, post.unsqueeze(-1), comb)
        assert torch.equal(res_out, want_res)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("rows", [24, 48])
def test_seam_folds_wob_tiles(rows):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(_proj_worker, args=(init_method, rows), nprocs=WORLD, join=True)
