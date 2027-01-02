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

"""The whole DeepSeek V4.1 FFN launch across four ranks, against the regular
path's kernels: the attention fold and mHC seam, the FFN norm, the router
and top-k, the gfx950 A4W4 MoE, the MXFP8 shared expert, their sum and the
MoE all-reduce's fold; and a tail launch's Engram write (egt, ewk, egg, then
ent, exa and emx) against a reference Engram of the plain tail's streams."""

from __future__ import annotations

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import file_rendezvous, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from monokernel_testing import words  # noqa: E402
from tokenspeed_kernel.benchmark.muse_spark_monokernel_gluon import (  # noqa: E402
    _MoEWeights,
)
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.communication.triton import (  # noqa: E402
    rank_ordered_fold,
)
from tokenspeed_kernel.ops.model.deepseek_v41.monokernel import (  # noqa: E402
    prepare_deepseek_v41_draft_walk,
)
from tokenspeed_kernel.ops.quantization import (  # noqa: E402
    quantize_fp8,
    silu_and_mul_quantize_fp8_group32,
)
from tokenspeed_kernel.ops.residual import (  # noqa: E402
    mhc_apply_pre,
    mhc_mixes,
    mhc_post,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (  # noqa: E402
    gluon_mm_mxfp8_decode_num_counters_gfx950,
    gluon_mm_mxfp8_decode_partial_scratch_gfx950,
    launch_gluon_mm_mxfp8_decode_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe import (  # noqa: E402
    launch_gluon_router_sqrt_softplus_topk_gemv_gfx950,
    launch_gluon_sqrt_softplus_topk_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import (  # noqa: E402
    gluon_mxfp_precomputed_mxfp4_fused_moe,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused._common import (  # noqa: E402
    _extract_gluon_raw_s,
    _extract_gluon_raw_w,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.weight_preprocess import (  # noqa: E402
    preprocess_gluon_mxfp4_gfx950_moe_weights,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    layer,
    moe_input,
    walk,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    FLASH_TP4,
)

WORLD = 4
STEP = 21
LAUNCHES = 2
EXPERTS = 384
H = FLASH_TP4.hidden
I = FLASH_TP4.inter
# (rows, chain, same, tail): with same, every row is row 0, so its experts take
# more picks than one up unit holds; with tail, the launch ends with the next
# layer's attention boundary instead of the MoE output.
CASES = [
    (1, 1, False, False),
    (6, 6, False, False),
    (12, 6, False, False),
    (24, 6, False, False),
    (24, 6, True, False),
    (48, 6, True, False),
    (6, 6, False, True),
    (12, 6, False, True),
    (48, 6, False, True),
]


def _experts(rank, device):
    """Rank ``rank``'s routed expert shards through the regular gfx950
    preprocessing (the module the regular MoE reads)."""
    g = torch.Generator(device).manual_seed(500 + rank)
    kw = dict(dtype=torch.uint8, generator=g, device=device)
    w13 = torch.randint(0, 256, (EXPERTS, 2 * I, H // 2), **kw)
    s13 = torch.randint(120, 125, (EXPERTS, 2 * I, H // 32), **kw)
    w2 = torch.randint(0, 256, (EXPERTS, H, I // 2), **kw)
    s2 = torch.randint(118, 123, (EXPERTS, H, I // 32), **kw)
    module = _MoEWeights(w13, s13, w2, s2)
    preprocess_gluon_mxfp4_gfx950_moe_weights({}, module)
    return module


def _expert_ops(module, x_out):
    w13 = _extract_gluon_raw_w(module.w13_weight_triton_tensor)
    s13 = _extract_gluon_raw_s(module.w13_precision_config.b_mx_scale)
    w2 = _extract_gluon_raw_w(module.w2_weight_triton_tensor)
    s2 = _extract_gluon_raw_s(module.w2_precision_config.b_mx_scale)
    return (
        w13,
        s13,
        w2,
        s2,
        x_out,
        w13.stride(0),
        s13.stride(0),
        s13.stride(-2),
        s13.stride(-1),
        w2.stride(0),
        s2.stride(0),
        s2.stride(-2),
        s2.stride(-1),
    )


def _shared(rank, device):
    g = torch.Generator(device).manual_seed(900 + rank)
    kw = dict(dtype=torch.uint8, generator=g, device=device)

    def e4m3(shape):
        codes = torch.randint(0, 126, shape, **kw) | (
            torch.randint(0, 2, shape, **kw) << 7
        )
        scales = torch.randint(118, 124, (*shape[:-1], shape[-1] // 32), **kw)
        return codes.view(torch.float8_e4m3fn), scales

    return (*e4m3((2 * I, H)), *e4m3((H, I)))


def _rows(t, same):
    return t[:1].expand_as(t).contiguous() if same else t


def _common(rows, launch, device, same):
    g = torch.Generator().manual_seed(1000 + launch)
    res = _rows(torch.randn(rows, 4, H, generator=g).bfloat16(), same)
    post = _rows(2 * torch.rand(rows, 4, generator=g), same)
    comb = torch.rand(rows, 4, 4, generator=g)
    comb = _rows(comb / comb.sum(-1, keepdim=True), same)
    pre = _rows(torch.rand(rows, 4, generator=g) + 1e-6, same)
    fn = torch.randn(24, 4 * H, generator=g) / 64
    scale = torch.rand(3, generator=g)
    base = torch.randn(24, generator=g) / 4
    norm_w = (1 + torch.randn(H, generator=g) / 8).bfloat16()
    gate_w = (torch.randn(EXPERTS, H, generator=g) / 64).bfloat16()
    bias = torch.randn(EXPERTS, generator=g) / 16
    return tuple(
        t.to(device)
        for t in (res, post, comb, pre, fn, scale, base, norm_w, gate_w, bias)
    )


def _partial(rows, launch, rank, device, same):
    g = torch.Generator().manual_seed(7 * launch + rank)
    return _rows((torch.randn(rows, H, generator=g) / 4).bfloat16(), same).to(device)


def _mm8(a, a_s, b, b_s):
    m, k = a.shape
    counters = torch.zeros(
        max(
            gluon_mm_mxfp8_decode_num_counters_gfx950(
                m, b.shape[0], k, fp32_scales=False, preshuffled=False
            ),
            1,
        ),
        dtype=torch.int32,
        device=a.device,
    )
    return launch_gluon_mm_mxfp8_decode_gfx950(
        a,
        b,
        a_s,
        b_s,
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
        counters=counters,
        out=None,
        B_preshuffled=None,
        allocate_partials=gluon_mm_mxfp8_decode_partial_scratch_gfx950,
    )


def _regular_moe(x, x8, x8s, module, shared, gate_w, bias):
    """This rank's MoE partial on the regular path, from the launch's x."""
    parts = launch_gluon_router_sqrt_softplus_topk_gemv_gfx950(x, gate_w)
    weights, ids, _ = launch_gluon_sqrt_softplus_topk_gfx950(
        parts, 6, True, bias, None, None, False, 1.5
    )
    routed = gluon_mxfp_precomputed_mxfp4_fused_moe(
        x,
        weights,
        ids,
        module.w13_weight_triton_tensor,
        module.w2_weight_triton_tensor,
        w13_mx_scale=module.w13_precision_config.b_mx_scale,
        w2_mx_scale=module.w2_precision_config.b_mx_scale,
        expert_start=0,
        global_num_experts=EXPERTS,
        do_finalize=True,
        x_quantized=None,
        swiglu_alpha=1.0,
        swiglu_limit=10.0,
        swiglu_beta=0.0,
    )
    w13, s13, w2, s2 = shared
    h, hs = silu_and_mul_quantize_fp8_group32(_mm8(x8, x8s, w13, s13), 10.0)
    return routed + _mm8(h, hs, w2, s2)


def _assert_moe_close(got, want):
    """Check every element of the MoE output against the regular path's.

    The shared expert's MXFP8 GEMMs add their K splits in another order than
    the regular GEMM, so some E4M3 codes of its SiLU output sit one step off.
    An output element then moves by up to about one BF16 step of the
    output's largest magnitude, whatever its own size: at most 0.0063 of
    that magnitude past the relative bound, measured at 1 to 24 rows (the
    48-row case also passes). So
    every element must lie within 2^-6 of its value plus 2^-7 of the largest
    magnitude (one BF16 step there).
    """
    top = want.float().abs().max().item()
    torch.testing.assert_close(got, want, rtol=2**-6, atol=2**-7 * top)


def _check_boundary(
    k, boundary, moe, res_out, pre_out, post_out, comb_out, fn2, scale2, base2, norm2
):
    """A tail launch's next attention boundary against the regular boundary
    ops: res'' from the regular MoE output and the launch's FFN mixes, the
    next mixes from the launch's res'', x from res'' and the FFN pre (V4.1's
    shifted collapse), x's codes from its x, the tap from res''."""
    res2, pre2, post2, comb2, x2, x8, x8s, tap, _ = boundary
    want_res2 = mhc_post(moe, res_out, post_out.unsqueeze(-1), comb_out)
    _assert_moe_close(res2, want_res2)
    # The next layer's DSpark input tap: res'' 's mean over the streams.
    assert torch.equal(tap, res2.mean(dim=1))
    want_pre2, want_post2, want_comb2 = mhc_mixes(
        res2, fn2, scale2, base2, layer.RMS_EPS, layer.HC_EPS, 20
    )
    torch.testing.assert_close(pre2, want_pre2, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(post2, want_post2, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(comb2, want_comb2, rtol=1e-4, atol=1e-5)
    want_x2 = mhc_apply_pre(res2, pre_out, norm_weight=norm2, norm_eps=layer.RMS_EPS)
    torch.testing.assert_close(x2, want_x2, rtol=2**-7, atol=0)
    codes, scales = quantize_fp8(
        x2, granularity="token_group", group_size=32, scale_encoding="ue8m0"
    )
    assert torch.equal(x8.view(torch.uint8), codes.view(torch.uint8))
    assert torch.equal(x8s, scales.view(torch.uint8))


def _front_mixes(rows, chain, scale, base, boundary, device):
    """The front's fmx stage alone: the mixes from the join's partials."""
    plan = layer.front_plan(FLASH_TP4, rows, chain, None, 0, False, True).only(("fmx",))
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device=device)
    dummy = torch.zeros(1, device=device)
    layer.launch_gluon_deepseek_v41_front_gfx950(
        plan,
        scratch,
        torch.full((1,), 1, dtype=torch.int32, device=device),
        0,
        (dummy,) * 15,
        None,
        None,
        None,
        None,
        0,
        0,
        1e-6,
        1e-6,
        1.0,
        (-1, 1),
        (0, 0.0, 0.0),
        None,
        (scale, base, boundary[1], boundary[2], boundary[3], boundary[8]),
    )


def _worker(rank, init_method, rows, chain, same, tail):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=600),
    )
    try:
        device = torch.device(f"cuda:{rank}")
        modules = [_experts(r, device) for r in range(WORLD)]
        shareds = [_shared(r, device) for r in range(WORLD)]
        ctx = get_or_create_context(heap_size=512 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, rank, device)
        plan = layer.ffn_plan(FLASH_TP4, rows, chain, tail, False, None, False)
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        group.finish_prepare()
        for k in range(LAUNCHES):
            res, post, comb, pre, fn, scale, base, norm_w, gate_w, bias = _common(
                rows, k, device, same
            )
            part = _partial(rows, k, rank, device, same)
            res_out = torch.zeros_like(res)
            pre_out = torch.zeros(rows, 4, device=device)
            post_out = torch.zeros(rows, 4, device=device)
            comb_out = torch.zeros(rows, 4, 4, device=device)
            x_out = torch.zeros(rows, H, dtype=torch.bfloat16, device=device)
            # The next layer's attention mixes and norm, and the boundary's
            # outputs: res'', its pre, post and comb, x and x's E4M3 codes.
            _, _, _, _, fn2, scale2, base2, norm2, _, _ = _common(
                rows, k + 50, device, False
            )
            boundary = (
                torch.zeros_like(res),
                torch.zeros(rows, 4, device=device),
                torch.zeros(rows, 4, device=device),
                torch.zeros(rows, 4, 4, device=device),
                torch.zeros(rows, H, dtype=torch.bfloat16, device=device),
                torch.zeros(rows, H, dtype=torch.float8_e4m3fn, device=device),
                torch.zeros(rows, H // 32, dtype=torch.uint8, device=device),
                torch.zeros(rows, H, dtype=torch.bfloat16, device=device),
                # The join's partial sums (the next front's mixes).
                torch.zeros(rows * (H // 32) * 26, device=device),
            )
            dist.barrier()
            layer.launch_gluon_deepseek_v41_ffn_gfx950(
                plan,
                scratch=scratch,
                step=torch.full((1,), STEP + k, dtype=torch.int32, device=device),
                layer=7,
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
                norm_ops=(norm_w,),
                router_ops=(gate_w, bias),
                shared_ops=shareds[rank],
                expert_ops=_expert_ops(modules[rank], x_out),
                trace_buf=None,
                tail_ops=(
                    (res_out, fn2, scale2, base2, norm2, *boundary) if tail else None
                ),
            )
            if tail:
                # The next layer's front computes the boundary's mixes (fmx).
                _front_mixes(rows, chain, scale2, base2, boundary, device)
            torch.cuda.synchronize()
            parts = torch.stack(
                [_partial(rows, k, r, device, same) for r in range(WORLD)]
            )
            folded = rank_ordered_fold(parts, torch.empty_like(part))
            want_res = mhc_post(folded, res, post.unsqueeze(-1), comb)
            assert torch.equal(res_out, want_res), f"launch {k}: res'"
            want_pre, want_post, want_comb = mhc_mixes(
                want_res, fn, scale, base, layer.RMS_EPS, layer.HC_EPS, 20
            )
            torch.testing.assert_close(pre_out, want_pre, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(post_out, want_post, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(comb_out, want_comb, rtol=1e-4, atol=1e-5)
            # The MoE input: the regular norm up to its reduction order.
            xw = torch.stack(
                [
                    words(scratch, plan, "xw", moe_input.xw_words(H), row=r)
                    for r in range(rows)
                ]
            )
            x = xw[:, : H // 2].contiguous().view(torch.bfloat16)
            want_x = mhc_apply_pre(
                want_res, pre, norm_weight=norm_w, norm_eps=layer.RMS_EPS
            )
            torch.testing.assert_close(x, want_x, rtol=2**-7, atol=0)
            x8 = torch.empty(rows, H // 4, dtype=torch.int32, device=device)
            x8.copy_(xw[:, moe_input.x8_word(H) : moe_input.x8s_word(H)])
            x8s = torch.empty(rows, H // 128, dtype=torch.int32, device=device)
            x8s.copy_(xw[:, moe_input.x8s_word(H) :])
            moe = torch.stack(
                [
                    _regular_moe(
                        x,
                        x8.view(torch.float8_e4m3fn),
                        x8s.view(torch.uint8),
                        modules[r],
                        shareds[r],
                        gate_w,
                        bias,
                    )
                    for r in range(WORLD)
                ]
            )
            want = rank_ordered_fold(moe, torch.empty_like(x))
            if tail:
                _check_boundary(
                    k,
                    boundary,
                    want,
                    res_out,
                    pre_out,
                    post_out,
                    comb_out,
                    fn2,
                    scale2,
                    base2,
                    norm2,
                )
            else:
                _assert_moe_close(x_out, want)
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "rows,chain,same,tail",
    CASES,
    ids=[
        f"r{r}-c{c}" + ("-same" if same else "") + ("-tail" if tail else "")
        for r, c, same, tail in CASES
    ],
)
def test_ffn_launch_matches_regular_path(rows, chain, same, tail):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(
            _worker,
            args=(init_method, rows, chain, same, tail),
            nprocs=WORLD,
            join=True,
        )


ENGRAM_ROWS = 1000  # rows of the Engram table (sharded over the ranks)


def _engram_worker(rank, init_method, rows):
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
        module = _experts(rank * 10, device)
        shared = _shared(rank * 10, device)
        ctx = get_or_create_context(heap_size=1 << 30)
        group = IrisGroup(ctx, dist.group.WORLD, rank, device)
        plain = layer.ffn_plan(FLASH_TP4, rows, 1, True, False, None, False)
        eplan = layer.ffn_plan(FLASH_TP4, rows, 1, True, False, None, True)
        scratch = ctx.zeros((eplan.scratch_pairs,), dtype=torch.int64)
        group.finish_prepare()
        H = FLASH_TP4.hidden
        total, eps = ENGRAM_ROWS, 1e-20
        step = torch.full((1,), 1, dtype=torch.int32, device=device)
        # The table (alike on every rank; each holds its shard), wkv and the
        # gate's query and key norm weights.
        g = torch.Generator(device).manual_seed(1234)

        def e4m3(shape):
            c = torch.randint(
                0, 126, shape, dtype=torch.uint8, generator=g, device=device
            )
            sign = torch.randint(
                0, 2, shape, dtype=torch.uint8, generator=g, device=device
            )
            return c | (sign << 7)

        def e8(x):
            return torch.where(x == 0, 2.0**-127, torch.pow(2.0, x - 127.0))

        codes = e4m3((total, 256))
        exps = torch.randint(
            118, 126, (total, 8), dtype=torch.uint8, generator=g, device=device
        )
        start, end = rank * total // WORLD, (rank + 1) * total // WORLD
        table = codes[start:end].view(torch.float8_e4m3fn).contiguous()
        table_s = exps[start:end].contiguous()
        wkv = e4m3((5 * H, 6144)).view(torch.float8_e4m3fn)
        wkv_s = torch.randint(
            112, 116, (5 * H, 192), dtype=torch.uint8, generator=g, device=device
        )
        qw = (1 + torch.randn(4, H, generator=g, device=device) / 4).bfloat16()
        kw = (1 + torch.randn(4, H, generator=g, device=device) / 4).bfloat16()
        res, post, comb, pre, fn, scale, base, norm_w, gate_w, bias = _common(
            rows, 0, device, False
        )
        attn = _partial(rows, 0, rank, device, False)
        hashes = torch.randint(0, total, (rows, 24), generator=g, device=device)
        # Ids past the table read zeros.
        hashes[0, 3] = -1
        hashes[-1, 5] = total + 7

        def launch(plan, mask):
            seam = [
                torch.zeros_like(res),
                torch.zeros(rows, 4, device=device),
                torch.zeros(rows, 4, device=device),
                torch.zeros(rows, 4, 4, device=device),
            ]
            tail = [
                torch.zeros_like(res),
                torch.zeros(rows, 4, device=device),
                torch.zeros(rows, 4, device=device),
                torch.zeros(rows, 4, 4, device=device),
                torch.zeros(rows, H, dtype=torch.bfloat16, device=device),
                torch.zeros(rows, H, dtype=torch.float8_e4m3fn, device=device),
                torch.zeros(rows, H // 32, dtype=torch.uint8, device=device),
                torch.zeros(rows, H, dtype=torch.bfloat16, device=device),
                torch.zeros(rows * (H // 32) * 26, device=device),
            ]
            engram_ops = None
            if mask is not None:
                engram_ops = (
                    hashes,
                    hashes.stride(0),
                    mask.view(torch.uint8),
                    table.view(torch.uint8),
                    table_s,
                    table.stride(0),
                    table_s.stride(0),
                    start,
                    end,
                    total,
                    wkv,
                    wkv_s,
                    qw,
                    kw,
                    tail[0],
                    eps,
                )
            x_out = torch.zeros(rows, H, dtype=torch.bfloat16, device=device)
            dist.barrier()
            layer.launch_gluon_deepseek_v41_ffn_gfx950(
                plan,
                scratch=scratch,
                step=step,
                layer=0,
                bases=group.bases,
                parity=0,
                rank=rank,
                seam_ops=(
                    attn.view(torch.int32),
                    res,
                    post,
                    comb,
                    pre,
                    fn,
                    scale,
                    base,
                    *seam,
                ),
                norm_ops=(norm_w,),
                router_ops=(gate_w, bias),
                shared_ops=shared,
                expert_ops=_expert_ops(module, x_out),
                trace_buf=None,
                tail_ops=(seam[0], fn, scale, base, norm_w, *tail),
                engram_ops=engram_ops,
            )
            torch.cuda.synchronize()
            step.add_(1)
            dist.barrier()
            return seam, tail

        _, plain_tail = launch(plain, None)
        # Masked off, the Engram leaves the boundary as the plain tail's (the
        # other rows' table lines first: a stale line would show).
        keep = hashes.clone()
        hashes.copy_((hashes + 17) % total)
        _, off = launch(eplan, torch.zeros(rows, dtype=torch.bool, device=device))
        hashes.copy_(keep)
        for got, want in zip(off[:1] + off[4:7], plain_tail[:1] + plain_tail[4:7]):
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
        on = torch.ones(rows, dtype=torch.bool, device=device)
        on[rows // 2] = False
        seam, tail = launch(eplan, on)
        # The Engram of the plain tail's streams: the rows' table embeddings
        # (BF16), wkv's key and value, the gated value added to each stream.
        table_f = codes.view(torch.float8_e4m3fn).float() * e8(
            exps.float()
        ).repeat_interleave(32, 1)
        wkv_f = wkv.float() * e8(wkv_s.float()).repeat_interleave(32, 1)
        live = (hashes >= 0) & (hashes < total)
        emb = table_f[hashes.clamp(0, total - 1)] * live[..., None]
        kv = (emb.bfloat16().float().flatten(1) @ wkv_f.T).bfloat16().float()
        h = plain_tail[0].float()
        key = kv[:, : 4 * H].unflatten(-1, (4, H))
        value = kv[:, 4 * H :]
        rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(
            key.square().mean(-1) + eps
        )
        dot = (h * (qw.float() * kw.float()) * key).sum(-1) * rstd * H**-0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        gate = gate.masked_fill(~on[:, None], 0)
        want = (h + gate[..., None] * value[:, None, :]).bfloat16().float()
        got = tail[0].float()
        # At most two BF16 steps off: the gate's sums add in another order.
        assert ((got - want).abs() <= want.abs() * 2**-6 + 1e-3).all()
        assert torch.equal(tail[0][rows // 2], plain_tail[0][rows // 2])
        # The entry from the launch's own streams: the next mixes, x (the FFN
        # pre's collapse, normed) and its codes.
        res2 = tail[0]
        for got, want, tol in zip(
            tail[1:4],
            mhc_mixes(res2, fn, scale, base, layer.RMS_EPS, layer.HC_EPS, 20),
            ((1e-5, 1e-6), (1e-5, 1e-6), (1e-4, 1e-5)),
        ):
            torch.testing.assert_close(got, want, rtol=tol[0], atol=tol[1])
        want_x = mhc_apply_pre(
            res2, seam[1], norm_weight=norm_w, norm_eps=layer.RMS_EPS
        )
        torch.testing.assert_close(tail[4], want_x, rtol=2**-7, atol=0)
        codes8, scales8 = quantize_fp8(
            tail[4], granularity="token_group", group_size=32, scale_encoding="ue8m0"
        )
        assert torch.equal(tail[5].view(torch.uint8), codes8.view(torch.uint8))
        assert torch.equal(tail[6], scales8.view(torch.uint8))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("rows", [1, 6, 24])
def test_engram_tail_matches_reference(rows):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(_engram_worker, args=(init_method, rows), nprocs=WORLD, join=True)


def test_draft_walk_mailbox_holds_every_served_walk():
    """The walk's mailbox holds a walk of any request count it serves: at
    TP4 a direct walk of two requests doubles each rank's tile region, so it
    needs more pairs than a walk of nine."""
    vocab, block, most = 32320, 5, 9
    pairs = prepare_deepseek_v41_draft_walk(most, vocab, block, WORLD).scratch_pairs
    need = [walk.walk_pairs(n, vocab, block, WORLD) for n in range(1, most + 1)]
    assert pairs == max(need)
    assert need[1] > need[-1]
