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

"""The GLM-5.3-Flash FFN launch across four ranks against the regular path's
gfx950 kernels: the Iris all-reduce's fold and mHC post, the decode mHC
pre-mapping, the fused router and sigmoid-bias top 8, the A4W4 MoE with the
fused MXFP4 shared expert (a dense layer's: the block-FP8 GEMMs and the
clamped SwiGLU), the FFN all-reduce's fold and post, and a tail launch's
next attention input; also that every row of a launch equals a one-row
launch of it, bit for bit, and that launches after the first compile
nothing."""

from __future__ import annotations

import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.activation import silu_and_mul  # noqa: E402
from tokenspeed_kernel.ops.attention.kpool import kpool_decode_append  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.communication.triton import (  # noqa: E402
    rank_ordered_fold,
)
from tokenspeed_kernel.ops.gemm import mm, mm_activation_scale_layout  # noqa: E402
from tokenspeed_kernel.ops.layernorm.triton import (  # noqa: E402
    rmsnorm_fused_parallel,
)
from tokenspeed_kernel.ops.quantization import (  # noqa: E402
    quantize_fp8,
    silu_and_mul_quantize_fp8_group128,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (  # noqa: E402
    launch_gluon_gemv_a16w16_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp4.mm import (  # noqa: E402
    preshuffle_mxfp4_weight,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.blockscale_decode import (  # noqa: E402
    launch_gluon_mm_fp8_blockscale_decode_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.mhc import (  # noqa: E402
    launch_gluon_mhc_post_gfx950,
    launch_gluon_mhc_pre_decode_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.mxfp4_gemm import (  # noqa: E402
    launch_gluon_mxfp4_a4w4_moe_apply_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.n16_weights import (  # noqa: E402
    preprocess_n16_mxfp4_weights,
    shuffle_shared_expert_scales,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.router_sigmoid_topk import (  # noqa: E402
    gluon_router_sigmoid_bias_topk_num_counters_gfx950,
    launch_gluon_router_sigmoid_bias_topk_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm53_flash import (  # noqa: E402
    dense,
    dsa,
    layer,
    seam,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm53_flash.dims import (  # noqa: E402
    FLASH_TP4,
    PICKS,
)
from tokenspeed_kernel_amd.ops.gfx950.transform.hadamard import (  # noqa: E402
    launch_gluon_hadamard_transform_128_gfx950,
)

WORLD = 4
STEP = 31
EXPERTS = 288
H = FLASH_TP4.hidden
I = FLASH_TP4.inter
EPS = (1e-5, 1e-6, 1e-5, 1e-5, 1e-6)
# A dense layer's MLP a rank holds (intermediate 12288 at TP4), and the rows
# from which the regular path's producers quantize its projections' inputs
# (the runtime's takes_group_fp8_rows).
DENSE_I = 12288 // WORLD
FP8_ROWS = tuple(range(8, dense.MAX_ROWS + 1))


class _Bank(torch.nn.Module):
    def __init__(self, w13, s13, w2, s2):
        super().__init__()
        for name, value in zip(
            ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"),
            (w13, s13, w2, s2),
        ):
            self.register_parameter(
                name, torch.nn.Parameter(value, requires_grad=False)
            )


def _experts(rank, device):
    """Rank ``rank``'s routed and shared expert shards in the regular A4W4
    layouts (N16 banks; the shared expert's MFMA-tile weights)."""
    g = torch.Generator(device).manual_seed(500 + rank)
    kw = dict(dtype=torch.uint8, generator=g, device=device)
    bank = _Bank(
        torch.randint(0, 256, (EXPERTS, 2 * I, H // 2), **kw),
        torch.randint(117, 121, (EXPERTS, 2 * I, H // 32), **kw),
        torch.randint(0, 256, (EXPERTS, H, I // 2), **kw),
        torch.randint(117, 121, (EXPERTS, H, I // 32), **kw),
    )
    preprocess_n16_mxfp4_weights(bank)
    sgu, sdn = shuffle_shared_expert_scales(
        torch.randint(117, 121, (2 * I, H // 32), **kw),
        torch.randint(117, 121, (H, I // 32), **kw),
    )
    shared = (
        preshuffle_mxfp4_weight(torch.randint(0, 256, (2 * I, H // 2), **kw)),
        sgu,
        preshuffle_mxfp4_weight(torch.randint(0, 256, (H, I // 2), **kw)),
        sdn,
    )
    routed = (
        bank.w13_weight.data,
        bank.w13_weight_scale.data,
        bank.w2_weight.data,
        bank.w2_weight_scale.data,
    )
    return routed, shared


def _hc(g):
    fn = torch.randn(24, 4 * H, generator=g) / 128
    scale = torch.rand(3, generator=g)
    base = torch.randn(24, generator=g) / 4
    norm = (1 + torch.randn(H, generator=g) / 8).bfloat16()
    return fn, scale, base, norm


def _common(rows, launch, device, same):
    g = torch.Generator().manual_seed(1000 + launch)
    res = torch.randn(rows, 4, H, generator=g).bfloat16()
    post = 2 * torch.rand(rows, 4, generator=g)
    comb = torch.rand(rows, 4, 4, generator=g)
    comb = comb / comb.sum(-1, keepdim=True)
    if same:
        res, post, comb = (t[:1].expand_as(t).contiguous() for t in (res, post, comb))
    ffn = _hc(g)
    attn2 = _hc(g)
    gate_w = (torch.randn(EXPERTS, H, generator=g) / 32).bfloat16()
    bias = torch.randn(EXPERTS, generator=g) / 16
    out = (res, post, comb, *ffn, *attn2, gate_w, bias)
    return tuple(t.to(device) for t in out)


def _partial(rows, launch, rank, device, same):
    g = torch.Generator().manual_seed(7 * launch + rank)
    part = (torch.randn(rows, H, generator=g) / 4).bfloat16()
    if same:
        part = part[:1].expand_as(part).contiguous()
    return part.to(device)


def _ffn_partial(scratch, plan, parity, row, source):
    """Rank ``source``'s FFN partial (a MoE layer's or a dense layer's) of
    row ``row`` in this rank's copy
    ``parity`` of ``mpart``, where every rank puts its tagged pairs up to
    ``PAIR_ROWS`` rows. (Past them the joins zero the partials' zero-sentinel
    words once they read them, and ``res''`` checks the fold.)"""
    assert plan.rows <= seam.PAIR_ROWS
    base = plan.offset("mpart") + parity * plan.peer_copy("mpart")
    offset = base + row * plan.row_pairs
    pairs = scratch[offset + source * H // 2 : offset + (source + 1) * H // 2]
    words = (pairs & 0xFFFFFFFF).to(torch.int32)
    return words.contiguous().view(torch.bfloat16)


def _mpz_words(scratch, plan):
    """This rank's copy of ``mpz``, the FFN partials' zero-sentinel words."""
    pairs = dict(seam.fixed(H))["mpz"]
    return scratch[plan.offset("mpz") : plan.offset("mpz") + pairs]


def _assert_mpz_clean(scratch, plan, what):
    """The joins zeroed every FFN partial word they read: the next launch's
    combine or ddn stores into a zeroed copy."""
    left = int(torch.count_nonzero(_mpz_words(scratch, plan)))
    assert left == 0, f"{what} left {left} FFN partial words in mpz"


def _read_routes(outs, scratch, plan, rows):
    """The launch's routes (topk's ``rt`` pairs: 8 experts, then 8 weights)
    into ``outs``."""
    rt = torch.stack(
        [
            scratch[plan.offset("rt") + r * plan.row_pairs :][:16] & 0xFFFFFFFF
            for r in range(rows)
        ]
    ).to(torch.int32)
    outs["ids"] = rt[:, :8].contiguous()
    outs["weights"] = rt[:, 8:].contiguous().view(torch.float32)


def _launch(
    plan,
    scratch,
    queue,
    group,
    rank,
    k,
    rows,
    common,
    part,
    routed,
    shared,
    tail,
    dsa_args=None,
    dense_w=None,
):
    """One launch; returns its outputs and workspaces. ``dsa_args``: a DSA
    tail's ``(dsa_ops, dsa_scalars)``; ``dense_w``: a dense layer's MLP
    weights (``routed`` and ``shared`` None)."""
    device = part.device
    res, post, comb, fn, scale, base, norm = common[:7]
    fn2, scale2, base2, norm2, gate_w, bias = common[7:]
    f32 = dict(device=device, dtype=torch.float32)
    outs = dict(
        res_mid=torch.zeros_like(res),
        pre=torch.zeros(rows, 4, **f32),
        post=torch.zeros(rows, 4, **f32),
        comb=torch.zeros(rows, 4, 4, **f32),
        x=torch.zeros(rows, H, dtype=torch.bfloat16, device=device),
        xq=torch.zeros(rows, H // 2, dtype=torch.uint8, device=device),
        xs=torch.zeros(rows, H // 32, dtype=torch.uint8, device=device),
        iq=torch.zeros(rows * PICKS, I // 2, dtype=torch.uint8, device=device),
        is_=torch.zeros(rows * PICKS, I // 32, dtype=torch.uint8, device=device),
        route=torch.zeros(rows * PICKS, H, dtype=torch.bfloat16, device=device),
        res_out=torch.zeros_like(res),
        pre2=torch.zeros(rows, 4, **f32),
        post2=torch.zeros(rows, 4, **f32),
        comb2=torch.zeros(rows, 4, 4, **f32),
        x2=torch.zeros(rows, H, dtype=torch.bfloat16, device=device),
        x8=torch.zeros(rows, H, dtype=torch.float8_e4m3fn, device=device),
        x8s=torch.zeros(rows, H // 128, **f32),
    )
    o = outs
    if dense_w is not None:
        # The entry's codes and the SwiGLU rows.
        o["xq"] = torch.zeros(rows, H, dtype=torch.float8_e4m3fn, device=device)
        o["xs"] = torch.zeros(rows, H // 128, **f32)
        o["act"] = torch.zeros(rows, DENSE_I, dtype=torch.bfloat16, device=device)
        expert_ops = (part,) * 12
        dense_ops = (*dense_w, o["act"])
    else:
        expert_ops = (*routed, *shared, o["iq"], o["is_"], o["route"], queue)
        dense_ops = (part,) * 5
    layer.launch_gluon_glm53_flash_ffn_gfx950(
        plan,
        scratch=scratch,
        step=torch.full((1,), STEP + k, dtype=torch.int32, device=device),
        layer=9,
        bases=group.bases,
        parity=k % 2,
        rank=rank,
        seam_ops=(part.view(torch.int32), res, post, comb, fn, o["res_mid"]),
        entry_ops=(
            o["res_mid"],
            scale,
            base,
            norm,
            o["pre"],
            o["post"],
            o["comb"],
            o["x"],
            o["xq"],
            o["xs"],
        ),
        router_ops=(gate_w, bias),
        expert_ops=expert_ops,
        dense_ops=dense_ops,
        join_ops=(o["res_out"], fn2),
        tail_ops=(
            o["res_out"],
            scale2,
            base2,
            norm2,
            o["pre2"],
            o["post2"],
            o["comb2"],
            o["x2"],
            o["x8"],
            o["x8s"],
        ),
        dsa_ops=(dsa_args or dsa.placeholders(part))[0],
        dsa_scalars=(dsa_args or dsa.placeholders(part))[1],
        trace_buf=None,
        eps=EPS,
    )
    return outs


def _assert_equal(got, want, what):
    if not torch.equal(got, want):
        bad = (got != want).nonzero()
        diff = (got.float() - want.float()).abs()
        raise AssertionError(
            f"{what}: {bad.shape[0]} of {got.numel()} differ, first at "
            f"{bad[:4].tolist()}, max diff {diff.max().item()}"
        )


def _assert_ulps(got, want, ulps, what):
    """BF16 ``got`` within ``ulps`` steps of ``want`` (the norm's sum of
    squares adds in another order than the regular kernel's: the decode
    pre-mapping documents two steps against FP32)."""
    a = got.view(torch.int16).int()
    b = want.view(torch.int16).int()
    # Order-preserving integers of the BF16 bit patterns.
    a = torch.where(a < 0, -32768 - a, a)
    b = torch.where(b < 0, -32768 - b, b)
    steps = (a - b).abs()
    assert steps.max().item() <= ulps, (
        f"{what}: {(steps > ulps).sum().item()} values past {ulps} steps, "
        f"max {steps.max().item()}"
    )


def _check(rank, k, rows, tail, common, parts, outs, scratch, plan, experts):
    res, post, comb, fn, scale, base, norm = common[:7]
    fn2, scale2, base2, norm2, gate_w, bias = common[7:]
    o = outs
    folded = rank_ordered_fold(parts, torch.empty_like(parts[0]))
    want_mid = launch_gluon_mhc_post_gfx950(folded, res, post.unsqueeze(-1), comb)
    _assert_equal(o["res_mid"], want_mid, f"launch {k}: res'")
    want_x, want_post, want_comb = launch_gluon_mhc_pre_decode_gfx950(
        want_mid, fn, scale, base, EPS[0], EPS[1], 20, norm, EPS[2], False
    )
    torch.testing.assert_close(o["post"], want_post.view(rows, 4), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(o["comb"], want_comb, rtol=1e-4, atol=1e-5)
    # The MoE input: the regular norm up to its reduction order (one BF16 step).
    _assert_ulps(o["x"], want_x, 2, f"launch {k}: MoE input")
    x = o["x"]
    # The routing: the regular fused router on the launch's x (whose launch
    # shapes the launch mirrors up to 32 rows).
    if rows <= 32:
        counters = torch.zeros(
            gluon_router_sigmoid_bias_topk_num_counters_gfx950(rows),
            dtype=torch.int32,
            device=x.device,
        )
        tw, ids = launch_gluon_router_sigmoid_bias_topk_gfx950(
            x,
            gate_w,
            bias,
            8,
            routed_scaling_factor=2.5,
            normalize_topk_weights=True,
            counters=counters,
            prepared=None,
        )
        _assert_equal(o["ids"], ids, f"launch {k}: expert ids")
        _assert_equal(o["weights"], tw, f"launch {k}: route weights")
    # Every rank's MoE partial: the regular A4W4 MoE (with the shared expert)
    # on the launch's x and routes, bit for bit.
    moe = []
    for r in range(WORLD):
        routed, shared = experts[r]
        want = launch_gluon_mxfp4_a4w4_moe_apply_gfx950(
            x,
            *routed,
            o["weights"],
            o["ids"],
            True,
            swiglu_limit=10.0,
            shared=shared,
            prepared=None,
        )
        moe.append(want)
        if rows <= seam.PAIR_ROWS:
            got = torch.stack(
                [_ffn_partial(scratch, plan, k % 2, row, r) for row in range(rows)]
            )
            _assert_equal(got, want, f"launch {k}: rank {r}'s MoE partial")
    m = rank_ordered_fold(torch.stack(moe), torch.empty_like(x))
    want_out = launch_gluon_mhc_post_gfx950(
        m, o["res_mid"], o["post"].unsqueeze(-1), o["comb"]
    )
    _assert_equal(o["res_out"], want_out, f"launch {k}: res''")
    if tail:
        want_x2, want_post2, want_comb2, codes, scales = (
            launch_gluon_mhc_pre_decode_gfx950(
                o["res_out"],
                fn2,
                scale2,
                base2,
                EPS[0],
                EPS[1],
                20,
                norm2,
                EPS[3],
                True,
            )
        )
        torch.testing.assert_close(
            o["post2"], want_post2.view(rows, 4), rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(o["comb2"], want_comb2, rtol=1e-4, atol=1e-5)
        _assert_ulps(o["x2"], want_x2, 2, f"launch {k}: next attention input")
        # The group-128 codes and scales: the regular pre-mapping's wherever
        # the group's input is the regular input (the norm's order moves a
        # rare value one step).
        same = (o["x2"] == want_x2).view(rows, H // 128, 128).all(-1)
        assert same.float().mean() > 0.9, f"launch {k}: {same.float().mean()}"
        _assert_equal(o["x8s"][same], scales[same], f"launch {k}: FP8 scales")
        _assert_equal(
            o["x8"].view(torch.uint8).view(rows, H // 128, 128)[same],
            codes.view(torch.uint8).view(rows, H // 128, 128)[same],
            f"launch {k}: FP8 codes",
        )


def _worker(rank, port, rows, tail, same):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=900),
    )
    try:
        device = torch.device(f"cuda:{rank}")
        experts = [_experts(r, device) for r in range(WORLD)]
        ctx = get_or_create_context(heap_size=1 << 30)
        group = IrisGroup(ctx, dist.group.WORLD, rank, device)
        plan = layer.ffn_plan(FLASH_TP4, rows, tail, None, None)
        one = layer.ffn_plan(FLASH_TP4, 1, tail, None, None)
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        # The expert tasks' ticket counter: every launch leaves it at 0.
        queue = torch.zeros(1, dtype=torch.int32, device=device)
        group.finish_prepare()
        launches = 0
        for k in range(2):
            common = _common(rows, k, device, same)
            part = _partial(rows, k, rank, device, same)
            dist.barrier()
            if k == 1:
                # A launch with new inputs compiles nothing.
                with assert_no_triton_compile(layer.gluon_glm53_flash_ffn_gfx950):
                    outs = _launch(
                        plan,
                        scratch,
                        queue,
                        group,
                        rank,
                        launches,
                        rows,
                        common,
                        part,
                        *experts[rank],
                        tail,
                    )
            else:
                outs = _launch(
                    plan,
                    scratch,
                    queue,
                    group,
                    rank,
                    launches,
                    rows,
                    common,
                    part,
                    *experts[rank],
                    tail,
                )
            torch.cuda.synchronize()
            # The CTA that drew the last ticket reset the counter.
            assert int(queue.item()) == 0, f"launch {k} left the ticket counter set"
            _assert_mpz_clean(scratch, plan, f"launch {k}")
            _read_routes(outs, scratch, plan, rows)
            parts = torch.stack(
                [_partial(rows, k, r, device, same) for r in range(WORLD)]
            )
            _check(
                rank, launches, rows, tail, common, parts, outs, scratch, plan, experts
            )
            launches += 1
            dist.barrier()
        # Every row equals a one-row launch of it, bit for bit.
        if rows > 1:
            k = 0
            common = _common(rows, k, device, same)
            part = _partial(rows, k, rank, device, same)
            dist.barrier()
            full = _launch(
                plan,
                scratch,
                queue,
                group,
                rank,
                launches,
                rows,
                common,
                part,
                *experts[rank],
                tail,
            )
            launches += 1
            torch.cuda.synchronize()
            _assert_mpz_clean(scratch, plan, f"launch {launches - 1}")
            _read_routes(full, scratch, plan, rows)
            for row in (0, rows - 1):
                sub = (
                    tuple(
                        t[row : row + 1].contiguous() if t.shape[0] == rows else t
                        for t in common[:3]
                    )
                    + common[3:]
                )
                dist.barrier()
                single = _launch(
                    one,
                    scratch,
                    queue,
                    group,
                    rank,
                    launches,
                    1,
                    sub,
                    part[row : row + 1].contiguous(),
                    *experts[rank],
                    tail,
                )
                launches += 1
                torch.cuda.synchronize()
                _assert_mpz_clean(scratch, one, f"launch {launches - 1}")
                _read_routes(single, scratch, one, 1)
                keys = [
                    "res_mid",
                    "pre",
                    "post",
                    "comb",
                    "x",
                    "ids",
                    "weights",
                    "res_out",
                ]
                keys += ["post2", "comb2", "x2", "x8", "x8s"] if tail else []
                for key in keys:
                    got = single[key][0]
                    want = full[key][row]
                    if key == "x8":
                        got, want = got.view(torch.uint8), want.view(torch.uint8)
                    _assert_equal(got, want, f"row {row} of {rows}: {key}")
                for slot in range(PICKS):
                    _assert_equal(
                        single["route"][slot],
                        full["route"][row * PICKS + slot],
                        f"row {row} of {rows}: route {slot}",
                    )
        dist.barrier()
    finally:
        dist.destroy_process_group()


# (rows, tail, same): with same every row is row 0, so every row routes the
# same 8 experts: at 12 rows each fills 12 places of one unit, at 24 and 48
# rows its picks take two and three units (past 32 rows the rows' second
# row-mask word).
CASES = [
    (1, False, False),
    (6, True, False),
    (12, True, False),
    (24, False, False),
    (30, True, False),
    (48, True, False),
    (12, True, True),
    (24, True, True),
    (48, False, True),
]


@pytest.mark.parametrize("rows,tail,same", CASES)
def test_glm53_flash_ffn_launch(rows, tail, same):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} GPUs")
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(port, rows, tail, same), nprocs=WORLD, join=True)


def test_glm53_flash_ffn_plans():
    """Every served row count builds its plans (the deadlock rule holds), and
    the plans, with or without a DSA tail, lay the mailbox out alike, so
    consecutive launches of any row counts share the peer regions'
    copies."""
    pairs = (
        {
            layer.ffn_plan(FLASH_TP4, rows, tail, None, None).row_pairs
            for rows in range(1, layer.MAX_ROWS + 1)
            for tail in (False, True)
        }
        | {
            layer.ffn_plan(
                FLASH_TP4,
                rows,
                True,
                dsa.DsaDims(**{**DSA.__dict__, "tokens": t}),
                None,
            ).row_pairs
            for rows, t in (
                (6, 6),
                (12, 6),
                (12, 4),
                *((r, 1) for r in range(2, dsa.MAX_ROWS + 1)),
            )
        }
        | {
            _dense_plan(rows, tail, None).row_pairs
            for rows in range(1, dense.MAX_ROWS + 1)
            for tail in (False, True)
        }
        | {_dense_plan(rows, True, DSA).row_pairs for rows in (6, 12)}
    )
    assert len(pairs) == 1
    # The FFN partials' zero-sentinel words sit at one offset in every plan,
    # a MoE layer's or a dense layer's, with or without a (DSA) tail.
    assert (
        len(
            {
                layer.ffn_plan(FLASH_TP4, rows, tail, None, None).offset("mpz")
                for rows in range(1, layer.MAX_ROWS + 1)
                for tail in (False, True)
            }
            | {
                _dense_plan(rows, tail, None).offset("mpz")
                for rows in range(1, dense.MAX_ROWS + 1)
                for tail in (False, True)
            }
            | {_dense_plan(rows, True, DSA).offset("mpz") for rows in (6, 12)}
            | {
                layer.ffn_plan(FLASH_TP4, rows, True, DSA, None).offset("mpz")
                for rows in (6, 12)
            }
        )
        == 1
    )
    # A DSA tail of one row (one plain-decode request) does not reproduce the
    # regular indexer query, whose GEMV runs another tile on one row.
    with pytest.raises(ValueError, match="decode GEMV runs the indexer query"):
        layer.ffn_plan(
            FLASH_TP4, 1, True, dsa.DsaDims(**{**DSA.__dict__, "tokens": 1}), None
        )
    big = layer.ffn_plan(FLASH_TP4, layer.MAX_ROWS, True, None, None)
    # The kernel's mailbox byte offsets are 32-bit: the largest plan fits.
    assert big.scratch_pairs * 8 < 1 << 31
    for region in seam.PEERS:
        assert big.is_peer(region)
    with pytest.raises(ValueError):
        layer.ffn_plan(FLASH_TP4, layer.MAX_ROWS + 1, True, None, None)
    # A dense plan runs its MLP between the entry and the join.
    plan = _dense_plan(6, True, DSA)
    assert [s.name for s in plan.stages] == [
        "aput",
        "seam",
        "ent",
        "dup",
        "ddn",
        "join",
        "ent2",
        *dsa.STAGES,
    ]
    with pytest.raises(ValueError):
        dense.dense_dims(H, DENSE_I, dense.MAX_ROWS + 1, FP8_ROWS)


# A DSA tail: the next layer's DSA attention front at the TP4 rank shapes.
DSA = dsa.DsaDims(heads=16, q_lora=1536, kv_lora=512, nope=256, tokens=6, page=64)
DSA_PAGES = 64


def _fp8_block_weight(n, k, g):
    """An E4M3 ``[n, k]`` weight and FP32 128x128 block scales."""
    w = (torch.randn(n, k, generator=g) * 64).clamp(-448, 448)
    s = torch.rand(-(-n // 128), k // 128, generator=g) / 4096 + 1 / 8192
    return w.to(torch.float8_e4m3fn), s


def _dsa_weights(device):
    """The front's weights: ``(the first six DsaOps fields, the indexer's
    and absorption's seven)``."""
    g = torch.Generator().manual_seed(950)
    w_qkv, s_qkv = _fp8_block_weight(DSA.qkv_width, H, g)
    w_qb, s_qb = _fp8_block_weight(DSA.q_width, DSA.q_lora, g)
    w = (
        w_qkv,
        s_qkv,
        (1 + torch.randn(DSA.q_lora, generator=g) / 8).bfloat16(),
        (1 + torch.randn(DSA.kv_lora, generator=g) / 8).bfloat16(),
        w_qb,
        s_qb,
    )
    d, ih = DSA.index_dim, DSA.index_heads
    w2 = (
        (torch.randn(d + ih, H, generator=g) / 64).bfloat16(),  # wk | weights_proj
        (torch.randn(d, H, generator=g) / 64).bfloat16(),  # the pool gate
        (torch.randn(ih * d, DSA.q_lora, generator=g) / 40).bfloat16(),  # wq_b
        1 + torch.randn(d, generator=g) / 8,  # k_norm weight
        torch.randn(d, generator=g) / 8,  # k_norm bias
        torch.randn(DSA.kpool, d, generator=g) / 4,  # ape
        (torch.randn(DSA.heads, DSA.kv_lora, DSA.nope, generator=g) / 16).bfloat16(),
    )
    return tuple(t.to(device) for t in w), tuple(t.to(device) for t in w2)


def _kpool_state(requests, tokens, dd, device, seed, extra):
    """A layer's KPool state before a verify (the same for the same
    ``seed``): random tails, empty index pages (one uint8 page buffer, its
    values then its scales, viewed as serving views it), lengths whose
    verify windows complete pools at different offsets, valid slots and
    pages; ``extra`` more slots, table columns and pages (another geometry:
    the cache strides and bounds must not specialize the launch)."""
    g = torch.Generator().manual_seed(seed)
    slots = requests + 2 + extra
    cols = 16 + extra  # pools of a 1K-token request: its index pages
    pages = cols * requests + 2 + extra
    lens = torch.tensor(
        [600 + 7 * q + tokens for q in range(requests)], dtype=torch.int32
    )
    # A ring longer than the verify needs (serving's holds 4 + its draft
    # tokens), more so in the other geometry.
    tail = dd.min_tail + 1 + extra
    table = torch.zeros(requests, cols, dtype=torch.int32)
    perm = torch.randperm(pages - 1, generator=g) + 1
    table.view(-1)[: perm.numel()] = perm[: requests * cols].to(torch.int32)
    rows, d = dd.index_rows, dd.index_dim
    stride = rows * (d + 4)
    plane = torch.zeros(pages, stride, dtype=torch.uint8, device=device)
    st = dict(
        tail_k=(torch.randn(slots, tail, d, generator=g)).bfloat16(),
        tail_g=(torch.randn(slots, tail, d, generator=g)).bfloat16(),
        seq_lens=lens,
        slots=torch.arange(1, requests + 1, dtype=torch.int64),
        table=table,
    )
    st = {k: v.to(device) for k, v in st.items()}
    # The plane's views (``index_k_block_views``).
    st["index_k"] = torch.as_strided(plane, (pages, rows, d), (stride, d, 1)).view(
        torch.float8_e4m3fn
    )
    st["index_s"] = torch.as_strided(
        plane, (pages, rows, 4), (stride, 4, 1), plane.storage_offset() + rows * d
    ).view(torch.float32)
    return st


def _fp8_mm(codes, scales, w, s):
    out = launch_gluon_mm_fp8_blockscale_decode_gfx950(
        codes,
        w,
        scales,
        s,
        torch.bfloat16,
        alpha=None,
        counters=torch.zeros(1, dtype=torch.int32, device=codes.device),
        out=None,
    )
    return out


def _dsa_reference(x, codes, scales, weights, eps):
    """The regular path on ent2's rows: the FP8 decode GEMM of the fused
    projection (from the codes, and from the BF16 rows at <= 8 rows), the
    fused q/kv norms with the q latent's codes, and q_b."""
    w_qkv, s_qkv, w_qn, w_kvn, w_qb, s_qb = weights
    rows = x.shape[0]
    qkv = _fp8_mm(codes, scales, w_qkv, s_qkv)
    if rows <= 8:
        _assert_equal(_fp8_mm(x, None, w_qkv, s_qkv), qkv, "the GEMM's quantizer")
    q_a, kv_a = qkv.split([DSA.q_lora, DSA.kv_lora], dim=-1)
    qn = torch.empty_like(q_a)
    latent = kv_a.clone()
    qn_codes = torch.empty(rows, DSA.q_lora, dtype=torch.float8_e4m3fn, device=x.device)
    qn_scales = torch.empty(
        rows, DSA.q_lora // 128, dtype=torch.float32, device=x.device
    )
    rmsnorm_fused_parallel(
        q_a, w_qn, qn, kv_a, w_kvn, latent, eps, group_fp8_out1=(qn_codes, qn_scales)
    )
    return dict(qkv=qkv, qn=qn, latent=latent, qn_codes=qn_codes, qn_scales=qn_scales)


def _dsa_index_reference(work, weights2, st, rows, tokens, x):
    """The regular indexer and absorption on the tail's own inputs: the
    hipBLASLt projections (torch), the decode GEMV of the indexer query and
    its Hadamard transform, k_norm and the KPool append, and the absorbed
    query (a torch batched GEMM, cast to E4M3)."""
    w_ik, w_ig, w_iq, ln_w, ln_b, ape, w_kc = weights2
    d, ih = DSA.index_dim, DSA.index_heads
    ikg = torch.cat([x @ w_ik.T, x @ w_ig.T], dim=-1)
    query = launch_gluon_gemv_a16w16_gfx950(work["qn"], w_iq, x.new_empty(rows, ih * d))
    iq = launch_gluon_hadamard_transform_128_gfx950(
        query.view(rows, ih, d), scale=d**-0.5
    )
    requests = rows // tokens
    key = work["ikg"][:, :d]
    gate = work["ikg"][:, d + ih :]
    normed = torch.nn.functional.layer_norm(key.float(), (d,), ln_w, ln_b, 1e-6)
    kpool_decode_append(
        normed.bfloat16().view(requests, tokens, d).contiguous(),
        gate.reshape(requests, tokens, d).contiguous(),
        st["tail_k"],
        st["tail_g"],
        st["seq_lens"],
        st["slots"].to(torch.int32),
        st["table"],
        st["index_k"],
        st["index_s"],
        ape,
    )
    q_nope = work["q"].view(rows, DSA.heads, DSA.nope).transpose(0, 1)
    absorbed = torch.bmm(q_nope, w_kc.transpose(1, 2)).transpose(0, 1)
    return dict(ikg=ikg, iq=iq, qf8=absorbed.to(torch.float8_e4m3fn))


def _assert_fp8_close(got, want, what):
    """E4M3 codes within one step of each other."""
    a, b = got.float(), want.float()
    ok = (a - b).abs().le(torch.maximum(a.abs(), b.abs()) / 8 + 2**-9)
    assert ok.all(), f"{what}: {(~ok).sum().item()} of {ok.numel()} codes differ"


def _dsa_worker(rank, port, rows, tokens):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=900),
    )
    try:
        device = torch.device(f"cuda:{rank}")
        experts = [_experts(r, device) for r in range(WORLD)]
        ctx = get_or_create_context(heap_size=1 << 30)
        group = IrisGroup(ctx, dist.group.WORLD, rank, device)
        dd = dsa.DsaDims(**{**DSA.__dict__, "tokens": tokens})
        plan = layer.ffn_plan(FLASH_TP4, rows, True, dd, None)
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        queue = torch.zeros(1, dtype=torch.int32, device=device)
        group.finish_prepare()
        weights, weights2 = _dsa_weights(device)
        bf16 = dict(dtype=torch.bfloat16, device=device)
        requests = rows // tokens
        for k in range(2):
            g = torch.Generator().manual_seed(80 + k)
            locs = torch.randperm(DSA_PAGES * DSA.page, generator=g)[:rows].to(device)
            cache = torch.zeros(
                DSA_PAGES + k,
                DSA.page,
                1,
                DSA.kv_lora,
                dtype=torch.float8_e4m3fn,
                device=device,
            )
            work = dict(
                qkv=torch.zeros(rows, DSA.qkv_width, **bf16),
                qn=torch.zeros(rows, DSA.q_lora, **bf16),
                qn_codes=torch.zeros(
                    rows, DSA.q_lora, dtype=torch.float8_e4m3fn, device=device
                ),
                qn_scales=torch.zeros(
                    rows, DSA.q_lora // 128, dtype=torch.float32, device=device
                ),
                q=torch.zeros(rows, DSA.q_width, **bf16),
                ss=torch.zeros(
                    rows, DSA.qkv_width // 32, dtype=torch.float32, device=device
                ),
                iqr=torch.zeros(rows, DSA.index_heads * DSA.index_dim, **bf16),
            )
            work2 = dict(
                ikg=torch.zeros(rows, dd.ik_width, **bf16),
                iq=torch.zeros(rows, dd.index_heads, dd.index_dim, **bf16),
                qf8=torch.zeros(
                    rows, dd.heads, dd.kv_lora, dtype=torch.float8_e4m3fn, device=device
                ),
            )
            mine = _kpool_state(requests, tokens, dd, device, 60 + k, k)
            regular = _kpool_state(requests, tokens, dd, device, 60 + k, k)
            dsa_args = (
                weights
                + tuple(work.values())
                + (cache, locs)
                + weights2
                + tuple(work2.values())
                + tuple(mine.values()),
                dsa.cache_scalars(
                    cache,
                    mine["tail_k"],
                    mine["table"],
                    mine["index_k"],
                    mine["index_s"],
                ),
            )
            common = _common(rows, k, device, False)
            part = _partial(rows, k, rank, device, False)
            dist.barrier()
            run = lambda: _launch(  # noqa: E731
                plan,
                scratch,
                queue,
                group,
                rank,
                k,
                rows,
                common,
                part,
                *experts[rank],
                True,
                dsa_args,
            )
            if k == 1:
                with assert_no_triton_compile(layer.gluon_glm53_flash_ffn_gfx950):
                    outs = run()
            else:
                outs = run()
            torch.cuda.synchronize()
            _assert_mpz_clean(scratch, plan, f"launch {k}")
            want = _dsa_reference(outs["x2"], outs["x8"], outs["x8s"], weights, EPS[4])
            _assert_equal(work["qkv"], want["qkv"], f"launch {k}: DSA qkv")
            # The norms' sums of squares add in another order.
            _assert_ulps(work["qn"], want["qn"], 1, f"launch {k}: DSA q latent")
            # q_b of the tail's own codes equals the regular GEMM's.
            _assert_equal(
                work["q"],
                _fp8_mm(work["qn_codes"], work["qn_scales"], weights[4], weights[5]),
                f"launch {k}: DSA q",
            )
            # The kv latent in the cache: within one E4M3 step of the
            # regular latent's (its BF16 within one step).
            got = cache.view(-1, DSA.kv_lora)[locs].float()
            ref = want["latent"].to(torch.float8_e4m3fn).float()
            assert (
                (got - ref).abs().le(ref.abs() / 8 + 1e-6).all()
            ), f"launch {k}: DSA latent cache"
            work.update(work2)
            ref2 = _dsa_index_reference(
                work, weights2, regular, rows, tokens, outs["x2"]
            )
            # hipBLASLt sums in another order: within a BF16 step.
            _assert_ulps(work["ikg"], ref2["ikg"], 1, f"launch {k}: DSA ikg")
            _assert_equal(work["iq"], ref2["iq"], f"launch {k}: DSA index query")
            _assert_fp8_close(work["qf8"], ref2["qf8"], f"launch {k}: DSA query")
            # The KPool: the ring's gates as given, its keys within a BF16
            # step (the LayerNorm's sums), the pools' codes within an E4M3
            # step and their scales within 1%.
            _assert_equal(mine["tail_g"], regular["tail_g"], f"launch {k}: ring gates")
            _assert_ulps(mine["tail_k"], regular["tail_k"], 1, f"launch {k}: ring keys")
            _assert_fp8_close(mine["index_k"], regular["index_k"], f"launch {k}: pools")
            torch.testing.assert_close(
                mine["index_s"], regular["index_s"], rtol=1e-2, atol=0
            )
            assert regular["index_s"].count_nonzero() > 0
            dist.barrier()
    finally:
        dist.destroy_process_group()


# (rows, tokens): one and two MTP-5 verifies, three MTP-3 verifies, and two
# and twelve plain-decode requests.
DSA_CASES = [(6, 6), (12, 6), (12, 4), (2, 1), (12, 1)]


@pytest.mark.parametrize("rows,tokens", DSA_CASES)
def test_glm53_flash_ffn_dsa_tail(rows, tokens):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} GPUs")
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    mp.spawn(_dsa_worker, args=(port, rows, tokens), nprocs=WORLD, join=True)


def _dense_plan(rows, tail, dd):
    """A dense layer's plan at ``rows`` rows (``dd``: a DSA tail's dims)."""
    return layer.ffn_plan(
        FLASH_TP4,
        rows,
        tail,
        dd,
        dense.dense_dims(H, DENSE_I, rows, FP8_ROWS),
    )


def _dense_weights(rank, device):
    """Rank ``rank``'s dense MLP shard: ``gate_up_proj`` (gate rows, then
    up rows) and ``down_proj``, E4M3 with FP32 128x128 block scales. The
    gate/up scales put a few outputs past the SwiGLU limit."""
    g = torch.Generator().manual_seed(700 + rank)
    w13, s13 = _fp8_block_weight(2 * DENSE_I, H, g)
    w2, s2 = _fp8_block_weight(H, DENSE_I, g)
    return tuple(t.to(device) for t in (w13, 8 * s13, w2, s2))


def _regular_linear(x, fp8, w, s):
    """A block-FP8 linear as the regular path's ``Fp8LinearMethod`` runs it:
    on the producer's codes ``fp8`` when given; else on the BF16 rows ``x``,
    which the GEMM quantizes itself where it prefers to (``online``), else
    the token-group quantizer first."""
    kw = dict(B_scales=s, out_dtype=torch.bfloat16, block_size=[128, 128])
    if fp8 is None:
        if mm_activation_scale_layout(x, w, **kw) == "online":
            return mm(x, w, quant="mxfp8", **kw)
        fp8 = quantize_fp8(
            x, granularity="token_group", group_size=128, scale_encoding="float32"
        )
    return mm(fp8[0], w, A_scales=fp8[1], quant="mxfp8", **kw)


def _dense_reference(x, fp8, rows, weights):
    """The regular dense MLP on the entry's rows ``x``: the gate/up GEMM, the
    clamped SwiGLU and the down GEMM, from 8 rows on the producers' codes:
    ``fp8`` (the pre-mapping's form, which the caller checks) and the fused
    SwiGLU quantizer's. Returns the gate/up rows, the SwiGLU rows and this
    rank's partial."""
    w13, s13, w2, s2 = weights
    producer = rows in FP8_ROWS
    gate_up = _regular_linear(x, fp8 if producer else None, w13, s13)
    act = silu_and_mul(gate_up, limit=10.0)
    if producer:
        out = _regular_linear(
            None, silu_and_mul_quantize_fp8_group128(gate_up, 10.0), w2, s2
        )
    else:
        out = _regular_linear(act, None, w2, s2)
    return gate_up, act, out


def _dense_worker(rank, port, rows, tail, with_dsa):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=900),
    )
    try:
        device = torch.device(f"cuda:{rank}")
        mlps = [_dense_weights(r, device) for r in range(WORLD)]
        ctx = get_or_create_context(heap_size=1 << 30)
        group = IrisGroup(ctx, dist.group.WORLD, rank, device)
        dd = dsa.DsaDims(**{**DSA.__dict__, "tokens": rows}) if with_dsa else None
        plan = _dense_plan(rows, tail, dd)
        one = _dense_plan(1, tail, None)
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        queue = torch.zeros(1, dtype=torch.int32, device=device)
        group.finish_prepare()
        weights, weights2 = _dsa_weights(device)
        bf16 = dict(dtype=torch.bfloat16, device=device)
        launches = 0
        for k in range(2):
            common = _common(rows, k, device, False)
            part = _partial(rows, k, rank, device, False)
            dsa_args = None
            if with_dsa:
                f8 = dict(dtype=torch.float8_e4m3fn, device=device)
                f32 = dict(dtype=torch.float32, device=device)
                cache = torch.zeros(DSA_PAGES, DSA.page, 1, DSA.kv_lora, **f8)
                g = torch.Generator().manual_seed(90 + k)
                locs = torch.randperm(DSA_PAGES * DSA.page, generator=g)[:rows].to(
                    device
                )
                work = dict(
                    qkv=torch.zeros(rows, DSA.qkv_width, **bf16),
                    qn=torch.zeros(rows, DSA.q_lora, **bf16),
                    qn_codes=torch.zeros(rows, DSA.q_lora, **f8),
                    qn_scales=torch.zeros(rows, DSA.q_lora // 128, **f32),
                    q=torch.zeros(rows, DSA.q_width, **bf16),
                    ss=torch.zeros(rows, DSA.qkv_width // 32, **f32),
                    iqr=torch.zeros(rows, DSA.index_heads * DSA.index_dim, **bf16),
                    ikg=torch.zeros(rows, dd.ik_width, **bf16),
                    iq=torch.zeros(rows, dd.index_heads, dd.index_dim, **bf16),
                    qf8=torch.zeros(rows, dd.heads, dd.kv_lora, **f8),
                )
                st = _kpool_state(1, rows, dd, device, 60 + k, 0)
                names = ("qkv", "qn", "qn_codes", "qn_scales", "q", "ss", "iqr")
                dsa_args = (
                    weights
                    + tuple(work[n] for n in names)
                    + (cache, locs)
                    + weights2
                    + (work["ikg"], work["iq"], work["qf8"])
                    + tuple(st.values()),
                    dsa.cache_scalars(
                        cache, st["tail_k"], st["table"], st["index_k"], st["index_s"]
                    ),
                )
            dist.barrier()
            run = lambda: _launch(  # noqa: E731
                plan,
                scratch,
                queue,
                group,
                rank,
                launches,
                rows,
                common,
                part,
                None,
                None,
                tail,
                dsa_args,
                mlps[rank],
            )
            if k == 1:
                # A launch with new inputs compiles nothing.
                with assert_no_triton_compile(layer.gluon_glm53_flash_ffn_gfx950):
                    outs = run()
            else:
                outs = run()
            launches += 1
            torch.cuda.synchronize()
            _assert_mpz_clean(scratch, plan, f"dense launch {k}")
            parts = torch.stack(
                [_partial(rows, k, r, device, False) for r in range(WORLD)]
            )
            _check_dense(rank, k, rows, tail, common, parts, outs, scratch, plan, mlps)
            if with_dsa:
                # The front's projections of the tail's codes, bit for bit.
                want = _dsa_reference(
                    outs["x2"], outs["x8"], outs["x8s"], weights, EPS[4]
                )
                _assert_equal(work["qkv"], want["qkv"], f"launch {k}: DSA qkv")
                _assert_equal(
                    work["q"],
                    _fp8_mm(
                        work["qn_codes"], work["qn_scales"], weights[4], weights[5]
                    ),
                    f"launch {k}: DSA q",
                )
            dist.barrier()
        # Every row's seam and entry equal a one-row launch's, bit for bit
        # (the MLP's tiles follow the rows, as the regular GEMM's do).
        if rows > 1 and not with_dsa:
            common = _common(rows, 0, device, False)
            part = _partial(rows, 0, rank, device, False)
            dist.barrier()
            full = _launch(
                plan,
                scratch,
                queue,
                group,
                rank,
                launches,
                rows,
                common,
                part,
                None,
                None,
                tail,
                None,
                mlps[rank],
            )
            launches += 1
            torch.cuda.synchronize()
            _assert_mpz_clean(scratch, plan, f"dense launch {launches - 1}")
            for row in (0, rows - 1):
                sub = (
                    tuple(
                        t[row : row + 1].contiguous() if t.shape[0] == rows else t
                        for t in common[:3]
                    )
                    + common[3:]
                )
                dist.barrier()
                single = _launch(
                    one,
                    scratch,
                    queue,
                    group,
                    rank,
                    launches,
                    1,
                    sub,
                    part[row : row + 1].contiguous(),
                    None,
                    None,
                    tail,
                    None,
                    mlps[rank],
                )
                launches += 1
                torch.cuda.synchronize()
                _assert_mpz_clean(scratch, one, f"dense launch {launches - 1}")
                for key in ("res_mid", "post", "comb", "x", "xs"):
                    _assert_equal(
                        single[key][0], full[key][row], f"row {row} of {rows}: {key}"
                    )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _check_dense(rank, k, rows, tail, common, parts, outs, scratch, plan, mlps):
    """A dense layer's launch against the regular kernels: the seam and the
    entry as a MoE layer's, the entry's codes, the SwiGLU rows and every
    rank's partial bit for bit on the launch's input, the fold and the
    post, and the tail."""
    res, post, comb, fn, scale, base, norm = common[:7]
    fn2, scale2, base2, norm2 = common[7:11]
    o = outs
    folded = rank_ordered_fold(parts, torch.empty_like(parts[0]))
    want_mid = launch_gluon_mhc_post_gfx950(folded, res, post.unsqueeze(-1), comb)
    _assert_equal(o["res_mid"], want_mid, f"launch {k}: res'")
    want_x, want_post, want_comb, codes, scales = launch_gluon_mhc_pre_decode_gfx950(
        want_mid, fn, scale, base, EPS[0], EPS[1], 20, norm, EPS[2], True
    )
    torch.testing.assert_close(o["post"], want_post.view(rows, 4), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(o["comb"], want_comb, rtol=1e-4, atol=1e-5)
    _assert_ulps(o["x"], want_x, 2, f"launch {k}: MLP input")
    # The input's codes: the FP8 pre-mapping's wherever the group's input is
    # the regular input (the norm's order moves a rare value one step).
    same = (o["x"] == want_x).view(rows, H // 128, 128).all(-1)
    assert same.float().mean() > 0.9, f"launch {k}: {same.float().mean()}"
    _assert_equal(o["xs"][same], scales[same], f"launch {k}: input scales")
    _assert_equal(
        o["xq"].view(torch.uint8).view(rows, H // 128, 128)[same],
        codes.view(torch.uint8).view(rows, H // 128, 128)[same],
        f"launch {k}: input codes",
    )
    x = o["x"]
    partials = []
    for r in range(WORLD):
        gate_up, act, want = _dense_reference(x, (o["xq"], o["xs"]), rows, mlps[r])
        if r == rank:
            _assert_equal(o["act"], act, f"launch {k}: SwiGLU rows")
            assert gate_up.abs().max() > 10, "the gate/up rows stay below the limit"
        partials.append(want)
        if rows <= seam.PAIR_ROWS:
            got = torch.stack(
                [_ffn_partial(scratch, plan, k % 2, row, r) for row in range(rows)]
            )
            _assert_equal(got, want, f"launch {k}: rank {r}'s MLP partial")
    m = rank_ordered_fold(torch.stack(partials), torch.empty_like(x))
    want_out = launch_gluon_mhc_post_gfx950(
        m, o["res_mid"], o["post"].unsqueeze(-1), o["comb"]
    )
    _assert_equal(o["res_out"], want_out, f"launch {k}: res''")
    if tail:
        want_x2, want_post2, want_comb2 = launch_gluon_mhc_pre_decode_gfx950(
            o["res_out"], fn2, scale2, base2, EPS[0], EPS[1], 20, norm2, EPS[3], False
        )
        torch.testing.assert_close(
            o["post2"], want_post2.view(rows, 4), rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(o["comb2"], want_comb2, rtol=1e-4, atol=1e-5)
        _assert_ulps(o["x2"], want_x2, 2, f"launch {k}: next attention input")


# (rows, tail, DSA tail): the served rows of MTP-5 steps (6, 12), one row,
# the GEMMs' other tiles (4, 8), and layer 2's launch with layer 3's front.
DENSE_CASES = [
    (1, False, False),
    (4, True, False),
    (6, True, False),
    (8, True, False),
    (12, True, False),
    (6, True, True),
    (12, True, True),
]


@pytest.mark.parametrize("rows,tail,with_dsa", DENSE_CASES)
def test_glm53_flash_dense_ffn_launch(rows, tail, with_dsa):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} GPUs")
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    mp.spawn(_dense_worker, args=(port, rows, tail, with_dsa), nprocs=WORLD, join=True)
