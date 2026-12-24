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

"""Muse Spark combine, post-expert projection and boundary across 8 ranks."""

from __future__ import annotations

import math
from datetime import timedelta

import muse_spark_reference as ref
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import file_rendezvous, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

import muse_spark_standins as standins  # noqa: E402
from monokernel_testing import fill, fill_zs, payloads, zs_words  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import (  # noqa: E402
    attn_tail,
    layer,
    moe_experts,
    moe_tail,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    Plan,
    launch_tag,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import (  # noqa: E402
    bf16_tiles,
)

WORLD, HIDDEN, POOLED, TOP_K, OWNED, OWNED_POOL = 8, 8192, 4096, 8, 1024, 512
ALL = tuple(range(WORLD))
# The regions of a row: the external inputs, then the MoE tail's own.
_REGIONS = (
    ("route", 2 * TOP_K),
    ("hp", OWNED),
    ("rr", WORLD * TOP_K * OWNED_POOL // 2),
) + moe_tail.regions()
# The fixed regions (moe_tail.fixed) sit past the rows of the widest launch. A
# row holds two copies of each peer region, so the row's pairs come from a
# plan with _plan's peers.
_FIXED_BASE = (
    int(moe_tail.FFZ_ROWS)
    * Plan(
        grid=256,
        stages=(),
        regions=_REGIONS,
        rows=1,
        chain=1,
        world=WORLD,
        peers=("rr",) + moe_tail.PEERS,
    ).row_pairs
)


@gluon.jit
def moe_tail_kernel(
    scratch,
    step,
    bases,
    pen_gain,
    w_post,
    post_gain,
    alpha,
    beta,
    in_gain,
    h_next,
    a_out,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    OUT: gl.constexpr,
):
    # Without OUT the out tasks do not run: comb2's words stay (_worker).
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, 8)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    task, active = schedule.stage_task(PLAN, "comb1")
    if active:
        # About 30 us late: an out task that does not wait for comb1 reads the
        # sums that an earlier launch left (_leave_old_sums).
        for _ in range(8):
            gl.inline_asm("s_sleep 127")
        moe_tail.comb_stages(mb, task, pen_gain, RANK)
    task, active = schedule.stage_task(PLAN, "unpool")
    if active:
        moe_tail.unpool_stages(mb, task, w_post, post_gain, alpha, beta, RANK)
    task, active = schedule.stage_task(PLAN, "out")
    if OUT and active:
        # No draft tap (TAP false): the tap arguments are unused. The owned
        # residual columns (WHOLE_ROWS false); the layer test covers whole rows.
        # 16 out tasks a row and no anx publish: a launch without qnext (the
        # layer test covers qnext's 8 a row).
        moe_tail.out_stage(
            mb,
            task,
            post_gain,
            beta,
            in_gain,
            a_out,
            h_next,
            h_next,
            0,
            0,
            RANK,
            False,
            False,
            16,
            False,
            "out",
        )


def _inputs(launch: int, rows: int, present):
    """The route partials, route weights and ``h'`` of each row (leading
    dimension ``rows``), then the layer's weights. Outside ``present`` the
    model is zero-shard: those ranks' route partials, the pooled and hidden
    columns they own (partials, h', post-projection rows) are zero, so they
    put exactly zero."""
    g = torch.Generator().manual_seed(300 + launch)
    parts = (torch.randn(rows, WORLD, TOP_K, POOLED, generator=g) * 4).to(
        torch.bfloat16
    )
    w = torch.rand(rows, TOP_K, generator=g) + 0.1
    w = w / w.sum(-1, keepdim=True)
    hp = torch.randn(rows, HIDDEN, generator=g) * 2
    pen = (1.0 + 0.1 * torch.randn(POOLED, generator=g)).to(torch.bfloat16).float()
    w_post = (torch.randn(HIDDEN, POOLED, generator=g) / POOLED**0.5).to(torch.bfloat16)
    post = (1.0 + 0.1 * torch.randn(HIDDEN, generator=g)).to(torch.bfloat16).float()
    alpha = torch.rand(HIDDEN, generator=g) + 0.5
    beta = torch.rand(HIDDEN, generator=g) + 0.5
    ing = (1.0 + 0.1 * torch.randn(HIDDEN, generator=g)).to(torch.bfloat16).float()
    absent_rank = ~torch.isin(torch.arange(WORLD), torch.tensor(present))
    parts[:, absent_rank] = 0
    parts[..., standins.absent_columns(POOLED, OWNED_POOL, present)] = 0
    hp[:, standins.absent_columns(HIDDEN, OWNED, present)] = 0
    w_post[standins.absent_columns(HIDDEN, OWNED, present)] = 0
    return parts, w, hp, pen, w_post, post, alpha, beta, ing


# comb2's weighted route sum is the tree ((p0 + p1) + (p4 + p5)) + ((p2 + p3)
# + (p6 + p7)) of products p_k = rnd(route_k * scale_k) that no add fuses.
# The BF16 combined row hides most FP32 roundings of random routes; the routes
# of these cases show the order and the rounding in the row itself.
_CRAFTED = ("tree", (0, 1), (2, 3), (4, 5), (6, 7))


def _crafted_inputs(launch: int, rows: int):
    """As :func:`_inputs`, but row ``r``'s route partials (on rank 0; the other
    ranks put zero) and weights are those of case ``_CRAFTED[(launch * rows +
    r) % 5]``, also returned for each row:

    * "tree": route 4 = -route 0 and w4 = w0, so p4 = -p0; route 2 so small
      that |p2| is below half an ULP of p0; the other routes zero. The tree
      adds p0 and p4 first and gives exactly p2; ``(p0 + p2) + p4`` would
      give 0.
    * a first-level pair ``(a, b)``: route b = -route a and wb = wa, the other
      routes zero. The unfused products cancel exactly; a product fused into
      the add would leave p_a's rounding error.

    Equal routes up to the sign have equal sums of squares, so equal weights
    give equal scales."""
    parts, w, hp, pen, w_post, post, alpha, beta, ing = _inputs(launch, rows, ALL)
    g = torch.Generator().manual_seed(400 + launch)
    parts = torch.zeros_like(parts)
    w = torch.full_like(w, 0.125)
    cases = []
    for r in range(rows):
        case = _CRAFTED[(launch * rows + r) % len(_CRAFTED)]
        cases.append(case)
        a, b = (0, 4) if case == "tree" else case
        # 1 <= |v| < 2: products with the scale are rarely exact.
        sign = torch.randint(0, 2, (POOLED,), generator=g) * 2 - 1
        v = (1 + torch.rand(POOLED, generator=g)) * sign
        parts[r, 0, a] = v.to(torch.bfloat16)
        parts[r, 0, b] = -parts[r, 0, a]
        wa = 0.5 if case == "tree" else 0.1 + float(torch.rand(1, generator=g))
        w[r, a] = w[r, b] = wa
        if case == "tree":
            # p2 = 2^-44 pen inv2 w2, about 1e-10 (inv2 = rsqrt(1e-8 + its
            # tiny mean square)): under half an ULP of p0 (|p0| > 0.1).
            parts[r, 0, 2] = 2**-44
            w[r, 2] = 0.25
    return parts, w, hp, pen, w_post, post, alpha, beta, ing, cases


def _check_crafted(cmb, case, parts, w, pen):
    """The combined row ``cmb`` of crafted ``case`` (:func:`_crafted_inputs`):
    all zero for a pair; p2, none zero, for the tree (within the rsqrt's and
    the BF16 rounding's error of its FP64 value)."""
    got = cmb.double()
    if case != "tree":
        assert not got.any(), (case, int(got.count_nonzero()))
        return
    lo2 = parts[0, 2].double() * pen.double()  # the rank sum is rank 0's
    p2 = lo2 * torch.rsqrt(lo2.pow(2).mean() + 1e-8) * float(w[2])
    assert torch.all(got != 0), int((got == 0).sum())
    err = (got - p2).abs() / p2.abs()
    assert torch.all(err <= 2**-7), float(err.max())


def _reference(parts, w, pen):
    """The combined row of one row's route partials in FP64, and a bound on
    the kernel's BF16 row's difference from it, and the partial sums of
    squares in rank, task, route order."""
    r = torch.zeros(TOP_K, POOLED)
    for s in range(WORLD):
        r = r + parts[s].float()
    # The combined row in FP64 from the same BF16 route sums (the kernel sums
    # the ranks in the same order), and a bound on the kernel's FP32 steps:
    # p's product, the norm's 4096-term sum of squares (6 standard deviations
    # of its roundings: ~2^-18.4 relative), rsqrt and the 8-term weighted sum
    # stay under 2^-17 of the terms' size; twice that, then one BF16 rounding.
    p64 = r.to(torch.bfloat16).double() * pen.double()
    terms = p64 * torch.rsqrt(p64.pow(2).mean(1, keepdim=True) + 1e-8)
    terms = terms * w[:, None].double()
    exact = terms.sum(0)
    sums = 2**-16 * terms.abs().sum(0)
    partials = p64.view(TOP_K, -1, int(moe_tail.COMB_COLS)).square().sum(-1)
    return exact, sums + 2**-8 * (exact.abs() + sums), partials.T.contiguous()


# Independent per-element errors move a norm's mean square by a sum of
# independent terms, each at most its bound (a standard deviation of at most
# bound / sqrt(3)): allow 6 standard deviations.
_SIGMAS = 6 / math.sqrt(3)


def _rms_error(x, dx):
    """The relative error of ``rms(x)`` from independent element errors of at
    most ``dx``, plus 2^-16 for the FP32 sum of squares (8192 terms: ~2^-17.6
    at 6 standard deviations) and rsqrt."""
    ms = x.pow(2).mean()
    return _SIGMAS * (x * dx).pow(2).sum().sqrt() / (x.numel() * ms) + 2**-16


def _downstream(cmb, hp, w_post, post, alpha, beta, ing):
    """From the kernel's BF16 combined row ``cmb``: ``h''`` (FP32 in the
    kernel) and ``a`` (BF16), each in FP64 with a bound on the kernel's
    difference.

    The post-expert projection is a BF16 GEMM (``ref.bf16_gemm``), whose
    errors are independent per element. Its norm's scale error is shared by
    every element of ``beta * y``, so it is carried as one signed term through
    the next norm. ``h''``'s two terms add a few FP32 roundings (2^-22 of
    their size); ``a`` rounds once to BF16.
    """
    y, dy = ref.bf16_gemm(cmb[None], w_post)
    x, dx = y[0] * post.double(), dy[0] * post.double().abs()
    inv = torch.rsqrt(x.pow(2).mean() + 1e-8)
    shared = _rms_error(x, dx)  # y's error: dx * inv, and +-shared * y
    y = x * inv
    h2 = beta.double() * y + alpha.double() * hp.double()
    v = beta.double() * y  # the shared error's direction in h''
    own = beta.double() * dx * inv + 2**-22 * (
        v.abs() + (alpha.double() * hp.double()).abs()
    )
    dh2 = own + shared * v.abs()
    # a = h'' / rms(h'') * ing: the independent part, then the shared one
    # (``v - a' * sum(h'' v) / (n rms)``, exact for a signed scale error).
    rms = torch.sqrt(h2.pow(2).mean() + 1e-5)
    a = h2 / rms
    common = (v - a * (h2 * v).sum() / (h2.numel() * rms)).abs() / rms
    da = own / rms + a.abs() * _rms_error(h2, own) + shared * common
    a, da = a * ing.double(), da * ing.double().abs()
    return h2, dh2, a, da + 2**-8 * (a.abs() + da)


def _plan(rows: int, present) -> Plan:
    """comb1 .. out of ``rows`` rows on 256 CTAs, 16 out tasks a row and no
    anx publish; ``present``: None, or the two ranks that run (the others
    are the plan's stand-ins). The route partials are the host's: ``rz``
    from 2 to 8 rows (moe_experts.zs_partials), ``rr`` otherwise. The peer
    and the fixed regions are those of the MoE tail that the layer's plan of
    the same launch declares."""
    absent = () if present is None else standins.absent_ranks(present)
    served = layer.layer_plan(
        full=False,
        rows=rows,
        chain=rows,
        warm_next=False,
        own_qkvg=True,
        next_qkvg=False,
        check_parity=False,
        standins=absent,
    )
    tail = {name for name, _ in _REGIONS + moe_tail.fixed()}
    partials = "rz" if moe_experts.zs_partials(rows) else "rr"
    return Plan(
        grid=256,
        stages=moe_tail.stages(
            {"comb": 0, "unpool": 64, "out": 128}, rows, 16, False, present is not None
        ),
        regions=_REGIONS,
        rows=rows,
        chain=rows,
        external=("route", "hp", partials),
        world=WORLD,
        peers=tuple(name for name in served.peers if name in tail),
        fixed=tuple(region for region in served.fixed if region[0] in tail),
        fixed_base=_FIXED_BASE,
        standins=absent,
        words=moe_tail.WORDS,
    )


def _fill_alpha_h(scratch, plan, values, row: int) -> None:
    """Store ``values`` (FP32, all 8192 columns) as the ``alpha h'`` words of
    row ``row`` of ``ffz``, as every rank's tail2 puts them before the MoE
    tail: zero-sentinel words."""
    at = row * int(attn_tail.FFZ_ROW_WORDS) + int(moe_tail.AH_AT)
    fill_zs(scratch, plan, "ffz", values.contiguous(), at)


def _leave_old_sums(scratch, plan) -> None:
    """Fill the launch's rows of ``ffzs`` with NaN sums, in the place of those
    that an earlier launch leaves: an out task that reads its row's sums
    before this launch's comb1 zeroed them takes these and gives NaN. (Its
    columns can be an absent rank's zeros, which any finite sums leave
    zero.)"""
    n = plan.rows * moe_tail.fixed_row_words("ffzs")
    fill_zs(scratch, plan, "ffzs", torch.full((n,), float("nan")), 0)


def _check_fixed_regions(scratch, plan) -> None:
    """After a launch: its out tasks zeroed every ``ffz`` word of its rows (p
    and ``alpha h'``, each word's one reader) and every ``cmbz`` word (comb2's
    at 8 or 16 rows with all ranks). The comb tasks zeroed every ``rz`` word
    (the host's route partials from 2 to 8 rows). Unused words stay zero.
    Its rows of ``ffzs`` hold every rank's sums, which
    stay until the next launch's comb1; the rows past the launch's are
    untouched (zero)."""
    for region, _ in plan.fixed:
        n = moe_tail.fixed_row_words(region)
        got = zs_words(scratch, plan, region, int(moe_tail.FFZ_ROWS) * n, 0)
        got = got.view(-1, n)
        launch, past = got[: plan.rows], got[plan.rows :]
        assert not past.any(), (region, "rows past the launch's")
        if region == "ffzs":
            assert torch.all(launch != 0), int((launch == 0).sum())
        else:
            assert not launch.any(), (region, int(launch.count_nonzero()))


def _worker(
    me: int,
    init_method: str,
    rows: int,
    source_rows: int,
    out: str,
    present,
    crafted: bool,
) -> None:
    """Run two launches of ``rows`` rows, row ``r`` taking the inputs of row
    ``r % source_rows``, check them against the reference, and save each
    launch's ``a_out`` and ``h_next`` to ``out``. ``present``: None for the
    whole TP8 group; or the two rank programs that run (process ``me`` runs
    ``present[me]``) in the zero-shard model of :func:`_inputs`, whose other
    ranks' puts (exactly zero) the host writes before each launch. With
    ``crafted`` the rows take the crafted routes of :func:`_crafted_inputs`
    instead, in as many launches as cover every case, and only their combined
    rows are checked. At 8 or 16 rows the combined rows come from a launch of
    their own, without the out tasks, which zero them (``cmbz``). Every
    launch starts on an earlier launch's sums (:func:`_leave_old_sums`), and
    its comb tasks start late."""
    torch.cuda.set_device(me)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=me,
        world_size=WORLD if present is None else len(present),
        timeout=timedelta(seconds=300),
    )
    try:
        device = torch.device(f"cuda:{me}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, me, device)
        plan = _plan(rows, present)
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        if present is None:
            rank, model, bases = me, ALL, group.bases
        else:
            rank, model = present[me], present
            ghost = torch.zeros_like(scratch)
            bases = standins.peer_bases(group.bases, present, me, scratch, ghost)
        group.finish_prepare()
        own = slice(rank * OWNED, (rank + 1) * OWNED)
        own_pool = slice(rank * OWNED_POOL, (rank + 1) * OWNED_POOL)
        launches = -(-len(_CRAFTED) // rows) if crafted else 2
        for launch in range(launches):
            step = 20 + launch
            tag = launch_tag(step, 0)
            if crafted:
                *inputs, cases = _crafted_inputs(launch, source_rows)
            else:
                inputs = _inputs(launch, source_rows, model)
            parts, w, hp, pen, w_post, post, alpha, beta, ing = inputs
            src = torch.arange(rows) % source_rows
            parts, w, hp = parts[src], w[src], hp[src]

            def run(out_runs: bool):
                """Fill the rows' inputs and launch (``out_runs``: with the out
                tasks); returns when every rank's launch has ended."""
                _leave_old_sums(scratch, plan)
                for row in range(rows):
                    route = torch.cat(
                        [
                            torch.zeros(TOP_K, dtype=torch.int32),
                            w[row].view(torch.int32),
                        ]
                    )
                    fill(scratch, plan, "route", route.to(device), tag, row=row)
                    hp_own = hp[row, own].contiguous().view(torch.int32)
                    fill(scratch, plan, "hp", hp_own.to(device), tag, row=row)
                    # Every rank's tail2 puts alpha h' (an absent rank's h' is zero).
                    _fill_alpha_h(scratch, plan, alpha * hp[row], row)
                    rr = parts[row, :, :, own_pool].contiguous().view(torch.int32)
                    if moe_experts.zs_partials(rows):
                        # As every rank's ex2 stores them from 2 to 8 rows.
                        n = int(moe_experts.RZ_ROW_WORDS)
                        fill_zs(scratch, plan, "rz", rr.reshape(-1), row * n)
                    else:
                        fill(
                            scratch,
                            plan,
                            "rr",
                            rr.reshape(-1).to(device),
                            tag,
                            copy=step & 1,
                            row=row,
                        )
                if present is not None:
                    standins.standin_fill(
                        scratch,
                        plan,
                        present,
                        [(0, t % source_rows) for t in range(rows)],
                        step,
                        0,
                        step & 1,
                        True,
                    )
                h_next = torch.empty(rows, OWNED, device=device)
                a_out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=device)
                moe_tail_kernel[(plan.grid,)](
                    scratch,
                    torch.full((1,), step, dtype=torch.int32, device=device),
                    bases,
                    pen[own_pool].to(device),
                    bf16_tiles(w_post[own].contiguous()).to(device),
                    post.to(device),
                    alpha[own].to(device),
                    beta.to(device),
                    ing.to(device),
                    h_next,
                    a_out,
                    plan.key,
                    rank,
                    out_runs,
                    num_warps=8,
                    **extern_compile_options(),
                )
                torch.cuda.synchronize()
                dist.barrier()
                return h_next, a_out

            zs = "cmbz" in plan.stage("comb2").writes
            if zs:
                # Out zeroes comb2's words, so they come from a launch without
                # it; the launch proper then starts on a zero scratch.
                run(False)
                n = int(moe_tail.CMBZ_ROW_WORDS)
                stored = zs_words(scratch, plan, "cmbz", rows * n, 0).view(rows, n)
                assert torch.all(stored != 0), int((stored == 0).sum())
                scratch.zero_()
                torch.cuda.synchronize()
                dist.barrier()
            h_next, a_out = run(True)
            _check_fixed_regions(scratch, plan)
            for row in range(rows):
                if not crafted:
                    cmb_exact, cmb_bound, partials = _reference(parts[row], w[row], pen)
                    if present is None:
                        # Check every peer's tagged sum before route weighting
                        # and BF16 rounding can hide a missing or swapped store.
                        words = payloads(
                            scratch,
                            plan,
                            "ss3",
                            partials.numel(),
                            tag,
                            row=row,
                            copy=step & 1,
                        )
                        got = words.view(torch.float32).cpu().double().view_as(partials)
                        torch.testing.assert_close(got, partials, rtol=2**-20, atol=0)
                if zs:
                    cmb = ~stored[row]  # mailbox.zs_dec
                else:
                    cmb = payloads(
                        scratch, plan, "cmb", POOLED // 2, tag, row=row, copy=step & 1
                    )
                cmb = cmb.view(torch.bfloat16).cpu()
                if crafted:
                    _check_crafted(
                        cmb, cases[row % source_rows], parts[row], w[row], pen
                    )
                    continue
                err = (cmb.double() - cmb_exact).abs()
                assert torch.all(err <= cmb_bound), float((err / cmb_bound).max())
                # h'' and a follow from the kernel's combined row, so that a
                # BF16 step there is not carried through the projection.
                h2, dh2, a, da = _downstream(
                    cmb, hp[row], w_post, post, alpha, beta, ing
                )
                err = (h_next[row].cpu().double() - h2[own]).abs()
                assert torch.all(err <= dh2[own]), float((err / dh2[own]).max())
                err = (a_out[row].cpu().double() - a).abs()
                assert torch.all(err <= da), float((err / da).max())
                if present is not None:
                    # The absent ranks' columns stay zero.
                    absent = standins.absent_columns(HIDDEN, OWNED, present)
                    assert not a_out[row].cpu()[absent].float().any()
                    absent = standins.absent_columns(POOLED, OWNED_POOL, present)
                    assert not cmb[absent].float().any()
            torch.save(
                (a_out.cpu(), h_next.cpu()), f"{out}/rank{rank}-launch{launch}.pt"
            )
            dist.barrier()
    finally:
        dist.destroy_process_group()


def _spawn(rows: int, source_rows: int, out, present, crafted: bool) -> None:
    with file_rendezvous() as init_method:
        mp.spawn(
            _worker,
            args=(init_method, rows, source_rows, str(out), present, crafted),
            nprocs=WORLD if present is None else len(present),
            join=True,
        )


@pytest.mark.parametrize("rows", [2, 8, 16])
def test_comb_sums_the_routes_in_its_tree_of_unfused_products(rows: int, tmp_path):
    """The combined rows of crafted routes (:func:`_crafted_inputs`): p0 and
    p4 cancel before route 2's tiny product joins them, and the opposite
    routes of each first-level pair cancel exactly."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    _spawn(rows, rows, tmp_path, None, True)


# 8 rows: test_16_rows_give_each_row_the_8_row_launchs_bits runs them
# (against the reference as here).
@pytest.mark.parametrize("rows", [1, 16])
def test_moe_tail_combines_projects_and_closes_the_layer(rows: int, tmp_path):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    _spawn(rows, rows, tmp_path, None, False)


@pytest.mark.parametrize("present", standins.PAIRS, ids=standins.PAIR_IDS)
# 8 rows: as above, test_16_rows_give_each_row_the_8_row_launchs_bits_on_two_gpus.
@pytest.mark.parametrize("rows", [1, 16])
def test_moe_tail_combines_projects_and_closes_the_layer_on_two_gpus(
    rows: int, present, tmp_path
):
    """As :func:`test_moe_tail_combines_projects_and_closes_the_layer` with
    the production rank programs ``present`` on two GPUs, in a zero-shard
    model whose six other ranks put exactly zero (the host writes it): the
    combined row, h'' and the next input against the reference, and the
    absent ranks' columns stay zero. Two non-zero terms per sum cannot check
    the rank order of an eight-rank sum (see muse_spark_standins)."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires 2 GPUs")
    _spawn(rows, rows, tmp_path, present, False)


def test_16_rows_give_each_row_the_8_row_launchs_bits(tmp_path):
    """Two requests of the same 8 rows give each row the 8-row launch's
    bits: the 16 rows' words sit in other rows of ffz and ffzs, and unpool
    and out serve them in other groups. Both launches are also checked
    against the reference (the 8-row case of
    :func:`test_moe_tail_combines_projects_and_closes_the_layer`)."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    (tmp_path / "rows8").mkdir()
    (tmp_path / "rows16").mkdir()
    _spawn(8, 8, tmp_path / "rows8", None, False)
    _spawn(16, 8, tmp_path / "rows16", None, False)
    for rank in range(WORLD):
        for launch in range(2):
            name = f"rank{rank}-launch{launch}.pt"
            eight = torch.load(tmp_path / "rows8" / name)
            sixteen = torch.load(tmp_path / "rows16" / name)
            for got, want in zip(sixteen, eight):
                assert torch.equal(got, torch.cat([want, want])), (rank, launch)


@pytest.mark.parametrize("present", standins.PAIRS, ids=standins.PAIR_IDS)
def test_16_rows_give_each_row_the_8_row_launchs_bits_on_two_gpus(present, tmp_path):
    """As :func:`test_16_rows_give_each_row_the_8_row_launchs_bits` with the
    production rank programs ``present`` on two GPUs (zero-shard model):
    two requests of the same 8 rows give each row the 8-row launch's bits."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires 2 GPUs")
    (tmp_path / "rows8").mkdir()
    (tmp_path / "rows16").mkdir()
    _spawn(8, 8, tmp_path / "rows8", present, False)
    _spawn(16, 8, tmp_path / "rows16", present, False)
    for rank in present:
        for launch in range(2):
            name = f"rank{rank}-launch{launch}.pt"
            eight = torch.load(tmp_path / "rows8" / name)
            sixteen = torch.load(tmp_path / "rows16" / name)
            for got, want in zip(sixteen, eight):
                assert torch.equal(got, torch.cat([want, want])), (rank, launch)
