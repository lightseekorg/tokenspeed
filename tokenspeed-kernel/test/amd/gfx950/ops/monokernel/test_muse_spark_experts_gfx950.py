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

"""Muse Spark MXFP4 experts across the 8 ranks, on the regular path's
preprocessed expert weights."""

from __future__ import annotations

from datetime import timedelta

import muse_spark_reference as ref
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.benchmark import muse_spark_monokernel_gluon as gluon_inputs
from utils import file_rendezvous, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

import muse_spark_standins as standins  # noqa: E402
from monokernel_testing import fill, payloads, zs_words  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import (  # noqa: E402
    moe_experts,
    moe_tail,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    Plan,
    Stage,
    launch_tag,
)

# 128 experts, as many as 16 rows can pick. Random picks come from the first
# 48: 8 rows share about 37 of them, as many as a verify's 8 consecutive
# tokens, so the slot lanes run several slots. Picks of a set number of
# distinct experts (_picks) cover the slot counts a lane can have past 8
# rows: up to 64 experts (8 slots a lane, no second ex2 batch), 65 to 76
# (the slots past 64 dealt by role, moe_experts._deal_past64), and up to
# 128 (16).
WORLD, POOLED, INTER, EXPERTS, TOP_K, OWNED = 8, 4096, 512, 128, 8, 512
RANDOM_EXPERTS = 48
ALL = tuple(range(WORLD))


@gluon.jit
def experts_kernel(
    scratch,
    step,
    bases,
    w13,
    w13s,
    w2,
    w2s,
    s13_we,
    s13_se,
    s13_lin,
    s13_nb,
    s2_we,
    s2_se,
    s2_lin,
    s2_nb,
    pre_gain,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
):
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, 8)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    # A CTA's ex1 and ex2 tasks run in parts, as in the layer kernel (see
    # moe_experts): ex1's weights once routing names the experts, then the A
    # operand (xq), ex1's products (and with the K split exr's sums), then
    # ex2's weights ahead of ex2's poll.
    if schedule.has_stage(PLAN, "slt"):
        task, active = schedule.stage_task(PLAN, "slt")
        if active:
            moe_experts.slot_table_stage(mb, "slt")
    task, active = schedule.stage_task(PLAN, "xq")
    if active:
        moe_experts.xq_stage(mb, task, pre_gain, "xq")
    task1, active1 = schedule.stage_task(PLAN, "ex1")
    task1 = gl.where(active1, task1, 0)
    task2, active2 = schedule.stage_task(PLAN, "ex2")
    task2 = gl.where(active2, task2, 0)
    if not schedule.has_stage(PLAN, "slt"):
        R: gl.constexpr = schedule.rows(PLAN)
        union, e2 = moe_experts.ex1_route_slots(mb, task2, active1, "ex1")
        e1 = -1
        loads1 = moe_experts.ex1_issue_items(
            task1, active1, union, w13, w13s, s13_we, s13_se, s13_lin, s13_nb, R
        )
    elif schedule.has_stage(PLAN, "exr"):
        ids, e1, e2 = moe_experts.ex1_poll_routes(mb, task1, task2, active1, "ex1")
        loads1 = moe_experts.ex1_issue(
            task1, active1, e1, w13, w13s, s13_we, s13_se, s13_lin, s13_nb
        )
        union = moe_experts.union_of(ids)
    else:
        ids, e1, e2 = moe_experts.ex1_poll_routes(mb, task1, task2, active1, "ex1")
        union = moe_experts.union_of(ids)
        loads1 = moe_experts.ex1_issue_tile0(
            task1, active1, e1, union, w13, w13s, s13_we, s13_se, s13_lin, s13_nb
        )
    table = moe_experts.cta_slots(PLAN, union)
    pre1 = moe_experts.ex1_prefetch(PLAN, task1, active1, union, loads1, w13, s13_we)
    a1 = moe_experts.ex1_xq(mb, task1, active1, "ex1")
    if active1:
        moe_experts.ex1_finish(
            mb,
            task1,
            a1,
            loads1,
            e1,
            union,
            table,
            pre1,
            w13,
            w13s,
            s13_we,
            s13_se,
            s13_lin,
            s13_nb,
            "ex1",
        )
    if schedule.has_stage(PLAN, "exr"):
        task, active = schedule.stage_task(PLAN, "exr")
        if active:
            moe_experts.exr_stage(mb, task, union, "exr")
    loads2 = moe_experts.ex2_issue(
        mb, task2, active2, e2, w2, w2s, s2_we, s2_se, s2_nb, "ex2"
    )
    if active2:
        moe_experts.ex2_finish(
            mb,
            task2,
            loads2,
            union,
            table,
            w2,
            w2s,
            s2_we,
            s2_se,
            s2_nb,
            RANK,
            "ex2",
            False,
        )


def _raw_experts(rank: int, device: torch.device, present):
    """Random MXFP4 expert shards of ``rank``, made on ``device`` (the same on
    every GPU; on the host they would take seconds a rank): w13 rows
    interleave gate / up. A rank outside ``present`` has zero shards (E2M1
    code 0 is +0 whatever the scale), so it puts exactly zero partials."""
    g = torch.Generator(device).manual_seed(500 + rank)
    kw = dict(dtype=torch.uint8, generator=g, device=device)
    w13 = torch.randint(0, 256, (EXPERTS, 2 * INTER, POOLED // 2), **kw)
    s13 = torch.randint(122, 127, (EXPERTS, 2 * INTER, POOLED // 32), **kw)
    w2 = torch.randint(0, 256, (EXPERTS, POOLED, INTER // 2), **kw)
    s2 = torch.randint(118, 123, (EXPERTS, POOLED, INTER // 32), **kw)
    if rank not in present:
        w13, w2 = torch.zeros_like(w13), torch.zeros_like(w2)
    return w13, s13, w2, s2


def _preprocessed(rank: int, device: torch.device, present):
    return gluon_inputs.preprocess_experts(_raw_experts(rank, device, present))


def _inputs(launch: int, rows: int, distinct: int | None):
    """Each row's pooled input and 8 picks (rows ``[rows, ...]``), and the
    pre-expert gain."""
    g = torch.Generator().manual_seed(77 + launch)
    pooled = torch.randn(rows, POOLED, generator=g).to(torch.bfloat16)
    gain = (1.0 + 0.1 * torch.randn(POOLED, generator=g)).to(torch.bfloat16).float()
    return pooled, gain, _picks(g, rows, distinct)


def _picks(g: torch.Generator, rows: int, distinct: int | None) -> torch.Tensor:
    """Each row's 8 picks, ``int32 [rows, 8]``. ``distinct`` None: random
    picks among the first ``RANDOM_EXPERTS`` experts. Otherwise exactly
    ``distinct`` experts over the launch (``distinct`` slots, lane ``l``
    ``ceil((distinct - l) / 8)`` of them, or from 5 to 8 rows with 33 to 44
    slots moe_experts._lane_slot's): random distinct experts, dealt to
    the rows' picks in turn so each row's 8 differ and every one is picked."""
    if distinct is None:
        return torch.stack(
            [torch.randperm(RANDOM_EXPERTS, generator=g)[:TOP_K] for _ in range(rows)]
        ).to(torch.int32)
    assert TOP_K <= distinct <= min(rows * TOP_K, EXPERTS)
    chosen = torch.randperm(EXPERTS, generator=g)[:distinct]
    deal = torch.arange(rows * TOP_K).view(rows, TOP_K) % distinct
    order = torch.argsort(torch.rand(rows, TOP_K, generator=g), dim=1)
    return chosen[deal.gather(1, order)].to(torch.int32)


_REGIONS = (("route", 2 * TOP_K), ("cg", POOLED // 2)) + moe_experts.regions()
_PEERS = ("cg",) + moe_experts.PEERS
# From 2 to 8 rows (moe_experts.zs_partials) ex2 stores into moe_tail's rz,
# a fixed peer region past the rows of the widest launch (16).
_RZ = tuple(f for f in moe_tail.fixed() if f[0] == "rz")
_FIXED_BASE = (
    16
    * Plan(
        grid=256,
        stages=(),
        regions=_REGIONS,
        rows=1,
        chain=1,
        world=WORLD,
        peers=_PEERS,
    ).row_pairs
)


def _plan(
    rows: int, split_k: bool, exr: int | None, exr_parts: int | None, present=None
) -> Plan:
    """The expert stages of ``rows`` rows on the layer's path ``split_k``,
    with exr (the K split only) placed from CTA ``exr`` in ``exr_parts``
    parts, as the layer places it (layer.BASES, CHAINED_BASES and
    NEXT_BASES); ``present``: None, or the two ranks that run. From 2 to 8
    rows ex2 stores into ``rz`` (moe_experts.zs_partials), whose reader, comb1,
    does not run here: a stage of one task that the kernel does not run
    names it, for the plan's check that a fixed region has a reader. The
    host reads the words and zeroes them (:func:`_launches`)."""
    bases = {"slt": 255, "xq": 240, "ex1": 0, "exr": exr, "ex2": 0}
    zs = moe_experts.zs_partials(rows)
    return Plan(
        grid=256,
        stages=moe_experts.stages(
            {name: bases[name] for name in moe_experts.stage_names(split_k, rows)},
            rows,
            split_k,
            exr_parts,
        )
        + ((Stage("comb1", 1, 0, reads=("rz",), clears=("rz",)),) if zs else ()),
        regions=_REGIONS,
        rows=rows,
        chain=rows,
        external=("route", "cg"),
        world=WORLD,
        peers=_PEERS + (("rz",) if zs else ()),
        fixed=_RZ if zs else (),
        fixed_base=_FIXED_BASE if zs else 0,
        standins=standins.absent_ranks(present) if zs and present is not None else (),
    )


def _rz_rows(scratch, plan, rows: int) -> list:
    """Each row's partials in ``rz`` as ex2 stored them, decoded (int32
    ``[WORLD * TOP_K * OWNED // 2]`` a row, as ``rr`` holds them); every
    word must be written. Then zero the words, as their reader would."""
    n = int(moe_experts.RZ_ROW_WORDS)
    got = []
    for row in range(rows):
        e = zs_words(scratch, plan, "rz", n, row * n).cpu()
        assert torch.all(e != 0), ("rz words not stored", row, int((e == 0).sum()))
        got.append(~e)  # mailbox.zs_dec
    at = 2 * plan.offset("rz")
    scratch.view(torch.int32)[at : at + rows * n] = 0
    return got


def _h1_items(words: torch.Tensor, split_k: bool) -> torch.Tensor:
    """A row's ``h1`` payloads (``moe_experts.h1_words(split_k)`` words a
    pick) in one layout for both paths: int32 ``[TOP_K, INTER // 8 +
    INTER // 32]``, a pick's E2M1 words, then a word an item holding its
    scale byte. With the K split a scale word holds a 128-column block's two
    items' bytes, lowest first; the high one keeps every bit above the low
    byte, so a stray bit there fails the comparison with the whole K."""
    words = words.view(TOP_K, moe_experts.h1_words(split_k))
    values, scales = words[:, : INTER // 8], words[:, INTER // 8 :]
    if split_k:
        scales = torch.stack((scales & 0xFF, scales >> 8), dim=-1).flatten(1)
    return torch.cat((values, scales), dim=1)


def _launches(ctx, group, plan, me: int, rows: int, distinct, present):
    """Two launches of ``plan`` on this process's rank, each on its own
    inputs (:func:`_inputs`). Returns, a launch each, ``(pooled, gain, ids,
    model, got, h1)``: the inputs, the ranks whose shards are nonzero, each
    row's ``rr`` payloads, or from 2 to 8 rows its ``rz`` words decoded (int32
    ``[WORLD * TOP_K * OWNED // 2]``, the BF16 partials every source rank
    put here) and each row's ``h1`` payloads
    (this rank's MXFP4 intermediates, :func:`_h1_items`)."""
    device = torch.device(f"cuda:{me}")
    scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
    if present is None:
        rank, model, bases = me, ALL, group.bases
    else:
        rank, model = present[me], present
        ghost = torch.zeros_like(scratch)
        bases = standins.peer_bases(group.bases, present, me, scratch, ghost)
    w13, s13, w2, s2 = _preprocessed(rank, device, model)
    group.finish_prepare()
    out = []
    for launch in range(2):
        step = 10 + launch
        tag = launch_tag(step, 0)
        pooled, gain, ids = _inputs(launch, rows, distinct)
        if distinct is not None:
            assert ids.unique().numel() == distinct
        for row in range(rows):
            route = torch.cat([ids[row], torch.full((TOP_K,), 0.125).view(torch.int32)])
            fill(scratch, plan, "route", route.to(device), tag, row=row)
            fill(
                scratch,
                plan,
                "cg",
                pooled[row].view(torch.int32).to(device),
                tag,
                copy=step & 1,
                row=row,
            )
        if present is not None:
            standins.standin_fill(
                scratch,
                plan,
                present,
                [(0, t) for t in range(rows)],
                step,
                0,
                step & 1,
                True,
            )
        experts_kernel[(plan.grid,)](
            scratch,
            torch.full((1,), step, dtype=torch.int32, device=device),
            bases,
            w13,
            s13,
            w2,
            s2,
            w13.stride(0),
            s13.stride(0),
            s13.stride(1),
            s13.stride(2),
            w2.stride(0),
            s2.stride(0),
            s2.stride(1),
            s2.stride(2),
            gain.to(device),
            plan.key,
            rank,
            num_warps=8,
            **extern_compile_options(),
        )
        torch.cuda.synchronize()
        dist.barrier()
        if moe_experts.zs_partials(rows):
            got = _rz_rows(scratch, plan, rows)
        else:
            got = [
                payloads(
                    scratch,
                    plan,
                    "rr",
                    WORLD * TOP_K * OWNED // 2,
                    tag,
                    row=row,
                    copy=step & 1,
                ).cpu()
                for row in range(rows)
            ]
        split_k = plan.has_stage("exr")
        h1 = [
            _h1_items(
                payloads(
                    scratch,
                    plan,
                    "h1",
                    TOP_K * moe_experts.h1_words(split_k),
                    tag,
                    row=row,
                ).cpu(),
                split_k,
            )
            for row in range(rows)
        ]
        out.append((pooled, gain, ids, model, got, h1))
        dist.barrier()
    return out


def _init(me: int, init_method: str, world: int):
    torch.cuda.set_device(me)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=me,
        world_size=world,
        timeout=timedelta(seconds=600),
    )
    device = torch.device(f"cuda:{me}")
    ctx = get_or_create_context(heap_size=256 << 20)
    return ctx, IrisGroup(ctx, dist.group.WORLD, me, device)


def _worker(
    me: int,
    init_method: str,
    rows: int,
    split_k: bool,
    exr: int | None,
    exr_parts: int | None,
    distinct: int | None,
    present,
) -> None:
    """``present``: None for the whole TP8 group, one process a rank; or the
    two rank programs that run (process ``me`` runs ``present[me]``) with
    the other ranks' expert shards zero, whose partials (exactly zero) the
    host writes before each launch."""
    ctx, group = _init(me, init_method, WORLD if present is None else len(present))
    try:
        device = torch.device(f"cuda:{me}")
        plan = _plan(rows, split_k, exr, exr_parts, present)
        own_rank = me if present is None else present[me]
        own = slice(own_rank * OWNED, (own_rank + 1) * OWNED)
        for pooled, gain, ids, model, got, _ in _launches(
            ctx, group, plan, me, rows, distinct, present
        ):
            # Each source rank's partials in FP64 and a bound on the kernel's
            # (its two MXFP4 quantizations can step a code where the FP32 error
            # reaches a rounding boundary: ref.expert_partials_bounded).
            want = [
                tuple(
                    t.cpu()
                    for t in ref.expert_partials_bounded(
                        _raw_experts(src, device, model),
                        pooled.to(device),
                        gain.to(device),
                        ids.long().to(device),
                        own,
                    )
                )
                for src in range(WORLD)
            ]
            for row in range(rows):
                values = got[row].view(torch.bfloat16).float().view(WORLD, TOP_K, OWNED)
                for src in range(WORLD):
                    exact, bound = (t[row] for t in want[src])
                    err = (values[src].double() - exact).abs()
                    assert torch.all(err <= bound), float((err / bound).max())
    finally:
        dist.destroy_process_group()


def _bitwise_worker(me: int, init_method: str, rows: int, distinct: int | None) -> None:
    """The same launches through the K split (exr from CTA 0 in EXR_PARTS
    parts) and the whole-K ex1: every row's ``h1`` values and scale bytes
    (ex1's, and exr's with the split; the two paths lay the scales out
    differently, :func:`_h1_items`) and ``rr`` payloads (``rz`` words from 2
    to 8 rows) from every source rank must be equal bit for bit."""
    ctx, group = _init(me, init_method, WORLD)
    try:
        split = _launches(
            ctx,
            group,
            _plan(rows, True, 0, int(moe_experts.EXR_PARTS)),
            me,
            rows,
            distinct,
            None,
        )
        whole = _launches(
            ctx, group, _plan(rows, False, None, None), me, rows, distinct, None
        )
        for launch, (a, b) in enumerate(zip(split, whole)):
            for row in range(rows):
                assert torch.equal(a[5][row], b[5][row]), ("h1", launch, row)
                assert torch.equal(a[4][row], b[4][row]), ("rr", launch, row)
    finally:
        dist.destroy_process_group()


def _spawn(worker, nprocs: int, *args) -> None:
    with file_rendezvous() as init_method:
        mp.spawn(worker, args=(init_method, *args), nprocs=nprocs, join=True)


@pytest.mark.parametrize(
    "rows, split_k, exr, exr_parts, distinct",
    [
        # The K split (the layer's up to moe_experts.KSPLIT_ROWS rows), at
        # the layer's placements of exr: 8 distinct experts leave every lane
        # without a second slot (its prefetch masked off), 12 mix lanes with
        # and without one.
        (1, True, 192, 1, None),
        (2, True, 0, 4, 8),
        (2, True, 0, 4, 12),
        (2, True, 128, 2, None),
        # The whole K: 3 to 7 rows pad the 16 MFMA rows in several blocks; 8
        # rows by the CTAs' tiles (items dealt by CTA): 8 distinct, a lone
        # first tile on CTAs 0 .. 127 and none past; 35 and 38, a lone second
        # tile on CTAs 0 .. 47 and 0 .. 95; 56, a second tile of two on CTAs
        # 0 .. 127 and a lone one past; 64, two tiles of two on every CTA.
        (3, False, None, None, None),
        (6, False, None, None, None),
        (8, False, None, None, None),
        (8, False, None, None, 8),
        # At 9 experts each row misses just one. At 32 each expert
        # serves only two rows. Check that ex2 publishes only their
        # own picks when other rows read row 0's first intermediate.
        (8, False, None, None, 9),
        (8, False, None, None, 32),
        # At 33 through 40 experts some lanes gather just two slots.
        # At 41 below every lane uses the larger gather.
        (8, False, None, None, 33),
        (8, False, None, None, 35),
        (8, False, None, None, 38),
        # The last lone lane at 39 has one slot and one unused poll.
        (8, False, None, None, 39),
        (8, False, None, None, 40),
        # At 57 experts only lane 0 needs its eighth slot. At 63
        # every lane except lane 7 does. Exercise both ends of the
        # per-wave poll mask against the regular path.
        (8, False, None, None, 56),
        (8, False, None, None, 57),
        (8, False, None, None, 63),
        (8, False, None, None, 64),
        # From 33 to 44 slots (5 to 8 rows) the lanes of lone slots take
        # those first (moe_experts._lane_slot); 35 and 38 above, and 33 at 5
        # rows (one lone lane), 41 (five, which also take slots 24 .. 31)
        # and 44.
        (5, False, None, None, 33),
        (8, False, None, None, 41),
        (8, False, None, None, 44),
        # At 45 all lanes return to round robin.
        (8, False, None, None, 45),
        # Past 64 slots with a row count that is not a power of two: the
        # second ex2 batch with rows that pick nothing.
        (9, False, None, None, 69),
        (16, False, None, None, None),
        # Past 8 rows, by the lanes' slot counts: 1 each (the next tile's
        # experts are -1 from the first), 1 or 2, 7 each (2 tiles on both
        # halves, the second half of the h = 1 CTAs' last tile masked), 8
        # each (no second ex2 batch), 12 or 13, 16 each (4 tiles, a second
        # slot past the lane's 16). From 65 to PAST64_MAX slots the slots past
        # 64 go by role (moe_experts._deal_past64): one (65: lane 3's h = 0
        # CTAs run one more tile, lane 4's ex2 a second batch) and eight
        # (72: tail lanes 3, 7 and 6 with 3, 3 and 2, receivers 4, 1, 0
        # and 2 with 2 each).
        (16, False, None, None, 8),
        (16, False, None, None, 13),
        (16, False, None, None, 56),
        # A partial final lane below 64 and both sides of the tail handoff
        # exercise the 16-row table with different sets of owner picks.
        (16, False, None, None, 63),
        (16, False, None, None, 64),
        (16, False, None, None, 65),
        (16, False, None, None, 72),
        (16, False, None, None, 76),
        (16, False, None, None, 77),
        (16, False, None, None, 100),
        (16, False, None, None, 128),
    ],
)
def test_experts_match_the_regular_path_math_on_its_weight_layout(
    rows: int, split_k: bool, exr: int | None, exr_parts: int | None, distinct
):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    _spawn(_worker, WORLD, rows, split_k, exr, exr_parts, distinct, None)


@pytest.mark.parametrize(
    "rows, distinct",
    [
        (3, None),
        (8, 8),
        (8, 35),
        (8, 38),
        (8, 56),
        (8, 64),
        (16, 13),
        (16, 56),
        (16, 64),
        (16, 65),
        (16, 128),
    ],
)
def test_whole_k_ex1_matches_the_k_split_bitwise(rows: int, distinct: int | None):
    """ex1 summing the whole K of its items (no exr) gives the K split's
    results bit for bit: each K quarter's product from zero, the quarters
    added in exr's order, the same SwiGLU and requantization. Up to 8 rows
    (items dealt by CTA, no slot table stage) the cases cover a lone first
    tile (8 distinct), a lone second tile with quarters 1 and 3 in one tile
    (35 and 38, the parity bench's slot counts; 56 past CTA 127) and second
    tiles of two (56 up to CTA 127, 64). Past 8 rows (dealt by lane) they
    cover lanes with no item on their h = 1 CTAs (8 distinct), odd slot
    counts, where a tile's second half is masked (13; 56: 7 each, the
    h = 1 CTAs' last tile), one slot past 64, dealt by role on the whole
    K and round robin on the K split (moe_experts._deal_past64; 65: lane
    3's h = 0 CTAs run one more tile on the whole K, lane 0's on the K
    split) and 16 slots a lane (128: 4 tiles, the second ex2
    batch)."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    _spawn(_bitwise_worker, WORLD, rows, distinct)


@pytest.mark.parametrize("present", standins.PAIRS, ids=standins.PAIR_IDS)
@pytest.mark.parametrize(
    "rows, split_k, exr, exr_parts, distinct",
    [
        (1, True, 192, 1, None),
        (8, False, None, None, None),
        (16, False, None, None, None),
        (16, False, None, None, 128),
    ],
)
def test_experts_match_the_regular_path_math_on_two_gpus(
    rows: int,
    split_k: bool,
    exr: int | None,
    exr_parts: int | None,
    distinct: int | None,
    present,
):
    """As :func:`test_experts_match_the_regular_path_math_on_its_weight_layout`
    with the production rank programs ``present`` on two GPUs and the other
    six ranks' expert shards zero (the host writes their zero partials): the
    present ranks' partials, as received from both, within the reference's
    bound, and the absent ranks' exactly zero. It cannot check the values
    the present ranks put into the absent ranks' segments (see
    muse_spark_standins)."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires 2 GPUs")
    _spawn(_worker, 2, rows, split_k, exr, exr_parts, distinct, present)


@gluon.jit
def _past64_kernel(count_ptr, out, ROWS: gl.constexpr):
    """Per lane of LANES (a thread each), what the experts stages compute of
    the slots past 64: ``out[lane, i]`` is ``_past64_slot`` of table row
    ``8 + i``, then ``_past64_rows`` for ex1 and for ex2, and ``_past64_on``."""
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    LANES: gl.constexpr = moe_experts.LANES
    lane = gl.arange(0, 64, layout)
    mask = lane < LANES
    lane = lane % LANES
    count = gl.load(count_ptr)
    at = out + lane * (ROWS + 3)
    for i in gl.static_range(ROWS):
        slot = moe_experts._past64_slot(lane, lane * 0 + i)
        gl.store(at + i, slot, mask=mask)
    ex1 = moe_experts._past64_rows(count, lane, True)
    ex2 = moe_experts._past64_rows(count, lane, False)
    gl.store(at + ROWS, ex1, mask=mask)
    gl.store(at + ROWS + 1, ex2, mask=mask)
    on = moe_experts._past64_on(count)
    gl.store(at + ROWS + 2, lane * 0 + on.to(gl.int32), mask=mask)


def _past64_deal(count: int):
    """:func:`_past64_kernel` at ``count`` slots: each lane's slots of table
    rows 8 .., its ex1 and its ex2 row count, and whether the slots past 64
    go by role."""
    lanes = int(moe_experts.LANES)
    rows = int(moe_experts.M_DUP) - int(moe_experts.EX2_GATHER)
    out = torch.full((lanes, rows + 3), -99, dtype=torch.int32, device="cuda")
    at = torch.full((1,), count, dtype=torch.int32, device="cuda")
    _past64_kernel[(1,)](at, out, rows, num_warps=1)
    torch.cuda.synchronize()
    out = out.cpu()
    slots, ex1, ex2, on = out.split([rows, 1, 1, 1], dim=1)
    assert on.unique().numel() == 1
    return slots.tolist(), ex1.flatten().tolist(), ex2.flatten().tolist(), int(on[0])


# Past 8 rows from 65 to PAST64_MAX slots: each lane's tail slot count (ex1) and
# received slot count (ex2's second batch), lanes 0 .. 7.
_PAST64_COUNTS = {
    65: ([0, 0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0]),
    66: ([0, 0, 0, 1, 0, 0, 0, 1], [0, 1, 0, 0, 1, 0, 0, 0]),
    70: ([0, 0, 0, 2, 0, 0, 2, 2], [1, 2, 1, 0, 2, 0, 0, 0]),
    72: ([0, 0, 0, 3, 0, 0, 2, 3], [2, 2, 2, 0, 2, 0, 0, 0]),
    76: ([0, 0, 0, 4, 0, 0, 4, 4], [3, 3, 3, 0, 3, 0, 0, 0]),
}


def test_the_slots_past_64_go_by_role():
    """Past 8 rows from 65 to PAST64_MAX slots, by the functions that the
    experts stages call: every slot past 64 runs ex1 on one lane and ex2 on
    one other, and no lane runs both a tail tile and a second batch. The rows
    of a lane's table from 8 on hold its slots, as many as its ex1 or ex2 row
    count says, then slots at or past the count, or -1, which have no owner.
    A tail lane's halves run at most one more ex1 tile each, and a second
    batch holds at most three slots."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    gather = int(moe_experts.EX2_GATHER)
    first, last = int(moe_experts.LANES) * gather, int(moe_experts.PAST64_MAX)
    assert first == 64
    for count in range(first + 1, last + 1):
        slots, ex1, ex2, on = _past64_deal(count)
        assert on, count
        n1, n2 = [n - gather for n in ex1], [n - gather for n in ex2]
        assert min(n1 + n2) == 0, count
        tail, received = [], []
        for lane, row in enumerate(slots):
            assert not (n1[lane] and n2[lane]), (count, lane)
            dealt = n1[lane] + n2[lane]
            (tail if n1[lane] else received).extend(row[:dealt])
            assert all(s >= count or s == -1 for s in row[dealt:]), (count, lane, row)
            for half in (0, 1):
                assert (ex1[lane] - half + 3) // 4 <= (gather - half + 3) // 4 + 1
        assert sorted(tail) == list(range(first, count)), (count, tail)
        assert sorted(received) == list(range(first, count)), (count, received)
        assert max(n2) <= 3, (count, n2)
        if count in _PAST64_COUNTS:
            assert (n1, n2) == _PAST64_COUNTS[count], count
    for count in (first, last + 1):
        assert not _past64_deal(count)[-1], count


def test_past64_max_is_the_last_count_with_one_tail_tile():
    """At PAST64_MAX + 1 slots one tail lane would hold five slots past 64,
    two more ex1 tiles on its first half: past PAST64_MAX the slots go round
    robin again (moe_experts.PAST64_MAX)."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    gather, last = int(moe_experts.EX2_GATHER), int(moe_experts.PAST64_MAX)
    tiles = [(max(_past64_deal(n)[1]) + 3) // 4 for n in (last, last + 1)]
    assert tiles == [(gather + 3) // 4 + 1, (gather + 3) // 4 + 2]
