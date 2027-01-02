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

"""Peer mailbox regions across the ranks of a tensor-parallel group.

Every rank runs the same two-stage plan in one persistent launch:

* ``push``: task ``t`` puts its slice of this rank's partial into every
  rank's copy of peer region ``part`` (``Mailbox.put_peer``, or
  ``mailbox.put_peer_branch_free``).
* ``sum``: task ``t`` polls the slices of all ranks from its own copy and
  adds them in rank order, so every rank gets the same bits.

Launches follow each other without a host sync, with new inputs each time, so
a rank can start its next launch while a slower rank still reads this one: the
two copies of the peer region (by launch parity) must keep them apart.

A fixed peer region has one copy instead, of zero-sentinel words
(``Mailbox.store_zs_peer``, or ``store_zs_words`` at a base from
``zs_peer_words``). Its three-stage plan:

* ``first``: zeroes ``add``, which every ``sum`` task reads
  (``Stage.rearms``), waits for the zeros to land, and announces this rank's
  launch in every rank's ``go``.
* ``store``: once every rank's ``go`` is in, stores its slice of this rank's
  values into every rank's copy of ``z``, and task 0 this rank's offset into
  every rank's copy of ``add``.
* ``sum``: polls its slice of every rank's values in ``z`` and zeroes them
  (``Stage.clears``: their one reader), then polls every rank's offset in
  ``add``, and adds them all.

A rank's stores into another rank's copy thus follow that rank's last launch
and its re-arm of this launch, and a ``sum`` polls the offsets only after
words that this launch stored, so it never takes the last launch's offsets.

The group has 2 or 8 ranks: the exchange is the same at any world size, so
the 2-rank case runs where 8 GPUs are not available.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import file_rendezvous, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel_amd import _extern  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage  # noqa: E402

N = gl.constexpr(8192)  # values each rank contributes
SLICE = gl.constexpr(64)  # values per task
TASKS = int(N) // int(SLICE)
LAUNCHES = 6


def peer_plan(world: int) -> Plan:
    # ``sum`` sits on other CTAs than ``push``, so it polls while peers push.
    return Plan(
        grid=2 * TASKS,
        stages=(
            Stage("push", TASKS, 0, writes=("part",)),
            Stage("sum", TASKS, TASKS, reads=("part",)),
        ),
        regions=(("part", world * int(N)),),
        rows=1,
        chain=1,
        world=world,
        peers=("part",),
    )


@gluon.jit
def peer_sum_kernel(
    scratch,
    step,
    bases,
    x,
    out,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    BRANCH_FREE: gl.constexpr,
):
    W: gl.constexpr = schedule.world(PLAN)
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, W)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    task, active = schedule.stage_task(PLAN, "push")
    if active:
        e = task * SLICE + gl.arange(0, SLICE, lanes)
        value = gl.load(x + e)
        for p in gl.static_range(W):
            if BRANCH_FREE:
                mailbox.put_peer_branch_free(mb, "part", p, RANK * N + e, value)
            else:
                mb.put_peer("part", p, RANK * N + e, value)
    task, active = schedule.stage_task(PLAN, "sum")
    if active:
        e = task * SLICE + gl.arange(0, SLICE, lanes)
        indices = ()
        regions: gl.constexpr = ("part",) * W
        for p in gl.static_range(W):
            indices += (p * N + e,)
        parts = mb.poll_many(regions, indices)
        total = parts[0].to(gl.float32, bitcast=True)
        for p in gl.static_range(1, W):
            total += parts[p].to(gl.float32, bitcast=True)
        gl.store(out + e, total)


def _inputs(rank: int, launch: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(1000 * launch + rank)
    return torch.randn(int(N), generator=g)


def _worker(rank: int, init_method: str, world: int, branch_free: bool) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=300),
    )
    try:
        device = torch.device(f"cuda:{rank}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, rank, device)
        plan = peer_plan(world)
        # Nothing clears the buffer: each launch has a new tag.
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        xs = [_inputs(rank, k).to(device) for k in range(LAUNCHES)]
        outs = [torch.empty(int(N), device=device) for _ in range(LAUNCHES)]
        steps = [
            torch.full((1,), k + 1, dtype=torch.int32, device=device)
            for k in range(LAUNCHES)
        ]
        group.finish_prepare()
        for k in range(LAUNCHES):
            peer_sum_kernel[(plan.grid,)](
                scratch,
                steps[k],
                group.bases,
                xs[k],
                outs[k],
                plan.key,
                rank,
                branch_free,
                num_warps=1,
            )
        torch.cuda.synchronize()
        for k in range(LAUNCHES):
            want = _inputs(0, k)
            for r in range(1, world):
                want = want + _inputs(r, k)
            assert torch.equal(outs[k].cpu(), want), f"launch {k}"
    finally:
        dist.destroy_process_group()


# ut-tokenspeed-kernel-amd-2gpu selects the world2 cases by this id.
@pytest.mark.parametrize("branch_free", [False, True], ids=["put", "branch_free"])
@pytest.mark.parametrize("world", [2, 8], ids=["world2", "world8"])
def test_peer_regions_sum_every_ranks_slices_across_launches(
    world: int, branch_free: bool
):
    _spawn(_worker, world, branch_free)


def _spawn(worker, world: int, *args) -> None:
    if torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(worker, args=(init_method, world, *args), nprocs=world, join=True)


def fixed_peer_plan(world: int) -> Plan:
    # "sum" on CTAs of its own, so it polls while peers store.
    return Plan(
        grid=2 * TASKS,
        stages=(
            Stage("first", 1, 0, writes=("go",), rearms=("add",)),
            Stage("store", TASKS, 0, reads=("go",), writes=("z", "add")),
            Stage("sum", TASKS, TASKS, reads=("z", "add"), clears=("z",)),
        ),
        regions=(("go", world),),
        rows=1,
        chain=1,
        world=world,
        peers=("go", "z", "add"),
        # Every rank's values, which their one reader zeroes, and every
        # rank's offset, which "first" re-arms: "sum" reads the offsets only
        # after the values, whose writers waited for "first".
        fixed=(("z", world * int(N) // 2), ("add", (world + 1) // 2)),
        fixed_base=64,
    )


@gluon.jit
def fixed_peer_kernel(
    scratch,
    step,
    bases,
    x,
    offset,
    out,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    AT_BASE: gl.constexpr,
):
    W: gl.constexpr = schedule.world(PLAN)
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, W)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    i = gl.arange(0, SLICE, lanes)
    task, active = schedule.stage_task(PLAN, "first")
    if active:
        # Every rank's offset word, which every sum task reads: zero, and
        # landed before this rank's go lets any rank store this launch's.
        mb.rearm_zs("add", gl.minimum(i, W - 1))
        _extern.release_wait_vmem()
        gl.barrier()
        for p in gl.static_range(W):
            mb.put_peer("go", p, RANK + i * 0, i * 0 + 1, i == 0)
    task, active = schedule.stage_task(PLAN, "store")
    if active:
        mb.poll("go", gl.minimum(i, W - 1))
        e = task * SLICE + i
        value = gl.load(x + e)
        for p in gl.static_range(W):
            if AT_BASE:
                mb.store_zs_words(mb.zs_peer_words("z", p), RANK * N + e, value)
            else:
                mb.store_zs_peer("z", p, RANK * N + e, value)
        if task == 0:
            add = gl.load(offset + i * 0)
            for p in gl.static_range(W):
                at = RANK + i * 0
                if AT_BASE:
                    mb.store_zs_words(mb.zs_peer_words("add", p), at, add, i == 0)
                else:
                    mb.store_zs_peer("add", p, at, add, i == 0)
    task, active = schedule.stage_task(PLAN, "sum")
    if active:
        L2: gl.constexpr = gl.BlockedLayout(
            [W, 1], [1, 64], [1, gl.num_warps()], [1, 0]
        )
        src = gl.arange(0, W, gl.SliceLayout(1, L2))[:, None]
        col = gl.arange(0, SLICE, gl.SliceLayout(0, L2))[None, :]
        at = src * N + task * SLICE + col
        values = mb.poll_mixed(("z",), (at,))[0]
        mb.rearm_zs("z", at)
        # Only now the offsets: these words were stored after this rank's
        # first re-armed them in this launch.
        adds = mb.poll_mixed(("add",), (src + col * 0,))[0]
        total = gl.sum(values + adds, axis=0)
        gl.store(out + task * SLICE + gl.arange(0, SLICE, gl.SliceLayout(0, L2)), total)


def _values(rank: int, launch: int) -> tuple[torch.Tensor, int]:
    # Never all ones, which a zero-sentinel word stores as another NaN, and
    # small enough that 8 ranks' sums fit an int32.
    g = torch.Generator().manual_seed(1000 * launch + rank)
    x = torch.randint(-(2**27), 2**27, (int(N),), generator=g, dtype=torch.int32)
    offset = int(torch.randint(1, 2**20, (1,), generator=g))
    return x, offset


def _fixed_worker(rank: int, init_method: str, world: int, at_base: bool) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=300),
    )
    try:
        device = torch.device(f"cuda:{rank}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, rank, device)
        plan = fixed_peer_plan(world)
        # Zero-sentinel words need a zero buffer; nothing clears it later.
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        inputs = [_values(rank, k) for k in range(LAUNCHES)]
        xs = [x.to(device) for x, _ in inputs]
        offsets = [
            torch.full((1,), a, dtype=torch.int32, device=device) for _, a in inputs
        ]
        outs = [
            torch.empty(int(N), dtype=torch.int32, device=device)
            for _ in range(LAUNCHES)
        ]
        steps = [
            torch.full((1,), k + 1, dtype=torch.int32, device=device)
            for k in range(LAUNCHES)
        ]
        group.finish_prepare()
        for k in range(LAUNCHES):
            fixed_peer_kernel[(plan.grid,)](
                scratch,
                steps[k],
                group.bases,
                xs[k],
                offsets[k],
                outs[k],
                plan.key,
                rank,
                at_base,
                num_warps=1,
                **_extern.extern_compile_options(),
            )
        torch.cuda.synchronize()
        for k in range(LAUNCHES):
            want = torch.zeros(int(N), dtype=torch.int32)
            for r in range(world):
                x, a = _values(r, k)
                want += x + a
            assert torch.equal(outs[k].cpu(), want), f"launch {k}"
        # The values' readers zeroed them; the offsets wait for the next
        # launch's first, which zeroes them before any rank stores them.
        words = scratch.view(torch.int32).cpu()
        z = 2 * plan.offset("z")
        assert not words[z : z + world * int(N)].any()
        last = torch.tensor([_values(r, LAUNCHES - 1)[1] for r in range(world)])
        got = words[2 * plan.offset("add") :][:world]
        assert torch.equal(got, ~last.to(torch.int32))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("at_base", [False, True], ids=["store", "at_base"])
@pytest.mark.parametrize("world", [2, 8], ids=["world2", "world8"])
def test_a_fixed_peer_region_hands_off_once_a_launch_across_launches(
    world: int, at_base: bool
):
    """Back-to-back launches with new values each time: every launch's sums
    are its own, with one copy of the zero-sentinel words on each rank."""
    _spawn(_fixed_worker, world, at_base)


def flag_peer_plan(world: int, loop: bool) -> Plan:
    # :func:`peer_plan` with plain words, published by a flag a task.
    return Plan(
        grid=2 * TASKS,
        stages=(
            Stage("push", TASKS, 0, writes=("part", "flag")),
            Stage("sum", TASKS, TASKS, reads=("part", "flag")),
        ),
        regions=(("part", world * int(N) // 2), ("flag", world * TASKS)),
        rows=1,
        chain=1,
        world=world,
        peers=("part", "flag"),
        flags=("flag",),
        flag_poll_loop=loop,
    )


@gluon.jit
def flag_peer_kernel(
    scratch, step, bases, x, out, PLAN: gl.constexpr, RANK: gl.constexpr
):
    W: gl.constexpr = schedule.world(PLAN)
    PER_RANK: gl.constexpr = N // SLICE  # flags
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, W)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    i = gl.arange(0, SLICE, mailbox.lane_layout(gl.num_warps()))
    task, active = schedule.stage_task(PLAN, "push")
    if active:
        e = task * SLICE + i
        value = gl.load(x + e)
        for p in gl.static_range(W):
            mb.store_words_peer("part", p, RANK * N + e, value)
        mb.raise_flag_peers("flag", RANK * PER_RANK + task)
    task, active = schedule.stage_task(PLAN, "sum")
    if active:
        mb.poll_flags("flag", gl.minimum(i, W - 1) * PER_RANK + task)
        gl.barrier()
        e = task * SLICE + i
        total = mb.load_words("part", e).to(gl.float32, bitcast=True)
        for p in gl.static_range(1, W):
            total += mb.load_words("part", p * N + e).to(gl.float32, bitcast=True)
        gl.store(out + e, total)


def _flag_worker(rank: int, init_method: str, world: int, loop: bool) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=300),
    )
    try:
        device = torch.device(f"cuda:{rank}")
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, rank, device)
        plan = flag_peer_plan(world, loop)
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        xs = [_inputs(rank, k).to(device) for k in range(LAUNCHES)]
        outs = [torch.empty(int(N), device=device) for _ in range(LAUNCHES)]
        steps = [
            torch.full((1,), k + 1, dtype=torch.int32, device=device)
            for k in range(LAUNCHES)
        ]
        group.finish_prepare()
        for k in range(LAUNCHES):
            flag_peer_kernel[(plan.grid,)](
                scratch,
                steps[k],
                group.bases,
                xs[k],
                outs[k],
                plan.key,
                rank,
                num_warps=1,
                **_extern.extern_compile_options(),
            )
        torch.cuda.synchronize()
        for k in range(LAUNCHES):
            want = _inputs(0, k)
            for r in range(1, world):
                want = want + _inputs(r, k)
            assert torch.equal(outs[k].cpu(), want), f"launch {k}"
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("loop", [False, True], ids=["atomic_poll", "loop"])
@pytest.mark.parametrize("world", [2, 8], ids=["world2", "world8"])
def test_peer_flags_publish_every_ranks_words_across_launches(world: int, loop: bool):
    """Plain words in a peer region, read after a wait for every rank's flag
    with each of the two flag polls (``Plan.flag_poll_loop``): every launch
    sums the words of its own."""
    _spawn(_flag_worker, world, loop)
