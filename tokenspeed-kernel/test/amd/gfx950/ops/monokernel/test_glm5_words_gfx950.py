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

"""The launch counter and the alternating words of the GLM-5.3 launches.

One launch sums a value of every rank over a one-hop push, twice: through
alternating zero-sentinel words (``glm5/words.py``) and through tagged pairs.
The tag, and the copy that both use, come from the CTAs' own launch counters
(``glm5/tag.py``). Launches follow each other without a host sync, with new
inputs, other row counts and other delays on every rank each time, so a rank
starts its next launch while a slower rank still reads this one.

A poll stays one instruction for all lanes of a wave, also where one of them
stores the word.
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
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (  # noqa: E402
    dims,
    tag,
    words,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage  # noqa: E402

GRID = gl.constexpr(dims.GRID)
ROW = gl.constexpr(4)  # words of a row that a CTA owns
WORDS = gl.constexpr(dims.MAX_ROWS * 4)  # words of a CTA at the most rows
LAUNCHES = 41  # odd: a parity taken from the host would drift
ROWS = (12, 4, 8, 6, 5)


def _tables(world: int) -> tuple[Plan, words.WordTable]:
    n = int(GRID) * world * int(WORDS)
    plan = Plan(
        grid=int(GRID),
        stages=(
            Stage("push", int(GRID), 0, writes=("part",)),
            Stage("sum", int(GRID), 0, reads=("part",)),
        ),
        regions=(("part", 2 * n),),
        rows=1,
        chain=1,
        world=world,
        peers=("part",),
    )
    return plan, words.WordTable((("other", 100), ("part", n)))


@gluon.jit
def _exchange_kernel(scratch, wbuf, counts, bases, delay, x, out, rows, first, stride, PLAN: gl.constexpr, RANK: gl.constexpr, W: gl.constexpr,):  # fmt: skip
    """Wave ``p`` sends to rank ``p`` and reads what rank ``p`` sent."""
    NW: gl.constexpr = gl.num_warps()
    t = gl.program_id(0)
    count = tag.load_count(counts)
    copy = tag.copy_of(count)
    peers = mailbox.load_peers(bases, RANK, copy, W)
    mb = mailbox.Mailbox(scratch, tag.tag_of(count), PLAN, None, peers)
    L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [NW, 1], [1, 0])
    p = gl.arange(0, NW, gl.SliceLayout(1, L))[:, None]
    i = gl.arange(0, 64, gl.SliceLayout(0, L))[None, :]
    live = (i < rows * ROW) & (p < W)
    e = gl.minimum(i, rows * ROW - 1)
    src = gl.minimum(p, W - 1)
    # Reads that the compiler must keep: this rank runs late by them.
    late = gl.zeros([NW, 64], gl.int64, L)
    for _ in range(gl.load(delay)):
        late += gl.load(x + (p + i) * 0, cache_modifier=".cv")
    value = gl.load(x + t * WORDS + e + p * 0) + (late & 0)
    # The launch before can have had more rows: clear the words of all of them.
    every = gl.minimum(i, WORDS - 1)
    other = first + (1 - copy) * stride + (t * W + src) * WORDS + every
    words.clear(wbuf, other, (i < WORDS) & (p < W))
    _extern.wait_vmem()
    gl.barrier()
    to = (t * W + RANK) * WORDS + e + p * 0
    ptrs = peers.translate_lanes(wbuf + first + copy * stride + to, src + i * 0)
    words.store(ptrs, value, live, "sys")
    pair = mb.scratch + mb._pair_base("part") + 2 * to
    ptrs = peers.translate_lanes(pair, src + i * 0)
    mailbox._put(ptrs, (value & 0xFFFFFFFF).to(gl.int32), mb.tag, live, "sys")
    mailbox._put(ptrs + 1, (value >> 32).to(gl.int32), mb.tag, live, "sys")
    at = (t * W + src) * WORDS + e
    lane = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    spin = (lane // 64 < W).to(gl.int32)
    got = words.poll(mb, wbuf, (first + copy * stride + at,), spin, "sys")[0]
    lo, hi = mb.poll_many_waves(("part", "part"), (2 * at, 2 * at + 1), spin)
    pairs = (lo.to(gl.int64) & 0xFFFFFFFF) | (hi.to(gl.int64) << 32)
    o = gl.arange(0, 64, gl.SliceLayout(0, L))
    mask = o < rows * ROW
    total = gl.sum(gl.where(p < W, got, 0), 0)
    gl.store(out + t * WORDS + o, total, mask=mask)
    total = gl.sum(gl.where(p < W, pairs, 0), 0)
    gl.store(out + (GRID + t) * WORDS + o, total, mask=mask)
    tag.store_next(counts, count)


def _value(rank: int, launch: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(1000 * launch + rank)
    x = torch.randint(-(2**60), 2**60, (int(GRID) * int(WORDS),), generator=g)
    x[::7] = 0  # stored as all ones; a payload of -1 is not allowed
    return x


def _worker(rank: int, init_method: str, world: int) -> None:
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
        plan, table = _tables(world)
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        wbuf = ctx.zeros((table.words,), dtype=torch.int64)
        start = tag.COUNTS - 5  # the counter wraps in the sixth launch
        counts = torch.full((int(GRID),), start, dtype=torch.int64)
        counts = counts.to(torch.int32).to(device)
        xs = [_value(rank, k).to(device) for k in range(LAUNCHES)]
        outs = [
            torch.zeros(2 * int(GRID), int(WORDS), dtype=torch.int64, device=device)
            for _ in range(LAUNCHES)
        ]
        # Another rank is the slowest in every launch, by up to several times
        # a launch.
        delays = [
            torch.full((1,), 40 * ((rank * 5 + 3 * k) % world), dtype=torch.int32)
            for k in range(LAUNCHES)
        ]
        delays = [d.to(device) for d in delays]
        group.finish_prepare()
        for k in range(LAUNCHES):
            _exchange_kernel[(plan.grid,)](
                scratch, wbuf, counts, group.bases, delays[k], xs[k], outs[k],
                ROWS[k % len(ROWS)], table.offset("part"), table.copy_words("part"),
                plan.key, rank, world, num_warps=8,
                **_extern.extern_compile_options(),
            )  # fmt: skip
        torch.cuda.synchronize()
        for k in range(LAUNCHES):
            want = sum(_value(r, k) for r in range(world)).view(int(GRID), -1)
            want[:, ROWS[k % len(ROWS)] * int(ROW) :] = 0
            got = outs[k].cpu()
            assert torch.equal(got[: int(GRID)], want), f"words, launch {k}"
            assert torch.equal(got[int(GRID) :], want), f"pairs, launch {k}"
        after = torch.full((int(GRID),), (start + LAUNCHES) % tag.COUNTS)
        assert torch.equal(counts.cpu(), after.to(torch.int32))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 8], ids=["world2", "world8"])
def test_words_and_pairs_follow_the_launch_counter(world: int):
    """Every launch sums its own values, whichever rank is late, through an
    odd number of launches, changing row counts and the counter's wrap."""
    if torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(_worker, args=(init_method, world), nprocs=world, join=True)


@gluon.jit
def _own_word_kernel(wbuf, tag_at, x, out, PLAN: gl.constexpr):
    """Lane 0 stores a word, every lane waits for it, and lane 0 stores what
    came: LLVM can join the two stores by copying the poll between them."""
    NW: gl.constexpr = gl.num_warps()
    mb = mailbox.Mailbox(wbuf, gl.load(tag_at), PLAN, None, None)
    words.store(wbuf, gl.load(x), None, "gpu")
    every = gl.arange(0, 1, gl.BlockedLayout([1], [64], [NW], [0]))
    spin = gl.arange(0, 64 * NW, mailbox.lane_layout(NW)) * 0 + 1
    got = words.poll(mb, wbuf, (every,), spin, "gpu")[0]
    gl.store(out, gl.sum(got, axis=0))


def test_a_lane_that_stores_the_word_polls_with_its_wave():
    stages = (
        Stage("store", 1, 0, writes=("word",)),
        Stage("wait", 1, 0, reads=("word",)),
    )
    plan = Plan(grid=1, stages=stages, regions=(("word", 1),), rows=1, chain=1, world=1)
    wbuf = torch.zeros(1, dtype=torch.int64, device="cuda")
    tag_at = torch.ones(1, dtype=torch.int32, device="cuda")
    x = torch.full((1,), 41, dtype=torch.int64, device="cuda")
    out = torch.zeros_like(x)
    call = (wbuf, tag_at, x, out, plan.key)
    options = {"num_warps": 4, **_extern.extern_compile_options()}
    # The poll's time bound ends in the kernel's only trap. Counted before the
    # launch, which with two polls would stop only at that bound.
    compiled = _own_word_kernel.warmup(*call, grid=(1,), **options)
    assert compiled.asm["amdgcn"].count("s_trap 2") == 1
    _own_word_kernel[(1,)](*call, **options)
    assert out.item() == 41
