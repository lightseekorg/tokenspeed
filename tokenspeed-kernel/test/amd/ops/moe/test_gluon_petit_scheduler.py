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

"""Check Stage 2 work assignment across the registered Gluon Petit profiles."""

import pytest
import torch
from tokenspeed_kernel.ops.moe.gluon import _PROFILES, _megamoe_config
from tokenspeed_kernel.thirdparty.gluon_petit import load_petit_kernel

load_petit_kernel()

from lib.moe.rocm.mega_moe import _MegaMoESolution
from lib.moe.rocm.mega_moe.scheduler import SchedulerState
from tokenspeed_kernel._triton import gl as l
from tokenspeed_kernel._triton import gluon as g

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"),
    reason="requires GFX950",
)


@g.jit
def _stage2_work(counts, bases, output, scheduler: l.constexpr):
    ticket = l.program_id(0).to(l.uint32)
    lane = l.arange(0, 64, layout=l.BlockedLayout([1], [64], [1], [0]))
    metadata = ()
    groups: l.constexpr = scheduler.kNumExpertsPerLane
    for i in l.static_range(groups):
        tokens = l.load(counts + i * 64 + lane).to(l.uint32)
        starts = l.load(bases + i * 64 + lane).to(l.uint32)
        metadata += ((tokens, starts),)
    state = SchedulerState(None, metadata)
    valid, work = scheduler.GetStage2Work(state, lane, ticket)
    if valid:
        row = output + ticket * 5
        l.store(row, work.expert_idx)
        l.store(row + 1, work.pool_block)
        l.store(row + 2, work.pool_row)
        l.store(row + 3, work.work_m)
        l.store(row + 4, work.tile)


@pytest.mark.parametrize(
    "profile,world_size",
    [
        pytest.param(profile, size, id=f"{profile.name}-ep{size}")
        for profile in _PROFILES
        for size in sorted(profile.world_sizes)
    ],
)
@pytest.mark.parametrize("empty", [False, True], ids=["mixed", "empty"])
def test_stage2_schedule_covers_each_tile_once(profile, world_size, empty):
    config = _megamoe_config(profile, world_size, 1024)
    solution = _MegaMoESolution(config._solution_id_for_tokens(224))
    _, stage2, _ = solution.Kernels(True, *solution.Stage1Tile(224), True)
    scheduler = stage2.Scheduler
    block_size = scheduler.kSortedTokenBlock
    tiles = scheduler.kLinear2Tiles
    counts = [0] * (64 * scheduler.kNumExpertsPerLane)
    if not empty:
        # Leave gaps, vary the base block, and end with a one-row tail.
        counts[0] = 1
        counts[2] = world_size * 224 - 1
        counts[4] = block_size
        counts[scheduler.kNumExpertsPerRank - 1] = 2 * block_size + 1

    bases, expected = [], []
    block = 0
    for expert, count in enumerate(counts):
        bases.append(block)
        for start in range(0, count, block_size):
            rows = min(block_size, count - start)
            for tile in range(tiles):
                expected.append([expert, block, block * block_size, rows, tile])
            block += 1

    # One extra ticket must terminate without writing a work item.
    tickets = len(expected) + 1
    out = torch.full((tickets, 5), -1, dtype=torch.int32, device="cuda")
    _stage2_work[(tickets,)](
        torch.tensor(counts, dtype=torch.int32, device="cuda"),
        torch.tensor(bases, dtype=torch.int32, device="cuda"),
        out,
        scheduler,
        num_warps=1,
    )
    work = out.tolist()
    assert work[-1] == [-1] * 5
    assert sorted(work[:-1]) == expected
    if not empty:
        # The first group of column tiles for a busy expert spans row blocks.
        first = bases[2] * tiles
        assert len({row[1] for row in work[first : first + tiles]}) > 1
