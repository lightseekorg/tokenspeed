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
"""The GLM-5.3 head launch against the regular path's math."""

from __future__ import annotations

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import assert_no_triton_compile, file_rendezvous, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.model.glm5.monokernel import (  # noqa: E402
    Glm5LaunchState,
    glm5_head_compile,
    glm5_head_decode,
    prepare_glm5_head,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (  # noqa: E402
    dims,
    head,
    tag,
)

WORLD, HIDDEN, SHARD = 8, 6144, 19360


def _rmsnorm(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    a = a.float()
    scale = torch.rsqrt((a * a).mean(-1, keepdim=True) + dims.RMS_EPS)
    return (a * scale * w.float()).bfloat16()


class _Launcher:
    """One rank's head launches: the group, the state and random weights."""

    def __init__(self, rank: int):
        self.rank, self.device = rank, torch.device(f"cuda:{rank}")
        self.part = prepare_glm5_head(
            vocab_rows=SHARD, hidden=HIDDEN, norm_eps=dims.RMS_EPS, world=WORLD
        )
        ctx = get_or_create_context(heap_size=16 << 20)
        self.group = IrisGroup(ctx, dist.group.WORLD, rank, self.device)
        self.state = Glm5LaunchState(
            part="head",
            heap_words=ctx.zeros((self.part.sizes.heap_words,), dtype=torch.int64),
            local_words=torch.zeros(0, dtype=torch.int64, device=self.device),
            counts=torch.zeros(1, dtype=torch.int32, device=self.device),
            bases=self.group.bases,
            rank=rank,
        )
        self.group.finish_prepare()
        self.own = torch.Generator(self.device).manual_seed(rank)
        self.every = torch.Generator(self.device).manual_seed(100)
        self.norm = (1 + self.shared(HIDDEN) / 8).bfloat16()
        self.head = torch.randn(SHARD, HIDDEN, generator=self.own, device=self.device)
        self.head = (self.head / 32).bfloat16()

    def shared(self, *shape: int) -> torch.Tensor:
        """Normal values, the same on every rank."""
        return torch.randn(*shape, generator=self.every, device=self.device)

    def rows(self, rows: int) -> torch.Tensor:
        scale = torch.logspace(-1, 2, rows, device=self.device)[:, None]
        return (self.shared(rows, HIDDEN) * scale).bfloat16()

    def sparse_head(self) -> torch.Tensor:
        """A head whose rows have two weights of 1/4, 1/2 or 1, so that a logit's
        FP32 sum is exact in any order. Few column pairs: every logit has
        many equals, on every rank."""
        columns = torch.randint(
            0, 16, (SHARD, 2), generator=self.own, device=self.device
        )
        columns[:, 1] += 16
        values = torch.randint(
            -2, 1, (SHARD, 2), generator=self.own, device=self.device
        )
        weights = torch.zeros(SHARD, HIDDEN, device=self.device)
        weights.scatter_(1, columns * (HIDDEN // 32), torch.exp2(values.float()))
        return weights.bfloat16()

    def operands(self, a: torch.Tensor) -> tuple[torch.Tensor, ...]:
        tokens = torch.full((a.shape[0],), -7, dtype=torch.int64, device=self.device)
        return self.norm, self.head, a, torch.full_like(a, 3), tokens

    def launch(self, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        operands = self.operands(a)
        glm5_head_decode(self.part, self.state, *operands)
        torch.cuda.synchronize()
        return operands[-2:]

    def logits(self, normed: torch.Tensor) -> torch.Tensor:
        """FP64 logits ``[rows, vocabulary]`` of BF16 rows, on every rank."""
        shard = (normed.double() @ self.head.double().T).cpu()
        shards = [torch.empty_like(shard) for _ in range(WORLD)]
        dist.all_gather(shards, shard)
        return torch.cat(shards, dim=1)


def _rank_worker(rank: int, init_method: str, body, args: tuple) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=300),
    )
    try:
        body(_Launcher(rank), *args)
    finally:
        dist.destroy_process_group()


def _on_every_rank(body, *args) -> None:
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(_rank_worker, args=(init_method, body, args), nprocs=WORLD)


def _launch_random_heads(rank: _Launcher) -> None:
    for rows in rank.part.rows:
        for _ in range(8):
            a = rank.rows(rows)
            normed, tokens = rank.launch(a)
            assert torch.equal(normed, _rmsnorm(a, rank.norm))
            exact = rank.logits(normed)
            size = normed.double().norm(dim=1).cpu() * float(
                rank.head.double().norm(dim=1).max()
            )
            best = exact.max(dim=1).values
            got = exact.gather(1, tokens.cpu()[:, None])[:, 0]
            # Half a BF16 step of each of the two logits, and the FP32 sums.
            assert (best - got <= best.abs() * 2**-8 * 2 + size * 2**-20).all()


def test_tokens_have_the_largest_logit():
    """Dense random heads: a token's exact logit is the largest one but for
    the rounding, and the normed rows are the regular norm's bits."""
    _on_every_rank(_launch_random_heads)


def _launch_exact_heads(rank: _Launcher) -> None:
    rank.head = rank.sparse_head()
    for rows in rank.part.rows:
        for sign in (1, -1, 0):
            a = rank.rows(rows)
            if sign:
                a = a.abs() * sign  # -1: every logit is negative
            else:
                a = torch.zeros_like(a)
                a[:, 0] = 1  # most logits are zero, of either sign
                rank.head[::2] *= -1
            normed, tokens = rank.launch(a)
            exact = rank.logits(normed).bfloat16().float()
            best = exact.max(dim=1, keepdim=True).values
            assert ((exact == best).sum(dim=1) > WORLD).all()
            lowest = (exact == best).int().argmax(dim=1)
            assert torch.equal(tokens.cpu(), lowest), (rows, sign)


def test_the_lowest_of_equal_logits_wins():
    """Logits whose sums are exact: the token is the lowest of the largest BF16
    logit, over all ranks, also where all are negative or zero."""
    _on_every_rank(_launch_exact_heads)


def _launch_nan_rows(rank: _Launcher) -> None:
    for rows in rank.part.rows:
        a = rank.rows(rows)
        want = rank.launch(a)[1]
        for bad in range(rows):
            broken = a.clone()
            broken[bad, HIDDEN - 1] = float("nan")
            tokens = rank.launch(broken)[1]
            others = torch.arange(rows, device=rank.device) != bad
            assert int(tokens[bad]) == -1
            assert torch.equal(tokens[others], want[others])


def test_a_nan_row_gives_no_token():
    """As the regular argmax: -1 for the row, and the other rows keep theirs."""
    _on_every_rank(_launch_nan_rows)


def _compile_then_launch(rank: _Launcher) -> None:
    inputs = {rows: rank.rows(rows) for rows in rank.part.rows}
    for a in inputs.values():
        operands = rank.operands(a)
        glm5_head_compile(rank.part, rank.state, *operands)
        assert (operands[-2] == 3).all() and (operands[-1] == -7).all()
        assert not rank.state.counts.any() and not rank.state.heap_words.any()
    dist.barrier()
    with assert_no_triton_compile(head.gluon_glm5_head_gfx950):
        want = {rows: rank.launch(a) for rows, a in inputs.items()}
        assert int(rank.state.counts[0]) == len(inputs)
        # Across the wrap of the launch counter, from words of other launches.
        rank.state.counts.fill_(tag.COUNTS - 2 - 2**32)
        dist.barrier()
        for launch in range(4):
            for rows, a in inputs.items():
                assert all(map(torch.equal, rank.launch(a), want[rows])), launch
        assert int(rank.state.counts[0]) == 4 * len(inputs) - 2


def test_launches_compile_nothing_and_count_past_the_wrap():
    """After the compile-only entry, which runs nothing, the launches compile
    nothing, and they keep their results where the counter starts over."""
    _on_every_rank(_compile_then_launch)
