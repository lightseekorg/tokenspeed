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
"""The launches of a GLM-5.3 layer, whole and from the attention's core on,
each against the two launches that it joins."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from typing import NamedTuple

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import assert_no_triton_compile, file_rendezvous, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

import glm5_attention_reference as attention_ref  # noqa: E402
import glm5_ffn_testing as ffn_ref  # noqa: E402
from guarded_memory import GuardedMemory  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (  # noqa: E402
    attn_words,
    dims,
    ffn_input,
    ffn_layer,
    layer,
)

GROUPS = {"tp8": dims.GLM53_TP8, "tp4": dims.GLM53_TP4}
H = dims.GLM53_TP8.hidden
# The rows of a launch: the requests, and the tokens of each.
Shape = tuple[int, int]


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


class _Kind(NamedTuple):
    """A joined launch."""

    kernel: Callable
    plan: Callable
    launch: Callable
    compile: Callable


KINDS = {
    "whole": _Kind(
        layer.gluon_glm5_layer_gfx950,
        layer.layer_plan,
        layer.launch_gluon_glm5_layer_gfx950,
        layer.compile_gluon_glm5_layer_gfx950,
    ),
    "back": _Kind(
        layer.gluon_glm5_layer_back_gfx950,
        layer.layer_back_plan,
        layer.launch_gluon_glm5_layer_back_gfx950,
        layer.compile_gluon_glm5_layer_back_gfx950,
    ),
}


class _Rank:
    """One rank's joined launch of a kind, and the separate launches of its
    two halves, each with launch counters and words of its own."""

    def __init__(self, rank: int, kind: str, d: dims.Dims):
        self.rank, self.device = rank, torch.device(f"cuda:{rank}")
        self.kind, self.dims = KINDS[kind], d
        # The largest launch that is served.
        self.largest: Shape = (2, 6) if d.world == 8 else (2, 4)
        heap = get_or_create_context(heap_size=256 << 20)
        self.group = IrisGroup(heap, dist.group.WORLD, rank, self.device)
        self.attention = attention_ref.Launcher(rank, self.group, heap, d)
        self.ffn_words = heap.zeros((ffn_layer.word_table(d).words,), dtype=torch.int64)
        # The word before the launch's own is for _receive_too_early to count in.
        words = heap.zeros((64 + layer.word_table(d).words,), dtype=torch.int64)
        self.early, self.words = words[63], words[64:]
        self.group.finish_prepare()
        self.ffn_counts = self._zeros(dims.GRID, torch.int32)
        self.counts = self._zeros(dims.GRID, torch.int32)
        plan = self.kind.plan(d, 4, 4)
        self.local_words = self._zeros(attn_words.buffer_words(plan), torch.int64)
        self.attention_layer = attention_ref.Layer.random(rank, self.device, d)
        # The absorbed query of a launch from the core on, for a row count.
        self.queries = (
            {rows: self._query(rows) for rows in (4, 6, 8, 12)}
            if kind == "back"
            else None
        )

    def _zeros(self, count: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(count, dtype=dtype, device=self.device)

    def _query(self, rows: int) -> torch.Tensor:
        """Finite E4M3 codes of either sign, up to 11."""
        g = torch.Generator(self.device).manual_seed(rows)
        shape = (rows, self.dims.attn // 256, 576)
        code = torch.randint(0, 89, shape, generator=g, device=self.device)
        sign = torch.randint(0, 2, shape, generator=g, device=self.device)
        return (code + 128 * sign).to(torch.uint8).view(torch.float8_e4m3fn)

    def ffn_layer(self, seed: int) -> ffn_ref.Layer:
        return ffn_ref.random_layer(self.rank, seed, 60, self.device, self.dims)

    def batch(self, shape: Shape, seed: int) -> attention_ref.Batch:
        requests, chain = shape
        rows = requests * chain
        g = torch.Generator(self.device).manual_seed(seed)
        x = (4 * torch.randn(rows, H, generator=g, device=self.device)).bfloat16()
        return attention_ref.make_batch(
            x, (3_000, 700, 2_100)[:requests], chain, seed=seed
        )

    def separate(self, ffn: ffn_ref.Layer, batch, cache, middle, out) -> None:
        """The attention launch, then the FFN launch."""
        weights = self.attention_layer
        if self.queries is None:
            self.attention.launch(weights, batch, cache, self.attention.table, middle)
        else:
            query = self.queries[batch.rows]
            self.attention.launch_back(weights, batch, query, cache, middle)
        ffn_layer.launch_gluon_glm5_ffn_gfx950(
            ffn_layer.ffn_plan(self.dims, batch.rows), self.ffn_words, self.ffn_counts,
            self.group.bases, self.rank, middle, out, ffn.norm, ffn.gate, ffn.bias,
            ffn.kernel_experts, None, None,
        )  # fmt: skip

    def joined(self, ffn: ffn_ref.Layer, batch, cache, out, run: Callable) -> None:
        """``run``: ``kind.launch`` or ``kind.compile``."""
        weights = self.attention_layer
        first = (
            batch.x, weights.in_norm, *weights.qkv, weights.q_norm, weights.kv_norm,
            *weights.q_b, weights.w_kc, cache, batch.locs, batch.positions,
            self.attention.table,
        )  # fmt: skip
        core = (
            cache, batch.slots, batch.lens, batch.locs, weights.w_vc, weights.qkv[0],
        )  # fmt: skip
        norms = dict(
            input_eps=attention_ref.INPUT_EPS, latent_eps=attention_ref.LATENT_EPS
        )
        if self.queries is not None:
            first, norms = self.queries[batch.rows], {}
        run(
            self.kind.plan(self.dims, batch.rows, batch.chain),
            (self.local_words, self.words, self.counts, self.group.bases),
            (first, core, (batch.x, *weights.o, out)),
            (ffn.norm, ffn.gate, ffn.bias, ffn.kernel_experts),
            None,
            None,
            rank=self.rank,
            softmax_scale=attention_ref.SCALE,
            **norms,
        )

    def compile(self, ffn: ffn_ref.Layer, shapes: tuple[Shape, ...]) -> None:
        """Compile every launch of ``shapes`` on every rank: a launch
        polls for the other ranks' words and must not wait for a rank that
        compiles."""
        for shape in sorted(set(shapes)):
            batch = self.batch(shape, 1)
            self.joined(ffn, batch, batch.pool, batch.x, self.kind.compile)
        dist.barrier()

    def expected(self, ffn: ffn_ref.Layer, batch):
        """Output rows and cache of the two launches."""
        cache, middle, out = batch.pool.clone(), batch.x.clone(), batch.x.clone()
        self.separate(ffn, batch, cache, middle, out)
        torch.cuda.synchronize()
        return out, cache


def _rank_worker(
    rank: int, init_method: str, d: dims.Dims, body: Callable, kind: str
) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=d.world,
        timeout=timedelta(seconds=300),
    )
    try:
        body(_Rank(rank, kind, d))
    finally:
        dist.destroy_process_group()


def _on_every_rank(d: dims.Dims, body: Callable, kind: str) -> None:
    if torch.cuda.device_count() < d.world:
        pytest.skip(f"requires {d.world} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(_rank_worker, args=(init_method, d, body, kind), nprocs=d.world)


# Each launch once, and each number of ranks.
each_kind = pytest.mark.parametrize(
    "kind, d", (("whole", GROUPS["tp8"]), ("back", GROUPS["tp4"])), ids=("tp8", "tp4")
)


def _off_boundary(values: torch.Tensor) -> torch.Tensor:
    """``values`` one element past a 16-byte boundary, as in a slice of a
    larger batch."""
    room = torch.empty(values.numel() + 1, dtype=values.dtype, device=values.device)
    moved = room[1:].view(values.shape).copy_(values)
    assert values.data_ptr() % 16 == 0 and moved.data_ptr() % 16
    return moved


def _launch_off_boundary(rank: _Rank) -> None:
    ffn, batch = rank.ffn_layer(2), rank.batch((1, 4), 2)
    expected, expected_cache = rank.expected(ffn, batch)
    rank.compile(ffn, ((1, 4),))
    names = ("slots", "lens", "locs", "positions")
    moved = {name: _off_boundary(getattr(batch, name)) for name in names}
    cache, out = batch.pool.clone(), torch.zeros_like(batch.x)
    with assert_no_triton_compile(rank.kind.kernel):
        rank.joined(ffn, replace(batch, **moved), cache, out, rank.kind.launch)
    torch.cuda.synchronize()
    assert torch.equal(_bits(out), _bits(expected))
    assert torch.equal(_bits(cache), _bits(expected_cache))


@each_kind
def test_operands_off_a_16_byte_boundary_compile_nothing(kind, d):
    """Triton keys a kernel on whether a tensor starts on a 16-byte boundary,
    and the compile entry sees tensors that do. A batch whose rows start
    elsewhere must not compile the launch again, and gives the same bits."""
    _on_every_rank(d, _launch_off_boundary, kind)


# The rows of a chain of launches, by the ranks, as far as they are served: both
# copies of the words serve every order of them, and the length is odd.
CHAINS = {
    8: (
        *((1, 6), (1, 4), (1, 6), (2, 4), (2, 6), (3, 4), (1, 6), (1, 4), (1, 4)),
        *((2, 6), (2, 4), (1, 6), (1, 6), (3, 4), (2, 4)),
    ),
    4: ((1, 6), (1, 4), (1, 6), (2, 4), (1, 6), (1, 4), (1, 4), (2, 4), (2, 4)),
}


def _run_chain(rank: _Rank) -> None:
    # Three FFN layers: the launch before last, which used the same copy of the
    # words, had other weights and another input.
    ffns = [rank.ffn_layer(seed) for seed in (6, 7, 8)]
    shapes = CHAINS[rank.dims.world]
    rank.compile(ffns[0], shapes)
    batches = [rank.batch(shape, 20 + k) for k, shape in enumerate(shapes)]
    counts = [batch.rows for batch in batches]
    caches = [batch.pool.clone() for batch in batches]
    state = torch.zeros(
        (len(shapes) + 1, dims.MAX_ROWS, H), dtype=torch.bfloat16, device=rank.device
    )
    skew = torch.Generator().manual_seed(rank.rank)
    launch = rank.kind.launch

    def chain(pause: bool) -> None:
        for k, rows in enumerate(counts):
            if pause:
                time.sleep(float(torch.rand((), generator=skew)) / 500)
            batch = replace(batches[k], x=state[k, :rows])
            rank.joined(ffns[k % 3], batch, caches[k], state[k + 1, :rows], launch)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        chain(False)
    generator = torch.Generator(rank.device).manual_seed(9)
    for trial in range(6):
        state.copy_(4 * torch.randn(state.shape, generator=generator, device=rank.device))  # fmt: skip
        fresh = state.clone()
        for cache, batch in zip(caches, batches, strict=True):
            cache.copy_(batch.pool)
        if trial % 2:
            chain(True)
        else:
            graph.replay()
        torch.cuda.synchronize()
        for k, rows in enumerate(counts):
            # The rows that this launch took: the last one's, or fresh ones
            # where that had fewer.
            x = fresh[k].clone()
            if k:
                x[: counts[k - 1]] = state[k, : counts[k - 1]]
            out, cache = rank.expected(ffns[k % 3], replace(batches[k], x=x[:rows]))
            assert torch.equal(_bits(state[k + 1, :rows]), _bits(out)), (trial, k)
            assert torch.equal(_bits(caches[k]), _bits(cache)), (trial, k)


@pytest.mark.parametrize("d", GROUPS.values(), ids=GROUPS)
@pytest.mark.parametrize("kind", KINDS)
def test_chained_launches_equal_the_two_launches(kind, d):
    """Launches whose input is the last launch's output, with row counts that
    change from launch to launch, as replays of one captured graph and from
    ranks that start at different times: the output rows and the cache have
    the bits of the attention launch followed by the FFN launch. The separate
    launches run in between, on their own state."""
    _on_every_rank(d, _run_chain, kind)


_receive = ffn_input.receive


@gluon.jit
def _receive_too_early(mb, wbuf, XQ, lds, R: gl.constexpr, H: gl.constexpr, EARLY: gl.constexpr):  # fmt: skip
    """``ffn_input.receive``. In a joined launch it never waits for a row's last
    word before it loads the row through the caches, and it counts the CTAs that
    come here before that word of the last row."""
    if schedule.has_stage(mb.plan, "o"):
        WORDS: gl.constexpr = (
            H // ffn_input.PIECE * (ffn_input.CODE_WORDS + ffn_input.EXPONENT_WORDS)
        )
        last = XQ + (R - 1) * ffn_input.row_words(H) + WORDS - 1
        early = gl.load(wbuf + last) == 0
        gl.atomic_add(wbuf - 1, early.to(gl.int64), sem="relaxed", scope="gpu")
        _receive(mb, wbuf, XQ, lds, R, H, False)
    else:
        _receive(mb, wbuf, XQ, lds, R, H, EARLY)


def _launch_with_early_reads(rank: _Rank) -> None:
    # Before this process compiles a kernel.
    ffn_input.receive = _receive_too_early
    ffns = [rank.ffn_layer(seed) for seed in (14, 15)]
    shapes = (1, 6), rank.largest
    rank.compile(ffns[0], shapes)
    for k, shape in enumerate((*shapes, *reversed(shapes))):
        batch = rank.batch(shape, 80 + k)
        want, keys = rank.expected(ffns[k % 2], batch)
        out = torch.zeros_like(batch.x)
        rank.early.zero_()
        rank.joined(ffns[k % 2], batch, batch.pool, out, rank.kind.launch)
        torch.cuda.synchronize()
        assert rank.early > 0, k
        assert torch.equal(_bits(out), _bits(want)), k
        assert torch.equal(_bits(batch.pool), _bits(keys)), k


@each_kind
def test_rows_loaded_too_early_are_read_again(kind, d):
    """Zeros that a CTA loads through the caches stay there for the CTAs that
    share them. Here every CTA loads the FFN's rows as soon as it can, which is
    long before the attention gives them, and has to wait for the words past the
    caches: the bits are those of the two launches."""
    _on_every_rank(d, _launch_with_early_reads, kind)


def _launch_guarded(rank: _Rank) -> None:
    ffn = rank.ffn_layer(11)
    shapes = (1, 4), (1, 6), rank.largest
    rank.compile(ffn, shapes)
    batches = [rank.batch(shape, 60 + k) for k, shape in enumerate(shapes)]
    wants = [rank.expected(ffn, batch) for batch in batches]
    for place in ("end", "start"):
        guard = GuardedMemory(rank.device, place=place)
        rank.attention_layer = guard.copy(rank.attention_layer)
        rank.attention.table = guard.copy(rank.attention.table)
        rank.counts, rank.local_words = guard.copy((rank.counts, rank.local_words))
        rank.queries = guard.copy(rank.queries)
        edge = replace(
            ffn,
            **{
                name: guard.copy(getattr(ffn, name))
                for name in ("norm", "gate", "bias", "kernel_experts")
            },
        )
        for batch, (want, keys) in zip(batches, wants, strict=True):
            tight, out = guard.copy(batch), guard.copy(torch.zeros_like(batch.x))
            # Both copies of the words.
            for _ in range(2):
                rank.joined(edge, tight, tight.pool, out.zero_(), rank.kind.launch)
                torch.cuda.synchronize()
                assert torch.equal(_bits(out), _bits(want)), (place, batch.rows)
                assert torch.equal(_bits(tight.pool), _bits(keys)), (place, batch.rows)


@each_kind
def test_no_access_leaves_an_operand(kind, d):
    """Every operand but the peer words, which lie on the group's shared heap,
    at the end and at the start of a mapping: an access outside of it faults,
    also when the kernel drops the value."""
    _on_every_rank(d, _launch_guarded, kind)


def _launch_bad_rows(rank: _Rank) -> None:
    ffn = rank.ffn_layer(13)
    rank.compile(ffn, (rank.largest,))
    # NaNs of all-one bits, whose words would be zero when complemented, NaNs
    # and infinities. A row attends the rows of its request before it.
    batch = rank.batch(rank.largest, 82)
    bad = batch.chain - 1, batch.rows - 2, batch.rows - 1
    batch.x[bad[0]] = torch.tensor(-1, dtype=torch.int16).view(torch.bfloat16)
    batch.x[bad[1]] = float("nan")
    batch.x[bad[2]] = float("inf")
    out, cache = rank.expected(ffn, batch)
    got = torch.zeros_like(batch.x)
    fine = [r for r in range(batch.rows) if r not in bad]
    for _ in range(2):  # both copies of the words
        rank.joined(ffn, batch, batch.pool, got.zero_(), rank.kind.launch)
        torch.cuda.synchronize()
        assert got[fine].isfinite().all()
        assert torch.equal(_bits(got[fine]), _bits(out[fine]))
        assert not got[list(bad)].isfinite().any()
        assert torch.equal(_bits(batch.pool), _bits(cache))


@each_kind
def test_rows_that_are_not_finite_leave_the_others_alone(kind, d):
    """The launch ends, a broken row has no finite value, and the others and
    the cache have the bits of the two launches."""
    _on_every_rank(d, _launch_bad_rows, kind)
