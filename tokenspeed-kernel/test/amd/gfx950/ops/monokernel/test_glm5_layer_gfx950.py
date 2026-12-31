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
# Requests and tokens a request of the rows of a launch.
SHAPES = {1: (1, 1), 4: (1, 4), 5: (1, 5), 6: (1, 6), 8: (2, 4), 12: (2, 6)}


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
            {rows: self._query(rows) for rows in SHAPES} if kind == "back" else None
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

    def batch(
        self, rows: int, seed: int, shape: tuple[int, int] | None = None
    ) -> attention_ref.Batch:
        requests, chain = shape or SHAPES[rows]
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

    def compile(self, ffn: ffn_ref.Layer, row_counts: tuple[int, ...]) -> None:
        """Compile every launch of ``row_counts`` on every rank: a launch
        polls for the other ranks' words and must not wait for a rank that
        compiles."""
        for rows in row_counts:
            batch = self.batch(rows, 1)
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


every_group = pytest.mark.parametrize("d", GROUPS.values(), ids=GROUPS)


def _compile_then_launch(rank: _Rank) -> None:
    ffn = rank.ffn_layer(1)
    batches = {rows: rank.batch(rows, rows) for rows in (4, 6)}
    for batch in batches.values():
        out = torch.full_like(batch.x, 3)
        rank.joined(ffn, batch, batch.pool, out, rank.kind.compile)
        assert (out == 3).all()
    assert not any(w.any() for w in (rank.counts, rank.words, rank.local_words))
    dist.barrier()
    with assert_no_triton_compile(rank.kind.kernel):
        for launches, rows in enumerate((4, 6, 4), 1):
            batch = batches[rows]
            out = torch.zeros_like(batch.x)
            rank.joined(ffn, batch, batch.pool, out, rank.kind.launch)
            torch.cuda.synchronize()
            assert (rank.counts == launches).all()


@every_group
@pytest.mark.parametrize("kind", KINDS)
def test_compile_entry_leaves_nothing_to_compile(kind, d):
    """After the compile-only entry, which runs nothing, the launches of the
    same plans compile nothing."""
    _on_every_rank(d, _compile_then_launch, kind)


def _off_boundary(values: torch.Tensor) -> torch.Tensor:
    """``values`` one element past a 16-byte boundary, as in a slice of a
    larger batch."""
    room = torch.empty(values.numel() + 1, dtype=values.dtype, device=values.device)
    moved = room[1:].view(values.shape).copy_(values)
    assert values.data_ptr() % 16 == 0 and moved.data_ptr() % 16
    return moved


def _launch_off_boundary(rank: _Rank) -> None:
    ffn, batch = rank.ffn_layer(2), rank.batch(4, 2)
    expected, expected_cache = rank.expected(ffn, batch)
    rank.compile(ffn, (4,))
    names = ("slots", "lens", "locs", "positions")
    moved = {name: _off_boundary(getattr(batch, name)) for name in names}
    cache, out = batch.pool.clone(), torch.zeros_like(batch.x)
    with assert_no_triton_compile(rank.kind.kernel):
        rank.joined(ffn, replace(batch, **moved), cache, out, rank.kind.launch)
    torch.cuda.synchronize()
    assert torch.equal(_bits(out), _bits(expected))
    assert torch.equal(_bits(cache), _bits(expected_cache))


@every_group
@pytest.mark.parametrize("kind", KINDS)
def test_operands_off_a_16_byte_boundary_compile_nothing(kind, d):
    """Triton keys a kernel on whether a tensor starts on a 16-byte boundary,
    and the compile entry sees tensors that do. A batch whose rows start
    elsewhere must not compile the launch again, and gives the same bits."""
    _on_every_rank(d, _launch_off_boundary, kind)


def _launch_on_large_cache(rank: _Rank) -> None:
    ffn = rank.ffn_layer(3)
    batches = [rank.batch(rows, 60 + rows) for rows in (4, 6, 12)]
    size = max(batch.pool.numel() for batch in batches)
    room = torch.empty(2**31 + size, dtype=batches[0].pool.dtype, device=rank.device)
    caches = [room[-b.pool.numel() :].view(b.pool.shape) for b in batches]
    for batch, cache in zip(batches, caches, strict=True):
        rank.joined(ffn, batch, cache, batch.x, rank.kind.compile)
    dist.barrier()
    for batch, cache in zip(batches, caches, strict=True):
        expected, expected_cache = rank.expected(ffn, batch)
        out = torch.zeros_like(batch.x)
        cache.copy_(batch.pool)
        rank.joined(ffn, batch, cache, out, rank.kind.launch)
        torch.cuda.synchronize()
        assert torch.equal(_bits(out), _bits(expected)), batch.rows
        assert torch.equal(_bits(cache), _bits(expected_cache)), batch.rows


@every_group
@pytest.mark.parametrize("kind", KINDS)
def test_cache_in_a_storage_over_2_gib_gives_the_same_bits(kind, d):
    """Triton loads from a tensor in another way when its storage is larger
    than 2 GiB, as the storage of a served cache can be: another binary."""
    _on_every_rank(d, _launch_on_large_cache, kind)


def _launch_three_requests(rank: _Rank) -> None:
    ffn = rank.ffn_layer(4)
    batches = [rank.batch(12, 30, (3, 4)), rank.batch(12, 31), rank.batch(4, 32)]
    for batch in batches:
        rank.joined(ffn, batch, batch.pool, batch.x, rank.kind.compile)
    dist.barrier()
    for k in (0, 1, 0, 2, 0, 0, 1):
        expected, expected_cache = rank.expected(ffn, batches[k])
        cache, out = batches[k].pool.clone(), torch.zeros_like(batches[k].x)
        rank.joined(ffn, batches[k], cache, out, rank.kind.launch)
        torch.cuda.synchronize()
        assert torch.equal(_bits(out), _bits(expected)), k
        assert torch.equal(_bits(cache), _bits(expected_cache)), k


@every_group
@pytest.mark.parametrize("kind", KINDS)
def test_three_requests_give_the_bits_of_the_two_launches(kind, d):
    """Three requests of 4 rows, between launches of the 12 rows of two
    requests and of one request."""
    _on_every_rank(d, _launch_three_requests, kind)


# Row counts of a chain of launches: both copies of the words serve every
# order of them, and the chain has an odd length.
CHAIN = (6, 4, 6, 8, 12, 5, 6, 4, 4, 12, 1, 6, 6, 8, 4)


def _run_chain(rank: _Rank) -> None:
    # Three FFN layers: the launch before last, which used the same copy of the
    # words, had other weights and another input.
    ffns = [rank.ffn_layer(seed) for seed in (6, 7, 8)]
    rank.compile(ffns[0], tuple(sorted(set(CHAIN))))
    batches = [rank.batch(rows, 20 + k) for k, rows in enumerate(CHAIN)]
    caches = [batch.pool.clone() for batch in batches]
    state = torch.zeros(
        (len(CHAIN) + 1, dims.MAX_ROWS, H), dtype=torch.bfloat16, device=rank.device
    )
    skew = torch.Generator().manual_seed(rank.rank)
    launch = rank.kind.launch

    def chain(pause: bool) -> None:
        for k, rows in enumerate(CHAIN):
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
        for k, rows in enumerate(CHAIN):
            # The rows that this launch took: the last one's, or fresh ones
            # where that had fewer.
            x = fresh[k].clone()
            if k:
                x[: CHAIN[k - 1]] = state[k, : CHAIN[k - 1]]
            out, cache = rank.expected(ffns[k % 3], replace(batches[k], x=x[:rows]))
            assert torch.equal(_bits(state[k + 1, :rows]), _bits(out)), (trial, k)
            assert torch.equal(_bits(caches[k]), _bits(cache)), (trial, k)


@every_group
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
    rank.compile(ffns[0], (6, 12))
    for k, rows in enumerate((6, 12, 6, 6, 12, 12, 6)):
        batch = rank.batch(rows, 80 + k)
        want, keys = rank.expected(ffns[k % 2], batch)
        out = torch.zeros_like(batch.x)
        rank.early.zero_()
        rank.joined(ffns[k % 2], batch, batch.pool, out, rank.kind.launch)
        torch.cuda.synchronize()
        assert rank.early > 0, k
        assert torch.equal(_bits(out), _bits(want)), k
        assert torch.equal(_bits(batch.pool), _bits(keys)), k


@every_group
@pytest.mark.parametrize("kind", KINDS)
def test_rows_loaded_too_early_are_read_again(kind, d):
    """Zeros that a CTA loads through the caches stay there for the CTAs that
    share them. Here every CTA loads the FFN's rows as soon as it can, which is
    long before the attention gives them, and has to wait for the words past the
    caches: the bits are those of the two launches."""
    _on_every_rank(d, _launch_with_early_reads, kind)


def _launch_in_place(rank: _Rank) -> None:
    ffns = [rank.ffn_layer(seed) for seed in (6, 7)]
    rank.compile(ffns[0], (4, 6, 12))
    for k, rows in enumerate((4, 6, 12, 6, 4)):
        batch = rank.batch(rows, 50 + k)
        out, _ = rank.expected(ffns[k % 2], batch)
        rank.joined(ffns[k % 2], batch, batch.pool, batch.x, rank.kind.launch)
        torch.cuda.synchronize()
        assert torch.equal(_bits(batch.x), _bits(out)), k


@every_group
@pytest.mark.parametrize("kind", KINDS)
def test_a_launch_updates_its_rows_in_place(kind, d):
    """A launch can write the next layer's input over its own."""
    _on_every_rank(d, _launch_in_place, kind)


def _launch_guarded(rank: _Rank) -> None:
    ffn = rank.ffn_layer(11)
    row_counts = (1, 4, 5, 6, 8, 12)
    rank.compile(ffn, row_counts)
    batches = [rank.batch(rows, 60 + rows) for rows in row_counts]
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


@every_group
@pytest.mark.parametrize("kind", KINDS)
def test_no_access_leaves_an_operand(kind, d):
    """Every operand but the peer words, which lie on the group's shared heap,
    at the end and at the start of a mapping: an access outside of it faults,
    also when the kernel drops the value."""
    _on_every_rank(d, _launch_guarded, kind)


def _launch_bad_rows(rank: _Rank) -> None:
    ffn = rank.ffn_layer(13)
    rank.compile(ffn, (6, 12))
    # NaNs of all-one bits, whose words would be zero when complemented, NaNs
    # and infinities. A row attends the rows of its request before it.
    for rows, bad in ((6, (3, 4, 5)), (12, (5, 10, 11))):
        batch = rank.batch(rows, 70 + rows)
        batch.x[bad[0]] = torch.tensor(-1, dtype=torch.int16).view(torch.bfloat16)
        batch.x[bad[1]] = float("nan")
        batch.x[bad[2]] = float("inf")
        out, cache = rank.expected(ffn, batch)
        got = torch.zeros_like(batch.x)
        fine = [r for r in range(rows) if r not in bad]
        for _ in range(2):  # both copies of the words
            rank.joined(ffn, batch, batch.pool, got.zero_(), rank.kind.launch)
            torch.cuda.synchronize()
            assert got[fine].isfinite().all()
            assert torch.equal(_bits(got[fine]), _bits(out[fine])), rows
            assert not got[list(bad)].isfinite().any(), rows
            assert torch.equal(_bits(batch.pool), _bits(cache)), rows


@every_group
@pytest.mark.parametrize("kind", KINDS)
def test_rows_that_are_not_finite_leave_the_others_alone(kind, d):
    """The launch ends, a broken row has no finite value, and the others and
    the cache have the bits of the two launches."""
    _on_every_rank(d, _launch_bad_rows, kind)
