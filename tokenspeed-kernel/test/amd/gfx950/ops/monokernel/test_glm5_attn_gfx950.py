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
"""The GLM-5.3 attention launch against FP64 math and the regular kernels."""

from __future__ import annotations

import time
from dataclasses import replace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import assert_no_triton_compile, file_rendezvous, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

import glm5_attention_reference as ref  # noqa: E402
from glm5_attention_reference import (  # noqa: E402
    E4M3,
    KD,
    KL,
    NOPE,
    H,
    Launcher,
    Layer,
    bits,
    error,
)
from guarded_memory import GuardedMemory  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (  # noqa: E402
    attn_layer,
    dims,
)

GROUPS = {"tp8": dims.GLM53_TP8, "tp4": dims.GLM53_TP4}
# Requests of a launch and the rows of each: one request at MTP 3 and 5, then
# two, then three at MTP 3, whose 12 rows are also those of two at MTP 5.
SHAPES = ((1, 4), (1, 6), (2, 4), (2, 6), (3, 4))
# The error of a stage on the inputs it got. A projection's partial sums round
# to BF16 (0.0017 a row), and where a group's maximum is a multiple of 7, an
# activation can lie exactly between two codes, which the launch's reciprocal
# and FP64 then break differently: one large activation moves a row to 0.0055.
# The value rows have the probabilities' and latents' roundings.
PROJECTION, VALUE = 0.006, 0.004


@pytest.fixture(scope="module", params=GROUPS.values(), ids=GROUPS)
def launcher(request) -> Launcher:
    return Launcher(3, None, None, request.param)


@pytest.fixture(scope="module")
def layer(launcher) -> Layer:
    return Layer.random(3, launcher.device, launcher.dims)


every_group = pytest.mark.parametrize("d", GROUPS.values(), ids=GROUPS)


def _rows(rows: int, seed: int, device) -> torch.Tensor:
    g = torch.Generator(device).manual_seed(seed)
    return (4 * torch.randn(rows, H, generator=g, device=device)).bfloat16()


def _assert_rounded(codes: torch.Tensor, exact: torch.Tensor) -> None:
    """E4M3 ``codes`` of FP64 values that went through BF16: half an E4M3 step
    away at most, and half a BF16 step (2^-8) of the value and of what it is
    made of: a product's inputs, or a turned pair, which can be several times
    the row's RMS where the value is small."""
    got, exact = codes.double().flatten(1), exact.flatten(1)
    size = torch.maximum(got.abs(), exact.abs())
    step = torch.exp2(torch.floor(torch.log2(size.clamp(min=2**-6))) - 3)
    slack = 2**-8 * size + 2**-6 * exact.square().mean(1, keepdim=True).sqrt()
    assert ((got - exact).abs() <= step / 2 + slack).all()


def _assert_stages(launcher, layer, result) -> None:
    """Each stage on the inputs it really got, against FP64 math."""
    batch = result.batch
    want = ref.latents(layer, batch.x, ref.quantized)
    assert error(result.latents, want) < PROJECTION
    lat = result.latents.double()
    want = ref.query_columns(layer, lat, ref.quantized)
    assert error(result.columns, want) < PROJECTION
    table = launcher.table
    _assert_rounded(result.new_keys, ref.new_keys(layer, lat, batch.positions, table))
    columns = result.columns.double()
    _assert_rounded(result.query, ref.absorbed(layer, columns, batch.positions, table))
    # The cache holds what the core got, and nothing else changed.
    cache = batch.pool.clone()
    cache[batch.locs] = result.new_keys
    assert torch.equal(bits(result.cache), bits(cache))
    keys = [result.keys(r) for r in range(batch.rows)]
    assert error(result.value, ref.attended(layer, result.query, keys)) < VALUE


# --- Chained rows ------------------------------------------------------------


def _steered(layer: Layer, launcher: Launcher, requests: int, chain: int):
    """A layer and input rows whose queries point at the keys of the same
    launch: the rows share a direction, and ``w_kc`` maps a head's query for
    it onto the key it gets."""
    device = launcher.device
    shared = _rows(1, 11, device)
    own = _rows(requests * chain, 12, device)
    x = (shared.float() + own.float() / 2).bfloat16()
    lat = ref.latents(layer, shared, ref.same)
    zero = torch.zeros(1, dtype=torch.int64, device=device)
    key = ref.new_keys(layer, lat, zero, launcher.table)[0, :KL]
    column = ref.query_columns(layer, lat, ref.same)[0, :, :NOPE]
    aim = column / column.square().sum(1, keepdim=True)
    w_kc = layer.w_kc.double() + 0.4 * key[None, :, None] * aim[:, None, :]
    return Layer(**{**vars(layer), "w_kc": w_kc.bfloat16()}), x


def _share_of_new_keys(batch, query, keys_of, rows_of) -> torch.Tensor:
    """The attention weight ``[rows, heads]`` on the launch's own tokens."""
    share = []
    for r, keys in enumerate(keys_of):
        p = torch.softmax(query[r].double() @ keys.double().T * ref.SCALE, -1)
        new = torch.isin(batch.selected(r), batch.locs[rows_of(r)])
        share.append((p * new).sum(-1))
    return torch.stack(share)


@pytest.mark.parametrize("requests,chain", SHAPES)
def test_rows_attend_the_tokens_of_their_launch(launcher, layer, requests, chain):
    """Rows whose attention lies mostly on keys that the same launch computes.
    A key that is missing, late or another row's shows far above the
    tolerance."""
    steered, x = _steered(layer, launcher, requests, chain)
    contexts = (100_030, 20_001, 2_300)[:requests]  # the first crosses a page
    batch = ref.make_batch(x, contexts, chain, tail=ref.empty_tail, seed=chain)
    result = launcher.run(steered, batch)
    _assert_stages(launcher, steered, result)

    def seen(r):
        return slice(r // chain * chain, r + 1)

    keys = [result.keys(r) for r in range(batch.rows)]
    share = _share_of_new_keys(batch, result.query, keys, seen)
    assert share.amin() > 0.15 and share.mean() > 0.5, share
    want = ref.attended(steered, result.query, keys)
    for r in range(batch.rows):
        for t in range(r // chain * chain, r + 1):
            stale = torch.where(
                (batch.selected(r) == batch.locs[t])[:, None],
                batch.pool[batch.locs[t]].float(),
                keys[r].float(),
            )
            wrong = ref.attended(steered, result.query[r : r + 1], [stale])
            assert error(wrong, want[r : r + 1]) > 5 * VALUE
    regular = ref.regular_values(steered, batch, result.query, result.cache)
    assert error(result.value, want) <= error(regular, want)

    # From the input rows alone, both paths' activations are quantized.
    lat = ref.latents(steered, x, ref.same)
    exact = ref.new_keys(steered, lat, batch.positions, launcher.table)
    assert error(result.new_keys, exact) < 0.06
    cache = batch.pool.clone()
    cache[batch.locs] = exact.float().to(E4M3)
    columns = ref.query_columns(steered, lat, ref.same)
    query = ref.absorbed(steered, columns, batch.positions, launcher.table)
    exact_keys = [cache[batch.selected(r)] for r in range(batch.rows)]
    assert error(result.value, ref.attended(steered, query, exact_keys)) < 0.12


@pytest.mark.parametrize("requests", (2, 3))
def test_requests_do_not_see_each_others_new_tokens(launcher, layer, requests):
    """Other rows in one request leave every bit of the other requests' rows,
    whichever comes first."""
    chain = 4
    steered, x = _steered(layer, launcher, requests, chain)
    contexts = (3_000, 700, 2_100)[:requests]
    build = dict(tail=ref.empty_tail, seed=5)
    first = launcher.run(steered, ref.make_batch(x, contexts, chain, **build))
    for q in range(requests):
        changed = range(q * chain, (q + 1) * chain)
        kept = [r for r in range(requests * chain) if r not in changed]
        other = x.clone()
        other[changed.start : changed.stop] = _rows(chain, 13, x.device)
        batch = ref.make_batch(other, contexts, chain, **build)
        second = launcher.run(steered, batch)
        for r in kept:
            assert torch.equal(first.row_bits(r), second.row_bits(r)), r
        for r in changed:
            assert not torch.equal(first.value[r], second.value[r]), r


# --- Short contexts ----------------------------------------------------------


# Contexts that end a row's selection before, at and past a split of 128 keys
# and the 2048 slots, and a request's first tokens.
SHORT = (
    ((0,), 4), ((1,), 6), ((125,), 4), ((2044,), 6), ((0, 2046), 4), ((900, 61), 4),
    ((5, 300), 6), ((0,), 1), ((2047, 3), 1), ((2046, 0, 900), 4),
)  # fmt: skip


@pytest.mark.parametrize("contexts,chain", SHORT)
@pytest.mark.parametrize("tail", (ref.empty_tail, ref.garbage_tail))
def test_short_contexts(launcher, layer, contexts, chain, tail):
    """Fewer selected slots than a row can hold, a count of its own a row, and
    whatever lies past the count."""
    x = _rows(len(contexts) * chain, 21, launcher.device)
    batch = ref.make_batch(x, contexts, chain, tail=tail, seed=22)
    assert batch.rows == 1 or len(set(batch.lens.tolist())) > 1
    result = launcher.run(layer, batch)
    _assert_stages(launcher, layer, result)
    keys = [result.keys(r) for r in range(batch.rows)]
    want = ref.attended(layer, result.query, keys)
    regular = ref.regular_values(layer, batch, result.query, result.cache)
    assert error(result.value, want) <= error(regular, want)


# --- Rotary embedding --------------------------------------------------------


@pytest.mark.parametrize("requests,chain", SHAPES)
def test_position_channels_turn_with_the_position(launcher, layer, requests, chain):
    """The same rows at other positions: other keys and queries in the 64
    position channels of every row, as the rotation says, the same latents."""
    x = _rows(requests * chain, 31, launcher.device)
    contexts = (4_000, 900, 2_500)[:requests]
    batch = ref.make_batch(x, contexts, chain, tail=ref.empty_tail, seed=32)
    here = launcher.run(layer, batch)
    moved = replace(batch, positions=batch.positions.flip(0) + 95_000)
    there = launcher.run(layer, moved)
    _assert_stages(launcher, layer, there)
    for name in ("new_keys", "query"):
        a, b = getattr(here, name), getattr(there, name)
        assert torch.equal(bits(a[..., :KL]), bits(b[..., :KL]))
        other = bits(a[..., KL:]) != bits(b[..., KL:])
        assert (other.float().flatten(1).mean(1) > 0.8).all(), name


# --- Launches that follow each other -----------------------------------------


def _batch_of(rows: int, seed: int, device) -> ref.Batch:
    shapes = {1: (1, 1), 2: (2, 1), 4: (1, 4), 6: (1, 6), 8: (2, 4), 12: (2, 6)}
    requests, chain = shapes[rows]
    contexts = (3_000, 700, 2_100)[:requests]
    x = _rows(rows, seed, device)
    return ref.make_batch(x, contexts, chain, tail=ref.empty_tail, seed=seed)


def test_row_counts_change_between_launches(launcher, layer):
    """Launches of any row count on one state equal the first launch of a new
    state, bit for bit: each one clears what the one before left."""
    counts = (4, 8, 1, 6, 1, 4, 12, 2, 4, 6, 6, 12, 1, 1, 8)
    for seed, rows in enumerate(counts):
        batch = _batch_of(rows, 40 + seed, launcher.device)
        got = launcher.run(layer, batch)
        want = Launcher(3, None, None, launcher.dims).run(layer, batch)
        for r in range(rows):
            assert torch.equal(got.row_bits(r), want.row_bits(r)), (seed, r)


# --- Rows that are not finite ------------------------------------------------


def _with_broken_rows(x: torch.Tensor, broken: tuple[int, ...]) -> torch.Tensor:
    """NaN, infinity and random bits in the rows ``broken``."""
    g = torch.Generator().manual_seed(50)
    random = torch.randint(-(2**15), 2**15, (H,), generator=g).to(torch.int16)
    kinds = (
        torch.full((H,), float("nan"), dtype=torch.bfloat16),
        torch.full((H,), float("inf"), dtype=torch.bfloat16),
        random.view(torch.bfloat16),
    )
    x = x.clone()
    for r, kind in zip(broken, kinds, strict=False):
        x[r] = kind
    return x


# (rows, broken rows): a row attends the rows of its request before it, so
# the broken ones come last in theirs.
BROKEN = (
    (2, (1,)), (4, (2, 3)), (6, (3, 4, 5)), (8, (2, 3, 7)), (12, (4, 5, 11)),
)  # fmt: skip


@pytest.mark.parametrize("rows,broken", BROKEN)
def test_rows_that_are_not_finite_stay_alone(launcher, layer, rows, broken):
    """The launch ends, and the rows that attend no broken one keep every
    bit."""
    batch = _batch_of(rows, 51, launcher.device)
    want = launcher.run(layer, batch)
    batch = replace(batch, x=_with_broken_rows(batch.x, broken))
    for _ in range(3):  # both copies of the words
        got = launcher.run(layer, batch)
        for r in range(rows):
            if r in broken:
                assert not got.latents[r].isfinite().any(), r
            else:
                assert torch.equal(got.row_bits(r), want.row_bits(r)), r


# --- Padding rows ------------------------------------------------------------


@pytest.mark.parametrize("start", (0, -5))
@pytest.mark.parametrize("visible", (0, 1))
def test_idle_batch(launcher, layer, start, visible):
    """The batch of a graph capture: no live request, so every row writes the
    null page's first slot, and no row, or only the last, has a key to
    attend. A row without one has zero values, as in the regular decode."""
    rows, device = 6, launcher.device
    slots = torch.full((rows, ref.TOPK), -1, dtype=torch.int32, device=device)
    slots[-1, 0] = 0
    lens = torch.zeros(rows, dtype=torch.int32, device=device)
    lens[-1] = visible
    batch = _batch_of(rows, 80, device)
    batch = replace(
        batch,
        slots=slots,
        lens=lens,
        locs=torch.zeros_like(batch.locs),
        positions=torch.arange(rows, device=device) + start,
    )
    result = launcher.run(layer, batch)
    regular = ref.regular_values(layer, batch, result.query, result.cache)
    alone = slice(0, rows - visible)
    assert not result.value[alone].any() and not regular[alone].any()
    if visible:
        want = ref.attended(layer, result.query[-1:], [result.new_keys[-1:]])
        assert error(result.value[-1:], want) < VALUE
    assert torch.equal(bits(result.cache[1:]), bits(batch.pool[1:]))


FAR = 2**40  # its low 32 bits are 0, a valid index


@pytest.mark.parametrize("position", (-1, -5, ref.MAX_POSITIONS, FAR, -FAR))
@pytest.mark.parametrize("slot", (-1, -64, None, FAR + 1, -FAR))
def test_rows_outside_the_table_and_the_cache(launcher, layer, position, slot):
    """A row whose position is not in the rotary table takes the nearest one,
    a row whose slot is not in the cache (None: one past it) writes nothing,
    and the rows that do not attend it keep every bit."""
    batch = _batch_of(8, 81, launcher.device)
    want = launcher.run(layer, batch)
    bad = 3  # the last row of the first request
    positions, locs = batch.positions.clone(), batch.locs.clone()
    positions[bad] = position
    locs[bad] = len(batch.pool) if slot is None else slot
    # Slots past the cache, inside the row's count.
    slots = batch.slots.clone()
    slots[bad, 5:9] = torch.tensor([len(batch.pool), 2**31 - 1, -(2**31), -7])
    # A cache and a table with a border that must not be written or read.
    border = torch.full((64, KD), 1.5, dtype=E4M3, device=launcher.device)
    room = torch.cat((border, batch.pool, border))
    table = torch.full((ref.MAX_POSITIONS + 128, 64), float("nan"), device=room.device)
    table[64:-64] = launcher.table
    outside = replace(batch, positions=positions, locs=locs, slots=slots)
    got = launcher.run(layer, outside, cache=room[64:-64], table=table[64:-64])
    for r in (r for r in range(8) if r != bad):
        assert torch.equal(got.row_bits(r), want.row_bits(r)), r
    nearest = positions.clamp(0, ref.MAX_POSITIONS - 1)
    columns = got.columns.double()
    _assert_rounded(got.query, ref.absorbed(layer, columns, nearest, launcher.table))
    after = batch.pool.clone()
    after[batch.locs] = want.new_keys
    after[batch.locs[bad]] = batch.pool[batch.locs[bad]]
    assert torch.equal(bits(room), bits(torch.cat((border, after, border))))


# --- Large caches ------------------------------------------------------------


def _assert_far_pages(launcher, layer, size: int) -> None:
    """The launch on the last pages of a cache of ``size`` bytes, which its
    core reads and its kvn writes: bit for bit the one on a small cache with
    the same pages, and no worse than the regular decode on the large one. No
    other page is touched."""
    batch = _batch_of(8, 60, launcher.device)
    want = launcher.run(layer, batch)
    pages = size // (ref.PAGE * KD)
    first = pages * ref.PAGE - len(batch.pool)
    cache = torch.empty(pages * ref.PAGE, KD, dtype=E4M3, device=launcher.device)
    cache[first:] = batch.pool
    slots = torch.where(batch.slots >= 0, batch.slots + first, -1)
    far = replace(batch, slots=slots, locs=batch.locs + first)
    got = launcher.run(layer, far, cache=cache)
    for r in range(8):
        assert torch.equal(got.row_bits(r), want.row_bits(r)), r
    after = batch.pool.clone()
    after[batch.locs] = want.new_keys
    assert torch.equal(bits(cache[first:]), bits(after))
    exact = ref.attended(layer, got.query, [got.keys(r) for r in range(8)])
    regular = ref.regular_values(layer, far, got.query, cache)
    assert error(got.value, exact) < VALUE
    assert error(got.value, exact) <= error(regular, exact)


@pytest.mark.parametrize("size", (2**31 + 2**28, 2**32 - 2**20))
def test_cache_between_31_and_32_bits(launcher, layer, size):
    """Offsets that an int32 cannot hold, but a buffer's unsigned one can."""
    _assert_far_pages(launcher, layer, size)


def test_cache_past_32_bits(launcher, layer):
    _assert_far_pages(launcher, layer, 2**32 + 2**31)


# --- The whole launch on every rank ------------------------------------------


def _rank_worker(rank: int, init_method: str, d: dims.Dims, body) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=d.world,
        timeout=timedelta(seconds=300),
    )
    try:
        heap = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(heap, dist.group.WORLD, rank, torch.device("cuda", rank))
        launcher = Launcher(rank, group, heap, d)
        group.finish_prepare()
        body(launcher, Layer.random(rank, launcher.device, d))
    finally:
        dist.destroy_process_group()


def _on_every_rank(d: dims.Dims, body) -> None:
    if torch.cuda.device_count() < d.world:
        pytest.skip(f"requires {d.world} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(_rank_worker, args=(init_method, d, body), nprocs=d.world)


def _sum_over_ranks(part: torch.Tensor) -> torch.Tensor:
    total = part.double().cpu()
    dist.all_reduce(total)
    return total.to(part.device)


def _assert_output(launcher, layer, result) -> None:
    """The output rows, from the value rows of every rank: the partials and
    their sum round to BF16, and so does the sum with the residual."""
    x = result.batch.x
    part = ref.quantized(result.value.double()) @ ref.weight(*layer.o).T
    total = _sum_over_ranks(part)
    got = result.out.double() - x.double()
    # Half a BF16 step of the output, which the residual dominates.
    step = 2**-8 * torch.maximum(result.out.double().abs(), x.double().abs())
    room = 2 * PROJECTION * total.square().mean(1, keepdim=True).sqrt()
    assert ((got - total).abs() <= 1.01 * step + 4 * room).all()
    outs = [torch.empty_like(result.out.cpu()) for _ in range(launcher.dims.world)]
    dist.all_gather(outs, result.out.cpu())
    assert all(torch.equal(bits(o), bits(outs[0])) for o in outs)


def _whole_launches(launcher, layer) -> None:
    """Row counts that change, chained and short rows, each checked. The last
    part of an odd row count is not full."""
    for requests, chain in (*SHAPES, (1, 1), (1, 3), (1, 5)):
        steered, x = _steered(layer, launcher, requests, chain)
        contexts = (20_030, 300, 5_000)[:requests]
        batch = ref.make_batch(
            x, contexts, chain, tail=ref.garbage_tail, seed=70 + chain
        )
        for _ in range(3):
            result = launcher.run(steered, batch)
            _assert_stages(launcher, steered, result)
            _assert_output(launcher, steered, result)


@every_group
def test_whole_launch_on_every_rank(d):
    _on_every_rank(d, _whole_launches)


def _replayed_launches(launcher, layer) -> None:
    """A graph a row count, each of three launches that take the rows of the
    one before. The replays change the row count and the copy of the words that
    a graph starts with, and the ranks start them at different times."""
    graphs = []
    for seed, rows in enumerate((6, 12, 1, 4, 2)):
        batch = _batch_of(rows, 60 + seed, launcher.device)
        want = []
        for _ in range(3):
            x = want[-1] if want else batch.x
            result = launcher.run(layer, replace(batch, x=x))
            _assert_output(launcher, layer, result)
            want.append(result.out)
        outs = [torch.empty_like(batch.x) for _ in want]
        caches = [batch.pool.clone() for _ in want]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for x, cache, out in zip((batch.x, *outs), caches, outs):
                step = replace(batch, x=x)
                launcher.launch(layer, step, cache, launcher.table, out)
        # A graph holds addresses only: its inputs and caches must stay alive.
        graphs.append((graph, outs, want, batch, caches))
    for turn, g in enumerate((0, 1, 2, 0, 3, 2, 1, 1, 4, 0, 0, 2, 2, 4, 3, 1)):
        graph, outs, want, *_ = graphs[g]
        for out in outs:
            out.fill_(3)
        torch.cuda.synchronize()
        time.sleep(0.002 * ((3 * launcher.rank + turn) % launcher.dims.world))
        graph.replay()
        torch.cuda.synchronize()
        for i, (got, expected) in enumerate(zip(outs, want)):
            assert torch.equal(bits(got), bits(expected)), (turn, g, i)


@every_group
def test_replayed_launches_on_every_rank(d):
    _on_every_rank(d, _replayed_launches)


def _batches_of_other_sizes(launcher, layer) -> None:
    """One launch of each row count compiles the kernel. Then the contexts'
    lengths, the cache's slots and the rotary table's positions change, both
    to multiples of 16 and to odd numbers, and the rows' counts, slots and
    positions start inside a tensor. Launched directly and from a graph, every
    output is the one on the batch's own tensors."""

    def batch_of(seed, requests, chain, contexts):
        x = _rows(requests * chain, 100 + seed, launcher.device)
        contexts = contexts[:requests]
        return ref.make_batch(x, contexts, chain, tail=ref.empty_tail, seed=seed)

    def inside(rows):
        """The same rows, one element after the start of an allocation."""
        return torch.cat((rows.flatten()[:1], rows.flatten()))[1:].view(rows.shape)

    for seed, shape in enumerate(SHAPES):
        launcher.run(layer, batch_of(seed, *shape, (3_000, 700, 2_100)))
    torch.cuda.synchronize()
    dist.barrier()
    with assert_no_triton_compile(attn_layer.gluon_glm5_attn_gfx950):
        for seed, shape in enumerate(SHAPES * 2):
            contexts = (20_030, 5, 700) if seed < len(SHAPES) else (901, 64, 9)
            batch = batch_of(seed, *shape, contexts)
            want = launcher.run(layer, batch)
            more = 64 * seed + 7 * (seed % 2)
            cache = torch.cat((batch.pool, batch.pool[:more]))
            table = launcher.table[: 30_000 + more]
            batch = replace(
                batch,
                slots=inside(batch.slots),
                lens=inside(batch.lens),
                locs=inside(batch.locs),
                positions=inside(batch.positions),
            )
            outs = [torch.full_like(batch.x, 3) for _ in range(2)]
            launcher.launch(layer, batch, cache, table, outs[0])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launcher.launch(layer, batch, cache, table, outs[1])
            graph.replay()
            torch.cuda.synchronize()
            for i, out in enumerate(outs):
                assert torch.equal(bits(out), bits(want.out)), (seed, i)


@every_group
def test_sizes_of_a_batch_compile_nothing(d):
    _on_every_rank(d, _batches_of_other_sizes)


def _broken_rows_on_every_rank(launcher, layer) -> None:
    for rows, broken in BROKEN:
        batch = _batch_of(rows, 51, launcher.device)
        want = launcher.run(layer, batch)
        assert want.out.isfinite().all()
        batch = replace(batch, x=_with_broken_rows(batch.x, broken))
        for _ in range(3):
            got = launcher.run(layer, batch)
            for r in range(rows):
                if r in broken:  # the residual keeps the failure visible
                    assert not got.out[r].isfinite().all(), r
                else:
                    assert torch.equal(got.row_bits(r), want.row_bits(r)), r


@every_group
def test_rows_that_are_not_finite_on_every_rank(d):
    _on_every_rank(d, _broken_rows_on_every_rank)


# --- Operands at the border of mapped memory ---------------------------------


def _launches_next_to_unmapped_memory(launcher, layer) -> None:
    """Every operand ends, then starts, where mapped memory does. A load or
    store outside of one aborts the process, also one whose value is dropped:
    of a CTA without a task, or of a padded row."""
    device = launcher.device
    wants = {}
    for rows in (1, 2, 4, 6, 8, 12):
        batch = _batch_of(rows, 90, device)
        wants[rows] = batch, launcher.run(layer, batch)
    for place in ("end", "start"):
        guard = GuardedMemory(device, place=place)
        edge, table = guard.copy(layer), guard.copy(launcher.table)
        launcher.local = guard.copy(launcher.local)
        launcher.counts = guard.copy(launcher.counts)
        launcher.bases = guard.copy(launcher.bases)
        if launcher.group is None:
            launcher.words = guard.copy(launcher.words)
        for rows, (batch, want) in wants.items():
            tight, out = guard.copy(batch), guard.copy(batch.x)
            got = launcher.run(edge, tight, cache=tight.pool, table=table, out=out)
            for r in range(rows):
                assert torch.equal(got.row_bits(r), want.row_bits(r)), (place, r)


def _one_gpu_worker(_: int, d: dims.Dims, body) -> None:
    launcher = Launcher(3, None, None, d)
    body(launcher, Layer.random(3, launcher.device, d))


@every_group
def test_operands_next_to_unmapped_memory(d):
    """In a process of its own, which a fault takes down."""
    mp.spawn(_one_gpu_worker, args=(d, _launches_next_to_unmapped_memory), nprocs=1)


@every_group
def test_operands_next_to_unmapped_memory_on_every_rank(d):
    _on_every_rank(d, _launches_next_to_unmapped_memory)
