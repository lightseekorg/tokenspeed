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
"""The front launch of a GLM-5.3 indexer layer against FP64 math."""

from __future__ import annotations

import time
from dataclasses import replace

import pytest
import torch
import torch.multiprocessing as mp
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

import glm5_attention_reference as ref  # noqa: E402
import glm5_index_reference as ix  # noqa: E402
from glm5_attention_reference import E4M3, KD, H, bits, error  # noqa: E402
from guarded_memory import GuardedMemory  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (  # noqa: E402
    dims,
    index_front,
)

DIMS = {"tp8": dims.GLM53_TP8, "tp4": dims.GLM53_TP4}
# Requests and rows a request by the launch's rows.
SHAPES = {4: (1, 4), 6: (1, 6), 8: (2, 4), 12: (3, 4)}
# The BF16 projection to the key and the head weights: its input, its partial
# sums and its output round to BF16.
KEY_WEIGHTS = 0.004


@pytest.fixture(scope="module")
def launcher() -> ix.Launcher:
    return ix.Launcher()


@pytest.fixture(scope="module")
def layer(launcher) -> ix.IndexLayer:
    return ix.IndexLayer.random(3, launcher.device, launcher.dims)


def _batch(rows: int, seed: int, contexts=(90_000, 20_001, 2_300)) -> ref.Batch:
    requests, chain = SHAPES[rows]
    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device).manual_seed(seed)
    x = (4 * torch.randn(rows, H, generator=g, device=device)).bfloat16()
    return ref.make_batch(x, contexts[:requests], chain, seed=seed)


def _assert_codes(codes, scales, exact, unit) -> None:
    """E4M3 ``codes`` of FP64 values under one scale a group: the scale is the
    largest value's, and each code is within half a step. ``unit`` holds the
    values that BF16 roundings are relative to."""
    codes, scales = codes.double(), scales.double()[..., None]
    top = exact.abs().amax(-1, keepdim=True) / 448
    assert ((scales - top).abs() <= 2**-6 * top).all()
    want = exact / scales
    size = torch.maximum(codes.abs(), want.abs()).clamp(min=2**-6)
    step = torch.exp2(torch.floor(torch.log2(size)) - 3)
    slack = 2**-7 * size + 2**-7 * unit / scales
    assert ((codes - want).abs() <= step / 2 + slack).all()


def _untouched(before, after, locs) -> bool:
    """Whether only the index keys at ``locs`` changed."""
    after = after.clone()
    page, place = locs // ref.PAGE, locs % ref.PAGE
    for first, n in ((place * ix.DIM, ix.DIM), (ref.PAGE * ix.DIM + 4 * place, 4)):
        at = first[:, None] + torch.arange(n, device=locs.device)
        after[page[:, None], at] = before[page[:, None], at]
    return torch.equal(before, after)


def _assert_index_half(launcher, layer, result, plane) -> None:
    """Each index stage on the inputs that it got, against FP64 math."""
    batch, out = result.batch, result.out
    at, table = batch.positions, launcher.table
    want = torch.cat(ix.key_and_weights(layer, batch.x), 1)
    assert error(result.key_weights, want) < KEY_WEIGHTS
    key, weights = result.key_weights.double().split([ix.DIM, ix.INDEX_HEADS], 1)
    # The two sums of six partials can differ in their last bit.
    assert ((out.weights - weights).abs() <= 2**-7 * weights.abs()).all()
    codes, scales = ix.plane_rows(out.plane, batch.locs)
    exact = ix.index_keys(layer, key, at, table)
    _assert_codes(codes, scales, exact, exact.abs().amax(1, keepdim=True))
    assert _untouched(plane, out.plane, batch.locs)
    lat = result.latents.double()
    want = ix.index_columns(layer, lat, ref.quantized)
    assert error(result.index_columns, want) < ref.PROJECTION
    exact = ix.turned_head(result.index_columns.double(), at, table)
    size = exact.abs().amax(-1, keepdim=True)
    _assert_codes(out.q, out.q_scales, exact, size)


# --- From the layer input on -------------------------------------------------


@pytest.mark.parametrize(
    "d,rows",
    ((dims.GLM53_TP8, 6), (dims.GLM53_TP8, 12), (dims.GLM53_TP4, 8)),
    ids=("tp8-rows6", "tp8-rows12", "tp4-rows8"),
)
def test_front_from_the_layer_input(d, rows):
    launcher = ix.Launcher(d)
    layer = ix.IndexLayer.random(3, launcher.device, d)
    batch = _batch(rows, seed=rows)
    plane = ix.random_plane(batch, 1)
    result = launcher.run(layer, batch, plane)
    keys, query = result.out.cache[batch.locs], result.out.query
    ref.assert_projections(
        layer.attn, batch, launcher.table, result.latents, result.columns, keys, query
    )
    _assert_index_half(launcher, layer, result, plane)
    cache = batch.pool.clone()
    cache[batch.locs] = keys
    assert torch.equal(bits(cache), bits(result.out.cache))


# --- Launches that follow each other -----------------------------------------


def test_replayed_launches(launcher, layer):
    """Graphs of three launches of different layers each, replayed in turn."""
    layers = [
        layer,
        *(ix.IndexLayer.random(i, launcher.device, launcher.dims) for i in (4, 5)),
    ]
    graphs = []
    for seed, rows in enumerate((6, 12, 4)):
        batch = _batch(rows, 60 + seed)
        plane = ix.random_plane(batch, seed)
        want = [launcher.run(w, batch, plane).out for w in layers]
        outs = [launcher.outputs(batch, plane) for _ in layers]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for w, out in zip(layers, outs):
                launcher.launch(w, batch, out)
        # A graph holds addresses only: its inputs must stay alive.
        graphs.append((graph, outs, want, batch))
    for turn, g in enumerate((0, 1, 2, 0, 2, 1, 1, 0, 0, 2, 2, 1)):
        graph, outs, want, batch = graphs[g]
        for out in outs:
            for t in (out.query, out.q, out.q_scales, out.weights):
                t.zero_()
            out.cache[batch.locs] = 0
            out.plane[batch.locs // ref.PAGE] = 0
        torch.cuda.synchronize()
        time.sleep(0.001 * (turn % 3))
        graph.replay()
        torch.cuda.synchronize()
        for i, (got, expected) in enumerate(zip(outs, want)):
            for name in ("query", "q", "q_scales", "weights", "cache"):
                a, b = getattr(got, name), getattr(expected, name)
                assert torch.equal(bits(a), bits(b)), (turn, i, name)
            new = [ix.plane_rows(o.plane, batch.locs) for o in (got, expected)]
            for a, b in zip(*new):
                assert torch.equal(bits(a), bits(b)), (turn, i)


# --- Rows that are not finite, padding rows ----------------------------------


def test_rows_that_are_not_finite_stay_alone(launcher, layer):
    """The launch ends, and the other rows keep every bit."""
    batch, broken = _batch(8, 51), (2, 3, 7)
    plane = ix.random_plane(batch, 3)
    want = launcher.run(layer, batch, plane)
    g = torch.Generator().manual_seed(50)
    random = torch.randint(-(2**15), 2**15, (H,), generator=g).to(torch.int16)
    x = batch.x.clone()
    for r, kind in zip(broken, (float("nan"), float("inf"), None), strict=True):
        x[r] = random.view(torch.bfloat16) if kind is None else kind
    for _ in range(2):  # both copies of the words
        got = launcher.run(layer, replace(batch, x=x), plane)
        for r in range(8):
            if r not in broken:
                assert torch.equal(got.row_bits(r), want.row_bits(r)), r
        assert _untouched(plane, got.out.plane, batch.locs)


FAR = 2**40  # its low 32 bits are 0, a valid index


@pytest.mark.parametrize(
    "position,slot", ((-1, None), (ref.MAX_POSITIONS, -1), (FAR, FAR + 1))
)
def test_rows_outside_the_table_and_the_plane(launcher, layer, position, slot):
    """A row whose position is not in the rotary table takes the nearest one,
    a row whose slot is not in the plane (None: one past it) writes nothing,
    and the other rows keep every bit."""
    batch = _batch(8, 81)
    plane = ix.random_plane(batch, 4)
    want = launcher.run(layer, batch, plane)
    bad = 3
    positions, locs = batch.positions.clone(), batch.locs.clone()
    positions[bad] = position
    locs[bad] = len(batch.pool) if slot is None else slot
    outside = replace(batch, positions=positions, locs=locs)
    room = torch.full((len(plane) + 2, ix.PAGE_BYTES), 7, dtype=torch.uint8)
    room = room.to(plane.device)
    room[1:-1] = plane
    out = launcher.outputs(outside, plane)
    out.plane = room[1:-1]
    launcher.launch(layer, outside, out)
    torch.cuda.synchronize()
    assert (room[0] == 7).all() and (room[-1] == 7).all()
    others = torch.arange(8, device=plane.device) != bad
    for name in ("query", "q", "q_scales", "weights"):
        a, b = getattr(out, name), getattr(want.out, name)
        assert torch.equal(bits(a[others]), bits(b[others])), name
    after = want.out.plane.clone()
    page, place = divmod(int(batch.locs[bad]), ref.PAGE)
    for first, n in ((place * ix.DIM, ix.DIM), (ref.PAGE * ix.DIM + 4 * place, 4)):
        after[page, first : first + n] = plane[page, first : first + n]
    assert torch.equal(out.plane, after)
    nearest = launcher.run(
        layer,
        replace(batch, positions=positions.clamp(0, ref.MAX_POSITIONS - 1)),
        plane,
    )
    assert torch.equal(bits(out.q), bits(nearest.out.q))


# --- Large planes, memory borders, compiled kernels ---------------------------


def test_plane_past_31_bits(launcher, layer):
    """The keys on the last pages of a plane of more than 2^31 bytes."""
    batch = _batch(8, 60)
    plane = ix.random_plane(batch, 5)
    want = launcher.run(layer, batch, plane)
    pages = (2**31 + 2**28) // ix.PAGE_BYTES
    first = pages - len(plane)
    large = torch.empty(pages, ix.PAGE_BYTES, dtype=torch.uint8, device=plane.device)
    large[first:] = plane
    cache = torch.empty(pages * ref.PAGE, KD, dtype=E4M3, device=plane.device)
    out = replace(launcher.outputs(batch, plane), plane=large, cache=cache)
    launcher.launch(layer, replace(batch, locs=batch.locs + first * ref.PAGE), out)
    torch.cuda.synchronize()
    assert torch.equal(large[first:], want.out.plane)
    new = cache[batch.locs + first * ref.PAGE]
    assert torch.equal(bits(new), bits(want.out.cache[batch.locs]))


def _launches_next_to_unmapped_memory(_: int, d: dims.Dims) -> None:
    """Every operand ends, then starts, where mapped memory does. A load or
    store outside of one aborts the process, also one whose value is dropped."""
    launcher = ix.Launcher(d)
    layer = ix.IndexLayer.random(3, launcher.device, d)
    wants = {}
    for rows in (6, 12):
        batch = _batch(rows, 90, contexts=(3_000, 700, 63))
        plane = ix.random_plane(batch, 6)
        wants[rows] = batch, plane, launcher.run(layer, batch, plane)
    for place in ("end", "start"):
        guard = GuardedMemory(launcher.device, place=place)
        edge = guard.copy(layer)
        launcher.table = guard.copy(launcher.table)
        launcher.local = guard.copy(launcher.local)
        launcher.counts = guard.copy(launcher.counts)
        for rows, (batch, plane, want) in wants.items():
            tight = guard.copy(batch)
            out = guard.copy(launcher.outputs(batch, plane))
            launcher.launch(edge, tight, out)
            torch.cuda.synchronize()
            for name in ("query", "q", "q_scales", "weights", "cache", "plane"):
                a, b = getattr(out, name), getattr(want.out, name)
                assert torch.equal(bits(a), bits(b)), (place, rows, name)


@pytest.mark.parametrize("d", DIMS.values(), ids=DIMS)
def test_operands_next_to_unmapped_memory(d):
    """In a process of its own, which a fault takes down."""
    mp.spawn(_launches_next_to_unmapped_memory, args=(d,), nprocs=1)


def test_no_compile_for_other_batches(launcher, layer):
    """Lengths, slots, cache sizes and positions compile nothing new, nor do
    slots and positions that start inside a tensor."""
    batch = _batch(8, 70)
    launcher.run(layer, batch, ix.random_plane(batch, 7))
    with assert_no_triton_compile(index_front.gluon_glm5_index_front_gfx950):
        for contexts in ((5, 40_000), (130_000, 63)):
            other = _batch(8, 71, contexts=contexts)
            launcher.run(layer, other, ix.random_plane(other, 8))
            other.locs = ix.inside(other.locs)
            other.positions = ix.inside(other.positions)
            launcher.run(layer, other, ix.random_plane(other, 8))
