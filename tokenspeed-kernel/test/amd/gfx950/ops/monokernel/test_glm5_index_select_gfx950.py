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
"""The front and the index selection of a GLM-5.3 indexer layer in one launch
(``glm5/index_select.py``) against the two launches that it stands for.

Those have tests of their own against FP64 math. Here every output has to equal
theirs. What only the one launch can get wrong are the keys that it writes
itself: it reads the index plane before they are in it. So the plane holds
other keys at their places when it starts, keys that change the choice of
a launch that uses them (:func:`_wrong_early`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import pytest
import torch
import torch.multiprocessing as mp
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

import glm5_attention_reference as ref  # noqa: E402
import glm5_index_reference as ix  # noqa: E402
from glm5_attention_reference import (  # noqa: E402, I001
    E4M3,
    INPUT_EPS,
    KD,
    LATENT_EPS,
    H,
    bits,
)
from guarded_memory import GuardedMemory  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (  # noqa: E402
    attn_words,
    dims,
    index_select,
    index_topk,
)

PAGE, TOPK = ref.PAGE, ref.TOPK
DIMS = {"tp8": dims.GLM53_TP8, "tp4": dims.GLM53_TP4}
WIDTH = 16_384  # pages of a request's block table, 2^20 keys
SCALE = 2**-9
LOUD = 8  # the size of keys that rows select whenever their score is above 0
SHAPES = [(reqs, chain) for reqs in (1, 2) for chain in range(1, 7)]
FRONT = ("query", "q", "q_scales", "weights", "cache", "plane")


@pytest.fixture(scope="module", params=DIMS.values(), ids=DIMS)
def launcher(request) -> ix.Launcher:
    return ix.Launcher(request.param)


@pytest.fixture(scope="module")
def layer(launcher) -> ix.IndexLayer:
    """Its new keys are as large as the keys that a plane of _step() holds."""
    return ix.IndexLayer.random(3, launcher.device, launcher.dims)


@pytest.fixture(scope="module")
def loud(layer) -> ix.IndexLayer:
    """Rows select many of its new keys."""
    return replace(layer, gain=LOUD * layer.gain, bias=LOUD * layer.bias)


class Joined:
    """The one launch and its persistent buffers."""

    def __init__(self, launcher: ix.Launcher):
        self.launcher, device = launcher, launcher.device
        n = attn_words.buffer_words(index_select.index_select_plan(launcher.dims, 4, 4))
        self.local = torch.zeros(n, dtype=torch.int64, device=device)
        self.counts = torch.zeros(dims.GRID, dtype=torch.int32, device=device)
        self.words = torch.zeros(index_topk.WORDS, dtype=torch.int64, device=device)

    def launch(self, layer, step: Step, out: Outputs) -> None:
        batch = step.batch
        proj, index = self.launcher.operands(layer, batch, out.front)
        state = (self.local, self.counts, self.words)
        index_select.launch_gluon_glm5_index_select_gfx950(
            index_select.index_select_plan(self.launcher.dims, batch.rows, batch.chain),
            (
                *state, proj, index, out.front.query, step.lens, step.tables,
                out.slots, out.counts,
            ),
            None,
            softmax_scale=SCALE,
            input_eps=INPUT_EPS,
            latent_eps=LATENT_EPS,
            key_eps=ix.KEY_EPS,
        )  # fmt: skip


@pytest.fixture(scope="module")
def joined(launcher) -> Joined:
    return Joined(launcher)


@dataclass
class Step:
    """The inputs of a launch: the rows of a batch, whose new keys lie at the
    last positions of their requests, and the plane before the launch."""

    batch: ref.Batch
    lens: torch.Tensor  # int32 [requests] keys, with the new ones
    tables: torch.Tensor  # int32 [requests, WIDTH] the pages
    plane: torch.Tensor  # uint8 [pages, PAGE_BYTES]

    def slots(self, req: int, positions: torch.Tensor) -> torch.Tensor:
        page = self.tables[req, positions // PAGE].long()
        return page * PAGE + positions % PAGE


@dataclass
class Outputs:
    front: ix.Front
    slots: torch.Tensor  # int32 [rows, TOPK]
    counts: torch.Tensor  # int32 [rows]


def _keys(n: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random finite E4M3 keys ``[n, 128]`` as bytes, and their FP32 scales."""
    keys = torch.randn(n, ix.DIM, generator=g, device=g.device)
    scales = keys.abs().amax(-1) / 448
    return (keys / scales[:, None]).to(E4M3).view(torch.uint8), scales


def _put(plane, slots, codes, scales) -> None:
    """Keys into ``plane`` at ``slots``."""
    page, place = slots // PAGE, slots % PAGE
    at = page * ix.PAGE_BYTES + place * ix.DIM
    plane.view(-1)[at[:, None] + torch.arange(ix.DIM, device=slots.device)] = codes
    words = page * (ix.PAGE_BYTES // 4) + PAGE * ix.DIM // 4 + place
    plane.view(torch.float32).view(-1)[words] = scales


def _step(reqs: int, chain: int, contexts, seed: int, *, shared: int = 0) -> Step:
    """Random rows after ``contexts`` keys a request on shuffled pages. The
    entries of a table past its request's pages are no pages. A second request
    has the first ``shared`` pages of the first one, as after a cached prefix."""
    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device).manual_seed(seed)
    rows, contexts = reqs * chain, contexts[:reqs]
    pages = [-(-(n + chain) // PAGE) for n in contexts]
    order = torch.randperm(sum(pages) + 2, generator=g, device=device).int()
    tables = torch.full((reqs, WIDTH), 2**31 - 1, dtype=torch.int32, device=device)
    for r, mine in enumerate(order[: sum(pages)].split(pages)):
        tables[r, : len(mine)] = mine
    tables[1:, :shared] = tables[0, :shared]
    codes, scales = _keys(len(order) * PAGE, g)
    codes = codes.reshape(len(order), PAGE * ix.DIM)
    plane = torch.cat((codes, scales.view(len(order), PAGE).view(torch.uint8)), 1)
    x = (4 * torch.randn(rows, H, generator=g, device=device)).bfloat16()
    first = torch.tensor(contexts, device=device)
    at = (first[:, None] + torch.arange(chain, device=device)).flatten()
    step = Step(None, (first + chain).int(), tables, plane)
    locs = [step.slots(r, a) for r, a in enumerate(at.split(chain))]
    pool = torch.randint(0, 256, (len(order) * PAGE, KD), generator=g, dtype=torch.uint8, device=device)  # fmt: skip
    none = torch.empty((rows, 0), dtype=torch.int32, device=device)
    step.batch = ref.Batch(
        x=x, slots=none, lens=none[:, 0:0].sum(1).int(), locs=torch.cat(locs),
        positions=at, pool=pool.view(E4M3), chain=chain,
    )  # fmt: skip
    return step


def _outputs(launcher, step: Step, plane=None) -> Outputs:
    rows, device = step.batch.rows, launcher.device
    front = launcher.outputs(step.batch, step.plane if plane is None else plane)
    slots = torch.full((rows, TOPK), -7, dtype=torch.int32, device=device)
    return Outputs(front, slots, torch.full((rows,), -7, dtype=torch.int32, device=device))  # fmt: skip


def _select(launcher, step: Step, front: ix.Front, plane, slots, counts) -> None:
    words = torch.zeros(index_topk.WORDS, dtype=torch.int64, device=launcher.device)
    index_topk.launch_gluon_glm5_index_topk_gfx950(
        words, front.q, front.q_scales, front.weights, step.lens, step.tables, plane,
        softmax_scale=SCALE, q_len_per_req=step.batch.chain, out=slots,
        lens_out=counts, trace_buf=None,
    )  # fmt: skip


def _two_launches(launcher, layer, step: Step) -> Outputs:
    out = _outputs(launcher, step)
    launcher.launch(layer, step.batch, out.front)
    _select(launcher, step, out.front, out.front.plane, out.slots, out.counts)
    torch.cuda.synchronize()
    return out


def _run(joined, layer, step: Step, plane) -> Outputs:
    out = _outputs(joined.launcher, step, plane)
    joined.launch(layer, step, out)
    torch.cuda.synchronize()
    return out


def _assert_same(got: Outputs, want: Outputs, what, rows=slice(None)) -> None:
    for name in FRONT:
        a, b = getattr(got.front, name), getattr(want.front, name)
        if name not in ("cache", "plane"):
            a, b = a[rows], b[rows]
        assert torch.equal(bits(a), bits(b)), (what, name)
    assert torch.equal(got.counts[rows], want.counts[rows]), what
    a, b = (o.slots[rows].sort(1).values for o in (got, want))
    assert torch.equal(a, b), (what, "slots", (a != b).sum(1).tolist())


def _best_keys(step: Step, front: ix.Front, req: int, n: int, seed: int):
    """``n`` keys that score higher in all rows of request ``req`` than the
    keys of :func:`_step`, and their scales."""
    g = torch.Generator(step.plane.device).manual_seed(seed)
    mine = slice(req * step.batch.chain, (req + 1) * step.batch.chain)
    query, weights = front.index_query()[mine].float(), front.weights[mine].float()
    along = torch.einsum("rh,rhd->rd", weights, query)
    along = (along / along.norm(dim=1, keepdim=True)).sum(0)
    keys = torch.randn(1 << 16, ix.DIM, generator=g, device=g.device)
    keys += 2 * ix.DIM**0.5 * along / along.norm()
    dots = torch.einsum("rhd,kd->rhk", query, keys).clamp(min=0)
    lowest = torch.einsum("rh,rhk->rk", weights, dots).amin(0)
    keys = keys[lowest.topk(n).indices]
    assert lowest.topk(n).values[-1] > 0
    scales = keys.abs().amax(-1) / 448
    codes = (keys / scales[:, None]).to(E4M3).view(torch.uint8)
    return codes, scales * 4 * LOUD


def _early_plane(step: Step, front: ix.Front, kind: str) -> torch.Tensor:
    """The plane before the launch with ``kind`` keys at the new positions."""
    plane, locs = step.plane.clone(), step.batch.locs
    if kind == "nan":
        _put(plane, locs, 0xFF, float("nan"))
    else:
        chain = step.batch.chain
        for r, mine in enumerate(locs.split(chain)):
            _put(plane, mine, *_best_keys(step, front, r, chain, 1))
    return plane


def _wrong_early(launcher, step: Step, want: Outputs, plane) -> torch.Tensor:
    """The requests ``[requests]`` that a selection from ``plane``, as it is
    before the launch, gets wrong."""
    slots, counts = torch.empty_like(want.slots), torch.empty_like(want.counts)
    _select(launcher, step, want.front, plane, slots, counts)
    wrong = (slots.sort(1).values != want.slots.sort(1).values).any(1)
    return wrong.view(len(step.lens), -1).any(1)


# --- New keys ----------------------------------------------------------------

# The keys lie in steps of 32,768. A task has the first three in LDS before the
# launch has a query, and gets the others while it scores.
CONTEXTS = [
    (2_302, 2_500),  # new keys on two pages, in two blocks of the deal
    (32_766, 40_000),  # in two steps
    (97_000, 9_000),
    (3_000, 131_069),  # a second request's keys, after the first three steps
    (240_000, 300_001),
    (1_500, 60_000),  # a request that keeps every key, without any score
    (1_000, 0),
]


@pytest.mark.parametrize("reqs,chain", SHAPES)
@pytest.mark.parametrize("kind", ["nan", "best"])
def test_equals_the_front_and_the_selection(
    launcher, layer, loud, joined, reqs, chain, kind
):
    """The keys before the launch are NaN where most new keys are selected, or
    the best of all where few are."""
    layer = loud if kind == "nan" else layer
    wrong = []
    for seed, contexts in enumerate(CONTEXTS):
        step = _step(reqs, chain, contexts, seed)
        want = _two_launches(launcher, layer, step)
        plane = _early_plane(step, want.front, kind)
        wrong.append(_wrong_early(launcher, step, want, plane))
        for turn in range(2):  # both copies of the words
            got = _run(joined, layer, step, plane)
            _assert_same(got, want, (contexts, turn))
            assert not joined.words.any()
    assert torch.stack(wrong).any(0).all()


@pytest.mark.parametrize("reqs,chain", [(1, 4), (1, 6), (2, 4), (2, 6)])
@pytest.mark.parametrize("kind", ["nan", "best"])
def test_requests_that_fill_their_block_table(
    launcher, layer, loud, joined, reqs, chain, kind
):
    """About 2^20 keys a request; the new ones are the last."""
    layer = loud if kind == "nan" else layer
    full = WIDTH * PAGE - chain
    step = _step(reqs, chain, (full, full - 70), 8)
    want = _two_launches(launcher, layer, step)
    plane = _early_plane(step, want.front, kind)
    assert _wrong_early(launcher, step, want, plane).all()
    for turn in range(2):
        _assert_same(_run(joined, layer, step, plane), want, turn)


@pytest.mark.parametrize("chain", [1, 4, 6])
def test_two_requests_that_share_a_prefix(launcher, layer, joined, chain):
    """Both read the shared pages, and each writes its new keys behind them."""
    step = _step(2, chain, (97_000, 64_100), 10, shared=1_000)
    want = _two_launches(launcher, layer, step)
    plane = _early_plane(step, want.front, "best")
    assert _wrong_early(launcher, step, want, plane).all()
    for turn in range(2):
        _assert_same(_run(joined, layer, step, plane), want, turn)


@pytest.mark.parametrize("equal", [False, True])
@pytest.mark.parametrize("kind", ["nan", "best"])
@pytest.mark.parametrize("reqs,chain", [(1, 4), (1, 6), (2, 4), (2, 6)])
def test_new_keys_of_a_task_that_is_scored_again(
    launcher, layer, loud, joined, reqs, chain, kind, equal
):
    """The best keys lie with the tasks of the new ones, more than a task can
    list, so the selectors score those tasks again. ``equal``: all of them
    have one score."""
    layer = loud if kind == "nan" else layer
    step = _step(reqs, chain, (131_070, 200_000), 7)
    front = _two_launches(launcher, layer, step).front
    for r, n in enumerate(step.lens.tolist()):
        dealt = ix.dealt(n, launcher.device)
        new = torch.arange(n - chain, n, device=dealt.device)
        owners = dealt[torch.isin(dealt, new).any(1)]
        most = 600 // len(owners) * 3  # of a task: rows select 1,800 of them
        at = owners[:, :most][owners[:, :most] < n - chain].long()
        codes, scales = _best_keys(step, front, r, len(at), 2)
        if equal:
            codes, scales = codes[:1], scales[:1]
        _put(step.plane, step.slots(r, at), codes, scales / 4)
    want = _two_launches(launcher, layer, step)
    plane = _early_plane(step, want.front, kind)
    assert _wrong_early(launcher, step, want, plane).all()
    for turn in range(2):
        _assert_same(_run(joined, layer, step, plane), want, turn)


def _chain_of_steps(reqs: int, chain: int, seed: int) -> list[Step]:
    """Decode steps on one plane, each after the keys of the one before."""
    contexts, steps = torch.tensor((2_301, 65_530)[:reqs]), []
    last = _step(reqs, chain, (contexts + 3 * chain).tolist(), seed)
    for i in range(3):
        step = _step(reqs, chain, (contexts + i * chain).tolist(), seed + i)
        step = replace(step, tables=last.tables, plane=last.plane)
        at = step.batch.positions.split(chain)
        locs = torch.cat([step.slots(r, a) for r, a in enumerate(at)])
        step.batch = replace(step.batch, locs=locs, pool=last.batch.pool)
        steps.append(step)
    return steps


def test_decode_steps_in_graphs(launcher, loud, joined):
    """Graphs of three decode steps each, replayed in turn on one state. A
    step reads its own keys and those of the steps before. A plane holds keys
    of the replay before at all of these places, then NaN."""
    graphs = []
    for seed, (reqs, chain) in enumerate(((1, 6), (2, 6), (1, 4), (2, 3))):
        steps = _chain_of_steps(reqs, chain, 10 * seed)
        plane = steps[0].plane.clone()
        _put(plane, torch.cat([s.batch.locs for s in steps]), 0xFF, float("nan"))
        want, before = [], plane
        for step in steps:
            want.append(_two_launches(launcher, loud, replace(step, plane=before)))
            before = want[-1].front.plane
        outs = [_outputs(launcher, step, plane) for step in steps]
        for out in outs[1:]:
            out.front.plane = outs[0].front.plane
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for step, out in zip(steps, outs):
                joined.launch(loud, step, out)
        graphs.append((graph, steps, outs, want, plane))
    for turn, g in enumerate((0, 1, 2, 3, 3, 1, 0, 0, 2, 1, 3, 0)):
        graph, steps, outs, want, plane = graphs[g]
        if turn % 3:
            outs[0].front.plane.copy_(plane)
        for out in outs:
            out.slots.fill_(-7)
            out.front.query.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert not joined.words.any()
        for i, (step, got, right) in enumerate(zip(steps, outs, want)):
            keys = [ix.plane_rows(o.front.plane, step.batch.locs) for o in (got, right)]
            for a, b in zip(*keys):
                assert torch.equal(bits(a), bits(b)), (turn, i)
            # The outputs share a plane, which all three steps have changed.
            got = replace(got, front=replace(got.front, plane=right.front.plane, cache=right.front.cache))  # fmt: skip
            _assert_same(got, right, (turn, i))


def test_row_counts_change_between_launches(launcher, layer, joined):
    """A launch clears what one of another shape left."""
    for seed, (reqs, chain) in enumerate(((1, 4), (2, 6), (1, 1), (2, 2), (1, 6), (1, 6), (2, 1), (2, 6))):  # fmt: skip
        step = _step(reqs, chain, (20_000, 2_100), 30 + seed)
        want = _two_launches(launcher, layer, step)
        got = _run(joined, layer, step, _early_plane(step, want.front, "best"))
        _assert_same(got, want, seed)


def test_state_survives_a_release(launcher, layer, joined):
    """A launch needs nothing but its caller's buffers, and allocates none."""
    step = _step(1, 6, (50_000,), 40)
    want = _two_launches(launcher, layer, step)
    plane = _early_plane(step, want.front, "best")
    out = _outputs(launcher, step, plane)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        joined.launch(layer, step, out)
    for cycle in range(4):
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        joined.launch(layer, step, out)
        for _ in range(cycle):
            graph.replay()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
        torch.cuda.synchronize()
        for state in (joined.local, joined.counts, joined.words):
            kept = state.cpu()
            state.fill_(-7)
            state.copy_(kept)
        for launch in (graph.replay, lambda: joined.launch(layer, step, out)):
            out.slots.fill_(-7)
            out.front.plane.copy_(plane)
            launch()
            torch.cuda.synchronize()
            _assert_same(out, want, cycle)


# --- Rows that are not finite, padding rows ----------------------------------


@pytest.mark.parametrize("reqs,chain,broken", [(1, 6, (4, 5)), (2, 4, (0, 3)), (2, 6, (5, 11))])  # fmt: skip
def test_rows_that_are_not_finite(launcher, layer, joined, reqs, chain, broken):
    """The launch ends, and the rows before such a row, which do not see its
    key, keep every bit."""
    step = _step(reqs, chain, (90_000, 20_000), 50)
    x = step.batch.x.clone()
    for r, kind in zip(broken, (float("nan"), float("inf")), strict=True):
        x[r] = kind
    step.batch = replace(step.batch, x=x)
    want = _two_launches(launcher, layer, step)
    plane = _early_plane(step, want.front, "nan")
    rows = torch.arange(reqs * chain)
    sees = [(rows >= r) & (rows // chain == r // chain) for r in broken]
    rows = rows[~(sees[0] | sees[1])].to(x.device)
    for turn in range(3):
        _assert_same(_run(joined, layer, step, plane), want, turn, rows)


@pytest.mark.parametrize("slot", (-1, None, 2**40 + 1))
@pytest.mark.parametrize("position", (-1, 2**40))
def test_rows_outside_the_table_and_the_plane(launcher, layer, joined, slot, position):
    """A row whose slot is not in the plane (None: one past it) stores no key,
    so its place keeps the key that the plane has there."""
    step = _step(2, 4, (40_000, 3_000), 51)
    front = _two_launches(launcher, layer, step).front
    step.plane = _early_plane(step, front, "best")
    locs, positions = step.batch.locs.clone(), step.batch.positions.clone()
    for bad in (1, 7):
        locs[bad] = len(step.batch.pool) if slot is None else slot
        positions[bad] = position
    step.batch = replace(step.batch, locs=locs, positions=positions)
    want = _two_launches(launcher, layer, step)
    for turn in range(2):
        _assert_same(_run(joined, layer, step, step.plane), want, turn)


# --- Large planes, memory borders, compiled kernels ---------------------------


def test_plane_past_31_bits(launcher, layer, joined):
    """Keys on the last pages of a plane of more than 2^31 bytes."""
    step = _step(2, 4, (2_300, 40_000), 60)
    want = _two_launches(launcher, layer, step)
    early = _early_plane(step, want.front, "best")
    pages = (2**31 + 2**28) // ix.PAGE_BYTES
    first = pages - len(early)
    large = torch.empty(pages, ix.PAGE_BYTES, dtype=torch.uint8, device=early.device)
    large[first:] = early
    cache = torch.empty(pages * PAGE, KD, dtype=E4M3, device=early.device)
    used = step.tables != 2**31 - 1
    far = replace(
        step,
        batch=replace(step.batch, locs=step.batch.locs + first * PAGE),
        tables=(step.tables + first * used.int()).int(),
    )
    out = _outputs(launcher, step)
    out.front = replace(out.front, plane=large, cache=cache)
    joined.launch(layer, far, out)
    torch.cuda.synchronize()
    assert torch.equal(large[first:], want.front.plane)
    slots = out.slots - first * PAGE
    assert torch.equal(slots.sort(1).values, want.slots.sort(1).values)


def _launches_next_to_unmapped_memory(_: int, d: dims.Dims) -> None:
    """Every operand ends, then starts, where mapped memory does. A load or
    store outside of one aborts the process, also one whose value is dropped."""
    launcher = ix.Launcher(d)
    layer = ix.IndexLayer.random(3, launcher.device, d)
    wants = []
    for reqs, chain in ((1, 1), (1, 4), (1, 6), (2, 4), (2, 6)):
        for contexts in ((33_000, 2_100), (150, 0)):
            step = _step(reqs, chain, contexts, 70)
            # A table no wider than the longer request needs.
            width = -(-int(step.lens.max()) // PAGE)
            step.tables = step.tables[:, :width].contiguous()
            wants.append((step, _two_launches(launcher, layer, step)))
    for place in ("end", "start"):
        guard = GuardedMemory(launcher.device, place=place)
        edge = guard.copy(layer)
        launcher.table = guard.copy(launcher.table)
        joined = Joined(launcher)
        for name in ("local", "counts", "words"):
            setattr(joined, name, guard.copy(getattr(joined, name)))
        for i, (step, want) in enumerate(wants):
            out = guard.copy(_outputs(launcher, step))
            joined.launch(edge, guard.copy(step), out)
            torch.cuda.synchronize()
            _assert_same(out, want, (place, i))


@pytest.mark.parametrize("d", DIMS.values(), ids=DIMS)
def test_operands_next_to_unmapped_memory(d):
    """In a process of its own, which a fault takes down."""
    mp.spawn(_launches_next_to_unmapped_memory, args=(d,), nprocs=1)


def test_no_compile_for_other_batches(launcher, layer, joined):
    """Lengths, slots, positions, cache sizes and table widths compile nothing
    new, nor do rows that start inside a tensor."""
    step = _step(2, 4, (3_000, 40_000), 80)
    _run(joined, layer, step, step.plane)
    with assert_no_triton_compile(index_select.gluon_glm5_index_select_gfx950):
        for contexts in ((5, 40_000), (130_000, 63)):
            step = _step(2, 4, contexts, 81)
            step.tables = step.tables[:, :2_101].contiguous()
            _run(joined, layer, step, step.plane)
            step.lens, step.tables = ix.inside(step.lens), ix.inside(step.tables)
            step.batch.locs = ix.inside(step.batch.locs)
            step.batch.positions = ix.inside(step.batch.positions)
            _run(joined, layer, step, step.plane)


def test_shapes_without_a_launch():
    for rows, chain in ((7, 7), (18, 6), (5, 4)):
        with pytest.raises(ValueError):
            index_select.index_select_plan(ref.D, rows, chain)
