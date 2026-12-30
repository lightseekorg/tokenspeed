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
"""The stages of the GLM-5.3 FFN launch against the regular path's math."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import assert_no_triton_compile, file_rendezvous, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from glm5_ffn_testing import (  # noqa: E402
    Layer,
    RegularFfn,
    exact_keys,
    exact_moe,
    random_layer,
    rmsnorm,
)
from guarded_memory import GuardedMemory  # noqa: E402
from monokernel_testing import mxfp4  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (  # noqa: E402
    dims,
    ffn_input,
    ffn_layer,
    ffn_route,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import (  # noqa: E402
    dequantize_mxfp4,
)

GROUPS = {"tp8": dims.GLM53_TP8, "tp4": dims.GLM53_TP4}
# The front reads the same operands at either size.
D = dims.GLM53_TP8
H = D.hidden
ROWS = (1, 2, 4, 6, 8, 12)


def _rows(rows: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    scale = torch.logspace(-1, 2, rows)[:, None]
    return (torch.randn(rows, H, generator=g) * scale).bfloat16().cuda()


def _norm(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (1 + torch.randn(H, generator=g) / 8).bfloat16().cuda()


@gluon.jit
def _input_kernel(wbuf, a, norm, tiles, exponents, XQ: gl.constexpr, PLAN: gl.constexpr, R: gl.constexpr, H: gl.constexpr, SPLIT: gl.constexpr, EARLY: gl.constexpr):  # fmt: skip
    """A row task on each of the first CTAs. Then every CTA receives all rows
    and copies its LDS out."""
    NW: gl.constexpr = gl.num_warps()
    RP: gl.constexpr = ffn_input.padded_rows(R)
    t = gl.program_id(0)
    mb = mailbox.Mailbox(wbuf, gl.full([], 1, gl.int32), PLAN, None)
    if t < R:
        loaded = ffn_input.issue_row(a, norm, t, H)
        ffn_input.row_stage(mb, loaded, t, wbuf, XQ, H, SPLIT, "row")
    lds = ffn_input.allocate(RP, H)
    ffn_input.receive(mb, wbuf, XQ, lds, R, H, EARLY)
    tiles += t * (H // 2048 * RP * 16 * 64)
    exponents += t * (H // 2048 * RP * 16 * 4)
    _dump(
        lds[0],
        tiles,
        RP,
        64,
        gl.BlockedLayout([1, 1, 8], [1, 8, 8], [NW, 1, 1], [2, 1, 0]),
    )
    _dump(
        lds[1],
        exponents,
        RP,
        4,
        gl.BlockedLayout([1, 1, 1], [1, 16, 4], [NW, 1, 1], [2, 1, 0]),
    )


@gluon.jit
def _dump(pieces, out, RP: gl.constexpr, V: gl.constexpr, L: gl.constexpr):
    r = gl.arange(0, RP, gl.SliceLayout(1, gl.SliceLayout(2, L)))[:, None, None]
    k = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, L)))[None, :, None]
    v = gl.arange(0, V, gl.SliceLayout(0, gl.SliceLayout(1, L)))[None, None, :]
    for c in gl.static_range(len(pieces)):
        gl.store(out + ((c * RP + r) * 16 + k) * V + v, pieces[c].load(L))


def _received(a, w, split: int, early: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """The codes ``[CTA, R, H / 2]`` and exponents ``[CTA, R, H / 32]`` in the
    LDS of ``R + 2`` CTAs, in the order of K."""
    rows = a.shape[0]
    grid, pieces = rows + 2, H // int(ffn_input.PIECE)
    shape = (grid, pieces, max(4, 1 << (rows - 1).bit_length()), 16)
    tiles = torch.zeros(*shape, 64, dtype=torch.uint8, device="cuda")
    exponents = torch.zeros(*shape, 4, dtype=torch.uint8, device="cuda")
    table, plan = ffn_layer.word_table(D), ffn_layer.ffn_plan(D, rows)
    wbuf = torch.zeros(table.words, dtype=torch.int64, device="cuda")
    _input_kernel[(grid,)](
        wbuf, a, w, tiles, exponents, table.offset("xq"), plan.key, rows, H, split,
        early, num_warps=dims.NUM_WARPS, **extern_compile_options(),
    )  # fmt: skip
    # In each 2 split k-iterations, place split i + s holds iteration 2 s + i.
    pair = [split * (k % 2) + k // 2 for k in range(2 * split)]
    order = [first + k for first in range(0, 16, 2 * split) for k in pair]
    return tuple(
        x[:, :, :rows, order].transpose(1, 2).reshape(grid, rows, -1)
        for x in (tiles, exponents)
    )


@pytest.mark.parametrize("early", (False, True))
@pytest.mark.parametrize("split", (4, 8))
@pytest.mark.parametrize("rows", ROWS)
def test_input_rows_match_the_regular_quantizer(rows, split, early):
    """The row tasks' MXFP4 rows on every CTA: the regular path's bytes."""
    a, w = _rows(rows, 1), _norm(2)
    codes, scales = mxfp4(rmsnorm(a, w))
    got, exponents = _received(a, w, split, early)
    assert torch.equal(exponents, scales.view(rows, -1).expand_as(exponents))
    assert torch.equal(got, codes.view(rows, -1).expand_as(got))


def test_rows_of_equal_codes_arrive():
    """Sixteen equal codes a word, for every code that a run of equal values
    gives: no word may read as one that has not arrived."""
    blocks = torch.zeros(H // 32, 32)
    blocks[0:16] = -1.5  # code -6: all ones
    blocks[16:32] = 1.5  # 6
    blocks[32:48] = 0.0
    blocks[48:64, :16] = -(2.0**-10)  # sixteen of -0, then of 6
    blocks[48:64, 16:] = 1.5
    blocks[64:80] = -1.0  # -4
    # The rest brings the mean square to 1, so the norm keeps the values.
    left = H - blocks.square().sum()
    blocks[80:] = torch.sqrt(left / blocks[80:].numel())
    a = blocks.view(1, H).repeat(4, 1).bfloat16().cuda()
    a[1] = -a[1]
    w = torch.ones(H, dtype=torch.bfloat16, device="cuda")
    codes, scales = mxfp4(rmsnorm(a, w))
    codes, scales = codes.view(4, -1), scales.view(4, -1)
    words = codes.contiguous().view(torch.int64)
    for word in (-1, 0x7777777777777777, 0, 0x8888888888888888 - 2**64):
        assert (words == word).any(), word
    got, exponents = _received(a, w, 8, False)
    want = dequantize_mxfp4(codes, scales)
    for cta in range(len(got)):
        assert torch.equal(exponents[cta], scales)
        # -0 may arrive as 0: the same value.
        assert torch.equal(dequantize_mxfp4(got[cta], exponents[cta]), want)


@gluon.jit
def _router_kernel(wbuf, a, norm, gate, LG: gl.constexpr, R: gl.constexpr, H: gl.constexpr):  # fmt: skip
    t = gl.program_id(0)
    b = ffn_route.issue_router(t, True, gate, H)
    k0 = t // (ffn_route.EXPERTS // ffn_route.TILE) * ffn_route.SLICE
    piece = ffn_input.issue_columns(a, norm, k0, ffn_route.SLICE, R, H)
    ffn_route.router_stage(t, b, piece, wbuf, LG, R)


def _partials(wbuf: torch.Tensor, first: int) -> torch.Tensor:
    """The FP32 partials ``[slices, MAX_ROWS, 256]`` of ``lg``'s words, NaN
    where no word arrived."""
    slices = H // int(ffn_route.SLICE)
    n = slices * 16 * int(ffn_route.TASK_WORDS)
    raw = wbuf[first : first + n]
    parts = torch.where(raw == 0, -1, ~raw).view(torch.float32)
    parts = parts.view(slices, 16, dims.MAX_ROWS, 16)
    return parts.transpose(1, 2).reshape(slices, dims.MAX_ROWS, 256)


@pytest.mark.parametrize("rows", ROWS)
def test_router_partials_match_torch(rows):
    """Every router task's words, against FP64 math on the same BF16 rows."""
    a, w = _rows(rows, 3), _norm(4)
    g = torch.Generator().manual_seed(6)
    gate = (torch.randn(256, H, generator=g) / 64).bfloat16().cuda()
    table = ffn_layer.word_table(D)
    wbuf = torch.zeros(table.words, dtype=torch.int64, device="cuda")
    first = table.offset("lg")
    _router_kernel[(ffn_route.router_tasks(H),)](
        wbuf, a, w, gate, first, rows, H,
        num_warps=dims.NUM_WARPS, **extern_compile_options(),
    )  # fmt: skip
    got = _partials(wbuf, first)
    assert got[:, rows:].isnan().all()  # unused rows publish nothing
    x = (a.float() * w.float()).bfloat16().double()
    slices = len(got)
    x = x.view(rows, slices, -1).transpose(0, 1)
    b = gate.double().view(256, slices, -1).permute(1, 2, 0)
    # The error of an FP32 sum of 512 products scales with their magnitudes.
    size = x.abs() @ b.abs()
    assert ((got[:, :rows].double() - x @ b).abs() <= 2**-21 * size).all()


@gluon.jit
def _pick_kernel(wbuf, bias, scale, tables, LG: gl.constexpr, RT: gl.constexpr, PLAN: gl.constexpr, R: gl.constexpr, H: gl.constexpr):  # fmt: skip
    """A pick task a CTA, then the table that every CTA builds."""
    t = gl.program_id(0)
    lane = gl.arange(0, 512, mailbox.lane_layout(gl.num_warps()))
    mb = mailbox.Mailbox(wbuf, gl.full([], 1, gl.int32), PLAN, None)
    of_row = gl.load(scale + lane * 0 + t)
    ffn_route.pick_stage(mb, t, of_row, bias, wbuf, LG, RT, H, "pick")
    unit_smem, take_smem = ffn_route.read_table(mb, wbuf, RT, R)
    out = tables + t * 4096
    gl.store(out + lane, unit_smem.gather(lane % 128, 0), mask=lane < 128)
    TAKES: gl.constexpr = take_smem.type.shape[0]
    for k in gl.static_range((TAKES + 511) // 512):
        at = k * 512 + lane
        got = take_smem.gather(at % TAKES, 0)
        gl.store(out + 128 + at, got, mask=at < TAKES)


def _logits(case: str, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 logits ``[rows, 256]`` and selection biases ``[256]``."""
    g = torch.Generator().manual_seed(rows)
    bias = torch.randn(256, generator=g) / 16
    grid = torch.arange(256) / 32 - 4
    if case == "tied":  # every score equal: the lowest experts win
        return torch.full((rows, 256), 0.25), torch.zeros(256)
    if case == "close":  # many scores within a BF16 step
        return torch.randn(rows, 256, generator=g) / 4, torch.zeros(256)
    if case == "faint":  # scores that an FP32 sum with a bias near 7 cuts
        return torch.randn(rows, 256, generator=g) / 2 - 10, torch.full((256,), 7.0)
    logits = torch.stack([grid[torch.randperm(256, generator=g)] for _ in range(rows)])
    if case == "checkpoint":  # biases as large and as close as a checkpoint's
        return logits, 6.8 + 0.3 * torch.rand(256, generator=g)
    if case == "same":  # one expert set for all rows
        return logits[:1].expand(rows, -1).clone(), bias
    if case == "distinct":  # no expert twice
        order = torch.randperm(256, generator=g)[: 8 * rows].view(rows, 8)
        return (logits / 8).scatter_add(1, order, torch.full((rows, 8), 4.0)), bias
    return logits, bias


def _step(x: torch.Tensor, bits: int) -> torch.Tensor:
    """The spacing at ``x`` of floats with ``bits`` explicit significand bits."""
    return torch.exp2(torch.floor(torch.log2(x.abs().clamp(min=1e-30))) - bits)


CASES = ("random", "close", "same", "distinct", "tied", "checkpoint", "faint")


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("rows", ROWS)
def test_picks_match_torch_but_for_near_ties(rows, case):
    """The pick tasks and the table that every CTA groups from their words.

    The reference is FP64. A key (score + bias) is off by half a BF16 step of
    the score, by what half a BF16 step of the logit moves the score, and by
    half an FP32 step of the sum. Two keys can only swap within their two
    errors: a pick that is not the reference's must be that close to its 8th.
    """
    logits, bias = _logits(case, rows)
    slices = H // int(ffn_route.SLICE)
    scale = torch.logspace(-1, 1, dims.MAX_ROWS)
    g = torch.Generator().manual_seed(5)
    # Garbage in unused rows does not matter.
    parts = torch.randn(slices, dims.MAX_ROWS, 256, generator=g)
    parts[-1, :rows] = logits / scale[:rows, None] - parts[:-1, :rows].sum(0)
    table, plan = ffn_layer.word_table(D), ffn_layer.ffn_plan(D, rows)
    wbuf = torch.zeros(table.words, dtype=torch.int64, device="cuda")
    by_task = parts.view(slices, dims.MAX_ROWS, 16, 16).transpose(1, 2)
    encoded = ~by_task.contiguous().view(-1).view(torch.int64)
    first, rt = table.offset("lg"), table.offset("rt")
    wbuf[first : first + encoded.numel()] = encoded.cuda()
    tables = torch.zeros(rows, 4096, dtype=torch.int32, device="cuda")
    _pick_kernel[(rows,)](
        wbuf, bias.cuda(), scale.cuda(), tables, first, rt, plan.key, rows, H,
        num_warps=dims.NUM_WARPS, **extern_compile_options(),
    )  # fmt: skip
    words = ~wbuf[rt : rt + rows * int(ffn_route.RT_WORDS)].view(rows, -1)[:, :8].cpu()
    expert = (words >> 16) & 0xFF
    weight = (words & 0xFFFF).to(torch.int32).to(torch.uint16).view(torch.bfloat16)

    exact = parts[:, :rows].double().sum(0) * scale[:rows, None].double()
    score = torch.sigmoid(exact)
    key = score + bias.double()
    if case == "tied":
        assert torch.equal(expert, torch.arange(8).expand(rows, -1))
    best = key.topk(8, dim=1)
    # 2^-18: the FP32 sum of the logit's partials; 2%: second-order terms.
    of_logit = (_step(exact, 7) / 2 + 2**-18) * score * (1 - score)
    error = 1.02 * (_step(score, 7) / 2 + of_logit) + _step(key, 23) / 2
    for r in range(rows):
        picks = set(expert[r].tolist())
        assert len(picks) == 8
        swapped = sorted(picks ^ set(best.indices[r].tolist()))
        for e in swapped:
            near = 2 * error[r, swapped].max()
            assert (key[r, e] - best.values[r, 7]).abs() <= near, (r, e)
    ordered, off = key.gather(1, expert), error.gather(1, expert)
    late = ordered[:, 1:] - ordered[:, :-1]
    assert (late <= off[:, 1:] + off[:, :-1]).all()
    # Relative errors: a score's rounding and its logit's, the sum's, the
    # quotient's and the scaled weight's, 2^-9 each.
    top, x = score.gather(1, expert), exact.gather(1, expert)
    ideal = dims.ROUTED_SCALE * top / top.sum(1, keepdim=True)
    of_score = (1 + x.abs() * (1 - top)).amax(1, keepdim=True)
    assert ((weight.double() / ideal - 1).abs() <= 2**-9 * (3.1 + 2 * of_score)).all()

    # The table, from the published picks alone.
    order = list(dict.fromkeys(expert.flatten().tolist()))  # by first pick
    of_unit = {e: u + 1 for u, e in enumerate(order)}
    bits = weight.view(torch.int16).to(torch.int32) << 16
    wide = int(ffn_route.take_rows(rows))
    want = torch.zeros(len(order) + 1, wide, dtype=torch.int32)
    want[0, :rows] = 0x3F800000 | 0x80 | dims.TOP_K  # the shared expert, weight 1
    for r in range(rows):
        for slot, e in enumerate(expert[r].tolist()):
            want[of_unit[e], r] = bits[r, slot] | 0x80 | slot
    for got in tables.cpu():
        assert got[: len(order) + 1].tolist() == [len(order) + 1, *order]
        assert torch.equal(got[128 : 128 + want.numel()].view_as(want), want)


class _Launcher:
    """One rank's FFN launches: the group and the state of the launches."""

    def __init__(self, rank: int, d: dims.Dims):
        self.rank, self.device = rank, torch.device(f"cuda:{rank}")
        self.dims = d
        ctx = get_or_create_context(heap_size=256 << 20)
        self.group = IrisGroup(ctx, dist.group.WORLD, rank, self.device)
        self.table = ffn_layer.word_table(d)
        self.wbuf = ctx.zeros((self.table.words,), dtype=torch.int64)
        self.counts = torch.zeros(dims.GRID, dtype=torch.int32, device=self.device)
        self.group.finish_prepare()
        self.bases = self.group.bases

    def layer(self, seed: int, pool: int) -> Layer:
        return random_layer(self.rank, seed, pool, self.device, self.dims)

    def rows(self, rows: int, generator: torch.Generator) -> torch.Tensor:
        x = torch.randn(rows, H, generator=generator, device=self.device)
        return (4 * x).bfloat16()

    def call(self, run: Callable, layer: Layer, a: torch.Tensor, out: torch.Tensor):
        plan = ffn_layer.ffn_plan(self.dims, a.shape[0])
        run(
            plan, self.wbuf, self.counts, self.bases, self.rank, a, out,
            layer.norm, layer.gate, layer.bias, layer.kernel_experts, None, None,
        )  # fmt: skip

    def launch(self, layer: Layer, a: torch.Tensor, out: torch.Tensor) -> None:
        self.call(ffn_layer.launch_gluon_glm5_ffn_gfx950, layer, a, out)

    def result(self, layer: Layer, a: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(a)
        self.launch(layer, a, out)
        torch.cuda.synchronize()
        return out

    def compile(self, layer: Layer, rows: set[int]) -> None:
        """Compile the launches of ``rows`` on every rank: a launch polls for
        the other ranks' words and must not wait for a rank that compiles."""
        for r in sorted(rows):
            a = torch.zeros(r, H, dtype=torch.bfloat16, device=self.device)
            self.call(ffn_layer.compile_gluon_glm5_ffn_gfx950, layer, a, a)
        dist.barrier()

    def picks(self, rows: int) -> torch.Tensor:
        """The pick words ``[rows, 8]`` of the last launch."""
        copy = (int(self.counts[0]) - 1) % 2
        first = self.table.offset("rt") + copy * self.table.copy_words("rt")
        width = int(ffn_route.RT_WORDS)
        words = ~self.wbuf[first : first + rows * width].view(rows, width)
        return words[:, : dims.TOP_K]


def _rank_worker(
    rank: int, init_method: str, d: dims.Dims, body: Callable, args: tuple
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
        body(_Launcher(rank, d), *args)
    finally:
        dist.destroy_process_group()


def _on_every_rank(d: dims.Dims, body: Callable, *args) -> None:
    if torch.cuda.device_count() < d.world:
        pytest.skip(f"requires {d.world} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(_rank_worker, args=(init_method, d, body, args), nprocs=d.world)


every_group = pytest.mark.parametrize("d", GROUPS.values(), ids=GROUPS)


def _compile_then_launch(rank: _Launcher) -> None:
    layer = rank.layer(1, 40)
    inputs = {rows: _rows(rows, rows) for rows in (4, 6)}
    for a in inputs.values():
        out = torch.full_like(a, 3)
        rank.call(ffn_layer.compile_gluon_glm5_ffn_gfx950, layer, a, out)
        assert (out == 3).all() and not rank.counts.any() and not rank.wbuf.any()
    dist.barrier()
    with assert_no_triton_compile(ffn_layer.gluon_glm5_ffn_gfx950):
        for launches, rows in enumerate((4, 6, 4), 1):
            rank.result(layer, inputs[rows])
            assert (rank.counts == launches).all()


@every_group
def test_compile_entry_leaves_nothing_to_compile(d):
    """After the compile-only entry, which runs nothing, the launches of the
    same plans compile nothing."""
    _on_every_rank(d, _compile_then_launch)


def _errors(got: torch.Tensor, a: torch.Tensor, moe: torch.Tensor) -> torch.Tensor:
    """Each row's error of ``got - a`` relative to ``moe``."""
    return (got.double() - a.double() - moe).norm(dim=1) / moe.norm(dim=1)


# The picks' error against the FP64 router: half a BF16 step of a score below
# 1 for its own rounding, and a quarter for its logit's, on both keys.
NEAR_TIE = 2 * (2**-9 + 2**-10)


def _tied(layer: Layer, a: torch.Tensor) -> torch.Tensor:
    """The rows whose 8th and 9th expert are too close to tell apart."""
    top = exact_keys(layer, a)[1].topk(dims.TOP_K + 1, dim=1).values
    return top[:, -2] - top[:, -1] <= NEAR_TIE


def _compare_with_fp64(rank: _Launcher) -> None:
    regular = RegularFfn(rank.rank, rank.device, rank.dims)
    counts = (1, 4, 5, 6, 8, 12)
    # Picks on 8 experts: every row picks the same. On 256: nearly all distinct.
    layers = [rank.layer(seed, pool) for seed, pool in ((2, 8), (3, 48), (4, 256))]
    rank.compile(layers[0], set(counts))
    generator = torch.Generator(rank.device).manual_seed(5)
    ours, theirs, left_out = [], [], 0
    for rows in counts:
        for layer in layers:
            a = rank.rows(rows, generator)
            out, picks = rank.result(layer, a), rank.picks(rows)
            reference, regular_picks = regular.run(layer, a)
            moe, exact_picks = exact_moe(layer, a)
            want = exact_picks.sort(1).values
            same = ((picks >> 16) & 0xFF).sort(1).values.eq(want).all(1)
            assert (same | _tied(layer, a)).all(), rows
            same &= regular_picks.sort(1).values.eq(want).all(1)
            left_out += int((~same).sum())
            ours.append(_errors(out, a, moe)[same])
            theirs.append(_errors(reference, a, moe)[same])
    ours, theirs = torch.cat(ours), torch.cat(theirs)
    assert left_out < len(ours) / 4
    assert ours.median() <= 1.02 * theirs.median()
    assert (ours <= 1.05 * theirs).all()


@every_group
def test_launch_is_as_close_to_fp64_as_the_regular_path(d):
    """The whole launch and the regular kernels against the same math in FP64.
    Both round intermediates to BF16 and MXFP4, which is nearly all of their
    error, and the launch adds nothing to it. Its experts are FP64's unless
    the 8th and the 9th nearly tie."""
    _on_every_rank(d, _compare_with_fp64)


# Row counts of a chain of launches: both copies of the words serve every
# order of them, and the chain has an odd length.
CHAIN = (6, 1, 1, 4, 6, 8, 12, 6, 2, 1, 4, 12, 1, 6, 2, 8, 4)


def _run_chain(rank: _Launcher) -> None:
    regular = RegularFfn(rank.rank, rank.device, rank.dims)
    # Three layers: the launch before last, which used the same copy of the
    # words, had other weights and another input.
    layers = [rank.layer(seed, 60) for seed in (6, 7, 8)]
    rank.compile(layers[0], set(CHAIN))
    shape = (len(CHAIN) + 1, dims.MAX_ROWS, H)
    state = torch.zeros(shape, dtype=torch.bfloat16, device=rank.device)
    generator = torch.Generator(rank.device).manual_seed(9)
    skew = torch.Generator().manual_seed(rank.rank)

    def chain(pause: bool) -> None:
        for k, rows in enumerate(CHAIN):
            if pause:
                time.sleep(float(torch.rand((), generator=skew)) / 500)
            rank.launch(layers[k % 3], state[k, :rows], state[k + 1, :rows])

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        chain(False)
    for trial in range(6):
        fresh = 4 * torch.randn(shape, generator=generator, device=rank.device)
        state.copy_(fresh)
        graph.replay()
        torch.cuda.synchronize()
        replayed = state.clone()
        state.copy_(fresh)
        chain(True)
        torch.cuda.synchronize()
        assert torch.equal(state, replayed), trial
        if trial % 3:
            continue
        for k, rows in enumerate(CHAIN):
            layer, a, got = layers[k % 3], state[k, :rows], state[k + 1, :rows]
            want, _ = regular.run(layer, a)
            off = _errors(got, a, want.double() - a.double()) > 0.015
            assert (~off | _tied(layer, a)).all(), (trial, k)


@every_group
def test_chained_launches_match_the_regular_path(d):
    """Launches whose input is the last launch's output, with row counts that
    change from launch to launch: the replay of one captured graph with new
    inputs, and launches of ranks that start at different times, give the same
    bits and the regular path's values. A word that a launch took from an
    earlier one would carry other values."""
    _on_every_rank(d, _run_chain)


def _launch_in_place(rank: _Launcher) -> None:
    layers = [rank.layer(seed, 60) for seed in (6, 7, 8)]
    rank.compile(layers[0], {4, 6, 12})
    generator = torch.Generator(rank.device).manual_seed(10)
    for k, rows in enumerate((4, 6, 12, 6, 4)):
        a = rank.rows(rows, generator)
        want = rank.result(layers[k % 3], a)
        rank.launch(layers[k % 3], a, a)
        torch.cuda.synchronize()
        assert torch.equal(a, want), k


@every_group
def test_a_launch_updates_its_rows_in_place(d):
    """The served launch writes the next layer's input over its own."""
    _on_every_rank(d, _launch_in_place)


def _launch_guarded(rank: _Launcher) -> None:
    layer = rank.layer(11, 60)
    rank.compile(layer, {1, 2, 4, 5, 6, 7, 8, 12})
    generator = torch.Generator(rank.device).manual_seed(12)
    for place in ("end", "start"):
        guard = GuardedMemory(rank.device, place=place)
        guarded = Layer(
            *guard.copy((layer.norm, layer.gate, layer.bias, layer.kernel_experts)),
            layer.routed,
            layer.shared,
        )
        for rows in (1, 2, 4, 5, 6, 7, 8, 12):
            a = rank.rows(rows, generator)
            want = rank.result(layer, a)
            rank.counts, rank.bases = guard.copy((rank.counts, rank.bases))
            a, out = guard.copy((a, torch.zeros_like(a)))
            # Both copies of the words.
            for _ in range(2):
                rank.launch(guarded, a, out.zero_())
                torch.cuda.synchronize()
                assert torch.equal(out, want), (place, rows)


@every_group
def test_no_access_leaves_an_operand(d):
    """Every operand but the words, which lie on the group's shared heap, at
    the end and at the start of a mapping: an access outside of it faults,
    also when the kernel drops the value."""
    _on_every_rank(d, _launch_guarded)


def _launch_bad_rows(rank: _Launcher, rows: int) -> None:
    layer = rank.layer(13, 60)
    rank.compile(layer, {rows})
    healthy = _rows(rows, 3)
    want, want_picks = rank.result(layer, healthy), rank.picks(rows)
    assert want.isfinite().all()
    g = torch.Generator().manual_seed(4)
    bits = torch.randint(-(2**15), 2**15, (H,), generator=g).to(torch.int16)
    broken = {
        1: torch.full((H,), float("nan"), dtype=torch.bfloat16),
        2: torch.full((H,), float("inf"), dtype=torch.bfloat16),
        4: bits.view(torch.bfloat16),
    }
    a = healthy.clone()
    for r, row in broken.items():
        a[r] = row
    good = [r for r in range(rows) if r not in broken]
    # Several launches: both copies of the words, and what LDS holds before
    # the picks, change.
    for _ in range(4):
        out, picks = rank.result(layer, a), rank.picks(rows)
        for r in range(rows):
            assert len(set((picks[r] >> 16).tolist())) == dims.TOP_K, r
        assert ((picks >> 16) < dims.EXPERTS).all()
        assert torch.equal(picks[good], want_picks[good])
        # The broken rows' experts change the order in which a good row's
        # routes add up in FP32, so a rank's part can round to the next BF16.
        moe = want[good].double() - healthy[good].double()
        assert (_errors(out[good], healthy[good], moe) < 2**-12).all()
        # The failure stays visible in its own row.
        assert not out[list(broken)].isfinite().all(1).any()


@every_group
@pytest.mark.parametrize("rows", (6, 12))
def test_rows_of_any_bits_leave_the_others_alone(rows, d):
    """A row of NaN, one of infinity and one of random bits still pick eight
    distinct experts each, and do not change the other rows' values."""
    _on_every_rank(d, _launch_bad_rows, rows)
