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


"""Router order, routing and FFN schedule, gfx950 code generation and regular-kernel parity."""

import re

import pytest
import torch
from tokenspeed_kernel.ops.moe.gluon import tile_w13
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd._triton import gluon, triton  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import stuck, trace  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import (  # noqa: E402
    moe_ffn,
    moe_mlp,
    routed_mlp,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import count_tag  # noqa: E402


@pytest.mark.parametrize("rows", [1, 4, 8, 16])
@pytest.mark.parametrize(
    "diagnostic,traced,test_outputs",
    [
        (False, False, False),
        (False, False, True),
        (True, False, True),
        (True, True, True),
        (False, True, True),
    ],
)
def test_codegen(rows, diagnostic, traced, test_outputs, monkeypatch):
    plan = moe_ffn.moe_ffn_plan(
        rows,
        poll_timeout_shift=27 if diagnostic else None,
        test_outputs=test_outputs,
    )
    kernel = moe_ffn.gluon_glm_loop_moe_ffn_gfx950
    buffers = moe_ffn.MoeFfnBuffers.allocate(plan, "meta")
    q = torch.float8_e4m3fn

    def empty(shape, dtype):
        return torch.empty(shape, device="meta", dtype=dtype)

    inputs = dict(
        hidden=empty((rows, 6144), torch.bfloat16),
        router_weight=empty((256, 6144), torch.bfloat16),
        router_bias=empty((256,), torch.float32),
        w13=empty((256, 512, 6144), q),
        w13_scale=empty((256, 512, 192), torch.uint8),
        w2=empty((256, 6144, 256), q),
        w2_scale=empty((256, 6144, 8), torch.uint8),
        shared_w13=empty((512, 6144), q),
        shared_w13_scale=empty((512, 192), torch.uint8),
        shared_w2=empty((6144, 256), q),
        shared_w2_scale=empty((6144, 8), torch.uint8),
    )
    ticks = empty((512, int(trace.EVENTS), 4), torch.int64) if traced else None
    records = (
        empty((512 * 4 + 1, moe_ffn.mailbox.STUCK_WORDS), torch.int64)
        if diagnostic
        else None
    )
    # Compile the actual launch arguments offline. Only GPU dispatch is
    # replaced, so a wrong tensor type or missing buffer reaches codegen.
    pointers = {
        torch.int64: "*i64",
        torch.int32: "*i32",
        torch.float32: "*fp32",
        torch.bfloat16: "*bf16",
        q: "*fp8e4nv",
        torch.uint8: "*u8",
    }
    compiled = None

    class Offline:
        def __getitem__(self, grid):
            return self.compile

        def compile(self, *args, **options):
            nonlocal compiled
            signature, constants, attrs = {}, {}, {}
            for i, (name, arg) in enumerate(zip(kernel.arg_names, args, strict=True)):
                if arg is None or name in ("PLAN", "offsets"):
                    constants[name] = arg
                elif isinstance(arg, tuple):
                    signature[name] = tuple(pointers[t.dtype] for t in arg)
                    for j in range(len(arg)):
                        attrs[i, j] = [["tt.divisibility", 16]]
                else:
                    signature[name] = pointers[arg.dtype]
                    attrs[i,] = [["tt.divisibility", 16]]
            source = gluon._runtime.GluonASTSource(
                kernel, signature, constexprs=constants, attrs=attrs
            )
            compiled = triton.compile(
                source,
                target=triton.backends.compiler.GPUTarget("hip", "gfx950", 64),
                options=options,
            )

    monkeypatch.setattr(moe_ffn, "gluon_glm_loop_moe_ffn_gfx950", Offline())
    moe_ffn.launch_gluon_glm_loop_moe_ffn_gfx950(
        plan,
        buffers,
        inputs,
        routed_scaling_factor=2.5,
        renormalize=True,
        ticks=ticks,
        stuck=records,
    )
    asm = compiled.asm["amdgcn"]
    assert asm.count("v_mfma_scale_f32_16x16x128_f8f6f4") == 8
    # Eight K32 dots in each of the rolled up and down loops. Up to four rows the
    # last two up blocks are outside the loop.
    assert asm.count("v_mfma_f32_16x16x32_bf16") == (32 if rows <= 4 else 16)
    assert not re.search(r"\bscratch_(?:load|store)", asm)
    for resource in (
        "amdhsa_private_segment_fixed_size",
        "sgpr_spill_count:",
        "vgpr_spill_count:",
    ):
        assert int(re.search(rf"{resource}\s+(\d+)", asm)[1]) == 0
    # Triton 3.9.10.post20261216 allocates LDS statically, so the fixed group
    # segment already holds the kernel's shared memory; older releases add it
    # at launch.
    fixed = int(re.search(r"amdhsa_group_segment_fixed_size\s+(\d+)", asm)[1])
    assert max(fixed, compiled.metadata.shared) <= 80 * 1024
    assert int(re.search(r"amdhsa_next_free_vgpr\s+(\d+)", asm)[1]) <= 256
    assert int(re.search(r"Occupancy:\s+(\d+)", asm)[1]) == 2


@pytest.mark.parametrize("test_outputs", [False, True])
@pytest.mark.parametrize("rows", range(1, 17))
def test_plan_and_buffers(rows, test_outputs):
    plan = moe_ffn.moe_ffn_plan(
        rows, poll_timeout_shift=None, test_outputs=test_outputs
    )
    assert plan.rows == rows and plan.grid == 512
    p = rows * 8
    assert [(s.name, s.tasks, s.base, s.reads, s.writes) for s in plan.stages] == [
        ("router", 256, 0, (), ("logits",)),
        ("shared_up", 64, 344, (), ("su_part",)),
        ("topk", (rows + 3) // 4, 256, ("logits",), ("choice",)),
        ("shared_reduce", 8, 408, ("su_part",), ("su_ready",)),
        ("shared_down", 96, 416, ("su_ready",), ()),
        ("routed_up", 512, 0, ("choice",), ("mid_pairs",)),
        *((("act", rows * 24, 512 - rows * 24, (), ()),) if test_outputs else ()),
        ("down", 512, 0, ("mid_pairs",), ("down_ready",)),
        ("fold", 96, 416, ("down_ready",), ()),
    ]
    regions = (
        ("logits", 256),
        ("choice", 16),
        ("mid_pairs", 128 * p),
        ("down_ready", 96 * p),
        ("su_part", 64),
        ("su_ready", 8),
    )
    assert plan.regions == regions
    offsets = [plan.offset(name) for name, _ in regions] + [plan.scratch_pairs]
    for (_, size), start, end in zip(regions, offsets, offsets[1:], strict=False):
        assert start + size <= end

    q, b, u8 = torch.float8_e4m3fn, torch.bfloat16, torch.uint8
    i32, f32 = torch.int32, torch.float32
    specs = dict(
        logits=((rows, 256), f32),
        ids=((rows, 8), i32),
        gamma=((rows, 8), f32),
        routes=((256, p), i32),
        counts=((256,), i32),
        act_codes=((rows, 6144), q),
        act_scales=((rows, 192), u8),
        act=((rows, 6144), b),
        gate_up=((p, 512), b),
        down=((p, 6144), b),
        fold=((rows, 6144), b),
        suq=((rows, 6144), q),
        suq_scales=((rows, 192), u8),
        su=((rows, 512), b),
        silu=((rows, 256), b),
        sdq=((rows, 256), q),
        sdq_scales=((rows, 8), u8),
        sd=((rows, 6144), b),
        partial=((rows, 6144), b),
    )
    buffers = moe_ffn.MoeFfnBuffers.allocate(plan, "cpu")
    assert tuple(buffers.outputs) == moe_ffn.OUTPUT_KEYS == tuple(specs)
    for key, t in buffers.outputs.items():
        assert (t.shape, t.dtype) == specs[key] and t.is_contiguous(), key
    # Each consumer may read its contiguous tensor after all outputs
    # have been written. Check that no views alias any live bytes.
    for j, t in enumerate(buffers.outputs.values()):
        t.view(torch.uint8).fill_(j)
    for j, t in enumerate(buffers.outputs.values()):
        assert (t.view(torch.uint8) == j).all()
    assert buffers.steps.shape == (512,) and not buffers.steps.any()
    assert buffers.scratch.shape == (plan.scratch_pairs,) and not buffers.scratch.any()
    assert buffers.splits.shape == (8, rows, 512) and buffers.splits.dtype == f32


@pytest.mark.parametrize("rows", [0, 17])
def test_invalid_rows(rows):
    with pytest.raises(ValueError, match="rows"):
        moe_ffn.moe_ffn_plan(rows, poll_timeout_shift=27, test_outputs=True)


def _ids(rows, case):
    if case == "shared":
        return torch.stack(
            [torch.arange(8, dtype=torch.int32).roll(i) for i in range(rows)]
        )
    if case == "distinct":
        return torch.arange(256 - 8 * rows, 256, dtype=torch.int32).reshape(rows, 8)
    generator = torch.Generator().manual_seed(273 + rows)
    return torch.stack(
        [
            torch.randperm(256, dtype=torch.int32, generator=generator)[:8]
            for _ in range(rows)
        ]
    )


@pytest.mark.parametrize("rows", range(1, 17))
@pytest.mark.parametrize("case", ["random", "shared", "distinct"])
def test_route_table_and_tiles(rows, case):
    plan = moe_ffn.moe_ffn_plan(rows, poll_timeout_shift=27, test_outputs=True)
    ids = _ids(rows, case)
    # Emulate the launch's histogram and rank among matching token rows.
    counts = ids.flatten().bincount(minlength=256)
    end = (counts > 0).cumsum(0)
    tiles = torch.arange(int(end[-1]) * 8)
    task = tiles % plan.grid
    order = task.argsort(stable=True)
    tile = tiles[order]
    expert = (end[None, :] <= tile[:, None] // 8).sum(1)
    block = tile % 8
    # One route-list writer per live expert, including the grid's second round.
    live = expert[block == 0]
    assert torch.equal(live.sort().values, ids.unique())
    hits = ids[None, :, :] == live[:, None, None]
    route = torch.where(hits, torch.arange(ids.numel()).reshape(rows, 8), -1).amax(2)
    rank = (route >= 0).cumsum(1) - 1
    table = torch.full((256, rows), -1)
    e, r = (route >= 0).nonzero(as_tuple=True)
    table[live[e], rank[e, r]] = route[e, r]
    expected = ids.flatten().argsort(stable=True)
    assert torch.equal(table[table >= 0], expected)
    assert torch.equal((table >= 0).sum(1), counts)
    # Every original route receives exactly eight disjoint groups.
    dest = table[expert] * 8 + block[:, None]
    assert torch.equal(dest[dest >= 0].sort().values, torch.arange(ids.numel() * 8))


@pytest.mark.parametrize("rows", range(1, 17))
@pytest.mark.parametrize("case", ["random", "shared", "distinct"])
def test_down_coverage(rows, case):
    plan = moe_ffn.moe_ffn_plan(rows, poll_timeout_shift=27, test_outputs=True)
    experts = _ids(rows, case).unique().tolist()
    total, grid = len(experts), plan.grid
    single_pass = rows * 8 * 8 <= grid
    # Run the integer arithmetic from the kernel on the host.
    chunks = [
        tuple(map(int, routed_mlp._chunk.fn(c, total, grid, single_pass)))
        for c in range(grid)
    ]
    # The CTAs of an expert split its columns, in rank order and without a gap.
    for u in range(total):
        owners = sorted((r, a, b) for v, r, a, b in chunks if v == u)
        assert [r for r, _, _ in owners] == list(range(len(owners)))
        assert [n for _, a, b in owners for n in range(a, b)] == list(range(96))
    assert {u for u, _, _, _ in chunks} == set(range(total))
    # One release has a flag per lane, and every CTA has a column.
    lengths = [b - a for _, _, a, b in chunks]
    assert min(lengths) > 0 and max(lengths) <= 256
    if single_pass:
        # A CTA's up tile belongs to its down expert.
        tiles = [u * 8 + r if r < 8 else None for u, r, _, _ in chunks]
        up = [t for t in tiles if t is not None]
        assert sorted(up) == list(range(total * 8))
        # A CTA without an up tile starts its down weights early.
        assert all((t is None) == (c >= total * 8) for c, t in enumerate(tiles))
    fold = plan.stage("fold")
    ctas = {(fold.base + n) % grid for n in range(fold.tasks)}
    assert len(ctas) == fold.tasks == 96


def test_regular_split_order():
    # Column zero detects a +0 initializer. In column one the first
    # unit is lost before cancellation, the second survives it.
    parts = torch.tensor(
        [[-0.0, x] for x in (2**25, 1, -(2**25), 1, 0, 0, 0, 0)], dtype=torch.float32
    )
    acc = moe_mlp._sum_splits.fn(parts.unbind())
    assert torch.signbit(acc[0]) and acc[1] == 1
    from_zero = torch.zeros_like(acc)
    for part in parts:
        from_zero += part
    assert not torch.signbit(from_zero[0])
    assert (parts[0] + parts[2] + parts[1] + parts[3])[1] == 2


def test_regular_combine_rounding():
    g = torch.Generator().manual_seed(871)
    a, b = torch.randn((2, 8192), generator=g, dtype=torch.bfloat16)
    # Half-ulp ties on even and odd mantissas, signed zeros, subnormals
    # and infinities, excluding inf + (-inf).
    a = torch.cat(
        (
            a,
            a.new_tensor(
                [1, 1 + 2**-7, -0.0, 2**-133, 2**-126, float("inf"), -float("inf")]
            ),
        )
    )
    b = torch.cat((b, b.new_tensor([2**-8, 2**-8, -0.0, 2**-133, -(2**-133), 1, 1])))
    actual = (a.float() + b.float()).bfloat16()
    assert torch.equal(torch.add(a, b).view(torch.int16), actual.view(torch.int16))


@pytest.mark.parametrize("factor,normalize", [(1.0, True), (2.5, False)])
def test_reject_router_config(factor, normalize):
    plan = moe_ffn.moe_ffn_plan(1, poll_timeout_shift=None, test_outputs=True)
    buffers = moe_ffn.MoeFfnBuffers.allocate(plan, "meta")
    with pytest.raises(ValueError, match="routed_scaling_factor"):
        moe_ffn.launch_gluon_glm_loop_moe_ffn_gfx950(
            plan,
            buffers,
            {},
            routed_scaling_factor=factor,
            renormalize=normalize,
            ticks=None,
            stuck=None,
        )


def _check_bound(x, w, actual):
    ref = x.double() @ w.double().T
    magnitude = x.double().abs() @ w.double().abs().T
    assert moe_ffn.ROUTER_FP32_DEPTH <= 64
    bound = (moe_ffn.ROUTER_FP32_DEPTH + 2) * 2.0**-24 * magnitude
    assert ((actual.double() - ref).abs() <= bound).all()


def _tree(x):
    while x.shape[-1] > 1:
        left, right = x.chunk(2, -1)
        x = left + right
    return x.squeeze(-1)


def test_router_order():
    g = torch.Generator().manual_seed(1501)
    hidden = torch.randn(4, 6144, generator=g, dtype=torch.bfloat16)
    weight = torch.randn(16, 6144, generator=g, dtype=torch.bfloat16)
    hidden[1].fill_(1)
    hidden[2].zero_()
    hidden[3].mul_(2.0**34)
    weight[0] = weight.new_tensor([2**32, 1, -(2**32), -1]).repeat(1536)
    weight[1].mul_(2.0**38)
    actual = _router_order(hidden, weight)
    _check_bound(hidden, weight, actual)
    assert actual[1, 0] == -256


def _router_order(hidden, weight):
    products = hidden[:, None, :].float() * weight.float()
    products = products.reshape(len(hidden), len(weight), 256, 24)
    acc = torch.zeros_like(products[..., 0])
    for p in products.unbind(-1):
        acc += p
    # DPP reduces each 16-lane row at distances 8,4,2,1. Broadcasts
    # combine adjacent rows then halves, and LDS combines waves at 2,1.
    groups = _tree(acc.view(len(hidden), len(weight), 4, 4, 16))
    pairs = groups[..., ::2] + groups[..., 1::2]
    return _tree(pairs[..., 0] + pairs[..., 1])


def _wave_ids(biased):
    bits = biased.view(torch.int32).long() & 0xFFFFFFFF
    ordered = bits ^ torch.where(bits >= 2**31, 0xFFFFFFFF, 0x80000000)
    keys = ordered.view(-1, 4, 64)
    lane = torch.arange(64)
    base = torch.arange(4) * 64
    winners = []
    for _ in range(8):
        best = keys.amax(1).amax(1)
        match = keys == best[:, None, None]
        first = torch.where(match, lane, 0xFFFFFFFF).amin(2)
        winner = (first | base).amin(1)
        winners.append(winner)
        keys = torch.where(base[:, None] + lane == winner[:, None, None], 0, keys)
    return torch.stack(winners, 1)


def test_wave_signed_zero():
    biased = torch.full((1, 256), -0.0)
    biased[0, 63::64] = 0.0
    assert _wave_ids(biased).tolist() == [[63, 127, 191, 255, 0, 1, 2, 3]]


@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("normalize", [False, True])
def test_topk_order(rows, normalize):
    g = torch.Generator().manual_seed(849)
    for logits, bias in (
        (torch.randn(rows, 256, generator=g), torch.randn(256, generator=g)),
        (torch.full((rows, 256), -0.0), torch.full((256,), -0.0)),
        (torch.full((rows, 256), -1000.0), torch.zeros(256)),
        (
            torch.arange(-128, 128).float().expand(rows, -1),
            torch.arange(256).remainder(3).float(),
        ),
    ):
        score = 1.0 / (1.0 + torch.exp(-logits))
        bits = (score + bias).view(torch.int32).long() & 0xFFFFFFFF
        hi = bits ^ torch.where(bits >= 2**31, 0xFFFFFFFF, 0x80000000)
        expert = torch.arange(256)
        winners = []
        for _ in range(8):
            best = hi.amax(1, keepdim=True)
            winner = torch.where(hi == best, expert, 256).amin(1, keepdim=True)
            winners.append(winner)
            hi = torch.where(expert == winner, 0, hi)
        ids = torch.cat(winners, 1)
        assert torch.equal(_wave_ids(score + bias), ids)
        gamma = score.gather(1, ids)
        if normalize:
            d = _tree(gamma)[:, None]
            d = torch.where(d != 0, d, 1.0)
            gamma = (
                (gamma / d) * 2.5
                if rows == 1
                else gamma * (torch.full_like(d, 2.5) / d)
            )
        else:
            gamma *= 2.5

        # Regular selection sorts descending with lower expert first on ties.
        ref_ids = torch.argsort(score + bias, dim=1, descending=True, stable=True)[
            :, :8
        ]
        ref = 1.0 / (1.0 + torch.exp(-logits.gather(1, ref_ids)))
        if normalize:
            a, b, c, d, e, f, g0, h = ref.unbind(1)
            total = (((a + e) + (c + g0)) + ((b + f) + (d + h)))[:, None]
            total = torch.where(total == 0, 1.0, total)
            ref = (
                (ref / total) * 2.5
                if rows == 1
                else ref * (torch.full_like(total, 2.5) / total)
            )
        else:
            ref *= 2.5
        assert torch.equal(ids, ref_ids) and torch.equal(gamma, ref)


_ROUTED = ("hidden", "ids", "gamma", "w13", "w13_scale", "w2", "w2_scale")


def _regular_up(hidden, ids, gamma, w13, w13_scale):
    from tokenspeed_kernel.ops.moe._triton.block_scaled import (
        _launch_expert_mm,
        _quantized_buffers,
        _routed_quantized_input,
        _swiglu_quantize_routes,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.block_scaled import (
        GLUON_BLOCK_SCALED_ROUTES_MM_OPTIONS,
        gluon_block_scaled_moe_routes_mm_gfx950,
    )

    act = torch.empty_like(hidden)
    (routes, counts), (act_codes, act_scales, _) = _routed_quantized_input(
        hidden, ids, 256, 0, "mxfp8", act
    )
    p = ids.numel()
    gate_up = hidden.new_empty((p, 512))
    _launch_expert_mm(
        gluon_block_scaled_moe_routes_mm_gfx950,
        (16, 64, 256),
        act,
        act_scales,
        None,
        w13,
        w13_scale,
        None,
        None,
        gate_up,
        routes,
        counts,
        p,
        512,
        512,
        6144,
        8,
        True,
        "mxfp8",
        False,
        True,
        GLUON_BLOCK_SCALED_ROUTES_MM_OPTIONS,
    )
    codes, scales, _ = _quantized_buffers(p, 256, False, hidden.device)
    mid = hidden.new_empty((p, 256))
    _swiglu_quantize_routes(
        gate_up,
        gamma,
        ids,
        hidden.new_empty((p, 6144)),
        codes,
        scales,
        None,
        mid,
        second_format="mxfp8",
        expert_start=0,
        num_experts=256,
        gate_cap=0.0,
        up_cap=0.0,
        zero_remote_routes=False,
        route_rows=None,
        w_amax=None,
        w_denominator=None,
        layout=0,
    )
    return dict(
        routes=routes,
        counts=counts,
        act_codes=act_codes,
        act_scales=act_scales,
        act=act,
        gate_up=gate_up,
        mid_codes=codes,
        mid_scales=scales,
        mid=mid,
    )


def _regular_routed(hidden, ids, gamma, w13, w13_scale, w2, w2_scale):
    from tokenspeed_kernel.ops.moe._triton.block_scaled import (
        _fold_routes,
        _launch_expert_mm,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.block_scaled import (
        GLUON_BLOCK_SCALED_ROUTES_MM_OPTIONS,
        gluon_block_scaled_moe_routes_mm_gfx950,
    )

    outputs = _regular_up(hidden, ids, gamma, w13, w13_scale)
    p = ids.numel()
    down = hidden.new_empty((p, 6144))
    _launch_expert_mm(
        gluon_block_scaled_moe_routes_mm_gfx950,
        (16, 64, 256),
        outputs["mid"],
        outputs["mid_scales"],
        None,
        w2,
        w2_scale,
        None,
        None,
        down,
        outputs["routes"],
        outputs["counts"],
        p,
        512,
        6144,
        256,
        8,
        False,
        "mxfp8",
        True,
        True,
        GLUON_BLOCK_SCALED_ROUTES_MM_OPTIONS,
    )
    fold = _fold_routes(
        down, None, ids, expert_start=0, num_experts=256, fold_into=None
    )
    return dict(**outputs, down=down, fold=fold.squeeze(1))


def test_regular_contract(monkeypatch):
    from tokenspeed_kernel.ops.moe._triton import block_scaled

    # Run the regular wrappers and their real allocations on CPU. Only
    # the five GPU dispatches are unavailable here.
    class SkipLaunch:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: None

    for name in (
        "_route_and_block_quantize",
        "_swiglu_quantize",
        "_fold_routes_kernel",
    ):
        monkeypatch.setattr(block_scaled, name, SkipLaunch())
    monkeypatch.setattr(block_scaled, "_launch_expert_mm", lambda *args, **kwargs: None)
    inputs = dict(
        hidden=torch.empty((4, 6144), dtype=torch.bfloat16),
        ids=_ids(4, "random"),
        gamma=torch.rand(4, 8),
        w13=torch.empty((256, 512, 6144), dtype=torch.float8_e4m3fn, device="meta"),
        w13_scale=torch.empty((256, 512, 192), dtype=torch.uint8, device="meta"),
        w2=torch.empty((256, 6144, 256), dtype=torch.float8_e4m3fn, device="meta"),
        w2_scale=torch.empty((256, 6144, 8), dtype=torch.uint8, device="meta"),
    )
    expected = _regular_routed(**inputs)
    plan = moe_ffn.moe_ffn_plan(4, poll_timeout_shift=None, test_outputs=True)
    outputs = moe_ffn.MoeFfnBuffers.allocate(plan, "cpu").outputs
    # The launch keeps the intermediate in its mailbox, not in an output.
    for key in ("mid_codes", "mid_scales", "mid"):
        del expected[key]
    assert tuple(expected) == tuple(outputs)[3:11]
    for key, ref in expected.items():
        t = outputs[key]
        assert (
            t.shape == ref.shape and t.dtype == ref.dtype and t.stride() == ref.stride()
        )


def _regular(inputs):
    from tokenspeed_kernel.ops.activation import silu_and_mul
    from tokenspeed_kernel.ops.gemm import mm, prepare_shuffled_mxfp8_weight_scales
    from tokenspeed_kernel.ops.quantization import quantize_fp8

    out = _regular_routed(**{name: inputs[name] for name in _ROUTED})

    def project(x, name, weight_key):
        w = inputs[weight_key]
        scales = inputs[weight_key + "_scale"]
        codes, exps = quantize_fp8(
            x,
            granularity="token_group",
            group_size=32,
            scale_encoding="ue8m0",
            enable_pdl=False,
        )
        out[name + "q"] = codes
        out[name + "q_scales"] = exps
        out[name] = mm(
            codes,
            w,
            A_scales=exps,
            B_scales=scales,
            out_dtype=torch.bfloat16,
            quant="mxfp8",
            block_size=[1, 32],
            solution=None,
            shuffled_B_scales=prepare_shuffled_mxfp8_weight_scales(w, scales),
        )

    project(inputs["hidden"], "su", "shared_w13")
    out["silu"] = silu_and_mul(out["su"])
    project(out["silu"], "sd", "shared_w2")
    out["partial"] = torch.add(out["fold"], out["sd"])
    return out


@pytest.fixture(scope="module")
def routed_bank():
    g = torch.Generator(device="cuda").manual_seed(893)
    w = torch.empty((256, 512, 6144), dtype=torch.float8_e4m3fn, device="cuda")
    for chunk in w.split(8):
        chunk.copy_(torch.randn(chunk.shape, device="cuda", generator=g) * 32)
    scales = torch.randint(
        114, 118, (256, 512, 192), dtype=torch.uint8, device="cuda", generator=g
    )
    w2 = torch.empty((256, 6144, 256), dtype=torch.float8_e4m3fn, device="cuda")
    for chunk in w2.split(8):
        chunk.copy_(torch.randn(chunk.shape, device="cuda", generator=g) * 32)
    s2 = torch.randint(
        114, 118, (256, 6144, 8), dtype=torch.uint8, device="cuda", generator=g
    )
    return w, scales, w2, s2


def _tiled(inputs):
    """The launch inputs with w13 as the expert loader stores it."""
    stored = dict(inputs)
    for key in ("w13", "w13_scale"):
        stored[key] = inputs[key].clone()
        tile_w13(stored[key])
    return stored


def _steer(router_weight, hidden, ids):
    """Give the router weights that pick ``ids``, in that order, for the rows of
    ``hidden``: the least-squares weights of random logits that fall by at least
    0.3 a pick and stay under -4 for every other expert."""
    rows = len(hidden)
    g = torch.Generator(device=hidden.device).manual_seed(417 + rows)
    noise = torch.rand((rows, 256), device=hidden.device, generator=g)
    picks = torch.arange(8, device=hidden.device)
    logits = (-4 - 2 * noise).scatter(
        1, ids.long(), 2 - 0.4 * picks + noise[:, :8] / 10
    )
    solution = torch.linalg.pinv(hidden.double()) @ logits.double()
    router_weight.copy_(solution.T)


@pytest.mark.parametrize("rows", range(1, 17))
@pytest.mark.parametrize("case", ["random", "shared", "distinct"])
def test_steered_router_picks_the_ids(rows, case):
    g = torch.Generator().manual_seed(191 + rows)
    hidden = torch.randn((rows, 6144), generator=g, dtype=torch.bfloat16)
    hidden[0, :32] = 0
    bias = torch.randn(256, generator=g) * 0.001
    weight = torch.empty((256, 6144), dtype=torch.bfloat16)
    ids = _ids(rows, case)
    _steer(weight, hidden, ids)
    score = _router_order(hidden, weight).sigmoid() + bias
    assert torch.equal(_wave_ids(score), ids)
    # Each selected score leads the next one by far more than a rounding error.
    lead = score.sort(1, descending=True).values[:, :9].diff(dim=1).neg()
    assert lead.min() > 0.02


def _inputs(rows, routed_bank):
    g = torch.Generator(device="cuda").manual_seed(191 + rows)
    hidden = torch.randn((rows, 6144), device="cuda", generator=g, dtype=torch.bfloat16)
    hidden[0, :32] = 0
    inputs = dict(
        hidden=hidden,
        router_weight=(
            torch.randn((256, 6144), device="cuda", generator=g) / 64
        ).bfloat16(),
        router_bias=torch.randn(256, device="cuda", generator=g) * 0.001,
        w13=routed_bank[0],
        w13_scale=routed_bank[1],
        w2=routed_bank[2],
        w2_scale=routed_bank[3],
    )

    for key, n, k in (("shared_w13", 512, 6144), ("shared_w2", 6144, 256)):
        inputs[key] = (torch.randn((n, k), device="cuda", generator=g) * 32).to(
            torch.float8_e4m3fn
        )
        inputs[key + "_scale"] = torch.randint(
            114, 118, (n, k // 32), dtype=torch.uint8, device="cuda", generator=g
        )
    return inputs


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_cdna4()),
    reason="Requires a visible gfx950 GPU",
)
@pytest.mark.parametrize("rows", [1, 4, 7, 8, 16])
def test_router_bits(rows, routed_bank):
    from tokenspeed_kernel.ops.moe import moe_topk

    inputs = _inputs(rows, routed_bank)
    # Include ties across lanes and across the four candidates in a lane.
    tied = [0, 1, 64, 128, 192]
    inputs["router_weight"][tied] = inputs["router_weight"][0].clone()
    inputs["router_bias"][tied] = 2.0
    logits = _router_order(inputs["hidden"], inputs["router_weight"])
    gamma, ids = moe_topk(
        logits,
        8,
        "sigmoid",
        "topk",
        True,
        2.5,
        correction_bias=inputs["router_bias"],
        bias_space="score",
    )
    plan = moe_ffn.moe_ffn_plan(rows, poll_timeout_shift=None, test_outputs=True)
    actual = moe_ffn.launch_gluon_glm_loop_moe_ffn_gfx950(
        plan,
        moe_ffn.MoeFfnBuffers.allocate(plan, "cuda"),
        inputs,
        routed_scaling_factor=2.5,
        renormalize=True,
        ticks=None,
        stuck=None,
    )
    for key, expected in (("logits", logits), ("ids", ids), ("gamma", gamma)):
        assert torch.equal(
            actual[key].view(torch.int32), expected.view(torch.int32)
        ), key


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_cdna4()),
    reason="Requires a visible gfx950 GPU",
)
@pytest.mark.parametrize(
    "rows,diagnostic", [(1, False), (4, False), (8, False), (16, False), (16, True)]
)
def test_regular_parity(rows, diagnostic, routed_bank):
    from tokenspeed_kernel.ops.moe import moe_topk

    inputs = _inputs(rows, routed_bank)
    hidden = inputs["hidden"]
    plan = moe_ffn.moe_ffn_plan(
        rows, poll_timeout_shift=27 if diagnostic else None, test_outputs=True
    )
    served = moe_ffn.moe_ffn_plan(rows, poll_timeout_shift=None, test_outputs=False)
    served_buffers = moe_ffn.MoeFfnBuffers.allocate(served, "cuda")
    record = (
        stuck.stuck_buffer(plan.grid, moe_ffn.NUM_WARPS, None, 0, 0)
        if diagnostic
        else None
    )
    ticks = (
        torch.empty(
            (plan.grid, int(trace.EVENTS), moe_ffn.NUM_WARPS),
            device="cuda",
            dtype=torch.int64,
        )
        if diagnostic
        else None
    )
    buffers = moe_ffn.MoeFfnBuffers.allocate(plan, "cuda")
    # The diagnostic run passes the count that comes back to zero.
    first_count = 2**32 - 4 if diagnostic else 0
    buffers.steps.fill_(first_count - 2**32 if diagnostic else 0)

    stored = _tiled(inputs)

    def launch():
        return moe_ffn.launch_gluon_glm_loop_moe_ffn_gfx950(
            plan,
            buffers,
            stored,
            routed_scaling_factor=2.5,
            renormalize=True,
            ticks=ticks,
            stuck=record.tensor if diagnostic else None,
        )

    launch()

    cases = ("router", "random", "distinct", "shared", "tie")
    for pair, case in enumerate(cases, start=1):
        if case == "tie":
            hidden.zero_()
            inputs["router_bias"].zero_()
        elif case != "router":
            hidden[0, 32:].neg_()
            chosen = _ids(rows, case).cuda()
            _steer(inputs["router_weight"], hidden, chosen)
        for t in buffers.outputs.values():
            t.view(torch.uint8).fill_(255)
        with assert_no_triton_compile(moe_ffn.gluon_glm_loop_moe_ffn_gfx950):
            first = {key: value.clone() for key, value in launch().items()}
            second = launch()
        _check_bound(hidden, inputs["router_weight"], first["logits"])
        assert torch.equal(
            first["logits"], _router_order(hidden, inputs["router_weight"])
        )
        gamma, ids = moe_topk(
            first["logits"],
            8,
            "sigmoid",
            "topk",
            True,
            2.5,
            correction_bias=inputs["router_bias"],
            bias_space="score",
        )
        if case in ("random", "distinct", "shared"):
            assert torch.equal(first["ids"], chosen), case
        expected = dict(
            logits=first["logits"],
            ids=ids,
            gamma=gamma,
            **_regular(dict(inputs, ids=ids, gamma=gamma)),
        )
        mid = expected.pop("mid")
        del expected["mid_codes"], expected["mid_scales"]
        # The second launch of each pair is launch 2, 4 and so on after
        # warmup. A batched release must leave unused expert slots stale.
        picks = rows * 8
        base = plan.offset("down_ready")
        flags = buffers.scratch[base : base + 96 * picks].view(96, picks)
        live = (expected["counts"] > 0).sum()
        active = torch.arange(picks, device=flags.device) < live
        tag = count_tag(first_count + 2 * pair)
        tag = tag - 2**32 if tag >= 2**31 else tag  # as the pair's int64 holds it
        raised = (tag << 32) | 1
        assert torch.equal(flags == raised, active.expand_as(flags))
        # Each live expert's compact rows hold the regular intermediate, and
        # every other slot stays stale.
        base = plan.offset("mid_pairs")
        pairs = buffers.scratch.view(rows, plan.row_pairs)
        pairs = pairs[:, base : base + 128 * picks].reshape(rows, picks, 128)
        experts = expected["counts"].nonzero()[:, 0]
        slots = torch.arange(rows, device=pairs.device)[:, None]
        used = torch.zeros((rows, picks), dtype=torch.bool, device=pairs.device)
        used[:, : len(experts)] = slots < expected["counts"][experts]
        assert torch.equal(pairs >> 32 == tag, used[:, :, None].expand_as(pairs))
        routes = expected["routes"][experts, :rows].T[used[:, : len(experts)]]
        words = pairs[used].contiguous().view(torch.int32)[:, ::2].contiguous()
        assert torch.equal(words.view(torch.bfloat16), mid[routes.long()]), case
        for name, count in (("su_part", 64), ("su_ready", 8)):
            start = plan.offset(name)
            assert (buffers.scratch[start : start + count] == raised).all()
        # The runtime's form writes only the partial, with the same bits.
        served_buffers.storage.fill_(255)
        only = moe_ffn.launch_gluon_glm_loop_moe_ffn_gfx950(
            served,
            served_buffers,
            stored,
            routed_scaling_factor=2.5,
            renormalize=True,
            ticks=None,
            stuck=None,
        )
        assert tuple(only) == ("partial",)
        assert torch.equal(
            only["partial"].view(torch.int16), first["partial"].view(torch.int16)
        ), case
        for actual in (first, second):
            assert actual.keys() == expected.keys()
            for key, a in expected.items():
                b = actual[key]
                assert a.dtype == b.dtype and a.shape == b.shape
                if key == "routes":
                    valid = (
                        torch.arange(a.shape[1], device=a.device)[None, :]
                        < expected["counts"][:, None]
                    )
                    a, b = a[valid], b[valid]
                if a.dtype == torch.float8_e4m3fn:
                    a, b = a.view(torch.uint8), b.view(torch.uint8)
                assert torch.equal(a, b), (case, key)
    assert (buffers.steps == count_tag(first_count + 2 * len(cases))).all()
    if diagnostic:
        assert not stuck.records(record.tensor)
        assert (ticks[:256, :4] != 0).all() and (ticks[256:, :4] == 0).all()
        assert (ticks[256:260, 8:12] != 0).all()
        assert (ticks[:256, 8:12] == 0).all() and (ticks[260:, 8:12] == 0).all()
        up = 4 * [stage.name for stage in plan.stages].index("routed_up")
        assert (ticks[:, up] != 0).all()
        assert (ticks[:, up + 1] >= ticks[:, up]).all()
        for i, stage in enumerate(plan.stages):
            if stage.name in (
                "shared_up",
                "shared_reduce",
                "shared_down",
                "down",
                "fold",
            ):
                events = ticks[:, [4 * i, 4 * i + 1, 4 * i + 3]]
                end = stage.base + stage.tasks
                assert (events[: stage.base] == 0).all()
                assert (events[stage.base : end] != 0).all()
                assert (events[end:] == 0).all()
