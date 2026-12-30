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


import re

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd._triton import gluon, triton  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import (  # noqa: E402
    mailbox,
    stuck,
    trace,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import (  # noqa: E402
    attn_layer as front,
)


def _inputs(rows, init):
    h, l = 6144, 2048
    bf, fp8 = torch.bfloat16, torch.float8_e4m3fn
    return dict(
        hidden=init((rows, h), bf),
        qkv_a_weight=init((2624, h), fp8),
        qkv_a_scale=init((2624, h // 32), torch.uint8),
        q_norm_weight=init((l,), bf),
        kv_norm_weight=init((512,), bf),
        q_b_weight=init((l, l), fp8),
        q_b_scale=init((l, l // 32), torch.uint8),
        w_kc=init((8, 512, 192), bf).transpose(1, 2),
        positions=init((3, rows), torch.int64),
        rope_axes=init((64,), torch.int64),
        cos_sin_cache=init((128, 64), torch.float32),
        write_slots=init((rows,), torch.int64),
        kv_cache=init((3, 64, 576), bf),
    )


def _index_inputs(rows, init, kind):
    inputs = dict(
        index_q_weight=init((4096, 2048), torch.float8_e4m3fn),
        index_q_scale=init((4096, 64), torch.uint8),
        index_wk=init(
            (1, 160) if kind == "I" and rows == 1 else (160, 6144), torch.bfloat16
        ),
        index_norm_weight=init((128,), torch.float32),
        index_norm_bias=init((128,), torch.float32),
        index_cos_sin_cache=init((128, 64), torch.float32),
        index_rope_axes=init((64,), torch.int64),
        index_write_slots=init((rows,), torch.int64),
        index_cache=init((3, 8448), torch.uint8),
    )
    if kind == "I":
        inputs["index_head_weights"] = init((rows, 32), torch.float32)
    return inputs


@pytest.mark.parametrize("kind", ["S", "I", "Ib"])
@pytest.mark.parametrize("rows", [1, 4, 8, 16])
@pytest.mark.parametrize("diagnostic", [False, True])
@pytest.mark.parametrize("traced", [False, True])
def test_codegen(rows, diagnostic, traced, kind, monkeypatch):
    plan = front.attn_front_plan(
        kind, rows, poll_timeout_shift=27 if diagnostic else None
    )
    kernel = front.gluon_glm_loop_attn_front_gfx950
    buffers = front.AttnFrontBuffers.allocate(plan, "meta")

    def empty(shape, dtype):
        return torch.empty(shape, device="meta", dtype=dtype)

    inputs = _inputs(rows, empty)
    if kind in ("I", "Ib"):
        inputs.update(_index_inputs(rows, empty, kind))
    ticks = (
        empty((plan.grid, int(trace.EVENTS), front.NUM_WARPS), torch.int64)
        if traced
        else None
    )
    stuck = (
        empty((plan.grid * front.NUM_WARPS + 1, mailbox.STUCK_WORDS), torch.int64)
        if diagnostic
        else None
    )
    pointers = {
        torch.int64: "*i64",
        torch.int32: "*i32",
        torch.float32: "*fp32",
        torch.bfloat16: "*bf16",
        torch.float8_e4m3fn: "*fp8e4nv",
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
                if arg is None or name in ("W0", "WK", "WN", "PLAN"):
                    constants[name] = arg
                elif isinstance(arg, int):
                    signature[name] = "i32"
                elif name == "inputs":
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

    monkeypatch.setattr(front, "gluon_glm_loop_attn_front_gfx950", Offline())
    front.launch_gluon_glm_loop_attn_front_gfx950(
        plan, buffers, inputs, ticks=ticks, stuck=stuck
    )
    asm = compiled.asm["amdgcn"]
    assert "illegal copy" not in asm
    assert not re.search(r"\bscratch_(?:load|store)", asm)
    assert int(re.search(r"amdhsa_private_segment_fixed_size\s+(\d+)", asm)[1]) == 0
    assert int(re.search(r"amdhsa_next_free_vgpr\s+(\d+)", asm)[1]) <= 256
    assert int(re.search(r"sgpr_spill_count:\s+(\d+)", asm)[1]) == 0
    assert int(re.search(r"vgpr_spill_count:\s+(\d+)", asm)[1]) == 0
    assert int(re.search(r"TotalNumVgprs:\s+(\d+)", asm)[1]) <= 256
    # Triton 3.9.10.post20261216 allocates LDS statically, so the fixed group
    # segment already holds the kernel's shared memory; older releases add it
    # at launch.
    *_, fixed = re.findall(r"amdhsa_group_segment_fixed_size\s+(\d+)", asm)
    assert max(int(fixed), compiled.metadata.shared) <= 80 * 1024
    assert int(re.search(r"Occupancy:\s+(\d+)", asm)[1]) >= 2


@pytest.mark.parametrize("kind", ["S", "I", "Ib"])
@pytest.mark.parametrize("rows", range(1, 17))
def test_plan_and_buffers(rows, kind):
    plan = front.attn_front_plan(kind, rows, poll_timeout_shift=None)
    buffers = front.AttnFrontBuffers.allocate(plan, "cpu")
    assert buffers.query.shape == (rows, 8, 576)
    assert buffers.query.dtype == torch.bfloat16
    assert torch.count_nonzero(buffers.scratch) == 0
    assert torch.count_nonzero(buffers.steps) == 0
    assert buffers.scratch.numel() == plan.scratch_pairs
    assert buffers.steps.numel() == plan.grid
    weight_ctas = set()
    for name, tasks in (("qkv_a", 164), ("q_b", 128), ("absorb", 64)):
        stage = plan.stage(name)
        ctas = set(range(stage.base, stage.base + stage.tasks))
        assert stage.tasks == tasks
        assert max(ctas) < plan.grid
        assert not weight_ctas.intersection(ctas)
        weight_ctas.update(ctas)
    assert plan.stage("attn_quant").tasks == (rows if kind != "S" else 8 * rows)
    if kind in ("I", "Ib"):
        assert buffers.index_query.shape == (rows, 32, 128)
        assert plan.stage("index_q").tasks == 128
        assert plan.stage("index_q_rope_hadamard").tasks == rows * 32
        assert plan.stage("index_k_norm_rope_store").tasks == rows
        assert any(stage.name == "index_wk" for stage in plan.stages) == (rows > 1)
        if rows > 1:
            assert plan.stage("index_wk").tasks == 40
    else:
        assert buffers.index_query is None
        for name in ("attn_quant", "qkv_norm"):
            stage = plan.stage(name)
            assert weight_ctas.isdisjoint(
                (stage.base + i) % plan.grid for i in range(stage.tasks)
            )
    if kind == "Ib":
        assert buffers.index_head_weights.shape == (rows, 32)
        assert buffers.index_head_weights.dtype == torch.float32
        assert plan.stage("index_weights").tasks == 32
        assert plan.has_stage("merged_wk") == (rows == 1)
        if rows == 1:
            assert plan.stage("merged_wk").tasks * 4 == 128
    else:
        assert buffers.index_head_weights is None
    assert plan.stage("qkv_norm").tasks == rows
    assert plan.stage("rope_store").tasks == 9 * rows


@pytest.mark.parametrize("kind", ["S", "I", "Ib"])
def test_input_and_output_keys(kind):
    plan = front.attn_front_plan(kind, 1, poll_timeout_shift=None)
    inputs = _inputs(
        1, lambda shape, dtype: torch.empty(shape, dtype=dtype, device="meta")
    )
    outputs = ("query", "kv_cache")
    if kind in ("I", "Ib"):
        inputs.update(
            _index_inputs(
                1,
                lambda shape, dtype: torch.empty(shape, dtype=dtype, device="meta"),
                kind,
            )
        )
        outputs += ("index_query", "index_head_weights", "index_cache")
    assert tuple(inputs) == front.INPUT_KEYS[kind]
    assert front.OUTPUT_KEYS[kind] == outputs
    buffers = front.AttnFrontBuffers.allocate(plan, "meta")
    inputs.pop("write_slots")
    with pytest.raises(ValueError, match="expected input keys"):
        front.launch_gluon_glm_loop_attn_front_gfx950(
            plan, buffers, inputs, ticks=None, stuck=None
        )


@pytest.mark.parametrize("kind,rows", [("R", 4), ("S", 0), ("S", 17), ("I", 0)])
def test_rejects_unsupported_plan(kind, rows):
    with pytest.raises(ValueError):
        front.attn_front_plan(kind, rows, poll_timeout_shift=None)


def _ordered_dot(x, weight, groups, k_tile):
    # The operands in these CPU cases make each MFMA tile's dot exact.
    partials = []
    for x_split, weight_split in zip(
        x.chunk(groups, -1), weight.chunk(groups, -1), strict=True
    ):
        acc = torch.zeros(x.shape[0], weight.shape[0])
        for a, b in zip(
            x_split.split(k_tile, -1), weight_split.split(k_tile, -1), strict=True
        ):
            acc += a.float() @ b.float().T
        partials.append(acc)
    return torch.stack(partials)


@pytest.mark.parametrize("n,k,span", [(2624, 6144, 3072), (2048, 2048, 1024)])
def test_mxfp8_split_order(n, k, span):
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import _choose_config

    assert {_choose_config(t, n, k, False) for t in range(1, 17)} == {
        (16, 32, 128, 1, 2, 8, 2, 8)
    }
    x = torch.ones((4, k), dtype=torch.bfloat16)
    weight = torch.zeros((32, k), dtype=torch.bfloat16)
    # One significant product per K128 tile. A single chain retains the
    # last product. The second regular split rounds it away before the join.
    weight[:, 0] = 1
    weight[:, span] = -1
    weight[:, span + 128] = 2**-26
    fp8 = torch.float8_e4m3fn
    exp = torch.where(weight != 0, torch.frexp(weight.float())[1] + 126, 127)
    scale = torch.exp2((exp - 127).float())
    decoded = (weight.float() / scale).to(fp8).float() * scale
    assert torch.equal(decoded, weight.float())
    partials = _ordered_dot(x, decoded, 2, 128)
    expected = sum(
        x[:, offset : offset + span].float() @ decoded[:, offset : offset + span].T
        for offset in (0, span)
    )
    assert torch.equal(
        (partials[0] + partials[1]).to(torch.bfloat16), expected.to(torch.bfloat16)
    )
    assert torch.all(expected == 0)
    assert torch.all(_ordered_dot(x, decoded, 1, 128)[0] == 2**-26)


def _fold_halves(x):
    while x.shape[-1] > 1:
        low, high = x.chunk(2, -1)
        x = low + high
    return x[..., 0]


def _quant_reference(x, routed):
    groups = x.float().reshape(x.shape[0], -1, 32)
    amax = groups.abs().amax(dim=-1)
    if not routed:
        amax = amax.clamp_min(1e-4)
    raw = amax * (1.0 / 448.0)
    fraction, exponent = torch.frexp(raw)
    scale_bytes = exponent - (fraction == 0.5).int() + 127
    if routed:
        scale_bytes = torch.where(raw <= 2.0**-127, 0, scale_bytes.clamp_max(254))
        scale_bytes = torch.where(raw.isnan(), 255, scale_bytes)
    exponent = scale_bytes - 127
    inverse = torch.exp2(-exponent.float())
    inverse = torch.where(scale_bytes == 255, 0.0, inverse)
    q = groups * inverse.unsqueeze(-1)
    if routed:
        q = q.clamp(-448.0, 448.0)
    return q.reshape_as(x).to(torch.float8_e4m3fn), scale_bytes.to(torch.uint8)


@pytest.mark.parametrize("size,lanes_per_thread", [(2048, 8), (512, 2)])
def test_rmsnorm_and_quantization_cpu(size, lanes_per_thread):
    g = torch.Generator().manual_seed(size)
    x = torch.randint(-16, 17, (4, size), generator=g).to(torch.bfloat16)
    gain = torch.randn(size, generator=g).to(torch.bfloat16).float()
    squares = x.float().square().reshape(4, 4, 4, 16, lanes_per_thread)
    # Register pairs, four DPP reductions inside each 16-lane group, then
    # two within the wave and two across waves.
    if lanes_per_thread == 8:
        squares = squares[..., [0, 1, 4, 5, 2, 3, 6, 7]]
    lanes = _fold_halves(squares)
    groups = _fold_halves(lanes)
    waves = _fold_halves(groups[..., [0, 2, 1, 3]])
    total = _fold_halves(waves)
    expected = (
        x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5) * gain
    ).to(torch.bfloat16)
    got = (x.float() * torch.rsqrt(total[:, None] / size + 1e-5) * gain).to(
        torch.bfloat16
    )
    assert torch.equal(got, expected)
    if size == 2048:
        q, scale = _quant_reference(expected, routed=False)
        groups = got.view(4, -1, 32).float()
        raw = groups.abs().amax(-1).clamp_min(1e-4) * (1 / 448.0)
        bits = raw.view(torch.int32)
        exp = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0)
        codes = (groups * torch.exp2(127 - exp.float())[:, :, None]).to(q.dtype)
        assert torch.equal(exp, scale.to(torch.int32))
        assert torch.equal(codes.reshape_as(q).view(torch.uint8), q.view(torch.uint8))


def test_absorption_rotary_and_write_cpu():
    generator = torch.Generator().manual_seed(542)
    a = torch.randint(-8, 9, (4, 192), generator=generator).to(torch.bfloat16)
    w = torch.randint(-8, 9, (64, 192), generator=generator).to(torch.bfloat16)
    acc = _ordered_dot(a, w, 1, 32)[0]
    assert torch.equal(
        acc.to(torch.bfloat16), (a.float() @ w.float().T).to(torch.bfloat16)
    )
    rope = acc.to(torch.bfloat16).float().reshape(4, 32, 2)
    pos = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
    axes = torch.arange(32).remainder(3).repeat(2)
    cos_sin = torch.randn((12, 64), generator=generator)
    gathered = cos_sin[pos.T[:, axes], torch.arange(64)]
    a, b = rope.unbind(-1)
    cos, sin = gathered.split(32, -1)
    rotated = (
        torch.stack(
            (torch.addcmul(-b * sin, a, cos), torch.addcmul(a * sin, b, cos)), -1
        )
        .reshape(4, 64)
        .to(torch.bfloat16)
    )
    expected_cos = torch.stack(
        [cos_sin[pos[axis], col] for col, axis in enumerate(axes)], -1
    )
    c, s = expected_cos.split(32, -1)
    expected = (
        torch.stack(
            ((a.double() * c + (-b * s)).float(), (b.double() * c + a * s).float()), -1
        )
        .reshape(4, 64)
        .to(torch.bfloat16)
    )
    assert torch.equal(rotated, expected)
    cache = torch.full((3, 64, 576), 42.0, dtype=torch.bfloat16)
    slots = torch.tensor([63, 64, 69, 130])
    latent = torch.randn((4, 512), generator=generator).to(cache.dtype)
    cache[slots // 64, slots % 64] = torch.cat((latent, rotated), -1)
    reference = torch.full_like(cache, 42.0)
    reference.view(-1, 576)[slots] = torch.cat((latent, expected), -1)
    assert torch.equal(cache.view(torch.int16), reference.view(torch.int16))


def _project(x, weight, scale):
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
        gluon_mm_mxfp8_decode_num_counters_gfx950,
        launch_gluon_mm_mxfp8_decode_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.quantization import (
        launch_gluon_quantize_fp8_group32_ue8m0_gfx950,
    )

    values, exps = launch_gluon_quantize_fp8_group32_ue8m0_gfx950(x)
    counters = gluon_mm_mxfp8_decode_num_counters_gfx950(
        x.shape[0], *weight.shape, fp32_scales=False, preshuffled=False
    )
    return launch_gluon_mm_mxfp8_decode_gfx950(
        values,
        weight,
        exps,
        scale,
        x.dtype,
        alpha=None,
        block_size=[1, 32],
        counters=torch.zeros(counters, device=x.device, dtype=torch.int32),
        out=None,
        B_preshuffled=None,
        allocate_partials=lambda device, numel: torch.empty(
            numel, device=device, dtype=torch.float32
        ),
    )


def _rotary_inputs(positions, table, axes):
    if positions.ndim == 2:
        columns = torch.arange(64, device=table.device)
        table = table[positions.T[:, axes], columns].contiguous()
        positions = torch.arange(positions.shape[1], device=table.device)
    return positions, table


def _regular(inputs, cache):
    from tokenspeed_kernel.ops.attention.mla._triton.absorb_prologue import (
        launch_triton_mla_absorb_prologue,
    )
    from tokenspeed_kernel.ops.embedding import FusedMLASetKVBufferArg
    from tokenspeed_kernel.ops.embedding.triton import mla_rope_set_kv_buffer_args
    from tokenspeed_kernel.ops.layernorm.triton import rmsnorm_fused_parallel

    qkv = _project(inputs["hidden"], inputs["qkv_a_weight"], inputs["qkv_a_scale"])
    rows = qkv.shape[0]
    q, latent = qkv.split((2048, 576), -1)
    k, k_rope = latent[:, None, :].split((512, 64), -1)
    q_norm = torch.empty_like(q)
    rmsnorm_fused_parallel(
        q,
        inputs["q_norm_weight"],
        q_norm,
        k[:, 0],
        inputs["kv_norm_weight"],
        k[:, 0],
        1e-5,
    )
    q_nope, q_rope = (
        _project(q_norm, inputs["q_b_weight"], inputs["q_b_scale"])
        .view(rows, 8, 256)
        .split((192, 64), -1)
    )
    positions, table = _rotary_inputs(
        inputs["positions"], inputs["cos_sin_cache"], inputs["rope_axes"]
    )
    out = torch.empty((rows, 8, 576), dtype=qkv.dtype, device=qkv.device)
    launch = mla_rope_set_kv_buffer_args(
        positions,
        q_rope,
        k_rope,
        table,
        False,
        FusedMLASetKVBufferArg(
            kv_buffer=cache,
            cache_loc=inputs["write_slots"],
            k_nope=k,
            q_nope=None,
            sanitize=False,
            write_mask=None,
        ),
        out[..., 512:],
    )
    launch_triton_mla_absorb_prologue(launch, q_nope, inputs["w_kc"], out[..., :512])
    return out, q_norm


def _regular_index(inputs, q_norm, cache):
    from tokenspeed_kernel.ops.embedding import apply_rope
    from tokenspeed_kernel.ops.kvcache.triton import (
        index_k_block_split_scatter,
        quantize_index_k_rows,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
        gluon_mm_a16w16_decode_num_counters_gfx950,
        launch_gluon_mm_a16w16_decode_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.transform.hadamard import (
        launch_gluon_hadamard_transform_128_gfx950,
    )

    rows = q_norm.shape[0]
    q = _project(q_norm, inputs["index_q_weight"], inputs["index_q_scale"]).view(
        rows, 32, 128
    )
    wk = inputs["index_wk"]
    if rows > 1:
        hidden = inputs["hidden"]
        counters = torch.zeros(
            gluon_mm_a16w16_decode_num_counters_gfx950(rows, *wk.shape),
            dtype=torch.int32,
            device=hidden.device,
        )
        wk = launch_gluon_mm_a16w16_decode_gfx950(
            hidden, wk, torch.bfloat16, counters=counters
        )
    k = torch.nn.functional.layer_norm(
        wk[:, :128].float(),
        (128,),
        inputs["index_norm_weight"],
        inputs["index_norm_bias"],
        1e-6,
    ).to(torch.bfloat16)
    positions, table = _rotary_inputs(
        inputs["positions"], inputs["index_cos_sin_cache"], inputs["index_rope_axes"]
    )
    q_rope, k_rope = apply_rope(
        positions,
        q[..., :64],
        k[:, None, :64],
        64,
        table,
        is_neox=False,
    )
    if q_rope.data_ptr() != q.data_ptr():
        q[..., :64] = q_rope
    if k_rope.data_ptr() != k.data_ptr():
        k[..., :64] = k_rope[:, 0]
    q = launch_gluon_hadamard_transform_128_gfx950(q, scale=128**-0.5)
    k = launch_gluon_hadamard_transform_128_gfx950(k, scale=128**-0.5)
    codes, scales = quantize_index_k_rows(k, group_size=128)
    index_k_block_split_scatter(
        cache,
        codes,
        scales,
        inputs["index_write_slots"],
        page_size=64,
        head_dim=128,
        group_size=128,
        write_mask=None,
    )
    return q


def _gpu_inputs(rows, kind):
    generator = torch.Generator(device="cuda").manual_seed(2067)

    def init(shape, dtype):
        if dtype == torch.uint8:
            return torch.randint(
                118, 126, shape, generator=generator, device="cuda", dtype=dtype
            )
        if dtype == torch.int64:
            return torch.empty(shape, dtype=dtype, device="cuda")
        return torch.randn(shape, device="cuda", generator=generator).to(dtype)

    inputs = _inputs(rows, init)
    pos = torch.arange(rows, device="cuda")
    inputs["positions"].copy_(torch.stack((pos + 3, pos + 9, pos + 17)))
    inputs["rope_axes"].copy_(torch.arange(32, device="cuda").remainder(3).repeat(2))
    inputs["write_slots"].copy_(pos * 5 + 56)
    if kind in ("I", "Ib"):
        inputs.update(_index_inputs(rows, init, kind))
        inputs["index_rope_axes"].copy_(
            torch.arange(32, device="cuda").remainder(3).flip(0).repeat(2)
        )
        inputs["index_write_slots"].copy_(pos * 4 + 58)
    if kind == "I":
        inputs["index_head_weights"] = torch.mm(
            inputs["hidden"], init((6144, 32), torch.bfloat16), out_dtype=torch.float32
        )
        if rows == 1:
            inputs["index_wk"] = torch.nn.functional.linear(
                inputs["hidden"], init((160, 6144), torch.bfloat16)
            )
    return inputs


def _index_reference(hidden, weight, depth):
    assert depth <= 64
    x, w = hidden.double(), weight.double()
    return x @ w.T, (depth + 2) * 2.0**-24 * (x.abs() @ w.abs().T)


def _bf16_ulp(x):
    return torch.exp2((torch.log2(x.abs()).floor() - 7).clamp_min(-133))


@pytest.mark.parametrize(
    "rows,columns,depth",
    [(16, 32, front.INDEX_WEIGHTS_FP32_DEPTH), (1, 160, front.MERGED_WK_FP32_DEPTH)],
)
@pytest.mark.parametrize("adversarial", [False, True])
def test_index_gemv_order(rows, columns, depth, adversarial):
    from test_glm_loop_moe_ffn_gfx950 import _router_order

    g = torch.Generator().manual_seed(547)
    hidden = torch.randn(rows, 6144, generator=g, dtype=torch.bfloat16)
    weight = torch.randn(columns, 6144, generator=g, dtype=torch.bfloat16)
    if adversarial:
        hidden[0].fill_(1)
        weight[0] = weight.new_tensor([2**32, 1, -(2**32), -1]).repeat(1536)
        weight[1].zero_()
        weight[2:].mul_(2.0**64)
    ref, bound = _index_reference(hidden, weight, depth)
    actual = _router_order(hidden, weight)
    assert ((actual.double() - ref).abs() <= bound).all()
    if adversarial:
        assert actual[0, 0] == -256
    if rows == 1:
        error = (actual.bfloat16().double() - ref).abs()
        assert (error <= bound + 0.5 * _bf16_ulp(ref.abs() + bound)).all()


def _check_index_gemvs(inputs, weights, buffers, plan):
    from test_glm_loop_moe_ffn_gfx950 import _router_order

    x, w = inputs["hidden"], inputs["index_wk"]
    ref, bound = _index_reference(x, w[128:], front.INDEX_WEIGHTS_FP32_DEPTH)
    assert ((weights.double() - ref).abs() <= bound).all()
    assert torch.equal(weights, _router_order(x, w[128:]))
    if plan.rows > 1:
        return inputs

    start = plan.offset("merged_wk")
    bits = buffers.scratch[start : start + 160].to(torch.int32)
    wk = bits.view(torch.float32).view(1, 160)
    assert torch.equal(wk, _router_order(x, w).bfloat16().float())
    ref, bound = _index_reference(x, w, front.MERGED_WK_FP32_DEPTH)
    error = (wk.double() - ref).abs()
    assert (error <= bound + 0.5 * _bf16_ulp(ref.abs() + bound)).all()
    regular = torch.nn.functional.linear(x, w)
    ulp = _bf16_ulp(ref)
    fused = error / ulp
    baseline = (regular.double() - ref).abs() / ulp
    for stat in (torch.max, lambda a: a.square().mean().sqrt()):
        limit = stat(baseline)
        assert stat(fused) <= (2 * limit if limit > 0 else 0.5)
    return dict(inputs, index_wk=wk.bfloat16())


@pytest.mark.parametrize("rows", [1, 4, 8, 16])
@pytest.mark.parametrize("diagnostic", [False, True])
@pytest.mark.parametrize("kind", ["S", "I", "Ib"])
def test_regular_parity_on_dirty_scratch(rows, diagnostic, kind):
    if not torch.cuda.is_available() or not is_cdna4():
        pytest.skip("Requires gfx950")
    plan = front.attn_front_plan(
        kind, rows, poll_timeout_shift=27 if diagnostic else None
    )
    buffers = front.AttnFrontBuffers.allocate(plan, "cuda")
    buffers.scratch.fill_(-1)
    # The diagnostic run passes the count that comes back to zero.
    counts = [-3, -2, 0, 1] if diagnostic else [41, 42, 43, 44]
    buffers.steps.fill_(counts[0])
    inputs = _gpu_inputs(rows, kind)
    reference_cache = inputs["kv_cache"].clone()
    index_reference = inputs["index_cache"].clone() if kind != "S" else None
    ticks = (
        torch.zeros(
            (plan.grid, int(trace.EVENTS), front.NUM_WARPS),
            dtype=torch.int64,
            device="cuda",
        )
        if diagnostic
        else None
    )
    record = (
        stuck.stuck_buffer(plan.grid, front.NUM_WARPS, None, 0, 0)
        if diagnostic
        else None
    )
    records = None if record is None else record.tensor
    for step in range(3):
        if step == 1:
            inputs["positions"] = inputs["positions"].T.contiguous().T
        if step == 2:
            inputs["hidden"].neg_()
            if kind == "I":
                inputs["index_head_weights"].neg_()
                if rows == 1:
                    inputs["index_wk"].neg_()
        query, q_norm = _regular(inputs, reference_cache)
        if step == 0:
            out = front.launch_gluon_glm_loop_attn_front_gfx950(
                plan, buffers, inputs, ticks=ticks, stuck=records
            )
        else:
            with assert_no_triton_compile(front.gluon_glm_loop_attn_front_gfx950):
                out = front.launch_gluon_glm_loop_attn_front_gfx950(
                    plan, buffers, inputs, ticks=ticks, stuck=records
                )
        assert torch.equal(out["query"], query)
        assert out["kv_cache"] is inputs["kv_cache"]
        assert torch.equal(
            out["kv_cache"].view(torch.int16), reference_cache.view(torch.int16)
        )
        if kind in ("I", "Ib"):
            reference_inputs = inputs
            if kind == "Ib":
                reference_inputs = _check_index_gemvs(
                    inputs, out["index_head_weights"], buffers, plan
                )
            else:
                assert out["index_head_weights"] is inputs["index_head_weights"]
            expected_index = _regular_index(reference_inputs, q_norm, index_reference)
            assert torch.equal(out["index_query"], expected_index)
            assert out["index_cache"] is inputs["index_cache"]
            assert torch.equal(out["index_cache"], index_reference)
        if step == 0:
            first = {name: value.clone() for name, value in out.items()}
        elif step == 1:
            for name, value in out.items():
                assert torch.equal(value, first[name]), name
        assert torch.all(buffers.steps == counts[step + 1])
    if diagnostic:
        for i, stage in enumerate(plan.stages):
            ct = (torch.arange(stage.tasks, device="cuda") + stage.base) % plan.grid
            assert torch.all(ticks[ct, i * 4 : i * 4 + 4] != 0)
        assert torch.count_nonzero(records[:-1]) == 0


@pytest.mark.parametrize("rows", range(1, 17))
@pytest.mark.parametrize("kind", ["S", "I", "Ib"])
def test_every_group_uses_its_own_scale(rows, kind):
    from tokenspeed_kernel_amd.ops.gfx950.quantization import (
        launch_gluon_quantize_fp8_group32_ue8m0_gfx950,
    )
    from utils import is_cdna4

    if not torch.cuda.is_available() or not is_cdna4():
        pytest.skip("Requires gfx950")
    inputs = _gpu_inputs(rows, kind)
    # The 16 scales of a block all differ, so any other order changes the result.
    group = torch.arange(192, device="cuda").repeat_interleave(32)
    row = torch.arange(rows, device="cuda")[:, None]
    inputs["hidden"].mul_(torch.exp2(((group * 5 + row) % 16 - 8).float()))
    inputs["q_norm_weight"].mul_(torch.exp2((group[:2048] * 5 % 16 - 8).float()))
    plan = front.attn_front_plan(kind, rows, poll_timeout_shift=None)
    buffers = front.AttnFrontBuffers.allocate(plan, "cuda")
    cache = inputs["kv_cache"].clone()
    query, q_norm = _regular(inputs, cache)
    if kind != "S":
        reference = dict(inputs)
        if rows == 1:  # the index query does not depend on the key
            reference["index_wk"] = torch.zeros(
                (1, 160), dtype=torch.bfloat16, device="cuda"
            )
        index_query = _regular_index(reference, q_norm, inputs["index_cache"].clone())
    out = front.launch_gluon_glm_loop_attn_front_gfx950(
        plan, buffers, inputs, ticks=None, stuck=None
    )
    for region, x in (("norm_codes", inputs["hidden"]), ("q_codes", q_norm)):
        _, scales = launch_gluon_quantize_fp8_group32_ue8m0_gfx950(x)
        assert scales[0, :16].unique().numel() > 8
        start, width = plan.offset(region), x.shape[1]
        for r in range(rows):
            pairs = buffers.scratch[r * plan.row_pairs + start :][: width * 33 // 256]
            stored = pairs.view(torch.uint8)[width:]
            expected = scales[r].view(-1, 4, 4).transpose(1, 2).reshape(-1)
            assert torch.equal(stored, expected.view(torch.uint8)), (region, r)
    assert torch.equal(out["query"], query)
    assert torch.equal(out["kv_cache"].view(torch.int16), cache.view(torch.int16))
    if kind != "S":
        assert torch.equal(out["index_query"], index_query)


@pytest.mark.parametrize("kind", ["S", "I"])
def test_large_cache_offset(kind):
    if not torch.cuda.is_available() or not is_cdna4():
        pytest.skip("Requires gfx950")
    inputs = _gpu_inputs(1, kind)
    inputs["write_slots"].fill_(65)
    plan = front.attn_front_plan(kind, 1, poll_timeout_shift=None)
    buffers = front.AttnFrontBuffers.allocate(plan, "cuda")
    stride = 2**30 + 8
    plane = torch.empty(stride + 64 * 576, dtype=torch.bfloat16, device="cuda")
    cache = plane.as_strided((2, 64, 576), (stride, 576, 1))
    cache.fill_(7)
    inputs["kv_cache"] = cache
    expected_cache = cache.clone()
    expected_query, q_norm = _regular(inputs, expected_cache)
    if kind == "I":
        stride = 2**31 + 16
        storage = torch.empty(stride + 8448, dtype=torch.uint8, device="cuda")
        index_cache = storage.as_strided((2, 8448), (stride, 1))
        index_cache.fill_(23)
        inputs["index_cache"] = index_cache
        inputs["index_write_slots"].fill_(65)
        index_reference = index_cache.clone()
        expected_index = _regular_index(inputs, q_norm, index_reference)
    result = front.launch_gluon_glm_loop_attn_front_gfx950(
        plan, buffers, inputs, ticks=None, stuck=None
    )
    assert torch.equal(result["query"], expected_query)
    assert torch.equal(cache.view(torch.int16), expected_cache.view(torch.int16))
    if kind == "I":
        assert torch.equal(result["index_query"], expected_index)
        assert torch.equal(index_cache, index_reference)


@pytest.mark.parametrize("rows", range(2, 17))
def test_index_wk_dispatch(rows):
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import _choose_decode_config

    assert _choose_decode_config(rows, 160, 6144) == (
        32,
        32,
        256,
        2,
        2,
        2 if rows <= 4 else 3,
        8,
        8,
    )


def test_index_q_dispatch():
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import _choose_config

    assert {_choose_config(t, 4096, 2048, False) for t in range(1, 17)} == {
        (16, 32, 128, 1, 2, 8, 1, 8)
    }


def test_index_wk_split_rounding():
    x = torch.ones((2, 6144), dtype=torch.bfloat16)
    w = torch.zeros((160, 6144), dtype=torch.bfloat16)
    w[:, 0] = 1
    w[:, 768] = -1
    w[:, 1024] = 2**-26
    partials = _ordered_dot(x, w, 8, 32)
    acc = partials[0]
    for partial in partials[1:]:
        acc = acc + partial
    # The dot in split one rounds away the final small product.
    assert torch.all(acc.to(torch.bfloat16) == 0)
    assert torch.all(_ordered_dot(x, w, 1, 32)[0] == 2**-26)


def _fma_cpu(a, b, c):
    return (
        torch.as_tensor(a).double() * torch.as_tensor(b).double() + c.double()
    ).float()


def _welford_cpu(key, gamma, bias):
    chunks = key.reshape(-1, 32, 4).unbind(-1)
    mean = torch.zeros_like(chunks[0])
    m2 = torch.zeros_like(mean)
    for count, x in enumerate(chunks, 1):
        delta = x - mean
        mean = _fma_cpu(delta, 1 / count, mean)
        m2 += delta * (x - mean)
    for shift in (16, 8, 4, 2, 1):
        ml, mr = mean.split(shift, dim=-1)
        vl, vr = m2.split(shift, dim=-1)
        m2 = _fma_cpu((ml - mr).square() * (64 // shift), 0.5, vl + vr)
        mean = _fma_cpu(mr, 0.5, ml * 0.5)
    return _fma_cpu((key - mean) * torch.rsqrt(m2 / 128 + 1e-6), gamma, bias).to(
        torch.bfloat16
    )


def test_index_layernorm_and_hadamard_cpu():
    generator = torch.Generator().manual_seed(404)
    key = torch.randint(-8, 9, (16, 128), generator=generator).float()
    key[0] = 0
    key[1].fill_(2)
    gamma = torch.full((128,), 0.5)
    bias = torch.full((128,), 0.25)
    expected = torch.nn.functional.layer_norm(key, (128,), gamma, bias, 1e-6).to(
        torch.bfloat16
    )
    actual = _welford_cpu(key, gamma, bias)
    assert torch.equal(actual, expected)

    values = actual.float()
    cols = torch.arange(128)
    for shift in (8, 4, 2, 1, 16, 32, 64):
        peer = values[:, cols ^ shift]
        values = torch.where(cols & shift == 0, values + peer, peer - values)
    signs = torch.ones((1, 1))
    for _ in range(7):
        signs = torch.cat(
            (torch.cat((signs, signs), -1), torch.cat((signs, -signs), -1)), 0
        )
    expected = (actual.float() @ signs * (128**-0.5)).to(torch.bfloat16)
    result = (values * (128**-0.5)).to(torch.bfloat16)
    assert torch.equal(result, expected)


def test_index_cache_planes_cpu():
    slots = torch.tensor([1, 64, 129, 190])
    q = torch.arange(128, dtype=torch.float32).repeat(4, 1)
    q *= torch.tensor([0.0, -0.5, 2.0, 0.25])[:, None]
    scales = q.abs().amax(-1).clamp_min(1e-10) / 448.0
    codes = (q / scales[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    cache = torch.full((3, 8448), 17, dtype=torch.uint8)
    expected = cache.clone()
    page, offset = slots // 64, slots % 64
    cache[:, :8192].view(3, 64, 128)[page, offset] = codes.view(torch.uint8)
    cache[:, 8192:].view(torch.float32)[page, offset] = scales
    for i, slot in enumerate(slots.tolist()):
        base = slot % 64 * 128
        expected[slot // 64, base : base + 128] = codes.view(torch.uint8)[i]
        scale_at = 8192 + slot % 64 * 4
        expected[slot // 64, scale_at : scale_at + 4] = scales.view(torch.uint8)[
            4 * i : 4 * i + 4
        ]
    assert torch.equal(cache, expected)
