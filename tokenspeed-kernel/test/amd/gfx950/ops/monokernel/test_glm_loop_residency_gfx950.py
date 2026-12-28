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

"""The served GLM-5.4 grids fit two CTAs of four waves on each compute unit.

A monokernel hangs when one of its CTAs is not resident, so every row count
of every served launch kind is compiled here. The one-launch forms of the
loop window and the loop boundary run one CTA a row and wait for no other CTA.
They are compiled for spills alone.
"""

import re

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from test_glm_loop_attn_front_gfx950 import _index_inputs, _inputs  # noqa: E402
from tokenspeed_kernel.ops.metadata import window_slots  # noqa: E402
from tokenspeed_kernel.ops.residual import gated_blend  # noqa: E402
from tokenspeed_kernel_amd._triton import gluon, triton  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import (  # noqa: E402
    attn_layer,
    draft_moe,
    moe_ffn,
)

_COMPUTE_UNITS = 256
_SIMDS = 4
_WAVES = 4
_LDS_BYTES = 160 * 1024
_POINTERS = {
    torch.int64: "*i64",
    torch.int32: "*i32",
    torch.float32: "*fp32",
    torch.bfloat16: "*bf16",
    torch.float8_e4m3fn: "*fp8e4nv",
    torch.uint8: "*u8",
}


def _empty(shape, dtype):
    return torch.empty(shape, device="meta", dtype=dtype)


def _attn_front(rows, kind):
    plan = attn_layer.attn_front_plan(kind, rows, poll_timeout_shift=None)
    inputs = _inputs(rows, _empty)
    if kind != "S":
        inputs.update(_index_inputs(rows, _empty, kind))
    buffers = attn_layer.AttnFrontBuffers.allocate(plan, "meta")
    return plan, lambda: attn_layer.launch_gluon_glm_loop_attn_front_gfx950(
        plan, buffers, inputs, ticks=None, stuck=None
    )


def _expert_inputs(rows):
    q = torch.float8_e4m3fn
    return dict(
        hidden=_empty((rows, 6144), torch.bfloat16),
        w13=_empty((256, 512, 6144), q),
        w13_scale=_empty((256, 512, 192), torch.uint8),
        w2=_empty((256, 6144, 256), q),
        w2_scale=_empty((256, 6144, 8), torch.uint8),
        shared_w13=_empty((512, 6144), q),
        shared_w13_scale=_empty((512, 192), torch.uint8),
        shared_w2=_empty((6144, 256), q),
        shared_w2_scale=_empty((6144, 8), torch.uint8),
    )


def _draft_moe(rows):
    plan = draft_moe.draft_moe_plan(rows, poll_timeout_shift=None, test_outputs=False)
    inputs = dict(
        _expert_inputs(rows),
        ids=_empty((rows, 8), torch.int32),
        gamma=_empty((rows, 8), torch.float32),
    )
    buffers = moe_ffn.MoeFfnBuffers.allocate(plan, "meta")
    return plan, lambda: draft_moe.launch_gluon_glm_loop_draft_moe_gfx950(
        plan, buffers, inputs, ticks=None, stuck=None
    )


def _moe_ffn(rows):
    plan = moe_ffn.moe_ffn_plan(rows, poll_timeout_shift=None, test_outputs=False)
    inputs = dict(
        _expert_inputs(rows),
        router_weight=_empty((256, 6144), torch.bfloat16),
        router_bias=_empty((256,), torch.float32),
    )
    buffers = moe_ffn.MoeFfnBuffers.allocate(plan, "meta")
    return plan, lambda: moe_ffn.launch_gluon_glm_loop_moe_ffn_gfx950(
        plan,
        buffers,
        inputs,
        routed_scaling_factor=2.5,
        renormalize=True,
        ticks=None,
        stuck=None,
    )


def _compile(monkeypatch, module, name, launch):
    """Compile the kernel that ``launch`` starts, with its own arguments."""
    kernel = getattr(module, name)
    launches = []

    class Offline:
        def __getitem__(self, grid):
            def record(*args, **options):
                launches.append((grid, args, options))

            return record

    monkeypatch.setattr(module, name, Offline())
    launch()
    ((grid, args, options),) = launches
    signature, constants, attrs = {}, {}, {}
    for i, (arg_name, arg) in enumerate(zip(kernel.arg_names, args, strict=True)):
        if isinstance(arg, torch.Tensor):
            signature[arg_name] = _POINTERS[arg.dtype]
            attrs[i,] = [["tt.divisibility", 16]]
        elif isinstance(arg, tuple) and isinstance(arg[0], torch.Tensor):
            signature[arg_name] = tuple(_POINTERS[t.dtype] for t in arg)
            unhinted = getattr(arg, "__triton_do_not_specialize__", ())
            fields = getattr(arg, "_fields", range(len(arg)))
            for j, field in enumerate(fields):
                if field not in unhinted:
                    attrs[i, j] = [["tt.divisibility", 16]]
        elif isinstance(arg, int) and not arg_name.isupper():
            signature[arg_name] = "i32"
        else:
            constants[arg_name] = arg
    source = gluon._runtime.GluonASTSource(
        kernel, signature, constexprs=constants, attrs=attrs
    )
    target = triton.backends.compiler.GPUTarget("hip", "gfx950", 64)
    return grid, triton.compile(source, target=target, options=options)


def _check_resident(compiled, ctas_per_cu):
    asm = compiled.asm["amdgcn"]

    def resource(pattern):
        return int(re.findall(rf"{pattern}\s+(\d+)", asm)[-1])

    # LLVM's occupancy is the waves per SIMD that registers and LDS allow.
    assert resource("Occupancy:") * _SIMDS >= ctas_per_cu * _WAVES
    # Older releases add the LDS at launch, not to the fixed segment.
    lds = max(resource("amdhsa_group_segment_fixed_size"), compiled.metadata.shared)
    assert ctas_per_cu * lds <= _LDS_BYTES
    assert resource("amdhsa_private_segment_fixed_size") == 0
    assert resource("vgpr_spill_count:") == 0
    assert resource("sgpr_spill_count:") == 0


@pytest.mark.parametrize("rows", range(1, 17))
@pytest.mark.parametrize("kind", ["S", "I", "Ib", "moe_ffn", "draft_moe"])
def test_every_cta_is_resident(monkeypatch, kind, rows):
    if kind == "moe_ffn":
        module, name = moe_ffn, "gluon_glm_loop_moe_ffn_gfx950"
        plan, launch = _moe_ffn(rows)
    elif kind == "draft_moe":
        module, name = draft_moe, "gluon_glm_loop_draft_moe_gfx950"
        plan, launch = _draft_moe(rows)
    else:
        module, name = attn_layer, "gluon_glm_loop_attn_front_gfx950"
        plan, launch = _attn_front(rows, kind)
    grid, compiled = _compile(monkeypatch, module, name, launch)
    assert grid == (plan.grid,)
    _check_resident(compiled, -(-plan.grid // _COMPUTE_UNITS))


@pytest.mark.parametrize("explicit_requests", [False, True])
def test_window_slots_launch_does_not_spill(explicit_requests):
    signature = dict(
        table_ptr="*i32", lengths_ptr="*i32", slots_ptr="*i32", counts_ptr="*i32"
    )
    signature.update(k="i32", table_stride="i32")
    constants = dict(PAGE=64, WINDOW=128, WIDTH=512)
    if explicit_requests:
        signature["row_requests_ptr"] = "*i32"
    else:
        constants["row_requests_ptr"] = None
    _check_row_launch(window_slots._causal_window_slots_kernel, signature, constants)


@pytest.mark.parametrize("blends", [False, True])
def test_loop_boundary_launch_does_not_spill(blends):
    names = ["x_ptr", "residual_ptr", "weight_ptr", "blend_ptr", "copy_ptr"]
    signature = dict.fromkeys(names + ["normed_ptr"], "*bf16")
    constants = dict(N=6144, EPS=1e-5, BLOCK=8192)
    gate = dict.fromkeys(["entry_ptr", "logits_ptr"], "*bf16" if blends else None)
    (signature if blends else constants).update(gate)
    _check_row_launch(gated_blend._gated_blend_rmsnorm_kernel, signature, constants)


def _check_row_launch(kernel, signature, constants):
    """Compile a launch of one CTA a row. No CTA shares a unit up to 16 rows."""
    source = triton.compiler.ASTSource(kernel, signature, constexprs=constants)
    target = triton.backends.compiler.GPUTarget("hip", "gfx950", 64)
    compiled = triton.compile(source, target=target, options={"num_warps": _WAVES})
    _check_resident(compiled, 1)
