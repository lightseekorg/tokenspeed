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
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.platform import current_platform
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd._triton import gluon, triton  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import (  # noqa: E402
    repeat_attn,
    repeat_value,
)

_POINTERS = {
    torch.int32: "*i32",
    torch.float32: "*fp32",
    torch.bfloat16: "*bf16",
    torch.float8_e4m3fn: "*fp8e4nv",
    torch.uint8: "*u8",
}


def _empty(shape, dtype):
    return torch.empty(shape, device="meta", dtype=dtype)


def _compile_launch(monkeypatch, module, name, launch):
    """Compile the kernel that ``launch`` starts, without a GPU."""
    kernel = getattr(module, name)
    compiled = []

    class Offline:
        def __getitem__(self, grid):
            return self.compile

        def compile(self, *args, **options):
            names = kernel.arg_names
            constants = {n: options.pop(n) for n in names[len(args) :]}
            signature, attrs = {}, {}
            for i, (arg_name, arg) in enumerate(zip(names, args)):
                if isinstance(arg, torch.Tensor):
                    signature[arg_name] = _POINTERS[arg.dtype]
                    attrs[i,] = [["tt.divisibility", 16]]
                else:
                    signature[arg_name] = "fp32" if isinstance(arg, float) else "i32"
            source = gluon._runtime.GluonASTSource(
                kernel, signature, constexprs=constants, attrs=attrs
            )
            target = triton.backends.compiler.GPUTarget("hip", "gfx950", 64)
            compiled.append(triton.compile(source, target=target, options=options))

    monkeypatch.setattr(module, name, Offline())
    outputs = launch()
    asm = compiled[0].asm["amdgcn"]
    assert "illegal copy" not in asm
    assert not re.search(r"\bscratch_(?:load|store)", asm)
    assert int(re.search(r"sgpr_spill_count:\s+(\d+)", asm)[1]) == 0
    assert int(re.search(r"vgpr_spill_count:\s+(\d+)", asm)[1]) == 0
    return outputs


def _metadata(module, name, launch, monkeypatch):
    """The Proton metadata of the kernel that ``launch`` starts."""
    kernel, found = getattr(module, name), []

    class Offline:
        def __getitem__(self, grid):
            def record(*args, **options):
                bound = dict(zip(kernel.arg_names, args)) | options
                found.append(
                    module._launch_metadata(grid, SimpleNamespace(name=name), bound)
                )

            return record

    assert kernel.launch_metadata is module._launch_metadata
    monkeypatch.setattr(module, name, Offline())
    launch()
    return found[0]


def test_launch_metadata(monkeypatch):
    rows, heads = 4, 8

    def source(width):
        return (
            _empty((8192, 576), torch.bfloat16),
            _empty((rows, width), torch.int32),
            _empty((rows,), torch.int32),
        )

    core = _metadata(
        repeat_attn,
        "gluon_glm_loop_repeat_core_gfx950",
        lambda: repeat_attn.launch_gluon_glm_loop_repeat_core_gfx950(
            _empty((rows, heads, 576), torch.bfloat16),
            source(2048),
            source(512),
            softmax_scale=1 / 16,
        ),
        monkeypatch,
    )
    assert core["name"] == "gluon_glm_loop_repeat_core_gfx950 (rows=4)"
    assert core["flops"] == 2 * rows * heads * 2560 * (576 + 512)
    partials = rows * heads * 32 * (512 * 4 + 4)
    window = rows * heads * (512 * 2 + 4)
    keys, queries = rows * 2560 * (576 * 2 + 4), rows * 33 * heads * 576 * 2
    assert core["bytes"] == keys + queries + partials + window

    value = _metadata(
        repeat_value,
        "gluon_glm_loop_repeat_value_gfx950",
        lambda: repeat_value.launch_gluon_glm_loop_repeat_value_gfx950(
            _empty((rows, heads, 32, 512), torch.float32),
            _empty((rows, heads, 32), torch.float32),
            _empty((rows, heads, 512), torch.bfloat16),
            _empty((rows, heads), torch.float32),
            _empty((heads, 256, 512), torch.bfloat16),
        ),
        monkeypatch,
    )
    # Eight programs of 32 columns merge the same token and head.
    merges, columns = rows * heads * 8, heads * 256
    assert value["name"] == "gluon_glm_loop_repeat_value_gfx950 (rows=4)"
    assert value["flops"] == 2 * merges * 33 * 512 + 2 * rows * columns * 512
    assert value["bytes"] == (
        merges * (32 * (512 * 4 + 4) + 512 * 2 + 4 + 32 * 512 * 2)
        + rows * (columns * 3 + columns // 32)
    )


@pytest.mark.parametrize("rows", [3, 4, 8, 16])
def test_core_codegen(rows, monkeypatch):
    def source(width):
        return (
            _empty((8192, 576), torch.bfloat16),
            _empty((rows, width), torch.int32),
            _empty((rows,), torch.int32),
        )

    partial_out, partial_lse, window_out, window_lse = _compile_launch(
        monkeypatch,
        repeat_attn,
        "gluon_glm_loop_repeat_core_gfx950",
        lambda: repeat_attn.launch_gluon_glm_loop_repeat_core_gfx950(
            _empty((rows, 8, 576), torch.bfloat16),
            source(2048),
            source(512),
            softmax_scale=1 / 16,
        ),
    )
    assert partial_out.shape == (rows, 8, 32, 512)
    assert partial_lse.shape == (rows, 8, 32)
    assert window_out.shape == (rows, 8, 512)
    assert window_lse.shape == (rows, 8)


@pytest.mark.parametrize("rows", [3, 4, 8, 16])
def test_value_codegen(rows, monkeypatch):
    out, codes, scales = _compile_launch(
        monkeypatch,
        repeat_value,
        "gluon_glm_loop_repeat_value_gfx950",
        lambda: repeat_value.launch_gluon_glm_loop_repeat_value_gfx950(
            _empty((rows, 8, 32, 512), torch.float32),
            _empty((rows, 8, 32), torch.float32),
            _empty((rows, 8, 512), torch.bfloat16),
            _empty((rows, 8), torch.float32),
            _empty((8, 256, 512), torch.bfloat16),
        ),
    )
    assert out.shape == codes.shape == (rows, 2048)
    assert scales.shape == (rows, 64)


def test_rows_limit():
    """The kernels compute their row offsets in int32."""
    with pytest.raises(ValueError, match="1 to 16 rows, got 17"):
        repeat_attn.launch_gluon_glm_loop_repeat_core_gfx950(
            _empty((17, 8, 576), torch.bfloat16), (), (), softmax_scale=1 / 16
        )
    with pytest.raises(ValueError, match="1 to 16 rows, got 17"):
        repeat_value.launch_gluon_glm_loop_repeat_value_gfx950(
            _empty((17, 8, 32, 512), torch.float32), None, None, None, None
        )


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_cdna4,
    reason="requires a gfx950 GPU",
)
@pytest.mark.parametrize("cache_rows", [8192, 2**21], ids=["short", "wide"])
@pytest.mark.parametrize("rows", [1, 3, 4, 8, 16])
def test_matches_reference(rows, cache_rows):
    """One softmax over the history and the window, then the value projection.
    The byte offsets of the last rows of the wide cache do not fit in int32."""
    device, heads = torch.device("cuda"), 8
    generator = torch.Generator(device).manual_seed(rows)

    def randn(*shape):
        return torch.randn(
            shape, device=device, dtype=torch.bfloat16, generator=generator
        )

    def source(width, lens):
        kv = torch.zeros((cache_rows, 576), device=device, dtype=torch.bfloat16)
        kv[-8192:] = randn(8192, 576)
        slots = torch.stack(
            [
                torch.randperm(8192, device=device, generator=generator)[:width]
                for _ in range(rows)
            ]
        )
        slots = (slots + cache_rows - 8192).int()
        lens = torch.tensor(lens, dtype=torch.int32, device=device)
        return kv, slots, lens.repeat(rows)[:rows]

    query, weight = randn(rows, heads, 576), randn(heads, 256, 512) / 16
    history = source(2048, [2048, 1, 33, 1000])
    window = source(512, [512, 1, 100])
    out, codes, scales = repeat_attn.launch_gluon_glm_loop_repeat_attn_gfx950(
        query, history, window, weight, softmax_scale=1 / 16
    )

    expected = []
    for row in range(rows):
        kv = torch.cat(
            [
                kv[slots[row, : lens[row]].long()]
                for kv, slots, lens in (history, window)
            ]
        ).double()
        probs = (query[row].double() @ kv.T / 16).softmax(-1)
        latent = probs @ kv[:, :512]
        expected.append((weight.double() @ latent[:, :, None]).flatten())
    expected = torch.stack(expected)
    error = (out.double() - expected).abs().amax(1)
    assert (error < 0.02 * expected.square().mean(1).sqrt()).all(), error

    # E4M3 keeps four significant bits, and one scale serves 32 columns.
    values = codes.double() * torch.exp2(scales.double() - 127).repeat_interleave(32, 1)
    largest = out.double().abs().view(rows, -1, 32).amax(-1).repeat_interleave(32, 1)
    assert (
        (values - out.double()).abs() <= out.double().abs() / 16 + largest / 2**13
    ).all()
