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
"""The fused layer boundary's per-row FP8 copy of its next input, and its
next input written into supplied storage, on gfx950."""

import re

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("gfx950 required", allow_module_level=True)

from tokenspeed_kernel.ops.residual import (  # noqa: E402
    post_norm_residual_pre_norm_bf16,
    post_norm_residual_pre_norm_bf16_fp8,
    residual_gate_coefficients,
)


@pytest.mark.parametrize("rows", [1, 17, 128, 172, 256])
def test_boundary_fp8_next_input_matches_the_row_reference(rows: int) -> None:
    """The FP8 next input (post_norm_residual_pre_norm_bf16_fp8) is the
    per-row FP8 quantization of the BF16 next
    input (scale = max(row amax / 448, 1e-12), codes = rows / scale rounded
    once to nearest even, both by IEEE division), at the FP8 window's row
    counts and past it, and asking for it leaves the residual and BF16
    outputs unchanged."""
    torch.manual_seed(43)
    stream = torch.randn(rows, 8192, device="cuda")
    branch = torch.randn_like(stream).bfloat16()
    post_weight = torch.randn(8192, device="cuda").bfloat16() * 0.1
    pre_weight = torch.randn_like(post_weight) * 0.1
    alpha, beta = residual_gate_coefficients(torch.randn_like(post_weight), 0.3, 1e-3)
    # A zero row takes the scale floor instead of dividing by zero.
    branch[0].zero_()
    stream[0].zero_()
    args = (stream, branch, post_weight, 1e-6, 1.0, alpha, beta, pre_weight,
            1e-6, 1.0, False, None, 1)  # fmt: skip
    stream_out, next_input, (codes, scales) = post_norm_residual_pre_norm_bf16_fp8(
        *args
    )
    # post_norm_residual_pre_norm_bf16 is the boundary the runtime calls
    # without the flag; the FP8-copy launch gives its residual and BF16 bits.
    plain = post_norm_residual_pre_norm_bf16(*args)
    assert len(plain) == 2
    assert torch.equal(stream_out.view(torch.int32), plain[0].view(torch.int32))
    assert torch.equal(next_input.view(torch.int16), plain[1].view(torch.int16))
    # CPU reference: correctly rounded FP32 divisions, as the kernel's.
    values = next_input.float().cpu()
    reference = (values.abs().amax(1) / 448.0).clamp_min(1e-12)
    assert torch.equal(scales.reshape(-1).cpu(), reference)
    expected = (
        (values / reference[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    )
    assert torch.equal(codes.cpu().view(torch.uint8), expected.view(torch.uint8))
    assert not codes[0].float().any()


def test_boundary_fp8_refuses_what_no_fp8_reader_follows() -> None:
    """A mailbox branch, partials from several ranks, or no pre-norm: no FP8
    reader follows such a boundary, so the FP8 boundary refuses them."""
    torch.manual_seed(3)
    weight = torch.randn(8192, device="cuda").bfloat16() * 0.1
    alpha, beta = residual_gate_coefficients(torch.randn_like(weight), 0.3, 1e-3)
    stream = torch.randn(48, 8192, device="cuda")
    branch = torch.randn_like(stream).bfloat16()

    def call(pre_weight, sentinel, ranks):
        return post_norm_residual_pre_norm_bf16_fp8(
            stream, branch, weight, 1e-6, 1.0, alpha, beta, pre_weight, 1e-6,
            1.0, False, sentinel, ranks,
        )  # fmt: skip

    with pytest.raises(ValueError, match="needs the pre-norm"):
        call(None, None, 1)
    with pytest.raises(ValueError, match="no mailbox"):
        call(weight, 0x7FFF7FFF, 1)
    with pytest.raises(ValueError, match="partials-per-rank"):
        call(weight, None, 2)


def test_boundary_fp8_compiles_once_for_every_row_count() -> None:
    """The FP8 boundary kernel takes the row count at runtime: after one
    launch, other row counts compile nothing."""
    from tokenspeed_kernel.ops.residual._triton import gated_boundary_fp8

    torch.manual_seed(5)
    weight = torch.randn(8192, device="cuda").bfloat16() * 0.1
    alpha, beta = residual_gate_coefficients(torch.randn_like(weight), 0.3, 1e-3)

    def call(rows: int) -> None:
        stream = torch.randn(rows, 8192, device="cuda")
        branch = torch.randn_like(stream).bfloat16()
        post_norm_residual_pre_norm_bf16_fp8(
            stream, branch, weight, 1e-6, 1.0, alpha, beta, weight, 1e-6, 1.0,
            False, None, 1,
        )  # fmt: skip

    call(33)
    kernel = gated_boundary_fp8._post_norm_residual_pre_norm_fp8_kernel
    with assert_no_triton_compile(kernel):
        for rows in (1, 17, 64, 65, 128, 129, 300):
            call(rows)


@pytest.mark.parametrize("rows", [48, 56, 64, 80])
def test_boundary_writes_the_next_input_into_supplied_storage(rows: int) -> None:
    """With ``pre_bf16_out`` the boundary writes the BF16 next input into that
    storage (write-through stores, for an Iris row gather's source) with the
    bits it returns in new storage, leaves the residual unchanged, keeps the
    storage's other rows, and replays in a CUDA graph with fresh inputs. The
    row counts are one rank's share of 192, 224, 256 and 320 rows at TP4."""
    torch.manual_seed(rows)
    stream = torch.randn(rows, 8192, device="cuda")
    branch = torch.randn_like(stream).bfloat16()
    post_weight = torch.randn(8192, device="cuda").bfloat16() * 0.1
    pre_weight = torch.randn_like(post_weight) * 0.1
    alpha, beta = residual_gate_coefficients(torch.randn_like(post_weight), 0.3, 1e-3)
    args = (stream, branch, post_weight, 1e-6, 1.0, alpha, beta, pre_weight,
            1e-6, 1.0, False, None, 1)  # fmt: skip
    # A larger buffer: the boundary must write only its leading rows.
    storage = torch.full((rows + 8, 8192), float("nan"), device="cuda").bfloat16()
    target = storage[:rows]
    stream_out, next_input = post_norm_residual_pre_norm_bf16(
        *args, pre_bf16_out=target
    )
    assert next_input.data_ptr() == target.data_ptr()
    plain = post_norm_residual_pre_norm_bf16(*args)
    assert torch.equal(stream_out.view(torch.int32), plain[0].view(torch.int32))
    assert torch.equal(target.view(torch.int16), plain[1].view(torch.int16))
    assert storage[rows:].isnan().all()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = post_norm_residual_pre_norm_bf16(*args, pre_bf16_out=target)
    for step in range(3):
        stream.add_((step + 1) / 16)
        branch.mul_(-0.5)
        target.fill_(float("nan"))
        expected = post_norm_residual_pre_norm_bf16(*args)
        graph.replay()
        assert torch.equal(replayed[0].view(torch.int32), expected[0].view(torch.int32))
        assert torch.equal(target.view(torch.int16), expected[1].view(torch.int16))


def test_boundary_next_input_store_codegen() -> None:
    """Supplied next-input storage is an Iris row gather's source, published
    without a release: only write-through stores (sc0 sc1 on gfx950) make the
    rows visible to peers. Compile both variants without launching: they
    issue the same store instructions; with write-through some carry sc0 sc1
    (the next input's) and others not (the residual stream's), without it
    none does."""
    from tokenspeed_kernel._triton import triton
    from tokenspeed_kernel.ops.residual._triton.gated_boundary import (
        _post_norm_residual_pre_norm_kernel,
    )

    def stores(pre_write_through: bool) -> list[str]:
        fn = _post_norm_residual_pre_norm_kernel
        pointers = {
            "stream_ptr": "*fp32",
            "branch_ptr": "*bf16",
            "post_weight_ptr": "*bf16",
            "alpha_ptr": "*fp32",
            "beta_ptr": "*fp32",
            "pre_weight_ptr": "*bf16",
            "out_stream_ptr": "*fp32",
            "out_pre_fp32_ptr": "*fp32",
            "out_pre_bf16_ptr": "*bf16",
        }
        # The launch's constants for an 8192-wide row with both norms.
        constexprs = {
            "width": 8192,
            "post_eps": 1e-6,
            "post_weight_offset": 1.0,
            "pre_eps": 1e-6,
            "pre_weight_offset": 1.0,
            "sentinel_word": 0,
            "sentinel_half": 0,
            "POST_HAS_WEIGHT": True,
            "HAS_PRE": True,
            "BLOCK": 8192,
            "ENABLE_PDL": False,
            "RETURN_PRE_FP32": False,
            "PRE_BF16_WRITE_THROUGH": pre_write_through,
            "MAILBOX": False,
            "MAILBOX_BLOCK_WIDTH": 8192,
            "MAILBOX_BLOCK_STRIDE": 8192,
        }
        signature = {**pointers, **{name: "constexpr" for name in constexprs}}
        attrs = {
            (index,): [["tt.divisibility", 16]]
            for index, name in enumerate(fn.arg_names)
            if name in pointers
        }
        source = triton.compiler.ASTSource(
            fn=fn, signature=signature, constexprs=constexprs, attrs=attrs
        )
        kernel = triton.compile(
            source,
            target=triton.backends.compiler.GPUTarget("hip", "gfx950", 64),
            options={"num_warps": 16},
        )
        return re.findall(
            r"^\s*(?:global|buffer)_store_\w+[^\n]*", kernel.asm["amdgcn"], re.M
        )

    def write_through(lines: list[str]) -> list[str]:
        return [line for line in lines if re.search(r"\bsc0 sc1\b", line)]

    plain, through = stores(False), stores(True)
    assert sorted(line.split()[0] for line in through) == sorted(
        line.split()[0] for line in plain
    ), (through, plain)
    assert not write_through(plain), plain
    assert 0 < len(write_through(through)) < len(through), through
