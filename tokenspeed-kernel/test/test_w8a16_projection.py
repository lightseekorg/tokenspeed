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

import pytest
import torch
from tokenspeed_kernel.ops.gemm.w8a16 import (
    plan_w8a16_fp8_block_mm,
    w8a16_fp8_block_mm,
)
from tokenspeed_kernel.platform import Platform
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec
from tokenspeed_kernel.signature import dense_tensor_format, format_signature


def _reference_w8a16(x, codes, scales, out):
    # A real reference provider: this tests dispatch without optional libraries.
    assert x.is_contiguous()
    assert all(tensor.data_ptr() % 16 == 0 for tensor in (x, codes, scales, out))
    assert x.shape[0] > 0
    weight = (
        codes.float() * scales.repeat_interleave(128, 0).repeat_interleave(128, 1)
    ).bfloat16()
    for row in range(x.shape[0]):
        out[row].copy_(torch.mv(weight.float(), x[row].float()).bfloat16())


@pytest.mark.usefixtures("fresh_registry")
@pytest.mark.parametrize("batch_invariant", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("offset_input", [None, "x", "codes", "scales", "all"])
def test_registered_w8a16_projection(
    batch_invariant, with_bias, offset_input, h100_platform, monkeypatch
):
    # Only selection needs device metadata; the reference leaf runs on CPU.
    # Restore any previous singleton after the test, without detecting a GPU.
    monkeypatch.setattr(Platform, "_instance", h100_platform)

    def reference_projection(x, leaf_codes, leaf_scales, out):
        # The provider must see canonical weight storage, including after updates.
        assert leaf_codes is codes
        assert leaf_scales is scales
        _reference_w8a16(x, leaf_codes, leaf_scales, out)

    KernelRegistry.get().register(
        KernelSpec(
            name="reference_w8a16",
            family="gemm",
            mode="w8a16_fp8_block_mm",
            solution="reference",
            features=frozenset({"batch_invariant"}),
            traits={
                "operands_aligned_16": frozenset({True}),
                "scales_aligned_16": frozenset({True}),
                "out_aligned_16": frozenset({True}),
            },
            format_signatures=frozenset(
                {
                    format_signature(
                        a=dense_tensor_format(torch.bfloat16),
                        b=dense_tensor_format(torch.float8_e4m3fn),
                        scales=dense_tensor_format(torch.float32),
                    )
                }
            ),
        ),
        reference_projection,
    )
    plan = plan_w8a16_fp8_block_mm(
        input_size=256, output_size=256, batch_invariant=batch_invariant
    )
    assert plan.mode == "w8a16_fp8_block_mm"
    assert plan.kernel.name == "reference_w8a16"
    # Exact dyadic data separates the wrapper contract from reduction tolerances.
    x = (torch.arange(3 * 512).reshape(3, 512) % 5).bfloat16()[:, ::2]
    codes = (torch.arange(256 * 256).reshape(256, 256) % 7 - 3).to(torch.float8_e4m3fn)
    scales = torch.tensor([[0.25, 0.125], [0.5, 0.25]])

    # Offset activations are normalized; offset canonical weights must fail
    # explicitly rather than trigger a full-weight copy on every forward.
    def offset_view(tensor):
        storage = tensor.new_empty(tensor.numel() + 1)
        view = storage[1:].view(tensor.shape)
        view.copy_(tensor)
        assert view.is_contiguous() and view.data_ptr() % 16 != 0
        return view

    if offset_input in ("x", "all"):
        x = offset_view(x)
    if offset_input in ("codes", "all"):
        codes = offset_view(codes)
    if offset_input in ("scales", "all"):
        scales = offset_view(scales)
    bias = torch.arange(256).bfloat16() / 8 if with_bias else None
    if offset_input in ("codes", "scales", "all"):
        operand = "codes" if offset_input in ("codes", "all") else "scales"
        for rows in (x, x[:0]):
            with pytest.raises(ValueError, match=f"16-byte-aligned {operand}"):
                w8a16_fp8_block_mm(rows, codes, scales, bias=bias, plan=plan)
        return
    for version in range(2):
        codes.copy_((codes.float() + version).to(codes.dtype))
        scales.mul_(2)
        weight = (
            codes.float() * scales.repeat_interleave(128, 0).repeat_interleave(128, 1)
        ).bfloat16()
        actual = w8a16_fp8_block_mm(x, codes, scales, bias=bias, plan=plan)
        expected = torch.mm(x.float(), weight.float().T).bfloat16()
        if bias is not None:
            expected = expected + bias
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        single = w8a16_fp8_block_mm(x[:1], codes, scales, bias=bias, plan=plan)
        torch.testing.assert_close(single, actual[:1], rtol=0, atol=0)
        empty = w8a16_fp8_block_mm(x[:0], codes, scales, bias=bias, plan=plan)
        assert empty.shape == (0, 256)
        assert empty.dtype == torch.bfloat16
    with pytest.raises(ValueError, match="static trait n changed"):
        w8a16_fp8_block_mm(x, codes[:128], scales[:1], bias=None, plan=plan)
