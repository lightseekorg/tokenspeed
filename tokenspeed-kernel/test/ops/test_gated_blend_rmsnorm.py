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

"""The fused loop boundary must equal the BF16 tensor ops it replaces."""

import pytest
import torch
from tokenspeed_kernel.ops.layernorm import rmsnorm
from tokenspeed_kernel.ops.residual import gated_blend, gated_blend_rmsnorm
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
HIDDEN = 6144
EPS = 1e-5


def _reference(x, residual, weight, entry, logits):
    blend = x + residual
    if entry is not None:
        beta = logits.sigmoid()
        blend = entry + beta * (blend - entry)
    return rmsnorm(blend, weight, EPS), blend


def _rows(rows, scale, generator):
    # Each column has its own magnitude, as a residual stream does.
    values = torch.randn((rows, HIDDEN), device="cuda", generator=generator)
    spread = torch.randn(HIDDEN, device="cuda", generator=generator).exp()
    return (values * spread * scale).bfloat16()


def _check(x, residual, weight, entry, logits):
    inputs = [t for t in (x, residual, weight, entry, logits) if t is not None]
    before = [t.clone() for t in inputs]
    normed, blend, copy = gated_blend_rmsnorm(
        x, residual, weight, EPS, entry=entry, logits=logits
    )
    expected = _reference(x, residual, weight, entry, logits)
    for actual, want in zip((blend, normed, copy), (*expected[::-1], expected[1])):
        assert torch.equal(actual.view(torch.int16), want.view(torch.int16))
    assert blend.data_ptr() != copy.data_ptr()
    assert all(torch.equal(a, b) for a, b in zip(inputs, before, strict=True))


@requires_gpu
@pytest.mark.parametrize("rows", [1, 4, 6, 8, 16, 700])
def test_matches_the_separate_ops(rows):
    generator = torch.Generator("cuda").manual_seed(rows)
    weight = _rows(1, 0.1, generator)[0]
    for draw in range(24):
        scale = (0.01, 1.0, 30.0)[draw % 3]
        x, residual, entry = (_rows(rows, scale, generator) for _ in range(3))
        # Gates near 0, near 1/2 and near 1.
        logits = torch.randn((rows, 1), device="cuda", generator=generator)
        logits = (logits + (-8.0, 0.0, 8.0)[draw // 3 % 3]).bfloat16()
        _check(x, residual, weight, entry, logits)
        _check(x, residual, weight, None, None)


@pytest.mark.parametrize("rows", [0, 3])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=requires_gpu, id="cuda")]
)
def test_portable_kernel_takes_cpu_tensors_and_no_rows(device, rows):
    generator = torch.Generator().manual_seed(rows)
    x, residual, entry = (
        torch.randn((rows, 64), generator=generator).bfloat16().to(device)
        for _ in range(3)
    )
    logits = torch.randn((rows, 1), generator=generator).bfloat16().to(device)
    weight = torch.randn(64, generator=generator).bfloat16().to(device)
    normed, blend, copy = gated_blend.torch_gated_blend_rmsnorm(
        x, residual, weight, EPS, entry, logits
    )
    expected = entry + logits.sigmoid() * (x + residual - entry)
    assert torch.equal(blend, expected) and torch.equal(copy, expected)
    assert normed.shape == x.shape and normed.dtype == x.dtype
    norm = torch.nn.functional.rms_norm(expected.float(), (64,), weight.float(), EPS)
    torch.testing.assert_close(normed.float(), norm, rtol=2**-6, atol=1e-6)


@requires_gpu
def test_gate_matches_torch_for_every_bf16_logit():
    logits = torch.arange(-(2**15), 2**15, device="cuda").to(torch.int16)
    logits = logits.view(torch.bfloat16)
    logits = logits[~logits.isnan()][:, None]
    # With entry 0 and a sum of 1, the blend is the gate itself.
    zeros = torch.zeros((len(logits), 8), dtype=torch.bfloat16, device="cuda")
    ones = torch.ones_like(zeros)
    _, blend, _ = gated_blend_rmsnorm(
        ones, zeros, ones[0], EPS, entry=zeros, logits=logits
    )
    expected = logits.sigmoid().expand_as(blend)
    assert torch.equal(blend, expected)


@requires_gpu
@pytest.mark.skipif(
    not current_platform().is_amd, reason="the fused launch serves AMD GPUs"
)
def test_row_counts_share_one_binary():
    generator = torch.Generator("cuda").manual_seed(0)
    weight = _rows(1, 0.1, generator)[0]

    def run(rows):
        x, residual, entry = (_rows(rows, 1.0, generator) for _ in range(3))
        logits = torch.zeros((rows, 1), device="cuda", dtype=torch.bfloat16)
        for gate in ((entry, logits), (None, None)):
            gated_blend_rmsnorm(x, residual, weight, EPS, entry=gate[0], logits=gate[1])

    run(16)
    with assert_no_triton_compile(gated_blend._gated_blend_rmsnorm_kernel):
        for rows in (0, 1, 3, 4, 129):
            run(rows)


@pytest.mark.parametrize(
    "change, match",
    [
        ({"x": torch.zeros(2, 8)}, "x must be dense BF16"),
        ({"residual": torch.zeros(1, 8).bfloat16()}, "residual must be dense"),
        ({"weight": torch.zeros(4).bfloat16()}, "weight must be dense"),
        ({"entry": None}, "given together"),
        ({"logits": torch.zeros(2).bfloat16()}, "logits must be dense"),
    ],
)
def test_rejects_inputs_the_launch_cannot_index(change, match):
    rows = torch.zeros(2, 8).bfloat16()
    inputs = dict(
        x=rows, residual=rows, weight=rows[0], entry=rows, logits=rows[:, :1].clone()
    )
    inputs.update(change)
    with pytest.raises(ValueError, match=match):
        gated_blend_rmsnorm(**inputs, eps=EPS)
