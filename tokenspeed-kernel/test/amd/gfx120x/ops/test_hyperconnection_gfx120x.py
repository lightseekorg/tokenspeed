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

"""RDNA4 Qwen4 hyper-connection mix."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.residual import torch_hyperconnection_mix
from utils import assert_warmup_covers, is_rdna4

if not is_rdna4():
    pytest.skip("AMD RDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.residual import (  # noqa: E402
    gated_residual_mix,
    pad_gated_residual_projection_weight,
    select_gated_residual_mix_kernel,
)
from tokenspeed_kernel_amd.ops.gfx120x import hyperconnection  # noqa: E402

KERNEL = "triton_hyperconnection_mix_gfx120x"
# Qwen4-35B-A3B.
HC_COUNT, HIDDEN_SIZE, LOWRANK = 4, 2048, 256
WIDE = HC_COUNT * HIDDEN_SIZE


def _inputs(rows, *, inject=True):
    generator = torch.Generator(device="cuda").manual_seed(rows)

    def randn(*shape, scale=1.0):
        values = torch.randn(*shape, device="cuda", generator=generator) * scale
        return values.to(torch.bfloat16)

    projection_rows = LOWRANK + (HC_COUNT if inject else 0)
    projection = pad_gated_residual_projection_weight(
        randn(projection_rows, WIDE, scale=0.01), projection_rows=projection_rows
    )
    # Padding rows never contribute.
    projection[projection_rows:] = float("nan")
    up = randn(WIDE, LOWRANK, scale=0.05)
    return randn(rows, WIDE), projection, up, projection_rows


def _mix(inputs, override=None, projection_scale=1.0):
    normalized, projection, up, projection_rows = inputs
    return gated_residual_mix(
        normalized,
        projection,
        up,
        HC_COUNT,
        HIDDEN_SIZE,
        LOWRANK,
        projection_rows=projection_rows,
        weights_independent=True,
        projection_scale=projection_scale,
        override=override,
    )


@pytest.mark.parametrize(
    "inject,projection_scale", [(True, 1.0), (True, 0.25), (False, 0.25)]
)
@pytest.mark.parametrize("rows", [1, 3, 32, 33, 300, 2049])
def test_mix_matches_gemm_path(rows, inject, projection_scale):
    inputs = _inputs(rows, inject=inject)
    mixed, logits = _mix(inputs, KERNEL, projection_scale)
    expected, expected_logits = _mix(
        inputs, "triton_hyperconnection_mix", projection_scale
    )
    exact, exact_logits = torch_hyperconnection_mix(
        *inputs[:3],
        HC_COUNT,
        HIDDEN_SIZE,
        LOWRANK,
        inputs[3],
        projection_scale,
        True,
    )
    # Both paths round each projection to BF16 and differ only in the order of
    # their FP32 sums.
    torch.testing.assert_close(mixed, expected, rtol=8e-3, atol=4e-3)
    torch.testing.assert_close(mixed.double(), exact, rtol=2e-2, atol=2e-2)
    if inject:
        torch.testing.assert_close(logits, expected_logits, rtol=8e-3, atol=1e-3)
        torch.testing.assert_close(logits.double(), exact_logits, rtol=8e-3, atol=1e-3)
    else:
        assert logits is None


@pytest.mark.parametrize("rows", [1, 4096])
def test_mix_selects_the_rdna4_kernel(rows):
    normalized, projection, up, _ = _inputs(rows)
    kernel, _ = select_gated_residual_mix_kernel(
        normalized,
        projection,
        up,
        HC_COUNT,
        HIDDEN_SIZE,
        LOWRANK,
        weights_independent=False,
        override=None,
        solution=None,
    )
    assert kernel.name == KERNEL


@pytest.mark.parametrize(
    "hidden_size,lowrank,dtype,contiguous",
    [
        (HIDDEN_SIZE, LOWRANK, torch.float16, True),
        (HIDDEN_SIZE, LOWRANK, torch.bfloat16, False),
        (240, LOWRANK, torch.bfloat16, True),
        (HIDDEN_SIZE, 192, torch.bfloat16, True),
    ],
)
def test_override_rejects_unsupported_inputs(hidden_size, lowrank, dtype, contiguous):
    # An override skips the dtype and shape limits of the registration.
    wide = HC_COUNT * hidden_size
    normalized = torch.zeros(2, wide if contiguous else 2 * wide, device="cuda")
    with pytest.raises(ValueError, match="gfx120x hyper-connection mix"):
        gated_residual_mix(
            normalized.to(dtype)[:, :wide],
            torch.zeros(lowrank, wide, device="cuda", dtype=dtype),
            torch.zeros(wide, lowrank, device="cuda", dtype=dtype),
            HC_COUNT,
            hidden_size,
            lowrank,
            projection_rows=lowrank,
            weights_independent=True,
            override=KERNEL,
        )


def test_mix_rows_do_not_depend_on_the_batch():
    normalized, *weights = _inputs(40)
    batch = _mix((normalized, *weights))
    alone = _mix((normalized[30:35], *weights))
    for actual, expected in zip(alone, batch):
        assert torch.equal(actual, expected[30:35])


def test_mix_offsets_past_int32():
    # The last rows start past 2**31 normalized elements; only they are
    # initialized and checked.
    tail, *weights = _inputs(40)
    rows = (1 << 31) // WIDE + len(tail)
    normalized = torch.empty((rows, WIDE), device="cuda", dtype=torch.bfloat16)
    normalized[-len(tail) :] = tail
    for actual, expected in zip(_mix((normalized, *weights)), _mix((tail, *weights))):
        assert torch.equal(actual[-len(tail) :], expected)


def test_mix_row_counts_share_one_compile():
    assert_warmup_covers(
        (
            hyperconnection.triton_hyperconnection_mix_gfx120x,
            hyperconnection.triton_hyperconnection_mix_reduce_gfx120x,
            hyperconnection.triton_hyperconnection_mix_up_gfx120x,
        ),
        warm=lambda: _mix(_inputs(1)),
        run=lambda rows: _mix(_inputs(rows)),
        sweep=(2, 16, 31, 64, 257),
    )
