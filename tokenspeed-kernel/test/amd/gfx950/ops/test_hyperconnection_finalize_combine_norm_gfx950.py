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

"""MoE finalize fused into the Qwen4 hyper-connection combine-norm on gfx950."""

import pytest
import torch
from utils import assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.activation.deferred_moe import (  # noqa: E402
    DeferredMoEOutput,
)
from tokenspeed_kernel.ops.activation.triton import (  # noqa: E402
    moe_finalize_gate_add,
)
from tokenspeed_kernel.ops.layernorm import gated_residual_combine_norm  # noqa: E402
from tokenspeed_kernel.ops.residual import (  # noqa: E402
    gated_residual_finalize_combine_norm,
)
from tokenspeed_kernel.ops.residual.triton import (  # noqa: E402
    _hyperconnection_finalize_combine_norm_kernel,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel.profiling import ShapeCapture  # noqa: E402

HC_COUNT = 4
TOP_K = 8
EPS = 1e-6
# Decode verify and draft batches, the group-count buckets' edges, and prefill.
ROWS = [1, 8, 32, 255, 256, 257, 2048, 4096]


def _inputs(
    rows, hidden, *, row_map, shared_norm_weight, seed, weights_dtype=torch.float32
):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*dims, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*dims, device="cuda", generator=generator) * scale).to(
            dtype
        )

    routes = rows * TOP_K
    if row_map:
        # A permuted row per route, some routes not local (-1), and a padded
        # row stride as the TRT-LLM kernels return.
        perm = torch.randperm(routes, device="cuda", generator=generator)
        route_rows = perm.to(torch.int32)
        route_rows[::7] = -1
        route_outputs = randn(routes, hidden + 64)
    else:
        route_rows = None
        route_outputs = randn(routes, hidden)
    weights = torch.softmax(
        torch.randn(rows, TOP_K, device="cuda", generator=generator), dim=-1
    ).to(weights_dtype)
    norm_width = hidden if shared_norm_weight else HC_COUNT * hidden
    return (
        route_outputs,
        route_rows,
        weights,
        randn(rows, hidden),
        randn(hidden, scale=0.02),
        randn(rows, hidden),
        randn(rows, HC_COUNT * hidden),
        randn(rows, HC_COUNT),
        randn(norm_width, scale=0.1),
    )


def _split(args):
    """The deferred MoE output and the residual operands of ``_inputs``."""
    return DeferredMoEOutput(*args[:6]), *args[6:]


def _unfused(args, hidden):
    moe_output, residual, inject, norm_weight = _split(args)
    block = moe_finalize_gate_add(moe_output)
    return gated_residual_combine_norm(
        block,
        residual,
        inject,
        norm_weight,
        HC_COUNT,
        hidden,
        EPS,
        preload_residual=True,
    )


def _fused(args, hidden):
    return gated_residual_finalize_combine_norm(*_split(args), HC_COUNT, hidden, EPS)


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("row_map", [False, True], ids=["token-order", "row-map"])
def test_matches_separate_launches_bitwise(rows, row_map):
    hidden = 2048
    args = _inputs(
        rows, hidden, row_map=row_map, shared_norm_weight=False, seed=rows + row_map
    )
    combined, normalized = _fused(args, hidden)
    ref_combined, ref_normalized = _unfused(args, hidden)
    assert torch.equal(combined, ref_combined)
    assert torch.equal(normalized, ref_normalized)


@pytest.mark.parametrize(
    "hidden,weights_dtype",
    [(256, torch.float32), (1536, torch.bfloat16), (2048, torch.float32)],
)
def test_shared_norm_weight_and_hidden_sizes_bitwise(hidden, weights_dtype):
    args = _inputs(
        40,
        hidden,
        row_map=False,
        shared_norm_weight=True,
        seed=hidden,
        weights_dtype=weights_dtype,
    )
    for fused, ref in zip(_fused(args, hidden), _unfused(args, hidden), strict=True):
        assert torch.equal(fused, ref)


@pytest.mark.parametrize("hidden", [2048, 2560], ids=["one-launch", "two-launch"])
@pytest.mark.parametrize("size", ["half", "double"])
def test_refuses_a_norm_weight_of_another_size(hidden, size):
    """Neither path takes a weight that is not per-branch or shared: the
    one-launch kernel would read it as shared, past its end when shorter."""
    args = list(_inputs(8, hidden, row_map=False, shared_norm_weight=True, seed=5))
    weight = args[-1]
    args[-1] = weight[: hidden // 2] if size == "half" else weight.repeat(2)
    with pytest.raises(ValueError, match="norm_weight must have shape"):
        _fused(args, hidden)


@pytest.mark.parametrize("hidden", [2048, 2560], ids=["one-launch", "two-launch"])
@pytest.mark.parametrize("operand", [0, 3], ids=["route_outputs", "moe_input"])
def test_refuses_fp32_activations(hidden, operand):
    """Both paths refuse FP32 activations. The one-launch kernel would gate
    the shared output with different numerics."""
    args = list(_inputs(8, hidden, row_map=False, shared_norm_weight=False, seed=6))
    args[operand] = args[operand].float()
    with pytest.raises(ValueError, match="expects bf16 activations"):
        _fused(args, hidden)


@pytest.mark.parametrize("hidden", [2048, 2560], ids=["one-launch", "two-launch"])
@pytest.mark.parametrize("size", ["half", "double"])
def test_refuses_a_shared_gate_weight_of_another_size(hidden, size):
    """Both paths refuse a gate weight that is not ``[hidden]``. The one-launch
    kernel would read a short one past its end."""
    args = list(_inputs(8, hidden, row_map=False, shared_norm_weight=False, seed=7))
    gate_weight = args[4]
    args[4] = gate_weight[: hidden // 2] if size == "half" else gate_weight.repeat(2)
    with pytest.raises(ValueError, match="shared_gate_weight must have shape"):
        _fused(args, hidden)


def _selected(rows, hidden):
    args = _inputs(rows, hidden, row_map=False, shared_norm_weight=False, seed=3)
    capture = ShapeCapture.get()
    previous = capture.enabled
    capture.enabled = True
    capture.clear()
    try:
        _fused(args, hidden)
        return [record.kernel_name for record in capture._records]
    finally:
        capture.enabled = previous
        capture.clear()


def test_selects_one_launch_up_to_2048_columns():
    for rows in (1, 256, 4096):
        assert _selected(rows, 2048) == ["triton_hyperconnection_finalize_combine_norm"]
    # Wider rows reduce with more warps in the finalize than in the norm, so
    # no single launch reproduces both: the two kernels run, still bitwise.
    assert _selected(8, 2560) == []
    args = _inputs(8, 2560, row_map=False, shared_norm_weight=False, seed=4)
    for fused, ref in zip(_fused(args, 2560), _unfused(args, 2560), strict=True):
        assert torch.equal(fused, ref)


def test_warmup_covers_every_row_count():
    hidden = 2048
    inputs = {
        rows: _inputs(rows, hidden, row_map=False, shared_norm_weight=False, seed=9)
        for rows in (1, 7, 64, 200, 256, 300, 1500, 2048, 3000)
    }

    def warm():
        with kernel_warmup(enabled=True):
            _fused(inputs[1], hidden)

    assert_warmup_covers(
        (_hyperconnection_finalize_combine_norm_kernel,),
        warm,
        lambda rows: _fused(inputs[rows], hidden),
        inputs,
    )


def test_row_offsets_past_int32():
    # The last rows' stream offsets (row * 4 * 2048 elements) exceed 2**31.
    # Only those rows get data; the others' outputs are not checked.
    hidden = 2048
    rows = (1 << 31) // (HC_COUNT * hidden) + 8
    tail = slice(rows - 8, rows)
    small = _inputs(8, hidden, row_map=False, shared_norm_weight=False, seed=11)
    big = []
    for value, per_row in zip(small, (TOP_K, 0, 1, 1, 0, 1, 1, 1, 0), strict=True):
        if not per_row:
            big.append(value)
            continue
        full = torch.zeros(
            (rows * per_row, *value.shape[1:]), dtype=value.dtype, device="cuda"
        )
        full[(rows - 8) * per_row :] = value
        big.append(full)
    combined, normalized = _fused(big, hidden)
    ref_combined, ref_normalized = _unfused(small, hidden)
    assert torch.equal(combined[tail], ref_combined)
    assert torch.equal(normalized[tail], ref_normalized)
