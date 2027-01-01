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

"""CuTe DSL BF16 RMSNorm, plain and with the fused residual add.

The reference is ``torch_rmsnorm``, the repository's Torch reference of
``rmsnorm``: the statements in FP32, rounded once to BF16. With a residual it
normalizes the FP32 sum ``x + residual`` and stores that sum rounded to BF16 as
the new residual. The stored sum has one correct value, so it is compared bit
for bit. A norm may sum a row's squares in another order than Torch, so it may
differ by one BF16 step on the rare value next to a rounding boundary;
normalizing the rounded sum instead would move far more values than that
allowance.
"""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_cute_compile, is_nvidia

if not is_nvidia():
    pytest.skip("requires an NVIDIA GPU", allow_module_level=True)
pytest.importorskip("cutlass")
from tokenspeed_kernel.platform import ArchVersion, current_platform, pdl_enabled

if current_platform().arch_version not in (ArchVersion(10, 0), ArchVersion(10, 3)):
    pytest.skip("requires SM100 or SM103", allow_module_level=True)
from tokenspeed_kernel.numerics.torch.layernorm import torch_rmsnorm
from tokenspeed_kernel.ops.layernorm import _cute_dsl_rmsnorm_routes
from tokenspeed_kernel.ops.layernorm.cute_dsl import fused_add_rmsnorm, rmsnorm

EPS = 1e-6
# The narrowest and the widest supported rows, and a width that is not a power
# of two.
WIDTHS = [128, 3584, 8192]
# Enough rows that the narrowest width has thousands of values to compare.
ROWS = 67

# x + residual pairs whose FP32 sum lies halfway between two BF16 values, so
# it rounds to the even one, and a pair that cancels to +0.
TIE_X = [1.0, 1.0 + 2.0**-7, -1.0, -1.0 - 2.0**-7, 1.0]
TIE_RESIDUAL = [2.0**-8, 2.0**-8, -(2.0**-8), -(2.0**-8), -1.0]
TIE_SUM = [1.0, 1.0 + 2.0**-6, -1.0, -1.0 - 2.0**-6, 0.0]


def _inputs(rows, hidden, seed):
    """BF16 ``x`` and ``residual`` rows and a ``[hidden]`` weight."""
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=generator)

    x, residual = randn(rows, hidden), randn(rows, hidden)
    for values in (x, residual):
        # A mean square near eps, a large one, and a row of zeros.
        values[0:1] *= 1e-3
        values[1:2] *= 1e3
        values[2:3] = 0
    weight = 1 + 0.1 * randn(hidden)
    return x.bfloat16(), residual.bfloat16(), weight.bfloat16()


def _assert_norm(got, want):
    """At most one BF16 step from the reference, on at most 0.1% of the values."""
    assert got.dtype == torch.bfloat16 and got.shape == want.shape
    torch.testing.assert_close(got.float(), want.float(), rtol=2.0**-7, atol=0)
    assert (got != want).sum().item() <= want.numel() // 1000


def _assert_same_bits(got, want):
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize("hidden", WIDTHS)
def test_rmsnorm_fresh_supplied_and_in_place_outputs(hidden):
    x, _, weight = _inputs(ROWS, hidden, seed=hidden)
    source = x.clone()

    fresh = rmsnorm(x, weight, EPS)
    _assert_norm(fresh, torch_rmsnorm(source, weight, EPS))
    _assert_same_bits(x, source)

    out = torch.full_like(x, 7.0)
    assert rmsnorm(x, weight, EPS, out=out) is out
    _assert_same_bits(out, fresh)

    assert rmsnorm(x, weight, EPS, out=x) is x
    _assert_same_bits(x, fresh)


@pytest.mark.parametrize("hidden", WIDTHS)
def test_fused_add_rmsnorm_normalizes_fp32_sum_and_stores_rounded_sum(hidden):
    x, residual, weight = _inputs(ROWS, hidden, seed=hidden + 1)
    ties = len(TIE_SUM)
    x[-1, :ties] = torch.tensor(TIE_X, device="cuda")
    residual[-1, :ties] = torch.tensor(TIE_RESIDUAL, device="cuda")
    want, want_residual = torch_rmsnorm(x, weight, EPS, residual)

    assert fused_add_rmsnorm(x, residual, weight, EPS) is None

    _assert_same_bits(residual, want_residual)
    assert residual[-1, :ties].tolist() == TIE_SUM
    _assert_norm(x, want)


def test_opt_in_routes_supported_rows_and_forwards_unsupported_widths():
    """A fallback must not mask a missed launch on a supported width."""
    calls = []

    def fallback(x, weight, eps, *, out):
        calls.append(x.shape[1])
        return out

    routed, _ = _cute_dsl_rmsnorm_routes(fallback, pytest.fail)
    x, _, weight = _inputs(3, 2048, seed=3)
    out = torch.empty_like(x)
    assert routed(x, weight, EPS, out=out) is out
    _assert_norm(out, torch_rmsnorm(x, weight, EPS))
    assert not calls

    x, _, weight = _inputs(3, 96, seed=4)
    out = torch.empty_like(x)
    assert routed(x, weight, EPS, out=out) is out
    assert calls == [96]


def test_weight_inside_a_written_tensor_is_rejected():
    """Rows run concurrently, so a weight that is a row of a tensor the call
    writes would be overwritten while other rows still read it."""
    x, residual, _ = _inputs(ROWS, 128, seed=5)
    source, source_residual = x.clone(), residual.clone()

    # Plain: the weight lies in a separate output, then in the in-place output.
    with pytest.raises(ValueError):
        rmsnorm(x, residual[0], EPS, out=residual)
    with pytest.raises(ValueError):
        rmsnorm(x, x[0], EPS, out=x)
    # Fused: both x and residual are written.
    with pytest.raises(ValueError):
        fused_add_rmsnorm(x, residual, x[0], EPS)
    with pytest.raises(ValueError):
        fused_add_rmsnorm(x, residual, residual[0], EPS)

    # A rejected call writes nothing.
    _assert_same_bits(x, source)
    _assert_same_bits(residual, source_residual)


def test_row_counts_reuse_compiled_kernels():
    hidden = 3584

    def run(rows):
        x, residual, weight = _inputs(rows, hidden, seed=rows)
        _assert_norm(rmsnorm(x, weight, EPS), torch_rmsnorm(x, weight, EPS))
        want, want_residual = torch_rmsnorm(x, weight, EPS, residual)
        assert fused_add_rmsnorm(x, residual, weight, EPS) is None
        _assert_same_bits(residual, want_residual)
        _assert_norm(x, want)

    for rows in (1, 9):
        run(rows)
    with assert_no_cute_compile():
        for rows in (0, 2, 33, 64, 513, 4097):
            run(rows)
    torch.cuda.synchronize()


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_graph_replays_refreshed_inputs(enable_pdl, request):
    previous = pdl_enabled()
    request.addfinalizer(lambda: pdl_enabled(previous))
    pdl_enabled(enable_pdl)
    rows, hidden = 33, 3584
    x, residual, weight = _inputs(rows, hidden, seed=11)
    out = torch.empty_like(x)

    def launch():
        fused_add_rmsnorm(x, residual, weight, EPS)
        # Reads the sum the fused launch stored just before it.
        rmsnorm(residual, weight, EPS, out=out)

    # Compile both kernels for this PDL setting before the capture.
    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for seed in (12, 13):
        for buffer, values in zip(
            (x, residual, weight), _inputs(rows, hidden, seed), strict=True
        ):
            buffer.copy_(values)
        want, want_residual = torch_rmsnorm(x, weight, EPS, residual)
        graph.replay()
        torch.cuda.synchronize()
        _assert_same_bits(residual, want_residual)
        _assert_norm(x, want)
        _assert_norm(out, torch_rmsnorm(residual, weight, EPS))
