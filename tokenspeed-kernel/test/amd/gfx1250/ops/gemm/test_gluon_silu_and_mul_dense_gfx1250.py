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

"""The gate/up GEMV whose split-K reduction applies SwiGLU, on gfx1250."""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required", allow_module_level=True)

from tokenspeed_kernel.ops.activation import silu_and_mul  # noqa: E402
from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    _select_mv_silu_and_mul,
    mm,
    mv_silu_and_mul,
    mv_silu_and_mul_supported,
)
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (  # noqa: E402
    gluon_wmma_dense_reduce_silu_and_mul_gfx1250,
    gluon_wmma_tdm_dense_silu_and_mul_gfx1250,
)


def _operands(m: int, n: int, k: int, seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m, k), device="cuda", generator=generator) * 2
    weight = torch.randn((n, k), device="cuda", generator=generator) / 32
    return x.to(torch.bfloat16), weight.to(torch.bfloat16)


# The TP8 DSpark drafter's gate/up projection at the rows it decodes, a
# shallower and a narrower split-K projection.
@pytest.mark.parametrize(
    "m,n,k",
    [
        (2, 3584, 7168),
        (8, 3584, 7168),
        (13, 3584, 7168),
        (16, 3584, 7168),
        (8, 2048, 4096),
        (8, 1536, 7168),
    ],
)
def test_silu_and_mul_gemv_matches_the_gemv_then_silu_and_mul(m, n, k):
    x, weight = _operands(m, n, k, 20261205 + m + n + k)
    selected = _select_mv_silu_and_mul(x, weight)
    assert selected is not None
    assert selected.name == "gluon_wmma_dense_silu_and_mul_gemv_gfx1250"
    expected = silu_and_mul(mm(x, weight))
    storage = torch.full((m, n // 2 + 32), float("nan"), device="cuda", dtype=x.dtype)
    actual = mv_silu_and_mul(x, weight, storage[:, : n // 2])
    assert torch.equal(actual, expected)
    assert torch.isnan(storage[:, n // 2 :]).all()


def test_silu_and_mul_gemv_replays_every_row_count_without_recompiling():
    n, k = 3584, 7168
    x, weight = _operands(16, n, k, 1250)
    out = torch.empty((16, n // 2), device="cuda", dtype=x.dtype)

    def run(m):
        gluon_wmma_tdm_dense_silu_and_mul_gfx1250(x[:m], weight, out[:m])

    run(2)
    with assert_no_triton_compile(gluon_wmma_dense_reduce_silu_and_mul_gfx1250):
        for m in range(2, 17):
            run(m)
            assert torch.equal(out[:m], silu_and_mul(mm(x[:m], weight)))

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(8)
    x.copy_(torch.randn_like(x))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out[:8], silu_and_mul(mm(x[:8], weight)))


def test_silu_and_mul_gemv_leaves_other_projections_to_two_launches():
    k = 7168
    weight = torch.empty((3584, k), dtype=torch.bfloat16, device="cuda")
    # A single row and more than one 16-row tile take other projections.
    for m in (1, 17):
        assert not mv_silu_and_mul_supported(
            torch.empty((m, k), dtype=torch.bfloat16, device="cuda"), weight
        )
    x = torch.empty((8, k), dtype=torch.bfloat16, device="cuda")
    assert mv_silu_and_mul_supported(x, weight)
    # An unsplit GEMV has no reduction to apply the activation.
    wide = torch.empty((7168, k), dtype=torch.bfloat16, device="cuda")
    assert not mv_silu_and_mul_supported(x, wide)
    # Strided rows are not the GEMV's operands.
    rows = torch.empty((8, 2 * k), dtype=torch.bfloat16, device="cuda")
    assert not mv_silu_and_mul_supported(rows[:, :k], weight)
