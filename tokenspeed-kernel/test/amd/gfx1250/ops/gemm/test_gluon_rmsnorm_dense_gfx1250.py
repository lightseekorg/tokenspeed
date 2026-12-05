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

"""The one-launch RMSNorm projection of K3.1's DSA query on gfx1250."""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required", allow_module_level=True)

from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    _select_mv_rmsnorm,
    mm,
    mv_rmsnorm,
    mv_rmsnorm_supported,
)
from tokenspeed_kernel.ops.layernorm.triton import (  # noqa: E402
    rmsnorm_fused_parallel,
)
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (  # noqa: E402
    _wmma_tdm_rmsnorm_dense_kernel,
    gluon_wmma_tdm_rmsnorm_dense_gfx1250,
)

_KV = 512
_WIDTH = 3648


def _operands(m: int, n: int, k: int, seed: int):
    """a-projection rows whose q and KV latents are strided views, scaled over
    decades, the norm weights and the stacked [q_b; wq_b] weight."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    scale = 10 ** (torch.rand((m, 1), device="cuda", generator=generator) * 4 - 2)
    rows = torch.randn((m, _WIDTH), device="cuda", generator=generator) * scale
    norm_weight = torch.rand(k, device="cuda", generator=generator) + 0.5
    kv_norm_weight = torch.rand(_KV, device="cuda", generator=generator) + 0.5
    weight = torch.randn((n, k), device="cuda", generator=generator) / 32
    return (
        rows.to(torch.bfloat16),
        norm_weight.to(torch.bfloat16),
        kv_norm_weight.to(torch.bfloat16),
        weight.to(torch.bfloat16),
    )


def _unfused(rows, norm_weight, kv_norm_weight, weight, k, with_kv):
    """``rmsnorm_fused_parallel`` then ``mm``: the product, the normalized
    rows and the a-projection rows with the KV latent normalized in place."""
    expected_rows = rows.clone()
    expected_norm = rows.new_empty((rows.shape[0], k))
    rmsnorm_fused_parallel(
        input1=expected_rows[:, :k],
        weight1=norm_weight,
        output1=expected_norm,
        input2=expected_rows[:, k : k + _KV],
        weight2=kv_norm_weight,
        output2=expected_rows[:, k : k + _KV],
        eps=1e-6,
    )
    if not with_kv:
        expected_rows = rows.clone()
    return mm(expected_norm, weight), expected_norm, expected_rows


# K3.1's TP8 DSA query projection at every decode width it serves, a ragged
# column tile, and a deeper K.
@pytest.mark.parametrize(
    "m,n,k,with_kv",
    [
        (2, 6400, 1536, True),
        (5, 6400, 1536, False),
        (8, 6400, 1536, True),
        (13, 6400, 1536, True),
        (16, 6400, 1536, False),
        (8, 6416, 1536, True),
        (8, 7168, 2048, True),
    ],
)
def test_rmsnorm_dense_matches_the_fused_norm_then_mm(m, n, k, with_kv):
    rows, norm_weight, kv_norm_weight, weight = _operands(m, n, k, 20261205 + m + n)
    expected, expected_norm, expected_rows = _unfused(
        rows, norm_weight, kv_norm_weight, weight, k, with_kv
    )
    x = rows[:, :k]
    kv = (rows[:, k : k + _KV], kv_norm_weight) if with_kv else (None, None)
    selected = _select_mv_rmsnorm(x, norm_weight, weight, *kv)
    assert selected is not None
    assert selected.name == "gluon_wmma_dense_rmsnorm_gemv_gfx1250"
    x_norm = torch.full_like(expected_norm, float("nan"))
    storage = torch.full((m, n + 32), float("nan"), device="cuda", dtype=rows.dtype)
    actual = storage[:, :n]
    mv_rmsnorm(x, norm_weight, weight, 1e-6, actual, x_norm, *kv)
    assert torch.equal(actual, expected)
    assert torch.equal(x_norm, expected_norm)
    assert torch.equal(rows, expected_rows)
    assert torch.isnan(storage[:, n:]).all()


def test_rmsnorm_dense_replays_every_row_count_without_recompiling():
    n, k = 6400, 1536
    rows, norm_weight, kv_norm_weight, weight = _operands(16, n, k, 1250)
    out = torch.empty((16, n), device="cuda", dtype=rows.dtype)
    x_norm = torch.empty((16, k), device="cuda", dtype=rows.dtype)

    def run(m, source):
        gluon_wmma_tdm_rmsnorm_dense_gfx1250(
            source[:m, :k],
            norm_weight,
            weight,
            out[:m],
            x_norm[:m],
            1e-6,
            source[:m, k : k + _KV],
            kv_norm_weight,
        )

    run(2, rows.clone())
    run(9, rows.clone())
    with assert_no_triton_compile(_wmma_tdm_rmsnorm_dense_kernel):
        for m in range(2, 17):
            source = rows.clone()
            run(m, source)
            expected, expected_norm, expected_rows = _unfused(
                rows[:m], norm_weight, kv_norm_weight, weight, k, True
            )
            assert torch.equal(out[:m], expected)
            assert torch.equal(x_norm[:m], expected_norm)
            assert torch.equal(source[:m], expected_rows)

    source = rows.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(8, source)
    rows.copy_(torch.randn_like(rows))
    source.copy_(rows)
    graph.replay()
    torch.cuda.synchronize()
    expected, _, expected_rows = _unfused(
        rows[:8], norm_weight, kv_norm_weight, weight, k, True
    )
    assert torch.equal(out[:8], expected)
    assert torch.equal(source[:8], expected_rows)


def test_rmsnorm_dense_leaves_other_rows_to_two_launches():
    n, k = 6400, 1536
    weight = torch.empty((n, k), dtype=torch.bfloat16, device="cuda")
    norm_weight = torch.empty(k, dtype=torch.bfloat16, device="cuda")
    # A single row and more than one 16-row tile take other projections.
    for m in (1, 17):
        x = torch.empty((m, k), dtype=torch.bfloat16, device="cuda")
        assert not mv_rmsnorm_supported(x, norm_weight, weight)
    # Rows the Triton norm would not load in 16-byte vectors.
    rows = torch.empty((8, k + 8), dtype=torch.bfloat16, device="cuda")
    assert mv_rmsnorm_supported(rows[:, :k], norm_weight, weight)
    assert not mv_rmsnorm_supported(rows[:, 1 : k + 1], norm_weight, weight)
    # A GEMV that splits K has no normalized twin.
    narrow = torch.empty((1536, 7168), dtype=torch.bfloat16, device="cuda")
    x = torch.empty((8, 7168), dtype=torch.bfloat16, device="cuda")
    wide_norm = torch.empty(7168, dtype=torch.bfloat16, device="cuda")
    assert not mv_rmsnorm_supported(x, wide_norm, narrow)
    # A weight one K tile deep leaves the kernel's TDM ring a single stage.
    shallow = torch.empty((n, 128), dtype=torch.bfloat16, device="cuda")
    x = torch.empty((4, 128), dtype=torch.bfloat16, device="cuda")
    shallow_norm = torch.empty(128, dtype=torch.bfloat16, device="cuda")
    assert not mv_rmsnorm_supported(x, shallow_norm, shallow)
