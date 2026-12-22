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
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required", allow_module_level=True)

from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    _select_mv_rmsnorm,
    mm,
    mv_rmsnorm,
)
from tokenspeed_kernel.ops.layernorm.triton import (  # noqa: E402
    rmsnorm_fused_parallel,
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


# K3.1's TP8 DSA query projection at decode widths it serves and a ragged
# column tile.
@pytest.mark.parametrize(
    "m,n,k,with_kv",
    [
        (5, 6400, 1536, False),
        (7, 6400, 1536, True),
        (8, 6400, 1536, False),
        (8, 6400, 1536, True),
        (9, 6400, 1536, True),
        (16, 6400, 1536, False),
        (8, 6416, 1536, True),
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
