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

"""K3.1's decode-round projections called directly with the index-K write and
query pack give the bytes of the ops' own paths (mm, mv_rmsnorm) at row
counts the folded rounds take: width-8 rounds of 8 to 64 rows."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna5

if not is_cdna5():
    pytest.skip(
        "AMD CDNA5 is required for gfx1250 dense tests", allow_module_level=True
    )

from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    mm,
    mv_rmsnorm,
    mv_rmsnorm_supported,
)
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (  # noqa: E402
    IndexKeyWrite,
    IndexQueryPack,
    gluon_wmma_tdm_dense_gfx1250,
    gluon_wmma_tdm_rmsnorm_dense_gfx1250,
)

_ROWS = (8, 32, 64)
_SLOTS = 1 << 12


@pytest.mark.parametrize("rows", _ROWS)
def test_packed_projection_with_the_key_write_matches_mm(rows):
    torch.manual_seed(rows)
    hidden = torch.randn(rows, 7168, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(3808, 7168, device="cuda", dtype=torch.bfloat16) * 0.02
    want = mm(hidden, weight)
    got = gluon_wmma_tdm_dense_gfx1250(
        hidden,
        weight,
        split_k=None,
        index_key=IndexKeyWrite(
            column=2112,
            buf=torch.zeros(_SLOTS, 68, device="cuda", dtype=torch.uint8),
            norm_weight=torch.ones(128, device="cuda", dtype=torch.bfloat16),
            norm_bias=torch.zeros(128, device="cuda", dtype=torch.bfloat16),
            loc=torch.randperm(_SLOTS, device="cuda")[:rows].to(torch.int64),
            eps=1e-6,
            page_size=64,
        ),
    )
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize("rows", _ROWS)
def test_query_projection_with_the_query_pack_matches_the_op_path(rows):
    torch.manual_seed(100 + rows)
    q_a = torch.randn(rows, 1536, device="cuda", dtype=torch.bfloat16)
    kv_a = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16)
    q_weight = torch.rand(1536, device="cuda", dtype=torch.bfloat16) + 0.5
    kv_weight = torch.rand(512, device="cuda", dtype=torch.bfloat16) + 0.5
    weight = torch.randn(6400, 1536, device="cuda", dtype=torch.bfloat16) * 0.02
    pack = IndexQueryPack(
        2304,
        torch.empty(rows, 32, 64, device="cuda", dtype=torch.uint8),
        torch.empty(rows, 32, device="cuda", dtype=torch.int32),
    )
    if mv_rmsnorm_supported(q_a, q_weight, weight, kv_a, kv_weight):
        q_norm, kv = torch.empty_like(q_a), kv_a.clone()
        want = mv_rmsnorm(
            q_a,
            q_weight,
            weight,
            1e-6,
            q_a.new_empty((rows, 6400)),
            q_norm,
            kv,
            kv_weight,
        )
        q_norm_got, kv_got = torch.empty_like(q_a), kv_a.clone()
        got = gluon_wmma_tdm_rmsnorm_dense_gfx1250(
            q_a,
            q_weight,
            weight,
            q_a.new_empty((rows, 6400)),
            q_norm_got,
            1e-6,
            kv_got,
            kv_weight,
            index_query=pack,
        )
        assert torch.equal(q_norm_got.view(torch.int16), q_norm.view(torch.int16))
        assert torch.equal(kv_got.view(torch.int16), kv.view(torch.int16))
    else:
        q_norm = torch.randn(rows, 1536, device="cuda", dtype=torch.bfloat16)
        want = mm(q_norm, weight)
        got = gluon_wmma_tdm_dense_gfx1250(
            q_norm,
            weight,
            out=q_norm.new_empty((rows, 6400)),
            split_k=None,
            index_query=pack,
        )
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
