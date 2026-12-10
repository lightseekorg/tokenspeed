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

"""Kimi K3.1's index-key write and index-query pack inside its projections.

At c1, c4 and c8's decode rows (8, 16 and 64) the DSA packed projection's
split-K reduction writes the MXFP4 index keys (IndexKeyWrite) and q_b's
epilogue packs the MXFP4 index queries (IndexQueryPack). Each must store the
projection as before and write the bytes the fused launch
(_index_k_write_pack_query_mla_kernel, through
index_k_layernorm_scatter_and_pack_query) writes from that projection: the
plane's written, masked, page-boundary and last-page slots and the query
codes and scales, with zero-variance and overflowing keys, all-zero,
extreme-exponent, largest-finite and infinite query groups, and NaN and inf
rows.
"""

import pytest
import torch
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required", allow_module_level=True)

from tokenspeed_kernel.ops.attention.dsv41.triton import (  # isort: skip
    index_k_layernorm_scatter_and_pack_query,
)
from tokenspeed_kernel.ops.embedding import FusedMLASetKVBufferArg  # isort: skip
from tokenspeed_kernel.ops.embedding.triton import (  # isort: skip
    mla_rope_set_kv_buffer_args,
)
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (  # isort: skip
    IndexKeyWrite,
    IndexQueryPack,
    gluon_wmma_tdm_dense_gfx1250,
    gluon_wmma_tdm_rmsnorm_dense_gfx1250,
)

# K3.1 at TP8: the DSA packed projection is q_a 1536 | kv_a 576 | index key
# 128 | index weights 32 | gate 1536, and q_b is 12 MLA heads of 192 | 32
# index heads of 128.
_HIDDEN, _PACKED, _KEY = 7168, 3808, 2112
_Q_LORA, _Q_B, _QUERY, _HEADS = 1536, 6400, 2304, 32
_PAGE, _SLOTS, _EPS = 64, 512, 1e-6
_EDGE_SLOTS = (0, _PAGE - 1, _PAGE, _SLOTS - 1)


def _bits(tensor):
    return tensor.contiguous().view(-1).view(torch.uint8)


def _slots(rows, generator):
    """Distinct slots, the first four on page edges and the last page's end."""
    others = torch.tensor([s for s in range(_SLOTS) if s not in _EDGE_SLOTS])
    picked = others[torch.randperm(others.numel(), generator=generator)[: rows - 4]]
    return torch.cat([torch.tensor(_EDGE_SLOTS), picked]).cuda()


def _fused(plane, key, query, loc, write_mask, norm):
    """The fused launch's codes and scales (``plane`` written in place),
    beside a NoPE MLA write of the same rows as a decode round makes it."""
    rows = key.shape[0]
    g = torch.Generator(device="cuda").manual_seed(3)
    latent = torch.randn(rows, 1, 576, device="cuda", generator=g).bfloat16()
    kv = torch.zeros(_SLOTS // _PAGE, _PAGE, 576, device="cuda", dtype=torch.uint8)
    launch = mla_rope_set_kv_buffer_args(
        positions=loc,
        q_rope=torch.randn(rows, 12, 64, device="cuda", generator=g).bfloat16(),
        k_rope=latent[..., 512:],
        cos_sin_cache=None,
        is_neox=False,
        fused_mla_set_kv_buffer_arg=FusedMLASetKVBufferArg(
            k_nope=latent[..., :512],
            kv_buffer=kv.view(torch.float8_e4m3fn),
            cache_loc=loc,
            q_nope=torch.randn(rows, 12, 512, device="cuda", generator=g).bfloat16(),
            sanitize=True,
            write_mask=write_mask,
        ),
        q_rope_out=torch.empty(rows, 12, 576, device="cuda", dtype=torch.float8_e4m3fn),
    )
    return index_k_layernorm_scatter_and_pack_query(
        plane,
        key,
        *norm,
        loc,
        query,
        eps=_EPS,
        page_size=_PAGE,
        write_mask=write_mask,
        mla_rope=launch,
    )


@pytest.mark.parametrize("keys", ["random", "constant"])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("rows", [8, 16, 64])
def test_index_key_reduce_writes_the_fused_plane(rows, masked, keys):
    g = torch.Generator(device="cuda").manual_seed(rows)
    cpu = torch.Generator().manual_seed(rows)
    a = torch.randn(rows, _HIDDEN, device="cuda", generator=g) * 0.05
    a[1] = 0  # an all-zero key
    a[2] *= 2.0**64  # its variance overflows FP32
    a[3] *= 2.0**-100  # its squares underflow
    a[4, 5] = float("inf")
    a[5, 7] = float("nan")
    a = a.bfloat16()
    b = torch.randn(_PACKED, _HIDDEN, device="cuda", generator=g) * 0.05
    if keys == "constant":
        # Every key's 128 columns are equal: zero variance on every row.
        b[_KEY : _KEY + 128] = b[_KEY]
    b = b.bfloat16()
    norm = torch.randn(2, 128, device="cuda", generator=g).bfloat16().unbind()
    loc = _slots(rows, cpu)
    write_mask = None
    if masked:
        # The special rows and edge slots write; row 6 does not.
        write_mask = torch.rand(rows, generator=cpu) < 0.6
        write_mask[:7] = torch.tensor([True] * 6 + [False])
        write_mask = write_mask.cuda()
    plane = torch.randint(
        0, 256, (_SLOTS, 68), device="cuda", generator=g, dtype=torch.uint8
    )
    query = torch.randn(rows, _HEADS, 128, device="cuda", generator=g).bfloat16()

    expected = gluon_wmma_tdm_dense_gfx1250(a, b, split_k=None)
    key = expected[:, _KEY : _KEY + 128]
    assert not torch.isfinite(key[4]).all() and not torch.isfinite(key[5]).all()
    if keys == "random":
        assert torch.isinf(key[2].float().pow(2).sum())
    want = plane.clone()
    _fused(want, key, query, loc, write_mask, norm)
    got = plane.clone()
    out = gluon_wmma_tdm_dense_gfx1250(
        a,
        b,
        split_k=None,
        index_key=IndexKeyWrite(_KEY, got, *norm, loc, _EPS, _PAGE, write_mask),
    )
    torch.cuda.synchronize()
    assert torch.equal(_bits(out), _bits(expected))
    assert torch.equal(got, want)
    assert not torch.equal(got, plane)


@pytest.mark.parametrize("rows", [8, 16, 64])
def test_index_query_epilogue_packs_the_fused_codes(rows):
    g = torch.Generator(device="cuda").manual_seed(100 + rows)
    x = torch.randn(rows, _Q_LORA, device="cuda", generator=g)
    x[3, 11] = float("inf")
    x[5, 2] = float("nan")
    # Row 6 projects (and normalizes, with unit norm weights) to ones.
    x[6] = 1
    x = x.bfloat16()
    weight = torch.randn(_Q_B, _Q_LORA, device="cuda", generator=g) * 0.05
    # Index head 0's second group is zero, head 1's third tiny and head 2's
    # first huge; head 31 ends the projection. On row 6 head 3's first group
    # peaks at 3e38, the largest finite UE8M0 exponent (253), and its second
    # group is infinite (two BF16 maxima overflow the sum).
    weight[_QUERY + 32 : _QUERY + 64] = 0
    weight[_QUERY + 192 : _QUERY + 224] *= 2.0**-100
    weight[_QUERY + 256 : _QUERY + 288] *= 2.0**100
    weight[_QUERY + 384] = 0
    weight[_QUERY + 384, 0] = 3.0e38
    weight[_QUERY + 416] = 0
    weight[_QUERY + 416, :2] = torch.finfo(torch.bfloat16).max
    weight = weight.bfloat16()
    codes = torch.empty(rows, _HEADS, 64, device="cuda", dtype=torch.uint8)
    scales = torch.empty(rows, _HEADS, device="cuda", dtype=torch.int32)
    pack = IndexQueryPack(_QUERY, codes, scales)
    if rows <= 16:
        norm_weight = torch.randn(_Q_LORA, device="cuda", generator=g).bfloat16()
        norm_weight[:2] = 1
        kv = torch.randn(rows, 512, device="cuda", generator=g).bfloat16()
        kv_weight = torch.randn(512, device="cuda", generator=g).bfloat16()
        outputs = []
        for extra in ({}, {"index_query": pack}):
            out = torch.empty(rows, _Q_B, device="cuda", dtype=torch.bfloat16)
            x_norm, normed_kv = torch.empty_like(x), kv.clone()
            gluon_wmma_tdm_rmsnorm_dense_gfx1250(
                x, norm_weight, weight, out, x_norm, _EPS, normed_kv, kv_weight, **extra
            )
            outputs.append((out, x_norm, normed_kv))
        for got, want in zip(outputs[1], outputs[0]):
            assert torch.equal(_bits(got), _bits(want))
        expected = outputs[0][0]
    else:
        expected = gluon_wmma_tdm_dense_gfx1250(x, weight, split_k=None)
        out = gluon_wmma_tdm_dense_gfx1250(x, weight, split_k=None, index_query=pack)
        assert torch.equal(_bits(out), _bits(expected))
    query = expected[:, _QUERY:].view(rows, _HEADS, 128)
    values = query.float()
    assert not torch.isfinite(values[[3, 5]]).any()
    finite_rows = [r for r in range(rows) if r not in (3, 5)]
    assert (values[finite_rows, 0, 32:64] == 0).all()
    assert 6 * 2.0**125 < values[6, 3, :32].abs().max() < float("inf")
    assert torch.isinf(values[6, 3, 32:64]).any()
    plane = torch.zeros(_SLOTS, 68, device="cuda", dtype=torch.uint8)
    key = torch.randn(rows, 128, device="cuda", generator=g).bfloat16()
    norm = torch.randn(2, 128, device="cuda", generator=g).bfloat16().unbind()
    want_codes, want_scales = _fused(
        plane, key, query, _slots(rows, torch.Generator().manual_seed(rows)), None, norm
    )
    torch.cuda.synchronize()
    assert torch.equal(codes, want_codes)
    assert torch.equal(scales, want_scales)


def test_index_folds_need_their_product_form():
    a = torch.zeros(64, _Q_LORA, device="cuda", dtype=torch.bfloat16)
    q_b = torch.zeros(_Q_B, _Q_LORA, device="cuda", dtype=torch.bfloat16)
    key = IndexKeyWrite(
        0,
        torch.zeros(_SLOTS, 68, device="cuda", dtype=torch.uint8),
        *torch.ones(2, 128, device="cuda", dtype=torch.bfloat16).unbind(),
        torch.arange(64, device="cuda"),
        _EPS,
        _PAGE,
    )
    with pytest.raises(ValueError, match="split-K reduction"):
        gluon_wmma_tdm_dense_gfx1250(a, q_b, split_k=None, index_key=key)
    pack = IndexQueryPack(
        _KEY,
        torch.empty(8, 1, 64, device="cuda", dtype=torch.uint8),
        torch.empty(8, 1, device="cuda", dtype=torch.int32),
    )
    packed = torch.zeros(_PACKED, _HIDDEN, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="unsplit product"):
        gluon_wmma_tdm_dense_gfx1250(
            torch.zeros(8, _HIDDEN, device="cuda", dtype=torch.bfloat16),
            packed,
            split_k=None,
            index_query=pack,
        )
