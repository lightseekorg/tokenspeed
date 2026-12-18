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

"""Dense decode split-K and TDM tail regression coverage."""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
    _DENSE_ROLLED_K_WEIGHTS,
    _K31_C48_TILES,
    _WARP_BASES_8,
    _cached_largem_row_plan,
    _dense_m16_launch,
    _dense_m16_tiles,
    _dense_m64_tiles,
    _dense_mid_m_tiles,
    _dense_num_buffers,
    _launch_wmma_tdm_dense_tiles,
    _wmma_tdm_dense_kernel,
    gluon_wmma_tdm_add3_gfx1250,
    gluon_wmma_tdm_dense_gfx1250,
    gluon_wmma_tdm_kda_qkvfab_gfx1250,
    use_gluon_wmma_dense_decode_gfx1250,
    use_gluon_wmma_dense_gfx1250,
)


# 16- and 64-row tiles store the strided output both directly and through the
# split-K reduction. Every split appears; 8 leaves four K tiles per split, which
# also caps the TDM ring at four. Selection (None) picks 1 for 16 x 7168 and,
# on 64 x 64 tiles, 8 for 64 x 128. Mid-M splits run through the XCD remap on
# a tile count that leaves some XCDs one tile more (660 tiles).
@pytest.mark.parametrize(
    "m,n,split_k",
    [
        pytest.param(m, n, split_k, id=f"{m}-{n}-{split_k}")
        for m, n, split_k in (
            (1, 80, 1),
            (1, 80, 8),
            (16, 7168, None),
            (16, 7168, 2),
            (17, 128, 1),
            (17, 128, 4),
            (64, 128, 2),
            (64, 128, None),
            (288, 2112, 4),
        )
    ],
)
def test_dense_split_k_strided_output_and_replay(split_k, m, n):
    torch.manual_seed(1250)
    k = 8192
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    storage = torch.full((m, n + 16), float("nan"), device="cuda", dtype=a.dtype)
    out = storage[:, :n]
    result = gluon_wmma_tdm_dense_gfx1250(a, b, out=out, split_k=split_k)
    assert result.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out, a @ b.T, atol=1e-2, rtol=1e-2)
    assert torch.isnan(storage[:, n:]).all()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gluon_wmma_tdm_dense_gfx1250(a, b, out=out, split_k=split_k)
    a.copy_(torch.randn_like(a) / k**0.5)
    graph.replay()
    torch.testing.assert_close(out, a @ b.T, atol=1e-2, rtol=1e-2)
    assert torch.isnan(storage[:, n:]).all()


def test_dense_split_k_reduction_multiple_tiles():
    """Cover three reducer tiles, including a masked 16-column tail."""
    torch.manual_seed(1250)
    m, n, k = 2, 1040, 1024
    a_cpu = torch.randn(m, k, dtype=torch.bfloat16) / k**0.5
    b_cpu = torch.randn(n, k, dtype=torch.bfloat16)
    a, b = a_cpu.to("cuda"), b_cpu.to("cuda")
    storage = torch.full((m, n + 16), float("nan"), dtype=a.dtype).to("cuda")
    out = storage[:, :n]
    actual = gluon_wmma_tdm_dense_gfx1250(a, b, out=out, split_k=2)
    assert actual.data_ptr() == out.data_ptr()
    expected = (a_cpu.float() @ b_cpu.float().T).to(torch.bfloat16)
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-2, rtol=1e-2)
    assert torch.isnan(storage.cpu()[:, n:]).all()


def test_dense_buffers_fit_k_and_shared_lds():
    tile = dict(block_m=16, block_n=16, block_k=256)
    # Two programs per CU still fit eight 16 x 16 stages.
    assert _dense_num_buffers(8, 28, 393, **tile) == 8
    assert _dense_num_buffers(8, 3, 224, **tile) == 3
    # Two resident 16 x 32 programs share LDS; one 64 x 32 program fills it.
    assert _dense_num_buffers(8, 28, 640, block_m=16, block_n=32, block_k=256) == 6
    assert _dense_num_buffers(8, 28, 224, block_m=64, block_n=32, block_k=256) == 6


@pytest.mark.parametrize("k", [128, 256, 384])
def test_dense_short_k_drains_tdm(k):
    torch.manual_seed(k)
    a = torch.randn(2, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(64, k, device="cuda", dtype=torch.bfloat16)
    expected = a @ b.T
    for _ in range(3):
        actual = gluon_wmma_tdm_dense_gfx1250(a, b, split_k=1)
        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("n,k", [(32320, 5120), (38720, 4096)])
def test_dense_vocab_shard_rows_match_and_reuse_compilation(n, k):
    # DeepSeek V4.1 TP4 (one wave) and GLM-5.3-Flash TP4 LM-head shards.
    torch.manual_seed(n)
    a = torch.randn(16, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    gluon_wmma_tdm_dense_gfx1250(a[:2], b, split_k=None)
    with assert_no_triton_compile(_wmma_tdm_dense_kernel):
        for rows in (1, 5, 16):
            actual = gluon_wmma_tdm_dense_gfx1250(a[:rows], b, split_k=None)
            torch.testing.assert_close(actual, a[:rows] @ b.T, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("kda", [False, True])
def test_dense_batch_sizes_reuse_compilation(kda):
    k, n = (7168, 6288) if kda else (1024, 128)
    torch.manual_seed(1250)
    a = torch.randn(64, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)

    def project(rows):
        if kda:
            return gluon_wmma_tdm_kda_qkvfab_gfx1250(a[:rows], b)
        return gluon_wmma_tdm_dense_gfx1250(a[:rows], b, split_k=2)

    # One 16-row chunk binary and one 64-row tile binary serve every batch;
    # the qkvfab's 32-row tiles take one binary through 32 rows and one past.
    project(2)
    project(24)
    project(40)
    with assert_no_triton_compile(_wmma_tdm_dense_kernel):
        for rows in (1, 4, 8, 16, 32, 64):
            actual = project(rows)
            torch.testing.assert_close(actual, a[:rows] @ b.T, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("n,k", [(6288, 7168), (7168, 1536)])
@pytest.mark.parametrize("m", [24, 48, 64])
def test_dense_m32_tiles_keep_the_64_row_tile_bits(m, n, k):
    """The K3.1 projections' 32-row tiles split the output, not the K sum,
    so 17-64 rows keep the bits of one 64-row tile."""
    torch.manual_seed(m + n)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    block_n, block_k, warp_bases, split_k = _dense_m64_tiles(k, n)
    assert block_n == 32 and split_k is None
    whole = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    _launch_wmma_tdm_dense_tiles(
        a,
        b,
        whole,
        block_m=64,
        block_n=block_n,
        block_k=block_k,
        warp_bases=warp_bases,
        split_k=None,
        num_buffers=8,
    )
    assert torch.equal(gluon_wmma_tdm_dense_gfx1250(a, b, split_k=None), whole)
    if (n, k) == (6288, 7168):
        assert torch.equal(gluon_wmma_tdm_kda_qkvfab_gfx1250(a, b), whole)
    torch.testing.assert_close(whole, a @ b.T, atol=1e-2, rtol=1e-2)


# 16-row tiles on the ragged qkvfab, the 1536-deep o_proj, the 768-deep
# shared down and the 512-deep MLA kv_b.
@pytest.mark.parametrize("n,k", [(6288, 7168), (7168, 1536), (7168, 768), (3072, 512)])
@pytest.mark.parametrize("m", [6, 16])
def test_dense_m16_rows_match_torch(m, n, k):
    torch.manual_seed(m + n)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    storage = torch.full((m, n + 16), float("nan"), device="cuda", dtype=a.dtype)
    out = storage[:, :n]
    gluon_wmma_tdm_dense_gfx1250(a, b, out=out, split_k=None)
    torch.testing.assert_close(out, a @ b.T, atol=1e-2, rtol=1e-2)
    assert torch.isnan(storage[:, n:]).all()


@pytest.mark.parametrize("n,k", [(6288, 7168), (7168, 1536)])
@pytest.mark.parametrize("m", [8, 16])
def test_dense_m16_xcd_order_keeps_the_bits(m, n, k):
    """The XCD-contiguous order of these 16-row tiles moves programs, not
    sums: the outputs keep the round-robin order's bits."""
    torch.manual_seed(m + n)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    if (n, k) == (6288, 7168):
        block_n, block_k, warp_bases, split_k = _dense_m16_tiles(k, n)
        num_buffers = 8
    else:
        block_n, block_k, warp_bases, split_k, num_buffers = _dense_m16_launch(k, n)
    round_robin = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    _launch_wmma_tdm_dense_tiles(
        a,
        b,
        round_robin,
        block_m=16,
        block_n=block_n,
        block_k=block_k,
        warp_bases=warp_bases,
        split_k=split_k,
        num_buffers=num_buffers,
    )
    assert torch.equal(gluon_wmma_tdm_dense_gfx1250(a, b, split_k=None), round_robin)
    if (n, k) == (6288, 7168):
        assert torch.equal(gluon_wmma_tdm_kda_qkvfab_gfx1250(a, b), round_robin)


# K3.1 TP8 shared gate/up and DSA projections on split 16 x 64 and
# 64 x 64 tiles: partial and whole row tiles, and a half-filled last column
# tile.
@pytest.mark.parametrize("n", [1536, 3808])
@pytest.mark.parametrize("m", [6, 17, 64])
def test_dense_split_64_column_tiles_match_torch(m, n):
    k = 7168
    torch.manual_seed(m + n)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    storage = torch.full((m, n + 16), float("nan"), device="cuda", dtype=a.dtype)
    out = storage[:, :n]
    gluon_wmma_tdm_dense_gfx1250(a, b, out=out, split_k=None)
    torch.testing.assert_close(out, a @ b.T, atol=1e-2, rtol=1e-2)
    assert torch.isnan(storage[:, n:]).all()


# K3.1 TP8 decode projections (N, K) past the 64-row tile: ragged 16-column
# tails (6288), the narrow shared gate/up and the 768-deep shared down.
@pytest.mark.parametrize("n,k", [(6288, 7168), (1536, 7168), (7168, 768)])
@pytest.mark.parametrize("m", [96, 288, 511])
def test_dense_mid_m_rows_match_torch(m, n, k):
    assert use_gluon_wmma_dense_gfx1250(m, k, n)
    torch.manual_seed(m + n)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    storage = torch.full((m, n + 16), float("nan"), device="cuda", dtype=a.dtype)
    out = storage[:, :n]
    gluon_wmma_tdm_dense_gfx1250(a, b, out=out, split_k=None)
    torch.testing.assert_close(out, a @ b.T, atol=1e-2, rtol=1e-2)
    assert torch.isnan(storage[:, n:]).all()


# K3.1 TP8 layer 0's dense MLP gate/up is wider than the 64-row tile allows:
# the decode entry takes it through 288 rows on its own tiles, while the rule
# the large-M row tails ask still leaves it out.
@pytest.mark.parametrize("m", [17, 64, 192, 288])
def test_dense_k3_dense_mlp_gate_up_rows_match_torch(m):
    n, k = 8448, 7168
    assert use_gluon_wmma_dense_decode_gfx1250(m, k, n)
    assert not use_gluon_wmma_dense_gfx1250(m, k, n)
    torch.manual_seed(m + n)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    storage = torch.full((m, n + 16), float("nan"), device="cuda", dtype=a.dtype)
    out = storage[:, :n]
    gluon_wmma_tdm_dense_gfx1250(a, b, out=out, split_k=None)
    torch.testing.assert_close(out, a @ b.T, atol=1e-2, rtol=1e-2)
    assert torch.isnan(storage[:, n:]).all()


@pytest.mark.parametrize("m", [384])
def test_dense_mid_m_four_warp_128_column_tiles_keep_the_bits(m):
    """The warps split the output tile, not the K sum, so eight warps' tiles
    give the same bits."""
    k, n = 7168, 6288
    torch.manual_seed(m)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    eight = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    _launch_wmma_tdm_dense_tiles(
        a,
        b,
        eight,
        block_m=128,
        block_n=128,
        block_k=128,
        warp_bases=_WARP_BASES_8,
        split_k=1,
        num_buffers=4,
        num_xcds=8,
        partitioned=True,
    )
    assert torch.equal(gluon_wmma_tdm_dense_gfx1250(a, b, split_k=None), eight)


@pytest.mark.parametrize("n,k", [(6288, 7168), (7168, 1536)])
@pytest.mark.parametrize("m", [96, 192])
def test_dense_mid_m_partitioned_tiles_keep_the_bits(m, n, k):
    """The K3.1 projections' partitioned mid-M tiles (64 columns through 128
    rows) split the output, not the K sum, so they keep the bits of the
    mid-M rule's tiles."""
    torch.manual_seed(m + n)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    block_m, block_n, block_k, warp_bases, num_buffers = _dense_mid_m_tiles(m, k, n)
    rule = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    _launch_wmma_tdm_dense_tiles(
        a,
        b,
        rule,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warp_bases=warp_bases,
        split_k=1,
        num_buffers=num_buffers,
        num_xcds=8,
        partitioned=block_m == 128 and k >= 3584,
    )
    assert torch.equal(gluon_wmma_tdm_dense_gfx1250(a, b, split_k=None), rule)
    torch.testing.assert_close(rule, a @ b.T, atol=1e-2, rtol=1e-2)


# K3.1's c48 decode rows take _K31_C48_TILES' tiles, which split the output,
# not the K sum, so they keep the bits of the mid-M rule's tiles (and the
# latent up's add3 those of its unordered, unpartitioned rule tiles).
@pytest.mark.parametrize("n,k", sorted(_K31_C48_TILES))
@pytest.mark.parametrize("m", [288])
def test_dense_k31_c48_tiles_keep_the_bits(m, n, k):
    torch.manual_seed(m + n)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    block_m, block_n, block_k, warp_bases, num_buffers = _dense_mid_m_tiles(m, k, n)
    rule_tiles = dict(
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warp_bases=warp_bases,
        split_k=1,
        num_buffers=num_buffers,
    )
    rule = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    _launch_wmma_tdm_dense_tiles(
        a,
        b,
        rule,
        num_xcds=8,
        partitioned=block_m == 128 and k >= 3584,
        **rule_tiles,
    )
    assert torch.equal(gluon_wmma_tdm_dense_gfx1250(a, b, split_k=None), rule)
    torch.testing.assert_close(rule, a @ b.T, atol=1e-2, rtol=1e-2)
    if (n, k) == (7168, 3584):
        prefix = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
        shared = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
        rule = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        _launch_wmma_tdm_dense_tiles(a, b, rule, addends=(prefix, shared), **rule_tiles)
        assert torch.equal(gluon_wmma_tdm_add3_gfx1250(a, b, prefix, shared), rule)


# Through 128 rows the latent up's add3 takes the plain latent up's
# partitioned, XCD-ordered 64 x 64 tiles, which split the output, not the K
# sum, so they keep the bits of its unordered, unpartitioned rule tiles.
@pytest.mark.parametrize("m", [96, 129])
def test_dense_add3_partitioned_tiles_keep_the_bits(m):
    n, k = 7168, 3584
    torch.manual_seed(m)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    prefix = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    shared = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    block_m, block_n, block_k, warp_bases, num_buffers = _dense_mid_m_tiles(m, k, n)
    rule = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    _launch_wmma_tdm_dense_tiles(
        a,
        b,
        rule,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warp_bases=warp_bases,
        split_k=1,
        num_buffers=num_buffers,
        addends=(prefix, shared),
    )
    assert torch.equal(gluon_wmma_tdm_add3_gfx1250(a, b, prefix, shared), rule)
    expected = (a @ b.T).to(torch.bfloat16) + prefix + shared
    torch.testing.assert_close(rule, expected, atol=6e-2, rtol=2e-2)


# The K3.1 TP8 DSpark draft fc loops over its K tiles past 64 rows, running
# the unrolled tiles' WMMAs in the same order, so it keeps their bits.
@pytest.mark.parametrize("n,k", sorted(_DENSE_ROLLED_K_WEIGHTS))
@pytest.mark.parametrize("m", [96, 288])
def test_dense_rolled_k_keeps_the_bits(m, n, k):
    torch.manual_seed(m + n)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    block_m, block_n, block_k, warp_bases, num_buffers = _dense_mid_m_tiles(m, k, n)
    unrolled = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    _launch_wmma_tdm_dense_tiles(
        a,
        b,
        unrolled,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warp_bases=warp_bases,
        split_k=1,
        num_buffers=num_buffers,
        num_xcds=8,
        rolled_k=False,
    )
    assert torch.equal(gluon_wmma_tdm_dense_gfx1250(a, b, split_k=None), unrolled)
    torch.testing.assert_close(unrolled, a @ b.T, atol=1e-2, rtol=1e-2)


# Prefill batches of the draft fc reach the dense tiles through the general
# GEMM, split along K at 640 rows and unsplit at 3072; both loop over K.
@pytest.mark.parametrize("n,k", sorted(_DENSE_ROLLED_K_WEIGHTS))
@pytest.mark.parametrize("m", [640, 3072])
def test_dense_deep_k_prefill_rows_match_torch(m, n, k):
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import gluon_mm_a16w16_gfx1250

    torch.manual_seed(m + n)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    out = gluon_mm_a16w16_gfx1250(a, b, torch.bfloat16)
    torch.testing.assert_close(out, a @ b.T, atol=1e-2, rtol=1e-2)


# K3.1's c48 decode projections loop over their K tiles at c48's rows and
# keep the bits of their unrolled tiles.
@pytest.mark.parametrize("n,k", [(6288, 7168), (6400, 1536), (8448, 7168)])
@pytest.mark.parametrize("m", [288])
def test_dense_k31_c48_rolled_k_keeps_the_bits(monkeypatch, m, n, k):
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16 import mm

    torch.manual_seed(m + n + k)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    rolled = gluon_wmma_tdm_dense_gfx1250(a, b, split_k=None)
    monkeypatch.setattr(mm, "_K31_C48_ROLLED_K_WEIGHTS", frozenset())
    assert torch.equal(gluon_wmma_tdm_dense_gfx1250(a, b, split_k=None), rolled)
    torch.testing.assert_close(rolled, a @ b.T, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "m,n,expected",
    [
        (288, 6288, True),
        (289, 6288, True),
        (308, 6288, True),
        (320, 6288, True),
        (321, 6288, True),
        (511, 6288, True),
        (512, 6288, True),
        (546, 6288, True),
        (640, 6288, True),
        (512, 3808, False),
        (513, 3808, True),
        (718, 3808, True),
        (1024, 3808, True),
    ],
)
def test_k31_input_projection_k_loop(monkeypatch, m, n, expected):
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16 import mm

    torch.manual_seed(m + n)
    k = 7168
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    launch = mm._launch_wmma_tdm_dense_tiles
    calls = []

    def capture(*args, **kwargs):
        calls.append(bool(kwargs.get("rolled_k")))
        return launch(*args, **kwargs)

    monkeypatch.setattr(mm, "_launch_wmma_tdm_dense_tiles", capture)

    def project():
        if n == 3808:
            return mm.gluon_mm_a16w16_gfx1250(a, b, torch.bfloat16)
        if m >= 512:
            return mm.gluon_mm_a16w16_largem_gfx1250(a, b)
        return mm.gluon_wmma_tdm_dense_gfx1250(a, b, split_k=None)

    actual = project()
    assert calls == [expected]
    if expected:

        def unrolled(*args, **kwargs):
            kwargs["rolled_k"] = False
            return launch(*args, **kwargs)

        monkeypatch.setattr(mm, "_launch_wmma_tdm_dense_tiles", unrolled)
        assert torch.equal(actual, project())
    torch.testing.assert_close(actual, a @ b.T, atol=1e-2, rtol=1e-2)


# Past the 16-row tiles the K3.1 TP8 decode projections stream their weights
# past the cache (".cs") and write the bits of cached weight loads.
@pytest.mark.parametrize("n,k", [(6288, 7168), (7168, 1536)])
@pytest.mark.parametrize("m", [17, 288])
def test_dense_streamed_weights_match_cached(monkeypatch, m, n, k):
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16 import mm

    assert ((n, k) in mm._DENSE_STREAMED_WEIGHTS) and mm._DENSE_STREAMED_MIN_ROWS == 17
    torch.manual_seed(m + n)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    streamed = gluon_wmma_tdm_dense_gfx1250(a, b, split_k=None)
    monkeypatch.setattr(mm, "_DENSE_STREAMED_WEIGHTS", frozenset())
    cached = gluon_wmma_tdm_dense_gfx1250(a, b, split_k=None)
    assert torch.equal(streamed, cached)
    torch.testing.assert_close(streamed, a @ b.T, atol=1e-2, rtol=1e-2)


def test_largem_repeated_row_plans():
    # The same M and N can need different leading rows as K changes.
    cases = (
        ((2466, 7168, 3584), (False, (2, 2), 2304)),
        ((2466, 7168, 512), (False, (2, 2), 2466)),
        ((2466, 2304, 7168), (True, None, 2466)),
        ((1327, 1536, 7168), (False, None, 1327)),
        ((4910, 6288, 7168), (False, (2, 2), 4608)),
        ((8192, 7168, 768), (False, (2, 2), 8192)),
    )
    for group in (cases, reversed(cases)):
        for shape, expected in group:
            assert _cached_largem_row_plan(*shape) == expected
