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

"""Tests of the DeepSeek V4.1 attention front launch.

The DeepSeek V4.1 attention front launch against the regular decode path:
wq_a_wkv, rmsnorm_quantize_fp8_group32, wq_b and rope_pad_query_swa_scatter;
an entered front's entry against mhc_mixes and mhc_apply_pre_quantize_fp8; an
index source's query, selection and compressor against the regular indexer
projection, index_topk and the compressor chain.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import file_rendezvous, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from test_deepseek_v41_shared_gfx950 import (  # noqa: E402
    _assert_near,
    _e4m3,
    _regular_mm,
)
from tokenspeed_kernel.ops.attention import dsv41  # noqa: E402
from tokenspeed_kernel.ops.attention.dsv41._gluon.indexer import (  # noqa: E402
    _pack_index_q,
)
from tokenspeed_kernel.ops.attention.dsv41._inputs import (  # noqa: E402
    PreparedIndexQuery,
    SelectionSlots,
)
from tokenspeed_kernel.ops.attention.mla._triton.page_table import (  # noqa: E402
    bounded_group_slots,
)
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.model.deepseek_v41.monokernel import (  # noqa: E402
    CompressorWrite,
    IndexSelection,
)
from tokenspeed_kernel.ops.model.deepseek_v41.monokernel import (  # noqa: E402
    gluon as monokernel_gluon,
)
from tokenspeed_kernel.ops.quantization import (  # noqa: E402
    rmsnorm_quantize_fp8_group32,
)
from tokenspeed_kernel.ops.residual import (  # noqa: E402
    mhc_apply_pre_quantize_fp8,
    mhc_mixes,
)
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    front,
    index,
    layer,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    FLASH_TP4,
    Dims,
)

STEP = 9
LAYER = 3
H = FLASH_TP4.hidden
EPS = 1e-6
PAGES = 8
MAX_POS = 4096


def _swa_cache():
    return torch.zeros(PAGES, 64, 528, dtype=torch.uint8, device="cuda")


# At TP2 wqb runs its 512 tasks in two rounds.
@pytest.mark.parametrize(
    "rows,dims",
    [
        (1, FLASH_TP4),
        (6, FLASH_TP4),
        (12, FLASH_TP4),
        (24, FLASH_TP4),
        (48, FLASH_TP4),
        (6, Dims(hidden=H, inter=1152, world=2)),
    ],
)
def test_front_matches_regular_path(rows, dims):
    g = torch.Generator().manual_seed(300 + rows)
    heads = front.local_heads(dims.world)
    x8, x8s = _e4m3((rows, H), g)
    wqkv, wqkv_s = _e4m3((1792, H), g)
    wqb, wqb_s = _e4m3((heads * 512, 1280), g)
    q_norm = (1 + torch.randn(1280, generator=g) / 8).bfloat16().cuda()
    kv_norm = (1 + torch.randn(512, generator=g) / 8).bfloat16().cuda()
    positions = torch.randint(0, MAX_POS, (rows,), generator=g).cuda()
    angles = torch.rand(MAX_POS, 32, generator=g) * 6.28
    cos_sin = torch.cat((angles.cos(), angles.sin()), -1).cuda()
    slots = (64 + torch.randperm((PAGES - 1) * 64, generator=g)[:rows]).cuda()
    plan = layer.front_plan(dims, rows, 1 if rows == 1 else 6, None, 0, False, False)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    swa = _swa_cache()
    q_out = torch.empty(rows, heads, 512, dtype=torch.bfloat16, device="cuda")
    qc = torch.empty(rows, 1280, dtype=torch.float8_e4m3fn, device="cuda")
    qs = torch.empty(rows, 40, dtype=torch.uint8, device="cuda")
    layer.launch_gluon_deepseek_v41_front_gfx950(
        plan,
        scratch,
        torch.full((1,), STEP, dtype=torch.int32, device="cuda"),
        LAYER,
        (
            x8,
            x8s,
            wqkv,
            wqkv_s,
            q_norm,
            kv_norm,
            wqb,
            wqb_s,
            positions,
            cos_sin,
            slots,
            swa,
            q_out,
            qc,
            qs,
        ),
        None,
        None,
        None,
        None,
        swa.stride(0),
        PAGES,
        EPS,
        EPS,
        0.0,
        (-1, 1),
        (0, 0.0, 0.0),
        None,
        None,
    )
    torch.cuda.synchronize()
    qkv = _regular_mm(x8, x8s, wqkv, wqkv_s)
    qr, kv = qkv.split((1280, 512), -1)
    _, want_qc, want_qs = rmsnorm_quantize_fp8_group32(
        qr.contiguous(),
        q_norm,
        EPS,
        scale_layout="canonical",
        return_normalized=False,
        override=None,
        solution="triton",
    )
    # wq_a_wkv's sums and the norm add in another order than the regular
    # kernels': a code may sit one step off.
    _assert_near(qs, want_qs)
    _assert_near(qc, want_qc, (qs, want_qs))
    # wq_b and the query's RoPE of the launch's own codes.
    q = _regular_mm(qc, qs, wqb, wqb_s).unflatten(-1, (heads, 512))
    want_swa = _swa_cache()
    want_q = dsv41.rope_pad_query_swa_scatter(
        q,
        positions,
        cos_sin,
        kv.contiguous(),
        positions,
        cos_sin,
        want_swa,
        slots,
        "swa",
        kv_norm,
        EPS,
        heads,
        None,
    )
    # wq_b's warp-group chains add in another order than the regular GEMM's
    # single chain.
    torch.testing.assert_close(
        q_out.float(),
        want_q.float(),
        rtol=2**-6,
        atol=2**-7 * want_q.float().abs().max().item(),
    )
    # The SWA rows (a page: 64 rows of codes, then their exponents), up to
    # wq_a_wkv's and the kv norm's order.
    got, want = swa.view(PAGES, -1), want_swa.view(PAGES, -1)
    got_s, want_s = got[:, 64 * 512 :], want[:, 64 * 512 :]
    _assert_near(got_s, want_s)
    _assert_near(got[:, : 64 * 512], want[:, : 64 * 512], (got_s, want_s))
    assert got.count_nonzero() > 0


class _Front:
    """A front's operands (16 heads) for ``rows`` rows at ``positions``."""

    def __init__(self, rows, g, positions):
        self.rows = rows
        self.x8, self.x8s = _e4m3((rows, H), g)
        self.wqkv, self.wqkv_s = _e4m3((1792, H), g)
        self.wqb, self.wqb_s = _e4m3((16 * 512, 1280), g)
        self.q_norm = (1 + torch.randn(1280, generator=g) / 8).bfloat16().cuda()
        self.kv_norm = (1 + torch.randn(512, generator=g) / 8).bfloat16().cuda()
        self.positions = positions
        angles = torch.rand(int(positions.max()) + 64, 32, generator=g) * 6.28
        self.cos_sin = torch.cat((angles.cos(), angles.sin()), -1).cuda()
        self.slots = (64 + torch.randperm((PAGES - 1) * 64, generator=g)[:rows]).cuda()
        self.swa = _swa_cache()
        self.q = torch.empty(rows, 16, 512, dtype=torch.bfloat16, device="cuda")
        self.qc = torch.empty(rows, 1280, dtype=torch.float8_e4m3fn, device="cuda")
        self.qs = torch.empty(rows, 40, dtype=torch.uint8, device="cuda")

    def launch(
        self,
        plan,
        index_ops=None,
        select=(None, (-1, 1)),
        compress=None,
        entry_ops=None,
        iq_scale=0.0,
        compress_dims=(0, 0.0, 0.0),
        rank=0,
        scratch=None,
        bases=None,
    ):
        if scratch is None:
            scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        front_args = layer.FrontArgs(
            (
                self.x8,
                self.x8s,
                self.wqkv,
                self.wqkv_s,
                self.q_norm,
                self.kv_norm,
                self.wqb,
                self.wqb_s,
                self.positions,
                self.cos_sin,
                self.slots,
                self.swa,
                self.q,
                self.qc,
                self.qs,
            ),
            self.swa.stride(0),
            PAGES,
            EPS,
            EPS,
            index_ops,
            select[0],
            compress,
            entry_ops,
            None,
            iq_scale,
            select[1],
            compress_dims,
        )
        layer.launch_gluon_deepseek_v41_layer_gfx950(
            plan,
            scratch,
            torch.full((1,), STEP, dtype=torch.int32, device="cuda"),
            LAYER,
            bases,
            0,
            rank,
            front_args,
            None,
            None,
        )
        torch.cuda.synchronize()


@pytest.mark.parametrize("rows", [1, 6, 24, 48])
def test_entered_front_matches_regular_entry(rows):
    """Check an entered front against the regular entry.

    ent, exa and emx: the attention mixes, input and its codes from the
    residual streams; the query then equals a plain front's from the same
    codes.
    """
    g = torch.Generator().manual_seed(51 + rows)
    res = torch.randn(rows, 4, H, generator=g).bfloat16().cuda()
    pre_in = torch.rand(rows, 4, generator=g).cuda()
    fn = (torch.randn(24, 4 * H, generator=g) / 64).cuda()
    scale = torch.rand(3, generator=g).cuda()
    base = (torch.randn(24, generator=g) / 4).cuda()
    norm_w = (1 + torch.randn(H, generator=g) / 8).bfloat16().cuda()
    positions = torch.randint(0, MAX_POS, (rows,), generator=g).cuda()
    f = _Front(rows, g, positions)
    f32 = {"dtype": torch.float32, "device": "cuda"}
    outs = (
        torch.zeros(rows, 4, **f32),
        torch.zeros(rows, 4, **f32),
        torch.zeros(rows, 4, 4, **f32),
        torch.zeros(rows, H, dtype=torch.bfloat16, device="cuda"),
    )
    f.launch(
        layer.front_plan(FLASH_TP4, rows, 1, None, 0, True, False),
        entry_ops=(res, pre_in, fn, scale, base, norm_w, *outs, f.x8, f.x8s),
    )
    want_x, want_c, want_s = mhc_apply_pre_quantize_fp8(
        res, pre_in, norm_w, layer.RMS_EPS
    )
    want_mixes = mhc_mixes(res, fn, scale, base, layer.RMS_EPS, layer.HC_EPS, 20)
    for got, want in zip(outs[:3], want_mixes):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(outs[3], want_x, rtol=2**-7, atol=0)
    _assert_near(f.x8s, want_s)
    _assert_near(f.x8, want_c, (f.x8s, want_s))
    # A plain front from the entry's codes: the same query and SWA rows.
    q, swa = f.q.clone(), f.swa.clone()
    f.swa.zero_()
    f.launch(layer.front_plan(FLASH_TP4, rows, 1, None, 0, False, False))
    assert torch.equal(f.q, q)
    assert torch.equal(f.swa, swa)


def _index_query(f, g):
    """Build the indexer's query operands and outputs.

    The indexer's query operands and outputs: the BF16 input, its wq_b
    (MXFP8), weights_proj and the packed query's buffers.
    """
    rows = f.rows
    x = torch.randn(rows, H, generator=g).bfloat16().cuda()
    iw, iws = _e4m3((4096, 1280), g)
    wp = (torch.randn(32, H, generator=g) / 64).bfloat16().cuda()
    out = (
        torch.zeros((rows, 32, 64), dtype=torch.uint8, device="cuda"),
        torch.zeros((rows, 32), dtype=torch.int32, device="cuda"),
        torch.zeros((rows, 32), dtype=torch.float32, device="cuda"),
    )
    return x, (iw, iws, wp), out


def _check_index_query(f, x, weights, out, scale):
    """Check iqb and iqw against the regular indexer query.

    iqb and iqw against the regular indexer projection, rope_weights_inplace
    and _pack_index_q, from the launch's own q latent codes.
    """
    iw, iws, wp = weights
    iq, iqs, iqw = out
    q = _regular_mm(f.qc, f.qs, iw, iws).unflatten(-1, (32, 128)).contiguous()
    w = (x.float() @ wp.float().T).bfloat16()
    dsv41.rope_weights_inplace(q, f.positions, f.cos_sin, w, scale, None)
    want_v, want_s, want_w = _pack_index_q(q, w, None, None)
    # wq_b's sums and weights_proj's add in other orders: a weight sits one
    # BF16 step off, an exponent one off, a code one E2M1 step off.
    torch.testing.assert_close(iqw, want_w, rtol=2**-7, atol=0)
    got_e = iqs.view(torch.uint8).view(-1, 4).int()
    want_e = want_s.view(torch.uint8).view(-1, 4).int()
    assert ((got_e - want_e).abs() <= 1).all()
    assert (got_e != want_e).float().mean().item() < 1e-2
    e2m1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")

    def values(codes, exps):
        nib = torch.stack((codes & 15, codes >> 4), -1).flatten(-2).long()
        v = e2m1[nib & 7] * (1 - 2 * (nib >> 3))
        return v.view(-1, 4, 32) * torch.exp2(exps.float() - 127)[..., None]

    got = values(iq.view(-1, 64), got_e)
    want = values(want_v.view(-1, 64), want_e)
    step = 2 * torch.exp2(torch.maximum(got_e, want_e).float() - 127)[..., None]
    assert ((got - want).abs() <= step).all()
    assert (got != want).float().mean().item() < 2e-2


# KV sources pick from their own rows (full, ratio 2), the candidate
# source also its candidate blocks (produce), a Reindex source from them.
@pytest.mark.parametrize(
    "kind,rows,group,owners,rank,vis",
    [
        ("full", 1, 1, 1, 0, 20000),
        ("full", 6, 6, 1, 0, 20000),
        ("full", 24, 6, 1, 0, 20000),
        ("full", 48, 6, 1, 0, 20000),
        ("produce", 6, 6, 1, 0, 20000),
        ("produce", 48, 6, 1, 0, 20000),
        ("reindex", 1, 1, 1, 0, 20000),
        ("reindex", 24, 6, 1, 0, 20000),
        ("reindex", 48, 6, 1, 0, 20000),
        ("full", 24, 6, 4, 2, 280000),
        ("full", 48, 6, 4, 1, 280000),
        ("produce", 48, 6, 4, 3, 280000),
        ("full", 6, 6, 3, 2, 280000),
        ("full", 36, 6, 1, 1, 280000),
    ],
)
def test_index_front_matches_regular_selection(kind, rows, group, owners, rank, vis):
    """Check an index front against the regular selection.

    iqb, iqw and the selection (isc, isl, ibm, ibs, imr) against the
    regular indexer query and index_topk (the gfx950 CSA2 scorer, its
    selects and the global slots) from the launch's own query. With
    ``owners`` > 1, rank ``rank``'s share of a split selection (its
    requests' rows); past 8192 scored keys a chunk, a chunk's select runs
    from memory.
    """
    _check_index_selection(kind, rows, group, owners, rank, vis)


@gluon.jit
def _past_caches_kernel(src, dst, n):
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    i = gl.program_id(0) * 256 + gl.arange(0, 256, lanes)
    gl.store(dst + i, index.load_cv(src, i, mask=i < n, other=0), mask=i < n)


def _past_caches(t):
    out = torch.empty_like(t)
    _past_caches_kernel[((t.numel() + 255) // 256,)](t, out, t.numel(), num_warps=4)
    return out


def _check_index_selection(kind, rows, group, owners, rank, vis, heap=None):
    g = torch.Generator().manual_seed(23 + rows)
    ratio = 2 if kind == "full" else 1
    # The index cache: random MXFP4 rows, exponents near 1 (page-planar: a
    # page's 64 rows of codes, then their exponents).
    W = (vis + 63) // 64 + 8
    P = rows * W + 16
    cache = torch.randint(0, 256, (P, 64, 68), generator=g, dtype=torch.uint8)
    cache.view(P, 64 * 68)[:, 64 * 64 :] = torch.randint(
        122, 130, (P, 256), generator=g, dtype=torch.uint8
    )
    cache = cache.cuda()
    # A request a group of rows (consecutive tokens) with its own pages.
    nreq = rows // group
    block_table = (
        (torch.randperm(P - 1, generator=g) + 1)[: nreq * W].view(nreq, W).int().cuda()
    )
    start = torch.randint(vis // 2, vis, (nreq,), generator=g) * ratio
    positions = (start.repeat_interleave(group) + torch.arange(rows) % group).cuda()
    requests = (torch.arange(rows, dtype=torch.int64) // group).cuda()
    table, visible = dsv41.selection_table(positions, requests, block_table, ratio)
    cand = None
    if kind == "reindex":
        cand = torch.full((rows, 2048), -1, dtype=torch.int32)
        for r in range(rows):
            nb = (int(visible[r]) + 7) // 8
            cand[r, : min(2048, nb)] = (
                torch.randperm(nb, generator=g)[:2048].sort().values.int()
            )
        cand = cand.cuda()
    f = _Front(rows, g, positions)
    x, weights, out = _index_query(f, g)
    i32 = {"dtype": torch.int32, "device": "cuda"}
    cap = 2048 if kind == "produce" else 0
    if heap is None:
        scratch = bases = None
        outs = (
            torch.empty((rows, 512), **i32),
            torch.empty(rows, **i32),
            torch.empty((rows, 512), **i32),
        )
    else:
        plan, scratch, bases, *outs = heap
    for t in outs:
        t.fill_(-7)
    if heap is not None:
        torch.cuda.synchronize()
        dist.barrier()
    select = IndexSelection(
        kind=kind,
        cache=cache,
        table=table,
        visible=visible,
        candidates=cand,
        slot_table=block_table,
        ratio=ratio,
        slot_pages=P,
        positions=positions,
        requests=requests,
        rows_out=outs[0],
        lens_out=outs[1],
        slots_out=outs[2],
        blocks_out=torch.full((rows, cap), -7, **i32),
        block_lens=torch.full((rows,), -7, **i32),
        group=group,
        split=heap is not None,
    )
    scale = 128**-0.5 * 32**-0.5
    iq, iqs, iqw = out
    f.launch(
        (
            layer.front_plan(FLASH_TP4, rows, group, kind, 0, False, False, owners)
            if heap is None
            else plan
        ),
        index_ops=(x, *weights, iq, iqs.view(torch.uint8), iqw),
        select=monokernel_gluon._select_ops(select, out, rows, rows // owners),
        iq_scale=scale,
        rank=rank,
        scratch=scratch,
        bases=bases,
    )
    if heap is not None:
        dist.barrier()
    rows_out, lens_out, slots_out = (
        outs if heap is None else [_past_caches(t) for t in outs]
    )
    _check_index_query(f, x, weights, out, scale)
    want = (
        torch.empty((rows, 512), **i32),
        torch.empty(rows, **i32),
        torch.empty((rows, cap), **i32),
        torch.empty(rows, **i32),
    )
    want_slots = torch.empty((rows, 512), **i32)
    dsv41.index_topk(
        PreparedIndexQuery(iq, iqs),
        iqw,
        cache,
        table,
        visible,
        cand,
        512,
        cap,
        8,
        rows,
        256,
        None,
        want,
        None,
        None,
        slots=SelectionSlots(want_slots, positions, requests, block_table, ratio, P),
    )
    run = min(group, rows // owners)
    mine = torch.tensor(
        [r for r in range(rows) if owners == 1 or r // run % owners == rank],
        dtype=torch.long,
    )
    own = torch.arange(rows) if heap is not None else mine
    other = torch.tensor(
        [r for r in range(rows) if r not in own.tolist()],
        dtype=torch.long,
    )
    assert torch.equal(lens_out[own], want[1][own])
    assert bool((lens_out[other] == -7).all())
    for r in own.tolist():
        n = int(want[1][r])
        got_rows = rows_out[r, :n]
        # Position-sorted, as the regular selection.
        assert bool((got_rows[1:] > got_rows[:-1]).all())
        assert set(got_rows.tolist()) == set(want[0][r, :n].tolist())
        assert bool((rows_out[r, n:] == -1).all())
    # The slots of the rows both picked.
    got_slots = dict(
        zip(
            rows_out[own].flatten().tolist(),
            slots_out[own].flatten().tolist(),
        )
    )
    want_by_row = dict(
        zip(want[0][own].flatten().tolist(), want_slots[own].flatten().tolist())
    )
    assert all(want_by_row[k] == v for k, v in got_slots.items() if k >= 0)
    if kind == "produce":
        assert torch.equal(select.block_lens[mine], want[3][mine])
        for r in mine.tolist():
            n = int(want[3][r])
            assert set(select.blocks_out[r, :n].tolist()) == set(
                want[2][r, :n].tolist()
            )


WORLD = 4
SPLITS = [("full", 6, 6), ("produce", 6, 6), ("reindex", 6, 6)]


def _split_worker(rank, init_method, kind, rows, group):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=300),
    )
    try:
        ctx = get_or_create_context(heap_size=256 << 20)
        iris = IrisGroup(ctx, dist.group.WORLD, rank, torch.device(f"cuda:{rank}"))
        owners = index.split_owners(rows, group, WORLD)
        plan = replace(
            layer.front_plan(FLASH_TP4, rows, group, kind, 0, False, False, owners),
            world=WORLD,
            peers=("imf",),
            flags=("imf",),
        )
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        outs = (
            ctx.zeros((rows, 512), dtype=torch.int32),
            ctx.zeros((rows,), dtype=torch.int32),
            ctx.zeros((rows, 512), dtype=torch.int32),
        )
        iris.finish_prepare()
        dist.barrier()
        _check_index_selection(
            kind, rows, group, owners, rank, 20000, (plan, scratch, iris.bases, *outs)
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("kind,rows,group", SPLITS)
def test_split_selection_reaches_every_rank(kind, rows, group):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    assert index.split_owners(rows, group, WORLD) == 3
    with file_rendezvous() as init_method:
        mp.spawn(
            _split_worker,
            args=(init_method, kind, rows, group),
            nprocs=WORLD,
            join=True,
        )


def _rms(x, w, eps):
    x = x.float()
    return (
        x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w.float()
    ).bfloat16()


@pytest.mark.parametrize("ratio,rows", [(2, 1), (2, 6), (2, 24), (2, 48), (1, 6)])
def test_kv_source_front_matches_regular_compressor(ratio, rows):
    """Check a KV source's front against the regular compressor.

    cpj, cwr and ctl against the regular chain: the projection,
    compressor_pool and its RMSNorm (ratio 2; the RMSNorm alone at 1), the
    tail scatter, wk and the key norm, the RoPE and the global and index
    cache packs.
    """
    g = torch.Generator().manual_seed(41 + rows)
    W, P, TP = 64, rows * 64 + 8, 4 * rows + 8
    table = (torch.randperm(P - 1, generator=g) + 1)[: rows * W].view(rows, W)
    table = table.int().cuda()
    positions = torch.randint(1000, 64 * 64 * ratio - 64, (rows,), generator=g).cuda()
    requests = torch.arange(rows, dtype=torch.int64, device="cuda")
    if ratio == 2:
        active = positions % 2 == 1
        pair_positions = torch.where(active, positions - 1, -1)
    else:
        active = torch.ones(rows, dtype=torch.bool, device="cuda")
        pair_positions = positions.clone()
    tail_slots = (torch.randperm(2 * TP - 2, generator=g)[: 2 * rows] + 2).cuda()
    read_slots = torch.where(active, tail_slots[:rows], -1)
    write_slots = torch.where(~active, tail_slots[rows:], -1)
    previous = torch.full((rows,), -1, dtype=torch.int64, device="cuda")
    tail = torch.randn(TP, 2, 2, 512, generator=g).cuda()
    glb = torch.zeros(P, 64, 288, dtype=torch.uint8, device="cuda")
    idx = torch.zeros(P, 64, 68, dtype=torch.uint8, device="cuda")
    w = (torch.randn(512 * ratio, H, generator=g) / 64).bfloat16().cuda()
    norm = (1 + torch.randn(512, generator=g) / 8).bfloat16().cuda()
    wk = (torch.randn(128, 512, generator=g) / 16).bfloat16().cuda()
    k_norm = (1 + torch.randn(128, generator=g) / 8).bfloat16().cuda()
    f = _Front(rows, g, positions)
    x, weights, out = _index_query(f, g)
    i32 = {"dtype": torch.int32, "device": "cuda"}
    sel_table, visible = dsv41.selection_table(positions, requests, table, ratio)
    kind = "full" if ratio == 2 else "produce"
    cap = 2048 if kind == "produce" else 0
    select = IndexSelection(
        kind=kind,
        cache=idx,
        table=sel_table,
        visible=visible,
        candidates=None,
        slot_table=table,
        ratio=ratio,
        slot_pages=P,
        positions=positions,
        requests=requests,
        rows_out=torch.empty((rows, 512), **i32),
        lens_out=torch.empty(rows, **i32),
        slots_out=torch.empty((rows, 512), **i32),
        blocks_out=torch.empty((rows, cap), **i32),
        block_lens=torch.empty(rows, **i32),
        group=1,
    )
    write = CompressorWrite(
        active=active,
        pair_positions=pair_positions,
        pair_requests=requests.clone(),
        previous=previous,
        read_slots=read_slots,
        write_slots=write_slots,
        tail=tail if ratio == 2 else None,
        positions=positions,
        requests=requests,
        table=table,
        pages=P,
        glb=glb,
        idx=idx,
    )

    class Packed:
        compress = (w, norm, wk, k_norm)
        compress_dims = (ratio, EPS, EPS)

    want_tail = tail.clone()
    iq, iqs, iqw = out
    f.launch(
        layer.front_plan(FLASH_TP4, rows, 1, kind, ratio, False, False),
        index_ops=(x, *weights, iq, iqs.view(torch.uint8), iqw),
        select=monokernel_gluon._select_ops(select, out, rows),
        compress=monokernel_gluon._compress_ops(Packed, write, x, rows),
        iq_scale=0.0625,
        compress_dims=(ratio, EPS, EPS),
    )
    proj = x.float() @ w.float().T
    if ratio == 2:
        content, scores = (t.contiguous() for t in proj.chunk(2, -1))
        latent = dsv41.compressor_pool(
            content, scores, previous, want_tail, read_slots, active, None, norm, EPS
        ).bfloat16()
        dsv41.compressor_tail_scatter(content, scores, want_tail, write_slots)
        torch.testing.assert_close(tail, want_tail, rtol=1e-5, atol=1e-5)
    else:
        latent = _rms(proj.bfloat16(), norm, EPS)
    key = _rms((latent.float() @ wk.float().T).bfloat16(), k_norm, EPS)
    dsv41.rope_inplace(key, pair_positions.clamp_min(0), f.cos_sin, None)
    main_key = latent.clone()
    dsv41.rope_inplace(main_key, pair_positions.clamp_min(0), f.cos_sin, None)
    slots = bounded_group_slots(pair_positions, requests, table, 64, ratio, 1, P)
    want_glb, want_idx = torch.zeros_like(glb), torch.zeros_like(idx)
    dsv41.cache_scatter(main_key, want_glb, slots, "global")
    dsv41.cache_scatter(key, want_idx, slots, "index")
    assert (slots >= 0).any()
    assert torch.equal(glb, want_glb)
    assert torch.equal(idx, want_idx)


@pytest.mark.parametrize("spread", ["far", "span"])
def test_kv_source_selection_reads_index_pages_past_2gib(spread):
    """Check a KV source's selection over an index cache past 2 GiB.

    A KV source's front scores its index keys past the caches, with int32
    buffer offsets from a 64-bit base, the tile's lowest live byte. With
    ``far`` every page of the rows is one of the cache's last pages, past
    2 GiB (the rebased buffer loads); with ``span`` each row's first page is
    also near the start, so a tile's live bytes span more than 2 GiB (the
    volatile loads). The selection must match the regular one over the same
    keys.
    """
    rows, ratio = 2, 2
    g = torch.Generator().manual_seed(97)
    vis = 20000
    W = (vis + 63) // 64 + 8
    P = 2**31 // (64 * 68) + rows * W + 16
    far = P - 1 - torch.randperm(rows * W + 8, generator=g)[: rows * W]
    table = far.view(rows, W).int()
    if spread == "span":
        table[:, 0] = 1 + torch.arange(rows, dtype=torch.int32)
    table = table.cuda()
    positions = (torch.randint(vis // 2, vis, (rows,), generator=g) * ratio).cuda()
    requests = torch.arange(rows, dtype=torch.int64, device="cuda")
    active = positions % 2 == 1
    pair_positions = torch.where(active, positions - 1, -1)
    TP = 4 * rows + 8
    tail_slots = (torch.randperm(2 * TP - 2, generator=g)[: 2 * rows] + 2).cuda()
    read_slots = torch.where(active, tail_slots[:rows], -1)
    write_slots = torch.where(~active, tail_slots[rows:], -1)
    previous = torch.full((rows,), -1, dtype=torch.int64, device="cuda")
    tail = torch.randn(TP, 2, 2, 512, generator=g).cuda()
    glb = torch.zeros(P, 64, 288, dtype=torch.uint8, device="cuda")
    idx = torch.zeros(P, 64, 68, dtype=torch.uint8, device="cuda")
    # The rows' pages: random MXFP4 keys, exponents near 1.
    used = table.flatten().long()
    keys = torch.randint(
        0, 256, (used.numel(), 64 * 68), generator=g, dtype=torch.uint8
    )
    keys[:, 64 * 64 :] = torch.randint(
        122, 130, (used.numel(), 256), generator=g, dtype=torch.uint8
    )
    idx.view(P, 64 * 68)[used] = keys.cuda()
    w = (torch.randn(512 * ratio, H, generator=g) / 64).bfloat16().cuda()
    norm = (1 + torch.randn(512, generator=g) / 8).bfloat16().cuda()
    wk = (torch.randn(128, 512, generator=g) / 16).bfloat16().cuda()
    k_norm = (1 + torch.randn(128, generator=g) / 8).bfloat16().cuda()
    f = _Front(rows, g, positions)
    x, weights, out = _index_query(f, g)
    i32 = {"dtype": torch.int32, "device": "cuda"}
    sel_table, visible = dsv41.selection_table(positions, requests, table, ratio)
    select = IndexSelection(
        kind="full",
        cache=idx,
        table=sel_table,
        visible=visible,
        candidates=None,
        slot_table=table,
        ratio=ratio,
        slot_pages=P,
        positions=positions,
        requests=requests,
        rows_out=torch.full((rows, 512), -7, **i32),
        lens_out=torch.full((rows,), -7, **i32),
        slots_out=torch.full((rows, 512), -7, **i32),
        blocks_out=torch.empty((rows, 0), **i32),
        block_lens=torch.empty(rows, **i32),
        group=1,
    )
    write = CompressorWrite(
        active=active,
        pair_positions=pair_positions,
        pair_requests=requests.clone(),
        previous=previous,
        read_slots=read_slots,
        write_slots=write_slots,
        tail=tail,
        positions=positions,
        requests=requests,
        table=table,
        pages=P,
        glb=glb,
        idx=idx,
    )

    class Packed:
        compress = (w, norm, wk, k_norm)
        compress_dims = (ratio, EPS, EPS)

    scale = 128**-0.5 * 32**-0.5
    iq, iqs, iqw = out
    f.launch(
        layer.front_plan(FLASH_TP4, rows, 1, "full", ratio, False, False),
        index_ops=(x, *weights, iq, iqs.view(torch.uint8), iqw),
        select=monokernel_gluon._select_ops(select, out, rows),
        compress=monokernel_gluon._compress_ops(Packed, write, x, rows),
        iq_scale=scale,
        compress_dims=(ratio, EPS, EPS),
    )
    # The regular selection over the same keys, in a cache of only the
    # rows' pages (the selection's rows and slots do not depend on where
    # the pages are).
    pages = torch.unique(used)
    small = torch.zeros(pages.numel() + 1, 64, 68, dtype=torch.uint8, device="cuda")
    small[1:] = idx[pages]
    remap = torch.zeros(P, dtype=torch.int32, device="cuda")
    remap[pages] = torch.arange(1, pages.numel() + 1, **i32)
    small_table, _ = dsv41.selection_table(
        positions, requests, remap[table.long()], ratio
    )
    want = (
        torch.empty((rows, 512), **i32),
        torch.empty(rows, **i32),
        torch.empty((rows, 0), **i32),
        torch.empty(rows, **i32),
    )
    want_slots = torch.empty((rows, 512), **i32)
    dsv41.index_topk(
        PreparedIndexQuery(iq, iqs),
        iqw,
        small,
        small_table,
        visible,
        None,
        512,
        0,
        8,
        rows,
        256,
        None,
        want,
        None,
        None,
        slots=SelectionSlots(want_slots, positions, requests, table, ratio, P),
    )
    assert torch.equal(select.lens_out, want[1])
    for r in range(rows):
        n = int(want[1][r])
        assert set(select.rows_out[r, :n].tolist()) == set(want[0][r, :n].tolist())
    got_slots = dict(
        zip(select.rows_out.flatten().tolist(), select.slots_out.flatten().tolist())
    )
    want_by_row = dict(zip(want[0].flatten().tolist(), want_slots.flatten().tolist()))
    assert all(want_by_row[k] == v for k, v in got_slots.items() if k >= 0)
