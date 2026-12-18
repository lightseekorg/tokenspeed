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

"""Ascend decode kernels must preserve graph padding and greedy verification."""

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
    _write_sorted_picks_1d as picks,
)
from tokenspeed_kernel.ops.metadata import ngram as ng
from tokenspeed_kernel.ops.sampling.triton.dspark_block import (
    dspark_block_greedy_ascend,
)

pytestmark = pytest.mark.skipif(
    not torch_npu.npu.is_available(), reason="Ascend NPU required"
)


@pytest.mark.parametrize("n", [11, 256])
def test_verify_four_history_and_ragged_commit(n, monkeypatch):
    torch.manual_seed(396)

    def ints(size, high=500, lo=0, dtype=torch.int64):
        return torch.randint(lo, high, size, dtype=dtype).npu()

    vocab = 129280
    primes = ints((2, 3, 8), 100000000, 5000000)
    hp = ng.NGramHashParams(
        ints((vocab,), vocab),
        primes,
        ng.engram_hash_reciprocals(primes),
        ints((2, 24)),
        ints((2, 4), 2**40, 1),
        0,
    )
    slots = torch.randperm(n + 2, dtype=torch.int64)[:n].clone().npu()
    lens = ints((n + 2,), 20000, 5, dtype=torch.int32)
    initial = ints((n + 2, 3), vocab + 30, -1)
    seed = ints((n + 2,), 3) == 1
    ids = ints((4 * n,), vocab + 10, -1)
    ids[0] = -1
    ids[-1] = vocab + 5
    ids[4] = vocab + 1
    snap = ints((n, 4), vocab + 1, -1)
    pos = (lens.cpu()[slots.cpu()].long() - torch.arange(n) % 2).npu()
    reset = ints((n,), 2)
    ends = torch.arange(4, n * 4 + 1, 4, dtype=torch.int64).npu()
    prev = torch.empty((4 * n, 3), device="npu", dtype=torch.long)
    pref = prev[:n].clone()
    mask = torch.empty((4 * n,), device="npu", dtype=torch.bool)
    bounded = torch.empty_like(ids)
    hashes = ints((n * 4, 2, 24))

    def prepare(flag):
        monkeypatch.setattr(ng, "_FUSE_VERIFY4", flag)
        ng.prepare_ngram_inputs(
            snap,
            pos,
            reset,
            slots,
            lens,
            ends,
            initial,
            seed,
            ids,
            prev,
            mask,
            pref,
            hashes,
            n * 4,
            vocab,
            4,
            hp,
            bounded_ids=bounded,
        )
        return prev, pref, mask, bounded, hashes

    expected = tuple(x.clone() for x in prepare(False))
    for x, y in zip(expected, prepare(True), strict=True):
        assert torch.equal(x, y)
    for ragged in (False, True):
        lengths = (
            ints((n,), 5, dtype=torch.int32)
            if ragged
            else torch.full((n,), 4, dtype=torch.int32, device="npu")
        )
        accepted = torch.minimum(lengths, ints((n,), 5, dtype=torch.int32))

        def commit(enabled):
            monkeypatch.setattr(ng, "_FUSE_VERIFY4", enabled)
            tail, seeded, frontier = initial.clone(), seed.clone(), lens.clone()
            ng.commit_ngram_inputs(
                slots,
                lengths,
                accepted,
                bounded,
                prev,
                mask,
                pref,
                tail,
                seeded,
                frontier,
                0,
                n + 1,
            )
            return tail, seeded, frontier

        for x, y in zip(commit(False), commit(True), strict=True):
            assert torch.equal(x, y)


@pytest.mark.parametrize("bs", [8, 128])
def test_strided_draft_anchors_and_ties(bs, monkeypatch):
    torch.manual_seed(1217)
    n = 129280
    h = 256
    emb = torch.randn(n, h, device="npu", dtype=torch.bfloat16)
    proj = torch.randn_like(emb)

    base = torch.randn(3, bs, n, device="npu").transpose(0, 1)
    ids = torch.randint(n, (bs, 4), device="npu", dtype=torch.int32)
    ids[:3, 0] = torch.tensor([-1, n, 2**31 - 1], device="npu", dtype=torch.int32)

    def invoke(on, buf, result):
        monkeypatch.setenv("TOKENSPEED_DSV41_ASCEND_DECODE_FUSION", str(int(on)))
        dspark_block_greedy_ascend(
            buf, result[:, 0], emb, proj, 0, n, result[:, 1:], mutate_logits=True
        )
        return result

    for tie in (False, True):
        buf = [base.clone() for _ in range(2)]
        if tie:
            for t in buf:
                t.fill_(float("-inf"))
        ref = invoke(False, buf[0], ids.clone())
        out = invoke(True, buf[1], ids.clone())
        assert torch.equal(ref.cpu(), out.cpu())
        assert torch.equal(ids[:, 0].cpu(), out[:, 0].cpu())
        assert (buf[0] != buf[1]).sum().item() == 0
        if tie:
            assert (out[:, 1:] == 0).all().item()


def _index_inputs(cand):
    n, k = 32, 512
    cap = 2048
    rows = n // 4
    cols = 16384
    val = torch.randn(n, k)
    ids = torch.arange(k, dtype=torch.int32).repeat(n, 1) * (16 if cand else 100)
    blocks = torch.arange(cap, dtype=torch.int32).repeat(n, 1) * 4
    cc = torch.full((n,), cap * 8, dtype=torch.int32)
    pos = torch.full((n,), 131072, dtype=torch.long)
    req = torch.arange(n, dtype=torch.int32) // 4
    table = torch.randint(1, 65536, (rows, cols), dtype=torch.int32)
    val[1, ::3] = -float("inf")
    val[2, :] = -float("inf")
    ids[3, 1::2] = -1
    cc[4:7] = torch.tensor([0, 1, k])
    pos[7:11] = torch.tensor([-1, 0, 129, 2**33])
    req[11:13] = torch.tensor([rows, -1])
    table[4, ::2] = 0
    table[5, ::3] = 65536
    ids[28, ::5] = -1
    val[29, ::7] = -float("inf")
    if not cand:
        ids[26, :] = cols * 64 + 1
    return [x.npu() for x in (val, ids, blocks, cc, pos, req, table)], cand


def _map_slots(args, fast):
    (val, ids, blocks, cc, pos, req, table), cand = args
    n, k = val.shape
    dst = torch.empty_like(ids)
    cnt = torch.empty_like(cc)
    slots = torch.empty_like(ids)
    empty = torch.empty_like(cc)
    picks[(n,)](
        val,
        ids,
        dst,
        cnt,
        n,
        k,
        k,
        k,
        k,
        k,
        blocks,
        cc,
        blocks.size(1),
        slots,
        pos,
        req,
        table,
        *table.shape,
        *table.stride(),
        1,
        1,
        65536,
        empty,
        RATIO=2,
        HAS_CAND=cand,
        HAS_SLOTS=True,
        UNIT_T1=True,
        HAS_EMPTY_BC=not cand,
        FULL_WIDTH=fast
    )
    return (dst, cnt, slots) if cand else (dst, cnt, slots, empty)


@pytest.mark.parametrize("candidate", [True, False])
def test_full_width_index_map_and_invalid_pages(candidate):
    torch.manual_seed(1801)
    args = _index_inputs(candidate)
    for ref, fused in zip(_map_slots(args, False), _map_slots(args, True), strict=True):
        assert torch.equal(ref, fused)
