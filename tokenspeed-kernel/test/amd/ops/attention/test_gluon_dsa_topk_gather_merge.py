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

"""GFX950 top-k gather-merge: eight KVP ranks, emulated in one launch on one
GPU and on eight GPUs through the Iris heap, select bit for bit each rank's
owned share that the owned selection gives over the fully gathered scores,
back to back."""

from __future__ import annotations

import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD GFX950 is required for the Gluon top-k gather-merge",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.attention.dsa import (  # isort: skip
    dsa_select_owned_candidates,
)
from tokenspeed_kernel.ops.communication._iris.all_reduce import (  # isort: skip
    iris_arch_policy,
)
from tokenspeed_kernel.ops.kvcache.triton_cache_placement import (  # isort: skip
    virtual_slots_to_local,
)
from tokenspeed_kernel_amd._triton import gl, gluon  # isort: skip
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.topk_gather_merge import (  # isort: skip
    PACKET_KEYS,
    gluon_dsa_topk_gather_merge_gfx950,
    mailbox_words,
    packet_cut,
    packets_cover_topk,
    rider_capacity,
    topk_gather_merge_row,
)

DEGREE, TOPK = 8, 2048
# K3.1's cache geometry: 64-token index pages inside 128-token cache blocks,
# block ``b`` on rank ``(b - 1) % degree``.
PAGE, BLOCK = 64, 128
# Every emulated rank's programs stay resident together on one GPU.
MAX_ROWS = 32
BANDS = (
    "uniform",
    "tied",
    "narrow",
    "single",
    "skewed",
    "special",
    "crowded",
    "graded",
    "outlier",
)
# A rank's FP8 decode query row at KVP8: 12 heads of 576 bytes; mailboxes
# hold BF16 ones.
RIDER, RIDER_CAPACITY = 12 * 576, 12 * 576 * 2


@gluon.jit
def _emulated_ranks_kernel(
    scores,
    positions,
    local_page_tables,
    query_requests,
    slots,
    counts,
    mailboxes,
    calls,
    heaps,
    riders,
    gathered,
    rows,
    table_stride,
    table_rank_stride,
    MAILBOX_WORDS: gl.constexpr,
    PAGE: gl.constexpr,
    MAX_ROWS: gl.constexpr,
    RIDER_WORDS: gl.constexpr,
    RIDER_CAPACITY: gl.constexpr,
    WAIT_STORES: gl.constexpr,
):
    # Dispatch peers for a row together so emulation needs only one
    # row's programs resident at once, even for a two-plane launch.
    pid = gl.program_id(1) * gl.num_programs(0) + gl.program_id(0)
    rank = pid % len(heaps)
    row = pid // len(heaps) % gl.num_programs(0)
    plane = rows * 2048
    for r in gl.static_range(len(heaps)):
        if rank == r:
            topk_gather_merge_row(
                row,
                scores + r * plane,
                positions + r * plane,
                local_page_tables + r * table_rank_stride,
                query_requests,
                slots + r * plane,
                counts + r * rows,
                mailboxes + r * MAILBOX_WORDS,
                calls + 2 * r,
                heaps,
                riders + r * rows * RIDER_WORDS,
                gathered + r * len(heaps) * rows * RIDER_WORDS,
                2048,
                2048,
                table_stride,
                RIDER_WORDS,
                r,
                PAGE,
                MAX_ROWS,
                RIDER_WORDS,
                2048,
                RIDER_CAPACITY,
                ".wt",
                WAIT_STORES,
            )


class _EmulatedRanks:
    """Eight ranks' mailboxes in one buffer, rank ``r``'s heap at its own."""

    def __init__(self):
        self.words = mailbox_words(MAX_ROWS, DEGREE, RIDER_CAPACITY)
        self.mailboxes = torch.zeros(
            (DEGREE, self.words), device="cuda", dtype=torch.int32
        )
        self.calls = torch.zeros((DEGREE, 2), device="cuda", dtype=torch.int32)
        self.heaps = tuple(
            self.mailboxes.data_ptr() + 4 * self.words * r for r in range(DEGREE)
        )

    def run(self, tables, positions, scores, requests, slots, counts, riders=None):
        """Every rank's selection into ``slots`` and ``counts``; with
        ``riders`` (uint8 ``[ranks, rows, width]``), every rank's gathered
        riders, ``[ranks, ranks, rows, width]``."""
        rows = scores.shape[1]
        width = 0 if riders is None else riders.shape[2]
        gathered = torch.zeros(
            (DEGREE, DEGREE, rows, width), device="cuda", dtype=torch.uint8
        )
        _emulated_ranks_kernel[(rows, DEGREE * (2 if width else 1))](
            scores,
            positions,
            tables,
            requests,
            slots,
            counts,
            self.mailboxes,
            self.calls,
            self.heaps,
            self.mailboxes if riders is None else riders.view(torch.int32),
            self.mailboxes if riders is None else gathered.view(torch.int32),
            rows,
            tables.stride(1),
            tables.stride(0),
            MAILBOX_WORDS=self.words,
            PAGE=PAGE,
            MAX_ROWS=MAX_ROWS,
            RIDER_WORDS=width // 4,
            RIDER_CAPACITY=rider_capacity(RIDER_CAPACITY),
            WAIT_STORES=iris_arch_policy().wait_stores,
            num_warps=8,
        )
        return gathered


def _candidates(rows: int, q_len: int, band: str, seed: int):
    """A virtual index-page table, every rank's local pages and candidates
    on pages it owns: positions ``[degree, rows, topk]`` (``-1`` invalid)
    and scores (``-inf`` invalid), with short and empty rows."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    requests = -(-rows // q_len)
    blocks_per_request = 24 * DEGREE
    virtual_blocks = requests * blocks_per_request + 1
    blocks = 1 + torch.randperm(
        virtual_blocks - 1, device="cuda", generator=generator
    ).view(requests, blocks_per_request)
    pages_per_block = BLOCK // PAGE
    table = blocks.unsqueeze(-1) * pages_per_block + torch.arange(
        pages_per_block, device="cuda"
    )
    table = table.view(requests, -1).int()
    owner = (table // pages_per_block - 1) % DEGREE
    positions = torch.full((DEGREE, rows, TOPK), -1, device="cuda", dtype=torch.int32)
    for source in range(DEGREE):
        for row in range(rows):
            pages = (owner[row // q_len] == source).nonzero().flatten()
            tokens = pages.unsqueeze(1) * PAGE + torch.arange(PAGE, device="cuda")
            tokens = tokens.flatten()
            pick = torch.randperm(tokens.numel(), device="cuda", generator=generator)
            pick = tokens[pick[:TOPK]]
            positions[source, row, : pick.numel()] = pick.int()
    scores = torch.rand((DEGREE, rows, TOPK), device="cuda", generator=generator)
    if band == "tied":
        # The cutoff falls inside a tied group that spans the ranks.
        scores = torch.randint(
            0, 8, scores.shape, device="cuda", generator=generator
        ).float()
    elif band == "narrow":
        # Scores sharing their sign, exponent and leading mantissa bits.
        scores = 5 + scores * 1e-3
    elif band == "single":
        scores = torch.full_like(scores, 2.5)
    elif band == "skewed":
        # One rank holds most of the global top-k: the whole-row round.
        scores[1] += 100.0
    elif band == "crowded":
        # Most scores below zero, the best ones above: near zero a bucket of
        # distances past a rank's best key spans whole float octaves.
        scores = torch.randn(scores.shape, device="cuda", generator=generator) - 2
    elif band == "graded":
        # Scores on a 1/64 grid: a few keys tie at the k-th score, which the
        # k-th search ranks in its short list.
        scores = (
            torch.randn(scores.shape, device="cuda", generator=generator) * 256
        ).round() / 64
    elif band == "outlier":
        # One far score in each rank's row crowds the rest into a few of the
        # cut's linear buckets, which its second pass splits.
        scores[..., 0] = 1000.0
    elif band == "special":
        scores = torch.randn(scores.shape, device="cuda", generator=generator) * 4
        special = torch.tensor(
            [0.0, -0.0, torch.inf, torch.nan, -1e-30, 1e-30], device="cuda"
        )
        where = torch.rand(scores.shape, device="cuda", generator=generator) < 0.05
        scores = torch.where(
            where,
            special[
                torch.randint(
                    0, special.numel(), scores.shape, device="cuda", generator=generator
                )
            ],
            scores,
        )
    if rows > 1:
        # A short history: fewer valid candidates in all than topk.
        positions[:, 1, TOPK // (2 * DEGREE) :] = -1
    if rows > 2:
        # A request step whose history no rank owns.
        positions[:, 2] = -1
    if rows > 3:
        # Candidates live on only some ranks.
        positions[DEGREE // 2 :, 3, 100:] = -1
    scores[positions < 0] = -torch.inf
    tables = []
    for rank in range(DEGREE):
        slots, owned = virtual_slots_to_local(
            table.long() * PAGE,
            rows_per_page=BLOCK,
            virtual_block_count=virtual_blocks,
            degree=DEGREE,
            rank=rank,
        )
        tables.append(torch.where(owned, slots // PAGE, -1).int())
    requests = (torch.arange(rows, device="cuda") // q_len).int()
    return torch.stack(tables), positions, scores, requests


def _owned_shares(tables, positions, scores, requests):
    """Every rank's selection the gathered path makes today."""
    return [
        dsa_select_owned_candidates(
            scores,
            positions[rank].contiguous(),
            tables[rank],
            requests,
            rank=rank,
            topk=TOPK,
            page_size=PAGE,
            solution="gluon",
        )
        for rank in range(DEGREE)
    ]


def _assert_shares(slots, counts, expected):
    for rank, (want_slots, want_counts) in enumerate(expected):
        torch.testing.assert_close(counts[rank], want_counts, atol=0, rtol=0)
        torch.testing.assert_close(slots[rank], want_slots, atol=0, rtol=0)


def _riders(rows: int, width: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randint(
        0,
        256,
        (DEGREE, rows, width),
        device="cuda",
        dtype=torch.uint8,
        generator=generator,
    )


def _assert_riders(gathered, riders):
    for rank in range(DEGREE):
        assert torch.equal(gathered[rank], riders), f"rank {rank}'s riders"


# Each row selects in its own programs, so every band and row count appears
# once, with and without riders, rather than crossed.
@pytest.mark.parametrize(
    "band,rows,rider",
    [
        ("uniform", 1, 0),
        ("tied", 6, RIDER),
        ("narrow", 12, 0),
        ("single", 24, RIDER),
        ("uniform", 6, 4),
        ("single", 12, RIDER - 4),
        ("skewed", 32, 0),
        ("special", 24, 0),
        ("crowded", 18, RIDER),
        ("uniform", 32, RIDER),
        ("graded", 12, 0),
        ("outlier", 6, RIDER),
    ],
)
def test_gather_merge_selects_each_ranks_owned_share(band, rows, rider):
    q_len = 6 if rows % 6 == 0 else 1
    ranks = _EmulatedRanks()
    # Back to back: the second call pushes into the other mailbox stage, the
    # third into the first again, which the first call restored.
    for call in range(3):
        seed = 1000 * call + 10 * rows + BANDS.index(band)
        tables, positions, scores, requests = _candidates(rows, q_len, band, seed)
        riders = _riders(rows, rider, seed) if rider else None
        slots = torch.full((DEGREE, rows, TOPK), 7, device="cuda", dtype=torch.int32)
        counts = torch.full((DEGREE, rows), 7, device="cuda", dtype=torch.int32)
        gathered = ranks.run(tables, positions, scores, requests, slots, counts, riders)
        _assert_shares(
            slots, counts, _owned_shares(tables, positions, scores, requests)
        )
        if rider:
            _assert_riders(gathered, riders)
    assert (ranks.calls[:, 0] == 3).all() and (ranks.calls[:, 1] == 0).all()
    # Every key word is restored; riders need no empty value.
    rows_words = ranks.mailboxes.view(DEGREE, 2, MAX_ROWS, DEGREE, -1)
    assert not rows_words[..., : -rider_capacity(RIDER_CAPACITY)].any()


@gluon.jit
def _packet_cut_kernel(keys, pushed, BLOCK: gl.constexpr):
    NUM_WARPS: gl.constexpr = gl.num_warps()
    plane_layout: gl.constexpr = gl.BlockedLayout(
        [2048 // (64 * NUM_WARPS)], [64], [NUM_WARPS], [0]
    )
    word_layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    histogram = gl.allocate_shared_memory(
        gl.int32,
        [2048],
        gl.PaddedSharedLayout.with_identity_for([[2048, 1]], [2048], [0]),
        gl.zeros([2048], gl.int32, layout=plane_layout),
    )
    pick = gl.allocate_shared_memory(
        gl.int32,
        [1],
        gl.SwizzledSharedLayout(1, 1, 1, [0]),
        gl.zeros([1], gl.int32, layout=word_layout),
    )
    local = gl.arange(0, 2048, layout=plane_layout)
    row = gl.program_id(0) * 2048
    own = gl.load(keys + row + local).to(gl.uint32, bitcast=True)
    live = own != 0xFFFFFFFF
    taken = packet_cut(
        own,
        live,
        gl.sum(live.to(gl.int32), axis=0),
        # +inf's key, 0x007FFFFF, is the largest that is not finite.
        gl.min(gl.where(own > 0x007FFFFF, own, 0xFFFFFFFF), axis=0),
        gl.max(gl.where(live, own, 0), axis=0),
        histogram,
        pick,
        BLOCK,
    )
    gl.store(pushed + row + local, taken.to(gl.int8))


def _keys(scores: torch.Tensor) -> torch.Tensor:
    """The merge's int32 keys: unsigned, smaller for larger scores, both
    zeros alike, NaN and ``-inf`` 0xFFFFFFFF."""
    bits = scores.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    bits = torch.where(bits == 0x80000000, 0, bits)
    keys = bits ^ torch.where(bits >= 0x80000000, 0, 0x7FFFFFFF)
    live = (scores == scores) & (scores != -torch.inf)
    keys = torch.where(live, keys, 0xFFFFFFFF)
    return torch.where(keys >= 1 << 31, keys - (1 << 32), keys).int()


@pytest.mark.parametrize(
    "band", ["uniform", "tied", "special", "skewed", "crowded", "graded", "outlier"]
)
def test_packets_hold_every_key_ahead_of_the_cut(band):
    rows = 24
    _, _, scores, _ = _candidates(rows, 6, band, seed=BANDS.index(band))
    pushed = torch.empty(scores.shape, device="cuda", dtype=torch.int8)
    _packet_cut_kernel[(DEGREE * rows,)](
        _keys(scores), pushed, BLOCK=PACKET_KEYS, num_warps=8
    )
    pushed = pushed.bool()
    live = (scores == scores) & (scores != -torch.inf)
    # A rank's cut is the best score it does not push.
    cut = torch.where(live & ~pushed, scores, -torch.inf).amax(-1, keepdim=True)
    assert torch.equal(pushed, live & (scores > cut))
    assert (pushed.sum(-1) <= PACKET_KEYS).all()
    if band in ("uniform", "crowded", "graded", "outlier"):
        # Rows 4 on hold full planes on every rank, each with about an
        # eighth of the top-k: the keys above the highest cut, which every
        # rank pushed, hold the k-th score, so no row takes the whole-row
        # round.
        covered = (live & (scores > cut.amax(0, keepdim=True))).sum((0, 2))
        assert (covered[4:] >= TOPK).all(), covered


def test_packets_cover_the_top_k_on_eight_ranks_only():
    # Fewer ranks' packets hold too few keys for the top-2048, so their long
    # rows would all take the whole-row round.
    assert packets_cover_topk(ranks=8, topk=TOPK)
    assert not packets_cover_topk(ranks=4, topk=TOPK)
    assert not packets_cover_topk(ranks=2, topk=TOPK)
    assert packets_cover_topk(ranks=4, topk=4 * PACKET_KEYS)
    assert not packets_cover_topk(ranks=4, topk=4 * PACKET_KEYS + 1)


# K3.1's decode rows: 1-8 requests of one row, then 6-row verify windows up
# to c48.
SERVED_ROWS = (1, 6, 12, 48, 72, 96, 192, 288)


def _ranks_worker(rank: int, port: int) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=DEGREE,
        timeout=timedelta(seconds=300),
    )
    group = dist.new_group(backend="nccl", timeout=timedelta(seconds=300))
    from tokenspeed_kernel.ops.communication._iris import (
        IrisGroup,
        get_or_create_context,
    )
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.topk_merge import (
        IrisTopkGatherMerge,
    )

    max_rows = max(SERVED_ROWS)
    ctx = get_or_create_context(heap_size=1 << 29)
    peers = IrisGroup(ctx, group, rank, device)
    merge = IrisTopkGatherMerge(peers, max_rows, RIDER_CAPACITY)
    peers.finish_prepare()

    def merged(tables, positions, scores, requests, riders=None, first=0):
        # A mixed batch's decode rows follow its `first` prefill rows.
        rows = scores.shape[1]
        out = torch.full((first + rows, TOPK), 7, device=device, dtype=torch.int32)
        lens = torch.full((first + rows,), 7, device=device, dtype=torch.int32)
        gathered = None if riders is None else torch.zeros_like(riders)
        merge.select(
            scores[rank].contiguous(),
            positions[rank].contiguous(),
            tables[rank],
            requests,
            page_size=PAGE,
            out=out[first:],
            lens_out=lens[first:],
            rider=None if riders is None else riders[rank],
            gathered_rider=gathered,
        )
        return out[first:], lens[first:], gathered

    def assert_same(actual, expected, riders=None):
        torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)
        torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
        if riders is not None:
            assert torch.equal(actual[2], riders)

    # Every served row count, the score bands in turn; a slow rank makes its
    # peers wait.
    for index, rows in enumerate(SERVED_ROWS):
        assert merge.serves(rows, TOPK, 0)
        q_len = 6 if rows % 6 == 0 else 1
        band = BANDS[index % len(BANDS)]
        inputs = _candidates(rows, q_len, band, seed=rows)
        # Every other row count with its query riding along.
        riders = _riders(rows, RIDER, rows) if index % 2 else None
        expected = _owned_shares(*inputs)[rank]
        torch.cuda.synchronize()
        dist.barrier()
        if rank == 3:
            torch.cuda._sleep(2_000_000)
        assert_same(merged(*inputs, riders), expected, riders)
        torch.cuda.synchronize()
        dist.barrier()
    assert merge.serves(max_rows, TOPK, RIDER_CAPACITY)
    assert not merge.serves(max_rows + 1, TOPK, 0) and not merge.serves(1, 1024, 0)
    assert not merge.serves(1, TOPK, RIDER_CAPACITY + 4)

    # Back to back, as consecutive DSA layers: a slow rank's peers run ahead
    # by one call at most, into the other mailbox stage.
    calls = []
    for call in range(24):
        rows = SERVED_ROWS[call % len(SERVED_ROWS)]
        q_len = 6 if rows % 6 == 0 else 1
        band = BANDS[call % len(BANDS)]
        inputs = _candidates(rows, q_len, band, seed=500 + call)
        riders = _riders(rows, RIDER, 500 + call) if call % 2 else None
        calls.append((inputs, riders, _owned_shares(*inputs)[rank]))
    torch.cuda.synchronize()
    dist.barrier()
    results = []
    # Rows at any offset of the caller's buffers reuse the binary served above.
    with assert_no_triton_compile(gluon_dsa_topk_gather_merge_gfx950):
        for call, (inputs, riders, _) in enumerate(calls):
            if rank == 5 and call % 3 == 1:
                torch.cuda._sleep(500_000)
            results.append(merged(*inputs, riders, first=call % 4))
    torch.cuda.synchronize()
    for result, (_, riders, expected) in zip(results, calls):
        assert_same(result, expected, riders)
    dist.barrier()
    keys = merge.mailbox.view(2, max_rows, DEGREE, -1)
    assert not keys[..., : -rider_capacity(RIDER_CAPACITY)].any()
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="requires eight GPUs")
def test_gather_merge_on_eight_ranks_matches_the_gathered_selection():
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    mp.spawn(_ranks_worker, args=(port,), nprocs=DEGREE, join=True)
