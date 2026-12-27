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


"""The gfx950 one-launch exchange and merge of DCP partials on eight GPUs.

Its contract is the bits of the three launches it replaces: the records
dispatch, an all-to-all and ``combine_dcp_attention_partials``, over the eight
ranks' partials and over a ninth of the rank's own. A NaN equals a NaN; its
payload is free.
"""

import math
import socket
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import is_cdna4

pytestmark = pytest.mark.skipif(not is_cdna4(), reason="gfx950 only")

WORLD, HEADS, LATENT = 8, 8, 512
MAX_ROWS = 128
# Up and down, so that the program count changes between calls.
ROWS = (1, 4, 61, 64, 96, 128, 127, 64, 5, 1)
LATE_RANK = 3
TIMEOUT_S = 6


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _inputs(rows, seed, device):
    """Every rank's partials and LSEs, the same on all ranks.

    They hold empty sources (both infinities) with NaN partials under them, a
    NaN LSE, a NaN and an infinite partial under finite LSEs, negative zeros, a
    row without any source and LSEs so far apart that a weight underflows.
    """
    g = torch.Generator(device=device).manual_seed(seed)
    xs, lses = [], []
    # The ninth holds the partials that each rank keeps, for all heads.
    for rank in range(WORLD + 1):
        x = torch.randn((rows, WORLD * HEADS, LATENT), generator=g, device=device)
        lse = torch.randn((rows, WORLD * HEADS), generator=g, device=device) * 3
        draw = torch.rand(lse.shape, generator=g, device=device)
        lse[draw < 0.10] = -math.inf
        lse[(draw >= 0.10) & (draw < 0.15)] = math.inf
        x[draw < 0.03] = math.nan
        x[(draw >= 0.20) & (draw < 0.25)] = -0.0
        lse[(draw >= 0.25) & (draw < 0.30)] = -200.0
        x[(draw >= 0.30) & (draw < 0.31), 7] = math.nan
        x[(draw >= 0.31) & (draw < 0.32), 8] = math.inf
        if rows > 2:
            lse[1] = -math.inf
            lse[2, rank::16] = math.nan
        xs.append(x.bfloat16())
        lses.append(lse)
    return xs, lses


def _operands(xs, lses, rank, ninth):
    """What ``rank`` passes to the merge."""
    own = slice(rank * HEADS, (rank + 1) * HEADS)
    local_partial = (xs[WORLD][:, own], lses[WORLD][:, own]) if ninth else None
    return xs[rank], lses[rank], local_partial


def _three_launches(xs, lses, rank, ninth):
    """What the dispatch, an all-to-all and the combine give ``rank``."""
    from tokenspeed_kernel.ops.attention.mla._triton.dcp import (
        combine_dcp_attention_partials,
        dispatch_dcp_attention_partials,
    )

    received = torch.stack(
        [
            dispatch_dcp_attention_partials(x, lse, degree=WORLD)[rank]
            for x, lse in zip(xs[: WORLD + ninth], lses)
        ]
    )
    return combine_dcp_attention_partials(
        received,
        head_dim=LATENT,
        partial_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        sink=None,
    )


def _same(got, want):
    bits = got.view(torch.int16) == want.view(torch.int16)
    return bool((bits | (got.isnan() & want.isnan())).all())


def _padded(x, lse):
    """The operands as a decode core with padded heads returns them, the LSEs
    from an odd word on."""
    rows = x.shape[0]
    wide = x.new_full((rows, WORLD * HEADS + 16, LATENT), math.nan)
    wide[:, : WORLD * HEADS] = x
    return wide[:, : WORLD * HEADS], _odd(lse)


def _odd(lse):
    """``lse`` one word past a 16-byte run, which must not compile again."""
    wide = lse.new_full((lse.shape[0], lse.shape[1] + 16), math.nan)
    wide[:, 1 : 1 + lse.shape[1]] = lse
    return wide[:, 1 : 1 + lse.shape[1]]


def _worker(rank, port, errors):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=90),
    )
    try:
        from tokenspeed_kernel.ops.attention.mla.gluon import create_dcp_partials_merge
        from tokenspeed_kernel_amd.ops.gfx950.attention.mla.dcp_merge import (
            _control_bytes,
            gluon_mla_dcp_merge_gfx950,
        )

        merges = [
            create_dcp_partials_merge(
                dist.group.WORLD,
                device,
                heads=HEADS,
                latent=LATENT,
                rows=MAX_ROWS,
                timeout_ns=TIMEOUT_S * 10**9,
            )
            for _ in range(2)
        ]
        # Another width, or a slot that int32 offsets do not span.
        for latent, rows in ((256, 1), (LATENT, 2**15)):
            assert create_dcp_partials_merge(dist.group.WORLD, device, heads=HEADS, latent=latent, rows=rows, timeout_ns=1) is None  # fmt: skip
        # One binary without and one with a local partial, and no more at the end.
        binaries = gluon_mla_dcp_merge_gfx950.device_caches[rank][0]
        assert len(binaries) == 2, len(binaries)

        def check(tag, got, want):
            if not _same(got, want):
                wrong = (got.view(torch.int16) != want.view(torch.int16)).sum()
                errors[f"{rank} {tag}"] = f"{int(wrong)} values differ"

        # Eager calls, the two buffers in turn, one rank late in each second.
        for index, rows in enumerate(ROWS):
            xs, lses = _inputs(rows, 100 + index, device)
            for ninth in (False, True):
                want = _three_launches(xs, lses, rank, ninth)
                x, lse, local_partial = _operands(xs, lses, rank, ninth)
                for turn, merge in enumerate(merges * 2):
                    if turn % 2 and rank == LATE_RANK:
                        torch.cuda._sleep(2_000_000)
                    got = merge.merge(x, lse, local_partial)
                    check(f"rows {rows} ninth {ninth} call {turn}", got, want)
                if ninth:
                    local_partial = (local_partial[0], _odd(local_partial[1]))
                got = merges[0].merge(*_padded(x, lse), local_partial)
                check(f"rows {rows} ninth {ninth} padded", got, want)

        # A rank that comes late, but within the limit, changes no bit.
        xs, lses = _inputs(64, 4000, device)
        want = _three_launches(xs, lses, rank, True)
        torch.cuda.synchronize()
        dist.barrier()
        if rank == LATE_RANK:
            time.sleep(TIMEOUT_S / 2)
        got = merges[0].merge(*_operands(xs, lses, rank, True))
        check("half the limit late", got, want)

        # Two graphs of other row counts share one buffer, replayed in turn on
        # new inputs: back-to-back calls, no host work between them. Every
        # second call has the ninth source.
        calls = 6
        graphs = []
        for rows in (128, 12):
            x = torch.empty(
                (calls, rows, WORLD * HEADS, LATENT),
                dtype=torch.bfloat16,
                device=device,
            )
            lse = torch.empty((calls, rows, WORLD * HEADS), device=device)
            local = torch.empty(
                (calls, rows, HEADS, LATENT), dtype=torch.bfloat16, device=device
            )
            local_lse = torch.empty((calls, rows, HEADS), device=device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outs = [
                    merges[0].merge(
                        x[i], lse[i], (local[i], local_lse[i]) if i % 2 else None
                    )
                    for i in range(calls)
                ]
            graphs.append((rows, (x, lse, local, local_lse), outs, graph))
        for replay in range(4):
            wants = []
            for rows, (x, lse, local, local_lse), outs, _ in graphs:
                for i in range(calls):
                    xs, lses = _inputs(rows, 1000 * replay + 10 * i + rows, device)
                    want = _three_launches(xs, lses, rank, i % 2 == 1)
                    wants.append((outs[i], want))
                    x[i], lse[i], own = _operands(xs, lses, rank, True)
                    local[i], local_lse[i] = own
            torch.cuda.synchronize()
            dist.barrier()
            if replay % 2 and rank == LATE_RANK:
                torch.cuda._sleep(2_000_000)
            for *_, graph in graphs:
                graph.replay()
            for i, (got, want) in enumerate(wants):
                check(f"replay {replay} call {i}", got, want)

        # The int32 call number wraps at every program's third call; the programs
        # past 12 rows run in every second call only. Each call has new records
        # and a late rank, so a wait that ends too soon merges old ones.
        control = merges[1].peers.bytes[: _control_bytes(MAX_ROWS * HEADS)]
        batches = [
            (_inputs(rows, 5000 + i, device), i % 4 > 1)
            for i, rows in enumerate((128, 12) * 3)
        ]
        wants = [_three_launches(*batch, rank, ninth) for batch, ninth in batches]
        torch.cuda.synchronize()
        dist.barrier()
        control.view(torch.int32).fill_(2**31 - 3)
        torch.cuda.synchronize()
        dist.barrier()
        gots = []
        for batch, ninth in batches:
            if rank == LATE_RANK:
                torch.cuda._sleep(2_000_000)
            gots.append(merges[1].merge(*_operands(*batch, rank, ninth)))
        for i, (got, want) in enumerate(zip(gots, wants)):
            check(f"wrap call {i}", got, want)
        assert len(binaries) == 2, len(binaries)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_dcp_partials_merge_eight_ranks():
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} GPUs")
    errors = mp.Manager().dict()
    mp.spawn(_worker, args=(_free_port(), errors), nprocs=WORLD, join=True)
    assert not errors, "\n".join(
        f"{k}: {v}" for k, v in sorted(errors.items(), key=str)
    )


def _lonely_worker(rank, port, started, done):
    """One call that ``LATE_RANK`` never makes."""
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD
    )
    from tokenspeed_kernel.ops.attention.mla.gluon import create_dcp_partials_merge

    merge = create_dcp_partials_merge(
        dist.group.WORLD,
        device,
        heads=HEADS,
        latent=LATENT,
        rows=4,
        timeout_ns=TIMEOUT_S * 10**9,
    )
    xs, lses = _inputs(4, 1, device)
    torch.cuda.synchronize()
    dist.barrier()
    if rank == LATE_RANK:
        done.wait()
        return
    started[rank] = time.monotonic()
    merge.merge(*_operands(xs, lses, rank, False))
    torch.cuda.synchronize()


def test_a_missing_rank_ends_its_peers_in_time():
    """The peers of a rank that never calls stop at the limit; none hangs."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} GPUs")
    context = mp.get_context("spawn")
    port, started, done = _free_port(), context.Array("d", WORLD), context.Event()
    ranks = [
        context.Process(target=_lonely_worker, args=(rank, port, started, done))
        for rank in range(WORLD)
    ]
    ended = {}
    try:
        for process in ranks:
            process.start()
        limit = time.monotonic() + 240
        while len(ended) < WORLD - 1 and time.monotonic() < limit:
            for rank, process in enumerate(ranks):
                if rank not in ended and process.exitcode is not None:
                    ended[rank] = time.monotonic()
            time.sleep(0.05)
        codes = [process.exitcode for process in ranks]
    finally:
        done.set()
        for process in ranks:
            process.join(30)
            if process.is_alive():
                process.kill()
    peers = [rank for rank in range(WORLD) if rank != LATE_RANK]
    # The illegal memory access raises in the next runtime call.
    assert all(codes[rank] for rank in peers), codes
    waited = [ended[rank] - started[rank] for rank in peers]
    assert all(TIMEOUT_S <= wait < TIMEOUT_S + 20 for wait in waited), waited
