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

"""Verify the fused K3 decode MoE tail on one tray of four CDNA5 GPUs.

TP8 puts ranks 0-3 on one four-GPU tray and ranks 4-7 on the other. Here
ranks 0-3 run on real GPUs, their mailboxes mapped to each other through the
Iris heap, and ranks 4-7 are stand-ins: on every real rank their mailboxes are
local buffers that receive its pushes, and their partials are written into its
mailbox ahead of each call. Every wait is bounded, so a missing push fails the
check instead of holding the GPUs.
"""

import ctypes
import faulthandler
import os
import time
import traceback
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from iris_dist_utils import get_open_port
from tokenspeed_kernel._triton import gl, gluon
from tokenspeed_kernel.platform import ArchVersion
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required", allow_module_level=True)

_LATENT = 3584
_HIDDEN = 7168
_EPS = 1e-6
_WORLD = 8
_REAL = 4
_MAX_NUMEL = 8 * (_LATENT + _HIDDEN)
# 167 ms of the 100 MHz realtime clock: a missing peer fails the test, not the GPU.
_TIMEOUT_TICKS = 1 << 24
_ROW_COUNTS = (4, 1, 8, 3, 8, 2)
_LAYER_ROWS = (4, 3, 8, 1, 2, 8, 6, 5)
# A late rank's delay in a captured layer: 1 ms of the realtime clock.
_LATE_TICKS = 100_000


@gluon.jit
def _now():
    # asm: Gluon has no clock op.
    return gl.inline_asm(
        "s_sendmsg_rtn_b64 $0, sendmsg(MSG_RTN_GET_REALTIME)\ns_wait_kmcnt 0x0",
        "=s",
        [],
        gl.int64,
        is_pure=False,
    )


@gluon.jit
def _spin_kernel(ticks):
    start = _now()
    while _now() - start < ticks:
        pass


@pytest.fixture(autouse=True)
def _require_iris():
    pytest.importorskip("tokenspeed_kernel.ops.communication._iris")


def _peer_signal_store() -> str:
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_arch_policy,
    )

    return iris_arch_policy(ArchVersion(12, 5)).peer_signal_store


def _empty(mailbox):
    """Every 32-bit word of an empty Lamport slot is (0, negative zero)."""
    mailbox.view(torch.int16)[..., 0::2] = 0
    mailbox.view(torch.int16)[..., 1::2] = -32768
    return mailbox


def _weights(device):
    generator = torch.Generator().manual_seed(20261210)
    weight = (torch.randn((_HIDDEN, _LATENT), generator=generator) / 60).to(
        torch.bfloat16
    )
    norm_weight = (torch.rand((_LATENT,), generator=generator) + 0.5).to(torch.bfloat16)
    return weight.to(device), norm_weight.to(device)


def _inputs(rows, seed, device):
    """Every rank's partials and the prefix of one call, drawn on the host so
    that every real rank holds the same values."""
    generator = torch.Generator().manual_seed(seed)
    partials = torch.randn(
        (_WORLD, rows * (_LATENT + _HIDDEN)), generator=generator
    ).to(torch.bfloat16)
    partials[:, rows * _LATENT :] *= 0.1
    prefix = torch.randn((rows, _HIDDEN), generator=generator).to(torch.bfloat16)
    return partials.to(device), prefix.to(device)


def _rank_order_sum(partials):
    reduced = partials[0].float()
    for peer in range(1, _WORLD):
        reduced += partials[peer].float()
    return reduced.to(torch.bfloat16)


def _windows_match(windows, routed, norm_weight):
    """Window j stacks K tiles 2j and 2j + 1 of the norm-weighted rows."""
    rows = routed.shape[0]
    weighted = (routed.float() * norm_weight.float()).to(torch.bfloat16)
    tiles = weighted.cpu().view(rows, -1, 256).transpose(0, 1)
    windows = windows.cpu().view(-1, 2, 8, 256).flatten(0, 1)
    return torch.equal(windows[:, :rows], tiles)


def _as_accurate(result, routed, shared, prefix, weight, norm_weight):
    """At least as accurate as RMSNorm, the add3 projection and its additions
    against a float64 reference."""
    from tokenspeed_kernel.ops.gemm import kimi3_latent_projection_add3
    from tokenspeed_kernel.ops.layernorm.triton import rmsnorm

    normed = rmsnorm(routed, norm_weight, _EPS)
    ordinary = kimi3_latent_projection_add3(normed, weight, prefix, shared)
    x = routed.double()
    exact = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + _EPS)
    exact = (
        prefix.double()
        + shared.double()
        + (exact * norm_weight.double()) @ (weight.double().T)
    )
    error = (result.double() - exact).abs()
    reference = (ordinary.double() - exact).abs()
    return bool(
        error.square().mean().sqrt() <= reference.square().mean().sqrt() * 1.05
        and error.max() <= reference.max() * 1.25 + 1e-6
    )


class _TrayRank:
    """One real rank's K3FusedTail over the mailboxes of one tray.

    ``real`` maps every real rank to its mailbox address. Every other rank is
    a stand-in whose mailbox is a local buffer. With ``withhold`` this rank's
    pushes to the real peers land in a local buffer instead, so they never
    arrive.
    """

    def __init__(self, rank, mailbox, real, device, withhold=False):
        from tokenspeed_kernel.ops.communication._iris.kimi_k3.moetail_fused import (
            K3FusedTail,
        )

        self.rank = rank
        self.mailbox = mailbox
        self.stand_ins = {
            peer: _empty(torch.empty_like(mailbox))
            for peer in range(_WORLD)
            if peer not in real
        }
        drain = _empty(torch.empty_like(mailbox))
        regions = []
        for peer in range(_WORLD):
            if peer in self.stand_ins:
                regions.append(self.stand_ins[peer].data_ptr())
            elif withhold and peer != rank:
                regions.append(drain.data_ptr())
            else:
                regions.append(real[peer])
        self.drain = drain
        self.lamport = SimpleNamespace(
            peers=SimpleNamespace(rank=rank, world_size=_WORLD),
            mailbox=mailbox,
            epochs=torch.zeros(_MAX_NUMEL // 512, dtype=torch.int32, device=device),
            peer_mailboxes=tuple(regions),
            max_numel=_MAX_NUMEL,
            NUM_STAGES=3,
            can_run=lambda numel: 0 < numel <= _MAX_NUMEL and numel % 512 == 0,
        )
        self.tail = K3FusedTail(self.lamport, device)
        self.generations = torch.zeros(
            _MAX_NUMEL // 512, dtype=torch.int64, device=device
        )

    def stages(self, numel):
        """Each element's mailbox stage: its tile's epoch."""
        element = torch.arange(numel, device=self.mailbox.device)
        return element, self.lamport.epochs[element // 512].long()

    def write_ahead(self, partials, missing=()):
        """Leave the stand-ins' partials in this rank's mailbox at the stages
        of the coming call, as their pushes would."""
        element, stage = self.stages(partials.shape[1])
        for peer in self.stand_ins:
            if peer not in missing:
                self.mailbox[stage, peer, element] = partials[peer]

    def run(self, partials, prefix, rows, weight, norm_weight, compile_only=False):
        return self.tail.run(
            partials[self.rank],
            rows,
            prefix,
            weight,
            norm_weight,
            _EPS,
            peer_signal_store=_peer_signal_store(),
            timeout_ticks=_TIMEOUT_TICKS,
            compile_only=compile_only,
        )


def _upload(graph, stream):
    """Upload a captured graph before its first replay, so that no rank's
    first replay starts late by the upload while its peers wait."""
    hip = ctypes.CDLL("libamdhip64.so")
    status = hip.hipGraphUpload(
        ctypes.c_void_p(graph.raw_cuda_graph_exec()),
        ctypes.c_void_p(stream.cuda_stream),
    )
    assert status == 0, f"hipGraphUpload returned {status}"
    stream.synchronize()


def _tray_checks(tray, gather, barrier, late_rank):
    """One real rank's calls and checks. Every real rank runs the same calls
    and collectives, so failed checks are collected rather than raised.

    Peers wait for each other's pushes for at most the bound, so ranks meet
    at a barrier before every call that follows host work, and every kernel
    is compiled before the first call: a rank compiling or checking inside
    the protocol would leave its peers waiting past the bound."""
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.moetail_fused import (
        iris_k3moe_fused_tail,
    )

    device = tray.mailbox.device
    weight, norm_weight = _weights(device)
    sentinel = torch.tensor([0, -32768], dtype=torch.int16, device=device)
    problems = []

    def expect(ok, message):
        if not ok:
            problems.append(f"rank {tray.rank}: {message}")

    for rows in sorted(set(_ROW_COUNTS + _LAYER_ROWS)):
        tray.run(*_inputs(rows, 0, device), rows, weight, norm_weight, True)
    _spin_kernel[(1,)](1, num_warps=1)
    torch.cuda.synchronize()

    results = []
    for call, rows in enumerate(_ROW_COUNTS):
        partials, prefix = _inputs(rows, call, device)
        numel = partials.shape[1]
        element, stage = tray.stages(numel)
        barrier()
        tray.write_ahead(partials)
        result = tray.run(partials, prefix, rows, weight, norm_weight)
        torch.cuda.synchronize()
        failures = tray.tail.failures.item()
        expect(failures == 0, f"call {call}: {failures} bounded waits expired")
        reduced = _rank_order_sum(partials)
        routed = reduced[: rows * _LATENT].view(rows, _LATENT)
        shared = reduced[rows * _LATENT :].view(rows, _HIDDEN)
        expect(
            torch.equal(tray.tail.shared_rows[:rows], shared),
            f"call {call}: shared rows are not the rank-order sum",
        )
        expect(
            _windows_match(tray.tail.windows, routed, norm_weight),
            f"call {call}: routed rows are not the rank-order sum",
        )
        expect(
            _as_accurate(result, routed, shared, prefix, weight, norm_weight),
            f"call {call}: less accurate than RMSNorm and add3",
        )
        for peer, stand_in in tray.stand_ins.items():
            expect(
                torch.equal(stand_in[stage, tray.rank, element], partials[tray.rank]),
                f"call {call}: stand-in {peer} lacks this rank's partials",
            )
        for peer in range(_WORLD):
            if peer != tray.rank:
                consumed = tray.mailbox[stage, peer, element].view(torch.int16)
                consumed = consumed.view(-1, 2)
                expect(
                    torch.equal(consumed, sentinel.expand_as(consumed)),
                    f"call {call}: rank {peer}'s slot was not cleared",
                )
        tiles = numel // 512
        tray.generations[:tiles] = (tray.generations[:tiles] + 1) % 3
        expect(
            torch.equal(tray.lamport.epochs.long(), tray.generations),
            f"call {call}: tile epochs did not advance",
        )
        results.append(result.cpu())
    for call, replicas in enumerate(zip(*gather(results), strict=True)):
        expect(
            all(torch.equal(replica, replicas[0]) for replica in replicas),
            f"call {call}: real ranks hold different rows",
        )

    # Captured layers, one real rank late in each, replay without recompiling.
    layers = [
        _inputs(rows, 100 + layer, device) for layer, rows in enumerate(_LAYER_ROWS)
    ]
    expected = []
    barrier()
    for (partials, prefix), rows in zip(layers, _LAYER_ROWS, strict=True):
        tray.write_ahead(partials)
        expected.append(tray.run(partials, prefix, rows, weight, norm_weight).clone())
    torch.cuda.synchronize()
    eager_failures = tray.tail.failures.item()
    expect(eager_failures == 0, f"eager layers: {eager_failures} waits expired")
    snapshots = [torch.empty_like(oracle) for oracle in expected]
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), assert_no_triton_compile(iris_k3moe_fused_tail):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for layer, rows in enumerate(_LAYER_ROWS):
                partials, prefix = layers[layer]
                if tray.rank == late_rank(layer):
                    _spin_kernel[(1,)](_LATE_TICKS, num_warps=1)
                tray.write_ahead(partials)
                snapshots[layer].copy_(
                    tray.run(partials, prefix, rows, weight, norm_weight)
                )
    _upload(graph, stream)
    # A warm replay, then three more; each starts at a barrier.
    for replay in range(4):
        barrier()
        graph.replay()
        torch.cuda.synchronize()
        for layer, (snapshot, oracle) in enumerate(
            zip(snapshots, expected, strict=True)
        ):
            expect(
                torch.equal(snapshot, oracle),
                f"replay {replay}, layer {layer}: rows differ from the eager call",
            )
    failures = tray.tail.failures.item() - eager_failures
    expect(failures == 0, f"replays: {failures} bounded waits expired")
    for layer, replicas in enumerate(
        zip(*gather([snapshot.cpu() for snapshot in snapshots]), strict=True)
    ):
        expect(
            all(torch.equal(replica, replicas[0]) for replica in replicas),
            f"replayed layer {layer}: real ranks hold different rows",
        )
    barrier()
    return problems


def _compiled_call(tray):
    """An eight-row call's inputs, its kernel compiled ahead so that a timed
    launch measures only the launch."""
    device = tray.mailbox.device
    weight, norm_weight = _weights(device)
    rows = 8
    partials, prefix = _inputs(rows, 7, device)
    tray.run(partials, prefix, rows, weight, norm_weight, compile_only=True)
    torch.cuda.synchronize()
    return partials, prefix, rows, weight, norm_weight


def _timed_call(tray, partials, prefix, rows, weight, norm_weight, missing=()):
    """The call's expired waits and its milliseconds from launch to the end."""
    tray.write_ahead(partials, missing)
    start = time.perf_counter()
    tray.run(partials, prefix, rows, weight, norm_weight)
    torch.cuda.synchronize()
    return tray.tail.failures.item(), (time.perf_counter() - start) * 1e3


def test_moe_fused_tail_tray_one_gpu():
    """One real rank and seven stand-ins: rank-order sums, every stand-in
    receives this rank's partials, slots clear and epochs advance, and a
    captured graph with the writes ahead replays."""
    device = torch.device("cuda")
    rank = 2
    mailbox = _empty(
        torch.empty((3, _WORLD, _MAX_NUMEL), dtype=torch.bfloat16, device=device)
    )
    tray = _TrayRank(rank, mailbox, {rank: mailbox.data_ptr()}, device)
    problems = _tray_checks(tray, lambda value: [value], lambda: None, lambda _: -1)
    assert not problems, "\n".join(problems)


def test_moe_fused_tail_tray_missing_push_one_gpu():
    """A stand-in's partials never arrive: the waits expire, are counted, and
    the launch ends."""
    device = torch.device("cuda")
    rank = 2
    mailbox = _empty(
        torch.empty((3, _WORLD, _MAX_NUMEL), dtype=torch.bfloat16, device=device)
    )
    tray = _TrayRank(rank, mailbox, {rank: mailbox.data_ptr()}, device)
    failures, ms = _timed_call(tray, *_compiled_call(tray), missing=(5,))
    print(f"stand-in 5 missing: {failures} expired waits, launch {ms:.0f} ms")
    assert failures > 0
    assert ms < 5000


def _tray_worker(rank, ranks, port, check, errors):
    faulthandler.enable()
    faulthandler.dump_traceback_later(60, repeat=True)
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=ranks,
        timeout=timedelta(seconds=60),
    )
    try:
        problems = check(rank, ranks, device)
    except Exception:  # noqa: BLE001
        problems = [f"rank {rank}: {traceback.format_exc()}"]
    if problems:
        errors[rank] = "\n".join(problems)
    dist.destroy_process_group()
    faulthandler.cancel_dump_traceback_later()
    # The checks ended on a barrier after every rank's GPU work; interpreter
    # teardown of the peer mappings has nothing left to verify.
    os._exit(0)


def _spawn_tray(check, ranks):
    """Run ``check`` on ``ranks`` real ranks, one process a GPU, and raise the
    problems they report. Every process ends by itself: a failed rank never
    terminates the others, whose GPU work may still be running."""
    context = mp.get_context("spawn")
    errors = context.Manager().dict()
    port = get_open_port()
    processes = [
        context.Process(target=_tray_worker, args=(rank, ranks, port, check, errors))
        for rank in range(ranks)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    exits = [process.exitcode for process in processes]
    assert not errors and exits == [0] * ranks, "\n".join(
        [f"exit codes {exits}"] + [errors[rank] for rank in sorted(errors.keys())]
    )


def _real_tray_rank(rank, ranks, device, withhold=False):
    """This rank's mailbox in the Iris heap, mapped by the other real ranks."""
    from tokenspeed_kernel.ops.communication._iris import (
        MIN_HEAP_BYTES,
        IrisGroup,
        get_or_create_context,
    )
    from tokenspeed_kernel.ops.communication.iris import discover_iris_world

    assert discover_iris_world(), "one Iris heap cannot map the tray"
    peers = IrisGroup(
        get_or_create_context(heap_size=MIN_HEAP_BYTES),
        dist.group.WORLD,
        rank,
        device,
    )
    mailbox = _empty(peers.ctx.zeros((3, _WORLD, _MAX_NUMEL), dtype=torch.bfloat16))
    offset = mailbox.data_ptr() - peers.addresses[rank]
    real = {peer: peers.addresses[peer] + offset for peer in range(ranks)}
    tray = _TrayRank(rank, mailbox, real, device, withhold)
    peers.finish_prepare()
    return tray


def _gather(value):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def _check_real(rank, ranks, device):
    tray = _real_tray_rank(rank, ranks, device)
    return _tray_checks(
        tray, _gather, dist.barrier, lambda layer: (layer * 3 + 1) % ranks
    )


def _check_withheld_push(rank, ranks, device):
    withholder = 2
    tray = _real_tray_rank(rank, ranks, device, withhold=rank == withholder)
    inputs = _compiled_call(tray)
    dist.barrier()
    failures, ms = _timed_call(tray, *inputs)
    print(
        f"rank {rank} (rank {withholder} withholds its pushes): {failures} expired"
        f" waits, launch {ms:.0f} ms",
        flush=True,
    )
    partials, _, rows, _, _ = inputs
    shared = _rank_order_sum(partials)[rows * _LATENT :].view(rows, _HIDDEN)
    problems = []
    if rank == withholder:
        if failures != 0:
            problems.append(f"rank {rank}: {failures} waits expired, expected none")
        if not torch.equal(tray.tail.shared_rows[:rows], shared):
            problems.append(f"rank {rank}: shared rows are not the rank-order sum")
    elif not (failures > 0 and ms < 5000):
        problems.append(
            f"rank {rank}: expected expired waits and an ended launch, got"
            f" {failures} in {ms:.0f} ms"
        )
    dist.barrier()
    return problems


def test_moe_fused_tail_tray_heap_one_gpu():
    """The four-GPU check's process, Iris heap and collectives with one real
    rank and seven stand-ins."""
    _spawn_tray(_check_real, 1)


def _skip_unless_tray():
    if torch.cuda.device_count() < _REAL:
        pytest.skip("one tray of four CDNA5 GPUs is required")


def test_moe_fused_tail_four_real_four_stand_ins():
    """Ranks 0-3 on four GPUs with stand-ins for ranks 4-7: rank-order sums
    on every real rank, identical rows, stand-ins receive every real rank's
    partials, slots clear and epochs advance, and a captured graph with one
    rank late replays (a warm replay, then three more)."""
    _skip_unless_tray()
    _spawn_tray(_check_real, _REAL)


def test_moe_fused_tail_four_real_withheld_push():
    """Rank 2 withholds its pushes: the other real ranks count expired waits
    and end the launch, while rank 2 still reduces every push it received."""
    _skip_unless_tray()
    _spawn_tray(_check_withheld_push, _REAL)
