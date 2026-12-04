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

"""Verify the K3 decode MoE tail fused into one CDNA5 launch."""

import os
import re
import socket
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.platform import ArchVersion
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required", allow_module_level=True)

_LATENT = 3584
_HIDDEN = 7168
_EPS = 1e-6
# 167 ms of the 100 MHz realtime clock: a missing peer fails the test, not the GPU.
_TIMEOUT_TICKS = 1 << 24


@pytest.fixture(autouse=True)
def _require_iris():
    pytest.importorskip("tokenspeed_kernel.ops.communication._iris")


def _peer_signal_store() -> str:
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_arch_policy,
    )

    return iris_arch_policy(ArchVersion(12, 5)).peer_signal_store


@pytest.mark.parametrize("rows", (1, 8))
def test_moe_fused_tail_codegen(rows, tmp_path):
    """The projection runs from LDS on one CU without spilling."""
    from tokenspeed_kernel._triton import gluon, triton
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.moetail_fused import (
        K3_FUSED_TAIL_BLOCK_K,
        K3_FUSED_TAIL_BLOCK_N,
        K3_FUSED_TAIL_NUM_WARPS,
        iris_k3moe_fused_tail,
    )

    fn = iris_k3moe_fused_tail
    constants = {
        "M": rows,
        "K": _LATENT,
        "N": _HIDDEN,
        "RANK": 3,
        "WORLD_SIZE": 8,
        "MAX_ELEMENTS": 192 * (_LATENT + _HIDDEN),
        "NUM_STAGES": 3,
        "PEER_SIGNAL_STORE_CACHE": _peer_signal_store(),
        "BLOCK_N": K3_FUSED_TAIL_BLOCK_N,
        "BLOCK_K": K3_FUSED_TAIL_BLOCK_K,
        "TIMEOUT": 0,
    }
    signature = {}
    attrs = {}
    for index, name in enumerate(fn.arg_names):
        if name in constants:
            continue
        if name == "regions":
            signature[name] = ("i64",) * 8
            attrs.update(
                {(index, peer): [["tt.divisibility", 16]] for peer in range(8)}
            )
            continue
        if name == "prefix_stride":
            signature[name] = "i32"
            continue
        if name == "eps":
            signature[name] = "fp32"
            continue
        if name in ("epochs", "counts", "failures"):
            signature[name] = "*i32"
        elif name == "flags":
            signature[name] = "*i64"
        else:
            signature[name] = "*bf16"
        attrs[(index,)] = [["tt.divisibility", 16]]
    source = gluon._runtime.GluonASTSource(
        fn, signature, constexprs=constants, attrs=attrs
    )
    kernel = triton.compile(
        source,
        target=triton.backends.compiler.GPUTarget("hip", "gfx1250", 32),
        options={"num_warps": K3_FUSED_TAIL_NUM_WARPS},
    )
    assembly = kernel.asm["amdgcn"]
    (tmp_path / f"moe-fused-tail-m{rows}.amdgcn").write_text(assembly)
    assert re.search(r"\.vgpr_spill_count:\s+0\b", assembly)
    # Each subgroup's 16 columns: 7 windows x 4 products x 4 K steps of 32.
    assert len(re.findall(r"\bv_wmma_f32_16x16x32_bf16\b", assembly)) == 112
    assert kernel.metadata.shared <= 320 * 1024


def _local_lamport(rank, world_size, max_numel, mailboxes):
    """ProducerLamport's fields over plain device tensors, for one process."""
    return SimpleNamespace(
        peers=SimpleNamespace(rank=rank, world_size=world_size),
        mailbox=mailboxes[rank],
        epochs=torch.zeros(
            max_numel // 512, dtype=torch.int32, device=mailboxes[rank].device
        ),
        peer_mailboxes=tuple(mailbox.data_ptr() for mailbox in mailboxes),
        max_numel=max_numel,
        NUM_STAGES=3,
        can_run=lambda numel: 0 < numel <= max_numel and numel % 512 == 0,
    )


def _mailboxes(world_size, max_numel, device):
    mailboxes = []
    for _ in range(world_size):
        mailbox = torch.empty(
            (3, world_size, max_numel), dtype=torch.bfloat16, device=device
        )
        mailbox.view(torch.int16)[..., 0::2] = 0
        mailbox.view(torch.int16)[..., 1::2] = -32768
        mailboxes.append(mailbox)
    return mailboxes


def _assert_windows(windows, routed, norm_weight):
    """Window j stacks K tiles 2j and 2j + 1 of the norm-weighted rows."""
    rows = routed.shape[0]
    weighted = (routed.float() * norm_weight.float()).to(torch.bfloat16)
    tiles = weighted.cpu().view(rows, -1, 256).transpose(0, 1)
    windows = windows.cpu().view(-1, 2, 8, 256).flatten(0, 1)
    assert torch.equal(windows[:, :rows], tiles)


def _exact(routed, shared, prefix, weight, norm_weight):
    x = routed.double()
    normed = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + _EPS)
    normed = normed * norm_weight.double()
    return prefix.double() + shared.double() + normed @ weight.double().T


def _assert_as_accurate(result, ordinary, exact):
    """The norm factor scales the FP32 projection and rows round once: at
    least as accurate as RMSNorm, the projection and its additions."""
    error = (result.double() - exact).abs()
    reference = (ordinary.double() - exact).abs()
    assert error.square().mean().sqrt() <= reference.square().mean().sqrt() * 1.05
    assert error.max() <= reference.max() * 1.25 + 1e-6


def test_moe_fused_tail_one_rank():
    """At the K3 shape, one rank's tail is as accurate as RMSNorm plus add3."""
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.moetail_fused import (
        K3FusedTail,
        iris_k3moe_fused_tail,
    )
    from tokenspeed_kernel.ops.gemm import kimi3_latent_projection_add3
    from tokenspeed_kernel.ops.layernorm.triton import rmsnorm

    device = torch.device("cuda")
    max_numel = 8 * (_LATENT + _HIDDEN)
    tail = K3FusedTail(
        _local_lamport(0, 1, max_numel, _mailboxes(1, max_numel, device)), device
    )
    generator = torch.Generator(device=device).manual_seed(20261204)
    weight = (
        torch.randn((_HIDDEN, _LATENT), generator=generator, device=device) / 60
    ).to(torch.bfloat16)
    norm_weight = (torch.rand((_LATENT,), generator=generator, device=device) + 0.5).to(
        torch.bfloat16
    )

    def inputs(rows):
        payload = torch.randn(
            rows * (_LATENT + _HIDDEN), generator=generator, device=device
        ).to(torch.bfloat16)
        payload[rows * _LATENT :] *= 0.1
        # A padded residual exercises the prefix row stride.
        prefix = torch.randn(
            (rows, _HIDDEN + 64), generator=generator, device=device
        ).to(torch.bfloat16)[:, :_HIDDEN]
        return payload, prefix

    def fused(payload, rows, prefix):
        return tail.run(
            payload,
            rows,
            prefix,
            weight,
            norm_weight,
            _EPS,
            peer_signal_store=_peer_signal_store(),
            timeout_ticks=_TIMEOUT_TICKS,
        )

    # Row counts change between calls: every variant shares the call counters.
    for rows in (4, 1, 8, 3, 2, 7, 5, 6, 8, 1):
        payload, prefix = inputs(rows)
        routed = payload[: rows * _LATENT].view(rows, _LATENT)
        shared = payload[rows * _LATENT :].view(rows, _HIDDEN)
        result = fused(payload, rows, prefix)
        normed = rmsnorm(routed, norm_weight, _EPS)
        expected = kimi3_latent_projection_add3(normed, weight, prefix, shared)
        torch.cuda.synchronize()
        assert tail.failures.item() == 0
        assert torch.equal(tail.shared_rows[:rows], shared)
        _assert_windows(tail.windows, routed, norm_weight)
        exact = _exact(routed, shared, prefix, weight, norm_weight)
        _assert_as_accurate(result, expected, exact)

    # Captured calls replay without recompiling.
    layer_rows = (4, 8, 1, 6)
    layers = [inputs(rows) for rows in layer_rows]
    expected = [
        fused(payload, rows, prefix).clone()
        for rows, (payload, prefix) in zip(layer_rows, layers, strict=True)
    ]
    snapshots = [torch.empty_like(oracle) for oracle in expected]
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), assert_no_triton_compile(iris_k3moe_fused_tail):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for layer, rows in enumerate(layer_rows):
                payload, prefix = layers[layer]
                snapshots[layer].copy_(fused(payload, rows, prefix))
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        for snapshot, oracle in zip(snapshots, expected, strict=True):
            assert torch.equal(snapshot, oracle)
    assert tail.failures.item() == 0


def test_moe_fused_tail_eight_emulated_ranks():
    """Seven peers' pushes, written ahead into the mailbox, reduce in rank order;
    the rank's own pushes and slot retirement follow the Lamport protocol."""
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.moetail_fused import (
        K3FusedTail,
    )
    from tokenspeed_kernel.ops.gemm import kimi3_latent_projection_add3
    from tokenspeed_kernel.ops.layernorm.triton import rmsnorm

    world, rank = 8, 5
    device = torch.device("cuda")
    max_numel = 8 * (_LATENT + _HIDDEN)
    mailboxes = _mailboxes(world, max_numel, device)
    lamport = _local_lamport(rank, world, max_numel, mailboxes)
    tail = K3FusedTail(lamport, device)
    generator = torch.Generator(device=device).manual_seed(20261206)
    weight = (
        torch.randn((_HIDDEN, _LATENT), generator=generator, device=device) / 60
    ).to(torch.bfloat16)
    norm_weight = (torch.rand((_LATENT,), generator=generator, device=device) + 0.5).to(
        torch.bfloat16
    )
    sentinel = mailboxes[rank][0, 0, :2].view(torch.int16).clone()
    generations = torch.zeros(max_numel // 512, dtype=torch.int64, device=device)
    peers = [peer for peer in range(world) if peer != rank]
    for rows in (4, 1, 8, 3, 8, 2):
        numel = rows * (_LATENT + _HIDDEN)
        partials = torch.randn((world, numel), generator=generator, device=device).to(
            torch.bfloat16
        )
        partials[:, rows * _LATENT :] *= 0.1
        element = torch.arange(numel, device=device)
        stage = generations[element // 512]
        for peer in peers:
            mailboxes[rank][stage, peer, element] = partials[peer]
        prefix = torch.randn((rows, _HIDDEN), generator=generator, device=device).to(
            torch.bfloat16
        )
        result = tail.run(
            partials[rank],
            rows,
            prefix,
            weight,
            norm_weight,
            _EPS,
            peer_signal_store=_peer_signal_store(),
            timeout_ticks=_TIMEOUT_TICKS,
        )
        torch.cuda.synchronize()
        assert tail.failures.item() == 0
        reduced = partials[0].float()
        for peer in range(1, world):
            reduced += partials[peer].float()
        reduced = reduced.to(torch.bfloat16)
        routed = reduced[: rows * _LATENT].view(rows, _LATENT)
        shared = reduced[rows * _LATENT :].view(rows, _HIDDEN)
        assert torch.equal(tail.shared_rows[:rows], shared)
        _assert_windows(tail.windows, routed, norm_weight)
        normed = rmsnorm(routed, norm_weight, _EPS)
        expected = kimi3_latent_projection_add3(normed, weight, prefix, shared)
        exact = _exact(routed, shared, prefix, weight, norm_weight)
        _assert_as_accurate(result, expected, exact)
        for peer in peers:
            assert torch.equal(
                mailboxes[peer][stage, rank, element], partials[rank]
            ), "every peer receives this rank's partials"
            consumed = mailboxes[rank][stage, peer, element].view(torch.int16)
            consumed = consumed.view(-1, 2)
            assert torch.equal(consumed, sentinel.expand_as(consumed))
        generations[: numel // 512] = (generations[: numel // 512] + 1) % 3
        assert torch.equal(lamport.epochs.long(), generations)


def test_moe_fused_tail_two_ranks_one_gpu():
    """Two ranks' launches reduce through each other's mailboxes on one GPU.

    A 3584-wide projection keeps both grids resident at once.
    """
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.moetail_fused import (
        K3_FUSED_TAIL_BLOCK_N,
        K3FusedTail,
    )
    from tokenspeed_kernel.ops.layernorm.triton import rmsnorm

    width = _LATENT
    device = torch.device("cuda")
    if (
        torch.cuda.get_device_properties(device).multi_processor_count
        < 2 * width // K3_FUSED_TAIL_BLOCK_N
    ):
        pytest.skip("both ranks' grids must be resident at once")
    max_numel = 8 * (_LATENT + width)
    mailboxes = _mailboxes(2, max_numel, device)
    tails = [
        K3FusedTail(
            _local_lamport(rank, 2, max_numel, mailboxes), device, k=_LATENT, n=width
        )
        for rank in range(2)
    ]
    generator = torch.Generator(device=device).manual_seed(20261205)
    weight = (
        torch.randn((width, _LATENT), generator=generator, device=device) / 60
    ).to(torch.bfloat16)
    norm_weight = (torch.rand((_LATENT,), generator=generator, device=device) + 0.5).to(
        torch.bfloat16
    )

    def launch(rank, payload, rows, prefix, compile_only=False):
        return tails[rank].run(
            payload,
            rows,
            prefix,
            weight,
            norm_weight,
            _EPS,
            peer_signal_store=_peer_signal_store(),
            timeout_ticks=_TIMEOUT_TICKS,
            compile_only=compile_only,
        )

    row_counts = (4, 1, 8, 3, 2, 7, 5, 6, 8, 1, 4, 8)
    scratch = torch.zeros(8 * (_LATENT + width), dtype=torch.bfloat16, device=device)
    for rows in set(row_counts):
        for rank in range(2):
            launch(rank, scratch, rows, scratch[: rows * width].view(rows, width), True)
    streams = [torch.cuda.Stream() for _ in range(2)]
    for rows in row_counts:
        payloads = [
            torch.randn(
                rows * (_LATENT + width), generator=generator, device=device
            ).to(torch.bfloat16)
            for _ in range(2)
        ]
        prefix = torch.randn((rows, width), generator=generator, device=device).to(
            torch.bfloat16
        )
        results = []
        for rank, stream in enumerate(streams):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                results.append(launch(rank, payloads[rank], rows, prefix))
        for stream in streams:
            torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        assert [tail.failures.item() for tail in tails] == [0, 0]
        assert torch.equal(results[0], results[1]), "ranks must hold identical rows"
        reduced = (payloads[0].float() + payloads[1].float()).to(torch.bfloat16)
        routed = reduced[: rows * _LATENT].view(rows, _LATENT)
        shared = reduced[rows * _LATENT :].view(rows, width)
        for tail in tails:
            assert torch.equal(tail.shared_rows[:rows, :width], shared)
            _assert_windows(tail.windows, routed, norm_weight)
        normed = rmsnorm(routed, norm_weight, _EPS)
        # The add3 projection's rounding: after the product and each addition.
        expected = (normed.float() @ weight.float().T).to(torch.bfloat16)
        expected = expected + prefix + shared
        exact = _exact(routed, shared, prefix, weight, norm_weight)
        _assert_as_accurate(results[0], expected, exact)


def _fused_tail_worker(rank: int, port: int) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=8,
        timeout=timedelta(seconds=300),
    )
    try:
        group = dist.new_group(backend="nccl", timeout=timedelta(seconds=300))
        dist.barrier(group=group, device_ids=[device.index])
        _check_fused_tail(rank, device, group)
    finally:
        dist.destroy_process_group()


def _check_fused_tail(
    rank: int, device: torch.device, group: dist.ProcessGroup
) -> None:
    from tokenspeed_kernel.ops.communication._iris.kimi_k3 import (
        prepare_k3_communication,
    )
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.moetail_fused import (
        iris_k3moe_fused_tail,
    )
    from tokenspeed_kernel.ops.gemm import kimi3_latent_projection_add3
    from tokenspeed_kernel.ops.layernorm.triton import rmsnorm

    state = prepare_k3_communication(
        group=group,
        rank_in_group=rank,
        staged_max_numel=0,
        producer_direct_max_numel=192 * (_LATENT + _HIDDEN),
        attnres_max_numel=0,
        attnres_max_rows=0,
        enable_lamport=True,
        sharded_max_rows=0,
        dtype=torch.bfloat16,
        device=device,
        all_reduce=None,
    )
    producer = state.all_reduce
    generator = torch.Generator(device=device).manual_seed(20261204)
    weight = (
        torch.randn((_HIDDEN, _LATENT), generator=generator, device=device) / 60
    ).to(torch.bfloat16)
    norm_weight = (torch.rand((_LATENT,), generator=generator, device=device) + 0.5).to(
        torch.bfloat16
    )
    partials = {}

    def publish(rows, seed):
        """Leave this rank's partials in the producer buffer, as the MoE does."""
        if seed not in partials:
            source = torch.Generator(device=device).manual_seed(seed * 8 + rank)
            partials[seed] = (
                torch.randn((rows, _LATENT), generator=source, device=device).to(
                    torch.bfloat16
                ),
                (
                    torch.randn((rows, _HIDDEN), generator=source, device=device) * 0.1
                ).to(torch.bfloat16),
            )
        outputs = producer.acquire_outputs(((rows, _LATENT), (rows, _HIDDEN)))
        for destination, partial in zip(outputs, partials[seed], strict=True):
            destination.copy_(partial)
        return outputs

    def fused(rows, seed, prefix):
        outputs = publish(rows, seed)
        assert state.can_moe_fused_tail(outputs, prefix, weight, norm_weight)
        return state.moe_fused_tail(
            outputs, prefix, weight, norm_weight=norm_weight, eps=_EPS
        )

    # Fused tails and ordinary reductions share mailbox tile epochs: interleave them.
    row_counts = (4, 1, 3, 2, 8, 5, 7, 6, 8, 1)
    for seed, rows in enumerate(row_counts):
        prefix = torch.randn((rows, _HIDDEN), generator=generator, device=device).to(
            torch.bfloat16
        )
        result = fused(rows, seed, prefix)
        routed, shared = (t.clone() for t in state.reduce_moe(publish(rows, seed)))
        normed = rmsnorm(routed, norm_weight, _EPS)
        expected = kimi3_latent_projection_add3(normed, weight, prefix, shared)
        exact = _exact(routed, shared, prefix, weight, norm_weight)
        _assert_as_accurate(result, expected, exact)
        replicas = [torch.empty_like(result) for _ in range(8)]
        dist.all_gather(replicas, result, group=group)
        for replica in replicas:
            assert torch.equal(replica, result), "ranks must hold identical rows"

    # Wider batches, foreign buffers and missing norms take the ordinary tail.
    outputs = producer.acquire_outputs(((9, _LATENT), (9, _HIDDEN)))
    prefix = torch.zeros((9, _HIDDEN), dtype=torch.bfloat16, device=device)
    assert not state.can_moe_fused_tail(outputs, prefix, weight, norm_weight)
    outputs = publish(4, 0)
    assert not state.can_moe_fused_tail(
        tuple(t.clone() for t in outputs), prefix[:4], weight, norm_weight
    )
    assert not state.can_moe_fused_tail(outputs, prefix[:4], weight, None)
    torch.cuda.synchronize()
    dist.barrier(group=group, device_ids=[device.index])

    # Captured layers alternate reduce and fused tails, one rank late, without recompiling.
    layer_rows = (4, 3, 8, 1, 2, 8, 6, 5)
    prefixes = [
        torch.randn((rows, _HIDDEN), generator=generator, device=device).to(
            torch.bfloat16
        )
        for rows in layer_rows
    ]
    expected = []
    for layer, rows in enumerate(layer_rows):
        state.reduce_moe(publish(rows, 100 + layer))
        expected.append(fused(rows, 200 + layer, prefixes[layer]).clone())
    torch.cuda.synchronize()
    dist.barrier(group=group, device_ids=[device.index])
    snapshots = [torch.empty_like(oracle) for oracle in expected]
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), assert_no_triton_compile(iris_k3moe_fused_tail):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for layer, rows in enumerate(layer_rows):
                if rank == (layer * 3 + 1) % 8:
                    torch.cuda._sleep(100_000)
                state.reduce_moe(publish(rows, 100 + layer))
                snapshots[layer].copy_(fused(rows, 200 + layer, prefixes[layer]))
    torch.cuda.synchronize()
    dist.barrier(group=group, device_ids=[device.index])
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        for snapshot, oracle in zip(snapshots, expected, strict=True):
            assert torch.equal(snapshot, oracle)
    dist.barrier(group=group, device_ids=[device.index])


@pytest.mark.skipif(
    torch.cuda.device_count() < 8,
    reason="the K3 fused MoE tail runs across eight CDNA5 GPUs",
)
def test_iris_moe_fused_tail() -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_fused_tail_worker, args=(port,), nprocs=8, join=True)


def _launched_across_hosts() -> bool:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return world_size > int(os.environ.get("LOCAL_WORLD_SIZE", world_size))


@pytest.mark.skipif(
    not _launched_across_hosts(), reason="needs a torchrun launch across hosts"
)
def test_iris_moe_fused_tail_across_hosts() -> None:
    """The eight-GPU check with the ranks on two trays of one fabric domain.

    Launch the same command on each four-GPU tray::

        torchrun --nnodes 2 --nproc-per-node 4 --rdzv-backend c10d \\
            --rdzv-endpoint <host>:<port> -m pytest \\
            test_iris_moe_fused_tail_gfx1250.py::test_iris_moe_fused_tail_across_hosts
    """
    from tokenspeed_kernel.ops.communication.iris import discover_iris_world

    rank = int(os.environ["RANK"])
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    torch.cuda.set_device(device)
    dist.init_process_group(backend="gloo", timeout=timedelta(seconds=300))
    try:
        assert dist.get_world_size() == 8
        assert discover_iris_world(), "one Iris heap cannot map the trays"
        group = dist.new_group(backend="nccl", timeout=timedelta(seconds=300))
        dist.barrier(group=group, device_ids=[device.index])
        _check_fused_tail(rank, device, group)
    finally:
        dist.destroy_process_group()
