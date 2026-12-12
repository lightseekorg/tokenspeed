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

"""Test fused TP8 query projection, gather, absorption, and cache writes."""

import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.platform import current_platform
from utils import is_amd

pytestmark = pytest.mark.skipif(not is_amd(), reason="requires AMD ROCm")

# One row count per launch tier.
ROWS = (1, 24, 40, 64, 65, 96, 128, 160, 192, 256, 288, 336, 384, 432, 480)
HEADS = 12
PAGES, PAGE_SIZE = 32, 64


def test_fused_query_gather_rejects_rows_past_an_explicit_tier() -> None:
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (
        query_gather_gluon as fused,
    )

    rows = 17
    with pytest.raises(ValueError, match="config covers 16 rows"):
        fused.launch_gluon_dsa_query_gather_gfx950(
            object(),
            torch.empty(rows, fused.Q_LORA, dtype=torch.bfloat16),
            torch.empty(fused.Q_COLUMNS, fused.Q_LORA, dtype=torch.bfloat16),
            torch.empty(
                fused.WORLD * fused.HEADS,
                fused.KV_LORA,
                fused.Q_NOPE,
                dtype=torch.bfloat16,
            ),
            torch.empty(
                fused.WORLD,
                rows,
                fused.HEADS,
                fused.OUT_HEAD,
                dtype=torch.float8_e4m3fn,
            ),
            config=fused.gluon_query_gather_config(16),
        )


def _check(got: torch.Tensor, want: torch.Tensor) -> None:
    # The projections round to BF16 from different FP32 K orders, so a few
    # values land one E4M3 step apart.
    assert got.shape == want.shape and got.dtype == want.dtype
    same = float((got.view(torch.uint8) == want.view(torch.uint8)).float().mean())
    assert same >= 0.9, f"{same:.3f} of the bytes match"
    delta = got.float() - want.float()
    relative = float(delta.norm() / want.float().norm())
    assert relative <= 2e-2, f"relative error {relative}"
    cosine = torch.nn.functional.cosine_similarity(
        got.float().flatten(0, 2), want.float().flatten(0, 2), dim=1
    )
    minimum = float(cosine.min())
    assert minimum >= 0.999, f"minimum cosine {minimum}"


def _worker(rank: int, port: int) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=8,
        timeout=timedelta(seconds=300),
    )
    nccl = dist.new_group(backend="nccl", timeout=timedelta(seconds=300))

    from tokenspeed_kernel.ops.attention.dsa.query_gather import DcpQueryGather
    from tokenspeed_kernel.ops.gemm import bmm

    gather = DcpQueryGather(dist.group.WORLD, rank, 8, device)
    generator = torch.Generator(device=device).manual_seed(3101 + rank)
    q_b_weight = (
        torch.randn(2304, 1536, device=device, generator=generator) * 0.03
    ).bfloat16()
    local_w_uk = (
        torch.randn(HEADS, 512, 128, device=device, generator=generator) * 0.05
    ).bfloat16()
    all_w_uk = torch.empty(8 * HEADS, 512, 128, dtype=torch.bfloat16, device=device)
    dist.all_gather_into_tensor(all_w_uk, local_w_uk, group=nccl)
    packed_q_b, packed_w_uk = gather.pack_fused_weights(q_b_weight, all_w_uk)

    def reference(q_a: torch.Tensor) -> torch.Tensor:
        q_b = torch.mm(q_a, q_b_weight.T)
        rows = q_a.shape[0]
        local = q_b.view(rows, HEADS, 192)
        all_q_b = torch.empty(8 * rows, HEADS, 192, dtype=torch.bfloat16, device=device)
        dist.all_gather_into_tensor(all_q_b, local.contiguous(), group=nccl)
        ranked = all_q_b.view(8, rows, HEADS, 192)
        q_nope, q_pe = ranked.split((128, 64), dim=-1)
        q_nope = q_nope.permute(0, 2, 1, 3).reshape(8 * HEADS, rows, 128)
        absorbed = torch.empty(
            8 * HEADS, rows, 512, dtype=torch.bfloat16, device=device
        )
        bmm(q_nope, all_w_uk, out=absorbed)
        absorbed = absorbed.view(8, HEADS, rows, 512).permute(0, 2, 1, 3)
        return torch.cat((absorbed, q_pe), dim=-1).to(torch.float8_e4m3fn)

    probe = torch.empty(481, 1536, dtype=torch.bfloat16, device=device)
    assert gather.serves_fused(probe[:1])
    assert gather.serves_fused(probe[:480])
    assert not gather.serves_fused(probe[:0])
    assert not gather.serves_fused(probe)

    for rows in ROWS:
        q_a = torch.randn(rows, 1536, device=device, generator=generator).bfloat16()
        want = reference(q_a)
        calls = [
            gather.gather_fused(q_a, packed_q_b, packed_w_uk, sanitize=False)
            for _ in range(4)
        ]
        torch.cuda.synchronize()
        for got in calls:
            _check(got, want)

        # The latent write: masked rows, a NaN and out-of-range values
        # sanitized, rows in a strided latent, as the model's projection
        # leaves them.
        projection = torch.randn(rows, 640, device=device, generator=generator) * 4
        projection[0, 3] = float("nan")
        projection[-1, 7] = 1e4
        latent = projection.bfloat16()[:, :576]
        slots = torch.randperm(PAGES * PAGE_SIZE, device=device)[:rows]
        write_mask = torch.rand(rows, device=device, generator=generator) > 0.25
        write_mask[0] = True
        caches = [
            torch.zeros(PAGES, PAGE_SIZE, 576, dtype=torch.float8_e4m3fn, device=device)
            for _ in range(2)
        ]
        fused = gather.gather_fused(
            q_a,
            packed_q_b,
            packed_w_uk,
            latent=latent,
            kv_buffer=caches[1],
            slots=slots,
            write_mask=write_mask,
            sanitize=True,
        )
        expected_rows = torch.nan_to_num(
            latent, nan=0.0, posinf=448.0, neginf=-448.0
        ).clamp(-448.0, 448.0)
        caches[0].view(-1, 576)[slots[write_mask]] = expected_rows[write_mask].to(
            torch.float8_e4m3fn
        )
        torch.cuda.synchronize()
        _check(fused, want)
        assert torch.equal(caches[0].view(torch.uint8), caches[1].view(torch.uint8))
        assert caches[1].view(torch.uint8).any()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = [
                gather.gather_fused(q_a, packed_q_b, packed_w_uk, sanitize=False)
                for _ in range(4)
            ]
        q_a.copy_(torch.randn(q_a.shape, device=device, generator=generator).bfloat16())
        want = reference(q_a)
        for replay in range(8):
            if rank == 3 and replay in (1, 5):
                torch.cuda._sleep(2_000_000)
            graph.replay()
        torch.cuda.synchronize()
        for got in outputs:
            _check(got, want)

    # Captured tiers can alternate in either direction: their device epoch
    # words stay aligned across the smallest grid, the 192-row widest grid and
    # upper tiers where the same producer grid walks four through eight tiles.
    alternating_inputs = [
        torch.randn(rows, 1536, device=device, generator=generator).bfloat16()
        for rows in (48, 192, 288, 336, 480)
    ]
    alternating_graphs = [torch.cuda.CUDAGraph() for _ in alternating_inputs]
    alternating_outputs = []
    for graph, q_a in zip(alternating_graphs, alternating_inputs, strict=True):
        with torch.cuda.graph(graph):
            alternating_outputs.append(
                gather.gather_fused(q_a, packed_q_b, packed_w_uk, sanitize=False)
            )
    for q_a in alternating_inputs:
        q_a.copy_(torch.randn(q_a.shape, device=device, generator=generator).bfloat16())
    alternating_expected = [reference(q_a) for q_a in alternating_inputs]
    for index in (4, 0, 3, 1, 2, 4, 1, 0, 2, 3):
        if rank == 3 and index in (3, 4):
            torch.cuda._sleep(500_000)
        alternating_graphs[index].replay()
    torch.cuda.synchronize()
    for got, want in zip(alternating_outputs, alternating_expected, strict=True):
        _check(got, want)

    other = DcpQueryGather(dist.group.WORLD, rank, 8, device)
    streams = (torch.cuda.Stream(), torch.cuda.Stream())
    inputs = [
        torch.randn(40, 1536, device=device, generator=generator).bfloat16()
        for _ in streams
    ]
    communicators = (gather, other)
    for stream, communicator, q_a in zip(streams, communicators, inputs, strict=True):
        with torch.cuda.stream(stream):
            communicator.gather_fused(q_a, packed_q_b, packed_w_uk, sanitize=False)
    for stream in streams:
        stream.synchronize()
    graphs = [torch.cuda.CUDAGraph() for _ in streams]
    concurrent = []
    for graph, stream, communicator, q_a in zip(
        graphs, streams, communicators, inputs, strict=True
    ):
        with torch.cuda.graph(graph, stream=stream):
            concurrent.append(
                communicator.gather_fused(q_a, packed_q_b, packed_w_uk, sanitize=False)
            )
    for q_a in inputs:
        q_a.copy_(torch.randn(q_a.shape, device=device, generator=generator).bfloat16())
    expected = [reference(q_a) for q_a in inputs]
    for _ in range(8):
        for graph, stream in zip(graphs, streams, strict=True):
            with torch.cuda.stream(stream):
                graph.replay()
    for stream in streams:
        stream.synchronize()
    for got, want in zip(concurrent, expected, strict=True):
        _check(got, want)

    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.skipif(
    not current_platform().is_cdna4 or torch.cuda.device_count() < 8,
    reason="requires eight CDNA4 GPUs",
)
def test_fused_query_gather_projection_graph_replay_and_mutation() -> None:
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(port,), nprocs=8, join=True)
