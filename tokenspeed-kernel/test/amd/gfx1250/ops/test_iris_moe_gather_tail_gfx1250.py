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

"""Verify the K3 decode MoE gather tail's CDNA5 WMMA kernel."""

import re
import socket
from datetime import timedelta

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


@pytest.fixture(autouse=True)
def _require_iris():
    pytest.importorskip("tokenspeed_kernel.ops.communication._iris")


@pytest.mark.parametrize("has_norm", (True, False))
def test_moe_gather_tail_wmma_codegen(has_norm, tmp_path):
    """Senders put the whole weight block in flight before the latent's first
    use and run seven K steps of two WMMAs a subgroup without spilling."""
    from tokenspeed_kernel._triton import gluon, triton
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_arch_policy,
    )
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.moetail_gather import (
        K3_GATHER_ROW_STRIDE,
        iris_k3moe_wmma_lamport_gather,
    )

    fn = iris_k3moe_wmma_lamport_gather
    constants = {
        "RANK": 3,
        "WORLD_SIZE": 8,
        "K": _LATENT,
        "LOCAL_WIDTH": _HIDDEN // 8,
        "MAX_ELEMENTS": 64 * K3_GATHER_ROW_STRIDE,
        "CHUNK": 64,
        "HAS_NORM": has_norm,
        "NUM_WARPS": 8,
        "PEER_SIGNAL_STORE_CACHE": iris_arch_policy(
            ArchVersion(12, 5)
        ).peer_signal_store,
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
        if name == "epochs":
            signature[name] = "*i32"
        elif name in ("M", "latent_stride", "prefix_stride", "shared_stride"):
            signature[name] = "i32"
            continue
        elif name == "eps":
            signature[name] = "fp32"
            continue
        else:
            signature[name] = "*bf16"
        attrs[(index,)] = [["tt.divisibility", 16]]
    source = gluon._runtime.GluonASTSource(
        fn, signature, constexprs=constants, attrs=attrs
    )
    kernel = triton.compile(
        source,
        target=triton.backends.compiler.GPUTarget("hip", "gfx1250", 32),
        options={"num_warps": 8},
    )
    assembly = kernel.asm["amdgcn"]
    (tmp_path / f"moe-gather-tail-wmma-norm{int(has_norm)}.amdgcn").write_text(
        assembly
    )
    assert re.search(r"\.vgpr_spill_count:\s+0\b", assembly)
    assert len(re.findall(r"\bv_wmma_f32_16x16x32_bf16\b", assembly)) == 14
    # 16 columns x 3584 K of weights, plus the norm weights, in 16-byte copies.
    lines = assembly.splitlines()
    copies = [i for i, line in enumerate(lines) if "global_load_async_to_lds_b128" in line]
    assert len(copies) == 28 + (14 if has_norm else 0)
    first_use = next(i for i, line in enumerate(lines) if "s_wait_loadcnt" in line)
    assert copies[-1] < first_use, "the weight block must issue before any load wait"


def _gather_tail_worker(rank: int, port: int) -> None:
    import os

    # The WMMA gather tail is off by default on gfx1250; this test opts in.
    os.environ["TOKENSPEED_K3_GATHER_TAIL"] = "1"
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
        dist.barrier(group=group, device_ids=[rank])
        _check_gather_tail(rank, device, group)
    finally:
        dist.destroy_process_group()


def _check_gather_tail(
    rank: int, device: torch.device, group: dist.ProcessGroup
) -> None:
    from tokenspeed_kernel.ops.communication._iris.kimi_k3 import (
        K3AttentionMix,
        prepare_k3_communication,
    )
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.moetail_gather import (
        iris_k3moe_wmma_lamport_gather,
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
    generator = torch.Generator(device=device).manual_seed(20261030)
    weight = (
        torch.randn((_HIDDEN, _LATENT), generator=generator, device=device) / 60
    ).to(torch.bfloat16)
    norm_weight = (torch.rand((_LATENT,), generator=generator, device=device) + 0.5).to(
        torch.bfloat16
    )

    partials = {}

    def reduce(rows, seed):
        """Lamport-reduce this rank's partials, as the MoE producers do."""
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
        inputs = producer.acquire_outputs(((rows, _LATENT), (rows, _HIDDEN)))
        for destination, partial in zip(inputs, partials[seed], strict=True):
            destination.copy_(partial)
        return state.reduce_moe(inputs)

    def ordinary(routed, shared, prefix):
        normed = rmsnorm(routed, norm_weight, _EPS)
        return kimi3_latent_projection_add3(normed, weight, prefix, shared)

    def gathered(routed, shared, prefix):
        assert state.can_moe_gather_tail(routed, shared, prefix, weight, norm_weight)
        return state.moe_gather_tail(
            routed, shared, prefix, weight, norm_weight=norm_weight, eps=_EPS
        )

    # CDNA5 gathers do not mix the next attention input yet.
    mix = K3AttentionMix(
        norm_weight.new_ones(_HIDDEN),
        norm_weight.new_ones(_HIDDEN),
        _EPS,
        torch.empty((32,), dtype=torch.float32, device=device),
        torch.empty((32,), dtype=torch.float32, device=device),
        torch.empty((32, _HIDDEN), dtype=torch.float32, device=device),
    )

    # Reductions and gathers share mailbox tile epochs: interleave them at varied rows.
    row_counts = (4, 1, 3, 2, 8, 5, 16, 17, 4, 32, 64, 3, 47, 192, 128, 136)
    for seed, rows in enumerate(row_counts):
        routed, shared = (t.clone() for t in reduce(rows, seed))
        prefix = torch.randn((rows, _HIDDEN), generator=generator, device=device).to(
            torch.bfloat16
        )
        result = gathered(routed, shared, prefix)
        expected = ordinary(routed, shared, prefix)
        normed = rmsnorm(routed, norm_weight, _EPS)
        exact = prefix.double() + shared.double() + normed.double() @ weight.double().T
        # At least as accurate as RMSNorm plus the add3 projection.
        error = (result.double() - exact).abs().max()
        assert error <= (expected.double() - exact).abs().max() * 1.01 + 1e-6
        # Rows round once after both adds, so only the FP32 sum order moves an
        # element off the correctly rounded sum. The WMMA add3 rounds the
        # projection and each addition instead, so its bits are no reference.
        assert state.can_moe_gather_tail(normed, shared, prefix, weight, None)
        projected = state.moe_gather_tail(
            normed, shared, prefix, weight, norm_weight=None, eps=None
        )
        assert (projected != exact.to(torch.bfloat16)).float().mean() < 0.002
        # The fused norm's sum order can flip one element, perturbing its whole row.
        changed = (result != projected).any(dim=1).sum().item()
        assert changed <= rows // 4 + 1
        replicas = [torch.empty_like(result) for _ in range(8)]
        dist.all_gather(replicas, result, group=group)
        for replica in replicas:
            assert torch.equal(replica, result), "ranks must hold identical rows"
        # Row bits are independent of batch width.
        narrow = 1 if rows <= 4 else 5
        assert torch.equal(
            gathered(routed[:narrow], shared[:narrow], prefix[:narrow]),
            result[:narrow],
        )
        if 4 < rows <= 32:
            assert not state.can_moe_gather_tail(
                routed, shared, prefix, weight, norm_weight, mix
            )

    # Wider batches and misaligned rows take the ordinary tail.
    routed = torch.zeros((193, _LATENT), dtype=torch.bfloat16, device=device)
    shared = torch.zeros((193, _HIDDEN), dtype=torch.bfloat16, device=device)
    prefix = torch.zeros_like(shared)
    assert not state.can_moe_gather_tail(routed, shared, prefix, weight, norm_weight)
    odd_rows = torch.zeros((4, _LATENT + 1), dtype=torch.bfloat16, device=device)[
        :, :_LATENT
    ]
    assert not state.can_moe_gather_tail(
        odd_rows, shared[:4], prefix[:4], weight, norm_weight
    )
    torch.cuda.synchronize()
    dist.barrier(group=group, device_ids=[rank])

    # Captured layers alternate reduce and gather, one rank late, without recompiling.
    layer_rows = (4, 3, 8, 16, 32, 64, 192, 13, 128, 2, 8, 24)
    for rows in layer_rows:
        routed, shared = reduce(rows, 200 + rows)
        gathered(routed, shared, torch.zeros_like(shared))
    prefixes = [
        torch.randn((rows, _HIDDEN), generator=generator, device=device).to(
            torch.bfloat16
        )
        for rows in layer_rows
    ]
    expected = []
    for layer, rows in enumerate(layer_rows):
        routed, shared = (t.clone() for t in reduce(rows, 300 + layer))
        expected.append(gathered(routed, shared, prefixes[layer]).clone())
    torch.cuda.synchronize()
    dist.barrier(group=group, device_ids=[rank])
    snapshots = [torch.empty_like(oracle) for oracle in expected]
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), assert_no_triton_compile(
        iris_k3moe_wmma_lamport_gather
    ):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for layer, rows in enumerate(layer_rows):
                if rank == (layer * 3 + 1) % 8:
                    torch.cuda._sleep(100_000)
                routed, shared = reduce(rows, 300 + layer)
                snapshots[layer].copy_(gathered(routed, shared, prefixes[layer]))
    torch.cuda.synchronize()
    dist.barrier(group=group, device_ids=[rank])
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        for snapshot, oracle in zip(snapshots, expected, strict=True):
            assert torch.equal(snapshot, oracle)
    dist.barrier(group=group, device_ids=[rank])


@pytest.mark.skipif(
    torch.cuda.device_count() < 8,
    reason="the K3 gather tail runs across eight CDNA5 GPUs",
)
def test_iris_moe_gather_tail() -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_gather_tail_worker, args=(port,), nprocs=8, join=True)
