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

"""Distributed K3 stage-2 dispatch, stream-order and Multimem buffer checks.

These run at TP4, TP8 and TP16 and check buffer lifetimes. The LL/BT/HT
contracts are covered by the allreduce_fusion kernel tests.
Run this file under torchrun with 4, 8, or 16 ranks.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist

H, L, EPS = 7168, 3584, 1e-6
# Width of the stub attention and shared-expert activations.
K = 512


def _world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def _setup() -> tuple[int, torch.device]:
    from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map

    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )

    if not dist.is_initialized():
        dist.init_process_group("nccl")
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    # A server gathers this at distributed init; the gates refuse to, because
    # they are also asked from dispatch, where the world is not all present.
    gather_fabric_map()
    # The runtime's collectives look groups up by rank tuple; serving registers
    # them during distributed init, which this test does not run. Register the
    # already-built world group rather than calling init_process_group: that
    # would also build gloo groups, which this test never uses and which stall
    # on a multi-node launch.
    group = tuple(range(_world_size()))
    if not process_group_manager.has_process_group("nccl", group):
        process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
    return dist.get_rank(), torch.device("cuda", local)


def _mapping_stub(world: int):
    """The MoE group used by the tail collectives."""
    return SimpleNamespace(
        moe=SimpleNamespace(
            # tokenspeed groups are tuples of global ranks, not ProcessGroups.
            tp_ep_group=tuple(range(world)),
            tp_ep_size=world,
            has_tp_ep=world > 1,
        )
    )


def _build_comm(device: torch.device):
    """Build the separate-reduce tail with real norm and projection modules."""
    from tokenspeed.runtime.distributed.comm_backend import get_global_backend
    from tokenspeed.runtime.layers.layernorm import RMSNorm
    from tokenspeed.runtime.layers.moe.latent import Kimi3LatentProjection
    from tokenspeed.runtime.models.kimi_k3_comm import K3MoeTailComm

    world = _world_size()
    comm = object.__new__(K3MoeTailComm)
    comm.hidden_size = H
    comm.routed_hidden = L

    with torch.device(device):
        up_proj = Kimi3LatentProjection(
            L,
            H,
            params_dtype=torch.bfloat16,
            shard_group=tuple(range(world)),
            shard_rank=dist.get_rank(),
            shard_size=world,
        )
        # RMSNorm takes its dtype from the default; the checkpoint's is bf16,
        # and its kernel rejects a weight that does not match the activation.
        norm = RMSNorm(L, eps=EPS).to(torch.bfloat16)
    gw = torch.Generator(device="cpu").manual_seed(7)
    up_weight = (torch.randn(H, L, generator=gw) * 0.02).to(device, torch.bfloat16)
    start, width = up_proj.shard_slice
    up_proj.weight.data.copy_(up_weight[start : start + width])
    norm.weight.data.copy_((torch.randn(L, generator=gw) * 0.1).to(device))
    comm.up_proj = up_proj
    comm.routed_norm = norm
    comm.mapping = _mapping_stub(world)
    comm.use_allreduce_fusion = False
    comm.defer_finalize = False
    comm.prepare(8193)
    assert get_global_backend().trtllm_ar.configure_group(
        dist.get_rank(),
        comm.mapping.moe.tp_ep_group,
        max_token_num=8193,
        hidden_dim=H + L,
    ), "Ordinary all-reduce must be armed before testing the stage-2 crossover"
    return comm, up_weight


def _inputs(rank: int, device: torch.device, m: int, seed: int):
    """Per-rank partials plus the rank-identical residual stream."""
    g = torch.Generator(device="cpu").manual_seed(seed + rank)
    routed = (torch.randn(m, L, generator=g) * 0.1).to(device, torch.bfloat16)
    shared = (torch.randn(m, H, generator=g) * 0.1).to(device, torch.bfloat16)
    gw = torch.Generator(device="cpu").manual_seed(seed)
    prefix = (torch.randn(m, H, generator=gw) * 0.1).to(device, torch.bfloat16)
    return routed, shared, prefix


def _reference(comm, up_weight, routed, shared, prefix):
    """All-reduce both partials, RMS-norm the latent, up-project, accumulate.

    Compute in FP32 from the full projection weight and per-rank partials.
    """
    routed_sum = routed.float().clone()
    shared_sum = shared.float().clone()
    dist.all_reduce(routed_sum)
    dist.all_reduce(shared_sum)
    var = routed_sum.pow(2).mean(dim=-1, keepdim=True)
    normed = routed_sum * torch.rsqrt(var + EPS) * comm.routed_norm.weight.float()
    up_w = up_weight.float()
    return prefix.float() + normed @ up_w.T + shared_sum


def _rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    scale = ref.abs().max().item()
    return (out.float() - ref).abs().max().item() / max(scale, 1e-6)


def _run_tail(comm, routed, shared, prefix, m, aux):
    main = torch.cuda.current_stream()
    aux.wait_stream(main)
    with torch.cuda.stream(aux):
        # Stand-in for the shared experts, which write into the tail's view.
        view = comm.acquire_shared_output(m)
        shared_partial = shared.clone() if view is None else view.copy_(shared)
        if m <= 32:
            shared_shard = comm.shared_rs(shared_partial)
    routed_latent = comm.routed_ar_fusion(routed.clone(), m)
    main.wait_stream(aux)
    if m <= 32:
        return comm.up_proj_ag(routed_latent, shared_shard, prefix)
    return comm.up_proj_inject_ar(
        routed_latent, shared_partial, prefix, attention_mix=None, next_mix=None
    )


collective = pytest.mark.skipif(
    _world_size() not in (4, 8, 16),
    reason="launch with torchrun world size 4, 8, or 16",
)


@collective
@pytest.mark.parametrize("m", [1, 5, 6, 32, 33, 256, 512, 1024, 1025, 8193])
def test_stage2_matches_reference_in_eager_and_graph(m):
    rank, dev = _setup()
    comm, up_weight = _build_comm(dev)
    routed, shared, prefix = _inputs(rank, dev, m, seed=33)
    aux = torch.cuda.Stream()
    ref = _reference(comm, up_weight, routed, shared, prefix)
    for _ in range(2):
        out = _run_tail(comm, routed, shared, prefix, m, aux)
        torch.cuda.synchronize()
        assert _rel_err(out, ref) < 0.05

    capture = torch.cuda.Stream()
    capture.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture):
        output = _run_tail(comm, routed, shared, prefix, m, aux)
        next_output = _run_tail(comm, routed, shared * 2, prefix, m, aux)
    try:
        for generation in range(2):
            new_inputs = _inputs(rank, dev, m, seed=100 + generation)
            for target, value in zip((routed, shared, prefix), new_inputs):
                target.copy_(value)
            expected = _run_tail(comm, routed, shared, prefix, m, aux).clone()
            next_expected = _run_tail(comm, routed, shared * 2, prefix, m, aux).clone()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(output, expected)
            assert torch.equal(next_output, next_expected)
    finally:
        torch.cuda.synchronize()
        graph.reset()


def _build_attn_comm():
    """The attention reduce, staging its o-projection in the tail's buffer."""
    from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm, K3MoeTailComm

    world = _world_size()
    comm = object.__new__(K3AttnComm)
    comm.mapping = SimpleNamespace(
        attn=SimpleNamespace(tp_group=tuple(range(world)), tp_size=world)
    )
    comm.hidden_size = H
    comm.iris_state = None
    assert comm.prepare_staged_projection(8193)
    assert K3AttnComm.staged_projection[0] == K3MoeTailComm._multimem_group_name
    return comm


class _Gate:
    """Router stand-in: one logit column, or this rank's block of the column route."""

    def __call__(self, hs: torch.Tensor) -> torch.Tensor:
        return hs[:, :1]

    def project_columns(self, hs: torch.Tensor, rank: int, ranks: int) -> torch.Tensor:
        return hs[:, 8 * rank : 8 * rank + 8].float()

    @staticmethod
    def gather_columns(block: torch.Tensor, group: tuple[int, ...]) -> torch.Tensor:
        stacked = block.new_empty(len(group), *block.shape)
        dist.all_gather_into_tensor(stacked, block.contiguous())
        return stacked.permute(1, 0, 2).reshape(block.shape[0], -1)


class _LatentDown:
    """Latent stand-in that, like the real one, gathers columns past the mailbox."""

    def __init__(self, weight: torch.Tensor, world: int) -> None:
        self.weight = weight
        self.column_group = tuple(range(world))
        self.shard_rank = dist.get_rank()
        self.shard_size = world

    def __call__(self, hs: torch.Tensor) -> tuple[torch.Tensor, None]:
        return torch.mm(hs, self.weight.t()), None

    def gathers_columns(self, num_tokens: int) -> bool:
        from tokenspeed.runtime.layers.moe.latent import DOWN_MAILBOX_MAX_TOKENS

        return num_tokens > DOWN_MAILBOX_MAX_TOKENS

    def publishes_to_mailbox(self, num_tokens: int) -> bool:
        """Never: this stand-in projects locally, without the one-hop mailbox."""
        return False


def _build_layer(
    rank: int, device: torch.device, tail
) -> tuple[SimpleNamespace, tuple[torch.Tensor, ...], SimpleNamespace]:
    """Stub o-projection, AttnRes weights and experts around the real tail."""
    from tokenspeed.runtime.layers.dense import UnquantizedLinearMethod
    from tokenspeed.runtime.utils.cuda_stream import StreamFork

    g = torch.Generator(device="cpu").manual_seed(500 + rank)
    gw = torch.Generator(device="cpu").manual_seed(11)

    def weight(*shape, generator, scale=None):
        scale = shape[-1] ** -0.5 if scale is None else scale
        value = torch.randn(*shape, generator=generator) * scale
        return value.to(device, torch.bfloat16)

    o_proj = SimpleNamespace(
        quant_method=UnquantizedLinearMethod(),
        weight=weight(H, K, generator=g),
        bias=None,
        reduce_results=False,
        input_is_parallel=True,
    )
    mix = (
        weight(H, generator=gw, scale=0.05),
        1 + weight(H, generator=gw, scale=0.1),
        1 + weight(H, generator=gw, scale=0.1),
    )
    shared_down = weight(H, K, generator=g)
    routed_down = weight(L, H, generator=gw)
    moe = SimpleNamespace(
        mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=1), moe=tail.mapping.moe),
        execution_plan=SimpleNamespace(use_native=False),
        native_latent_moe=None,
        decode_moe=None,
        stream_fork=StreamFork(torch.cuda.Stream()),
        _topk_ready=torch.cuda.Event(),
        comm=tail,
        _routing_output_format=lambda ctx: SimpleNamespace(is_standard=lambda: True),
        _latent_input_projections=lambda hs, shared_out=None: None,
        gate=_Gate(),
        topk=mock.Mock(
            side_effect=lambda hs, logits, output_format=None, num_token_non_padded=None: torch.sigmoid(
                logits[:, :1]
            ).to(
                hs.dtype
            ),
            topk_config=SimpleNamespace(takes_logit_partials=False),
        ),
        shared_experts=lambda hs, down_out=None: torch.mm(
            hs[:, :K], shared_down.t(), out=down_out
        ),
        routed_expert_down_proj=_LatentDown(routed_down, _world_size()),
        _routed_experts=lambda routed_in, topk, *args, do_finalize, defer_topk_reduce: (
            routed_in * topk
        ),
    )
    return o_proj, mix, moe


def _two_layers(
    attn,
    o_proj: SimpleNamespace,
    mix: tuple[torch.Tensor, ...],
    moe: SimpleNamespace,
    hidden: torch.Tensor,
    blocks: torch.Tensor,
    path: str,
) -> torch.Tensor:
    """Two prefill layers, each from its o-projection through the MoE tail."""
    from tokenspeed_kernel.ops.residual import attn_res_fwd

    from tokenspeed.runtime.models.kimi_k3 import KimiLinearMoE

    m = hidden.shape[0]
    res_weight, rms_weight, out_norm_weight = mix
    for _ in range(2):
        out = attn.acquire_projection_output(hidden, o_proj)
        partial = torch.mm(hidden[:, :K], o_proj.weight.t(), out=out)
        prefix = None if path == "block_write" else hidden
        direct = out is not None
        if path == "accumulate":
            residual, _ = attn.attn_reduce(partial, prefix, producer_direct=direct)
            delta = None
        else:
            residual, delta = attn.reduce_for_attnres(
                partial, prefix, producer_direct=direct
            )
        h = attn_res_fwd(
            residual,
            blocks,
            res_weight,
            rms_weight,
            EPS,
            out_norm_weight=out_norm_weight,
            delta=delta,
        )
        hidden = KimiLinearMoE.forward(moe, h, residual, m, m, prefix_is_sharded=False)
    return hidden


@collective
@pytest.mark.parametrize("path", ["block_write", "attnres_delta", "accumulate"])
@pytest.mark.parametrize("m", [1024, 1025, 8193])
def test_attention_sum_leaves_the_buffer_before_the_shared_partial(m: int, path: str):
    from tokenspeed.runtime.models import kimi_k3_comm

    rank, dev = _setup()
    tail, _ = _build_comm(dev)
    attn = _build_attn_comm()
    layer = (attn, *_build_layer(rank, dev, tail))

    def inputs(seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        hidden = torch.randn(m, H, generator=g, device=dev, dtype=torch.bfloat16)
        blocks = torch.randn(2, m, H, generator=g, device=dev, dtype=torch.bfloat16)
        return hidden, blocks

    def copied_out(hidden, blocks):
        # Like the base path, copy every Multimem sum out of the staging buffer.
        reduce = kimi_k3_comm.multimem_all_reduce_staged
        with mock.patch.object(
            kimi_k3_comm,
            "multimem_all_reduce_staged",
            lambda view, group: reduce(view, group).clone(),
        ):
            return _two_layers(*layer, hidden.clone(), blocks, path).clone()

    hidden, blocks = inputs(seed=1)
    expected = copied_out(hidden, blocks)
    assert torch.equal(_two_layers(*layer, hidden.clone(), blocks, path), expected)

    capture = torch.cuda.Stream()
    capture.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with (
        mock.patch(
            "tokenspeed.runtime.models.kimi_k3.get_is_cuda_graph_phase",
            return_value=True,
        ),
        mock.patch(
            "tokenspeed.runtime.models.kimi_k3.get_is_capture_mode", return_value=True
        ),
        torch.cuda.graph(graph, stream=capture),
    ):
        output = _two_layers(*layer, hidden, blocks, path)
    for seed in (2, 3):
        new_hidden, new_blocks = inputs(seed)
        expected = copied_out(new_hidden, new_blocks)
        hidden.copy_(new_hidden)
        blocks.copy_(new_blocks)
        graph.replay()
        assert torch.equal(output, expected)


@collective
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("m", [1, 32, 33, 1025, 8193])
def test_shared_branch_overlap_matches_serial_outside_the_decode_graph(m, graph):
    """Eager and prefill-graph forwards overlap the shared branch bit for bit."""
    from tokenspeed.runtime.models.kimi_k3 import KimiLinearMoE
    from tokenspeed.runtime.utils.cuda_stream import StreamFork

    rank, dev = _setup()
    tail, _ = _build_comm(dev)
    _, _, moe = _build_layer(rank, dev, tail)
    g = torch.Generator(device=dev).manual_seed(m)
    hidden = torch.randn(m, H, generator=g, device=dev, dtype=torch.bfloat16)
    residual = torch.randn(m, H, generator=g, device=dev, dtype=torch.bfloat16)

    def forward(fork):
        moe.stream_fork = fork
        # The eager run also warms the auxiliary stream before any capture.
        eager = KimiLinearMoE.forward(
            moe, hidden, residual, m, m, prefix_is_sharded=False
        ).clone()
        if not graph:
            return eager
        capture = torch.cuda.Stream()
        capture.wait_stream(torch.cuda.current_stream())
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured, stream=capture):
            output = KimiLinearMoE.forward(
                moe, hidden, residual, m, m, prefix_is_sharded=False
            )
        captured.replay()
        torch.cuda.synchronize()
        return output.clone()

    serial = forward(StreamFork(None))
    assert torch.equal(forward(StreamFork(torch.cuda.Stream())), serial)


@collective
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("m", [1281, 8193])
def test_column_router_gathers_every_rank_block_bit_for_bit(m, graph, monkeypatch):
    """Each rank's expert block lands unchanged in every rank's logits."""
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.models.kimi_k3 import KimiLinearMoEGate
    from tokenspeed.runtime.utils.env import global_server_args_dict

    rank, dev = _setup()
    world = _world_size()
    group = tuple(range(world))
    # The gather's workspace is sized from the serving limits, as at server start.
    mapping = Mapping(
        rank=rank,
        world_size=world,
        attn_tp_size=world,
        nprocs_per_node=torch.cuda.device_count(),
    )
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    monkeypatch.setitem(global_server_args_dict, "chunked_prefill_size", 8193)
    monkeypatch.setitem(global_server_args_dict, "max_num_seqs", 64)
    monkeypatch.setitem(global_server_args_dict, "speculative_algorithm", None)
    gate = KimiLinearMoEGate(H, 896).to(dev)
    gw = torch.Generator(device="cpu").manual_seed(5)
    gate.weight.data.copy_((torch.randn(896, H, generator=gw) * H**-0.5).to(dev))
    gate.weight.data = gate.weight.data.to(torch.bfloat16)
    g = torch.Generator(device="cpu").manual_seed(m)
    hidden = torch.randn(m, H, generator=g).to(dev, torch.bfloat16)
    expected = torch.cat(
        [gate.project_columns(hidden, r, world) for r in range(world)], dim=-1
    )

    def gathered():
        return gate.gather_columns(gate.project_columns(hidden, rank, world), group)

    logits = gathered().clone()
    if graph:
        capture = torch.cuda.Stream()
        capture.wait_stream(torch.cuda.current_stream())
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured, stream=capture):
            output = gathered()
        captured.replay()
        torch.cuda.synchronize()
        logits = output.clone()
    assert logits.dtype == torch.float32 and logits.shape == (m, 896)
    assert torch.equal(logits, expected)
    # The replicated router tiles K differently: FP32 accumulation-order noise only.
    torch.testing.assert_close(logits, gate(hidden), rtol=1e-4, atol=1e-4)
