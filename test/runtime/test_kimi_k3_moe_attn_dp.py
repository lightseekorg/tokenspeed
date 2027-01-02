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

"""Attention-DP MoE ownership and collective ordering."""

import os
import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci
from tokenspeed_kernel.ops.moe.types import MoEInputQuantizer
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform

register_cuda_ci(est_time=30, suite="runtime-1gpu")

from tokenspeed.runtime.configs.kimi_k3_config import KimiLinearConfig
from tokenspeed.runtime.distributed.comm_backend import get_global_backend
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.query_shard import scatter_count
from tokenspeed.runtime.layers.moe.latent import Kimi3LatentProjection
from tokenspeed.runtime.layers.moe.topk import StandardTopKOutput, TopKOutputFormat
from tokenspeed.runtime.layers.moe.utils import All2AllBackend, MoeBackend
from tokenspeed.runtime.models import kimi_k3
from tokenspeed.runtime.models.kimi_k3 import KimiLinearMoE, attn_tp_route_slices


# (attention DP, MoE EP, world): the expert group must span every attention rank.
@pytest.mark.parametrize("dp,ep,world", [(4, 2, 4), (2, 2, 4), (4, 4, 8), (2, 8, 16)])
def test_attn_dp_rejects_partial_world_layout_before_backend_setup(
    monkeypatch, dp: int, ep: int, world: int
) -> None:
    backend = mock.Mock(side_effect=AssertionError("backend setup reached"))
    monkeypatch.setattr(kimi_k3, "get_moe_backend", backend)
    with pytest.raises(ValueError, match="MoE TP 1 and MoE EP == world size"):
        KimiLinearMoE(
            config=SimpleNamespace(),
            mapping=Mapping(
                rank=0, world_size=world, attn_dp_size=dp, moe_tp_size=1, moe_ep_size=ep
            ),
            layer_index=0,
            model_scope="test",
            moe_block_count=1,
            quant_config=None,
            prefix="moe",
            alt_stream=None,
        )
    backend.assert_not_called()


@pytest.mark.parametrize(
    "moe_backend,backend",
    [
        (moe, a2a)
        for moe in ("flashinfer_trtllm", "mega_moe")
        for a2a in ("none", "agrs", "flashinfer")
    ]
    + [("gluon_petit", a2a) for a2a in ("none", "agrs", "flashinfer", "gluon_petit")],
)
@pytest.mark.parametrize("fabric_available", [False, True])
@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("attn_tp", [1, 2])
def test_attn_dp_replicates_dense_weights_and_selects_transport(
    monkeypatch,
    backend: str,
    fabric_available: bool,
    moe_backend: str,
    weights_dtype: torch.dtype,
    attn_tp: int,
) -> None:
    mega_moe = moe_backend in {"mega_moe", "gluon_petit"}
    expected_a2a = "gluon_petit" if moe_backend == "gluon_petit" else "none"

    class Experts(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.kwargs = kwargs
            self.supports_precomputed_topk = True
            self.topk_output_format = TopKOutputFormat.STANDARD
            self.plan = {"a2a_backend": expected_a2a}
            self.topk_weights_dtype = weights_dtype
            self.sorted_route_rows = frozenset()
            self.input_quantizer = None

    monkeypatch.setattr(
        kimi_k3,
        "get_moe_backend",
        lambda: MoeBackend(moe_backend),
    )
    plan = kimi_k3.Kimi3MoEExecutionPlan(
        use_mega_moe=moe_backend == "mega_moe",
        owns_ep_communication=mega_moe,
        use_native=False,
        use_trtllm=not mega_moe,
        use_cutedsl=False,
        overlap_shared_experts=False,
        joint_moe_reduce=False,
        decode_chain=False,
    )
    forbidden = mock.Mock(side_effect=AssertionError("TP-only setup reached"))
    monkeypatch.setattr(
        kimi_k3.Kimi3MoEExecutionPlan, "build", mock.Mock(return_value=plan)
    )
    monkeypatch.setattr(kimi_k3.KimiK3LatentDownOp, "initialize", forbidden)
    monkeypatch.setattr(kimi_k3, "K3MoeTailComm", forbidden)
    monkeypatch.setattr(kimi_k3, "LatentMoELayer", forbidden)
    monkeypatch.setattr(kimi_k3, "MoELayer", Experts)
    transport = object() if fabric_available else None
    factory = mock.Mock(return_value=transport)
    monkeypatch.setattr(kimi_k3, "get_flashinfer_moe_alltoall", factory)
    monkeypatch.setattr(kimi_k3, "get_all2all_backend", lambda: All2AllBackend(backend))
    monkeypatch.setattr(
        "tokenspeed.runtime.distributed.process_group_manager.process_group_manager.get_device_process_group",
        mock.Mock(return_value=object()),
    )
    monkeypatch.setitem(kimi_k3.global_server_args_dict, "enforce_eager", False)
    monkeypatch.setitem(kimi_k3.global_server_args_dict, "max_prefill_tokens", 8192)
    monkeypatch.setitem(kimi_k3.global_server_args_dict, "max_num_seqs", 128)
    monkeypatch.setitem(
        kimi_k3.global_server_args_dict, "speculative_num_draft_tokens", 4
    )
    # Two attention replicas; the expert group spans every attention rank.
    mapping = Mapping(
        rank=1,
        world_size=2 * attn_tp,
        attn_tp_size=attn_tp,
        moe_tp_size=1,
        moe_ep_size=2 * attn_tp,
    )
    expected_error = (mega_moe and backend != expected_a2a) or (
        not mega_moe and backend == "flashinfer" and not fabric_available
    )
    with (
        pytest.raises(
            ValueError,
            match="owns dispatch/combine" if mega_moe else "sharing a CUDA fabric",
        )
        if expected_error
        else nullcontext()
    ):
        layer = KimiLinearMoE(
            config=KimiLinearConfig(
                hidden_size=64,
                routed_expert_hidden_size=32,
                moe_intermediate_size=32,
                num_experts=8,
                num_experts_per_token=2,
                num_shared_experts=1,
            ),
            mapping=mapping,
            layer_index=1,
            model_scope="test",
            moe_block_count=1,
            quant_config=None,
            prefix="moe",
            alt_stream=None,
        )
    if expected_error:
        return
    if mega_moe or backend == "agrs":
        factory.assert_not_called()
        assert layer.moe_alltoall is None
    else:
        factory.assert_called_once()
        assert layer.moe_alltoall is transport
    forbidden.assert_not_called()
    assert not layer._shard_latent_projections
    assert not layer.routed_expert_down_proj.narrowed
    assert not layer.routed_expert_up_proj.narrowed
    assert layer.routed_expert_down_proj.weight.shape == (32, 64)
    assert layer.routed_expert_up_proj.weight.shape == (64, 32)
    # Shared experts shard over the replica's attention-TP group.
    assert layer.shared_experts.gate_up_proj.weight.shape == (64 // attn_tp, 64)
    assert layer.shared_experts.down_proj.weight.shape == (64, 32 // attn_tp)
    assert layer.shared_experts.down_proj.tp_size == attn_tp
    assert layer.shared_experts.down_proj.tp_group == mapping.attn.tp_group
    assert layer.experts.kwargs["routing_mode"] == "precomputed_topk"
    assert layer.topk.topk_config.topk_weights_dtype == weights_dtype
    assert layer.comm is None
    assert layer.native_latent_moe is None


@pytest.mark.parametrize(
    "backend,dp,match",
    [
        ("agrs", 1, "requires attention DP"),
        ("flashinfer", 1, "requires attention DP"),
    ],
)
def test_k3_rejects_unsupported_transport_layout(monkeypatch, backend, dp, match):
    monkeypatch.setattr(kimi_k3, "get_all2all_backend", lambda: All2AllBackend(backend))
    with pytest.raises(ValueError, match=match):
        KimiLinearMoE(
            config=SimpleNamespace(),
            mapping=SimpleNamespace(
                world_size=2,
                attn=SimpleNamespace(dp_size=dp, tp_size=2 // dp),
                moe=SimpleNamespace(ep_size=2, tp_ep_size=2),
            ),
            layer_index=0,
            model_scope="test",
            moe_block_count=1,
            quant_config=None,
            prefix="moe",
            alt_stream=None,
        )


@pytest.mark.parametrize("counts", [(1, 1), (0, 1), (1, 3)])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("weights_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_norm", [False, True])
@pytest.mark.parametrize("use_alltoall", [False, True])
@pytest.mark.parametrize("nvfp4", [False, True])
@pytest.mark.parametrize("shared_tp", [False, True])
@pytest.mark.parametrize(
    "graph_phase,capture_mode", [(False, False), (True, False), (True, True)]
)
def test_attn_dp_exchanges_latents_and_returns_reduced_local_rows(
    monkeypatch,
    counts: tuple[int, int],
    rank: int,
    weights_dtype: torch.dtype,
    with_norm: bool,
    use_alltoall: bool,
    nvfp4: bool,
    shared_tp: bool,
    graph_phase: bool,
    capture_mode: bool,
) -> None:
    rows, capacity = counts[rank], max(counts)
    events = []

    @contextmanager
    def scope(*, enable, overlap):
        assert enable == graph_phase
        assert overlap == capture_mode
        fork.overlaps = enable and overlap
        events.append("fork")
        yield fork
        events.append("join")

    @contextmanager
    def branch():
        events.append("branch")
        yield
        events.append("branch_done")

    @contextmanager
    def branch_after_main():
        events.append("branch_after_main")
        with branch():
            yield

    shared_carveouts = []

    def shared(value, *, down_out):
        events.append("shared")
        shared_carveouts.append(torch._C._get_sm_carveout_experimental())
        return value * 3

    def shared_gather(value, physical_counts):
        events.append("shared_gather")
        assert physical_counts == list(counts)
        return value

    def shared_reduce(value, local_rows):
        events.append("shared_reduce")
        assert local_rows == rows
        return value

    fork = SimpleNamespace(
        scope=scope,
        branch=branch,
        branch_after_main=branch_after_main,
        join=lambda: events.append("join_branch"),
        record_checkpoint=lambda: events.append("record_gather"),
        join_checkpoint=lambda: events.append("join_gather"),
    )
    monkeypatch.setattr(kimi_k3, "get_is_cuda_graph_phase", lambda: graph_phase)
    monkeypatch.setattr(kimi_k3, "get_is_capture_mode", lambda: capture_mode)
    group = (0, 1)
    width = 32 if nvfp4 else 2
    latent = torch.zeros(2, capacity, width, dtype=torch.bfloat16)
    ids = torch.zeros(2, capacity, 2, dtype=torch.int32)
    weights = torch.zeros(2, capacity, 2, dtype=weights_dtype)
    for owner, count in enumerate(counts):
        latent[owner, :count] = torch.tensor([owner + 1, owner + 2]).repeat(width // 2)
        ids[owner, :count] = torch.tensor([1, 0], dtype=torch.int32)
        weights[owner, :count] = torch.tensor([0.271828, 0.728172], dtype=weights_dtype)
    hidden = torch.cat((latent[rank, :rows], latent[rank, :rows]), dim=-1)
    prefix = hidden + 10
    packed = torch.zeros(2, capacity, width // 2, dtype=torch.uint8)
    scales = torch.zeros(2, capacity, width // 16, dtype=torch.uint8)
    for owner, count in enumerate(counts):
        packed[owner, :count] = owner + 3
        scales[owner, :count] = owner + 7
    activation_payloads = (
        [("AG_packed", packed), ("AG_scales", scales)]
        if nvfp4
        else [("AG_latent", latent)]
    )
    gathers = iter([*activation_payloads, ("AG_ids", ids), ("AG_weights", weights)])
    quant_scale = torch.tensor(0.125)

    def quantize(tensor, scale, *, is_sf_swizzled_layout, enable_pdl, out=None):
        events.append("quantize")
        assert out is None
        assert scale is quant_scale and not is_sf_swizzled_layout
        torch.testing.assert_close(tensor, latent[rank, :rows])
        return packed[rank, :rows], scales[rank, :rows]

    quantizer = mock.Mock(side_effect=quantize)
    monkeypatch.setattr(kimi_k3, "fp4_quantize", quantizer)

    def gather(tensor, group, *, dim):
        name, expected = next(gathers)
        events.append(name)
        assert group == (0, 1)
        assert dim == 0
        torch.testing.assert_close(tensor, expected[rank])
        if rows == capacity:
            assert tensor.data_ptr() == expected[rank].data_ptr()
        return expected.reshape(2 * capacity, expected.shape[-1])

    def experts(
        routed,
        routing,
        *,
        num_global_tokens,
        max_num_tokens_per_gpu,
        do_finalize,
        defer_topk_reduce,
        routing_prepared,
    ):
        events.append("experts")
        assert num_global_tokens == 2 * capacity
        assert max_num_tokens_per_gpu == capacity
        assert do_finalize and not defer_topk_reduce
        assert routing.router_logits is None
        if nvfp4:
            torch.testing.assert_close(routed[0], packed.reshape(-1, width // 2))
            torch.testing.assert_close(routed[1], scales.reshape(-1, width // 16))
            routed = latent.reshape(-1, width)
        torch.testing.assert_close(routed, latent.reshape(-1, width))
        torch.testing.assert_close(routing.topk_ids, ids.reshape(-1, 2))
        torch.testing.assert_close(routing.topk_weights, weights.reshape(-1, 2))
        return routed * (rank + 1)

    def scatter(partial, *, group):
        events.append("RS")
        assert group == (0, 1)
        torch.testing.assert_close(partial, latent.reshape(-1, width) * (rank + 1))
        return latent[rank] * 3

    def dispatch(local_hidden, local_ids, local_weights, max_tokens):
        events.append("dispatch")
        assert max_tokens == capacity
        if nvfp4:
            torch.testing.assert_close(local_hidden[0], packed[rank, :rows])
            torch.testing.assert_close(local_hidden[1], scales[rank, :rows])
            received = (packed.reshape(-1, width // 2), scales.reshape(-1, width // 16))
        else:
            torch.testing.assert_close(local_hidden, latent[rank, :rows])
            received = latent.reshape(-1, width)
        torch.testing.assert_close(local_ids, ids[rank, :rows])
        # The weights travel in FP32, which the sentinel protocol takes: the router's FP32 storage itself.
        assert local_weights.dtype == torch.float32
        assert torch.equal(local_weights, weights[rank, :rows].float())
        if rows:
            assert local_weights is stored[0]
        return received, ids.reshape(-1, 2), weights.reshape(-1, 2).float()

    def combine(partial):
        events.append("combine")
        torch.testing.assert_close(partial, latent.reshape(-1, width) * (rank + 1))
        return latent[rank, :rows] * 3

    def norm(value):
        events.append("norm")
        torch.testing.assert_close(value, latent[rank, :rows] * 3)
        return torch.nn.functional.rms_norm(value.float(), (width,), eps=1e-6).to(
            value.dtype
        )

    def up(value, residual, shared, *, norm_weight, eps):
        events.append("up")
        assert norm_weight is None and eps is None
        torch.testing.assert_close(shared, hidden * 3)
        return residual + torch.cat((value, value), dim=-1) + shared

    stored = []

    def route(*args, out, **kwargs):
        # As the router: supplied buffers receive the routes, else weights_dtype tensors return.
        if out is None:
            return StandardTopKOutput(weights[rank, :rows], ids[rank, :rows], None)
        out[0].copy_(weights[rank, :rows])
        out[1].copy_(ids[rank, :rows])
        stored.append(out[0])
        return StandardTopKOutput(out[0], out[1], None)

    topk = mock.Mock(side_effect=route)
    topk.writes_output_buffers = mock.Mock(return_value=True)
    topk.topk_config = SimpleNamespace(
        topk_weights_dtype=weights_dtype, topk_indices_dtype=torch.int32
    )
    layer = SimpleNamespace(
        mapping=SimpleNamespace(
            world_size=2,
            attn=SimpleNamespace(
                dp_rank=rank, dp_size=2, tp_rank=0, tp_size=1, tp_group=(rank,)
            ),
            moe=SimpleNamespace(ep_group=group),
        ),
        execution_plan=SimpleNamespace(use_mega_moe=False, owns_ep_communication=False),
        moe_alltoall=(
            SimpleNamespace(dispatch=dispatch, combine=combine)
            if use_alltoall
            else None
        ),
        stream_fork=fork,
        routed_hidden=width,
        top_k=2,
        topk=topk,
        expert_dispatch_info=None,
        experts=SimpleNamespace(
            plan={"weight_dtype": "nvfp4" if nvfp4 else "unquant"},
            w13_input_scale_quant=quant_scale,
            input_quantizer=None,
        ),
        gate=mock.Mock(return_value=torch.empty(rows, 2)),
        routed_expert_down_proj=mock.Mock(return_value=(latent[rank, :rows], None)),
        packed_route_projection_weight=None,
        shared_experts=mock.Mock(side_effect=shared),
        _routed_experts=experts,
        routed_expert_norm=norm if with_norm else None,
        routed_expert_up_proj=SimpleNamespace(forward_add3=up),
    )
    monkeypatch.setattr(kimi_k3, "all_gather", gather)
    # Attention TP 1 builds no 2-part pack, so the front keeps the separate projections.
    monkeypatch.setattr(
        kimi_k3,
        "try_latent_moe_route_projections",
        mock.Mock(side_effect=AssertionError("the packed front needs the 2-part pack")),
    )
    layer.shared_experts.shared_parallel = object() if shared_tp else None
    layer.shared_experts.shared_communication = SimpleNamespace(
        gather_inputs=shared_gather, reduce_outputs=shared_reduce
    )
    monkeypatch.setattr(kimi_k3, "reduce_scatter", scatter)
    monkeypatch.setattr(
        kimi_k3, "all_reduce", mock.Mock(side_effect=AssertionError("all-reduce"))
    )
    ctx = SimpleNamespace(
        collective_global_num_tokens=list(counts), global_num_tokens=[99, 99]
    )
    result = KimiLinearMoE._forward_attn_dp(
        layer, hidden, prefix, ctx, prefix_is_sharded=False, next_mix=None
    )

    # Shared GEMMs overlapping the all-to-all leave it half the SMs, and only there.
    beside_dispatch = use_alltoall and graph_phase and capture_mode and not shared_tp
    assert shared_carveouts == (
        [current_platform().sm_count // 2 if beside_dispatch else None]
        if rows or shared_tp
        else []
    )
    assert torch._C._get_sm_carveout_experimental() is None
    expected_latent = latent[rank, :rows] * 3
    if with_norm:
        expected_latent = torch.nn.functional.rms_norm(
            expected_latent.float(), (width,), eps=1e-6
        ).to(hidden.dtype)
    expected = (
        prefix + torch.cat((expected_latent, expected_latent), dim=-1) + hidden * 3
    )
    torch.testing.assert_close(result, expected)
    expected_events = (
        ["dispatch", "experts", "combine"]
        if use_alltoall
        else [name for name, _ in activation_payloads]
        + ["AG_ids", "AG_weights", "experts", "RS"]
    )
    if nvfp4 and rows:
        expected_events.insert(0, "quantize")
        quantizer.assert_called_once()
    else:
        quantizer.assert_not_called()
    if rows and with_norm:
        expected_events.append("norm")
    if shared_tp:
        expected_events.insert(1 if nvfp4 and rows else 0, "join_gather")
        before_bmm = expected_events.index("experts")
        expected_events[before_bmm:before_bmm] = [
            "join_branch",
            "branch_after_main",
            "branch",
            "shared_reduce",
            "branch_done",
        ]
        expected_events.insert(expected_events.index("experts") + 1, "join_branch")
        expected_events = [
            "fork",
            "branch",
            "shared_gather",
            "record_gather",
            "shared",
            "branch_done",
            *expected_events,
            "join",
        ]
    else:
        if rows:
            # The shared branch opens after the routed front, before routed communication.
            before_send = 1 if nvfp4 and not use_alltoall else 0
            expected_events[before_send:before_send] = [
                "branch_after_main",
                "branch",
                "shared",
                "branch_done",
            ]
        expected_events = ["fork", *expected_events, "join"]
    if rows:
        expected_events.append("up")
    assert events == expected_events
    if rows:
        # Attention TP 1 routes the whole replica (a view of its rows).
        for projection in (layer.gate, layer.routed_expert_down_proj):
            projection.assert_called_once()
            torch.testing.assert_close(projection.call_args.args[0], hidden)
        layer.shared_experts.assert_called_once_with(hidden, down_out=None)
    else:
        layer.gate.assert_not_called()
        topk.assert_not_called()
        layer.routed_expert_down_proj.assert_not_called()
        if shared_tp:
            layer.shared_experts.assert_called_once_with(hidden, down_out=None)
        else:
            layer.shared_experts.assert_not_called()


@pytest.mark.parametrize("counts", [(1, 1), (0, 1), (1, 3)])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("use_alltoall", [False, True])
@pytest.mark.parametrize("writes_buffers", [False, True])
def test_attn_dp_dispatches_the_experts_quantized_input(
    monkeypatch,
    counts: tuple[int, int],
    rank: int,
    use_alltoall: bool,
    writes_buffers: bool,
) -> None:
    """The all-to-all moves the experts' own quantized pair, which reaches
    the experts as received; the all-gather fallback still moves BF16 rows."""
    rows, capacity = counts[rank], max(counts)
    width = 4
    events = []

    @contextmanager
    def scope(*, enable, overlap):
        fork.overlaps = enable and overlap
        yield fork

    @contextmanager
    def branch():
        yield

    fork = SimpleNamespace(scope=scope, branch=branch, branch_after_main=branch)
    monkeypatch.setattr(kimi_k3, "get_is_cuda_graph_phase", lambda: False)
    monkeypatch.setattr(kimi_k3, "get_is_capture_mode", lambda: False)
    latent = torch.zeros(2, capacity, width, dtype=torch.bfloat16)
    data = torch.zeros(2, capacity, width, dtype=torch.uint8)
    scales = torch.zeros(2, capacity, 1, dtype=torch.uint8)
    ids = torch.zeros(2, capacity, 2, dtype=torch.int32)
    weights = torch.zeros(2, capacity, 2, dtype=torch.bfloat16)
    # Subnormal, smallest-normal and one-ulp weights reach the experts bit for bit.
    stored = torch.tensor([9.2e-41, 1.1755e-38, 0.50390625, 0.99609375]).bfloat16()
    # FP32 weights between BF16 neighbours, two of them ties, round once after the exchange.
    precise = torch.tensor(
        [0.50390625 + 2**-10, 0.75 + 2**-9, 0.75390625 + 2**-9, 0.99609375 - 2**-11]
    )
    sent = torch.zeros(2, capacity, 2)
    # A router that writes no buffers hands over BF16 weights, which the layer casts for the exchange.
    buffered = use_alltoall and writes_buffers
    for owner, count in enumerate(counts):
        latent[owner, :count] = owner + 1
        data[owner, :count] = owner + 3
        scales[owner, :count] = owner + 7
        ids[owner, :count] = torch.tensor([1, 0], dtype=torch.int32)
        weights[owner, :count] = stored[2 * owner : 2 * owner + 2]
        sent[owner, :count] = (
            precise[2 * owner : 2 * owner + 2]
            if buffered
            else stored[2 * owner : 2 * owner + 2].float()
        )
    hidden = torch.cat((latent[rank, :rows], latent[rank, :rows]), dim=-1)
    prefix = hidden + 10
    received_pair = (data.reshape(-1, width), scales.reshape(-1, 1))

    def quantize_input(value, enable_pdl):
        events.append("quantize")
        torch.testing.assert_close(value, latent[rank, :rows])
        return data[rank, :rows], scales[rank, :rows]

    def dispatch(local_hidden, local_ids, local_weights, max_tokens):
        events.append("dispatch")
        assert max_tokens == capacity
        torch.testing.assert_close(local_hidden[0], data[rank, :rows])
        torch.testing.assert_close(local_hidden[1], scales[rank, :rows])
        # The top-k's FP32 storage reaches the transport without a cast; BF16 routes are cast.
        assert local_weights.dtype == torch.float32
        assert torch.equal(local_weights, sent[rank, :rows])
        if rows and buffered:
            assert local_weights is stored_weights
        return received_pair, ids.reshape(-1, 2), sent.reshape(-1, 2)

    gathers = iter([latent, ids, weights])

    def gather(tensor, group, *, dim):
        events.append("AG")
        expected = next(gathers)
        torch.testing.assert_close(tensor, expected[rank])
        return expected.reshape(2 * capacity, expected.shape[-1])

    def experts(routed, routing, **_):
        events.append("experts")
        if use_alltoall:
            assert routed is received_pair
        else:
            torch.testing.assert_close(routed, latent.reshape(-1, width))
        assert routing.topk_weights.dtype == torch.bfloat16
        arrived = sent.reshape(-1, 2).bfloat16() if use_alltoall else weights
        assert torch.equal(
            routing.topk_weights.view(torch.int16),
            arrived.reshape(-1, 2).view(torch.int16),
        )
        return latent.reshape(-1, width)

    def scatter(partial, *, group):
        events.append("RS")
        return latent[rank] * 3

    def combine(partial):
        events.append("combine")
        return latent[rank, :rows] * 3

    def up(value, residual, shared, *, norm_weight, eps):
        return residual + torch.cat((value, value), dim=-1) + shared

    def shared_mlp(value, *, down_out):
        events.append("shared")
        return value * 3

    stored_weights = None

    def route(*args, out, **kwargs):
        nonlocal stored_weights
        # The all-to-all hands FP32 storage to a router that writes buffers; other cases none.
        assert (out is not None) == buffered
        if out is None:
            return StandardTopKOutput(weights[rank, :rows], ids[rank, :rows], None)
        assert out[0].dtype == torch.float32 and out[0].shape == (rows, 2)
        out[0].copy_(sent[rank, :rows])
        out[1].copy_(ids[rank, :rows])
        stored_weights = out[0]
        return StandardTopKOutput(out[0], out[1], None)

    topk = mock.Mock(side_effect=route)
    topk.writes_output_buffers = mock.Mock(return_value=writes_buffers)
    topk.topk_config = SimpleNamespace(
        topk_weights_dtype=torch.bfloat16, topk_indices_dtype=torch.int32
    )
    layer = SimpleNamespace(
        mapping=SimpleNamespace(
            world_size=2,
            attn=SimpleNamespace(
                dp_rank=rank, dp_size=2, tp_rank=0, tp_size=1, tp_group=(rank,)
            ),
            moe=SimpleNamespace(ep_group=(0, 1)),
        ),
        execution_plan=SimpleNamespace(use_mega_moe=False, owns_ep_communication=False),
        moe_alltoall=(
            SimpleNamespace(dispatch=dispatch, combine=combine)
            if use_alltoall
            else None
        ),
        stream_fork=fork,
        routed_hidden=width,
        top_k=2,
        topk=topk,
        expert_dispatch_info=None,
        experts=SimpleNamespace(
            plan={"weight_dtype": "mxfp4"},
            input_quantizer=MoEInputQuantizer("MXFP8", quantize_input),
        ),
        gate=mock.Mock(return_value=torch.empty(rows, 2)),
        routed_expert_down_proj=mock.Mock(return_value=(latent[rank, :rows], None)),
        packed_route_projection_weight=None,
        shared_experts=mock.Mock(side_effect=shared_mlp),
        _routed_experts=experts,
        routed_expert_norm=None,
        routed_expert_up_proj=SimpleNamespace(forward_add3=up),
    )
    layer.shared_experts.shared_parallel = None
    monkeypatch.setattr(kimi_k3, "all_gather", gather)
    monkeypatch.setattr(kimi_k3, "reduce_scatter", scatter)
    ctx = SimpleNamespace(
        collective_global_num_tokens=list(counts), global_num_tokens=[99, 99]
    )
    result = KimiLinearMoE._forward_attn_dp(
        layer, hidden, prefix, ctx, prefix_is_sharded=False, next_mix=None
    )

    expected_latent = latent[rank, :rows] * 3
    torch.testing.assert_close(
        result,
        prefix + torch.cat((expected_latent, expected_latent), dim=-1) + hidden * 3,
    )
    # A rank with rows opens the shared branch before the dispatch input's quantization.
    shared_first = ["shared"] if rows else []
    if use_alltoall:
        assert events == [*shared_first, "quantize", "dispatch", "experts", "combine"]
    else:
        assert events == [*shared_first, "AG", "AG", "AG", "experts", "RS"]


def test_attn_dp_all_idle_skips_collectives(monkeypatch) -> None:
    forbidden = mock.Mock(side_effect=AssertionError("collective on all-idle batch"))
    monkeypatch.setattr(kimi_k3, "all_gather", forbidden)
    monkeypatch.setattr(kimi_k3, "reduce_scatter", forbidden)
    hidden = torch.empty(0, 4)
    layer = SimpleNamespace(
        mapping=SimpleNamespace(
            world_size=2,
            attn=SimpleNamespace(dp_rank=0, dp_size=2, tp_rank=0, tp_size=1),
        )
    )
    ctx = SimpleNamespace(collective_global_num_tokens=None, global_num_tokens=[0, 0])
    result = KimiLinearMoE._forward_attn_dp(
        layer, hidden, hidden, ctx, prefix_is_sharded=False, next_mix=None
    )
    assert result is hidden
    forbidden.assert_not_called()


@pytest.mark.parametrize(
    "counts,tp_size,dp_size,expected",
    [
        # Uneven split: the first ranks of a replica take the extra rows.
        ([3, 3, 1, 1], 2, 2, [2, 1, 1, 0]),
        # An idle replica beside a busy one.
        ([0, 0, 5, 5], 2, 2, [0, 0, 3, 2]),
        # Fewer rows than attention-TP ranks.
        ([2] * 8 + [9] * 8, 8, 2, [1, 1] + [0] * 6 + [2] + [1] * 7),
        # TP1 routes each replica whole.
        ([4, 0, 7], 1, 3, [4, 0, 7]),
    ],
)
def test_attn_tp_route_slices_cover_each_replica_once(
    counts: list[int], tp_size: int, dp_size: int, expected: list[int]
) -> None:
    assert attn_tp_route_slices(counts, tp_size, dp_size) == expected


# Attention TP2 x DP2 replicas (EP4): uneven slices, fewer rows than TP ranks,
# and an idle replica beside a busy one.
@pytest.mark.parametrize("replica_rows", [(3, 1), (1, 0), (0, 2)])
@pytest.mark.parametrize("mega_moe", [False, True])
@pytest.mark.parametrize(
    "mode", ["eager", "tune", "extend_tune", "warmup", "capture", "serial_capture"]
)
def test_attn_tp_ranks_route_each_row_once_and_return_replica_outputs(
    monkeypatch, replica_rows: tuple[int, int], mega_moe: bool, mode: str
) -> None:
    tp_size = 2
    counts = [rows for rows in replica_rows for _ in range(tp_size)]
    capacity = max(max(scatter_count(rows, tp_size)) for rows in replica_rows)
    hiddens = [
        torch.arange(rows * 4, dtype=torch.float32).reshape(rows, 4) + 1 + 100 * dp
        for dp, rows in enumerate(replica_rows)
    ]
    routed_rows: list[list[torch.Tensor]] = [[], []]
    # Each attention-TP rank's output slice, as handed to the all-gather.
    gathered: list[list[torch.Tensor]] = [[], []]

    def reference(hidden: torch.Tensor) -> torch.Tensor:
        # prefix + up(experts(down(hidden))) + shared(hidden)
        latent = hidden[:, :2] * 2
        return hidden + 10 + torch.cat((latent, latent), dim=-1) + hidden * 3

    @contextmanager
    def scope(*, enable, overlap):
        fork.overlaps = enable and overlap
        yield fork

    fork = SimpleNamespace(
        aux_stream=object(),
        scope=scope,
        branch=nullcontext,
        branch_after_main=nullcontext,
        join=lambda: None,
    )
    graph_phase = mode in {"warmup", "capture", "serial_capture"}
    monkeypatch.setattr(kimi_k3, "get_is_cuda_graph_phase", lambda: graph_phase)
    monkeypatch.setattr(
        kimi_k3, "get_is_capture_mode", lambda: mode in {"capture", "serial_capture"}
    )
    # HIP captures keep branches on the capturing stream.
    monkeypatch.setattr(
        kimi_k3, "graph_branches_overlap", lambda: mode != "serial_capture"
    )
    for rank in range(len(counts)):
        dp_rank, tp_rank = divmod(rank, tp_size)
        mapping = Mapping(
            rank=rank,
            world_size=len(counts),
            attn_tp_size=tp_size,
            attn_dp_size=len(replica_rows),
            moe_tp_size=1,
            moe_ep_size=len(counts),
        )
        hidden = hiddens[dp_rank]
        slices = scatter_count(hidden.shape[0], tp_size)
        own = slice(sum(slices[:tp_rank]), sum(slices[: tp_rank + 1]))

        def gate(value, dp_rank=dp_rank):
            routed_rows[dp_rank].append(value.clone())
            return torch.empty(value.shape[0], 2)

        def dispatch(routed, ids, weights, max_tokens):
            assert max_tokens == capacity
            return routed, ids, weights

        def reduce_scatter_rows(value, group, scattered, own=own):
            assert value.data_ptr() == replica_rows_out.data_ptr()
            # The shared partials of the replica's TP ranks are equal here.
            return (value * tp_size)[own]

        replica_rows_out = torch.zeros_like(hidden)
        # Whether each tail gather passed addends.
        tail_addends: list[bool] = []

        def gather_rows(
            value,
            group,
            scattered,
            addends,
            dp_rank=dp_rank,
            out=replica_rows_out,
            calls=tail_addends,
        ):
            calls.append(addends is not None)
            if addends is not None:
                value = value + addends[0] + addends[1]
            gathered[dp_rank].append(value.clone())
            out[own].copy_(value)
            return out.clone()

        backend = get_global_backend()
        monkeypatch.setattr(
            backend,
            "acquire_token_reduce_scatter_input",
            lambda like, group: replica_rows_out,
        )
        monkeypatch.setattr(backend, "token_reduce_scatter", reduce_scatter_rows)
        monkeypatch.setattr(backend, "token_add3_all_gather", gather_rows)
        monkeypatch.setattr(
            backend,
            "token_all_gather",
            mock.Mock(side_effect=AssertionError("the tail took a byte gather")),
        )
        topk = mock.Mock(
            side_effect=lambda value, logits, **_: StandardTopKOutput(
                torch.full((value.shape[0], 2), 0.5),
                torch.ones(value.shape[0], 2, dtype=torch.int32),
                None,
            )
        )
        topk.topk_config = SimpleNamespace(
            topk_weights_dtype=torch.float32, topk_indices_dtype=torch.int32
        )
        up = Kimi3LatentProjection(2, 4, params_dtype=torch.float32, solution="torch")
        with torch.no_grad():
            up.weight.copy_(torch.eye(2).repeat(2, 1))
        # Row counts of the standalone projections; fused add3 records none.
        standalone_rows: list[int] = []
        up.register_forward_hook(
            lambda module, args, output: standalone_rows.append(args[0].shape[0])
        )
        layer = SimpleNamespace(
            mapping=mapping,
            execution_plan=SimpleNamespace(
                use_mega_moe=mega_moe, owns_ep_communication=mega_moe
            ),
            moe_alltoall=SimpleNamespace(dispatch=dispatch, combine=lambda v: v),
            stream_fork=fork,
            routed_hidden=2,
            top_k=2,
            topk=topk,
            expert_dispatch_info=None,
            experts=SimpleNamespace(
                plan={"weight_dtype": "unquant"},
                input_quantizer=None,
                prepare_mega_moe_inputs=lambda *args: None,
                input_buffers=lambda rows, max_rows: (
                    torch.empty(rows, 2),
                    torch.empty(rows, 0),
                    torch.empty(rows, 2, dtype=torch.int32),
                    torch.empty(rows, 2),
                ),
            ),
            gate=gate,
            routed_expert_down_proj=lambda value: (value[:, :2], None),
            packed_route_projection_weight=None,
            shared_experts=_SharedPartials(tp_size),
            _routed_experts=lambda routed, routing, **_: routed * 2,
            routed_expert_norm=None,
            routed_expert_up_proj=up,
        )
        ctx = SimpleNamespace(
            collective_global_num_tokens=counts,
            global_num_tokens=None,
            forward_mode=(
                ForwardMode.EXTEND if mode == "extend_tune" else ForwardMode.DECODE
            ),
        )

        with kernel_warmup(enabled=mode in {"tune", "extend_tune"}):
            result = KimiLinearMoE._forward_attn_dp(
                layer,
                hidden,
                hidden + 10,
                ctx,
                prefix_is_sharded=False,
                next_mix=None,
            )

        # Only graphs whose branches overlap split the projection from add3;
        # warmup tunes it for them, and an extend needs one row to do so.
        own_rows = slices[tp_rank]
        expected_rows = {
            "eager": [],
            "tune": [own_rows],
            "extend_tune": [1],
            "warmup": [own_rows],
            "capture": [own_rows],
            "serial_capture": [],
        }[mode]
        assert standalone_rows == (expected_rows if own_rows else [])
        # Every mode gathers through the activation entry; split graphs add there.
        split = mode in {"warmup", "capture"}
        assert tail_addends == ([split] if hidden.shape[0] else [])

        # AttnRes may update the returned residual in place before the next
        # shared-expert reduce-scatter reuses the collective's storage.
        if hidden.shape[0]:
            expected_residual = result.clone() + 5
            result.add_(5)
            replica_rows_out.fill_(-17)
            torch.testing.assert_close(result, expected_residual)
        else:
            assert result.shape == (0, 4)
    for dp_rank, hidden in enumerate(hiddens):
        seen = routed_rows[dp_rank]
        torch.testing.assert_close(torch.cat(seen) if seen else hidden[:0], hidden)
        # The replica's TP ranks computed disjoint slices that tile its rows.
        slices = gathered[dp_rank]
        torch.testing.assert_close(
            torch.cat(slices) if slices else hidden[:0], reference(hidden)
        )


class _SharedPartials:
    """Shared experts sharded over ``tp_size`` ranks: each returns 1/tp of the sum."""

    shared_parallel = None

    def __init__(self, tp_size: int) -> None:
        self.tp_size = tp_size

    def __call__(self, value: torch.Tensor, *, down_out) -> torch.Tensor:
        return torch.div(value * 3, self.tp_size, out=down_out)


def test_attn_dp_forward_bypasses_tp_tail() -> None:
    hidden = torch.ones(1, 4)
    ctx = SimpleNamespace()
    dp_forward = mock.Mock(return_value=hidden)
    layer = SimpleNamespace(
        mapping=Mapping(
            rank=0, world_size=2, attn_tp_size=1, moe_tp_size=1, moe_ep_size=2
        ),
        _forward_attn_dp=dp_forward,
    )
    result = KimiLinearMoE.forward(
        layer,
        hidden,
        hidden,
        num_global_tokens=2,
        max_num_tokens_per_gpu=1,
        ctx=ctx,
        prefix_is_sharded=False,
    )
    assert result is hidden
    dp_forward.assert_called_once_with(
        hidden, hidden, ctx, prefix_is_sharded=False, next_mix=None
    )


@pytest.mark.parametrize(
    "counts,prefix_width", [(None, 4), ([1], 4), ([2, 1], 4), ([1, 1], 3)]
)
def test_attn_dp_rejects_invalid_token_metadata_before_collectives(
    monkeypatch, counts: list[int] | None, prefix_width: int
) -> None:
    forbidden = mock.Mock(
        side_effect=AssertionError("collective with invalid metadata")
    )
    monkeypatch.setattr(kimi_k3, "all_gather", forbidden)
    monkeypatch.setattr(kimi_k3, "reduce_scatter", forbidden)
    layer = SimpleNamespace(
        mapping=SimpleNamespace(
            world_size=2,
            attn=SimpleNamespace(dp_rank=0, dp_size=2, tp_rank=0, tp_size=1),
        )
    )
    ctx = SimpleNamespace(collective_global_num_tokens=counts, global_num_tokens=None)
    with pytest.raises(ValueError, match="matching collective token counts"):
        KimiLinearMoE._forward_attn_dp(
            layer,
            torch.ones(1, 4),
            torch.ones(1, prefix_width),
            ctx,
            prefix_is_sharded=False,
            next_mix=None,
        )
    forbidden.assert_not_called()


def test_attn_dp_forward_requires_context() -> None:
    layer = SimpleNamespace(
        mapping=Mapping(
            rank=0, world_size=2, attn_tp_size=1, moe_tp_size=1, moe_ep_size=2
        )
    )
    hidden = torch.ones(1, 4)
    with pytest.raises(ValueError, match="requires a ForwardContext"):
        KimiLinearMoE.forward(
            layer,
            hidden,
            hidden,
            num_global_tokens=2,
            max_num_tokens_per_gpu=1,
            ctx=None,
            prefix_is_sharded=False,
        )


@pytest.mark.parametrize("rows", [0, 2])
@pytest.mark.parametrize("shared_tp", [False, True])
@pytest.mark.parametrize("weight_dtype", ["nvfp4", "mxfp4"])
def test_attn_dp_fused_moe_keeps_inputs_local_and_owns_combine(
    monkeypatch, rows, shared_tp, weight_dtype
):
    hidden = torch.randn(rows, 8, dtype=torch.bfloat16)
    prefix = torch.randn_like(hidden)
    latent = hidden[:, :4].contiguous()
    ids = torch.zeros(rows, 2, dtype=torch.int32)
    weights = torch.full((rows, 2), 0.5, dtype=torch.bfloat16)
    for name in ("all_gather", "reduce_scatter", "all_reduce"):
        monkeypatch.setattr(kimi_k3, name, mock.Mock(side_effect=AssertionError(name)))

    events = []

    @contextmanager
    def branch():
        events.append("branch")
        yield

    @contextmanager
    def branch_after_main():
        events.append("branch_after_main")
        yield

    @contextmanager
    def scope(**kwargs):
        yield SimpleNamespace(
            branch=branch,
            branch_after_main=branch_after_main,
            record_checkpoint=lambda: events.append("record_gather"),
            join_checkpoint=lambda: events.append("join_gather"),
            join=lambda: events.append("join"),
        )

    routed = mock.Mock(
        side_effect=lambda *args, **kwargs: (events.append("experts"), latent)[1]
    )
    up = Kimi3LatentProjection(4, 8, params_dtype=torch.bfloat16, solution="torch")
    up.weight.data.normal_(std=0.1)
    layer = SimpleNamespace(
        execution_plan=SimpleNamespace(use_mega_moe=True, owns_ep_communication=True),
        mapping=SimpleNamespace(
            world_size=2,
            attn=SimpleNamespace(
                dp_rank=0, dp_size=2, tp_rank=0, tp_size=1, tp_group=(0,)
            ),
        ),
        stream_fork=SimpleNamespace(scope=scope),
        topk=mock.Mock(return_value=StandardTopKOutput(weights, ids, None)),
        expert_dispatch_info=None,
        gate=mock.Mock(return_value=torch.zeros(rows, 2)),
        routed_expert_down_proj=mock.Mock(return_value=(latent, None)),
        packed_route_projection_weight=None,
        experts=SimpleNamespace(
            plan={"weight_dtype": weight_dtype},
            input_buffers=lambda num_tokens, max_tokens: (None, None, ids, weights),
            prepare_mega_moe_inputs=lambda *args: None,
        ),
        moe_alltoall=None,
        _routed_experts=routed,
        routed_expert_norm=None,
        routed_expert_up_proj=up,
        shared_experts=mock.Mock(return_value=hidden),
        routed_hidden=4,
        top_k=2,
    )
    layer.shared_experts.shared_parallel = object() if shared_tp else None
    layer.shared_experts.shared_communication = SimpleNamespace(
        gather_inputs=mock.Mock(
            side_effect=lambda *args: (events.append("gather"), hidden)[1]
        ),
        reduce_outputs=mock.Mock(
            side_effect=lambda *args: (events.append("reduce"), hidden)[1]
        ),
    )
    layer.topk.topk_config = SimpleNamespace(
        topk_weights_dtype=torch.bfloat16, topk_indices_dtype=torch.int32
    )
    ctx = SimpleNamespace(
        collective_global_num_tokens=[rows, 3], global_num_tokens=None
    )
    result = KimiLinearMoE._forward_attn_dp(
        layer, hidden, prefix, ctx, prefix_is_sharded=False, next_mix=None
    )
    if shared_tp:
        assert events == [
            "branch",
            "gather",
            "record_gather",
            "join_gather",
            "join",
            "join",
            "experts",
            "branch_after_main",
            "reduce",
        ]
    elif rows:
        # MegaMoE owns the dispatch: the shared branch still starts with the scope.
        assert events == ["branch", "join", "experts"]
    else:
        assert events == ["join", "experts"]
    routed.assert_called_once()
    call = routed.call_args
    assert call.args[0].shape[0] == rows
    assert call.args[1].topk_ids.shape == (rows, 2)
    assert call.kwargs["max_num_tokens_per_gpu"] == 3
    assert call.kwargs["num_global_tokens"] == 6
    if rows:
        assert call.args[0] is latent
        torch.testing.assert_close(result, up.forward_add3(latent, prefix, hidden))
    else:
        assert result is prefix


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def _projection(rows: int, narrowed: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        weight=torch.nn.Parameter(torch.randn(rows, 8), requires_grad=False),
        narrowed=narrowed,
    )


@pytest.mark.parametrize(
    "attn_tp_size, narrowed, packs",
    [(4, False, True), (4, True, False), (1, False, False)],
)
def test_only_a_replicated_latent_under_attention_tp_packs_with_the_router(
    attn_tp_size: int, narrowed: bool, packs: bool
) -> None:
    """The router and routed rows share a tensor where the shared experts read the replica's rows instead."""
    from tokenspeed_kernel.ops.moe import packed_projection_weight_view

    gate, routed = _projection(4), _projection(6, narrowed)
    weights = [gate.weight.detach().clone(), routed.weight.detach().clone()]
    layer = SimpleNamespace(gate=gate, routed_expert_down_proj=routed)
    mapping = SimpleNamespace(attn=SimpleNamespace(dp_size=2, tp_size=attn_tp_size))

    packed = KimiLinearMoE._route_projection_pack(layer, mapping)

    assert (packed is not None) is packs
    assert (
        packed_projection_weight_view(gate.weight, routed.weight) is not None
    ) is packs
    assert torch.equal(gate.weight, weights[0]) and torch.equal(
        routed.weight, weights[1]
    )


def test_repacking_after_a_live_update_keeps_the_route_pack_storage() -> None:
    gate, routed = _projection(4), _projection(6)
    layer = SimpleNamespace(
        mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=2, tp_size=4)),
        gate=gate,
        routed_expert_down_proj=routed,
        shared_experts=SimpleNamespace(gate_up_proj=_projection(10)),
        packed_input_projection_weight=None,
        packed_route_projection_weight=None,
    )
    layer.packed_route_projection_weight = KimiLinearMoE._route_projection_pack(
        layer, layer.mapping
    )
    packed = layer.packed_route_projection_weight
    updated = torch.randn_like(gate.weight)
    gate.weight.data = updated

    KimiLinearMoE.pack_input_projection_weights(layer)

    assert layer.packed_route_projection_weight is packed
    assert torch.equal(packed[:4], updated)
    assert gate.weight.data_ptr() == packed.data_ptr()
    assert layer.packed_input_projection_weight is None


def test_attention_tp1_keeps_the_three_way_pack() -> None:
    gate, routed, shared = _projection(4), _projection(6), _projection(10)
    layer = SimpleNamespace(
        mapping=SimpleNamespace(attn=SimpleNamespace(dp_size=2, tp_size=1)),
        gate=gate,
        routed_expert_down_proj=routed,
        shared_experts=SimpleNamespace(gate_up_proj=shared),
        packed_input_projection_weight=None,
        packed_route_projection_weight=None,
    )

    KimiLinearMoE.pack_input_projection_weights(layer)

    assert layer.packed_route_projection_weight is None
    assert layer.packed_input_projection_weight is not None
