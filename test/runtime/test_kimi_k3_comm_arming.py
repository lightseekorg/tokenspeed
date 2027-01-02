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

"""Attention and AMD communication preparation for Kimi K3."""

from __future__ import annotations

import os
import sys
import time
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=2, suite="runtime-1gpu")

# The iris cases drive the CDNA4 branch, which imports an AMD-only package.
needs_iris = pytest.mark.skipif(
    find_spec("iris") is None, reason="iris is packaged for ROCm only"
)

from tokenspeed.runtime.models.kimi_k3_comm import (  # noqa: E402
    ATTN_AR_MAX_TOKENS,
    attn_ar_eligible,
)


def _capture_iris_preparation(monkeypatch):
    from tokenspeed_kernel.ops.communication._iris import kimi_k3 as iris_k3

    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.models import kimi_k3

    backend = AutoBackend()
    monkeypatch.setattr(
        "tokenspeed.runtime.distributed.comm_backend.get_global_backend",
        lambda: backend,
    )
    monkeypatch.setattr(
        backend, "can_prepare_all_reduce_buffers", lambda group, dtype: len(group) > 1
    )
    monkeypatch.setattr(kimi_k3, "_get_process_group", lambda group: group)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(kimi_k3.torch.cuda, "current_device", lambda: 0)

    def allocate(**kwargs):
        return SimpleNamespace(
            all_reduce=SimpleNamespace(
                staged_max_numel=kwargs["staged_max_numel"],
                producer_direct_max_numel=kwargs["producer_direct_max_numel"],
                dtype=kwargs["dtype"],
            ),
            enable_lamport=kwargs["enable_lamport"],
            attnres=SimpleNamespace(
                max_numel=kwargs["attnres_max_numel"],
                max_rows=kwargs["attnres_max_rows"],
            ),
            sharded=SimpleNamespace(
                output=torch.empty((kwargs["sharded_max_rows"], 7168), device="meta")
            ),
            pull_exchange=None,
            word_max=(
                SimpleNamespace(max_rows=kwargs["word_max_rows"])
                if kwargs["word_max_rows"]
                else None
            ),
            topk_merge=None,
        )

    prepare = Mock(side_effect=allocate)
    monkeypatch.setattr(iris_k3, "prepare_k3_communication", prepare)
    return prepare


@needs_iris
def test_nextn_reuses_target_iris_state(monkeypatch):
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.models import kimi_k3
    from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm
    from tokenspeed.runtime.models.kimi_k3_nextn import KimiK3NextNForCausalLM

    prepare = _capture_iris_preparation(monkeypatch)
    monkeypatch.setattr(
        kimi_k3, "current_platform", lambda: SimpleNamespace(is_cdna4=True)
    )
    monkeypatch.setattr(K3AttnComm, "iris_states", {})
    # Server args resolve max_num_seqs before the model prepares communication.
    monkeypatch.setitem(kimi_k3.global_server_args_dict, "max_num_seqs", 128)
    mapping = Mapping(rank=0, world_size=8, attn_tp_size=8, moe_tp_size=8)
    config = SimpleNamespace(
        hidden_size=7168, routed_expert_hidden_size=3584, num_experts=None
    )

    def moe():
        value = kimi_k3.KimiLinearMoE.__new__(kimi_k3.KimiLinearMoE)
        torch.nn.Module.__init__(value)
        value.iris_state = None
        value.comm = None
        value.shared_experts = SimpleNamespace(shared_parallel=None)
        value.experts = SimpleNamespace(plan={"weight_dtype": "unquant"})
        # As on CDNA4: the execution plan leaves the decode chain off.
        value.execution_plan = SimpleNamespace(decode_chain=False)
        return value

    layers = []
    for _ in range(3):
        layer = kimi_k3.KimiLinearDecoderLayer.__new__(kimi_k3.KimiLinearDecoderLayer)
        torch.nn.Module.__init__(layer)
        layer.is_moe_layer = True
        layer.block_sparse_moe = moe()
        layer.k3_comm = K3AttnComm.__new__(K3AttnComm)
        layer.k3_comm.mapping = mapping
        layer.k3_comm.hidden_size = config.hidden_size
        layer.k3_comm.iris_state = None
        layers.append(layer)
    prepare_tail = Mock(return_value=True)
    for layer in layers[1:]:
        layer.block_sparse_moe.comm = SimpleNamespace(prepare=prepare_tail)
    target = kimi_k3.KimiLinearForCausalLM.__new__(kimi_k3.KimiLinearForCausalLM)
    torch.nn.Module.__init__(target)
    target.mapping = mapping
    target.config = config
    target.model = SimpleNamespace(layers=layers, iris_states=K3AttnComm.iris_states)

    draft = KimiK3NextNForCausalLM.__new__(KimiK3NextNForCausalLM)
    torch.nn.Module.__init__(draft)
    draft.mapping = mapping
    draft.config = config
    draft.model = SimpleNamespace(decoder=SimpleNamespace(block_sparse_moe=moe()))

    assert target.prepare_communication_runtime(128)
    state = K3AttnComm.iris_states[mapping.moe.tp_ep_group]
    for layer in layers:
        assert layer.k3_comm.iris_state is state
        assert layer.block_sparse_moe.iris_state is state
    prepare_tail.assert_called_once_with(128)
    assert draft.prepare_communication_runtime(8)
    assert draft.model.decoder.block_sparse_moe.iris_state is state
    assert target.prepare_communication_runtime(128)
    assert draft.prepare_communication_runtime(4)
    assert draft.model.decoder.block_sparse_moe.iris_state is state
    assert prepare.call_count == 1
    assert prepare_tail.call_args_list == [call(128), call(128)]


@needs_iris
@pytest.mark.parametrize("pp_size", [1, 2])
@pytest.mark.parametrize(
    "max_rows,tail_rows",
    [
        (39, 0),
        (40, 40),
        (47, 40),
        (511, 504),
        (8192, 8192),
        (16384, 16384),
        (32768, 16384),
    ],
)
def test_iris_preparation_caps_attnres_for_equal_tp8_groups(
    monkeypatch, pp_size, max_rows, tail_rows
):
    from tokenspeed.runtime.models import kimi_k3

    group = tuple(range(8))
    mapping = SimpleNamespace(
        pp_size=pp_size,
        attn=SimpleNamespace(tp_size=8, tp_group=group),
        moe=SimpleNamespace(tp_size=8, ep_size=1, tp_ep_size=8, tp_ep_group=group),
    )
    prepare = _capture_iris_preparation(monkeypatch)
    monkeypatch.setattr(
        kimi_k3,
        "current_platform",
        lambda: SimpleNamespace(is_cdna4=True),
    )

    from tokenspeed_kernel.ops.communication.iris import (
        iris_lamport_word_max_supported,
    )

    assert kimi_k3.prepare_k3_all_reduce_buffers(
        mapping=mapping,
        hidden_size=7168,
        routed_hidden_size=3584,
        max_num_tokens=max_rows,
        states={},
        word_max_rows=1024,
    )
    prepare.assert_called_once_with(
        group=group,
        staged_max_numel=min(max_rows * 7168, 512 * 1024 // torch.bfloat16.itemsize),
        producer_direct_max_numel=min(max_rows, 16384) * (7168 + 3584),
        attnres_max_numel=16 * 7168,
        attnres_max_rows=16,
        enable_lamport=True,
        sharded_max_rows=tail_rows if pp_size == 1 else 0,
        dtype=torch.bfloat16,
        all_reduce=None,
        device=torch.device("cuda:0"),
        rank_in_group=0,
        pull_exchange_max_bytes=0,
        word_max_rows=1024 if iris_lamport_word_max_supported(8) else 0,
        topk_merge_max_rows=0,
        topk_merge_rider_bytes=0,
    )


@needs_iris
def test_iris_preparation_handles_distinct_groups(monkeypatch):
    from tokenspeed.runtime.models import kimi_k3

    attn_group = (0, 1, 2, 3)
    moe_group = tuple(range(8))
    mapping = SimpleNamespace(
        pp_size=1,
        attn=SimpleNamespace(tp_size=4, tp_group=attn_group),
        moe=SimpleNamespace(tp_ep_size=8, tp_ep_group=moe_group),
    )
    prepare = _capture_iris_preparation(monkeypatch)
    monkeypatch.setattr(
        kimi_k3,
        "current_platform",
        lambda: SimpleNamespace(is_cdna4=True),
    )

    assert kimi_k3.prepare_k3_all_reduce_buffers(
        mapping=mapping,
        hidden_size=7168,
        routed_hidden_size=3584,
        max_num_tokens=8192,
        states={},
    )
    assert prepare.call_args_list == [
        call(
            group=attn_group,
            staged_max_numel=min(8192 * 7168, 512 * 1024 // torch.bfloat16.itemsize),
            producer_direct_max_numel=0,
            attnres_max_numel=0,
            attnres_max_rows=0,
            enable_lamport=False,
            sharded_max_rows=0,
            dtype=torch.bfloat16,
            all_reduce=None,
            device=torch.device("cuda:0"),
            rank_in_group=0,
            pull_exchange_max_bytes=0,
            word_max_rows=0,
            topk_merge_max_rows=0,
            topk_merge_rider_bytes=0,
        ),
        call(
            group=moe_group,
            staged_max_numel=min(8192 * 7168, 512 * 1024 // torch.bfloat16.itemsize),
            producer_direct_max_numel=48 * (7168 + 3584),
            attnres_max_numel=0,
            attnres_max_rows=0,
            enable_lamport=False,
            sharded_max_rows=0,
            dtype=torch.bfloat16,
            all_reduce=None,
            device=torch.device("cuda:0"),
            rank_in_group=0,
            pull_exchange_max_bytes=0,
            word_max_rows=0,
            topk_merge_max_rows=0,
            topk_merge_rider_bytes=0,
        ),
    ]


@needs_iris
def test_iris_preparation_handles_moe_only_group(monkeypatch):
    from tokenspeed.runtime.models import kimi_k3

    attn_group = (0,)
    moe_group = tuple(range(8))
    mapping = SimpleNamespace(
        pp_size=1,
        attn=SimpleNamespace(tp_size=1, tp_group=attn_group),
        moe=SimpleNamespace(tp_ep_size=8, tp_ep_group=moe_group),
    )
    prepare = _capture_iris_preparation(monkeypatch)
    monkeypatch.setattr(
        kimi_k3,
        "current_platform",
        lambda: SimpleNamespace(is_cdna4=True),
    )

    assert kimi_k3.prepare_k3_all_reduce_buffers(
        mapping=mapping,
        hidden_size=7168,
        routed_hidden_size=3584,
        max_num_tokens=8192,
        states={},
    )
    prepare.assert_called_once_with(
        group=moe_group,
        staged_max_numel=min(8192 * 7168, 512 * 1024 // torch.bfloat16.itemsize),
        producer_direct_max_numel=48 * (7168 + 3584),
        attnres_max_numel=0,
        attnres_max_rows=0,
        enable_lamport=False,
        sharded_max_rows=0,
        dtype=torch.bfloat16,
        all_reduce=None,
        device=torch.device("cuda:0"),
        rank_in_group=0,
        pull_exchange_max_bytes=0,
        word_max_rows=0,
        topk_merge_max_rows=0,
        topk_merge_rider_bytes=0,
    )


@needs_iris
def test_iris_preparation_keeps_baseline_window_for_equal_tp4(monkeypatch):
    from tokenspeed.runtime.models import kimi_k3

    group = tuple(range(4))
    mapping = SimpleNamespace(
        pp_size=1,
        attn=SimpleNamespace(tp_size=4, tp_group=group),
        moe=SimpleNamespace(tp_ep_size=4, tp_ep_group=group),
    )
    prepare = _capture_iris_preparation(monkeypatch)
    monkeypatch.setattr(
        kimi_k3,
        "current_platform",
        lambda: SimpleNamespace(is_cdna4=True),
    )

    assert kimi_k3.prepare_k3_all_reduce_buffers(
        mapping=mapping,
        hidden_size=7168,
        routed_hidden_size=3584,
        max_num_tokens=8192,
        states={},
    )
    prepare.assert_called_once_with(
        group=group,
        staged_max_numel=min(8192 * 7168, 512 * 1024 // torch.bfloat16.itemsize),
        producer_direct_max_numel=48 * (7168 + 3584),
        attnres_max_numel=0,
        attnres_max_rows=0,
        enable_lamport=False,
        sharded_max_rows=0,
        dtype=torch.bfloat16,
        all_reduce=None,
        device=torch.device("cuda:0"),
        rank_in_group=0,
        pull_exchange_max_bytes=0,
        word_max_rows=0,
        topk_merge_max_rows=0,
        topk_merge_rider_bytes=0,
    )


@needs_iris
@pytest.mark.parametrize(
    "world,attn_tp,moe_tp,moe_ep,expected",
    [
        (8, 8, 8, 1, True),
        (16, 8, 8, 1, True),
        (8, 8, 1, 8, False),
        (8, 8, 4, 2, False),
        (8, 4, 8, 1, False),
        (8, 1, 8, 1, False),
        (16, 8, 8, 2, False),
        (4, 4, 4, 1, False),
    ],
)
def test_iris_lamport_requires_attention_and_moe_tp8(
    monkeypatch, world, attn_tp, moe_tp, moe_ep, expected
):
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.models import kimi_k3

    monkeypatch.setattr(
        kimi_k3, "current_platform", lambda: SimpleNamespace(is_cdna4=True)
    )
    for rank in range(world):
        mapping = Mapping(
            rank=rank,
            world_size=world,
            attn_tp_size=attn_tp,
            moe_tp_size=moe_tp,
            moe_ep_size=moe_ep,
        )
        prepare = _capture_iris_preparation(monkeypatch)
        monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)

        assert kimi_k3.prepare_k3_all_reduce_buffers(
            mapping=mapping,
            hidden_size=7168,
            routed_hidden_size=3584,
            max_num_tokens=8,
            states={},
        )

        assert prepare.called
        for request in prepare.call_args_list:
            assert request.kwargs["enable_lamport"] is expected
        # Disabling Lamport must preserve the producer-direct pull path.
        moe_request = next(
            request
            for request in prepare.call_args_list
            if request.kwargs["group"] == mapping.moe.tp_ep_group
        )
        assert moe_request.kwargs["producer_direct_max_numel"] == 8 * 10752


def test_attention_collective_gate():
    # Literals: asserting the constant against itself would pin nothing.
    assert ATTN_AR_MAX_TOKENS == 8
    # An unarmed group never takes the collective; shape cannot override that.
    assert not attn_ar_eligible(
        armed=False, has_prefix=True, num_tokens=1, fusion_max_tokens=2048
    )
    # The window edge is ours; anything wider is the vendor's.
    assert attn_ar_eligible(
        armed=True, has_prefix=True, num_tokens=8, fusion_max_tokens=2048
    )
    assert not attn_ar_eligible(
        armed=True, has_prefix=True, num_tokens=9, fusion_max_tokens=2048
    )
    # Block-write layers keep no residual for this epilogue to fold in.
    assert not attn_ar_eligible(
        armed=True, has_prefix=False, num_tokens=1, fusion_max_tokens=2048
    )
    assert not attn_ar_eligible(
        armed=True, has_prefix=True, num_tokens=0, fusion_max_tokens=2048
    )


def test_the_collective_is_what_serves_an_eligible_reduce():
    """The predicate is half the contract; the branch must hand it the operands."""
    from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm

    reduced = torch.zeros(1, 8)
    collective = Mock(return_value=(reduced, "shared"))
    vendor = Mock(return_value=(None, "vendor-residual", None))
    comm = K3AttnComm.__new__(K3AttnComm)
    comm.iris_state = None
    comm.cute_ar = collective
    comm.dummy_norm = SimpleNamespace(
        weight="gamma", forward_with_allreduce_fusion=vendor
    )
    comm.attn_ar_fusion_ok = True
    comm.mapping = SimpleNamespace(attn=SimpleNamespace(tp_rank=0, tp_group=(0, 1)))

    partial, prefix = torch.zeros(1, 8), torch.zeros(1, 8)
    out, mixed = comm.attn_reduce(
        partial, prefix, None, producer_direct=False, mlp_wp=None
    )

    # Both operands are [m, hidden] bf16, so assert identity, not arrival.
    args, kwargs = collective.call_args
    assert args[0] is partial and args[1] is prefix
    assert kwargs["include_reduce_scatter"] is False
    assert kwargs["include_routed"] is True
    assert collective.call_count == 1
    assert out is reduced and mixed is None

    # Assert the vendor took over: an exception would also give call_count zero.
    collective.reset_mock()
    wide = torch.zeros(9, 8)
    comm.attn_reduce(wide, wide, None, producer_direct=False, mlp_wp=None)
    assert collective.call_count == 0
    assert vendor.call_count == 1


def test_the_operator_can_forbid_the_fused_attention_reduce():
    """A negative window is how a server forbids fusing this reduce at all."""
    # server_args sets -1 when attn and dense TP disagree; 0 is reachable too.
    for window in (-1, 0):
        assert not attn_ar_eligible(
            armed=True, has_prefix=True, num_tokens=1, fusion_max_tokens=window
        )
    # A window narrower than the kernel's own ceiling still binds.
    assert attn_ar_eligible(
        armed=True, has_prefix=True, num_tokens=4, fusion_max_tokens=4
    )
    assert not attn_ar_eligible(
        armed=True, has_prefix=True, num_tokens=5, fusion_max_tokens=4
    )


def _arming_world(monkeypatch, *, multicast: bool, shape_ok: bool):
    """Stand up K3AttnComm's collaborators so arming can be exercised."""
    from tokenspeed.runtime.models import kimi_k3_comm as mod

    monkeypatch.setattr(mod.K3AttnComm, "_prepared_hidden_size", None)
    monkeypatch.setattr(mod.K3AttnComm, "attn_ar_fusion_ok", False)
    monkeypatch.setattr(mod.K3AttnComm, "dummy_norm", None)
    monkeypatch.setattr(mod.K3AttnComm, "cute_ar", None)
    monkeypatch.setattr(mod, "dist", SimpleNamespace(is_initialized=lambda: True))
    monkeypatch.setattr(mod, "prepare_all_reduce_lane", lambda *a, **k: True)
    monkeypatch.setattr(mod, "prepare_all_reduce_fusion", lambda *a, **k: True)
    monkeypatch.setattr(mod, "_get_process_group", lambda g: "the-group")
    monkeypatch.setattr(mod, "multicast_backend_available", lambda g: multicast)
    monkeypatch.setattr(mod, "attn_reduce_shape_supported", lambda **k: shape_ok)
    monkeypatch.setattr(
        mod, "global_server_args_dict", {"comm_fusion_max_num_tokens": 2048}
    )
    monkeypatch.setattr(
        mod, "RMSNorm", lambda h, eps: SimpleNamespace(weight=torch.ones(1))
    )
    builder = Mock(return_value="collective")
    monkeypatch.setattr(mod, "build_attn_reduce_collective", builder)
    return mod, builder


_ARMING_MAPPING = SimpleNamespace(
    attn=SimpleNamespace(tp_size=8, tp_rank=3, tp_group=object())
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the dummy norm is on CUDA")
def test_arming_shares_workspaces_across_instances(monkeypatch):
    mod, builder = _arming_world(monkeypatch, multicast=True, shape_ok=True)
    comm = mod.K3AttnComm(mapping=_ARMING_MAPPING, hidden_size=7168)
    dummy_norm = comm.dummy_norm
    other = mod.K3AttnComm(mapping=_ARMING_MAPPING, hidden_size=7168)
    assert other is not comm
    assert other.cute_ar is comm.cute_ar is builder.return_value
    assert other.dummy_norm is dummy_norm
    builder.assert_called_once_with(
        group="the-group",
        rank=3,
        tp_size=8,
        hidden_size=7168,
        max_tokens=mod.ATTN_AR_MAX_TOKENS,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the dummy norm is on CUDA")
@pytest.mark.parametrize("multicast,shape_ok", [(False, True), (True, False)])
def test_arming_declines_unsupported_collectives(monkeypatch, multicast, shape_ok):
    mod, builder = _arming_world(monkeypatch, multicast=multicast, shape_ok=shape_ok)
    comm = mod.K3AttnComm(mapping=_ARMING_MAPPING, hidden_size=7168)
    dummy_norm = comm.dummy_norm
    other = mod.K3AttnComm(mapping=_ARMING_MAPPING, hidden_size=7168)
    assert comm.cute_ar is None
    assert other.cute_ar is None
    assert other.dummy_norm is dummy_norm
    builder.assert_not_called()


@needs_iris
@pytest.mark.parametrize(
    "rows,eligible",
    [
        (0, False),
        (15, False),
        (16, True),
        (37, True),
        (16384, True),
        (16385, False),
    ],
)
def test_attention_producer_window(monkeypatch, rows, eligible):
    from tokenspeed.runtime.layers.dense import UnquantizedLinearMethod
    from tokenspeed.runtime.models import kimi_k3_comm as module

    group = tuple(range(8))
    mapping = SimpleNamespace(
        pp_size=1,
        attn=SimpleNamespace(tp_size=8, tp_group=group),
        moe=SimpleNamespace(tp_size=8, ep_size=1, tp_ep_group=group),
    )
    comm = module.K3AttnComm.__new__(module.K3AttnComm)
    comm.iris_state = None
    comm.mapping = mapping
    like = torch.empty((rows, 7168), dtype=torch.bfloat16)
    projection = SimpleNamespace(
        quant_method=UnquantizedLinearMethod(),
        weight=torch.empty((7168, 1536), dtype=torch.bfloat16),
        bias=None,
        reduce_results=False,
        input_is_parallel=True,
    )
    destination = Mock()
    acquire = Mock(return_value=(destination,))
    capability = Mock(return_value=True)
    monkeypatch.setattr(
        module, "current_platform", lambda: SimpleNamespace(is_cdna4=True)
    )
    monkeypatch.setattr(module, "can_acquire_all_reduce_outputs", capability)
    monkeypatch.setattr(module, "acquire_all_reduce_outputs", acquire)
    out = comm.acquire_projection_output(like, projection)
    assert (out is destination) == eligible
    assert acquire.call_count == int(eligible)
    # Acquiring storage for a new producer forgets an earlier publication.
    comm.iris_state = SimpleNamespace(take_published=Mock(return_value=object()))
    out = comm.acquire_projection_output(like, projection)
    assert (out is destination) == eligible
    if eligible:
        comm.iris_state.take_published.assert_called_once_with(destination)
    else:
        comm.iris_state.take_published.assert_not_called()
    comm.iris_state = None
    if rows == 16 and eligible:
        projection.reduce_results = True
        assert comm.acquire_projection_output(like, projection) is None
        projection.reduce_results = False
        mapping.moe.ep_size = 8
        assert comm.acquire_projection_output(like, projection) is None


@pytest.mark.parametrize(
    "rows,is_cdna4,eligible",
    [
        (64, True, False),
        (192, True, False),
        (200, True, True),
        (201, True, False),
        (16384, True, True),
        (16392, True, False),
        (512, False, False),
    ],
)
def test_attention_mix_window(monkeypatch, rows, is_cdna4, eligible):
    from tokenspeed.runtime.models import kimi_k3_comm as module

    group = tuple(range(8))
    comm = module.K3AttnComm.__new__(module.K3AttnComm)
    comm.iris_state = None
    comm.mapping = SimpleNamespace(attn=SimpleNamespace(tp_group=group))
    partial = torch.empty((rows, 7168), dtype=torch.bfloat16, device="meta")
    history = torch.empty((4, rows, 7168), dtype=torch.bfloat16, device="meta")
    weight = torch.empty((7168,), dtype=torch.bfloat16, device="meta")
    expected = (object(), object())
    operation = Mock(return_value=expected)
    comm.iris_state = SimpleNamespace(attention_mix=operation)
    monkeypatch.setattr(
        module, "current_platform", lambda: SimpleNamespace(is_cdna4=is_cdna4)
    )
    published = object()
    result = comm.mix_for_moe(
        partial,
        None,
        history,
        weight,
        weight,
        eps=1e-6,
        out_norm_weight=weight,
        out_norm_eps=1e-5,
        num_valid_blocks=4,
        residual_is_sharded=False,
        published=published,
        window_round=None,
        defer_gather=True,
    )
    if eligible:
        assert result is expected
        operation.assert_called_once_with(
            partial,
            None,
            history,
            weight,
            weight,
            eps=1e-6,
            out_norm_weight=weight,
            out_norm_eps=1e-5,
            num_valid_blocks=4,
            residual_is_sharded=False,
            published=published,
            defer_gather=True,
        )
    else:
        assert result is None
        operation.assert_not_called()


@pytest.mark.parametrize("publisher", [None, 0, 1])
def test_attention_projection_publishes_or_falls_back_to_mm(monkeypatch, publisher):
    from tokenspeed.runtime.models import kimi_k3_comm as module

    activation = torch.empty((8192, 1536), dtype=torch.bfloat16, device="meta")
    weight = torch.empty((7168, 1536), dtype=torch.bfloat16, device="meta")
    out = torch.empty((8192, 7168), dtype=torch.bfloat16, device="meta")
    states = {
        (index,): SimpleNamespace(
            project_attention=Mock(return_value=index == publisher)
        )
        for index in range(2)
    }
    gemm = Mock(return_value=out)
    monkeypatch.setattr(module.K3AttnComm, "iris_states", states)
    monkeypatch.setattr(module, "mm", gemm)
    assert module.project_attention_partial(activation, weight, out) is out
    if publisher is None:
        gemm.assert_called_once_with(activation, weight, bias=None, out=out)
    else:
        gemm.assert_not_called()
    for index, state in enumerate(states.values()):
        if publisher is None or index <= publisher:
            state.project_attention.assert_called_once_with(activation, weight, out)
        else:
            state.project_attention.assert_not_called()


def test_take_published_needs_an_iris_state():
    from tokenspeed.runtime.models import kimi_k3_comm as module

    comm = module.K3AttnComm.__new__(module.K3AttnComm)
    comm.iris_state = None
    partial = torch.empty((8192, 7168), dtype=torch.bfloat16, device="meta")
    assert comm.take_published(partial) is None
    record = object()
    comm.iris_state = SimpleNamespace(take_published=Mock(return_value=record))
    assert comm.take_published(partial) is record
    comm.iris_state.take_published.assert_called_once_with(partial)


def _staged_projection_comm(monkeypatch, staged):
    from tokenspeed.runtime.models import kimi_k3_comm as module

    comm = module.K3AttnComm.__new__(module.K3AttnComm)
    comm.iris_state = None
    comm.hidden_size = 7168
    comm.mapping = SimpleNamespace(attn=SimpleNamespace(tp_size=8, tp_group=(0, 1)))
    monkeypatch.setattr(module.K3AttnComm, "staged_projection", staged)
    monkeypatch.setattr(
        module, "current_platform", lambda: SimpleNamespace(is_cdna4=False)
    )
    return module, comm


@pytest.mark.parametrize(
    "rows,eligible",
    [(1024, False), (1025, True), (8192, True), (8193, False)],
)
def test_staged_projection_window(monkeypatch, rows, eligible):
    from tokenspeed.runtime.layers.dense import UnquantizedLinearMethod

    module, comm = _staged_projection_comm(monkeypatch, ("tp", 8192))
    view = Mock()
    take_view = Mock(return_value=view)
    monkeypatch.setattr(module, "multimem_view", take_view)
    like = torch.empty((rows, 7168), dtype=torch.bfloat16)
    projection = SimpleNamespace(
        quant_method=UnquantizedLinearMethod(),
        weight=torch.empty((7168, 1536), dtype=torch.bfloat16),
        bias=None,
        reduce_results=False,
        input_is_parallel=True,
    )
    out = comm.acquire_projection_output(like, projection)
    assert (out is view) == eligible
    if not eligible:
        take_view.assert_not_called()
        return
    take_view.assert_called_once_with(rows, 7168, "tp")
    projection.reduce_results = True
    assert comm.acquire_projection_output(like, projection) is None
    projection.reduce_results = False
    projection.quant_method = object()
    assert comm.acquire_projection_output(like, projection) is None
    projection.quant_method = UnquantizedLinearMethod()
    monkeypatch.setattr(module.K3AttnComm, "staged_projection", None)
    assert comm.acquire_projection_output(like, projection) is None


def test_staged_projection_reduce_copies_only_the_residual(monkeypatch):
    module, comm = _staged_projection_comm(monkeypatch, ("tp", 8192))
    partial = torch.arange(12, dtype=torch.bfloat16).view(3, 4)
    reduce = Mock(side_effect=lambda view, group_name: view.mul_(2))
    plain = Mock(side_effect=lambda tensor, group: tensor)
    monkeypatch.setattr(module, "multimem_all_reduce_staged", reduce)
    monkeypatch.setattr(module, "all_reduce", plain)
    prefix = torch.ones(3, 4, dtype=torch.bfloat16)
    residual, delta = comm.reduce_for_attnres(partial, prefix, producer_direct=True)
    reduce.assert_called_once_with(partial, "tp")
    plain.assert_not_called()
    assert residual is prefix
    # AttnRes adds the delta in place before the shared experts write the buffer.
    assert delta is partial
    assert torch.equal(delta, torch.arange(12, dtype=torch.bfloat16).view(3, 4) * 2)
    # A block-write layer's residual is the sum itself and outlives the shared partial.
    residual, delta = comm.reduce_for_attnres(partial, None, producer_direct=True)
    assert delta is None
    assert residual.data_ptr() != partial.data_ptr()
    assert torch.equal(residual, torch.arange(12, dtype=torch.bfloat16).view(3, 4) * 4)
    comm.reduce_for_attnres(partial, None, producer_direct=False)
    assert reduce.call_count == 2
    plain.assert_called_once_with(partial, (0, 1))


@pytest.mark.parametrize(
    "is_nvidia,tp_size,max_tokens,flag,prepared",
    [
        (True, 8, 8192, None, True),
        (False, 8, 8192, None, False),
        (True, 1, 8192, None, False),
        (True, 8, 1024, None, False),
        (True, 8, 8192, "force_deterministic_rsag", False),
        (True, 8, 8192, "batch_invariant_collectives", False),
    ],
)
def test_prepare_staged_projection(
    monkeypatch, is_nvidia, tp_size, max_tokens, flag, prepared
):
    module, comm = _staged_projection_comm(monkeypatch, None)
    comm.mapping.attn.tp_size = tp_size
    monkeypatch.setattr(
        module,
        "current_platform",
        lambda: SimpleNamespace(is_nvidia=is_nvidia, is_cdna4=False),
    )
    monkeypatch.setattr(
        module, "global_server_args_dict", {} if flag is None else {flag: True}
    )
    monkeypatch.setattr(
        module, "_get_process_group", lambda ranks: SimpleNamespace(group_name="tp")
    )
    prealloc = Mock(return_value=True)
    monkeypatch.setattr(module, "multimem_prealloc", prealloc)
    assert comm.prepare_staged_projection(max_tokens) == prepared
    if not prepared:
        prealloc.assert_not_called()
        assert module.K3AttnComm.staged_projection is None
        return
    prealloc.assert_called_once_with(8192, (7168,), "tp")
    assert module.K3AttnComm.staged_projection == ("tp", 8192)
    # Later layers share the buffer; a wider request cannot grow it.
    assert comm.prepare_staged_projection(4096)
    assert prealloc.call_count == 1
    with pytest.raises(RuntimeError, match="Cannot grow"):
        comm.prepare_staged_projection(16384)


def test_a_forward_reload_keeps_the_prepared_communication_state(monkeypatch, request):
    from tokenspeed_kernel.hot_reload import SourceTracker, reload_modules

    from tokenspeed.runtime.models import kimi_k3_comm
    from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm, K3MoeTailComm

    # As prepare() and the first instance leave it; objects stand in for workspaces.
    prepared = {
        (K3AttnComm, "_prepared_hidden_size"): 7168,
        (K3AttnComm, "attn_ar_fusion_ok"): True,
        (K3AttnComm, "dummy_norm"): object(),
        (K3AttnComm, "cute_ar"): object(),
        (K3AttnComm, "staged_projection"): ("group", 8192),
        (K3AttnComm, "row_junction"): object(),
        (K3AttnComm, "iris_states"): {(0, 1): object()},
        (K3MoeTailComm, "_routed_workspace"): object(),
        (K3MoeTailComm, "_latent_tail"): object(),
        (K3MoeTailComm, "_stage2_capacity"): 8192,
        (K3MoeTailComm, "_multimem_group_name"): "group",
        (K3MoeTailComm, "_workspace_config"): ((0, 1), 3584, 16, 1e-5),
    }
    for (owner, name), value in prepared.items():
        monkeypatch.setattr(owner, name, value)
    tracker = SourceTracker([kimi_k3_comm.__name__], loaded_at=time.time())
    tracker.remember_bindings([kimi_k3_comm.__name__])

    report = reload_modules(tracker.read([kimi_k3_comm.__name__]))
    request.addfinalizer(report.revert)

    assert kimi_k3_comm.K3MoeTailComm is K3MoeTailComm
    for (owner, name), value in prepared.items():
        assert vars(owner)[name] is value, f"{owner.__name__}.{name}"


def _recording_junction():
    """A one-rank AttnResJunction with the real ``serves`` that records its launches."""
    from tokenspeed_kernel.thirdparty.cuda.attn_res import AttnResJunction
    from tokenspeed_kernel.thirdparty.flashinfer.plain_all_reduce import (
        PLAIN_ALL_REDUCE_MIN_BYTES,
    )

    class RecordingJunction(AttnResJunction):
        def __init__(self):
            self.hidden_size, self.max_rows = 7168, 512
            self.min_rows = -(-PLAIN_ALL_REDUCE_MIN_BYTES // (2 * 7168))
            self.calls = []

        def __call__(self, *args):
            self.calls.append(args)
            partial, _, residual, has_prefix = args[:4]
            # One rank's all-reduce is its own partial.
            if has_prefix:
                residual.add_(partial)
            else:
                residual.copy_(partial)
            return "hidden"

    return RecordingJunction()


def _junction_mix(monkeypatch, rows, num_valid_blocks, block_write_idx):
    from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm

    junction = _recording_junction()
    monkeypatch.setattr(K3AttnComm, "attnres_junction", junction)
    partial = torch.full((rows, 7168), 3, dtype=torch.bfloat16)
    # Before a block-write layer the sum itself is the residual.
    prefix = torch.ones_like(partial) if block_write_idx < 0 else None
    blocks = torch.zeros((num_valid_blocks + 1, rows, 7168), dtype=torch.bfloat16)
    weights = (Mock(), Mock(), Mock())
    mixed = K3AttnComm.junction_mix(
        partial,
        0,
        prefix,
        blocks,
        num_valid_blocks,
        weights,
        eps=1e-6,
        out_norm_eps=1e-6,
        block_write_idx=block_write_idx,
    )
    return junction, prefix, blocks, mixed


@pytest.mark.parametrize(
    "rows, served", [(73, False), (74, True), (512, True), (513, False)]
)
def test_the_attnres_junction_serves_where_bt_reduces(monkeypatch, rows, served):
    """One launch replaces BT and the mix from BT's payload threshold to the mailboxes' rows."""
    junction, prefix, _, mixed = _junction_mix(monkeypatch, rows, 2, block_write_idx=-1)
    assert (mixed is not None) == served
    assert len(junction.calls) == int(served)
    if served:
        assert mixed == (prefix, "hidden")
        args = junction.calls[0]
        assert args[2] is prefix and args[3] is True and args[5] == 2
        assert args[4].shape == (2, rows, 7168)


@pytest.mark.parametrize("sources, served", [(12, True), (13, False)])
def test_the_attnres_junction_mixes_at_most_its_sources(monkeypatch, sources, served):
    """Past the kernel's source count the separate reduce and mix serve instead."""
    junction, _, _, mixed = _junction_mix(
        monkeypatch, 128, sources - 1, block_write_idx=-1
    )
    assert (mixed is not None) == served
    assert len(junction.calls) == int(served)


def test_the_attnres_junction_keeps_the_sum_in_the_snapshot_slot(monkeypatch):
    """Before a block-write layer the junction leaves the sum in the new snapshot."""
    _, _, blocks, mixed = _junction_mix(monkeypatch, 128, 2, block_write_idx=2)
    residual, hidden = mixed
    assert hidden == "hidden"
    assert residual.data_ptr() == blocks[2].data_ptr()
    assert torch.all(blocks[2] == 3) and not blocks[:2].any()


def test_the_attnres_junction_refuses_a_prefix_before_a_block_write_layer(monkeypatch):
    """A prefix contradicts a block-write layer, whose residual is the sum itself."""
    from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm

    junction = _recording_junction()
    monkeypatch.setattr(K3AttnComm, "attnres_junction", junction)
    partial = torch.empty((128, 7168), dtype=torch.bfloat16)
    blocks = torch.empty((3, 128, 7168), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="sum itself"):
        K3AttnComm.junction_mix(
            partial,
            0,
            torch.empty_like(partial),
            blocks,
            2,
            (Mock(), Mock(), Mock()),
            eps=1e-6,
            out_norm_eps=1e-6,
            block_write_idx=2,
        )
    assert junction.calls == []


@pytest.mark.parametrize("ranks, eligible", [(2, False), (4, True), (8, True)])
def test_the_attnres_junction_arms_on_attention_groups_of_four_or_eight_ranks(
    monkeypatch, ranks, eligible
):
    """The attention reduces take the junction on 4 or 8 ranks, whatever group the MoE reduces over."""
    from tokenspeed.runtime.models import kimi_k3_comm
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setattr(
        kimi_k3_comm, "current_platform", lambda: SimpleNamespace(is_nvidia=True)
    )
    monkeypatch.setitem(global_server_args_dict, "force_deterministic_rsag", False)
    monkeypatch.setitem(global_server_args_dict, "batch_invariant_collectives", False)
    comm = object.__new__(kimi_k3_comm.K3AttnComm)
    attention = tuple(range(ranks))
    for moe_group in (attention, tuple(range(8))):
        for dense_group in (attention, tuple(range(8))):
            comm.mapping = SimpleNamespace(
                attn=SimpleNamespace(tp_group=attention),
                moe=SimpleNamespace(tp_ep_group=moe_group),
                dense=SimpleNamespace(tp_group=dense_group),
            )
            assert comm._attnres_junction_eligible() is eligible
    # A dense MLP off the attention group runs no collective between two layers' junctions.
    comm.mapping.dense = SimpleNamespace(tp_group=(0,))
    assert not comm._attnres_junction_eligible()
    comm.mapping.dense = SimpleNamespace(tp_group=tuple(range(8)))
    monkeypatch.setitem(global_server_args_dict, "batch_invariant_collectives", True)
    assert not comm._attnres_junction_eligible()


@pytest.mark.parametrize(
    "layout, shares",
    [
        (dict(world_size=8, attn_tp_size=8, moe_tp_size=8), True),
        (dict(world_size=8, attn_tp_size=4, attn_dp_size=2, moe_ep_size=8), False),
        (dict(world_size=4, attn_tp_size=4, moe_tp_size=4), False),
        (dict(world_size=16, attn_tp_size=8, attn_dp_size=2, moe_ep_size=16), False),
    ],
)
def test_the_moe_takes_the_junction_on_eight_ranks_of_the_attention_group(
    layout, shares
):
    """The MoE parity and the owned rows serve only a MoE on the junction's eight ranks."""
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.models.kimi_k3_comm import moe_shares_attnres_junction

    assert moe_shares_attnres_junction(Mapping(rank=0, **layout)) is shares


@pytest.mark.parametrize("ranks", [4, 8])
def test_the_junction_probe_refuses_a_group_multicast_does_not_reach(
    monkeypatch, ranks
):
    """Every rank's own probe can pass on a group split across hosts with no shared fabric."""
    from tokenspeed_kernel.ops.communication import fabric
    from tokenspeed_kernel.thirdparty.cuda import attn_res
    from tokenspeed_kernel.thirdparty.flashinfer import plain_all_reduce

    # Each rank's local probes pass; only the group's reach decides.
    monkeypatch.setattr(
        plain_all_reduce, "plain_all_reduce_support_error", lambda *args: None
    )
    monkeypatch.setattr(attn_res, "_kernel_support_error", lambda *args: None)
    group = SimpleNamespace(size=lambda: ranks)
    for reachable in (True, False):
        monkeypatch.setattr(fabric, "multicast_reachable", lambda _: reachable)
        error = attn_res.AttnResJunction.support_error(group, 7168, 1024)
        assert (error is None) is reachable


@pytest.mark.parametrize("ranks", [4, 8])
def test_owned_rows_start_at_the_same_rows_per_rank(monkeypatch, ranks):
    """Owned-row junctions serve from 64 rows a rank: 512 rows over eight ranks, 256 over four."""
    from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm

    monkeypatch.setattr(
        K3AttnComm, "attnres_junction", SimpleNamespace(ranks=ranks, max_rows=2048)
    )
    assert not K3AttnComm.owns_rows(64 * ranks - 1)
    assert K3AttnComm.owns_rows(64 * ranks)
    assert K3AttnComm.owns_rows(2048) and not K3AttnComm.owns_rows(2049)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the probe's vote tensor is on CUDA"
)
@pytest.mark.parametrize(
    "layout, keeps_rows",
    [
        (dict(world_size=4, attn_tp_size=4, moe_tp_size=4), False),
        (dict(world_size=8, attn_tp_size=4, attn_dp_size=2, moe_ep_size=8), True),
        (dict(world_size=8, attn_tp_size=8, moe_tp_size=8), True),
    ],
)
def test_the_junction_reserves_owned_rows_only_where_the_moe_takes_them(
    monkeypatch, layout, keeps_rows
):
    """A TP4 group whose MoE reduces every row builds the junction without the owned-row buffers."""
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.models import kimi_k3_comm
    from tokenspeed.runtime.utils.env import global_server_args_dict

    built = []

    class RecordingJunction:
        @staticmethod
        def support_error(group, hidden_size, max_rows):
            return None

        def __init__(self, group, max_rows, hidden_size, *, keeps_rows):
            built.append(keeps_rows)

    monkeypatch.setattr(kimi_k3_comm, "AttnResJunction", RecordingJunction)
    monkeypatch.setattr(kimi_k3_comm.K3AttnComm, "attnres_junction", None)
    monkeypatch.setattr(kimi_k3_comm, "_get_process_group", lambda ranks: object())
    # The probe's vote is a collective; one process stands for the group.
    monkeypatch.setattr(kimi_k3_comm.dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        kimi_k3_comm, "current_platform", lambda: SimpleNamespace(is_nvidia=True)
    )
    for name, value in (
        ("force_deterministic_rsag", False),
        ("batch_invariant_collectives", False),
        ("enable_memory_saver", False),
        ("device", "cuda"),
    ):
        monkeypatch.setitem(global_server_args_dict, name, value)
    comm = object.__new__(kimi_k3_comm.K3AttnComm)
    comm.mapping = Mapping(rank=0, **layout)
    comm.hidden_size = 7168
    assert comm.prepare_attnres_junction(1024)
    assert built == [keeps_rows]


@pytest.mark.parametrize("case", ["prefix", "block_write", "eps", "sources", "narrow"])
def test_summed_rows_keep_this_rank_rows_of_the_residual(monkeypatch, case):
    """The attention-DP tail's rows update in place, or land in the next layer's snapshot slot."""
    from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm

    calls = []

    def mix_owned_sum(*args):
        calls.append(args)
        return "hidden"

    junction = SimpleNamespace(
        ranks=4, max_rows=1024, MAX_SOURCES=12, mix_owned_sum=mix_owned_sum
    )
    monkeypatch.setattr(K3AttnComm, "attnres_junction", junction)
    rows, first, count = 1024, 512, 256
    prefix = torch.empty((count, 7168), dtype=torch.bfloat16)
    blocks = torch.empty((12, rows, 7168), dtype=torch.bfloat16)
    mixed = K3AttnComm.mix_summed_rows(
        prefix,
        torch.empty_like(prefix),
        torch.empty_like(prefix),
        255 if case == "narrow" else rows,
        first,
        blocks,
        12 if case == "sources" else 3,
        (Mock(), Mock(), Mock()),
        eps=1e-6,
        out_norm_eps=1e-5 if case == "eps" else 1e-6,
        block_write_idx=4 if case == "block_write" else -1,
    )
    if case in ("eps", "sources", "narrow"):
        assert mixed is None and calls == []
        return
    residual, hidden = mixed
    assert hidden == "hidden"
    if case == "block_write":
        assert residual.data_ptr() == blocks[4, first].data_ptr()
        assert residual.shape == (count, 7168)
    else:
        assert residual is prefix
    # The MoE parity, and the residual rows as the kernel's output.
    assert calls[0][3] == 1 and calls[0][4] is residual


@pytest.mark.parametrize(
    "layout, takes",
    [
        (dict(world_size=8, attn_tp_size=4, attn_dp_size=2, moe_ep_size=8), True),
        (dict(world_size=8, attn_tp_size=8, moe_tp_size=8), False),
        (dict(world_size=8, attn_tp_size=1, attn_dp_size=8, moe_ep_size=8), False),
    ],
)
def test_the_attention_dp_tail_takes_owned_rows_with_attention_tp(layout, takes):
    """Under attention DP with EP each attention-TP rank's routed slice is its owned rows."""
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.models.kimi_k3_comm import attention_dp_moe_takes_owned_rows

    assert attention_dp_moe_takes_owned_rows(Mapping(rank=0, **layout)) is takes


@pytest.mark.parametrize("ranks", [4, 8])
@pytest.mark.parametrize("padded", [True, False])
def test_the_junction_owns_the_rows_scatter_count_gives_each_rank(ranks, padded):
    """Owned-row junctions and the attention-DP MoE split a forward's rows alike, at every decode bucket."""
    from tokenspeed_kernel.thirdparty.cuda.attn_res import owned_row_share

    from tokenspeed.runtime.execution.forward_step import (
        DecodeLadderArgs,
        get_batch_sizes_to_capture,
    )
    from tokenspeed.runtime.execution.query_shard import scatter_count

    ladder = get_batch_sizes_to_capture(
        DecodeLadderArgs(
            cudagraph_capture_sizes=None,
            max_num_seqs=512,
            data_parallel_size=2,
            disable_cuda_graph_padding=not padded,
            max_cudagraph_capture_size=512,
        )
    )
    widths = (1, 4, 8)
    # Odd counts no bucket pads to, as an eager forward takes them.
    for rows in sorted({b * w for b in ladder for w in widths} | {37, 1021}):
        first = 0
        for rank, count in enumerate(scatter_count(rows, ranks)):
            assert owned_row_share(rows, ranks, rank) == (first, count), (rows, rank)
            first += count


def _recording_row_junction(rank):
    """An AttnResRowJunction with the real ``serves`` and split that records its launches."""
    from tokenspeed_kernel.thirdparty.cuda.attn_res import AttnResRowJunction

    class RecordingRowJunction(AttnResRowJunction):
        def __init__(self):
            self.hidden_size, self.max_rows, self.rank = 7168, 8192, rank
            self.calls = []

        def __call__(self, *args, scatter_columns, window_round):
            self.calls.append((args, scatter_columns, window_round))
            return "hidden"

    return RecordingRowJunction()


@pytest.mark.parametrize("case", ["full", "sharded", "no_prefix", "block_write", "eps"])
def test_the_row_junction_keeps_this_rank_rows(monkeypatch, case):
    """The residual the row junction updates is this rank's rows of the right tensor."""
    from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm

    rows, rank = 2047, 7
    junction = _recording_row_junction(rank)
    monkeypatch.setattr(K3AttnComm, "row_junction", junction)
    monkeypatch.setattr(K3AttnComm, "staged_projection", ("tp", 8192))
    address = Mock(return_value=1234)
    monkeypatch.setattr(
        "tokenspeed.runtime.models.kimi_k3_comm.multimem_multicast_address", address
    )
    partial = torch.empty((rows, 7168), dtype=torch.bfloat16)
    blocks = torch.empty((5, rows, 7168), dtype=torch.bfloat16)
    full = torch.empty_like(partial)
    prefix = {
        "full": full,
        "sharded": full[1792:].clone(),
        "no_prefix": None,
        "block_write": None,
        "eps": full,
    }[case]
    weights = (Mock(), Mock(), Mock())
    mixed = K3AttnComm.mix_rows(
        partial,
        prefix,
        blocks,
        3,
        weights,
        eps=1e-6,
        out_norm_eps=1e-5 if case == "eps" else 1e-6,
        block_write_idx=4 if case == "block_write" else -1,
        residual_is_sharded=case == "sharded",
        scatter_columns=case == "full",
        window_round=None,
    )
    if case == "eps":
        assert mixed is None and not junction.calls
        return
    args, scatter, window_round = junction.calls[0]
    assert window_round is None
    residual = args[2]
    assert mixed == (residual, "hidden")
    assert residual.shape == (255, 7168)
    assert args[0] is partial and args[1] == 1234 and args[3] is (prefix is not None)
    assert args[4] is blocks and args[5] == 3
    assert args[6:9] == weights and args[9] == 1e-6
    assert scatter is (case == "full")
    address.assert_called_once_with(partial, "tp")
    if case == "full":
        assert residual.data_ptr() == full[1792].data_ptr()
    elif case == "sharded":
        assert residual is prefix
    elif case == "block_write":
        assert residual.data_ptr() == blocks[4, 1792].data_ptr()


def test_the_row_junction_mixes_at_most_its_sources(monkeypatch):
    from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm

    monkeypatch.setattr(K3AttnComm, "row_junction", _recording_row_junction(0))
    partial = torch.empty((2048, 7168), dtype=torch.bfloat16)
    blocks = torch.empty((12, 2048, 7168), dtype=torch.bfloat16)
    mixed = K3AttnComm.mix_rows(
        partial,
        None,
        blocks,
        12,
        (Mock(), Mock(), Mock()),
        eps=1e-6,
        out_norm_eps=1e-6,
        block_write_idx=-1,
        residual_is_sharded=False,
        scatter_columns=False,
        window_round=None,
    )
    assert mixed is None and not K3AttnComm.row_junction.calls


def test_the_row_junction_takes_every_windowed_partial(monkeypatch):
    """Reject a windowed partial when its junction declines it.

    Windows were signalled to every rank, so declining them must fail.
    """
    from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm, RowWindowRound

    monkeypatch.setattr(K3AttnComm, "row_junction", _recording_row_junction(0))
    partial = torch.empty((8192, 7168), dtype=torch.bfloat16)
    window_round = RowWindowRound(318, torch.cuda.Event())
    with pytest.raises(ValueError, match="must take the windows"):
        K3AttnComm.mix_rows(
            partial,
            None,
            torch.empty((2, 8192, 7168), dtype=torch.bfloat16),
            1,
            (Mock(), Mock(), Mock()),
            eps=1e-6,
            out_norm_eps=1e-5,
            block_write_idx=-1,
            residual_is_sharded=False,
            scatter_columns=False,
            window_round=window_round,
        )
    assert not K3AttnComm.row_junction.calls


def _recording_owned_junction(rank):
    """An AttnResJunction with the real ``serves`` and split that records its owned-row launches."""
    from tokenspeed_kernel.thirdparty.cuda.attn_res import AttnResJunction
    from tokenspeed_kernel.thirdparty.flashinfer.plain_all_reduce import (
        PLAIN_ALL_REDUCE_MIN_BYTES,
    )

    class RecordingOwnedJunction(AttnResJunction):
        def __init__(self):
            self.hidden_size, self.max_rows, self.rank, self.ranks = 7168, 1024, rank, 8
            self.min_rows = -(-PLAIN_ALL_REDUCE_MIN_BYTES // (2 * 7168))
            self.residual = torch.empty((128, 7168), dtype=torch.bfloat16)
            self.calls = []

        def mix_owned(self, *args):
            self.calls.append(args)
            return "hidden"

    return RecordingOwnedJunction()


@pytest.mark.parametrize(
    "case", ["full", "sharded", "no_prefix", "block_write", "eps", "sources"]
)
def test_the_owned_row_junction_keeps_this_rank_rows(monkeypatch, case):
    """The residual the owned-row junction updates is this rank's rows of the right tensor."""
    from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm

    rows, rank = 1023, 7
    junction = _recording_owned_junction(rank)
    monkeypatch.setattr(K3AttnComm, "attnres_junction", junction)
    partial = torch.empty((rows, 7168), dtype=torch.bfloat16)
    blocks = torch.empty((12, rows, 7168), dtype=torch.bfloat16)
    full = torch.empty_like(partial)
    prefix = {
        "full": full,
        "sharded": full[896:].clone(),
        "no_prefix": None,
        "block_write": None,
        "eps": full,
        "sources": full,
    }[case]
    weights = (Mock(), Mock(), Mock())
    mixed = K3AttnComm.mix_owned_rows(
        partial,
        1,
        prefix,
        blocks,
        12 if case == "sources" else 3,
        weights,
        eps=1e-6,
        out_norm_eps=1e-5 if case == "eps" else 1e-6,
        block_write_idx=4 if case == "block_write" else -1,
        residual_is_sharded=case == "sharded",
        scatter_columns=case == "full",
    )
    if case in ("eps", "sources"):
        assert mixed is None and not junction.calls
        return
    args = junction.calls[0]
    residual = args[2]
    assert mixed == (residual, "hidden")
    assert residual.shape == (127, 7168)
    assert args[0] is partial and args[1] == 1 and args[3] is (prefix is not None)
    assert args[4] is blocks and args[5] == 3
    assert args[6:9] == weights and args[9] == 1e-6
    assert args[10] is (case == "full")
    if case == "full":
        assert residual.data_ptr() == full[896].data_ptr()
    elif case == "sharded":
        assert residual is prefix
    elif case == "no_prefix":
        assert residual.data_ptr() == junction.residual.data_ptr()
    elif case == "block_write":
        assert residual.data_ptr() == blocks[4, 896].data_ptr()


@pytest.mark.parametrize(
    "rows, owned",
    [(511, False), (512, True), (1024, True), (2048, True), (2049, False)],
)
def test_the_owned_row_junctions_serve_decode_widths(monkeypatch, rows, owned):
    """From the measured threshold through the mailbox junction's rows; the row junction past them."""
    from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm

    monkeypatch.setattr(
        K3AttnComm, "attnres_junction", SimpleNamespace(ranks=8, max_rows=2048)
    )
    assert K3AttnComm.owns_rows(rows) is owned
    monkeypatch.setattr(
        K3AttnComm, "attnres_junction", SimpleNamespace(ranks=8, max_rows=768)
    )
    assert K3AttnComm.owns_rows(rows) is (owned and rows <= 768)
    monkeypatch.setattr(K3AttnComm, "attnres_junction", None)
    assert not K3AttnComm.owns_rows(rows)


def test_owned_rows_gather_on_alternating_parities(monkeypatch):
    """Consecutive gathers of owned rows alternate their Lamport rows; other widths take the row junction's."""
    from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm

    calls = []

    def gather(owned, rows, parity):
        calls.append((owned, rows, parity))
        return "gathered"

    monkeypatch.setattr(
        K3AttnComm,
        "attnres_junction",
        SimpleNamespace(ranks=8, max_rows=1024, gather_owned=gather),
    )
    monkeypatch.setattr(K3AttnComm, "owned_gather_parity", 0)
    owned = torch.empty((64, 7168), dtype=torch.bfloat16)
    assert [K3AttnComm.gather_rows(owned, 512, "tp") for _ in range(3)] == [
        "gathered"
    ] * 3
    assert [parity for *_, parity in calls] == [0, 1, 0]
    assert all(rows == 512 and o is owned for o, rows, _ in calls)
    row = Mock(gather=Mock(return_value=torch.zeros(2)))
    monkeypatch.setattr(K3AttnComm, "row_junction", row)
    K3AttnComm.gather_rows(owned, 2047, "tp")
    row.gather.assert_called_once_with(owned, 2047)
    assert len(calls) == 3


@pytest.mark.parametrize("rows", [511, 512])
def test_mix_for_moe_keeps_owned_rows_in_the_decode_junction(monkeypatch, rows):
    """At owned-row widths the attention junction scatters the residual's columns; below, the row junction is asked."""
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm

    monkeypatch.setattr(
        K3AttnComm, "attnres_junction", SimpleNamespace(ranks=8, max_rows=1024)
    )
    owned_mix = Mock(return_value="owned")
    row_mix = Mock(return_value=None)
    monkeypatch.setattr(K3AttnComm, "mix_owned_rows", owned_mix)
    monkeypatch.setattr(K3AttnComm, "mix_rows", row_mix)
    monkeypatch.setattr(
        "tokenspeed.runtime.models.kimi_k3_comm.current_platform",
        lambda: SimpleNamespace(is_cdna4=False),
    )
    comm = object.__new__(K3AttnComm)
    comm.mapping = Mapping(rank=0, world_size=8, attn_tp_size=8, moe_tp_size=8)
    partial = torch.empty((rows, 7168), dtype=torch.bfloat16)
    prefix, blocks = object(), object()
    weights = (object(), object(), object())
    mixed = comm.mix_for_moe(
        partial,
        prefix,
        blocks,
        weights[0],
        weights[1],
        eps=1e-6,
        out_norm_weight=weights[2],
        out_norm_eps=1e-6,
        num_valid_blocks=3,
        residual_is_sharded=True,
        published=None,
        window_round=None,
        defer_gather=False,
    )
    if rows == 512:
        assert mixed == "owned"
        owned_mix.assert_called_once_with(
            partial,
            0,
            prefix,
            blocks,
            3,
            weights,
            eps=1e-6,
            out_norm_eps=1e-6,
            block_write_idx=-1,
            residual_is_sharded=True,
            scatter_columns=True,
        )
        row_mix.assert_not_called()
    else:
        assert mixed is None
        owned_mix.assert_not_called()
        row_mix.assert_called_once()


def test_mix_for_moe_scatters_columns_only_for_the_tp_moe(monkeypatch):
    """The attention-DP tail adds its own rows, so its MoE input mix leaves no column blocks."""
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm

    monkeypatch.setattr(
        K3AttnComm, "attnres_junction", SimpleNamespace(ranks=4, max_rows=1024)
    )
    owned_mix = Mock(return_value="owned")
    monkeypatch.setattr(K3AttnComm, "mix_owned_rows", owned_mix)
    monkeypatch.setattr(
        "tokenspeed.runtime.models.kimi_k3_comm.current_platform",
        lambda: SimpleNamespace(is_cdna4=False),
    )
    comm = object.__new__(K3AttnComm)
    comm.mapping = Mapping(
        rank=0, world_size=8, attn_tp_size=4, attn_dp_size=2, moe_ep_size=8
    )
    weights = (object(), object(), object())
    mixed = comm.mix_for_moe(
        torch.empty((256, 7168), dtype=torch.bfloat16),
        object(),
        object(),
        weights[0],
        weights[1],
        eps=1e-6,
        out_norm_weight=weights[2],
        out_norm_eps=1e-6,
        num_valid_blocks=3,
        residual_is_sharded=True,
        published=None,
        window_round=None,
        defer_gather=False,
    )
    assert mixed == "owned"
    assert owned_mix.call_args.kwargs["scatter_columns"] is False


@pytest.mark.parametrize(
    "staged, attn_tp, moe_tp, moe_ep, prepared",
    [
        (("tp", 8192), 8, 8, 1, True),
        (None, 8, 8, 1, False),
        (("tp", 8192), 4, 8, 1, False),
        (("tp", 8192), 8, 4, 2, False),
    ],
)
@pytest.mark.parametrize(
    "timeout_s, timeout_ns",
    [(None, 1770 * 10**9), (600, 570 * 10**9), (60, 30 * 10**9)],
)
def test_prepare_row_junction(
    monkeypatch, staged, attn_tp, moe_tp, moe_ep, prepared, timeout_s, timeout_ns
):
    from tokenspeed.runtime.distributed.mapping import Mapping

    module, comm = _staged_projection_comm(monkeypatch, staged)
    comm.mapping = Mapping(
        rank=0,
        world_size=8,
        attn_tp_size=attn_tp,
        moe_tp_size=moe_tp,
        moe_ep_size=moe_ep,
    )
    monkeypatch.setattr(module.K3AttnComm, "row_junction", None)
    monkeypatch.setattr(
        module, "_get_process_group", lambda ranks: SimpleNamespace(group_name="tp")
    )
    built, lent = [], []

    class BuiltJunction(module.AttnResRowJunction):
        def __init__(self, group, max_rows, hidden_size, *, timeout_ns):
            built.append((group.group_name, max_rows, hidden_size, timeout_ns))
            self.max_rows = max_rows
            self.gathered, self.gathered_peers, self.gathered_handle = (
                object(),
                object(),
                object(),
            )

    monkeypatch.setattr(module, "AttnResRowJunction", BuiltJunction)
    monkeypatch.setattr(
        module, "lend_head_row_workspace", lambda *args: lent.append(args)
    )
    monkeypatch.setitem(
        module.global_server_args_dict, "distributed_timeout_seconds", timeout_s
    )
    assert comm.prepare_row_junction() == prepared
    if not prepared:
        assert not built and not lent and module.K3AttnComm.row_junction is None
        return
    # Window waits end before the process group's timeout: 30 s before, or at half a short one.
    assert built == [("tp", 8192, 7168, timeout_ns)]
    # The DSA prefill's inverse row exchange over the attention group borrows the gather buffer.
    junction = module.K3AttnComm.row_junction
    assert lent == [
        (
            tuple(range(8)),
            junction.gathered,
            junction.gathered_peers,
            junction.gathered_handle,
        )
    ]
    # Later layers share the buffers; a wider staging buffer cannot grow them.
    assert comm.prepare_row_junction() and len(built) == len(lent) == 1
    monkeypatch.setattr(module.K3AttnComm, "staged_projection", ("tp", 16384))
    with pytest.raises(RuntimeError, match="Cannot grow"):
        comm.prepare_row_junction()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
