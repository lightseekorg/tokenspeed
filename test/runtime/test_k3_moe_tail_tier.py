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

"""K3 routed-workspace capacity, input contracts, and second-stage assembly."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.models import kimi_k3_comm as mod


@pytest.fixture(autouse=True)
def reset_workspace(monkeypatch):
    monkeypatch.setattr(mod.K3MoeTailComm, "_routed_workspace", None)
    monkeypatch.setattr(mod.K3MoeTailComm, "_workspace_config", None)
    monkeypatch.setattr(mod.K3MoeTailComm, "_latent_tail", None)
    monkeypatch.setattr(mod.K3MoeTailComm, "_stage2_capacity", None)
    monkeypatch.setattr(mod.K3MoeTailComm, "_multimem_group_name", None)


def _comm(*, enabled, capacity, deferred):
    comm = object.__new__(mod.K3MoeTailComm)
    workspace = SimpleNamespace(
        max_num_tokens=capacity,
        supports_num_tokens=lambda m: 0 < m <= capacity,
    )
    mod.K3MoeTailComm._routed_workspace = workspace
    mod.K3MoeTailComm._stage2_capacity = capacity
    comm.use_allreduce_fusion = enabled
    comm.defer_finalize = enabled and deferred
    comm.routed_norm = SimpleNamespace(weight=object())
    return comm


def test_prepared_capacity_covers_tokens_above_8192(monkeypatch):
    comm = _comm(enabled=True, capacity=16384, deferred=True)
    output = object()
    reduce = Mock(return_value=output)
    monkeypatch.setattr(mod, "allreduce_fusion", reduce)
    routed = (object(), object(), object())
    assert comm.routed_ar_fusion(routed, 8193) is output
    assert reduce.call_args.kwargs["num_tokens"] == 8193
    with pytest.raises(ValueError, match="exceeds"):
        comm.routed_ar_fusion(routed, 16385)
    reduce.assert_called_once()


@pytest.mark.parametrize(
    "tp,ep,capacity",
    [
        (4, 1, 32768),
        (8, 1, 32768),
        (16, 1, 32768),
        (1, 4, 32768),
        (1, 8, 32768),
        (1, 16, 32768),
        (8, 1, 1024),
        (8, 1, 1025),
    ],
)
def test_workspace_uses_serving_capacity_once(monkeypatch, tp, ep, capacity):
    group_size = tp * ep
    group = SimpleNamespace(group_name=f"moe_tp{tp}_ep{ep}")
    workspace = SimpleNamespace(max_num_tokens=capacity)
    create = Mock(return_value=workspace)
    small = Mock()
    prealloc = Mock(return_value=True)
    monkeypatch.setattr(mod, "KimiK3LatentTailOp", small)
    monkeypatch.setattr(mod, "multimem_prealloc", prealloc)
    monkeypatch.setattr(mod, "_get_process_group", lambda ranks: group)
    monkeypatch.setattr(mod, "create_allreduce_fusion_workspace", create)
    monkeypatch.setattr(
        mod, "current_platform", lambda: SimpleNamespace(is_blackwell=True)
    )
    monkeypatch.setattr(mod, "global_server_args_dict", {"disable_pdl": True})
    mapping = SimpleNamespace(
        moe=SimpleNamespace(
            tp_size=tp,
            ep_size=ep,
            tp_ep_size=group_size,
            tp_ep_group=tuple(range(group_size)),
        ),
        attn=SimpleNamespace(tp_size=group_size),
    )
    comms = [
        mod.K3MoeTailComm(
            mapping=mapping,
            hidden_size=7168,
            routed_hidden=3584,
            top_k=16,
            routed_norm=SimpleNamespace(variance_epsilon=1e-5),
            up_proj=SimpleNamespace(shard_group=mapping.moe.tp_ep_group),
            experts_supports_deferred_finalize=True,
        )
        for _ in range(2)
    ]
    assert comms[0].prepare(capacity)
    assert comms[1]._routed_workspace is workspace
    assert comms[1].prepare(capacity)
    assert comms[1].prepare(min(8192, capacity))
    create.assert_called_once_with(
        group=group, hidden_size=3584, top_k=16, max_num_tokens=capacity, rms_eps=1e-5
    )
    small.assert_called_once_with(group=group, hidden_size=7168, latent_size=3584)
    if capacity > 1024:
        prealloc.assert_called_once_with(capacity, (7168,), group.group_name)
    else:
        prealloc.assert_not_called()
        assert comms[0]._multimem_group_name is None
    with pytest.raises(RuntimeError, match="grow"):
        comms[1].prepare(capacity + 1)


def test_model_prepares_routed_workspace_at_serving_limit(monkeypatch):
    from tokenspeed.runtime.models import kimi_k3

    layers = []
    for _ in range(2):
        moe = object.__new__(kimi_k3.KimiLinearMoE)
        torch.nn.Module.__init__(moe)
        moe.shared_experts = SimpleNamespace(shared_parallel=None)
        moe.comm = SimpleNamespace(prepare=Mock(return_value=True))
        layer = object.__new__(kimi_k3.KimiLinearDecoderLayer)
        torch.nn.Module.__init__(layer)
        layer.is_moe_layer = True
        layer.block_sparse_moe = moe
        layer.k3_comm = SimpleNamespace(
            iris_state=None,
            prepare_staged_projection=Mock(return_value=True),
            prepare_row_junction=Mock(return_value=True),
            prepare_attnres_junction=Mock(return_value=True),
        )
        layers.append(layer)
    group = tuple(range(8))
    owner = SimpleNamespace(
        model=SimpleNamespace(layers=layers, iris_states={}),
        mapping=SimpleNamespace(
            attn=SimpleNamespace(tp_group=group, dp_size=1),
            moe=SimpleNamespace(tp_ep_group=group),
            lm_head=SimpleNamespace(tp_group=group),
        ),
        config=SimpleNamespace(hidden_size=7168, routed_expert_hidden_size=3584),
        _kvp_decode_topk_merge=Mock(return_value=(0, 0)),
        _kvp_decode_exchange_bytes=Mock(return_value=0),
        _prepare_decode_chain=Mock(return_value=False),
        _prepare_moe_tail=Mock(return_value=False),
    )
    monkeypatch.setattr(kimi_k3, "prepare_k3_all_reduce_buffers", lambda **kw: False)
    monkeypatch.setitem(kimi_k3.global_server_args_dict, "max_num_seqs", 64)
    assert kimi_k3.KimiLinearForCausalLM.prepare_communication_runtime(owner, 32768)
    layers[0].block_sparse_moe.comm.prepare.assert_called_once_with(32768)
    layers[1].block_sparse_moe.comm.prepare.assert_not_called()
    # Layers share the o-projection staging; the first prepares it.
    layers[0].k3_comm.prepare_staged_projection.assert_called_once_with(32768)
    layers[1].k3_comm.prepare_staged_projection.assert_not_called()
    # The row junctions reduce what that staging holds.
    layers[0].k3_comm.prepare_row_junction.assert_called_once_with()
    layers[1].k3_comm.prepare_row_junction.assert_not_called()
    # The AttnRes junction mailboxes hold the decode rows only.
    decode_rows = (
        kimi_k3.global_server_args_dict["max_num_seqs"] * kimi_k3._decode_verify_width()
    )
    layers[0].k3_comm.prepare_attnres_junction.assert_called_once_with(
        min(32768, decode_rows)
    )
    layers[1].k3_comm.prepare_attnres_junction.assert_not_called()


@pytest.mark.parametrize(
    "enabled,deferred", [(True, False), (True, True), (False, False)]
)
def test_routed_implementations_use_same_second_stage(monkeypatch, enabled, deferred):
    m = 33
    local_routed = torch.full((m, 3), 2, dtype=torch.bfloat16)
    summed_routed = torch.full_like(local_routed, 4)
    normalized = torch.ones_like(local_routed)
    shared = torch.ones(m, 16, dtype=torch.bfloat16)
    residual = torch.full_like(shared, 3)
    reduced = torch.full_like(shared, 21)
    fused_reduce = Mock(return_value=normalized)
    monkeypatch.setattr(mod, "allreduce_fusion", fused_reduce)
    group = tuple(range(8))

    def reduce(value, actual_group):
        assert actual_group == group
        if value.shape[-1] == 3:
            assert value is local_routed
            return summed_routed
        assert torch.all(value[:, :4] == 1)
        assert torch.all(value[:, 4:6] == 10)
        assert torch.all(value[:, 6:] == 1)
        return reduced

    plain_reduce = Mock(side_effect=reduce)
    monkeypatch.setattr(mod, "all_reduce", plain_reduce)
    comm = _comm(enabled=enabled, capacity=16384, deferred=deferred)
    comm.hidden_size = 16
    comm.routed_norm = Mock(
        return_value=normalized, weight=torch.ones(3, dtype=torch.bfloat16)
    )
    comm.up_proj = SimpleNamespace(
        shard_slice=(4, 2), weight=torch.full((2, 3), 2, dtype=torch.bfloat16)
    )
    comm.mapping = SimpleNamespace(
        moe=SimpleNamespace(has_tp_ep=True, tp_ep_size=8, tp_ep_group=group)
    )
    values = (local_routed, object(), object())
    routed_latent = comm.routed_ar_fusion(values if deferred else local_routed, m)
    result = comm.up_proj_inject_ar(
        routed_latent, shared, residual, attention_mix=None, next_mix=None
    )
    if enabled:
        fused_reduce.assert_called_once_with(
            local_routed,
            comm._routed_workspace,
            pattern=(
                mod.AllReduceFusionPattern.MOE_FINALIZE_ALLREDUCE_RMSNORM
                if deferred
                else mod.AllReduceFusionPattern.ALLREDUCE_RMSNORM
            ),
            rms_gamma=comm.routed_norm.weight,
            num_tokens=m,
            expert_weights=values[1] if deferred else None,
            expanded_idx_to_permuted_idx=values[2] if deferred else None,
        )
        comm.routed_norm.assert_not_called()
        plain_reduce.assert_called_once()
    else:
        fused_reduce.assert_not_called()
        comm.routed_norm.assert_called_once_with(summed_routed)
        assert plain_reduce.call_count == 2
    assert result.data_ptr() == reduced.data_ptr()
    torch.testing.assert_close(result, reduced, rtol=0, atol=0)


@pytest.mark.parametrize("injected", [False, True])
@pytest.mark.parametrize(
    "m,use_multimem",
    [(256, False), (512, False), (1024, False), (1025, True), (8193, True)],
)
def test_up_proj_inject_ar_selects_collective(monkeypatch, m, use_multimem, injected):
    comm = _comm(enabled=False, capacity=16384, deferred=False)
    comm.hidden_size = 16
    comm.mapping = Mapping(
        rank=0, world_size=8, attn_tp_size=8, moe_tp_size=8, moe_ep_size=1
    )
    comm.up_proj = SimpleNamespace(
        shard_slice=(4, 2), weight=torch.full((2, 3), 2, dtype=torch.bfloat16)
    )
    latent = torch.ones(m, 3, dtype=torch.bfloat16)
    shared = torch.ones(m, 16, dtype=torch.bfloat16)
    residual = torch.full_like(shared, 3)
    result = torch.full_like(shared, 21)
    monkeypatch.setattr(mod.K3MoeTailComm, "_multimem_group_name", "moe_tp8")

    def reduce(value, group):
        assert group == ("moe_tp8" if use_multimem else tuple(range(8)))
        assert torch.all(value[:, :4] == 1)
        assert torch.all(value[:, 4:6] == 10)
        assert torch.all(value[:, 6:] == 1)
        return result

    ordinary = Mock(side_effect=reduce)
    multimem = Mock(side_effect=reduce)
    monkeypatch.setattr(mod, "all_reduce", ordinary)
    monkeypatch.setattr(mod, "multimem_all_reduce_staged", multimem)
    if injected:
        # The shared branch adds the residual; the tail must not add it again.
        comm.inject_residual(shared, residual)
        assert torch.all(shared[:, 4:6] == 4)
        assert torch.all(shared[:, :4] == 1) and torch.all(shared[:, 6:] == 1)
    output = comm.up_proj_inject_ar(
        latent,
        shared,
        None if injected else residual,
        attention_mix=None,
        next_mix=None,
    )
    if use_multimem:
        ordinary.assert_not_called()
        multimem.assert_called_once()
        result.zero_()
    else:
        ordinary.assert_called_once()
        multimem.assert_not_called()
    torch.testing.assert_close(output, torch.full_like(output, 21), rtol=0, atol=0)


def _shared_output_comm():
    comm = _comm(enabled=False, capacity=16384, deferred=False)
    comm.hidden_size = 16
    comm.mapping = Mapping(
        rank=0, world_size=8, attn_tp_size=8, moe_tp_size=8, moe_ep_size=1
    )
    return comm


def test_shared_output_is_the_staging_view_past_1024_rows(monkeypatch):
    comm = _shared_output_comm()
    buffer = torch.empty(16384, 16, dtype=torch.bfloat16)
    monkeypatch.setattr(mod, "multimem_view", lambda rows, width, group: buffer[:rows])
    assert comm.acquire_shared_output(1024) is None
    view = comm.acquire_shared_output(1025)
    assert view.shape == (1025, 16) and view.data_ptr() == buffer.data_ptr()
    with pytest.raises(ValueError, match="exceeds the prepared MoE workspace"):
        comm.acquire_shared_output(16385)


def test_shared_output_requires_prepared_staging(monkeypatch):
    comm = _shared_output_comm()
    monkeypatch.setattr(mod, "multimem_view", lambda rows, width, group: None)
    with pytest.raises(RuntimeError, match="not prepared"):
        comm.acquire_shared_output(1025)


def test_one_rank_tail_keeps_the_residual_in_add3():
    comm = _comm(enabled=False, capacity=16384, deferred=False)
    comm.mapping = SimpleNamespace(moe=SimpleNamespace(tp_ep_size=1))
    comm.up_proj = SimpleNamespace(forward_add3=Mock())
    latent = torch.ones(64, 3, dtype=torch.bfloat16)
    shared = torch.ones(64, 16, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="add3"):
        comm.inject_residual(shared, torch.ones_like(shared))
    with pytest.raises(ValueError, match="add3"):
        comm.up_proj_inject_ar(latent, shared, None, attention_mix=None, next_mix=None)
    comm.up_proj.forward_add3.assert_not_called()
    assert torch.all(shared == 1)


def test_row_sharded_residual_injects_the_row_junction_columns(monkeypatch):
    comm = _shared_output_comm()
    comm.up_proj = SimpleNamespace(shard_slice=(4, 2))
    columns = torch.arange(64, dtype=torch.bfloat16).reshape(32, 2)
    monkeypatch.setattr(
        mod.K3AttnComm, "row_junction", SimpleNamespace(rank=2, columns=columns)
    )
    assert comm.row_columns_ready(20)
    shared = torch.ones(20, 16, dtype=torch.bfloat16)
    comm.inject_row_residual(shared)
    torch.testing.assert_close(shared[:, 4:6], columns[:20] + 1, rtol=0, atol=0)
    assert torch.all(shared[:, :4] == 1) and torch.all(shared[:, 6:] == 1)
    # The junction scatters the block whose index is its rank.
    monkeypatch.setattr(
        mod.K3AttnComm, "row_junction", SimpleNamespace(rank=3, columns=columns)
    )
    with pytest.raises(ValueError, match="other columns"):
        comm.inject_row_residual(shared)
    monkeypatch.setattr(mod.K3AttnComm, "row_junction", None)
    assert not comm.row_columns_ready(20)


def test_owned_rows_inject_the_decode_junction_columns(monkeypatch):
    comm = _shared_output_comm()
    comm.up_proj = SimpleNamespace(shard_slice=(4, 2))
    columns = torch.arange(2048, dtype=torch.bfloat16).reshape(1024, 2)
    monkeypatch.setattr(mod.K3AttnComm, "row_junction", None)
    monkeypatch.setattr(
        mod.K3AttnComm,
        "attnres_junction",
        SimpleNamespace(rank=2, ranks=8, columns=columns, max_rows=1024),
    )
    # Below the owned-row widths no junction left columns.
    assert not comm.row_columns_ready(511)
    assert comm.row_columns_ready(512)
    shared = torch.ones(512, 16, dtype=torch.bfloat16)
    comm.inject_row_residual(shared)
    torch.testing.assert_close(shared[:, 4:6], columns[:512] + 1, rtol=0, atol=0)
    assert torch.all(shared[:, :4] == 1) and torch.all(shared[:, 6:] == 1)


def test_a_four_rank_owned_junction_leaves_no_columns_to_inject(monkeypatch):
    """Under attention DP the tail adds its own rows: no column blocks wait for the shared branch."""
    comm = _shared_output_comm()
    comm.mapping = Mapping(
        rank=0, world_size=8, attn_tp_size=4, attn_dp_size=2, moe_ep_size=8
    )
    monkeypatch.setattr(mod.K3AttnComm, "row_junction", None)
    monkeypatch.setattr(
        mod.K3AttnComm,
        "attnres_junction",
        SimpleNamespace(rank=1, ranks=4, columns=None, max_rows=1024),
    )
    # At the owned-row widths of four ranks, the junction keeps rows but scatters no columns.
    assert mod.K3AttnComm.owns_rows(512)
    assert not comm.row_columns_ready(512)


@pytest.mark.parametrize("m", [512, 2048])
@pytest.mark.parametrize("served", [False, True])
@pytest.mark.parametrize("block_write_idx", [-1, 3])
def test_up_proj_inject_ar_keeps_owned_rows_in_the_decode_junction(
    monkeypatch, served, block_write_idx, m
):
    comm = _shared_output_comm()
    comm.up_proj = SimpleNamespace(
        shard_slice=(4, 2), weight=torch.full((2, 3), 2, dtype=torch.bfloat16)
    )
    monkeypatch.setattr(
        mod.K3AttnComm, "attnres_junction", SimpleNamespace(ranks=8, max_rows=2048)
    )
    monkeypatch.setattr(mod.K3MoeTailComm, "_multimem_group_name", "moe_tp8")
    latent = torch.ones(m, 3, dtype=torch.bfloat16)
    shared = torch.ones(m, 16, dtype=torch.bfloat16)
    rows, hidden, reduced = torch.zeros(64, 16), torch.zeros(m, 16), torch.zeros(m, 16)
    blocks = torch.zeros(4, m, 16)
    weights = tuple(torch.full((16,), float(i)) for i in range(3))
    next_mix = SimpleNamespace(
        block_residual=blocks,
        num_valid_blocks=3,
        res_weight=weights[0],
        rms_weight=weights[1],
        out_norm_weight=weights[2],
        eps=1e-5,
        out_norm_eps=1e-5,
        block_write_idx=block_write_idx,
    )
    owned_mix = Mock(return_value=(rows, hidden) if served else None)
    all_reduce = Mock(return_value=reduced)
    multimem = Mock(return_value=reduced)
    monkeypatch.setattr(mod.K3AttnComm, "mix_owned_rows", owned_mix)
    monkeypatch.setattr(mod.K3AttnComm, "mix_rows", Mock(side_effect=AssertionError))
    monkeypatch.setattr(mod, "all_reduce", all_reduce)
    monkeypatch.setattr(mod, "multimem_all_reduce_staged", multimem)
    output = comm.up_proj_inject_ar(
        latent, shared, None, attention_mix=None, next_mix=next_mix
    )
    partial = owned_mix.call_args.args[0]
    assert partial.data_ptr() == shared.data_ptr() and torch.all(partial[:, 4:6] == 7)
    assert owned_mix.call_args.args[1:] == (mod._MOE_JUNCTION, None, blocks, 3, weights)
    assert owned_mix.call_args.kwargs == dict(
        eps=1e-5,
        out_norm_eps=1e-5,
        block_write_idx=block_write_idx,
        residual_is_sharded=False,
        scatter_columns=False,
    )
    if served:
        assert output == (rows, hidden, None)
        all_reduce.assert_not_called()
        multimem.assert_not_called()
    elif m > 1024:
        # The staged reduce's output is copied out of the reused staging buffer.
        all_reduce.assert_not_called()
        staged, group = multimem.call_args.args
        assert staged.data_ptr() == shared.data_ptr() and group == "moe_tp8"
        torch.testing.assert_close(output, reduced, rtol=0, atol=0)
        assert output.data_ptr() != reduced.data_ptr()
    else:
        assert output is reduced
        assert all_reduce.call_args.args[0].data_ptr() == shared.data_ptr()
        multimem.assert_not_called()


@pytest.mark.parametrize("served", [False, True])
@pytest.mark.parametrize("block_write_idx", [-1, 3])
def test_up_proj_inject_ar_applies_the_next_mix_as_a_row_junction(
    monkeypatch, served, block_write_idx
):
    comm = _shared_output_comm()
    comm.up_proj = SimpleNamespace(
        shard_slice=(4, 2), weight=torch.full((2, 3), 2, dtype=torch.bfloat16)
    )
    monkeypatch.setattr(mod.K3MoeTailComm, "_multimem_group_name", "moe_tp8")
    m = 2047
    latent = torch.ones(m, 3, dtype=torch.bfloat16)
    shared = torch.ones(m, 16, dtype=torch.bfloat16)
    rows, hidden, reduced = torch.zeros(256, 16), torch.zeros(m, 16), torch.zeros(m, 16)
    blocks = torch.zeros(4, m, 16)
    weights = tuple(torch.full((16,), float(i)) for i in range(3))
    next_mix = SimpleNamespace(
        block_residual=blocks,
        num_valid_blocks=3,
        res_weight=weights[0],
        rms_weight=weights[1],
        out_norm_weight=weights[2],
        eps=1e-5,
        out_norm_eps=1e-5,
        block_write_idx=block_write_idx,
    )
    mix_rows = Mock(return_value=(rows, hidden) if served else None)
    multimem = Mock(return_value=reduced)
    monkeypatch.setattr(mod.K3AttnComm, "mix_rows", mix_rows)
    monkeypatch.setattr(mod, "multimem_all_reduce_staged", multimem)
    output = comm.up_proj_inject_ar(
        latent, shared, None, attention_mix=None, next_mix=next_mix
    )
    partial = mix_rows.call_args.args[0]
    assert partial.data_ptr() == shared.data_ptr() and torch.all(partial[:, 4:6] == 7)
    assert mix_rows.call_args.args[1:] == (None, blocks, 3, weights)
    assert mix_rows.call_args.kwargs == dict(
        eps=1e-5,
        out_norm_eps=1e-5,
        block_write_idx=block_write_idx,
        residual_is_sharded=False,
        scatter_columns=False,
        window_round=None,
    )
    if served:
        assert output == (rows, hidden, None)
        multimem.assert_not_called()
    else:
        multimem.assert_called_once()
        torch.testing.assert_close(output, reduced, rtol=0, atol=0)
        assert output.data_ptr() != reduced.data_ptr()


@pytest.mark.parametrize("block_write_idx", [-1, 3])
def test_up_proj_inject_ar_mixes_the_next_input_in_the_decode_junction(
    monkeypatch, block_write_idx
):
    from tokenspeed_kernel.thirdparty.cuda.attn_res import AttnResJunction

    from tokenspeed.runtime.models.kimi_k3 import (
        _AttentionBankPremix,
        _AttnResMixSpec,
    )

    m = 128
    hidden = torch.zeros(m, 16, dtype=torch.bfloat16)

    class OneRankJunction(AttnResJunction):
        def __init__(self):
            self.hidden_size, self.min_rows, self.max_rows = 16, 74, 512

        def __call__(self, partial, parity, residual, has_prefix, *mix):
            # One rank's all-reduce is its own partial.
            if has_prefix:
                residual.add_(partial)
            else:
                residual.copy_(partial)
            return hidden

    junction = OneRankJunction()
    monkeypatch.setattr(mod.K3AttnComm, "attnres_junction", junction)
    monkeypatch.setattr(mod, "all_reduce", Mock(side_effect=AssertionError("BT")))
    comm = _shared_output_comm()
    comm.up_proj = SimpleNamespace(
        shard_slice=(4, 2), weight=torch.full((2, 3), 2, dtype=torch.bfloat16)
    )
    latent = torch.ones(m, 3, dtype=torch.bfloat16)
    shared = torch.ones(m, 16, dtype=torch.bfloat16)
    blocks = torch.zeros(4, m, 16, dtype=torch.bfloat16)
    weights = tuple(torch.full((16,), float(i)) for i in range(3))
    bank = _AttentionBankPremix(
        _AttnResMixSpec(
            block_residual=blocks,
            res_weight=weights[0],
            rms_weight=weights[1],
            eps=1e-5,
            out_norm_weight=weights[2],
            out_norm_eps=1e-5,
            num_valid_blocks=3,
            block_write_idx=block_write_idx,
            next_weight=None,
            gather_next_projection=False,
        )
    )
    output = comm.up_proj_inject_ar(
        latent, shared, None, attention_mix=bank, next_mix=None
    )
    assert bank.out is hidden
    expected = torch.ones(m, 16, dtype=torch.bfloat16)
    expected[:, 4:6] = 7
    assert torch.equal(output, expected)
    # A block-write layer's snapshot is the junction's residual, not a copy of it.
    assert (output.data_ptr() == blocks[3].data_ptr()) == (block_write_idx == 3)
    assert torch.equal(blocks[3], expected) == (block_write_idx == 3)


def test_up_proj_inject_ar_leaves_an_attention_only_junction_to_the_attention(
    monkeypatch,
):
    """A MoE off the attention group, as under attention DP, all-reduces over its own group."""
    from tokenspeed.runtime.models.kimi_k3 import (
        _AttentionBankPremix,
        _AttnResMixSpec,
    )

    m = 128
    monkeypatch.setattr(
        mod.K3AttnComm,
        "attnres_junction",
        SimpleNamespace(min_rows=74, max_rows=512, hidden_size=16),
    )
    reduced = torch.full((m, 16), 3, dtype=torch.bfloat16)
    reduce = Mock(return_value=reduced)
    monkeypatch.setattr(mod, "all_reduce", reduce)
    comm = _shared_output_comm()
    comm.mapping = Mapping(
        rank=0, world_size=8, attn_tp_size=4, attn_dp_size=2, moe_ep_size=8
    )
    comm.up_proj = SimpleNamespace(
        shard_slice=(4, 2), weight=torch.full((2, 3), 2, dtype=torch.bfloat16)
    )
    weights = tuple(torch.full((16,), float(i)) for i in range(3))
    bank = _AttentionBankPremix(
        _AttnResMixSpec(
            block_residual=torch.zeros(4, m, 16, dtype=torch.bfloat16),
            res_weight=weights[0],
            rms_weight=weights[1],
            eps=1e-5,
            out_norm_weight=weights[2],
            out_norm_eps=1e-5,
            num_valid_blocks=3,
            block_write_idx=-1,
            next_weight=None,
            gather_next_projection=False,
        )
    )
    output = comm.up_proj_inject_ar(
        torch.ones(m, 3, dtype=torch.bfloat16),
        torch.ones(m, 16, dtype=torch.bfloat16),
        None,
        attention_mix=bank,
        next_mix=None,
    )
    assert output is reduced and bank.out is None
    assert reduce.call_args.args[1] == comm.mapping.moe.tp_ep_group
