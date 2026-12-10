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

from dataclasses import dataclass
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.cache_pool_test_utils import make_mha_memory_plan, make_pool

import pytest
import torch
import torch.nn.functional as F
from transformers import PretrainedConfig

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.drafter._dflash_fused_kv import forget_kv_buffer_ptrs
from tokenspeed.runtime.execution.drafter.dflash import DFlash, _gqa_fused_kv_rows
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.layers.attention.kv_cache.mha import MHATokenToKVPool
from tokenspeed.runtime.models.dflash import DFlashDraftModel

register_cuda_ci(est_time=5, suite="runtime-1gpu")

HIDDEN_SIZE = 16
KV_SIZE = 8


def _draft_model(*, bias: bool, num_layers: int) -> DFlashDraftModel:
    config = PretrainedConfig(
        hidden_size=HIDDEN_SIZE,
        num_hidden_layers=num_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=KV_SIZE,
        intermediate_size=2 * HIDDEN_SIZE,
        max_position_embeddings=16,
        attention_bias=bias,
        dflash_config={"target_layer_ids": [0], "block_size": 8},
    )
    with torch.device("cpu"):
        return DFlashDraftModel(config, Mapping(rank=0, world_size=1, attn_tp_size=1))


@pytest.mark.parametrize("bias", [False, True])
@torch.no_grad()
def test_kv_projection_uses_nd_rows_when_qkv_weight_changes_layout(bias: bool) -> None:
    attn = _draft_model(bias=bias, num_layers=1).layers[0].self_attn
    weight = attn.qkv_proj.weight
    dense_weight = torch.arange(weight.numel(), dtype=weight.dtype).reshape_as(weight)
    weight.copy_(dense_weight)
    dense_bias = attn.qkv_proj.bias
    if dense_bias is not None:
        dense_bias.copy_(torch.arange(dense_bias.numel(), dtype=dense_bias.dtype))

    hidden = torch.eye(HIDDEN_SIZE, dtype=weight.dtype)[:3]
    nd_kv_rows = dense_weight[HIDDEN_SIZE:]
    expected_k, expected_v = F.linear(hidden, dense_weight, dense_bias)[
        :, HIDDEN_SIZE:
    ].split(KV_SIZE, dim=-1)

    torch.testing.assert_close(attn.kv_proj_weight(), nd_kv_rows, rtol=0, atol=0)
    k, v = attn.kv_proj_only(hidden)
    torch.testing.assert_close(k, expected_k, rtol=0, atol=0)
    torch.testing.assert_close(v, expected_v, rtol=0, atol=0)

    attn._nd_kv_weight = nd_kv_rows.clone()
    # A transformed QKV tensor retains its shape but its logical KV rows cannot
    # be read from the same offsets.
    attn.qkv_proj.weight = torch.nn.Parameter(
        dense_weight.flip((0,)), requires_grad=False
    )

    torch.testing.assert_close(attn.kv_proj_weight(), nd_kv_rows, rtol=0, atol=0)
    k, v = attn.kv_proj_only(hidden)
    torch.testing.assert_close(k, expected_k, rtol=0, atol=0)
    torch.testing.assert_close(v, expected_v, rtol=0, atol=0)


def test_prepare_fused_kv_weight_makes_nd_rows_contiguous() -> None:
    rows = torch.arange(24, dtype=torch.float32).reshape(4, 6).t()
    drafter = DFlash.__new__(DFlash)

    prepared = drafter._prepare_fused_kv_weight(rows)

    assert prepared.is_contiguous()
    torch.testing.assert_close(prepared, rows, rtol=0, atol=0)


@dataclass
class _DraftRunner:
    model: DFlashDraftModel

    @property
    def mapping(self) -> Mapping:
        return self.model.mapping


class _ReorderedWeightDFlash(DFlash):
    def _prepare_fused_kv_weight(self, weight: torch.Tensor) -> torch.Tensor:
        return super()._prepare_fused_kv_weight(weight.flip((1,)))


@pytest.mark.parametrize("drafter_cls", [DFlash, _ReorderedWeightDFlash])
@torch.no_grad()
def test_init_and_restack_use_nd_rows_and_update_fused_weights_in_place(
    drafter_cls: type[DFlash],
) -> None:
    model = _draft_model(bias=False, num_layers=2)
    nd_rows = []
    expected_norms = []
    for layer_index, layer in enumerate(model.layers):
        attn = layer.self_attn
        qkv_weight = attn.qkv_proj.weight
        dense_weight = (
            torch.arange(qkv_weight.numel(), dtype=qkv_weight.dtype).reshape_as(
                qkv_weight
            )
            + layer_index * qkv_weight.numel()
        )
        attn._nd_kv_weight = dense_weight[HIDDEN_SIZE:].clone()
        attn.qkv_proj.weight = torch.nn.Parameter(
            dense_weight.flip((0,)), requires_grad=False
        )
        attn.k_norm.weight.fill_(layer_index + 1)
        nd_rows.append(dense_weight[HIDDEN_SIZE:])
        expected_norms.append(torch.full_like(attn.k_norm.weight, layer_index + 1))

    expected_rows = torch.cat(nd_rows)
    expected_norm = torch.stack(expected_norms)
    fused_rows, norm_rows = _gqa_fused_kv_rows(model.layers)
    torch.testing.assert_close(torch.cat(fused_rows), expected_rows, rtol=0, atol=0)
    torch.testing.assert_close(torch.stack(norm_rows), expected_norm, rtol=0, atol=0)

    layer_count = len(model.layers)
    plan = make_mha_memory_plan(
        size=32,
        prefix_granularity=8,
        layer_num=layer_count,
        kv_heads=1,
        head_dim=KV_SIZE,
        dtype=torch.float32,
    )
    _, pool = make_pool(
        MHATokenToKVPool,
        plan,
        device="cpu",
        dtype=torch.float32,
        head_num=1,
        head_dim=KV_SIZE,
        layer_num=layer_count,
        rank=0,
    )
    drafter = drafter_cls.__new__(drafter_cls)
    drafter.draft_model_runner = _DraftRunner(model)
    drafter.token_to_kv_pool = pool
    drafter.device = torch.device("cpu")
    drafter.spec_num_tokens = 8
    drafter.input_buffers = InputBuffers(
        max_bs=1, max_num_tokens=8, state_write_padding_pool_index=0, device="cpu"
    )
    if drafter_cls is _ReorderedWeightDFlash:
        expected_rows = expected_rows.flip((1,))

    forget_kv_buffer_ptrs()
    try:
        drafter._init_fused_kv_helper()

        assert drafter._fused_kv_enabled
        fused_weight = drafter._fused_kv_flat_weight
        fused_norm = drafter._fused_kv_k_norm_weight
        torch.testing.assert_close(fused_weight, expected_rows, rtol=0, atol=0)
        torch.testing.assert_close(fused_norm, expected_norm, rtol=0, atol=0)

        for layer in model.layers:
            layer.self_attn._nd_kv_weight.neg_()
            layer.self_attn.k_norm.weight.add_(2)
        drafter._restack_fused_kv_weights()

        assert drafter._fused_kv_flat_weight is fused_weight
        assert drafter._fused_kv_k_norm_weight is fused_norm
        torch.testing.assert_close(fused_weight, -expected_rows, rtol=0, atol=0)
        torch.testing.assert_close(fused_norm, expected_norm + 2, rtol=0, atol=0)
    finally:
        forget_kv_buffer_ptrs()
