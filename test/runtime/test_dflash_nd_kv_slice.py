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
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.drafter._dflash_fused_kv import forget_kv_buffer_ptrs
from tokenspeed.runtime.execution.drafter.dflash import DFlash, _gqa_fused_kv_rows
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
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


@torch.no_grad()
def test_minimax_dspark_attention_inherits_kv_proj_weight_without_init() -> None:
    from types import SimpleNamespace

    from tokenspeed.runtime.models.minimax_m3_dspark import MiniMaxM3DSparkAttention

    attn = MiniMaxM3DSparkAttention.__new__(MiniMaxM3DSparkAttention)
    torch.nn.Module.__init__(attn)
    attn.q_size = HIDDEN_SIZE
    attn.kv_size = KV_SIZE
    dense_weight = torch.arange(
        (HIDDEN_SIZE + 2 * KV_SIZE) * HIDDEN_SIZE, dtype=torch.float32
    ).reshape(HIDDEN_SIZE + 2 * KV_SIZE, HIDDEN_SIZE)
    attn.qkv_proj = SimpleNamespace(weight=dense_weight)
    attn.k_norm = SimpleNamespace(weight=torch.ones(KV_SIZE))

    expected_kv = dense_weight[HIDDEN_SIZE : HIDDEN_SIZE + 2 * KV_SIZE]
    torch.testing.assert_close(attn.kv_proj_weight(), expected_kv, rtol=0, atol=0)
    kv_rows, _ = _gqa_fused_kv_rows([SimpleNamespace(self_attn=attn)])
    torch.testing.assert_close(kv_rows[0], expected_kv, rtol=0, atol=0)


@torch.no_grad()
def test_borrow_residual_buffer_matches_default_zeroed_residual_across_rounds() -> None:
    model = _draft_model(bias=False, num_layers=1)
    embeds = torch.randn(4, HIDDEN_SIZE, dtype=torch.float32)

    borrowed = model.borrow_residual_buffer(embeds)
    assert borrowed.shape == embeds.shape
    assert borrowed.dtype == embeds.dtype
    assert borrowed.device == embeds.device
    borrowed.fill_(7.0)

    # Re-borrowing a smaller slice reuses the same underlying storage.
    smaller = model.borrow_residual_buffer(embeds[:2])
    assert smaller.data_ptr() == borrowed.data_ptr()
    assert smaller.shape == (2, HIDDEN_SIZE)

    # Default _zeroed_residual reuses the same storage and clears stale values.
    zeroed = model._zeroed_residual(embeds[:2])
    assert zeroed.data_ptr() == borrowed.data_ptr()
    assert torch.equal(zeroed, torch.zeros_like(embeds[:2]))
    zeroed.fill_(3.0)
    zeroed_round2 = model._zeroed_residual(embeds)
    assert zeroed_round2.data_ptr() == borrowed.data_ptr()
    assert torch.equal(zeroed_round2, torch.zeros_like(embeds))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU RMSNorm")
def test_external_residual_uses_draft_precision_with_fp32_embeddings() -> None:
    model = _draft_model(bias=False, num_layers=0).to(
        device="cuda", dtype=torch.bfloat16
    )
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=0,
        input_num_tokens=2,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 1, 2),
    )
    ids = torch.arange(2, device="cuda")
    embeds = torch.full((2, HIDDEN_SIZE), 1.001, dtype=torch.float32, device="cuda")
    # Only the BF16-rounded embedding cancels the supplied residual exactly.
    residual = torch.full_like(embeds, -1, dtype=torch.bfloat16)
    out = model(ctx, ids, ids, input_embeds=embeds, residual=residual)
    torch.testing.assert_close(out.hidden_states, torch.zeros_like(residual))

    with pytest.raises(ValueError, match="external residual"):
        model(ctx, ids, ids, input_embeds=embeds, residual=torch.zeros_like(embeds))


def test_npu_init_fused_kv_helper_rejects_unsupported_before_stacking(
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    from tokenspeed.runtime.execution.drafter import dflash as dflash_mod

    model = _draft_model(bias=False, num_layers=2)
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
    drafter = DFlash.__new__(DFlash)
    drafter.draft_model_runner = _DraftRunner(model)
    drafter.token_to_kv_pool = pool
    # Simulate an NPU device tag so the NPU scatter eligibility check runs.
    drafter.device = SimpleNamespace(type="npu")
    drafter.spec_num_tokens = 8
    drafter.input_buffers = InputBuffers(
        max_bs=1, max_num_tokens=8, state_write_padding_pool_index=0, device="cpu"
    )
    monkeypatch.setattr(
        dflash_mod._npu_dflash_ops,
        "supports_dflash_kv_scatter_npu",
        lambda **_kw: False,
    )

    drafter._init_fused_kv_helper()

    assert not drafter._fused_kv_enabled
    assert getattr(drafter, "_fused_kv_flat_weight", None) is None
    assert getattr(drafter, "_fused_kv_k_norm_weight", None) is None
    assert getattr(drafter, "_fused_kv_eps", None) is None


def test_first_layer_embeds_stateless_on_bare_instance() -> None:
    from types import SimpleNamespace

    drafter = DFlash.__new__(DFlash)
    drafter._first_layer_input = "full"
    drafter.embed_tokens = lambda ids, reduce_results=True: ids.float().unsqueeze(-1)
    drafter.model = SimpleNamespace(
        mapping=SimpleNamespace(dense=SimpleNamespace(tp_rank=0))
    )
    out = drafter._first_layer_embeds(torch.tensor([1, 2, 3], dtype=torch.int64))
    assert torch.equal(out, torch.tensor([[1.0], [2.0], [3.0]]))


def test_prepare_first_layer_inputs_fills_mask_and_returns_none_residual() -> None:
    drafter = DFlash.__new__(DFlash)
    drafter.draft_query_width = 4
    drafter.mask_embedding_partial = torch.tensor([10.0, 20.0, 30.0])
    drafter._first_layer_embeds = lambda ids: torch.stack(
        [ids.float(), ids.float() + 1.0, ids.float() + 2.0], dim=-1
    )

    block_ids = torch.tensor([[1, 9, 9, 9], [5, 9, 9, 9]], dtype=torch.int32)
    embeds, residual = drafter._prepare_first_layer_inputs(block_ids)

    assert residual is None
    view = embeds.view(2, 4, 3)
    torch.testing.assert_close(
        view[:, 0], torch.tensor([[1.0, 2.0, 3.0], [5.0, 6.0, 7.0]]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        view[:, 1:],
        drafter.mask_embedding_partial.view(1, 1, 3).expand(2, 3, 3),
        rtol=0,
        atol=0,
    )
