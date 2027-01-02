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

import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.models.glm_loop_fixtures import (  # noqa: F401 (fixtures)
    CpuComm,
    draft,
    target,
)
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.ops.attention import attn_merge_state
from tokenspeed_kernel.ops.attention.dsa import (
    dsa_decode,
)
from tokenspeed_kernel.ops.attention.prologue import LatentKVCache
from tokenspeed_kernel.ops.metadata import causal_window_slots
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers import rotary_embedding
from tokenspeed.runtime.layers.attention.backends.paged.router import PagedGroupView
from tokenspeed.runtime.layers.deferred_moe_combine import DeferredMoECombine
from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
from tokenspeed.runtime.models import glm_loop
from tokenspeed.runtime.models.glm5 import (
    GlmDsaDecodeTopK,
)
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.server_args import (
    draft_takes_decode_monokernel,
)
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

register_cuda_ci(
    est_time=30,
    suite="runtime-1gpu",
    exclusive_gpu="runs persistent decode launches, which need every compute unit",
)


def test_monokernel_switch(target, caplog):
    arch = ["GlmLoopForConditionalGeneration"]
    nextn = ["GlmLoopForConditionalGenerationNextN"]
    assert draft_takes_decode_monokernel(True, arch, nextn)
    assert not draft_takes_decode_monokernel(False, arch, nextn)
    assert not draft_takes_decode_monokernel(True, ["GlmMoeDsaForCausalLM"], nextn)
    with caplog.at_level("INFO"):
        target.post_quant_warmup()
    assert (
        caplog.messages.count(
            "GLM Loop decode monokernel: packed the MoE FFN launch for 2 layers"
        )
        == 1
    )

    assert (
        "GLM Loop decode monokernel: packed attention fronts for 1 S and 2 Ib layers"
        in caplog.messages
    )

    target.config.decode_monokernel = False
    with torch.device("meta"), set_default_torch_dtype(torch.bfloat16):
        regular = glm_loop.GlmLoopModel(
            target.config, target.mapping, target.quant_config
        )
    assert type(regular.layers[1]) is glm_loop.GlmLoopDecoderLayer


def test_monokernel_pack_errors(target):
    first, second = target.model.layers[1:]
    first.mlp.gate.float32_logits = False
    first.mlp.router_topk_fused = True
    first.mlp.topk.simulate_routing = True
    cfg = first.mlp.topk.topk_config
    cfg.top_k = 7
    second.mlp.topk.topk_config.num_expert_group = 2
    cfg.renormalize = False
    cfg.routed_scaling_factor = 1
    plan = first.mlp.experts.plan
    plan["block_scaled_routes"] = replace(plan["block_scaled_routes"], w13_tiled=False)
    second.mlp.experts.plan.pop("block_scaled_routes")
    second.mlp.shared_experts = None
    second.mlp.experts.ep_size = 2
    with pytest.raises(ValueError) as exc:
        target.post_quant_warmup()
    message = str(exc.value)
    assert "2 GLM Loop MoE layers have no monokernel" in message
    assert "sigmoid-bias top-8: layers 1, 2" in message
    for reason in (
        "FP32 router logits",
        "router_topk_fused=False",
        "does not simulate MoE routing",
        "renormalize=True",
        "routed_scaling_factor=2.5",
        "tiled gate/up weights",
    ):
        assert f"{reason}: layer 1" in message
    for reason in (
        "gluon_block_scaled_moe_routes_gfx950",
        "a separate shared expert",
        "TP8 and EP1",
    ):
        assert f"{reason}: layer 2" in message


def test_monokernel_front_pack_errors(target):
    first, shared, last = (layer.self_attn for layer in target.model.layers)
    first.indexer.set_wk_weights_proj_loaded(False)
    shared.w_kc = None
    shared.w_vc = shared.w_vc.contiguous()
    shared.q_b_proj.weight_scale_inv = None
    last.indexer.k_norm.weight.data = last.indexer.k_norm.weight.bfloat16()
    last.indexer.wq_b.weight.data = last.indexer.wq_b.weight.T
    with pytest.raises(ValueError) as exc:
        target.post_quant_warmup()
    message = str(exc.value)
    assert "3 GLM Loop attention layers have no monokernel" in message
    assert "loaded merged WK and head weights: layer 0" in message
    assert "K-major BF16 w_vc (8, 512, 256): layer 1" in message
    for name, layer in (
        ("w_kc", 1),
        ("q_b_scale", 1),
        ("index_norm_weight", 2),
        ("index_q_weight", 2),
    ):
        assert f"invalid {name}," in message
        assert f": layer {layer}" in message.split(f"invalid {name},")[1].split(";")[0]


def test_monokernel_front_layout(target, monkeypatch):
    monkeypatch.setitem(global_server_args_dict, "dsa_index_k_format", "bf16")
    target.model.layers[1].self_attn.q_a_layernorm.variance_epsilon = 1e-6
    with pytest.raises(ValueError) as exc:
        target.post_quant_warmup()
    assert "fp8_scaled index cache: layers 0, 2" in str(exc.value)
    assert "RMSNorm epsilon 1e-5: layer 1" in str(exc.value)


def test_monokernel_platform(target, monkeypatch):
    from tokenspeed.runtime.models import glm_loop_monokernel as mk

    monkeypatch.setattr(mk, "glm_loop_monokernel_served", lambda rows: False)
    with pytest.raises(
        ValueError, match="no monokernel for this platform: layers 1, 2"
    ):
        target.post_quant_warmup()


@pytest.mark.parametrize("fault", ["shape", "dtype", "stride"])
def test_monokernel_pack_shards(target, fault):
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import moe_ffn

    layer = target.model.layers[1]
    shared = layer.mlp.shared_experts
    bank = layer.mlp.experts
    gate = layer.mlp.gate
    for weight in (
        gate.weight,
        gate.e_score_correction_bias,
        bank.w13_weight,
        bank.w13_weight_scale_inv,
        bank.w2_weight,
        bank.w2_weight_scale_inv,
        shared.gate_up_proj.weight,
        shared.gate_up_proj.weight_scale_inv,
        shared.down_proj.weight,
        shared.down_proj.weight_scale_inv,
    ):
        if fault == "shape":
            weight.data = weight.flatten()[:-1]
        elif fault == "dtype":
            weight.data = (
                weight.float() if weight.dtype != torch.float32 else weight.bfloat16()
            )
        else:
            weight.data = weight.new_empty(1).expand_as(weight)
    with pytest.raises(ValueError) as exc:
        target.post_quant_warmup()
    for name in moe_ffn.INPUT_KEYS[1:]:
        assert f"contiguous {name} " in str(exc.value)


@pytest.mark.parametrize(
    "mode, rows, launched",
    [
        *((ForwardMode.DECODE, rows, True) for rows in range(1, 17)),
        (ForwardMode.DECODE, 17, False),
        (ForwardMode.DECODE, 0, False),
        (ForwardMode.EXTEND, 4, False),
        (ForwardMode.MIXED, 4, False),
        (ForwardMode.IDLE, 0, False),
    ],
)
def test_monokernel_visits(target, monkeypatch, mode, rows, launched):
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import (
        attn_layer,
        moe_ffn,
        repeat_attn,
    )

    from tokenspeed.runtime.layers.attention.backends.base import SparseTopKShare

    positions = torch.arange(rows).repeat(3, 1)
    slots = torch.arange(rows) + 64
    # Layers 0 to 2, then the two repeat visits of layer 1.
    kv = [torch.empty(128, 1, 576, dtype=torch.bfloat16) for _ in range(5)]
    order = [0, 1, 3, 4, 2]
    index = {
        0: torch.empty(128, 132, dtype=torch.uint8),
        2: torch.empty(2, 65, 132, dtype=torch.uint8)[:, :64],
    }

    class Pool:
        index_k_page_size = 64

        def get_key_buffer(self, layer_id):
            return kv[layer_id]

        def get_index_k_buffer(self, layer_id):
            return index[layer_id]

    class Backend:
        sparse_topk = SparseTopKShare()

        def write_locations(self, layer, mode):
            assert mode == ForwardMode.DECODE
            assert layer.layer_id == order[len(fronts)]
            return slots

    width = 4 if mode.is_decode() and rows % 4 == 0 else 1
    bs = rows // width
    extends = bs if mode.is_extend() else int(mode.is_mixed())
    ctx = ForwardContext(
        attn_backend=Backend(),
        token_to_kv_pool=Pool(),
        bs=bs,
        num_extends=extends,
        input_num_tokens=rows,
        forward_mode=mode,
        output_layout=ForwardOutputLayout(extends, extends, bs - extends, width),
    )
    target.post_quant_warmup()
    model = target.model
    window_rows = torch.empty(rows, 128), torch.empty(rows)

    def boundary(x, residual, weight, eps, *, entry, logits):
        """Without a norm; ``CpuComm`` layers start from a zero residual too."""
        blend = x + residual
        if entry is not None:
            blend = entry + logits.sigmoid() * (blend - entry)
        return blend, torch.zeros_like(blend), blend

    monkeypatch.setattr(glm_loop, "gated_blend_rmsnorm", boundary)
    monkeypatch.setattr(glm_loop, "_loop_window", lambda *args: window_rows)
    model.loop_gates = torch.nn.ModuleList(
        torch.nn.Linear(1, 1, bias=False) for _ in range(3)
    )
    for gate in model.loop_gates:
        gate.weight.data.zero_()
    for layer in model.layers:
        assert not layer.defers_moe_combine(rows, ctx)
        layer.comm_manager = CpuComm()
        monkeypatch.setattr(layer.mlp, "forward", lambda hidden, *args: hidden * 2)

        monkeypatch.setattr(
            layer.self_attn.o_proj, "forward", lambda x, scale=None: (x[:, :1], None)
        )

    fronts = []
    repeats = []
    regular = []
    regular_repeats = []

    def regular_front(attn, positions, hidden_states, *args):
        assert isinstance(positions, glm_loop.GlmLoopRopeRows)
        regular.append(attn.attn_mqa.layer_id)
        return hidden_states

    def repeat(
        attn, positions, hidden_states, ctx, comm, repeat, prefill, decode, window
    ):
        repeats.append(repeat)
        if launched:
            assert decode.topk_indices[0, 0] == 0
        layer = attn.loop_attn[repeat]
        query = attn.repeat_query(positions, hidden_states, ctx, comm, layer, slots)
        return query - 1

    def repeat_launch(query, history, window, weight, *, softmax_scale):
        assert launched and rows >= 3
        repeat = len(repeats)
        attn = model.layers[1].self_attn
        assert history[0].data_ptr() == kv[1].data_ptr()
        assert (history[1] == 0).all() and (history[2] == 1).all()
        assert window[0].data_ptr() == kv[3 + repeat].data_ptr()
        assert window[1] is window_rows[0] and window[2] is window_rows[1]
        assert weight.shape == (8, 256, 512) and weight.is_contiguous()
        assert weight.data_ptr() == attn.w_vc.data_ptr()
        assert softmax_scale == attn.loop_attn[repeat].scaling
        repeats.append(repeat)
        return None, query - 1, None

    def regular_repeat_query(attn, positions, hidden_states, ctx, comm, layer, slots):
        assert isinstance(positions, glm_loop.GlmLoopRopeRows)
        regular_repeats.append(layer.layer_id)
        return hidden_states + 1

    def front(plan, buffers, inputs, *, ticks, stuck):
        i = order[len(fronts)]
        attn = model.layers[i if i < 3 else 1].self_attn
        kind = "Ib" if i in (0, 2) else "S"
        assert plan == attn_layer.attn_front_plan(kind, rows, poll_timeout_shift=None)
        assert inputs.keys() == set(attn_layer.INPUT_KEYS[kind])
        assert inputs["positions"] is positions
        assert inputs["write_slots"] is slots
        assert inputs["kv_cache"].shape == (2, 64, 576)
        assert inputs["kv_cache"].data_ptr() == kv[i].data_ptr()
        assert inputs["w_kc"] is attn.w_kc
        assert inputs["q_norm_weight"] is attn.q_a_layernorm.weight
        assert inputs["kv_norm_weight"] is attn.kv_a_layernorm.weight
        rope = attn.attn_mqa.rotary_emb
        assert inputs["rope_axes"] is rope._axis_rows
        assert inputs["cos_sin_cache"] is rope.rope.cos_sin_cache
        projections = {"qkv_a": attn.fused_qkv_a_proj_with_mqa, "q_b": attn.q_b_proj}
        out = dict(query=inputs["hidden"] + 1, kv_cache=inputs["kv_cache"])
        if kind == "Ib":
            idx = attn.indexer
            projections["index_q"] = idx.wq_b
            assert inputs["index_wk"] is idx.wk_weights_proj.weight
            assert inputs["index_norm_weight"] is idx.k_norm.weight
            assert inputs["index_norm_bias"] is idx.k_norm.bias
            assert inputs["index_rope_axes"] is idx.rotary_emb._axis_rows
            assert inputs["index_cos_sin_cache"] is idx.rotary_emb.rope.cos_sin_cache
            assert inputs["index_write_slots"] is slots
            pages = inputs["index_cache"]
            assert pages.shape == (2, 8448)
            assert pages.data_ptr() == index[i].data_ptr()
            assert pages.stride(0) == (64 if i == 0 else 65) * 132
            out.update(
                index_query=buffers.index_query,
                index_head_weights=buffers.index_head_weights,
                index_cache=pages,
            )
        for name, proj in projections.items():
            assert inputs[f"{name}_weight"] is proj.weight
            assert inputs[f"{name}_scale"] is proj.weight_scale_inv
        fronts.append(buffers)
        return out

    def score(attn, result, ctx):
        i = attn.attn_mqa.layer_id
        assert result.query is fronts[-1].index_query
        assert result.weights is fronts[-1].index_head_weights
        assert result.key is None
        return GlmDsaDecodeTopK(torch.full((rows, 1), i), torch.ones(rows), row_start=0)

    def core(attn, query, ctx, output, *, topk_indices, topk_lens):
        i = attn.attn_mqa.layer_id
        assert (topk_indices == (2 if i == 2 else 0)).all()
        assert (topk_lens == 1).all()
        output[:, :1] = query - 1

    monkeypatch.setattr(glm_loop.GlmLoopAttention, "forward", regular_front)
    monkeypatch.setattr(glm_loop.GlmLoopAttention, "forward_repeat", repeat)
    monkeypatch.setattr(glm_loop.GlmLoopAttention, "repeat_query", regular_repeat_query)
    monkeypatch.setattr(
        glm_loop.GlmLoopAttention, "_compute_decode_topk_indices", score
    )
    monkeypatch.setattr(glm_loop.GlmLoopAttention, "forward_absorb_attn_v_proj", core)
    monkeypatch.setattr(attn_layer, "launch_gluon_glm_loop_attn_front_gfx950", front)
    monkeypatch.setattr(
        repeat_attn, "launch_gluon_glm_loop_repeat_attn_gfx950", repeat_launch
    )
    visits = []
    workspaces = set()

    def launch(
        plan, buffers, inputs, *, routed_scaling_factor, renormalize, ticks, stuck
    ):
        assert inputs.keys() == set(moe_ffn.INPUT_KEYS)
        assert renormalize and routed_scaling_factor == 2.5
        visits.append(inputs["router_weight"])
        workspaces.add(id(buffers))
        assert plan.rows == rows
        assert buffers.outputs["partial"].shape == (rows, 6144)
        return {"partial": inputs["hidden"] * 3}

    monkeypatch.setattr(moe_ffn, "launch_gluon_glm_loop_moe_ffn_gfx950", launch)
    x = torch.ones(rows, 1)
    out, _ = model(None, positions, ctx, input_embeds=x)
    assert repeats == ([] if mode.is_idle() else [0, 1])
    assert regular == ([] if launched or mode.is_idle() else [0, 1, 2])
    assert regular_repeats == ([] if launched or mode.is_idle() else [3, 4])
    assert len(fronts) == (5 if launched else 0)
    assert len(visits) == (4 if launched else 0)
    if launched:
        assert fronts[0] is fronts[4]
        assert fronts[1] is fronts[2] is fronts[3]
        assert len(workspaces) == 1
        assert all(
            weight is model.layers[i].mlp.gate.weight
            for weight, i in zip(visits, (1, 1, 1, 2), strict=True)
        )

    def mlp(x):
        return (x + 1) * (3 if launched else 2) + 3

    expected = (x + 1) * 2 + 3
    for _ in range(3):
        expected = (expected + mlp(expected)) / 2
    torch.testing.assert_close(out, mlp(expected))


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 6, 8, 16])
def test_repeat_front_matches_regular_caches(target, monkeypatch, rows):
    """Decode past the loop window. Each repeat visit must write only its own
    cache, and both visits must read the same rows as on the regular path."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import repeat_attn

    from tokenspeed.runtime.layers.attention.backends.base import SparseTopKShare
    from tokenspeed.runtime.models import glm_loop_monokernel as mk

    device = torch.device("cuda", 0)
    # The fixture replaces streams to build the model. The kernels need real ones.
    monkeypatch.setattr(torch.cuda, "Stream", torch.cuda.streams.Stream)
    generator = torch.Generator(device).manual_seed(5)
    layer = target.model.layers[1]
    kwargs = layer.attention_kwargs("layers.1") | {"max_position_embeddings": 4096}
    # get_rope shares its tables, which the fixture built on the meta device.
    monkeypatch.setattr(rotary_embedding, "_ROPE_DICT", {})
    with torch.device(device), set_default_torch_dtype(torch.bfloat16):
        attn = layer.attention_cls(**kwargs)
        regular_attn = glm_loop.GlmLoopAttention(**kwargs)
        w_kc = torch.randn((8, 512, 192), generator=generator) / 16
    attn.w_kc = w_kc.transpose(1, 2)
    for param in attn.parameters():
        if param.dtype == torch.uint8:
            param.data.random_(118, 126, generator=generator)
        else:
            values = torch.randn(param.shape, device=device, generator=generator)
            param.data.copy_(values.to(param.dtype))
    w_vc = torch.randn(
        (8, 256, 512), device=device, dtype=torch.bfloat16, generator=generator
    )
    attn.w_vc = w_vc.transpose(1, 2)
    regular_attn.load_state_dict(attn.state_dict())
    # As startup reserves it, for every decode row a round can carry.
    for module in (attn, regular_attn):
        module.reserve_decode_topk_workspace(256, device)
    regular_attn.w_kc, regular_attn.w_vc = attn.w_kc, attn.w_vc
    for module in (attn, regular_attn):
        tensors = dict([*module.named_parameters(), *module.named_buffers()])
        assert [name for name, t in tensors.items() if not t.is_cuda] == []
        module.attn_mqa.bind_cache_group("history")
        for visit in module.loop_attn:
            visit.bind_cache_group("window")
    layer.self_attn = attn
    layer_ids = [attn.attn_mqa.layer_id, *(x.layer_id for x in attn.loop_attn)]
    assert len(set(layer_ids)) == 3

    prompt, window, steps = 2048, 128, 2 + 160 // rows
    tokens = rows * steps
    pages = 1 + math.ceil((prompt + tokens) / 64)
    # Each cache has its own page order, as the cache groups do.
    tables = {
        i: torch.randperm(pages, device=device, generator=generator) for i in layer_ids
    }
    initial = {
        i: torch.randn(
            (pages * 64, 1, 576),
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        for i in layer_ids
    }
    hidden = torch.randn(
        (2, steps, rows, 6144), device=device, dtype=torch.bfloat16, generator=generator
    )

    def slots_of(layer_id, positions):
        return tables[layer_id][positions // 64] * 64 + positions % 64

    def run(attn):
        kv = {i: cache.clone() for i, cache in initial.items()}

        class Pool:
            def get_key_buffer(self, layer_id):
                return kv[layer_id]

            def kv_write_target(self, layer_id, slots, write_mask):
                return LatentKVCache(
                    kv_cache=kv[layer_id],
                    sanitize=False,
                    slots=slots,
                    write_mask=write_mask,
                )

        class Backend:
            sparse_topk = SparseTopKShare()

            def cache_placement(self, layer):
                return None

            def write_locations(self, layer, mode):
                return slots_of(layer.layer_id, positions)

            def group_view(self, group_id, bs):
                return PagedGroupView(tables[layer_ids[0]][None], 64)

            def forward_sparse_decode(
                self, *, q, layer, bs, topk_indices, topk_lens, local_partial, **_
            ):
                state = dsa_decode(
                    q=q,
                    kv_cache=kv[layer.layer_id],
                    sparse_kv_cache=None,
                    topk_slots=topk_indices,
                    topk_lens=topk_lens,
                    max_seqlen_k=topk_indices.shape[-1],
                    qk_nope_head_dim=192,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    softmax_scale=layer.scaling,
                    page_size=64,
                    q_len_per_req=len(q) // bs,
                    return_lse=True,
                    slot_order=global_server_args_dict["dsa_slot_order"],
                )
                return attn_merge_state(*state, *local_partial)[0]

        ctx = ForwardContext(
            attn_backend=Backend(),
            token_to_kv_pool=Pool(),
            bs=rows,
            num_extends=0,
            input_num_tokens=rows,
            forward_mode=ForwardMode.DECODE,
            output_layout=ForwardOutputLayout(0, 0, rows, 1),
        )
        outputs = []
        for step in range(steps):
            positions = prompt + step * rows + torch.arange(rows, device=device)
            recent = positions[:, None] - torch.arange(prompt, device=device)
            lens = torch.full((rows,), prompt, dtype=torch.int32, device=device)
            first = slots_of(layer_ids[0], recent).int()
            for repeat, visit in enumerate(attn.loop_attn):
                own = causal_window_slots(
                    tables[visit.layer_id][None].int(),
                    positions + 1,
                    k=1,
                    row_requests=torch.zeros_like(positions, dtype=torch.int32),
                    page_size=64,
                    window=window,
                    width=512,
                )
                out = attn.forward_repeat(
                    positions.repeat(3, 1),
                    hidden[repeat, step],
                    ctx,
                    layer.comm_manager,
                    repeat,
                    None,
                    GlmDsaDecodeTopK(first, lens, row_start=0),
                    own,
                )
                outputs.append(out.clone())
        return kv, torch.stack(outputs)

    regular_kv, regular = run(regular_attn)
    attn.front_launches = mk._prepare_launches(device, {"S"})[1]
    attn.front_weights = mk._front_weights(layer, device)
    launches = []
    launch = repeat_attn.launch_gluon_glm_loop_repeat_attn_gfx950

    def counted(*args, **kwargs):
        launches.append(rows)
        return launch(*args, **kwargs)

    monkeypatch.setattr(
        repeat_attn, "launch_gluon_glm_loop_repeat_attn_gfx950", counted
    )
    kv, actual = run(attn)
    assert len(launches) == (2 * steps if rows >= 3 else 0)

    assert regular.isfinite().all() and regular.any()
    assert torch.equal(kv[layer_ids[0]], initial[layer_ids[0]])
    positions = prompt + torch.arange(tokens, device=device)
    for i in layer_ids[1:]:
        written = (kv[i] != initial[i]).any(-1).flatten().nonzero().flatten()
        assert torch.equal(written, slots_of(i, positions).sort().values)
    for i in layer_ids:
        assert torch.equal(kv[i].view(torch.int16), regular_kv[i].view(torch.int16)), i
    assert torch.equal(actual, regular)


def _combined(hidden):
    """The rows of an MLP output, whose routes the tests keep at zero."""
    return hidden.shared_outputs if isinstance(hidden, DeferredMoECombine) else hidden


class _Group32Comm:
    """Norms whose fused form also hands over quantized rows and combines the
    routes a MoE block left to it."""

    def __init__(self, fused: bool, keeps_rows: bool = True):
        self.fused = fused
        self.keeps_rows = keeps_rows

    def should_fuse(self, rows, *, ctx):
        return self.fused

    def input_reduce_norm(self, hidden, residual, *, ctx):
        hidden = _combined(hidden)
        return hidden + 1, hidden

    def post_attn_reduce_norm(self, hidden, residual, ctx):
        return hidden + 1, residual

    def post_attn_reduce_norm_group32_fp8(self, hidden, residual, ctx):
        hidden = hidden + 1
        fp8 = (hidden.clone(), hidden.new_ones(len(hidden), 1))
        return hidden, residual, fp8 if self.fused else None

    def pre_mlp_comm_keeps_rows(self, ctx):
        return self.keeps_rows

    def pre_mlp_comm(self, hidden, ctx):
        return hidden

    def post_mlp_fused(self, hidden, residual, ctx):
        return hidden, residual

    def final_norm(self, hidden, residual, ctx, norm):
        return hidden, residual

    def get_num_tokens(self, ctx):
        return 1, 1


def _decode_ctx():
    return SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        attn_backend=SimpleNamespace(
            sparse_topk=SimpleNamespace(prefill=None, decode=None)
        ),
        draft_narrowing=None,
    )


def _no_ffn_launches(monkeypatch):
    from tokenspeed.runtime.models import glm_loop_monokernel as mk

    monkeypatch.setattr(
        mk.GlmLoopMonokernelDecoderLayer, "ffn_serves", lambda *args: False
    )


def _stub_step(monkeypatch, model, layers, fused, *, cycles):
    """Leave of ``model``'s step and ``layers`` the loop, the layers and the
    MLPs. Returns two lists a step fills: the (rows, scales) each gate/up
    projection reads, and one entry for each monokernel FFN launch."""
    from tokenspeed.runtime.models import glm_loop_monokernel as mk

    reads, launches = [], []

    def gate_up(rows, block_scale=None, output_dtype=None):
        reads.append((rows, block_scale))
        return rows, None

    def experts(hidden_states, defer_topk_reduce=False, **_):
        if not defer_topk_reduce:
            return 0
        return hidden_states.new_zeros(len(hidden_states) * 8, 2)

    def attend(attn, positions=None, hidden_states=None, *_, **__):
        return hidden_states * 2

    layer_cls = mk.GlmLoopMonokernelDecoderLayer
    monkeypatch.setattr(
        layer_cls, "launch_ffn", lambda self, rows: launches.append(1) or rows
    )
    attn_cls = mk.GlmLoopMonokernelAttention
    monkeypatch.setattr(attn_cls, "forward", attend)
    monkeypatch.setattr(attn_cls, "forward_repeat", attend)
    monkeypatch.setattr(
        glm_loop.GlmLoopModel,
        "_cross_loop_boundary",
        lambda self, producer, consumer, hidden, *_: (_combined(hidden),) * 3,
    )
    monkeypatch.setattr(glm_loop, "_loop_window", lambda *args: None)
    model.loop_gates = torch.nn.ModuleList(
        torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16) for _ in range(cycles)
    )
    for layer in layers:
        layer.comm_manager = _Group32Comm(fused)
        mlp = layer.mlp
        if layer.is_moe_layer:
            monkeypatch.setattr(mlp, "route", lambda rows: (None, None))
            monkeypatch.setattr(mlp.experts, "forward", experts)
            mlp = mlp.shared_experts
        monkeypatch.setattr(mlp.gate_up_proj, "forward", gate_up)
        monkeypatch.setattr(
            mlp.down_proj, "forward_with_activation", lambda x, act: (x, None)
        )
    return reads, launches


@pytest.mark.skipif(not current_platform().is_cdna4, reason="selected on gfx950")
@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("monokernel", [True, False])
@torch.no_grad()
def test_gate_up_takes_the_norms_rows_on_every_visit(
    target, monkeypatch, monokernel, fused
):
    """A step of 1 to 32 requests, 4 rows each, through the real loop, layers
    and MLPs. Every visit's (shared expert's) gate/up projection reads the rows
    its norm quantized, unless a monokernel launch runs the MoE block or no
    fused norm ran."""
    target.post_quant_warmup()
    if not monokernel:
        _no_ffn_launches(monkeypatch)
    model = target.model
    reads, launches = _stub_step(monkeypatch, model, [*model.layers], fused, cycles=3)

    dense, moe = 1, 3 + 1  # the prelude; three passes of the core and the coda
    for requests in range(1, 33):
        rows = 4 * requests
        reads.clear()
        launches.clear()
        hidden = torch.randn(rows, 2, dtype=torch.bfloat16)
        model(None, torch.zeros(rows), _decode_ctx(), input_embeds=hidden)
        launched = moe if monokernel and rows <= 16 else 0
        assert len(launches) == launched
        assert len(reads) == dense + moe - launched
        assert all((scale is not None) == fused for _, scale in reads)


@pytest.mark.skipif(not current_platform().is_cdna4, reason="selected on gfx950")
@pytest.mark.parametrize("rows", [4, 64, 128])
@torch.no_grad()
def test_a_whole_step_leaves_no_gate_up_quantization(target, draft, monkeypatch, rows):
    """The checkpoint's layer counts without monokernel launches: 106 target
    visits, 103 of them MoE blocks that leave their combine to the next norm,
    and three draft steps. No gate/up projection quantizes its rows itself."""
    target.post_quant_warmup()
    _no_ffn_launches(monkeypatch)
    model, draft_layer = target.model, draft[1].model.decoder
    dense, core, coda = model.layers
    layers = [dense, core, coda, draft_layer]
    reads, launches = _stub_step(monkeypatch, model, layers, True, cycles=2)
    model.layers = torch.nn.ModuleList(
        [dense] * 3 + [core] * 23 + [core] * 28 + [coda] * 24
    )
    model.core_start, model.core_end = 26, 54

    ctx, deferred = _decode_ctx(), 0
    serve = type(core.mlp).forward_deferred_combine

    def forward_deferred_combine(*args, **kwargs):
        nonlocal deferred
        deferred += 1
        return serve(*args, **kwargs)

    monkeypatch.setattr(
        type(core.mlp), "forward_deferred_combine", forward_deferred_combine
    )
    hidden = torch.randn(rows, 2, dtype=torch.bfloat16)
    model(None, torch.zeros(rows), ctx, input_embeds=hidden)
    for _ in range(3):
        draft_layer.norm_and_mlp(hidden, hidden, ctx)
    assert not launches and deferred == 103 + 3
    assert len(reads) == 106 + 3
    assert sum(scales is None for _, scales in reads) == 0


@pytest.mark.skipif(not current_platform().is_cdna4, reason="selected on gfx950")
@pytest.mark.parametrize("rows", [0, 1, 16, 17, 64])
def test_layers_take_group32_rows_where_no_launch_quantizes(target, rows):
    target.post_quant_warmup()
    ctx = SimpleNamespace(forward_mode=ForwardMode.DECODE)
    for layer in target.model.layers:
        layer.comm_manager = _Group32Comm(True)
        regular = rows > 16 or (rows > 0 and not layer.is_moe_layer)
        assert layer.mlp_takes_group32_fp8_rows(rows, ctx) == regular
        # Gathered rows are not the ones that the norm quantized.
        layer.comm_manager = _Group32Comm(True, keeps_rows=False)
        assert not layer.mlp_takes_group32_fp8_rows(rows, ctx)


def _check_buffer_release():
    from tokenspeed.runtime.models import glm_loop_monokernel as mk

    global_server_args_dict["enable_memory_saver"] = True
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    device = torch.device("cuda")
    ffns, fronts = mk._prepare_launches(device, {"S", "Ib"})
    draft_ffns, draft_fronts = mk._prepare_draft_launches(device)
    tensors = [
        t
        for b in (launch.buffers for launch in ffns.values())
        for t in (
            b.storage,
            b.steps,
            b.scratch,
            b.splits,
            b.outputs["logits"],
            b.outputs["ids"],
            b.outputs["gamma"],
        )
    ]
    for b in (launch.buffers for launch in draft_ffns.values()):
        tensors.extend((b.storage, b.steps, b.scratch, b.splits))
    for by_rows in (*fronts.values(), *draft_fronts.values()):
        for b in (launch.buffers for launch in by_rows.values()):
            tensors.extend((b.query, b.scratch, b.steps))
            tensors.extend(
                x for x in (b.index_query, b.index_head_weights) if x is not None
            )
    addresses = [t.data_ptr() for t in tensors]
    for value in (1, 2):
        for t in tensors:
            t.fill_(value)
        torch.cuda.synchronize()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        assert not any(
            segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
            for segment in torch.cuda.memory_snapshot()
        )
        saver.resume(tag="weights")
        assert [t.data_ptr() for t in tensors] == addresses
        for t in tensors:
            assert (t.cpu() == value).all()


@pytest.mark.skipif(
    not current_platform().is_cdna4 or not torch.cuda.is_available(),
    reason="requires a visible gfx950 GPU",
)
def test_monokernel_buffers_survive_weight_release():
    saver = pytest.importorskip("torch_memory_saver")
    try:
        with saver.configure_subprocess():
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from test.runtime.models.test_glm_loop_monokernel import "
                    "_check_buffer_release; _check_buffer_release()",
                ],
                cwd=Path(__file__).resolve().parents[3],
                check=True,
                timeout=90,
            )
    except RuntimeError as error:
        if "could not detect CUDA runtime" not in str(error):
            raise
        pytest.skip("requires ROCm torch_memory_saver preload hooks")
