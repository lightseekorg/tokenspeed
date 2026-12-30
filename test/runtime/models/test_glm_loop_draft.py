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
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.models.glm_loop_fixtures import (  # noqa: F401 (fixtures)
    CpuComm,
    _plan_routes,
    draft,
    target,
)
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.ops.attention.dsa import (
    dsa_topk_tie_order_features,
)
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers import rotary_embedding
from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
from tokenspeed.runtime.models import glm_loop
from tokenspeed.runtime.models.glm5 import (
    GlmDsaDecodeTopK,
)

register_cuda_ci(
    est_time=70,
    suite="runtime-1gpu",
    exclusive_gpu="runs persistent decode launches, which need every compute unit",
)


def test_draft_monokernel_switch(draft, caplog, monkeypatch):
    from tokenspeed.runtime.models import glm_loop_monokernel as mk

    draft, regular = draft
    regular.config.decode_monokernel = False
    regular.post_quant_warmup()
    assert type(regular.model.decoder) is glm_loop.GlmLoopDecoderLayer
    draft.config.decode_monokernel = True
    compiled = []
    monkeypatch.setattr(
        mk, "_compile_draft_launches", lambda layer, device: compiled.append(layer)
    )
    with caplog.at_level("INFO"):
        draft.post_quant_warmup()
    layer = draft.model.decoder
    assert compiled == [layer]
    assert type(layer) is mk.GlmLoopMonokernelDraftDecoderLayer
    assert "GLM Loop decode monokernel: packed the draft layer" in caplog.messages
    assert layer.ffn_launches.keys() == set(range(1, 17))
    assert layer.self_attn.front_launches["I"].keys() == set(range(2, 17))
    assert layer.self_attn.front_launches["S"].keys() == set(range(1, 17))

    layer.mlp.router_topk_fused = True
    layer.self_attn.indexer.set_wk_weights_proj_loaded(False)
    with pytest.raises(ValueError, match="1 GLM Loop draft layers have no mono") as exc:
        draft.post_quant_warmup()
    assert "router_topk_fused=False" in str(exc.value)
    assert "loaded merged WK and head weights" in str(exc.value)


def test_draft_attention_launches(draft, monkeypatch):
    """The verify window selects the top-k and keeps the accepted rows. The
    later steps reuse that top-k. One row without a top-k has no launch."""
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import attn_layer

    from tokenspeed.runtime.layers.attention.backends.base import SparseTopKShare

    draft[0].post_quant_warmup()
    attn = draft[0].model.decoder.self_attn
    kv = torch.empty(128, 1, 576, dtype=torch.bfloat16)
    index = torch.empty(128, 132, dtype=torch.uint8)
    pool = SimpleNamespace(
        index_k_page_size=64,
        get_key_buffer=lambda layer_id: kv,
        get_index_k_buffer=lambda layer_id: index,
    )
    share = SparseTopKShare()
    head_weights = object()
    launches = []

    def front(plan, buffers, inputs, *, ticks, stuck):
        rows = inputs["hidden"].shape[0]
        kind = "I" if "index_wk" in inputs else "S"
        launches.append((kind, rows))
        assert plan == attn_layer.attn_front_plan(kind, rows, poll_timeout_shift=None)
        assert buffers is attn.front_launches[kind][rows].buffers
        assert inputs["positions"].shape == (3, rows)
        assert inputs.keys() == set(attn_layer.INPUT_KEYS[kind])
        out = dict(query=inputs["hidden"] + 1, kv_cache=inputs["kv_cache"])
        if kind == "I":
            assert inputs["index_head_weights"] is head_weights
            assert inputs["index_cache"].data_ptr() == index.data_ptr()
            out.update(index_query="index query", index_head_weights=head_weights)
        return out

    def score(result, ctx):
        assert result.query == "index query" and result.weights is head_weights
        rows = ctx.input_num_tokens
        return GlmDsaDecodeTopK(
            torch.arange(rows)[:, None], torch.ones(rows), row_start=0
        )

    def core(query, ctx, output, *, topk_indices, topk_lens):
        assert torch.equal(topk_indices[:, 0], share.decode.topk_indices[:, 0])
        output[:, :1] = query * 2

    monkeypatch.setattr(attn_layer, "launch_gluon_glm_loop_attn_front_gfx950", front)
    monkeypatch.setattr(attn.indexer, "head_weights", lambda hidden: head_weights)
    monkeypatch.setattr(attn, "_compute_decode_topk_indices", score)
    monkeypatch.setattr(attn, "forward_absorb_attn_v_proj", core)
    monkeypatch.setattr(attn.o_proj, "forward", lambda x: (x[:, :1], None))

    def regular(attn, positions, *args):
        assert isinstance(positions, glm_loop.GlmLoopRopeRows)
        launches.append("regular")

    monkeypatch.setattr(glm_loop.GlmLoopAttention, "forward", regular)

    def run(rows, narrowing, mode=ForwardMode.DECODE):
        ctx = SimpleNamespace(
            attn_backend=SimpleNamespace(
                sparse_topk=share,
                write_locations=lambda layer, mode: torch.arange(rows),
            ),
            token_to_kv_pool=pool,
            input_num_tokens=rows,
            forward_mode=mode,
            draft_narrowing=narrowing,
            gather_ids=torch.tensor([2]),
        )
        hidden = torch.arange(rows, dtype=torch.float32)[:, None]
        positions = attn.layer_positions(torch.arange(rows).repeat(3, 1), ctx)
        return attn(positions, hidden, ctx, None)

    assert run(4, object()).tolist() == [[6.0]]
    assert share.decode.topk_indices.shape == (4, 1)
    share.decode = GlmDsaDecodeTopK(torch.tensor([[2]]), torch.ones(1), row_start=0)
    for _ in range(2):
        assert run(1, None).tolist() == [[2.0]]
    share.decode = None
    run(1, None)
    run(4, object(), ForwardMode.EXTEND)
    assert launches == [("I", 4), ("S", 1), ("S", 1), "regular", "regular"]


@pytest.mark.parametrize(
    "mode, rows, launched",
    [
        *((ForwardMode.DECODE, rows, True) for rows in (1, 4, 16)),
        (ForwardMode.DECODE, 17, False),
        (ForwardMode.EXTEND, 4, False),
        (ForwardMode.IDLE, 0, False),
    ],
)
def test_draft_moe_launch_takes_the_regular_experts(
    draft, monkeypatch, mode, rows, launched
):
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import draft_moe

    draft[0].post_quant_warmup()
    layer = draft[0].model.decoder
    layer.comm_manager = CpuComm()
    topk = SimpleNamespace(topk_ids=object(), topk_weights=object())
    hidden = torch.arange(rows, dtype=torch.float32)[:, None]
    launches = []

    def route(rows_in):
        assert torch.equal(rows_in, hidden + 1)
        return topk, None

    def launch(plan, buffers, inputs, *, ticks, stuck):
        assert plan == draft_moe.draft_moe_plan(
            rows, poll_timeout_shift=None, test_outputs=False
        )
        assert buffers is layer.ffn_launches[rows].buffers
        assert inputs.keys() == set(draft_moe.INPUT_KEYS)
        assert inputs["ids"] is topk.topk_ids and inputs["gamma"] is topk.topk_weights
        assert inputs["w13"] is layer.mlp.experts.w13_weight
        assert inputs["shared_w2"] is layer.mlp.shared_experts.down_proj.weight
        launches.append(rows)
        return inputs["hidden"] * 2

    monkeypatch.setattr(layer.mlp, "route", route)
    monkeypatch.setattr(layer.mlp, "forward", lambda x, *args: x * 2)
    monkeypatch.setattr(draft_moe, "launch_gluon_glm_loop_draft_moe_gfx950", launch)
    ctx = SimpleNamespace(forward_mode=mode)
    monkeypatch.setattr(layer, "defers_moe_combine", lambda *args: False)
    out = layer.forward_mlp(hidden, None, ctx, rows, rows)
    assert torch.equal(out, (hidden + 1) * 2 + 3)
    assert launches == [rows] * launched


def _set_unmoved_references(layer):
    """Set the two references that to_empty does not move off the meta device."""
    layer.mlp.topk.topk_config.correction_bias = layer.mlp.gate.e_score_correction_bias
    w_kc = torch.empty(8, 512, 192, device="cuda", dtype=torch.bfloat16)
    layer.self_attn.w_kc = w_kc.transpose(1, 2)


@pytest.mark.skipif(
    not current_platform().is_cdna4 or not torch.cuda.is_available(),
    reason="requires a visible gfx950 GPU",
)
def test_draft_moe_launch_matches_the_regular_block(draft, monkeypatch):
    """The rank partial is the regular block's, bit for bit."""
    from tokenspeed.runtime.models import glm_loop_monokernel as mk

    # The fixture replaces streams to build the model. The kernels need real ones.
    monkeypatch.setattr(torch.cuda, "Stream", torch.cuda.streams.Stream)
    generator = torch.Generator("cuda").manual_seed(5)
    layer = draft[0].model.decoder.to_empty(device="cuda")
    for name, param in layer.mlp.named_parameters():
        if param.dtype == torch.uint8:
            param.data.random_(114, 118, generator=generator)
        else:
            scale = 32 if param.dtype == torch.float8_e4m3fn else 1 / 64
            for part in param.data.split(8):
                values = torch.randn(part.shape, device="cuda", generator=generator)
                part.copy_(values * scale)
    _set_unmoved_references(layer)
    # The loader interleaves and tiles the gate and up rows of a bank.
    layer.mlp.experts.process_weights_after_loading(layer.mlp.experts)
    mk.pack_draft_monokernels(layer)
    for rows in (1, 2, 4, 6, 8, 16):
        for _ in range(4):
            hidden = torch.randn((rows, 6144), device="cuda", generator=generator)
            hidden = hidden.bfloat16()
            regular = layer.mlp(hidden, rows, rows).view(torch.int16).clone()
            partial = layer.launch_ffn(hidden)
            assert torch.equal(partial.view(torch.int16), regular)


@pytest.fixture
def compiled_draft(target, monkeypatch):
    """The draft layer with memory on the GPU, packed as the loader does, and the
    kernels of its launches, which held no binary before that."""
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import (
        attn_layer,
        draft_moe,
    )

    device = torch.device("cuda", 0)
    # The fixture replaces streams to build the model. The kernels need real ones.
    monkeypatch.setattr(torch.cuda, "Stream", torch.cuda.streams.Stream)
    # get_rope shares its tables, which the fixture built on the meta device.
    monkeypatch.setattr(rotary_embedding, "_ROPE_DICT", {})
    with torch.device("meta"), set_default_torch_dtype(torch.bfloat16):
        model = glm_loop.GlmLoopForConditionalGenerationNextN(
            target.config, target.mapping, target.quant_config
        )
    layer = model.model.decoder
    _plan_routes(layer)
    layer.to_empty(device=device)
    with torch.device(device), set_default_torch_dtype(torch.bfloat16):
        layer.self_attn = layer.attention_cls(**layer.attention_kwargs("decoder"))
    _set_unmoved_references(layer)
    layer.self_attn.indexer.set_wk_weights_proj_loaded()
    layer.mlp.experts.process_weights_after_loading(layer.mlp.experts)
    kernels = (
        attn_layer.gluon_glm_loop_attn_front_gfx950,
        draft_moe.gluon_glm_loop_draft_moe_gfx950,
    )
    for kernel in kernels:
        # Earlier tests in this process may have compiled the same launches.
        kernel.device_caches.clear()
    # The loader calls the hook with the model's dtype as the default.
    with set_default_torch_dtype(torch.bfloat16):
        model.post_quant_warmup()
    return layer, kernels


@pytest.mark.skipif(
    not current_platform().is_cdna4 or not torch.cuda.is_available(),
    reason="requires a visible gfx950 GPU",
)
def test_draft_launches_do_not_compile_while_serving(compiled_draft):
    """Any number of requests can start in one prefill, and the draft steps
    after it run at that number, on caches that did not exist at the compile."""
    from tokenspeed_kernel.ops.model.glm_loop.monokernel import (
        glm_loop_attn_front_decode,
        glm_loop_draft_moe_decode,
    )

    layer, (front, experts) = compiled_draft
    attn = layer.self_attn
    missing = []

    def launch(name, rows, kernel, decode, plan, inputs):
        # A second launch of a missing binary would find it.
        known = set(kernel.device_caches[0][0])
        decode(plan, inputs)
        added = kernel.device_caches[0][0].keys() - known
        for key in added:
            del kernel.device_caches[0][0][key]
        if added:
            missing.append((name, rows))

    for rows in range(1, 17):
        launch(
            "experts",
            rows,
            experts,
            glm_loop_draft_moe_decode,
            layer.ffn_launches[rows],
            dict(
                layer.ffn_weights,
                hidden=torch.zeros(rows, 6144, dtype=torch.bfloat16, device="cuda"),
                ids=torch.arange(8, dtype=torch.int32, device="cuda").repeat(rows, 1),
                gamma=torch.ones(rows, 8, dtype=torch.float32, device="cuda"),
            ),
        )

    # A page of the arena holds the layer's latent rows, then its index rows.
    latent, index = 64 * 576 * 2, 64 * 132
    for case, arena_bytes, first in (
        ("small arena", 2 * (latent + index), 0),
        ("serving arena", 2**31 + latent + index, 0),
        ("unaligned slots", 2 * (latent + index), 1),
    ):
        arena = torch.empty(arena_bytes, dtype=torch.uint8, device="cuda")
        kv_cache = arena.view(torch.bfloat16).as_strided(
            (2, 64, 576), ((latent + index) // 2, 576, 1)
        )
        index_cache = arena.as_strided((2, index), (latent + index, 1), latent)
        for kind, launches in attn.front_launches.items():
            for rows, plan in launches.items():
                slots = torch.arange(first + rows, device="cuda")[first:]
                inputs = dict(
                    attn._weights_of(kind),
                    hidden=torch.zeros(rows, 6144, dtype=torch.bfloat16, device="cuda"),
                    positions=slots.expand(3, -1),
                    write_slots=slots,
                    kv_cache=kv_cache,
                )
                if kind == "I":
                    inputs.update(
                        index_write_slots=slots,
                        index_cache=index_cache,
                        index_head_weights=torch.zeros(
                            rows, 32, dtype=torch.float32, device="cuda"
                        ),
                    )
                launch(
                    f"{case}, kind {kind}",
                    rows,
                    front,
                    glm_loop_attn_front_decode,
                    plan,
                    inputs,
                )
    torch.cuda.synchronize()
    assert missing == []


def _draft_backend(attn, config, *, requests, pages, width, device):
    """The draft's router over a standalone pool with ``pages`` real pages per
    request, and ``attn`` bound to the pool's only layer."""
    from tokenspeed.runtime.layers.attention.backends.glm_loop import (
        create_glm_loop_router,
    )
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.configs.glm_loop import (
        GlmLoopAttentionConfig,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.factory import (
        create_cache_arena,
        create_cache_pool,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.ordinary import (
        _config_layer_fields,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import pack
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import CachePoolSpec
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
        FULL_ATTENTION,
        group,
    )
    from tokenspeed.runtime.layers.paged_attention import bind_cache_groups

    spec = GlmLoopAttentionConfig(
        num_attention_heads=config.num_attention_heads,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.kv_lora_rank + config.qk_rope_head_dim,
        attn_tp_size=8,
        kv_lora_rank=config.kv_lora_rank,
        qk_nope_head_dim=config.qk_nope_head_dim,
        qk_rope_head_dim=config.qk_rope_head_dim,
        v_head_dim=config.v_head_dim,
        scaling=attn.attn_mqa.scaling,
        kv_cache_dim=config.kv_lora_rank + config.qk_rope_head_dim,
        index_topk=config.index_topk,
        index_head_dim=config.index_head_dim,
        index_n_heads=config.index_n_heads,
        index_k_format="fp8_scaled",
        indexer_logits_dtype=attn.indexer_logits_dtype,
        # As in the server. Without them the order of the keys is not fixed, and
        # an output can differ from itself.
        indexer_topk_features=dsa_topk_tie_order_features(),
        sliding_window_tokens=config.loop_swa_window,
    )
    attn_config = AttnConfig(
        device=str(device),
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        kernel_page_size=64,
        context_len=pages * 64,
        max_bs=requests,
        max_resident_requests=requests,
        speculative_num_steps=3,
        speculative_num_draft_tokens=width,
        is_draft=True,
        components=(spec,),
    )
    types = (FULL_ATTENTION,)
    groups = group(
        layer_types=types,
        group_ids=types,
        sliding_window_tokens=None,
        prefix_granularity=64,
        pd_disaggregation_enabled=False,
        fields_for_layer=lambda layer, group_id, occurrence: _config_layer_fields(
            attn_config,
            prefix_granularity=64,
            layer_id=layer,
            local_layer_id=layer,
            occurrence=occurrence,
        ),
    )
    layout = pack(
        groups,
        prefix_granularity=64,
        cache_blocks_per_lcm_block={FULL_ATTENTION: 1},
        max_padding_fraction=math.inf,
    )
    pool_spec = CachePoolSpec(
        family="glm_loop",
        memory_plan=layout.bind(requests * pages),
        layer_types=types,
        cache_group_specs=tuple(group_spec for group_spec, _ in groups),
        token_capacity=requests * pages * 64,
    )
    arena = create_cache_arena(pool_spec, device=str(device), enable_memory_saver=False)
    pool = create_cache_pool(pool_spec, attn_config, arena, num_layers=1, rank=0)
    backend = create_glm_loop_router(attn_config, spec, backend_name=None)
    backend.set_cache_pool(pool)
    attn.attn_mqa.layer_id = 0
    bind_cache_groups(attn, pool)
    backend.init_cuda_graph_state(max_bs=requests, max_extend_tokens=0)
    return backend, pool


def _check_written_rows(kv, index):
    """Each cache, given as ``(before, after, slots)``, changed in every row of
    ``slots`` and in no other row."""
    before, after, slots = index
    # An index page holds the codes of its 64 rows, then their scales.
    pages = (after != before).view(-1, 64 * 132)
    codes, scales = pages.split((64 * 128, 64 * 4), dim=1)
    for name, changed, slots in (
        ("KV rows", (kv[1] != kv[0]).flatten(1), kv[2]),
        ("index codes", codes.reshape(-1, 128), slots),
        ("index scales", scales.reshape(-1, 4), slots),
    ):
        rows = changed.any(1).nonzero().flatten()
        assert torch.equal(rows, slots.unique()), name


@pytest.mark.parametrize(
    "plane, row, fault",
    [
        ("KV rows", 9, "stray"),
        ("KV rows", 74, "missing"),
        ("index codes", 9, "stray"),
        ("index codes", 73, "stray"),
        ("index codes", 74, "missing"),
        ("index scales", 126, "stray"),
        ("index scales", 74, "missing"),
    ],
)
def test_written_rows_check_finds_a_fault(plane, row, fault):
    """One element in a row that no one wrote, or one written row left out."""
    slots = torch.tensor([74, 75, 130])
    before = {
        "KV rows": torch.zeros((192, 1, 576), dtype=torch.bfloat16),
        "index codes": torch.zeros((3, 64 * 132), dtype=torch.uint8),
    }
    after = {name: tensor.clone() for name, tensor in before.items()}
    pages = after["index codes"]
    row_of = {
        "KV rows": lambda r: after["KV rows"][r, 0],
        "index codes": lambda r: pages[r // 64, r % 64 * 128 :][:128],
        "index scales": lambda r: pages[r // 64, 64 * 128 + r % 64 * 4 :][:4],
    }
    for view in row_of.values():
        for slot in slots.tolist():
            view(slot).fill_(1)

    def check():
        kv, index = ((before[k], after[k], slots) for k in before)
        _check_written_rows(kv, index)

    check()
    if fault == "stray":
        row_of[plane](row)[-1] = 1
    else:
        row_of[plane](row).fill_(0)
    with pytest.raises(AssertionError, match=plane):
        check()


@pytest.mark.skipif(
    not current_platform().is_cdna4 or not torch.cuda.is_available(),
    reason="requires a visible gfx950 GPU",
)
@pytest.mark.parametrize("width", [1, 4, 6, 8])
@pytest.mark.parametrize(
    "histories",
    # The verify window or the later passes cross a page border (64), the loop
    # window (128) and the top-k budget (2048).
    [
        [10],
        [61],
        [126],
        [2046],
        [50_000],
        [61, 126, 2046, 5000],
        [61, 126, 2046, 9, 64, 300],
        [61, 126, 2046, 9] * 2,
        [61, 126, 2046, 9] * 4,
    ],
    ids=lambda histories: "-".join(map(str, histories[:4])) + f"x{len(histories)}",
)
def test_draft_attention_matches_the_regular_block(
    draft, monkeypatch, histories, width
):
    """One draft round: the verify window, then two passes of one row per
    request. Outputs and both caches equal the regular attention's bytes."""
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import attn_layer

    from tokenspeed.runtime.layers.attention.dsa.utils import (
        _prepare_dsa_topk_for_mtp_decode,
    )
    from tokenspeed.runtime.models import glm_loop_monokernel as mk

    device = torch.device("cuda", 0)
    # The fixture replaces streams to build the model. The kernels need real ones.
    monkeypatch.setattr(torch.cuda, "Stream", torch.cuda.streams.Stream)
    # get_rope shares its tables, which the fixture built on the meta device.
    monkeypatch.setattr(rotary_embedding, "_ROPE_DICT", {})
    generator = torch.Generator(device).manual_seed(5)
    layer = draft[0].model.decoder
    layer.config.max_position_embeddings = 65_536
    kwargs = layer.attention_kwargs("decoder")
    assert kwargs["is_nextn"]
    with torch.device(device), set_default_torch_dtype(torch.bfloat16):
        attn = layer.attention_cls(**kwargs)
        regular_attn = glm_loop.GlmLoopAttention(**kwargs)
    for param in attn.parameters():
        if param.dtype == torch.uint8:
            param.data.random_(118, 126, generator=generator)
        else:
            values = torch.randn(param.shape, device=device, generator=generator)
            param.data.copy_(values.to(param.dtype))
    # The loader fills the merged WK weight from these two.
    index = attn.indexer
    index.weights_proj.weight.data.copy_(index.wk_weights_proj.weight.data[128:])
    regular_attn.load_state_dict(attn.state_dict())
    planes = [
        torch.randn(shape, device=device, generator=generator).bfloat16() / 16
        for shape in ((8, 512, 192), (8, 256, 512))
    ]
    for module in (attn, regular_attn):
        module.w_kc, module.w_vc = (plane.transpose(1, 2) for plane in planes)
        module.indexer.set_wk_weights_proj_loaded()
        # As startup reserves it, for every decode row a round can carry.
        module.reserve_decode_topk_workspace(256, device)
    layer.self_attn = attn
    attn.front_weights = mk._front_weights(layer, device)
    _, attn.front_launches = mk._prepare_draft_launches(device)
    launches = []
    launch = attn_layer.launch_gluon_glm_loop_attn_front_gfx950

    def counted(plan, *args, **kwargs):
        launches.append(("I" if plan.has_stage("index_q") else "S", plan.rows))
        return launch(plan, *args, **kwargs)

    monkeypatch.setattr(attn_layer, "launch_gluon_glm_loop_attn_front_gfx950", counted)

    requests, rows = len(histories), len(histories) * width
    pages = math.ceil((max(histories) + 8) / 64)
    # Page 0 is the null page.
    table = 1 + torch.randperm(requests * pages, device=device, generator=generator)
    table = table.view(requests, pages).int()
    committed = torch.tensor(histories, dtype=torch.int32, device=device)
    accepted = 1 + torch.arange(requests, dtype=torch.int32, device=device) % width
    frontier = committed + accepted
    request = torch.arange(requests, device=device)
    gather_ids = request * width + accepted - 1
    window = (committed[:, None] + torch.arange(width, device=device)).flatten()

    def slots_of(owners, positions):
        return table[owners, positions // 64].long() * 64 + positions % 64

    def run(module, hidden, initial):
        backend, pool = contexts[module]
        kv, keys = pool.get_key_buffer(0), pool.get_index_k_buffer(0)
        kv.copy_(initial[0])
        keys.copy_(initial[1])
        backend.refresh_decode_metadata(
            requests,
            requests,
            request.int(),
            committed + width,
            forward_mode=ForwardMode.DECODE,
            block_tables={backend.group_ids[0]: table},
        )
        share = backend.sparse_topk
        topk = (None, None)
        outputs = []
        for step in range(3):
            first = step == 0
            share.prefill, share.decode = topk
            positions = window if first else frontier + step - 1
            if not first:
                backend.advance_draft_forward_metadata(frontier + step)
                backend.publish_draft_step_locations(
                    cache_start=positions, num_tokens=1
                )
            ctx = ForwardContext(
                attn_backend=backend,
                token_to_kv_pool=pool,
                bs=requests,
                num_extends=0,
                input_num_tokens=positions.numel(),
                forward_mode=ForwardMode.DECODE,
                output_layout=ForwardOutputLayout(0, 0, requests, 1),
                gather_ids=gather_ids if first else None,
                draft_narrowing=SimpleNamespace() if first else None,
            )
            out = module(
                positions.long().expand(3, -1), hidden[step], ctx, layer.comm_manager
            )
            outputs.append(out.clone())
            topk = share.prefill, share.decode
            if first:
                topk = _prepare_dsa_topk_for_mtp_decode(topk, gather_ids)
        return torch.stack(outputs), kv.clone(), keys.clone()

    contexts = {
        module: _draft_backend(
            module,
            layer.config,
            requests=requests,
            pages=pages,
            width=width,
            device=device,
        )
        for module in (attn, regular_attn)
    }
    owners = request.repeat_interleave(width)
    verified = slots_of(owners, window.long())
    drafted = torch.cat(
        [slots_of(request, (frontier + step).long()) for step in range(2)]
    )
    pool = contexts[attn][1]
    for _ in range(8):
        hidden = [
            torch.randn((n, 6144), device=device, generator=generator).bfloat16()
            for n in (rows, requests, requests)
        ]
        kv, keys = pool.get_key_buffer(0), pool.get_index_k_buffer(0)
        initial = (
            torch.randn(kv.shape, device=device, generator=generator).to(kv.dtype),
            torch.randint_like(keys, 1, 120, generator=generator),
        )
        launches.clear()
        want, want_kv, want_keys = run(regular_attn, hidden, initial)
        assert launches == []
        out, out_kv, out_keys = run(attn, hidden, initial)
        assert launches == [("I", rows)] * (2 <= rows <= 16) + [("S", requests)] * 2

        assert want.isfinite().all() and want.any()
        assert torch.equal(out.view(torch.int16), want.view(torch.int16))
        assert torch.equal(out_kv.view(torch.int16), want_kv.view(torch.int16))
        assert torch.equal(out_keys, want_keys)
        # The comparison is about the rows that a round writes, and no others.
        _check_written_rows(
            (initial[0], out_kv, torch.cat((verified, drafted))),
            (initial[1], out_keys, verified),
        )
