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

import json
import math
import subprocess
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp
from safetensors.torch import save_file
from tokenspeed_kernel.numerics.torch.attention.mha import torch_merge_attention_states
from tokenspeed_kernel.ops.attention import attn_merge_state
from tokenspeed_kernel.ops.attention.dsa import (
    dsa_decode,
    dsa_topk_tie_order_features,
)
from tokenspeed_kernel.ops.attention.prologue import LatentKVCache, MLAPrologueOutput
from tokenspeed_kernel.ops.gemm.flashinfer import (
    has_flashinfer_mxfp8,
    swizzle_mxfp8_scale,
)
from tokenspeed_kernel.ops.metadata import causal_window_slots
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from tokenspeed_kernel.traits import FLASHINFER_TIE_ORDER_FEATURE
from torch.utils._python_dispatch import TorchDispatchMode

from tokenspeed.runtime.configs.glm_loop_config import GlmLoopConfig
from tokenspeed.runtime.configs.load_config import LoadConfig
from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    BreakableCapture,
    break_point,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.weight_loader import weights_region
from tokenspeed.runtime.layers import rotary_embedding
from tokenspeed.runtime.layers.attention.backends.paged.router import PagedGroupView
from tokenspeed.runtime.layers.attention.configs.glm_loop import GlmLoopDSAConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import cache_recipe
from tokenspeed.runtime.layers.attention.registry import (
    _create_attn_config,
    _resolve_attn_side,
    _resolve_cache_family,
)
from tokenspeed.runtime.layers.deferred_moe_combine import DeferredMoECombine
from tokenspeed.runtime.layers.paged_attention import PagedAttention
from tokenspeed.runtime.layers.quantization.fp8 import Mxfp8Config
from tokenspeed.runtime.layers.quantization.utils import block_dequant
from tokenspeed.runtime.layers.rotary_embedding import RotaryEmbedding
from tokenspeed.runtime.model_loader import loader
from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
from tokenspeed.runtime.models.glm5 import (
    GlmDsaDecodeTopK,
    GlmDsaIndexer,
    GlmDsaIndexerOutput,
    GlmDsaPrefillTopK,
)
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.server_args import (
    PortArgs,
    ServerArgs,
    draft_takes_decode_monokernel,
)
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

register_cuda_ci(
    est_time=120,
    suite="runtime-1gpu",
    exclusive_gpu="runs persistent decode launches, which need every compute unit",
)

if current_platform().is_cdna4 and not torch.cuda.is_available():
    # The vision import probes the Triton driver even for a text-only model.
    from tokenspeed_kernel._triton import triton

    with patch.object(type(triton.runtime.driver), "active") as driver:
        driver.get_current_target.return_value.backend = "hip"
        from tokenspeed.runtime.models import glm_loop
else:
    from tokenspeed.runtime.models import glm_loop


def _text_config(**overrides):
    text = dict(
        dtype="bfloat16",
        vocab_size=256,
        hidden_size=6144,
        num_attention_heads=64,
        num_key_value_heads=64,
        num_hidden_layers=3,
        num_nextn_predict_layers=1,
        loop_layers=1,
        loop_cycles=2,
        loop_swa_window=128,
        kv_lora_rank=512,
        q_lora_rank=2048,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        index_head_dim=128,
        index_n_heads=32,
        index_topk=2048,
        max_position_embeddings=2048,
        rope_parameters=dict(
            rope_type="default", rope_theta=10000, mrope_section=[8, 12, 12]
        ),
    )
    return text | overrides


def _small_config(**overrides):
    return GlmLoopConfig(
        text_config=_text_config(
            **dict(
                hidden_size=128,
                intermediate_size=128,
                hidden_act="silu",
                first_k_dense_replace=1,
                n_routed_experts=None,
                rms_norm_eps=1e-6,
                num_attention_heads=1,
                num_key_value_heads=1,
                loop_prelude_layers=1,
                q_lora_rank=128,
                kv_lora_rank=128,
                qk_nope_head_dim=128,
                v_head_dim=128,
                index_n_heads=1,
            )
            | overrides
        )
    )


def test_model_without_vision(target):
    assert target.get_multimodal_encoder_specs() == {}
    with pytest.raises(ValueError, match="no vision_config"):
        glm_loop.GlmLoopForConditionalGeneration(
            _small_config(), Mapping(rank=0, world_size=1), None
        )


@pytest.mark.parametrize("is_draft", [False, True])
@pytest.mark.parametrize("load_format", ["dummy", "sharded_state"])
def test_loaders_derive_attention_weights(tmp_path, monkeypatch, load_format, is_draft):
    """Neither loader calls ``load_weights``, and sharded loading calls only
    ``post_quant_warmup``."""
    mapping = Mapping(rank=0, world_size=1)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: None)
    monkeypatch.setattr(
        glm_loop, "prepare_fp8_linear_weight_scales", lambda model: None
    )

    def build(*_):
        quant = Mxfp8Config(
            is_checkpoint_fp8_serialized=True,
            weight_block_size=[1, 32],
            ignored_layers=[r"re:.*\.mlp$"],
        )
        if is_draft:
            # The draft layer always has experts. They stay unquantized, because
            # not every platform has an MXFP8 expert kernel for this size.
            experts = dict(
                n_routed_experts=2,
                num_experts_per_tok=1,
                n_shared_experts=1,
                moe_intermediate_size=32,
                topk_method="noaux_tc",
                n_group=1,
                topk_group=1,
                norm_topk_prob=True,
                routed_scaling_factor=2.5,
            )
            return glm_loop.GlmLoopForConditionalGenerationNextN(
                _small_config(**experts), mapping, quant
            )
        return glm_loop.GlmLoopForConditionalGeneration(
            _small_config(), mapping, quant, is_multimodal_active=False
        )

    def attention(model):
        layer = model.model.decoder if is_draft else model.model.layers[0]
        return layer.self_attn

    if load_format == "sharded_state":
        with set_default_torch_dtype(torch.bfloat16):
            source = build()
        generator = torch.Generator().manual_seed(7)
        for param in source.parameters():
            if param.dtype == torch.uint8:
                param.data.fill_(127)
            else:
                param.data.copy_(torch.randn(param.shape, generator=generator))
        state = loader.ShardedStateLoader._filter_subtensors(source.state_dict())
        save_file(state, str(tmp_path / "model-rank-0-part-0.safetensors"))
    monkeypatch.setattr(loader, "_initialize_model", build)
    load_config = LoadConfig(load_format=load_format)
    model = loader.get_model_loader(load_config).load_model(
        model_config=SimpleNamespace(
            model_path=str(tmp_path),
            revision=None,
            dtype=torch.bfloat16,
            mapping=mapping,
        ),
        device_config=SimpleNamespace(device="cpu"),
    )
    attn = attention(model)
    assert attn.w_kc is not None and attn.w_vc is not None
    assert attn.indexer._wk_weights_proj_loaded
    if load_format == "sharded_state":
        source.post_load_weights()
        reference = attention(source)
        assert attn.w_kc.any() and torch.equal(attn.w_kc, reference.w_kc)
        assert torch.equal(attn.w_vc, reference.w_vc)
        indexer = attn.indexer
        merged = indexer.wk_weights_proj.weight
        wk = block_dequant(indexer.wk.weight, indexer.wk.weight_scale_inv, [1, 32])
        assert wk.any() and torch.equal(merged[:128], wk.bfloat16())
        assert torch.equal(merged[128:], indexer.weights_proj.weight)


def _check_glm_loop_mxfp8_scales():
    config = _small_config()
    mapping = Mapping(rank=0, world_size=1)
    global_server_args_dict["mapping"] = mapping
    quant = Mxfp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[1, 32])
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    pdl_enabled(True)
    with (
        weights_region(saver, ServerArgs(model=""), is_draft_worker=False),
        torch.device("cuda"),
    ):
        model = glm_loop.GlmLoopForConditionalGeneration(
            config, mapping, quant, is_multimodal_active=False
        )
        proj = model.model.layers[0].self_attn.o_proj
        proj.weight_scale_inv.fill_(127)
        model.post_quant_warmup()
    prepared = proj.quant_method.prepared_weight_scales
    address = prepared.data_ptr()
    torch.testing.assert_close(
        prepared, swizzle_mxfp8_scale(proj.weight_scale_inv, *proj.weight.shape)
    )
    for scale in (128, 129):
        proj.weight_scale_inv.fill_(scale)
        model.post_quant_warmup()
        expected = swizzle_mxfp8_scale(proj.weight_scale_inv, *proj.weight.shape).cpu()
        torch.cuda.synchronize()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        assert not any(
            segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
            for segment in torch.cuda.memory_snapshot()
        )
        saver.resume(tag="weights")
        assert proj.quant_method.prepared_weight_scales.data_ptr() == address
        torch.testing.assert_close(prepared.cpu(), expected)


@pytest.mark.skipif(not has_flashinfer_mxfp8(), reason="requires FlashInfer MXFP8")
def test_glm_loop_prepared_mxfp8_scales_survive_weight_release():
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.models.test_glm_loop import "
                "_check_glm_loop_mxfp8_scales; _check_glm_loop_mxfp8_scales()",
            ],
            cwd=Path(__file__).resolve().parents[3],
            check=True,
            timeout=90,
        )


@pytest.mark.parametrize("decode_monokernel", [False, True])
def test_glm_loop_checkpoint_plans_separate_lcm_groups(
    tmp_path, monkeypatch, decode_monokernel
):
    if current_platform().is_amd and not torch.cuda.is_available():
        monkeypatch.setattr(
            "tokenspeed.runtime.utils.server_args.get_amdgpu_memory_capacity",
            lambda: current_platform().total_memory // (1024 * 1024),
        )
    text = _text_config()
    (tmp_path / "config.json").write_text(
        json.dumps(
            dict(
                model_type="glm_loop",
                architectures=["GlmLoopForConditionalGeneration"],
                text_config=text,
            )
        )
    )
    args = ServerArgs(
        model=str(tmp_path),
        device="cpu",
        decode_monokernel=decode_monokernel,
        world_size=1,
        max_model_len=2048,
        max_num_seqs=2,
        chunked_prefill_size=256,
        kv_cache_dtype="bfloat16",
        enable_prefix_caching=True,
        enforce_eager=True,
    )
    args.mapping.rank = 0
    model = ModelConfig(args.model, model_override_args="{}", server_args=args)
    attn = _create_attn_config(args, model)
    draft = ModelConfig(
        args.model, model_override_args="{}", server_args=args, is_draft_worker=True
    )
    assert model.hf_text_config.decode_monokernel is decode_monokernel
    assert not draft.hf_text_config.decode_monokernel
    draft_attn = _create_attn_config(args, draft, is_draft=True)
    if current_platform().is_cdna4:
        # Both read the full-history index and must break score ties alike.
        for config in (attn, draft_attn):
            spec = config.component(GlmLoopDSAConfig)
            assert spec.indexer_topk_features == {FLASHINFER_TIE_ORDER_FEATURE}
    family = _resolve_cache_family(
        _resolve_attn_side(model, requested_backend=args.attention_backend), attn
    )
    setup = cache_recipe(
        family,
        server_args=args,
        model_config=model,
        attn_config=attn,
        draft_model_config=draft,
        draft_attn_config=draft_attn,
        cache_budget_bytes=32 << 20,
        probe_batch_rows=None,
        decode_input_tokens=4,
        overlap_schedule_depth=0,
    ).setup()

    full, window = setup.spec.cache_group_specs
    assert full.attn_kind == "full_history"
    assert window.attn_kind == "sliding_window"
    assert window.sliding_window_tokens == 128
    assert not window.replayable
    assert [
        field.field_id
        for field in setup.spec.memory_plan.fields
        if field.group_id == window.group_id
    ] == ["layer.3.latent_kv"]
    assert {
        field.field_id
        for field in setup.spec.memory_plan.fields
        if field.group_id == full.group_id and field.field_id.startswith("layer.4.")
    } == {"layer.4.latent_kv", "layer.4.index_k"}


def _check_eager_prefill_after_startup(rank, args, ports):
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )
    from tokenspeed.runtime.engine.rank_setup import init_distributed
    from tokenspeed.runtime.execution.device import build_device_side
    from tokenspeed.runtime.layers.attention import registry
    from tokenspeed.runtime.utils.jit_compile_check import (
        install_jit_compile_check,
        mark_jit_compile_serving,
    )

    # No transfer peer registers the cache arena, so the host needs no RDMA NIC.
    registry.cache_arena_pool = lambda **kwargs: None
    args.mapping.rank = rank
    torch.cuda.set_device(rank)
    install_jit_compile_check()
    config = ModelConfig(args.model, model_override_args="{}", server_args=args)
    free_gib = init_distributed(
        args, ports, gpu_id=rank, global_rank=rank, hidden_size=config.hidden_size
    )
    try:
        built = build_device_side(
            server_args=args,
            model_config=config,
            draft_model_config=None,
            gpu_id=rank,
            global_rank=rank,
            attn_tp_rank=rank,
            min_per_gpu_mem=free_gib,
            overlap_schedule_depth=0,
            decode_input_tokens=1,
            max_batch_size=1,
            max_resident_requests=1,
            kv_transfer_builder=lambda *args, **kwargs: None,
            peer_outbox=None,
            shared_l2_handle=None,
            host_l2_allocator=None,
        )
        executor = built.handle._executor
        assert executor.prefill_graph.disable and executor.prefill_graph.capture_buckets
        assert executor.input_buffers.max_num_tokens >= args.chunked_prefill_size
        comm = executor.model_runner.model.model.layers[0].comm_manager
        assert comm.prefill_all_reduce_max_rows == args.chunked_prefill_size

        mark_jit_compile_serving()
        with torch.no_grad():
            executor._warm_extend(128)
        torch.cuda.synchronize()
    finally:
        pg_manager.shutdown()


def test_eager_prefill_after_full_chunk_startup(tmp_path, monkeypatch):
    if torch.cuda.device_count() < 8 or not current_platform().is_cdna4:
        pytest.skip("The GLM Loop prefill startup test requires eight gfx950 GPUs.")
    text = _text_config(
        intermediate_size=1024,
        hidden_act="silu",
        first_k_dense_replace=1,
        n_routed_experts=None,
        rms_norm_eps=1e-6,
        loop_prelude_layers=1,
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            dict(
                model_type="glm_loop",
                architectures=["GlmLoopForConditionalGeneration"],
                text_config=text,
            )
        )
    )
    args = ServerArgs(
        model=str(tmp_path),
        load_format="dummy",
        language_model_only=True,
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        world_size=8,
        attn_tp_size=8,
        dense_tp_size=8,
        moe_tp_size=8,
        max_model_len=2048,
        max_num_seqs=1,
        max_total_tokens=4096,
        chunked_prefill_size=2048,
        comm_fusion_max_num_tokens=2048,
        disaggregation_mode="prefill",
        disaggregation_layerwise_interval=0,
        enforce_eager=True,
        disable_autotune=True,
        disable_kvstore=True,
    )
    monkeypatch.setenv("TOKENSPEED_JIT_COMPILE_CHECK", "error")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    mp.spawn(
        _check_eager_prefill_after_startup,
        args=(args, PortArgs.init_new(args)),
        nprocs=8,
        join=True,
    )


def test_loop_window_reads_each_rows_request():
    """Two prefill rows of request 0, then a two-token verify of request 1."""
    group = SimpleNamespace(
        page_table=torch.tensor([[4, 3, 0, 0, 0], [0, 0, 2, 5, 1]], dtype=torch.int32),
        kernel_page_size=64,
    )
    decode = SimpleNamespace(seq_lens_k=torch.tensor([2, 259], dtype=torch.int32))
    ctx = SimpleNamespace(
        bs=2,
        num_extends=1,
        attn_backend=SimpleNamespace(
            group_view=lambda group_id, bs: group, forward_decode_metadata=decode
        ),
    )
    prefill = SimpleNamespace(
        topk_slots=torch.empty(2, 1),
        kv_seq_lens=torch.tensor([1, 2], dtype=torch.int32),
        row_requests=torch.zeros(2, dtype=torch.int32),
    )
    slots, counts = glm_loop._loop_window(
        ctx, 4, prefill, SimpleNamespace(group_id="window"), 128
    )

    # Tokens 130 to 258 of request 1, over its pages 2, 5 and 1.
    tokens = [*range(130, 192), *range(320, 384), *range(64, 67)]
    assert slots.shape == (4, 512) and counts.tolist() == [1, 2, 128, 128]
    want = [[256], [256, 257], tokens[:128], tokens[1:]]
    assert [row[:n].tolist() for row, n in zip(slots, counts, strict=True)] == want
    assert all((row[n:] == -1).all() for row, n in zip(slots, counts, strict=True))


@pytest.mark.parametrize(
    "num_prefill,decode_width,shard",
    [
        (2, 0, False),
        (0, 1, False),
        (0, 4, False),
        (2, 4, False),
        (2, 0, True),
        (2, 1, True),
        (2, 4, True),
    ],
)
def test_repeat_attention_reads_history_for_each_row(
    monkeypatch, num_prefill, decode_width, shard
):
    rows = num_prefill + decode_width
    hidden = torch.arange(rows, dtype=torch.bfloat16)[:, None]
    slots = torch.arange(rows, dtype=torch.int32)[:, None].expand(-1, 2).contiguous()
    lengths = 1 + slots[:, 0] % 2
    history_kv = torch.arange(16, dtype=torch.bfloat16)[:, None]
    window_kv = history_kv + 16

    class Router:
        def forward_row_shard_prefill_pair(
            self, *, q, token_to_kv_pool, history, window, **kwargs
        ):
            assert num_prefill and q.shape[0] == num_prefill
            if not shard:
                return None

            def state(layer_id, selected, lens, page):
                assert page == 64 and len(selected) == len(lens) == num_prefill
                return read_slots(
                    q=q,
                    kv_cache=token_to_kv_pool.get_key_buffer(layer_id),
                    topk_slots=selected,
                    topk_lens=lens,
                    return_lse=True,
                )

            return merge(*state(*history), *state(*window))[0]

        def forward_sparse_prefill(
            self, *, q, layer, token_to_kv_pool, kv_seq_lens, max_seq_len, **selected
        ):
            assert max_seq_len == 2 and torch.equal(kv_seq_lens, lengths[:num_prefill])
            local_partial = selected.pop("local_partial")
            kv = token_to_kv_pool.get_key_buffer(layer.layer_id)
            state = read_slots(q=q, kv_cache=kv, return_lse=True, **selected)
            return merge(*state, *local_partial)[0].flatten(1)

        def forward_sparse_decode(
            self, *, q, layer, token_to_kv_pool, bs, topk_indices, **selected
        ):
            assert bs == 1 and not selected.pop("topk_owned")
            assert torch.equal(q[:, 0], hidden[num_prefill:])
            local_partial = selected.pop("local_partial")
            value, lse = read_slots(
                q=q,
                kv_cache=token_to_kv_pool.get_key_buffer(layer.layer_id),
                topk_slots=topk_indices,
                return_lse=True,
                **selected,
            )
            return merge(value + decode_width, lse, *local_partial)[0].flatten(1)

        def write_locations(self, layer, mode):
            return (
                slots[:num_prefill, 0] if mode.is_extend() else slots[num_prefill:, 0]
            )

        def group_view(self, group_id, bs):
            return PagedGroupView(slots, 64)

    class Pool:
        def get_key_buffer(self, layer_id):
            return (history_kv, window_kv)[layer_id]

    def read_slots(*, q, kv_cache, topk_slots, topk_lens, return_lse, **kwargs):
        value = q + kv_cache[topk_slots[:, 0], None] + topk_lens[:, None, None]
        return (value, topk_lens[:, None].float().log()) if return_lse else value

    merge = partial(torch_merge_attention_states, lse_scale_log2=math.log2(math.e))

    # Replace GPU operations and checkpoint weights with CPU inputs.
    monkeypatch.setattr(glm_loop, "dsa_prefill", read_slots)
    monkeypatch.setattr(
        PagedAttention,
        "latent_prologue",
        lambda self, query, *a, **kw: MLAPrologueOutput(query, None, None),
    )
    monkeypatch.setitem(global_server_args_dict, "dsa_slot_order", "selection")
    attention = glm_loop.GlmLoopAttention.__new__(glm_loop.GlmLoopAttention)
    torch.nn.Module.__init__(attention)
    attention.attn_mqa = PagedAttention(1, 1, 1.0, 1, 0, rotary_emb=None, qk_norm=None)
    attention.loop_attn = torch.nn.ModuleList(
        [PagedAttention(1, 1, 1.0, 1, 1, rotary_emb=None, qk_norm=None)]
    )
    attention.attn_mqa.bind_cache_group("history")
    attention.loop_attn[0].bind_cache_group("window")
    attention.num_local_heads = attention.qk_nope_head_dim = attention.kv_lora_rank = 1
    attention.v_head_dim = 1
    attention.qk_rope_head_dim = 0
    attention.w_vc = torch.ones((1, 1, 1), dtype=torch.bfloat16)
    attention.project_dsa_input = lambda hidden, ctx, comm: (hidden, hidden, None)
    attention.q_b_proj = attention.o_proj = lambda x: (x, None)
    attention.absorb_query = lambda q, _: (q[:, None], None)

    prefill = None
    if num_prefill:
        prefill = GlmDsaPrefillTopK(
            topk_slots=slots[:num_prefill],
            topk_lens=lengths[:num_prefill],
            kv_seq_lens=lengths[:num_prefill],
            max_seq_len=2,
            page_table=slots,
            kv_workspace_slots=slots[:, 0],
            row_starts=torch.zeros_like(lengths[:num_prefill]),
            row_ends=lengths[:num_prefill],
            row_requests=torch.arange(num_prefill),
            candidate_lens_cpu=lengths[:num_prefill],
            dcp_index=None,
        )
    decode = GlmDsaDecodeTopK(slots + 4, 3 - lengths) if decode_width else None
    num_extends, num_decodes = int(bool(num_prefill)), int(bool(decode_width))
    bs = num_extends + num_decodes
    ctx = ForwardContext(
        attn_backend=Router(),
        token_to_kv_pool=Pool(),
        bs=bs,
        num_extends=num_extends,
        input_num_tokens=rows,
        forward_mode=ForwardMode.from_num_extends(num_extends, bs),
        output_layout=ForwardOutputLayout(
            num_extends, num_extends, num_decodes, max(1, decode_width)
        ),
    )
    actual = attention.forward_repeat(
        torch.arange(rows), hidden, ctx, None, 0, prefill, decode, (slots, lengths)
    )
    expected_history = hidden + history_kv[slots[:, 0]] + lengths[:, None]
    expected_history[num_prefill:] = (
        hidden[num_prefill:]
        + history_kv[slots[num_prefill:, 0] + 4]
        + (3 - lengths[num_prefill:, None])
        + decode_width
    )
    expected_window = hidden + window_kv[slots[:, 0]] + lengths[:, None]
    history_lengths = torch.cat((lengths[:num_prefill], 3 - lengths[num_prefill:]))[
        :, None
    ]
    window_lengths = lengths[:, None]
    expected = (
        expected_history.float() * history_lengths
        + expected_window.float() * window_lengths
    ) / (history_lengths + window_lengths)
    torch.testing.assert_close(actual, expected.bfloat16())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The encoder needs a GPU.")
@torch.no_grad()
def test_vision_tower_matches_glm_ocr():
    """GLM-OCR's public tower has the same blocks and merger."""
    from transformers.models.glm_ocr.configuration_glm_ocr import GlmOcrVisionConfig
    from transformers.models.glm_ocr.modeling_glm_ocr import GlmOcrVisionModel

    shape = dict(
        depth=2,
        hidden_size=128,
        num_heads=2,
        intermediate_size=256,
        out_hidden_size=192,
        image_size=112,
    )
    torch.manual_seed(0)
    reference = GlmOcrVisionModel(GlmOcrVisionConfig(**shape)).float().eval()
    config = GlmLoopConfig(
        vision_config=shape | dict(projection_intermediate_size=3 * 192)
    ).vision_config
    with torch.device("cuda"):
        # Triton accepts the FP32 inputs used for this comparison on Blackwell.
        tower = glm_loop.Glm53FlashVision(
            config, Mapping(rank=0, world_size=1), mm_attention_backend="triton_attn"
        )
    tower.load_state_dict(
        {
            name.replace(".attn.qkv.", ".attn.qkv_proj."): weight
            for name, weight in reference.state_dict().items()
        }
    )
    grid = torch.tensor([[1, 4, 6], [1, 10, 2]])
    pixels = torch.randn(int(grid.prod(-1).sum()), 3 * 2 * 14 * 14)
    expected = reference(pixels, grid_thw=grid).pooler_output
    torch.testing.assert_close(
        tower(pixels, grid).cpu(), expected, rtol=1e-3, atol=1e-4
    )
    assert tower.embed_media(tower.make_warmup_items()).shape == (16, 192)


def test_glm_mrope_redistributes_pairs_after_temporal_axis_runs_out():
    base = RotaryEmbedding(64, 64, 16, 8_000_000, False, torch.bfloat16)
    rope = glm_loop.GlmLoopRotaryEmbedding(base, (8, 12, 12))
    positions = torch.tensor([[2, 3], [4, 5], [6, 7]])
    rotary = rope.as_rotary(positions)
    # After the first eight THW triples, H and W split the remaining pairs.
    axes = torch.tensor([0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2])
    expected = base.cos_sin_cache[positions[axes.repeat(2)].T, torch.arange(64)]
    torch.testing.assert_close(rotary.cos_sin_cache, expected)


def _two_ropes(device: str) -> list[glm_loop.GlmLoopRotaryEmbedding]:
    """An attention and an index rotary embedding with unlike tables."""
    return [
        glm_loop.GlmLoopRotaryEmbedding(
            RotaryEmbedding(64, 64, 256, base, neox, torch.bfloat16), sections
        ).to(device)
        for base, neox, sections in (
            (10_000, False, (8, 12, 12)),
            (500, True, (16, 8, 8)),
        )
    ]


class _GatherCount(TorchDispatchMode):
    """Counts the reads of ``tables`` by an index."""

    def __init__(self, tables):
        super().__init__()
        self.tables = {table.data_ptr() for table in tables}
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.index.Tensor:
            self.count += args[0].data_ptr() in self.tables
        return func(*args, **(kwargs or {}))


@pytest.fixture(params=["target", "draft"])
def rope_model(request, monkeypatch):
    """A target or draft whose attention only reads its rotary embeddings, as
    ``(forward, ropes, reads)``. ``forward`` takes the positions; ``reads``
    collects ``(rope, first token, Rotary)``."""
    monkeypatch.setattr(torch.cuda, "Stream", lambda: None)
    ropes, reads = _two_ropes("cpu"), []
    config = GlmLoopConfig(
        text_config=_text_config(
            hidden_size=128,
            intermediate_size=128,
            hidden_act="silu",
            num_attention_heads=1,
            num_key_value_heads=1,
            n_routed_experts=None,
            rms_norm_eps=1e-6,
            loop_prelude_layers=1,
            loop_cycles=3,
        )
    ).text_config
    mapping = Mapping(rank=0, world_size=1)
    layer_cls = glm_loop.GlmLoopDecoderLayer
    monkeypatch.setattr(layer_cls, "resolve_mlp", lambda *args: torch.nn.Identity())
    monkeypatch.setattr(layer_cls, "forward_mlp", lambda self, hidden, *args: hidden)
    model_cls = {"target": glm_loop.GlmLoopModel, "draft": glm_loop.GlmLoopModelNextN}
    with torch.device("meta"), set_default_torch_dtype(torch.bfloat16):
        model = model_cls[request.param](config, mapping)

    def attend(attn, positions, hidden_states, *_, **__):
        # The indexer reads every row; the prefill and the decode rows of a
        # mixed round each take a prologue of their own.
        if attn.indexer is not None:
            rope = attn.indexer.rotary_emb
            reads.append((rope, 0, rope.as_rotary(positions)))
        split = hidden_states.shape[0] // 2
        for first, part in (
            (0, positions[..., :split]),
            (split, positions[..., split:]),
        ):
            rope = attn.attn_mqa.rotary_emb
            reads.append((rope, first, rope.as_rotary(part)))
        return hidden_states

    monkeypatch.setattr(glm_loop.GlmLoopAttention, "forward", attend)
    monkeypatch.setattr(glm_loop.GlmLoopAttention, "forward_repeat", attend)
    monkeypatch.setattr(
        glm_loop.GlmLoopModel,
        "_cross_loop_boundary",
        lambda self, producer, consumer, hidden, *_: (hidden, hidden, hidden),
    )
    monkeypatch.setattr(glm_loop, "_loop_window", lambda *args: None)
    layers = [model.decoder] if request.param == "draft" else model.layers
    for layer in layers:
        layer.comm_manager = CpuComm()
        layer.self_attn.attn_mqa.rotary_emb = ropes[0]
        layer.self_attn.indexer.rotary_emb = ropes[1]
        for repeat in layer.self_attn.loop_attn:
            repeat.rotary_emb = ropes[0]
    if request.param == "draft":
        monkeypatch.setattr(model, "eh_proj_input", lambda ids, positions, x: x)
        monkeypatch.setattr(model.eh_proj, "forward", lambda x: (x, None))
    else:
        model.loop_gates = torch.nn.ModuleList(
            torch.nn.Linear(128, 1, bias=False) for _ in range(3)
        )

    def forward(positions):
        rows = positions.shape[-1]
        ctx = ForwardContext(
            attn_backend=SimpleNamespace(
                sparse_topk=SimpleNamespace(prefill=None, decode=None)
            ),
            token_to_kv_pool=None,
            bs=1,
            num_extends=1,
            input_num_tokens=rows,
            forward_mode=ForwardMode.EXTEND,
            output_layout=ForwardOutputLayout(1, 1, 0, 1),
        )
        reads.clear()
        ids, hidden = torch.zeros(rows, dtype=torch.long), torch.zeros(rows, 128)
        if request.param == "draft":
            model(ids, positions, ctx, captured_hidden_states=hidden)
        else:
            model(ids, positions, ctx, input_embeds=hidden)

    return forward, ropes, reads


@torch.no_grad()
def test_a_forward_gathers_each_rope_once(rope_model):
    forward, ropes, reads = rope_model
    positions = torch.empty(3, 7, dtype=torch.int64)
    for seed in range(2):
        # The engine writes every step's positions into the same tensor.
        positions.random_(256, generator=torch.Generator().manual_seed(seed))
        with _GatherCount([rope.rope.cos_sin_cache for rope in ropes]) as gathers:
            forward(positions)
        assert gathers.count == len(ropes)
        assert {id(rope) for rope, *_ in reads} == {id(rope) for rope in ropes}
        for rope, first, rotary in reads:
            rows = rotary.positions.shape[0]
            own = rope.as_rotary(positions[:, first : first + rows])
            assert torch.equal(
                rotary.cos_sin_cache[rotary.positions], own.cos_sin_cache
            )
            assert (rotary.style, rotary.mrope) == (own.style, None)
            # Kernels compile again for a pointer of another alignment.
            assert rotary.positions.data_ptr() % 16 == 0


@torch.no_grad()
def test_a_forward_with_1d_positions_gathers_no_table(rope_model):
    forward, ropes, reads = rope_model
    positions = torch.arange(40, 47)
    with _GatherCount([rope.rope.cos_sin_cache for rope in ropes]) as gathers:
        forward(positions)
    assert gathers.count == 0 and reads
    for rope, first, rotary in reads:
        assert rotary.cos_sin_cache is rope.rope.cos_sin_cache
        assert rotary.positions.data_ptr() == positions[first:].data_ptr()


def test_gathered_rows_refuse_another_rope():
    rope, index_rope = _two_ropes("cpu")
    rows = glm_loop.GlmLoopRopeRows.gather(torch.zeros(3, 4).long(), rope, rope)
    assert rows.index_table is rows.table
    with pytest.raises(ValueError, match="no table for this rotary embedding"):
        index_rope.as_rotary(rows)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="captures a graph")
@pytest.mark.parametrize("breakable", [False, True])
@torch.no_grad()
def test_replay_gathers_the_new_positions(breakable):
    ropes = _two_ropes("cuda")
    positions = torch.zeros(3, 9, dtype=torch.int64, device="cuda")
    outputs = torch.zeros(2, 9, 64, device="cuda")

    @break_point
    def read(rows, rope, output):
        rotary = rope.as_rotary(rows)
        return output.copy_(rotary.cos_sin_cache[rotary.positions])

    def forward(first):
        rows = glm_loop.GlmLoopRopeRows.gather(positions[:, first:], *ropes)
        for rope, output in zip(ropes, outputs, strict=True):
            # The prefill and the decode rows of a mixed round.
            read(rows[..., :2], rope, output[first : first + 2])
            read(rows[..., 2:], rope, output[first + 2 :])

    pool, storage, graphs = torch.cuda.graph_pool_handle(), {}, []
    for first in (0, 4):
        forward(first)
        if breakable:
            graph = BreakableCapture(
                pool=pool,
                handoff_storage=storage,
                memory_saver_adapter=TorchMemorySaverAdapter.create(
                    False, device="cuda"
                ),
                run_segments_while_capturing=True,
            )
            with graph:
                forward(first)
        else:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                forward(first)
        # The next capture finds this graph's values in the pool.
        graph.replay()
        graphs.append((first, graph))
    # The graphs share a pool, and an eager forward runs between the replays.
    generator = torch.Generator("cuda").manual_seed(0)
    for first, graph in graphs * 2:
        positions.random_(256, generator=generator)
        forward(first)
        positions.random_(256, generator=generator)
        outputs.zero_()
        graph.replay()
        for rope, output in zip(ropes, outputs, strict=True):
            expected = rope.as_rotary(positions[:, first:]).cos_sin_cache
            assert torch.equal(output[first:], expected)


def test_prefill_staging_skips_expert_parallelism(monkeypatch):
    mapping = Mapping(
        rank=0,
        world_size=8,
        attn_tp_size=8,
        dense_tp_size=8,
        moe_tp_size=4,
        moe_ep_size=2,
        nnodes=1,
    )
    for key, value in {
        "enable_allreduce_fusion": True,
        "disaggregation_mode": "null",
        "comm_fusion_max_num_tokens": 2048,
        "chunked_prefill_size": 2048,
        "layer_boundary_norm": "fused",
        "moe_combine_order": "rank",
    }.items():
        monkeypatch.setitem(global_server_args_dict, key, value)
    norm = torch.nn.RMSNorm(6144, dtype=torch.bfloat16)
    manager = CommManager(
        mapping, 1, True, True, False, norm, norm, query_sharded=False
    )

    assert mapping.attn.tp_group == mapping.moe.tp_ep_group
    assert not glm_loop._prepare_prefill_all_reduce([manager], norm.weight, 2048)
    assert manager.prefill_all_reduce is None
    assert manager.should_fuse(848, ctx=None)


@pytest.mark.parametrize("fused", [False, True])
def test_loop_boundaries_reduce_pending_layer_outputs(monkeypatch, fused):
    from torch.nn import functional as F

    from tokenspeed.runtime.layers import deferred_moe_combine
    from tokenspeed.runtime.layers.deferred_moe_combine import DeferredMoECombine
    from tokenspeed.runtime.models import glm_loop

    def finalize(route_outputs, row_map, route_weights, shared_outputs, hidden):
        routes = route_outputs.float().unflatten(0, route_weights.shape)
        return (routes * route_weights[..., None]).sum(dim=1).bfloat16()

    # The finalize kernel needs a GPU.
    monkeypatch.setattr(deferred_moe_combine, "moe_finalize_add_shared", finalize)

    class Comm:
        reduce_output = CommManager.reduce_output

        # Two TP ranks: a fused layer leaves half of its output pending.
        def should_use_prefill_two_shot(self, num_tokens, ctx):
            return False

        def should_fuse(self, num_tokens, *, ctx):
            return fused

        def post_mlp_comm(self, hidden_states, residual, ctx):
            return hidden_states * 2, residual

        def final_norm(self, hidden_states, residual, ctx, norm):
            if fused:
                hidden_states, residual = self.post_mlp_comm(
                    hidden_states, residual, ctx
                )
            return hidden_states + residual, None

    class Layer:
        def __init__(self, layer_id, deferred):
            self.layer_id = layer_id
            self.deferred = deferred
            self.comm_manager = Comm()
            self.self_attn = SimpleNamespace(
                loop_attn=[None], layer_positions=lambda positions, ctx: positions
            )
            self.input_layernorm = SimpleNamespace(
                weight=torch.full((4,), layer_id + 1.0, dtype=torch.bfloat16),
                variance_epsilon=1e-5,
            )

        def __call__(self, positions, hidden_states, ctx, residual):
            if residual is not None:
                hidden_states = sum(
                    self.comm_manager.reduce_output(hidden_states, residual, ctx)
                )
            return self.add(hidden_states)

        def add(self, hidden_states):
            # Layer i adds i + 1 to feature i % 4.
            output = torch.zeros_like(hidden_states)
            output[:, self.layer_id % 4] = self.layer_id + 1
            if fused:
                output = output / 2
            if self.deferred:
                # One route per token with weight one.
                output = DeferredMoECombine(
                    output.bfloat16(), torch.ones(output.shape[0], 1), None
                )
            return output, hidden_states

        def forward_normed(self, positions, hidden_states, ctx, residual):
            norm = self.input_layernorm
            expected = F.rms_norm(residual, (4,), norm.weight, norm.variance_epsilon)
            assert torch.equal(hidden_states, expected)
            normed_visits.append(self.layer_id)
            # A layer may update its residual in place.
            output, residual_out = self.add(residual.clone())
            residual.fill_(torch.nan)
            return output, residual_out

        def forward_repeat(
            self, positions, hidden_states, ctx, residual, *_, normed: bool
        ):
            visit = self.forward_normed if normed else self
            return visit(positions, hidden_states, ctx, residual)

    normed_visits = []
    gates = [torch.nn.Linear(4, 1, dtype=torch.bfloat16) for _ in range(2)]
    for gate in gates:
        # The gate reads feature 1, so it depends on the reduced loop entry.
        gate.weight.data = torch.tensor([[0.0, 1.0, 0.0, 0.0]]).bfloat16()
        torch.nn.init.zeros_(gate.bias)
    model = SimpleNamespace(
        embed_tokens=lambda input_ids: torch.zeros(
            input_ids.shape[0], 4, dtype=torch.bfloat16
        ),
        # The layers before the loop entry and the loop exit defer their MoE
        # combine.
        layers=[Layer(layer_id, layer_id in (1, 3)) for layer_id in range(5)],
        loop_gates=gates,
        core_start=2,
        core_end=4,
        window=128,
        norm=None,
    )
    model._cross_loop_boundary = MethodType(
        glm_loop.GlmLoopModel._cross_loop_boundary, model
    )
    ctx = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        attn_backend=SimpleNamespace(
            sparse_topk=SimpleNamespace(prefill=None, decode=None)
        ),
    )
    monkeypatch.setattr(glm_loop, "_loop_window", lambda *args: None)
    with torch.no_grad():
        hidden, _ = glm_loop.GlmLoopModel.forward(
            model, torch.zeros(3, dtype=torch.long), torch.arange(3), ctx
        )

    def beta(gate, entry):
        return gate(F.rms_norm(entry, (4,))).sigmoid()

    # The cycles add layers 2 and 3 to the entry, then the coda adds layer 4.
    entry = torch.tensor([1.0, 2.0, 0.0, 0.0], dtype=torch.bfloat16)
    loop = torch.tensor([0.0, 0.0, 3.0, 4.0], dtype=torch.bfloat16)
    with torch.no_grad():
        hidden_1 = entry + beta(gates[0], entry) * loop
        expected = hidden_1 + beta(gates[1], hidden_1) * loop
    expected = expected + torch.tensor([5.0, 0.0, 0.0, 0.0])
    torch.testing.assert_close(
        hidden, expected.bfloat16().expand(3, -1), rtol=2**-7, atol=0
    )
    # The loop entry, the second cycle and the coda.
    assert normed_visits == [2, 2, 4]


@pytest.mark.parametrize(
    "mode,interval,cycles,rejects",
    [
        ("prefill", 1, 2, True),
        ("prefill", 0, 2, False),
        ("decode", 1, 2, False),
        ("prefill", 1, 1, False),
    ],
)
def test_layerwise_cache_transfer_is_refused(
    monkeypatch, mode, interval, cycles, rejects
):
    monkeypatch.setitem(global_server_args_dict, "disaggregation_mode", mode)
    monkeypatch.setitem(
        global_server_args_dict, "disaggregation_layerwise_interval", interval
    )
    monkeypatch.setattr(
        glm_loop.GlmMoeDsaForCausalLM,
        "__init__",
        lambda self, *args, **kwargs: torch.nn.Module.__init__(self),
    )

    def build():
        config = GlmLoopConfig(text_config=_text_config(loop_cycles=cycles))
        return glm_loop.GlmLoopForConditionalGeneration(
            config, None, None, is_multimodal_active=False
        )

    if rejects:
        with pytest.raises(
            NotImplementedError, match="--disaggregation-layerwise-interval 0"
        ):
            build()
    else:
        build()


def test_monokernel_rejects_sharded_kv():
    mapping = Mapping(rank=0, world_size=2, attn_tp_size=2, attn_kvp_size=2)
    config = GlmLoopConfig(text_config=_text_config()).text_config
    config.decode_monokernel = True
    with pytest.raises(ValueError, match="requires --kv-parallel-size 1"):
        glm_loop.GlmLoopModel(config, mapping)


@pytest.mark.parametrize(
    "layout,message",
    [
        (dict(world_size=2, pp_size=2), "pipeline parallelism"),
        (
            dict(world_size=4, attn_tp_size=2, attn_dp_size=2, moe_ep_size=4),
            "MoE TP x EP",
        ),
    ],
)
def test_loop_rejects_layouts_that_scatter_rows(layout, message):
    config = GlmLoopConfig(text_config=_text_config()).text_config
    config.decode_monokernel = False
    with pytest.raises(ValueError, match=message):
        glm_loop.GlmLoopModel(config, Mapping(rank=0, **layout))


def _plan_routes(layer):
    from tokenspeed_kernel.ops.moe.block_scaled import block_scaled_moe_routes_plan

    routes = block_scaled_moe_routes_plan(
        formats=("mxfp8", "mxfp8"),
        hidden=6144,
        intermediate=256,
        device=torch.device("cuda"),
        solution="gluon",
    )
    layer.mlp.experts.plan["block_scaled_routes"] = replace(routes, w13_tiled=True)


@pytest.fixture
def target(monkeypatch):
    if not current_platform().is_cdna4:
        pytest.skip("requires the gfx950 route plan")
    mapping = Mapping(
        rank=0, world_size=8, attn_tp_size=8, dense_tp_size=8, moe_tp_size=8, nnodes=1
    )
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    monkeypatch.setitem(global_server_args_dict, "enable_memory_saver", False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: None)
    # get_rope shares its tables, and a GPU test moves them to its device.
    monkeypatch.setattr(rotary_embedding, "_ROPE_DICT", {})
    monkeypatch.setattr(
        glm_loop, "prepare_fp8_linear_weight_scales", lambda model: None
    )
    config = GlmLoopConfig(
        text_config=_text_config(
            loop_prelude_layers=1,
            loop_cycles=3,
            hidden_act="silu",
            intermediate_size=12288,
            rms_norm_eps=1e-5,
            indexer_types=["full", "shared", "full"],
            indexer_rope_interleave=True,
            first_k_dense_replace=1,
            n_routed_experts=256,
            n_shared_experts=1,
            moe_intermediate_size=2048,
            moe_router_dtype="float32",
            topk_method="noaux_tc",
            n_group=1,
            topk_group=1,
            num_experts_per_tok=8,
            norm_topk_prob=True,
            routed_scaling_factor=2.5,
        )
    )
    assert not config.text_config.decode_monokernel
    config.text_config.decode_monokernel = True
    quant = Mxfp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[1, 32])
    with torch.device("meta"), set_default_torch_dtype(torch.bfloat16):
        model = glm_loop.GlmLoopForConditionalGeneration(
            config, mapping, quant, is_multimodal_active=False
        )
        for layer in model.model.layers:
            attn = layer.self_attn
            attn.w_kc = torch.empty(8, 512, 192).transpose(1, 2)
            attn.w_vc = torch.empty(8, 256, 512).transpose(1, 2)
            if attn.indexer is not None:
                attn.indexer.set_wk_weights_proj_loaded()
    for layer in model.model.layers[1:]:
        _plan_routes(layer)
    return model


def test_decode_rows_leave_the_moe_combine_to_the_next_norm(target):
    mlp = target.model.layers[1].mlp
    assert mlp.shared_experts is not None
    # Four verify rows for each of 32 requests is the largest decode batch.
    served = [mlp.defers_combine(rows) for rows in (0, 1, 128, 129)]
    assert served == [False, True, True, False]


@pytest.mark.parametrize("mega_moe", [False, True])
def test_router_logits_are_fp32_on_both_moe_routes(target, monkeypatch, mega_moe):
    layer = target.model.layers[1]
    assert layer.mlp.gate.float32_logits and not layer.mlp.router_topk_fused
    built = {}
    monkeypatch.setattr(
        glm_loop,
        "DeepseekV3MoE",
        lambda *args, **options: built.update(options) or SimpleNamespace(),
    )
    backend = SimpleNamespace(is_mega_moe=lambda: mega_moe)
    monkeypatch.setattr(glm_loop, "get_moe_backend", lambda: backend)
    monkeypatch.setattr(glm_loop, "mega_moe_capacity", lambda dp_size: 1024)
    if mega_moe:
        layer.mapping = Mapping(
            rank=0, world_size=8, attn_dp_size=8, dense_tp_size=1, moe_ep_size=8
        )
    assert layer.resolve_mlp("").router_topk_fused is False
    assert built["float32_router_logits"] is True
    assert ("mega_moe_capacity" in built) == mega_moe


@pytest.mark.parametrize("capacity", [None, 8192])
def test_mega_moe_warms_before_serving(target, capacity):
    target.config.decode_monokernel = False
    with torch.device("meta"), set_default_torch_dtype(torch.bfloat16):
        draft = glm_loop.GlmLoopForConditionalGenerationNextN(
            target.config, target.mapping, target.quant_config
        )
    for model, layers in (
        (target, target.model.layers[1:]),
        (draft, [draft.model.decoder]),
    ):
        warmed = []
        for layer in layers:
            layer.mlp.experts.plan.update(
                warmup=lambda plan, experts: warmed.append(experts),
                persistent_max_num_tokens_per_gpu=capacity,
            )
        model.post_quant_warmup()
        assert warmed == ([layer.mlp.experts for layer in layers] if capacity else [])


def test_prefill_topk_warmup_takes_the_indexer_weight_dtype(target, monkeypatch):
    attn = target.model.layers[0].self_attn
    rows = torch.zeros((1, 32, 128), dtype=torch.bfloat16)
    monkeypatch.setattr(
        GlmDsaIndexer,
        "forward",
        lambda *args: GlmDsaIndexerOutput(query=rows, key=rows, weights=rows[..., 0]),
    )
    monkeypatch.setattr(glm_loop, "hadamard_transform", lambda x, scale: x)
    monkeypatch.setattr(glm_loop, "mm", lambda x, weight, *, out_dtype: x.to(out_dtype))
    served = attn.indexer(rows[0], None, None)
    warmed = {}
    monkeypatch.setattr(
        attn, "_score_prefill_topk_rows", lambda **kwargs: warmed.update(kwargs)
    )
    attn.warmup_prefill_index_topk(
        SimpleNamespace(
            get_index_k_buffer=lambda layer_id: torch.zeros(1),
            index_k_page_size=64,
            index_k_format=None,
        ),
        activation_dtype=torch.bfloat16,
        placement=None,
    )
    assert warmed["query"].dtype == served.query.dtype
    assert warmed["weights"].dtype == served.weights.dtype == torch.float32


@pytest.fixture
def draft(target, monkeypatch):
    """The draft of ``target``, and its regular build. The models have no
    memory, so packing the draft compiles nothing."""
    from tokenspeed.runtime.models import glm_loop_monokernel as mk

    monkeypatch.setattr(mk, "_compile_draft_launches", lambda layer, device: None)
    models = []
    for switch in (True, False):
        target.config.decode_monokernel = switch
        with torch.device("meta"), set_default_torch_dtype(torch.bfloat16):
            model = glm_loop.GlmLoopForConditionalGenerationNextN(
                target.config, target.mapping, target.quant_config
            )
        models.append(model)
    target.config.decode_monokernel = True
    decoder = models[0].model.decoder
    _plan_routes(decoder)
    with torch.device("meta"):
        w_kc = torch.empty(8, 512, 192, dtype=torch.bfloat16)
    decoder.self_attn.w_kc = w_kc.transpose(1, 2)
    decoder.self_attn.indexer.set_wk_weights_proj_loaded()
    return models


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
        return GlmDsaDecodeTopK(torch.arange(rows)[:, None], torch.ones(rows))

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
    share.decode = GlmDsaDecodeTopK(torch.tensor([[2]]), torch.ones(1))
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
        return GlmDsaDecodeTopK(torch.full((rows, 1), i), torch.ones(rows))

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
                    GlmDsaDecodeTopK(first, lens),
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


class CpuComm:
    def get_num_tokens(self, ctx):
        return ctx.input_num_tokens, ctx.input_num_tokens

    def input_reduce_norm(self, x, residual, *, ctx):
        return x, torch.zeros_like(x)

    def post_attn_reduce_norm(self, x, residual, ctx):
        return x, residual

    def pre_mlp_comm_keeps_rows(self, ctx):
        return False

    def pre_mlp_comm(self, x, ctx):
        return x + 1

    def should_fuse(self, num_tokens, *, ctx):
        return False

    def post_mlp_fused(self, x, residual, ctx):
        return x + 3, residual

    def reduce_output(self, x, residual, ctx):
        return x, residual

    def final_norm(self, x, residual, ctx, norm):
        return x, residual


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
                    "from test.runtime.models.test_glm_loop import "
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
