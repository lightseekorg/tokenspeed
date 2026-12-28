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
from functools import partial
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.models.glm_loop_fixtures import (  # noqa: F401 (fixtures)
    _small_config,
    _text_config,
    target,
)
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp
from safetensors.torch import save_file
from tokenspeed_kernel.numerics.torch.attention.mha import torch_merge_attention_states
from tokenspeed_kernel.ops.attention.prologue import MLAPrologueOutput
from tokenspeed_kernel.ops.gemm.flashinfer import (
    has_flashinfer_mxfp8,
    swizzle_mxfp8_scale,
)
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from tokenspeed_kernel.traits import FLASHINFER_TIE_ORDER_FEATURE

from tokenspeed.runtime.configs.glm_loop_config import GlmLoopConfig
from tokenspeed.runtime.configs.load_config import LoadConfig
from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.weight_loader import weights_region
from tokenspeed.runtime.layers.attention.backends.paged.router import PagedGroupView
from tokenspeed.runtime.layers.attention.configs.glm_loop import GlmLoopDSAConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import cache_recipe
from tokenspeed.runtime.layers.attention.registry import (
    _create_attn_config,
    _resolve_attn_side,
    _resolve_cache_family,
)
from tokenspeed.runtime.layers.paged_attention import PagedAttention
from tokenspeed.runtime.layers.quantization.fp8 import Mxfp8Config
from tokenspeed.runtime.layers.quantization.utils import block_dequant
from tokenspeed.runtime.layers.rotary_embedding import RotaryEmbedding
from tokenspeed.runtime.model_loader import loader
from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
from tokenspeed.runtime.models import glm_loop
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
)
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

register_cuda_ci(
    est_time=15,
    suite="runtime-1gpu",
    exclusive_gpu="builds a model executor, which reads the free GPU memory",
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


def _loop_cache(tmp_path, monkeypatch, decode_monokernel):
    if current_platform().is_amd and not torch.cuda.is_available():
        monkeypatch.setattr(
            "tokenspeed.runtime.utils.server_args.get_amdgpu_memory_capacity",
            lambda: current_platform().total_memory // (1024 * 1024),
        )
    text = _text_config(indexer_types=["full", "shared", "full"])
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

    return attn, setup.spec


@pytest.mark.parametrize("decode_monokernel", [False, True])
def test_glm_loop_checkpoint_plans_separate_lcm_groups(
    tmp_path, monkeypatch, decode_monokernel
):
    attn, spec = _loop_cache(tmp_path, monkeypatch, decode_monokernel)
    assert attn.cache_cell_size() == 576 * 2 + 2 * 132 // 4
    full, window = spec.cache_group_specs
    assert full.attn_kind == "full_history"
    assert window.attn_kind == "sliding_window"
    assert window.sliding_window_tokens == 128
    assert not window.replayable
    assert [
        field.field_id
        for field in spec.memory_plan.fields
        if field.group_id == window.group_id
    ] == ["layer.3.latent_kv"]
    assert {
        field.field_id
        for field in spec.memory_plan.fields
        if field.group_id == full.group_id
    } == {f"layer.{i}.latent_kv" for i in (0, 1, 2, 4)} | {
        f"layer.{i}.index_k" for i in (0, 2, 4)
    }


@pytest.fixture
def loop_pool(tmp_path, monkeypatch):
    from test.runtime.cache_pool_test_utils import make_pool

    from tokenspeed.runtime.layers.attention.kv_cache.dsa import DSATokenToKVPool

    _, spec = _loop_cache(tmp_path, monkeypatch, True)
    _, pool = make_pool(
        DSATokenToKVPool,
        spec.memory_plan,
        cache_group_specs=spec.cache_group_specs,
        model_dtype=torch.bfloat16,
        dtype=torch.bfloat16,
        quant_method="",
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        index_head_dim=128,
        layer_num=5,
        rank=0,
    )
    return pool


def test_loop_host_round_trip(loop_pool):
    from tokenspeed_kernel.ops.kvcache.host_transfer import _transfer_dma

    from tokenspeed.runtime.cache.host_storage import HostCachePlan

    layout = loop_pool.cache_transfer_layout()
    rows = (layout.num_lcm_blocks + 1) * loop_pool.arena.plan.prefix_granularity
    assert loop_pool.get_kv_size_bytes() == rows * (5 * 576 * 2 + 3 * 132)
    plan = HostCachePlan.build(
        layout, group_specs=loop_pool.arena.cache_group_specs, block_alignment=1
    )
    host = torch.empty(plan.parent_bytes, dtype=torch.uint8)
    # Copy the first full-history page, including the draft after the shared layer.
    group = layout.groups[0]
    ranges = [
        (
            f.device_buffer_index,
            f.device_block_zero_offset_bytes + f.block_stride_bytes,
            offset,
            f.payload_bytes,
        )
        for f, offset in zip(group.fields, plan.field_offsets[0], strict=True)
    ]
    assert len(ranges) == 7
    for value, (buf, start, _, size) in enumerate(ranges, 1):
        layout.buffers[buf][start : start + size].fill_(value)
    _transfer_dma("d2h", layout.buffers, host, ranges)
    for buffer in layout.buffers:
        buffer.zero_()
    _transfer_dma("h2d", layout.buffers, host, ranges)
    for value, (buf, start, _, size) in enumerate(ranges, 1):
        assert (layout.buffers[buf][start : start + size] == value).all()


def test_loop_shared_layer_has_no_index_keys(loop_pool):
    slots = torch.tensor([64])
    with pytest.raises(ValueError, match="layer 1 has no DSA index-K plane"):
        loop_pool.gather_index_k_rows(1, slots, index_k_format="fp8_scaled")


def test_loop_missing_index_key_stops_readers(loop_pool, target):
    from tokenspeed.runtime.layers.attention.backends.base import SparseTopKShare

    slots = torch.tensor([64])

    class Backend:
        sparse_topk = SparseTopKShare()

        def write_locations(self, layer, mode):
            return slots

    ctx = ForwardContext(
        attn_backend=Backend(),
        token_to_kv_pool=loop_pool,
        bs=1,
        num_extends=0,
        input_num_tokens=1,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 1, 1),
    )
    attn = target.model.layers[0].self_attn
    # Simulate a selector bound to a layout missing its plane.
    loop_pool.index_k_buffer[0] = None
    error = "layer 0 has no DSA index-K plane"
    with pytest.raises(ValueError, match=error):
        attn._compute_decode_topk_indices_portable(
            indexer_output=None,
            ctx=ctx,
            seq_lens=torch.ones(1),
            page_table=slots[None],
            q_len_per_req=1,
            decode_start=0,
            num_tokens=1,
            num_decode_tokens=1,
            topk=1,
        )
    with pytest.raises(ValueError, match=error):
        loop_pool.gather_index_k_rows(0, slots, index_k_format="fp8_scaled")
    with pytest.raises(ValueError, match=error):
        attn.attend_decode(torch.zeros(1), torch.zeros(1, 1), ctx)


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
    decode = (
        GlmDsaDecodeTopK(slots + 4, 3 - lengths, row_start=0) if decode_width else None
    )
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
