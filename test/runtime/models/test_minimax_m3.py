from __future__ import annotations

import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.platform import ArchVersion, current_platform
from transformers import MiniMaxM3VLTextConfig

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.configs import MiniMaxM3Config
from tokenspeed.runtime.configs.minimax_m3_config import MiniMaxM3VisionConfig
from tokenspeed.runtime.configs.model_config import (
    AttentionArch,
    _resolve_attention_family,
    is_multimodal_model,
)
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.layers.mlp import GatedMLP
from tokenspeed.runtime.layers.quantization.fp8 import Mxfp8Config
from tokenspeed.runtime.models.minimax_m3 import (
    MiniMaxM3SparseForConditionalGeneration,
    MiniMaxM3SparseMoeBlock,
)
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.hf_transformers_utils import _CONFIG_REGISTRY
from tokenspeed.runtime.utils.server_args import ServerArgs


def _tiny_config() -> MiniMaxM3Config:
    return MiniMaxM3Config(
        text_config=MiniMaxM3VLTextConfig(
            vocab_size=96,
            hidden_size=128,
            intermediate_size=128,
            dense_intermediate_size=256,
            shared_intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=16,
            rotary_dim=8,
            max_position_embeddings=4096,
            num_local_experts=8,
            num_experts_per_tok=4,
            mlp_layer_types=["dense", "dense", "dense", "sparse"],
            layer_types=[
                "full_attention",
                "full_attention",
                "full_attention",
                "minimax_m3_sparse",
            ],
            index_n_heads=4,
            index_head_dim=128,
            index_block_size=128,
            index_topk_blocks=16,
            index_local_blocks=1,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 5_000_000,
                "partial_rotary_factor": 0.5,
            },
            dtype="bfloat16",
        ),
        vision_config=MiniMaxM3VisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=4,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
            vision_segment_max_frames=2,
        ),
        projector_hidden_size=64,
    )


def _mxfp8_config() -> Mxfp8Config:
    return Mxfp8Config.from_config(
        {
            "quant_method": "mxfp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 32],
            "ignored_layers": [
                "lm_head",
                "model.embed_tokens",
                "model.layers.3.block_sparse_moe.gate",
            ],
        }
    )


def _tp4_mapping() -> Mapping:
    return Mapping(
        rank=0,
        world_size=4,
        attn_tp_size=4,
        attn_dp_size=1,
        dense_tp_size=4,
        dense_dp_size=1,
        moe_tp_size=4,
        moe_ep_size=1,
        moe_dp_size=1,
        nprocs_per_node=4,
        nnodes=1,
    )


def _build_model(
    monkeypatch: pytest.MonkeyPatch,
    *,
    quant_config: Mxfp8Config | None = None,
    is_multimodal_active: bool = False,
    config: MiniMaxM3Config | None = None,
) -> MiniMaxM3SparseForConditionalGeneration:
    mapping = _tp4_mapping()
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    monkeypatch.setitem(global_server_args_dict, "max_model_len", 2048)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    monkeypatch.setitem(global_server_args_dict, "comm_fusion_max_num_tokens", 2048)

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            return MiniMaxM3SparseForConditionalGeneration(
                _tiny_config() if config is None else config,
                mapping,
                quant_config=quant_config,
                is_multimodal_active=is_multimodal_active,
                mm_attention_backend="triton_attn",
            )
    finally:
        torch.set_default_dtype(old_dtype)


def test_minimax_m3_config() -> None:
    config = _tiny_config()

    assert _CONFIG_REGISTRY["minimax_m3_vl"] is MiniMaxM3Config
    assert config.runtime_attention_arch == "MSA"
    assert config.text_config.layer_types[-1] == "minimax_m3_sparse"
    assert config.text_config.mlp_layer_types[-1] == "sparse"
    assert config.text_config.index_block_size == 128
    assert isinstance(config.vision_config, MiniMaxM3VisionConfig)
    assert is_multimodal_model(["MiniMaxM3SparseForConditionalGeneration"])


def test_minimax_m3_attention_family_selects_msa() -> None:
    config = _tiny_config()
    config.architectures = ["MiniMaxM3SparseForConditionalGeneration"]

    spec = _resolve_attention_family(config, config.text_config)
    assert spec is not None
    assert spec.name == "MiniMax MSA"
    # --attention-backend must keep selecting the dense sub-backend; the
    # top-level backend is pinned by MSAConfig itself.
    assert spec.default_backend is None

    model_config = SimpleNamespace(attention_arch=None)
    spec.configure(model_config, ServerArgs(model="x"))
    assert model_config.attention_arch is AttentionArch.MSA


# These fixtures isolate attention-config generation and CPU router/cache binding.
# ModelConfig performs checkpoint discovery; ServerArgs also resolves launch
# topology and hardware-dependent defaults. Keep those startup paths out of this
# check. The attention specs, routers and cache pool constructed below are real.
def _msa_model_config() -> SimpleNamespace:
    config = _tiny_config()
    return SimpleNamespace(
        hf_config=config,
        hf_text_config=config.text_config,
        context_len=4096,
        num_attention_heads=8,
        num_key_value_heads=4,
        num_attention_layers=config.text_config.num_hidden_layers,
        head_dim=16,
        dtype=torch.bfloat16,
    )


def _msa_server_args(**overrides) -> SimpleNamespace:
    args = dict(
        device="cuda",
        kv_cache_dtype="fp8_e4m3",
        kv_cache_quant_method="none",
        msa_index_cache_dtype=None,
        numerics="auto",
        speculative_algorithm=None,
        speculative_num_draft_tokens=1,
        spec_context_pad=0,
        attention_backend="trtllm",
        skip_softmax_threshold=0.0,
        drafter_attention_backend=None,
        max_num_seqs=16,
        disaggregation_decode_extra_slots=0,
        data_parallel_size=1,
        attn_tp_size=4,
        max_cudagraph_capture_size=16,
        mapping=_tp4_mapping(),
        chunked_prefill_size=8192,
        disaggregation_mode="null",
    )
    args.update(overrides)
    return SimpleNamespace(**args)


def test_msa_config_kv_cache_dtype_guards() -> None:
    from tokenspeed.runtime.layers.attention.configs.msa import MSAConfig

    model_config = _msa_model_config()

    config = MSAConfig.generate(_msa_server_args(), model_config)
    assert config.kv_cache_dtype is torch.float8_e4m3fn
    # The index side cache stays in model dtype regardless of kv_cache_dtype.
    assert config.dtype is torch.bfloat16

    with pytest.raises(ValueError, match="mxfp8"):
        MSAConfig.generate(_msa_server_args(kv_cache_dtype="mxfp8"), model_config)
    with pytest.raises(ValueError, match="kv_cache_quant_method"):
        MSAConfig.generate(
            _msa_server_args(kv_cache_quant_method="per_token_head"), model_config
        )


@pytest.mark.parametrize("dense_backend", [None, "triton"])
@pytest.mark.parametrize("threshold", [0.0, 0.1])
@pytest.mark.parametrize("index_cache_dtype", ["bfloat16", "nvfp4"])
def test_msa_binds_real_dense_and_sparse_leaves(
    dense_backend, threshold, index_cache_dtype
) -> None:
    from tokenspeed.runtime.layers.attention.backends.paged.msa import (
        MSAHybridAttnBackend,
    )
    from tokenspeed.runtime.layers.attention.configs.msa import MSAConfig
    from tokenspeed.runtime.layers.attention.kv_cache.factory import (
        create_cache_arena,
        create_cache_pool,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import (
        prepare_cache_setup,
    )

    model_config = _msa_model_config()
    args = _msa_server_args(
        attention_backend=dense_backend,
        msa_index_cache_dtype=index_cache_dtype,
        skip_softmax_threshold=threshold,
        kv_cache_dtype="bfloat16",
        kv_offload_config=None,
        max_total_tokens=256,
        enable_prefix_caching=True,
    )
    config = replace(
        MSAConfig.generate(args, model_config), device="cpu", context_len=256
    )
    spec = config.component(MSAConfig)
    setup = prepare_cache_setup(
        family="msa",
        server_args=args,
        model_config=model_config,
        attn_config=config,
        draft_model_config=None,
        draft_attn_config=None,
        cache_budget_bytes=4 * 1024**2,
        probe_batch_rows=None,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
    )
    arena = create_cache_arena(setup.spec, device="cpu", enable_memory_saver=False)
    pool = create_cache_pool(
        setup.spec, config, arena, num_layers=model_config.num_attention_layers, rank=0
    )
    backend = MSAHybridAttnBackend(config, spec)
    # Binding constructs the real leaves; model-only tests missed this startup
    # boundary and allowed an MSAConfig to reach the MHA constructor.
    backend.set_cache_pool(pool)
    backend.init_cuda_graph_state(config.max_bs)
    dense = backend.full_router.leaves["full_attention"]
    sparse = backend.sparse_router.leaves["full_attention"]
    assert dense.cache_pool is pool and sparse.cache_pool is pool
    assert dense.kernel_solution == dense_backend
    assert dense.skip_softmax_threshold == threshold
    assert dense.tp_q_head_num == sparse.tp_q_head_num == 2
    assert dense.tp_kv_head_num == sparse.tp_kv_head_num == 1
    assert config.component(MSAConfig) is spec
    assert spec.backend_name == "msa"
    index_cache = pool.get_index_k_buffer(min(spec.sparse_layer_ids))
    assert index_cache.dtype == (
        torch.uint8 if index_cache_dtype == "nvfp4" else torch.bfloat16
    )
    assert index_cache.shape[-1] == (72 if index_cache_dtype == "nvfp4" else 128)
    # Both layouts remain recipe-owned fields, sharing the main cache's pages.
    assert setup.spec.memory_plan.prefix_granularity == 128


@pytest.mark.skipif(
    torch.version.hip is not None, reason="FP8 MoE backends are NVIDIA-only"
)
def test_minimax_m3_tp4_meta_layout_and_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    def meta_moe_plan(weight_dtype, **kwargs):
        assert weight_dtype == "fp8"
        return {
            "solution": "triton",
            "support_routing": False,
            "supports_precomputed_topk": True,
            "supports_deferred_finalize": False,
        }

    # Parameter layout and checkpoint loading do not require an executable kernel.
    monkeypatch.setattr(
        "tokenspeed.runtime.layers.moe.expert.kernel_moe_plan", meta_moe_plan
    )
    model = _build_model(monkeypatch, quant_config=_mxfp8_config())

    assert isinstance(model.model.layers[0].mlp, GatedMLP)
    assert isinstance(model.model.layers[3].mlp, MiniMaxM3SparseMoeBlock)
    experts = model.model.layers[3].mlp.experts
    assert experts.w13_weight.shape == (8, 64, 128)
    assert experts.w13_weight_scale_inv.dtype == torch.uint8

    loaded = model.load_weights(
        [
            (
                "language_model.model.layers.3.block_sparse_moe."
                "experts.0.w1.weight_scale_inv",
                torch.empty(128, 4, dtype=torch.uint8, device="meta"),
            ),
            (
                "language_model.model.layers.3.self_attn.index_q_norm.weight",
                torch.empty(128, dtype=torch.bfloat16, device="meta"),
            ),
        ]
    )
    assert loaded == {
        "model.layers.3.mlp.experts.w13_weight_scale_inv",
        "model.layers.3.self_attn.indexer.q_norm.weight",
    }


def test_minimax_m3_layers_open_on_the_previous_layers_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _tiny_config()
    config.text_config.mlp_layer_types = ["dense", "sparse", "sparse", "dense"]

    layers = _build_model(monkeypatch, config=config).model.layers

    assert [layer.comm_manager.is_moe for layer in layers] == [
        False,
        True,
        True,
        False,
    ]
    assert [layer.comm_manager.prev_is_moe for layer in layers] == [
        False,
        False,
        True,
        True,
    ]


def _mixed_precision_config() -> "ModelOptMixedConfig":
    from tokenspeed.runtime.layers.quantization.modelopt_mixed import (
        ModelOptMixedConfig,
    )

    layers: dict = {}
    for i in range(4):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            layers[f"language_model.model.layers.{i}.self_attn.{proj}"] = {
                "quant_algo": "MXFP8"
            }
    for i in range(3):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            layers[f"language_model.model.layers.{i}.mlp.{proj}"] = {
                "quant_algo": "MXFP8"
            }
    for proj in ("index_q_proj", "index_k_proj"):
        layers[f"language_model.model.layers.3.self_attn.{proj}"] = {
            "quant_algo": "MXFP8"
        }
    for proj in ("gate_proj", "up_proj", "down_proj"):
        layers[
            "language_model.model.layers.3.block_sparse_moe." f"shared_experts.{proj}"
        ] = {"quant_algo": "MXFP8"}
    for expert in range(8):
        for proj in ("w1", "w2", "w3"):
            layers[
                "language_model.model.layers.3.block_sparse_moe."
                f"experts.{expert}.{proj}"
            ] = {"quant_algo": "NVFP4", "group_size": 16}

    config = ModelOptMixedConfig.from_config(
        {
            "quant_algo": "MIXED_PRECISION",
            "quant_method": "modelopt",
            "exclude_modules": [
                "lm_head",
                "model.embed_tokens",
                "language_model.model.layers.3.block_sparse_moe.gate",
            ],
            "quantized_layers": layers,
        }
    )
    config.apply_checkpoint_name_replacements(
        MiniMaxM3SparseForConditionalGeneration.quant_module_name_replacements
    )
    return config


@pytest.mark.skipif(
    current_platform().is_nvidia
    and current_platform().arch_version < ArchVersion(10, 0),
    reason="NVFP4 expert dispatch requires Blackwell on NVIDIA",
)
def test_minimax_m3_mixed_precision_quant_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tokenspeed.runtime.layers.dense import Fp8LinearMethod
    from tokenspeed.runtime.models.minimax_m3 import (
        MinimaxM3QKVParallelLinearWithIndexer,
    )

    config = _tiny_config()
    # TP4 leaves 64 intermediate channels, a complete AMD weight tile.
    config.text_config.intermediate_size = 256
    model = _build_model(
        monkeypatch, quant_config=_mixed_precision_config(), config=config
    )
    attn = model.model.layers[3].self_attn
    # Sparse layers fuse q/k/v/index_q/index_k into one projection; its MXFP8
    # dispatch confirms the index members resolved to MXFP8 via the qkv unfuse.
    assert isinstance(attn.qkv_proj, MinimaxM3QKVParallelLinearWithIndexer)
    assert isinstance(attn.qkv_proj.quant_method, Fp8LinearMethod)
    assert isinstance(attn.o_proj.quant_method, Fp8LinearMethod)

    assert isinstance(
        model.model.layers[0].mlp.gate_up_proj.quant_method, Fp8LinearMethod
    )

    moe = model.model.layers[3].mlp
    assert isinstance(moe.shared_experts.gate_up_proj.quant_method, Fp8LinearMethod)
    experts = moe.experts
    assert experts._quant_kind == "nvfp4"
    assert experts.w13_weight.dtype == torch.uint8
    assert experts.w13_weight_scale.dtype == torch.float8_e4m3fn
    assert experts.w13_weight_scale_2.shape == (8, 2)


def test_minimax_m3_active_multimodal_layout_and_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _build_model(monkeypatch, is_multimodal_active=True)

    assert model.vision_tower is not None
    assert model.multi_modal_projector is not None
    assert model.patch_merge_mlp is not None
    assert model.multimodal_embedder is not None

    loaded = model.load_weights(
        [
            (
                "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight",
                torch.empty((32, 32), device="meta"),
            ),
        ]
    )
    assert loaded == {
        "vision_tower.vision_model.encoder.layers.0.self_attn.qkv_proj.weight",
    }


def test_minimax_m3_language_only_keeps_vision_modules_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _build_model(monkeypatch)

    assert model.vision_tower is None
    assert model.multimodal_embedder is None

    with pytest.raises(RuntimeError, match="vision tower is disabled"):
        model.get_image_feature([])


@pytest.mark.skipif(
    current_platform().is_nvidia
    and current_platform().arch_version < ArchVersion(10, 0),
    reason="NVFP4 expert dispatch requires Blackwell on NVIDIA",
)
def test_minimax_m3_mxfp8_nvfp4_quant_dispatch_and_expert_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tokenspeed.runtime.layers.dense import Fp8LinearMethod
    from tokenspeed.runtime.layers.quantization.mxfp8_nvfp4 import (
        Mxfp8Nvfp4Config,
        preprocess_mxfp8_nvfp4_weights,
    )

    hf_quant_config = {
        "quant_method": "mxfp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [1, 32],
        "moe_quant_algo": "NVFP4",
        "moe_quant_format": "nvfp4-pack-quantized",
        "group_size": 16,
    }
    assert (
        Mxfp8Nvfp4Config.override_quantization_method(hf_quant_config, None)
        == "mxfp8_nvfp4"
    )
    quant_config = Mxfp8Nvfp4Config.from_config(hf_quant_config)
    config = _tiny_config()
    config.text_config.intermediate_size = 256
    model = _build_model(monkeypatch, quant_config=quant_config, config=config)
    layer = model.model.layers[3]
    assert isinstance(layer.self_attn.qkv_proj.quant_method, Fp8LinearMethod)
    assert isinstance(
        layer.mlp.shared_experts.gate_up_proj.quant_method, Fp8LinearMethod
    )
    assert layer.mlp.experts._quant_kind == "nvfp4"
    if torch.version.hip:
        assert (
            layer.mlp.experts.plan["apply_kernel_name"]
            == "gluon_mxfp8_precomputed_moe_apply_gfx950"
        )

    # compressed-tensors global scales are multipliers; the runtime loads
    # their reciprocals under the ModelOpt names.
    expert = "language_model.model.layers.3.block_sparse_moe.experts.0.w1"
    renamed = dict(
        preprocess_mxfp8_nvfp4_weights(
            [
                (f"{expert}.weight_packed", torch.zeros(4, 8, dtype=torch.uint8)),
                (f"{expert}.weight_global_scale", torch.tensor([4.0])),
                (f"{expert}.input_global_scale", torch.tensor([0.5])),
            ],
            quant_config,
        )
    )
    assert renamed.keys() == {
        f"{expert}.weight",
        f"{expert}.weight_scale_2",
        f"{expert}.input_scale",
    }
    assert renamed[f"{expert}.weight_scale_2"].item() == 0.25
    assert renamed[f"{expert}.input_scale"].item() == 2.0


@pytest.mark.parametrize(
    "vendor,arch,backend,accepted",
    [
        ("amd", (9, 5), "auto", True),
        ("amd", (9, 5), "gluon", True),
        ("amd", (9, 4), "auto", False),
        ("amd", (12, 5), "auto", False),
        ("amd", (9, 5), "flashinfer_trtllm", False),
        ("nvidia", (9, 0), "auto", False),
        ("nvidia", (9, 0), "flashinfer_trtllm", False),
        ("nvidia", (9, 0), "gluon", False),
        ("nvidia", (10, 0), "gluon", False),
    ],
)
def test_mxfp8_nvfp4_provider_hardware_admission(
    monkeypatch, tmp_path, vendor, arch, backend, accepted
):
    from dataclasses import replace

    from tokenspeed_kernel.platform import ArchVersion, Platform, current_platform
    from tokenspeed_kernel.registry import KernelRegistry
    from tokenspeed_kernel.selection import NoKernelFoundError

    from tokenspeed.runtime.configs.load_config import LoadConfig
    from tokenspeed.runtime.configs.model_config import ModelConfig
    from tokenspeed.runtime.layers.moe import utils as moe_utils
    from tokenspeed.runtime.model_loader.loader import _get_quantization_config

    # Exercise the in-tree provider even for rejected hardware configurations.
    # Model construction uses meta tensors; no expert kernels are run.
    config = _tiny_config()
    config.text_config.intermediate_size = 256
    config.architectures = ["MiniMaxM3SparseForConditionalGeneration"]
    config.quantization_config = {
        "quant_method": "mxfp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [1, 32],
        "moe_quant_algo": "NVFP4",
        "moe_quant_format": "nvfp4-pack-quantized",
        "group_size": 16,
    }
    config.save_pretrained(tmp_path)
    args = ServerArgs(model=str(tmp_path), device="cpu", dtype="bfloat16")
    model_config = ModelConfig(
        model_path=str(tmp_path),
        model_override_args="{}",
        dtype="bfloat16",
        server_args=args,
    )
    monkeypatch.setattr(moe_utils, "MOE_BACKEND", moe_utils.MoeBackend(backend))
    original = current_platform()
    registry = KernelRegistry.get()
    try:
        # Substitute only hardware discovery. Exercise the real loader,
        # model constructor and registry, with meta tensors instead of weights.
        Platform.override(
            replace(original, vendor=vendor, arch_version=ArchVersion(*arch))
        )
        registry.clear_cache()
        quant_config = _get_quantization_config(model_config, LoadConfig())
        if accepted:
            model = _build_model(monkeypatch, quant_config=quant_config, config=config)
            assert model.model.layers[3].mlp.experts.plan["apply_kernel_name"] == (
                "gluon_mxfp8_precomputed_moe_apply_gfx950"
            )
        else:
            with pytest.raises(NoKernelFoundError, match="moe.*apply"):
                _build_model(monkeypatch, quant_config=quant_config, config=config)
    finally:
        Platform.override(original)
        registry.clear_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for norm/RoPE")
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@torch.inference_mode()
def test_minimax_indexer_shards_and_replicas_match_full_heads(tp):
    from tokenspeed.runtime.models.minimax_m3 import MiniMaxM3Indexer

    torch.manual_seed(1847)
    config = _tiny_config().text_config
    heads, width = config.index_n_heads, config.index_head_dim

    def build_indexer(rank, world_size):
        with torch.device("cuda"):
            indexer = MiniMaxM3Indexer(
                config,
                Mapping(rank=rank, world_size=world_size, attn_tp_size=world_size),
            )
        # Only model weights take BF16; RoPE tables must stay FP32.
        indexer.q_norm.bfloat16()
        indexer.k_norm.bfloat16()
        return indexer

    reference = build_indexer(0, 1)
    positions = torch.tensor([0, 1, 7, 33], device="cuda")
    query = torch.randn(4, heads * width, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(4, width, device="cuda", dtype=torch.bfloat16)
    expected_q, expected_k = reference(positions, query.clone(), key.clone())
    local_heads = max(1, heads // tp)
    replicas = max(1, tp // heads)
    for rank in range(tp):
        indexer = build_indexer(rank, tp)
        first_head = (rank // replicas) * local_heads
        local_query = (
            query.view(4, heads, width)[:, first_head : first_head + local_heads]
            .reshape(4, -1)
            .contiguous()
        )
        actual_q, actual_k = indexer(positions, local_query.clone(), key.clone())
        torch.testing.assert_close(
            actual_q,
            expected_q[:, first_head : first_head + local_heads],
            rtol=0.01,
            atol=0.01,
        )
        torch.testing.assert_close(actual_k, expected_k, rtol=0.01, atol=0.01)


def test_minimax_indexer_rejects_invalid_head_partition():
    from tokenspeed.runtime.models.minimax_m3 import MiniMaxM3Indexer

    with pytest.raises(ValueError, match="num_attention_heads"):
        MiniMaxM3Indexer(
            _tiny_config().text_config,
            Mapping(rank=0, world_size=3, attn_tp_size=3),
        )


def test_minimax_m3_dspark_draft_layout_and_checkpoint_names() -> None:
    from tokenspeed.runtime.models.minimax_m3_dspark import DSparkMiniMaxDraftModel

    config = MiniMaxM3VLTextConfig(
        vocab_size=96,
        hidden_size=64,
        dense_intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rotary_dim=8,
        max_position_embeddings=256,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000,
            "partial_rotary_factor": 0.5,
        },
        layer_types=["sliding_attention"],
        sliding_window=32,
        dflash_config={"target_layer_ids": [1, 3], "block_size": 7},
        dspark_config={"markov_rank": 8, "markov_head_type": "vanilla"},
    )
    model = DSparkMiniMaxDraftModel(config, Mapping(rank=0, world_size=1))
    attn = model.layers[0].self_attn

    # Checkpoint names nest the draft under the target; the loader strips the
    # nesting, folds k_proj into the fused qkv, renames final_norm to norm, and
    # skips the unused confidence head.
    k_proj = torch.randn(32, 64)
    final_norm = torch.randn(64)
    model.load_weights(
        [
            (
                "language_model.model.dspark.layers.0.decoder_layer."
                "self_attn.k_proj.weight",
                k_proj,
            ),
            ("language_model.model.dspark.final_norm.weight", final_norm),
            ("language_model.model.dspark.confidence_head.proj.weight", torch.ones(1)),
        ]
    )
    torch.testing.assert_close(attn.qkv_proj.weight[64:96], k_proj, atol=0, rtol=0)
    torch.testing.assert_close(model.norm.weight, final_norm, atol=0, rtol=0)


@pytest.mark.parametrize("index_cache_dtype", [None, "bfloat16", "nvfp4", "mxfp4"])
def test_msa_index_cache_config_and_byte_budget(index_cache_dtype):
    from tokenspeed.runtime.layers.attention.configs.msa import MSAConfig
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.ordinary import (
        index_k_field,
    )

    model = _msa_model_config()
    args = _msa_server_args(msa_index_cache_dtype=index_cache_dtype)
    if index_cache_dtype == "mxfp4":
        from tokenspeed_kernel.platform import current_platform

        if not current_platform().is_cdna4:
            with pytest.raises(ValueError, match="registered store and decode kernels"):
                MSAConfig.generate(args, model)
            return
    config = MSAConfig.generate(args, model)
    spec = config.component(MSAConfig)
    field = index_k_field(config, 128, min(spec.sparse_layer_ids))
    baseline = MSAConfig.generate(_msa_server_args(), model)
    baseline_spec = baseline.component(MSAConfig)
    if index_cache_dtype in ("nvfp4", "mxfp4"):
        row_bytes = 72 if index_cache_dtype == "nvfp4" else 68
        assert field.dtype == "uint8"
        assert field.shape == (128, row_bytes)
        layers = len(spec.compute_layer_types)
        dense_index_bytes = (256 * len(spec.sparse_layer_ids) + layers - 1) // layers
        packed_index_bytes = (
            row_bytes * len(spec.sparse_layer_ids) + layers - 1
        ) // layers
        assert (
            spec.cache_cell_size(config)
            == baseline_spec.cache_cell_size(baseline)
            - dense_index_bytes
            + packed_index_bytes
        )
    else:
        assert field.dtype == "bfloat16"
        assert field.shape == (128, 128)
        assert spec.cache_cell_size(config) == baseline_spec.cache_cell_size(baseline)


@pytest.mark.parametrize("cache_format", ["nvfp4", "mxfp4"])
def test_msa_index_cache_rejects_invalid_or_bitwise_precision(cache_format):
    from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
    from tokenspeed.runtime.layers.attention.configs.msa import MSAConfig

    model = _msa_model_config()
    with pytest.raises(ValueError, match="Unsupported MSA index cache dtype"):
        MSAConfig.generate(_msa_server_args(msa_index_cache_dtype="int8"), model)
    for numerics in BITWISE_ENVELOPES:
        with pytest.raises(ValueError, match="bitwise"):
            MSAConfig.generate(
                _msa_server_args(msa_index_cache_dtype=cache_format, numerics=numerics),
                model,
            )


def test_msa_index_cache_option_rejects_other_attention_families():
    from tokenspeed.runtime.configs.model_config import refuse_untaken_index_k_format

    config = _tiny_config()
    config.architectures = ["MiniMaxM3SparseForConditionalGeneration"]
    family = _resolve_attention_family(config, config.text_config)
    args = ServerArgs(model="x", msa_index_cache_dtype="nvfp4")
    refuse_untaken_index_k_format(family, config.architectures[0], args)
    with pytest.raises(ValueError, match="applies only to MiniMax"):
        refuse_untaken_index_k_format(None, "OtherForCausalLM", args)
