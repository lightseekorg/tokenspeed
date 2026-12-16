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

"""Ready peers must agree on the effective numerical kernel selection."""

import json
import sys
from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path
from test.runtime.distributed.test_pd_host_peer import _kv_args

import pytest
import torch
from tokenspeed_kernel.selection import kernel_override
from transformers import Qwen3Config

from tokenspeed.runtime.configs.model_config import ModelConfig, configure_mha_attention
from tokenspeed.runtime.configs.model_profile import ModelProfile
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.layers.attention.backends.paged.mha import MHAAttnBackend
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
from tokenspeed.runtime.pd import factory, host_peer
from tokenspeed.runtime.pd.decode_ready import _RankPolicy, _replica_identity
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend
from tokenspeed.runtime.utils.server_args import ServerArgs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, suite="runtime-1gpu")


def cpu_attention(args, model, backend_type):
    text = model.hf_text_config
    spec = MHAConfig(
        backend_name=args.attention_backend,
        num_attention_heads=text.num_attention_heads,
        num_kv_heads=text.num_key_value_heads,
        head_dim=text.head_dim,
        attn_tp_size=1,
    )
    config = AttnConfig(
        components=(spec,),
        device="cpu",
        dtype=model.dtype,
        kv_cache_dtype=model.dtype,
        kv_cache_quant_method="none",
        kv_cache_mxfp8=False,
        kernel_page_size=16,
        context_len=1024,
        max_bs=2,
        max_resident_requests=2,
    )
    return backend_type(config, spec, kernel_page_size=16)


def cpu_model_modules():
    from tokenspeed.runtime.layers.paged_attention import PagedAttention

    return torch.nn.ModuleList(
        [
            PagedAttention(
                4,
                64,
                64**-0.5,
                4,
                0,
                rotary_emb=None,
                qk_norm=None,
            )
        ]
    )


@dataclass
class CPUExecutor:
    # Only the GPU arena and network registration are absent; state and policy
    # are the real classes used by the builder.
    runtime_states: RuntimeStates
    sampling_backend: GreedySamplingBackend
    attn_backend: MHAAttnBackend
    model_module: torch.nn.Module
    attention_arch: object
    token_to_kv_pool: None = None

    def ready_decode_model_numerics(self):
        from tokenspeed_kernel.ops.attention.prologue import HeadKVCache, LatentKVCache

        from tokenspeed.runtime.configs.model_config import AttentionArch
        from tokenspeed.runtime.execution.numerical_choices import (
            collect_model_decode_numerics,
        )

        def target(layer_id):
            slots = torch.empty(0, dtype=torch.int32)
            if self.attention_arch in (AttentionArch.MLA, AttentionArch.DSA):
                return LatentKVCache(
                    torch.empty(1, 16, 96, dtype=self.attn_backend.dtype),
                    slots=slots,
                    sanitize=False,
                    write_mask=None,
                )
            return HeadKVCache(
                torch.empty(1, 16, 4, 64, dtype=self.attn_backend.dtype),
                torch.empty(1, 16, 4, 64, dtype=self.attn_backend.dtype),
                scales=None,
                slots=slots,
            )

        return collect_model_decode_numerics(
            self.model_module,
            dtype=self.attn_backend.dtype,
            cache_target=target,
            max_bs=2,
        )

    def slot_state_exporters(self):
        return (
            self.runtime_states,
            self.sampling_backend,
            *self.attn_backend.slot_state_exporters(),
        )


@dataclass
class CPUReadyPeer:
    args: ServerArgs
    model: ModelConfig
    executor: CPUExecutor
    backend_type: type[MHAAttnBackend]
    draft_model: ModelConfig | None = None

    def __call__(self, selection):
        selected = replace(self.args, logits_gemm_override=selection)
        selected.mapping.rank = 0
        return host_peer.build_host_peer(
            selected,
            replace(
                self.executor,
                attn_backend=cpu_attention(selected, self.model, self.backend_type),
            ),
            cache_fields_by_stage=(),
            producer_fields_by_step=(),
            logical_plan=None,
            model_config=self.model,
            draft_model_config=self.draft_model,
            gpu_id=0,
            global_rank=0,
            outbox=None,
        )


@pytest.fixture
def build_peer(tmp_path, monkeypatch):
    model_path = tmp_path / "model"
    Qwen3Config(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=64,
        architectures=["Qwen3ForCausalLM"],
    ).save_pretrained(model_path)
    pool = tmp_path / "pool.json"
    pool.write_text(
        json.dumps(
            dict(
                version=1,
                control_port=29001,
                peers=[["127.0.0.1", 29002]],
                max_transfer_bytes=1048576,
                max_write_tasks=8,
                max_pending_requests=16,
                max_pending_bytes=1048576,
                max_admission_sessions=16,
                max_admission_session_bytes=1048576,
                request_timeout_ms=2000,
                local_preference_ms=0,
            )
        )
    )
    args = ServerArgs(
        model=str(model_path),
        disaggregation_mode="decode",
        decode_consumption="peer",
        decode_retraction_policy="disabled",
        decode_ready_config=str(pool),
    )
    model = ModelConfig(str(model_path), server_args=args, model_override_args="{}")
    executor = CPUExecutor(
        RuntimeStates(
            req_pool_size=2,
            input_vocab_size=256,
            vocab_size=256,
            output_length=1,
            device="cpu",
        ),
        GreedySamplingBackend(
            SamplingBackendConfig(
                synthetic_acceptance_length=None,
                enable_speculative_sampling=False,
                enable_packed_verify=False,
                sampling_stream="per-request",
                logprob_order="torch",
                max_req_pool_size=2,
                vocab_size=256,
                device="cpu",
            )
        ),
        cpu_attention(args, model, MHAAttnBackend),
        cpu_model_modules(),
        model.attention_arch,
    )
    monkeypatch.setenv("TOKENSPEED_DECODE_READY_CONTROL_KEY", "00" * 32)
    monkeypatch.delenv("TOKENSPEED_KERNEL_OVERRIDE_GEMM_MM", raising=False)
    monkeypatch.setattr(factory, "get_kv_args", lambda *a, **kw: _kv_args(0))
    monkeypatch.setattr(host_peer, "get_local_ip_by_remote", lambda: "127.0.0.1")
    monkeypatch.setattr(
        host_peer, "mooncake_library", lambda: "not-loaded-network-library"
    )

    return CPUReadyPeer(args, model, executor, MHAAttnBackend)


def policies(first, second):
    a = _RankPolicy(
        leader=0,
        identity="replica",
        retraction="none",
        pool=first.role_settings.ready_pool,
        fingerprint=first.role_settings.ready_fingerprint,
        key_digest=b"key",
        idle_timeout_s=100,
        execution_slots=2,
        resident_slots=2,
        rank=0,
        endpoint=("127.0.0.1", 29001),
    )
    return [a, replace(a, rank=1, fingerprint=second.role_settings.ready_fingerprint)]


def test_same_effective_selection_can_join(build_peer):
    first, second = build_peer(None), build_peer(None)
    assert (
        first.role_settings.ready_fingerprint == second.role_settings.ready_fingerprint
    )
    assert _replica_identity(policies(first, second), 0) == "replica"


@pytest.mark.parametrize("plugin_stage", ["target", "draft"])
def test_plugin_runtime_policy_cannot_join_checkpoint_owned_policy(
    build_peer, plugin_stage
):
    @dataclass(frozen=True)
    class RuntimePolicy:
        precision: str = "native"

    checkpoint_owned = build_peer(None)
    if plugin_stage == "target":
        build_peer.model.runtime_config = RuntimePolicy()
    else:
        build_peer.draft_model = copy(build_peer.model)
        build_peer.draft_model.runtime_config = RuntimePolicy()
    plugin_owned = build_peer(None)
    with pytest.raises(ValueError, match="capabilities differ"):
        _replica_identity(policies(checkpoint_owned, plugin_owned), 0)


def test_different_scoped_selection_cannot_join(build_peer):
    first, second = build_peer(None), build_peer("torch_mm")
    assert (
        first.role_settings.ready_fingerprint != second.role_settings.ready_fingerprint
    )
    with pytest.raises(ValueError, match="capabilities differ"):
        _replica_identity(policies(first, second), 0)


def test_different_global_selection_cannot_join(build_peer):
    first = build_peer(None)
    with kernel_override("gemm", "mm", "torch_mm"):
        second = build_peer(None)
    assert (
        first.role_settings.ready_fingerprint != second.role_settings.ready_fingerprint
    )
    with pytest.raises(ValueError, match="capabilities differ"):
        _replica_identity(policies(first, second), 0)


def test_same_global_selection_from_environment_or_context_can_join(
    build_peer, monkeypatch
):
    with kernel_override("gemm", "mm", "torch_mm"):
        first = build_peer(None)
    monkeypatch.setenv("TOKENSPEED_KERNEL_OVERRIDE_GEMM_MM", "torch_mm")
    second = build_peer(None)
    assert (
        first.role_settings.ready_fingerprint == second.role_settings.ready_fingerprint
    )
    assert _replica_identity(policies(first, second), 0) == "replica"


@pytest.mark.parametrize("key", ["_name_or_path", "transformers_version"])
def test_noncomputational_hf_metadata_does_not_split_the_same_checkpoint(
    build_peer, key
):
    first = build_peer(None)
    build_peer.model.hf_config.update({key: "replica-local-metadata"})
    second = build_peer(None)
    assert _replica_identity(policies(first, second), 0) == "replica"


def test_actual_attention_geometry_still_separates_ready_peers(build_peer):
    first = build_peer(None)
    build_peer.model.hf_config.num_key_value_heads = 2
    second = build_peer(None)
    with pytest.raises(ValueError, match="capabilities differ"):
        _replica_identity(policies(first, second), 0)


def test_token_history_uses_the_existing_remote_prefill_seed_contract(build_peer):
    profile = ModelProfile(
        configure_attention=configure_mha_attention,
        cache_family="mha",
        linear_attention=None,
        default_attention_backend=None,
        request_token_history=True,
        is_multimodal=False,
        tokenizer_kwargs={},
        attention_instances_per_layer=1,
        numerics_envelopes=frozenset({"auto"}),
        create_attention_config=None,
    )
    build_peer.model.model_profile = replace(profile, request_token_history=True)
    build_peer.executor.runtime_states.init_request_token_history(64)
    peer = build_peer(None)
    assert peer.role_settings.ready_fingerprint


def test_token_history_policy_is_a_compatibility_fact(build_peer):
    first = build_peer(None)
    profile = ModelProfile(
        configure_attention=configure_mha_attention,
        cache_family="mha",
        linear_attention=None,
        default_attention_backend=None,
        request_token_history=True,
        is_multimodal=False,
        tokenizer_kwargs={},
        attention_instances_per_layer=1,
        numerics_envelopes=frozenset({"auto"}),
        create_attention_config=None,
    )
    build_peer.model.model_profile = replace(profile, request_token_history=True)
    build_peer.executor.runtime_states.init_request_token_history(64)
    second = build_peer(None)
    with pytest.raises(ValueError, match="capabilities differ"):
        _replica_identity(policies(first, second), 0)


def test_history_contract_requires_the_actual_runtime_storage(build_peer):
    build_peer.executor.runtime_states.init_request_token_history(64)
    with pytest.raises(ValueError, match="token-history storage"):
        build_peer(None)


def test_different_attention_implementations_cannot_share_ready(build_peer):
    first = replace(build_peer, args=replace(build_peer.args, attention_backend="fa3"))(
        None
    )
    second = replace(
        build_peer, args=replace(build_peer.args, attention_backend="fa4")
    )(None)
    with pytest.raises(ValueError, match="capabilities differ"):
        _replica_identity(policies(first, second), 0)


def test_default_and_explicit_default_attention_are_equivalent(build_peer):
    first = replace(build_peer, args=replace(build_peer.args, attention_backend=None))(
        None
    )
    second = replace(
        build_peer, args=replace(build_peer.args, attention_backend="mha")
    )(None)
    assert _replica_identity(policies(first, second), 0) == "replica"


def test_same_registry_override_wins_over_different_attention_hints(build_peer):
    with kernel_override("attention", "mha_decode_with_kvcache", "fa3"):
        first = replace(
            build_peer, args=replace(build_peer.args, attention_backend="fa3")
        )(None)
        second = replace(
            build_peer, args=replace(build_peer.args, attention_backend="fa4")
        )(None)
        assert _replica_identity(policies(first, second), 0) == "replica"


@pytest.mark.parametrize(
    "operation",
    ["mla_decode_with_kvcache", "mla_decode_projected_value", "mla_project_value"],
)
def test_mla_reports_its_actual_registry_override(operation):
    import torch

    from tokenspeed.runtime.layers.attention.backends.paged.mla import MLAAttnBackend
    from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig

    spec = MLAConfig(
        backend_name="mla",
        num_attention_heads=4,
        num_kv_heads=1,
        head_dim=96,
        attn_tp_size=1,
        kv_lora_rank=64,
        qk_nope_head_dim=64,
        qk_rope_head_dim=32,
        v_head_dim=64,
        scaling=96**-0.5,
        kv_cache_dim=96,
    )
    config = AttnConfig(
        components=(spec,),
        device="cpu",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        kv_cache_mxfp8=False,
        kernel_page_size=16,
        context_len=1024,
        max_bs=2,
        max_resident_requests=2,
    )
    backend = MLAAttnBackend(config, spec, kernel_page_size=16)
    original = backend.ready_decode_kernel_choices()
    with kernel_override("attention", operation, "triton"):
        selected = backend.ready_decode_kernel_choices()
    assert selected != original
    assert dict(selected)[operation] == "override:triton"
    assert backend.ready_decode_kernel_choices() == original


def test_different_prologue_rounding_cannot_share_ready(build_peer):
    with kernel_override("attention", "gqa_prologue", "triton"):
        first = build_peer(None)
    with kernel_override("attention", "gqa_prologue", "composite"):
        second = build_peer(None)
    with pytest.raises(ValueError, match="capabilities differ"):
        _replica_identity(policies(first, second), 0)


def test_qsa_reports_its_sparse_core_instead_of_unused_mha(build_peer):
    from tokenspeed.runtime.layers.attention.backends.paged.qsa import QSAAttnBackend

    backend = cpu_attention(build_peer.args, build_peer.model, QSAAttnBackend)
    original = backend.ready_decode_kernel_choices()
    with kernel_override("attention", "qsa_sparse_attention", "triton"):
        sparse = backend.ready_decode_kernel_choices()
    assert sparse != original
    with kernel_override("attention", "mha_decode_with_kvcache", "unused"):
        assert backend.ready_decode_kernel_choices() == original


def test_gdn_reports_its_single_token_recurrent_core():
    from test.runtime.test_gdn_state_paging import _mamba_config_pair

    import torch

    from tokenspeed.runtime.layers.attention.backends.state.gdn import GdnAttnBackend

    config, spec = _mamba_config_pair(
        torch, heads=2, head_dim=128, max_bs=2, device="cpu"
    )
    backend = GdnAttnBackend(
        config,
        spec,
        writes_state_checkpoints_in_forward=True,
        defer_recurrent_state=False,
    )
    original = backend.ready_decode_kernel_choices()
    with kernel_override("attention", "gdn_decode_step", "triton"):
        assert backend.ready_decode_kernel_choices() != original
    assert backend.ready_decode_kernel_choices() == original


@pytest.mark.parametrize(
    "operation",
    [
        "dsv41_index_topk",
    ],
)
def test_deepseek_reports_reachable_first_decode_operators(operation):
    from test.runtime.test_deepseek_v41_cache import _config

    from tokenspeed.runtime.layers.attention.backends.specific.deepseek_v41 import (
        DeepseekV41AttentionBackend,
    )
    from tokenspeed.runtime.layers.attention.configs.deepseek_v41 import (
        DeepseekV41Config,
    )

    config = _config("cpu")
    backend = DeepseekV41AttentionBackend(config, config.component(DeepseekV41Config))
    original = backend.ready_decode_kernel_choices()
    with kernel_override("attention", operation, "triton"):
        assert backend.ready_decode_kernel_choices() != original
    assert backend.ready_decode_kernel_choices() == original


def test_composite_prologue_tracks_only_its_active_head_steps(build_peer):
    from tokenspeed_kernel.ops.attention.prologue import HeadNorm

    head = build_peer.executor.model_module[0]
    head.qk_norm = HeadNorm(
        q_weight=torch.ones(64),
        k_weight=torch.ones(64),
        weight_offset=0.0,
        eps=1e-6,
        round_before_rope=False,
        batch_invariant=False,
    )
    with kernel_override("attention", "gqa_prologue", "composite"):
        with kernel_override("layernorm", "qk_rmsnorm", "triton"):
            first = build_peer(None)
        with kernel_override("layernorm", "qk_rmsnorm", "gluon"):
            second = build_peer(None)
        with pytest.raises(ValueError, match="capabilities differ"):
            _replica_identity(policies(first, second), 0)
    with kernel_override("attention", "gqa_prologue", "triton"):
        with kernel_override("layernorm", "qk_rmsnorm", "triton"):
            first = build_peer(None)
        with kernel_override("layernorm", "qk_rmsnorm", "unused"):
            second = build_peer(None)
        assert _replica_identity(policies(first, second), 0) == "replica"


def test_prefill_only_selection_does_not_split_decode_peers(build_peer):
    first = build_peer(None)
    with kernel_override("attention", "mha_extend_with_kvcache", "unused"):
        second = build_peer(None)
    assert _replica_identity(policies(first, second), 0) == "replica"


def cpu_qsa_indexer():
    from transformers import PretrainedConfig

    from tokenspeed.runtime.layers.attention.qsa.indexer import QSAIndexer
    from tokenspeed.runtime.layers.rotary_embedding import RotaryEmbedding

    config = PretrainedConfig(
        hidden_size=64,
        indexer_n_heads=1,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=512,
        indexer_compress_ratio=1,
        rms_norm_eps=1e-6,
    )
    rotary = RotaryEmbedding(64, 64, 16, 10000, True, torch.float32)
    return QSAIndexer(config, 0, None, "indexer", rotary)


@pytest.mark.parametrize(
    "operation,path",
    [
        ("qsa_block_topk_stream", "stream"),
        ("qsa_block_scores", "logits"),
        ("qsa_block_topk_select", "logits"),
    ],
)
def test_model_owned_qsa_selector_is_part_of_ready_identity(
    build_peer, monkeypatch, operation, path
):
    build_peer.executor.model_module.append(cpu_qsa_indexer())
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH", path)
    first = build_peer(None)
    with kernel_override("attention", operation, "triton"):
        second = build_peer(None)
    with pytest.raises(ValueError, match="capabilities differ"):
        _replica_identity(policies(first, second), 0)


def test_explicit_qsa_stream_ignores_unreachable_logits_configuration(
    build_peer, monkeypatch
):
    build_peer.executor.model_module.append(cpu_qsa_indexer())
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH", "stream")
    first = build_peer(None)
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB", "1")
    with kernel_override("attention", "qsa_block_scores", "unused"):
        second = build_peer(None)
    assert _replica_identity(policies(first, second), 0) == "replica"


def test_qsa_auto_threshold_and_explicit_path_change_identity(build_peer, monkeypatch):
    build_peer.executor.model_module.append(cpu_qsa_indexer())
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH", "auto")
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB", "256")
    first = build_peer(None)
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB", "1")
    second = build_peer(None)
    with pytest.raises(ValueError, match="capabilities differ"):
        _replica_identity(policies(first, second), 0)
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH", "logits")
    third = build_peer(None)
    with pytest.raises(ValueError, match="capabilities differ"):
        _replica_identity(policies(second, third), 0)


def test_model_owned_dsa_topk_participates_in_ready_identity(build_peer):
    from tokenspeed.runtime.models.glm5 import GlmDsaSparseAttentionMixin

    class CPUIndexer(torch.nn.Module, GlmDsaSparseAttentionMixin):
        # Use the real policy mixin without allocating a GPU model's weights.
        def __init__(self):
            super().__init__()

    build_peer.executor.model_module.append(CPUIndexer())
    first = build_peer(None)
    with kernel_override("attention", "dsa_decode_topk", "deep_gemm"):
        second = build_peer(None)
    with pytest.raises(ValueError, match="capabilities differ"):
        _replica_identity(policies(first, second), 0)


@pytest.mark.parametrize("kind", ["dots", "glm"])
def test_independent_dsa_indexer_rope_cannot_hide_behind_fused_main_prologue(
    build_peer, kind
):
    from transformers import PretrainedConfig

    from tokenspeed.runtime.layers.rotary_embedding import RotaryEmbedding
    from tokenspeed.runtime.models.dots3_note import Dots3NoteIndexer
    from tokenspeed.runtime.models.glm5 import GlmDsaIndexer

    config = PretrainedConfig(
        hidden_size=64,
        q_lora_rank=32,
        index_n_heads=1,
        index_head_dim=64,
        qk_rope_head_dim=64,
        index_topk=8,
    )
    with torch.device("cpu"):
        if kind == "dots":
            indexer = Dots3NoteIndexer(
                config,
                RotaryEmbedding(64, 64, 16, 10000, True, torch.float32),
                None,
                "indexer",
            )
        else:
            indexer = GlmDsaIndexer(config, 64, 32, 64, 10000, None, 16)
    build_peer.executor.model_module.append(indexer)
    with kernel_override("attention", "gqa_prologue", "triton"):
        first = build_peer(None)
        with kernel_override("embedding", "rope", "triton"):
            second = build_peer(None)
    with pytest.raises(ValueError, match="capabilities differ"):
        _replica_identity(policies(first, second), 0)


def test_default_fused_prologue_ignores_unused_composite_norm(build_peer):
    from tokenspeed_kernel.ops.attention.prologue import HeadNorm

    build_peer.executor.model_module[0].qk_norm = HeadNorm(
        torch.ones(64),
        torch.ones(64),
        0.0,
        1e-6,
        round_before_rope=False,
        batch_invariant=False,
    )
    first = build_peer(None)
    with kernel_override("layernorm", "qk_rmsnorm", "unused"):
        second = build_peer(None)
    assert _replica_identity(policies(first, second), 0) == "replica"


def test_native_latent_composite_ignores_fp8_only_rope(build_peer):
    from tokenspeed.runtime.configs.model_config import AttentionArch

    build_peer.executor.attention_arch = AttentionArch.MLA
    with kernel_override("attention", "mla_prologue", "composite"):
        first = build_peer(None)
        with kernel_override("embedding", "rope_mla", "unused"):
            second = build_peer(None)
    assert _replica_identity(policies(first, second), 0) == "replica"


def cpu_mla_backend(backend_name):
    import torch

    from tokenspeed.runtime.layers.attention.backends.paged.mla import MLAAttnBackend
    from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig

    spec = MLAConfig(
        backend_name=backend_name,
        num_attention_heads=4,
        num_kv_heads=1,
        head_dim=96,
        attn_tp_size=1,
        kv_lora_rank=64,
        qk_nope_head_dim=64,
        qk_rope_head_dim=32,
        v_head_dim=64,
        scaling=96**-0.5,
        kv_cache_dim=96,
    )
    config = AttnConfig(
        components=(spec,),
        device="cpu",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        kv_cache_mxfp8=False,
        kernel_page_size=16,
        context_len=1024,
        max_bs=2,
        max_resident_requests=2,
    )
    backend = MLAAttnBackend(config, spec, kernel_page_size=16)
    return backend


def test_standalone_mla_projection_does_not_inherit_core_hint():
    with kernel_override("attention", "mla_decode_with_kvcache", "triton"):
        with kernel_override("attention", "mla_decode_projected_value", "triton"):
            automatic = cpu_mla_backend("mla").ready_decode_kernel_choices()
            restricted = cpu_mla_backend("gluon").ready_decode_kernel_choices()
    assert automatic == restricted


def test_plain_deepseek_ignores_unprepared_fused_attention(build_peer):
    from test.runtime.test_deepseek_v41_cache import _config as backend_config
    from test.runtime.test_deepseek_v41_engram import _mapping
    from test.runtime.test_deepseek_v41_model import _config

    from tokenspeed.runtime.layers.attention.backends.specific.deepseek_v41 import (
        DeepseekV41AttentionBackend,
    )
    from tokenspeed.runtime.layers.attention.configs.deepseek_v41 import (
        DeepseekV41Config,
    )
    from tokenspeed.runtime.models.deepseek_v41 import DeepseekV41Attention

    config = _config()
    with torch.device("cpu"):
        attention = DeepseekV41Attention(
            config,
            _mapping(0, 1, 1),
            1,
            config.num_hidden_layers,
            None,
            "layers.1.attn",
            aux_stream=None,
        )
    build_peer.executor.model_module.append(attention)
    ac = backend_config("cpu")
    backend = DeepseekV41AttentionBackend(ac, ac.component(DeepseekV41Config))

    def facts():
        return (
            backend.ready_decode_kernel_choices(),
            build_peer.executor.ready_decode_model_numerics(),
        )

    first = facts()
    with kernel_override("attention", "dsv41_selected_attention_fp8", "unused"):
        assert facts() == first
    with kernel_override("attention", "dsv41_selected_attention", "triton"):
        assert facts() != first


def test_qsa_peer_ignores_unused_ordinary_mha_producer_hint(build_peer):
    from tokenspeed.runtime.layers.attention.backends.paged.qsa import QSAAttnBackend

    qsa_peer = replace(build_peer, backend_type=QSAAttnBackend)
    first = qsa_peer(None)
    with kernel_override("attention", "mha_decode_with_kvcache", "unused"):
        second = qsa_peer(None)
    assert _replica_identity(policies(first, second), 0) == "replica"


def test_long_context_rotary_startup_metadata_needs_no_request_positions(build_peer):
    from tokenspeed.runtime.layers.rotary_embedding import (
        Phi3LongRoPEScaledRotaryEmbedding,
    )

    build_peer.executor.model_module[0].rotary_emb = Phi3LongRoPEScaledRotaryEmbedding(
        head_size=64,
        rotary_dim=64,
        max_position_embeddings=256,
        original_max_position_embeddings=128,
        base=10000,
        is_neox_style=True,
        short_factor=[1.0] * 32,
        long_factor=[2.0] * 32,
    )
    allocated_before = torch.cuda.memory_allocated()
    first = build_peer(None)
    second = build_peer(None)
    assert _replica_identity(policies(first, second), 0) == "replica"
    assert torch.cuda.memory_allocated() == allocated_before
