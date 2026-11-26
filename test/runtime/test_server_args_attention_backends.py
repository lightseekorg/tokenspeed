"""Regression tests for --attention-backend / --drafter-attention-backend names.

Guards against the bug where --drafter-attention-backend rejected valid main-model
backends (e.g. trtllm_mla) because its argparse `choices` was a narrower subset
of --attention-backend's. Both flags are now validated against one backend
registry after plugin discovery, so they accept exactly the same names.

Also covers the cache-producer identity the resolved names produce: the
helper-level resolution and the AttentionBuild fields the real builder exports
for L3 namespacing.
"""

import os
import sys

import pytest

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

import argparse
import json
import pickle
import tempfile
from types import SimpleNamespace
from unittest import mock

import torch
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.configs.model_config import AttentionArch, ModelConfig
from tokenspeed.runtime.layers.attention import registry
from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding
from tokenspeed.runtime.layers.attention.backends.state import kda
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig, resolve_dtype
from tokenspeed.runtime.layers.attention.configs.linear_attn import LinearAttnConfig
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
from tokenspeed.runtime.layers.attention.configs.msa import MSAConfig
from tokenspeed.runtime.layers.attention.registry import (
    _cache_backend_name,
    _get_default_backend_name,
)
from tokenspeed.runtime.utils.server_args import ServerArgs, prepare_server_args


class TestAttentionBackendChoices:
    def _build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        return parser

    def _action(self, parser: argparse.ArgumentParser, dest: str) -> argparse.Action:
        for action in parser._actions:
            if action.dest == dest:
                return action
        raise AssertionError(f"no action with dest={dest!r}")

    @pytest.mark.parametrize(
        ("flags", "enabled"),
        [
            ([], True),
            (["--qwen4-exp-flat-kv"], True),
            (["--no-qwen4-exp-flat-kv"], False),
            (["--qwen4-exp-flat-kv", "--no-qwen4-exp-flat-kv"], False),
            (["--no-qwen4-exp-flat-kv", "--qwen4-exp-flat-kv"], True),
        ],
    )
    def test_qwen4_exp_flat_kv_default_and_overrides(self, flags, enabled):
        args = prepare_server_args(["--model", "x", *flags])
        assert args.qwen4_exp_flat_kv is enabled

    def test_nvfp4_kv_cache_dtype_selects_packed_fp4(self):
        args = prepare_server_args(["--model", "x", "--kv-cache-dtype", "nvfp4"])
        assert resolve_dtype(args.kv_cache_dtype) is torch.float4_e2m1fn_x2

    def test_legacy_fp4_kv_cache_dtype_is_rejected(self):
        with pytest.raises(SystemExit):
            prepare_server_args(["--model", "x", "--kv-cache-dtype", "fp4_e2m1"])

    def test_attention_backend_accepts_trtllm_mla(self):
        args = self._build_parser().parse_args(
            ["--model", "x", "--attention-backend", "trtllm_mla"]
        )
        assert (args.attention_backend) == ("trtllm_mla")

    def test_attention_backend_accepts_mla(self):
        args = self._build_parser().parse_args(
            ["--model", "x", "--attention-backend", "mla"]
        )
        assert (args.attention_backend) == ("mla")

    def test_attention_backend_accepts_gluon(self):
        args = self._build_parser().parse_args(
            ["--model", "x", "--attention-backend", "gluon"]
        )
        assert (args.attention_backend) == ("gluon")

    def test_attention_backend_accepts_mha_kernel_solutions(self):
        for backend in ("fa3", "fa4", "triton", "flashinfer"):
            args = self._build_parser().parse_args(
                ["--model", "x", "--attention-backend", backend]
            )
            assert (args.attention_backend) == (backend)

    def test_attention_backend_uses_generic_mha_for_ascend(self):
        import tokenspeed.runtime.layers.attention.backends  # noqa: F401

        registry.validate_attention_backend_name("mha", flag="--attention-backend")
        for name in ("ascend_mha", "npu"):
            with pytest.raises((ValueError), match=("Unknown --attention-backend")):
                registry.validate_attention_backend_name(
                    name, flag="--attention-backend"
                )

    def test_drafter_attention_backend_accepts_trtllm_mla(self):
        """Regression: trtllm_mla must be accepted here too."""
        args = self._build_parser().parse_args(
            ["--model", "x", "--drafter-attention-backend", "trtllm_mla"]
        )
        assert (args.drafter_attention_backend) == ("trtllm_mla")

    def test_drafter_attention_backend_accepts_gluon(self):
        args = self._build_parser().parse_args(
            ["--model", "x", "--drafter-attention-backend", "gluon"]
        )
        assert (args.drafter_attention_backend) == ("gluon")

    def test_flags_defer_backend_names_to_the_registry(self):
        parser = self._build_parser()
        # Plugins register backends after argument parsing, so neither flag
        # may carry a closed argparse choice list.
        assert (self._action(parser, "attention_backend").choices) is None
        assert (self._action(parser, "drafter_attention_backend").choices) is None

    def test_invalid_backend_rejected_on_both_flags(self):
        import tokenspeed.runtime.layers.attention.backends  # noqa: F401

        for flag in ("--attention-backend", "--drafter-attention-backend"):
            registry.validate_attention_backend_name("mla", flag=flag)
            registry.validate_attention_backend_name(
                registry.HYBRID_LINEAR_ATTN_BACKEND, flag=flag
            )
            registry.validate_attention_backend_name(None, flag=flag)
            with pytest.raises((ValueError), match=(f"Unknown {flag} 'bogus'")):
                registry.validate_attention_backend_name("bogus", flag=flag)

    def test_kda_prefill_graph_uses_shared_args_not_worker_environment(self, subtests):
        spec = MHAConfig(
            num_attention_heads=4, num_kv_heads=4, head_dim=128, attn_tp_size=1
        )
        linear = LinearAttnConfig(
            num_k_heads=4,
            num_v_heads=4,
            head_k_dim=128,
            head_v_dim=128,
            conv_kernel_size=4,
            layer_ids=(0,),
            tp_size=1,
        )
        config = AttnConfig(
            device="cpu",
            dtype=torch.bfloat16,
            kv_cache_dtype=torch.bfloat16,
            kv_cache_quant_method="none",
            context_len=256,
            max_bs=4,
            max_resident_requests=4,
            components=(spec, linear),
        )
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(full_attention_layer_ids=[1]),
            attention_arch=AttentionArch.MLA,
        )
        for disabled in (False, True):
            argv = ["--model", "x"]
            if disabled:
                argv.append("--disable-kda-prefill-graph")
            shared_args = prepare_server_args(argv)
            assert (shared_args.disable_kda_prefill_graph) is (disabled)
            assert not (shared_args.disable_prefill_graph)
            assert not (shared_args.enforce_eager)
            # Simulate workers receiving the same serialized server arguments
            # despite conflicting legacy environment settings. Keep the real
            # KDA constructor so reintroducing a local env read fails this test.
            for worker_env in ("0", "1"):
                with (
                    subtests.test(disabled=disabled, worker_env=worker_env),
                    mock.patch.dict(
                        os.environ, {"TOKENSPEED_KDA_PREFILL_GRAPH": worker_env}
                    ),
                    mock.patch.object(
                        registry,
                        "_create_attn_backend_with_name",
                        return_value=SimpleNamespace(device="cpu"),
                    ),
                    mock.patch.object(
                        kda, "resolve_kda_backend", return_value="cutedsl_kda"
                    ),
                    mock.patch.object(registry, "is_qwen4_exp", return_value=False),
                ):
                    backend = registry._create_hybrid_linear_attn_backend(
                        pickle.loads(pickle.dumps(shared_args)),
                        model_config,
                        config,
                        pool=SimpleNamespace(state_group_by_layer={0: "state"}),
                        full_attn_backend_name="mla",
                        linear_attention="kda",
                    )
                    assert (backend.linear_attn_backend._prefill_graph_enabled) is (
                        not disabled
                    )
                    assert (backend.linear_attn_backend.kda_backend) == ("cutedsl_kda")

    def test_model_path_alias_sets_model(self):
        args = self._build_parser().parse_args(["--model-path", "x"])
        assert (args.model) == ("x")

    def test_prepare_server_args_accepts_model_path_alias(self):
        args = prepare_server_args(["--model-path", "x"])
        assert (args.model) == ("x")

    def test_defaults_to_mha_for_mha(self):
        assert (registry._get_default_backend_name(AttentionArch.MHA)) == ("mha")

    def test_mha_kernel_solution_backends_use_mha_backend(self):
        from tokenspeed.runtime.layers.attention.backends.paged.mha import (
            MHAAttnBackend,
        )

        for backend in ("mha", "fa3", "fa4", "triton", "flashinfer"):
            assert (registry._get_backend_cls(backend, AttentionArch.MHA)) is (
                MHAAttnBackend
            )

    def test_mla_backend_registered_for_mla(self):
        from tokenspeed.runtime.layers.attention.backends.paged.mla import (
            MLAAttnBackend,
        )

        assert (registry._get_backend_cls("mla", AttentionArch.MLA)) is (MLAAttnBackend)

    def test_gluon_backend_registered_for_mla(self):
        from tokenspeed.runtime.layers.attention.backends.paged.mla import (
            MLAAttnBackend,
        )

        assert (registry._get_backend_cls("gluon", AttentionArch.MLA)) is (
            MLAAttnBackend
        )

    def test_gluon_mla_backend_forces_gluon_kernel_solution(self):
        import torch

        from tokenspeed.runtime.layers.attention.backends.paged.mla import (
            MLAAttnBackend,
        )
        from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
        from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig

        spec = MLAConfig(
            backend_name="gluon",
            num_attention_heads=128,
            num_kv_heads=1,
            head_dim=576,
            attn_tp_size=8,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            kv_cache_dim=576,
            scaling=192**-0.5,
        )
        config = AttnConfig(
            device="cpu",
            dtype=torch.bfloat16,
            kv_cache_dtype=torch.float8_e4m3fn,
            kv_cache_quant_method="none",
            is_draft=True,
            speculative_num_draft_tokens=4,
            context_len=65536,
            kernel_page_size=64,
            max_bs=8,
            max_resident_requests=8,
            components=(spec,),
        )

        assert (MLAAttnBackend(config, spec, kernel_page_size=64).kernel_solution) == (
            "gluon"
        )

    def test_dsa_routes_dense_attention_by_platform(self, subtests):
        import dataclasses

        from tokenspeed.runtime.layers.attention.backends.paged import (
            dsa as dsa_backend,
        )
        from tokenspeed.runtime.layers.attention.configs.base import SoftmaxAttnConfig

        config = object()
        # The dense delegate interprets backend_name itself, so _make_dense_leaf
        # must hand it a spec cleared of the wrapper-selecting 'dsa' name.
        spec = SoftmaxAttnConfig(
            backend_name="dsa",
            num_attention_heads=2,
            num_kv_heads=1,
            head_dim=8,
            attn_tp_size=1,
        )
        dense_backend = object()

        for platform, cls_name in (
            (SimpleNamespace(is_nvidia=True, is_amd=False), "TRTLLMMLABackend"),
            (SimpleNamespace(is_nvidia=False, is_amd=True), "MLAAttnBackend"),
        ):
            with (
                subtests.test(name=cls_name),
                mock.patch.object(
                    dsa_backend, cls_name, return_value=dense_backend
                ) as create,
            ):
                assert (dsa_backend._make_dense_leaf(config, spec, platform, 64)) is (
                    dense_backend
                )
                create.assert_called_once_with(
                    config,
                    dataclasses.replace(spec, backend_name=None),
                    kernel_page_size=64,
                )

    def test_named_backend_routing_does_not_mutate_source_spec(self):
        from tokenspeed.runtime.layers.attention.configs.base import SoftmaxAttnConfig

        source = SoftmaxAttnConfig(
            backend_name="parent",
            num_attention_heads=2,
            num_kv_heads=1,
            head_dim=8,
            attn_tp_size=1,
        )
        config = SimpleNamespace(component=lambda _: source)
        routed = {}

        class ProbeBackend:
            def __init__(self, _config, spec):
                routed["source_name"] = source.backend_name
                routed["spec"] = spec

        with mock.patch.object(registry, "_get_backend_cls", return_value=ProbeBackend):
            registry._create_attn_backend_with_name("child", AttentionArch.MHA, config)

        assert (routed["source_name"]) == ("parent")
        assert (routed["spec"].backend_name) == ("child")
        assert (routed["spec"]) is not (source)

    def test_defaults_to_mla_for_mla(self):
        assert (registry._get_default_backend_name(AttentionArch.MLA)) == ("mla")

    def test_lcm_kernel_page_size_is_validated_without_rewriting_it(self):
        config = SimpleNamespace(kernel_page_size=64)

        registry._validate_lcm_page_size(config, prefix_granularity=128)

        assert (config.kernel_page_size) == (64)
        with pytest.raises((ValueError), match=("positive multiple")):
            registry._validate_lcm_page_size(
                SimpleNamespace(kernel_page_size=96),
                prefix_granularity=128,
            )

    def _pin_config(self, spec, *, kernel_page_size=None):
        import torch

        from tokenspeed.runtime.layers.attention.configs.base import AttnConfig

        return AttnConfig(
            device="cpu",
            dtype=torch.bfloat16,
            kv_cache_dtype=torch.bfloat16,
            kernel_page_size=kernel_page_size,
            context_len=256,
            max_bs=2,
            max_resident_requests=2,
            kv_cache_quant_method="none",
            components=(spec,),
        )

    def test_fixed_page_leaf_pins_its_page_before_planning(self):
        from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig
        from tokenspeed.runtime.layers.attention.kernel_page_sizes import (
            MLA_PAGE_SIZE,
        )

        mla = MLAConfig(
            backend_name="mla",
            num_attention_heads=1,
            num_kv_heads=1,
            head_dim=8,
            attn_tp_size=1,
            kv_lora_rank=4,
            qk_nope_head_dim=2,
            qk_rope_head_dim=2,
            v_head_dim=4,
            scaling=1.0,
            kv_cache_dim=6,
        )
        model_config = SimpleNamespace(attention_arch=AttentionArch.MLA)
        pinned = registry._pin_fixed_kernel_page(
            self._pin_config(mla), model_config, "mla"
        )
        assert pinned.kernel_page_size == MLA_PAGE_SIZE
        # The leaf resolves the same page from the pinned value.
        leaf_cls = registry._get_backend_cls("mla", AttentionArch.MLA)
        assert leaf_cls.resolve_kernel_page_size(pinned, 4096) == MLA_PAGE_SIZE
        # An explicit page is kept as given.
        explicit = self._pin_config(mla, kernel_page_size=32)
        assert (
            registry._pin_fixed_kernel_page(explicit, model_config, "mla") is explicit
        )

    def test_flexible_and_msa_leaves_pin_nothing(self):
        mha = MHAConfig(
            backend_name="mha",
            num_attention_heads=2,
            num_kv_heads=2,
            head_dim=8,
            attn_tp_size=1,
        )
        config = self._pin_config(mha)
        mha_model = SimpleNamespace(attention_arch=AttentionArch.MHA)
        assert registry._pin_fixed_kernel_page(config, mha_model, "mha") is config
        msa = MSAConfig(
            backend_name="msa",
            num_attention_heads=1,
            num_kv_heads=1,
            head_dim=2,
            attn_tp_size=1,
            compute_layer_types=("full_attention", "sparse_attention"),
            sparse_layer_ids=frozenset({1}),
            index_head_dim=4,
            index_n_heads=1,
            index_topk_blocks=1,
            index_init_blocks=1,
            index_local_blocks=1,
        )
        # MSA builds a dense and a sparse leaf; its recipe adds the sparse page.
        config = self._pin_config(msa)
        msa_model = SimpleNamespace(attention_arch=AttentionArch.MSA)
        assert registry._pin_fixed_kernel_page(config, msa_model, "msa") is config

    def test_mha_config_propagates_speculative_settings(self):
        # world_size=2 resolves mapping.attn.tp_size=2; spec_context_pad
        # derives from the speculative widths (3 overshoot spans * 4 tokens).
        server_args = ServerArgs(
            model="x",
            world_size=2,
            attention_backend=None,
            drafter_attention_backend=None,
            attn_tp_size=None,
            kv_cache_dtype="auto",
            max_num_seqs=8,
            data_parallel_size=None,
            disaggregation_mode="null",
            kv_cache_quant_method="none",
            speculative_algorithm="EAGLE3",
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            skip_softmax_threshold=0.0,
        )
        server_args.mapping.rank = 0
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(),
            context_len=4096,
            num_attention_layers=2,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
            dtype="bfloat16",
        )

        config = MHAConfig.generate(server_args, model_config)

        assert (config.speculative_num_steps) == (3)
        assert (config.speculative_num_draft_tokens) == (4)
        assert (config.context_len) == (4108)


class _GpuBackendStandIn(CachePoolBinding):
    """Stands in for GPU backend construction, injected through the
    ``reuse_*_backend`` seam of ``create_attn_components``."""

    def __init__(self):
        self._init_pool_binding()


class TestCacheBackendIdentity:
    """The cache-producer identity the runtime exports for L3 namespacing:
    auto choices must resolve, the MSA hybrid wrapper must keep its dense
    sub-backend, and a build without a draft must export an empty draft
    identity."""

    def test_attention_build_exports_resolved_backend_names(self, subtests):
        # The AttentionBuild identity is what _cache_backend_name returns at
        # the build site: an unset (auto) request resolves to the
        # architecture's default, and the draft identity is empty when no
        # draft backend was built.
        def mha_config():
            return MHAConfig(
                num_attention_heads=1, num_kv_heads=1, head_dim=1, attn_tp_size=1
            )

        def msa_config(dense_name):
            return MSAConfig(
                num_attention_heads=1,
                num_kv_heads=1,
                head_dim=1,
                attn_tp_size=1,
                full_attn_backend_name=dense_name,
            )

        cases = [
            (None, None, True, ("mha", "mla")),
            ("fa3", "fa4", True, ("fa3", "fa4")),
            ("tokenspeed_mla", "flashinfer", True, ("tokenspeed_mla", "flashinfer")),
            ("fa3", "fa4", False, ("fa3", "")),
        ]
        for target_name, draft_name, has_draft, expected in cases:
            with subtests.test(
                target=target_name, draft=draft_name, has_draft=has_draft
            ):
                target = _cache_backend_name(
                    mha_config(), target_name, AttentionArch.MHA
                )
                draft = (
                    _cache_backend_name(mha_config(), draft_name, AttentionArch.MLA)
                    if has_draft
                    else ""
                )
                assert ((target, draft)) == (expected)

        # Auto resolution is the architecture default.
        assert (_get_default_backend_name(AttentionArch.MHA)) == ("mha")
        assert (_get_default_backend_name(AttentionArch.MLA)) == ("mla")
        assert (_get_default_backend_name(AttentionArch.MSA)) == ("msa")

        # Outer MSA names stay identical while its dense implementations
        # differ. Both target and draft identities must retain that choice.
        for target_dense, draft_dense in (
            ("trtllm", "fa3"),
            ("fa3", "trtllm"),
            (None, None),
        ):
            with subtests.test(target_dense=target_dense, draft_dense=draft_dense):
                target = _cache_backend_name(
                    msa_config(target_dense), "msa", AttentionArch.MSA
                )
                draft = _cache_backend_name(
                    msa_config(draft_dense), "msa", AttentionArch.MSA
                )
                assert ((target, draft)) == (
                    (f"msa:{target_dense or 'mha'}", f"msa:{draft_dense or 'mha'}")
                )

    _LLAMA_CONFIG = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "dtype": "bfloat16",
        "vocab_size": 32000,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 512,
    }

    _MINIMAX_M3_CONFIG = {
        "model_type": "minimax_m3_vl",
        "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
        "dtype": "bfloat16",
        "text_config": {
            "vocab_size": 32000,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 512,
            "layer_types": ["full_attention", "minimax_m3_sparse"],
            "index_head_dim": 16,
            "index_n_heads": 2,
            "index_topk_blocks": 4,
            "index_init_blocks": 1,
            "index_local_blocks": 4,
        },
    }

    def _runtime(self, directory, *, attention_backend, drafter_attention_backend):
        args = ServerArgs(
            model=directory,
            device="cpu",
            dtype="bfloat16",
            trust_remote_code=False,
            revision=None,
            max_model_len=512,
            attention_backend=attention_backend,
            drafter_attention_backend=drafter_attention_backend,
            load_format="auto",
            speculative_algorithm=None,
            world_size=1,
            attn_tp_size=None,
            data_parallel_size=None,
            pipeline_parallel_size=1,
            max_num_seqs=2,
            chunked_prefill_size=384,
            max_total_tokens=512,
            kv_cache_quant_method="none",
            disaggregation_mode="null",
            enforce_eager=True,
            disable_prefill_graph=True,
            seed=0,
        )
        args.mapping.rank = 0
        model = ModelConfig(
            model_path=args.model,
            trust_remote_code=args.trust_remote_code,
            revision=args.revision,
            context_length=args.max_model_len,
            model_override_args="{}",
            dtype=args.dtype,
            quantization=args.quantization,
            override_config_file=None,
            is_draft_worker=False,
            server_args=args,
        )
        return args, model

    def _build(self, args, model, *, draft_model=None):
        # The real builder end to end on CPU arenas; only the GPU backend
        # construction is substituted, through the designed reuse seam.
        target = _GpuBackendStandIn()
        draft = _GpuBackendStandIn() if draft_model is not None else None
        build = registry.create_attn_components(
            args,
            model,
            gpu_id=0,
            rank=0,
            gpu_memory=0,
            draft_model_config=draft_model,
            graph_reserve_bytes=0,
            post_profile_bytes=0,
            probe_batch_rows=None,
            profiled_cache_bytes=64 * 1024 * 1024,
            reuse_target_backend=target,
            reuse_draft_backend=draft,
        )
        return build, target, draft

    def _write_config(self, directory, raw):
        with open(f"{directory}/config.json", "w", encoding="utf-8") as handle:
            json.dump(raw, handle)

    def test_create_attn_components_resolves_auto_and_empty_draft(self):
        import tokenspeed.runtime.layers.attention.backends  # noqa: F401

        with tempfile.TemporaryDirectory() as directory:
            self._write_config(directory, self._LLAMA_CONFIG)
            args, model = self._runtime(
                directory, attention_backend=None, drafter_attention_backend=None
            )
            build, target, _ = self._build(args, model)

        assert (build.attention_backend_name) == ("mha")
        assert (build.draft_attention_backend_name) == ("")
        assert (build.attn_backend) is (target)
        assert (build.draft_attn_backend) is None
        assert (target.cache_pool) is (build.token_to_kv_pool)

    def test_create_attn_components_keeps_explicit_target_and_draft_names(self):
        import tokenspeed.runtime.layers.attention.backends  # noqa: F401

        with tempfile.TemporaryDirectory() as directory:
            self._write_config(directory, self._LLAMA_CONFIG)
            args, model = self._runtime(
                directory,
                attention_backend="fa3",
                drafter_attention_backend="fa4",
            )
            build, target, draft = self._build(args, model, draft_model=model)

        assert (build.attention_backend_name) == ("fa3")
        assert (build.draft_attention_backend_name) == ("fa4")
        assert (build.attn_backend) is (target)
        assert (build.draft_attn_backend) is (draft)
        assert (draft.cache_pool) is (build.draft_token_to_kv_pool)

    @pytest.mark.skipif(
        not (current_platform().is_nvidia),
        reason=("the trtllm backend registers only on NVIDIA (backends/__init__.py)"),
    )
    def test_create_attn_components_keeps_msa_dense_sub_backend(self):
        import tokenspeed.runtime.layers.attention.backends  # noqa: F401

        with tempfile.TemporaryDirectory() as directory:
            self._write_config(directory, self._MINIMAX_M3_CONFIG)
            args, model = self._runtime(
                directory,
                attention_backend="trtllm",
                drafter_attention_backend="fa3",
            )
            build, _, _ = self._build(args, model, draft_model=model)
        assert (build.attention_backend_name) == ("msa:trtllm")
        assert (build.draft_attention_backend_name) == ("msa:fa3")

    def test_create_attn_components_msa_auto_names_dense_default(self):
        import tokenspeed.runtime.layers.attention.backends  # noqa: F401

        with tempfile.TemporaryDirectory() as directory:
            self._write_config(directory, self._MINIMAX_M3_CONFIG)
            args, model = self._runtime(
                directory, attention_backend=None, drafter_attention_backend=None
            )
            build, _, _ = self._build(args, model, draft_model=model)
        assert (build.attention_backend_name) == ("msa:mha")
        assert (build.draft_attention_backend_name) == ("msa:mha")


class TestKdaBackendPolicy:
    def test_prefill_backend_selection(self, subtests):
        cases = (
            # AMD keeps kernel-registry selection, including explicit NVIDIA policies.
            (True, False, False, "auto", "auto"),
            (True, False, False, "cutedsl_kda", "auto"),
            # NVIDIA auto prefers CuteDSL, then FlashKDA, then Triton.
            (False, True, True, "auto", "cutedsl_kda"),
            (False, True, False, "auto", "flashkda"),
            (False, False, False, "auto", "triton"),
            # Explicit NVIDIA choices remain authoritative.
            (False, True, True, "triton", "triton"),
            (False, True, True, "flashkda", "flashkda"),
            (False, True, True, "cutedsl_kda", "cutedsl_kda"),
        )
        for is_amd, is_hopper_plus, cute_supported, requested, expected in cases:
            with (
                subtests.test(is_amd=is_amd, requested=requested, expected=expected),
                mock.patch.object(
                    kda,
                    "current_platform",
                    return_value=SimpleNamespace(
                        is_amd=is_amd, is_hopper_plus=is_hopper_plus
                    ),
                ),
                mock.patch(
                    "tokenspeed_kernel.ops.attention.kda.cute_dsl.cutedsl_kda_supported",
                    return_value=cute_supported,
                ) as supports_cute,
            ):
                assert (kda.resolve_kda_backend(requested)) == (expected)
                if is_amd:
                    supports_cute.assert_not_called()

    def test_unsupported_explicit_cutedsl_is_rejected(self):
        with (
            mock.patch.object(
                kda,
                "current_platform",
                return_value=SimpleNamespace(is_amd=False, is_hopper_plus=True),
            ),
            mock.patch(
                "tokenspeed_kernel.ops.attention.kda.cute_dsl.cutedsl_kda_supported",
                return_value=False,
            ),
            pytest.raises(
                (ValueError), match=("requires an NVIDIA sm_100, sm_103 or sm_107")
            ),
        ):
            kda.resolve_kda_backend("cutedsl_kda")


class TestPagedRouterNameResolution:
    """Names reaching create_paged_router select the LEAF; wrapper names
    must not leak into leaf constructors that interpret backend_name
    themselves (MHA/MLA kernel-solution maps)."""

    def _config(self):
        import torch

        from tokenspeed.runtime.layers.attention.configs.base import AttnConfig

        spec = MHAConfig(
            backend_name="hybrid_linear_attn",  # the composite sentinel
            num_attention_heads=2,
            num_kv_heads=2,
            head_dim=8,
            attn_tp_size=1,
        )
        return AttnConfig(
            device="cpu",
            dtype=torch.bfloat16,
            kv_cache_dtype=torch.bfloat16,
            kernel_page_size=64,
            context_len=256,
            max_bs=2,
            max_resident_requests=2,
            kv_cache_quant_method="none",
            components=(spec,),
        )

    def test_hybrid_sentinel_resolves_the_arch_default_leaf(self):
        # 'hybrid_linear_attn' names the WRAPPER; the paged leaf under it
        # auto-resolves from the arch. Startup used to die with
        # "Unknown attention backend: 'hybrid_linear_attn'".
        config = self._config()
        router = registry.create_paged_router(config, AttentionArch.MHA)
        leaf = router._leaf_factory("full_attention", 64)
        assert (type(leaf).__name__) == ("MHAAttnBackend")
        # And the leaf's own spec resolved a kernel solution (backend_name
        # was cleared, not passed through as the sentinel).
        assert (getattr(leaf, "kernel_solution", "unset")) != ("hybrid_linear_attn")

    def test_leaf_factory_does_not_mutate_the_shared_spec(self):
        config = self._config()
        spec = config.component(registry.SoftmaxAttnConfig)
        router = registry.create_paged_router(
            config, AttentionArch.MHA, backend_name="mha"
        )
        router._leaf_factory("full_attention", 64)
        # Lazy leaf construction must not leave a mutated shared component.
        assert (spec.backend_name) == ("hybrid_linear_attn")


class TestDecodeHostL2:
    @pytest.mark.parametrize("in_forward", [False, True])
    def test_decode_enables_host_l2_without_prefix_matching(self, in_forward):
        args = object.__new__(ServerArgs)
        args.disaggregation_mode = "decode"
        args.kv_parallel_size = 1
        args.disable_kvstore = False
        args.enable_kvstore = False
        args.enable_prefix_caching = False
        args.kvstore_io_backend = "kernel"
        args.enable_state_checkpoint_in_forward = in_forward

        args._handle_kvstore()
        args.validate_cache_options()

        assert args.enable_kvstore


@pytest.mark.parametrize("role", ["null", "prefill", "encode"])
def test_cache_validation_rejects_in_forward_checkpoints_without_prefix_caching(role):
    args = object.__new__(ServerArgs)
    args.disaggregation_mode = role
    args.enable_kvstore = False
    args.enable_prefix_caching = False
    args.enable_state_checkpoint_in_forward = True

    with pytest.raises(ValueError, match="requires prefix caching"):
        args.validate_cache_options()


class TestDisaggregationGraphFlags:
    """The prefill role is a role with no decode step, not an eager role."""

    def test_prefill_role_keeps_the_ordinary_graph_flags(self):
        args = prepare_server_args(["--model", "x", "--disaggregation-mode", "prefill"])
        assert not (args.enforce_eager)
        assert not (args.disable_prefill_graph)

    def test_prefill_role_honours_explicit_eager(self):
        args = prepare_server_args(
            ["--model", "x", "--disaggregation-mode", "prefill", "--enforce-eager"]
        )
        assert args.enforce_eager

    def test_pipeline_parallelism_forces_eager(self):
        args = prepare_server_args(
            [
                "--model",
                "x",
                "--disaggregation-mode",
                "prefill",
                "--pipeline-parallel-size",
                "2",
            ]
        )
        assert args.enforce_eager

    def test_pipeline_debug_without_pd_forces_eager(self):
        with mock.patch.dict(os.environ, {"TS_PP_DEBUG_ALLOW_NON_PREFILL": "1"}):
            args = prepare_server_args(
                ["--model", "x", "--pipeline-parallel-size", "2"]
            )
        assert args.enforce_eager

    @staticmethod
    def _pipeline_prefill_args(algorithm: str, *extra: str) -> list[str]:
        return [
            "--model",
            "x",
            "--disaggregation-mode",
            "prefill",
            "--pipeline-parallel-size",
            "2",
            "--speculative-algorithm",
            algorithm,
            *extra,
        ]

    def test_pipeline_prefill_accepts_last_stage_drafters(self, subtests):
        # The drafter runs on the last stage, the only stage that samples;
        # DSPARK additionally produces context across stages.
        for algorithm in ("MTP", "DSPARK"):
            with subtests.test(algorithm=algorithm):
                args = prepare_server_args(self._pipeline_prefill_args(algorithm))
                assert (args.speculative_algorithm) == (algorithm)
                assert args.enforce_eager

    def test_pipeline_speculation_requires_the_prefill_role(self):
        with pytest.raises((ValueError), match=("disaggregation-mode prefill")):
            prepare_server_args(
                [
                    "--model",
                    "x",
                    "--disaggregation-mode",
                    "decode",
                    "--pipeline-parallel-size",
                    "2",
                    "--speculative-algorithm",
                    "MTP",
                ]
            )
        # The PP debug escape hatch runs without PD; it has no decode token
        # feedback to draft against either.
        with (
            mock.patch.dict(os.environ, {"TS_PP_DEBUG_ALLOW_NON_PREFILL": "1"}),
            pytest.raises((ValueError), match=("only on a prefill server")),
        ):
            prepare_server_args(
                [
                    "--model",
                    "x",
                    "--pipeline-parallel-size",
                    "2",
                    "--speculative-algorithm",
                    "MTP",
                ]
            )

    def test_pipeline_rejects_drafts_that_read_taps_from_several_stages(self, subtests):
        # DFLASH has no cross-stage context production; EAGLE3's aux taps
        # are not carried through the stage boundary.
        for algorithm in ("DFLASH", "EAGLE3"):
            with (
                subtests.test(algorithm=algorithm),
                pytest.raises((ValueError), match=(f"{algorithm} is not supported")),
            ):
                prepare_server_args(self._pipeline_prefill_args(algorithm))

    def test_pipeline_dspark_keeps_matching_dense_and_attention_tp(self):
        # The DSPARK draft reduces attention-TP embedding partials over the
        # dense TP group; MTP embeds with a reduced lookup and carries no
        # such rule.
        narrow_dense = (
            "--world-size",
            "4",
            "--attn-tp-size",
            "2",
            "--dense-tp-size",
            "1",
        )
        with pytest.raises((ValueError), match=("matching dense/attention TP")):
            prepare_server_args(self._pipeline_prefill_args("DSPARK", *narrow_dense))
        args = prepare_server_args(self._pipeline_prefill_args("MTP", *narrow_dense))
        assert (args.mapping.dense.tp_size) == (1)
        assert (args.mapping.attn.tp_size) == (2)


class TestL3StorageBackend:
    def test_cli_accepts_mooncake_and_memory(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        action = None
        for candidate in parser._actions:
            if candidate.dest == "kvstore_storage_backend":
                action = candidate
                break
        assert (action) is not None
        assert (set(action.choices)) == ({"mooncake", "memory"})

    def test_memory_backend_keeps_host_io(self):
        args = object.__new__(ServerArgs)
        args.disaggregation_mode = "null"
        args.disable_kvstore = False
        args.enable_kvstore = False
        args.enable_prefix_caching = True
        args.kvstore_storage_backend = "memory"
        args.kvstore_io_backend = "direct"

        args._handle_kvstore()

        assert args.enable_kvstore
        assert (args.kvstore_io_backend) == ("direct")

    def test_l3_requires_host_l2(self):
        args = object.__new__(ServerArgs)
        args.disaggregation_mode = "null"
        args.disable_kvstore = True
        args.enable_kvstore = False
        args.enable_prefix_caching = True
        args.kvstore_storage_backend = "mooncake"
        args.kvstore_io_backend = "direct"

        with pytest.raises((ValueError), match=("requires Host L2")):
            args._handle_kvstore()

    def test_mooncake_backend_keeps_host_io(self):
        args = object.__new__(ServerArgs)
        args.disaggregation_mode = "null"
        args.disable_kvstore = False
        args.enable_kvstore = False
        args.enable_prefix_caching = True
        args.kvstore_storage_backend = "mooncake"
        args.kvstore_io_backend = "direct"

        args._handle_kvstore()

        assert args.enable_kvstore
        assert (args.kvstore_io_backend) == ("direct")


class TestKimiK3SlidingMlaDraftRouting:
    @staticmethod
    def _nvidia_platform(monkeypatch):
        from tokenspeed_kernel.platform import ArchVersion, Platform, PlatformInfo

        monkeypatch.setattr(
            Platform,
            "_instance",
            PlatformInfo(
                vendor="nvidia",
                arch_version=ArchVersion(10, 0),
                device_name="CPU-NVIDIA-Stub",
                device_count=8,
                total_memory=0,
                memory_bandwidth=0.0,
                sm_count=0,
                max_threads_per_sm=0,
                max_shared_memory_per_sm=0,
            ),
        )

    @staticmethod
    def _mla_draft_model_config(*, layer_types, sliding_window):
        import torch

        hf_config = SimpleNamespace(
            architectures=["DeepseekV3ForCausalLM"],
            num_attention_heads=32,
            num_key_value_heads=32,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            layer_types=layer_types,
            sliding_window=sliding_window,
            vocab_size=128,
        )
        return SimpleNamespace(
            hf_config=hf_config,
            hf_text_config=hf_config,
            dtype=torch.bfloat16,
            context_len=4096,
            attention_arch=AttentionArch.MLA,
            num_attention_layers=len(layer_types),
            num_attention_heads=32,
            num_key_value_heads=32,
            head_dim=192,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            scaling=192**-0.5,
            attention_qk_rope_head_dim=64,
            attention_chunk_size=None,
            is_local_attention_model=False,
            draft_sample_from_anchor=False,
        )

    def test_mla_config_generate_skips_kvp_sharding_for_sliding_block_draft(
        self, monkeypatch
    ):
        """Verify sliding MLA drafts skip KVP sharding."""
        import torch

        from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig

        self._nvidia_platform(monkeypatch)
        server_args = ServerArgs(
            model="x",
            device="cpu",
            dtype="bfloat16",
            kv_cache_dtype="bfloat16",
            max_model_len=4096,
            world_size=8,
            attn_tp_size=8,
            kv_parallel_size=8,
            decode_context_parallel_size=8,
            speculative_algorithm="DFLASH",
            drafter_attention_backend="tokenspeed_mla",
        )
        server_args.mapping.rank = 0

        sliding_draft = self._mla_draft_model_config(
            layer_types=["sliding_attention"] * 5,
            sliding_window=1024,
        )
        sliding_cfg = MLAConfig.generate(server_args, sliding_draft, is_draft=True)
        assert sliding_cfg.kvp_size == 1
        assert sliding_cfg.kvp_group == (0,)
        assert sliding_cfg.draft_block_decode

        full_draft = self._mla_draft_model_config(
            layer_types=["full_attention"] * 5,
            sliding_window=None,
        )
        full_cfg = MLAConfig.generate(server_args, full_draft, is_draft=True)
        assert full_cfg.kvp_size == 8
        assert full_cfg.kvp_group == tuple(range(8))

    def test_sliding_mla_draft_configures_runtime_without_local_visible_lens(
        self, monkeypatch
    ):
        """Verify sliding MLA draft backends configure unsharded without DCP."""
        from dataclasses import replace

        import torch

        from tokenspeed.runtime.layers.attention.backends.paged import tokenspeed_mla
        from tokenspeed.runtime.layers.attention.backends.paged.mla import (
            MLAAttnBackend,
        )
        from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig

        self._nvidia_platform(monkeypatch)
        server_args = ServerArgs(
            model="x",
            device="cpu",
            dtype="bfloat16",
            kv_cache_dtype="bfloat16",
            max_model_len=4096,
            world_size=8,
            attn_tp_size=8,
            kv_parallel_size=8,
            decode_context_parallel_size=8,
            speculative_algorithm="DFLASH",
            drafter_attention_backend="tokenspeed_mla",
        )
        server_args.mapping.rank = 0
        sliding_draft = self._mla_draft_model_config(
            layer_types=["sliding_attention"] * 5,
            sliding_window=1024,
        )
        cfg = MLAConfig.generate(server_args, sliding_draft, is_draft=True)
        assert cfg.kvp_size == 1
        assert cfg.kvp_group == (0,)
        assert tokenspeed_mla.CuteDSLMLABackend.supports_layer_sliding_window

        spec = cfg.component(MLAConfig)
        mla_backend = MLAAttnBackend(
            replace(cfg, device="cpu", components=(replace(spec, backend_name="mla"),)),
            replace(spec, backend_name="mla"),
            kernel_page_size=64,
        )
        assert mla_backend.supports_layer_sliding_window
        assert mla_backend.kvp_group == (0,)
        assert not mla_backend._dcp_causal_block
        mla_backend.configure_runtime(
            block_granularity=128, virtual_block_count=128, shard_count=1
        )
        assert mla_backend.cache_placement(None) is None

        # An unsharded sliding MLA backend refuses attachment to a KVP-sharded
        # group (`shard_count=8 != len(kvp_group)=1`).
        with pytest.raises(ValueError, match="MLA cache and KVP topology disagree"):
            mla_backend.configure_runtime(
                block_granularity=128, virtual_block_count=128, shard_count=8
            )

        if torch.cuda.is_available():
            cuda_cfg = replace(cfg, device="cuda")
            cuda_backend = tokenspeed_mla.CuteDSLMLABackend(
                cuda_cfg, spec, kernel_page_size=64
            )
            assert cuda_backend._dcp is None
            cuda_backend.configure_runtime(
                block_granularity=128, virtual_block_count=128, shard_count=1
            )
            assert cuda_backend._dcp is None

    def test_kimi_k3_and_k31_backend_overrides(self, monkeypatch):
        """Verify Kimi-K3/K3.1 overrides clear cross-arch inherited draft."""
        self._nvidia_platform(monkeypatch)

        def make_args(
            *,
            attention_backend: str | None = None,
            drafter_attention_backend: str | None = None,
            kv_parallel_size: int = 8,
        ) -> ServerArgs:
            args = ServerArgs(
                model="x",
                device="cpu",
                dtype="bfloat16",
                max_model_len=4096,
                world_size=8,
                attn_tp_size=8,
                kv_parallel_size=kv_parallel_size,
                decode_context_parallel_size=kv_parallel_size,
                attention_backend=attention_backend,
                drafter_attention_backend=drafter_attention_backend,
                speculative_algorithm="DFLASH",
            )
            args.mapping.rank = 0
            return args

        k3_target = registry._resolve_attn_side(
            SimpleNamespace(
                hf_config=SimpleNamespace(
                    architectures=["KimiK3ForConditionalGeneration"]
                ),
                model_profile=None,
            ),
            None,
        )
        k31_target = registry._resolve_attn_side(
            SimpleNamespace(
                hf_config=SimpleNamespace(
                    architectures=["KimiK31ForConditionalGeneration"]
                ),
                model_profile=None,
            ),
            "dsa",
        )
        draft_side = registry._resolve_attn_side(
            SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["DeepseekV3ForCausalLM"]),
                model_profile=None,
            ),
            None,
        )

        # Kimi-K3 + MLA draft inherits tokenspeed_mla unless explicitly pinned.
        args_k3 = make_args()
        registry._apply_backend_overrides(
            args_k3,
            k3_target,
            draft_side,
            target_arch=AttentionArch.MLA,
            draft_arch=AttentionArch.MLA,
        )
        assert args_k3.drafter_attention_backend == "tokenspeed_mla"

        args_pinned = make_args(drafter_attention_backend="flashmla")
        assert not args_pinned.drafter_attention_backend_inherited
        registry._apply_backend_overrides(
            args_pinned,
            k3_target,
            draft_side,
            target_arch=AttentionArch.MLA,
            draft_arch=AttentionArch.MLA,
        )
        assert args_pinned.drafter_attention_backend == "flashmla"

        # Kimi-K3.1 (--attention-backend dsa, no --drafter-attention-backend):
        # ServerArgs copies "dsa" with drafter_attention_backend_inherited=True,
        # and _apply_backend_overrides clears that cross-arch copy so MLA
        # drafts resolve tokenspeed_mla (KVP=8) or None (KVP=1), never DSA.
        args_k31 = make_args(attention_backend="dsa", kv_parallel_size=8)
        assert args_k31.drafter_attention_backend_inherited
        registry._apply_backend_overrides(
            args_k31,
            k31_target,
            draft_side,
            target_arch=AttentionArch.DSA,
            draft_arch=AttentionArch.MLA,
        )
        assert args_k31.drafter_attention_backend == "tokenspeed_mla"

        args_k31_kvp1 = make_args(attention_backend="dsa", kv_parallel_size=1)
        registry._apply_backend_overrides(
            args_k31_kvp1,
            k31_target,
            draft_side,
            target_arch=AttentionArch.DSA,
            draft_arch=AttentionArch.MLA,
        )
        assert args_k31_kvp1.drafter_attention_backend is None

        # Explicit --drafter-attention-backend overrides stay untouched.
        args_explicit = make_args(
            attention_backend="dsa", drafter_attention_backend="flashmla"
        )
        registry._apply_backend_overrides(
            args_explicit,
            k31_target,
            draft_side,
            target_arch=AttentionArch.DSA,
            draft_arch=AttentionArch.MLA,
        )
        assert args_explicit.drafter_attention_backend == "flashmla"

        # MHA drafts clear cross-arch inherited backends and keep None.
        args_mha = make_args(attention_backend="dsa")
        registry._apply_backend_overrides(
            args_mha,
            k31_target,
            draft_side,
            target_arch=AttentionArch.DSA,
            draft_arch=AttentionArch.MHA,
        )
        assert args_mha.drafter_attention_backend is None

    def test_kimi_k31_unsharded_draft_storage_validation(self, monkeypatch):
        """Verify KVP=8 unsharded-draft validation accepts sliding MLA only."""
        from dataclasses import replace
        from test.runtime.conftest import kimi_layout, kimi_recipe

        self._nvidia_platform(monkeypatch)

        # _validate_unsharded_draft_storage accepts Kimi-K3.1 sliding MLA draft
        # at KVP=8 (DRAFT_SLIDING_ATTENTION shard_count=1), and refuses
        # non-sliding MLA draft hosted in sharded FULL_ATTENTION.
        sliding_recipe = kimi_recipe(
            tp_size=8,
            dsa_index_k_format="fp8_scaled",
            mamba_ssm_dtype="bfloat16",
            draft_layers=5,
            draft_attn="mla",
            draft_window=1024,
            speculative_algorithm="DFLASH",
        )
        sliding_recipe.attn_config = replace(
            sliding_recipe.attn_config,
            kvp_size=8,
            kvp_group=tuple(range(8)),
            components=(
                replace(
                    sliding_recipe.attn_config.components[0],
                    backend_name="tokenspeed_mla",
                ),
                sliding_recipe.attn_config.components[1],
            ),
        )
        sliding_groups, sliding_layout = kimi_layout(sliding_recipe)
        registry._validate_unsharded_draft_storage(
            SimpleNamespace(
                memory_plan=sliding_layout.bind(1),
                cache_group_specs=tuple(spec for spec, _ in sliding_groups),
            ),
            num_target_layers=sliding_recipe.num_target_layers,
        )

        full_recipe = kimi_recipe(
            tp_size=8,
            dsa_index_k_format="fp8_scaled",
            mamba_ssm_dtype="bfloat16",
            draft_layers=5,
            draft_attn="mla",
            draft_window=None,
            speculative_algorithm="DFLASH",
        )
        full_recipe.attn_config = replace(
            full_recipe.attn_config,
            kvp_size=8,
            kvp_group=tuple(range(8)),
            components=(
                replace(
                    full_recipe.attn_config.components[0],
                    backend_name="tokenspeed_mla",
                ),
                full_recipe.attn_config.components[1],
            ),
        )
        full_groups, full_layout = kimi_layout(full_recipe)
        with pytest.raises(ValueError, match="MLA block draft whose every layer"):
            registry._validate_unsharded_draft_storage(
                SimpleNamespace(
                    memory_plan=full_layout.bind(1),
                    cache_group_specs=tuple(spec for spec, _ in full_groups),
                ),
                num_target_layers=full_recipe.num_target_layers,
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
