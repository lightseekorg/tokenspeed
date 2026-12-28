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

"""Runtime plugin discovery and the registries it opens."""

import os
import sys

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

import json
from importlib import util
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tokenspeed_kernel.import_ref import ImportRef
from transformers import PretrainedConfig

from tokenspeed.runtime import plugins
from tokenspeed.runtime.configs.model_config import (
    AttentionArch,
    configure_mha_attention,
    configure_mla_attention,
)
from tokenspeed.runtime.configs.model_profile import ModelProfile
from tokenspeed.runtime.execution import drafter
from tokenspeed.runtime.layers.attention import registry as attention_registry
from tokenspeed.runtime.layers.attention.kv_cache import factory as pool_factory
from tokenspeed.runtime.layers.attention.kv_cache.recipes import setup as recipe_setup
from tokenspeed.runtime.layers.attention.kv_cache.recipes.base import CacheRecipe
from tokenspeed.runtime.plugins import registry
from tokenspeed.runtime.utils import hf_transformers_utils


def _profile(**overrides) -> ModelProfile:
    fields = dict(
        configure_attention=configure_mla_attention,
        create_attention_config=None,
        cache_family="fixture_family",
        linear_attention="fixture_linear",
        default_attention_backend="mla",
        request_token_history=True,
        is_multimodal=False,
        tokenizer_kwargs={"fix_mistral_regex": True},
        attention_instances_per_layer=1,
        numerics_envelopes=frozenset({"auto"}),
    )
    fields.update(overrides)
    return ModelProfile(**fields)


class FixtureForCausalLM(torch.nn.Module):
    @classmethod
    def model_profile(cls, hf_config) -> ModelProfile:
        return _profile(
            linear_attention=(
                "fixture_linear" if hf_config.fixture_linear_layers else None
            )
        )


class FixtureConfig(PretrainedConfig):
    model_type = "fixture_type"

    def __init__(self, fixture_linear_layers: bool = True, **kwargs) -> None:
        self.fixture_linear_layers = fixture_linear_layers
        super().__init__(**kwargs)


def test_plugin_multimodal_config_is_retained(isolated, tmp_path):
    class VisionFixture(FixtureForCausalLM):
        @classmethod
        def model_profile(cls, hf_config):
            return _profile(is_multimodal=True)

    class VisionConfig(PretrainedConfig):
        model_type = "fixture_vision"

        def __init__(self, text_config=None, **kwargs):
            self.text_config = PretrainedConfig(
                **(
                    text_config
                    or {"num_attention_heads": 2, "architectures": ["FixtureText"]}
                )
            )
            kwargs["architectures"] = ["VisionFixture"]
            super().__init__(**kwargs)

    registry.register_model(VisionFixture)
    registry.register_config(VisionConfig, model_type="fixture_vision")
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "fixture_vision", "architectures": ["FixtureText"]})
    )
    config = hf_transformers_utils.get_config(str(tmp_path), trust_remote_code=False)
    assert isinstance(config, VisionConfig)
    resolved = registry.resolve_model_profile(config.architectures, config)
    assert resolved is not None and resolved[1].is_multimodal


class _Dist:
    metadata = {"Name": "fixture-plugin"}
    version = "1.2.3"


class _EntryPoint:
    def __init__(self, name: str, register) -> None:
        self.name = name
        self.value = f"fixture_plugin:{name}"
        self.dist = _Dist()
        self._register = register

    def load(self):
        return self._register


@pytest.fixture
def isolated(monkeypatch):
    """Fresh loader state and registry tables, restored after the test."""
    monkeypatch.setattr(plugins, "_loaded", False)
    monkeypatch.setattr(plugins, "_loaded_plugins", {})
    monkeypatch.setattr(registry, "_MODELS", {})
    monkeypatch.setattr(
        hf_transformers_utils,
        "_CONFIG_REGISTRY",
        dict(hf_transformers_utils._CONFIG_REGISTRY),
    )
    monkeypatch.setattr(hf_transformers_utils, "_ARCHITECTURE_CONFIG_REGISTRY", {})
    from tokenspeed.runtime.layers.attention import (
        registration as attention_registration,
    )
    from tokenspeed.runtime.layers.attention.kv_cache import (
        registration as cache_registration,
    )

    for owner, consumer, name in (
        (attention_registration, attention_registry, "_BACKEND_REGISTRY"),
        (attention_registration, attention_registry, "_LINEAR_ATTN_BACKENDS"),
        (cache_registration, recipe_setup, "_RECIPES"),
        (cache_registration, pool_factory, "_POOL_FACTORIES"),
    ):
        table = dict(vars(owner)[name])
        monkeypatch.setattr(owner, name, table)
        monkeypatch.setattr(consumer, name, table)
    kernel_discovery = []
    import tokenspeed_kernel.plugins as kernel_plugins

    monkeypatch.setattr(
        kernel_plugins, "discover_plugins", lambda: kernel_discovery.append(True)
    )
    monkeypatch.delenv(plugins.DISABLE_ENV_VAR, raising=False)
    return kernel_discovery


def _install(monkeypatch, *entry_points: _EntryPoint) -> None:
    def fake_entry_points(*, group: str):
        assert group == plugins.ENTRY_POINT_GROUP
        return list(entry_points)

    monkeypatch.setattr(plugins.importlib_metadata, "entry_points", fake_entry_points)


def _register_fixture() -> None:
    registry.register_config(
        FixtureConfig,
        model_type=None,
        architectures=("FixtureForCausalLM",),
    )
    registry.register_model(FixtureForCausalLM)


@pytest.mark.parametrize("lazy_model", [False, True])
def test_model_numerics_use_the_registered_profile(
    monkeypatch, tmp_path, isolated, lazy_model
):
    from tokenspeed.runtime.configs import numerics
    from tokenspeed.runtime.utils.server_args import ServerArgs

    monkeypatch.setattr(numerics, "_MODEL_RL_POLICIES", {})

    def resolve(args):
        args.logprob_order = "blockwise-direct"
        numerics.STANDARD_RL_NUMERICS.resolve(args)

    def policy(config):
        if not isinstance(config, FixtureConfig):
            raise TypeError("The policy requires its registered checkpoint config")
        return numerics.RLNumericsPolicy(
            resolve=resolve, validate=numerics.STANDARD_RL_NUMERICS.validate
        )

    def register():
        registry.register_config(
            FixtureConfig, model_type="fixture", architectures=("FixtureForCausalLM",)
        )
        if lazy_model:
            registry.register_model(
                ImportRef(
                    "missing_model_execution_dependency_for_test", "FixtureForCausalLM"
                ),
                architectures=("FixtureForCausalLM",),
                profile_factory=FixtureForCausalLM.model_profile,
            )
        else:
            registry.register_model(FixtureForCausalLM)
        registry.register_model_rl_numerics("FixtureForCausalLM", policy)

    _install(monkeypatch, _EntryPoint("model_policy", register))
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["FixtureForCausalLM"], "vocab_size": 65536})
    )
    args = ServerArgs(
        model=str(tmp_path), numerics="rl-bitwise", sampling_backend="greedy"
    )
    assert args.logprob_order == "blockwise-direct"
    assert args.disable_tf32 and args.batch_invariant_collectives
    assert len(plugins.ensure_loaded()) == 1
    if lazy_model:
        with pytest.raises(
            ModuleNotFoundError, match="missing_model_execution_dependency_for_test"
        ):
            registry.registered_model("FixtureForCausalLM").cls


def test_server_args_loads_ascend_override_for_adaptive_verify(monkeypatch, isolated):
    from tokenspeed.runtime.sampling import registry as sampling
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.utils.server_args import ServerArgs

    class DenseChainBackend(AscendFullSamplingBackend):
        pass

    def register():
        registry.register_sampling_backend(
            "ascend_full", DenseChainBackend, override=True
        )

    monkeypatch.setattr(
        sampling, "_BACKEND_REGISTRY", sampling._BACKEND_REGISTRY.copy()
    )
    _install(monkeypatch, _EntryPoint("dense_chain", register))
    args = ServerArgs(
        model="x",
        speculative_algorithm="DFLASH",
        speculative_draft_model_path="draft",
        speculative_num_draft_tokens=8,
        sampling_backend="ascend_full",
        enable_adaptive_verify=True,
        disable_prefill_graph=True,
    )
    assert sampling.get_sampling_backend_class(args) is DenseChainBackend


def test_loader_registers_once_and_reports(monkeypatch, isolated) -> None:
    calls = []

    def register() -> None:
        calls.append(True)
        _register_fixture()

    _install(monkeypatch, _EntryPoint("fixture", register))
    (info,) = plugins.ensure_loaded()
    assert plugins.ensure_loaded() == [info]
    assert calls == [True]
    assert isolated == [True]
    assert info.package == "fixture-plugin" and info.version == "1.2.3"
    assert info.registrations == (
        ("config architecture", ("FixtureForCausalLM",)),
        ("model", ("FixtureForCausalLM",)),
    )
    assert registry.registered_model("FixtureForCausalLM").cls is FixtureForCausalLM


def test_failed_plugin_is_undone_and_skipped(monkeypatch, isolated) -> None:
    def register() -> None:
        _register_fixture()
        raise RuntimeError("vendor library missing")

    _install(monkeypatch, _EntryPoint("broken", register))
    with pytest.warns(UserWarning, match="Failed to load plugin 'broken'"):
        assert plugins.ensure_loaded() == []
    assert registry.registered_model("FixtureForCausalLM") is None
    assert "FixtureForCausalLM" not in (
        hf_transformers_utils._ARCHITECTURE_CONFIG_REGISTRY
    )


def test_disabled_plugin_is_skipped(monkeypatch, isolated) -> None:
    _install(monkeypatch, _EntryPoint("fixture", _register_fixture))
    monkeypatch.setenv(plugins.DISABLE_ENV_VAR, "other, fixture")
    assert plugins.ensure_loaded() == []
    assert registry.registered_model("FixtureForCausalLM") is None


def test_collisions_raise_unless_overridden(isolated) -> None:
    registry.register_model(FixtureForCausalLM)
    with pytest.raises(ValueError, match="already registered"):
        registry.register_model(FixtureForCausalLM)
    registry.register_model(FixtureForCausalLM, override=True)
    assert registry.registered_model("FixtureForCausalLM").override

    registry.register_attention_backend("fixture", {AttentionArch.MLA}, object)
    with pytest.raises(ValueError, match="already registered"):
        registry.register_attention_backend("fixture", {AttentionArch.MLA}, object)


def test_in_tree_architecture_needs_override(isolated) -> None:
    from tokenspeed.runtime.models.registry import _ModelRegistry

    in_tree = type("FixtureForCausalLM", (torch.nn.Module,), {})
    model_registry = _ModelRegistry(models={"FixtureForCausalLM": in_tree})
    registry.register_model(FixtureForCausalLM)
    with pytest.raises(ValueError, match="override=True"):
        model_registry.resolve_model_cls(["FixtureForCausalLM"])

    registry.register_model(FixtureForCausalLM, override=True)
    assert model_registry.resolve_model_cls(["FixtureForCausalLM"]) == (
        FixtureForCausalLM,
        "FixtureForCausalLM",
    )
    assert "FixtureForCausalLM" in model_registry.get_supported_archs()


def test_config_resolves_by_architecture_without_model_type(tmp_path, isolated) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps(
            {"architectures": ["FixtureForCausalLM"], "fixture_linear_layers": False}
        )
    )
    registry.register_config(
        FixtureConfig, model_type=None, architectures=("FixtureForCausalLM",)
    )
    config = hf_transformers_utils.get_config(str(tmp_path), trust_remote_code=False)
    assert isinstance(config, FixtureConfig)
    assert config.fixture_linear_layers is False


def test_profile_resolution_follows_the_checkpoint(isolated) -> None:
    registry.register_model(FixtureForCausalLM)
    architecture, hybrid = registry.resolve_model_profile(
        ["Unknown", "FixtureForCausalLM"], FixtureConfig()
    )
    assert architecture == "FixtureForCausalLM"
    assert hybrid.linear_attention == "fixture_linear"
    assert hybrid.tokenizer_kwargs == {"fix_mistral_regex": True}
    with pytest.raises(TypeError):
        hybrid.tokenizer_kwargs["fix_mistral_regex"] = False
    _, dense = registry.resolve_model_profile(
        ["FixtureForCausalLM"], FixtureConfig(fixture_linear_layers=False)
    )
    assert dense.linear_attention is None
    assert registry.resolve_model_profile(["Unknown"], FixtureConfig()) is None


def _model_config(profile: ModelProfile | None) -> SimpleNamespace:
    return SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["FixtureForCausalLM"]),
        model_profile=profile,
    )


def test_attention_side_reads_the_profile() -> None:
    profile = _profile()
    side = attention_registry._resolve_attn_side(_model_config(profile), "trtllm_mla")
    assert side.linear_attention == "fixture_linear"
    assert side.is_hybrid_linear
    assert not side.is_kda and not side.is_hybrid_gdn
    assert (
        attention_registry._resolve_cache_family(side, config=None) == "fixture_family"
    )
    assert (
        attention_registry._resolve_full_attn_backend_name(
            side, softmax_attn=None, hybrid_request="trtllm_mla"
        )
        == "trtllm_mla"
    )
    # The user left the choice to the architecture default leaf.
    assert (
        attention_registry._resolve_full_attn_backend_name(
            side,
            softmax_attn=None,
            hybrid_request=attention_registry.HYBRID_LINEAR_ATTN_BACKEND,
        )
        is None
    )

    dense = attention_registry._resolve_attn_side(
        _model_config(_profile(linear_attention=None)), None
    )
    assert not dense.is_hybrid_linear


def test_in_tree_hybrids_resolve_through_the_linear_registry() -> None:
    side = attention_registry._resolve_attn_side(
        SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["KimiK3ForConditionalGeneration"],
                model_type="kimi_k3",
            ),
            model_profile=None,
        ),
        None,
    )
    assert side.linear_attention == "kda"
    assert set(attention_registry._LINEAR_ATTN_BACKENDS) >= {"kda", "gdn"}


def test_linear_backend_registration(isolated) -> None:
    def factory(server_args, config):
        return (server_args, config)

    registry.register_linear_attention_backend("fixture_linear", factory)
    assert attention_registry._LINEAR_ATTN_BACKENDS["fixture_linear"] is factory
    with pytest.raises(ValueError, match="already registered"):
        registry.register_linear_attention_backend("kda", factory)


class _FixtureRecipe(CacheRecipe):
    family = "fixture_family"

    @property
    def layer_types(self) -> tuple[str, ...]:
        return ()


def test_qwen35_mha_plugin_keeps_plane_layout(tmp_path, monkeypatch, isolated):
    from test.runtime.test_qwen_flat_kv import build_qwen_cache, qwen_gdn_config

    from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import FLAT_KV_PLANE

    profile = _profile(
        configure_attention=configure_mha_attention,
        cache_family=None,
        linear_attention=None,
        default_attention_backend=None,
        request_token_history=False,
    )

    def register():
        registry.register_model(
            FixtureForCausalLM,
            architectures=("Qwen3_5ForConditionalGeneration",),
            profile_factory=lambda _: profile,
            override=True,
        )

    _install(monkeypatch, _EntryPoint("qwen35-mha-fixture", register))
    monkeypatch.setenv("TOKENSPEED_QWEN_FLAT_KV", "1")
    built = build_qwen_cache(
        tmp_path,
        qwen_gdn_config(full_attention_interval=1),
        device="cpu",
        kv_dtype="bfloat16",
        speculative_algorithm=None,
        enable_memory_saver=False,
    )
    planes = {plane.plane_id for plane in built.token_to_kv_pool.arena.plan.planes}
    assert len(planes) > 1
    assert FLAT_KV_PLANE not in planes


def test_external_host_l2_storage_and_views(isolated, monkeypatch):
    from types import SimpleNamespace

    from tokenspeed.runtime.cache.host_storage import HostCacheStorage
    from tokenspeed.runtime.cache.transfer.layout import (
        CacheField,
        CacheGroupLayout,
        CacheTransferLayout,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

    registered_storage = {}

    class PinnedTensor(torch.Tensor):
        def is_pinned(self):
            storage = self.untyped_storage()
            return (
                registered_storage.get(storage.data_ptr()) == storage.nbytes()
                or super().is_pinned()
            )

    class Allocator:
        def allocate(self, nbytes):
            buffer = torch.arange(nbytes, dtype=torch.uint8, device="cpu")
            storage = buffer.untyped_storage()
            registered_storage[storage.data_ptr()] = storage.nbytes()
            return buffer.as_subclass(PinnedTensor)

    monkeypatch.setattr(registry, "_HOST_L2_ALLOCATORS", {})
    args = SimpleNamespace(device="fixture")
    assert registry.create_host_l2_allocator(args) is None
    registry.register_host_l2_allocator("fixture", lambda args: Allocator())
    allocator = registry.create_host_l2_allocator(args)
    field = CacheField("k", 0, 0, 32, 32)
    layout = CacheTransferLayout(
        2, (CacheGroupLayout("kv", 1, (field,)),), (object(),), (("k",),)
    )
    options = dict(
        group_specs=(
            CacheGroupSpec(
                "kv",
                "full_history",
                rows_per_page=1,
                entry_stride_tokens=1,
                replayable=False,
            ),
        ),
        num_host_lcm_blocks=2,
        block_alignment=1,
        align_host_buffer=False,
        register_chunk_bytes=0,
        register_serialize=False,
        numa_node=None,
        host_l2_allocator=allocator,
    )
    for conflict in (
        {"register_chunk_bytes": 4096},
        {"register_serialize": True},
        {"numa_node": 0},
        {"sleep_buffers": object()},
    ):
        with pytest.raises(ValueError, match="external Host L2 allocator"):
            HostCacheStorage(layout, **(options | conflict))
    storage = HostCacheStorage(layout, **options)
    tail = storage.host_buffer[32:]
    assert storage.host_buffer.is_pinned()
    assert tail.detach().is_pinned()
    for copy in (tail.clone(), tail.to(device="cpu", copy=True)):
        assert copy.tolist() == tail.tolist()
        assert not copy.is_pinned()
    del storage, allocator
    assert tail.tolist() == list(range(32, 64))
    assert tail.is_pinned()


def test_cache_recipe_and_pool_registration(isolated) -> None:
    registry.register_cache_recipe("fixture_family", _FixtureRecipe)
    assert recipe_setup._RECIPES["fixture_family"] is _FixtureRecipe
    with pytest.raises(ValueError, match="declares family"):
        registry.register_cache_recipe("other_family", _FixtureRecipe)

    calls = []

    def pool(spec, config, arena, *, num_layers, rank, field_layer_offset):
        calls.append((spec.family, num_layers, rank, field_layer_offset))
        return "pool"

    registry.register_cache_pool("fixture_family", pool)
    spec = SimpleNamespace(family="fixture_family")
    assert (
        pool_factory.create_cache_pool(spec, None, None, num_layers=3, rank=1) == "pool"
    )
    assert calls == [("fixture_family", 3, 1, 0)]
    with pytest.raises(TypeError, match="no cache pool"):
        pool_factory.create_cache_pool(
            SimpleNamespace(family="unregistered"), None, None, num_layers=1, rank=0
        )


def test_in_tree_paged_state_verify_is_a_recipe_fact() -> None:
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.kimi_k3 import (
        KimiK3Recipe,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.ordinary import (
        OrdinaryRecipe,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.qwen4_exp import (
        Qwen4ExpRecipe,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.qwen35 import (
        QwenGDNRecipe,
    )

    assert KimiK3Recipe.uses_paged_state_verify
    assert QwenGDNRecipe.uses_paged_state_verify
    assert Qwen4ExpRecipe.uses_paged_state_verify
    assert not OrdinaryRecipe.uses_paged_state_verify


class _FixtureDrafter:
    """Stands in for a BaseDrafter subclass; resolution never instantiates."""


class _FixtureNextN(torch.nn.Module):
    pass


def test_register_drafter_adds_an_algorithm() -> None:
    registry.register_drafter("FIXTURE_SPEC", _FixtureDrafter)
    try:
        assert "FIXTURE_SPEC" in drafter.registered_drafter_algorithms()
        drafter.validate_drafter_algorithm("FIXTURE_SPEC")
        assert (
            drafter.get_drafter_impl("FIXTURE_SPEC", torch.nn.Module())
            is _FixtureDrafter
        )
    finally:
        drafter._PLUGIN_DRAFTERS.pop("FIXTURE_SPEC", None)


def test_register_drafter_scopes_an_in_tree_algorithm_by_model_class() -> None:
    from tokenspeed.runtime.execution.drafter.eagle import Eagle

    registry.register_drafter("MTP", _FixtureDrafter, model_cls=_FixtureNextN)
    try:
        assert drafter.get_drafter_impl("MTP", _FixtureNextN()) is _FixtureDrafter
        # Other draft models keep the in-tree resolution.
        assert drafter.get_drafter_impl("MTP", torch.nn.Module()) is Eagle
    finally:
        drafter._PLUGIN_DRAFTERS.pop("MTP", None)


def test_lazy_drafter_scope_matches_subclasses_without_importing_other_models(
    monkeypatch,
):
    from tokenspeed.runtime.execution.drafter.eagle import Eagle

    class DerivedNextN(_FixtureNextN):
        pass

    monkeypatch.setattr(drafter, "_PLUGIN_DRAFTERS", {})
    registry.register_drafter(
        "MTP",
        ImportRef(__name__, "_FixtureDrafter"),
        model_cls=ImportRef(__name__, "_FixtureNextN"),
    )
    missing = ImportRef("unrelated_optional_vision_model", "VisionNextN")
    registry.register_drafter("MTP", missing, model_cls=missing)
    assert drafter.get_drafter_impl("MTP", DerivedNextN()) is _FixtureDrafter
    assert drafter.get_drafter_impl("MTP", torch.nn.Module()) is Eagle


def test_drafter_matches_loaded_public_alias_without_loading_other_exports(monkeypatch):
    class Public:
        NextN = _FixtureNextN

    exports = ModuleType("drafter_test_public_exports")
    exports.Public = Public

    def load_optional(name):
        raise AssertionError(f"dispatch loaded unrelated export {name}")

    exports.__getattr__ = load_optional
    monkeypatch.setitem(sys.modules, exports.__name__, exports)
    monkeypatch.setattr(drafter, "_PLUGIN_DRAFTERS", {})
    registry.register_drafter("PUBLIC_SCOPE_TEST", torch.nn.Identity)
    registry.register_drafter(
        "PUBLIC_SCOPE_TEST",
        _FixtureDrafter,
        model_cls=ImportRef(exports.__name__, "Public.NextN"),
    )
    registry.register_drafter(
        "PUBLIC_SCOPE_TEST",
        _FixtureDrafter,
        model_cls=ImportRef(exports.__name__, "Optional"),
    )
    assert (
        drafter.get_drafter_impl("PUBLIC_SCOPE_TEST", _FixtureNextN())
        is _FixtureDrafter
    )
    assert (
        drafter.get_drafter_impl("PUBLIC_SCOPE_TEST", torch.nn.Module())
        is torch.nn.Identity
    )


def test_drafter_refuses_stale_model_class_identity(monkeypatch):
    model = _FixtureNextN()
    scope = ImportRef(__name__, "_FixtureNextN")
    monkeypatch.setattr(sys.modules[__name__], "_FixtureNextN", torch.nn.Identity)
    monkeypatch.setattr(drafter, "_PLUGIN_DRAFTERS", {})
    registry.register_drafter("MTP", _FixtureDrafter, model_cls=scope)
    with pytest.raises(ValueError, match="different class"):
        drafter.get_drafter_impl("MTP", model)


def test_register_drafter_default_collides_with_in_tree() -> None:
    with pytest.raises(ValueError, match="already registered"):
        registry.register_drafter("MTP", _FixtureDrafter)
    assert "MTP" not in drafter._PLUGIN_DRAFTERS


def test_drafter_registration_unwinds_with_the_recording() -> None:
    with pytest.raises(RuntimeError, match="boom"):
        with registry.recording():
            registry.register_drafter("FIXTURE_SPEC", _FixtureDrafter)
            raise RuntimeError("boom")
    assert "FIXTURE_SPEC" not in drafter.registered_drafter_algorithms()


def test_profile_declares_attention_instances_per_layer() -> None:
    from tokenspeed.runtime.configs.model_config import _derive_num_attention_layers

    paired = _profile(attention_instances_per_layer=2)
    config = SimpleNamespace(architectures=["FixtureForCausalLM"])
    assert _derive_num_attention_layers(config, 14, paired) == 28
    assert _derive_num_attention_layers(config, 14, _profile()) == 14
    assert _derive_num_attention_layers(config, 14, None) == 14
    with pytest.raises(ValueError, match="attention_instances_per_layer"):
        _profile(attention_instances_per_layer=0)


def test_drafter_override_rollback_restores_the_prior_entry() -> None:
    class _SecondDrafter(_FixtureDrafter):
        pass

    registry.register_drafter(
        "FIXTURE_SPEC", _FixtureDrafter, defaults_to_base_checkpoint=False
    )
    try:
        with pytest.raises(RuntimeError, match="boom"):
            with registry.recording():
                registry.register_drafter(
                    "FIXTURE_SPEC",
                    _SecondDrafter,
                    defaults_to_base_checkpoint=True,
                    override=True,
                )
                raise RuntimeError("boom")
        entries = drafter._PLUGIN_DRAFTERS["FIXTURE_SPEC"]
        assert entries.default is _FixtureDrafter
        assert entries.defaults_to_base_checkpoint is False
    finally:
        drafter._PLUGIN_DRAFTERS.pop("FIXTURE_SPEC", None)


def test_cache_recipe_missing_family_declaration_is_rejected() -> None:
    class _UndeclaredRecipe(CacheRecipe):
        @property
        def layer_types(self) -> tuple[str, ...]:
            return ()

    with pytest.raises(ValueError, match="must declare family"):
        registry.register_cache_recipe("fixture_family", _UndeclaredRecipe)


def test_register_config_rolls_back_the_autoconfig_mirror(isolated) -> None:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    class _RollbackConfig(PretrainedConfig):
        model_type = "fixture_rollback_type"

    try:
        with pytest.raises(RuntimeError, match="boom"):
            with registry.recording():
                registry.register_config(
                    _RollbackConfig, model_type="fixture_rollback_type"
                )
                assert "fixture_rollback_type" in CONFIG_MAPPING._extra_content
                raise RuntimeError("boom")
        assert "fixture_rollback_type" not in CONFIG_MAPPING._extra_content
    finally:
        CONFIG_MAPPING._extra_content.pop("fixture_rollback_type", None)


def test_declared_draft_cache_family_must_match_a_custom_target() -> None:
    resolve = attention_registry._resolve_heterogeneous_draft_family

    # A draft profile declaring the target's own family shares its view.
    assert (
        resolve("fixture_family", "fixture_family", draft_family_declared=True) is None
    )
    # An in-tree draft without a profile rides the target recipe's draft
    # view (the in-tree NextN pattern).
    assert resolve("fixture_family", "mla", draft_family_declared=False) is None
    # A declared, different family is a layout contradiction.
    with pytest.raises(RuntimeError, match="declares cache family"):
        resolve("fixture_family", "mla", draft_family_declared=True)


def test_draft_profile_backend_default_lands_on_the_drafter_field() -> None:
    from tokenspeed.runtime.configs.model_config import _apply_attention_defaults
    from tokenspeed.runtime.utils.server_args import ServerArgs

    args = ServerArgs(model="x")
    _apply_attention_defaults(
        args,
        name="Fixture",
        default_backend="fixture_backend",
        is_draft_worker=True,
    )
    assert args.drafter_attention_backend == "fixture_backend"
    assert args.attention_backend is None
    _apply_attention_defaults(
        args,
        name="Fixture",
        default_backend="target_backend",
        is_draft_worker=False,
    )
    assert args.attention_backend == "target_backend"
    assert args.drafter_attention_backend == "fixture_backend"


def test_other_threads_wait_for_the_whole_load(isolated, monkeypatch) -> None:
    import threading

    entered, release = threading.Event(), threading.Event()
    seen_by_waiter: list[bool] = []

    def slow_register() -> None:
        entered.set()
        assert release.wait(timeout=10)
        registry.register_model(FixtureForCausalLM)

    _install(monkeypatch, _EntryPoint("slow", slow_register))

    loader = threading.Thread(target=plugins.ensure_loaded)
    loader.start()
    assert entered.wait(timeout=10)

    def wait_for_load() -> None:
        plugins.ensure_loaded()
        seen_by_waiter.append(
            registry.registered_model("FixtureForCausalLM") is not None
        )

    waiter = threading.Thread(target=wait_for_load)
    waiter.start()
    waiter.join(timeout=0.2)
    # The flag is already set, but the waiter must still block on the lock.
    assert waiter.is_alive()
    release.set()
    loader.join(timeout=10)
    waiter.join(timeout=10)
    assert seen_by_waiter == [True]


def test_autoconfig_mirror_honours_override_of_a_shipped_type(isolated) -> None:
    from transformers import LlamaConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    class _LlamaOverride(LlamaConfig):
        pass

    try:
        with pytest.raises(RuntimeError, match="boom"):
            with registry.recording():
                registry.register_config(
                    _LlamaOverride, model_type="llama", override=True
                )
                assert CONFIG_MAPPING["llama"] is _LlamaOverride
                raise RuntimeError("boom")
        assert CONFIG_MAPPING["llama"] is LlamaConfig
    finally:
        CONFIG_MAPPING._extra_content.pop("llama", None)


def test_autoconfig_mirror_degrades_when_transformers_moves_its_table(
    isolated, monkeypatch
) -> None:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    class _MovedConfig(PretrainedConfig):
        model_type = "fixture_moved_type"

    monkeypatch.delattr(CONFIG_MAPPING, "_extra_content")
    registry.register_config(_MovedConfig, model_type="fixture_moved_type")
    assert hf_transformers_utils._CONFIG_REGISTRY["fixture_moved_type"] is _MovedConfig


def test_profiled_linear_attention_without_linear_layers_is_rejected() -> None:
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["FixtureForCausalLM"]),
        model_profile=_profile(linear_attention="fixture_linear"),
    )
    with pytest.raises(ValueError, match="linear_layer_ids"):
        attention_registry._linear_attn_component(
            SimpleNamespace(), model_config, is_draft=False
        )
    model_config.model_profile = _profile(linear_attention=None)
    assert (
        attention_registry._linear_attn_component(
            SimpleNamespace(), model_config, is_draft=False
        )
        is None
    )


def test_attention_instances_per_layer_has_no_fallback() -> None:
    fields = dict(
        configure_attention=configure_mla_attention,
        create_attention_config=None,
        cache_family="fixture_family",
        linear_attention=None,
        default_attention_backend=None,
        request_token_history=False,
        is_multimodal=False,
        tokenizer_kwargs={},
    )
    with pytest.raises(TypeError, match="attention_instances_per_layer"):
        ModelProfile(**fields, numerics_envelopes=frozenset({"auto"}))


def test_loader_rejects_a_profile_from_another_architecture(
    isolated, monkeypatch
) -> None:
    from tokenspeed.runtime.model_loader.utils import get_model_architecture
    from tokenspeed.runtime.models.registry import ModelRegistry

    monkeypatch.setattr(ModelRegistry, "models", {"LlamaForCausalLM": torch.nn.Module})
    registry.register_model(FixtureForCausalLM)
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            architectures=["LlamaForCausalLM", "FixtureForCausalLM"]
        ),
        quantization=None,
        model_profile_architecture="FixtureForCausalLM",
    )
    with pytest.raises(ValueError, match="list the plugin architecture first"):
        get_model_architecture(model_config)
    model_config.hf_config.architectures = ["FixtureForCausalLM"]
    assert get_model_architecture(model_config) == (
        FixtureForCausalLM,
        "FixtureForCausalLM",
    )


def test_superseded_draft_profile_default_is_reported(caplog, monkeypatch) -> None:
    from tokenspeed.runtime.configs.model_config import (
        _apply_attention_defaults,
        logger,
    )
    from tokenspeed.runtime.utils.server_args import ServerArgs

    monkeypatch.setattr(logger, "propagate", True)
    args = ServerArgs(model="x")
    args.drafter_attention_backend = "target_choice"
    with caplog.at_level("INFO"):
        _apply_attention_defaults(
            args,
            name="Fixture",
            default_backend="draft_default",
            is_draft_worker=True,
        )
    assert args.drafter_attention_backend == "target_choice"
    assert "superseded" in caplog.text


def test_plugin_algorithm_without_a_draft_checkpoint_is_refused() -> None:
    registry.register_drafter(
        "FIXTURE_SPEC", _FixtureDrafter, defaults_to_base_checkpoint=True
    )
    try:
        args = SimpleNamespace(
            speculative_algorithm="FIXTURE_SPEC", speculative_draft_model_path=None
        )
        with pytest.raises(ValueError, match="--draft-model-path-use-base"):
            drafter.require_plugin_draft_checkpoint(args)
        args.speculative_draft_model_path = "/ckpt"
        drafter.require_plugin_draft_checkpoint(args)
        # In-tree algorithms keep server-args resolution's own defaulting.
        drafter.require_plugin_draft_checkpoint(
            SimpleNamespace(speculative_algorithm="EAGLE3")
        )
    finally:
        drafter._PLUGIN_DRAFTERS.pop("FIXTURE_SPEC", None)


def test_hybrid_kvp_accepts_builtin_groups_and_requires_history() -> None:
    from dataclasses import replace
    from test.runtime.conftest import kimi_recipe

    recipe = kimi_recipe(tp_size=8)
    config = recipe.attn_config
    recipe.attn_config = replace(
        config,
        device="cuda",
        kvp_size=8,
        kvp_group=tuple(range(8)),
        components=(
            replace(config.components[0], backend_name="flashmla"),
            *config.components[1:],
        ),
    )
    groups = tuple(group for group, _ in recipe.groups())

    def validate(cache_groups):
        attention_registry._validate_hybrid_kvp_cache(
            SimpleNamespace(
                cache_group_specs=cache_groups,
                memory_plan=SimpleNamespace(fields=()),
            ),
            kvp_size=8,
            num_target_layers=0,
        )

    validate(groups)
    with pytest.raises(ValueError, match="full-history cache group"):
        validate(tuple(g for g in groups if g.attn_kind == "state"))

    window_only = tuple(
        (
            replace(g, attn_kind="sliding_window", sliding_window_tokens=256)
            if g.attn_kind != "state"
            else g
        )
        for g in groups
    )
    with pytest.raises(ValueError, match="full-history cache group"):
        validate(window_only)

    history = next(g for g in groups if g.attn_kind != "state")
    for shard_count in (1, 8):
        window = replace(
            history,
            group_id="window",
            attn_kind="sliding_window",
            sliding_window_tokens=256,
            shard_count=shard_count,
        )
        with pytest.raises(ValueError, match="must be a full-history group"):
            validate((*groups, window))


def test_mla_dcp_checks_backend_capability(monkeypatch) -> None:
    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend

    kernel = Mock(side_effect=AssertionError("capability checks must not run kernels"))
    vendor_exports = {
        "tokenspeed_kernel.ops.attention.mha.cuda": {
            "flash_attn_varlen_func": kernel,
        },
        "tokenspeed_kernel.ops.attention.mha.flashinfer": {
            "BatchMLAPagedAttentionWrapper": kernel,
            "BatchPrefillWithRaggedKVCacheWrapper": kernel,
        },
        "tokenspeed_kernel.ops.attention.mla.cuda": {
            "flash_mla_with_kvcache": kernel,
            "flash_mla_sparse_fwd": kernel,
            "get_mla_metadata": kernel,
        },
    }
    path = os.path.join(
        os.path.dirname(attention_registry.__file__), "backends/paged/flashmla.py"
    )
    spec = util.spec_from_file_location("_runtime_plugins_flashmla", path)
    module = util.module_from_spec(spec)
    with monkeypatch.context() as isolated:
        for name, exports in vendor_exports.items():
            vendor = ModuleType(name)
            vendor.__dict__.update(exports)
            isolated.setitem(sys.modules, name, vendor)
        isolated.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)

    monkeypatch.setitem(
        attention_registry._BACKEND_REGISTRY,
        "fixture_dcp",
        ({AttentionArch.MLA}, module.FlashMLABackend),
    )
    attention_registry._validate_mla_dcp_backend("fixture_dcp", AttentionArch.MLA)
    monkeypatch.setitem(
        attention_registry._BACKEND_REGISTRY,
        "flashmla",
        ({AttentionArch.MLA}, AttentionBackend),
    )
    with pytest.raises(ValueError, match="supports_mla_dcp=False"):
        attention_registry._validate_mla_dcp_backend("flashmla", AttentionArch.MLA)


def test_named_trace_context_provider_and_registration_rollback():
    def generate_context(rid):
        return ("a" * 32, None) if rid == "ordinary-request" else None

    with pytest.raises(RuntimeError, match="rollback provider"):
        with registry.recording():
            registry.register_trace_provider("test-root-trace", generate_context)
            provider = registry.get_trace_provider("test-root-trace")
            assert provider("ordinary-request") == ("a" * 32, None)
            assert provider("other") is None
            with pytest.raises(ValueError, match="already registered"):
                registry.register_trace_provider("test-root-trace", generate_context)
            raise RuntimeError("rollback provider")
    with pytest.raises(ValueError, match="Unknown trace provider"):
        registry.get_trace_provider("test-root-trace")


def test_trace_context_provider_rejects_async_and_generators():
    async def async_provider(rid):
        return ("a" * 32, None)

    def generator_provider(rid):
        yield ("a" * 32, None)

    class AsyncProvider:
        async def __call__(self, rid):
            return ("a" * 32, None)

    for provider in (async_provider, generator_provider, AsyncProvider()):
        with pytest.raises(TypeError, match="synchronous"):
            registry.register_trace_provider("test-async-trace", provider)
    with pytest.raises(ValueError, match="Unknown trace provider"):
        registry.get_trace_provider("test-async-trace")


def test_post_model_init_hook_snapshot_order_and_rollback():
    calls = []
    before = registry.get_post_model_init_hooks()

    with pytest.raises(RuntimeError, match="undo hooks"):
        with registry.recording() as record:
            registry.register_post_model_init_hook(
                "test.z", lambda context: calls.append("z")
            )
            registry.register_post_model_init_hook(
                "test.a", lambda context: calls.append("a")
            )
            snapshot = registry.get_post_model_init_hooks()
            registry.register_post_model_init_hook(
                "test.m", lambda context: calls.append("m")
            )
            for hook in snapshot:
                if hook not in before:
                    hook(None)
            assert calls == ["a", "z"]
            calls.clear()
            for hook in registry.get_post_model_init_hooks():
                if hook not in before:
                    hook(None)
            assert calls == ["a", "m", "z"]
            assert record.names["post_model_init"] == ["test.z", "test.a", "test.m"]
            with pytest.raises(ValueError, match="already registered"):
                registry.register_post_model_init_hook("test.a", lambda context: None)
            raise RuntimeError("undo hooks")
    assert registry.get_post_model_init_hooks() == before


def test_post_model_init_hook_rejects_async_and_generators():
    async def async_hook(context):
        pass

    def generator_hook(context):
        yield

    class AsyncHook:
        async def __call__(self, context):
            pass

    for hook in (async_hook, generator_hook, AsyncHook()):
        with pytest.raises(TypeError, match="synchronous"):
            registry.register_post_model_init_hook("test.invalid", hook)


def test_non_ascend_backend_resolution_without_ascend_helpers():
    import subprocess
    import sys

    from tokenspeed_kernel.platform import current_platform

    if current_platform().is_npu:
        pytest.skip("This check covers non-Ascend backend resolution")
    program = """
import importlib.abc
import sys

class MissingAscendHelpers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in (
            "tokenspeed.runtime.layers.attention.backends.paged.ascend_dsa",
            "tokenspeed.runtime.layers.attention.backends.paged.ascend_mla",
            "tokenspeed_kernel.ops.attention.ascend_qcp_prefill_workspace",
        ):
            raise ModuleNotFoundError("Ascend helpers are unavailable", name=fullname)

sys.meta_path.insert(0, MissingAscendHelpers())
from tokenspeed.runtime.configs.attention import AttentionArch
from tokenspeed.runtime.layers.attention.registry import _get_backend_cls

for arch in (AttentionArch.MHA, AttentionArch.MLA, AttentionArch.DSA):
    _get_backend_cls(None, arch)
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_lazy_cache_recipe_still_validates_its_family(isolated):
    registry.register_cache_recipe(
        "other_family", ImportRef(__name__, "_FixtureRecipe")
    )
    with pytest.raises(ValueError, match="declares family 'fixture_family'"):
        recipe_setup.cache_recipe("other_family")
