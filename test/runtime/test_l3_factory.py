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

"""The L3 settings the data plane resolves for the engine host: namespace
identity, the Host pool and the store, and the executor they start
(``tokenspeed_engine.L3Executor``)."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from test.l3_test_utils import StorageOp, run_storage

import pytest
import torch
from tokenspeed_engine import L3Executor
from tokenspeed_engine.scheduler import StorageKind
from transformers import Qwen3Config

from tokenspeed.runtime.cache.host_storage import HostCacheResources, HostCacheStorage
from tokenspeed.runtime.cache.l3.factory import (
    _kv_producer_options,
    cache_deployment_id,
    l3_settings,
)
from tokenspeed.runtime.cache.transfer.layout import (
    CacheField,
    CacheGroupLayout,
    CacheTransferLayout,
)
from tokenspeed.runtime.cache.transfer.ownership import BlockOwnerTranslation
from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    CacheFieldLayout,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    CacheGroupLayout as MemoryGroupLayout,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    CacheMemoryPlan,
    CachePlaneLayout,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec
from tokenspeed.runtime.utils.server_args import ServerArgs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=10,
    suite="runtime-1gpu",
    nightly=False,
    disabled=None,
    disabled_on_runners=None,
    disabled_on_runners_reason=None,
)


def checkpoint(path: Path, *, payload: bytes) -> None:
    path.mkdir()
    Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
    ).save_pretrained(path)
    # The factory fingerprints local bytes; it never deserializes model weights.
    (path / "model.safetensors").write_bytes(payload)


@pytest.fixture
def construction(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("the pinned Host pool needs a CUDA device")
    path = tmp_path / "target"
    checkpoint(path, payload=b"target-checkpoint")
    args = ServerArgs(
        model=str(path),
        device="cuda",
        dtype="bfloat16",
        world_size=1,
        nprocs_per_node=1,
        attention_backend="triton",
        kvstore_storage_backend="memory",
        weight_version="v1",
    )
    args.mapping.rank = 0
    model = ModelConfig(
        str(path),
        server_args=args,
        model_override_args='{"rope_scaling": null}',
        dtype="bfloat16",
    )
    groups = (CacheGroupLayout("full", 1, (CacheField("layer.0.k", 0, 0, 4, 4),)),)
    # Sixteen 4-byte LCM blocks; the device buffer only shapes the layout.
    storage = HostCacheStorage(
        CacheTransferLayout(
            num_lcm_blocks=16,
            groups=groups,
            buffers=(torch.zeros(68, dtype=torch.uint8),),
            consumers=(("layer.0.k",),),
        ),
        register_chunk_bytes=0,
        register_serialize=False,
        numa_node=None,
        group_specs=(
            CacheGroupSpec(
                "full",
                "full_history",
                rows_per_page=1,
                entry_stride_tokens=2,
                replayable=False,
            ),
        ),
        num_host_lcm_blocks=16,
        block_alignment=1,
        align_host_buffer=False,
        host_l2_allocator=None,
    )
    host_cache = HostCacheResources(
        storage=storage,
        ownership=BlockOwnerTranslation(
            shard_counts=(1,),
            device_virtual_counts=(17,),
            host_virtual_counts=(17,),
            rank=0,
        ),
        groups=groups,
        memory_plan=CacheMemoryPlan(
            prefix_granularity=2,
            lcm_block_bytes=4,
            num_lcm_blocks=16,
            groups=(MemoryGroupLayout("full", 1, 16),),
            planes=(CachePlaneLayout("kv", 4, 0),),
            fields=(
                CacheFieldLayout(
                    "full", "layer.0.k", "kv", (1, 1, 2), "bfloat16", 0, 4
                ),
            ),
        ),
        attention_backend_name="triton",
        draft_attention_backend_name="",
    )
    return args, model, storage, {"host_cache": host_cache, "world_cpu_group": None}


def test_live_peer_identity_without_checkpoint_shards(construction):
    args, model, _, kwargs = construction
    shard = Path(model.model_path, "model.safetensors")
    shard.unlink()
    before = cache_deployment_id(args, model, model, for_peer=True, **kwargs)
    shard.write_bytes(b"replaced live weights")
    assert cache_deployment_id(args, model, model, for_peer=True, **kwargs) == before


def test_settings_place_the_shared_host_pool(construction):
    args, model, storage, factory_kwargs = construction
    settings = l3_settings(args, model, None, **factory_kwargs, state_checkpoints=False)
    assert settings.host_buffer == storage.host_buffer.data_ptr()
    assert settings.host_buffer_bytes == 64
    assert settings.groups == ((1, 4, 1),)
    assert (settings.lcm_block_bytes, settings.num_lcm_blocks) == (4, 16)
    assert (settings.owner_rank, settings.tp_rank) == (0, 0)
    assert (settings.backend, settings.mooncake) == ("memory", None)
    assert settings.runtime.scheduler.max_host_blocks <= storage.num_host_lcm_blocks


def test_settings_prefetch_whole_prompts_for_state_layouts(construction):
    args, model, _, factory_kwargs = construction
    plain = l3_settings(
        args, model, None, **factory_kwargs, state_checkpoints=False
    ).runtime.scheduler
    state = l3_settings(
        args, model, None, state_checkpoints=True, **factory_kwargs
    ).runtime.scheduler
    assert plain.max_prefetch_tokens == 8192
    assert state.max_prefetch_tokens == max(
        model.context_len, plain.min_prefetch_tokens
    )


def test_settings_start_an_executor_over_the_shared_host_pool(construction):
    args, model, storage, factory_kwargs = construction
    executor = L3Executor(
        l3_settings(args, model, None, **factory_kwargs, state_checkpoints=False)
    )
    # The pinned pool starts uninitialized.
    host = storage.host_buffer
    host.zero_()
    key = [(0, "prefix", 0)]
    try:
        host[:4] = torch.frombuffer(bytearray(b"KV01"), dtype=torch.uint8)
        put = run_storage(executor, StorageOp(1, StorageKind.Put, key, [1]))
        assert put[1:] == ([True], True, [False])
        host[:4] = torch.frombuffer(bytearray(b"xxxx"), dtype=torch.uint8)
        get = run_storage(executor, StorageOp(2, StorageKind.Get, key, [1]))
        assert get[1:] == ([True], True, [False])
        assert bytes(host[:8].tolist()) == b"KV01" + bytes(4)
        assert executor.delete_namespace()
    finally:
        executor.close(5.0)


def test_settings_freeze_namespace_inputs_before_weight_version_switch(construction):
    args, model, _, factory_kwargs = construction
    executor = L3Executor(
        l3_settings(args, model, None, **factory_kwargs, state_checkpoints=False)
    )
    try:
        original = executor.key_prefix()
        executor.set_weight_version("v2")
        expected = executor.key_prefix()
        assert expected != original
        executor.set_weight_version("v1")
        model.model_override_args["new_override"] = {"nested": [1, 2]}
        args.disable_tf32 = not args.disable_tf32
        factory_kwargs["host_cache"] = replace(
            factory_kwargs["host_cache"], attention_backend_name="changed-backend"
        )
        executor.set_weight_version("v2")
        assert executor.key_prefix() == expected
        changed = L3Executor(
            l3_settings(args, model, None, **factory_kwargs, state_checkpoints=False)
        )
        try:
            changed.set_weight_version("v2")
            assert changed.key_prefix() != expected
        finally:
            changed.close(5.0)
    finally:
        executor.close(5.0)


def test_settings_separate_yarn_frequency_devices(construction):
    args, model, _, factory_kwargs = construction
    args.yarn_ramp_mask_device = "cpu"
    args.yarn_frequency_device = "cpu"
    cpu = l3_settings(args, model, None, **factory_kwargs, state_checkpoints=False)
    args.yarn_frequency_device = "cuda"
    cuda = l3_settings(args, model, None, **factory_kwargs, state_checkpoints=False)
    assert cpu.deployment_id != cuda.deployment_id
    args.yarn_frequency_device = "cpu"
    assert (
        l3_settings(
            args, model, None, **factory_kwargs, state_checkpoints=False
        ).deployment_id
        == cpu.deployment_id
    )


def test_settings_include_the_draft_checkpoint_identity(construction, tmp_path):
    args, model, _, factory_kwargs = construction
    path = tmp_path / "draft"
    checkpoint(path, payload=b"draft-checkpoint")
    draft = ModelConfig(
        str(path), server_args=args, model_override_args="{}", dtype="bfloat16"
    )
    target_only = l3_settings(
        args, model, None, **factory_kwargs, state_checkpoints=False
    )
    with_draft = l3_settings(
        args, model, draft, **factory_kwargs, state_checkpoints=False
    )
    assert not target_only.has_draft and with_draft.has_draft
    assert target_only.deployment_id != with_draft.deployment_id


@pytest.mark.parametrize("multimodal", [False, True], ids=["text", "multimodal"])
def test_fp8_prefill_separates_shared_cache_and_peers(construction, multimodal):
    from tokenspeed.runtime.configs.qwen4_exp_config import (
        Qwen4ExpConfig,
        Qwen4ExpTextConfig,
    )
    from tokenspeed.runtime.utils.env import envs

    args, _, _, kwargs = construction
    config = Qwen4ExpTextConfig(
        architectures=["Qwen4ExpForCausalLM"],
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
    )
    if multimodal:
        config = Qwen4ExpConfig(
            text_config=config, architectures=["Qwen4ExpForConditionalGeneration"]
        )
    config.save_pretrained(args.model)
    flag = envs.TOKENSPEED_QWEN4_EXP_FP8_PREFILL
    with flag.override(False):
        bf16 = ModelConfig(args.model, server_args=args, dtype="bfloat16")
    with flag.override(True):
        fp8 = ModelConfig(args.model, server_args=args, dtype="bfloat16")

    # Identity follows each resolved target even after its environment changes.
    for peer in (False, True):
        baseline = cache_deployment_id(args, bf16, None, for_peer=peer, **kwargs)
        assert cache_deployment_id(args, fp8, None, for_peer=peer, **kwargs) != baseline


def test_settings_separate_the_qsa_bf16_prefill_scratch(construction):
    args, model, _, factory_kwargs = construction
    # Off, the producer facts are those of a build without the option, so
    # existing deployments keep their identity.
    assert "enable_qsa_prefill_bf16_scratch" not in _kv_producer_options(
        args, draft_dtype="", plugin_runtime_config=False
    )
    without = l3_settings(args, model, None, **factory_kwargs, state_checkpoints=False)
    args.enable_qsa_prefill_bf16_scratch = True
    with_scratch = l3_settings(
        args, model, None, **factory_kwargs, state_checkpoints=False
    )
    # Large prefill calls attend through another kernel.
    assert with_scratch.deployment_id != without.deployment_id


@pytest.mark.parametrize("for_peer", [False, True], ids=["l3", "peer"])
def test_cache_identity_rejects_model_override_of_numerics(construction, for_peer):
    class ConflictingConfig(Qwen3Config):
        def kv_producer_options(self, args, *, quantization):
            return {"numerics": "auto"}

    args, model, _, kwargs = construction
    args.numerics = "rl-bitwise"
    model.hf_config = ConflictingConfig()
    with pytest.raises(ValueError, match="numerics"):
        cache_deployment_id(args, model, None, for_peer=for_peer, **kwargs)


@pytest.mark.parametrize("for_peer", [False, True], ids=["l3", "peer"])
def test_muse_cache_identity_tracks_owned_prefill(construction, for_peer, request):
    from test.runtime.test_muse_spark_monokernel_seam import _config, _mapping

    from tokenspeed_kernel.platform import ArchVersion, Platform, current_platform

    from tokenspeed.runtime.distributed.mapping import Mapping

    args, model, _, kwargs = construction
    args.mapping = _mapping(8, 1)
    original = current_platform()
    request.addfinalizer(lambda: Platform.override(original))
    Platform.override(replace(original, vendor="amd", arch_version=ArchVersion(9, 5)))

    def identity(chunk_size):
        args.chunked_prefill_size = chunk_size
        return cache_deployment_id(args, model, None, for_peer=for_peer, **kwargs)

    # At expert TP8 the larger owned-row limit requires column-split weights.
    assert identity(8192) == identity(24576)
    # With default collectives, the 8192-row limit adds no producer options.
    legacy = identity(8192)
    model.hf_config = _config()
    assert identity(8192) == legacy
    assert identity(8192) == identity(24576)
    model.quantization = "mxfp4"
    args.moe_mxfp4_fp8_activation = True
    assert identity(8192) == identity(24576)
    args.moe_mxfp4_fp8_activation = False
    args.numerics = "rl-bitwise"
    assert identity(8192) == identity(24576)

    args.numerics = "auto"
    large = identity(24576)
    assert len({identity(8192), identity(16384), large}) == 3
    assert identity(32768) == large
    for chunk in (8192, 24576):
        default = identity(chunk)
        args.owned_attention_output = "all-to-all"
        heads = identity(chunk)
        args.owned_attention_output = "reduce-scatter"
        args.prefill_collective_payload = "int8-block16"
        assert len({default, heads, identity(chunk)}) == 3
        args.prefill_collective_payload = "bf16"

    # Expert parallelism follows the chunk even without MXFP4 weights.
    model.quantization = None
    for tp in (4, 8):
        args.mapping = Mapping(
            rank=0,
            world_size=tp,
            attn_tp_size=tp,
            moe_tp_size=1,
            moe_ep_size=tp,
            nprocs_per_node=tp,
            nnodes=1,
        )
        assert identity(8192) != identity(24576)
        assert identity(24576) == identity(32768)


def test_settings_separate_plugin_execution_options(construction):
    from dataclasses import dataclass

    from tokenspeed.runtime.plugins.registry import (
        recording,
        register_extra_server_args,
    )

    @dataclass(frozen=True)
    class Options:
        fixture_arithmetic: str = "native"

    args, model, _, factory_kwargs = construction
    original = l3_settings(args, model, None, **factory_kwargs, state_checkpoints=False)
    model.runtime_config = Options()
    default_policy = l3_settings(
        args, model, None, **factory_kwargs, state_checkpoints=False
    )
    assert default_policy.deployment_id != original.deployment_id
    with recording() as registration:
        register_extra_server_args("l3_fixture", Options, validate=None)
    try:
        native = replace(args, extra_server_args={"fixture_arithmetic": "native"})
        precise = replace(args, extra_server_args={"fixture_arithmetic": "bitwise"})
        native.mapping.rank = args.mapping.rank
        precise.mapping.rank = args.mapping.rank
        left = l3_settings(
            native, model, None, **factory_kwargs, state_checkpoints=False
        )
        right = l3_settings(
            precise, model, None, **factory_kwargs, state_checkpoints=False
        )
        assert left.deployment_id != right.deployment_id
        snapshot = _kv_producer_options(
            native, draft_dtype="", plugin_runtime_config=True
        )
        native.extra_server_args["fixture_arithmetic"] = "bitwise"
        assert snapshot["extra_server_args"]["fixture_arithmetic"] == "native"
    finally:
        for undo in reversed(registration.undo):
            undo()


def test_settings_ignore_flat_kv_flag_for_an_unchanged_layout(
    construction, monkeypatch
):
    args, model, _, factory_kwargs = construction
    monkeypatch.setenv("TOKENSPEED_QWEN_FLAT_KV", "1")
    with_flat_kv = l3_settings(
        args, model, None, **factory_kwargs, state_checkpoints=False
    )
    monkeypatch.setenv("TOKENSPEED_QWEN_FLAT_KV", "0")
    without_flat_kv = l3_settings(
        args, model, None, **factory_kwargs, state_checkpoints=False
    )
    assert with_flat_kv.deployment_id == without_flat_kv.deployment_id


def test_qwen4_flat_and_ordinary_layouts_have_distinct_namespaces(
    construction, monkeypatch
):
    from test.runtime.test_flat_kv_cache import _qwen4_exp_pool

    from tokenspeed.runtime.cache.l3.identity import (
        cache_layout_signature,
        storage_deployment_id,
    )
    from tokenspeed.runtime.cache.transfer.layout import combine_cache_transfer_layouts

    args, _, _, _ = construction
    identities = {}
    for flat in (False, True):
        _, arena, (target, draft) = _qwen4_exp_pool(
            flat=flat,
            device="cpu",
            kv_dtype=torch.bfloat16,
            draft_num_kv_heads=2,
        )
        layout = combine_cache_transfer_layouts(
            target.cache_transfer_layout(),
            draft.cache_transfer_layout(),
            group_ids=tuple(group.group_id for group in arena.plan.groups),
        )
        signature = cache_layout_signature(layout, cache_dtype="bfloat16")
        for flag in (False, True):
            monkeypatch.setenv("TOKENSPEED_QWEN_FLAT_KV", "1" if flag else "0")
            identities[flat, flag] = storage_deployment_id(
                "qwen4-exp-test",
                revision="checkpoint",
                model_overrides={},
                cache_signature=signature,
                pipeline_rank=0,
                attn_tp_size=1,
                group_shard_counts=(1,) * len(layout.groups),
                draft_model="qwen4-exp-draft-test",
                draft_revision="checkpoint",
                cache_quantization="bfloat16",
                runtime_compat="test",
                attention_backend="mha",
                draft_attention_backend="mha",
                skip_softmax_threshold=0.0,
                eagle3_layers_to_capture=(),
                kv_producer=_kv_producer_options(
                    args, draft_dtype="bfloat16", plugin_runtime_config=False
                ),
            )
    assert identities[False, False] == identities[False, True]
    assert identities[True, False] == identities[True, True]
    assert identities[False, False] != identities[True, False]


def test_settings_refuse_head_partitioned_payload_on_cyclic_owners(construction):
    args, model, _, factory_kwargs = construction
    ownership = BlockOwnerTranslation(
        shard_counts=(2,),
        device_virtual_counts=(17,),
        host_virtual_counts=(17,),
        rank=0,
    )
    factory_kwargs["host_cache"] = replace(
        factory_kwargs["host_cache"], ownership=ownership
    )
    with pytest.raises(ValueError, match="layer.0.k is head-partitioned"):
        l3_settings(args, model, None, **factory_kwargs, state_checkpoints=False)


def test_settings_validate_limits_against_actual_host_capacity(construction):
    args, model, storage, factory_kwargs = construction
    args.kvstore_storage_backend_extra_config = json.dumps(
        {"async": {"max_host_blocks": storage.num_host_lcm_blocks + 1}}
    )
    with pytest.raises(ValueError, match="exceeds the Host pool's blocks"):
        l3_settings(args, model, None, **factory_kwargs, state_checkpoints=False)


def test_unconfigured_storage_needs_neither_host_memory_nor_checkpoint_io(construction):
    args, model, _, _ = construction
    args.kvstore_storage_backend = None
    Path(model.model_path, "model.safetensors").unlink()
    assert (
        l3_settings(
            args,
            model,
            None,
            host_cache=None,
            world_cpu_group=None,
            state_checkpoints=False,
        )
        is None
    )


def test_configured_storage_requires_host_memory(construction):
    args, model, _, _ = construction
    with pytest.raises(ValueError, match="requires a Host L2 allocation"):
        l3_settings(
            args,
            model,
            None,
            host_cache=None,
            world_cpu_group=None,
            state_checkpoints=False,
        )


def test_an_unknown_store_is_refused(construction):
    args, model, _, factory_kwargs = construction
    args.kvstore_storage_backend = "nfs"
    with pytest.raises(ValueError, match="unsupported KVStore storage backend"):
        l3_settings(args, model, None, **factory_kwargs, state_checkpoints=False)


def check_mooncake_errors(monkeypatch, settings, backend_option):
    with monkeypatch.context() as patch:
        patch.delenv("TOKENSPEED_MOONCAKE_STORE_LIBRARY", raising=False)
        patch.setitem(sys.modules, "mooncake", None)
        with pytest.raises(ImportError, match=f"{backend_option} mooncake"):
            settings()
        patch.setenv("TOKENSPEED_MOONCAKE_STORE_LIBRARY", "/opt/libmooncake_store.so")
        patch.delenv("MOONCAKE_MASTER", raising=False)
        patch.delenv("MOONCAKE_CLIENT", raising=False)
        with pytest.raises(ValueError, match=f"{backend_option}-extra-config"):
            settings()


def test_mooncake_settings_take_this_ranks_segment_share(construction, monkeypatch):
    args, model, _, factory_kwargs = construction
    args.kvstore_storage_backend = "mooncake"
    check_mooncake_errors(
        monkeypatch,
        lambda: l3_settings(args, model, None, **factory_kwargs),
        "--kvstore-storage-backend",
    )
    monkeypatch.setenv("TOKENSPEED_MOONCAKE_STORE_LIBRARY", "/opt/libmooncake_store.so")
    args.kvstore_storage_backend_extra_config = json.dumps(
        {
            "master_server_address": "127.0.0.1:50051",
            "global_segment_size": "2gb",
            "tenant_id": "tenant-a",
        }
    )
    mooncake = l3_settings(
        args, model, None, **factory_kwargs, state_checkpoints=False
    ).mooncake
    assert mooncake.library == "/opt/libmooncake_store.so"
    assert mooncake.master_server_address == "127.0.0.1:50051"
    assert mooncake.global_segment_size == 2 * 1024**3
    assert mooncake.tenant_id == "tenant-a"


def test_settings_resolve_draft_eagle_layers_and_explicit_override(
    construction, tmp_path
):
    args, model, _, factory_kwargs = construction
    path = tmp_path / "draft-eagle"
    checkpoint(path, payload=b"draft-checkpoint")
    config_path = path / "config.json"
    config = json.loads(config_path.read_text())
    config["eagle_config"] = {"eagle_aux_hidden_state_layer_ids": [0]}
    config_path.write_text(json.dumps(config))
    draft = ModelConfig(
        str(path), server_args=args, model_override_args="{}", dtype="bfloat16"
    )
    args.speculative_algorithm = "EAGLE3"
    args.eagle3_layers_to_capture = None
    automatic = l3_settings(
        args, model, draft, **factory_kwargs, state_checkpoints=False
    )
    args.eagle3_layers_to_capture = [0]
    explicit = l3_settings(
        args, model, draft, **factory_kwargs, state_checkpoints=False
    )
    args.eagle3_layers_to_capture = [1]
    changed = l3_settings(args, model, draft, **factory_kwargs, state_checkpoints=False)
    assert automatic.deployment_id == explicit.deployment_id
    assert changed.deployment_id != automatic.deployment_id


def test_encoder_store_reuses_complete_pages_across_replicas(tmp_path, monkeypatch):
    from transformers import Qwen3_5Config

    from tokenspeed.runtime.cache.embedding_cache import EmbeddingStorage
    from tokenspeed.runtime.cache.l2.embedding import PAGE_BYTES
    from tokenspeed.runtime.cache.l3.embedding import embedding_l3
    from tokenspeed.runtime.epd.encode_host import EncodeDataPlane, SendRing
    from tokenspeed.runtime.execution.device import EncoderModelFacts

    path = tmp_path / "encoder"
    Qwen3_5Config(
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config={
            "hidden_size": 16,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_hidden_layers": 1,
            "head_dim": 8,
        },
        vision_config={"out_hidden_size": 16},
    ).save_pretrained(path)
    (path / "model.safetensors").write_bytes(b"vision")
    args = ServerArgs(
        model=str(path),
        device="cuda",
        dtype="bfloat16",
        world_size=1,
        nprocs_per_node=1,
        attention_backend="triton",
        disaggregation_mode="encode",
        encoder_storage_backend="memory",
        weight_version="v1",
    )
    args.mapping.rank = 0
    model = ModelConfig(str(path), server_args=args, dtype="bfloat16")

    def settings(cache, options, *, group=None):
        args.encoder_storage_backend_extra_config = json.dumps(options)
        return embedding_l3(
            args,
            model,
            cache=cache,
            output=EncoderModelFacts(
                device="cpu", hidden=16, num_deepstack=1, dtype=torch.bfloat16
            ),
            tp_group=group,
        )

    def replica(pages):
        return EmbeddingStorage(2 * PAGE_BYTES, pages * PAGE_BYTES, torch.device("cpu"))

    options = {"processor_id": "v1"}
    with pytest.raises(ValueError, match="--encoder-storage-backend-extra-config"):
        settings(replica(4), [])
    with pytest.raises(ValueError, match="processor_id"):
        settings(replica(4), {})
    with pytest.raises(ValueError, match="twice"):
        settings(replica(3), options)
    writer, reader = replica(4), replica(4)
    with monkeypatch.context() as patch:
        patch.setattr(args, "encoder_storage_backend", "mooncake")
        check_mooncake_errors(
            patch, lambda: settings(writer, options), "--encoder-storage-backend"
        )
    with pytest.raises(ValueError, match="max_prefetch_tokens"):
        settings(writer, {**options, "async": {"max_prefetch_tokens": 1}})
    tuned = settings(writer, {**options, "async": {"wait_timeout_ms": 17}})
    assert tuned.store.runtime.scheduler.wait_timeout_us == 17_000

    # Emulate two TP peers exchanging startup facts without a process group.
    peers = []

    def gather(results, local, *, group):
        if not peers:
            peers.append(local)
        results[:] = [peers[0], local]

    with monkeypatch.context() as patch:
        patch.setattr(torch.distributed, "get_world_size", lambda group: 2)
        patch.setattr(torch.distributed, "get_rank", lambda group: len(peers))
        patch.setattr(torch.distributed, "all_gather_object", gather)
        settings(writer, options, group=object())
        settings(reader, options, group=object())
        # Vary each limit independently of the derived defaults.
        for override in (
            {"max_operations": 16},
            {"queue_high_operations": 9},
            {"queue_low_operations": 3},
            {"queue_high_bytes": 512 * 1024**2},
            {"queue_low_bytes": 64 * 1024**2},
            {"operation_high_age_ms": 600},
            {"operation_low_age_ms": 200},
        ):
            with pytest.raises(ValueError, match="budgets"):
                settings(reader, {**options, "async": override}, group=object())
        with pytest.raises(ValueError, match="budgets"):
            settings(
                replica(6), {**options, "async": {"max_host_blocks": 2}}, group=object()
            )
        patch.setattr(args, "weight_version", "v2")
        with pytest.raises(ValueError, match="weight version"):
            settings(reader, options, group=object())

    first, second = settings(writer, options), settings(reader, options)
    changed = settings(reader, {"processor_id": "v2"})
    assert first.store.deployment_id != changed.store.deployment_id
    assert first.store.runtime.scheduler.wait_timeout_us == 50_000

    def plane(cache, storage):
        return EncodeDataPlane(
            model=None,
            cache=cache,
            storage=storage,
            ring=SendRing(
                slots=1,
                slot_bytes=PAGE_BYTES,
                deepstack=True,
                device="cpu",
                http_rvq=False,
            ),
            device="cpu",
            tp_cpu_group=None,
        )

    source, target = plane(writer, first), plane(reader, second)
    put, get = L3Executor(first.store), L3Executor(second.store)
    rows = 2 * PAGE_BYTES // 64
    main = torch.ones((rows, 16), dtype=torch.bfloat16)
    deep = torch.full_like(main, -2)
    keys = [(0, "image", 0), (0, "image", 1)]
    try:
        writer.host.buffer.fill_(255)
        writer.stage(1, (main, deep))
        source.apply_cache([], [], (1, 1), [], [], (10, (1, [2, 0]), []))
        source.drain_cache()
        assert source.completed_copies() == [10]
        assert source.completed_copies() == []
        assert run_storage(put, StorageOp(1, StorageKind.Put, keys, [3, 1]))[1] == [
            True,
            True,
        ]
        assert run_storage(get, StorageOp(2, StorageKind.Get, keys, [2, 4]))[1] == [
            True,
            True,
        ]
        target.apply_cache([(1, [1, 3])], [], None, [], [], (11, None, [(1, rows)]))
        assert target.completed_copies() == [11]
        [(_, restored)] = reader.apply([], [(2, 1)], None, [], [])
        assert torch.equal(restored[0], main)
        assert torch.equal(restored[1], deep)
        assert put.delete_namespace()
    finally:
        get.close(5.0)
        put.close(5.0)
