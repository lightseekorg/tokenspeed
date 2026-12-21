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

"""Peer prefix sharing's startup values (``tokenspeed.runtime.cache.peer``):
the geometry a peer reads this rank's cache blocks by, checked against the
Host pool's own offsets and the Device layout's own, and the server
arguments it runs with."""

from __future__ import annotations

import argparse
import os
import sys

import pytest
import torch

# CI registration (AST-parsed, runtime no-op).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.cache.host_storage import HostCacheStorage  # noqa: E402
from tokenspeed.runtime.cache.peer import (  # noqa: E402
    build_peer_geometry,
    peer_host_regions,
    peer_incarnation,
    peer_scheduler_config,
    peer_semantic_id,
    remappable_peer_state_abi,
)
from tokenspeed.runtime.cache.transfer.layout import (  # noqa: E402
    CacheField,
    CacheGroupLayout,
    CacheTransferLayout,
)
from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (  # noqa: E402
    CacheGroupSpec,
    peer_transfer_specs,
)
from tokenspeed.runtime.utils.server_args import ServerArgs  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

NUM_LCM_BLOCKS = 6


def test_peer_identity_binds_the_generation_and_effective_state_encoding():
    abi = {"state": "native-kda-v1", "index_rope": False}
    base = peer_semantic_id("model", None, "7", abi)
    assert len(base) == 32
    assert peer_semantic_id("model", "main", "7", dict(reversed(abi.items()))) == base
    assert peer_semantic_id("another-model", None, "7", abi) != base
    assert peer_semantic_id("model", None, "8", abi) != base
    assert peer_semantic_id("model", None, "7", {**abi, "index_rope": True}) != base
    assert peer_semantic_id("model", "main", "default", abi) == b""
    assert len(peer_semantic_id("model", "a" * 40, "default", abi)) == 32
    assert peer_semantic_id("model", None, "7", None) == b""
    pair = peer_semantic_id("model", None, "7", abi, paired_weights=True)
    assert len(pair) == 32 and pair != base
    assert peer_semantic_id("model", None, "8", abi, paired_weights=True) != pair
    assert (
        peer_semantic_id("model", "a" * 40, "default", abi, paired_weights=True) == b""
    )


def test_peer_host_region_plans_cover_the_pool_without_splitting_a_parent():
    assert peer_host_regions(100, 42, 6, None) == ((100, 42),)
    assert peer_host_regions(100, 42, 6, lambda length, parent: (24, 18)) == (
        (100, 24),
        (124, 18),
    )


@pytest.mark.parametrize("lengths", [(12,), (18, 25), (17, 25), (0, 42), (-6, 48)])
def test_invalid_peer_host_registration_plans_are_refused(lengths):
    with pytest.raises(ValueError, match="(region|regions)"):
        peer_host_regions(100, 42, 6, lambda *_: lengths)


def test_release_only_loaded_checkpoint_file_pages(tmp_path, monkeypatch):
    from tokenspeed.runtime.cache.l2.executor import release_checkpoint_file_cache

    shard = tmp_path / "model.safetensors"
    shard.write_bytes(b"weights")
    (tmp_path / "config.json").write_text("{}")
    advised = []
    monkeypatch.setattr(
        os,
        "posix_fadvise",
        lambda fd, start, length, advice: advised.append(
            (os.fstat(fd).st_ino, start, length, advice)
        ),
    )
    release_checkpoint_file_cache([str(tmp_path)], node_leader=False, cpu_group=None)
    assert not advised
    release_checkpoint_file_cache([str(tmp_path)] * 2, node_leader=True, cpu_group=None)
    assert advised == [(shard.stat().st_ino, 0, 0, os.POSIX_FADV_DONTNEED)]
    assert shard.read_bytes() == b"weights"


def _spec(group_id: str, attn_kind: str) -> CacheGroupSpec:
    return CacheGroupSpec(
        group_id,
        attn_kind,
        rows_per_page=1,
        entry_stride_tokens=2,
        replayable=False,
    )


def test_unified_peer_transfer_uses_history_and_window_pages_and_one_state():
    history = _spec("history", "full_history")
    window = CacheGroupSpec(
        "window",
        "sliding_window",
        rows_per_page=4,
        entry_stride_tokens=1,
        sliding_window_tokens=8,
        replayable=False,
    )
    state = CacheGroupSpec("checkpoint", "state", replayable=False)
    explicit = CacheGroupSpec(
        "snapshot", "state", transfer_policy="latest_snapshot", replayable=False
    )
    groups = (history, window, state, explicit)
    wire = peer_transfer_specs(groups, "null")
    assert [g.transfer_policy for g in wire] == [
        "full_suffix",
        "full_suffix",
        "latest_snapshot",
        "latest_snapshot",
    ]
    assert wire[-1] is explicit
    assert all(g.transfer_policy is None for g in groups[:3])
    for role in ("prefill", "decode"):
        assert peer_transfer_specs(groups, role) == groups


def _setup():
    """A Device buffer of two groups, packed differently on the Host: a full
    attention group of two fields and a smaller one of one field."""
    groups = (
        CacheGroupLayout(
            "full",
            1,
            (
                # Padded pages: the stride exceeds the payload.
                CacheField("layer.0.k", 0, 0, 16, 12),
                CacheField("layer.0.v", 0, 16 * (NUM_LCM_BLOCKS + 1), 16, 12),
            ),
        ),
        CacheGroupLayout(
            "swa",
            1,
            (CacheField("layer.1.k", 0, 32 * (NUM_LCM_BLOCKS + 1), 4, 4),),
        ),
    )
    device = torch.zeros(36 * (NUM_LCM_BLOCKS + 1), dtype=torch.uint8)
    layout = CacheTransferLayout(
        num_lcm_blocks=NUM_LCM_BLOCKS,
        groups=groups,
        buffers=(device,),
        consumers=(("layer.0.k", "layer.0.v"), ("layer.1.k",)),
    )
    storage = HostCacheStorage(
        layout,
        register_chunk_bytes=0,
        register_serialize=False,
        numa_node=None,
        group_specs=(_spec("full", "full_history"), _spec("swa", "full_history")),
        num_host_lcm_blocks=NUM_LCM_BLOCKS,
        block_alignment=1,
        align_host_buffer=False,
    )
    field_addresses = {
        field.field_id: device.data_ptr() + field.device_block_zero_offset_bytes
        for group in groups
        for field in group.fields
    }
    return groups, device, storage, field_addresses


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned Host memory")
def test_the_geometry_addresses_the_bytes_the_cache_holds():
    groups, device, storage, field_addresses = _setup()
    geometry = build_peer_geometry(
        scheduler_group_ids=("full", "swa"),
        groups=groups,
        field_addresses=field_addresses,
        device_regions=((device.data_ptr(), device.numel()),),
        host_storage=storage,
    )

    host_base = storage.host_buffer.data_ptr()
    for field in geometry.device:
        group = geometry.host.groups[field.group]
        index = [f.field_id for f in groups[field.group].fields].index(field.field_id)
        offsets = dict(group.field_offsets)
        for block in range(1, NUM_LCM_BLOCKS * group.packing + 1):
            # The Host formula the reader computes, against the pool's own.
            zero_based = block - 1
            host = (
                geometry.host.address
                + zero_based // group.packing * group.parent_bytes
                + zero_based % group.packing * group.block_bytes
                + offsets[field.field_id]
            )
            assert host == host_base + storage.host_field_offset(
                field.group, block, index
            )
        for page in range(NUM_LCM_BLOCKS + 1):
            # The Device page the reader writes, against the layout's own.
            layout_field = groups[field.group].fields[index]
            expected = (
                device.data_ptr()
                + layout_field.device_block_zero_offset_bytes
                + page * layout_field.block_stride_bytes
            )
            assert field.address + page * field.page_stride == expected
            assert field.bytes == layout_field.payload_bytes
    # Both memories are registered for the transfer engine.
    assert geometry.regions == (
        (device.data_ptr(), device.numel()),
        (host_base, storage.host_buffer_bytes),
    )

    split_first = 2 * storage.host_lcm_block_bytes
    split_rest = storage.host_buffer_bytes - split_first
    split_geometry = build_peer_geometry(
        scheduler_group_ids=("full", "swa"),
        groups=groups,
        field_addresses=field_addresses,
        device_regions=((device.data_ptr(), device.numel()),),
        host_storage=storage,
        host_region_planner=lambda length, parent: (2 * parent, length - 2 * parent),
    )
    assert split_geometry.regions == (
        (device.data_ptr(), device.numel()),
        (host_base, split_first),
        (host_base + split_first, split_rest),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned Host memory")
@pytest.mark.parametrize("tier", ["Host", "Device"])
def test_a_layout_out_of_the_schedulers_order_is_refused(tier):
    groups, device, storage, field_addresses = _setup()
    with pytest.raises(ValueError, match=f"peer {tier} groups") as error:
        build_peer_geometry(
            scheduler_group_ids=("swa", "full"),
            groups=groups[::-1] if tier == "Host" else groups,
            field_addresses=field_addresses,
            device_regions=((device.data_ptr(), device.numel()),),
            host_storage=storage,
        )
    assert "('full', 'swa') != ('swa', 'full')" in str(error.value)


@pytest.mark.parametrize(
    "options",
    [{"host_virtual_bounds": (2,)}, {"host_region_planner": lambda n, _: (n,)}],
)
def test_device_only_geometry_refuses_host_registration_options(options):
    with pytest.raises(ValueError, match="require a Host pool"):
        build_peer_geometry(
            scheduler_group_ids=("target",),
            groups=(CacheGroupLayout("target", 1, (CacheField("k", 0, 0, 32, 24),)),),
            field_addresses={"k": 4096},
            device_regions=((4096, 32),),
            host_storage=None,
            **options,
        )


def test_device_only_holder_registers_target_and_draft_fields_without_host_pages():
    groups = (
        CacheGroupLayout("target", 1, (CacheField("k", 0, 0, 32, 24),)),
        CacheGroupLayout("draft", 1, (CacheField("v", 0, 256, 16, 12),)),
    )
    geometry = build_peer_geometry(
        scheduler_group_ids=("target", "draft"),
        groups=groups,
        field_addresses={"k": 4096, "v": 4352},
        device_regions=((4096, 512),),
        host_storage=None,
        transfer_contract=b"target+draft",
        semantic_id=bytes(range(32)),
    )
    assert geometry.host is None
    assert geometry.host_virtual_bounds == (1, 1)
    assert geometry.regions == ((4096, 512),)
    assert [
        (f.group, f.field_id, f.address, f.page_stride, f.bytes)
        for f in geometry.device
    ] == [(0, "k", 4096, 32, 24), (1, "v", 4352, 16, 12)]
    assert geometry.transfer_contract == b"target+draft"
    assert geometry.semantic_id == bytes(range(32))


def test_an_incarnation_fits_the_schedulers_lease_ids():
    for _ in range(64):
        assert 0 < peer_incarnation() < 1 << 32


def _peer_args(**overrides) -> ServerArgs:
    """Resolved arguments of a replica with peer sharing and two
    attention-DP ranks, as ``validate_peer_prefix_options`` reads them."""
    args = object.__new__(ServerArgs)
    args.peer_prefix_port = 7100
    args.peer_prefix_preconnect = False
    args.peer_prefix_answer_timeout_ms = 50
    args.peer_prefix_min_fetch_tokens = 256
    args.peer_prefix_landing_tier = "host"
    args.peer_prefix_max_host_landing_size = None
    args.disaggregation_mode = "null"
    args.enable_kvstore = True
    args.enable_prefix_caching = True
    args.kvstore_storage_backend = None
    args.pipeline_parallel_size = 1
    args.query_context_parallel_size = 1
    args.enable_memory_saver = False
    args.mapping = Mapping(rank=0, world_size=2, attn_tp_size=1, attn_dp_size=2)
    for name, value in overrides.items():
        setattr(args, name, value)
    return args


def test_peer_sharing_runs_with_the_host_tier_and_prefix_caching():
    _peer_args().validate_peer_prefix_options()
    # A decode replica holds the history it decoded (RFC 0005).
    _peer_args(disaggregation_mode="decode").validate_peer_prefix_options()
    # Off, nothing is checked but a stray landing tier.
    _peer_args(
        peer_prefix_port=None, enable_kvstore=False, peer_prefix_landing_tier=None
    ).validate_peer_prefix_options()
    with pytest.raises(ValueError, match="requires --peer-prefix-port"):
        _peer_args(peer_prefix_port=None).validate_peer_prefix_options()


@pytest.mark.parametrize("l2", [False, True])
@pytest.mark.parametrize("tier", [None, "device", "host"])
def test_decode_exports_with_or_without_a_legacy_landing_tier(l2, tier):
    _peer_args(
        disaggregation_mode="decode",
        enable_kvstore=l2,
        peer_prefix_landing_tier=tier,
    ).validate_peer_prefix_options()


@pytest.mark.parametrize(
    "role,tier,tp,kvp",
    [
        ("prefill", "host", 1, 1),
        ("decode", None, 2, 1),
        ("decode", "device", 2, 1),
        ("decode", "device", 2, 2),
    ],
)
def test_device_only_serving_requires_a_tp1_decode_device_holder(role, tier, tp, kvp):
    args = _peer_args(
        enable_kvstore=False,
        disaggregation_mode=role,
        peer_prefix_landing_tier=tier,
        mapping=Mapping(rank=0, world_size=tp, attn_tp_size=tp, attn_kvp_size=kvp),
    )
    with pytest.raises(ValueError, match="--disable-kvstore"):
        args.validate_peer_prefix_options()


@pytest.mark.parametrize("tier", [None, "disk", "device"])
def test_peer_reader_requires_host_landing(tier):
    with pytest.raises(ValueError, match="--peer-prefix-landing-tier"):
        _peer_args(peer_prefix_landing_tier=tier).validate_peer_prefix_options()


def test_peer_landing_size_cli_accepts_fractional_gb():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args = parser.parse_args(
        ["--model", "test", "--peer-prefix-max-host-landing-size", "0.25"]
    )
    assert args.peer_prefix_max_host_landing_size == 0.25
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--model", "test", "--peer-prefix-max-host-landing-blocks", "4"]
        )


def test_host_landing_size_uses_decimal_gb_and_the_usable_l2_capacity():
    ts = pytest.importorskip("tokenspeed_engine.scheduler")
    common = dict(
        name="10.0.0.2:7100",
        incarnation=3,
        answer_timeout_ms=50,
        min_fetch_tokens=256,
        host_pool_bytes=8_999_999_232,
        host_block_bytes=[4096, 8192],
        host_rank_count=2,
        versioned_shards=True,
        is_reader=True,
    )
    default = peer_scheduler_config(**common)
    assert default.landing_tier == ts.PeerLandingTier.Host
    assert default.max_host_landing_bytes == common["host_pool_bytes"] // 2
    assert default.host_ready_timeout_us > 0
    assert (
        peer_scheduler_config(
            max_host_landing_size=4.5, **common
        ).max_host_landing_bytes
        == 4_500_000_000
    )
    assert (
        peer_scheduler_config(max_host_landing_size=9, **common).max_host_landing_bytes
        == common["host_pool_bytes"]
    )
    for invalid in (0, -1, 1e-11, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="Host landing size"):
            peer_scheduler_config(max_host_landing_size=invalid, **common)


@pytest.mark.parametrize("host_blocks", [0, 100])
def test_decode_exporter_needs_no_landing_credits(host_blocks):
    pytest.importorskip("tokenspeed_engine.scheduler")
    holder = peer_scheduler_config(
        name="10.0.0.2:7100",
        incarnation=3,
        answer_timeout_ms=50,
        min_fetch_tokens=256,
        is_reader=False,
        host_pool_bytes=host_blocks * 4096,
        host_block_bytes=[4096] if host_blocks else [],
        host_rank_count=1,
        versioned_shards=True,
    )
    assert (holder.max_host_landing_bytes, holder.host_ready_timeout_us) == (0, 0)


def test_peer_scheduler_config_scales_soft_pin_and_host_ready_with_answer_timeout():
    pytest.importorskip("tokenspeed_engine.scheduler")
    base = {
        "name": "10.0.0.2:7100",
        "incarnation": 3,
        "min_fetch_tokens": 256,
        "host_pool_bytes": 409600,
        "host_block_bytes": [4096],
        "host_rank_count": 1,
        "versioned_shards": False,
    }
    # 50 ms: soft_pin = max(2.0, 2*0.05 + 2.0) = 2.1s, host_ready = max(5.0, 0.05 + 5.0) = 5.05s
    low = peer_scheduler_config(is_reader=True, answer_timeout_ms=50, **base)
    assert low.soft_pin_us == 2_100_000
    assert low.host_ready_timeout_us == 5_050_000
    assert low.lookup_timeout_us == 50_000

    # 1000 ms: soft_pin = 4.0s, host_ready = 6.0s
    mid = peer_scheduler_config(is_reader=True, answer_timeout_ms=1000, **base)
    assert mid.soft_pin_us == 4_000_000
    assert mid.host_ready_timeout_us == 6_000_000
    assert mid.lookup_timeout_us == 1_000_000

    # 5000 ms: soft_pin = 12.0s (> 2.0s hardcoded floor!), host_ready = 10.0s
    high = peer_scheduler_config(is_reader=True, answer_timeout_ms=5000, **base)
    assert high.soft_pin_us == 12_000_000
    assert high.host_ready_timeout_us == 10_000_000
    assert high.lookup_timeout_us == 5_000_000

    # An export-only holder scales soft_pin without dropping below the 2 s SOFT_PIN_S
    # floor or exceeding HARD_PIN_S, while leaving host_ready_timeout_us == 0.
    dev_low = peer_scheduler_config(is_reader=False, answer_timeout_ms=50, **base)
    assert dev_low.soft_pin_us == 2_200_000
    assert dev_low.host_ready_timeout_us == 0

    dev_mid = peer_scheduler_config(is_reader=False, answer_timeout_ms=1000, **base)
    assert dev_mid.soft_pin_us == 6_000_000
    assert dev_mid.host_ready_timeout_us == 0

    dev_high = peer_scheduler_config(is_reader=False, answer_timeout_ms=5000, **base)
    assert dev_high.soft_pin_us == 22_000_000
    assert dev_high.host_ready_timeout_us == 0

    # Large answer timeouts clamp soft_pin to HARD_PIN_S (30 s) so a Pin never
    # shortens a lease and RECORD_LIFETIME_S always outlives it.
    dev_clamped = peer_scheduler_config(
        is_reader=False, answer_timeout_ms=12000, **base
    )
    assert dev_clamped.soft_pin_us == 30_000_000 == dev_clamped.hard_pin_us
    host_clamped = peer_scheduler_config(
        is_reader=True, answer_timeout_ms=20000, **base
    )
    assert host_clamped.soft_pin_us == 30_000_000 == host_clamped.hard_pin_us


@pytest.mark.parametrize(
    "overrides,refused",
    [
        ({"enable_kvstore": False}, "--disable-kvstore"),
        ({"enable_prefix_caching": False}, "--disable-prefix-caching"),
        ({"kvstore_storage_backend": "mooncake"}, "--kvstore-storage-backend"),
        ({"pipeline_parallel_size": 2}, "--pipeline-parallel-size"),
        ({"query_context_parallel_size": 2}, "--query-context-parallel-size"),
    ],
)
def test_peer_sharing_refuses_what_it_does_not_run_with(overrides, refused):
    with pytest.raises(ValueError, match=refused):
        _peer_args(**overrides).validate_peer_prefix_options()


@pytest.mark.parametrize("role", ["null", "prefill", "decode"])
@pytest.mark.parametrize("saver", [False, True])
@pytest.mark.parametrize("preconnect", [False, True])
def test_preconnect_does_not_restrict_existing_peer_roles(role, saver, preconnect):
    make = _memory_peer_args if saver else _peer_args
    args = make(disaggregation_mode=role, peer_prefix_preconnect=preconnect)
    args.validate_peer_prefix_options()


def test_preconnect_without_peer_does_not_enable_sharing():
    args = _peer_args(
        peer_prefix_port=None,
        peer_prefix_landing_tier=None,
        peer_prefix_preconnect=True,
    )
    args.validate_peer_prefix_options()
    assert args.peer_prefix_port is None


def test_preconnect_keeps_the_peer_layout_checks():
    with pytest.raises(ValueError, match="--disable-prefix-caching"):
        _peer_args(
            enable_prefix_caching=False, peer_prefix_preconnect=True
        ).validate_peer_prefix_options()


def _memory_peer_args(**overrides) -> ServerArgs:
    return _peer_args(
        **{
            "device": "npu",
            "disaggregation_mode": "prefill",
            "enable_memory_saver": True,
            "weight_memory_policy": "discard",
            "model_update_config": '{"backend":"weight_store"}',
            "speculative_algorithm": "DFLASH",
            "model_update_draft_weights": "retain",
            "weight_version": "1",
            **overrides,
        }
    )


@pytest.mark.parametrize("role", ["null", "prefill", "decode"])
@pytest.mark.parametrize("draft", [None, "DFLASH"])
@pytest.mark.parametrize("policy", ["discard", "cpu_backup"])
def test_peer_memory_saver_admits_role_draft_and_weight_policy_independently(
    role, draft, policy
):
    args = _memory_peer_args(
        disaggregation_mode=role,
        speculative_algorithm=draft,
        weight_memory_policy=policy,
        model_update_config=None,
        model_update_draft_weights="retain" if draft and policy == "discard" else None,
    )
    args.validate_weight_memory_policy()
    args.validate_model_update_options()
    args.validate_peer_prefix_options()
    if draft and policy == "cpu_backup":
        args.model_update_draft_weights = "retain"
        args.validate_model_update_options()
        args.validate_peer_prefix_options()


def test_target_only_peer_updater_requires_only_target_options():
    args = _memory_peer_args(
        speculative_algorithm=None,
        model_update_draft_weights=None,
        model_update_sdk_module="adapter",
        model_update_engine_type="target",
    )
    args.validate_model_update_options()
    args.validate_peer_prefix_options()
    args.speculative_algorithm = "DFLASH"
    with pytest.raises(ValueError, match="requires --model-update-draft-weights"):
        args.validate_model_update_options()


def test_gpu_peer_saver_accepts_a_target_only_updater():
    # Both CUDA and ROCm use ServerArgs.device == "cuda".
    args = _memory_peer_args(
        device="cuda",
        speculative_algorithm=None,
        model_update_draft_weights=None,
        model_update_sdk_module="adapter",
        model_update_engine_type="target",
    )
    args.validate_weight_memory_policy()
    args.validate_peer_prefix_options()
    args.validate_model_update_options()
    args.enable_memory_saver = False
    args.validate_peer_prefix_options()
    with pytest.raises(ValueError, match="requires --model-update-draft-weights"):
        args.validate_model_update_options()


def test_remappable_peer_layout_is_independent_of_checkpoint_location(tmp_path):
    from types import SimpleNamespace

    from transformers import Qwen3Config

    from tokenspeed.runtime.cache.l3.factory import cache_layout_deployment_id
    from tokenspeed.runtime.execution.weight_loader import loaded_peer_checkpoint_id
    from tokenspeed.runtime.model_loader.loader import LoadedCheckpointSource

    args = _peer_args(
        served_model_name="qwen",
        weight_version="1",
        enable_memory_saver=True,
        extra_server_args={},
        model_loader_extra_config={},
    )
    config = Qwen3Config()
    model = SimpleNamespace(
        hf_config=config,
        model_override_args={},
        dtype="bfloat16",
        quantization=None,
        revision=None,
        runtime_config=None,
    )
    groups = (CacheGroupLayout("full", 1, (CacheField("k", 0, 0, 16, 16),)),)

    def layout(path, *, for_peer=True):
        args.model = model.model_path = str(path)
        return cache_layout_deployment_id(
            args,
            model,
            None,
            cache_layout=SimpleNamespace(groups=groups),
            checkpoint_granularities=(),
            group_shard_counts=(1,),
            attention_backend_name="mha",
            draft_attention_backend_name="",
            world_cpu_group=None,
            for_peer=for_peer,
        )

    def semantic(path):
        abi = remappable_peer_state_abi(
            None, ordinary_layout=layout(path), target_config=config, draft_config=None
        )
        abi["target_checkpoint"] = loaded_peer_checkpoint_id(
            [LoadedCheckpointSource(str(path))], args, "safetensors"
        )
        return peer_semantic_id(args.served_model_name, None, args.weight_version, abi)

    reader, holder = tmp_path / "reader", tmp_path / "holder"
    for path in (reader, holder):
        config.save_pretrained(path)
        (path / "model.safetensors").write_bytes(b"same weights")
    accepted = semantic(reader)
    assert semantic(holder) == accepted
    args.disable_tf32 = not args.disable_tf32
    assert semantic(holder) != accepted
    args.disable_tf32 = not args.disable_tf32
    (holder / "model.safetensors").write_bytes(b"other weights")
    assert semantic(holder) != accepted
    (holder / "model.safetensors").write_bytes(b"same weights")
    assert layout(reader, for_peer=False) != layout(holder, for_peer=False)
    args.enable_memory_saver = False
    assert layout(reader) != layout(holder)


def test_remappable_recipe_identifies_only_the_loaded_models():
    from transformers import Qwen3Config

    config = Qwen3Config()
    single = dict(target_config=config, draft_config=None)
    kwargs = dict(ordinary_layout=None, target_config=config, draft_config=config)
    target = {"target": "schema"}
    with pytest.raises(ValueError, match="state ABI"):
        remappable_peer_state_abi(None, ordinary_layout=None, **single)
    plain = remappable_peer_state_abi(None, ordinary_layout="layout-a", **single)
    config.name_or_path = "/another/worker/snapshot"
    assert (
        remappable_peer_state_abi(None, ordinary_layout="layout-a", **single) == plain
    )
    other = remappable_peer_state_abi(None, ordinary_layout="layout-b", **single)
    assert peer_semantic_id("target", None, "v1", plain) != peer_semantic_id(
        "target", None, "v1", other
    )
    assert (
        remappable_peer_state_abi(target, ordinary_layout=None, **single)["target"]
        == "schema"
    )
    for draft in (
        None,
        {"window": 256},
        {"checkpoint": "", "window": 256},
        {"checkpoint": "sha256:" + "a" * 64},
    ):
        with pytest.raises(ValueError, match="draft checkpoint and layout"):
            remappable_peer_state_abi({**target, "draft": draft}, **kwargs)
    abi = {**target, "draft": {"checkpoint": "sha256:" + "a" * 64, "window": 256}}
    pair = remappable_peer_state_abi(abi, **kwargs)
    other_config = Qwen3Config(hidden_size=config.hidden_size * 2)
    changed_draft = remappable_peer_state_abi(
        abi, **{**kwargs, "draft_config": other_config}
    )
    assert peer_semantic_id("target", None, "v1", pair) != peer_semantic_id(
        "target", None, "v1", changed_draft
    )
    for change in ({"checkpoint": "snapshot-92f0"}, {"window": 512}):
        changed = remappable_peer_state_abi(
            {**abi, "draft": {**abi["draft"], **change}}, **kwargs
        )
        assert peer_semantic_id("target", None, "v1", pair) != peer_semantic_id(
            "target", None, "v1", changed
        )
    assert remappable_peer_state_abi(
        abi, ordinary_layout=None, **single
    ) == remappable_peer_state_abi(target, ordinary_layout=None, **single)
    with pytest.raises(ValueError, match="state ABI"):
        remappable_peer_state_abi({"draft": abi["draft"]}, **kwargs)


@pytest.mark.parametrize(
    "overrides,condition",
    [
        ({"disaggregation_mode": "encode"}, "a unified, Prefill or Decode worker"),
        ({"speculative_algorithm": "EAGLE"}, "target-only or DFlash cache layout"),
        ({"model_update_draft_weights": "refresh"}, "retained draft weights"),
        ({"weight_version": "default"}, "an explicit --weight-version"),
        (
            {"load_format": "dummy", "model_update_config": None},
            "checkpoint-backed target weights",
        ),
    ],
)
def test_peer_memory_saver_reports_the_failed_requirement(overrides, condition):
    with pytest.raises(ValueError) as error:
        _memory_peer_args(**overrides).validate_peer_prefix_options()
    assert str(error.value) == f"Peer memory saver requires {condition}"


def test_attention_dp_replicas_share_one_public_port():
    from tokenspeed.runtime.cache.peer import peer_endpoint_name

    _peer_args(peer_prefix_port=65535).validate_peer_prefix_options()
    assert peer_endpoint_name("::1", 65535, 0) == "[::1]:65535"
    assert peer_endpoint_name("::1", 65535, 31) == "[::1]:65535/31"
    for port in (0, 65536):
        with pytest.raises(ValueError, match="1..65535"):
            _peer_args(peer_prefix_port=port).validate_peer_prefix_options()


@pytest.mark.parametrize(
    "overrides",
    [
        {"peer_prefix_answer_timeout_ms": 0},
        {"peer_prefix_min_fetch_tokens": 0},
    ],
)
def test_peer_limits_must_be_positive(overrides):
    with pytest.raises(ValueError, match="must be positive"):
        _peer_args(**overrides).validate_peer_prefix_options()
