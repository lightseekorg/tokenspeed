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

import os
import sys

import pytest

from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.engine.rust_host import dp_coordination_ranks
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.types import DpForwardMetadata
from tokenspeed.runtime.utils.server_args import prepare_server_args

# CI registration (AST-parsed, runtime no-op).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")


def _mapping(rank, *, sharing_size):
    return Mapping(
        rank=rank,
        world_size=16,
        attn_tp_size=1,
        attn_dp_size=16,
        dense_tp_size=1,
        moe_tp_size=1,
        moe_ep_size=1,
        moe_weight_sharing_size=sharing_size,
    )


@pytest.mark.parametrize("rank", range(16))
def test_storage_group_does_not_change_compute_or_routing(rank):
    mapping = _mapping(rank, sharing_size=16)
    assert mapping.moe_weight_group == tuple(range(16))
    assert mapping.attn.dp_rank == rank
    assert mapping.attn.tp_group == mapping.moe.tp_ep_group == (rank,)
    assert not mapping.requires_forward_coordination
    assert mapping.all_reduce_groups == ()
    manager = CommManager(mapping, 0, True, False, False, query_sharded=False)
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=1,
        input_num_tokens=11 + rank,
        forward_mode=ForwardMode.EXTEND,
        output_layout=None,
        global_num_tokens=None,
    )
    ctx.apply_dp_metadata(None, required=mapping.requires_forward_coordination)
    assert ctx.global_num_tokens is None
    assert manager.get_num_tokens(ctx) == (11 + rank, 11 + rank)
    assert manager.attn_tp_group_scattered_num_tokens(ctx) == [11 + rank]
    assert manager.dense_tp_group_scattered_num_tokens(ctx) == [11 + rank]
    assert manager.moe_tp_ep_group_scattered_num_tokens(ctx) == [11 + rank]


@pytest.mark.parametrize("rank", range(16))
def test_weight_groups_can_be_smaller_than_instance(rank):
    mapping = _mapping(rank, sharing_size=4)
    assert mapping.moe_weight_group == tuple(range(rank // 4 * 4, rank // 4 * 4 + 4))
    assert mapping.attn.dp_size == 16


def test_collective_compute_still_requires_coordination():
    mapping = Mapping(
        rank=7,
        world_size=16,
        attn_tp_size=1,
        attn_dp_size=16,
        dense_tp_size=1,
        moe_tp_size=1,
        moe_ep_size=16,
    )
    assert mapping.requires_forward_coordination
    assert not mapping.uses_shared_expert_decode_ep
    with pytest.raises(ValueError, match="owner-aligned EP"):
        Mapping(
            rank=7,
            world_size=16,
            attn_tp_size=1,
            attn_dp_size=16,
            dense_tp_size=1,
            moe_tp_size=1,
            moe_ep_size=16,
            moe_weight_sharing_size=8,
        )


@pytest.mark.parametrize("world,ep", [(4, 2), (4, 4), (8, 4), (8, 8), (16, 8)])
def test_dwdp_prefill_and_ep_decode_share_the_owner_group(world, ep):
    for rank in range(world):
        mapping = Mapping(
            rank=rank,
            world_size=world,
            attn_tp_size=1,
            attn_dp_size=world,
            dense_tp_size=1,
            moe_tp_size=1,
            moe_ep_size=ep,
            moe_weight_sharing_size=ep,
        )
        assert mapping.uses_shared_expert_decode_ep
        assert mapping.requires_forward_coordination
        assert (
            mapping.moe.ep_group
            == mapping.moe_weight_group
            == tuple(range(rank // ep * ep, (rank // ep + 1) * ep))
        )
        assert mapping.moe.ep_rank == rank % ep
        assert mapping.attn.tp_group == (rank,)


@pytest.mark.parametrize(
    "remote_batch,remote_extends,remote_mode",
    [(0, 0, ForwardMode.IDLE), (1, 1, ForwardMode.EXTEND), (2, 1, ForwardMode.MIXED)],
)
def test_shared_decode_groups_use_the_coordinated_phase_and_their_own_rows(
    remote_batch, remote_extends, remote_mode
):
    sizes = [0, 2, 1, 0, 3, 0, remote_batch, 1]
    extends = [0] * 8
    extends[6] = remote_extends
    counts = sizes.copy()
    counts[6] += 16 * remote_extends
    for rank, local in enumerate(counts):
        mapping = Mapping(
            rank=rank,
            world_size=8,
            attn_tp_size=1,
            attn_dp_size=8,
            dense_tp_size=1,
            moe_tp_size=1,
            moe_ep_size=4,
            moe_weight_sharing_size=4,
        )
        metadata = DpForwardMetadata.from_ranks(
            global_num_tokens=counts,
            global_batch_size=sizes,
            global_num_extends=extends,
            need_idle_forward=local == 0 and any(counts),
            prompt_logprob_ranks=frozenset(),
        )
        assert metadata.global_forward_mode[6] == remote_mode
        ctx = ForwardContext(
            None,
            None,
            sizes[rank],
            extends[rank],
            local,
            ForwardMode(metadata.global_forward_mode[rank]),
            None,
        )
        ctx.apply_dp_metadata(metadata, required=mapping.requires_forward_coordination)
        assert mapping.reads_peer_experts(
            all_decode_or_idle=ctx.all_decode_or_idle
        ) == bool(remote_extends)
        manager = CommManager(mapping, 0, True, False, False, query_sharded=False)
        assert manager.moe_tp_ep_group_scattered_num_tokens(ctx) == [
            counts[peer] for peer in mapping.moe.ep_group
        ]


BASE = [
    "--model",
    "x",
    "--world-size",
    "16",
    "--nprocs-per-node",
    "4",
    "--nnodes",
    "4",
    "--attn-tp-size",
    "1",
    "--data-parallel-size",
    "16",
    "--moe-tp-size",
    "1",
    "--ep-size",
    "1",
    "--moe-weight-sharing-size",
    "16",
    "--disaggregation-mode",
    "prefill",
]


def test_cli_selects_storage_separately_from_execution():
    args = prepare_server_args(BASE)
    args.mapping.rank = 11
    assert args.mapping.moe_weight_group == tuple(range(16))
    assert args.mapping.moe.ep_group == (11,)
    assert not args.mapping.requires_forward_coordination


@pytest.mark.parametrize(
    "replacement",
    [
        ["--disaggregation-mode", "decode"],
        ["--disaggregation-mode", "decode", "--enforce-eager"],
        ["--disaggregation-mode", "null"],
        ["--disaggregation-mode", "null", "--enforce-eager"],
        ["--disaggregation-mode", "encode"],
        ["--pipeline-parallel-size", "2", "--data-parallel-size", "8"],
        ["--moe-weight-sharing-size", "3"],
        ["--moe-tp-size", "16"],
        ["--kvstore-storage-backend", "mooncake"],
        ["--enable-eplb"],
        ["--load-format", "extensible"],
    ],
)
def test_unsupported_layouts_fail_before_loading(replacement):
    with pytest.raises(ValueError):
        prepare_server_args(BASE + replacement)


@pytest.mark.parametrize("required", [False, True])
def test_forward_context_preserves_supplied_dp_metadata(required):
    ctx = ForwardContext(None, None, 1, 1, 17, ForwardMode.EXTEND, None)
    metadata = DpForwardMetadata(
        prompt_logprob_ranks=frozenset(),
        global_num_tokens=[17, 29],
        global_batch_size=[1, 2],
        global_num_decodes=[0, 0],
        global_forward_mode=[ForwardMode.EXTEND.value] * 2,
        all_decode_or_idle=False,
        all_extend=True,
        need_idle_forward=False,
    )
    ctx.apply_dp_metadata(metadata, required=required)
    assert ctx.global_num_tokens == [17, 29]
    assert ctx.global_bs == [1, 2]
    assert ctx.global_num_decodes == [0, 0]
    assert not ctx.all_decode_or_idle
    assert ctx.all_extend


def test_forward_context_requires_metadata_for_collective_execution():
    ctx = ForwardContext(None, None, 1, 1, 17, ForwardMode.EXTEND, None)
    with pytest.raises(RuntimeError, match="DP forward metadata"):
        ctx.apply_dp_metadata(None, required=True)


@pytest.mark.parametrize("rank", [0, 7])
def test_independent_workers_get_no_control_plane_dp_group(rank):
    """Workers that only share expert weights advance independently: the
    host hands the control plane no DP group, so no per-round metadata
    gather, idle forward, or flush rendezvous waits for a peer."""
    mapping = _mapping(rank, sharing_size=16)
    assert not mapping.requires_forward_coordination
    assert (
        dp_coordination_ranks(
            mapping,
            requires_forward_coordination=mapping.requires_forward_coordination,
            shared_l3=False,
        )
        is None
    )
    assert mapping.attn.dp_rank == rank


def test_shared_l3_keeps_the_flush_rendezvous():
    mapping = _mapping(3, sharing_size=16)
    assert dp_coordination_ranks(
        mapping, requires_forward_coordination=False, shared_l3=True
    ) == tuple(range(16))


@pytest.mark.parametrize("ep_size", [1, 2])
def test_collective_execution_keeps_the_control_plane_dp_group(ep_size):
    mapping = Mapping(
        rank=0,
        world_size=2,
        attn_tp_size=1,
        attn_dp_size=2,
        dense_tp_size=1,
        moe_tp_size=1,
        moe_ep_size=ep_size,
        moe_weight_sharing_size=2 if ep_size == 1 else None,
    )
    ranks = dp_coordination_ranks(
        mapping,
        requires_forward_coordination=mapping.requires_forward_coordination,
        shared_l3=False,
    )
    assert ranks == ((0, 1) if ep_size == 2 else None)


def test_no_attention_dp_means_no_dp_group():
    mapping = Mapping(
        rank=0, world_size=2, attn_tp_size=2, moe_tp_size=2, moe_ep_size=1
    )
    assert (
        dp_coordination_ranks(
            mapping, requires_forward_coordination=True, shared_l3=True
        )
        is None
    )


@pytest.mark.parametrize("load_format", ["auto", "safetensors", "dummy"])
def test_peer_weights_accept_supported_checkpoint_loaders(load_format):
    assert (
        prepare_server_args(BASE + ["--load-format", load_format]).load_format
        == load_format
    )


@pytest.mark.parametrize(
    "policy,extra",
    [
        ("cpu_backup", []),
        (
            "discard",
            [
                "--model-update-config",
                "{}",
                "--model-update-sdk-module",
                "test_sdk",
                "--model-update-engine-type",
                "fluent_llm",
                "--model-update-draft-weights",
                "retain",
            ],
        ),
    ],
)
def test_peer_weights_accept_cuda_memory_saver(policy, extra):
    args = prepare_server_args(
        BASE + ["--enable-memory-saver", "--weight-memory-policy", policy, *extra]
    )
    assert args.enable_memory_saver
    assert args.weight_memory_policy == policy


@pytest.mark.parametrize("world,ep", [(4, 4), (8, 4), (8, 8)])
def test_owner_aligned_ep_accepts_aggregated_decode(tmp_path, world, ep):
    (tmp_path / "config.json").write_text(
        '{"model_type":"llama","architectures":["LlamaForCausalLM"]}'
    )
    args = prepare_server_args(
        BASE
        + [
            "--model",
            str(tmp_path),
            "--device",
            "npu",
            "--sampling-backend",
            "greedy",
            "--numerics",
            "rl-bitwise",
            "--nnodes",
            "1",
            "--world-size",
            str(world),
            "--nprocs-per-node",
            str(world),
            "--data-parallel-size",
            str(world),
            "--ep-size",
            str(ep),
            "--moe-weight-sharing-size",
            str(ep),
            "--disaggregation-mode",
            "null",
            "--disable-prefill-graph",
            "--disable-pdl",
        ]
    )
    assert args.mapping.uses_shared_expert_decode_ep
    args.mapping.rank = world - 1
    assert args.mapping.requires_forward_coordination
    assert dp_coordination_ranks(
        args.mapping,
        requires_forward_coordination=args.mapping.requires_forward_coordination,
        shared_l3=False,
    ) == tuple(range(world))
    assert not args.enforce_eager


def test_owner_aligned_ep_requires_batch_invariant_numerics():
    with pytest.raises(ValueError, match="batch-invariant numerics"):
        prepare_server_args(
            BASE
            + [
                "--device",
                "npu",
                "--disable-pdl",
                "--ep-size",
                "16",
                "--disaggregation-mode",
                "null",
            ]
        )


def test_owner_aligned_ep_accepts_plugin_envelope_on_direct_construction(monkeypatch):
    from tokenspeed.runtime import plugins
    from tokenspeed.runtime.configs.numerics import NUMERICS_ENVELOPES
    from tokenspeed.runtime.plugins.registry import (
        recording,
        register_numerics_envelope,
    )
    from tokenspeed.runtime.utils.server_args import ServerArgs

    envelope = "test-owner-aligned-bitwise"
    plugins.ensure_loaded()

    def discover():
        if envelope not in NUMERICS_ENVELOPES:
            register_numerics_envelope(
                envelope,
                bitwise=True,
                resolve=lambda args: None,
                validate=lambda **kwargs: None,
            )

    class Rollback(Exception):
        pass

    with pytest.raises(Rollback), recording():
        monkeypatch.setattr(plugins, "ensure_loaded", discover)
        args = ServerArgs(
            model="x",
            device="npu",
            numerics=envelope,
            sampling_backend="greedy",
            world_size=4,
            nprocs_per_node=4,
            data_parallel_size=4,
            attn_tp_size=1,
            dense_tp_size=1,
            moe_tp_size=1,
            ep_size=4,
            moe_weight_sharing_size=4,
            disable_prefill_graph=True,
            disable_pdl=True,
        )
        assert args.mapping.uses_shared_expert_decode_ep
        raise Rollback


def test_owner_aligned_ep_requires_model_decode_support(monkeypatch):
    from types import SimpleNamespace

    from tokenspeed.runtime.model_loader import loader

    class PrefillOnly:
        def close_peer_weights(self):
            pass

        def peer_weights_controller(self):
            return None

    class DualView(PrefillOnly):
        supports_owner_aligned_ep_decode = True

        def __init__(self, config, mapping, quant_config):
            self.mapping = mapping

    mapping = Mapping(
        rank=0,
        world_size=4,
        attn_tp_size=1,
        attn_dp_size=4,
        dense_tp_size=1,
        moe_tp_size=1,
        moe_ep_size=4,
        moe_weight_sharing_size=4,
    )
    config = SimpleNamespace(
        mapping=mapping,
        quantization=None,
        is_draft_worker=False,
        runtime_config=None,
        is_multimodal=False,
        model_profile=None,
        hf_config=None,
    )

    class MethodFlag(PrefillOnly):
        def supports_owner_aligned_ep_decode(self):
            return False

    class PropertyFlag(PrefillOnly):
        @property
        def supports_owner_aligned_ep_decode(self):
            return False

    for adapter in (PrefillOnly, MethodFlag, PropertyFlag):
        monkeypatch.setattr(
            loader, "get_model_architecture", lambda _, cls=adapter: (cls, "prefill")
        )
        with pytest.raises(ValueError, match="resident expert shards"):
            loader._initialize_model(config, None)
    monkeypatch.setattr(loader, "get_model_architecture", lambda _: (DualView, "dual"))
    assert loader._initialize_model(config, None).mapping is mapping


def test_owner_aligned_ep_rejects_cuda():
    with pytest.raises(ValueError, match="Ascend NPU"):
        prepare_server_args(
            BASE
            + ["--device", "cuda", "--ep-size", "16", "--disaggregation-mode", "null"]
        )


def test_owner_aligned_ep_rejects_kvp_with_nonlocal_attention_tp():
    with pytest.raises(ValueError, match="Peer expert weights require PP1, TP1"):
        prepare_server_args(
            BASE
            + [
                "--device",
                "npu",
                "--ep-size",
                "16",
                "--disaggregation-mode",
                "null",
                "--data-parallel-size",
                "1",
                "--attn-tp-size",
                "16",
                "--kv-parallel-size",
                "16",
            ]
        )


def test_dense_sharing_remains_prefill_only_with_owner_aligned_ep():
    with pytest.raises(ValueError, match="eager prefill"):
        prepare_server_args(
            BASE
            + [
                "--device",
                "cuda",
                "--ep-size",
                "16",
                "--disaggregation-mode",
                "null",
                "--dense-weight-sharing-size",
                "16",
                "--enforce-eager",
                "--disable-prefill-graph",
            ]
        )


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_owner_aligned_ep_requires_aggregated_worker(role):
    with pytest.raises(ValueError, match="aggregated worker"):
        prepare_server_args(BASE + ["--ep-size", "16", "--disaggregation-mode", role])


@pytest.mark.parametrize("role", ["decode", "null"])
def test_peer_weights_accept_npu_eager_decode_and_aggregated_roles(role):
    args = prepare_server_args(
        BASE
        + [
            "--device",
            "npu",
            "--disable-prefill-graph",
            "--disable-pdl",
            "--disaggregation-mode",
            role,
            "--enforce-eager",
        ]
    )
    assert args.disaggregation_mode == role
    assert args.enforce_eager
    assert not args.mapping.requires_forward_coordination


@pytest.mark.parametrize("role", ["decode", "null"])
def test_peer_weights_reject_npu_non_eager_decode_and_aggregated_roles(role):
    with pytest.raises(ValueError, match="--enforce-eager"):
        prepare_server_args(
            BASE
            + [
                "--device",
                "npu",
                "--disable-prefill-graph",
                "--disable-pdl",
                "--disaggregation-mode",
                role,
            ]
        )


@pytest.mark.parametrize("policy", ["cpu_backup", "discard"])
def test_peer_weights_accept_npu_memory_saver(policy):
    args = prepare_server_args(
        BASE
        + [
            "--device",
            "npu",
            "--disable-prefill-graph",
            "--disable-pdl",
            "--enable-memory-saver",
            "--weight-memory-policy",
            policy,
        ]
    )
    assert args.enable_memory_saver
    assert args.weight_memory_policy == policy


@pytest.mark.parametrize(
    "graph_args",
    [
        [],
        ["--prefill-graph-max-tokens", "8192"],
        ["--prefill-graph-max-tokens", "0"],
        ["--enforce-eager"],
    ],
)
def test_peer_weights_accept_prefill_graph_or_eager_execution(graph_args):
    args = prepare_server_args(BASE + graph_args)
    assert args.disaggregation_mode == "prefill"
    assert not args.mapping.requires_forward_coordination
    if graph_args == ["--prefill-graph-max-tokens", "8192"]:
        assert not args.enforce_eager
        assert not args.disable_prefill_graph
        assert args.prefill_graph_max_tokens == 8192


def test_dense_weights_share_the_expert_storage_group():
    args = prepare_server_args(
        BASE
        + [
            "--dense-weight-sharing-size",
            "16",
            "--enforce-eager",
            "--disable-prefill-graph",
        ]
    )
    args.mapping.rank = 11
    assert args.mapping.dense_weight_sharing_size == 16
    assert args.mapping.moe_weight_group == tuple(range(16))
    assert args.mapping.attn.tp_group == args.mapping.moe.tp_ep_group == (11,)
    assert not args.mapping.requires_forward_coordination


def test_dense_weights_reject_a_different_storage_group():
    with pytest.raises(ValueError, match="same group size"):
        prepare_server_args(
            BASE
            + [
                "--dense-weight-sharing-size",
                "8",
                "--enforce-eager",
                "--disable-prefill-graph",
            ]
        )


@pytest.mark.parametrize(
    "execution", [[], ["--enforce-eager"], ["--disable-prefill-graph"]]
)
def test_dense_weights_require_eager_prefill(execution):
    with pytest.raises(ValueError, match="eager prefill"):
        prepare_server_args(BASE + ["--dense-weight-sharing-size", "16", *execution])


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        # Replica-local EP8/TP8 under DP2 (e.g., 16-card prefill EP8 DP2).
        (
            {
                "world_size": 16,
                "attn_tp_size": 8,
                "attn_dp_size": 2,
                "dense_tp_size": 1,
                "moe_tp_size": 1,
                "moe_ep_size": 8,
            },
            False,
        ),
        (
            {
                "world_size": 16,
                "attn_tp_size": 8,
                "attn_dp_size": 2,
                "dense_tp_size": 8,
                "moe_tp_size": 2,
                "moe_ep_size": 4,
            },
            False,
        ),
        # Strictly narrower groups dividing attn_tp stay inside one DP replica.
        (
            {
                "world_size": 16,
                "attn_tp_size": 8,
                "attn_dp_size": 2,
                "dense_tp_size": 4,
                "moe_tp_size": 1,
                "moe_ep_size": 4,
            },
            False,
        ),
        # Cross-DP attention head TP requires lockstep even when dense/MoE are local.
        (
            {
                "world_size": 4,
                "attn_tp_size": 1,
                "attn_dp_size": 4,
                "attn_head_tp_size": 2,
                "dense_tp_size": 1,
                "moe_tp_size": 1,
                "moe_ep_size": 1,
            },
            True,
        ),
        # Cross-DP MoE, dense, linear_attn, lm_head, or PP still require lockstep.
        (
            {
                "world_size": 16,
                "attn_tp_size": 8,
                "attn_dp_size": 2,
                "dense_tp_size": 1,
                "moe_tp_size": 1,
                "moe_ep_size": 16,
            },
            True,
        ),
        (
            {
                "world_size": 16,
                "attn_tp_size": 8,
                "attn_dp_size": 2,
                "dense_tp_size": 16,
                "moe_tp_size": 1,
                "moe_ep_size": 8,
            },
            True,
        ),
        (
            {
                "world_size": 16,
                "attn_tp_size": 8,
                "attn_dp_size": 2,
                "dense_tp_size": 1,
                "moe_tp_size": 1,
                "moe_ep_size": 8,
                "lm_head_tp_size": 8,
            },
            True,
        ),
        (
            {
                "world_size": 16,
                "attn_tp_size": 8,
                "attn_dp_size": 2,
                "dense_tp_size": 1,
                "moe_tp_size": 1,
                "moe_ep_size": 8,
                "linear_attn_tp_size": 16,
            },
            True,
        ),
        # Misaligned widths cross a DP replica boundary even when smaller than world.
        (
            {
                "world_size": 12,
                "attn_tp_size": 4,
                "attn_dp_size": 3,
                "dense_tp_size": 6,
                "moe_tp_size": 1,
                "moe_ep_size": 4,
            },
            True,
        ),
        (
            {
                "world_size": 16,
                "pp_size": 2,
                "attn_tp_size": 4,
                "attn_dp_size": 2,
                "dense_tp_size": 1,
                "moe_tp_size": 1,
                "moe_ep_size": 4,
            },
            True,
        ),
    ],
)
def test_forward_coordination_tracks_cross_dp_collectives(kwargs, expected):
    mapping = Mapping(rank=0, **kwargs)
    assert mapping.requires_forward_coordination is expected
    assert dp_coordination_ranks(
        mapping,
        requires_forward_coordination=mapping.requires_forward_coordination,
        shared_l3=False,
    ) == (tuple(range(kwargs["world_size"])) if expected else None)
    assert dp_coordination_ranks(
        mapping,
        requires_forward_coordination=mapping.requires_forward_coordination,
        shared_l3=True,
    ) == tuple(range(kwargs["world_size"]))


@pytest.mark.parametrize("rank", [0, 5, 8, 15])
@pytest.mark.parametrize(
    "dense_tp,moe_ep",
    [(1, 8), (8, 8), (4, 4)],
)
def test_replica_local_dp_comm_counts_without_global_metadata(rank, dense_tp, moe_ep):
    mapping = Mapping(
        rank=rank,
        world_size=16,
        attn_tp_size=8,
        attn_dp_size=2,
        dense_tp_size=dense_tp,
        moe_tp_size=1,
        moe_ep_size=moe_ep,
    )
    assert not mapping.requires_forward_coordination
    manager = CommManager(mapping, 0, True, False, False, query_sharded=False)
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=1,
        input_num_tokens=19,
        forward_mode=ForwardMode.EXTEND,
        output_layout=None,
        global_num_tokens=None,
    )
    ctx.apply_dp_metadata(None, required=mapping.requires_forward_coordination)
    # 19 tokens scattered across 8 attention-TP ranks: [3, 3, 3, 2, 2, 2, 2, 2].
    expected_attn = [3, 3, 3, 2, 2, 2, 2, 2]
    assert manager.attn_tp_group_scattered_num_tokens(ctx) == expected_attn
    assert manager.dense_tp_group_scattered_num_tokens(ctx) == [
        expected_attn[r % 8] for r in mapping.dense.tp_group
    ]
    assert manager.moe_tp_ep_group_scattered_num_tokens(ctx) == [
        expected_attn[r % 8] for r in mapping.moe.tp_ep_group
    ]


def test_weight_update_cpu_group_matches_independent_multi_rank_replica(monkeypatch):
    from types import SimpleNamespace

    from tokenspeed.runtime.execution import model_runner as mr_mod
    from tokenspeed.runtime.execution.model_runner import ModelRunner

    requested = []
    monkeypatch.setattr(
        mr_mod.pg_manager,
        "get_process_group",
        lambda backend, ranks: requested.append((backend, ranks)) or (backend, ranks),
    )

    def _query(mapping, *, shared_l3=False):
        runner = ModelRunner.__new__(ModelRunner)
        runner.mapping = mapping
        runner.server_args = SimpleNamespace(
            kvstore_storage_backend="mooncake" if shared_l3 else None
        )
        return runner._weight_update_cpu_group([SimpleNamespace()])

    # Independent multi-rank DP replica uses its attn TP group, not None or world.
    ep8_dp2_r10 = Mapping(
        rank=10,
        world_size=16,
        attn_tp_size=8,
        attn_dp_size=2,
        dense_tp_size=1,
        moe_tp_size=1,
        moe_ep_size=8,
    )
    assert _query(ep8_dp2_r10) == ("gloo", tuple(range(8, 16)))
    assert _query(ep8_dp2_r10, shared_l3=True) == ("gloo", tuple(range(16)))

    # Single-rank independent DP replica (DWDP) still needs no CPU group.
    assert _query(_mapping(3, sharing_size=16)) is None

    # Coupled DP layout keeps the world group.
    ep16_dp2 = Mapping(
        rank=10,
        world_size=16,
        attn_tp_size=8,
        attn_dp_size=2,
        dense_tp_size=1,
        moe_tp_size=1,
        moe_ep_size=16,
    )
    assert _query(ep16_dp2) == ("gloo", tuple(range(16)))


def test_independent_dp_decode_graph_and_deepep_mode_without_global_metadata(
    monkeypatch,
):
    from tokenspeed.runtime.execution.forward_step import ForwardStepRunner
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.layers.moe import utils as moe_utils

    runner = ForwardStepRunner.__new__(ForwardStepRunner)
    runner.disable = False
    runner.dp_size = 2
    runner.dp_forward_coordination = False
    runner.disable_padding = False
    runner.dp_local_graph = False
    runner.capture_bs = [1, 2, 4]
    runner.max_capture_bs = 4
    runner.graphs = {("default", bs) for bs in [1, 2, 4]}
    runner.max_tokens_per_req = 1

    decode_ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=2,
        num_extends=0,
        output_layout=ForwardOutputLayout(0, 0, 2, 1),
        input_num_tokens=2,
        forward_mode=ForwardMode.DECODE,
        global_num_tokens=None,
        all_decode_or_idle=False,
    )
    assert runner.can_run(2, decode_ctx)
    assert runner.padded_bs(2, decode_ctx) == 2

    monkeypatch.setattr(moe_utils, "get_deepep_mode", lambda: moe_utils.DeepEPMode.AUTO)
    assert moe_utils.use_deepep_low_latency(decode_ctx, attn_dp_size=2) is True
    extend_ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=1,
        output_layout=ForwardOutputLayout(1, 1, 0, 1),
        input_num_tokens=16,
        forward_mode=ForwardMode.EXTEND,
        global_num_tokens=None,
        all_decode_or_idle=False,
    )
    assert moe_utils.use_deepep_low_latency(extend_ctx, attn_dp_size=2) is False


def test_global_sharded_ple_requires_forward_coordination(monkeypatch):
    from types import SimpleNamespace

    import torch

    from tokenspeed.runtime.execution import model_runner as mr_mod
    from tokenspeed.runtime.execution.model_runner import (
        ModelRunner,
        model_requires_forward_coordination,
    )
    from tokenspeed.runtime.layers.ple_lookup import PLELookup

    ep8_dp2 = Mapping(
        rank=10,
        world_size=16,
        attn_tp_size=8,
        attn_dp_size=2,
        dense_tp_size=1,
        moe_tp_size=1,
        moe_ep_size=8,
    )
    assert not ep8_dp2.requires_forward_coordination

    global_ple = PLELookup(
        ep8_dp2,
        vocab_size=64,
        ngram_heads=2,
        head_dim=4,
        storage_dtype=None,
        output_dtype=torch.float32,
        offload=False,
        table_layout="global_sharded",
        enable_hot_cache=False,
        prefix="",
    )
    local_ple = PLELookup(
        ep8_dp2,
        vocab_size=64,
        ngram_heads=2,
        head_dim=4,
        storage_dtype=None,
        output_dtype=torch.float32,
        offload=False,
        table_layout="attn_tp_sharded",
        enable_hot_cache=False,
        prefix="",
    )
    global_model = torch.nn.Sequential(global_ple)
    local_model = torch.nn.Sequential(local_ple)

    assert model_requires_forward_coordination(ep8_dp2, global_model) is True
    assert model_requires_forward_coordination(ep8_dp2, local_model) is False

    monkeypatch.setattr(
        mr_mod.pg_manager,
        "get_process_group",
        lambda backend, ranks: (backend, ranks),
    )
    runner = ModelRunner.__new__(ModelRunner)
    runner.mapping = ep8_dp2
    runner.server_args = SimpleNamespace(kvstore_storage_backend=None)
    assert runner._weight_update_cpu_group([global_model]) == (
        "gloo",
        tuple(range(16)),
    )
    assert runner._weight_update_cpu_group([local_model]) == (
        "gloo",
        tuple(range(8, 16)),
    )


def test_agree_peer_checkpoint_id_scopes_to_contributing_ranks(monkeypatch):
    import torch

    from tokenspeed.runtime.execution import model_runner as mr_mod
    from tokenspeed.runtime.execution.model_runner import ModelRunner
    from tokenspeed.runtime.layers.ple_lookup import PLELookup

    gathered_groups = []
    monkeypatch.setattr(
        mr_mod.pg_manager,
        "get_process_group",
        lambda backend, ranks: (backend, ranks),
    )

    def _fake_all_gather_object(peers, local, group):
        gathered_groups.append(group)
        for i in range(len(peers)):
            peers[i] = f"{local}-peer-{i}"

    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_all_gather_object)

    def _run(mapping, model=None):
        gathered_groups.clear()
        runner = ModelRunner.__new__(ModelRunner)
        runner.mapping = mapping
        runner.model = torch.nn.Identity() if model is None else model
        runner.peer_checkpoint_id = "local-ckpt"
        runner.agree_peer_checkpoint_id()
        return runner.peer_checkpoint_id, list(gathered_groups)

    # Independent multi-rank DP replica agrees within its attn.tp_group.
    ep8_dp2 = Mapping(
        rank=10,
        world_size=16,
        attn_tp_size=8,
        attn_dp_size=2,
        dense_tp_size=1,
        moe_tp_size=1,
        moe_ep_size=8,
    )
    cid, groups = _run(ep8_dp2)
    assert cid.startswith("forward-")
    assert groups == [("gloo", tuple(range(8, 16)))]

    # Single-rank DWDP replica and non-DP layouts stay local.
    cid_dwdp, groups_dwdp = _run(_mapping(3, sharing_size=16))
    assert cid_dwdp == "local-ckpt"
    assert groups_dwdp == []

    no_dp = Mapping(rank=0, world_size=8, attn_tp_size=8, attn_dp_size=1, moe_ep_size=8)
    cid_nodp, groups_nodp = _run(no_dp)
    assert cid_nodp == "local-ckpt"
    assert groups_nodp == []

    # Coupled DP or global-sharded PLE agrees over the full world.
    global_ple = torch.nn.Sequential(
        PLELookup(
            ep8_dp2,
            vocab_size=64,
            ngram_heads=2,
            head_dim=4,
            storage_dtype=None,
            output_dtype=torch.float32,
            offload=False,
            table_layout="global_sharded",
            enable_hot_cache=False,
            prefix="",
        )
    )
    cid_ple, groups_ple = _run(ep8_dp2, model=global_ple)
    assert cid_ple.startswith("forward-")
    assert groups_ple == [("gloo", tuple(range(16)))]


def test_eagle_multi_step_decode_keeps_global_tokens_none_for_independent_dp(
    monkeypatch,
):
    from types import SimpleNamespace

    import torch

    from tokenspeed.runtime.execution.drafter.eagle import Eagle
    from tokenspeed.runtime.layers.moe import utils as moe_utils

    captured_ctxs = []

    def _run_case(*, dp_forward_coordination: bool):
        captured_ctxs.clear()
        drafter = Eagle.__new__(Eagle)
        drafter.lanes_per_request = 1
        drafter.spec_num_steps = 2
        drafter.tree_lanes = None
        drafter.draft_reads_token_history = False
        drafter.decode_overlap = None
        drafter.dp_size = 2
        drafter.world_size = 16
        drafter.dp_forward_coordination = dp_forward_coordination
        drafter.draft_seq_lens_buf = torch.zeros(4, dtype=torch.int32)
        drafter.hot_token_ids = None
        drafter.token_to_kv_pool = None
        drafter.attn_backend = SimpleNamespace(
            publish_draft_step_locations=lambda **kwargs: None,
        )
        drafter._attach_dsa_topk = lambda topk: None
        drafter._extract_dsa_topk = lambda topk: topk
        drafter._map_hot = lambda ids: ids
        drafter.sample_draft_step = lambda out, *, step: torch.zeros(
            2, dtype=torch.int32
        )

        def _forward(*, ctx, **kwargs):
            captured_ctxs.append(ctx)
            return SimpleNamespace(hidden_states=torch.zeros(2, 4))

        drafter.draft_model_runner = SimpleNamespace(forward=_forward)
        next_tokens = torch.zeros(2, 3, dtype=torch.int32)
        drafter._run_multi_step_decode(
            bs=2,
            draft_ids=torch.zeros(2, dtype=torch.int32),
            hidden=torch.zeros(2, 4),
            next_tokens=next_tokens,
            dsa_topk=(None, None),
            frontier=torch.tensor([4, 5], dtype=torch.int32),
            global_num_tokens=None,
            global_bs=None,
            all_decode_or_idle=False,
            first_input_ids=None,
        )
        assert len(captured_ctxs) == 1
        return captured_ctxs[0]

    monkeypatch.setattr(moe_utils, "get_deepep_mode", lambda: moe_utils.DeepEPMode.AUTO)

    independent_ctx = _run_case(dp_forward_coordination=False)
    assert independent_ctx.global_num_tokens is None
    assert moe_utils.use_deepep_low_latency(independent_ctx, attn_dp_size=2) is True

    coordinated_ctx = _run_case(dp_forward_coordination=True)
    assert coordinated_ctx.global_num_tokens == [2] * 16
    assert moe_utils.use_deepep_low_latency(coordinated_ctx, attn_dp_size=2) is False
