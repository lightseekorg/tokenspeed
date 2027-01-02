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

from __future__ import annotations

import os
import sys
from test.ci_system.ci_register import register_cuda_ci

_TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(_TEST_DIR))

from test.runtime.conftest import TP8_PAGE_SET_BYTES, kimi_recipe, kimi_tp8_layout

import pytest
import torch

register_cuda_ci(est_time=5, suite="runtime-1gpu")


def _plan(num_lcm_blocks: int, *, tp_size: int = 8):
    return kimi_tp8_layout(tp_size=tp_size)[2].bind(num_lcm_blocks)


def test_lcm_reference_geometry_is_exact() -> None:
    plan = _plan(7)

    assert plan.prefix_granularity == 128
    assert plan.lcm_block_bytes == TP8_PAGE_SET_BYTES
    assert len(plan.planes) == 24
    assert {
        group.group_id: group.cache_blocks_per_lcm_block for group in plan.groups
    } == {
        "full_attention": 12,
        "linear_attention_0": 1,
        "linear_attention_1": 1,
        "linear_attention_2": 1,
    }
    fields_by_group = {
        group_id: [field for field in plan.fields if field.group_id == group_id]
        for group_id in (
            "full_attention",
            "linear_attention_0",
            "linear_attention_1",
            "linear_attention_2",
        )
    }
    assert len(fields_by_group["full_attention"]) == 24
    assert all(
        len(fields_by_group[group_id]) == 46
        for group_id in fields_by_group
        if group_id != "full_attention"
    )
    for group_id in (
        "linear_attention_0",
        "linear_attention_1",
        "linear_attention_2",
    ):
        assert {field.plane_id for field in fields_by_group[group_id]} == {
            f"slot.{slot}" for slot in range(23)
        }
    conv = next(
        field for field in plan.fields if field.field_id.endswith(".conv_state")
    )
    assert conv.shape[0] == 3 * 96 * 128 // 8


def test_lcm_geometry_shrinks_with_the_kda_state_at_tp16() -> None:
    """KDA state halves at TP16; the plane and the parent halve with it."""
    plan = _plan(7, tp_size=16)

    assert {
        group.group_id: group.cache_blocks_per_lcm_block for group in plan.groups
    } == {
        "full_attention": 6,
        "linear_attention_0": 1,
        "linear_attention_1": 1,
        "linear_attention_2": 1,
    }
    # Half the TP8 state needs half the plane width, so the parent halves.
    assert plan.lcm_block_bytes == TP8_PAGE_SET_BYTES // 2
    assert len(plan.planes) == 24
    conv = next(
        field for field in plan.fields if field.field_id.endswith(".conv_state")
    )
    assert conv.shape[0] == 3 * 96 * 128 // 16


def test_attention_dp_layouts_grow_the_mla_packing() -> None:
    """Attention-DP (tp < 8) grows the KDA state; the packing follows it.

    The original constant-12 packing made every tp < 8 boot fail on the
    exact-page-stride check: the state outgrew the plane and the planner
    widened it, breaking the latent kernel's implicit 73,728-byte stride.
    """
    latent_page_bytes = 128 * 576
    for tp_size, mla_packing in ((4, 23), (2, 45), (1, 89)):
        plan = _plan(7, tp_size=tp_size)

        assert {
            group.group_id: group.cache_blocks_per_lcm_block for group in plan.groups
        } == {
            "full_attention": mla_packing,
            "linear_attention_0": 1,
            "linear_attention_1": 1,
            "linear_attention_2": 1,
        }
        assert plan.lcm_block_bytes == 24 * mla_packing * latent_page_bytes
        assert len(plan.planes) == 24


def test_bf16_kda_state_halves_the_parent_at_tp8() -> None:
    """``--mamba-ssm-dtype bfloat16`` halves each KDA state page, so the
    smallest MLA packing that still covers one state plane halves too."""
    _, _, layout = kimi_tp8_layout(mamba_ssm_dtype="bfloat16")
    plan = layout.bind(7)

    assert {
        group.group_id: group.cache_blocks_per_lcm_block for group in plan.groups
    } == {
        "full_attention": 6,
        "linear_attention_0": 1,
        "linear_attention_1": 1,
        "linear_attention_2": 1,
    }
    assert plan.lcm_block_bytes == TP8_PAGE_SET_BYTES // 2
    recurrent = next(
        field for field in plan.fields if field.field_id.endswith(".recurrent_state")
    )
    assert recurrent.dtype == "bfloat16"


def test_latent_stride_stays_exact_for_every_tp() -> None:
    """The MLA kernel indexes pages by an implicit payload-sized stride."""
    latent_page_bytes = 128 * 576
    for tp_size in (1, 2, 4, 8, 16):
        plan = _plan(7, tp_size=tp_size)
        latent = next(
            field for field in plan.fields if field.field_id.endswith(".latent_kv")
        )
        assert latent.page_stride_bytes == latent_page_bytes, tp_size


def test_bf16_mla_cache_reuses_the_same_packing_rule() -> None:
    """The packing is a ratio of byte counts, so the cache dtype scales it."""
    _, _, layout = kimi_tp8_layout(tp_size=1, kv_cache_dtype=torch.bfloat16)
    plan = layout.bind(7)

    latent_page_bytes = 128 * 576 * 2
    assert {
        group.group_id: group.cache_blocks_per_lcm_block for group in plan.groups
    } == {
        "full_attention": 45,
        "linear_attention_0": 1,
        "linear_attention_1": 1,
        "linear_attention_2": 1,
    }
    latent = next(
        field for field in plan.fields if field.field_id.endswith(".latent_kv")
    )
    assert latent.page_stride_bytes == latent_page_bytes


@pytest.mark.parametrize(
    "device,backend_name,kvp_size",
    [("cpu", "mla", 1), ("cuda", "tokenspeed_mla", 1), ("cuda", "tokenspeed_mla", 4)],
)
def test_speculative_verify_workspace_is_reserved_outside_the_arena(
    device,
    backend_name,
    kvp_size,
) -> None:
    from dataclasses import replace

    recipe, _, layout = kimi_tp8_layout(
        draft_layers=5,
        max_bs=4,
        max_resident_requests=12,
        pd_enabled=True,
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=8,
    )
    recipe.server_args.disaggregation_mode = "decode"

    recipe.attn_config = replace(
        recipe.attn_config,
        device=device,
        kvp_size=kvp_size,
        kvp_group=tuple(range(kvp_size)),
        components=(
            replace(recipe.attn_config.components[0], backend_name=backend_name),
            *recipe.attn_config.components[1:],
        ),
    )

    # The four execution slots and the two reserved rows (null and graph
    # padding) each hold sixteen (the default capacity) FP32 U/K/decay records
    # and an eleven-row (8 draft tokens + 3) BF16 pre-convolution ring per
    # layer, plus one INT32 accepted count and ring state every layer shares;
    # the eight extra resident requests hold none. Four batch rows keep their
    # execution slots and the prepare's (count, ring head) snapshot.
    ring_bytes = 69 * (8 + 3) * 4608 * 2
    retained_bytes = 6 * (69 * 12 * 16 * 128 * 3 * 4 + ring_bytes + 2 * 4)
    descriptor_bytes = 69 * (13 * 8 + 4)
    record_slot_bytes = 4 * 8
    snapshot_bytes = 4 * 2 * 4
    expected_workspace_bytes = (
        retained_bytes + descriptor_bytes + record_slot_bytes + snapshot_bytes
    )

    setup = recipe.setup()

    assert recipe.workspace_bytes() == expected_workspace_bytes
    assert setup.fixed_workspace_bytes == expected_workspace_bytes
    expected_parents = (
        recipe.cache_budget_bytes - expected_workspace_bytes
    ) // layout.lcm_block_bytes - 1
    assert setup.spec.memory_plan.num_lcm_blocks == expected_parents


def test_the_amd_kvp_prefill_reserves_its_gather_workspace(monkeypatch) -> None:
    """Kimi-K3.1 over KVP pages on AMD, or on NVIDIA where the registry's
    sparse prefill core declares ``row_shard`` (a prefill over gathered
    histories, ``dsa_kvp_history_prefill``): the recipe plans the DSA history
    gather workspace beside the KDA verify staging, and alone on a
    prefill-only engine; elsewhere or in a bitwise envelope the verify
    staging alone. Under ``row_shard`` (``dsa_kvp_history_rows_sharded``) the
    workspace holds at most ``DSA_KVP_HISTORY_TOKENS`` of history; on AMD one
    whole history. The registry is stood in for by a selected core that
    declares the feature, one beside a lower-priority core declaring it, and
    one where no core does."""
    from dataclasses import replace
    from types import SimpleNamespace

    from tokenspeed_kernel.selection import NoKernelFoundError

    from tokenspeed.runtime.layers.attention.configs import dsa as dsa_configs
    from tokenspeed.runtime.layers.attention.configs.dsa import (
        DSA_KVP_HISTORY_TOKENS,
        dsa_history_gather_workspace_bytes,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    recipe, _, _ = kimi_tp8_layout(
        draft_layers=5,
        max_bs=4,
        speculative_algorithm="EAGLE3",
        speculative_num_draft_tokens=4,
        dsa_index_k_format="fp8_scaled",
    )
    recipe.attn_config = replace(
        recipe.attn_config,
        device="cuda",
        kvp_size=8,
        kvp_group=tuple(range(8)),
        components=(
            replace(recipe.attn_config.components[0], backend_name="dsa"),
            *recipe.attn_config.components[1:],
        ),
    )

    def on(
        *, is_amd: bool, is_nvidia: bool = False, sharding: str | None = None
    ) -> None:
        """``sharding`` is the core the row_shard query selects, if any."""
        monkeypatch.setattr(
            dsa_configs,
            "current_platform",
            lambda: SimpleNamespace(is_amd=is_amd, is_nvidia=is_nvidia),
        )

        def select(family, mode, signature, *, traits, features=None):
            assert (family, mode, traits["return_lse"]) == (
                "attention",
                "dsa_prefill",
                False,
            )
            if not features:
                return SimpleNamespace(name="core")
            if sharding is None:
                raise NoKernelFoundError("no core declares row_shard")
            return SimpleNamespace(name=sharding)

        monkeypatch.setattr(dsa_configs, "select_kernel", select)

    on(is_amd=False)
    verify = recipe.workspace_bytes()
    assert verify > 0
    long_context = replace(recipe.attn_config, context_len=4 * DSA_KVP_HISTORY_TOKENS)
    on(is_amd=False, is_nvidia=True, sharding="core")
    assert dsa_configs.dsa_kvp_history_rows_sharded(recipe.attn_config)
    capped = dsa_history_gather_workspace_bytes(
        long_context, max_model_len=4 * DSA_KVP_HISTORY_TOKENS
    )
    assert capped == dsa_history_gather_workspace_bytes(
        recipe.attn_config, max_model_len=DSA_KVP_HISTORY_TOKENS
    )
    assert recipe.workspace_bytes() > verify
    with monkeypatch.context() as patch:
        patch.setitem(global_server_args_dict, "enable_prefill_throwaway", True)
        assert (
            dsa_history_gather_workspace_bytes(
                long_context, max_model_len=long_context.context_len
            )
            == capped
        )
    on(is_amd=True)
    assert not dsa_configs.dsa_kvp_history_rows_sharded(recipe.attn_config)
    assert (
        dsa_history_gather_workspace_bytes(
            long_context, max_model_len=4 * DSA_KVP_HISTORY_TOKENS
        )
        == 4 * capped
    )
    history = dsa_history_gather_workspace_bytes(
        recipe.attn_config, max_model_len=recipe.attn_config.context_len
    )
    assert history > 0
    assert recipe.workspace_bytes() == verify + history
    # A bitwise envelope keeps the sharded arm, which gathers no history.
    monkeypatch.setitem(global_server_args_dict, "numerics", "rl-bitwise")
    assert recipe.workspace_bytes() == verify
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    recipe.server_args.disaggregation_mode = "prefill"
    assert recipe.workspace_bytes() == history
    # NVIDIA without a row_shard core keeps the sharded arm, which gathers no history.
    for sharding in ("lower-priority core", None):
        on(is_amd=False, is_nvidia=True, sharding=sharding)
        assert not dsa_configs.dsa_kvp_history_prefill(recipe.attn_config)
        assert recipe.workspace_bytes() == 0


# Asks the row_shard question of K3.1's KVP8 target in a fresh process before
# any attention backend is imported, as the recipe sizes the cache, then again
# after the DSA leaf's import; prints both answers.
_CORE_QUERY_BEFORE_THE_BACKEND = """
import sys

import torch

from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.dsa import (
    DSAConfig,
    dsa_kvp_history_rows_sharded,
)

spec = DSAConfig(
    backend_name="dsa",
    num_attention_heads=96,
    num_kv_heads=96,
    head_dim=192,
    attn_tp_size=8,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    scaling=192**-0.5,
    kv_cache_dim=576,
    index_topk=2048,
    index_head_dim=128,
    index_n_heads=64,
    index_k_format="fp8_scaled",
    indexer_logits_dtype=torch.float32,
)
config = AttnConfig(
    device="cuda",
    dtype=torch.bfloat16,
    kv_cache_dtype=torch.float8_e4m3fn,
    kernel_page_size=None,
    context_len=4096,
    max_bs=4,
    max_resident_requests=4,
    kv_cache_quant_method=None,
    kvp_size=8,
    kvp_group=tuple(range(8)),
    components=(spec,),
)
assert "tokenspeed.runtime.layers.attention.backends.paged.dsa" not in sys.modules
before = dsa_kvp_history_rows_sharded(config)
import tokenspeed.runtime.layers.attention.backends.paged.dsa  # noqa: E402,F401

print(before, dsa_kvp_history_rows_sharded(config))
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_the_row_shard_query_does_not_depend_on_the_backend_import() -> None:
    """The recipe sizes the history gather workspace before the engine
    imports the DSA leaf, whose kernel package registers the sparse prefill
    cores: the row_shard query registers them itself, so it answers the same
    before that import as after it."""
    import subprocess
    from pathlib import Path

    result = subprocess.run(
        [sys.executable, "-c", _CORE_QUERY_BEFORE_THE_BACKEND],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    before, after = result.stdout.split()[-2:]
    assert before == after, result.stdout


def test_prefill_only_kimi_reserves_no_decode_workspace() -> None:
    """A prefill-only engine has no decode records, with or without a drafter."""
    recipe, _, _ = kimi_tp8_layout(
        draft_layers=5,
        max_bs=4,
        speculative_algorithm=None,
        speculative_num_draft_tokens=8,
    )

    recipe.server_args.disaggregation_mode = "prefill"
    assert recipe.workspace_bytes() == 0


def test_lcm_parent_demand_uses_per_group_packing() -> None:
    recipe, _, layout = kimi_tp8_layout(max_bs=1, max_scheduled_tokens=8_192)

    # State groups hold one live page per request in steady state. The full
    # history uses ceil(1024 / 12) = 86 parents; three state groups use one
    # parent each. The inverse capacity search must agree at the boundary.
    assert recipe.parents_needed(layout, 131_072) == 89
    admitted = recipe.token_capacity(layout, 89)
    assert admitted >= 131_072
    assert recipe.parents_needed(layout, admitted) <= 89
    assert recipe.token_capacity(layout, 88) < admitted


def test_sparse_state_parent_demand_tracks_decode_and_overlap_width() -> None:
    baseline, _, layout = kimi_tp8_layout(
        max_bs=3,
        max_scheduled_tokens=8_192,
        decode_input_tokens=128,
        overlap_schedule_depth=0,
    )
    overlapped, _, _ = kimi_tp8_layout(
        max_bs=3,
        max_scheduled_tokens=8_192,
        decode_input_tokens=128,
        overlap_schedule_depth=1,
    )

    # State tables keep one live block per request regardless of decode width or
    # overlap. Additional full-attention protection still fits in the same packed parent.
    assert overlapped.parents_needed(layout, 131_072) == baseline.parents_needed(
        layout, 131_072
    )


def test_k3_merged_solve_with_draft_shares_page_ids():
    """One big model: five BF16 draft MLA layers join the K3 solve as
    continuation layers 93-97 in the full_attention group — same packing/page-id
    space, one plan, one arena."""
    _, _, merged = kimi_tp8_layout(draft_layers=5)
    # 24 target MLA planes + 5 draft continuation planes.
    assert len(merged.plane_bytes) == 29
    assert dict(merged.group_packing)["full_attention"] == 12
    plan = merged.bind(7)
    target_field = plan.field("layer.3.latent_kv")
    assert target_field.element_size == 1
    target_plane_ids = {f"slot.{slot}" for slot in range(24)}
    for draft_index, global_layer_id in enumerate(range(93, 98)):
        draft_field = plan.field(f"layer.{global_layer_id}.latent_kv")
        assert draft_field.group_id == target_field.group_id == "full_attention"
        # Planes number by tenancy, not by layer id: the draft layers are the
        # group's 25th..29th tenants, continuing the target's slot.0..23.
        assert draft_field.plane_id == f"slot.{24 + draft_index}"
        assert draft_field.plane_id not in target_plane_ids
        assert draft_field.element_size == 2
        assert draft_field.page_stride_bytes == 2 * target_field.page_stride_bytes
    # One group -> one page-id space: same page_count by identity.
    assert plan.group("full_attention").page_count == 1 + 7 * 12
    assert merged.lcm_block_bytes == 30_081_024
    assert plan.arena_bytes == 8 * merged.lcm_block_bytes


def test_k3_binding_utilization_with_real_bf16_draft_geometry():
    """Binding-hole metric on real K3 geometry: full bindings use
    the whole parent; state bindings use 88.2%, dropping to ~62.2% when the
    five BF16 draft planes widen the parent."""
    base = kimi_tp8_layout()[2].bind(10)
    report = base.capacity_report()
    assert abs(report["full_attention"]["binding_utilization"] - 1.0) < 1e-3
    for k in range(3):
        assert (
            abs(report[f"linear_attention_{k}"]["binding_utilization"] - 0.882) < 1e-3
        )

    merged = kimi_tp8_layout(draft_layers=5)[2]
    merged = merged.bind(10)
    widened = merged.capacity_report()
    assert abs(widened["full_attention"]["binding_utilization"] - 1.0) < 1e-3
    assert abs(widened["linear_attention_0"]["binding_utilization"] - 0.6224) < 1e-3


@pytest.mark.parametrize("limit", [1, 16384])
@pytest.mark.parametrize("kvp_size", [1, 4])
def test_token_limit_retains_kda_working_set(limit, kvp_size):
    from dataclasses import replace

    recipe, _, layout = kimi_tp8_layout(max_bs=4)
    recipe.attn_config = replace(
        recipe.attn_config,
        device="cuda",
        kvp_size=kvp_size,
        kvp_group=tuple(range(kvp_size)),
        components=(
            replace(recipe.attn_config.components[0], backend_name="flashmla"),
            recipe.attn_config.components[1],
        ),
    )
    recipe.server_args.max_total_tokens = limit
    setup = recipe.setup()
    assert setup.spec.token_capacity == limit
    assert setup.spec.memory_plan.num_lcm_blocks == recipe.parents_needed(layout, limit)
    assert recipe.parents_needed(layout, limit) > (
        limit // (recipe._max_packing(layout) * layout.prefix_granularity)
    )


@pytest.mark.parametrize("capacity", [4, 8, 24])
def test_kda_history_capacity_sizes_each_execution_slot(capacity):
    """--linear-attn-history-capacity sets the records an execution slot keeps per
    layer; resident requests beyond max_bs keep none."""
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.kda import (
        kda_execution_slot_bytes,
    )

    recipe = kimi_recipe(
        speculative_num_draft_tokens=4,
        max_resident_requests=7,
        kda_history_capacity=capacity,
    )
    smaller = kimi_recipe(
        speculative_num_draft_tokens=4,
        max_resident_requests=6,
        kda_history_capacity=capacity,
    )
    # Records and rings live in execution slots, so residency adds none; each
    # execution slot holds its records, its seven-row (4 + 3) ring, its count
    # and ring state.
    assert recipe.workspace_bytes() == smaller.workspace_bytes()
    assert kda_execution_slot_bytes(
        recipe.attn_config, recipe.groups(), draft_token_num=4
    ) == (69 * 3 * 12 * capacity * 128 * 4 + 69 * 7 * 4608 * 2 + 2 * 4)


def test_kda_history_capacity_below_the_verify_window_is_refused():
    recipe = kimi_recipe(speculative_num_draft_tokens=8, kda_history_capacity=4)
    with pytest.raises(ValueError, match="at least the verify window"):
        recipe.workspace_bytes()


def test_default_kda_history_capacity_refuses_a_window_wider_than_16():
    """The default of 16 does not stretch: a wider window sets the option."""
    recipe = kimi_recipe(speculative_num_draft_tokens=20)
    with pytest.raises(ValueError, match="at least the verify window"):
        recipe.workspace_bytes()


@pytest.mark.parametrize(
    ("width", "history_capacity", "capacity"),
    [(1, None, 16), (4, None, 16), (20, 20, 20)],
)
def test_kimi_checkpoint_is_independent_of_request_history(
    width, history_capacity, capacity
):
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.kda import (
        kda_execution_slot_bytes,
    )

    recipe = kimi_recipe(
        speculative_num_draft_tokens=width,
        max_resident_requests=7,
        kda_history_capacity=history_capacity,
    )
    schema = recipe.groups()
    assert schema == kimi_recipe().groups()
    fields = {
        field.field_id: field
        for spec, fields in schema
        if spec.attn_kind == "state"
        for field in fields
    }
    # Cache pages hold only dense checkpoints, as they do without retained history.
    assert {name.rsplit(".", 1)[1] for name in fields} == {
        "conv_state",
        "recurrent_state",
    }
    # Records and rings live in execution slots, so residency adds none; each
    # execution slot holds its FP32 records, its width + 3 row BF16
    # pre-convolution ring, and the count and ring state every layer shares.
    smaller = kimi_recipe(
        speculative_num_draft_tokens=width,
        max_resident_requests=6,
        kda_history_capacity=history_capacity,
    )
    assert recipe.workspace_bytes() == smaller.workspace_bytes()
    assert kda_execution_slot_bytes(
        recipe.attn_config, schema, draft_token_num=width
    ) == (69 * 3 * 12 * capacity * 128 * 4 + 69 * (width + 3) * 4608 * 2 + 2 * 4)
    recipe.server_args.disaggregation_mode = "prefill"
    assert recipe.groups() == schema
    assert recipe.workspace_bytes() == 0


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA portable retained kernels",
)
@pytest.mark.parametrize("head_dim", [64, 128])
def test_retained_recipe_supports_portable_square_geometry(head_dim):
    from dataclasses import replace

    from tokenspeed.runtime.layers.attention.configs.linear_attn import LinearAttnConfig
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.kda import (
        kda_retained_supported,
    )

    recipe = kimi_recipe()
    linear = recipe.attn_config.component(LinearAttnConfig)
    config = replace(
        recipe.attn_config,
        components=tuple(
            (
                replace(component, head_k_dim=head_dim, head_v_dim=head_dim)
                if component is linear
                else component
            )
            for component in recipe.attn_config.components
        ),
    )
    assert kda_retained_supported(config)


def test_retained_recipe_rejects_nonsquare_recurrent_geometry():
    from dataclasses import replace

    from tokenspeed.runtime.layers.attention.configs.linear_attn import LinearAttnConfig
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.kda import (
        kda_retained_supported,
    )

    recipe = kimi_recipe()
    linear = recipe.attn_config.component(LinearAttnConfig)
    config = replace(
        recipe.attn_config,
        components=tuple(
            replace(component, head_k_dim=64) if component is linear else component
            for component in recipe.attn_config.components
        ),
    )
    assert not kda_retained_supported(config)
