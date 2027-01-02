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

"""The probe arena: its size, which boots get one, and how the factory builds it."""

from __future__ import annotations

import ast
import contextlib
import functools
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch

# Both entry points need the test dir (siblings) and the root (test.runtime.*).
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.execution import device, prefill_graph  # noqa: E402
from tokenspeed.runtime.execution.cudagraph_memory import (  # noqa: E402
    probe_arena_parent_blocks,
)
from tokenspeed.runtime.layers.attention import registry  # noqa: E402
from tokenspeed.runtime.layers.attention.kv_cache.recipes import setup  # noqa: E402
from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (  # noqa: E402
    CacheRuntimeContract,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (  # noqa: E402
    CacheGroupSpec,
)
from tokenspeed.runtime.pd.host_peer import build_host_peer  # noqa: E402

RUNTIME = pathlib.Path(__file__).resolve().parents[2] / "python/tokenspeed/runtime"


def _kimi_k3_recipe(**kwargs):
    from test.runtime.conftest import kimi_recipe

    return kimi_recipe(**{"max_bs": 8, **kwargs})


def _glm53_flash_recipe():
    from test.runtime.test_glm53_flash_cache_spec import _recipe

    return _recipe(tp_size=8, mla_cache_dtype=torch.bfloat16)


def _glm_loop_recipe():
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.configs.glm_loop import (
        GlmLoopAttentionConfig,
    )

    layer_types = ("full_attention",) * 3 + ("sliding_attention",)
    dsa = GlmLoopAttentionConfig(
        backend_name="dsa",
        num_attention_heads=64,
        num_kv_heads=64,
        head_dim=256,
        attn_tp_size=8,
        cache_layer_types=layer_types,
        sliding_window_tokens=128,
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        scaling=256**-0.5,
        kv_cache_dim=576,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        index_k_format="fp8_scaled",
        indexer_logits_dtype=torch.float32,
    )
    return setup.cache_recipe(
        "glm_loop",
        server_args=SimpleNamespace(
            kv_offload_config=None,
            max_total_tokens=None,
            chunked_prefill_size=8192,
            disaggregation_mode="null",
            enable_prefix_caching=True,
            speculative_algorithm=None,
            speculative_num_draft_tokens=None,
        ),
        model_config=SimpleNamespace(num_attention_layers=len(layer_types)),
        attn_config=AttnConfig(
            device="cpu",
            dtype=torch.bfloat16,
            kv_cache_dtype=torch.bfloat16,
            kv_cache_quant_method="none",
            context_len=4096,
            max_bs=16,
            max_resident_requests=16,
            components=(dsa,),
        ),
        draft_model_config=None,
        draft_attn_config=None,
        cache_budget_bytes=1 << 34,
        probe_batch_rows=None,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
    )


def _deepseek_v41_recipe():
    from test.runtime.test_deepseek_v41_cache import _recipe

    return _recipe("cpu")


# The families whose per-group demand sizes their own parents.
_RECIPES = {
    "kimi_k3": _kimi_k3_recipe,
    "glm53_flash": _glm53_flash_recipe,
    "glm_loop": _glm_loop_recipe,
    "deepseek_v41": _deepseek_v41_recipe,
}
_NO_FIXTURE = {
    "mha",
    "mla",
    "dsa",
    "msa",
    "qwen_gdn",
    "qwen4_exp",
    "inkling",
    "mamba2",
    # Its arena is built end to end by test_nemochonk_sparse_mqa's fixtures.
    "nemochonk",
}


def _function(module: str, name: str) -> ast.FunctionDef:
    tree = ast.parse((RUNTIME / module).read_text())
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _keyword(function: ast.FunctionDef, callee: str, keyword: str) -> ast.expr:
    call = next(
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", getattr(node.func, "attr", None)) == callee
        and any(kw.arg == keyword for kw in node.keywords)
    )
    return next(kw.value for kw in call.keywords if kw.arg == keyword)


def test_every_registered_family_is_either_driven_here_or_named() -> None:
    assert set(setup._RECIPES) == set(_RECIPES) | _NO_FIXTURE


@pytest.mark.parametrize("rows", [2, 1024])
@pytest.mark.parametrize("family", sorted(_RECIPES))
def test_every_family_binds_a_probe_arena_and_reports_its_cost(family, rows) -> None:
    recipe = _RECIPES[family]()
    recipe.cache_budget_bytes = 0
    recipe.probe_batch_rows = rows

    built = recipe.setup()

    plan = built.spec.memory_plan
    assert built.spec.token_capacity > 0
    # A floor, not a size: the arena also has to admit one token per group.
    assert plan.num_lcm_blocks >= rows
    assert built.cache_budget_bytes == recipe.workspace_bytes() + plan.arena_bytes


@pytest.mark.parametrize("family", sorted(_RECIPES))
def test_probe_holds_disjoint_parents_for_every_capture_group(family) -> None:
    recipe = _RECIPES[family]()
    recipe.cache_budget_bytes = 0
    recipe.probe_batch_rows = 64
    built = recipe.setup()
    shards = {spec.group_id: spec.shard_count for spec in built.spec.cache_group_specs}
    parents = sum(
        -(-64 // (group.cache_blocks_per_lcm_block * shards[group.group_id]))
        for group in built.spec.memory_plan.groups
    )
    assert built.spec.memory_plan.num_lcm_blocks >= parents


def _dummy_prefill_graph(built, *, max_bs: int, context_len: int):
    """A prefill graph over the arena of ``built``, for its dummy batches: the
    real arena, request buffers and block-table packer, and a backend that
    takes the metadata."""
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    graph = prefill_graph.PrefillGraph.__new__(prefill_graph.PrefillGraph)
    graph.memory_saver_adapter = TorchMemorySaverAdapter.create(
        enable=False, device="cpu"
    )
    graph.attn_backend = SimpleNamespace(init_forward_metadata=lambda **_: None)
    graph.token_to_kv_pool = SimpleNamespace(
        arena=CacheArena(
            built.spec.memory_plan,
            "cpu",
            cache_group_specs=built.spec.cache_group_specs,
            storage_plan=built.spec.storage_plan,
        )
    )
    graph.config = SimpleNamespace(
        device="cpu",
        context_len=context_len,
        physical_context_len=context_len,
        world_size=1,
        query_shard_size=1,
        query_shard_rank=0,
    )
    graph.dp_size = 1
    graph.drafter = None
    graph.input_buffers = InputBuffers(
        max_bs=max_bs,
        max_num_tokens=max_bs,
        state_write_padding_pool_index=0,
        device="cpu",
    )
    return graph


@pytest.mark.parametrize("family", sorted(_RECIPES))
def test_the_largest_dummy_batch_is_what_the_arena_holds(family) -> None:
    recipe = _RECIPES[family]()
    recipe.cache_budget_bytes = 0
    recipe.probe_batch_rows = 16
    graph = _dummy_prefill_graph(recipe.setup(), max_bs=2048, context_len=4096)
    most = graph.max_dummy_requests()
    assert 16 <= most < 2048
    assert graph.make_dummy_batch(most, most).bs == most
    with pytest.raises(ValueError, match="page ID outside"):
        graph.make_dummy_batch(most + 1, most + 1)


def test_a_default_mtp_server_drafts_after_prompts_on_its_probe_arena(tmp_path) -> None:
    """GLM-5's MTP draft at the default concurrency: the decode graphs go up to
    80 requests, more than the probe arena has blocks for."""
    import json
    from test.runtime.test_glm_dsa_prefill_graph import _GLM_CONFIG

    from tokenspeed.runtime.configs.model_config import ModelConfig
    from tokenspeed.runtime.execution.forward_step import (
        DecodeLadderArgs,
        get_batch_sizes_to_capture,
    )
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.utils.server_args import ServerArgs

    (tmp_path / "config.json").write_text(
        json.dumps({**_GLM_CONFIG, "index_share_for_mtp_iteration": True})
    )
    args = ServerArgs(
        model=str(tmp_path),
        dtype="bfloat16",
        chunked_prefill_size=8192,
        speculative_algorithm="MTP",
        draft_model_path_use_base=True,
        speculative_num_steps=5,
        speculative_num_draft_tokens=6,
        speculative_eagle_topk=1,
        disable_kvstore=True,
    )
    args.mapping.rank = 0
    target, draft = (
        ModelConfig(
            str(tmp_path),
            trust_remote_code=False,
            model_override_args="{}",
            dtype="bfloat16",
            is_draft_worker=is_draft,
            server_args=args,
        )
        for is_draft in (False, True)
    )
    recipe = setup.cache_recipe(
        "dsa",
        server_args=args,
        model_config=target,
        attn_config=registry._create_attn_config(args, target),
        draft_model_config=draft,
        draft_attn_config=registry._create_attn_config(args, draft, is_draft=True),
        cache_budget_bytes=0,
        decode_input_tokens=6,
        overlap_schedule_depth=1,
        probe_batch_rows=device.probe_arena_floor(
            args,
            target,
            args.chunked_prefill_size,
            decoder_rows_per_request=None,
        ),
    )
    graph = _dummy_prefill_graph(
        recipe.setup(), max_bs=args.max_num_seqs, context_len=target.context_len
    )
    ladder = get_batch_sizes_to_capture(
        DecodeLadderArgs(
            cudagraph_capture_sizes=args.cudagraph_capture_sizes,
            max_num_seqs=args.max_num_seqs,
            data_parallel_size=args.mapping.attn.dp_size,
            disable_cuda_graph_padding=args.disable_cuda_graph_padding,
            max_cudagraph_capture_size=args.max_cudagraph_capture_size,
        )
    )
    rounds = []
    graph.drafter = SimpleNamespace(
        run=lambda *, base_ctx, **_: rounds.append(base_ctx.bs)
    )
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.prefill_graph = graph
    executor.drafter = graph.drafter
    executor.input_buffers = graph.input_buffers
    executor.forward_step = SimpleNamespace(capture_bs=ladder)
    executor.draft_attn_backend = None
    executor.device = "cpu"
    executor._forward_dummy_extend = lambda ctx, rows: LogitsProcessorOutput(
        next_token_logits=None, hidden_states=torch.zeros(rows, 1)
    )
    executor._warm_prompt_rounds()
    most = graph.max_dummy_requests()
    assert 16 <= most < max(ladder)
    counts = {min(count, most) for bs in ladder for count in (bs, bs + 1)}
    assert rounds == sorted(counts, reverse=True)


def test_the_probe_arena_does_not_grow_with_max_num_seqs() -> None:
    def arena_bytes(max_bs: int) -> int:
        recipe = _kimi_k3_recipe(max_bs=max_bs)
        recipe.cache_budget_bytes = 0
        recipe.probe_batch_rows = 2
        return recipe.setup().spec.memory_plan.arena_bytes

    assert arena_bytes(8) == arena_bytes(512)
    # The arena is floored by the rows the probe fabricates, not by
    # max_num_seqs: a one-request server still has to admit the probe's two
    # rows, so it cannot come out smaller.
    assert arena_bytes(1) == arena_bytes(512)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires an NVIDIA GPU",
)
def test_offload_probe_budget_includes_hot_storage(monkeypatch) -> None:
    from dataclasses import replace
    from test.runtime.test_cache_setup import _mla_config

    from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena
    from tokenspeed.runtime.layers.attention.kv_cache.offload_config import (
        KVOffloadPolicy,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.ordinary import (
        OrdinaryRecipe,
    )

    attn_config = replace(_mla_config(), device=f"cuda:{torch.cuda.current_device()}")
    recipe = OrdinaryRecipe(
        family="mla",
        server_args=SimpleNamespace(
            kv_offload_config=None,
            max_total_tokens=None,
            disaggregation_mode="null",
            chunked_prefill_size=1024,
            enable_prefix_caching=False,
        ),
        model_config=SimpleNamespace(
            num_attention_layers=2, hf_config=SimpleNamespace()
        ),
        attn_config=attn_config,
        draft_model_config=None,
        draft_attn_config=None,
        cache_budget_bytes=0,
        probe_batch_rows=2,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
    )
    policy = KVOffloadPolicy(
        field_ids=("layer.0.latent_kv",),
        hot_tokens=4096,
        reserved_tokens=1,
        topk=2048,
        queries=1,
        host_budget_bytes=1 << 30,
        overlap=True,
        cyclic_tokens=0,
        selection_consumers=(),
    )
    monkeypatch.setattr(recipe, "offload_policy", lambda: policy)
    setup = recipe.setup()
    arena = CacheArena(
        setup.spec.memory_plan,
        attn_config.device,
        cache_group_specs=setup.spec.cache_group_specs,
        storage_plan=setup.spec.storage_plan,
    )
    report = registry._cache_storage_report(
        configured_cache_bytes=setup.cache_budget_bytes,
        pool=SimpleNamespace(arena=arena),
        fixed_workspace_bytes=setup.fixed_workspace_bytes,
    )
    assert report["allocated_cache_bytes"] > arena.plan.arena_bytes
    assert report["allocated_cache_bytes"] <= setup.cache_budget_bytes
    assert report["planned_peak_cache_bytes"] == setup.cache_budget_bytes

    # Serving uses the same configured token cap as the ordinary recipe.
    # CapacityModel's per-request rounding is for admission working sets,
    # not an extra parent to add to a flat history capacity limit.
    recipe.probe_batch_rows = None
    recipe.cache_budget_bytes = 1 << 30
    recipe.server_args.max_total_tokens = 512
    del recipe.token_limit  # Rebuild with a changed startup configuration.
    serving = recipe.setup()
    assert serving.spec.token_capacity == 512
    rows = serving.spec.storage_plan.offload.device_rows
    # With the history cap reached, serving must keep the demand-sized pool
    # instead of spending the remaining budget on unusable hot rows.
    assert rows == setup.spec.storage_plan.offload.device_rows
    assert serving.spec.storage_plan.device_budget_bytes < recipe.cache_budget_bytes
    serving_arena = CacheArena(
        serving.spec.memory_plan,
        attn_config.device,
        cache_group_specs=serving.spec.cache_group_specs,
        storage_plan=serving.spec.storage_plan,
    )
    assert serving_arena.compute_field("layer.0.latent_kv").shape[0] == rows

    recipe.attn_config = replace(recipe.attn_config, context_len=131072)
    longer = recipe.setup()
    assert longer.spec.storage_plan.offload.device_rows == rows


def test_the_override_reaches_the_plan_through_the_factory_seam() -> None:
    from test.runtime.conftest import kimi_recipe

    template = kimi_recipe(max_bs=8)
    built = setup.prepare_cache_setup(
        family="kimi_k3",
        server_args=template.server_args,
        model_config=template.model_config,
        attn_config=template.attn_config,
        draft_model_config=None,
        draft_attn_config=None,
        cache_budget_bytes=0,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
        probe_batch_rows=64,
    )

    plan = built.spec.memory_plan
    assert plan.num_lcm_blocks >= 64
    assert built.cache_budget_bytes == template.workspace_bytes() + plan.arena_bytes


@pytest.mark.parametrize(
    "tokens, context, capture_batch_sizes, expected",
    [
        (8192, 4096, None, 2),
        (32768, 8192, None, 4),
        (8192, 3000, None, 3),
        (8193, 4096, None, 3),
        (100, 64, None, 2),
        # A configured capture batch size fabricates that many rows whatever the bucket.
        (8192, 40960, None, 1),
        (8192, 40960, [1, 8, 32], 32),
    ],
)
def test_the_floor_is_the_widest_row_count_the_probe_fabricates(
    tokens, context, capture_batch_sizes, expected
) -> None:
    from tokenspeed.runtime.execution.prefill_graph import get_prefill_token_buckets

    floor = probe_arena_parent_blocks(
        max_forward_tokens=tokens,
        context_len=context,
        capture_batch_sizes=capture_batch_sizes,
        decoder_requests=0,
        drafter_requests=0,
    )
    assert floor == expected
    widest = max(
        get_prefill_token_buckets(
            SimpleNamespace(
                disable_prefill_graph=False,
                prefill_graph_max_tokens=tokens,
                prefill_graph_capture_sizes=None,
                chunked_prefill_size=tokens,
            )
        )
    )
    assert floor * context >= widest


@pytest.mark.parametrize(
    "ceiling, capture_batch_sizes, context, rows_per_request, "
    "max_num_seqs, algorithm, expected",
    [
        # Unset capture batch sizes fabricate the default 4 requests, up to max_num_seqs.
        (None, None, 4096, None, 80, None, 4),
        (None, None, 40960, None, 3, None, 3),
        # At a fixed 8192-token budget, shortening the context can raise
        # the probe above the default four requests.
        (None, None, 2048, None, 80, None, 4),
        (None, None, 1024, None, 80, None, 8),
        # A graph ladder wider than the per-forward token budget.
        (65536, None, 4096, None, 80, None, 16),
        (None, [1, 8, 32], 40960, None, 80, None, 32),
        (None, [1], 4096, None, 80, None, 2),
        # A narrowing decoder ladder fabricates a request per 128 rows, up to max_num_seqs.
        (None, None, 40960, 128, 80, None, 64),
        (None, None, 40960, 128, 16, None, 16),
        # A chain drafter's decode steps and a block drafter's block draft
        # fabricate min(16, max_num_seqs) requests.
        (None, None, 4096, None, 80, "MTP", 16),
        (None, None, 4096, None, 8, "EAGLE3", 8),
        (None, None, 4096, None, 80, "DFLASH", 16),
        (None, None, 4096, None, 8, "DSPARK", 8),
    ],
)
def test_the_boot_floor_reads_both_knobs(
    ceiling,
    capture_batch_sizes,
    context,
    rows_per_request,
    max_num_seqs,
    algorithm,
    expected,
) -> None:
    server_args = SimpleNamespace(
        disaggregation_mode="null",
        all2all_backend="none",
        prefill_graph_max_tokens=ceiling,
        chunked_prefill_size=8192,
        max_total_tokens=None,
        prefill_graph_capture_batch_sizes=capture_batch_sizes,
        max_num_seqs=max_num_seqs,
        speculative_algorithm=algorithm,
    )
    floor = device.probe_arena_floor(
        server_args,
        SimpleNamespace(
            context_len=context,
            hf_config=SimpleNamespace(architectures=[]),
            model_profile=None,
        ),
        8192,
        decoder_rows_per_request=rows_per_request,
    )
    assert floor == expected


@pytest.mark.parametrize(
    "chunked_prefill_size,capture_batch_sizes,expected",
    [(2048, None, 64), (32, None, 32), (2048, [1, 8], 8)],
)
def test_gdn_probe_floor_covers_its_default_inline_capacity(
    tmp_path, chunked_prefill_size, capture_batch_sizes, expected
) -> None:
    from tokenspeed.runtime.configs import Qwen3_5MoeConfig
    from tokenspeed.runtime.configs.model_config import ModelConfig
    from tokenspeed.runtime.utils.server_args import ServerArgs

    Qwen3_5MoeConfig(
        architectures=["Qwen3_5MoeForConditionalGeneration"],
    ).save_pretrained(tmp_path)
    server_args = ServerArgs(
        model=str(tmp_path),
        device="cpu",
        max_num_seqs=64,
        chunked_prefill_size=chunked_prefill_size,
        prefill_graph_max_tokens=2048,
        prefill_graph_capture_batch_sizes=capture_batch_sizes,
        disable_kvstore=True,
    )
    model_config = ModelConfig(
        str(tmp_path),
        trust_remote_code=False,
        model_override_args="{}",
        context_length=8192,
        server_args=server_args,
    )
    assert (
        device.probe_arena_floor(
            server_args,
            model_config,
            chunked_prefill_size,
            decoder_rows_per_request=None,
        )
        == expected
    )


def _callee(node: ast.Call) -> str | None:
    return getattr(node.func, "id", getattr(node.func, "attr", None))


class _ServingCapture(Exception):
    """Ends a fabricated boot where the serving capture would begin."""


def _startup_charge(monkeypatch, *, init_keeps, tune_keeps, enforce_eager, is_nvidia):
    """Boot with fakes; returns (startup bytes each rebind got, devices read, stack kept)."""
    from tokenspeed.runtime.execution import factory

    free, reads, charged, stack = [1 << 40], [], [], [0]

    class Executor:
        attn_backend = draft_attn_backend = None
        # Read by Kimi-K3.1's aggregated plan agreement, faked out below.
        prefill_graph = None

        def __init__(self):
            free[0] -= init_keeps

        def autotune(self, *, keep_loaded_tactics):
            # Only the probe boot tunes; the final pools are warmed by warm_kernels.
            assert not keep_loaded_tactics and not charged
            # Tried tactics also raise the stack limit, which reserves local memory.
            free[0] -= tune_keeps + (1 << 30)
            stack[0] += 1 << 30

        def warm_kernels(self):
            # After the rebind: its transient memory comes from the utilization
            # headroom, not the reserve the rebind was charged for.
            assert charged
            free[0] -= 1 << 20

        def capture_graphs(self, *, entries, observer, prefill_archive=None):
            raise _ServingCapture

    def build(*args, **kwargs):
        # The probe build and the rebind take memory too: neither is startup's.
        free[0] -= 192 << 20
        return built

    def rebind(executor, build, args, gpu, probe, backends, *, startup_resident_bytes):
        charged.append(startup_resident_bytes)
        free[0] -= 1 << 30
        return probe, views(probe)

    history = CacheGroupSpec(
        group_id="history",
        attn_kind="full_history",
        rows_per_page=1,
        entry_stride_tokens=1,
        shard_count=1,
        replayable=False,
    )
    contract = CacheRuntimeContract(
        prefix_granularity=1,
        num_lcm_blocks=1,
        token_capacity=1,
        group_specs=(history,),
        group_page_counts={"history": 2},
        group_packing={"history": 1},
    )

    def views(attention):
        return SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(
                arena=SimpleNamespace(runtime_contract=contract)
            ),
            draft_token_to_kv_pool=None,
            cache_geometry=SimpleNamespace(prefix_granularity=1),
            cache_groups=[],
        )

    target = SimpleNamespace(
        model=torch.nn.Module(),
        prepare_multimodal_runtime=lambda: None,
        prepare_communication_runtime=lambda _tokens: None,
        lamport_two_shot_capacities=lambda max_decode_tokens: {},
    )
    built = SimpleNamespace(
        attn_backend=None,
        draft_attn_backend=None,
        token_to_kv_pool=None,
        draft_token_to_kv_pool=None,
    )

    @contextlib.contextmanager
    def restore_stack_limit():
        found = stack[0]
        yield
        free[0] += stack[0] - found
        stack[0] = found

    driver = SimpleNamespace(
        synchronize=lambda gpu: reads.append(gpu),
        empty_cache=lambda: None,
        memory_reserved=lambda: 0,
        memory_allocated=lambda: 0,
        mem_get_info=lambda gpu: reads.append(gpu) or (free[0], 1 << 40),
        memory_snapshot=lambda: [],
    )
    monkeypatch.setattr(torch, "get_device_module", lambda _device: driver)
    monkeypatch.setattr(
        device,
        "current_platform",
        lambda: SimpleNamespace(
            restore_stack_limit=restore_stack_limit,
            is_nvidia=is_nvidia,
            is_amd=not is_nvidia,
            is_cdna4=False,
        ),
    )
    monkeypatch.setattr(factory, "create_model_runner", lambda *a: (target, None))
    monkeypatch.setattr(factory, "create_model_executor", lambda **_: Executor())
    monkeypatch.setattr(
        factory, "ModelExecutorConfig", SimpleNamespace(from_server_args=lambda **_: 0)
    )
    monkeypatch.setattr(registry, "create_attn_components", build)
    monkeypatch.setattr(device, "probe_arena_floor", lambda *_, **__: 1)
    monkeypatch.setattr(device, "pool_views", views)
    monkeypatch.setattr(device, "_rebind_under_reserve", rebind)
    # Kimi-K3.1's aggregated prefill graph plan agreement takes no memory.
    monkeypatch.setattr(
        prefill_graph, "check_rank_uniform_prefill_plan", lambda *_: None
    )
    # No Host cache: the boot builds its executor, if any, before the capture.
    monkeypatch.setattr(
        device,
        "_retraction_pool_request",
        lambda *args, **kwargs: SimpleNamespace(disabled=True),
    )
    server_args = SimpleNamespace(
        disaggregation_mode="null",
        mapping=Mapping(rank=0, world_size=1),
        enable_external_encoder=False,
        # Read by communication.prepare: no quantized prefill all-reduce here.
        allreduce_quantization="none",
        chunked_prefill_size=8192,
        attention_backend=None,
        drafter_attention_backend=None,
        disable_cudagraph_memory_reserve=False,
        enforce_eager=enforce_eager,
        enable_prefix_caching=False,
        enable_memory_saver=False,
        enable_kvstore=False,
        # Read where the Host cache executor is built: no Host tier and no
        # shared L2 pool here.
        has_host_tier=False,
        shared_l2_config=None,
        spec_context_pad=0,
        device="cuda",
    )
    with pytest.raises(_ServingCapture):
        device.build_device_side(
            server_args=server_args,
            # Kimi-K3.1-like: the aggregated role agrees on its prefill plan.
            model_config=SimpleNamespace(
                dtype=torch.bfloat16,
                context_len=4096,
                is_multimodal_active=False,
                dsa_padded_prefill_replay=True,
            ),
            draft_model_config=None,
            gpu_id=3,
            global_rank=7,
            attn_tp_rank=1,
            min_per_gpu_mem=0,
            overlap_schedule_depth=0,
            decode_input_tokens=1,
            max_batch_size=8,
            max_resident_requests=8,
            kv_transfer_builder=functools.partial(build_host_peer, outbox=None),
            peer_outbox=None,
            shared_l2_handle=None,
            host_l2_allocator=None,
        )
    return charged, set(reads), stack[0]


@pytest.mark.parametrize(
    "init_keeps, tune_keeps", [(256 << 20, 384 << 20), (256 << 20, -512 << 20)]
)
def test_the_rebind_is_charged_what_executor_init_and_tuning_kept(
    monkeypatch, init_keeps, tune_keeps
) -> None:
    charged, devices, stack = _startup_charge(
        monkeypatch,
        init_keeps=init_keeps,
        tune_keeps=tune_keeps,
        enforce_eager=False,
        is_nvidia=True,
    )
    # The signed net of both; the probe floors it.
    assert charged == [init_keeps + tune_keeps]
    assert devices == {3} and stack == 0


def test_a_boot_without_a_probe_reads_no_startup_memory(monkeypatch) -> None:
    charged, devices, stack = _startup_charge(
        monkeypatch,
        init_keeps=1 << 30,
        tune_keeps=1 << 30,
        enforce_eager=True,
        is_nvidia=True,
    )
    assert charged == [] and devices == set() and stack == 0


def test_a_probe_off_nvidia_leaves_the_startup_residue_to_the_headroom(
    monkeypatch,
) -> None:
    charged, devices, _ = _startup_charge(
        monkeypatch,
        init_keeps=1 << 30,
        tune_keeps=1 << 30,
        enforce_eager=False,
        is_nvidia=False,
    )
    assert charged == [0] and devices == set()


def test_the_boot_probes_rebuilds_and_captures_in_order() -> None:
    build = _function("execution/device.py", "build_device_side")
    steps = {
        "_cudagraph_probe_refusal",
        "build_components",
        "autotune",
        "warm_kernels",
        "_rebind_under_reserve",
        "HostCacheExecutor",
        "_capture_serving_graphs",
    }
    calls = sorted(
        (n for n in ast.walk(build) if isinstance(n, ast.Call) and _callee(n) in steps),
        key=lambda n: (n.lineno, n.col_offset),
    )
    # The Host cache executor registers the layerwise load trackers the
    # prefill graphs' capture notes their segments' waits on.
    assert [_callee(n) for n in calls] == [
        "_cudagraph_probe_refusal",
        "build_components",
        "autotune",
        "_rebind_under_reserve",
        "warm_kernels",
        "HostCacheExecutor",
        "_capture_serving_graphs",
    ]
    refusal, probe_build, _, _, _, _, _ = calls
    # The serving capture, which a forward reload repeats, then reseeds the generator.
    capture = _function("execution/device.py", "_capture_serving_graphs")
    serving, seed = sorted(
        (
            n
            for n in ast.walk(capture)
            if isinstance(n, ast.Call)
            and _callee(n) in {"capture_graphs", "set_random_seed"}
        ),
        key=lambda n: (n.lineno, n.col_offset),
    )
    assert [_callee(serving), _callee(seed)] == ["capture_graphs", "set_random_seed"]
    assert [ast.unparse(arg) for arg in refusal.args] == ["server_args"]
    # The target's model: the narrowing floor must not read the draft's.
    (narrowing,) = (
        n
        for n in ast.walk(build)
        if isinstance(n, ast.Call) and _callee(n) == "narrowing_prefill_model"
    )
    assert ast.unparse(narrowing.args[0]) == "target.model"
    rows = next(kw.value for kw in probe_build.keywords if kw.arg == "probe_batch_rows")
    assert isinstance(rows, ast.IfExp) and ast.unparse(rows.orelse) == "None"
    assert _callee(rows.body) == "probe_arena_floor"
    first = next(
        kw.value for kw in probe_build.keywords if kw.arg == "profiled_cache_bytes"
    )
    assert ast.unparse(first) == "None"
    # The serving capture takes the whole ladder.
    entries = next(kw.value for kw in serving.keywords if kw.arg == "entries")
    assert ast.unparse(entries) == "None"

    hops = [
        ("execution/device.py", "build_components", "create_attn_components"),
        (
            "layers/attention/registry.py",
            "create_attn_components",
            "cache_recipe",
        ),
        (
            "layers/attention/kv_cache/recipes/setup.py",
            "prepare_cache_setup",
            "cache_recipe",
        ),
    ]
    for module, function, callee in hops:
        keyword = _keyword(_function(module, function), callee, "probe_batch_rows")
        assert ast.unparse(keyword) == "probe_batch_rows", (module, callee)
    forwarder = _function("execution/device.py", "build_components")
    for keyword in (
        "graph_reserve_bytes",
        "prefill_graphs",
        "profiled_cache_bytes",
        "reuse_target_backend",
        "reuse_draft_backend",
    ):
        value = _keyword(forwarder, "create_attn_components", keyword)
        assert ast.unparse(value) == keyword
    factory = _function("layers/attention/registry.py", "create_attn_components")
    for side in ("target", "draft"):
        reused = _keyword(factory, f"_create_{side}_components", "backend")
        assert ast.unparse(reused) == f"reuse_{side}_backend"
    # One profile per boot: the rebuild reuses the probe build's, less the reserve.
    profiled = next(
        node
        for node in ast.walk(factory)
        if isinstance(node, ast.If)
        and "profile_available_cache_memory_bytes" in ast.unparse(node.body[0])
    )
    assert ast.unparse(profiled.test) == "profiled_cache_bytes is None"
    lines = [line.strip() for line in ast.unparse(factory).splitlines()]
    assert (
        "cache_memory = reserve_cache_budget(profiled_cache_bytes, "
        "graph_reserve_bytes, prefill_graphs=prefill_graphs)" in lines
    )


def test_a_probe_arena_cannot_also_carry_a_reserve() -> None:
    def _failure(reserve: int, rows: int | None) -> str:
        # The legal pairs fail later on the empty arguments, by design.
        with pytest.raises(Exception) as caught:  # noqa: PT011
            registry.create_attn_components(
                SimpleNamespace(),
                SimpleNamespace(),
                0,
                0,
                0,
                graph_reserve_bytes=reserve,
                post_profile_bytes=0,
                probe_batch_rows=rows,
                profiled_cache_bytes=None,
                reuse_target_backend=None,
                reuse_draft_backend=None,
            )
        return f"{type(caught.value).__name__}: {caught.value}"

    assert _failure(5 << 30, 100).startswith("ValueError: a probe arena")
    assert "cannot also reserve" not in _failure(0, 100)
    assert "cannot also reserve" not in _failure(5 << 30, None)


def test_pool_staged_verify_scratch_keeps_the_serving_concurrency(monkeypatch) -> None:
    from tokenspeed_kernel.ops.attention import kda as kda_ops

    for family in sorted(_RECIPES):
        assert _RECIPES[family]().verify_scratch_in_pool() is False, family
    monkeypatch.setattr(
        kda_ops, "kda_fused_paged_verify_uses_split_producers", lambda *a, **k: True
    )
    for algorithm in (None, "eagle"):
        recipe = _kimi_k3_recipe(
            speculative_algorithm=algorithm, speculative_num_draft_tokens=2
        )
        assert recipe.verify_scratch_in_pool() is False
        assert recipe.workspace_bytes() > 0
        recipe.server_args.disaggregation_mode = "prefill"
        assert recipe.workspace_bytes() == 0

    def arena_bytes(max_bs: int) -> int:
        recipe = _kimi_k3_recipe(
            max_bs=max_bs, speculative_algorithm="eagle", speculative_num_draft_tokens=2
        )
        recipe.cache_budget_bytes = 0
        recipe.probe_batch_rows = 2
        assert recipe.verify_scratch_in_pool() is False
        return recipe.setup().spec.memory_plan.arena_bytes

    # The pool can use probe rows; records are budgeted outside that arena.
    assert arena_bytes(8) == arena_bytes(64)


def test_each_refusal_turns_the_probe_off_and_names_itself() -> None:
    def refusal(disable=False, eager=False, memory_saver=False):
        args = SimpleNamespace(
            disable_cudagraph_memory_reserve=disable,
            enforce_eager=eager,
            enable_memory_saver=memory_saver,
        )
        return device._cudagraph_probe_refusal(args)

    assert refusal() is None
    assert "--disable-cudagraph-memory-reserve" in refusal(disable=True)
    assert "--enforce-eager" in refusal(eager=True)
    assert "tagged CUDA-graph probe pool" in refusal(memory_saver=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU allocator")
@pytest.mark.parametrize("capture_graph", [False, True], ids=["eager", "graph"])
def test_startup_releases_unused_allocator_cache(capture_graph):
    class Executor:
        def __init__(self):
            self.drafter = None
            self.live = torch.arange(32, device="cuda")
            self.graph = torch.cuda.CUDAGraph() if capture_graph else None
            self.output = None
            self.cached_before_cleanup = 0

        def capture_graphs(self, *, entries, observer, prefill_archive):
            if self.graph is not None:
                self.output = self.live + 1
                torch.cuda.synchronize()
                with torch.cuda.graph(self.graph):
                    self.output = self.live + 1
            unused = torch.empty(32 << 20, dtype=torch.uint8, device="cuda")
            del unused
            self.cached_before_cleanup = (
                torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            )

    torch.cuda.empty_cache()
    executor = Executor()
    pointer = executor.live.data_ptr()
    device._capture_serving_graphs(
        executor,
        SimpleNamespace(
            device="cuda",
            enforce_eager=not capture_graph,
            disable_prefill_graph=not capture_graph,
        ),
        prefill_archive=None,
    )
    cached_after_cleanup = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    assert cached_after_cleanup < executor.cached_before_cleanup
    assert executor.live.data_ptr() == pointer
    torch.testing.assert_close(executor.live.cpu(), torch.arange(32), rtol=0, atol=0)
    if executor.graph is not None:
        executor.live.add_(2)
        executor.graph.replay()
        torch.testing.assert_close(
            executor.output.cpu(), torch.arange(32) + 3, rtol=0, atol=0
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
