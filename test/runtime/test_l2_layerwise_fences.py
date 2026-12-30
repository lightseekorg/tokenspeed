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

"""Host-loaded cache blocks are touched only after their layer's load.

A Host L2 prefix hit copies the hit's Device blocks back layer by layer on the
load stream. An accessor that reads a loaded block, or writes the free rows of
a loaded tail block (a hit that ends inside a block loads that block whole and
the forward appends its new tokens to it), must first wait for that layer's
copy: otherwise the forward reads what the block held before, or the late copy
overwrites the rows it wrote. Each test holds the copy back on the load stream,
runs one model's accessor sequence on a real pool and checks, once the copy has
landed, the bytes the model saw or kept. The last test holds back a forward
instead and checks that the copy lands after it.
"""

import os
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

# ``test/`` (for ``ci_system``) and the repo root (for ``test.runtime.*``).
_TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TEST_DIR)
sys.path.insert(0, os.path.dirname(_TEST_DIR))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu")

_HOLD_BACK_CYCLES = 200_000_000


@pytest.fixture
def host_cache(request, io_backend):
    """A target pool (and draft view) of one cache family over one arena, with
    a Host L2 tier and the device handle that runs a plan's cache ops.

    The arena holds random bytes. Page 1 of the group a test reads or writes
    is stored to Host page 1, which the test loads back into page 2, as a
    prefix hit does. Only that group moves: the groups of one LCM block alias
    each other's pages, which a scheduler never grants at once. The ops stand
    in for ``Cache.WriteBackOp`` and ``Cache.LoadBackOp``, which have no Python
    constructor.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    ts = pytest.importorskip("tokenspeed_engine.scheduler")
    from tokenspeed.runtime.cache.l2.executor import HostCacheExecutor
    from tokenspeed.runtime.cache.l2.sizing import RetractionPoolRequest
    from tokenspeed.runtime.execution.device import DeviceHandle
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.configs.dsa import DSAConfig
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
    from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig
    from tokenspeed.runtime.layers.attention.kv_cache.factory import (
        create_cache_arena,
        create_cache_pool,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import (
        cache_recipe,
    )

    class WriteBackOp:
        # A stream-ordered store of page ``src`` of each group to ``dst``.
        def __init__(self, op_id, groups, src, dst):
            self.op_ids = [op_id]
            self.group_ids = [list(groups)]
            self.src_pages = [[src] * len(groups)]
            self.dst_pages = [[dst] * len(groups)]
            self.source_pinned = [False]

    class LoadBackOp:
        def __init__(self, op_id, groups, src, dst):
            self.op_ids = [op_id]
            self.group_ids = [list(groups)]
            self.src_pages = [[src] * len(groups)]
            self.dst_pages = [[dst] * len(groups)]

    # Model-wide settings and scheduler limits shared by the families built here.
    model_wide = dict(
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        context_len=4096,
        max_bs=2,
        max_resident_requests=2,
    )
    recipe_args = dict(
        server_args=SimpleNamespace(
            kv_offload_config=None,
            max_total_tokens=None,
            chunked_prefill_size=1024,
            disaggregation_mode="null",
            enable_prefix_caching=True,
            speculative_num_steps=0,
            speculative_num_draft_tokens=1,
        ),
        cache_budget_bytes=0,
        probe_batch_rows=None,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
    )
    family, group_id, *arena_rows = request.param
    draft_family = None
    if family == "kimi_k3":
        from test.runtime.conftest import kimi_recipe

        # The K3 drafts (DSpark, DFLASH2) are plain MLA views over the arena.
        recipe = kimi_recipe(draft_layers=1)
        draft_family = "mla"
    elif family in ("mha", "mha_mxfp8"):
        # A GQA target with a one-layer GQA draft (DFLASH, DSpark).
        mxfp8 = family == "mha_mxfp8"
        attn_config = AttnConfig(
            kv_cache_dtype=torch.float8_e4m3fn if mxfp8 else torch.bfloat16,
            kv_cache_mxfp8=mxfp8,
            kernel_page_size=128,
            components=(
                MHAConfig(
                    backend_name="mha",
                    num_attention_heads=16,
                    num_kv_heads=4,
                    head_dim=128,
                    attn_tp_size=1,
                ),
            ),
            **model_wide,
        )
        recipe = cache_recipe(
            "mha",
            model_config=SimpleNamespace(num_attention_layers=2),
            attn_config=attn_config,
            draft_model_config=SimpleNamespace(num_attention_layers=1),
            draft_attn_config=replace(attn_config, is_draft=True),
            **recipe_args,
        )
    elif family == "dsa":
        # GLM-5 / DeepSeek-V3.2: MLA latent plus an FP8 index-K plane.
        attn_config = AttnConfig(
            kv_cache_dtype=torch.bfloat16,
            kernel_page_size=64,
            components=(
                DSAConfig(
                    backend_name="dsa",
                    num_attention_heads=64,
                    num_kv_heads=64,
                    head_dim=192,
                    attn_tp_size=1,
                    kv_lora_rank=512,
                    qk_nope_head_dim=128,
                    qk_rope_head_dim=64,
                    v_head_dim=128,
                    scaling=1.0,
                    kv_cache_dim=576,
                    index_topk=1,
                    index_head_dim=128,
                    index_n_heads=1,
                    index_k_format="fp8_scaled",
                    indexer_logits_dtype=torch.float32,
                ),
            ),
            **model_wide,
        )
        recipe = cache_recipe(
            "dsa",
            model_config=SimpleNamespace(num_attention_layers=3),
            attn_config=attn_config,
            draft_model_config=None,
            draft_attn_config=None,
            **recipe_args,
        )
    elif family == "mla_per_token_head":
        # DeepSeek-V3 MLA with --kv-cache-quant-method per_token_head: FP8
        # latent, FP32 scale and BF16 RoPE planes per layer.
        attn_config = AttnConfig(
            kv_cache_dtype=torch.float8_e4m3fn,
            kernel_page_size=64,
            components=(
                MLAConfig(
                    backend_name="mla",
                    num_attention_heads=64,
                    num_kv_heads=64,
                    head_dim=192,
                    attn_tp_size=1,
                    kv_lora_rank=512,
                    qk_nope_head_dim=128,
                    qk_rope_head_dim=64,
                    v_head_dim=128,
                    scaling=1.0,
                    kv_cache_dim=576,
                ),
            ),
            **dict(model_wide, kv_cache_quant_method="per_token_head"),
        )
        recipe = cache_recipe(
            "mla",
            model_config=SimpleNamespace(num_attention_layers=2),
            attn_config=attn_config,
            draft_model_config=None,
            draft_attn_config=None,
            **recipe_args,
        )
    elif family == "glm53_flash":
        from test.runtime.test_glm53_flash_cache_spec import _recipe

        recipe = _recipe(tp_size=8, mla_cache_dtype=torch.bfloat16, draft_layers=1)
    elif family == "inkling":
        from tokenspeed.runtime.configs.inkling_config import InklingModelConfig

        text_config = InklingModelConfig(num_hidden_layers=2, use_sconv=True)
        attn_config = AttnConfig(
            kv_cache_dtype=torch.bfloat16,
            kernel_page_size=128,
            components=(
                MHAConfig(
                    backend_name="mha",
                    num_attention_heads=text_config.num_attention_heads,
                    num_kv_heads=text_config.num_key_value_heads,
                    head_dim=text_config.head_dim,
                    attn_tp_size=1,
                    cache_layer_types=tuple(text_config.cache_layer_types),
                ),
            ),
            **model_wide,
        )
        recipe = cache_recipe(
            "inkling",
            model_config=SimpleNamespace(num_attention_layers=2, hf_config=text_config),
            attn_config=attn_config,
            draft_model_config=None,
            draft_attn_config=None,
            **recipe_args,
        )
    # A probe-sized arena: a few blocks per group, pages 1-3 below.
    recipe.cache_budget_bytes = 0
    recipe.probe_batch_rows = arena_rows[0] if arena_rows else 4
    setup = recipe.setup()
    arena = create_cache_arena(setup.spec, device="cuda", enable_memory_saver=False)
    num_target_layers = setup.num_target_layers
    pool = create_cache_pool(
        setup.spec.layer_view(first_layer=0, num_layers=num_target_layers),
        recipe.attn_config,
        arena,
        num_layers=num_target_layers,
        rank=0,
    )
    draft_pool = None
    if setup.num_draft_layers:
        draft_pool = create_cache_pool(
            setup.spec.layer_view(
                first_layer=num_target_layers,
                num_layers=setup.num_draft_layers,
                family=draft_family,
            ),
            recipe.draft_attn_config,
            arena,
            num_layers=setup.num_draft_layers,
            rank=0,
            field_layer_offset=num_target_layers,
        )
    executor = HostCacheExecutor(
        pool,
        host_register_chunk_bytes=0,
        host_register_serialize=False,
        host_l2_allocator=None,
        release_host_cache_on_sleep=False,
        release_snapshot_on_sleep=False,
        draft_pool=draft_pool,
        l2_tier=True,
        host_ratio=1.0,
        host_size_gb=0,
        snapshot_pool=RetractionPoolRequest(
            host_gb=0.0,
            ratio=0.0,
            max_retracted_requests=0,
            tail_lcm_blocks_per_request=0,
        ),
        slot_state_exporters=None,
        io_backend=io_backend,
        huffman_config=None,
        attn_tp_rank=0,
        kvp_rank=0,
        nprocs_per_node=1,
        world_cpu_group=None,
        block_alignment=1,
    )
    # A model executor without a model: the fields the handle reads.
    model_executor = ModelExecutor.__new__(ModelExecutor)
    model_executor.device = "cuda"
    model_executor.device_module = torch.cuda
    model_executor.default_stream = torch.cuda.default_stream()
    model_executor.execution_stream = torch.cuda.Stream()
    model_executor.token_to_kv_pool = pool
    model_executor.draft_token_to_kv_pool = draft_pool
    model_executor._cache_runtime_contract = arena.runtime_contract
    model_executor._cache_kvp_rank = 0
    model_executor.drafter = None
    handle = DeviceHandle(
        model_executor,
        host_cache_executor=executor,
        fence_l2_transfers_before_forward=False,
    )
    handle.bind_device_thread()
    group = [layout.group_id for layout in executor.layout.groups].index(group_id)
    try:
        with (
            patch.object(ts.Cache, "WriteBackOp", WriteBackOp),
            patch.object(ts.Cache, "LoadBackOp", LoadBackOp),
        ):
            # Warm-up: table setup or a wait-kernel compile below would sync the device.
            handle.execute(
                ts.ExecutionPlan(),
                None,
                cache_ops=[LoadBackOp(1, [group], 1, 3)],
            )
            for view in (pool, draft_pool):
                if view is not None:
                    for layer_id in range(view.layer_num):
                        view.layerwise_load_tracker.wait_for_layer(layer_id)
            torch.manual_seed(37)
            arena.buffer.random_(0, 256)
            # The store follows the execution stream, not the arena-filling stream.
            torch.cuda.synchronize()
            # Its plan also points the layerwise waits at no load again.
            handle.execute(
                ts.ExecutionPlan(),
                None,
                cache_ops=[WriteBackOp(2, [group], 1, 1)],
            )
            torch.cuda.synchronize()
            acks = sorted(int(ack.op_id) for ack in handle.poll_cache_results())
            assert acks == [1, 2]
            yield SimpleNamespace(
                ts=ts,
                recipe=recipe,
                arena=arena,
                pool=pool,
                draft_pool=draft_pool,
                executor=executor,
                model_executor=model_executor,
                handle=handle,
                execution_stream=model_executor.execution_stream,
                group=group,
                LoadBackOp=LoadBackOp,
                WriteBackOp=WriteBackOp,
            )
    finally:
        handle.shutdown_cache()


@pytest.mark.parametrize("io_backend", ["kernel", "direct"])
@pytest.mark.parametrize(
    "host_cache", [("kimi_k3", "full_attention")], ids=["kimi_k3"], indirect=True
)
def test_a_draft_context_write_lands_after_its_tail_page_load(host_cache):
    """K3 DSpark / DFLASH2 inject the target's context into the MLA draft's
    latent cache (``set_mla_kv_buffer``) before the draft forward's first
    layerwise wait. On a Host tail hit the round's rows land in the loaded
    tail block, whose draft copy lands after every target layer's."""
    from tokenspeed.runtime.layers.paged_attention import PagedAttention

    cache = host_cache
    draft = cache.draft_pool
    page_size = cache.arena.prefix_granularity
    page, hit = 2, page_size // 2
    latent = draft.kv_buffer[0]
    slots = torch.arange(page * page_size + hit, (page + 1) * page_size, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(5)
    nope, rope = (
        torch.randn(
            page_size - hit,
            1,
            width,
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        )
        for width in (draft.kv_lora_rank, draft.qk_rope_head_dim)
    )
    layer = PagedAttention(
        1,
        draft.kv_lora_rank + draft.qk_rope_head_dim,
        1.0,
        1,
        0,
        rotary_emb=None,
        qk_norm=None,
    )
    # The rows the write leaves, from the same write into page 3.
    draft.set_mla_kv_buffer(layer, slots + page_size, nope, rope, write_mask=None)
    torch.cuda.synchronize()
    expected = latent[slots + page_size].view(torch.uint8)
    host_rows = latent[page_size : page_size + hit].view(torch.uint8).clone()

    with torch.cuda.stream(cache.executor.load_stream):
        torch.cuda._sleep(_HOLD_BACK_CYCLES)
    cache.handle.execute(
        cache.ts.ExecutionPlan(),
        None,
        cache_ops=[cache.LoadBackOp(3, [cache.group], 1, page)],
    )
    draft.set_mla_kv_buffer(layer, slots, nope, rope, write_mask=None)
    draft.get_key_buffer(0)
    assert not cache.executor.load_stream.query()
    torch.cuda.synchronize()
    assert [int(ack.op_id) for ack in cache.handle.poll_cache_results()] == [3]
    start = page * page_size
    assert torch.equal(latent[start : start + hit].view(torch.uint8), host_rows)
    assert torch.equal(latent[slots].view(torch.uint8), expected)


@pytest.mark.parametrize("io_backend", ["kernel", "direct"])
@pytest.mark.parametrize(
    "host_cache",
    [("mla_per_token_head", "full_attention")],
    ids=["mla_per_token_head"],
    indirect=True,
)
def test_a_per_token_head_history_read_sees_its_load(host_cache):
    """The MLA chunked prefix replay reads a Host hit's history through
    ``get_mla_kv_buffer`` (``read_prefix_history``). With per-token-head
    planes the read waits for the layer's load as the pool's other accessors
    do; otherwise it sees what the pages held before."""
    from tokenspeed.runtime.layers.paged_attention import PagedAttention

    cache = host_cache
    pool = cache.pool
    page_size = cache.arena.prefix_granularity
    page = 2
    slots = torch.arange(page * page_size, (page + 1) * page_size, device="cuda")
    layer = PagedAttention(
        1, pool.kv_cache_dim, 1.0, 1, 0, rotary_emb=None, qk_norm=None
    )
    host_rows = [
        rows.view(torch.uint8)
        for rows in pool.get_mla_kv_buffer(layer, slots - page_size, torch.bfloat16)
    ]
    # Load destinations are never zeroed: give the page other bytes.
    cache.arena.zero_blocks({"full_attention": np.asarray([page])})

    with torch.cuda.stream(cache.executor.load_stream):
        torch.cuda._sleep(_HOLD_BACK_CYCLES)
    cache.handle.execute(
        cache.ts.ExecutionPlan(),
        None,
        cache_ops=[cache.LoadBackOp(3, [cache.group], 1, page)],
    )
    seen = pool.get_mla_kv_buffer(layer, slots, torch.bfloat16)
    assert not cache.executor.load_stream.query()
    torch.cuda.synchronize()
    assert [int(ack.op_id) for ack in cache.handle.poll_cache_results()] == [3]
    for rows, host in zip(seen, host_rows, strict=True):
        assert torch.equal(rows.view(torch.uint8), host)


@pytest.mark.parametrize("io_backend", ["kernel", "direct"])
@pytest.mark.parametrize(
    "host_cache",
    [("mha", "full_attention"), ("mha_mxfp8", "full_attention")],
    ids=["mha", "mha_mxfp8"],
    indirect=True,
)
def test_a_gqa_draft_context_write_lands_after_its_tail_page_load(host_cache):
    """DFLASH / DSpark GQA drafts inject the target's context into the draft's
    K/V cache (``set_kv_buffer``) before the draft forward's first layerwise
    wait. On a Host tail hit the round's rows land in the loaded tail block,
    whose draft copy lands after every target layer's."""
    from tokenspeed.runtime.layers.paged_attention import PagedAttention

    cache = host_cache
    draft = cache.draft_pool
    page_size = cache.arena.prefix_granularity
    page, hit = 2, page_size // 2
    slots = torch.arange(page * page_size + hit, (page + 1) * page_size, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(11)
    k, v = (
        torch.randn(
            page_size - hit,
            draft.head_num,
            draft.head_dim,
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        )
        for _ in range(2)
    )
    layer = PagedAttention(
        draft.head_num,
        draft.head_dim,
        1.0,
        draft.head_num,
        0,
        rotary_emb=None,
        qk_norm=None,
    )
    k_rows, v_rows = draft.get_kv_buffer(0)
    # The rows the write leaves, from the same write into page 3.
    draft.set_kv_buffer(layer, slots + page_size, k, v)
    torch.cuda.synchronize()
    expected = [rows[slots + page_size].view(torch.uint8) for rows in (k_rows, v_rows)]
    host_rows = [
        rows[page_size : page_size + hit].view(torch.uint8).clone()
        for rows in (k_rows, v_rows)
    ]

    with torch.cuda.stream(cache.executor.load_stream):
        torch.cuda._sleep(_HOLD_BACK_CYCLES)
    cache.handle.execute(
        cache.ts.ExecutionPlan(),
        None,
        cache_ops=[cache.LoadBackOp(3, [cache.group], 1, page)],
    )
    draft.set_kv_buffer(layer, slots, k, v)
    draft.get_key_buffer(0)
    assert not cache.executor.load_stream.query()
    torch.cuda.synchronize()
    assert [int(ack.op_id) for ack in cache.handle.poll_cache_results()] == [3]
    start = page * page_size
    for rows, host, written in zip((k_rows, v_rows), host_rows, expected):
        assert torch.equal(rows[start : start + hit].view(torch.uint8), host)
        assert torch.equal(rows[slots].view(torch.uint8), written)


@pytest.mark.parametrize("io_backend", ["kernel", "direct"])
@pytest.mark.parametrize(
    "host_cache", [("dsa", "full_attention")], ids=["dsa"], indirect=True
)
def test_an_index_k_write_lands_after_its_tail_page_load(host_cache):
    """GLM-5 / DeepSeek-V3.2 write the round's index keys
    (``set_index_k_buffer``) before the layer's first layerwise wait, the
    top-k's ``get_index_k_buffer``. On a Host tail hit they land in the loaded
    tail block."""
    cache = host_cache
    pool = cache.pool
    page_size = cache.arena.prefix_granularity
    page, hit, layer = 2, page_size // 2, 0
    slots = torch.arange(page * page_size + hit, (page + 1) * page_size, device="cuda")
    keys = torch.randn(
        page_size - hit, pool.index_head_dim, dtype=torch.bfloat16, device="cuda"
    )
    # The rows the write leaves, from the same write into page 3.
    pool.set_index_k_buffer(layer, slots + page_size, keys, write_mask=None)
    torch.cuda.synchronize()
    expected = pool.gather_index_k_rows(
        layer, slots + page_size, index_k_format="fp8_scaled"
    )
    hit_slots = torch.arange(hit, device="cuda")
    host_rows = pool.gather_index_k_rows(
        layer, page_size + hit_slots, index_k_format="fp8_scaled"
    )

    with torch.cuda.stream(cache.executor.load_stream):
        torch.cuda._sleep(_HOLD_BACK_CYCLES)
    cache.handle.execute(
        cache.ts.ExecutionPlan(),
        None,
        cache_ops=[cache.LoadBackOp(3, [cache.group], 1, page)],
    )
    pool.set_index_k_buffer(layer, slots, keys, write_mask=None)
    pool.get_index_k_buffer(layer)
    assert not cache.executor.load_stream.query()
    torch.cuda.synchronize()
    assert [int(ack.op_id) for ack in cache.handle.poll_cache_results()] == [3]
    assert torch.equal(
        pool.gather_index_k_rows(
            layer, page * page_size + hit_slots, index_k_format="fp8_scaled"
        ),
        host_rows,
    )
    assert torch.equal(
        pool.gather_index_k_rows(layer, slots, index_k_format="fp8_scaled"), expected
    )


@pytest.mark.parametrize("io_backend", ["kernel", "direct"])
@pytest.mark.parametrize("model", ["target", "draft"])
@pytest.mark.parametrize(
    "host_cache",
    [("glm53_flash", "full_attention")],
    ids=["glm53_flash"],
    indirect=True,
)
def test_the_kpool_top_k_reads_index_pages_after_their_load(host_cache, model):
    """GLM-5.3-Flash's KPool prefill top-k reads every prefix index page
    through ``get_kpool_buffers`` before the layer's first layerwise wait (the
    latent prologue). Any Host hit loads those pages; the read sees what the
    page held before unless it waits."""
    from test.runtime.conftest import mla_layer_id

    cache = host_cache
    view = cache.pool if model == "target" else cache.draft_pool
    layer = mla_layer_id(view)
    page_size = cache.arena.prefix_granularity
    page = 2
    slots = torch.arange(page * page_size, (page + 1) * page_size, device="cuda")
    host_index = view.get_kpool_buffers(layer)[0][1].clone()
    # Load destinations are never zeroed: give the page other bytes.
    cache.arena.zero_blocks({"full_attention": np.asarray([page])})

    with torch.cuda.stream(cache.executor.load_stream):
        torch.cuda._sleep(_HOLD_BACK_CYCLES)
    cache.handle.execute(
        cache.ts.ExecutionPlan(),
        None,
        cache_ops=[cache.LoadBackOp(3, [cache.group], 1, page)],
    )
    seen = view.get_kpool_buffers(layer)[0][page].clone()
    view.kv_write_target(layer, slots, None)
    assert not cache.executor.load_stream.query()
    torch.cuda.synchronize()
    assert [int(ack.op_id) for ack in cache.handle.poll_cache_results()] == [3]
    assert torch.equal(seen, host_index)


@pytest.mark.parametrize("io_backend", ["kernel", "direct"])
@pytest.mark.parametrize(
    "host_cache",
    [("glm53_flash", "full_attention")],
    ids=["glm53_flash"],
    indirect=True,
)
def test_a_kpool_write_lands_after_its_tail_page_load(host_cache):
    """GLM-5.3-Flash writes the chunk's completed pools into the index pages
    (``kpool_prefill_write`` through ``get_kpool_buffers``) before the layer's
    first layerwise wait. On a Host tail hit they land in the loaded tail
    block."""
    from test.runtime.conftest import mla_layer_id

    from tokenspeed_kernel.ops.attention.kpool import kpool_prefill_write

    from tokenspeed.runtime.layers.attention.configs.dsa import DSAConfig

    cache = host_cache
    pool = cache.pool
    layer = mla_layer_id(pool)
    page_size = cache.arena.prefix_granularity
    page = 2
    index = pool.get_kpool_buffers(layer)[0]
    values, scales = pool.index_k_block_views(index)
    rows_per_page = index.shape[1]
    hit = rows_per_page // 2
    write_slots = torch.arange(
        page * rows_per_page + hit, (page + 1) * rows_per_page, device="cuda"
    )
    kpool = cache.recipe.attn_config.component(DSAConfig).index_kpool
    generator = torch.Generator(device="cuda").manual_seed(7)
    keys, gates = (
        torch.randn(
            rows_per_page - hit,
            kpool,
            pool.index_head_dim,
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        )
        for _ in range(2)
    )
    ape = torch.randn(kpool, pool.index_head_dim, device="cuda", generator=generator)
    # The rows the write leaves, from the same write into page 3.
    kpool_prefill_write(keys, gates, write_slots + rows_per_page, values, scales, ape)
    torch.cuda.synchronize()
    expected = (
        values[page + 1, hit:].view(torch.uint8).clone(),
        scales[page + 1, hit:].view(torch.int32).clone(),
    )
    host_rows = (
        values[1, :hit].view(torch.uint8).clone(),
        scales[1, :hit].view(torch.int32).clone(),
    )

    with torch.cuda.stream(cache.executor.load_stream):
        torch.cuda._sleep(_HOLD_BACK_CYCLES)
    cache.handle.execute(
        cache.ts.ExecutionPlan(),
        None,
        cache_ops=[cache.LoadBackOp(3, [cache.group], 1, page)],
    )
    index = pool.get_kpool_buffers(layer)[0]
    kpool_prefill_write(keys, gates, write_slots, *pool.index_k_block_views(index), ape)
    pool.kv_write_target(
        layer,
        torch.arange(page * page_size, (page + 1) * page_size, device="cuda"),
        None,
    )
    assert not cache.executor.load_stream.query()
    torch.cuda.synchronize()
    assert [int(ack.op_id) for ack in cache.handle.poll_cache_results()] == [3]
    assert torch.equal(values[page, :hit].view(torch.uint8), host_rows[0])
    assert torch.equal(scales[page, :hit].view(torch.int32), host_rows[1])
    assert torch.equal(values[page, hit:].view(torch.uint8), expected[0])
    assert torch.equal(scales[page, hit:].view(torch.int32), expected[1])


@pytest.mark.parametrize("io_backend", ["kernel", "direct"])
@pytest.mark.parametrize(
    "host_cache", [("inkling", "kvconv")], ids=["inkling"], indirect=True
)
def test_the_kv_short_conv_reads_its_checkpoint_after_the_load(host_cache):
    """Inkling's K/V short conv reads the chunk's input checkpoint
    (``kvconv_checkpoint_buffers``) before the attention prologue, the layer's
    first layerwise wait. A Host hit loads that checkpoint; the read sees what
    the slot held before unless it waits."""
    cache = host_cache
    pool = cache.pool
    page_size = cache.arena.prefix_granularity
    page, layer = 2, 0
    slots = torch.arange(page * page_size, (page + 1) * page_size, device="cuda")
    host_rows = [
        buffer[1].clone().view(torch.uint8)
        for buffer in pool.kvconv_checkpoint_buffers(layer)
    ]
    # Load destinations are never zeroed: give the slot other bytes.
    cache.arena.zero_blocks({"kvconv": np.asarray([page])})

    with torch.cuda.stream(cache.executor.load_stream):
        torch.cuda._sleep(_HOLD_BACK_CYCLES)
    cache.handle.execute(
        cache.ts.ExecutionPlan(),
        None,
        cache_ops=[cache.LoadBackOp(3, [cache.group], 1, page)],
    )
    seen = [buffer[page].clone() for buffer in pool.kvconv_checkpoint_buffers(layer)]
    pool.kv_write_target(layer, slots, None)
    assert not cache.executor.load_stream.query()
    torch.cuda.synchronize()
    assert [int(ack.op_id) for ack in cache.handle.poll_cache_results()] == [3]
    for rows, host in zip(seen, host_rows):
        assert torch.equal(rows.view(torch.uint8), host)


@pytest.mark.parametrize("io_backend", ["direct"])
@pytest.mark.parametrize(
    "host_cache", [("inkling", "kvconv")], ids=["inkling"], indirect=True
)
def test_a_later_layer_reads_its_checkpoint_after_its_own_load(host_cache):
    """The read waits for the layer it reads, not for an earlier one. In a
    load whose earlier layers land at once and whose copy of the last layer's
    checkpoint is held back, a read of that checkpoint sees what the copy
    brings."""
    from tokenspeed.runtime.cache.l2.layerwise_load import LayerwiseLoadTracker

    cache = host_cache
    pool = cache.pool
    page, layer = 2, pool.layer_num - 1
    assert layer > 0
    tracker = LayerwiseLoadTracker(pool.layer_num)
    pool.register_layerwise_load_tracker(tracker)
    buffers = pool.kvconv_checkpoint_buffers(layer)
    host_rows = [buffer[1].clone().view(torch.uint8) for buffer in buffers]
    # Load destinations are never zeroed: give the slot other bytes.
    cache.arena.zero_blocks({"kvconv": np.asarray([page])})

    # The load, on a stream of its own: the layer events record in layer
    # order, as the load stream records them, and only the last layer's copy
    # is held back, so a wait for an earlier layer returns before it lands.
    load = tracker.begin_load()
    events = tracker.event_sets[load]
    load_stream = torch.cuda.Stream()
    load_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(load_stream):
        for earlier in range(layer):
            events.layer_done_events[earlier].record()
        torch.cuda._sleep(_HOLD_BACK_CYCLES)
        for buffer in buffers:
            buffer[page].copy_(buffer[1])
        events.layer_done_events[layer].record()
    tracker.set_consumers(load)
    seen = [buffer[page].clone() for buffer in pool.kvconv_checkpoint_buffers(layer)]
    assert not load_stream.query()
    torch.cuda.synchronize()
    for rows, host in zip(seen, host_rows):
        assert torch.equal(rows.view(torch.uint8), host)


@pytest.mark.parametrize("io_backend", ["kernel", "direct"])
@pytest.mark.parametrize(
    "host_cache", [("mha", "full_attention")], ids=["mha"], indirect=True
)
def test_a_load_lands_after_the_forwards_in_flight(host_cache):
    """The reverse order: a load can target a block that a forward in flight
    still writes, since an abort frees its request's blocks at once and the
    next plan may grant one to a Host hit. A plan that zeroes and copies no
    page (a pure-attention hit whose new tokens fit its tail block) has
    nothing else that waits for that forward, so the load must."""
    cache = host_cache
    page_size = cache.arena.prefix_granularity
    page = 2
    k_rows, _ = cache.pool.get_kv_buffer(0)
    host_rows = k_rows[page_size : 2 * page_size].view(torch.uint8).clone()
    # The aborted request's forward, still writing one row of the block.
    with torch.cuda.stream(cache.execution_stream):
        torch.cuda._sleep(_HOLD_BACK_CYCLES)
        k_rows[page * page_size].view(torch.uint8).fill_(0x5A)
    cache.handle.execute(
        cache.ts.ExecutionPlan(),
        None,
        cache_ops=[cache.LoadBackOp(3, [cache.group], 1, page)],
    )
    assert not cache.execution_stream.query()
    torch.cuda.synchronize()
    assert [int(ack.op_id) for ack in cache.handle.poll_cache_results()] == [3]
    loaded = k_rows[page * page_size : (page + 1) * page_size].view(torch.uint8)
    assert torch.equal(loaded, host_rows)


@pytest.mark.parametrize("fence", [True, "decode"])
@pytest.mark.parametrize("io_backend", ["kernel", "direct"])
@pytest.mark.parametrize(
    "host_cache", [("mha", "full_attention")], ids=["mha"], indirect=True
)
def test_cooperative_forward_fences_kernel_l2_load_and_leaves_direct_dma_overlapped(
    host_cache, io_backend, fence
):
    """DeviceHandle fences kernel-IO loads before cooperative forwards. Under
    ``"decode"`` a prefill round does not wait for its load, and the decode
    round after it does."""
    from tokenspeed.runtime.execution.device import DeviceHandle
    from tokenspeed.runtime.execution.types import PlannedForward

    cache = host_cache
    page_size = cache.arena.prefix_granularity
    page = 2
    k_rows, _ = cache.pool.get_kv_buffer(0)
    host_rows = k_rows[page_size : 2 * page_size].view(torch.uint8).clone()
    cache.arena.zero_blocks({"full_attention": np.asarray([page])})
    seen = torch.full_like(host_rows, 0xFF)
    torch.cuda.synchronize()

    def _run_forward(*_args, **_kwargs):
        cache.execution_stream.wait_stream(cache.model_executor.default_stream)
        with torch.cuda.stream(cache.execution_stream):
            seen.copy_(
                k_rows[page * page_size : (page + 1) * page_size].view(torch.uint8)
            )
        return None

    cache.model_executor.execute_forward_op = _run_forward
    fenced_handle = DeviceHandle(
        cache.model_executor,
        host_cache_executor=cache.executor,
        fence_l2_transfers_before_forward=fence,
    )
    fenced_handle.bind_device_thread()
    planned = PlannedForward(
        forward_op=SimpleNamespace(num_extends=lambda: 1),
        admission_ids=(),
        sampling_params_list=[],
        dp_metadata=None,
        grammar_inputs=None,
        multimodal_context=None,
        ngram_inputs=None,
        request_history_seeds=None,
        input_logprob_plan=None,
        sampled_top_k=0,
        stop_criteria=(),
    )

    with torch.cuda.stream(cache.executor.load_stream):
        torch.cuda._sleep(_HOLD_BACK_CYCLES)
    fenced_handle.execute(
        cache.ts.ExecutionPlan(),
        planned,
        cache_ops=[cache.LoadBackOp(3, [cache.group], 1, page)],
    )
    if fence == "decode":
        cache.execution_stream.synchronize()
        assert not cache.executor.load_stream.query()
        assert torch.all(seen == 0)
        decode = replace(planned, forward_op=SimpleNamespace(num_extends=lambda: 0))
        fenced_handle.execute(cache.ts.ExecutionPlan(), decode, cache_ops=[])
    cache.execution_stream.synchronize()
    if io_backend == "kernel":
        assert torch.equal(seen, host_rows)
    else:
        assert not cache.executor.load_stream.query()
        assert torch.all(seen == 0)
    torch.cuda.synchronize()
    assert [int(ack.op_id) for ack in fenced_handle.poll_cache_results()] == [3]
    loaded = k_rows[page * page_size : (page + 1) * page_size].view(torch.uint8)
    assert torch.equal(loaded, host_rows)


@pytest.mark.parametrize("io_backend", ["kernel", "direct"])
@pytest.mark.parametrize(
    "host_cache",
    [("mha", "full_attention", 1600), ("dsa", "full_attention", 1600)],
    indirect=True,
)
@pytest.mark.parametrize("pd_prefill", [False, True], ids=["plain", "pd-prefill"])
def test_duplex_preserves_the_evicted_page_and_loads_its_replacement(
    host_cache, pd_prefill
):
    """Read the replacement layer by layer, then reload the saved page elsewhere."""
    supports_duplex = pytest.importorskip(
        "tokenspeed_kernel.ops.kvcache.duplex"
    ).supports_duplex

    from tokenspeed.runtime.execution.device import DeviceHandle
    from tokenspeed.runtime.execution.types import PlannedForward

    cache = host_cache
    if not supports_duplex(cache.arena.buffer.device):
        pytest.skip("requires CUDA batch copy")

    class PrefillPeer:
        mode = "prefill"

    handle = cache.handle
    if pd_prefill:
        handle = DeviceHandle(
            cache.model_executor,
            kv_transfer=PrefillPeer(),
            host_cache_executor=cache.executor,
            fence_l2_transfers_before_forward="decode",
        )
        handle.bind_device_thread()

    class Extend:
        def num_extends(self):
            return 1

    planned = PlannedForward(
        forward_op=Extend(),
        admission_ids=(),
        sampling_params_list=[],
        dp_metadata=None,
        grammar_inputs=None,
        multimodal_context=None,
        ngram_inputs=None,
        request_history_seeds=None,
        input_logprob_plan=None,
        sampled_top_k=0,
        stop_criteria=(),
    )
    geometry = cache.executor._transfer_geometry

    def page(layer, block):
        offset, count = geometry.layer_slices[layer]
        for group, buf, zero, stride, _, _, _, size in geometry.host_rows[
            offset : offset + count
        ].tolist():
            if group == cache.group:
                start = zero + block * stride
                yield cache.executor.layout.buffers[buf].view(torch.uint8).view(-1)[
                    start : start + size
                ]

    n = 720
    old = []
    incoming = []
    seen = []
    for i in range(len(geometry.layer_slices)):
        incoming.extend(v.clone() for v in page(i, 1))
        for block in (2, n + 1, n + 2):
            old.extend(v.clone() for v in page(i, block))
    torch.cuda.synchronize()

    def run(*args, capture_next_input_ids, **kwargs):
        with torch.cuda.stream(cache.execution_stream):
            layer = 0
            for tracker, count in cache.executor._load_trackers:
                for i in range(count):
                    tracker.wait_for_layer(i)
                    seen.extend(v.clone() for v in page(layer, 2))
                    layer += 1
        return capture_next_input_ids

    cache.model_executor.execute_forward_op = run
    store = cache.WriteBackOp(10, [cache.group], 2, 2)
    load = cache.LoadBackOp(11, [cache.group], 1, 2)
    # Distinct Host halves. The last write has no matching load and must
    # complete before the forward, without generating a second ACK.
    store.src_pages = [list(range(2, n + 3))]
    store.dst_pages = [list(range(n + 1, 2 * n + 2))]
    store.group_ids = [[cache.group] * (n + 1)]
    load.dst_pages = [list(range(2, n + 2))]
    load.src_pages = [list(range(1, n + 1))]
    load.group_ids = [[cache.group] * n]
    captured = handle.execute(
        cache.ts.ExecutionPlan(), planned, cache_ops=[store, load]
    )
    assert captured is pd_prefill
    torch.cuda.synchronize()
    assert cache.executor._duplex_worker is not None
    assert sorted(a.op_id for a in handle.poll_cache_results()) == [10, 11]
    assert seen and all(torch.equal(a, b) for a, b in zip(seen, incoming, strict=True))
    check = cache.LoadBackOp(12, [cache.group] * 3, n + 1, 3)
    check.src_pages = [[n + 1, 2 * n, 2 * n + 1]]
    check.dst_pages = [[3, 4, 5]]
    handle.execute(cache.ts.ExecutionPlan(), None, cache_ops=[check])
    torch.cuda.synchronize()
    saved = [
        v
        for i in range(len(geometry.layer_slices))
        for block in (3, 4, 5)
        for v in page(i, block)
    ]
    assert all(torch.equal(a, b) for a, b in zip(saved, old, strict=True))
    assert [a.op_id for a in handle.poll_cache_results()] == [12]


@pytest.mark.parametrize("io_backend", ["direct"])
@pytest.mark.parametrize("host_cache", [("mha", "full_attention", 96)], indirect=True)
@pytest.mark.parametrize("fail_drain", [False, True])
def test_duplex_guards_and_failed_submission(host_cache, fail_drain):
    """An error after a partial submission must wake consumers and never ACK."""
    duplex = pytest.importorskip("tokenspeed_kernel.ops.kvcache.duplex")
    cache = host_cache
    executor = cache.executor
    if not duplex.supports_duplex(cache.arena.buffer.device):
        pytest.skip("requires CUDA batch copy")
    store = cache.WriteBackOp(10, [cache.group], 1, 1)
    load = cache.LoadBackOp(11, [cache.group], 1, 1)
    store.src_pages = [list(range(1, 34))]
    store.dst_pages = [list(range(34, 67))]
    store.group_ids = [[cache.group] * 33]
    load.src_pages = load.dst_pages = [list(range(1, 33))]
    load.group_ids = [[cache.group] * 32]
    ops = [store, load]
    store.source_pinned = []
    with pytest.raises(ValueError, match="ragged"):
        executor.plan_duplex(ops)
    store.source_pinned = [True]
    assert executor.plan_duplex(ops) is None
    store.source_pinned = [False]
    plan = executor.plan_duplex(ops)
    assert plan is not None
    stream = cache.model_executor.default_stream
    # Fault injection at the CUDA submission boundary, after the first copy.
    original = duplex.copy_batch

    def fail_load(dst, src, sizes, target):
        if target is executor.load_stream:
            raise RuntimeError("injected H2D failure")
        original(dst, src, sizes, target)

    executor.fence_unpaired(
        plan, prerequisite_stream=cache.execution_stream, fence_stream=stream
    )
    drained = []

    def drain(name, synchronize):
        def run():
            synchronize()
            drained.append(name)
            if fail_drain:
                raise RuntimeError(f"injected {name} drain failure")

        return run

    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        with (
            patch.object(duplex, "copy_batch", fail_load),
            patch.object(
                executor.write_stream,
                "synchronize",
                drain("write", executor.write_stream.synchronize),
            ),
            patch.object(
                executor.load_stream,
                "synchronize",
                drain("load", executor.load_stream.synchronize),
            ),
            pytest.raises(RuntimeError, match="injected H2D failure") as failure,
        ):
            with executor.duplex_load(plan, prerequisite_stream=stream):
                cache.pool.layerwise_load_tracker.wait_for_all_layers()
        assert drained == ["write", "load"]
        for tracker, _ in executor._load_trackers:
            events = tracker.event_sets[tracker.current_load_index]
            assert not events.submissions
            assert all(
                event is events.last_layer_done_event
                for event in events.layer_done_events
            )
        if fail_drain:
            for name in drained:
                assert any(
                    f"injected {name} drain failure" in note
                    for note in failure.value.__notes__
                )
        assert torch.cuda.get_sync_debug_mode() == 2
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    torch.cuda.synchronize()
    assert cache.handle.poll_cache_results() == []
    with pytest.raises(RuntimeError, match="failed retirement"):
        with executor.duplex_load(plan, prerequisite_stream=stream):
            pytest.fail("reused a partially overwritten cache")


@pytest.mark.parametrize(
    "io_backend,mapped",
    [("kernel", True), ("direct", False), ("unmapped", False)],
    indirect=["io_backend"],
)
@pytest.mark.parametrize(
    "host_cache", [("mla_per_token_head", "full_attention", 3600)], indirect=True
)
class TestFragmentedDuplexPlanning:
    @pytest.fixture
    def io_backend(self, request, monkeypatch):
        if request.param == "unmapped":
            from tokenspeed_kernel.ops.kvcache import host_transfer

            def unavailable(*args, **kwargs):
                raise host_transfer._MappedHostUnavailable("mapping disabled for test")

            monkeypatch.setattr(
                host_transfer.HostTransferWorkspace, "bind_addresses", unavailable
            )
            return "kernel"
        return request.param

    @pytest.mark.filterwarnings(
        "ignore:Mapped Host access is unavailable:RuntimeWarning"
    )
    def test_resolved_transport(self, host_cache, mapped):
        duplex = pytest.importorskip("tokenspeed_kernel.ops.kvcache.duplex")
        cache = host_cache
        if not duplex.supports_duplex(cache.arena.buffer.device):
            pytest.skip("requires CUDA batch copy")
        if mapped and not cache.executor._l2_uses_kernel_transfers:
            pytest.skip("requires mapped Host access")
        block = cache.executor.host_storage.host_cache_block_bytes[cache.group]
        # Exercise the size gate first, then the density gate above 96 MiB.
        for size in (8 << 20, 96 << 20):
            n = (size + block - 1) // block
            assert 2 * n < 3600
            store = cache.WriteBackOp(10, [cache.group], 1, n + 1)
            load = cache.LoadBackOp(11, [cache.group], 1, 1)
            store.src_pages = [list(range(1, n + 1))]
            store.dst_pages = [list(range(n + 1, 2 * n + 1))]
            load.src_pages = load.dst_pages = [list(range(1, n + 1))]
            store.group_ids = load.group_ids = [[cache.group] * n]
            assert (cache.executor.plan_duplex([store, load]) is None) == mapped


@pytest.mark.parametrize("io_backend", ["kernel"])
@pytest.mark.parametrize("host_cache", [("inkling", "kvconv", 832)], indirect=True)
def test_duplex_density_on_mixed_layout(host_cache):
    """Only loaded groups contribute to the density of a matched exchange."""
    duplex = pytest.importorskip("tokenspeed_kernel.ops.kvcache.duplex")
    cache = host_cache
    executor = cache.executor
    if (
        not duplex.supports_duplex(cache.arena.buffer.device)
        or not executor._l2_uses_kernel_transfers
    ):
        pytest.skip("requires CUDA batch copy and mapped Host access")

    groups = executor.layout.groups
    full = [g.group_id for g in groups].index("full_attention")
    conv = cache.group

    def exchange(group, count, parent_offset):
        # Each group gets disjoint parents on both tiers. Host packs the
        # checkpoints more tightly than Device, so use each tier's stride.
        d = parent_offset * groups[group].cache_blocks_per_lcm_block + 1
        h = parent_offset * executor.host_group_packing[group] + 1
        store = cache.WriteBackOp(10 + group, [group] * count, d, h + count)
        load = cache.LoadBackOp(20 + group, [group] * count, h, d)
        store.src_pages = load.dst_pages = [list(range(d, d + count))]
        store.dst_pages = [list(range(h + count, h + 2 * count))]
        load.src_pages = [list(range(h, h + count))]
        return [store, load]

    # Both groups alone reach 96 MiB per direction, with 128 and 3 KiB
    # per field respectively. Put the sparse load first in mixed plans.
    dense = exchange(full, 192, 0)
    sparse = exchange(conv, 8192, 384)
    assert executor.plan_duplex(sparse) is None
    assert executor.plan_duplex(dense) is not None
    assert executor.plan_duplex(exchange(conv, 192, 384) + dense) is not None
    assert executor.plan_duplex(sparse + dense) is None


def test_duplex_density_counts_transferred_fields_in_both_directions():
    from tokenspeed.runtime.cache.l2.executor import _dense_enough_for_duplex
    from tokenspeed.runtime.cache.transfer.layout import CacheField, CacheGroupLayout

    duplex = pytest.importorskip("tokenspeed_kernel.ops.kvcache.duplex")
    from tokenspeed_kernel.ops.kvcache.host_transfer import BlockTransferBatch

    small = CacheField("k", 0, 0, 16 << 10, 16 << 10)
    large = CacheField("x", 2, 0, 64 << 10, 64 << 10)
    groups = (
        CacheGroupLayout(
            "a", 1, (small, replace(small, field_id="v", device_buffer_index=1))
        ),
        CacheGroupLayout("b", 1, (large,)),
    )
    make = BlockTransferBatch.from_group_pairs
    empty = make(([], []), ([], []))
    loads = make(([1], [1, 2]), ([1], [1, 2]))
    rows = duplex.DuplexRows(loads, empty.host_groups, empty)
    # Two small and two large fields average exactly 40 KiB.
    assert _dense_enough_for_duplex(groups, rows)
    rows = rows._replace(write_hosts=(np.array([3]), np.array([4])))
    assert not _dense_enough_for_duplex(groups, rows)
    rows = rows._replace(loads=make(([1], [1, 2, 3]), ([1], [1, 2, 3])))
    assert _dense_enough_for_duplex(groups, rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
