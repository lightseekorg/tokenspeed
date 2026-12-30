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

"""GLM Loop repeat visits under decode context parallelism.

Every rank runs one real loop layer over the caches GlmLoopRecipe plans, as a
rank of a KVP group that is also its attention-TP group. The first visit's
history is dealt across the ranks and the repeat visit's window stays whole on
each. The reference is the same layer and head slice over an unsharded
history. Both visits must agree through a prefill, a mixed round and 4-row
verify rounds, one of them padded, with requests shorter than the window and
longer than the top-k.
"""

import json
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

_TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_TEST_DIR))  # ``ci_system``
sys.path.insert(0, str(_TEST_DIR.parent))  # ``test.runtime.*``
from test.runtime.rank_workers_test_utils import RankWorkers

from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, suite="runtime-2gpu", exclusive_group="process-groups")

_HIDDEN, _WINDOW, _TOPK, _WIDTH, _CONTEXT = 256, 128, 512, 4, 2048
_BLOCK = 64  # cache slots of a block; no request owns block 0
_PROMPTS = (40, 100, 700, 1200)
# BF16 partials merged over the group against one BF16 pass over the history.
_FRACTION = 1e-2


def _config(world_size: int) -> dict:
    text = dict(
        dtype="bfloat16",
        vocab_size=256,
        hidden_size=_HIDDEN,
        num_attention_heads=8 * world_size,
        num_key_value_heads=8 * world_size,
        num_hidden_layers=1,
        num_nextn_predict_layers=1,
        loop_prelude_layers=0,
        loop_layers=1,
        loop_cycles=2,
        loop_swa_window=_WINDOW,
        rms_norm_eps=1e-6,
        kv_lora_rank=512,
        q_lora_rank=128,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        index_head_dim=128,
        index_n_heads=32,
        index_topk=_TOPK,
        max_position_embeddings=_CONTEXT,
        rope_parameters=dict(
            rope_type="default", rope_theta=10000, mrope_section=[8, 12, 12]
        ),
    )
    return dict(
        model_type="glm_loop",
        architectures=["GlmLoopForConditionalGeneration"],
        text_config=text,
    )


def _configs(directory: str, rank: int, world_size: int, kvp_size: int):
    """The server arguments, model config and attention config of one rank."""
    from tokenspeed.runtime.configs.model_config import ModelConfig
    from tokenspeed.runtime.layers.attention.registry import _create_attn_config
    from tokenspeed.runtime.utils.server_args import ServerArgs

    args = ServerArgs(
        model=directory,
        world_size=world_size,
        attn_tp_size=world_size,
        kv_parallel_size=kvp_size,
        decode_context_parallel_size=kvp_size,
        max_model_len=_CONTEXT,
        max_num_seqs=8,
        chunked_prefill_size=_CONTEXT,
        kv_cache_dtype="bfloat16",
        enforce_eager=True,
    )
    args.mapping.rank = rank
    model = ModelConfig(args.model, model_override_args="{}", server_args=args)
    return args, model, _create_attn_config(args, model)


def _stack(directory: str, rank: int, world_size: int, kvp_size: int):
    """A loop layer with its router and pool, as the engine plans them."""
    from tokenspeed.runtime.configs.model_config import ModelConfig
    from tokenspeed.runtime.distributed.comm_manager import CommManager
    from tokenspeed.runtime.layers.attention.backends.glm_loop import (
        create_glm_loop_router,
    )
    from tokenspeed.runtime.layers.attention.configs.dsa import (
        DSAConfig,
        dsa_kvp_history_prefill,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.factory import (
        create_cache_arena,
        create_cache_pool,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import cache_recipe
    from tokenspeed.runtime.layers.attention.registry import _create_attn_config
    from tokenspeed.runtime.layers.layernorm import RMSNorm
    from tokenspeed.runtime.layers.paged_attention import bind_cache_groups
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
    from tokenspeed.runtime.models.deepseek_v3 import _prepare_mla_kv_b_proj_weights
    from tokenspeed.runtime.models.glm_loop import GlmLoopAttention

    args, model, attn_config = _configs(directory, rank, world_size, kvp_size)
    draft = ModelConfig(
        args.model, model_override_args="{}", server_args=args, is_draft_worker=True
    )
    attn_config = replace(
        attn_config,
        device="cuda",
        speculative_num_draft_tokens=_WIDTH,
    )
    assert attn_config.kvp_size == kvp_size
    setup = cache_recipe(
        "glm_loop",
        server_args=args,
        model_config=model,
        attn_config=attn_config,
        draft_model_config=draft,
        draft_attn_config=_create_attn_config(args, draft, is_draft=True),
        cache_budget_bytes=256 << 20,
        probe_batch_rows=None,
        decode_input_tokens=_WIDTH,
        overlap_schedule_depth=0,
    ).setup()
    full, window = setup.spec.cache_group_specs
    assert (full.shard_count, window.shard_count) == (kvp_size, 1)
    arena = create_cache_arena(setup.spec, device="cuda", enable_memory_saver=False)
    pool = create_cache_pool(
        setup.spec, attn_config, arena, num_layers=len(setup.spec.layer_types), rank=0
    )
    router = create_glm_loop_router(
        attn_config, attn_config.component(DSAConfig), backend_name=None
    )
    router.set_cache_pool(pool)
    router.configure_runtime()
    if dsa_kvp_history_prefill(attn_config):
        router.preallocate_history_gather_workspace(_CONTEXT)
    router.init_cuda_graph_state(8, max_extend_tokens=sum(_PROMPTS))

    text = model.hf_text_config
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        attention = GlmLoopAttention(
            config=text,
            mapping=args.mapping,
            hidden_size=_HIDDEN,
            num_heads=text.num_attention_heads,
            qk_nope_head_dim=text.qk_nope_head_dim,
            qk_rope_head_dim=text.qk_rope_head_dim,
            v_head_dim=text.v_head_dim,
            q_lora_rank=text.q_lora_rank,
            kv_lora_rank=text.kv_lora_rank,
            rope_scaling=text.rope_parameters,
            max_position_embeddings=_CONTEXT,
            layer_id=0,
            prefix="layers.0.self_attn",
            reduce_attn_results=False,
        )
        norm = RMSNorm(_HIDDEN)
    # As startup reserves it: the batch bound times the decode rows a request feeds.
    attention.reserve_decode_topk_workspace(8 * _WIDTH, torch.device("cuda"))
    shared = torch.Generator("cuda").manual_seed(5)
    own = torch.Generator("cuda").manual_seed(100 + rank)
    with torch.no_grad():
        for name, param in attention.named_parameters():
            if "norm" in name and name.endswith("weight"):
                param.uniform_(0.8, 1.2, generator=shared)
            else:
                # Attention TP splits these by heads; the rest is replicated.
                split = name.startswith(("q_b_proj", "kv_b_proj", "o_proj"))
                param.normal_(0.0, 0.05, generator=own if split else shared)
    attention.w_kc, attention.w_vc = _prepare_mla_kv_b_proj_weights(
        attention.kv_b_proj.weight, attention
    )
    bind_cache_groups(attention, pool)
    comm = CommManager(
        mapping=args.mapping,
        layer_id=0,
        is_moe=False,
        prev_is_moe=False,
        dense_batch_invariant=False,
        input_layernorm=norm,
        post_attn_layernorm=norm,
        query_sharded=False,
    )
    return attention, comm, router, pool


def _int32(values, device="cuda") -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32, device=device)


class _Requests:
    """Page tables of ``_PROMPTS`` and the rounds that extend and decode them."""

    def __init__(self, pool):
        self.tables = {}
        # The groups share the arena's parents, so no two use the same block.
        first = 1
        for spec in pool.arena.cache_group_specs:
            columns = _CONTEXT // spec.block_granularity
            blocks = len(_PROMPTS) * columns
            order = torch.randperm(blocks, generator=torch.Generator().manual_seed(3))
            self.tables[spec.group_id] = (order + first).view(-1, columns).int()
            first += blocks
        assert first <= pool.arena.runtime_contract.virtual_block_counts[spec.group_id]

    def context(self, router, pool, extends, decodes, padded):
        """Forward context of ``extends`` ``(request, prefix, rows)`` followed
        by ``decodes`` ``(request, length)`` and ``padded`` unused requests,
        of ``_WIDTH`` decode rows each."""
        from tokenspeed.runtime.execution.context import ForwardContext
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
        from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout

        requests = [r for r, *_ in extends] + [r for r, _ in decodes]
        live, bs = len(requests), len(requests) + padded
        lengths = [prefix + rows for _, prefix, rows in extends]
        lengths += [length for _, length in decodes] + [_WIDTH] * padded
        host = {gid: table[requests] for gid, table in self.tables.items()}
        tables = {gid: table.cuda() for gid, table in host.items()}
        mode = ForwardMode.from_num_extends(len(extends), bs)
        if extends:
            rows = [rows for *_, rows in extends]
            prefix = [prefix for _, prefix, _ in extends]
            router.init_forward_metadata(
                bs,
                len(extends),
                torch.arange(bs, dtype=torch.int32, device="cuda"),
                _int32(lengths),
                mode,
                block_tables=tables,
                extend_seq_lens=_int32(rows),
                extend_seq_lens_cpu=_int32(rows, "cpu"),
                extend_prefix_lens=_int32(prefix),
                extend_prefix_lens_cpu=_int32(prefix, "cpu"),
                extend_replay_lens_cpu=_int32([0] * len(rows), "cpu"),
                extend_prompt_lens_cpu=_int32(lengths[: len(rows)], "cpu"),
                extend_with_prefix=any(prefix),
                query_shard=None,
                block_tables_cpu=host,
            )
        else:
            router.refresh_decode_metadata(
                bs,
                live,
                torch.arange(bs, dtype=torch.int32, device="cuda"),
                _int32(lengths),
                forward_mode=mode,
                block_tables=tables,
            )
        extend_rows = sum(rows for *_, rows in extends)
        positions = [torch.arange(p, p + rows) for _, p, rows in extends]
        positions += [torch.arange(n - _WIDTH, n) for n in lengths[len(extends) :]]
        num_decodes = bs - len(extends)
        ctx = ForwardContext(
            attn_backend=router,
            token_to_kv_pool=pool,
            bs=bs,
            num_extends=len(extends),
            input_num_tokens=extend_rows + num_decodes * _WIDTH,
            forward_mode=mode,
            output_layout=ForwardOutputLayout(
                len(extends), len(extends), num_decodes, _WIDTH
            ),
        )
        return ctx, torch.cat(positions).cuda(), extend_rows + len(decodes) * _WIDTH


def _rounds():
    prefill = [(i, 0, n) for i, n in enumerate(_PROMPTS)]
    yield "prefill", prefill, [], 0
    lengths = list(_PROMPTS)
    lengths[3] += 70
    for i in range(3):
        lengths[i] += _WIDTH
    decodes = list(enumerate(lengths))
    yield "mixed", [(3, _PROMPTS[3], 70)], decodes[:3], 0
    for name, padded in (("padded verify", 2), ("verify", 0)):
        lengths = [n + _WIDTH for n in lengths]
        yield name, [], list(enumerate(lengths)), padded


@torch.no_grad()
def _run(stack) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Both visits' live output rows in every round."""
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.attention.dcp.placement import resolve_cache_slots
    from tokenspeed.runtime.models.glm_loop import _loop_window

    attention, comm, router, pool = stack
    requests = _Requests(pool)
    generator = torch.Generator("cuda").manual_seed(7)
    outputs = {}
    for name, extends, decodes, padded in _rounds():
        ctx, positions, live = requests.context(router, pool, extends, decodes, padded)
        first_input, repeat_input = torch.randn(
            (2, len(positions), _HIDDEN),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        positions = positions.repeat(3, 1)
        runs = []
        # The model hands its layers RoPE rows gathered once for all visits. A
        # visit that gathers its own rows returns and writes the same bits.
        for rows in (positions, attention.layer_positions(positions, ctx)):
            first = attention(rows, first_input, ctx, comm).clone()
            topk = router.sparse_topk
            window = _loop_window(
                ctx, len(first_input), topk.prefill, attention.loop_attn[0], _WINDOW
            )
            repeat = attention.forward_repeat(
                rows, repeat_input, ctx, comm, 0, topk.prefill, topk.decode, window
            )
            caches = (
                pool.get_key_buffer(0),
                pool.get_index_k_buffer(0),
                pool.get_key_buffer(attention.loop_attn[0].layer_id),
            )
            # Padding rows all write slot 0, in no fixed order: leave block 0 out.
            written = [cache.view(torch.uint8)[_BLOCK:].clone() for cache in caches]
            runs.append((first[:live], repeat[:live].clone(), *written))
        modes = [ForwardMode.EXTEND] * bool(extends)
        modes += [ForwardMode.DECODE] * bool(decodes)
        compared = 0
        for layer in (attention.attn_mqa, attention.loop_attn[0]):
            slots = torch.cat([router.write_locations(layer, m) for m in modes])
            slots, owned = resolve_cache_slots(
                slots[:live], router.cache_placement(layer)
            )
            slots = slots if owned is None else slots[owned]
            assert (slots >= _BLOCK).all()
            compared += len(slots)
        assert compared
        assert all(torch.equal(*pair) for pair in zip(*runs, strict=True)), name
        outputs[name] = runs[-1][:2]
    return outputs


def _check_prepared_exchange(stack, expected) -> None:
    """Prepared as the engine prepares it, the group's value tail asks for
    weights of its own width only, so GLM's 256-wide ones are not gathered, and
    the one-launch merge serves both visits' decode partials with the bits of
    the record exchange."""
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.layers.attention.dcp import comm

    attention = stack[0]
    group = tuple(range(dist.get_world_size()))
    process_group_manager.register_process_group(
        "gloo", group, dist.new_group(backend="gloo")
    )
    comm.prepare_decode_exchange(
        group,
        600,
        value_heads=attention.num_local_heads,
        merge_shape=comm.partials_merge_shape([attention], torch.bfloat16),
        decode_rows=8 * _WIDTH,
        float_words=False,
        pull_bytes=0,
        score_pull_bytes=0,
    )
    weight = attention.owned_decode_value_weight()
    assert weight.shape[2] == 256
    assert not comm.takes_group_value_weight(group, weight)
    assert comm.takes_group_value_weight(group, weight[:, :, :128])

    merge = comm._PARTIALS_MERGES[group]
    outputs = _run(stack)
    for name, visits in expected.items():
        for visit, (got, want) in enumerate(zip(outputs[name], visits)):
            assert torch.equal(got, want), (name, visit)
    torch.cuda.synchronize()
    calls = int(merge.peers.bytes[: 4 * len(group)].view(torch.int32)[dist.get_rank()])
    # Three rounds decode, at both visits, with and without rows gathered once;
    # the prefills gather their history.
    assert calls == 3 * 2 * 2, calls


def _case(rank: int, directory: str) -> None:
    from tokenspeed_kernel.platform import current_platform

    world_size = dist.get_world_size()
    sharded = _run(_stack(directory, rank, world_size, world_size))
    if world_size == 8 and current_platform().is_cdna4:
        _check_prepared_exchange(
            _stack(directory, rank, world_size, world_size), sharded
        )
    whole = _run(_stack(directory, rank, world_size, 1))
    for name, visits in whole.items():
        for visit, (got, expected) in enumerate(zip(sharded[name], visits)):
            error = (got.float() - expected.float()).abs()
            peak = float(error.max() / expected.float().abs().max())
            mean = float(error.mean() / expected.float().abs().mean())
            print(f"rank {rank} {name} visit {visit}: max {peak:.2e} mean {mean:.2e}")
            assert expected.any() and expected.isfinite().all()
            assert max(peak, mean) <= _FRACTION, (name, visit, peak, mean)


def _setup(rank: int, world_size: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    # Runtime imports may initialize CUDA, so select the rank's device first.
    from tokenspeed.runtime.distributed.comm_backend.registry import (
        initialize_comm_backend,
    )
    from tokenspeed.runtime.distributed.mapping import KVP_HISTORY_GROUP_NAME, Mapping
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        device_id=torch.device("cuda", rank),
        timeout=timedelta(seconds=600),
    )
    mapping = Mapping(
        rank=rank,
        world_size=world_size,
        attn_tp_size=world_size,
        attn_kvp_size=world_size,
    )
    process_group_manager.register_process_group(
        "nccl", mapping.world_group, dist.group.WORLD
    )
    process_group_manager.init_process_group(
        mapping.attn.kvp_group, backend="nccl", name=KVP_HISTORY_GROUP_NAME
    )
    global_server_args_dict.update(mapping=mapping, chunked_prefill_size=_CONTEXT)
    initialize_comm_backend(use_pynccl=False)


@pytest.fixture(scope="module")
def ranks(tmp_path_factory):
    workers = RankWorkers(_setup, tmp_path_factory.mktemp("ranks"), timeout_s=600)
    yield workers
    workers.close()


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_repeat_visit_merges_the_sharded_history_with_one_window(
    ranks, tmp_path, world_size
):
    from tokenspeed.runtime.layers.attention.configs.dsa import (
        dsa_kvp_history_rows_sharded,
    )

    if torch.cuda.device_count() < world_size:
        pytest.skip(f"requires {world_size} GPUs")
    (tmp_path / "config.json").write_text(json.dumps(_config(world_size)))
    if dsa_kvp_history_rows_sharded(
        _configs(str(tmp_path), 0, world_size, world_size)[2]
    ):
        # create_glm_loop_router refuses this platform by the same rule.
        pytest.skip("the sparse prefill splits its rows over the KVP group")
    ranks.run(world_size, _case, str(tmp_path))
