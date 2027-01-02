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

"""K3.1's KVP prefill over gathered histories with its rows split over the group
(``dsa_kvp_history_rows_sharded``): a prompt past the top-k width, prefilled
by every rank of a KVP group, selects and attends like one rank holding the
whole history, and the decode after it keeps its own arm.

The block tables are long enough that the selection is a real top-k: the
history exceeds ``index_topk`` by about a third. Where the selected sparse
prefill core lacks ``row_shard`` (SM100-SM103) the leaf gathers no histories
and keeps the sharded arm, which the same cases check attends alike.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.distributed as dist

_TEST_DIR = Path(__file__).resolve().parents[2]
if (test_dir := str(_TEST_DIR)) not in sys.path:
    sys.path.insert(0, test_dir)
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=300, suite="runtime-2gpu", exclusive_group="process-groups")

from test.runtime.distributed.test_kimi_k31_dcp import (  # noqa: E402
    _rank_heads,
    _setup,
)
from test.runtime.rank_workers_test_utils import RankWorkers  # noqa: E402

# Tokens per full-attention block of the K3.1 test pool.
_BLOCK = 128


def _row_shard_case(
    rank: int,
    kv_cache_dtype,
    spec_width: int,
    fraction: float,
    heads: int,
    index_topk: int,
    workspace_tokens: int | None,
    value_tail: bool,
):
    """A prompt a third past ``index_topk``, prefilled under the row-sharded
    arm, against one rank holding the whole history. A ``workspace_tokens``
    gather workspace too small for the prompt keeps the sharded arm instead;
    ``None`` sizes it for the prompt. With ``value_tail`` the attention holds
    the group's W_UV heads, so the prefill projects its values first."""
    from test.runtime.test_kimi_k31 import (
        _assert_close_to_reference,
        _k31_attention_stack,
        _prefill_then_decode_twice,
    )

    from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend

    world = dist.get_world_size()
    prompt = index_topk + index_topk // 3
    num_blocks = -(-(prompt + 2 * spec_width) // _BLOCK)
    blocks = list(range(1, num_blocks + 1))
    random.Random(11).shuffle(blocks)
    torch.manual_seed(5)
    sharded = _k31_attention_stack(
        kv_cache_dtype=kv_cache_dtype,
        spec_width=spec_width,
        heads=heads,
        index_topk=index_topk,
        kvp_size=world,
        kvp_rank=rank,
        full_blocks=num_blocks + 1,
        context_len=prompt + 4 * _BLOCK,
        dsa_kernel_solution=None,
    )
    _rank_heads(sharded[0], rank)
    whole = _k31_attention_stack(
        kv_cache_dtype=kv_cache_dtype,
        spec_width=spec_width,
        heads=heads,
        index_topk=index_topk,
        kvp_size=1,
        kvp_rank=0,
        full_blocks=num_blocks + 1,
        context_len=prompt + 4 * _BLOCK,
        dsa_kernel_solution=None,
    )
    with torch.no_grad():
        for source, target in zip(
            sharded[0].parameters(), whole[0].parameters(), strict=True
        ):
            target.copy_(source)
    whole[0].w_kc, whole[0].w_vc = sharded[0].w_kc, sharded[0].w_vc
    (leaf,) = [
        leaf for leaf in sharded[2].leaves.values() if isinstance(leaf, DSABackend)
    ]
    rows_sharded = leaf._history_rows_sharded
    assert leaf._history_prefill is rows_sharded
    if rows_sharded:
        # As the engine does before sizing the cache (registry._prepare_fixed_workspaces).
        leaf.preallocate_history_gather_workspace(
            prompt + 4 * _BLOCK if workspace_tokens is None else workspace_tokens
        )
    if value_tail:
        from test.runtime.distributed.test_kimi_k31_dcp import _prepare_value_tail

        _prepare_value_tail(sharded[0], heads)
    hidden = torch.randn(
        prompt + 2 * spec_width,
        256,
        device="cuda",
        dtype=torch.bfloat16,
        generator=torch.Generator(device="cuda").manual_seed(7),
    )
    run = dict(prompt=prompt, spec_width=spec_width, blocks=blocks)
    with mock.patch.object(
        DSABackend,
        "_attend_history_rows",
        autospec=True,
        side_effect=DSABackend._attend_history_rows,
    ) as attended:
        *outputs, _ = _prefill_then_decode_twice(*sharded, hidden, **run)
    # The prefill took the row-sharded arm where the core shards rows, unless
    # its history overflows the workspace; the decode steps kept theirs.
    assert attended.call_count == (
        1 if rows_sharded and workspace_tokens is None else 0
    )
    *expected, _ = _prefill_then_decode_twice(*whole, hidden, **run)
    for got, reference in zip(outputs, expected, strict=True):
        _assert_close_to_reference(got, reference.float(), fraction)


def _extend_context(router, pool, slots, spans, tables):
    from test.runtime.test_kimi_k31 import FULL_ATTENTION

    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout

    count = len(spans)
    width = max(map(len, tables))
    table = torch.zeros((count, width), dtype=torch.int32)
    for r, blocks in enumerate(tables):
        table[r, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    prefix = torch.tensor([p for p, _ in spans], dtype=torch.int32)
    end = torch.tensor([e for _, e in spans], dtype=torch.int32)
    rows = end - prefix
    router.init_forward_metadata(
        count,
        count,
        torch.tensor(slots, dtype=torch.int32, device="cuda"),
        end.cuda(),
        ForwardMode.EXTEND,
        block_tables={FULL_ATTENTION: table.cuda()},
        extend_seq_lens=rows.cuda(),
        extend_seq_lens_cpu=rows,
        extend_prefix_lens=prefix.cuda(),
        extend_prefix_lens_cpu=prefix,
        extend_replay_lens_cpu=torch.zeros(count, dtype=torch.int32),
        extend_prompt_lens_cpu=end,
        extend_with_prefix=bool(prefix.any()),
        query_shard=None,
        block_tables_cpu={FULL_ATTENTION: table},
    )
    return ForwardContext(
        attn_backend=router,
        token_to_kv_pool=pool,
        bs=count,
        num_extends=count,
        input_num_tokens=int(rows.sum()),
        forward_mode=ForwardMode.EXTEND,
        output_layout=ForwardOutputLayout(count, count, 0, 1),
    )


def _extend_requests(attention, comm, router, pool, hidden, *, slots, spans, tables):
    """One EXTEND forward of request ``r``'s rows ``spans[r] = (prefix, end)``
    of ``hidden[r]`` in request slot ``slots[r]`` with block table
    ``tables[r]``, the rows before each prefix being cached; their outputs,
    request-major."""
    ctx = _extend_context(router, pool, slots, spans, tables)
    positions = torch.cat([torch.arange(p, e, device="cuda") for p, e in spans])
    with torch.no_grad():
        return attention(
            positions,
            torch.cat([h[p:e] for h, (p, e) in zip(hidden, spans, strict=True)]),
            ctx,
            comm,
            projection_out=None,
        )


def _multi_group_case(
    rank: int, kv_cache_dtype, fraction: float, heads: int, index_topk: int
):
    """Three cached requests past ``index_topk`` extend together over a
    gather workspace that holds one of them at a time: the plan takes one
    group per request, and the first group's single row leaves the second
    rank without rows. Against one rank holding every history."""
    from test.runtime.test_kimi_k31 import (
        _assert_close_to_reference,
        _k31_attention_stack,
    )

    from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend

    world = dist.get_world_size()
    history = index_topk + index_topk // 3
    # (cached prefix, end) per request: a single new row, then two longer extends.
    spans = [(history - 1, history), (history - 300, history), (history - 200, history)]
    per_request = -(-history // _BLOCK)
    # Consecutive blocks alternate owners, so each request's owner-padded gather
    # fits a workspace of one history and two pages, and no two requests do.
    tables = [
        list(range(1 + r * per_request, 1 + (r + 1) * per_request)) for r in range(3)
    ]
    torch.manual_seed(5)
    stack = dict(
        kv_cache_dtype=kv_cache_dtype,
        spec_width=1,
        heads=heads,
        index_topk=index_topk,
        full_blocks=3 * per_request + 1,
        context_len=history + 4 * _BLOCK,
        dsa_kernel_solution=None,
    )
    sharded = _k31_attention_stack(kvp_size=world, kvp_rank=rank, **stack)
    _rank_heads(sharded[0], rank)
    whole = _k31_attention_stack(kvp_size=1, kvp_rank=0, **stack)
    with torch.no_grad():
        for source, target in zip(
            sharded[0].parameters(), whole[0].parameters(), strict=True
        ):
            target.copy_(source)
    whole[0].w_kc, whole[0].w_vc = sharded[0].w_kc, sharded[0].w_vc
    (leaf,) = [
        leaf for leaf in sharded[2].leaves.values() if isinstance(leaf, DSABackend)
    ]
    rows_sharded = leaf._history_rows_sharded
    assert leaf._history_prefill is rows_sharded
    if rows_sharded:
        leaf.preallocate_history_gather_workspace(history + 2 * _BLOCK)
    hidden = [
        torch.randn(
            history,
            256,
            device="cuda",
            dtype=torch.bfloat16,
            generator=torch.Generator(device="cuda").manual_seed(7 + r),
        )
        for r in range(3)
    ]
    outputs = []
    with mock.patch.object(
        DSABackend,
        "_attend_history_rows",
        autospec=True,
        side_effect=DSABackend._attend_history_rows,
    ) as attended:
        for stack_ in (sharded, whole):
            # Each request's cached prefix, then the three extends in one forward.
            for r, (prefix, _) in enumerate(spans):
                _extend_requests(
                    *stack_,
                    [hidden[r]],
                    slots=[r],
                    spans=[(0, prefix)],
                    tables=[tables[r]],
                )
            before = attended.call_count
            outputs.append(
                _extend_requests(
                    *stack_, hidden, slots=[0, 1, 2], spans=spans, tables=tables
                )
            )
            if stack_ is sharded and not rows_sharded:
                # The sharded arm plans no history prefill.
                assert attended.call_count == before
                assert leaf.history_prefill_plan() is None
            elif stack_ is sharded:
                # One row-sharded attention over the batch's groups.
                assert attended.call_count == before + 1
                plan = leaf.history_prefill_plan()
                assert [g.query.stop - g.query.start for g in plan.groups] == [
                    1,
                    300,
                    200,
                ]
                idle = [g.rows.stop == g.rows.start for g in plan.groups]
                assert idle == [rank == world - 1, False, False]
    got, reference = outputs
    _assert_close_to_reference(got, reference.float(), fraction)


@pytest.fixture(scope="module")
def ranks(tmp_path_factory):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires two GPUs")
    workers = RankWorkers(_setup, tmp_path_factory.mktemp("ranks"), timeout_s=900)
    yield workers
    workers.close()


def _skip_off_nvidia() -> None:
    from tokenspeed_kernel.platform import current_platform

    if torch.cuda.is_available() and not current_platform().is_nvidia:
        pytest.skip("AMD's KVP prefill over gathered histories splits no rows")


@pytest.mark.parametrize(
    "kv_cache_dtype, spec_width, fraction",
    [(torch.bfloat16, 1, 1e-2), (torch.float8_e4m3fn, 4, 8e-2)],
)
def test_kvp2_row_sharded_prefill_attends_like_one_rank(
    ranks, kv_cache_dtype, spec_width, fraction
):
    _skip_off_nvidia()
    ranks.run(
        2, _row_shard_case, kv_cache_dtype, spec_width, fraction, 48, 2048, None, False
    )


def test_kvp2_prefill_past_the_workspace_keeps_the_sharded_arm(ranks):
    """A history whose index-K rows overflow the gather workspace (512 latent
    rows) takes the sharded arm and still attends like one rank holding it."""
    _skip_off_nvidia()
    ranks.run(2, _row_shard_case, torch.float8_e4m3fn, 4, 8e-2, 48, 2048, 512, False)


def test_kvp2_row_sharded_prefill_splits_several_groups_with_an_idle_rank(ranks):
    """Three requests whose gathers need several workspace fills, one of
    them a single-row extend that leaves a rank without rows."""
    _skip_off_nvidia()
    ranks.run(2, _multi_group_case, torch.float8_e4m3fn, 8e-2, 48, 2048)


def test_kvp8_row_sharded_prefill_attends_like_one_rank(ranks):
    """K3.1's own geometry: 96 heads over eight ranks, FP8 cache, 8-token verify."""
    _skip_off_nvidia()
    if torch.cuda.device_count() < 8:
        pytest.skip("requires eight GPUs")
    ranks.run(8, _row_shard_case, torch.float8_e4m3fn, 8, 8e-2, 12, 2048, None, False)


def test_kvp2_row_sharded_prefill_projects_values_like_one_rank(ranks):
    """With the group's W_UV heads, the row-sharded prefill returns its values
    projected, as every other sparse prefill arm does."""
    _skip_off_nvidia()
    if torch.cuda.is_available() and torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        pytest.skip("the fused decode value tail runs on SM100, SM103 and SM107")
    ranks.run(2, _row_shard_case, torch.float8_e4m3fn, 4, 8e-2, 48, 2048, None, True)
    # The group keeps its decode exchange and value tail for its lifetime.
    ranks.close()


def _throwaway_history_case(rank: int):
    import json
    from dataclasses import replace
    from tempfile import TemporaryDirectory
    from test.runtime.test_kimi_k31 import _k31_attention_stack

    from tokenspeed_kernel.ops.attention.dsa import dsa_prefill_workspaces
    from tokenspeed_kernel.profiling import start_shape_capture, stop_shape_capture

    from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend
    from tokenspeed.runtime.utils.env import global_server_args_dict

    world = dist.get_world_size()
    rows, keys, topk = 8192, 65536, 2048
    with pytest.MonkeyPatch.context() as patch, TemporaryDirectory() as folder:
        for key, value in dict(
            enable_prefill_throwaway=True,
            dsa_index_k_format="mxfp4",
            indexer_logits_dtype="bfloat16",
        ).items():
            patch.setitem(global_server_args_dict, key, value)
        attention, _, router, pool = _k31_attention_stack(
            kv_cache_dtype=torch.float8_e4m3fn,
            spec_width=1,
            heads=96 // world,
            index_topk=topk,
            kvp_size=world,
            kvp_rank=rank,
            full_blocks=keys // _BLOCK + world,
            context_len=keys + world * _BLOCK,
            dsa_index_k_format="mxfp4",
            dsa_kernel_solution=None,
        )
        # The stack constructs local projection heads. Selection uses the real TP group.
        attention.mapping = global_server_args_dict["mapping"]
        (leaf,) = [x for x in router.leaves.values() if isinstance(x, DSABackend)]
        tables = [list(range(1, keys // _BLOCK + 1))]
        _extend_context(router, pool, [0], [(keys - rows - 1, keys - 1)], tables)
        if not leaf._history_rows_sharded:
            assert leaf.history_prefill_plan() is None
        ctx = _extend_context(router, pool, [0], [(keys - rows, keys)], tables)
        plan = leaf.history_prefill_plan()
        assert plan is not None
        (group,) = plan.groups
        page = pool.index_k_page_size
        plane = pool.get_index_k_buffer(3).view(-1, page * 68)
        # All keys are -1 except the first topk logical keys, which are +1.
        plane[:, : page * 64].fill_(0xAA)
        plane[:, page * 64 :].fill_(127)
        pages = plan.page_table[0, : topk // page].long() - rank * group.send_pages
        owned = pages[(pages >= 0) & (pages < group.send_pages)]
        plane[group.fetch_pages[owned], : page * 64] = 0x22
        ends = torch.arange(keys - rows + 1, keys + 1, dtype=torch.int32)
        trace = Path(folder) / "kernels.json"
        start_shape_capture()
        try:
            with dsa_prefill_workspaces(enabled=True):
                slots, lengths = attention._select_history_prefill_topk_slots(
                    replace(ctx, attn_backend=leaf),
                    plan,
                    q=torch.ones(rows, 32, 128, device="cuda", dtype=torch.bfloat16),
                    weights=torch.ones(rows, 32, device="cuda", dtype=torch.bfloat16),
                    row_starts=torch.zeros_like(ends, device="cuda"),
                    row_ends=ends.cuda(),
                    row_requests=torch.zeros_like(ends, device="cuda"),
                    candidate_lens_cpu=ends,
                    max_logits_bytes=512 << 20,
                    topk=topk,
                    query_proj=None,
                )
        finally:
            stop_shape_capture(trace)
        selected = [
            x for x in json.loads(trace.read_text()) if x["mode"] == "dsa_prefill_topk"
        ]
        assert [x["kernel_name"] for x in selected] == [
            "flashinfer_throwaway_dsa_prefill_topk_mxfp4"
        ]
        expected_rows = rows // world if plan.rows_sharded else rows
        assert slots.shape == (expected_rows, topk)
        assert torch.all(lengths == topk)
        expected = plan.slots[:topk].sort().values
        assert torch.equal(slots.sort(1).values, expected.expand(expected_rows, -1))


@pytest.mark.parametrize("world_size", [2, 8])
def test_kvp_throwaway_at_batch_boundary(ranks, world_size):
    from tokenspeed_kernel.ops.attention.dsa import supports_prefill_throwaway
    from tokenspeed_kernel.platform import current_platform

    if torch.cuda.device_count() < world_size or not supports_prefill_throwaway(
        current_platform()
    ):
        pytest.skip(f"requires {world_size} SM100/103 GPUs")
    ranks.run(world_size, _throwaway_history_case)


def _throwaway_groups_case(rank: int, row_shard: bool):
    from dataclasses import replace
    from test.runtime.test_kimi_k31 import _k31_attention_stack

    from tokenspeed_kernel.ops.attention.dsa import dsa_prefill_workspaces

    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.layers.attention import dsa_recovery
    from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend
    from tokenspeed.runtime.utils.env import global_server_args_dict

    mapping = global_server_args_dict["mapping"]
    process_group_manager.init_process_group(mapping.attn.kvp_group, backend="gloo")
    keys, rows, topk = 65536, 4096, 2048
    with pytest.MonkeyPatch.context() as patch:
        for key, value in dict(
            enable_prefill_throwaway=True,
            dsa_index_k_format="mxfp4",
            indexer_logits_dtype="bfloat16",
        ).items():
            patch.setitem(global_server_args_dict, key, value)
        attention, _, router, pool = _k31_attention_stack(
            kv_cache_dtype=torch.float8_e4m3fn,
            spec_width=1,
            heads=48,
            index_topk=topk,
            kvp_size=2,
            kvp_rank=rank,
            full_blocks=2 * keys // _BLOCK + 4,
            context_len=keys + 2 * _BLOCK,
            dsa_index_k_format="mxfp4",
            dsa_kernel_solution=None,
        )
        attention.mapping = mapping
        (leaf,) = [x for x in router.leaves.values() if isinstance(x, DSABackend)]
        blocks = keys // _BLOCK
        ctx = _extend_context(
            router,
            pool,
            [0, 1],
            [(keys - 1, keys), (keys + 1 - (rows - 1), keys + 1)],
            [list(range(1, blocks + 1)), list(range(blocks + 1, 2 * blocks + 2))],
        )
        plan = leaf.history_prefill_plan()
        assert plan.rows_sharded == row_shard
        first, second = plan.groups
        assert first.send_pages < second.send_pages
        # Equal scores force recovery. The first group leaves one rank idle.
        page = pool.index_k_page_size
        plane = pool.get_index_k_buffer(3).view(-1, page * 68)
        plane[:, : page * 64].fill_(0x22)
        plane[:, page * 64 :].fill_(127)
        starts = torch.full((rows,), keys, dtype=torch.int32)
        starts[0] = 0
        lengths = torch.arange(keys + 2 - rows, keys + 2, dtype=torch.int32)
        lengths[0] = keys
        token = dsa_recovery._requests.set({0: "single", keys: "large"})
        try:
            with dsa_prefill_workspaces(enabled=True):
                slots, counts = attention._select_history_prefill_topk_slots(
                    replace(ctx, attn_backend=leaf),
                    plan,
                    q=torch.ones(rows, 32, 128, device="cuda", dtype=torch.bfloat16),
                    weights=torch.ones(rows, 32, device="cuda", dtype=torch.bfloat16),
                    row_starts=starts.cuda(),
                    row_ends=(starts + lengths).cuda(),
                    row_requests=(starts != 0).to(device="cuda", dtype=torch.int32),
                    candidate_lens_cpu=lengths,
                    max_logits_bytes=512 << 20,
                    topk=topk,
                    query_proj=None,
                )
        finally:
            dsa_recovery._requests.reset(token)
        assert torch.all(counts == topk)
        assert torch.all(slots >= 0)
        assert torch.all(slots.sort(1).values.diff(dim=1) > 0)
        # Each gather has its own slot numbering. Check causality in request order.
        offset = 0
        for group in plan.groups:
            group_slots = plan.slots[group.keys]
            positions = torch.full((2 * group.send_pages * page,), -1, device="cuda")
            positions[group_slots] = torch.arange(len(group_slots), device="cuda")
            visible = lengths[group.rows].cuda()
            selected = positions[slots[offset : offset + len(visible)]]
            assert torch.all((selected >= 0) & (selected < visible[:, None]))
            offset += len(visible)


@pytest.mark.parametrize("row_shard", [False, True])
def test_throwaway_unequal_history_groups_and_recovery(
    ranks, tmp_path, monkeypatch, row_shard
):
    import json

    from tokenspeed_kernel.ops.attention.dsa import supports_prefill_throwaway
    from tokenspeed_kernel.platform import current_platform

    if not supports_prefill_throwaway(current_platform()):
        pytest.skip("requires SM100/103")
    ranks.close()
    (tmp_path / "collect").touch()
    monkeypatch.setenv("TOKENSPEED_THROWAWAY_TOPK_CAPTURE_DIR", str(tmp_path))
    monkeypatch.setenv(
        "TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_DSA_PREFILL",
        (
            "flashinfer_trtllm_dsa_prefill"
            if row_shard
            else "flashinfer_prims_dsa_prefill"
        ),
    )
    try:
        ranks.run(2, _throwaway_groups_case, row_shard)
    finally:
        ranks.close()
    gathered_keys = {
        json.loads(line)["live_keys"]
        for f in tmp_path.glob("*.jsonl")
        for line in f.read_text().splitlines()
    }
    assert gathered_keys == {65536, 65537}
    events = [
        json.loads(line)
        for f in tmp_path.glob("*.cases")
        for line in f.read_text().splitlines()
    ]
    assert len(events) == 2
    records = {event["request_id"]: event for event in events}
    assert records["single"]["live_rows"] == 1
    assert not records["single"]["samples"]
    large = records["large"]
    assert large["live_rows"] == 4095
    assert large["fallback_rows"] > 3
    assert large["samples"]
    for name in large["samples"]:
        sample = torch.load(tmp_path / name, weights_only=True)
        assert sample["request_id"] == "large"
        assert sample["original_key_begin"] == 0
        assert sample["case_fallback_rows"] == large["fallback_rows"]
