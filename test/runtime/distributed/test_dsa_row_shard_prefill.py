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

"""A long DSA sparse prefill attends every head on a row shard.

The NVIDIA test uses two GPUs. The gfx950 tests use eight, with replicated KV
and with KV pages that the prefill gathers from their KVP owners.

On NVIDIA each rank holds the same K3.1 latent rows and half of 96 query heads. Past
the row threshold the backend hands each rank half of the rows with every
head (padded to the core's 128), attends them and hands the heads back; each
rank must get the attention the plain path gives its heads. A prefill under
the threshold keeps the plain path. The backend connects the exchange once,
when it is built.
"""

import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_TEST_DIR))
sys.path.insert(0, str(_TEST_DIR.parent))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(
    est_time=90,
    suite="runtime-2gpu",
    disabled_on_runners=["amd-*"],
    disabled_on_runners_reason="the two-GPU case requires NVIDIA",
    exclusive_group="process-groups",
)

_HEADS = 96
_ROWS = 300


def _leaf(
    rank: int,
    *,
    heads: int,
    group: tuple[int, ...],
    dtype: torch.dtype,
    kvp: bool = False,
):
    from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.configs.dsa import DSAConfig

    spec = DSAConfig(
        backend_name="dsa",
        num_attention_heads=heads,
        num_kv_heads=1,
        head_dim=192,
        attn_tp_size=len(group),
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        scaling=192**-0.5,
        kv_cache_dim=576,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        index_k_format="fp8_scaled",
        indexer_logits_dtype=torch.float32,
    )
    config = AttnConfig(
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_dtype=dtype,
        kernel_page_size=None,
        context_len=4096,
        max_bs=4,
        max_resident_requests=4,
        kv_cache_quant_method=None,
        speculative_num_draft_tokens=1,
        attn_tp_rank=rank,
        attn_tp_group=group,
        components=(spec,),
        **(dict(kvp_size=len(group), kvp_rank=rank, kvp_group=group) if kvp else {}),
    )
    return DSABackend(
        config,
        spec,
        kernel_page_size=DSABackend.resolve_kernel_page_size(config, 128),
    )


def _worker(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    import test.runtime.test_kimi_k31 as k31

    import tokenspeed.runtime.layers.attention.backends.paged.dsa as dsa
    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import (
        set_global_backend,
    )
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )

    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        device_id=torch.device("cuda", rank),
        timeout=timedelta(seconds=90),
    )
    try:
        process_group_manager.register_process_group("nccl", (0, 1), dist.group.WORLD)
        set_global_backend(AutoBackend())
        torch.manual_seed(5)
        pool, _ = k31._k31_pool("cuda", num_lcm_blocks=1)
        local_heads = _HEADS // 2
        layer = k31._mla_layer(local_heads)
        slots = k31._slots([4, 11, 1], _ROWS, "cuda")
        latent = torch.randn(_ROWS, 1, 576, device="cuda", dtype=torch.bfloat16)
        pool.set_mla_kv_buffer(
            layer, slots, latent[..., :512], latent[..., 512:], write_mask=None
        )
        connected = []
        connect = dsa.connect_row_exchange

        def counted_connect(group, device):
            connected.append(group)
            return connect(group, device)

        dsa.connect_row_exchange = counted_connect
        leaf = _leaf(rank, heads=_HEADS, group=(0, 1), dtype=torch.float8_e4m3fn)
        leaf.set_cache_pool(pool)
        leaf.init_cuda_graph_state(max_bs=4)
        assert connected == [(0, 1)]
        visible = torch.arange(1, _ROWS + 1, device="cuda", dtype=torch.int32)
        topk = torch.full((_ROWS, 2048), -1, dtype=torch.int32, device="cuda")
        for row, count in enumerate(visible.tolist()):
            topk[row, :count] = slots[:count].to(torch.int32)
        heads = slice(rank * local_heads, (rank + 1) * local_heads)
        q = torch.randn(_ROWS, _HEADS, 576, device="cuda", dtype=torch.bfloat16)
        q = q[:, heads].contiguous()

        exchanged = []
        exchange = dsa.exchange_query_rows_padded

        def counted(query, *args):
            exchanged.append(query.shape[0])
            return exchange(query, *args)

        dsa.exchange_query_rows_padded = counted

        def attend(query=q):
            return (
                leaf.forward_sparse_prefill(
                    q=query,
                    layer=layer,
                    token_to_kv_pool=pool,
                    kv_seq_lens=visible,
                    topk_slots=topk,
                    topk_lens=visible,
                    max_seq_len=_ROWS,
                )
                .view(_ROWS, local_heads, 512)
                .float()
            )

        dsa._ROW_SHARD_MIN_ROWS = _ROWS + 1
        plain = attend()
        assert exchanged == []
        dsa._ROW_SHARD_MIN_ROWS = _ROWS
        sharded = attend()
        assert exchanged == [_ROWS]
        k31._assert_attention_close(sharded, plain)
        # A lent workspace carries the outputs back by one-hop stores, bit for bit.
        import torch.distributed._symmetric_memory as symm_mem

        from tokenspeed.runtime.layers.attention import prefill_head_exchange

        workspace = symm_mem.empty(
            (_ROWS * local_heads * 512,), dtype=torch.bfloat16, device="cuda"
        )
        handle = symm_mem.rendezvous(workspace, dist.group.WORLD)
        peers = torch.tensor(handle.buffer_ptrs, dtype=torch.int64, device="cuda")
        loans = prefill_head_exchange._HEAD_ROW_WORKSPACES

        def lend():
            prefill_head_exchange.lend_head_row_workspace(
                (0, 1), workspace, peers, handle
            )

        # NaN everywhere first, so only the push's stores can match the exchange.
        workspace.fill_(float("nan"))
        handle.barrier(channel=0)
        lend()
        pushed = attend()
        assert torch.equal(pushed, sharded)
        landed = workspace.view(_ROWS, local_heads, 512).float()
        assert torch.equal(landed, pushed)
        # A second forward with other queries reuses the barriers and overwrites every row.
        other = torch.randn_like(q)
        loans.pop((0, 1))
        sharded_other = attend(other)
        lend()
        assert torch.equal(attend(other), sharded_other)
        # Uneven shares, one of them empty, against the all-to-all.
        padded, dim = 2 * local_heads + 4, 512
        for counts in ([3, 4], [5, 0], [0, 6]):
            generator = torch.Generator(device="cuda").manual_seed(31 + rank)
            core_out = torch.randn(
                (counts[rank], padded, dim), generator=generator, device="cuda"
            ).bfloat16()
            loans.pop((0, 1))
            expected = prefill_head_exchange.return_head_rows(
                core_out, local_heads, (0, 1), counts
            )
            lend()
            got = prefill_head_exchange.return_head_rows(
                core_out, local_heads, (0, 1), counts
            )
            assert got.data_ptr() == workspace.data_ptr()
            assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
        loans.pop((0, 1))
    finally:
        dist.destroy_process_group()


def test_row_shard_prefill_matches_the_plain_prefill(tmp_path):
    from tokenspeed_kernel.platform import current_platform

    if torch.cuda.device_count() < 2 or not current_platform().is_nvidia:
        pytest.skip("needs 2 NVIDIA GPUs")
    rendezvous = f"file://{tmp_path / 'rendezvous'}"
    mp.spawn(_worker, args=(rendezvous,), nprocs=2, join=True)


def _gfx950_worker(rank, rendezvous, kvp):
    torch.cuda.set_device(rank)
    from tokenspeed_kernel.ops.kvcache.triton_cache_placement import (
        virtual_slots_to_local,
    )

    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.layers.attention.backends.paged import dsa
    from tokenspeed.runtime.layers.paged_attention import PagedAttention
    from tokenspeed.runtime.utils.env import global_server_args_dict

    group = tuple(range(8))
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=8,
        device_id=torch.device("cuda", rank),
    )
    try:
        process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
        set_global_backend(AutoBackend())
        global_server_args_dict["numerics"] = "auto"
        torch.manual_seed(17)
        cache = torch.randn(2, 4096, 576, device="cuda", dtype=torch.bfloat16)

        # Under KVP this rank's pool holds the history pages it owns; virtual
        # block 0 is reserved. The window's layer stays replicated.
        blocks = 1537 if kvp else 32
        planes = list(cache)
        if kvp:
            virtual = torch.randn(
                blocks * 128, 576, device="cuda", dtype=torch.bfloat16
            )
            local, owned = virtual_slots_to_local(
                torch.arange(blocks * 128, device="cuda"),
                rows_per_page=128,
                virtual_block_count=blocks,
                degree=8,
                rank=rank,
            )
            planes[0] = virtual.new_zeros((193 * 128, 576))
            planes[0][local[owned]] = virtual[owned]

        class Pool:
            def get_key_buffer(self, layer_id):
                return planes[layer_id]

        layer = PagedAttention(
            8, 576, 192**-0.5, 1, 0, v_head_dim=512, rotary_emb=None, qk_norm=None
        )

        exchanged = []
        exchange = dsa.exchange_query_rows_padded

        def counted(query, *args):
            exchanged.append(query.shape[0])
            return exchange(query, *args)

        dsa.exchange_query_rows_padded = counted

        prefill = dsa.dsa_prefill

        def check_states(*, q, **kwargs):
            result = prefill(q=q, **kwargs)
            if q.shape[1] == 64 and kwargs["return_lse"]:
                for start in range(0, 64, 8):
                    heads = slice(start, start + 8)
                    local = prefill(q=q[:, heads].contiguous(), **kwargs)
                    for full, part in zip(result, local, strict=True):
                        assert torch.equal(
                            full[:, heads].view(torch.uint8), part.view(torch.uint8)
                        )
            return result

        dsa.dsa_prefill = check_states

        def check(rows, order, keys):
            exchanged.clear()
            torch.manual_seed(101 + rank)
            q = torch.randn(rows, 8, 576, device="cuda", dtype=torch.bfloat16)
            torch.manual_seed(4)
            pages = torch.randperm(64, device="cuda", dtype=torch.int32)
            offsets = torch.arange(2048, device="cuda", dtype=torch.int32)
            lengths = torch.arange(
                1, rows + 1, device="cuda", dtype=torch.int32
            ).clamp_max(2048)
            leaf.configure_runtime(
                block_granularity=128,
                virtual_block_count=blocks,
                shard_count=len(leaf.kvp_group),
            )
            assert leaf._row_shard_prefill and not leaf._history_rows_sharded
            slots = lengths[:, None] - 1 - offsets
            if kvp:
                # Spread each row's selection over the whole history.
                slots = (slots * 97).remainder(keys)
                leaf.preallocate_history_gather_workspace(196608)
                table = 2 * (1 + torch.randperm(1536)[: keys // 128])
                table = table[:, None] + torch.arange(2)
                leaf.history_prefill = leaf._plan_history_prefill(
                    leaf._history_page_owners(
                        num_extends=1,
                        page_table_cpu=table.view(1, -1).int(),
                        extend_seq_lens_cpu=torch.tensor([rows]),
                        extend_prefix_lens_cpu=torch.tensor([keys - rows]),
                    )
                )
                slots = leaf.history_prefill.slots[slots].int()
            else:
                slots = slots.remainder(keys)
                slots = pages[slots // 64] * 64 + slots % 64
            if order == "sorted":
                slots = (
                    slots.masked_fill(offsets >= lengths[:, None], 1 << 20)
                    .sort(1)
                    .values
                )
            slots.masked_fill_(offsets >= lengths[:, None], -1)
            inputs = dict(
                q=q,
                layer=layer,
                token_to_kv_pool=Pool(),
                kv_seq_lens=lengths,
                topk_slots=slots,
                topk_lens=lengths,
                max_seq_len=keys,
            )
            leaf._row_shard_prefill = False
            local = leaf.forward_sparse_prefill(**inputs)
            assert exchanged == []
            leaf._row_shard_prefill = True
            sharded = leaf.forward_sparse_prefill(**inputs)
            assert exchanged == [rows]
            assert torch.equal(local.view(torch.uint8), sharded.view(torch.uint8))
            tail = leaf.forward_sparse_prefill(
                **{
                    k: v[:848] if isinstance(v, torch.Tensor) else v
                    for k, v in inputs.items()
                }
            )
            assert torch.equal(tail.view(torch.uint8), local[:848].view(torch.uint8))
            assert exchanged == [rows]

            window = slots[:, :512].contiguous().masked_fill(offsets[:512] >= 128, -1)
            sources = ((0, slots, lengths, 64), (1, window, lengths.clamp_max(128), 64))
            sourced = planes.copy()
            if kvp:
                # The window layer has 4096 slots of its own.
                window.copy_(torch.where(window < 0, window, window % 4096))
                sourced[0] = leaf.gather_history_kv_pages(
                    SimpleNamespace(layer_id=0),
                    Pool(),
                    leaf.history_prefill.groups[0],
                )
            states = [
                dsa.dsa_prefill(
                    q=q,
                    kv_cache=sourced[i],
                    sparse_kv_cache=None,
                    topk_slots=ids,
                    topk_lens=lens,
                    max_seqlen_k=ids.shape[1],
                    qk_nope_head_dim=leaf.qk_nope_head_dim,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    softmax_scale=layer.scaling,
                    page_size=page,
                    return_lse=True,
                    slot_order=order,
                )
                for i, ids, lens, page in sources
            ]
            expected, _ = dsa.attn_merge_state(*states[0], *states[1])
            actual = leaf.forward_row_shard_prefill_pair(
                q=q,
                token_to_kv_pool=Pool(),
                history=sources[0],
                window=sources[1],
                softmax_scale=layer.scaling,
                slot_order=order,
            )
            assert exchanged == [rows, rows]
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))

        def check_requests(order, histories, extends, groups):
            # Two requests in one chunk. In one gather the chunk splits as a
            # whole. In two, each long group splits on its own and a repeat
            # visit keeps this rank's heads.
            exchanged.clear()
            rows = sum(extends)
            leaf.configure_runtime(
                block_granularity=128, virtual_block_count=blocks, shard_count=8
            )
            leaf.preallocate_history_gather_workspace(65536)
            torch.manual_seed(23)
            table = 2 * (1 + torch.randperm(1536)[:768])[:, None] + torch.arange(2)
            held, new = torch.tensor(histories), torch.tensor(extends)
            leaf.history_prefill = plan = leaf._plan_history_prefill(
                leaf._history_page_owners(
                    num_extends=2,
                    page_table_cpu=table.view(2, -1).int(),
                    extend_seq_lens_cpu=new,
                    extend_prefix_lens_cpu=held - new,
                )
            )
            assert len(plan.groups) == groups
            torch.manual_seed(301 + rank)
            q = torch.randn(rows, 8, 576, device="cuda", dtype=torch.bfloat16)
            row = torch.arange(rows, device="cuda")[:, None]
            offsets = torch.arange(2048, device="cuda")
            second = row >= extends[0]
            keys = torch.where(second, histories[1], histories[0])
            logical = (row + offsets * 97).remainder(keys) + histories[0] * second
            lengths = keys[:, 0].clamp_max(2048).int()
            slots = plan.slots[logical].int()
            slots.masked_fill_(offsets >= lengths[:, None], 1 << 20)
            if order == "sorted":
                slots = slots.sort(1).values
            slots.masked_fill_(offsets >= lengths[:, None], -1)
            window = (row + offsets[:512]).remainder(4096).int()
            window.masked_fill_(offsets[:512] >= 128, -1)
            window_lens = torch.full_like(lengths, 128)
            inputs = dict(
                q=q,
                layer=layer,
                token_to_kv_pool=Pool(),
                kv_seq_lens=keys[:, 0].int(),
                topk_slots=slots,
                topk_lens=lengths,
                max_seq_len=max(histories),
            )
            partial = prefill(
                q=q,
                kv_cache=cache[1],
                sparse_kv_cache=None,
                topk_slots=window,
                topk_lens=window_lens,
                max_seqlen_k=512,
                qk_nope_head_dim=leaf.qk_nope_head_dim,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                softmax_scale=layer.scaling,
                page_size=64,
                return_lse=True,
                slot_order=order,
            )
            pair = leaf.forward_row_shard_prefill_pair(
                q=q,
                token_to_kv_pool=Pool(),
                history=(0, slots, lengths, 64),
                window=(1, window, window_lens, 64),
                softmax_scale=layer.scaling,
                slot_order=order,
            )
            assert (pair is None) is (groups > 1)
            assert exchanged == ([] if pair is None else [rows])
            exchanged.clear()
            results = []
            for split in (False, True):
                leaf._row_shard_prefill = split
                results.append(
                    (
                        leaf.forward_sparse_prefill(**inputs),
                        leaf.forward_sparse_prefill(**inputs, local_partial=partial),
                    )
                )
                minimum = dsa._GFX950_ROW_SHARD_MIN_ROWS
                long = [rows] if groups == 1 else [n for n in extends if n >= minimum]
                assert exchanged == (long if split else [])
            if pair is not None:
                repeat = results[0][1].view(torch.uint8).flatten()
                assert torch.equal(pair.view(torch.uint8).flatten(), repeat)
            for local, split in zip(*results, strict=True):
                assert torch.equal(local.view(torch.uint8), split.view(torch.uint8))

        for order in ("selection", "sorted"):
            global_server_args_dict["dsa_slot_order"] = order
            if kvp:
                # Histories too long for one gather, then a request much
                # shorter than its neighbor; 8191 rows do not divide by 8.
                for case in (
                    ((49152, 49152), (5192, 3000), 2),
                    ((49152, 80), (8115, 76), 1),
                ):
                    leaf = _leaf(
                        rank, heads=64, group=group, dtype=torch.bfloat16, kvp=kvp
                    )
                    check_requests(order, *case)
            for rows in (8193, 8192, dsa._GFX950_ROW_SHARD_MIN_ROWS):
                # Both sides of DSA_KVP_HISTORY_TOKENS, which must not limit
                # the gather here.
                for keys in (65536, 196608) if kvp else (4096,):
                    leaf = _leaf(
                        rank, heads=64, group=group, dtype=torch.bfloat16, kvp=kvp
                    )
                    check(rows, order, keys)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("kvp", [False, True], ids=["replicated", "kvp"])
def test_gfx950_row_shard_prefill_bit_identity(tmp_path, kvp):
    from tokenspeed_kernel.platform import current_platform

    if torch.cuda.device_count() < 8 or not current_platform().is_cdna4:
        pytest.skip("needs 8 gfx950 GPUs")
    mp.spawn(
        _gfx950_worker,
        args=(f"file://{tmp_path / 'rendezvous'}", kvp),
        nprocs=8,
        join=True,
    )
