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

"""KVP decode's owned top-k over real collectives, at Kimi-K3.1 geometry.

32 index heads of width 128, top-k 2048, 64-token index pages inside
128-token cache blocks, and 4-row verify windows at bs 1 and 16. About
70% of the longest request's blocks live on rank 0, and some requests are
shorter than the verify window.

Every rank's owned selection (:func:`select_owned_dsa_topk`, which exchanges
only scores) must hold the local slots of the selection merged on every
rank (:func:`select_dsa_topk`) as scheduler slots compacted to the rank's
local slots, for a BF16 index query and, where a candidate scorer takes
one, an FP8 query with its scales. Rows compare as sets: a scorer's
candidate order is unspecified, and the gfx950 one's follows its atomics.
The ranks' counts must add up to the selection's. Rider bytes riding the
score gather (as a records decode's query rides it) must leave the selection as it was and land as an
all-gather of every rank's rider lands. A forward's captured metadata build
and owned selection with its rider, replayed after the lengths, the table
and the rider change in place, must select what the eager merge selects
for the new batch and gather the new riders. All of it holds again on CDNA4
with the score gather pulling its input from an Iris pull exchange, and with
the scores merged by the Iris gather-merge, the rider riding it, at bs 16.
On NVIDIA with an owned-score region, bs 64 (256 rows) at four ranks
gathers only each rank's best scores and reads the ranks they cannot vouch
for in place, with the same selection, rider and replays; at two ranks those
best scores would be the whole top-k, so every score is gathered, and a
quarter of the top-k sent per rank runs the same path on two GPUs.
A logits budget that tiles the rows, the last tile one verify window, selects
and gathers the same.
"""

import sys
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, suite="runtime-2gpu", exclusive_group="process-groups")

_HEADS, _DIM, _TOPK, _PAGE, _BLOCK, _Q_LEN = 32, 128, 2048, 64, 128, 4
_COLUMNS = 512
# A rank's FP8 decode query row at KVP8: 12 heads of 576 bytes.
_RIDER = 12 * 576
# Spare tokens past each request's length, so in-place length edits stay
# inside the request's allocated blocks.
_GROWTH = _BLOCK


def _requests(bs: int, generator: torch.Generator) -> list[int]:
    # The longest request first (skewed ownership), then requests no longer
    # than the verify window, a window past a page edge, and one past topk.
    longest = _COLUMNS * _PAGE - 2 * _BLOCK
    special = [longest, 3, _Q_LEN, _PAGE + _Q_LEN, _TOPK + 3, 5 * _BLOCK]
    rest = torch.randint(
        _Q_LEN, 20000, (max(0, bs - len(special)),), generator=generator
    )
    return (special + rest.tolist())[:bs]


def _place_blocks(
    seq_lens: list[int], degree: int, generator: torch.Generator
) -> tuple[list[list[int]], int]:
    """Virtual blocks per request; block ``v`` lives on rank ``(v - 1) % degree``.

    About 70% of the first request's blocks come from rank 0's blocks.
    """
    counts = [-(-(length + _GROWTH) // _BLOCK) for length in seq_lens]
    per_rank = -(-sum(counts) // degree) + counts[0] + 8
    pools = []
    for rank in range(degree):
        owned = torch.arange(per_rank) * degree + rank + 1
        pools.append(owned[torch.randperm(per_rank, generator=generator)].tolist())
    placed = []
    for index, count in enumerate(counts):
        blocks = []
        for slot in range(count):
            if index == 0 and slot < count * 7 // 10:
                owner = 0
            else:
                live = [rank for rank in range(degree) if pools[rank]]
                owner = live[int(torch.randint(len(live), (1,), generator=generator))]
            blocks.append(pools[owner].pop())
        order = torch.randperm(count, generator=generator).tolist()
        placed.append([blocks[i] for i in order])
    return placed, degree * per_rank + 1


def _page_table(placed: list[list[int]]) -> torch.Tensor:
    # Two 64-token index pages per 128-token block; absent pages are 0.
    table = torch.zeros(len(placed), _COLUMNS, dtype=torch.int32)
    for row, blocks in enumerate(placed):
        pages = torch.tensor(blocks, dtype=torch.int32) * 2
        table[row, : 2 * len(blocks)] = torch.stack((pages, pages + 1), 1).flatten()
    return table


def _plane(keys, virtual_blocks, placement, device):
    """This rank's FP8 index-K plane of every virtual slot's key."""
    from tokenspeed_kernel.ops.kvcache.index_k_scale import (
        encode_index_k_scale,
        index_k_scale_ue8m0,
        round_index_k_scale,
    )
    from tokenspeed_kernel.ops.kvcache.triton import index_k_block_split_scatter
    from tokenspeed_kernel.ops.quantization import quantize_fp8

    from tokenspeed.runtime.layers.attention.dcp.placement import resolve_cache_slots

    local_blocks = -(-(virtual_blocks - 1) // len(placement.group)) + 1
    plane = torch.zeros(
        local_blocks * _BLOCK, _DIM + 4, dtype=torch.uint8, device=device
    )
    values, scales = quantize_fp8(
        keys, granularity="token_group", group_size=128, scale_encoding="float32"
    )
    if index_k_scale_ue8m0():
        # A Blackwell plane's keys quantize with the power-of-two scale its
        # UE8M0 word stores, as the index-K writes do.
        scales = round_index_k_scale(scales)
        values = (keys.float() / scales).clamp(-448, 448).to(values.dtype)
        scales = encode_index_k_scale(scales)
    slots, owned = resolve_cache_slots(
        torch.arange(keys.shape[0], device=device), placement
    )
    index_k_block_split_scatter(
        plane,
        values,
        scales,
        slots,
        page_size=_PAGE,
        head_dim=_DIM,
        group_size=128,
        write_mask=owned,
    )
    return plane


def _verify_rows(seq_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Request ids and causal lengths of every verify row, as the DSA layer
    derives them."""
    rows = seq_lens.numel() * _Q_LEN
    requests = torch.arange(rows, device=seq_lens.device, dtype=torch.int32) // _Q_LEN
    causal = (
        seq_lens[requests.long()]
        - (_Q_LEN - 1)
        + torch.arange(rows, device=seq_lens.device) % _Q_LEN
    )
    return requests, causal


def _index_queries(
    q: torch.Tensor, logits_dtype: torch.dtype
) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
    """The BF16 index query, and the FP8 one with its scales where a
    candidate scorer takes it."""
    from tokenspeed_kernel.ops.quantization import quantize_fp8
    from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    rows = q.shape[0]
    q_fp8, q_scales = quantize_fp8(
        q.view(rows, -1), granularity="token_group", group_size=_DIM
    )
    try:
        select_kernel(
            "attention",
            "dsa_index_candidates",
            format_signature(
                q=dense_tensor_format(torch.float8_e4m3fn),
                weights=dense_tensor_format(torch.bfloat16),
            ),
            traits={
                "logits_dtype": logits_dtype,
                "index_heads": _HEADS,
                "head_dim": _DIM,
                "page_size": _PAGE,
                "index_k_layout": "packed",
            },
        )
    except NoKernelFoundError:
        return [(q, None)]
    return [(q, None), (q_fp8.view(rows, _HEADS, _DIM), q_scales)]


def _assert_same_rows(slots: torch.Tensor, expected: torch.Tensor) -> None:
    """Equal slot sets per row, -1 padding included."""
    torch.testing.assert_close(
        slots.sort(dim=1).values, expected.sort(dim=1).values, rtol=0, atol=0
    )


def _worker(
    rank,
    degree,
    rendezvous,
    pull_exchange,
    topk_merge,
    owned_topm,
    logits_dtype,
    topm_sent=None,
):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    # Runtime imports may initialize CUDA, so select the rank's device first.
    from tokenspeed_kernel.ops.attention.dsa.triton import local_topk_to_global_slots

    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.comm_ops import prepare_small_exchange
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.layers.attention.dcp.comm import token_major_query_heads
    from tokenspeed.runtime.layers.attention.dcp.indexer import (
        build_dcp_index_metadata,
        owned_dsa_topk_fits,
        select_dsa_topk,
        select_owned_dsa_topk,
        takes_owned_topm,
    )
    from tokenspeed.runtime.layers.attention.dcp.placement import (
        CachePlacement,
        compact_owned_cache_slots,
    )
    from tokenspeed.runtime.utils.cuda_stream import StreamFork

    if topm_sent is not None:
        from tokenspeed.runtime.layers.attention.dcp import indexer

        # A smaller send than the runtime's, so two ranks take the top-m path.
        indexer._owned_topm_sent = lambda topk, ranks: topm_sent

    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=degree,
        device_id=device,
        timeout=timedelta(seconds=300),
    )
    graph = None
    try:
        group = tuple(range(degree))
        coordination = dist.new_group(backend="gloo", timeout=timedelta(seconds=300))
        process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
        process_group_manager.register_process_group("gloo", group, coordination)
        backend = AutoBackend()
        backend.configure(use_pynccl=False)
        set_global_backend(backend)
        exchange = None
        if pull_exchange:
            # The score gather then pulls its input where the scorer wrote it.
            from tokenspeed_kernel.ops.communication._iris import (
                IrisGroup,
                get_or_create_context,
            )
            from tokenspeed_kernel.ops.communication._iris.kimi_k3.topk_merge import (
                IrisTopkGatherMerge,
            )
            from tokenspeed_kernel.ops.communication._iris.pull_exchange import (
                IrisPullExchange,
            )

            peers = IrisGroup(
                get_or_create_context(heap_size=1 << 28),
                dist.group.WORLD,
                rank,
                device,
            )
            exchange = IrisPullExchange(peers, 16 * _Q_LEN * (_TOPK * 4 + _RIDER))
            merge = (
                IrisTopkGatherMerge(peers, 16 * _Q_LEN, _RIDER) if topk_merge else None
            )
            peers.finish_prepare()
            backend.iris.install_pull_exchange(group, exchange)
            if merge is not None:
                backend.iris.install_topk_merge(group, merge)
        if owned_topm:
            from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map

            # The one-hop exchange, with a region for 256 rows' scores.
            gather_fabric_map()
            assert prepare_small_exchange(
                group, 1 << 20, 8 << 20, 64 * _Q_LEN * _TOPK * 4, 60 * 10**9
            )
        kwargs = dict(
            page_size=_PAGE,
            topk=_TOPK,
            softmax_scale=0.1,
            initial_tokens=0,
            local_tokens=0,
        )

        def metadata_of(
            q, weights, plane, table, seq_lens, placement, max_logits_bytes=None
        ):
            requests, causal = _verify_rows(seq_lens)
            return build_dcp_index_metadata(
                q,
                weights,
                plane,
                table,
                requests,
                causal,
                placement=placement,
                page_size=_PAGE,
                topk=_TOPK,
                query_group_size=_Q_LEN,
                logits_dtype=logits_dtype,
                max_logits_bytes=max_logits_bytes,
            )

        def merged(q, q_scales, weights, plane, table, seq_lens, placement):
            """The selection merged on every rank, its scheduler slots
            compacted to this rank's local slots, and its lengths."""
            metadata = metadata_of(q, weights, plane, table, seq_lens, placement)
            offsets, _ = select_dsa_topk(
                q,
                weights,
                plane,
                metadata,
                row_owner=False,
                max_logits_bytes=None,
                q_scales=q_scales,
                **kwargs,
            )
            slots, lens = local_topk_to_global_slots(
                local_topk_offsets=offsets,
                block_table=table,
                block_size=_PAGE,
                q_len_per_req=_Q_LEN,
            )
            return compact_owned_cache_slots(slots, lens, placement), lens

        def rider_of(rows):
            """This rank's rider bytes, distinct per rank and row."""
            pattern = torch.arange(rows * _RIDER, device=device) * (2 * rank + 3)
            return pattern.to(torch.uint8).view(rows, _RIDER)

        def gathered_riders(rider):
            riders = rider.new_empty((degree, *rider.shape))
            dist.all_gather_into_tensor(riders, rider)
            return riders

        for bs in (1, 16, 64) if owned_topm else (1, 16):
            # Every rank derives the same batch from the seed.
            generator = torch.Generator().manual_seed(6100 + 13 * bs)
            seq_list = _requests(bs, generator)
            placed, virtual_blocks = _place_blocks(seq_list, degree, generator)
            table = _page_table(placed).to(device)
            seq_lens = torch.tensor(seq_list, dtype=torch.int32, device=device)
            rows = bs * _Q_LEN
            # The best-scores leaves take FP32 scores only.
            two_ranks_send_all = degree == 2 and topm_sent is None
            assert takes_owned_topm(rows, _TOPK, group, logits_dtype) == (
                owned_topm
                and bs == 64
                and logits_dtype == torch.float32
                and not two_ranks_send_all
            )
            # Seeded, so a failure reproduces; rank 0's draw is broadcast.
            torch.manual_seed(6900 + 1000 * degree + 13 * bs)
            keys = torch.randn(
                virtual_blocks * _BLOCK, _DIM, device=device, dtype=torch.bfloat16
            )
            q = torch.randn(rows, _HEADS, _DIM, device=device, dtype=torch.bfloat16)
            weights = torch.randn(rows, _HEADS, device=device, dtype=torch.bfloat16)
            for tensor in (keys, q, weights):
                dist.broadcast(tensor, 0)
            if logits_dtype == torch.bfloat16:
                # Keep a strict gap at K. Independent local top-k launches
                # can return tied BF16 candidates in different orders.
                q.abs_()
                weights.abs_()
                keys.abs_()
                keys.view(-1, _PAGE, _DIM)[table[:, _TOPK // _PAGE :]] = -1
            placement = CachePlacement(_BLOCK, virtual_blocks, group, rank)
            plane = _plane(keys, virtual_blocks, placement, device)
            del keys
            queries = _index_queries(q, logits_dtype)
            for query, scales in queries:
                metadata = metadata_of(
                    query, weights, plane, table, seq_lens, placement
                )
                assert owned_dsa_topk_fits(
                    rows,
                    metadata,
                    page_size=_PAGE,
                    topk=_TOPK,
                    rider_bytes=rows * _RIDER,
                )
                out = torch.full((rows, _TOPK), 7, dtype=torch.int32, device=device)
                lens_out = torch.full((rows,), 7, dtype=torch.int32, device=device)
                owned, counts, _ = select_owned_dsa_topk(
                    query,
                    weights,
                    plane,
                    metadata=metadata,
                    rider=None,
                    rider_fork=None,
                    q_scales=scales,
                    out=out,
                    lens_out=lens_out,
                    **kwargs,
                )
                (expected, expected_counts), lens = merged(
                    query, scales, weights, plane, table, seq_lens, placement
                )

                _assert_same_rows(owned, expected)
                torch.testing.assert_close(counts, expected_counts, rtol=0, atol=0)
                # The ranks' shares partition the selection.
                total = counts.clone()
                dist.all_reduce(total)
                torch.testing.assert_close(total, lens, rtol=0, atol=0)

                # Bytes riding the score gather land as an all-gather would
                # land them, and leave the selection as it was, even while
                # another stream still writes them until the selection waits.
                rider = rider_of(rows)
                late = torch.zeros_like(rider)
                fork = StreamFork(torch.cuda.Stream())
                with fork.scope(enable=True):
                    with fork.branch():
                        torch.cuda._sleep(1 << 24)
                        late.copy_(rider)
                    # Selection must join before reading the rider, not at scope exit.
                    with patch.object(fork, "join", wraps=fork.join) as join:
                        ridden, ridden_counts, gathered = select_owned_dsa_topk(
                            query,
                            weights,
                            plane,
                            metadata=metadata,
                            q_scales=scales,
                            rider=late,
                            rider_fork=fork,
                            out=torch.empty_like(out),
                            lens_out=torch.empty_like(lens_out),
                            **kwargs,
                        )
                        join.assert_called_once_with()
                _assert_same_rows(ridden, expected)
                torch.testing.assert_close(ridden_counts, counts, rtol=0, atol=0)
                assert torch.equal(gathered, gathered_riders(rider))
                if bs == 1:
                    continue

                # A logits budget that tiles the rows, the last tile one verify window.
                width = metadata.local_page_table.shape[1] * _PAGE
                tiled = metadata_of(
                    query,
                    weights,
                    plane,
                    table,
                    seq_lens,
                    placement,
                    max_logits_bytes=(rows - _Q_LEN) * width * logits_dtype.itemsize,
                )
                assert len(tiled.candidate_plans) == 2
                assert tiled.tile_rows == rows - _Q_LEN
                assert owned_dsa_topk_fits(
                    rows, tiled, page_size=_PAGE, topk=_TOPK, rider_bytes=rows * _RIDER
                )
                tiled_owned, tiled_counts, tiled_gathered = select_owned_dsa_topk(
                    query,
                    weights,
                    plane,
                    metadata=tiled,
                    q_scales=scales,
                    rider=rider,
                    rider_fork=None,
                    out=torch.empty_like(out),
                    lens_out=torch.empty_like(lens_out),
                    **kwargs,
                )
                _assert_same_rows(tiled_owned, expected)
                torch.testing.assert_close(tiled_counts, counts, rtol=0, atol=0)
                assert torch.equal(tiled_gathered, gathered_riders(rider))

        # Capture a forward's build and owned selection at the last bs, as a
        # decode graph holds them, its rider riding along, and replay it
        # for other batches and riders.
        query, scales = queries[-1]
        out = torch.empty((rows, _TOPK), dtype=torch.int32, device=device)
        lens_out = torch.empty(rows, dtype=torch.int32, device=device)
        rider = rider_of(rows)

        def step():
            return select_owned_dsa_topk(
                query,
                weights,
                plane,
                metadata=metadata_of(query, weights, plane, table, seq_lens, placement),
                q_scales=scales,
                rider=rider,
                rider_fork=None,
                out=out,
                lens_out=lens_out,
                **kwargs,
            )[2]

        for _ in range(2):
            step()
            # Peers read each rank's owned scores until they move on, as the value exchange ensures in a forward.
            torch.cuda.synchronize()
            dist.barrier(group=coordination)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
            gathered = step()
        original = seq_lens.clone()
        for edit in ("lengths", "rows"):
            delta = torch.randint(
                -5, _GROWTH, (bs,), generator=generator, dtype=torch.int32
            )
            seq_lens.copy_((original + delta.to(device)).clamp_min(1))
            if edit == "rows":
                # Rows now pair with other requests' pages and lengths.
                table.copy_(table.roll(1, 0))
                seq_lens.copy_(seq_lens.roll(1, 0))
            rider.copy_(rider.roll(1, 0))
            torch.cuda.synchronize()
            dist.barrier(group=coordination)
            graph.replay()
            (expected, expected_counts), _ = merged(
                query, scales, weights, plane, table, seq_lens, placement
            )
            _assert_same_rows(out, expected)
            torch.testing.assert_close(lens_out, expected_counts, rtol=0, atol=0)
            expected_rider = gathered_riders(rider)
            assert torch.equal(gathered, expected_rider)
            if owned_topm:
                heads = gathered.view(degree, rows, 12, 576)
                query_heads = token_major_query_heads(heads, degree * 12)
                assert query_heads.data_ptr() == gathered.data_ptr()
                assert torch.equal(
                    query_heads.view(rows, degree, _RIDER),
                    expected_rider.transpose(0, 1),
                )
        graph.reset()
        graph = None
        torch.cuda.synchronize()
        dist.barrier(group=coordination)
        # The bs 1 rider gathers ran through the pull exchange, and the bs 16
        # owned selections through the gather-merge where it is installed and
        # its ranks' packets hold the top-k. Fewer ranks, two here, keep the
        # gathered selection, which the checks above compared all the same.
        assert exchange is None or int(exchange.state[0]) > 0
        if topk_merge:
            merges = IrisTopkGatherMerge.packets_cover_topk(degree, _TOPK)
            assert (int(merge.calls[0]) > 0) == merges
    finally:
        # NCCL shutdown waits for communicators retained by captured graphs.
        if graph is not None:
            graph.reset()
        dist.destroy_process_group()


# NCCL at two and four ranks, with and without the owned-score region, the
# pull exchange at two and at K3.1's eight, then the gather-merge beside it,
# which two ranks install but do not take.
@pytest.mark.parametrize(
    "degree,pull_exchange,topk_merge,owned_topm,logits_dtype",
    [
        (2, False, False, False, torch.float32),
        (2, False, False, False, torch.bfloat16),
        (4, False, False, False, torch.float32),
        (2, False, False, True, torch.float32),
        (2, False, False, True, torch.bfloat16),
        (4, False, False, True, torch.float32),
        (2, True, False, False, torch.float32),
        (8, True, False, False, torch.float32),
        (2, True, True, False, torch.float32),
        (8, True, True, False, torch.float32),
    ],
)
def test_owned_decode_topk_is_each_ranks_share_of_the_merge(
    tmp_path, degree, pull_exchange, topk_merge, owned_topm, logits_dtype
):
    from tokenspeed_kernel.platform import ArchVersion, current_platform

    if not torch.cuda.is_available() or torch.cuda.device_count() < degree:
        pytest.skip(f"requires {degree} GPUs")
    platform = current_platform()
    if logits_dtype == torch.bfloat16 and not platform.is_blackwell:
        pytest.skip("BF16 indexer logits require Blackwell")
    if pull_exchange and not platform.is_cdna4:
        pytest.skip("Iris pull exchanges run on CDNA4")
    if owned_topm and not platform.is_nvidia:
        pytest.skip("owned-score regions belong to the NVIDIA one-hop exchange")
    if not platform.is_cdna4 and not (
        platform.is_nvidia
        and ArchVersion(10, 0) <= platform.arch_version <= ArchVersion(10, 7)
    ):
        pytest.skip("the owned selection runs on CDNA4, SM100, SM103, and SM107")
    mp.spawn(
        _worker,
        args=(
            degree,
            f"file://{tmp_path / 'rendezvous'}",
            pull_exchange,
            topk_merge,
            owned_topm,
            logits_dtype,
        ),
        nprocs=degree,
        join=True,
    )


def test_two_ranks_reach_the_owned_topm_wiring_with_a_smaller_send(tmp_path):
    """Two ranks' best scores are the whole top-k, so the runtime gathers every score;
    a quarter of it sent per rank runs the owned-score region, the rider gather, the
    in-place peer reads and the graph replay on two GPUs."""
    from tokenspeed_kernel.platform import ArchVersion, current_platform

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires 2 GPUs")
    platform = current_platform()
    if not (
        platform.is_nvidia
        and ArchVersion(10, 0) <= platform.arch_version <= ArchVersion(10, 7)
    ):
        pytest.skip("owned-score regions run on SM100, SM103, and SM107")
    mp.spawn(
        _worker,
        args=(
            2,
            f"file://{tmp_path / 'rendezvous'}",
            False,
            False,
            True,
            torch.float32,
            _TOPK // 4,
        ),
        nprocs=2,
        join=True,
    )
