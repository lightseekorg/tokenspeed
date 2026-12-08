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

"""KPool selections split over attention-TP ranks (2 or 4 GPUs).

Every rank holds the same index cache and indexer queries. A prefill splits
its rows (each rank selects a strided share and the group all-gathers the
pool ids); a decode splits every row's index pages (each rank keeps its
pages' best candidates and the group merges them). Every rank must end with
the selection each row gets when one rank selects it whole: the same pools,
so the same FlatKV slots, but for pools tied at a row's threshold within
FP32 rounding, which the replicated selection already swaps between ranks. The prefill batch mixes a long cached prefix, a
short one, a cold prompt and graph padding rows; the decode runs eagerly and
as a replayed CUDA graph whose context lengths changed after capture.
"""

import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_TEST_DIR))
sys.path.insert(0, str(_TEST_DIR.parent))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=150, suite="runtime-4gpu", exclusive_group="process-groups")

_POOL, _PAGE, _KV_PAGE, _HEADS, _DIM, _TOPK_POOLS = 4, 16, 64, 32, 128, 512
_FP8_MAX = 448.0
_SCALE = _DIM**-0.5 * _HEADS**-0.5
# A long prefix (two 8192-pool scoring windows), a short one, a cold prompt.
_PREFIXES = [33_000, 3_000, 0]
_EXTENDS = [700, 300, 100]
# Rows past the live ones, as a padded prefill graph replay hands over.
_PADDING_ROWS = 7
# Decode: MTP verify rows over histories of several pages per rank, one
# that takes every pool, and one shorter than a page.
_Q_LEN = 4
_SEQ_LENS = [41_003, 9_001, 2_051, 37]
_REPLAY_SEQ_LENS = [7_777, 40_001, 100, 12_345]
_MAX_SEQ_LEN = 1 << 16


def _index_cache(
    num_pages: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    from tokenspeed_kernel.ops.kvcache.index_k_scale import (
        encode_index_k_scale,
        round_index_k_scale,
    )

    device = generator.device
    values = torch.randn(num_pages * _PAGE, _DIM, device=device, generator=generator)
    scales = round_index_k_scale(
        values.abs().amax(-1, keepdim=True).clamp(min=1e-4) / _FP8_MAX
    )
    quantized = (values / scales).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    cache = torch.zeros(num_pages, _PAGE * (_DIM + 4), dtype=torch.uint8, device=device)
    cache[:, : _PAGE * _DIM] = quantized.view(torch.uint8).view(num_pages, -1)
    cache[:, _PAGE * _DIM :] = (
        encode_index_k_scale(scales).contiguous().view(torch.uint8).view(num_pages, -1)
    )
    # Page-major rows, as the pool hands a layer's index plane over, and
    # the dequantized keys the reference scores.
    return cache.view(num_pages, _PAGE, _DIM + 4), quantized.float() * scales


def _batch(device: torch.device, rows: int, requests: int, max_len: int) -> dict:
    """The same random batch on every rank."""
    generator = torch.Generator(device=device).manual_seed(11)
    index_cols = max_len // _POOL // _PAGE + 1
    kv_cols = max_len // _KV_PAGE + 1
    num_pages = requests * index_cols
    cache, keys = _index_cache(num_pages, generator)
    return {
        "cache": cache,
        "keys": keys,
        "q": (
            torch.randn(rows, _HEADS, _DIM, device=device, generator=generator) * 0.3
        ).to(torch.bfloat16),
        # A column slice of a wider projection, as the indexer hands it over.
        "weights": torch.randn(
            rows, _HEADS + 128, device=device, generator=generator
        ).to(torch.bfloat16)[:, 128:],
        "index_table": torch.randperm(num_pages, device=device, generator=generator)
        .to(torch.int32)
        .view(requests, index_cols),
        "kv_table": torch.randperm(
            requests * kv_cols, device=device, generator=generator
        )
        .to(torch.int32)
        .view(requests, kv_cols),
    }


def _assert_selections_match(
    batch: dict,
    got: tuple[torch.Tensor, torch.Tensor],
    want: tuple[torch.Tensor, torch.Tensor],
    req_ids: list[int],
    causal_lens: list[int],
) -> None:
    """The selections agree row by row, but for pools tied at a row's threshold.

    A row's slots compare as a set (the radix selectors emit them in no fixed
    order). The scorers round a row's FP32 scores with its place in a tile,
    and the replicated selection already swaps pools whose scores tie a row's
    512th within rounding between ranks: every pool in one selection only
    must score within 1e-5 of that threshold in the reference.
    """
    from tokenspeed_kernel.numerics.torch.attention.kpool import kpool_scores

    assert torch.equal(got[1], want[1])
    for row, count in enumerate(got[1].tolist()):
        got_set = set(got[0][row, :count].tolist())
        want_set = set(want[0][row, :count].tolist())
        if got_set == want_set:
            continue
        request = req_ids[row]
        columns = {
            page: col for col, page in enumerate(batch["kv_table"][request].tolist())
        }
        swapped = {
            (columns[slot // _KV_PAGE] * _KV_PAGE + slot % _KV_PAGE) // _POOL
            for slot in got_set ^ want_set
        }
        pools = torch.arange(causal_lens[row] // _POOL, device=batch["keys"].device)
        pages = batch["index_table"][request, pools // _PAGE].to(torch.int64)
        scores = kpool_scores(
            batch["q"][row],
            batch["keys"][pages * _PAGE + pools % _PAGE],
            batch["weights"][row],
            _SCALE,
            apply_relu=True,
        )
        threshold = float(scores.sort(descending=True).values[_TOPK_POOLS - 1])
        for pool in swapped:
            assert abs(float(scores[pool]) - threshold) <= 1e-5 * abs(threshold)


def _check_prefill(device: torch.device, group: tuple[int, ...], rank: int) -> None:
    from tokenspeed_kernel.ops.attention.kpool import kpool_expand_pools

    from tokenspeed.runtime.layers.attention.kpool import (
        build_kpool_prefill_plan,
        build_kpool_row_share,
        select_kpool_prefill_pools,
        splits_prefill_rows,
    )

    batch = _batch(
        device,
        rows=sum(_EXTENDS) + _PADDING_ROWS,
        requests=len(_PREFIXES),
        max_len=max(p + e for p, e in zip(_PREFIXES, _EXTENDS)),
    )
    plan = build_kpool_prefill_plan(
        prefix_lens_cpu=torch.tensor(_PREFIXES),
        extend_lens_cpu=torch.tensor(_EXTENDS),
        index_block_table=batch["index_table"],
        request_slots=torch.arange(len(_PREFIXES), dtype=torch.int32),
        kpool=_POOL,
        index_rows_per_page=_PAGE,
        token_capacity=batch["q"].shape[0],
    )
    assert splits_prefill_rows(
        num_rows=plan.num_prefill_tokens,
        max_num_pools=plan.max_num_pools,
        topk_pools=_TOPK_POOLS,
        tp_size=len(group),
    )

    def select(share):
        pools = select_kpool_prefill_pools(
            batch["q"],
            batch["weights"],
            batch["cache"],
            batch["index_table"],
            plan=plan,
            share=share,
            tp_group=group,
            pool_size=_POOL,
            topk_pools=_TOPK_POOLS,
            softmax_scale=_SCALE,
            max_logits_bytes=64 << 20,
        )
        assert pools.shape == (batch["q"].shape[0], _TOPK_POOLS)
        return kpool_expand_pools(
            pools,
            plan.causal_lens,
            plan.req_ids,
            batch["kv_table"],
            pool_size=_POOL,
            kv_page_size=_KV_PAGE,
            append_tail=True,
            out=None,
            lens_out=None,
        )

    whole = select(None)
    split = select(build_kpool_row_share(plan, tp_size=len(group), tp_rank=rank))
    _assert_selections_match(
        batch, split, whole, plan.req_ids.tolist(), plan.causal_lens.tolist()
    )
    assert whole[1][-_PADDING_ROWS:].eq(0).all()


def _check_decode(device: torch.device, group: tuple[int, ...], rank: int) -> None:
    from tokenspeed_kernel.ops.attention.kpool import (
        kpool_decode_expand_pools,
        kpool_decode_topk,
    )

    from tokenspeed.runtime.layers.attention.kpool import (
        select_kpool_decode_pools_split,
        splits_decode_pages,
    )

    rows = len(_SEQ_LENS) * _Q_LEN
    assert splits_decode_pages(num_rows=rows, tp_size=len(group))
    batch = _batch(device, rows=rows, requests=len(_SEQ_LENS), max_len=_MAX_SEQ_LEN)
    seq_lens = torch.tensor(_SEQ_LENS, dtype=torch.int32, device=device)
    width = _TOPK_POOLS * _POOL + _POOL - 1
    slots = torch.empty((rows, width), dtype=torch.int32, device=device)
    lens = torch.empty(rows, dtype=torch.int32, device=device)

    def split() -> None:
        pool_ids = select_kpool_decode_pools_split(
            batch["q"],
            batch["weights"],
            batch["cache"],
            batch["index_table"],
            seq_lens,
            tp_group=group,
            tp_rank=rank,
            pool_size=_POOL,
            topk_pools=_TOPK_POOLS,
            softmax_scale=_SCALE,
            q_len_per_req=_Q_LEN,
            max_seq_len=_MAX_SEQ_LEN,
        )
        kpool_decode_expand_pools(
            pool_ids,
            seq_lens,
            batch["kv_table"],
            q_len_per_req=_Q_LEN,
            pool_size=_POOL,
            kv_page_size=_KV_PAGE,
            append_tail=True,
            out=slots,
            lens_out=lens,
        )

    def check() -> None:
        whole = kpool_decode_topk(
            batch["q"],
            batch["cache"],
            batch["weights"],
            seq_lens,
            batch["index_table"],
            batch["kv_table"],
            pool_size=_POOL,
            page_size=_PAGE,
            kv_page_size=_KV_PAGE,
            topk_pools=_TOPK_POOLS,
            softmax_scale=_SCALE,
            q_len_per_req=_Q_LEN,
            max_seq_len=_MAX_SEQ_LEN,
        )
        lens_by_request = seq_lens.tolist()
        _assert_selections_match(
            batch,
            (slots, lens),
            whole,
            [row // _Q_LEN for row in range(rows)],
            [
                lens_by_request[row // _Q_LEN] - (_Q_LEN - 1) + row % _Q_LEN
                for row in range(rows)
            ],
        )

    split()
    check()
    # Decode replays a captured graph, the all-gather included.
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        split()
    seq_lens.copy_(torch.tensor(_REPLAY_SEQ_LENS, dtype=torch.int32))
    graph.replay()
    torch.cuda.synchronize()
    check()


def _worker(rank: int, world: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import (
        set_global_backend,
    )
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )

    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        device_id=device,
        timeout=timedelta(seconds=120),
    )
    group = tuple(range(world))
    try:
        process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
        set_global_backend(AutoBackend())
        _check_prefill(device, group, rank)
        _check_decode(device, group, rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_split_selections_match_every_rank_selecting(tmp_path, world):
    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    rendezvous = f"file://{tmp_path / 'rendezvous'}"
    mp.spawn(_worker, args=(world, rendezvous), nprocs=world, join=True)
