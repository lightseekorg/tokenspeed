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

"""Run with torchrun on 2, 4 or 8 GPUs with tokenspeed-kernel/test on PYTHONPATH."""

import os
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist


def capture(forward, group):
    forward()
    torch.cuda.synchronize()
    dist.barrier(group=group)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = forward()
    return graph, result


def check(group, device):
    from tokenspeed_kernel.ops.attention.dsa.cute_dsl import (
        create_multicast_selection,
        multicast_selection_supported,
    )
    from tokenspeed_kernel.ops.communication.cute_dsl import create_ll_exchange_state
    from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map

    rank = group.rank()
    gather_fabric_map()
    state = create_ll_exchange_state(
        group,
        device,
        cap_bytes=16,
        float_cap_bytes=8 << 20,
        score_cap_bytes=0,
        timeout_ns=30_000_000_000,
        eligible=True,
    )
    assert state is not None
    # Even with a working float exchange, every rank must have a usable layer.
    geometry = dict(index_heads=32, head_dim=128, topk=2048)
    eligible = multicast_selection_supported(
        **geometry, logits_dtype=torch.float32 if rank == 0 else torch.bfloat16
    )
    assert create_multicast_selection(group, state, eligible=eligible) is None
    assert multicast_selection_supported(**geometry, logits_dtype=torch.bfloat16)
    # One rank without a multicast mapping must disable the path for everyone.
    multicast_ptr = 0 if rank == 0 else state.float_multicast_ptr
    with patch.object(state, "float_multicast_ptr", multicast_ptr):
        assert create_multicast_selection(group, state, eligible=True) is None
    selection = create_multicast_selection(group, state, eligible=True)
    assert selection is not None
    torch.manual_seed(710 + rank)
    # Replay different grids against the same two mailbox parities and clock.
    replays = [
        _capture_case(group, device, selection, rows, q_len, heads)
        for rows, q_len, heads in ((96, 6, 24), (13, 1, 12), (32, 8, 48))
    ]
    for case in ("random", "ties", "zeros", "short", "uneven"):
        for replay in replays:
            replay(case)


def _capture_case(group, device, selection, rows, q_len, heads):
    from tokenspeed_kernel.ops.attention.dsa import (
        DSAIndexCandidatePages,
        plan_dsa_decode_index_candidates,
    )
    from tokenspeed_kernel.ops.attention.dsa._cute_dsl.multicast_owned_topk import (
        PAGE,
        TOPK,
    )
    from tokenspeed_kernel.ops.attention.dsa._cute_dsl.owned_selection import (
        cute_dsl_select_owned_from_gathered,
    )
    from tokenspeed_kernel.ops.attention.dsa._triton.index_candidates import (
        _gather_candidates,
        gather_index_candidates,
    )
    from tokenspeed_kernel.ops.communication.cute_dsl import (
        cute_dsl_ll_all_gather_floats,
    )
    from tokenspeed_kernel.selection import kernel_override
    from utils import assert_no_cute_compile, assert_no_triton_compile

    ranks, rank = group.size(), group.rank()
    width = 160 * 1024 // ranks
    logits = torch.randn(rows, width, device=device, dtype=torch.bfloat16)
    starts = torch.zeros(rows, device=device, dtype=torch.int32)
    lengths = torch.full_like(starts, width)
    row_ids = torch.arange(rows, device=device, dtype=torch.int32)
    requests = row_ids // q_len
    pages = torch.arange(width // PAGE, device=device, dtype=torch.int32)
    table = starts.new_full((rows // q_len, width // PAGE * ranks), -1)
    # Non-contiguous physical pages, with a distinct mapping per request.
    table[:, rank::ranks] = (
        torch.rand(rows // q_len, pages.numel(), device=device).argsort(dim=1).int() + 1
    )
    physical = table[requests.long(), rank::ranks].contiguous()
    inverse = physical.argsort(dim=1)
    positions = (pages * ranks + rank).expand(rows, -1).contiguous()
    gathered = logits.new_empty((ranks, rows, TOPK))
    query = torch.randint(255, (rows, heads * 576), device=device, dtype=torch.uint8)
    expected_query = query.new_empty((ranks, rows, query.shape[1]))
    dist.all_gather_into_tensor(expected_query.flatten(0, 1), query)

    config = dict(
        page_size=PAGE, topk=TOPK, logits_dtype=logits.dtype, index_k_format="mxfp4"
    )
    q = query.new_zeros((rows, 32, 64))
    scales = starts.new_full(q.shape[:2], 0x7F7F7F7F)
    weights = logits.new_ones(q.shape[:2])
    cache = query.new_zeros((width + PAGE, 68))
    plan = plan_dsa_decode_index_candidates(
        q,
        weights,
        cache,
        DSAIndexCandidatePages(None, physical, inverse.int(), lengths[:, None], q_len),
        **config,
    )
    assert selection.supports(q, scales, plan, query, **config)
    for mode, name in (
        (plan.kernel_plan.mode, plan.kernel_plan.spec.name),
        ("dsa_select_owned_candidates", "cute_dsl_dsa_select_owned_candidates"),
    ):
        with kernel_override("attention", mode, name):
            assert not selection.supports(q, scales, plan, query, **config)
    unaligned = query.new_empty((rows, query.shape[1] - 4))
    assert not selection.supports(q, scales, plan, unaligned, **config)

    # Warm a different batch, larger than the multicast mailbox. Both MQA
    # grids must then launch without compiling on the first eligible batch.
    copies = selection.max_rows // rows + 1
    warm_plan = plan_dsa_decode_index_candidates(
        q.repeat(copies, 1, 1),
        weights.repeat(copies, 1),
        cache,
        DSAIndexCandidatePages(
            None,
            physical.repeat(copies, 1),
            inverse.int().repeat(copies, 1),
            lengths.repeat(copies)[:, None],
            q_len,
        ),
        **config,
    )
    selection.warmup(warm_plan)
    with assert_no_cute_compile():
        for overlap in (True, False):
            slots, lens = starts.new_empty((rows, TOPK)), torch.empty_like(lengths)
            selection.score_and_select(
                q, scales, weights, cache, 1.0, plan, slots, lens, query_overlap=overlap
            )
            dist.all_reduce(lens)
            assert (lens == TOPK).all()

    def select(scores, positions):
        cute_dsl_ll_all_gather_floats(selection.exchange, scores, gathered)
        return cute_dsl_select_owned_from_gathered(
            gathered,
            positions,
            table,
            requests,
            rank=rank,
            topk=TOPK,
            page_size=PAGE,
            out=torch.empty_like(positions),
            lens_out=torch.empty_like(lengths),
        )

    def fused():
        out, counts = starts.new_empty((rows, TOPK)), torch.empty_like(lengths)
        query_heads = selection.gather_query(query)
        candidates = selection.select(logits, lengths, physical, starts, out, counts)
        return candidates, out, counts, query_heads

    graph, (candidates, out, counts, query_heads) = capture(fused, group)
    # GVR may reorder tied candidates between launches. Reconstruct the
    # scores for this exact emission before comparing the ordered slots.
    columns = torch.arange(width, device=device)

    # Keep the captured inputs alive while other graphs use the same mailbox.
    def replay(case, _keep_alive=fused):
        logits.normal_()
        query_heads.zero_()
        if case == "ties":
            logits.round_()
        elif case == "zeros":
            logits.zero_()
            logits[:, ::2] = -0.0
        elif case == "short":
            pattern = [0, 1, 63, 64, 65, 511, 512, 513, 2047, 2048, 2049, width]
            lengths.copy_(starts.new_tensor(pattern)[row_ids % len(pattern)])
            logits.masked_fill_(columns[None] >= lengths[:, None], torch.nan)
        elif case == "uneven":
            # Rotate the long shard across rows so no sender is always first.
            lengths.copy_(torch.where(row_ids % ranks == rank, width, 1))
            logits.masked_fill_(columns[None] >= lengths[:, None], torch.nan)
        for _ in range(3):
            graph.replay()
        assert torch.equal(query_heads, expected_query)
        valid = candidates >= 0
        assert (
            (candidates == -1) | ((candidates >= PAGE) & (candidates < width + PAGE))
        ).all()
        local = inverse.gather(1, (candidates // PAGE - 1).clamp_min(0).long())
        offsets = local * PAGE + candidates % PAGE
        pos = ((local.int() * ranks + rank) * PAGE + candidates % PAGE).masked_fill(
            ~valid, -1
        )
        ordered = pos.sort().values
        assert not ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()
        assert torch.equal(valid.sum(1), lengths.clamp_max(TOPK))
        assert not (valid & (offsets >= lengths[:, None])).any()
        scores = logits.gather(1, offsets.long()).masked_fill(~valid, -torch.inf)
        expected = logits.masked_fill(columns[None] >= lengths[:, None], -torch.inf)
        assert torch.equal(
            scores.sort(descending=True).values, expected.topk(TOPK).values
        )
        # The first mixed batch needs both the decode gather and the selector.
        causal = lengths.clone()
        dist.all_reduce(causal)
        with assert_no_triton_compile(_gather_candidates), assert_no_cute_compile():
            logical, local = gather_index_candidates(
                offsets.int().masked_fill_(~valid, -1),
                logits,
                positions,
                PAGE,
                lengths=lengths,
                global_lengths=causal,
                scores_out=torch.empty_like(scores),
            )
            ref_out, ref_counts = select(local, logical)
        assert torch.equal(logical, pos)
        assert torch.equal(
            local, scores.masked_fill(valid & (causal[:, None] <= TOPK), 0)
        )
        assert torch.equal(out, ref_out) and torch.equal(counts, ref_counts), case
        assert selection.ctrl[1].item() == 0
        assert (selection.buffer[:-16] == 255).all()
        dist.barrier(group=group)

    return replay


@pytest.mark.skipif(
    os.getenv("WORLD_SIZE") not in ("2", "4", "8"), reason="requires 2, 4 or 8 ranks"
)
def test_dsa_multicast():
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        group = dist.new_group(backend="gloo")
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
            check(group, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    test_dsa_multicast()
