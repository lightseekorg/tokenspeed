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

"""Four SM103 GPUs: torchrun --standalone --nproc-per-node=4 test_dsa_multicast.py."""

import os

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
    from tokenspeed_kernel.ops.attention.dsa._cute_dsl.multicast import (
        PAGE,
        RANKS,
        ROWS,
        TOPK,
    )
    from tokenspeed_kernel.ops.attention.dsa._cute_dsl.owned_selection import (
        cute_dsl_select_owned_from_gathered,
    )
    from tokenspeed_kernel.ops.attention.dsa.cute_dsl import create_multicast_selection
    from tokenspeed_kernel.ops.communication.cute_dsl import (
        create_ll_exchange_state,
        cute_dsl_ll_all_gather_floats,
    )
    from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map

    WIDTH = 160 * 1024 // RANKS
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
    os.environ["TOKENSPEED_DSA_MULTICAST"] = str(int(rank != 0))
    assert create_multicast_selection(group, state) is None
    os.environ["TOKENSPEED_DSA_MULTICAST"] = "1"
    selection = create_multicast_selection(group, state)
    assert selection is not None
    torch.manual_seed(710 + rank)
    logits = torch.randn(ROWS, WIDTH, device=device, dtype=torch.bfloat16)
    starts = torch.zeros(ROWS, device=device, dtype=torch.int32)
    lengths = torch.full_like(starts, WIDTH)
    requests = torch.arange(ROWS, device=device, dtype=torch.int32) // 6
    pages = torch.arange(WIDTH // PAGE, device=device, dtype=torch.int32)
    table = starts.new_full((ROWS // 6, WIDTH // PAGE * RANKS), -1)
    # Non-contiguous physical pages, with a distinct mapping per request.
    table[:, rank::RANKS] = (
        torch.rand(ROWS // 6, pages.numel(), device=device).argsort(dim=1).int() + 1
    )
    physical = table[requests.long(), rank::RANKS].contiguous()
    inverse = physical.argsort(dim=1)
    gathered = logits.new_empty((RANKS, ROWS, TOPK))

    def select(scores, positions):
        cute_dsl_ll_all_gather_floats(state, scores, gathered)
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
        out, counts = starts.new_empty((ROWS, TOPK)), torch.empty_like(lengths)
        candidates = selection.select(logits, lengths, physical, starts, out, counts)
        return candidates, out, counts

    graph, (candidates, out, counts) = capture(fused, group)
    # GVR may reorder tied candidates between launches. Reconstruct the
    # scores for this exact emission before comparing the ordered slots.
    columns = torch.arange(WIDTH, device=device)
    for case in ("random", "ties", "zeros", "short", "uneven"):
        logits.normal_()
        if case == "ties":
            logits.round_()
        elif case == "zeros":
            logits.zero_()
            logits[:, ::2] = -0.0
        elif case == "short":
            lengths.copy_(
                starts.new_tensor(
                    [0, 1, 63, 64, 65, 511, 512, 513, 2047, 2048, 2049, WIDTH]
                ).repeat(8)
            )
            logits.masked_fill_(columns[None] >= lengths[:, None], torch.nan)
        elif case == "uneven":
            # Rotate the long shard across rows so no sender is always first.
            lengths.copy_(starts.new_tensor([0, 1, 2048, WIDTH]).roll(rank).repeat(24))
            logits.masked_fill_(columns[None] >= lengths[:, None], torch.nan)
        for _ in range(3):
            graph.replay()
        valid = candidates >= 0
        assert (
            (candidates == -1) | ((candidates >= PAGE) & (candidates < WIDTH + PAGE))
        ).all()
        local = inverse.gather(1, (candidates // PAGE - 1).clamp_min(0).long())
        offsets = local * PAGE + candidates % PAGE
        pos = ((local.int() * RANKS + rank) * PAGE + candidates % PAGE).masked_fill(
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
        ref_out, ref_counts = select(scores, pos)
        assert torch.equal(out, ref_out) and torch.equal(counts, ref_counts), case
        assert selection.ctrl[1].item() == 0
        assert (selection.buffer[:-16] == 255).all()
        dist.barrier(group=group)


@pytest.mark.skipif(
    os.getenv("WORLD_SIZE") != "4", reason="requires torchrun with four ranks"
)
def test_dsa_multicast():
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    previous = os.environ.get("TOKENSPEED_DSA_MULTICAST")
    try:
        group = dist.new_group(backend="gloo")
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
            check(group, device)
    finally:
        if previous is None:
            os.environ.pop("TOKENSPEED_DSA_MULTICAST", None)
        else:
            os.environ["TOKENSPEED_DSA_MULTICAST"] = previous
        dist.destroy_process_group()


if __name__ == "__main__":
    test_dsa_multicast()
