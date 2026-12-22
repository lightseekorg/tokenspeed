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

"""Compare GVR through owned slots on four GPUs, excluding MQA and MLA."""

import os
from statistics import median

import torch
import torch.distributed as dist
from lamport import PAGE, RANK_BYTES, RANKS, ROWS, TOPK, compile_kernels
from tokenspeed_kernel.ops.attention.dsa._cute_dsl.owned_selection import (
    cute_dsl_select_owned_from_gathered,
)
from tokenspeed_kernel.ops.attention.dsa.cute_dsl import _gvr_host, gvr_workspace
from tokenspeed_kernel.ops.attention.dsa.deep_gemm import _select_dcp_index_candidates
from tokenspeed_kernel.ops.communication.cute_dsl import (
    create_ll_exchange_state,
    cute_dsl_ll_all_gather_floats,
)
from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map
from tokenspeed_kernel.platform import pdl_enabled

WIDTH = 160 * 1024 // RANKS


def capture(forward, group):
    forward()
    torch.cuda.synchronize()
    dist.barrier(group=group)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = forward()
    return graph, result


def measure(graph, group):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(8):
        graph.replay()
    start.record()
    for _ in range(160):
        graph.replay()
    end.record()
    end.synchronize()
    us = torch.tensor(start.elapsed_time(end) * 1000 / 160, dtype=torch.float64)
    dist.all_reduce(us, op=dist.ReduceOp.MAX, group=group)
    return us.item()


def bench(group, device):
    if group.size() != RANKS or not pdl_enabled():
        raise RuntimeError("Requires four ranks and PDL")
    rank = group.rank()
    gather_fabric_map()
    state = create_ll_exchange_state(
        group,
        device,
        cap_bytes=16,
        float_cap_bytes=RANK_BYTES,
        score_cap_bytes=0,
        timeout_ns=30_000_000_000,
        eligible=True,
    )
    if (
        not state
        or not state.float_multicast_ptr
        or state.float_cap_bytes != RANK_BYTES
    ):
        raise RuntimeError(
            "Requires symmetric multicast with one score matrix per rank"
        )
    send, receive = compile_kernels(device)
    workspace = _gvr_host.kernel_view(gvr_workspace(device))
    torch.manual_seed(710 + rank)
    logits = torch.randn(ROWS, WIDTH, device=device, dtype=torch.bfloat16)
    starts = torch.zeros(ROWS, device=device, dtype=torch.int32)
    lengths = torch.full_like(starts, WIDTH)
    requests = torch.arange(ROWS, device=device, dtype=torch.int32) // 6
    pages = torch.arange(WIDTH // PAGE, device=device, dtype=torch.int32)
    virtual = (pages * RANKS + rank).expand(ROWS, -1).contiguous()
    table = starts.new_full((ROWS // 6, WIDTH // PAGE * RANKS), -1)
    table[:, rank::RANKS] = pages + 1
    local = logits.new_empty((ROWS, TOPK))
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

    def baseline():
        positions, scores = _select_dcp_index_candidates(
            logits,
            virtual,
            lengths,
            lengths,
            topk=TOPK,
            page_size=PAGE,
            initial_tokens=0,
            local_tokens=0,
            scores_out=local,
        )
        return positions, *select(scores, positions)

    def fused():
        positions = starts.new_empty((ROWS, TOPK))
        out, counts = torch.empty_like(positions), torch.empty_like(lengths)
        ctrl = state.float_ctrl.data_ptr()
        send(
            logits,
            lengths,
            positions,
            virtual,
            state.float_multicast_ptr + rank * RANK_BYTES,
            ctrl,
            workspace,
            starts,
        )
        receive(
            state.float_workspace.data_ptr(),
            ctrl,
            state.timeout_ns,
            rank,
            positions,
            table,
            requests,
            out,
            counts,
        )
        return positions, out, counts

    graphs = {"baseline": capture(baseline, group), "fused": capture(fused, group)}
    # GVR may reorder tied candidates between launches. Reconstruct the
    # scores for this exact emission before comparing the ordered slots.
    columns = torch.arange(WIDTH, device=device)
    for case in ("random", "ties", "zeros", "short"):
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
        graph, (pos, out, counts) = graphs["fused"]
        for _ in range(3):
            graph.replay()
        offsets = pos.clamp_min(0) // (RANKS * PAGE) * PAGE + pos % PAGE
        valid = pos >= 0
        ordered = pos.sort().values
        assert not ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()
        assert torch.equal(valid.sum(1), lengths.clamp_max(TOPK))
        assert not (
            valid & ((pos // PAGE % RANKS != rank) | (offsets >= lengths[:, None]))
        ).any()
        scores = logits.gather(1, offsets.long()).masked_fill(~valid, -torch.inf)
        expected = logits.masked_fill(columns[None] >= lengths[:, None], -torch.inf)
        assert torch.equal(
            scores.sort(descending=True).values, expected.topk(TOPK).values
        )
        ref_out, ref_counts = select(scores, pos)
        assert torch.equal(out, ref_out) and torch.equal(counts, ref_counts), case
        assert state.float_ctrl[1].item() == 0
        assert (state.float_workspace == 255).all()
        dist.barrier(group=group)

    lengths.fill_(WIDTH)
    samples = {key: [] for key in graphs}
    for trial in range(12):
        logits.normal_()
        for key in (reversed(graphs) if trial % 2 else graphs):
            samples[key].append(measure(graphs[key][0], group))
    if rank == 0:
        print("Median µs per replay:", {k: median(v) for k, v in samples.items()})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Correctness checks require Python assertions")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        group = dist.new_group(backend="gloo")
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
            bench(group, device)
    finally:
        dist.destroy_process_group()
