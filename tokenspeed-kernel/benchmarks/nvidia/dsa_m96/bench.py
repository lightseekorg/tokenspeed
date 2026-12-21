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

"""Four-rank M96 DSA correctness and CUDA graph timing benchmark."""

import json
import os
from copy import copy
from datetime import timedelta
from statistics import median
from types import SimpleNamespace

import torch
import torch.distributed as dist


def bench(ctrl, dev):
    from tokenspeed_kernel.ops.attention import dsa
    from tokenspeed_kernel.ops.attention.dsv41.triton import cache_pack
    from tokenspeed_kernel.ops.attention.prologue._triton.mla_nope import (
        complete_query_and_store,
    )
    from tokenspeed_kernel.ops.communication.cute_dsl import (
        create_ll_exchange_state,
    )
    from tokenspeed_kernel.ops.communication.cute_dsl import (
        cute_dsl_ll_all_gather_floats as floats,
    )
    from tokenspeed_kernel.ops.communication.cute_dsl import (
        cute_dsl_ll_all_gather_with_query as combined,
    )
    from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map

    rank = dist.get_rank()
    assert dist.get_world_size() == 4
    gather_fabric_map()
    state = create_ll_exchange_state(
        ctrl,
        dev,
        cap_bytes=1 << 20,
        float_cap_bytes=4 << 20,
        score_cap_bytes=0,
        timeout_ns=30_000_000_000,
        eligible=True,
    )
    assert state is not None
    rows, topk, heads, page, columns = 96, 2048, 32, 64, 16386
    pages_live = 646
    bf, i32, fp8 = torch.bfloat16, torch.int32, torch.float8_e4m3fn

    def rand(*shape):
        return torch.randn(*shape, device=dev, dtype=bf)

    # Identical index queries on all ranks; shards own disjoint pages.
    torch.manual_seed(309)
    q, scales = dsa.dsa_quantize_index_query_mxfp4(rand(rows, heads, 128))
    weights = rand(rows, heads) * 0.015625
    req = torch.arange(rows, device=dev, dtype=i32) // 6
    lengths = 163835 + torch.arange(rows, device=dev, dtype=i32) % 6
    table = torch.full((16, columns * 4), -1, dtype=i32, device=dev)
    # Four cached prefixes, each used by four requests.
    table[:, rank : pages_live * 4 : 4] = (
        torch.arange(1, 4 * pages_live + 1, device=dev, dtype=i32)
        .view(4, pages_live)
        .repeat(4, 1)
    )
    torch.manual_seed(710 + rank)
    packed = cache_pack(rand((4 * pages_live + 1) * page, 128), "index", None).view(
        -1, page, 68
    )
    plane = torch.cat([a.flatten(1) for a in packed.split([64, 4], dim=-1)], 1).view(
        -1, 68
    )
    args = q, weights, plane, table, req, lengths
    opts = dict(
        query_group_size=6, page_size=page, index_k_format="mxfp4", logits_dtype=bf
    )
    pages = dsa.plan_dsa_index_candidates(*args, columns=columns, **opts)
    assert pages.kernel == "deep_gemm_dsa_index_candidates_mxfp4"
    query = rand(rows, 24, 576).to(fp8)
    rider = query.view(torch.uint8).view(rows, -1)
    tail, latent = rand(rows, 24, 64), rand(rows, 576)
    slots = torch.arange(rows, dtype=i32, device=dev)
    cache = SimpleNamespace(
        kv_cache=torch.empty(2, 64, 1, 576, device=dev, dtype=fp8),
        slots=slots,
        write_mask=slots % 4 == rank,
        sanitize=True,
    )
    main, side = torch.cuda.current_stream(), torch.cuda.Stream()
    if rank == 0:
        print(
            "TP4",
            torch.cuda.get_device_name(),
            pages.kernel,
            state.sms,
            "multicast",
            bool(state.float_multicast_ptr),
            flush=True,
        )

    def capture(kind, cap, mode, pdl):
        local = torch.empty((rows, topk), device=dev, dtype=bf)
        scores = local.new_empty(4, rows, topk)
        gathered = rider.new_empty(rows, 4, rider.shape[1])
        out = req.new_empty(rows, topk)
        counts = torch.empty_like(req)
        # Shallow alias: only change Query grid size. The join orders the
        # main-stream score exchange after side-stream Query on one workspace.
        early = copy(state)
        early.sms = min(cap, state.sms)
        assert state.serves(rider.nbytes + local.nbytes, floats=True)

        def send_q():
            # Zero score units: every offset belongs to the token-major query.
            early.launch(
                local[:0], scores[:0], gather=True, floats=True, query=(rider, gathered)
            )

        def forward():
            side.wait_stream(main)
            with torch.cuda.stream(side):
                complete_query_and_store(query, tail, latent, cache, enable_pdl=False)
                if kind == "overlap":
                    send_q()
            gemm._push_inputs = None
            pos, _ = dsa.dsa_index_candidates(
                *args,
                topk=topk,
                softmax_scale=1.0,
                initial_tokens=0,
                local_tokens=0,
                solution=None,
                pages=pages,
                q_scales=scales,
                scores_out=local,
                **opts,
            )
            main.wait_stream(side)
            if mode == "ref":
                floats(state, local, scores)
                dsa.dsa_select_owned_candidates(
                    scores,
                    pos,
                    table,
                    req,
                    rank=rank,
                    topk=topk,
                    page_size=page,
                    solution=None,
                    out=out,
                    lens_out=counts,
                )
            else:
                assert (gemm._push_inputs is not None) == (mode == "C")
                owned.fused96(
                    wire if mode == "C" else state,
                    local,
                    pos,
                    table,
                    req,
                    out,
                    counts,
                    mode,
                    pdl,
                )
            return pos

        for _ in range(4):
            forward()
        torch.cuda.synchronize()
        dist.barrier(group=ctrl)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=main):
            positions = forward()
        return (
            graph,
            (forward, pages, local, gemm._push_inputs),
            (gathered, scores, positions, out, counts),
        )

    from tokenspeed_kernel.ops.attention.dsa import deep_gemm as gemm
    from tokenspeed_kernel.ops.attention.dsa._cute_dsl import owned_selection as owned

    gemm._dcp96_mode = "stage"
    dg = gemm.deep_gemm
    default = dg.get_num_sms()
    print("TP4 plan", rank, default, pages.scoring_plan.shape, flush=True)
    extra = {}
    cases = {}
    assert state.float_multicast_ptr and torch.cuda.get_device_capability() == (10, 3)
    from tokenspeed_kernel.platform import pdl_enabled

    assert pdl_enabled()

    # Never alias the concurrent early-query workspace/control word.
    wire = copy(state)
    wire.float_workspace, wire.float_handle, wire.float_peers = state._workspace(
        ctrl, 393216, 0xFF, dev
    )
    wire.float_cap_units = 393216 // 16
    wire.float_multicast_ptr = int(wire.float_handle.multicast_ptr or 0)
    wire.float_ctrl = torch.zeros(2, device=dev, dtype=torch.int64)
    assert wire.float_multicast_ptr
    torch.cuda.synchronize()
    dist.barrier(group=ctrl)
    gemm._push_state = wire
    gemm._push_inputs = None

    def reconstruct(inputs, pos):
        logits, virtual, limits = inputs
        pages_id = torch.arange(virtual.shape[1], device=dev).expand_as(virtual)
        valid = pages_id * 64 < limits.reshape(-1, 1)
        inverse = torch.full(
            (rows, table.shape[1] + 1), -1, device=dev, dtype=torch.long
        )
        inverse.scatter_(
            1, torch.where(valid, virtual.long(), table.shape[1]), pages_id
        )
        offsets = inverse.gather(1, pos.long().clamp_min(0) // 64) * 64 + pos % 64
        assert not (
            (pos >= 0) & ((offsets < 0) | (offsets >= limits.reshape(-1, 1)))
        ).any()
        return logits.gather(1, offsets.clamp_min(0)).masked_fill(pos < 0, -torch.inf)

    dg.set_num_sms(128)
    pages = dsa.plan_dsa_index_candidates(*args, columns=columns, **opts)
    assert pages.scoring_plan.shape[0] == 129
    modes = {
        "base": ("ref", True),
        "A": ("A", True),
        "B": ("B", True),
        "base2": ("ref", True),
        "C": ("C", False),
        "D": ("C", True),
        "Aoff": ("A", False),
        "base3": ("ref", True),
    }
    if os.environ["DSA_M96_SUITE"] == "ab":
        modes = {
            "base": ("ref", True),
            "A": ("A", True),
            "B": ("B", True),
            "base2": ("ref", True),
            "Boff": ("B", False),
            "lean": ("ref", True),
            "Aoff": ("A", False),
            "base3": ("ref", True),
        }
    owned._radix96 = 10
    capture("overlap", 96, "ref", True)
    for name, (mode, pdl) in modes.items():
        owned._radix96 = 109 if name == "lean" else 10
        route = "push" if mode == "C" else "stage"
        gemm._dcp96_mode = route
        before = gemm._dcp96_hits.get(route, 0)
        if rank == 0:
            print("BEGIN", name, flush=True)
        cases[name] = capture("overlap", 96, mode, pdl)
        assert gemm._dcp96_hits[route] == before + 5
        if rank == 0:
            print("CAPTURE", name, flush=True)
    dg.set_num_sms(default)
    owned._radix96 = 10
    # Identical candidates, including non-finites, repeated scores and signed
    # zeros. Verify the exact tie quota, slot order, padding and counts.
    sample = cases["base"][2]
    fake = torch.empty_like(sample[1])
    positions = (
        (
            torch.arange(topk, device=dev, dtype=i32) // 64 * 256
            + 64 * rank
            + torch.arange(topk, device=dev, dtype=i32) % 64
        )
        .expand(rows, -1)
        .contiguous()
    )
    for trial in range(12):
        torch.manual_seed(905 + trial)
        fake.normal_()
        if trial == 1:
            fake.zero_()
        if trial == 2:
            fake.round_()
        if trial == 3:
            fake.fill_(-torch.inf)
        if trial == 4:
            fake.view(torch.int16).copy_(
                torch.arange(fake.numel(), device=dev).view_as(fake).short()
            )
        if trial == 5:
            fake[:, ::2, :1800] = -torch.inf
        if trial == 6:
            fake[:, ::2] = -0.0
            fake[:, :, ::2] = 0.0
        if trial == 7:
            fake.abs_().neg_()
        fake[:, :, ::87] = torch.nan
        fake[:, :, ::113] = torch.inf
        if trial >= 8:
            # At / below / above K, including ties across rank boundaries.
            count = (2047, 2048, 2049, 4096)[trial - 8]
            fake.fill_(-torch.inf)
            flat = torch.full((rows, 4 * topk), -torch.inf, device=dev, dtype=bf)
            flat[:, :count] = -torch.finfo(bf).max
            flat[:, :count:3] = 1.0
            fake.copy_(flat.view(rows, topk, 4).permute(2, 0, 1))
        ref = owned.cute_dsl_select_owned_from_gathered(
            fake,
            positions,
            table,
            req,
            rank=rank,
            topk=topk,
            page_size=page,
            out=torch.empty_like(sample[3]),
            lens_out=torch.empty_like(req),
        )
        for mode in ("A", "B"):
            if trial % 4 == rank:
                for _ in range(12):
                    torch.sin(fake[rank])
            got = owned.fused96(
                state,
                fake[rank],
                positions,
                table,
                req,
                torch.empty_like(sample[3]),
                torch.empty_like(req),
                mode,
                trial % 2 == 0,
            )
            assert all(torch.equal(a, b) for a, b in zip(ref, got)), (rank, mode, trial)
        if rank == 0:
            print("Exact boundary", trial, flush=True)
    extra.update(radix_exact=12, default_sms=default)
    cases["base"][0].replay()
    local = sample[1][rank].clone()
    fixed = {}
    for name, (mode, pdl) in modes.items():
        if mode == "C":
            continue
        owned._radix96 = 109 if name == "lean" else 10
        scores = torch.empty_like(sample[1])
        out, counts = torch.empty_like(sample[3]), torch.empty_like(req)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=main):
            if mode == "ref":
                floats(state, local, scores)
                owned.cute_dsl_select_owned_from_gathered(
                    scores,
                    sample[2],
                    table,
                    req,
                    rank=rank,
                    topk=topk,
                    page_size=page,
                    out=out,
                    lens_out=counts,
                )
            else:
                owned.fused96(
                    state, local, sample[2], table, req, out, counts, mode, pdl
                )
        fixed[name] = (graph, scores, out, counts)
    owned._radix96 = 10
    isolated = {k: [] for k in fixed}
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    for t in range(12):
        keys = list(fixed)
        shift = t % len(keys)
        for name in keys[shift:] + keys[:shift]:
            graph, _, out, counts = fixed[name]
            for _ in range(8):
                graph.replay()
            start.record()
            for _ in range(160):
                graph.replay()
            end.record()
            end.synchronize()
            value = torch.tensor(
                start.elapsed_time(end) * 1000 / 160, dtype=torch.float64
            )
            dist.all_reduce(value, op=dist.ReduceOp.MAX, group=ctrl)
            isolated[name].append(value.item())
            assert torch.equal(out, sample[3]) and torch.equal(counts, sample[4])
    extra["isolated_us"] = isolated
    samples = {k: [] for k in cases}
    reps = 160
    control_key = next(iter(cases))
    reference = cases[control_key][2]
    cases[control_key][0].replay()

    def compare_rows(data):
        heads, scores, pos, out, counts = data
        # GVR can emit different orders. Verify position-score association
        # on the owning rank, and independently verify the local winning set.
        positions, order = pos.sort(dim=1)
        return (
            heads,
            scores[rank].gather(1, order),
            positions,
            out.sort(dim=1).values,
            counts,
            scores[rank].sort(dim=1).values,
            out,
        )

    def wrong_selection(data):
        # Convert every candidate's global logical position to its physical KV
        # slot. Every strict winner must occur exactly once, and only an equal
        # score may take the remaining places at the global kth boundary.
        _, scores, pos, out, counts = data
        threshold = scores.transpose(0, 1).reshape(rows, -1).topk(topk).values[:, -1:]
        ids = table[req.long()[:, None], pos.long() // page] * page + pos % page
        keys, order = ids.sort(dim=1)
        ordered_scores = scores[rank].gather(1, order)
        idx = torch.searchsorted(keys, out).clamp_max(topk - 1)
        selected = ordered_scores.gather(1, idx)
        mask = torch.arange(topk, device=dev)[None] < counts[:, None]
        actual = out.sort(dim=1).values
        bad = ((actual[:, 1:] == actual[:, :-1]) & (actual[:, 1:] >= 0)).any(1)
        bad |= (mask & ((keys.gather(1, idx) != out) | (selected < threshold))).any(1)
        bad |= ((selected > threshold) & mask).sum(1) != (scores[rank] > threshold).sum(
            1
        )
        bad |= (~mask & (out != -1)).any(1)
        return int(bad.sum())

    diffs = []
    for trial in range(14):
        torch.manual_seed(406 + trial)
        weights.normal_(std=0.015625)
        if trial == 12:
            weights.zero_()
        if trial == 13:
            weights[::2].zero_()
            weights[1::2, 0] = 64
        torch.manual_seed(900 + trial * 4 + rank)
        query.copy_(rand(*query.shape).to(fp8))
        tail.normal_()
        keys = list(cases)
        shift = trial % len(keys)
        for k in keys[shift:] + keys[:shift]:
            graph = cases[k][0]
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            for _ in range(8):
                graph.replay()
            start.record()
            for _ in range(reps):
                graph.replay()
            end.record()
            end.synchronize()
            us = torch.tensor(
                start.elapsed_time(end) * 1000 / reps, dtype=torch.float64
            )
            dist.all_reduce(us, op=dist.ReduceOp.MAX, group=ctrl)
            if trial < 12:
                samples[k].append(us.item())
        errors = []
        for key, (graph, ctx, result) in cases.items():
            heads, sc, pos, slots_out, lens_out = result
            if modes[key][0] != "ref":
                if ctx[3] is not None:
                    ctx[2].copy_(reconstruct(ctx[3], pos))
                floats(state, ctx[2], sc)
            gold = owned.cute_dsl_select_owned_from_gathered(
                sc,
                pos,
                table,
                req,
                rank=rank,
                topk=topk,
                page_size=page,
                out=torch.empty_like(slots_out),
                lens_out=torch.empty_like(req),
            )
            errors.extend(
                [
                    int(not torch.equal(slots_out, gold[0])),
                    int(not torch.equal(lens_out, gold[1])),
                ]
            )
        errors.append(int(state.float_ctrl[1].item() != 0))
        errors.append(int(wire.float_ctrl[1].item() != 0))
        pushes = sum(mode == "C" for mode, pdl in modes.values())
        errors.append(
            int(wire.float_ctrl[0].item() != pushes * (4 + (trial + 1) * (reps + 8)))
        )
        errors.append(int((wire.float_workspace != 255).any()))
        ref = compare_rows(reference)
        row_diff = []
        for k in list(cases)[1:]:
            for a, b in zip(compare_rows(cases[k][2]), ref):
                row_diff.append(int((a != b).reshape(rows, -1).any(1).sum()))
        mismatch = torch.tensor(row_diff).reshape(len(cases) - 1, -1)
        dist.all_reduce(mismatch, group=ctrl)
        diffs.append(mismatch.tolist())
        errors.extend(wrong_selection(c[2]) for c in cases.values())
        errors.append(int(mismatch[:, [0, 4, 5]].sum()))
        # Independent check against the rank's fresh local Query and global winner count.
        errors.append(int(not torch.equal(reference[0][:, rank], rider)))
        total = reference[4].cpu()
        dist.all_reduce(total, group=ctrl)
        errors.append(int(not (total == topk).all()))
        bad = torch.tensor(errors)
        dist.all_reduce(bad, group=ctrl)
        if bad.any():
            raise RuntimeError(
                f"trial {trial}: mismatched ranks (query/scores/pos/out/count; self/total) {bad.tolist()}"
            )
        if rank == 0:
            print("ROWS", trial, diffs[-1], flush=True)
            print(
                "Exact",
                trial,
                {k: round(v[-1], 3) for k, v in samples.items()},
                flush=True,
            )

    # Include empty, short and padded GVR rows. A missing send must fail
    # even when all of a row's scores are padding.
    lengths96 = (
        torch.tensor(
            [0, 1, 63, 64, 65, 2047, 2048, 2049, 8192, 16385, 32767, 40960],
            device=dev,
            dtype=i32,
        )
        .repeat(8)
        .view(rows, 1)
    )
    virtual96 = (
        (torch.arange(640, device=dev, dtype=i32) * 4 + rank)
        .expand(rows, -1)
        .contiguous()
    )
    logits96 = rand(rows, 40960)
    gemm._dcp96_mode = "push"
    for trial in range(4):
        logits96.normal_()
        if trial == 1:
            logits96.zero_()
        if trial == 2:
            logits96.round_()
        if trial == 3:
            logits96[:, ::37] = 1024.0
        logits96.masked_fill_(
            torch.arange(40960, device=dev)[None, :] >= lengths96, torch.nan
        )
        gemm._push_inputs = None
        ids, _ = gemm._select_dcp_index_candidates(
            logits96,
            virtual96,
            lengths96,
            lengths96.flatten(),
            topk=topk,
            page_size=page,
            initial_tokens=0,
            local_tokens=0,
            scores_out=local,
        )
        assert gemm._push_inputs is not None
        got = owned.fused96(
            wire,
            local,
            ids,
            table,
            req,
            torch.empty_like(ids),
            torch.empty_like(req),
            "C",
            bool(trial % 2),
        )
        expected = reconstruct(gemm._push_inputs, ids)
        gold_values = logits96.nan_to_num(nan=-torch.inf).topk(topk).values
        assert torch.equal(expected.sort(dim=1, descending=True).values, gold_values)
        floats(state, expected, scores)
        gold = owned.cute_dsl_select_owned_from_gathered(
            scores,
            ids,
            table,
            req,
            rank=rank,
            topk=topk,
            page_size=page,
            out=torch.empty_like(ids),
            lens_out=torch.empty_like(req),
        )
        assert all(torch.equal(a, b) for a, b in zip(got, gold))
    extra["push_short_exact"] = 4
    if rank == 0:
        print(
            "RESULT "
            + json.dumps(
                dict(
                    **extra,
                    median_us={k: median(v) for k, v in samples.items()},
                    samples_us=samples,
                    fixed_exact_trials=14,
                    invalid_topk_rows=0,
                    replays_per_sample=reps,
                    comparison_order=list(cases)[1:],
                    row_metrics=[
                        "query",
                        "score_by_pos",
                        "pos_set",
                        "out_set",
                        "counts",
                        "score_set",
                        "out_order",
                    ],
                    diff_rows=diffs,
                    multicast=bool(state.float_multicast_ptr),
                )
            )
        )


if __name__ == "__main__":
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=5), device_id=device)
    control = dist.new_group(backend="gloo")
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        bench(control, device)
    dist.barrier(group=control)
    dist.destroy_process_group()
