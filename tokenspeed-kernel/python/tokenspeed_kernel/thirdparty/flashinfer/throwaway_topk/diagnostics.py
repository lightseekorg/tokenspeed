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

"""Request-scoped observations for selective top-k, shared across local tiles and TP ranks."""

import json
import os
import socket
import time
import uuid
from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk import MAX_KEY_ROWS


@dataclass
class _Part:
    query: torch.Tensor
    keys: torch.Tensor
    scales: torch.Tensor
    weights: torch.Tensor
    query_scales: torch.Tensor | None
    starts: torch.Tensor
    ends: torch.Tensor
    counts: torch.Tensor
    needs: torch.Tensor
    begin: int
    end: int
    key_start: int
    tile_index: int
    padding_bounds: tuple[int, int] | None

    def save(self, dest, case, rid, total):
        rows = slice(self.begin, self.end)
        key_end = int(self.ends[rows].max())
        key_rows = slice(self.key_start, key_end)

        def copy(t):
            # CPU slices otherwise serialize the full underlying storage.
            return t.to(device="cpu", copy=True).contiguous()

        payload = {
            "case_id": case,
            "request_id": rid,
            "case_fallback_rows": total,
            "original_tile_rows": len(self.query),
            "original_live_tile_rows": len(self.needs),
            "original_padding_bounds": self.padding_bounds,
            # K1 and K2 can use the bounds of adjacent rows in a packed tile.
            "original_tile_starts": copy(self.starts),
            "original_tile_ends": copy(self.ends),
            "original_key_capacity": len(self.keys),
            "original_query_begin": self.begin,
            "original_key_begin": self.key_start,
            "original_tile_index": self.tile_index,
            "q": copy(self.query[rows]),
            "k": copy(self.keys[key_rows]),
            "k_scale": copy(self.scales[key_rows]),
            "weights": copy(self.weights[rows]),
            "q_scale": (
                None if self.query_scales is None else copy(self.query_scales[rows])
            ),
            "starts": torch.zeros(self.end - self.begin, dtype=torch.int32),
            "ends": copy(self.ends[rows] - self.key_start),
            "live_rows": self.end - self.begin,
            "live_keys": key_end - self.key_start,
            "fallback_rows": torch.where(self.needs[rows])[0],
            "counts_before_k4": copy(self.counts[rows]),
        }
        temp = dest.with_suffix(".tmp")
        torch.save(payload, temp)
        temp.replace(dest)


class RequestRecovery:
    def __init__(self, directory, requests, layer, rank, size, group, split):
        self.root = Path(directory)
        self.requests = requests
        self.start_ns = time.time_ns()
        self.layer = layer
        self.rank = rank
        self.size = size
        self.group = group
        self.owner = split or rank == 0
        self.parts = defaultdict(list)
        self.bound_keys = {}
        self.totals = defaultdict(Counter)
        self.tiles = 0

    def add(
        self,
        query,
        keys,
        scales,
        weights,
        query_scales,
        starts,
        ends,
        counts,
        needs,
        binding=None,
    ):
        if not self.owner:
            return
        if binding is not None:
            # Each tile overwrites the query scratch. All tiles in this binding
            # share the gathered keys until the next range or layer.
            query, weights, query_scales = (
                query.clone(),
                weights.clone(),
                None if query_scales is None else query_scales.clone(),
            )
            if binding not in self.bound_keys:
                self.bound_keys[binding] = keys.clone(), scales.clone()
            keys, scales = self.bound_keys[binding]
        # Packed prefill starts are the exclusive prefix sum of request KV lengths.
        live_rows = len(needs)
        padding_bounds = (
            (int(starts[-1]), int(ends[-1])) if len(starts) > live_rows else None
        )
        values, lengths = torch.unique_consecutive(
            starts[:live_rows], return_counts=True
        )
        begin = 0
        for key, length in zip(values.tolist(), lengths.tolist(), strict=True):
            rid = self.requests[key]
            end = begin + length
            mask = needs[begin:end]
            self.totals[rid].update(
                {
                    "live_rows": length,
                    "fallback_rows": int(mask.sum()),
                    "bank_overflow": int((mask & (counts[begin:end] < 0)).sum()),
                    "too_few_candidates": int((mask & (counts[begin:end] >= 0)).sum()),
                }
            )
            self.parts[rid].append(
                _Part(
                    query,
                    keys,
                    scales,
                    weights,
                    query_scales,
                    starts,
                    ends,
                    counts,
                    needs,
                    begin,
                    end,
                    key,
                    self.tiles,
                    padding_bounds,
                )
            )
            begin = end
        self.tiles += 1

    def gather(self, item):
        if self.size == 1:
            return [item]
        values = [None] * self.size
        dist.all_gather_object(values, item, group=self.group)
        return values

    def finish(self):
        token = uuid.uuid4().hex if self.rank == 0 else None
        gathered = self.gather((token, dict(self.totals)))
        call = gathered[0][0]
        totals = defaultdict(Counter)
        for _, rank_totals in gathered:
            for rid, counts in rank_totals.items():
                totals[rid].update(counts)
        severe = {rid for rid, c in totals.items() if c["fallback_rows"] > 3}
        samples = defaultdict(list)
        if severe:
            for ordinal, rid in enumerate(self.requests.values()):
                if rid not in severe:
                    continue
                case = f"{call}-r{ordinal}"
                for i, part in enumerate(self.parts[rid]):
                    name = f"{case}-tp{self.rank}-p{i}.pt"
                    part.save(self.root / name, case, rid, totals[rid]["fallback_rows"])
                    samples[rid].append(name)
            files = self.gather(dict(samples))
        else:
            files = []
        if self.rank == 0 and totals:
            name = f"{socket.gethostname()}-{os.getpid()}.cases"
            with (self.root / name).open("a") as stream:
                for ordinal, rid in enumerate(self.requests.values()):
                    if rid not in totals:
                        continue
                    record = dict(
                        case_id=f"{call}-r{ordinal}",
                        request_id=rid,
                        layer=self.layer,
                        time_unix_ns=self.start_ns,
                        **totals[rid],
                        severe=rid in severe,
                        samples=[n for group in files for n in group.get(rid, ())],
                    )
                    stream.write(json.dumps(record) + "\n")


_current = ContextVar("throwaway_request_recovery", default=None)


@contextmanager
def observe_requests(directory, requests, layer, *, rank, size, group, split):
    """Aggregate one logical top-k call, with one owner for replicated queries."""
    call = RequestRecovery(directory, requests, layer, rank, size, group, split)
    token = _current.set(call)
    try:
        yield
        call.finish()
    finally:
        _current.reset(token)


def record_prefill_dispatch(directory, kernel, lengths, rows, workspace_keys):
    """Record dispatch counts. Only a severe selective call can write tensor inputs."""
    root = Path(directory)
    if not (root / "collect").is_file():
        return
    if kernel in {
        "flashinfer_throwaway_dsa_prefill_topk",
        "flashinfer_throwaway_dsa_prefill_topk_mxfp4",
    }:
        route = "throwaway"
    elif workspace_keys > MAX_KEY_ROWS:
        route = "workspace_capacity"
    else:
        route = (
            "below_64k"
            if lengths is not None and int(lengths.max()) < 65536
            else "standard"
        )
    record = dict(
        time_unix_ns=time.time_ns(),
        kernel=kernel,
        route=route,
        rows=rows,
        workspace_keys=workspace_keys,
    )
    with (root / f"{socket.gethostname()}-{os.getpid()}.dispatch").open("a") as stream:
        stream.write(json.dumps(record) + "\n")


def run_with_diagnostics(
    plan,
    query,
    keys,
    scales,
    weights,
    starts,
    ends,
    *,
    live_rows,
    live_keys,
    directory,
    query_scales=None,
    binding=None,
    inputs=None,
):
    """Run one instrumented tile and report real recompute rows to the request-level observer."""
    root = Path(directory)
    # Skip startup traffic until collection is explicitly enabled.
    if not (root / "collect").is_file():
        plan.run() if inputs is None else plan.run(inputs, live_rows=live_rows)
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Throwaway recovery diagnostics require eager prefill")
    if inputs is not None:
        inputs = plan.bind_inputs(inputs, live_rows=live_rows)
    topk = plan.output.shape[1] if inputs is None else plan.topk
    for name, stage in plan.stages:
        if name == "K4":
            # K2 subtracts 2**24 from the count for each overflowing candidate
            # bank. Other nonnegative short counts missed the sampled cutoff.
            scored_rows = len(query) if inputs is None else live_rows
            counts = plan.counts[:scored_rows].cpu()
            spans = (ends[:scored_rows] - starts[:scored_rows]).cpu()
            needs = (spans > topk) & (counts < topk)
            queue = plan.recovery_queue.cpu()
            queued = queue[1 : 1 + int(queue[0])].tolist()
            expected = (
                torch.where(needs)[0]
                .div(plan.recovery_qtile, rounding_mode="floor")
                .unique()
                .tolist()
            )
            if sorted(queued) != expected:
                raise RuntimeError("Throwaway recovery rows disagree with the K3 queue")
            counts = counts[:live_rows]
            live = needs[:live_rows]
            reasons = {
                "bank_overflow": live & (counts < 0),
                "too_few_candidates": live & (counts >= 0),
            }
            record = {
                "time_unix_ns": time.time_ns(),
                "live_rows": live_rows,
                "live_keys": live_keys,
                "tile_rows": len(query),
                "key_capacity": len(keys),
                "candidate_cols": plan.candidates.shape[1] - 8,
                "logits_dtype": str(weights.dtype),
                "k4_tasks": len(queued),
                "padding_recovery_rows": int(needs[live_rows:].sum()),
                "fallback_rows": int(live.sum()),
                "reasons": {key: int(mask.sum()) for key, mask in reasons.items()},
                "samples": [],
            }
            call = _current.get()
            if call is not None:
                call.add(
                    query,
                    keys,
                    scales,
                    weights,
                    query_scales,
                    starts.cpu(),
                    ends.cpu(),
                    counts,
                    live,
                    binding,
                )
            worker = f"{socket.gethostname()}-{os.getpid()}"
            with (root / f"{worker}.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
        stage.run() if inputs is None else stage.run(inputs, live_rows=live_rows)
