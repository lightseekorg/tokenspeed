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


"""The Kimi-K3 TP8 decode experts' static schedule against the metadata walk.

At four to eight rows the MMA warp walks the producer's static schedule and FC2
tile-pair jobs are claimed from one grid-wide counter; at 9-64 rows FC2 jobs
alternate between two MMA warps. All of them only move work, so every output row
must equal the slot-metadata, one-warp engine's bit for bit, across row counts
sharing a workspace, repeated calls that re-arm the claim counters, and CUDA-graph
replays. One rank's TP8 expert shards run on one GPU, unpublished.
"""

from __future__ import annotations

import pathlib
import random
import subprocess
import sys
import types

import pytest
import torch


def _is_blackwell() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability(0)[0] == 10
    )


pytestmark = pytest.mark.skipif(not _is_blackwell(), reason="requires NVIDIA sm100+")

EXPERTS, LATENT, TOP_K = 896, 3584, 16
I_RANK = 3072 // 8
BETA, LINEAR_BETA = 4.0, 25.0


@pytest.fixture(scope="module")
def experts_weights():
    return _serving_weights()


def _serving_weights():
    """One TP8 rank's MXFP4 experts in the serving layout the decode chain reads."""
    from tokenspeed_kernel.ops.moe import flashinfer

    g = torch.Generator(device="cuda").manual_seed(7)

    def byte(*shape, lo=0, hi=256):
        return torch.randint(
            lo, hi, shape, dtype=torch.uint8, device="cuda", generator=g
        )

    layer = types.SimpleNamespace(
        w13_weight=byte(EXPERTS, 2 * I_RANK, LATENT // 2),
        w13_weight_scale=byte(EXPERTS, 2 * I_RANK, LATENT // 32, lo=119, hi=124),
        w2_weight=byte(EXPERTS, LATENT, I_RANK // 2),
        w2_weight_scale=byte(EXPERTS, LATENT, I_RANK // 32, lo=119, hi=124),
        activation="situ",
        activation_situ_beta=BETA,
        activation_situ_linear_beta=LINEAR_BETA,
        w13_input_layout="concatenated",
        swiglu_arg=None,
        swiglu_beta=None,
    )
    flashinfer.flashinfer_trtllm_mxfp4_situ_moe_weights({}, layer)
    return layer


def _engine(weights, batches, monkeypatch, *, scheduled):
    """Experts prepared for ``batches``, with or without the static schedule.

    B<=8 and B>8 keep separate workspaces, as the chain does; without the static
    schedule the FC2 jobs are not claimed either, and run on one MMA warp.
    """
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.moe import experts_runtime

    if not scheduled:
        monkeypatch.setattr(experts_runtime, "STATIC", "")
        monkeypatch.setattr(experts_runtime, "DYNAMIC", "")
        monkeypatch.setattr(experts_runtime, "SPLIT", "")
    engine = experts_runtime.PersistentExperts(
        weights.w13_weight,
        weights.w13_weight_scale,
        weights.w2_weight,
        weights.w2_weight_scale,
        beta=BETA,
        linear_beta=LINEAR_BETA,
    )
    small = experts_runtime.scratch(8, torch.device("cuda"))
    grouped = experts_runtime.scratch(8, torch.device("cuda"))
    outputs = {}
    for b in batches:
        outputs[b] = torch.empty(b * TOP_K, LATENT, dtype=torch.bfloat16, device="cuda")
        engine.prepare(b, small if b <= 8 else grouped, outputs[b])
    monkeypatch.undo()
    return engine, outputs


def _routing(batch, seed, live=None):
    """Rows, their top-16 ids and the [1] INT32 count of rows that take experts."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(batch, LATENT, device="cuda", generator=g).bfloat16()
    scores = torch.rand(batch, EXPERTS, device="cuda", generator=g)
    ids = scores.topk(TOP_K, dim=-1).indices.to(torch.int32)
    rows = batch if live is None else live
    return x, ids, torch.tensor([rows], dtype=torch.int32, device="cuda")


SEQUENCE = (4, 5, 6, 7, 8, 8, 16, 4, 8, 16, 8, 8, 8, 5)


def test_static_schedule_matches_the_metadata_walk(experts_weights, monkeypatch):
    batches = sorted(set(SEQUENCE))
    walked, _ = _engine(experts_weights, batches, monkeypatch, scheduled=False)
    static, _ = _engine(experts_weights, batches, monkeypatch, scheduled=True)
    for step, b in enumerate(SEQUENCE):
        x, ids, live = _routing(b, 100 + step)
        expected = walked.run(x, ids, live).clone()
        actual = static.run(x, ids, live).clone()
        torch.cuda.synchronize()
        assert actual.isfinite().all() and actual.abs().amax() > 0, (step, b)
        assert torch.equal(actual, expected), (step, b)


def test_static_schedule_replays_in_cuda_graphs(experts_weights, monkeypatch):
    walked, _ = _engine(experts_weights, (4, 8), monkeypatch, scheduled=False)
    static, static_out = _engine(experts_weights, (4, 8), monkeypatch, scheduled=True)
    inputs = {b: _routing(b, 200 + b) for b in (4, 8)}
    for b, (x, ids, live) in inputs.items():
        static.run(x, ids, live)  # compile and warm outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for b in (8, 4, 8):
            static.run(*inputs[b])
    for replay in range(4):
        for b in (4, 8):
            x, ids, _ = _routing(b, 300 + 10 * replay + b)
            inputs[b][0].copy_(x)
            inputs[b][1].copy_(ids)
        graph.replay()
        torch.cuda.synchronize()
        for b in (4, 8):
            expected = walked.run(*inputs[b]).clone()
            torch.cuda.synchronize()
            assert torch.equal(static_out[b], expected), (replay, b)


# Grouped row counts: odd, at the capacity edges and in between.
SPLIT_SEQUENCE = (16, 9, 24, 17, 64, 32, 33, 12, 48, 63, 40, 16, 56, 31, 24, 9)


def _pooled(batch, seed):
    """Routes concentrated on a 24-expert pool: units of up to eight tokens and
    experts split over several units."""
    x, _, live = _routing(batch, seed)
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    scores = torch.rand(batch, EXPERTS, device="cuda", generator=g)
    pool = torch.randperm(EXPERTS, device="cuda", generator=g)[:24]
    scores[:, pool] += 1.0
    return x, scores.topk(TOP_K, dim=-1).indices.to(torch.int32), live


def test_two_fc2_mma_warps_match_one(experts_weights, monkeypatch):
    batches = sorted(set(SPLIT_SEQUENCE))
    one, _ = _engine(experts_weights, batches, monkeypatch, scheduled=False)
    two, _ = _engine(experts_weights, batches, monkeypatch, scheduled=True)
    for step, b in enumerate(SPLIT_SEQUENCE):
        for routes in (_routing, _pooled):
            x, ids, live = routes(b, 1300 + step)
            expected = one.run(x, ids, live).clone()
            actual = two.run(x, ids, live).clone()
            torch.cuda.synchronize()
            assert actual.isfinite().all() and actual.abs().amax() > 0, (step, b)
            assert torch.equal(actual, expected), (step, b, routes.__name__)


def _stress_two_fc2_mma_warps(calls=1500):
    """Random grouped row counts, routes and live counts, eagerly and in replayed
    CUDA graphs, each checked against the one-warp engine."""
    weights, monkeypatch = _serving_weights(), pytest.MonkeyPatch()
    batches = sorted(set(SPLIT_SEQUENCE))
    one, _ = _engine(weights, batches, monkeypatch, scheduled=False)
    two, outputs = _engine(weights, batches, monkeypatch, scheduled=True)
    rng = random.Random(3)
    for step in range(calls):
        b = rng.choice(batches)
        routes = rng.choice((_routing, _pooled))
        x, ids, _ = routes(b, 2000 + step)
        live = torch.tensor([rng.randint(1, b)], dtype=torch.int32, device="cuda")
        actual = two.run(x, ids, live).clone()
        if step % 25 == 0:
            expected = one.run(x, ids, live)
            rows = 16 * int(live.item())
            assert torch.equal(actual[:rows], expected[:rows]), (step, b)
    sequence = [rng.choice(batches) for _ in range(32)]
    inputs = {b: _routing(b, 3000 + b) for b in set(sequence)}
    for b in sequence:
        two.run(*inputs[b])
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for b in sequence:
            two.run(*inputs[b])
    for replay in range(20):
        for b in set(sequence):
            fresh = _pooled(b, 4000 + 100 * replay + b)
            inputs[b][0].copy_(fresh[0])
            inputs[b][1].copy_(fresh[1])
        graph.replay()
        torch.cuda.synchronize()
        for b in set(sequence):
            expected = one.run(*inputs[b]).clone()
            torch.cuda.synchronize()
            assert torch.equal(outputs[b], expected), (replay, b)


def test_two_fc2_mma_warps_survive_a_stress_loop():
    # A release-order slip stalls the experts: run apart so a hang fails on the timeout.
    result = subprocess.run(
        [sys.executable, str(pathlib.Path(__file__).resolve()), "stress"],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_run_refuses_a_prefetch_table_the_batch_was_not_prepared_for(
    experts_weights, monkeypatch
):
    static, _ = _engine(experts_weights, (8,), monkeypatch, scheduled=True)
    x, ids, live = _routing(8, 400)
    table = torch.zeros(8, 2, dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError, match="prepared ahead=False"):
        static.run(x, ids, live, ahead=table)


# (rows, live rows): padded decode graphs at verify widths 1, 5 and 8, both regimes.
PADDED = ((4, 3), (8, 5), (16, 8), (20, 15), (32, 24), (40, 25), (64, 40), (64, 56))


def test_rows_past_the_live_count_take_no_expert(experts_weights, monkeypatch):
    """Rows past the live count are not routed: their output rows stay unwritten,
    and the live rows do not depend on the ids those rows hold, eagerly and in a
    CUDA graph whose live count changes in place between replays."""
    batches = sorted({b for b, _ in PADDED})
    engine, outputs = _engine(experts_weights, batches, monkeypatch, scheduled=True)
    for b, live in PADDED:
        x, ids, count = _routing(b, 900 + b, live)
        other = _routing(b, 950 + b, live)[1]
        other[:live] = ids[:live]
        outputs[b].fill_(float("nan"))
        expected = engine.run(x, ids, count).clone()
        torch.cuda.synchronize()
        assert expected[: 16 * live].isfinite().all(), (b, live)
        assert expected[16 * live :].isnan().all(), (b, live)
        assert torch.equal(
            engine.run(x, other, count)[: 16 * live], expected[: 16 * live]
        )
    graph_inputs = {b: _routing(b, 990 + b) for b in batches}
    for b in batches:
        engine.run(*graph_inputs[b])  # compile and warm outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for b in batches:
            engine.run(*graph_inputs[b])
    for b, live in PADDED:
        x, ids, count = graph_inputs[b]
        fresh = _routing(b, 900 + b, live)
        x.copy_(fresh[0])
        ids.copy_(fresh[1])
        count.copy_(fresh[2])
        outputs[b].fill_(float("nan"))
        graph.replay()
        actual = outputs[b].clone()
        expected = engine.run(*fresh).clone()
        torch.cuda.synchronize()
        assert actual[16 * live :].isnan().all(), (b, live)
        assert torch.equal(actual[: 16 * live], expected[: 16 * live]), (b, live)


def _share_workspaces_across_grids():
    """Alternate row counts on different grids over shared workspaces.

    Row counts on 40-CTA, 64-CTA and full-device grids share one workspace per
    regime, as the chain shares it, and match an engine whose row counts each keep
    their own: every call advances every SM's counters.
    """
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.moe import experts_runtime

    device = torch.device("cuda")
    sms = experts_runtime.sm_count(device)
    grids = {4: 40, 8: sms, 16: 40, 32: 64, 64: sms}
    weights, monkeypatch = _serving_weights(), pytest.MonkeyPatch()
    shared, shared_out = _engine(weights, (), monkeypatch, scheduled=True)
    alone, alone_out = _engine(weights, (), monkeypatch, scheduled=True)
    small, grouped = (experts_runtime.scratch(8, device) for _ in range(2))
    for b, grid in grids.items():
        for engine, outputs in ((shared, shared_out), (alone, alone_out)):
            engine.grids[b] = grid
            outputs[b] = torch.empty(
                b * TOP_K, LATENT, dtype=torch.bfloat16, device=device
            )
        shared.prepare(b, small if b <= 8 else grouped, shared_out[b])
        alone.prepare(b, experts_runtime.scratch(8, device), alone_out[b])
    sequence = (4, 8, 4, 16, 64, 8, 16, 32, 16, 32, 64, 4, 16, 64, 8, 32)
    for step, b in enumerate(sequence):
        x, ids, live = _routing(b, 700 + step)
        actual = shared.run(x, ids, live).clone()
        expected = alone.run(x, ids, live).clone()
        torch.cuda.synchronize()
        assert actual.abs().amax() > 0, (step, b)
        assert torch.equal(actual, expected), (step, b)


def test_row_counts_on_different_grids_share_a_workspace():
    # A stale counter stalls the experts: run them apart so a hang fails on the timeout.
    result = subprocess.run(
        [sys.executable, str(pathlib.Path(__file__).resolve())],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


# Grids at 1/3/5/7/8/16/64/128 rows: GB300's (capped at 148 SMs), then the extra SMs.
GRIDS = {
    148: (136, 148, 128, 132, 136, 148, 148, 148),
    160: (136, 148, 128, 132, 136, 152, 152, 152),
    212: (188, 200, 180, 184, 188, 204, 204, 204),
}


@pytest.mark.parametrize("sms", sorted(GRIDS))
def test_grids_follow_the_sm_count(experts_weights, monkeypatch, sms):
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.moe import experts_runtime

    monkeypatch.setattr(experts_runtime, "sm_count", lambda device: sms)
    engine, _ = _engine(experts_weights, (), monkeypatch, scheduled=True)
    grids = tuple(engine.grid_for(b) for b in (1, 3, 5, 7, 8, 16, 64, 128))
    assert grids == GRIDS[sms]


def main() -> None:
    if sys.argv[1:] == ["stress"]:
        _stress_two_fc2_mma_warps()
    else:
        _share_workspaces_across_grids()


if __name__ == "__main__":
    main()
