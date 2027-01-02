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

"""EAGLE-Harness cost measurement processing: raw samples to the cost files
serving reads (load_cost_data)."""

from __future__ import annotations

import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (
    MeasureRecord,
    load_cost_data,
    load_records,
    max_batch_size,
    process_cache,
    process_model,
    process_query,
    robust_mean,
    save_records,
)

register_cuda_ci(est_time=2, suite="runtime-1gpu")

STEP, STOP, BS = 64, 256, 2


def test_robust_mean_drops_outliers_and_reports_convergence() -> None:
    values = [10.0] * 40 + [10.5] * 40 + [1000.0]
    mean, converged = robust_mean(values, 0.3)
    # The mean of the samples without the outlier.
    assert converged and abs(mean - 10.25) < 1e-9
    # Too spread to converge.
    _, converged = robust_mean([float(i) for i in range(1, 100)], 0.3)
    assert not converged
    # Identical samples converge on their value; all-zero samples never do.
    assert robust_mean([12.0] * 16, 0.3) == (12.0, True)
    assert not robust_mean([0.0] * 16, 0.3)[1]


def _record(us: int, count: int, q: int, kv: int, category: str):
    return MeasureRecord(us, count, q, kv, category, BS)


def test_pipeline_estimates_stage_cost_per_interval(tmp_path) -> None:
    """Attention costs 2 us per layer below 128 tokens and 3 us from there; a
    draft step costs 100 us plus its one attention layer, a verify step 1000 us
    plus 4 layers (twice the cost at width 8). The estimates add the query cost
    back to each interval's attention."""
    test, cost = tmp_path / "test" / f"bs_{BS}", tmp_path / "cost" / f"bs_{BS}"
    records = []
    for kind, widths in (("cache_slm", [1]), ("cache_llm", [1, 8])):
        for q in widths:
            # Timing jitter of +-1 us that averages out.
            records += [
                _record(
                    (2 if kv < 128 else 3) * q * 8 + (-1) ** (kv // 4), 8, q, kv, kind
                )
                for kv in range(STEP, STOP, 4)
            ]
    for kind, widths, base, layers in (
        ("model_slm", [1], 100, 1),
        ("model_llm", [1, 8], 1000, 4),
    ):
        for q in widths:
            records += [
                _record((base * q + 2 * q * layers) * 4 + (-1) ** kv, 4, q, kv, kind)
                for kv in range(64, 128)
            ]
    save_records(str(test), records)

    for kind, widths, max_q, layers in (("slm", [1], 1, 1), ("llm", [1, 8], 8, 4)):
        cache_dir, query_dir = str(cost / f"cache_{kind}"), str(cost / f"query_{kind}")
        assert process_cache(
            str(test / f"cache_{kind}"), cache_dir, widths=widths, max_query_length=max_q,
            cache_length_step=STEP, cache_length_stop=STOP, batch_size=BS, fast=True,
        ) == 0.0  # fmt: skip
        assert process_query(
            str(test / f"model_{kind}"), cache_dir, query_dir, widths=widths,
            cache_length_step=STEP, attention_layers=layers, batch_size=BS,
            loose=kind == "slm", window_layers=0, window=0,
        ) == 0.0  # fmt: skip
        process_model(
            query_dir, cache_dir, str(cost / f"model_{kind}"), widths=widths,
            max_query_length=max_q, cache_length_step=STEP, attention_layers=layers,
            batch_size=BS, window_layers=0, window=0,
        )  # fmt: skip

    with open(cost / "query_llm" / "query_8.json") as f:
        assert json.load(f)["mean"] == 8000.0
    # Intervals 0 ([64, 128)) and 1 ([128, 192)): 2 and 3 us per attention layer.
    with open(cost / "model_llm" / "model_interval_1.json") as f:
        interval = json.load(f)
    assert interval["value"] == [1000.0 + 3 * 4, 8000.0 + 24 * 4]
    assert interval["index"] == [0, 7]
    loaded = load_cost_data(str(tmp_path / "cost"))[BS]
    assert len(loaded.intervals) == (STOP - STEP) // STEP
    target, draft = loaded.intervals[0]
    assert target.value == [1008.0, 8064.0] and draft.value == [102.0]
    assert loaded.model_ratio[0] == round(1008.0 / 102.0, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_measure_policy_cycles_widths_and_lags_the_first_depth() -> None:
    from tokenspeed.runtime.execution.drafter.eagle_harness.measurement import (
        MeasurePolicy,
    )

    policy = MeasurePolicy(
        verify_num=64,
        node_top_k=8,
        tree_depth=9,
        compute_intensity="high_intensity",
        device=torch.device("cuda"),
    )
    rounds = []
    for _ in range(4):
        policy.next_widths(4, 4)
        policy.write_round()
        rounds.append((policy.widths[1:9].tolist(), policy.verify_num.item()))
        # The host knows the width the round's verify forward measures.
        assert policy.verify_ready() == rounds[-1][1]
    # Draft and verify widths cycle by the counter; each round's depth 1 runs the previous round's width.
    assert rounds[0] == ([8] + [2] * 7, 32)
    assert rounds[1] == ([2] + [4] * 7, 16)
    assert rounds[2] == ([4] + [8] * 7, 8)
    assert rounds[3] == ([8] + [1] * 7, 1)
    # Every depth drafts, its children after the pool's; the verify ranks 64.
    assert [policy.go_ready(d) for d in range(1, 10)] == [True] * 8 + [False]
    assert policy.cumu_starts[1:4].tolist() == [9, 73, 81]
    assert policy.cumu_count.item() == 129 and policy.verify_count.item() == 64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA events")
def test_measurement_counts_rounds_from_the_last_prefill_and_ends_with_eos(
    tmp_path,
) -> None:
    from tokenspeed.runtime.execution.drafter.eagle_harness.measurement import (
        FORCED_TOKEN,
        MEASURED_ROUNDS,
        CostMeasurement,
    )

    os.makedirs(tmp_path / "config")
    with open(tmp_path / "config" / "measure_config.json", "w") as f:
        json.dump({"batch_size": 3}, f)
    ranks = [
        CostMeasurement(
            run_dir=str(tmp_path), tree_depth=13, tp_group=None, file_group=None,
            rank=rank, eos_token=7, device=torch.device("cuda"),
        )  # fmt: skip
        for rank in (0, 1)
    ]

    def round_(m, bs: int, extend: bool) -> None:
        if extend:
            m.on_extend()
        else:
            m.verify_start.record()
            torch.cuda._sleep(20_000)
            m.verify_end.record()
            m.record_verify(bs)
        m.begin_draft()
        torch.cuda._sleep(20_000)
        m.end_draft(bs, 8, 64, 500)

    # A split prefill: two requests decode a round alone, then the third joins.
    schedule = [(2, True), (2, False), (3, True)] + [(3, False)] * (MEASURED_ROUNDS - 1)
    for bs, extend in schedule:
        for m in ranks:
            round_(m, bs, extend)
            assert m.commit_token.item() == FORCED_TOKEN
    # Rounds count from the batch's last prefill on every rank: the next forward commits EOS.
    for m in ranks:
        round_(m, 3, False)
        assert m.finished and m.commit_token.item() == 7
    assert ranks[0].complete() and not ranks[1].complete() and not ranks[1].records
    test_dir = ranks[0].write_model_records()
    counts = {
        category: sum(
            len(load_records(os.path.join(test_dir, category, name)))
            for name in os.listdir(os.path.join(test_dir, category))
        )
        for category in ("model_slm", "model_llm")
    }
    assert counts == {"model_slm": MEASURED_ROUNDS, "model_llm": MEASURED_ROUNDS}


@pytest.mark.parametrize(
    "attention_backend",
    [
        pytest.param(
            "trtllm",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available()
                or torch.version.hip is not None
                or torch.cuda.get_device_capability()[0] != 10,
                reason="trtllm-gen attention needs SM100",
            ),
        ),
        pytest.param(
            "mha",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="needs a GPU"
            ),
        ),
    ],
)
@pytest.mark.parametrize("kv_cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_attention_samples_cover_the_context_grid(
    attention_backend, kv_cache_dtype
) -> None:
    from tokenspeed_kernel.ops.attention.tree import tree_decode_query_dtype

    from tokenspeed.runtime.execution.drafter.eagle_harness.measure_run import (
        attention_samples,
    )

    for sliding_window in (0, 256):
        # An FP8 cache times only where serving reads it in a tree: the mha
        # leaf's tree decode kernel.
        served = kv_cache_dtype == torch.bfloat16 or (
            attention_backend == "mha"
            and tree_decode_query_dtype(
                kv_cache_dtype=kv_cache_dtype, activation_dtype=torch.bfloat16,
                head_dim=128, page_size=64, sliding_window=sliding_window > 0,
            ) is not None
        )  # fmt: skip
        if not served:
            with pytest.raises(ValueError, match="cache"):
                attention_samples(
                    attention_backend=attention_backend, kv_cache_dtype=kv_cache_dtype,
                    batch_size=2, rows=4, window=16, num_q_heads=8, num_kv_heads=2,
                    head_dim=128, sliding_window=sliding_window, context_step=64,
                    context_stop=1024, fast=True, repeat=2, widths=[1, 4],
                    category="cache_llm",
                )  # fmt: skip
            continue
        records = attention_samples(
            attention_backend=attention_backend, kv_cache_dtype=kv_cache_dtype,
            batch_size=2, rows=4, window=16, num_q_heads=8, num_kv_heads=2,
            head_dim=128, sliding_window=sliding_window, context_step=64,
            context_stop=1024, fast=True, repeat=2, widths=[1, 4],
            category="cache_llm",
        )  # fmt: skip
        # From one step to the stop by a sixteenth of a step, once per width.
        assert len(records) == 2 * len(range(64, 1025, 4))
        assert all(r.time_intervals > 0 and r.measure_count == 2 for r in records)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_measure_run_round_pass_serves_at_exec_mode_0() -> None:
    """The round pass (``--pass round``) times served rounds: its engine runs
    exec mode 0 with serving's sampling backend and capture size, at the
    decode graphs' batches that engine captures within --start-bs and
    --max-bs (or the ones of them --round-batch-sizes names); the cost
    data's engine verifies greedily."""
    import argparse

    from tokenspeed.runtime.execution.drafter.eagle_harness import measure_run
    from tokenspeed.runtime.execution.drafter.eagle_harness.config import (
        decode_graph_ladder,
    )
    from tokenspeed.runtime.utils.server_args import prepare_server_args

    args = argparse.Namespace(
        model="test/model", draft_model="test/draft", run_dir="/run", tp_size=1,
        attention_backend="mha", kv_cache_dtype="auto",
        compute_intensity="high_intensity", topk=4, num_steps=12,
        num_draft_tokens=16, start_bs=1, max_bs=32, mamba_ssm_dtype="float32",
        gpu_memory_utilization=0.85, sampling_backend="triton",
        max_cudagraph_capture_size=16, round_batch_sizes="",
    )  # fmt: skip
    served = prepare_server_args(measure_run.engine_argv(args, 4096, exec_mode=0))
    assert served.speculative_exec_mode == 0
    assert served.sampling_backend == "triton"
    assert served.max_cudagraph_capture_size == 16
    measured = prepare_server_args(measure_run.engine_argv(args, 4096, exec_mode=2))
    assert measured.speculative_exec_mode == 2
    assert measured.sampling_backend == "greedy"
    ladder = decode_graph_ladder(served)
    assert measure_run.round_batch_sizes(args, ladder) == [1, 2, 4, 8, 16]

    # The server's default capture size: the graphs it captures, past the
    # cost data's batch sizes and none between them, up to the platform's
    # tree batch cap.
    args.max_cudagraph_capture_size = None
    args.max_bs = max_batch_size(args.compute_intensity)
    served = prepare_server_args(measure_run.engine_argv(args, 4096, exec_mode=0))
    ladder = decode_graph_ladder(served)
    assert ladder[-1] == min(served.max_cudagraph_capture_size, args.max_bs)
    assert measure_run.round_batch_sizes(args, ladder) == ladder
    args.round_batch_sizes = f"1,3,4,{ladder[-1]},{ladder[-1] + 8}"
    assert measure_run.round_batch_sizes(args, ladder) == [1, 4, ladder[-1]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_measure_run_fit_pass_fits_every_part_of_the_newest_config(tmp_path) -> None:
    """``--pass fit`` fits the round sample files of every part of a split
    run (``--round-batch-sizes``) together, those of the newest file's
    config, replacing ``cost/round_costs.json``; a refused fit exits naming
    the batch sizes to measure again and leaves the file as it was."""
    from runtime.test_eagle_harness_round_costs import (
        _CONFIG,
        _f,
        _file,
        _records,
        _scaled,
    )

    from tokenspeed.runtime.execution.drafter.eagle_harness import measure_run
    from tokenspeed.runtime.execution.drafter.eagle_harness.round_costs import (
        ROUND_SAMPLES_DIR,
        ROUND_SAMPLES_PREFIX,
        load_round_costs,
    )

    sample_dir = tmp_path / ROUND_SAMPLES_DIR
    cost_dir = str(tmp_path / "cost")

    def write(name: str, records: list[dict]) -> None:
        path = sample_dir / f"{ROUND_SAMPLES_PREFIX}{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records))

    with pytest.raises(SystemExit, match="no round samples"):
        measure_run.fit_rounds(str(tmp_path))
    sample_dir.mkdir(parents=True)
    # An older file of another config, then the parts of one sweep.
    other = {**_CONFIG, "window": 32}
    write("old", [{**r, "config": other} if r["t"] == "h" else r for r in _file(0.5)])
    for i, keys in enumerate(((8, 16), (24, 32), (40, 48))):
        write(f"part{i}", _file(1.0 + i, *(_records(key) for key in keys)))
    path = measure_run.fit_rounds(str(tmp_path))
    costs = load_round_costs(cost_dir, _CONFIG)
    for key in (8, 16, 24, 32, 40, 48):
        assert costs.verify(key, 2000, 8) == pytest.approx(_f(8, 2000))
    with open(path) as f:
        fitted = f.read()
    # Batch 16 measured again 0.8 times as long: more than 15% below batch 8.
    write("again", _file(4.0, _scaled(16, 0.8)))
    with pytest.raises(SystemExit, match=r"measure batch sizes \[8, 16\] again"):
        measure_run.fit_rounds(str(tmp_path))
    with open(path) as f:
        assert f.read() == fitted


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_measure_run_round_pass_cut_short_leaves_no_samples(
    tmp_path, monkeypatch
) -> None:
    """A round pass whose runs do not all finish removes its engine's sample
    files (by the header's sweep id), which hold a batch size's rounds of
    some prompt lengths only; another sweep's stay. The engine's header
    declares the batch sizes the pass serves."""
    import argparse
    import types

    from tokenspeed.runtime.entrypoints import wire_driver
    from tokenspeed.runtime.execution.drafter.eagle_harness import measure_run
    from tokenspeed.runtime.execution.drafter.eagle_harness.round_costs import (
        ROUND_SAMPLES_DIR,
        RoundTimer,
    )

    sample_dir = str(tmp_path / ROUND_SAMPLES_DIR)
    RoundTimer(sample_dir, {"sweep": "other"}).close()
    envs = []

    class Engine:
        """Writes its sweep's sample file, and aborts every request."""

        def __init__(self, argv, *, env, **kwargs) -> None:
            envs.append(env)
            sweep = env["TOKENSPEED_EAGLE_HARNESS_SWEEP_ID"]
            self.timer = RoundTimer(sample_dir, {"sweep": sweep})

        def generate(self, requests):
            done = dict(finish_reason="abort", output_ids=[], finish_details=None)
            return [types.SimpleNamespace(**done) for _ in requests]

        def shutdown(self) -> None:
            self.timer.close()

    monkeypatch.setattr(wire_driver, "WireDriver", Engine)
    monkeypatch.setattr(
        measure_run, "eagle_harness_device_chain_available", lambda: False
    )
    monkeypatch.setattr(
        measure_run, "eagle_harness_policy_verify_cap_supported", lambda: True
    )
    args = argparse.Namespace(
        model="test/model", draft_model="test/draft", run_dir=str(tmp_path),
        tp_size=1, attention_backend="mha", kv_cache_dtype="auto",
        compute_intensity="high_intensity", topk=4, num_steps=12,
        num_draft_tokens=16, start_bs=1, max_bs=32, mamba_ssm_dtype="float32",
        gpu_memory_utilization=0.85, sampling_backend="triton",
        max_cudagraph_capture_size=16, round_batch_sizes="2,8",
        round_contexts="256", round_new_tokens=8, round_token_budget=1 << 20,
    )  # fmt: skip
    with pytest.raises(SystemExit, match="finished 'abort'"):
        measure_run.measure_rounds(args, list(range(100)))
    assert envs[0]["TOKENSPEED_EAGLE_HARNESS_SWEEP_BATCH_SIZES"] == "2,8"
    assert [h["sweep"] for _, h in measure_run._sample_files(sample_dir)] == ["other"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_measure_run_sample_scan_skips_a_file_removed_meanwhile(
    tmp_path, monkeypatch
) -> None:
    """A sample file that another sweep's cleanup removes between the listing
    and the read is skipped; the scan goes on to the next file."""
    from tokenspeed.runtime.execution.drafter.eagle_harness import measure_run
    from tokenspeed.runtime.execution.drafter.eagle_harness.round_costs import (
        ROUND_SAMPLES_PREFIX,
    )

    header = {"t": "h", "time": 1.0, "sweep": "kept"}
    (tmp_path / f"{ROUND_SAMPLES_PREFIX}b.jsonl").write_text(json.dumps(header) + "\n")
    listdir = os.listdir
    gone = f"{ROUND_SAMPLES_PREFIX}a.jsonl"
    monkeypatch.setattr(measure_run.os, "listdir", lambda d: [gone, *listdir(d)])
    files = measure_run._sample_files(str(tmp_path))
    assert [h["sweep"] for _, h in files] == ["kept"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
