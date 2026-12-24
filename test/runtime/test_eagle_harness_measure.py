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
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci
from tokenspeed_kernel.selection import NoKernelFoundError

from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (
    MeasureRecord,
    load_cost_data,
    load_records,
    process_cache,
    process_model,
    process_query,
    robust_mean,
    save_records,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.verify_graphs import (
    read_full_window,
    verify_graph_width,
    write_full_window,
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
    test_dir = ranks[0].write_model_records(True)
    counts = {
        category: sum(
            len(load_records(os.path.join(test_dir, category, name)))
            for name in os.listdir(os.path.join(test_dir, category))
        )
        for category in ("model_slm", "model_llm")
    }
    assert counts == {"model_slm": MEASURED_ROUNDS, "model_llm": MEASURED_ROUNDS}
    # With the engine's full-window record.
    assert read_full_window(test_dir) is True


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


def test_a_full_window_batch_measures_full_window_verifies() -> None:
    widths = [1, 4, 8, 16, 32]
    graphed = [verify_graph_width(w, 32, full_only=False) for w in widths]
    assert graphed == [8, 8, 8, 16, 32]
    # The engine verified the batch at the full window: so does every timing.
    full = [verify_graph_width(w, 32, full_only=True) for w in widths]
    assert full == [32] * len(widths)


def test_measure_batch_times_each_verify_graph_per_its_full_window_record(
    tmp_path, monkeypatch
) -> None:
    from tokenspeed.runtime.execution.drafter.eagle_harness import measure_run

    class Timed(Exception):
        pass

    timed = []

    def attention_samples(*, rows, widths, category, **_):
        if category == "cache_slm":
            raise Timed
        timed.append((rows, widths))
        return []

    class Engine:
        def __init__(self, full_window: bool | None) -> None:
            self.full_window = full_window

        def generate(self, requests) -> None:
            if self.full_window is not None:
                write_full_window(str(tmp_path / "test" / "bs_16"), self.full_window)

    monkeypatch.setattr(measure_run, "attention_samples", attention_samples)
    args = SimpleNamespace(
        run_dir=str(tmp_path), compute_intensity="high_intensity", tp_size=1,
        topk=4, num_steps=12, num_draft_tokens=16, fast=True, context_step=1024,
        context_stop=4096, attention_backend="mha", kv_cache_dtype="auto",
    )  # fmt: skip
    model = SimpleNamespace(
        num_attention_heads=8, num_key_value_heads=2, head_dim=128, num_hidden_layers=2
    )
    cost_dir = str(tmp_path / "cost" / "bs_16")
    setup = {"tp_size": 1, "topk": 4}
    with pytest.raises(RuntimeError, match="no full-window record"):
        measure_run.measure_batch(
            args, Engine(None), [1, 2, 3], 16, model, model, setup
        )
    assert read_full_window(cost_dir) is None
    with open(tmp_path / "config" / "measure_config.json") as f:
        assert json.load(f) == {"batch_size": 16, "tp_size": 1, "topk": 4}
    # Verify widths 1, 4, 8 and 16 at bs 16 (high intensity), window 16.
    for full_window, graphs in (
        (True, [(16, [1, 4, 8, 16])]),
        (False, [(8, [1, 4, 8]), (16, [16])]),
    ):
        timed.clear()
        with pytest.raises(Timed):
            measure_run.measure_batch(
                args, Engine(full_window), [1, 2, 3], 16, model, model, setup
            )
        # No cost for a batch whose timing failed: serving loads none, and a
        # retry may measure another setup.
        assert not (tmp_path / "cost").exists()
        assert timed == graphs
    # A measured batch keeps the engine's record with its cost.
    monkeypatch.setattr(measure_run, "attention_samples", lambda **_: [])
    for name, value in (
        ("save_records", None),
        ("process_cache", 0.0),
        ("process_query", 0.0),
        ("process_model", None),
    ):
        monkeypatch.setattr(measure_run, name, lambda *_, v=value, **__: v)
    assert measure_run.measure_batch(
        args, Engine(False), [1, 2, 3], 16, model, model, setup
    )
    assert read_full_window(cost_dir) is False


def _measure_run_engines(
    monkeypatch, *argvs: list[str], measure_batch=lambda *_: True
) -> list[list[str]]:
    import transformers

    from tokenspeed.runtime.configs import model_config
    from tokenspeed.runtime.entrypoints import wire_driver
    from tokenspeed.runtime.execution.drafter.eagle_harness import measure_run
    from tokenspeed.runtime.utils import hf_transformers_utils

    engines = []

    class Engine:
        def __init__(self, args, **_) -> None:
            engines.append(args)

        def shutdown(self) -> None:
            pass

    def tokenizer(*_, **__):
        return lambda text, add_special_tokens: {"input_ids": [1, 2, 3]}

    monkeypatch.setattr(wire_driver, "WireDriver", Engine)
    monkeypatch.setattr(hf_transformers_utils, "get_config", lambda *_, **__: None)
    monkeypatch.setattr(model_config, "get_hf_text_config", lambda config: config)
    monkeypatch.setattr(
        transformers.AutoConfig, "from_pretrained", lambda *_, **__: None
    )
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer)
    monkeypatch.setattr(measure_run, "measure_batch", measure_batch)
    for argv in argvs:
        measure_run.main(argv)
    return engines


def test_measure_run_engine_samples_as_serving(monkeypatch) -> None:
    from tokenspeed.runtime.execution.drafter.eagle_harness.config import (
        uses_sampled_trees,
    )
    from tokenspeed.runtime.utils.server_args import prepare_server_args

    argv = [
        "--model", "test/model", "--draft-model", "test/draft", "--run-dir", "/run",
        "--tp-size", "1", "--attention-backend", "mha", "--kv-cache-dtype", "auto",
        "--compute-intensity", "high_intensity", "--topk", "4", "--num-steps", "12",
        "--num-draft-tokens", "16", "--max-bs", "32", "--mamba-ssm-dtype", "float32",
    ]  # fmt: skip
    engines = _measure_run_engines(
        monkeypatch, argv, argv + ["--sampling-backend", "greedy"]
    )
    for engine, backend in zip(engines, ("triton", "greedy"), strict=True):
        server_args = prepare_server_args(engine)
        assert server_args.sampling_backend == backend
        assert server_args.gpu_memory_utilization == 0.80
        assert server_args.speculative_exec_mode == 2
        assert uses_sampled_trees(server_args) is (backend != "greedy")


def test_measure_run_refuses_sampled_rows_past_the_limit_up_front(
    monkeypatch,
) -> None:
    from tokenspeed.runtime.execution.drafter.eagle_harness import measure_run

    # AMD CDNA's tree cap, so the row limit binds on every platform.
    monkeypatch.setattr(measure_run, "max_batch_size", lambda intensity: 256)
    argv = [
        "--model", "test/model", "--draft-model", "test/draft", "--run-dir", "/run",
        "--tp-size", "1", "--attention-backend", "mha", "--kv-cache-dtype", "auto",
        "--compute-intensity", "high_intensity", "--topk", "8", "--num-steps", "13",
        "--num-draft-tokens", "64", "--mamba-ssm-dtype", "float32",
    ]  # fmt: skip
    assert measure_run.eagle_harness_sampled_max_rows() == 1024
    for backend in ("triton", "flashinfer"):
        with pytest.raises(
            SystemExit,
            match=r"got 256 \* 8: lower --max-bs or measure argmax rounds with "
            "--sampling-backend greedy",
        ):
            measure_run.main(argv + ["--max-bs", "256", "--sampling-backend", backend])
    greedy = argv + ["--max-bs", "256", "--sampling-backend", "greedy"]
    engines = _measure_run_engines(monkeypatch, argv + ["--max-bs", "128"], greedy)
    assert len(engines) == 2

    # A platform without the sampled-tree kernels, which has no sampled-row
    # limit to resolve either, measures argmax rounds only.
    def no_kernel() -> int:
        raise NoKernelFoundError("eagle_harness_sample_children")

    monkeypatch.setattr(
        measure_run, "eagle_harness_sampled_trees_available", lambda: False
    )
    monkeypatch.setattr(measure_run, "eagle_harness_sampled_max_rows", no_kernel)
    with pytest.raises(SystemExit, match="--sampling-backend greedy"):
        measure_run.main(argv + ["--max-bs", "8"])
    assert len(_measure_run_engines(monkeypatch, greedy)) == 1


def test_measure_run_refuses_tree_steps_no_server_takes() -> None:
    from tokenspeed.runtime.execution.drafter.eagle_harness import measure_run

    # Exec mode 2 runs 33-64 steps, but no server decides such rounds, and a
    # tree serves only cost data of its own step count.
    argv = [
        "--model", "target", "--draft-model", "draft", "--run-dir", "run",
        "--tp-size", "1", "--attention-backend", "mha", "--kv-cache-dtype", "auto",
        "--compute-intensity", "high_intensity", "--topk", "2", "--num-steps", "33",
        "--num-draft-tokens", "64", "--max-bs", "8", "--mamba-ssm-dtype", "float32",
    ]  # fmt: skip
    with pytest.raises(
        SystemExit, match="--num-steps 33: servers decide tree rounds for at most 32"
    ):
        measure_run.main(argv)


def test_measure_run_refuses_a_batch_range_without_cost_batch_sizes() -> None:
    from tokenspeed.runtime.execution.drafter.eagle_harness import measure_run

    argv = [
        "--model", "target", "--draft-model", "draft", "--run-dir", "run",
        "--tp-size", "1", "--attention-backend", "mha", "--kv-cache-dtype", "auto",
        "--compute-intensity", "high_intensity", "--topk", "4", "--num-steps", "12",
        "--num-draft-tokens", "16", "--start-bs", "9", "--max-bs", "11",
        "--mamba-ssm-dtype", "float32",
    ]  # fmt: skip
    with pytest.raises(
        SystemExit,
        match="--start-bs 9 to --max-bs 11 holds none of the measured batch "
        "sizes 1, 2, 3,",
    ):
        measure_run.main(argv)


def test_measure_run_measures_one_setup_per_run_directory(
    tmp_path, monkeypatch
) -> None:
    from tokenspeed.runtime.execution.drafter.eagle_harness import measure_run

    argv = [
        "--model", "target", "--draft-model", "draft", "--run-dir", str(tmp_path),
        "--tp-size", "1", "--attention-backend", "mha", "--kv-cache-dtype", "auto",
        "--compute-intensity", "high_intensity", "--topk", "4", "--num-steps", "12",
        "--num-draft-tokens", "16", "--start-bs", "8", "--max-bs", "8",
        "--mamba-ssm-dtype", "float32", "--sampling-backend", "greedy",
    ]  # fmt: skip
    setups = []

    def measure_batch(*args) -> bool:
        setups.append(args[-1])
        return True

    _measure_run_engines(monkeypatch, argv, measure_batch=measure_batch)
    assert setups[0]["tp_size"] == 1 and setups[0]["num_draft_tokens"] == 16
    assert setups[0]["max_cudagraph_capture_size"] is None
    os.makedirs(tmp_path / "cost" / "bs_8")
    os.makedirs(tmp_path / "config")
    record = tmp_path / "config" / "measure_config.json"
    record.write_text(json.dumps({"batch_size": 8, **setups[0]}))
    measure_run.main(argv)  # the same setup measures on
    assert len(setups) == 2
    for flags, keys in (
        (["--topk", "2"], "topk"),
        (["--max-cudagraph-capture-size", "256"], "max_cudagraph_capture_size"),
        (["--tp-size", "2", "--kv-cache-dtype", "fp8_e4m3"], "tp_size, kv_cache"),
    ):
        with pytest.raises(SystemExit, match=rf"another \(or an unrecorded\) {keys}"):
            measure_run.main(argv + flags)
    # An older measure_run recorded the TP size only.
    record.write_text('{"batch_size": 8, "tp_size": 1}')
    older = r"unrecorded\) model, draft_model, platform, attention_backend"
    with pytest.raises(SystemExit, match=older):
        measure_run.main(argv)
    assert len(setups) == 2


def test_measure_run_engine_runs_at_the_given_capture_size(monkeypatch) -> None:
    argv = [
        "--model", "target", "--draft-model", "draft", "--run-dir", "run",
        "--tp-size", "1", "--attention-backend", "mha", "--kv-cache-dtype", "auto",
        "--compute-intensity", "high_intensity", "--topk", "4", "--num-steps", "12",
        "--num-draft-tokens", "16", "--start-bs", "8", "--max-bs", "8",
        "--mamba-ssm-dtype", "float32",
    ]  # fmt: skip
    engines = _measure_run_engines(
        monkeypatch, argv, argv + ["--max-cudagraph-capture-size", "256"]
    )
    assert "--max-cudagraph-capture-size" not in engines[0]
    assert engines[1][-2:] == ["--max-cudagraph-capture-size", "256"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
