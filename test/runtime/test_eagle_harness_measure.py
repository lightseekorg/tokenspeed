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

from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (
    MeasureRecord,
    load_cost_data,
    load_records,
    process_cache,
    process_model,
    process_query,
    process_root_decode,
    robust_mean,
    save_records,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.verify_graphs import (
    DEFAULT_SPECULATIVE_CAPTURE_SIZE,
    keep_full_window,
    read_full_window,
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

    # Without a root decode timing the cost data has none; with one (2 us per
    # layer below 128 tokens, 4 us from there), each interval's one-row root
    # decode per verify forward: its 4 attention layers.
    assert loaded.root_decode is None
    save_records(str(test), [
        _record((2 if kv < 128 else 4) * 8 + (-1) ** (kv // 4), 8, 1, kv, "cache_root")
        for kv in range(STEP, STOP, 4)
    ])  # fmt: skip
    root_cache = str(cost / "cache_root")
    assert process_cache(
        str(test / "cache_root"), root_cache, widths=[1], max_query_length=1,
        cache_length_step=STEP, cache_length_stop=STOP, batch_size=BS, fast=True,
    ) == 0.0  # fmt: skip
    process_root_decode(
        root_cache, str(cost / "root_llm"), attention_layers=4, batch_size=BS
    )
    assert load_cost_data(str(tmp_path / "cost"))[BS].root_decode == [8.0, 16.0, 16.0]
    os.remove(cost / "root_llm" / "root_interval_2.json")
    with pytest.raises(ValueError, match="root decode"):
        load_cost_data(str(tmp_path / "cost"))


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
            verify_full_window=lambda: True,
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
    # With the engine's full-window record.
    assert read_full_window(test_dir) is True


def test_measure_run_keeps_the_engines_full_window_record_with_the_cost(
    tmp_path,
) -> None:
    """measure_run copies the engine's record of a batch (test/bs_<n>) to its
    cost (cost/bs_<n>), where offline_w reads it; a batch the engine kept no
    record for fails rather than guessing."""
    test_dir = str(tmp_path / "test" / "bs_16")
    cost_dir = str(tmp_path / "cost" / "bs_16")
    with pytest.raises(RuntimeError, match="no full-window record"):
        keep_full_window(test_dir, cost_dir)
    assert read_full_window(cost_dir) is None
    for full_window in (True, False):
        write_full_window(test_dir, full_window)
        assert keep_full_window(test_dir, cost_dir) is full_window
        assert read_full_window(cost_dir) is full_window


@pytest.mark.parametrize("attention_backend", ["mha", "trtllm"])
def test_measure_batch_times_the_root_decode_where_w0_serves_it(
    tmp_path, monkeypatch, attention_backend
) -> None:
    """Under mha, whose decode serves a W=0 round's one-row verify, a measured
    batch also times the root decode at the target's shape and keeps its
    per-forward cost (``root_llm``) for offline_w; under trtllm it times none."""
    from tokenspeed.runtime.execution.drafter.eagle_harness import measure_run

    def grid(per_layer, widths, category):
        # Per-layer attention microseconds (over 8 repeats), +-1 us jitter.
        return [
            _record(per_layer(kv) * q * 8 + (-1) ** (kv // 4), 8, q, kv, category)
            for q in widths
            for kv in range(STEP, STOP, 4)
        ]

    monkeypatch.setattr(
        measure_run, "attention_samples",
        lambda *, widths, category, **_: grid(lambda kv: 2, widths, category),
    )  # fmt: skip
    roots = []

    def root_decode_samples(**kwargs):
        roots.append(kwargs)
        return grid(lambda kv: 2 if kv < 128 else 4, [1], "cache_root")

    monkeypatch.setattr(measure_run, "root_decode_samples", root_decode_samples)
    test = tmp_path / "test" / f"bs_{BS}"

    class Engine:
        def generate(self, requests) -> None:
            # The measurement's stage samples and full-window record.
            assert len(requests) == BS
            write_full_window(str(test), False)
            save_records(str(test), [
                _record(base * q * 4 + (-1) ** kv, 4, q, kv, kind)
                for kind, widths, base in (
                    ("model_slm", [1], 100), ("model_llm", [1, 8], 1000)
                )
                for q in widths
                for kv in range(STEP, 2 * STEP)
            ])  # fmt: skip

    args = SimpleNamespace(
        compute_intensity="low_intensity", run_dir=str(tmp_path), tp_size=2,
        topk=1, num_draft_tokens=8, num_steps=2, attention_backend=attention_backend,
        kv_cache_dtype="auto", context_step=STEP, context_stop=STOP, fast=True,
    )  # fmt: skip
    target = SimpleNamespace(
        num_attention_heads=16, num_key_value_heads=4, head_dim=128,
        num_hidden_layers=4,
    )  # fmt: skip
    draft = SimpleNamespace(
        num_attention_heads=16, num_key_value_heads=4, head_dim=128,
        num_hidden_layers=1,
    )  # fmt: skip
    assert measure_run.measure_batch(args, Engine(), [1, 2, 3], BS, target, draft)
    loaded = load_cost_data(str(tmp_path / "cost"))[BS]
    if attention_backend != "mha":
        assert roots == [] and loaded.root_decode is None
        return
    # The target's per-rank heads, every full-attention layer.
    assert [(r["num_q_heads"], r["num_kv_heads"], r["head_dim"]) for r in roots] == [
        (8, 2, 128)
    ]
    assert roots[0]["kv_cache_dtype"] == torch.bfloat16
    assert loaded.root_decode == [8.0, 16.0, 16.0]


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
@pytest.mark.parametrize("kv_cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_root_decode_samples_cover_the_context_grid(kv_cache_dtype) -> None:
    from tokenspeed.runtime.execution.drafter.eagle_harness.measure_run import (
        root_decode_samples,
    )

    records = root_decode_samples(
        kv_cache_dtype=kv_cache_dtype, batch_size=2, num_q_heads=8, num_kv_heads=2,
        head_dim=128, context_step=64, context_stop=1024, fast=True, repeat=2,
    )  # fmt: skip
    # attention_samples' grid, at width 1 as the W=0 cost category.
    assert [r.cache_length for r in records] == list(range(64, 1025, 4))
    assert all(
        r.time_intervals > 0 and r.measure_count == 2 and r.query_length == 1
        and r.task_category == "cache_root" and r.batch_size == 2
        for r in records
    )  # fmt: skip


def test_a_full_window_batch_measures_full_window_verifies() -> None:
    from tokenspeed.runtime.execution.drafter.eagle_harness import measure_run

    args = SimpleNamespace(num_draft_tokens=32)
    widths = [1, 4, 8, 16, 32]
    graphed = {4: [1, 4], 8: [8], 16: [16], 32: [32]}
    rows = measure_run.measured_verify_rows(args, 16, widths, full_window=False)
    assert rows == graphed
    # The engine verified the batch at the full window (e.g. under
    # --enforce-eager): so does every width's timing.
    rows = measure_run.measured_verify_rows(args, 16, widths, full_window=True)
    assert rows == {32: widths}


def test_measure_run_engine_samples_as_serving() -> None:
    """measure_run's engine runs serving's tree rejection sampler (triton by
    default), so its rounds sample and its verifies time that sampler;
    --sampling-backend greedy keeps argmax rounds. The engine takes 0.80 of
    the GPU: a triton engine leaves a 256-request attention microbenchmark
    too little at 0.85."""
    from tokenspeed.runtime.execution.drafter.eagle_harness import measure_run
    from tokenspeed.runtime.execution.drafter.eagle_harness.config import (
        samples_trees,
    )
    from tokenspeed.runtime.utils.server_args import prepare_server_args

    argv = [
        "--model", "test/model", "--draft-model", "test/draft", "--run-dir", "/run",
        "--tp-size", "1", "--attention-backend", "mha", "--kv-cache-dtype", "auto",
        "--compute-intensity", "high_intensity", "--topk", "4", "--num-steps", "12",
        "--num-draft-tokens", "16", "--max-bs", "32", "--mamba-ssm-dtype", "float32",
    ]  # fmt: skip
    for extra, backend in (
        ([], "triton"),
        (["--sampling-backend", "greedy"], "greedy"),
    ):
        args = measure_run.parse_args(argv + extra)
        assert args.sampling_backend == backend
        server_args = prepare_server_args(measure_run.engine_argv(args, 4096))
        assert server_args.sampling_backend == backend
        assert server_args.gpu_memory_utilization == 0.80
        assert server_args.speculative_exec_mode == 2
        assert samples_trees(server_args) is (backend != "greedy")


@pytest.mark.parametrize(
    ("gpu_memory_mib", "capture_size"),
    [(192_000, DEFAULT_SPECULATIVE_CAPTURE_SIZE), (16_000, 8)],
)
def test_speculative_serving_graphs_batches_up_to_its_capture_size(
    monkeypatch, gpu_memory_mib: int, capture_size: int
) -> None:
    """Speculative serving's decode graphs reach its default capture size
    (offline_w's for cost data without the full-window record) on GPUs of
    25 GB or more, 8 on a smaller one with fewer than four ranks."""
    from tokenspeed.runtime.execution.drafter.eagle_harness.config import (
        decode_graph_floors,
    )
    from tokenspeed.runtime.utils import server_args as server_args_module

    for name in ("get_amdgpu_memory_capacity", "get_nvgpu_memory_capacity"):
        monkeypatch.setattr(server_args_module, name, lambda: gpu_memory_mib)
    server_args = server_args_module.ServerArgs(
        model="test/model",
        speculative_algorithm="EAGLE4",
        speculative_eagle_topk=4,
        speculative_num_steps=12,
        speculative_num_draft_tokens=16,
        speculative_exec_mode=0,
        speculative_data_path="/cost/data",
        sampling_backend="triton",
        max_num_seqs=32,
    )
    assert server_args.max_cudagraph_capture_size == capture_size
    padded = [bs for bs, _ in decode_graph_floors(server_args)]
    assert max(padded) == min(capture_size, 32)


def test_measure_run_engine_runs_at_the_given_capture_size(monkeypatch) -> None:
    """measure_run's engine graphs batches up to --max-cudagraph-capture-size,
    as serving does; without it, up to the server's default."""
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
    monkeypatch.setattr(measure_run, "measure_batch", lambda *_: True)
    argv = [
        "--model", "target", "--draft-model", "draft", "--run-dir", "run",
        "--tp-size", "1", "--attention-backend", "mha", "--kv-cache-dtype", "auto",
        "--compute-intensity", "high_intensity", "--topk", "4", "--num-steps", "12",
        "--num-draft-tokens", "16", "--start-bs", "8", "--max-bs", "8",
        "--mamba-ssm-dtype", "float32",
    ]  # fmt: skip
    measure_run.main(argv)
    measure_run.main(argv + ["--max-cudagraph-capture-size", "256"])
    assert "--max-cudagraph-capture-size" not in engines[0]
    assert engines[1][-2:] == ["--max-cudagraph-capture-size", "256"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
