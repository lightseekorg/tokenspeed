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

"""Behavioral unit tests for tokenspeed_kernel.collection_stats."""

from __future__ import annotations

import gzip
import json
import logging
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from unittest import mock

import pytest
import tokenspeed_kernel.collection_stats as collection_stats
from tokenspeed_kernel._profile_report_assets import REPORT_ASSETS
from tokenspeed_kernel.collection_stats import (
    ReportLoadError,
    ReportSemantics,
    _ReportCache,
    build_collection_stats,
    detect_run_files,
    diagnose_bottleneck,
    discover_runs,
    export_html_report,
    main,
    make_http_server,
    register_report_semantics,
    render_html_report,
    unregister_report_semantics,
)


def _write_synthetic_run(
    run_dir: Path,
    *,
    run_id: str = "demo-decode-bs8",
    include_trace: bool = True,
) -> Path:
    util_dir = run_dir / "utilization"
    util_dir.mkdir(parents=True, exist_ok=True)
    trace_path = util_dir / "rank-0.cupti.trace.json.gz"
    util_path = util_dir / "rank-0.cupti-utilization.json"

    scopes = []
    trace_events = []

    for step_idx, (step_id, l0_dur_ns, moe_dur_ns) in enumerate(
        [
            (f"{run_id}:r0:s10", 500_000.0, 200_000.0),
            (f"{run_id}:r0:s11", 520_000.0, 220_000.0),
        ]
    ):
        iter_id = 10 + step_idx
        base_ts_us = 1000.0 + step_idx * 2000.0
        attn_dur_ns = 180_000.0
        a2a_dur_ns = 60_000.0
        lm_head_dur_ns = 100_000.0
        model_dur_ns = l0_dur_ns + lm_head_dur_ns

        model_lbl = "layer=None | DemoCausalLM.forward | rank=0 iter=0 call=0 | ts.profile/demo/0/layer/0/None/0/None"
        l0_lbl = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/demo/0/layer/0/0/0/None"
        attn_lbl = "layer=0 | op=attention.flash_attn | rank=0 iter=0 call=0 | ts.profile/demo/0/op/0/0/0/0"
        a2a1_lbl = "layer=0 | op=communication.all_to_all | rank=0 iter=0 call=1 | ts.profile/demo/0/op/0/0/0/1"
        moe_lbl = "layer=0 | op=moe.experts | rank=0 iter=0 call=2 | ts.profile/demo/0/op/0/0/0/2"
        a2a2_lbl = "layer=0 | op=communication.all_to_all | rank=0 iter=0 call=3 | ts.profile/demo/0/op/0/0/0/3"
        lm_lbl = "layer=None | op=gemm.linear_proj | rank=0 iter=0 call=4 | ts.profile/demo/0/op/0/None/0/4"
        draft_model_lbl = "layer=None | DemoDraftModel.forward | rank=0 iter=0 call=1 | ts.profile/demo/0/layer/0/None/1/None"
        draft_l0_lbl = "layer=0 | draft.layers.0 | rank=0 iter=0 call=1 | ts.profile/demo/0/layer/0/0/1/None"
        draft_op_lbl = "layer=0 | op=gemm.linear_proj | rank=0 iter=0 call=0 | ts.profile/demo/0/op/0/0/1/0"

        scopes.extend(
            [
                {
                    "kind": "layer",
                    "trace_label": model_lbl,
                    "layer_id": None,
                    "occurrence": 0,
                    "iter_id": iter_id,
                    "step_id": step_id,
                    "gpu_duration_ns": model_dur_ns,
                    "gpu_active_ns": model_dur_ns - 20_000.0,
                    "op_count": 5,
                    "covered_op_count": 5,
                    "useful_flops": 6.0e10,
                    "estimated_hbm_bytes": 4.0e8,
                    "mfu_total": 0.12,
                    "estimated_mbu": 0.45,
                    "estimated_comm_utilization": 0.02,
                },
                {
                    "kind": "layer",
                    "trace_label": l0_lbl,
                    "layer_id": 0,
                    "occurrence": 0,
                    "iter_id": iter_id,
                    "step_id": step_id,
                    "gpu_duration_ns": l0_dur_ns,
                    "gpu_active_ns": l0_dur_ns - 15_000.0,
                    "op_count": 4,
                    "covered_op_count": 4,
                    "useful_flops": 5.0e10,
                    "estimated_hbm_bytes": 3.5e8,
                    "mfu_total": 0.11,
                    "estimated_mbu": 0.44,
                    "estimated_comm_utilization": 0.02,
                },
                {
                    "kind": "op",
                    "trace_label": attn_lbl,
                    "layer_id": 0,
                    "occurrence": 0,
                    "iter_id": iter_id,
                    "step_id": step_id,
                    "gpu_duration_ns": attn_dur_ns,
                    "gpu_active_ns": attn_dur_ns,
                    "op_count": 1,
                    "covered_op_count": 1,
                    "useful_flops": 2.0e10,
                    "estimated_hbm_bytes": 1.0e8,
                    "mfu_total": 0.25,
                    "mfu_by_compute_type": {"bf16_tensor": 0.25},
                    "estimated_mbu": 0.12,
                    "no_model_float_compute": False,
                },
                {
                    "kind": "op",
                    "trace_label": a2a1_lbl,
                    "layer_id": 0,
                    "occurrence": 0,
                    "iter_id": iter_id,
                    "step_id": step_id,
                    "gpu_duration_ns": a2a_dur_ns,
                    "gpu_active_ns": a2a_dur_ns,
                    "op_count": 1,
                    "covered_op_count": 1,
                    "useful_flops": 0,
                    "estimated_hbm_bytes": 0,
                    "mfu_total": 0.0,
                    "estimated_mbu": None,
                    "estimated_comm_utilization": 0.05,
                    "collective_count": 1,
                    "no_model_float_compute": True,
                },
                {
                    "kind": "op",
                    "trace_label": moe_lbl,
                    "layer_id": 0,
                    "occurrence": 0,
                    "iter_id": iter_id,
                    "step_id": step_id,
                    "gpu_duration_ns": moe_dur_ns,
                    "gpu_active_ns": moe_dur_ns,
                    "op_count": 1,
                    "covered_op_count": 1,
                    "useful_flops": 3.0e10,
                    "estimated_hbm_bytes": 2.5e8,
                    "mfu_total": 0.08,
                    "mfu_by_compute_type": {"fp8_e4m3_tensor": 0.08},
                    "estimated_mbu": 0.72,
                    "no_model_float_compute": False,
                },
                {
                    "kind": "op",
                    "trace_label": a2a2_lbl,
                    "layer_id": 0,
                    "occurrence": 0,
                    "iter_id": iter_id,
                    "step_id": step_id,
                    "gpu_duration_ns": a2a_dur_ns,
                    "gpu_active_ns": a2a_dur_ns,
                    "op_count": 1,
                    "covered_op_count": 1,
                    "useful_flops": 0,
                    "estimated_hbm_bytes": 0,
                    "mfu_total": 0.0,
                    "estimated_mbu": None,
                    "estimated_comm_utilization": 0.04,
                    "collective_count": 1,
                    "no_model_float_compute": True,
                },
                {
                    "kind": "op",
                    "trace_label": lm_lbl,
                    "layer_id": None,
                    "occurrence": 0,
                    "iter_id": iter_id,
                    "step_id": step_id,
                    "gpu_duration_ns": lm_head_dur_ns,
                    "gpu_active_ns": lm_head_dur_ns,
                    "op_count": 1,
                    "covered_op_count": 1,
                    "useful_flops": 1.0e10,
                    "estimated_hbm_bytes": 5.0e7,
                    "mfu_total": 0.15,
                    "mfu_by_compute_type": {"bf16_tensor": 0.15},
                    "estimated_mbu": 0.80,
                    "no_model_float_compute": False,
                },
                {
                    "kind": "layer",
                    "trace_label": draft_model_lbl,
                    "layer_id": None,
                    "occurrence": 1,
                    "iter_id": iter_id,
                    "step_id": step_id,
                    "gpu_duration_ns": 80_000.0,
                    "gpu_active_ns": 78_000.0,
                    "op_count": 1,
                    "covered_op_count": 1,
                },
                {
                    "kind": "layer",
                    "trace_label": draft_l0_lbl,
                    "layer_id": 0,
                    "occurrence": 1,
                    "iter_id": iter_id,
                    "step_id": step_id,
                    "gpu_duration_ns": 75_000.0,
                    "gpu_active_ns": 73_000.0,
                    "op_count": 1,
                    "covered_op_count": 1,
                },
                {
                    "kind": "op",
                    "trace_label": draft_op_lbl,
                    "layer_id": 0,
                    "occurrence": 1,
                    "iter_id": iter_id,
                    "step_id": step_id,
                    "gpu_duration_ns": 70_000.0,
                    "gpu_active_ns": 70_000.0,
                    "op_count": 1,
                    "covered_op_count": 1,
                    "useful_flops": 4.0e9,
                    "estimated_hbm_bytes": 6.0e7,
                    "mfu_total": 0.06,
                    "mfu_by_compute_type": {"bf16_tensor": 0.06},
                    "estimated_mbu": 0.65,
                    "no_model_float_compute": False,
                },
            ]
        )

        if include_trace:
            trace_events.extend(
                [
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Model",
                        "ts": base_ts_us,
                        "dur": model_dur_ns / 1e3,
                        "name": "Model",
                        "args": {"scope": model_lbl, "step_id": step_id},
                    },
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Layer",
                        "ts": base_ts_us,
                        "dur": l0_dur_ns / 1e3,
                        "name": "L0",
                        "args": {
                            "scope": l0_lbl,
                            "step_id": step_id,
                            "bottleneck_resource": "hbm",
                            "roofline_efficiency": 0.52,
                            "io_amplification": 1.15,
                        },
                    },
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": base_ts_us + 2.0,
                        "dur": attn_dur_ns / 1e3,
                        "name": "attention.flash_attn",
                        "args": {"scope": attn_lbl, "step_id": step_id},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 7",
                        "ts": base_ts_us + 4.0,
                        "dur": 170.0,
                        "name": "flash_attn_fwd_kernel",
                        "args": {
                            "stream": 7,
                            "grid": [64, 1, 1],
                            "block": [128, 1, 1],
                            "registers per thread": 96,
                            "shared memory": 32768,
                        },
                    },
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": base_ts_us + 185.0,
                        "dur": a2a_dur_ns / 1e3,
                        "name": "a2a1",
                        "args": {"scope": a2a1_lbl, "step_id": step_id},
                    },
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": base_ts_us + 250.0,
                        "dur": moe_dur_ns / 1e3,
                        "name": "moe.experts",
                        "args": {"scope": moe_lbl, "step_id": step_id},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 7",
                        "ts": base_ts_us + 255.0,
                        "dur": (moe_dur_ns / 1e3) - 10.0,
                        "name": "grouped_moe_gemm_kernel",
                        "args": {
                            "stream": 7,
                            "grid": [128, 1, 1],
                            "block": [256, 1, 1],
                            "registers per thread": 128,
                            "shared memory": 65536,
                        },
                    },
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": base_ts_us + 475.0,
                        "dur": a2a_dur_ns / 1e3,
                        "name": "a2a2",
                        "args": {"scope": a2a2_lbl, "step_id": step_id},
                    },
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": base_ts_us + l0_dur_ns / 1e3 + 2.0,
                        "dur": lm_head_dur_ns / 1e3,
                        "name": "gemm.linear_proj",
                        "args": {"scope": lm_lbl, "step_id": step_id},
                    },
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Model",
                        "ts": base_ts_us + model_dur_ns / 1e3 + 20.0,
                        "dur": 80.0,
                        "name": "DraftModel",
                        "args": {"scope": draft_model_lbl, "step_id": step_id},
                    },
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Layer",
                        "ts": base_ts_us + model_dur_ns / 1e3 + 22.0,
                        "dur": 75.0,
                        "name": "DraftL0",
                        "args": {"scope": draft_l0_lbl, "step_id": step_id},
                    },
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": base_ts_us + model_dur_ns / 1e3 + 24.0,
                        "dur": 70.0,
                        "name": "draft_gemm",
                        "args": {"scope": draft_op_lbl, "step_id": step_id},
                    },
                ]
            )

    util_payload = {
        "schema": "tokenspeed.cupti_utilization/v1",
        "run_id": run_id,
        "rank": 0,
        "hardware": {
            "name": "NVIDIA H200 SXM 141GB",
            "hbm_bytes_per_second": 4_800_000_000_000,
            "compute_flops_per_second": {
                "bf16_tensor": 989_500_000_000_000,
                "fp8_e4m3_tensor": 1_979_000_000_000_000,
                "tf32_tensor": 494_500_000_000_000,
                "fp32_simt": 67_000_000_000_000,
            },
        },
        "replays": 2,
        "dropped_records": 0,
        "parse_errors": 0,
        "observer_overhead_ns": 10_000,
        "uncovered_gpu_duration_ns": 5_000,
        "uncovered_kernels": [{"name": "misc_helper_kernel", "gpu_duration_ns": 5_000}],
        "scopes": scopes,
    }
    util_path.write_text(json.dumps(util_payload), encoding="utf-8")
    if include_trace:
        with gzip.open(trace_path, "wt", encoding="utf-8") as fp:
            json.dump({"traceEvents": trace_events}, fp)
    return run_dir


def test_build_collection_stats_averages_steps_and_links_kernels(
    tmp_path: Path,
) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run_a")
    rep = build_collection_stats(run_dir)

    assert rep["schema"] == "tokenspeed.collection_stats/v1"
    assert rep["phase"] == "Decode / Verify"
    assert rep["has_trace"] is True
    assert len(rep["steps"]) == 2

    all_view = rep["views"]["all"]
    assert all_view["step_count"] == 2
    # Main E2E average: (600 us + 620 us) / 2 = 610 us = 0.61 ms
    assert all_view["summary"]["main_e2e_ms"] == pytest.approx(0.61, abs=1e-3)
    assert all_view["summary"]["draft_e2e_ms"] == pytest.approx(0.08, abs=1e-3)

    # Functional module breakdown separates MoE, Attention, Comm, LM Head and excludes Draft
    mod_map = {c["module"]: c for c in all_view["module_composition"]}
    assert set(["MoE", "Attention", "Comm", "LM Head / Emb"]).issubset(mod_map.keys())
    assert "Draft" not in mod_map
    assert mod_map["MoE"]["dur_ms"] == pytest.approx(0.21, abs=1e-3)

    # Layer 0 ops are sorted by duration, preserve Dispatch vs Combine, and link CUDA kernels
    l0 = next(layer for layer in all_view["layers"] if layer["key"] == "model.layers.0")
    assert l0["dur_us"] == pytest.approx(510.0, abs=0.1)
    assert l0["bottleneck_resource"] == "hbm"
    assert l0["timeline"] is not None
    assert len(l0["timeline"]["kernels"]) == 2

    op_names = [o["friendly_name"] for o in l0["ops_grouped"]]
    assert op_names[0] == "experts"
    assert "all to all (Dispatch)" in op_names
    assert "all to all (Combine)" in op_names

    moe_op = l0["ops_grouped"][0]
    assert moe_op["dur_us"] == pytest.approx(210.0, abs=0.1)
    assert moe_op["layer_ratio_pct"] == pytest.approx(210.0 / 510.0 * 100.0, abs=0.2)
    assert moe_op["e2e_ratio_pct"] == pytest.approx(210.0 / 610.0 * 100.0, abs=0.2)
    assert moe_op["kernels"][0]["short_name"] == "grouped_moe_gemm_kernel"
    assert moe_op["kernels"][0]["grid"] == [128, 1, 1]


def test_export_standalone_html_has_no_cdn_and_escapes_script_tags(
    tmp_path: Path,
) -> None:
    run_dir = _write_synthetic_run(
        tmp_path / "run_escape", run_id="decode-</script><img-test>"
    )
    out_html = export_html_report(run_dir, tmp_path / "out.html")
    html = out_html.read_text(encoding="utf-8")

    assert "<!DOCTYPE html>" in html
    assert "window.TSRoofline" in html
    assert "window.TSTimeline" in html
    assert 'href="http' not in html
    assert 'src="http' not in html
    # Raw </script> inside JSON must be escaped as <\/script>
    assert "decode-<\\/script>" in html


def test_pluggable_report_semantics_hook_refines_layer_and_ops(tmp_path: Path) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run_plugin")

    def custom_layer(ops, module_name, is_draft):
        if is_draft:
            return ("Draft", "Custom Draft", "#0891B2")
        return ("HybridBlock", "Custom Hybrid Layer", "#7C3AED")

    def custom_ops(ops, layer_type, is_draft):
        if is_draft:
            return
        for o in ops:
            if o["op_name"] == "moe.experts":
                o["friendly_name"] = "Custom Routed MoE"
                o["semantic_key"] = "Custom Routed MoE::moe.experts"

    plugin = ReportSemantics(
        name="unit_test_custom",
        classify_layer=custom_layer,
        label_layer_ops=custom_ops,
    )
    register_report_semantics(plugin)
    try:
        rep = build_collection_stats(run_dir, semantics="unit_test_custom")
        v = rep["views"]["all"]
        l0 = next(layer for layer in v["layers"] if layer["key"] == "model.layers.0")
        assert l0["layer_type"] == "HybridBlock"
        assert l0["ops_grouped"][0]["friendly_name"] == "Custom Routed MoE"
        assert any(lt["label"] == "Custom Hybrid Layer" for lt in v["layer_types"])
    finally:
        unregister_report_semantics("unit_test_custom")

    with pytest.raises(KeyError):
        build_collection_stats(run_dir, semantics="nonexistent_plugin")


def test_missing_or_invalid_input_fails_explicitly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_collection_stats(tmp_path / "empty_dir")

    bad_dir = tmp_path / "bad_run" / "utilization"
    bad_dir.mkdir(parents=True)
    (bad_dir / "rank-0.cupti-utilization.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="missing 'scopes'"):
        build_collection_stats(tmp_path / "bad_run")


def test_cli_and_http_server_endpoints(tmp_path: Path) -> None:
    _write_synthetic_run(tmp_path / "run_one", run_id="prefill-run-one")
    _write_synthetic_run(
        tmp_path / "run_two", run_id="decode-run-two", include_trace=False
    )

    runs = discover_runs(tmp_path)
    assert len(runs) == 2

    out_html = tmp_path / "cli_report.html"
    out_json = tmp_path / "cli_report.json"
    main([str(tmp_path / "run_one"), "-o", str(out_html), "--json", str(out_json)])
    assert out_html.is_file()
    assert json.loads(out_json.read_text(encoding="utf-8"))["phase"] == "Prefill"

    server = make_http_server(tmp_path, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            assert b"__INITIAL_REPORT__" in resp.read()
        with urllib.request.urlopen(f"{base}/api/runs", timeout=5) as resp:
            assert resp.status == 200
            assert len(json.loads(resp.read())) == 2
        with urllib.request.urlopen(
            f"{base}/api/report?run=run_two", timeout=5
        ) as resp:
            assert resp.status == 200
            data = json.loads(resp.read())
            assert data["has_trace"] is False
        with urllib.request.urlopen(
            f"{base}/api/export?run=run_one", timeout=5
        ) as resp:
            assert resp.status == 200
            assert b"window.TSRoofline" in resp.read()
        with urllib.request.urlopen(f"{base}/static/style.css", timeout=5) as resp:
            assert resp.status == 200
            assert b"--bg-page" in resp.read()
        with pytest.raises(urllib.error.HTTPError) as exc_nf:
            urllib.request.urlopen(f"{base}/api/report?run=missing", timeout=5)
        assert exc_nf.value.code == 404
        with pytest.raises(urllib.error.HTTPError) as exc_forb:
            urllib.request.urlopen(f"{base}/static/..%2Fcollection_stats.py", timeout=5)
        assert exc_forb.value.code in (403, 404)
    finally:
        server.shutdown()
        server.server_close()


def test_render_html_report_escapes_title_xss(tmp_path: Path) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run_xss")
    rep = build_collection_stats(run_dir)
    rep["run_dir_name"] = "</title><script>alert(1)</script>"
    doc = render_html_report(rep, available_runs=[], inline_assets=True)
    assert "</title><script>alert(1)</script>" not in doc
    assert "&lt;/title&gt;&lt;script&gt;alert(1)&lt;/script&gt;" in doc


def test_missing_hardware_peaks_stay_none_without_h200_fallback(tmp_path: Path) -> None:
    util_dir = tmp_path / "hw_partial" / "utilization"
    util_dir.mkdir(parents=True)
    step_id = "run:r0:s0"
    model_lbl = (
        "layer=None | DemoCausalLM.forward | rank=0 iter=0 call=0 | ts.profile/m"
    )
    l0_lbl = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/l0"
    op_lbl = "layer=0 | op=gemm.linear_proj | rank=0 iter=0 call=0 | ts.profile/op0"
    payload = {
        "schema": "tokenspeed.cupti_utilization/v1",
        "run_id": "partial-hw-decode",
        "rank": 0,
        "hardware": {
            "name": "Custom Accelerator",
            "hbm_bytes_per_second": None,
            "compute_flops_per_second": {"bf16_tensor": 250_000_000_000_000},
        },
        "scopes": [
            {
                "kind": "layer",
                "trace_label": model_lbl,
                "layer_id": None,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": step_id,
                "gpu_duration_ns": 100_000.0,
                "op_count": 1,
                "covered_op_count": 1,
                "useful_flops": 1.0e10,
                "estimated_hbm_bytes": 1.0e8,
            },
            {
                "kind": "layer",
                "trace_label": l0_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": step_id,
                "gpu_duration_ns": 100_000.0,
                "op_count": 1,
                "covered_op_count": 1,
                "useful_flops": 1.0e10,
                "estimated_hbm_bytes": 1.0e8,
            },
            {
                "kind": "op",
                "trace_label": op_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": step_id,
                "gpu_duration_ns": 100_000.0,
                "op_count": 1,
                "covered_op_count": 1,
                "useful_flops": 1.0e10,
                "estimated_hbm_bytes": 1.0e8,
                "mfu_total": None,
                "mfu_by_compute_type": {},
                "estimated_mbu": None,
                "no_model_float_compute": False,
            },
        ],
    }
    (util_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    rep = build_collection_stats(tmp_path / "hw_partial")
    hw = rep["hardware"]
    assert hw["hbm_tbs"] is None
    assert hw["bf16_tflops"] == pytest.approx(250.0)
    assert hw["fp8_tflops"] is None
    assert hw["tf32_tflops"] is None
    assert hw["fp32_tflops"] is None
    assert hw["ridge_bf16"] is None
    assert hw["ridge_fp8"] is None

    op = rep["views"]["all"]["layers"][0]["ops_grouped"][0]
    assert op["peak_tflops"] is None
    assert op["bottleneck"]["code"] == "unknown"

    # Direct check of diagnose_bottleneck with missing ridge / mbu
    assert (
        diagnose_bottleneck(0.2, None, None, 100.0, None, False, False, 1.0)["code"]
        == "unknown"
    )
    assert (
        diagnose_bottleneck(None, None, None, None, None, False, True, 1.0)["code"]
        == "unknown"
    )


def test_detect_run_files_enforces_strict_trace_pairing(tmp_path: Path) -> None:
    util_dir = tmp_path / "multi_rank" / "utilization"
    util_dir.mkdir(parents=True)
    util_r0 = util_dir / "rank-0.cupti-utilization.json"
    util_r0_w2 = util_dir / "rank-0.w2.cupti-utilization.json"
    trace_r1 = util_dir / "rank-1.cupti.trace.json.gz"
    trace_r0_w2 = util_dir / "rank-0.w2.cupti.trace.json.gz"

    minimal = json.dumps({"schema": "v1", "scopes": []})
    util_r0.write_text(minimal, encoding="utf-8")
    util_r0_w2.write_text(minimal, encoding="utf-8")
    with gzip.open(trace_r1, "wt", encoding="utf-8") as fp:
        json.dump({"traceEvents": []}, fp)
    with gzip.open(trace_r0_w2, "wt", encoding="utf-8") as fp:
        json.dump({"traceEvents": []}, fp)

    # rank-0 summary must NOT pick up rank-1 or rank-0.w2 trace
    files_r0 = detect_run_files(util_r0)
    assert files_r0["util"] == util_r0
    assert files_r0["trace"] is None

    # rank-0.w2 summary must pair strictly with rank-0.w2 trace
    files_w2 = detect_run_files(util_r0_w2)
    assert files_w2["util"] == util_r0_w2
    assert files_w2["trace"] == trace_r0_w2


def test_nondraft_named_draft_model_and_multistep_draft_aggregation(
    tmp_path: Path,
) -> None:
    util_dir = tmp_path / "multistep_draft" / "utilization"
    util_dir.mkdir(parents=True)
    step_id = "eagle:r0:s1"
    scopes = [
        {
            "kind": "layer",
            "trace_label": "layer=None | TargetCausalLM.forward | rank=0 iter=1 call=0 | ts.profile/main",
            "model_name": "TargetCausalLM",
            "layer_id": None,
            "occurrence": 0,
            "iter_id": 1,
            "step_id": step_id,
            "gpu_duration_ns": 500_000.0,
            "op_count": 1,
            "covered_op_count": 1,
            "useful_flops": 2.0e10,
            "estimated_hbm_bytes": 1.0e8,
        },
        {
            "kind": "layer",
            "trace_label": "layer=0 | model.layers.0 | rank=0 iter=1 call=0 | ts.profile/m0",
            "model_name": "TargetCausalLM",
            "layer_id": 0,
            "occurrence": 0,
            "iter_id": 1,
            "step_id": step_id,
            "gpu_duration_ns": 400_000.0,
            "op_count": 1,
            "covered_op_count": 1,
            "useful_flops": 2.0e10,
            "estimated_hbm_bytes": 1.0e8,
        },
        {
            "kind": "op",
            "trace_label": "layer=0 | op=attention.flash_attn | rank=0 iter=1 call=0 | ts.profile/m0_op",
            "layer_id": 0,
            "occurrence": 0,
            "iter_id": 1,
            "step_id": step_id,
            "gpu_duration_ns": 380_000.0,
            "op_count": 1,
            "covered_op_count": 1,
            "useful_flops": 2.0e10,
            "estimated_hbm_bytes": 1.0e8,
            "mfu_total": 0.2,
            "mfu_by_compute_type": {"bf16_tensor": 0.2},
            "estimated_mbu": 0.3,
        },
    ]
    trace_events = [
        {
            "ph": "X",
            "cat": "tokenspeed",
            "tid": "Model",
            "ts": 100.0,
            "dur": 500.0,
            "name": "Model",
            "args": {
                "scope": scopes[0]["trace_label"],
                "step_id": step_id,
                "model_name": "TargetCausalLM",
            },
        },
        {
            "ph": "X",
            "cat": "tokenspeed",
            "tid": "Layer",
            "ts": 105.0,
            "dur": 400.0,
            "name": "L0",
            "args": {
                "scope": scopes[1]["trace_label"],
                "step_id": step_id,
                "model_name": "TargetCausalLM",
            },
        },
        {
            "ph": "X",
            "cat": "tokenspeed",
            "tid": "Op",
            "ts": 110.0,
            "dur": 380.0,
            "name": "attention.flash_attn",
            "args": {"scope": scopes[2]["trace_label"], "step_id": step_id},
        },
    ]

    # Add 4 Eagle3 draft passes per step without "draft" in root class name
    for p in range(1, 5):
        t_base = 700.0 + (p - 1) * 120.0
        dm_lbl = f"layer=None | Eagle3DeepseekV2ForCausalLM.forward | rank=0 iter=1 call={p} | ts.profile/dm/{p}"
        dl_lbl = (
            f"layer=0 | draft.layers.0 | rank=0 iter=1 call={p} | ts.profile/dl/{p}"
        )
        do_lbl = f"layer=0 | op=gemm.linear_proj | rank=0 iter=1 call={p} | ts.profile/do/{p}"
        dnl_lbl = f"layer=None | op=gemm.linear_proj | rank=0 iter=1 call={10 + p} | ts.profile/dnl/{p}"
        scopes.extend(
            [
                {
                    "kind": "layer",
                    "trace_label": dm_lbl,
                    "model_name": "Eagle3DeepseekV2ForCausalLM",
                    "layer_id": None,
                    "occurrence": p,
                    "iter_id": 1,
                    "step_id": step_id,
                    "gpu_duration_ns": 80_000.0,
                    "op_count": 2,
                    "covered_op_count": 2,
                },
                {
                    "kind": "layer",
                    "trace_label": dl_lbl,
                    "model_name": "Eagle3DeepseekV2ForCausalLM",
                    "layer_id": 0,
                    "occurrence": p,
                    "iter_id": 1,
                    "step_id": step_id,
                    "gpu_duration_ns": 60_000.0,
                    "op_count": 1,
                    "covered_op_count": 1,
                },
                {
                    "kind": "op",
                    "trace_label": do_lbl,
                    "layer_id": 0,
                    "occurrence": p,
                    "iter_id": 1,
                    "step_id": step_id,
                    "gpu_duration_ns": 55_000.0,
                    "op_count": 1,
                    "covered_op_count": 1,
                    "useful_flops": 2.0e9,
                    "estimated_hbm_bytes": 2.0e7,
                },
                {
                    "kind": "op",
                    "trace_label": dnl_lbl,
                    "layer_id": None,
                    "occurrence": p,
                    "iter_id": 1,
                    "step_id": step_id,
                    "gpu_duration_ns": 15_000.0,
                    "op_count": 1,
                    "covered_op_count": 1,
                    "useful_flops": 1.0e9,
                    "estimated_hbm_bytes": 1.0e7,
                },
            ]
        )
        trace_events.extend(
            [
                {
                    "ph": "X",
                    "cat": "tokenspeed",
                    "tid": "Model",
                    "ts": t_base,
                    "dur": 80.0,
                    "name": "Eagle3",
                    "args": {
                        "scope": dm_lbl,
                        "step_id": step_id,
                        "model_name": "Eagle3DeepseekV2ForCausalLM",
                    },
                },
                {
                    "ph": "X",
                    "cat": "tokenspeed",
                    "tid": "Layer",
                    "ts": t_base + 2.0,
                    "dur": 60.0,
                    "name": "Draft.L0",
                    "args": {
                        "scope": dl_lbl,
                        "step_id": step_id,
                        "model_name": "Eagle3DeepseekV2ForCausalLM",
                    },
                },
                {
                    "ph": "X",
                    "cat": "tokenspeed",
                    "tid": "Op",
                    "ts": t_base + 4.0,
                    "dur": 55.0,
                    "name": "draft_op",
                    "args": {"scope": do_lbl, "step_id": step_id},
                },
                {
                    "ph": "X",
                    "cat": "tokenspeed",
                    "tid": "Op",
                    "ts": t_base + 63.0,
                    "dur": 15.0,
                    "name": "draft_head",
                    "args": {"scope": dnl_lbl, "step_id": step_id},
                },
            ]
        )

    (util_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "eagle3-decode",
                "rank": 0,
                "hardware": {
                    "name": "Test GPU",
                    "hbm_bytes_per_second": 4.0e12,
                    "compute_flops_per_second": {"bf16_tensor": 800.0e12},
                },
                "scopes": scopes,
            }
        ),
        encoding="utf-8",
    )
    with gzip.open(
        util_dir / "rank-0.cupti.trace.json.gz", "wt", encoding="utf-8"
    ) as fp:
        json.dump({"traceEvents": trace_events}, fp)

    rep = build_collection_stats(tmp_path / "multistep_draft")
    v = rep["views"]["all"]
    # All 4 draft model passes summed: 4 * 80 us = 0.32 ms
    assert v["summary"]["draft_e2e_ms"] == pytest.approx(0.32, abs=1e-3)
    assert v["summary"]["draft_model_name"] == "Eagle3DeepseekV2ForCausalLM.forward"

    # All 4 draft.layers.0 calls preserved without collapsing
    draft_layers = [layer for layer in v["layers"] if layer["is_draft"]]
    assert len(draft_layers) == 4
    assert sum(layer["dur_us"] for layer in draft_layers) == pytest.approx(240.0)
    assert all(layer["timeline"] is not None for layer in draft_layers)

    draft_lt = next(lt for lt in v["layer_types"] if lt["layer_type"] == "Draft")
    assert draft_lt["count"] == 4
    assert draft_lt["total_dur_ms"] == pytest.approx(0.24, abs=1e-3)

    # Draft non-layer ops from all 4 passes must NOT leak into main Linear / GEMM
    main_gemms = [
        o for o in v["global_ops"] if o["module"] in ("Linear / GEMM", "LM Head / Emb")
    ]
    assert main_gemms == []
    draft_global = [o for o in v["global_ops"] if o["module"] == "Draft"]
    assert sum(o["calls_per_step"] for o in draft_global) == pytest.approx(8.0)


def test_null_cost_preservation_does_not_dilute_throughput(tmp_path: Path) -> None:
    util_dir = tmp_path / "null_costs" / "utilization"
    util_dir.mkdir(parents=True)
    model_lbl = "layer=None | Model.forward | rank=0 iter=0 call=0 | ts.profile/m"
    l0_lbl = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/l0"
    op_lbl = "layer=0 | op=gemm.linear_proj | rank=0 iter=0 call=0 | ts.profile/op"
    scopes = [
        # Step 0: covered with 2e10 FLOPs & 1e8 HBM bytes over 100 us => 200 TF/s, 1.0 TB/s
        {
            "kind": "layer",
            "trace_label": model_lbl,
            "layer_id": None,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": "s0",
            "gpu_duration_ns": 100_000.0,
            "op_count": 1,
            "covered_op_count": 1,
            "useful_flops": 2.0e10,
            "estimated_hbm_bytes": 1.0e8,
        },
        {
            "kind": "layer",
            "trace_label": l0_lbl,
            "layer_id": 0,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": "s0",
            "gpu_duration_ns": 100_000.0,
            "op_count": 1,
            "covered_op_count": 1,
            "useful_flops": 2.0e10,
            "estimated_hbm_bytes": 1.0e8,
        },
        {
            "kind": "op",
            "trace_label": op_lbl,
            "layer_id": 0,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": "s0",
            "gpu_duration_ns": 100_000.0,
            "op_count": 1,
            "covered_op_count": 1,
            "useful_flops": 2.0e10,
            "estimated_hbm_bytes": 1.0e8,
            "mfu_total": 0.25,
            "mfu_by_compute_type": {"bf16_tensor": 0.25},
            "estimated_mbu": 0.25,
        },
        # Step 1: padded replay with null costs over 100 us
        {
            "kind": "layer",
            "trace_label": model_lbl,
            "layer_id": None,
            "occurrence": 0,
            "iter_id": 1,
            "step_id": "s1",
            "gpu_duration_ns": 100_000.0,
            "op_count": 1,
            "covered_op_count": 0,
            "useful_flops": None,
            "estimated_hbm_bytes": None,
            "mfu_missing_reason": "padded graph replay",
        },
        {
            "kind": "layer",
            "trace_label": l0_lbl,
            "layer_id": 0,
            "occurrence": 0,
            "iter_id": 1,
            "step_id": "s1",
            "gpu_duration_ns": 100_000.0,
            "op_count": 1,
            "covered_op_count": 0,
            "useful_flops": None,
            "estimated_hbm_bytes": None,
            "mfu_missing_reason": "padded graph replay",
        },
        {
            "kind": "op",
            "trace_label": op_lbl,
            "layer_id": 0,
            "occurrence": 0,
            "iter_id": 1,
            "step_id": "s1",
            "gpu_duration_ns": 100_000.0,
            "op_count": 1,
            "covered_op_count": 0,
            "useful_flops": None,
            "estimated_hbm_bytes": None,
            "mfu_missing_reason": "padded graph replay",
        },
    ]
    (util_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "null-cost-test",
                "rank": 0,
                "hardware": {
                    "name": "Test GPU",
                    "hbm_bytes_per_second": 4.0e12,
                    "compute_flops_per_second": {"bf16_tensor": 800.0e12},
                },
                "scopes": scopes,
            }
        ),
        encoding="utf-8",
    )
    rep = build_collection_stats(tmp_path / "null_costs")

    # Step 1 alone must preserve None rather than 0.0
    s1_sum = rep["views"]["s1"]["summary"]
    assert s1_sum["useful_tflops"] is None
    assert s1_sum["hbm_bw_tbs"] is None
    assert s1_sum["has_unavailable_cost"] is True
    assert s1_sum["cost_coverage_partial"] is False
    assert "padded graph replay" in s1_sum["unavailable_reasons"]

    # Combined view must NOT dilute step 0 throughput by step 1 duration
    all_sum = rep["views"]["all"]["summary"]
    assert all_sum["useful_tflops"] == pytest.approx(200.0, abs=0.1)
    assert all_sum["hbm_bw_tbs"] == pytest.approx(1.0, abs=1e-3)
    assert all_sum["has_unavailable_cost"] is True
    assert all_sum["cost_coverage_partial"] is True
    assert "padded graph replay" in all_sum["unavailable_reasons"]

    # Coverage % must be computed before rounding (1 covered / 2 total = 50.0%, not 0%)
    assert all_sum["total_ops"] == 2
    assert all_sum["total_covered_ops"] == 1
    assert all_sum["covered_op_count"] == pytest.approx(0.5)
    assert all_sum["coverage_pct"] == pytest.approx(50.0)

    op = rep["views"]["all"]["layers"][0]["ops_grouped"][0]
    assert op["achieved_tflops"] == pytest.approx(200.0, abs=0.1)
    assert op["achieved_bw_tbs"] == pytest.approx(1.0, abs=1e-3)
    assert op["has_unavailable_cost"] is True
    assert op["cost_coverage_partial"] is True


def test_full_kernel_symbol_aggregation_and_single_owner_attribution(
    tmp_path: Path,
) -> None:
    util_dir = tmp_path / "kernel_attr" / "utilization"
    util_dir.mkdir(parents=True)
    step_id = "k:r0:s0"
    l0_lbl = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/l0"
    op_a_lbl = (
        "layer=0 | op=attention.flash_attn | rank=0 iter=0 call=0 | ts.profile/opA"
    )
    op_b_lbl = "layer=0 | op=gemm.linear_proj | rank=0 iter=0 call=1 | ts.profile/opB"
    op_c_lbl = "layer=0 | op=layernorm.rmsnorm | rank=0 iter=0 call=2 | ts.profile/opC"
    op_d_lbl = "layer=0 | op=quant.fp8_quant | rank=0 iter=0 call=3 | ts.profile/opD"

    shared_prefix = (
        "void cutlass::Kernel<cutlass::gemm::device::GemmUniversalAdapter<"
        + ("TemplateArg," * 16)
    )
    assert len(shared_prefix) > 160
    k_long_1 = f"{shared_prefix}VariantAlpha>>(int)"
    k_long_2 = f"{shared_prefix}VariantBeta>>(int)"

    scopes = [
        {
            "kind": "layer",
            "trace_label": l0_lbl,
            "layer_id": 0,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": step_id,
            "gpu_duration_ns": 300_000.0,
            "op_count": 4,
            "covered_op_count": 4,
        },
        # opA [100, 300] encloses opB [150, 200] (no explicit ownership)
        {
            "kind": "op",
            "trace_label": op_a_lbl,
            "layer_id": 0,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": step_id,
            "gpu_duration_ns": 200_000.0,
            "op_count": 1,
            "covered_op_count": 1,
        },
        {
            "kind": "op",
            "trace_label": op_b_lbl,
            "layer_id": 0,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": step_id,
            "gpu_duration_ns": 50_000.0,
            "op_count": 1,
            "covered_op_count": 1,
        },
        # opC and opD have identical spans [310, 360] but explicit scope_id ownership
        {
            "kind": "op",
            "trace_label": op_c_lbl,
            "layer_id": 0,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": step_id,
            "scope_id": 101,
            "gpu_duration_ns": 50_000.0,
            "op_count": 1,
            "covered_op_count": 1,
        },
        {
            "kind": "op",
            "trace_label": op_d_lbl,
            "layer_id": 0,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": step_id,
            "scope_id": 102,
            "gpu_duration_ns": 50_000.0,
            "op_count": 1,
            "covered_op_count": 1,
        },
    ]
    trace_events = [
        {
            "ph": "X",
            "cat": "tokenspeed",
            "tid": "Layer",
            "ts": 100.0,
            "dur": 260.0,
            "name": "L0",
            "args": {"scope": l0_lbl, "step_id": step_id},
        },
        {
            "ph": "X",
            "cat": "tokenspeed",
            "tid": "Op",
            "ts": 100.0,
            "dur": 200.0,
            "name": "opA",
            "args": {"scope": op_a_lbl, "step_id": step_id, "stream": 7},
        },
        {
            "ph": "X",
            "cat": "tokenspeed",
            "tid": "Op",
            "ts": 150.0,
            "dur": 50.0,
            "name": "opB",
            "args": {"scope": op_b_lbl, "step_id": step_id, "stream": 8},
        },
        # Concurrent-stream kernel inside both opA and opB spans -> must belong ONLY to opB
        {
            "ph": "X",
            "cat": "kernel",
            "tid": "stream 8",
            "ts": 160.0,
            "dur": 30.0,
            "name": "concurrent_stream_kernel",
            "args": {"stream": 8},
        },
        # Two long-symbol kernels inside opA only [105, 140]
        {
            "ph": "X",
            "cat": "kernel",
            "tid": "stream 7",
            "ts": 105.0,
            "dur": 15.0,
            "name": k_long_1,
            "args": {"stream": 7},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "tid": "stream 7",
            "ts": 122.0,
            "dur": 15.0,
            "name": k_long_2,
            "args": {"stream": 7},
        },
        # Identical-span ops with explicit scope_id ownership
        {
            "ph": "X",
            "cat": "tokenspeed",
            "tid": "Op",
            "ts": 310.0,
            "dur": 50.0,
            "name": "opC",
            "args": {"scope": op_c_lbl, "step_id": step_id, "scope_id": 101},
        },
        {
            "ph": "X",
            "cat": "tokenspeed",
            "tid": "Op",
            "ts": 310.0,
            "dur": 50.0,
            "name": "opD",
            "args": {"scope": op_d_lbl, "step_id": step_id, "scope_id": 102},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "tid": "stream 7",
            "ts": 315.0,
            "dur": 20.0,
            "name": "kernel_for_opC",
            "args": {"stream": 7, "scope_id": 101},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "tid": "stream 8",
            "ts": 315.0,
            "dur": 20.0,
            "name": "kernel_for_opD",
            "args": {"stream": 8, "scope_id": 102},
        },
    ]
    (util_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "kernel-attr-test",
                "rank": 0,
                "hardware": {
                    "name": "Test GPU",
                    "hbm_bytes_per_second": 4.0e12,
                    "compute_flops_per_second": {"bf16_tensor": 800.0e12},
                },
                "scopes": scopes,
            }
        ),
        encoding="utf-8",
    )
    with gzip.open(
        util_dir / "rank-0.cupti.trace.json.gz", "wt", encoding="utf-8"
    ) as fp:
        json.dump({"traceEvents": trace_events}, fp)

    rep = build_collection_stats(tmp_path / "kernel_attr")
    ops_by_name = {
        o["op_name"]: o for o in rep["views"]["all"]["layers"][0]["ops_grouped"]
    }

    # Two >160-char kernels with identical prefix remain separate and retain full names
    op_a_knames = {
        k["full_name"] for k in ops_by_name["attention.flash_attn"]["kernels"]
    }
    assert op_a_knames == {k_long_1, k_long_2}
    assert "concurrent_stream_kernel" not in op_a_knames

    # Concurrent kernel attributed strictly to opB (no double-charging)
    op_b_knames = {k["full_name"] for k in ops_by_name["gemm.linear_proj"]["kernels"]}
    assert op_b_knames == {"concurrent_stream_kernel"}

    # Explicit scope_id ownership separates identical-span concurrent ops
    assert {k["full_name"] for k in ops_by_name["layernorm.rmsnorm"]["kernels"]} == {
        "kernel_for_opC"
    }
    assert {k["full_name"] for k in ops_by_name["quant.fp8_quant"]["kernels"]} == {
        "kernel_for_opD"
    }


def test_http_root_unknown_run_returns_404(tmp_path: Path) -> None:
    _write_synthetic_run(tmp_path / "run_valid")
    server = make_http_server(tmp_path, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        for endpoint in ("/?run=unknown_run", "/index.html?run=unknown_run"):
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(f"{base}{endpoint}", timeout=5)
            assert exc.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_cli_main_builds_collection_stats_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run_once")
    calls = 0
    real_build = collection_stats.build_collection_stats

    def counting_build(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_build(*args, **kwargs)

    monkeypatch.setattr(collection_stats, "build_collection_stats", counting_build)
    out_html = tmp_path / "once.html"
    out_json = tmp_path / "once.json"
    main([str(run_dir), "-o", str(out_html), "--json", str(out_json)])
    assert calls == 1
    assert out_html.is_file()
    assert out_json.is_file()


def test_discover_runs_and_server_expose_all_ranks_and_windows(tmp_path: Path) -> None:
    run_dir = tmp_path / "multi_rank_run"
    util_dir = run_dir / "utilization"
    util_dir.mkdir(parents=True)

    def _write_summary(prefix: str, rank: int, dur_ns: float, with_trace: bool) -> None:
        step_id = f"{prefix}:s0"
        l0_lbl = f"layer=0 | model.layers.0 | rank={rank} iter=0 call=0 | ts.profile/l0"
        op_lbl = (
            f"layer=0 | op=gemm.linear_proj | rank={rank} iter=0 call=0 | ts.profile/op"
        )
        payload = {
            "schema": "tokenspeed.cupti_utilization/v1",
            "run_id": f"run-{prefix}",
            "rank": rank,
            "hardware": {
                "name": "Test GPU",
                "hbm_bytes_per_second": 4.0e12,
                "compute_flops_per_second": {"bf16_tensor": 800.0e12},
            },
            "scopes": [
                {
                    "kind": "layer",
                    "trace_label": l0_lbl,
                    "layer_id": 0,
                    "occurrence": 0,
                    "iter_id": 0,
                    "step_id": step_id,
                    "gpu_duration_ns": dur_ns,
                    "op_count": 1,
                    "covered_op_count": 1,
                },
                {
                    "kind": "op",
                    "trace_label": op_lbl,
                    "layer_id": 0,
                    "occurrence": 0,
                    "iter_id": 0,
                    "step_id": step_id,
                    "gpu_duration_ns": dur_ns,
                    "op_count": 1,
                    "covered_op_count": 1,
                    "useful_flops": 2.0e10,
                    "estimated_hbm_bytes": 1.0e8,
                },
            ],
        }
        (util_dir / f"{prefix}.cupti-utilization.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        if with_trace:
            trace = {
                "traceEvents": [
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Layer",
                        "ts": 100.0,
                        "dur": dur_ns / 1e3,
                        "name": "L0",
                        "args": {"scope": l0_lbl, "step_id": step_id},
                    }
                ]
            }
            with gzip.open(
                util_dir / f"{prefix}.cupti.trace.json.gz", "wt", encoding="utf-8"
            ) as fp:
                json.dump(trace, fp)

    _write_summary("rank-0", rank=0, dur_ns=100_000.0, with_trace=True)
    _write_summary("rank-0.w2", rank=0, dur_ns=200_000.0, with_trace=True)
    _write_summary("rank-1", rank=1, dur_ns=300_000.0, with_trace=False)

    # Multi-run discovery exposes every rank & window summary under root
    discovered = discover_runs(tmp_path)
    by_id = {r["id"]: r for r in discovered}
    assert set(by_id) == {
        "multi_rank_run:rank-0",
        "multi_rank_run:rank-0.w2",
        "multi_rank_run:rank-1",
    }
    assert by_id["multi_rank_run:rank-0"]["trace_path"] is not None
    assert by_id["multi_rank_run:rank-0.w2"]["trace_path"] is not None
    assert by_id["multi_rank_run:rank-1"]["trace_path"] is None

    # Directory-level single build reports selected & omitted summaries explicitly
    dir_rep = build_collection_stats(run_dir)
    assert dir_rep["selected_summary"] == "rank-0.cupti-utilization.json"
    assert dir_rep["omitted_summaries"] == [
        "rank-0.w2.cupti-utilization.json",
        "rank-1.cupti-utilization.json",
    ]

    # HTTP server serves each rank/window independently via /api/report and /api/export
    server = make_http_server(tmp_path, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/api/runs", timeout=5) as resp:
            runs_api = json.loads(resp.read().decode("utf-8"))
        assert len(runs_api) == 3

        with urllib.request.urlopen(
            f"{base}/api/report?run=multi_rank_run:rank-1", timeout=5
        ) as resp:
            r1_rep = json.loads(resp.read().decode("utf-8"))
        assert r1_rep["rank"] == 1
        assert r1_rep["run_id"] == "run-rank-1"
        assert r1_rep["has_trace"] is False
        assert r1_rep["omitted_summaries"] == []

        with urllib.request.urlopen(
            f"{base}/api/report?run=multi_rank_run:rank-0.w2", timeout=5
        ) as resp:
            w2_rep = json.loads(resp.read().decode("utf-8"))
        assert w2_rep["rank"] == 0
        assert w2_rep["run_id"] == "run-rank-0.w2"
        assert w2_rep["has_trace"] is True
        assert w2_rep["views"]["all"]["layers"][0]["dur_us"] == pytest.approx(200.0)

        # Initial page embeds a valid __INITIAL_RUN_ID__ and its /api/export returns 200
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            index_html = resp.read().decode("utf-8")
        init_match = re.search(
            r'window\.__INITIAL_RUN_ID__\s*=\s*"([^"]+)"', index_html
        )
        assert init_match is not None
        embedded_id = init_match.group(1)
        assert embedded_id in by_id
        with urllib.request.urlopen(
            f"{base}/api/export?run={urllib.parse.quote(embedded_id, safe='')}",
            timeout=5,
        ) as resp:
            assert resp.status == 200
            assert b"<!DOCTYPE html>" in resp.read()

        # Bare directory name resolves to its first sorted summary (rank-0)
        with urllib.request.urlopen(f"{base}/?run=multi_rank_run", timeout=5) as resp:
            assert resp.status == 200
            bare_html = resp.read().decode("utf-8")
        assert '"multi_rank_run:rank-0"' in bare_html
        with urllib.request.urlopen(
            f"{base}/api/report?run=multi_rank_run", timeout=5
        ) as resp:
            bare_rep = json.loads(resp.read().decode("utf-8"))
        assert bare_rep["server_run_id"] == "multi_rank_run:rank-0"
        assert bare_rep["run_dir_name"] == "multi_rank_run"
    finally:
        server.shutdown()
        server.server_close()

    # Single-summary directory initial page export must also return 200 (never filename 404)
    single_root = tmp_path / "single_root"
    _write_synthetic_run(single_root / "only_run")
    s_srv = make_http_server(single_root, host="127.0.0.1", port=0)
    s_port = s_srv.server_address[1]
    s_thr = threading.Thread(target=s_srv.serve_forever, daemon=True)
    s_thr.start()
    try:
        s_base = f"http://127.0.0.1:{s_port}"
        with urllib.request.urlopen(f"{s_base}/", timeout=5) as resp:
            s_html = resp.read().decode("utf-8")
        assert 'window.__INITIAL_RUN_ID__ = "only_run:rank-0";' in s_html
        with urllib.request.urlopen(
            f"{s_base}/api/export?run=only_run%3Arank-0", timeout=5
        ) as resp:
            assert resp.status == 200
        with urllib.request.urlopen(
            f"{s_base}/api/export?run=only_run", timeout=5
        ) as resp:
            assert resp.status == 200
    finally:
        s_srv.shutdown()
        s_srv.server_close()


def test_generic_structural_module_path_classification_and_fallbacks(
    tmp_path: Path,
) -> None:
    # 1. Verify legacy op_name fallback fixes (no module_path)
    assert collection_stats.classify_op_module_generic("custom.moe_tail") == "MoE"
    assert (
        collection_stats.classify_op_module_generic("sampling.full_vocab_topk")
        == "LM Head / Emb"
    )
    assert (
        collection_stats.classify_op_module_generic("gemm.mv_rmsnorm")
        == "Linear / GEMM"
    )
    assert collection_stats.classify_op_module_generic("conv.short_conv") == "Attention"
    assert (
        collection_stats.classify_op_module_generic(
            "residual.post_norm_residual_pre_norm"
        )
        == "Norm / Quant"
    )

    # 2. Verify structural PyTorch hierarchy distinguishes identical gemm.mm ops
    # across Dense MLP, MoE (even when attr is named "mlp"), Attention, LM Head,
    # and a brand-new unknown hybrid mixer ("foo_mixer") with zero hardcoding.
    util_dir = tmp_path / "hybrid_generic" / "utilization"
    util_dir.mkdir(parents=True)
    step_id = "h:r0:s0"
    scopes = [
        {
            "kind": "layer",
            "trace_label": "layer=None | HybridModel.forward | rank=0 iter=0 call=0 | ts.profile/m",
            "model_name": "HybridModel",
            "layer_id": None,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": step_id,
            "gpu_duration_ns": 900_000.0,
            "op_count": 7,
            "covered_op_count": 7,
        },
        # Layer 0: Custom sequence mixer ("foo_mixer") + MoE (attr named "mlp", class SparseMoEBlock)
        {
            "kind": "layer",
            "trace_label": "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/l0",
            "model_name": "HybridModel",
            "layer_id": 0,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": step_id,
            "gpu_duration_ns": 400_000.0,
            "op_count": 3,
            "covered_op_count": 3,
        },
        {
            "kind": "op",
            "trace_label": "layer=0 | op=gemm.mm | rank=0 iter=0 call=0 | ts.profile/l0_mix",
            "layer_id": 0,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": step_id,
            "module_path": "foo_mixer.in_proj",
            "module_type": "FooMixer/Linear",
            "gpu_duration_ns": 150_000.0,
            "op_count": 1,
            "covered_op_count": 1,
            "useful_flops": 2.0e10,
            "estimated_hbm_bytes": 1.0e8,
        },
        {
            "kind": "op",
            "trace_label": "layer=0 | op=gemm.mm | rank=0 iter=0 call=1 | ts.profile/l0_sh",
            "layer_id": 0,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": step_id,
            "module_path": "mlp.shared_experts.down_proj",
            "module_type": "SparseMoEBlock/SharedMLP/RowLinear",
            "gpu_duration_ns": 120_000.0,
            "op_count": 1,
            "covered_op_count": 1,
            "useful_flops": 2.0e10,
            "estimated_hbm_bytes": 1.0e8,
        },
        {
            "kind": "op",
            "trace_label": "layer=0 | op=communication.all_to_all | rank=0 iter=0 call=2 | ts.profile/l0_comm",
            "layer_id": 0,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": step_id,
            "module_path": "mlp",
            "module_type": "SparseMoEBlock",
            "gpu_duration_ns": 100_000.0,
            "op_count": 1,
            "covered_op_count": 1,
            "collective_count": 1,
            "bus_bytes": 1.0e7,
        },
        # Layer 1: Standard Dense Transformer layer (self_attn + dense mlp)
        {
            "kind": "layer",
            "trace_label": "layer=1 | model.layers.1 | rank=0 iter=0 call=0 | ts.profile/l1",
            "model_name": "HybridModel",
            "layer_id": 1,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": step_id,
            "gpu_duration_ns": 350_000.0,
            "op_count": 3,
            "covered_op_count": 3,
        },
        {
            "kind": "op",
            "trace_label": "layer=1 | op=gemm.mm | rank=0 iter=0 call=0 | ts.profile/l1_qkv",
            "layer_id": 1,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": step_id,
            "module_path": "self_attn.qkv_proj",
            "module_type": "StandardAttention/QKVLinear",
            "gpu_duration_ns": 140_000.0,
            "op_count": 1,
            "covered_op_count": 1,
            "useful_flops": 2.0e10,
            "estimated_hbm_bytes": 1.0e8,
        },
        {
            "kind": "op",
            "trace_label": "layer=1 | op=gemm.mm | rank=0 iter=0 call=1 | ts.profile/l1_mlp",
            "layer_id": 1,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": step_id,
            "module_path": "mlp.down_proj",
            "module_type": "DenseMLP/RowLinear",
            "gpu_duration_ns": 130_000.0,
            "op_count": 1,
            "covered_op_count": 1,
            "useful_flops": 2.0e10,
            "estimated_hbm_bytes": 1.0e8,
        },
        {
            "kind": "op",
            "trace_label": "layer=1 | op=layernorm.rmsnorm | rank=0 iter=0 call=2 | ts.profile/l1_ln",
            "layer_id": 1,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": step_id,
            "module_path": "input_layernorm",
            "module_type": "RMSNorm",
            "gpu_duration_ns": 30_000.0,
            "op_count": 1,
            "covered_op_count": 1,
            "useful_flops": 0.0,
            "estimated_hbm_bytes": 1.0e6,
        },
        # Non-layer LM Head identified purely via module_path (no trace timestamps needed)
        {
            "kind": "op",
            "trace_label": "layer=None | op=gemm.mm | rank=0 iter=0 call=0 | ts.profile/lmh",
            "layer_id": None,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": step_id,
            "module_path": "lm_head",
            "module_type": "ParallelLMHead",
            "gpu_duration_ns": 150_000.0,
            "op_count": 1,
            "covered_op_count": 1,
            "useful_flops": 3.0e10,
            "estimated_hbm_bytes": 2.0e8,
        },
    ]
    (util_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "hybrid-generic",
                "rank": 0,
                "hardware": {
                    "name": "Test GPU",
                    "hbm_bytes_per_second": 4.0e12,
                    "compute_flops_per_second": {"bf16_tensor": 800.0e12},
                },
                "scopes": scopes,
            }
        ),
        encoding="utf-8",
    )

    rep = build_collection_stats(tmp_path / "hybrid_generic")
    v = rep["views"]["all"]
    layers_by_id = {layer["layer_id"]: layer for layer in v["layers"]}

    # Layer 0 auto-classifies as "Foo Mixer + MoE"; its shared_experts GEMM is MoE,
    # its comm op remains Comm, and "Foo Mixer" receives dynamic module_meta color.
    assert layers_by_id[0]["layer_type"] == "Foo Mixer + MoE"
    assert "Foo Mixer" in rep["module_meta"]
    l0_ops = {o["friendly_name"]: o["module"] for o in layers_by_id[0]["ops_grouped"]}
    assert l0_ops["foo_mixer.in_proj (mm)"] == "Foo Mixer"
    assert l0_ops["shared_experts.down_proj (mm)"] == "MoE"
    assert any(m == "Comm" for m in l0_ops.values())

    # Layer 1 auto-classifies as "Attn + MLP" with distinct projection friendly names.
    assert layers_by_id[1]["layer_type"] == "Attn + MLP"
    l1_ops = {o["friendly_name"]: o["module"] for o in layers_by_id[1]["ops_grouped"]}
    assert l1_ops["qkv_proj (mm)"] == "Attention"
    assert l1_ops["down_proj (mm)"] == "MLP / FFN"
    assert l1_ops["input_layernorm"] == "Norm / Quant"

    # LM Head classified via module_path without trace timestamps; zero Other bucket.
    mod_map = {m["module"]: m for m in v["module_composition"]}
    assert "MoE" in mod_map
    assert "MLP / FFN" in mod_map
    assert "Attention" in mod_map
    assert "Foo Mixer" in mod_map
    assert "LM Head / Emb" in mod_map
    assert "Other" not in mod_map

    # 3. Model-name "Moe" prefixes on Attention / Dense MLP classes must NOT hijack roles,
    # direct layer attention projections (qkv_proj/o_proj) stay Attention, and standalone
    # linear layers stay Linear / GEMM instead of inventing custom mixer buckets.
    assert (
        collection_stats.classify_op_module_generic(
            "gemm.mm",
            module_path="self_attn.q_proj",
            module_type="GlmMoeDsaAttention/Linear",
            layer_id=0,
        )
        == "Attention"
    )
    assert (
        collection_stats.classify_op_module_generic(
            "attention.mla_decode",
            module_path="self_attn",
            module_type="GlmMoeDsaAttention",
            layer_id=0,
        )
        == "Attention"
    )
    assert (
        collection_stats.classify_op_module_generic(
            "gemm.mm",
            module_path="mlp.down_proj",
            module_type="Qwen3_5MoeMLP/RowParallelLinear",
            layer_id=0,
        )
        == "MLP / FFN"
    )
    assert (
        collection_stats.classify_op_module_generic(
            "gemm.mm",
            module_path="mlp.gate_proj",
            module_type="Qwen3_5MoeSparseMoeBlock/ReplicatedLinear",
            layer_id=0,
        )
        == "MoE"
    )
    assert (
        collection_stats.classify_op_module_generic(
            "gemm.mm",
            module_path="qkv_proj",
            module_type="QKVParallelLinear",
            layer_id=0,
        )
        == "Attention"
    )
    assert (
        collection_stats.classify_op_module_generic(
            "gemm.mm",
            module_path="o_proj",
            module_type="RowParallelLinear",
            layer_id=0,
        )
        == "Attention"
    )
    assert (
        collection_stats.classify_op_module_generic(
            "gemm.mm",
            module_path="aux_proj",
            module_type="ColumnParallelLinear",
            layer_id=0,
        )
        == "Linear / GEMM"
    )
    # Nested c_proj / out_proj / q_proj under MLP or custom mixers must stay in their parent module.
    assert (
        collection_stats.classify_op_module_generic(
            "gemm.mm",
            module_path="mlp.c_proj",
            module_type="DenseMLP/RowParallelLinear",
            layer_id=0,
        )
        == "MLP / FFN"
    )
    assert (
        collection_stats.classify_op_module_generic(
            "gemm.mm",
            module_path="foo_mixer.out_proj",
            module_type="FooMixer/RowParallelLinear",
            layer_id=0,
        )
        == "Foo Mixer"
    )
    assert (
        collection_stats.classify_op_module_generic(
            "gemm.mm",
            module_path="foo_mixer.q_proj",
            module_type="FooMixer/ColumnParallelLinear",
            layer_id=0,
        )
        == "Foo Mixer"
    )


def test_server_revalidates_bare_dir_cache_and_rejects_colon_prefix_alias(
    tmp_path: Path,
) -> None:
    # 1. Directory whose name contains a colon ("trial:evening") must NOT match "?run=trial".
    colon_dir = tmp_path / "trial:evening"
    _write_synthetic_run(colon_dir)

    # 2. Directory initially holding only rank-1, then receiving rank-0 later.
    growing_dir = tmp_path / "growing"
    util_dir = growing_dir / "utilization"
    util_dir.mkdir(parents=True)

    def _minimal_util(rank: int) -> str:
        return json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": f"grow-r{rank}",
                "rank": rank,
                "hardware": {
                    "name": "Test GPU",
                    "hbm_bytes_per_second": 4.0e12,
                    "compute_flops_per_second": {"bf16_tensor": 800.0e12},
                },
                "scopes": [],
            }
        )

    (util_dir / "rank-1.cupti-utilization.json").write_text(
        _minimal_util(1), encoding="utf-8"
    )

    server = make_http_server(tmp_path, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"{base}/api/report?run=trial", timeout=5)
        assert exc.value.code == 404

        with urllib.request.urlopen(
            f"{base}/api/report?run=growing", timeout=5
        ) as resp:
            first_rep = json.loads(resp.read().decode("utf-8"))
        assert first_rep["rank"] == 1
        assert first_rep["server_run_id"] == "growing:rank-1"

        # Now rank-0 finishes in the same directory; bare "growing" switches to rank-0,
        # while exporting the first page's canonical ID ("growing:rank-1") still exports rank-1.
        (util_dir / "rank-0.cupti-utilization.json").write_text(
            _minimal_util(0), encoding="utf-8"
        )
        with urllib.request.urlopen(
            f"{base}/api/export?run={urllib.parse.quote(first_rep['server_run_id'], safe='')}",
            timeout=5,
        ) as resp:
            assert resp.status == 200
            exported_html = resp.read().decode("utf-8")
        assert '"run_id":"grow-r1"' in exported_html

        with urllib.request.urlopen(
            f"{base}/api/report?run=growing", timeout=5
        ) as resp:
            second_rep = json.loads(resp.read().decode("utf-8"))
        assert second_rep["rank"] == 0
        assert second_rep["server_run_id"] == "growing:rank-0"

        # 3. Ambiguous directory literally named "growing:rank-0" (holding rank-2)
        # must resolve identically across page (/), /api/report, and /api/export.
        ambig_dir = tmp_path / "growing:rank-0" / "utilization"
        ambig_dir.mkdir(parents=True)
        (ambig_dir / "rank-2.cupti-utilization.json").write_text(
            _minimal_util(2), encoding="utf-8"
        )
        with urllib.request.urlopen(f"{base}/?run=growing%3Arank-0", timeout=5) as resp:
            page_html = resp.read().decode("utf-8")
        with urllib.request.urlopen(
            f"{base}/api/report?run=growing%3Arank-0", timeout=5
        ) as resp:
            rep_ambig = json.loads(resp.read().decode("utf-8"))
        with urllib.request.urlopen(
            f"{base}/api/export?run=growing%3Arank-0", timeout=5
        ) as resp:
            exp_html = resp.read().decode("utf-8")
        assert rep_ambig["run_id"] == "grow-r0"
        assert '"run_id":"grow-r0"' in page_html
        assert '"run_id":"grow-r0"' in exp_html

        # 4. Pre-caching a colon directory "late:rank-0" BEFORE "late/rank-0" arrives:
        # once "late/rank-0" lands, requesting "late" then exporting its returned ID
        # (WITHOUT calling /api/runs first) must export rank-0, not rank-2.
        late_colon = tmp_path / "late:rank-0" / "utilization"
        late_colon.mkdir(parents=True)
        (late_colon / "rank-2.cupti-utilization.json").write_text(
            _minimal_util(2), encoding="utf-8"
        )
        late_dir = tmp_path / "late" / "utilization"
        late_dir.mkdir(parents=True)
        (late_dir / "rank-1.cupti-utilization.json").write_text(
            _minimal_util(1), encoding="utf-8"
        )
        with urllib.request.urlopen(
            f"{base}/api/report?run=late%3Arank-0", timeout=5
        ) as resp:
            assert json.loads(resp.read().decode("utf-8"))["rank"] == 2
        with urllib.request.urlopen(f"{base}/api/report?run=late", timeout=5) as resp:
            assert json.loads(resp.read().decode("utf-8"))["rank"] == 1
        # Now rank-0 arrives in "late"; do NOT refresh /api/runs before querying & exporting.
        (late_dir / "rank-0.cupti-utilization.json").write_text(
            _minimal_util(0), encoding="utf-8"
        )
        with urllib.request.urlopen(f"{base}/api/report?run=late", timeout=5) as resp:
            late_r0 = json.loads(resp.read().decode("utf-8"))
        assert late_r0["rank"] == 0 and late_r0["server_run_id"] == "late:rank-0"
        with urllib.request.urlopen(
            f"{base}/api/export?run={urllib.parse.quote(late_r0['server_run_id'], safe='')}",
            timeout=5,
        ) as resp:
            assert '"run_id":"grow-r0"' in resp.read().decode("utf-8")

        # 5. Colon-containing dir & prefix pairs produce distinct, reachable IDs.
        col_a = tmp_path / "run" / "utilization"
        col_a.mkdir(parents=True)
        (col_a / "rank-0.w:rank-1.cupti-utilization.json").write_text(
            _minimal_util(0), encoding="utf-8"
        )
        col_b = tmp_path / "run:rank-0.w" / "utilization"
        col_b.mkdir(parents=True)
        (col_b / "rank-1.cupti-utilization.json").write_text(
            _minimal_util(1), encoding="utf-8"
        )
        with urllib.request.urlopen(f"{base}/api/runs", timeout=5) as resp:
            all_runs = json.loads(resp.read().decode("utf-8"))
        col_ids = [
            r["id"] for r in all_runs if Path(r["dir"]).name in ("run", "run:rank-0.w")
        ]
        assert len(col_ids) == 2 and len(set(col_ids)) == 2
        seen_ranks = set()
        for cid in col_ids:
            with urllib.request.urlopen(
                f"{base}/api/report?run={urllib.parse.quote(cid, safe='')}", timeout=5
            ) as resp:
                seen_ranks.add(json.loads(resp.read().decode("utf-8"))["rank"])
        assert seen_ranks == {0, 1}
        # Ambiguous raw '<dir>:<prefix>' string matching both runs must be rejected.
        with pytest.raises(urllib.error.HTTPError) as exc_ambig_raw:
            urllib.request.urlopen(
                f"{base}/api/report?run={urllib.parse.quote('run:rank-0.w:rank-1', safe='')}",
                timeout=5,
            )
        assert exc_ambig_raw.value.code == 404
    finally:
        server.shutdown()
        server.server_close()

    # 6. Unambiguous raw '--default-run <dir>:<summary_prefix>' with ':' or '%' in dir name
    # opens the home page and resolves to the run's canonical escaped ID, while deleting a
    # selected summary returns 404 on /api/report and /api/export instead of redirecting to
    # a literal percent-escaped sibling directory.
    ts_root = tmp_path / "ts_default_root"
    ts_dir = ts_root / "2026-12-28T05:12" / "utilization"
    ts_dir.mkdir(parents=True)
    (ts_dir / "rank-0.cupti-utilization.json").write_text(
        _minimal_util(0), encoding="utf-8"
    )
    ts_r1 = ts_dir / "rank-1.cupti-utilization.json"
    ts_r1.write_text(_minimal_util(1), encoding="utf-8")
    # Literal percent-escaped sibling whose raw '<dir>:<prefix>' matches ts_dir's canonical ID.
    sib_dir = ts_root / "2026-12-28T05%3A12" / "utilization"
    sib_dir.mkdir(parents=True)
    (sib_dir / "rank-1.cupti-utilization.json").write_text(
        _minimal_util(2), encoding="utf-8"
    )
    pct_dir = ts_root / "load%50" / "utilization"
    pct_dir.mkdir(parents=True)
    (pct_dir / "rank-2.cupti-utilization.json").write_text(
        _minimal_util(2), encoding="utf-8"
    )
    ts_server = make_http_server(
        ts_root, host="127.0.0.1", port=0, default_run="2026-12-28T05:12:rank-1"
    )
    ts_port = ts_server.server_address[1]
    ts_thread = threading.Thread(target=ts_server.serve_forever, daemon=True)
    ts_thread.start()
    try:
        ts_base = f"http://127.0.0.1:{ts_port}"
        with urllib.request.urlopen(f"{ts_base}/", timeout=5) as resp:
            assert resp.status == 200
            home_html = resp.read().decode("utf-8")
        assert '"run_id":"grow-r1"' in home_html
        assert '"2026-12-28T05%3A12:rank-1"' in home_html

        # Delete the selected summary; viewer canonical ID must now 404 on export and report
        # rather than silently serving the literal percent-escaped sibling directory.
        ts_r1.unlink()
        canon_q = urllib.parse.quote("2026-12-28T05%3A12:rank-1", safe="")
        for ep in (f"/api/export?run={canon_q}", f"/api/report?run={canon_q}"):
            with pytest.raises(urllib.error.HTTPError) as exc_gone:
                urllib.request.urlopen(f"{ts_base}{ep}", timeout=5)
            assert exc_gone.value.code == 404
        # Sibling remains directly addressable via its own canonical ID.
        sib_q = urllib.parse.quote("2026-12-28T05%253A12:rank-1", safe="")
        with urllib.request.urlopen(
            f"{ts_base}/api/report?run={sib_q}", timeout=5
        ) as resp:
            sib_rep = json.loads(resp.read().decode("utf-8"))
        assert sib_rep["rank"] == 2
        assert sib_rep["server_run_id"] == "2026-12-28T05%253A12:rank-1"
    finally:
        ts_server.shutdown()
        ts_server.server_close()

    pct_server = make_http_server(
        ts_root, host="127.0.0.1", port=0, default_run="load%50:rank-2"
    )
    pct_port = pct_server.server_address[1]
    pct_thread = threading.Thread(target=pct_server.serve_forever, daemon=True)
    pct_thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{pct_port}/", timeout=5) as resp:
            assert resp.status == 200
            pct_html = resp.read().decode("utf-8")
        assert '"run_id":"grow-r2"' in pct_html
        assert '"load%2550:rank-2"' in pct_html
    finally:
        pct_server.shutdown()
        pct_server.server_close()


def test_python_m_cli_loads_external_semantics_without_double_import(
    tmp_path: Path,
) -> None:
    import os
    import subprocess
    import sys

    run_dir = _write_synthetic_run(tmp_path / "run_cli_sem")
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    (plugin_dir / "custom_cli_semantics.py").write_text(
        "import tokenspeed_kernel.collection_stats\n"
        "from tokenspeed_kernel import collection_stats as cs_pkg\n"
        "from tokenspeed_kernel.collection_stats import ReportSemantics\n"
        "assert tokenspeed_kernel.collection_stats is cs_pkg\n"
        "assert tokenspeed_kernel.collection_stats.ReportSemantics is ReportSemantics\n"
        "def _classify_layer(ops, module_name, is_draft):\n"
        "    if is_draft:\n"
        "        return None\n"
        "    return ('CustomBlock', 'Custom Block Layers', '#7C3AED')\n"
        "def _label_ops(ops, layer_type, is_draft):\n"
        "    if is_draft:\n"
        "        return\n"
        "    for o in ops:\n"
        "        if o.get('op_name') == 'moe.experts':\n"
        "            o['friendly_name'] = 'Plugin MoE Experts'\n"
        "            o['semantic_key'] = 'Plugin MoE Experts::moe.experts'\n"
        "SEMANTICS = ReportSemantics(\n"
        "    name='cli_plugin',\n"
        "    classify_layer=_classify_layer,\n"
        "    label_layer_ops=_label_ops,\n"
        ")\n",
        encoding="utf-8",
    )

    out_html = tmp_path / "out_sem.html"
    out_json = tmp_path / "out_sem.json"
    pkg_root = str(Path(collection_stats.__file__).resolve().parent.parent)
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (pkg_root, str(plugin_dir), existing_pp) if p
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tokenspeed_kernel.collection_stats",
            str(run_dir),
            "-o",
            str(out_html),
            "--json",
            str(out_json),
            "--semantics",
            "custom_cli_semantics:SEMANTICS",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert out_html.is_file()
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    l0 = next(
        layer
        for layer in rep["views"]["all"]["layers"]
        if layer["key"] == "model.layers.0"
    )
    assert l0["layer_type"] == "CustomBlock"
    assert l0["ops_grouped"][0]["friendly_name"] == "Plugin MoE Experts"


def test_unavailable_timings_excluded_from_averages_and_denominators(
    tmp_path: Path,
) -> None:
    util_dir = tmp_path / "unavail_time" / "utilization"
    util_dir.mkdir(parents=True)
    model_lbl = "layer=None | DemoModel.forward | rank=0 iter=0 call=0 | ts.profile/u/0/layer/0/None/0/None"
    l0_lbl = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/u/0/layer/0/0/0/None"
    op_lbl = "layer=0 | op=gemm.mm | rank=0 iter=0 call=0 | ts.profile/u/0/op/0/0/0/0"
    payload = {
        "schema": "tokenspeed.cupti_utilization/v1",
        "run_id": "unavail-time",
        "rank": 0,
        "hardware": {
            "name": "Test GPU",
            "hbm_bytes_per_second": 4.0e12,
            "compute_flops_per_second": {"bf16_tensor": 800.0e12},
        },
        "scopes": [
            # Step 0: valid model (610 us) and valid layer (510 us)
            {
                "kind": "layer",
                "trace_label": model_lbl,
                "layer_id": None,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 610_000.0,
                "gpu_active_ns": 600_000.0,
                "useful_flops": 2.0e10,
                "estimated_hbm_bytes": 1.0e8,
                "mfu_total": 0.25,
                "estimated_mbu": 0.40,
            },
            {
                "kind": "layer",
                "trace_label": l0_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 510_000.0,
                "gpu_active_ns": 500_000.0,
                "useful_flops": 2.0e10,
                "estimated_hbm_bytes": 1.0e8,
                "mfu_total": 0.25,
                "estimated_mbu": 0.40,
            },
            {
                "kind": "op",
                "trace_label": op_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 500_000.0,
                "gpu_active_ns": 500_000.0,
                "useful_flops": 2.0e10,
                "estimated_hbm_bytes": 1.0e8,
                "mfu_total": 0.25,
                "estimated_mbu": 0.40,
            },
            # Step 1: model & layer timing unavailable (0 ns + reason)
            {
                "kind": "layer",
                "trace_label": model_lbl,
                "layer_id": None,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "gpu_duration_ns": 0.0,
                "gpu_active_ns": 0.0,
                "unavailable_reason": "missing_graph_node_activity",
            },
            {
                "kind": "layer",
                "trace_label": l0_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "gpu_duration_ns": 0.0,
                "gpu_active_ns": 0.0,
                "unavailable_reason": "missing_graph_node_activity",
            },
            {
                "kind": "op",
                "trace_label": op_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "gpu_duration_ns": 0.0,
                "gpu_active_ns": 0.0,
                "unavailable_reason": "missing_graph_node_activity",
            },
        ],
    }
    (util_dir / "rank-0.cupti-utilization.json").write_text(json.dumps(payload))
    rep = build_collection_stats(tmp_path / "unavail_time")
    all_v = rep["views"]["all"]
    assert all_v["summary"]["main_e2e_ms"] == pytest.approx(0.61, abs=1e-3)
    assert all_v["layers"][0]["dur_us"] == pytest.approx(510.0, abs=0.1)
    assert all_v["layers"][0]["e2e_ratio_pct"] == pytest.approx(
        510.0 / 610.0 * 100.0, abs=0.2
    )
    assert all_v["layers"][0]["ops_grouped"][0]["dur_us"] == pytest.approx(500.0)
    # Unavailable step must report None E2E instead of 0 ms.
    assert rep["views"]["s1"]["summary"]["main_e2e_ms"] is None


def test_gpu_memset_included_in_op_kernels_and_timeline(tmp_path: Path) -> None:
    util_dir = tmp_path / "memset_run" / "utilization"
    util_dir.mkdir(parents=True)
    l0_lbl = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/m/0/layer/0/0/0/None"
    op_lbl = "layer=0 | op=memory.zero_buf | rank=0 iter=0 call=0 | ts.profile/m/0/op/0/0/0/0"
    util_payload = {
        "schema": "tokenspeed.cupti_utilization/v1",
        "run_id": "memset-run",
        "rank": 0,
        "hardware": {"name": "Test GPU", "hbm_bytes_per_second": 4.0e12},
        "scopes": [
            {
                "kind": "layer",
                "trace_label": l0_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 250_000.0,
                "gpu_active_ns": 210_000.0,
            },
            {
                "kind": "op",
                "trace_label": op_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 210_000.0,
                "gpu_active_ns": 210_000.0,
            },
        ],
    }
    trace_payload = {
        "traceEvents": [
            {
                "ph": "X",
                "cat": "tokenspeed",
                "tid": "Layer",
                "ts": 1000.0,
                "dur": 250.0,
                "name": "L0",
                "args": {"scope": l0_lbl, "step_id": "s0"},
            },
            {
                "ph": "X",
                "cat": "tokenspeed",
                "tid": "Op",
                "ts": 1010.0,
                "dur": 210.0,
                "name": "zero_buf",
                "args": {"scope": op_lbl, "step_id": "s0"},
            },
            {
                "ph": "X",
                "cat": "gpu_memset",
                "tid": "stream 7",
                "ts": 1010.0,
                "dur": 210.0,
                "name": "cudaMemsetAsync",
                "args": {"stream": 7, "bytes": 4096},
            },
        ]
    }
    (util_dir / "rank-0.cupti-utilization.json").write_text(json.dumps(util_payload))
    with gzip.open(util_dir / "rank-0.cupti.trace.json.gz", "wt") as gz:
        json.dump(trace_payload, gz)

    rep = build_collection_stats(tmp_path / "memset_run")
    l0 = rep["views"]["all"]["layers"][0]
    op = l0["ops_grouped"][0]
    assert len(op["kernels"]) == 1
    assert op["kernels"][0]["cat"] == "gpu_memset"
    assert op["kernel_sum_us"] == pytest.approx(210.0, abs=0.1)
    assert len(l0["timeline"]["kernels"]) == 1
    assert l0["timeline"]["kernels"][0]["cat"] == "gpu_memset"


def test_repeated_scope_without_step_id_assigned_once_in_interval_and_fast_sweep(
    tmp_path: Path,
) -> None:
    util_dir = tmp_path / "replay_owner" / "utilization"
    util_dir.mkdir(parents=True)
    l0_lbl = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/r/0/layer/0/0/0/None"
    op_lbl = "layer=0 | op=gemm.mm | rank=0 iter=0 call=0 | ts.profile/r/0/op/0/0/0/0"
    util_payload = {
        "schema": "tokenspeed.cupti_utilization/v1",
        "run_id": "replay-owner",
        "rank": 0,
        "hardware": {"name": "Test GPU"},
        "scopes": [
            {
                "kind": "layer",
                "trace_label": l0_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 100_000.0,
            },
            {
                "kind": "op",
                "trace_label": op_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 80_000.0,
            },
            {
                "kind": "layer",
                "trace_label": l0_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "gpu_duration_ns": 100_000.0,
            },
            {
                "kind": "op",
                "trace_label": op_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "gpu_duration_ns": 80_000.0,
            },
        ],
    }
    trace_payload = {
        "traceEvents": [
            {
                "ph": "X",
                "cat": "tokenspeed",
                "tid": "Op",
                "ts": 100.0,
                "dur": 80.0,
                "name": "mm",
                "args": {"scope": op_lbl, "step_id": "s0"},
            },
            {
                "ph": "X",
                "cat": "kernel",
                "tid": "stream 7",
                "ts": 105.0,
                "dur": 70.0,
                "name": "gemm_k",
                "args": {"stream": 7, "scope": op_lbl},
            },
            {
                "ph": "X",
                "cat": "tokenspeed",
                "tid": "Op",
                "ts": 500.0,
                "dur": 80.0,
                "name": "mm",
                "args": {"scope": op_lbl, "step_id": "s1"},
            },
            {
                "ph": "X",
                "cat": "kernel",
                "tid": "stream 7",
                "ts": 505.0,
                "dur": 70.0,
                "name": "gemm_k",
                "args": {"stream": 7, "scope": op_lbl},
            },
        ]
    }
    (util_dir / "rank-0.cupti-utilization.json").write_text(json.dumps(util_payload))
    with gzip.open(util_dir / "rank-0.cupti.trace.json.gz", "wt") as gz:
        json.dump(trace_payload, gz)

    rep = build_collection_stats(tmp_path / "replay_owner")
    # Each replay must get exactly 1 kernel launch, never 2.
    assert (
        rep["views"]["s0"]["layers"][0]["ops_grouped"][0]["kernels"][0]["calls"] == 1.0
    )
    assert (
        rep["views"]["s1"]["layers"][0]["ops_grouped"][0]["kernels"][0]["calls"] == 1.0
    )
    assert (
        rep["views"]["all"]["layers"][0]["ops_grouped"][0]["kernels"][0]["calls"] == 1.0
    )


def test_multimodel_same_layer_occ_no_duplication_and_module_path_distinction(
    tmp_path: Path,
) -> None:
    util_dir = tmp_path / "mm_occ" / "utilization"
    util_dir.mkdir(parents=True)
    main_l0 = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/m/0/layer/0/0/0/None"
    draft_l0 = "layer=0 | draft.layers.0 | rank=0 iter=0 call=0 | ts.profile/m/0/layer/0/0/0/None"
    op_attn_out = (
        "layer=0 | op=gemm.mm | rank=0 iter=0 call=0 | ts.profile/m/0/op/0/0/0/0"
    )
    op_mlp_out = (
        "layer=0 | op=gemm.mm | rank=0 iter=0 call=1 | ts.profile/m/0/op/0/0/0/1"
    )
    op_draft = "layer=0 | op=gemm.mm | rank=0 iter=0 call=2 | ts.profile/m/0/op/0/0/0/2"
    op_ambig = "layer=0 | op=gemm.mm | rank=0 iter=0 call=3 | ts.profile/m/0/op/0/0/0/3"
    payload = {
        "schema": "tokenspeed.cupti_utilization/v1",
        "run_id": "mm-occ",
        "rank": 0,
        "hardware": {"name": "Test GPU"},
        "scopes": [
            {
                "kind": "layer",
                "trace_label": main_l0,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "model_name": "MainModel",
                "gpu_duration_ns": 300_000.0,
            },
            {
                "kind": "layer",
                "trace_label": draft_l0,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "model_name": "DraftModel",
                "gpu_duration_ns": 100_000.0,
            },
            {
                "kind": "op",
                "trace_label": op_attn_out,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "model_name": "MainModel",
                "module_path": "self_attn.out_proj",
                "gpu_duration_ns": 120_000.0,
            },
            {
                "kind": "op",
                "trace_label": op_mlp_out,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "model_name": "MainModel",
                "module_path": "mlp.out_proj",
                "gpu_duration_ns": 150_000.0,
            },
            {
                "kind": "op",
                "trace_label": op_draft,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "model_name": "DraftModel",
                "module_path": "self_attn.out_proj",
                "gpu_duration_ns": 90_000.0,
            },
            # Ambiguous op (no model_name, no trace): must not be copied into both layers.
            {
                "kind": "op",
                "trace_label": op_ambig,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 50_000.0,
            },
        ],
    }
    (util_dir / "rank-0.cupti-utilization.json").write_text(json.dumps(payload))
    rep = build_collection_stats(tmp_path / "mm_occ")
    layers = {ly["key"]: ly for ly in rep["views"]["all"]["layers"]}
    main_ops = layers["model.layers.0"]["ops_grouped"]
    draft_ops = layers["draft.layers.0"]["ops_grouped"]
    # self_attn.out_proj (Attention) and mlp.out_proj (MLP / FFN) must remain distinct.
    assert len(main_ops) == 2
    assert {o["module"] for o in main_ops} == {"Attention", "MLP / FFN"}
    assert len(draft_ops) == 1
    assert draft_ops[0]["dur_us"] == pytest.approx(90.0)
    # Ambiguous op appears exactly once globally (50 us), not duplicated across both layers.
    ambig_global = [
        o
        for o in rep["views"]["all"]["global_ops"]
        if o["primary_layer_type"] == "Ambiguous"
    ]
    assert len(ambig_global) == 1
    assert ambig_global[0]["total_dur_us"] == pytest.approx(50.0)


def test_partial_cost_no_extrapolation_layer_type_throughput_and_frequency_weighting(
    tmp_path: Path,
) -> None:
    util_dir = tmp_path / "metrics_acc" / "utilization"
    util_dir.mkdir(parents=True)
    main_l0 = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/a/0/layer/0/0/0/None"
    op_a = "layer=0 | op=gemm.mm | rank=0 iter=0 call=0 | ts.profile/a/0/op/0/0/0/0"
    op_b = "layer=0 | op=gemm.mm | rank=0 iter=0 call=1 | ts.profile/a/0/op/0/0/0/1"
    draft_l0_a = "layer=0 | draft.layers.0 | rank=0 iter=0 call=0 | ts.profile/a/0/layer/0/0/1/None"
    draft_l0_b = "layer=0 | draft.layers.0 | rank=0 iter=0 call=1 | ts.profile/a/0/layer/0/0/2/None"
    payload = {
        "schema": "tokenspeed.cupti_utilization/v1",
        "run_id": "metrics-acc",
        "rank": 0,
        "hardware": {
            "name": "Test GPU",
            "hbm_bytes_per_second": 4.0e12,
            "compute_flops_per_second": {"bf16_tensor": 800.0e12},
        },
        "scopes": [
            # Step 0: main layer has 2 calls to gemm.mm: 20 GF in 100 us + unknown in 300 us
            # Draft layer runs once (60 us).
            {
                "kind": "layer",
                "trace_label": main_l0,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 400_000.0,
            },
            {
                "kind": "op",
                "trace_label": op_a,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 100_000.0,
                "useful_flops": 2.0e10,
                "estimated_hbm_bytes": 1.0e8,
                "mfu_total": 0.25,
                "estimated_mbu": 0.25,
            },
            {
                "kind": "op",
                "trace_label": op_b,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 300_000.0,
                "useful_flops": None,
                "estimated_hbm_bytes": None,
                "unavailable_reason": "padded",
            },
            {
                "kind": "layer",
                "trace_label": draft_l0_a,
                "layer_id": 0,
                "occurrence": 1,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 60_000.0,
            },
            # Step 1: main layer (same 400 us), Draft layer runs TWICE (60 us each).
            {
                "kind": "layer",
                "trace_label": main_l0,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "gpu_duration_ns": 400_000.0,
            },
            {
                "kind": "op",
                "trace_label": op_a,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "gpu_duration_ns": 100_000.0,
                "useful_flops": 2.0e10,
                "estimated_hbm_bytes": 1.0e8,
                "mfu_total": 0.25,
                "estimated_mbu": 0.25,
            },
            {
                "kind": "op",
                "trace_label": op_b,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "gpu_duration_ns": 300_000.0,
                "useful_flops": None,
                "estimated_hbm_bytes": None,
                "unavailable_reason": "padded",
            },
            {
                "kind": "layer",
                "trace_label": draft_l0_a,
                "layer_id": 0,
                "occurrence": 1,
                "iter_id": 1,
                "step_id": "s1",
                "gpu_duration_ns": 60_000.0,
            },
            {
                "kind": "layer",
                "trace_label": draft_l0_b,
                "layer_id": 0,
                "occurrence": 2,
                "iter_id": 1,
                "step_id": "s1",
                "gpu_duration_ns": 60_000.0,
            },
        ],
    }
    (util_dir / "rank-0.cupti-utilization.json").write_text(json.dumps(payload))
    rep = build_collection_stats(tmp_path / "metrics_acc")
    v = rep["views"]["all"]

    # Finding #8: must NOT extrapolate unknown call (20 GF known, NOT 40 GF).
    l0 = next(ly for ly in v["layers"] if ly["key"] == "model.layers.0")
    op_l0 = l0["ops_grouped"][0]
    assert op_l0["flops"] == pytest.approx(2.0e10)
    assert op_l0["hbm_bytes"] == pytest.approx(1.0e8)
    assert op_l0["cost_coverage_partial"] is True
    assert op_l0["achieved_tflops"] == pytest.approx(200.0, abs=0.1)

    g_op = v["global_ops"][0]
    assert g_op["flops"] == pytest.approx(2.0e10)
    assert g_op["hbm_bytes"] == pytest.approx(1.0e8)
    assert g_op["cost_coverage_partial"] is True

    # Finding #7: layer-type throughput must preserve valid-sample duration (200 TFLOP/s, not 100).
    main_lt = next(lt for lt in v["layer_types"] if lt["layer_type"] != "Draft")
    assert main_lt["ops_grouped"][0]["achieved_tflops"] == pytest.approx(200.0, abs=0.1)
    assert main_lt["ops_grouped"][0]["flops"] == pytest.approx(2.0e10)

    # Finding #9: Draft layer runs 1x in s0 and 2x in s1 -> 90 us/step total, 60 us per invocation.
    draft_lt = next(lt for lt in v["layer_types"] if lt["layer_type"] == "Draft")
    assert draft_lt["avg_dur_us"] == pytest.approx(60.0)
    assert draft_lt["total_dur_ms"] == pytest.approx(0.09, abs=1e-4)


def test_server_handles_corrupt_newest_run_and_cache_invalidates_on_trace_change(
    tmp_path: Path,
) -> None:
    import os
    import time

    valid_dir = _write_synthetic_run(tmp_path / "run_good", include_trace=False)
    bad_dir = tmp_path / "run_corrupt" / "utilization"
    bad_dir.mkdir(parents=True)
    bad_util = bad_dir / "rank-0.cupti-utilization.json"
    bad_util.write_text("{truncated json", encoding="utf-8")
    # Ensure bad_util is newer so "/" tries it first.
    now = time.time()
    os.utime(
        valid_dir / "utilization" / "rank-0.cupti-utilization.json",
        (now - 10, now - 10),
    )
    os.utime(bad_util, (now, now))

    server = make_http_server(tmp_path, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Default index page must still return HTTP 200 with run selector and error message.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
        assert '<html lang="en">' in body
        assert "window.__INITIAL_ERROR__" in body
        assert "run_good" in body
        assert "run_corrupt" in body

        # 2. /api/report and /api/export on corrupt run return explicit HTTP 422.
        for endpoint in ("/api/report?run=run_corrupt", "/api/export?run=run_corrupt"):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"http://127.0.0.1:{port}{endpoint}")
            assert exc_info.value.code == 422

        # 3. Valid run initially has no trace (has_trace=False); after trace arrives,
        #    cache must invalidate automatically (Finding #11).
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/report?run=run_good"
        ) as resp:
            rep1 = json.loads(resp.read().decode("utf-8"))
        assert rep1["has_trace"] is False

        trace_path = valid_dir / "utilization" / "rank-0.cupti.trace.json.gz"
        with gzip.open(trace_path, "wt", encoding="utf-8") as gz:
            json.dump(
                {
                    "traceEvents": [
                        {
                            "ph": "X",
                            "cat": "kernel",
                            "tid": "stream 7",
                            "ts": 1004.0,
                            "dur": 50.0,
                            "name": "late_arriving_kernel",
                            "args": {"stream": 7},
                        }
                    ]
                },
                gz,
            )
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/report?run=run_good"
        ) as resp:
            rep2 = json.loads(resp.read().decode("utf-8"))
        assert rep2["has_trace"] is True

        # Deleting the trace must also invalidate the cache.
        trace_path.unlink()
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/report?run=run_good"
        ) as resp:
            rep3 = json.loads(resp.read().decode("utf-8"))
        assert rep3["has_trace"] is False
    finally:
        server.shutdown()
        server.server_close()


def test_english_only_report_and_viewer_assets(tmp_path: Path) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run_en")
    out_html = export_html_report(run_dir)
    html_text = out_html.read_text(encoding="utf-8")
    assert '<html lang="en">' in html_text
    assert re.search(r"[\u4e00-\u9fff]", html_text) is None
    # Verify keyboard navigation controls & dynamic cumulative recomputation exist in assets.
    assert "event-select" in html_text
    assert "ArrowRight" in html_text
    assert "displayCumLayer" in html_text
    assert "displayCumE2e" in html_text


def test_profiling_start_shape_capture_registers_exit_handlers_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import atexit

    from tokenspeed_kernel import profiling as prof_mod

    registered: list = []
    monkeypatch.setattr(atexit, "register", lambda fn: registered.append(fn))
    prof_mod.start_shape_capture()
    prof_mod.start_shape_capture()
    prof_mod.ShapeCapture.get().enabled = False
    assert registered == [
        prof_mod._atexit_stop_profiling,
        prof_mod._atexit_stop_shape_capture,
    ]


def test_sparse_op_denominators_layer_layer_type_and_global(tmp_path: Path) -> None:
    # 1. Layer-type sparse op: 10 layers of same type, 100 us gemm in all 10 layers,
    #    100 us rms_norm in only 1 layer -> group total must be 100 us (~9.09%), not 1000 us.
    lt_dir = tmp_path / "sparse_lt" / "utilization"
    lt_dir.mkdir(parents=True)
    lt_scopes: list[dict[str, object]] = [
        {
            "kind": "layer",
            "trace_label": "MainModel | rank=0 iter=0 call=0 | ts.profile/s/0/model/None/0/0/None",
            "layer_id": None,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": "s0",
            "gpu_duration_ns": 1_100_000.0,
        }
    ]
    for lid in range(10):
        lt_scopes.append(
            {
                "kind": "layer",
                "trace_label": f"layer={lid} | model.layers.{lid} | rank=0 iter=0 call=0 | ts.profile/s/0/layer/{lid}/0/0/None",
                "layer_id": lid,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 200_000.0 if lid == 0 else 100_000.0,
            }
        )
        lt_scopes.append(
            {
                "kind": "op",
                "trace_label": f"layer={lid} | op=gemm.mm | rank=0 iter=0 call=0 | ts.profile/s/0/op/{lid}/0/0/0",
                "layer_id": lid,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "module_path": "self_attn.q_proj",
                "gpu_duration_ns": 100_000.0,
            }
        )
        if lid == 0:
            lt_scopes.append(
                {
                    "kind": "op",
                    "trace_label": "layer=0 | op=layernorm.rms_norm | rank=0 iter=0 call=1 | ts.profile/s/0/op/0/0/0/1",
                    "layer_id": 0,
                    "occurrence": 0,
                    "iter_id": 0,
                    "step_id": "s0",
                    "module_path": "input_layernorm",
                    "gpu_duration_ns": 100_000.0,
                }
            )
    (lt_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "sparse-lt",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": lt_scopes,
            }
        )
    )
    rep_lt = build_collection_stats(tmp_path / "sparse_lt")
    lt_entry = rep_lt["views"]["all"]["layer_types"][0]
    norm_row = next(
        o for o in lt_entry["ops_grouped"] if o["op_name"] == "layernorm.rms_norm"
    )
    assert norm_row["dur_us"] == pytest.approx(10.0)
    assert norm_row["total_group_dur_us"] == pytest.approx(100.0)
    assert norm_row["group_e2e_ratio_pct"] == pytest.approx(
        100.0 / 1100.0 * 100.0, abs=0.1
    )

    # 2. Per-layer & global sparse op across 4 steps + untimed step exclusion.
    st_dir = tmp_path / "sparse_steps" / "utilization"
    st_dir.mkdir(parents=True)
    st_scopes: list[dict[str, object]] = []
    for s_idx in range(4):
        sid = f"s{s_idx}"
        st_scopes.append(
            {
                "kind": "layer",
                "trace_label": f"MainModel | rank=0 iter={s_idx} call=0 | ts.profile/st/0/model/None/{s_idx}/0/None",
                "layer_id": None,
                "occurrence": 0,
                "iter_id": s_idx,
                "step_id": sid,
                "gpu_duration_ns": 200_000.0,
            }
        )
        st_scopes.append(
            {
                "kind": "layer",
                "trace_label": f"layer=0 | model.layers.0 | rank=0 iter={s_idx} call=0 | ts.profile/st/0/layer/0/{s_idx}/0/None",
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": s_idx,
                "step_id": sid,
                "gpu_duration_ns": 200_000.0,
            }
        )
        if s_idx == 0:
            st_scopes.append(
                {
                    "kind": "op",
                    "trace_label": "layer=0 | op=gemm.sparse | rank=0 iter=0 call=0 | ts.profile/st/0/op/0/0/0/0",
                    "layer_id": 0,
                    "occurrence": 0,
                    "iter_id": 0,
                    "step_id": sid,
                    "module_path": "self_attn.q_proj",
                    "gpu_duration_ns": 100_000.0,
                }
            )
            st_scopes.append(
                {
                    "kind": "op",
                    "trace_label": "layer=0 | op=gemm.unavail | rank=0 iter=0 call=1 | ts.profile/st/0/op/0/0/0/1",
                    "layer_id": 0,
                    "occurrence": 0,
                    "iter_id": 0,
                    "step_id": sid,
                    "module_path": "mlp.gate_proj",
                    "gpu_duration_ns": 90_000.0,
                }
            )
        elif s_idx == 1:
            st_scopes.append(
                {
                    "kind": "op",
                    "trace_label": "layer=0 | op=gemm.unavail | rank=0 iter=1 call=1 | ts.profile/st/0/op/0/1/0/1",
                    "layer_id": 0,
                    "occurrence": 0,
                    "iter_id": 1,
                    "step_id": sid,
                    "module_path": "mlp.gate_proj",
                    "gpu_duration_ns": 0.0,
                    "unavailable_reason": "cupti_dropped",
                }
            )
    (st_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "sparse-steps",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": st_scopes,
            }
        )
    )
    rep_st = build_collection_stats(tmp_path / "sparse_steps")
    view = rep_st["views"]["all"]
    l0_ops = {o["op_name"]: o for o in view["layers"][0]["ops_grouped"]}
    g_ops = {o["op_name"]: o for o in view["global_ops"]}
    # gemm.sparse appeared only in step 0 of 4 -> 100 / 4 = 25 us per step, 100 us avg/call.
    assert l0_ops["gemm.sparse"]["dur_us"] == pytest.approx(25.0)
    assert g_ops["gemm.sparse"]["total_dur_us"] == pytest.approx(25.0)
    assert g_ops["gemm.sparse"]["avg_call_dur_us"] == pytest.approx(100.0)
    # gemm.unavail timed in s0 (90 us), present & untimed in s1, absent in s2 & s3 -> 90 / 3 = 30 us.
    assert l0_ops["gemm.unavail"]["dur_us"] == pytest.approx(30.0)
    assert g_ops["gemm.unavail"]["total_dur_us"] == pytest.approx(30.0)
    # Module E2E composition must reflect 25 us (0.025 ms) for Attention, not 100 us.
    attn_comp = next(
        c for c in view["module_composition"] if c["module"] == "Attention"
    )
    assert attn_comp["dur_ms"] == pytest.approx(0.025, abs=1e-4)


def test_module_breakdown_excludes_untimed_layer_calls_with_fallback(
    tmp_path: Path,
) -> None:
    util_dir = tmp_path / "mod_align" / "utilization"
    util_dir.mkdir(parents=True)
    payload = {
        "schema": "tokenspeed.cupti_utilization/v1",
        "run_id": "mod-align",
        "rank": 0,
        "hardware": {"name": "Test GPU"},
        "scopes": [
            # Step 0: valid 100 us layer (60 us Attention + 40 us MoE).
            {
                "kind": "layer",
                "trace_label": "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/m/0/layer/0/0/0/None",
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 100_000.0,
            },
            {
                "kind": "op",
                "trace_label": "layer=0 | op=attention.fwd | rank=0 iter=0 call=0 | ts.profile/m/0/op/0/0/0/0",
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "module_path": "self_attn",
                "gpu_duration_ns": 60_000.0,
            },
            {
                "kind": "op",
                "trace_label": "layer=0 | op=moe.gemm | rank=0 iter=0 call=1 | ts.profile/m/0/op/0/0/0/1",
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "module_path": "moe.experts",
                "gpu_duration_ns": 40_000.0,
            },
            # Step 1: layer timing unavailable (lost MoE record), Attention op still timed at 60 us.
            {
                "kind": "layer",
                "trace_label": "layer=0 | model.layers.0 | rank=0 iter=1 call=0 | ts.profile/m/0/layer/0/1/0/None",
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "gpu_duration_ns": 0.0,
                "unavailable_reason": "cupti_dropped",
            },
            {
                "kind": "op",
                "trace_label": "layer=0 | op=attention.fwd | rank=0 iter=1 call=0 | ts.profile/m/0/op/0/1/0/0",
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "module_path": "self_attn",
                "gpu_duration_ns": 60_000.0,
            },
            {
                "kind": "op",
                "trace_label": "layer=0 | op=moe.gemm | rank=0 iter=1 call=1 | ts.profile/m/0/op/0/1/0/1",
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "module_path": "moe.experts",
                "gpu_duration_ns": 0.0,
                "unavailable_reason": "cupti_dropped",
            },
            # Layer 1: all calls lack layer timing -> fallback sums over all calls.
            {
                "kind": "layer",
                "trace_label": "layer=1 | model.layers.1 | rank=0 iter=0 call=0 | ts.profile/m/0/layer/1/0/0/None",
                "layer_id": 1,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 0.0,
                "unavailable_reason": "cupti_dropped",
            },
            {
                "kind": "op",
                "trace_label": "layer=1 | op=attention.fwd | rank=0 iter=0 call=0 | ts.profile/m/0/op/1/0/0/0",
                "layer_id": 1,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "module_path": "self_attn",
                "gpu_duration_ns": 50_000.0,
            },
        ],
    }
    (util_dir / "rank-0.cupti-utilization.json").write_text(json.dumps(payload))
    rep = build_collection_stats(tmp_path / "mod_align")
    view = rep["views"]["all"]
    layers = {ly["key"]: ly for ly in view["layers"]}
    assert layers["model.layers.0"]["module_breakdown_us"][
        "Attention"
    ] == pytest.approx(60.0)
    assert layers["model.layers.0"]["module_breakdown_us"]["MoE"] == pytest.approx(40.0)
    # Layer 1 has no valid layer duration -> fallback still reports 50 us.
    assert layers["model.layers.1"]["module_breakdown_us"][
        "Attention"
    ] == pytest.approx(50.0)
    lt_moe = next(
        lt for lt in view["layer_types"] if "model.layers.0" in lt["layer_keys"]
    )
    lt_attn = next(m for m in lt_moe["module_breakdown"] if m["module"] == "Attention")
    assert lt_attn["dur_us"] == pytest.approx(60.0)
    assert lt_attn["pct"] == pytest.approx(60.0)


def test_server_handles_truncated_gzip_trace_and_missing_scope_field(
    tmp_path: Path,
) -> None:
    import os
    import time

    valid_dir = _write_synthetic_run(tmp_path / "run_good", include_trace=False)

    # 1. Run with valid summary JSON + truncated gzip trace (raises EOFError).
    trunc_dir = _write_synthetic_run(tmp_path / "run_trunc_gz", include_trace=True)
    gz_path = trunc_dir / "utilization" / "rank-0.cupti.trace.json.gz"
    raw_gz = gz_path.read_bytes()
    gz_path.write_bytes(raw_gz[: max(12, len(raw_gz) // 2)])

    # 2. Run with valid JSON missing required scope field 'trace_label' (raises KeyError).
    bad_schema_dir = tmp_path / "run_missing_field" / "utilization"
    bad_schema_dir.mkdir(parents=True)
    bad_schema_util = bad_schema_dir / "rank-0.cupti-utilization.json"
    bad_schema_util.write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "bad-schema",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": [{"kind": "op", "step_id": "s0"}],
            }
        ),
        encoding="utf-8",
    )

    now = time.time()
    os.utime(
        valid_dir / "utilization" / "rank-0.cupti-utilization.json",
        (now - 30, now - 30),
    )
    os.utime(bad_schema_util, (now - 10, now - 10))
    os.utime(
        trunc_dir / "utilization" / "rank-0.cupti-utilization.json",
        (now, now),
    )

    server = make_http_server(tmp_path, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Default index page stays HTTP 200 when newest run has a truncated gzip trace.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
        assert "window.__INITIAL_ERROR__" in body
        assert "run_good" in body
        assert "run_trunc_gz" in body

        # Direct report/export for both truncated gzip and missing-field summary return 422.
        for bad_run in ("run_trunc_gz", "run_missing_field"):
            for endpoint in (
                f"/api/report?run={bad_run}",
                f"/api/export?run={bad_run}",
                f"/?run={bad_run}",
            ):
                with pytest.raises(urllib.error.HTTPError) as exc_info:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}{endpoint}")
                assert exc_info.value.code == 422

        # Unknown run lookup still returns HTTP 404 (KeyError reserved for lookup).
        for endpoint in (
            "/api/report?run=does_not_exist",
            "/api/export?run=does_not_exist",
            "/?run=does_not_exist",
        ):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"http://127.0.0.1:{port}{endpoint}")
            assert exc_info.value.code == 404

        # Make missing-field run newest: default "/" must still return 200 with selector (not 404).
        os.utime(bad_schema_util, (now + 10, now + 10))
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            body2 = resp.read().decode("utf-8")
        assert "window.__INITIAL_ERROR__" in body2
        assert "run_good" in body2
    finally:
        server.shutdown()
        server.server_close()


def test_unavailable_draft_main_fallback_and_total_step_average(
    tmp_path: Path,
) -> None:
    # 1. Unavailable draft timing in step 1 must not be averaged as 0 or shown as 0 ms.
    d_dir = tmp_path / "draft_unavail" / "utilization"
    d_dir.mkdir(parents=True)
    (d_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "draft-unavail",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": [
                    {
                        "kind": "layer",
                        "trace_label": "MainModel | rank=0 iter=0 call=0 | ts.profile/d/0/model/None/0/0/None",
                        "layer_id": None,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 100_000.0,
                    },
                    {
                        "kind": "layer",
                        "trace_label": "DraftModel | rank=0 iter=0 call=0 | ts.profile/d/0/model/None/0/1/None",
                        "layer_id": None,
                        "occurrence": 1,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 80_000.0,
                    },
                    {
                        "kind": "layer",
                        "trace_label": "MainModel | rank=0 iter=1 call=0 | ts.profile/d/0/model/None/1/0/None",
                        "layer_id": None,
                        "occurrence": 0,
                        "iter_id": 1,
                        "step_id": "s1",
                        "gpu_duration_ns": 100_000.0,
                    },
                    {
                        "kind": "layer",
                        "trace_label": "DraftModel | rank=0 iter=1 call=0 | ts.profile/d/0/model/None/1/1/None",
                        "layer_id": None,
                        "occurrence": 1,
                        "iter_id": 1,
                        "step_id": "s1",
                        "gpu_duration_ns": 0.0,
                        "unavailable_reason": "cupti_dropped",
                    },
                ],
            }
        )
    )
    rep_d = build_collection_stats(tmp_path / "draft_unavail")
    assert rep_d["views"]["s1"]["summary"]["draft_e2e_ms"] is None
    assert rep_d["views"]["s1"]["summary"]["total_step_e2e_ms"] is None
    assert rep_d["views"]["all"]["summary"]["draft_e2e_ms"] == pytest.approx(0.08)
    assert rep_d["views"]["all"]["summary"]["total_step_e2e_ms"] == pytest.approx(0.18)
    s1_bar = next(s for s in rep_d["steps"] if s["key"] == "s1")
    assert s1_bar["draft_e2e_ms"] is None

    # 2. Main fallback without model scope returns None if any main layer lacks timing.
    fb_dir = tmp_path / "main_fb" / "utilization"
    fb_dir.mkdir(parents=True)
    (fb_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "main-fb",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": [
                    {
                        "kind": "layer",
                        "trace_label": "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/f/0/layer/0/0/0/None",
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 100_000.0,
                    },
                    {
                        "kind": "layer",
                        "trace_label": "layer=1 | model.layers.1 | rank=0 iter=0 call=0 | ts.profile/f/0/layer/1/0/0/None",
                        "layer_id": 1,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 0.0,
                        "unavailable_reason": "cupti_dropped",
                    },
                ],
            }
        )
    )
    rep_fb = build_collection_stats(tmp_path / "main_fb")
    assert rep_fb["views"]["all"]["summary"]["main_e2e_ms"] is None
    assert rep_fb["views"]["all"]["summary"]["draft_e2e_ms"] == 0.0

    # 3. Total step E2E averages valid per-step totals rather than adding mismatched means.
    tot_dir = tmp_path / "total_avg" / "utilization"
    tot_dir.mkdir(parents=True)
    (tot_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "total-avg",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": [
                    # Step 0: main=100 us, draft=20 us -> total=120 us.
                    {
                        "kind": "layer",
                        "trace_label": "MainModel | rank=0 iter=0 call=0 | ts.profile/t/0/model/None/0/0/None",
                        "layer_id": None,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 100_000.0,
                    },
                    {
                        "kind": "layer",
                        "trace_label": "DraftModel | rank=0 iter=0 call=0 | ts.profile/t/0/model/None/0/1/None",
                        "layer_id": None,
                        "occurrence": 1,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 20_000.0,
                    },
                    # Step 1: main=unavailable, draft=60 us -> total=None.
                    {
                        "kind": "layer",
                        "trace_label": "MainModel | rank=0 iter=1 call=0 | ts.profile/t/0/model/None/1/0/None",
                        "layer_id": None,
                        "occurrence": 0,
                        "iter_id": 1,
                        "step_id": "s1",
                        "gpu_duration_ns": 0.0,
                        "unavailable_reason": "cupti_dropped",
                    },
                    {
                        "kind": "layer",
                        "trace_label": "DraftModel | rank=0 iter=1 call=0 | ts.profile/t/0/model/None/1/1/None",
                        "layer_id": None,
                        "occurrence": 1,
                        "iter_id": 1,
                        "step_id": "s1",
                        "gpu_duration_ns": 60_000.0,
                    },
                ],
            }
        )
    )
    rep_tot = build_collection_stats(tmp_path / "total_avg")
    s_all = rep_tot["views"]["all"]["summary"]
    assert s_all["main_e2e_ms"] == pytest.approx(0.1)
    assert s_all["draft_e2e_ms"] == pytest.approx(0.04)
    # Only step 0 has a valid total (120 us); must NOT be 100 + 40 = 140 us.
    assert s_all["total_step_e2e_ms"] == pytest.approx(0.12)


def test_kernel_attribution_explicit_scope_beats_shared_correlation_and_respects_replay(
    tmp_path: Path,
) -> None:
    util_dir = tmp_path / "corr_prio" / "utilization"
    util_dir.mkdir(parents=True)
    l0_lbl = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/c/0/layer/0/0/0/None"
    op0_lbl = "layer=0 | op=gemm.op0 | rank=0 iter=0 call=0 | ts.profile/c/0/op/0/0/0/0"
    op1_lbl = "layer=0 | op=gemm.op1 | rank=0 iter=0 call=1 | ts.profile/c/0/op/0/0/0/1"
    util_payload = {
        "schema": "tokenspeed.cupti_utilization/v1",
        "run_id": "corr-prio",
        "rank": 0,
        "hardware": {"name": "Test GPU"},
        "scopes": [
            # Replay s0: op0 and op1 share correlation=42.
            {
                "kind": "layer",
                "trace_label": l0_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 150_000.0,
            },
            {
                "kind": "op",
                "trace_label": op0_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "correlation": 42,
                "graph_node_ids": [10],
                "gpu_duration_ns": 50_000.0,
            },
            {
                "kind": "op",
                "trace_label": op1_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "correlation": 42,
                "graph_node_ids": [11],
                "gpu_duration_ns": 60_000.0,
            },
            # Replay s1: reuses correlation=42 in a later interval.
            {
                "kind": "layer",
                "trace_label": l0_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "gpu_duration_ns": 150_000.0,
            },
            {
                "kind": "op",
                "trace_label": op0_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "correlation": 42,
                "gpu_duration_ns": 50_000.0,
            },
        ],
    }
    trace_payload = {
        "traceEvents": [
            {
                "ph": "X",
                "cat": "tokenspeed",
                "tid": "Op",
                "ts": 100.0,
                "dur": 50.0,
                "name": "op0",
                "args": {"scope": op0_lbl, "step_id": "s0", "stream": 7},
            },
            {
                "ph": "X",
                "cat": "tokenspeed",
                "tid": "Op",
                "ts": 160.0,
                "dur": 60.0,
                "name": "op1",
                "args": {"scope": op1_lbl, "step_id": "s0", "stream": 7},
            },
            # Explicitly scoped to op0 while sharing correlation=42 with op1.
            {
                "ph": "X",
                "cat": "kernel",
                "tid": "stream 7",
                "ts": 110.0,
                "dur": 20.0,
                "name": "kernel_for_op0",
                "args": {"stream": 7, "scope": op0_lbl, "correlation": 42},
            },
            # Shared correlation=42 without scope, disambiguated via graph_node_id + interval.
            {
                "ph": "X",
                "cat": "kernel",
                "tid": "stream 7",
                "ts": 170.0,
                "dur": 25.0,
                "name": "kernel_for_op1",
                "args": {"stream": 7, "correlation": 42, "graph_node_id": 11},
            },
            # Step s1 op and kernel (no step_id on kernel; must not be stolen by s0).
            {
                "ph": "X",
                "cat": "tokenspeed",
                "tid": "Op",
                "ts": 500.0,
                "dur": 50.0,
                "name": "op0",
                "args": {"scope": op0_lbl, "step_id": "s1", "stream": 7},
            },
            {
                "ph": "X",
                "cat": "kernel",
                "tid": "stream 7",
                "ts": 510.0,
                "dur": 30.0,
                "name": "kernel_for_s1",
                "args": {"stream": 7, "correlation": 42},
            },
        ]
    }
    (util_dir / "rank-0.cupti-utilization.json").write_text(json.dumps(util_payload))
    with gzip.open(util_dir / "rank-0.cupti.trace.json.gz", "wt") as gz:
        json.dump(trace_payload, gz)

    rep = build_collection_stats(tmp_path / "corr_prio")
    s0_ops = {o["op_name"]: o for o in rep["views"]["s0"]["layers"][0]["ops_grouped"]}
    s1_ops = {o["op_name"]: o for o in rep["views"]["s1"]["layers"][0]["ops_grouped"]}
    assert [k["name"] for k in s0_ops["gemm.op0"]["kernels"]] == ["kernel_for_op0"]
    assert [k["name"] for k in s0_ops["gemm.op1"]["kernels"]] == ["kernel_for_op1"]
    assert [k["name"] for k in s1_ops["gemm.op0"]["kernels"]] == ["kernel_for_s1"]


def test_unresolved_layer_op_isolated_from_main_model_global_row_and_modules(
    tmp_path: Path,
) -> None:
    util_dir = tmp_path / "unres_iso" / "utilization"
    util_dir.mkdir(parents=True)
    main_l0 = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/u/0/layer/0/0/0/None"
    draft_l0 = "layer=0 | draft.layers.0 | rank=0 iter=0 call=0 | ts.profile/u/0/layer/0/0/0/None"
    op_main = "layer=0 | op=gemm.mm | rank=0 iter=0 call=0 | ts.profile/u/0/op/0/0/0/0"
    op_ambig = "layer=0 | op=gemm.mm | rank=0 iter=0 call=1 | ts.profile/u/0/op/0/0/0/1"
    payload = {
        "schema": "tokenspeed.cupti_utilization/v1",
        "run_id": "unres-iso",
        "rank": 0,
        "hardware": {"name": "Test GPU"},
        "scopes": [
            {
                "kind": "layer",
                "trace_label": main_l0,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "model_name": "MainModel",
                "gpu_duration_ns": 200_000.0,
            },
            {
                "kind": "layer",
                "trace_label": draft_l0,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "model_name": "DraftModel",
                "gpu_duration_ns": 80_000.0,
            },
            {
                "kind": "op",
                "trace_label": op_main,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "model_name": "MainModel",
                "module_path": "self_attn.out_proj",
                "gpu_duration_ns": 120_000.0,
            },
            # Ambiguous op sharing the exact same module_path as the main-model op.
            {
                "kind": "op",
                "trace_label": op_ambig,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "module_path": "self_attn.out_proj",
                "gpu_duration_ns": 50_000.0,
            },
        ],
    }
    (util_dir / "rank-0.cupti-utilization.json").write_text(json.dumps(payload))
    rep = build_collection_stats(tmp_path / "unres_iso")
    view = rep["views"]["all"]
    main_rows = [o for o in view["global_ops"] if o["module"] == "Attention"]
    unres_rows = [
        o for o in view["global_ops"] if o["primary_layer_type"] == "Ambiguous"
    ]
    assert len(main_rows) == 1
    assert main_rows[0]["total_dur_us"] == pytest.approx(120.0)
    assert main_rows[0]["sample_layer_key"] == "model.layers.0"
    assert main_rows[0]["layer_count"] == 1
    assert len(unres_rows) == 1
    assert unres_rows[0]["module"] == "Unresolved"
    assert unres_rows[0]["semantic_key"].startswith("Unresolved::")
    assert unres_rows[0]["total_dur_us"] == pytest.approx(50.0)
    assert unres_rows[0]["sample_layer_key"] is None
    assert unres_rows[0]["layer_count"] == 0
    mod_comp = {c["module"]: c for c in view["module_composition"]}
    assert "Unresolved" not in mod_comp
    assert mod_comp["Attention"]["dur_ms"] == pytest.approx(0.12, abs=1e-4)

    # Viewer roofline tooltip must treat Ambiguous like Non-Layer and omit dead click prompts.
    app_js = REPORT_ASSETS["app.js"][1]
    assert 'p.primary_layer_type !== "Ambiguous"' in app_js


def test_partly_timed_step_and_layer_call_exclude_incomplete_units(
    tmp_path: Path,
) -> None:
    # 1. Two steps, four identical layers with 100 us Attention each;
    #    step 1 loses timing on 3 of the 4 layers.
    s2_dir = tmp_path / "partly_timed_two_steps" / "utilization"
    s2_dir.mkdir(parents=True)
    scopes: list[dict] = []
    for s_idx in range(2):
        sid = f"s{s_idx}"
        scopes.append(
            {
                "kind": "layer",
                "trace_label": f"MainModel | rank=0 iter={s_idx} call=0 | ts.profile/p/0/model/None/{s_idx}/0/None",
                "layer_id": None,
                "occurrence": 0,
                "iter_id": s_idx,
                "step_id": sid,
                "gpu_duration_ns": 400_000.0,
            }
        )
        for lid in range(4):
            timed = s_idx == 0 or lid == 0
            scopes.append(
                {
                    "kind": "layer",
                    "trace_label": f"layer={lid} | model.layers.{lid} | rank=0 iter={s_idx} call=0 | ts.profile/p/0/layer/{lid}/{s_idx}/0/None",
                    "layer_id": lid,
                    "occurrence": 0,
                    "iter_id": s_idx,
                    "step_id": sid,
                    "gpu_duration_ns": 100_000.0 if timed else 0.0,
                    **({} if timed else {"unavailable_reason": "cupti_dropped"}),
                }
            )
            scopes.append(
                {
                    "kind": "op",
                    "trace_label": f"layer={lid} | op=attention.fwd | rank=0 iter={s_idx} call=0 | ts.profile/p/0/op/{lid}/{s_idx}/0/0",
                    "layer_id": lid,
                    "occurrence": 0,
                    "iter_id": s_idx,
                    "step_id": sid,
                    "module_path": "self_attn",
                    "gpu_duration_ns": 100_000.0 if timed else 0.0,
                    **({} if timed else {"unavailable_reason": "cupti_dropped"}),
                }
            )
    (s2_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "partly-timed-two-steps",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": scopes,
            }
        )
    )
    rep_2s = build_collection_stats(tmp_path / "partly_timed_two_steps")
    v2 = rep_2s["views"]["all"]
    g_attn = next(o for o in v2["global_ops"] if o["op_name"] == "attention.fwd")
    lt_attn = next(
        o
        for o in v2["layer_types"][0]["ops_grouped"]
        if o["op_name"] == "attention.fwd"
    )
    # Global, layer-type group, and module composition must all agree on 400 us (no 37.5% fake bubble).
    assert g_attn["total_dur_us"] == pytest.approx(400.0)
    assert lt_attn["total_group_dur_us"] == pytest.approx(400.0)
    assert all(
        ly["ops_grouped"][0]["dur_us"] == pytest.approx(100.0) for ly in v2["layers"]
    )
    mod_comp = {c["module"]: c for c in v2["module_composition"]}
    assert mod_comp["Attention"]["dur_ms"] == pytest.approx(0.4, abs=1e-4)
    assert "Bubble / Unscoped" not in mod_comp

    # 2. Single step, four layers, one call untimed -> global total unavailable (not 300 us / 75%).
    s1_dir = tmp_path / "partly_timed_one_step" / "utilization"
    s1_dir.mkdir(parents=True)
    s1_scopes: list[dict] = [
        {
            "kind": "layer",
            "trace_label": "MainModel | rank=0 iter=0 call=0 | ts.profile/p1/0/model/None/0/0/None",
            "layer_id": None,
            "occurrence": 0,
            "iter_id": 0,
            "step_id": "s0",
            "gpu_duration_ns": 400_000.0,
        }
    ]
    for lid in range(4):
        timed = lid < 3
        s1_scopes.append(
            {
                "kind": "layer",
                "trace_label": f"layer={lid} | model.layers.{lid} | rank=0 iter=0 call=0 | ts.profile/p1/0/layer/{lid}/0/0/None",
                "layer_id": lid,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 100_000.0 if timed else 0.0,
                **({} if timed else {"unavailable_reason": "cupti_dropped"}),
            }
        )
        s1_scopes.append(
            {
                "kind": "op",
                "trace_label": f"layer={lid} | op=attention.fwd | rank=0 iter=0 call=0 | ts.profile/p1/0/op/{lid}/0/0/0",
                "layer_id": lid,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "module_path": "self_attn",
                "useful_flops": 1.0e10,
                "estimated_hbm_bytes": 1.0e8,
                "gpu_duration_ns": 100_000.0 if timed else 0.0,
                **({} if timed else {"unavailable_reason": "cupti_dropped"}),
            }
        )
    (s1_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "partly-timed-one-step",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": s1_scopes,
            }
        )
    )
    rep_1s = build_collection_stats(tmp_path / "partly_timed_one_step")
    v1 = rep_1s["views"]["all"]
    g1 = next(o for o in v1["global_ops"] if o["op_name"] == "attention.fwd")
    lt1 = next(
        o
        for o in v1["layer_types"][0]["ops_grouped"]
        if o["op_name"] == "attention.fwd"
    )
    # No complete step exists: fall back to the known partial lower bound (300 us),
    # expose timing availability separately, and keep cost flags clean.
    assert g1["total_dur_us"] == pytest.approx(300.0)
    assert g1["avg_call_dur_us"] == pytest.approx(100.0)
    assert g1["has_unavailable_timing"] is True
    assert g1["timing_coverage_partial"] is True
    assert g1["has_unavailable_cost"] is False
    assert g1["cost_coverage_partial"] is False
    assert lt1["total_group_dur_us"] == pytest.approx(400.0)
    assert lt1["has_unavailable_timing"] is True
    assert lt1["timing_coverage_partial"] is False
    assert lt1["has_unavailable_cost"] is False
    assert lt1["cost_coverage_partial"] is False
    v1_comp = {c["module"]: c for c in v1["module_composition"]}
    assert v1_comp["Attention"]["dur_ms"] == pytest.approx(0.3, abs=1e-4)
    assert "Bubble / Unscoped" not in v1_comp
    assert "Untimed / Unscoped" in v1_comp
    assert "timing_coverage_partial" in REPORT_ASSETS["app.js"][1]

    # 4. All calls untimed with measured kernel attached -> None duration and None shares (not 0%).
    ut_dir = tmp_path / "all_untimed_with_kernel" / "utilization"
    ut_dir.mkdir(parents=True)
    ut_l0 = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/ut/0/layer/0/0/0/None"
    ut_op = (
        "layer=0 | op=gemm.untimed | rank=0 iter=0 call=0 | ts.profile/ut/0/op/0/0/0/0"
    )
    (ut_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "all-untimed",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": [
                    {
                        "kind": "layer",
                        "trace_label": ut_l0,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 200_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": ut_op,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "module_path": "mlp.gate_proj",
                        "gpu_duration_ns": 0.0,
                        "unavailable_reason": "cupti_dropped",
                    },
                ],
            }
        )
    )
    with gzip.open(ut_dir / "rank-0.cupti.trace.json.gz", "wt") as gz:
        json.dump(
            {
                "traceEvents": [
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 10.0,
                        "dur": 100.0,
                        "name": "untimed_op_kernel",
                        "args": {"stream": 1, "scope": ut_op, "step_id": "s0"},
                    }
                ]
            },
            gz,
        )
    rep_ut = build_collection_stats(tmp_path / "all_untimed_with_kernel")
    v_ut = rep_ut["views"]["all"]
    ut_lg = v_ut["layers"][0]["ops_grouped"][0]
    ut_lt = v_ut["layer_types"][0]["ops_grouped"][0]
    ut_gl = v_ut["global_ops"][0]
    assert ut_lg["dur_us"] is None
    assert ut_lg["layer_ratio_pct"] is None
    assert ut_lg["e2e_ratio_pct"] is None
    assert ut_lg["cum_layer_pct"] is None
    assert ut_lg["has_unavailable_timing"] is True
    assert ut_lg["timing_coverage_partial"] is False
    assert ut_lg["kernels"][0]["dur_us"] == pytest.approx(100.0)
    assert ut_lg["kernels"][0]["pct_of_op"] is None
    assert ut_lt["dur_us"] is None
    assert ut_lt["layer_ratio_pct"] is None
    assert ut_lt["e2e_ratio_pct"] is None
    assert ut_lt["group_e2e_ratio_pct"] is None
    assert ut_lt["kernels"][0]["pct_of_op"] is None
    assert ut_gl["total_dur_us"] is None
    assert ut_gl["e2e_ratio_pct"] is None
    assert ut_gl["cum_e2e_pct"] is None
    assert ut_gl["kernels"][0]["dur_us"] == pytest.approx(100.0)
    assert ut_gl["kernels"][0]["pct_of_op"] is None

    # 3. Partly-timed layer call (2x100 us calls/layer; step 0 has 2/2 timed, step 1 has 1/2 timed).
    lc_dir = tmp_path / "partly_timed_layer_call" / "utilization"
    lc_dir.mkdir(parents=True)
    lc_scopes: list[dict] = []
    for s_idx in range(2):
        sid = f"s{s_idx}"
        lc_scopes.append(
            {
                "kind": "layer",
                "trace_label": f"layer=0 | model.layers.0 | rank=0 iter={s_idx} call=0 | ts.profile/lc/0/layer/0/{s_idx}/0/None",
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": s_idx,
                "step_id": sid,
                "gpu_duration_ns": 200_000.0,
            }
        )
        for c_idx in range(2):
            timed = s_idx == 0 or c_idx == 0
            lc_scopes.append(
                {
                    "kind": "op",
                    "trace_label": f"layer=0 | op=gemm.mm | rank=0 iter={s_idx} call={c_idx} | ts.profile/lc/0/op/0/{s_idx}/0/{c_idx}",
                    "layer_id": 0,
                    "occurrence": 0,
                    "iter_id": s_idx,
                    "step_id": sid,
                    "module_path": "mlp.gate_proj",
                    "gpu_duration_ns": 100_000.0 if timed else 0.0,
                    **({} if timed else {"unavailable_reason": "cupti_dropped"}),
                }
            )
    (lc_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "partly-timed-layer-call",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": lc_scopes,
            }
        )
    )
    rep_lc = build_collection_stats(tmp_path / "partly_timed_layer_call")
    vlc = rep_lc["views"]["all"]
    assert vlc["layers"][0]["ops_grouped"][0]["dur_us"] == pytest.approx(200.0)
    assert vlc["layer_types"][0]["ops_grouped"][0]["dur_us"] == pytest.approx(200.0)
    assert vlc["global_ops"][0]["total_dur_us"] == pytest.approx(200.0)


def test_kernel_denominators_match_op_duration_denominators_at_all_levels(
    tmp_path: Path,
) -> None:
    util_dir = tmp_path / "kernel_denom" / "utilization"
    util_dir.mkdir(parents=True)
    l0_s0 = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/kd/0/layer/0/0/0/None"
    l0_s1 = "layer=0 | model.layers.0 | rank=0 iter=1 call=0 | ts.profile/kd/0/layer/0/1/0/None"
    op_s0 = "layer=0 | op=gemm.proj | rank=0 iter=0 call=0 | ts.profile/kd/0/op/0/0/0/0"
    op_s1 = "layer=0 | op=gemm.proj | rank=0 iter=1 call=0 | ts.profile/kd/0/op/0/1/0/0"
    util_payload = {
        "schema": "tokenspeed.cupti_utilization/v1",
        "run_id": "kernel-denom",
        "rank": 0,
        "hardware": {"name": "Test GPU"},
        "scopes": [
            {
                "kind": "layer",
                "trace_label": l0_s0,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 100_000.0,
            },
            {
                "kind": "op",
                "trace_label": op_s0,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "module_path": "mlp.gate_proj",
                "gpu_duration_ns": 100_000.0,
            },
            # Step 1: timing unavailable and no trace span (matching exporter behavior).
            {
                "kind": "layer",
                "trace_label": l0_s1,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "gpu_duration_ns": 0.0,
                "unavailable_reason": "cupti_dropped",
            },
            {
                "kind": "op",
                "trace_label": op_s1,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "module_path": "mlp.gate_proj",
                "gpu_duration_ns": 0.0,
                "unavailable_reason": "cupti_dropped",
            },
        ],
    }
    trace_payload = {
        "traceEvents": [
            {
                "ph": "X",
                "cat": "tokenspeed",
                "tid": "Layer",
                "ts": 10.0,
                "dur": 100.0,
                "name": "L0",
                "args": {"scope": l0_s0, "step_id": "s0"},
            },
            {
                "ph": "X",
                "cat": "tokenspeed",
                "tid": "Op",
                "ts": 10.0,
                "dur": 100.0,
                "name": "gemm.proj",
                "args": {"scope": op_s0, "step_id": "s0"},
            },
            {
                "ph": "X",
                "cat": "kernel",
                "tid": "stream 7",
                "ts": 10.0,
                "dur": 100.0,
                "name": "gemm_kernel_100us",
                "args": {"device": 0, "stream": 7, "correlation": 1},
            },
        ]
    }
    (util_dir / "rank-0.cupti-utilization.json").write_text(json.dumps(util_payload))
    with gzip.open(util_dir / "rank-0.cupti.trace.json.gz", "wt") as gz:
        json.dump(trace_payload, gz)

    rep = build_collection_stats(tmp_path / "kernel_denom")
    view = rep["views"]["all"]
    layer_grouped = view["layers"][0]["ops_grouped"][0]
    layer_ordered = view["layers"][0]["ops_ordered"][0]
    ltype_op = view["layer_types"][0]["ops_grouped"][0]
    global_op = view["global_ops"][0]

    for row in (layer_grouped, layer_ordered, ltype_op):
        assert row["dur_us"] == pytest.approx(100.0)
        assert len(row["kernels"]) == 1
        assert row["kernels"][0]["calls"] == pytest.approx(1.0)
        assert row["kernels"][0]["dur_us"] == pytest.approx(100.0)
        assert row["kernels"][0]["pct_of_op"] == pytest.approx(100.0)
    assert global_op["total_dur_us"] == pytest.approx(100.0)
    assert len(global_op["kernels"]) == 1
    assert global_op["kernels"][0]["calls"] == pytest.approx(1.0)
    assert global_op["kernels"][0]["dur_us"] == pytest.approx(100.0)
    assert global_op["kernels"][0]["pct_of_op"] == pytest.approx(100.0)


def test_shared_external_or_scope_id_narrows_by_correlation_and_scales_linearly(
    tmp_path: Path,
) -> None:
    # 1. Shared external_id and shared scope_id with identical spans narrow by correlation.
    nar_dir = tmp_path / "narrow_corr" / "utilization"
    nar_dir.mkdir(parents=True)
    l0 = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/n/0/layer/0/0/0/None"
    op_e0 = "layer=0 | op=gemm.ext0 | rank=0 iter=0 call=0 | ts.profile/n/0/op/0/0/0/0"
    op_e1 = "layer=0 | op=gemm.ext1 | rank=0 iter=0 call=1 | ts.profile/n/0/op/0/0/0/1"
    op_s0 = "layer=0 | op=gemm.sid0 | rank=0 iter=0 call=2 | ts.profile/n/0/op/0/0/0/2"
    op_s1 = "layer=0 | op=gemm.sid1 | rank=0 iter=0 call=3 | ts.profile/n/0/op/0/0/0/3"
    util_nar = {
        "schema": "tokenspeed.cupti_utilization/v1",
        "run_id": "narrow-corr",
        "rank": 0,
        "hardware": {"name": "Test GPU"},
        "scopes": [
            {
                "kind": "layer",
                "trace_label": l0,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "gpu_duration_ns": 200_000.0,
            },
            {
                "kind": "op",
                "trace_label": op_e0,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "external_id": 12,
                "correlation": 45,
                "gpu_duration_ns": 50_000.0,
            },
            {
                "kind": "op",
                "trace_label": op_e1,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "external_id": 12,
                "correlation": 46,
                "gpu_duration_ns": 50_000.0,
            },
            {
                "kind": "op",
                "trace_label": op_s0,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "scope_id": 99,
                "correlation": 55,
                "gpu_duration_ns": 50_000.0,
            },
            {
                "kind": "op",
                "trace_label": op_s1,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "scope_id": 99,
                "correlation": 56,
                "gpu_duration_ns": 50_000.0,
            },
        ],
    }
    trace_nar = {
        "traceEvents": [
            {
                "ph": "X",
                "cat": "tokenspeed",
                "tid": "Op",
                "ts": 100.0,
                "dur": 50.0,
                "name": "ext0",
                "args": {"scope": op_e0, "step_id": "s0"},
            },
            {
                "ph": "X",
                "cat": "tokenspeed",
                "tid": "Op",
                "ts": 100.0,
                "dur": 50.0,
                "name": "ext1",
                "args": {"scope": op_e1, "step_id": "s0"},
            },
            {
                "ph": "X",
                "cat": "kernel",
                "tid": "stream 7",
                "ts": 110.0,
                "dur": 20.0,
                "name": "k_ext_46",
                "args": {"stream": 7, "external_id": 12, "correlation": 46},
            },
            {
                "ph": "X",
                "cat": "tokenspeed",
                "tid": "Op",
                "ts": 200.0,
                "dur": 50.0,
                "name": "sid0",
                "args": {"scope": op_s0, "step_id": "s0"},
            },
            {
                "ph": "X",
                "cat": "tokenspeed",
                "tid": "Op",
                "ts": 200.0,
                "dur": 50.0,
                "name": "sid1",
                "args": {"scope": op_s1, "step_id": "s0"},
            },
            {
                "ph": "X",
                "cat": "kernel",
                "tid": "stream 7",
                "ts": 210.0,
                "dur": 20.0,
                "name": "k_sid_56",
                "args": {"stream": 7, "scope_id": 99, "correlation": 56},
            },
        ]
    }
    (nar_dir / "rank-0.cupti-utilization.json").write_text(json.dumps(util_nar))
    with gzip.open(nar_dir / "rank-0.cupti.trace.json.gz", "wt") as gz:
        json.dump(trace_nar, gz)
    rep_nar = build_collection_stats(tmp_path / "narrow_corr")
    ops_nar = {
        o["op_name"]: o for o in rep_nar["views"]["s0"]["layers"][0]["ops_grouped"]
    }
    assert ops_nar["gemm.ext0"]["kernels"] == []
    assert [k["name"] for k in ops_nar["gemm.ext1"]["kernels"]] == ["k_ext_46"]
    assert ops_nar["gemm.sid0"]["kernels"] == []
    assert [k["name"] for k in ops_nar["gemm.sid1"]["kernels"]] == ["k_sid_56"]

    # 2. Multi-replay recurring graph_node_id + shared correlation across disjoint ops.
    scale_dir = tmp_path / "scale_attr" / "utilization"
    scale_dir.mkdir(parents=True)
    s_scopes: list[dict] = []
    s_events: list[dict] = []
    for r in range(16):
        sid = f"r{r}"
        base_t = r * 1000.0
        ll = f"layer=0 | model.layers.0 | rank=0 iter={r} call=0 | ts.profile/sc/0/layer/0/{r}/0/None"
        s_scopes.append(
            {
                "kind": "layer",
                "trace_label": ll,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": r,
                "step_id": sid,
                "gpu_duration_ns": 500_000.0,
            }
        )
        for j in range(16):
            ol = f"layer=0 | op=gemm.op{j} | rank=0 iter={r} call={j} | ts.profile/sc/0/op/0/{r}/0/{j}"
            t0 = base_t + j * 20.0
            s_scopes.append(
                {
                    "kind": "op",
                    "trace_label": ol,
                    "layer_id": 0,
                    "occurrence": 0,
                    "iter_id": r,
                    "step_id": sid,
                    "correlation": 42,
                    "graph_node_ids": [100 + j] if j == 0 else [],
                    "gpu_duration_ns": 10_000.0,
                }
            )
            s_events.append(
                {
                    "ph": "X",
                    "cat": "tokenspeed",
                    "tid": "Op",
                    "ts": t0,
                    "dur": 10.0,
                    "name": f"op{j}",
                    "args": {"scope": ol, "step_id": sid},
                }
            )
            kargs: dict = {"device": 0, "stream": 1, "correlation": 42}
            if j == 0:
                kargs["orig_graph_node_id"] = 100
            s_events.append(
                {
                    "ph": "X",
                    "cat": "kernel",
                    "tid": "stream 1",
                    "ts": t0 + 1.0,
                    "dur": 8.0,
                    "name": f"k_r{r}_j{j}",
                    "args": kargs,
                }
            )
    (scale_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "scale-attr",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": s_scopes,
            }
        )
    )
    with gzip.open(scale_dir / "rank-0.cupti.trace.json.gz", "wt") as gz:
        json.dump({"traceEvents": s_events}, gz)
    rep_sc = build_collection_stats(tmp_path / "scale_attr")
    for r in (0, 7, 15):
        r_ops = {
            o["op_name"]: o
            for o in rep_sc["views"][f"r{r}"]["layers"][0]["ops_grouped"]
        }
        assert [k["name"] for k in r_ops["gemm.op0"]["kernels"]] == [f"k_r{r}_j0"]
        assert [k["name"] for k in r_ops["gemm.op15"]["kernels"]] == [f"k_r{r}_j15"]


def test_exporter_shaped_overlapping_ops_on_different_streams(tmp_path: Path) -> None:
    """Use ONLY fields emitted by profile_cupti: no scope/step_id on GPU events
    and no stream/device/correlation/graph_node_ids on op rows or trace args."""
    util_dir = tmp_path / "overlap_streams" / "utilization"
    util_dir.mkdir(parents=True)
    l0_s0 = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/ov/0/layer/0/0/0/None"
    moe_s0 = "layer=0 | op=moe.gemm | rank=0 iter=0 call=0 | ts.profile/ov/0/op/0/0/0/0"
    a2a_s0 = "layer=0 | op=comm.all_to_all | rank=0 iter=0 call=1 | ts.profile/ov/0/op/0/0/0/1"
    l0_s1 = "layer=0 | model.layers.0 | rank=0 iter=1 call=0 | ts.profile/ov/0/layer/0/1/0/None"
    moe_s1 = "layer=0 | op=moe.gemm | rank=0 iter=1 call=0 | ts.profile/ov/0/op/0/1/0/0"
    a2a_s1 = "layer=0 | op=comm.all_to_all | rank=0 iter=1 call=1 | ts.profile/ov/0/op/0/1/0/1"
    util_payload = {
        "schema": "tokenspeed.cupti_utilization/v1",
        "run_id": "overlap-streams",
        "rank": 0,
        "hardware": {"name": "Test GPU"},
        "scopes": [
            # Step s0: 100 us MoE (stream 1) overlapped by single-kernel 20 us all-to-all (stream 2).
            {
                "kind": "layer",
                "trace_label": l0_s0,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "execution_mode": "cuda_graph_replay",
                "gpu_duration_ns": 100_000.0,
                "gpu_active_ns": 100_000.0,
            },
            {
                "kind": "op",
                "trace_label": moe_s0,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "execution_mode": "cuda_graph_replay",
                "module_path": "moe.experts",
                "gpu_duration_ns": 100_000.0,
                "gpu_active_ns": 70_000.0,
            },
            {
                "kind": "op",
                "trace_label": a2a_s0,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 0,
                "step_id": "s0",
                "execution_mode": "cuda_graph_replay",
                "module_path": "moe.comm",
                "gpu_duration_ns": 20_000.0,
                "gpu_active_ns": 20_000.0,
            },
            # Step s1: 100 us MoE (stream 1) overlapped by two-kernel 20 us all-to-all (stream 2).
            {
                "kind": "layer",
                "trace_label": l0_s1,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "execution_mode": "cuda_graph_replay",
                "gpu_duration_ns": 100_000.0,
                "gpu_active_ns": 100_000.0,
            },
            {
                "kind": "op",
                "trace_label": moe_s1,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "execution_mode": "cuda_graph_replay",
                "module_path": "moe.experts",
                "gpu_duration_ns": 100_000.0,
                "gpu_active_ns": 70_000.0,
            },
            {
                "kind": "op",
                "trace_label": a2a_s1,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": 1,
                "step_id": "s1",
                "execution_mode": "cuda_graph_replay",
                "module_path": "moe.comm",
                "gpu_duration_ns": 20_000.0,
                "gpu_active_ns": 16_000.0,
            },
        ],
    }

    def _gpu_ev(ts: float, dur: float, name: str, stream: int, gnid: int) -> dict:
        return {
            "ph": "X",
            "cat": "kernel",
            "pid": "Rank 0 GPU 0",
            "tid": f"stream {stream}",
            "ts": ts,
            "dur": dur,
            "name": name,
            "args": {
                "device": 0,
                "stream": stream,
                "correlation": 100,
                "graph_id": 1,
                "graph_node_id": gnid,
                "orig_graph_node_id": gnid,
            },
        }

    trace_payload = {
        "traceEvents": [
            # Step s0 spans (strictly exporter-shaped args)
            {
                "ph": "X",
                "cat": "tokenspeed",
                "pid": "Rank 0 TokenSpeed",
                "tid": "Op",
                "ts": 0.0,
                "dur": 100.0,
                "name": "moe.gemm",
                "args": {
                    "scope": moe_s0,
                    "step_id": "s0",
                    "execution_mode": "cuda_graph_replay",
                },
            },
            {
                "ph": "X",
                "cat": "tokenspeed",
                "pid": "Rank 0 TokenSpeed",
                "tid": "Op",
                "ts": 40.0,
                "dur": 20.0,
                "name": "comm.all_to_all",
                "args": {
                    "scope": a2a_s0,
                    "step_id": "s0",
                    "execution_mode": "cuda_graph_replay",
                },
            },
            _gpu_ev(0.0, 30.0, "moe_k1", stream=1, gnid=1),
            _gpu_ev(45.0, 10.0, "moe_k2_mid", stream=1, gnid=2),
            _gpu_ev(70.0, 30.0, "moe_k3", stream=1, gnid=3),
            _gpu_ev(40.0, 20.0, "a2a_k", stream=2, gnid=4),
            # Step s1 spans (two-kernel all-to-all)
            {
                "ph": "X",
                "cat": "tokenspeed",
                "pid": "Rank 0 TokenSpeed",
                "tid": "Op",
                "ts": 200.0,
                "dur": 100.0,
                "name": "moe.gemm",
                "args": {
                    "scope": moe_s1,
                    "step_id": "s1",
                    "execution_mode": "cuda_graph_replay",
                },
            },
            {
                "ph": "X",
                "cat": "tokenspeed",
                "pid": "Rank 0 TokenSpeed",
                "tid": "Op",
                "ts": 240.0,
                "dur": 20.0,
                "name": "comm.all_to_all",
                "args": {
                    "scope": a2a_s1,
                    "step_id": "s1",
                    "execution_mode": "cuda_graph_replay",
                },
            },
            _gpu_ev(200.0, 30.0, "moe_s1_k1", stream=1, gnid=1),
            _gpu_ev(245.0, 10.0, "moe_s1_k2_mid", stream=1, gnid=2),
            _gpu_ev(270.0, 30.0, "moe_s1_k3", stream=1, gnid=3),
            _gpu_ev(240.0, 8.0, "a2a_s1_k1", stream=2, gnid=4),
            _gpu_ev(252.0, 8.0, "a2a_s1_k2", stream=2, gnid=5),
        ]
    }
    (util_dir / "rank-0.cupti-utilization.json").write_text(json.dumps(util_payload))
    with gzip.open(util_dir / "rank-0.cupti.trace.json.gz", "wt") as gz:
        json.dump(trace_payload, gz)

    rep = build_collection_stats(tmp_path / "overlap_streams")
    s0_ops = {o["op_name"]: o for o in rep["views"]["s0"]["layers"][0]["ops_grouped"]}
    assert {k["name"] for k in s0_ops["moe.gemm"]["kernels"]} == {
        "moe_k1",
        "moe_k2_mid",
        "moe_k3",
    }
    assert s0_ops["moe.gemm"]["kernel_sum_us"] == pytest.approx(70.0)
    assert [k["name"] for k in s0_ops["comm.all_to_all"]["kernels"]] == ["a2a_k"]
    assert s0_ops["comm.all_to_all"]["kernel_sum_us"] == pytest.approx(20.0)

    s1_ops = {o["op_name"]: o for o in rep["views"]["s1"]["layers"][0]["ops_grouped"]}
    assert {k["name"] for k in s1_ops["moe.gemm"]["kernels"]} == {
        "moe_s1_k1",
        "moe_s1_k2_mid",
        "moe_s1_k3",
    }
    assert {k["name"] for k in s1_ops["comm.all_to_all"]["kernels"]} == {
        "a2a_s1_k1",
        "a2a_s1_k2",
    }
    assert s1_ops["comm.all_to_all"]["kernel_sum_us"] == pytest.approx(16.0)


def test_report_cache_logs_load_traceback_and_propagates_internal_bugs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    bad_dir = tmp_path / "run_bad" / "utilization"
    bad_dir.mkdir(parents=True)
    (bad_dir / "rank-0.cupti-utilization.json").write_text(
        "{not valid json", encoding="utf-8"
    )
    cache = _ReportCache(tmp_path)

    with caplog.at_level(logging.WARNING, logger=collection_stats.logger.name):
        with pytest.raises(ReportLoadError):
            cache.get_report("run_bad")
    warn_recs = [
        rec
        for rec in caplog.records
        if rec.name == collection_stats.logger.name and rec.exc_info is not None
    ]
    assert len(warn_recs) == 1

    # Internal aggregator bugs (e.g. TypeError) must propagate instead of returning HTTP 422.
    good_dir = _write_synthetic_run(tmp_path / "run_bug", include_trace=False)
    assert good_dir.is_dir()
    with mock.patch.object(
        collection_stats,
        "build_collection_stats",
        side_effect=TypeError("simulated aggregator bug"),
    ):
        with pytest.raises(TypeError, match="simulated aggregator bug"):
            cache.get_report("run_bug")

    # Malformed trace entries (null event object, null timestamp) must raise ValueError
    # at the input boundary and convert to ReportLoadError (not uncaught AttributeError/TypeError).
    for case_name, bad_trace in (
        ("null_event", {"traceEvents": [None]}),
        ("null_ts", {"traceEvents": [{"cat": "kernel", "name": "k", "ts": None}]}),
    ):
        run_d = _write_synthetic_run(tmp_path / f"run_{case_name}", include_trace=False)
        with gzip.open(
            run_d / "utilization" / "rank-0.cupti.trace.json.gz", "wt"
        ) as gz:
            json.dump(bad_trace, gz)
        with pytest.raises(ValueError):
            build_collection_stats(run_d)
        with pytest.raises(ReportLoadError):
            cache.get_report(f"run_{case_name}")


def test_same_stream_overlap_explicit_stream_priority_and_iter_only_stepped_events(
    tmp_path: Path,
) -> None:
    # 1. Same-stream overlap & same-stream PDL overlap (ops with no inferred stream stay neutral).
    ss_dir = tmp_path / "same_stream_overlap" / "utilization"
    ss_dir.mkdir(parents=True)
    l0 = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/ss/0/layer/0/0/0/None"
    op_a = "layer=0 | op=moe.outer | rank=0 iter=0 call=0 | ts.profile/ss/0/op/0/0/0/0"
    op_b = "layer=0 | op=gemm.inner | rank=0 iter=0 call=1 | ts.profile/ss/0/op/0/0/0/1"
    pdl_a = (
        "layer=0 | op=gemm.pdl_a | rank=0 iter=0 call=2 | ts.profile/ss/0/op/0/0/0/2"
    )
    pdl_b = (
        "layer=0 | op=gemm.pdl_b | rank=0 iter=0 call=3 | ts.profile/ss/0/op/0/0/0/3"
    )
    pdl_c = (
        "layer=0 | op=gemm.pdl_c | rank=0 iter=0 call=4 | ts.profile/ss/0/op/0/0/0/4"
    )
    (ss_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "same-stream-overlap",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": [
                    {
                        "kind": "layer",
                        "trace_label": l0,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 300_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": op_a,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 100_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": op_b,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 20_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": pdl_a,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 50_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": pdl_b,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 40_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": pdl_c,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 50_000.0,
                    },
                ],
            }
        )
    )
    with gzip.open(ss_dir / "rank-0.cupti.trace.json.gz", "wt") as gz:
        json.dump(
            {
                "traceEvents": [
                    # Outer op A [0, 100] with stream 1 + stream 2 kernels; inner op B [40, 60] on stream 1.
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": 0.0,
                        "dur": 100.0,
                        "name": "outer",
                        "args": {"scope": op_a, "step_id": "s0"},
                    },
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": 40.0,
                        "dur": 20.0,
                        "name": "inner",
                        "args": {"scope": op_b, "step_id": "s0"},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 0.0,
                        "dur": 20.0,
                        "name": "outer_s1",
                        "args": {"device": 0, "stream": 1},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 2",
                        "ts": 0.0,
                        "dur": 100.0,
                        "name": "outer_s2",
                        "args": {"device": 0, "stream": 2},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 40.0,
                        "dur": 8.0,
                        "name": "inner_k1",
                        "args": {"device": 0, "stream": 1},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 52.0,
                        "dur": 8.0,
                        "name": "inner_k2",
                        "args": {"device": 0, "stream": 1},
                    },
                    # Same-stream PDL overlap: pdl_a [200, 250], pdl_b [240, 280], pdl_c [270, 320].
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": 200.0,
                        "dur": 50.0,
                        "name": "pdl_a",
                        "args": {"scope": pdl_a, "step_id": "s0"},
                    },
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": 240.0,
                        "dur": 40.0,
                        "name": "pdl_b",
                        "args": {"scope": pdl_b, "step_id": "s0"},
                    },
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": 270.0,
                        "dur": 50.0,
                        "name": "pdl_c",
                        "args": {"scope": pdl_c, "step_id": "s0"},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 200.0,
                        "dur": 35.0,
                        "name": "pdl_a_k",
                        "args": {"device": 0, "stream": 1},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 240.0,
                        "dur": 20.0,
                        "name": "pdl_b_k1",
                        "args": {"device": 0, "stream": 1},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 260.0,
                        "dur": 20.0,
                        "name": "pdl_b_k2",
                        "args": {"device": 0, "stream": 1},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 285.0,
                        "dur": 35.0,
                        "name": "pdl_c_k",
                        "args": {"device": 0, "stream": 1},
                    },
                ]
            },
            gz,
        )
    rep_ss = build_collection_stats(tmp_path / "same_stream_overlap")
    ss_ops = {
        o["op_name"]: o for o in rep_ss["views"]["s0"]["layers"][0]["ops_grouped"]
    }
    assert {k["name"] for k in ss_ops["moe.outer"]["kernels"]} == {
        "outer_s1",
        "outer_s2",
    }
    assert {k["name"] for k in ss_ops["gemm.inner"]["kernels"]} == {
        "inner_k1",
        "inner_k2",
    }
    assert {k["name"] for k in ss_ops["gemm.pdl_b"]["kernels"]} == {
        "pdl_b_k1",
        "pdl_b_k2",
    }

    # 2. Explicit stream match beats timing-only boundary shortcut.
    es_dir = tmp_path / "explicit_stream_boundary" / "utilization"
    es_dir.mkdir(parents=True)
    es_l0 = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/es/0/layer/0/0/0/None"
    es_a = "layer=0 | op=moe.s1 | rank=0 iter=0 call=0 | ts.profile/es/0/op/0/0/0/0"
    es_b = "layer=0 | op=comm.s2 | rank=0 iter=0 call=1 | ts.profile/es/0/op/0/0/0/1"
    (es_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "explicit-stream-boundary",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": [
                    {
                        "kind": "layer",
                        "trace_label": es_l0,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 100_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": es_a,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 100_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": es_b,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 20_000.0,
                    },
                ],
            }
        )
    )
    with gzip.open(es_dir / "rank-0.cupti.trace.json.gz", "wt") as gz:
        json.dump(
            {
                "traceEvents": [
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": 0.0,
                        "dur": 100.0,
                        "name": "moe.s1",
                        "args": {
                            "scope": es_a,
                            "step_id": "s0",
                            "stream": 1,
                            "device": 0,
                        },
                    },
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": 40.0,
                        "dur": 20.0,
                        "name": "comm.s2",
                        "args": {"scope": es_b, "step_id": "s0"},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 2",
                        "ts": 40.0,
                        "dur": 20.0,
                        "name": "s2_k",
                        "args": {"device": 0, "stream": 2},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 40.05,
                        "dur": 19.9,
                        "name": "s1_k_near_boundary",
                        "args": {"device": 0, "stream": 1},
                    },
                ]
            },
            gz,
        )
    rep_es = build_collection_stats(tmp_path / "explicit_stream_boundary")
    es_ops = {
        o["op_name"]: o for o in rep_es["views"]["s0"]["layers"][0]["ops_grouped"]
    }
    assert [k["name"] for k in es_ops["moe.s1"]["kernels"]] == ["s1_k_near_boundary"]
    assert [k["name"] for k in es_ops["comm.s2"]["kernels"]] == ["s2_k"]
    assert es_ops["comm.s2"]["kernel_sum_us"] == pytest.approx(20.0)

    # 3. iter_id-only summary without step_id or trace spans recovers uniquely owned stepped GPU events
    #    while refusing ambiguous repeated scopes across iterations.
    it_dir = tmp_path / "iter_only_stepped" / "utilization"
    it_dir.mkdir(parents=True)
    it_l0 = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/it/0/layer/0/0/0/None"
    it_uniq = (
        "layer=0 | op=gemm.unique | rank=0 iter=0 call=0 | ts.profile/it/0/op/0/0/0/0"
    )
    it_rep = (
        "layer=0 | op=gemm.repeated | rank=0 iter=0 call=1 | ts.profile/it/0/op/0/0/0/1"
    )
    (it_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "iter-only",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": [
                    {
                        "kind": "layer",
                        "trace_label": it_l0,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "gpu_duration_ns": 100_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": it_uniq,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "gpu_duration_ns": 50_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": it_rep,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "gpu_duration_ns": 50_000.0,
                    },
                    {
                        "kind": "layer",
                        "trace_label": it_l0,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 1,
                        "gpu_duration_ns": 100_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": it_rep,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 1,
                        "gpu_duration_ns": 50_000.0,
                    },
                ],
            }
        )
    )
    with gzip.open(it_dir / "rank-0.cupti.trace.json.gz", "wt") as gz:
        json.dump(
            {
                "traceEvents": [
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 10.0,
                        "dur": 20.0,
                        "name": "k_unique_stepped",
                        "args": {"stream": 1, "scope": it_uniq, "step_id": "s0"},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 50.0,
                        "dur": 20.0,
                        "name": "k_repeated_stepped",
                        "args": {"stream": 1, "scope": it_rep, "step_id": "s1"},
                    },
                ]
            },
            gz,
        )
    rep_it = build_collection_stats(tmp_path / "iter_only_stepped")
    iter0_ops = {
        o["op_name"]: o for o in rep_it["views"]["iter-0"]["layers"][0]["ops_grouped"]
    }
    assert [k["name"] for k in iter0_ops["gemm.unique"]["kernels"]] == [
        "k_unique_stepped"
    ]
    assert iter0_ops["gemm.repeated"]["kernels"] == []


def test_containment_priority_partial_kernels_null_e2e_and_id_validation(
    tmp_path: Path,
) -> None:
    # 1. Full containment beats inferred/explicit stream priority:
    #    (a) Outer op A [0, 100] has stream-1 edge kernels [0, 4] and [96, 100] plus an
    #        interior stream-2 kernel [5, 95] touching neither edge, while inner op B [40, 60]
    #        has stream-1 kernels [40, 48] and [52, 60]. A must keep [5, 95].
    #    (b) Overlapping ops [200, 300] (explicit stream=1) and [285, 315] (undeclared)
    #        with matching stream-1 kernels [200, 300] and [285, 315] (plus a second pair
    #        where the trailing kernel [485, 510] does not touch the end boundary):
    #        each op must keep only the kernels contained in its own span.
    ct_dir = tmp_path / "containment_cases" / "utilization"
    ct_dir.mkdir(parents=True)
    ct_l0 = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/ct/0/layer/0/0/0/None"
    ct_a = (
        "layer=0 | op=moe.outer_int | rank=0 iter=0 call=0 | ts.profile/ct/0/op/0/0/0/0"
    )
    ct_b = "layer=0 | op=gemm.inner_int | rank=0 iter=0 call=1 | ts.profile/ct/0/op/0/0/0/1"
    ct_ov0 = (
        "layer=0 | op=gemm.ov_decl | rank=0 iter=0 call=2 | ts.profile/ct/0/op/0/0/0/2"
    )
    ct_ov1 = (
        "layer=0 | op=gemm.ov_undec | rank=0 iter=0 call=3 | ts.profile/ct/0/op/0/0/0/3"
    )
    ct_ov2 = (
        "layer=0 | op=gemm.ov_decl2 | rank=0 iter=0 call=4 | ts.profile/ct/0/op/0/0/0/4"
    )
    ct_ov3 = "layer=0 | op=gemm.ov_undec2 | rank=0 iter=0 call=5 | ts.profile/ct/0/op/0/0/0/5"
    (ct_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "containment-cases",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": [
                    {
                        "kind": "layer",
                        "trace_label": ct_l0,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 600_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": ct_a,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 100_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": ct_b,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 20_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": ct_ov0,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 100_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": ct_ov1,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 30_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": ct_ov2,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 100_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": ct_ov3,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 30_000.0,
                    },
                ],
            }
        )
    )
    with gzip.open(ct_dir / "rank-0.cupti.trace.json.gz", "wt") as gz:
        json.dump(
            {
                "traceEvents": [
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": 0.0,
                        "dur": 100.0,
                        "name": "outer_int",
                        "args": {"scope": ct_a, "step_id": "s0"},
                    },
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": 40.0,
                        "dur": 20.0,
                        "name": "inner_int",
                        "args": {"scope": ct_b, "step_id": "s0"},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 0.0,
                        "dur": 4.0,
                        "name": "outer_s1_head",
                        "args": {"device": 0, "stream": 1},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 96.0,
                        "dur": 4.0,
                        "name": "outer_s1_tail",
                        "args": {"device": 0, "stream": 1},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 2",
                        "ts": 5.0,
                        "dur": 90.0,
                        "name": "outer_s2_interior",
                        "args": {"device": 0, "stream": 2},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 40.0,
                        "dur": 8.0,
                        "name": "inner_s1_k1",
                        "args": {"device": 0, "stream": 1},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 52.0,
                        "dur": 8.0,
                        "name": "inner_s1_k2",
                        "args": {"device": 0, "stream": 1},
                    },
                    # Overlapping ops [200, 300] (explicit stream=1) and [285, 315] (undeclared)
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": 200.0,
                        "dur": 100.0,
                        "name": "ov_decl",
                        "args": {"scope": ct_ov0, "step_id": "s0", "stream": 1},
                    },
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": 285.0,
                        "dur": 30.0,
                        "name": "ov_undec",
                        "args": {"scope": ct_ov1, "step_id": "s0"},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 200.0,
                        "dur": 100.0,
                        "name": "ov_decl_k",
                        "args": {"device": 0, "stream": 1},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 285.0,
                        "dur": 30.0,
                        "name": "ov_undec_k",
                        "args": {"device": 0, "stream": 1},
                    },
                    # Second overlapping pair where trailing kernel [485, 510] is not exact-both-edges
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": 400.0,
                        "dur": 100.0,
                        "name": "ov_decl2",
                        "args": {"scope": ct_ov2, "step_id": "s0", "stream": 1},
                    },
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": 485.0,
                        "dur": 30.0,
                        "name": "ov_undec2",
                        "args": {"scope": ct_ov3, "step_id": "s0"},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 400.0,
                        "dur": 80.0,
                        "name": "ov_decl2_k",
                        "args": {"device": 0, "stream": 1},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 485.0,
                        "dur": 25.0,
                        "name": "ov_undec2_k",
                        "args": {"device": 0, "stream": 1},
                    },
                ]
            },
            gz,
        )
    rep_ct = build_collection_stats(tmp_path / "containment_cases")
    ct_ops = {
        o["op_name"]: o for o in rep_ct["views"]["s0"]["layers"][0]["ops_grouped"]
    }
    assert {k["name"] for k in ct_ops["moe.outer_int"]["kernels"]} == {
        "outer_s1_head",
        "outer_s1_tail",
        "outer_s2_interior",
    }
    assert ct_ops["moe.outer_int"]["kernel_sum_us"] == pytest.approx(98.0)
    assert {k["name"] for k in ct_ops["gemm.inner_int"]["kernels"]} == {
        "inner_s1_k1",
        "inner_s1_k2",
    }
    assert ct_ops["gemm.inner_int"]["kernel_sum_us"] == pytest.approx(16.0)
    assert [k["name"] for k in ct_ops["gemm.ov_decl"]["kernels"]] == ["ov_decl_k"]
    assert [k["name"] for k in ct_ops["gemm.ov_undec"]["kernels"]] == ["ov_undec_k"]
    assert [k["name"] for k in ct_ops["gemm.ov_decl2"]["kernels"]] == ["ov_decl2_k"]
    assert [k["name"] for k in ct_ops["gemm.ov_undec2"]["kernels"]] == ["ov_undec2_k"]

    # 2. Partial rows must collect kernels only from timed calls (at layer, layer-type, and
    #    global levels), and untimed layer + no model timing must produce None E2E shares and
    #    omit percentage-based compositions rather than dividing by a 1 ns sentinel.
    pt_dir = tmp_path / "partial_kernels_and_null_e2e" / "utilization"
    pt_dir.mkdir(parents=True)
    pt_l0 = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/pt/0/layer/0/0/0/None"
    pt_c0 = "layer=0 | op=gemm.part | rank=0 iter=0 call=0 | ts.profile/pt/0/op/0/0/0/0"
    pt_c1 = "layer=0 | op=gemm.part | rank=0 iter=0 call=1 | ts.profile/pt/0/op/0/0/0/1"
    pt_norm = "layer=0 | op=layernorm.rmsnorm | rank=0 iter=0 call=2 | ts.profile/pt/0/op/0/0/0/2"
    pt_low_ai = (
        "layer=0 | op=gemm.low_ai | rank=0 iter=0 call=3 | ts.profile/pt/0/op/0/0/0/3"
    )
    (pt_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "partial-kernels-null-e2e",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": [
                    {
                        "kind": "layer",
                        "trace_label": pt_l0,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 0.0,
                        "unavailable_reason": "cupti_dropped",
                    },
                    {
                        "kind": "op",
                        "trace_label": pt_c0,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "module_path": "mlp.up_proj",
                        "gpu_duration_ns": 100_000.0,
                        "useful_flops": 2.0e10,
                        "estimated_hbm_bytes": 1.0e8,
                    },
                    {
                        "kind": "op",
                        "trace_label": pt_c1,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "module_path": "mlp.up_proj",
                        "gpu_duration_ns": 0.0,
                        "unavailable_reason": "cupti_dropped",
                    },
                    {
                        "kind": "op",
                        "trace_label": pt_norm,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "module_path": "input_layernorm",
                        "gpu_duration_ns": 20_000.0,
                        "useful_flops": 5.0e8,
                        "estimated_hbm_bytes": 1.0e8,
                    },
                    {
                        "kind": "op",
                        "trace_label": pt_low_ai,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "module_path": "mlp.down_proj",
                        "gpu_duration_ns": 10_000.0,
                        "useful_flops": 1.0e7,
                        "estimated_hbm_bytes": 1.0e7,
                    },
                ],
            }
        )
    )
    with gzip.open(pt_dir / "rank-0.cupti.trace.json.gz", "wt") as gz:
        json.dump(
            {
                "traceEvents": [
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 10.0,
                        "dur": 100.0,
                        "name": "k_timed_call",
                        "args": {"stream": 1, "scope": pt_c0, "step_id": "s0"},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 120.0,
                        "dur": 80.0,
                        "name": "k_untimed_call",
                        "args": {"stream": 1, "scope": pt_c1, "step_id": "s0"},
                    },
                ]
            },
            gz,
        )
    rep_pt = build_collection_stats(tmp_path / "partial_kernels_and_null_e2e")
    v_pt = rep_pt["views"]["all"]
    pt_layer = v_pt["layers"][0]
    pt_lt = v_pt["layer_types"][0]
    pt_lg = next(o for o in pt_layer["ops_grouped"] if o["op_name"] == "gemm.part")
    pt_ltop = next(o for o in pt_lt["ops_grouped"] if o["op_name"] == "gemm.part")
    pt_gl_by_name = {o["op_name"]: o for o in v_pt["global_ops"]}
    pt_gl = pt_gl_by_name["gemm.part"]

    assert pt_lg["dur_us"] == pytest.approx(100.0)
    assert pt_lg["timing_coverage_partial"] is True
    assert [(k["name"], k["pct_of_op"]) for k in pt_lg["kernels"]] == [
        ("k_timed_call", 100.0)
    ]
    assert [(k["name"], k["pct_of_op"]) for k in pt_ltop["kernels"]] == [
        ("k_timed_call", 100.0)
    ]
    assert [(k["name"], k["pct_of_op"]) for k in pt_gl["kernels"]] == [
        ("k_timed_call", 100.0)
    ]
    # Untimed call slot in ordered view still preserves its kernel with None % of op.
    pt_ordered_part = [
        o for o in pt_layer["ops_ordered"] if o["op_name"] == "gemm.part"
    ]
    assert [(k["name"], k["pct_of_op"]) for k in pt_ordered_part[1]["kernels"]] == [
        ("k_untimed_call", None)
    ]

    # Without any measured model/layer E2E denominator, all E2E shares are None,
    # percentage-based compositions are omitted, and roofline core eligibility keeps
    # high-AI non-norm ops while flagging that the E2E cutoff could not be evaluated.
    assert pt_layer["e2e_ratio_pct"] is None
    assert pt_lg["e2e_ratio_pct"] is None
    assert pt_lt["single_e2e_ratio_pct"] is None
    assert pt_lt["total_e2e_ratio_pct"] is None
    assert pt_ltop["e2e_ratio_pct"] is None
    assert pt_ltop["group_e2e_ratio_pct"] is None
    assert pt_gl["e2e_ratio_pct"] is None
    assert pt_gl["cum_e2e_pct"] is None
    assert pt_gl["is_roofline_core"] is True
    assert pt_gl_by_name["layernorm.rmsnorm"]["is_roofline_core"] is False
    assert pt_gl_by_name["gemm.low_ai"]["is_roofline_core"] is False
    assert v_pt["roofline_e2e_cutoff_unavailable"] is True
    assert v_pt["module_composition"] == []
    assert v_pt["composition"] == []

    # 3. Spanless iter_id-only summary with repeated scope label & untagged GPU events
    #    must leave ambiguous events unattributed (not 200% on iter 0) and scale cleanly.
    untag_dir = tmp_path / "spanless_untagged_repeated" / "utilization"
    untag_dir.mkdir(parents=True)
    ut_scopes: list[dict] = []
    ut_events: list[dict] = []
    rep_lbl = (
        "layer=0 | op=gemm.rep_untag | rank=0 iter=0 call=0 | ts.profile/ru/0/op/0"
    )
    for i in range(16):
        ut_scopes.append(
            {
                "kind": "layer",
                "trace_label": f"layer=0 | model.layers.0 | rank=0 iter={i} call=0 | ts.profile/ru/0/l/{i}",
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": i,
                "gpu_duration_ns": 100_000.0,
            }
        )
        ut_scopes.append(
            {
                "kind": "op",
                "trace_label": rep_lbl,
                "layer_id": 0,
                "occurrence": 0,
                "iter_id": i,
                "gpu_duration_ns": 100_000.0,
            }
        )
        ut_events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "tid": "stream 1",
                "ts": i * 200.0,
                "dur": 100.0,
                "name": f"k_untag_{i}",
                "args": {"stream": 1, "scope": rep_lbl},
            }
        )
    (untag_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "spanless-untagged-repeated",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": ut_scopes,
            }
        )
    )
    with gzip.open(untag_dir / "rank-0.cupti.trace.json.gz", "wt") as gz:
        json.dump({"traceEvents": ut_events}, gz)
    rep_ut_rep = build_collection_stats(tmp_path / "spanless_untagged_repeated")
    for i in range(16):
        assert (
            rep_ut_rep["views"][f"iter-{i}"]["layers"][0]["ops_grouped"][0]["kernels"]
            == []
        )

    # 4. Unhashable ownership IDs (e.g. list-valued correlation on a tagged kernel) must raise
    #    ValueError -> ReportLoadError instead of an uncaught TypeError, keeping '/' usable.
    bad_root = tmp_path / "bad_id_root"
    good_run = _write_synthetic_run(bad_root / "run_good", include_trace=False)
    bad_run = _write_synthetic_run(bad_root / "run_bad_corr", include_trace=False)
    # Make bad_run newer so it is selected as the default page run.
    bad_util = bad_run / "utilization" / "rank-0.cupti-utilization.json"
    good_util = good_run / "utilization" / "rank-0.cupti-utilization.json"
    bad_mtime = good_util.stat().st_mtime + 10.0
    os.utime(bad_util, (bad_mtime, bad_mtime))
    with gzip.open(bad_run / "utilization" / "rank-0.cupti.trace.json.gz", "wt") as gz:
        json.dump(
            {
                "traceEvents": [
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 10.0,
                        "dur": 20.0,
                        "name": "k_bad_corr",
                        "args": {
                            "stream": 1,
                            "step_id": "step-0",
                            "scope": "layer=0 | op=moe.experts | rank=0 iter=0 call=0 | ts.profile/x",
                            "correlation": [1, 2],
                        },
                    }
                ]
            },
            gz,
        )
    with pytest.raises(ValueError, match="Invalid ownership ID"):
        build_collection_stats(bad_run)
    cache = _ReportCache(bad_root)
    with pytest.raises(ReportLoadError):
        cache.get_report("run_bad_corr")

    # Also verify unhashable ownership IDs in the summary JSON raise ValueError.
    bad_scope_run = tmp_path / "bad_scope_id" / "utilization"
    bad_scope_run.mkdir(parents=True)
    (bad_scope_run / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "bad-scope-id",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": [
                    {
                        "kind": "op",
                        "trace_label": "layer=0 | op=gemm.mm | rank=0 iter=0 call=0 | ts.profile/bad",
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "correlation": {"nested": 1},
                        "gpu_duration_ns": 10_000.0,
                    }
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="Invalid ownership ID"):
        build_collection_stats(tmp_path / "bad_scope_id")

    srv = make_http_server(bad_root, host="127.0.0.1", port=0)
    srv_port = srv.server_address[1]
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{srv_port}/", timeout=5) as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
        assert "run_good" in body
        assert "Invalid ownership ID" in body
    finally:
        srv.shutdown()
        srv.server_close()

    # 5. Same-step shared scope_id narrowed by correlation without trace spans (single-step
    #    ownership count is per distinct step, not per op) + untimed neighbor kernel extending
    #    past an active op's span must stay unattributed in both Pass 2a and Pass 2c.
    ss_corr_dir = tmp_path / "spanless_same_step_scope_id" / "utilization"
    ss_corr_dir.mkdir(parents=True)
    ss_l0 = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/ssc/0/l0"
    ss_op0 = "layer=0 | op=gemm.c0 | rank=0 iter=0 call=0 | ts.profile/ssc/0/op0"
    ss_op1 = "layer=0 | op=gemm.c1 | rank=0 iter=0 call=1 | ts.profile/ssc/0/op1"
    ss_amb0 = "layer=0 | op=gemm.a0 | rank=0 iter=0 call=2 | ts.profile/ssc/0/op2"
    ss_amb1 = "layer=0 | op=gemm.a1 | rank=0 iter=0 call=3 | ts.profile/ssc/0/op3"
    (ss_corr_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "spanless-same-step-scope-id",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": [
                    {
                        "kind": "layer",
                        "trace_label": ss_l0,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 200_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": ss_op0,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "scope_id": 7,
                        "correlation": 1,
                        "gpu_duration_ns": 50_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": ss_op1,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "scope_id": 7,
                        "correlation": 2,
                        "gpu_duration_ns": 50_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": ss_amb0,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "scope_id": 8,
                        "gpu_duration_ns": 50_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": ss_amb1,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "scope_id": 8,
                        "gpu_duration_ns": 50_000.0,
                    },
                ],
            }
        )
    )
    with gzip.open(ss_corr_dir / "rank-0.cupti.trace.json.gz", "wt") as gz:
        json.dump(
            {
                "traceEvents": [
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 10.0,
                        "dur": 50.0,
                        "name": "k_sid7_c1",
                        "args": {"stream": 1, "scope_id": 7, "correlation": 1},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 70.0,
                        "dur": 50.0,
                        "name": "k_sid7_c2",
                        "args": {"stream": 1, "scope_id": 7, "correlation": 2},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 130.0,
                        "dur": 50.0,
                        "name": "k_sid8_ambig",
                        "args": {"stream": 1, "scope_id": 8},
                    },
                ]
            },
            gz,
        )
    rep_ssc = build_collection_stats(tmp_path / "spanless_same_step_scope_id")
    ssc_ops = {
        o["op_name"]: o for o in rep_ssc["views"]["s0"]["layers"][0]["ops_grouped"]
    }
    assert [k["name"] for k in ssc_ops["gemm.c0"]["kernels"]] == ["k_sid7_c1"]
    assert [k["name"] for k in ssc_ops["gemm.c1"]["kernels"]] == ["k_sid7_c2"]
    assert ssc_ops["gemm.a0"]["kernels"] == []
    assert ssc_ops["gemm.a1"]["kernels"] == []

    # Non-containing spillover kernels from untimed ops must be skipped in Pass 2a & Pass 2c.
    sp_dir = tmp_path / "spillover_untimed_kernel" / "utilization"
    sp_dir.mkdir(parents=True)
    sp_l0 = "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/sp/0/l0"
    sp_a = "layer=0 | op=gemm.solo | rank=0 iter=0 call=0 | ts.profile/sp/0/op0"
    sp_ov1 = "layer=0 | op=gemm.ov1 | rank=0 iter=0 call=1 | ts.profile/sp/0/op1"
    sp_ov2 = "layer=0 | op=gemm.ov2 | rank=0 iter=0 call=2 | ts.profile/sp/0/op2"
    (sp_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "spillover-untimed-kernel",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": [
                    {
                        "kind": "layer",
                        "trace_label": sp_l0,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 300_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": sp_a,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 100_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": sp_ov1,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 80_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": sp_ov2,
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 80_000.0,
                    },
                ],
            }
        )
    )
    with gzip.open(sp_dir / "rank-0.cupti.trace.json.gz", "wt") as gz:
        json.dump(
            {
                "traceEvents": [
                    # Pass 2a case: solo op A [0, 100] + untimed neighbor kernel [70, 125] (mid=97.5).
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": 0.0,
                        "dur": 100.0,
                        "name": "solo",
                        "args": {"scope": sp_a, "step_id": "s0"},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 0.0,
                        "dur": 100.0,
                        "name": "solo_k",
                        "args": {"device": 0, "stream": 1},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 2",
                        "ts": 70.0,
                        "dur": 55.0,
                        "name": "untimed_b_spill_k",
                        "args": {"device": 0, "stream": 2},
                    },
                    # Pass 2c case: overlapping ops [200, 280] and [220, 300] + wider untimed kernel [190, 310].
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": 200.0,
                        "dur": 80.0,
                        "name": "ov1",
                        "args": {"scope": sp_ov1, "step_id": "s0"},
                    },
                    {
                        "ph": "X",
                        "cat": "tokenspeed",
                        "tid": "Op",
                        "ts": 220.0,
                        "dur": 80.0,
                        "name": "ov2",
                        "args": {"scope": sp_ov2, "step_id": "s0"},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 1",
                        "ts": 200.0,
                        "dur": 80.0,
                        "name": "ov1_k",
                        "args": {"device": 0, "stream": 1},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 2",
                        "ts": 220.0,
                        "dur": 80.0,
                        "name": "ov2_k",
                        "args": {"device": 0, "stream": 2},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "tid": "stream 3",
                        "ts": 190.0,
                        "dur": 120.0,
                        "name": "untimed_c_wide_k",
                        "args": {"device": 0, "stream": 3},
                    },
                ]
            },
            gz,
        )
    rep_sp = build_collection_stats(tmp_path / "spillover_untimed_kernel")
    sp_ops = {
        o["op_name"]: o for o in rep_sp["views"]["s0"]["layers"][0]["ops_grouped"]
    }
    assert [k["name"] for k in sp_ops["gemm.solo"]["kernels"]] == ["solo_k"]
    assert sp_ops["gemm.solo"]["kernel_sum_us"] == pytest.approx(100.0)
    assert [k["name"] for k in sp_ops["gemm.ov1"]["kernels"]] == ["ov1_k"]
    assert [k["name"] for k in sp_ops["gemm.ov2"]["kernels"]] == ["ov2_k"]

    # 6. When measured E2E timing exists, roofline core eligibility enforces the 0.25%
    #    E2E share cutoff and leaves roofline_e2e_cutoff_unavailable False.
    rf_dir = tmp_path / "roofline_cutoff_timed" / "utilization"
    rf_dir.mkdir(parents=True)
    (rf_dir / "rank-0.cupti-utilization.json").write_text(
        json.dumps(
            {
                "schema": "tokenspeed.cupti_utilization/v1",
                "run_id": "roofline-cutoff-timed",
                "rank": 0,
                "hardware": {"name": "Test GPU"},
                "scopes": [
                    {
                        "kind": "layer",
                        "trace_label": "layer=0 | model.layers.0 | rank=0 iter=0 call=0 | ts.profile/rf/0/l0",
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "gpu_duration_ns": 1_000_000.0,
                    },
                    {
                        "kind": "op",
                        "trace_label": "layer=0 | op=gemm.major | rank=0 iter=0 call=0 | ts.profile/rf/0/op0",
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "module_path": "mlp.up_proj",
                        "gpu_duration_ns": 500_000.0,
                        "useful_flops": 5.0e10,
                        "estimated_hbm_bytes": 1.0e8,
                    },
                    {
                        "kind": "op",
                        "trace_label": "layer=0 | op=gemm.tiny | rank=0 iter=0 call=1 | ts.profile/rf/0/op1",
                        "layer_id": 0,
                        "occurrence": 0,
                        "iter_id": 0,
                        "step_id": "s0",
                        "module_path": "mlp.down_proj",
                        "gpu_duration_ns": 1_000.0,
                        "useful_flops": 2.0e8,
                        "estimated_hbm_bytes": 1.0e6,
                    },
                ],
            }
        )
    )
    rep_rf = build_collection_stats(tmp_path / "roofline_cutoff_timed")
    v_rf = rep_rf["views"]["all"]
    rf_ops = {o["op_name"]: o for o in v_rf["global_ops"]}
    assert rf_ops["gemm.major"]["e2e_ratio_pct"] == pytest.approx(50.0)
    assert rf_ops["gemm.major"]["is_roofline_core"] is True
    assert rf_ops["gemm.tiny"]["e2e_ratio_pct"] == pytest.approx(0.1)
    assert rf_ops["gemm.tiny"]["is_roofline_core"] is False
    assert v_rf["roofline_e2e_cutoff_unavailable"] is False
