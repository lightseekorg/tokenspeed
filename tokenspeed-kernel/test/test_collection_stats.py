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

from __future__ import annotations

import atexit
import contextlib
import gzip
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from tokenspeed_kernel import collection_stats
from tokenspeed_kernel._profile_report_assets import REPORT_ASSETS
from tokenspeed_kernel.collection_stats import (
    ReportLoadError,
    ReportSemantics,
    _ReportCache,
    build_collection_stats,
    classify_op_module_generic,
    detect_run_files,
    diagnose_bottleneck,
    discover_runs,
    export_html_report,
    friendly_op_name_generic,
    list_report_semantics,
    main,
    make_http_server,
    register_report_semantics,
    render_html_report,
    unregister_report_semantics,
)

_HW_DEFAULT: dict[str, Any] = {
    "name": "Test GPU",
    "hbm_bytes_per_second": 4.0e12,
    "compute_flops_per_second": {
        "bf16_tensor": 989.0e12,
        "fp8_e4m3_tensor": 1979.0e12,
        "tf32_tensor": 494.5e12,
        "fp32_simt": 67.0e12,
    },
}


def _scope(
    kind: str,
    trace_label: str,
    *,
    layer_id: int | None = 0,
    occurrence: int = 0,
    iter_id: int = 0,
    step_id: str | None = "run:r0:s0",
    dur_ns: float | None = 100_000.0,
    active_ns: float | None = None,
    start_ns: int | None = None,
    end_ns: int | None = None,
    flops: float | None = 2.0e10,
    hbm_bytes: float | None = 1.0e8,
    mfu: float | None = 0.20,
    mbu: float | None = 0.25,
    comm_util: float | None = None,
    mfu_by_ct: dict[str, float] | None = None,
    op_count: int = 1,
    covered_op_count: int = 1,
    kernels: list[dict[str, Any]] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "kind": kind,
        "trace_label": trace_label,
        "layer_id": layer_id,
        "occurrence": occurrence,
        "iter_id": iter_id,
        "step_id": step_id,
        "execution_mode": "cuda_graph_replay",
        "gpu_duration_ns": dur_ns,
        "gpu_active_ns": active_ns if active_ns is not None else dur_ns,
        "useful_flops": flops,
        "estimated_hbm_bytes": hbm_bytes,
        "mfu_total": mfu,
        "mfu_by_compute_type": (
            mfu_by_ct
            if mfu_by_ct is not None
            else ({"bf16_tensor": mfu} if mfu else {})
        ),
        "estimated_mbu": mbu,
        "estimated_comm_utilization": comm_util,
        "collective_count": 1 if comm_util is not None else 0,
        "bus_bytes": 0.0,
        "no_model_float_compute": flops == 0.0,
        "op_count": op_count,
        "covered_op_count": covered_op_count,
    }
    if start_ns is not None:
        row["gpu_start_ns"] = start_ns
    if end_ns is not None:
        row["gpu_end_ns"] = end_ns
    if kernels is not None:
        row["kernels"] = kernels
    row.update(extra)
    return row


def _write_util(
    run_dir: Path,
    scopes: list[dict[str, Any]],
    *,
    prefix: str = "rank-0",
    run_id: str = "demo-decode",
    rank: int = 0,
    hardware: dict[str, Any] | None = None,
    with_trace: bool = False,
    uncovered_kernels: list[dict[str, Any]] | None = None,
) -> Path:
    util_dir = run_dir / "utilization"
    util_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema": "tokenspeed.cupti_utilization/v1",
        "run_id": run_id,
        "rank": rank,
        "hardware": _HW_DEFAULT if hardware is None else hardware,
        "replays": 1,
        "dropped_records": 0,
        "parse_errors": 0,
        "observer_overhead_ns": 12_000.0,
        "uncovered_gpu_duration_ns": sum(
            float(k.get("gpu_duration_ns") or 0.0) for k in (uncovered_kernels or [])
        ),
        "uncovered_kernels": list(uncovered_kernels or []),
        "scopes": scopes,
    }
    util_path = util_dir / f"{prefix}.cupti-utilization.json"
    util_path.write_text(json.dumps(payload), encoding="utf-8")
    if with_trace:
        with gzip.open(
            util_dir / f"{prefix}.cupti.trace.json.gz", "wt", encoding="utf-8"
        ) as fp:
            json.dump({"traceEvents": []}, fp)
    return run_dir


def _write_synthetic_run(
    run_dir: Path, *, num_steps: int = 2, with_trace: bool = True
) -> Path:
    scopes: list[dict[str, Any]] = []
    for s in range(num_steps):
        sid = f"demo:r0:s{s}"
        scale = 1.0 + 0.1 * s
        t = s * 5_000_000
        # Main model scope
        scopes.append(
            _scope(
                "layer",
                f"layer=None | DemoCausalLM.forward | rank=0 iter={s} call=0 | ts.profile/m",
                layer_id=None,
                iter_id=s,
                step_id=sid,
                dur_ns=1_000_000.0 * scale,
                active_ns=920_000.0 * scale,
                start_ns=t,
                end_ns=t + int(1_000_000 * scale),
                flops=3.0e11,
                hbm_bytes=2.0e9,
                mfu=0.32,
                mbu=0.52,
                op_count=5,
                covered_op_count=5,
                model_name="DemoCausalLM",
            )
        )
        # Layer 0 (Attn + MoE)
        scopes.append(
            _scope(
                "layer",
                f"layer=0 | model.layers.0 | rank=0 iter={s} call=0 | ts.profile/l0",
                layer_id=0,
                iter_id=s,
                step_id=sid,
                dur_ns=600_000.0 * scale,
                active_ns=560_000.0 * scale,
                start_ns=t + 10_000,
                end_ns=t + 610_000,
                flops=2.0e11,
                hbm_bytes=1.2e9,
                mfu=0.35,
                mbu=0.55,
                op_count=3,
                covered_op_count=3,
                model_name="DemoCausalLM",
                bottleneck_resource="HBM",
                roofline_efficiency=0.55,
                io_amplification=1.25,
                layer_min_mbu=0.44,
            )
        )
        scopes.extend(
            [
                _scope(
                    "op",
                    f"layer=0 | op=attention.flash_mla | rank=0 iter={s} call=0 | ts.profile/o0",
                    layer_id=0,
                    iter_id=s,
                    step_id=sid,
                    dur_ns=200_000.0 * scale,
                    start_ns=t + 10_000,
                    end_ns=t + 210_000,
                    flops=8.0e10,
                    hbm_bytes=4.0e8,
                    mfu=0.40,
                    mbu=0.50,
                    module_path="self_attn.mla",
                    module_type="MLAAttention",
                    kernels=[
                        {
                            "name": "void flash_mla_fwd<128>(float*)",
                            "cat": "kernel",
                            "stream": 7,
                            "dur_ns": 195_000 * scale,
                            "grid": [64, 1, 1],
                            "block": [256, 1, 1],
                            "regs": 96,
                            "smem": 49152,
                        }
                    ],
                ),
                _scope(
                    "op",
                    f"layer=0 | op=communication.all_to_all | rank=0 iter={s} call=1 | ts.profile/o1",
                    layer_id=0,
                    iter_id=s,
                    step_id=sid,
                    dur_ns=100_000.0 * scale,
                    start_ns=t + 215_000,
                    end_ns=t + 315_000,
                    flops=0.0,
                    hbm_bytes=None,
                    mfu=None,
                    mbu=None,
                    comm_util=0.62,
                    kernels=[
                        {
                            "name": "lamport_alltoall_dispatch",
                            "cat": "kernel",
                            "stream": 8,
                            "dur_ns": 96_000 * scale,
                            "grid": [16, 1, 1],
                            "block": [128, 1, 1],
                        }
                    ],
                ),
                _scope(
                    "op",
                    f"layer=0 | op=moe.experts | rank=0 iter={s} call=2 | ts.profile/o2",
                    layer_id=0,
                    iter_id=s,
                    step_id=sid,
                    dur_ns=300_000.0 * scale,
                    start_ns=t + 315_000,
                    end_ns=t + 615_000,
                    flops=1.2e11,
                    hbm_bytes=8.0e8,
                    mfu=0.38,
                    mbu=0.66,
                    mfu_by_ct={"fp8_e4m3_tensor": 0.38},
                    module_path="mlp.experts",
                    module_type="FusedExperts",
                    kernels=[
                        {
                            "name": "void cutlass_moe_gemm<128, 64>()",
                            "cat": "kernel",
                            "stream": 7,
                            "dur_ns": 180_000 * scale,
                            "grid": [128, 1, 1],
                            "block": [256, 1, 1],
                            "regs": 128,
                            "smem": 65536,
                        },
                        {
                            "name": "void cutlass_moe_gemm<256, 128>()",
                            "cat": "kernel",
                            "stream": 7,
                            "dur_ns": 100_000 * scale,
                            "grid": [64, 1, 1],
                            "block": [256, 1, 1],
                            "regs": 128,
                            "smem": 65536,
                        },
                        {
                            "name": "Memset (Device)",
                            "cat": "gpu_memset",
                            "stream": 7,
                            "dur_ns": 10_000 * scale,
                            "bytes": 4096,
                        },
                    ],
                ),
            ]
        )
        # Non-layer LM Head in second half of main model span
        scopes.append(
            _scope(
                "op",
                f"layer=None | op=gemm.linear | rank=0 iter={s} call=3 | ts.profile/o3",
                layer_id=None,
                iter_id=s,
                step_id=sid,
                dur_ns=150_000.0 * scale,
                start_ns=t + 800_000,
                end_ns=t + 950_000,
                flops=1.0e11,
                hbm_bytes=8.0e8,
                mfu=0.34,
                mbu=0.60,
            )
        )
        # Draft layer
        scopes.append(
            _scope(
                "layer",
                f"layer=0 | draft.layers.0 | rank=0 iter={s} call=1 | ts.profile/d0",
                layer_id=0,
                occurrence=1,
                iter_id=s,
                step_id=sid,
                dur_ns=120_000.0 * scale,
                start_ns=t + 1_100_000,
                end_ns=t + 1_220_000,
                flops=3.0e10,
                hbm_bytes=2.0e8,
                mfu=0.25,
                mbu=0.40,
                model_name="DraftModel",
            )
        )
        scopes.append(
            _scope(
                "op",
                f"layer=0 | op=gemm.linear_proj | rank=0 iter={s} call=4 | ts.profile/o4",
                layer_id=0,
                occurrence=1,
                iter_id=s,
                step_id=sid,
                dur_ns=110_000.0 * scale,
                start_ns=t + 1_105_000,
                end_ns=t + 1_215_000,
                flops=3.0e10,
                hbm_bytes=2.0e8,
                mfu=0.25,
                mbu=0.40,
            )
        )
    return _write_util(
        run_dir,
        scopes,
        with_trace=with_trace,
        uncovered_kernels=[{"name": "misc_helper_kernel", "gpu_duration_ns": 20_000.0}],
    )


@contextlib.contextmanager
def _running_server(root_dir: Path, **kwargs: Any) -> Iterator[str]:
    server = make_http_server(root_dir, host="127.0.0.1", port=0, **kwargs)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


def test_build_collection_stats_averages_steps_and_aggregates_exact_kernels(
    tmp_path: Path,
) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run_demo", num_steps=2, with_trace=True)
    rep = build_collection_stats(run_dir)
    assert rep["schema"] == "tokenspeed.collection_stats/v1"
    assert rep["phase"] == "Decode / Verify"
    assert rep["has_trace"] is True
    assert rep["trace_file"] == "rank-0.cupti.trace.json.gz"
    assert len(rep["steps"]) == 2
    assert set(rep["views"]) == {"all", "demo:r0:s0", "demo:r0:s1"}

    v_all = rep["views"]["all"]
    # Steps scaled 1.0 and 1.1 -> mean 1.05
    assert v_all["summary"]["main_e2e_ms"] == pytest.approx(1.05, rel=1e-3)
    assert v_all["summary"]["draft_e2e_ms"] == pytest.approx(0.126, rel=1e-3)
    assert v_all["summary"]["total_step_e2e_ms"] == pytest.approx(1.176, rel=1e-3)
    assert rep["uncovered_top"][0]["name"] == "misc_helper_kernel"

    l0 = next(x for x in v_all["layers"] if x["key"] == "model.layers.0")
    assert "timeline" not in l0
    assert l0["layer_type"] == "Attn + MoE"
    assert l0["bottleneck_resource"] == "HBM"
    assert l0["roofline_efficiency"] == pytest.approx(55.0)
    assert l0["io_amplification"] == pytest.approx(1.25)

    # Distinct template instantiations with identical short_name remain separate kernel rows,
    # and gpu_memset is preserved alongside compute kernels.
    moe_op = next(o for o in l0["ops_grouped"] if o["op_name"] == "moe.experts")
    assert len(moe_op["kernels"]) == 3
    k_by_full = {k["full_name"]: k for k in moe_op["kernels"]}
    assert k_by_full["void cutlass_moe_gemm<128, 64>()"]["dur_us"] == pytest.approx(
        189.0, rel=1e-3
    )
    assert k_by_full["void cutlass_moe_gemm<256, 128>()"]["dur_us"] == pytest.approx(
        105.0, rel=1e-3
    )
    assert k_by_full["Memset (Device)"]["cat"] == "gpu_memset"
    assert k_by_full["Memset (Device)"]["dur_us"] == pytest.approx(10.5, rel=1e-3)

    # Comm op before moe.experts gets (Dispatch) suffix automatically.
    comm_op = next(
        o for o in l0["ops_grouped"] if o["op_name"] == "communication.all_to_all"
    )
    assert comm_op["friendly_name"].endswith("(Dispatch)")
    assert comm_op["bottleneck"]["code"] == "comm"

    # Late non-layer gemm inside main model span is labeled LM Head.
    lm_head = next(o for o in v_all["global_ops"] if o["friendly_name"] == "LM Head")
    assert lm_head["module"] == "LM Head / Emb"


def test_export_standalone_html_no_cdn_english_only_and_xss_escaping(
    tmp_path: Path,
) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run_html")
    rep = build_collection_stats(run_dir)
    rep["run_dir_name"] = "</title><script>alert(1)</script>"
    out_html = export_html_report(run_dir, tmp_path / "report.html", report=rep)
    text = out_html.read_text(encoding="utf-8")

    assert '<html lang="en">' in text
    assert re.search(r"[\u4e00-\u9fff]", text) is None
    assert not re.search(r"<(?:script|link)[^>]*(?:src|href)=[\"']https?://", text)
    assert "cdn." not in text
    assert "TSRoofline" in text
    assert "TSTimeline" not in text
    assert "displayCumLayer" in text and "displayCumE2e" in text
    assert "</title><script>alert(1)</script>" not in text
    assert "&lt;/title&gt;&lt;script&gt;alert(1)&lt;/script&gt;" in text
    assert "<\\/script>" in text


def test_pluggable_report_semantics_and_python_m_cli_no_double_import(
    tmp_path: Path,
) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run_sem", num_steps=1)
    sem = ReportSemantics(
        name="test_custom_sem",
        classify_layer=lambda ops, mod, is_draft: (
            None if is_draft else ("CustomHybrid", "Custom Hybrid Layer", "#9333EA")
        ),
        label_layer_ops=lambda ops, ltype, is_draft: [
            o.update(friendly_name="Custom MoE", semantic_key="Custom MoE::moe.experts")
            for o in ops
            if not is_draft and o["op_name"] == "moe.experts"
        ]
        and None,
        module_meta={
            "CustomMod": {"label": "CustomMod", "color": "#111111", "bg": "#EEE"}
        },
    )
    register_report_semantics(sem)
    try:
        assert "test_custom_sem" in list_report_semantics()
        rep = build_collection_stats(run_dir)
        l0 = next(
            x for x in rep["views"]["all"]["layers"] if x["key"] == "model.layers.0"
        )
        assert l0["layer_type"] == "CustomHybrid"
        assert "CustomMod" in rep["module_meta"]
        assert any(o["friendly_name"] == "Custom MoE" for o in l0["ops_grouped"])
    finally:
        unregister_report_semantics("test_custom_sem")
    assert "test_custom_sem" not in list_report_semantics()

    # Subprocess `python -m` loads external plugin without double-importing collection_stats.
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    (plugin_dir / "cli_sem_plugin.py").write_text(
        "import tokenspeed_kernel.collection_stats\n"
        "from tokenspeed_kernel import collection_stats as cs\n"
        "from tokenspeed_kernel.collection_stats import ReportSemantics\n"
        "assert tokenspeed_kernel.collection_stats is cs\n"
        "assert tokenspeed_kernel.collection_stats.ReportSemantics is ReportSemantics\n"
        "SEM = ReportSemantics(\n"
        "    name='cli_sem',\n"
        "    classify_layer=lambda ops, mod, d: None if d else ('PlugBlock', 'Plug Block', '#7C3AED'),\n"
        ")\n",
        encoding="utf-8",
    )
    out_html, out_json = tmp_path / "sem.html", tmp_path / "sem.json"
    pkg_root = str(Path(collection_stats.__file__).resolve().parent.parent)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (pkg_root, str(plugin_dir), env.get("PYTHONPATH", "")) if p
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
            "cli_sem_plugin:SEM",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    cli_rep = json.loads(out_json.read_text(encoding="utf-8"))
    l0 = next(
        x for x in cli_rep["views"]["all"]["layers"] if x["key"] == "model.layers.0"
    )
    assert l0["layer_type"] == "PlugBlock"


def test_missing_or_invalid_inputs_fail_explicitly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_collection_stats(tmp_path / "does_not_exist")

    bad_dir = tmp_path / "bad_json" / "utilization"
    bad_dir.mkdir(parents=True)
    util_file = bad_dir / "rank-0.cupti-utilization.json"

    for payload in (
        {"not_scopes": []},
        {"scopes": ["not-a-dict"]},
        {"scopes": [{"kind": "op"}]},
        {"scopes": [{"kind": "op", "trace_label": "op=a", "step_id": True}]},
        {"scopes": [{"kind": "op", "trace_label": "op=a", "kernels": "bad"}]},
        {"scopes": [{"kind": "op", "trace_label": "op=a", "kernels": [{"dur_ns": 1}]}]},
        {
            "scopes": [
                {
                    "kind": "op",
                    "trace_label": "op=a",
                    "kernels": [{"name": "k", "dur_ns": "NaN"}],
                }
            ]
        },
        {"scopes": [], "hardware": "not-a-dict"},
    ):
        util_file.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            build_collection_stats(tmp_path / "bad_json")


def test_missing_hardware_peaks_stay_none_without_fallback(tmp_path: Path) -> None:
    run_dir = _write_util(
        tmp_path / "hw_partial",
        [
            _scope(
                "layer",
                "layer=None | Model.forward | rank=0 iter=0 call=0",
                layer_id=None,
            ),
            _scope(
                "layer", "layer=0 | model.layers.0 | rank=0 iter=0 call=0", layer_id=0
            ),
            _scope(
                "op",
                "layer=0 | op=gemm.linear_proj | rank=0 iter=0 call=0",
                layer_id=0,
                mfu=None,
                mbu=None,
                mfu_by_ct={},
            ),
        ],
        hardware={
            "name": "Custom Accelerator",
            "hbm_bytes_per_second": None,
            "compute_flops_per_second": {"bf16_tensor": 250.0e12},
        },
    )
    rep = build_collection_stats(run_dir)
    hw = rep["hardware"]
    assert hw["hbm_tbs"] is None and hw["bf16_tflops"] == pytest.approx(250.0)
    assert hw["fp8_tflops"] is None and hw["ridge_bf16"] is None
    assert (
        rep["views"]["all"]["layers"][0]["ops_grouped"][0]["bottleneck"]["code"]
        == "unknown"
    )
    assert (
        diagnose_bottleneck(0.2, None, None, 100.0, None, False, False, 1.0)["code"]
        == "unknown"
    )
    assert (
        diagnose_bottleneck(None, None, None, None, None, False, True, 1.0)["code"]
        == "unknown"
    )


def test_detect_run_files_enforces_strict_trace_pairing(tmp_path: Path) -> None:
    util_dir = tmp_path / "strict_pair" / "utilization"
    util_dir.mkdir(parents=True)
    (util_dir / "rank-0.cupti-utilization.json").write_text(
        '{"scopes": []}', encoding="utf-8"
    )
    (util_dir / "rank-1.cupti.trace.json.gz").write_bytes(b"")
    assert detect_run_files(tmp_path / "strict_pair")["trace"] is None
    (util_dir / "rank-0.cupti.trace.json.gz").write_bytes(b"")
    assert detect_run_files(tmp_path / "strict_pair")["trace"] == (
        util_dir / "rank-0.cupti.trace.json.gz"
    )


def test_nondraft_named_draft_model_and_multistep_draft_aggregation(
    tmp_path: Path,
) -> None:
    scopes = [
        _scope(
            "layer",
            "layer=None | TargetLM.forward | rank=0 iter=0 call=0",
            layer_id=None,
            occurrence=0,
            dur_ns=500_000.0,
            model_name="TargetLM",
        ),
        _scope(
            "layer",
            "layer=0 | model.layers.0 | rank=0 iter=0 call=0",
            layer_id=0,
            occurrence=0,
            dur_ns=400_000.0,
            model_name="TargetLM",
        ),
        _scope(
            "op",
            "layer=0 | op=attention.mla | rank=0 iter=0 call=0",
            layer_id=0,
            occurrence=0,
            dur_ns=400_000.0,
            model_name="TargetLM",
        ),
        # Eagle drafter invoked twice per step with explicit model_role="draft"
        _scope(
            "layer",
            "layer=None | EagleHead.forward | rank=0 iter=0 call=1",
            layer_id=None,
            occurrence=1,
            dur_ns=60_000.0,
            model_name="EagleHead",
            model_role="draft",
        ),
        _scope(
            "layer",
            "layer=0 | eagle.layers.0 | rank=0 iter=0 call=1",
            layer_id=0,
            occurrence=1,
            dur_ns=55_000.0,
            model_name="EagleHead",
            model_role="draft",
        ),
        _scope(
            "op",
            "layer=0 | op=gemm.linear | rank=0 iter=0 call=1",
            layer_id=0,
            occurrence=1,
            dur_ns=55_000.0,
            model_name="EagleHead",
        ),
        _scope(
            "layer",
            "layer=None | EagleHead.forward | rank=0 iter=0 call=2",
            layer_id=None,
            occurrence=2,
            dur_ns=70_000.0,
            model_name="EagleHead",
            model_role="draft",
        ),
        _scope(
            "layer",
            "layer=0 | eagle.layers.0 | rank=0 iter=0 call=2",
            layer_id=0,
            occurrence=2,
            dur_ns=65_000.0,
            model_name="EagleHead",
            model_role="draft",
        ),
        _scope(
            "op",
            "layer=0 | op=gemm.linear | rank=0 iter=0 call=2",
            layer_id=0,
            occurrence=2,
            dur_ns=65_000.0,
            model_name="EagleHead",
        ),
    ]
    rep = build_collection_stats(_write_util(tmp_path / "eagle_run", scopes))
    v = rep["views"]["all"]
    assert v["summary"]["main_e2e_ms"] == pytest.approx(0.5)
    assert v["summary"]["draft_e2e_ms"] == pytest.approx(0.13)
    assert v["summary"]["total_step_e2e_ms"] == pytest.approx(0.63)
    draft_keys = [layer["key"] for layer in v["layers"] if layer["is_draft"]]
    assert draft_keys == ["eagle.layers.0#1", "eagle.layers.0#2"]
    draft_lt = next(lt for lt in v["layer_types"] if lt["layer_type"] == "Draft")
    assert draft_lt["count"] == 2 and draft_lt["avg_dur_us"] == pytest.approx(60.0)


def test_generic_structural_module_path_classification_and_fallbacks() -> None:
    assert classify_op_module_generic("communication.all_reduce") == "Comm"
    assert classify_op_module_generic("embedding.lookup") == "LM Head / Emb"
    assert classify_op_module_generic("layernorm.rmsnorm") == "Norm / Quant"
    assert classify_op_module_generic("moe.experts") == "MoE"
    assert classify_op_module_generic("attention.sparse_mla") == "Indexer / Sparse"
    assert (
        classify_op_module_generic(
            "gemm.mm", module_path="self_attn.q_proj", layer_id=0
        )
        == "Attention"
    )
    assert (
        classify_op_module_generic("gemm.mm", module_path="q_proj", layer_id=0)
        == "Attention"
    )
    assert (
        classify_op_module_generic(
            "gemm.mm", module_path="mlp.gate_proj", module_type="LlamaMLP", layer_id=0
        )
        == "MLP / FFN"
    )
    assert (
        classify_op_module_generic(
            "gemm.mm",
            module_path="mlp.gate",
            module_type="DeepseekMoeBlock",
            layer_id=0,
        )
        == "MoE"
    )
    assert (
        classify_op_module_generic(
            "gemm.mm",
            module_path="ssm_mixer.in_proj",
            module_type="CustomMixer",
            layer_id=0,
        )
        == "Attention"
    )
    assert (
        classify_op_module_generic(
            "gemm.mm",
            module_path="hyena_block.filter",
            module_type="HyenaBlock",
            layer_id=0,
        )
        == "Hyena Block"
    )
    assert (
        classify_op_module_generic(
            "gemm.mm", module_path="standalone_proj", module_type="Linear", layer_id=0
        )
        == "Linear / GEMM"
    )
    assert classify_op_module_generic("gemm.mm", is_draft=True) == "Draft"
    assert (
        friendly_op_name_generic("gemm.mm", module_path="self_attn.q_proj")
        == "q_proj (mm)"
    )
    assert (
        friendly_op_name_generic("layernorm.rmsnorm", module_path="input_layernorm")
        == "input_layernorm"
    )


def test_multimodel_same_layer_occ_disambiguation_and_unresolved_isolation(
    tmp_path: Path,
) -> None:
    scopes = [
        _scope(
            "layer",
            "layer=None | MainM.forward | rank=0 iter=0 call=0",
            layer_id=None,
            dur_ns=300_000.0,
            model_name="MainM",
        ),
        # Two models sharing layer_id=0, occurrence=0, module_name="model.layers.0"
        _scope(
            "layer",
            "layer=0 | model.layers.0 | rank=0 iter=0 call=0",
            layer_id=0,
            occurrence=0,
            dur_ns=100_000.0,
            start_ns=10_000,
            end_ns=110_000,
            model_name="MainM",
        ),
        _scope(
            "layer",
            "layer=0 | model.layers.0 | rank=0 iter=0 call=1",
            layer_id=0,
            occurrence=0,
            dur_ns=50_000.0,
            start_ns=200_000,
            end_ns=250_000,
            model_name="AuxM",
        ),
        # Op 0 disambiguated by model_name
        _scope(
            "op",
            "layer=0 | op=gemm.mm | rank=0 iter=0 call=0",
            layer_id=0,
            occurrence=0,
            dur_ns=80_000.0,
            model_name="MainM",
            module_path="self_attn.q_proj",
        ),
        # Op 1 disambiguated by gpu_start_ns containment span (no model_name)
        _scope(
            "op",
            "layer=0 | op=gemm.mm | rank=0 iter=0 call=1",
            layer_id=0,
            occurrence=0,
            dur_ns=40_000.0,
            start_ns=210_000,
            end_ns=250_000,
            module_path="mlp.up_proj",
        ),
        # Op 2 has neither model_name nor timestamp -> stays Unresolved, never duplicated
        _scope(
            "op",
            "layer=0 | op=gemm.mm | rank=0 iter=0 call=2",
            layer_id=0,
            occurrence=0,
            dur_ns=30_000.0,
        ),
    ]
    rep = build_collection_stats(_write_util(tmp_path / "multi_model", scopes))
    v = rep["views"]["all"]
    by_key = {layer["key"]: layer for layer in v["layers"]}
    assert set(by_key) == {"MainM::model.layers.0", "AuxM::model.layers.0"}
    assert [o["dur_us"] for o in by_key["MainM::model.layers.0"]["ops_grouped"]] == [
        80.0
    ]
    assert [o["dur_us"] for o in by_key["AuxM::model.layers.0"]["ops_grouped"]] == [
        40.0
    ]
    unresolved = [o for o in v["global_ops"] if o["module"] == "Unresolved"]
    assert len(unresolved) == 1 and unresolved[0]["total_dur_us"] == pytest.approx(30.0)
    assert all(m["module"] != "Unresolved" for m in v["module_composition"])


def test_null_cost_and_partial_cost_no_extrapolation(tmp_path: Path) -> None:
    # Step 0 has valid cost; Step 1 has null flops & hbm_bytes (cost unavailable).
    scopes = [
        _scope(
            "layer",
            "layer=None | Model.forward | rank=0 iter=0 call=0",
            layer_id=None,
            iter_id=0,
            step_id="s0",
            dur_ns=100_000.0,
            flops=1.0e10,
            hbm_bytes=1.0e8,
        ),
        _scope(
            "layer",
            "layer=0 | model.layers.0 | rank=0 iter=0 call=0",
            layer_id=0,
            iter_id=0,
            step_id="s0",
            dur_ns=100_000.0,
            flops=1.0e10,
            hbm_bytes=1.0e8,
        ),
        _scope(
            "op",
            "layer=0 | op=gemm.mm | rank=0 iter=0 call=0",
            layer_id=0,
            iter_id=0,
            step_id="s0",
            dur_ns=100_000.0,
            flops=1.0e10,
            hbm_bytes=1.0e8,
        ),
        _scope(
            "layer",
            "layer=None | Model.forward | rank=0 iter=1 call=0",
            layer_id=None,
            iter_id=1,
            step_id="s1",
            dur_ns=100_000.0,
            flops=None,
            hbm_bytes=None,
            mfu=None,
            mbu=None,
            covered_op_count=0,
        ),
        _scope(
            "layer",
            "layer=0 | model.layers.0 | rank=0 iter=1 call=0",
            layer_id=0,
            iter_id=1,
            step_id="s1",
            dur_ns=100_000.0,
            flops=None,
            hbm_bytes=None,
            mfu=None,
            mbu=None,
            covered_op_count=0,
        ),
        _scope(
            "op",
            "layer=0 | op=gemm.mm | rank=0 iter=1 call=0",
            layer_id=0,
            iter_id=1,
            step_id="s1",
            dur_ns=100_000.0,
            flops=None,
            hbm_bytes=None,
            mfu=None,
            mbu=None,
            covered_op_count=0,
        ),
    ]
    rep = build_collection_stats(_write_util(tmp_path / "partial_cost", scopes))
    v = rep["views"]["all"]
    # Throughput computed strictly over valid-cost duration (1e10 / 100us = 100 TFLOP/s),
    # NOT diluted across the untimed/uncovered step.
    assert v["summary"]["useful_tflops"] == pytest.approx(100.0)
    assert v["summary"]["hbm_bw_tbs"] == pytest.approx(1.0)
    assert v["summary"]["has_unavailable_cost"] is True
    assert v["summary"]["cost_coverage_partial"] is True
    op = v["layers"][0]["ops_grouped"][0]
    assert op["achieved_tflops"] == pytest.approx(100.0)
    assert op["achieved_bw_tbs"] == pytest.approx(1.0)
    assert op["flops"] == pytest.approx(5.0e9)  # non-extrapolated sum / 2 steps
    assert op["has_unavailable_cost"] is True and op["cost_coverage_partial"] is True


def test_partly_timed_units_and_kernel_denominators_match_all_levels(
    tmp_path: Path,
) -> None:
    # Step 0 has 2 calls of gemm.mm (100us + 100us = 200us, complete unit).
    # Step 1 has 2 calls of gemm.mm (100us + unavailable None, incomplete unit).
    # Complete-unit rule excludes Step 1 from duration AND kernel averages -> 200us & 200us kernel.
    def _k(dur_ns: float) -> list[dict[str, Any]]:
        return [{"name": "gemm_k", "cat": "kernel", "stream": 7, "dur_ns": dur_ns}]

    scopes = [
        _scope(
            "layer",
            "layer=0 | model.layers.0 | rank=0 iter=0 call=0",
            iter_id=0,
            step_id="s0",
            dur_ns=200_000.0,
        ),
        _scope(
            "op",
            "layer=0 | op=gemm.mm | rank=0 iter=0 call=0",
            iter_id=0,
            step_id="s0",
            dur_ns=100_000.0,
            kernels=_k(100_000.0),
        ),
        _scope(
            "op",
            "layer=0 | op=gemm.mm | rank=0 iter=0 call=1",
            iter_id=0,
            step_id="s0",
            dur_ns=100_000.0,
            kernels=_k(100_000.0),
        ),
        _scope(
            "layer",
            "layer=0 | model.layers.0 | rank=0 iter=1 call=0",
            iter_id=1,
            step_id="s1",
            dur_ns=200_000.0,
        ),
        _scope(
            "op",
            "layer=0 | op=gemm.mm | rank=0 iter=1 call=0",
            iter_id=1,
            step_id="s1",
            dur_ns=100_000.0,
            kernels=_k(100_000.0),
        ),
        _scope(
            "op",
            "layer=0 | op=gemm.mm | rank=0 iter=1 call=1",
            iter_id=1,
            step_id="s1",
            dur_ns=None,
            unavailable_reason="cupti_drop",
        ),
    ]
    rep = build_collection_stats(_write_util(tmp_path / "partly_timed", scopes))
    v = rep["views"]["all"]
    for row, dur_field in (
        (v["layers"][0]["ops_grouped"][0], "dur_us"),
        (v["layer_types"][0]["ops_grouped"][0], "dur_us"),
        (v["global_ops"][0], "total_dur_us"),
    ):
        assert row[dur_field] == pytest.approx(200.0)
        assert row["has_unavailable_timing"] is True
        assert row["timing_coverage_partial"] is False
        assert row["kernels"][0]["dur_us"] == pytest.approx(200.0)
        assert row["kernels"][0]["calls"] == pytest.approx(2.0)

    # When EVERY unit with valid timing is also partly untimed -> partial lower bound.
    scopes_all_partial = [
        _scope(
            "layer",
            "layer=0 | model.layers.0 | rank=0 iter=0 call=0",
            iter_id=0,
            step_id="s0",
            dur_ns=200_000.0,
        ),
        _scope(
            "op",
            "layer=0 | op=gemm.mm | rank=0 iter=0 call=0",
            iter_id=0,
            step_id="s0",
            dur_ns=80_000.0,
            kernels=_k(80_000.0),
        ),
        _scope(
            "op",
            "layer=0 | op=gemm.mm | rank=0 iter=0 call=1",
            iter_id=0,
            step_id="s0",
            dur_ns=None,
            unavailable_reason="cupti_drop",
        ),
    ]
    rep2 = build_collection_stats(
        _write_util(tmp_path / "all_partial", scopes_all_partial)
    )
    op2 = rep2["views"]["all"]["layers"][0]["ops_grouped"][0]
    assert op2["dur_us"] == pytest.approx(80.0)
    assert op2["timing_coverage_partial"] is True
    assert op2["kernels"][0]["dur_us"] == pytest.approx(80.0)


def test_sparse_op_denominators_layer_layer_type_and_global(tmp_path: Path) -> None:
    # 10 identical layers: gemm (100us) in all 10; rms_norm (100us) in layer 0 only.
    scopes: list[dict[str, Any]] = []
    for lid in range(10):
        scopes.append(
            _scope(
                "layer",
                f"layer={lid} | model.layers.{lid} | rank=0 iter=0 call={lid}",
                layer_id=lid,
                dur_ns=200_000.0 if lid == 0 else 100_000.0,
            )
        )
        scopes.append(
            _scope(
                "op",
                f"layer={lid} | op=gemm.mm | rank=0 iter=0 call={lid * 2}",
                layer_id=lid,
                dur_ns=100_000.0,
            )
        )
        if lid == 0:
            scopes.append(
                _scope(
                    "op",
                    "layer=0 | op=layernorm.rmsnorm | rank=0 iter=0 call=1",
                    layer_id=0,
                    dur_ns=100_000.0,
                    flops=0.0,
                    hbm_bytes=1.0e7,
                )
            )
    rep = build_collection_stats(_write_util(tmp_path / "sparse_ops", scopes))
    lt_ops = {
        o["op_name"]: o for o in rep["views"]["all"]["layer_types"][0]["ops_grouped"]
    }
    assert lt_ops["gemm.mm"]["dur_us"] == pytest.approx(100.0)
    assert lt_ops["gemm.mm"]["total_group_dur_us"] == pytest.approx(1000.0)
    assert lt_ops["layernorm.rmsnorm"]["dur_us"] == pytest.approx(10.0)
    assert lt_ops["layernorm.rmsnorm"]["total_group_dur_us"] == pytest.approx(100.0)


def test_null_e2e_roofline_and_untimed_layer_module_breakdown(tmp_path: Path) -> None:
    # All layer & model timings unavailable, but op has valid timing & AI >= 2.
    scopes = [
        _scope(
            "layer",
            "layer=None | Model.forward | rank=0 iter=0 call=0",
            layer_id=None,
            dur_ns=0.0,
            unavailable_reason="missing_graph_nodes",
        ),
        _scope(
            "layer",
            "layer=0 | model.layers.0 | rank=0 iter=0 call=0",
            layer_id=0,
            dur_ns=0.0,
            unavailable_reason="missing_graph_nodes",
        ),
        _scope(
            "op",
            "layer=0 | op=gemm.mm | rank=0 iter=0 call=0",
            layer_id=0,
            dur_ns=100_000.0,
            flops=5.0e10,
            hbm_bytes=1.0e8,
        ),
    ]
    rep = build_collection_stats(_write_util(tmp_path / "null_e2e", scopes))
    v = rep["views"]["all"]
    assert v["summary"]["main_e2e_ms"] is None
    assert v["module_composition"] == [] and v["composition"] == []
    assert v["roofline_e2e_cutoff_unavailable"] is True
    assert v["global_ops"][0]["is_roofline_core"] is True
    assert v["layers"][0]["module_breakdown_us"]["Linear / GEMM"] == pytest.approx(
        100.0
    )


def test_discover_runs_http_server_endpoints_and_errors(tmp_path: Path) -> None:
    multi = tmp_path / "multi_rank"
    _write_util(
        multi,
        [
            _scope(
                "layer",
                "layer=0 | model.layers.0 | rank=0 iter=0 call=0",
                dur_ns=100_000.0,
            )
        ],
        prefix="rank-0",
        run_id="r0",
        rank=0,
        with_trace=True,
    )
    _write_util(
        multi,
        [
            _scope(
                "layer",
                "layer=0 | model.layers.0 | rank=0 iter=0 call=0",
                dur_ns=200_000.0,
            )
        ],
        prefix="rank-0.w2",
        run_id="r0w2",
        rank=0,
        with_trace=True,
    )
    _write_util(
        multi,
        [
            _scope(
                "layer",
                "layer=0 | model.layers.0 | rank=1 iter=0 call=0",
                dur_ns=300_000.0,
            )
        ],
        prefix="rank-1",
        run_id="r1",
        rank=1,
        with_trace=False,
    )

    discovered = {r["id"]: r for r in discover_runs(tmp_path)}
    assert set(discovered) == {
        "multi_rank:rank-0",
        "multi_rank:rank-0.w2",
        "multi_rank:rank-1",
    }
    assert discovered["multi_rank:rank-1"]["trace_path"] is None

    dir_rep = build_collection_stats(multi)
    assert dir_rep["selected_summary"] == "rank-0.cupti-utilization.json"
    assert dir_rep["omitted_summaries"] == [
        "rank-0.w2.cupti-utilization.json",
        "rank-1.cupti-utilization.json",
    ]

    # Also add a corrupt newest run to verify graceful home page degradation and 422 on explicit query.
    corrupt_dir = tmp_path / "zzz_corrupt" / "utilization"
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / "rank-0.cupti-utilization.json").write_text(
        "{corrupt", encoding="utf-8"
    )

    with _running_server(tmp_path) as base:
        with urllib.request.urlopen(f"{base}/api/runs", timeout=5) as resp:
            assert len(json.loads(resp.read())) == 4
        with urllib.request.urlopen(
            f"{base}/api/report?run=multi_rank:rank-0.w2", timeout=5
        ) as resp:
            r_w2 = json.loads(resp.read())
        assert r_w2["views"]["all"]["layers"][0]["dur_us"] == pytest.approx(200.0)
        assert r_w2["has_trace"] is True
        with urllib.request.urlopen(
            f"{base}/api/export?run=multi_rank%3Arank-1", timeout=5
        ) as resp:
            assert resp.status == 200 and b"<!DOCTYPE html>" in resp.read()
        for asset in ("style.css", "roofline.js", "app.js"):
            with urllib.request.urlopen(f"{base}/static/{asset}", timeout=5) as resp:
                assert resp.status == 200
        # timeline.js removed, path traversal forbidden, bad/unknown/corrupt status codes
        for url, expected_code in (
            (f"{base}/static/timeline.js", 404),
            (f"{base}/static/..%2Fsecret", 403),
            (f"{base}/static/a/b", 403),
            (f"{base}/api/report", 400),
            (f"{base}/api/export", 400),
            (f"{base}/api/report?run=missing_run", 404),
            (f"{base}/?run=missing_run", 404),
            (f"{base}/api/report?run=zzz_corrupt:rank-0", 422),
            (f"{base}/?run=zzz_corrupt:rank-0", 422),
        ):
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(url, timeout=5)
            assert exc.value.code == expected_code, url
        # Home page renders with embedded initial error instead of crashing 500 when newest run is corrupt.
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            assert "Failed to load run" in resp.read().decode("utf-8")


def test_server_cache_revalidation_colon_dirs_and_trace_toggle(tmp_path: Path) -> None:
    _write_synthetic_run(tmp_path / "trial:evening")
    growing = tmp_path / "growing"
    _write_util(
        growing, [], prefix="rank-1", run_id="grow-r1", rank=1, with_trace=False
    )

    with _running_server(tmp_path) as base:
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"{base}/api/report?run=trial", timeout=5)
        assert exc.value.code == 404

        with urllib.request.urlopen(
            f"{base}/api/report?run=growing", timeout=5
        ) as resp:
            r1 = json.loads(resp.read())
        assert r1["rank"] == 1 and r1["has_trace"] is False

        # Adding trace file invalidates cache and flips has_trace -> True
        trace_p = growing / "utilization" / "rank-1.cupti.trace.json.gz"
        trace_p.write_bytes(b"")
        with urllib.request.urlopen(
            f"{base}/api/report?run=growing", timeout=5
        ) as resp:
            assert json.loads(resp.read())["has_trace"] is True
        trace_p.unlink()
        with urllib.request.urlopen(
            f"{base}/api/report?run=growing", timeout=5
        ) as resp:
            assert json.loads(resp.read())["has_trace"] is False

        # Adding rank-0 switches bare "growing" to rank-0 while canonical growing:rank-1 stays rank-1
        _write_util(growing, [], prefix="rank-0", run_id="grow-r0", rank=0)
        with urllib.request.urlopen(
            f"{base}/api/report?run=growing", timeout=5
        ) as resp:
            assert json.loads(resp.read())["rank"] == 0
        with urllib.request.urlopen(
            f"{base}/api/report?run=growing%3Arank-1", timeout=5
        ) as resp:
            assert json.loads(resp.read())["rank"] == 1

    # Escaped canonical IDs with ':' / '%' in dir name do not fall through to literal escaped sibling
    ts_root = tmp_path / "ts_root"
    _write_util(
        ts_root / "2026-12-28T05:12", [], prefix="rank-1", run_id="orig-r1", rank=1
    )
    _write_util(
        ts_root / "2026-12-28T05%3A12", [], prefix="rank-1", run_id="sib-r2", rank=2
    )
    with _running_server(ts_root, default_run="2026-12-28T05:12:rank-1") as base:
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            body = resp.read().decode("utf-8")
        assert '"run_id":"orig-r1"' in body and '"2026-12-28T05%3A12:rank-1"' in body
        (
            ts_root
            / "2026-12-28T05:12"
            / "utilization"
            / "rank-1.cupti-utilization.json"
        ).unlink()
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(
                f"{base}/api/report?run={urllib.parse.quote('2026-12-28T05%3A12:rank-1', safe='')}",
                timeout=5,
            )
        assert exc.value.code == 404


def test_report_cache_logs_load_error_and_propagates_internal_bugs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    bad_dir = tmp_path / "bad" / "utilization"
    bad_dir.mkdir(parents=True)
    (bad_dir / "rank-0.cupti-utilization.json").write_text("{bad", encoding="utf-8")
    cache = _ReportCache(tmp_path)
    with caplog.at_level(logging.WARNING), pytest.raises(ReportLoadError):
        cache.get_report("bad:rank-0")
    assert any("Failed to load report" in r.message for r in caplog.records)

    monkeypatch.setattr(
        collection_stats,
        "build_collection_stats",
        lambda *_a, **_kw: 1 / 0,
    )
    with pytest.raises(ZeroDivisionError):
        cache.get_report("bad:rank-0")


def test_cli_main_builds_collection_stats_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = _write_synthetic_run(tmp_path / "cli_once", num_steps=1)
    calls = 0
    real_build = collection_stats.build_collection_stats

    def _counting_build(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return real_build(*args, **kwargs)

    monkeypatch.setattr(collection_stats, "build_collection_stats", _counting_build)
    out_html, out_json = tmp_path / "out.html", tmp_path / "out.json"
    main([str(run_dir), "-o", str(out_html), "--json", str(out_json)])
    assert calls == 1
    assert out_html.is_file() and out_json.is_file()


def test_profiling_start_shape_capture_registers_exit_handlers_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tokenspeed_kernel import profiling as prof_mod

    registered: list[Any] = []
    monkeypatch.setattr(atexit, "register", lambda fn: registered.append(fn))
    prof_mod.start_shape_capture()
    prof_mod.start_shape_capture()
    prof_mod.ShapeCapture.get().enabled = False
    assert registered == [
        prof_mod._atexit_stop_profiling,
        prof_mod._atexit_stop_shape_capture,
    ]


def test_viewer_js_assets_valid_syntax() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    for name in ("roofline.js", "app.js"):
        with tempfile.NamedTemporaryFile("w", suffix=".js") as fp:
            fp.write(REPORT_ASSETS[name][1])
            fp.flush()
            proc = subprocess.run(
                [node, "--check", fp.name], capture_output=True, text=True
            )
            assert proc.returncode == 0, f"{name}: {proc.stderr}"
