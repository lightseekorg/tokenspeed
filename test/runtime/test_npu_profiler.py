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

"""Tests for Ascend NPU /start_profile and RuntimeUtilizationProfile integration."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from tokenspeed_kernel.profile_npu_aclprof import NpuGraphCapture

from tokenspeed.runtime.engine import profiler as profiler_mod
from tokenspeed.runtime.engine.io_struct import ProfileReq, ProfileReqType
from tokenspeed.runtime.engine.profiler import Profiler
from tokenspeed.runtime.execution.utilization_profile import RuntimeUtilizationProfile


def _make_npu_profiler_handler(device=None) -> Profiler:
    return Profiler(
        server_args=SimpleNamespace(enable_eplb=False),
        device=device,
        attn_mapping=SimpleNamespace(tp_rank=0, has_dp=False, dp_rank=0),
        sync_size=1,
        sync_group=None,
        host_spans=None,
    )


def _install_fake_torch_npu(monkeypatch, *, events: list[str], analysed: list[str]):
    class _FakeProfile:
        def __init__(self, *, activities, with_stack, record_shapes, on_trace_ready, experimental_config):
            self.activities = activities
            self.with_stack = with_stack
            self.record_shapes = record_shapes
            self.on_trace_ready = on_trace_ready
            self.experimental_config = experimental_config
            self.prof_if = SimpleNamespace(prof_path=on_trace_ready.raw_dir)

        def start(self):
            events.append(f"start:with_stack={self.with_stack}")
            Path(self.prof_if.prof_path).mkdir(parents=True, exist_ok=True)

        def stop(self):
            events.append("stop")

    def _tb_handler(dir_name, *, worker_name=None, analyse_flag=True, **kwargs):
        assert analyse_flag is False, "Online /stop_profile must disable sync analyse"
        raw_dir = str(Path(dir_name) / f"{worker_name}_ascend_pt")

        def _fn(_prof):
            return None

        _fn.raw_dir = raw_dir
        return _fn

    prof_submod = types.SimpleNamespace(
        analyse=lambda path: analysed.append(path),
    )
    npu_prof_mod = types.ModuleType("torch_npu.profiler")
    npu_prof_mod.ProfilerActivity = SimpleNamespace(CPU="CPU", NPU="NPU")
    npu_prof_mod.ProfilerLevel = SimpleNamespace(
        Level0="Level0", Level1="Level1", Level2="Level2"
    )
    npu_prof_mod.AiCMetrics = SimpleNamespace(
        AiCoreNone="AiCoreNone", PipeUtilization="PipeUtilization"
    )
    npu_prof_mod._ExperimentalConfig = lambda **kw: kw
    npu_prof_mod.tensorboard_trace_handler = _tb_handler
    npu_prof_mod.profile = _FakeProfile
    npu_prof_mod.profiler = prof_submod

    torch_npu_mod = types.ModuleType("torch_npu")
    torch_npu_mod.profiler = npu_prof_mod
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu_mod)
    monkeypatch.setitem(sys.modules, "torch_npu.profiler", npu_prof_mod)


def test_npu_start_stop_profile_uses_aclprof_nonblocking_async_analyse(
    tmp_path, monkeypatch
):
    events: list[str] = []
    analysed: list[str] = []
    _install_fake_torch_npu(monkeypatch, events=events, analysed=analysed)
    monkeypatch.setattr(profiler_mod, "_is_npu_runtime", lambda: True)
    monkeypatch.delenv("TOKENSPEED_TIMELINE_CONFIG", raising=False)

    handler = _make_npu_profiler_handler()
    req = ProfileReq(
        type=ProfileReqType.START_PROFILE,
        output_dir=str(tmp_path),
        activities=None,
        profile_id="npu-online",
    )
    res = handler.profile(req)
    assert res.success is True
    assert handler.profile_in_progress is True
    assert handler.npu_profiler is not None
    assert handler.torch_profiler is None
    assert events == ["start:with_stack=False"]

    stop_res = handler.stop_profile()
    assert stop_res.success is True
    assert handler.profile_in_progress is False
    assert handler.npu_profiler is None
    assert events == ["start:with_stack=False", "stop"]

    # Wait for background async analyse thread to complete.
    for t in handler._npu_analyse_threads:
        t.join(timeout=5)
    assert len(analysed) == 1
    assert analysed[0].endswith("npu-online-TP0_ascend_pt")


def test_npu_rejects_cuda_only_activities(tmp_path, monkeypatch):
    monkeypatch.setattr(profiler_mod, "_is_npu_runtime", lambda: True)
    handler = _make_npu_profiler_handler()
    for bad in ("MEM", "CUDA_PROFILER", "PROTON"):
        req = ProfileReq(
            type=ProfileReqType.START_PROFILE,
            output_dir=str(tmp_path),
            activities=[bad],
            profile_id="bad",
        )
        res = handler.profile(req)
        assert res.success is False
        assert bad in res.message


def test_utilization_profile_from_env_accepts_npu_aclprof_and_delegates_capture(
    tmp_path, monkeypatch
):
    hw_path = tmp_path / "ascend.json"
    hw_path.write_text(
        json.dumps(
            {
                "name": "Ascend910B2C fixture",
                "compute_flops_per_second": {"bf16_cube": 353.89e12},
                "hbm_bytes_per_second": 1.6e12,
                "source": "synthetic fixture",
            }
        )
    )
    cfg_path = tmp_path / "timeline.json"
    cfg_path.write_text(
        json.dumps(
            {
                "run_id": "npu-run",
                "output_dir": str(tmp_path / "out"),
                "hardware": str(hw_path),
                "layers": "layers",
                "start_step": 1,
                "num_steps": 2,
                "max_scopes": 128,
                "hbm_policy": "logical_io_once",
                "backend": "npu_aclprof",
                "async_export": True,
            }
        )
    )
    monkeypatch.setenv("TOKENSPEED_TIMELINE_CONFIG", str(cfg_path))
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])

    profile = RuntimeUtilizationProfile.from_env(
        model=model,
        model_id="fixture",
        rank=0,
        device="npu",
        enforce_eager=False,
        disable_prefill_graph=True,
        speculative=False,
    )
    assert profile is not None
    assert profile.device.type == "npu"
    assert profile.needs_post_capture_calibration() is True

    # Capture must delegate to NpuGraphCapture without touching torch.cuda.
    with mock.patch.object(
        torch.cuda, "current_device", side_effect=AssertionError("CUDA touched on NPU")
    ):
        with profile.capture(
            graph_key=("default", 1), batch_size=1, query_width=1
        ):
            model.layers[0](torch.ones(1, 4))
    cap = profile._captures[("default", 1)]
    assert isinstance(cap, NpuGraphCapture)
    assert cap.used == 0 and cap.storage is None
    assert cap.report is not None
    profile.close()
