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

import gzip
import json
import logging
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import tokenspeed_kernel.profiling as profiling
import torch
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.engine import profiler as profiler_mod
from tokenspeed.runtime.engine.io_struct import ProfileReq, ProfileReqType
from tokenspeed.runtime.engine.profiler import Profiler
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode


def _attn_mapping(tp_rank: int = 0, dp_rank: int | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        tp_rank=tp_rank,
        has_dp=dp_rank is not None,
        dp_rank=dp_rank or 0,
    )


def _make_handler(attn_mapping: SimpleNamespace | None = None) -> Profiler:
    attn_mapping = attn_mapping or _attn_mapping()
    return Profiler(
        # EXPERT_LOAD is refused under --enable-eplb; plain serving here.
        server_args=SimpleNamespace(enable_eplb=False),
        device=None,
        attn_mapping=attn_mapping,
        # Two peers, so _profile_sync rendezvouses (tests patch it).
        sync_size=getattr(attn_mapping, "tp_size", 2),
        sync_group=None,
        host_spans=None,
    )


def _start_req(output_dir: str, **kwargs) -> ProfileReq:
    return ProfileReq(
        type=ProfileReqType.START_PROFILE,
        output_dir=output_dir,
        activities=["PROTON"],
        profile_id="test-profile",
        **kwargs,
    )


_CANARY_VISIBILITY_NAMES = (
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
)


def _canary_child_environment(parent_environment, *, expected_handler):
    # Preserve the hardware grant. Raising guards keep the child CPU-only.
    environment = dict(parent_environment)
    environment["TOKENSPEED_CPU_PROFILE_CANARY_CHILD"] = "1"
    environment["TOKENSPEED_CPU_PROFILE_EXPECTED_HANDLER"] = expected_handler
    return environment


class TestCanaryChildVisibility:
    @pytest.mark.parametrize(
        "selectors",
        [
            {},
            {"ROCR_VISIBLE_DEVICES": "GPU-test"},
            {"ROCR_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""},
            {
                "ROCR_VISIBLE_DEVICES": "GPU-test",
                "HIP_VISIBLE_DEVICES": "3,1",
                "CUDA_VISIBLE_DEVICES": "7",
                "GPU_DEVICE_ORDINAL": "2",
            },
        ],
    )
    def test_fresh_child_preserves_absent_and_conflicting_parent_selectors(
        self, selectors
    ):
        # This subprocess never imports Torch or queries hardware.
        probe = textwrap.dedent("""
            from datetime import datetime, timezone
            import json, os, sys
            names = ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES',
                     'CUDA_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL')
            audit = {'pid': os.getpid(),
                     'started_utc': datetime.now(timezone.utc).isoformat(),
                     'visibility': {name: os.environ.get(name) for name in names}}
            expected = json.loads(sys.argv[1])
            assert set(expected) == set(names)
            assert audit['visibility'] == expected
            audit['ended_utc'] = datetime.now(timezone.utc).isoformat()
            print(json.dumps({'visibility_only_child': audit}), flush=True)
        """)
        parent = {
            key: value
            for key, value in os.environ.items()
            if key not in _CANARY_VISIBILITY_NAMES
        }
        parent.update(selectors)
        environment = _canary_child_environment(
            parent, expected_handler="visibility-only probe"
        )
        assert environment == {
            **parent,
            "TOKENSPEED_CPU_PROFILE_CANARY_CHILD": "1",
            "TOKENSPEED_CPU_PROFILE_EXPECTED_HANDLER": "visibility-only probe",
        }
        expected = {name: parent.get(name) for name in _CANARY_VISIBILITY_NAMES}
        child = subprocess.run(
            [sys.executable, "-c", probe, json.dumps(expected)],
            env=environment,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert child.returncode == 0, child.stdout + child.stderr
        assert (
            json.loads(child.stdout)["visibility_only_child"]["visibility"] == expected
        )


class _HostSpans:
    """ts-host's ``HostSpans``, which only the host binary embeds: a
    recording the test fills with spans it timed itself."""

    def __init__(self) -> None:
        self.recording = False
        self.spans: list[tuple[str, str, int, int, int]] = []
        self.threads: list[tuple[int, str]] = []

    def start(self) -> None:
        self.recording = True

    def stop(self) -> tuple[list, list]:
        self.recording = False
        return self.spans, self.threads


class TestHostSpans:
    def test_host_spans_join_the_torch_trace_on_their_threads(self, tmp_path):
        host_spans = _HostSpans()
        handler = Profiler(
            server_args=SimpleNamespace(enable_eplb=False),
            device=None,
            attn_mapping=_attn_mapping(),
            sync_size=1,
            sync_group=None,
            host_spans=host_spans,
        )
        req = _start_req(str(tmp_path), record_shapes=False, with_stack=False)
        req.activities = ["CPU"]
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            assert handler.profile(req).success
            assert host_spans.recording
            # A host span around a torch range on this, the "forward", thread.
            forward = threading.get_native_id()
            begin_ns = time.time_ns()
            with torch.profiler.record_function("forward_canary"):
                torch.ones(4, device="cpu").add_(2)
            host_spans.spans.append(
                ("Op::Execute", "host", forward, begin_ns, time.time_ns())
            )

            # One on a thread no torch op runs on, as the control thread.
            def control_round() -> int:
                begin_ns = time.time_ns()
                time.sleep(0.002)
                tid = threading.get_native_id()
                host_spans.spans.append(
                    ("EventLoop::round", "host", tid, begin_ns, time.time_ns())
                )
                # A C++ scheduler phase inside the round, under its own
                # category.
                host_spans.spans.append(
                    (
                        "Scheduler::NextExecutionPlan",
                        "scheduler",
                        tid,
                        begin_ns,
                        begin_ns,
                    )
                )
                return tid

            with ThreadPoolExecutor(max_workers=1) as worker:
                control = worker.submit(control_round).result(timeout=10)
            # A Disk operation on a lane row, which no thread owns.
            lane = profiler_mod._LANE_TID_BASE + 3
            now_ns = time.time_ns()
            host_spans.spans.append(("Disk read op 7", "host", lane, now_ns, now_ns))
            host_spans.threads += [
                (forward, "ts-forward"),
                (control, "ts-host"),
                (lane, "Disk read 3"),
            ]
            assert handler.stop_profile().success
        assert not host_spans.recording

        trace = tmp_path / "test-profile-TP0.trace.json.gz"
        with gzip.open(trace, "rt") as source:
            events = json.load(source)["traceEvents"]

        def only(name: str) -> dict:
            (event,) = [event for event in events if event.get("name") == name]
            return event

        canary, execute = only("forward_canary"), only("Op::Execute")
        assert (execute["pid"], execute["tid"]) == (canary["pid"], forward)
        # Both are Unix time: the span holds the range it was timed around.
        assert execute["ts"] <= canary["ts"]
        assert canary["ts"] + canary["dur"] <= execute["ts"] + execute["dur"]
        round_ = only("EventLoop::round")
        assert (round_["pid"], round_["tid"]) == (canary["pid"], control)
        assert (execute["cat"], round_["cat"]) == ("host", "host")
        assert only("Scheduler::NextExecutionPlan")["cat"] == "scheduler"
        assert round_["dur"] >= 2000
        thread_names = [
            (event["tid"], event["args"]["name"])
            for event in events
            if event.get("ph") == "M"
            and event.get("name") == "thread_name"
            and event.get("pid") == canary["pid"]
        ]
        # Torch names only the threads it saw: the control thread's lane is
        # named after the host's thread.
        assert (control, f"thread {control} (ts-host)") in thread_names
        # A lane row goes by its name alone.
        assert (lane, "Disk read 3") in thread_names
        assert only("Disk read op 7")["tid"] == lane

    def test_a_trace_the_merge_fails_on_is_written_without_the_host_spans(
        self, tmp_path
    ):
        host_spans = _HostSpans()
        handler = Profiler(
            server_args=SimpleNamespace(enable_eplb=False),
            device=None,
            attn_mapping=_attn_mapping(),
            sync_size=1,
            sync_group=None,
            host_spans=host_spans,
        )
        req = _start_req(str(tmp_path), record_shapes=False, with_stack=False)
        req.activities = ["CPU"]
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            assert handler.profile(req).success
            # Metadata past the bytes the merge searches for the trace's
            # base time, so the merge fails after torch exported the trace.
            handler.torch_profiler.add_metadata(
                "padding", "x" * profiler_mod._TRACE_HEAD_BYTES
            )
            with torch.profiler.record_function("forward_canary"):
                torch.ones(4, device="cpu").add_(2)
            now_ns = time.time_ns()
            host_spans.spans.append(
                ("Op::Execute", "host", threading.get_native_id(), now_ns, now_ns)
            )
            # Torch exports a trace once: the merge's failure must not reach
            # the forward thread.
            assert handler.stop_profile().success

        trace = tmp_path / "test-profile-TP0.trace.json.gz"
        with gzip.open(trace, "rt") as source:
            names = {event.get("name") for event in json.load(source)["traceEvents"]}
        assert "forward_canary" in names
        assert "Op::Execute" not in names


class TestRequestHandlerProtonProfile:
    @pytest.fixture(autouse=True)
    def _setup(self, request):
        self.handler = _make_handler()
        self.output_dir = tempfile.mkdtemp()
        profiling.ProfilingState.reset()
        request.addfinalizer(profiling.ProfilingState.reset)
        # stop_profile rendezvouses the attn-TP CPU group through
        # _profile_sync, which all-reduces a preallocated CPU tensor rather
        # than calling barrier (barrier would allocate on the bound CUDA
        # device and trip the control-plane guard). No real process group
        # exists in unit tests.
        sync_patcher = mock.patch.object(profiler_mod.torch.distributed, "all_reduce")
        self.profile_sync = sync_patcher.start()
        request.addfinalizer(sync_patcher.stop)

    def test_init_fails_when_proton_unavailable(self):
        with mock.patch.object(profiler_mod, "proton_available", return_value=False):
            result = self.handler.profile(_start_req(self.output_dir))

        assert not (result.success)
        assert ("Proton is not available") in (result.message)
        assert not (self.handler.profile_in_progress)

    def test_cpu_profile_captures_a_worker_started_before_the_session(self):
        if os.environ.get("TOKENSPEED_CPU_PROFILE_CANARY_CHILD") != "1":
            # A legitimate hardware test may have initialized CUDA earlier in
            # this suite. Prove the CPU-only canary in its own fresh process,
            # without resetting or hiding that parent's state.
            bootstrap = textwrap.dedent("""
                from datetime import datetime, timezone
                import json, os, sys
                import pytest
                from pathlib import Path
                from types import SimpleNamespace
                from unittest import mock

                names = ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES',
                         'CUDA_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL')
                audit = {'pid': os.getpid(),
                         'started_utc': datetime.now(timezone.utc).isoformat(),
                         'visibility': {name: os.environ.get(name) for name in names},
                         'blocked_initializations': []}
                print(json.dumps({'canary_start': audit}), flush=True)
                expected = json.loads(sys.argv[2])
                assert set(expected) == set(names)
                assert audit['visibility'] == expected
                import torch
                audit['cuda_initialized_before'] = torch.cuda.is_initialized()
                assert not audit['cuda_initialized_before']
                def deny(api):
                    def denied(*args, **kwargs):
                        audit['blocked_initializations'].append(api)
                        raise RuntimeError(f'CPU-only initialization guard: {api}')
                    return denied
                status = 1
                try:
                    with (
                        mock.patch.object(torch.cuda, '_lazy_init', side_effect=deny('torch.cuda._lazy_init')),
                        mock.patch.object(torch._C, '_cuda_init', side_effect=deny('torch._C._cuda_init')),
                        mock.patch.object(torch.cuda, 'is_available', return_value=False),
                        mock.patch.object(torch.cuda, 'device_count', return_value=0),
                        mock.patch.object(torch.cuda, 'current_device', side_effect=AssertionError('hardware discovery forbidden')),
                        mock.patch.object(torch.cuda, 'get_device_properties', side_effect=AssertionError('hardware discovery forbidden')),
                    ):
                        from tokenspeed_triton.backends.compiler import GPUTarget
                        from tokenspeed_triton.runtime.driver import DriverConfig
                        from tokenspeed_kernel.platform import ArchVersion, Platform, PlatformInfo
                        # Keep the parent's vendor classification so importing the
                        # real handler does not require another vendor's packages.
                        vendor, major, minor, backend, arch, warp_size = json.loads(sys.argv[3])
                        Platform.override(PlatformInfo(
                            vendor=vendor, arch_version=ArchVersion(major, minor),
                            device_name='CPU test mock', device_count=0,
                            total_memory=0, memory_bandwidth=0, sm_count=0,
                            max_threads_per_sm=0, max_shared_memory_per_sm=0))
                        target = GPUTarget(backend, arch, warp_size)
                        discovery = SimpleNamespace(get_current_target=lambda: target)
                        with mock.patch.object(DriverConfig, 'active', new_callable=mock.PropertyMock, return_value=discovery):
                            from tokenspeed.runtime.engine import profiler as profiler_module
                            audit['real_profiler_import'] = str(Path(profiler_module.__file__).resolve())
                            assert audit['real_profiler_import'] == os.environ['TOKENSPEED_CPU_PROFILE_EXPECTED_HANDLER']
                            status = int(pytest.main([
                                '-q', '-p', 'no:cacheprovider',
                                sys.argv[1] + '::TestRequestHandlerProtonProfile::test_cpu_profile_captures_a_worker_started_before_the_session',
                            ]))
                        assert not audit['blocked_initializations'], 'Blocked initialization is a failed canary'
                        assert not torch.cuda.is_initialized()
                finally:
                    audit['cuda_initialized_after'] = torch.cuda.is_initialized()
                    audit['ended_utc'] = datetime.now(timezone.utc).isoformat()
                    audit['exit_code'] = status
                    print(json.dumps({'canary_end': audit}), flush=True)
                raise SystemExit(status)
            """)
            environment = _canary_child_environment(
                os.environ,
                expected_handler=str(Path(profiler_mod.__file__).resolve()),
            )
            platform = current_platform()
            target = triton.runtime.driver.active.get_current_target()
            child = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    bootstrap,
                    str(Path(__file__).resolve()),
                    json.dumps(
                        {
                            name: environment.get(name)
                            for name in _CANARY_VISIBILITY_NAMES
                        }
                    ),
                    json.dumps(
                        [
                            platform.vendor,
                            platform.arch_version.major,
                            platform.arch_version.minor,
                            target.backend,
                            target.arch,
                            target.warp_size,
                        ]
                    ),
                ],
                env=environment,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            print(child.stdout, end="")
            assert child.returncode == 0, child.stdout + child.stderr
            return
        assert not torch.cuda.is_initialized()
        self.handler.attn_tp_size = 1

        def work():
            # The TLS C++ enabled query is false here under all-thread capture.
            enabled = torch.autograd.profiler._is_profiler_enabled
            with torch.profiler.record_function("existing_forward_thread_canary"):
                torch.ones(4, device="cpu").add_(2)
            return threading.get_native_id(), enabled

        req = _start_req(self.output_dir, record_shapes=False, with_stack=False)
        req.activities = ["CPU"]
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            with ThreadPoolExecutor(max_workers=1) as worker:
                before = worker.submit(threading.get_native_id).result(timeout=10)
                assert self.handler.profile(req).success
                thread, enabled = worker.submit(work).result(timeout=10)
                assert thread == before
                assert enabled
                assert self.handler.stop_profile().success
                assert (
                    worker.submit(threading.get_native_id).result(timeout=10) == before
                )
        trace = Path(self.output_dir) / "test-profile-TP0.trace.json.gz"
        with gzip.open(trace, "rt") as source:
            events = json.load(source)["traceEvents"]
        ranges = [
            event
            for event in events
            if event.get("name") == "existing_forward_thread_canary"
        ]
        assert len(ranges) == 1
        phase = ranges[0]
        assert phase["tid"] == before
        nested = [
            event
            for event in events
            if event.get("name") == "aten::ones"
            and event.get("pid") == phase["pid"]
            and event.get("tid") == phase["tid"]
            and phase["ts"] <= event["ts"]
            and event["ts"] + event.get("dur", 0) <= phase["ts"] + phase["dur"]
        ]
        assert nested
        assert not torch.autograd.profiler._is_profiler_enabled
        assert not torch.cuda.is_initialized()

    def test_missing_global_profiler_state_refuses_capture_explicitly(self):
        req = _start_req(self.output_dir)
        req.activities = ["CPU"]
        with mock.patch.dict(torch.autograd.profiler.__dict__):
            del torch.autograd.profiler._is_profiler_enabled
            result = self.handler.profile(req)
        assert not result.success
        assert "missing process-global profiler state" in result.message
        assert self.handler.torch_profiler is None
        assert not self.handler.profile_in_progress

    def test_missing_all_thread_option_refuses_capture_explicitly(self):
        req = _start_req(self.output_dir)
        req.activities = ["CPU"]
        with mock.patch.object(
            torch.profiler,
            "_ExperimentalConfig",
            side_effect=TypeError("unsupported option"),
        ):
            result = self.handler.profile(req)
        assert not result.success
        assert "all-thread phase profiling" in result.message
        assert self.handler.torch_profiler is None
        assert not self.handler.profile_in_progress

    @pytest.mark.parametrize(
        "schedule", [{"start_step": 10}, {"profile_by_stage": True}]
    )
    @pytest.mark.parametrize("missing", ["global_state", "all_thread_option"])
    def test_unsupported_delayed_or_staged_capture_leaves_clean_retry(
        self, schedule, missing
    ):
        fields = (
            "profile_by_stage",
            "profiler_start_forward_ct",
            "profiler_target_forward_ct",
            "profiler_target_prefill_ct",
            "profiler_target_decode_ct",
            "profiler_prefill_ct",
            "profiler_decode_ct",
            "profiler_activities",
            "profiler_output_dir",
            "profile_id",
            "profile_in_progress",
            "torch_profiler",
        )
        self.handler = _make_handler()
        before = {name: getattr(self.handler, name) for name in fields}
        req = _start_req(self.output_dir, num_steps=2, **schedule)
        req.activities = ["CPU"]
        if missing == "global_state":
            unsupported = mock.patch.object(
                torch.autograd.profiler, "_is_profiler_enabled", None
            )
        else:
            unsupported = mock.patch.object(
                torch.profiler,
                "_ExperimentalConfig",
                side_effect=TypeError("unsupported option"),
            )
        with unsupported:
            result = self.handler.profile(req)
        assert not result.success
        assert "all-thread phase profiling" in result.message
        assert {name: getattr(self.handler, name) for name in fields} == before
        self.handler._profile_batch_predicate(ForwardMode.EXTEND)
        self.handler._profile_batch_predicate(ForwardMode.DECODE)
        assert self.handler.torch_profiler is None
        retry = _start_req(self.output_dir)
        retry.activities = ["CPU"]
        assert self.handler.profile(retry).success
        assert self.handler.profile_in_progress
        assert self.handler.profile(
            ProfileReq(type=ProfileReqType.STOP_PROFILE)
        ).success

    def test_init_rejects_proton_mixed_with_gpu_profilers(self):
        for conflicting in (["GPU"], ["CUDA_PROFILER"], ["GPU", "CUDA_PROFILER"]):
            req = _start_req(self.output_dir)
            req.activities = ["CPU", "PROTON", *conflicting]

            result = self.handler.profile(req)

            assert not (result.success)
            for activity in conflicting:
                assert (activity) in (result.message)
            assert not (self.handler.profile_in_progress)

    def test_rejected_request_leaves_profiler_state_untouched(self):
        req = _start_req(self.output_dir, profile_by_stage=True, num_steps=2)
        req.activities = ["PROTON", "GPU"]

        result = self.handler.profile(req)

        assert not (result.success)
        assert not (self.handler.profile_by_stage)
        self.handler.forward_ct = 1
        self.handler._profile_batch_predicate(ForwardMode.EXTEND)
        assert not (self.handler.profile_in_progress)

    def test_init_allows_proton_with_host_side_profilers(self):
        req = _start_req(self.output_dir)
        req.activities = ["CPU", "MEM", "VIZTRACER", "PROTON"]

        with mock.patch.object(profiler_mod, "proton_available", return_value=True):
            result = self.handler.init_profile(
                output_dir=self.output_dir,
                start_step=None,
                num_steps=None,
                activities=req.activities,
                with_stack=None,
                record_shapes=None,
                profile_by_stage=False,
                profile_id="test-profile",
            )

        assert result.success

    def test_init_fails_when_env_bootstrap_session_active(self):
        state = profiling.ProfilingState.get()
        state.enabled = True
        state._session = 1

        with mock.patch.object(profiler_mod, "proton_available", return_value=True):
            result = self.handler.profile(_start_req(self.output_dir))

        assert not (result.success)
        assert ("already active") in (result.message)
        assert not (self.handler.profile_in_progress)

    def test_init_rejects_hip_visible_devices_for_amd_proton(self):
        with (
            mock.patch.object(profiler_mod, "proton_available", return_value=True),
            mock.patch.object(profiler_mod.torch.version, "hip", "7.2"),
            mock.patch.dict(profiler_mod.os.environ, {"HIP_VISIBLE_DEVICES": "0"}),
        ):
            result = self.handler.profile(_start_req(self.output_dir))

        assert not (result.success)
        assert ("ROCR_VISIBLE_DEVICES") in (result.message)
        assert not (self.handler.profile_in_progress)

    @pytest.mark.parametrize("activities", [["PROTON"], ["CPU", "GPU"]])
    def test_init_rejects_gpu_profiling_without_rocm_tool_registration(
        self, activities
    ):
        req = _start_req(self.output_dir)
        req.activities = activities
        with (
            mock.patch.object(profiler_mod, "proton_available", return_value=True),
            mock.patch.object(profiler_mod.torch.version, "hip", "7.2"),
            mock.patch.dict(
                profiler_mod.os.environ, {"HSA_TOOLS_DISABLE_REGISTER": "1"}
            ),
        ):
            result = self.handler.profile(req)

        assert not (result.success)
        assert ("HSA_TOOLS_DISABLE_REGISTER=0") in (result.message)
        assert not (self.handler.profile_in_progress)

    def test_start_returns_failure_when_proton_cannot_initialize(self):
        with (
            mock.patch.object(profiler_mod, "proton_available", return_value=True),
            mock.patch.object(
                profiler_mod,
                "start_profiling",
                side_effect=RuntimeError("rocprofiler unavailable"),
            ),
        ):
            result = self.handler.profile(_start_req(self.output_dir))

        assert not (result.success)
        assert ("Failed to start Proton profiling") in (result.message)
        assert not (self.handler.profile_in_progress)

    def test_start_and_stop_drive_proton_session_per_rank(self):
        self.handler = _make_handler(_attn_mapping(tp_rank=3))
        with (
            mock.patch.object(profiler_mod, "proton_available", return_value=True),
            mock.patch.object(profiler_mod, "start_profiling") as start_profiling,
            mock.patch.object(profiler_mod, "stop_profiling") as stop_profiling,
        ):
            result = self.handler.profile(_start_req(self.output_dir))
            assert result.success
            assert self.handler.profile_in_progress

            config = start_profiling.call_args[0][0]
            assert (config.output.rsplit("/", 1)[0]) == (self.output_dir)
            assert config.output.endswith("test-profile-TP3.proton")
            stop_profiling.assert_not_called()

            result = self.handler.profile(ProfileReq(type=ProfileReqType.STOP_PROFILE))
            assert result.success
            stop_profiling.assert_called_once()
            assert not (self.handler.profile_in_progress)

    def test_rank_tag_includes_dp_rank_when_present(self):
        assert (profiler_mod._profile_rank_tag(_attn_mapping(tp_rank=3))) == ("TP3")
        assert (
            profiler_mod._profile_rank_tag(_attn_mapping(tp_rank=0, dp_rank=1))
        ) == ("DP1-TP0")
        assert (
            profiler_mod._profile_rank_tag(_attn_mapping(tp_rank=2, dp_rank=1))
        ) == ("DP1-TP2")

    def test_proton_outputs_do_not_collide_across_dp_ranks(self):
        # Two DP peers share attn_tp_rank=0 but must write distinct files.
        outputs = []
        for dp_rank in (0, 1):
            handler = _make_handler(_attn_mapping(tp_rank=0, dp_rank=dp_rank))
            with (
                mock.patch.object(profiler_mod, "proton_available", return_value=True),
                mock.patch.object(profiler_mod, "start_profiling") as start_profiling,
                mock.patch.object(profiler_mod, "stop_profiling"),
            ):
                result = handler.profile(_start_req(self.output_dir))
                assert result.success
                outputs.append(start_profiling.call_args[0][0].output)
                handler.profile(ProfileReq(type=ProfileReqType.STOP_PROFILE))

        assert (outputs[0]) != (outputs[1])
        assert outputs[0].endswith("test-profile-DP0-TP0.proton")
        assert outputs[1].endswith("test-profile-DP1-TP0.proton")

    def test_stop_profile_syncs_tp_peers_after_proton_finalize(self):
        # Only attn-TP rank 0 replies to /stop_profile; the reply must wait
        # until every TP peer has finalized its Proton file.
        self.handler.attn_tp_cpu_group = object()

        with (
            mock.patch.object(profiler_mod, "proton_available", return_value=True),
            mock.patch.object(profiler_mod, "start_profiling"),
            mock.patch.object(profiler_mod, "stop_profiling") as stop_profiling,
        ):
            start_result = self.handler.profile(_start_req(self.output_dir))
            assert start_result.success
            assert self.profile_sync.call_count == 2
            self.profile_sync.assert_called_with(
                self.handler._profile_sync_buf, group=self.handler.attn_tp_cpu_group
            )
            self.profile_sync.reset_mock()

            def sync_after_finalize(tensor, group):
                assert stop_profiling.called

            self.profile_sync.side_effect = sync_after_finalize
            result = self.handler.profile(ProfileReq(type=ProfileReqType.STOP_PROFILE))

        assert result.success
        self.profile_sync.assert_called_once_with(
            self.handler._profile_sync_buf, group=self.handler.attn_tp_cpu_group
        )

    def test_profile_sync_never_touches_the_device(self):
        """The rendezvous must not allocate, and must not be a barrier.

        stop_profile runs on the control-plane thread, where _NoDeviceWork
        rejects CUDA factories. torch.distributed.barrier prefers
        group.bound_device_id over its CPU branch, and every group is bound to
        cuda:N for eager NCCL init, so a barrier here allocated on CUDA and
        killed all ranks mid-profile. Pin both halves: no barrier, and a CPU
        rendezvous tensor.
        """
        self.handler.attn_tp_cpu_group = object()

        with mock.patch.object(profiler_mod.torch.distributed, "barrier") as barrier:
            self.handler._profile_sync()

        barrier.assert_not_called()
        self.profile_sync.assert_called_once()
        tensor = self.profile_sync.call_args.args[0]
        assert (tensor.device.type) == ("cpu")

    def test_profile_sync_is_a_noop_without_peers(self):
        self.handler.attn_tp_size = 1
        self.handler._profile_sync()
        self.profile_sync.assert_not_called()

    def test_stop_profile_reports_proton_finalize_failure(self):
        self.handler.attn_tp_cpu_group = object()

        with (
            mock.patch.object(profiler_mod, "proton_available", return_value=True),
            mock.patch.object(profiler_mod, "start_profiling"),
            mock.patch.object(
                profiler_mod,
                "stop_profiling",
                side_effect=RuntimeError("finalize failed"),
            ),
        ):
            start_result = self.handler.profile(_start_req(self.output_dir))
            assert start_result.success
            assert self.profile_sync.call_count == 2
            self.profile_sync.assert_called_with(
                self.handler._profile_sync_buf, group=self.handler.attn_tp_cpu_group
            )
            self.profile_sync.reset_mock()
            result = self.handler.profile(ProfileReq(type=ProfileReqType.STOP_PROFILE))

        assert not (result.success)
        assert ("Failed to finalize Proton profiling") in (result.message)
        assert not (self.handler.profile_in_progress)
        self.profile_sync.assert_called_once_with(
            self.handler._profile_sync_buf, group=self.handler.attn_tp_cpu_group
        )

    def test_start_profile_syncs_and_unwinds_peer_on_proton_failure(self):
        self.handler.attn_tp_cpu_group = object()
        sync_round = 0

        def peer_reports_error_on_start(tensor, group):
            nonlocal sync_round
            sync_round += 1
            assert int(tensor.item()) == 0
            if sync_round == 2:
                tensor.fill_(1)

        with (
            mock.patch.object(profiler_mod, "proton_available", return_value=True),
            mock.patch.object(profiler_mod, "start_profiling"),
            mock.patch.object(profiler_mod, "stop_profiling") as stop_profiling,
        ):
            self.profile_sync.side_effect = peer_reports_error_on_start
            result = self.handler.profile(_start_req(self.output_dir))

        assert not result.success
        assert "peer rank failed to start Proton profiling" in result.message
        assert not self.handler.profile_in_progress
        stop_profiling.assert_called_once()
        assert self.profile_sync.call_count == 2
        self.profile_sync.assert_called_with(
            self.handler._profile_sync_buf, group=self.handler.attn_tp_cpu_group
        )

    @pytest.mark.parametrize(
        "schedule",
        [{}, {"start_step": 5}, {"profile_by_stage": True, "num_steps": 2}],
    )
    def test_init_profile_syncs_and_rejects_proton_when_peer_validation_fails(
        self, schedule, caplog
    ):
        rank0 = _make_handler(_attn_mapping(tp_rank=0))
        rank1 = _make_handler(_attn_mapping(tp_rank=1))
        shared_group = object()
        rank0.attn_tp_cpu_group = shared_group
        rank1.attn_tp_cpu_group = shared_group

        active_state = profiling.ProfilingState()
        active_state.enabled = True
        active_state._session = 7
        idle_state = profiling.ProfilingState()
        state_by_tid: dict[int, profiling.ProfilingState] = {}

        barrier = threading.Barrier(2)
        lock = threading.Lock()
        pending: list[torch.Tensor] = []

        def fake_all_reduce(tensor, group):
            assert group is shared_group
            assert tensor.device.type == "cpu"
            with lock:
                pending.append(tensor)
            barrier.wait(timeout=5)
            with lock:
                total = sum(int(t.item()) for t in pending)
            barrier.wait(timeout=5)
            tensor.fill_(total)
            if barrier.wait(timeout=5) == 0:
                pending.clear()

        def run_rank(handler: Profiler, local_state: profiling.ProfilingState):
            state_by_tid[threading.get_ident()] = local_state
            return handler.profile(_start_req(self.output_dir, **schedule))

        with (
            caplog.at_level(logging.WARNING, logger=profiler_mod.logger.name),
            mock.patch.object(profiler_mod, "proton_available", return_value=True),
            mock.patch.object(
                profiler_mod.ProfilingState,
                "get",
                side_effect=lambda: state_by_tid[threading.get_ident()],
            ),
            mock.patch.object(profiler_mod, "start_profiling") as start_profiling,
            mock.patch.object(profiler_mod, "stop_profiling") as stop_profiling,
        ):
            self.profile_sync.side_effect = fake_all_reduce
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut0 = pool.submit(run_rank, rank0, idle_state)
                fut1 = pool.submit(run_rank, rank1, active_state)
                res0 = fut0.result(timeout=10)
                res1 = fut1.result(timeout=10)

        assert not res0.success
        assert "peer rank rejected" in res0.message
        assert "logs" in res0.message
        assert not res1.success
        assert "already active" in res1.message
        warning_records = [
            record
            for record in caplog.records
            if record.name == profiler_mod.logger.name
            and record.levelno == logging.WARNING
        ]
        assert len(warning_records) == 1
        assert "TP1" in warning_records[0].getMessage()
        assert "already active" in warning_records[0].getMessage()
        assert "TP0" not in warning_records[0].getMessage()
        start_profiling.assert_not_called()
        stop_profiling.assert_not_called()
        for handler in (rank0, rank1):
            assert not handler.profile_in_progress
            assert not handler.profile_by_stage
            assert handler.profiler_start_forward_ct is None
            assert handler.profiler_activities is None
        # Existing active Proton session on rank 1 remains untouched.
        assert active_state.active
        assert active_state._session == 7

    def test_num_steps_window_finalizes_proton(self):
        with (
            mock.patch.object(profiler_mod, "proton_available", return_value=True),
            mock.patch.object(profiler_mod, "start_profiling"),
            mock.patch.object(profiler_mod, "stop_profiling") as stop_profiling,
        ):
            result = self.handler.profile(_start_req(self.output_dir, num_steps=2))
            assert result.success
            assert self.handler.profile_in_progress

            self.handler.forward_ct = 1
            self.handler._profile_batch_predicate()
            stop_profiling.assert_not_called()

            self.handler.forward_ct = 2
            self.handler._profile_batch_predicate()
            stop_profiling.assert_called_once()
            assert not (self.handler.profile_in_progress)


class TestRequestHandlerExpertLoadProfile:
    """EXPERT_LOAD zeroes the routing load counters at start and dumps at stop."""

    @pytest.fixture(autouse=True)
    def _setup(self, request):
        self.output_dir = tempfile.mkdtemp()
        self.device = mock.Mock()
        self.device.dump_expert_load.return_value = {
            "physical_count": torch.tensor([[3, 1], [2, 2]]),
            "ep_rank": 0,
        }
        self.handler = _make_handler(_attn_mapping(tp_rank=2))
        self.handler._device = self.device
        self.handler.attn_tp_size = 1
        recording = mock.patch.object(
            profiler_mod, "expert_load_recording_enabled", return_value=True
        )
        recording.start()
        request.addfinalizer(recording.stop)

    def _start(self, **kwargs) -> ProfileReq:
        return ProfileReq(
            type=ProfileReqType.START_PROFILE,
            output_dir=self.output_dir,
            activities=["EXPERT_LOAD"],
            profile_id="load",
            **kwargs,
        )

    def test_start_resets_and_stop_dumps_per_rank_record(self):
        result = self.handler.profile(self._start())
        assert result.success
        self.device.reset_expert_load.assert_called_once_with()
        self.device.dump_expert_load.assert_not_called()

        result = self.handler.profile(ProfileReq(type=ProfileReqType.STOP_PROFILE))
        assert result.success
        self.device.dump_expert_load.assert_called_once_with(
            f"{self.output_dir}/load-TP2.expert-load.pt"
        )
        assert not (self.handler.profile_in_progress)

    def test_stage_profiles_dump_one_record_per_stage(self):
        result = self.handler.profile(self._start(profile_by_stage=True, num_steps=1))
        assert result.success
        self.handler._profile_batch_predicate(ForwardMode.EXTEND)
        self.handler._profile_batch_predicate(ForwardMode.EXTEND)
        self.handler._profile_batch_predicate(ForwardMode.DECODE)
        self.handler._profile_batch_predicate(ForwardMode.DECODE)
        dumped = [call.args[0] for call in self.device.dump_expert_load.call_args_list]
        assert (dumped) == (
            [
                f"{self.output_dir}/load-TP2-EXTEND.expert-load.pt",
                f"{self.output_dir}/load-TP2-DECODE.expert-load.pt",
            ]
        )
        assert (self.device.reset_expert_load.call_count) == (2)

    def test_init_refuses_without_recording_or_device(self):
        with mock.patch.object(
            profiler_mod, "expert_load_recording_enabled", return_value=False
        ):
            result = self.handler.profile(self._start())
        assert not (result.success)
        assert ("--expert-distribution-recorder-mode stat") in (result.message)
        assert not (self.handler.profile_in_progress)
        self.device.reset_expert_load.assert_not_called()

        self.handler._device = None
        result = self.handler.profile(self._start())
        assert not (result.success)
        assert ("device handle") in (result.message)

    def test_init_refuses_under_online_rebalancing(self):
        # The rebalance snapshots and zeroes the same counters, so a profile
        # window would be cut at every snapshot.
        self.handler.server_args = SimpleNamespace(enable_eplb=True)
        result = self.handler.profile(self._start())
        assert not (result.success)
        assert ("--enable-eplb") in (result.message)
        assert not (self.handler.profile_in_progress)
        self.device.reset_expert_load.assert_not_called()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
